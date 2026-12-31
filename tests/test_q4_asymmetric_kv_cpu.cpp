// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU checks for the asymmetric Qwen4 QSA KV layout (K = INT8 / V = Manifold4b) in src/qwen4_kv_layout.hpp and the
// *_ki8_vmf4 kernels in kernels/qwen4_kv_manifold.cl. No GPU and no Level-Zero headers.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_q4_asymmetric_kv_cpu.cpp -o /tmp/t_q4asym
//   /tmp/t_q4asym
//
// 1. Exact 1M-token VRAM budget on one Arc Pro B70 (10 QSA layers, not 40) and fail-closed geometry.
// 2. The symmetric byte model equals the pre-split formula (gate KV-1 regression).
// 3. Q4RankSnapshotV2 round trip, every corruption refused, v1 upgrade and deep-equality restore precondition.
// 4. K = INT8 / V = Manifold4b encode, decode, SLM index math, and attention against an FP32 reference, including the
//    stage-2 (o, m, l) split combine.
// 5. Quest min/max envelope on rotated keys: 0 false negatives over 500 random blocks, plus a negative control.
// 6. Engine wiring contract: --kv-quant parsing, the serving options k8v4 refuses, per-side slot bytes, and the
//    largest context that fits one Arc Pro B70 (q4_kv_max_seq_fit).
#include "qwen4_kv_layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

template <class F>
static bool throws(F&& f) {
    try { f(); } catch (const std::runtime_error&) { return true; }
    return false;
}

static constexpr double kGiB = 1073741824.0;
static constexpr uint64_t k1M = 1048576;

// Qwen4-35B-A3B config.json layer_types: every 4th layer is full attention (layers 3, 7, ..., 39).
static std::vector<bool> qwen4_35b_is_linear() {
    std::vector<bool> v(40);
    for (int l = 0; l < 40; ++l) v[l] = (l % 4) != 3;
    return v;
}

static Q4KvGeometry qwen4_35b_geometry(bool with_mtp) {
    return q4_kv_geometry(qwen4_35b_is_linear(), 2, 256, 128, 4, with_mtp);
}

// ------------------------------------------------------------------------------------------------------------
// 1 + 2. Geometry, slot bytes, and the 1M budget
// ------------------------------------------------------------------------------------------------------------

// The single-format formula main.cpp used before the split, kept verbatim as the regression oracle.
static uint64_t legacy_slot_bytes(uint64_t n_attn, uint64_t kv_heads, uint64_t head_dim, uint64_t idx_dim,
                                  uint64_t idx_cr, uint64_t seq, Q4KvQuant quant) {
    constexpr uint64_t kChunk = 2ULL << 20;
    auto mapped = [](uint64_t b) { return (b + kChunk - 1) / kChunk * kChunk; };
    const auto kv_r = q4_kv_row(quant, (int)head_dim);
    const uint64_t kv_bytes = seq * kv_heads * kv_r.data;
    const uint64_t sc_bytes = seq * kv_heads * kv_r.scale;
    const uint64_t per_layer = 2 * mapped(kv_bytes) + (sc_bytes ? 2 * mapped(sc_bytes) : 0ULL) +
                               mapped((seq + idx_cr - 1) / idx_cr * idx_dim * 2);
    return n_attn * per_layer;
}

static void test_geometry_and_budget() {
    const Q4KvGeometry g = qwen4_35b_geometry(false);
    CHECK(g.n_total_layers == 40);
    CHECK(g.n_qsa_layers == 10);
    CHECK(g.n_gdn_layers() == 30);
    CHECK(g.n_kv_layers() == 10);
    CHECK(qwen4_35b_geometry(true).n_kv_layers() == 11);

    // Row bytes per (token, KV head): 260 B K + 132 B V = 392 B.
    const Q4KvRow kr = q4_kv_row(kQ4KvLayoutKInt8VM4b.k_quant, 256);
    const Q4KvRow vr = q4_kv_row(kQ4KvLayoutKInt8VM4b.v_quant, 256);
    CHECK(kr.data + kr.scale == 260);
    CHECK(vr.data + vr.scale == 132);
    CHECK(!kQ4KvLayoutKInt8VM4b.has_k_sink());
    CHECK(kQ4KvLayoutKInt8VM4b.has_v_sink());

    // 10 QSA x 2 Hkv x 392 B x 1,048,576 = 7840 MiB = 7.65625 GiB; indexer 10 x 64 B x 1,048,576 = 0.625 GiB.
    const Q4KvSlotBytes s = q4_kv_slot_bytes(g, kQ4KvLayoutKInt8VM4b, k1M);
    CHECK(s.kv() == 10ULL * 2 * 392 * k1M);
    CHECK(s.kv() == 8220835840ULL);
    CHECK(s.idx == 10ULL * 64 * k1M);
    CHECK(s.kv() / kGiB == 7.65625);
    CHECK(s.idx / kGiB == 0.625);

    const uint64_t xebit49 = (uint64_t)std::llround(18.74 * kGiB);  // QUANTIZATION-TIERS.md Standard tier
    const uint64_t b70_usable = (uint64_t)std::llround(30.30 * kGiB); // measured 1x Arc Pro B70
    const double core = (double)(s.kv() + s.idx + xebit49) / kGiB;
    std::printf("  1M K=int8/V=m4b: KV %.5f GiB + indexer %.5f GiB + XeBit4.9 18.74 GiB = %.5f GiB (usable 30.30)\n",
                s.kv() / kGiB, s.idx / kGiB, core);
    CHECK(std::fabs(core - 27.02125) < 1e-6);
    CHECK(core <= 30.30);

    // Everything the model accounts for: + V sinks + Quest envelope + 1 GiB driver reserve.
    const Q4VramBudget b = q4_kv_vram_budget(g, kQ4KvLayoutKInt8VM4b, k1M, xebit49, 1ULL << 30);
    CHECK(b.sinks == 10ULL * 4 * 2 * 256 * 2);                 // 40 KiB, V side only
    CHECK(b.quest == 10ULL * 2 * (16384 + 2048) * 1024);        // 360 MiB
    std::printf("  full budget: %.5f GiB (sinks %.0f KiB, Quest %.4f GiB, reserve 1 GiB), headroom %.3f GiB\n",
                b.total() / kGiB, b.sinks / 1024.0, b.quest / kGiB, (double)(b70_usable - b.total()) / kGiB);
    CHECK(b.fits(b70_usable));
    const Q4VramBudget bm = q4_kv_vram_budget(qwen4_35b_geometry(true), kQ4KvLayoutKInt8VM4b, k1M, xebit49, 1ULL << 30);
    std::printf("  full budget with the MTP layer (11 KV layers): %.5f GiB, headroom %.3f GiB\n",
                bm.total() / kGiB, (double)(b70_usable - bm.total()) / kGiB);
    CHECK(bm.fits(b70_usable));

    // The arithmetic error this header makes unrepresentable: 40 KV layers (or Hkv 8 x 10 layers) is 4x the KV.
    CHECK(40.0 * 2 * 392 * k1M / kGiB == 30.625);
    Q4KvGeometry all = g;
    all.n_qsa_layers = 40;
    CHECK(throws([&] { q4_kv_slot_bytes(all, kQ4KvLayoutKInt8VM4b, k1M); }));
    CHECK(throws([&] { q4_kv_geometry(std::vector<bool>(40, false), 2, 256, 128, 4, false); }));

    // Fail closed on impossible geometry.
    CHECK(throws([&] { q4_kv_geometry(std::vector<bool>(40, true), 2, 256, 128, 4, false); }));  // n_qsa == 0
    Q4KvGeometry over = g;
    over.n_qsa_layers = 41;
    CHECK(throws([&] { q4_kv_slot_bytes(over, kQ4KvLayoutKInt8VM4b, k1M); }));
    Q4KvGeometry zero = g;
    zero.n_qsa_layers = 0;
    CHECK(throws([&] { q4_kv_vram_budget(zero, kQ4KvLayoutKInt8VM4b, k1M, xebit49, 0); }));
    CHECK(throws([&] { q4_kv_geometry(qwen4_35b_is_linear(), 0, 256, 128, 4, false); }));
    CHECK(throws([&] { q4_kv_geometry(qwen4_35b_is_linear(), 2, 128, 256, 4, false); }));  // head_dim / idx swapped
    CHECK(throws([&] { q4_kv_geometry(qwen4_35b_is_linear(), 2, 256, 128, 0, false); }));

    // Supported mixed pairs: K=int8 / V=manifold_4b (k8v4) and K=manifold_4b / V=manifold_s4d2b (manifold_4b_s4d2b).
    const Q4KvQuant all_q[] = {Q4KvQuant::Bf16, Q4KvQuant::Int8, Q4KvQuant::Int4, Q4KvQuant::Manifold2b,
                               Q4KvQuant::ManifoldS4d2b, Q4KvQuant::Manifold3b, Q4KvQuant::Manifold4b, Q4KvQuant::Manifold5b};
    int supported_mixed = 0;
    for (Q4KvQuant kq : all_q) {
        for (Q4KvQuant vq : all_q) {
            const Q4KvLayout l{kq, vq};
            if (l.asymmetric() && q4_kv_layout_supported(l)) ++supported_mixed;
            CHECK(q4_kv_layout_supported(l) == (kq == vq || l == kQ4KvLayoutKInt8VM4b || l == kQ4KvLayoutKM4bVS4d2b));
            CHECK(throws([&] { q4_kv_slot_bytes(g, l, 4096); }) == !q4_kv_layout_supported(l));
        }
    }
    CHECK(supported_mixed == 2);
    CHECK(q4_kv_layout_name(kQ4KvLayoutKInt8VM4b) == "k_int8_v_manifold_4b");
    CHECK(q4_kv_layout_name(kQ4KvLayoutKM4bVS4d2b) == "k_manifold_4b_v_manifold_s4d2b");
    CHECK(q4_kv_layout_name(Q4KvLayout::symmetric(Q4KvQuant::Int8)) == "int8");

    // Gate KV-1 regression: symmetric layouts give the pre-split formula's bytes, to the byte.
    std::mt19937_64 rng(7);
    int compared = 0;
    for (Q4KvQuant q : all_q) {
        for (bool mtp : {false, true}) {
            const Q4KvGeometry gg = qwen4_35b_geometry(mtp);
            std::vector<uint64_t> seqs = {1, 2, 3, 4, 5, 63, 64, 65, 4095, 4096, 32768, 131072, 262144, 393216, k1M};
            for (int i = 0; i < 40; ++i) seqs.push_back(1 + rng() % (2 * k1M));
            for (uint64_t seq : seqs) {
                const uint64_t want = legacy_slot_bytes(gg.n_kv_layers(), 2, 256, 128, 4, seq, q);
                CHECK(q4_kv_slot_bytes(gg, Q4KvLayout::symmetric(q), seq).total() == want);
                ++compared;
            }
        }
    }
    std::printf("  symmetric slot bytes == pre-split formula on %d (format, MTP, max_seq) cases\n", compared);

    // Wire codes are a bijection on the 8 formats and reject everything else.
    for (Q4KvQuant q : all_q) CHECK(q4_kv_quant_from_wire(q4_kv_quant_wire(q)) == q);
    for (int c = 8; c < 256; ++c) CHECK(!q4_kv_quant_from_wire((uint8_t)c).has_value());
}

// ------------------------------------------------------------------------------------------------------------
// 3. Q4RankSnapshotV2
// ------------------------------------------------------------------------------------------------------------

static void put_le(std::vector<uint8_t>& b, size_t off, uint64_t v, int n) {
    for (int i = 0; i < n; ++i) b[off + i] = (uint8_t)(v >> (8 * i));
}

// Rewrites the checksum so a test reaches the check after it.
static void reseal(std::vector<uint8_t>& b) {
    uint64_t h = q4_fnv1a64(kQ4Fnv1a64Basis, std::span<const uint8_t>(b.data(), 40));
    h = q4_fnv1a64(h, std::span<const uint8_t>(b.data() + kQ4SnapshotHeaderBytes, b.size() - kQ4SnapshotHeaderBytes));
    put_le(b, 40, h, 8);
}

static bool decode_throws(const std::vector<uint8_t>& b) {
    return throws([&] { q4_snapshot_v2_decode(std::span<const uint8_t>(b.data(), b.size())); });
}

static void test_snapshot_v2() {
    const Q4KvGeometry g = qwen4_35b_geometry(true);
    const Q4RankSnapshotV2 snap{kQ4KvLayoutKInt8VM4b, g, 123457};
    std::vector<uint8_t> payload(1000);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = (uint8_t)(i * 37 + 11);
    const std::vector<uint8_t> enc = q4_snapshot_v2_encode(snap, payload);
    CHECK(enc.size() == kQ4SnapshotHeaderBytes + payload.size());
    CHECK(enc[0] == 'X' && enc[1] == 'Q' && enc[2] == '4' && enc[3] == 'S');

    std::span<const uint8_t> view;
    const Q4RankSnapshotV2 dec = q4_snapshot_v2_decode(enc, &view);
    CHECK(dec == snap);
    CHECK(view.size() == payload.size() && std::equal(view.begin(), view.end(), payload.begin()));
    CHECK(dec.geometry.n_qsa_layers == 10 && dec.geometry.n_gdn_layers() == 30);

    // Empty payload round-trips too.
    CHECK(q4_snapshot_v2_decode(q4_snapshot_v2_encode(snap, {})) == snap);

    // Any single flipped bit, anywhere, is refused.
    int flips = 0, refused = 0;
    for (size_t i = 0; i < enc.size(); i += (i < kQ4SnapshotHeaderBytes ? 1 : 97)) {
        for (int bit = 0; bit < 8; ++bit) {
            std::vector<uint8_t> bad = enc;
            bad[i] ^= (uint8_t)(1u << bit);
            ++flips;
            refused += decode_throws(bad) ? 1 : 0;
        }
    }
    CHECK(refused == flips);
    std::printf("  snapshot v2: %d/%d single-bit corruptions refused\n", refused, flips);

    // Truncated or extended buffers are refused.
    CHECK(decode_throws(std::vector<uint8_t>(enc.begin(), enc.begin() + 47)));
    CHECK(decode_throws(std::vector<uint8_t>(enc.begin(), enc.end() - 1)));
    std::vector<uint8_t> longer = enc;
    longer.push_back(0);
    CHECK(decode_throws(longer));

    // Valid checksum, invalid content: each is refused by its own check, not by the checksum.
    auto resealed = [&](size_t off, uint64_t v, int n) { std::vector<uint8_t> b = enc; put_le(b, off, v, n); reseal(b); return b; };
    for (uint64_t ver : {0, 1, 3, 0xFFFF}) {
        bool hit_version = false;
        try { q4_snapshot_v2_decode(resealed(4, ver, 2)); } catch (const std::runtime_error& e) {
            hit_version = std::string(e.what()).find("version") != std::string::npos;
        }
        CHECK(hit_version);
    }
    CHECK(decode_throws(resealed(0, 0x53345159u, 4)));   // magic
    CHECK(decode_throws(resealed(6, 64, 2)));            // header size
    CHECK(decode_throws(resealed(8, 7, 1)));             // unknown K code
    CHECK(decode_throws(resealed(9, 0xFF, 1)));          // unknown V code
    {
        std::vector<uint8_t> b = enc;  // K=m4b, V=m4b: symmetric, supported
        put_le(b, 8, 5, 1);
        reseal(b);
        CHECK(!decode_throws(b));
        put_le(b, 9, 1, 1);            // K=manifold_4b / V=int8: mixed pair without kernels
        reseal(b);
        CHECK(decode_throws(b));
    }
    CHECK(decode_throws(resealed(10, 2, 1)));            // with_mtp flag
    CHECK(decode_throws(resealed(11, 1, 1)));            // reserved byte
    CHECK(decode_throws(resealed(28, 1, 4)));            // reserved word
    CHECK(decode_throws(resealed(12, 0, 2)));            // n_qsa_layers = 0
    CHECK(decode_throws(resealed(14, 0, 2)));            // n_gdn_layers = 0 (all 40 counted as QSA)
    CHECK(decode_throws(resealed(16, 0, 2)));            // n_kv_heads = 0
    CHECK(decode_throws(resealed(18, 128, 2)));          // head_dim != 256
    CHECK(decode_throws(resealed(22, 0, 2)));            // indexer compress ratio = 0
    CHECK(decode_throws(resealed(32, payload.size() + 1, 8)));

    // Encoding refuses what decoding would refuse.
    Q4RankSnapshotV2 bad_layout = snap;
    bad_layout.layout = {Q4KvQuant::Int4, Q4KvQuant::Manifold2b};
    CHECK(throws([&] { q4_snapshot_v2_encode(bad_layout, payload); }));
    Q4RankSnapshotV2 bad_geom = snap;
    bad_geom.geometry.n_qsa_layers = 0;
    CHECK(throws([&] { q4_snapshot_v2_encode(bad_geom, payload); }));

    // v1 (v0.12.0 in-RAM, no header) upgrades to a symmetric v2 descriptor in the engine's --kv-quant.
    const Q4RankSnapshotV2 v1 = q4_snapshot_from_v1(Q4KvQuant::Manifold4b, g, 4096);
    CHECK(v1.layout == Q4KvLayout::symmetric(Q4KvQuant::Manifold4b));
    CHECK(q4_snapshot_restorable(v1, Q4KvLayout::symmetric(Q4KvQuant::Manifold4b), g));
    CHECK(!q4_snapshot_restorable(v1, kQ4KvLayoutKInt8VM4b, g));          // a v1 snapshot is never asymmetric
    CHECK(q4_snapshot_restorable(dec, kQ4KvLayoutKInt8VM4b, g));
    CHECK(!q4_snapshot_restorable(dec, Q4KvLayout::symmetric(Q4KvQuant::Int8), g));

    // Deep equality: perturbing any single field breaks the restore precondition (gate KV-2).
    std::vector<Q4KvGeometry> perturbed(7, g);
    perturbed[0].n_total_layers += 4;
    perturbed[1].n_qsa_layers += 1;
    perturbed[2].n_kv_heads = 1;
    perturbed[3].head_dim = 128;
    perturbed[4].idx_head_dim = 64;
    perturbed[5].idx_compress_ratio = 8;
    perturbed[6].with_mtp = !g.with_mtp;
    for (const Q4KvGeometry& p : perturbed) {
        CHECK(!(p == g));
        CHECK(!q4_snapshot_restorable(dec, kQ4KvLayoutKInt8VM4b, p));
    }
    CHECK(!(Q4KvLayout{Q4KvQuant::Int8, Q4KvQuant::Int8} == kQ4KvLayoutKInt8VM4b));
    CHECK(!(Q4KvLayout{Q4KvQuant::Manifold4b, Q4KvQuant::Manifold4b} == kQ4KvLayoutKInt8VM4b));
}

// ------------------------------------------------------------------------------------------------------------
// 4. K = INT8 / V = Manifold4b oracle (mirrors qwen4_qkv_gate_rope_ki8_vmf4 and the two attention kernels)
// ------------------------------------------------------------------------------------------------------------

static constexpr int D = 256;
static constexpr float kCb4[16] = {
    -2.7325926f, -2.0690169f, -1.6180494f, -1.2561598f,
    -0.9423438f, -0.6567580f, -0.3880492f, -0.1283978f,
     0.1283978f,  0.3880492f,  0.6567580f,  0.9423438f,
     1.2561598f,  1.6180494f,  2.0690169f,  2.7325926f
};

static unsigned quant_4b(float z) {  // q4mf_quant_4b
    const float a = std::fabs(z);
    unsigned p;
    if (a < 1.0992518f) {
        if (a < 0.5224036f) p = (a < 0.2582235f) ? 0u : 1u;
        else                p = (a < 0.7995509f) ? 2u : 3u;
    } else {
        if (a < 1.84353315f) p = (a < 1.4371046f) ? 4u : 5u;
        else                 p = (a < 2.40080475f) ? 6u : 7u;
    }
    return (z < 0.0f) ? (7u - p) : (8u + p);
}

static float bf16_round(float f) {  // f32_to_bf16 (round to nearest even) then back
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return std::bit_cast<float>(r);
}

// Orthonormal FWHT-256 (natural order, scale 1/16): equals q4mf_fwht256_sg16 (tests/test_manifold_kv_cpu.cpp).
static std::vector<float> fwht(std::vector<float> x) {
    for (int h = 1; h < D; h <<= 1) {
        for (int i = 0; i < D; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    for (float& v : x) v *= 0.0625f;
    return x;
}

struct AsymRow {
    std::array<int8_t, D> k8{};
    float ks = 0.0f;
    std::array<uint8_t, D / 2> v4{};
    float vs = 0.0f;
    bool has_sink = false;
    std::array<float, D> v_sink{};  // BF16 values of the rotated V row (positions 0..3)
};

// Device byte layout of the 4-bit V row: lane l owns dims 8l..8l+7 (bytes 4l..4l+3) and 128+8l.. (bytes 64+4l..).
static size_t v4_byte(int d) { return (d < 128) ? (size_t)(d / 8) * 4 + (d % 8) / 2 : 64 + (size_t)((d - 128) / 8) * 4 + (d % 8) / 2; }
static int v4_shift(int d) { return (d % 2) * 4; }

// k_rot and v_rot are the rotated rows the kernel holds in registers just before the store.
static AsymRow encode_row(const std::vector<float>& k_rot, const std::vector<float>& v_rot, int pos) {
    AsymRow r;
    float amax = 0.0f;
    for (float v : k_rot) amax = std::max(amax, std::fabs(v));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (int d = 0; d < D; ++d) r.k8[d] = (int8_t)std::clamp(std::nearbyint(k_rot[d] * inv), -127.0f, 127.0f);
    r.ks = amax / 127.0f;
    // q4mf_quant_store_4b with is_value = 1 (OLS scale). Reductions in double: the order differs from the
    // sub-group reduction only in the last bits.
    double yy = 0.0;
    for (float v : v_rot) yy += (double)v * v;
    const float sigma = (float)std::sqrt(yy / 256.0);
    const float inv_sigma = (sigma > 1e-12f) ? 1.0f / sigma : 0.0f;
    double cy = 0.0, cc = 0.0;
    for (int d = 0; d < D; ++d) {
        const unsigned q = quant_4b(v_rot[d] * inv_sigma);
        r.v4[v4_byte(d)] |= (uint8_t)(q << v4_shift(d));
        cy += (double)kCb4[q] * v_rot[d];
        cc += (double)kCb4[q] * kCb4[q];
    }
    r.vs = (cc > 1e-12) ? (float)(cy / cc) : sigma;
    if (pos >= 0 && pos < 4) {
        r.has_sink = true;
        for (int d = 0; d < D; ++d) r.v_sink[d] = bf16_round(v_rot[d]);
    }
    return r;
}

static float k_deq(const AsymRow& r, int d) { return (float)r.k8[d] * r.ks; }
static float v_deq(const AsymRow& r, int d) {
    if (r.has_sink) return r.v_sink[d];
    return kCb4[(r.v4[v4_byte(d)] >> v4_shift(d)) & 15u] * r.vs;
}

// Kernel score: per-lane q4mf_dot8 over dims 8l.. and 128+8l.., lanes summed, times the K scale.
static float kernel_score(const std::vector<float>& q, const AsymRow& r) {
    float lanes[16];
    for (int l = 0; l < 16; ++l) {
        float s0 = q[8 * l] * (float)r.k8[8 * l];
        for (int j = 1; j < 8; ++j) s0 = std::fma(q[8 * l + j], (float)r.k8[8 * l + j], s0);
        float s1 = q[128 + 8 * l] * (float)r.k8[128 + 8 * l];
        for (int j = 1; j < 8; ++j) s1 = std::fma(q[128 + 8 * l + j], (float)r.k8[128 + 8 * l + j], s1);
        lanes[l] = s0 + s1;
    }
    for (int w = 8; w >= 1; w >>= 1) for (int l = 0; l < w; ++l) lanes[l] += lanes[l + w];
    return lanes[0] * r.ks;
}

struct Oml { std::vector<float> o; float m; float l; };

// One split of qwen4_attn_gqa_ki8_vmf4_d256: online softmax over rows [s0, s1), output FWHT'd, unnormalized.
static Oml attend_split(const std::vector<float>& q_scaled, const std::vector<AsymRow>& rows, int s0, int s1) {
    std::vector<float> o(D, 0.0f);
    float m = -1e30f, l = 0.0f;
    for (int t = s0; t < s1; ++t) {
        const float sc = kernel_score(q_scaled, rows[t]);
        const float nm = std::max(m, sc);
        const float alpha = std::exp(m - nm), beta = std::exp(sc - nm);
        for (int d = 0; d < D; ++d) o[d] = std::fma(v_deq(rows[t], d), beta, o[d] * alpha);
        l = std::fma(l, alpha, beta);
        m = nm;
    }
    return {fwht(o), m, l};
}

// Stage 2: combine (o, m, l) splits, the FP32 layout every QSA stage-2 kernel reads.
static std::vector<float> combine(const std::vector<Oml>& parts) {
    float M = -1e30f;
    for (const Oml& p : parts) M = std::max(M, p.m);
    std::vector<double> o(D, 0.0);
    double L = 0.0;
    for (const Oml& p : parts) {
        const double w = std::exp((double)p.m - M);
        for (int d = 0; d < D; ++d) o[d] += w * p.o[d];
        L += w * p.l;
    }
    std::vector<float> out(D);
    for (int d = 0; d < D; ++d) out[d] = (float)(o[d] / L);
    return out;
}

static double rel_l2(const std::vector<float>& a, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (int d = 0; d < D; ++d) { num += (a[d] - ref[d]) * (a[d] - ref[d]); den += ref[d] * ref[d]; }
    return std::sqrt(num / den);
}

static void test_asymmetric_oracle() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.25f, 4.0f);
    const int T = 777;
    const float scale = 1.0f / 16.0f;  // 1 / sqrt(256)

    // Per-dim Cauchy-Schwarz gains: Q is multiplied, K divided, so q.k is unchanged.
    std::vector<float> cs(D);
    for (float& c : cs) c = ud(rng);
    // Raw post-norm/RoPE rows with a few outlier dims (the reason K is rotated before INT8).
    std::vector<std::vector<float>> k(T, std::vector<float>(D)), v(T, std::vector<float>(D));
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) {
            k[t][d] = nd(rng) * ((d % 37 == 0) ? 12.0f : 1.0f);
            v[t][d] = nd(rng) * 0.5f;
        }
    }
    std::vector<AsymRow> rows;
    std::vector<std::vector<float>> k_rot(T), v_rot(T);
    double k_err_max_ratio = 0.0, v_mse = 0.0, v_energy = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<float> kd(D);
        for (int d = 0; d < D; ++d) kd[d] = k[t][d] / cs[d];
        k_rot[t] = fwht(kd);
        v_rot[t] = fwht(v[t]);
        rows.push_back(encode_row(k_rot[t], v_rot[t], t));
        const AsymRow& r = rows.back();
        int at_127 = 0;
        for (int d = 0; d < D; ++d) {
            k_err_max_ratio = std::max(k_err_max_ratio, (double)std::fabs(k_deq(r, d) - k_rot[t][d]) / r.ks);
            at_127 += (std::abs((int)r.k8[d]) == 127) ? 1 : 0;
            if (!r.has_sink) {
                v_mse += std::pow((double)v_deq(r, d) - v_rot[t][d], 2.0);
                v_energy += (double)v_rot[t][d] * v_rot[t][d];
            }
        }
        CHECK(at_127 >= 1);                      // the amax element maps to +-127
        CHECK(r.has_sink == (t < 4));            // V keeps exact sinks; K never has one
    }
    // INT8 round-trip error is at most half a step (plus FP32 rounding of k * 127 / amax).
    CHECK(k_err_max_ratio <= 0.5 + 1e-4);
    // Lloyd-Max 4-bit on N(0, 1) has MSE 0.0095; OLS scaling keeps the rotated rows close to that.
    const double v_rel_mse = v_mse / v_energy;
    std::printf("  K int8 max error %.4f steps, V m4b relative MSE %.5f\n", k_err_max_ratio, v_rel_mse);
    CHECK(v_rel_mse < 0.0125);
    // Sink rows are the BF16 rotated V rows, exactly.
    for (int t = 0; t < 4; ++t) for (int d = 0; d < D; ++d) CHECK(v_deq(rows[t], d) == bf16_round(v_rot[t][d]));

    // SLM index math of the G == 8 / sparse paths. K: block_read4 gives lane l words {l, 16+l, 32+l, 48+l}, staged
    // at the same word index; vload2(l) and vload2(16+l) must return bytes 8l..8l+7 and 128+8l..128+8l+7.
    {
        const AsymRow& r = rows[100];
        uint32_t words[64];
        std::memcpy(words, r.k8.data(), 256);
        uint32_t slm[64] = {};
        for (int l = 0; l < 16; ++l) for (int i = 0; i < 4; ++i) slm[i * 16 + l] = words[i * 16 + l];
        bool ok = true;
        for (int l = 0; l < 16; ++l) {
            int8_t got[16];
            std::memcpy(got, &slm[2 * l], 8);
            std::memcpy(got + 8, &slm[32 + 2 * l], 8);
            for (int j = 0; j < 8; ++j) ok &= got[j] == r.k8[8 * l + j] && got[8 + j] == r.k8[128 + 8 * l + j];
        }
        CHECK(ok);
        // V: block_read2 of the staged row gives lane l words l and 16+l: its 8 codes of dims 8l.. and 128+8l..
        uint32_t vw[32];
        std::memcpy(vw, r.v4.data(), 128);
        ok = true;
        for (int l = 0; l < 16; ++l) {
            for (int j = 0; j < 8; ++j) {
                ok &= ((vw[l] >> (4 * j)) & 15u) == ((r.v4[v4_byte(8 * l + j)] >> v4_shift(8 * l + j)) & 15u);
                ok &= ((vw[16 + l] >> (4 * j)) & 15u) == ((r.v4[v4_byte(128 + 8 * l + j)] >> v4_shift(128 + 8 * l + j)) & 15u);
            }
        }
        CHECK(ok);
    }

    double worst_rel = 0.0, worst_unquant = 0.0, worst_split = 0.0;
    for (int trial = 0; trial < 24; ++trial) {
        std::vector<float> q(D);
        for (float& x : q) x = nd(rng) * 1.5f;
        const int pos = (trial == 0) ? 3 : (int)(rng() % T);  // includes a sink-only context
        const int n = pos + 1;

        // FP32 reference on the unrotated, unquantized rows (double accumulation).
        std::vector<double> sc(n), ref(D, 0.0);
        double mx = -1e300, den = 0.0;
        for (int t = 0; t < n; ++t) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += (double)q[d] * k[t][d];
            sc[t] = s * scale;
            mx = std::max(mx, sc[t]);
        }
        for (int t = 0; t < n; ++t) {
            const double p = std::exp(sc[t] - mx);
            den += p;
            for (int d = 0; d < D; ++d) ref[d] += p * v[t][d];
        }
        for (double& x : ref) x /= den;

        // Rotated domain without quantization equals the reference: proves the CS gain / FWHT plumbing.
        std::vector<float> qc(D);
        for (int d = 0; d < D; ++d) qc[d] = q[d] * cs[d];
        const std::vector<float> q_rot = fwht(qc);
        {
            std::vector<double> o(D, 0.0);
            double m2 = -1e300, l2 = 0.0;
            std::vector<double> s2(n);
            for (int t = 0; t < n; ++t) {
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += (double)q_rot[d] * k_rot[t][d];
                s2[t] = s * scale;
                m2 = std::max(m2, s2[t]);
            }
            for (int t = 0; t < n; ++t) {
                const double p = std::exp(s2[t] - m2);
                l2 += p;
                for (int d = 0; d < D; ++d) o[d] += p * v_rot[t][d];
            }
            std::vector<float> of(D);
            for (int d = 0; d < D; ++d) of[d] = (float)(o[d] / l2);
            worst_unquant = std::max(worst_unquant, rel_l2(fwht(of), ref));
        }

        // Kernel path: BF16 rotated Q (q_out is BF16) times the softmax scale, INT8 K, Manifold4b V.
        std::vector<float> q_scaled(D);
        for (int d = 0; d < D; ++d) q_scaled[d] = bf16_round(q_rot[d]) * scale;
        const Oml one = attend_split(q_scaled, rows, 0, n);
        std::vector<float> single(D);
        for (int d = 0; d < D; ++d) single[d] = one.o[d] / one.l;
        worst_rel = std::max(worst_rel, rel_l2(single, ref));

        // Split schedule of the decode kernel at this position, plus the idle splits it fills with (-1e30, 0).
        const int num_splits = 128;
        int row_splits = (pos < 16) ? 1 : (pos < 128) ? 4 : (pos < 8192) ? 16 : (pos < 32768) ? 32 : (pos < 65536) ? 64 : 128;
        row_splits = std::min(row_splits, num_splits);
        const int chunk = (n + row_splits - 1) / row_splits;
        std::vector<Oml> parts;
        for (int sp = 0; sp < num_splits; ++sp) {
            if (sp >= row_splits) { parts.push_back({std::vector<float>(D, 0.0f), -1e30f, 0.0f}); continue; }
            const int s0 = sp * chunk;
            const int s1 = std::min(s0 + chunk, n);
            parts.push_back(s0 < s1 ? attend_split(q_scaled, rows, s0, s1) : Oml{std::vector<float>(D, 0.0f), -1e30f, 0.0f});
        }
        const std::vector<float> merged = combine(parts);
        double e = 0.0, nrm = 0.0;
        for (int d = 0; d < D; ++d) { e = std::max(e, (double)std::fabs(merged[d] - single[d])); nrm = std::max(nrm, (double)std::fabs(single[d])); }
        worst_split = std::max(worst_split, e / nrm);
    }
    std::printf("  attention vs FP32 reference: rotated unquantized rel L2 %.2e, K=int8/V=m4b rel L2 %.4f, "
                "split-combine vs single pass %.2e\n", worst_unquant, worst_rel, worst_split);
    CHECK(worst_unquant < 1e-5);
    CHECK(worst_rel < 0.12);
    CHECK(worst_split < 1e-5);
}

// ------------------------------------------------------------------------------------------------------------
// 5. Quest envelope on rotated keys
// ------------------------------------------------------------------------------------------------------------

static void test_bf16_directed_rounding() {
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> ud(-1.0, 1.0);
    for (int i = 0; i < 200000; ++i) {
        const double x = ud(rng) * std::pow(2.0, (double)(int)(rng() % 40) - 20);
        const double lo = q4_bf16_to_f32(q4_bf16_round_down(x));
        const double hi = q4_bf16_to_f32(q4_bf16_round_up(x));
        CHECK(lo <= x && x <= hi);
        CHECK(hi - lo <= std::fabs(x) * 0x1p-7);  // at most one BF16 step apart
    }
    for (float f : {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -3.0f, 1.0078125f}) {  // exact BF16 values stay put
        CHECK(q4_bf16_to_f32(q4_bf16_round_down(f)) == f);
        CHECK(q4_bf16_to_f32(q4_bf16_round_up(f)) == f);
    }
}

static void test_quest_admissible() {
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float scale = 1.0f / 16.0f;
    int blocks = 0, false_neg = 0, false_neg_f32 = 0, nc_violations = 0, loose_single = 0;
    double min_margin = 1e300, sum_ub = 0.0, sum_max = 0.0;
    std::vector<uint16_t> lvl0_mn, lvl0_mx;
    std::vector<std::vector<int8_t>> super_k8;
    std::vector<float> super_ks;
    std::vector<float> super_q(D);
    for (float& x : super_q) x = bf16_round(nd(rng)) * scale;

    for (int b = 0; b < 500; ++b) {
        const int n_tok = (b % 5 == 0) ? 1 + (int)(rng() % 64) : 64;  // partial blocks too
        const bool in_super = n_tok == 64 && lvl0_mn.size() < 8 * (size_t)D;  // first 8 full blocks: one superblock
        // Pre-rotation keys with per-dim structure and outliers; the cache holds their rotation.
        std::vector<float> dscale(D);
        for (int d = 0; d < D; ++d) dscale[d] = (d % 29 == 0) ? 8.0f : 0.5f + (float)((d * 7 + b) % 5);
        std::vector<int8_t> k8((size_t)n_tok * D);
        std::vector<float> ks(n_tok), kf((size_t)n_tok * D), k_pre((size_t)n_tok * D);
        for (int t = 0; t < n_tok; ++t) {
            std::vector<float> raw(D);
            for (int d = 0; d < D; ++d) raw[d] = nd(rng) * dscale[d];
            const std::vector<float> rot = fwht(raw);
            const AsymRow r = encode_row(rot, std::vector<float>(D, 1.0f), 100);
            for (int d = 0; d < D; ++d) {
                k8[(size_t)t * D + d] = r.k8[d];
                kf[(size_t)t * D + d] = rot[d];
                k_pre[(size_t)t * D + d] = raw[d];
            }
            ks[t] = r.ks;
            if (in_super) {
                super_k8.emplace_back(r.k8.begin(), r.k8.end());
                super_ks.push_back(r.ks);
            }
        }
        std::vector<float> q(D);
        for (float& x : q) x = bf16_round(nd(rng) * 3.0f) * scale;

        // K = INT8 path: the envelope of k8 * ks, against every FP32 score order the kernels can use.
        std::vector<uint16_t> mn(D), mx(D);
        compute_rotated_k_bounds_i8(k8.data(), ks.data(), (size_t)n_tok, D, mn.data(), mx.data());
        const float ub = score_quest_block_upper_bound(q.data(), mn.data(), mx.data(), D);
        double true_max = -1e300;
        for (int t = 0; t < n_tok; ++t) {
            AsymRow r;
            std::copy(k8.begin() + (ptrdiff_t)t * D, k8.begin() + (ptrdiff_t)(t + 1) * D, r.k8.begin());
            r.ks = ks[t];
            float seq = 0.0f, seq_rev = 0.0f;
            for (int d = 0; d < D; ++d) seq = std::fma(q[d], (float)r.k8[d], seq);
            for (int d = D - 1; d >= 0; --d) seq_rev += q[d] * (float)r.k8[d];
            double exact = 0.0;
            for (int d = 0; d < D; ++d) exact += (double)q[d] * r.k8[d];
            const double s_max = std::max({(double)kernel_score(q, r), (double)(seq * r.ks), (double)(seq_rev * r.ks),
                                           exact * r.ks});
            true_max = std::max(true_max, s_max);
        }
        if (!((double)ub >= true_max) || !((double)ub >= true_max - 1e-4)) ++false_neg;
        min_margin = std::min(min_margin, (double)ub - true_max);
        sum_ub += ub;
        sum_max += true_max;
        if (in_super) {
            lvl0_mn.insert(lvl0_mn.end(), mn.begin(), mn.end());
            lvl0_mx.insert(lvl0_mx.end(), mx.begin(), mx.end());
        }

        // FP32-key path (compute_rotated_k_bounds) on the unquantized rotated keys.
        compute_rotated_k_bounds(kf.data(), (size_t)n_tok, D, mn.data(), mx.data());
        const float ub_f = score_quest_block_upper_bound(q.data(), mn.data(), mx.data(), D);
        double max_f = -1e300;
        for (int t = 0; t < n_tok; ++t) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s = std::fma(q[d], kf[(size_t)t * D + d], s);
            double e = 0.0;
            for (int d = 0; d < D; ++d) e += (double)q[d] * kf[(size_t)t * D + d];
            max_f = std::max({max_f, (double)s, e});
        }
        if (!((double)ub_f >= max_f)) ++false_neg_f32;

        // On a one-token block the envelope is the key itself: the bound is the score plus at most one BF16 step per
        // dim and the FP32 slack, so it is not vacuous.
        compute_rotated_k_bounds(kf.data(), 1, D, mn.data(), mx.data());
        double e0 = 0.0, mag0 = 0.0;
        for (int d = 0; d < D; ++d) { e0 += (double)q[d] * kf[d]; mag0 += std::fabs((double)q[d] * kf[d]); }
        const double ub0 = score_quest_block_upper_bound(q.data(), mn.data(), mx.data(), D);
        if (!(ub0 >= e0) || ub0 - e0 > mag0 * 0x1p-7) ++loose_single;

        // Negative control: the envelope of the pre-rotation key is not a bound on its rotated score.
        compute_rotated_k_bounds(k_pre.data(), 1, D, mn.data(), mx.data());
        if ((double)score_quest_block_upper_bound(q.data(), mn.data(), mx.data(), D) < e0) ++nc_violations;
        ++blocks;
    }
    std::printf("  Quest: %d blocks, %d false negatives (INT8 K), %d (FP32 K), min margin %.3e; mean block max score %.3f vs "
                "mean bound %.3f; one-token bound off by > 1 BF16 step: %d; negative control (pre-rotation envelope) "
                "violated %d/%d\n",
                blocks, false_neg, false_neg_f32, min_margin, sum_max / blocks, sum_ub / blocks, loose_single,
                nc_violations, blocks);
    CHECK(blocks == 500);
    CHECK(false_neg == 0);
    CHECK(false_neg_f32 == 0);
    CHECK(loose_single == 0);
    CHECK(nc_violations >= 100);  // the test can tell a wrong domain apart

    // Level 1: the merged envelope bounds every key of its 8 blocks and every level-0 bound.
    CHECK(lvl0_mn.size() == 8 * (size_t)D);
    std::vector<uint16_t> smn(D), smx(D);
    merge_rotated_k_bounds(lvl0_mn.data(), lvl0_mx.data(), 8, D, smn.data(), smx.data());
    const float sub = score_quest_block_upper_bound(super_q.data(), smn.data(), smx.data(), D);
    for (int b = 0; b < 8; ++b) {
        CHECK(sub >= score_quest_block_upper_bound(super_q.data(), lvl0_mn.data() + (size_t)b * D, lvl0_mx.data() + (size_t)b * D, D));
    }
    bool contains = true;
    for (size_t t = 0; t < super_k8.size(); ++t) {
        AsymRow r;
        std::copy(super_k8[t].begin(), super_k8[t].end(), r.k8.begin());
        r.ks = super_ks[t];
        CHECK((double)sub >= (double)kernel_score(super_q, r));
        for (int d = 0; d < D; ++d) {
            const double v = (double)r.k8[d] * r.ks;
            contains &= q4_bf16_to_f32(smn[d]) <= v && v <= q4_bf16_to_f32(smx[d]);
        }
    }
    CHECK(contains);

    // Fail closed on empty or non-finite blocks.
    std::vector<uint16_t> mn(D), mx(D);
    CHECK(throws([&] { compute_rotated_k_bounds(super_q.data(), 0, D, mn.data(), mx.data()); }));
    std::vector<float> nan_row(D, 0.0f);
    nan_row[7] = std::nanf("");
    CHECK(throws([&] { compute_rotated_k_bounds(nan_row.data(), 1, D, mn.data(), mx.data()); }));
    CHECK(throws([&] { merge_rotated_k_bounds(mn.data(), mx.data(), 0, D, mn.data(), mx.data()); }));
}

static void test_engine_wiring_contract() {
    // --kv-quant parsing: k8v4 (alias asym) and manifold_4b_s4d2b are supported mixed layouts; every symmetric name round-trips.
    CHECK(q4_kv_layout_from_cli("k8v4") == kQ4KvLayoutKInt8VM4b);
    CHECK(q4_kv_layout_from_cli("asym") == kQ4KvLayoutKInt8VM4b);
    CHECK(q4_kv_layout_name(q4_kv_layout_from_cli("k8v4")) == "k_int8_v_manifold_4b");
    CHECK(q4_kv_layout_from_cli("manifold_4b_s4d2b") == kQ4KvLayoutKM4bVS4d2b);
    CHECK(q4_kv_layout_from_cli("k_manifold_4b_v_manifold_s4d2b") == kQ4KvLayoutKM4bVS4d2b);
    CHECK(q4_kv_layout_is_manifold(kQ4KvLayoutKM4bVS4d2b));
    CHECK(!q4_kv_layout_is_manifold(kQ4KvLayoutKInt8VM4b));
    CHECK(std::string(q4_kv_manifold_layout_suffix(kQ4KvLayoutKM4bVS4d2b)) == "4_s4d2");
    for (Q4KvQuant q : {Q4KvQuant::Bf16, Q4KvQuant::Int8, Q4KvQuant::Int4, Q4KvQuant::Manifold2b,
                        Q4KvQuant::ManifoldS4d2b, Q4KvQuant::Manifold3b, Q4KvQuant::Manifold4b, Q4KvQuant::Manifold5b}) {
        const Q4KvLayout l = q4_kv_layout_from_cli(q4_kv_quant_name(q));
        CHECK(l == Q4KvLayout::symmetric(q));
        CHECK(!l.asymmetric());
    }
    for (const char* bad : {"", "K8V4", "k8v2", "k4v8", "int2", "manifold4b", "k8v4 ", "fp8"}) {
        CHECK(throws([&] { q4_kv_layout_from_cli(bad); }));
    }

    // Serving options: symmetric layouts are never restricted here; manifold_4b_s4d2b has full ManifoldKV kernel
    // coverage (mRoPE + multi-slot) and only requires Qwen4 MoE; k8v4 refuses multi-slot and vision.
    const Q4KvServeOptions ok{};
    CHECK(!throws([&] { q4_kv_layout_check_serve(kQ4KvLayoutKInt8VM4b, ok); }));
    CHECK(!throws([&] { q4_kv_layout_check_serve(kQ4KvLayoutKM4bVS4d2b, {true, 2, 2, 8, true}); }));
    CHECK(throws([&] { q4_kv_layout_check_serve(kQ4KvLayoutKM4bVS4d2b, {false, 1, 1, 1, false}); }));
    for (Q4KvQuant q : {Q4KvQuant::Bf16, Q4KvQuant::Int8, Q4KvQuant::Int4, Q4KvQuant::Manifold4b}) {
        CHECK(!throws([&] { q4_kv_layout_check_serve(Q4KvLayout::symmetric(q), {false, 2, 2, 8, true}); }));
    }
    auto refused = [&](Q4KvServeOptions o) { return throws([&] { q4_kv_layout_check_serve(kQ4KvLayoutKInt8VM4b, o); }); };
    CHECK(refused({false, 1, 1, 1, false}));  // not Qwen4 MoE
    CHECK(!throws([&] { q4_kv_layout_check_serve(kQ4KvLayoutKInt8VM4b, {true, 2, 1, 1, false}); })); // --tp 2
    CHECK(!throws([&] { q4_kv_layout_check_serve(kQ4KvLayoutKInt8VM4b, {true, 1, 2, 1, false}); })); // --pp 2
    CHECK(refused({true, 1, 1, 2, false}));   // --max-concurrent 2
    CHECK(refused({true, 1, 1, 1, true}));    // vision weights present without --no-vision
    // A mixed pair without kernels is refused before any option is looked at.
    CHECK(throws([&] { q4_kv_layout_check_serve({Q4KvQuant::Int4, Q4KvQuant::Manifold4b}, ok); }));
    CHECK(throws([&] { q4_kv_layout_check_serve({Q4KvQuant::Manifold4b, Q4KvQuant::Int8}, ok); }));

    // Per-side sizing the engine allocates: the K side is the int8 K side, the V side is the manifold_4b V side,
    // and both sides share one scale row size (Qwen4Engine::kv_scale_row).
    for (bool mtp : {false, true}) {
        const Q4KvGeometry g = qwen4_35b_geometry(mtp);
        for (uint64_t seq : std::initializer_list<uint64_t>{1, 4095, 4096, 32768, 131072, k1M}) {
            const Q4KvSlotBytes a = q4_kv_slot_bytes(g, kQ4KvLayoutKInt8VM4b, seq);
            const Q4KvSlotBytes i8 = q4_kv_slot_bytes(g, Q4KvLayout::symmetric(Q4KvQuant::Int8), seq);
            const Q4KvSlotBytes m4 = q4_kv_slot_bytes(g, Q4KvLayout::symmetric(Q4KvQuant::Manifold4b), seq);
            CHECK(a.k == i8.k && a.k_scale == i8.k_scale);
            CHECK(a.v == m4.v && a.v_scale == m4.v_scale);
            CHECK(a.k_scale == a.v_scale);
            CHECK(a.idx == i8.idx);
        }
    }
    CHECK(q4_kv_row(Q4KvQuant::Int8, 256).scale == q4_kv_row(Q4KvQuant::Manifold4b, 256).scale);

    // Largest context on one Arc Pro B70 (30.30 GiB usable, XeBit4.9 18.74 GiB, 1 GiB reserve), capped at Qwen4's
    // max_position_embeddings.
    const uint64_t xebit49 = (uint64_t)std::llround(18.74 * kGiB);
    const uint64_t b70_usable = (uint64_t)std::llround(30.30 * kGiB);
    const uint64_t reserve = 1ULL << 30;
    for (bool mtp : {false, true}) {
        const Q4KvGeometry g = qwen4_35b_geometry(mtp);
        auto fit = [&](Q4KvLayout l) { return q4_kv_max_seq_fit(g, l, xebit49, reserve, b70_usable, k1M); };
        auto fits = [&](Q4KvLayout l, uint64_t seq) {
            return q4_kv_vram_budget(g, l, seq, xebit49, reserve).fits(b70_usable);
        };
        const uint64_t asym = fit(kQ4KvLayoutKInt8VM4b);
        CHECK(asym == k1M);
        CHECK(asym >= k1M);
        for (Q4KvQuant q : {Q4KvQuant::Bf16, Q4KvQuant::Int8}) {
            const Q4KvLayout l = Q4KvLayout::symmetric(q);
            const uint64_t n = fit(l);
            CHECK(n > 0 && n < k1M);  // the symmetric layout does not reach 1M on this card
            CHECK(fits(l, n) && !fits(l, n + 1));  // exact boundary
            std::printf("  B70 max context%s: %-20s %7llu tokens\n", mtp ? " (+MTP)" : "", q4_kv_layout_name(l).c_str(),
                        (unsigned long long)n);
        }
        std::printf("  B70 max context%s: %-20s %7llu tokens (cap 1,048,576)\n", mtp ? " (+MTP)" : "",
                    q4_kv_layout_name(kQ4KvLayoutKInt8VM4b).c_str(), (unsigned long long)asym);
        // Uncapped, k8v4 has headroom past 1M; weights alone over the card fit nothing.
        CHECK(q4_kv_max_seq_fit(g, kQ4KvLayoutKInt8VM4b, xebit49, reserve, b70_usable, 4 * k1M) > k1M);
        CHECK(q4_kv_max_seq_fit(g, kQ4KvLayoutKInt8VM4b, b70_usable, reserve, b70_usable, k1M) == 0);
        CHECK(q4_kv_max_seq_fit(g, kQ4KvLayoutKInt8VM4b, xebit49, reserve, b70_usable, 0) == 0);
    }

    // XE_K8V4_XMX_PREFILL strict 0/1 env parsing (default ON when unset; anything other than "0"/"1" fails closed).
    CHECK(q4_k8v4_xmx_prefill_enabled(nullptr) == true);
    CHECK(q4_k8v4_xmx_prefill_enabled("1") == true);
    CHECK(q4_k8v4_xmx_prefill_enabled("0") == false);
    for (const char* bad : {"", "2", "-1", "true", "false", "yes", "no", "0 ", " 1", "on", "off"}) {
        CHECK(throws([&] { q4_k8v4_xmx_prefill_enabled(bad); }));
    }

    // Dispatch gate: decode and verify (M <= step_decode_rows) stay on exact decode/sparse-s1; prefill uses XMX unless opted out.
    for (int m = 1; m <= 8; ++m) CHECK(!q4_k8v4_use_xmx_prefill(true, m, 8));
    for (int m : {9, 16, 64, 512}) CHECK(q4_k8v4_use_xmx_prefill(true, m, 8));
    for (int m = 1; m <= 16; ++m) CHECK(!q4_k8v4_use_xmx_prefill(true, m, 16));  // verify step up to 16 rows
    CHECK(q4_k8v4_use_xmx_prefill(true, 17, 16));
    for (int m : {1, 8, 9, 16, 512}) CHECK(!q4_k8v4_use_xmx_prefill(false, m, 8));
}

// ------------------------------------------------------------------------------------------------------------
// 7. XMX prefill oracle (mirrors qwen4_qsa_xmx_prefill_v2_ki8_vmf4 vs scalar ki8_vmf4 reference)
// ------------------------------------------------------------------------------------------------------------

static uint16_t f32_to_bf16_bits(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static float bf16_bits_to_f32(uint16_t b) {
    return std::bit_cast<float>((uint32_t)b << 16);
}

// Scalar reference for sparse QSA attention (mirrors qwen4_qsa_sparse_s1_ki8_vmf4 + stage 2).
static std::vector<float> attend_sparse_scalar(const std::vector<float>& q_scaled,
                                               const std::vector<AsymRow>& rows,
                                               const std::vector<int>& sel_groups,
                                               int pos) {
    std::vector<int> toks;
    for (int g : sel_groups) {
        if (g < 0) continue;
        for (int k = 0; k < 4; ++k) toks.push_back(g * 4 + k);
    }
    const int tail_start = ((pos + 1) >> 2) * 4;
    for (int t = tail_start; t <= pos; ++t) toks.push_back(t);

    std::vector<float> o(D, 0.0f);
    float m = -1e30f, l = 0.0f;
    for (int t : toks) {
        const float sc = kernel_score(q_scaled, rows[(size_t)t]);
        const float nm = std::max(m, sc);
        const float alpha = std::exp(m - nm), beta = std::exp(sc - nm);
        for (int d = 0; d < D; ++d) o[d] = std::fma(v_deq(rows[(size_t)t], d), beta, o[d] * alpha);
        l = std::fma(l, alpha, beta);
        m = nm;
    }
    std::vector<float> unrot = fwht(o);
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (float& x : unrot) x *= inv_l;
    return unrot;
}

// Mirrors qwen4_qsa_xmx_prefill_v2_ki8_vmf4 tile schedule, BF16 DPAS QK/PV, K=INT8 (no k_sink),
// V=Manifold4b LUT + 4 BF16 v_sink rows, causal/sparse masks, and fused BF16 SLM FWHT epilogue.
static std::vector<std::vector<float>> xmx_prefill_ki8_vmf4_oracle(
    const std::vector<std::vector<float>>& q_rot_bf16,  // [M][D]
    const std::vector<AsymRow>& rows,
    const std::vector<int>& positions,
    const std::vector<std::vector<int>>& union_g,       // [n_q_tiles][...] when is_sparse
    const std::vector<std::vector<uint8_t>>& union_mask,
    float scale,
    bool is_sparse
) {
    const int M = (int)q_rot_bf16.size();
    std::vector<std::vector<float>> out(M, std::vector<float>(D, 0.0f));
    const int n_q_tiles = (M + 7) / 8;

    for (int wg_q = 0; wg_q < n_q_tiles; ++wg_q) {
        const int m0 = wg_q * 8;
        const int q_cnt = std::min(8, M - m0);
        int pr[8];
        for (int r = 0; r < 8; ++r) pr[r] = (r < q_cnt) ? positions[(size_t)(m0 + r)] : -1;
        const int pos_last = pr[q_cnt - 1];
        int pos_min = pr[0];
        for (int r = 1; r < q_cnt; ++r) pos_min = std::min(pos_min, pr[r]);

        int k_end = 0, n_union = 0, n_main = 0, tail_min = 0, tail_span = 0, n_tiles = 0;
        if (!is_sparse) {
            k_end = pos_last + 1;
            n_tiles = (k_end + 15) >> 4;
        } else {
            n_union = (int)union_g[(size_t)wg_q].size();
            n_main = (n_union + 3) >> 2;
            tail_min = ((pr[0] + 1) >> 2) * 4;
            tail_span = std::min(pos_last - tail_min + 1, 16);
            n_tiles = n_main + ((tail_span > 0) ? 1 : 0);
        }

        // Pre-scaled BF16 Q DPAS A operands.
        std::array<std::array<float, D>, 8> q_dpas{};
        for (int r = 0; r < q_cnt; ++r) {
            for (int d = 0; d < D; ++d) q_dpas[r][d] = bf16_round(q_rot_bf16[(size_t)(m0 + r)][d] * scale);
        }

        std::array<std::array<float, D>, 8> o{};
        std::array<std::array<float, 16>, 8> lp{};
        std::array<float, 8> m_max;
        m_max.fill(-1e29f);

        for (int ti = 0; ti < n_tiles; ++ti) {
            int tok[16];
            uint8_t am[16];
            for (int lane = 0; lane < 16; ++lane) {
                if (is_sparse && ti < n_main) {
                    const int idx = ti * 4 + (lane >> 2);
                    if (idx < n_union) {
                        tok[lane] = (union_g[(size_t)wg_q][(size_t)idx] << 2) + (lane & 3);
                        am[lane] = union_mask[(size_t)wg_q][(size_t)idx];
                    } else {
                        tok[lane] = -1;
                        am[lane] = 0;
                    }
                } else if (!is_sparse) {
                    const int t = ti * 16 + lane;
                    tok[lane] = (t < k_end) ? t : -1;
                    if (ti * 16 + 15 <= pos_min) {
                        am[lane] = 0xFFu;
                    } else if (tok[lane] < 0) {
                        am[lane] = 0u;
                    } else {
                        uint8_t mask = 0;
                        for (int r = 0; r < 8; ++r) if (pr[r] >= 0 && tok[lane] <= pr[r]) mask |= (uint8_t)(1u << r);
                        am[lane] = mask;
                    }
                } else {
                    tok[lane] = (ti == n_main && lane < tail_span) ? (tail_min + lane) : -1;
                    uint8_t mask = 0;
                    if (tok[lane] >= 0) {
                        for (int r = 0; r < 8; ++r) {
                            const int ts = ((pr[r] + 1) >> 2) * 4;
                            if (pr[r] >= 0 && tok[lane] >= ts && tok[lane] <= pr[r]) mask |= (uint8_t)(1u << r);
                        }
                    }
                    am[lane] = mask;
                }
            }

            // QK DPAS (two D-halves summed in FP32, then multiplied by K scale; K has NO sink rows).
            float sc[8][16];
            for (int r = 0; r < 8; ++r) {
                for (int lane = 0; lane < 16; ++lane) {
                    const int t = tok[lane];
                    float dh0 = 0.0f, dh1 = 0.0f;
                    if (t >= 0) {
                        const AsymRow& kr = rows[(size_t)t];
                        for (int d = 0; d < 128; ++d) dh0 = std::fma(q_dpas[r][d], bf16_round((float)kr.k8[d]), dh0);
                        for (int d = 128; d < 256; ++d) dh1 = std::fma(q_dpas[r][d], bf16_round((float)kr.k8[d]), dh1);
                        sc[r][lane] = (dh0 + dh1) * kr.ks;
                    } else {
                        sc[r][lane] = 0.0f;
                    }
                    if (!((am[lane] >> r) & 1u)) sc[r][lane] = -1e30f;
                }
            }

            // Online softmax rescale (per row, uniform across D-halves).
            for (int r = 0; r < 8; ++r) {
                float tile_max = m_max[r];
                for (int lane = 0; lane < 16; ++lane) tile_max = std::max(tile_max, sc[r][lane]);
                if (tile_max > m_max[r]) {
                    const float al = std::exp(m_max[r] - tile_max);
                    m_max[r] = tile_max;
                    for (int d = 0; d < D; ++d) o[r][d] *= al;
                    for (int lane = 0; lane < 16; ++lane) lp[r][lane] *= al;
                }
            }

            // PV DPAS: pb = bf16(p * vs), V from exact BF16 v_sink (0..3) or BF16 LUT of Manifold4b (>= 4).
            for (int r = 0; r < 8; ++r) {
                float pb[16];
                for (int lane = 0; lane < 16; ++lane) {
                    const float p = std::exp(sc[r][lane] - m_max[r]);
                    lp[r][lane] += p;
                    const int t = tok[lane];
                    const float vs = (t >= 4) ? rows[(size_t)t].vs : ((t >= 0) ? 1.0f : 0.0f);
                    pb[lane] = bf16_round(p * vs);
                }
                for (int lane = 0; lane < 16; ++lane) {
                    const int t = tok[lane];
                    if (t < 0) continue;
                    const AsymRow& vr = rows[(size_t)t];
                    for (int d = 0; d < D; ++d) {
                        const float v_bf16 = (t < 4)
                            ? vr.v_sink[d]
                            : bf16_round(kCb4[(vr.v4[v4_byte(d)] >> v4_shift(d)) & 15u]);
                        o[r][d] = std::fma(pb[lane], v_bf16, o[r][d]);
                    }
                }
            }
        }

        // Fused epilogue: normalize -> stage BF16 in SLM -> FWHT-256 -> BF16 store.
        for (int r = 0; r < q_cnt; ++r) {
            float l_sum = 0.0f;
            for (int lane = 0; lane < 16; ++lane) l_sum += lp[r][lane];
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            std::vector<float> staged(D);
            for (int d = 0; d < D; ++d) staged[d] = bf16_round(o[r][d] * inv_l);
            std::vector<float> unrot = fwht(staged);
            for (int d = 0; d < D; ++d) out[(size_t)(m0 + r)][d] = bf16_round(unrot[d]);
        }
    }
    return out;
}

static void test_xmx_prefill_ki8_vmf4_oracle() {
    std::mt19937 rng(202607);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.25f, 4.0f);
    const float scale = 1.0f / 16.0f;

    // 1. Exact SLM staging / LUT bit-identity for K (INT8 -> BF16) and V (Manifold4b LUT + v_sink).
    {
        std::vector<float> kr(D), vr(D);
        for (int d = 0; d < D; ++d) { kr[d] = nd(rng) * 3.0f; vr[d] = nd(rng) * 0.7f; }
        std::vector<AsymRow> tile_rows(16);
        for (int k = 0; k < 16; ++k) {
            std::vector<float> kk(D), vv(D);
            for (int d = 0; d < D; ++d) { kk[d] = nd(rng) * 2.5f; vv[d] = nd(rng) * 0.6f; }
            tile_rows[(size_t)k] = encode_row(fwht(kk), fwht(vv), k);  // k=0..3 have v_sink, k=4..15 use v4
        }

        // K SLM layout: k_slm[sg * 128 + e * 16 + lane] holds BF16 pair (dims 16*sg+2e, 16*sg+2e+1) of key `lane`.
        std::vector<uint32_t> k_slm(2048, 0);
        for (int sg = 0; sg < 16; ++sg) {
            for (int lane = 0; lane < 16; ++lane) {
                for (int e = 0; e < 8; ++e) {
                    const int d0 = 16 * sg + 2 * e;
                    const uint16_t b0 = f32_to_bf16_bits((float)tile_rows[(size_t)lane].k8[d0]);
                    const uint16_t b1 = f32_to_bf16_bits((float)tile_rows[(size_t)lane].k8[d0 + 1]);
                    k_slm[(size_t)(sg * 128 + e * 16 + lane)] = (uint32_t)b0 | ((uint32_t)b1 << 16);
                }
            }
        }
        bool k_slm_ok = true;
        for (int dh = 0; dh < 2; ++dh) {
            for (int n = 0; n < 8; ++n) {
                for (int e = 0; e < 8; ++e) {
                    for (int lane = 0; lane < 16; ++lane) {
                        const uint32_t w = k_slm[(size_t)(dh * 1024 + n * 128 + e * 16 + lane)];
                        const int d0 = dh * 128 + n * 16 + 2 * e;
                        k_slm_ok &= (bf16_bits_to_f32((uint16_t)(w & 0xFFFFu)) == (float)tile_rows[(size_t)lane].k8[d0]);
                        k_slm_ok &= (bf16_bits_to_f32((uint16_t)(w >> 16)) == (float)tile_rows[(size_t)lane].k8[d0 + 1]);
                    }
                }
            }
        }
        CHECK(k_slm_ok);  // INT8 -> BF16 in k_slm is 100% lossless and exact

        // V LUT + SLM layout: v_slm[vh * 1024 + (lane>>1)*128 + vp*16 + (lane&1)*8 + j]
        uint32_t lut[256];
        for (int b = 0; b < 256; ++b) {
            lut[b] = (uint32_t)f32_to_bf16_bits(kCb4[b & 15]) | ((uint32_t)f32_to_bf16_bits(kCb4[b >> 4]) << 16);
        }
        std::vector<uint32_t> v_slm(2048, 0);
        for (int sg = 0; sg < 16; ++sg) {
            const int vp = sg & 7, vh = sg >> 3;
            const int ta = 2 * vp, tb = 2 * vp + 1;
            for (int lane = 0; lane < 16; ++lane) {
                uint32_t pa[4], pb[4];
                auto fill_half = [&](int tk, uint32_t out4[4]) {
                    if (tk < 4) {
                        for (int j = 0; j < 4; ++j) {
                            const int d0 = vh * 128 + lane * 8 + 2 * j;
                            out4[j] = (uint32_t)f32_to_bf16_bits(tile_rows[(size_t)tk].v_sink[d0]) |
                                      ((uint32_t)f32_to_bf16_bits(tile_rows[(size_t)tk].v_sink[d0 + 1]) << 16);
                        }
                    } else {
                        const size_t base = (size_t)vh * 64 + (size_t)lane * 4;
                        for (int j = 0; j < 4; ++j) out4[j] = lut[tile_rows[(size_t)tk].v4[base + (size_t)j]];
                    }
                };
                fill_half(ta, pa);
                fill_half(tb, pb);
                const size_t dst = (size_t)vh * 1024 + (size_t)(lane >> 1) * 128 + (size_t)vp * 16 + (size_t)(lane & 1) * 8;
                for (int j = 0; j < 4; ++j) {
                    v_slm[dst + (size_t)(2 * j)]     = (pa[j] & 0xFFFFu) | (pb[j] << 16);
                    v_slm[dst + (size_t)(2 * j + 1)] = (pa[j] >> 16) | (pb[j] & 0xFFFF0000u);
                }
            }
        }
        bool v_slm_ok = true;
        for (int dh = 0; dh < 2; ++dh) {
            for (int n = 0; n < 8; ++n) {
                for (int vp = 0; vp < 8; ++vp) {
                    for (int lane = 0; lane < 16; ++lane) {
                        const uint32_t w = v_slm[(size_t)(dh * 1024 + n * 128 + vp * 16 + lane)];
                        const int d = dh * 128 + n * 16 + lane;
                        auto want = [&](int tk) {
                            return (tk < 4) ? tile_rows[(size_t)tk].v_sink[d]
                                            : bf16_round(kCb4[(tile_rows[(size_t)tk].v4[v4_byte(d)] >> v4_shift(d)) & 15u]);
                        };
                        v_slm_ok &= (bf16_bits_to_f32((uint16_t)(w & 0xFFFFu)) == want(2 * vp));
                        v_slm_ok &= (bf16_bits_to_f32((uint16_t)(w >> 16)) == want(2 * vp + 1));
                    }
                }
            }
        }
        CHECK(v_slm_ok);
    }

    // Build a 2120-token KV sequence for dense (including sinks & non-16-aligned lengths) and sparse QSA tests.
    const int T = 2120;
    std::vector<float> cs(D);
    for (float& c : cs) c = ud(rng);
    std::vector<AsymRow> rows;
    rows.reserve(T);
    for (int t = 0; t < T; ++t) {
        std::vector<float> k(D), v(D);
        for (int d = 0; d < D; ++d) {
            k[d] = (nd(rng) * ((d % 31 == 0) ? 9.0f : 1.0f)) / cs[d];
            v[d] = nd(rng) * 0.5f;
        }
        rows.push_back(encode_row(fwht(k), fwht(v), t));
    }

    auto make_q = [&](int M) {
        std::vector<std::vector<float>> q(M, std::vector<float>(D));
        for (int m = 0; m < M; ++m) {
            std::vector<float> raw(D);
            for (int d = 0; d < D; ++d) raw[d] = nd(rng) * 1.4f * cs[d];
            std::vector<float> qr = fwht(raw);
            for (int d = 0; d < D; ++d) q[(size_t)m][d] = bf16_round(qr[d]);
        }
        return q;
    };

    auto max_rel_vs_dense = [&](int pos0, int M) {
        const auto q = make_q(M);
        std::vector<int> pos(M);
        for (int m = 0; m < M; ++m) pos[(size_t)m] = pos0 + m;
        const auto xmx = xmx_prefill_ki8_vmf4_oracle(q, rows, pos, {}, {}, scale, false);
        double worst = 0.0;
        for (int m = 0; m < M; ++m) {
            std::vector<float> qs(D);
            for (int d = 0; d < D; ++d) qs[d] = q[(size_t)m][d] * scale;
            const Oml sc = attend_split(qs, rows, 0, pos[(size_t)m] + 1);
            std::vector<double> ref(D);
            for (int d = 0; d < D; ++d) ref[d] = (double)sc.o[d] / (double)sc.l;
            worst = std::max(worst, rel_l2(xmx[(size_t)m], ref));
        }
        return worst;
    };

    // 2. Dense causal: sink-only (M=4), non-8/non-16 aligned crossing sinks (M=19, pos=0..18),
    //    and mid-context non-16-aligned chunk (M=35, pos=13..47) exercising unmasked + causal tiles.
    const double err_sink_only = max_rel_vs_dense(0, 4);
    const double err_dense_19  = max_rel_vs_dense(0, 19);
    const double err_dense_35  = max_rel_vs_dense(13, 35);
    std::printf("  XMX ki8_vmf4 vs scalar dense rel L2: sink-only(4)=%.2e, dense(0..18)=%.2e, dense(13..47)=%.2e\n",
                err_sink_only, err_dense_19, err_dense_35);
    CHECK(err_sink_only < 1.5e-2);
    CHECK(err_dense_19  < 1.5e-2);
    CHECK(err_dense_35  < 1.5e-2);

    // 3. Sparse QSA top-k union + causal tail (M=19 non-8-aligned, pos=2050..2068, includes group 0 sinks,
    //    partial union tiles, and tail lengths 0, 1, 2, 3).
    {
        const int pos0 = 2050, M = 19;
        const auto q = make_q(M);
        std::vector<int> pos(M);
        for (int m = 0; m < M; ++m) pos[(size_t)m] = pos0 + m;
        // Each query selects 24 valid groups (some shared, group 0 included on even rows, plus -1 padding).
        std::vector<std::vector<int>> sel((size_t)M);
        for (int m = 0; m < M; ++m) {
            const int max_g = (pos[(size_t)m] + 1) >> 2;
            std::vector<int> gs;
            if ((m & 1) == 0) gs.push_back(0);  // sink group 0..3
            gs.push_back(1);
            gs.push_back(max_g - 1);
            while ((int)gs.size() < 24) {
                const int g = (int)(rng() % (unsigned)max_g);
                if (std::find(gs.begin(), gs.end(), g) == gs.end()) gs.push_back(g);
            }
            std::sort(gs.begin(), gs.end());
            gs.push_back(-1);  // verify -1 sentinel handling
            sel[(size_t)m] = std::move(gs);
        }

        // Build per-8-row tile union (mirrors qwen4_qsa_tile8_union).
        const int n_q_tiles = (M + 7) / 8;
        std::vector<std::vector<int>> union_g((size_t)n_q_tiles);
        std::vector<std::vector<uint8_t>> union_mask((size_t)n_q_tiles);
        for (int wg = 0; wg < n_q_tiles; ++wg) {
            const int m0 = wg * 8;
            const int q_cnt = std::min(8, M - m0);
            std::vector<int> all_g;
            for (int r = 0; r < q_cnt; ++r) {
                for (int g : sel[(size_t)(m0 + r)]) if (g >= 0) all_g.push_back(g);
            }
            std::sort(all_g.begin(), all_g.end());
            all_g.erase(std::unique(all_g.begin(), all_g.end()), all_g.end());
            for (int g : all_g) {
                uint8_t mask = 0;
                for (int r = 0; r < q_cnt; ++r) {
                    const auto& s = sel[(size_t)(m0 + r)];
                    if (std::find(s.begin(), s.end(), g) != s.end()) mask |= (uint8_t)(1u << r);
                }
                union_g[(size_t)wg].push_back(g);
                union_mask[(size_t)wg].push_back(mask);
            }
        }

        const auto xmx = xmx_prefill_ki8_vmf4_oracle(q, rows, pos, union_g, union_mask, scale, true);
        double worst_sparse = 0.0;
        for (int m = 0; m < M; ++m) {
            std::vector<float> qs(D);
            for (int d = 0; d < D; ++d) qs[d] = q[(size_t)m][d] * scale;
            const auto sc = attend_sparse_scalar(qs, rows, sel[(size_t)m], pos[(size_t)m]);
            std::vector<double> ref(sc.begin(), sc.end());
            worst_sparse = std::max(worst_sparse, rel_l2(xmx[(size_t)m], ref));
        }
        std::printf("  XMX ki8_vmf4 vs scalar sparse QSA (M=%d, pos=%d..%d) rel L2: %.2e\n",
                    M, pos0, pos0 + M - 1, worst_sparse);
        CHECK(worst_sparse < 1.5e-2);
    }
}

static void test_auto_int8_kv_policy() {
    const Q4KvLayout bf16 = Q4KvLayout::symmetric(Q4KvQuant::Bf16);
    const Q4KvLayout int4 = Q4KvLayout::symmetric(Q4KvQuant::Int4);
    // Resident UMA iGPU defaults to INT8 KV across contexts unless --kv-quant is explicit.
    CHECK(q4_should_auto_int8_kv(false, bf16, false, true, 16384, true));
    CHECK(q4_should_auto_int8_kv(false, bf16, false, true, 131072, true));
    CHECK(q4_should_auto_int8_kv(false, bf16, true, true, 16384, true));
    CHECK(!q4_should_auto_int8_kv(true, bf16, false, true, 131072, true));
    CHECK(!q4_should_auto_int8_kv(false, int4, false, true, 131072, true));
    CHECK(!q4_should_auto_int8_kv(false, kQ4KvLayoutKInt8VM4b, false, true, 131072, true));
    CHECK(!q4_should_auto_int8_kv(false, bf16, false, true, 131072, false));
    // Discrete GPU defaults are unchanged: BF16 when resident, INT8 only for MoE offload >= 32K.
    CHECK(!q4_should_auto_int8_kv(false, bf16, false, false, 131072, true));
    CHECK(!q4_should_auto_int8_kv(false, bf16, true, false, 16384, true));
    CHECK(q4_should_auto_int8_kv(false, bf16, true, false, 32768, true));
    CHECK(!q4_should_auto_int8_kv(true, bf16, true, false, 32768, true));
}

int main() {
    std::printf("[1/8] geometry, slot bytes, 1M budget\n");
    test_geometry_and_budget();
    std::printf("[2/8] snapshot v2\n");
    test_snapshot_v2();
    std::printf("[3/8] K=int8 / V=manifold_4b oracle\n");
    test_asymmetric_oracle();
    std::printf("[4/8] BF16 directed rounding\n");
    test_bf16_directed_rounding();
    std::printf("[5/8] Quest envelope admissibility\n");
    test_quest_admissible();
    std::printf("[6/8] engine wiring contract: CLI, serve guards, per-side sizing, B70 max context, env switch\n");
    test_engine_wiring_contract();
    std::printf("[7/8] XMX prefill ki8_vmf4 oracle (dense, sinks, non-16-aligned, sparse QSA)\n");
    test_xmx_prefill_ki8_vmf4_oracle();
    std::printf("[8/8] Qwen4 auto INT8 KV policy (UMA iGPU and MoE offload)\n");
    test_auto_int8_kv_policy();
    if (g_fail == 0) std::printf("ALL PASSED: %d checks passed, 0 failed\n", g_pass);
    else std::printf("FAILED: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
