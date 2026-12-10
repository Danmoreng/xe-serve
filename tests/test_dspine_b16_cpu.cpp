// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU checks for the DSpine / DFlash B = 16 drafter contracts of all three DFlash drafter families
// (Qwen4 DFlash-2, Qwen3.5/3.8 hybrid DFlash-2, dense Gemma-4 DFlash). No GPU.
//
// Compile & run from the repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_dspine_b16_cpu.cpp -o /tmp/test_dspine_b16_cpu && /tmp/test_dspine_b16_cpu
//
//   1. inv_rows: the 16-bit mask for every B in 1..16; at B = 16 an unmasked key takes the fast path, while the
//      8-row form (0 at B = 16) would send every tile down the masked path. Full tile sweeps check that the fast
//      path never skips a mask a row needs. The m16 kernel source uses the same expression.
//   2. Ping-pong residual: layer buffers never alias across L adjacent layers, and the injection epilogue gives
//      the same bits in every work-group order (the in-place form does not).
//   3. INT8 drafter KV: round trip error bound per element and the exact bytes per propose pass.
//   4. ReplaySSM selective commit: over 200 random draft trees and blocks the replayed state equals serial
//      execution of the accepted tokens exactly; invalid row vectors throw.
//   5. dspine_config: the one parser all three families call accepts exactly the declared form and refuses the rest.
//   6. 8-row slices: 9..16-row blocks run the 8-row projection / head kernels as slices that cover every row once,
//      give each row the bits of an 8-row launch, and leave B <= 8 as the single launch it always was.
//   7. Per-family rules: drafter rows, drafts per round and INT8 ring bytes for Qwen4, Qwen3 hybrid and Gemma-4.
//   8. Qwen3 hybrid / Gemma-4 injection schedule: dflash2_add_rmsnorm_inj_bf16 with the ping-pong buffers each
//      drafter binds gives the reference bits in every work-group order; inj = 0 in place is the plain add.
//   9. DSpine-M16 projections: strict XE_DF_M16_PROJ parsing (unset/empty/1/0, invalid throws) and exact int32 +
//      BF16 bit-for-bit parity between single-pass M=9..16 (nosplit, ks8, ks16) and 2x M=8 split slices.

#include "dspine_b16.hpp"
#include "json_mini.hpp"
#include "replay_ssm_commit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_fail;
}

// ---------------------------------------------------------------------------------------------------------------
// 1. inv_rows

// The 8-row kernel's fast-path test, (am | inv_rows) == 0xFF, applied to a 16-bit key mask.
bool legacy_unmasked(uint32_t am, int B) { return (am | dflash_inv_rows8(B)) == 0xFFu; }

void test_inv_rows() {
    bool all_ok = true;
    for (int B = 1; B <= 16; ++B) {
        uint32_t want = 0;
        for (int r = B; r < 16; ++r) want |= 1u << r;
        if (dspine_inv_rows16(B) != want) {
            all_ok = false;
            std::printf("  B=%d inv_rows16=0x%04x want 0x%04x\n", B, dspine_inv_rows16(B), want);
        }
        // A key every existing row may attend: both halves of the m16 kernel skip the masked path.
        const uint32_t full = (2u << (B - 1)) - 1u;
        if (!dspine_half_unmasked(full, B, 0) || !dspine_half_unmasked(full, B, 1)) {
            all_ok = false;
            std::printf("  B=%d: fully visible key takes the masked path\n", B);
        }
        // The 8-row kernel's form matches the low byte for B <= 8, so the low half is the same test there.
        if (B <= 8 && dflash_inv_rows8(B) != (dspine_inv_rows16(B) & 0xFFu)) all_ok = false;
    }
    check(all_ok, "inv_rows16: exact mask and unmasked fast path for every B in 1..16");
    check(dspine_inv_rows16(16) == 0u && dspine_half_unmasked(0xFFFFu, 16, 0) && dspine_half_unmasked(0xFFFFu, 16, 1),
          "B=16: inv_rows16 == 0 with a full 16-bit key mask is the fast path");
    // Context key every row may attend, at B = 16 (4 context keys, then the block).
    const uint32_t full16 = dspine_key_mask(0, 0, 4, 20, 4, 16, 2048, false);
    check(full16 == 0xFFFFu && dflash_inv_rows8(16) == 0u && !legacy_unmasked(full16, 16),
          "B=16 landmine: the 8-row form compares 0xFFFF against 0xFF, so every tile would be masked");
}

struct SweepResult {
    int tiles = 0;
    int masked_halves = 0;
    int legacy_masked = 0;
    bool sound = true; // the fast path never skipped a needed mask
};

// Walks every 16-key tile of one block attention call the way q4df_block_attn_m16_body does.
SweepResult sweep(int anchor_pos, int B, int window, bool causal) {
    SweepResult res;
    const int c_lo_min = std::max(0, anchor_pos - (window - 1));
    const int n_ctx = std::max(0, anchor_pos - c_lo_min);
    const int n_tot = n_ctx + B;
    const int n_tiles = (n_tot + 15) / 16;
    for (int ti = 0; ti < n_tiles; ++ti) {
        ++res.tiles;
        bool legacy = false;
        for (int half = 0; half < 2; ++half) {
            if (8 * half >= B) continue; // the SG of an empty half owns no rows
            bool ballot = false;
            for (int lane = 0; lane < 16; ++lane) {
                const uint32_t am = dspine_key_mask(ti * 16 + lane, c_lo_min, n_ctx, n_tot, anchor_pos, B, window, causal);
                if (!dspine_half_unmasked(am, B, half)) ballot = true;
                if (!legacy_unmasked(am, B)) legacy = true;
            }
            if (ballot) {
                ++res.masked_halves;
                continue;
            }
            // Fast path taken: every existing row of this half must see every lane's key.
            for (int lane = 0; lane < 16; ++lane) {
                const uint32_t am = dspine_key_mask(ti * 16 + lane, c_lo_min, n_ctx, n_tot, anchor_pos, B, window, causal);
                for (int r = 8 * half; r < std::min(B, 8 * half + 8); ++r) {
                    if (((am >> r) & 1u) == 0u) res.sound = false;
                }
            }
        }
        if (legacy) ++res.legacy_masked;
    }
    return res;
}

void test_mask_sweeps() {
    bool sound = true;
    for (int B = 1; B <= 16; ++B) {
        for (const int window : {7, 64, 2048}) {
            for (const int anchor : {0, 1, 5, 63, 64, 100, 2047, 2048, 5000}) {
                for (const bool causal : {false, true}) sound = sound && sweep(anchor, B, window, causal).sound;
            }
        }
    }
    check(sound, "fast path never skips a mask: B 1..16 x windows x anchors x causal");

    // B = 16, 2048-key window deep in the context: only the tiles at the window edge and the block need masking.
    const SweepResult r = sweep(5000, 16, 2048, true);
    std::printf("  B=16 window=2048 anchor=5000: %d tiles, %d masked SG halves (16-bit), %d masked tiles (8-bit form)\n",
                r.tiles, r.masked_halves, r.legacy_masked);
    check(r.masked_halves <= 4 && r.legacy_masked == r.tiles,
          "B=16: 16-bit form masks <= 4 SG halves; the 8-bit form masks every tile");
}

void test_kernel_source() {
    std::ifstream f("kernels/qwen4_dflash2.cl");
    if (!f) {
        check(false, "kernels/qwen4_dflash2.cl readable (run from the repository root)");
        return;
    }
    const std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t body = src.find("inline void q4df_block_attn_m16_body(");
    const size_t body_end = src.find("kernel void q4df_block_attn_xmx_m16_bf16(");
    check(src.find("return (0xFFFFu << B) & 0xFFFFu;") != std::string::npos,
          "kernel q4df_inv_rows16 is (0xFFFFu << B) & 0xFFFFu");
    check(body != std::string::npos && body_end != std::string::npos && body < body_end &&
              src.find("q4df_inv_rows16(B)", body) < body_end && src.find("0xFFu << B", body) > body_end,
          "q4df_block_attn_m16_body uses q4df_inv_rows16 and not the 8-bit form");
    check(src.find("kernel void q4df_block_attn_xmx_bf16(") != std::string::npos &&
              src.find("const uint inv_rows = (0xFFu << B) & 0xFFu;") != std::string::npos,
          "8-row q4df_block_attn_xmx_bf16 kept unchanged as the B <= 8 control");
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Ping-pong residual

uint16_t rnd_bf16(std::mt19937& g, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return dspine_f32_to_bf16(d(g));
}

// One launch of q4df_gconv_post_add_rmsnorm_inj_bf16 (residual part), one work-group per row, in `order`.
void run_epilogue(std::vector<uint16_t>& buf_all, int h_in, int h_out, int src, const std::vector<uint16_t>& delta,
                  const std::vector<uint16_t>& gate, bool inj, int B, int H, const std::vector<int>& order) {
    auto at = [&](int b, int r, int c) -> uint16_t& { return buf_all[((size_t)b * B + r) * H + c]; };
    for (const int p : order) {
        for (int c = 0; c < H; ++c) {
            const bool use = inj && p >= 1;
            const uint16_t s = use ? at(src, p - 1, c) : 0;
            at(h_out, p, c) = dspine_inj_residual(at(h_in, p, c), delta[(size_t)p * H + c], gate[c], s, use);
        }
    }
}

void test_ping_pong() {
    bool alias_ok = true;
    for (int L = 1; L <= 8; ++L) {
        if (dspine_layer_bufs(0).layer_in != 0) alias_ok = false; // the H2D lands in buffer 0
        for (int l = 0; l < L; ++l) {
            const DspineLayerBufs b = dspine_layer_bufs(l);
            if (b.layer_in == b.layer_out || b.layer_in < 0 || b.layer_in > 1 || b.layer_out < 0 || b.layer_out > 1) alias_ok = false;
            if (l > 0 && b.layer_in != dspine_layer_bufs(l - 1).layer_out) alias_ok = false;
        }
        if (dspine_final_buf(L) != dspine_layer_bufs(L - 1).layer_out) alias_ok = false;
    }
    check(alias_ok, "ping-pong: injection source never aliases the written residual, L = 1..8 adjacent layers");

    const int B = 16, H = 64, L = 5;
    std::mt19937 g(1234);
    std::vector<uint16_t> h0((size_t)B * H), gate((size_t)H);
    std::vector<std::vector<uint16_t>> d_attn(L, std::vector<uint16_t>((size_t)B * H)), d_mlp = d_attn;
    for (auto& v : h0) v = rnd_bf16(g, -2.0f, 2.0f);
    for (auto& v : gate) v = rnd_bf16(g, 0.2f, 1.5f);
    for (int l = 0; l < L; ++l) {
        for (auto& v : d_attn[l]) v = rnd_bf16(g, -1.0f, 1.0f);
        for (auto& v : d_mlp[l]) v = rnd_bf16(g, -1.0f, 1.0f);
    }

    // Reference: h[l][i] = h[l-1][i] + attn + mlp + g * h[l-1][i-1], from a frozen copy of the layer input.
    std::vector<uint16_t> ref = h0;
    for (int l = 0; l < L; ++l) {
        const std::vector<uint16_t> in = ref;
        for (int p = 0; p < B; ++p) {
            for (int c = 0; c < H; ++c) {
                const size_t i = (size_t)p * H + c;
                const uint16_t a = dspine_inj_residual(in[i], d_attn[l][i], gate[c], 0, false);
                ref[i] = dspine_inj_residual(a, d_mlp[l][i], gate[c], p >= 1 ? in[i - H] : 0, p >= 1);
            }
        }
    }

    std::vector<std::vector<int>> orders;
    std::vector<int> fwd(B);
    std::iota(fwd.begin(), fwd.end(), 0);
    orders.push_back(fwd);
    orders.emplace_back(fwd.rbegin(), fwd.rend());
    for (int k = 0; k < 48; ++k) {
        std::vector<int> o = fwd;
        std::shuffle(o.begin(), o.end(), g);
        orders.push_back(o);
    }

    bool pp_ok = true;
    std::vector<std::vector<uint16_t>> inplace_results;
    for (const auto& order : orders) {
        // Ping-pong: buffers 0 / 1 exactly as enqueue_propose binds them.
        std::vector<uint16_t> bufs((size_t)2 * B * H, 0);
        std::copy(h0.begin(), h0.end(), bufs.begin());
        for (int l = 0; l < L; ++l) {
            const DspineLayerBufs b = dspine_layer_bufs(l);
            run_epilogue(bufs, b.layer_in, b.layer_out, b.layer_in, d_attn[l], gate, false, B, H, order);
            run_epilogue(bufs, b.layer_out, b.layer_out, b.layer_in, d_mlp[l], gate, true, B, H, order);
        }
        const size_t off = (size_t)dspine_final_buf(L) * B * H;
        if (!std::equal(ref.begin(), ref.end(), bufs.begin() + (long)off)) pp_ok = false;

        // In-place (the race): one buffer is residual and injection source at once.
        std::vector<uint16_t> one = h0;
        for (int l = 0; l < L; ++l) {
            run_epilogue(one, 0, 0, 0, d_attn[l], gate, false, B, H, order);
            run_epilogue(one, 0, 0, 0, d_mlp[l], gate, true, B, H, order);
        }
        inplace_results.push_back(one);
    }
    check(pp_ok, "ping-pong epilogue: identical bits to the reference in all 50 work-group orders");
    int distinct = 0;
    for (size_t i = 1; i < inplace_results.size(); ++i) distinct += inplace_results[i] != inplace_results[0];
    std::printf("  in-place control: %d of %zu orders differ from forward order\n", distinct, inplace_results.size() - 1);
    check(distinct > 0, "in-place control depends on work-group order (the race the ping-pong removes)");
}

// ---------------------------------------------------------------------------------------------------------------
// 3. INT8 drafter KV

void test_kv_int8() {
    std::mt19937 g(77);
    const int D = 128;
    bool bound_ok = true, range_ok = true, peak_ok = true;
    double worst_rel = 0.0;
    for (int trial = 0; trial < 2000; ++trial) {
        std::vector<float> row(D);
        const float mag = std::ldexp(1.0f, (int)(g() % 20) - 10);
        std::normal_distribution<float> nd(0.0f, mag);
        for (auto& x : row) x = dspine_bf16(dspine_f32_to_bf16(nd(g)));
        if (trial % 7 == 0) row[(size_t)(g() % D)] *= 40.0f; // outlier channel
        const float s = dspine_kv_i8_scale(row.data(), D);
        float amax = 0.0f;
        for (float x : row) amax = std::max(amax, std::fabs(x));
        for (int i = 0; i < D; ++i) {
            const int8_t q = dspine_kv_i8_quant(row[(size_t)i], s);
            if (q == -128) range_ok = false;
            const float back = dspine_bf16(dspine_kv_i8_dequant_bf16(q, s));
            // half a quantization step plus the BF16 rounding of the dequantized value
            const float err = std::fabs(back - row[(size_t)i]);
            const float bound = 0.5f * s * (1.0f + 1e-5f) + std::fabs(back) * (1.0f / 256.0f);
            if (err > bound) bound_ok = false;
            worst_rel = std::max(worst_rel, (double)err / (double)amax);
            if (std::fabs(row[(size_t)i]) == amax && std::abs((int)q) != 127) peak_ok = false;
        }
    }
    std::printf("  worst |x - dequant(x)| / amax over 2000 rows: %.5f (bound 1/254 + bf16 = %.5f)\n", worst_rel,
                1.0 / 254.0 + 1.0 / 256.0);
    check(bound_ok && range_ok, "INT8 KV: every element within half a step + BF16 rounding, q in [-127, 127]");
    check(peak_ok, "INT8 KV: the amax element maps to +-127");

    std::vector<float> zero(D, 0.0f);
    const float sz = dspine_kv_i8_scale(zero.data(), D);
    check(sz == 0.0f && dspine_kv_i8_quant(0.0f, sz) == 0 && dspine_kv_i8_quant(1.0f, sz) == 0 &&
              dspine_kv_i8_dequant_bf16(0, sz) == 0,
          "INT8 KV: an all-zero row has scale 0 and reads back 0");

    // DSpine geometry: window 8192, 5 layers, 8 kv heads = 4096 B per position per layer at BF16, 20,480 B per
    // position over 5 layers (the 167.8 MB per pass of the W3 spec; its "8192 B per layer" line implies 16 heads
    // and 335.5 MB, which contradicts its own total).
    const DraftKvPassBytes bf = draft_kv_pass_bytes(8192, 5, 8, 128, false);
    const DraftKvPassBytes i8 = draft_kv_pass_bytes(8192, 5, 8, 128, true);
    std::printf("  DSpine KV per pass: BF16 %llu B (%.1f MB), INT8 %llu B + %llu B scales (%.1f MB)\n",
                (unsigned long long)bf.total(), bf.total() / 1e6, (unsigned long long)i8.data,
                (unsigned long long)i8.scales, i8.total() / 1e6);
    check(bf.data == 167772160ull && bf.scales == 0 && i8.data == 83886080ull && i8.scales == 2621440ull &&
              i8.data * 2 == bf.data,
          "INT8 KV bytes: 167,772,160 -> 83,886,080 data + 2,621,440 scales per pass");
    const DraftKvPassBytes q4 = draft_kv_pass_bytes(2048, 5, 2, 128, false);
    check(q4.total() == 10485760ull, "Qwen4 DFlash-2 drafter (Hkv=2, window 2048): 10,485,760 B per pass at BF16");
}

// ---------------------------------------------------------------------------------------------------------------
// 4. ReplaySSM selective commit

constexpr int kDk = 8, kDv = 6, kConvW = 4;

std::vector<float> token_raw(int tok) {
    std::mt19937 g(0x9E3779B9u ^ (uint32_t)tok);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(kDk + kDv);
    for (auto& x : v) x = d(g);
    return v;
}
float token_alpha(int tok) { return 0.6f + 0.35f * (float)((tok * 37) % 101) / 100.0f; }
float token_beta(int tok) { return 0.05f + 0.9f * (float)((tok * 53) % 97) / 96.0f; }

ReplaySsmRef make_ref() {
    std::mt19937 g(5);
    std::uniform_real_distribution<float> d(-0.7f, 0.7f);
    std::vector<float> taps((size_t)kConvW * (kDk + kDv));
    for (auto& x : taps) x = d(g);
    return ReplaySsmRef(kDk, kDv, kConvW, taps);
}

bool same_state(const ReplaySsmRef& a, const ReplaySsmRef& b, float* max_abs) {
    float m = 0.0f;
    for (size_t i = 0; i < a.S.size(); ++i) m = std::max(m, std::fabs(a.S[i] - b.S[i]));
    for (size_t i = 0; i < a.ring.size(); ++i) m = std::max(m, std::fabs(a.ring[i] - b.ring[i]));
    if (max_abs) *max_abs = m;
    return std::memcmp(a.S.data(), b.S.data(), a.S.size() * sizeof(float)) == 0 &&
           std::memcmp(a.ring.data(), b.ring.data(), a.ring.size() * sizeof(float)) == 0;
}

bool throws(int n_commit, const int* rows, int n_rows, int n_verify, const int* parent) {
    try {
        (void)replay_commit_rows(n_commit, rows, n_rows, n_verify, parent);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void test_replay_ssm() {
    std::mt19937 g(2026);
    ReplaySsmRef warm = make_ref();
    for (int t = 0; t < 9; ++t) { // committed history: non-zero ring and S
        const auto raw = token_raw(1000 + t);
        warm.step(raw.data(), token_alpha(1000 + t), token_beta(1000 + t));
    }

    int trials = 0, exact = 0, linear_differs = 0, linear_rejected = 0, sibling_rejected = 0, off_prefix = 0;
    float worst = 0.0f;
    for (int trial = 0; trial < 200; ++trial) {
        const bool block = (trial % 4 == 0);
        const int M = 2 + (int)(g() % (kQ4DraftMaxRows - 1)); // 2..16 verify rows
        std::vector<int> parent((size_t)M), tok((size_t)M);
        parent[0] = -1;
        for (int i = 1; i < M; ++i) parent[(size_t)i] = block ? i - 1 : (int)(g() % (uint32_t)i);
        for (int i = 0; i < M; ++i) tok[(size_t)i] = (int)(g() % 50000);

        // Verify-time saves: per row, its own token's raw conv input and gates.
        std::vector<float> raw_save, ab_save;
        for (int i = 0; i < M; ++i) {
            const auto r = token_raw(tok[(size_t)i]);
            raw_save.insert(raw_save.end(), r.begin(), r.end());
            ab_save.push_back(token_alpha(tok[(size_t)i]));
            ab_save.push_back(token_beta(tok[(size_t)i]));
        }

        // Accepted path: root .. a random node.
        std::vector<int> path;
        for (int n = (int)(g() % (uint32_t)M); n != -1; n = parent[(size_t)n]) path.push_back(n);
        std::reverse(path.begin(), path.end());
        const int n = (int)path.size();

        ReplaySsmRef replay = warm;
        if (block) replay.commit(n, nullptr, 0, M, nullptr, raw_save, ab_save);
        else replay.commit(n, path.data(), n, M, parent.data(), raw_save, ab_save);

        ReplaySsmRef serial = warm;
        for (const int r : path) {
            const auto raw = token_raw(tok[(size_t)r]);
            serial.step(raw.data(), token_alpha(tok[(size_t)r]), token_beta(tok[(size_t)r]));
        }
        float md = 0.0f;
        ++trials;
        if (same_state(replay, serial, &md)) ++exact;
        worst = std::max(worst, md);

        // Controls on trees whose accepted path is not the row prefix 0..n-1.
        bool prefix = true;
        for (int j = 0; j < n; ++j) prefix = prefix && path[(size_t)j] == j;
        if (!block && !prefix) {
            ++off_prefix;
            linear_rejected += throws(n, nullptr, 0, M, parent.data());
            ReplaySsmRef lin = warm; // what an implicit linear replay would have committed
            for (int r = 0; r < n; ++r) lin.step(raw_save.data() + (size_t)r * (kDk + kDv), ab_save[(size_t)2 * r], ab_save[(size_t)2 * r + 1]);
            linear_differs += !same_state(lin, serial, nullptr);
        }
        // A rejected sibling in place of an accepted row must be refused.
        if (!block && n >= 2) {
            for (int s = 1; s < M; ++s) {
                if (s != path[(size_t)n - 1] && parent[(size_t)s] == parent[(size_t)path[(size_t)n - 1]]) {
                    std::vector<int> bad = path;
                    bad[(size_t)n - 1] = s;
                    bad.push_back(path[(size_t)n - 1]);
                    sibling_rejected += throws(n + 1, bad.data(), n + 1, M, parent.data());
                    break;
                }
            }
        }
    }
    std::printf("  %d trials (trees + blocks), %d bit-exact, max |replay - serial| = %g; %d off-prefix trees: linear "
                "commit rejected %d, would differ %d; sibling paths rejected %d\n",
                trials, exact, (double)worst, off_prefix, linear_rejected, linear_differs, sibling_rejected);
    check(trials >= 100 && exact == trials && worst == 0.0f,
          "ReplaySSM: replayed GDN state == serial accepted tokens to 0.0f over 200 random trees/blocks");
    check(off_prefix > 0 && linear_rejected == off_prefix && linear_differs > 0,
          "ReplaySSM: linear commit over a branched path is rejected (it would corrupt S)");
    check(sibling_rejected > 0, "ReplaySSM: a path through a rejected sibling is rejected");

    // Chain invariance: rows == nullptr and rows == {0..n-1} replay the same bits.
    bool chain_ok = true;
    for (int n = 0; n <= kQ4DraftMaxRows; ++n) {
        const int M = kQ4DraftMaxRows;
        std::vector<float> raw_save, ab_save;
        for (int i = 0; i < M; ++i) {
            const auto r = token_raw(7 * i + 3);
            raw_save.insert(raw_save.end(), r.begin(), r.end());
            ab_save.push_back(token_alpha(7 * i + 3));
            ab_save.push_back(token_beta(7 * i + 3));
        }
        std::vector<int> rows((size_t)n);
        std::iota(rows.begin(), rows.end(), 0);
        ReplaySsmRef a = warm, b = warm;
        a.commit(n, nullptr, 0, M, nullptr, raw_save, ab_save);
        b.commit(n, rows.data(), n, M, nullptr, raw_save, ab_save);
        chain_ok = chain_ok && same_state(a, b, nullptr);
    }
    check(chain_ok, "ReplaySSM chain invariance: rows {0..n-1} == implicit linear commit, n = 0..16");

    const int par[5] = {-1, 0, 0, 1, 2};
    const int dup[2] = {0, 0}, oor[2] = {0, 9}, skip[2] = {0, 3}, noroot[2] = {1, 3}, ok[3] = {0, 2, 4}, gap[2] = {0, 2};
    check(throws(2, dup, 2, 5, par) && throws(2, oor, 2, 5, par) && throws(2, skip, 2, 5, par) &&
              throws(2, noroot, 2, 5, par) && throws(2, gap, 2, 5, nullptr) && throws(3, ok, 2, 5, par) &&
              throws(6, nullptr, 0, 5, nullptr) && throws(1, nullptr, 1, 5, nullptr) && !throws(3, ok, 3, 5, par),
          "ReplaySSM rows contract: duplicates, out of range, skipped depth, no root, block gaps and count mismatches throw");
}


// ---------------------------------------------------------------------------------------------------------------
// 5. dspine_config parser (Qwen4, Qwen3 hybrid and Gemma-4 drafters call the same function)

bool parse_throws(const std::string& json) {
    try {
        (void)parse_dspine_config(JsonParser::parse(json), "test");
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

void test_dspine_config() {
    const DspineConfig none = parse_dspine_config(JsonParser::parse(R"({"block_size": 16})"), "test");
    check(!none.inject() && none.gate_tensor.empty(), "dspine_config absent: no injection (DFlash / DFlash-2)");
    const DspineConfig ok = parse_dspine_config(
        JsonParser::parse(R"({"dspine_config": {"transfer": "elementwise_gate", "gate_tensor": "layers.{l}.spine_gate"}})"),
        "test");
    check(ok.inject() && ok.gate_tensor == "layers.{l}.spine_gate" &&
              dspine_gate_name(ok.gate_tensor, 0) == "layers.0.spine_gate" &&
              dspine_gate_name(ok.gate_tensor, 12) == "layers.12.spine_gate",
          "dspine_config elementwise_gate: gate tensor per layer is the {l} pattern with l substituted");
    check(parse_throws(R"({"dspine_config": 1})") &&
              parse_throws(R"({"dspine_config": {"gate_tensor": "layers.{l}.g"}})") &&
              parse_throws(R"({"dspine_config": {"transfer": "lowrank", "gate_tensor": "layers.{l}.g"}})") &&
              parse_throws(R"({"dspine_config": {"transfer": "elementwise_gate"}})") &&
              parse_throws(R"({"dspine_config": {"transfer": "elementwise_gate", "gate_tensor": "layers.g"}})") &&
              parse_throws(R"({"dspine_config": {"transfer": "elementwise_gate", "gate_tensor": "l.{l}.{l}"}})") &&
              parse_throws(R"({"dspine_config": {"transfer": "elementwise_gate", "gate_tensor": 3}})") &&
              parse_throws(R"({"dspine_config": {"transfer": "elementwise_gate", "gate_tensor": "layers.{l}.g", "rank": 8}})"),
          "dspine_config refuses: non-object, missing/unknown transfer, missing/non-string gate, {l} count != 1, extra keys");
}

// ---------------------------------------------------------------------------------------------------------------
// 6. 8-row slices

// Host model of one 8-row INT8 projection launch (q4df_i8_dpas_m8_*): y[r][n] = bf16(sum_k x[r][k] w[n][k] * sx[r] * ws[n]).
// It handles at most 8 rows, like the kernels; the slice caller passes offset row pointers.
void i8_launch(const int8_t* x, const float* sx, const std::vector<int8_t>& w, const std::vector<float>& ws,
               uint16_t* y, int m, int N, int K) {
    if (m < 1 || m > kDraftSliceRows) throw std::logic_error("8-row kernel launched with m outside 1..8");
    for (int r = 0; r < m; ++r) {
        for (int n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) acc += (int32_t)x[(size_t)r * K + k] * (int32_t)w[(size_t)n * K + k];
            y[(size_t)r * N + n] = dspine_f32_to_bf16((float)acc * sx[r] * ws[(size_t)n]);
        }
    }
}

void test_row_slices() {
    bool cover_ok = true, single_ok = true;
    for (int B = 1; B <= kQ4DraftMaxRows; ++B) {
        std::vector<int> hits((size_t)B, 0);
        int calls = 0, next = 0;
        bool order_ok = true;
        for_each_row_slice(B, [&](int r0, int m) {
            ++calls;
            if (r0 != next || m < 1 || m > kDraftSliceRows) order_ok = false;
            for (int r = r0; r < r0 + m && r < B; ++r) ++hits[(size_t)r];
            next = r0 + m;
        });
        cover_ok = cover_ok && order_ok && next == B && std::all_of(hits.begin(), hits.end(), [](int h) { return h == 1; });
        if (B <= kDraftSliceRows) single_ok = single_ok && calls == 1;
        else cover_ok = cover_ok && calls == 2;
    }
    check(cover_ok, "row slices: B = 1..16 covered once, ascending, <= 8 rows per launch, 2 launches for B = 9..16");
    check(single_ok, "row slices: B <= 8 is one launch (0, B), the launch the 8-row drafter issued");

    std::mt19937 g(99);
    const int N = 48, K = 64;
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> sc(0.001f, 0.05f);
    std::vector<int8_t> w((size_t)N * K), x((size_t)kQ4DraftMaxRows * K);
    std::vector<float> ws((size_t)N), sx((size_t)kQ4DraftMaxRows);
    for (auto& v : w) v = (int8_t)q(g);
    for (auto& v : x) v = (int8_t)q(g);
    for (auto& v : ws) v = sc(g);
    for (auto& v : sx) v = sc(g);
    bool bits_ok = true;
    for (int B = 1; B <= kQ4DraftMaxRows; ++B) {
        std::vector<uint16_t> sliced((size_t)B * N, 0);
        for_each_row_slice(B, [&](int r0, int m) {
            i8_launch(x.data() + (size_t)r0 * K, sx.data() + r0, w, ws, sliced.data() + (size_t)r0 * N, m, N, K);
        });
        // Each row alone (M = 1): what the row gets in any block of <= 8 rows.
        for (int r = 0; r < B; ++r) {
            std::vector<uint16_t> alone((size_t)N);
            i8_launch(x.data() + (size_t)r * K, sx.data() + r, w, ws, alone.data(), 1, N, K);
            bits_ok = bits_ok && std::equal(alone.begin(), alone.end(), sliced.begin() + (long)r * N);
        }
    }
    check(bits_ok, "row slices: every row of a sliced 9..16-row projection has the bits of its 8-row launch");
}

// ---------------------------------------------------------------------------------------------------------------
// 7. Per-family rules

void test_family_rules() {
    // Qwen4 DFlash-2 and Qwen3 hybrid: a block_size 9..16 checkpoint (tencent/Qwen3.8-27B-DSpine-b16 ships 16)
    // turns on the 16-row scratch; XE_DF_B16=1 forces it on a block_size <= 8 checkpoint as an A/B control.
    bool rows_ok = true;
    for (int bs = 2; bs <= 16; ++bs) {
        for (int env = 0; env <= 1; ++env) {
            const bool b16 = dspine_b16(env != 0, bs);
            const int rows = dspine_draft_rows(b16);
            rows_ok = rows_ok && b16 == (env != 0 || bs > 8) && rows == (b16 ? 16 : 8) && bs <= rows;
        }
    }
    check(rows_ok, "Qwen4 / Qwen3 hybrid: drafter rows 16 for block_size 9..16 or XE_DF_B16=1, else 8; every block fits");
    // INT8 context rings: data halves, plus 4 B per (slot, kv head) and side.
    bool ring_ok = true;
    for (int n_pos : {1, 2048, 2304, 8192, 131072}) {
        for (int hkv : {2, 4, 8}) {
            ring_ok = ring_ok && draft_kv_ring_bytes(n_pos, hkv, 128, true) * 2 == draft_kv_ring_bytes(n_pos, hkv, 128, false) &&
                      draft_kv_scale_bytes(n_pos, hkv, true) == (uint64_t)n_pos * (uint64_t)hkv * 4u &&
                      draft_kv_scale_bytes(n_pos, hkv, false) == 0;
        }
    }
    check(ring_ok, "INT8 ring geometry: data bytes halve, FP32 scale per (slot, kv head), BF16 has no scales");
    // DSpine spec geometry on the Qwen3 hybrid drafter (8 kv heads, 5 layers, 8192-position ring): per-pass traffic.
    const DraftKvPassBytes q3 = draft_kv_pass_bytes(8192, 5, 8, 128, false), q3i = draft_kv_pass_bytes(8192, 5, 8, 128, true);
    const uint64_t q3_rings = 5ull * 2ull * (draft_kv_ring_bytes(8192, 8, 128, true) + draft_kv_scale_bytes(8192, 8, true));
    std::printf("  Qwen3 hybrid, DSpine spec geometry, KV per pass: BF16 %.1f MB -> INT8 %.1f MB\n", q3.total() / 1e6, q3i.total() / 1e6);
    check(q3.total() == 167772160ull && q3i.total() == 86507520ull && q3i.total() == q3_rings,
          "Qwen3 hybrid, DSpine spec geometry: 167,772,160 -> 86,507,520 B per propose pass (ring helpers agree)");
    // Gemma-4 12B drafter: 5 layers x 8 kv heads; sliding layers keep window + 256 slots, full layers max_seq.
    const uint64_t g4_sliding = draft_kv_ring_bytes(2048 + 256, 8, 128, false);
    const uint64_t g4_sliding_i8 = draft_kv_ring_bytes(2048 + 256, 8, 128, true) + draft_kv_scale_bytes(2048 + 256, 8, true);
    check(g4_sliding == 4718592ull && g4_sliding_i8 == 2433024ull,
          "Gemma-4 sliding ring (2304 slots, 8 kv heads): 4,718,592 -> 2,433,024 B per K or V");
}

// ---------------------------------------------------------------------------------------------------------------
// 8. Qwen3 hybrid / Gemma-4 injection schedule (dflash2_add_rmsnorm_inj_bf16)

// The residual part of one dflash2_add_rmsnorm_inj_bf16 launch, one work-group per row, in `order`.
void run_inj_add(std::vector<uint16_t>& bufs, int h_in, int h_out, int src, const std::vector<uint16_t>& delta,
                 const std::vector<uint16_t>& gate, int inj, int B, int H, const std::vector<int>& order) {
    auto at = [&](int b, int r, int c) -> uint16_t& { return bufs[((size_t)b * B + r) * H + c]; };
    for (const int m : order) {
        for (int c = 0; c < H; ++c) {
            const bool use = inj && m >= 1;
            const uint16_t sv = use ? at(src, m - 1, c) : 0;
            at(h_out, m, c) = dspine_inj_residual(at(h_in, m, c), delta[(size_t)m * H + c], gate[c], sv, use);
        }
    }
}

void test_hybrid_gemma_injection() {
    const int B = 16, H = 48, L = 5;
    std::mt19937 g(4321);
    std::vector<uint16_t> h0((size_t)B * H);
    std::vector<std::vector<uint16_t>> gate(L, std::vector<uint16_t>((size_t)H));
    std::vector<std::vector<uint16_t>> d_attn(L, std::vector<uint16_t>((size_t)B * H)), d_mlp = d_attn;
    for (auto& v : h0) v = rnd_bf16(g, -2.0f, 2.0f);
    for (int l = 0; l < L; ++l) {
        for (auto& v : gate[l]) v = rnd_bf16(g, 0.2f, 1.5f);
        for (auto& v : d_attn[l]) v = rnd_bf16(g, -1.0f, 1.0f);
        for (auto& v : d_mlp[l]) v = rnd_bf16(g, -1.0f, 1.0f);
    }
    // Reference: out_l[i] = bf16(bf16(in_l[i] + attn) + mlp + g_l * in_l[i - 1]).
    std::vector<uint16_t> ref = h0;
    for (int l = 0; l < L; ++l) {
        const std::vector<uint16_t> in = ref;
        for (int p = 0; p < B; ++p) {
            for (int c = 0; c < H; ++c) {
                const size_t i = (size_t)p * H + c;
                const uint16_t a = dspine_inj_residual(in[i], d_attn[l][i], gate[l][c], 0, false);
                ref[i] = dspine_inj_residual(a, d_mlp[l][i], gate[l][c], p >= 1 ? in[i - H] : 0, p >= 1);
            }
        }
    }
    std::vector<int> fwd(B);
    std::iota(fwd.begin(), fwd.end(), 0);
    std::vector<std::vector<int>> orders = {fwd, std::vector<int>(fwd.rbegin(), fwd.rend())};
    for (int k = 0; k < 30; ++k) {
        std::vector<int> o = fwd;
        std::shuffle(o.begin(), o.end(), g);
        orders.push_back(o);
    }
    bool gemma_ok = true, hybrid_ok = true;
    for (const auto& order : orders) {
        // Gemma-4: attention add and MLP add both inside layer l (gemma4_dflash.cpp propose).
        std::vector<uint16_t> bg((size_t)2 * B * H, 0);
        std::copy(h0.begin(), h0.end(), bg.begin());
        for (int l = 0; l < L; ++l) {
            const DspineLayerBufs b = dspine_layer_bufs(l);
            run_inj_add(bg, b.layer_in, b.layer_out, b.layer_in, d_attn[l], gate[l], 0, B, H, order);
            run_inj_add(bg, b.layer_out, b.layer_out, b.layer_in, d_mlp[l], gate[l], 1, B, H, order);
        }
        gemma_ok = gemma_ok && std::equal(ref.begin(), ref.end(), bg.begin() + (long)dspine_final_buf(L) * B * H);
        // Qwen3 hybrid: the MLP add of layer l runs at the start of layer l + 1 (or before the head), with layer l's
        // gate and buffers (qwen3_dflash2.cpp enqueue_propose mlp_add).
        std::vector<uint16_t> bh((size_t)2 * B * H, 0);
        std::copy(h0.begin(), h0.end(), bh.begin());
        for (int l = 0; l <= L; ++l) {
            if (l >= 1) {
                const DspineLayerBufs pb = dspine_layer_bufs(l - 1);
                run_inj_add(bh, pb.layer_out, pb.layer_out, pb.layer_in, d_mlp[l - 1], gate[l - 1], 1, B, H, order);
            }
            if (l == L) break;
            const DspineLayerBufs b = dspine_layer_bufs(l);
            run_inj_add(bh, b.layer_in, b.layer_out, b.layer_in, d_attn[l], gate[l], 0, B, H, order);
        }
        hybrid_ok = hybrid_ok && std::equal(ref.begin(), ref.end(), bh.begin() + (long)dspine_final_buf(L) * B * H);
    }
    check(gemma_ok, "Gemma-4 injection schedule: reference bits in all 32 work-group orders");
    check(hybrid_ok, "Qwen3 hybrid injection schedule (MLP add deferred to the next layer): reference bits in all 32 orders");

    // inj = 0 with h_in == h_out is dflash2_add_rmsnorm_plain_bf16's residual: bf16(h + delta), in place.
    bool plain_ok = true;
    for (int t = 0; t < 4096; ++t) {
        const uint16_t h = rnd_bf16(g, -8.0f, 8.0f), d = rnd_bf16(g, -8.0f, 8.0f);
        plain_ok = plain_ok && dspine_inj_residual(h, d, rnd_bf16(g, -1.0f, 1.0f), rnd_bf16(g, -1.0f, 1.0f), false) ==
                                   dspine_f32_to_bf16(dspine_bf16(h) + dspine_bf16(d));
    }
    check(plain_ok, "inj = 0: the residual is bf16(h + delta), the plain add's bits");

    std::ifstream f("kernels/qwen3_dflash2.cl");
    const std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t k = src.find("kernel void dflash2_add_rmsnorm_inj_bf16(");
    const size_t k_end = src.find("kernel void", k + 1);
    check(k != std::string::npos &&
              src.find("float t = bf16_to_f32(hi[i]) + bf16_to_f32(dr[i]);", k) < k_end &&
              src.find("if (use_inj) t = t + bf16_to_f32(inj_gate[i]) * bf16_to_f32(sp[i]);", k) < k_end &&
              src.find("ushort hb = f32_to_bf16(bf16_to_f32(hr[i]) + bf16_to_f32(dr[i]));") != std::string::npos &&
              src.find("#pragma OPENCL FP_CONTRACT OFF") != std::string::npos,
          "kernel source: dflash2_add_rmsnorm_inj_bf16 is the host mirror; dflash2_add_rmsnorm_plain_bf16 unchanged");
}

// ---------------------------------------------------------------------------------------------------------------
// 9. DSpine-M16 single-pass M=9..16 INT8 XMX DPAS projections (XE_DF_M16_PROJ + exact int32/BF16 parity)

void test_m16_proj_env() {
    struct EnvRestore {
        bool had = false;
        std::string orig;
        EnvRestore() {
            if (const char* v = std::getenv("XE_DF_M16_PROJ")) {
                had = true;
                orig = v;
            }
        }
        ~EnvRestore() {
            if (had) ::setenv("XE_DF_M16_PROJ", orig.c_str(), 1);
            else ::unsetenv("XE_DF_M16_PROJ");
        }
    } guard;

    ::unsetenv("XE_DF_M16_PROJ");
    const bool unset_ok = dspine_m16_proj_enabled() && !dspine_m16_proj_explicit_on();

    ::setenv("XE_DF_M16_PROJ", "", 1);
    const bool empty_ok = dspine_m16_proj_enabled() && !dspine_m16_proj_explicit_on();

    ::setenv("XE_DF_M16_PROJ", "1", 1);
    const bool one_ok = dspine_m16_proj_enabled() && dspine_m16_proj_explicit_on();

    ::setenv("XE_DF_M16_PROJ", "0", 1);
    const bool zero_ok = !dspine_m16_proj_enabled() && !dspine_m16_proj_explicit_on();

    bool invalid_throws = true;
    for (const char* bad : {"true", "false", "yes", "no", "on", "off", "2", "-1", " 1", "1 ", "01", "abc"}) {
        ::setenv("XE_DF_M16_PROJ", bad, 1);
        bool threw = false;
        try {
            (void)dspine_m16_proj_enabled();
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) invalid_throws = false;
    }

    check(unset_ok && empty_ok && one_ok && zero_ok,
          "XE_DF_M16_PROJ: unset/empty -> true (non-explicit), '1' -> true (explicit), '0' -> false");
    check(invalid_throws, "XE_DF_M16_PROJ: non-{0,1} values throw std::runtime_error (fail-closed)");
}

enum class M16Variant { Nosplit, Ks8, Ks16 };

// Exact host mirror of q4df_i8_dpas_m8_{nosplit,ks8,ks16} (m in 1..8) returning both int32 sums and BF16 bits.
void run_m8_oracle(M16Variant var, const int8_t* x, const float* sx, const int8_t* w, const float* ws,
                   int32_t* acc_out, uint16_t* y_out, int m, int N, int K) {
    const int n_k64 = K >> 6;
    const int n_nb = N / 16;
    if (var == M16Variant::Nosplit) {
        const int n_wg = (N + 127) / 128;
        for (int wg = 0; wg < n_wg; ++wg) {
            for (int sg = 0; sg < 8; ++sg) {
                const int nb = wg * 8 + sg;
                if (nb * 16 >= N) continue;
                for (int lane = 0; lane < 16; ++lane) {
                    const int col = nb * 16 + lane;
                    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (int j = 0; j < n_k64; ++j) {
                        for (int r = 0; r < 8; ++r) {
                            for (int k = 0; k < 64; ++k) {
                                const int32_t xv = (r < m) ? (int32_t)x[(size_t)r * K + (size_t)j * 64 + k] : 0;
                                acc[r] += xv * (int32_t)w[(size_t)col * K + (size_t)j * 64 + k];
                            }
                        }
                    }
                    const float wsc = ws[col];
                    for (int r = 0; r < 8; ++r) {
                        if (r < m) {
                            acc_out[(size_t)r * N + col] = acc[r];
                            y_out[(size_t)r * N + col] = dspine_f32_to_bf16((float)acc[r] * sx[r] * wsc);
                        }
                    }
                }
            }
        }
    } else if (var == M16Variant::Ks8) {
        const int n_wg = (N + 31) / 32;
        const int j_per = (n_k64 + 7) >> 3;
        for (int wg = 0; wg < n_wg; ++wg) {
            int32_t slm[2][8][8][16]{};
            for (int sg_n = 0; sg_n < 2; ++sg_n) {
                const int nb = wg * 2 + sg_n;
                const bool valid_nb = (nb * 16 < N);
                for (int sk = 0; sk < 8; ++sk) {
                    const int j0 = sk * j_per;
                    const int j1 = std::min(j0 + j_per, n_k64);
                    if (!valid_nb || j0 >= j1) continue;
                    for (int lane = 0; lane < 16; ++lane) {
                        const int col = nb * 16 + lane;
                        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        for (int j = j0; j < j1; ++j) {
                            for (int r = 0; r < 8; ++r) {
                                for (int k = 0; k < 64; ++k) {
                                    const int32_t xv = (r < m) ? (int32_t)x[(size_t)r * K + (size_t)j * 64 + k] : 0;
                                    acc[r] += xv * (int32_t)w[(size_t)col * K + (size_t)j * 64 + k];
                                }
                            }
                        }
                        for (int r = 0; r < 8; ++r) slm[sg_n][sk][r][lane] = acc[r];
                    }
                }
            }
            for (int sg_n = 0; sg_n < 2; ++sg_n) {
                const int nb = wg * 2 + sg_n;
                if (nb * 16 >= N) continue;
                for (int sk = 0; sk < 8; ++sk) {
                    if (sk >= m) continue;
                    for (int lane = 0; lane < 16; ++lane) {
                        int32_t s = 0;
                        for (int i = 0; i < 8; ++i) s += slm[sg_n][i][sk][lane];
                        const int col = nb * 16 + lane;
                        acc_out[(size_t)sk * N + col] = s;
                        y_out[(size_t)sk * N + col] = dspine_f32_to_bf16((float)s * sx[sk] * ws[col]);
                    }
                }
            }
        }
    } else {
        const int j_per = (n_k64 + 15) >> 4;
        for (int nb = 0; nb < n_nb; ++nb) {
            int32_t slm[16][8][16]{};
            for (int sk = 0; sk < 16; ++sk) {
                const int j0 = sk * j_per;
                const int j1 = std::min(j0 + j_per, n_k64);
                if (j0 >= j1) continue;
                for (int lane = 0; lane < 16; ++lane) {
                    const int col = nb * 16 + lane;
                    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (int j = j0; j < j1; ++j) {
                        for (int r = 0; r < 8; ++r) {
                            for (int k = 0; k < 64; ++k) {
                                const int32_t xv = (r < m) ? (int32_t)x[(size_t)r * K + (size_t)j * 64 + k] : 0;
                                acc[r] += xv * (int32_t)w[(size_t)col * K + (size_t)j * 64 + k];
                            }
                        }
                    }
                    for (int r = 0; r < 8; ++r) slm[sk][r][lane] = acc[r];
                }
            }
            for (int sk = 0; sk < 8; ++sk) {
                if (sk >= m) continue;
                for (int lane = 0; lane < 16; ++lane) {
                    int32_t s = 0;
                    for (int i = 0; i < 16; ++i) s += slm[i][sk][lane];
                    const int col = nb * 16 + lane;
                    acc_out[(size_t)sk * N + col] = s;
                    y_out[(size_t)sk * N + col] = dspine_f32_to_bf16((float)s * sx[sk] * ws[col]);
                }
            }
        }
    }
}

// Exact host mirror of q4df_i8_dpas_m16_{nosplit,ks8,ks16} (M in 1..16): reads each W tile once for both
// rows 0..7 (y=0) and rows 8..15 (y=8, hardware zero-padded for rows >= M).
void run_m16_oracle(M16Variant var, const int8_t* x, const float* sx, const int8_t* w, const float* ws,
                    int32_t* acc_out, uint16_t* y_out, int M, int N, int K) {
    const int n_k64 = K >> 6;
    const int n_nb = N / 16;
    if (var == M16Variant::Nosplit) {
        const int n_wg = (N + 127) / 128;
        for (int wg = 0; wg < n_wg; ++wg) {
            for (int sg = 0; sg < 8; ++sg) {
                const int nb = wg * 8 + sg;
                if (nb * 16 >= N) continue;
                for (int lane = 0; lane < 16; ++lane) {
                    const int col = nb * 16 + lane;
                    int32_t acc0[8] = {}, acc1[8] = {};
                    for (int j = 0; j < n_k64; ++j) {
                        for (int k = 0; k < 64; ++k) {
                            const int32_t wv = (int32_t)w[(size_t)col * K + (size_t)j * 64 + k];
                            for (int r = 0; r < 8; ++r) {
                                const int32_t x0 = (r < M) ? (int32_t)x[(size_t)r * K + (size_t)j * 64 + k] : 0;
                                const int32_t x1 = (r + 8 < M) ? (int32_t)x[(size_t)(r + 8) * K + (size_t)j * 64 + k] : 0;
                                acc0[r] += x0 * wv;
                                acc1[r] += x1 * wv;
                            }
                        }
                    }
                    const float wsc = ws[col];
                    for (int r = 0; r < 8; ++r) {
                        if (r < M) {
                            acc_out[(size_t)r * N + col] = acc0[r];
                            y_out[(size_t)r * N + col] = dspine_f32_to_bf16((float)acc0[r] * sx[r] * wsc);
                        }
                    }
                    for (int r = 0; r < 8; ++r) {
                        const int row = r + 8;
                        if (row < M) {
                            acc_out[(size_t)row * N + col] = acc1[r];
                            y_out[(size_t)row * N + col] = dspine_f32_to_bf16((float)acc1[r] * sx[row] * wsc);
                        }
                    }
                }
            }
        }
    } else if (var == M16Variant::Ks8) {
        const int n_wg = (N + 31) / 32;
        const int j_per = (n_k64 + 7) >> 3;
        for (int wg = 0; wg < n_wg; ++wg) {
            int32_t slm[2][8][16][16]{};
            for (int sg_n = 0; sg_n < 2; ++sg_n) {
                const int nb = wg * 2 + sg_n;
                const bool valid_nb = (nb * 16 < N);
                for (int sk = 0; sk < 8; ++sk) {
                    const int j0 = sk * j_per;
                    const int j1 = std::min(j0 + j_per, n_k64);
                    if (!valid_nb || j0 >= j1) continue;
                    for (int lane = 0; lane < 16; ++lane) {
                        const int col = nb * 16 + lane;
                        int32_t acc0[8] = {}, acc1[8] = {};
                        for (int j = j0; j < j1; ++j) {
                            for (int k = 0; k < 64; ++k) {
                                const int32_t wv = (int32_t)w[(size_t)col * K + (size_t)j * 64 + k];
                                for (int r = 0; r < 8; ++r) {
                                    const int32_t x0 = (r < M) ? (int32_t)x[(size_t)r * K + (size_t)j * 64 + k] : 0;
                                    const int32_t x1 = (r + 8 < M) ? (int32_t)x[(size_t)(r + 8) * K + (size_t)j * 64 + k] : 0;
                                    acc0[r] += x0 * wv;
                                    acc1[r] += x1 * wv;
                                }
                            }
                        }
                        for (int r = 0; r < 8; ++r) {
                            slm[sg_n][sk][r][lane] = acc0[r];
                            slm[sg_n][sk][r + 8][lane] = acc1[r];
                        }
                    }
                }
            }
            for (int sg_n = 0; sg_n < 2; ++sg_n) {
                const int nb = wg * 2 + sg_n;
                if (nb * 16 >= N) continue;
                for (int sk = 0; sk < 8; ++sk) {
                    for (int lane = 0; lane < 16; ++lane) {
                        const int col = nb * 16 + lane;
                        const float wsc = ws[col];
                        if (sk < M) {
                            int32_t s0 = 0;
                            for (int i = 0; i < 8; ++i) s0 += slm[sg_n][i][sk][lane];
                            acc_out[(size_t)sk * N + col] = s0;
                            y_out[(size_t)sk * N + col] = dspine_f32_to_bf16((float)s0 * sx[sk] * wsc);
                        }
                        const int r1 = sk + 8;
                        if (r1 < M) {
                            int32_t s1 = 0;
                            for (int i = 0; i < 8; ++i) s1 += slm[sg_n][i][r1][lane];
                            acc_out[(size_t)r1 * N + col] = s1;
                            y_out[(size_t)r1 * N + col] = dspine_f32_to_bf16((float)s1 * sx[r1] * wsc);
                        }
                    }
                }
            }
        }
    } else {
        const int j_per = (n_k64 + 15) >> 4;
        for (int nb = 0; nb < n_nb; ++nb) {
            int32_t slm[16][16][16]{};
            for (int sk = 0; sk < 16; ++sk) {
                const int j0 = sk * j_per;
                const int j1 = std::min(j0 + j_per, n_k64);
                if (j0 >= j1) continue;
                for (int lane = 0; lane < 16; ++lane) {
                    const int col = nb * 16 + lane;
                    int32_t acc0[8] = {}, acc1[8] = {};
                    for (int j = j0; j < j1; ++j) {
                        for (int k = 0; k < 64; ++k) {
                            const int32_t wv = (int32_t)w[(size_t)col * K + (size_t)j * 64 + k];
                            for (int r = 0; r < 8; ++r) {
                                const int32_t x0 = (r < M) ? (int32_t)x[(size_t)r * K + (size_t)j * 64 + k] : 0;
                                const int32_t x1 = (r + 8 < M) ? (int32_t)x[(size_t)(r + 8) * K + (size_t)j * 64 + k] : 0;
                                acc0[r] += x0 * wv;
                                acc1[r] += x1 * wv;
                            }
                        }
                    }
                    for (int r = 0; r < 8; ++r) {
                        slm[sk][r][lane] = acc0[r];
                        slm[sk][r + 8][lane] = acc1[r];
                    }
                }
            }
            for (int sk = 0; sk < 16; ++sk) {
                if (sk >= M) continue;
                for (int lane = 0; lane < 16; ++lane) {
                    int32_t s = 0;
                    for (int i = 0; i < 16; ++i) s += slm[i][sk][lane];
                    const int col = nb * 16 + lane;
                    acc_out[(size_t)sk * N + col] = s;
                    y_out[(size_t)sk * N + col] = dspine_f32_to_bf16((float)s * sx[sk] * ws[col]);
                }
            }
        }
    }
}

void test_m16_proj_parity() {
    struct Shape {
        const char* name;
        M16Variant var;
        int N;
        int K;
    };
    // Exercises all three dispatch regimes including partial WG tails (N%128!=0, N%32!=0) and uneven K splits.
    const Shape shapes[] = {
        {"nosplit (N=4112, K=64 tail-only)", M16Variant::Nosplit, 4112, 64},
        {"nosplit (N=4112, K=192)",          M16Variant::Nosplit, 4112, 192},
        {"ks8 (N=1040, K=320 <8 splits)",    M16Variant::Ks8,     1040, 320},
        {"ks8 (N=1040, K=640 uneven)",       M16Variant::Ks8,     1040, 640},
        {"ks16 (N=512, K=384 <16 splits)",   M16Variant::Ks16,    512,  384},
        {"ks16 (N=512, K=1280 uneven)",      M16Variant::Ks16,    512,  1280},
    };
    constexpr uint16_t kSentinelBf16 = 0xBEEFu;
    constexpr int32_t kSentinelI32 = 0x5A5A5A5A;

    bool all_exact = true;
    bool oob_untouched = true;
    int cases = 0;

    for (const auto& sh : shapes) {
        std::mt19937 g(0xD516u ^ (uint32_t)(sh.N * 31 + sh.K));
        std::uniform_int_distribution<int> q(-127, 127);
        std::uniform_real_distribution<float> sc(0.0005f, 0.08f);

        std::vector<int8_t> w((size_t)sh.N * sh.K);
        std::vector<float> ws((size_t)sh.N);
        for (size_t i = 0; i < w.size(); ++i) w[i] = (i % 97 == 0) ? (int8_t)-128 : (int8_t)q(g);
        for (auto& v : ws) v = sc(g);
        ws[0] = 0.0f; // zero-scale edge case

        for (const int M : {9, 12, 15, 16}) {
            std::vector<int8_t> x((size_t)M * sh.K);
            std::vector<float> sx((size_t)M);
            for (size_t i = 0; i < x.size(); ++i) x[i] = (i % 89 == 0) ? (int8_t)127 : (int8_t)q(g);
            for (auto& v : sx) v = sc(g);
            sx[M - 1] = -sx[M - 1]; // negative scale sign check

            std::vector<int32_t> acc_split((size_t)kQ4DraftMaxRows * sh.N, kSentinelI32);
            std::vector<uint16_t> y_split((size_t)kQ4DraftMaxRows * sh.N, kSentinelBf16);
            for_each_row_slice(M, [&](int r0, int m) {
                run_m8_oracle(sh.var, x.data() + (size_t)r0 * sh.K, sx.data() + r0, w.data(), ws.data(),
                              acc_split.data() + (size_t)r0 * sh.N, y_split.data() + (size_t)r0 * sh.N,
                              m, sh.N, sh.K);
            });

            std::vector<int32_t> acc_m16((size_t)kQ4DraftMaxRows * sh.N, kSentinelI32);
            std::vector<uint16_t> y_m16((size_t)kQ4DraftMaxRows * sh.N, kSentinelBf16);
            run_m16_oracle(sh.var, x.data(), sx.data(), w.data(), ws.data(),
                           acc_m16.data(), y_m16.data(), M, sh.N, sh.K);

            ++cases;
            if (acc_m16 != acc_split || y_m16 != y_split) all_exact = false;
            for (int r = M; r < kQ4DraftMaxRows; ++r) {
                for (int c = 0; c < sh.N; ++c) {
                    if (acc_m16[(size_t)r * sh.N + c] != kSentinelI32 ||
                        y_m16[(size_t)r * sh.N + c] != kSentinelBf16) {
                        oob_untouched = false;
                    }
                }
            }
        }
    }
    check(cases == 24 && all_exact,
          "DSpine-M16 oracle: single-pass M in {9,12,15,16} matches 2x M=8 split bit-for-bit (int32 + BF16) across nosplit/ks8/ks16");
    check(oob_untouched, "DSpine-M16 oracle: sentinel rows >= M remain untouched across all shapes");

    std::ifstream f("kernels/qwen4_dflash2.cl");
    const std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    check(src.find("kernel void q4df_i8_dpas_m16_nosplit(") != std::string::npos &&
              src.find("kernel void q4df_i8_dpas_m16_ks8(") != std::string::npos &&
              src.find("kernel void q4df_i8_dpas_m16_ks16(") != std::string::npos &&
              src.find("local int slm[2][8][16][16];") != std::string::npos &&
              src.find("local int slm[16][16][16];") != std::string::npos,
          "kernel source: q4df_i8_dpas_m16_{nosplit,ks8,ks16} and 16 KiB SLM layouts present in kernels/qwen4_dflash2.cl");
}

} // namespace

int main() {
    test_inv_rows();
    test_mask_sweeps();
    test_kernel_source();
    test_ping_pong();
    test_kv_int8();
    test_replay_ssm();
    test_dspine_config();
    test_row_slices();
    test_family_rules();
    test_hybrid_gemma_injection();
    test_m16_proj_env();
    test_m16_proj_parity();
    if (g_fail) {
        std::printf("\n%d CHECK(S) FAILED\n", g_fail);
        return 1;
    }
    std::printf("\nALL DSPINE B=16 CPU CHECKS PASSED\n");
    return 0;
}
