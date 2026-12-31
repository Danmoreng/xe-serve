// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU contract for ManifoldKV v4/v5 row geometry, S4D-2b++ SWAR sign-XOR LUT + cosine-optimal
// radial search, online Value-Coherence c_b*, NoPE / high-gain Erasure-Zeroing guard, and
// APC-safe P=16 / M=4 Causal Anchor-Page layout.
#include "qwen4_kv_layout.hpp"
#include "qwen4_prefix_cache.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

using xe2::Q4KvLayout;
using xe2::Q4KvQuant;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

static constexpr std::array<std::array<float, 4>, 16> kS4dShapes16 = {{
    {0.3606643f, 0.3606643f, 0.3606643f, 0.3606643f},
    {1.1860672f, 0.4364638f, 0.4364638f, 0.4364638f},
    {0.4364638f, 1.1860672f, 0.4364638f, 0.4364638f},
    {0.4364638f, 0.4364638f, 1.1860672f, 0.4364638f},
    {0.4364638f, 0.4364638f, 0.4364638f, 1.1860672f},
    {1.4812199f, 1.4812199f, 0.5284678f, 0.5284678f},
    {1.4812199f, 0.5284678f, 1.4812199f, 0.5284678f},
    {1.4812199f, 0.5284678f, 0.5284678f, 1.4812199f},
    {0.5284678f, 1.4812199f, 1.4812199f, 0.5284678f},
    {0.5284678f, 1.4812199f, 0.5284678f, 1.4812199f},
    {0.5284678f, 0.5284678f, 1.4812199f, 1.4812199f},
    {2.3034594f, 0.5920911f, 0.5920911f, 0.5920911f},
    {0.5920911f, 2.3034594f, 0.5920911f, 0.5920911f},
    {0.5920911f, 0.5920911f, 2.3034594f, 0.5920911f},
    {0.5920911f, 0.5920911f, 0.5920911f, 2.3034594f},
    {1.4932555f, 1.4932555f, 1.4932555f, 1.4932555f},
}};

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static inline float bf16_to_f32_u16(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

static void test_rows_and_names() {
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold2b, 256).data == 64);
    CHECK(xe2::q4_kv_row(Q4KvQuant::ManifoldS4d2b, 256).data == 64);
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold3b, 256).data == 96);
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold4b, 256).data == 128);
    CHECK(xe2::q4_kv_row(Q4KvQuant::Manifold5b, 256).data == 160);
    for (Q4KvQuant q : {Q4KvQuant::Manifold2b, Q4KvQuant::ManifoldS4d2b,
                        Q4KvQuant::Manifold3b, Q4KvQuant::Manifold4b, Q4KvQuant::Manifold5b}) {
        CHECK(xe2::q4_kv_is_manifold(q));
        CHECK(xe2::q4_kv_row(q, 256).scale == sizeof(float));
    }
    CHECK(!xe2::q4_kv_is_manifold(Q4KvQuant::Bf16));
    CHECK(!xe2::q4_kv_is_manifold(Q4KvQuant::Int8));
    CHECK(!xe2::q4_kv_is_manifold(Q4KvQuant::Int4));
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold2b) == 2);
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::ManifoldS4d2b) == 2);
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold3b) == 3);
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold4b) == 4);
    CHECK(xe2::q4_kv_manifold_bits(Q4KvQuant::Manifold5b) == 5);
    CHECK(std::string(xe2::q4_kv_manifold_suffix(Q4KvQuant::ManifoldS4d2b)) == "s4d2");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold2b)) == "manifold_2b");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::ManifoldS4d2b)) == "manifold_s4d2b");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold3b)) == "manifold_3b");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold4b)) == "manifold_4b");
    CHECK(std::string(xe2::q4_kv_quant_name(Q4KvQuant::Manifold5b)) == "manifold_5b");

    // Asymmetric manifold_4b_s4d2b preset (4-bit K + S4D-2b++ V = 200 B/tok/head at D=256, 5.12x vs BF16)
    const Q4KvLayout asym = xe2::q4_kv_layout_from_cli("manifold_4b_s4d2b");
    CHECK(asym == xe2::kQ4KvLayoutKM4bVS4d2b);
    CHECK(asym.asymmetric());
    CHECK(asym.has_k_sink() && asym.has_v_sink());
    CHECK(xe2::q4_kv_layout_is_manifold(asym));
    CHECK(xe2::q4_kv_layout_supported(asym));
    CHECK(std::string(xe2::q4_kv_manifold_layout_suffix(asym)) == "4_s4d2");
    const auto kr = xe2::q4_kv_row(asym.k_quant, 256);
    const auto vr = xe2::q4_kv_row(asym.v_quant, 256);
    CHECK(kr.data == 128 && kr.scale == 4);
    CHECK(vr.data == 64 && vr.scale == 4);
    CHECK(kr.data + kr.scale + vr.data + vr.scale == 200);
}

static void test_s4d2b_swar_lut_and_pp_search() {
    // Mirror q4mf_dec4_s4d2_u2 16-shape SWAR sign-XOR LUT across all 256 byte values.
    std::array<uint32_t, 16> sh_x{}, sh_y{};
    for (int s = 0; s < 16; ++s) {
        sh_x[s] = static_cast<uint32_t>(f32_to_bf16_rne(kS4dShapes16[s][0])) |
                  (static_cast<uint32_t>(f32_to_bf16_rne(kS4dShapes16[s][1])) << 16);
        sh_y[s] = static_cast<uint32_t>(f32_to_bf16_rne(kS4dShapes16[s][2])) |
                  (static_cast<uint32_t>(f32_to_bf16_rne(kS4dShapes16[s][3])) << 16);
    }
    for (uint32_t b = 0; b < 256; ++b) {
        const uint32_t s = b & 15u;
        const uint32_t p0 = sh_x[s] ^ ((b << 11) & 0x8000u) ^ ((b << 26) & 0x80000000u);
        const uint32_t p1 = sh_y[s] ^ ((b <<  9) & 0x8000u) ^ ((b << 24) & 0x80000000u);
        const float got[4] = {
            bf16_to_f32_u16(static_cast<uint16_t>(p0 & 0xFFFFu)),
            bf16_to_f32_u16(static_cast<uint16_t>(p0 >> 16)),
            bf16_to_f32_u16(static_cast<uint16_t>(p1 & 0xFFFFu)),
            bf16_to_f32_u16(static_cast<uint16_t>(p1 >> 16)),
        };
        for (int j = 0; j < 4; ++j) {
            const float sign = ((b >> (4 + j)) & 1u) ? -1.0f : 1.0f;
            const float want = bf16_to_f32_u16(f32_to_bf16_rne(sign * kS4dShapes16[s][j]));
            CHECK(std::bit_cast<uint32_t>(got[j]) == std::bit_cast<uint32_t>(want));
        }
    }

    // Verify S4D-2b++ cosine-optimal radial search beats or matches single-shot S4D-2b on N(0,1) rows.
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int D = 256;
    auto encode_row = [](const std::vector<float>& z, float inv_lam, std::vector<float>& c_out) {
        c_out.resize(D);
        for (int g = 0; g < D; g += 4) {
            float best_d = 1e30f;
            int best_s = 0;
            for (int s = 0; s < 16; ++s) {
                float sq = 0.0f, dot = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float sh = kS4dShapes16[s][j];
                    sq += sh * sh;
                    dot += std::fabs(z[g + j] * inv_lam) * sh;
                }
                const float d = sq - 2.0f * dot;
                if (d < best_d) { best_d = d; best_s = s; }
            }
            for (int j = 0; j < 4; ++j) {
                c_out[g + j] = (z[g + j] < 0.0f ? -1.0f : 1.0f) * kS4dShapes16[best_s][j];
            }
        }
    };
    const float inv_gains[5] = {1.0f / 0.85f, 1.0f / 0.93f, 1.0f, 1.0f / 1.08f, 1.0f / 1.18f};
    double cos2_base_sum = 0.0, cos2_pp_sum = 0.0;
    for (int r = 0; r < 64; ++r) {
        std::vector<float> y(D), z(D), c(D);
        double yy = 0.0;
        for (int d = 0; d < D; ++d) {
            y[d] = nd(rng);
            yy += static_cast<double>(y[d]) * y[d];
        }
        const float sigma = static_cast<float>(std::sqrt(yy / D));
        for (int d = 0; d < D; ++d) z[d] = y[d] / sigma;

        encode_row(z, 1.0f, c);
        double cz0 = 0.0, cc0 = 0.0;
        for (int d = 0; d < D; ++d) { cz0 += c[d] * z[d]; cc0 += c[d] * c[d]; }
        const double cos2_base = (cz0 * cz0) / (cc0 * D);

        double best_score = -1.0, best_cz = 0.0, best_cc = 0.0;
        for (int it = 0; it < 7; ++it) {
            const float inv_lam = (it < 5)
                ? inv_gains[it]
                : (1.0f / std::clamp(static_cast<float>(best_cz / std::max(best_cc, 1e-12)), 0.25f, 4.0f));
            encode_row(z, inv_lam, c);
            double cz = 0.0, cc = 0.0;
            for (int d = 0; d < D; ++d) { cz += c[d] * z[d]; cc += c[d] * c[d]; }
            const double score = (cz > 0.0 && cc > 1e-12) ? (cz * cz / cc) : 0.0;
            if (score > best_score) { best_score = score; best_cz = cz; best_cc = cc; }
        }
        const double cos2_pp = best_score / D;
        CHECK(cos2_pp + 1e-6 >= cos2_base);
        cos2_base_sum += cos2_base;
        cos2_pp_sum += cos2_pp;
    }
    CHECK(cos2_pp_sum > cos2_base_sum);
}

static void test_online_value_coherence_and_nope_guard() {
    // 1. Online Value-Coherence c_b* (Prop. 1(3)):
    //    - identical tokens across block (rho_eta == rho_v) -> c_b* == 1.0
    //    - shared coherent signal + decorrelated quantization noise -> 1.0 < c_b* <= 1/(1 - delta_b)
    //    - zero / empty / NaN hostile inputs -> 1.0 (finite)
    constexpr size_t B = 16, D = 64;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> y_same(B * D), h_same(B * D);
    for (size_t d = 0; d < D; ++d) {
        const float v = nd(rng);
        const float h = 0.9f * v + 0.1f * nd(rng);
        for (size_t t = 0; t < B; ++t) {
            y_same[t * D + d] = v;
            h_same[t * D + d] = h;
        }
    }
    const float c_same = xe2::q4_compute_online_value_coherence_scale(y_same.data(), h_same.data(), B, D);
    CHECK(std::fabs(c_same - 1.0f) < 1e-4f);

    std::vector<float> y_coh(B * D), h_coh(B * D);
    std::vector<float> base(D);
    for (size_t d = 0; d < D; ++d) base[d] = nd(rng);
    for (size_t t = 0; t < B; ++t) {
        for (size_t d = 0; d < D; ++d) {
            const float y = base[d] + 0.1f * nd(rng);
            y_coh[t * D + d] = y;
            h_coh[t * D + d] = 0.9f * y + 0.3f * nd(rng);
        }
    }
    const float c_coh = xe2::q4_compute_online_value_coherence_scale(y_coh.data(), h_coh.data(), B, D);
    CHECK(std::isfinite(c_coh) && c_coh > 1.02f && c_coh < 1.30f);

    // Hostile inputs: empty, zero, NaN, Inf
    CHECK(xe2::q4_compute_online_value_coherence_scale(nullptr, nullptr, 0, D) == 1.0f);
    std::vector<float> z_buf(B * D, 0.0f);
    CHECK(xe2::q4_compute_online_value_coherence_scale(z_buf.data(), z_buf.data(), B, D) == 1.0f);
    std::vector<float> nan_buf(B * D, std::numeric_limits<float>::quiet_NaN());
    CHECK(xe2::q4_compute_online_value_coherence_scale(nan_buf.data(), nan_buf.data(), B, D) == 1.0f);
    nan_buf[0] = std::numeric_limits<float>::infinity();
    CHECK(xe2::q4_compute_online_value_coherence_scale(nan_buf.data(), z_buf.data(), B, D) == 1.0f);

    // 2. NoPE / High-Gain Erasure-Zeroing Guard:
    const auto p_rope = xe2::q4_detect_nope_high_gain_sensitivity(1000000.0, 1.0, 8.0, 256);
    CHECK(!p_rope.is_nope && !p_rope.is_high_gain && !p_rope.enforce_erasure_zeroing && p_rope.min_key_bits == 2);

    const auto p_nope = xe2::q4_detect_nope_high_gain_sensitivity(0.0, 1.0, 8.0, 256);
    CHECK(p_nope.is_nope && p_nope.skip_fast_band_phase_alu && p_nope.enforce_erasure_zeroing && p_nope.min_key_bits == 4);

    const auto p_hi = xe2::q4_detect_nope_high_gain_sensitivity(1000000.0, 4.0, 8.0, 256);
    CHECK(!p_hi.is_nope && p_hi.is_high_gain && p_hi.gain_index == 8.0 && p_hi.enforce_erasure_zeroing && p_hi.min_key_bits == 4);

    // 3. APC-safe Causal Anchor-Page (P=16, M=4) geometry and Q4CowBuf (1024-tok) alignment:
    constexpr xe2::Q4CausalAnchorConfig anc{};
    CHECK(anc.page_size == 16 && anc.macro_period == 4 && anc.macro_tokens() == 64);
    CHECK(anc.is_anchor_page(0) && !anc.is_anchor_page(1) && !anc.is_anchor_page(3) && anc.is_anchor_page(4));
    CHECK(anc.anchor_page_index(0) == 0 && anc.anchor_page_index(3) == 0 && anc.anchor_page_index(7) == 4);
    CHECK(anc.dc_slab_bytes_per_head() == 1024u);
    CHECK(std::fabs(anc.dc_amortized_bytes_per_head_per_tok() - 16.0) < 1e-9);
    CHECK(anc.aligns_with_cow_block(xe2::Q4CowBuf::kBlockTokens));
}

int main() {
    test_rows_and_names();
    test_s4d2b_swar_lut_and_pp_search();
    test_online_value_coherence_and_nope_guard();
    if (g_fail == 0) std::printf("ALL PASSED: %d checks passed, 0 failed\n", g_pass);
    else std::printf("FAILED: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
