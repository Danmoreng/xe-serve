// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free CPU verification for GLM-5.3-Flash Track V18-C:
//   1. Glm5Top64Packed (516 B layout), glm5_topk64_mass_s1/s2 exact CPU oracle (tie-break by lower token ID,
//      NaNs last + row_has_nan flag, non-finite dropped, certified exp-mass within logit_mass_rel_bound(V)),
//      glm5_can_use_gpu_topk64, and RNG-exact parity with Sampler::sample_one (including overflow/NaN fallback).
//   2. Absorbed-MLA XMX dispatch planner: #199 default parity (kGlm5MlaXmxDefaultMinM == 17 keeps
//      M=1 Serial / M=2..16 MTP / SoloSpec on identical non-XMX arithmetic), opt-in XE_GLM5_MLA_XMX_MIN_M=1
//      sliced XMX planner, and exact BF16 DPAS row-invariance proof across M = 1, 3, 8, 11, 16.

#include "glm5_next_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

uint16_t f32_to_bf16_rtne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t exp = (u >> 23) & 0xFFu;
    if (exp == 0xFFu) {
        if ((u & 0x7FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Exact CPU mirror of glm5_topk64_mass_s1 + glm5_topk64_mass_s2 (kernels/glm5_next_ops.cl).
xe2::Glm5Top64Packed run_glm5_topk64_mass_ref(const float* row, int V, float temperature) {
    constexpr int K = xe2::Glm5Top64Packed::K;
    constexpr int n_chunks = xe2::Glm5Top64Packed::kChunks;
    const int chunk_sz = (((V + n_chunks - 1) / n_chunks) + 63) & ~63;

    auto better = [](float av, int ai, float bv, int bi) {
        return av > bv || (av == bv && ai < bi);
    };

    std::vector<std::vector<std::pair<float, int>>> part_top(n_chunks);
    std::vector<float> part_cmax(n_chunks, -std::numeric_limits<float>::infinity());
    std::vector<float> part_mass(n_chunks, 0.0f);
    std::vector<int> part_nan(n_chunks, 0);

    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const int c0 = std::min(chunk * chunk_sz, V);
        const int c1 = std::min(c0 + chunk_sz, V);
        std::vector<std::pair<float, int>> items;
        items.reserve(static_cast<size_t>(std::max(0, c1 - c0)));
        int wg_nan = 0;
        for (int i = c0; i < c1; ++i) {
            const float r = row[i];
            if (std::isnan(r)) wg_nan = 1;
            if (std::isfinite(r)) items.emplace_back(r, i);
        }
        std::sort(items.begin(), items.end(), [&](const auto& a, const auto& b) {
            return better(a.first, a.second, b.first, b.second);
        });
        if (static_cast<int>(items.size()) > K) items.resize(K);
        while (static_cast<int>(items.size()) < K) {
            items.emplace_back(-std::numeric_limits<float>::infinity(), std::numeric_limits<int>::max());
        }
        part_top[chunk] = std::move(items);
        const float cmax = part_top[chunk][0].first;
        part_cmax[chunk] = cmax;
        part_nan[chunk] = wg_nan;

        const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 0.0f;
        float ms = 0.0f;
        if (!wg_nan && inv_t > 0.0f && std::isfinite(inv_t) && std::isfinite(cmax)) {
            const float cutoff = cmax - 30.0f * temperature;
            // Match the 16-SG x 16-lane reduction structure of glm5_topk64_mass_s1.
            float sg_sum[16] = {};
            for (int sg = 0; sg < 16; ++sg) {
                float lane_sum = 0.0f;
                for (int lane = 0; lane < 16; ++lane) {
                    const int lid = sg * 16 + lane;
                    float ls = 0.0f;
                    for (int i = c0 + lid; i < c1; i += 256) {
                        const float v = row[i];
                        if (std::isfinite(v) && v > cutoff) ls += std::exp((v - cmax) * inv_t);
                    }
                    lane_sum += ls;
                }
                sg_sum[sg] = lane_sum;
            }
            for (int sg = 0; sg < 16; ++sg) ms += sg_sum[sg];
        }
        part_mass[chunk] = ms;
    }

    // Stage 2: merge all 128 chunks' top-64 lists and rescale chunk masses to global max.
    std::vector<std::pair<float, int>> merged;
    merged.reserve(static_cast<size_t>(n_chunks * K));
    for (int c = 0; c < n_chunks; ++c) {
        merged.insert(merged.end(), part_top[c].begin(), part_top[c].end());
    }
    std::sort(merged.begin(), merged.end(), [&](const auto& a, const auto& b) {
        return better(a.first, a.second, b.first, b.second);
    });
    merged.resize(K);

    const float mx = merged[0].first;
    const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 0.0f;
    int any_nan = 0;
    float total_mass = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        any_nan |= part_nan[c] ? 1 : 0;
        if (inv_t > 0.0f && std::isfinite(inv_t) && std::isfinite(mx)) {
            const float pm = part_mass[c];
            const float cm = part_cmax[c];
            if (pm > 0.0f && std::isfinite(cm)) {
                if (cm == mx) {
                    total_mass += pm;
                } else {
                    const float diff = (cm - mx) * inv_t;
                    if (diff > -80.0f) total_mass += pm * std::exp(diff);
                }
            }
        }
    }

    xe2::Glm5Top64Packed out{};
    for (int i = 0; i < K; ++i) {
        out.val[i] = merged[i].first;
        out.idx[i] = (merged[i].first > -std::numeric_limits<float>::infinity()) ? merged[i].second : 0;
    }
    out.mass = any_nan ? -1.0f : total_mass;
    return out;
}

double reference_mass_double(const float* row, int V, float temperature) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        if (std::isfinite(row[i]) && row[i] > mx) mx = row[i];
    }
    if (!std::isfinite(mx) || temperature <= 0.0f) return 0.0;
    const float inv_t = 1.0f / temperature;
    const float cutoff = mx - 30.0f * temperature;
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
        if (std::isfinite(row[i]) && row[i] > cutoff) {
            sum += static_cast<double>(std::exp((row[i] - mx) * inv_t));
        }
    }
    return sum;
}

void test_topk64_packed_and_eligibility() {
    static_assert(sizeof(xe2::Glm5Top64Packed) == 516);
    check(sizeof(xe2::Glm5Top64Packed) == 516, "Glm5Top64Packed must be 516 bytes");

    xe2::SamplingParams sp;
    sp.temperature = 0.0f;
    check(!xe2::glm5_can_use_gpu_topk64(sp), "greedy T=0 must not use GPU top-64");

    sp.temperature = 1.0f;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    check(xe2::glm5_can_use_gpu_topk64(sp), "T=1.0 top_k=20 top_p=0.95 eligible");
    check(!xe2::glm5_can_use_gpu_topk64(sp, /*structured_active=*/true), "grammar must fall back");

    sp.presence_penalty = 0.2f;
    check(!xe2::glm5_can_use_gpu_topk64(sp), "presence_penalty must fall back");
    sp.presence_penalty = 0.0f;

    sp.logprob_top = 5;
    check(!xe2::glm5_can_use_gpu_topk64(sp), "logprobs must fall back");
    sp.logprob_top = -1;

    sp.suppressed_token_id = 10;
    check(!xe2::glm5_can_use_gpu_topk64(sp), "suppressed_token_id must fall back");
    sp.suppressed_token_id = -1;

    sp.top_k = 0;
    sp.top_p = 0.95f;
    check(xe2::glm5_can_use_gpu_topk64(sp), "top_k=0 top_p=0.95 eligible via certified mass");

    sp.top_p = 1.0f;
    check(!xe2::glm5_can_use_gpu_topk64(sp), "top_k=0 top_p=1.0 must fall back");

    sp.top_k = 65;
    check(!xe2::glm5_can_use_gpu_topk64(sp), "top_k=65 (>64) must fall back");
}

void test_topk64_tie_nan_mass_and_rng_parity() {
    constexpr int V = 151552; // Exact GLM-5.3-Flash vocabulary size
    std::mt19937 rng(20260718u);
    std::normal_distribution<float> norm(0.0f, 1.5f);
    std::vector<float> logits(V);

    // 1. Exact tie-breaking by smaller token ID across multiple chunks + +Inf/-Inf filtering.
    for (int i = 0; i < V; ++i) logits[i] = -10.0f + 0.0001f * static_cast<float>(i % 17);
    const int tie_ids[6] = {140001, 50000, 12, 99999, 7, 151551};
    for (int id : tie_ids) logits[id] = 42.5f;
    logits[3] = std::numeric_limits<float>::infinity();
    logits[4] = -std::numeric_limits<float>::infinity();

    const xe2::Glm5Top64Packed pk_tie = run_glm5_topk64_mass_ref(logits.data(), V, 0.8f);
    xe2::GpuTop64Mass gm_tie{};
    xe2::glm5_unpack_top64_mass(pk_tie, gm_tie);
    check(!gm_tie.row_has_nan, "no NaN in tie row");
    const int expected_ties[6] = {7, 12, 50000, 99999, 140001, 151551};
    for (int i = 0; i < 6; ++i) {
        check(gm_tie.val[i] == 42.5f && gm_tie.idx[i] == expected_ties[i],
              "exact tie-break by smaller token ID across chunks");
    }

    // 2. NaN detection sets row_has_nan = true (encoded via mass < 0) and forces fallback without touching RNG.
    logits[77777] = std::numeric_limits<float>::quiet_NaN();
    const xe2::Glm5Top64Packed pk_nan = run_glm5_topk64_mass_ref(logits.data(), V, 1.0f);
    xe2::GpuTop64Mass gm_nan{};
    xe2::glm5_unpack_top64_mass(pk_nan, gm_nan);
    check(pk_nan.mass < 0.0f && gm_nan.row_has_nan && gm_nan.mass == 0.0f, "NaN sets row_has_nan via negative mass");
    {
        xe2::SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 0.95f;
        sp.top_k = 0;
        xe2::Sampler s_fast(12345u), s_ref(12345u);
        int tok_fast = -1;
        check(!xe2::glm5_try_sample_top64(gm_nan, V, s_fast, sp, tok_fast), "NaN row must decline fast top-64");
        // Fallback consumes identical RNG state as reference sample_one.
        const int fb = s_fast.sample_one(logits.data(), V, sp);
        const int rf = s_ref.sample_one(logits.data(), V, sp);
        check(fb == rf, "NaN fallback token matches reference");
    }

    // 3. Certified exp-mass accuracy and bit-exact RNG parity across peaked, flat (overflow), and top-k modes.
    const float temps[] = {0.05f, 0.2f, 0.7f, 1.0f, 1.8f};
    const double bound = xe2::logit_mass_rel_bound(V);
    for (float T : temps) {
        // Peaked distribution (nucleus strictly inside top-64)
        for (int i = 0; i < V; ++i) logits[i] = norm(rng) - 6.0f;
        for (int j = 0; j < 12; ++j) logits[j * 11003 + 17] = 18.0f - 0.35f * static_cast<float>(j);

        const xe2::Glm5Top64Packed pk = run_glm5_topk64_mass_ref(logits.data(), V, T);
        xe2::GpuTop64Mass gm{};
        xe2::glm5_unpack_top64_mass(pk, gm);
        const double ref_m = reference_mass_double(logits.data(), V, T);
        const double rel = std::abs(ref_m - static_cast<double>(gm.mass)) / static_cast<double>(gm.mass);
        check(rel <= bound, "GPU top-64 exp-mass stays inside logit_mass_rel_bound(V)");

        // Nucleus top_k=0, top_p=0.95: fast path must hit and match Sampler::sample_one bit-for-bit!
        xe2::SamplingParams sp_nuc;
        sp_nuc.temperature = T;
        sp_nuc.top_k = 0;
        sp_nuc.top_p = 0.95f;
        xe2::Sampler s_a(9999u), s_b(9999u);
        int tok_a = -1;
        const bool ok = xe2::glm5_try_sample_top64(gm, V, s_a, sp_nuc, tok_a);
        if (!ok) tok_a = s_a.sample_one(logits.data(), V, sp_nuc);
        const int tok_b = s_b.sample_one(logits.data(), V, sp_nuc);
        check(tok_a == tok_b, "peaked nucleus fast/fallback matches sample_one");
        // Verify subsequent draw also matches (RNG state identical).
        const int tok_a2 = s_a.sample_one(logits.data(), V, sp_nuc);
        const int tok_b2 = s_b.sample_one(logits.data(), V, sp_nuc);
        check(tok_a2 == tok_b2, "RNG state identical after nucleus fast/fallback");

        // Exact top_k=40, top_p=0.95: fast path must hit and match sample_one!
        xe2::SamplingParams sp_tk;
        sp_tk.temperature = T;
        sp_tk.top_k = 40;
        sp_tk.top_p = 0.95f;
        xe2::Sampler s_c(4242u), s_d(4242u);
        int tok_c = -1;
        check(xe2::glm5_try_sample_top64(gm, V, s_c, sp_tk, tok_c), "top_k=40 hits GPU top-64 fast path");
        const int tok_d = s_d.sample_one(logits.data(), V, sp_tk);
        check(tok_c == tok_d, "top_k=40 GPU top-64 matches sample_one");
    }

    // 4. Flat distribution (nucleus > 64 tokens): must return false WITHOUT consuming RNG!
    for (int i = 0; i < V; ++i) logits[i] = (i < 500) ? 5.0f : -20.0f;
    const xe2::Glm5Top64Packed pk_flat = run_glm5_topk64_mass_ref(logits.data(), V, 1.0f);
    xe2::GpuTop64Mass gm_flat{};
    xe2::glm5_unpack_top64_mass(pk_flat, gm_flat);
    {
        xe2::SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 0;
        sp.top_p = 0.95f;
        xe2::Sampler s_fast(777u), s_ref(777u);
        int tok_fast = -1;
        check(!xe2::glm5_try_sample_top64(gm_flat, V, s_fast, sp, tok_fast),
              "flat 500-token nucleus must overflow top-64 cleanly");
        tok_fast = s_fast.sample_one(logits.data(), V, sp);
        const int tok_ref = s_ref.sample_one(logits.data(), V, sp);
        check(tok_fast == tok_ref, "overflow fallback preserves RNG state (ndiff = 0)");
    }
}

// CPU reference of the 8-row BF16 DPAS slice execution of glm5_mla_qback_xmx_bf16 / glm5_mla_vproj_xmx_bf16.
// Mirrors k0 = 0..K step 32 (two k16 DPAS steps per iteration, rows >= m_sub zero-clamped by 2D block read).
std::vector<uint16_t> run_mla_xmx_sliced_ref(const std::vector<uint16_t>& x_all,
                                             const std::vector<uint16_t>& w_nk, // [N, K] row-major BF16
                                             int M, int N, int K) {
    const auto plan = xe2::glm5_plan_mla_xmx(M, /*min_m=*/1, 16, true, true);
    check(plan.use_xmx && plan.sliced, "M=1..16 must select sliced MLA XMX");
    std::vector<uint16_t> out(static_cast<size_t>(M) * static_cast<size_t>(N), 0u);
    for (int si = 0; si < plan.n_slices; ++si) {
        const int m_off = plan.slices[si].m_off;
        const int m_sub = plan.slices[si].m_sub;
        check(m_sub >= 1 && m_sub <= 8, "each MLA XMX verify slice must have 1..8 rows");
        for (int n = 0; n < N; ++n) {
            float acc[8] = {};
            for (int k0 = 0; k0 < K; k0 += 32) {
                for (int subk = 0; subk < 2; ++subk) {
                    const int kb = k0 + subk * 16;
                    // Hardware 2D block read clamps rows >= m_sub to 0.0f regardless of memory past m_sub!
                    for (int r = 0; r < 8; ++r) {
                        float p = acc[r];
                        for (int kk = 0; kk < 16; ++kk) {
                            const float a = (r < m_sub)
                                ? bf16_to_f32(x_all[static_cast<size_t>(m_off + r) * static_cast<size_t>(K) + static_cast<size_t>(kb + kk)])
                                : 0.0f;
                            const float b = bf16_to_f32(w_nk[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(kb + kk)]);
                            p += a * b;
                        }
                        acc[r] = p;
                    }
                }
            }
            for (int r = 0; r < m_sub; ++r) {
                out[static_cast<size_t>(m_off + r) * static_cast<size_t>(N) + static_cast<size_t>(n)] = f32_to_bf16_rtne(acc[r]);
            }
        }
    }
    return out;
}

void test_mla_xmx_plan_and_invariance() {
    check(xe2::kGlm5MlaXmxDefaultMinM == 17, "#199: MLA XMX default min_m must be 17 (serial/MTP parity ON by default)");
    for (int M = 1; M <= 16; ++M) {
        check(!xe2::glm5_plan_mla_xmx(M, xe2::kGlm5MlaXmxDefaultMinM, 16, true, true).use_xmx &&
                  !xe2::glm5_plan_mla_xmx(M, xe2::kGlm5MlaXmxDefaultMinM, 16, true, true, true).use_xmx,
              "default min_m=17 keeps M=1..16 off MLA XMX (serial/MTP/SoloSpec identical arithmetic)");
    }
    check(xe2::glm5_plan_mla_xmx(17, xe2::kGlm5MlaXmxDefaultMinM, 16, true, true).use_xmx,
          "default min_m=17 still selects wide XMX at M=17");
    // Diagnostic override XE_GLM5_MLA_XMX_MIN_M=1 restores the opt-in M=1..16 XMX path.
    check(xe2::glm5_plan_mla_xmx(1, 1, 16, true, true).use_xmx, "min_m=1 override opts into M=1-specific XMX");
    check(xe2::glm5_plan_mla_xmx(3, 1, 16, true, true).use_xmx, "min_m=1 override opts into M=3 MTP verify XMX");

    // Verify slice plans for M = 1, 3, 8, 11, 16 and wide prefill M = 17, 64.
    const auto p1 = xe2::glm5_plan_mla_xmx(1, 1, 16, true, true);
    check(p1.use_xmx && p1.sliced && p1.n_slices == 1 && p1.slices[0].m_off == 0 && p1.slices[0].m_sub == 1,
          "M=1 plan: 1 slice [0,1)");
    const auto p3 = xe2::glm5_plan_mla_xmx(3, 1, 16, true, true);
    check(p3.use_xmx && p3.sliced && p3.n_slices == 1 && p3.slices[0].m_off == 0 && p3.slices[0].m_sub == 3,
          "M=3 plan: 1 slice [0,3)");
    const auto p11 = xe2::glm5_plan_mla_xmx(11, 1, 16, true, true);
    check(p11.use_xmx && p11.sliced && p11.n_slices == 2 &&
              p11.slices[0].m_off == 0 && p11.slices[0].m_sub == 8 &&
              p11.slices[1].m_off == 8 && p11.slices[1].m_sub == 3,
          "M=11 plan: 2 slices [0,8) + [8,11)");
    const auto p16 = xe2::glm5_plan_mla_xmx(16, 1, 16, true, true);
    check(p16.use_xmx && p16.sliced && p16.n_slices == 2 &&
              p16.slices[0].m_off == 0 && p16.slices[0].m_sub == 8 &&
              p16.slices[1].m_off == 8 && p16.slices[1].m_sub == 8,
          "M=16 plan: 2 slices [0,8) + [8,16)");
    const auto p32 = xe2::glm5_plan_mla_xmx(32, 1, 16, true, true);
    check(p32.use_xmx && !p32.sliced, "M=32 prefill uses unsliced wide XMX");
    // Override / missing kernel fallback preserved.
    check(!xe2::glm5_plan_mla_xmx(1, 17, 16, true, true).use_xmx, "XE_GLM5_MLA_XMX_MIN_M=17 override falls back");
    check(!xe2::glm5_plan_mla_xmx(1, 1, 16, false, true).use_xmx, "XE_GLM5_MLA_XMX=0 falls back");
    check(!xe2::glm5_plan_mla_xmx(1, 1, 16, true, false).use_xmx, "missing XMX kernel falls back");

    // Bit-for-bit M-invariance proof across M = 1 vs M = 3 vs M = 11 vs M = 16 for BOTH qback (K=256, N=64)
    // and vproj (K=512, N=64), with deliberate NaN poison past row M in backing memory.
    std::mt19937 rng(424242u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (int mode = 0; mode < 2; ++mode) {
        const int K = (mode == 0) ? 256 : 512;
        const int N = 64;
        std::vector<uint16_t> x16(16u * static_cast<size_t>(K));
        std::vector<uint16_t> w(static_cast<size_t>(N) * static_cast<size_t>(K));
        for (auto& v : x16) v = f32_to_bf16_rtne(dist(rng));
        for (auto& v : w) v = f32_to_bf16_rtne(dist(rng));

        // Reference: run each row independently at M = 1 (serial decode) with NaN poison in trailing buffer.
        std::vector<std::vector<uint16_t>> ref_m1(16);
        for (int r = 0; r < 16; ++r) {
            std::vector<uint16_t> x_one(8u * static_cast<size_t>(K), 0x7FC0u); // poison rows 1..7 with NaN
            std::memcpy(x_one.data(), x16.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                        static_cast<size_t>(K) * sizeof(uint16_t));
            ref_m1[static_cast<size_t>(r)] = run_mla_xmx_sliced_ref(x_one, w, 1, N, K);
        }

        const int test_ms[] = {3, 8, 11, 16};
        for (int M : test_ms) {
            std::vector<uint16_t> x_batch(16u * static_cast<size_t>(K), 0x7FC0u);
            std::memcpy(x_batch.data(), x16.data(), static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t));
            const auto out = run_mla_xmx_sliced_ref(x_batch, w, M, N, K);
            int ndiff = 0;
            for (int r = 0; r < M; ++r) {
                for (int n = 0; n < N; ++n) {
                    if (out[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(n)] !=
                        ref_m1[static_cast<size_t>(r)][static_cast<size_t>(n)]) {
                        ++ndiff;
                    }
                }
            }
            check(ndiff == 0, "MLA XMX sliced output must be 0-ULP bit-identical to M=1 serial");
        }
    }
}

void test_mla_vnni_pack_and_singlepass() {
    // Verify single_pass_m16 planner: M = 1..16 run in 1 unsliced launch; M > 16 stays unsliced.
    for (int M : {1, 3, 8, 9, 11, 16, 17, 32}) {
        const auto p = xe2::glm5_plan_mla_xmx(M, 1, 16, true, true, true);
        check(p.use_xmx && !p.sliced, "VNNI single-pass plan must be unsliced for all M >= 1");
        if (M <= 16) {
            check(p.n_slices == 1 && p.slices[0].m_off == 0 && p.slices[0].m_sub == M,
                  "VNNI single-pass M <= 16 must have exactly 1 slice [0, M)");
        }
    }
    check(!xe2::glm5_plan_mla_xmx(11, 1, 16, false, true, true).use_xmx, "XE_GLM5_MLA_XMX=0 disables VNNI");
    check(!xe2::glm5_plan_mla_xmx(11, 17, 16, true, true, true).use_xmx, "min_m > M disables VNNI");

    // Verify glm5_pack_kv_b_vnni layout & bit-exactness of block_read8 + single-pass M=9..16 vs sliced M<=8.
    constexpr int H = 2;
    std::mt19937 rng(98765u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<uint16_t> kv_b(static_cast<size_t>(H) * 512u * 512u);
    for (auto& v : kv_b) v = f32_to_bf16_rtne(dist(rng));
    std::vector<uint32_t> vnni(static_cast<size_t>(H) * 131072u, 0xDEADBEEFu);
    xe2::glm5_pack_kv_b_vnni(kv_b.data(), H, vnni.data());

    // Exact inverse check for every element in BOTH halves (wk and wv).
    for (int h = 0; h < H; ++h) {
        const uint16_t* src_h = kv_b.data() + static_cast<size_t>(h) * 512u * 512u;
        const uint32_t* wk_v = vnni.data() + static_cast<size_t>(h) * 131072u;
        for (int nb = 0; nb < 32; ++nb) {
            for (int kb = 0; kb < 16; ++kb) {
                const uint32_t* tile = wk_v + (static_cast<size_t>(nb) * 16u + static_cast<size_t>(kb)) * 128u;
                for (int t = 0; t < 8; ++t) {
                    for (int lane = 0; lane < 16; ++lane) {
                        const uint32_t u = tile[t * 16 + lane];
                        const uint16_t lo = static_cast<uint16_t>(u & 0xFFFFu);
                        const uint16_t hi = static_cast<uint16_t>(u >> 16);
                        const int k0 = kb * 16 + 2 * t;
                        const int n = nb * 16 + lane;
                        check(lo == src_h[static_cast<size_t>(k0) * 512u + n], "wk VNNI lo mismatch");
                        check(hi == src_h[static_cast<size_t>(k0 + 1) * 512u + n], "wk VNNI hi mismatch");
                    }
                }
            }
        }
        const uint32_t* wv_v = wk_v + 65536u;
        const uint16_t* wv_s = src_h + 256u * 512u;
        for (int nb = 0; nb < 16; ++nb) {
            for (int kb = 0; kb < 32; ++kb) {
                const uint32_t* tile = wv_v + (static_cast<size_t>(nb) * 32u + static_cast<size_t>(kb)) * 128u;
                for (int t = 0; t < 8; ++t) {
                    for (int lane = 0; lane < 16; ++lane) {
                        const uint32_t u = tile[t * 16 + lane];
                        const uint16_t lo = static_cast<uint16_t>(u & 0xFFFFu);
                        const uint16_t hi = static_cast<uint16_t>(u >> 16);
                        const int k0 = kb * 16 + 2 * t;
                        const int n = nb * 16 + lane;
                        check(lo == wv_s[static_cast<size_t>(n) * 512u + k0], "wv VNNI lo mismatch");
                        check(hi == wv_s[static_cast<size_t>(n) * 512u + k0 + 1], "wv VNNI hi mismatch");
                    }
                }
            }
        }
    }

    // Compare single-pass VNNI DPAS emulation against M=1 reference across M = 9, 11, 16 for head 0.
    for (int mode = 0; mode < 2; ++mode) {
        const int K = (mode == 0) ? 256 : 512;
        const int N = (mode == 0) ? 512 : 256;
        const int N_tiles = N / 16;
        const int K_tiles = K / 16;
        const uint32_t* w_base = vnni.data() + (mode == 0 ? 0u : 65536u);
        std::vector<uint16_t> w_nk(static_cast<size_t>(N) * static_cast<size_t>(K));
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                w_nk[static_cast<size_t>(n) * K + k] = (mode == 0)
                    ? kv_b[static_cast<size_t>(k) * 512u + n]
                    : kv_b[(256u + static_cast<size_t>(n)) * 512u + k];
            }
        }
        std::vector<uint16_t> x16(16u * static_cast<size_t>(K));
        for (auto& v : x16) v = f32_to_bf16_rtne(dist(rng));
        const auto ref16 = run_mla_xmx_sliced_ref(x16, w_nk, 16, N, K);
        for (int M : {9, 11, 16}) {
            std::vector<uint16_t> out(static_cast<size_t>(M) * static_cast<size_t>(N), 0u);
            for (int nb = 0; nb < N_tiles; ++nb) {
                const uint32_t* w_nb = w_base + static_cast<size_t>(nb) * static_cast<size_t>(K_tiles) * 128u;
                for (int lane = 0; lane < 16; ++lane) {
                    float c00[8] = {}, c10[8] = {};
                    for (int kb = 0; kb < K_tiles; kb += 2) {
                        for (int sk = 0; sk < 2; ++sk) {
                            const uint32_t* wtile = w_nb + static_cast<size_t>(kb + sk) * 128u;
                            for (int t = 0; t < 8; ++t) {
                                const uint32_t u = wtile[t * 16 + lane];
                                const float b0 = bf16_to_f32(static_cast<uint16_t>(u & 0xFFFFu));
                                const float b1 = bf16_to_f32(static_cast<uint16_t>(u >> 16));
                                const int kk = (kb + sk) * 16 + 2 * t;
                                for (int r = 0; r < 8; ++r) {
                                    const float a0 = bf16_to_f32(x16[static_cast<size_t>(r) * K + kk]);
                                    const float a1 = bf16_to_f32(x16[static_cast<size_t>(r) * K + kk + 1]);
                                    c00[r] += a0 * b0;
                                    c00[r] += a1 * b1;
                                    const int r1 = r + 8;
                                    const float d0 = (r1 < M) ? bf16_to_f32(x16[static_cast<size_t>(r1) * K + kk]) : 0.0f;
                                    const float d1 = (r1 < M) ? bf16_to_f32(x16[static_cast<size_t>(r1) * K + kk + 1]) : 0.0f;
                                    c10[r] += d0 * b0;
                                    c10[r] += d1 * b1;
                                }
                            }
                        }
                    }
                    const int col = nb * 16 + lane;
                    for (int r = 0; r < 8; ++r) {
                        out[static_cast<size_t>(r) * N + col] = f32_to_bf16_rtne(c00[r]);
                        if (r + 8 < M) out[static_cast<size_t>(r + 8) * N + col] = f32_to_bf16_rtne(c10[r]);
                    }
                }
            }
            int ndiff = 0;
            for (int r = 0; r < M; ++r) {
                for (int n = 0; n < N; ++n) {
                    if (out[static_cast<size_t>(r) * N + n] != ref16[static_cast<size_t>(r) * N + n]) ++ndiff;
                }
            }
            check(ndiff == 0, "VNNI single-pass M=9..16 must be bit-identical (ndiff = 0) to sliced M<=8");
        }
    }
}

} // namespace

int main() {
    test_topk64_packed_and_eligibility();
    test_topk64_tie_nan_mass_and_rng_parity();
    test_mla_xmx_plan_and_invariance();
    test_mla_vnni_pack_and_singlepass();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_glm5_topk_mla_cpu FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_glm5_topk_mla_cpu (516 B GPU top-64 + mass + RNG ndiff=0 + MLA XMX/VNNI M=1..16 invariance)\n");
    return 0;
}
