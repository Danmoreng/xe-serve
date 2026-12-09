// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Gate G1: Direct op-level parity + M-invariance check for kernels/qwen4_loop.cl
// against exact FP32 CPU reference (single BF16 RNE rounding at the end).
#include "../src/l0_runtime.hpp"
#include "../src/qwen4_loop_adapter.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static inline float bf16_to_f32(uint16_t u) {
    uint32_t v = (uint32_t)u << 16;
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}
static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}
static inline int bf16_ulp_dist(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    auto to_ord = [](uint16_t x) -> int32_t {
        return (x & 0x8000u) ? -(int32_t)(x & 0x7fffu) : (int32_t)(x & 0x7fffu);
    };
    return std::abs(to_ord(a) - to_ord(b));
}

static std::vector<uint16_t> cpu_entry(const uint16_t* A, const uint16_t* S, int M,
                                       const xe2::Q4LoopHostBundle& b, int pi) {
    constexpr float eps = 1e-6f;
    std::vector<uint16_t> out((size_t)M * 8192);
    const auto& pg = b.extra_passes[(size_t)pi];
    for (int m = 0; m < M; ++m) {
        std::vector<float> cat(16384), rms_a(4), rms_ns(4);
        for (int h = 0; h < 4; ++h) {
            double sa = 0, ss = 0;
            for (int d = 0; d < 2048; ++d) {
                float af = bf16_to_f32(A[m * 8192 + h * 2048 + d]);
                float sf = bf16_to_f32(S[m * 8192 + h * 2048 + d]);
                sa += (double)af * af; ss += (double)sf * sf;
            }
            float ra = std::sqrt((float)(sa / 2048.0) + eps);
            float rs = std::sqrt((float)(ss / 2048.0) + eps);
            rms_a[h] = ra;
            double sns = 0;
            for (int d = 0; d < 2048; ++d) {
                int idx = h * 2048 + d;
                float af = bf16_to_f32(A[m * 8192 + idx]);
                float sf = bf16_to_f32(S[m * 8192 + idx]);
                float na = (af / ra) * (1.0f + b.norm_a[idx]);
                float ns = (sf / rs) * (1.0f + b.norm_s[idx]);
                cat[idx] = ns;
                cat[8192 + idx] = na;
                sns += (double)ns * ns;
            }
            rms_ns[h] = std::sqrt((float)(sns / 2048.0) + eps);
        }
        std::vector<float> u(128, 0.0f);
        for (int r = 0; r < 128; ++r) {
            double acc = 0;
            for (int k = 0; k < 16384; ++k) acc += (double)cat[k] * (double)bf16_to_f32(b.entry_a_t[(size_t)k * 128 + r]);
            u[r] = (float)acc;
        }
        std::vector<float> delta(8192, 0.0f);
        for (int d = 0; d < 8192; ++d) {
            double acc = 0;
            for (int r = 0; r < 128; ++r) acc += (double)u[r] * (double)bf16_to_f32(b.entry_b_t[(size_t)r * 8192 + d]);
            delta[d] = (float)acc;
        }
        for (int h = 0; h < 4; ++h) {
            double sd = 0;
            for (int d = 0; d < 2048; ++d) { float v = delta[h * 2048 + d]; sd += (double)v * v; }
            float rd = std::sqrt((float)(sd / 2048.0) + eps);
            for (int d = 0; d < 2048; ++d) {
                int idx = h * 2048 + d;
                float af = bf16_to_f32(A[m * 8192 + idx]);
                float s_hat = cat[idx] * (rms_a[h] / rms_ns[h]);
                float d_hat = delta[idx] * (rms_a[h] / rd);
                float y = af + pg.gs_tanh[idx] * (s_hat - af) + pg.gm_tanh[idx] * d_hat;
                out[(size_t)m * 8192 + idx] = f32_to_bf16_rne(y);
            }
        }
    }
    return out;
}

static std::vector<uint16_t> cpu_mixer(const uint16_t* X, const uint16_t* S, int M,
                                       const xe2::Q4LoopHostBundle& b, int pi, int mi) {
    constexpr float eps = 1e-6f;
    std::vector<uint16_t> out((size_t)M * 8192);
    const auto& mx = b.mixers[(size_t)mi];
    const auto& pg = b.extra_passes[(size_t)pi];
    for (int m = 0; m < M; ++m) {
        std::vector<float> uin(8192);
        for (int h = 0; h < 4; ++h) {
            double ss = 0;
            for (int d = 0; d < 2048; ++d) { float sf = bf16_to_f32(S[m * 8192 + h * 2048 + d]); ss += (double)sf * sf; }
            float rs = std::sqrt((float)(ss / 2048.0) + eps);
            for (int d = 0; d < 2048; ++d) {
                int idx = h * 2048 + d;
                uin[idx] = (bf16_to_f32(S[m * 8192 + idx]) / rs) * (1.0f + mx.norm[idx]);
            }
        }
        std::vector<float> u(128, 0.0f);
        for (int r = 0; r < 128; ++r) {
            double acc = 0;
            for (int k = 0; k < 8192; ++k) acc += (double)uin[k] * (double)bf16_to_f32(mx.mix_a_t[(size_t)k * 128 + r]);
            u[r] = (float)acc;
        }
        std::vector<float> delta(8192, 0.0f);
        for (int d = 0; d < 8192; ++d) {
            double acc = 0;
            for (int r = 0; r < 128; ++r) acc += (double)u[r] * (double)bf16_to_f32(mx.mix_b_t[(size_t)r * 8192 + d]);
            delta[d] = (float)acc;
        }
        for (int h = 0; h < 4; ++h) {
            double sx = 0, sd = 0;
            for (int d = 0; d < 2048; ++d) {
                float xf = bf16_to_f32(X[m * 8192 + h * 2048 + d]);
                float df = delta[h * 2048 + d];
                sx += (double)xf * xf; sd += (double)df * df;
            }
            float rx = std::sqrt((float)(sx / 2048.0) + eps);
            float rd = std::sqrt((float)(sd / 2048.0) + eps);
            for (int d = 0; d < 2048; ++d) {
                int idx = h * 2048 + d;
                float xf = bf16_to_f32(X[m * 8192 + idx]);
                float y = pg.one_plus_dkappa[mi][idx] * xf + pg.gamma_tanh[mi][idx] * (delta[idx] * (rx / rd));
                out[(size_t)m * 8192 + idx] = f32_to_bf16_rne(y);
            }
        }
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: test_loop_g1 <kernels_dir> <loop_t3_dir>\n"); return 2; }
    xe2::L0Runtime l0(0);
    auto b = xe2::load_qwen4_loop_bundle_host(argv[2], 3);
    auto mod = l0.load_module(argv[1], "qwen4_loop", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    auto k_ep  = l0.get_kernel(mod, "qwen4_loop_entry_prep");
    auto k_mp  = l0.get_kernel(mod, "qwen4_loop_mixer_prep");
    auto k_dn  = l0.get_kernel(mod, "qwen4_loop_lr_down");
    auto k_up  = l0.get_kernel(mod, "qwen4_loop_lr_up");
    auto k_ef  = l0.get_kernel(mod, "qwen4_loop_entry_finalize");
    auto k_mf  = l0.get_kernel(mod, "qwen4_loop_mixer_finalize");

    auto up = [&](const void* src, size_t n) { void* d = l0.alloc_device(n, 64); l0.h2d(d, src, n); l0.sync(); return d; };
    void* d_ea = up(b.entry_a_t.data(), b.entry_a_t.size() * 2);
    void* d_eb = up(b.entry_b_t.data(), b.entry_b_t.size() * 2);
    void* d_na = up(b.norm_a.data(), 8192 * 4);
    void* d_ns = up(b.norm_s.data(), 8192 * 4);
    void* d_gs = up(b.extra_passes[1].gs_tanh.data(), 8192 * 4);
    void* d_gm = up(b.extra_passes[1].gm_tanh.data(), 8192 * 4);
    void* d_ma = up(b.mixers[2].mix_a_t.data(), b.mixers[2].mix_a_t.size() * 2);
    void* d_mb = up(b.mixers[2].mix_b_t.data(), b.mixers[2].mix_b_t.size() * 2);
    void* d_mn = up(b.mixers[2].norm.data(), 8192 * 4);
    void* d_mg = up(b.extra_passes[1].gamma_tanh[2].data(), 8192 * 4);
    void* d_mk = up(b.extra_passes[1].one_plus_dkappa[2].data(), 8192 * 4);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    constexpr int Mmax = 64;
    std::vector<uint16_t> hA(Mmax * 8192), hS(Mmax * 8192), hX(Mmax * 8192);
    for (auto& v : hA) v = f32_to_bf16_rne(nd(rng));
    for (auto& v : hS) v = f32_to_bf16_rne(nd(rng));
    for (auto& v : hX) v = f32_to_bf16_rne(nd(rng));

    void* dA   = up(hA.data(), hA.size() * 2);
    void* dS   = up(hS.data(), hS.size() * 2);
    void* dX   = up(hX.data(), hX.size() * 2);
    void* dOut = l0.alloc_device(Mmax * 8192 * 2, 64);
    void* dCat = l0.alloc_device(Mmax * 16384 * 4, 64);
    void* dU   = l0.alloc_device(Mmax * 128 * 4, 64);
    void* dDel = l0.alloc_device(Mmax * 8192 * 4, 64);
    void* dRa  = l0.alloc_device(Mmax * 4 * 4, 64);
    void* dRns = l0.alloc_device(Mmax * 4 * 4, 64);

    std::vector<uint16_t> row0_entry_m1, row0_mixer_m1;
    const float eps = 1e-6f;
    for (int M : {1, 2, 8, 64}) {
        int K16 = 16384, K8 = 8192;
        l0.launch(k_ep, 4u, (uint32_t)M, 1, 256, 1, 1, dA, dS, d_na, d_ns, dCat, dRa, dRns, M, eps);
        l0.launch(k_dn, 8u, (uint32_t)M, 1, 256, 1, 1, dCat, d_ea, dU, M, K16);
        l0.launch(k_up, 32u, (uint32_t)M, 1, 256, 1, 1, dU, d_eb, dDel, M);
        l0.launch(k_ef, 4u, (uint32_t)M, 1, 256, 1, 1, dA, dCat, dDel, dRa, dRns, d_gs, d_gm, dOut, M, eps);
        std::vector<uint16_t> gpu_e(M * 8192);
        l0.d2h(gpu_e.data(), dOut, gpu_e.size() * 2);
        l0.sync();

        auto ref_e = cpu_entry(hA.data(), hS.data(), M, b, 1);
        int eq = 0, max_u = 0;
        for (size_t i = 0; i < ref_e.size(); ++i) {
            int u = bf16_ulp_dist(gpu_e[i], ref_e[i]);
            if (u == 0) ++eq;
            if (u > max_u) max_u = u;
        }
        double pct = 100.0 * eq / ref_e.size();
        std::printf("G1 Entry M=%2d: bit_equal=%.4f%% max_ulp=%d\n", M, pct, max_u);
        assert(pct >= 99.9 && max_u <= 1);
        if (M == 1) row0_entry_m1.assign(gpu_e.begin(), gpu_e.begin() + 8192);
        else assert(std::memcmp(row0_entry_m1.data(), gpu_e.data(), 8192 * 2) == 0);

        // Mixer (in-place test: copy dX -> dOut, run in-place on dOut)
        l0.d2d(dOut, dX, (size_t)M * 8192 * 2);
        l0.launch(k_mp, 4u, (uint32_t)M, 1, 256, 1, 1, dS, d_mn, dCat, M, eps);
        l0.launch(k_dn, 8u, (uint32_t)M, 1, 256, 1, 1, dCat, d_ma, dU, M, K8);
        l0.launch(k_up, 32u, (uint32_t)M, 1, 256, 1, 1, dU, d_mb, dDel, M);
        l0.launch(k_mf, 4u, (uint32_t)M, 1, 256, 1, 1, dOut, dDel, d_mk, d_mg, dOut, M, eps);
        std::vector<uint16_t> gpu_m(M * 8192);
        l0.d2h(gpu_m.data(), dOut, gpu_m.size() * 2);
        l0.sync();

        auto ref_m = cpu_mixer(hX.data(), hS.data(), M, b, 1, 2);
        eq = 0; max_u = 0;
        for (size_t i = 0; i < ref_m.size(); ++i) {
            int u = bf16_ulp_dist(gpu_m[i], ref_m[i]);
            if (u == 0) ++eq;
            if (u > max_u) max_u = u;
        }
        pct = 100.0 * eq / ref_m.size();
        std::printf("G1 Mixer M=%2d: bit_equal=%.4f%% max_ulp=%d\n", M, pct, max_u);
        assert(pct >= 99.9 && max_u <= 1);
        if (M == 1) row0_mixer_m1.assign(gpu_m.begin(), gpu_m.begin() + 8192);
        else assert(std::memcmp(row0_mixer_m1.data(), gpu_m.data(), 8192 * 2) == 0);
    }
    std::printf("ALL GATE G1 KERNEL PARITY & M-INVARIANCE CHECKS PASSED!\n");
    return 0;
}
