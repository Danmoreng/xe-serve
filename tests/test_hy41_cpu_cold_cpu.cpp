// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Pure CPU unit test & DDR5 throughput benchmark for Hy4.1-flash CPU cold-expert executor
// (src/hy41_cpu_cold_moe.hpp).

#include "hy41_cpu_cold_moe.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace xe2;

namespace {

static int g_failures = 0;

#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);           \
            std::fprintf(stderr, __VA_ARGS__);                                             \
            std::fprintf(stderr, "\n");                                                    \
            if (g_failures > 20) std::exit(1);                                             \
        }                                                                                  \
    } while (0)

template <typename Fn>
static void expect_throw(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "%s: expected exception", label);
}

static inline float ref_bf2f(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t ref_f2bf(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline size_t align_up_sz(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

struct SyntheticExpert {
    std::vector<uint8_t> slab;
    std::array<size_t, 4> off{};
    size_t weight_bytes = 0;
};

static SyntheticExpert make_random_expert(std::mt19937& rng, int latent, int inter, float scale_std) {
    SyntheticExpert e;
    const std::array<size_t, 4> bytes = {
        static_cast<size_t>(2 * inter) * static_cast<size_t>(latent / 8) * sizeof(uint32_t),
        static_cast<size_t>(2 * inter) * static_cast<size_t>(latent / 128) * sizeof(uint16_t),
        static_cast<size_t>(latent) * static_cast<size_t>(inter / 8) * sizeof(uint32_t),
        static_cast<size_t>(latent) * static_cast<size_t>(inter / 128) * sizeof(uint16_t),
    };
    size_t cur = 0;
    for (int t = 0; t < 4; ++t) {
        e.off[static_cast<size_t>(t)] = cur;
        e.weight_bytes += bytes[static_cast<size_t>(t)];
        cur = align_up_sz(cur + bytes[static_cast<size_t>(t)], 256);
    }
    e.slab.resize(align_up_sz(cur, 4096), 0);

    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);
    std::normal_distribution<float> sc_dist(0.0f, scale_std);

    auto* gu_p = reinterpret_cast<uint32_t*>(e.slab.data() + e.off[0]);
    for (size_t i = 0; i < bytes[0] / sizeof(uint32_t); ++i) gu_p[i] = u32_dist(rng);

    auto* gu_s = reinterpret_cast<uint16_t*>(e.slab.data() + e.off[1]);
    for (size_t i = 0; i < bytes[1] / sizeof(uint16_t); ++i) gu_s[i] = ref_f2bf(sc_dist(rng));

    auto* dn_p = reinterpret_cast<uint32_t*>(e.slab.data() + e.off[2]);
    for (size_t i = 0; i < bytes[2] / sizeof(uint32_t); ++i) dn_p[i] = u32_dist(rng);

    auto* dn_s = reinterpret_cast<uint16_t*>(e.slab.data() + e.off[3]);
    for (size_t i = 0; i < bytes[3] / sizeof(uint16_t); ++i) dn_s[i] = ref_f2bf(sc_dist(rng));

    return e;
}

// Reference oracle matching kernels/hy41_ops.cl:
//   hy41_int4_g128_moe_gate_up_swiglu_bf16 + hy41_int4_g128_moe_down_accum_f32
static void ref_expert_eval(const uint16_t* x_bf16,
                            const uint32_t* gu_p,
                            const uint16_t* gu_s,
                            const uint32_t* dn_p,
                            const uint16_t* dn_s,
                            float weight,
                            float* acc_out_f32,
                            int latent,
                            int inter,
                            float swiglu_limit) {
    const int k_words = latent >> 3;
    const int k_groups = latent >> 7;
    std::vector<uint16_t> h_bf16(static_cast<size_t>(inter), 0);

    for (int n = 0; n < inter; ++n) {
        const uint32_t* gp = gu_p + static_cast<size_t>(n) * static_cast<size_t>(k_words);
        const uint32_t* up = gu_p + static_cast<size_t>(n + inter) * static_cast<size_t>(k_words);
        const uint16_t* gs = gu_s + static_cast<size_t>(n) * static_cast<size_t>(k_groups);
        const uint16_t* us = gu_s + static_cast<size_t>(n + inter) * static_cast<size_t>(k_groups);
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (int g = 0; g < k_groups; ++g) {
            float g_blk = 0.0f;
            float u_blk = 0.0f;
            for (int w = 0; w < 16; ++w) {
                const int widx = (g << 4) + w;
                const uint32_t gw = gp[widx];
                const uint32_t uw = up[widx];
                const int kbase = widx << 3;
                for (int b = 0; b < 8; ++b) {
                    const float xv = ref_bf2f(x_bf16[kbase + b]);
                    const float wg = static_cast<float>(static_cast<int>((gw >> (4 * b)) & 0xFu) - 8);
                    const float wu = static_cast<float>(static_cast<int>((uw >> (4 * b)) & 0xFu) - 8);
                    g_blk = std::fma(xv, wg, g_blk);
                    u_blk = std::fma(xv, wu, u_blk);
                }
            }
            g_acc = std::fma(g_blk, ref_bf2f(gs[g]), g_acc);
            u_acc = std::fma(u_blk, ref_bf2f(us[g]), u_acc);
        }
        if (swiglu_limit > 0.0f) {
            g_acc = std::min(g_acc, swiglu_limit);
            u_acc = std::clamp(u_acc, -swiglu_limit, swiglu_limit);
        }
        const float silu = g_acc / (1.0f + std::exp(-g_acc));
        h_bf16[static_cast<size_t>(n)] = ref_f2bf(silu * u_acc);
    }

    const int d_words = inter >> 3;
    const int d_groups = inter >> 7;
    for (int n = 0; n < latent; ++n) {
        const uint32_t* dp = dn_p + static_cast<size_t>(n) * static_cast<size_t>(d_words);
        const uint16_t* ds = dn_s + static_cast<size_t>(n) * static_cast<size_t>(d_groups);
        float acc = 0.0f;
        for (int g = 0; g < d_groups; ++g) {
            float blk = 0.0f;
            for (int w = 0; w < 16; ++w) {
                const int widx = (g << 4) + w;
                const uint32_t dw = dp[widx];
                const int kbase = widx << 3;
                for (int b = 0; b < 8; ++b) {
                    const float hv = ref_bf2f(h_bf16[static_cast<size_t>(kbase + b)]);
                    const float wd = static_cast<float>(static_cast<int>((dw >> (4 * b)) & 0xFu) - 8);
                    blk = std::fma(hv, wd, blk);
                }
            }
            acc = std::fma(blk, ref_bf2f(ds[g]), acc);
        }
        acc_out_f32[n] += acc * weight;
    }
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b, double* out_rel = nullptr) {
    double m = 0.0;
    double mr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        m = std::max(m, d);
        mr = std::max(mr, d / std::max(1.0, std::fabs(static_cast<double>(a[i]))));
    }
    if (out_rel) *out_rel = mr;
    return m;
}

static double test_m1_parity(double& out_scalar_err) {
    std::mt19937 rng(42);
    constexpr int latent = 1536;
    constexpr int inter = 1536;
    constexpr int n_experts = 6;

    std::normal_distribution<float> x_dist(0.0f, 1.5f);
    std::vector<uint16_t> x_bf16(latent);
    for (int i = 0; i < latent; ++i) x_bf16[static_cast<size_t>(i)] = ref_f2bf(x_dist(rng));

    std::vector<SyntheticExpert> experts;
    std::vector<Hy41CpuExpertTask> tasks;
    for (int e = 0; e < n_experts; ++e) {
        // Larger scale on first expert exercises SwiGLU upper/two-sided clamping at limit=10.0.
        const float sc_std = (e == 0) ? 0.12f : 0.03f;
        experts.push_back(make_random_expert(rng, latent, inter, sc_std));
    }
    for (int e = 0; e < n_experts; ++e) {
        tasks.push_back(Hy41CpuExpertTask::from_slot(
            experts[static_cast<size_t>(e)].slab.data(),
            experts[static_cast<size_t>(e)].off,
            0.25f + 0.1f * static_cast<float>(e)));
    }

    // Seed non-zero initial accumulator to verify += semantics.
    std::vector<float> ref_acc(latent);
    for (int i = 0; i < latent; ++i) ref_acc[static_cast<size_t>(i)] = 0.01f * static_cast<float>(i % 17 - 8);
    std::vector<float> avx_acc = ref_acc;
    std::vector<float> scl_acc = ref_acc;

    for (int e = 0; e < n_experts; ++e) {
        ref_expert_eval(x_bf16.data(), tasks[static_cast<size_t>(e)].gate_up_packed,
                        tasks[static_cast<size_t>(e)].gate_up_scale,
                        tasks[static_cast<size_t>(e)].down_packed,
                        tasks[static_cast<size_t>(e)].down_scale,
                        tasks[static_cast<size_t>(e)].weight,
                        ref_acc.data(), latent, inter, 10.0f);
    }

    Hy41CpuColdMoePool pool(8);
    pool.execute_m1(x_bf16.data(), tasks.data(), n_experts, avx_acc.data(), latent, inter, 10.0f);
    double avx_rel = 0.0;
    const double avx_err = max_abs_diff(ref_acc, avx_acc, &avx_rel);

    pool.set_force_scalar(true);
    pool.execute_m1(x_bf16.data(), tasks.data(), n_experts, scl_acc.data(), latent, inter, 10.0f);
    double scl_rel = 0.0;
    out_scalar_err = max_abs_diff(ref_acc, scl_acc, &scl_rel);

    CHECK(avx_rel < 2e-4 && avx_err < 5e-4, "M=1 AVX2 parity max_abs_err=%.6g rel=%.6g", avx_err, avx_rel);
    CHECK(scl_rel < 2e-4 && out_scalar_err < 5e-4, "M=1 scalar parity max_abs_err=%.6g rel=%.6g", out_scalar_err, scl_rel);

    // Also test swiglu_limit=0.0 (unclamped) and n_tasks=1 with 1 thread.
    std::vector<float> ref_unclamped(latent, 0.0f), got_unclamped(latent, 0.0f);
    ref_expert_eval(x_bf16.data(), tasks[1].gate_up_packed, tasks[1].gate_up_scale,
                    tasks[1].down_packed, tasks[1].down_scale,
                    tasks[1].weight, ref_unclamped.data(), latent, inter, 0.0f);
    Hy41CpuColdMoePool pool1(1);
    pool1.execute_m1(x_bf16.data(), &tasks[1], 1, got_unclamped.data(), latent, inter, 0.0f);
    double unc_rel = 0.0;
    const double unclamped_err = max_abs_diff(ref_unclamped, got_unclamped, &unc_rel);
    CHECK(unc_rel < 1e-4 && unclamped_err < 5e-4, "M=1 unclamped 1T parity max_abs_err=%.6g rel=%.6g", unclamped_err, unc_rel);

    return avx_err;
}

static double test_batch_parity(int M, double& out_scalar_err) {
    std::mt19937 rng(1000u + static_cast<uint32_t>(M));
    constexpr int latent = 256;
    constexpr int inter = 256;
    constexpr int n_experts = 5;

    std::normal_distribution<float> x_dist(0.0f, 1.2f);
    std::vector<uint16_t> x_bf16(static_cast<size_t>(M) * static_cast<size_t>(latent));
    for (size_t i = 0; i < x_bf16.size(); ++i) x_bf16[i] = ref_f2bf(x_dist(rng));

    std::vector<SyntheticExpert> experts;
    for (int e = 0; e < n_experts; ++e) {
        experts.push_back(make_random_expert(rng, latent, inter, 0.04f));
    }

    std::vector<Hy41CpuBatchTask> btasks;
    for (int e = 0; e < n_experts; ++e) {
        auto bt = Hy41CpuBatchTask::from_slot(experts[static_cast<size_t>(e)].slab.data(),
                                              experts[static_cast<size_t>(e)].off);
        if (e == 0) {
            // Empty task (count == 0) to verify clean skip.
            bt.count = 0;
        } else if (e == 1) {
            // Exercise every token in [0..M) hitting one expert (including M > 8 when M=12 or 16!).
            bt.count = M;
            for (int m = 0; m < M; ++m) {
                bt.tok_idx[static_cast<size_t>(m)] = M - 1 - m;
                bt.weights[static_cast<size_t>(m)] = 0.1f + 0.05f * static_cast<float>(m);
            }
        } else {
            bt.count = std::min(M, 1 + e);
            for (int c = 0; c < bt.count; ++c) {
                bt.tok_idx[static_cast<size_t>(c)] = (c * 3 + e) % M;
                bt.weights[static_cast<size_t>(c)] = 0.3f + 0.07f * static_cast<float>(c);
            }
        }
        btasks.push_back(bt);
    }

    std::vector<float> ref_acc(static_cast<size_t>(M) * static_cast<size_t>(latent), 0.25f);
    std::vector<float> avx_acc = ref_acc;
    std::vector<float> scl_acc = ref_acc;

    for (const auto& bt : btasks) {
        for (int c = 0; c < bt.count; ++c) {
            const int m = bt.tok_idx[static_cast<size_t>(c)];
            ref_expert_eval(x_bf16.data() + static_cast<size_t>(m) * static_cast<size_t>(latent),
                            bt.gate_up_packed, bt.gate_up_scale,
                            bt.down_packed, bt.down_scale,
                            bt.weights[static_cast<size_t>(c)],
                            ref_acc.data() + static_cast<size_t>(m) * static_cast<size_t>(latent),
                            latent, inter, 10.0f);
        }
    }

    Hy41CpuColdMoePool pool(8);
    pool.execute_batch(x_bf16.data(), M, btasks.data(), n_experts, avx_acc.data(), latent, inter, 10.0f);
    const double avx_err = max_abs_diff(ref_acc, avx_acc);

    pool.set_force_scalar(true);
    pool.execute_batch(x_bf16.data(), M, btasks.data(), n_experts, scl_acc.data(), latent, inter, 10.0f);
    out_scalar_err = max_abs_diff(ref_acc, scl_acc);

    CHECK(avx_err < 1e-4, "Batch M=%d AVX2 parity max_abs_err=%.6g too large", M, avx_err);
    CHECK(out_scalar_err < 1e-4, "Batch M=%d scalar parity max_abs_err=%.6g too large", M, out_scalar_err);
    return avx_err;
}

static void test_validation_and_lifecycle() {
    Hy41CpuColdMoePool pool(4);
    uint16_t dummy_x[128] = {};
    float dummy_out[128] = {};
    Hy41CpuExpertTask dummy_task{};
    Hy41CpuBatchTask dummy_btask{};

    // n_tasks == 0 is a clean no-op
    pool.execute_m1(dummy_x, nullptr, 0, dummy_out, 128, 128, 10.0f);
    pool.execute_batch(dummy_x, 8, nullptr, 0, dummy_out, 128, 128, 10.0f);

    expect_throw([&] { pool.execute_m1(dummy_x, &dummy_task, 1, dummy_out, 100, 128, 10.0f); }, "bad latent");
    expect_throw([&] { pool.execute_m1(dummy_x, &dummy_task, 1, dummy_out, 128, 192, 10.0f); }, "bad inter");
    expect_throw([&] { pool.execute_m1(nullptr, &dummy_task, 1, dummy_out, 128, 128, 10.0f); }, "null x");
    expect_throw([&] { pool.execute_m1(dummy_x, &dummy_task, 1, dummy_out, 128, 128, 10.0f); }, "null task ptrs");
    expect_throw([&] { pool.execute_batch(dummy_x, 0, &dummy_btask, 1, dummy_out, 128, 128, 10.0f); }, "M=0");
    expect_throw([&] { pool.execute_batch(dummy_x, 17, &dummy_btask, 1, dummy_out, 128, 128, 10.0f); }, "M=17");

    uint32_t w_dummy[16] = {};
    uint16_t s_dummy[4] = {};
    dummy_btask = {w_dummy, s_dummy, w_dummy, s_dummy, 1, {8}, {1.0f}};
    expect_throw([&] { pool.execute_batch(dummy_x, 8, &dummy_btask, 1, dummy_out, 128, 128, 10.0f); }, "bad tok_idx");
}

static void run_benchmark() {
    constexpr int latent = 1536;
    constexpr int inter = 1536;
    constexpr int n_experts_m1 = 16;   // full top-16 missed experts in 1 layer
    constexpr int n_experts_m8 = 32;   // 32 unique Host-RAM experts across DFly2.1 M=8 verify
    constexpr int n_pool_experts = 64; // > L3 size (~223 MiB total) so weights stream from Host DRAM

    std::mt19937 rng(777);
    std::vector<SyntheticExpert> pool_experts;
    pool_experts.reserve(n_pool_experts);
    for (int i = 0; i < n_pool_experts; ++i) {
        pool_experts.push_back(make_random_expert(rng, latent, inter, 0.02f));
    }
    const double mb_per_expert = static_cast<double>(pool_experts[0].weight_bytes) / 1e6;

    std::vector<uint16_t> x_m8(8 * latent);
    for (size_t i = 0; i < x_m8.size(); ++i) x_m8[i] = ref_f2bf(0.5f * static_cast<float>((i % 13) - 6));

    std::vector<float> acc_m1(latent, 0.0f);
    std::vector<float> acc_m8(8 * latent, 0.0f);

    const std::array<int, 3> thread_counts = {8, 12, 16};
    std::printf("\n=== Hy4.1 CPU Cold-Expert Executor Benchmark (latent=%d, inter=%d, %.3f MB/expert) ===\n",
                latent, inter, mb_per_expert);

    for (int nt : thread_counts) {
        Hy41CpuColdMoePool pool(nt);

        // M=1 benchmark cycling through 64 experts (16 experts per call -> 4 sets) to avoid L3 caching.
        std::vector<Hy41CpuExpertTask> t_m1(n_experts_m1);
        auto prep_m1 = [&](int wave) {
            for (int i = 0; i < n_experts_m1; ++i) {
                const auto& ex = pool_experts[static_cast<size_t>((wave * n_experts_m1 + i) % n_pool_experts)];
                t_m1[static_cast<size_t>(i)] = Hy41CpuExpertTask::from_slot(ex.slab.data(), ex.off, 0.125f);
            }
        };
        for (int w = 0; w < 4; ++w) {
            prep_m1(w);
            pool.execute_m1(x_m8.data(), t_m1.data(), n_experts_m1, acc_m1.data(), latent, inter, 10.0f);
        }

        constexpr int kItersM1 = 24;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kItersM1; ++it) {
            prep_m1(it);
            pool.execute_m1(x_m8.data(), t_m1.data(), n_experts_m1, acc_m1.data(), latent, inter, 10.0f);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec_m1 = std::chrono::duration<double>(t1 - t0).count();
        const double total_bytes_m1 = static_cast<double>(kItersM1) * n_experts_m1 * static_cast<double>(pool_experts[0].weight_bytes);
        const double gbps_m1 = (total_bytes_m1 / 1e9) / sec_m1;
        const double ms_per_exp_m1 = (sec_m1 * 1e3) / (kItersM1 * n_experts_m1);

        // M=8 DFly2.1 verify benchmark: 32 unique experts, average 4 token hits per expert (128 total hits).
        std::vector<Hy41CpuBatchTask> t_m8(n_experts_m8);
        auto prep_m8 = [&](int wave) {
            for (int i = 0; i < n_experts_m8; ++i) {
                const auto& ex = pool_experts[static_cast<size_t>((wave * n_experts_m8 + i) % n_pool_experts)];
                auto bt = Hy41CpuBatchTask::from_slot(ex.slab.data(), ex.off);
                bt.count = 4;
                for (int c = 0; c < 4; ++c) {
                    bt.tok_idx[static_cast<size_t>(c)] = (i + c * 2) & 7;
                    bt.weights[static_cast<size_t>(c)] = 0.2f;
                }
                t_m8[static_cast<size_t>(i)] = bt;
            }
        };
        for (int w = 0; w < 2; ++w) {
            prep_m8(w);
            pool.execute_batch(x_m8.data(), 8, t_m8.data(), n_experts_m8, acc_m8.data(), latent, inter, 10.0f);
        }
        constexpr int kItersM8 = 12;
        const auto b0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kItersM8; ++it) {
            prep_m8(it);
            pool.execute_batch(x_m8.data(), 8, t_m8.data(), n_experts_m8, acc_m8.data(), latent, inter, 10.0f);
        }
        const auto b1 = std::chrono::steady_clock::now();
        const double sec_m8 = std::chrono::duration<double>(b1 - b0).count();
        const double total_bytes_m8 = static_cast<double>(kItersM8) * n_experts_m8 * static_cast<double>(pool_experts[0].weight_bytes);
        const double gbps_m8 = (total_bytes_m8 / 1e9) / sec_m8;
        const double ms_per_exp_m8 = (sec_m8 * 1e3) / (kItersM8 * n_experts_m8);

        std::printf("  [%2dT | %s]  M=1: %6.2f GB/s (%6.4f ms/expert)  |  M=8 (4 hits/exp): %6.2f GB/s (%6.4f ms/expert)\n",
                    pool.num_threads(), pool.isa_name(),
                    gbps_m1, ms_per_exp_m1, gbps_m8, ms_per_exp_m8);
    }
}

} // namespace

int main() {
    Hy41CpuColdMoePool probe;
    std::printf("Hy41CpuColdMoePool ISA=%s threads=%d\n", probe.isa_name(), probe.num_threads());

    double m1_scl_err = 0.0;
    const double m1_avx_err = test_m1_parity(m1_scl_err);

    double m8_scl_err = 0.0;
    const double m8_avx_err = test_batch_parity(8, m8_scl_err);

    double m2_scl_err = 0.0;
    const double m2_avx_err = test_batch_parity(2, m2_scl_err);

    double m16_scl_err = 0.0;
    const double m16_avx_err = test_batch_parity(16, m16_scl_err);

    test_validation_and_lifecycle();

    std::printf("Parity max_abs_err: M=1 avx=%.3e scl=%.3e | M=2 avx=%.3e | M=8 avx=%.3e scl=%.3e | M=16 avx=%.3e\n",
                m1_avx_err, m1_scl_err, m2_avx_err, m8_avx_err, m8_scl_err, m16_avx_err);

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED with %d errors\n", g_failures);
        return 1;
    }

    run_benchmark();
    std::printf("[PASS] test_hy41_cpu_cold_cpu\n");
    return 0;
}
