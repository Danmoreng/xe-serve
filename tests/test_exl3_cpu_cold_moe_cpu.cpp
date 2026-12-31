// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit test for the hybrid CPU-compute cold-RAM EXL3 (mul1) MoE module
// (src/exl3_cpu_cold_moe.hpp): exact numerical parity vs reference EXL3 dequant + matmul +
// clamped SwiGLU across all supported bitrates, both production shapes, async/validation
// contracts, and a built-in CPU throughput self-test on real supertile sizes.

#include "exl3_cpu_cold_moe.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace xe2;

static int g_failures = 0;

#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);           \
            std::fprintf(stderr, __VA_ARGS__);                                             \
            std::fprintf(stderr, "\n");                                                    \
            if (g_failures > 30) std::exit(1);                                             \
        }                                                                                  \
    } while (0)

template <typename Fn>
static void expect_throw(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "%s: expected std::exception", label);
}

// =========================================================================
// Synthetic Expert Builder (raw trellis + packed supertile host slot)
// =========================================================================

struct SynthExpert {
    int H = 0;
    int I = 0;
    std::array<int, 3> bits2{};
    std::vector<uint16_t> raw_gate, raw_up, raw_down;
    std::vector<uint16_t> suh_gate, svh_gate, suh_up, svh_up, suh_down, svh_down;
    std::vector<uint8_t> slot;
    std::array<size_t, 9> off{};
    size_t slot_bytes = 0;
};

static void gen_exl3_part(int K, int N, int bits2, float scale_lo, float scale_hi, std::mt19937& rng,
                          std::vector<uint16_t>& raw, std::vector<uint16_t>& suh,
                          std::vector<uint16_t>& svh, std::vector<uint32_t>& pack) {
    const int nw16 = 8 * bits2;
    raw.resize(static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(nw16));
    for (auto& v : raw) v = static_cast<uint16_t>(rng());
    std::uniform_real_distribution<float> dist(scale_lo, scale_hi);
    suh.resize(static_cast<size_t>(K));
    svh.resize(static_cast<size_t>(N));
    for (auto& v : suh) v = exl3_f32_to_f16(((rng() & 1u) ? 1.0f : -1.0f) * dist(rng));
    for (auto& v : svh) v = exl3_f32_to_f16(((rng() & 1u) ? 1.0f : -1.0f) * dist(rng));
    exl3_pack_supertile(raw.data(), K, N, bits2, pack, 1);
}

static SynthExpert make_synth_expert(int H, int I, int bg, int bu, int bd,
                                     float scale_lo, float scale_hi, std::mt19937& rng,
                                     float down_scale_lo = -1.0f, float down_scale_hi = -1.0f) {
    if (down_scale_lo < 0.0f) down_scale_lo = scale_lo;
    if (down_scale_hi < 0.0f) down_scale_hi = scale_hi;
    SynthExpert ex;
    ex.H = H;
    ex.I = I;
    ex.bits2 = {bg, bu, bd};
    std::vector<uint32_t> pg, pu, pd;
    gen_exl3_part(H, I, bg, scale_lo, scale_hi, rng, ex.raw_gate, ex.suh_gate, ex.svh_gate, pg);
    gen_exl3_part(H, I, bu, scale_lo, scale_hi, rng, ex.raw_up, ex.suh_up, ex.svh_up, pu);
    gen_exl3_part(I, H, bd, down_scale_lo, down_scale_hi, rng, ex.raw_down, ex.suh_down, ex.svh_down, pd);

    size_t cur = 0;
    auto add_part = [&](size_t bytes, int idx) {
        ex.off[static_cast<size_t>(idx)] = cur;
        cur += (bytes + 255u) / 256u * 256u;
    };
    add_part(pg.size() * 4u, 0); add_part(ex.suh_gate.size() * 2u, 1); add_part(ex.svh_gate.size() * 2u, 2);
    add_part(pu.size() * 4u, 3); add_part(ex.suh_up.size() * 2u, 4); add_part(ex.svh_up.size() * 2u, 5);
    add_part(pd.size() * 4u, 6); add_part(ex.suh_down.size() * 2u, 7); add_part(ex.svh_down.size() * 2u, 8);
    ex.slot_bytes = cur;
    ex.slot.assign(cur, 0);
    auto put = [&](const void* p, size_t bytes, int idx) {
        std::memcpy(ex.slot.data() + ex.off[static_cast<size_t>(idx)], p, bytes);
    };
    put(pg.data(), pg.size() * 4u, 0); put(ex.suh_gate.data(), ex.suh_gate.size() * 2u, 1); put(ex.svh_gate.data(), ex.svh_gate.size() * 2u, 2);
    put(pu.data(), pu.size() * 4u, 3); put(ex.suh_up.data(), ex.suh_up.size() * 2u, 4); put(ex.svh_up.data(), ex.svh_up.size() * 2u, 5);
    put(pd.data(), pd.size() * 4u, 6); put(ex.suh_down.data(), ex.suh_down.size() * 2u, 7); put(ex.svh_down.data(), ex.svh_down.size() * 2u, 8);
    return ex;
}

// =========================================================================
// Exact Reference Oracle (canonical raw-trellis decoder + FP64 matmul + FWHT)
// =========================================================================

static void ref_rotate_row(const uint16_t* x_bf16, const std::vector<uint16_t>& suh, int K,
                           std::vector<float>& xr) {
    xr.resize(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        xr[static_cast<size_t>(k)] = exl3_bf16_to_f32(x_bf16[k]) * exl3_f16_to_f32(suh[static_cast<size_t>(k)]);
    }
    for (int k0 = 0; k0 < K; k0 += 128) exl3_fwht_inplace(xr.data() + k0, 128);
}

static void ref_proj_T(const std::vector<float>& x_rot, const std::vector<uint16_t>& svh,
                       const std::vector<float>& T, int K, int N, std::vector<float>& out) {
    std::vector<double> z(static_cast<size_t>(N), 0.0);
    for (int k = 0; k < K; ++k) {
        const double xv = static_cast<double>(x_rot[static_cast<size_t>(k)]);
        const float* tr = T.data() + static_cast<size_t>(k) * static_cast<size_t>(N);
        for (int n = 0; n < N; ++n) z[static_cast<size_t>(n)] += xv * static_cast<double>(tr[n]);
    }
    out.resize(static_cast<size_t>(N));
    for (int n = 0; n < N; ++n) out[static_cast<size_t>(n)] = static_cast<float>(z[static_cast<size_t>(n)]);
    for (int n0 = 0; n0 < N; n0 += 128) exl3_fwht_inplace(out.data() + n0, 128);
    for (int n = 0; n < N; ++n) {
        out[static_cast<size_t>(n)] *= exl3_f16_to_f32(svh[static_cast<size_t>(n)]);
    }
}

struct TaskSpec {
    int expert_idx = 0;
    int n_rows = 0;
    int rows[kExl3CpuColdMaxRowsPerExpert] = {};
    float weights[kExl3CpuColdMaxRowsPerExpert] = {};
};

static std::vector<Exl3CpuColdTask> make_tasks(const std::vector<SynthExpert>& experts,
                                               const std::vector<TaskSpec>& specs) {
    std::vector<Exl3CpuColdTask> tasks(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        const SynthExpert& ex = experts[static_cast<size_t>(specs[i].expert_idx)];
        Exl3CpuColdTask& t = tasks[i];
        t.slot = ex.slot.data();
        t.off = ex.off;
        t.bits2 = ex.bits2;
        t.n_rows = specs[i].n_rows;
        for (int r = 0; r < t.n_rows; ++r) {
            t.rows[r] = specs[i].rows[r];
            t.weights[r] = specs[i].weights[r];
        }
    }
    return tasks;
}

static std::vector<float> compute_reference(const std::vector<SynthExpert>& experts,
                                            const std::vector<TaskSpec>& specs,
                                            const std::vector<uint16_t>& x_bf16,
                                            int M, int H, int I, float swiglu_limit) {
    std::vector<float> acc(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
    std::vector<int> done(experts.size(), 0);
    for (const TaskSpec& sp : specs) {
        const size_t ei = static_cast<size_t>(sp.expert_idx);
        if (done[ei]) continue;
        done[ei] = 1;
        const SynthExpert& ex = experts[ei];
        std::vector<float> Tg, Tu, Td;
        exl3_decode_raw_trellis_to_T(ex.raw_gate.data(), ex.H, ex.I, ex.bits2[0], Tg);
        exl3_decode_raw_trellis_to_T(ex.raw_up.data(), ex.H, ex.I, ex.bits2[1], Tu);
        exl3_decode_raw_trellis_to_T(ex.raw_down.data(), ex.I, ex.H, ex.bits2[2], Td);

        for (const TaskSpec& sp2 : specs) {
            if (sp2.expert_idx != sp.expert_idx) continue;
            for (int r = 0; r < sp2.n_rows; ++r) {
                const int m = sp2.rows[r];
                const float weight = sp2.weights[r];
                const uint16_t* xrow = x_bf16.data() + static_cast<size_t>(m) * static_cast<size_t>(H);
                std::vector<float> xg, xu;
                ref_rotate_row(xrow, ex.suh_gate, H, xg);
                ref_rotate_row(xrow, ex.suh_up, H, xu);
                std::vector<float> yg, yu;
                ref_proj_T(xg, ex.svh_gate, Tg, H, I, yg);
                ref_proj_T(xu, ex.svh_up, Tu, H, I, yu);
                std::vector<float> act(static_cast<size_t>(I));
                for (int i = 0; i < I; ++i) {
                    float g = yg[static_cast<size_t>(i)];
                    float u = yu[static_cast<size_t>(i)];
                    if (swiglu_limit > 0.0f) {
                        u = std::min(std::max(u, -swiglu_limit), swiglu_limit);
                        if (g > swiglu_limit) g = swiglu_limit;
                    }
                    const float h = (g / (1.0f + std::exp(-g))) * u * weight;
                    act[static_cast<size_t>(i)] = h * exl3_f16_to_f32(ex.suh_down[static_cast<size_t>(i)]);
                }
                for (int i0 = 0; i0 < I; i0 += 128) exl3_fwht_inplace(act.data() + i0, 128);
                std::vector<float> yd;
                ref_proj_T(act, ex.svh_down, Td, I, H, yd);
                float* dst = acc.data() + static_cast<size_t>(m) * static_cast<size_t>(H);
                for (int c = 0; c < H; ++c) dst[c] += yd[static_cast<size_t>(c)];
            }
        }
    }
    (void)M;
    return acc;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size(), "max_abs_diff size mismatch (%zu vs %zu)", a.size(), b.size());
    float e = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
        e = std::max(e, std::fabs(a[i] - b[i]));
    }
    return e;
}

static std::vector<uint16_t> make_x_bf16(int M, int H, std::mt19937& rng) {
    std::vector<uint16_t> x(static_cast<size_t>(M) * static_cast<size_t>(H));
    for (size_t i = 0; i < x.size(); ++i) {
        const float v = std::sin(0.017f * static_cast<float>((i * 131u + rng() % 97u) % 1000u)) +
                        0.15f * std::cos(0.031f * static_cast<float>(i % 257u));
        x[i] = exl3_f32_to_bf16_rtne(v);
    }
    return x;
}

static void run_parity_case(const char* label, const std::vector<SynthExpert>& experts,
                            const std::vector<TaskSpec>& specs, int M, int H, int I,
                            float swiglu_limit, Exl3CpuColdIsa isa, int threads) {
    std::mt19937 rng(0x5EEDu + static_cast<unsigned>(H + I + M));
    const std::vector<uint16_t> x = make_x_bf16(M, H, rng);
    const std::vector<float> ref = compute_reference(experts, specs, x, M, H, I, swiglu_limit);
    const std::vector<Exl3CpuColdTask> tasks = make_tasks(experts, specs);

    Exl3CpuColdMoePool pool(H, I, threads, kExl3CpuColdMaxTokens, 64, isa, 50);
    std::vector<float> out(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
    Exl3CpuColdStats stats;
    pool.run_sync(x.data(), M, tasks.data(), static_cast<int>(tasks.size()), swiglu_limit, out.data(), &stats);
    const float err = max_abs_diff(out, ref);
    CHECK(err < 1e-3f, "%s: max abs err %g >= 1e-3 (isa=%s threads=%d)", label, err,
          exl3_cpu_cold_isa_name(pool.isa()), threads);
    CHECK(stats.jobs == 1, "%s: stats.jobs=%llu", label, static_cast<unsigned long long>(stats.jobs));
    CHECK(stats.pair_rows > 0, "%s: stats.pair_rows=0", label);
    std::printf("  [parity] %-46s max_abs_err=%.3e (isa=%s, %d threads)\n",
                label, static_cast<double>(err), exl3_cpu_cold_isa_name(pool.isa()), threads);
}

// =========================================================================
// Tests
// =========================================================================

static void test_small_all_bitrates() {
    std::printf("[test] small-shape exact parity across all supported bits2\n");
    const int H = 256, I = 128;
    std::mt19937 rng(20261216u);
    const bool has_avx2 = exl3_cpu_cold_detect_isa() == Exl3CpuColdIsa::Avx2;
    for (int bits2 : {2, 3, 4, 5, 6, 7, 8, 10, 12}) {
        std::vector<SynthExpert> experts;
        experts.push_back(make_synth_expert(H, I, bits2, bits2, bits2, 0.25f, 0.55f, rng));
        TaskSpec sp;
        sp.expert_idx = 0; sp.n_rows = 2;
        sp.rows[0] = 0; sp.weights[0] = 0.7f;
        sp.rows[1] = 1; sp.weights[1] = -0.4f;
        char label[96];
        std::snprintf(label, sizeof(label), "small bits2=%d scalar", bits2);
        run_parity_case(label, experts, {sp}, 2, H, I, 10.0f, Exl3CpuColdIsa::Scalar, 2);
        if (has_avx2) {
            std::snprintf(label, sizeof(label), "small bits2=%d avx2", bits2);
            run_parity_case(label, experts, {sp}, 2, H, I, 10.0f, Exl3CpuColdIsa::Avx2, 2);
        }
    }

    // Mixed per-projection bitrates.
    std::vector<SynthExpert> mixed;
    mixed.push_back(make_synth_expert(H, I, 4, 5, 6, 0.25f, 0.55f, rng));
    mixed.push_back(make_synth_expert(H, I, 8, 7, 10, 0.25f, 0.55f, rng));
    TaskSpec sp0, sp1;
    sp0.expert_idx = 0; sp0.n_rows = 1; sp0.rows[0] = 0; sp0.weights[0] = 0.8f;
    sp1.expert_idx = 1; sp1.n_rows = 2; sp1.rows[0] = 0; sp1.weights[0] = -0.6f;
    sp1.rows[1] = 1; sp1.weights[1] = 0.3f;
    run_parity_case("small mixed bits (4/5/6 + 8/7/10) avx2", mixed, {sp0, sp1}, 2, H, I,
                    10.0f, Exl3CpuColdIsa::Auto, 2);
}

static void test_clamp_and_weights() {
    std::printf("[test] clamped SwiGLU (swiglu_limit) and routing-weight accumulation\n");
    const int H = 256, I = 128;
    std::mt19937 rng(777u);
    std::vector<SynthExpert> experts;
    experts.push_back(make_synth_expert(H, I, 5, 5, 5, 0.8f, 1.2f, rng, 0.02f, 0.04f));
    TaskSpec sp;
    sp.expert_idx = 0; sp.n_rows = 1; sp.rows[0] = 0; sp.weights[0] = 1.0f;

    std::vector<uint16_t> x = make_x_bf16(1, H, rng);
    std::vector<float> ref_lim = compute_reference(experts, {sp}, x, 1, H, I, 10.0f);
    std::vector<float> ref_nolim = compute_reference(experts, {sp}, x, 1, H, I, 0.0f);
    const float clamp_delta = max_abs_diff(ref_lim, ref_nolim);
    CHECK(clamp_delta > 1e-2f, "clamp test did not engage limit (delta=%g)", clamp_delta);
    run_parity_case("clamped SwiGLU limit=10.0", experts, {sp}, 1, H, I, 10.0f, Exl3CpuColdIsa::Auto, 2);
    run_parity_case("unclamped SwiGLU limit=0.0", experts, {sp}, 1, H, I, 0.0f, Exl3CpuColdIsa::Auto, 2);

    // Negative routing weights and shared expert across two token rows.
    TaskSpec sp2;
    sp2.expert_idx = 0; sp2.n_rows = 2;
    sp2.rows[0] = 0; sp2.weights[0] = -0.75f;
    sp2.rows[1] = 1; sp2.weights[1] = 0.35f;
    std::vector<SynthExpert> e2;
    e2.push_back(make_synth_expert(H, I, 5, 5, 5, 0.25f, 0.55f, rng));
    run_parity_case("negative + positive routing weights", e2, {sp2}, 2, H, I, 10.0f,
                    Exl3CpuColdIsa::Auto, 2);
}

static void test_real_shapes() {
    std::printf("[test] production-shape exact parity (DeepSeek H=5120 I=2304, GLM H=4096 I=1536)\n");
    std::mt19937 rng(31337u);
    const int threads = std::max(1, std::min(4, static_cast<int>(std::thread::hardware_concurrency())));
    const float scale_lo = 0.08f, scale_hi = 0.15f;

    // DeepSeek shape: bits2 4/5/6/8, M = 1/4/6, single and multiple experts.
    {
        std::vector<SynthExpert> e;
        e.push_back(make_synth_expert(5120, 2304, 4, 4, 4, scale_lo, scale_hi, rng));
        TaskSpec sp; sp.expert_idx = 0; sp.n_rows = 1; sp.rows[0] = 0; sp.weights[0] = 1.0f;
        run_parity_case("DeepSeek b4 M=1", e, {sp}, 1, 5120, 2304, 10.0f, Exl3CpuColdIsa::Auto, threads);
    }
    {
        std::vector<SynthExpert> e;
        e.push_back(make_synth_expert(5120, 2304, 6, 6, 6, scale_lo, scale_hi, rng));
        TaskSpec sp; sp.expert_idx = 0; sp.n_rows = 4;
        sp.rows[0] = 0; sp.weights[0] = 0.5f;
        sp.rows[1] = 1; sp.weights[1] = -0.5f;
        sp.rows[2] = 2; sp.weights[2] = 0.75f;
        sp.rows[3] = 3; sp.weights[3] = -0.25f;
        run_parity_case("DeepSeek b6 M=4", e, {sp}, 4, 5120, 2304, 10.0f, Exl3CpuColdIsa::Auto, threads);
    }
    {
        std::vector<SynthExpert> e;
        e.push_back(make_synth_expert(5120, 2304, 8, 8, 8, scale_lo, scale_hi, rng));
        TaskSpec sp; sp.expert_idx = 0; sp.n_rows = 1; sp.rows[0] = 0; sp.weights[0] = 1.0f;
        run_parity_case("DeepSeek b8 M=1", e, {sp}, 1, 5120, 2304, 10.0f, Exl3CpuColdIsa::Auto, threads);
    }
    {
        std::vector<SynthExpert> e;
        e.push_back(make_synth_expert(5120, 2304, 5, 5, 5, scale_lo, scale_hi, rng));
        e.push_back(make_synth_expert(5120, 2304, 5, 5, 5, scale_lo, scale_hi, rng));
        TaskSpec a, b;
        a.expert_idx = 0; a.n_rows = 3;
        a.rows[0] = 0; a.weights[0] = 0.6f;
        a.rows[1] = 2; a.weights[1] = -0.3f;
        a.rows[2] = 4; a.weights[2] = 0.4f;
        b.expert_idx = 1; b.n_rows = 4;
        b.rows[0] = 0; b.weights[0] = -0.2f;
        b.rows[1] = 1; b.weights[1] = 0.5f;
        b.rows[2] = 3; b.weights[2] = 0.2f;
        b.rows[3] = 5; b.weights[3] = -0.7f;
        run_parity_case("DeepSeek b5 M=6 2 experts", e, {a, b}, 6, 5120, 2304, 10.0f,
                        Exl3CpuColdIsa::Auto, threads);
    }

    // GLM shape: H=4096, I=1536, swiglu_limit=10.0.
    {
        std::vector<SynthExpert> e;
        e.push_back(make_synth_expert(4096, 1536, 4, 4, 4, scale_lo, scale_hi, rng));
        TaskSpec sp; sp.expert_idx = 0; sp.n_rows = 1; sp.rows[0] = 0; sp.weights[0] = 1.0f;
        run_parity_case("GLM shape b4 M=1", e, {sp}, 1, 4096, 1536, 10.0f, Exl3CpuColdIsa::Auto, threads);
    }
    {
        std::vector<SynthExpert> e;
        e.push_back(make_synth_expert(4096, 1536, 6, 6, 6, scale_lo, scale_hi, rng));
        TaskSpec sp; sp.expert_idx = 0; sp.n_rows = 4;
        sp.rows[0] = 0; sp.weights[0] = 0.4f;
        sp.rows[1] = 1; sp.weights[1] = -0.6f;
        sp.rows[2] = 2; sp.weights[2] = 0.3f;
        sp.rows[3] = 3; sp.weights[3] = 0.8f;
        run_parity_case("GLM shape b6 M=4", e, {sp}, 4, 4096, 1536, 10.0f, Exl3CpuColdIsa::Auto, threads);
    }
    {
        std::vector<SynthExpert> e;
        e.push_back(make_synth_expert(4096, 1536, 8, 8, 8, scale_lo, scale_hi, rng));
        TaskSpec sp; sp.expert_idx = 0; sp.n_rows = 1; sp.rows[0] = 0; sp.weights[0] = 1.0f;
        run_parity_case("GLM shape b8 M=1", e, {sp}, 1, 4096, 1536, 10.0f, Exl3CpuColdIsa::Auto, threads);
    }
    {
        std::vector<SynthExpert> e;
        e.push_back(make_synth_expert(4096, 1536, 5, 5, 5, scale_lo, scale_hi, rng));
        e.push_back(make_synth_expert(4096, 1536, 5, 5, 5, scale_lo, scale_hi, rng));
        TaskSpec a, b;
        a.expert_idx = 0; a.n_rows = 3;
        a.rows[0] = 0; a.weights[0] = 0.7f;
        a.rows[1] = 1; a.weights[1] = -0.4f;
        a.rows[2] = 5; a.weights[2] = 0.25f;
        b.expert_idx = 1; b.n_rows = 4;
        b.rows[0] = 0; b.weights[0] = 0.15f;
        b.rows[1] = 2; b.weights[1] = 0.6f;
        b.rows[2] = 4; b.weights[2] = -0.5f;
        b.rows[3] = 5; b.weights[3] = 0.3f;
        run_parity_case("GLM shape b5 M=6 2 experts", e, {a, b}, 6, 4096, 1536, 10.0f,
                        Exl3CpuColdIsa::Auto, threads);
    }
}

static void test_async_and_validation() {
    std::printf("[test] async submit/wait contract, M=16, and fail-closed validation\n");
    const int H = 256, I = 128;
    std::mt19937 rng(4242u);
    std::vector<SynthExpert> experts;
    experts.push_back(make_synth_expert(H, I, 5, 5, 5, 0.25f, 0.55f, rng));
    TaskSpec sp;
    sp.expert_idx = 0; sp.n_rows = 2; sp.rows[0] = 0; sp.weights[0] = 0.8f;
    sp.rows[1] = 1; sp.weights[1] = -0.3f;
    const int M = 2;
    std::vector<uint16_t> x = make_x_bf16(M, H, rng);
    const std::vector<float> ref = compute_reference(experts, {sp}, x, M, H, I, 10.0f);
    std::vector<Exl3CpuColdTask> tasks = make_tasks(experts, {sp});

    Exl3CpuColdMoePool pool(H, I, 2, 4, 8, Exl3CpuColdIsa::Auto, 50);
    std::vector<float> out(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
    pool.submit_async(x.data(), M, tasks.data(), static_cast<int>(tasks.size()), 10.0f, out.data());
    CHECK(pool.active(), "pool.active() after submit_async");
    expect_throw([&] {
        std::vector<float> out2(out.size(), 0.0f);
        pool.submit_async(x.data(), M, tasks.data(), static_cast<int>(tasks.size()), 10.0f, out2.data());
    }, "submit while active");
    Exl3CpuColdStats stats;
    pool.wait(&stats);
    CHECK(!pool.active(), "pool.active() false after wait");
    CHECK(stats.jobs == 1 && stats.pair_rows == 2 && stats.expert_tasks == 1, "stats after first job");
    CHECK(max_abs_diff(out, ref) < 1e-3f, "async submit output parity");
    pool.wait(&stats);
    CHECK(stats.jobs == 1, "second wait is a no-op");

    // Zero-task submit is a no-op.
    std::vector<float> out_zero = out;
    pool.submit_async(x.data(), M, tasks.data(), 0, 10.0f, out_zero.data());
    CHECK(!pool.active(), "zero-task submit does not activate");
    pool.wait();
    CHECK(out_zero == out, "zero-task submit leaves output untouched");

    // Sequential accumulation into the same accumulator.
    std::vector<float> acc(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
    Exl3CpuColdTask half = tasks[0];
    half.weights[0] = 0.4f; half.weights[1] = -0.15f;
    pool.run_sync(x.data(), M, tasks.data(), 1, 10.0f, acc.data());
    pool.run_sync(x.data(), M, &half, 1, 10.0f, acc.data());
    std::vector<float> ref2 = ref;
    {
        TaskSpec hs = sp;
        hs.weights[0] = 0.4f; hs.weights[1] = -0.15f;
        std::vector<float> r2 = compute_reference(experts, {hs}, x, M, H, I, 10.0f);
        for (size_t i = 0; i < ref2.size(); ++i) ref2[i] += r2[i];
    }
    CHECK(max_abs_diff(acc, ref2) < 1e-3f, "sequential accumulation parity");

    // Full M=16 and 16 rows in one expert task.
    {
        const int M16 = 16;
        std::vector<uint16_t> x16 = make_x_bf16(M16, H, rng);
        TaskSpec s16;
        s16.expert_idx = 0; s16.n_rows = 16;
        for (int r = 0; r < 16; ++r) {
            s16.rows[r] = r;
            s16.weights[r] = 0.1f * static_cast<float>((r % 5) - 2);
        }
        const std::vector<float> ref16 = compute_reference(experts, {s16}, x16, M16, H, I, 10.0f);
        std::vector<Exl3CpuColdTask> t16 = make_tasks(experts, {s16});
        Exl3CpuColdMoePool p16(H, I, 2, kExl3CpuColdMaxTokens, 32, Exl3CpuColdIsa::Auto, 20);
        std::vector<float> o16(static_cast<size_t>(M16) * static_cast<size_t>(H), 0.0f);
        p16.run_sync(x16.data(), M16, t16.data(), 1, 10.0f, o16.data());
        CHECK(max_abs_diff(o16, ref16) < 1e-3f, "M=16 / 16 rows parity");
    }

    // Fail-closed constructor and submit validation.
    expect_throw([&] { Exl3CpuColdMoePool p(100, 128, 1); (void)p; }, "H not multiple of 128");
    expect_throw([&] { Exl3CpuColdMoePool p(128, 100, 1); (void)p; }, "I not multiple of 128");
    expect_throw([&] { Exl3CpuColdMoePool p(128, 128, 1, 0, 8); (void)p; }, "max_tokens=0");
    expect_throw([&] { Exl3CpuColdMoePool p(128, 128, 1, 17, 8); (void)p; }, "max_tokens=17");
    expect_throw([&] { Exl3CpuColdMoePool p(128, 128, 1, 4, 0); (void)p; }, "max_pairs=0");

    Exl3CpuColdMoePool pv(H, I, 1, 4, 8, Exl3CpuColdIsa::Auto, 0);
    std::vector<float> vo(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
    const int one = 1;
    expect_throw([&] { pv.submit_async(x.data(), M, tasks.data(), -1, 10.0f, vo.data()); }, "negative n_tasks");
    expect_throw([&] { pv.submit_async(x.data(), 0, tasks.data(), one, 10.0f, vo.data()); }, "M=0");
    expect_throw([&] { pv.submit_async(x.data(), 5, tasks.data(), one, 10.0f, vo.data()); }, "M>max_tokens");
    expect_throw([&] { pv.submit_async(x.data(), M, nullptr, one, 10.0f, vo.data()); }, "null tasks");
    expect_throw([&] { pv.submit_async(nullptr, M, tasks.data(), one, 10.0f, vo.data()); }, "null x");
    expect_throw([&] { pv.submit_async(x.data(), M, tasks.data(), one, 10.0f, nullptr); }, "null out");
    expect_throw([&] { pv.submit_async(x.data(), M, tasks.data(), one, std::numeric_limits<float>::quiet_NaN(), vo.data()); }, "NaN limit");
    expect_throw([&] { pv.submit_async(x.data(), M, tasks.data(), one, std::numeric_limits<float>::infinity(), vo.data()); }, "Inf limit");

    Exl3CpuColdTask bad = tasks[0];
    bad.slot = nullptr;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "null slot");
    bad = tasks[0]; bad.slot += 1;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "misaligned slot");
    bad = tasks[0]; bad.off[0] += 1;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "misaligned trellis offset");
    bad = tasks[0]; bad.off[1] += 1;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "misaligned suh offset");
    bad = tasks[0]; bad.bits2[0] = 1;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "unsupported bits2=1");
    bad = tasks[0]; bad.bits2[1] = 9;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "unsupported bits2=9");
    bad = tasks[0]; bad.bits2[2] = 16;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "unsupported bits2=16");
    bad = tasks[0]; bad.n_rows = 0;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "n_rows=0");
    bad = tasks[0]; bad.n_rows = 17;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "n_rows=17");
    bad = tasks[0]; bad.rows[0] = -1;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "negative row");
    bad = tasks[0]; bad.rows[0] = M;
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "row >= M");
    bad = tasks[0]; bad.weights[0] = std::numeric_limits<float>::quiet_NaN();
    expect_throw([&] { pv.submit_async(x.data(), M, &bad, one, 10.0f, vo.data()); }, "NaN weight");

    std::vector<Exl3CpuColdTask> too_many(9, tasks[0]);
    for (auto& t : too_many) t.n_rows = 1;
    expect_throw([&] { pv.submit_async(x.data(), M, too_many.data(), 9, 10.0f, vo.data()); }, "n_tasks > max_pairs");
    std::vector<Exl3CpuColdTask> too_many_pairs(8, tasks[0]);
    expect_throw([&] { pv.submit_async(x.data(), M, too_many_pairs.data(), 8, 10.0f, vo.data()); }, "total pairs > max_pairs");
    CHECK(!pv.active(), "failed submit leaves pool inactive");
    // Fail-closed XE_*_CPU_COLD parser and portable CPU/GPU split selector.
    CHECK(exl3_cpu_cold_parse_max("XE_TEST_CPU_COLD", nullptr, 0) == 0, "null env keeps default");
    CHECK(exl3_cpu_cold_parse_max("XE_TEST_CPU_COLD", "", 2) == 2, "empty env keeps default");
    CHECK(exl3_cpu_cold_parse_max("XE_TEST_CPU_COLD", "3", 0) == 3, "valid env parses exact int");
    expect_throw([] { (void)exl3_cpu_cold_parse_max("XE_TEST_CPU_COLD", "-1", 0); }, "negative cpu_cold");
    expect_throw([] { (void)exl3_cpu_cold_parse_max("XE_TEST_CPU_COLD", "9", 0); }, "out-of-range cpu_cold");
    expect_throw([] { (void)exl3_cpu_cold_parse_max("XE_TEST_CPU_COLD", "abc", 0); }, "non-numeric cpu_cold");
    CHECK(exl3_cpu_cold_pick_count(0, 4, 2.0, 0.6) == 0, "zero RAM experts picks 0");
    CHECK(exl3_cpu_cold_pick_count(8, 0, 2.0, 0.6) == 0, "max_cpu=0 picks 0");
    CHECK(exl3_cpu_cold_pick_count(2, 4, 2.2, 0.6) == 0, "slow CPU skips small RAM batch");
    CHECK(exl3_cpu_cold_pick_count(8, 4, 2.1, 0.6) == 2, "8 RAM experts at 2.1ms CPU / 0.6ms BCS picks 2");
    CHECK(exl3_cpu_cold_pick_count(8, 4, 8.0, 0.6) == 0, "very slow CPU auto-backs off to 0");
    CHECK(exl3_cpu_cold_pick_count(8, 4, 0.6, 0.6) == 4, "fast CPU scales up to max_cpu=4");
}


int main() {
    std::printf("exl3_cpu_cold_moe_cpu: detected ISA=%s, default threads=%d\n",
                exl3_cpu_cold_isa_name(exl3_cpu_cold_detect_isa()), exl3_cpu_cold_default_threads());
    test_small_all_bitrates();
    test_clamp_and_weights();
    test_real_shapes();
    test_async_and_validation();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: exl3_cpu_cold_moe_cpu\n");
    return 0;
}
