// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit test for Breakthrough L1: Opt-in CPU+GPU Hybrid Cold-Expert MoE
// (src/qwen4_moe_cpu_cold.hpp, MoeResidency::route_decode_partial, MoeHostTier holds).

#include "qwen4_moe_cpu_cold.hpp"
#include "qwen4_moe_residency.hpp"
#include "qwen4_moe_tiers.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    } catch (const std::runtime_error&) {
        threw = true;
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "%s: expected std::runtime_error", label);
}

// Exact scalar GPU XeBit4 GEMV reference matching kernels/qwen4_moe_kernels.cl.
static void ref_xebit4_gemv(const float* x_rot, const uint32_t* W, const uint16_t* U,
                            const float* D, const float* Bias, float* out, int K, int N) {
    const int n_blk = K >> 7;
    for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int blk = 0; blk < n_blk; ++blk) {
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int kb = blk * 2 + half_i;
                const uint32_t u_word = U[kb * N + n];
                for (int g = 0; g < 4; ++g) {
                    const int gid = kb * 4 + g;
                    const uint32_t wa = W[(kb * 8 + 2 * g) * N + n];
                    const uint32_t wb = W[(kb * 8 + 2 * g + 1) * N + n];
                    float s = 0.0f;
                    for (int l = 0; l < 4; ++l) s += x_rot[gid * 16 + l]      * (float)((int)((wa >> (l * 8)) & 0xFu) - 8);
                    for (int l = 0; l < 4; ++l) s += x_rot[gid * 16 + 4 + l]  * (float)((int)((wa >> (l * 8 + 4)) & 0xFu) - 8);
                    for (int l = 0; l < 4; ++l) s += x_rot[gid * 16 + 8 + l]  * (float)((int)((wb >> (l * 8)) & 0xFu) - 8);
                    for (int l = 0; l < 4; ++l) s += x_rot[gid * 16 + 12 + l] * (float)((int)((wb >> (l * 8 + 4)) & 0xFu) - 8);
                    const float sc = (float)(((u_word >> (4 * g)) & 0xFu) + 1u);
                    acc = std::fma(sc, s, acc);
                }
            }
        }
        const float b = Bias ? Bias[n] : 0.0f;
        out[n] = std::fma(acc, D[n], b);
    }
}

// Exact scalar GPU XeBit3 GEMV reference matching qwen4_moe_x3_gu_silu_prerot[_fast]
// and qwen4_moe_x3_down_red_prerot[_fast] in kernels/qwen4_moe_kernels.cl bit-for-bit.
static void ref_xebit3_gemv(const float* x_rot, const uint32_t* W, const uint16_t* U,
                            const float* D, const float* Bias, float* out, int K, int N) {
    const int n_blk = K >> 7;
    for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int blk = 0; blk < n_blk; ++blk) {
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int kb = blk * 2 + half_i;
                const uint32_t u_word = U[kb * N + n];
                for (int pair = 0; pair < 2; ++pair) {
                    const uint32_t lo0 = W[(kb * 6 + pair * 3 + 0) * N + n];
                    const uint32_t lo1 = W[(kb * 6 + pair * 3 + 1) * N + n];
                    const uint32_t hi  = W[(kb * 6 + pair * 3 + 2) * N + n];
                    const uint32_t hi0 = hi & 0xFFFFu;
                    const uint32_t hi1 = hi >> 16;
                    const int g0 = pair * 2;
                    const int g1 = g0 + 1;
                    const int gid0 = kb * 4 + g0;
                    const int gid1 = kb * 4 + g1;
                    float s0 = 0.0f, s1 = 0.0f;
                    for (int r = 0; r < 16; ++r) {
                        const uint32_t q0 = ((lo0 >> (2 * r)) & 3u) | (((hi0 >> r) & 1u) << 2);
                        const uint32_t q1 = ((lo1 >> (2 * r)) & 3u) | (((hi1 >> r) & 1u) << 2);
                        s0 += x_rot[gid0 * 16 + r] * (float)((int)q0 - 4);
                        s1 += x_rot[gid1 * 16 + r] * (float)((int)q1 - 4);
                    }
                    const float sc0 = (float)(((u_word >> (4 * g0)) & 0xFu) + 1u);
                    const float sc1 = (float)(((u_word >> (4 * g1)) & 0xFu) + 1u);
                    acc = std::fma(sc0, s0, acc);
                    acc = std::fma(sc1, s1, acc);
                }
            }
        }
        const float b = Bias ? Bias[n] : 0.0f;
        out[n] = std::fma(acc, D[n], b);
    }
}

static void ref_xebit_gemv(int bits, const float* x_rot, const uint32_t* W, const uint16_t* U,
                           const float* D, const float* Bias, float* out, int K, int N) {
    if (bits == 3) ref_xebit3_gemv(x_rot, W, U, D, Bias, out, K, N);
    else           ref_xebit4_gemv(x_rot, W, U, D, Bias, out, K, N);
}

// Mirror of q4m_unpack_x3_p8_bsel_lo / q4m_unpack_x3_p8_bsel_hi in kernels/qwen4_moe_kernels.cl
// to prove our XeBit3 reference oracle matches the GPU fast BF16 bitselect unpack bit-for-bit.
static void verify_xebit3_bsel_unpack_identity(std::mt19937& rng) {
    auto bsel = [](uint32_t a, uint32_t b, uint32_t mask) -> uint32_t {
        return (a & ~mask) | (b & mask);
    };
    auto check_half = [&](uint32_t lo, uint32_t hi_both, bool is_hi_half) {
        const uint32_t c  = 0x41004100u;
        const uint32_t ml = 0x00300030u;
        const uint32_t mh = 0x00400040u;
        const uint32_t l02 = ((lo & 0x00000333u) <<  4) | ((lo & 0x00000CCCu) << 18);
        const uint32_t l35 = ((lo & 0x00333000u) >>  8) | ((lo & 0x00CCC000u) <<  6);
        const uint32_t l67 = ((lo & 0x33000000u) >> 20) | ((lo & 0xCC000000u) >>  6);
        const uint32_t h03 = is_hi_half
            ? (((hi_both & 0x00550000u) >> 10) | ((hi_both & 0x00AA0000u) <<  5))
            : (((hi_both & 0x00000055u) <<  6) | ((hi_both & 0x000000AAu) << 21));
        const uint32_t h47 = is_hi_half
            ? (((hi_both & 0x55000000u) >> 18) | ((hi_both & 0xAA000000u) >>  3))
            : (((hi_both & 0x00005500u) >>  2) | ((hi_both & 0x0000AA00u) << 13));
        const uint32_t packed[8] = {
            bsel(bsel(c, l02,       ml), h03,      mh),
            bsel(bsel(c, l02 >>  4, ml), h03 >> 2, mh),
            bsel(bsel(c, l02 >>  8, ml), h03 >> 4, mh),
            bsel(bsel(c, l35,       ml), h03 >> 6, mh),
            bsel(bsel(c, l35 >>  4, ml), h47,      mh),
            bsel(bsel(c, l35 >>  8, ml), h47 >> 2, mh),
            bsel(bsel(c, l67,       ml), h47 >> 4, mh),
            bsel(bsel(c, l67 >>  4, ml), h47 >> 6, mh),
        };
        const uint32_t hi16 = is_hi_half ? (hi_both >> 16) : (hi_both & 0xFFFFu);
        for (int r = 0; r < 16; ++r) {
            const uint16_t bf16 = static_cast<uint16_t>((packed[r >> 1] >> ((r & 1) * 16)) & 0xFFFFu);
            const float gpu_w = cpu_cold_bf16_to_f32(bf16) - 12.0f;
            const uint32_t q = ((lo >> (2 * r)) & 3u) | (((hi16 >> r) & 1u) << 2);
            const float ref_w = static_cast<float>(static_cast<int>(q) - 4);
            CHECK(gpu_w == ref_w, "XeBit3 bsel mismatch at r=%d is_hi=%d: gpu=%.1f ref=%.1f",
                  r, (int)is_hi_half, gpu_w, ref_w);
        }
    };
    for (int trial = 0; trial < 256; ++trial) {
        const uint32_t lo0 = rng(), lo1 = rng(), hi = rng();
        check_half(lo0, hi, false);
        check_half(lo1, hi, true);
    }
}

struct SynthExpert {
    int gu_bits = 4;
    int dn_bits = 4;
    std::vector<uint32_t> W_gu, W_dn;
    std::vector<uint16_t> U_gu, U_dn;
    std::vector<float> D_gu, D_dn, B_gu, B_dn;
};

static SynthExpert make_synth_expert(std::mt19937& rng, int H, int I, bool with_bias,
                                     int gu_bits = 4, int dn_bits = 4) {
    SynthExpert e;
    e.gu_bits = gu_bits;
    e.dn_bits = dn_bits;
    const int n2 = 2 * I;
    const size_t gu_w_rows = (gu_bits == 3) ? static_cast<size_t>((H / 32) * 3) : static_cast<size_t>(H / 8);
    const size_t dn_w_rows = (dn_bits == 3) ? static_cast<size_t>((I / 32) * 3) : static_cast<size_t>(I / 8);
    e.W_gu.resize(gu_w_rows * n2);
    e.U_gu.resize(static_cast<size_t>(H / 64) * n2);
    e.D_gu.resize(static_cast<size_t>(n2));
    e.W_dn.resize(dn_w_rows * H);
    e.U_dn.resize(static_cast<size_t>(I / 64) * H);
    e.D_dn.resize(static_cast<size_t>(H));
    for (auto& v : e.W_gu) v = rng();
    for (auto& v : e.U_gu) v = static_cast<uint16_t>(rng());
    for (auto& v : e.D_gu) v = 0.002f * static_cast<float>(static_cast<int>(rng() % 200) - 100);
    for (auto& v : e.W_dn) v = rng();
    for (auto& v : e.U_dn) v = static_cast<uint16_t>(rng());
    for (auto& v : e.D_dn) v = 0.002f * static_cast<float>(static_cast<int>(rng() % 200) - 100);
    if (with_bias) {
        e.B_gu.resize(static_cast<size_t>(n2));
        e.B_dn.resize(static_cast<size_t>(H));
        std::normal_distribution<float> bdist(0.0f, 0.05f);
        for (auto& v : e.B_gu) v = bdist(rng);
        for (auto& v : e.B_dn) v = bdist(rng);
    }
    return e;
}

static CpuColdExpertTask make_task(const SynthExpert& e, int row, float w, bool with_bias) {
    CpuColdExpertTask tk;
    tk.row = row;
    tk.topk_w = w;
    tk.gu_bits = e.gu_bits;
    tk.dn_bits = e.dn_bits;
    tk.W_gu = e.W_gu.data();
    tk.U_gu = e.U_gu.data();
    tk.D_gu = e.D_gu.data();
    tk.Bias_gu = with_bias ? e.B_gu.data() : nullptr;
    tk.W_dn = e.W_dn.data();
    tk.U_dn = e.U_dn.data();
    tk.D_dn = e.D_dn.data();
    tk.Bias_dn = with_bias ? e.B_dn.data() : nullptr;
    return tk;
}

static void ref_eval_tasks(const std::vector<uint16_t>& x_rot_bf16,
                           const std::vector<CpuColdExpertTask>& tasks,
                           const std::vector<int8_t>& ed_signs,
                           int M, int I, int H,
                           std::vector<float>& out_f32) {
    out_f32.assign(static_cast<size_t>(M) * static_cast<size_t>(H), 0.0f);
    std::vector<float> x_f32(static_cast<size_t>(H));
    std::vector<float> gu(static_cast<size_t>(2 * I));
    std::vector<uint16_t> act_bf16(static_cast<size_t>(I));
    std::vector<float> act_rot(static_cast<size_t>(I));
    std::vector<float> dn(static_cast<size_t>(H));

    for (const auto& tk : tasks) {
        const uint16_t* xr = x_rot_bf16.data() + static_cast<size_t>(tk.row) * static_cast<size_t>(H);
        for (int c = 0; c < H; ++c) x_f32[c] = cpu_cold_bf16_to_f32(xr[c]);
        ref_xebit_gemv(tk.gu_bits, x_f32.data(), tk.W_gu, tk.U_gu, tk.D_gu, tk.Bias_gu, gu.data(), H, 2 * I);
        for (int i = 0; i < I; ++i) {
            const float g = gu[i];
            const float u = gu[I + i];
            const float act = (g / (1.0f + std::exp(-g))) * u;
            act_bf16[i] = cpu_cold_f32_to_bf16_rtne(act);
        }
        cpu_cold_fwht128_signed_bf16_to_f32(act_bf16.data(), ed_signs.data(), act_rot.data(), I);
        ref_xebit_gemv(tk.dn_bits, act_rot.data(), tk.W_dn, tk.U_dn, tk.D_dn, tk.Bias_dn, dn.data(), I, H);
        float* dst = out_f32.data() + static_cast<size_t>(tk.row) * static_cast<size_t>(H);
        for (int c = 0; c < H; ++c) {
            const float out_e = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(dn[c]));
            dst[c] += out_e * tk.topk_w;
        }
    }
}

static double compute_rel_l2_bf16(const std::vector<uint16_t>& got_bf16, const std::vector<float>& ref_f32) {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < got_bf16.size(); ++i) {
        const double g = static_cast<double>(cpu_cold_bf16_to_f32(got_bf16[i]));
        const double r = static_cast<double>(cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(ref_f32[i])));
        const double d = g - r;
        err2 += d * d;
        ref2 += r * r;
    }
    return std::sqrt(err2 / (ref2 + 1e-30));
}

static void test_env_parsers() {
    // XE_MOE_CPU_COLD
    CHECK(parse_cpu_cold_moe_mode(nullptr) == CpuColdMoeMode::Off, "null mode");
    CHECK(parse_cpu_cold_moe_mode("") == CpuColdMoeMode::Off, "empty mode");
    CHECK(parse_cpu_cold_moe_mode("0") == CpuColdMoeMode::Off, "0 mode");
    CHECK(parse_cpu_cold_moe_mode("1") == CpuColdMoeMode::ExactW4A15, "1 mode");
    CHECK(parse_cpu_cold_moe_mode("fast") == CpuColdMoeMode::FastW4A8, "fast mode");
    for (const char* bad : {"2", "true", "on", "yes", "FAST", "exact", " 1", "1 ", "-1", "00"}) {
        expect_throw([&] { (void)parse_cpu_cold_moe_mode(bad); }, bad);
    }

    // XE_MOE_CPU_COLD_PROMOTE
    CHECK(parse_cpu_cold_moe_promote(nullptr) == 2, "null promote");
    CHECK(parse_cpu_cold_moe_promote("") == 2, "empty promote");
    CHECK(parse_cpu_cold_moe_promote("0") == 0, "0 promote");
    CHECK(parse_cpu_cold_moe_promote("1") == 1, "1 promote");
    CHECK(parse_cpu_cold_moe_promote("2") == 2, "2 promote");
    CHECK(parse_cpu_cold_moe_promote("1000000") == 1000000, "max promote");
    for (const char* bad : {"-1", "1000001", "999999999", "abc", "+2", " 2", "2 ", "2.5"}) {
        expect_throw([&] { (void)parse_cpu_cold_moe_promote(bad); }, bad);
    }

    // XE_MOE_CPU_COLD_THREADS
    CHECK(parse_cpu_cold_moe_threads(nullptr, 0u) == 1, "auto threads hw=0");
    CHECK(parse_cpu_cold_moe_threads("", 2u) == 1, "auto threads hw=2");
    CHECK(parse_cpu_cold_moe_threads("0", 8u) == 4, "auto threads hw=8");
    CHECK(parse_cpu_cold_moe_threads("0", 16u) == 8, "auto threads hw=16");
    CHECK(parse_cpu_cold_moe_threads("0", 64u) == 8, "auto threads hw=64 capped at 8");
    CHECK(parse_cpu_cold_moe_threads("1", 16u) == 1, "threads=1");
    CHECK(parse_cpu_cold_moe_threads("8", 16u) == 8, "threads=8");
    CHECK(parse_cpu_cold_moe_threads("16", 16u) == 16, "threads=16");
    for (const char* bad : {"17", "-1", "auto", "4x", " 4", "4 ", "+4"}) {
        expect_throw([&] { (void)parse_cpu_cold_moe_threads(bad, 16u); }, bad);
    }

    // Combined config parser
    const auto cfg = parse_cpu_cold_moe_config("fast", "0", "4", 16u);
    CHECK(cfg.mode == CpuColdMoeMode::FastW4A8 && cfg.promote_thresh == 0 && cfg.threads == 4, "combined cfg");
    expect_throw([] { (void)parse_cpu_cold_moe_config("0", "bogus", "0", 16u); }, "invalid promote even when mode=0");
    std::printf("[PASS] strict fail-closed env parsers\n");
}

static void test_accuracy_and_pool() {
    constexpr int H = 512;
    constexpr int I = 256;
    std::mt19937 rng(20260410u);
    std::normal_distribution<float> xdist(0.0f, 0.45f);

    std::vector<int8_t> ed_signs(I);
    for (int i = 0; i < I; ++i) ed_signs[i] = static_cast<int8_t>((rng() & 1u) * 2 - 1);

    const std::vector<CpuColdIsa> isas = {CpuColdIsa::Scalar, CpuColdIsa::Avx2, CpuColdIsa::Avx512Vnni, CpuColdIsa::Auto};

    // Part A0: Prove our XeBit3 scalar reference matches GPU q4m_unpack_x3_p8_bsel_lo/hi bit-for-bit.
    verify_xebit3_bsel_unpack_identity(rng);

    // Part A: Direct XeBit4 & XeBit3 GEMV FP32 precision oracle (ExactW4A15 rel_L2 < 5e-4, FastW4A8 < 1.5e-2)
    // and cross-ISA agreement across Scalar / AVX2 / AVX-512 VNNI (including non-multiple-of-16 N tail!).
    double max_gemv_exact[2] = {0.0, 0.0}; // [0]=x4, [1]=x3
    double max_gemv_fast[2]  = {0.0, 0.0};
    for (int bits : {4, 3}) {
        const int bidx = (bits == 3) ? 1 : 0;
        for (int N_test : {2 * I, 2 * I + 7}) {
            const size_t w_rows = (bits == 3) ? static_cast<size_t>((H / 32) * 3) : static_cast<size_t>(H / 8);
            std::vector<uint32_t> W(w_rows * static_cast<size_t>(N_test));
            std::vector<uint16_t> U(static_cast<size_t>(H / 64) * static_cast<size_t>(N_test));
            std::vector<float> D(static_cast<size_t>(N_test));
            std::vector<float> B(static_cast<size_t>(N_test));
            for (auto& v : W) v = rng();
            for (auto& v : U) v = static_cast<uint16_t>(rng());
            for (auto& v : D) v = 0.002f * static_cast<float>(static_cast<int>(rng() % 200) - 100);
            std::normal_distribution<float> bdist(0.0f, 0.05f);
            for (auto& v : B) v = bdist(rng);

            std::vector<uint16_t> x_bf16(H);
            std::vector<float> x_f32(H);
            for (int c = 0; c < H; ++c) {
                x_bf16[c] = cpu_cold_f32_to_bf16_rtne(xdist(rng));
                x_f32[c] = cpu_cold_bf16_to_f32(x_bf16[c]);
            }
            std::vector<float> ref_gu(static_cast<size_t>(N_test));
            ref_xebit_gemv(bits, x_f32.data(), W.data(), U.data(), D.data(), B.data(),
                           ref_gu.data(), H, N_test);
            std::vector<CpuColdQuantXGroup> qh(static_cast<size_t>(H / 16));
            cpu_cold_quantize_x_groups_bf16(x_bf16.data(), qh.data(), H);

            std::vector<float> scalar_exact(static_cast<size_t>(N_test));
            std::vector<float> scalar_fast(static_cast<size_t>(N_test));
            for (CpuColdIsa isa : isas) {
                const CpuColdIsa eff = resolve_cpu_cold_isa(isa);
                std::vector<float> raw(static_cast<size_t>(N_test));
                cpu_cold_xebit_gemv_kslice<true>(bits, eff, qh.data(), W.data(), U.data(), raw.data(), N_test, 0, H >> 6);
                double e2 = 0.0, r2 = 0.0;
                for (int n = 0; n < N_test; ++n) {
                    const float v = std::fma(raw[n], D[n], B[n]);
                    if (isa == CpuColdIsa::Scalar) scalar_exact[n] = v;
                    else CHECK(std::fabs(v - scalar_exact[n]) < 1e-5f,
                               "XeBit%d Exact ISA %s diverged from scalar at n=%d (N=%d)",
                               bits, cpu_cold_isa_name(eff), n, N_test);
                    const double d = static_cast<double>(v) - static_cast<double>(ref_gu[n]);
                    e2 += d * d;
                    r2 += static_cast<double>(ref_gu[n]) * static_cast<double>(ref_gu[n]);
                }
                const double rel_exact = std::sqrt(e2 / (r2 + 1e-30));
                if (rel_exact > max_gemv_exact[bidx]) max_gemv_exact[bidx] = rel_exact;
                CHECK(rel_exact < 5e-4, "XeBit%d GEMV ExactW4A15 isa=%s N=%d rel_L2=%.3e >= 5e-4",
                      bits, cpu_cold_isa_name(eff), N_test, rel_exact);

                cpu_cold_xebit_gemv_kslice<false>(bits, eff, qh.data(), W.data(), U.data(), raw.data(), N_test, 0, H >> 6);
                e2 = 0.0;
                for (int n = 0; n < N_test; ++n) {
                    const float v = std::fma(raw[n], D[n], B[n]);
                    if (isa == CpuColdIsa::Scalar) scalar_fast[n] = v;
                    else CHECK(std::fabs(v - scalar_fast[n]) < 1e-5f,
                               "XeBit%d Fast ISA %s diverged from scalar at n=%d (N=%d)",
                               bits, cpu_cold_isa_name(eff), n, N_test);
                    const double d = static_cast<double>(v) - static_cast<double>(ref_gu[n]);
                    e2 += d * d;
                }
                const double rel_fast = std::sqrt(e2 / (r2 + 1e-30));
                if (rel_fast > max_gemv_fast[bidx]) max_gemv_fast[bidx] = rel_fast;
                CHECK(rel_fast < 1.5e-2, "XeBit%d GEMV FastW4A8 isa=%s N=%d rel_L2=%.3e >= 1.5e-2",
                      bits, cpu_cold_isa_name(eff), N_test, rel_fast);
            }
        }
    }

    // Part B: Full expert forward (gate_up -> SiLU -> BF16 -> ed_signs*FWHT128 -> BF16 -> down -> BF16 -> weighted sum)
    // across XeBit4.9 (4b/4b), XeBit4.3 (3b/4b), and XeBit3 (3b/3b), bias/nobias, M=1/4, k_cold=1..4
    // (both K-split and pair-parallel), nt=1/4/8, and all ISAs.
    // Note: 3 sequential BF16 roundings (1 ULP = 7.8125e-3) flip ~1-2% of boundary entries by 1 BF16 ULP,
    // so ExactW4A15 end-to-end rel_L2 is ~1.5-4.2e-3 (< 0.65 BF16 ULP, under 5e-3), while FastW4A8 is < 1.5e-2.
    struct BitPair { int gu; int dn; const char* tag; };
    const BitPair bit_pairs[] = {
        {4, 4, "4b/4b"},
        {3, 4, "3b/4b"},
        {3, 3, "3b/3b"},
    };
    double max_e2e_exact[3] = {0.0, 0.0, 0.0};
    double max_e2e_fast[3]  = {0.0, 0.0, 0.0};
    for (int bp_idx = 0; bp_idx < 3; ++bp_idx) {
        const auto& bp = bit_pairs[bp_idx];
        for (bool with_bias : {false, true}) {
            std::vector<SynthExpert> exps;
            for (int e = 0; e < 6; ++e) exps.push_back(make_synth_expert(rng, H, I, with_bias, bp.gu, bp.dn));

            for (int M : {1, 4}) {
                std::vector<uint16_t> x_rot_bf16(static_cast<size_t>(M) * H);
                for (auto& v : x_rot_bf16) v = cpu_cold_f32_to_bf16_rtne(xdist(rng));

                for (int k_cold : {1, 2, 3, 4}) {
                    std::vector<CpuColdExpertTask> tasks;
                    for (int k = 0; k < k_cold; ++k) {
                        // For M=4, leave row 1 with 0 cold experts to verify zero-fill!
                        const int row = (M == 1) ? 0 : ((k == 0) ? 0 : ((k == 1) ? 2 : ((k == 2) ? 0 : 3)));
                        const float wt = 0.12f + 0.07f * static_cast<float>(k);
                        tasks.push_back(make_task(exps[static_cast<size_t>(k)], row, wt, with_bias));
                    }

                    std::vector<float> ref_f32;
                    ref_eval_tasks(x_rot_bf16, tasks, ed_signs, M, I, H, ref_f32);

                    for (CpuColdMoeMode mode : {CpuColdMoeMode::ExactW4A15, CpuColdMoeMode::FastW4A8}) {
                        const double tol = (mode == CpuColdMoeMode::ExactW4A15) ? 5e-3 : 1.5e-2;
                        for (CpuColdIsa isa : isas) {
                            for (int nt : {1, 4, 8}) {
                                CpuColdMoePool pool(nt, H, I, mode, isa, /*spin_us=*/50);
                                std::vector<uint16_t> out_bf16(static_cast<size_t>(M) * H, 0xFFFFu);
                                CpuColdStats st;
                                pool.submit_async(x_rot_bf16.data(), tasks.data(), k_cold, ed_signs.data(), M, I, H, out_bf16.data());
                                pool.wait(&st);
                                CHECK(st.wait_calls == 1, "wait_calls");

                                const double rel = compute_rel_l2_bf16(out_bf16, ref_f32);
                                if (mode == CpuColdMoeMode::ExactW4A15) {
                                    if (rel > max_e2e_exact[bp_idx]) max_e2e_exact[bp_idx] = rel;
                                } else {
                                    if (rel > max_e2e_fast[bp_idx]) max_e2e_fast[bp_idx] = rel;
                                }
                                CHECK(rel < tol, "tier=%s mode=%s isa=%s bias=%d M=%d k_cold=%d nt=%d rel_L2=%.3e >= %.3e",
                                      bp.tag, cpu_cold_moe_mode_name(mode), cpu_cold_isa_name(pool.isa()),
                                      (int)with_bias, M, k_cold, nt, rel, tol);

                                // Rows with 0 cold tasks must be exact +0.0 BF16 (0x0000).
                                if (M == 4) {
                                    for (int c = 0; c < H; ++c) {
                                        CHECK(out_bf16[static_cast<size_t>(1) * H + c] == 0u,
                                              "tier=%s untouched row 1 not zero at col %d", bp.tag, c);
                                    }
                                }

                                // Verify bit-exact determinism across repeated runs + sleep-wakeup transition.
                                if (nt == 4 && isa == CpuColdIsa::Auto && mode == CpuColdMoeMode::ExactW4A15 && k_cold == 3) {
                                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                                    std::vector<uint16_t> out2(static_cast<size_t>(M) * H, 0u);
                                    pool.submit_async(x_rot_bf16.data(), tasks.data(), k_cold, ed_signs.data(), M, I, H, out2.data());
                                    pool.wait(&st);
                                    CHECK(out2 == out_bf16, "tier=%s non-deterministic output after sleep-wakeup", bp.tag);
                                }
                            }
                        }
                    }

                    // Also verify cpu_cold_eval_expert_sync matches reference for single-row tasks.
                    if (M == 1 && k_cold == 1) {
                        std::vector<float> sync_acc(static_cast<size_t>(H), 0.0f);
                        cpu_cold_eval_expert_sync(CpuColdMoeMode::ExactW4A15, CpuColdIsa::Auto,
                                                  x_rot_bf16.data(), tasks[0], ed_signs.data(), I, H, sync_acc.data());
                        std::vector<uint16_t> sync_bf16(static_cast<size_t>(H));
                        for (int c = 0; c < H; ++c) sync_bf16[c] = cpu_cold_f32_to_bf16_rtne(sync_acc[c]);
                        const double rel_sync = compute_rel_l2_bf16(sync_bf16, ref_f32);
                        CHECK(rel_sync < 5e-3, "tier=%s eval_expert_sync rel_L2=%.3e >= 5e-3", bp.tag, rel_sync);
                    }
                }
            }
        }
    }

    // Part C: Fail-closed bit-width validation (reject unsupported gu_bits / dn_bits != 3, 4).
    {
        const SynthExpert exp = make_synth_expert(rng, H, I, false, 3, 4);
        std::vector<uint16_t> x_bf16(H, 0u);
        std::vector<uint16_t> out_bf16(H, 0u);
        std::vector<float> out_f32(H, 0.0f);
        CpuColdMoePool pool(2, H, I, CpuColdMoeMode::ExactW4A15, CpuColdIsa::Auto, 10);
        for (int bad : {0, 2, 5, 8}) {
            CpuColdExpertTask bad_gu = make_task(exp, 0, 1.0f, false);
            bad_gu.gu_bits = bad;
            expect_throw([&] {
                pool.submit_async(x_bf16.data(), &bad_gu, 1, ed_signs.data(), 1, I, H, out_bf16.data());
            }, "submit_async bad gu_bits");
            expect_throw([&] {
                cpu_cold_eval_expert_sync(CpuColdMoeMode::ExactW4A15, CpuColdIsa::Auto,
                                          x_bf16.data(), bad_gu, ed_signs.data(), I, H, out_f32.data());
            }, "eval_expert_sync bad gu_bits");

            CpuColdExpertTask bad_dn = make_task(exp, 0, 1.0f, false);
            bad_dn.dn_bits = bad;
            expect_throw([&] {
                pool.submit_async(x_bf16.data(), &bad_dn, 1, ed_signs.data(), 1, I, H, out_bf16.data());
            }, "submit_async bad dn_bits");
            expect_throw([&] {
                cpu_cold_eval_expert_sync(CpuColdMoeMode::ExactW4A15, CpuColdIsa::Auto,
                                          x_bf16.data(), bad_dn, ed_signs.data(), I, H, out_f32.data());
            }, "eval_expert_sync bad dn_bits");
        }
    }

    std::printf("[PASS] accuracy oracle (ISA=%s, XeBit3 bsel identity, GEMV exact x4=%.2e x3=%.2e < 5e-4, "
                "fast x4=%.2e x3=%.2e < 1.5e-2; E2E exact 4b/4b=%.2e 3b/4b=%.2e 3b/3b=%.2e < 5e-3, "
                "fast 4b/4b=%.2e 3b/4b=%.2e 3b/3b=%.2e < 1.5e-2)\n",
                cpu_cold_isa_name(detect_cpu_cold_isa()),
                max_gemv_exact[0], max_gemv_exact[1], max_gemv_fast[0], max_gemv_fast[1],
                max_e2e_exact[0], max_e2e_exact[1], max_e2e_exact[2],
                max_e2e_fast[0], max_e2e_fast[1], max_e2e_fast[2]);
}

static void test_promotion_and_zero_eviction() {
    // 4 layers, 32 experts/layer, global pool S=160 (64 pins + 32 float + 64 slack), wave=16.
    const int L = 4, E = 32, S = 160, W = 16, top_k = 8;
    MoeResidency res(L, E, S, W, /*global=*/true, /*float_slots=*/32, /*rrip=*/false);
    uint64_t clk = 0;

    // Warm up VRAM completely: load 160 distinct (layer, expert) pairs across all 4 layers.
    // Specifically fill layer 0 with experts 0..23, layers 1..3 with all 32 experts (24+32*3 = 120),
    // wait: max L*E = 128 < 160! Use L=8, E=32 (256 total keys > S=160) so VRAM is 100% full with cold experts!
    const int L2 = 8;
    MoeResidency full_res(L2, E, S, W, /*global=*/true, /*float_slots=*/32, /*rrip=*/false);
    for (int l = 0; l < L2; ++l) {
        for (int base = 0; base < 24; base += top_k) {
            int32_t ids[8];
            for (int k = 0; k < top_k; ++k) ids[k] = base + k;
            (void)full_res.route_decode(l, ids, top_k, top_k, clk++);
        }
    }
    full_res.check_invariants();
    CHECK(full_res.free_count() == 0, "VRAM pool must be 100%% full before cold test (free=%d)", full_res.free_count());

    // Pick 8 resident experts in layer 7 (the most recently warmed layer) and 2 cold experts (e=28, 29).
    // Verify e=28 and e=29 are NOT in VRAM, while e=0..5 ARE in VRAM.
    const int layer = L2 - 1;
    for (int e = 0; e < 6; ++e) CHECK(full_res.resident(layer, e), "expected hot expert %d resident", e);
    CHECK(!full_res.resident(layer, 28) && !full_res.resident(layer, 29), "expected cold experts not resident");

    // Snapshot every slot assignment across all layers before the 1st cold miss.
    std::vector<int> snap_slots(static_cast<size_t>(L2 * E));
    for (int l = 0; l < L2; ++l) {
        for (int e = 0; e < E; ++e) snap_slots[static_cast<size_t>(l * E + e)] = full_res.slot_of(l, e);
    }

    // 1. promote_thresh = 2: 1st miss -> CPU offload, 0 VRAM evictions, 0 BCS loads!
    CpuColdMissTracker tracker(L2, E, /*promote_thresh=*/2);
    int32_t step_ids[8] = {0, 1, 2, 3, 4, 5, 28, 29};
    uint8_t skip[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < 8; ++k) {
        if (!full_res.resident(layer, step_ids[k])) {
            skip[k] = tracker.should_offload_to_cpu(layer, step_ids[k]) ? 1u : 0u;
        }
    }
    CHECK(skip[6] == 1 && skip[7] == 1, "1st miss must offload to CPU");
    const uint64_t misses_before = full_res.stats().dec_misses;
    const auto plan1 = full_res.route_decode_partial(layer, step_ids, skip, 8, top_k, clk++);
    full_res.check_invariants();
    CHECK(plan1.loads.empty(), "1st cold miss must trigger 0 BCS loads (got %zu)", plan1.loads.size());
    CHECK(full_res.stats().dec_misses == misses_before, "1st cold miss must record 0 VRAM misses");
    CHECK(plan1.slot_ids[6] == -1 && plan1.slot_ids[7] == -1, "offloaded pairs must get slot_id == -1");
    for (int k = 0; k < 6; ++k) CHECK(plan1.slot_ids[k] >= 0, "hot pair %d must keep valid slot", k);
    // Zero evictions anywhere across all 8 layers!
    for (int l = 0; l < L2; ++l) {
        for (int e = 0; e < E; ++e) {
            CHECK(full_res.slot_of(l, e) == snap_slots[static_cast<size_t>(l * E + e)],
                  "zero-eviction violated at layer=%d expert=%d", l, e);
        }
    }

    // 2. 2nd miss on e=28 and e=29 -> reaches promote_thresh=2 -> promotes to VRAM via BCS!
    std::memset(skip, 0, sizeof(skip));
    for (int k = 0; k < 8; ++k) {
        if (!full_res.resident(layer, step_ids[k])) {
            skip[k] = tracker.should_offload_to_cpu(layer, step_ids[k]) ? 1u : 0u;
        }
    }
    CHECK(skip[6] == 0 && skip[7] == 0, "2nd miss must promote to VRAM");
    const auto plan2 = full_res.route_decode_partial(layer, step_ids, skip, 8, top_k, clk++);
    full_res.check_invariants();
    CHECK(plan2.loads.size() == 2, "2nd miss must issue exactly 2 BCS loads (got %zu)", plan2.loads.size());
    CHECK(full_res.resident(layer, 28) && full_res.resident(layer, 29), "promoted experts must now be resident");
    for (int k = 0; k < 8; ++k) CHECK(plan2.slot_ids[k] >= 0, "all 8 pairs must have valid VRAM slots");

    // 3. promote_thresh = 0 (never promote): 10 consecutive misses on e=30 -> 0 evictions, 0 BCS loads!
    CpuColdMissTracker never_prom(L2, E, /*promote_thresh=*/0);
    CHECK(!full_res.resident(layer, 30), "e=30 should be cold");
    int32_t ids30[8] = {0, 1, 2, 3, 4, 5, 28, 30};
    for (int rep = 0; rep < 10; ++rep) {
        uint8_t sk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        sk[7] = never_prom.should_offload_to_cpu(layer, 30) ? 1u : 0u;
        CHECK(sk[7] == 1, "promote=0 must always offload");
        const auto p = full_res.route_decode_partial(layer, ids30, sk, 8, top_k, clk++);
        CHECK(p.loads.empty() && p.slot_ids[7] == -1 && !full_res.resident(layer, 30),
              "promote=0 must never promote or evict");
    }
    full_res.check_invariants();

    // 4. All-8-cold step (all pairs offloaded -> 0 GPU routed pairs, still valid plan!).
    uint8_t all_skip[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    const auto pall = full_res.route_decode_partial(layer, ids30, all_skip, 8, top_k, clk++);
    full_res.check_invariants();
    CHECK(pall.n_distinct == 0 && pall.loads.empty(), "all-skipped plan must have 0 distinct and 0 loads");
    for (int k = 0; k < 8; ++k) CHECK(pall.slot_ids[k] == -1, "all-skipped slot_ids must be -1");

    // 5. Inconsistent skip mask for duplicate expert id fails closed.
    int32_t dup_ids[16] = {0, 1, 2, 3, 4, 5, 6, 30, 0, 1, 2, 3, 4, 5, 6, 30};
    uint8_t bad_skip[16] = {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0};
    expect_throw([&] { (void)full_res.route_decode_partial(layer, dup_ids, bad_skip, 16, top_k, clk++); },
                 "inconsistent skip mask");

    // 6. MoeHostTier external hold pinning prevents Tier-2 eviction while CPU workers read a slot.
    MoeHostTier t2(16, 4);
    for (int k = 0; k < 4; ++k) {
        const int s = t2.take_free();
        CHECK(s >= 0, "take_free");
        t2.assign(s, k);
    }
    const int oldest_slot = t2.lookup(0);
    const int second_slot = t2.lookup(1);
    t2.acquire_hold(oldest_slot);
    const int v1 = t2.take_victim(1);
    CHECK(v1 == second_slot, "held oldest slot must not be evicted (got %d, expected %d)", v1, second_slot);
    CHECK(t2.lookup(0) == oldest_slot, "held key 0 must remain mapped");
    t2.assign(v1, 10);
    t2.release_hold(oldest_slot);
    const int v2 = t2.take_victim(2);
    CHECK(v2 == oldest_slot, "released oldest slot should now be evictable (got %d, expected %d)", v2, oldest_slot);
    t2.check_invariants();

    std::printf("[PASS] promotion policy + MoeResidency zero-eviction + MoeHostTier hold pinning\n");
}

int main() {
    test_env_parsers();
    test_accuracy_and_pool();
    test_promotion_and_zero_eviction();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d errors\n", g_failures);
        return 1;
    }
    std::printf("ALL L1 CPU+GPU COLD-EXPERT MOE TESTS PASSED\n");
    return 0;
}
