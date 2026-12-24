// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU test: NemotronH decode kernels of kernels/xe2_ops.cl against the stage-1 CPU reference (src/nemotron_h_ref.hpp)
// at the published geometry (64 heads x 64, 8 groups, state 128, conv 4, gated-norm group 512, 128 experts top-6):
//   nh_mamba_conv_silu_step_bf16, nh_mamba_ssm_step_bf16 (8 consecutive tokens, state carried), nh_gated_rmsnorm_bf16,
//   nh_relu2_bf16, nh_router_sigmoid_topk.
//   attn_gqa_bf16_d128 (+ stage2) at Hq 32 / Hkv 2 / D 128 with 1 and 8 splits.
//   attn_prefill_gqa_xmx_d128 (prompt attention) for M rows from position 0 and from mid-sequence offsets.
//   Prompt-chunk kernels nh_mamba_conv_silu_chunk_bf16, nh_mamba_conv_state_chunk_bf16, nh_mamba_ssm_chunk_bf16:
//   bit-identical to the same tokens through the step kernels (one or two chunks, non-zero start state).
// Every kernel is checked on its own GPU input. A BF16 output must be the rounding of a value within 1e-5 of the
// reference's absolute-term sum (FP32 accumulation and GPU exp/log ulps; 1e-4 for attention, whose kernel uses
// native_exp2); router ids must match exactly.
//
//   cmake --build build --target test_nemotron_h_ops_gpu
//   flock /tmp/xe-gpu<N>.lock build/test_nemotron_h_ops_gpu <kernel_dir> [device_idx=1]
#include "../src/l0_runtime.hpp"
#include "../src/nemotron_h_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;
namespace ref = xe2::nemotron_h_ref;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (cond) { ++g_pass; }                                                                              \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static float bfd(double v) { return bf2f(f2bf((float)v)); }
static bool bf16_in(float got, double lo, double hi) { return got >= bfd(lo) && got <= bfd(hi); }
static constexpr double kTol = 1e-5;

struct Dev {
    L0Runtime& rt;
    template <typename T> void* up(const std::vector<T>& v) {
        void* p = rt.alloc_device(std::max<size_t>(v.size() * sizeof(T), 64), 64);
        if (!v.empty()) { rt.h2d(p, v.data(), v.size() * sizeof(T)); rt.sync(); }
        return p;
    }
    template <typename T> void put(void* p, const std::vector<T>& v) { rt.h2d(p, v.data(), v.size() * sizeof(T)); rt.sync(); }
    void* alloc(size_t bytes) { void* p = rt.alloc_device(std::max<size_t>(bytes, 64), 64); rt.memset_zero(p, std::max<size_t>(bytes, 64)); return p; }
    template <typename T> std::vector<T> down(void* p, size_t n) {
        std::vector<T> v(n);
        rt.sync();
        rt.d2h(v.data(), p, n * sizeof(T));
        rt.sync();
        return v;
    }
};

static std::vector<uint16_t> rand_bf16(std::mt19937& rng, size_t n, float sd, float mean = 0.0f) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2bf(nd(rng));
    return v;
}
static std::vector<double> to_d(const std::vector<uint16_t>& v) {
    std::vector<double> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = bf2f(v[i]);
    return o;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=1]\n", argv[0]); return 2; }
    const int dev = argc > 2 ? std::atoi(argv[2]) : 1;
    L0Runtime rt(dev);
    Dev d{rt};
    auto mod = rt.load_module(argv[1], "xe2_ops");
    ze_kernel_handle_t k_conv = rt.get_kernel(mod, "nh_mamba_conv_silu_step_bf16");
    ze_kernel_handle_t k_ssm = rt.get_kernel(mod, "nh_mamba_ssm_step_bf16");
    ze_kernel_handle_t k_gnorm = rt.get_kernel(mod, "nh_gated_rmsnorm_bf16");
    ze_kernel_handle_t k_relu2 = rt.get_kernel(mod, "nh_relu2_bf16");
    ze_kernel_handle_t k_router = rt.get_kernel(mod, "nh_router_sigmoid_topk");
    std::mt19937 rng(7);

    // ---- Mamba-2 step: conv + SiLU then the selective-state update, 8 tokens with carried state.
    {
        ref::Mamba2Dims md;
        md.heads = 64; md.head_dim = 64; md.groups = 8; md.state = 128; md.conv_k = 4;
        const int I = md.inner(), CD = md.conv_dim(), H = md.heads, P = md.head_dim, G = md.groups, N = md.state, K = md.conv_k;
        const auto w = rand_bf16(rng, (size_t)CD * K, 0.3f), b = rand_bf16(rng, CD, 0.1f);
        const auto dt_bias = rand_bf16(rng, H, 1.0f, -2.0f), A_log = rand_bf16(rng, H, 0.5f, 1.0f), Dsk = rand_bf16(rng, H, 0.5f);
        void* dw = d.up(w); void* db = d.up(b); void* ddtb = d.up(dt_bias); void* dA = d.up(A_log); void* dD = d.up(Dsk);
        void* dx = d.alloc((size_t)CD * 2); void* dst = d.alloc((size_t)(K - 1) * CD * 2); void* dco = d.alloc((size_t)CD * 2);
        void* ddt = d.alloc((size_t)H * 2); void* dssm = d.alloc((size_t)H * P * N * 4); void* dy = d.alloc((size_t)I * 2);

        std::vector<double> conv_state((size_t)(K - 1) * CD, 0.0), ssm((size_t)H * P * N, 0.0);
        const auto wd = to_d(w), bd = to_d(b);
        std::vector<double> A(H), Dv(H);
        for (int h = 0; h < H; ++h) { A[(size_t)h] = -std::exp((double)bf2f(A_log[(size_t)h])); Dv[(size_t)h] = bf2f(Dsk[(size_t)h]); }
        int conv_bad = 0, conv_exact = 0, y_bad = 0, y_exact = 0, state_bad = 0;
        for (int t = 0; t < 8; ++t) {
            const auto x = rand_bf16(rng, CD, 1.0f), dtr = rand_bf16(rng, H, 1.5f);
            d.put(dx, x); d.put(ddt, dtr);
            rt.launch(k_conv, (uint32_t)((CD + 255) / 256), 1u, 1u, 256u, 1u, 1u, dx, dst, dw, db, dco, CD, K);
            rt.launch(k_ssm, (uint32_t)H, (uint32_t)(P / 8), 1u, 128u, 1u, 1u, dco, ddt, ddtb, dA, dD, dssm, dy, H, P, G, N,
                      0.0f, INFINITY);
            const auto co = d.down<uint16_t>(dco, CD);
            const auto y = d.down<uint16_t>(dy, I);
            const auto s_gpu = d.down<float>(dssm, (size_t)H * P * N);

            // Conv against ref::causal_conv_silu (double), interval on the pre-SiLU sum.
            const auto xd = to_d(x);
            std::vector<double> out((size_t)CD);
            std::vector<double> st_before = conv_state;
            ref::causal_conv_silu(xd.data(), out.data(), 1, CD, K, wd.data(), bd.data(), conv_state);
            for (int c = 0; c < CD; ++c) {
                double pre = bd[(size_t)c], l1 = std::fabs(pre);
                for (int j = 0; j < K - 1; ++j) { const double v = wd[(size_t)c * K + j] * st_before[(size_t)j * CD + c]; pre += v; l1 += std::fabs(v); }
                const double v = wd[(size_t)c * K + K - 1] * xd[(size_t)c];
                pre += v; l1 += std::fabs(v);
                const double tau = kTol * l1;
                auto silu = [](double a) { return a / (1.0 + std::exp(-a)); };
                const double lo = std::min(silu(pre - tau), silu(pre + tau)), hi = std::max(silu(pre - tau), silu(pre + tau));
                const float got = bf2f(co[(size_t)c]);
                conv_exact += got == bfd(out[(size_t)c]);
                // silu is not monotone below -1.28; widen by the function's range over the interval
                conv_bad += !(bf16_in(got, std::min(lo, silu(pre)), std::max(hi, silu(pre))));
            }

            // SSM step against ref::ssm_scan_sequential (double) on the GPU's conv output.
            const auto cod = to_d(co);
            std::vector<double> dtv((size_t)H);
            for (int h = 0; h < H; ++h) dtv[(size_t)h] = ref::softplus((double)bf2f(dtr[(size_t)h]) + (double)bf2f(dt_bias[(size_t)h]));
            std::vector<double> yr((size_t)I);
            std::vector<double> s_prev = ssm;
            ref::ssm_scan_sequential(md, 1, cod.data(), cod.data() + I, cod.data() + I + G * N, dtv.data(), A.data(), Dv.data(),
                                     yr.data(), ssm);
            for (int h = 0; h < H; ++h) {
                const int g = md.group_of(h);
                for (int p = 0; p < P; ++p) {
                    double l1 = std::fabs(Dv[(size_t)h] * cod[(size_t)h * P + p]);
                    for (int n = 0; n < N; ++n) l1 += std::fabs(ssm[((size_t)h * P + p) * N + n] * cod[(size_t)I + G * N + g * N + n]);
                    const double tau = kTol * l1;
                    const size_t j = (size_t)h * P + p;
                    const float got = bf2f(y[j]);
                    y_exact += got == bfd(yr[j]);
                    y_bad += !bf16_in(got, yr[j] - tau, yr[j] + tau);
                    for (int n = 0; n < N; ++n) {
                        const size_t q = j * N + n;
                        const double sc = std::fabs(s_prev[q]) + std::fabs(dtv[(size_t)h] * cod[(size_t)I + g * N + n] * cod[j]);
                        state_bad += std::fabs((double)s_gpu[q] - ssm[q]) > kTol * sc + 1e-30;
                    }
                }
            }
            // Carry the GPU state forward so later tokens test the kernel, not accumulated drift.
            for (size_t q = 0; q < ssm.size(); ++q) ssm[q] = s_gpu[q];
        }
        CHECK(conv_bad == 0, "conv: %d of %d outputs outside tolerance", conv_bad, 8 * CD);
        CHECK(y_bad == 0, "ssm y: %d of %d outputs outside tolerance", y_bad, 8 * I);
        CHECK(state_bad == 0, "ssm state: %d of %d values outside tolerance", state_bad, 8 * H * P * N);
        std::printf("  mamba step x8: conv %d/%d exact, y %d/%d exact, state within 1e-5: %s\n", conv_exact, 8 * CD, y_exact, 8 * I,
                    state_bad == 0 ? "yes" : "no");
    }

    // ---- Gated group RMSNorm, M = 3, z with a row stride (it is a slice of in_proj's output).
    {
        const int I = 4096, GS = 512, M = 3, ZS = 10304;
        const float eps = 1e-5f;
        const auto y = rand_bf16(rng, (size_t)M * I, 0.7f), z = rand_bf16(rng, (size_t)M * ZS, 1.2f), w = rand_bf16(rng, I, 0.4f, 1.0f);
        void* dy = d.up(y); void* dz = d.up(z); void* dw = d.up(w); void* dout = d.alloc((size_t)M * I * 2);
        rt.launch(k_gnorm, (uint32_t)(I / GS), (uint32_t)M, 1u, 256u, 1u, 1u, dy, dz, dw, dout, I, ZS, GS, eps);
        const auto o = d.down<uint16_t>(dout, (size_t)M * I);
        int bad = 0, exact = 0;
        const auto wd = to_d(w);
        for (int m = 0; m < M; ++m) {
            std::vector<double> yd(I), zd(I), r(I);
            for (int i = 0; i < I; ++i) { yd[(size_t)i] = bf2f(y[(size_t)m * I + i]); zd[(size_t)i] = bf2f(z[(size_t)m * ZS + i]); }
            ref::rmsnorm_gated(yd.data(), zd.data(), wd.data(), r.data(), I, GS, (double)eps);
            for (int i = 0; i < I; ++i) {
                const double tau = kTol * std::fabs(r[(size_t)i]) + 1e-30;
                const float got = bf2f(o[(size_t)m * I + i]);
                exact += got == bfd(r[(size_t)i]);
                bad += !bf16_in(got, r[(size_t)i] - tau, r[(size_t)i] + tau);
            }
        }
        CHECK(bad == 0, "gated rmsnorm: %d of %d outside tolerance", bad, M * I);
        std::printf("  gated rmsnorm M=%d I=%d GS=%d: %d/%d exact\n", M, I, GS, exact, M * I);

        // The fused prompt kernel gives the bytes of gated rmsnorm -> nh_fwht128_actq8_g128, and the per-block-scale W8A8
        // GEMM equals the integer reference on those rows.
        std::vector<int8_t> sg((size_t)I);
        for (auto& v : sg) v = (rng() & 1) ? 1 : -1;
        ze_kernel_handle_t k_fused = rt.get_kernel(mod, "nh_gated_rmsnorm_had128_actq8_g128");
        ze_kernel_handle_t k_actq = rt.get_kernel(mod, "nh_fwht128_actq8_g128");
        void* dsg = d.up(sg); void* dq0 = d.alloc((size_t)M * I); void* dq1 = d.alloc((size_t)M * I);
        const size_t ns = (size_t)M * (I / 128);
        void* ds0 = d.alloc(ns * 4); void* ds1 = d.alloc(ns * 4);
        for (int gs : {256, 512, 1024}) {
            rt.launch(k_gnorm, (uint32_t)(I / gs), (uint32_t)M, 1u, 256u, 1u, 1u, dy, dz, dw, dout, I, ZS, gs, eps);
            rt.launch(k_actq, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, dout, dsg, dq0, ds0, I, M);
            rt.launch(k_fused, (uint32_t)M, 1u, 1u, (uint32_t)(32 * (I / gs)), 1u, 1u, dy, dz, dw, dsg, dq1, ds1, I, ZS, gs, M, eps);
            const auto q0 = d.down<int8_t>(dq0, (size_t)M * I), q1 = d.down<int8_t>(dq1, (size_t)M * I);
            const auto nz = std::count_if(q0.begin(), q0.end(), [](int8_t v) { return v != 0; });
            CHECK(q0 == q1 && nz > M * I / 2, "fused gated rmsnorm GS=%d: INT8 rows differ", gs);
            CHECK(d.down<float>(ds0, ns) == d.down<float>(ds1, ns), "fused gated rmsnorm GS=%d: scales differ", gs);
        }
        {  // relu^2 -> quantization, same bytes as the two kernels
            ze_kernel_handle_t k_r = rt.get_kernel(mod, "nh_relu2_bf16"), k_rq = rt.get_kernel(mod, "nh_relu2_had128_actq8_g128");
            rt.launch(k_r, (uint32_t)((I + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u, dy, dout, I);
            rt.launch(k_actq, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, dout, dsg, dq0, ds0, I, M);
            rt.launch(k_rq, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, dy, dsg, dq1, ds1, I, M);
            CHECK(d.down<int8_t>(dq0, (size_t)M * I) == d.down<int8_t>(dq1, (size_t)M * I) && d.down<float>(ds0, ns) == d.down<float>(ds1, ns),
                  "fused relu2 quantization differs from the two-kernel chain");
        }
    }

    // ---- W8A8 GEMM with per-128-block activation scales against exact int32 block dots: row tails, a 16-column tail,
    //      both work-group sizes, and block scales spread over 2^10.
    {
        ze_kernel_handle_t k_g128 = rt.get_kernel(rt.load_module(argv[1], "qwen4_i8_tiers"), "qwen4_i8_row_w8a8_g128_prefill");
        const int K = 512, N = 304;
        for (int M : {17, 64, 77, 131, 256}) {
            std::vector<int8_t> x((size_t)M * K), wt((size_t)N * K);
            for (auto& v : x) v = (int8_t)((int)(rng() % 255u) - 127);
            for (auto& v : wt) v = (int8_t)((int)(rng() % 255u) - 127);
            std::vector<float> sx((size_t)(K / 128) * M), sc((size_t)N);
            for (auto& v : sx) v = std::ldexp(1.0f + (float)(rng() % 1000u) / 1000.0f, -(int)(rng() % 10u) - 4);
            for (auto& v : sc) v = 1e-3f * (1.0f + (float)(rng() % 1000u) / 1000.0f);
            std::vector<int8_t> vnni((size_t)N * K);  // [N/16, K/32, 8, 16 lanes, 4 bytes]
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    vnni[(((size_t)(n / 16) * (K / 32) + k / 32) * 8 + (k % 32) / 4) * 64 + (size_t)(n % 16) * 4 + k % 4] = wt[(size_t)n * K + k];
            void* dxi = d.up(x); void* dsx = d.up(sx); void* dwt = d.up(vnni); void* dsc = d.up(sc); void* dyo = d.alloc((size_t)M * N * 2);
            const int tile = M > 64 ? 128 : 64;
            rt.launch(k_g128, (uint32_t)((N + 255) / 256), (uint32_t)((M + tile - 1) / tile), 1u, (uint32_t)(4 * tile), 1u, 1u, dxi, dsx,
                      dwt, dsc, dyo, M, N, K);
            const auto yo = d.down<uint16_t>(dyo, (size_t)M * N);
            int bad = 0;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    double r = 0.0, l1 = 0.0;
                    for (int g = 0; g < K / 128; ++g) {
                        int t = 0;
                        for (int k = g * 128; k < (g + 1) * 128; ++k) t += (int)x[(size_t)m * K + k] * wt[(size_t)n * K + k];
                        const double v = (double)t * sx[(size_t)g * M + m] * sc[(size_t)n];
                        r += v; l1 += std::fabs(v);
                    }
                    bad += !bf16_in(bf2f(yo[(size_t)m * N + n]), r - 1e-6 * l1, r + 1e-6 * l1);
                }
            CHECK(bad == 0, "w8a8 g128 gemm M=%d: %d of %d outputs outside tolerance", M, bad, M * N);
        }
        std::printf("  w8a8 g128 gemm: checked against the int32 reference\n");
    }

    // ---- relu^2 (exact: one FP32 multiply of a BF16 value, then BF16 rounding).
    {
        const int N = 3712, M = 2;
        const auto x = rand_bf16(rng, (size_t)M * N, 1.0f);
        void* dx = d.up(x); void* dout = d.alloc((size_t)M * N * 2);
        rt.launch(k_relu2, (uint32_t)((N + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u, dx, dout, N);
        const auto o = d.down<uint16_t>(dout, (size_t)M * N);
        int bad = 0;
        for (size_t i = 0; i < o.size(); ++i) {
            const float v = std::max(bf2f(x[i]), 0.0f);
            bad += o[i] != f2bf(v * v);
        }
        CHECK(bad == 0, "relu2: %d of %d differ from bf16(relu(x)^2)", bad, M * N);
    }

    // ---- Router: ids exactly equal to ref::route_sigmoid_topk (ascending), weights within 1e-6 relative.
    {
        const int E = 128, TOPK = 6, M = 16;
        const float scale = 2.5f;
        std::normal_distribution<float> nd(0.0f, 2.0f);
        std::vector<float> logits((size_t)M * E), bias(E);
        for (auto& v : logits) v = nd(rng);
        for (auto& v : bias) v = 0.05f * nd(rng);
        // Row 1: a tie in choice between experts 9 and 3 and between 100 and 50 (equal logits, equal bias).
        for (int e = 0; e < E; ++e) logits[(size_t)E + e] = -6.0f;
        logits[(size_t)E + 9] = logits[(size_t)E + 3] = 4.0f; bias[9] = bias[3] = 0.0f;
        logits[(size_t)E + 100] = logits[(size_t)E + 50] = 3.0f; bias[100] = bias[50] = 0.0f;
        logits[(size_t)E + 7] = 2.0f; bias[7] = 0.0f;
        logits[(size_t)E + 1] = logits[(size_t)E + 2] = 1.0f; bias[1] = bias[2] = 0.0f;
        void* dl = d.up(logits); void* db = d.up(bias);
        void* dids = d.alloc((size_t)M * TOPK * 4); void* dw = d.alloc((size_t)M * TOPK * 4);
        rt.launch(k_router, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, dl, db, dids, dw, E, TOPK, 1, scale);
        const auto ids = d.down<int>(dids, (size_t)M * TOPK);
        const auto w = d.down<float>(dw, (size_t)M * TOPK);
        int id_bad = 0, w_bad = 0;
        for (int m = 0; m < M; ++m) {
            const auto rc = ref::route_sigmoid_topk(logits.data() + (size_t)m * E, bias.data(), E, TOPK, true, scale);
            for (int k = 0; k < TOPK; ++k) {
                id_bad += ids[(size_t)m * TOPK + k] != rc.experts[(size_t)k];
                w_bad += std::fabs(w[(size_t)m * TOPK + k] - rc.weights[(size_t)k]) > 1e-6f * std::fabs(rc.weights[(size_t)k]);
            }
        }
        CHECK(id_bad == 0, "router ids: %d of %d differ", id_bad, M * TOPK);
        CHECK(w_bad == 0, "router weights: %d of %d beyond 1e-6 relative", w_bad, M * TOPK);
        CHECK(ids[TOPK + 0] == 1 && ids[TOPK + 1] == 3 && ids[TOPK + 2] == 7 && ids[TOPK + 3] == 9 && ids[TOPK + 4] == 50 &&
                  ids[TOPK + 5] == 100,
              "router tie row: got %d %d %d %d %d %d, want 1 3 7 9 50 100", ids[TOPK], ids[TOPK + 1], ids[TOPK + 2],
              ids[TOPK + 3], ids[TOPK + 4], ids[TOPK + 5]);
    }

    // ---- Decode attention at the NemotronH shape (Hq 32, Hkv 2: 16 query heads per KV head, D 128, no RoPE), with the
    // engine's split counts: 1 (pos < 128) and 8 (split-KV + stage-2 merge). Error per element in units of the
    // reference's sum_t p_t |v_t|; printed so a split path that is less accurate than the direct path shows up.
    {
        ze_kernel_handle_t k_attn = rt.get_kernel(mod, "attn_gqa_bf16_d128");
        ze_kernel_handle_t k_s2 = rt.get_kernel(mod, "attn_gqa_bf16_stage2");
        const int Hq = 32, Hkv = 2, D = 128, G = Hq / Hkv, T = 1600;
        const float scale = 1.0f / std::sqrt((float)D);
        const auto q = rand_bf16(rng, (size_t)Hq * D, 1.0f), kc = rand_bf16(rng, (size_t)T * Hkv * D, 1.0f),
                   vc = rand_bf16(rng, (size_t)T * Hkv * D, 1.0f);
        void* dq = d.up(q); void* dk = d.up(kc); void* dv = d.up(vc);
        void* dpos = d.alloc(4); void* dout = d.alloc((size_t)Hq * D * 2);
        void* dmo = d.alloc((size_t)Hq * 8 * D * 4); void* dml = d.alloc((size_t)Hq * 8 * 2 * 4);
        for (int pos : {127, 128, 200, 1500}) {
            // double reference with the kernel's FP32 pre-scaled query
            std::vector<double> o((size_t)Hq * D), l1((size_t)Hq * D);
            for (int h = 0; h < Hq; ++h) {
                const int kh = h / G;
                std::vector<double> s((size_t)pos + 1);
                double mx = -1e300, sum = 0.0;
                for (int t = 0; t <= pos; ++t) {
                    double a = 0.0;
                    for (int i = 0; i < D; ++i)
                        a += (double)(bf2f(q[(size_t)h * D + i]) * scale) * bf2f(kc[((size_t)t * Hkv + kh) * D + i]);
                    s[(size_t)t] = a; mx = std::max(mx, a);
                }
                for (double& x : s) { x = std::exp(x - mx); sum += x; }
                for (int i = 0; i < D; ++i) {
                    double acc = 0.0, aa = 0.0;
                    for (int t = 0; t <= pos; ++t) {
                        const double vv = bf2f(vc[((size_t)t * Hkv + kh) * D + i]);
                        acc += s[(size_t)t] * vv; aa += s[(size_t)t] * std::fabs(vv);
                    }
                    o[(size_t)h * D + i] = acc / sum; l1[(size_t)h * D + i] = aa / sum;
                }
            }
            for (int splits : {1, 8}) {
                d.put(dpos, std::vector<int>{pos});
                rt.launch(k_attn, (uint32_t)splits, (uint32_t)Hkv, 1u, (uint32_t)(G * 16), 1u, 1u, dq, dk, dv, dpos, dmo, dml,
                          dout, Hq, Hkv, D, splits, 0, 0, scale);
                if (splits > 1) rt.launch(k_s2, (uint32_t)Hq, 1u, 1u, (uint32_t)D, 1u, 1u, dmo, dml, dout, Hq, D, splits);
                const auto out = d.down<uint16_t>(dout, (size_t)Hq * D);
                int exact = 0, bad = 0;
                double worst = 0.0;  // largest |gpu - ref| / l1 among the outputs outside the interval
                for (size_t j = 0; j < out.size(); ++j) {
                    const float g = bf2f(out[j]);
                    exact += g == bfd(o[j]);
                    if (!bf16_in(g, o[j] - 1e-4 * l1[j], o[j] + 1e-4 * l1[j])) {
                        ++bad;
                        worst = std::max(worst, std::fabs(g - o[j]) / l1[j]);
                    }
                }
                std::printf("  attn pos %4d splits %d: %d/%zu exact bf16\n", pos, splits, exact, out.size());
                CHECK(bad == 0, "attn pos %d splits %d: %d outputs beyond 1e-4 x l1 of the double reference (worst %.3g)", pos,
                      splits, bad, worst);
            }
        }
    }

    // ---- Prompt attention: attn_prefill_gqa_xmx_d128 (XMX) against the double reference, M query rows at positions
    // pos0..pos0+M-1 over keys 0..pos. Tolerance 2e-4 x l1 (BF16 output rounding plus the hi/lo BF16 split of P).
    // The scalar attn_prefill_gqa_bf16_d128 runs on the same inputs; its error is printed for comparison.
    {
        ze_kernel_handle_t k_x = rt.get_kernel(mod, "attn_prefill_gqa_xmx_d128");
        ze_kernel_handle_t k_s = rt.get_kernel(mod, "attn_prefill_gqa_bf16_d128");
        const int Hq = 32, Hkv = 2, D = 128, G = Hq / Hkv, T = 1400;
        const float scale = 1.0f / std::sqrt((float)D);
        const auto kc = rand_bf16(rng, (size_t)T * Hkv * D, 1.0f), vc = rand_bf16(rng, (size_t)T * Hkv * D, 1.0f);
        void* dk = d.up(kc); void* dv = d.up(vc);
        struct Case { int M, pos0; float qsd; };
        for (const Case cs : {Case{2, 0, 1.0f}, Case{5, 0, 1.0f}, Case{37, 0, 1.0f}, Case{129, 0, 2.0f}, Case{16, 15, 1.0f},
                              Case{100, 1203, 1.0f}, Case{64, 1000, 4.0f}}) {
            const int M = cs.M;
            const auto q = rand_bf16(rng, (size_t)M * Hq * D, cs.qsd);
            std::vector<int> pos((size_t)M);
            for (int m = 0; m < M; ++m) pos[(size_t)m] = cs.pos0 + m;
            void* dq = d.up(q); void* dpos = d.up(pos);
            void* dox = d.alloc((size_t)M * Hq * D * 2); void* dos = d.alloc((size_t)M * Hq * D * 2);
            rt.launch(k_x, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1u, 256u, 1u, 1u, dq, dk, dv, dpos, dox, M, Hq, Hkv, scale);
            rt.launch(k_s, (uint32_t)((M + 7) / 8), (uint32_t)Hq, 1u, 128u, 1u, 1u, dq, dk, dv, dpos, dos, M, Hq, Hkv, D, 0, 0,
                      scale);
            const auto ox = d.down<uint16_t>(dox, (size_t)M * Hq * D), os = d.down<uint16_t>(dos, (size_t)M * Hq * D);
            int bad = 0;
            double ex_sum = 0.0, ex_max = 0.0, es_sum = 0.0, es_max = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int h = 0; h < Hq; ++h) {
                    const int kh = h / G, P = pos[(size_t)m];
                    std::vector<double> sv((size_t)P + 1);
                    double mx = -1e300, sum = 0.0;
                    for (int t = 0; t <= P; ++t) {
                        double a = 0.0;
                        for (int i = 0; i < D; ++i)
                            a += (double)bf2f(q[((size_t)m * Hq + h) * D + i]) * bf2f(kc[((size_t)t * Hkv + kh) * D + i]);
                        sv[(size_t)t] = a * scale; mx = std::max(mx, sv[(size_t)t]);
                    }
                    for (double& x : sv) { x = std::exp(x - mx); sum += x; }
                    for (int i = 0; i < D; ++i) {
                        double acc = 0.0, aa = 0.0;
                        for (int t = 0; t <= P; ++t) {
                            const double vv = bf2f(vc[((size_t)t * Hkv + kh) * D + i]);
                            acc += sv[(size_t)t] * vv; aa += sv[(size_t)t] * std::fabs(vv);
                        }
                        const double o = acc / sum, l1 = aa / sum;
                        const size_t j = ((size_t)m * Hq + h) * D + i;
                        const double ex = std::fabs(bf2f(ox[j]) - o) / l1, es = std::fabs(bf2f(os[j]) - o) / l1;
                        ex_sum += ex; ex_max = std::max(ex_max, ex); es_sum += es; es_max = std::max(es_max, es);
                        bad += !bf16_in(bf2f(ox[j]), o - 2e-4 * l1, o + 2e-4 * l1);
                    }
                }
            }
            const double n = (double)M * Hq * D;
            std::printf("  prefill attn M %3d pos0 %4d q_sd %.0f: |err|/l1 xmx mean %.2e max %.2e | scalar mean %.2e max %.2e\n",
                        M, cs.pos0, cs.qsd, ex_sum / n, ex_max, es_sum / n, es_max);
            CHECK(bad == 0, "prefill attn M %d pos0 %d: %d xmx outputs beyond 2e-4 x l1 of the double reference", M, cs.pos0, bad);
        }
    }

    // ---- Prompt-chunk kernels: nh_mamba_conv_silu_chunk_bf16 + nh_mamba_conv_state_chunk_bf16 + nh_mamba_ssm_chunk_bf16
    // over M tokens must give the bits of M step launches (conv out, y, conv state, SSM state), from a non-zero state,
    // with strided rows, and when a sequence is split into two chunks.
    {
        ze_kernel_handle_t k_conv_c = rt.get_kernel(mod, "nh_mamba_conv_silu_chunk_bf16");
        ze_kernel_handle_t k_conv_s = rt.get_kernel(mod, "nh_mamba_conv_state_chunk_bf16");
        ze_kernel_handle_t k_ssm_c = rt.get_kernel(mod, "nh_mamba_ssm_chunk_bf16");
        ze_kernel_handle_t k_ssm_r = rt.get_kernel(mod, "nh_mamba_ssm_rows128_bf16");
        const int H = 64, P = 64, G = 8, N = 128, K = 4, I = H * P, CD = I + 2 * G * N;
        const int XS = CD + 96, DS = H + 32;  // row strides of the strided inputs (x slice and dt slice)
        const float dt_min = 0.001f, dt_max = 0.1f;
        const auto w = rand_bf16(rng, (size_t)CD * K, 0.3f), b = rand_bf16(rng, CD, 0.1f);
        const auto dt_bias = rand_bf16(rng, H, 1.0f, -2.0f), A_log = rand_bf16(rng, H, 0.5f, 1.0f), Dsk = rand_bf16(rng, H, 0.5f);
        void* dw = d.up(w); void* db = d.up(b); void* ddtb = d.up(dt_bias); void* dA = d.up(A_log); void* dD = d.up(Dsk);
        const auto st0 = rand_bf16(rng, (size_t)(K - 1) * CD, 1.0f);
        std::vector<float> ssm0((size_t)H * P * N);
        {
            std::normal_distribution<float> nd(0.0f, 0.5f);
            for (auto& v : ssm0) v = nd(rng);
        }
        const int Mmax = 97;  // the 97-row plans run the SSM double buffer past t0 = 64 and the conv window past 3 blocks
        const auto xall = rand_bf16(rng, (size_t)Mmax * XS, 1.0f), dtall = rand_bf16(rng, (size_t)Mmax * DS, 1.5f);
        void* dxall = d.up(xall); void* ddtall = d.up(dtall);
        void* dx1 = d.alloc((size_t)CD * 2); void* ddt1 = d.alloc((size_t)H * 2);
        void* dco1 = d.alloc((size_t)CD * 2); void* dy1 = d.alloc((size_t)I * 2);
        void* dcoM = d.alloc((size_t)Mmax * CD * 2); void* dyM = d.alloc((size_t)Mmax * I * 2);
        void* dst = d.alloc((size_t)(K - 1) * CD * 2); void* dssm = d.alloc((size_t)H * P * N * 4);

        // Reference: M step launches; returns conv rows, y rows, final states.
        auto steps = [&](int M, std::vector<uint16_t>& co, std::vector<uint16_t>& y, std::vector<uint16_t>& st,
                         std::vector<float>& ss) {
            d.put(dst, st0); d.put(dssm, ssm0);
            co.assign((size_t)M * CD, 0); y.assign((size_t)M * I, 0);
            for (int m = 0; m < M; ++m) {
                d.put(dx1, std::vector<uint16_t>(xall.begin() + (long)m * XS, xall.begin() + (long)m * XS + CD));
                d.put(ddt1, std::vector<uint16_t>(dtall.begin() + (long)m * DS, dtall.begin() + (long)m * DS + H));
                rt.launch(k_conv, (uint32_t)((CD + 255) / 256), 1u, 1u, 256u, 1u, 1u, dx1, dst, dw, db, dco1, CD, K);
                rt.launch(k_ssm, (uint32_t)H, (uint32_t)(P / 8), 1u, 128u, 1u, 1u, dco1, ddt1, ddtb, dA, dD, dssm, dy1, H, P, G,
                          N, dt_min, dt_max);
                const auto c1 = d.down<uint16_t>(dco1, CD);
                const auto y1 = d.down<uint16_t>(dy1, I);
                std::copy(c1.begin(), c1.end(), co.begin() + (long)m * CD);
                std::copy(y1.begin(), y1.end(), y.begin() + (long)m * I);
            }
            st = d.down<uint16_t>(dst, (size_t)(K - 1) * CD);
            ss = d.down<float>(dssm, (size_t)H * P * N);
        };
        // Chunked: the rows [0, M) as chunks of the given sizes.
        auto chunks = [&](const std::vector<int>& sizes, std::vector<uint16_t>& co, std::vector<uint16_t>& y,
                          std::vector<uint16_t>& st, std::vector<float>& ss, bool direct) {
            d.put(dst, st0); d.put(dssm, ssm0);
            int M = 0;
            for (int n : sizes) M += n;
            co.assign((size_t)M * CD, 0); y.assign((size_t)M * I, 0);
            int r0 = 0;
            for (int n : sizes) {
                void* xr = static_cast<uint16_t*>(dxall) + (size_t)r0 * XS;
                void* dtr = static_cast<uint16_t*>(ddtall) + (size_t)r0 * DS;
                rt.launch(k_conv_c, (uint32_t)((CD + 255) / 256), (uint32_t)((n + 31) / 32), 1u, 256u, 1u, 1u, xr, dst, dw, db, dcoM,
                          CD, K, XS, n);
                rt.launch(k_conv_s, (uint32_t)((CD + 255) / 256), 1u, 1u, 256u, 1u, 1u, xr, dst, CD, K, XS, n);
                if (direct) {
                    rt.launch(k_ssm_r, (uint32_t)H, (uint32_t)(P / 16), 1u, 128u, 1u, 1u, dcoM, dtr, ddtb, dA, dD, dssm,
                              dssm, dyM, H, P, G, dt_min, dt_max, CD, DS, n, 0);
                } else {
                    rt.launch(k_ssm_c, (uint32_t)H, (uint32_t)((P + 63) / 64), 1u, 256u, 1u, 1u, dcoM, dtr, ddtb, dA, dD,
                              dssm, dyM, H, P, G, N, dt_min, dt_max, CD, DS, n);
                }
                const auto c = d.down<uint16_t>(dcoM, (size_t)n * CD);
                const auto yy = d.down<uint16_t>(dyM, (size_t)n * I);
                std::copy(c.begin(), c.end(), co.begin() + (long)r0 * CD);
                std::copy(yy.begin(), yy.end(), y.begin() + (long)r0 * I);
                r0 += n;
            }
            st = d.down<uint16_t>(dst, (size_t)(K - 1) * CD);
            ss = d.down<float>(dssm, (size_t)H * P * N);
        };
        const std::vector<std::vector<int>> plans = {{1}, {2}, {3}, {5}, {16}, {17}, {37}, {2, 3}, {1, 39}, {17, 23}, {16, 16, 8}, {97}, {30, 67}};
        for (const auto& plan : plans) {
            int M = 0;
            for (int n : plan) M += n;
            std::vector<uint16_t> co_s, y_s, st_s, co_c, y_c, st_c, co_r, y_r, st_r;
            std::vector<float> ss_s, ss_c, ss_r;
            steps(M, co_s, y_s, st_s, ss_s);
            chunks(plan, co_c, y_c, st_c, ss_c, false);
            chunks(plan, co_r, y_r, st_r, ss_r, true);
            const bool same = co_s == co_c && y_s == y_c && st_s == st_c &&
                              std::memcmp(ss_s.data(), ss_c.data(), ss_s.size() * 4) == 0;
            const bool same_direct = co_s == co_r && y_s == y_r && st_s == st_r &&
                                     std::memcmp(ss_s.data(), ss_r.data(), ss_s.size() * 4) == 0;
            std::string desc;
            for (int n : plan) desc += (desc.empty() ? "" : "+") + std::to_string(n);
            std::printf("  mamba chunk %-6s: conv/y/conv-state/ssm-state %s the %d step launches (rows128 %s)\n",
                        desc.c_str(), same ? "bit-identical to" : "DIFFER from", M,
                        same_direct ? "bit-identical" : "DIFFER");
            CHECK(same, "chunk plan %s differs from %d steps", desc.c_str(), M);
            CHECK(same_direct, "rows128 chunk plan %s differs from %d steps", desc.c_str(), M);
        }
    }

    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass + g_fail, g_fail);
    return g_fail ? 1 : 0;
}
