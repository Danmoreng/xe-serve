// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU test: NemotronH routed relu^2 expert chain on xebit4_mixed weights (docs/QUANTIZING-MODELS.md 1.7), decode and
// verify shapes M = 1..16, real geometry (H = 2688, I = 1856 padded to Ip = 1920, E = 128, top_k = 6):
//   qwen4_fwht128_bf16 (K = H) -> nh_moe_x4_up_relu2_prerot -> qwen4_fwht128_bf16 (K = Ip) -> qwen4_moe_x4_down_red_prerot
// and the prompt-chunk chain (pairs sorted by expert into 16-pair tiles; sorted rows checked in pair order via InvPerm):
//   qwen4_moe_bucket_slm_hist/scatter -> nh_pf_moe_x4_up_relu2_xmx_t64 -> qwen4_fwht128_bf16 -> nh_pf_moe_x4_down_xmx_t64
//   -> nh_moe_reduce_rows128_bf16
// Synthetic random weights, no checkpoint needed. Each kernel is checked on its own GPU input against a double-precision
// CPU reference. The FP32 accumulation on the GPU is allowed to differ from the double value by at most
// 1e-5 x the absolute-term sum of that dot product; every output must be the BF16 rounding of some value in that
// interval (after relu^2 for the up kernel). Also checked: the pad columns are zero, an invalid expert id writes zeros,
// and every row of an M-row batch is bit-identical to the same row run alone (exact-row rule).
//
//   cmake --build build --target test_nemotron_h_moe_gpu
//   flock /tmp/xe-gpu<N>.lock build/test_nemotron_h_moe_gpu <kernel_dir> [device_idx=1]
#include "../src/hadamard_signs.hpp"
#include "../src/l0_runtime.hpp"
#include "../src/nemotron_h_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (cond) { ++g_pass; }                                                                              \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static uint16_t f2bf(float f) {  // RNE, as intel_convert_bfloat16_as_ushort for finite values
    uint32_t u; std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }

// BF16 rounding of a double through FP32 (the GPU value is an FP32 that is then rounded).
static float bfd(double v) { return bf2f(f2bf((float)v)); }

// Is `got` the BF16 rounding of some FP32 value in [lo, hi]? BF16 rounding is monotone, so the reachable set is every
// BF16 value between bf16(lo) and bf16(hi).
static bool bf16_in(float got, double lo, double hi) {
    return got >= bfd(lo) && got <= bfd(hi);
}

static constexpr double kTol = 1e-5;  // FP32 accumulation tolerance, relative to the absolute-term sum

struct Dev {
    L0Runtime& rt;
    template <typename T> void* up(const std::vector<T>& v) {
        void* p = rt.alloc_device(std::max<size_t>(v.size() * sizeof(T), 64), 64);
        if (!v.empty()) { rt.h2d(p, v.data(), v.size() * sizeof(T)); rt.sync(); }
        return p;
    }
    void* alloc(size_t bytes) { void* p = rt.alloc_device(std::max<size_t>(bytes, 64), 64); rt.memset_zero(p, std::max<size_t>(bytes, 64)); return p; }
    template <typename T> std::vector<T> down(void* p, size_t n) {
        std::vector<T> v(n);
        rt.sync();
        rt.d2h(v.data(), p, n * sizeof(T));
        rt.sync();
        return v;
    }
};

// One stacked XeBit4 tensor set [E, K/8, N] / [E, K/64, N] / [E, N] and its integer code u * q per (e, n, k).
struct X4 {
    int E, K, N;
    std::vector<uint32_t> q;
    std::vector<uint16_t> u;
    std::vector<float> d;
    int code(int e, int k, int n) const {  // u * (nib - 8), the integer the kernels multiply by d_row
        static constexpr int kShift[8] = {0, 8, 16, 24, 4, 12, 20, 28};
        const int nib = (int)((q[((size_t)e * (K / 8) + k / 8) * N + n] >> kShift[k % 8]) & 0xFu) - 8;
        const int uu = (int)((u[((size_t)e * (K / 64) + k / 64) * N + n] >> (4 * ((k / 16) % 4))) & 0xFu) + 1;
        return nib * uu;
    }
};

static X4 make_x4(std::mt19937& rng, int E, int K, int N, float dmin, float dmax, bool signed_d) {
    X4 w{E, K, N, {}, {}, {}};
    w.q.resize((size_t)E * (K / 8) * N);
    w.u.resize((size_t)E * (K / 64) * N);
    w.d.resize((size_t)E * N);
    for (auto& v : w.q) v = rng();
    for (auto& v : w.u) v = (uint16_t)rng();
    std::uniform_real_distribution<float> ud(dmin, dmax);
    for (auto& v : w.d) v = ud(rng) * (signed_d && (rng() & 1) ? -1.0f : 1.0f);
    return w;
}

// Double FWHT-128 reference (Sylvester order, 1/sqrt(128)) of x * signs per 128-block.
static std::vector<double> fwht_ref(const std::vector<uint16_t>& x, const std::vector<int8_t>& s, int rows, int K) {
    std::vector<double> y((size_t)rows * K);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < K; b += 128) {
            double v[128];
            for (int i = 0; i < 128; ++i) v[i] = (double)bf2f(x[(size_t)r * K + b + i]) * s[b + i];
            for (int h = 1; h < 128; h <<= 1) {
                for (int i = 0; i < 128; i += 2 * h) {
                    for (int j = i; j < i + h; ++j) { const double a = v[j], c = v[j + h]; v[j] = a + c; v[j + h] = a - c; }
                }
            }
            for (int i = 0; i < 128; ++i) y[(size_t)r * K + b + i] = v[i] / std::sqrt(128.0);
        }
    }
    return y;
}

// FWHT check: the kernel works in FP32 (7 butterfly levels), so allow 1e-5 of the block's absolute sum.
static void check_fwht(const char* tag, const std::vector<uint16_t>& x, const std::vector<uint16_t>& y,
                       const std::vector<int8_t>& s, int rows, int K) {
    const auto ref = fwht_ref(x, s, rows, K);
    int bad = 0, exact = 0;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < K; b += 128) {
            double l1 = 0.0;
            for (int i = 0; i < 128; ++i) l1 += std::fabs((double)bf2f(x[(size_t)r * K + b + i]));
            const double tau = kTol * l1 / std::sqrt(128.0);
            for (int i = 0; i < 128; ++i) {
                const size_t j = (size_t)r * K + b + i;
                const float got = bf2f(y[j]);
                exact += got == bfd(ref[j]);
                bad += !bf16_in(got, ref[j] - tau, ref[j] + tau);
            }
        }
    }
    CHECK(bad == 0, "%s fwht128 K=%d rows=%d: %d outputs outside the 1e-5 interval", tag, K, rows, bad);
    std::printf("  %s fwht128 K=%d rows=%d: %d/%d equal bf16(double ref), %d outside tolerance\n", tag, K, rows, exact,
                rows * K, bad);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=1]\n", argv[0]); return 2; }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 1;
    L0Runtime rt(dev);
    Dev d{rt};
    auto mod = rt.load_module(kdir, "qwen4_moe_kernels_decode128");
    ze_kernel_handle_t k_fwht = rt.get_kernel(mod, "qwen4_fwht128_bf16");
    ze_kernel_handle_t k_up = rt.get_kernel(mod, "nh_moe_x4_up_relu2_prerot");
    ze_kernel_handle_t k_down = rt.get_kernel(mod, "qwen4_moe_x4_down_red_prerot");
    ze_kernel_handle_t k_hist = rt.get_kernel(mod, "qwen4_moe_bucket_slm_hist");
    ze_kernel_handle_t k_scat = rt.get_kernel(mod, "qwen4_moe_bucket_slm_scatter");
    auto mod_pf = rt.load_module(kdir, "qwen4_moe_kernels");  // 256-GRF build: the prompt-chunk expert tiles
    ze_kernel_handle_t k_up_t = rt.get_kernel(mod_pf, "nh_pf_moe_x4_up_relu2_xmx_t64");
    ze_kernel_handle_t k_down_t = rt.get_kernel(mod_pf, "nh_pf_moe_x4_down_xmx_t64");
    ze_kernel_handle_t k_red = rt.get_kernel(mod, "nh_moe_reduce_rows128_bf16");
    std::printf("device %d, kernels from %s\n", dev, kdir.c_str());

    constexpr int H = 2688, I = 1856, Ip = 1920, E = 128, TOPK = 6, MMAX = 16;
    std::mt19937 rng(20261209);

    // The contract decoder (src/nemotron_h_layout.hpp xebit4_weight) and this test's integer decoder agree.
    const X4 up = make_x4(rng, E, H, I, 2e-4f, 2e-3f, true);
    const X4 dn = make_x4(rng, E, Ip, H, 2e-4f, 2e-3f, true);
    {
        int bad = 0;
        for (int t = 0; t < 4096; ++t) {
            const int e = (int)(rng() % E), k = (int)(rng() % H), n = (int)(rng() % I);
            const float want = xebit4_weight(up.q.data() + (size_t)e * (H / 8) * I, up.u.data() + (size_t)e * (H / 64) * I,
                                             up.d.data() + (size_t)e * I, I, k, n);
            bad += want != up.d[(size_t)e * I + n] * (float)up.code(e, k, n);
        }
        CHECK(bad == 0, "test decoder != xebit4_weight on %d of 4096 samples", bad);
    }

    const std::vector<int8_t> sH = make_hadamard_signs(H, 101, "", false), sIp = make_hadamard_signs(Ip, 101, "", false);
    std::vector<uint16_t> x((size_t)MMAX * H), sh((size_t)MMAX * H);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = f2bf(nd(rng));
    for (auto& v : sh) v = f2bf(0.05f * nd(rng));
    std::vector<int> ids((size_t)MMAX * TOPK);
    std::vector<float> wts((size_t)MMAX * TOPK);
    for (int m = 0; m < MMAX; ++m) {
        std::vector<int> pick;
        if (m == 0) pick = {0, 25, 52, 77, 101, E - 1};  // first and last expert slices
        while ((int)pick.size() < TOPK) {
            const int e = (int)(rng() % E);
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        std::sort(pick.begin(), pick.end());
        float sum = 0.0f;
        for (int k = 0; k < TOPK; ++k) { wts[(size_t)m * TOPK + k] = 0.05f + (float)(rng() % 1000) / 1000.0f; sum += wts[(size_t)m * TOPK + k]; }
        for (int k = 0; k < TOPK; ++k) { ids[(size_t)m * TOPK + k] = pick[(size_t)k]; wts[(size_t)m * TOPK + k] = wts[(size_t)m * TOPK + k] / sum * 2.5f; }
    }
    const std::vector<float> ones(MMAX, 1.0f);

    void* dWu = d.up(up.q); void* dUu = d.up(up.u); void* dDu = d.up(up.d);
    void* dWd = d.up(dn.q); void* dUd = d.up(dn.u); void* dDd = d.up(dn.d);
    void* dX = d.up(x); void* dSh = d.up(sh); void* dW = d.up(wts); void* dOnes = d.up(ones);
    void* dSH = d.up(sH); void* dSIp = d.up(sIp);
    void* dXr = d.alloc((size_t)MMAX * H * 2);
    void* dAct = d.alloc((size_t)MMAX * TOPK * Ip * 2);
    void* dActR = d.alloc((size_t)MMAX * TOPK * Ip * 2);
    void* dOut = d.alloc((size_t)MMAX * H * 2);
    void* dIds = d.alloc((size_t)MMAX * TOPK * 4);

    struct Run { std::vector<uint16_t> xr, act, actr, out; };
    // Runs the 4-kernel chain on the first M tokens with expert ids `id`.
    auto run = [&](int M, const std::vector<int>& id) {
        rt.h2d(dIds, id.data(), (size_t)M * TOPK * 4);
        rt.sync();
        const int P = M * TOPK;
        rt.launch(k_fwht, (uint32_t)(H / 128), (uint32_t)M, 1u, 16u, 1u, 1u, dX, dSH, dXr, H);
        rt.launch(k_up, (uint32_t)(Ip / 16), (uint32_t)P, 1u, 64u, 1u, 1u, dXr, dWu, dUu, dDu, dIds, dAct, I, Ip, H, E, TOPK);
        rt.launch(k_fwht, (uint32_t)(Ip / 128), (uint32_t)P, 1u, 16u, 1u, 1u, dAct, dSIp, dActR, Ip);
        rt.launch(k_down, (uint32_t)(H / 16), (uint32_t)M, 1u, (uint32_t)(16 * TOPK), 1u, 1u, dActR, dWd, dUd, dDd,
                  (void*)nullptr, dIds, dW, dSh, dOnes, dOut, H, Ip, E, TOPK);
        Run r;
        r.xr = d.down<uint16_t>(dXr, (size_t)M * H);
        r.act = d.down<uint16_t>(dAct, (size_t)P * Ip);
        r.actr = d.down<uint16_t>(dActR, (size_t)P * Ip);
        r.out = d.down<uint16_t>(dOut, (size_t)M * H);
        return r;
    };

    // Grouped (prefill) chain: pairs bucket-sorted by expert into tiles of <= 16 rows, one weight read per tile,
    // then a reduce in pair order. Sorted rows are mapped back to pair order through InvPerm before checking.
    constexpr int kTile = 16;
    const int max_tiles = MMAX * TOPK / kTile + E + 1;
    void* dCnt = d.alloc((size_t)(E + 1) * 4);
    void* dTiles = d.alloc((size_t)max_tiles * 3 * 4);
    void* dNT = d.alloc(4);
    void* dPerm = d.alloc((size_t)MMAX * TOPK * 4);
    void* dInv = d.alloc((size_t)MMAX * TOPK * 4);
    void* dY = d.alloc((size_t)MMAX * TOPK * H * 2);
    auto run_grouped = [&](int M, const std::vector<int>& id) {
        rt.h2d(dIds, id.data(), (size_t)M * TOPK * 4);
        rt.sync();
        const int P = M * TOPK;
        rt.launch(k_fwht, (uint32_t)(H / 128), (uint32_t)M, 1u, 16u, 1u, 1u, dX, dSH, dXr, H);
        rt.launch(k_hist, 1u, 1u, 1u, 256u, 1u, 1u, dIds, dCnt, E, P);
        rt.launch(k_scat, 1u, 1u, 1u, 256u, 1u, 1u, dIds, dCnt, dTiles, dNT, dPerm, dInv, E, P, kTile);
        rt.launch(k_up_t, (uint32_t)((Ip + 255) / 256), (uint32_t)(P / kTile + E + 1), 1u, 64u, 1u, 1u, dXr, dWu, dUu, dDu, dTiles,
                  dNT, dPerm, dAct, I, Ip, H, TOPK, E);
        rt.launch(k_fwht, (uint32_t)(Ip / 128), (uint32_t)P, 1u, 16u, 1u, 1u, dAct, dSIp, dActR, Ip);
        rt.launch(k_down_t, (uint32_t)((H + 255) / 256), (uint32_t)(P / kTile + E + 1), 1u, 64u, 1u, 1u, dActR, dWd, dUd, dDd,
                  dTiles, dNT, dY, H, Ip, E);
        rt.launch(k_red, (uint32_t)((H + 1023) / 1024), (uint32_t)M, 1u, 128u, 1u, 1u, dY, dInv, dIds, dW, dSh, dOnes, dOut,
                  H, TOPK, E);
        Run r;
        r.xr = d.down<uint16_t>(dXr, (size_t)M * H);
        const auto act = d.down<uint16_t>(dAct, (size_t)P * Ip), actr = d.down<uint16_t>(dActR, (size_t)P * Ip);
        const auto inv = d.down<int>(dInv, (size_t)P);
        r.act.resize(act.size()); r.actr.resize(actr.size());
        for (int p = 0; p < P; ++p) {
            std::copy_n(act.begin() + (size_t)inv[(size_t)p] * Ip, Ip, r.act.begin() + (size_t)p * Ip);
            std::copy_n(actr.begin() + (size_t)inv[(size_t)p] * Ip, Ip, r.actr.begin() + (size_t)p * Ip);
        }
        r.out = d.down<uint16_t>(dOut, (size_t)M * H);
        return r;
    };

    const Run big = run(MMAX, ids);
    const int P = MMAX * TOPK;

    // 1. Input rotation.
    check_fwht("x", x, big.xr, sH, MMAX, H);

    // 2. Up + relu^2 against the double reference on the GPU's rotated input; pad columns exactly zero.
    //    act is [P, Ip] in pair order (the grouped path's sorted rows are mapped back by InvPerm).
    auto check_up = [&](const std::vector<uint16_t>& act, const std::vector<uint16_t>& xrv, const char* tag) {
            int bad = 0, exact = 0, pad_bad = 0, zeros = 0;
            double worst = 0.0;
            for (int p = 0; p < P; ++p) {
                const int e = ids[(size_t)p], m = p / TOPK;
                std::vector<double> xr(H);
                for (int k = 0; k < H; ++k) xr[(size_t)k] = bf2f(xrv[(size_t)m * H + k]);
                for (int n = 0; n < I; ++n) {
                    double t = 0.0, l1 = 0.0;
                    for (int k = 0; k < H; ++k) {
                        const double v = xr[(size_t)k] * up.code(e, k, n);
                        t += v; l1 += std::fabs(v);
                    }
                    const double dd = up.d[(size_t)e * I + n];
                    const double r = t * dd, tau = kTol * l1 * std::fabs(dd);
                    auto f = [](double v) { const double a = v > 0.0 ? v : 0.0; return a * a; };
                    const float got = bf2f(act[(size_t)p * Ip + n]);
                    exact += got == bfd(f(r));
                    zeros += got == 0.0f;
                    bad += !bf16_in(got, f(r - tau), f(r + tau));  // relu^2 is nondecreasing
                    if (r != 0.0) worst = std::max(worst, std::fabs(f(r) - got) / std::max(f(r), 1e-30));
                }
                for (int n = I; n < Ip; ++n) pad_bad += act[(size_t)p * Ip + n] != 0;
            }
            CHECK(bad == 0, "%s up relu2: %d of %d outputs outside the 1e-5 interval", tag, bad, P * I);
            CHECK(pad_bad == 0, "%s up relu2: %d pad outputs are not zero", tag, pad_bad);
            std::printf("  %s up relu2 P=%d I=%d: %d/%d equal bf16(double ref), %d relu zeros, %d outside tolerance, pad ok=%d\n",
                        tag, P, I, exact, P * I, zeros, bad, pad_bad == 0);
    };
    check_up(big.act, big.xr, "pair");

    // 3. Activation rotation over the padded width.
    check_fwht("act", big.act, big.actr, sIp, P, Ip);

    // 4. Down + weighted reduce + shared add. Each expert output is rounded to BF16 inside the kernel, so the
    //    reference carries an interval per expert term and per final sum.
    auto check_down = [&](const std::vector<uint16_t>& actr, const std::vector<uint16_t>& out, const char* tag) {
            int bad = 0, exact = 0;
            for (int m = 0; m < MMAX; ++m) {
                for (int n = 0; n < H; ++n) {
                    double lo = 0.0, hi = 0.0, mid = 0.0, l1s = 0.0;
                    for (int k = 0; k < TOPK; ++k) {
                        const int p = m * TOPK + k, e = ids[(size_t)p];
                        double t = 0.0, l1 = 0.0;
                        for (int kk = 0; kk < Ip; ++kk) {
                            const double v = (double)bf2f(actr[(size_t)p * Ip + kk]) * dn.code(e, kk, n);
                            t += v; l1 += std::fabs(v);
                        }
                        const double dd = dn.d[(size_t)e * H + n], r = t * dd, tau = kTol * l1 * std::fabs(dd);
                        const double a = bfd(r - tau), b = bfd(r + tau), w = wts[(size_t)p];
                        lo += std::min(a, b) * w; hi += std::max(a, b) * w; mid += bfd(r) * w;
                        l1s += std::max(std::fabs(a), std::fabs(b)) * w;
                    }
                    const double s = bf2f(sh[(size_t)m * H + n]);
                    l1s += std::fabs(s);
                    const double tau = kTol * l1s;
                    const float got = bf2f(out[(size_t)m * H + n]);
                    exact += got == bfd(mid + s);
                    bad += !bf16_in(got, lo + s - tau, hi + s + tau);
                }
            }
            CHECK(bad == 0, "%s down reduce: %d of %d outputs outside the 1e-5 interval", tag, bad, MMAX * H);
            std::printf("  %s down+reduce+shared M=%d N=%d: %d/%d equal bf16(double ref), %d outside tolerance\n", tag, MMAX, H, exact,
                        MMAX * H, bad);
    };
    check_down(big.actr, big.out, "pair");

    // 4b. Grouped chain on the same inputs. Stale pad data must not leak: fill the activation buffers first.
    {
        rt.h2d(dAct, std::vector<uint16_t>((size_t)P * Ip, 0x3F80).data(), (size_t)P * Ip * 2);
        rt.sync();
        const Run g = run_grouped(MMAX, ids);
        check_up(g.act, g.xr, "grouped");
        check_fwht("grouped act", g.act, g.actr, sIp, P, Ip);
        check_down(g.actr, g.out, "grouped");
        // Invalid ids contribute exactly zero (same bytes as valid ids with zero router weight).
        std::vector<int> id2(ids.begin(), ids.begin() + 2 * TOPK);
        id2[2] = -1; id2[TOPK + 4] = E;
        const Run gi = run_grouped(2, id2);
        std::vector<float> w2(wts.begin(), wts.begin() + 2 * TOPK);
        w2[2] = 0.0f; w2[TOPK + 4] = 0.0f;
        rt.h2d(dW, w2.data(), w2.size() * 4); rt.sync();
        const Run g0 = run_grouped(2, std::vector<int>(ids.begin(), ids.begin() + 2 * TOPK));
        CHECK(gi.out == g0.out, "grouped: invalid expert ids must contribute exactly zero");
        rt.h2d(dW, wts.data(), wts.size() * 4); rt.sync();
    }

    // 4c. W4A8 prompt chain (INT8 activations): fused_fwht128_actq -> qwen4_moe_gather_i8 -> qwen4_moe_w4a8_dpas_tile256
    //     -> nh_moe_relu2_had128_actq8 -> tile256 -> reduce, over 128-pair tiles.
    {
        auto mod_hf = rt.load_module(kdir, "hf_int4_kernels_decode128");
        ze_kernel_handle_t k_actq = rt.get_kernel(mod_hf, "fused_fwht128_actq");
        ze_kernel_handle_t k_gather = rt.get_kernel(mod, "qwen4_moe_gather_i8");
        ze_kernel_handle_t k_t256 = rt.get_kernel(mod_pf, "qwen4_moe_w4a8_dpas_tile256_bf16");
        ze_kernel_handle_t k_rq = rt.get_kernel(mod, "nh_moe_relu2_had128_actq8");
        ze_kernel_handle_t k_relu2 = rt.get_kernel(rt.load_module(kdir, "xe2_ops"), "nh_relu2_bf16");
        void* none = nullptr;
        void* dXi = d.alloc((size_t)MMAX * H); void* dSx = d.alloc(MMAX * 4);
        void* dGi = d.alloc((size_t)P * H); void* dGs = d.alloc(P * 4);
        void* dUp = d.alloc((size_t)P * I * 2); void* dAi = d.alloc((size_t)P * Ip); void* dAs = d.alloc(P * 4);
        const uint32_t tiles = (uint32_t)(P / 128 + E + 1);
        rt.h2d(dIds, ids.data(), (size_t)P * 4); rt.sync();
        rt.launch(k_hist, 1u, 1u, 1u, 256u, 1u, 1u, dIds, dCnt, E, P);
        rt.launch(k_scat, 1u, 1u, 1u, 256u, 1u, 1u, dIds, dCnt, dTiles, dNT, dPerm, dInv, E, P, 128);
        rt.launch(k_actq, (uint32_t)MMAX, 1u, 1u, 256u, 1u, 1u, dX, dSH, dXi, dSx, H);
        rt.launch(k_gather, (uint32_t)P, 1u, 1u, 16u, 1u, 1u, dXi, dSx, dPerm, dGi, dGs, H, TOPK);
        rt.launch(k_t256, tiles * (uint32_t)((I + 255) / 256), 1u, 1u, 256u, 1u, 1u, dGi, dGs, dWu, dUu, dDu, none, none, dTiles, dNT,
                  dUp, P, I, H, E);
        rt.launch(k_rq, (uint32_t)P, 1u, 1u, 256u, 1u, 1u, dUp, dSIp, dAi, dAs, I, Ip);
        rt.launch(k_t256, tiles * (uint32_t)((H + 255) / 256), 1u, 1u, 256u, 1u, 1u, dAi, dAs, dWd, dUd, dDd, none, none, dTiles, dNT,
                  dY, P, H, Ip, E);
        rt.launch(k_red, (uint32_t)((H + 1023) / 1024), (uint32_t)MMAX, 1u, 128u, 1u, 1u, dY, dInv, dIds, dW, dSh, dOnes, dOut,
                  H, TOPK, E);
        const auto xi = d.down<int8_t>(dXi, (size_t)MMAX * H);
        const auto sx = d.down<float>(dSx, MMAX), as = d.down<float>(dAs, P);
        const auto upo = d.down<uint16_t>(dUp, (size_t)P * I), yo = d.down<uint16_t>(dY, (size_t)P * H), out = d.down<uint16_t>(dOut, (size_t)MMAX * H);
        const auto ai = d.down<int8_t>(dAi, (size_t)P * Ip);
        const auto inv = d.down<int>(dInv, (size_t)P);
        // Integer reference: the dot products are exact int32, so only the two scales and the BF16 rounding remain.
        int bad_up = 0, bad_dn = 0;
        for (int p = 0; p < P; ++p) {
            const int e = ids[(size_t)p], q = inv[(size_t)p], m = p / TOPK;
            for (int n = 0; n < I; ++n) {
                int64_t t = 0;
                for (int k = 0; k < H; ++k) t += (int64_t)xi[(size_t)m * H + k] * up.code(e, k, n);
                const double r = (double)t * sx[(size_t)m] * up.d[(size_t)e * I + n], tau = 1e-6 * std::fabs(r);
                bad_up += !bf16_in(bf2f(upo[(size_t)q * I + n]), r - tau, r + tau);
            }
            for (int n = 0; n < H; ++n) {
                int64_t t = 0;
                for (int k = 0; k < Ip; ++k) t += (int64_t)ai[(size_t)q * Ip + k] * dn.code(e, k, n);
                const double r = (double)t * as[(size_t)q] * dn.d[(size_t)e * H + n], tau = 1e-6 * std::fabs(r);
                bad_dn += !bf16_in(bf2f(yo[(size_t)q * H + n]), r - tau, r + tau);
            }
        }
        CHECK(bad_up == 0, "w4a8 up: %d of %d outputs differ from the integer reference", bad_up, P * I);
        CHECK(bad_dn == 0, "w4a8 down: %d of %d outputs differ from the integer reference", bad_dn, P * H);
        // relu2 + pad + rotation + quantization: same bytes as nh_relu2_bf16 on host-padded rows -> fused_fwht128_actq.
        std::vector<uint16_t> padded((size_t)P * Ip, 0);
        for (int p = 0; p < P; ++p) std::copy_n(upo.begin() + (size_t)p * I, I, padded.begin() + (size_t)p * Ip);
        void* dPad = d.up(padded); void* dRl = d.alloc((size_t)P * Ip * 2); void* dAi2 = d.alloc((size_t)P * Ip); void* dAs2 = d.alloc(P * 4);
        rt.launch(k_relu2, (uint32_t)((Ip + 255) / 256), (uint32_t)P, 1u, 256u, 1u, 1u, dPad, dRl, Ip);
        rt.launch(k_actq, (uint32_t)P, 1u, 1u, 256u, 1u, 1u, dRl, dSIp, dAi2, dAs2, Ip);
        CHECK(ai == d.down<int8_t>(dAi2, (size_t)P * Ip) && as == d.down<float>(dAs2, P), "relu2 actq differs from the two-kernel chain");
        double se = 0.0, sr = 0.0;
        for (size_t i = 0; i < out.size(); ++i) { const double a = bf2f(out[i]), b = bf2f(big.out[i]); se += (a - b) * (a - b); sr += b * b; }
        const double rel = std::sqrt(se / sr);
        CHECK(rel > 0.0 && rel < 0.02, "w4a8 chain rel_l2 %.5f vs the BF16 chain", rel);
        std::printf("  w4a8 chain P=%d: up/down equal the integer reference, rel_l2 %.5f vs the BF16 chain\n", P, rel);
    }

    // 5. Exact-row rule: every M in 1..16 reproduces the first M rows of the M = 16 batch bit for bit.
    for (int M : {1, 2, 3, 4, 5, 7, 8, 9, 15}) {
        const Run r = run(M, std::vector<int>(ids.begin(), ids.begin() + (size_t)M * TOPK));
        const bool same = std::equal(r.out.begin(), r.out.end(), big.out.begin()) &&
                          std::equal(r.act.begin(), r.act.end(), big.act.begin());
        CHECK(same, "M=%d rows differ from the same rows of the M=16 batch", M);
    }
    std::printf("  M in {1,2,3,4,5,7,8,9,15}: rows bit-identical to the M=16 batch\n");

    // 6. An invalid expert id (-1, E) writes a zero activation row and contributes nothing to the reduce.
    {
        std::vector<int> id2(ids.begin(), ids.begin() + TOPK);
        id2[2] = -1; id2[4] = E;
        const Run r = run(1, id2);
        bool zero = true;
        for (int k : {2, 4}) for (int n = 0; n < Ip; ++n) zero &= r.act[(size_t)k * Ip + n] == 0;
        CHECK(zero, "invalid expert ids must write zero activation rows");
        // Rerun with those two router weights at zero and valid ids: the reduce must give the same bytes.
        std::vector<float> w2(wts.begin(), wts.begin() + TOPK);
        w2[2] = 0.0f; w2[4] = 0.0f;
        rt.h2d(dW, w2.data(), TOPK * 4); rt.sync();
        const Run r0 = run(1, std::vector<int>(ids.begin(), ids.begin() + TOPK));
        CHECK(r.out == r0.out, "invalid expert ids must contribute exactly zero");
        rt.h2d(dW, wts.data(), wts.size() * 4); rt.sync();
    }

    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass + g_fail, g_fail);
    return g_fail ? 1 : 0;
}
