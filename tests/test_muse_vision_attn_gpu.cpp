// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Muse Glimmer vision attention (D = 96): mg_vis_attn_bf16 and mg_vis_attn_xmx_d96_bf16 against a double-precision CPU
// reference, for one full segment and for windows whose edges are not multiples of 16. With --time: GPU timestamps.
//
// g++ -std=c++20 -O2 -Isrc tests/test_muse_vision_attn_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_muse_vis
// ./check_muse_vis <kernel_directory> [device_index] [--time]

#include "l0_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

namespace {
constexpr int kH = 16, kD = 96;
const float kScale = 1.0f / std::sqrt(96.0f);

uint16_t bf16(float f) { // round to nearest even
    uint32_t b;
    std::memcpy(&b, &f, 4);
    b += 0x7fffu + ((b >> 16) & 1u);
    return (uint16_t)(b >> 16);
}
float from_bf16(uint16_t v) { const uint32_t b = uint32_t(v) << 16; float f; std::memcpy(&f, &b, 4); return f; }
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_directory> [device_index] [--time]\n", argv[0]);
        return 2;
    }
    const bool timing = std::string(argv[argc - 1]) == "--time";
    const int max_n = timing ? 16384 : 700;
    L0Runtime rt(argc > 2 && argv[2][0] != '-' ? std::atoi(argv[2]) : 0);
    auto mod = rt.load_module(argv[1], "muse_glimmer_ops",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    auto mod128 = rt.load_module(argv[1], "muse_glimmer_ops_decode128",
                                 "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");
    auto k_old = rt.get_kernel(mod128, "mg_vis_attn_bf16");
    auto k_new = rt.try_get_kernel(mod, "mg_vis_attn_xmx_d96_bf16");
    if (!k_new) {
        std::printf("SKIP: this kernel pack has no mg_vis_attn_xmx_d96_bf16\n");
        return 77;
    }

    const size_t elems = (size_t)max_n * kH * kD, bytes = elems * 2;
    auto* q = static_cast<uint16_t*>(rt.alloc_device(bytes));
    auto* k = static_cast<uint16_t*>(rt.alloc_device(bytes));
    auto* v = static_cast<uint16_t*>(rt.alloc_device(bytes));
    auto* o = static_cast<uint16_t*>(rt.alloc_device(bytes));
    auto* cu = static_cast<int32_t*>(rt.alloc_device(4096 * 4));
    std::vector<uint16_t> hq(elems), hk(elems), hv(elems), ho(elems);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < elems; ++i) {
        const float sharp = 1.0f + (float)((i / kD) % 5); // from flat to peaked rows
        hq[i] = bf16(nd(rng) * sharp);
        hk[i] = bf16(nd(rng));
        hv[i] = bf16(nd(rng));
    }
    auto up = [&](void* d, const std::vector<uint16_t>& h) {
        for (size_t p = 0; p < h.size(); p += 1 << 22) {
            rt.h2d(static_cast<uint16_t*>(d) + p, h.data() + p, std::min<size_t>(1 << 22, h.size() - p) * 2);
            rt.sync();
        }
    };
    up(q, hq); up(k, hk); up(v, hv);

    auto run = [&](bool xmx, int n, const std::vector<int32_t>& seg) {
        rt.h2d(cu, seg.data(), seg.size() * 4);
        rt.sync();
        rt.launch(xmx ? k_new : k_old, (uint32_t)((n + (xmx ? 127 : 7)) / (xmx ? 128 : 8)), (uint32_t)kH, 1u, 128u, 1u, 1u,
                  q, k, v, cu, o, (int)seg.size() - 1, n, kH, kD, kScale);
        rt.sync();
    };
    auto cuts = [](int n, int w, int first) {
        std::vector<int32_t> s{0};
        for (int p = first; p < n; p += w) if (p > 0) s.push_back(p);
        s.push_back(n);
        return s;
    };

    // Weight GEMM: the wide work-group form against mg_bf16_gemm_xmx_bf16, bit for bit.
    auto g_old = rt.get_kernel(mod, "mg_bf16_gemm_xmx_bf16"), g_new = rt.get_kernel(mod, "mg_bf16_gemm_xmx_wide_bf16");
    int gemm_bad = 0;
    struct Shape { int m, k, n; };
    for (const Shape g : timing ? std::vector<Shape>{{1024, 1536, 8960}, {1024, 8960, 1536}, {16384, 1536, 1536}}
                                : std::vector<Shape>{{1, 1536, 1536}, {33, 96, 96}, {300, 1184, 1536}, {257, 1536, 8960}, {40, 8960, 1536}}) {
        const size_t wb = (size_t)g.n * g.k * 2, ab = (size_t)g.m * g.k * 2, cb = (size_t)g.m * g.n * 2;
        void *w = rt.alloc_device(wb), *a = rt.alloc_device(ab), *c = rt.alloc_device(cb);
        std::vector<uint16_t> hw(wb / 2), ha(ab / 2), c0(cb / 2), c1(cb / 2);
        for (auto& e : hw) e = hk[rng() % 100000];
        for (auto& e : ha) e = hv[rng() % 100000];
        up(w, hw); up(a, ha);
        double ms[2];
        for (int x = 0; x < 2; ++x) {
            rt.memset_zero(c, cb);
            rt.sync();
            for (int r = 0; r < (timing ? 4 : 1); ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                rt.launch(x ? g_new : g_old, (uint32_t)((g.n + (x ? 127 : 63)) / (x ? 128 : 64)),
                          (uint32_t)((g.m + (x ? 255 : 31)) / (x ? 256 : 32)), 1u, x ? 512u : 64u, 1u, 1u, a, w, c, g.m, g.k, g.n);
                rt.sync();
                const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                ms[x] = r ? std::min(ms[x], t) : t;
            }
            rt.d2h((x ? c1 : c0).data(), c, cb);
            rt.sync();
        }
        if (timing) std::printf("GEMM M=%d K=%d N=%d: %.2f -> %.2f ms\n", g.m, g.k, g.n, ms[0], ms[1]);
        if (c0 != c1) { ++gemm_bad; std::printf("FAIL GEMM M=%d K=%d N=%d differs\n", g.m, g.k, g.n); }
        rt.free_device(w, wb); rt.free_device(a, ab); rt.free_device(c, cb);
    }
    if (gemm_bad) return 1;

    if (timing) {
        for (int n : {1024, 4096, 9216, 16384}) {
            for (int full = 1; full >= 0; --full) {
                const auto seg = full ? std::vector<int32_t>{0, n} : cuts(n, 256, 256);
                double ms[2];
                for (int x = 0; x < 2; ++x) {
                    run(x, n, seg);
                    double best = 1e9;
                    for (int r = 0; r < 3; ++r) {
                        const auto t0 = std::chrono::steady_clock::now();
                        run(x, n, seg);
                        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    }
                    ms[x] = best;
                }
                std::printf("N=%5d %-6s scalar %9.2f ms  xmx %8.2f ms  %.1fx\n", n, full ? "full" : "window", ms[0], ms[1], ms[0] / ms[1]);
            }
        }
        return 0;
    }

    int checks = 0, bad = 0;
    double worst[2] = {0, 0};
    struct Case { int n, w, first; };
    for (const Case c : {Case{1, 9999, 0}, {15, 9999, 0}, {16, 9999, 0}, {129, 9999, 0}, {700, 9999, 0}, {700, 256, 256},
                         {700, 64, 64}, {700, 37, 37}, {333, 5, 3}, {512, 100, 60}}) {
        const auto seg = cuts(c.n, c.w, c.first);
        std::vector<double> ref((size_t)c.n * kH * kD, 0.0);
        for (size_t s = 0; s + 1 < seg.size(); ++s) {
            for (int r = seg[s]; r < seg[s + 1]; ++r) {
                for (int h = 0; h < kH; ++h) {
                    std::vector<double> sc((size_t)(seg[s + 1] - seg[s]));
                    double mx = -1e300, sum = 0;
                    const size_t rq = ((size_t)r * kH + h) * kD;
                    for (int t = seg[s]; t < seg[s + 1]; ++t) {
                        double dot = 0;
                        for (int d = 0; d < kD; ++d) dot += (double)from_bf16(hq[rq + d]) * from_bf16(hk[((size_t)t * kH + h) * kD + d]);
                        mx = std::max(mx, sc[(size_t)(t - seg[s])] = dot * kScale);
                    }
                    for (double& x : sc) sum += x = std::exp(x - mx);
                    for (int t = seg[s]; t < seg[s + 1]; ++t) {
                        const double p = sc[(size_t)(t - seg[s])] / sum;
                        for (int d = 0; d < kD; ++d) ref[rq + d] += p * from_bf16(hv[((size_t)t * kH + h) * kD + d]);
                    }
                }
            }
        }
        for (int x = 0; x < 2; ++x) {
            rt.memset_zero(o, bytes);
            run(x, c.n, seg);
            rt.d2h(ho.data(), o, bytes);
            rt.sync();
            double row_worst = 0;
            for (int r = 0; r < c.n * kH; ++r) {
                double e = 0, m = 0;
                for (int d = 0; d < kD; ++d) {
                    const double a = from_bf16(ho[(size_t)r * kD + d]), b = ref[(size_t)r * kD + d];
                    e += (a - b) * (a - b);
                    m += b * b;
                }
                row_worst = std::max(row_worst, std::sqrt(e / m));
            }
            bool clean = true; // nothing written past the last row
            for (size_t i = (size_t)c.n * kH * kD; i < elems; ++i) clean &= ho[i] == 0;
            worst[x] = std::max(worst[x], row_worst);
            ++checks;
            if (!(row_worst < 0.01) || !clean) {
                ++bad;
                std::printf("FAIL %s n=%d window=%d first=%d: worst row error %.3e, tail %s\n", x ? "xmx" : "scalar", c.n, c.w,
                            c.first, row_worst, clean ? "clean" : "dirty");
            }
        }
    }
    std::printf("%d/%d checks passed; worst relative row error: scalar %.2e, xmx %.2e\n", checks - bad, checks, worst[0], worst[1]);
    return bad ? 1 : 0;
}
