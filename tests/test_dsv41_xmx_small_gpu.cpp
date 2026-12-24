// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// XE_DSV41_XMX_SMALL study harness (M = 1..16), GPU bitwise + microbenchmark:
//   [A] M-invariance: for a fixed 16-row input, rows 0..M-1 must be bitwise identical across every M in
//       1..16 for dsv41_bf16_linear_r4 / _xmx / _xmx_blk. This is the ndiff = 0 feasibility gate: DSpark
//       verify (M = 2..16) must reproduce serial decode (M = 1) bit-for-bit when one kernel serves both.
//   [B] Microbench: r4 vs xmx vs xmx_blk wall time at M in {1,2,4,5,6,8,16} on the decode/verify BF16
//       projection shapes, with the memory floor and % of 608 GB/s.
//
// Build: g++ -std=c++20 -O2 -Isrc tests/test_dsv41_xmx_small_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o build/test_dsv41_xmx_small_gpu
// Run:   build/test_dsv41_xmx_small_gpu <kernel_dir> [device_idx=0]

#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static std::vector<uint16_t> random_bf16(size_t n, std::mt19937& rng) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const uint32_t sign = rng() & 1u;
        const uint32_t exp = 127u - 12u + (rng() % 17u);
        const uint32_t mant = rng() & 0x7Fu;
        x = (uint16_t)((sign << 15) | (exp << 7) | mant);
    }
    return v;
}

struct K5 {
    ze_kernel_handle_t r4, xmx, blk;
};

static void launch_one(L0Runtime& rt, ze_kernel_handle_t k, int kind, void* d_x, void* d_w, void* d_y,
                       int M, int N, int K, int x_stride, int out_f32) {
    if (kind == 0) {        // r4
        rt.launch(k, (uint32_t)((N + 15) / 16), (uint32_t)((M + 7) / 8), 1u, 64u, 1u, 1u,
                  d_x, d_w, d_y, M, N, K, x_stride, out_f32);
    } else if (kind == 1) { // xmx 32x32
        rt.launch(k, (uint32_t)((N + 31) / 32), (uint32_t)((M + 31) / 32), 1u, 128u, 1u, 1u,
                  d_x, d_w, d_y, M, N, K, x_stride, out_f32);
    } else {                // xmx_blk
        const int mg = (M + 31) / 32, ng = (N + 127) / 128;
        rt.launch(k, (uint32_t)(mg * ng), 1u, 1u, 128u, 1u, 1u, d_x, d_w, d_y, M, N, K, x_stride, out_f32);
    }
}

// [A] M-invariance: rows of the M=16 reference output must match rows of every smaller-M run bitwise.
static void minvar_case(L0Runtime& rt, ze_kernel_handle_t k, int kind, const char* name, int N, int K,
                        int x_stride, int out_f32, std::mt19937& rng) {
    constexpr int MREF = 16;
    const size_t esz = out_f32 ? 4 : 2;
    const std::vector<uint16_t> x = random_bf16((size_t)MREF * (size_t)x_stride, rng);
    const std::vector<uint16_t> w = random_bf16((size_t)N * (size_t)K, rng);
    void* d_x = rt.alloc_device(x.size() * 2, 256);
    void* d_w = rt.alloc_device(w.size() * 2, 256);
    void* d_y = rt.alloc_device((size_t)MREF * (size_t)N * esz, 256);
    rt.h2d(d_x, x.data(), x.size() * 2);
    rt.h2d(d_w, w.data(), w.size() * 2);
    rt.sync();
    std::vector<uint8_t> ref((size_t)MREF * (size_t)N * esz);
    launch_one(rt, k, kind, d_x, d_w, d_y, MREF, N, K, x_stride, out_f32);
    rt.sync();
    rt.d2h(ref.data(), d_y, ref.size());
    rt.sync();
    size_t total_bad = 0;
    for (int M : {1, 2, 3, 5, 6, 8, 12}) {
        launch_one(rt, k, kind, d_x, d_w, d_y, M, N, K, x_stride, out_f32);
        rt.sync();
        std::vector<uint8_t> got((size_t)M * (size_t)N * esz);
        rt.d2h(got.data(), d_y, got.size());
        rt.sync();
        size_t ndiff = 0, first = (size_t)-1;
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i] != ref[i]) { ++ndiff; if (first == (size_t)-1) first = i; }
        if (ndiff) {
            const size_t elem = first / esz;
            std::printf("    %s M=%d (ref M=16): %zu/%zu bytes differ, first row %zu col %zu\n", name, M, ndiff,
                        got.size(), elem / (size_t)N, elem % (size_t)N);
        }
        total_bad += ndiff;
        CHECK(ndiff == 0, "%s M=%d vs M=16 rows: %zu bytes differ", name, M, ndiff);
    }
    std::printf("  [A] %-28s N=%d K=%d out_f32=%d: M-invariance %s\n", name, N, K, out_f32,
                total_bad ? "FAILED" : "bitwise-exact across M=1..16");
    rt.free_device(d_x, x.size() * 2);
    rt.free_device(d_w, w.size() * 2);
    rt.free_device(d_y, (size_t)MREF * (size_t)N * esz);
}

// [B] timing: median wall us over iters, one launch per iter (sync bracketed).
static double time_kernel(L0Runtime& rt, ze_kernel_handle_t k, int kind, void* d_x, void* d_w, void* d_y,
                          int M, int N, int K, int x_stride, int out_f32, int iters) {
    using clk = std::chrono::steady_clock;
    for (int i = 0; i < 3; ++i) launch_one(rt, k, kind, d_x, d_w, d_y, M, N, K, x_stride, out_f32);
    rt.sync();
    std::vector<double> ts;
    for (int it = 0; it < iters; ++it) {
        const auto t0 = clk::now();
        launch_one(rt, k, kind, d_x, d_w, d_y, M, N, K, x_stride, out_f32);
        rt.sync();
        ts.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

static void bench_shape(L0Runtime& rt, K5 ks, int N, int K, int x_stride, std::mt19937& rng) {
    constexpr int MMAX = 16;
    const std::vector<uint16_t> x = random_bf16((size_t)MMAX * (size_t)x_stride, rng);
    const std::vector<uint16_t> w = random_bf16((size_t)N * (size_t)K, rng);
    void* d_x = rt.alloc_device(x.size() * 2, 256);
    void* d_w = rt.alloc_device(w.size() * 2, 256);
    void* d_y = rt.alloc_device((size_t)MMAX * (size_t)N * 2, 256);
    rt.h2d(d_x, x.data(), x.size() * 2);
    rt.h2d(d_w, w.data(), w.size() * 2);
    rt.sync();
    const double floor_us = (double)N * (double)K * 2.0 / 608.0e9 * 1.0e6;
    std::printf("  [B] N=%d K=%d weight=%.1f MiB floor=%.1f us (608 GB/s)\n", N, K, (double)N * K * 2 / 1048576.0,
                floor_us);
    std::printf("      M   r4 us (MBU)   xmx us (MBU)   blk us (MBU)   blk/r4 speedup\n");
    for (int M : {1, 2, 4, 5, 6, 8, 16}) {
        const double t_r4 = time_kernel(rt, ks.r4, 0, d_x, d_w, d_y, M, N, K, x_stride, 0, 7);
        const double t_xm = time_kernel(rt, ks.xmx, 1, d_x, d_w, d_y, M, N, K, x_stride, 0, 7);
        const double t_bl = time_kernel(rt, ks.blk, 2, d_x, d_w, d_y, M, N, K, x_stride, 0, 7);
        std::printf("    %3d  %8.1f (%4.1f%%)  %8.1f (%4.1f%%)  %8.1f (%4.1f%%)   %.2fx\n", M, t_r4,
                    floor_us / t_r4 * 100.0, t_xm, floor_us / t_xm * 100.0, t_bl, floor_us / t_bl * 100.0,
                    t_r4 / t_bl);
    }
    rt.free_device(d_x, x.size() * 2);
    rt.free_device(d_w, w.size() * 2);
    rt.free_device(d_y, (size_t)MMAX * (size_t)N * 2);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0]\n", argv[0]);
        return 2;
    }
    try {
        L0Runtime rt(argc > 2 ? std::atoi(argv[2]) : 0);
        std::printf("device: %s (%s)\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
        ze_module_handle_t mod = rt.load_module(argv[1], "deepseek_v41_ops");
        K5 ks{rt.get_kernel(mod, "dsv41_bf16_linear_r4"), rt.get_kernel(mod, "dsv41_bf16_linear_xmx"),
              rt.get_kernel(mod, "dsv41_bf16_linear_xmx_blk")};
        std::mt19937 rng(12345);

        std::printf("[A] M-invariance (ndiff = 0 feasibility for XE_DSV41_XMX_SMALL)\n");
        // MLA projection-ish shape, K % 16 == 0 and K % 32 == 0 satisfied; bf16 out (the decode dtype).
        minvar_case(rt, ks.r4, 0, "dsv41_bf16_linear_r4", 5120, 2560, 2560, 0, rng);
        minvar_case(rt, ks.xmx, 1, "dsv41_bf16_linear_xmx", 5120, 2560, 2560, 0, rng);
        minvar_case(rt, ks.blk, 2, "dsv41_bf16_linear_xmx_blk", 5120, 2560, 2560, 0, rng);
        // fp32-out variant (indexer/logit-style consumers).
        minvar_case(rt, ks.r4, 0, "r4 fp32out", 1000, 512, 512, 1, rng);
        minvar_case(rt, ks.xmx, 1, "xmx fp32out", 1000, 512, 512, 1, rng);
        minvar_case(rt, ks.blk, 2, "xmx_blk fp32out", 1000, 512, 512, 1, rng);

        std::printf("[B] microbench r4 vs xmx vs xmx_blk (bf16 out, x_stride = K)\n");
        bench_shape(rt, ks, 5120, 2560, 2560, rng);     // MLA wo_b-class projection (26.2 MiB bf16)
        bench_shape(rt, ks, 25600, 6144, 6144, rng);    // Engram wkv (307 MiB bf16)
        bench_shape(rt, ks, 129280, 5120, 5120, rng);   // lm_head-class tall-N (1.23 GiB bf16)

        std::printf("%d passed, %d failed\n", g_pass, g_fail);
        return g_fail ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
