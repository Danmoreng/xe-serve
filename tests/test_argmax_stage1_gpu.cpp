// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU conformance test for the greedy argmax launch geometry (argmax_f32_stage1 + argmax_reduce_stage2).
//
// argmax_f32_stage1 covers 1024 logits per work-group with no stride loop, so a row of V logits needs
// argmax_stage1_groups(V) = ceil(V / 1024) groups. The Qwen4 BF16 LM-head path (--bf16-head, M > 8 rows) and the
// full-vocab shadow draft head used to launch 128 groups, which can never select an id >= 131,072 (every Qwen4
// chat special token, including both EOS ids, lives at 248,044+). This test runs the real kernels with the
// engine's group count against a CPU argmax (lowest index wins ties) and needs no model weights:
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_argmax_stage1_gpu.cpp src/l0_runtime.cpp -lze_loader -lpthread -o <scratch>/t
//   flock /tmp/xe-gpuN.lock <scratch>/t <kernel_dir> [device_idx=1]
//
// Negative control: build with -DARGMAX_LEGACY_128 to launch 128 groups like the pre-fix engine; the test must fail.
#include "../src/argmax_geometry.hpp"
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                         \
    do {                                                                                                         \
        if (cond) { ++g_pass; }                                                                                  \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static_assert(argmax_stage1_groups(248320) == 243 && argmax_stage1_groups(1024) == 1 && argmax_stage1_groups(1025) == 2,
              "argmax_stage1_groups is ceil(V / 1024)");

static int cpu_argmax(const float* row, int V) {
    int best = 0;
    for (int i = 1; i < V; ++i) if (row[i] > row[best]) best = i;  // strict >: lowest index wins ties
    return best;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=1]\n", argv[0]); return 2; }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 1;
    L0Runtime rt(dev);
    auto mod = rt.load_module(kdir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    auto k1 = rt.get_kernel(mod, "argmax_f32_stage1");
    auto k2 = rt.get_kernel(mod, "argmax_reduce_stage2");
    std::printf("device %d ok, kernels from %s\n", dev, kdir.c_str());

    constexpr int kRows = 4;
    std::mt19937 rng(20261209);
    for (int V : {65536, 131072, 131073, 200001, 248320, 100003}) {
        // Where the planted maximum of each row goes; ids past 131071 are the ones 128 groups cannot reach.
        const int plant[kRows] = {V - 1, std::min(V - 1, 200000), std::min(V - 1, 131072), std::min(V - 1, 131071)};
        std::vector<float> lg((size_t)kRows * V);
        std::uniform_real_distribution<float> u(-5.f, 5.f);
        for (auto& x : lg) x = u(rng);
        for (int r = 0; r < kRows; ++r) lg[(size_t)r * V + plant[r]] = 9.f;
        // Row 3: tie between id 1023 and 131071 (or V - 1); the lowest id must win.
        lg[(size_t)3 * V + std::min(V - 1, 1023)] = 9.f;

        void* d_lg = rt.alloc_device(lg.size() * sizeof(float), 64);
        rt.h2d(d_lg, lg.data(), lg.size() * sizeof(float));
        rt.sync();
#ifdef ARGMAX_LEGACY_128
        const int groups = 128;
#else
        const int groups = argmax_stage1_groups(V);
#endif
        void* d_val = rt.alloc_device((size_t)kRows * groups * sizeof(float), 64);
        void* d_idx = rt.alloc_device((size_t)kRows * groups * sizeof(int), 64);
        void* d_out = rt.alloc_device(64, 64);
        rt.launch(k1, (uint32_t)groups, (uint32_t)kRows, 1, 256, 1, 1, d_lg, d_val, d_idx, V, groups);
        rt.launch(k2, (uint32_t)kRows, 1, 1, 256, 1, 1, d_val, d_idx, d_out, groups);
        rt.sync();
        int got[kRows] = {};
        rt.d2h(got, d_out, sizeof(got));
        rt.sync();
        for (int r = 0; r < kRows; ++r) {
            const int want = cpu_argmax(lg.data() + (size_t)r * V, V);
            CHECK(got[r] == want, "V=%d groups=%d row %d: gpu argmax %d, cpu argmax %d", V, groups, r, got[r], want);
        }
        std::printf("V=%-7d groups=%-3d rows ok so far: pass=%d fail=%d\n", V, groups, g_pass, g_fail);
        rt.free_device(d_lg, lg.size() * sizeof(float));
        rt.free_device(d_val, (size_t)kRows * groups * sizeof(float));
        rt.free_device(d_idx, (size_t)kRows * groups * sizeof(int));
        rt.free_device(d_out, 64);
    }
    std::printf("%s: pass=%d fail=%d\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
