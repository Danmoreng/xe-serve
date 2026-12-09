// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU kernel conformance test for the Qwen4 lm_head LoRA delta (--lora with an lm_head pair, issue #82).
// No model weights. Runs the shipped kernels with the launch shapes Qwen4Engine::launch_lora_lm_head_delta uses:
//   q4_lora_a_proj_bf16_f32  ->  q4_lora_lmhead_add_f32  ->  argmax_f32_stage1 + argmax_reduce_stage2
// and checks them against the CPU oracle in src/qwen4_lora.hpp:
//   1. add kernel, fed the CPU's t = A @ h:  bit-identical FP32 logits (same FMA order, FP_CONTRACT OFF)
//   2. A-projection + add, end to end:       within 1e-5 relative of a double-precision oracle (the A kernel
//                                            reduces 16 lane partial sums, so it is not bit-equal to a serial sum)
//   3. B = 0 and scale = 0:                  logits unchanged, bit for bit
//   4. argmax recompute on corrected logits: equals the CPU argmax (first maximal index)
//   5. rows beyond the group of 8 and a vocab that is not a multiple of 256 (tails)
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o /tmp/test_qwen4_lora_lmhead_gpu tests/test_qwen4_lora_lmhead_gpu.cpp src/l0_runtime.cpp src/safetensors.cpp -lze_loader -lpthread
//   flock /tmp/xe-gpu1.lock /tmp/test_qwen4_lora_lmhead_gpu <kernel_dir> [device_idx=1]
#include "../src/l0_runtime.hpp"
#include "../src/qwen4_lora.hpp"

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
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) { ++g_pass; }                                                \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

struct Dev {
    L0Runtime& rt;
    template <typename T> void* up(const std::vector<T>& v) {
        void* p = rt.alloc_device(std::max<size_t>(v.size() * sizeof(T), 64), 64);
        rt.h2d(p, v.data(), v.size() * sizeof(T));
        rt.sync();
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

struct Case { int M, H, R, V; };

static void run_case(Dev& d, ze_kernel_handle_t k_a, ze_kernel_handle_t k_add, ze_kernel_handle_t k_s1, ze_kernel_handle_t k_s2,
                     const Case& c, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const float scale = 0.8125f;
    std::vector<uint16_t> h((size_t)c.M * c.H);
    std::vector<float> A((size_t)c.R * c.H), B((size_t)c.V * c.R), logits0((size_t)c.M * c.V);
    for (auto& v : h) v = qwen4_lora_f32_to_bf16(dist(rng));
    for (auto& v : A) v = dist(rng) * 0.05f;
    for (auto& v : B) v = dist(rng) * 0.5f;
    for (auto& v : logits0) v = dist(rng) * 20.0f;
    const std::vector<float> bt = qwen4_lora_transpose_b(B, c.V, c.R);

    std::vector<float> want = logits0;
    qwen4_lora_reference_logits(want.data(), h.data(), A.data(), B.data(), nullptr, c.M, c.H, c.R, c.V, scale);

    void* d_h = d.up(h);
    void* d_A = d.up(A);
    void* d_bt = d.up(bt);
    void* d_t = d.alloc((size_t)c.M * 64 * sizeof(float));
    void* d_logits = d.alloc((size_t)c.M * c.V * sizeof(float));
    const int max_wg = std::max(128, (c.V + 7) / 8); // the engine's d_wg_max_* row capacity
    void* d_wv = d.alloc((size_t)c.M * max_wg * sizeof(float));
    void* d_wi = d.alloc((size_t)c.M * max_wg * sizeof(int));
    void* d_tok = d.alloc((size_t)c.M * sizeof(int));

    // 1. add kernel alone, fed the CPU's t: bit-identical.
    std::vector<float> t((size_t)c.M * c.R);
    for (int m = 0; m < c.M; ++m) {
        for (int r = 0; r < c.R; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < c.H; ++k) acc = std::fma(qwen4_lora_bf16_to_f32(h[(size_t)m * c.H + k]), A[(size_t)r * c.H + k], acc);
            t[(size_t)m * c.R + r] = acc;
        }
    }
    d.rt.h2d(d_t, t.data(), t.size() * sizeof(float));
    d.rt.h2d(d_logits, logits0.data(), logits0.size() * sizeof(float));
    d.rt.sync();
    d.rt.launch(k_add, (uint32_t)((c.V + 255) / 256), (uint32_t)((c.M + 7) / 8), 1, 256, 1, 1, d_logits, d_bt, d_t, c.M, c.V, c.R, scale);
    d.rt.sync();
    auto got1 = d.down<float>(d_logits, logits0.size());
    CHECK(std::memcmp(got1.data(), want.data(), want.size() * sizeof(float)) == 0,
          "add kernel not bit-identical (M=%d R=%d V=%d)", c.M, c.R, c.V);

    // 2. A-projection + add on the device, vs a double oracle.
    d.rt.h2d(d_logits, logits0.data(), logits0.size() * sizeof(float));
    d.rt.sync();
    d.rt.launch(k_a, (uint32_t)c.R, (uint32_t)c.M, 1, 16, 1, 1, d_h, d_A, d_t, c.M, c.H, c.R);
    d.rt.launch(k_add, (uint32_t)((c.V + 255) / 256), (uint32_t)((c.M + 7) / 8), 1, 256, 1, 1, d_logits, d_bt, d_t, c.M, c.V, c.R, scale);
    d.rt.sync();
    auto got2 = d.down<float>(d_logits, logits0.size());
    double worst = 0.0;
    for (int m = 0; m < c.M; ++m) {
        std::vector<double> td((size_t)c.R, 0.0);
        for (int r = 0; r < c.R; ++r)
            for (int k = 0; k < c.H; ++k) td[(size_t)r] += (double)qwen4_lora_bf16_to_f32(h[(size_t)m * c.H + k]) * (double)A[(size_t)r * c.H + k];
        for (int n = 0; n < c.V; ++n) {
            double acc = 0.0;
            for (int r = 0; r < c.R; ++r) acc += (double)B[(size_t)n * c.R + r] * td[(size_t)r];
            const double w = (double)logits0[(size_t)m * c.V + n] + (double)scale * acc;
            worst = std::max(worst, std::fabs((double)got2[(size_t)m * c.V + n] - w) / (1.0 + std::fabs(w)));
        }
    }
    CHECK(worst < 1e-5, "end-to-end relative error %.3g (M=%d R=%d V=%d)", worst, c.M, c.R, c.V);
    std::printf("  M=%2d H=%d R=%2d V=%6d: add bit-exact vs CPU; end-to-end max rel err %.3g\n", c.M, c.H, c.R, c.V, worst);

    // 4. argmax recompute on the corrected logits equals the CPU argmax (first maximal index).
    // argmax_f32_stage1 scans 1024 logits per workgroup: the grid is ceil(V / 1024), as in the engine.
    const int argmax_wg = (c.V + 1023) / 1024;
    d.rt.launch(k_s1, (uint32_t)argmax_wg, (uint32_t)c.M, 1, 256, 1, 1, d_logits, d_wv, d_wi, c.V, argmax_wg);
    d.rt.launch(k_s2, (uint32_t)c.M, 1, 1, 256, 1, 1, d_wv, d_wi, d_tok, argmax_wg);
    d.rt.sync();
    auto toks = d.down<int>(d_tok, (size_t)c.M);
    for (int m = 0; m < c.M; ++m) {
        int best = 0;
        for (int n = 1; n < c.V; ++n) if (got2[(size_t)m * c.V + n] > got2[(size_t)m * c.V + best]) best = n;
        CHECK(toks[(size_t)m] == best, "argmax row %d: gpu %d cpu %d", m, toks[(size_t)m], best);
    }

    // 3. B = 0 and scale = 0 leave the logits bit-identical.
    std::vector<float> zbt((size_t)c.R * c.V, 0.0f);
    void* d_zbt = d.up(zbt);
    d.rt.h2d(d_logits, logits0.data(), logits0.size() * sizeof(float));
    d.rt.sync();
    d.rt.launch(k_add, (uint32_t)((c.V + 255) / 256), (uint32_t)((c.M + 7) / 8), 1, 256, 1, 1, d_logits, d_zbt, d_t, c.M, c.V, c.R, scale);
    d.rt.sync();
    auto z1 = d.down<float>(d_logits, logits0.size());
    CHECK(std::memcmp(z1.data(), logits0.data(), logits0.size() * sizeof(float)) == 0, "B=0 changed logits");
    d.rt.h2d(d_logits, logits0.data(), logits0.size() * sizeof(float));
    d.rt.sync();
    d.rt.launch(k_add, (uint32_t)((c.V + 255) / 256), (uint32_t)((c.M + 7) / 8), 1, 256, 1, 1, d_logits, d_bt, d_t, c.M, c.V, c.R, 0.0f);
    d.rt.sync();
    auto z2 = d.down<float>(d_logits, logits0.size());
    CHECK(std::memcmp(z2.data(), logits0.data(), logits0.size() * sizeof(float)) == 0, "scale=0 changed logits");
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=1]\n", argv[0]); return 2; }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 1;
    L0Runtime rt(dev);
    Dev d{rt};
    auto ops = rt.load_module(kdir, "qwen4_ops");
    auto xe2ops = rt.load_module(kdir, "xe2_ops");
    auto k_a = rt.get_kernel(ops, "q4_lora_a_proj_bf16_f32");
    auto k_add = rt.get_kernel(ops, "q4_lora_lmhead_add_f32");
    auto k_s1 = rt.get_kernel(xe2ops, "argmax_f32_stage1");
    auto k_s2 = rt.get_kernel(xe2ops, "argmax_reduce_stage2");
    std::printf("device %d ok; kernels from %s\n", dev, kdir.c_str());

    const Case cases[] = {
        {1, 2048, 37, 248320},   // Multilingual Fix adapter geometry, decode row
        {2, 2048, 37, 248320},
        {8, 2048, 37, 248320},   // full 8-row group
        {9, 2048, 37, 248320},   // second group, 1 row
        {17, 2048, 37, 248320},
        {32, 2048, 37, 248320},  // max decode batch
        {1, 2048, 64, 248320},   // max rank
        {3, 2048, 1, 248320},    // min rank
        {5, 2048, 37, 100003},   // vocab not a multiple of 256 or of 1024
        {9, 128, 4, 513},
    };
    uint32_t seed = 820;
    for (const Case& c : cases) run_case(d, k_a, k_add, k_s1, k_s2, c, seed++);

    std::printf("%s: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
