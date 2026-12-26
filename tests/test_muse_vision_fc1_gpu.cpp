// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// g++ -std=c++20 -O2 -Isrc tests/test_muse_vision_fc1_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_fc1
// ./check_fc1 <candidate-pack> [device-index] [reference-pack]
//
// Compare the dedicated Muse ViT FC1 kernel with the wide GEMM + separate bias/GELU.
// Include rows smaller than the dispatch threshold to exercise partial XMX tiles.
// 4,096 image tokens at a 2x2 spatial merge correspond to 16,384 patch rows.

#include "l0_runtime.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
constexpr int K = 1536, N = 8960, MaxRows = 16384;
constexpr size_t Guard = size_t(256) * N; // one full workgroup tile of rows on both sides

uint16_t bf16(float x) {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 4) {
        std::fprintf(stderr, "Usage: %s <candidate-pack> [device-index] [reference-pack]\n", argv[0]);
        return 2;
    }
    xe2::L0Runtime rt(argc >= 3 ? std::atoi(argv[2]) : 0);
    const char* wide_opts = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    const char* ref_dir = argc == 4 ? argv[3] : argv[1];
    auto candidate = rt.load_module(argv[1], "muse_glimmer_ops", wide_opts);
    auto reference = argc == 4 ? rt.load_module(ref_dir, "muse_glimmer_ops", wide_opts) : candidate;
    auto lean = rt.load_module(ref_dir, "muse_glimmer_ops_decode128",
                               "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");
    auto gemm = rt.get_kernel(reference, "mg_bf16_gemm_xmx_wide_bf16");
    auto act = rt.get_kernel(lean, "mg_vis_add_bias_act_res_bf16");
    auto fused = rt.get_kernel(candidate, "mg_vis_fc1_gelu_bf16");

    std::vector<uint16_t> x(MaxRows * K), w(N * K), bias(N);
    std::vector<uint16_t> ref(MaxRows * N + 2 * Guard), got(ref.size());
    void* a = rt.alloc_device(x.size() * 2);
    void* b = rt.alloc_device(w.size() * 2);
    void* d = rt.alloc_device(bias.size() * 2);
    auto* storage = static_cast<uint16_t*>(rt.alloc_device(ref.size() * 2));
    auto* y = storage + Guard;
    xe2::L0Runtime::DmaUnwindGuard drain(rt);
    int checks = 0;
    for (unsigned seed : {7u, 42u, 1009u}) {
        std::mt19937 rng(seed);
        auto sample = [&]() { return (int(rng() % 4097u) - 2048) / 2048.0f; };
        for (auto& t : x) t = bf16(sample());
        for (auto& t : w) t = bf16(sample() * 0.0625f);
        for (auto& t : bias) t = bf16(sample() * 2.0f);
        // Zero, isolated impulses, and exact cancellation across separate DPAS K-tiles.
        std::fill_n(x.begin(), 3 * K, uint16_t(0));
        x[K + 15] = bf16(1.0f);
        x[2 * K] = bf16(1.0f);
        x[2 * K + K - 1] = bf16(-1.0f);
        for (int i = 0; i < N; ++i) w[i * K + K - 1] = w[i * K];
        rt.h2d(a, x.data(), x.size() * 2);
        rt.h2d(b, w.data(), w.size() * 2);
        rt.h2d(d, bias.data(), bias.size() * 2);
        rt.sync();
        for (int rows : {1, 2, 4, 8, 16, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1024, 4096, 8192, 16383, 16384}) {
            const size_t count = size_t(rows) * N + 2 * Guard;
            const auto gy = static_cast<uint32_t>((rows + 255) / 256);
            auto run = [&](bool fuse, std::vector<uint16_t>& data, uint16_t sentinel) {
                std::fill_n(data.begin(), count, sentinel);
                rt.h2d(storage, data.data(), count * 2);
                rt.sync();
                if (fuse) {
                    rt.launch(fused, N / 128, gy, 1, 512, 1, 1, a, b, d, y, rows);
                } else {
                    rt.launch(gemm, N / 128, gy, 1, 512, 1, 1, a, b, y, rows, K, N);
                    rt.launch(act, N / 128, rows, 1, 128, 1, 1, y, d, y, y, rows, N, 1, 1);
                }
                rt.d2h(data.data(), storage, count * 2);
                rt.sync();
                return std::all_of(data.begin(), data.begin() + Guard, [=](uint16_t v) { return v == sentinel; }) &&
                       std::all_of(data.begin() + count - Guard, data.begin() + count, [=](uint16_t v) { return v == sentinel; });
            };
            const bool guards_ok = run(false, ref, 0xdead) && run(true, got, 0xbabe);
            auto diff = std::mismatch(ref.begin() + Guard, ref.begin() + count - Guard, got.begin() + Guard);
            if (!guards_ok || diff.first != ref.begin() + count - Guard) {
                std::fprintf(stderr, "FAIL seed=%u M=%d guards=%s index=%zu reference=%04x fused=%04x\n",
                             seed, rows, guards_ok ? "clean" : "dirty",
                             size_t(diff.first - (ref.begin() + Guard)), unsigned(*diff.first), unsigned(*diff.second));
                return 1;
            }
            ++checks;
        }
    }
    rt.free_device(storage, ref.size() * 2);
    rt.free_device(d, bias.size() * 2);
    rt.free_device(b, w.size() * 2);
    rt.free_device(a, x.size() * 2);
    std::printf("PASS Muse BF16 vision FC1: %d comparisons, ndiff=0, head and tail guards clean\n", checks);
    return 0;
}
