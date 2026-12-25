// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Compare the BF16 stores of exl3_pair_dec_b8 from two kernel packs on the same GPU.
// g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_exl3_b8_h8_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o test_exl3_b8_h8_gpu
// ./test_exl3_b8_h8_gpu <baseline_kernel_dir> <candidate_kernel_dir> [device_idx=0]

#include "../src/exl3_dense_dec_sk.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <vector>

using namespace xe2;

template <typename T>
static T* upload(L0Runtime& rt, const std::vector<T>& data) {
    const size_t bytes = data.size() * sizeof(T);
    auto* dev = static_cast<T*>(rt.alloc_device(bytes));
    rt.h2d(dev, data.data(), bytes);
    rt.sync();
    return dev;
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4 || std::filesystem::equivalent(argv[1], argv[2])) {
        std::fprintf(stderr, "Usage: %s <baseline_kernel_dir> <candidate_kernel_dir> [device_idx]\n", argv[0]);
        return 2;
    }
    L0Runtime rt(argc == 4 ? std::atoi(argv[3]) : 0);
    const auto load = [&](const char* dir) {
        auto mod = rt.load_module(dir, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
        return rt.get_kernel(mod, "exl3_pair_dec_b8");
    };
    const auto baseline = load(argv[1]);
    const auto candidate = load(argv[2]);

    // The launcher requires full 128-column tiles. Exercise partial M tiles, uneven
    // K splits, unequal projection widths and all four Muse b8 projection shapes.
    struct Shape { int K, n0, n1, n2; };
    const Shape shapes[] = {
        {128, 128, 256, 384}, {640, 384, 128, 256},
        {6656, 4096, 4096, 0}, {4096, 6656, 0, 0},
        {6656, 19968, 19968, 0}, {19968, 6656, 0, 0},
    };
    constexpr size_t guard = 128;
    size_t checks = 0, compared = 0;
    for (unsigned seed : {1u, 460u, 2026u}) {
        std::mt19937 rng(seed);
        for (auto [K, n0, n1, n2] : shapes) {
            const int N = n0 + n1 + n2;
            const int projections = 1 + (n1 != 0) + (n2 != 0);
            std::vector<uint32_t> weights(size_t(K) * N / 8);  // eight 4-bit codes per word
            std::vector<uint16_t> activations(16 * projections * K), scales(N);
            std::vector<float> sums(16 * projections * kExl3AsumPartStride);
            for (auto& w : weights) w = rng();
            for (auto& x : activations) x = exl3_f32_to_f16_rtne((int(rng() % 2001) - 1000) * 1e-5f);
            for (auto& x : scales) x = exl3_f32_to_f16_rtne((int(rng() % 2001) - 1000) * 1e-3f);
            for (auto& x : sums) x = (int(rng() % 2001) - 1000) * 1e-4f;
            // FP16 signed zeros, subnormals, infinities and a quiet NaN in the final scale.
            const uint16_t special[] = {0, 0x8000, 1, 0x8001, 0x7c00, 0xfc00, 0x7e00};
            std::copy_n(special, 7, scales.begin());

            auto* w = upload(rt, weights);
            auto* a = upload(rt, activations);
            auto* svh = upload(rt, scales);
            auto* asum = upload(rt, sums);
            const int off1 = n1 ? n0 : 0;
            const int off2 = n2 ? n0 + n1 : 0;
            const size_t capacity = 16 * N + 2 * guard;
            auto* buffer = static_cast<uint16_t*>(rt.alloc_device(capacity * sizeof(uint16_t)));
            auto* out = buffer + guard;
            for (int M = 1; M <= 16; ++M) {
                for (int h = 0; h <= 1; ++h) {
                    for (int cat = 0; cat <= (n1 != 0); ++cat) {
                        const int stride = cat ? 1 : M;
                        const auto run = [&](ze_kernel_handle_t kernel, uint16_t sentinel) {
                            std::vector<uint16_t> host(capacity, sentinel);
                            rt.h2d(buffer, host.data(), capacity * sizeof(uint16_t));
                            rt.sync();
                            rt.launch(kernel, N / 128, 1, 1, 512, 1, 1, a, asum,
                                      w, w + off1 * K / 8, w + off2 * K / 8,
                                      svh, svh + off1, svh + off2,
                                      out, out + off1 * stride, out + off2 * stride,
                                      M, n0, n1, n2, K, h, cat, exl3_rot_asum_n_part(K));
                            rt.d2h(host.data(), buffer, capacity * sizeof(uint16_t));
                            rt.sync();
                            return host;
                        };
                        // Different fills expose missed stores even if both kernels miss the same index.
                        const auto ref = run(baseline, 0xdead);
                        const auto got = run(candidate, 0xbabe);
                        const size_t count = size_t(M) * N;
                        for (size_t i = 0; i < capacity; ++i) {
                            const bool live = i >= guard && i < guard + count;
                            if (live ? ref[i] == got[i] : (ref[i] == 0xdead && got[i] == 0xbabe)) continue;
                            std::fprintf(stderr, "FAIL %s seed=%u M=%d K=%d N=%d/%d/%d H=%d cat=%d "
                                         "index=%zu baseline=%04x candidate=%04x\n",
                                         live ? "BF16" : "guard", seed, M, K, n0, n1, n2, h, cat, i,
                                         unsigned(ref[i]), unsigned(got[i]));
                            return 1;
                        }
                        ++checks;
                        compared += count;
                    }
                }
            }
            rt.free_device(buffer);
            rt.free_device(asum);
            rt.free_device(svh);
            rt.free_device(a);
            rt.free_device(w);
        }
    }
    std::printf("[PASS] EXL3 b8 H8: %zu cases, %zu BF16 values identical\n", checks, compared);
}
