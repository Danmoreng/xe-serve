// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Compare the raw FP32 Split-K partials before the final reduction can hide a
// serial/verify mismatch by rounding both results to the same BF16 value.
// g++ -std=c++20 -O2 -Isrc tests/test_exl3_pair_sk_rot_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_pair
// ./check_pair <kernel_directory> [device_index]

#include "l0_runtime.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

using namespace xe2;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_directory> [device_index]\n", argv[0]);
        return 2;
    }
    L0Runtime rt(argc > 2 ? std::atoi(argv[2]) : 0);
    auto mod = rt.load_module(argv[1], "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable -DEXL3_DECODE128_ONLY");
    auto kernel = rt.get_kernel(mod, "exl3_pair_sk_rot_b8");

    constexpr int K = 6656, N = 256, max_m = 16, max_sk = 8; // Muse K/V projection
    constexpr uint32_t sentinel = 0x7fc0dead;
    constexpr int guard = 16;
    std::vector<uint16_t> x(max_m * K), suh(2 * K);
    std::vector<uint32_t> w(2 * K * N / 8); // two packed 4-bit matrices
    auto* dx = static_cast<uint16_t*>(rt.alloc_device(x.size() * sizeof(uint16_t)));
    auto* ds = static_cast<uint16_t*>(rt.alloc_device(suh.size() * sizeof(uint16_t)));
    auto* dw = static_cast<uint32_t*>(rt.alloc_device(w.size() * sizeof(uint32_t)));
    auto* dp = static_cast<uint32_t*>(rt.alloc_device((max_sk * 2 * max_m * N + 2 * guard) * sizeof(uint32_t)));

    auto run = [&](int row, int m, int sk, int rotate) {
        const int count = sk * 2 * m * N;
        std::vector<uint32_t> bits(count + 2 * guard, sentinel);
        rt.h2d(dp, bits.data(), bits.size() * sizeof(uint32_t));
        rt.sync();
        rt.launch(kernel, 2 * N / 128, sk, 1, 512, 1, 1, dx + row * K, ds, ds + K,
                  dw, dw + w.size() / 2, dp + guard, m, N, K, rotate);
        rt.d2h(bits.data(), dp, bits.size() * sizeof(uint32_t));
        rt.sync();
        for (int i = 0; i < count + 2 * guard; ++i) {
            if (i < guard || i >= guard + count) {
                if (bits[i] != sentinel) throw std::runtime_error("out-of-bounds Part store");
            } else if (!std::isfinite(std::bit_cast<float>(bits[i]))) {
                throw std::runtime_error("nonfinite or unwritten Part element");
            }
        }
        return bits;
    };

    for (unsigned seed : {17u, 42u, 460u}) {
        std::mt19937 rng(seed);
        for (auto& v : x) v = uint16_t(0x3c00u | (rng() & 0x83ffu)); // signed BF16, magnitude in [2^-7, 2)
        for (auto& s : suh) s = (rng() & 1u) ? 0x3c00 : 0xbc00; // FP16 +/-1
        for (auto& word : w) word = rng();

        // Blocks 0 and 32 share a subgroup for both split counts. The first
        // impulse rotates to alternating +/-2896 across lanes. The second
        // gives ~8.6e-5 everywhere, too small to add to a lane sum of
        // +/-23168 before the first block cancels across lanes.
        std::fill_n(x.begin(), K, 0);
        x[1] = 0x4700;        // BF16 2^15
        x[32 * 128] = 0x3a80; // BF16 2^-10
        suh[32 * 128] = 0x3c00;
        // All-zero codes in one tile decode to 1024 before the affine correction.
        // The large impulse cancels in the dot product, leaving 128 * 1024
        // times the smaller rotated FP16 value. Keep other tiles random.
        for (int r = 0; r < K / 8; ++r) std::fill_n(w.begin() + r * N, 16, 0u);
        rt.h2d(dx, x.data(), x.size() * sizeof(uint16_t));
        rt.h2d(ds, suh.data(), suh.size() * sizeof(uint16_t));
        rt.h2d(dw, w.data(), w.size() * sizeof(uint32_t));
        rt.sync();

        for (int sk : {4, 8}) for (int rotate : {0, 1}) {
            std::vector<std::vector<uint32_t>> serial;
            for (int row = 0; row < max_m; ++row) serial.push_back(run(row, 1, sk, rotate));
            // Pin the original M=1 order as well as equality across M. Its
            // per-lane sum loses the small impulse, so the correction is zero.
            constexpr float expected = 11.3125f * 0.00676727294921875f;
            if (!rotate && serial[0][guard] != std::bit_cast<uint32_t>(expected)) {
                std::fprintf(stderr, "seed=%u SK=%d M=1 expected=0x%08x actual=0x%08x\n",
                             seed, sk, std::bit_cast<uint32_t>(expected), serial[0][guard]);
                return 1;
            }
            for (int m = 2; m <= max_m; ++m) {
                const auto batch = run(0, m, sk, rotate);
                // Part[split, projection, row, column] changes stride with M.
                for (int p = 0; p < sk * 2; ++p) for (int row = 0; row < m; ++row) {
                    for (int col = 0; col < N; ++col) {
                        const auto a = serial[row][guard + p * N + col];
                        const auto b = batch[guard + (p * m + row) * N + col];
                        if (a == b) continue;
                        std::fprintf(stderr, "seed=%u SK=%d rotate=%d M=%d split=%d proj=%d row=%d col=%d "
                                             "serial=0x%08x verify=0x%08x\n",
                                     seed, sk, rotate, m, p / 2, p % 2, row, col, a, b);
                        return 1;
                    }
                }
            }
        }
    }
    std::puts("[PASS] exl3_pair_sk_rot_b8 FP32 partials, M=1..16, SK=4/8, both rotations, 3 seeds");
    return 0;
}
