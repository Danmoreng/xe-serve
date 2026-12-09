// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// QSA top-512 GPU regression for the radix fast path and the large tie-bucket fallback.
// Build from the repository root with the Level Zero SDK:
//   g++ -std=c++20 -O2 -Isrc tests/test_qwen4_qsa_top512.cpp src/l0_runtime.cpp -lze_loader -pthread -o /tmp/test_qwen4_qsa_top512
// Run with the rebuilt kernel pack:
//   /tmp/test_qwen4_qsa_top512 kernels
#include "l0_runtime.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) throw std::invalid_argument("Pass a kernel directory");
    xe2::L0Runtime runtime(0);
    const auto module = runtime.load_module(argv[1], "qwen4_ops_decode128");
    const auto top512 = runtime.get_kernel(module, "qwen4_qsa_topk512_select");
    constexpr std::array counts = {0, 511, 512, 513, 1024, 2047, 2048, 2049, 16384, 81920};
    std::mt19937 prng(42);
    int scenarios = 0;
    for (const int groups : counts) {
        for (const bool aligned : {false, true}) {
            const int stride = aligned ? (groups + 7) & ~3 : ((groups + 3) & ~3) + 1;
            std::vector<float> scores(2 * stride);
            const int second = std::max(0, groups - 3);
            std::array positions = {4 * groups - 1, 4 * second - 1};
            const size_t scores_bytes = scores.size() * sizeof(float);
            auto* d_scores = runtime.alloc_device(scores_bytes);
            auto* d_positions = runtime.alloc_device(sizeof(positions));
            std::array<int, 1024> output{};
            auto* d_output = runtime.alloc_device(sizeof(output));
            runtime.h2d(d_positions, positions.data(), sizeof(positions));
            runtime.sync();
            for (int shape = 0; shape < 3; ++shape) {
                for (auto& score : scores) {
                    const unsigned next = prng();
                    if (shape == 0) score = 0.0f;
                    else if (shape == 1) score = static_cast<float>(next % 12u) / 8.0f;
                    else score = static_cast<float>(next % 100000u) / 512.0f;
                }
                std::fill(scores.begin() + groups, scores.begin() + stride, 1e30f);
                std::fill(scores.begin() + stride + second, scores.end(), 1e30f);
                runtime.h2d(d_scores, scores.data(), scores_bytes);
                runtime.launch(top512, 2, 1, 1, 256, 1, 1, d_scores, d_positions, d_output, stride);
                runtime.d2h(output.data(), d_output, sizeof(output));
                runtime.sync();
                for (int row = 0; row < 2; ++row) {
                    const int count = row == 0 ? groups : second;
                    std::vector<int> expected(count);
                    std::iota(expected.begin(), expected.end(), 0);
                    std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) {
                        return scores[row * stride + a] > scores[row * stride + b];
                    });
                    expected.resize(512, -1);
                    std::sort(expected.begin(), expected.begin() + std::min(count, 512));
                    auto mismatch = std::mismatch(expected.begin(), expected.end(), output.begin() + row * 512);
                    if (mismatch.first != expected.end()) {
                        std::fprintf(stderr, "Mismatch at groups=%d stride=%d shape=%d row=%d index=%td expected=%d got=%d\n",
                                     groups, stride, shape, row, mismatch.first - expected.begin(),
                                     *mismatch.first, *mismatch.second);
                        return 1;
                    }
                    ++scenarios;
                }
            }
            runtime.free_device(d_output, sizeof(output));
            runtime.free_device(d_positions, sizeof(positions));
            runtime.free_device(d_scores, scores_bytes);
        }
    }
    std::printf("PASS: %d rows matched stable CPU top-512 with padding, ties and split thresholds\n", scenarios);
}
