// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "l0_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

// Standalone developer probe. No checkpoint is required.
int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("provide kernel directory");
    xe2::L0Runtime rt;
    auto module = rt.load_module(argv[1], "minicpmo55_ops");
    auto gemm = rt.get_kernel(module, "mcpo_voice_matmul");
    auto dot = rt.get_kernel(module, "mcpo_voice_dot");
    auto allocate = [&](int n) { return static_cast<float*>(rt.alloc_device(n * sizeof(float))); };
    auto *x = allocate(1024 * 512), *w = allocate(2048 * 512), *y = allocate(1024 * 2048 + 8);
    auto* b = allocate(2048);
    for (unsigned seed : {17u, 32u, 124u}) {
        std::mt19937 gen(seed);
        std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
        std::vector<float> a(1024 * 512), weight(2048 * 512), bias(2048);
        for (auto* v : {&a, &weight, &bias})
            for (float& f : *v) f = dist(gen);
        rt.h2d(x, a.data(), a.size() * 4);
        rt.sync();
        rt.h2d(w, weight.data(), weight.size() * 4);
        rt.sync();
        rt.h2d(b, bias.data(), bias.size() * 4);
        rt.sync();
        for (int rows : {1, 2, 3, 4, 5, 7, 8, 13, 16, 50, 100}) {
            for (int n : {18, 80, 512}) {
                int k = n == 18 ? 126 : 512;
                std::vector<float> out(rows * n + 8, -57005.f);
                std::fill(out.end() - 4, out.end(), 47806.f);
                rt.h2d(y, out.data(), out.size() * 4);
                rt.sync();
                if (n == 18)
                    rt.launch(dot, rows, n, 1, 16, 1, 1, x, w, b, y + 4, rows, n, k);
                else
                    rt.launch(gemm, (n + 63) / 64, (rows + 7) / 8, 1, 16, 1, 1, x, w, b, y + 4, rows, n, k,
                              0);
                rt.d2h(out.data(), y, out.size() * 4);
                rt.sync();
                for (int i = 0; i < 4; i++)
                    if (out[i] != -57005.f || out[rows * n + 4 + i] != 47806.f)
                        throw std::runtime_error("guard");
                for (int i = 0; i < rows * n; i++) {
                    float expected = 0;
                    for (int j = 0; j < k; j++)
                        expected = std::fma(a[i / n * k + j], weight[j * n + i % n], expected);
                    expected += bias[i % n];
                    if (!(std::abs(out[i + 4] - expected) <= (n == 18 ? 2e-6f : 0.f))) {
                        std::fprintf(stderr, "row count %d n %d index %d expected %.9g got %.9g\n", rows, n,
                                     i, expected, out[4 + i]);
                        throw std::runtime_error("incorrect projection");
                    }
                }
            }
        }
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 160; i++) rt.launch(gemm, 32, 13, 1, 16, 1, 1, x, w, b, y, 100, 2048, 512, 0);
        rt.sync();
        std::printf(
            "seed=%u PASS 160 projections %.3f ms\n", seed,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    for (float* p : {x, w, y, b}) rt.free_device(p);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
