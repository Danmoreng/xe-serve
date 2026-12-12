// SPDX-License-Identifier: Apache-2.0
// Verify the four-row INT8 kernels against both the existing batch and four serial launches.
// g++ -std=c++20 -O2 -Isrc tests/test_i8_m4_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o test_m4
// ./test_m4 <rebuilt kernel directory> [device index]
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <random>
#include <utility>
#include <vector>

using xe2::L0Runtime;

static bool check(L0Runtime& rt, ze_module_handle_t mod, bool split, int N, int K, int seed) {
    auto general = split ? rt.get_kernel(mod, "qwen4_i8_row_decode")
                         : rt.get_kernel(mod, "qwen4_i8_row_decode_nosplit");
    auto four = split ? rt.get_kernel(mod, "qwen4_i8_row_decode_m4")
                      : rt.get_kernel(mod, "qwen4_i8_row_decode_nosplit_m4");
    const int groups = split ? N / 16 : (N + 127) / 128;
    std::mt19937 rng(seed);
    std::vector<uint32_t> w(N * K / 4);
    std::vector<uint16_t> x(4 * K);
    std::vector<float> scales(N);
    for (auto& v : w) v = rng();
    for (auto& v : x) v = (rng() & 0x8000u) | (0x3c00u + rng() % 1280u);
    for (auto& v : scales) v = (1u + rng() % 2048u) / 65536.0f;
    if (seed == 0) {
        // Signed zeros, subnormals, maximum finite values, infinities and a quiet NaN.
        constexpr uint16_t values[] = {0, 0x8000, 1, 0x8001, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0};
        std::copy(std::begin(values), std::end(values), x.begin() + K);
        std::fill_n(x.begin(), K, 0);
    }
    const size_t bytes = (4 * N + 32) * sizeof(uint16_t);
    auto* dx = static_cast<uint16_t*>(rt.alloc_device(x.size() * sizeof(uint16_t)));
    void* dw = rt.alloc_device(w.size() * sizeof(uint32_t));
    void* ds = rt.alloc_device(scales.size() * sizeof(float));
    auto* dy = static_cast<uint16_t*>(rt.alloc_device(bytes));
    std::vector<uint16_t> batch(4 * N + 32), serial(batch.size()), result(batch.size());
    const std::vector<uint16_t> canary(batch.size(), 0x5a5a);
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.h2d(dx, x.data(), x.size() * sizeof(uint16_t));
    rt.h2d(dw, w.data(), w.size() * sizeof(uint32_t));
    rt.h2d(ds, scales.data(), scales.size() * sizeof(float));
    rt.sync();
    for (auto* out : {&batch, &serial, &result}) {
        rt.h2d(dy, canary.data(), bytes);
        if (out == &serial) {
            for (int r = 0; r < 4; ++r)
                rt.launch(general, groups, 1, 1, 128, 1, 1, dx + r * K, dw, ds, dy + r * N, 1, N, K);
        } else {
            rt.launch(out == &batch ? general : four, groups, 1, 1, 128, 1, 1, dx, dw, ds, dy, 4, N, K);
        }
        rt.sync();
        rt.d2h(out->data(), dy, bytes);
        rt.sync();
    }
    rt.free_device(dy, bytes);
    rt.free_device(ds, scales.size() * sizeof(float));
    rt.free_device(dw, w.size() * sizeof(uint32_t));
    rt.free_device(dx, x.size() * sizeof(uint16_t));
    for (size_t i = 0; i < batch.size(); ++i) {
        if (batch[i] != result[i] || serial[i] != result[i] || (i >= size_t(4 * N) && result[i] != canary[i])) {
            std::fprintf(stderr, "mismatch split=%d N=%d K=%d seed=%d index=%zu batch=%04x serial=%04x m4=%04x\n",
                         split, N, K, seed, i, batch[i], serial[i], result[i]);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    L0Runtime rt(argc == 3 ? std::atoi(argv[2]) : 0);
    auto mod = rt.load_module(argv[1], "qwen4_i8_tiers_decode128",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    int n = 0;
    for (bool split : {false, true}) {
        for (auto [N, K] : {std::pair{16, 128}, {144, 384}, {1024, 2048}, {2048, 512}, {2048, 4096},
                            {4096, 2048}, {9216, 2048}, {12288, 2048}}) {
            for (int seed : {0, 17, 137}) {
                if (!check(rt, mod, split, N, K, seed)) return 1;
                ++n;
            }
        }
    }
    std::printf("PASS: %d four-row cases vs batch and serial\n", n);
}
