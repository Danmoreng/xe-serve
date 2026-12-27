// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Compare all BF16 outputs and guard areas of the 4- and 5-bpw EXL3 quad kernels.
// Also compare every row and projection against a standalone M=1 launch.
// g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_exl3_quad_dec_gpu.cpp src/l0_runtime.cpp -pthread -lze_loader -o test_exl3_quad_dec_gpu
// ./test_exl3_quad_dec_gpu ORIGINAL_KERNEL_DIR REBUILT_KERNEL_DIR [device]
#include "../src/exl3_dense_dec_sk.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;
using u16 = uint16_t;
using u32 = uint32_t;
using std::vector;
namespace fs = std::filesystem;

namespace {
template <class T> T* upload(L0Runtime& rt, const vector<T>& data) {
    auto* p = static_cast<T*>(rt.alloc_device(data.size() * sizeof(T)));
    L0Runtime::DmaUnwindGuard guard(rt);
    rt.h2d(p, data.data(), data.size() * sizeof(T));
    rt.sync();
    return p;
}

struct Shape {
    int k;
    std::array<int, 4> n;
};
// The model uses aligned widths. A direct 192-column launch also checks the guard on a partial final tile.
constexpr Shape shapes[] = {{640, {192, 0, 0, 0}},   {128, {128, 256, 384, 512}},  {640, {384, 128, 256, 0}},
                            {5760, {128, 0, 0, 0}},  {8192, {256, 256, 0, 0}},     {4096, {6656, 0, 0, 0}},
                            {6656, {4096, 0, 0, 0}}, {6656, {19968, 19968, 0, 0}}, {19968, {6656, 0, 0, 0}}};
constexpr int guard = 128;
constexpr int max_rows = 64;
} // namespace

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 4 || fs::equivalent(argv[1], argv[2])) {
        std::fprintf(stderr, "Usage: %s <original dir> <candidate dir> [device]\n", argv[0]);
        return 2;
    }
    L0Runtime rt(argc == 4 ? std::atoi(argv[3]) : 0);
    const auto bin = "qwen4_exl3_decode128_" + rt.arch_tag_ + ".bin";
    const auto old_bin = fs::path(argv[1]) / bin, new_bin = fs::path(argv[2]) / bin;
    if (fs::equivalent(old_bin, new_bin)) throw std::runtime_error("identical paths");
    auto original = rt.load_zebin(old_bin.string());
    auto rebuilt = rt.load_zebin(new_bin.string());
    size_t checks = 0, compared = 0, invariant = 0;
    for (int bits : {8, 10}) {
        auto name = "exl3_quad_dec_b" + std::to_string(bits);
        const auto ref = rt.clone_kernel(original, name);
        const auto test = rt.clone_kernel(rebuilt, name);
        for (unsigned seed : {1u, 460u, 2026u}) {
            std::mt19937 rng(seed);
            for (const auto& [K, ns] : shapes) {
                const int np = std::count_if(ns.begin(), ns.end(), [](int n) { return n > 0; });
                const int N = ns[0] + ns[1] + ns[2] + ns[3];
                const int cap = N <= 2048 ? max_rows : 16;
                vector<u32> weights(size_t(K) * N * bits / 64);
                vector<u16> input(size_t(np) * cap * K), scales(N);
                vector<float> sums(np * cap * kExl3AsumPartStride);
                for (auto& x : weights)
                    x = rng();
                for (auto& x : input)
                    x = exl3_f32_to_f16_rtne((int(rng() % 2001) - 1000) * 1e-5f);
                for (auto& x : scales)
                    x = exl3_f32_to_f16_rtne((int(rng() % 2001) - 1000) * 1e-3f);
                for (auto& x : sums)
                    x = (int(rng() % 2001) - 1000) * 1e-4f;
                if (seed == 460u) {
                    // Cancellations across K slices and across the lane-local Asum fold.
                    for (size_t j = 0; j < input.size(); ++j)
                        input[j] = static_cast<u16>(((j / 128) & 1 ? 0x8000 : 0) | (j % 128 == 0 ? 0x3c00 : 1));
                    for (size_t j = 0; j < sums.size(); ++j) {
                        constexpr float impulses[] = {16777216.0f, 1.0f, -16777216.0f, -1.0f};
                        sums[j] = impulses[(j % 64) / 16];
                    }
                }
                const u16 special[] = {0, 0x8000, 1, 0x8001, 0x7c00, 0xfc00, 0x7e00};
                std::copy_n(special, 7, scales.begin());
                auto* w = upload(rt, weights);
                auto* a = upload(rt, input);
                auto* sv = upload(rt, scales);
                auto* asum = upload(rt, sums);
                const size_t capacity = size_t(cap) * N + size_t(np) * 2 * guard;
                auto* storage = static_cast<u16*>(rt.alloc_device(capacity * sizeof(u16)));
                // For projection j the input row index is j*M + row. Compute each possible
                // single-row reference once, using the original kernel and the same weights.
                vector<u16> singles(size_t(np) * cap * N);
                auto* one = static_cast<u16*>(rt.alloc_device(singles.size() * sizeof(u16)));
                vector<int> ms;
                for (int m = 1; m <= 16; ++m)
                    ms.push_back(m);
                if (cap > 16)
                    for (int m : {17, 18, 23, 24, 25, 29, 31, 32, 33, 48, 63, 64})
                        ms.push_back(m);
                vector<int> counts{exl3_rot_asum_n_part(K)};
                if (K == 8192) counts.insert(counts.end(), {1, 7, 15, 16, 17, 31, 32, 33, 47, 49, 63, 64});
                for (int n_part : counts)
                    for (int had : {0, 1}) {
                        int col = 0;
                        for (int j = 0; j < np; ++j) {
                            auto* wp = w + size_t(col) * K * bits / 64;
                            auto* scale = sv + col;
                            for (int r = 0; r < np * cap; ++r) {
                                auto* out = one + size_t(r) * N + col;
                                rt.launch(ref, (ns[j] + 127) / 128, 1, 1, 512, 1, 1, a + size_t(r) * K,
                                          asum + r * kExl3AsumPartStride, wp, wp, wp, wp, scale, scale, scale, scale,
                                          out, out, out, out, 1, ns[j], 0, 0, 0, K, had, n_part);
                            }
                            col += ns[j];
                        }
                        rt.sync();
                        {
                            L0Runtime::DmaUnwindGuard guard_dma(rt);
                            rt.d2h(singles.data(), one, singles.size() * sizeof(u16));
                            rt.sync();
                        }
                        for (int M : ms) {
                            std::array<u32*, 4> W{};
                            std::array<u16*, 4> V{}, dst{};
                            std::array<size_t, 4> offset{};
                            int nc = 0;
                            for (int j = 0; j < 4; ++j) {
                                const int off = ns[j] ? nc : 0;
                                W[j] = w + size_t(off) * K * bits / 64;
                                V[j] = sv + off;
                                offset[j] = guard + size_t(off) * cap + (ns[j] ? 2 * j * guard : 0);
                                dst[j] = storage + offset[j];
                                nc += ns[j];
                            }
                            auto run = [&](ze_kernel_handle_t k, u16 fill) {
                                vector<u16> host(capacity, fill);
                                L0Runtime::DmaUnwindGuard guard_dma(rt);
                                rt.h2d(storage, host.data(), capacity * sizeof(u16));
                                rt.sync();
                                rt.launch(k, (N + 127) / 128, (M + 15) / 16, 1, 512, 1, 1, a, asum, W[0], W[1], W[2],
                                          W[3], V[0], V[1], V[2], V[3], dst[0], dst[1], dst[2], dst[3], M, ns[0], ns[1],
                                          ns[2], ns[3], K, had, n_part);
                                rt.sync();
                                rt.d2h(host.data(), storage, capacity * sizeof(u16));
                                rt.sync();
                                return host;
                            };
                            const auto want = run(ref, 0xdead);
                            const auto got = run(test, 0xbabe);
                            col = 0;
                            for (int j = 0; j < np; ++j) {
                                for (size_t i = offset[j] - guard; i < offset[j] + size_t(cap) * ns[j] + guard; ++i) {
                                    const bool live = i >= offset[j] && i < offset[j] + size_t(M) * ns[j];
                                    if (live ? want[i] == got[i] : (want[i] == 0xdead && got[i] == 0xbabe)) continue;
                                    std::fprintf(stderr,
                                                 "FAIL %s b%d M=%d K=%d N=%d p=%d had=%d parts=%d seed=%u i=%zu "
                                                 "old=%04x new=%04x\n",
                                                 live ? "BF16" : "guard", bits, M, K, N, j, had, n_part, seed, i,
                                                 want[i], got[i]);
                                    return 1;
                                }
                                for (int row = 0; row < M; ++row) {
                                    const auto* single = singles.data() + size_t(j * M + row) * N + col;
                                    const auto* many = got.data() + offset[j] + size_t(row) * ns[j];
                                    if (!std::equal(single, single + ns[j], many)) {
                                        std::fprintf(
                                            stderr,
                                            "FAIL M=1 vs %d b%d K=%d N=%d p=%d row=%d had=%d parts=%d seed=%u\n", M,
                                            bits, K, N, j, row, had, n_part, seed);
                                        return 1;
                                    }
                                    if (M > 1) ++invariant;
                                }
                                col += ns[j];
                            }
                            ++checks;
                            compared += size_t(M) * N;
                        }
                    }
                for (void* buf : std::array<void*, 6>{one, storage, sv, asum, w, a})
                    rt.free_device(buf);
            }
        }
        std::printf("PASS through b%d: %zu cases, %zu BF16 stores, %zu M-invariance row checks\n", bits, checks,
                    compared, invariant);
        std::fflush(stdout);
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 2;
}
