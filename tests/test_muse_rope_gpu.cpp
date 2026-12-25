// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Compare the precomputed RoPE table against on-the-fly Q/K rotation.
// No weights required. To reproduce the old host path, pass the previous pack.
// g++ -std=c++20 -O2 -Isrc tests/test_muse_rope_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o check_rope
// ./check_rope <kernel_directory> [device_index]

#include "l0_runtime.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace xe2;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_directory> [device_index]\n", argv[0]);
        return 2;
    }
    L0Runtime rt(argc > 2 ? std::atoi(argv[2]) : 0);
    auto mod = rt.load_module(argv[1], "muse_glimmer_ops_decode128",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");
    auto init = rt.try_get_kernel(mod, "mg_rope_inv_freq");
    auto batch = rt.get_kernel(mod, "mg_qk_norm_rope_kv_batch_bf16");
    auto meta = rt.get_kernel(mod, "mg_qk_norm_rope_kv_meta_bf16");
    auto plain = rt.get_kernel(mod, "mg_qk_norm_rope_kv_bf16");
    auto fused_batch = rt.get_kernel(mod, "mg_qk_norm_rope_kv_qkvg_batch_bf16");
    auto fused_meta = rt.get_kernel(mod, "mg_qk_norm_rope_kv_qkvg_meta_bf16");
    auto fused = rt.get_kernel(mod, "mg_qk_norm_rope_kv_qkvg_bf16");

    constexpr int M = 8, D = 128, H = 32, G = 2, Q = H * D, KV = G * D;
    constexpr int stride = 2 * (Q + KV);
    constexpr float scale = 3.87f, eps = 1e-5f;
    auto alloc = [&](size_t n) { return static_cast<uint16_t*>(rt.alloc_device(n * sizeof(uint16_t))); };
    auto upload = [&](void* dst, const auto& src) {
        rt.h2d(dst, src.data(), src.size() * sizeof(src[0]));
        rt.sync();
    };

    std::mt19937 gen(42);
    std::vector<uint16_t> inputs(M * stride), queries(M * Q), keys(M * KV), values(M * KV);
    for (auto& x : inputs)
        x = uint16_t(std::bit_cast<uint32_t>(float(int(gen() % 4097) - 2048) / 2048.0f) >> 16);
    for (int i = 0; i < M; ++i) {
        auto row = inputs.data() + i * stride;
        std::copy_n(row, Q, queries.data() + i * Q);
        std::copy_n(row + Q, KV, keys.data() + i * KV);
        std::copy_n(row + Q + KV, KV, values.data() + i * KV);
    }
    auto* all = alloc(inputs.size());
    auto* ki = alloc(keys.size());
    auto* vi = alloc(values.size());
    auto* q = alloc(M * (Q + 2 * KV));
    auto* k = q + M * Q;
    auto* v = k + M * KV;
    auto* pos = static_cast<int*>(rt.alloc_device(M * sizeof(int)));
    auto* slots = static_cast<int*>(rt.alloc_device(M * sizeof(int)));
    auto* step = static_cast<int*>(rt.alloc_device(2 * sizeof(int)));
    auto* rf = static_cast<float*>(rt.alloc_device(D / 2 * sizeof(float)));
    upload(slots, std::array<int, M>{});
    upload(all, inputs);
    upload(ki, keys);
    upload(vi, values);
    int failures = 0;
    for (float theta : {500000.f, 10000.f}) {
        if (init) {
            rt.launch(init, 1, 1, 1, 64, 1, 1, rf, theta, D);
            rt.sync();
        } else {
            std::array<float, D / 2> old;
            for (int i = 0; i < D / 2; ++i) old[i] = std::pow(theta, -2.0f * i / D);
            upload(rf, old);
        }
        for (int start : {0, 192, 2045, 65533, 524280, 1048568}) {
            std::array<int, M> positions;
            for (int i = 0; i < M; ++i) positions[i] = start + i;
            upload(pos, positions);
            upload(step, std::array<int, 2>{start, 0});
            // A ring of M entries lets us test high positions without a large allocation.
            std::vector<uint16_t> ref, out(M * (Q + 2 * KV));
            for (int path = 0; path < 6; ++path) {
                std::fill(out.begin(), out.end(), uint16_t(0x7fc0 + path));
                upload(q, out);
                if (path < 3) upload(q, queries);
                if (path == 0)
                    rt.launch(plain, H + G, M, 1, 64, 1, 1,
                              q, ki, vi, k, v, M, H, G, D, start, M, 1, theta, scale, eps);
                else if (path == 1)
                    rt.launch(batch, H + G, M, 1, 64, 1, 1,
                              q, ki, vi, k, v, slots, pos, M, H, G, D, uint64_t(M * KV), M, 1, theta, scale, eps);
                else if (path == 2)
                    rt.launch(meta, H + G, M, 1, 64, 1, 1,
                              q, ki, vi, k, v, step, rf, M, H, G, D, M, 1, scale, eps);
                else if (path == 3)
                    rt.launch(fused, H + G, M, 1, 64, 1, 1,
                              all, q, k, v, M, H, G, D, stride, start, M, 1, theta, scale, eps);
                else if (path == 4)
                    rt.launch(fused_batch, H + G, M, 1, 64, 1, 1,
                              all, q, k, v, slots, pos, M, H, G, D, stride, uint64_t(M * KV), M, 1, theta, scale, eps);
                else
                    rt.launch(fused_meta, H + G, M, 1, 64, 1, 1,
                              all, q, k, v, step, rf, M, H, G, D, stride, M, 1, scale, eps);
                rt.d2h(out.data(), q, out.size() * sizeof(out[0]));
                rt.sync();
                if (path == 0) ref = out;
                if (ref != out) {
                    int diff = 0;
                    for (size_t i = 0; i < out.size(); ++i) diff += out[i] != ref[i];
                    std::printf("[FAIL] theta=%.0f pos=%d path=%d BF16 mismatches=%d\n", theta, start, path, diff);
                    ++failures;
                }
            }
        }
    }
    if (failures) return 1;
    std::printf("[PASS] Muse RoPE Q/K/V parity for plain, batch and meta, fused and separate projections\n");
    return 0;
}
