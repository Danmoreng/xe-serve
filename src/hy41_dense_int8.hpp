// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure C++20 CPU streaming BF16 -> symmetric INT8 weight quantizer for Hy4.1-flash dense matrices.
// Quantizes [N, K] row-major BF16 weights to int8_t [N, K] + FP32 scales ([N] per-row or [N, ceil(K/128)] g128)
// during checkpoint load, cutting BF16 dense VRAM and decode memory bandwidth in half (~3.5+ GiB freed).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace xe2 {

struct Hy41Int8Weight {
    std::vector<int8_t> data;   // [N, K] row-major symmetric INT8 in [-127, 127]
    std::vector<float> scales;  // [N] when group_size == 0, else [N, ceil(K / group_size)] FP32
    int N = 0;
    int K = 0;
    int group_size = 0;         // 0 = per-row, 128 = per-128-element K-group

    bool is_g128() const noexcept { return group_size == 128; }
    size_t weight_bytes() const noexcept { return data.size(); }
    size_t scale_bytes() const noexcept { return scales.size() * sizeof(float); }
};

#ifndef XE_HY41_BF16_TO_F32_DEFINED
#define XE_HY41_BF16_TO_F32_DEFINED
inline float hy41_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}
#endif

inline int hy41_i8_scale_cols(int K, int group_size) {
    if (K <= 0) throw std::invalid_argument("hy41_dense_int8: K must be positive");
    if (group_size == 0) return 1;
    if (group_size != 128) throw std::invalid_argument("hy41_dense_int8: group_size must be 0 (per-row) or 128");
    return (K + 127) / 128;
}

namespace detail {

inline void quantize_rows_bf16_to_int8(const uint16_t* bf16_w, int r_begin, int r_end, int K, int group_size,
                                       int8_t* dst_i8, float* dst_scales) noexcept {
    if (group_size == 0) {
        for (int n = r_begin; n < r_end; ++n) {
            const uint16_t* src = bf16_w + static_cast<size_t>(n) * static_cast<size_t>(K);
            int8_t* dst = dst_i8 + static_cast<size_t>(n) * static_cast<size_t>(K);
            float amax = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float a = std::fabs(hy41_bf16_to_f32(src[k]));
                if (a > amax) amax = a;
            }
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            dst_scales[n] = sc;
            for (int k = 0; k < K; ++k) {
                const int q = static_cast<int>(std::lrintf(hy41_bf16_to_f32(src[k]) * inv));
                dst[k] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }
        return;
    }

    const int n_groups = (K + 127) / 128;
    for (int n = r_begin; n < r_end; ++n) {
        const uint16_t* src_row = bf16_w + static_cast<size_t>(n) * static_cast<size_t>(K);
        int8_t* dst_row = dst_i8 + static_cast<size_t>(n) * static_cast<size_t>(K);
        float* sc_row = dst_scales + static_cast<size_t>(n) * static_cast<size_t>(n_groups);
        for (int g = 0; g < n_groups; ++g) {
            const int k0 = g * 128;
            const int kend = std::min(k0 + 128, K);
            float amax = 0.0f;
            for (int k = k0; k < kend; ++k) {
                const float a = std::fabs(hy41_bf16_to_f32(src_row[k]));
                if (a > amax) amax = a;
            }
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            sc_row[g] = sc;
            for (int k = k0; k < kend; ++k) {
                const int q = static_cast<int>(std::lrintf(hy41_bf16_to_f32(src_row[k]) * inv));
                dst_row[k] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }
    }
}

}  // namespace detail

// Zero-allocation streaming quantizer: writes symmetric INT8 weights and FP32 scales directly into caller buffers.
//   dst_i8     must hold at least N * K bytes.
//   dst_scales must hold at least N * hy41_i8_scale_cols(K, group_size) floats.
inline void quantize_bf16_to_int8_into(const uint16_t* bf16_w, int N, int K, int group_size,
                                       int8_t* dst_i8, float* dst_scales, int max_threads = 0) {
    if (!bf16_w || !dst_i8 || !dst_scales) {
        throw std::invalid_argument("hy41_dense_int8: null buffer pointer");
    }
    if (N <= 0 || K <= 0) {
        throw std::invalid_argument("hy41_dense_int8: N and K must be positive");
    }
    (void)hy41_i8_scale_cols(K, group_size);

    const size_t elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    int n_threads = max_threads;
    if (n_threads <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        n_threads = (elems >= (1u << 20) && hw > 1) ? static_cast<int>(std::min(hw, 8u)) : 1;
    }
    n_threads = std::max(1, std::min(n_threads, N));

    if (n_threads == 1) {
        detail::quantize_rows_bf16_to_int8(bf16_w, 0, N, K, group_size, dst_i8, dst_scales);
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads - 1));
    for (int t = 1; t < n_threads; ++t) {
        const int r0 = (t * N) / n_threads;
        const int r1 = ((t + 1) * N) / n_threads;
        workers.emplace_back(detail::quantize_rows_bf16_to_int8, bf16_w, r0, r1, K, group_size, dst_i8, dst_scales);
    }
    detail::quantize_rows_bf16_to_int8(bf16_w, 0, N / n_threads, K, group_size, dst_i8, dst_scales);
    for (auto& w : workers) w.join();
}

// Allocating convenience wrapper returning Hy41Int8Weight.
inline Hy41Int8Weight quantize_bf16_to_int8(const uint16_t* bf16_w, int N, int K, int group_size = 128,
                                            int max_threads = 0) {
    const int sc_cols = hy41_i8_scale_cols(K, group_size);
    Hy41Int8Weight out;
    out.N = N;
    out.K = K;
    out.group_size = group_size;
    out.data.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
    out.scales.resize(static_cast<size_t>(N) * static_cast<size_t>(sc_cols));
    quantize_bf16_to_int8_into(bf16_w, N, K, group_size, out.data.data(), out.scales.data(), max_threads);
    return out;
}

// Dequantize a single element (useful for CPU unit tests and parity checks).
inline float dequantize_int8_elem(const Hy41Int8Weight& w, int n, int k) noexcept {
    const float q = static_cast<float>(w.data[static_cast<size_t>(n) * static_cast<size_t>(w.K) + static_cast<size_t>(k)]);
    if (w.group_size == 0) return q * w.scales[static_cast<size_t>(n)];
    const int n_groups = (w.K + 127) / 128;
    return q * w.scales[static_cast<size_t>(n) * static_cast<size_t>(n_groups) + static_cast<size_t>(k / 128)];
}

}  // namespace xe2
