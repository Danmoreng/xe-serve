// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Load-time RTN quantization from BF16 weights to Muse Glimmer fractional_q4 (group_size=256).
// Pure C++20, free of Level-Zero dependencies for direct CPU unit testing.
//
// Packed layout matches packed_quant_config.json and load_muse_linear() in muse_glimmer_model.cpp:
//   - packed:   [N, K/2] uint8, low nibble = even col, high nibble = odd col, code in [0, 15]
//   - scale_t:  [K/256, N] float16 (transposed for coalesced GPU loads across 16-lane subgroups)
//   - offset_t: [K/256, N] float16 (fractional zero-point: dequant = (q + offset) * scale)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace xe2 {

namespace muse_q4_detail {

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            const float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 255u) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    uint32_t r = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
        ++r;
        if (r == 0x400u) {
            r = 0;
            ++e;
            if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | r);
}

inline void quantize_row_range(const uint16_t* src_bf16, int N, int K, int G,
                               int r0, int r1,
                               uint8_t* out_packed,
                               uint16_t* out_scale_t,
                               uint16_t* out_offset_t) noexcept {
    constexpr float kMaxF16 = 65504.0f;
    const size_t row_pbytes = static_cast<size_t>(K / 2);
    float wbuf[256];

    for (int r = r0; r < r1; ++r) {
        const uint16_t* row_src = src_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K);
        uint8_t* row_dst = out_packed + static_cast<size_t>(r) * row_pbytes;

        for (int g = 0; g < G; ++g) {
            const uint16_t* g_src = row_src + static_cast<size_t>(g) * 256u;
            uint8_t* g_dst = row_dst + static_cast<size_t>(g) * 128u;
            const size_t t_idx = static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(r);

            float w_min = 0.0f;
            float w_max = 0.0f;
            bool has_finite = false;
            for (int j = 0; j < 256; ++j) {
                const float v = bf16_to_f32(g_src[j]);
                if (std::isfinite(v)) {
                    wbuf[j] = v;
                    if (!has_finite) {
                        w_min = w_max = v;
                        has_finite = true;
                    } else {
                        if (v < w_min) w_min = v;
                        if (v > w_max) w_max = v;
                    }
                } else {
                    wbuf[j] = 0.0f;
                }
            }

            if (!has_finite || (w_min == 0.0f && w_max == 0.0f)) {
                out_scale_t[t_idx] = 0u;
                out_offset_t[t_idx] = 0u;
                std::memset(g_dst, 0, 128u);
                continue;
            }

            // Ensure scale fits in finite FP16 and keeps offset = w_min / scale within FP16 range.
            // For constant non-zero groups (range == 0), floor at smallest positive FP16 normal (2^-14)
            // so scale stays normal with full 10-bit mantissa precision and no FTZ sensitivity.
            constexpr float kMinNormalF16 = 6.103515625e-5f; // 2^-14 (0x0400)
            const float range = w_max - w_min;
            float scale_f = (range > 0.0f) ? std::max(range / 15.0f, 1e-7f) : kMinNormalF16;
            const float abs_min = std::fabs(w_min);
            if (abs_min > kMaxF16 * scale_f) {
                scale_f = abs_min / kMaxF16;
            }
            if (scale_f > kMaxF16) scale_f = kMaxF16;

            uint16_t sc_h = f32_to_f16(scale_f);
            float sc = f16_to_f32(sc_h);
            // Bump underflow to smallest positive FP16 subnormal (or clamp overflow to max finite FP16).
            if (!(sc > 0.0f) || !std::isfinite(sc)) {
                sc_h = (scale_f > kMaxF16) ? 0x7BFFu : 0x0001u;
                sc = f16_to_f32(sc_h);
            }

            float off_f = std::clamp(w_min / sc, -kMaxF16, kMaxF16);
            const uint16_t off_h = f32_to_f16(off_f);
            const float off = f16_to_f32(off_h);
            const float inv_sc = 1.0f / sc;

            out_scale_t[t_idx] = sc_h;
            out_offset_t[t_idx] = off_h;

            for (int j = 0; j < 128; ++j) {
                const float q0f = wbuf[2 * j] * inv_sc - off;
                const float q1f = wbuf[2 * j + 1] * inv_sc - off;
                const int q0 = std::clamp(static_cast<int>(std::lrintf(q0f)), 0, 15);
                const int q1 = std::clamp(static_cast<int>(std::lrintf(q1f)), 0, 15);
                g_dst[j] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
    }
}

} // namespace muse_q4_detail

// Quantize a row-major BF16 matrix [N, K] into Muse fractional_q4 (group_size=256) with
// transposed [K/256, N] FP16 scale and offset arrays matching load_muse_linear().
// Pass num_threads <= 0 to auto-select from hardware concurrency (capped at 16).
inline void quantize_bf16_to_fractional_q4_g256(const uint16_t* src_bf16,
                                                int N, int K,
                                                std::vector<uint8_t>& out_packed,
                                                std::vector<uint16_t>& out_scale_t,
                                                std::vector<uint16_t>& out_offset_t,
                                                int num_threads = 0) {
    if (N <= 0 || K <= 0 || (K % 256) != 0) {
        throw std::invalid_argument("quantize_bf16_to_fractional_q4_g256: invalid shape (K must be > 0 and divisible by 256)");
    }
    const int G = K / 256;
    out_packed.resize(static_cast<size_t>(N) * static_cast<size_t>(K / 2));
    out_scale_t.resize(static_cast<size_t>(G) * static_cast<size_t>(N));
    out_offset_t.resize(static_cast<size_t>(G) * static_cast<size_t>(N));

    int nt = num_threads;
    if (nt <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        nt = static_cast<int>(hw > 0 ? std::min(hw, 16u) : 4u);
    }
    // Avoid spawning threads for tiny matrices.
    if (N < 64 || static_cast<size_t>(N) * static_cast<size_t>(K) < 262144u) nt = 1;
    nt = std::clamp(nt, 1, N);

    if (nt == 1) {
        muse_q4_detail::quantize_row_range(src_bf16, N, K, G, 0, N,
                                           out_packed.data(), out_scale_t.data(), out_offset_t.data());
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) {
        const int r0 = (t * N) / nt;
        const int r1 = ((t + 1) * N) / nt;
        workers.emplace_back([&, r0, r1] {
            muse_q4_detail::quantize_row_range(src_bf16, N, K, G, r0, r1,
                                               out_packed.data(), out_scale_t.data(), out_offset_t.data());
        });
    }
    muse_q4_detail::quantize_row_range(src_bf16, N, K, G, 0, N / nt,
                                       out_packed.data(), out_scale_t.data(), out_offset_t.data());
    for (auto& th : workers) th.join();
}

// Reference dequantizer for unit tests (matches packed_quant_config.json with transposed [K/256, N] scales/offsets).
inline void dequantize_fractional_q4_g256_transposed(const uint8_t* packed,
                                                     const uint16_t* scale_t,
                                                     const uint16_t* offset_t,
                                                     int N, int K,
                                                     std::vector<float>& out_f32) {
    if (N <= 0 || K <= 0 || (K % 256) != 0) {
        throw std::invalid_argument("dequantize_fractional_q4_g256_transposed: invalid shape");
    }
    const int G = K / 256;
    out_f32.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (int r = 0; r < N; ++r) {
        const uint8_t* row_p = packed + static_cast<size_t>(r) * static_cast<size_t>(K / 2);
        float* row_o = out_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
        for (int g = 0; g < G; ++g) {
            const size_t t_idx = static_cast<size_t>(g) * static_cast<size_t>(N) + static_cast<size_t>(r);
            const float sc = muse_q4_detail::f16_to_f32(scale_t[t_idx]);
            const float off = muse_q4_detail::f16_to_f32(offset_t[t_idx]);
            for (int j = 0; j < 128; ++j) {
                const uint8_t b = row_p[static_cast<size_t>(g) * 128u + static_cast<size_t>(j)];
                const float q0 = static_cast<float>(b & 0x0Fu);
                const float q1 = static_cast<float>(b >> 4);
                row_o[static_cast<size_t>(g) * 256u + static_cast<size_t>(2 * j)] = (q0 + off) * sc;
                row_o[static_cast<size_t>(g) * 256u + static_cast<size_t>(2 * j + 1)] = (q1 + off) * sc;
            }
        }
    }
}

} // namespace xe2
