// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Opt-in CPU+GPU hybrid cold-expert MoE offload (XE_MOE_CPU_COLD=1|fast, default OFF).
//
// When a decode/verify step (M <= 8) misses in the VRAM expert cache (--moe-cache-slots) for an
// XeBit3 (3b/3b), XeBit4.3 (3b/4b), or XeBit4 (4b/4b) expert that is already resident in host RAM
// (full mirror or Tier-2 host cache), evaluating that cold expert on the host CPU in parallel with
// the GPU's shared + hot routed experts avoids VRAM eviction and cuts PCIe traffic by ~300-400x
// (4 KiB BF16 output vs 1.21-1.61 MiB expert weight transfer).
//
// Pure host C++20 (no Level Zero dependency), so CPU unit tests cover parsers, exact math,
// SIMD/scalar parity, promotion policy, and thread-pool concurrency directly.

#include "adaptive_wait.hpp"
#include "qwen4_moe_cpu_cold_exl3.hpp"
#include "exl3_cpu_cold_avx2_fast.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define XE2_CPU_COLD_X86_SIMD 1
#if defined(__clang__)
#if __clang_major__ >= 9
#define XE2_CPU_COLD_HAS_AVX512VNNI_TARGET 1
#endif
#elif defined(__GNUC__)
#if __GNUC__ >= 9
#define XE2_CPU_COLD_HAS_AVX512VNNI_TARGET 1
#endif
#endif
#endif

namespace xe2 {

enum class CpuColdMoeMode {
    Off = 0,
    ExactW4A15 = 1, // 2-pass vpmaddubsw / dpbusd (15-bit signed activations, rel_L2 ~ 3.8e-5)
    FastW4A8 = 2    // 1-pass vpmaddubsw / dpbusd (8-bit signed activations)
};

inline const char* cpu_cold_moe_mode_name(CpuColdMoeMode m) noexcept {
    switch (m) {
        case CpuColdMoeMode::ExactW4A15: return "exact";
        case CpuColdMoeMode::FastW4A8:   return "fast";
        default:                         return "off";
    }
}

enum class CpuColdIsa {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
    Avx512Vnni = 3
};

inline const char* cpu_cold_isa_name(CpuColdIsa isa) noexcept {
    switch (isa) {
        case CpuColdIsa::Avx512Vnni: return "avx512vnni";
        case CpuColdIsa::Avx2:       return "avx2";
        case CpuColdIsa::Scalar:     return "scalar";
        default:                     return "auto";
    }
}

inline CpuColdIsa detect_cpu_cold_isa() noexcept {
#if defined(XE2_CPU_COLD_X86_SIMD)
    static const CpuColdIsa detected = []() noexcept -> CpuColdIsa {
#if defined(__GNUC__) && !defined(__clang__)
        __builtin_cpu_init();
#endif
#if defined(XE2_CPU_COLD_HAS_AVX512VNNI_TARGET)
        if (__builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl")) {
            return CpuColdIsa::Avx512Vnni;
        }
#endif
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            return CpuColdIsa::Avx2;
        }
        return CpuColdIsa::Scalar;
    }();
    return detected;
#else
    return CpuColdIsa::Scalar;
#endif
}

inline CpuColdIsa resolve_cpu_cold_isa(CpuColdIsa requested) noexcept {
    if (requested == CpuColdIsa::Auto) return detect_cpu_cold_isa();
#if defined(XE2_CPU_COLD_X86_SIMD)
    const CpuColdIsa hw = detect_cpu_cold_isa();
    if (requested == CpuColdIsa::Avx512Vnni && hw == CpuColdIsa::Avx512Vnni) return CpuColdIsa::Avx512Vnni;
    if (requested == CpuColdIsa::Avx2 && (hw == CpuColdIsa::Avx2 || hw == CpuColdIsa::Avx512Vnni)) return CpuColdIsa::Avx2;
#endif
    return CpuColdIsa::Scalar;
}

// Strict decimal non-negative integer parser (digits only, no whitespace/signs/suffixes).
inline bool cpu_cold_parse_strict_uint(const char* raw, int64_t& out) noexcept {
    if (raw == nullptr || raw[0] == '\0') return false;
    int64_t val = 0;
    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        if (val > 1000000000LL) return false;
        val = val * 10 + (*p - '0');
    }
    out = val;
    return true;
}

inline CpuColdMoeMode parse_cpu_cold_moe_mode(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return CpuColdMoeMode::Off;
    if (std::strcmp(raw, "1") == 0) return CpuColdMoeMode::ExactW4A15;
    if (std::strcmp(raw, "fast") == 0) return CpuColdMoeMode::FastW4A8;
    throw std::runtime_error("Fail-closed: XE_MOE_CPU_COLD must be 0, 1, or fast (got '" + std::string(raw) + "')");
}

inline int parse_cpu_cold_moe_promote(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return 2;
    int64_t v = -1;
    if (!cpu_cold_parse_strict_uint(raw, v) || v < 0 || v > 1000000LL) {
        throw std::runtime_error("Fail-closed: XE_MOE_CPU_COLD_PROMOTE must be 0 or 1..1000000 (got '" +
                                 std::string(raw) + "')");
    }
    return static_cast<int>(v);
}

inline int default_cpu_cold_moe_threads(unsigned hw_concurrency = std::thread::hardware_concurrency()) noexcept {
    const int half = static_cast<int>(hw_concurrency / 2u);
    return std::min<int>(std::max<int>(1, half), 8);
}

inline int parse_cpu_cold_moe_threads(const char* raw, unsigned hw_concurrency = std::thread::hardware_concurrency()) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) {
        return default_cpu_cold_moe_threads(hw_concurrency);
    }
    int64_t v = -1;
    if (!cpu_cold_parse_strict_uint(raw, v) || v < 1 || v > 16) {
        throw std::runtime_error("Fail-closed: XE_MOE_CPU_COLD_THREADS must be 0 (auto) or 1..16 (got '" +
                                 std::string(raw) + "')");
    }
    return static_cast<int>(v);
}

struct CpuColdMoeConfig {
    CpuColdMoeMode mode = CpuColdMoeMode::Off;
    int promote_thresh = 2;
    int threads = 1;
};

inline CpuColdMoeConfig parse_cpu_cold_moe_config(const char* mode_raw, const char* promote_raw,
                                                  const char* threads_raw,
                                                  unsigned hw_concurrency = std::thread::hardware_concurrency()) {
    CpuColdMoeConfig cfg;
    cfg.mode = parse_cpu_cold_moe_mode(mode_raw);
    cfg.promote_thresh = parse_cpu_cold_moe_promote(promote_raw);
    cfg.threads = parse_cpu_cold_moe_threads(threads_raw, hw_concurrency);
    return cfg;
}

inline CpuColdMoeConfig parse_cpu_cold_moe_config_from_env() {
    return parse_cpu_cold_moe_config(std::getenv("XE_MOE_CPU_COLD"),
                                     std::getenv("XE_MOE_CPU_COLD_PROMOTE"),
                                     std::getenv("XE_MOE_CPU_COLD_THREADS"));
}

// Maximum routed experts per token supported by GPU routed-expert kernels (Q4_TOPK_MAX = 16).
// Covers both Qwen4-35B-A3B (E=256, top_k=8) and Qwen3.8-Flash-Next (E=512, top_k=10).
inline constexpr int kCpuColdMaxTopK = 16;
inline constexpr int kCpuColdMaxPairs = 128;

inline constexpr bool cpu_cold_moe_layer_eligible(int gu_bits, int dn_bits, bool gu_i8, bool dn_i8,
                                                  int top_k, int H, int I, int gu_K, int gu_N, int dn_N) noexcept {
    return (gu_bits == 3 || gu_bits == 4) && (dn_bits == 3 || dn_bits == 4) &&
           !gu_i8 && !dn_i8 &&
           top_k >= 1 && top_k <= kCpuColdMaxTopK &&
           H > 0 && (H & 127) == 0 &&
           I > 0 && (I & 127) == 0 &&
           gu_K == H && gu_N == 2 * I && dn_N == H;
}

inline constexpr bool cpu_cold_exl3_bits2_supported(int bits2) noexcept {
    return q4_cpu_cold_exl3_bits2_ok(bits2);
}

inline constexpr bool cpu_cold_exl3_layer_eligible(int bg, int bu, int bd, int top_k, int H, int I) noexcept {
    return cpu_cold_exl3_bits2_supported(bg) &&
           cpu_cold_exl3_bits2_supported(bu) &&
           cpu_cold_exl3_bits2_supported(bd) &&
           top_k >= 1 && top_k <= kCpuColdMaxTopK &&
           H > 0 && (H & 127) == 0 &&
           I > 0 && (I & 127) == 0;
}

inline constexpr bool cpu_cold_moe_step_eligible(int M, int step_decode_rows, int top_k) noexcept {
    return M >= 1 && M <= 8 && M <= step_decode_rows &&
           top_k >= 1 && top_k <= kCpuColdMaxTopK &&
           M * top_k <= kCpuColdMaxPairs;
}

// =========================================================================
// Exact BF16 / FWHT-128 / XeBit4 Math Primitives
// =========================================================================

inline uint16_t cpu_cold_f32_to_bf16_rtne(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float cpu_cold_bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Matches qwen4_fwht128_bf16 in kernels/qwen4_moe_kernels.cl:
//   v[i] = bf16_to_f32(in[base + i]) * (float)signs[base + i]
//   7-stage in-order FWHT-128 butterfly, scaled by 1/sqrt(128) = 0.088388347648f, rounded to BF16.
inline void cpu_cold_fwht128_signed_bf16_to_f32(const uint16_t* in, const int8_t* signs, float* out, int K) noexcept {
    constexpr float kInvSqrt128 = 0.088388347648f;
    for (int base = 0; base < K; base += 128) {
        float v[128];
        if (signs != nullptr) {
            for (int i = 0; i < 128; ++i) {
                v[i] = cpu_cold_bf16_to_f32(in[base + i]) * static_cast<float>(signs[base + i]);
            }
        } else {
            for (int i = 0; i < 128; ++i) {
                v[i] = cpu_cold_bf16_to_f32(in[base + i]);
            }
        }
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    const float a = v[i + j];
                    const float b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) {
            out[base + i] = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(v[i] * kInvSqrt128));
        }
    }
}

struct CpuColdQuantXGroup {
    uint32_t q_hi[4];
    uint32_t q_lo[4];
    int32_t  bias_hi;
    int32_t  bias_lo;
    float    sx_hi;
    float    sx_lo;
};

inline void cpu_cold_quantize_x_groups_f32(const float* x_rot, CpuColdQuantXGroup* qg, int K) noexcept {
    const int ng = K / 16;
    for (int g = 0; g < ng; ++g) {
        const float* xg = x_rot + g * 16;
        float mx = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const float a = std::fabs(xg[i]);
            if (a > mx) mx = a;
        }
        const float sx = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
        const float inv_sx = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
        const float inv_lo = inv_sx * 128.0f;
        int8_t hi[16], lo[16];
        int32_t sum_hi = 0, sum_lo = 0;
        for (int i = 0; i < 16; ++i) {
            int qh = static_cast<int>(std::lrintf(xg[i] * inv_sx));
            qh = std::max(-127, std::min(127, qh));
            int ql = static_cast<int>(std::lrintf((xg[i] - static_cast<float>(qh) * sx) * inv_lo));
            ql = std::max(-64, std::min(64, ql));
            hi[i] = static_cast<int8_t>(qh);
            lo[i] = static_cast<int8_t>(ql);
            sum_hi += qh;
            sum_lo += ql;
        }
        std::memcpy(&qg[g].q_hi[0], &hi[0], 4);
        std::memcpy(&qg[g].q_hi[1], &hi[4], 4);
        std::memcpy(&qg[g].q_hi[2], &hi[8], 4);
        std::memcpy(&qg[g].q_hi[3], &hi[12], 4);
        std::memcpy(&qg[g].q_lo[0], &lo[0], 4);
        std::memcpy(&qg[g].q_lo[1], &lo[4], 4);
        std::memcpy(&qg[g].q_lo[2], &lo[8], 4);
        std::memcpy(&qg[g].q_lo[3], &lo[12], 4);
        qg[g].bias_hi = 8 * sum_hi;
        qg[g].bias_lo = 8 * sum_lo;
        qg[g].sx_hi = sx;
        qg[g].sx_lo = sx * (1.0f / 128.0f);
    }
}

inline void cpu_cold_quantize_x_groups_bf16(const uint16_t* x_rot_bf16, CpuColdQuantXGroup* qg, int K) noexcept {
    const int ng = K / 16;
    for (int g = 0; g < ng; ++g) {
        float xg[16];
        float mx = 0.0f;
        for (int i = 0; i < 16; ++i) {
            xg[i] = cpu_cold_bf16_to_f32(x_rot_bf16[g * 16 + i]);
            const float a = std::fabs(xg[i]);
            if (a > mx) mx = a;
        }
        const float sx = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
        const float inv_sx = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
        const float inv_lo = inv_sx * 128.0f;
        int8_t hi[16], lo[16];
        int32_t sum_hi = 0, sum_lo = 0;
        for (int i = 0; i < 16; ++i) {
            int qh = static_cast<int>(std::lrintf(xg[i] * inv_sx));
            qh = std::max(-127, std::min(127, qh));
            int ql = static_cast<int>(std::lrintf((xg[i] - static_cast<float>(qh) * sx) * inv_lo));
            ql = std::max(-64, std::min(64, ql));
            hi[i] = static_cast<int8_t>(qh);
            lo[i] = static_cast<int8_t>(ql);
            sum_hi += qh;
            sum_lo += ql;
        }
        std::memcpy(&qg[g].q_hi[0], &hi[0], 4);
        std::memcpy(&qg[g].q_hi[1], &hi[4], 4);
        std::memcpy(&qg[g].q_hi[2], &hi[8], 4);
        std::memcpy(&qg[g].q_hi[3], &hi[12], 4);
        std::memcpy(&qg[g].q_lo[0], &lo[0], 4);
        std::memcpy(&qg[g].q_lo[1], &lo[4], 4);
        std::memcpy(&qg[g].q_lo[2], &lo[8], 4);
        std::memcpy(&qg[g].q_lo[3], &lo[12], 4);
        qg[g].bias_hi = 8 * sum_hi;
        qg[g].bias_lo = 8 * sum_lo;
        qg[g].sx_hi = sx;
        qg[g].sx_lo = sx * (1.0f / 128.0f);
    }
}

// Scalar K-slice XeBit4 GEMV (portable fallback + tail handler).
template <bool TwoPass>
inline void cpu_cold_xebit4_gemv_kslice_scalar_range(const CpuColdQuantXGroup* __restrict__ qg,
                                                     const uint32_t* __restrict__ W,
                                                     const uint16_t* __restrict__ U,
                                                     float* __restrict__ part_out,
                                                     int N, int n_begin, int n_end,
                                                     int kb_begin, int kb_end) noexcept {
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const uint16_t* up_base = U + static_cast<size_t>(kb) * N;
        for (int g = 0; g < 4; ++g) {
            const CpuColdQuantXGroup& q = qg[kb * 4 + g];
            int8_t hi[16], lo[16];
            std::memcpy(&hi[0], &q.q_hi[0], 4);
            std::memcpy(&hi[4], &q.q_hi[1], 4);
            std::memcpy(&hi[8], &q.q_hi[2], 4);
            std::memcpy(&hi[12], &q.q_hi[3], 4);
            if constexpr (TwoPass) {
                std::memcpy(&lo[0], &q.q_lo[0], 4);
                std::memcpy(&lo[4], &q.q_lo[1], 4);
                std::memcpy(&lo[8], &q.q_lo[2], 4);
                std::memcpy(&lo[12], &q.q_lo[3], 4);
            }
            const uint32_t* wpa = W + static_cast<size_t>(kb * 8 + 2 * g) * N;
            const uint32_t* wpb = W + static_cast<size_t>(kb * 8 + 2 * g + 1) * N;
            const int ush = 4 * g;

            for (int n = n_begin; n < n_end; ++n) {
                const uint32_t wa = wpa[n];
                const uint32_t wb = wpb[n];
                int32_t dh = 0;
                int32_t dl = 0;
                for (int l = 0; l < 4; ++l) {
                    const int32_t w0 = static_cast<int32_t>((wa >> (l * 8)) & 0xFu);
                    const int32_t w1 = static_cast<int32_t>((wa >> (l * 8 + 4)) & 0xFu);
                    const int32_t w2 = static_cast<int32_t>((wb >> (l * 8)) & 0xFu);
                    const int32_t w3 = static_cast<int32_t>((wb >> (l * 8 + 4)) & 0xFu);
                    dh += w0 * hi[l] + w1 * hi[4 + l] + w2 * hi[8 + l] + w3 * hi[12 + l];
                    if constexpr (TwoPass) {
                        dl += w0 * lo[l] + w1 * lo[4 + l] + w2 * lo[8 + l] + w3 * lo[12 + l];
                    }
                }
                const int32_t dot_hi = dh - q.bias_hi;
                const int32_t sc_i = static_cast<int32_t>(((up_base[n] >> ush) & 0xFu) + 1u);
                if constexpr (!TwoPass) {
                    part_out[n] = std::fma(static_cast<float>(dot_hi * sc_i), q.sx_hi, part_out[n]);
                } else {
                    const int32_t dot_lo = dl - q.bias_lo;
                    const int32_t comb = (dot_hi << 7) + dot_lo;
                    part_out[n] = std::fma(static_cast<float>(comb) * q.sx_lo, static_cast<float>(sc_i), part_out[n]);
                }
            }
        }
    }
}

template <bool TwoPass>
inline void cpu_cold_xebit4_gemv_kslice_scalar(const CpuColdQuantXGroup* __restrict__ qg,
                                               const uint32_t* __restrict__ W,
                                               const uint16_t* __restrict__ U,
                                               float* __restrict__ part_out,
                                               int N, int kb_begin, int kb_end) noexcept {
    std::memset(part_out, 0, static_cast<size_t>(N) * sizeof(float));
    cpu_cold_xebit4_gemv_kslice_scalar_range<TwoPass>(qg, W, U, part_out, N, 0, N, kb_begin, kb_end);
}

#if defined(XE2_CPU_COLD_X86_SIMD)

template <bool TwoPass>
__attribute__((target("avx2,fma")))
inline void cpu_cold_xebit4_gemv_kslice_avx2(const CpuColdQuantXGroup* __restrict__ qg,
                                             const uint32_t* __restrict__ W,
                                             const uint16_t* __restrict__ U,
                                             float* __restrict__ part_out,
                                             int N, int kb_begin, int kb_end) noexcept {
    std::memset(part_out, 0, static_cast<size_t>(N) * sizeof(float));
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i mask_u  = _mm256_set1_epi32(0xF);
    const __m256i ones16  = _mm256_set1_epi16(1);
    const __m256i ones32  = _mm256_set1_epi32(1);
    const int n_vec = N & ~15;

    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const uint16_t* up_base = U + static_cast<size_t>(kb) * N;
        for (int g = 0; g < 4; ++g) {
            const CpuColdQuantXGroup& q = qg[kb * 4 + g];
            const __m256i x0 = _mm256_set1_epi32(static_cast<int>(q.q_hi[0]));
            const __m256i x1 = _mm256_set1_epi32(static_cast<int>(q.q_hi[1]));
            const __m256i x2 = _mm256_set1_epi32(static_cast<int>(q.q_hi[2]));
            const __m256i x3 = _mm256_set1_epi32(static_cast<int>(q.q_hi[3]));
            const __m256i bh = _mm256_set1_epi32(q.bias_hi);
            const __m256  sh = _mm256_set1_ps(q.sx_hi);

            const __m256i lx0 = _mm256_set1_epi32(static_cast<int>(q.q_lo[0]));
            const __m256i lx1 = _mm256_set1_epi32(static_cast<int>(q.q_lo[1]));
            const __m256i lx2 = _mm256_set1_epi32(static_cast<int>(q.q_lo[2]));
            const __m256i lx3 = _mm256_set1_epi32(static_cast<int>(q.q_lo[3]));
            const __m256i bl  = _mm256_set1_epi32(q.bias_lo);
            const __m256  sl  = _mm256_set1_ps(q.sx_lo);
            (void)lx0; (void)lx1; (void)lx2; (void)lx3; (void)bl; (void)sl; (void)sh;

            const uint32_t* wpa = W + static_cast<size_t>(kb * 8 + 2 * g) * N;
            const uint32_t* wpb = W + static_cast<size_t>(kb * 8 + 2 * g + 1) * N;
            const int ush = 4 * g;

            for (int off = 0; off < n_vec; off += 16) {
                for (int o = off; o < off + 16; o += 8) {
                    const __m256i wa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wpa + o));
                    const __m256i wb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wpb + o));
                    const __m256i uv = _mm256_cvtepu16_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(up_base + o)));

                    const __m256i wa_lo = _mm256_and_si256(wa, mask_0f);
                    const __m256i wa_hi = _mm256_and_si256(_mm256_srli_epi16(wa, 4), mask_0f);
                    const __m256i wb_lo = _mm256_and_si256(wb, mask_0f);
                    const __m256i wb_hi = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_0f);

                    const __m256i s01 = _mm256_add_epi16(_mm256_maddubs_epi16(wa_lo, x0),
                                                         _mm256_maddubs_epi16(wa_hi, x1));
                    const __m256i s23 = _mm256_add_epi16(_mm256_maddubs_epi16(wb_lo, x2),
                                                         _mm256_maddubs_epi16(wb_hi, x3));
                    const __m256i dot_hi = _mm256_sub_epi32(
                        _mm256_madd_epi16(_mm256_add_epi16(s01, s23), ones16), bh);
                    const __m256i sc_i = _mm256_add_epi32(
                        _mm256_and_si256(_mm256_srli_epi32(uv, ush), mask_u), ones32);
                    __m256 acc = _mm256_loadu_ps(part_out + o);
                    if constexpr (!TwoPass) {
                        const __m256i prod = _mm256_mullo_epi32(dot_hi, sc_i);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), sh, acc);
                    } else {
                        const __m256i l01 = _mm256_add_epi16(_mm256_maddubs_epi16(wa_lo, lx0),
                                                             _mm256_maddubs_epi16(wa_hi, lx1));
                        const __m256i l23 = _mm256_add_epi16(_mm256_maddubs_epi16(wb_lo, lx2),
                                                             _mm256_maddubs_epi16(wb_hi, lx3));
                        const __m256i dot_lo = _mm256_sub_epi32(
                            _mm256_madd_epi16(_mm256_add_epi16(l01, l23), ones16), bl);
                        const __m256i comb = _mm256_add_epi32(_mm256_slli_epi32(dot_hi, 7), dot_lo);
                        const __m256 sc_f = _mm256_cvtepi32_ps(sc_i);
                        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(comb), sl), sc_f, acc);
                    }
                    _mm256_storeu_ps(part_out + o, acc);
                }
            }
        }
    }
    if (n_vec < N) {
        cpu_cold_xebit4_gemv_kslice_scalar_range<TwoPass>(qg, W, U, part_out, N, n_vec, N, kb_begin, kb_end);
    }
}

#if defined(XE2_CPU_COLD_HAS_AVX512VNNI_TARGET)
template <bool TwoPass>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline void cpu_cold_xebit4_gemv_kslice_avx512vnni(const CpuColdQuantXGroup* __restrict__ qg,
                                                   const uint32_t* __restrict__ W,
                                                   const uint16_t* __restrict__ U,
                                                   float* __restrict__ part_out,
                                                   int N, int kb_begin, int kb_end) noexcept {
    std::memset(part_out, 0, static_cast<size_t>(N) * sizeof(float));
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512i mask_u  = _mm512_set1_epi32(0xF);
    const __m512i ones32  = _mm512_set1_epi32(1);
    const __m512i zero512 = _mm512_setzero_si512();
    const int n_vec = N & ~15;

    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const uint16_t* up_base = U + static_cast<size_t>(kb) * N;
        for (int g = 0; g < 4; ++g) {
            const CpuColdQuantXGroup& q = qg[kb * 4 + g];
            const __m512i x0 = _mm512_set1_epi32(static_cast<int>(q.q_hi[0]));
            const __m512i x1 = _mm512_set1_epi32(static_cast<int>(q.q_hi[1]));
            const __m512i x2 = _mm512_set1_epi32(static_cast<int>(q.q_hi[2]));
            const __m512i x3 = _mm512_set1_epi32(static_cast<int>(q.q_hi[3]));
            const __m512i bh = _mm512_set1_epi32(q.bias_hi);
            const __m512  sh = _mm512_set1_ps(q.sx_hi);

            const __m512i lx0 = _mm512_set1_epi32(static_cast<int>(q.q_lo[0]));
            const __m512i lx1 = _mm512_set1_epi32(static_cast<int>(q.q_lo[1]));
            const __m512i lx2 = _mm512_set1_epi32(static_cast<int>(q.q_lo[2]));
            const __m512i lx3 = _mm512_set1_epi32(static_cast<int>(q.q_lo[3]));
            const __m512i bl  = _mm512_set1_epi32(q.bias_lo);
            const __m512  sl  = _mm512_set1_ps(q.sx_lo);
            (void)lx0; (void)lx1; (void)lx2; (void)lx3; (void)bl; (void)sl; (void)sh;

            const uint32_t* wpa = W + static_cast<size_t>(kb * 8 + 2 * g) * N;
            const uint32_t* wpb = W + static_cast<size_t>(kb * 8 + 2 * g + 1) * N;
            const int ush = 4 * g;

            for (int off = 0; off < n_vec; off += 16) {
                const __m512i wa = _mm512_loadu_si512(reinterpret_cast<const void*>(wpa + off));
                const __m512i wb = _mm512_loadu_si512(reinterpret_cast<const void*>(wpb + off));
                const __m512i uv = _mm512_cvtepu16_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(up_base + off)));

                const __m512i wa_lo = _mm512_and_si512(wa, mask_0f);
                const __m512i wa_hi = _mm512_and_si512(_mm512_srli_epi16(wa, 4), mask_0f);
                const __m512i wb_lo = _mm512_and_si512(wb, mask_0f);
                const __m512i wb_hi = _mm512_and_si512(_mm512_srli_epi16(wb, 4), mask_0f);

                __m512i d = _mm512_dpbusd_epi32(zero512, wa_lo, x0);
                d = _mm512_dpbusd_epi32(d, wa_hi, x1);
                d = _mm512_dpbusd_epi32(d, wb_lo, x2);
                d = _mm512_dpbusd_epi32(d, wb_hi, x3);
                const __m512i dot_hi = _mm512_sub_epi32(d, bh);
                const __m512i sc_i = _mm512_add_epi32(
                    _mm512_and_si512(_mm512_srli_epi32(uv, ush), mask_u), ones32);
                __m512 acc = _mm512_loadu_ps(part_out + off);
                if constexpr (!TwoPass) {
                    const __m512i prod = _mm512_mullo_epi32(dot_hi, sc_i);
                    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), sh, acc);
                } else {
                    __m512i dl = _mm512_dpbusd_epi32(zero512, wa_lo, lx0);
                    dl = _mm512_dpbusd_epi32(dl, wa_hi, lx1);
                    dl = _mm512_dpbusd_epi32(dl, wb_lo, lx2);
                    dl = _mm512_dpbusd_epi32(dl, wb_hi, lx3);
                    const __m512i dot_lo = _mm512_sub_epi32(dl, bl);
                    const __m512i comb = _mm512_add_epi32(_mm512_slli_epi32(dot_hi, 7), dot_lo);
                    const __m512 sc_f = _mm512_cvtepi32_ps(sc_i);
                    acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(comb), sl), sc_f, acc);
                }
                _mm512_storeu_ps(part_out + off, acc);
            }
        }
    }
    if (n_vec < N) {
        cpu_cold_xebit4_gemv_kslice_scalar_range<TwoPass>(qg, W, U, part_out, N, n_vec, N, kb_begin, kb_end);
    }
}
#endif // XE2_CPU_COLD_HAS_AVX512VNNI_TARGET
#endif // XE2_CPU_COLD_X86_SIMD

template <bool TwoPass>
inline void cpu_cold_xebit4_gemv_kslice(CpuColdIsa isa,
                                        const CpuColdQuantXGroup* __restrict__ qg,
                                        const uint32_t* __restrict__ W,
                                        const uint16_t* __restrict__ U,
                                        float* __restrict__ part_out,
                                        int N, int kb_begin, int kb_end) noexcept {
#if defined(XE2_CPU_COLD_X86_SIMD)
#if defined(XE2_CPU_COLD_HAS_AVX512VNNI_TARGET)
    if (isa == CpuColdIsa::Avx512Vnni) {
        cpu_cold_xebit4_gemv_kslice_avx512vnni<TwoPass>(qg, W, U, part_out, N, kb_begin, kb_end);
        return;
    }
#endif
    if (isa == CpuColdIsa::Avx2) {
        cpu_cold_xebit4_gemv_kslice_avx2<TwoPass>(qg, W, U, part_out, N, kb_begin, kb_end);
        return;
    }
#else
    (void)isa;
#endif
    cpu_cold_xebit4_gemv_kslice_scalar<TwoPass>(qg, W, U, part_out, N, kb_begin, kb_end);
}

// =========================================================================
// Exact XeBit3 GEMV K-Slice Kernels (Scalar / AVX2 / AVX-512 VNNI)
//   Matches qwen4_moe_x3_gu_silu_prerot[_fast] and qwen4_moe_x3_down_red_prerot[_fast]
//   bit-for-bit:
//     - W (q_pack): [3*(K/32), N] uint32; per 32-K pair (2 groups of 16):
//         row 0 = lo0 (2-bit LSBs of group 0, bits 2*r..2*r+1 for r=0..15)
//         row 1 = lo1 (2-bit LSBs of group 1, bits 2*r..2*r+1 for r=0..15)
//         row 2 = hi  (1-bit MSBs: bits 0..15 for group 0, bits 16..31 for group 1)
//       q[r] = ((lo >> (2*r)) & 3) | (((hi16 >> r) & 1) << 2) in [0..7], signed = q[r] - 4.
//     - U (u_pack): [K/64, N] uint16 (4 x 4-bit scales ((u >> 4*g) & 0xF) + 1).
// =========================================================================

inline void cpu_cold_transpose_x4x4(const uint32_t in[4], uint32_t out[4]) noexcept {
    uint8_t b[16];
    std::memcpy(&b[0],  &in[0], 4);
    std::memcpy(&b[4],  &in[1], 4);
    std::memcpy(&b[8],  &in[2], 4);
    std::memcpy(&b[12], &in[3], 4);
    for (int s = 0; s < 4; ++s) {
        const uint8_t col[4] = {b[s], b[4 + s], b[8 + s], b[12 + s]};
        std::memcpy(&out[s], col, 4);
    }
}

template <bool TwoPass>
inline void cpu_cold_xebit3_gemv_kslice_scalar_range(const CpuColdQuantXGroup* __restrict__ qg,
                                                     const uint32_t* __restrict__ W,
                                                     const uint16_t* __restrict__ U,
                                                     float* __restrict__ part_out,
                                                     int N, int n_begin, int n_end,
                                                     int kb_begin, int kb_end) noexcept {
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const uint16_t* up_base = U + static_cast<size_t>(kb) * N;
        for (int g = 0; g < 4; ++g) {
            const CpuColdQuantXGroup& q = qg[kb * 4 + g];
            int8_t hi[16], lo[16];
            std::memcpy(&hi[0], &q.q_hi[0], 4);
            std::memcpy(&hi[4], &q.q_hi[1], 4);
            std::memcpy(&hi[8], &q.q_hi[2], 4);
            std::memcpy(&hi[12], &q.q_hi[3], 4);
            if constexpr (TwoPass) {
                std::memcpy(&lo[0], &q.q_lo[0], 4);
                std::memcpy(&lo[4], &q.q_lo[1], 4);
                std::memcpy(&lo[8], &q.q_lo[2], 4);
                std::memcpy(&lo[12], &q.q_lo[3], 4);
            }
            const int pair = g >> 1;
            const int sub = g & 1;
            const uint32_t* wplo = W + static_cast<size_t>(kb * 6 + pair * 3 + sub) * N;
            const uint32_t* wphi = W + static_cast<size_t>(kb * 6 + pair * 3 + 2) * N;
            const int hi_sh = sub * 16;
            const int ush = 4 * g;
            const int32_t bias3_hi = q.bias_hi >> 1; // 4 * sum_hi
            const int32_t bias3_lo = q.bias_lo >> 1; // 4 * sum_lo
            (void)bias3_lo;

            for (int n = n_begin; n < n_end; ++n) {
                const uint32_t wlo = wplo[n];
                const uint32_t whi16 = (wphi[n] >> hi_sh) & 0xFFFFu;
                int32_t dh = 0;
                int32_t dl = 0;
                for (int r = 0; r < 16; ++r) {
                    const int32_t qv = static_cast<int32_t>(
                        ((wlo >> (2 * r)) & 3u) | (((whi16 >> r) & 1u) << 2));
                    dh += qv * hi[r];
                    if constexpr (TwoPass) {
                        dl += qv * lo[r];
                    }
                }
                const int32_t dot_hi = dh - bias3_hi;
                const int32_t sc_i = static_cast<int32_t>(((up_base[n] >> ush) & 0xFu) + 1u);
                if constexpr (!TwoPass) {
                    part_out[n] = std::fma(static_cast<float>(dot_hi * sc_i), q.sx_hi, part_out[n]);
                } else {
                    const int32_t dot_lo = dl - bias3_lo;
                    const int32_t comb = (dot_hi << 7) + dot_lo;
                    part_out[n] = std::fma(static_cast<float>(comb) * q.sx_lo, static_cast<float>(sc_i), part_out[n]);
                }
            }
        }
    }
}

template <bool TwoPass>
inline void cpu_cold_xebit3_gemv_kslice_scalar(const CpuColdQuantXGroup* __restrict__ qg,
                                               const uint32_t* __restrict__ W,
                                               const uint16_t* __restrict__ U,
                                               float* __restrict__ part_out,
                                               int N, int kb_begin, int kb_end) noexcept {
    std::memset(part_out, 0, static_cast<size_t>(N) * sizeof(float));
    cpu_cold_xebit3_gemv_kslice_scalar_range<TwoPass>(qg, W, U, part_out, N, 0, N, kb_begin, kb_end);
}

#if defined(XE2_CPU_COLD_X86_SIMD)

template <bool TwoPass>
__attribute__((target("avx2,fma")))
inline void cpu_cold_xebit3_gemv_kslice_avx2(const CpuColdQuantXGroup* __restrict__ qg,
                                             const uint32_t* __restrict__ W,
                                             const uint16_t* __restrict__ U,
                                             float* __restrict__ part_out,
                                             int N, int kb_begin, int kb_end) noexcept {
    std::memset(part_out, 0, static_cast<size_t>(N) * sizeof(float));
    const __m256i mask_03   = _mm256_set1_epi8(0x03);
    const __m256i mask_04   = _mm256_set1_epi8(0x04);
    const __m256i mask_000f = _mm256_set1_epi32(0x000F000F);
    const __m256i mask_0f00 = _mm256_set1_epi32(0x0F000F00);
    const __m256i shuf_even = _mm256_setr_epi32(
        0x01010000, 0x05050404, 0x09090808, 0x0D0D0C0C,
        0x01010000, 0x05050404, 0x09090808, 0x0D0D0C0C);
    const __m256i shuf_odd  = _mm256_setr_epi32(
        0x03030202, 0x07070606, 0x0B0B0A0A, 0x0F0F0E0E,
        0x03030202, 0x07070606, 0x0B0B0A0A, 0x0F0F0E0E);
    const __m256i mask_u    = _mm256_set1_epi32(0xF);
    const __m256i ones16    = _mm256_set1_epi16(1);
    const __m256i ones32    = _mm256_set1_epi32(1);
    const int n_vec = N & ~15;

    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const uint16_t* up_base = U + static_cast<size_t>(kb) * N;
        for (int g = 0; g < 4; ++g) {
            const CpuColdQuantXGroup& q = qg[kb * 4 + g];
            uint32_t t_hi[4], t_lo[4];
            cpu_cold_transpose_x4x4(q.q_hi, t_hi);
            const __m256i x0 = _mm256_set1_epi32(static_cast<int>(t_hi[0]));
            const __m256i x1 = _mm256_set1_epi32(static_cast<int>(t_hi[1]));
            const __m256i x2 = _mm256_set1_epi32(static_cast<int>(t_hi[2]));
            const __m256i x3 = _mm256_set1_epi32(static_cast<int>(t_hi[3]));
            const __m256i bh = _mm256_set1_epi32(q.bias_hi >> 1);
            const __m256  sh = _mm256_set1_ps(q.sx_hi);

            if constexpr (TwoPass) {
                cpu_cold_transpose_x4x4(q.q_lo, t_lo);
            } else {
                t_lo[0] = t_lo[1] = t_lo[2] = t_lo[3] = 0u;
            }
            const __m256i lx0 = _mm256_set1_epi32(static_cast<int>(t_lo[0]));
            const __m256i lx1 = _mm256_set1_epi32(static_cast<int>(t_lo[1]));
            const __m256i lx2 = _mm256_set1_epi32(static_cast<int>(t_lo[2]));
            const __m256i lx3 = _mm256_set1_epi32(static_cast<int>(t_lo[3]));
            const __m256i bl  = _mm256_set1_epi32(q.bias_lo >> 1);
            const __m256  sl  = _mm256_set1_ps(q.sx_lo);
            (void)lx0; (void)lx1; (void)lx2; (void)lx3; (void)bl; (void)sl; (void)sh;

            const int pair = g >> 1;
            const int sub = g & 1;
            const __m256i shuf = (sub == 0) ? shuf_even : shuf_odd;
            const uint32_t* wplo = W + static_cast<size_t>(kb * 6 + pair * 3 + sub) * N;
            const uint32_t* wphi = W + static_cast<size_t>(kb * 6 + pair * 3 + 2) * N;
            const int ush = 4 * g;

            for (int off = 0; off < n_vec; off += 16) {
                for (int o = off; o < off + 16; o += 8) {
                    const __m256i wlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wplo + o));
                    const __m256i whi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wphi + o));
                    const __m256i uv  = _mm256_cvtepu16_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(up_base + o)));

                    const __m256i p  = _mm256_shuffle_epi8(whi, shuf);
                    const __m256i hn = _mm256_or_si256(
                        _mm256_and_si256(p, mask_000f),
                        _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_0f00));

                    const __m256i w0 = _mm256_or_si256(
                        _mm256_and_si256(wlo, mask_03),
                        _mm256_and_si256(_mm256_slli_epi16(hn, 2), mask_04));
                    const __m256i w1 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(wlo, 2), mask_03),
                        _mm256_and_si256(_mm256_slli_epi16(hn, 1), mask_04));
                    const __m256i w2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(wlo, 4), mask_03),
                        _mm256_and_si256(hn, mask_04));
                    const __m256i w3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(wlo, 6), mask_03),
                        _mm256_and_si256(_mm256_srli_epi16(hn, 1), mask_04));

                    const __m256i s01 = _mm256_add_epi16(_mm256_maddubs_epi16(w0, x0),
                                                         _mm256_maddubs_epi16(w1, x1));
                    const __m256i s23 = _mm256_add_epi16(_mm256_maddubs_epi16(w2, x2),
                                                         _mm256_maddubs_epi16(w3, x3));
                    const __m256i dot_hi = _mm256_sub_epi32(
                        _mm256_madd_epi16(_mm256_add_epi16(s01, s23), ones16), bh);
                    const __m256i sc_i = _mm256_add_epi32(
                        _mm256_and_si256(_mm256_srli_epi32(uv, ush), mask_u), ones32);
                    __m256 acc = _mm256_loadu_ps(part_out + o);
                    if constexpr (!TwoPass) {
                        const __m256i prod = _mm256_mullo_epi32(dot_hi, sc_i);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), sh, acc);
                    } else {
                        const __m256i l01 = _mm256_add_epi16(_mm256_maddubs_epi16(w0, lx0),
                                                             _mm256_maddubs_epi16(w1, lx1));
                        const __m256i l23 = _mm256_add_epi16(_mm256_maddubs_epi16(w2, lx2),
                                                             _mm256_maddubs_epi16(w3, lx3));
                        const __m256i dot_lo = _mm256_sub_epi32(
                            _mm256_madd_epi16(_mm256_add_epi16(l01, l23), ones16), bl);
                        const __m256i comb = _mm256_add_epi32(_mm256_slli_epi32(dot_hi, 7), dot_lo);
                        const __m256 sc_f = _mm256_cvtepi32_ps(sc_i);
                        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(comb), sl), sc_f, acc);
                    }
                    _mm256_storeu_ps(part_out + o, acc);
                }
            }
        }
    }
    if (n_vec < N) {
        cpu_cold_xebit3_gemv_kslice_scalar_range<TwoPass>(qg, W, U, part_out, N, n_vec, N, kb_begin, kb_end);
    }
}

#if defined(XE2_CPU_COLD_HAS_AVX512VNNI_TARGET)
template <bool TwoPass>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline void cpu_cold_xebit3_gemv_kslice_avx512vnni(const CpuColdQuantXGroup* __restrict__ qg,
                                                   const uint32_t* __restrict__ W,
                                                   const uint16_t* __restrict__ U,
                                                   float* __restrict__ part_out,
                                                   int N, int kb_begin, int kb_end) noexcept {
    std::memset(part_out, 0, static_cast<size_t>(N) * sizeof(float));
    const __m512i mask_03   = _mm512_set1_epi8(0x03);
    const __m512i mask_04   = _mm512_set1_epi8(0x04);
    const __m512i mask_000f = _mm512_set1_epi32(0x000F000F);
    const __m512i mask_0f00 = _mm512_set1_epi32(0x0F000F00);
    const __m512i shuf_even = _mm512_set4_epi32(0x0D0D0C0C, 0x09090808, 0x05050404, 0x01010000);
    const __m512i shuf_odd  = _mm512_set4_epi32(0x0F0F0E0E, 0x0B0B0A0A, 0x07070606, 0x03030202);
    const __m512i mask_u    = _mm512_set1_epi32(0xF);
    const __m512i ones32    = _mm512_set1_epi32(1);
    const __m512i zero512   = _mm512_setzero_si512();
    const int n_vec = N & ~15;

    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const uint16_t* up_base = U + static_cast<size_t>(kb) * N;
        for (int g = 0; g < 4; ++g) {
            const CpuColdQuantXGroup& q = qg[kb * 4 + g];
            uint32_t t_hi[4], t_lo[4];
            cpu_cold_transpose_x4x4(q.q_hi, t_hi);
            const __m512i x0 = _mm512_set1_epi32(static_cast<int>(t_hi[0]));
            const __m512i x1 = _mm512_set1_epi32(static_cast<int>(t_hi[1]));
            const __m512i x2 = _mm512_set1_epi32(static_cast<int>(t_hi[2]));
            const __m512i x3 = _mm512_set1_epi32(static_cast<int>(t_hi[3]));
            const __m512i bh = _mm512_set1_epi32(q.bias_hi >> 1);
            const __m512  sh = _mm512_set1_ps(q.sx_hi);

            if constexpr (TwoPass) {
                cpu_cold_transpose_x4x4(q.q_lo, t_lo);
            } else {
                t_lo[0] = t_lo[1] = t_lo[2] = t_lo[3] = 0u;
            }
            const __m512i lx0 = _mm512_set1_epi32(static_cast<int>(t_lo[0]));
            const __m512i lx1 = _mm512_set1_epi32(static_cast<int>(t_lo[1]));
            const __m512i lx2 = _mm512_set1_epi32(static_cast<int>(t_lo[2]));
            const __m512i lx3 = _mm512_set1_epi32(static_cast<int>(t_lo[3]));
            const __m512i bl  = _mm512_set1_epi32(q.bias_lo >> 1);
            const __m512  sl  = _mm512_set1_ps(q.sx_lo);
            (void)lx0; (void)lx1; (void)lx2; (void)lx3; (void)bl; (void)sl; (void)sh;

            const int pair = g >> 1;
            const int sub = g & 1;
            const __m512i shuf = (sub == 0) ? shuf_even : shuf_odd;
            const uint32_t* wplo = W + static_cast<size_t>(kb * 6 + pair * 3 + sub) * N;
            const uint32_t* wphi = W + static_cast<size_t>(kb * 6 + pair * 3 + 2) * N;
            const int ush = 4 * g;

            for (int off = 0; off < n_vec; off += 16) {
                const __m512i wlo = _mm512_loadu_si512(reinterpret_cast<const void*>(wplo + off));
                const __m512i whi = _mm512_loadu_si512(reinterpret_cast<const void*>(wphi + off));
                const __m512i uv  = _mm512_cvtepu16_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(up_base + off)));

                const __m512i p  = _mm512_shuffle_epi8(whi, shuf);
                const __m512i hn = _mm512_or_si512(
                    _mm512_and_si512(p, mask_000f),
                    _mm512_and_si512(_mm512_srli_epi16(p, 4), mask_0f00));

                const __m512i w0 = _mm512_or_si512(
                    _mm512_and_si512(wlo, mask_03),
                    _mm512_and_si512(_mm512_slli_epi16(hn, 2), mask_04));
                const __m512i w1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16(wlo, 2), mask_03),
                    _mm512_and_si512(_mm512_slli_epi16(hn, 1), mask_04));
                const __m512i w2 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16(wlo, 4), mask_03),
                    _mm512_and_si512(hn, mask_04));
                const __m512i w3 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16(wlo, 6), mask_03),
                    _mm512_and_si512(_mm512_srli_epi16(hn, 1), mask_04));

                __m512i d = _mm512_dpbusd_epi32(zero512, w0, x0);
                d = _mm512_dpbusd_epi32(d, w1, x1);
                d = _mm512_dpbusd_epi32(d, w2, x2);
                d = _mm512_dpbusd_epi32(d, w3, x3);
                const __m512i dot_hi = _mm512_sub_epi32(d, bh);
                const __m512i sc_i = _mm512_add_epi32(
                    _mm512_and_si512(_mm512_srli_epi32(uv, ush), mask_u), ones32);
                __m512 acc = _mm512_loadu_ps(part_out + off);
                if constexpr (!TwoPass) {
                    const __m512i prod = _mm512_mullo_epi32(dot_hi, sc_i);
                    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), sh, acc);
                } else {
                    __m512i dl = _mm512_dpbusd_epi32(zero512, w0, lx0);
                    dl = _mm512_dpbusd_epi32(dl, w1, lx1);
                    dl = _mm512_dpbusd_epi32(dl, w2, lx2);
                    dl = _mm512_dpbusd_epi32(dl, w3, lx3);
                    const __m512i dot_lo = _mm512_sub_epi32(dl, bl);
                    const __m512i comb = _mm512_add_epi32(_mm512_slli_epi32(dot_hi, 7), dot_lo);
                    const __m512 sc_f = _mm512_cvtepi32_ps(sc_i);
                    acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(comb), sl), sc_f, acc);
                }
                _mm512_storeu_ps(part_out + off, acc);
            }
        }
    }
    if (n_vec < N) {
        cpu_cold_xebit3_gemv_kslice_scalar_range<TwoPass>(qg, W, U, part_out, N, n_vec, N, kb_begin, kb_end);
    }
}
#endif // XE2_CPU_COLD_HAS_AVX512VNNI_TARGET
#endif // XE2_CPU_COLD_X86_SIMD

template <bool TwoPass>
inline void cpu_cold_xebit3_gemv_kslice(CpuColdIsa isa,
                                        const CpuColdQuantXGroup* __restrict__ qg,
                                        const uint32_t* __restrict__ W,
                                        const uint16_t* __restrict__ U,
                                        float* __restrict__ part_out,
                                        int N, int kb_begin, int kb_end) noexcept {
#if defined(XE2_CPU_COLD_X86_SIMD)
#if defined(XE2_CPU_COLD_HAS_AVX512VNNI_TARGET)
    if (isa == CpuColdIsa::Avx512Vnni) {
        cpu_cold_xebit3_gemv_kslice_avx512vnni<TwoPass>(qg, W, U, part_out, N, kb_begin, kb_end);
        return;
    }
#endif
    if (isa == CpuColdIsa::Avx2) {
        cpu_cold_xebit3_gemv_kslice_avx2<TwoPass>(qg, W, U, part_out, N, kb_begin, kb_end);
        return;
    }
#else
    (void)isa;
#endif
    cpu_cold_xebit3_gemv_kslice_scalar<TwoPass>(qg, W, U, part_out, N, kb_begin, kb_end);
}

template <bool TwoPass>
inline void cpu_cold_xebit_gemv_kslice(int bits, CpuColdIsa isa,
                                       const CpuColdQuantXGroup* __restrict__ qg,
                                       const uint32_t* __restrict__ W,
                                       const uint16_t* __restrict__ U,
                                       float* __restrict__ part_out,
                                       int N, int kb_begin, int kb_end) noexcept {
    if (bits == 3) {
        cpu_cold_xebit3_gemv_kslice<TwoPass>(isa, qg, W, U, part_out, N, kb_begin, kb_end);
    } else {
        cpu_cold_xebit4_gemv_kslice<TwoPass>(isa, qg, W, U, part_out, N, kb_begin, kb_end);
    }
}

// =========================================================================
// Cold-Expert Pair Descriptor, Miss Tracker & Telemetry
// =========================================================================

struct CpuColdExpertTask {
    int row = 0;                       // token index m in [0, M)
    float topk_w = 0.0f;               // router weight for this (m, top_k) pair
    bool is_exl3 = false;              // true = native EXL3 super-tiled expert (uses W_g/u/d + Suh/Svh)
    int gu_bits = 4;                   // XeBit: 3 or 4
    int dn_bits = 4;                   // XeBit: 3 or 4
    const uint32_t* W_gu = nullptr;    // [3*(H/32), 2*I] for 3b or [H/8, 2*I] for 4b
    const uint16_t* U_gu = nullptr;    // [H/64, 2*I]
    const float*    D_gu = nullptr;    // [2*I]
    const float*    Bias_gu = nullptr; // [2*I] or nullptr
    const uint32_t* W_dn = nullptr;    // [3*(I/32), H] for 3b or [I/8, H] for 4b
    const uint16_t* U_dn = nullptr;    // [I/64, H]
    const float*    D_dn = nullptr;    // [H]
    const float*    Bias_dn = nullptr; // [H] or nullptr
    // Native EXL3 (mul1) fields (used when is_exl3 == true):
    int exl3_bg = 0;                   // gate bits2 in {4, 6, 8}
    int exl3_bu = 0;                   // up bits2 in {4, 6, 8}
    int exl3_bd = 0;                   // down bits2 in {4, 6, 8}
    const uint32_t* W_g = nullptr;
    const uint16_t* Suh_g = nullptr;
    const uint16_t* Svh_g = nullptr;
    const uint32_t* W_u = nullptr;
    const uint16_t* Suh_u = nullptr;
    const uint16_t* Svh_u = nullptr;
    const uint32_t* W_d = nullptr;
    const uint16_t* Suh_d = nullptr;
    const uint16_t* Svh_d = nullptr;
};

struct CpuColdStats {
    uint64_t vram_hits = 0;
    uint64_t cpu_evals = 0;
    uint64_t bcs_promotions = 0;
    uint64_t nvme_misses = 0;
    uint64_t vram_evictions_saved = 0;
    uint64_t wait_calls = 0;
    double   cpu_eval_ms = 0.0;
    double   cpu_wait_ms = 0.0;
};

// Per-(layer, expert) recent-miss counter implementing promotion threshold:
//   promote_thresh == 0 : never promote (always CPU offload for RAM-resident misses)
//   promote_thresh >= 1 : 1..(promote_thresh-1)th miss -> CPU offload (0 VRAM evictions);
//                         promote_thresh-th miss -> promote to VRAM via BCS (and reset counter).
class CpuColdMissTracker {
public:
    CpuColdMissTracker() = default;
    CpuColdMissTracker(int num_layers, int num_experts, int promote_thresh) {
        init(num_layers, num_experts, promote_thresh);
    }

    void init(int num_layers, int num_experts, int promote_thresh) {
        if (num_layers <= 0 || num_experts <= 0) {
            throw std::invalid_argument("CpuColdMissTracker: num_layers and num_experts must be > 0");
        }
        if (promote_thresh < 0 || promote_thresh > 1000000) {
            throw std::invalid_argument("CpuColdMissTracker: promote_thresh out of range [0, 1000000]");
        }
        L_ = num_layers;
        E_ = num_experts;
        promote_thresh_ = promote_thresh;
        counts_.assign(static_cast<size_t>(L_) * static_cast<size_t>(E_), 0u);
    }

    void reset() noexcept {
        std::fill(counts_.begin(), counts_.end(), 0u);
    }

    int promote_thresh() const noexcept { return promote_thresh_; }

    // Records a RAM-resident VRAM miss for (layer, expert).
    // Returns true if this miss should be offloaded to CPU (zero VRAM eviction),
    // or false if it has reached promote_thresh and should be promoted to VRAM via BCS.
    bool should_offload_to_cpu(int layer, int expert) {
        if (layer < 0 || layer >= L_ || expert < 0 || expert >= E_) {
            throw std::out_of_range("CpuColdMissTracker: (layer, expert) out of range");
        }
        if (promote_thresh_ == 0) return true;
        uint32_t& cnt = counts_[static_cast<size_t>(layer) * static_cast<size_t>(E_) + static_cast<size_t>(expert)];
        ++cnt;
        if (static_cast<int>(cnt) < promote_thresh_) return true;
        cnt = 0u;
        return false;
    }

    bool peek_offload_to_cpu(int layer, int expert) const {
        if (layer < 0 || layer >= L_ || expert < 0 || expert >= E_) {
            throw std::out_of_range("CpuColdMissTracker: (layer, expert) out of range");
        }
        if (promote_thresh_ == 0) return true;
        return static_cast<int>(counts_[static_cast<size_t>(layer) * static_cast<size_t>(E_) + static_cast<size_t>(expert)] + 1u) < promote_thresh_;
    }

    void clear_expert(int layer, int expert) noexcept {
        if (layer >= 0 && layer < L_ && expert >= 0 && expert < E_) {
            counts_[static_cast<size_t>(layer) * static_cast<size_t>(E_) + static_cast<size_t>(expert)] = 0u;
        }
    }

private:
    int L_ = 0;
    int E_ = 0;
    int promote_thresh_ = 2;
    std::vector<uint32_t> counts_;
};

// =========================================================================
// Single-Expert Synchronous Helper (used for testing & single-thread path)
// =========================================================================

inline void cpu_cold_eval_expert_sync(CpuColdMoeMode mode, CpuColdIsa isa,
                                      const uint16_t* x_rot_row_bf16,
                                      const CpuColdExpertTask& task,
                                      const int8_t* ed_signs,
                                      int I, int H,
                                      float* out_f32_accum) {
    if (mode == CpuColdMoeMode::Off) return;
    if ((task.gu_bits != 3 && task.gu_bits != 4) || (task.dn_bits != 3 && task.dn_bits != 4)) {
        throw std::invalid_argument("cpu_cold_eval_expert_sync: gu_bits and dn_bits must be 3 or 4");
    }
    const CpuColdIsa eff_isa = resolve_cpu_cold_isa(isa);
    const int n2 = 2 * I;
    std::vector<CpuColdQuantXGroup> qh(static_cast<size_t>(H / 16));
    std::vector<CpuColdQuantXGroup> qi(static_cast<size_t>(I / 16));
    std::vector<float> gu(static_cast<size_t>(n2));
    std::vector<uint16_t> act_bf16(static_cast<size_t>(I));
    std::vector<float> act_rot(static_cast<size_t>(I));
    std::vector<float> dn(static_cast<size_t>(H));

    cpu_cold_quantize_x_groups_bf16(x_rot_row_bf16, qh.data(), H);
    if (mode == CpuColdMoeMode::ExactW4A15) {
        cpu_cold_xebit_gemv_kslice<true>(task.gu_bits, eff_isa, qh.data(), task.W_gu, task.U_gu, gu.data(), n2, 0, H >> 6);
    } else {
        cpu_cold_xebit_gemv_kslice<false>(task.gu_bits, eff_isa, qh.data(), task.W_gu, task.U_gu, gu.data(), n2, 0, H >> 6);
    }
    for (int i = 0; i < I; ++i) {
        const float bg = task.Bias_gu ? task.Bias_gu[i] : 0.0f;
        const float bu = task.Bias_gu ? task.Bias_gu[I + i] : 0.0f;
        const float g_val = std::fma(gu[i], task.D_gu[i], bg);
        const float u_val = std::fma(gu[I + i], task.D_gu[I + i], bu);
        const float act = (g_val / (1.0f + std::exp(-g_val))) * u_val;
        act_bf16[i] = cpu_cold_f32_to_bf16_rtne(act);
    }
    cpu_cold_fwht128_signed_bf16_to_f32(act_bf16.data(), ed_signs, act_rot.data(), I);
    cpu_cold_quantize_x_groups_f32(act_rot.data(), qi.data(), I);
    if (mode == CpuColdMoeMode::ExactW4A15) {
        cpu_cold_xebit_gemv_kslice<true>(task.dn_bits, eff_isa, qi.data(), task.W_dn, task.U_dn, dn.data(), H, 0, I >> 6);
    } else {
        cpu_cold_xebit_gemv_kslice<false>(task.dn_bits, eff_isa, qi.data(), task.W_dn, task.U_dn, dn.data(), H, 0, I >> 6);
    }
    for (int c = 0; c < H; ++c) {
        const float b = task.Bias_dn ? task.Bias_dn[c] : 0.0f;
        const float out_e = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(std::fma(dn[c], task.D_dn[c], b)));
        out_f32_accum[c] += out_e * task.topk_w;
    }
}

// =========================================================================
// EXL3 Pure-Vector AVX2 ALU GEMV Helper (0 KiB LUT, Kbits in {2, 3, 4})
//   Operates on [N/16, K/16, 8*Kbits] u32 tile-packed EXL3 weights (mul1
//   codebook 0x83DCD12D) and pre-permuted rotated input xp_all[K] (FP32).
//   Verified cos >= 0.999991 vs exact FP32 reference; ready for EXL3 CPU-cold.
// =========================================================================

inline constexpr uint32_t kCpuColdExl3Mul1Const = 0x83DCD12Du;
inline constexpr float    kCpuColdExl3KInvF32   = 0.00676727294921875f; // 0x1EEE FP16 exact

inline float cpu_cold_exl3_mul1_scalar(uint32_t st16) noexcept {
    const uint32_t p = (st16 & 0xFFFFu) * kCpuColdExl3Mul1Const;
    const int bsum = static_cast<int>((p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu));
    return static_cast<float>(bsum - 510);
}

template <int Kbits>
inline void exl3_vec_scalar_alu(const float* __restrict__ xp_all,
                                const uint32_t* __restrict__ tiles_nk,
                                float* __restrict__ y_rot,
                                int tn_begin, int tn_end, int nt_k) noexcept {
    static_assert(Kbits == 2 || Kbits == 3 || Kbits == 4, "exl3_vec_scalar_alu supports Kbits in {2, 3, 4}");
    constexpr int wpt = 8 * Kbits;
    for (int tn = tn_begin; tn < tn_end; ++tn) {
        float acc[16] = {};
        const uint32_t* row_tiles = tiles_nk + static_cast<size_t>(tn) * static_cast<size_t>(nt_k) * static_cast<size_t>(wpt);
        for (int tk = 0; tk < nt_k; ++tk) {
            const uint32_t* tile = row_tiles + static_cast<size_t>(tk) * static_cast<size_t>(wpt);
            const float* xp = xp_all + tk * 16;
            uint32_t prev = tile[wpt - 1];
            for (int g = 0; g < 8; ++g) {
                uint32_t st[32];
                if constexpr (Kbits == 4) {
                    const uint32_t w0 = tile[g * 4 + 0];
                    const uint32_t w1 = tile[g * 4 + 1];
                    const uint32_t w2 = tile[g * 4 + 2];
                    const uint32_t w3 = tile[g * 4 + 3];
                    const uint32_t ws[5] = {prev, w0, w1, w2, w3};
                    for (int c = 0; c < 4; ++c) {
                        for (int l = 0; l < 8; ++l) {
                            const int shl = (l < 4) ? (4 * (l + 1)) : 32;
                            const int shr = 28 - 4 * l;
                            const uint32_t hi = (shl < 32) ? (ws[c] << shl) : 0u;
                            st[c * 8 + l] = (hi | (ws[c + 1] >> shr)) & 0xFFFFu;
                        }
                    }
                    prev = w3;
                } else if constexpr (Kbits == 2) {
                    const uint32_t w0 = tile[g * 2 + 0];
                    const uint32_t w1 = tile[g * 2 + 1];
                    for (int l = 0; l < 8; ++l) {
                        const int shl = 2 * (l + 1);
                        const int shr0 = 30 - 2 * l;
                        const int shr1 = 14 - 2 * l;
                        st[0 * 8 + l] = ((prev << shl) | (w0 >> shr0)) & 0xFFFFu;
                        st[1 * 8 + l] = (w0 >> shr1) & 0xFFFFu;
                        st[2 * 8 + l] = ((w0 << shl) | (w1 >> shr0)) & 0xFFFFu;
                        st[3 * 8 + l] = (w1 >> shr1) & 0xFFFFu;
                    }
                    prev = w1;
                } else if constexpr (Kbits == 3) {
                    const uint32_t w0 = tile[g * 3 + 0];
                    const uint32_t w1 = tile[g * 3 + 1];
                    const uint32_t w2 = tile[g * 3 + 2];
                    constexpr int c0_l[8] = {3, 6, 9, 12, 15, 32, 32, 32};
                    constexpr int c0_r[8] = {29, 26, 23, 20, 17, 14, 11, 8};
                    constexpr int c1_a[8] = {5, 2, 32, 32, 32, 32, 32, 32};
                    constexpr int c1_l[8] = {32, 32, 1, 4, 7, 10, 13, 16};
                    constexpr int c1_r[8] = {32, 32, 31, 28, 25, 22, 19, 16};
                    constexpr int c2_a[8] = {13, 10, 7, 4, 1, 32, 32, 32};
                    constexpr int c2_l[8] = {32, 32, 32, 32, 32, 2, 5, 8};
                    constexpr int c2_r[8] = {32, 32, 32, 32, 32, 30, 27, 24};
                    constexpr int c3_l[8] = {11, 14, 32, 32, 32, 32, 32, 32};
                    constexpr int c3_r[8] = {21, 18, 15, 12, 9, 6, 3, 0};
                    auto shl32 = [](uint32_t v, int s) -> uint32_t { return s < 32 ? (v << s) : 0u; };
                    auto shr32 = [](uint32_t v, int s) -> uint32_t { return s < 32 ? (v >> s) : 0u; };
                    for (int l = 0; l < 8; ++l) {
                        st[0 * 8 + l] = (shl32(prev, c0_l[l]) | shr32(w0, c0_r[l])) & 0xFFFFu;
                        st[1 * 8 + l] = (shr32(w0, c1_a[l]) | shl32(w0, c1_l[l]) | shr32(w1, c1_r[l])) & 0xFFFFu;
                        st[2 * 8 + l] = (shr32(w1, c2_a[l]) | shl32(w1, c2_l[l]) | shr32(w2, c2_r[l])) & 0xFFFFu;
                        st[3 * 8 + l] = (shl32(w1, c3_l[l]) | shr32(w2, c3_r[l])) & 0xFFFFu;
                    }
                    prev = w2;
                }
                for (int c = 0; c < 4; ++c) {
                    for (int q = 0; q < 4; ++q) {
                        acc[g]     += cpu_cold_exl3_mul1_scalar(st[c * 8 + q])     * xp[c * 4 + q];
                        acc[g + 8] += cpu_cold_exl3_mul1_scalar(st[c * 8 + q + 4]) * xp[c * 4 + q];
                    }
                }
            }
        }
        for (int c = 0; c < 16; ++c) y_rot[tn * 16 + c] = acc[c] * kCpuColdExl3KInvF32;
    }
}

#if defined(XE2_CPU_COLD_X86_SIMD)
#include "qwen4_moe_cpu_cold_exl3_avx2.hpp"

#endif // XE2_CPU_COLD_X86_SIMD

inline void exl3_vec_gemv_alu(CpuColdIsa isa, int kbits,
                              const float* __restrict__ xp_all,
                              const uint32_t* __restrict__ tiles_nk,
                              float* __restrict__ y_rot,
                              int tn_begin, int tn_end, int nt_k) {
    const CpuColdIsa eff = resolve_cpu_cold_isa(isa);
    const bool use_avx2 = (eff == CpuColdIsa::Avx2 || eff == CpuColdIsa::Avx512Vnni);
    switch (kbits) {
        case 2:
#if defined(XE2_CPU_COLD_X86_SIMD)
            if (use_avx2) { exl3_vec_avx2_alu<2>(xp_all, tiles_nk, y_rot, tn_begin, tn_end, nt_k); return; }
#endif
            exl3_vec_scalar_alu<2>(xp_all, tiles_nk, y_rot, tn_begin, tn_end, nt_k);
            return;
        case 3:
#if defined(XE2_CPU_COLD_X86_SIMD)
            if (use_avx2) { exl3_vec_avx2_alu<3>(xp_all, tiles_nk, y_rot, tn_begin, tn_end, nt_k); return; }
#endif
            exl3_vec_scalar_alu<3>(xp_all, tiles_nk, y_rot, tn_begin, tn_end, nt_k);
            return;
        case 4:
#if defined(XE2_CPU_COLD_X86_SIMD)
            if (use_avx2) { exl3_vec_avx2_alu<4>(xp_all, tiles_nk, y_rot, tn_begin, tn_end, nt_k); return; }
#endif
            exl3_vec_scalar_alu<4>(xp_all, tiles_nk, y_rot, tn_begin, tn_end, nt_k);
            return;
        default:
            throw std::invalid_argument("exl3_vec_gemv_alu: unsupported kbits=" + std::to_string(kbits) + " (expected 2, 3, or 4)");
    }
    (void)use_avx2;
}

inline float cpu_cold_f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline void cpu_cold_fwht128_inplace_f32(float* v, int K) noexcept {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int base = 0; base < K; base += 128) {
        float* p = v + base;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    const float a = p[i + j];
                    const float b = p[i + j + len];
                    p[i + j] = a + b;
                    p[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) p[i] *= kInvSqrt128;
    }
}

// Prepares pre-permuted rotated input xp_all[K] for exl3_vec_gemv_alu from BF16 x[K] and FP16 suh[K].
// Returns sum(x_rot) so callers can remove the 0.268-LSB integer-510 DC bias cleanly.
inline float cpu_cold_exl3_prep_input(const uint16_t* x_bf16, const uint16_t* suh_f16,
                                      float* x_rot_tmp, float* xp_all, int K) noexcept {
    for (int k = 0; k < K; ++k) {
        x_rot_tmp[k] = cpu_cold_bf16_to_f32(x_bf16[k]) * cpu_cold_f16_to_f32(suh_f16[k]);
    }
    cpu_cold_fwht128_inplace_f32(x_rot_tmp, K);
    float x_sum = 0.0f;
    const int nt_k = K / 16;
    for (int tk = 0; tk < nt_k; ++tk) {
        const float* xr = x_rot_tmp + tk * 16;
        float* xp = xp_all + tk * 16;
        for (int c = 0; c < 4; ++c) {
            const float v0 = xr[2 * c + 0];
            const float v1 = xr[2 * c + 1];
            const float v2 = xr[2 * c + 8];
            const float v3 = xr[2 * c + 9];
            xp[c * 4 + 0] = v0;
            xp[c * 4 + 1] = v1;
            xp[c * 4 + 2] = v2;
            xp[c * 4 + 3] = v3;
            x_sum += v0 + v1 + v2 + v3;
        }
    }
    return x_sum;
}

inline Q4Exl3ColdIsa cpu_cold_to_q4_exl3_isa(CpuColdIsa isa) noexcept {
    if (isa == CpuColdIsa::Avx512Vnni) return Q4Exl3ColdIsa::Avx512Vnni;
    if (isa == CpuColdIsa::Avx2) return Q4Exl3ColdIsa::Avx2;
    return Q4Exl3ColdIsa::Scalar;
}


inline constexpr bool cpu_cold_exl3_fast_bits2(int bits2) noexcept {
    return bits2 == 4 || bits2 == 5 || bits2 == 6 || bits2 == 7 || bits2 == 8;
}

// Direct packed-supertile GEMV without the legacy scalar strip repack.  The AVX2 fast kernel
// reads [K/128, 2*bits2, N] in place, applies the affine mul1 codebook, performs FWHT128 and
// svh scaling for one 128-column block.  x_rot is natural-order rotated input; xp_all is the
// pre-permuted layout consumed by the direct tile kernels.
inline void cpu_cold_exl3_direct_gemv_nblks(CpuColdIsa isa, int bits2,
                                            const float* __restrict__ x_rot,
                                            const float* __restrict__ xp_all,
                                            const uint32_t* __restrict__ W_pack,
                                            const uint16_t* __restrict__ svh_f16,
                                            float* __restrict__ y_out,
                                            int K, int N, int nb_begin, int nb_end) noexcept {
    const CpuColdIsa eff = resolve_cpu_cold_isa(isa);
    (void)xp_all;
#if defined(XE2_CPU_COLD_X86_SIMD)
    if ((eff == CpuColdIsa::Avx2 || eff == CpuColdIsa::Avx512Vnni) && cpu_cold_exl3_fast_bits2(bits2)) {
        constexpr float kDcCorr = -0.0018157958984375f;
        float x_sum = 0.0f;
        for (int k = 0; k < K; ++k) x_sum += x_rot[k];
        const float dc_add = x_sum * kDcCorr;
        const int nt_k = K / 16;
        for (int nb = nb_begin; nb < nb_end; ++nb) {
            float* yb = y_out + static_cast<size_t>(nb) * 128u;
            for (int tt = 0; tt < 8; ++tt) {
                const int tn = nb * 8 + tt;
                switch (bits2) {
                    case 4: exl3_vec_avx2_direct<2>(xp_all, W_pack, y_out, tn, tn + 1, nt_k, N); break;
                    case 5: exl3_vec_avx2_direct_frac<5>(xp_all, W_pack, y_out, tn, tn + 1, nt_k, N); break;
                    case 6: exl3_vec_avx2_direct<3>(xp_all, W_pack, y_out, tn, tn + 1, nt_k, N); break;
                    case 7: exl3_vec_avx2_direct_frac<7>(xp_all, W_pack, y_out, tn, tn + 1, nt_k, N); break;
                    default: exl3_vec_avx2_direct<4>(xp_all, W_pack, y_out, tn, tn + 1, nt_k, N); break;
                }
            }
            if (dc_add != 0.0f) {
                for (int i = 0; i < 128; ++i) yb[i] += dc_add;
            }
            cpu_cold_fwht128_inplace_f32(yb, 128);
            const uint16_t* sv = svh_f16 + nb * 128;
            for (int i = 0; i < 128; ++i) yb[i] *= cpu_cold_f16_to_f32(sv[i]);
        }
        return;
    }
#endif
    for (int nb = nb_begin; nb < nb_end; ++nb) {
        float* yb = y_out + static_cast<size_t>(nb) * 128u;
        bool done = false;
#if defined(XE_EXL3_CPU_COLD_HAS_AVX2_TARGET)
        if (eff == CpuColdIsa::Avx2 || eff == CpuColdIsa::Avx512Vnni) {
            done = exl3_cpu_cold_projection_nblock_fast_avx2_multi(
                x_rot, 1, W_pack, svh_f16, K, N, bits2, nb, yb);
        }
#endif
        if (!done) {
            exl3_cpu_cold_projection_nblock_affine_scalar(x_rot, W_pack, svh_f16, K, N, bits2, nb, yb);
        }
    }
}


// Projection selector used by the pool: single-row b4..b8 work takes the direct packed-supertile
// fast path from PR #293, while grouped rows and b10/b12 retain the exact multi-row unpack-sharing
// path from PR #288.
inline void cpu_cold_exl3_projection_auto(CpuColdIsa isa, int bits2,
                                          const float* __restrict__ x_rot,
                                          const float* __restrict__ xp_all,
                                          int n_rows,
                                          const uint32_t* __restrict__ W_pack,
                                          const uint16_t* __restrict__ svh_f16,
                                          float* __restrict__ y_out,
                                          int K, int N, int nb_begin, int nb_end) noexcept {
    const CpuColdIsa eff = resolve_cpu_cold_isa(isa);
#if defined(XE2_CPU_COLD_X86_SIMD)
    if (n_rows == 1 && cpu_cold_exl3_fast_bits2(bits2) &&
        (eff == CpuColdIsa::Avx2 || eff == CpuColdIsa::Avx512Vnni)) {
        cpu_cold_exl3_direct_gemv_nblks(isa, bits2, x_rot, xp_all, W_pack, svh_f16,
                                        y_out, K, N, nb_begin, nb_end);
        return;
    }
#endif
    q4_cpu_cold_exl3_gemv_nblks_multi(cpu_cold_to_q4_exl3_isa(eff), bits2,
                                      x_rot, n_rows, W_pack, svh_f16, y_out, K, N, nb_begin, nb_end);
}

inline void cpu_cold_eval_exl3_expert_sync(CpuColdIsa isa,
                                           const uint16_t* x_row_bf16,
                                           const CpuColdExpertTask& task,
                                           int I, int H,
                                           float* out_f32_accum) {
    if (!task.is_exl3 ||
        !cpu_cold_exl3_bits2_supported(task.exl3_bg) ||
        !cpu_cold_exl3_bits2_supported(task.exl3_bu) ||
        !cpu_cold_exl3_bits2_supported(task.exl3_bd)) {
        throw std::invalid_argument("cpu_cold_eval_exl3_expert_sync: unsupported EXL3 bits2");
    }
    const CpuColdIsa eff_isa = resolve_cpu_cold_isa(isa);
    const int max_k = std::max(H, I);
    std::vector<float> x_rot(static_cast<size_t>(max_k));
    std::vector<float> xp(static_cast<size_t>(max_k));
    std::vector<float> g_out(static_cast<size_t>(I));
    std::vector<float> u_out(static_cast<size_t>(I));
    std::vector<uint16_t> act_bf16(static_cast<size_t>(I));
    std::vector<float> d_out(static_cast<size_t>(H));

    (void)cpu_cold_exl3_prep_input(x_row_bf16, task.Suh_g, x_rot.data(), xp.data(), H);
    cpu_cold_exl3_projection_auto(eff_isa, task.exl3_bg, x_rot.data(), xp.data(), 1,
                                  task.W_g, task.Svh_g, g_out.data(), H, I, 0, I / 128);
    (void)cpu_cold_exl3_prep_input(x_row_bf16, task.Suh_u, x_rot.data(), xp.data(), H);
    cpu_cold_exl3_projection_auto(eff_isa, task.exl3_bu, x_rot.data(), xp.data(), 1,
                                  task.W_u, task.Svh_u, u_out.data(), H, I, 0, I / 128);
    for (int i = 0; i < I; ++i) {
        const float g = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(g_out[static_cast<size_t>(i)]));
        const float u = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(u_out[static_cast<size_t>(i)]));
        act_bf16[static_cast<size_t>(i)] = cpu_cold_f32_to_bf16_rtne((g / (1.0f + std::exp(-g))) * u);
    }
    (void)cpu_cold_exl3_prep_input(act_bf16.data(), task.Suh_d, x_rot.data(), xp.data(), I);
    cpu_cold_exl3_projection_auto(eff_isa, task.exl3_bd, x_rot.data(), xp.data(), 1,
                                  task.W_d, task.Svh_d, d_out.data(), I, H, 0, H / 128);
    for (int c = 0; c < H; ++c) {
        const float out_e = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(d_out[static_cast<size_t>(c)]));
        out_f32_accum[c] += out_e * task.topk_w;
    }
}

// Reset inherited single-CPU affinity mask on Linux worker threads (fixes OMP_PROC_BIND=close livelock
// where OpenMP pins the main thread to 1 core and spawned std::thread workers inherit that 1-core mask).
inline void cpu_cold_reset_worker_affinity_if_pinned() noexcept {
#if defined(__linux__)
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) == 0 && CPU_COUNT(&cur) == 1) {
        const long nconf = sysconf(_SC_NPROCESSORS_CONF);
        const int ncpu = static_cast<int>(std::min<long>(nconf > 1 ? nconf : static_cast<long>(std::thread::hardware_concurrency()),
                                                         static_cast<long>(CPU_SETSIZE)));
        if (ncpu > 1) {
            cpu_set_t all;
            CPU_ZERO(&all);
            for (int c = 0; c < ncpu; ++c) CPU_SET(c, &all);
            (void)sched_setaffinity(0, sizeof(all), &all);
        }
    }
#endif
}

// =========================================================================
// Persistent Low-Latency Hybrid Spin-Then-Sleep Thread Pool
// =========================================================================

class CpuColdMoePool {
public:
    static constexpr int kMaxRows = 8;
    static constexpr int kMaxPairs = kCpuColdMaxPairs;

    CpuColdMoePool(int num_threads, int max_H, int max_I,
                   CpuColdMoeMode mode, CpuColdIsa isa = CpuColdIsa::Auto,
                   int spin_us = 200)
        : nt_(std::max(1, std::min(16, num_threads))),
          n_workers_(nt_ - 1),
          max_H_(max_H),
          max_I_(max_I),
          mode_(mode),
          isa_(resolve_cpu_cold_isa(isa)),
          spin_us_(std::max(0, spin_us)) {
        if (max_H_ <= 0 || (max_H_ & 127) != 0 || max_I_ <= 0 || (max_I_ & 127) != 0) {
            throw std::invalid_argument("CpuColdMoePool: max_H and max_I must be positive multiples of 128");
        }
        const int max_n = std::max(2 * max_I_, max_H_);
        // Allocate nt_ scratch slots: [0 .. n_workers_-1] for workers, [n_workers_] for calling thread.
        scratch_.resize(static_cast<size_t>(nt_));
        for (auto& sc : scratch_) {
            sc.gu.resize(static_cast<size_t>(2 * max_I_));
            sc.act_bf16.resize(static_cast<size_t>(max_I_));
            sc.act_rot.resize(static_cast<size_t>(max_I_));
            sc.qi.resize(static_cast<size_t>(max_I_ / 16));
            sc.dn.resize(static_cast<size_t>(max_H_));
            sc.ks_part.resize(static_cast<size_t>(max_n));
            sc.exl3_xg.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_H_));
            sc.exl3_xu.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_H_));
            sc.exl3_xd.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_I_));
            sc.exl3_xpg.resize(static_cast<size_t>(max_H_));
            sc.exl3_xpu.resize(static_cast<size_t>(max_H_));
            sc.exl3_xpd.resize(static_cast<size_t>(max_I_));
            sc.exl3_g.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_I_));
            sc.exl3_u.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_I_));
            sc.exl3_d.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_H_));
            sc.exl3_act.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_I_));
        }
        row_qh_.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_H_ / 16));
        ks_qi_.resize(static_cast<size_t>(max_I_ / 16));
        ks_act_bf16_.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_I_));
        ks_act_rot_.resize(static_cast<size_t>(max_I_));
        exl3_ks_xg_.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_H_));
        exl3_ks_xu_.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_H_));
        exl3_ks_xd_.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_I_));
        exl3_ks_xpg_.resize(static_cast<size_t>(max_H_));
        exl3_ks_xpu_.resize(static_cast<size_t>(max_H_));
        exl3_ks_xpd_.resize(static_cast<size_t>(max_I_));
        exl3_ks_g_.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_I_));
        exl3_ks_u_.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_I_));
        exl3_ks_d_.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_H_));
        pair_out_.resize(static_cast<size_t>(kMaxPairs) * static_cast<size_t>(max_H_));
        final_f32_.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_H_));

        workers_.reserve(static_cast<size_t>(n_workers_));
        for (int w = 0; w < n_workers_; ++w) {
            try {
                workers_.emplace_back([this, w] { worker_loop(w); });
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(sleep_mtx_);
                    stop_.store(true, std::memory_order_seq_cst);
                }
                sleep_cv_.notify_all();
                for (auto& t : workers_) if (t.joinable()) t.join();
                throw;
            }
        }
    }

    ~CpuColdMoePool() {
        drain_noexcept();
        if (n_workers_ > 0) {
            spin_until_bounded([&] { return epoch_workers_rem_.load(std::memory_order_acquire) == 0; });
        }
        {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
            stop_.store(true, std::memory_order_seq_cst);
        }
        sleep_cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }

    CpuColdMoePool(const CpuColdMoePool&) = delete;
    CpuColdMoePool& operator=(const CpuColdMoePool&) = delete;

    int num_threads() const noexcept { return nt_; }
    int num_workers() const noexcept { return n_workers_; }
    CpuColdIsa isa() const noexcept { return isa_; }
    CpuColdMoeMode mode() const noexcept { return mode_; }

    // Submit cold pairs asynchronously. `x_rot_bf16` ([M, H]), `ed_signs` ([I]), and all weight pointers
    // inside `tasks[0..n_tasks-1]` plus `out_bf16` ([M, H]) must stay valid until wait() / drain_noexcept().
    void submit_async(const uint16_t* x_rot_bf16,
                      const CpuColdExpertTask* tasks, int n_tasks,
                      const int8_t* ed_signs,
                      int M, int I, int H,
                      uint16_t* out_bf16) {
        if (active_) throw std::logic_error("CpuColdMoePool::submit_async: previous job still active");
        if (n_tasks <= 0) return;
        if (n_tasks > kMaxPairs) throw std::invalid_argument("CpuColdMoePool: n_tasks exceeds kMaxPairs");
        if (M <= 0 || M > kMaxRows) throw std::invalid_argument("CpuColdMoePool: M out of range [1, 8]");
        if (H <= 0 || H > max_H_ || (H & 127) != 0 || I <= 0 || I > max_I_ || (I & 127) != 0) {
            throw std::invalid_argument("CpuColdMoePool: invalid (I, H) geometry");
        }
        if (x_rot_bf16 == nullptr || tasks == nullptr || out_bf16 == nullptr) {
            throw std::invalid_argument("CpuColdMoePool: null input/output pointer");
        }

        if (n_workers_ > 0) {
            spin_until_bounded([&] { return epoch_workers_rem_.load(std::memory_order_acquire) == 0; });
        }

        t_submit_ = std::chrono::steady_clock::now();
        job_M_ = M;
        job_I_ = I;
        job_H_ = H;
        job_n_tasks_ = n_tasks;
        job_ed_signs_ = ed_signs;
        job_x_bf16_ = x_rot_bf16;
        job_out_bf16_ = out_bf16;
        job_is_exl3_ = tasks[0].is_exl3;
        row_used_.fill(0u);
        for (int i = 0; i < n_tasks; ++i) {
            if (tasks[i].row < 0 || tasks[i].row >= M) {
                throw std::invalid_argument("CpuColdMoePool: task row out of range [0, M)");
            }
            if (tasks[i].is_exl3 != job_is_exl3_) {
                throw std::invalid_argument("CpuColdMoePool: mixed EXL3 and XeBit tasks in one batch");
            }
            if (job_is_exl3_) {
                if (!cpu_cold_exl3_bits2_supported(tasks[i].exl3_bg) ||
                    !cpu_cold_exl3_bits2_supported(tasks[i].exl3_bu) ||
                    !cpu_cold_exl3_bits2_supported(tasks[i].exl3_bd)) {
                    throw std::invalid_argument("CpuColdMoePool: EXL3 task bits2 must be in {4,5,6,7,8,10,12}");
                }
            } else {
                if ((tasks[i].gu_bits != 3 && tasks[i].gu_bits != 4) ||
                    (tasks[i].dn_bits != 3 && tasks[i].dn_bits != 4)) {
                    throw std::invalid_argument("CpuColdMoePool: task gu_bits and dn_bits must be 3 or 4");
                }
            }
            job_tasks_[static_cast<size_t>(i)] = tasks[i];
            row_used_[static_cast<size_t>(tasks[i].row)] = 1u;
        }
        job_n_groups_ = n_tasks;
        if (!job_is_exl3_) {
            const int ng_h = H / 16;
            for (int m = 0; m < M; ++m) {
                if (row_used_[static_cast<size_t>(m)]) {
                    cpu_cold_quantize_x_groups_bf16(
                        x_rot_bf16 + static_cast<size_t>(m) * static_cast<size_t>(H),
                        row_qh_.data() + static_cast<size_t>(m) * static_cast<size_t>(ng_h),
                        H);
                }
            }
        } else {
            // Group identical cold EXL3 experts across M=1..8 verify rows (1 weight unpack per expert!).
            job_n_groups_ = 0;
            for (int i = 0; i < n_tasks; ++i) {
                const auto& tk = job_tasks_[static_cast<size_t>(i)];
                int g = -1;
                for (int k = 0; k < job_n_groups_; ++k) {
                    const auto& rep = job_tasks_[static_cast<size_t>(exl3_groups_[static_cast<size_t>(k)].first_task)];
                    if (rep.W_g == tk.W_g && rep.W_u == tk.W_u && rep.W_d == tk.W_d &&
                        exl3_groups_[static_cast<size_t>(k)].n_rows < 8) { g = k; break; }
                }
                if (g < 0) {
                    g = job_n_groups_++;
                    exl3_groups_[static_cast<size_t>(g)] = Q4Exl3ColdGroup{};
                    exl3_groups_[static_cast<size_t>(g)].first_task = i;
                }
                auto& grp = exl3_groups_[static_cast<size_t>(g)];
                grp.task_idx[static_cast<size_t>(grp.n_rows)] = i;
                grp.rows[static_cast<size_t>(grp.n_rows)] = tk.row;
                grp.weights[static_cast<size_t>(grp.n_rows)] = tk.topk_w;
                ++grp.n_rows;
            }
            if (job_n_groups_ == 1 && n_workers_ > 0) {
                const auto& grp = exl3_groups_[0];
                const auto& tk = job_tasks_[static_cast<size_t>(grp.first_task)];
                if (grp.n_rows == 1) {
                    const uint16_t* xr = job_x_bf16_ + static_cast<size_t>(grp.rows[0]) * static_cast<size_t>(H);
                    (void)cpu_cold_exl3_prep_input(xr, tk.Suh_g, exl3_ks_xg_.data(), exl3_ks_xpg_.data(), H);
                    (void)cpu_cold_exl3_prep_input(xr, tk.Suh_u, exl3_ks_xu_.data(), exl3_ks_xpu_.data(), H);
                } else {
                    for (int r = 0; r < grp.n_rows; ++r) {
                        const uint16_t* xr = job_x_bf16_ + static_cast<size_t>(grp.rows[static_cast<size_t>(r)]) * static_cast<size_t>(H);
                        q4_cpu_cold_exl3_prep_xrot(xr, tk.Suh_g, exl3_ks_xg_.data() + static_cast<size_t>(r) * static_cast<size_t>(H), H);
                        q4_cpu_cold_exl3_prep_xrot(xr, tk.Suh_u, exl3_ks_xu_.data() + static_cast<size_t>(r) * static_cast<size_t>(H), H);
                    }
                }
            }
        }

        active_ = true;
        job_done_.store(false, std::memory_order_relaxed);
        if (n_workers_ == 0) return;

        if (job_n_groups_ == 1) {
            ks_phase1_rem_.store(n_workers_, std::memory_order_relaxed);
            ks_phase2_rem_.store(n_workers_, std::memory_order_relaxed);
        } else {
            pair_next_.store(0, std::memory_order_relaxed);
            pair_rem_.store(job_n_groups_, std::memory_order_relaxed);
        }
        epoch_workers_rem_.store(n_workers_, std::memory_order_relaxed);

        // Dekker publish: increment epoch (seq_cst), then check sleeping_workers_ (seq_cst).
        job_epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
            sleep_cv_.notify_all();
        }
    }

    // Waits for the active job to finish. Optionally records eval/wait times into `stats`.
    void wait(CpuColdStats* stats = nullptr) {
        if (!active_) return;
        const auto t_wait0 = std::chrono::steady_clock::now();
        if (n_workers_ == 0) {
            run_sync_on_caller();
        } else {
            // For k_cold >= 2, the calling thread also pitches in on any remaining unclaimed pairs
            // once it has finished enqueueing GPU work.
            if (job_n_groups_ >= 2) {
                run_pairs_worker(n_workers_);
            }
            spin_until_bounded([&] { return job_done_.load(std::memory_order_acquire); }, static_cast<uint32_t>(std::max(0, spin_us_)));
        }
        const auto t_done = std::chrono::steady_clock::now();
        active_ = false;
        if (stats != nullptr) {
            ++stats->wait_calls;
            stats->cpu_wait_ms += std::chrono::duration<double, std::milli>(t_done - t_wait0).count();
            stats->cpu_eval_ms += std::chrono::duration<double, std::milli>(t_done - t_submit_).count();
        }
    }

    void drain_noexcept() noexcept {
        if (!active_) return;
        if (n_workers_ == 0) {
            active_ = false;
            return;
        }
        spin_until_bounded([&] { return job_done_.load(std::memory_order_acquire); });
        active_ = false;
    }

    bool active() const noexcept { return active_; }

private:
    struct WorkerScratch {
        std::vector<float> gu;
        std::vector<uint16_t> act_bf16;
        std::vector<float> act_rot;
        std::vector<CpuColdQuantXGroup> qi;
        std::vector<float> dn;
        std::vector<float> ks_part;
        std::vector<float> exl3_xg, exl3_xu, exl3_xd, exl3_xpg, exl3_xpu, exl3_xpd, exl3_g, exl3_u, exl3_d;
        std::vector<uint16_t> exl3_act;
    };

    static inline void cpu_pause() noexcept {
#if defined(XE2_CPU_COLD_X86_SIMD)
        _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
        asm volatile("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

    void run_gemv(int bits, const CpuColdQuantXGroup* qg, const uint32_t* W, const uint16_t* U,
                  float* out, int N, int kb0, int kb1) const noexcept {
        if (mode_ == CpuColdMoeMode::ExactW4A15) {
            cpu_cold_xebit_gemv_kslice<true>(bits, isa_, qg, W, U, out, N, kb0, kb1);
        } else {
            cpu_cold_xebit_gemv_kslice<false>(bits, isa_, qg, W, U, out, N, kb0, kb1);
        }
    }

    void run_single_pair(int slot_id, int task_idx) noexcept {
        auto& sc = scratch_[static_cast<size_t>(slot_id)];
        const int H = job_H_;
        const int I = job_I_;
        if (job_tasks_[static_cast<size_t>(task_idx)].is_exl3) {
            const auto& grp = exl3_groups_[static_cast<size_t>(task_idx)];
            const CpuColdExpertTask& tk = job_tasks_[static_cast<size_t>(grp.first_task)];
            const int nr = grp.n_rows;
            if (nr == 1) {
                const uint16_t* xr = job_x_bf16_ + static_cast<size_t>(grp.rows[0]) * static_cast<size_t>(H);
                (void)cpu_cold_exl3_prep_input(xr, tk.Suh_g, sc.exl3_xg.data(), sc.exl3_xpg.data(), H);
                (void)cpu_cold_exl3_prep_input(xr, tk.Suh_u, sc.exl3_xu.data(), sc.exl3_xpu.data(), H);
            } else {
                for (int r = 0; r < nr; ++r) {
                    const uint16_t* xr = job_x_bf16_ + static_cast<size_t>(grp.rows[static_cast<size_t>(r)]) * static_cast<size_t>(H);
                    q4_cpu_cold_exl3_prep_xrot(xr, tk.Suh_g, sc.exl3_xg.data() + static_cast<size_t>(r) * static_cast<size_t>(H), H);
                    q4_cpu_cold_exl3_prep_xrot(xr, tk.Suh_u, sc.exl3_xu.data() + static_cast<size_t>(r) * static_cast<size_t>(H), H);
                }
            }
            cpu_cold_exl3_projection_auto(isa_, tk.exl3_bg, sc.exl3_xg.data(), sc.exl3_xpg.data(), nr,
                                          tk.W_g, tk.Svh_g, sc.exl3_g.data(), H, I, 0, I / 128);
            cpu_cold_exl3_projection_auto(isa_, tk.exl3_bu, sc.exl3_xu.data(), sc.exl3_xpu.data(), nr,
                                          tk.W_u, tk.Svh_u, sc.exl3_u.data(), H, I, 0, I / 128);
            for (int r = 0; r < nr; ++r) {
                const float* gr = sc.exl3_g.data() + static_cast<size_t>(r) * static_cast<size_t>(I);
                const float* ur = sc.exl3_u.data() + static_cast<size_t>(r) * static_cast<size_t>(I);
                uint16_t* ar = sc.exl3_act.data() + static_cast<size_t>(r) * static_cast<size_t>(I);
                for (int i = 0; i < I; ++i) {
                    const float g = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(gr[i]));
                    const float u = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(ur[i]));
                    ar[i] = cpu_cold_f32_to_bf16_rtne((g / (1.0f + std::exp(-g))) * u);
                }
                if (nr == 1) {
                    (void)cpu_cold_exl3_prep_input(ar, tk.Suh_d, sc.exl3_xd.data(), sc.exl3_xpd.data(), I);
                } else {
                    q4_cpu_cold_exl3_prep_xrot(ar, tk.Suh_d, sc.exl3_xd.data() + static_cast<size_t>(r) * static_cast<size_t>(I), I);
                }
            }
            cpu_cold_exl3_projection_auto(isa_, tk.exl3_bd, sc.exl3_xd.data(), sc.exl3_xpd.data(), nr,
                                          tk.W_d, tk.Svh_d, sc.exl3_d.data(), I, H, 0, H / 128);
            for (int r = 0; r < nr; ++r) {
                float* dst = pair_out_.data() + static_cast<size_t>(grp.task_idx[static_cast<size_t>(r)]) * static_cast<size_t>(H);
                const float* dr = sc.exl3_d.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
                const float w = grp.weights[static_cast<size_t>(r)];
                for (int c = 0; c < H; ++c) dst[c] = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(dr[c])) * w;
            }
            return;
        }
        const CpuColdExpertTask& tk = job_tasks_[static_cast<size_t>(task_idx)];
        const int n2 = 2 * I;
        const CpuColdQuantXGroup* qh = row_qh_.data() + static_cast<size_t>(tk.row) * static_cast<size_t>(H / 16);

        run_gemv(tk.gu_bits, qh, tk.W_gu, tk.U_gu, sc.gu.data(), n2, 0, H >> 6);
        for (int i = 0; i < I; ++i) {
            const float bg = tk.Bias_gu ? tk.Bias_gu[i] : 0.0f;
            const float bu = tk.Bias_gu ? tk.Bias_gu[I + i] : 0.0f;
            const float g_val = std::fma(sc.gu[i], tk.D_gu[i], bg);
            const float u_val = std::fma(sc.gu[I + i], tk.D_gu[I + i], bu);
            const float act = (g_val / (1.0f + std::exp(-g_val))) * u_val;
            sc.act_bf16[i] = cpu_cold_f32_to_bf16_rtne(act);
        }
        cpu_cold_fwht128_signed_bf16_to_f32(sc.act_bf16.data(), job_ed_signs_, sc.act_rot.data(), I);
        cpu_cold_quantize_x_groups_f32(sc.act_rot.data(), sc.qi.data(), I);
        run_gemv(tk.dn_bits, sc.qi.data(), tk.W_dn, tk.U_dn, sc.dn.data(), H, 0, I >> 6);

        float* dst = pair_out_.data() + static_cast<size_t>(task_idx) * static_cast<size_t>(H);
        const float w = tk.topk_w;
        for (int c = 0; c < H; ++c) {
            const float b = tk.Bias_dn ? tk.Bias_dn[c] : 0.0f;
            const float out_e = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(std::fma(sc.dn[c], tk.D_dn[c], b)));
            dst[c] = out_e * w;
        }
    }

    // Deterministic reduction in exact router pair order [0..n_tasks-1].
    void finalize_pairs() noexcept {
        const int M = job_M_;
        const int H = job_H_;
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
        std::memset(final_f32_.data(), 0, total * sizeof(float));
        for (int idx = 0; idx < job_n_tasks_; ++idx) {
            const int m = job_tasks_[static_cast<size_t>(idx)].row;
            float* acc = final_f32_.data() + static_cast<size_t>(m) * static_cast<size_t>(H);
            const float* src = pair_out_.data() + static_cast<size_t>(idx) * static_cast<size_t>(H);
            for (int c = 0; c < H; ++c) acc[c] += src[c];
        }
        for (size_t i = 0; i < total; ++i) {
            job_out_bf16_[i] = cpu_cold_f32_to_bf16_rtne(final_f32_[i]);
        }
    }

    void run_pairs_worker(int slot_id) noexcept {
        const int n_work = job_is_exl3_ ? job_n_groups_ : job_n_tasks_;
        for (;;) {
            const int idx = pair_next_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_work) break;
            run_single_pair(slot_id, idx);
            if (pair_rem_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                finalize_pairs();
                job_done_.store(true, std::memory_order_release);
            }
        }
    }

    void run_ksplit_worker(int wid, uint64_t ep) noexcept {
        const CpuColdExpertTask& tk = job_tasks_[0];
        const int H = job_H_;
        const int I = job_I_;
        if (tk.is_exl3) {
            const auto& grp = exl3_groups_[0];
            const int nr = grp.n_rows;
            const int n_nb_i = I / 128, tot_gu_nb = 2 * n_nb_i;
            const int ns_gu = std::min(n_workers_, tot_gu_nb);
            if (wid < ns_gu) {
                const int b0 = (wid * tot_gu_nb) / ns_gu, b1 = ((wid + 1) * tot_gu_nb) / ns_gu;
                if (b0 < n_nb_i)
                    cpu_cold_exl3_projection_auto(isa_, tk.exl3_bg, exl3_ks_xg_.data(), exl3_ks_xpg_.data(), nr,
                                                  tk.W_g, tk.Svh_g, exl3_ks_g_.data(), H, I, b0, std::min(b1, n_nb_i));
                if (b1 > n_nb_i)
                    cpu_cold_exl3_projection_auto(isa_, tk.exl3_bu, exl3_ks_xu_.data(), exl3_ks_xpu_.data(), nr,
                                                  tk.W_u, tk.Svh_u, exl3_ks_u_.data(), H, I, std::max(b0, n_nb_i) - n_nb_i, b1 - n_nb_i);
            }
            if (ks_phase1_rem_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                for (int r = 0; r < nr; ++r) {
                    const float* gr = exl3_ks_g_.data() + static_cast<size_t>(r) * static_cast<size_t>(I);
                    const float* ur = exl3_ks_u_.data() + static_cast<size_t>(r) * static_cast<size_t>(I);
                    uint16_t* ar = ks_act_bf16_.data() + static_cast<size_t>(r) * static_cast<size_t>(I);
                    for (int i = 0; i < I; ++i) {
                        const float g = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(gr[i]));
                        const float u = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(ur[i]));
                        ar[i] = cpu_cold_f32_to_bf16_rtne((g / (1.0f + std::exp(-g))) * u);
                    }
                    if (nr == 1) {
                        (void)cpu_cold_exl3_prep_input(ar, tk.Suh_d, exl3_ks_xd_.data(), exl3_ks_xpd_.data(), I);
                    } else {
                        q4_cpu_cold_exl3_prep_xrot(ar, tk.Suh_d, exl3_ks_xd_.data() + static_cast<size_t>(r) * static_cast<size_t>(I), I);
                    }
                }
                ks_phase2_ready_.store(ep, std::memory_order_release);
            } else {
                spin_until_bounded([&] { return ks_phase2_ready_.load(std::memory_order_acquire) == ep; });
            }
            const int n_nb_h = H / 128, ns_dn = std::min(n_workers_, n_nb_h);
            if (wid < ns_dn) {
                const int b0 = (wid * n_nb_h) / ns_dn, b1 = ((wid + 1) * n_nb_h) / ns_dn;
                cpu_cold_exl3_projection_auto(isa_, tk.exl3_bd, exl3_ks_xd_.data(), exl3_ks_xpd_.data(), nr,
                                              tk.W_d, tk.Svh_d, exl3_ks_d_.data(), I, H, b0, b1);
            }
            if (ks_phase2_rem_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                for (int r = 0; r < nr; ++r) {
                    float* dst = pair_out_.data() + static_cast<size_t>(grp.task_idx[static_cast<size_t>(r)]) * static_cast<size_t>(H);
                    const float* dr = exl3_ks_d_.data() + static_cast<size_t>(r) * static_cast<size_t>(H);
                    const float wt = grp.weights[static_cast<size_t>(r)];
                    for (int c = 0; c < H; ++c) dst[c] = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(dr[c])) * wt;
                }
                finalize_pairs();
                job_done_.store(true, std::memory_order_release);
            }
            return;
        }
        const int n2 = 2 * I;
        const int n_kb_gu = H >> 6;
        const int ns_gu = std::min(n_workers_, n_kb_gu);
        if (wid < ns_gu) {
            const int kb0 = (wid * n_kb_gu) / ns_gu;
            const int kb1 = ((wid + 1) * n_kb_gu) / ns_gu;
            const CpuColdQuantXGroup* qh = row_qh_.data() + static_cast<size_t>(tk.row) * static_cast<size_t>(H / 16);
            run_gemv(tk.gu_bits, qh, tk.W_gu, tk.U_gu, scratch_[static_cast<size_t>(wid)].ks_part.data(), n2, kb0, kb1);
        }
        if (ks_phase1_rem_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            for (int i = 0; i < I; ++i) {
                float sg = 0.0f, su = 0.0f;
                for (int w = 0; w < ns_gu; ++w) {
                    const float* p = scratch_[static_cast<size_t>(w)].ks_part.data();
                    sg += p[i];
                    su += p[I + i];
                }
                const float bg = tk.Bias_gu ? tk.Bias_gu[i] : 0.0f;
                const float bu = tk.Bias_gu ? tk.Bias_gu[I + i] : 0.0f;
                const float g_val = std::fma(sg, tk.D_gu[i], bg);
                const float u_val = std::fma(su, tk.D_gu[I + i], bu);
                const float act = (g_val / (1.0f + std::exp(-g_val))) * u_val;
                ks_act_bf16_[i] = cpu_cold_f32_to_bf16_rtne(act);
            }
            cpu_cold_fwht128_signed_bf16_to_f32(ks_act_bf16_.data(), job_ed_signs_, ks_act_rot_.data(), I);
            cpu_cold_quantize_x_groups_f32(ks_act_rot_.data(), ks_qi_.data(), I);
            ks_phase2_ready_.store(ep, std::memory_order_release);
        } else {
            spin_until_bounded([&] { return ks_phase2_ready_.load(std::memory_order_acquire) == ep; });
        }

        const int n_kb_dn = I >> 6;
        const int ns_dn = std::min(n_workers_, n_kb_dn);
        if (wid < ns_dn) {
            const int kb0 = (wid * n_kb_dn) / ns_dn;
            const int kb1 = ((wid + 1) * n_kb_dn) / ns_dn;
            run_gemv(tk.dn_bits, ks_qi_.data(), tk.W_dn, tk.U_dn, scratch_[static_cast<size_t>(wid)].ks_part.data(), H, kb0, kb1);
        }
        if (ks_phase2_rem_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const int M = job_M_;
            if (M > 1) {
                std::memset(job_out_bf16_, 0, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(uint16_t));
            }
            uint16_t* dst = job_out_bf16_ + static_cast<size_t>(tk.row) * static_cast<size_t>(H);
            const float wt = tk.topk_w;
            for (int c = 0; c < H; ++c) {
                float sd = 0.0f;
                for (int w = 0; w < ns_dn; ++w) {
                    sd += scratch_[static_cast<size_t>(w)].ks_part[c];
                }
                const float b = tk.Bias_dn ? tk.Bias_dn[c] : 0.0f;
                const float out_e = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(std::fma(sd, tk.D_dn[c], b)));
                dst[c] = cpu_cold_f32_to_bf16_rtne(out_e * wt);
            }
            job_done_.store(true, std::memory_order_release);
        }
    }

    void run_sync_on_caller() noexcept {
        const int n_work = job_is_exl3_ ? job_n_groups_ : job_n_tasks_;
        for (int idx = 0; idx < n_work; ++idx) {
            run_single_pair(0, idx);
        }
        finalize_pairs();
    }

    void worker_loop(int wid) noexcept {
        cpu_cold_reset_worker_affinity_if_pinned();
        uint64_t seen_epoch = 0;
        for (;;) {
            uint64_t cur = job_epoch_.load(std::memory_order_acquire);
            if (cur == seen_epoch && !stop_.load(std::memory_order_acquire)) {
                if (spin_us_ > 0) {
                    const auto spin_start = std::chrono::steady_clock::now();
                    for (;;) {
                        for (int k = 0; k < 64; ++k) {
                            cpu_pause();
                            cur = job_epoch_.load(std::memory_order_acquire);
                            if (cur != seen_epoch || stop_.load(std::memory_order_acquire)) break;
                        }
                        if (cur != seen_epoch || stop_.load(std::memory_order_acquire)) break;
                        if (std::chrono::steady_clock::now() - spin_start >= std::chrono::microseconds(spin_us_)) break;
                    }
                }
            }
            if (cur == seen_epoch && !stop_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(sleep_mtx_);
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                sleep_cv_.wait(lk, [&] {
                    return stop_.load(std::memory_order_seq_cst) ||
                           job_epoch_.load(std::memory_order_seq_cst) != seen_epoch;
                });
                sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
                cur = job_epoch_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen_epoch = cur;
            if (job_n_groups_ == 1) {
                run_ksplit_worker(wid, seen_epoch);
            } else {
                run_pairs_worker(wid);
            }
            epoch_workers_rem_.fetch_sub(1, std::memory_order_release);
        }
    }

    int nt_ = 1;
    int n_workers_ = 0;
    int max_H_ = 0;
    int max_I_ = 0;
    CpuColdMoeMode mode_ = CpuColdMoeMode::Off;
    CpuColdIsa isa_ = CpuColdIsa::Scalar;
    int spin_us_ = 200;

    bool active_ = false;
    std::chrono::steady_clock::time_point t_submit_{};

    // Per-job state (written by submit_async before releasing job_epoch_, read by workers)
    int job_M_ = 0;
    int job_I_ = 0;
    int job_H_ = 0;
    int job_n_tasks_ = 0;
    int job_n_groups_ = 0;
    const int8_t* job_ed_signs_ = nullptr;
    const uint16_t* job_x_bf16_ = nullptr;
    uint16_t* job_out_bf16_ = nullptr;
    bool job_is_exl3_ = false;
    std::array<CpuColdExpertTask, kMaxPairs> job_tasks_{};
    std::array<Q4Exl3ColdGroup, kMaxPairs> exl3_groups_{};
    std::array<uint8_t, kMaxRows> row_used_{};

    // Scratch buffers (allocated once at construction; zero heap allocs per layer)
    std::vector<WorkerScratch> scratch_;
    std::vector<CpuColdQuantXGroup> row_qh_;
    std::vector<CpuColdQuantXGroup> ks_qi_;
    std::vector<uint16_t> ks_act_bf16_;
    std::vector<float> ks_act_rot_;
    std::vector<float> exl3_ks_xg_;
    std::vector<float> exl3_ks_xu_;
    std::vector<float> exl3_ks_xd_;
    std::vector<float> exl3_ks_xpg_;
    std::vector<float> exl3_ks_xpu_;
    std::vector<float> exl3_ks_xpd_;
    std::vector<float> exl3_ks_g_;
    std::vector<float> exl3_ks_u_;
    std::vector<float> exl3_ks_d_;
    std::vector<float> pair_out_;
    std::vector<float> final_f32_;

    // Synchronization
    std::atomic<uint64_t> job_epoch_{0};
    std::atomic<bool>     stop_{false};
    std::atomic<bool>     job_done_{true};
    std::atomic<int>      sleeping_workers_{0};
    std::atomic<int>      pair_next_{0};
    std::atomic<int>      pair_rem_{0};
    std::atomic<int>      epoch_workers_rem_{0};
    std::atomic<int>      ks_phase1_rem_{0};
    std::atomic<int>      ks_phase2_rem_{0};
    std::atomic<uint64_t> ks_phase2_ready_{0};

    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;
    std::vector<std::thread> workers_;
};

} // namespace xe2
