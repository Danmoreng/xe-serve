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
inline constexpr int kCpuColdMaxPairs = 64;

inline constexpr bool cpu_cold_moe_layer_eligible(int gu_bits, int dn_bits, bool gu_i8, bool dn_i8,
                                                  int top_k, int H, int I, int gu_K, int gu_N, int dn_N) noexcept {
    return (gu_bits == 3 || gu_bits == 4) && (dn_bits == 3 || dn_bits == 4) &&
           !gu_i8 && !dn_i8 &&
           top_k >= 1 && top_k <= kCpuColdMaxTopK &&
           H > 0 && (H & 127) == 0 &&
           I > 0 && (I & 127) == 0 &&
           gu_K == H && gu_N == 2 * I && dn_N == H;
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
    int gu_bits = 4;                   // 3 (XeBit3) or 4 (XeBit4)
    int dn_bits = 4;                   // 3 (XeBit3) or 4 (XeBit4)
    const uint32_t* W_gu = nullptr;    // [3*(H/32), 2*I] for 3b or [H/8, 2*I] for 4b
    const uint16_t* U_gu = nullptr;    // [H/64, 2*I]
    const float*    D_gu = nullptr;    // [2*I]
    const float*    Bias_gu = nullptr; // [2*I] or nullptr
    const uint32_t* W_dn = nullptr;    // [3*(I/32), H] for 3b or [I/8, H] for 4b
    const uint16_t* U_dn = nullptr;    // [I/64, H]
    const float*    D_dn = nullptr;    // [H]
    const float*    Bias_dn = nullptr; // [H] or nullptr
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
// Persistent Low-Latency Hybrid Spin-Then-Sleep Thread Pool
// =========================================================================

class CpuColdMoePool {
public:
    static constexpr int kMaxRows = 8;
    static constexpr int kMaxPairs = 64;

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
        }
        row_qh_.resize(static_cast<size_t>(kMaxRows) * static_cast<size_t>(max_H_ / 16));
        ks_qi_.resize(static_cast<size_t>(max_I_ / 16));
        ks_act_bf16_.resize(static_cast<size_t>(max_I_));
        ks_act_rot_.resize(static_cast<size_t>(max_I_));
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

        t_submit_ = std::chrono::steady_clock::now();
        job_M_ = M;
        job_I_ = I;
        job_H_ = H;
        job_n_tasks_ = n_tasks;
        job_ed_signs_ = ed_signs;
        job_out_bf16_ = out_bf16;
        row_used_.fill(0u);
        for (int i = 0; i < n_tasks; ++i) {
            if (tasks[i].row < 0 || tasks[i].row >= M) {
                throw std::invalid_argument("CpuColdMoePool: task row out of range [0, M)");
            }
            if ((tasks[i].gu_bits != 3 && tasks[i].gu_bits != 4) ||
                (tasks[i].dn_bits != 3 && tasks[i].dn_bits != 4)) {
                throw std::invalid_argument("CpuColdMoePool: task gu_bits and dn_bits must be 3 or 4");
            }
            job_tasks_[static_cast<size_t>(i)] = tasks[i];
            row_used_[static_cast<size_t>(tasks[i].row)] = 1u;
        }
        // Pre-quantize each active input row ONCE (shared across all cold experts for that row).
        const int ng_h = H / 16;
        for (int m = 0; m < M; ++m) {
            if (row_used_[static_cast<size_t>(m)]) {
                cpu_cold_quantize_x_groups_bf16(
                    x_rot_bf16 + static_cast<size_t>(m) * static_cast<size_t>(H),
                    row_qh_.data() + static_cast<size_t>(m) * static_cast<size_t>(ng_h),
                    H);
            }
        }

        active_ = true;
        job_done_.store(false, std::memory_order_relaxed);

        if (n_workers_ == 0) {
            // Single-thread mode (XE_MOE_CPU_COLD_THREADS=1): zero background threads; execute in wait().
            return;
        }

        if (n_tasks == 1) {
            ks_phase1_rem_.store(n_workers_, std::memory_order_relaxed);
            ks_phase2_rem_.store(n_workers_, std::memory_order_relaxed);
        } else {
            pair_next_.store(0, std::memory_order_relaxed);
            pair_rem_.store(n_tasks, std::memory_order_relaxed);
        }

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
            if (job_n_tasks_ >= 2) {
                run_pairs_worker(n_workers_);
            }
            while (!job_done_.load(std::memory_order_acquire)) {
                cpu_pause();
            }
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
        while (!job_done_.load(std::memory_order_acquire)) {
            cpu_pause();
        }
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
        const CpuColdExpertTask& tk = job_tasks_[static_cast<size_t>(task_idx)];
        const int H = job_H_;
        const int I = job_I_;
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
        for (;;) {
            const int idx = pair_next_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= job_n_tasks_) break;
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
            while (ks_phase2_ready_.load(std::memory_order_acquire) != ep) {
                cpu_pause();
            }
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
        for (int idx = 0; idx < job_n_tasks_; ++idx) {
            run_single_pair(0, idx);
        }
        finalize_pairs();
    }

    void worker_loop(int wid) noexcept {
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
            if (job_n_tasks_ == 1) {
                run_ksplit_worker(wid, seen_epoch);
            } else {
                run_pairs_worker(wid);
            }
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
    const int8_t* job_ed_signs_ = nullptr;
    uint16_t* job_out_bf16_ = nullptr;
    std::array<CpuColdExpertTask, kMaxPairs> job_tasks_{};
    std::array<uint8_t, kMaxRows> row_used_{};

    // Scratch buffers (allocated once at construction; zero heap allocs per layer)
    std::vector<WorkerScratch> scratch_;
    std::vector<CpuColdQuantXGroup> row_qh_;
    std::vector<CpuColdQuantXGroup> ks_qi_;
    std::vector<uint16_t> ks_act_bf16_;
    std::vector<float> ks_act_rot_;
    std::vector<float> pair_out_;
    std::vector<float> final_f32_;

    // Synchronization
    std::atomic<uint64_t> job_epoch_{0};
    std::atomic<bool>     stop_{false};
    std::atomic<bool>     job_done_{true};
    std::atomic<int>      sleeping_workers_{0};
    std::atomic<int>      pair_next_{0};
    std::atomic<int>      pair_rem_{0};
    std::atomic<int>      ks_phase1_rem_{0};
    std::atomic<int>      ks_phase2_rem_{0};
    std::atomic<uint64_t> ks_phase2_ready_{0};

    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;
    std::vector<std::thread> workers_;
};

} // namespace xe2
