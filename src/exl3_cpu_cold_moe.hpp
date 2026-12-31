// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hybrid CPU-compute cold-RAM EXL3 (mul1) MoE module for DeepSeek-V4.1 and GLM engines.
//
// Evaluates RAM-resident EXL3 `mul1` experts directly from already-packed host expert-slot
// bytes (the supertile layout written by `exl3_pack_supertile` / the GPU repack kernel), so a
// cold expert costs zero PCIe weight movement and zero VRAM evictions: only the compact
// [M, H] FP32 partial is handed back to the engine.
//
// The hot path reads host slots in place (no duplication), shards output N tiles across a
// persistent worker pool, and accumulates weighted SwiGLU expert outputs into a caller-owned
// FP32 [M, H] accumulator. Pure host C++20 with no Level-Zero dependency.

#include "adaptive_wait.hpp"
#include "qwen4_exl3.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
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
#define XE_EXL3_CPU_COLD_X86_SIMD 1
#if defined(__clang__)
#if __clang_major__ >= 9
#define XE_EXL3_CPU_COLD_HAS_AVX2_TARGET 1
#endif
#elif defined(__GNUC__)
#if __GNUC__ >= 9
#define XE_EXL3_CPU_COLD_HAS_AVX2_TARGET 1
#endif
#endif
#endif

namespace xe2 {

// =========================================================================
// Configuration & Capabilities
// =========================================================================

inline constexpr int kExl3CpuColdMaxTokens = 16;
inline constexpr int kExl3CpuColdMaxRowsPerExpert = 16;
inline constexpr int kExl3CpuColdMaxPairs = 256;

inline constexpr bool exl3_cpu_cold_bits2_supported(int bits2) noexcept {
    return bits2 == 2 || bits2 == 3 || bits2 == 4 || bits2 == 5 ||
           bits2 == 6 || bits2 == 7 || bits2 == 8 || bits2 == 10 || bits2 == 12;
}

enum class Exl3CpuColdIsa {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2
};

inline const char* exl3_cpu_cold_isa_name(Exl3CpuColdIsa isa) noexcept {
    switch (isa) {
        case Exl3CpuColdIsa::Avx2:   return "avx2";
        case Exl3CpuColdIsa::Scalar: return "scalar";
        default:                     return "auto";
    }
}

inline Exl3CpuColdIsa exl3_cpu_cold_detect_isa() noexcept {
#if defined(XE_EXL3_CPU_COLD_HAS_AVX2_TARGET)
    static const Exl3CpuColdIsa detected = []() noexcept -> Exl3CpuColdIsa {
#if defined(__GNUC__) && !defined(__clang__)
        __builtin_cpu_init();
#endif
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
            __builtin_cpu_supports("f16c")) {
            return Exl3CpuColdIsa::Avx2;
        }
        return Exl3CpuColdIsa::Scalar;
    }();
    return detected;
#else
    return Exl3CpuColdIsa::Scalar;
#endif
}

inline Exl3CpuColdIsa exl3_cpu_cold_resolve_isa(Exl3CpuColdIsa requested) noexcept {
    if (requested == Exl3CpuColdIsa::Auto) return exl3_cpu_cold_detect_isa();
    if (requested == Exl3CpuColdIsa::Avx2) {
        return exl3_cpu_cold_detect_isa() == Exl3CpuColdIsa::Avx2 ? Exl3CpuColdIsa::Avx2
                                                                 : Exl3CpuColdIsa::Scalar;
    }
    return Exl3CpuColdIsa::Scalar;
}

inline int exl3_cpu_cold_default_threads(unsigned hw_concurrency = std::thread::hardware_concurrency()) noexcept {
    if (const char* e = std::getenv("XE_EXL3_CPU_THREADS"); e && *e) {
        char* end = nullptr;
        const long v = (e[0] >= '1' && e[0] <= '9') ? std::strtol(e, &end, 10) : 0;
        if (v >= 1 && v <= 64 && end && *end == '\0') return static_cast<int>(v);
    }
    const int hw = static_cast<int>(hw_concurrency);
    return std::max(1, std::min(16, hw > 0 ? hw : 4));
}

// Fail-closed parser for XE_GLM5_CPU_COLD / XE_DSV41_CPU_COLD (0 = off, 1..8 = max RAM experts/layer on CPU).
inline int exl3_cpu_cold_parse_max(const char* name, const char* v, int dflt = 0) {
    if (!v || !*v) return dflt;
    char* end = nullptr;
    const bool digits = v[0] >= '0' && v[0] <= '9';
    const long val = digits ? std::strtol(v, &end, 10) : -1;
    if (!digits || !end || *end != '\0' || val < 0 || val > 8) {
        throw std::runtime_error(std::string("Fail-closed: ") + name + " must be in [0, 8] (got '" + v + "')");
    }
    return static_cast<int>(val);
}

// Optimal portable CPU/GPU split for `n_ram` RAM-resident experts during decode/verify:
// minimizes wall time max(k * cpu_ms, vram_ms + (n_ram - k) * bcs_ms) over k in [0, min(n_ram, max_cpu)].
// Adapts automatically to any CPU speed and PCIe link bandwidth without hardware-specific hardcoding.
inline int exl3_cpu_cold_pick_count(int n_ram, int max_cpu, double cpu_ms_per_exp, double bcs_ms_per_exp,
                                    double vram_ms = 0.25) noexcept {
    if (n_ram <= 0 || max_cpu <= 0 || cpu_ms_per_exp <= 0.0 || bcs_ms_per_exp <= 0.0) return 0;
    int best_k = 0;
    double best_t = vram_ms + static_cast<double>(n_ram) * bcs_ms_per_exp;
    const int lim = std::min(n_ram, max_cpu);
    for (int k = 1; k <= lim; ++k) {
        const double t_cpu = static_cast<double>(k) * cpu_ms_per_exp;
        const double t_gpu = vram_ms + static_cast<double>(n_ram - k) * bcs_ms_per_exp;
        const double t = std::max(t_cpu, t_gpu);
        if (t < best_t) {
            best_t = t;
            best_k = k;
        }
    }
    return best_k;
}

// =========================================================================
// Per-Bitrate Supertile -> Raw 16x16 Tile Map & Decode Tables
// =========================================================================

struct Exl3CpuColdTileSrc {
    uint16_t idx = 0;   // index into sc[8][48] flat buffer (c0 * 48 + q)
    uint8_t shift = 0;  // 16 for high halfword, 0 for low halfword
    uint8_t pad = 0;
};

struct Exl3CpuColdDecodeTable {
    int bits2 = 0;
    int nwords = 0;     // 4 * bits2 (u32 words per raw 16x16 tile)
    int rpb = 0;        // 2 * bits2 (packed rows per 128-K block)
    uint16_t base_bit[32] = {};
    uint8_t off[32][8] = {};
    alignas(32) int64_t shift_lo[32][4] = {};
    alignas(32) int64_t shift_hi[32][4] = {};
    Exl3CpuColdTileSrc lo[8 * 48] = {};
    Exl3CpuColdTileSrc hi[8 * 48] = {};
};

inline const Exl3CpuColdDecodeTable& exl3_cpu_cold_decode_table(int bits2) {
    static const std::array<Exl3CpuColdDecodeTable, 13> tables = [] {
        std::array<Exl3CpuColdDecodeTable, 13> t{};
        const int rates[] = {2, 3, 4, 5, 6, 7, 8, 10, 12};
        for (int b : rates) {
            Exl3CpuColdDecodeTable& d = t[static_cast<size_t>(b)];
            d.bits2 = b;
            d.nwords = 4 * b;
            d.rpb = 2 * b;
            const auto ends = exl3_bit_end_positions(b);
            const int nbits = 128 * b;
            for (int g = 0; g < 32; ++g) {
                int base = ends[static_cast<size_t>(8 * g)] - 16;
                base %= nbits;
                if (base < 0) base += nbits;
                d.base_bit[g] = static_cast<uint16_t>(base);
                for (int u = 0; u < 8; ++u) {
                    const int j = 8 * g + u;
                    const int off = ends[static_cast<size_t>(j)] - ends[static_cast<size_t>(8 * g)];
                    d.off[g][u] = static_cast<uint8_t>(off);
                    const int64_t sh = 48 - off;
                    if (u < 4) d.shift_lo[g][u] = sh;
                    else d.shift_hi[g][u - 4] = sh;
                }
            }
            for (int kt = 0; kt < 8; ++kt) {
                for (int w = 0; w < d.nwords; ++w) {
                    for (int half = 0; half < 2; ++half) {
                        const int p = 2 * w + half;
                        const int ps = p ^ 1;
                        const int c0 = ps / b;
                        const int j = ps % b;
                        const int hc = kt * b + j;
                        const int q = hc / 2;
                        const int h16 = hc % 2;
                        Exl3CpuColdTileSrc s{};
                        s.idx = static_cast<uint16_t>(c0 * 48 + q);
                        s.shift = static_cast<uint8_t>(h16 == 0 ? 16 : 0);
                        if (half == 0) d.lo[static_cast<size_t>(kt) * static_cast<size_t>(d.nwords) + static_cast<size_t>(w)] = s;
                        else d.hi[static_cast<size_t>(kt) * static_cast<size_t>(d.nwords) + static_cast<size_t>(w)] = s;
                    }
                }
            }
        }
        return t;
    }();
    if (bits2 < 0 || bits2 > 12 || tables[static_cast<size_t>(bits2)].nwords == 0) {
        throw std::invalid_argument("exl3_cpu_cold_decode_table: unsupported bits2=" + std::to_string(bits2));
    }
    return tables[static_cast<size_t>(bits2)];
}

// =========================================================================
// Projection N-Block Matvec (128 output columns, K = 128 * n_kblk)
//   y[n] = svh[n] * FWHT128_n( sum_k x_rot[k] * T[k, n] )
// where x_rot = FWHT128_k(x * suh) is prepared once per pair row.
// =========================================================================

inline void exl3_cpu_cold_projection_nblock_scalar(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ w_pack,
    const uint16_t* __restrict__ svh,
    int K, int N, int bits2, int nb,
    float* __restrict__ y_out) {
    const auto& tbl = exl3_cpu_cold_decode_table(bits2);
    const int nwords = tbl.nwords;
    const int rpb = tbl.rpb;
    const int n_kblk = K / 128;
    const auto& lut = exl3_mul1_lut();
    alignas(64) float z[128];
    alignas(64) uint32_t sc[8 * 48];
    alignas(64) uint32_t pw[52];
    for (int tt = 0; tt < 8; ++tt) {
        const int tn = nb * 8 + tt;
        float z16[16] = {};
        const size_t col_base = static_cast<size_t>(tn) * 16u;
        for (int kb = 0; kb < n_kblk; ++kb) {
            for (int r = 0; r < rpb; ++r) {
                const uint32_t* rowp = w_pack + (static_cast<size_t>(kb * rpb + r) * static_cast<size_t>(N) + col_base);
                for (int c0 = 0; c0 < 8; ++c0) {
                    sc[c0 * 48 + 2 * r] = rowp[c0];
                    sc[c0 * 48 + 2 * r + 1] = rowp[c0 + 8];
                }
            }
            for (int kt = 0; kt < 8; ++kt) {
                for (int w = 0; w < nwords; ++w) {
                    const Exl3CpuColdTileSrc a = tbl.lo[static_cast<size_t>(kt) * static_cast<size_t>(nwords) + static_cast<size_t>(w)];
                    const Exl3CpuColdTileSrc b = tbl.hi[static_cast<size_t>(kt) * static_cast<size_t>(nwords) + static_cast<size_t>(w)];
                    const uint32_t lo = (sc[a.idx] >> a.shift) & 0xFFFFu;
                    const uint32_t hi = (sc[b.idx] >> b.shift) & 0xFFFFu;
                    pw[w] = lo | (hi << 16);
                }
                pw[nwords] = pw[0];
                pw[nwords + 1] = pw[1];
                const float* xt = x_rot + static_cast<size_t>(kb * 8 + kt) * 16u;
                for (int c0 = 0; c0 < 8; ++c0) {
                    for (int g = 0; g < 4; ++g) {
                        const int t = c0 * 4 + g;
                        const int w = static_cast<int>(tbl.base_bit[t]) >> 5;
                        const int bo = static_cast<int>(tbl.base_bit[t]) & 31;
                        const uint64_t A = (static_cast<uint64_t>(pw[w]) << 32) | pw[w + 1];
                        uint64_t win;
                        if (bo == 0) {
                            win = A;
                        } else {
                            const uint64_t B = (static_cast<uint64_t>(pw[w + 1]) << 32) | pw[w + 2];
                            win = (A << bo) | (B >> (32 - bo));
                        }
                        const int r0 = 2 * g;
                        for (int u = 0; u < 8; ++u) {
                            const uint32_t st = static_cast<uint32_t>((win >> (48 - tbl.off[t][u])) & 0xFFFFu);
                            const float wv = lut[st];
                            const int ur = u & 3;
                            const int rr = r0 + (ur < 2 ? ur : ur + 6);
                            const int cc = c0 + (u >= 4 ? 8 : 0);
                            z16[cc] += wv * xt[rr];
                        }
                    }
                }
            }
        }
        for (int i = 0; i < 16; ++i) z[tt * 16 + i] = z16[i];
    }
    exl3_fwht_inplace(z, 128);
    for (int i = 0; i < 128; ++i) {
        y_out[i] = z[i] * exl3_f16_to_f32(svh[nb * 128 + i]);
    }
}

#if defined(XE_EXL3_CPU_COLD_HAS_AVX2_TARGET)
#define XE_EXL3_CPU_COLD_AVX2_TARGET __attribute__((target("avx2,fma,f16c")))

template <int Bits2>
static XE_EXL3_CPU_COLD_AVX2_TARGET void exl3_cpu_cold_projection_nblock_avx2_multi(
    const float* __restrict__ x_rot_base,
    int n_rows,
    const uint32_t* __restrict__ w_pack,
    const uint16_t* __restrict__ svh,
    int K, int N, int nb,
    float* __restrict__ y_out_base) {
    static_assert(Bits2 == 2 || Bits2 == 3 || Bits2 == 4 || Bits2 == 5 || Bits2 == 6 || Bits2 == 7 ||
                  Bits2 == 8 || Bits2 == 10 || Bits2 == 12, "unsupported EXL3 bits2");
    constexpr int nwords = 4 * Bits2;
    constexpr int rpb = 2 * Bits2;
    const auto& tbl = exl3_cpu_cold_decode_table(Bits2);
    const int n_kblk = K / 128;

    const __m256i vmul = _mm256_set1_epi32(static_cast<int>(kExl3Mul1Const));
    const __m256i vones8 = _mm256_set1_epi8(1);
    const __m256i vones16 = _mm256_set1_epi16(1);
    const __m256i vmask16_32 = _mm256_set1_epi32(0xFFFF);
    const __m256 vC = _mm256_set1_ps(kExl3CMul1F32);
    const __m256 vD2 = _mm256_set1_ps(1024.0f * kExl3CMul1F32 + kExl3DMul1F32);

    // Tile in groups of up to 4 rows sharing one supertile unpack + bit-exact FP16 mul1 dequant pass.
    for (int r_off = 0; r_off < n_rows; r_off += 4) {
        const int nr = std::min(4, n_rows - r_off);
        alignas(64) float z[4][128];
        for (int tt = 0; tt < 8; ++tt) {
            const int tn = nb * 8 + tt;
            __m256 acc[4][8];
            for (int r = 0; r < nr; ++r)
                for (int c0 = 0; c0 < 8; ++c0) acc[r][c0] = _mm256_setzero_ps();
            const size_t col_base = static_cast<size_t>(tn) * 16u;
            for (int kb = 0; kb < n_kblk; ++kb) {
                if (kb + 1 < n_kblk) {
                    const uint32_t* next_p = w_pack + (static_cast<size_t>((kb + 1) * rpb) * static_cast<size_t>(N) + col_base);
                    _mm_prefetch(reinterpret_cast<const char*>(next_p), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(next_p + N), _MM_HINT_T0);
                }
                alignas(64) uint32_t sc[8 * 48];
                for (int r = 0; r < rpb; ++r) {
                    const uint32_t* rowp = w_pack + (static_cast<size_t>(kb * rpb + r) * static_cast<size_t>(N) + col_base);
                    for (int c0 = 0; c0 < 8; ++c0) {
                        sc[c0 * 48 + 2 * r] = rowp[c0];
                        sc[c0 * 48 + 2 * r + 1] = rowp[c0 + 8];
                    }
                }
                for (int kt = 0; kt < 8; ++kt) {
                    alignas(64) uint32_t pw[52];
                    for (int w = 0; w < nwords; ++w) {
                        const Exl3CpuColdTileSrc a = tbl.lo[static_cast<size_t>(kt) * nwords + static_cast<size_t>(w)];
                        const Exl3CpuColdTileSrc b = tbl.hi[static_cast<size_t>(kt) * nwords + static_cast<size_t>(w)];
                        const uint32_t lo = (sc[a.idx] >> a.shift) & 0xFFFFu;
                        const uint32_t hi = (sc[b.idx] >> b.shift) & 0xFFFFu;
                        pw[w] = lo | (hi << 16);
                    }
                    pw[nwords] = pw[0];
                    pw[nwords + 1] = pw[1];
                    const size_t x_off = static_cast<size_t>(kb * 8 + kt) * 16u;
                    for (int g = 0; g < 4; ++g) {
                        __m256 xv[4];
                        for (int r = 0; r < nr; ++r) {
                            const float* xt = x_rot_base + static_cast<size_t>(r_off + r) * static_cast<size_t>(K) + x_off;
                            const float r0 = xt[2 * g];
                            const float r1 = xt[2 * g + 1];
                            const float r2 = xt[2 * g + 8];
                            const float r3 = xt[2 * g + 9];
                            // Interleaved pairs match blend_epi32(st0, slli(st1, 32), 0xAA): [s0,s4,s1,s5,s2,s6,s3,s7]
                            xv[r] = _mm256_setr_ps(r0, r0, r1, r1, r2, r2, r3, r3);
                        }
                        for (int c0 = 0; c0 < 8; ++c0) {
                            const int t = c0 * 4 + g;
                            const int w = static_cast<int>(tbl.base_bit[t]) >> 5;
                            const int bo = static_cast<int>(tbl.base_bit[t]) & 31;
                            const uint64_t A = (static_cast<uint64_t>(pw[w]) << 32) | pw[w + 1];
                            uint64_t win;
                            if (bo == 0) {
                                win = A;
                            } else {
                                const uint64_t B = (static_cast<uint64_t>(pw[w + 1]) << 32) | pw[w + 2];
                                win = (A << bo) | (B >> (32 - bo));
                            }
                            const __m256i w64 = _mm256_set1_epi64x(static_cast<long long>(win));
                            const __m256i sh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tbl.shift_lo[t]));
                            const __m256i sh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tbl.shift_hi[t]));
                            const __m256i st0 = _mm256_srlv_epi64(w64, sh0);
                            const __m256i st1 = _mm256_srlv_epi64(w64, sh1);
                            const __m256i st = _mm256_and_si256(
                                _mm256_blend_epi32(st0, _mm256_slli_epi64(st1, 32), 0xAA), vmask16_32);
                            const __m256i prod = _mm256_mullo_epi32(st, vmul);
                            const __m256i b16 = _mm256_maddubs_epi16(prod, vones8);
                            const __m256i b32 = _mm256_madd_epi16(b16, vones16);
                            const __m256 f = _mm256_cvtepi32_ps(b32);
                            const __m256 ff = _mm256_fmadd_ps(f, vC, vD2);
                            // FP16 round-to-nearest-even in the FP32 bit domain.  All mul1 outputs
                            // are normal in FP16, so adding the round/borrow carry into the exponent
                            // and clearing the low 13 mantissa bits is exactly cvtps_ph+cvtph_ps.
                            const __m256i fb = _mm256_castps_si256(ff);
                            const __m256i rc = _mm256_and_si256(_mm256_srli_epi32(fb, 13), _mm256_set1_epi32(1));
                            const __m256i rb = _mm256_add_epi32(fb, _mm256_add_epi32(_mm256_set1_epi32(0x0FFF), rc));
                            const __m256 w8 = _mm256_castsi256_ps(_mm256_and_si256(rb, _mm256_set1_epi32(static_cast<int>(0xFFFFE000u))));
                            for (int r = 0; r < nr; ++r) acc[r][c0] = _mm256_fmadd_ps(w8, xv[r], acc[r][c0]);
                        }
                    }
                }
            }
            for (int r = 0; r < nr; ++r) {
                for (int c0 = 0; c0 < 8; ++c0) {
                    const __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc[r][c0]),
                                                   _mm256_extractf128_ps(acc[r][c0], 1));
                    const __m128 s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
                    alignas(16) float tmp[4];
                    _mm_store_ps(tmp, s64);
                    z[r][tt * 16 + c0] = tmp[0];
                    z[r][tt * 16 + c0 + 8] = tmp[1];
                }
            }
        }
        for (int r = 0; r < nr; ++r) {
            exl3_fwht_inplace(z[r], 128);
            float* yo = y_out_base + static_cast<size_t>(r_off + r) * 128u;
            for (int i = 0; i < 128; ++i) yo[i] = z[r][i] * exl3_f16_to_f32(svh[nb * 128 + i]);
        }
    }
}


template <int Bits2>
static XE_EXL3_CPU_COLD_AVX2_TARGET void exl3_cpu_cold_projection_nblock_avx2(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ w_pack,
    const uint16_t* __restrict__ svh,
    int K, int N, int nb,
    float* __restrict__ y_out) {
    exl3_cpu_cold_projection_nblock_avx2_multi<Bits2>(x_rot, 1, w_pack, svh, K, N, nb, y_out);
}
#undef XE_EXL3_CPU_COLD_AVX2_TARGET
#endif

inline void exl3_cpu_cold_projection_nblock_multi(
    Exl3CpuColdIsa isa,
    const float* x_rot_base,
    int n_rows,
    const uint32_t* w_pack,
    const uint16_t* svh,
    int K, int N, int bits2, int nb,
    float* y_out_base) {
#if defined(XE_EXL3_CPU_COLD_HAS_AVX2_TARGET)
    if (isa == Exl3CpuColdIsa::Avx2) {
        switch (bits2) {
            case 2:  exl3_cpu_cold_projection_nblock_avx2_multi<2>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return;
            case 3:  exl3_cpu_cold_projection_nblock_avx2_multi<3>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return;
            case 4:  exl3_cpu_cold_projection_nblock_avx2_multi<4>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return;
            case 5:  exl3_cpu_cold_projection_nblock_avx2_multi<5>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return;
            case 6:  exl3_cpu_cold_projection_nblock_avx2_multi<6>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return;
            case 7:  exl3_cpu_cold_projection_nblock_avx2_multi<7>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return;
            case 8:  exl3_cpu_cold_projection_nblock_avx2_multi<8>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return;
            case 10: exl3_cpu_cold_projection_nblock_avx2_multi<10>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return;
            case 12: exl3_cpu_cold_projection_nblock_avx2_multi<12>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return;
            default: break;
        }
    }
#else
    (void)isa;
#endif
    for (int r = 0; r < n_rows; ++r) {
        exl3_cpu_cold_projection_nblock_scalar(x_rot_base + static_cast<size_t>(r) * static_cast<size_t>(K),
                                               w_pack, svh, K, N, bits2, nb,
                                               y_out_base + static_cast<size_t>(r) * 128u);
    }
}

inline void exl3_cpu_cold_projection_nblock(
    Exl3CpuColdIsa isa,
    const float* x_rot,
    const uint32_t* w_pack,
    const uint16_t* svh,
    int K, int N, int bits2, int nb,
    float* y_out) {
#if defined(XE_EXL3_CPU_COLD_HAS_AVX2_TARGET)
    if (isa == Exl3CpuColdIsa::Avx2) {
        switch (bits2) {
            case 2:  exl3_cpu_cold_projection_nblock_avx2<2>(x_rot, w_pack, svh, K, N, nb, y_out); return;
            case 3:  exl3_cpu_cold_projection_nblock_avx2<3>(x_rot, w_pack, svh, K, N, nb, y_out); return;
            case 4:  exl3_cpu_cold_projection_nblock_avx2<4>(x_rot, w_pack, svh, K, N, nb, y_out); return;
            case 5:  exl3_cpu_cold_projection_nblock_avx2<5>(x_rot, w_pack, svh, K, N, nb, y_out); return;
            case 6:  exl3_cpu_cold_projection_nblock_avx2<6>(x_rot, w_pack, svh, K, N, nb, y_out); return;
            case 7:  exl3_cpu_cold_projection_nblock_avx2<7>(x_rot, w_pack, svh, K, N, nb, y_out); return;
            case 8:  exl3_cpu_cold_projection_nblock_avx2<8>(x_rot, w_pack, svh, K, N, nb, y_out); return;
            case 10: exl3_cpu_cold_projection_nblock_avx2<10>(x_rot, w_pack, svh, K, N, nb, y_out); return;
            case 12: exl3_cpu_cold_projection_nblock_avx2<12>(x_rot, w_pack, svh, K, N, nb, y_out); return;
            default: break;
        }
    }
#else
    (void)isa;
#endif
    exl3_cpu_cold_projection_nblock_scalar(x_rot, w_pack, svh, K, N, bits2, nb, y_out);
}

// =========================================================================
// Batch Task Descriptor
// =========================================================================

struct Exl3CpuColdTask {
    const uint8_t* slot = nullptr;   // base of one already-packed host expert slot
    std::array<size_t, 9> off{};     // byte offsets of [w1 w,suh,svh, w3 w,suh,svh, w2 w,suh,svh]
    std::array<int, 3> bits2{};      // gate, up, down bits2 in {2,3,4,5,6,7,8,10,12}
    int n_rows = 0;                  // token rows routed to this expert (1..16)
    int rows[kExl3CpuColdMaxRowsPerExpert] = {};
    float weights[kExl3CpuColdMaxRowsPerExpert] = {};
};

struct Exl3CpuColdStats {
    uint64_t jobs = 0;
    uint64_t pair_rows = 0;
    uint64_t expert_tasks = 0;
    double last_cpu_ms = 0.0;
    double last_wait_ms = 0.0;
    double total_cpu_ms = 0.0;
};

// =========================================================================
// Persistent Worker Pool
// =========================================================================

class Exl3CpuColdMoePool {
public:
    explicit Exl3CpuColdMoePool(int H, int I, int num_threads = 0,
                                int max_tokens = kExl3CpuColdMaxTokens,
                                int max_pairs = kExl3CpuColdMaxPairs,
                                Exl3CpuColdIsa isa = Exl3CpuColdIsa::Auto,
                                int spin_us = 200)
        : H_(H), I_(I),
          max_tokens_(max_tokens), max_pairs_(max_pairs),
          nt_(num_threads <= 0 ? exl3_cpu_cold_default_threads()
                               : std::max(1, std::min(64, num_threads))),
          isa_(exl3_cpu_cold_resolve_isa(isa)),
          spin_us_(std::max(0, spin_us)) {
        if (H_ <= 0 || (H_ & 127) != 0 || I_ <= 0 || (I_ & 127) != 0) {
            throw std::invalid_argument("Exl3CpuColdMoePool: H and I must be positive multiples of 128 (got H=" +
                                        std::to_string(H_) + ", I=" + std::to_string(I_) + ")");
        }
        if (max_tokens_ < 1 || max_tokens_ > kExl3CpuColdMaxTokens) {
            throw std::invalid_argument("Exl3CpuColdMoePool: max_tokens out of range [1, 16]");
        }
        if (max_pairs_ < 1 || max_pairs_ > 4096) {
            throw std::invalid_argument("Exl3CpuColdMoePool: max_pairs out of range [1, 4096]");
        }
        const size_t mp = static_cast<size_t>(max_pairs_);
        resolved_.resize(mp);
        pairs_.resize(mp);
        token_pair_idx_.resize(static_cast<size_t>(max_tokens_) * mp);
        token_pair_count_.assign(static_cast<size_t>(max_tokens_), 0);
        x_rot_gate_.resize(mp * static_cast<size_t>(H_));
        x_rot_up_.resize(mp * static_cast<size_t>(H_));
        act_rot_down_.resize(mp * static_cast<size_t>(I_));
        pair_out_.resize(mp * static_cast<size_t>(H_));

        workers_.reserve(static_cast<size_t>(nt_));
        for (int w = 0; w < nt_; ++w) {
            try {
                workers_.emplace_back([this, w] { worker_loop(w); });
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(sleep_mtx_);
                    stop_.store(true, std::memory_order_seq_cst);
                }
                sleep_cv_.notify_all();
                for (auto& t : workers_) {
                    if (t.joinable()) t.join();
                }
                throw;
            }
        }
    }

    ~Exl3CpuColdMoePool() {
        drain_noexcept();
        {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
            stop_.store(true, std::memory_order_seq_cst);
        }
        sleep_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    Exl3CpuColdMoePool(const Exl3CpuColdMoePool&) = delete;
    Exl3CpuColdMoePool& operator=(const Exl3CpuColdMoePool&) = delete;

    int num_threads() const noexcept { return nt_; }
    int H() const noexcept { return H_; }
    int I() const noexcept { return I_; }
    Exl3CpuColdIsa isa() const noexcept { return isa_; }
    bool active() const noexcept { return active_; }

    // Adds weighted SwiGLU expert outputs into `out_acc_f32` ([M, H], caller-owned, FP32).
    // The caller must keep `x_bf16`, `tasks`, their slots, and `out_acc_f32` valid until wait().
    void submit_async(const uint16_t* x_bf16, int M,
                      const Exl3CpuColdTask* tasks, int n_tasks,
                      float swiglu_limit,
                      float* out_acc_f32) {
        if (active_) throw std::logic_error("Exl3CpuColdMoePool::submit_async: previous job still active");
        if (n_tasks < 0) throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: n_tasks must be >= 0");
        if (n_tasks == 0) return;
        if (tasks == nullptr) throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: null tasks pointer");
        if (M < 1 || M > max_tokens_) {
            throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: M out of range [1, max_tokens]");
        }
        if (n_tasks > max_pairs_) {
            throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: n_tasks exceeds max_pairs");
        }
        if (x_bf16 == nullptr || out_acc_f32 == nullptr) {
            throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: null input/output pointer");
        }
        if (!std::isfinite(swiglu_limit)) {
            throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: swiglu_limit must be finite");
        }

        int total_pairs = 0;
        for (int i = 0; i < n_tasks; ++i) {
            const Exl3CpuColdTask& t = tasks[i];
            if (t.slot == nullptr) {
                throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: task " + std::to_string(i) + " has null slot");
            }
            if (reinterpret_cast<uintptr_t>(t.slot) % 4u != 0) {
                throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: task " + std::to_string(i) + " slot is not 4-byte aligned");
            }
            for (int p = 0; p < 3; ++p) {
                if (!exl3_cpu_cold_bits2_supported(t.bits2[static_cast<size_t>(p)])) {
                    throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: unsupported bits2=" +
                                                std::to_string(t.bits2[static_cast<size_t>(p)]) + " in task " + std::to_string(i));
                }
                const size_t w_off = t.off[static_cast<size_t>(p * 3 + 0)];
                const size_t suh_off = t.off[static_cast<size_t>(p * 3 + 1)];
                const size_t svh_off = t.off[static_cast<size_t>(p * 3 + 2)];
                if ((w_off & 3u) != 0 || (suh_off & 1u) != 0 || (svh_off & 1u) != 0) {
                    throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: misaligned part offset in task " + std::to_string(i));
                }
            }
            if (t.n_rows < 1 || t.n_rows > kExl3CpuColdMaxRowsPerExpert) {
                throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: task " + std::to_string(i) + " n_rows out of range [1, 16]");
            }
            for (int r = 0; r < t.n_rows; ++r) {
                if (t.rows[r] < 0 || t.rows[r] >= M) {
                    throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: task " + std::to_string(i) + " row out of range [0, M)");
                }
                if (!std::isfinite(t.weights[r])) {
                    throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: task " + std::to_string(i) + " non-finite weight");
                }
            }
            total_pairs += t.n_rows;
            if (total_pairs > max_pairs_) {
                throw std::invalid_argument("Exl3CpuColdMoePool::submit_async: total routed rows exceed max_pairs");
            }
        }

        std::fill(token_pair_count_.begin(), token_pair_count_.end(), 0);
        int P = 0;
        for (int i = 0; i < n_tasks; ++i) {
            const Exl3CpuColdTask& src = tasks[i];
            ResolvedTask& dst = resolved_[static_cast<size_t>(i)];
            dst.w_gate = reinterpret_cast<const uint32_t*>(src.slot + src.off[0]);
            dst.suh_gate = reinterpret_cast<const uint16_t*>(src.slot + src.off[1]);
            dst.svh_gate = reinterpret_cast<const uint16_t*>(src.slot + src.off[2]);
            dst.w_up = reinterpret_cast<const uint32_t*>(src.slot + src.off[3]);
            dst.suh_up = reinterpret_cast<const uint16_t*>(src.slot + src.off[4]);
            dst.svh_up = reinterpret_cast<const uint16_t*>(src.slot + src.off[5]);
            dst.w_down = reinterpret_cast<const uint32_t*>(src.slot + src.off[6]);
            dst.suh_down = reinterpret_cast<const uint16_t*>(src.slot + src.off[7]);
            dst.svh_down = reinterpret_cast<const uint16_t*>(src.slot + src.off[8]);
            dst.bits2_gate = src.bits2[0];
            dst.bits2_up = src.bits2[1];
            dst.bits2_down = src.bits2[2];
            dst.n_rows = src.n_rows;
            dst.pair_begin = P;
            for (int r = 0; r < src.n_rows; ++r) {
                const int m = src.rows[r];
                PairInfo& pi = pairs_[static_cast<size_t>(P)];
                pi.task = i;
                pi.token = m;
                pi.weight = src.weights[r];
                token_pair_idx_[static_cast<size_t>(m) * static_cast<size_t>(max_pairs_) +
                                static_cast<size_t>(token_pair_count_[static_cast<size_t>(m)]++)] = P;
                ++P;
            }
        }

        job_x_ = x_bf16;
        job_out_acc_ = out_acc_f32;
        job_M_ = M;
        job_n_tasks_ = n_tasks;
        job_n_pairs_ = P;
        job_swiglu_limit_ = swiglu_limit;

        const int nblk_h = H_ / 128;
        const int nblk_i = I_ / 128;
        n0_ = P * nblk_h;
        n1_ = n_tasks * nblk_i;
        n2a_ = n_tasks * nblk_h;
        n2b_ = M * nblk_h;

        next0_.store(0, std::memory_order_relaxed);
        next1_.store(0, std::memory_order_relaxed);
        next2a_.store(0, std::memory_order_relaxed);
        next2b_.store(0, std::memory_order_relaxed);
        done0_.store(0, std::memory_order_relaxed);
        done1_.store(0, std::memory_order_relaxed);
        done2a_.store(0, std::memory_order_relaxed);
        done2b_.store(0, std::memory_order_relaxed);
        ready0_.store(false, std::memory_order_relaxed);
        ready1_.store(false, std::memory_order_relaxed);
        ready2a_.store(false, std::memory_order_relaxed);
        job_done_.store(false, std::memory_order_relaxed);
        active_ = true;
        t_submit_ = std::chrono::steady_clock::now();

        job_epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
            sleep_cv_.notify_all();
        }
    }

    void wait(Exl3CpuColdStats* stats = nullptr) {
        if (!active_) return;
        const auto t_wait0 = std::chrono::steady_clock::now();
        if (!job_done_.load(std::memory_order_acquire)) {
            const auto t_spin0 = t_wait0;
            for (;;) {
                bool done = false;
                for (int k = 0; k < 64; ++k) {
                    cpu_pause();
                    if (job_done_.load(std::memory_order_acquire)) {
                        done = true;
                        break;
                    }
                }
                if (done) break;
                if (spin_us_ == 0 || std::chrono::steady_clock::now() - t_spin0 >= std::chrono::microseconds(spin_us_)) {
                    std::unique_lock<std::mutex> lk(done_mtx_);
                    done_cv_.wait(lk, [&] { return job_done_.load(std::memory_order_acquire); });
                    break;
                }
            }
        }
        const auto t_done = std::chrono::steady_clock::now();
        active_ = false;
        if (stats != nullptr) {
            // Measure true worker execution time (t_workers_done_ - t_submit_), never polluted by
            // caller-side GPU/NVMe work performed between submit_async() and wait().
            const auto t_cpu_end = (t_workers_done_ >= t_submit_) ? t_workers_done_ : t_done;
            const double cpu_ms = std::chrono::duration<double, std::milli>(t_cpu_end - t_submit_).count();
            const double wait_ms = std::chrono::duration<double, std::milli>(t_done - t_wait0).count();
            ++stats->jobs;
            stats->pair_rows += static_cast<uint64_t>(job_n_pairs_);
            stats->expert_tasks += static_cast<uint64_t>(job_n_tasks_);
            stats->last_cpu_ms = cpu_ms;
            stats->last_wait_ms = wait_ms;
            stats->total_cpu_ms += cpu_ms;
        }
    }

    void run_sync(const uint16_t* x_bf16, int M,
                  const Exl3CpuColdTask* tasks, int n_tasks,
                  float swiglu_limit,
                  float* out_acc_f32,
                  Exl3CpuColdStats* stats = nullptr) {
        submit_async(x_bf16, M, tasks, n_tasks, swiglu_limit, out_acc_f32);
        wait(stats);
    }

    void drain_noexcept() noexcept {
        if (!active_) return;
        spin_until_bounded([&] { return job_done_.load(std::memory_order_acquire); });
        active_ = false;
    }

private:
    struct PairInfo {
        int task = 0;
        int token = 0;
        float weight = 0.0f;
    };

    struct ResolvedTask {
        const uint32_t* w_gate = nullptr;
        const uint16_t* suh_gate = nullptr;
        const uint16_t* svh_gate = nullptr;
        const uint32_t* w_up = nullptr;
        const uint16_t* suh_up = nullptr;
        const uint16_t* svh_up = nullptr;
        const uint32_t* w_down = nullptr;
        const uint16_t* suh_down = nullptr;
        const uint16_t* svh_down = nullptr;
        int bits2_gate = 0;
        int bits2_up = 0;
        int bits2_down = 0;
        int n_rows = 0;
        int pair_begin = 0;
    };

    static inline void cpu_pause() noexcept {
#if defined(XE_EXL3_CPU_COLD_X86_SIMD)
        _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
        asm volatile("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

    static void reset_worker_affinity_if_pinned() noexcept {
#if defined(__linux__)
        cpu_set_t cur;
        CPU_ZERO(&cur);
        if (sched_getaffinity(0, sizeof(cur), &cur) == 0 && CPU_COUNT(&cur) == 1) {
            const long nconf = sysconf(_SC_NPROCESSORS_CONF);
            const int ncpu = static_cast<int>(std::min<long>(
                nconf > 1 ? nconf : static_cast<long>(std::thread::hardware_concurrency()),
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

    void do_phase0(int item) noexcept {
        const int nblk = H_ / 128;
        const int p = item / nblk;
        const int kb = item % nblk;
        const PairInfo& pi = pairs_[static_cast<size_t>(p)];
        const ResolvedTask& t = resolved_[static_cast<size_t>(pi.task)];
        const uint16_t* xrow = job_x_ + static_cast<size_t>(pi.token) * static_cast<size_t>(H_) +
                               static_cast<size_t>(kb) * 128u;
        const uint16_t* sg = t.suh_gate + static_cast<size_t>(kb) * 128u;
        const uint16_t* su = t.suh_up + static_cast<size_t>(kb) * 128u;
        alignas(64) float vg[128];
        alignas(64) float vu[128];
        for (int j = 0; j < 128; ++j) {
            const float xf = exl3_bf16_to_f32(xrow[j]);
            vg[j] = xf * exl3_f16_to_f32(sg[j]);
            vu[j] = xf * exl3_f16_to_f32(su[j]);
        }
        exl3_fwht_inplace(vg, 128);
        exl3_fwht_inplace(vu, 128);
        float* dg = x_rot_gate_.data() + static_cast<size_t>(p) * static_cast<size_t>(H_) +
                    static_cast<size_t>(kb) * 128u;
        float* du = x_rot_up_.data() + static_cast<size_t>(p) * static_cast<size_t>(H_) +
                    static_cast<size_t>(kb) * 128u;
        std::memcpy(dg, vg, 128 * sizeof(float));
        std::memcpy(du, vu, 128 * sizeof(float));
    }

    void do_phase1(int item) noexcept {
        const int nblk_i = I_ / 128;
        const int ti = item / nblk_i;
        const int nb = item % nblk_i;
        const ResolvedTask& t = resolved_[static_cast<size_t>(ti)];
        const int p0 = t.pair_begin;
        const int nr = t.n_rows;
        alignas(64) float yg[kExl3CpuColdMaxRowsPerExpert * 128];
        alignas(64) float yu[kExl3CpuColdMaxRowsPerExpert * 128];
        alignas(64) float act[128];
        exl3_cpu_cold_projection_nblock_multi(isa_,
                                              x_rot_gate_.data() + static_cast<size_t>(p0) * static_cast<size_t>(H_),
                                              nr, t.w_gate, t.svh_gate, H_, I_, t.bits2_gate, nb, yg);
        exl3_cpu_cold_projection_nblock_multi(isa_,
                                              x_rot_up_.data() + static_cast<size_t>(p0) * static_cast<size_t>(H_),
                                              nr, t.w_up, t.svh_up, H_, I_, t.bits2_up, nb, yu);
        const float lim = job_swiglu_limit_;
        const uint16_t* sd = t.suh_down + static_cast<size_t>(nb) * 128u;
        for (int r = 0; r < nr; ++r) {
            const int p = p0 + r;
            const float w = pairs_[static_cast<size_t>(p)].weight;
            const float* gr = yg + static_cast<size_t>(r) * 128u;
            const float* ur = yu + static_cast<size_t>(r) * 128u;
            for (int j = 0; j < 128; ++j) {
                float g = gr[j];
                float u = ur[j];
                if (lim > 0.0f) {
                    u = std::min(std::max(u, -lim), lim);
                    if (g > lim) g = lim;
                }
                const float h = (g / (1.0f + std::exp(-g))) * u * w;
                act[j] = h * exl3_f16_to_f32(sd[j]);
            }
            exl3_fwht_inplace(act, 128);
            float* dst = act_rot_down_.data() + static_cast<size_t>(p) * static_cast<size_t>(I_) +
                         static_cast<size_t>(nb) * 128u;
            std::memcpy(dst, act, 128 * sizeof(float));
        }
    }

    void do_phase2a(int item) noexcept {
        const int nblk_h = H_ / 128;
        const int ti = item / nblk_h;
        const int nb = item % nblk_h;
        const ResolvedTask& t = resolved_[static_cast<size_t>(ti)];
        const int p0 = t.pair_begin;
        const int nr = t.n_rows;
        alignas(64) float yd[kExl3CpuColdMaxRowsPerExpert * 128];
        exl3_cpu_cold_projection_nblock_multi(isa_,
                                              act_rot_down_.data() + static_cast<size_t>(p0) * static_cast<size_t>(I_),
                                              nr, t.w_down, t.svh_down, I_, H_, t.bits2_down, nb, yd);
        for (int r = 0; r < nr; ++r) {
            float* dst = pair_out_.data() + static_cast<size_t>(p0 + r) * static_cast<size_t>(H_) +
                         static_cast<size_t>(nb) * 128u;
            std::memcpy(dst, yd + static_cast<size_t>(r) * 128u, 128 * sizeof(float));
        }
    }

    void do_phase2b(int item) noexcept {
        const int nblk_h = H_ / 128;
        const int m = item / nblk_h;
        const int nb = item % nblk_h;
        alignas(64) float acc[128] = {};
        const int cnt = token_pair_count_[static_cast<size_t>(m)];
        const int* plist = token_pair_idx_.data() + static_cast<size_t>(m) * static_cast<size_t>(max_pairs_);
        for (int c = 0; c < cnt; ++c) {
            const int p = plist[c];
            const float* src = pair_out_.data() + static_cast<size_t>(p) * static_cast<size_t>(H_) +
                               static_cast<size_t>(nb) * 128u;
            for (int j = 0; j < 128; ++j) acc[j] += src[j];
        }
        float* dst = job_out_acc_ + static_cast<size_t>(m) * static_cast<size_t>(H_) +
                     static_cast<size_t>(nb) * 128u;
        for (int j = 0; j < 128; ++j) dst[j] += acc[j];
    }

    void run_job_worker(int wid) noexcept {
        (void)wid;
        for (;;) {
            const int i = next0_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n0_) break;
            do_phase0(i);
        }
        if (done0_.fetch_add(1, std::memory_order_acq_rel) == nt_ - 1) {
            ready0_.store(true, std::memory_order_release);
        }
        spin_until_bounded([&] { return ready0_.load(std::memory_order_acquire); });

        for (;;) {
            const int i = next1_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n1_) break;
            do_phase1(i);
        }
        if (done1_.fetch_add(1, std::memory_order_acq_rel) == nt_ - 1) {
            ready1_.store(true, std::memory_order_release);
        }
        spin_until_bounded([&] { return ready1_.load(std::memory_order_acquire); });

        for (;;) {
            const int i = next2a_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n2a_) break;
            do_phase2a(i);
        }
        if (done2a_.fetch_add(1, std::memory_order_acq_rel) == nt_ - 1) {
            ready2a_.store(true, std::memory_order_release);
        }
        spin_until_bounded([&] { return ready2a_.load(std::memory_order_acquire); });

        for (;;) {
            const int i = next2b_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n2b_) break;
            do_phase2b(i);
        }
        if (done2b_.fetch_add(1, std::memory_order_acq_rel) == nt_ - 1) {
            t_workers_done_ = std::chrono::steady_clock::now();
            {
                std::lock_guard<std::mutex> lk(done_mtx_);
                job_done_.store(true, std::memory_order_release);
            }
            done_cv_.notify_all();
        }
    }

    void worker_loop(int wid) {
        reset_worker_affinity_if_pinned();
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
            run_job_worker(wid);
        }
    }

    int H_ = 0;
    int I_ = 0;
    int max_tokens_ = 0;
    int max_pairs_ = 0;
    int nt_ = 1;
    Exl3CpuColdIsa isa_ = Exl3CpuColdIsa::Scalar;
    int spin_us_ = 200;
    bool active_ = false;
    std::chrono::steady_clock::time_point t_submit_{};
    std::chrono::steady_clock::time_point t_workers_done_{};

    const uint16_t* job_x_ = nullptr;
    float* job_out_acc_ = nullptr;
    int job_M_ = 0;
    int job_n_tasks_ = 0;
    int job_n_pairs_ = 0;
    float job_swiglu_limit_ = 0.0f;
    int n0_ = 0;
    int n1_ = 0;
    int n2a_ = 0;
    int n2b_ = 0;

    std::vector<ResolvedTask> resolved_;
    std::vector<PairInfo> pairs_;
    std::vector<int> token_pair_idx_;
    std::vector<int> token_pair_count_;
    std::vector<float> x_rot_gate_;
    std::vector<float> x_rot_up_;
    std::vector<float> act_rot_down_;
    std::vector<float> pair_out_;

    std::atomic<uint64_t> job_epoch_{0};
    std::atomic<bool> stop_{false};
    std::atomic<bool> job_done_{true};
    std::atomic<int> sleeping_workers_{0};
    std::atomic<int> next0_{0};
    std::atomic<int> next1_{0};
    std::atomic<int> next2a_{0};
    std::atomic<int> next2b_{0};
    std::atomic<int> done0_{0};
    std::atomic<int> done1_{0};
    std::atomic<int> done2a_{0};
    std::atomic<int> done2b_{0};
    std::atomic<bool> ready0_{false};
    std::atomic<bool> ready1_{false};
    std::atomic<bool> ready2a_{false};

    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;
    std::mutex done_mtx_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;
};

}  // namespace xe2
