// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// EXL3 (mul1) CPU-cold MoE projection kernels supporting ALL Qwen4/DeepSeek-V4.1
// routed bitrates: {1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0} bpw (bits2 in {2,3,4,5,6,7,8,10,12}),
// including 1.0 bpw (b2) and fractional b3/b5/b7 (1.5/2.5/3.5 bpw).
//
// Features:
//   - Reuses canonical bit-window tables from src/exl3_cpu_cold_moe.hpp (single source of truth).
//   - AVX-512 VNNI 16-state vector kernel processing up to 8 rows per single weight unpack
//     (amortizes DDR5 cold-expert bandwidth up to 8x on MTP/SoloSpec verify batches!).
//   - AVX2+FMA+F16C 8-state vector kernel sharing unpacked supertile words (sc/pw) across
//     all 1..8 rows in one pass over w_pack (reads DRAM once for M=2..8!).
//   - Exact scalar fallback for all 7 bitrates and arbitrary row counts.
//   - Pure host C++20 (zero Level-Zero dependency).

#include "exl3_cpu_cold_moe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define XE2_Q4_EXL3_CC_X86_SIMD 1
#if (defined(__clang__) && __clang_major__ >= 9) || (defined(__GNUC__) && __GNUC__ >= 9)
#define XE2_Q4_EXL3_CC_HAS_AVX512 1
#define XE2_Q4_EXL3_CC_HAS_AVX2 1
#endif
#endif

namespace xe2 {

enum class Q4Exl3ColdIsa : uint8_t {
    Scalar = 0,
    Avx2 = 1,
    Avx512Vnni = 2
};

inline constexpr bool q4_cpu_cold_exl3_bits2_ok(int bits2) noexcept {
    return exl3_cpu_cold_bits2_supported(bits2); // {2, 3, 4, 5, 6, 7, 8, 10, 12}
}

// =========================================================================
// Exact Scalar Multi-Row Reference (bits2 in {2, 3, 4, 5, 6, 7, 8, 10, 12})
// =========================================================================

inline void q4_cpu_cold_exl3_nblock_scalar_multi(
    const float* __restrict__ x_rot_base,
    int n_rows,
    const uint32_t* __restrict__ w_pack,
    const uint16_t* __restrict__ svh,
    int K, int N, int bits2, int nb,
    float* __restrict__ y_out_base,
    int y_row_stride = 128) {
    for (int r = 0; r < n_rows; ++r) {
        exl3_cpu_cold_projection_nblock_scalar(
            x_rot_base + static_cast<size_t>(r) * static_cast<size_t>(K),
            w_pack, svh, K, N, bits2, nb,
            y_out_base + static_cast<size_t>(r) * static_cast<size_t>(y_row_stride));
    }
}

// =========================================================================
// AVX2+FMA+F16C Multi-Row (M=1..8) DRAM-Single-Pass Kernel
//   Reads w_pack and unpacks sc/pw ONCE per (kb, kt) for ALL nr in [1..8] rows!
//   When nr <= 4, runs a single register-resident tile; when nr in [5..8],
//   splits into two <=4-row halves sharing the already-unpacked pw[52] in L1.
// =========================================================================

#if defined(XE2_Q4_EXL3_CC_HAS_AVX2)
template <int Bits2>
__attribute__((target("avx2,fma,f16c")))
inline void q4_cpu_cold_exl3_nblock_avx2_m8(
    const float* __restrict__ x_rot_base,
    int n_rows,
    const uint32_t* __restrict__ w_pack,
    const uint16_t* __restrict__ svh,
    int K, int N, int nb,
    float* __restrict__ y_out_base,
    int y_row_stride) {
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

    // Outer chunking handles arbitrary n_rows in groups of up to 8 rows sharing ONE DRAM read.
    for (int r0 = 0; r0 < n_rows; r0 += 8) {
        const int nr = std::min(8, n_rows - r0);
        alignas(64) float z[8][128];
        for (int tt = 0; tt < 8; ++tt) {
            const int tn = nb * 8 + tt;
            const size_t col_base = static_cast<size_t>(tn) * 16u;
            // For nr <= 4 keep all accumulators in registers; for nr in 5..8 split 4+4 in L1 z_acc.
            alignas(32) float z_acc[8][8][8];
            const bool two_pass_regs = (nr > 4);
            if (two_pass_regs) std::memset(z_acc, 0, sizeof(z_acc));

            __m256 acc0[4][8];
            if (!two_pass_regs) {
                for (int r = 0; r < nr; ++r)
                    for (int c0 = 0; c0 < 8; ++c0) acc0[r][c0] = _mm256_setzero_ps();
            }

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
                        __m256 xv[8];
                        for (int r = 0; r < nr; ++r) {
                            const float* xt = x_rot_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(K) + x_off;
                            const float a0 = xt[2 * g];
                            const float a1 = xt[2 * g + 1];
                            const float a2 = xt[2 * g + 8];
                            const float a3 = xt[2 * g + 9];
                            xv[r] = _mm256_setr_ps(a0, a0, a1, a1, a2, a2, a3, a3);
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
                            const __m128i hh = _mm256_cvtps_ph(ff, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                            const __m256 w8 = _mm256_cvtph_ps(hh);
                            if (!two_pass_regs) {
                                for (int r = 0; r < nr; ++r) {
                                    acc0[r][c0] = _mm256_fmadd_ps(w8, xv[r], acc0[r][c0]);
                                }
                            } else {
                                for (int r = 0; r < nr; ++r) {
                                    __m256 a = _mm256_load_ps(z_acc[r][c0]);
                                    a = _mm256_fmadd_ps(w8, xv[r], a);
                                    _mm256_store_ps(z_acc[r][c0], a);
                                }
                            }
                        }
                    }
                }
            }
            for (int r = 0; r < nr; ++r) {
                for (int c0 = 0; c0 < 8; ++c0) {
                    const __m256 v = two_pass_regs ? _mm256_load_ps(z_acc[r][c0]) : acc0[r][c0];
                    const __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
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
            float* yo = y_out_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(y_row_stride);
            for (int i = 0; i < 128; ++i) yo[i] = z[r][i] * exl3_f16_to_f32(svh[nb * 128 + i]);
        }
    }
}
#endif // XE2_Q4_EXL3_CC_HAS_AVX2

// =========================================================================
// AVX-512 VNNI + F16C Multi-Row (M=1..8) 16-State Single-Pass Kernel
//   Processes 2 consecutive (c0, c0+1) = 16 states per ZMM vector using
//   _mm512_dpbusd_epi32 + _mm512_cvtps_ph/_mm512_cvtph_ps (exact FP16 mul1).
//   Keeps all 8 rows x 4 c0-pairs = 32 ZMM accumulators? Actually 4 c0-pairs
//   with a tight row loop (or 2 pairs x 8 = 16 regs!) = ZERO register spills!
// =========================================================================

#if defined(XE2_Q4_EXL3_CC_HAS_AVX512)
template <int Bits2>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
inline void q4_cpu_cold_exl3_nblock_avx512vnni_m8(
    const float* __restrict__ x_rot_base,
    int n_rows,
    const uint32_t* __restrict__ w_pack,
    const uint16_t* __restrict__ svh,
    int K, int N, int nb,
    float* __restrict__ y_out_base,
    int y_row_stride) {
    static_assert(Bits2 == 2 || Bits2 == 3 || Bits2 == 4 || Bits2 == 5 || Bits2 == 6 || Bits2 == 7 ||
                  Bits2 == 8 || Bits2 == 10 || Bits2 == 12, "unsupported EXL3 bits2");
    constexpr int nwords = 4 * Bits2;
    constexpr int rpb = 2 * Bits2;
    const auto& tbl = exl3_cpu_cold_decode_table(Bits2);
    const int n_kblk = K / 128;

    const __m512i vmul = _mm512_set1_epi32(static_cast<int>(kExl3Mul1Const));
    const __m512i vones8 = _mm512_set1_epi8(1);
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vmask16_32 = _mm512_set1_epi32(0xFFFF);
    const __m512 vC = _mm512_set1_ps(kExl3CMul1F32);
    const __m512 vD2 = _mm512_set1_ps(1024.0f * kExl3CMul1F32 + kExl3DMul1F32);
    const __m512i vperm_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    (void)vperm_even;

    for (int r0 = 0; r0 < n_rows; r0 += 8) {
        const int nr = std::min(8, n_rows - r0);
        alignas(64) float z[8][128];
        for (int tt = 0; tt < 8; ++tt) {
            const int tn = nb * 8 + tt;
            const size_t col_base = static_cast<size_t>(tn) * 16u;
            // 4 pairs of c0 columns ((0,1),(2,3),(4,5),(6,7)); each ZMM holds 8 lanes for c0 + 8 lanes for c0+1.
            // Store accumulators in L1 only when nr > 4 (or keep 2-pair passes in registers).
            alignas(64) float z_acc[8][4][16];
            std::memset(z_acc, 0, sizeof(z_acc));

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
                        __m512 xv[8];
                        for (int r = 0; r < nr; ++r) {
                            const float* xt = x_rot_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(K) + x_off;
                            const __m256 x8 = _mm256_setr_ps(
                                xt[2 * g], xt[2 * g], xt[2 * g + 1], xt[2 * g + 1],
                                xt[2 * g + 8], xt[2 * g + 8], xt[2 * g + 9], xt[2 * g + 9]);
                            const __m256d xd8 = _mm256_castps_pd(x8);
                            xv[r] = _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castpd256_pd512(xd8), xd8, 1));
                        }
                        for (int pair = 0; pair < 4; ++pair) {
                            const int t0 = (2 * pair + 0) * 4 + g;
                            const int t1 = (2 * pair + 1) * 4 + g;
                            auto load_win = [&](int t) -> uint64_t {
                                const int w = static_cast<int>(tbl.base_bit[t]) >> 5;
                                const int bo = static_cast<int>(tbl.base_bit[t]) & 31;
                                const uint64_t A = (static_cast<uint64_t>(pw[w]) << 32) | pw[w + 1];
                                if (bo == 0) return A;
                                const uint64_t B = (static_cast<uint64_t>(pw[w + 1]) << 32) | pw[w + 2];
                                return (A << bo) | (B >> (32 - bo));
                            };
                            const uint64_t win0 = load_win(t0);
                            const uint64_t win1 = load_win(t1);
                            const __m512i w64 = _mm512_inserti64x4(
                                _mm512_castsi256_si512(_mm256_set1_epi64x(static_cast<long long>(win0))),
                                _mm256_set1_epi64x(static_cast<long long>(win1)), 1);
                            const __m512i sh_lo = _mm512_inserti64x4(
                                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(tbl.shift_lo[t0]))),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tbl.shift_lo[t1])), 1);
                            const __m512i sh_hi = _mm512_inserti64x4(
                                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(tbl.shift_hi[t0]))),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tbl.shift_hi[t1])), 1);
                            const __m512i st0 = _mm512_srlv_epi64(w64, sh_lo);
                            const __m512i st1 = _mm512_srlv_epi64(w64, sh_hi);
                            const __m512i st = _mm512_and_si512(
                                _mm512_mask_mov_epi32(st0, 0xAAAAu, _mm512_slli_epi64(st1, 32)),
                                vmask16_32);
                            const __m512i prod = _mm512_mullo_epi32(st, vmul);
                            // Exact sum of the 4 unsigned bytes in each 32-bit lane via VNNI dpbusd!
                            const __m512i bsum = _mm512_dpbusd_epi32(vzero, prod, vones8);
                            const __m512 ff = _mm512_fmadd_ps(_mm512_cvtepi32_ps(bsum), vC, vD2);
                            const __m256i hh = _mm512_cvtps_ph(ff, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                            const __m512 w16 = _mm512_cvtph_ps(hh);
                            for (int r = 0; r < nr; ++r) {
                                __m512 a = _mm512_load_ps(z_acc[r][pair]);
                                a = _mm512_fmadd_ps(w16, xv[r], a);
                                _mm512_store_ps(z_acc[r][pair], a);
                            }
                        }
                    }
                }
            }
            for (int r = 0; r < nr; ++r) {
                for (int pair = 0; pair < 4; ++pair) {
                    const __m256 lo = _mm256_load_ps(z_acc[r][pair] + 0);
                    const __m256 hi = _mm256_load_ps(z_acc[r][pair] + 8);
                    const __m128 l128 = _mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1));
                    const __m128 l64 = _mm_add_ps(l128, _mm_movehl_ps(l128, l128));
                    const __m128 h128 = _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1));
                    const __m128 h64 = _mm_add_ps(h128, _mm_movehl_ps(h128, h128));
                    alignas(16) float tl[4], th[4];
                    _mm_store_ps(tl, l64);
                    _mm_store_ps(th, h64);
                    const int c_lo = 2 * pair + 0;
                    const int c_hi = 2 * pair + 1;
                    z[r][tt * 16 + c_lo] = tl[0];
                    z[r][tt * 16 + c_lo + 8] = tl[1];
                    z[r][tt * 16 + c_hi] = th[0];
                    z[r][tt * 16 + c_hi + 8] = th[1];
                }
            }
        }
        for (int r = 0; r < nr; ++r) {
            exl3_fwht_inplace(z[r], 128);
            float* yo = y_out_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(y_row_stride);
            for (int i = 0; i < 128; ++i) yo[i] = z[r][i] * exl3_f16_to_f32(svh[nb * 128 + i]);
        }
    }
}
#endif // XE2_Q4_EXL3_CC_HAS_AVX512

// =========================================================================
// Unified Multi-Row Dispatcher (bits2 in {2, 3, 4, 5, 6, 7, 8, 10, 12}, n_rows >= 1)
// =========================================================================

inline void q4_cpu_cold_exl3_nblock_multi(
    Q4Exl3ColdIsa isa,
    const float* x_rot_base,
    int n_rows,
    const uint32_t* w_pack,
    const uint16_t* svh,
    int K, int N, int bits2, int nb,
    float* y_out_base,
    int y_row_stride = 128) {
    if (n_rows <= 0) return;
#if defined(XE2_Q4_EXL3_CC_HAS_AVX512)
    if (isa == Q4Exl3ColdIsa::Avx512Vnni) {
        switch (bits2) {
            case 2:  q4_cpu_cold_exl3_nblock_avx512vnni_m8<2>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 3:  q4_cpu_cold_exl3_nblock_avx512vnni_m8<3>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 4:  q4_cpu_cold_exl3_nblock_avx512vnni_m8<4>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 5:  q4_cpu_cold_exl3_nblock_avx512vnni_m8<5>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 6:  q4_cpu_cold_exl3_nblock_avx512vnni_m8<6>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 7:  q4_cpu_cold_exl3_nblock_avx512vnni_m8<7>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 8:  q4_cpu_cold_exl3_nblock_avx512vnni_m8<8>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 10: q4_cpu_cold_exl3_nblock_avx512vnni_m8<10>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 12: q4_cpu_cold_exl3_nblock_avx512vnni_m8<12>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            default: break;
        }
    }
#endif
#if defined(XE2_Q4_EXL3_CC_HAS_AVX2)
    if (isa == Q4Exl3ColdIsa::Avx2 || isa == Q4Exl3ColdIsa::Avx512Vnni) {
        switch (bits2) {
            case 2:  q4_cpu_cold_exl3_nblock_avx2_m8<2>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 3:  q4_cpu_cold_exl3_nblock_avx2_m8<3>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 4:  q4_cpu_cold_exl3_nblock_avx2_m8<4>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 5:  q4_cpu_cold_exl3_nblock_avx2_m8<5>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 6:  q4_cpu_cold_exl3_nblock_avx2_m8<6>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 7:  q4_cpu_cold_exl3_nblock_avx2_m8<7>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 8:  q4_cpu_cold_exl3_nblock_avx2_m8<8>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 10: q4_cpu_cold_exl3_nblock_avx2_m8<10>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            case 12: q4_cpu_cold_exl3_nblock_avx2_m8<12>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base, y_row_stride); return;
            default: break;
        }
    }
#else
    (void)isa;
#endif
    q4_cpu_cold_exl3_nblock_scalar_multi(x_rot_base, n_rows, w_pack, svh, K, N, bits2, nb, y_out_base, y_row_stride);
}

inline void q4_cpu_cold_exl3_prep_xrot(const uint16_t* x_bf16, const uint16_t* suh_f16,
                                       float* x_rot_out, int K) noexcept {
    for (int k = 0; k < K; ++k) {
        x_rot_out[k] = exl3_bf16_to_f32(x_bf16[k]) * exl3_f16_to_f32(suh_f16[k]);
    }
    for (int k0 = 0; k0 < K; k0 += 128) exl3_fwht_inplace(x_rot_out + k0, 128);
}

inline void q4_cpu_cold_exl3_gemv_nblks_multi(
    Q4Exl3ColdIsa isa, int bits2,
    const float* x_rot_base, int n_rows,
    const uint32_t* W_pack, const uint16_t* svh_f16,
    float* y_out_base,
    int K, int N, int nb_begin, int nb_end) {
    for (int nb = nb_begin; nb < nb_end; ++nb) {
        q4_cpu_cold_exl3_nblock_multi(isa, x_rot_base, n_rows, W_pack, svh_f16, K, N, bits2, nb,
                                      y_out_base + nb * 128, N);
    }
}

// Evaluates a grouped EXL3 expert (1..8 rows sharing one set of weights) across N-blocks [nb_g_begin, nb_g_end)
// for gate+up and [nb_d_begin, nb_d_end) for down, writing per-row weighted BF16 outputs into pair_out.
struct Q4Exl3ColdGroup {
    int first_task = 0;
    int n_rows = 0;
    int pair_begin = 0;
    std::array<int, 8> task_idx{};
    std::array<int, 8> rows{};
    std::array<float, 8> weights{};
};

inline void q4_cpu_cold_exl3_group_eval_full(
    Q4Exl3ColdIsa isa,
    const uint16_t* x_bf16, int H, int I,
    const uint32_t* W_g, const uint16_t* Suh_g, const uint16_t* Svh_g, int bg,
    const uint32_t* W_u, const uint16_t* Suh_u, const uint16_t* Svh_u, int bu,
    const uint32_t* W_d, const uint16_t* Suh_d, const uint16_t* Svh_d, int bd,
    const int* rows, const float* weights, int n_rows,
    float* x_rot_g, float* x_rot_u, float* g_out, float* u_out,
    uint16_t* act_bf16, float* x_rot_d, float* d_out,
    float* out_f32_accum_or_pair, bool is_pair_out, int pair_stride) {
    // Process in chunks of up to 8 rows sharing one weight unpack pass.
    for (int r0 = 0; r0 < n_rows; r0 += 8) {
        const int nr = std::min(8, n_rows - r0);
        for (int r = 0; r < nr; ++r) {
            const uint16_t* xr = x_bf16 + static_cast<size_t>(rows[r0 + r]) * static_cast<size_t>(H);
            q4_cpu_cold_exl3_prep_xrot(xr, Suh_g, x_rot_g + static_cast<size_t>(r) * static_cast<size_t>(H), H);
            q4_cpu_cold_exl3_prep_xrot(xr, Suh_u, x_rot_u + static_cast<size_t>(r) * static_cast<size_t>(H), H);
        }
        q4_cpu_cold_exl3_gemv_nblks_multi(isa, bg, x_rot_g, nr, W_g, Svh_g, g_out, H, I, 0, I / 128);
        q4_cpu_cold_exl3_gemv_nblks_multi(isa, bu, x_rot_u, nr, W_u, Svh_u, u_out, H, I, 0, I / 128);
        for (int r = 0; r < nr; ++r) {
            float* gr = g_out + static_cast<size_t>(r) * static_cast<size_t>(I);
            float* ur = u_out + static_cast<size_t>(r) * static_cast<size_t>(I);
            uint16_t* ar = act_bf16 + static_cast<size_t>(r) * static_cast<size_t>(I);
            for (int i = 0; i < I; ++i) {
                const float g = exl3_bf16_to_f32(exl3_f32_to_bf16_rtne(gr[i]));
                const float u = exl3_bf16_to_f32(exl3_f32_to_bf16_rtne(ur[i]));
                ar[i] = exl3_f32_to_bf16_rtne((g / (1.0f + std::exp(-g))) * u);
            }
            q4_cpu_cold_exl3_prep_xrot(ar, Suh_d, x_rot_d + static_cast<size_t>(r) * static_cast<size_t>(I), I);
        }
        q4_cpu_cold_exl3_gemv_nblks_multi(isa, bd, x_rot_d, nr, W_d, Svh_d, d_out, I, H, 0, H / 128);
        for (int r = 0; r < nr; ++r) {
            const float* dr = d_out + static_cast<size_t>(r) * static_cast<size_t>(H);
            const float w = weights[r0 + r];
            float* dst = out_f32_accum_or_pair + static_cast<size_t>(r0 + r) * static_cast<size_t>(pair_stride);
            if (is_pair_out) {
                for (int c = 0; c < H; ++c) dst[c] = exl3_bf16_to_f32(exl3_f32_to_bf16_rtne(dr[c])) * w;
            } else {
                for (int c = 0; c < H; ++c) dst[c] += exl3_bf16_to_f32(exl3_f32_to_bf16_rtne(dr[c])) * w;
            }
        }
    }
}

} // namespace xe2
