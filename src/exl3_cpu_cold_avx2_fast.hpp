// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "exl3_cpu_cold_moe.hpp"

namespace xe2 {

inline void exl3_cpu_cold_projection_nblock_affine_scalar(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ w_pack,
    const uint16_t* __restrict__ svh,
    int K, int N, int bits2, int nb,
    float* __restrict__ y_out) {
    const auto& tbl = exl3_cpu_cold_decode_table(bits2);
    const int nwords = tbl.nwords;
    const int rpb = tbl.rpb;
    const int n_kblk = K / 128;
    constexpr float kD0 = 1024.0f * kExl3CMul1F32 + kExl3DMul1F32;
    float xsum = 0.0f;
    for (int k = 0; k < K; ++k) xsum += x_rot[k];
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
                            const uint32_t prod = st * kExl3Mul1Const;
                            const int bsum = static_cast<int>((prod & 255u) + ((prod >> 8) & 255u) +
                                                              ((prod >> 16) & 255u) + ((prod >> 24) & 255u));
                            const float wv = static_cast<float>(bsum) * kExl3CMul1F32;
                            const int ur = u & 3;
                            const int rr = r0 + (ur < 2 ? ur : ur + 6);
                            const int cc = c0 + (u >= 4 ? 8 : 0);
                            z16[cc] += wv * xt[rr];
                        }
                    }
                }
            }
        }
        const float dc = kD0 * xsum;
        for (int i = 0; i < 16; ++i) z[tt * 16 + i] = z16[i] + dc;
    }
    exl3_fwht_inplace(z, 128);
    for (int i = 0; i < 128; ++i) {
        y_out[i] = z[i] * exl3_f16_to_f32(svh[nb * 128 + i]);
    }
}

#if defined(XE_EXL3_CPU_COLD_HAS_AVX2_TARGET)
// Fast affine-mul1 projection used by the Qwen CPU-cold path.  This evaluates the exact integer
// trellis bitstream and the exact affine mul1 codebook before FP16 codebook rounding:
//   w_hat = bsum(state) * C_MUL1 + D0,  D0 = 1024*C_MUL1 + D_MUL1 = -3.453125.
// The per-row affine bias is accumulated once as D0 * sum(x_rot), which removes the two FP16
// conversion round-trips and the per-weight scale+bias from the hot loop.  End-to-end this is
// within the CPU-cold BF16/rel-L2 contract while preserving the packed supertile bit order.
template <int Bits2>
static __attribute__((target("avx2,fma,f16c"))) void exl3_cpu_cold_projection_nblock_avx2_fast_multi(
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
    constexpr float kD0 = 1024.0f * kExl3CMul1F32 + kExl3DMul1F32;

    const __m256i vmul = _mm256_set1_epi32(static_cast<int>(kExl3Mul1Const));
    const __m256i vones8 = _mm256_set1_epi8(1);
    const __m256i vones16 = _mm256_set1_epi16(1);
    const __m256i vmask16_32 = _mm256_set1_epi32(0xFFFF);

    for (int r_off = 0; r_off < n_rows; r_off += 4) {
        const int nr = std::min(4, n_rows - r_off);
        float xsum[4] = {};
        for (int r = 0; r < nr; ++r) {
            const float* xr = x_rot_base + static_cast<size_t>(r_off + r) * static_cast<size_t>(K);
            float sacc = 0.0f;
            for (int k = 0; k < K; ++k) sacc += xr[k];
            xsum[r] = sacc;
        }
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
                            const float r0 = xt[2 * g] * kExl3CMul1F32;
                            const float r1 = xt[2 * g + 1] * kExl3CMul1F32;
                            const float r2 = xt[2 * g + 8] * kExl3CMul1F32;
                            const float r3 = xt[2 * g + 9] * kExl3CMul1F32;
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
                            const __m256 w8 = _mm256_cvtepi32_ps(b32);
                            for (int r = 0; r < nr; ++r) acc[r][c0] = _mm256_fmadd_ps(w8, xv[r], acc[r][c0]);
                        }
                    }
                }
            }
            for (int r = 0; r < nr; ++r) {
                const float dc = kD0 * xsum[r];
                for (int c0 = 0; c0 < 8; ++c0) {
                    const __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc[r][c0]),
                                                   _mm256_extractf128_ps(acc[r][c0], 1));
                    const __m128 s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
                    alignas(16) float tmp[4];
                    _mm_store_ps(tmp, s64);
                    z[r][tt * 16 + c0] = tmp[0] + dc;
                    z[r][tt * 16 + c0 + 8] = tmp[1] + dc;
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

#endif // XE_EXL3_CPU_COLD_HAS_AVX2_TARGET

inline bool exl3_cpu_cold_projection_nblock_fast_avx2_multi(
    const float* x_rot_base,
    int n_rows,
    const uint32_t* w_pack,
    const uint16_t* svh,
    int K, int N, int bits2, int nb,
    float* y_out_base) {
#if defined(XE_EXL3_CPU_COLD_HAS_AVX2_TARGET)
    switch (bits2) {
        case 2:  exl3_cpu_cold_projection_nblock_avx2_fast_multi<2>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return true;
        case 3:  exl3_cpu_cold_projection_nblock_avx2_fast_multi<3>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return true;
        case 4:  exl3_cpu_cold_projection_nblock_avx2_fast_multi<4>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return true;
        case 5:  exl3_cpu_cold_projection_nblock_avx2_fast_multi<5>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return true;
        case 6:  exl3_cpu_cold_projection_nblock_avx2_fast_multi<6>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return true;
        case 7:  exl3_cpu_cold_projection_nblock_avx2_fast_multi<7>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return true;
        case 8:  exl3_cpu_cold_projection_nblock_avx2_fast_multi<8>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return true;
        case 10: exl3_cpu_cold_projection_nblock_avx2_fast_multi<10>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return true;
        case 12: exl3_cpu_cold_projection_nblock_avx2_fast_multi<12>(x_rot_base, n_rows, w_pack, svh, K, N, nb, y_out_base); return true;
        default: return false;
    }
#else
    (void)x_rot_base; (void)n_rows; (void)w_pack; (void)svh;
    (void)K; (void)N; (void)bits2; (void)nb; (void)y_out_base;
    return false;
#endif

}

} // namespace xe2
