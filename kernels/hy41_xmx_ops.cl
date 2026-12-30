// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// @parity-family: hy41_decode_prefill_verify

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#include "dg2_block_io.h"

// ============================================================================================================
// Hy4.1-flash (hy_v4_flash) High-Throughput Xe2 XMX & Dense INT8 OpenCL Kernels
// Targets: bmg_g21 / bmg_g31 / portable SPIR-V (0 B spill, zero FP64, max 128 WI/WG, SG=16 everywhere).
//
// Two GRF builds from one source:
//   - hy41_xmx_ops_decode128 (-DHY41_XMX_DECODE128_ONLY): 8 lean 128-GRF decode kernels (0 B spill)
//       1. hy41_i8_gemv_bf16                       — High-MBU 128-GRF INT8 per-row/g128 GEMV (M=1)
//       2. hy41_i8_lm_head_f32                     — High-MBU 128-GRF INT8 per-row/g128 lm_head -> FP32 logits
//       3. hy41_i8_xmx_m8_bf16                     — Zero-SLM 128-GRF M<=8 2D-LSC XMX DPAS INT8 GEMM (64N)
//       4. hy41_i8_xmx_m8_k4_bf16                  — 2 KiB SLM 128-GRF M<=8 2D-LSC K4 XMX DPAS INT8 GEMM (16N)
//       5. hy41_bf16_xmx_m8_bf16                   — 2 KiB SLM 128-GRF M<=8 2D-LSC K4 XMX DPAS BF16 linear/router
//       6. hy41_mla_out_gate_xmx_m8_bf16           — Zero-SLM 128-GRF M<=8 2D-LSC XMX DPAS MLA W_v + sigmoid gate
//       7. hy41_mla_absorb_q_rope_t_xmx_m8_bf16    — Zero-SLM 128-GRF M<=8 2D-LSC XMX DPAS MLA W_k^T absorb + Q RoPE
//       8. hy41_mla_absorb_q_rope_t_xmx_m8_dynpos_bf16 — dynpos variant for L0 graph replay & DFly2.1
//   - hy41_xmx_ops (-cl-intel-256-GRF-per-thread): all 14 kernels (0 B spill)
//       9. hy41_i8_xmx_gemm_bf16                   — 32M x 64N 2D-swizzled XMX DPAS INT8 per-row/g128 GEMM
//      10. hy41_xmx32x64_int4_g128_gu_swiglu       — 32M x 64N 2D-swizzled XMX DPAS INT4 g128 LatentMoE gate_up+SwiGLU
//      11. hy41_xmx32x64_int4_g128_down_scatter    — 32M x 64N 2D-swizzled XMX DPAS INT4 g128 LatentMoE down+scatter
//      12. hy41_mla_absorb_q_xmx_bf16              — 32M x 64N XMX DPAS MLA W_k absorption + q_rot copy
//      13. hy41_mla_out_gate_xmx_bf16              — 32M x 64N XMX DPAS MLA W_v up-projection + fused sigmoid gate
//      14. hy41_mla_attn_prefill_bf16              — 8-head cooperative SLM + XMX DPAS MLA attention w/ learnable sink
// ============================================================================================================

#define HYX_SG 16

inline float hyx_bf2f(ushort b) { return as_float(((uint)b) << 16); }

inline ushort hyx_f2bf(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}

inline float hyx_bfr(float f) { return hyx_bf2f(hyx_f2bf(f)); }

inline float hyx_silu(float g) { return g / (1.0f + exp(-g)); }

inline float hyx_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Exact 0-ULP signed INT8 [-128..127] -> BF16 raw bits (all integers in [-128, 127] have zero lower-16 bits in FP32).
inline uint hyx_i8_to_bf16_bits(char c) {
    return as_uint((float)(int)c) >> 16;
}

// Exact 0-ULP 4-bit symmetric offset-8 [-8..+7] -> BF16 raw bits.
inline uint hyx_i4_to_bf16_bits(uint nib) {
    return as_uint((float)((int)(nib & 0xFu) - 8)) >> 16;
}

// ============================================================================================================
// 1. High-MBU 128-GRF INT8 per-row / g128 GEMV: Y[m, n] = sum_k X[m, k] * W_i8[n, k] * scale (+ bias[n])
//    w_scale: [N] FP32 when is_g128 == 0, [N, ceil(K / 128)] FP32 when is_g128 != 0.
//    Grid: (ceil(N / 8), M, 1), Local: (128, 1, 1) — 8 SGs/WG, 1 SG per output row.
// ============================================================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_i8_gemv_bf16(
    const global ushort* restrict x,
    const global char*   restrict w,
    const global float*  restrict w_scale,
    const global ushort* restrict bias,
    global ushort*       restrict y,
    const int M, const int N, const int K,
    const int is_g128, const int has_bias
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n    = (int)get_group_id(0) * 8 + sg;
    const int m    = (int)get_group_id(1);
    if (n >= N || m >= M) return;

    const global ushort* xr = x + (size_t)m * (size_t)K;
    const global char*   wr = w + (size_t)n * (size_t)K;
    float acc = 0.0f;

    if (!is_g128 && (K & 255) == 0) {
        // 16 elements/lane/iter = 256B/SG INT8 burst for >= 92% MBU on B70.
        const global uint4* x4 = (const global uint4*)xr;
        const global uint4* w4 = (const global uint4*)wr;
        const int n_vec = K >> 4;
        for (int v = lane; v < n_vec; v += HYX_SG) {
            const uint4 wv = w4[v];
            const char16 wc = as_char16(wv);
            const uint4 xa = x4[v * 2 + 0];
            const uint4 xb = x4[v * 2 + 1];
            acc = fma(hyx_bf2f((ushort)(xa.s0 & 0xFFFFu)), (float)wc.s0, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s0 >> 16)),     (float)wc.s1, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s1 & 0xFFFFu)), (float)wc.s2, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s1 >> 16)),     (float)wc.s3, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s2 & 0xFFFFu)), (float)wc.s4, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s2 >> 16)),     (float)wc.s5, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s3 & 0xFFFFu)), (float)wc.s6, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s3 >> 16)),     (float)wc.s7, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s0 & 0xFFFFu)), (float)wc.s8, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s0 >> 16)),     (float)wc.s9, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s1 & 0xFFFFu)), (float)wc.sa, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s1 >> 16)),     (float)wc.sb, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s2 & 0xFFFFu)), (float)wc.sc, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s2 >> 16)),     (float)wc.sd, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s3 & 0xFFFFu)), (float)wc.se, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s3 >> 16)),     (float)wc.sf, acc);
        }
        acc = sub_group_reduce_add(acc) * w_scale[n];
    } else if ((K & 127) == 0) {
        // 8 elements/lane/iter = 128 elements/SG = exactly 1 g128 group per iteration!
        const int k_groups = K >> 7;
        const global uint4* x4 = (const global uint4*)xr;
        const global uint2* w2 = (const global uint2*)wr;
        const global float* sr = is_g128 ? (w_scale + (size_t)n * (size_t)k_groups) : (w_scale + (size_t)n);
        for (int g = 0; g < k_groups; ++g) {
            const int idx = (g << 4) + lane;
            const uint4 xv = x4[idx];
            const char8 wc = as_char8(w2[idx]);
            float blk = 0.0f;
            blk = fma(hyx_bf2f((ushort)(xv.s0 & 0xFFFFu)), (float)wc.s0, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s0 >> 16)),     (float)wc.s1, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s1 & 0xFFFFu)), (float)wc.s2, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s1 >> 16)),     (float)wc.s3, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s2 & 0xFFFFu)), (float)wc.s4, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s2 >> 16)),     (float)wc.s5, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s3 & 0xFFFFu)), (float)wc.s6, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s3 >> 16)),     (float)wc.s7, blk);
            acc = is_g128 ? fma(blk, sr[g], acc) : (acc + blk);
        }
        acc = sub_group_reduce_add(acc);
        if (!is_g128) acc *= sr[0];
    } else {
        const int k_groups = (K + 127) >> 7;
        const global float* sr = is_g128 ? (w_scale + (size_t)n * (size_t)k_groups) : (w_scale + (size_t)n);
        for (int g = 0; g < k_groups; ++g) {
            const int k0 = g << 7;
            const int kend = min(k0 + 128, K);
            float blk = 0.0f;
            for (int k = k0 + lane; k < kend; k += HYX_SG) {
                blk = fma(hyx_bf2f(xr[k]), (float)wr[k], blk);
            }
            acc = is_g128 ? fma(blk, sr[g], acc) : (acc + blk);
        }
        acc = sub_group_reduce_add(acc);
        if (!is_g128) acc *= sr[0];
    }

    if (lane == 0) {
        if (has_bias) acc += hyx_bf2f(bias[n]);
        y[(size_t)m * (size_t)N + (size_t)n] = hyx_f2bf(acc);
    }
}

// ============================================================================================================
// 2. High-MBU 128-GRF INT8 per-row / g128 lm_head -> FP32 logits.
//    Grid: (ceil(N / 8), M, 1), Local: (128, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_i8_lm_head_f32(
    const global ushort* restrict x,
    const global char*   restrict w,
    const global float*  restrict w_scale,
    global float*        restrict logits,
    const int M, const int N, const int K,
    const int is_g128
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n    = (int)get_group_id(0) * 8 + sg;
    const int m    = (int)get_group_id(1);
    if (n >= N || m >= M) return;

    const global ushort* xr = x + (size_t)m * (size_t)K;
    const global char*   wr = w + (size_t)n * (size_t)K;
    float acc = 0.0f;

    if (!is_g128 && (K & 255) == 0) {
        const global uint4* x4 = (const global uint4*)xr;
        const global uint4* w4 = (const global uint4*)wr;
        const int n_vec = K >> 4;
        for (int v = lane; v < n_vec; v += HYX_SG) {
            const uint4 wv = w4[v];
            const char16 wc = as_char16(wv);
            const uint4 xa = x4[v * 2 + 0];
            const uint4 xb = x4[v * 2 + 1];
            acc = fma(hyx_bf2f((ushort)(xa.s0 & 0xFFFFu)), (float)wc.s0, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s0 >> 16)),     (float)wc.s1, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s1 & 0xFFFFu)), (float)wc.s2, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s1 >> 16)),     (float)wc.s3, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s2 & 0xFFFFu)), (float)wc.s4, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s2 >> 16)),     (float)wc.s5, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s3 & 0xFFFFu)), (float)wc.s6, acc);
            acc = fma(hyx_bf2f((ushort)(xa.s3 >> 16)),     (float)wc.s7, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s0 & 0xFFFFu)), (float)wc.s8, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s0 >> 16)),     (float)wc.s9, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s1 & 0xFFFFu)), (float)wc.sa, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s1 >> 16)),     (float)wc.sb, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s2 & 0xFFFFu)), (float)wc.sc, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s2 >> 16)),     (float)wc.sd, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s3 & 0xFFFFu)), (float)wc.se, acc);
            acc = fma(hyx_bf2f((ushort)(xb.s3 >> 16)),     (float)wc.sf, acc);
        }
        acc = sub_group_reduce_add(acc) * w_scale[n];
    } else if ((K & 127) == 0) {
        const int k_groups = K >> 7;
        const global uint4* x4 = (const global uint4*)xr;
        const global uint2* w2 = (const global uint2*)wr;
        const global float* sr = is_g128 ? (w_scale + (size_t)n * (size_t)k_groups) : (w_scale + (size_t)n);
        for (int g = 0; g < k_groups; ++g) {
            const int idx = (g << 4) + lane;
            const uint4 xv = x4[idx];
            const char8 wc = as_char8(w2[idx]);
            float blk = 0.0f;
            blk = fma(hyx_bf2f((ushort)(xv.s0 & 0xFFFFu)), (float)wc.s0, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s0 >> 16)),     (float)wc.s1, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s1 & 0xFFFFu)), (float)wc.s2, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s1 >> 16)),     (float)wc.s3, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s2 & 0xFFFFu)), (float)wc.s4, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s2 >> 16)),     (float)wc.s5, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s3 & 0xFFFFu)), (float)wc.s6, blk);
            blk = fma(hyx_bf2f((ushort)(xv.s3 >> 16)),     (float)wc.s7, blk);
            acc = is_g128 ? fma(blk, sr[g], acc) : (acc + blk);
        }
        acc = sub_group_reduce_add(acc);
        if (!is_g128) acc *= sr[0];
    } else {
        const int k_groups = (K + 127) >> 7;
        const global float* sr = is_g128 ? (w_scale + (size_t)n * (size_t)k_groups) : (w_scale + (size_t)n);
        for (int g = 0; g < k_groups; ++g) {
            const int k0 = g << 7;
            const int kend = min(k0 + 128, K);
            float blk = 0.0f;
            for (int k = k0 + lane; k < kend; k += HYX_SG) {
                blk = fma(hyx_bf2f(xr[k]), (float)wr[k], blk);
            }
            acc = is_g128 ? fma(blk, sr[g], acc) : (acc + blk);
        }
        acc = sub_group_reduce_add(acc);
        if (!is_g128) acc *= sr[0];
    }

    if (lane == 0) logits[(size_t)m * (size_t)N + (size_t)n] = acc;
}

// ============================================================================================================
// 2b. Zero-SLM 128-GRF Xe2 XMX DPAS INT8 per-row / g128 GEMM tailored for M <= 8 (DFly verify M=4..16).
//     Zero SLM, zero barriers, 100% active lanes, 32-byte/lane cache-line-paired INT8 loads + L1-hot
//     intel_sub_group_block_read_us2 activation loads -> hardware BF16 DPAS (8M x 16N x 16K).
//     Grid: (ceil(N / 64), ceil(M / 8), 1), Local: (64, 1, 1) (4 SGs x 16 cols = 64 cols/WG).
// ============================================================================================================
inline int8 hyx_unpack16_i8_to_bf16_b(uint4 wv) {
    // All signed INT8 values [-128..127] have zero lower-16 bits in IEEE-754 FP32, so odd lanes need zero shifts!
    const uint16 u = as_uint16(convert_float16(as_char16(wv)));
    return (int8)(
        (int)((u.s0 >> 16) | u.s1),
        (int)((u.s2 >> 16) | u.s3),
        (int)((u.s4 >> 16) | u.s5),
        (int)((u.s6 >> 16) | u.s7),
        (int)((u.s8 >> 16) | u.s9),
        (int)((u.sa >> 16) | u.sb),
        (int)((u.sc >> 16) | u.sd),
        (int)((u.se >> 16) | u.sf));
}

__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_i8_xmx_m8_bf16(
    const global ushort* restrict x,
    const global char*   restrict w,
    const global float*  restrict w_scale,
    const global ushort* restrict bias,
    global ushort*       restrict y,
    const int M, const int N, const int K,
    const int is_g128, const int has_bias, const int out_f32
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_base = (int)get_group_id(0) << 6;
    const int m0   = (int)get_group_id(1) << 3;
    const int n0   = n_base + (sg << 4);
    const int col  = n0 + lane;
    if (n_base >= N || m0 >= M) return;

    const int wcol = min(col, N - 1);
    const int ksb  = (K + 127) >> 7;
    const global float* sc_row = is_g128 ? (w_scale + (size_t)wcol * (size_t)ksb) : (w_scale + (size_t)wcol);

    float8 acc = (float8)(0.0f);

    if ((K & 127) == 0 && (((ulong)x | (ulong)w) & 63ul) == 0ul) {
        const int x_pitch = K << 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int kb = 0; kb < ksb; ++kb) {
            float8 blk = is_g128 ? (float8)(0.0f) : acc;
            const int k_base = kb << 7;
            #pragma unroll 4
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = k_base + (ks << 5);
                ushort ab[16];
                uint   wb[8];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(k0, m0), ab);
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w, K, N, K, (int2)(k0 >> 2, n0), wb);

                const short8 a0 = as_short8(vload8(0, &ab[0]));
                const int8   b0 = hyx_unpack16_i8_to_bf16_b((uint4)(wb[0], wb[1], wb[2], wb[3]));
                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, blk);

                const short8 a1 = as_short8(vload8(0, &ab[8]));
                const int8   b1 = hyx_unpack16_i8_to_bf16_b((uint4)(wb[4], wb[5], wb[6], wb[7]));
                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, blk);
            }
            if (is_g128) {
                acc = fma(blk, (float8)(sc_row[kb]), acc);
            } else {
                acc = blk;
            }
        }
    } else {
        const global char* wrow = w + (size_t)wcol * (size_t)K;
        const global ushort* x0 = x + (size_t)min(m0 + 0, M - 1) * (size_t)K;
        const global ushort* x1 = x + (size_t)min(m0 + 1, M - 1) * (size_t)K;
        const global ushort* x2 = x + (size_t)min(m0 + 2, M - 1) * (size_t)K;
        const global ushort* x3 = x + (size_t)min(m0 + 3, M - 1) * (size_t)K;
        const global ushort* x4 = x + (size_t)min(m0 + 4, M - 1) * (size_t)K;
        const global ushort* x5 = x + (size_t)min(m0 + 5, M - 1) * (size_t)K;
        const global ushort* x6 = x + (size_t)min(m0 + 6, M - 1) * (size_t)K;
        const global ushort* x7 = x + (size_t)min(m0 + 7, M - 1) * (size_t)K;
        for (int kb = 0; kb < ksb; ++kb) {
            float8 blk = is_g128 ? (float8)(0.0f) : acc;
            const int k_base = kb << 7;
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = k_base + (ks << 4);
                if (k0 >= K) break;
                const int kl = k0 + lane;
                const short8 a = (kl < K)
                    ? (short8)((short)x0[kl], (short)x1[kl], (short)x2[kl], (short)x3[kl],
                               (short)x4[kl], (short)x5[kl], (short)x6[kl], (short)x7[kl])
                    : (short8)(0);
                uint bp[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int kk = k0 + (p << 1);
                    const uint lo = (kk < K) ? hyx_i8_to_bf16_bits(wrow[kk]) : 0u;
                    const uint hi = (kk + 1 < K) ? hyx_i8_to_bf16_bits(wrow[kk + 1]) : 0u;
                    bp[p] = lo | (hi << 16);
                }
                const int8 b = (int8)((int)bp[0], (int)bp[1], (int)bp[2], (int)bp[3],
                                      (int)bp[4], (int)bp[5], (int)bp[6], (int)bp[7]);
                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, blk);
            }
            if (is_g128) {
                acc = fma(blk, (float8)(sc_row[kb]), acc);
            } else {
                acc = blk;
            }
        }
    }

    if (!is_g128) acc *= (float8)(sc_row[0]);
    if (has_bias) acc += (float8)(hyx_bf2f(bias[wcol]));

    if (col < N) {
        const float av[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        if (out_f32) {
            global float* yf = (global float*)y;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0 + r < M) yf[(size_t)(m0 + r) * (size_t)N + (size_t)col] = av[r];
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0 + r < M) y[(size_t)(m0 + r) * (size_t)N + (size_t)col] = hyx_f2bf(av[r]);
            }
        }
    }
}

// ============================================================================================================
// 2b2. 128-GRF 2D-LSC K4 Xe2 XMX DPAS INT8 per-row / g128 GEMM for narrow N <= 1024 (M <= 8).
//      N_tile=16 (1 N-SG) x 4 K-slices (Local=64 = 4 SGs/WG, 2 KiB SLM): kv_a_proj_with_mqa (N=576, K=3072)
//      gets 36 WGs x 4 SGs = 144 SGs across all 32 Xe-Cores (4x more WGs & full latency hiding vs 64N).
//      Grid: (ceil(N / 16), ceil(M / 8), 1), Local: (64, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_i8_xmx_m8_k4_bf16(
    const global ushort* restrict x,
    const global char*   restrict w,
    const global float*  restrict w_scale,
    const global ushort* restrict bias,
    global ushort*       restrict y,
    const int M, const int N, const int K,
    const int is_g128, const int has_bias, const int out_f32
) {
    local float slm[4][8][16];
    const int ks   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) << 4;
    const int m0   = (int)get_group_id(1) << 3;
    const int col  = n0 + lane;
    if (n0 >= N || m0 >= M) return;

    const int wcol = min(col, N - 1);
    const int ksb  = (K + 127) >> 7;
    const int kb0  = (ks * ksb) >> 2;
    const int kb1  = ((ks + 1) * ksb) >> 2;
    const global float* sc_row = is_g128 ? (w_scale + (size_t)wcol * (size_t)ksb) : (w_scale + (size_t)wcol);

    float8 acc = (float8)(0.0f);

    if ((K & 127) == 0 && (((ulong)x | (ulong)w) & 63ul) == 0ul) {
        const int x_pitch = K << 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int kb = kb0; kb < kb1; ++kb) {
            float8 blk = is_g128 ? (float8)(0.0f) : acc;
            const int k_base = kb << 7;
            #pragma unroll 4
            for (int sub = 0; sub < 4; ++sub) {
                const int k0 = k_base + (sub << 5);
                ushort ab[16];
                uint   wb[8];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(k0, m0), ab);
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w, K, N, K, (int2)(k0 >> 2, n0), wb);

                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    as_short8(vload8(0, &ab[0])), hyx_unpack16_i8_to_bf16_b((uint4)(wb[0], wb[1], wb[2], wb[3])), blk);
                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    as_short8(vload8(0, &ab[8])), hyx_unpack16_i8_to_bf16_b((uint4)(wb[4], wb[5], wb[6], wb[7])), blk);
            }
            if (is_g128) acc = fma(blk, (float8)(sc_row[kb]), acc);
            else acc = blk;
        }
    } else {
        const global char* wrow = w + (size_t)wcol * (size_t)K;
        const global ushort* x0 = x + (size_t)min(m0 + 0, M - 1) * (size_t)K;
        const global ushort* x1 = x + (size_t)min(m0 + 1, M - 1) * (size_t)K;
        const global ushort* x2 = x + (size_t)min(m0 + 2, M - 1) * (size_t)K;
        const global ushort* x3 = x + (size_t)min(m0 + 3, M - 1) * (size_t)K;
        const global ushort* x4 = x + (size_t)min(m0 + 4, M - 1) * (size_t)K;
        const global ushort* x5 = x + (size_t)min(m0 + 5, M - 1) * (size_t)K;
        const global ushort* x6 = x + (size_t)min(m0 + 6, M - 1) * (size_t)K;
        const global ushort* x7 = x + (size_t)min(m0 + 7, M - 1) * (size_t)K;
        for (int kb = kb0; kb < kb1; ++kb) {
            float8 blk = is_g128 ? (float8)(0.0f) : acc;
            const int k_base = kb << 7;
            for (int sub = 0; sub < 8; ++sub) {
                const int k0 = k_base + (sub << 4);
                if (k0 >= K) break;
                const int kl = k0 + lane;
                const short8 a = (kl < K)
                    ? (short8)((short)x0[kl], (short)x1[kl], (short)x2[kl], (short)x3[kl],
                               (short)x4[kl], (short)x5[kl], (short)x6[kl], (short)x7[kl])
                    : (short8)(0);
                uint bp[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int kk = k0 + (p << 1);
                    const uint lo = (kk < K) ? hyx_i8_to_bf16_bits(wrow[kk]) : 0u;
                    const uint hi = (kk + 1 < K) ? hyx_i8_to_bf16_bits(wrow[kk + 1]) : 0u;
                    bp[p] = lo | (hi << 16);
                }
                const int8 b = (int8)((int)bp[0], (int)bp[1], (int)bp[2], (int)bp[3],
                                      (int)bp[4], (int)bp[5], (int)bp[6], (int)bp[7]);
                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, blk);
            }
            if (is_g128) acc = fma(blk, (float8)(sc_row[kb]), acc);
            else acc = blk;
        }
    }

    slm[ks][0][lane] = acc.s0;
    slm[ks][1][lane] = acc.s1;
    slm[ks][2][lane] = acc.s2;
    slm[ks][3][lane] = acc.s3;
    slm[ks][4][lane] = acc.s4;
    slm[ks][5][lane] = acc.s5;
    slm[ks][6][lane] = acc.s6;
    slm[ks][7][lane] = acc.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ks == 0 && col < N) {
        const float sc0 = (!is_g128) ? sc_row[0] : 1.0f;
        const float bv  = has_bias ? hyx_bf2f(bias[wcol]) : 0.0f;
        if (out_f32) {
            global float* yf = (global float*)y;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0 + r < M) {
                    float s = ((slm[0][r][lane] + slm[1][r][lane]) + slm[2][r][lane]) + slm[3][r][lane];
                    if (!is_g128) s *= sc0;
                    if (has_bias) s += bv;
                    yf[(size_t)(m0 + r) * (size_t)N + (size_t)col] = s;
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0 + r < M) {
                    float s = ((slm[0][r][lane] + slm[1][r][lane]) + slm[2][r][lane]) + slm[3][r][lane];
                    if (!is_g128) s *= sc0;
                    if (has_bias) s += bv;
                    y[(size_t)(m0 + r) * (size_t)N + (size_t)col] = hyx_f2bf(s);
                }
            }
        }
    }
}

// ============================================================================================================
// 2b3. 128-GRF 2D-LSC K4 Xe2 XMX DPAS BF16 Linear / MoE Router Logits GEMM tailored for M <= 8.
//      N_tile=16 (1 N-SG) x 4 K-slices (Local=64 = 4 SGs/WG, 2 KiB SLM):
//        - MoE router (N=512, K=3072, out_f32=1): 32 WGs x 4 SGs = 128 SGs (exact 1 WG/XeCore on B70!)
//        - BF16 dense linear (out_f32=0, optional bias): replaces 32M x 64N prefill GEMM on M=2..8!
//      Grid: (ceil(N / 16), ceil(M / 8), 1), Local: (64, 1, 1).
// ============================================================================================================
inline float8 hy41_bf16_xmx_m8_k4_dot(
    const global ushort* restrict x,
    const global ushort* restrict w,
    const int M, const int N, const int K,
    const int ks, const int lane, const int n0, const int m0
) {
    float8 acc = (float8)(0.0f);
    if ((K & 31) == 0 && (((ulong)x | (ulong)w) & 63ul) == 0ul) {
        const int pitch = K << 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int k0 = ks << 5; k0 < K; k0 += 128) {
            ushort ab[16];
            uint   wb[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, pitch, M, pitch, (int2)(k0, m0), ab);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w, pitch, N, pitch, (int2)(k0 >> 1, n0), &wb[0]);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w, pitch, N, pitch, (int2)((k0 >> 1) + 8, n0), &wb[8]);

            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), as_int8(vload8(0, &wb[0])), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), as_int8(vload8(0, &wb[8])), acc);
        }
    } else {
        const int wcol = min(n0 + lane, N - 1);
        const global ushort* wrow = w + (size_t)wcol * (size_t)K;
        const global ushort* x0 = x + (size_t)min(m0 + 0, M - 1) * (size_t)K;
        const global ushort* x1 = x + (size_t)min(m0 + 1, M - 1) * (size_t)K;
        const global ushort* x2 = x + (size_t)min(m0 + 2, M - 1) * (size_t)K;
        const global ushort* x3 = x + (size_t)min(m0 + 3, M - 1) * (size_t)K;
        const global ushort* x4 = x + (size_t)min(m0 + 4, M - 1) * (size_t)K;
        const global ushort* x5 = x + (size_t)min(m0 + 5, M - 1) * (size_t)K;
        const global ushort* x6 = x + (size_t)min(m0 + 6, M - 1) * (size_t)K;
        const global ushort* x7 = x + (size_t)min(m0 + 7, M - 1) * (size_t)K;
        for (int k0 = ks << 4; k0 < K; k0 += 64) {
            const int kl = k0 + lane;
            const short8 a = (kl < K)
                ? (short8)((short)x0[kl], (short)x1[kl], (short)x2[kl], (short)x3[kl],
                           (short)x4[kl], (short)x5[kl], (short)x6[kl], (short)x7[kl])
                : (short8)(0);
            uint bp[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int kk = k0 + (p << 1);
                const uint lo = (kk < K) ? (uint)wrow[kk] : 0u;
                const uint hi = (kk + 1 < K) ? (uint)wrow[kk + 1] : 0u;
                bp[p] = lo | (hi << 16);
            }
            const int8 b = (int8)((int)bp[0], (int)bp[1], (int)bp[2], (int)bp[3],
                                  (int)bp[4], (int)bp[5], (int)bp[6], (int)bp[7]);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
        }
    }
    return acc;
}

__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_bf16_xmx_m8_bf16(
    const global ushort* restrict x,
    const global ushort* restrict w,
    const global ushort* restrict bias,
    global ushort*       restrict y,
    const int M, const int N, const int K,
    const int has_bias, const int out_f32
) {
    local float slm[4][8][16];
    const int ks   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) << 4;
    const int m0   = (int)get_group_id(1) << 3;
    const int col  = n0 + lane;
    if (n0 >= N || m0 >= M) return;

    const float8 acc = hy41_bf16_xmx_m8_k4_dot(x, w, M, N, K, ks, lane, n0, m0);

    slm[ks][0][lane] = acc.s0;
    slm[ks][1][lane] = acc.s1;
    slm[ks][2][lane] = acc.s2;
    slm[ks][3][lane] = acc.s3;
    slm[ks][4][lane] = acc.s4;
    slm[ks][5][lane] = acc.s5;
    slm[ks][6][lane] = acc.s6;
    slm[ks][7][lane] = acc.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ks == 0 && col < N) {
        const float bv = has_bias ? hyx_bf2f(bias[col]) : 0.0f;
        if (out_f32) {
            global float* yf = (global float*)y;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0 + r < M) {
                    float s = (slm[0][r][lane] + slm[1][r][lane]) + (slm[2][r][lane] + slm[3][r][lane]);
                    if (has_bias) s += bv;
                    yf[(size_t)(m0 + r) * (size_t)N + (size_t)col] = s;
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0 + r < M) {
                    float s = (slm[0][r][lane] + slm[1][r][lane]) + (slm[2][r][lane] + slm[3][r][lane]);
                    if (has_bias) s += bv;
                    y[(size_t)(m0 + r) * (size_t)N + (size_t)col] = hyx_f2bf(s);
                }
            }
        }
    }
}

__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_router_logits_xmx_m8_f32(
    const global ushort* restrict x,
    const global ushort* restrict w_gate,
    const global float*  restrict e_bias,
    global float*        restrict probs_out,
    global float*        restrict scores_out,
    const int M, const int H, const int E
) {
    local float slm[4][8][16];
    const int ks   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int e0   = (int)get_group_id(0) << 4;
    const int m0   = (int)get_group_id(1) << 3;
    const int col  = e0 + lane;
    if (e0 >= E || m0 >= M) return;

    const float8 acc = hy41_bf16_xmx_m8_k4_dot(x, w_gate, M, E, H, ks, lane, e0, m0);

    slm[ks][0][lane] = acc.s0;
    slm[ks][1][lane] = acc.s1;
    slm[ks][2][lane] = acc.s2;
    slm[ks][3][lane] = acc.s3;
    slm[ks][4][lane] = acc.s4;
    slm[ks][5][lane] = acc.s5;
    slm[ks][6][lane] = acc.s6;
    slm[ks][7][lane] = acc.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ks == 0 && col < E) {
        const float eb = e_bias[col];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r < M) {
                const float s = (slm[0][r][lane] + slm[1][r][lane]) + (slm[2][r][lane] + slm[3][r][lane]);
                const float p = hyx_sigmoid(s);
                const size_t idx = (size_t)(m0 + r) * (size_t)E + (size_t)col;
                probs_out[idx] = p;
                scores_out[idx] = p + eb;
            }
        }
    }
}

// ============================================================================================================
// 2b4. Wave-11a 128-GRF 2D-LSC K8 Xe2 XMX DPAS INT8 GEMM for narrow N <= 1024 (M <= 8).
//      N_tile=16 x 8 K-slices (Local=128 = 8 SGs/WG, 4 KiB SLM): doubles XeCore occupancy on kv_a_proj_with_mqa
//      (N=576 -> 36 WGs x 8 SGs = 288 SGs, exact 3 g128 blocks/SG at K=3072), reads coalesced transposed
//      [ksb, N] scales when scale_transposed != 0 (16x fewer cache lines), and reduces all 8 rows in parallel.
//      Grid: (ceil(N / 16), ceil(M / 8), 1), Local: (128, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_i8_xmx_m8_k8_bf16(
    const global ushort* restrict x,
    const global char*   restrict w,
    const global float*  restrict w_scale,
    const global ushort* restrict bias,
    global ushort*       restrict y,
    const int M, const int N, const int K,
    const int is_g128, const int has_bias, const int out_f32, const int scale_transposed
) {
    local float slm[8][8][16];
    const int ks   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) << 4;
    const int m0   = (int)get_group_id(1) << 3;
    const int col  = n0 + lane;
    if (n0 >= N || m0 >= M) return;

    const int wcol = min(col, N - 1);
    const int ksb  = (K + 127) >> 7;
    const int kb0  = (ks * ksb) >> 3;
    const int kb1  = ((ks + 1) * ksb) >> 3;
    const global float* sc_row = (is_g128 && !scale_transposed)
        ? (w_scale + (size_t)wcol * (size_t)ksb)
        : (w_scale + (size_t)wcol);

    float8 acc = (float8)(0.0f);

    if ((K & 127) == 0 && (((ulong)x | (ulong)w) & 63ul) == 0ul) {
        const int x_pitch = K << 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int kb = kb0; kb < kb1; ++kb) {
            float8 blk = is_g128 ? (float8)(0.0f) : acc;
            const int k_base = kb << 7;
            #pragma unroll 4
            for (int sub = 0; sub < 4; ++sub) {
                const int k0 = k_base + (sub << 5);
                ushort ab[16];
                uint   wb[8];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(k0, m0), ab);
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w, K, N, K, (int2)(k0 >> 2, n0), wb);

                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    as_short8(vload8(0, &ab[0])), hyx_unpack16_i8_to_bf16_b((uint4)(wb[0], wb[1], wb[2], wb[3])), blk);
                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    as_short8(vload8(0, &ab[8])), hyx_unpack16_i8_to_bf16_b((uint4)(wb[4], wb[5], wb[6], wb[7])), blk);
            }
            if (is_g128) {
                const float sc = scale_transposed ? w_scale[(size_t)kb * (size_t)N + (size_t)wcol] : sc_row[kb];
                acc = fma(blk, (float8)(sc), acc);
            } else {
                acc = blk;
            }
        }
    } else {
        const global char* wrow = w + (size_t)wcol * (size_t)K;
        const global ushort* x0 = x + (size_t)min(m0 + 0, M - 1) * (size_t)K;
        const global ushort* x1 = x + (size_t)min(m0 + 1, M - 1) * (size_t)K;
        const global ushort* x2 = x + (size_t)min(m0 + 2, M - 1) * (size_t)K;
        const global ushort* x3 = x + (size_t)min(m0 + 3, M - 1) * (size_t)K;
        const global ushort* x4 = x + (size_t)min(m0 + 4, M - 1) * (size_t)K;
        const global ushort* x5 = x + (size_t)min(m0 + 5, M - 1) * (size_t)K;
        const global ushort* x6 = x + (size_t)min(m0 + 6, M - 1) * (size_t)K;
        const global ushort* x7 = x + (size_t)min(m0 + 7, M - 1) * (size_t)K;
        for (int kb = kb0; kb < kb1; ++kb) {
            float8 blk = is_g128 ? (float8)(0.0f) : acc;
            const int k_base = kb << 7;
            for (int sub = 0; sub < 8; ++sub) {
                const int k0 = k_base + (sub << 4);
                if (k0 >= K) break;
                const int kl = k0 + lane;
                const short8 a = (kl < K)
                    ? (short8)((short)x0[kl], (short)x1[kl], (short)x2[kl], (short)x3[kl],
                               (short)x4[kl], (short)x5[kl], (short)x6[kl], (short)x7[kl])
                    : (short8)(0);
                uint bp[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int kk = k0 + (p << 1);
                    const uint lo = (kk < K) ? hyx_i8_to_bf16_bits(wrow[kk]) : 0u;
                    const uint hi = (kk + 1 < K) ? hyx_i8_to_bf16_bits(wrow[kk + 1]) : 0u;
                    bp[p] = lo | (hi << 16);
                }
                const int8 b = (int8)((int)bp[0], (int)bp[1], (int)bp[2], (int)bp[3],
                                      (int)bp[4], (int)bp[5], (int)bp[6], (int)bp[7]);
                blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, blk);
            }
            if (is_g128) {
                const float sc = scale_transposed ? w_scale[(size_t)kb * (size_t)N + (size_t)wcol] : sc_row[kb];
                acc = fma(blk, (float8)(sc), acc);
            } else {
                acc = blk;
            }
        }
    }

    slm[ks][0][lane] = acc.s0;
    slm[ks][1][lane] = acc.s1;
    slm[ks][2][lane] = acc.s2;
    slm[ks][3][lane] = acc.s3;
    slm[ks][4][lane] = acc.s4;
    slm[ks][5][lane] = acc.s5;
    slm[ks][6][lane] = acc.s6;
    slm[ks][7][lane] = acc.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    // All 8 rows reduced & written in parallel by SGs 0..7!
    const int r = ks;
    if (r < 8 && m0 + r < M && col < N) {
        float s = ((slm[0][r][lane] + slm[1][r][lane]) + (slm[2][r][lane] + slm[3][r][lane]))
                + ((slm[4][r][lane] + slm[5][r][lane]) + (slm[6][r][lane] + slm[7][r][lane]));
        if (!is_g128) s *= w_scale[wcol];
        if (has_bias) s += hyx_bf2f(bias[wcol]);
        const size_t idx = (size_t)(m0 + r) * (size_t)N + (size_t)col;
        if (out_f32) {
            ((global float*)y)[idx] = s;
        } else {
            y[idx] = hyx_f2bf(s);
        }
    }
}

// ============================================================================================================
// 2b5. Wave-11b 128-GRF 2D-LSC K16 Xe2 XMX DPAS BF16 Linear & MoE Router Logits GEMM tailored for M <= 8.
//      N_tile=16 x 16 contiguous K-slices (Local=256 = 16 SGs/WG, 8 KiB SLM):
//        - MoE router (E=512, H=3072): 32 WGs x 16 SGs = 512 SGs (16 SGs/XeCore = 4x occupancy vs K4!)
//        - Narrow BF16 dense (indexer head_w N=16, DFly q_a/kv_a): 4x more SGs/WG + parallel 8-row epilogue.
//      Grid: (ceil(N / 16), ceil(M / 8), 1), Local: (256, 1, 1).
// ============================================================================================================
inline float8 hy41_bf16_xmx_m8_k16_dot(
    const global ushort* restrict x,
    const global ushort* restrict w,
    const int M, const int N, const int K,
    const int ks, const int lane, const int n0, const int m0
) {
    float8 acc = (float8)(0.0f);
    if ((K & 31) == 0 && (((ulong)x | (ulong)w) & 63ul) == 0ul) {
        const int pitch = K << 1;
        const int n_tiles = K >> 5;
        const int t0 = (ks * n_tiles) >> 4;
        const int t1 = ((ks + 1) * n_tiles) >> 4;
        __attribute__((opencl_unroll_hint(1)))
        for (int t = t0; t < t1; ++t) {
            const int k0 = t << 5;
            ushort ab[16];
            uint   wb[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, pitch, M, pitch, (int2)(k0, m0), ab);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w, pitch, N, pitch, (int2)(k0 >> 1, n0), &wb[0]);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w, pitch, N, pitch, (int2)((k0 >> 1) + 8, n0), &wb[8]);

            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), as_int8(vload8(0, &wb[0])), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), as_int8(vload8(0, &wb[8])), acc);
        }
    } else {
        const int wcol = min(n0 + lane, N - 1);
        const global ushort* wrow = w + (size_t)wcol * (size_t)K;
        const global ushort* x0 = x + (size_t)min(m0 + 0, M - 1) * (size_t)K;
        const global ushort* x1 = x + (size_t)min(m0 + 1, M - 1) * (size_t)K;
        const global ushort* x2 = x + (size_t)min(m0 + 2, M - 1) * (size_t)K;
        const global ushort* x3 = x + (size_t)min(m0 + 3, M - 1) * (size_t)K;
        const global ushort* x4 = x + (size_t)min(m0 + 4, M - 1) * (size_t)K;
        const global ushort* x5 = x + (size_t)min(m0 + 5, M - 1) * (size_t)K;
        const global ushort* x6 = x + (size_t)min(m0 + 6, M - 1) * (size_t)K;
        const global ushort* x7 = x + (size_t)min(m0 + 7, M - 1) * (size_t)K;
        const int n16 = (K + 15) >> 4;
        const int t0 = (ks * n16) >> 4;
        const int t1 = ((ks + 1) * n16) >> 4;
        for (int t = t0; t < t1; ++t) {
            const int k0 = t << 4;
            const int kl = k0 + lane;
            const short8 a = (kl < K)
                ? (short8)((short)x0[kl], (short)x1[kl], (short)x2[kl], (short)x3[kl],
                           (short)x4[kl], (short)x5[kl], (short)x6[kl], (short)x7[kl])
                : (short8)(0);
            uint bp[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int kk = k0 + (p << 1);
                const uint lo = (kk < K) ? (uint)wrow[kk] : 0u;
                const uint hi = (kk + 1 < K) ? (uint)wrow[kk + 1] : 0u;
                bp[p] = lo | (hi << 16);
            }
            const int8 b = (int8)((int)bp[0], (int)bp[1], (int)bp[2], (int)bp[3],
                                  (int)bp[4], (int)bp[5], (int)bp[6], (int)bp[7]);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
        }
    }
    return acc;
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_bf16_xmx_m8_k16_bf16(
    const global ushort* restrict x,
    const global ushort* restrict w,
    const global ushort* restrict bias,
    global ushort*       restrict y,
    const int M, const int N, const int K,
    const int has_bias, const int out_f32
) {
    local float slm[16][8][16];
    const int ks   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) << 4;
    const int m0   = (int)get_group_id(1) << 3;
    const int col  = n0 + lane;
    if (n0 >= N || m0 >= M) return;

    const float8 acc = hy41_bf16_xmx_m8_k16_dot(x, w, M, N, K, ks, lane, n0, m0);

    slm[ks][0][lane] = acc.s0;
    slm[ks][1][lane] = acc.s1;
    slm[ks][2][lane] = acc.s2;
    slm[ks][3][lane] = acc.s3;
    slm[ks][4][lane] = acc.s4;
    slm[ks][5][lane] = acc.s5;
    slm[ks][6][lane] = acc.s6;
    slm[ks][7][lane] = acc.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    const int r = ks;
    if (r < 8 && m0 + r < M && col < N) {
        const float q0 = (slm[0][r][lane] + slm[1][r][lane]) + (slm[2][r][lane] + slm[3][r][lane]);
        const float q1 = (slm[4][r][lane] + slm[5][r][lane]) + (slm[6][r][lane] + slm[7][r][lane]);
        const float q2 = (slm[8][r][lane] + slm[9][r][lane]) + (slm[10][r][lane] + slm[11][r][lane]);
        const float q3 = (slm[12][r][lane] + slm[13][r][lane]) + (slm[14][r][lane] + slm[15][r][lane]);
        float s = (q0 + q1) + (q2 + q3);
        if (has_bias) s += hyx_bf2f(bias[col]);
        const size_t idx = (size_t)(m0 + r) * (size_t)N + (size_t)col;
        if (out_f32) {
            ((global float*)y)[idx] = s;
        } else {
            y[idx] = hyx_f2bf(s);
        }
    }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_router_logits_xmx_m8_k16_f32(
    const global ushort* restrict x,
    const global ushort* restrict w_gate,
    const global float*  restrict e_bias,
    global float*        restrict probs_out,
    global float*        restrict scores_out,
    const int M, const int H, const int E
) {
    local float slm[16][8][16];
    const int ks   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int e0   = (int)get_group_id(0) << 4;
    const int m0   = (int)get_group_id(1) << 3;
    const int col  = e0 + lane;
    if (e0 >= E || m0 >= M) return;

    const float8 acc = hy41_bf16_xmx_m8_k16_dot(x, w_gate, M, E, H, ks, lane, e0, m0);

    slm[ks][0][lane] = acc.s0;
    slm[ks][1][lane] = acc.s1;
    slm[ks][2][lane] = acc.s2;
    slm[ks][3][lane] = acc.s3;
    slm[ks][4][lane] = acc.s4;
    slm[ks][5][lane] = acc.s5;
    slm[ks][6][lane] = acc.s6;
    slm[ks][7][lane] = acc.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    const int r = ks;
    if (r < 8 && m0 + r < M && col < E) {
        const float q0 = (slm[0][r][lane] + slm[1][r][lane]) + (slm[2][r][lane] + slm[3][r][lane]);
        const float q1 = (slm[4][r][lane] + slm[5][r][lane]) + (slm[6][r][lane] + slm[7][r][lane]);
        const float q2 = (slm[8][r][lane] + slm[9][r][lane]) + (slm[10][r][lane] + slm[11][r][lane]);
        const float q3 = (slm[12][r][lane] + slm[13][r][lane]) + (slm[14][r][lane] + slm[15][r][lane]);
        const float s = (q0 + q1) + (q2 + q3);
        const float p = hyx_sigmoid(s);
        const size_t idx = (size_t)(m0 + r) * (size_t)E + (size_t)col;
        probs_out[idx] = p;
        scores_out[idx] = p + e_bias[col];
    }
}

// ============================================================================================================
// 2c. Zero-SLM 128-GRF Xe2 XMX DPAS MLA W_v Up-Projection + Fused Sigmoid Gate tailored for M <= 8.
//     Hardware 2D LSC block reads for out_latent and transposed W_v -> 2x BF16 DPAS per K=32 step.
//     Local=(32,1,1) (2 SGs x 16 cols = 32 cols/WG) -> 64 WGs on TP=2!
//     Grid: (ceil(v_dim / 32), ceil(M / 8), n_heads), Local: (32, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_mla_out_gate_xmx_m8_bf16(
    const global ushort* restrict out_latent,   // [M, n_heads, kv_lora] BF16
    const global ushort* restrict kv_b_weight,  // [n_heads, nope_dim + v_dim, kv_lora] BF16
    const global ushort* restrict gate_buf,     // [M, n_heads, v_dim] BF16
    global ushort*       restrict out,          // [M, n_heads, v_dim] BF16
    const int M, const int n_heads,
    const int nope_dim, const int v_dim, const int kv_lora
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int v_base = (int)get_group_id(0) << 5;
    const int m0   = (int)get_group_id(1) << 3;
    const int h    = (int)get_group_id(2);
    const int v0   = v_base + (sg << 4);
    const int col  = v0 + lane;
    if (v_base >= v_dim || m0 >= M || h >= n_heads) return;

    const size_t ol_row_stride  = (size_t)n_heads * (size_t)kv_lora;
    const size_t out_row_stride = (size_t)n_heads * (size_t)v_dim;
    const global ushort* ol_h   = out_latent + (size_t)h * (size_t)kv_lora;
    const global ushort* w_head = kv_b_weight
        + ((size_t)h * (size_t)(nope_dim + v_dim) + (size_t)nope_dim) * (size_t)kv_lora;

    float8 acc = (float8)(0.0f);
    if ((kv_lora & 31) == 0 && (((ulong)ol_h | (ulong)w_head) & 63ul) == 0ul) {
        const int x_pitch = (int)(ol_row_stride << 1);
        const int w_pitch = kv_lora << 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int k0 = 0; k0 < kv_lora; k0 += 32) {
            ushort ab[16];
            uint   wb[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)ol_h, w_pitch, M, x_pitch, (int2)(k0, m0), ab);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w_head, w_pitch, v_dim, w_pitch, (int2)(k0 >> 1, v0), &wb[0]);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w_head, w_pitch, v_dim, w_pitch, (int2)((k0 >> 1) + 8, v0), &wb[8]);

            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), as_int8(vload8(0, &wb[0])), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), as_int8(vload8(0, &wb[8])), acc);
        }
    } else {
        const int wcol = min(col, v_dim - 1);
        const global ushort* wv = w_head + (size_t)wcol * (size_t)kv_lora;
        const global ushort* x0 = ol_h + (size_t)min(m0 + 0, M - 1) * ol_row_stride;
        const global ushort* x1 = ol_h + (size_t)min(m0 + 1, M - 1) * ol_row_stride;
        const global ushort* x2 = ol_h + (size_t)min(m0 + 2, M - 1) * ol_row_stride;
        const global ushort* x3 = ol_h + (size_t)min(m0 + 3, M - 1) * ol_row_stride;
        const global ushort* x4 = ol_h + (size_t)min(m0 + 4, M - 1) * ol_row_stride;
        const global ushort* x5 = ol_h + (size_t)min(m0 + 5, M - 1) * ol_row_stride;
        const global ushort* x6 = ol_h + (size_t)min(m0 + 6, M - 1) * ol_row_stride;
        const global ushort* x7 = ol_h + (size_t)min(m0 + 7, M - 1) * ol_row_stride;
        for (int k0 = 0; k0 < kv_lora; k0 += 16) {
            const int kl = k0 + lane;
            const short8 a = (kl < kv_lora)
                ? (short8)((short)x0[kl], (short)x1[kl], (short)x2[kl], (short)x3[kl],
                           (short)x4[kl], (short)x5[kl], (short)x6[kl], (short)x7[kl])
                : (short8)(0);
            uint bp[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int kk = k0 + (p << 1);
                const uint lo = (kk < kv_lora) ? (uint)wv[kk] : 0u;
                const uint hi = (kk + 1 < kv_lora) ? (uint)wv[kk + 1] : 0u;
                bp[p] = lo | (hi << 16);
            }
            const int8 b = (int8)((int)bp[0], (int)bp[1], (int)bp[2], (int)bp[3],
                                  (int)bp[4], (int)bp[5], (int)bp[6], (int)bp[7]);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
        }
    }

    if (col < v_dim) {
        const float av[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        const global ushort* g_head = gate_buf + (size_t)h * (size_t)v_dim;
        global ushort*       y_head = out + (size_t)h * (size_t)v_dim;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) {
                const size_t idx = (size_t)row * out_row_stride + (size_t)col;
                const float g = hyx_sigmoid(hyx_bf2f(g_head[idx]));
                y_head[idx] = hyx_f2bf(hyx_bfr(av[r]) * g);
            }
        }
    }
}

// ============================================================================================================
// 2d. Zero-SLM 128-GRF Xe2 XMX DPAS MLA W_k^T Absorption + Fused Q RoPE tailored for M <= 8 (DFly verify & propose).
//     Hardware 2D LSC block reads for q_b and transposed W_k^T -> 2x BF16 DPAS per K=32 step (6 steps for nope=192!).
//     Grid: (ceil(kv_lora / 32), ceil(M / 8), n_heads), Local: (32, 1, 1) (256 WGs SWA / 128 WGs DSA on TP=2!).
// ============================================================================================================
inline void hy41_mla_absorb_q_rope_t_xmx_m8_impl(
    const global ushort* restrict q_b,      // [M, n_heads, nope_dim + rope_dim] BF16
    const global ushort* restrict wk_t,     // [n_heads, kv_lora, nope_dim] BF16
    const global float*  restrict inv_freq, // [rope_dim / 2] FP32 (or null)
    global ushort*       restrict q_full,   // [M, n_heads, kv_lora + rope_dim] BF16
    const int start_pos, const int M, const int n_heads,
    const int nope_dim, const int rope_dim, const int kv_lora
) {
    const int lid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int g0     = (int)get_group_id(0);
    const int c_base = g0 << 5;
    const int m0     = (int)get_group_id(1) << 3;
    const int h      = (int)get_group_id(2);
    if (c_base >= kv_lora || m0 >= M || h >= n_heads) return;

    const int qk_dim = nope_dim + rope_dim;
    const int kv_dim = kv_lora + rope_dim;

    // Fused Q RoPE on g0 == 0 (identical math to hy41_mla_absorb_q_rope_t_mr_impl).
    if (g0 == 0) {
        const int m_cnt = min(8, M - m0);
        const int half_r = rope_dim >> 1;
        const int total_pairs = m_cnt * half_r;
        for (int idx = lid; idx < total_pairs; idx += 32) {
            const int rm = idx / half_r;
            const int pair = idx - rm * half_r;
            const int r = m0 + rm;
            const int mh = r * n_heads + h;
            const global ushort* qr = q_b + (size_t)mh * (size_t)qk_dim;
            global ushort* dst = q_full + (size_t)mh * (size_t)kv_dim;
            const int r0 = pair * 2;
            const ushort b0 = qr[nope_dim + r0];
            const ushort b1 = qr[nope_dim + r0 + 1];
            if (inv_freq != 0) {
                const float ang = (float)(start_pos + r) * inv_freq[pair];
                const float c = cos(ang);
                const float s = sin(ang);
                const float e = hyx_bf2f(b0);
                const float o = hyx_bf2f(b1);
                dst[kv_lora + r0]     = hyx_f2bf(e * c - o * s);
                dst[kv_lora + r0 + 1] = hyx_f2bf(o * c + e * s);
            } else {
                dst[kv_lora + r0]     = b0;
                dst[kv_lora + r0 + 1] = b1;
            }
        }
    }

    const int c0  = c_base + (sg << 4);
    const int col = c0 + lane;
    const size_t q_row_stride = (size_t)n_heads * (size_t)qk_dim;
    const global ushort* q_h    = q_b  + (size_t)h * (size_t)qk_dim;
    const global ushort* w_head = wk_t + (size_t)h * (size_t)kv_lora * (size_t)nope_dim;

    float8 acc = (float8)(0.0f);
    if ((nope_dim & 31) == 0 && (qk_dim & 31) == 0 && (((ulong)q_h | (ulong)w_head) & 63ul) == 0ul) {
        const int q_pitch = (int)(q_row_stride << 1);
        const int w_pitch = nope_dim << 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int k0 = 0; k0 < nope_dim; k0 += 32) {
            ushort ab[16];
            uint   wb[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)q_h, w_pitch, M, q_pitch, (int2)(k0, m0), ab);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w_head, w_pitch, kv_lora, w_pitch, (int2)(k0 >> 1, c0), &wb[0]);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w_head, w_pitch, kv_lora, w_pitch, (int2)((k0 >> 1) + 8, c0), &wb[8]);

            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), as_int8(vload8(0, &wb[0])), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), as_int8(vload8(0, &wb[8])), acc);
        }
    } else {
        const int wcol = min(col, kv_lora - 1);
        const global ushort* wk = w_head + (size_t)wcol * (size_t)nope_dim;
        const global ushort* x0 = q_h + (size_t)min(m0 + 0, M - 1) * q_row_stride;
        const global ushort* x1 = q_h + (size_t)min(m0 + 1, M - 1) * q_row_stride;
        const global ushort* x2 = q_h + (size_t)min(m0 + 2, M - 1) * q_row_stride;
        const global ushort* x3 = q_h + (size_t)min(m0 + 3, M - 1) * q_row_stride;
        const global ushort* x4 = q_h + (size_t)min(m0 + 4, M - 1) * q_row_stride;
        const global ushort* x5 = q_h + (size_t)min(m0 + 5, M - 1) * q_row_stride;
        const global ushort* x6 = q_h + (size_t)min(m0 + 6, M - 1) * q_row_stride;
        const global ushort* x7 = q_h + (size_t)min(m0 + 7, M - 1) * q_row_stride;
        for (int k0 = 0; k0 < nope_dim; k0 += 16) {
            const int kl = k0 + lane;
            const short8 a = (kl < nope_dim)
                ? (short8)((short)x0[kl], (short)x1[kl], (short)x2[kl], (short)x3[kl],
                           (short)x4[kl], (short)x5[kl], (short)x6[kl], (short)x7[kl])
                : (short8)(0);
            uint bp[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int kk = k0 + (p << 1);
                const uint lo = (kk < nope_dim) ? (uint)wk[kk] : 0u;
                const uint hi = (kk + 1 < nope_dim) ? (uint)wk[kk + 1] : 0u;
                bp[p] = lo | (hi << 16);
            }
            const int8 b = (int8)((int)bp[0], (int)bp[1], (int)bp[2], (int)bp[3],
                                  (int)bp[4], (int)bp[5], (int)bp[6], (int)bp[7]);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
        }
    }

    if (col < kv_lora) {
        const float av[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        const size_t out_row_stride = (size_t)n_heads * (size_t)kv_dim;
        global ushort* y_h = q_full + (size_t)h * (size_t)kv_dim + (size_t)col;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) {
                y_h[(size_t)row * out_row_stride] = hyx_f2bf(av[r]);
            }
        }
    }
}

__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_mla_absorb_q_rope_t_xmx_m8_bf16(
    const global ushort* restrict q_b,
    const global ushort* restrict wk_t,
    const global float*  restrict inv_freq,
    global ushort*       restrict q_full,
    const int start_pos, const int M, const int n_heads,
    const int nope_dim, const int rope_dim, const int kv_lora
) {
    hy41_mla_absorb_q_rope_t_xmx_m8_impl(q_b, wk_t, inv_freq, q_full, start_pos, M, n_heads, nope_dim, rope_dim, kv_lora);
}

__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_mla_absorb_q_rope_t_xmx_m8_dynpos_bf16(
    const global ushort* restrict q_b,
    const global ushort* restrict wk_t,
    const global float*  restrict inv_freq,
    global ushort*       restrict q_full,
    const global int*    restrict pos_buf,
    const int M, const int n_heads,
    const int nope_dim, const int rope_dim, const int kv_lora
) {
    hy41_mla_absorb_q_rope_t_xmx_m8_impl(q_b, wk_t, inv_freq, q_full, pos_buf[0], M, n_heads, nope_dim, rope_dim, kv_lora);
}

#ifndef HY41_XMX_DECODE128_ONLY

// Helper: unpack 2 consecutive uint32 words (16 x 4-bit sym offset-8) -> int8 DPAS B-operand (0-ULP).
inline int8 hyx_unpack16_i4_to_bf16_b(uint w0, uint w1) {
    uint p[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint lo = hyx_i4_to_bf16_bits(w0 >> (i * 8));
        const uint hi = hyx_i4_to_bf16_bits(w0 >> (i * 8 + 4));
        p[i] = lo | (hi << 16);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint lo = hyx_i4_to_bf16_bits(w1 >> (i * 8));
        const uint hi = hyx_i4_to_bf16_bits(w1 >> (i * 8 + 4));
        p[4 + i] = lo | (hi << 16);
    }
    return as_int8((uint8)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]));
}

// ============================================================================================================
// 3. 32M x 64N 2D-swizzled Xe2 XMX DPAS INT8 per-row / g128 GEMM (prefill, 256-GRF, 13.0 KiB SLM).
//    Supports both per-row scales (is_g128 == 0, w_scale[N]) and g128 scales (is_g128 != 0, w_scale[N, ceil(K/128)]).
//    Grid: (ceil(N / 64), ceil(M / 32), 1), Local: (128, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_i8_xmx_gemm_bf16(
    const global ushort* restrict x,
    const global char*   restrict w,
    const global float*  restrict w_scale,
    const global ushort* restrict bias,
    global ushort*       restrict y,
    const int M, const int N, const int K,
    const int is_g128, const int has_bias, const int out_f32
) {
    const int num_pid_n = (N + 63) >> 6;
    const int num_pid_m = (M + 31) >> 5;
    const int pid = (int)get_group_id(0) + (int)get_group_id(1) * num_pid_n;
    const int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;
    const int n_base = pid_n << 6;
    const int m_base = pid_m << 5;
    if (n_base >= N || m_base >= M) return;

    local ushort a_slm[2][32][34];
    local uint   b_slm[2][4][16][17];

    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int sg_n  = sg >> 1;
    const int sg_m  = sg & 1;
    const bool two_m = (M - m_base) > 16;
    const int r0    = two_m ? (sg_m << 4) : (sg_m << 3);

    const int ar    = lid >> 2;
    const int ac    = (lid & 3) << 3;
    const int gm    = m_base + ar;

    const int br    = lid >> 1;
    const int bh    = lid & 1;
    const int gn    = n_base + br;
    const int bsg   = br >> 4;
    const int blane = br & 15;
    const int bp0   = bh << 3;

    const int ksb = (K + 127) >> 7;
    const int col = n_base + (sg_n << 4) + lane;
    const int wcol = min(col, N - 1);
    const global float* sc_row = is_g128 ? (w_scale + (size_t)wcol * (size_t)ksb) : (w_scale + (size_t)wcol);

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    int step = 0;

    for (int kb = 0; kb < ksb; ++kb) {
        const int k_base = kb << 7;
        float8 blk0 = is_g128 ? (float8)(0.0f) : acc0;
        float8 blk1 = is_g128 ? (float8)(0.0f) : acc1;

        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = k_base + (ks << 5);
            if (k0 >= K) break;
            const int bank = step & 1;
            ++step;

            if (gm < M && k0 + ac + 8 <= K) {
                const ushort8 av = vload8(0, x + (size_t)gm * (size_t)K + (size_t)(k0 + ac));
                a_slm[bank][ar][ac + 0] = av.s0;
                a_slm[bank][ar][ac + 1] = av.s1;
                a_slm[bank][ar][ac + 2] = av.s2;
                a_slm[bank][ar][ac + 3] = av.s3;
                a_slm[bank][ar][ac + 4] = av.s4;
                a_slm[bank][ar][ac + 5] = av.s5;
                a_slm[bank][ar][ac + 6] = av.s6;
                a_slm[bank][ar][ac + 7] = av.s7;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int kk = k0 + ac + j;
                    a_slm[bank][ar][ac + j] = (gm < M && kk < K) ? x[(size_t)gm * (size_t)K + (size_t)kk] : (ushort)0;
                }
            }

            const int wk0 = k0 + (bh << 4);
            if (gn < N && wk0 + 16 <= K) {
                const char16 wv = vload16(0, w + (size_t)gn * (size_t)K + (size_t)wk0);
                const char wb[16] = {
                    wv.s0, wv.s1, wv.s2, wv.s3, wv.s4, wv.s5, wv.s6, wv.s7,
                    wv.s8, wv.s9, wv.sa, wv.sb, wv.sc, wv.sd, wv.se, wv.sf
                };
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const uint lo = hyx_i8_to_bf16_bits(wb[2 * p]);
                    const uint hi = hyx_i8_to_bf16_bits(wb[2 * p + 1]);
                    b_slm[bank][bsg][bp0 + p][blane] = lo | (hi << 16);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int kk0 = wk0 + 2 * p;
                    const uint lo = (gn < N && kk0 < K) ? hyx_i8_to_bf16_bits(w[(size_t)gn * (size_t)K + (size_t)kk0]) : 0u;
                    const uint hi = (gn < N && kk0 + 1 < K) ? hyx_i8_to_bf16_bits(w[(size_t)gn * (size_t)K + (size_t)(kk0 + 1)]) : 0u;
                    b_slm[bank][bsg][bp0 + p][blane] = lo | (hi << 16);
                }
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            const int8 b0 = (int8)(
                (int)b_slm[bank][sg_n][0][lane], (int)b_slm[bank][sg_n][1][lane],
                (int)b_slm[bank][sg_n][2][lane], (int)b_slm[bank][sg_n][3][lane],
                (int)b_slm[bank][sg_n][4][lane], (int)b_slm[bank][sg_n][5][lane],
                (int)b_slm[bank][sg_n][6][lane], (int)b_slm[bank][sg_n][7][lane]);
            const int8 b1 = (int8)(
                (int)b_slm[bank][sg_n][8][lane],  (int)b_slm[bank][sg_n][9][lane],
                (int)b_slm[bank][sg_n][10][lane], (int)b_slm[bank][sg_n][11][lane],
                (int)b_slm[bank][sg_n][12][lane], (int)b_slm[bank][sg_n][13][lane],
                (int)b_slm[bank][sg_n][14][lane], (int)b_slm[bank][sg_n][15][lane]);

            const short8 a00 = (short8)(
                (short)a_slm[bank][r0 + 0][lane], (short)a_slm[bank][r0 + 1][lane],
                (short)a_slm[bank][r0 + 2][lane], (short)a_slm[bank][r0 + 3][lane],
                (short)a_slm[bank][r0 + 4][lane], (short)a_slm[bank][r0 + 5][lane],
                (short)a_slm[bank][r0 + 6][lane], (short)a_slm[bank][r0 + 7][lane]);
            const short8 a01 = (short8)(
                (short)a_slm[bank][r0 + 0][16 + lane], (short)a_slm[bank][r0 + 1][16 + lane],
                (short)a_slm[bank][r0 + 2][16 + lane], (short)a_slm[bank][r0 + 3][16 + lane],
                (short)a_slm[bank][r0 + 4][16 + lane], (short)a_slm[bank][r0 + 5][16 + lane],
                (short)a_slm[bank][r0 + 6][16 + lane], (short)a_slm[bank][r0 + 7][16 + lane]);
            blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, blk0);
            blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, blk0);

            if (two_m) {
                const int r1 = r0 + 8;
                const short8 a10 = (short8)(
                    (short)a_slm[bank][r1 + 0][lane], (short)a_slm[bank][r1 + 1][lane],
                    (short)a_slm[bank][r1 + 2][lane], (short)a_slm[bank][r1 + 3][lane],
                    (short)a_slm[bank][r1 + 4][lane], (short)a_slm[bank][r1 + 5][lane],
                    (short)a_slm[bank][r1 + 6][lane], (short)a_slm[bank][r1 + 7][lane]);
                const short8 a11 = (short8)(
                    (short)a_slm[bank][r1 + 0][16 + lane], (short)a_slm[bank][r1 + 1][16 + lane],
                    (short)a_slm[bank][r1 + 2][16 + lane], (short)a_slm[bank][r1 + 3][16 + lane],
                    (short)a_slm[bank][r1 + 4][16 + lane], (short)a_slm[bank][r1 + 5][16 + lane],
                    (short)a_slm[bank][r1 + 6][16 + lane], (short)a_slm[bank][r1 + 7][16 + lane]);
                blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, blk1);
                blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, blk1);
            }
        }

        if (is_g128) {
            const float sc = sc_row[kb];
            acc0 = fma(blk0, (float8)(sc), acc0);
            if (two_m) acc1 = fma(blk1, (float8)(sc), acc1);
        } else {
            acc0 = blk0;
            if (two_m) acc1 = blk1;
        }
    }

    if (col < N) {
        if (!is_g128) {
            const float sc = sc_row[0];
            acc0 *= (float8)(sc);
            if (two_m) acc1 *= (float8)(sc);
        }
        const float bv = has_bias ? hyx_bf2f(bias[col]) : 0.0f;
        const float v0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m_base + r0 + r;
            if (row < M) {
                const float val = v0[r] + bv;
                if (out_f32) ((global float*)y)[(size_t)row * (size_t)N + (size_t)col] = val;
                else y[(size_t)row * (size_t)N + (size_t)col] = hyx_f2bf(val);
            }
        }
        if (two_m) {
            const float v1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_base + r0 + 8 + r;
                if (row < M) {
                    const float val = v1[r] + bv;
                    if (out_f32) ((global float*)y)[(size_t)row * (size_t)N + (size_t)col] = val;
                    else y[(size_t)row * (size_t)N + (size_t)col] = hyx_f2bf(val);
                }
            }
        }
    }
}

// ============================================================================================================
// 4. 32M x 64N 2D-swizzled XMX DPAS INT4 g128 LatentMoE gate_up_proj + fused clamped SwiGLU.
//    Register-unpacked INT4 -> BF16 DPAS (0 B B-SLM, 4.25 KiB double-buffered A-SLM, 4x A reuse across sg_n).
//    Grid: (ceil(inter / 64), ceil(M_tok / 32), 1), Local: (128, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_xmx32x64_int4_g128_gu_swiglu(
    const global ushort* restrict x_latent,
    const global int*    restrict tok_ids,
    const global uint*   restrict gate_up_packed,
    const global ushort* restrict gate_up_scale,
    global ushort*       restrict h_out,
    const int M_tok, const int inter, const int K,
    const float swiglu_limit
) {
    const int num_pid_n = (inter + 63) >> 6;
    const int num_pid_m = (M_tok + 31) >> 5;
    const int pid = (int)get_group_id(0) + (int)get_group_id(1) * num_pid_n;
    const int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;
    const int n_base = pid_n << 6;
    const int m_base = pid_m << 5;
    if (n_base >= inter || m_base >= M_tok) return;

    local ushort a_slm[2][32][34];

    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int sg_n  = sg >> 1;
    const int sg_m  = sg & 1;
    const bool two_m = (M_tok - m_base) > 16;
    const int r0    = two_m ? (sg_m << 4) : (sg_m << 3);

    const int ar = lid >> 2;
    const int ac = (lid & 3) << 3;
    const int tok_row = (m_base + ar < M_tok) ? tok_ids[m_base + ar] : -1;

    const int col  = n_base + (sg_n << 4) + lane;
    const int wcol = min(col, inter - 1);
    const int k_words  = K >> 3;
    const int k_groups = K >> 7;
    const global uint*   gp = gate_up_packed + (size_t)wcol * (size_t)k_words;
    const global uint*   up = gate_up_packed + (size_t)(wcol + inter) * (size_t)k_words;
    const global ushort* gs = gate_up_scale + (size_t)wcol * (size_t)k_groups;
    const global ushort* us = gate_up_scale + (size_t)(wcol + inter) * (size_t)k_groups;

    float8 g_acc0 = (float8)(0.0f), g_acc1 = (float8)(0.0f);
    float8 u_acc0 = (float8)(0.0f), u_acc1 = (float8)(0.0f);
    int step = 0;

    for (int g = 0; g < k_groups; ++g) {
        float8 g_blk0 = (float8)(0.0f), g_blk1 = (float8)(0.0f);
        float8 u_blk0 = (float8)(0.0f), u_blk1 = (float8)(0.0f);
        const int wbase = g << 4;
        const int kbase = g << 7;

        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kbase + (ks << 5);
            const int bank = step & 1;
            ++step;

            if (tok_row >= 0) {
                const ushort8 av = vload8(0, x_latent + (size_t)tok_row * (size_t)K + (size_t)(k0 + ac));
                a_slm[bank][ar][ac + 0] = av.s0;
                a_slm[bank][ar][ac + 1] = av.s1;
                a_slm[bank][ar][ac + 2] = av.s2;
                a_slm[bank][ar][ac + 3] = av.s3;
                a_slm[bank][ar][ac + 4] = av.s4;
                a_slm[bank][ar][ac + 5] = av.s5;
                a_slm[bank][ar][ac + 6] = av.s6;
                a_slm[bank][ar][ac + 7] = av.s7;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_slm[bank][ar][ac + j] = (ushort)0;
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            const short8 a00 = (short8)(
                (short)a_slm[bank][r0 + 0][lane], (short)a_slm[bank][r0 + 1][lane],
                (short)a_slm[bank][r0 + 2][lane], (short)a_slm[bank][r0 + 3][lane],
                (short)a_slm[bank][r0 + 4][lane], (short)a_slm[bank][r0 + 5][lane],
                (short)a_slm[bank][r0 + 6][lane], (short)a_slm[bank][r0 + 7][lane]);
            const short8 a01 = (short8)(
                (short)a_slm[bank][r0 + 0][16 + lane], (short)a_slm[bank][r0 + 1][16 + lane],
                (short)a_slm[bank][r0 + 2][16 + lane], (short)a_slm[bank][r0 + 3][16 + lane],
                (short)a_slm[bank][r0 + 4][16 + lane], (short)a_slm[bank][r0 + 5][16 + lane],
                (short)a_slm[bank][r0 + 6][16 + lane], (short)a_slm[bank][r0 + 7][16 + lane]);

            short8 a10 = a00, a11 = a01;
            if (two_m) {
                const int r1 = r0 + 8;
                a10 = (short8)(
                    (short)a_slm[bank][r1 + 0][lane], (short)a_slm[bank][r1 + 1][lane],
                    (short)a_slm[bank][r1 + 2][lane], (short)a_slm[bank][r1 + 3][lane],
                    (short)a_slm[bank][r1 + 4][lane], (short)a_slm[bank][r1 + 5][lane],
                    (short)a_slm[bank][r1 + 6][lane], (short)a_slm[bank][r1 + 7][lane]);
                a11 = (short8)(
                    (short)a_slm[bank][r1 + 0][16 + lane], (short)a_slm[bank][r1 + 1][16 + lane],
                    (short)a_slm[bank][r1 + 2][16 + lane], (short)a_slm[bank][r1 + 3][16 + lane],
                    (short)a_slm[bank][r1 + 4][16 + lane], (short)a_slm[bank][r1 + 5][16 + lane],
                    (short)a_slm[bank][r1 + 6][16 + lane], (short)a_slm[bank][r1 + 7][16 + lane]);
            }

            // Register-unpacked INT4 -> BF16 DPAS (16 bytes = uint4 per lane for 32 K-elements).
            const uint4 gw = vload4(0, gp + wbase + (ks << 2));
            const int8 bg0 = hyx_unpack16_i4_to_bf16_b(gw.s0, gw.s1);
            const int8 bg1 = hyx_unpack16_i4_to_bf16_b(gw.s2, gw.s3);
            g_blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, bg0, g_blk0);
            g_blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, bg1, g_blk0);
            if (two_m) {
                g_blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, bg0, g_blk1);
                g_blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, bg1, g_blk1);
            }

            const uint4 uw = vload4(0, up + wbase + (ks << 2));
            const int8 bu0 = hyx_unpack16_i4_to_bf16_b(uw.s0, uw.s1);
            const int8 bu1 = hyx_unpack16_i4_to_bf16_b(uw.s2, uw.s3);
            u_blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, bu0, u_blk0);
            u_blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, bu1, u_blk0);
            if (two_m) {
                u_blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, bu0, u_blk1);
                u_blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, bu1, u_blk1);
            }
        }

        const float gsc = hyx_bf2f(gs[g]);
        const float usc = hyx_bf2f(us[g]);
        g_acc0 = fma(g_blk0, (float8)(gsc), g_acc0);
        u_acc0 = fma(u_blk0, (float8)(usc), u_acc0);
        if (two_m) {
            g_acc1 = fma(g_blk1, (float8)(gsc), g_acc1);
            u_acc1 = fma(u_blk1, (float8)(usc), u_acc1);
        }
    }

    if (col < inter) {
        const float ga0[8] = {g_acc0.s0, g_acc0.s1, g_acc0.s2, g_acc0.s3, g_acc0.s4, g_acc0.s5, g_acc0.s6, g_acc0.s7};
        const float ua0[8] = {u_acc0.s0, u_acc0.s1, u_acc0.s2, u_acc0.s3, u_acc0.s4, u_acc0.s5, u_acc0.s6, u_acc0.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m_base + r0 + r;
            if (row < M_tok) {
                const float gv = (swiglu_limit > 0.0f) ? fmin(ga0[r], swiglu_limit) : ga0[r];
                const float uv = (swiglu_limit > 0.0f) ? clamp(ua0[r], -swiglu_limit, swiglu_limit) : ua0[r];
                h_out[(size_t)row * (size_t)inter + (size_t)col] = hyx_f2bf(hyx_silu(gv) * uv);
            }
        }
        if (two_m) {
            const float ga1[8] = {g_acc1.s0, g_acc1.s1, g_acc1.s2, g_acc1.s3, g_acc1.s4, g_acc1.s5, g_acc1.s6, g_acc1.s7};
            const float ua1[8] = {u_acc1.s0, u_acc1.s1, u_acc1.s2, u_acc1.s3, u_acc1.s4, u_acc1.s5, u_acc1.s6, u_acc1.s7};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_base + r0 + 8 + r;
                if (row < M_tok) {
                    const float gv = (swiglu_limit > 0.0f) ? fmin(ga1[r], swiglu_limit) : ga1[r];
                    const float uv = (swiglu_limit > 0.0f) ? clamp(ua1[r], -swiglu_limit, swiglu_limit) : ua1[r];
                    h_out[(size_t)row * (size_t)inter + (size_t)col] = hyx_f2bf(hyx_silu(gv) * uv);
                }
            }
        }
    }
}

// ============================================================================================================
// 5. 32M x 64N 2D-swizzled XMX DPAS INT4 g128 LatentMoE down_proj + weighted scatter-add into FP32 latent acc.
//    Grid: (ceil(latent / 64), ceil(M_tok / 32), 1), Local: (128, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_xmx32x64_int4_g128_down_scatter(
    const global ushort* restrict h_in,
    const global int*    restrict tok_ids,
    const global float*  restrict tok_weights,
    const global uint*   restrict down_packed,
    const global ushort* restrict down_scale,
    global float*        restrict acc_out,
    const int M_tok, const int latent, const int inter
) {
    const int num_pid_n = (latent + 63) >> 6;
    const int num_pid_m = (M_tok + 31) >> 5;
    const int pid = (int)get_group_id(0) + (int)get_group_id(1) * num_pid_n;
    const int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;
    const int n_base = pid_n << 6;
    const int m_base = pid_m << 5;
    if (n_base >= latent || m_base >= M_tok) return;

    local ushort a_slm[2][32][34];

    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int sg_n  = sg >> 1;
    const int sg_m  = sg & 1;
    const bool two_m = (M_tok - m_base) > 16;
    const int r0    = two_m ? (sg_m << 4) : (sg_m << 3);

    const int ar = lid >> 2;
    const int ac = (lid & 3) << 3;
    const int gm = m_base + ar;

    const int col  = n_base + (sg_n << 4) + lane;
    const int wcol = min(col, latent - 1);
    const int k_words  = inter >> 3;
    const int k_groups = inter >> 7;
    const global uint*   dp = down_packed + (size_t)wcol * (size_t)k_words;
    const global ushort* ds = down_scale + (size_t)wcol * (size_t)k_groups;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    int step = 0;

    for (int g = 0; g < k_groups; ++g) {
        float8 blk0 = (float8)(0.0f), blk1 = (float8)(0.0f);
        const int wbase = g << 4;
        const int kbase = g << 7;

        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kbase + (ks << 5);
            const int bank = step & 1;
            ++step;

            if (gm < M_tok) {
                const ushort8 av = vload8(0, h_in + (size_t)gm * (size_t)inter + (size_t)(k0 + ac));
                a_slm[bank][ar][ac + 0] = av.s0;
                a_slm[bank][ar][ac + 1] = av.s1;
                a_slm[bank][ar][ac + 2] = av.s2;
                a_slm[bank][ar][ac + 3] = av.s3;
                a_slm[bank][ar][ac + 4] = av.s4;
                a_slm[bank][ar][ac + 5] = av.s5;
                a_slm[bank][ar][ac + 6] = av.s6;
                a_slm[bank][ar][ac + 7] = av.s7;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_slm[bank][ar][ac + j] = (ushort)0;
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            const short8 a00 = (short8)(
                (short)a_slm[bank][r0 + 0][lane], (short)a_slm[bank][r0 + 1][lane],
                (short)a_slm[bank][r0 + 2][lane], (short)a_slm[bank][r0 + 3][lane],
                (short)a_slm[bank][r0 + 4][lane], (short)a_slm[bank][r0 + 5][lane],
                (short)a_slm[bank][r0 + 6][lane], (short)a_slm[bank][r0 + 7][lane]);
            const short8 a01 = (short8)(
                (short)a_slm[bank][r0 + 0][16 + lane], (short)a_slm[bank][r0 + 1][16 + lane],
                (short)a_slm[bank][r0 + 2][16 + lane], (short)a_slm[bank][r0 + 3][16 + lane],
                (short)a_slm[bank][r0 + 4][16 + lane], (short)a_slm[bank][r0 + 5][16 + lane],
                (short)a_slm[bank][r0 + 6][16 + lane], (short)a_slm[bank][r0 + 7][16 + lane]);

            const uint4 dw = vload4(0, dp + wbase + (ks << 2));
            const int8 bd0 = hyx_unpack16_i4_to_bf16_b(dw.s0, dw.s1);
            const int8 bd1 = hyx_unpack16_i4_to_bf16_b(dw.s2, dw.s3);

            blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, bd0, blk0);
            blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, bd1, blk0);

            if (two_m) {
                const int r1 = r0 + 8;
                const short8 a10 = (short8)(
                    (short)a_slm[bank][r1 + 0][lane], (short)a_slm[bank][r1 + 1][lane],
                    (short)a_slm[bank][r1 + 2][lane], (short)a_slm[bank][r1 + 3][lane],
                    (short)a_slm[bank][r1 + 4][lane], (short)a_slm[bank][r1 + 5][lane],
                    (short)a_slm[bank][r1 + 6][lane], (short)a_slm[bank][r1 + 7][lane]);
                const short8 a11 = (short8)(
                    (short)a_slm[bank][r1 + 0][16 + lane], (short)a_slm[bank][r1 + 1][16 + lane],
                    (short)a_slm[bank][r1 + 2][16 + lane], (short)a_slm[bank][r1 + 3][16 + lane],
                    (short)a_slm[bank][r1 + 4][16 + lane], (short)a_slm[bank][r1 + 5][16 + lane],
                    (short)a_slm[bank][r1 + 6][16 + lane], (short)a_slm[bank][r1 + 7][16 + lane]);
                blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, bd0, blk1);
                blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, bd1, blk1);
            }
        }

        const float dsc = hyx_bf2f(ds[g]);
        acc0 = fma(blk0, (float8)(dsc), acc0);
        if (two_m) acc1 = fma(blk1, (float8)(dsc), acc1);
    }

    if (col < latent) {
        const float a0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m_base + r0 + r;
            if (row < M_tok) {
                const int tid = tok_ids[row];
                acc_out[(size_t)tid * (size_t)latent + (size_t)col] += a0[r] * tok_weights[row];
            }
        }
        if (two_m) {
            const float a1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_base + r0 + 8 + r;
                if (row < M_tok) {
                    const int tid = tok_ids[row];
                    acc_out[(size_t)tid * (size_t)latent + (size_t)col] += a1[r] * tok_weights[row];
                }
            }
        }
    }
}

// ============================================================================================================
// 6. XMX DPAS Absorbed Q projection: q_nope [M, H, nope] @ W_k [H, nope, kv_lora] -> q_full [M, H, kv_lora+rope]
//    Also copies q_rot [M, H, rope] into trailing channels when get_group_id(0) == 0 (zero extra launch!).
//    Grid: (ceil(kv_lora / 64), ceil(M / 32), n_heads), Local: (128, 1, 1).
// ============================================================================================================
inline int8 hyx_gather_wk_col16(const global ushort* wbase, const int col, const int k0, const int kv_lora) {
    uint w[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const ushort lo = wbase[(size_t)(k0 + 2 * t) * (size_t)kv_lora + (size_t)col];
        const ushort hi = wbase[(size_t)(k0 + 2 * t + 1) * (size_t)kv_lora + (size_t)col];
        w[t] = (uint)lo | ((uint)hi << 16);
    }
    return as_int8((uint8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]));
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_mla_absorb_q_xmx_bf16(
    const global ushort* restrict q_b,
    const global ushort* restrict kv_b_weight,
    global ushort*       restrict q_full,
    const int M, const int n_heads,
    const int nope_dim, const int rope_dim,
    const int v_dim, const int kv_lora
) {
    const int n_base = (int)get_group_id(0) << 6;
    const int m_base = (int)get_group_id(1) << 5;
    const int h      = (int)get_group_id(2);
    if (n_base >= kv_lora || m_base >= M || h >= n_heads) return;

    local ushort a_slm[2][32][34];

    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int sg_n  = sg >> 1;
    const int sg_m  = sg & 1;
    const bool two_m = (M - m_base) > 16;
    const int r0    = two_m ? (sg_m << 4) : (sg_m << 3);

    const int ar = lid >> 2;
    const int ac = (lid & 3) << 3;
    const int gm = m_base + ar;

    const int qk_dim = nope_dim + rope_dim;
    const int kv_dim = kv_lora + rope_dim;
    const size_t q_row_stride = (size_t)n_heads * (size_t)qk_dim;
    const size_t y_row_stride = (size_t)n_heads * (size_t)kv_dim;
    const global ushort* q_head = q_b + (size_t)h * (size_t)qk_dim;
    const global ushort* w_head = (v_dim == 0)
        ? (kv_b_weight + (size_t)h * (size_t)kv_lora * (size_t)nope_dim)
        : (kv_b_weight + (size_t)h * (size_t)(nope_dim + v_dim) * (size_t)kv_lora);

    const int col  = n_base + (sg_n << 4) + lane;
    const int wcol = min(col, kv_lora - 1);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    int step = 0;

    for (int k0 = 0; k0 < nope_dim; k0 += 32) {
        const int bank = step & 1;
        ++step;

        if (gm < M && k0 + ac + 8 <= nope_dim) {
            const ushort8 av = vload8(0, q_head + (size_t)gm * q_row_stride + (size_t)(k0 + ac));
            a_slm[bank][ar][ac + 0] = av.s0;
            a_slm[bank][ar][ac + 1] = av.s1;
            a_slm[bank][ar][ac + 2] = av.s2;
            a_slm[bank][ar][ac + 3] = av.s3;
            a_slm[bank][ar][ac + 4] = av.s4;
            a_slm[bank][ar][ac + 5] = av.s5;
            a_slm[bank][ar][ac + 6] = av.s6;
            a_slm[bank][ar][ac + 7] = av.s7;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int kk = k0 + ac + j;
                a_slm[bank][ar][ac + j] = (gm < M && kk < nope_dim) ? q_head[(size_t)gm * q_row_stride + (size_t)kk] : (ushort)0;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        const short8 a00 = (short8)(
            (short)a_slm[bank][r0 + 0][lane], (short)a_slm[bank][r0 + 1][lane],
            (short)a_slm[bank][r0 + 2][lane], (short)a_slm[bank][r0 + 3][lane],
            (short)a_slm[bank][r0 + 4][lane], (short)a_slm[bank][r0 + 5][lane],
            (short)a_slm[bank][r0 + 6][lane], (short)a_slm[bank][r0 + 7][lane]);
        const short8 a01 = (short8)(
            (short)a_slm[bank][r0 + 0][16 + lane], (short)a_slm[bank][r0 + 1][16 + lane],
            (short)a_slm[bank][r0 + 2][16 + lane], (short)a_slm[bank][r0 + 3][16 + lane],
            (short)a_slm[bank][r0 + 4][16 + lane], (short)a_slm[bank][r0 + 5][16 + lane],
            (short)a_slm[bank][r0 + 6][16 + lane], (short)a_slm[bank][r0 + 7][16 + lane]);

        int8 w0, w1;
        if (v_dim == 0) {
            const global uint* wr_u = (const global uint*)(w_head + (size_t)wcol * (size_t)nope_dim + (size_t)k0);
            w0 = as_int8(vload8(0, wr_u));
            w1 = as_int8(vload8(0, wr_u + 8));
        } else {
            w0 = hyx_gather_wk_col16(w_head, wcol, k0, kv_lora);
            w1 = hyx_gather_wk_col16(w_head, wcol, k0 + 16, kv_lora);
        }

        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, w0, acc0);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, w1, acc0);

        if (two_m) {
            const int r1 = r0 + 8;
            const short8 a10 = (short8)(
                (short)a_slm[bank][r1 + 0][lane], (short)a_slm[bank][r1 + 1][lane],
                (short)a_slm[bank][r1 + 2][lane], (short)a_slm[bank][r1 + 3][lane],
                (short)a_slm[bank][r1 + 4][lane], (short)a_slm[bank][r1 + 5][lane],
                (short)a_slm[bank][r1 + 6][lane], (short)a_slm[bank][r1 + 7][lane]);
            const short8 a11 = (short8)(
                (short)a_slm[bank][r1 + 0][16 + lane], (short)a_slm[bank][r1 + 1][16 + lane],
                (short)a_slm[bank][r1 + 2][16 + lane], (short)a_slm[bank][r1 + 3][16 + lane],
                (short)a_slm[bank][r1 + 4][16 + lane], (short)a_slm[bank][r1 + 5][16 + lane],
                (short)a_slm[bank][r1 + 6][16 + lane], (short)a_slm[bank][r1 + 7][16 + lane]);
            acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, w0, acc1);
            acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, w1, acc1);
        }
    }

    global ushort* y_head = q_full + (size_t)h * (size_t)kv_dim;
    if (col < kv_lora) {
        const float v0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m_base + r0 + r;
            if (row < M) y_head[(size_t)row * y_row_stride + (size_t)col] = hyx_f2bf(v0[r]);
        }
        if (two_m) {
            const float v1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_base + r0 + 8 + r;
                if (row < M) y_head[(size_t)row * y_row_stride + (size_t)col] = hyx_f2bf(v1[r]);
            }
        }
    }

    // Group 0 also copies q_rot [M, H, rope_dim] -> q_full[:, h, kv_lora..kv_lora+rope_dim-1].
    if (n_base == 0) {
        for (int rc = (sg_n << 4) + lane; rc < rope_dim; rc += 64) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_base + r0 + r;
                if (row < M) {
                    y_head[(size_t)row * y_row_stride + (size_t)(kv_lora + rc)] =
                        q_head[(size_t)row * q_row_stride + (size_t)(nope_dim + rc)];
                }
            }
            if (two_m) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = m_base + r0 + 8 + r;
                    if (row < M) {
                        y_head[(size_t)row * y_row_stride + (size_t)(kv_lora + rc)] =
                            q_head[(size_t)row * q_row_stride + (size_t)(nope_dim + rc)];
                    }
                }
            }
        }
    }
}

// ============================================================================================================
// 7. XMX DPAS Absorbed V up-projection + fused sigmoid output gate:
//    out[row, h, v] = bf16(bfr(sum_c out_latent[row, h, c] * W_v[h, v, c]) * sigmoid(gate_buf[row, h, v]))
//    Grid: (ceil(v_dim / 64), ceil(M / 32), n_heads), Local: (128, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_mla_out_gate_xmx_bf16(
    const global ushort* restrict out_latent,
    const global ushort* restrict kv_b_weight,
    const global ushort* restrict gate_buf,
    global ushort*       restrict out,
    const int M, const int n_heads,
    const int nope_dim, const int v_dim, const int kv_lora
) {
    const int n_base = (int)get_group_id(0) << 6;
    const int m_base = (int)get_group_id(1) << 5;
    const int h      = (int)get_group_id(2);
    if (n_base >= v_dim || m_base >= M || h >= n_heads) return;

    local ushort a_slm[2][32][34];

    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int sg_n  = sg >> 1;
    const int sg_m  = sg & 1;
    const bool two_m = (M - m_base) > 16;
    const int r0    = two_m ? (sg_m << 4) : (sg_m << 3);

    const int ar = lid >> 2;
    const int ac = (lid & 3) << 3;
    const int gm = m_base + ar;

    const size_t lat_row_stride = (size_t)n_heads * (size_t)kv_lora;
    const size_t out_row_stride = (size_t)n_heads * (size_t)v_dim;
    const global ushort* lat_head = out_latent + (size_t)h * (size_t)kv_lora;
    const int col  = n_base + (sg_n << 4) + lane;
    const int wcol = min(col, v_dim - 1);
    const global ushort* wv_row = kv_b_weight +
        ((size_t)h * (size_t)(nope_dim + v_dim) + (size_t)(nope_dim + wcol)) * (size_t)kv_lora;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    int step = 0;

    for (int k0 = 0; k0 < kv_lora; k0 += 32) {
        const int bank = step & 1;
        ++step;

        if (gm < M && k0 + ac + 8 <= kv_lora) {
            const ushort8 av = vload8(0, lat_head + (size_t)gm * lat_row_stride + (size_t)(k0 + ac));
            a_slm[bank][ar][ac + 0] = av.s0;
            a_slm[bank][ar][ac + 1] = av.s1;
            a_slm[bank][ar][ac + 2] = av.s2;
            a_slm[bank][ar][ac + 3] = av.s3;
            a_slm[bank][ar][ac + 4] = av.s4;
            a_slm[bank][ar][ac + 5] = av.s5;
            a_slm[bank][ar][ac + 6] = av.s6;
            a_slm[bank][ar][ac + 7] = av.s7;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int kk = k0 + ac + j;
                a_slm[bank][ar][ac + j] = (gm < M && kk < kv_lora) ? lat_head[(size_t)gm * lat_row_stride + (size_t)kk] : (ushort)0;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        if (m_base + r0 < M) {
            const short8 a00 = (short8)(
                (short)a_slm[bank][r0 + 0][lane], (short)a_slm[bank][r0 + 1][lane],
                (short)a_slm[bank][r0 + 2][lane], (short)a_slm[bank][r0 + 3][lane],
                (short)a_slm[bank][r0 + 4][lane], (short)a_slm[bank][r0 + 5][lane],
                (short)a_slm[bank][r0 + 6][lane], (short)a_slm[bank][r0 + 7][lane]);
            const short8 a01 = (short8)(
                (short)a_slm[bank][r0 + 0][16 + lane], (short)a_slm[bank][r0 + 1][16 + lane],
                (short)a_slm[bank][r0 + 2][16 + lane], (short)a_slm[bank][r0 + 3][16 + lane],
                (short)a_slm[bank][r0 + 4][16 + lane], (short)a_slm[bank][r0 + 5][16 + lane],
                (short)a_slm[bank][r0 + 6][16 + lane], (short)a_slm[bank][r0 + 7][16 + lane]);

            const global uint4* wp = (const global uint4*)(wv_row + k0);
            const int8 w0 = as_int8((uint8)(wp[0], wp[1]));
            const int8 w1 = as_int8((uint8)(wp[2], wp[3]));

            acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, w0, acc0);
            acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, w1, acc0);

            if (two_m) {
                const int r1 = r0 + 8;
                const short8 a10 = (short8)(
                    (short)a_slm[bank][r1 + 0][lane], (short)a_slm[bank][r1 + 1][lane],
                    (short)a_slm[bank][r1 + 2][lane], (short)a_slm[bank][r1 + 3][lane],
                    (short)a_slm[bank][r1 + 4][lane], (short)a_slm[bank][r1 + 5][lane],
                    (short)a_slm[bank][r1 + 6][lane], (short)a_slm[bank][r1 + 7][lane]);
                const short8 a11 = (short8)(
                    (short)a_slm[bank][r1 + 0][16 + lane], (short)a_slm[bank][r1 + 1][16 + lane],
                    (short)a_slm[bank][r1 + 2][16 + lane], (short)a_slm[bank][r1 + 3][16 + lane],
                    (short)a_slm[bank][r1 + 4][16 + lane], (short)a_slm[bank][r1 + 5][16 + lane],
                    (short)a_slm[bank][r1 + 6][16 + lane], (short)a_slm[bank][r1 + 7][16 + lane]);
                acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, w0, acc1);
                acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, w1, acc1);
            }
        }
    }

    if (col < v_dim) {
        const global ushort* g_head = gate_buf + (size_t)h * (size_t)v_dim;
        global ushort*       y_head = out + (size_t)h * (size_t)v_dim;
        const float v0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m_base + r0 + r;
            if (row < M) {
                const size_t idx = (size_t)row * out_row_stride + (size_t)col;
                const float g = hyx_sigmoid(hyx_bf2f(g_head[idx]));
                y_head[idx] = hyx_f2bf(hyx_bfr(v0[r]) * g);
            }
        }
        if (two_m) {
            const float v1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_base + r0 + 8 + r;
                if (row < M) {
                    const size_t idx = (size_t)row * out_row_stride + (size_t)col;
                    const float g = hyx_sigmoid(hyx_bf2f(g_head[idx]));
                    y_head[idx] = hyx_f2bf(hyx_bfr(v1[r]) * g);
                }
            }
        }
    }
}

// ============================================================================================================
// 8. 8-Head Cooperative SLM + XMX DPAS Absorbed MLA Prefill Attention with Learnable Sink.
//    Each WG (128 WI = 8 SGs) processes 8 Q-heads for 1 query row simultaneously, sharing 1x KV cache read
//    across all 8 heads (8x less KV bandwidth, 8x fewer barriers, XMX DPAS for both QK^T and PV!).
//    Supports SWA ring buffer (ring_cap > 0), DSA dense (use_indices == 0, ring_cap == 0), and DSA sparse (use_indices != 0).
//    Requires kv_lora <= 512, kv_lora + rope_dim <= 576, both multiples of 16.
//    Grid: (ceil(n_heads / 8), M, 1), Local: (128, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_mla_attn_prefill_bf16(
    const global ushort* restrict q_full,
    const global ushort* restrict kv_cache,
    const global float*  restrict sinks,
    const global int*    restrict idx_table,
    const global int*    restrict idx_lens,
    global ushort*       restrict out_latent,
    const int start_pos, const int M, const int n_heads,
    const int kv_lora, const int rope_dim,
    const int ring_cap, const int window,
    const int use_indices, const int idx_width,
    const float scale
) {
    const int h0   = (int)get_group_id(0) << 3;
    const int row  = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (h0 >= n_heads || row >= M) return;

    const int kv_dim = kv_lora + rope_dim;
    const int kv_pairs = kv_dim >> 1;  // 288 for 576
    const int pos = start_pos + row;

    // 9 KiB Q tile + 19.1 KiB packed K/V tile (zero bank conflicts) + 4 KiB score reduction = 32.1 KiB SLM.
    local ushort q_slm[8][576];
    local uint   kv_slm[288][17];
    local float  s_slm[8][8][16];

    // Cooperative load of 8 Q-heads [8, kv_dim] into SLM.
    const global ushort* q_row = q_full + (size_t)row * (size_t)n_heads * (size_t)kv_dim;
    for (int r = 0; r < 8; ++r) {
        const int h = h0 + r;
        if (h < n_heads) {
            const global ushort* qh = q_row + (size_t)h * (size_t)kv_dim;
            for (int d = lid; d < kv_dim; d += 128) q_slm[r][d] = qh[d];
        } else {
            for (int d = lid; d < kv_dim; d += 128) q_slm[r][d] = (ushort)0;
        }
    }

    int n_keys = 0;
    int key_start = 0;
    if (use_indices) {
        n_keys = idx_lens[row];
    } else if (ring_cap > 0) {
        key_start = (pos + 1 > window) ? (pos + 1 - window) : 0;
        n_keys = pos - key_start + 1;
    } else {
        key_start = 0;
        n_keys = pos + 1;
    }

    // Online softmax state for the 8 heads, initialized with learnable sink logits.
    float max_l[8];
    float sum_e[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        max_l[r] = (h0 + r < n_heads) ? sinks[h0 + r] : -1e30f;
        sum_e[r] = 1.0f;
    }

    // Each SG owns 64 output cols of kv_lora=512 (4 x 16-col DPAS accumulators for all 8 heads).
    float8 o0 = (float8)(0.0f);
    float8 o1 = (float8)(0.0f);
    float8 o2 = (float8)(0.0f);
    float8 o3 = (float8)(0.0f);

    const global int* row_idx = use_indices ? (idx_table + (size_t)row * (size_t)idx_width) : 0;

    for (int k_tile = 0; k_tile < n_keys; k_tile += 16) {
        // 1. Cooperative load of 16 KV rows -> kv_slm[pair][key] (2xBF16 packed per uint32).
        //    8 SGs x 2 keys/SG = 16 keys; each lane loads kv_pairs/16 uints per key (coalesced 64B bursts).
        for (int kt = 0; kt < 2; ++kt) {
            const int key_local = sg * 2 + kt;
            const int k_idx = k_tile + key_local;
            int slot = -1;
            if (k_idx < n_keys) {
                if (use_indices) slot = row_idx[k_idx];
                else if (ring_cap > 0) slot = (key_start + k_idx) % ring_cap;
                else slot = key_start + k_idx;
            }
            if (slot >= 0) {
                const global uint* kr = (const global uint*)(kv_cache + (size_t)slot * (size_t)kv_dim);
                for (int p = lane; p < kv_pairs; p += HYX_SG) {
                    kv_slm[p][key_local] = kr[p];
                }
            } else {
                for (int p = lane; p < kv_pairs; p += HYX_SG) {
                    kv_slm[p][key_local] = 0u;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. XMX DPAS QK^T: 8 SGs split K-dimension in 16-elem chunks -> partial float8 [8 heads, 16 keys].
        float8 qk = (float8)(0.0f);
        for (int k0 = sg * 16; k0 < kv_dim; k0 += 128) {
            const short8 qa = (short8)(
                (short)q_slm[0][k0 + lane], (short)q_slm[1][k0 + lane],
                (short)q_slm[2][k0 + lane], (short)q_slm[3][k0 + lane],
                (short)q_slm[4][k0 + lane], (short)q_slm[5][k0 + lane],
                (short)q_slm[6][k0 + lane], (short)q_slm[7][k0 + lane]);
            const int p0 = k0 >> 1;
            const int8 kb = (int8)(
                (int)kv_slm[p0 + 0][lane], (int)kv_slm[p0 + 1][lane],
                (int)kv_slm[p0 + 2][lane], (int)kv_slm[p0 + 3][lane],
                (int)kv_slm[p0 + 4][lane], (int)kv_slm[p0 + 5][lane],
                (int)kv_slm[p0 + 6][lane], (int)kv_slm[p0 + 7][lane]);
            qk = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, kb, qk);
        }
        s_slm[sg][0][lane] = qk.s0;
        s_slm[sg][1][lane] = qk.s1;
        s_slm[sg][2][lane] = qk.s2;
        s_slm[sg][3][lane] = qk.s3;
        s_slm[sg][4][lane] = qk.s4;
        s_slm[sg][5][lane] = qk.s5;
        s_slm[sg][6][lane] = qk.s6;
        s_slm[sg][7][lane] = qk.s7;
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Online softmax across the 16 keys (each lane holds 1 key for all 8 heads) + pack P [8, 16] BF16.
        const int k_lane = k_tile + lane;
        bool valid_key = (k_lane < n_keys);
        if (valid_key && use_indices) valid_key = (row_idx[k_lane] >= 0);

        ushort p_bf[8];
        float  alpha_v[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float l = s_slm[0][r][lane] + s_slm[1][r][lane] + s_slm[2][r][lane] + s_slm[3][r][lane]
                    + s_slm[4][r][lane] + s_slm[5][r][lane] + s_slm[6][r][lane] + s_slm[7][r][lane];
            l = valid_key ? (l * scale) : -1e30f;
            const float tile_max = sub_group_reduce_max(l);
            const float new_max = fmax(max_l[r], tile_max);
            const float alpha = exp(max_l[r] - new_max);
            const float w = valid_key ? exp(l - new_max) : 0.0f;
            const float tile_sum = sub_group_reduce_add(w);
            sum_e[r] = sum_e[r] * alpha + tile_sum;
            max_l[r] = new_max;
            alpha_v[r] = alpha;
            p_bf[r] = hyx_f2bf(w);
        }

        const float8 av = (float8)(alpha_v[0], alpha_v[1], alpha_v[2], alpha_v[3],
                                   alpha_v[4], alpha_v[5], alpha_v[6], alpha_v[7]);
        o0 *= av;
        o1 *= av;
        o2 *= av;
        o3 *= av;

        const short8 pa = (short8)((short)p_bf[0], (short)p_bf[1], (short)p_bf[2], (short)p_bf[3],
                                   (short)p_bf[4], (short)p_bf[5], (short)p_bf[6], (short)p_bf[7]);

        // 4. XMX DPAS P @ V: this SG computes 4 x 16 = 64 output cols of kv_lora from kv_slm.
        const int c_base = sg * 64;
        const int half_lane = lane >> 1;
        const int odd_lane  = lane & 1;

        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int c0 = c_base + blk * 16;
            if (c0 < kv_lora) {
                const int pr = (c0 >> 1) + half_lane;
                uint vb[8];
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const uint u0 = kv_slm[pr][2 * t + 0];
                    const uint u1 = kv_slm[pr][2 * t + 1];
                    const uint v0 = odd_lane ? (u0 >> 16) : (u0 & 0xFFFFu);
                    const uint v1 = odd_lane ? (u1 >> 16) : (u1 & 0xFFFFu);
                    vb[t] = v0 | (v1 << 16);
                }
                const int8 vmat = as_int8((uint8)(vb[0], vb[1], vb[2], vb[3], vb[4], vb[5], vb[6], vb[7]));
                if (blk == 0)      o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pa, vmat, o0);
                else if (blk == 1) o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pa, vmat, o1);
                else if (blk == 2) o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pa, vmat, o2);
                else               o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pa, vmat, o3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 5. Normalize by 1/sum_e and write out_latent [M, n_heads, kv_lora].
    float inv_s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) inv_s[r] = 1.0f / sum_e[r];

    const int c_base = sg * 64;
    global ushort* y_row = out_latent + (size_t)row * (size_t)n_heads * (size_t)kv_lora;
    const float a0[8] = {o0.s0, o0.s1, o0.s2, o0.s3, o0.s4, o0.s5, o0.s6, o0.s7};
    const float a1[8] = {o1.s0, o1.s1, o1.s2, o1.s3, o1.s4, o1.s5, o1.s6, o1.s7};
    const float a2[8] = {o2.s0, o2.s1, o2.s2, o2.s3, o2.s4, o2.s5, o2.s6, o2.s7};
    const float a3[8] = {o3.s0, o3.s1, o3.s2, o3.s3, o3.s4, o3.s5, o3.s6, o3.s7};

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int h = h0 + r;
        if (h < n_heads) {
            global ushort* yh = y_row + (size_t)h * (size_t)kv_lora;
            const float is = inv_s[r];
            if (c_base + 0  + lane < kv_lora) yh[c_base + 0  + lane] = hyx_f2bf(a0[r] * is);
            if (c_base + 16 + lane < kv_lora) yh[c_base + 16 + lane] = hyx_f2bf(a1[r] * is);
            if (c_base + 32 + lane < kv_lora) yh[c_base + 32 + lane] = hyx_f2bf(a2[r] * is);
            if (c_base + 48 + lane < kv_lora) yh[c_base + 48 + lane] = hyx_f2bf(a3[r] * is);
        }
    }
}

// ============================================================================================================
// 9. 32M x 64N 2D-Swizzled Xe2 XMX DPAS BF16 MoE Router Logits + Sigmoid + e_bias (Prefill, 256-GRF).
//    Double-buffered a_slm[2][32][34] (4.25 KiB SLM), FP32 accumulation over H step 32, fused sigmoid + bias.
//    Grid: (ceil(E / 64), ceil(M / 32), 1), Local: (128, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_router_logits_xmx_prefill_f32(
    const global ushort* restrict x,
    const global ushort* restrict w,
    const global float*  restrict e_bias,
    global float*        restrict probs_out,
    global float*        restrict scores_out,
    const int M, const int H, const int E
) {
    const int num_pid_n = (E + 63) >> 6;
    const int num_pid_m = (M + 31) >> 5;
    const int pid = (int)get_group_id(0) + (int)get_group_id(1) * num_pid_n;
    const int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;
    const int n_base = pid_n << 6;
    const int m_base = pid_m << 5;
    if (n_base >= E || m_base >= M) return;

    local ushort a_slm[2][32][34];

    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int sg_n  = sg >> 1;
    const int sg_m  = sg & 1;
    const bool two_m = (M - m_base) > 16;
    const int r0    = two_m ? (sg_m << 4) : (sg_m << 3);

    const int ar = lid >> 2;
    const int ac = (lid & 3) << 3;
    const int gm = m_base + ar;

    const int col  = n_base + (sg_n << 4) + lane;
    const int wcol = min(col, E - 1);
    const global ushort* w_row = w + (size_t)wcol * (size_t)H;
    const bool aligned_w = ((((ulong)w | (ulong)(H << 1)) & 15ul) == 0ul);

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    int step = 0;

    for (int k0 = 0; k0 < H; k0 += 32) {
        const int bank = step & 1;
        ++step;

        if (gm < M && k0 + ac + 8 <= H) {
            const ushort8 av = vload8(0, x + (size_t)gm * (size_t)H + (size_t)(k0 + ac));
            a_slm[bank][ar][ac + 0] = av.s0;
            a_slm[bank][ar][ac + 1] = av.s1;
            a_slm[bank][ar][ac + 2] = av.s2;
            a_slm[bank][ar][ac + 3] = av.s3;
            a_slm[bank][ar][ac + 4] = av.s4;
            a_slm[bank][ar][ac + 5] = av.s5;
            a_slm[bank][ar][ac + 6] = av.s6;
            a_slm[bank][ar][ac + 7] = av.s7;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int kk = k0 + ac + j;
                a_slm[bank][ar][ac + j] = (gm < M && kk < H) ? x[(size_t)gm * (size_t)H + (size_t)kk] : (ushort)0;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        if (m_base + r0 < M) {
            const short8 a00 = (short8)(
                (short)a_slm[bank][r0 + 0][lane], (short)a_slm[bank][r0 + 1][lane],
                (short)a_slm[bank][r0 + 2][lane], (short)a_slm[bank][r0 + 3][lane],
                (short)a_slm[bank][r0 + 4][lane], (short)a_slm[bank][r0 + 5][lane],
                (short)a_slm[bank][r0 + 6][lane], (short)a_slm[bank][r0 + 7][lane]);
            const short8 a01 = (short8)(
                (short)a_slm[bank][r0 + 0][16 + lane], (short)a_slm[bank][r0 + 1][16 + lane],
                (short)a_slm[bank][r0 + 2][16 + lane], (short)a_slm[bank][r0 + 3][16 + lane],
                (short)a_slm[bank][r0 + 4][16 + lane], (short)a_slm[bank][r0 + 5][16 + lane],
                (short)a_slm[bank][r0 + 6][16 + lane], (short)a_slm[bank][r0 + 7][16 + lane]);

            int8 w0, w1;
            if (aligned_w && k0 + 32 <= H) {
                const global uint4* wp = (const global uint4*)(w_row + k0);
                w0 = as_int8((uint8)(wp[0], wp[1]));
                w1 = as_int8((uint8)(wp[2], wp[3]));
            } else {
                uint bp[16];
                #pragma unroll
                for (int p = 0; p < 16; ++p) {
                    const int kk = k0 + (p << 1);
                    const uint lo = (kk < H) ? (uint)w_row[kk] : 0u;
                    const uint hi = (kk + 1 < H) ? (uint)w_row[kk + 1] : 0u;
                    bp[p] = lo | (hi << 16);
                }
                w0 = as_int8((uint8)(bp[0], bp[1], bp[2], bp[3], bp[4], bp[5], bp[6], bp[7]));
                w1 = as_int8((uint8)(bp[8], bp[9], bp[10], bp[11], bp[12], bp[13], bp[14], bp[15]));
            }

            acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, w0, acc0);
            acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, w1, acc0);

            if (two_m && m_base + r0 + 8 < M) {
                const int r1 = r0 + 8;
                const short8 a10 = (short8)(
                    (short)a_slm[bank][r1 + 0][lane], (short)a_slm[bank][r1 + 1][lane],
                    (short)a_slm[bank][r1 + 2][lane], (short)a_slm[bank][r1 + 3][lane],
                    (short)a_slm[bank][r1 + 4][lane], (short)a_slm[bank][r1 + 5][lane],
                    (short)a_slm[bank][r1 + 6][lane], (short)a_slm[bank][r1 + 7][lane]);
                const short8 a11 = (short8)(
                    (short)a_slm[bank][r1 + 0][16 + lane], (short)a_slm[bank][r1 + 1][16 + lane],
                    (short)a_slm[bank][r1 + 2][16 + lane], (short)a_slm[bank][r1 + 3][16 + lane],
                    (short)a_slm[bank][r1 + 4][16 + lane], (short)a_slm[bank][r1 + 5][16 + lane],
                    (short)a_slm[bank][r1 + 6][16 + lane], (short)a_slm[bank][r1 + 7][16 + lane]);
                acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, w0, acc1);
                acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, w1, acc1);
            }
        }
    }

    if (col < E) {
        const float eb = e_bias[col];
        const float v0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m_base + r0 + r;
            if (row < M) {
                const float p = hyx_sigmoid(v0[r]);
                const size_t idx = (size_t)row * (size_t)E + (size_t)col;
                probs_out[idx] = p;
                scores_out[idx] = p + eb;
            }
        }
        if (two_m) {
            const float v1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_base + r0 + 8 + r;
                if (row < M) {
                    const float p = hyx_sigmoid(v1[r]);
                    const size_t idx = (size_t)row * (size_t)E + (size_t)col;
                    probs_out[idx] = p;
                    scores_out[idx] = p + eb;
                }
            }
        }
    }
}

// ============================================================================================================
// 10. 16-Query x 128-Group Xe2 XMX DPAS Compressed Indexer Scorer (Prefill, 256-GRF, 8.4 KiB SLM).
//     Drop-in replacement for hy41_idx_score_groups_f32:
//       scores_out[row, g] = sum_h (head_w[row, h] * rsqrt(n_heads * head_dim)) * relu(q[row, h] . gk[g])
//     for g < (start_pos + row) / kpool, else -1e30f.
//     Loads each lane's group_keys[g, 0..127] ONCE into registers (16x less group_keys bandwidth + XMX DPAS).
//     Grid: (ceil(n_groups / 128), ceil(M / 16), 1), Local: (128, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_idx_score_groups_xmx_f32(
    const global ushort* restrict q_idx,
    const global ushort* restrict head_w,
    const global ushort* restrict group_keys,
    global float*        restrict scores_out,
    const int start_pos, const int M,
    const int n_groups, const int kpool,
    const int n_heads, const int head_dim
) {
    local ushort q_slm[2][16][130];
    local float  hw_slm[2][16];

    const int g_base = (int)get_group_id(0) << 7;
    const int m_base = (int)get_group_id(1) << 4;
    const int lid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nm     = min(16, M - m_base);
    if (g_base >= n_groups || nm <= 0) return;

    const int g0 = g_base + (sg << 4);
    const int g  = g0 + lane;
    const int max_own_group = (start_pos + m_base + nm - 1) / kpool;

    // Causal early-out: entire 128-group tile is at or beyond the latest query's own group.
    if (g_base >= max_own_group) {
        if (g < n_groups) {
            for (int r = 0; r < nm; ++r) {
                scores_out[(size_t)(m_base + r) * (size_t)n_groups + (size_t)g] = -1e30f;
            }
        }
        return;
    }

    const float wscale = rsqrt((float)n_heads * (float)head_dim);

    if (head_dim == 128) {
        const bool sg_active = (g0 < n_groups) && (g0 < max_own_group);
        const bool g_active  = (g < n_groups) && (g < max_own_group);

        // Load this lane's group_keys[g, 0..127] ONCE into 8x int8 (64 DWORDs = 64 GRFs).
        int8 gk0 = (int8)(0), gk1 = (int8)(0), gk2 = (int8)(0), gk3 = (int8)(0);
        int8 gk4 = (int8)(0), gk5 = (int8)(0), gk6 = (int8)(0), gk7 = (int8)(0);
        if (g_active) {
            const global uint* gku = (const global uint*)(group_keys + (size_t)g * (size_t)128);
            gk0 = as_int8(vload8(0, gku));
            gk1 = as_int8(vload8(1, gku));
            gk2 = as_int8(vload8(2, gku));
            gk3 = as_int8(vload8(3, gku));
            gk4 = as_int8(vload8(4, gku));
            gk5 = as_int8(vload8(5, gku));
            gk6 = as_int8(vload8(6, gku));
            gk7 = as_int8(vload8(7, gku));
        }

        const int qr = lid >> 3;         // 0..15 row within tile
        const int qc = (lid & 7) << 4;   // 0, 16, ..., 112 (16 ushorts/WI)

        float8 tot0 = (float8)(0.0f);
        float8 tot1 = (float8)(0.0f);

        for (int h = 0; h < n_heads; ++h) {
            const int bank = h & 1;
            if (lid < 16) {
                hw_slm[bank][lid] = (lid < nm)
                    ? (hyx_bf2f(head_w[(size_t)(m_base + lid) * (size_t)n_heads + (size_t)h]) * wscale)
                    : 0.0f;
            }
            if (qr < nm) {
                const global ushort* qh = q_idx + ((size_t)(m_base + qr) * (size_t)n_heads + (size_t)h) * (size_t)128 + (size_t)qc;
                const ushort8 v0 = vload8(0, qh);
                const ushort8 v1 = vload8(1, qh);
                q_slm[bank][qr][qc + 0]  = v0.s0; q_slm[bank][qr][qc + 1]  = v0.s1;
                q_slm[bank][qr][qc + 2]  = v0.s2; q_slm[bank][qr][qc + 3]  = v0.s3;
                q_slm[bank][qr][qc + 4]  = v0.s4; q_slm[bank][qr][qc + 5]  = v0.s5;
                q_slm[bank][qr][qc + 6]  = v0.s6; q_slm[bank][qr][qc + 7]  = v0.s7;
                q_slm[bank][qr][qc + 8]  = v1.s0; q_slm[bank][qr][qc + 9]  = v1.s1;
                q_slm[bank][qr][qc + 10] = v1.s2; q_slm[bank][qr][qc + 11] = v1.s3;
                q_slm[bank][qr][qc + 12] = v1.s4; q_slm[bank][qr][qc + 13] = v1.s5;
                q_slm[bank][qr][qc + 14] = v1.s6; q_slm[bank][qr][qc + 15] = v1.s7;
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) q_slm[bank][qr][qc + j] = (ushort)0;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (sg_active) {
                float8 dot0 = (float8)(0.0f);
                #define HYX_IDX_DPAS(D0, GKV, RBASE, ACC) { \
                    const int dcol = (D0) + lane; \
                    const short8 qa = (short8)( \
                        (short)q_slm[bank][(RBASE) + 0][dcol], (short)q_slm[bank][(RBASE) + 1][dcol], \
                        (short)q_slm[bank][(RBASE) + 2][dcol], (short)q_slm[bank][(RBASE) + 3][dcol], \
                        (short)q_slm[bank][(RBASE) + 4][dcol], (short)q_slm[bank][(RBASE) + 5][dcol], \
                        (short)q_slm[bank][(RBASE) + 6][dcol], (short)q_slm[bank][(RBASE) + 7][dcol]); \
                    (ACC) = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, (GKV), (ACC)); \
                }
                HYX_IDX_DPAS(0,   gk0, 0, dot0);
                HYX_IDX_DPAS(16,  gk1, 0, dot0);
                HYX_IDX_DPAS(32,  gk2, 0, dot0);
                HYX_IDX_DPAS(48,  gk3, 0, dot0);
                HYX_IDX_DPAS(64,  gk4, 0, dot0);
                HYX_IDX_DPAS(80,  gk5, 0, dot0);
                HYX_IDX_DPAS(96,  gk6, 0, dot0);
                HYX_IDX_DPAS(112, gk7, 0, dot0);

                const float8 hw0 = (float8)(
                    hw_slm[bank][0], hw_slm[bank][1], hw_slm[bank][2], hw_slm[bank][3],
                    hw_slm[bank][4], hw_slm[bank][5], hw_slm[bank][6], hw_slm[bank][7]);
                tot0 = fma(fmax(dot0, (float8)(0.0f)), hw0, tot0);

                if (nm > 8) {
                    float8 dot1 = (float8)(0.0f);
                    HYX_IDX_DPAS(0,   gk0, 8, dot1);
                    HYX_IDX_DPAS(16,  gk1, 8, dot1);
                    HYX_IDX_DPAS(32,  gk2, 8, dot1);
                    HYX_IDX_DPAS(48,  gk3, 8, dot1);
                    HYX_IDX_DPAS(64,  gk4, 8, dot1);
                    HYX_IDX_DPAS(80,  gk5, 8, dot1);
                    HYX_IDX_DPAS(96,  gk6, 8, dot1);
                    HYX_IDX_DPAS(112, gk7, 8, dot1);

                    const float8 hw1 = (float8)(
                        hw_slm[bank][8],  hw_slm[bank][9],  hw_slm[bank][10], hw_slm[bank][11],
                        hw_slm[bank][12], hw_slm[bank][13], hw_slm[bank][14], hw_slm[bank][15]);
                    tot1 = fma(fmax(dot1, (float8)(0.0f)), hw1, tot1);
                }
                #undef HYX_IDX_DPAS
            }
        }

        if (g < n_groups) {
            const float t0[8] = {tot0.s0, tot0.s1, tot0.s2, tot0.s3, tot0.s4, tot0.s5, tot0.s6, tot0.s7};
            const int n0 = min(8, nm);
            for (int r = 0; r < n0; ++r) {
                const int row = m_base + r;
                const int own_group = (start_pos + row) / kpool;
                scores_out[(size_t)row * (size_t)n_groups + (size_t)g] = (g < own_group) ? t0[r] : -1e30f;
            }
            if (nm > 8) {
                const float t1[8] = {tot1.s0, tot1.s1, tot1.s2, tot1.s3, tot1.s4, tot1.s5, tot1.s6, tot1.s7};
                for (int r = 8; r < nm; ++r) {
                    const int row = m_base + r;
                    const int own_group = (start_pos + row) / kpool;
                    scores_out[(size_t)row * (size_t)n_groups + (size_t)g] = (g < own_group) ? t1[r - 8] : -1e30f;
                }
            }
        }
    } else {
        // Generic head_dim fallback (exact parity with hy41_idx_score_groups_f32).
        if (g < n_groups) {
            const global ushort* gk = group_keys + (size_t)g * (size_t)head_dim;
            for (int r = 0; r < nm; ++r) {
                const int row = m_base + r;
                const int own_group = (start_pos + row) / kpool;
                if (g >= own_group) {
                    scores_out[(size_t)row * (size_t)n_groups + (size_t)g] = -1e30f;
                    continue;
                }
                const global ushort* hw = head_w + (size_t)row * (size_t)n_heads;
                float total = 0.0f;
                for (int h = 0; h < n_heads; ++h) {
                    const global ushort* qh = q_idx + ((size_t)row * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        dot = fma(hyx_bf2f(qh[d]), hyx_bf2f(gk[d]), dot);
                    }
                    if (dot > 0.0f) {
                        total = fma(hyx_bf2f(hw[h]) * wscale, dot, total);
                    }
                }
                scores_out[(size_t)row * (size_t)n_groups + (size_t)g] = total;
            }
        }
    }
}

// ============================================================================================================
// 11. Multi-Q (Br=4) x 8-Head Shared-KV Xe2 XMX DPAS MLA Prefill Attention for SWA & Dense (!use_indices).
//     16 SGs = 4 Q-rows x 4 dim-slices (128 output cols/SG, Q resident in GRF -> 0 B Q SLM!).
//     Shares ONE Bk=32 cooperative KV load (kv_slm[288][33] = 37.1 KiB + s_slm = 16 KiB -> 53.1 KiB SLM,
//     2 WGs/XeCore = 100% 256-GRF occupancy!) across 4 Q-rows x 8 heads -> 4x less KV BW & 2x fewer barriers.
//     Requires kv_lora <= 512, kv_lora + rope_dim <= 576, both multiples of 16.
//     Grid: (ceil(n_heads / 8), ceil(M / 4), 1), Local: (256, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_mla_attn_prefill_swa_m4_bf16(
    const global ushort* restrict q_full,
    const global ushort* restrict kv_cache,
    const global float*  restrict sinks,
    const global int*    restrict idx_table,
    const global int*    restrict idx_lens,
    global ushort*       restrict out_latent,
    const int start_pos, const int M, const int n_heads,
    const int kv_lora, const int rope_dim,
    const int ring_cap, const int window,
    const int use_indices, const int idx_width,
    const float scale
) {
    (void)idx_table;
    (void)idx_lens;
    (void)use_indices;
    (void)idx_width;

    const int h0   = (int)get_group_id(0) << 3;
    const int row0 = (int)get_group_id(1) << 2;
    const int sg   = (int)get_sub_group_id();        // 0..15
    const int lane = (int)get_sub_group_local_id();  // 0..15
    if (h0 >= n_heads || row0 >= M) return;

    const int q_sg    = sg >> 2;  // 0..3: Q row within tile
    const int d_slice = sg & 3;   // 0..3: dim slice (144 QK dims, 128 V cols)
    const int row     = row0 + q_sg;
    const bool row_valid = (row < M);
    const int last_valid_row = min(M - 1, row0 + 3);

    const int kv_dim   = kv_lora + rope_dim;
    const int kv_pairs = kv_dim >> 1;
    const float LOG2E  = 1.4426950408889634f;

    // 37.1 KiB packed KV tile (zero bank conflicts) + 16 KiB QK^T score reduction = 53.1 KiB SLM (2 WGs/XeCore).
    local uint  kv_slm[288][33];
    local float s_slm[4][4][8][32];

    // Load this SG's 8 Q-heads x 9 chunks (144 dims) directly into GRF (0 B Q SLM!).
    short8 q_reg[9];
    #pragma unroll
    for (int ci = 0; ci < 9; ++ci) q_reg[ci] = (short8)(0);
    if (row_valid) {
        const global ushort* q_row = q_full + (size_t)row * (size_t)n_heads * (size_t)kv_dim;
        #pragma unroll
        for (int ci = 0; ci < 9; ++ci) {
            const int k0 = ((ci << 2) + d_slice) << 4;
            if (k0 < kv_dim) {
                ushort qa[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int h = h0 + r;
                    qa[r] = (h < n_heads) ? q_row[(size_t)h * (size_t)kv_dim + (size_t)(k0 + lane)] : (ushort)0;
                }
                q_reg[ci] = as_short8(vload8(0, qa));
            }
        }
    }

    // Union key range [k_min .. k_max] across valid rows in [row0 .. last_valid_row].
    const int k_min = (ring_cap > 0) ? max(0, (start_pos + row0) + 1 - window) : 0;
    const int k_max = start_pos + last_valid_row;
    const int my_k_start = (ring_cap > 0) ? max(0, (start_pos + row) + 1 - window) : 0;
    const int my_k_end   = start_pos + row;

    // Online softmax state initialized with exact learnable sink logits.
    float max_l[8];
    float sum_e[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        max_l[r] = (h0 + r < n_heads) ? sinks[h0 + r] : -1e30f;
        sum_e[r] = 1.0f;
    }

    // 8 x 16 = 128 output cols of kv_lora per SG.
    float8 o_acc[8];
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) o_acc[blk] = (float8)(0.0f);

    const int c_base    = d_slice << 7;
    const int half_lane = lane >> 1;
    const int odd_lane  = lane & 1;

    for (int k_base = k_min; k_base <= k_max; k_base += 32) {
        // 1. Cooperative load of 32 KV rows: 16 SGs x 2 keys/SG, coalesced 64B bursts, 0 bank conflicts.
        for (int kt = 0; kt < 2; ++kt) {
            const int key_local = (sg << 1) + kt;
            const int k_abs = k_base + key_local;
            if (k_abs <= k_max) {
                const int slot = (ring_cap > 0) ? (k_abs % ring_cap) : k_abs;
                const global uint* kr = (const global uint*)(kv_cache + (size_t)slot * (size_t)kv_dim);
                for (int p = lane; p < kv_pairs; p += HYX_SG) {
                    kv_slm[p][key_local] = kr[p];
                }
            } else {
                for (int p = lane; p < kv_pairs; p += HYX_SG) {
                    kv_slm[p][key_local] = 0u;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const bool tile_active = row_valid && (k_base <= my_k_end) && (k_base + 31 >= my_k_start);

        // 2. XMX DPAS QK^T: 4 dim-slices compute partial float8 [8 heads, 32 keys].
        if (tile_active) {
            float8 qk0 = (float8)(0.0f);
            float8 qk1 = (float8)(0.0f);
            #pragma unroll
            for (int ci = 0; ci < 9; ++ci) {
                const int k0 = ((ci << 2) + d_slice) << 4;
                if (k0 < kv_dim) {
                    const int p0 = k0 >> 1;
                    const int8 kb0 = (int8)(
                        (int)kv_slm[p0 + 0][lane], (int)kv_slm[p0 + 1][lane],
                        (int)kv_slm[p0 + 2][lane], (int)kv_slm[p0 + 3][lane],
                        (int)kv_slm[p0 + 4][lane], (int)kv_slm[p0 + 5][lane],
                        (int)kv_slm[p0 + 6][lane], (int)kv_slm[p0 + 7][lane]);
                    qk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[ci], kb0, qk0);
                    const int8 kb1 = (int8)(
                        (int)kv_slm[p0 + 0][16 + lane], (int)kv_slm[p0 + 1][16 + lane],
                        (int)kv_slm[p0 + 2][16 + lane], (int)kv_slm[p0 + 3][16 + lane],
                        (int)kv_slm[p0 + 4][16 + lane], (int)kv_slm[p0 + 5][16 + lane],
                        (int)kv_slm[p0 + 6][16 + lane], (int)kv_slm[p0 + 7][16 + lane]);
                    qk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[ci], kb1, qk1);
                }
            }
            s_slm[q_sg][d_slice][0][lane] = qk0.s0; s_slm[q_sg][d_slice][0][16 + lane] = qk1.s0;
            s_slm[q_sg][d_slice][1][lane] = qk0.s1; s_slm[q_sg][d_slice][1][16 + lane] = qk1.s1;
            s_slm[q_sg][d_slice][2][lane] = qk0.s2; s_slm[q_sg][d_slice][2][16 + lane] = qk1.s2;
            s_slm[q_sg][d_slice][3][lane] = qk0.s3; s_slm[q_sg][d_slice][3][16 + lane] = qk1.s3;
            s_slm[q_sg][d_slice][4][lane] = qk0.s4; s_slm[q_sg][d_slice][4][16 + lane] = qk1.s4;
            s_slm[q_sg][d_slice][5][lane] = qk0.s5; s_slm[q_sg][d_slice][5][16 + lane] = qk1.s5;
            s_slm[q_sg][d_slice][6][lane] = qk0.s6; s_slm[q_sg][d_slice][6][16 + lane] = qk1.s6;
            s_slm[q_sg][d_slice][7][lane] = qk0.s7; s_slm[q_sg][d_slice][7][16 + lane] = qk1.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Unified 32-key online softmax + XMX DPAS P @ V (single rescale per 32 keys!).
        if (tile_active) {
            const int ka0 = k_base + lane;
            const int ka1 = k_base + 16 + lane;
            const bool valid0 = (ka0 >= my_k_start) && (ka0 <= my_k_end);
            const bool valid1 = (ka1 >= my_k_start) && (ka1 <= my_k_end);

            ushort p0_bf[8], p1_bf[8];
            float  alpha_v[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float l0 = (s_slm[q_sg][0][r][lane] + s_slm[q_sg][1][r][lane])
                         + (s_slm[q_sg][2][r][lane] + s_slm[q_sg][3][r][lane]);
                float l1 = (s_slm[q_sg][0][r][16 + lane] + s_slm[q_sg][1][r][16 + lane])
                         + (s_slm[q_sg][2][r][16 + lane] + s_slm[q_sg][3][r][16 + lane]);
                l0 = valid0 ? (l0 * scale) : -1e30f;
                l1 = valid1 ? (l1 * scale) : -1e30f;
                const float tile_max = sub_group_reduce_max(fmax(l0, l1));
                const float new_max  = fmax(max_l[r], tile_max);
                const float alpha    = native_exp2((max_l[r] - new_max) * LOG2E);
                const float w0 = valid0 ? native_exp2((l0 - new_max) * LOG2E) : 0.0f;
                const float w1 = valid1 ? native_exp2((l1 - new_max) * LOG2E) : 0.0f;
                sum_e[r] = sum_e[r] * alpha + sub_group_reduce_add(w0 + w1);
                max_l[r] = new_max;
                alpha_v[r] = alpha;
                p0_bf[r] = hyx_f2bf(w0);
                p1_bf[r] = hyx_f2bf(w1);
            }

            const float8 av = (float8)(alpha_v[0], alpha_v[1], alpha_v[2], alpha_v[3],
                                       alpha_v[4], alpha_v[5], alpha_v[6], alpha_v[7]);
            const short8 pa0 = (short8)((short)p0_bf[0], (short)p0_bf[1], (short)p0_bf[2], (short)p0_bf[3],
                                        (short)p0_bf[4], (short)p0_bf[5], (short)p0_bf[6], (short)p0_bf[7]);
            const short8 pa1 = (short8)((short)p1_bf[0], (short)p1_bf[1], (short)p1_bf[2], (short)p1_bf[3],
                                        (short)p1_bf[4], (short)p1_bf[5], (short)p1_bf[6], (short)p1_bf[7]);

            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                o_acc[blk] *= av;
                const int c0 = c_base + (blk << 4);
                if (c0 < kv_lora) {
                    const int pr = (c0 >> 1) + half_lane;
                    uint vb[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const uint u0 = kv_slm[pr][2 * t + 0];
                        const uint u1 = kv_slm[pr][2 * t + 1];
                        const uint v0 = odd_lane ? (u0 >> 16) : (u0 & 0xFFFFu);
                        const uint v1 = odd_lane ? (u1 >> 16) : (u1 & 0xFFFFu);
                        vb[t] = v0 | (v1 << 16);
                    }
                    o_acc[blk] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                        pa0, as_int8((uint8)(vb[0], vb[1], vb[2], vb[3], vb[4], vb[5], vb[6], vb[7])), o_acc[blk]);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const uint u0 = kv_slm[pr][16 + 2 * t + 0];
                        const uint u1 = kv_slm[pr][16 + 2 * t + 1];
                        const uint v0 = odd_lane ? (u0 >> 16) : (u0 & 0xFFFFu);
                        const uint v1 = odd_lane ? (u1 >> 16) : (u1 & 0xFFFFu);
                        vb[t] = v0 | (v1 << 16);
                    }
                    o_acc[blk] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                        pa1, as_int8((uint8)(vb[0], vb[1], vb[2], vb[3], vb[4], vb[5], vb[6], vb[7])), o_acc[blk]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 4. Normalize by 1/sum_e and write out_latent [M, n_heads, kv_lora].
    if (row_valid) {
        float inv_s[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) inv_s[r] = 1.0f / sum_e[r];
        global ushort* y_row = out_latent + (size_t)row * (size_t)n_heads * (size_t)kv_lora;
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const int col = c_base + (blk << 4) + lane;
            if (col < kv_lora) {
                const float8 ov = o_acc[blk];
                const float av_out[8] = {ov.s0, ov.s1, ov.s2, ov.s3, ov.s4, ov.s5, ov.s6, ov.s7};
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int h = h0 + r;
                    if (h < n_heads) {
                        y_row[(size_t)h * (size_t)kv_lora + (size_t)col] = hyx_f2bf(av_out[r] * inv_s[r]);
                    }
                }
            }
        }
    }
}

// ============================================================================================================
// 12. 32-Head/WG Sparse DSA Xe2 XMX DPAS MLA Prefill Attention (use_indices != 0, also supports dense).
//     16 SGs = 4 head-groups (32 heads total) x 4 dim-slices (128 output cols/SG, Q resident in GRF).
//     Shares ONE Bk=32 sparse KV gather across 32 Q-heads -> 4x less sparse KV gather traffic on 1x & 2x B70!
//     Requires kv_lora <= 512, kv_lora + rope_dim <= 576, both multiples of 16.
//     Grid: (ceil(n_heads / 32), M, 1), Local: (256, 1, 1).
// ============================================================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(HYX_SG)))
kernel void hy41_mla_attn_prefill_dsa_h32_bf16(
    const global ushort* restrict q_full,
    const global ushort* restrict kv_cache,
    const global float*  restrict sinks,
    const global int*    restrict idx_table,
    const global int*    restrict idx_lens,
    global ushort*       restrict out_latent,
    const int start_pos, const int M, const int n_heads,
    const int kv_lora, const int rope_dim,
    const int ring_cap, const int window,
    const int use_indices, const int idx_width,
    const float scale
) {
    const int wg_h0 = (int)get_group_id(0) << 5;
    const int row   = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();        // 0..15
    const int lane  = (int)get_sub_group_local_id();  // 0..15
    if (wg_h0 >= n_heads || row >= M) return;

    const int hg      = sg >> 2;  // 0..3: 8-head group within 32 heads
    const int d_slice = sg & 3;   // 0..3: dim slice (144 QK dims, 128 V cols)
    const int h0      = wg_h0 + (hg << 3);
    const bool hg_valid = (h0 < n_heads);

    const int kv_dim   = kv_lora + rope_dim;
    const int kv_pairs = kv_dim >> 1;
    const int pos      = start_pos + row;
    const float LOG2E  = 1.4426950408889634f;

    // 37.1 KiB packed KV tile + 16 KiB QK^T score reduction + 32 B validity mask = 53.2 KiB SLM (2 WGs/XeCore).
    local uint  kv_slm[288][33];
    local float s_slm[4][4][8][32];
    local uchar k_valid[32];

    // Load this SG's 8 Q-heads x 9 chunks (144 dims) directly into GRF.
    short8 q_reg[9];
    #pragma unroll
    for (int ci = 0; ci < 9; ++ci) q_reg[ci] = (short8)(0);
    if (hg_valid) {
        const global ushort* q_row = q_full + (size_t)row * (size_t)n_heads * (size_t)kv_dim;
        #pragma unroll
        for (int ci = 0; ci < 9; ++ci) {
            const int k0 = ((ci << 2) + d_slice) << 4;
            if (k0 < kv_dim) {
                ushort qa[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int h = h0 + r;
                    qa[r] = (h < n_heads) ? q_row[(size_t)h * (size_t)kv_dim + (size_t)(k0 + lane)] : (ushort)0;
                }
                q_reg[ci] = as_short8(vload8(0, qa));
            }
        }
    }

    int n_keys = 0;
    int key_start = 0;
    if (use_indices) {
        n_keys = idx_lens[row];
    } else if (ring_cap > 0) {
        key_start = (pos + 1 > window) ? (pos + 1 - window) : 0;
        n_keys = pos - key_start + 1;
    } else {
        key_start = 0;
        n_keys = pos + 1;
    }
    const global int* row_idx = use_indices ? (idx_table + (size_t)row * (size_t)idx_width) : 0;

    // Online softmax state initialized with exact learnable sink logits.
    float max_l[8];
    float sum_e[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        max_l[r] = (h0 + r < n_heads) ? sinks[h0 + r] : -1e30f;
        sum_e[r] = 1.0f;
    }

    // 8 x 16 = 128 output cols of kv_lora per SG.
    float8 o_acc[8];
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) o_acc[blk] = (float8)(0.0f);

    const int c_base    = d_slice << 7;
    const int half_lane = lane >> 1;
    const int odd_lane  = lane & 1;

    for (int k_tile = 0; k_tile < n_keys; k_tile += 32) {
        // 1. Cooperative gather of 32 sparse KV rows: 16 SGs x 2 keys/SG -> shared across all 32 Q-heads!
        for (int kt = 0; kt < 2; ++kt) {
            const int key_local = (sg << 1) + kt;
            const int k_idx = k_tile + key_local;
            int slot = -1;
            if (k_idx < n_keys) {
                if (use_indices) slot = row_idx[k_idx];
                else if (ring_cap > 0) slot = (key_start + k_idx) % ring_cap;
                else slot = key_start + k_idx;
            }
            if (lane == 0) k_valid[key_local] = (slot >= 0) ? (uchar)1 : (uchar)0;
            if (slot >= 0) {
                const global uint* kr = (const global uint*)(kv_cache + (size_t)slot * (size_t)kv_dim);
                for (int p = lane; p < kv_pairs; p += HYX_SG) {
                    kv_slm[p][key_local] = kr[p];
                }
            } else {
                for (int p = lane; p < kv_pairs; p += HYX_SG) {
                    kv_slm[p][key_local] = 0u;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const bool valid0 = (k_valid[lane] != 0);
        const bool valid1 = (k_valid[16 + lane] != 0);
        if (!sub_group_any(valid0 || valid1)) {
            barrier(CLK_LOCAL_MEM_FENCE);
            continue;
        }

        // 2. XMX DPAS QK^T across 4 head-groups x 4 dim-slices.
        if (hg_valid) {
            float8 qk0 = (float8)(0.0f);
            float8 qk1 = (float8)(0.0f);
            #pragma unroll
            for (int ci = 0; ci < 9; ++ci) {
                const int k0 = ((ci << 2) + d_slice) << 4;
                if (k0 < kv_dim) {
                    const int p0 = k0 >> 1;
                    const int8 kb0 = (int8)(
                        (int)kv_slm[p0 + 0][lane], (int)kv_slm[p0 + 1][lane],
                        (int)kv_slm[p0 + 2][lane], (int)kv_slm[p0 + 3][lane],
                        (int)kv_slm[p0 + 4][lane], (int)kv_slm[p0 + 5][lane],
                        (int)kv_slm[p0 + 6][lane], (int)kv_slm[p0 + 7][lane]);
                    qk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[ci], kb0, qk0);
                    const int8 kb1 = (int8)(
                        (int)kv_slm[p0 + 0][16 + lane], (int)kv_slm[p0 + 1][16 + lane],
                        (int)kv_slm[p0 + 2][16 + lane], (int)kv_slm[p0 + 3][16 + lane],
                        (int)kv_slm[p0 + 4][16 + lane], (int)kv_slm[p0 + 5][16 + lane],
                        (int)kv_slm[p0 + 6][16 + lane], (int)kv_slm[p0 + 7][16 + lane]);
                    qk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[ci], kb1, qk1);
                }
            }
            s_slm[hg][d_slice][0][lane] = qk0.s0; s_slm[hg][d_slice][0][16 + lane] = qk1.s0;
            s_slm[hg][d_slice][1][lane] = qk0.s1; s_slm[hg][d_slice][1][16 + lane] = qk1.s1;
            s_slm[hg][d_slice][2][lane] = qk0.s2; s_slm[hg][d_slice][2][16 + lane] = qk1.s2;
            s_slm[hg][d_slice][3][lane] = qk0.s3; s_slm[hg][d_slice][3][16 + lane] = qk1.s3;
            s_slm[hg][d_slice][4][lane] = qk0.s4; s_slm[hg][d_slice][4][16 + lane] = qk1.s4;
            s_slm[hg][d_slice][5][lane] = qk0.s5; s_slm[hg][d_slice][5][16 + lane] = qk1.s5;
            s_slm[hg][d_slice][6][lane] = qk0.s6; s_slm[hg][d_slice][6][16 + lane] = qk1.s6;
            s_slm[hg][d_slice][7][lane] = qk0.s7; s_slm[hg][d_slice][7][16 + lane] = qk1.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Unified 32-key online softmax + XMX DPAS P @ V (single rescale per 32 keys!).
        if (hg_valid) {
            ushort p0_bf[8], p1_bf[8];
            float  alpha_v[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float l0 = (s_slm[hg][0][r][lane] + s_slm[hg][1][r][lane])
                         + (s_slm[hg][2][r][lane] + s_slm[hg][3][r][lane]);
                float l1 = (s_slm[hg][0][r][16 + lane] + s_slm[hg][1][r][16 + lane])
                         + (s_slm[hg][2][r][16 + lane] + s_slm[hg][3][r][16 + lane]);
                l0 = valid0 ? (l0 * scale) : -1e30f;
                l1 = valid1 ? (l1 * scale) : -1e30f;
                const float tile_max = sub_group_reduce_max(fmax(l0, l1));
                const float new_max  = fmax(max_l[r], tile_max);
                const float alpha    = native_exp2((max_l[r] - new_max) * LOG2E);
                const float w0 = valid0 ? native_exp2((l0 - new_max) * LOG2E) : 0.0f;
                const float w1 = valid1 ? native_exp2((l1 - new_max) * LOG2E) : 0.0f;
                sum_e[r] = sum_e[r] * alpha + sub_group_reduce_add(w0 + w1);
                max_l[r] = new_max;
                alpha_v[r] = alpha;
                p0_bf[r] = hyx_f2bf(w0);
                p1_bf[r] = hyx_f2bf(w1);
            }

            const float8 av = (float8)(alpha_v[0], alpha_v[1], alpha_v[2], alpha_v[3],
                                       alpha_v[4], alpha_v[5], alpha_v[6], alpha_v[7]);
            const short8 pa0 = (short8)((short)p0_bf[0], (short)p0_bf[1], (short)p0_bf[2], (short)p0_bf[3],
                                        (short)p0_bf[4], (short)p0_bf[5], (short)p0_bf[6], (short)p0_bf[7]);
            const short8 pa1 = (short8)((short)p1_bf[0], (short)p1_bf[1], (short)p1_bf[2], (short)p1_bf[3],
                                        (short)p1_bf[4], (short)p1_bf[5], (short)p1_bf[6], (short)p1_bf[7]);

            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                o_acc[blk] *= av;
                const int c0 = c_base + (blk << 4);
                if (c0 < kv_lora) {
                    const int pr = (c0 >> 1) + half_lane;
                    uint vb[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const uint u0 = kv_slm[pr][2 * t + 0];
                        const uint u1 = kv_slm[pr][2 * t + 1];
                        const uint v0 = odd_lane ? (u0 >> 16) : (u0 & 0xFFFFu);
                        const uint v1 = odd_lane ? (u1 >> 16) : (u1 & 0xFFFFu);
                        vb[t] = v0 | (v1 << 16);
                    }
                    o_acc[blk] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                        pa0, as_int8((uint8)(vb[0], vb[1], vb[2], vb[3], vb[4], vb[5], vb[6], vb[7])), o_acc[blk]);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const uint u0 = kv_slm[pr][16 + 2 * t + 0];
                        const uint u1 = kv_slm[pr][16 + 2 * t + 1];
                        const uint v0 = odd_lane ? (u0 >> 16) : (u0 & 0xFFFFu);
                        const uint v1 = odd_lane ? (u1 >> 16) : (u1 & 0xFFFFu);
                        vb[t] = v0 | (v1 << 16);
                    }
                    o_acc[blk] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                        pa1, as_int8((uint8)(vb[0], vb[1], vb[2], vb[3], vb[4], vb[5], vb[6], vb[7])), o_acc[blk]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 4. Normalize by 1/sum_e and write out_latent [M, n_heads, kv_lora].
    if (hg_valid) {
        float inv_s[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) inv_s[r] = 1.0f / sum_e[r];
        global ushort* y_row = out_latent + (size_t)row * (size_t)n_heads * (size_t)kv_lora;
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const int col = c_base + (blk << 4) + lane;
            if (col < kv_lora) {
                const float8 ov = o_acc[blk];
                const float av_out[8] = {ov.s0, ov.s1, ov.s2, ov.s3, ov.s4, ov.s5, ov.s6, ov.s7};
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int h = h0 + r;
                    if (h < n_heads) {
                        y_row[(size_t)h * (size_t)kv_lora + (size_t)col] = hyx_f2bf(av_out[r] * inv_s[r]);
                    }
                }
            }
        }
    }
}

#endif  // HY41_XMX_DECODE128_ONLY
