// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// XeFITQ-KFC v4.1 (wire_ver=4.0/4.1) Xe2 XMX DPAS Prefill Pipeline
// Targets: Intel Arc Pro B70 / B65 (bmg_g31, 32 Xe-cores) &
//          Intel Arc B580 / B60 / B50 (bmg_g21, 20 Xe-cores).
//
// Default build compiles at 256-GRF with ZERO spill, ZERO FP64, ZERO SLM LUTs.
// Portable CPU verification shim is guarded behind #ifdef XEFITQ_PORTABLE_CPU.
//
// Pipeline kernels (15 total):
//   (A1) xefitq_v4_prefill_had16_actq_s8          : BF16 -> suh -> H_16 -> s8 (0x4B400000 RNE) + f32 scale
//   (A2) xefitq_v4_prefill_had16_actq_s8_sat      : saturation reference using convert_char_sat_rte
//   (A3) xefitq_v4_prefill_had16_actq_s8_f16bias  : FP16 0x3600 / 0x6600 magic-bias fast path with FP32 guard
//   (A4) xefitq_v4_prefill_had128_actq_s8         : BF16 -> suh -> H_128 -> s8 (0x4B400000 RNE) + f32 scale
//   (A5) xefitq_v4_prefill_rot_f16                : BF16 -> suh -> {none, H_16, H_128} -> exact FP16 [M, K]
//   (B1) xefitq_v4_strip_s8_zeroslm_k4            : 4.0 bpw (B=16) -> L2-strip [n_cnt, K] s8 (0x3600, 0 B SLM)
//   (B2) xefitq_v4_strip_s8_zeroslm_k3            : 3.0 bpw (B=16) -> L2-strip [n_cnt, K] s8 (0x3600, 0 B SLM)
//   (B3) xefitq_v4_strip_s8_zeroslm_k2            : 2.0 bpw (B=16) -> L2-strip [n_cnt, K] s8 (0x3600, 0 B SLM)
//   (B4) xefitq_v4_strip_s8_zeroslm_generic       : all 1/8 & 1/16 bpw Bresenham rungs (B=16) -> L2-strip s8
//   (B5) xefitq_v4_strip_s8_zeroslm_b18_k4        : 4.0 bpw (B=18) -> L2-strip [n_cnt, K] s8 (0x3600, 0 B SLM)
//   (B6) xefitq_v4_strip_s8_zeroslm_b18_generic   : all 1/8 & 1/16 bpw Bresenham rungs (B=18) -> L2-strip s8
//   (B7) xefitq_v4_strip_f16_generic              : exact FP16 Horner cubic02 L2-strip [n_cnt, K] half (B=16/18)
//   (C1) xefitq_v4_gemm_s8s8_32x32_h128_epilogue  : Local=512 (8x4 SGs) s8xs8 XMX DPAS + fused H_128/svh/res -> BF16
//   (C2) xefitq_v4_gemm_f16_32x32_h128_epilogue   : Local=512 (8x4 SGs) exact FP16 XMX DPAS + fused H_128/svh/res -> BF16
//   (D1) xefitq_v4_direct_reg_s8s8_m32_k4         : M=16..64 medium-batch bridge (Local=128, direct trellis->s8 DPAS)

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// ---------------------------------------------------------------------------
// Portable BF16 & XeTrellis-v4 Folded-Bias / Exact FP16 Constants
// ---------------------------------------------------------------------------
#define EXL3_MUL1_MULT      0x83DCD12Du
#define EXL3_C_H_BITS       0x1EEEu      //  0.00676727294921875h
#define EXL3_D_H_BITS       0xC931u      // -10.3828125h

// Exact FP16 Horner cubic_warp(beta=0.02): y = t * fma(c1_h, t*t, c0_h)
#define V4_CUBIC_C0_BITS    0x3B95u      //  0.94775390625h
#define V4_CUBIC_C1_BITS    0x24D9u      //  0.0189361572265625h

// Folded 0x3600 (0.375h = 1536 * 2^-12, ULP = 2^-12) Horner cubic_warp(beta=0.02) constants.
// Strictly normal binary16 (0 subnormals, FTZ-safe). Scale: w_scale_s8 = V4_SW_3600_F32 * g_scale.
#define V4_C0_3600_BITS     0x1F6Cu      //  7.2479248046875e-3h
#define V4_C1_3600_BITS     0x08BFu      //  1.4483928680419922e-4h
#define V4_BIAS_3600        0x3600u      //  0.375h
#define V4_BIAS_6600        0x6600u      //  1536.0h (ULP = 1.0, small-rmax activation path)
#define V4_SW_3600_F32      0.031926673228f // exact q_s8 -> normalized cubic02 scale (4.0546875 / 127)
#define FP32_MAGIC_BIAS     12582912.0f  //  0x4B400000 = 1.5 * 2^23 (exact IEEE RNE to low byte)
#define INV_SQRT16_F32      0.25f
#define INV_SQRT128_F32     0.08838834764831845f

inline float xf_bf16_to_f32(const ushort b) {
    return as_float(((uint)b) << 16);
}

#ifdef XEFITQ_PORTABLE_CPU
inline ushort xf_f32_to_bf16(const float f) {
    const uint x = as_uint(f);
    const uint rounding_bias = 0x7FFFu + ((x >> 16) & 1u);
    return (ushort)((x + rounding_bias) >> 16);
}
#else
inline ushort xf_f32_to_bf16(const float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
#endif

// Portable dot_acc_sat wrapper (dp4a on Xe2 IGC, exact uint sum on CPU)
#ifdef XEFITQ_PORTABLE_CPU
inline uint xf_bsum_mul1(const uint s) {
    const uint p = s * EXL3_MUL1_MULT;
    return (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);
}
#else
inline uint xf_bsum_mul1(const uint s) {
    return dot_acc_sat(as_uchar4(s * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
}
#endif

inline uint xf_bsum_b16_6400(const ushort s) {
#ifdef XEFITQ_PORTABLE_CPU
    return xf_bsum_mul1((uint)s) + 0x6400u;
#else
    return dot_acc_sat(as_uchar4((uint)s * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
#endif
}

inline uint xf_bsum_b18_6400(const uint s18) {
#ifdef XEFITQ_PORTABLE_CPU
    return xf_bsum_mul1(s18 & 0x3FFFFu) + 0x6400u;
#else
    return dot_acc_sat(as_uchar4((s18 & 0x3FFFFu) * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
#endif
}

inline uint xf_pack4_lo_from_u32_pairs(const uint p0, const uint p1) {
    return (p0 & 0xFFu)
         | ((p0 >> 8) & 0xFF00u)
         | ((p1 & 0xFFu) << 16)
         | ((p1 & 0xFF0000u) << 8);
}

// ---------------------------------------------------------------------------
// ZERO-SLM 0x3600 Folded-Bias Horner cubic_warp(0.02) -> two packed s8 low bytes
// Uses b0 | (b1 << 16) scalar packing (zero ushort2 vector construction).
// ---------------------------------------------------------------------------
inline uint xf_v4_pair_bias_3600_u32(const uint b0, const uint b1) {
    const half2 c_h  = (half2)(as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)EXL3_D_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    const half2 c0_s = (half2)(as_half((ushort)V4_C0_3600_BITS), as_half((ushort)V4_C0_3600_BITS));
    const half2 c1_s = (half2)(as_half((ushort)V4_C1_3600_BITS), as_half((ushort)V4_C1_3600_BITS));
    const half2 bias = (half2)(as_half((ushort)V4_BIAS_3600), as_half((ushort)V4_BIAS_3600));
    const half2 t    = fma(as_half2(b0 | (b1 << 16)), c_h, d_h);
    const half2 t2   = t * t;
    const half2 poly = fma(c1_s, t2, c0_s);
    return as_uint(fma(t, poly, bias));
}

inline uint xf_v4_quad_s8_3600(const ushort s0, const ushort s1, const ushort s2, const ushort s3) {
    const uint b0 = xf_bsum_b16_6400(s0);
    const uint b1 = xf_bsum_b16_6400(s1);
    const uint b2 = xf_bsum_b16_6400(s2);
    const uint b3 = xf_bsum_b16_6400(s3);
    const uint p0 = xf_v4_pair_bias_3600_u32(b0, b1);
    const uint p1 = xf_v4_pair_bias_3600_u32(b2, b3);
    return xf_pack4_lo_from_u32_pairs(p0, p1);
}

inline uint xf_v4_quad_s8_b18_3600(const uint s0, const uint s1, const uint s2, const uint s3) {
    const uint b0 = xf_bsum_b18_6400(s0);
    const uint b1 = xf_bsum_b18_6400(s1);
    const uint b2 = xf_bsum_b18_6400(s2);
    const uint b3 = xf_bsum_b18_6400(s3);
    const uint p0 = xf_v4_pair_bias_3600_u32(b0, b1);
    const uint p1 = xf_v4_pair_bias_3600_u32(b2, b3);
    return xf_pack4_lo_from_u32_pairs(p0, p1);
}

// Exact FP16 Horner cubic_warp(0.02) for zero-quantization-loss FP16 fallback (Gemma-4 / sensitive layers)
inline uint xf_v4_pair_f16_u32(const uint b0, const uint b1) {
    const half2 c_h  = (half2)(as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)EXL3_D_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    const half2 c0_h = (half2)(as_half((ushort)V4_CUBIC_C0_BITS), as_half((ushort)V4_CUBIC_C0_BITS));
    const half2 c1_h = (half2)(as_half((ushort)V4_CUBIC_C1_BITS), as_half((ushort)V4_CUBIC_C1_BITS));
    const half2 t    = fma(as_half2(b0 | (b1 << 16)), c_h, d_h);
    const half2 y    = t * fma(c1_h, t * t, c0_h);
    return as_uint(y);
}

// ---------------------------------------------------------------------------
// Wire_ver=4.0/4.1 Bitstream Helpers (MSB-first uint16 words, UB-free extraction)
// ---------------------------------------------------------------------------
inline uint xf_load_be16(const uint w_le) {
    return rotate(w_le, 16u);
}

inline ushort xf_extract_k4_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 20u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

inline uint xf_extract_k4_b18(const uint cur_be, const uint prev_be, const uint r) {
    return ((r >= 16u)
        ? ((cur_be >> r) | (prev_be << (32u - r)))
        : (cur_be >> r)) & 0x3FFFFu;
}

inline ushort xf_extract_k2_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 18u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

// Generic circular 16-bit window reader for ALL 1/8 & 1/16 bpw Bresenham rungs.
// end_bit is exclusive in [1..total_bits], reading ring bits [end_bit-16 .. end_bit-1] mod total_bits.
inline ushort xf_read_b16_circ(
    __global const ushort *__restrict tw16,
    const int n_u16,
    const int end_bit,
    const int total_bits
) {
    const int eb_m1 = (end_bit - 1 >= 0) ? (end_bit - 1) : (end_bit - 1 + total_bits);
    const int wi    = eb_m1 >> 4;
    const int pwi   = (wi == 0) ? (n_u16 - 1) : (wi - 1);
    const int ppwi  = (pwi == 0) ? (n_u16 - 1) : (pwi - 1);
    const uint b    = (uint)(eb_m1 & 15);
    const uint r    = 15u - b;
    const uint w0   = (uint)tw16[wi];
    const uint w1   = (uint)tw16[pwi];
    const uint w2   = (uint)tw16[ppwi];
    const ulong win = ((ulong)w2 << 32) | ((ulong)w1 << 16) | (ulong)w0;
    return (ushort)(win >> r);
}

// Generic circular 18-bit window reader for ALL 1/8 & 1/16 bpw Bresenham rungs (B=18).
// r in [0..15] -> r + 17 <= 32 < 48 bits in the 3-word window, 100% UB-free.
inline uint xf_read_b18_circ(
    __global const ushort *__restrict tw16,
    const int n_u16,
    const int end_bit,
    const int total_bits
) {
    const int eb_m1 = (end_bit - 1 >= 0) ? (end_bit - 1) : (end_bit - 1 + total_bits);
    const int wi    = eb_m1 >> 4;
    const int pwi   = (wi == 0) ? (n_u16 - 1) : (wi - 1);
    const int ppwi  = (pwi == 0) ? (n_u16 - 1) : (pwi - 1);
    const uint b    = (uint)(eb_m1 & 15);
    const uint r    = 15u - b;
    const uint w0   = (uint)tw16[wi];
    const uint w1   = (uint)tw16[pwi];
    const uint w2   = (uint)tw16[ppwi];
    const ulong win = ((ulong)w2 << 32) | ((ulong)w1 << 16) | (ulong)w0;
    return ((uint)(win >> r)) & 0x3FFFFu;
}

inline uint xf_read_bsum_circ(
    __global const ushort *__restrict tw16,
    const int n_u16,
    const int end_bit,
    const int total_bits,
    const int is_b18
) {
    if (is_b18 != 0) {
        return xf_bsum_b18_6400(xf_read_b18_circ(tw16, n_u16, end_bit, total_bits));
    }
    return xf_bsum_b16_6400(xf_read_b16_circ(tw16, n_u16, end_bit, total_bits));
}

// ---------------------------------------------------------------------------
// Register-only H_16 & H_128 FWHT butterflies (0 B SLM, 0 barriers, 0 spills)
// ---------------------------------------------------------------------------
inline float xf_fwht16_lane(float v, const int lane) {
    float o;
    o = sub_group_shuffle_xor(v, 1); v = (lane & 1) ? (o - v) : (v + o);
    o = sub_group_shuffle_xor(v, 2); v = (lane & 2) ? (o - v) : (v + o);
    o = sub_group_shuffle_xor(v, 4); v = (lane & 4) ? (o - v) : (v + o);
    o = sub_group_shuffle_xor(v, 8); v = (lane & 8) ? (o - v) : (v + o);
    return v;
}

inline void xf_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 8);
        v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b;
        v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = (a + b) * INV_SQRT128_F32;
        v[j + 4] = (a - b) * INV_SQRT128_F32;
    }
}

inline float xf_h4(const float v0, const float v1, const float v2, const float v3, const int s) {
    const float a0 = v0 + ((s & 1) ? -v1 : v1);
    const float a1 = v2 + ((s & 1) ? -v3 : v3);
    return a0 + ((s & 2) ? -a1 : a1);
}

// ===========================================================================
// (A) Fused Activation Rotation + Per-Row INT8 Quantization (or Exact FP16)
// Grid: (M, 1, 1), Local: (128, 1, 1) (8 SGs x 16 lanes). Requires K % 128 == 0.
// ===========================================================================
#ifdef XEFITQ_PORTABLE_CPU
inline ushort8 xf_sg_load_us8(__global const ushort *p, const int lane) {
    ushort8 r;
    r.s0 = p[0 * 16 + lane]; r.s1 = p[1 * 16 + lane];
    r.s2 = p[2 * 16 + lane]; r.s3 = p[3 * 16 + lane];
    r.s4 = p[4 * 16 + lane]; r.s5 = p[5 * 16 + lane];
    r.s6 = p[6 * 16 + lane]; r.s7 = p[7 * 16 + lane];
    return r;
}
inline void xf_sg_store_uc8(__global uchar *p, const uchar8 v, const int lane) {
    p[0 * 16 + lane] = v.s0; p[1 * 16 + lane] = v.s1;
    p[2 * 16 + lane] = v.s2; p[3 * 16 + lane] = v.s3;
    p[4 * 16 + lane] = v.s4; p[5 * 16 + lane] = v.s5;
    p[6 * 16 + lane] = v.s6; p[7 * 16 + lane] = v.s7;
}
inline void xf_sg_store_us8(__global ushort *p, const ushort8 v, const int lane) {
    p[0 * 16 + lane] = v.s0; p[1 * 16 + lane] = v.s1;
    p[2 * 16 + lane] = v.s2; p[3 * 16 + lane] = v.s3;
    p[4 * 16 + lane] = v.s4; p[5 * 16 + lane] = v.s5;
    p[6 * 16 + lane] = v.s6; p[7 * 16 + lane] = v.s7;
}
#else
inline ushort8 xf_sg_load_us8(__global const ushort *p, const int lane) {
    (void)lane;
    return intel_sub_group_block_read_us8(p);
}
inline void xf_sg_store_uc8(__global uchar *p, const uchar8 v, const int lane) {
    (void)lane;
    intel_sub_group_block_write_uc8(p, v);
}
inline void xf_sg_store_us8(__global ushort *p, const ushort8 v, const int lane) {
    (void)lane;
    intel_sub_group_block_write_us8(p, v);
}
#endif

inline float xf_suh_decode(const ushort u, const int use_suh) {
    if (use_suh == 2) return (float)as_half(u);
    if (use_suh != 0) return xf_bf16_to_f32(u);
    return 1.0f;
}

// Shared core for H_16 / H_128 + quantizer mode:
//   QMODE 0: FP32 magic-bias 0x4B400000 zero-clamp FMA (100% bit-exact vs sat_rte, full range)
//   QMODE 1: convert_char_sat_rte(clamp(v * inv_s, -127, 127)) reference
//   QMODE 2: FP16 magic-bias 0x3600 (folded) / 0x6600 (small rmax) with FP32 out-of-range guard
//   use_suh: 0 = none, 1 = BF16 Suh, 2 = exact IEEE-754 FP16 Suh
inline void xf_actq_row_core(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    __local float         *slm_red,
    __local float         *slm_row,
    const int M,
    const int K,
    const int use_suh,
    const int use_h128,
    const int qmode
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    const bool use_slm = (K <= 8192);
    __global const ushort *xp = X_bf16 + (long)m * K;
    __global char *op = Out_s8 + (long)m * K;

    float sg_max = 0.0f;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xv = xf_bf16_to_f32(xr[j]);
            const float sv = xf_suh_decode(sr[j], use_suh);
            v[j] = xv * sv;
        }
        if (use_h128 != 0) {
            xf_fwht128_sg16(v, lane);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sg_max = fmax(sg_max, fabs(v[j]));
            if (use_slm) slm_row[k0 + j * 16 + lane] = v[j];
        }
    }
    sg_max = sub_group_reduce_max(sg_max);
    if (lane == 0) slm_red[sg] = sg_max;
    barrier(CLK_LOCAL_MEM_FENCE);

    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) rmax = fmax(rmax, slm_red[i]);
    const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
    const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;

    // FP16 magic-bias fast path (qmode == 2):
    //   - 0x3600 (0.375h, ULP=2^-12) when rmax in [1.0, 500.0] (inv_s/4096 strictly normal >= 6.2e-5).
    //   - 0x6600 (1536.0h, ULP=1.0)  when rmax in [2e-3, 1.0) or (500.0, 65504.0] (inv_s strictly normal).
    //   - Outside [2e-3, 65504.0] or non-finite: fall through cleanly to FP32 0x4B400000 magic-bias RNE.
    const bool use_f16_bias = (qmode == 2) && valid_rmax && (rmax >= 2.0e-3f) && (rmax <= 65504.0f);
    if (use_f16_bias) {
        const bool use_3600 = (rmax >= 1.0f) && (rmax <= 500.0f);
        const half bias_h = as_half((ushort)(use_3600 ? V4_BIAS_3600 : V4_BIAS_6600));
        const half inv_h  = (half)(use_3600 ? (inv_s * (1.0f / 4096.0f)) : inv_s);
        if (sg == 0 && lane == 0) {
            Sx[m] = use_3600 ? (1.0f / ((float)inv_h * 4096.0f)) : (1.0f / (float)inv_h);
        }
        if (use_slm) {
            for (int blk = sg; blk < n128; blk += 8) {
                const int k0 = blk * 128;
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = slm_row[k0 + j * 16 + lane];
                    const ushort b = as_ushort(fma((half)val, inv_h, bias_h));
                    ob[j] = (uchar)(b & 0xFFu);
                }
                xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
            }
        } else {
            for (int blk = sg; blk < n128; blk += 8) {
                const int k0 = blk * 128;
                const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
                const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = xf_bf16_to_f32(xr[j]) * xf_suh_decode(sr[j], use_suh);
                }
                if (use_h128 != 0) {
                    xf_fwht128_sg16(v, lane);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
                }
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const ushort b = as_ushort(fma((half)v[j], inv_h, bias_h));
                    ob[j] = (uchar)(b & 0xFFu);
                }
                xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
            }
        }
        return;
    }

    if (sg == 0 && lane == 0) Sx[m] = scale;

    if (use_slm) {
        for (int blk = sg; blk < n128; blk += 8) {
            const int k0 = blk * 128;
            uchar8 ob;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float val = valid_rmax ? slm_row[k0 + j * 16 + lane] : 0.0f;
                if (qmode != 1) {
                    const uint b = as_uint(fma(val, inv_s, FP32_MAGIC_BIAS));
                    ob[j] = (uchar)(b & 0xFFu);
                } else {
                    ob[j] = (uchar)convert_char_sat_rte(clamp(val * inv_s, -127.0f, 127.0f));
                }
            }
            xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
        }
    } else {
        for (int blk = sg; blk < n128; blk += 8) {
            const int k0 = blk * 128;
            const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
            const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = xf_bf16_to_f32(xr[j]) * xf_suh_decode(sr[j], use_suh);
            }
            if (use_h128 != 0) {
                xf_fwht128_sg16(v, lane);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
            }
            uchar8 ob;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vj = valid_rmax ? v[j] : 0.0f;
                if (qmode != 1) {
                    const uint b = as_uint(fma(vj, inv_s, FP32_MAGIC_BIAS));
                    ob[j] = (uchar)(b & 0xFFu);
                } else {
                    ob[j] = (uchar)convert_char_sat_rte(clamp(vj * inv_s, -127.0f, 127.0f));
                }
            }
            xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
        }
    }
}

// Register-buffered core for qmode == 0 (0x4B400000 zero-clamp FMA, 100% bit-exact):
// Eliminates the 32 KiB slm_row buffer completely (only 32 B SLM for sg_max reduction).
// For K <= 8192 (n128 <= 64, <= 8 blocks/SG), keeps transformed float[8] blocks in registers.
inline void xf_actq_row_reg_core(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    __local float         *slm_red,
    const int M,
    const int K,
    const int use_suh,
    const int use_h128
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    __global const ushort *xp = X_bf16 + (long)m * K;
    __global char *op = Out_s8 + (long)m * K;

    if (n128 == 16) {
        float vb0[8], vb1[8];
        float sg_max = 0.0f;
        {
            const int k0 = sg * 128;
            const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
            const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) vb0[j] = xf_bf16_to_f32(xr[j]) * xf_suh_decode(sr[j], use_suh);
            if (use_h128 != 0) {
                xf_fwht128_sg16(vb0, lane);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) vb0[j] = xf_fwht16_lane(vb0[j], lane) * INV_SQRT16_F32;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) sg_max = fmax(sg_max, fabs(vb0[j]));
        }
        {
            const int k0 = (sg + 8) * 128;
            const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
            const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) vb1[j] = xf_bf16_to_f32(xr[j]) * xf_suh_decode(sr[j], use_suh);
            if (use_h128 != 0) {
                xf_fwht128_sg16(vb1, lane);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) vb1[j] = xf_fwht16_lane(vb1[j], lane) * INV_SQRT16_F32;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) sg_max = fmax(sg_max, fabs(vb1[j]));
        }
        sg_max = sub_group_reduce_max(sg_max);
        if (lane == 0) slm_red[sg] = sg_max;
        barrier(CLK_LOCAL_MEM_FENCE);

        float rmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) rmax = fmax(rmax, slm_red[i]);
        const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
        const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
        if (sg == 0 && lane == 0) Sx[m] = scale;

        uchar8 ob0, ob1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ob0[j] = (uchar)(as_uint(fma(valid_rmax ? vb0[j] : 0.0f, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
            ob1[j] = (uchar)(as_uint(fma(valid_rmax ? vb1[j] : 0.0f, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
        }
        xf_sg_store_uc8((__global uchar *)(op + sg * 128), ob0, lane);
        xf_sg_store_uc8((__global uchar *)(op + (sg + 8) * 128), ob1, lane);
        return;
    }

    if (n128 <= 64) {
        float vb[8][8];
        float sg_max = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                const int k0 = blk * 128;
                const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
                const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = xf_bf16_to_f32(xr[j]) * xf_suh_decode(sr[j], use_suh);
                }
                if (use_h128 != 0) {
                    xf_fwht128_sg16(v, lane);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sg_max = fmax(sg_max, fabs(v[j]));
                    vb[bi][j] = v[j];
                }
            }
        }
        sg_max = sub_group_reduce_max(sg_max);
        if (lane == 0) slm_red[sg] = sg_max;
        barrier(CLK_LOCAL_MEM_FENCE);

        float rmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) rmax = fmax(rmax, slm_red[i]);
        const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
        const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
        if (sg == 0 && lane == 0) Sx[m] = scale;

        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                const int k0 = blk * 128;
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = valid_rmax ? vb[bi][j] : 0.0f;
                    const uint b = as_uint(fma(val, inv_s, FP32_MAGIC_BIAS));
                    ob[j] = (uchar)(b & 0xFFu);
                }
                xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
            }
        }
        return;
    }

    // Large K > 8192 fallback: 2-pass global reads, 0 B slm_row.
    float sg_max = 0.0f;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = xf_bf16_to_f32(xr[j]) * xf_suh_decode(sr[j], use_suh);
        }
        if (use_h128 != 0) {
            xf_fwht128_sg16(v, lane);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) sg_max = fmax(sg_max, fabs(v[j]));
    }
    sg_max = sub_group_reduce_max(sg_max);
    if (lane == 0) slm_red[sg] = sg_max;
    barrier(CLK_LOCAL_MEM_FENCE);

    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) rmax = fmax(rmax, slm_red[i]);
    const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
    const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
    if (sg == 0 && lane == 0) Sx[m] = scale;

    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = xf_bf16_to_f32(xr[j]) * xf_suh_decode(sr[j], use_suh);
        }
        if (use_h128 != 0) {
            xf_fwht128_sg16(v, lane);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
        }
        uchar8 ob;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float vj = valid_rmax ? v[j] : 0.0f;
            const uint b = as_uint(fma(vj, inv_s, FP32_MAGIC_BIAS));
            ob[j] = (uchar)(b & 0xFFu);
        }
        xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
    }
}

// (A1) PRIMARY H_16 fused activation quantizer (0x4B400000 zero-clamp FMA, 100% bit-exact, 32 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_had16_actq_s8(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    __local float slm_red[8];
    xf_actq_row_reg_core(X_bf16, Suh_bf16, Out_s8, Sx, slm_red, M, K, use_suh, 0);
}

// (A2) Reference: convert_char_sat_rte(clamp(...))
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_had16_actq_s8_sat(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    __local float slm_red[8];
    __local float slm_row[8192];
    xf_actq_row_core(X_bf16, Suh_bf16, Out_s8, Sx, slm_red, slm_row, M, K, use_suh, 0, 1);
}

// (A3) FP16 0x3600 / 0x6600 magic-bias FMA fast path with FP32 out-of-range fallback
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_had16_actq_s8_f16bias(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    __local float slm_red[8];
    __local float slm_row[8192];
    xf_actq_row_core(X_bf16, Suh_bf16, Out_s8, Sx, slm_red, slm_row, M, K, use_suh, 0, 2);
}

// (A4) Full XeFITQ v4.0/v4.1 H_128 fused activation quantizer (0x4B400000 zero-clamp FMA, 32 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_had128_actq_s8(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    __local float slm_red[8];
    xf_actq_row_reg_core(X_bf16, Suh_bf16, Out_s8, Sx, slm_red, M, K, use_suh, 1);
}

// (A5) Exact FP16 activation rotation for zero-A8-loss fallback (Gemma-4 / sensitive layers)
//      h_mode: 0 = no Hadamard, 1 = H_16, 2 = H_128. Single-pass, 0 B SLM.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_rot_f16(
    __global const ushort *__restrict X_bf16,     // [M, K] BF16
    __global const ushort *__restrict Suh_bf16,   // [K] BF16 (unused when use_suh == 0)
    __global ushort       *__restrict Out_f16,    // [M, K] binary16
    const int M,
    const int K,
    const int use_suh,
    const int h_mode
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    __global const ushort *xp = X_bf16 + (long)m * K;
    __global ushort       *op = Out_f16 + (long)m * K;

    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = xf_bf16_to_f32(xr[j]) * xf_suh_decode(sr[j], use_suh);
        }
        if (h_mode == 2) {
            xf_fwht128_sg16(v, lane);
        } else if (h_mode == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
            }
        }
        ushort8 oh;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            oh[j] = as_ushort((half)v[j]);
        }
        xf_sg_store_us8(op + k0, oh, lane);
    }
}

// ===========================================================================
// (B) ZERO-SLM XeTrellis-v4 -> Row-Major L2-Strip [n_cnt, K] s8 or FP16
//
// Consumed directly by intel_sub_group_2d_block_read_transpose_32b_16r8x1c in
// (C1)/(C2) — ZERO VNNI repack, ZERO SLM.
//
// Exact tensor-core permute inversion using ONLY sub_group_shuffle_xor(x, 1):
//   t = 2*lane + {0, 1}, cg = lane >> 1 in [0..7], odd = lane & 1.
//   c0 = cg, c1 = cg + 8.
//   odd==0: t0,t1 cover k={0..3} & k={8..11} for c0, c1.
//   odd==1: t0,t1 cover k={4..7} & k={12..15} for c0, c1.
//   Exchange odd==0's c1 with odd==1's c0 via shuffle_xor(..., 1):
//     odd==0 writes row n0 + cg     : k=0..15 contiguous
//     odd==1 writes row n0 + cg + 8 : k=0..15 contiguous
//
// Grid: (ceil(n_cnt / 128), K / 16, 1), Local: (128, 1, 1) -> 8 tiles/WG, 1 SG/tile.
// ===========================================================================
inline void xf_emit_tile_rowmajor_s8(
    const uint c0_lo, const uint c0_hi,
    const uint c1_lo, const uint c1_hi,
    __global char *__restrict W_i8,
    const int n0,
    const int k0,
    const int K,
    const int lane
) {
    const int cg  = lane >> 1;
    const int odd = lane & 1;
    const uint send_lo = (odd == 0) ? c1_lo : c0_lo;
    const uint send_hi = (odd == 0) ? c1_hi : c0_hi;
    const uint recv_lo = sub_group_shuffle_xor(send_lo, 1);
    const uint recv_hi = sub_group_shuffle_xor(send_hi, 1);
    const uint q0 = (odd == 0) ? c0_lo : recv_lo;   // k = 0..3
    const uint q1 = (odd == 0) ? recv_lo : c1_lo;   // k = 4..7
    const uint q2 = (odd == 0) ? c0_hi : recv_hi;   // k = 8..11
    const uint q3 = (odd == 0) ? recv_hi : c1_hi;   // k = 12..15
    const int col = cg + (odd << 3);
    __global int4 *dst = (__global int4 *)(W_i8 + (long)(n0 + col) * K + k0);
    dst[0] = (int4)(as_int(q0), as_int(q1), as_int(q2), as_int(q3));
}

inline void xf_emit_tile_rowmajor_f16(
    const uint2 c0_lo, const uint2 c0_hi,
    const uint2 c1_lo, const uint2 c1_hi,
    __global ushort *__restrict W_f16,
    const int n0,
    const int k0,
    const int K,
    const int lane
) {
    const int cg  = lane >> 1;
    const int odd = lane & 1;
    const uint send_lo0 = (odd == 0) ? c1_lo.x : c0_lo.x;
    const uint send_lo1 = (odd == 0) ? c1_lo.y : c0_lo.y;
    const uint send_hi0 = (odd == 0) ? c1_hi.x : c0_hi.x;
    const uint send_hi1 = (odd == 0) ? c1_hi.y : c0_hi.y;
    const uint recv_lo0 = sub_group_shuffle_xor(send_lo0, 1);
    const uint recv_lo1 = sub_group_shuffle_xor(send_lo1, 1);
    const uint recv_hi0 = sub_group_shuffle_xor(send_hi0, 1);
    const uint recv_hi1 = sub_group_shuffle_xor(send_hi1, 1);
    const uint q0x = (odd == 0) ? c0_lo.x : recv_lo0;  // k = 0..1
    const uint q0y = (odd == 0) ? c0_lo.y : recv_lo1;  // k = 2..3
    const uint q1x = (odd == 0) ? recv_lo0 : c1_lo.x;  // k = 4..5
    const uint q1y = (odd == 0) ? recv_lo1 : c1_lo.y;  // k = 6..7
    const uint q2x = (odd == 0) ? c0_hi.x : recv_hi0;  // k = 8..9
    const uint q2y = (odd == 0) ? c0_hi.y : recv_hi1;  // k = 10..11
    const uint q3x = (odd == 0) ? recv_hi0 : c1_hi.x;  // k = 12..13
    const uint q3y = (odd == 0) ? recv_hi1 : c1_hi.y;  // k = 14..15
    const int col = cg + (odd << 3);
    __global uint4 *dst = (__global uint4 *)(W_f16 + (long)(n0 + col) * K + k0);
    dst[0] = (uint4)(q0x, q0y, q1x, q1y);
    dst[1] = (uint4)(q2x, q2y, q3x, q3y);
}

// Remaps (wg_x, wg_y, sg) so 8 SGs in a WG share nt_n across 8 adjacent K-tiles (128 B dual
// cache-line writes per row instead of scattered 16 B partial sector writes across WGs). Exact
// bijection for gy_tot % 8 == 0 (K % 128 == 0), falling back to 4-K-tile (K % 64 == 0) or direct.
inline void xf_strip_tile_coords(const int sg, int *out_nt_n, int *out_nt_k) {
    const int wg_x   = (int)get_group_id(0);
    const int wg_y   = (int)get_group_id(1);
    const int gy_tot = (int)get_num_groups(1);
    if ((gy_tot & 7) == 0) {
        *out_nt_n = wg_x * 8 + (wg_y & 7);
        *out_nt_k = (wg_y & ~7) + sg;
    } else if ((gy_tot & 3) == 0) {
        const int n_grp = wg_x * 4 + (wg_y & 3);
        *out_nt_n = n_grp * 2 + (sg >> 2);
        *out_nt_k = (wg_y & ~3) + (sg & 3);
    } else {
        *out_nt_n = wg_x * 8 + sg;
        *out_nt_k = wg_y;
    }
}

// (B1) Specialized K=4.0 (B=16, 32 uint32/tile, 0 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_s8_zeroslm_k4(
    __global const uint *__restrict trel,   // [K/16, N_tot/16, 32] uint32 words
    __global char       *__restrict W_i8,   // [n_cnt, K] row-major signed int8
    __global float      *__restrict W_sc,   // [n_cnt] optional FP32 scale (may be NULL if write_sc==0)
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    int nt_n, nt_k;
    xf_strip_tile_coords(sg, &nt_n, &nt_k);
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;
    const long tile_idx = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const uint *tw = trel + tile_idx * 32L;

    const uint prev = xf_load_be16(tw[(lane * 2 - 1) & 31]);
    const uint w0   = xf_load_be16(tw[lane * 2]);
    const uint w1   = xf_load_be16(tw[lane * 2 + 1]);

    const uint c0_lo = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 28u), xf_extract_k4_b16(w0, prev, 24u),
        xf_extract_k4_b16(w1, w0,   28u), xf_extract_k4_b16(w1, w0,   24u));
    const uint c0_hi = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 20u), xf_extract_k4_b16(w0, prev, 16u),
        xf_extract_k4_b16(w1, w0,   20u), xf_extract_k4_b16(w1, w0,   16u));
    const uint c1_lo = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 12u), xf_extract_k4_b16(w0, prev,  8u),
        xf_extract_k4_b16(w1, w0,   12u), xf_extract_k4_b16(w1, w0,    8u));
    const uint c1_hi = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev,  4u), xf_extract_k4_b16(w0, prev,  0u),
        xf_extract_k4_b16(w1, w0,    4u), xf_extract_k4_b16(w1, w0,    0u));

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// (B2) Specialized K=3.0 (B=16, 48 uint16/tile, 64-bit sliding window, 0 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_s8_zeroslm_k3(
    __global const ushort *__restrict tw16_all, // [K/16, N_tot/16, 48] uint16 words
    __global char         *__restrict W_i8,
    __global float        *__restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    int nt_n, nt_k;
    xf_strip_tile_coords(sg, &nt_n, &nt_k);
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;
    const long tile_idx = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const ushort *tw = tw16_all + tile_idx * 48L;

    const int i0 = lane * 3;
    const int ip = (i0 == 0) ? 47 : (i0 - 1);
    const ulong win = ((ulong)tw[ip] << 48)
                    | ((ulong)tw[i0] << 32)
                    | ((ulong)tw[i0 + 1] << 16)
                    | ((ulong)tw[i0 + 2]);

    const uint c0_lo = xf_v4_quad_s8_3600(
        (ushort)(win >> 45), (ushort)(win >> 42),
        (ushort)(win >> 21), (ushort)(win >> 18));
    const uint c0_hi = xf_v4_quad_s8_3600(
        (ushort)(win >> 39), (ushort)(win >> 36),
        (ushort)(win >> 15), (ushort)(win >> 12));
    const uint c1_lo = xf_v4_quad_s8_3600(
        (ushort)(win >> 33), (ushort)(win >> 30),
        (ushort)(win >>  9), (ushort)(win >>  6));
    const uint c1_hi = xf_v4_quad_s8_3600(
        (ushort)(win >> 27), (ushort)(win >> 24),
        (ushort)(win >>  3), (ushort)(win >>  0));

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// (B3) Specialized K=2.0 (B=16, 16 uint32/tile = 1 word/lane, 0 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_s8_zeroslm_k2(
    __global const uint *__restrict trel,   // [K/16, N_tot/16, 16] uint32 words
    __global char       *__restrict W_i8,
    __global float      *__restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    int nt_n, nt_k;
    xf_strip_tile_coords(sg, &nt_n, &nt_k);
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;
    const long tile_idx = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const uint *tw = trel + tile_idx * 16L;

    const uint prev = xf_load_be16(tw[(lane - 1) & 15]);
    const uint w    = xf_load_be16(tw[lane]);

    const uint c0_lo = xf_v4_quad_s8_3600(
        xf_extract_k2_b16(w, prev, 30u), xf_extract_k2_b16(w, prev, 28u),
        (ushort)(w >> 14), (ushort)(w >> 12));
    const uint c0_hi = xf_v4_quad_s8_3600(
        xf_extract_k2_b16(w, prev, 26u), xf_extract_k2_b16(w, prev, 24u),
        (ushort)(w >> 10), (ushort)(w >>  8));
    const uint c1_lo = xf_v4_quad_s8_3600(
        xf_extract_k2_b16(w, prev, 22u), xf_extract_k2_b16(w, prev, 20u),
        (ushort)(w >>  6), (ushort)(w >>  4));
    const uint c1_hi = xf_v4_quad_s8_3600(
        xf_extract_k2_b16(w, prev, 18u), xf_extract_k2_b16(w, prev, 16u),
        (ushort)(w >>  2), (ushort)(w >>  0));

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// Fast register-resident bitstream window helpers (0 per-weight global loads, 0 wrap branches).
inline uint xf_wrap_idx_once(const uint idx, const uint n) {
    return (idx >= n) ? (idx - n) : idx;
}

inline uint xf_load_u32_be16_wrap(__global const uint *__restrict tu, const uint n32, const uint idx) {
    return xf_load_be16(tu[xf_wrap_idx_once(idx, n32)]);
}

inline uint xf_load_u16_pair_wrap(__global const ushort *__restrict tw, const uint n16, const uint idx) {
    const uint i0 = xf_wrap_idx_once(idx, n16);
    const uint i1 = xf_wrap_idx_once(i0 + 1u, n16);
    return ((uint)tw[i0] << 16) | (uint)tw[i1];
}

// Loads 3 or 4 aligned 32-bit MSB-first bitstream words starting at bit offset `sb` into (hi, mid, lo, xlo).
// For even n_u16 (all 1/8 bpw rungs + integers): 3-5 aligned uint32 loads/lane via rotate(tu[i], 16u).
// For odd n_u16 (1/16 bpw rungs): 4-5 paired ushort loads/lane with 1-subtract wrap.
// Caller sets need_words = 2 (<=64 bits), 3 (<=96 bits), or 4 (<=128 bits).
inline void xf_load_bitwin(
    __global const ushort *__restrict tw,
    const uint n_u16,
    const uint sb,
    const int need_words,
    uint *out_hi,
    uint *out_mid,
    uint *out_lo,
    uint *out_xlo
) {
    if ((n_u16 & 1u) == 0u) {
        __global const uint *__restrict tu = (__global const uint *__restrict)tw;
        const uint n32     = n_u16 >> 1;
        const uint u0_i    = sb >> 5;
        const uint boff    = sb & 31u;
        const uint rsh     = (32u - boff) & 31u;
        const uint nz_mask = (uint)(-(int)(boff != 0u));

        const uint a0 = xf_load_be16(tu[u0_i]);
        const uint u1_i = xf_wrap_idx_once(u0_i + 1u, n32);
        const uint a1 = xf_load_be16(tu[u1_i]);
        const uint u2_i = xf_wrap_idx_once(u1_i + 1u, n32);
        const uint a2 = xf_load_be16(tu[u2_i]);
        *out_hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask);
        *out_mid = (a1 << boff) | ((a2 >> rsh) & nz_mask);
        if (need_words >= 3) {
            const uint u3_i = xf_wrap_idx_once(u2_i + 1u, n32);
            const uint a3 = xf_load_be16(tu[u3_i]);
            *out_lo = (a2 << boff) | ((a3 >> rsh) & nz_mask);
            if (need_words >= 4) {
                const uint u4_i = xf_wrap_idx_once(u3_i + 1u, n32);
                const uint a4 = xf_load_be16(tu[u4_i]);
                *out_xlo = (a3 << boff) | ((a4 >> rsh) & nz_mask);
            } else {
                *out_xlo = 0u;
            }
        } else {
            *out_lo = 0u;
            *out_xlo = 0u;
        }
    } else {
        const uint wi0     = sb >> 4;
        const uint boff    = sb & 15u;
        const uint rsh     = (32u - boff) & 31u;
        const uint nz_mask = (uint)(-(int)(boff != 0u));

        const uint a0 = xf_load_u16_pair_wrap(tw, n_u16, wi0);
        const uint a1 = xf_load_u16_pair_wrap(tw, n_u16, wi0 + 2u);
        const uint a2 = xf_load_u16_pair_wrap(tw, n_u16, wi0 + 4u);
        *out_hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask);
        *out_mid = (a1 << boff) | ((a2 >> rsh) & nz_mask);
        if (need_words >= 3) {
            const uint a3 = xf_load_u16_pair_wrap(tw, n_u16, wi0 + 6u);
            *out_lo = (a2 << boff) | ((a3 >> rsh) & nz_mask);
            if (need_words >= 4) {
                const uint a4 = xf_load_u16_pair_wrap(tw, n_u16, wi0 + 8u);
                *out_xlo = (a3 << boff) | ((a4 >> rsh) & nz_mask);
            } else {
                *out_xlo = 0u;
            }
        } else {
            *out_lo = 0u;
            *out_xlo = 0u;
        }
    }
}

// Compute 16 uniform cumulative step endpoints from (ka, m16).
#define XF_COMPUTE_E16(KA, M16) \
    const uint e00 = (uint)(KA) + (((M16) >>  0) & 1u); \
    const uint e01 = e00 + (uint)(KA) + (((M16) >>  1) & 1u); \
    const uint e02 = e01 + (uint)(KA) + (((M16) >>  2) & 1u); \
    const uint e03 = e02 + (uint)(KA) + (((M16) >>  3) & 1u); \
    const uint e04 = e03 + (uint)(KA) + (((M16) >>  4) & 1u); \
    const uint e05 = e04 + (uint)(KA) + (((M16) >>  5) & 1u); \
    const uint e06 = e05 + (uint)(KA) + (((M16) >>  6) & 1u); \
    const uint e07 = e06 + (uint)(KA) + (((M16) >>  7) & 1u); \
    const uint e10 = e07 + (uint)(KA) + (((M16) >>  8) & 1u); \
    const uint e11 = e10 + (uint)(KA) + (((M16) >>  9) & 1u); \
    const uint e12 = e11 + (uint)(KA) + (((M16) >> 10) & 1u); \
    const uint e13 = e12 + (uint)(KA) + (((M16) >> 11) & 1u); \
    const uint e14 = e13 + (uint)(KA) + (((M16) >> 12) & 1u); \
    const uint e15 = e14 + (uint)(KA) + (((M16) >> 13) & 1u); \
    const uint e16 = e15 + (uint)(KA) + (((M16) >> 14) & 1u); \
    const uint e17 = e16 + (uint)(KA) + (((M16) >> 15) & 1u)

// Extract 16 states (B=16) from a register-resident (hi, mid, lo, xlo) window with 0 global loads.
inline void xf_extract16_b16_from_win(
    const uint n_u16, const uint hi, const uint mid, const uint lo, const uint xlo,
    const uint e00, const uint e01, const uint e02, const uint e03,
    const uint e04, const uint e05, const uint e06, const uint e07,
    const uint e10, const uint e11, const uint e12, const uint e13,
    const uint e14, const uint e15, const uint e16, const uint e17,
    ushort s[16]
) {
    const ulong w01 = ((ulong)hi  << 32) | (ulong)mid;
    const ulong w12 = ((ulong)mid << 32) | (ulong)lo;
    if (n_u16 <= 48u) {
        s[ 0] = (ushort)(w01 >> (48u - e00)); s[ 1] = (ushort)(w01 >> (48u - e01));
        s[ 2] = (ushort)(w01 >> (48u - e02)); s[ 3] = (ushort)(w01 >> (48u - e03));
        s[ 4] = (ushort)(w01 >> (48u - e04)); s[ 5] = (ushort)(w01 >> (48u - e05));
        s[ 6] = (ushort)(w01 >> (48u - e06)); s[ 7] = (ushort)(w01 >> (48u - e07));
        s[ 8] = (ushort)(w01 >> (48u - e10)); s[ 9] = (ushort)(w01 >> (48u - e11));
        s[10] = (ushort)(w01 >> (48u - e12)); s[11] = (ushort)(w01 >> (48u - e13));
        s[12] = (ushort)(w01 >> (48u - e14)); s[13] = (ushort)(w01 >> (48u - e15));
        s[14] = (ushort)(w01 >> (48u - e16)); s[15] = (ushort)(w01 >> (48u - e17));
    } else if (n_u16 <= 64u) {
        s[ 0] = (ushort)(w01 >> (48u - e00)); s[ 1] = (ushort)(w01 >> (48u - e01));
        s[ 2] = (ushort)(w01 >> (48u - e02)); s[ 3] = (ushort)(w01 >> (48u - e03));
        s[ 4] = (ushort)(w01 >> (48u - e04)); s[ 5] = (ushort)(w01 >> (48u - e05));
        s[ 6] = (ushort)(w01 >> (48u - e06)); s[ 7] = (ushort)(w01 >> (48u - e07));
        s[ 8] = (ushort)(w01 >> (48u - e10)); s[ 9] = (ushort)(w01 >> (48u - e11));
        s[10] = (ushort)(w01 >> (48u - e12)); s[11] = (ushort)(w01 >> (48u - e13));
        s[12] = (ushort)(w12 >> (80u - e14)); s[13] = (ushort)(w12 >> (80u - e15));
        s[14] = (ushort)(w12 >> (80u - e16)); s[15] = (ushort)(w12 >> (80u - e17));
    } else if (n_u16 <= 80u) {
        s[ 0] = (ushort)(w01 >> (48u - e00)); s[ 1] = (ushort)(w01 >> (48u - e01));
        s[ 2] = (ushort)(w01 >> (48u - e02)); s[ 3] = (ushort)(w01 >> (48u - e03));
        s[ 4] = (ushort)(w01 >> (48u - e04)); s[ 5] = (ushort)(w01 >> (48u - e05));
        s[ 6] = (ushort)(w01 >> (48u - e06)); s[ 7] = (ushort)(w01 >> (48u - e07));
        s[ 8] = (ushort)(w12 >> (80u - e10)); s[ 9] = (ushort)(w12 >> (80u - e11));
        s[10] = (ushort)(w12 >> (80u - e12)); s[11] = (ushort)(w12 >> (80u - e13));
        s[12] = (ushort)(w12 >> (80u - e14)); s[13] = (ushort)(w12 >> (80u - e15));
        s[14] = (ushort)(w12 >> (80u - e16)); s[15] = (ushort)(w12 >> (80u - e17));
    } else {
        const ulong w23 = ((ulong)lo << 32) | (ulong)xlo;
        s[ 0] = (ushort)(w01 >> (48u - e00)); s[ 1] = (ushort)(w01 >> (48u - e01));
        s[ 2] = (ushort)(w01 >> (48u - e02)); s[ 3] = (ushort)(w01 >> (48u - e03));
        s[ 4] = (ushort)(w01 >> (48u - e04)); s[ 5] = (ushort)(w01 >> (48u - e05));
        s[ 6] = (ushort)(w01 >> (48u - e06)); s[ 7] = (ushort)(w01 >> (48u - e07));
        s[ 8] = (ushort)(w12 >> (80u - e10)); s[ 9] = (ushort)(w12 >> (80u - e11));
        s[10] = (ushort)(w12 >> (80u - e12)); s[11] = (ushort)(w12 >> (80u - e13));
        s[12] = (ushort)(w23 >> (112u - e14)); s[13] = (ushort)(w23 >> (112u - e15));
        s[14] = (ushort)(w23 >> (112u - e16)); s[15] = (ushort)(w23 >> (112u - e17));
    }
}

// (B4) Generic ALL 1/8 & 1/16 bpw Bresenham rungs (n16 in [24, 96], B=16, 0 B SLM)
//      Register-resident bitstream window: 3-5 aligned loads/lane instead of 48 scalar loads.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_s8_zeroslm_generic(
    __global const ushort *__restrict tw16_all,
    __global char         *__restrict W_i8,
    __global float        *__restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const int ka,                // floor(bpw) in [1..6]
    const uint frac_mask16,      // 16-bit Bresenham fractional schedule mask
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    int nt_n, nt_k;
    xf_strip_tile_coords(sg, &nt_n, &nt_k);
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;

    const uint m16        = (frac_mask16 == 1u) ? 0xAAAAu : (frac_mask16 & 0xFFFFu);
    const uint n_u16      = (uint)(16 * ka) + popcount(m16);
    const uint total_bits = n_u16 << 4;
    const long tile_idx   = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const ushort *tw = tw16_all + tile_idx * (long)n_u16;

    const uint sb = (lane == 0) ? (total_bits - 16u) : ((uint)lane * n_u16 - 16u);
    const int need_words = (n_u16 <= 48u) ? 2 : ((n_u16 <= 80u) ? 3 : 4);
    uint hi, mid, lo, xlo;
    xf_load_bitwin(tw, n_u16, sb, need_words, &hi, &mid, &lo, &xlo);

    XF_COMPUTE_E16(ka, m16);
    ushort s[16];
    xf_extract16_b16_from_win(n_u16, hi, mid, lo, xlo,
                              e00, e01, e02, e03, e04, e05, e06, e07,
                              e10, e11, e12, e13, e14, e15, e16, e17, s);

    const uint c0_lo = xf_v4_quad_s8_3600(s[0], s[1], s[ 8], s[ 9]);
    const uint c0_hi = xf_v4_quad_s8_3600(s[2], s[3], s[10], s[11]);
    const uint c1_lo = xf_v4_quad_s8_3600(s[4], s[5], s[12], s[13]);
    const uint c1_hi = xf_v4_quad_s8_3600(s[6], s[7], s[14], s[15]);

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// (B5) Specialized B=18 K=4.0 (0 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_s8_zeroslm_b18_k4(
    __global const uint *__restrict trel,
    __global char       *__restrict W_i8,
    __global float      *__restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    int nt_n, nt_k;
    xf_strip_tile_coords(sg, &nt_n, &nt_k);
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;
    const long tile_idx = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const uint *tw = trel + tile_idx * 32L;

    const uint prev = xf_load_be16(tw[(lane * 2 - 1) & 31]);
    const uint w0   = xf_load_be16(tw[lane * 2]);
    const uint w1   = xf_load_be16(tw[lane * 2 + 1]);

    const uint c0_lo = xf_v4_quad_s8_b18_3600(
        xf_extract_k4_b18(w0, prev, 28u), xf_extract_k4_b18(w0, prev, 24u),
        xf_extract_k4_b18(w1, w0,   28u), xf_extract_k4_b18(w1, w0,   24u));
    const uint c0_hi = xf_v4_quad_s8_b18_3600(
        xf_extract_k4_b18(w0, prev, 20u), xf_extract_k4_b18(w0, prev, 16u),
        xf_extract_k4_b18(w1, w0,   20u), xf_extract_k4_b18(w1, w0,   16u));
    const uint c1_lo = xf_v4_quad_s8_b18_3600(
        xf_extract_k4_b18(w0, prev, 12u), xf_extract_k4_b18(w0, prev,  8u),
        xf_extract_k4_b18(w1, w0,   12u), xf_extract_k4_b18(w1, w0,    8u));
    const uint c1_hi = xf_v4_quad_s8_b18_3600(
        xf_extract_k4_b18(w0, prev,  4u), xf_extract_k4_b18(w0, prev,  0u),
        xf_extract_k4_b18(w1, w0,    4u), xf_extract_k4_b18(w1, w0,    0u));

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// Extract 16 states (B=18) from a register-resident (hi, mid, lo, xlo) window starting at sb = base - 18.
inline void xf_extract16_b18_from_win(
    const uint n_u16, const uint hi, const uint mid, const uint lo, const uint xlo,
    const uint e00, const uint e01, const uint e02, const uint e03,
    const uint e04, const uint e05, const uint e06, const uint e07,
    const uint e10, const uint e11, const uint e12, const uint e13,
    const uint e14, const uint e15, const uint e16, const uint e17,
    uint s[16]
) {
    // With sb = base - 18, state j spans [sb + e .. sb + e + 17], so shift = 46 - e in w01 ([0..63]).
    const ulong w01 = ((ulong)hi  << 32) | (ulong)mid;
    const ulong w12 = ((ulong)mid << 32) | (ulong)lo;
    if (n_u16 <= 46u) {
        s[ 0] = (uint)(w01 >> (46u - e00)) & 0x3FFFFu; s[ 1] = (uint)(w01 >> (46u - e01)) & 0x3FFFFu;
        s[ 2] = (uint)(w01 >> (46u - e02)) & 0x3FFFFu; s[ 3] = (uint)(w01 >> (46u - e03)) & 0x3FFFFu;
        s[ 4] = (uint)(w01 >> (46u - e04)) & 0x3FFFFu; s[ 5] = (uint)(w01 >> (46u - e05)) & 0x3FFFFu;
        s[ 6] = (uint)(w01 >> (46u - e06)) & 0x3FFFFu; s[ 7] = (uint)(w01 >> (46u - e07)) & 0x3FFFFu;
        s[ 8] = (uint)(w01 >> (46u - e10)) & 0x3FFFFu; s[ 9] = (uint)(w01 >> (46u - e11)) & 0x3FFFFu;
        s[10] = (uint)(w01 >> (46u - e12)) & 0x3FFFFu; s[11] = (uint)(w01 >> (46u - e13)) & 0x3FFFFu;
        s[12] = (uint)(w01 >> (46u - e14)) & 0x3FFFFu; s[13] = (uint)(w01 >> (46u - e15)) & 0x3FFFFu;
        s[14] = (uint)(w01 >> (46u - e16)) & 0x3FFFFu; s[15] = (uint)(w01 >> (46u - e17)) & 0x3FFFFu;
    } else if (n_u16 <= 78u) {
        s[ 0] = (uint)(w01 >> (46u - e00)) & 0x3FFFFu; s[ 1] = (uint)(w01 >> (46u - e01)) & 0x3FFFFu;
        s[ 2] = (uint)(w01 >> (46u - e02)) & 0x3FFFFu; s[ 3] = (uint)(w01 >> (46u - e03)) & 0x3FFFFu;
        s[ 4] = (uint)(w01 >> (46u - e04)) & 0x3FFFFu; s[ 5] = (uint)(w01 >> (46u - e05)) & 0x3FFFFu;
        s[ 6] = (uint)(w01 >> (46u - e06)) & 0x3FFFFu; s[ 7] = (uint)(w01 >> (46u - e07)) & 0x3FFFFu;
        s[ 8] = (uint)(e10 <= 46u ? (w01 >> (46u - e10)) : (w12 >> (78u - e10))) & 0x3FFFFu;
        s[ 9] = (uint)(e11 <= 46u ? (w01 >> (46u - e11)) : (w12 >> (78u - e11))) & 0x3FFFFu;
        s[10] = (uint)(e12 <= 46u ? (w01 >> (46u - e12)) : (w12 >> (78u - e12))) & 0x3FFFFu;
        s[11] = (uint)(e13 <= 46u ? (w01 >> (46u - e13)) : (w12 >> (78u - e13))) & 0x3FFFFu;
        s[12] = (uint)(w12 >> (78u - e14)) & 0x3FFFFu; s[13] = (uint)(w12 >> (78u - e15)) & 0x3FFFFu;
        s[14] = (uint)(w12 >> (78u - e16)) & 0x3FFFFu; s[15] = (uint)(w12 >> (78u - e17)) & 0x3FFFFu;
    } else {
        const ulong w23 = ((ulong)lo << 32) | (ulong)xlo;
        s[ 0] = (uint)(w01 >> (46u - e00)) & 0x3FFFFu; s[ 1] = (uint)(w01 >> (46u - e01)) & 0x3FFFFu;
        s[ 2] = (uint)(w01 >> (46u - e02)) & 0x3FFFFu; s[ 3] = (uint)(w01 >> (46u - e03)) & 0x3FFFFu;
        s[ 4] = (uint)(w01 >> (46u - e04)) & 0x3FFFFu; s[ 5] = (uint)(w01 >> (46u - e05)) & 0x3FFFFu;
        s[ 6] = (uint)(e06 <= 46u ? (w01 >> (46u - e06)) : (w12 >> (78u - e06))) & 0x3FFFFu;
        s[ 7] = (uint)(e07 <= 46u ? (w01 >> (46u - e07)) : (w12 >> (78u - e07))) & 0x3FFFFu;
        s[ 8] = (uint)(e10 <= 46u ? (w01 >> (46u - e10)) : (w12 >> (78u - e10))) & 0x3FFFFu;
        s[ 9] = (uint)(w12 >> (78u - e11)) & 0x3FFFFu;
        s[10] = (uint)(w12 >> (78u - e12)) & 0x3FFFFu;
        s[11] = (uint)(w12 >> (78u - e13)) & 0x3FFFFu;
        s[12] = (uint)(e14 <= 78u ? (w12 >> (78u - e14)) : (w23 >> (110u - e14))) & 0x3FFFFu;
        s[13] = (uint)(e15 <= 78u ? (w12 >> (78u - e15)) : (w23 >> (110u - e15))) & 0x3FFFFu;
        s[14] = (uint)(e16 <= 78u ? (w12 >> (78u - e16)) : (w23 >> (110u - e16))) & 0x3FFFFu;
        s[15] = (uint)(e17 <= 78u ? (w12 >> (78u - e17)) : (w23 >> (110u - e17))) & 0x3FFFFu;
    }
}

// (B6) Generic ALL 1/8 & 1/16 bpw Bresenham rungs for B=18 (0 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_s8_zeroslm_b18_generic(
    __global const ushort *__restrict tw16_all,
    __global char         *__restrict W_i8,
    __global float        *__restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const int ka,
    const uint frac_mask16,
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    int nt_n, nt_k;
    xf_strip_tile_coords(sg, &nt_n, &nt_k);
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;

    const uint m16        = (frac_mask16 == 1u) ? 0xAAAAu : (frac_mask16 & 0xFFFFu);
    const uint n_u16      = (uint)(16 * ka) + popcount(m16);
    const uint total_bits = n_u16 << 4;
    const long tile_idx   = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const ushort *tw = tw16_all + tile_idx * (long)n_u16;

    const uint sb = (lane == 0) ? (total_bits - 18u) : ((uint)lane * n_u16 - 18u);
    const int need_words = (n_u16 <= 46u) ? 2 : ((n_u16 <= 78u) ? 3 : 4);
    uint hi, mid, lo, xlo;
    xf_load_bitwin(tw, n_u16, sb, need_words, &hi, &mid, &lo, &xlo);

    XF_COMPUTE_E16(ka, m16);
    uint s[16];
    xf_extract16_b18_from_win(n_u16, hi, mid, lo, xlo,
                              e00, e01, e02, e03, e04, e05, e06, e07,
                              e10, e11, e12, e13, e14, e15, e16, e17, s);

    const uint c0_lo = xf_v4_quad_s8_b18_3600(s[0], s[1], s[ 8], s[ 9]);
    const uint c0_hi = xf_v4_quad_s8_b18_3600(s[2], s[3], s[10], s[11]);
    const uint c1_lo = xf_v4_quad_s8_b18_3600(s[4], s[5], s[12], s[13]);
    const uint c1_hi = xf_v4_quad_s8_b18_3600(s[6], s[7], s[14], s[15]);

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// (B7) Exact FP16 Horner cubic02 L2-strip [n_cnt, K] half (zero 0x3600 quantization loss!)
//      Supports ALL 1/8 & 1/16 bpw Bresenham rungs for both B=16 (is_b18==0) and B=18 (is_b18!=0).
//      Pair with (A5) xefitq_v4_prefill_rot_f16 + (C2) xefitq_v4_gemm_f16_32x32_h128_epilogue
//      for high-sensitivity architectures (e.g., Gemma-4 12B) without A8 activation quantization.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_f16_generic(
    __global const ushort *__restrict tw16_all,
    __global ushort       *__restrict W_f16,    // [n_cnt, K] row-major binary16
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const int ka,
    const uint frac_mask16,
    const int is_b18
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    int nt_n, nt_k;
    xf_strip_tile_coords(sg, &nt_n, &nt_k);
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;

    const uint m16        = (frac_mask16 == 1u) ? 0xAAAAu : (frac_mask16 & 0xFFFFu);
    const uint n_u16      = (uint)(16 * ka) + popcount(m16);
    const uint total_bits = n_u16 << 4;
    const long tile_idx   = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const ushort *tw = tw16_all + tile_idx * (long)n_u16;

    XF_COMPUTE_E16(ka, m16);
    uint b[16];
    if (is_b18 != 0) {
        const uint sb = (lane == 0) ? (total_bits - 18u) : ((uint)lane * n_u16 - 18u);
        const int need_words = (n_u16 <= 46u) ? 2 : ((n_u16 <= 78u) ? 3 : 4);
        uint hi, mid, lo, xlo;
        xf_load_bitwin(tw, n_u16, sb, need_words, &hi, &mid, &lo, &xlo);
        uint s[16];
        xf_extract16_b18_from_win(n_u16, hi, mid, lo, xlo,
                                  e00, e01, e02, e03, e04, e05, e06, e07,
                                  e10, e11, e12, e13, e14, e15, e16, e17, s);
        #pragma unroll
        for (int j = 0; j < 16; ++j) b[j] = xf_bsum_b18_6400(s[j]);
    } else {
        const uint sb = (lane == 0) ? (total_bits - 16u) : ((uint)lane * n_u16 - 16u);
        const int need_words = (n_u16 <= 48u) ? 2 : ((n_u16 <= 80u) ? 3 : 4);
        uint hi, mid, lo, xlo;
        xf_load_bitwin(tw, n_u16, sb, need_words, &hi, &mid, &lo, &xlo);
        ushort s[16];
        xf_extract16_b16_from_win(n_u16, hi, mid, lo, xlo,
                                  e00, e01, e02, e03, e04, e05, e06, e07,
                                  e10, e11, e12, e13, e14, e15, e16, e17, s);
        #pragma unroll
        for (int j = 0; j < 16; ++j) b[j] = xf_bsum_b16_6400(s[j]);
    }

    const uint2 c0_lo = (uint2)(xf_v4_pair_f16_u32(b[0], b[1]), xf_v4_pair_f16_u32(b[ 8], b[ 9]));
    const uint2 c0_hi = (uint2)(xf_v4_pair_f16_u32(b[2], b[3]), xf_v4_pair_f16_u32(b[10], b[11]));
    const uint2 c1_lo = (uint2)(xf_v4_pair_f16_u32(b[4], b[5]), xf_v4_pair_f16_u32(b[12], b[13]));
    const uint2 c1_hi = (uint2)(xf_v4_pair_f16_u32(b[6], b[7]), xf_v4_pair_f16_u32(b[14], b[15]));

    xf_emit_tile_rowmajor_f16(c0_lo, c0_hi, c1_lo, c1_hi, W_f16, n0, k0, K, lane);
}
#undef XF_COMPUTE_E16

// ===========================================================================
// (C) Local=512 (8x4 SGs = 32Mx32N/SG, 64 acc GRFs, 256-GRF legal)
//     (C1) s8 x s8 XMX DPAS GEMM with zero-repack L2-strip transpose read
//     (C2) exact FP16 XMX DPAS GEMM with zero-repack L2-strip transpose read
//     Both include fused (w_scale * H_128_out * svh + optional residual) -> BF16.
//
// Grid: (ceil(n_cnt / 128), ceil(M / 256), 1), Local: (512, 1, 1).
// (C1) requires K % 64 == 0; (C2) requires K % 32 == 0; apply_out_h128 != 0 requires n_cnt % 128 == 0.
// ===========================================================================
#ifdef XEFITQ_PORTABLE_CPU
inline int8 xf_cpu_dpas_s8(
    __global const char *A_i8,
    __global const char *W_i8,
    const int M, const int n_cnt, const int K,
    const int m0, const int n0, const int k0,
    const int lane, int8 acc
) {
    const int gn = n0 + lane;
    if (gn >= n_cnt) return acc;
    int r[8];
    r[0] = acc.s0; r[1] = acc.s1; r[2] = acc.s2; r[3] = acc.s3;
    r[4] = acc.s4; r[5] = acc.s5; r[6] = acc.s6; r[7] = acc.s7;
    for (int m_i = 0; m_i < 8; ++m_i) {
        const int gm = m0 + m_i;
        if (gm < M) {
            int s = r[m_i];
            __global const char *ap = A_i8 + (long)gm * K + k0;
            __global const char *wp = W_i8 + (long)gn * K + k0;
            for (int kk = 0; kk < 32; ++kk) {
                s += (int)ap[kk] * (int)wp[kk];
            }
            r[m_i] = s;
        }
    }
    return (int8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}

inline float8 xf_cpu_dpas_f16(
    __global const ushort *A_f16,
    __global const ushort *W_f16,
    const int M, const int n_cnt, const int K,
    const int m0, const int n0, const int k0,
    const int lane, float8 acc
) {
    const int gn = n0 + lane;
    if (gn >= n_cnt) return acc;
    float r[8];
    r[0] = acc.s0; r[1] = acc.s1; r[2] = acc.s2; r[3] = acc.s3;
    r[4] = acc.s4; r[5] = acc.s5; r[6] = acc.s6; r[7] = acc.s7;
    for (int m_i = 0; m_i < 8; ++m_i) {
        const int gm = m0 + m_i;
        if (gm < M) {
            float s = r[m_i];
            __global const ushort *ap = A_f16 + (long)gm * K + k0;
            __global const ushort *wp = W_f16 + (long)gn * K + k0;
            for (int kk = 0; kk < 16; ++kk) {
                s += (float)as_half(ap[kk]) * (float)as_half(wp[kk]);
            }
            r[m_i] = s;
        }
    }
    return (float8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}
#endif

// (C1) High-throughput s8 x s8 XMX DPAS GEMM
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_gemm_s8s8_32x32_h128_epilogue(
    __global const char   *__restrict A_i8,       // [M, K] row-major s8
    __global const float  *__restrict Sx,         // [M] per-row activation scale
    __global const char   *__restrict W_i8,       // [n_cnt, K] row-major s8 L2-strip (ZERO repack)
    __global const half   *__restrict Svh,        // [N_tot] FP16 output scale vector
    __global const ushort *__restrict Res_bf16,   // [M, ldc] optional residual (may be NULL)
    __global ushort       *__restrict Y,          // [M, ldc] output BF16
    const int M,
    const int n_cnt,
    const int K,
    const int n_begin,
    const int ldc,
    const int col_off,
    const int n_out,
    const float w_scale,                          // sw_3600 * g_scale (uniform across H_128)
    const int apply_out_h128,                     // 1 = fused Kronecker H_128_out, 0 = direct
    const int has_residual                        // 1 = Y += Res_bf16
) {
    // Conflict-free SLM for H_4 butterfly across the 4 N-subgroups (sg_n = 0..3):
    // 32 SGs x 2 N-tiles x 8 rows x 16 lanes x 4 B = 32 KiB (1 WG/Xe-core at 256-GRF).
    __local float slm_epi[32][2][8][16];

    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    int wg_x = (int)get_group_id(0);
    int wg_y = (int)get_group_id(1);
    if (gx_tot > 1) {
        const int lin_wg = wg_y * gx_tot + wg_x;
        const int panel_n = 8;
        const int wg_per_panel = panel_n * gy_tot;
        const int panel_id = lin_wg / wg_per_panel;
        const int rem      = lin_wg - panel_id * wg_per_panel;
        const int first_nx = panel_id * panel_n;
        const int pn_w     = min(panel_n, gx_tot - first_nx);
        wg_y = rem / pn_w;
        wg_x = first_nx + (rem - wg_y * pn_w);
    }

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int m0   = wg_y * 256 + sg_m * 32;
    const int n0   = wg_x * 128 + sg_n * 32;
    const bool live_m = (m0 < M);
    const bool live0  = (n0 < n_cnt);
    const bool live1  = (n0 + 16 < n_cnt);
    const int  n1_s   = live1 ? (n0 + 16) : n0;

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);

#ifdef XEFITQ_PORTABLE_CPU
    if (live_m && live0) {
        for (int k0 = 0; k0 < K; k0 += 64) {
            c0 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  0, n0,   k0, lane, c0);
            c1 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  8, n0,   k0, lane, c1);
            c2 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 16, n0,   k0, lane, c2);
            c3 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 24, n0,   k0, lane, c3);
            d0 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  0, n1_s, k0, lane, d0);
            d1 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  8, n1_s, k0, lane, d1);
            d2 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 16, n1_s, k0, lane, d2);
            d3 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 24, n1_s, k0, lane, d3);

            c0 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  0, n0,   k0 + 32, lane, c0);
            c1 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  8, n0,   k0 + 32, lane, c1);
            c2 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 16, n0,   k0 + 32, lane, c2);
            c3 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 24, n0,   k0 + 32, lane, c3);
            d0 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  0, n1_s, k0 + 32, lane, d0);
            d1 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  8, n1_s, k0 + 32, lane, d1);
            d2 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 16, n1_s, k0 + 32, lane, d2);
            d3 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 24, n1_s, k0 + 32, lane, d3);
        }
    }
#else
    if (live_m && live0) {
        if (sg_n == 0) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(0, m0));
            if (64 < K) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(32, m0));
            }
        }
        if (sg_m == 0) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(0, n0));
            if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(0, n1_s));
            if (64 < K) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(16, n0));
                if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(16, n1_s));
            }
        }

        #define XF_MM(AB, OFF, B0, B1, C, D) { \
            const short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
            C = intel_sub_group_i8_i8_matrix_mad_k32(_a, B0, C); \
            D = intel_sub_group_i8_i8_matrix_mad_k32(_a, B1, D); }

        __attribute__((opencl_unroll_hint(1)))
        for (int k0 = 0; k0 < K; k0 += 64) {
            if (k0 + 128 < K) {
                const int kp = k0 + 128;
                if (sg_n == 0) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(kp >> 1, m0));
                }
                if (sg_m == 0) {
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(kp >> 2, n0));
                    if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(kp >> 2, n1_s));
                }
            }
            ushort a0[64];
            uint w0a[8], w1a[8], w0b[8], w1b[8];
            intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, m0), a0);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_i8, K, n_cnt, K, (int2)(k0 >> 2,       n0),   w0a);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_i8, K, n_cnt, K, (int2)(k0 >> 2,       n1_s), w1a);
            const int8 ba0 = as_int8(vload8(0, w0a)), ba1 = as_int8(vload8(0, w1a));
            XF_MM(a0,  0, ba0, ba1, c0, d0);
            XF_MM(a0,  8, ba0, ba1, c1, d1);
            XF_MM(a0, 16, ba0, ba1, c2, d2);
            XF_MM(a0, 24, ba0, ba1, c3, d3);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_i8, K, n_cnt, K, (int2)((k0 >> 2) + 8, n0),   w0b);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_i8, K, n_cnt, K, (int2)((k0 >> 2) + 8, n1_s), w1b);
            const int8 bb0 = as_int8(vload8(0, w0b)), bb1 = as_int8(vload8(0, w1b));
            XF_MM(a0, 32, bb0, bb1, c0, d0);
            XF_MM(a0, 40, bb0, bb1, c1, d1);
            XF_MM(a0, 48, bb0, bb1, c2, d2);
            XF_MM(a0, 56, bb0, bb1, c3, d3);
        }
        #undef XF_MM
    }
#endif

    // Fused Epilogue: Sx[m] * w_scale -> optional H_128_out -> svh[n] -> optional residual -> BF16
    const float sv0 = (n0 + lane < n_cnt)      ? (float)Svh[n_begin + n0 + lane]      : 0.0f;
    const float sv1 = (n0 + 16 + lane < n_cnt) ? (float)Svh[n_begin + n0 + 16 + lane] : 0.0f;
    const int colx0 = col_off + n_begin + n0;
    const int colx1 = colx0 + 16;
    const int n_span = live1 ? 32 : 16;
    const float k_h128 = w_scale * INV_SQRT128_F32;

    const float8 f0 = convert_float8(c0), f1 = convert_float8(c1), f2 = convert_float8(c2), f3 = convert_float8(c3);
    const float8 g0 = convert_float8(d0), g1 = convert_float8(d1), g2 = convert_float8(d2), g3 = convert_float8(d3);

#ifdef XEFITQ_PORTABLE_CPU
#define XF_EPI_BLOCK_WRITE8(COLX, ROW0, OB) { \
    for (int _rr = 0; _rr < 8; ++_rr) Y[(long)((ROW0) + _rr) * ldc + (COLX) + lane] = OB[_rr]; \
}
#else
#define XF_EPI_BLOCK_WRITE8(COLX, ROW0, OB) \
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)((COLX), (ROW0)), OB)
#endif

    if (apply_out_h128 != 0) {
        const int g0_sg = sg_m * 4;
        const bool fast_h128_st = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) &&
                                  ((n_cnt & 31) == 0) && (m0 + 32 <= M) &&
                                  (n_begin + n0 + n_span <= n_out) && (colx0 + n_span <= ldc);
        #define XF_EPI_H128(FA, FB, ROFF) { \
            const float8 _t0 = (FA) + (FB); \
            const float8 _t1 = (FA) - (FB); \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) { \
                slm_epi[sg][0][_e][lane] = xf_fwht16_lane(_t0[_e], lane); \
                slm_epi[sg][1][_e][lane] = xf_fwht16_lane(_t1[_e], lane); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (live_m && live0) { \
                if (fast_h128_st) { \
                    const float8 _scv = vload8(0, Sx + m0 + (ROFF)) * k_h128; \
                    ushort _y0[8], _y1[8]; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _v0 = xf_h4(slm_epi[g0_sg][0][_e][lane], slm_epi[g0_sg + 1][0][_e][lane], \
                                                slm_epi[g0_sg + 2][0][_e][lane], slm_epi[g0_sg + 3][0][_e][lane], sg_n) * (_scv[_e] * sv0); \
                        const float _v1 = xf_h4(slm_epi[g0_sg][1][_e][lane], slm_epi[g0_sg + 1][1][_e][lane], \
                                                slm_epi[g0_sg + 2][1][_e][lane], slm_epi[g0_sg + 3][1][_e][lane], sg_n) * (_scv[_e] * sv1); \
                        _y0[_e] = xf_f32_to_bf16(_v0); \
                        _y1[_e] = xf_f32_to_bf16(_v1); \
                    } \
                    XF_EPI_BLOCK_WRITE8(colx0, m0 + (ROFF), _y0); \
                    if (live1) XF_EPI_BLOCK_WRITE8(colx1, m0 + (ROFF), _y1); \
                } else { \
                    const bool _ok0 = (n0 + lane < n_cnt) && (n_begin + n0 + lane < n_out) && (colx0 + lane < ldc); \
                    const bool _ok1 = (n0 + 16 + lane < n_cnt) && (n_begin + n0 + 16 + lane < n_out) && (colx1 + lane < ldc); \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const int _gm = m0 + (ROFF) + _e; \
                        if (_gm < M) { \
                            const float _sc = Sx[_gm] * k_h128; \
                            const float _v0 = xf_h4(slm_epi[g0_sg][0][_e][lane], slm_epi[g0_sg + 1][0][_e][lane], \
                                                    slm_epi[g0_sg + 2][0][_e][lane], slm_epi[g0_sg + 3][0][_e][lane], sg_n) * _sc * sv0; \
                            const float _v1 = xf_h4(slm_epi[g0_sg][1][_e][lane], slm_epi[g0_sg + 1][1][_e][lane], \
                                                    slm_epi[g0_sg + 2][1][_e][lane], slm_epi[g0_sg + 3][1][_e][lane], sg_n) * _sc * sv1; \
                            const long _row_off = (long)_gm * ldc; \
                            if (_ok0) { \
                                const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx0 + lane]) : 0.0f; \
                                Y[_row_off + colx0 + lane] = xf_f32_to_bf16(_v0 + _r); \
                            } \
                            if (_ok1) { \
                                const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx1 + lane]) : 0.0f; \
                                Y[_row_off + colx1 + lane] = xf_f32_to_bf16(_v1 + _r); \
                            } \
                        } \
                    } \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        }
        XF_EPI_H128(f0, g0,  0);
        XF_EPI_H128(f1, g1,  8);
        XF_EPI_H128(f2, g2, 16);
        XF_EPI_H128(f3, g3, 24);
        #undef XF_EPI_H128
    } else if (live_m && live0) {
        const bool ok0 = (n0 + lane < n_cnt) && (n_begin + n0 + lane < n_out) && (colx0 + lane < ldc);
        const bool ok1 = (n0 + 16 + lane < n_cnt) && (n_begin + n0 + 16 + lane < n_out) && (colx1 + lane < ldc);
#ifndef XEFITQ_PORTABLE_CPU
        if ((has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) &&
            ((n_cnt & 31) == 0) && (m0 + 32 <= M) &&
            (n_begin + n0 + n_span <= n_out) && (colx0 + n_span <= ldc)) {
            const float8 s0 = vload8(0, Sx + m0)      * w_scale;
            const float8 s1 = vload8(0, Sx + m0 + 8)  * w_scale;
            const float8 s2 = vload8(0, Sx + m0 + 16) * w_scale;
            const float8 s3 = vload8(0, Sx + m0 + 24) * w_scale;
            #define XF_ST2(FA, FB, S, ROFF) { \
                const float8 _a = (FA) * ((S) * sv0); \
                const float8 _b = (FB) * ((S) * sv1); \
                ushort _y0[8], _y1[8]; \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { _y0[_r] = xf_f32_to_bf16(_a[_r]); _y1[_r] = xf_f32_to_bf16(_b[_r]); } \
                intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)(colx0, m0 + (ROFF)), _y0); \
                if (live1) intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)(colx1, m0 + (ROFF)), _y1); \
            }
            XF_ST2(f0, g0, s0,  0);
            XF_ST2(f1, g1, s1,  8);
            XF_ST2(f2, g2, s2, 16);
            XF_ST2(f3, g3, s3, 24);
            #undef XF_ST2
        } else
#endif
        {
            #define XF_SC2(FA, FB, ROFF) { \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { \
                    const int _gm = m0 + (ROFF) + _r; \
                    if (_gm < M) { \
                        const float _sc = Sx[_gm] * w_scale; \
                        const long _row_off = (long)_gm * ldc; \
                        if (ok0) { \
                            const float _res = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx0 + lane]) : 0.0f; \
                            Y[_row_off + colx0 + lane] = xf_f32_to_bf16((FA)[_r] * _sc * sv0 + _res); \
                        } \
                        if (ok1) { \
                            const float _res = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx1 + lane]) : 0.0f; \
                            Y[_row_off + colx1 + lane] = xf_f32_to_bf16((FB)[_r] * _sc * sv1 + _res); \
                        } \
                    } \
                } \
            }
            XF_SC2(f0, g0,  0);
            XF_SC2(f1, g1,  8);
            XF_SC2(f2, g2, 16);
            XF_SC2(f3, g3, 24);
            #undef XF_SC2
        }
    }
#undef XF_EPI_BLOCK_WRITE8
}

// (C2) Exact FP16 XMX DPAS GEMM (zero A8 / 0x3600 quantization loss; Gemma-4 / sensitive layers)
//      Local=512 (8x4 SGs = 32Mx32N/SG, 64 acc GRFs, 256-GRF legal). Requires K % 32 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_gemm_f16_32x32_h128_epilogue(
    __global const ushort *__restrict A_f16,      // [M, K] row-major binary16
    __global const ushort *__restrict W_f16,      // [n_cnt, K] row-major binary16 L2-strip (ZERO repack)
    __global const half   *__restrict Svh,        // [N_tot] FP16 output scale vector
    __global const ushort *__restrict Res_bf16,   // [M, ldc] optional residual (may be NULL)
    __global ushort       *__restrict Y,          // [M, ldc] output BF16
    const int M,
    const int n_cnt,
    const int K,
    const int n_begin,
    const int ldc,
    const int col_off,
    const int n_out,
    const float w_scale,                          // g_scale (uniform across H_128)
    const int apply_out_h128,                     // 1 = fused Kronecker H_128_out, 0 = direct
    const int has_residual                        // 1 = Y += Res_bf16
) {
    __local float slm_epi[32][2][8][16];

    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    int wg_x = (int)get_group_id(0);
    int wg_y = (int)get_group_id(1);
    if (gx_tot > 1) {
        const int lin_wg = wg_y * gx_tot + wg_x;
        const int panel_n = 8;
        const int wg_per_panel = panel_n * gy_tot;
        const int panel_id = lin_wg / wg_per_panel;
        const int rem      = lin_wg - panel_id * wg_per_panel;
        const int first_nx = panel_id * panel_n;
        const int pn_w     = min(panel_n, gx_tot - first_nx);
        wg_y = rem / pn_w;
        wg_x = first_nx + (rem - wg_y * pn_w);
    }

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int m0   = wg_y * 256 + sg_m * 32;
    const int n0   = wg_x * 128 + sg_n * 32;
    const bool live_m = (m0 < M);
    const bool live0  = (n0 < n_cnt);
    const bool live1  = (n0 + 16 < n_cnt);
    const int  n1_s   = live1 ? (n0 + 16) : n0;

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);
    float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f);

#ifdef XEFITQ_PORTABLE_CPU
    if (live_m && live0) {
        for (int k0 = 0; k0 < K; k0 += 32) {
            f0 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 +  0, n0,   k0, lane, f0);
            f1 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 +  8, n0,   k0, lane, f1);
            f2 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 + 16, n0,   k0, lane, f2);
            f3 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 + 24, n0,   k0, lane, f3);
            g0 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 +  0, n1_s, k0, lane, g0);
            g1 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 +  8, n1_s, k0, lane, g1);
            g2 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 + 16, n1_s, k0, lane, g2);
            g3 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 + 24, n1_s, k0, lane, g3);

            f0 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 +  0, n0,   k0 + 16, lane, f0);
            f1 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 +  8, n0,   k0 + 16, lane, f1);
            f2 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 + 16, n0,   k0 + 16, lane, f2);
            f3 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 + 24, n0,   k0 + 16, lane, f3);
            g0 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 +  0, n1_s, k0 + 16, lane, g0);
            g1 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 +  8, n1_s, k0 + 16, lane, g1);
            g2 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 + 16, n1_s, k0 + 16, lane, g2);
            g3 = xf_cpu_dpas_f16(A_f16, W_f16, M, n_cnt, K, m0 + 24, n1_s, k0 + 16, lane, g3);
        }
    }
#else
    if (live_m && live0) {
        const int stride_b = K * 2;
        if (sg_n == 0) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_f16, stride_b, M, stride_b, (int2)(0, m0));
            if (32 < K) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_f16, stride_b, M, stride_b, (int2)(32, m0));
            }
        }
        if (sg_m == 0) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_f16, stride_b, n_cnt, stride_b, (int2)(0, n0));
            if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_f16, stride_b, n_cnt, stride_b, (int2)(0, n1_s));
            if (32 < K) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_f16, stride_b, n_cnt, stride_b, (int2)(16, n0));
                if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_f16, stride_b, n_cnt, stride_b, (int2)(16, n1_s));
            }
        }

        #define XF_MM_F16(AB, OFF, B0, B1, C, D) { \
            const short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
            C = intel_sub_group_f16_f16_matrix_mad_k16(_a, B0, C); \
            D = intel_sub_group_f16_f16_matrix_mad_k16(_a, B1, D); }

        __attribute__((opencl_unroll_hint(1)))
        for (int k0 = 0; k0 < K; k0 += 32) {
            if (k0 + 64 < K) {
                const int kp = k0 + 64;
                if (sg_n == 0) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_f16, stride_b, M, stride_b, (int2)(kp, m0));
                }
                if (sg_m == 0) {
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_f16, stride_b, n_cnt, stride_b, (int2)(kp >> 1, n0));
                    if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_f16, stride_b, n_cnt, stride_b, (int2)(kp >> 1, n1_s));
                }
            }
            ushort a0[64];
            uint w0a[8], w1a[8], w0b[8], w1b[8];
            intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)A_f16, stride_b, M, stride_b, (int2)(k0, m0), a0);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_f16, stride_b, n_cnt, stride_b, (int2)(k0 >> 1,       n0),   w0a);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_f16, stride_b, n_cnt, stride_b, (int2)(k0 >> 1,       n1_s), w1a);
            const int8 ba0 = as_int8(vload8(0, w0a)), ba1 = as_int8(vload8(0, w1a));
            XF_MM_F16(a0,  0, ba0, ba1, f0, g0);
            XF_MM_F16(a0,  8, ba0, ba1, f1, g1);
            XF_MM_F16(a0, 16, ba0, ba1, f2, g2);
            XF_MM_F16(a0, 24, ba0, ba1, f3, g3);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_f16, stride_b, n_cnt, stride_b, (int2)((k0 >> 1) + 8, n0),   w0b);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_f16, stride_b, n_cnt, stride_b, (int2)((k0 >> 1) + 8, n1_s), w1b);
            const int8 bb0 = as_int8(vload8(0, w0b)), bb1 = as_int8(vload8(0, w1b));
            XF_MM_F16(a0, 32, bb0, bb1, f0, g0);
            XF_MM_F16(a0, 40, bb0, bb1, f1, g1);
            XF_MM_F16(a0, 48, bb0, bb1, f2, g2);
            XF_MM_F16(a0, 56, bb0, bb1, f3, g3);
        }
        #undef XF_MM_F16
    }
#endif

    const float sv0 = (n0 + lane < n_cnt)      ? (float)Svh[n_begin + n0 + lane]      : 0.0f;
    const float sv1 = (n0 + 16 + lane < n_cnt) ? (float)Svh[n_begin + n0 + 16 + lane] : 0.0f;
    const int colx0 = col_off + n_begin + n0;
    const int colx1 = colx0 + 16;
    const int n_span = live1 ? 32 : 16;
    const float k_h128 = w_scale * INV_SQRT128_F32;

#ifdef XEFITQ_PORTABLE_CPU
#define XF_F16_BLOCK_WRITE8(COLX, ROW0, OB) { \
    for (int _rr = 0; _rr < 8; ++_rr) Y[(long)((ROW0) + _rr) * ldc + (COLX) + lane] = OB[_rr]; \
}
#else
#define XF_F16_BLOCK_WRITE8(COLX, ROW0, OB) \
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)((COLX), (ROW0)), OB)
#endif

    if (apply_out_h128 != 0) {
        const int g0_sg = sg_m * 4;
        const bool fast_h128_st = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) &&
                                  ((n_cnt & 31) == 0) && (m0 + 32 <= M) &&
                                  (n_begin + n0 + n_span <= n_out) && (colx0 + n_span <= ldc);
        const float sc0 = k_h128 * sv0;
        const float sc1 = k_h128 * sv1;
        #define XF_F16_EPI_H128(FA, FB, ROFF) { \
            const float8 _t0 = (FA) + (FB); \
            const float8 _t1 = (FA) - (FB); \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) { \
                slm_epi[sg][0][_e][lane] = xf_fwht16_lane(_t0[_e], lane); \
                slm_epi[sg][1][_e][lane] = xf_fwht16_lane(_t1[_e], lane); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (live_m && live0) { \
                if (fast_h128_st) { \
                    ushort _y0[8], _y1[8]; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _v0 = xf_h4(slm_epi[g0_sg][0][_e][lane], slm_epi[g0_sg + 1][0][_e][lane], \
                                                slm_epi[g0_sg + 2][0][_e][lane], slm_epi[g0_sg + 3][0][_e][lane], sg_n) * sc0; \
                        const float _v1 = xf_h4(slm_epi[g0_sg][1][_e][lane], slm_epi[g0_sg + 1][1][_e][lane], \
                                                slm_epi[g0_sg + 2][1][_e][lane], slm_epi[g0_sg + 3][1][_e][lane], sg_n) * sc1; \
                        _y0[_e] = xf_f32_to_bf16(_v0); \
                        _y1[_e] = xf_f32_to_bf16(_v1); \
                    } \
                    XF_F16_BLOCK_WRITE8(colx0, m0 + (ROFF), _y0); \
                    if (live1) XF_F16_BLOCK_WRITE8(colx1, m0 + (ROFF), _y1); \
                } else { \
                    const bool _ok0 = (n0 + lane < n_cnt) && (n_begin + n0 + lane < n_out) && (colx0 + lane < ldc); \
                    const bool _ok1 = (n0 + 16 + lane < n_cnt) && (n_begin + n0 + 16 + lane < n_out) && (colx1 + lane < ldc); \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const int _gm = m0 + (ROFF) + _e; \
                        if (_gm < M) { \
                            const float _v0 = xf_h4(slm_epi[g0_sg][0][_e][lane], slm_epi[g0_sg + 1][0][_e][lane], \
                                                    slm_epi[g0_sg + 2][0][_e][lane], slm_epi[g0_sg + 3][0][_e][lane], sg_n) * sc0; \
                            const float _v1 = xf_h4(slm_epi[g0_sg][1][_e][lane], slm_epi[g0_sg + 1][1][_e][lane], \
                                                    slm_epi[g0_sg + 2][1][_e][lane], slm_epi[g0_sg + 3][1][_e][lane], sg_n) * sc1; \
                            const long _row_off = (long)_gm * ldc; \
                            if (_ok0) { \
                                const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx0 + lane]) : 0.0f; \
                                Y[_row_off + colx0 + lane] = xf_f32_to_bf16(_v0 + _r); \
                            } \
                            if (_ok1) { \
                                const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx1 + lane]) : 0.0f; \
                                Y[_row_off + colx1 + lane] = xf_f32_to_bf16(_v1 + _r); \
                            } \
                        } \
                    } \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        }
        XF_F16_EPI_H128(f0, g0,  0);
        XF_F16_EPI_H128(f1, g1,  8);
        XF_F16_EPI_H128(f2, g2, 16);
        XF_F16_EPI_H128(f3, g3, 24);
        #undef XF_F16_EPI_H128
    } else if (live_m && live0) {
        const bool ok0 = (n0 + lane < n_cnt) && (n_begin + n0 + lane < n_out) && (colx0 + lane < ldc);
        const bool ok1 = (n0 + 16 + lane < n_cnt) && (n_begin + n0 + 16 + lane < n_out) && (colx1 + lane < ldc);
        const float sc0 = w_scale * sv0;
        const float sc1 = w_scale * sv1;
#ifndef XEFITQ_PORTABLE_CPU
        if ((has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) &&
            ((n_cnt & 31) == 0) && (m0 + 32 <= M) &&
            (n_begin + n0 + n_span <= n_out) && (colx0 + n_span <= ldc)) {
            #define XF_F16_ST2(FA, FB, ROFF) { \
                const float8 _a = (FA) * sc0; \
                const float8 _b = (FB) * sc1; \
                ushort _y0[8], _y1[8]; \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { _y0[_r] = xf_f32_to_bf16(_a[_r]); _y1[_r] = xf_f32_to_bf16(_b[_r]); } \
                intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)(colx0, m0 + (ROFF)), _y0); \
                if (live1) intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)(colx1, m0 + (ROFF)), _y1); \
            }
            XF_F16_ST2(f0, g0,  0);
            XF_F16_ST2(f1, g1,  8);
            XF_F16_ST2(f2, g2, 16);
            XF_F16_ST2(f3, g3, 24);
            #undef XF_F16_ST2
        } else
#endif
        {
            #define XF_F16_SC2(FA, FB, ROFF) { \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { \
                    const int _gm = m0 + (ROFF) + _r; \
                    if (_gm < M) { \
                        const long _row_off = (long)_gm * ldc; \
                        if (ok0) { \
                            const float _res = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx0 + lane]) : 0.0f; \
                            Y[_row_off + colx0 + lane] = xf_f32_to_bf16((FA)[_r] * sc0 + _res); \
                        } \
                        if (ok1) { \
                            const float _res = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx1 + lane]) : 0.0f; \
                            Y[_row_off + colx1 + lane] = xf_f32_to_bf16((FB)[_r] * sc1 + _res); \
                        } \
                    } \
                } \
            }
            XF_F16_SC2(f0, g0,  0);
            XF_F16_SC2(f1, g1,  8);
            XF_F16_SC2(f2, g2, 16);
            XF_F16_SC2(f3, g3, 24);
            #undef XF_F16_SC2
        }
    }
#undef XF_F16_BLOCK_WRITE8
}

// ===========================================================================
// (D) Direct-Register W_trellis -> s8 DPAS Bridge (M = 16..64 medium batch)
//     Local=128 (1x8 SGs = 32Mx16N/SG = 32Mx128N/WG -> 0 B spill, ZERO L2-strip,
//     ZERO SLM LUT). Unpacks two adjacent K=16 tiles straight into VNNI int8 B-operand
//     in registers using 0x3600 + sub_group_shuffle_xor(..., 1) + 3-stage lane butterfly.
//
// Grid: (ceil(N / 128), ceil(M / 32), 1), Local: (128, 1, 1). Requires K % 32 == 0.
// ===========================================================================
inline uint xf_rotl4_lane(uint v, const int lane) {
    // 4-bit cyclic left-rotate pull permutation: v_out[l] = v_in[((l & 7) << 1) | ((l >> 3) & 1)]
    // 3 constant-distance xor-shuffles -> ZERO a0 indirect register addressing on Xe2.
    const uint p1 = sub_group_shuffle_xor(v, 3);
    v = (((lane ^ (lane >> 1)) & 1) != 0) ? p1 : v;
    const uint p2 = sub_group_shuffle_xor(v, 6);
    v = ((((lane >> 1) ^ (lane >> 2)) & 1) != 0) ? p2 : v;
    const uint p3 = sub_group_shuffle_xor(v, 12);
    v = ((((lane >> 2) ^ (lane >> 3)) & 1) != 0) ? p3 : v;
    return v;
}

inline int4 xf_unpack_k4_raw(
    const uint2 raw,
    const int lane
) {
    const uint w0   = xf_load_be16(raw.x);
    const uint w1   = xf_load_be16(raw.y);
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev = 0u; (void)lane;
#else
    const uint w1_last = sub_group_broadcast(w1, 15u);
    const uint prev = (lane == 0) ? w1_last : sub_group_shuffle_up(w1, 1u);
#endif
    const uint c0_lo = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 28u), xf_extract_k4_b16(w0, prev, 24u),
        xf_extract_k4_b16(w1, w0,   28u), xf_extract_k4_b16(w1, w0,   24u));
    const uint c0_hi = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 20u), xf_extract_k4_b16(w0, prev, 16u),
        xf_extract_k4_b16(w1, w0,   20u), xf_extract_k4_b16(w1, w0,   16u));
    const uint c1_lo = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 12u), xf_extract_k4_b16(w0, prev,  8u),
        xf_extract_k4_b16(w1, w0,   12u), xf_extract_k4_b16(w1, w0,    8u));
    const uint c1_hi = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev,  4u), xf_extract_k4_b16(w0, prev,  0u),
        xf_extract_k4_b16(w1, w0,    4u), xf_extract_k4_b16(w1, w0,    0u));
    const int odd = lane & 1;
    const uint send_lo = (odd == 0) ? c1_lo : c0_lo;
    const uint send_hi = (odd == 0) ? c1_hi : c0_hi;
    const uint recv_lo = sub_group_shuffle_xor(send_lo, 1);
    const uint recv_hi = sub_group_shuffle_xor(send_hi, 1);
    const uint q0 = (odd == 0) ? c0_lo : recv_lo;   // k = 0..3
    const uint q1 = (odd == 0) ? recv_lo : c1_lo;   // k = 4..7
    const uint q2 = (odd == 0) ? c0_hi : recv_hi;   // k = 8..11
    const uint q3 = (odd == 0) ? recv_hi : c1_hi;   // k = 12..15
    return (int4)(
        as_int(xf_rotl4_lane(q0, lane)),
        as_int(xf_rotl4_lane(q1, lane)),
        as_int(xf_rotl4_lane(q2, lane)),
        as_int(xf_rotl4_lane(q3, lane))
    );
}

inline int4 xf_unpack_k4_tile_to_vnni_col(
    __global const uint *__restrict tw,
    const int lane
) {
#ifdef XEFITQ_PORTABLE_CPU
    const uint2 raw = vload2((size_t)lane, tw);
    const uint w0   = xf_load_be16(raw.x);
    const uint w1   = xf_load_be16(raw.y);
    const uint prev = xf_load_be16(tw[(lane * 2 - 1) & 31]);
    const uint c0_lo = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 28u), xf_extract_k4_b16(w0, prev, 24u),
        xf_extract_k4_b16(w1, w0,   28u), xf_extract_k4_b16(w1, w0,   24u));
    const uint c0_hi = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 20u), xf_extract_k4_b16(w0, prev, 16u),
        xf_extract_k4_b16(w1, w0,   20u), xf_extract_k4_b16(w1, w0,   16u));
    const uint c1_lo = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 12u), xf_extract_k4_b16(w0, prev,  8u),
        xf_extract_k4_b16(w1, w0,   12u), xf_extract_k4_b16(w1, w0,    8u));
    const uint c1_hi = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev,  4u), xf_extract_k4_b16(w0, prev,  0u),
        xf_extract_k4_b16(w1, w0,    4u), xf_extract_k4_b16(w1, w0,    0u));
    const int odd = lane & 1;
    const uint send_lo = (odd == 0) ? c1_lo : c0_lo;
    const uint send_hi = (odd == 0) ? c1_hi : c0_hi;
    const uint recv_lo = sub_group_shuffle_xor(send_lo, 1);
    const uint recv_hi = sub_group_shuffle_xor(send_hi, 1);
    const uint q0 = (odd == 0) ? c0_lo : recv_lo;
    const uint q1 = (odd == 0) ? recv_lo : c1_lo;
    const uint q2 = (odd == 0) ? c0_hi : recv_hi;
    const uint q3 = (odd == 0) ? recv_hi : c1_hi;
    return (int4)(
        as_int(xf_rotl4_lane(q0, lane)),
        as_int(xf_rotl4_lane(q1, lane)),
        as_int(xf_rotl4_lane(q2, lane)),
        as_int(xf_rotl4_lane(q3, lane))
    );
#else
    return xf_unpack_k4_raw(vload2((size_t)lane, tw), lane);
#endif
}

// (D1) Medium-batch direct trellis -> s8 DPAS bridge (K=4.0, B=16)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_direct_reg_s8s8_m32_k4(
    __global const char   *__restrict A_i8,       // [M, K] row-major s8
    __global const float  *__restrict Sx,         // [M] per-row activation scale
    __global const uint   *__restrict trel,       // [K/16, N/16, 32] uint32 words
    __global const half   *__restrict Svh,        // [N] FP16 output scale vector
    __global ushort       *__restrict Y,          // [M, ldc] output BF16
    const int M,
    const int N,
    const int K,
    const int ldc,
    const int col_off,
    const float w_scale
) {
    const int sg   = (int)get_sub_group_id();     // 0..7 -> 128 cols (16 cols/SG)
    const int lane = (int)get_sub_group_local_id();
    const int wg_x = (int)get_group_id(0);
    const int wg_y = (int)get_group_id(1);
    const int m0   = wg_y * 32;
    const int n_tile = wg_x * 8 + sg;
    const int n0   = n_tile << 4;
    if (n0 >= N || m0 >= M) return;
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);

    __attribute__((opencl_unroll_hint(1)))
    for (int kt = 0; kt < k_tiles; kt += 2) {
        const int4 b_lo = xf_unpack_k4_tile_to_vnni_col(trel + ((long)kt * n_tiles_n + n_tile) * 32L, lane);
        const int4 b_hi = xf_unpack_k4_tile_to_vnni_col(trel + ((long)(kt + 1) * n_tiles_n + n_tile) * 32L, lane);
#ifdef XEFITQ_PORTABLE_CPU
        const int k0 = kt << 4;
        const int gn = n0 + lane;
        const uint bw[8] = {
            as_uint(b_lo.s0), as_uint(b_lo.s1), as_uint(b_lo.s2), as_uint(b_lo.s3),
            as_uint(b_hi.s0), as_uint(b_hi.s1), as_uint(b_hi.s2), as_uint(b_hi.s3)
        };
        if (gn < N) {
            int acc_m[32];
            for (int r = 0; r < 8; ++r) {
                acc_m[r]      = c0[r]; acc_m[8 + r]  = c1[r];
                acc_m[16 + r] = c2[r]; acc_m[24 + r] = c3[r];
            }
            for (int r = 0; r < 32; ++r) {
                const int gm = m0 + r;
                if (gm < M) {
                    int s = acc_m[r];
                    __global const char *ap = A_i8 + (long)gm * K + k0;
                    for (int d = 0; d < 8; ++d) {
                        const uint pk = bw[d];
                        s += (int)ap[d * 4 + 0] * (int)(char)(pk & 0xFFu);
                        s += (int)ap[d * 4 + 1] * (int)(char)((pk >> 8) & 0xFFu);
                        s += (int)ap[d * 4 + 2] * (int)(char)((pk >> 16) & 0xFFu);
                        s += (int)ap[d * 4 + 3] * (int)(char)((pk >> 24) & 0xFFu);
                    }
                    acc_m[r] = s;
                }
            }
            c0 = (int8)(acc_m[0], acc_m[1], acc_m[2], acc_m[3], acc_m[4], acc_m[5], acc_m[6], acc_m[7]);
            c1 = (int8)(acc_m[8], acc_m[9], acc_m[10], acc_m[11], acc_m[12], acc_m[13], acc_m[14], acc_m[15]);
            c2 = (int8)(acc_m[16], acc_m[17], acc_m[18], acc_m[19], acc_m[20], acc_m[21], acc_m[22], acc_m[23]);
            c3 = (int8)(acc_m[24], acc_m[25], acc_m[26], acc_m[27], acc_m[28], acc_m[29], acc_m[30], acc_m[31]);
        }
#else
        const int8 b = (int8)(b_lo, b_hi);
        ushort a0[32];
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0), a0);
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a0[0])),  b, c0);
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a0[8])),  b, c1);
        c2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a0[16])), b, c2);
        c3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a0[24])), b, c3);
#endif
    }

    const float sv = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f;
    const int colx = col_off + n0 + lane;
    #define XF_DIR_ST(C, ROFF) { \
        _Pragma("unroll") \
        for (int _r = 0; _r < 8; ++_r) { \
            const int _gm = m0 + (ROFF) + _r; \
            if (_gm < M && (n0 + lane < N)) { \
                Y[(long)_gm * ldc + colx] = xf_f32_to_bf16((float)(C)[_r] * (Sx[_gm] * w_scale * sv)); \
            } \
        } \
    }
    XF_DIR_ST(c0,  0);
    XF_DIR_ST(c1,  8);
    XF_DIR_ST(c2, 16);
    XF_DIR_ST(c3, 24);
    #undef XF_DIR_ST
}

// ---------------------------------------------------------------------------
// (M128) Zero-Sync Bucketed INT8 XMX M128 K4 MoE (256-GRF, 0-spill)
// Reads & unpacks each K=4 weight tile ONCE across up to 128 rows
// (cuts weight traffic 2x at pp2048 and 4x at pp4096!).
// ---------------------------------------------------------------------------
typedef struct {
    uint gate_off, up_off, down_off;
    uint gate_n16, gate_mask16, up_n16, up_mask16, down_n16, down_mask16;
    uint gate_flags, up_flags, down_flags;
    float gate_g, up_g, down_g;
    uint pad;
} XfMoeDevMeta128;

#define XF_MOE128_SW_3600    0.031926673228f
#define XF_MOE128_INV_SQRT128 0.08838834764831845f
#define XF_MOE128_INV_SQRT16  0.25f

inline int xf_moe128_local_slot(const int e, const int E_total, const int E_loc,
                                const int ep_rank, const int ep_size) {
    if (e < 0 || e >= E_total) return -1;
    if (ep_size <= 1) return (e < E_loc) ? e : -1;
    if ((e % ep_size) != ep_rank) return -1;
    const int le = e / ep_size;
    return (le >= 0 && le < E_loc) ? le : -1;
}

#ifdef XEFITQ_PORTABLE_CPU
inline int8 xf_m128_cpu_dpas(__global const char *A_i8, const int P, const int K,
                             const int m0, const int k0, const int4 b_lo, const int4 b_hi, int8 acc) {
    const uint bw[8] = {
        as_uint(b_lo.s0), as_uint(b_lo.s1), as_uint(b_lo.s2), as_uint(b_lo.s3),
        as_uint(b_hi.s0), as_uint(b_hi.s1), as_uint(b_hi.s2), as_uint(b_hi.s3)
    };
    int r[8] = { acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7 };
    for (int mi = 0; mi < 8; ++mi) {
        const int gm = m0 + mi;
        if (gm < P) {
            int s = r[mi];
            __global const char *ap = A_i8 + (long)gm * K + k0;
            for (int d = 0; d < 8; ++d) {
                const uint pk = bw[d];
                s += (int)ap[d * 4 + 0] * (int)(char)(pk & 0xFFu);
                s += (int)ap[d * 4 + 1] * (int)(char)((pk >> 8) & 0xFFu);
                s += (int)ap[d * 4 + 2] * (int)(char)((pk >> 16) & 0xFFu);
                s += (int)ap[d * 4 + 3] * (int)(char)((pk >> 24) & 0xFFu);
            }
            r[mi] = s;
        }
    }
    return (int8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}
#define XF_M128_DPAS_Q(C0, C1, C2, C3, RB) \
    if (nr > (RB)) { \
        C0 = xf_m128_cpu_dpas(d_a8, P, K, row0 + (RB) +  0, kt << 4, b_lo, b_hi, C0); \
        if (nr > (RB) +  8) C1 = xf_m128_cpu_dpas(d_a8, P, K, row0 + (RB) +  8, kt << 4, b_lo, b_hi, C1); \
        if (nr > (RB) + 16) C2 = xf_m128_cpu_dpas(d_a8, P, K, row0 + (RB) + 16, kt << 4, b_lo, b_hi, C2); \
        if (nr > (RB) + 24) C3 = xf_m128_cpu_dpas(d_a8, P, K, row0 + (RB) + 24, kt << 4, b_lo, b_hi, C3); \
    }
#define XF_M128_BWRITE8(Y, N, P, COLX, ROW0, OB) \
    do { for (int _rr = 0; _rr < 8; ++_rr) (Y)[(long)((ROW0) + _rr) * (N) + (COLX) + lane] = (OB)[_rr]; } while (0)
#else
#define XF_M128_DPAS_Q(C0, C1, C2, C3, RB) \
    if (nr > (RB)) { \
        const int8 _b = (int8)(b_lo, b_hi); \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0 + (RB)), _a0); \
        C0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, C0); \
        if (nr > (RB) +  8) C1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, C1); \
        if (nr > (RB) + 16) C2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, C2); \
        if (nr > (RB) + 24) C3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, C3); \
    }
#define XF_M128_BWRITE8(Y, N, P, COLX, ROW0, OB) \
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)(Y), (N) * 2, (P), (N) * 2, (int2)((COLX), (ROW0)), (OB))
#endif

#define XF_M128_REDUCE(C_VEC) \
    do { \
        if (sg_k != 0) { \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) slm_i[sg_k - 1][sg_n][_e][lane] = (C_VEC)[_e]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg_k == 0) { \
            _Pragma("unroll") \
            for (int _ks = 0; _ks < 3; ++_ks) { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) (C_VEC)[_e] += slm_i[_ks][sg_n][_e][lane]; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } while (0)

#define XF_M128_EPI_CHUNK(F_VEC, ROFF) \
    do { \
        if ((ROFF) < nr) { \
            if (p_hout == 2) { \
                if (sg_k == 0) { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) slm_f[sg_n][_e][lane] = (F_VEC)[_e]; \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
                if (sg_k == 0) { \
                    const int _p0 = sn << 1; \
                    const int _p1 = _p0 + 1; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _fa = slm_f[_p0][_e][lane]; \
                        const float _fb = slm_f[_p1][_e][lane]; \
                        const float _t  = (odd_n == 0) ? (_fa + _fb) : (_fa - _fb); \
                        slm_h[sg_n][_e][lane] = xf_fwht16_lane(_t, lane); \
                    } \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
                if (sg_k == 0 && live_n) { \
                    if (fast_st && ((ROFF) + 8 <= nr)) { \
                        const float8 _scv = vload8(0, d_sx + row0 + (ROFF)) * k_h128; \
                        ushort _y[8]; \
                        _Pragma("unroll") \
                        for (int _e = 0; _e < 8; ++_e) { \
                            const float _h = xf_h4(slm_h[odd_n + 0][_e][lane], slm_h[odd_n + 2][_e][lane], \
                                                   slm_h[odd_n + 4][_e][lane], slm_h[odd_n + 6][_e][lane], sn); \
                            _y[_e] = xf_f32_to_bf16(_h * (_scv[_e] * sv)); \
                        } \
                        XF_M128_BWRITE8(Y_out, N, P, n0, row0 + (ROFF), _y); \
                    } else if (ok_col) { \
                        _Pragma("unroll") \
                        for (int _e = 0; _e < 8; ++_e) { \
                            const int _rl = (ROFF) + _e; \
                            if (_rl < nr) { \
                                const int _gm = row0 + _rl; \
                                const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                                const float _h = xf_h4(slm_h[odd_n + 0][_e][lane], slm_h[odd_n + 2][_e][lane], \
                                                       slm_h[odd_n + 4][_e][lane], slm_h[odd_n + 6][_e][lane], sn); \
                                Y_out[(long)_dst_r * N + col] = xf_f32_to_bf16(_h * (d_sx[_gm] * k_h128 * sv)); \
                            } \
                        } \
                    } \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
            } else if (sg_k == 0 && live_n && ok_col) { \
                const float _ksc = (p_hout == 1) ? (w_scale * XF_MOE128_INV_SQRT16) : w_scale; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _rl = (ROFF) + _e; \
                    if (_rl < nr) { \
                        const int _gm = row0 + _rl; \
                        const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                        float _v = (F_VEC)[_e]; \
                        if (p_hout == 1) _v = xf_fwht16_lane(_v, lane); \
                        Y_out[(long)_dst_r * N + col] = xf_f32_to_bf16(_v * (d_sx[_gm] * _ksc * sv)); \
                    } \
                } \
            } \
        } \
    } while (0)

#define XF_M128_FLUSH_Q(C0, C1, C2, C3, RB) \
    if (nr > (RB)) { \
        XF_M128_REDUCE(C0); \
        if (nr > (RB) +  8) XF_M128_REDUCE(C1); \
        if (nr > (RB) + 16) XF_M128_REDUCE(C2); \
        if (nr > (RB) + 24) XF_M128_REDUCE(C3); \
        { const float8 _f0 = convert_float8(C0); XF_M128_EPI_CHUNK(_f0, (RB) +  0); } \
        if (nr > (RB) +  8) { const float8 _f1 = convert_float8(C1); XF_M128_EPI_CHUNK(_f1, (RB) +  8); } \
        if (nr > (RB) + 16) { const float8 _f2 = convert_float8(C2); XF_M128_EPI_CHUNK(_f2, (RB) + 16); } \
        if (nr > (RB) + 24) { const float8 _f3 = convert_float8(C3); XF_M128_EPI_CHUNK(_f3, (RB) + 24); } \
    }

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m128_k4(
    __global const uchar           *__restrict d_slab,
    __global const XfMoeDevMeta128 *__restrict d_exp_meta,
    __global const half            *__restrict d_svh_all,
    __global const int             *__restrict d_tiles,
    __global const int             *__restrict d_ntiles,
    __global const int             *__restrict d_perm,
    __global const char            *__restrict d_a8,
    __global const float           *__restrict d_sx,
    __global ushort                *__restrict d_out,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   P,
    const int   K,
    const int   N,
    const int   I_local,
    const int   proj_base,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_f[8][8][16];
    __local float slm_h[8][8][16];
    __local int   slm_i[3][8][8][16];
    const int wg_x = (int)get_group_id(0);
    const int t    = (int)get_group_id(1);
    const int gz   = (int)get_group_id(2);
    if (t >= d_ntiles[0]) return;
    const int e    = d_tiles[3 * t + 0];
    const int row0 = d_tiles[3 * t + 1];
    const int nr   = d_tiles[3 * t + 2];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_n = sg & 7;
    const int sg_k = sg >> 3;
    const int pj   = proj_base + gz;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;
    const int slot_e = xf_moe128_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (pj == 2) {
            const int lid = sg * 16 + lane;
            const int col = wg_x * 128 + (lid & 127);
            if (col < N) {
                for (int rr = (lid >> 7); rr < nr; rr += 4) {
                    const int gm = row0 + rr;
                    const int dst_r = (d_perm != 0) ? d_perm[gm] : gm;
                    Y_out[(long)dst_r * N + col] = (ushort)0;
                }
            }
        }
        return;
    }
    const XfMoeDevMeta128 meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> 3u) & 3u);
    const float w_scale = XF_MOE128_SW_3600 * p_g;
    const float k_h128  = w_scale * XF_MOE128_INV_SQRT128;
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off;
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local);
    const int sn     = sg_n >> 1;
    const int odd_n  = sg_n & 1;
    const int n_tile = wg_x * 8 + sg_n;
    const int n0     = n_tile << 4;
    const int col    = n0 + lane;
    const bool live_n = (n0 < N);
    const bool ok_col = (col < N);
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    int8 c8 = (int8)(0), c9 = (int8)(0), cA = (int8)(0), cB = (int8)(0);
    int8 cC = (int8)(0), cD = (int8)(0), cE = (int8)(0), cF = (int8)(0);
    if (live_n) {
        __global const uint *tw_base = (__global const uint *)w_base;
        __attribute__((opencl_unroll_hint(1)))
        for (int kt = sg_k * 2; kt < k_tiles; kt += 8) {
            const int4 b_lo = xf_unpack_k4_tile_to_vnni_col(tw_base + ((long)kt * n_tiles_n + n_tile) * 32L, lane);
            const int4 b_hi = xf_unpack_k4_tile_to_vnni_col(tw_base + ((long)(kt + 1) * n_tiles_n + n_tile) * 32L, lane);
            XF_M128_DPAS_Q(c0, c1, c2, c3,  0);
            XF_M128_DPAS_Q(c4, c5, c6, c7, 32);
            XF_M128_DPAS_Q(c8, c9, cA, cB, 64);
            XF_M128_DPAS_Q(cC, cD, cE, cF, 96);
        }
    }
    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 31) == 0) && ((n0 & 3) == 0) && (wg_x * 128 + sn * 32 + 32 <= N);
    XF_M128_FLUSH_Q(c0, c1, c2, c3,  0);
    XF_M128_FLUSH_Q(c4, c5, c6, c7, 32);
    XF_M128_FLUSH_Q(c8, c9, cA, cB, 64);
    XF_M128_FLUSH_Q(cC, cD, cE, cF, 96);
}
#undef XF_M128_FLUSH_Q
#undef XF_M128_EPI_CHUNK
#undef XF_M128_REDUCE
#undef XF_M128_BWRITE8
#undef XF_M128_DPAS_Q

// ---------------------------------------------------------------------------
// Kernel 17: Zero-K-Split Bucketed INT8 XMX M128xN512 K4 (256-GRF, 0 K-reduce
//   barriers, 4x fewer A reads on N=512 gate/up, 1-stage vload2 pipeline +
//   A_i8 32r16x2c prefetch, exact 0-ULP H2->H16->H4 epilogue)
//   Grid:  (N / 512, max_tiles, proj_cnt), Local: (512, 1, 1)  [requires N % 512 == 0]
// ---------------------------------------------------------------------------
#ifdef XEFITQ_PORTABLE_CPU
#define XF_M128N_PREFETCH_A(KT_POS) ((void)0)
#else
#define XF_M128N_PREFETCH_A(KT_POS) \
    do { \
        if (sg < 4 && (sg * 32) < nr) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)d_a8, K, P, K, (int2)((KT_POS) << 3, row0 + sg * 32)); \
        } \
    } while (0)
#endif

#define XF_M128N_FLUSH8(C_VEC, RB) \
    do { \
        if (nr > (RB)) { \
            const float8 _fv = convert_float8(C_VEC); \
            if (p_hout == 2) { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) slm_f[hb][sg_n][_e][lane] = _fv[_e]; \
                barrier(CLK_LOCAL_MEM_FENCE); \
                { \
                    const int _p0 = sn << 1; \
                    const int _p1 = _p0 + 1; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _fa = slm_f[hb][_p0][_e][lane]; \
                        const float _fb = slm_f[hb][_p1][_e][lane]; \
                        const float _t  = (odd_n == 0) ? (_fa + _fb) : (_fa - _fb); \
                        slm_h[hb][sg_n][_e][lane] = xf_fwht16_lane(_t, lane); \
                    } \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
                if (fast_st && ((RB) + 8 <= nr)) { \
                    const float8 _scv = vload8(0, d_sx + row0 + (RB)) * k_h128; \
                    ushort _y[8]; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _h = xf_h4(slm_h[hb][odd_n + 0][_e][lane], slm_h[hb][odd_n + 2][_e][lane], \
                                               slm_h[hb][odd_n + 4][_e][lane], slm_h[hb][odd_n + 6][_e][lane], sn); \
                        _y[_e] = xf_f32_to_bf16(_h * (_scv[_e] * sv)); \
                    } \
                    intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y_out, N * 2, P, N * 2, (int2)(n0, row0 + (RB)), _y); \
                } else if (ok_col) { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const int _rl = (RB) + _e; \
                        if (_rl < nr) { \
                            const int _gm = row0 + _rl; \
                            const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                            const float _h = xf_h4(slm_h[hb][odd_n + 0][_e][lane], slm_h[hb][odd_n + 2][_e][lane], \
                                                   slm_h[hb][odd_n + 4][_e][lane], slm_h[hb][odd_n + 6][_e][lane], sn); \
                            Y_out[(long)_dst_r * N + col] = xf_f32_to_bf16(_h * (d_sx[_gm] * k_h128 * sv)); \
                        } \
                    } \
                } \
                if ((RB) + 8 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
            } else if (ok_col) { \
                const float _ksc = (p_hout == 1) ? (w_scale * XF_MOE128_INV_SQRT16) : w_scale; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _rl = (RB) + _e; \
                    if (_rl < nr) { \
                        const int _gm = row0 + _rl; \
                        const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                        float _v = _fv[_e]; \
                        if (p_hout == 1) _v = xf_fwht16_lane(_v, lane); \
                        Y_out[(long)_dst_r * N + col] = xf_f32_to_bf16(_v * (d_sx[_gm] * _ksc * sv)); \
                    } \
                } \
            } \
        } \
    } while (0)

#define XF_M128N_DPAS_Q(C0, C1, C2, C3, RB) \
    if (nr > (RB)) { \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0 + (RB)), _a0); \
        C0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, C0); \
        if (nr > (RB) +  8) C1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, C1); \
        if (nr > (RB) + 16) C2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, C2); \
        if (nr > (RB) + 24) C3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, C3); \
    }

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m128_n512_k4(
    __global const uchar           *__restrict d_slab,
    __global const XfMoeDevMeta128 *__restrict d_exp_meta,
    __global const half            *__restrict d_svh_all,
    __global const int             *__restrict d_tiles,
    __global const int             *__restrict d_ntiles,
    __global const int             *__restrict d_perm,
    __global const char            *__restrict d_a8,
    __global const float           *__restrict d_sx,
    __global ushort                *__restrict d_out,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   P,
    const int   K,
    const int   N,
    const int   I_local,
    const int   proj_base,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_f[4][8][8][16]; // 16 KiB
    __local float slm_h[4][8][8][16]; // 16 KiB (total 32 KiB, exact 0-ULP H2->H16->H4)
    const int wg_x = (int)get_group_id(0);
    const int t    = (int)get_group_id(1);
    const int gz   = (int)get_group_id(2);
    if (t >= d_ntiles[0]) return;
    const int e    = d_tiles[3 * t + 0];
    const int row0 = d_tiles[3 * t + 1];
    const int nr   = d_tiles[3 * t + 2];
    if (nr <= 0) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int hb    = sg >> 3;
    const int sg_n  = sg & 7;
    const int sn    = sg_n >> 1;
    const int odd_n = sg_n & 1;
    const int pj    = proj_base + gz;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;
    const int slot_e = xf_moe128_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (pj == 2) {
            const int col = wg_x * 512 + sg * 16 + lane;
            if (col < N) {
                for (int rr = 0; rr < nr; ++rr) {
                    const int gm = row0 + rr;
                    const int dst_r = (d_perm != 0) ? d_perm[gm] : gm;
                    Y_out[(long)dst_r * N + col] = (ushort)0;
                }
            }
        }
        return;
    }
    const XfMoeDevMeta128 meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> 3u) & 3u);
    const float w_scale = XF_MOE128_SW_3600 * p_g;
    const float k_h128  = w_scale * XF_MOE128_INV_SQRT128;
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off;
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local);
    const int n_tile    = wg_x * 32 + sg;
    const int n0        = n_tile << 4;
    const int col       = n0 + lane;
    const bool ok_col   = (col < N);
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;
    const long tw_step  = (long)n_tiles_n * 32L;
    __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 32L;

    XF_M128N_PREFETCH_A(0);
    uint2 raw_lo = vload2((size_t)lane, tw_p);
    uint2 raw_hi = vload2((size_t)lane, tw_p + tw_step);

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    int8 c8 = (int8)(0), c9 = (int8)(0), cA = (int8)(0), cB = (int8)(0);
    int8 cC = (int8)(0), cD = (int8)(0), cE = (int8)(0), cF = (int8)(0);
    __attribute__((opencl_unroll_hint(1)))
    for (int kt = 0; kt < k_tiles; kt += 2) {
        if ((kt & 3) == 0 && (kt + 4 < k_tiles)) {
            XF_M128N_PREFETCH_A(kt + 4);
        }
        uint2 n_lo = raw_lo, n_hi = raw_hi;
        if (kt + 2 < k_tiles) {
            __global const uint *tw_next = tw_p + (long)(kt + 2) * tw_step;
            n_lo = vload2((size_t)lane, tw_next);
            n_hi = vload2((size_t)lane, tw_next + tw_step);
        }
        const int8 _b = (int8)(xf_unpack_k4_raw(raw_lo, lane), xf_unpack_k4_raw(raw_hi, lane));
        XF_M128N_DPAS_Q(c0, c1, c2, c3,  0);
        XF_M128N_DPAS_Q(c4, c5, c6, c7, 32);
        XF_M128N_DPAS_Q(c8, c9, cA, cB, 64);
        XF_M128N_DPAS_Q(cC, cD, cE, cF, 96);
        raw_lo = n_lo;
        raw_hi = n_hi;
    }

    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 15) == 0) && (n0 + 16 <= N);
    XF_M128N_FLUSH8(c0,  0); XF_M128N_FLUSH8(c1,  8); XF_M128N_FLUSH8(c2, 16); XF_M128N_FLUSH8(c3, 24);
    XF_M128N_FLUSH8(c4, 32); XF_M128N_FLUSH8(c5, 40); XF_M128N_FLUSH8(c6, 48); XF_M128N_FLUSH8(c7, 56);
    XF_M128N_FLUSH8(c8, 64); XF_M128N_FLUSH8(c9, 72); XF_M128N_FLUSH8(cA, 80); XF_M128N_FLUSH8(cB, 88);
    XF_M128N_FLUSH8(cC, 96); XF_M128N_FLUSH8(cD,104); XF_M128N_FLUSH8(cE,112); XF_M128N_FLUSH8(cF,120);
}
#undef XF_M128N_DPAS_Q
#undef XF_M128N_PREFETCH_A

// ---------------------------------------------------------------------------
// Kernel 18: Zero-K-Split Bucketed INT8 XMX M128xN512 K3 (n16=48, 3.000 bpw)
//   Exact twin of m128_n512_k4 with 24 uint32/tile K=3 direct-register unpack.
//   Grid:  (N / 512, max_tiles, proj_cnt), Local: (512, 1, 1)  [requires N % 512 == 0]
// ---------------------------------------------------------------------------
inline uint2 xf_load_k3_raw(__global const uint *__restrict tw32, const int lane) {
    const int odd = lane & 1;
    const int p3  = (lane >> 1) * 3;
    return (uint2)(tw32[p3 + odd], tw32[p3 + odd + 1]);
}

inline int4 xf_unpack_k3_raw(const uint2 raw, const int lane) {
    const int odd = lane & 1;
    const uint w0 = raw.x;
    const uint w1 = raw.y;
    const uint u0 = (odd != 0) ? (w0 >> 16)       : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu)   : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)       : (w1 & 0xFFFFu);
#ifdef XEFITQ_PORTABLE_CPU
    const uint up = 0u; (void)lane;
#else
    const uint u2_last = sub_group_broadcast(u2, 15u);
    const uint up = (lane == 0) ? u2_last : sub_group_shuffle_up(u2, 1u);
#endif
    const uint hi = (up << 16) | u0;
    const uint lo = (u1 << 16) | u2;
    const uint c0_lo = xf_v4_quad_s8_3600(
        (ushort)(hi >> 13), (ushort)(hi >> 10),
        (ushort)((u0 << 11) | (u1 >> 5)), (ushort)((u0 << 14) | (u1 >> 2)));
    const uint c0_hi = xf_v4_quad_s8_3600(
        (ushort)(hi >>  7), (ushort)(hi >>  4),
        (ushort)(lo >> 15), (ushort)(lo >> 12));
    const uint c1_lo = xf_v4_quad_s8_3600(
        (ushort)(hi >>  1), (ushort)((hi << 2) | (u1 >> 14)),
        (ushort)(lo >>  9), (ushort)(lo >>  6));
    const uint c1_hi = xf_v4_quad_s8_3600(
        (ushort)((u0 << 5) | (u1 >> 11)), (ushort)((u0 << 8) | (u1 >> 8)),
        (ushort)(lo >>  3), (ushort)(lo >>  0));
    const uint send_lo = (odd == 0) ? c1_lo : c0_lo;
    const uint send_hi = (odd == 0) ? c1_hi : c0_hi;
    const uint recv_lo = sub_group_shuffle_xor(send_lo, 1);
    const uint recv_hi = sub_group_shuffle_xor(send_hi, 1);
    const uint q0 = (odd == 0) ? c0_lo : recv_lo;
    const uint q1 = (odd == 0) ? recv_lo : c1_lo;
    const uint q2 = (odd == 0) ? c0_hi : recv_hi;
    const uint q3 = (odd == 0) ? recv_hi : c1_hi;
    return (int4)(
        as_int(xf_rotl4_lane(q0, lane)),
        as_int(xf_rotl4_lane(q1, lane)),
        as_int(xf_rotl4_lane(q2, lane)),
        as_int(xf_rotl4_lane(q3, lane)));
}

#define XF_M128NK3_PREFETCH_A(KT_POS) \
    do { \
        if (sg < 4 && (sg * 32) < nr) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)d_a8, K, P, K, (int2)((KT_POS) << 3, row0 + sg * 32)); \
        } \
    } while (0)

#define XF_M128NK3_DPAS_Q(C0, C1, C2, C3, RB) \
    if (nr > (RB)) { \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0 + (RB)), _a0); \
        C0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, C0); \
        if (nr > (RB) +  8) C1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, C1); \
        if (nr > (RB) + 16) C2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, C2); \
        if (nr > (RB) + 24) C3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, C3); \
    }

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m128_n512_k3(
    __global const uchar           *__restrict d_slab,
    __global const XfMoeDevMeta128 *__restrict d_exp_meta,
    __global const half            *__restrict d_svh_all,
    __global const int             *__restrict d_tiles,
    __global const int             *__restrict d_ntiles,
    __global const int             *__restrict d_perm,
    __global const char            *__restrict d_a8,
    __global const float           *__restrict d_sx,
    __global ushort                *__restrict d_out,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   P,
    const int   K,
    const int   N,
    const int   I_local,
    const int   proj_base,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_f[4][8][8][16];
    __local float slm_h[4][8][8][16];
    const int wg_x = (int)get_group_id(0);
    const int t    = (int)get_group_id(1);
    const int gz   = (int)get_group_id(2);
    if (t >= d_ntiles[0]) return;
    const int e    = d_tiles[3 * t + 0];
    const int row0 = d_tiles[3 * t + 1];
    const int nr   = d_tiles[3 * t + 2];
    if (nr <= 0) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int hb    = sg >> 3;
    const int sg_n  = sg & 7;
    const int sn    = sg_n >> 1;
    const int odd_n = sg_n & 1;
    const int pj    = proj_base + gz;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;
    const int slot_e = xf_moe128_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (pj == 2) {
            const int col = wg_x * 512 + sg * 16 + lane;
            if (col < N) {
                for (int rr = 0; rr < nr; ++rr) {
                    const int gm = row0 + rr;
                    const int dst_r = (d_perm != 0) ? d_perm[gm] : gm;
                    Y_out[(long)dst_r * N + col] = (ushort)0;
                }
            }
        }
        return;
    }
    const XfMoeDevMeta128 meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> 3u) & 3u);
    const float w_scale = XF_MOE128_SW_3600 * p_g;
    const float k_h128  = w_scale * XF_MOE128_INV_SQRT128;
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off;
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local);
    const int n_tile    = wg_x * 32 + sg;
    const int n0        = n_tile << 4;
    const int col       = n0 + lane;
    const bool ok_col   = (col < N);
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;
    const long tw_step  = (long)n_tiles_n * 24L;
    __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 24L;

    XF_M128NK3_PREFETCH_A(0);
    uint2 raw_lo = xf_load_k3_raw(tw_p, lane);
    uint2 raw_hi = xf_load_k3_raw(tw_p + tw_step, lane);

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    int8 c8 = (int8)(0), c9 = (int8)(0), cA = (int8)(0), cB = (int8)(0);
    int8 cC = (int8)(0), cD = (int8)(0), cE = (int8)(0), cF = (int8)(0);
    __attribute__((opencl_unroll_hint(1)))
    for (int kt = 0; kt < k_tiles; kt += 2) {
        if ((kt & 3) == 0 && (kt + 4 < k_tiles)) {
            XF_M128NK3_PREFETCH_A(kt + 4);
        }
        uint2 n_lo = raw_lo, n_hi = raw_hi;
        if (kt + 2 < k_tiles) {
            __global const uint *tw_next = tw_p + (long)(kt + 2) * tw_step;
            n_lo = xf_load_k3_raw(tw_next, lane);
            n_hi = xf_load_k3_raw(tw_next + tw_step, lane);
        }
        const int8 _b = (int8)(xf_unpack_k3_raw(raw_lo, lane), xf_unpack_k3_raw(raw_hi, lane));
        XF_M128NK3_DPAS_Q(c0, c1, c2, c3,  0);
        XF_M128NK3_DPAS_Q(c4, c5, c6, c7, 32);
        XF_M128NK3_DPAS_Q(c8, c9, cA, cB, 64);
        XF_M128NK3_DPAS_Q(cC, cD, cE, cF, 96);
        raw_lo = n_lo;
        raw_hi = n_hi;
    }

    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 15) == 0) && (n0 + 16 <= N);
    XF_M128N_FLUSH8(c0,  0); XF_M128N_FLUSH8(c1,  8); XF_M128N_FLUSH8(c2, 16); XF_M128N_FLUSH8(c3, 24);
    XF_M128N_FLUSH8(c4, 32); XF_M128N_FLUSH8(c5, 40); XF_M128N_FLUSH8(c6, 48); XF_M128N_FLUSH8(c7, 56);
    XF_M128N_FLUSH8(c8, 64); XF_M128N_FLUSH8(c9, 72); XF_M128N_FLUSH8(cA, 80); XF_M128N_FLUSH8(cB, 88);
    XF_M128N_FLUSH8(cC, 96); XF_M128N_FLUSH8(cD,104); XF_M128N_FLUSH8(cE,112); XF_M128N_FLUSH8(cF,120);
}
#undef XF_M128NK3_DPAS_Q
#undef XF_M128NK3_PREFETCH_A
#undef XF_M128N_FLUSH8


