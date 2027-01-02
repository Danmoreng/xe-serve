// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// XeFITQ-KFC v4.1 (wire_ver=4.0/4.1) Xe2 XMX DPAS Prefill Pipeline
// Targets: Intel Arc Pro B70 / B65 (bmg_g31, 32 Xe-cores) &
//          Intel Arc B580 / B60 / B50 (bmg_g21, 20 Xe-cores).
//
// Default build compiles with auto-large-GRF (eu=8 on ActQ & Strip, eu=4 on XMX GEMMs),
// ZERO spill, ZERO FP64, ZERO SLM LUTs.
// Portable CPU verification shim is guarded behind #ifdef XEFITQ_PORTABLE_CPU.
//
// Pipeline kernels (23 total):
//   (A1) xefitq_v4_prefill_had16_actq_s8          : BF16 -> suh -> H_16 -> s8 (0x4B400000 RNE) + f32 scale
//   (A2) xefitq_v4_prefill_had16_actq_s8_sat      : saturation reference using convert_char_sat_rte
//   (A3) xefitq_v4_prefill_had16_actq_s8_f16bias  : FP16 0x3600 / 0x6600 magic-bias fast path with FP32 guard
//   (A4) xefitq_v4_prefill_had128_actq_s8         : BF16 -> suh -> H_128 -> s8 (0x4B400000 RNE) + f32 scale
//   (A5) xefitq_v4_prefill_rot_f16                : BF16 -> suh -> {none, H_16, H_128} -> exact FP16 [M, K]
//   (A6) xefitq_v4_prefill_silu_mul_had128_actq_s8: fused SwiGLU (gate/up) -> suh -> H_128 -> s8 + f32 scale
//   (B1) xefitq_v4_strip_s8_zeroslm_k4            : 4.0 bpw (B=16) -> VNNI L2-strip Wq[n_cnt/16][K/32][8][16] u32
//   (B2) xefitq_v4_strip_s8_zeroslm_k3            : 3.0 bpw (B=16) -> VNNI L2-strip Wq[n_cnt/16][K/32][8][16] u32
//   (B3) xefitq_v4_strip_s8_zeroslm_k2            : 2.0 bpw (B=16) -> VNNI L2-strip Wq[n_cnt/16][K/32][8][16] u32
//   (B3b) xefitq_v4_strip_s8_zeroslm_k5           : 5.0 bpw (B=16) -> VNNI L2-strip Wq[n_cnt/16][K/32][8][16] u32
//   (B3c) xefitq_v4_strip_s8_zeroslm_even_le48    : even 1/8-bpw (n16<=48, B=16) -> VNNI L2-strip (parallel 32-bit)
//   (B3d) xefitq_v4_strip_s8_zeroslm_even_gt48    : even 1/8-bpw (48<n16<=96, B=16) -> VNNI L2-strip (parallel 32-bit)
//   (B4) xefitq_v4_strip_s8_zeroslm_generic       : all 1/8 & 1/16 bpw Bresenham rungs (B=16) -> VNNI L2-strip
//   (B5) xefitq_v4_strip_s8_zeroslm_b18_k4        : 4.0 bpw (B=18) -> VNNI L2-strip
//   (B6) xefitq_v4_strip_s8_zeroslm_b18_generic   : all 1/8 & 1/16 bpw Bresenham rungs (B=18) -> VNNI L2-strip
//   (B7) xefitq_v4_strip_f16_generic              : exact FP16 Horner cubic02 L2-strip [n_cnt, K] half (B=16/18)
//   (C1) xefitq_v4_gemm_s8s8_32x32_h128_epilogue  : Local=512 (8x4 SGs, 256x128) VNNI s8xs8 XMX DPAS + H_128/svh/res
//   (C1b) xefitq_v4_gemm_s8s8_128x128_h128_epilogue: Local=256 (4x4 SGs, 128x128) small-grid VNNI s8xs8 XMX DPAS
//   (C2) xefitq_v4_gemm_f16_32x32_h128_epilogue   : Local=512 (8x4 SGs) exact FP16 XMX DPAS + fused H_128/svh/res -> BF16
//   (D1-D3) xefitq_v4_direct_reg_s8s8_m32_{k4,k3,k2}: M=16..64 medium-batch bridge (Local=128, direct trellis->s8 DPAS)

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
typedef ushort xf_ushort64 __attribute__((ext_vector_type(64)));
xf_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif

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
inline uchar8 xf_sg_load_uc8(__global const uchar *p, const int lane) {
    uchar8 r;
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
inline uchar8 xf_sg_load_uc8(__global const uchar *p, const int lane) {
    (void)lane;
    return intel_sub_group_block_read_uc8(p);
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

// (A4b) 0-ULP bit-exact 2-projection H_128 row activation quantizer (Grid: (M, 2, 1), Local: (128, 1, 1)).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_had128_actq_s8_multi2(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global char         *__restrict Out0_s8,
    __global char         *__restrict Out1_s8,
    __global float        *__restrict Sx0,
    __global float        *__restrict Sx1,
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1
) {
    __local float slm_red[8];
    const int j = (int)get_group_id(1);
    if (j < 0 || j >= 2) return;
    __global const ushort *suh = (j == 0) ? Suh0     : Suh1;
    __global char         *out = (j == 0) ? Out0_s8  : Out1_s8;
    __global float        *sx  = (j == 0) ? Sx0      : Sx1;
    const int us               = (j == 0) ? use_suh0 : use_suh1;
    xf_actq_row_reg_core(X_bf16, suh, out, sx, slm_red, M, K, us, 1);
}

// (A4c) 0-ULP bit-exact 4-projection H_128 row activation quantizer (Grid: (M, 4, 1), Local: (128, 1, 1)).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_had128_actq_s8_multi4(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global const ushort *__restrict Suh2,
    __global const ushort *__restrict Suh3,
    __global char         *__restrict Out0_s8,
    __global char         *__restrict Out1_s8,
    __global char         *__restrict Out2_s8,
    __global char         *__restrict Out3_s8,
    __global float        *__restrict Sx0,
    __global float        *__restrict Sx1,
    __global float        *__restrict Sx2,
    __global float        *__restrict Sx3,
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1,
    const int use_suh2,
    const int use_suh3
) {
    __local float slm_red[8];
    const int j = (int)get_group_id(1);
    if (j < 0 || j >= 4) return;
    __global const ushort *suh = (j == 0) ? Suh0     : ((j == 1) ? Suh1     : ((j == 2) ? Suh2     : Suh3));
    __global char         *out = (j == 0) ? Out0_s8  : ((j == 1) ? Out1_s8  : ((j == 2) ? Out2_s8  : Out3_s8));
    __global float        *sx  = (j == 0) ? Sx0      : ((j == 1) ? Sx1      : ((j == 2) ? Sx2      : Sx3));
    const int us               = (j == 0) ? use_suh0 : ((j == 1) ? use_suh1 : ((j == 2) ? use_suh2 : use_suh3));
    xf_actq_row_reg_core(X_bf16, suh, out, sx, slm_red, M, K, us, 1);
}

// Per-128-group (g128) fused rotation + INT8 activation quantizer (0 B SLM, 0 barriers).
// Multi-row-per-SG layout: each SG owns one (mt, blk) tile of 16 consecutive rows x 128 cols.
//   - Loads & decodes Suh ONCE across all 16 rows (16x fewer Suh reads/conversions, 0 inner branches).
//   - Accumulates 16 per-row scales across lanes 0..15 and emits ONE 64-byte coalesced Sx store.
//   - Packs (blk, mt) tightly across WGs so narrow K (e.g. K=512, n128=4) has zero idle subgroups.
// Grid: (ceil(ceil(M/16) * (K/128) / 8), 1, 1), Local: (128, 1, 1).
inline void xf_actq_g128_core(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh,
    const int use_h128
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n128    = K >> 7;
    const int m_tiles = (M + 15) >> 4;
    const int tid_sg  = (int)get_group_id(0) * 8 + sg;
    const int mt      = tid_sg / n128;
    if (mt >= m_tiles) return;
    const int blk = tid_sg - mt * n128;
    const int m0  = mt << 4;
    const int k0  = blk << 7;

    float sv[8];
    if (use_suh == 2) {
        const ushort8 sr = xf_sg_load_us8(Suh + k0, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sv[j] = (float)as_half(sr[j]);
    } else if (use_suh != 0) {
        const ushort8 sr = xf_sg_load_us8(Suh + k0, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sv[j] = xf_bf16_to_f32(sr[j]);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) sv[j] = 1.0f;
    }

    __global const ushort *xp = X_bf16 + (long)m0 * (long)K + k0;
    __global char         *op = Out_s8 + (long)m0 * (long)K + k0;
    const int rem = min(16, M - m0);
    float my_scale = 1e-12f;

    if (rem == 16) {
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < 16; ++r) {
            const ushort8 xr = xf_sg_load_us8(xp + (long)r * (long)K, lane);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = xf_bf16_to_f32(xr[j]) * sv[j];
            }
            if (use_h128 != 0) {
                xf_fwht128_sg16(v, lane);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
                }
            }
            float mx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmax(mx, fabs(v[j]));
            const float gmax  = sub_group_reduce_max(mx);
            const bool  valid = isfinite(gmax) && (gmax > 1e-12f);
            const float scale = valid ? fmax(gmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
            const float inv_s = valid ? (127.0f / gmax) : 0.0f;
            my_scale = (lane == r) ? scale : my_scale;
            uchar8 ob;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vj = valid ? v[j] : 0.0f;
                ob[j] = (uchar)(as_uint(fma(vj, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
            }
            xf_sg_store_uc8((__global uchar *)(op + (long)r * (long)K), ob, lane);
        }
        Sx[(long)blk * (long)M + (long)(m0 + lane)] = my_scale;
    } else {
        for (int r = 0; r < rem; ++r) {
            const ushort8 xr = xf_sg_load_us8(xp + (long)r * (long)K, lane);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = xf_bf16_to_f32(xr[j]) * sv[j];
            }
            if (use_h128 != 0) {
                xf_fwht128_sg16(v, lane);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
                }
            }
            float mx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmax(mx, fabs(v[j]));
            const float gmax  = sub_group_reduce_max(mx);
            const bool  valid = isfinite(gmax) && (gmax > 1e-12f);
            const float scale = valid ? fmax(gmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
            const float inv_s = valid ? (127.0f / gmax) : 0.0f;
            my_scale = (lane == r) ? scale : my_scale;
            uchar8 ob;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vj = valid ? v[j] : 0.0f;
                ob[j] = (uchar)(as_uint(fma(vj, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
            }
            xf_sg_store_uc8((__global uchar *)(op + (long)r * (long)K), ob, lane);
        }
        if (lane < rem) Sx[(long)blk * (long)M + (long)(m0 + lane)] = my_scale;
    }
}

// (A4b) Per-128-group (g128) H_16 fused activation quantizer (0 B SLM, 0 barriers)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_had16_actq_g128_s8(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    xf_actq_g128_core(X_bf16, Suh, Out_s8, Sx, M, K, use_suh, 0);
}

// (A4c) Per-128-group (g128) H_128 fused activation quantizer (0 B SLM, 0 barriers)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_had128_actq_g128_s8(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    xf_actq_g128_core(X_bf16, Suh, Out_s8, Sx, M, K, use_suh, 1);
}

inline void xf_load_suh_f8(
    __global const ushort *__restrict Suh,
    const int k0,
    const int use_suh,
    const int lane,
    float sv[8]
) {
    if (use_suh == 2) {
        const ushort8 sr = xf_sg_load_us8(Suh + k0, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sv[j] = (float)as_half(sr[j]);
    } else if (use_suh != 0) {
        const ushort8 sr = xf_sg_load_us8(Suh + k0, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sv[j] = xf_bf16_to_f32(sr[j]);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) sv[j] = 1.0f;
    }
}

inline float xf_actq_g128_h128_branch_row(
    const float xf[8],
    const float sv[8],
    __global char *__restrict op_row,
    const int lane
) {
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = xf[j] * sv[j];
    xf_fwht128_sg16(v, lane);
    float mx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmax(mx, fabs(v[j]));
    const float gmax  = sub_group_reduce_max(mx);
    const bool  valid = isfinite(gmax) && (gmax > 1e-12f);
    const float scale = valid ? fmax(gmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float inv_s = valid ? (127.0f / gmax) : 0.0f;
    uchar8 ob;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float vj = valid ? v[j] : 0.0f;
        ob[j] = (uchar)(as_uint(fma(vj, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
    }
    xf_sg_store_uc8((__global uchar *)op_row, ob, lane);
    return scale;
}

// (A4d) Wave 11A: 2-way Multi-Suh single-read g128 H_128 ActQ (qkv+z 30x, gate+up 40x).
//       Reads X_bf16 ONCE per 16x128 tile, applies per-branch Suh + H_128 + g128 RNE quant in registers.
//       100% bit-identical (0.0 max error) to two calls to xefitq_v4_prefill_had128_actq_g128_s8.
//       Grid: (ceil(ceil(M/16) * (K/128) / 8), 1, 1), Local: (128, 1, 1), 0 B SLM, 0 barriers.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_had128_actq_g128_s8_multi2(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global char         *__restrict Out0_s8,
    __global float        *__restrict Sx0,
    __global char         *__restrict Out1_s8,
    __global float        *__restrict Sx1,
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n128    = K >> 7;
    const int m_tiles = (M + 15) >> 4;
    const int tid_sg  = (int)get_group_id(0) * 8 + sg;
    const int mt      = tid_sg / n128;
    if (mt >= m_tiles) return;
    const int blk = tid_sg - mt * n128;
    const int m0  = mt << 4;
    const int k0  = blk << 7;

    float sv0[8], sv1[8];
    xf_load_suh_f8(Suh0, k0, use_suh0, lane, sv0);
    xf_load_suh_f8(Suh1, k0, use_suh1, lane, sv1);

    __global const ushort *xp  = X_bf16  + (long)m0 * (long)K + k0;
    __global char         *op0 = Out0_s8 + (long)m0 * (long)K + k0;
    __global char         *op1 = Out1_s8 + (long)m0 * (long)K + k0;
    const int rem = min(16, M - m0);
    float my_scale0 = 1e-12f;
    float my_scale1 = 1e-12f;

    if (rem == 16) {
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < 16; ++r) {
            const ushort8 xr = xf_sg_load_us8(xp + (long)r * (long)K, lane);
            float xf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) xf[j] = xf_bf16_to_f32(xr[j]);
            const float sc0 = xf_actq_g128_h128_branch_row(xf, sv0, op0 + (long)r * (long)K, lane);
            const float sc1 = xf_actq_g128_h128_branch_row(xf, sv1, op1 + (long)r * (long)K, lane);
            my_scale0 = (lane == r) ? sc0 : my_scale0;
            my_scale1 = (lane == r) ? sc1 : my_scale1;
        }
        const long sx_idx = (long)blk * (long)M + (long)(m0 + lane);
        Sx0[sx_idx] = my_scale0;
        Sx1[sx_idx] = my_scale1;
    } else {
        for (int r = 0; r < rem; ++r) {
            const ushort8 xr = xf_sg_load_us8(xp + (long)r * (long)K, lane);
            float xf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) xf[j] = xf_bf16_to_f32(xr[j]);
            const float sc0 = xf_actq_g128_h128_branch_row(xf, sv0, op0 + (long)r * (long)K, lane);
            const float sc1 = xf_actq_g128_h128_branch_row(xf, sv1, op1 + (long)r * (long)K, lane);
            my_scale0 = (lane == r) ? sc0 : my_scale0;
            my_scale1 = (lane == r) ? sc1 : my_scale1;
        }
        if (lane < rem) {
            const long sx_idx = (long)blk * (long)M + (long)(m0 + lane);
            Sx0[sx_idx] = my_scale0;
            Sx1[sx_idx] = my_scale1;
        }
    }
}

// (A4e) Wave 11A: 3-way Multi-Suh single-read g128 H_128 ActQ (QSA q+k+v 10x).
//       Reads X_bf16 ONCE per 16x128 tile, applies 3 per-branch Suh + H_128 + g128 RNE quant in registers.
//       100% bit-identical (0.0 max error) to three calls to xefitq_v4_prefill_had128_actq_g128_s8.
//       Grid: (ceil(ceil(M/16) * (K/128) / 8), 1, 1), Local: (128, 1, 1), 0 B SLM, 0 barriers.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_had128_actq_g128_s8_multi3(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global const ushort *__restrict Suh2,
    __global char         *__restrict Out0_s8,
    __global float        *__restrict Sx0,
    __global char         *__restrict Out1_s8,
    __global float        *__restrict Sx1,
    __global char         *__restrict Out2_s8,
    __global float        *__restrict Sx2,
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1,
    const int use_suh2
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n128    = K >> 7;
    const int m_tiles = (M + 15) >> 4;
    const int tid_sg  = (int)get_group_id(0) * 8 + sg;
    const int mt      = tid_sg / n128;
    if (mt >= m_tiles) return;
    const int blk = tid_sg - mt * n128;
    const int m0  = mt << 4;
    const int k0  = blk << 7;

    float sv0[8], sv1[8], sv2[8];
    xf_load_suh_f8(Suh0, k0, use_suh0, lane, sv0);
    xf_load_suh_f8(Suh1, k0, use_suh1, lane, sv1);
    xf_load_suh_f8(Suh2, k0, use_suh2, lane, sv2);

    __global const ushort *xp  = X_bf16  + (long)m0 * (long)K + k0;
    __global char         *op0 = Out0_s8 + (long)m0 * (long)K + k0;
    __global char         *op1 = Out1_s8 + (long)m0 * (long)K + k0;
    __global char         *op2 = Out2_s8 + (long)m0 * (long)K + k0;
    const int rem = min(16, M - m0);
    float my_scale0 = 1e-12f;
    float my_scale1 = 1e-12f;
    float my_scale2 = 1e-12f;

    if (rem == 16) {
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < 16; ++r) {
            const ushort8 xr = xf_sg_load_us8(xp + (long)r * (long)K, lane);
            float xf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) xf[j] = xf_bf16_to_f32(xr[j]);
            const float sc0 = xf_actq_g128_h128_branch_row(xf, sv0, op0 + (long)r * (long)K, lane);
            const float sc1 = xf_actq_g128_h128_branch_row(xf, sv1, op1 + (long)r * (long)K, lane);
            const float sc2 = xf_actq_g128_h128_branch_row(xf, sv2, op2 + (long)r * (long)K, lane);
            my_scale0 = (lane == r) ? sc0 : my_scale0;
            my_scale1 = (lane == r) ? sc1 : my_scale1;
            my_scale2 = (lane == r) ? sc2 : my_scale2;
        }
        const long sx_idx = (long)blk * (long)M + (long)(m0 + lane);
        Sx0[sx_idx] = my_scale0;
        Sx1[sx_idx] = my_scale1;
        Sx2[sx_idx] = my_scale2;
    } else {
        for (int r = 0; r < rem; ++r) {
            const ushort8 xr = xf_sg_load_us8(xp + (long)r * (long)K, lane);
            float xf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) xf[j] = xf_bf16_to_f32(xr[j]);
            const float sc0 = xf_actq_g128_h128_branch_row(xf, sv0, op0 + (long)r * (long)K, lane);
            const float sc1 = xf_actq_g128_h128_branch_row(xf, sv1, op1 + (long)r * (long)K, lane);
            const float sc2 = xf_actq_g128_h128_branch_row(xf, sv2, op2 + (long)r * (long)K, lane);
            my_scale0 = (lane == r) ? sc0 : my_scale0;
            my_scale1 = (lane == r) ? sc1 : my_scale1;
            my_scale2 = (lane == r) ? sc2 : my_scale2;
        }
        if (lane < rem) {
            const long sx_idx = (long)blk * (long)M + (long)(m0 + lane);
            Sx0[sx_idx] = my_scale0;
            Sx1[sx_idx] = my_scale1;
            Sx2[sx_idx] = my_scale2;
        }
    }
}

// (A4f) Wave 11A: Fused GDN Gated RMSNorm + Sigmoid Gate + KroQ Suh + H_128 + g128 INT8 ActQ.
//       Bit-identical to qwen4_gdn_norm_sigmoid_gate_bf16 -> xefitq_v4_prefill_had128_actq_g128_s8.
//       Supports L2-hot WY sub-chunk pipelining via (m_off, M_total): eliminates 1.92 GB d_gdn_y_ DRAM!
//       Grid: (ceil(ceil(ms/16) * Hv / 8), 1, 1), Local: (128, 1, 1), 0 B SLM, 0 barriers.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_gdn_norm_sig_had128_actq_g128_s8(
    __global const ushort *__restrict O_bf16,     // [ms, Hv*128] BF16 (L2-hot sub-chunk)
    __global const ushort *__restrict Z_bf16,     // [ms, z_stride] BF16 (offset by t0*z_stride)
    __global const ushort *__restrict NormW_bf16, // [128] BF16 (plain w)
    __global const ushort *__restrict Suh,        // [Hv*128] BF16/FP16
    __global char         *__restrict Out_s8,     // [M_total, Hv*128] INT8
    __global float        *__restrict Sx,         // [Hv, M_total] FP32
    const int   z_offset,
    const int   z_stride,
    const int   Hv,
    const int   ms,
    const int   m_off,
    const int   M_total,
    const float eps,
    const int   use_suh
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int m_tiles = (ms + 15) >> 4;
    const int tid_sg  = (int)get_group_id(0) * 8 + sg;
    const int mt      = tid_sg / Hv;
    if (mt >= m_tiles) return;
    const int hv = tid_sg - mt * Hv;
    const int m0 = mt << 4;
    const int k0 = hv << 7;
    const int K  = Hv << 7;

    float nw[8], sv[8];
    const ushort8 nw_u = xf_sg_load_us8(NormW_bf16, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) nw[j] = xf_bf16_to_f32(nw_u[j]);
    xf_load_suh_f8(Suh, k0, use_suh, lane, sv);

    __global const ushort *op_in = O_bf16 + (long)m0 * (long)K + k0;
    __global const ushort *zp_in = Z_bf16 + (long)m0 * (long)z_stride + z_offset + k0;
    __global char         *op    = Out_s8 + (long)(m_off + m0) * (long)K + k0;
    const int rem = min(16, ms - m0);
    float my_scale = 1e-12f;

    if (rem == 16) {
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < 16; ++r) {
            const ushort8 ov_u = xf_sg_load_us8(op_in + (long)r * (long)K, lane);
            const ushort8 zv_u = xf_sg_load_us8(zp_in + (long)r * (long)z_stride, lane);
            float ov[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = xf_bf16_to_f32(ov_u[j]);
            const float sq_sum =
                fma(ov[0], ov[0], fma(ov[1], ov[1], fma(ov[2], ov[2], fma(ov[3], ov[3],
                fma(ov[4], ov[4], fma(ov[5], ov[5], fma(ov[6], ov[6], ov[7] * ov[7])))))));
            const float inv_r = rsqrt(sub_group_reduce_add(sq_sum) / 128.0f + eps);
            float xf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float nb  = xf_bf16_to_f32(xf_f32_to_bf16(ov[j] * inv_r));
                const float sig = 1.0f / (1.0f + exp(-xf_bf16_to_f32(zv_u[j])));
                xf[j] = xf_bf16_to_f32(xf_f32_to_bf16((nb * nw[j]) * sig));
            }
            const float sc = xf_actq_g128_h128_branch_row(xf, sv, op + (long)r * (long)K, lane);
            my_scale = (lane == r) ? sc : my_scale;
        }
        Sx[(long)hv * (long)M_total + (long)(m_off + m0 + lane)] = my_scale;
    } else {
        for (int r = 0; r < rem; ++r) {
            const ushort8 ov_u = xf_sg_load_us8(op_in + (long)r * (long)K, lane);
            const ushort8 zv_u = xf_sg_load_us8(zp_in + (long)r * (long)z_stride, lane);
            float ov[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = xf_bf16_to_f32(ov_u[j]);
            const float sq_sum =
                fma(ov[0], ov[0], fma(ov[1], ov[1], fma(ov[2], ov[2], fma(ov[3], ov[3],
                fma(ov[4], ov[4], fma(ov[5], ov[5], fma(ov[6], ov[6], ov[7] * ov[7])))))));
            const float inv_r = rsqrt(sub_group_reduce_add(sq_sum) / 128.0f + eps);
            float xf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float nb  = xf_bf16_to_f32(xf_f32_to_bf16(ov[j] * inv_r));
                const float sig = 1.0f / (1.0f + exp(-xf_bf16_to_f32(zv_u[j])));
                xf[j] = xf_bf16_to_f32(xf_f32_to_bf16((nb * nw[j]) * sig));
            }
            const float sc = xf_actq_g128_h128_branch_row(xf, sv, op + (long)r * (long)K, lane);
            my_scale = (lane == r) ? sc : my_scale;
        }
        if (lane < rem) Sx[(long)hv * (long)M_total + (long)(m_off + m0 + lane)] = my_scale;
    }
}

// (A4g) Wave 11A: Fused QSA Attention Sigmoid Gate + KroQ Suh + H_128 + g128 INT8 ActQ (o_proj 10x).
//       Bit-identical to qwen3_attn_gate_mul_bf16 -> xefitq_v4_prefill_had128_actq_g128_s8.
//       Grid: (ceil(ceil(M/16) * (K/128) / 8), 1, 1), Local: (128, 1, 1), 0 B SLM, 0 barriers.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_attn_gate_had128_actq_g128_s8(
    __global const ushort *__restrict Attn_bf16,
    __global const ushort *__restrict Gate_bf16,
    __global const ushort *__restrict Suh,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n128    = K >> 7;
    const int m_tiles = (M + 15) >> 4;
    const int tid_sg  = (int)get_group_id(0) * 8 + sg;
    const int mt      = tid_sg / n128;
    if (mt >= m_tiles) return;
    const int blk = tid_sg - mt * n128;
    const int m0  = mt << 4;
    const int k0  = blk << 7;

    float sv[8];
    xf_load_suh_f8(Suh, k0, use_suh, lane, sv);

    __global const ushort *ap = Attn_bf16 + (long)m0 * (long)K + k0;
    __global const ushort *gp = Gate_bf16 + (long)m0 * (long)K + k0;
    __global char         *op = Out_s8    + (long)m0 * (long)K + k0;
    const int rem = min(16, M - m0);
    float my_scale = 1e-12f;

    if (rem == 16) {
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < 16; ++r) {
            const ushort8 av = xf_sg_load_us8(ap + (long)r * (long)K, lane);
            const ushort8 gv = xf_sg_load_us8(gp + (long)r * (long)K, lane);
            float xf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = xf_bf16_to_f32(av[j]);
                const float g = xf_bf16_to_f32(gv[j]);
                xf[j] = xf_bf16_to_f32(xf_f32_to_bf16(a * (1.0f / (1.0f + exp(-g)))));
            }
            const float sc = xf_actq_g128_h128_branch_row(xf, sv, op + (long)r * (long)K, lane);
            my_scale = (lane == r) ? sc : my_scale;
        }
        Sx[(long)blk * (long)M + (long)(m0 + lane)] = my_scale;
    } else {
        for (int r = 0; r < rem; ++r) {
            const ushort8 av = xf_sg_load_us8(ap + (long)r * (long)K, lane);
            const ushort8 gv = xf_sg_load_us8(gp + (long)r * (long)K, lane);
            float xf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = xf_bf16_to_f32(av[j]);
                const float g = xf_bf16_to_f32(gv[j]);
                xf[j] = xf_bf16_to_f32(xf_f32_to_bf16(a * (1.0f / (1.0f + exp(-g)))));
            }
            const float sc = xf_actq_g128_h128_branch_row(xf, sv, op + (long)r * (long)K, lane);
            my_scale = (lane == r) ? sc : my_scale;
        }
        if (lane < rem) Sx[(long)blk * (long)M + (long)(m0 + lane)] = my_scale;
    }
}

// (A4h) Wave 11A: Fused SwiGLU SiLU(gate)*up + KroQ Suh + H_128 + g128 INT8 ActQ (sh_down 40x).
//       Bit-identical to silu_mul_bf16 -> xefitq_v4_prefill_had128_actq_g128_s8.
//       Grid: (ceil(ceil(M/16) * (K/128) / 8), 1, 1), Local: (128, 1, 1), 0 B SLM, 0 barriers.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_silu_mul_had128_actq_g128_s8(
    __global const ushort *__restrict GateUp_bf16, // [M, row_stride] BF16 (gate at +0, up at +K)
    __global const ushort *__restrict Suh,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int row_stride,
    const int use_suh
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n128    = K >> 7;
    const int m_tiles = (M + 15) >> 4;
    const int tid_sg  = (int)get_group_id(0) * 8 + sg;
    const int mt      = tid_sg / n128;
    if (mt >= m_tiles) return;
    const int blk = tid_sg - mt * n128;
    const int m0  = mt << 4;
    const int k0  = blk << 7;

    float sv[8];
    xf_load_suh_f8(Suh, k0, use_suh, lane, sv);

    __global const ushort *gp = GateUp_bf16 + (long)m0 * (long)row_stride + k0;
    __global const ushort *up = gp + K;
    __global char         *op = Out_s8 + (long)m0 * (long)K + k0;
    const int rem = min(16, M - m0);
    float my_scale = 1e-12f;

    if (rem == 16) {
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < 16; ++r) {
            const ushort8 gv = xf_sg_load_us8(gp + (long)r * (long)row_stride, lane);
            const ushort8 uv = xf_sg_load_us8(up + (long)r * (long)row_stride, lane);
            float xf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float g = xf_bf16_to_f32(gv[j]);
                const float u = xf_bf16_to_f32(uv[j]);
                xf[j] = xf_bf16_to_f32(xf_f32_to_bf16((g / (1.0f + exp(-g))) * u));
            }
            const float sc = xf_actq_g128_h128_branch_row(xf, sv, op + (long)r * (long)K, lane);
            my_scale = (lane == r) ? sc : my_scale;
        }
        Sx[(long)blk * (long)M + (long)(m0 + lane)] = my_scale;
    } else {
        for (int r = 0; r < rem; ++r) {
            const ushort8 gv = xf_sg_load_us8(gp + (long)r * (long)row_stride, lane);
            const ushort8 uv = xf_sg_load_us8(up + (long)r * (long)row_stride, lane);
            float xf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float g = xf_bf16_to_f32(gv[j]);
                const float u = xf_bf16_to_f32(uv[j]);
                xf[j] = xf_bf16_to_f32(xf_f32_to_bf16((g / (1.0f + exp(-g))) * u));
            }
            const float sc = xf_actq_g128_h128_branch_row(xf, sv, op + (long)r * (long)K, lane);
            my_scale = (lane == r) ? sc : my_scale;
        }
        if (lane < rem) Sx[(long)blk * (long)M + (long)(m0 + lane)] = my_scale;
    }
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

inline void xf_rot_f16_branch_row(
    const float xf[8],
    const float sv[8],
    __global ushort *__restrict op_row,
    const int h_mode,
    const int lane
) {
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = xf[j] * sv[j];
    if (h_mode == 2) {
        xf_fwht128_sg16(v, lane);
    } else if (h_mode == 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
    }
    ushort8 oh;
    #pragma unroll
    for (int j = 0; j < 8; ++j) oh[j] = as_ushort((half)v[j]);
    xf_sg_store_us8(op_row, oh, lane);
}

// (A5b) 2-way Multi-Suh single-read exact FP16 rotation (qkv+z, sh_gate+sh_up).
//       Reads X_bf16 ONCE per 16x128 tile and loads Suh0/Suh1 ONCE across 16 rows.
//       Bit-identical (0 ULP) to two calls to xefitq_v4_prefill_rot_f16.
//       Grid: (ceil(ceil(M/16) * (K/128) / 8), 1, 1), Local: (128, 1, 1), 0 B SLM, 0 barriers.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_rot_f16_multi2(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global ushort       *__restrict Out0_f16,
    __global ushort       *__restrict Out1_f16,
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1,
    const int h_mode
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n128    = K >> 7;
    const int m_tiles = (M + 15) >> 4;
    const int tid_sg  = (int)get_group_id(0) * 8 + sg;
    const int mt      = tid_sg / n128;
    if (mt >= m_tiles) return;
    const int blk = tid_sg - mt * n128;
    const int m0  = mt << 4;
    const int k0  = blk << 7;

    float sv0[8], sv1[8];
    xf_load_suh_f8(Suh0, k0, use_suh0, lane, sv0);
    xf_load_suh_f8(Suh1, k0, use_suh1, lane, sv1);

    __global const ushort *xp  = X_bf16   + (long)m0 * (long)K + k0;
    __global ushort       *op0 = Out0_f16 + (long)m0 * (long)K + k0;
    __global ushort       *op1 = Out1_f16 + (long)m0 * (long)K + k0;
    const int rem = min(16, M - m0);

    __attribute__((opencl_unroll_hint(1)))
    for (int r = 0; r < rem; ++r) {
        const ushort8 xr = xf_sg_load_us8(xp + (long)r * (long)K, lane);
        float xf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) xf[j] = xf_bf16_to_f32(xr[j]);
        xf_rot_f16_branch_row(xf, sv0, op0 + (long)r * (long)K, h_mode, lane);
        xf_rot_f16_branch_row(xf, sv1, op1 + (long)r * (long)K, h_mode, lane);
    }
}

// (A5c) 3-way Multi-Suh single-read exact FP16 rotation (QSA q+k+v).
//       Reads X_bf16 ONCE per 16x128 tile and loads Suh0/Suh1/Suh2 ONCE across 16 rows.
//       Bit-identical (0 ULP) to three calls to xefitq_v4_prefill_rot_f16.
//       Grid: (ceil(ceil(M/16) * (K/128) / 8), 1, 1), Local: (128, 1, 1), 0 B SLM, 0 barriers.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_rot_f16_multi3(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global const ushort *__restrict Suh2,
    __global ushort       *__restrict Out0_f16,
    __global ushort       *__restrict Out1_f16,
    __global ushort       *__restrict Out2_f16,
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1,
    const int use_suh2,
    const int h_mode
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n128    = K >> 7;
    const int m_tiles = (M + 15) >> 4;
    const int tid_sg  = (int)get_group_id(0) * 8 + sg;
    const int mt      = tid_sg / n128;
    if (mt >= m_tiles) return;
    const int blk = tid_sg - mt * n128;
    const int m0  = mt << 4;
    const int k0  = blk << 7;

    float sv0[8], sv1[8], sv2[8];
    xf_load_suh_f8(Suh0, k0, use_suh0, lane, sv0);
    xf_load_suh_f8(Suh1, k0, use_suh1, lane, sv1);
    xf_load_suh_f8(Suh2, k0, use_suh2, lane, sv2);

    __global const ushort *xp  = X_bf16   + (long)m0 * (long)K + k0;
    __global ushort       *op0 = Out0_f16 + (long)m0 * (long)K + k0;
    __global ushort       *op1 = Out1_f16 + (long)m0 * (long)K + k0;
    __global ushort       *op2 = Out2_f16 + (long)m0 * (long)K + k0;
    const int rem = min(16, M - m0);

    __attribute__((opencl_unroll_hint(1)))
    for (int r = 0; r < rem; ++r) {
        const ushort8 xr = xf_sg_load_us8(xp + (long)r * (long)K, lane);
        float xf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) xf[j] = xf_bf16_to_f32(xr[j]);
        xf_rot_f16_branch_row(xf, sv0, op0 + (long)r * (long)K, h_mode, lane);
        xf_rot_f16_branch_row(xf, sv1, op1 + (long)r * (long)K, h_mode, lane);
        xf_rot_f16_branch_row(xf, sv2, op2 + (long)r * (long)K, h_mode, lane);
    }
}

inline float xf_fast_silu(const float x) {
#ifdef XEFITQ_PORTABLE_CPU
    return x / (1.0f + exp(-x));
#else
    return x * native_recip(1.0f + native_exp(-x));
#endif
}

// (A6) Fused SwiGLU silu(gate)*up + BF16 round + suh + H_128/H_16 + per-row INT8 (0x4B400000 RNE)
//      Bit-exact (ndiff=0) with silu_mul_bf16 + xefitq_v4_prefill_had{128,16}_actq_s8.
//      Supports both fused [M, 2*K] (Gate=gu, Up=gu+K, row_stride=2*K) and split (Gate, Up, row_stride=K).
//      Local=256 (16 SGs): keeps full rotated row in registers up to K <= 20480 (10 blocks/SG, 64 B SLM; covers Muse K=19968!).
//      Grid: (M, 1, 1), Local: (256, 1, 1). Requires K % 128 == 0.
#define XF_SILU_ACTQ_NSG 16
#define XF_SILU_ACTQ_MAX10 10
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_prefill_silu_mul_had128_actq_s8(
    __global const ushort *__restrict Gate_bf16,
    __global const ushort *__restrict Up_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int row_stride,
    const int use_suh,
    const int use_h128
) {
    __local float slm_red[XF_SILU_ACTQ_NSG];
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    __global const ushort *gp = Gate_bf16 + (long)m * row_stride;
    __global const ushort *up = Up_bf16   + (long)m * row_stride;
    __global char         *op = Out_s8    + (long)m * K;

    if (n128 <= 64) {
        // Fast 4-block register path (covers K <= 8192, e.g. LFM3 K=7680: 32 float regs/lane).
        float vb[4][8];
        float sg_max = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int blk = sg + (bi << 4);
            if (blk < n128) {
                const int k0 = blk * 128;
                const ushort8 gr = xf_sg_load_us8(gp + k0, lane);
                const ushort8 ur = xf_sg_load_us8(up + k0, lane);
                const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float gv = xf_bf16_to_f32(gr[j]);
                    const float uv = xf_bf16_to_f32(ur[j]);
                    const float ab = xf_bf16_to_f32(xf_f32_to_bf16(xf_fast_silu(gv) * uv));
                    v[j] = ab * xf_suh_decode(sr[j], use_suh);
                }
                if (use_h128 != 0) {
                    xf_fwht128_sg16(v, lane);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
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
        for (int i = 0; i < XF_SILU_ACTQ_NSG; ++i) rmax = fmax(rmax, slm_red[i]);
        const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
        const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
        if (sg == 0 && lane == 0) Sx[m] = scale;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int blk = sg + (bi << 4);
            if (blk < n128) {
                const int k0 = blk * 128;
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = valid_rmax ? vb[bi][j] : 0.0f;
                    ob[j] = (uchar)(as_uint(fma(val, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
                }
                xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
            }
        }
        return;
    }

    if (n128 <= (XF_SILU_ACTQ_NSG * XF_SILU_ACTQ_MAX10)) {
        // Wide register-cached path (covers Muse K=14336..20480 incl. K=19968 in 1 pass, 0 B row SLM).
        float vb[XF_SILU_ACTQ_MAX10][8];
        float sg_max = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < XF_SILU_ACTQ_MAX10; ++bi) {
            const int blk = sg + bi * XF_SILU_ACTQ_NSG;
            if (blk < n128) {
                const int k0 = blk * 128;
                const ushort8 gr = xf_sg_load_us8(gp + k0, lane);
                const ushort8 ur = xf_sg_load_us8(up + k0, lane);
                const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float gv = xf_bf16_to_f32(gr[j]);
                    const float uv = xf_bf16_to_f32(ur[j]);
                    const float ab = xf_bf16_to_f32(xf_f32_to_bf16(xf_fast_silu(gv) * uv));
                    v[j] = ab * xf_suh_decode(sr[j], use_suh);
                }
                if (use_h128 != 0) {
                    xf_fwht128_sg16(v, lane);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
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
        for (int i = 0; i < XF_SILU_ACTQ_NSG; ++i) rmax = fmax(rmax, slm_red[i]);
        const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
        const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
        if (sg == 0 && lane == 0) Sx[m] = scale;
        #pragma unroll
        for (int bi = 0; bi < XF_SILU_ACTQ_MAX10; ++bi) {
            const int blk = sg + bi * XF_SILU_ACTQ_NSG;
            if (blk < n128) {
                const int k0 = blk * 128;
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = valid_rmax ? vb[bi][j] : 0.0f;
                    ob[j] = (uchar)(as_uint(fma(val, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
                }
                xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
            }
        }
        return;
    }

    // Fallback for K > 20480: 2-pass global reads, 64 B SLM.
    float sg_max = 0.0f;
    for (int blk = sg; blk < n128; blk += XF_SILU_ACTQ_NSG) {
        const int k0 = blk * 128;
        const ushort8 gr = xf_sg_load_us8(gp + k0, lane);
        const ushort8 ur = xf_sg_load_us8(up + k0, lane);
        const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = xf_bf16_to_f32(gr[j]);
            const float uv = xf_bf16_to_f32(ur[j]);
            const float ab = xf_bf16_to_f32(xf_f32_to_bf16(xf_fast_silu(gv) * uv));
            v[j] = ab * xf_suh_decode(sr[j], use_suh);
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
    for (int i = 0; i < XF_SILU_ACTQ_NSG; ++i) rmax = fmax(rmax, slm_red[i]);
    const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
    const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
    if (sg == 0 && lane == 0) Sx[m] = scale;
    for (int blk = sg; blk < n128; blk += XF_SILU_ACTQ_NSG) {
        const int k0 = blk * 128;
        const ushort8 gr = xf_sg_load_us8(gp + k0, lane);
        const ushort8 ur = xf_sg_load_us8(up + k0, lane);
        const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = xf_bf16_to_f32(gr[j]);
            const float uv = xf_bf16_to_f32(ur[j]);
            const float ab = xf_bf16_to_f32(xf_f32_to_bf16(xf_fast_silu(gv) * uv));
            v[j] = ab * xf_suh_decode(sr[j], use_suh);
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
            const float val = valid_rmax ? v[j] : 0.0f;
            ob[j] = (uchar)(as_uint(fma(val, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
        }
        xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
    }
}
#undef XF_SILU_ACTQ_MAX10
#undef XF_SILU_ACTQ_NSG

inline float xf_fast_sigmoid(const float x) {
#ifdef XEFITQ_PORTABLE_CPU
    return 1.0f / (1.0f + exp(-x));
#else
    return 1.0f / (1.0f + native_exp(-x));
#endif
}

inline float xf_bfr(const float f) {
    return xf_bf16_to_f32(xf_f32_to_bf16(f));
}

// (A7) Fused Muse Attention Sigmoid Gate + BF16 round + Suh + H_128/H_16 + per-row INT8 ActQ
//      Bit-exact (0-ULP ndiff=0) with mg_attn_sigmoid_gate_bf16 + xefitq_v4_prefill_had{128,16}_actq_s8.
//      Eliminates d_attn_o BF16 write + re-read and 1 launch/layer (52 launches/chunk).
//      Grid: (M, 1, 1), Local: (128, 1, 1) (8 SGs). Register-cached for K <= 8192 (0 B row SLM).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_attn_sigmoid_gate_had128_actq_s8(
    __global const ushort *__restrict Attn_bf16,
    __global const ushort *__restrict Gate_bf16,
    __global const ushort *__restrict Suh,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh,
    const int use_h128
) {
    __local float slm_red[8];
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    __global const ushort *ap = Attn_bf16 + (long)m * K;
    __global const ushort *gp = Gate_bf16 + (long)m * K;
    __global char         *op = Out_s8    + (long)m * K;

    if (n128 <= 64) {
        float vb[8][8];
        float sg_max = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                const int k0 = blk * 128;
                const ushort8 ar = xf_sg_load_us8(ap + k0, lane);
                const ushort8 gr = xf_sg_load_us8(gp + k0, lane);
                const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh + k0, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float ab = xf_bfr(xf_bf16_to_f32(ar[j]) * xf_fast_sigmoid(xf_bf16_to_f32(gr[j])));
                    v[j] = ab * xf_suh_decode(sr[j], use_suh);
                }
                if (use_h128 != 0) {
                    xf_fwht128_sg16(v, lane);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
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
                    ob[j] = (uchar)(as_uint(fma(val, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
                }
                xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
            }
        }
        return;
    }

    float sg_max = 0.0f;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 ar = xf_sg_load_us8(ap + k0, lane);
        const ushort8 gr = xf_sg_load_us8(gp + k0, lane);
        const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float ab = xf_bfr(xf_bf16_to_f32(ar[j]) * xf_fast_sigmoid(xf_bf16_to_f32(gr[j])));
            v[j] = ab * xf_suh_decode(sr[j], use_suh);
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
        const ushort8 ar = xf_sg_load_us8(ap + k0, lane);
        const ushort8 gr = xf_sg_load_us8(gp + k0, lane);
        const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float ab = xf_bfr(xf_bf16_to_f32(ar[j]) * xf_fast_sigmoid(xf_bf16_to_f32(gr[j])));
            v[j] = ab * xf_suh_decode(sr[j], use_suh);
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
            const float val = valid_rmax ? v[j] : 0.0f;
            ob[j] = (uchar)(as_uint(fma(val, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
        }
        xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
    }
}

// Helper for (A8)-(A11): 0-ULP bit-exact KroQ H_128/H_16 + FP32 magic-bias INT8 ActQ from register-cached BF16 loc[8].
// Local=128 (8 SGs), handles H <= 8192 (n128 <= 64, <= 8 blocks/SG). 2x WG occupancy & 93% EU util on H=6656.
inline void xf_reg_bf16_actq_s8_pass(
    const ushort8          loc[8],
    __global const ushort *__restrict Suh,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    __local float         *sg_mred,
    const int m, const int H, const int sg, const int lane,
    const int use_suh, const int use_h128
) {
    const int n128 = H >> 7;
    __global char *op = Out_s8 + (long)m * (long)H;
    float vb[8][8];
    float sg_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int g = sg + (k << 3);
        if (g < n128) {
            const int k0 = g << 7;
            const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh + k0, lane) : (ushort8)(0x3F80u);
            const ushort8 xr = loc[k];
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
            for (int j = 0; j < 8; ++j) {
                sg_max = fmax(sg_max, fabs(v[j]));
                vb[k][j] = v[j];
            }
        }
    }
    sg_max = sub_group_reduce_max(sg_max);
    if (lane == 0) sg_mred[sg] = sg_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) rmax = fmax(rmax, sg_mred[i]);
    const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
    const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;
    if (sg == 0 && lane == 0) Sx[m] = scale;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int g = sg + (k << 3);
        if (g < n128) {
            const int k0 = g << 7;
            uchar8 ob;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float val = valid_rmax ? vb[k][j] : 0.0f;
                ob[j] = (uchar)(as_uint(fma(val, inv_s, FP32_MAGIC_BIAS)) & 0xFFu);
            }
            xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
        }
    }
}

// Shared centered sandwich-norm body for (A8)/(A9): loads sub_out, updates residual in-place, returns pre-norm BF16 in loc[8].
inline void xf_sandwich_norm_to_reg_bf16(
    __global ushort       *__restrict residual,
    __global const ushort *__restrict sub_out,
    __global const ushort *__restrict post_w,
    __global const ushort *__restrict pre_w,
    ushort8                loc[8],
    __local float          sg_nred[2][8],
    const int m, const int H, const int sg, const int lane,
    const float post_eps, const float pre_eps
) {
    const int n128 = H >> 7;
    const long row_off = (long)m * (long)H;
    float sum2_s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int g = sg + (k << 3);
        if (g < n128) {
            const ushort8 sp = xf_sg_load_us8(sub_out + row_off + (g << 7), lane);
            loc[k] = sp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float fv = xf_bf16_to_f32(sp[j]);
                sum2_s = fma(fv, fv, sum2_s);
            }
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_nred[0][sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot_s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot_s += sg_nred[0][i];
    const float inv_post = rsqrt(tot_s / (float)H + post_eps);

    float sum2_r = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int g = sg + (k << 3);
        if (g < n128) {
            const int k0 = g << 7;
            const ushort8 u   = loc[k];
            const ushort8 pw  = xf_sg_load_us8(post_w + k0, lane);
            const ushort8 rv0 = xf_sg_load_us8(residual + row_off + k0, lane);
            ushort8 rp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float rj = xf_bfr(xf_bf16_to_f32(rv0[j]) +
                                        xf_bfr(xf_bf16_to_f32(u[j]) * inv_post * (1.0f + xf_bf16_to_f32(pw[j]))));
                rp[j] = xf_f32_to_bf16(rj);
                sum2_r = fma(rj, rj, sum2_r);
            }
            xf_sg_store_us8(residual + row_off + k0, rp, lane);
            loc[k] = rp;
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_nred[1][sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot_r = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot_r += sg_nred[1][i];
    const float inv_pre = rsqrt(tot_r / (float)H + pre_eps);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int g = sg + (k << 3);
        if (g < n128) {
            const int k0 = g << 7;
            const ushort8 rv = loc[k];
            const ushort8 pw = xf_sg_load_us8(pre_w + k0, lane);
            ushort8 hn;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                hn[j] = xf_f32_to_bf16(xf_bf16_to_f32(rv[j]) * inv_pre * (1.0f + xf_bf16_to_f32(pw[j])));
            }
            loc[k] = hn;
        }
    }
}

// Shared TP2 INT8-unpack + centered sandwich-norm body for (A10)/(A11) (0 B row SLM).
inline void xf_tp2_unpack_sandwich_norm_to_reg_bf16(
    __global ushort       *__restrict residual,
    __global const ushort *__restrict sub_out,
    __global const uchar  *__restrict my_slot,
    __global const ushort *__restrict post_w,
    __global const ushort *__restrict pre_w,
    ushort8                loc[8],
    __local float          sg_nred[2][8],
    const int m, const int H, const int sm, const long slice_bytes,
    const int sg, const int lane, const float post_eps, const float pre_eps
) {
    const int n128 = H >> 7;
    const long row_off = (long)m * (long)H;
    const int si = m / sm;
    const int lm = m - si * sm;
    __global const uchar *sbase = my_slot + (long)si * slice_bytes;
    const long sc_off = (((long)sm * (long)H + 15L) & ~15L);
    const float sc = ((__global const float *)(sbase + sc_off))[lm];
    __global const uchar *qrow = sbase + (long)lm * (long)H;

    float sum2_s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int g = sg + (k << 3);
        if (g < n128) {
            const int k0 = g << 7;
            const ushort8 sp = xf_sg_load_us8(sub_out + row_off + k0, lane);
            const uchar8  qp = xf_sg_load_uc8(qrow + k0, lane);
            ushort8 up;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float fv = xf_bfr(xf_bf16_to_f32(sp[j]) + (float)((char)qp[j]) * sc);
                up[j] = xf_f32_to_bf16(fv);
                sum2_s = fma(fv, fv, sum2_s);
            }
            loc[k] = up;
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_nred[0][sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot_s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot_s += sg_nred[0][i];
    const float inv_post = rsqrt(tot_s / (float)H + post_eps);

    float sum2_r = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int g = sg + (k << 3);
        if (g < n128) {
            const int k0 = g << 7;
            const ushort8 u   = loc[k];
            const ushort8 pw  = xf_sg_load_us8(post_w + k0, lane);
            const ushort8 rv0 = xf_sg_load_us8(residual + row_off + k0, lane);
            ushort8 rp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float rj = xf_bfr(xf_bf16_to_f32(rv0[j]) +
                                        xf_bfr(xf_bf16_to_f32(u[j]) * inv_post * (1.0f + xf_bf16_to_f32(pw[j]))));
                rp[j] = xf_f32_to_bf16(rj);
                sum2_r = fma(rj, rj, sum2_r);
            }
            xf_sg_store_us8(residual + row_off + k0, rp, lane);
            loc[k] = rp;
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_nred[1][sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot_r = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot_r += sg_nred[1][i];
    const float inv_pre = rsqrt(tot_r / (float)H + pre_eps);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int g = sg + (k << 3);
        if (g < n128) {
            const int k0 = g << 7;
            const ushort8 rv = loc[k];
            const ushort8 pw = xf_sg_load_us8(pre_w + k0, lane);
            ushort8 hn;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                hn[j] = xf_f32_to_bf16(xf_bf16_to_f32(rv[j]) * inv_pre * (1.0f + xf_bf16_to_f32(pw[j])));
            }
            loc[k] = hn;
        }
    }
}

// (A8) Zero-d_h Fused Centered Sandwich Norm + 2-Way KroQ ActQ (Post-Attn -> MLP gate + up).
//      Eliminates d_h write + 2x d_h reads and collapses 3 launches -> 1.
//      Grid: (M, 1, 1), Local: (128, 1, 1). Requires H <= 8192 and H % 128 == 0.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_post_add_pre_norm_actq2_s8(
    __global ushort       *__restrict residual,
    __global const ushort *__restrict sub_out,
    __global const ushort *__restrict post_w,
    __global const ushort *__restrict pre_w,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global char         *__restrict Out0_s8,
    __global char         *__restrict Out1_s8,
    __global float        *__restrict Sx0,
    __global float        *__restrict Sx1,
    const int M, const int H, const float post_eps, const float pre_eps,
    const int use_suh_mask, const int use_h128_mask
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    __local float sg_nred[2][8];
    __local float sg_mred[2][8];
    ushort8 loc[8];
    xf_sandwich_norm_to_reg_bf16(residual, sub_out, post_w, pre_w, loc, sg_nred, m, H, sg, lane, post_eps, pre_eps);
    xf_reg_bf16_actq_s8_pass(loc, Suh0, Out0_s8, Sx0, sg_mred[0], m, H, sg, lane, (use_suh_mask >> 0) & 3, (use_h128_mask >> 0) & 1);
    xf_reg_bf16_actq_s8_pass(loc, Suh1, Out1_s8, Sx1, sg_mred[1], m, H, sg, lane, (use_suh_mask >> 2) & 3, (use_h128_mask >> 1) & 1);
}

// (A9) Zero-d_h Fused Centered Sandwich Norm + 4-Way KroQ ActQ (Post-MLP -> Next-Layer Q/Gate/K/V).
//      Eliminates d_h write + 4x d_h reads and collapses 5 launches -> 1.
//      Grid: (M, 1, 1), Local: (128, 1, 1). Requires H <= 8192 and H % 128 == 0.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_post_add_pre_norm_actq4_s8(
    __global ushort       *__restrict residual,
    __global const ushort *__restrict sub_out,
    __global const ushort *__restrict post_w,
    __global const ushort *__restrict pre_w,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global const ushort *__restrict Suh2,
    __global const ushort *__restrict Suh3,
    __global char         *__restrict Out0_s8,
    __global char         *__restrict Out1_s8,
    __global char         *__restrict Out2_s8,
    __global char         *__restrict Out3_s8,
    __global float        *__restrict Sx0,
    __global float        *__restrict Sx1,
    __global float        *__restrict Sx2,
    __global float        *__restrict Sx3,
    const int M, const int H, const float post_eps, const float pre_eps,
    const int use_suh_mask, const int use_h128_mask
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    __local float sg_nred[2][8];
    __local float sg_mred[4][8];
    ushort8 loc[8];
    xf_sandwich_norm_to_reg_bf16(residual, sub_out, post_w, pre_w, loc, sg_nred, m, H, sg, lane, post_eps, pre_eps);
    xf_reg_bf16_actq_s8_pass(loc, Suh0, Out0_s8, Sx0, sg_mred[0], m, H, sg, lane, (use_suh_mask >> 0) & 3, (use_h128_mask >> 0) & 1);
    xf_reg_bf16_actq_s8_pass(loc, Suh1, Out1_s8, Sx1, sg_mred[1], m, H, sg, lane, (use_suh_mask >> 2) & 3, (use_h128_mask >> 1) & 1);
    xf_reg_bf16_actq_s8_pass(loc, Suh2, Out2_s8, Sx2, sg_mred[2], m, H, sg, lane, (use_suh_mask >> 4) & 3, (use_h128_mask >> 2) & 1);
    xf_reg_bf16_actq_s8_pass(loc, Suh3, Out3_s8, Sx3, sg_mred[3], m, H, sg, lane, (use_suh_mask >> 6) & 3, (use_h128_mask >> 3) & 1);
}

// (A10) Fused TP2 INT8 Unpack+Add + Centered Sandwich Norm + 2-Way KroQ ActQ (Post-Attn -> MLP gate + up).
//       Grid: (M, 1, 1), Local: (128, 1, 1). Requires H <= 8192 and H % 128 == 0.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_tp2_unpack_add_i8_post_pre_norm_actq2_s8(
    __global ushort       *__restrict residual,
    __global const ushort *__restrict sub_out,
    __global const uchar  *__restrict my_slot,
    __global const ushort *__restrict post_w,
    __global const ushort *__restrict pre_w,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global char         *__restrict Out0_s8,
    __global char         *__restrict Out1_s8,
    __global float        *__restrict Sx0,
    __global float        *__restrict Sx1,
    const int M, const int H, const int sm, const long slice_bytes,
    const float post_eps, const float pre_eps,
    const int use_suh_mask, const int use_h128_mask
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    __local float sg_nred[2][8];
    __local float sg_mred[2][8];
    ushort8 loc[8];
    xf_tp2_unpack_sandwich_norm_to_reg_bf16(residual, sub_out, my_slot, post_w, pre_w, loc, sg_nred,
                                            m, H, sm, slice_bytes, sg, lane, post_eps, pre_eps);
    xf_reg_bf16_actq_s8_pass(loc, Suh0, Out0_s8, Sx0, sg_mred[0], m, H, sg, lane, (use_suh_mask >> 0) & 3, (use_h128_mask >> 0) & 1);
    xf_reg_bf16_actq_s8_pass(loc, Suh1, Out1_s8, Sx1, sg_mred[1], m, H, sg, lane, (use_suh_mask >> 2) & 3, (use_h128_mask >> 1) & 1);
}

// (A11) Fused TP2 INT8 Unpack+Add + Centered Sandwich Norm + 4-Way KroQ ActQ (Post-MLP -> Next-Layer Q/Gate/K/V).
//       Grid: (M, 1, 1), Local: (128, 1, 1). Requires H <= 8192 and H % 128 == 0.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_tp2_unpack_add_i8_post_pre_norm_actq4_s8(
    __global ushort       *__restrict residual,
    __global const ushort *__restrict sub_out,
    __global const uchar  *__restrict my_slot,
    __global const ushort *__restrict post_w,
    __global const ushort *__restrict pre_w,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global const ushort *__restrict Suh2,
    __global const ushort *__restrict Suh3,
    __global char         *__restrict Out0_s8,
    __global char         *__restrict Out1_s8,
    __global char         *__restrict Out2_s8,
    __global char         *__restrict Out3_s8,
    __global float        *__restrict Sx0,
    __global float        *__restrict Sx1,
    __global float        *__restrict Sx2,
    __global float        *__restrict Sx3,
    const int M, const int H, const int sm, const long slice_bytes,
    const float post_eps, const float pre_eps,
    const int use_suh_mask, const int use_h128_mask
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    __local float sg_nred[2][8];
    __local float sg_mred[4][8];
    ushort8 loc[8];
    xf_tp2_unpack_sandwich_norm_to_reg_bf16(residual, sub_out, my_slot, post_w, pre_w, loc, sg_nred,
                                            m, H, sm, slice_bytes, sg, lane, post_eps, pre_eps);
    xf_reg_bf16_actq_s8_pass(loc, Suh0, Out0_s8, Sx0, sg_mred[0], m, H, sg, lane, (use_suh_mask >> 0) & 3, (use_h128_mask >> 0) & 1);
    xf_reg_bf16_actq_s8_pass(loc, Suh1, Out1_s8, Sx1, sg_mred[1], m, H, sg, lane, (use_suh_mask >> 2) & 3, (use_h128_mask >> 1) & 1);
    xf_reg_bf16_actq_s8_pass(loc, Suh2, Out2_s8, Sx2, sg_mred[2], m, H, sg, lane, (use_suh_mask >> 4) & 3, (use_h128_mask >> 2) & 1);
    xf_reg_bf16_actq_s8_pass(loc, Suh3, Out3_s8, Sx3, sg_mred[3], m, H, sg, lane, (use_suh_mask >> 6) & 3, (use_h128_mask >> 3) & 1);
}

// ===========================================================================
// (B) ZERO-SLM XeTrellis-v4 -> VNNI L2-Strip Wq[n_cnt/16][K/32][8][16] uint32
//     (Exact same n_cnt * K bytes as row-major, 0 extra VRAM)
//
// Consumed directly by intel_sub_group_block_read8 in (C1) — contiguous 512 B
// burst writes in strip + contiguous 512 B burst reads in GEMM, 0 a0 indexing.
// Grid: (ceil(n_cnt / 128), ceil((K / 32) / XF_STRIP_BLK_PER_ITEM), 1), Local: (128, 1, 1).
// ===========================================================================
#ifndef XF_STRIP_BLK_PER_ITEM
#define XF_STRIP_BLK_PER_ITEM 1
#endif

// 4-bit cyclic left-rotate pull permutation: v_out[l] = v_in[((l & 7) << 1) | ((l >> 3) & 1)]
// 3 constant-distance xor-shuffles -> ZERO a0 indirect register addressing on Xe2.
inline uint xf_rotl4_lane(uint v, const int lane) {
    const uint p1 = sub_group_shuffle_xor(v, 3);
    v = (((lane ^ (lane >> 1)) & 1) != 0) ? p1 : v;
    const uint p2 = sub_group_shuffle_xor(v, 6);
    v = ((((lane >> 1) ^ (lane >> 2)) & 1) != 0) ? p2 : v;
    const uint p3 = sub_group_shuffle_xor(v, 12);
    v = ((((lane >> 2) ^ (lane >> 3)) & 1) != 0) ? p3 : v;
    return v;
}

#ifndef XEFITQ_PORTABLE_CPU
inline uint xf_shfl_prev_u32(const uint cur, const int lane) {
    const uint w15 = sub_group_broadcast(cur, 15u);
    const uint up  = sub_group_shuffle_up(cur, 1u);
    return select(up, w15, lane == 0);
}
#endif

inline int4 xf_quads_to_vnni_col(const uint c0_lo, const uint c0_hi,
                                 const uint c1_lo, const uint c1_hi,
                                 const int lane) {
    const int odd = lane & 1;
    const uint recv_lo = sub_group_shuffle_xor((odd == 0) ? c1_lo : c0_lo, 1);
    const uint recv_hi = sub_group_shuffle_xor((odd == 0) ? c1_hi : c0_hi, 1);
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

inline void xf_store_vnni_blk(__global uint *__restrict dst, const int4 b_lo, const int4 b_hi, const int lane) {
    const uint8 pk = as_uint8((int8)(b_lo, b_hi));
#ifdef XEFITQ_PORTABLE_CPU
    dst[0 * 16 + lane] = pk.s0; dst[1 * 16 + lane] = pk.s1;
    dst[2 * 16 + lane] = pk.s2; dst[3 * 16 + lane] = pk.s3;
    dst[4 * 16 + lane] = pk.s4; dst[5 * 16 + lane] = pk.s5;
    dst[6 * 16 + lane] = pk.s6; dst[7 * 16 + lane] = pk.s7;
#else
    (void)lane;
    intel_sub_group_block_write8(dst, pk);
#endif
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

// Used by exact FP16 strip_f16_generic.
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

// Pure-32-bit VNNI tile unpackers (0 ulong, 1x coalesced vload2, zero cross-boundary extracts)
#ifndef XEFITQ_PORTABLE_CPU
inline int4 xf_strip_unpack_k4_b16_raw(const uint2 raw, const int lane) {
    const uint p_le = xf_shfl_prev_u32(raw.y, lane);
    const uint m0 = (p_le & 0xFFFF0000u) | (raw.x & 0xFFFFu);
    const uint m1 = (raw.x & 0xFFFF0000u) | (raw.y & 0xFFFFu);
    const uint w0 = xf_load_be16(raw.x);
    const uint w1 = xf_load_be16(raw.y);
    const uint c0_lo = xf_v4_quad_s8_3600(
        (ushort)(m0 >> 12), (ushort)(m0 >>  8),
        (ushort)(m1 >> 12), (ushort)(m1 >>  8));
    const uint c0_hi = xf_v4_quad_s8_3600(
        (ushort)(m0 >>  4), (ushort)(w0 >> 16),
        (ushort)(m1 >>  4), (ushort)(w1 >> 16));
    const uint c1_lo = xf_v4_quad_s8_3600(
        (ushort)(w0 >> 12), (ushort)(w0 >>  8),
        (ushort)(w1 >> 12), (ushort)(w1 >>  8));
    const uint c1_hi = xf_v4_quad_s8_3600(
        (ushort)(w0 >>  4), (ushort)(w0),
        (ushort)(w1 >>  4), (ushort)(w1));
    return xf_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}
#endif

inline int4 xf_strip_unpack_k4_b16(__global const uint *__restrict tw, const int lane) {
#ifdef XEFITQ_PORTABLE_CPU
    const uint2 raw = (uint2)(tw[lane * 2 + 0], tw[lane * 2 + 1]);
    const uint p_le = tw[(lane * 2 - 1) & 31];
    const uint m0 = (p_le & 0xFFFF0000u) | (raw.x & 0xFFFFu);
    const uint m1 = (raw.x & 0xFFFF0000u) | (raw.y & 0xFFFFu);
    const uint w0 = xf_load_be16(raw.x);
    const uint w1 = xf_load_be16(raw.y);
    const uint c0_lo = xf_v4_quad_s8_3600(
        (ushort)(m0 >> 12), (ushort)(m0 >>  8),
        (ushort)(m1 >> 12), (ushort)(m1 >>  8));
    const uint c0_hi = xf_v4_quad_s8_3600(
        (ushort)(m0 >>  4), (ushort)(w0 >> 16),
        (ushort)(m1 >>  4), (ushort)(w1 >> 16));
    const uint c1_lo = xf_v4_quad_s8_3600(
        (ushort)(w0 >> 12), (ushort)(w0 >>  8),
        (ushort)(w1 >> 12), (ushort)(w1 >>  8));
    const uint c1_hi = xf_v4_quad_s8_3600(
        (ushort)(w0 >>  4), (ushort)(w0),
        (ushort)(w1 >>  4), (ushort)(w1));
    return xf_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
#else
    return xf_strip_unpack_k4_b16_raw(vload2((size_t)lane, tw), lane);
#endif
}

inline int4 xf_strip_unpack_k3_b16(__global const uint *__restrict tw32, const int lane) {
    const int odd    = lane & 1;
    const int p3_off = (lane >> 1) * 3 + odd;
#ifdef XEFITQ_PORTABLE_CPU
    const uint2 raw = (uint2)(tw32[p3_off], tw32[p3_off + 1]);
    const uint p_le = tw32[(lane == 0) ? 23 : ((lane >> 1) * 3 - 1)];
#else
    const uint2 raw = vload2(0, tw32 + p3_off);
    const uint p_le = xf_shfl_prev_u32(raw.y, lane);
#endif
    const uint rx  = xf_load_be16(raw.x);
    const uint ml  = (raw.x & 0xFFFF0000u) | (raw.y & 0xFFFFu);
    const uint hi  = (odd != 0) ? rx : ((p_le & 0xFFFF0000u) | (raw.x & 0xFFFFu));
    const uint mid = (odd != 0) ? ml : rx;
    const uint lo  = (odd != 0) ? xf_load_be16(raw.y) : ml;
    const uint c0_lo = xf_v4_quad_s8_3600(
        (ushort)(hi  >> 13), (ushort)(hi  >> 10),
        (ushort)(mid >>  5), (ushort)(mid >>  2));
    const uint c0_hi = xf_v4_quad_s8_3600(
        (ushort)(hi  >>  7), (ushort)(hi  >>  4),
        (ushort)(lo  >> 15), (ushort)(lo  >> 12));
    const uint c1_lo = xf_v4_quad_s8_3600(
        (ushort)(hi  >>  1), (ushort)(mid >> 14),
        (ushort)(lo  >>  9), (ushort)(lo  >>  6));
    const uint c1_hi = xf_v4_quad_s8_3600(
        (ushort)(mid >> 11), (ushort)(mid >>  8),
        (ushort)(lo  >>  3), (ushort)(lo));
    return xf_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xf_strip_unpack_k2_b16(__global const uint *__restrict tw, const int lane) {
    const uint w = xf_load_be16(tw[lane]);
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev = xf_load_be16(tw[(lane - 1) & 15]);
#else
    const uint prev = xf_shfl_prev_u32(w, lane);
#endif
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
    return xf_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xf_strip_unpack_k5_b16(__global const uint *__restrict tw32, const int lane) {
    const int odd = lane & 1;
    const int p5  = (lane >> 1) * 5 + (odd << 1);
    const uint w0 = tw32[p5 + 0];
    const uint w1 = tw32[p5 + 1];
    const uint w2 = tw32[p5 + 2];
    const uint u0 = (odd != 0) ? (w0 >> 16)     : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu) : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)     : (w1 & 0xFFFFu);
    const uint u3 = (odd != 0) ? (w2 & 0xFFFFu) : (w1 >> 16);
    const uint u4 = (odd != 0) ? (w2 >> 16)     : (w2 & 0xFFFFu);
#ifdef XEFITQ_PORTABLE_CPU
    const uint up = (uint)((__global const ushort *)tw32)[(lane == 0) ? 79 : (lane * 5 - 1)];
#else
    const uint up = xf_shfl_prev_u32(u4, lane);
#endif
    const uint r0 = (up << 16) | u0;
    const uint r1 = (u1 << 16) | u2;
    const uint r2 = (u3 << 16) | u4;
    const uint c0_lo = xf_v4_quad_s8_3600(
        (ushort)(r0 >> 11), (ushort)(r0 >> 6),
        (ushort)(r1 >>  3), (ushort)((r1 << 2) | (r2 >> 30)));
    const uint c0_hi = xf_v4_quad_s8_3600(
        (ushort)(r0 >>  1), (ushort)((r0 << 4) | (r1 >> 28)),
        (ushort)((r1 << 7) | (r2 >> 25)), (ushort)((r1 << 12) | (r2 >> 20)));
    const uint c1_lo = xf_v4_quad_s8_3600(
        (ushort)((r0 << 9) | (r1 >> 23)), (ushort)((r0 << 14) | (r1 >> 18)),
        (ushort)(r2 >> 15), (ushort)(r2 >> 10));
    const uint c1_hi = xf_v4_quad_s8_3600(
        (ushort)(r1 >> 13), (ushort)(r1 >> 8),
        (ushort)(r2 >>  5), (ushort)(r2 >> 0));
    return xf_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xf_strip_unpack_k4_b18(__global const uint *__restrict tw, const int lane) {
    const uint2 raw = vload2((size_t)lane, tw);
    const uint w0   = xf_load_be16(raw.x);
    const uint w1   = xf_load_be16(raw.y);
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev = xf_load_be16(tw[(lane * 2 - 1) & 31]);
#else
    const uint prev = xf_shfl_prev_u32(w1, lane);
#endif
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
    return xf_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (B1) Specialized K=4.0 (B=16, 32 uint32/tile, VNNI block_write8, 0 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_s8_zeroslm_k4(
    __global const uint *__restrict trel,   // [K/16, N_tot/16, 32] uint32 words
    __global char       *__restrict W_i8,   // VNNI Wq[n_cnt/16][K/32][8][16] uint32
    __global float      *__restrict W_sc,   // [n_cnt] optional FP32 scale (may be NULL if write_sc==0)
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const float w_scale,
    const int write_sc
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt_n   = (int)get_group_id(0) * 8 + sg;
    const int n0     = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int kb_tot = K >> 5;
    const int kb0    = (int)get_group_id(1) * XF_STRIP_BLK_PER_ITEM;
    const int g_nt_n = (n_begin >> 4) + nt_n;
    const long tw_step = (long)n_tiles_n_tot * 32L;
    __global uint *Wq = (__global uint *)W_i8 + (long)nt_n * kb_tot * 128L;
    __attribute__((opencl_unroll_hint(1)))
    for (int bi = 0; bi < XF_STRIP_BLK_PER_ITEM; ++bi) {
        const int kb = kb0 + bi;
        if (kb < kb_tot) {
            __global const uint *tw = trel + ((long)(kb * 2) * n_tiles_n_tot + g_nt_n) * 32L;
#ifndef XEFITQ_PORTABLE_CPU
            const uint2 raw_lo = vload2((size_t)lane, tw);
            const uint2 raw_hi = vload2((size_t)lane, tw + tw_step);
            const int4 b_lo = xf_strip_unpack_k4_b16_raw(raw_lo, lane);
            const int4 b_hi = xf_strip_unpack_k4_b16_raw(raw_hi, lane);
#else
            const int4 b_lo = xf_strip_unpack_k4_b16(tw, lane);
            const int4 b_hi = xf_strip_unpack_k4_b16(tw + tw_step, lane);
#endif
            xf_store_vnni_blk(Wq + (long)kb * 128L, b_lo, b_hi, lane);
        }
    }
    if (write_sc != 0 && kb0 == 0) W_sc[n0 + lane] = w_scale;
}

// (B2) Specialized K=3.0 (B=16, 24 uint32/tile, pure 32-bit, VNNI block_write8, 0 B SLM)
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
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt_n   = (int)get_group_id(0) * 8 + sg;
    const int n0     = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int kb_tot = K >> 5;
    const int kb0    = (int)get_group_id(1) * XF_STRIP_BLK_PER_ITEM;
    const int g_nt_n = (n_begin >> 4) + nt_n;
    const long tw_step = (long)n_tiles_n_tot * 24L;
    __global const uint *trel = (__global const uint *)tw16_all;
    __global uint *Wq = (__global uint *)W_i8 + (long)nt_n * kb_tot * 128L;
    __attribute__((opencl_unroll_hint(1)))
    for (int bi = 0; bi < XF_STRIP_BLK_PER_ITEM; ++bi) {
        const int kb = kb0 + bi;
        if (kb < kb_tot) {
            __global const uint *tw = trel + ((long)(kb * 2) * n_tiles_n_tot + g_nt_n) * 24L;
            const int4 b_lo = xf_strip_unpack_k3_b16(tw, lane);
            const int4 b_hi = xf_strip_unpack_k3_b16(tw + tw_step, lane);
            xf_store_vnni_blk(Wq + (long)kb * 128L, b_lo, b_hi, lane);
        }
    }
    if (write_sc != 0 && kb0 == 0) W_sc[n0 + lane] = w_scale;
}

// (B3) Specialized K=2.0 (B=16, 16 uint32/tile, pure 32-bit, VNNI block_write8, 0 B SLM)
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
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt_n   = (int)get_group_id(0) * 8 + sg;
    const int n0     = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int kb_tot = K >> 5;
    const int kb0    = (int)get_group_id(1) * XF_STRIP_BLK_PER_ITEM;
    const int g_nt_n = (n_begin >> 4) + nt_n;
    const long tw_step = (long)n_tiles_n_tot * 16L;
    __global uint *Wq = (__global uint *)W_i8 + (long)nt_n * kb_tot * 128L;
    __attribute__((opencl_unroll_hint(1)))
    for (int bi = 0; bi < XF_STRIP_BLK_PER_ITEM; ++bi) {
        const int kb = kb0 + bi;
        if (kb < kb_tot) {
            __global const uint *tw = trel + ((long)(kb * 2) * n_tiles_n_tot + g_nt_n) * 16L;
            const int4 b_lo = xf_strip_unpack_k2_b16(tw, lane);
            const int4 b_hi = xf_strip_unpack_k2_b16(tw + tw_step, lane);
            xf_store_vnni_blk(Wq + (long)kb * 128L, b_lo, b_hi, lane);
        }
    }
    if (write_sc != 0 && kb0 == 0) W_sc[n0 + lane] = w_scale;
}

// (B3b) Specialized K=5.0 (B=16, n16=80, 40 uint32/tile, pure 32-bit, VNNI block_write8, 0 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_s8_zeroslm_k5(
    __global const ushort *__restrict tw16_all, // [K/16, N_tot/16, 80] uint16 words
    __global char         *__restrict W_i8,
    __global float        *__restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const float w_scale,
    const int write_sc
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt_n   = (int)get_group_id(0) * 8 + sg;
    const int n0     = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int kb_tot = K >> 5;
    const int kb0    = (int)get_group_id(1) * XF_STRIP_BLK_PER_ITEM;
    const int g_nt_n = (n_begin >> 4) + nt_n;
    const long tw_step = (long)n_tiles_n_tot * 40L;
    __global const uint *trel = (__global const uint *)tw16_all;
    __global uint *Wq = (__global uint *)W_i8 + (long)nt_n * kb_tot * 128L;
    __attribute__((opencl_unroll_hint(1)))
    for (int bi = 0; bi < XF_STRIP_BLK_PER_ITEM; ++bi) {
        const int kb = kb0 + bi;
        if (kb < kb_tot) {
            __global const uint *tw = trel + ((long)(kb * 2) * n_tiles_n_tot + g_nt_n) * 40L;
            const int4 b_lo = xf_strip_unpack_k5_b16(tw, lane);
            const int4 b_hi = xf_strip_unpack_k5_b16(tw + tw_step, lane);
            xf_store_vnni_blk(Wq + (long)kb * 128L, b_lo, b_hi, lane);
        }
    }
    if (write_sc != 0 && kb0 == 0) W_sc[n0 + lane] = w_scale;
}

// Fast register-resident bitstream window helpers (0 per-weight global loads, 0 wrap branches).
inline uint xf_wrap_idx_once(const uint idx, const uint n) {
    return (idx >= n) ? (idx - n) : idx;
}

// (B3e) Compile-time specialized 1/8-bpw strip kernels (n16 in [40..82] even, B=16, 0 B SLM, 0 barriers).
//       Every Bresenham endpoint e00..e17 is a compile-time enum constant -> single literal shift/OR per state.
#define XF_SEL_W(HI, MI, LO, XL, W) (((W) == 0u) ? (HI) : (((W) == 1u) ? (MI) : (((W) == 2u) ? (LO) : (XL))))
#define XF_EXTR16_C(HI, MI, LO, XL, E) ( \
    (((E) & 31u) <= 16u) \
        ? (ushort)(XF_SEL_W(HI, MI, LO, XL, (E) >> 5) >> ((16u - ((E) & 31u)) & 31u)) \
        : (ushort)((XF_SEL_W(HI, MI, LO, XL, (E) >> 5) << ((((E) & 31u) - 16u) & 31u)) \
                 | (XF_SEL_W(HI, MI, LO, XL, ((E) >> 5) + 1u) >> ((48u - ((E) & 31u)) & 31u))) )

#define XF_STRIP_UNPACK_EVEN_C(TW, N32, U0, U1, U2, U3, BOFF, RSH, NZM, KA, M16, LANE, OUT_V) { \
    const uint _a0 = xf_load_be16((TW)[U0]); \
    const uint _a1 = xf_load_be16((TW)[U1]); \
    const uint _a2 = xf_load_be16((TW)[U2]); \
    const uint _a3 = ((N32) > 24u) ? xf_load_be16((TW)[U3]) : 0u; \
    const uint _hi = (_a0 << (BOFF)) | ((_a1 >> (RSH)) & (NZM)); \
    const uint _mi = (_a1 << (BOFF)) | ((_a2 >> (RSH)) & (NZM)); \
    const uint _lo = ((N32) > 24u) ? ((_a2 << (BOFF)) | ((_a3 >> (RSH)) & (NZM))) : 0u; \
    const uint _xl = ((N32) > 40u) ? (_a3 << (BOFF)) : 0u; \
    enum { \
        _e00 = (KA) + (((M16) >>  0) & 1u),        _e01 = _e00 + (KA) + (((M16) >>  1) & 1u), \
        _e02 = _e01 + (KA) + (((M16) >>  2) & 1u), _e03 = _e02 + (KA) + (((M16) >>  3) & 1u), \
        _e04 = _e03 + (KA) + (((M16) >>  4) & 1u), _e05 = _e04 + (KA) + (((M16) >>  5) & 1u), \
        _e06 = _e05 + (KA) + (((M16) >>  6) & 1u), _e07 = _e06 + (KA) + (((M16) >>  7) & 1u), \
        _e10 = _e07 + (KA) + (((M16) >>  8) & 1u), _e11 = _e10 + (KA) + (((M16) >>  9) & 1u), \
        _e12 = _e11 + (KA) + (((M16) >> 10) & 1u), _e13 = _e12 + (KA) + (((M16) >> 11) & 1u), \
        _e14 = _e13 + (KA) + (((M16) >> 12) & 1u), _e15 = _e14 + (KA) + (((M16) >> 13) & 1u), \
        _e16 = _e15 + (KA) + (((M16) >> 14) & 1u), _e17 = _e16 + (KA) + (((M16) >> 15) & 1u) \
    }; \
    const uint _c0_lo = xf_v4_quad_s8_3600( \
        XF_EXTR16_C(_hi, _mi, _lo, _xl, _e00), XF_EXTR16_C(_hi, _mi, _lo, _xl, _e01), \
        XF_EXTR16_C(_hi, _mi, _lo, _xl, _e10), XF_EXTR16_C(_hi, _mi, _lo, _xl, _e11)); \
    const uint _c0_hi = xf_v4_quad_s8_3600( \
        XF_EXTR16_C(_hi, _mi, _lo, _xl, _e02), XF_EXTR16_C(_hi, _mi, _lo, _xl, _e03), \
        XF_EXTR16_C(_hi, _mi, _lo, _xl, _e12), XF_EXTR16_C(_hi, _mi, _lo, _xl, _e13)); \
    const uint _c1_lo = xf_v4_quad_s8_3600( \
        XF_EXTR16_C(_hi, _mi, _lo, _xl, _e04), XF_EXTR16_C(_hi, _mi, _lo, _xl, _e05), \
        XF_EXTR16_C(_hi, _mi, _lo, _xl, _e14), XF_EXTR16_C(_hi, _mi, _lo, _xl, _e15)); \
    const uint _c1_hi = xf_v4_quad_s8_3600( \
        XF_EXTR16_C(_hi, _mi, _lo, _xl, _e06), XF_EXTR16_C(_hi, _mi, _lo, _xl, _e07), \
        XF_EXTR16_C(_hi, _mi, _lo, _xl, _e16), XF_EXTR16_C(_hi, _mi, _lo, _xl, _e17)); \
    (OUT_V) = xf_quads_to_vnni_col(_c0_lo, _c0_hi, _c1_lo, _c1_hi, (LANE)); \
}

#define XF_DEFINE_STRIP_EVEN_CONST(KNAME, N_U16, KA, M16) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1))) \
__kernel void KNAME( \
    __global const ushort *__restrict tw16_all, \
    __global char         *__restrict W_i8, \
    __global float        *__restrict W_sc, \
    const int n_begin, const int n_cnt, const int K, \
    const int n_tiles_n_tot, const float w_scale, const int write_sc \
) { \
    const int sg     = (int)get_sub_group_id(); \
    const int lane   = (int)get_sub_group_local_id(); \
    const int nt_n   = (int)get_group_id(0) * 8 + sg; \
    const int n0     = nt_n << 4; \
    if (n0 >= n_cnt) return; \
    const int kb_tot = K >> 5; \
    const int kb0    = (int)get_group_id(1) * XF_STRIP_BLK_PER_ITEM; \
    const int g_nt_n = (n_begin >> 4) + nt_n; \
    const uint n32   = (uint)((N_U16) >> 1); \
    const uint end_b = (uint)lane * (uint)(N_U16); \
    const uint sb    = (end_b < 16u) ? ((uint)((N_U16) << 4) + end_b - 16u) : (end_b - 16u); \
    const uint u0_i  = sb >> 5; \
    const uint u1_i  = xf_wrap_idx_once(u0_i + 1u, n32); \
    const uint u2_i  = xf_wrap_idx_once(u1_i + 1u, n32); \
    const uint u3_i  = xf_wrap_idx_once(u2_i + 1u, n32); \
    const uint boff  = sb & 31u; \
    const uint rsh   = (32u - boff) & 31u; \
    const uint nz_m  = (uint)(-(int)(boff != 0u)); \
    const long tw_step = (long)n_tiles_n_tot * (long)n32; \
    __global const uint *trel = (__global const uint *)tw16_all; \
    __global uint *Wq = (__global uint *)W_i8 + (long)nt_n * kb_tot * 128L; \
    __attribute__((opencl_unroll_hint(1))) \
    for (int bi = 0; bi < XF_STRIP_BLK_PER_ITEM; ++bi) { \
        const int kb = kb0 + bi; \
        if (kb < kb_tot) { \
            __global const uint *tw = trel + ((long)(kb * 2) * n_tiles_n_tot + g_nt_n) * (long)n32; \
            int4 b_lo, b_hi; \
            XF_STRIP_UNPACK_EVEN_C(tw,           n32, u0_i, u1_i, u2_i, u3_i, boff, rsh, nz_m, (KA), (M16), lane, b_lo); \
            XF_STRIP_UNPACK_EVEN_C(tw + tw_step, n32, u0_i, u1_i, u2_i, u3_i, boff, rsh, nz_m, (KA), (M16), lane, b_hi); \
            xf_store_vnni_blk(Wq + (long)kb * 128L, b_lo, b_hi, lane); \
        } \
    } \
    if (write_sc != 0 && kb0 == 0) W_sc[n0 + lane] = w_scale; \
}

XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k2p5,   40u, 2u, 0xAAAAu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k2p625, 42u, 2u, 0xDADAu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k2p75,  44u, 2u, 0xEEEEu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k2p875, 46u, 2u, 0xFEFEu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k3p125, 50u, 3u, 0x8080u)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k3p25,  52u, 3u, 0x8888u)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k3p375, 54u, 3u, 0xA4A4u)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k3p5,   56u, 3u, 0xAAAAu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k3p625, 58u, 3u, 0xDADAu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k3p75,  60u, 3u, 0xEEEEu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k3p875, 62u, 3u, 0xFEFEu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k4p125, 66u, 4u, 0x8080u)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k4p25,  68u, 4u, 0x8888u)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k4p375, 70u, 4u, 0xA4A4u)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k4p5,   72u, 4u, 0xAAAAu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k4p625, 74u, 4u, 0xDADAu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k4p75,  76u, 4u, 0xEEEEu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k4p875, 78u, 4u, 0xFEFEu)
XF_DEFINE_STRIP_EVEN_CONST(xefitq_v4_strip_s8_zeroslm_k5p125, 82u, 5u, 0x8080u)

#undef XF_DEFINE_STRIP_EVEN_CONST
#undef XF_STRIP_UNPACK_EVEN_C
#undef XF_EXTR16_C
#undef XF_SEL_W

inline uint xf_load_u16_pair_wrap(__global const ushort *__restrict tw, const uint n16, const uint idx) {
    const uint i0 = xf_wrap_idx_once(idx, n16);
    const uint i1 = xf_wrap_idx_once(i0 + 1u, n16);
    return ((uint)tw[i0] << 16) | (uint)tw[i1];
}

// Compute 16 wave-uniform cumulative step endpoints from (ka, m16).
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

// Branchless pure-32-bit state extractors (0 ulong, 0 branches, 0 serial chain).
inline ushort xf_extr16_2w_bl(const uint hi, const uint mi, const uint e) {
    const uint w  = e >> 5;
    const uint b  = e & 31u;
    const uint r  = (32u - b) & 31u;
    const uint nz = (uint)(-(int)(b != 0u));
    const uint a  = (w == 0u) ? hi : mi;
    const uint an = (w == 0u) ? mi : 0u;
    return (ushort)(((a << b) | ((an >> r) & nz)) >> 16);
}

inline ushort xf_extr16_4w_bl(const uint hi, const uint mi, const uint lo, const uint xlo, const uint e) {
    const uint w  = e >> 5;
    const uint b  = e & 31u;
    const uint r  = (32u - b) & 31u;
    const uint nz = (uint)(-(int)(b != 0u));
    const uint a  = (w == 0u) ? hi : ((w == 1u) ? mi : ((w == 2u) ? lo : xlo));
    const uint an = (w == 0u) ? mi : ((w == 1u) ? lo : xlo);
    return (ushort)(((a << b) | ((an >> r) & nz)) >> 16);
}

inline int4 xf_strip_unpack_even_le48_vnni(
    __global const uint *__restrict tw,
    const uint u0_i, const uint u1_i, const uint u2_i,
    const uint boff, const uint rsh, const uint nz_mask,
    const uint e00, const uint e01, const uint e02, const uint e03,
    const uint e04, const uint e05, const uint e06, const uint e07,
    const uint e10, const uint e11, const uint e12, const uint e13,
    const uint e14, const uint e15, const uint e16, const uint e17,
    const int lane
) {
    const uint a0 = xf_load_be16(tw[u0_i]);
    const uint a1 = xf_load_be16(tw[u1_i]);
    const uint a2 = xf_load_be16(tw[u2_i]);
    const uint hi = (a0 << boff) | ((a1 >> rsh) & nz_mask);
    const uint mi = (a1 << boff) | ((a2 >> rsh) & nz_mask);
    const uint c0_lo = xf_v4_quad_s8_3600(
        (ushort)(hi >> (16u - e00)), (ushort)(hi >> (16u - e01)),
        xf_extr16_2w_bl(hi, mi, e10), xf_extr16_2w_bl(hi, mi, e11));
    const uint c0_hi = xf_v4_quad_s8_3600(
        (ushort)(hi >> (16u - e02)), (ushort)(hi >> (16u - e03)),
        xf_extr16_2w_bl(hi, mi, e12), xf_extr16_2w_bl(hi, mi, e13));
    const uint c1_lo = xf_v4_quad_s8_3600(
        (ushort)(hi >> (16u - e04)), xf_extr16_2w_bl(hi, mi, e05),
        xf_extr16_2w_bl(hi, mi, e14), xf_extr16_2w_bl(hi, mi, e15));
    const uint c1_hi = xf_v4_quad_s8_3600(
        xf_extr16_2w_bl(hi, mi, e06), xf_extr16_2w_bl(hi, mi, e07),
        xf_extr16_2w_bl(hi, mi, e16), xf_extr16_2w_bl(hi, mi, e17));
    return xf_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xf_strip_unpack_even_gt48_vnni(
    __global const uint *__restrict tw,
    const uint n32,
    const uint u0_i, const uint u1_i, const uint u2_i, const uint u3_i, const uint u4_i,
    const uint boff, const uint rsh, const uint nz_mask,
    const uint e00, const uint e01, const uint e02, const uint e03,
    const uint e04, const uint e05, const uint e06, const uint e07,
    const uint e10, const uint e11, const uint e12, const uint e13,
    const uint e14, const uint e15, const uint e16, const uint e17,
    const int lane
) {
    const uint a0 = xf_load_be16(tw[u0_i]);
    const uint a1 = xf_load_be16(tw[u1_i]);
    const uint a2 = xf_load_be16(tw[u2_i]);
    const uint a3 = xf_load_be16(tw[u3_i]);
    const uint a4 = (n32 > 40u) ? xf_load_be16(tw[u4_i]) : 0u;
    const uint hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask);
    const uint mi  = (a1 << boff) | ((a2 >> rsh) & nz_mask);
    const uint lo  = (a2 << boff) | ((a3 >> rsh) & nz_mask);
    const uint xlo = (n32 > 40u) ? ((a3 << boff) | ((a4 >> rsh) & nz_mask)) : 0u;
    const uint c0_lo = xf_v4_quad_s8_3600(
        (ushort)(hi >> (16u - e00)), (ushort)(hi >> (16u - e01)),
        xf_extr16_4w_bl(hi, mi, lo, xlo, e10), xf_extr16_4w_bl(hi, mi, lo, xlo, e11));
    const uint c0_hi = xf_v4_quad_s8_3600(
        (ushort)(((hi << e02) | (mi >> (32u - e02))) >> 16), (ushort)(((hi << e03) | (mi >> (32u - e03))) >> 16),
        xf_extr16_4w_bl(hi, mi, lo, xlo, e12), xf_extr16_4w_bl(hi, mi, lo, xlo, e13));
    const uint c1_lo = xf_v4_quad_s8_3600(
        (ushort)(((hi << e04) | (mi >> (32u - e04))) >> 16), xf_extr16_4w_bl(hi, mi, lo, xlo, e05),
        xf_extr16_4w_bl(hi, mi, lo, xlo, e14), xf_extr16_4w_bl(hi, mi, lo, xlo, e15));
    const uint c1_hi = xf_v4_quad_s8_3600(
        xf_extr16_4w_bl(hi, mi, lo, xlo, e06), xf_extr16_4w_bl(hi, mi, lo, xlo, e07),
        xf_extr16_4w_bl(hi, mi, lo, xlo, e16), xf_extr16_4w_bl(hi, mi, lo, xlo, e17));
    return xf_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (B4a) Fast EVEN 1/8-bpw rungs n16 in [24..48] (0 B SLM, 0 barriers, branchless 32-bit extract)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_s8_zeroslm_even_le48(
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
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt_n   = (int)get_group_id(0) * 8 + sg;
    const int n0     = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int kb_tot = K >> 5;
    const int kb0    = (int)get_group_id(1) * XF_STRIP_BLK_PER_ITEM;
    const int g_nt_n = (n_begin >> 4) + nt_n;

    const uint m16        = (frac_mask16 == 1u) ? 0xAAAAu : (frac_mask16 & 0xFFFFu);
    const uint n_u16      = (uint)(16 * ka) + popcount(m16);
    const uint n32        = n_u16 >> 1;
    const uint total_bits = n_u16 << 4;
    const uint end_b      = (uint)lane * n_u16;
    const uint sb         = (end_b < 16u) ? (total_bits + end_b - 16u) : (end_b - 16u);
    const uint u0_i       = sb >> 5;
    const uint u1_i       = xf_wrap_idx_once(u0_i + 1u, n32);
    const uint u2_i       = xf_wrap_idx_once(u1_i + 1u, n32);
    const uint boff       = sb & 31u;
    const uint rsh        = (32u - boff) & 31u;
    const uint nz_mask    = (uint)(-(int)(boff != 0u));
    const long tw_step    = (long)n_tiles_n_tot * (long)n32;
    __global const uint *trel = (__global const uint *)tw16_all;
    __global uint *Wq = (__global uint *)W_i8 + (long)nt_n * kb_tot * 128L;
    XF_COMPUTE_E16(ka, m16);
    __attribute__((opencl_unroll_hint(1)))
    for (int bi = 0; bi < XF_STRIP_BLK_PER_ITEM; ++bi) {
        const int kb = kb0 + bi;
        if (kb < kb_tot) {
            __global const uint *tw = trel + ((long)(kb * 2) * n_tiles_n_tot + g_nt_n) * (long)n32;
            const int4 b_lo = xf_strip_unpack_even_le48_vnni(
                tw, u0_i, u1_i, u2_i, boff, rsh, nz_mask,
                e00, e01, e02, e03, e04, e05, e06, e07, e10, e11, e12, e13, e14, e15, e16, e17, lane);
            const int4 b_hi = xf_strip_unpack_even_le48_vnni(
                tw + tw_step, u0_i, u1_i, u2_i, boff, rsh, nz_mask,
                e00, e01, e02, e03, e04, e05, e06, e07, e10, e11, e12, e13, e14, e15, e16, e17, lane);
            xf_store_vnni_blk(Wq + (long)kb * 128L, b_lo, b_hi, lane);
        }
    }
    if (write_sc != 0 && kb0 == 0) W_sc[n0 + lane] = w_scale;
}

// (B4b) Fast EVEN 1/8-bpw rungs n16 in [50..96] (0 B SLM, 0 barriers, branchless 32-bit extract)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_s8_zeroslm_even_gt48(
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
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt_n   = (int)get_group_id(0) * 8 + sg;
    const int n0     = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int kb_tot = K >> 5;
    const int kb0    = (int)get_group_id(1) * XF_STRIP_BLK_PER_ITEM;
    const int g_nt_n = (n_begin >> 4) + nt_n;

    const uint m16        = (frac_mask16 == 1u) ? 0xAAAAu : (frac_mask16 & 0xFFFFu);
    const uint n_u16      = (uint)(16 * ka) + popcount(m16);
    const uint n32        = n_u16 >> 1;
    const uint total_bits = n_u16 << 4;
    const uint end_b      = (uint)lane * n_u16;
    const uint sb         = (end_b < 16u) ? (total_bits + end_b - 16u) : (end_b - 16u);
    const uint u0_i       = sb >> 5;
    const uint u1_i       = xf_wrap_idx_once(u0_i + 1u, n32);
    const uint u2_i       = xf_wrap_idx_once(u1_i + 1u, n32);
    const uint u3_i       = xf_wrap_idx_once(u2_i + 1u, n32);
    const uint u4_i       = xf_wrap_idx_once(u3_i + 1u, n32);
    const uint boff       = sb & 31u;
    const uint rsh        = (32u - boff) & 31u;
    const uint nz_mask    = (uint)(-(int)(boff != 0u));
    const long tw_step    = (long)n_tiles_n_tot * (long)n32;
    __global const uint *trel = (__global const uint *)tw16_all;
    __global uint *Wq = (__global uint *)W_i8 + (long)nt_n * kb_tot * 128L;
    XF_COMPUTE_E16(ka, m16);
    __attribute__((opencl_unroll_hint(1)))
    for (int bi = 0; bi < XF_STRIP_BLK_PER_ITEM; ++bi) {
        const int kb = kb0 + bi;
        if (kb < kb_tot) {
            __global const uint *tw = trel + ((long)(kb * 2) * n_tiles_n_tot + g_nt_n) * (long)n32;
            const int4 b_lo = xf_strip_unpack_even_gt48_vnni(
                tw, n32, u0_i, u1_i, u2_i, u3_i, u4_i, boff, rsh, nz_mask,
                e00, e01, e02, e03, e04, e05, e06, e07, e10, e11, e12, e13, e14, e15, e16, e17, lane);
            const int4 b_hi = xf_strip_unpack_even_gt48_vnni(
                tw + tw_step, n32, u0_i, u1_i, u2_i, u3_i, u4_i, boff, rsh, nz_mask,
                e00, e01, e02, e03, e04, e05, e06, e07, e10, e11, e12, e13, e14, e15, e16, e17, lane);
            xf_store_vnni_blk(Wq + (long)kb * 128L, b_lo, b_hi, lane);
        }
    }
    if (write_sc != 0 && kb0 == 0) W_sc[n0 + lane] = w_scale;
}

// Loads 3 or 4 aligned 32-bit MSB-first bitstream words starting at bit offset `sb` into (hi, mid, lo, xlo).
// Used by generic (odd 1/16-bpw), b18_generic, and strip_f16_generic.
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

// (B4) Generic ALL 1/8 & 1/16 bpw Bresenham rungs (n16 in [24, 96], B=16, VNNI block_write8, 0 B SLM)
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
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt_n   = (int)get_group_id(0) * 8 + sg;
    const int n0     = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int kb_tot = K >> 5;
    const int kb0    = (int)get_group_id(1) * XF_STRIP_BLK_PER_ITEM;
    const int g_nt_n = (n_begin >> 4) + nt_n;

    const uint m16        = (frac_mask16 == 1u) ? 0xAAAAu : (frac_mask16 & 0xFFFFu);
    const uint n_u16      = (uint)(16 * ka) + popcount(m16);
    const uint total_bits = n_u16 << 4;
    const uint end_b      = (uint)lane * n_u16;
    const uint sb         = (end_b < 16u) ? (total_bits + end_b - 16u) : (end_b - 16u);
    const int need_words  = (n_u16 <= 48u) ? 2 : ((n_u16 <= 80u) ? 3 : 4);
    const long tw_step    = (long)n_tiles_n_tot * (long)n_u16;
    __global uint *Wq = (__global uint *)W_i8 + (long)nt_n * kb_tot * 128L;
    XF_COMPUTE_E16(ka, m16);
    __attribute__((opencl_unroll_hint(1)))
    for (int bi = 0; bi < XF_STRIP_BLK_PER_ITEM; ++bi) {
        const int kb = kb0 + bi;
        if (kb < kb_tot) {
            __global const ushort *tw0 = tw16_all + ((long)(kb * 2) * n_tiles_n_tot + g_nt_n) * (long)n_u16;
            uint hi, mid, lo, xlo;
            ushort s[16];
            xf_load_bitwin(tw0, n_u16, sb, need_words, &hi, &mid, &lo, &xlo);
            xf_extract16_b16_from_win(n_u16, hi, mid, lo, xlo,
                                      e00, e01, e02, e03, e04, e05, e06, e07,
                                      e10, e11, e12, e13, e14, e15, e16, e17, s);
            const int4 b_lo = xf_quads_to_vnni_col(
                xf_v4_quad_s8_3600(s[0], s[1], s[ 8], s[ 9]),
                xf_v4_quad_s8_3600(s[2], s[3], s[10], s[11]),
                xf_v4_quad_s8_3600(s[4], s[5], s[12], s[13]),
                xf_v4_quad_s8_3600(s[6], s[7], s[14], s[15]), lane);
            xf_load_bitwin(tw0 + tw_step, n_u16, sb, need_words, &hi, &mid, &lo, &xlo);
            xf_extract16_b16_from_win(n_u16, hi, mid, lo, xlo,
                                      e00, e01, e02, e03, e04, e05, e06, e07,
                                      e10, e11, e12, e13, e14, e15, e16, e17, s);
            const int4 b_hi = xf_quads_to_vnni_col(
                xf_v4_quad_s8_3600(s[0], s[1], s[ 8], s[ 9]),
                xf_v4_quad_s8_3600(s[2], s[3], s[10], s[11]),
                xf_v4_quad_s8_3600(s[4], s[5], s[12], s[13]),
                xf_v4_quad_s8_3600(s[6], s[7], s[14], s[15]), lane);
            xf_store_vnni_blk(Wq + (long)kb * 128L, b_lo, b_hi, lane);
        }
    }
    if (write_sc != 0 && kb0 == 0) W_sc[n0 + lane] = w_scale;
}

// (B5) Specialized B=18 K=4.0 (VNNI block_write8, 0 B SLM)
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
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt_n   = (int)get_group_id(0) * 8 + sg;
    const int n0     = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int kb_tot = K >> 5;
    const int kb0    = (int)get_group_id(1) * XF_STRIP_BLK_PER_ITEM;
    const int g_nt_n = (n_begin >> 4) + nt_n;
    const long tw_step = (long)n_tiles_n_tot * 32L;
    __global uint *Wq = (__global uint *)W_i8 + (long)nt_n * kb_tot * 128L;
    __attribute__((opencl_unroll_hint(1)))
    for (int bi = 0; bi < XF_STRIP_BLK_PER_ITEM; ++bi) {
        const int kb = kb0 + bi;
        if (kb < kb_tot) {
            __global const uint *tw = trel + ((long)(kb * 2) * n_tiles_n_tot + g_nt_n) * 32L;
            const int4 b_lo = xf_strip_unpack_k4_b18(tw, lane);
            const int4 b_hi = xf_strip_unpack_k4_b18(tw + tw_step, lane);
            xf_store_vnni_blk(Wq + (long)kb * 128L, b_lo, b_hi, lane);
        }
    }
    if (write_sc != 0 && kb0 == 0) W_sc[n0 + lane] = w_scale;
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

// (B6) Generic ALL 1/8 & 1/16 bpw Bresenham rungs for B=18 (VNNI block_write8, 0 B SLM)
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
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nt_n   = (int)get_group_id(0) * 8 + sg;
    const int n0     = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int kb_tot = K >> 5;
    const int kb0    = (int)get_group_id(1) * XF_STRIP_BLK_PER_ITEM;
    const int g_nt_n = (n_begin >> 4) + nt_n;

    const uint m16        = (frac_mask16 == 1u) ? 0xAAAAu : (frac_mask16 & 0xFFFFu);
    const uint n_u16      = (uint)(16 * ka) + popcount(m16);
    const uint total_bits = n_u16 << 4;
    const uint end_b      = (uint)lane * n_u16;
    const uint sb         = (end_b < 18u) ? (total_bits + end_b - 18u) : (end_b - 18u);
    const int need_words  = (n_u16 <= 46u) ? 2 : ((n_u16 <= 78u) ? 3 : 4);
    const long tw_step    = (long)n_tiles_n_tot * (long)n_u16;
    __global uint *Wq = (__global uint *)W_i8 + (long)nt_n * kb_tot * 128L;
    XF_COMPUTE_E16(ka, m16);
    __attribute__((opencl_unroll_hint(1)))
    for (int bi = 0; bi < XF_STRIP_BLK_PER_ITEM; ++bi) {
        const int kb = kb0 + bi;
        if (kb < kb_tot) {
            __global const ushort *tw0 = tw16_all + ((long)(kb * 2) * n_tiles_n_tot + g_nt_n) * (long)n_u16;
            uint hi, mid, lo, xlo;
            uint s[16];
            xf_load_bitwin(tw0, n_u16, sb, need_words, &hi, &mid, &lo, &xlo);
            xf_extract16_b18_from_win(n_u16, hi, mid, lo, xlo,
                                      e00, e01, e02, e03, e04, e05, e06, e07,
                                      e10, e11, e12, e13, e14, e15, e16, e17, s);
            const int4 b_lo = xf_quads_to_vnni_col(
                xf_v4_quad_s8_b18_3600(s[0], s[1], s[ 8], s[ 9]),
                xf_v4_quad_s8_b18_3600(s[2], s[3], s[10], s[11]),
                xf_v4_quad_s8_b18_3600(s[4], s[5], s[12], s[13]),
                xf_v4_quad_s8_b18_3600(s[6], s[7], s[14], s[15]), lane);
            xf_load_bitwin(tw0 + tw_step, n_u16, sb, need_words, &hi, &mid, &lo, &xlo);
            xf_extract16_b18_from_win(n_u16, hi, mid, lo, xlo,
                                      e00, e01, e02, e03, e04, e05, e06, e07,
                                      e10, e11, e12, e13, e14, e15, e16, e17, s);
            const int4 b_hi = xf_quads_to_vnni_col(
                xf_v4_quad_s8_b18_3600(s[0], s[1], s[ 8], s[ 9]),
                xf_v4_quad_s8_b18_3600(s[2], s[3], s[10], s[11]),
                xf_v4_quad_s8_b18_3600(s[4], s[5], s[12], s[13]),
                xf_v4_quad_s8_b18_3600(s[6], s[7], s[14], s[15]), lane);
            xf_store_vnni_blk(Wq + (long)kb * 128L, b_lo, b_hi, lane);
        }
    }
    if (write_sc != 0 && kb0 == 0) W_sc[n0 + lane] = w_scale;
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
        const uint end_b = (uint)lane * n_u16;
        const uint sb = (end_b < 18u) ? (total_bits + end_b - 18u) : (end_b - 18u);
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
        const uint end_b = (uint)lane * n_u16;
        const uint sb = (end_b < 16u) ? (total_bits + end_b - 16u) : (end_b - 16u);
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

// ===========================================================================
// (B8) VNNI Exact-FP16 Horner cubic02 L2-Strip Wq[n_cnt/16][K/16][8][16] u32
//      Exact same n_cnt * K * 2 bytes as row-major W_f16, 0 extra VRAM, contiguous
//      512 B block_write8 stores -> consumed by contiguous block_read8 in (C2b/C2c).
//      Grid: (ceil(n_cnt / 128), K / 32, 1), Local: (128, 1, 1). Requires K % 32 == 0.
// ===========================================================================
inline uint xf_v4_pair_f16_b16_u32(const ushort s0, const ushort s1) {
    return xf_v4_pair_f16_u32(xf_bsum_b16_6400(s0), xf_bsum_b16_6400(s1));
}

inline void xf_emit_tile_vnni_f16(
    const uint2 c0_lo, const uint2 c0_hi,
    const uint2 c1_lo, const uint2 c1_hi,
    __global uint *__restrict dst,
    const int lane
) {
    const int odd = lane & 1;
    const uint r_lo0 = sub_group_shuffle_xor((odd == 0) ? c1_lo.x : c0_lo.x, 1);
    const uint r_lo1 = sub_group_shuffle_xor((odd == 0) ? c1_lo.y : c0_lo.y, 1);
    const uint r_hi0 = sub_group_shuffle_xor((odd == 0) ? c1_hi.x : c0_hi.x, 1);
    const uint r_hi1 = sub_group_shuffle_xor((odd == 0) ? c1_hi.y : c0_hi.y, 1);
    const uint q0x = (odd == 0) ? c0_lo.x : r_lo0;   // k = 0..1
    const uint q0y = (odd == 0) ? c0_lo.y : r_lo1;   // k = 2..3
    const uint q1x = (odd == 0) ? r_lo0   : c1_lo.x; // k = 4..5
    const uint q1y = (odd == 0) ? r_lo1   : c1_lo.y; // k = 6..7
    const uint q2x = (odd == 0) ? c0_hi.x : r_hi0;   // k = 8..9
    const uint q2y = (odd == 0) ? c0_hi.y : r_hi1;   // k = 10..11
    const uint q3x = (odd == 0) ? r_hi0   : c1_hi.x; // k = 12..13
    const uint q3y = (odd == 0) ? r_hi1   : c1_hi.y; // k = 14..15
    const uint8 pk = (uint8)(
        xf_rotl4_lane(q0x, lane), xf_rotl4_lane(q0y, lane),
        xf_rotl4_lane(q1x, lane), xf_rotl4_lane(q1y, lane),
        xf_rotl4_lane(q2x, lane), xf_rotl4_lane(q2y, lane),
        xf_rotl4_lane(q3x, lane), xf_rotl4_lane(q3y, lane)
    );
#ifdef XEFITQ_PORTABLE_CPU
    dst[0 * 16 + lane] = pk.s0; dst[1 * 16 + lane] = pk.s1;
    dst[2 * 16 + lane] = pk.s2; dst[3 * 16 + lane] = pk.s3;
    dst[4 * 16 + lane] = pk.s4; dst[5 * 16 + lane] = pk.s5;
    dst[6 * 16 + lane] = pk.s6; dst[7 * 16 + lane] = pk.s7;
#else
    intel_sub_group_block_write8(dst, pk);
#endif
}

inline void xf_strip_f16_vnni_unpack_k5(
    __global const uint *__restrict tw32,
    __global uint *__restrict dst,
    const int lane
) {
    const int odd = lane & 1;
    const int p5  = (lane >> 1) * 5 + (odd << 1);
    const uint w0 = tw32[p5 + 0];
    const uint w1 = tw32[p5 + 1];
    const uint w2 = tw32[p5 + 2];
    const uint u0 = (odd != 0) ? (w0 >> 16)     : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu) : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)     : (w1 & 0xFFFFu);
    const uint u3 = (odd != 0) ? (w2 & 0xFFFFu) : (w1 >> 16);
    const uint u4 = (odd != 0) ? (w2 >> 16)     : (w2 & 0xFFFFu);
#ifdef XEFITQ_PORTABLE_CPU
    const uint up = (uint)((__global const ushort *)tw32)[(lane == 0) ? 79 : (lane * 5 - 1)];
#else
    const uint up = xf_shfl_prev_u32(u4, lane);
#endif
    const uint r0 = (up << 16) | u0;
    const uint r1 = (u1 << 16) | u2;
    const uint r2 = (u3 << 16) | u4;
    const uint2 c0_lo = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(r0 >> 11), (ushort)(r0 >> 6)),
        xf_v4_pair_f16_b16_u32((ushort)(r1 >>  3), (ushort)((r1 << 2) | (r2 >> 30))));
    const uint2 c0_hi = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(r0 >>  1), (ushort)((r0 << 4) | (r1 >> 28))),
        xf_v4_pair_f16_b16_u32((ushort)((r1 << 7) | (r2 >> 25)), (ushort)((r1 << 12) | (r2 >> 20))));
    const uint2 c1_lo = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)((r0 << 9) | (r1 >> 23)), (ushort)((r0 << 14) | (r1 >> 18))),
        xf_v4_pair_f16_b16_u32((ushort)(r2 >> 15), (ushort)(r2 >> 10)));
    const uint2 c1_hi = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(r1 >> 13), (ushort)(r1 >>  8)),
        xf_v4_pair_f16_b16_u32((ushort)(r2 >>  5), (ushort)(r2)));
    xf_emit_tile_vnni_f16(c0_lo, c0_hi, c1_lo, c1_hi, dst, lane);
}

inline void xf_strip_f16_vnni_unpack_k5p5(
    __global const uint *__restrict tw32,
    const uint u0, const uint u1, const uint u2, const uint u3,
    const uint boff, const uint rsh, const uint nz,
    __global uint *__restrict dst,
    const int lane
) {
    const uint a0 = xf_load_be16(tw32[u0]);
    const uint a1 = xf_load_be16(tw32[u1]);
    const uint a2 = xf_load_be16(tw32[u2]);
    const uint a3 = xf_load_be16(tw32[u3]);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
#ifdef XEFITQ_PORTABLE_CPU
    const uint pl = (uint)((lane + 15) & 15);
    const uint psb = pl * 88u;
    const uint pu0 = psb >> 5, pu1 = pu0 + 1u, pu2 = min(pu0 + 2u, 43u), pu3 = min(pu0 + 3u, 43u);
    const uint pboff = psb & 31u, prsh = (32u - pboff) & 31u, pnz = (uint)(-(int)(pboff != 0u));
    const uint pa2 = xf_load_be16(tw32[pu2]), pa3 = xf_load_be16(tw32[pu3]);
    const uint pd2 = (pa2 << pboff) | ((pa3 >> prsh) & pnz);
    const uint prev16 = (pd2 >> 8) & 0xFFFFu;
    (void)pu1;
#else
    const uint prev16 = xf_shfl_prev_u32(d2 >> 8, lane);
#endif
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    const uint2 c0_lo = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(m0 >> 11), (ushort)(m0 >>  5)),
        xf_v4_pair_f16_b16_u32((ushort)(d1 >> 15), (ushort)(d1 >>  9)));
    const uint2 c0_hi = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(m0),       (ushort)(d0 >> 10)),
        xf_v4_pair_f16_b16_u32((ushort)(d1 >>  4), (ushort)(m2 >> 14)));
    const uint2 c1_lo = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(d0 >>  5), (ushort)(m1 >> 15)),
        xf_v4_pair_f16_b16_u32((ushort)(m2 >>  9), (ushort)(m2 >>  3)));
    const uint2 c1_hi = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(m1 >> 10), (ushort)(m1 >>  4)),
        xf_v4_pair_f16_b16_u32((ushort)(d2 >> 14), (ushort)(d2 >>  8)));
    xf_emit_tile_vnni_f16(c0_lo, c0_hi, c1_lo, c1_hi, dst, lane);
}

inline void xf_strip_f16_vnni_unpack_k6(
    __global const uint *__restrict tw32,
    __global uint *__restrict dst,
    const int lane
) {
    const int l3  = lane * 3;
    const uint w0 = xf_load_be16(tw32[l3 + 0]);
    const uint w1 = xf_load_be16(tw32[l3 + 1]);
    const uint w2 = xf_load_be16(tw32[l3 + 2]);
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev = xf_load_be16(tw32[((lane + 15) & 15) * 3 + 2]);
#else
    const uint prev = xf_shfl_prev_u32(w2, lane);
#endif
    const uint m0 = (prev << 16) | (w0 >> 16);
    const uint m1 = (w0   << 16) | (w1 >> 16);
    const uint m2 = (w1   << 16) | (w2 >> 16);
    const uint2 c0_lo = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(m0 >> 10), (ushort)(m0 >>  4)),
        xf_v4_pair_f16_b16_u32((ushort)(w1 >> 10), (ushort)(w1 >>  4)));
    const uint2 c0_hi = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(w0 >> 14), (ushort)(w0 >>  8)),
        xf_v4_pair_f16_b16_u32((ushort)(m2 >> 14), (ushort)(m2 >>  8)));
    const uint2 c1_lo = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(w0 >>  2), (ushort)(m1 >> 12)),
        xf_v4_pair_f16_b16_u32((ushort)(m2 >>  2), (ushort)(w2 >> 12)));
    const uint2 c1_hi = (uint2)(
        xf_v4_pair_f16_b16_u32((ushort)(m1 >>  6), (ushort)(w1 >> 16)),
        xf_v4_pair_f16_b16_u32((ushort)(w2 >>  6), (ushort)(w2)));
    xf_emit_tile_vnni_f16(c0_lo, c0_hi, c1_lo, c1_hi, dst, lane);
}

// (B8a) VNNI Exact-FP16 K=5.0 (n16=80, 40 uint32/tile)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_f16_vnni_k5(
    __global const ushort *__restrict tw16_all,
    __global uint         *__restrict W_vnni,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int nt_n    = (int)get_group_id(0) * 8 + sg;
    if ((nt_n << 4) >= n_cnt) return;
    const int kb      = (int)get_group_id(1);
    const int k16_tot = K >> 4;
    const int kt0     = kb * 2;
    const int g_nt_n  = (n_begin >> 4) + nt_n;
    const long tw_step = (long)n_tiles_n_tot * 40L;
    __global const uint *tw = (__global const uint *)tw16_all + ((long)kt0 * n_tiles_n_tot + g_nt_n) * 40L;
    __global uint *dst = W_vnni + ((long)nt_n * k16_tot + kt0) * 128L;
    xf_strip_f16_vnni_unpack_k5(tw,           dst,       lane);
    xf_strip_f16_vnni_unpack_k5(tw + tw_step, dst + 128, lane);
}

// (B8b) VNNI Exact-FP16 K=5.5 (n16=88, mask16=0xAAAA, 44 uint32/tile)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_f16_vnni_k5p5(
    __global const ushort *__restrict tw16_all,
    __global uint         *__restrict W_vnni,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int nt_n    = (int)get_group_id(0) * 8 + sg;
    if ((nt_n << 4) >= n_cnt) return;
    const int kb      = (int)get_group_id(1);
    const int k16_tot = K >> 4;
    const int kt0     = kb * 2;
    const int g_nt_n  = (n_begin >> 4) + nt_n;
    const uint sb     = (uint)lane * 88u;
    const uint u0     = sb >> 5;
    const uint u1     = u0 + 1u;
    const uint u2     = min(u0 + 2u, 43u);
    const uint u3     = min(u0 + 3u, 43u);
    const uint boff   = sb & 31u;
    const uint rsh    = (32u - boff) & 31u;
    const uint nz     = (uint)(-(int)(boff != 0u));
    const long tw_step = (long)n_tiles_n_tot * 44L;
    __global const uint *tw = (__global const uint *)tw16_all + ((long)kt0 * n_tiles_n_tot + g_nt_n) * 44L;
    __global uint *dst = W_vnni + ((long)nt_n * k16_tot + kt0) * 128L;
    xf_strip_f16_vnni_unpack_k5p5(tw,           u0, u1, u2, u3, boff, rsh, nz, dst,       lane);
    xf_strip_f16_vnni_unpack_k5p5(tw + tw_step, u0, u1, u2, u3, boff, rsh, nz, dst + 128, lane);
}

// (B8c) VNNI Exact-FP16 K=6.0 (n16=96, 48 uint32/tile)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_f16_vnni_k6(
    __global const ushort *__restrict tw16_all,
    __global uint         *__restrict W_vnni,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int nt_n    = (int)get_group_id(0) * 8 + sg;
    if ((nt_n << 4) >= n_cnt) return;
    const int kb      = (int)get_group_id(1);
    const int k16_tot = K >> 4;
    const int kt0     = kb * 2;
    const int g_nt_n  = (n_begin >> 4) + nt_n;
    const long tw_step = (long)n_tiles_n_tot * 48L;
    __global const uint *tw = (__global const uint *)tw16_all + ((long)kt0 * n_tiles_n_tot + g_nt_n) * 48L;
    __global uint *dst = W_vnni + ((long)nt_n * k16_tot + kt0) * 128L;
    xf_strip_f16_vnni_unpack_k6(tw,           dst,       lane);
    xf_strip_f16_vnni_unpack_k6(tw + tw_step, dst + 128, lane);
}

// (B8d) VNNI Exact-FP16 Generic ALL 1/8 & 1/16 bpw rungs (B=16 and B=18)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_strip_f16_vnni_generic(
    __global const ushort *__restrict tw16_all,
    __global uint         *__restrict W_vnni,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const int ka,
    const uint frac_mask16,
    const int is_b18
) {
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int nt_n    = (int)get_group_id(0) * 8 + sg;
    if ((nt_n << 4) >= n_cnt) return;
    const int kb      = (int)get_group_id(1);
    const int k16_tot = K >> 4;
    const int kt0     = kb * 2;
    const int g_nt_n  = (n_begin >> 4) + nt_n;

    const uint m16        = (frac_mask16 == 1u) ? 0xAAAAu : (frac_mask16 & 0xFFFFu);
    const uint n_u16      = (uint)(16 * ka) + popcount(m16);
    const uint total_bits = n_u16 << 4;
    const long tw_step    = (long)n_tiles_n_tot * (long)n_u16;
    __global const ushort *tw0 = tw16_all + ((long)kt0 * n_tiles_n_tot + g_nt_n) * (long)n_u16;
    __global uint *dst0 = W_vnni + ((long)nt_n * k16_tot + kt0) * 128L;
    XF_COMPUTE_E16(ka, m16);
    const uint end_b = (uint)lane * n_u16;
    const uint sb = (is_b18 != 0)
        ? ((end_b < 18u) ? (total_bits + end_b - 18u) : (end_b - 18u))
        : ((end_b < 16u) ? (total_bits + end_b - 16u) : (end_b - 16u));
    const int need_words = (is_b18 != 0)
        ? ((n_u16 <= 46u) ? 2 : ((n_u16 <= 78u) ? 3 : 4))
        : ((n_u16 <= 48u) ? 2 : ((n_u16 <= 80u) ? 3 : 4));

    __attribute__((opencl_unroll_hint(1)))
    for (int h = 0; h < 2; ++h) {
        __global const ushort *tw = tw0 + (long)h * tw_step;
        uint hi, mid, lo, xlo;
        xf_load_bitwin(tw, n_u16, sb, need_words, &hi, &mid, &lo, &xlo);
        uint b[16];
        if (is_b18 != 0) {
            uint s[16];
            xf_extract16_b18_from_win(n_u16, hi, mid, lo, xlo,
                                      e00, e01, e02, e03, e04, e05, e06, e07,
                                      e10, e11, e12, e13, e14, e15, e16, e17, s);
            #pragma unroll
            for (int j = 0; j < 16; ++j) b[j] = xf_bsum_b18_6400(s[j]);
        } else {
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
        xf_emit_tile_vnni_f16(c0_lo, c0_hi, c1_lo, c1_hi, dst0 + (long)h * 128L, lane);
    }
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
    const int kb_tot = K >> 5;
    const int kb = k0 >> 5;
    __global const uint *wblk = (__global const uint *)W_i8 + ((long)(n0 >> 4) * kb_tot + kb) * 128L;
    int r[8];
    r[0] = acc.s0; r[1] = acc.s1; r[2] = acc.s2; r[3] = acc.s3;
    r[4] = acc.s4; r[5] = acc.s5; r[6] = acc.s6; r[7] = acc.s7;
    for (int m_i = 0; m_i < 8; ++m_i) {
        const int gm = m0 + m_i;
        if (gm < M) {
            int s = r[m_i];
            __global const char *ap = A_i8 + (long)gm * K + k0;
            for (int d = 0; d < 8; ++d) {
                const uint w = wblk[d * 16 + lane];
                s += (int)ap[d * 4 + 0] * (int)(char)(w & 0xFFu);
                s += (int)ap[d * 4 + 1] * (int)(char)((w >> 8) & 0xFFu);
                s += (int)ap[d * 4 + 2] * (int)(char)((w >> 16) & 0xFFu);
                s += (int)ap[d * 4 + 3] * (int)(char)((w >> 24) & 0xFFu);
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

inline float8 xf_fwht16_f8(const float8 v, const int lane) {
    return (float8)(
        xf_fwht16_lane(v.s0, lane), xf_fwht16_lane(v.s1, lane),
        xf_fwht16_lane(v.s2, lane), xf_fwht16_lane(v.s3, lane),
        xf_fwht16_lane(v.s4, lane), xf_fwht16_lane(v.s5, lane),
        xf_fwht16_lane(v.s6, lane), xf_fwht16_lane(v.s7, lane));
}

inline float8 xf_h4_f8(const float8 v0, const float8 v1, const float8 v2, const float8 v3, const int s) {
    const float8 a0 = (s & 1) ? (v0 - v1) : (v0 + v1);
    const float8 a1 = (s & 1) ? (v2 - v3) : (v2 + v3);
    return (s & 2) ? (a0 - a1) : (a0 + a1);
}

#ifdef XEFITQ_PORTABLE_CPU
inline void xf_slm_put8(__local uint *p, const float8 v, const int lane) {
    const uint8 u = as_uint8(v);
    p[0 * 16 + lane] = u.s0; p[1 * 16 + lane] = u.s1; p[2 * 16 + lane] = u.s2; p[3 * 16 + lane] = u.s3;
    p[4 * 16 + lane] = u.s4; p[5 * 16 + lane] = u.s5; p[6 * 16 + lane] = u.s6; p[7 * 16 + lane] = u.s7;
}
inline float8 xf_slm_get8(const __local uint *p, const int lane) {
    return as_float8((uint8)(
        p[0 * 16 + lane], p[1 * 16 + lane], p[2 * 16 + lane], p[3 * 16 + lane],
        p[4 * 16 + lane], p[5 * 16 + lane], p[6 * 16 + lane], p[7 * 16 + lane]));
}
#define XF_EPI_BLOCK_WRITE8(COLX, ROW0, OB) { \
    for (int _rr = 0; _rr < 8; ++_rr) Y[(long)((ROW0) + _rr) * ldc + (COLX) + lane] = (OB)[_rr]; \
}
#define XF_GEMM_S8_MAIN_LOOP(LDA, K_OFF) \
    if (live_m && live0) { \
        for (int k0 = 0; k0 < K; k0 += 64) { \
            const int kb_tot = K >> 5; \
            for (int _h = 0; _h < 2; ++_h) { \
                const int _k = k0 + _h * 32; \
                const int _kb = _k >> 5; \
                for (int _n = 0; _n < 2; ++_n) { \
                    const int _nb = (_n == 0) ? n0 : n1_s; \
                    if (_nb + lane < n_cnt) { \
                        __global const uint *_wblk = (__global const uint *)W_i8 + ((long)(_nb >> 4) * kb_tot + _kb) * 128L; \
                        int8 _acc[4]; \
                        if (_n == 0) { _acc[0] = c0; _acc[1] = c1; _acc[2] = c2; _acc[3] = c3; } \
                        else         { _acc[0] = d0; _acc[1] = d1; _acc[2] = d2; _acc[3] = d3; } \
                        for (int _q = 0; _q < 4; ++_q) { \
                            int _r[8] = { _acc[_q].s0, _acc[_q].s1, _acc[_q].s2, _acc[_q].s3, _acc[_q].s4, _acc[_q].s5, _acc[_q].s6, _acc[_q].s7 }; \
                            for (int _mi = 0; _mi < 8; ++_mi) { \
                                const int _gm = m0 + _q * 8 + _mi; \
                                if (_gm < M) { \
                                    int _s = _r[_mi]; \
                                    __global const char *_ap = A_i8 + (long)_gm * (LDA) + (K_OFF) + _k; \
                                    for (int _d = 0; _d < 8; ++_d) { \
                                        const uint _w = _wblk[_d * 16 + lane]; \
                                        _s += (int)_ap[_d * 4 + 0] * (int)(char)(_w & 0xFFu); \
                                        _s += (int)_ap[_d * 4 + 1] * (int)(char)((_w >> 8) & 0xFFu); \
                                        _s += (int)_ap[_d * 4 + 2] * (int)(char)((_w >> 16) & 0xFFu); \
                                        _s += (int)_ap[_d * 4 + 3] * (int)(char)((_w >> 24) & 0xFFu); \
                                    } \
                                    _r[_mi] = _s; \
                                } \
                            } \
                            _acc[_q] = (int8)(_r[0], _r[1], _r[2], _r[3], _r[4], _r[5], _r[6], _r[7]); \
                        } \
                        if (_n == 0) { c0 = _acc[0]; c1 = _acc[1]; c2 = _acc[2]; c3 = _acc[3]; } \
                        else         { d0 = _acc[0]; d1 = _acc[1]; d2 = _acc[2]; d3 = _acc[3]; } \
                    } \
                } \
            } \
        } \
    }
#else
inline void xf_slm_put8(__local uint *p, const float8 v, const int lane) {
    (void)lane;
    intel_sub_group_block_write8(p, as_uint8(v));
}
inline float8 xf_slm_get8(const __local uint *p, const int lane) {
    (void)lane;
    return as_float8(intel_sub_group_block_read8(p));
}
#define XF_EPI_BLOCK_WRITE8(COLX, ROW0, OB) \
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)((COLX), (ROW0)), (OB))
#define XF_DP_AROW(XB, RB) as_short8(__builtin_shufflevector((XB), (XB), \
    8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, \
    8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))
#define XF_DP_LDB(WT, KB) as_int8(intel_sub_group_block_read8((WT) + (long)(KB) * 128L))
#define XF_DP_STEP64(LDA, K_OFF, KB_BASE) { \
    const xf_ushort64 _x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
        (long)A_i8, (LDA) - 1, M - 1, (LDA) - 1, (int2)(((K_OFF) >> 1) + (KB_BASE) * 16, m0)); \
    const int8 _b00 = XF_DP_LDB(wt0, (KB_BASE)),     _b01 = XF_DP_LDB(wt1, (KB_BASE)); \
    const int8 _b10 = XF_DP_LDB(wt0, (KB_BASE) + 1), _b11 = XF_DP_LDB(wt1, (KB_BASE) + 1); \
    c0 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 0), _b00, c0); \
    d0 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 0), _b01, d0); \
    c1 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 1), _b00, c1); \
    d1 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 1), _b01, d1); \
    c2 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 2), _b00, c2); \
    d2 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 2), _b01, d2); \
    c3 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 3), _b00, c3); \
    d3 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 3), _b01, d3); \
    c0 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 4), _b10, c0); \
    d0 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 4), _b11, d0); \
    c1 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 5), _b10, c1); \
    d1 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 5), _b11, d1); \
    c2 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 6), _b10, c2); \
    d2 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 6), _b11, d2); \
    c3 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 7), _b10, c3); \
    d3 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 7), _b11, d3); \
}
#define XF_GEMM_S8_MAIN_LOOP(LDA, K_OFF) \
    if (live_m && live0) { \
        const int kb_tot = K >> 5; \
        const int n_grp  = K >> 7; \
        const int k_off16 = (K_OFF) >> 1; \
        __global const uint *Wq  = (__global const uint *)W_i8; \
        __global const uint *wt0 = Wq + (long)(n0   >> 4) * kb_tot * 128L; \
        __global const uint *wt1 = Wq + (long)(n1_s >> 4) * kb_tot * 128L; \
        if (n_grp > 0) { \
            if (sg_n == 0) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, (LDA), M, (LDA), (int2)(k_off16, m0)); \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, (LDA), M, (LDA), (int2)(k_off16 + 32, m0)); \
            } \
            if (sg_m == 0) { \
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, kb_tot * 8, 64, (int2)(0, 0)); \
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, kb_tot * 8, 64, (int2)(0, 16)); \
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, kb_tot * 8, 64, (int2)(0, 0)); \
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, kb_tot * 8, 64, (int2)(0, 16)); \
            } \
        } \
        __attribute__((opencl_unroll_hint(1))) \
        for (int g = 0; g < n_grp; ++g) { \
            const int kb = g * 4; \
            if (g + 1 < n_grp) { \
                const int kp = kb + 4; \
                if (sg_n == 0) { \
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, (LDA), M, (LDA), (int2)(k_off16 + kp * 16,       m0)); \
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, (LDA), M, (LDA), (int2)(k_off16 + (kp + 2) * 16, m0)); \
                } \
                if (sg_m == 0) { \
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, kb_tot * 8, 64, (int2)(0, kp * 8)); \
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, kb_tot * 8, 64, (int2)(0, (kp + 2) * 8)); \
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, kb_tot * 8, 64, (int2)(0, kp * 8)); \
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, kb_tot * 8, 64, (int2)(0, (kp + 2) * 8)); \
                } \
            } \
            _Pragma("unroll") \
            for (int h = 0; h < 2; ++h) { \
                XF_DP_STEP64((LDA), (K_OFF), kb + 2 * h); \
            } \
        } \
        if ((K & 64) != 0) { \
            XF_DP_STEP64((LDA), (K_OFF), n_grp * 4); \
        } \
    }
#endif

// Shared VNNI s8 x s8 XMX DPAS GEMM helpers + template with vectorized 16-row SLM H_128 epilogue (3 barriers total).
#ifdef XEFITQ_PORTABLE_CPU
#define XF_EPI_F8_TO_BF16(VEC, ARR) { \
    _Pragma("unroll") \
    for (int _e = 0; _e < 8; ++_e) (ARR)[_e] = xf_f32_to_bf16((VEC)[_e]); \
}
#define XF_EPI_BLOCK_WRITE8_PAIR32(COLX, ROW0, Y0, Y1) { \
    XF_EPI_BLOCK_WRITE8((COLX), (ROW0), (Y0)); \
    XF_EPI_BLOCK_WRITE8((COLX) + 16, (ROW0), (Y1)); \
}
#else
#define XF_EPI_F8_TO_BF16(VEC, ARR) vstore8(intel_convert_bfloat168_as_ushort8((VEC)), 0, (ARR))
#define XF_EPI_BLOCK_WRITE8_PAIR32(COLX, ROW0, Y0, Y1) { \
    __global ushort *_yp = Y + (long)(ROW0) * (long)ldc + (COLX); \
    _Pragma("unroll") \
    for (int _r = 0; _r < 8; ++_r) { \
        intel_sub_group_block_write_us2(_yp + (long)_r * (long)ldc, (ushort2)((Y0)[_r], (Y1)[_r])); \
    } \
}
#endif

#define XF_EPI_STORE8(H0, H1, ROFF, KSC) { \
    if (fast_cols && (m0 + 32 <= M)) { \
        const float8 _scv = vload8(0, Sx + m0 + (ROFF)) * (KSC); \
        const float8 _a = (H0) * (_scv * sv0); \
        const float8 _b = (H1) * (_scv * sv1); \
        ushort _y0[8], _y1[8]; \
        XF_EPI_F8_TO_BF16(_a, _y0); \
        XF_EPI_F8_TO_BF16(_b, _y1); \
        if (live1) { \
            XF_EPI_BLOCK_WRITE8_PAIR32(colx0, m0 + (ROFF), _y0, _y1); \
        } else { \
            XF_EPI_BLOCK_WRITE8(colx0, m0 + (ROFF), _y0); \
        } \
    } else { \
        _Pragma("unroll") \
        for (int _e = 0; _e < 8; ++_e) { \
            const int _gm = m0 + (ROFF) + _e; \
            if (_gm < M) { \
                const float _sc = Sx[_gm] * (KSC); \
                const long _row_off = (long)_gm * ldc; \
                if (ok0) { \
                    const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx0 + lane]) : 0.0f; \
                    Y[_row_off + colx0 + lane] = xf_f32_to_bf16((H0)[_e] * _sc * sv0 + _r); \
                } \
                if (ok1) { \
                    const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx1 + lane]) : 0.0f; \
                    Y[_row_off + colx1 + lane] = xf_f32_to_bf16((H1)[_e] * _sc * sv1 + _r); \
                } \
            } \
        } \
    } \
}

#define XF_EPI_H128_PAIR(CA, DA, CB, DB, ROFF0, ROFF1, TAIL_BAR) { \
    const float8 _fa = convert_float8(CA), _ga = convert_float8(DA); \
    const float8 _fb = convert_float8(CB), _gb = convert_float8(DB); \
    xf_slm_put8(&slm_epi[sg][0][0][0], xf_fwht16_f8(_fa + _ga, lane), lane); \
    xf_slm_put8(&slm_epi[sg][1][0][0], xf_fwht16_f8(_fa - _ga, lane), lane); \
    xf_slm_put8(&slm_epi[sg][2][0][0], xf_fwht16_f8(_fb + _gb, lane), lane); \
    xf_slm_put8(&slm_epi[sg][3][0][0], xf_fwht16_f8(_fb - _gb, lane), lane); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (live_m && live0) { \
        const float8 _h00 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][0][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][0][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][0][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][0][0][0], lane), sg_n); \
        const float8 _h01 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][1][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][1][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][1][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][1][0][0], lane), sg_n); \
        XF_EPI_STORE8(_h00, _h01, ROFF0, k_h128); \
        const float8 _h10 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][2][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][2][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][2][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][2][0][0], lane), sg_n); \
        const float8 _h11 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][3][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][3][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][3][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][3][0][0], lane), sg_n); \
        XF_EPI_STORE8(_h10, _h11, ROFF1, k_h128); \
    } \
    if (TAIL_BAR) barrier(CLK_LOCAL_MEM_FENCE); \
}

#define XF_GEMM_S8_BODY(SG_M, LDA, K_OFF) \
    __local uint slm_epi[(SG_M) * 4][4][8][16]; \
    const int gx_tot = (int)get_num_groups(0); \
    const int gy_tot = (int)get_num_groups(1); \
    int wg_x = (int)get_group_id(0); \
    int wg_y = (int)get_group_id(1); \
    if (gx_tot > 1) { \
        const int lin_wg = wg_y * gx_tot + wg_x; \
        const int panel_n = 8; \
        const int wg_per_panel = panel_n * gy_tot; \
        const int panel_id = lin_wg / wg_per_panel; \
        const int rem      = lin_wg - panel_id * wg_per_panel; \
        const int first_nx = panel_id * panel_n; \
        const int pn_w     = min(panel_n, gx_tot - first_nx); \
        wg_y = rem / pn_w; \
        wg_x = first_nx + (rem - wg_y * pn_w); \
    } \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int sg_m = sg >> 2; \
    const int sg_n = sg & 3; \
    const int m0   = wg_y * ((SG_M) * 32) + sg_m * 32; \
    const int n0   = wg_x * 128 + sg_n * 32; \
    const bool live_m = (m0 < M); \
    const bool live0  = (n0 < n_cnt); \
    const bool live1  = (n0 + 16 < n_cnt); \
    const int  n1_s   = live1 ? (n0 + 16) : n0; \
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
    int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0); \
    XF_GEMM_S8_MAIN_LOOP((LDA), (K_OFF)); \
    const float sv0 = (n0 + lane < n_cnt)      ? (float)Svh[n_begin + n0 + lane]      : 0.0f; \
    const float sv1 = (n0 + 16 + lane < n_cnt) ? (float)Svh[n_begin + n0 + 16 + lane] : 0.0f; \
    const int colx0 = col_off + n_begin + n0; \
    const int colx1 = colx0 + 16; \
    const int n_span = live1 ? 32 : 16; \
    const float k_h128 = w_scale * INV_SQRT128_F32; \
    const bool fast_cols = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                           ((n_cnt & 31) == 0) && \
                           (n_begin + n0 + n_span <= n_out) && (colx0 + n_span <= ldc); \
    const bool ok0 = (n0 + lane < n_cnt) && (n_begin + n0 + lane < n_out) && (colx0 + lane < ldc); \
    const bool ok1 = (n0 + 16 + lane < n_cnt) && (n_begin + n0 + 16 + lane < n_out) && (colx1 + lane < ldc); \
    if (apply_out_h128 != 0) { \
        const int g0_sg = sg_m * 4; \
        XF_EPI_H128_PAIR(c0, d0, c1, d1,  0,  8, 1); \
        XF_EPI_H128_PAIR(c2, d2, c3, d3, 16, 24, 0); \
    } else if (live_m && live0) { \
        XF_EPI_STORE8(convert_float8(c0), convert_float8(d0),  0, w_scale); \
        XF_EPI_STORE8(convert_float8(c1), convert_float8(d1),  8, w_scale); \
        XF_EPI_STORE8(convert_float8(c2), convert_float8(d2), 16, w_scale); \
        XF_EPI_STORE8(convert_float8(c3), convert_float8(d3), 24, w_scale); \
    }

#define XF_DEFINE_GEMM_S8S8(KNAME, SG_M, WG_SIZE) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(WG_SIZE, 1, 1))) \
__kernel void KNAME( \
    __global const char   *__restrict A_i8,       \
    __global const float  *__restrict Sx,         \
    __global const char   *__restrict W_i8,       \
    __global const half   *__restrict Svh,        \
    __global const ushort *__restrict Res_bf16,   \
    __global ushort       *__restrict Y,          \
    const int M,                                  \
    const int n_cnt,                              \
    const int K,                                  \
    const int n_begin,                            \
    const int ldc,                                \
    const int col_off,                            \
    const int n_out,                              \
    const float w_scale,                          \
    const int apply_out_h128,                     \
    const int has_residual                        \
) { \
    XF_GEMM_S8_BODY(SG_M, K, 0) \
}

// (C1) High-throughput VNNI s8 x s8 XMX DPAS GEMM (256M x 128N, Local=512, 8x4 SGs)
XF_DEFINE_GEMM_S8S8(xefitq_v4_gemm_s8s8_32x32_h128_epilogue, 8, 512)

// (C1b) Small-grid companion VNNI s8 x s8 XMX DPAS GEMM (128M x 128N, Local=256, 4x4 SGs, 2 WGs/Xe-core)
XF_DEFINE_GEMM_S8S8(xefitq_v4_gemm_s8s8_128x128_h128_epilogue, 4, 256)

// Per-128-group (g128) VNNI s8 x s8 XMX DPAS GEMM:
//   Sx has layout [K/128, M] (written by xefitq_v4_prefill_had{16,128}_actq_g128_s8).
//   Inner K=128 group accumulates into int8 c0..c3, d0..d3 (64 GRFs), then FMAs into
//   float8 f0..f3, g0..g3 (64 GRFs) with Sx[g, m0..m0+31] (128 acc GRFs total -> 0 B spill at 256-GRF).
inline float8 xf_load_sx8(__global const float *sxg, const int off, const int rem_m) {
    if (off + 8 <= rem_m) return vload8(0, sxg + off);
    if (off >= rem_m) return (float8)(0.0f);
    const int r = rem_m - off;
    return (float8)(
        sxg[off + 0],
        (1 < r) ? sxg[off + 1] : 0.0f,
        (2 < r) ? sxg[off + 2] : 0.0f,
        (3 < r) ? sxg[off + 3] : 0.0f,
        (4 < r) ? sxg[off + 4] : 0.0f,
        (5 < r) ? sxg[off + 5] : 0.0f,
        (6 < r) ? sxg[off + 6] : 0.0f,
        (7 < r) ? sxg[off + 7] : 0.0f);
}

#define XF_EPI_STORE8_G128(H0, H1, ROFF, KSC) { \
    const float _sc0 = (KSC) * sv0; \
    const float _sc1 = (KSC) * sv1; \
    if (fast_cols && (m0 + 32 <= M)) { \
        const float8 _a = (H0) * _sc0; \
        const float8 _b = (H1) * _sc1; \
        ushort _y0[8], _y1[8]; \
        XF_EPI_F8_TO_BF16(_a, _y0); \
        XF_EPI_F8_TO_BF16(_b, _y1); \
        if (live1) { \
            XF_EPI_BLOCK_WRITE8_PAIR32(colx0, m0 + (ROFF), _y0, _y1); \
        } else { \
            XF_EPI_BLOCK_WRITE8(colx0, m0 + (ROFF), _y0); \
        } \
    } else { \
        _Pragma("unroll") \
        for (int _e = 0; _e < 8; ++_e) { \
            const int _gm = m0 + (ROFF) + _e; \
            if (_gm < M) { \
                const long _row_off = (long)_gm * ldc; \
                if (ok0) { \
                    const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx0 + lane]) : 0.0f; \
                    Y[_row_off + colx0 + lane] = xf_f32_to_bf16((H0)[_e] * _sc0 + _r); \
                } \
                if (ok1) { \
                    const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx1 + lane]) : 0.0f; \
                    Y[_row_off + colx1 + lane] = xf_f32_to_bf16((H1)[_e] * _sc1 + _r); \
                } \
            } \
        } \
    } \
}

#define XF_EPI_H128_PAIR_G128(FA, GA, FB, GB, ROFF0, ROFF1, TAIL_BAR) { \
    xf_slm_put8(&slm_epi[sg][0][0][0], xf_fwht16_f8((FA) + (GA), lane), lane); \
    xf_slm_put8(&slm_epi[sg][1][0][0], xf_fwht16_f8((FA) - (GA), lane), lane); \
    xf_slm_put8(&slm_epi[sg][2][0][0], xf_fwht16_f8((FB) + (GB), lane), lane); \
    xf_slm_put8(&slm_epi[sg][3][0][0], xf_fwht16_f8((FB) - (GB), lane), lane); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (live_m && live0) { \
        const float8 _h00 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][0][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][0][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][0][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][0][0][0], lane), sg_n); \
        const float8 _h01 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][1][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][1][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][1][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][1][0][0], lane), sg_n); \
        XF_EPI_STORE8_G128(_h00, _h01, ROFF0, k_h128); \
        const float8 _h10 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][2][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][2][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][2][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][2][0][0], lane), sg_n); \
        const float8 _h11 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][3][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][3][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][3][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][3][0][0], lane), sg_n); \
        XF_EPI_STORE8_G128(_h10, _h11, ROFF1, k_h128); \
    } \
    if (TAIL_BAR) barrier(CLK_LOCAL_MEM_FENCE); \
}

#ifdef XEFITQ_PORTABLE_CPU
#define XF_GEMM_S8_G128_MAIN_LOOP() \
    if (live_m && live0) { \
        const int n_grp = K >> 7; \
        const bool sx_full = (m0 + 32 <= M); \
        for (int g = 0; g < n_grp; ++g) { \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0); \
            for (int kk = 0; kk < 128; kk += 32) { \
                const int k0 = g * 128 + kk; \
                c0 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  0, n0,   k0, lane, c0); \
                c1 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  8, n0,   k0, lane, c1); \
                c2 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 16, n0,   k0, lane, c2); \
                c3 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 24, n0,   k0, lane, c3); \
                d0 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  0, n1_s, k0, lane, d0); \
                d1 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  8, n1_s, k0, lane, d1); \
                d2 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 16, n1_s, k0, lane, d2); \
                d3 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 24, n1_s, k0, lane, d3); \
            } \
            __global const float *sxg = Sx + (long)g * (long)M + m0; \
            const float8 s0 = sx_full ? vload8(0, sxg)      : xf_load_sx8(sxg,  0, M - m0); \
            const float8 s1 = sx_full ? vload8(0, sxg +  8) : xf_load_sx8(sxg,  8, M - m0); \
            const float8 s2 = sx_full ? vload8(0, sxg + 16) : xf_load_sx8(sxg, 16, M - m0); \
            const float8 s3 = sx_full ? vload8(0, sxg + 24) : xf_load_sx8(sxg, 24, M - m0); \
            f0 = fma(convert_float8(c0), s0, f0); f1 = fma(convert_float8(c1), s1, f1); \
            f2 = fma(convert_float8(c2), s2, f2); f3 = fma(convert_float8(c3), s3, f3); \
            g0 = fma(convert_float8(d0), s0, g0); g1 = fma(convert_float8(d1), s1, g1); \
            g2 = fma(convert_float8(d2), s2, g2); g3 = fma(convert_float8(d3), s3, g3); \
        } \
    }
#else
#define XF_GEMM_S8_G128_MAIN_LOOP() \
    if (live_m && live0) { \
        const int kb_tot = K >> 5; \
        const int n_grp  = K >> 7; \
        const bool sx_full = (m0 + 32 <= M); \
        __global const uint *Wq  = (__global const uint *)W_i8; \
        __global const uint *wt0 = Wq + (long)(n0   >> 4) * kb_tot * 128L; \
        __global const uint *wt1 = Wq + (long)(n1_s >> 4) * kb_tot * 128L; \
        if (n_grp > 0) { \
            if (sg_n == 0) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(0, m0)); \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(32, m0)); \
            } \
            if (sg_m == 0) { \
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, kb_tot * 8, 64, (int2)(0, 0)); \
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, kb_tot * 8, 64, (int2)(0, 16)); \
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, kb_tot * 8, 64, (int2)(0, 0)); \
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, kb_tot * 8, 64, (int2)(0, 16)); \
            } \
        } \
        __global const float *sxg = Sx + m0; \
        if (sx_full) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int g = 0; g < n_grp; ++g) { \
                const int kb = g * 4; \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0); \
                if (g + 1 < n_grp) { \
                    const int kp = kb + 4; \
                    if (sg_n == 0) { \
                        intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(kp * 16,       m0)); \
                        intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)((kp + 2) * 16, m0)); \
                    } \
                    if (sg_m == 0) { \
                        intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, kb_tot * 8, 64, (int2)(0, kp * 8)); \
                        intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, kb_tot * 8, 64, (int2)(0, (kp + 2) * 8)); \
                        intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, kb_tot * 8, 64, (int2)(0, kp * 8)); \
                        intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, kb_tot * 8, 64, (int2)(0, (kp + 2) * 8)); \
                    } \
                } \
                XF_DP_STEP64(K, 0, kb); \
                { \
                    const xf_ushort64 _x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
                        (long)A_i8, K - 1, M - 1, K - 1, (int2)((kb + 2) * 16, m0)); \
                    const int8 _b00 = XF_DP_LDB(wt0, kb + 2), _b01 = XF_DP_LDB(wt1, kb + 2); \
                    const int8 _b10 = XF_DP_LDB(wt0, kb + 3), _b11 = XF_DP_LDB(wt1, kb + 3); \
                    c0 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 0), _b00, c0); \
                    d0 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 0), _b01, d0); \
                    c1 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 1), _b00, c1); \
                    d1 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 1), _b01, d1); \
                    c2 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 2), _b00, c2); \
                    d2 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 2), _b01, d2); \
                    c3 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 3), _b00, c3); \
                    d3 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 3), _b01, d3); \
                    const float8 s0 = vload8(0, sxg); \
                    const float8 s1 = vload8(0, sxg +  8); \
                    const float8 s2 = vload8(0, sxg + 16); \
                    const float8 s3 = vload8(0, sxg + 24); \
                    sxg += M; \
                    c0 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 4), _b10, c0); \
                    d0 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 4), _b11, d0); \
                    f0 = fma(convert_float8(c0), s0, f0); \
                    g0 = fma(convert_float8(d0), s0, g0); \
                    c1 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 5), _b10, c1); \
                    d1 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 5), _b11, d1); \
                    f1 = fma(convert_float8(c1), s1, f1); \
                    g1 = fma(convert_float8(d1), s1, g1); \
                    c2 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 6), _b10, c2); \
                    d2 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 6), _b11, d2); \
                    f2 = fma(convert_float8(c2), s2, f2); \
                    g2 = fma(convert_float8(d2), s2, g2); \
                    c3 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 7), _b10, c3); \
                    d3 = intel_sub_group_i8_i8_matrix_mad_k32(XF_DP_AROW(_x, 7), _b11, d3); \
                    f3 = fma(convert_float8(c3), s3, f3); \
                    g3 = fma(convert_float8(d3), s3, g3); \
                } \
            } \
        } else { \
            const int rem_m = M - m0; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int g = 0; g < n_grp; ++g) { \
                const int kb = g * 4; \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0); \
                _Pragma("unroll") \
                for (int h = 0; h < 2; ++h) { \
                    XF_DP_STEP64(K, 0, kb + 2 * h); \
                } \
                const float8 s0 = xf_load_sx8(sxg,  0, rem_m); \
                const float8 s1 = xf_load_sx8(sxg,  8, rem_m); \
                const float8 s2 = xf_load_sx8(sxg, 16, rem_m); \
                const float8 s3 = xf_load_sx8(sxg, 24, rem_m); \
                sxg += M; \
                f0 = fma(convert_float8(c0), s0, f0); f1 = fma(convert_float8(c1), s1, f1); \
                f2 = fma(convert_float8(c2), s2, f2); f3 = fma(convert_float8(c3), s3, f3); \
                g0 = fma(convert_float8(d0), s0, g0); g1 = fma(convert_float8(d1), s1, g1); \
                g2 = fma(convert_float8(d2), s2, g2); g3 = fma(convert_float8(d3), s3, g3); \
            } \
        } \
    }
#endif

#define XF_DEFINE_GEMM_S8S8_G128(KNAME, SG_M, WG_SIZE) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(WG_SIZE, 1, 1))) \
__kernel void KNAME( \
    __global const char   *__restrict A_i8,       \
    __global const float  *__restrict Sx,         \
    __global const char   *__restrict W_i8,       \
    __global const half   *__restrict Svh,        \
    __global const ushort *__restrict Res_bf16,   \
    __global ushort       *__restrict Y,          \
    const int M,                                  \
    const int n_cnt,                              \
    const int K,                                  \
    const int n_begin,                            \
    const int ldc,                                \
    const int col_off,                            \
    const int n_out,                              \
    const float w_scale,                          \
    const int apply_out_h128,                     \
    const int has_residual                        \
) { \
    __local uint slm_epi[(SG_M) * 4][4][8][16]; \
    const int gx_tot = (int)get_num_groups(0); \
    const int gy_tot = (int)get_num_groups(1); \
    int wg_x = (int)get_group_id(0); \
    int wg_y = (int)get_group_id(1); \
    if (gx_tot > 1) { \
        const int lin_wg = wg_y * gx_tot + wg_x; \
        const int panel_n = 8; \
        const int wg_per_panel = panel_n * gy_tot; \
        const int panel_id = lin_wg / wg_per_panel; \
        const int rem      = lin_wg - panel_id * wg_per_panel; \
        const int first_nx = panel_id * panel_n; \
        const int pn_w     = min(panel_n, gx_tot - first_nx); \
        wg_y = rem / pn_w; \
        wg_x = first_nx + (rem - wg_y * pn_w); \
    } \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int sg_m = sg >> 2; \
    const int sg_n = sg & 3; \
    const int m0   = wg_y * ((SG_M) * 32) + sg_m * 32; \
    const int n0   = wg_x * 128 + sg_n * 32; \
    const bool live_m = (m0 < M); \
    const bool live0  = (n0 < n_cnt); \
    const bool live1  = (n0 + 16 < n_cnt); \
    const int  n1_s   = live1 ? (n0 + 16) : n0; \
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f); \
    float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f); \
    XF_GEMM_S8_G128_MAIN_LOOP(); \
    const float sv0 = (n0 + lane < n_cnt)      ? (float)Svh[n_begin + n0 + lane]      : 0.0f; \
    const float sv1 = (n0 + 16 + lane < n_cnt) ? (float)Svh[n_begin + n0 + 16 + lane] : 0.0f; \
    const int colx0 = col_off + n_begin + n0; \
    const int colx1 = colx0 + 16; \
    const int n_span = live1 ? 32 : 16; \
    const float k_h128 = w_scale * INV_SQRT128_F32; \
    const bool fast_cols = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                           ((n_cnt & 31) == 0) && \
                           (n_begin + n0 + n_span <= n_out) && (colx0 + n_span <= ldc); \
    const bool ok0 = (n0 + lane < n_cnt) && (n_begin + n0 + lane < n_out) && (colx0 + lane < ldc); \
    const bool ok1 = (n0 + 16 + lane < n_cnt) && (n_begin + n0 + 16 + lane < n_out) && (colx1 + lane < ldc); \
    if (apply_out_h128 != 0) { \
        const int g0_sg = sg_m * 4; \
        XF_EPI_H128_PAIR_G128(f0, g0, f1, g1,  0,  8, 1); \
        XF_EPI_H128_PAIR_G128(f2, g2, f3, g3, 16, 24, 0); \
    } else if (live_m && live0) { \
        XF_EPI_STORE8_G128(f0, g0,  0, w_scale); \
        XF_EPI_STORE8_G128(f1, g1,  8, w_scale); \
        XF_EPI_STORE8_G128(f2, g2, 16, w_scale); \
        XF_EPI_STORE8_G128(f3, g3, 24, w_scale); \
    } \
}

// (C1c) High-throughput per-128-group (g128) VNNI s8 x s8 XMX DPAS GEMM (256M x 128N, Local=512, 8x4 SGs)
XF_DEFINE_GEMM_S8S8_G128(xefitq_v4_gemm_s8s8_g128_32x32_h128_epilogue, 8, 512)

// (C1d) Small-grid per-128-group (g128) VNNI s8 x s8 XMX DPAS GEMM (128M x 128N, Local=256, 4x4 SGs)
XF_DEFINE_GEMM_S8S8_G128(xefitq_v4_gemm_s8s8_g128_128x128_h128_epilogue, 4, 256)

#undef XF_DEFINE_GEMM_S8S8_G128
#undef XF_GEMM_S8_G128_MAIN_LOOP
#undef XF_EPI_H128_PAIR_G128
#undef XF_EPI_STORE8_G128

// (C1e) K-sliced VNNI s8 x s8 XMX DPAS GEMM (256M x 128N, Local=512): reads A_i8[M, lda] at k_off for K cols,
// keeping the 32-WG wave working set <= 24 MiB L2 on tall-K projections (e.g. Muse MLP_D K=19968 -> 2x9984).
// Tile-major exact INT32 partial accumulation gives bit-identical (ndiff=0) parity with single-pass full-K GEMM.
// kslice_mode: 0=standalone, 1=first slice (write Partial_i32, skip epilogue), 2=mid slice (add+write), 3=last slice (add+epilogue).
#ifdef XEFITQ_PORTABLE_CPU
inline void xf_p32_store8(__global uint *p, const int8 v, const int lane) {
    const uint8 u = as_uint8(v);
    p[0 * 16 + lane] = u.s0; p[1 * 16 + lane] = u.s1; p[2 * 16 + lane] = u.s2; p[3 * 16 + lane] = u.s3;
    p[4 * 16 + lane] = u.s4; p[5 * 16 + lane] = u.s5; p[6 * 16 + lane] = u.s6; p[7 * 16 + lane] = u.s7;
}
inline int8 xf_p32_load8(__global const uint *p, const int lane) {
    return as_int8((uint8)(
        p[0 * 16 + lane], p[1 * 16 + lane], p[2 * 16 + lane], p[3 * 16 + lane],
        p[4 * 16 + lane], p[5 * 16 + lane], p[6 * 16 + lane], p[7 * 16 + lane]));
}
#else
inline void xf_p32_store8(__global uint *p, const int8 v, const int lane) {
    (void)lane;
    intel_sub_group_block_write8(p, as_uint8(v));
}
inline int8 xf_p32_load8(__global const uint *p, const int lane) {
    (void)lane;
    return as_int8(intel_sub_group_block_read8(p));
}
#endif

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_gemm_s8s8_32x32_h128_kslice(
    __global const char   *__restrict A_i8,
    __global const float  *__restrict Sx,
    __global const char   *__restrict W_i8,
    __global const half   *__restrict Svh,
    __global const ushort *__restrict Res_bf16,
    __global ushort       *__restrict Y,
    __global int          *__restrict Partial_i32,
    const int M,
    const int n_cnt,
    const int K,
    const int n_begin,
    const int ldc,
    const int col_off,
    const int n_out,
    const float w_scale,
    const int apply_out_h128,
    const int has_residual,
    const int lda,
    const int k_off,
    const int kslice_mode
) {
    __local uint slm_epi[32][4][8][16];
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
    XF_GEMM_S8_MAIN_LOOP(lda, k_off);
    if (kslice_mode != 0) {
        const long tile_off = ((long)(wg_y * gx_tot + wg_x) * 32L + (long)sg) * 1024L;
        __global uint *p32 = (__global uint *)Partial_i32 + tile_off;
        if (kslice_mode >= 2) {
            c0 += xf_p32_load8(p32 +   0, lane);
            c1 += xf_p32_load8(p32 + 128, lane);
            c2 += xf_p32_load8(p32 + 256, lane);
            c3 += xf_p32_load8(p32 + 384, lane);
            d0 += xf_p32_load8(p32 + 512, lane);
            d1 += xf_p32_load8(p32 + 640, lane);
            d2 += xf_p32_load8(p32 + 768, lane);
            d3 += xf_p32_load8(p32 + 896, lane);
        }
        if (kslice_mode <= 2) {
            xf_p32_store8(p32 +   0, c0, lane);
            xf_p32_store8(p32 + 128, c1, lane);
            xf_p32_store8(p32 + 256, c2, lane);
            xf_p32_store8(p32 + 384, c3, lane);
            xf_p32_store8(p32 + 512, d0, lane);
            xf_p32_store8(p32 + 640, d1, lane);
            xf_p32_store8(p32 + 768, d2, lane);
            xf_p32_store8(p32 + 896, d3, lane);
            return;
        }
    }
    const float sv0 = (n0 + lane < n_cnt)      ? (float)Svh[n_begin + n0 + lane]      : 0.0f;
    const float sv1 = (n0 + 16 + lane < n_cnt) ? (float)Svh[n_begin + n0 + 16 + lane] : 0.0f;
    const int colx0 = col_off + n_begin + n0;
    const int colx1 = colx0 + 16;
    const int n_span = live1 ? 32 : 16;
    const float k_h128 = w_scale * INV_SQRT128_F32;
    const bool fast_cols = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) &&
                           ((n_cnt & 31) == 0) &&
                           (n_begin + n0 + n_span <= n_out) && (colx0 + n_span <= ldc);
    const bool ok0 = (n0 + lane < n_cnt) && (n_begin + n0 + lane < n_out) && (colx0 + lane < ldc);
    const bool ok1 = (n0 + 16 + lane < n_cnt) && (n_begin + n0 + 16 + lane < n_out) && (colx1 + lane < ldc);
    if (apply_out_h128 != 0) {
        const int g0_sg = sg_m * 4;
        XF_EPI_H128_PAIR(c0, d0, c1, d1,  0,  8, 1);
        XF_EPI_H128_PAIR(c2, d2, c3, d3, 16, 24, 0);
    } else if (live_m && live0) {
        XF_EPI_STORE8(convert_float8(c0), convert_float8(d0),  0, w_scale);
        XF_EPI_STORE8(convert_float8(c1), convert_float8(d1),  8, w_scale);
        XF_EPI_STORE8(convert_float8(c2), convert_float8(d2), 16, w_scale);
        XF_EPI_STORE8(convert_float8(c3), convert_float8(d3), 24, w_scale);
    }
}
#undef XF_DEFINE_GEMM_S8S8
#undef XF_GEMM_S8_BODY
#undef XF_EPI_H128_PAIR
#undef XF_EPI_STORE8
#undef XF_EPI_F8_TO_BF16
#undef XF_GEMM_S8_MAIN_LOOP
#ifndef XEFITQ_PORTABLE_CPU
#undef XF_DP_STEP64
#undef XF_DP_LDB
#undef XF_DP_AROW
#endif
#undef XF_EPI_BLOCK_WRITE8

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
// (C2b/C2c) High-Throughput VNNI Exact-FP16 XMX DPAS GEMM
//           Contiguous 512 B block_read8 on W_vnni + flat_u16_m32k16v2 on A_f16 +
//           3-barrier 16-row vectorized SLM H_128 epilogue -> ~1.7-1.9x faster than (C2)
//           with 0-ULP bit-identical FP32 DPAS accumulation order.
// ===========================================================================
#ifdef XEFITQ_PORTABLE_CPU
inline float8 xf_cpu_dpas_f16_vnni(
    __global const ushort *A_f16,
    __global const uint   *W_vnni,
    const int M, const int n_cnt, const int K,
    const int m0, const int n0, const int k0,
    const int lane, float8 acc
) {
    const int gn = n0 + lane;
    if (gn >= n_cnt) return acc;
    const int k16_tot = K >> 4;
    const int kt = k0 >> 4;
    __global const uint *wblk = W_vnni + ((long)(n0 >> 4) * k16_tot + kt) * 128L;
    float r[8] = { acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7 };
    for (int m_i = 0; m_i < 8; ++m_i) {
        const int gm = m0 + m_i;
        if (gm < M) {
            float s = r[m_i];
            __global const ushort *ap = A_f16 + (long)gm * K + k0;
            for (int d = 0; d < 8; ++d) {
                const half2 wh = as_half2(wblk[d * 16 + lane]);
                s += (float)as_half(ap[d * 2 + 0]) * (float)wh.x;
                s += (float)as_half(ap[d * 2 + 1]) * (float)wh.y;
            }
            r[m_i] = s;
        }
    }
    return (float8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}
#define XF_F16V_F8_TO_BF16(VEC, ARR) { \
    _Pragma("unroll") \
    for (int _e = 0; _e < 8; ++_e) (ARR)[_e] = xf_f32_to_bf16((VEC)[_e]); \
}
#define XF_F16V_BLOCK_WRITE8(COLX, ROW0, OB) { \
    for (int _rr = 0; _rr < 8; ++_rr) Y[(long)((ROW0) + _rr) * ldc + (COLX) + lane] = (OB)[_rr]; \
}
#define XF_F16V_BLOCK_WRITE8_PAIR32(COLX, ROW0, Y0, Y1) { \
    XF_F16V_BLOCK_WRITE8((COLX), (ROW0), (Y0)); \
    XF_F16V_BLOCK_WRITE8((COLX) + 16, (ROW0), (Y1)); \
}
#define XF_F16V_MAIN_LOOP() \
    if (live_m && live0) { \
        for (int k0 = 0; k0 < K; k0 += 32) { \
            f0 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 +  0, n0,   k0,      lane, f0); \
            f1 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 +  8, n0,   k0,      lane, f1); \
            f2 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 + 16, n0,   k0,      lane, f2); \
            f3 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 + 24, n0,   k0,      lane, f3); \
            g0 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 +  0, n1_s, k0,      lane, g0); \
            g1 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 +  8, n1_s, k0,      lane, g1); \
            g2 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 + 16, n1_s, k0,      lane, g2); \
            g3 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 + 24, n1_s, k0,      lane, g3); \
            f0 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 +  0, n0,   k0 + 16, lane, f0); \
            f1 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 +  8, n0,   k0 + 16, lane, f1); \
            f2 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 + 16, n0,   k0 + 16, lane, f2); \
            f3 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 + 24, n0,   k0 + 16, lane, f3); \
            g0 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 +  0, n1_s, k0 + 16, lane, g0); \
            g1 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 +  8, n1_s, k0 + 16, lane, g1); \
            g2 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 + 16, n1_s, k0 + 16, lane, g2); \
            g3 = xf_cpu_dpas_f16_vnni(A_f16, W_vnni, M, n_cnt, K, m0 + 24, n1_s, k0 + 16, lane, g3); \
        } \
    }
#else
#define XF_F16V_F8_TO_BF16(VEC, ARR) vstore8(intel_convert_bfloat168_as_ushort8((VEC)), 0, (ARR))
#define XF_F16V_BLOCK_WRITE8(COLX, ROW0, OB) \
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)((COLX), (ROW0)), (OB))
#define XF_F16V_BLOCK_WRITE8_PAIR32(COLX, ROW0, Y0, Y1) { \
    __global ushort *_yp = Y + (long)(ROW0) * (long)ldc + (COLX); \
    _Pragma("unroll") \
    for (int _r = 0; _r < 8; ++_r) { \
        intel_sub_group_block_write_us2(_yp + (long)_r * (long)ldc, (ushort2)((Y0)[_r], (Y1)[_r])); \
    } \
}
#define XF_F16V_LDB(WT, KT) as_int8(intel_sub_group_block_read8((WT) + (long)(KT) * 128L))
#ifdef XE_TARGET_DG2
#define XF_F16V_STEP32(KK) { \
    ushort _a0[64]; \
    intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)A_f16, K * 2, M, K * 2, (int2)((KK) * 32, m0), _a0); \
    const int8 _b00 = XF_F16V_LDB(wt0, (KK) * 2),     _b01 = XF_F16V_LDB(wt1, (KK) * 2); \
    const int8 _b10 = XF_F16V_LDB(wt0, (KK) * 2 + 1), _b11 = XF_F16V_LDB(wt1, (KK) * 2 + 1); \
    f0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[ 0])), _b00, f0); \
    g0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[ 0])), _b01, g0); \
    f1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[ 8])), _b00, f1); \
    g1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[ 8])), _b01, g1); \
    f2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[16])), _b00, f2); \
    g2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[16])), _b01, g2); \
    f3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[24])), _b00, f3); \
    g3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[24])), _b01, g3); \
    f0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[32])), _b10, f0); \
    g0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[32])), _b11, g0); \
    f1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[40])), _b10, f1); \
    g1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[40])), _b11, g1); \
    f2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[48])), _b10, f2); \
    g2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[48])), _b11, g2); \
    f3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[56])), _b10, f3); \
    g3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[56])), _b11, g3); \
}
#else
#define XF_F16V_AROW(XB, RB) as_short8(__builtin_shufflevector((XB), (XB), \
    8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, \
    8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))
#define XF_F16V_STEP32(KK) { \
    const xf_ushort64 _x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
        (long)A_f16, K * 2 - 1, M - 1, K * 2 - 1, (int2)((KK) * 32, m0)); \
    const int8 _b00 = XF_F16V_LDB(wt0, (KK) * 2),     _b01 = XF_F16V_LDB(wt1, (KK) * 2); \
    const int8 _b10 = XF_F16V_LDB(wt0, (KK) * 2 + 1), _b11 = XF_F16V_LDB(wt1, (KK) * 2 + 1); \
    f0 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 0), _b00, f0); \
    g0 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 0), _b01, g0); \
    f1 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 1), _b00, f1); \
    g1 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 1), _b01, g1); \
    f2 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 2), _b00, f2); \
    g2 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 2), _b01, g2); \
    f3 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 3), _b00, f3); \
    g3 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 3), _b01, g3); \
    f0 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 4), _b10, f0); \
    g0 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 4), _b11, g0); \
    f1 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 5), _b10, f1); \
    g1 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 5), _b11, g1); \
    f2 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 6), _b10, f2); \
    g2 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 6), _b11, g2); \
    f3 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 7), _b10, f3); \
    g3 = intel_sub_group_f16_f16_matrix_mad_k16(XF_F16V_AROW(_x, 7), _b11, g3); \
}
#endif
#define XF_F16V_MAIN_LOOP() \
    if (live_m && live0) { \
        const int k16_tot = K >> 4; \
        const int k32_tot = K >> 5; \
        const int stride_b = K * 2; \
        __global const uint *wt0 = W_vnni + (long)(n0   >> 4) * k16_tot * 128L; \
        __global const uint *wt1 = W_vnni + (long)(n1_s >> 4) * k16_tot * 128L; \
        if (k32_tot > 0) { \
            if (sg_n == 0) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_f16, stride_b, M, stride_b, (int2)(0, m0)); \
                if (k32_tot > 1) intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_f16, stride_b, M, stride_b, (int2)(32, m0)); \
            } \
            if (sg_m == 0) { \
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, k16_tot * 8, 64, (int2)(0, 0)); \
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, k16_tot * 8, 64, (int2)(0, 0)); \
                if (k32_tot > 1) { \
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, k16_tot * 8, 64, (int2)(0, 16)); \
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, k16_tot * 8, 64, (int2)(0, 16)); \
                } \
            } \
        } \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kk = 0; kk < k32_tot; ++kk) { \
            if (kk + 2 < k32_tot) { \
                const int kp = kk + 2; \
                if (sg_n == 0) { \
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_f16, stride_b, M, stride_b, (int2)(kp * 32, m0)); \
                } \
                if (sg_m == 0) { \
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt0, 64, k16_tot * 8, 64, (int2)(0, kp * 16)); \
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)wt1, 64, k16_tot * 8, 64, (int2)(0, kp * 16)); \
                } \
            } \
            XF_F16V_STEP32(kk); \
        } \
    }
#endif

#define XF_F16V_STORE8(H0, H1, ROFF, KSC) { \
    const float _sc0 = (KSC) * sv0; \
    const float _sc1 = (KSC) * sv1; \
    if (fast_cols && (m0 + 32 <= M)) { \
        const float8 _a = (H0) * _sc0; \
        const float8 _b = (H1) * _sc1; \
        ushort _y0[8], _y1[8]; \
        XF_F16V_F8_TO_BF16(_a, _y0); \
        XF_F16V_F8_TO_BF16(_b, _y1); \
        if (live1) { \
            XF_F16V_BLOCK_WRITE8_PAIR32(colx0, m0 + (ROFF), _y0, _y1); \
        } else { \
            XF_F16V_BLOCK_WRITE8(colx0, m0 + (ROFF), _y0); \
        } \
    } else { \
        _Pragma("unroll") \
        for (int _e = 0; _e < 8; ++_e) { \
            const int _gm = m0 + (ROFF) + _e; \
            if (_gm < M) { \
                const long _row_off = (long)_gm * ldc; \
                if (ok0) { \
                    const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx0 + lane]) : 0.0f; \
                    Y[_row_off + colx0 + lane] = xf_f32_to_bf16((H0)[_e] * _sc0 + _r); \
                } \
                if (ok1) { \
                    const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx1 + lane]) : 0.0f; \
                    Y[_row_off + colx1 + lane] = xf_f32_to_bf16((H1)[_e] * _sc1 + _r); \
                } \
            } \
        } \
    } \
}

#define XF_F16V_EPI_H128_PAIR(FA, GA, FB, GB, ROFF0, ROFF1, TAIL_BAR) { \
    xf_slm_put8(&slm_epi[sg][0][0][0], xf_fwht16_f8((FA) + (GA), lane), lane); \
    xf_slm_put8(&slm_epi[sg][1][0][0], xf_fwht16_f8((FA) - (GA), lane), lane); \
    xf_slm_put8(&slm_epi[sg][2][0][0], xf_fwht16_f8((FB) + (GB), lane), lane); \
    xf_slm_put8(&slm_epi[sg][3][0][0], xf_fwht16_f8((FB) - (GB), lane), lane); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (live_m && live0) { \
        const float8 _h00 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][0][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][0][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][0][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][0][0][0], lane), sg_n); \
        const float8 _h01 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][1][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][1][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][1][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][1][0][0], lane), sg_n); \
        XF_F16V_STORE8(_h00, _h01, ROFF0, k_h128); \
        const float8 _h10 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][2][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][2][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][2][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][2][0][0], lane), sg_n); \
        const float8 _h11 = xf_h4_f8( \
            xf_slm_get8(&slm_epi[g0_sg + 0][3][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 1][3][0][0], lane), \
            xf_slm_get8(&slm_epi[g0_sg + 2][3][0][0], lane), xf_slm_get8(&slm_epi[g0_sg + 3][3][0][0], lane), sg_n); \
        XF_F16V_STORE8(_h10, _h11, ROFF1, k_h128); \
    } \
    if (TAIL_BAR) barrier(CLK_LOCAL_MEM_FENCE); \
}

#define XF_DEFINE_GEMM_F16_VNNI(KNAME, SG_M, WG_SIZE) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(WG_SIZE, 1, 1))) \
__kernel void KNAME( \
    __global const ushort *__restrict A_f16,      \
    __global const uint   *__restrict W_vnni,     \
    __global const half   *__restrict Svh,        \
    __global const ushort *__restrict Res_bf16,   \
    __global ushort       *__restrict Y,          \
    const int M,                                  \
    const int n_cnt,                              \
    const int K,                                  \
    const int n_begin,                            \
    const int ldc,                                \
    const int col_off,                            \
    const int n_out,                              \
    const float w_scale,                          \
    const int apply_out_h128,                     \
    const int has_residual                        \
) { \
    __local uint slm_epi[(SG_M) * 4][4][8][16]; \
    const int gx_tot = (int)get_num_groups(0); \
    const int gy_tot = (int)get_num_groups(1); \
    int wg_x = (int)get_group_id(0); \
    int wg_y = (int)get_group_id(1); \
    if (gx_tot > 1) { \
        const int lin_wg = wg_y * gx_tot + wg_x; \
        const int panel_n = 8; \
        const int wg_per_panel = panel_n * gy_tot; \
        const int panel_id = lin_wg / wg_per_panel; \
        const int rem      = lin_wg - panel_id * wg_per_panel; \
        const int first_nx = panel_id * panel_n; \
        const int pn_w     = min(panel_n, gx_tot - first_nx); \
        wg_y = rem / pn_w; \
        wg_x = first_nx + (rem - wg_y * pn_w); \
    } \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int sg_m = sg >> 2; \
    const int sg_n = sg & 3; \
    const int m0   = wg_y * ((SG_M) * 32) + sg_m * 32; \
    const int n0   = wg_x * 128 + sg_n * 32; \
    const bool live_m = (m0 < M); \
    const bool live0  = (n0 < n_cnt); \
    const bool live1  = (n0 + 16 < n_cnt); \
    const int  n1_s   = live1 ? (n0 + 16) : n0; \
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f); \
    float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f); \
    XF_F16V_MAIN_LOOP(); \
    const float sv0 = (n0 + lane < n_cnt)      ? (float)Svh[n_begin + n0 + lane]      : 0.0f; \
    const float sv1 = (n0 + 16 + lane < n_cnt) ? (float)Svh[n_begin + n0 + 16 + lane] : 0.0f; \
    const int colx0 = col_off + n_begin + n0; \
    const int colx1 = colx0 + 16; \
    const int n_span = live1 ? 32 : 16; \
    const float k_h128 = w_scale * INV_SQRT128_F32; \
    const bool fast_cols = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                           ((n_cnt & 31) == 0) && \
                           (n_begin + n0 + n_span <= n_out) && (colx0 + n_span <= ldc); \
    const bool ok0 = (n0 + lane < n_cnt) && (n_begin + n0 + lane < n_out) && (colx0 + lane < ldc); \
    const bool ok1 = (n0 + 16 + lane < n_cnt) && (n_begin + n0 + 16 + lane < n_out) && (colx1 + lane < ldc); \
    if (apply_out_h128 != 0) { \
        const int g0_sg = sg_m * 4; \
        XF_F16V_EPI_H128_PAIR(f0, g0, f1, g1,  0,  8, 1); \
        XF_F16V_EPI_H128_PAIR(f2, g2, f3, g3, 16, 24, 0); \
    } else if (live_m && live0) { \
        XF_F16V_STORE8(f0, g0,  0, w_scale); \
        XF_F16V_STORE8(f1, g1,  8, w_scale); \
        XF_F16V_STORE8(f2, g2, 16, w_scale); \
        XF_F16V_STORE8(f3, g3, 24, w_scale); \
    } \
}

// (C2b) High-throughput VNNI Exact-FP16 XMX DPAS GEMM (256M x 128N, Local=512, 8x4 SGs)
XF_DEFINE_GEMM_F16_VNNI(xefitq_v4_gemm_f16_vnni_32x32_h128_epilogue, 8, 512)

// (C2c) Small-grid companion VNNI Exact-FP16 XMX DPAS GEMM (128M x 128N, Local=256, 4x4 SGs)
XF_DEFINE_GEMM_F16_VNNI(xefitq_v4_gemm_f16_vnni_128x128_h128_epilogue, 4, 256)

#undef XF_DEFINE_GEMM_F16_VNNI
#undef XF_F16V_EPI_H128_PAIR
#undef XF_F16V_STORE8
#undef XF_F16V_MAIN_LOOP
#ifndef XEFITQ_PORTABLE_CPU
#undef XF_F16V_STEP32
#ifndef XE_TARGET_DG2
#undef XF_F16V_AROW
#endif
#undef XF_F16V_LDB
#endif
#undef XF_F16V_BLOCK_WRITE8_PAIR32
#undef XF_F16V_BLOCK_WRITE8
#undef XF_F16V_F8_TO_BF16

// ===========================================================================
// (D) Direct-Register W_trellis -> s8 DPAS Bridge (M = 16..64 medium batch)
//     Local=128 (1x8 SGs = 32Mx16N/SG = 32Mx128N/WG -> 0 B spill, ZERO L2-strip,
//     ZERO SLM LUT). Unpacks two adjacent K=16 tiles straight into VNNI int8 B-operand
//     in registers using 0x3600 + sub_group_shuffle_xor(..., 1) + 3-stage lane butterfly.
//
// Grid: (ceil(N / 128), ceil(M / 32), 1), Local: (128, 1, 1). Requires K % 32 == 0.
// ===========================================================================
// xf_rotl4_lane is defined in Section (B) above.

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

// ===========================================================================
// H2 Multi-WG Exact FP16 Activation Rotation Kernels (0 B SLM, 0 barriers, 0-ULP)
//   Eliminates small-M GPU starvation (2 WGs -> 32..312 WGs) across Qwen4 & Muse.
// ===========================================================================

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_rot_f16_multi2_mwg_h2(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global ushort       *__restrict Out0_f16,
    __global ushort       *__restrict Out1_f16,
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1,
    const int h_mode
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int n128   = K >> 7;
    const int tid_sg = (int)get_group_id(0) * 8 + sg;
    const int r      = tid_sg / n128;
    if (r >= M) return;
    const int k0     = (tid_sg - r * n128) << 7;
    const long off   = (long)r * (long)K + (long)k0;

    float sv0[8], sv1[8], xf[8];
    xf_load_suh_f8(Suh0, k0, use_suh0, lane, sv0);
    xf_load_suh_f8(Suh1, k0, use_suh1, lane, sv1);
    const ushort8 xr = xf_sg_load_us8(X_bf16 + off, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) xf[j] = xf_bf16_to_f32(xr[j]);
    xf_rot_f16_branch_row(xf, sv0, Out0_f16 + off, h_mode, lane);
    xf_rot_f16_branch_row(xf, sv1, Out1_f16 + off, h_mode, lane);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_prefill_rot_f16_multi3_mwg_h2(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global const ushort *__restrict Suh2,
    __global ushort       *__restrict Out0_f16,
    __global ushort       *__restrict Out1_f16,
    __global ushort       *__restrict Out2_f16,
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1,
    const int use_suh2,
    const int h_mode
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int n128   = K >> 7;
    const int tid_sg = (int)get_group_id(0) * 8 + sg;
    const int r      = tid_sg / n128;
    if (r >= M) return;
    const int k0     = (tid_sg - r * n128) << 7;
    const long off   = (long)r * (long)K + (long)k0;

    float sv0[8], sv1[8], sv2[8], xf[8];
    xf_load_suh_f8(Suh0, k0, use_suh0, lane, sv0);
    xf_load_suh_f8(Suh1, k0, use_suh1, lane, sv1);
    xf_load_suh_f8(Suh2, k0, use_suh2, lane, sv2);
    const ushort8 xr = xf_sg_load_us8(X_bf16 + off, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) xf[j] = xf_bf16_to_f32(xr[j]);
    xf_rot_f16_branch_row(xf, sv0, Out0_f16 + off, h_mode, lane);
    xf_rot_f16_branch_row(xf, sv1, Out1_f16 + off, h_mode, lane);
    xf_rot_f16_branch_row(xf, sv2, Out2_f16 + off, h_mode, lane);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_muse_rot_f16_multi4_mwg_h2(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global const ushort *__restrict Suh2,
    __global const ushort *__restrict Suh3,
    __global ushort       *__restrict Out0_f16,
    __global ushort       *__restrict Out1_f16,
    __global ushort       *__restrict Out2_f16,
    __global ushort       *__restrict Out3_f16,
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1,
    const int use_suh2,
    const int use_suh3,
    const int h_mode
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int n128   = K >> 7;
    const int tid_sg = (int)get_group_id(0) * 8 + sg;
    const int r      = tid_sg / n128;
    if (r >= M) return;
    const int k0     = (tid_sg - r * n128) << 7;
    const long off   = (long)r * (long)K + (long)k0;

    float sv[8], xf[8];
    const ushort8 xr = xf_sg_load_us8(X_bf16 + off, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) xf[j] = xf_bf16_to_f32(xr[j]);
    xf_load_suh_f8(Suh0, k0, use_suh0, lane, sv); xf_rot_f16_branch_row(xf, sv, Out0_f16 + off, h_mode, lane);
    xf_load_suh_f8(Suh1, k0, use_suh1, lane, sv); xf_rot_f16_branch_row(xf, sv, Out1_f16 + off, h_mode, lane);
    xf_load_suh_f8(Suh2, k0, use_suh2, lane, sv); xf_rot_f16_branch_row(xf, sv, Out2_f16 + off, h_mode, lane);
    xf_load_suh_f8(Suh3, k0, use_suh3, lane, sv); xf_rot_f16_branch_row(xf, sv, Out3_f16 + off, h_mode, lane);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_muse_attn_sigmoid_gate_rot_f16_mwg_h2(
    __global const ushort *__restrict Attn_bf16,
    __global const ushort *__restrict Gate_bf16,
    __global const ushort *__restrict Suh,
    __global ushort       *__restrict Out_f16,
    const int M,
    const int K,
    const int use_suh,
    const int h_mode
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int n128   = K >> 7;
    const int tid_sg = (int)get_group_id(0) * 8 + sg;
    const int r      = tid_sg / n128;
    if (r >= M) return;
    const int k0     = (tid_sg - r * n128) << 7;
    const long off   = (long)r * (long)K + (long)k0;

    float sv[8], xf[8];
    xf_load_suh_f8(Suh, k0, use_suh, lane, sv);
    const ushort8 ar = xf_sg_load_us8(Attn_bf16 + off, lane);
    const ushort8 gr = xf_sg_load_us8(Gate_bf16 + off, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = xf_bf16_to_f32(ar[j]);
        const float g = xf_bf16_to_f32(gr[j]);
        const float y = a / (1.0f + exp(-g));
        xf[j] = xf_bf16_to_f32(xf_f32_to_bf16(y));
    }
    xf_rot_f16_branch_row(xf, sv, Out_f16 + off, h_mode, lane);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_muse_silu_mul_rot_f16_mwg_h2(
    __global const ushort *__restrict Gate_bf16,
    __global const ushort *__restrict Up_bf16,
    __global const ushort *__restrict Suh,
    __global ushort       *__restrict Out_f16,
    const int M,
    const int K,
    const int row_stride,
    const int use_suh,
    const int h_mode
) {
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int n128   = K >> 7;
    const int tid_sg = (int)get_group_id(0) * 8 + sg;
    const int r      = tid_sg / n128;
    if (r >= M) return;
    const int k0      = (tid_sg - r * n128) << 7;
    const long in_off = (long)r * (long)row_stride + (long)k0;
    const long o_off  = (long)r * (long)K + (long)k0;

    float sv[8], xf[8];
    xf_load_suh_f8(Suh, k0, use_suh, lane, sv);
    const ushort8 gr = xf_sg_load_us8(Gate_bf16 + in_off, lane);
    const ushort8 ur = xf_sg_load_us8(Up_bf16 + in_off, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = xf_bf16_to_f32(gr[j]);
        const float u = xf_bf16_to_f32(ur[j]);
        const float y = (g / (1.0f + exp(-g))) * u;
        xf[j] = xf_bf16_to_f32(xf_f32_to_bf16(y));
    }
    xf_rot_f16_branch_row(xf, sv, Out_f16 + o_off, h_mode, lane);
}



