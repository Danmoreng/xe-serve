// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Sprint K4-A: GPU-Driven Zero-Sync Grouped MoE KroQ (XeFITQ v4.1) Kernels.
//
// Targets (pure 128-GRF, 0 B spill on bmg_g21 & bmg_g31, 0 FP64 in portable SPIR-V):
//   - Intel Arc Pro B70 / B65 (bmg_g31): 32 Xe-cores, 128-GRF = 2,048 HW threads.
//   - Intel Arc B580 / B60 / B50 (bmg_g21): 20 Xe-cores, 128-GRF = 1,280 HW threads.
//
// Kernels (4 total):
//   1. xefitq_v4_moe_grouped_m1_gateup_silu : Single GPU dispatch for all P=top_k active
//      experts (gy = P, reads d_topk_ids[p] directly on GPU, zero host sync, L0 Graph safe).
//      Computes gate(x), up(x), and SiLU(gate) * up fused in registers/SLM.
//   2. xefitq_v4_moe_grouped_m1_down        : Single GPU dispatch for all P=top_k active
//      experts (gy = P, reads d_topk_ids[p] directly on GPU, zero host sync, L0 Graph safe).
//      Computes down(d_exp_act[p]) -> d_exp_out[p, H] (zeros unowned EP rows).
//   3. xefitq_v4_moe_repack_silu_mul        : Fused flat [n, I] gate + [n, I] up -> [n, I]
//      SiLU(gate)*up without intermediate repack D2D copies (M > 1 MoE).
//   4. xefitq_v4_moe_scatter_rows           : Batched GPU row scatter d_src[r] -> d_dst[d_dst_idx[r]]
//      eliminating per-row l0_.d2d() loops (M > 1 MoE).

#pragma OPENCL FP_CONTRACT OFF
#ifdef cl_ext_float_atomics
#pragma OPENCL EXTENSION cl_ext_float_atomics : enable
#endif
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

inline void xm_atomic_add_f32(__global float *addr, const float val) {
#if defined(__opencl_c_ext_fp32_global_atomic_add)
    atomic_fetch_add_explicit((volatile __global atomic_float *)addr, val,
                              memory_order_relaxed, memory_scope_device);
#else
    volatile __global atomic_uint *u = (volatile __global atomic_uint *)addr;
    uint expected = atomic_load_explicit(u, memory_order_relaxed, memory_scope_device);
    while (!atomic_compare_exchange_weak_explicit(
        u, &expected, as_uint(as_float(expected) + val),
        memory_order_relaxed, memory_order_relaxed, memory_scope_device)) {}
#endif
}

typedef ushort xm_ushort64 __attribute__((ext_vector_type(64)));
typedef ushort xm_ushort32 __attribute__((ext_vector_type(32)));
#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
xm_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
    long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
xm_ushort32 __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
uint8 __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
uint4 __builtin_IB_subgroup_block_read_flat_u32_m4k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif
#define XM_SHUF8(XB, RB) as_short8(__builtin_shufflevector((XB), (XB), \
    8*(RB), 8*(RB)+1, 8*(RB)+2, 8*(RB)+3, 8*(RB)+4, 8*(RB)+5, 8*(RB)+6, 8*(RB)+7))

// Normative XeTrellis-v4 / EXL3-mul1 constants (normal binary16 / FP32)
#define XM_MUL1_MULT        0x83DCD12Du
#define XM_C_MUL1_F32       0.00676727294921875f
#define XM_BIAS_D_MUL1_F32  (-56771.453125f)
#define XM_CUBIC_C0_F32     0.94775390625f
#define XM_CUBIC_C1_F32     0.0189361572265625f

#define XM_INV_SQRT16       0.25f
#define XM_INV_SQRT128      0.08838834764831845f

// Per-projection flags packed in XeFitqV4MoeExpertDevMeta::{gate,up,down}_flags
#define XF_MOE_FLAG_IS_B18        (1u << 0)
#define XF_MOE_FLAG_H_IN_SHIFT    1u
#define XF_MOE_FLAG_H_OUT_SHIFT   3u
#define XF_MOE_FLAG_USE_SUH_SHIFT 5u
#define XF_MOE_FLAG_SHARE_GU_SUH  (1u << 7)
#define XF_MOE_FLAG_W_2D_LAYOUT   (1u << 8)
#define XF_MOE_FLAG_EXACT_FP16    (1u << 9)

// Exact 64-byte ABI matching C++ xe2::XeFitqV4MoeExpertDevMeta
typedef struct XeFitqV4MoeExpertDevMeta {
    uint  gate_off;
    uint  up_off;
    uint  down_off;
    uint  gate_n16;
    uint  gate_mask16;
    uint  up_n16;
    uint  up_mask16;
    uint  down_n16;
    uint  down_mask16;
    uint  gate_flags;
    uint  up_flags;
    uint  down_flags;
    float gate_g;
    float up_g;
    float down_g;
    uint  pad;
} XeFitqV4MoeExpertDevMeta;

inline ushort xm_f32_to_bf16_rne(const float f) {
    const uint u = as_uint(f);
    const uint round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)((u + round_bias) >> 16);
}

inline float xm_bf16_to_f32(const ushort b) {
    return as_float(((uint)b) << 16);
}

inline uint xm_shfl_prev_u32(const uint cur, const uint wrap_lane15, const int lane) {
    const uint up = sub_group_shuffle_up(cur, 1u);
    return select(up, wrap_lane15, lane == 0);
}

inline float xm_fwht16_lane(float x, const int lane) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x;
}

inline float xm_fwht16_fast(float x, const uint m1, const uint m2, const uint m4, const uint m8) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = as_float(as_uint(x) ^ m1) + o;
    o = sub_group_shuffle_xor(x, 2); x = as_float(as_uint(x) ^ m2) + o;
    o = sub_group_shuffle_xor(x, 4); x = as_float(as_uint(x) ^ m4) + o;
    o = sub_group_shuffle_xor(x, 8); x = as_float(as_uint(x) ^ m8) + o;
    return x;
}

inline void xm_fwht8_rows(float v[8]) {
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
        v[j] = (a + b) * XM_INV_SQRT128;
        v[j + 4] = (a - b) * XM_INV_SQRT128;
    }
}

inline void xm_fwht128_sg16(float v[8], const int lane) {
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
    xm_fwht8_rows(v);
}

inline float xm_h8_row(const float s0, const float s1, const float s2, const float s3,
                       const float s4, const float s5, const float s6, const float s7,
                       const int n_grp) {
    const float a0 = s0 + ((n_grp & 1) ? -s1 : s1);
    const float a1 = s2 + ((n_grp & 1) ? -s3 : s3);
    const float a2 = s4 + ((n_grp & 1) ? -s5 : s5);
    const float a3 = s6 + ((n_grp & 1) ? -s7 : s7);
    const float b0 = a0 + ((n_grp & 2) ? -a1 : a1);
    const float b1 = a2 + ((n_grp & 2) ? -a3 : a3);
    return (b0 + ((n_grp & 4) ? -b1 : b1)) * XM_INV_SQRT128;
}

#define XM_C_H_BITS         0x1EEEu
#define XM_D_H_BITS         0xC931u
#define XM_CUBIC_C0_H_BITS  0x3B95u
#define XM_CUBIC_C1_H_BITS  0x24D9u

inline uint xm_bsum_b16_6400(const ushort s) {
    return dot_acc_sat(as_uchar4((uint)s * XM_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
}

inline uint xm_bsum_b18_6400(const uint s18) {
    return dot_acc_sat(as_uchar4((s18 & 0x3FFFFu) * XM_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
}

inline float xm_cubic02_f16_from_b6400(const uint b6400) {
    const half t = fma(as_half((ushort)b6400), as_half((ushort)XM_C_H_BITS), as_half((ushort)XM_D_H_BITS));
    const half y = t * fma(as_half((ushort)XM_CUBIC_C1_H_BITS), t * t, as_half((ushort)XM_CUBIC_C0_H_BITS));
    return (float)y;
}

inline uint xm_bsum_b16_fp32_bias(const ushort s) {
    return dot_acc_sat(as_uchar4((uint)s * XM_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x4B000000u);
}

// 3-op algebraically folded cubic_warp(0.02) matching xefitq_v4_decode.cl Wave 8:
//   t_tilde = fma(bf, ct, dt) = sqrt(c1/c0) * t,  w = alpha * fma(t_tilde, t_tilde * t_tilde, t_tilde)
// Global minimax float32 constants across all 1021 bsum values [0..1020]:
//   max_abs_err = 1.92e-4, rms_err = 7.58e-5 (10x tighter than normative cubic02_f16: max 1.91e-3).
#define XM_FOLD3_C_F32   0.0009569108951836824f
#define XM_FOLD3_D_F32   (-8027.638671875f)
#define XM_FOLD3_ALPHA   6.701884746551514f

inline float xm_cubic02_f32_from_s16(const ushort s) {
    const float bf = as_float(xm_bsum_b16_fp32_bias(s));
    const float t  = fma(bf, XM_FOLD3_C_F32, XM_FOLD3_D_F32);
    return fma(t, t * t, t);
}

// Pure-FP32 2D-block-read / canonical-bijection K=4 tile MAC with dual (acc_e, acc_o) chains:
// matches xm_accum_kblk's exact IEEE-754 summation order (0,1,8,9,2,3,10,11 & 4,5,12,13,6,7,14,15)
// for 0-ULP bit-exact parity AND 2x FMA ILP!
inline void xm_dec_tile_k4_w2d_f32(const uint2 raw, const ushort x_h, float *acc_e, float *acc_o, const int lane) {
    const int  ch   = lane >> 3;
    const uint px   = sub_group_shuffle_xor(raw.x, 8u);
    const uint py   = sub_group_shuffle_xor(raw.y, 8u);
    const uint ry_o = (ch == 0) ? py : raw.y;
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev_ry = select(sub_group_shuffle_up(ry_o, 1u), sub_group_broadcast(raw.y, 15u), (lane & 7) == 0);
#else
    const uint prev_ry = intel_sub_group_shuffle_up(ry_o, ry_o, 1u);
#endif
    const ushort2 hx = as_ushort2(raw.x), hy = as_ushort2(raw.y);
    const ushort2 hpx = as_ushort2(px),   hpy = as_ushort2(py);
    const ushort2 hpr = as_ushort2(prev_ry);
    const uint v0_e = as_uint((ushort2)((ch == 0) ? hx.s0  : hpx.s1, (ch == 0) ? hpr.s1 : hpx.s0));
    const uint v1_e = as_uint((ushort2)((ch == 0) ? hy.s0  : hpy.s1, (ch == 0) ? hx.s1  : hpy.s0));
    const uint v0_o = as_uint((ushort2)((ch == 0) ? hpx.s0 : hx.s1,  (ch == 0) ? hy.s1  : hx.s0));
    const uint v1_o = as_uint((ushort2)((ch == 0) ? hpy.s0 : hy.s1,  (ch == 0) ? hpx.s1 : hy.s0));
    const float xf = (float)as_half(x_h);
    float ae = *acc_e, ao = *acc_o;
    ae = fma(xm_cubic02_f32_from_s16((ushort)(v0_e >> 12)), sub_group_broadcast(xf,  0u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(v0_o >> 12)), sub_group_broadcast(xf,  4u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(v0_e >>  8)), sub_group_broadcast(xf,  1u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(v0_o >>  8)), sub_group_broadcast(xf,  5u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(v0_e >>  4)), sub_group_broadcast(xf,  8u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(v0_o >>  4)), sub_group_broadcast(xf, 12u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(v0_e >>  0)), sub_group_broadcast(xf,  9u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(v0_o >>  0)), sub_group_broadcast(xf, 13u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(v1_e >> 12)), sub_group_broadcast(xf,  2u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(v1_o >> 12)), sub_group_broadcast(xf,  6u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(v1_e >>  8)), sub_group_broadcast(xf,  3u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(v1_o >>  8)), sub_group_broadcast(xf,  7u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(v1_e >>  4)), sub_group_broadcast(xf, 10u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(v1_o >>  4)), sub_group_broadcast(xf, 14u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(v1_e >>  0)), sub_group_broadcast(xf, 11u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(v1_o >>  0)), sub_group_broadcast(xf, 15u), ao);
    *acc_e = ae; *acc_o = ao;
}

// Pure-FP32 2D-block-read / canonical-bijection K=3 tile MAC with dual (acc_e, acc_o) chains (0-ULP bit-exact + 2x ILP!)
inline void xm_dec_tile_k3_t012_w2d_f32(const uint t0, const uint t1, const uint t2, const ushort x_h, float *acc_e, float *acc_o, const int lane) {
    const int  ch   = lane >> 3;
    const uint u2_o = t2 >> 16;
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev_e = select(sub_group_shuffle_up(u2_o, 1u), sub_group_broadcast(u2_o, 7u), (lane & 7) == 0);
#else
    const uint prev_e = intel_sub_group_shuffle_up(u2_o, u2_o, 1u);
#endif
    const uint u0_e = t0 & 0xFFFFu, u1_e = t0 >> 16;
    const uint u2_e = t1 & 0xFFFFu, u0_o = t1 >> 16;
    const uint u1_o = t2 & 0xFFFFu;
    const uint hi_e = (prev_e << 16) | u0_e;
    const uint lo_e = (u1_e << 16) | u2_e;
    const uint a_e  = (ch == 0) ? hi_e : ((hi_e << 12) | (lo_e >> 20));
    const uint b_e  = (ch == 0) ? ((hi_e << 20) | (lo_e >> 12)) : lo_e;
    const uint hi_o = (u2_e << 16) | u0_o;
    const uint lo_o = (u1_o << 16) | u2_o;
    const uint a_o  = (ch == 0) ? hi_o : ((hi_o << 12) | (lo_o >> 20));
    const uint b_o  = (ch == 0) ? ((hi_o << 20) | (lo_o >> 12)) : lo_o;
    const float xf = (float)as_half(x_h);
    float ae = *acc_e, ao = *acc_o;
    ae = fma(xm_cubic02_f32_from_s16((ushort)(a_e >> 13)), sub_group_broadcast(xf,  0u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(a_o >> 13)), sub_group_broadcast(xf,  4u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(a_e >> 10)), sub_group_broadcast(xf,  1u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(a_o >> 10)), sub_group_broadcast(xf,  5u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(a_e >>  7)), sub_group_broadcast(xf,  8u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(a_o >>  7)), sub_group_broadcast(xf, 12u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(a_e >>  4)), sub_group_broadcast(xf,  9u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(a_o >>  4)), sub_group_broadcast(xf, 13u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(b_e >>  9)), sub_group_broadcast(xf,  2u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(b_o >>  9)), sub_group_broadcast(xf,  6u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(b_e >>  6)), sub_group_broadcast(xf,  3u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(b_o >>  6)), sub_group_broadcast(xf,  7u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(b_e >>  3)), sub_group_broadcast(xf, 10u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(b_o >>  3)), sub_group_broadcast(xf, 14u), ao);
    ae = fma(xm_cubic02_f32_from_s16((ushort)(b_e >>  0)), sub_group_broadcast(xf, 11u), ae);
    ao = fma(xm_cubic02_f32_from_s16((ushort)(b_o >>  0)), sub_group_broadcast(xf, 15u), ao);
    *acc_e = ae; *acc_o = ao;
}

// Canonical raw-layout K=4 / K=3 128-element K-block MACs (exact bijection to W2D, 0 SLM, used by folded shared expert & non-W2D fallback)
inline void xm_dec_step_k4_blk_raw(
    __global const uchar *__restrict w_p,
    const int tiles_n, const int tn, const int blk,
    const ushort8 xraw, float *acc_e, float *acc_o, const int lane
) {
    const long tw_step = (long)tiles_n * 32L;
    const size_t pair_idx = (size_t)(((lane & 7) << 1) | (lane >> 3));
    __global const uint *tw = (__global const uint *)w_p + ((long)(blk << 3) * (long)tiles_n + (long)tn) * 32L;
    xm_dec_tile_k4_w2d_f32(vload2(pair_idx, tw),               xraw.s0, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32(vload2(pair_idx, tw + 1L * tw_step), xraw.s1, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32(vload2(pair_idx, tw + 2L * tw_step), xraw.s2, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32(vload2(pair_idx, tw + 3L * tw_step), xraw.s3, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32(vload2(pair_idx, tw + 4L * tw_step), xraw.s4, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32(vload2(pair_idx, tw + 5L * tw_step), xraw.s5, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32(vload2(pair_idx, tw + 6L * tw_step), xraw.s6, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32(vload2(pair_idx, tw + 7L * tw_step), xraw.s7, acc_e, acc_o, lane);
}

inline void xm_dec_step_k3_tile_raw(
    __global const uint *__restrict tw, const int lane_off, const int ch,
    const ushort x_h, float *acc_e, float *acc_o, const int lane
) {
    const uint r0 = tw[lane_off];
    const uint r1 = tw[lane_off + 1];
    const uint p0 = sub_group_shuffle_xor(r0, 8u);
    const uint p1 = sub_group_shuffle_xor(r1, 8u);
    xm_dec_tile_k3_t012_w2d_f32((ch == 0) ? r0 : p0, (ch == 0) ? r1 : r0, (ch == 0) ? p1 : r1,
                                x_h, acc_e, acc_o, lane);
}

inline void xm_dec_step_k3_blk_raw(
    __global const uchar *__restrict w_p,
    const int tiles_n, const int tn, const int blk,
    const ushort8 xraw, float *acc_e, float *acc_o, const int lane
) {
    const long tw_step = (long)tiles_n * 24L;
    const int lane_off = (lane & 7) * 3 + (lane >> 3);
    const int ch       = lane >> 3;
    __global const uint *tw = (__global const uint *)w_p + ((long)(blk << 3) * (long)tiles_n + (long)tn) * 24L;
    xm_dec_step_k3_tile_raw(tw,               lane_off, ch, xraw.s0, acc_e, acc_o, lane);
    xm_dec_step_k3_tile_raw(tw + 1L * tw_step, lane_off, ch, xraw.s1, acc_e, acc_o, lane);
    xm_dec_step_k3_tile_raw(tw + 2L * tw_step, lane_off, ch, xraw.s2, acc_e, acc_o, lane);
    xm_dec_step_k3_tile_raw(tw + 3L * tw_step, lane_off, ch, xraw.s3, acc_e, acc_o, lane);
    xm_dec_step_k3_tile_raw(tw + 4L * tw_step, lane_off, ch, xraw.s4, acc_e, acc_o, lane);
    xm_dec_step_k3_tile_raw(tw + 5L * tw_step, lane_off, ch, xraw.s5, acc_e, acc_o, lane);
    xm_dec_step_k3_tile_raw(tw + 6L * tw_step, lane_off, ch, xraw.s6, acc_e, acc_o, lane);
    xm_dec_step_k3_tile_raw(tw + 7L * tw_step, lane_off, ch, xraw.s7, acc_e, acc_o, lane);
}

#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
inline void xm_dec_step_k4_blk_w2d(
    __global const uchar *__restrict w_p,
    const int w_wb, const int w_rows, const int w_x0, const int blk,
    const ushort8 xraw, float *acc_e, float *acc_o, const int lane
) {
    const uint8 wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(
        (long)w_p, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, blk * 16));
    xm_dec_tile_k4_w2d_f32((uint2)(wa.s0, wa.s1), xraw.s0, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32((uint2)(wa.s2, wa.s3), xraw.s1, acc_e, acc_o, lane);
    const uint8 wb = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(
        (long)w_p, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, blk * 16 + 8));
    xm_dec_tile_k4_w2d_f32((uint2)(wa.s4, wa.s5), xraw.s2, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32((uint2)(wa.s6, wa.s7), xraw.s3, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32((uint2)(wb.s0, wb.s1), xraw.s4, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32((uint2)(wb.s2, wb.s3), xraw.s5, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32((uint2)(wb.s4, wb.s5), xraw.s6, acc_e, acc_o, lane);
    xm_dec_tile_k4_w2d_f32((uint2)(wb.s6, wb.s7), xraw.s7, acc_e, acc_o, lane);
}

inline void xm_dec_step_k3_pair_w2d(
    const uint w0, const uint w1, const uint w2,
    const ushort xa, const ushort xb, float *acc_e, float *acc_o, const int lane
) {
    const int ch = lane >> 3;
    const uint p0 = sub_group_shuffle_xor(w0, 8u);
    const uint p1 = sub_group_shuffle_xor(w1, 8u);
    const uint p2 = sub_group_shuffle_xor(w2, 8u);
    xm_dec_tile_k3_t012_w2d_f32((ch == 0) ? w0 : p0, (ch == 0) ? w1 : p1, (ch == 0) ? p0 : w0, xa, acc_e, acc_o, lane);
    xm_dec_tile_k3_t012_w2d_f32((ch == 0) ? w2 : p2, (ch == 0) ? p1 : w1, (ch == 0) ? p2 : w2, xb, acc_e, acc_o, lane);
}

inline void xm_dec_step_k3_blk_w2d(
    __global const uchar *__restrict w_p,
    const int w_wb, const int w_rows, const int w_x0, const int blk,
    const ushort8 xraw, float *acc_e, float *acc_o, const int lane
) {
    const uint8 wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(
        (long)w_p, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, blk * 12));
    xm_dec_step_k3_pair_w2d(wa.s0, wa.s1, wa.s2, xraw.s0, xraw.s1, acc_e, acc_o, lane);
    const uint4 wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1(
        (long)w_p, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, blk * 12 + 8));
    xm_dec_step_k3_pair_w2d(wa.s3, wa.s4, wa.s5, xraw.s2, xraw.s3, acc_e, acc_o, lane);
    xm_dec_step_k3_pair_w2d(wa.s6, wa.s7, wb.s0, xraw.s4, xraw.s5, acc_e, acc_o, lane);
    xm_dec_step_k3_pair_w2d(wb.s1, wb.s2, wb.s3, xraw.s6, xraw.s7, acc_e, acc_o, lane);
}
#endif

inline ushort xm_extract_k4_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 20u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

inline ushort xm_extract_k2_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 18u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

inline void xm_fill_tile_u16_slm(
    __global const ushort *__restrict tw16,
    __local ushort *__restrict slm_tw,
    const uint total_u16,
    const int lane
) {
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    const uint ulane = (uint)lane;
    if ((total_u16 & 3u) == 0u) {
        const uint n4 = total_u16 >> 2;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const uint i4 = ulane + (uint)s * 16u;
            if (i4 < n4) {
                const ushort4 v = vload4(i4, tw16);
                const uint dst = i4 << 2;
                slm_tw[dst + 0u] = v.x;
                slm_tw[dst + 1u] = v.y;
                slm_tw[dst + 2u] = v.z;
                slm_tw[dst + 3u] = v.w;
            }
        }
    } else if ((total_u16 & 1u) == 0u) {
        const uint n2 = total_u16 >> 1;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const uint i2 = ulane + (uint)s * 16u;
            if (i2 < n2) {
                const ushort2 v = vload2(i2, tw16);
                const uint dst = i2 << 1;
                slm_tw[dst + 0u] = v.x;
                slm_tw[dst + 1u] = v.y;
            }
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
            const uint idx = ulane + (uint)s * 16u;
            if (idx < total_u16) slm_tw[idx] = tw16[idx];
        }
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
}

inline ushort xm_extract_u16_endbit_slm(
    __local const ushort *__restrict tw16,
    const uint end_bit,
    const uint total_bits,
    const uint total_u16
) {
    const int sb = (int)end_bit - 16;
    const uint start_bit = (uint)select(sb, sb + (int)total_bits, sb < 0);
    const uint u16_idx = start_bit >> 4;
    const uint bit_in  = start_bit & 15u;
    const uint u16_nxt = select(u16_idx + 1u, 0u, u16_idx + 1u == total_u16);
    const uint pair = ((uint)tw16[u16_idx] << 16) | (uint)tw16[u16_nxt];
    return (ushort)(pair >> (16u - bit_in));
}

inline uint xm_extract_u16_endbit_b18_slm(
    __local const ushort *__restrict tw16,
    const uint end_bit,
    const uint total_bits,
    const uint total_u16
) {
    const uint eb_m1 = (end_bit > 0u) ? (end_bit - 1u) : (total_bits - 1u);
    const uint wi    = eb_m1 >> 4;
    const uint pwi   = (wi == 0u) ? (total_u16 - 1u) : (wi - 1u);
    const uint ppwi  = (pwi == 0u) ? (total_u16 - 1u) : (pwi - 1u);
    const uint r     = 15u - (eb_m1 & 15u);
    const ulong win  = ((ulong)tw16[ppwi] << 32) | ((ulong)tw16[pwi] << 16) | (ulong)tw16[wi];
    return ((uint)(win >> r)) & 0x3FFFFu;
}

inline void xm_fill_slm_xf16(
    __local half slm_xf[16][128],
    const int j0, const int j_end, const int n_kblk,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh,
    const int K, const int use_suh, const int h_in_mode,
    const int sg, const int lane
) {
    const int n_fill = (j_end - j0) << 2;
    if (sg >= n_fill) return;
    const int kb = (j0 + (sg >> 2)) * 4 + (sg & 3);
    if (kb >= n_kblk) return;
    const int k_base = kb << 7;
    float v[8];
    if (k_base + 128 <= K) {
        const ushort8 xr = intel_sub_group_block_read_us8(X_in + k_base);
        const ushort8 sr = (use_suh != 0) ? intel_sub_group_block_read_us8(Suh + k_base) : (ushort8)(0x3F80u);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            float xv = xm_bf16_to_f32(xr[p]);
            if (use_suh == 1) xv *= xm_bf16_to_f32(sr[p]);
            else if (use_suh == 2) xv *= (float)as_half(sr[p]);
            v[p] = xv;
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = k_base + (p << 4) + lane;
            if (idx < K) {
                float xv = xm_bf16_to_f32(X_in[idx]);
                if (use_suh == 1) xv *= xm_bf16_to_f32(Suh[idx]);
                else if (use_suh == 2) xv *= (float)as_half(Suh[idx]);
                v[p] = xv;
            } else {
                v[p] = 0.0f;
            }
        }
    }
    if (h_in_mode == 2) {
        xm_fwht128_sg16(v, lane);
    } else if (h_in_mode == 1) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            v[p] = xm_fwht16_lane(v[p], lane) * XM_INV_SQRT16;
        }
    }
    __local half *dst = slm_xf[sg];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        dst[(p << 4) + lane] = (half)v[p];
    }
}

inline uint xm_pack4_shifts(
    const uint ka, const uint mask16, uint *eb, const uint base_sh
) {
    uint e = *eb;
    uint packed = 0u;
    e += ka + ((mask16 >> 0) & 1u); packed |= (base_sh - e) <<  0;
    e += ka + ((mask16 >> 1) & 1u); packed |= (base_sh - e) <<  8;
    e += ka + ((mask16 >> 2) & 1u); packed |= (base_sh - e) << 16;
    e += ka + ((mask16 >> 3) & 1u); packed |= (base_sh - e) << 24;
    *eb = e;
    return packed;
}

#define XM_FRAC_STEP16(R0, R1, R2, R3, XP_PTR) do { \
    const float4 _xl = convert_float4(vload4(0, (XP_PTR))); \
    const float4 _xh = convert_float4(vload4(2, (XP_PTR))); \
    const uint _w0 = rotate((R0), 16u); \
    const uint _w1 = rotate((R1), 16u); \
    const uint _w2 = rotate((R2), 16u); \
    const uint _w3 = rotate((R3), 16u); \
    const uint _s0 = (_w0 << boff) | ((_w1 >> rsh) & nz_mask); \
    const uint _s1 = (_w1 << boff) | ((_w2 >> rsh) & nz_mask); \
    const uint _s2 = (_w2 << boff) | ((_w3 >> rsh) & nz_mask); \
    const ulong _win0 = ((ulong)_s0 << 32) | (ulong)_s1; \
    const ulong _win1 = ((ulong)_s1 << 32) | (ulong)_s2; \
    const ulong _wq2 = q2_hi   ? _win1 : _win0; \
    const ulong _wq3 = need_w3 ? _win1 : _win0; \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p0 >>  0) & 0x3Fu))), _xl.x, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p0 >>  8) & 0x3Fu))), _xl.y, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p0 >> 16) & 0x3Fu))), _xh.x, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p0 >> 24) & 0x3Fu))), _xh.y, a0); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p1 >>  0) & 0x3Fu))), _xl.x, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p1 >>  8) & 0x3Fu))), _xl.y, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p1 >> 16) & 0x3Fu))), _xh.x, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_win0 >> ((p1 >> 24) & 0x3Fu))), _xh.y, a1); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_wq2  >> ((p2 >>  0) & 0x3Fu))), _xl.z, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_wq2  >> ((p2 >>  8) & 0x3Fu))), _xl.w, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_wq2  >> ((p2 >> 16) & 0x3Fu))), _xh.z, a0); \
    a0 = fma(xm_cubic02_f32_from_s16((ushort)(_wq2  >> ((p2 >> 24) & 0x3Fu))), _xh.w, a0); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_wq3  >> ((p3 >>  0) & 0x3Fu))), _xl.z, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_wq3  >> ((p3 >>  8) & 0x3Fu))), _xl.w, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_wq3  >> ((p3 >> 16) & 0x3Fu))), _xh.z, a1); \
    a1 = fma(xm_cubic02_f32_from_s16((ushort)(_wq3  >> ((p3 >> 24) & 0x3Fu))), _xh.w, a1); \
} while (0)

// Lean 0-spill K-block accumulator (even B16 n16 in [12..80]): 1-ahead pipelined coalesced paths for
// K=4 (64), K=2 (32), K=3.5 (56), K=5 (80), and coalesced shuffle+ulong generic even [12..80].
inline void xm_accum_kblk_even(
    __global const uchar *__restrict w_base,
    __local const half *xp_blk,
    const int tk0, const int tiles_k, const int tiles_n, const int tn,
    const uint total_u16, const uint mask16,
    const int lane, float *acc0, float *acc1
) {
    float a0 = *acc0;
    float a1 = *acc1;
    const int p_lim = min(8, tiles_k - tk0);
    if (total_u16 == 64u) {
        const size_t tk_stride = (size_t)tiles_n * 32u;
        __global const uint *tw = (__global const uint *)w_base + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 32u;
        if (p_lim > 0) {
            uint2 pa = vload2((size_t)lane, tw);
            tw += tk_stride;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < p_lim; ++p) {
                uint2 pa_nxt = pa;
                if (p + 1 < p_lim) {
                    pa_nxt = vload2((size_t)lane, tw);
                    tw += tk_stride;
                }
                const uint w0 = rotate(pa.x, 16u);
                const uint w1 = rotate(pa.y, 16u);
                pa = pa_nxt;
                __local const half *xp = xp_blk + (p << 4);
                const float4 xl = convert_float4(vload4(0, xp));
                const float4 xh = convert_float4(vload4(2, xp));
                const uint prev = xm_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev, 28u)), xl.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev, 24u)), xl.y, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev, 20u)), xh.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev, 16u)), xh.y, a0);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev, 12u)), xl.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev,  8u)), xl.y, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev,  4u)), xh.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w0, prev,  0u)), xh.y, a1);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,   28u)), xl.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,   24u)), xl.w, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,   20u)), xh.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,   16u)), xh.w, a0);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,   12u)), xl.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,    8u)), xl.w, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,    4u)), xh.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k4_b16(w1, w0,    0u)), xh.w, a1);
            }
        }
    } else if (total_u16 == 32u) {
        const size_t tk_stride = (size_t)tiles_n * 16u;
        __global const uint *tw = (__global const uint *)w_base + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 16u;
        if (p_lim > 0) {
            uint raw = intel_sub_group_block_read(tw);
            tw += tk_stride;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < p_lim; ++p) {
                uint raw_nxt = raw;
                if (p + 1 < p_lim) {
                    raw_nxt = intel_sub_group_block_read(tw);
                    tw += tk_stride;
                }
                const uint w0 = rotate(raw, 16u);
                raw = raw_nxt;
                __local const half *xp = xp_blk + (p << 4);
                const float4 xl = convert_float4(vload4(0, xp));
                const float4 xh = convert_float4(vload4(2, xp));
                const uint prev = xm_shfl_prev_u32(w0, sub_group_broadcast(w0, 15u), lane);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 30u)), xl.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 28u)), xl.y, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 26u)), xh.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 24u)), xh.y, a0);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 22u)), xl.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 20u)), xl.y, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 18u)), xh.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 16u)), xh.y, a1);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 14u)), xl.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 12u)), xl.w, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev, 10u)), xh.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev,  8u)), xh.w, a0);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev,  6u)), xl.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev,  4u)), xl.w, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev,  2u)), xh.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16(xm_extract_k2_b16(w0, prev,  0u)), xh.w, a1);
            }
        }
    } else if (total_u16 == 48u && mask16 == 0u) {
        // Crown v2.2: K=3.0 (n16=48, 24 u32/tile) 1-ahead pipelined aligned 2-word + constant shifts
        const size_t tk_stride = (size_t)tiles_n * 24u;
        __global const uint *tw = (__global const uint *)w_base +
                                  ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 24u;
        const int odd_l = lane & 1;
        const int p3    = (lane >> 1) * 3 + odd_l;
        if (p_lim > 0) {
            uint r0 = tw[p3];
            uint r1 = tw[p3 + 1];
            tw += tk_stride;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < p_lim; ++p) {
                uint r0_nxt = r0, r1_nxt = r1;
                if (p + 1 < p_lim) {
                    r0_nxt = tw[p3];
                    r1_nxt = tw[p3 + 1];
                    tw += tk_stride;
                }
                const uint u0 = (odd_l != 0) ? (r0 >> 16)       : (r0 & 0xFFFFu);
                const uint u1 = (odd_l != 0) ? (r1 & 0xFFFFu)   : (r0 >> 16);
                const uint u2 = (odd_l != 0) ? (r1 >> 16)       : (r1 & 0xFFFFu);
                r0 = r0_nxt; r1 = r1_nxt;
                const uint up  = xm_shfl_prev_u32(u2, sub_group_broadcast(u2, 15u), lane);
                const uint hi  = (up << 16) | u0;
                const uint mid = (u0 << 16) | u1;
                const uint lo  = (u1 << 16) | u2;
                __local const half *xp = xp_blk + (p << 4);
                const float4 xl = convert_float4(vload4(0, xp));
                const float4 xh = convert_float4(vload4(2, xp));
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(hi  >> 13)), xl.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(hi  >> 10)), xl.y, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(hi  >>  7)), xh.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(hi  >>  4)), xh.y, a0);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(hi  >>  1)), xl.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(mid >> 14)), xl.y, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(mid >> 11)), xh.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(mid >>  8)), xh.y, a1);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(mid >>  5)), xl.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(mid >>  2)), xl.w, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(lo  >> 15)), xh.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(lo  >> 12)), xh.w, a0);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(lo  >>  9)), xl.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(lo  >>  6)), xl.w, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(lo  >>  3)), xh.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(lo  >>  0)), xh.w, a1);
            }
        }
    } else if (total_u16 == 16u && mask16 == 0u) {
        // Crown v2.2: K=1.0 (n16=16, 8 u32/tile) 1-ahead pipelined half-lane load + constant shifts
        const size_t tk_stride = (size_t)tiles_n * 8u;
        __global const uint *tw = (__global const uint *)w_base +
                                  ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 8u;
        const int half_l = lane >> 1;
        const int odd_l  = lane & 1;
        if (p_lim > 0) {
            uint raw = tw[half_l];
            tw += tk_stride;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < p_lim; ++p) {
                uint raw_nxt = raw;
                if (p + 1 < p_lim) {
                    raw_nxt = tw[half_l];
                    tw += tk_stride;
                }
                const uint cur = (odd_l != 0) ? (raw >> 16) : (raw & 0xFFFFu);
                raw = raw_nxt;
                const uint prev = xm_shfl_prev_u32(cur, sub_group_broadcast(cur, 15u), lane);
                const uint m0   = (prev << 16) | cur;
                __local const half *xp = xp_blk + (p << 4);
                const float4 xl = convert_float4(vload4(0, xp));
                const float4 xh = convert_float4(vload4(2, xp));
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >> 15)), xl.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >> 14)), xl.y, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >> 13)), xh.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >> 12)), xh.y, a0);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >> 11)), xl.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >> 10)), xl.y, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >>  9)), xh.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >>  8)), xh.y, a1);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >>  7)), xl.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >>  6)), xl.w, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >>  5)), xh.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >>  4)), xh.w, a0);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >>  3)), xl.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >>  2)), xl.w, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >>  1)), xh.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(m0 >>  0)), xh.w, a1);
            }
        }
    } else if (total_u16 == 40u && mask16 == 0xAAAAu) {
        // Crown v2.3: K=2.5 (n16=40, 20 u32/tile) 1-ahead pipelined direct L1 + constant shifts
        const size_t tk_stride = (size_t)tiles_n * 20u;
        __global const uint *tw = (__global const uint *)w_base +
                                  ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 20u;
        const uint end_b = (uint)lane * 40u;
        const uint sb = (end_b < 16u) ? (640u + end_b - 16u) : (end_b - 16u);
        const uint u0_i = sb >> 5;
        const uint u1_i = select(u0_i + 1u, 0u, u0_i + 1u == 20u);
        const uint u2_i = select(u1_i + 1u, 0u, u1_i + 1u == 20u);
        const uint boff = sb & 31u;
        const uint rsh  = (32u - boff) & 31u;
        const uint nz_m = (uint)(-(int)(boff != 0u));
        if (p_lim > 0) {
            uint r0 = tw[u0_i];
            uint r1 = tw[u1_i];
            uint r2 = tw[u2_i];
            tw += tk_stride;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < p_lim; ++p) {
                uint r0_nxt = r0, r1_nxt = r1, r2_nxt = r2;
                if (p + 1 < p_lim) {
                    r0_nxt = tw[u0_i];
                    r1_nxt = tw[u1_i];
                    r2_nxt = tw[u2_i];
                    tw += tk_stride;
                }
                const uint x0 = rotate(r0, 16u);
                const uint x1 = rotate(r1, 16u);
                const uint x2 = rotate(r2, 16u);
                r0 = r0_nxt; r1 = r1_nxt; r2 = r2_nxt;
                const uint w0 = (x0 << boff) | ((x1 >> rsh) & nz_m);
                const uint w1 = (x1 << boff) | ((x2 >> rsh) & nz_m);
                __local const half *xp = xp_blk + (p << 4);
                const float4 xl = convert_float4(vload4(0, xp));
                const float4 xh = convert_float4(vload4(2, xp));
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >> 14)), xl.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >> 11)), xl.y, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  9)), xh.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  6)), xh.y, a0);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  4)), xl.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  1)), xl.y, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  1) | (w1 >> 31))), xh.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  4) | (w1 >> 28))), xh.y, a1);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  6) | (w1 >> 26))), xl.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  9) | (w1 >> 23))), xl.w, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)((w0 << 11) | (w1 >> 21))), xh.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)((w0 << 14) | (w1 >> 18))), xh.w, a0);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w1 >> 16)), xl.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w1 >> 13)), xl.w, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w1 >> 11)), xh.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w1 >>  8)), xh.w, a1);
            }
        }
    } else if (total_u16 == 24u && mask16 == 0xAAAAu) {
        // Crown v2.3: K=1.5 (n16=24, 12 u32/tile) 1-ahead pipelined 2-load direct L1 + constant shifts
        const size_t tk_stride = (size_t)tiles_n * 12u;
        __global const uint *tw = (__global const uint *)w_base +
                                  ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 12u;
        const uint end_b = (uint)lane * 24u;
        const uint sb = (end_b < 16u) ? (384u + end_b - 16u) : (end_b - 16u);
        const uint u0_i = sb >> 5;
        const uint u1_i = select(u0_i + 1u, 0u, u0_i + 1u == 12u);
        const uint boff = sb & 31u;
        const uint rsh  = (32u - boff) & 31u;
        const uint nz_m = (uint)(-(int)(boff != 0u));
        if (p_lim > 0) {
            uint r0 = tw[u0_i];
            uint r1 = tw[u1_i];
            tw += tk_stride;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < p_lim; ++p) {
                uint r0_nxt = r0, r1_nxt = r1;
                if (p + 1 < p_lim) {
                    r0_nxt = tw[u0_i];
                    r1_nxt = tw[u1_i];
                    tw += tk_stride;
                }
                const uint x0 = rotate(r0, 16u);
                const uint x1 = rotate(r1, 16u);
                r0 = r0_nxt; r1 = r1_nxt;
                const uint w0 = (x0 << boff) | ((x1 >> rsh) & nz_m);
                const uint w1 = (x1 << boff);
                __local const half *xp = xp_blk + (p << 4);
                const float4 xl = convert_float4(vload4(0, xp));
                const float4 xh = convert_float4(vload4(2, xp));
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >> 15)), xl.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >> 13)), xl.y, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >> 12)), xh.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >> 10)), xh.y, a0);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  9)), xl.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  7)), xl.y, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  6)), xh.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  4)), xh.y, a1);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  3)), xl.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  1)), xl.w, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0)),       xh.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  2) | (w1 >> 30))), xh.w, a0);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  3) | (w1 >> 29))), xl.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  5) | (w1 >> 27))), xl.w, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  6) | (w1 >> 26))), xh.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  8) | (w1 >> 24))), xh.w, a1);
            }
        }
    } else if (total_u16 == 56u && mask16 == 0xAAAAu) {
        // Phase B3 Crown: K=3.5 (n16=56, 28 u32/tile) 1-ahead pipelined direct L1 + constant shifts
        const size_t tk_stride = (size_t)tiles_n * 28u;
        __global const uint *tw = (__global const uint *)w_base +
                                  ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 28u;
        const uint end_b = (uint)lane * 56u;
        const uint sb = (end_b < 16u) ? (896u + end_b - 16u) : (end_b - 16u);
        const uint u0_i = sb >> 5;
        const uint u1_i = select(u0_i + 1u, 0u, u0_i + 1u == 28u);
        const uint u2_i = select(u1_i + 1u, 0u, u1_i + 1u == 28u);
        const uint boff = sb & 31u;
        const uint rsh  = (32u - boff) & 31u;
        const uint nz_m = (uint)(-(int)(boff != 0u));
        if (p_lim > 0) {
            uint r0 = tw[u0_i];
            uint r1 = tw[u1_i];
            uint r2 = tw[u2_i];
            tw += tk_stride;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < p_lim; ++p) {
                uint r0_nxt = r0, r1_nxt = r1, r2_nxt = r2;
                if (p + 1 < p_lim) {
                    r0_nxt = tw[u0_i];
                    r1_nxt = tw[u1_i];
                    r2_nxt = tw[u2_i];
                    tw += tk_stride;
                }
                const uint x0 = rotate(r0, 16u);
                const uint x1 = rotate(r1, 16u);
                const uint x2 = rotate(r2, 16u);
                r0 = r0_nxt; r1 = r1_nxt; r2 = r2_nxt;
                const uint w0 = (x0 << boff) | ((x1 >> rsh) & nz_m);
                const uint w1 = (x1 << boff) | ((x2 >> rsh) & nz_m);
                const uint w2 = (x2 << boff);
                __local const half *xp = xp_blk + (p << 4);
                const float4 xl = convert_float4(vload4(0, xp));
                const float4 xh = convert_float4(vload4(2, xp));
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >> 13)), xl.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  9)), xl.y, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  6)), xh.x, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w0 >>  2)), xh.y, a0);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  1) | (w1 >> 31))), xl.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  5) | (w1 >> 27))), xl.y, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w0 <<  8) | (w1 >> 24))), xh.x, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w0 << 12) | (w1 >> 20))), xh.y, a1);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)((w0 << 15) | (w1 >> 17))), xl.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w1 >> 13)), xl.w, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w1 >> 10)), xh.z, a0);
                a0 = fma(xm_cubic02_f32_from_s16((ushort)(w1 >>  6)), xh.w, a0);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)(w1 >>  3)), xl.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w1 <<  1) | (w2 >> 31))), xl.w, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w1 <<  4) | (w2 >> 28))), xh.z, a1);
                a1 = fma(xm_cubic02_f32_from_s16((ushort)((w1 <<  8) | (w2 >> 24))), xh.w, a1);
            }
        }
    } else {
        const uint n32 = total_u16 >> 1;
        const uint ka = total_u16 >> 4;
        const uint end_b = (uint)lane * total_u16;
        const uint sb = (end_b < 16u) ? (total_u16 * 16u + end_b - 16u) : (end_b - 16u);
        const uint u0_i = sb >> 5;
        const uint u1_i = select(u0_i + 1u, 0u, u0_i + 1u == n32);
        const uint u2_i = select(u1_i + 1u, 0u, u1_i + 1u == n32);
        const int need_w3 = (total_u16 > 48u);
        const int q2_hi   = (total_u16 > 62u);
        const uint u3_i = need_w3 ? select(u2_i + 1u, 0u, u2_i + 1u == n32) : u2_i;
        const uint boff = sb & 31u;
        const uint rsh = (32u - boff) & 31u;
        const uint nz_mask = (uint)(-(int)(boff != 0u));
        const size_t tk_stride = (size_t)tiles_n * (size_t)n32;
        __global const uint *tw = (__global const uint *)w_base +
                                  ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * (size_t)n32;
        uint eb = 0u;
        const uint p0 = xm_pack4_shifts(ka, mask16 >>  0, &eb, 48u);
        const uint p1 = xm_pack4_shifts(ka, mask16 >>  4, &eb, 48u);
        const uint p2 = xm_pack4_shifts(ka, mask16 >>  8, &eb, q2_hi   ? 80u : 48u);
        const uint p3 = xm_pack4_shifts(ka, mask16 >> 12, &eb, need_w3 ? 80u : 48u);
        if (p_lim > 0) {
            uint a_r0 = tw[u0_i];
            uint a_r1 = tw[u1_i];
            uint a_r2 = tw[u2_i];
            uint a_r3 = need_w3 ? tw[u3_i] : 0u;
            tw += tk_stride;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < p_lim; ++p) {
                uint n_r0 = a_r0, n_r1 = a_r1, n_r2 = a_r2, n_r3 = a_r3;
                if (p + 1 < p_lim) {
                    n_r0 = tw[u0_i];
                    n_r1 = tw[u1_i];
                    n_r2 = tw[u2_i];
                    if (need_w3) n_r3 = tw[u3_i];
                    tw += tk_stride;
                }
                XM_FRAC_STEP16(a_r0, a_r1, a_r2, a_r3, xp_blk + (p << 4));
                a_r0 = n_r0; a_r1 = n_r1; a_r2 = n_r2; a_r3 = n_r3;
            }
        }
    }
    *acc0 = a0;
    *acc1 = a1;
}
#undef XM_FRAC_STEP16

// Low-register SLM Bresenham fallback for odd n16, n16 > 80, or B=18.
inline void xm_accum_kblk_slow(
    __global const uchar *__restrict w_base,
    __local const half *xp_blk,
    __local ushort *__restrict slm_tw,
    const int tk0, const int tiles_k, const int tiles_n, const int tn,
    const uint total_u16, const uint mask16, const int is_b18,
    const int lane, float *acc0, float *acc1
) {
    float a0 = *acc0;
    float a1 = *acc1;
    const int p_lim = min(8, tiles_k - tk0);
    const uint ka = total_u16 >> 4;
    const uint total_bits = total_u16 << 4;
    const uint base_bit = (uint)lane * total_u16;
    const size_t tk_stride = (size_t)tiles_n * (size_t)total_u16;
    __global const ushort *tw = (__global const ushort *)w_base +
                                ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * (size_t)total_u16;
    __attribute__((opencl_unroll_hint(1)))
    for (int p = 0; p < p_lim; ++p) {
        xm_fill_tile_u16_slm(tw, slm_tw, total_u16, lane);
        __local const half *xp = xp_blk + (p << 4);
        const float4 xl = convert_float4(vload4(0, xp));
        const float4 xh = convert_float4(vload4(2, xp));
        uint bit_off = base_bit;
        __attribute__((opencl_unroll_hint(1)))
        for (int j = 0; j < 16; ++j) {
            bit_off += ka + ((mask16 >> (uint)j) & 1u);
            const float w = (is_b18 != 0)
                ? xm_cubic02_f16_from_b6400(xm_bsum_b18_6400(
                      xm_extract_u16_endbit_b18_slm(slm_tw, bit_off, total_bits, total_u16)))
                : xm_cubic02_f16_from_b6400(xm_bsum_b16_6400(
                      xm_extract_u16_endbit_slm(slm_tw, bit_off, total_bits, total_u16)));
            const int sub = j & 3;
            const int hi = (j >= 8) ? 1 : 0;
            const float xv = (hi == 0)
                ? ((sub < 2) ? ((sub == 0) ? xl.x : xl.y) : ((sub == 2) ? xh.x : xh.y))
                : ((sub < 2) ? ((sub == 0) ? xl.z : xl.w) : ((sub == 2) ? xh.z : xh.w));
            if ((j & 4) == 0) a0 = fma(w, xv, a0);
            else              a1 = fma(w, xv, a1);
        }
        tw += tk_stride;
    }
    *acc0 = a0;
    *acc1 = a1;
}

inline void xm_accum_kblk(
    __global const uchar *__restrict w_base,
    __local const half *xp_blk,
    __local ushort *__restrict slm_tw,
    const int tk0, const int tiles_k, const int tiles_n, const int tn,
    const uint total_u16, const uint mask16, const int is_b18,
    const int lane, float *acc0, float *acc1
) {
    if (is_b18 == 0 && total_u16 >= 12u && total_u16 <= 80u && (total_u16 & 1u) == 0u) {
        xm_accum_kblk_even(w_base, xp_blk, tk0, tiles_k, tiles_n, tn, total_u16, mask16, lane, acc0, acc1);
    } else {
        xm_accum_kblk_slow(w_base, xp_blk, slm_tw, tk0, tiles_k, tiles_n, tn, total_u16, mask16, is_b18, lane, acc0, acc1);
    }
}

inline int xm_resolve_local_slot(const int e, const int E_total, const int E_loc, const int ep_rank, const int ep_size) {
    if (e < 0 || e >= E_total) return -1;
    if (ep_size > 1) {
        if ((e % ep_size) != ep_rank) return -1;
        const int slot_e = e / ep_size;
        return (slot_e >= 0 && slot_e < E_loc) ? slot_e : -1;
    }
    return (e < E_loc) ? e : -1;
}

inline float xm_reduce_128_proj(
    const float acc0, const float acc1, const int odd,
    const int wg_n0, const int N, const int sg_n, const int sg_k, const int lane,
    __global const half *__restrict Svh, const float g_scale, const int h_out_mode,
    __local float slm_red[4][128], int *out_gn
) {
    const float s0 = acc0 + sub_group_shuffle_xor(acc0, 1);
    const float s1 = acc1 + sub_group_shuffle_xor(acc1, 1);
    const float acc_comb = (odd == 0) ? s0 : s1;
    const int mc16 = (lane >> 1) + ((lane & 1) << 3);
    if (sg_k < 4) slm_red[sg_k][sg_n * 16 + mc16] = acc_comb;
    barrier(CLK_LOCAL_MEM_FENCE);
    float val = 0.0f;
    const int c128 = sg_n * 16 + lane;
    const int gn = wg_n0 + c128;
    *out_gn = gn;
    if (h_out_mode == 2) {
        if (sg_k == 0) {
            const float sum4 = (slm_red[0][c128] + slm_red[1][c128])
                             + (slm_red[2][c128] + slm_red[3][c128]);
            slm_red[0][c128] = xm_fwht16_lane(sum4, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_k == 0 && gn < N) {
            const float h128 = xm_h8_row(
                slm_red[0][0 * 16 + lane], slm_red[0][1 * 16 + lane],
                slm_red[0][2 * 16 + lane], slm_red[0][3 * 16 + lane],
                slm_red[0][4 * 16 + lane], slm_red[0][5 * 16 + lane],
                slm_red[0][6 * 16 + lane], slm_red[0][7 * 16 + lane], sg_n);
            val = h128 * (float)Svh[gn] * g_scale;
        }
    } else if (sg_k == 0) {
        float sum4 = (slm_red[0][c128] + slm_red[1][c128])
                   + (slm_red[2][c128] + slm_red[3][c128]);
        if (h_out_mode == 1) {
            sum4 = xm_fwht16_lane(sum4, lane) * XM_INV_SQRT16;
        }
        if (gn < N) {
            val = sum4 * (float)Svh[gn] * g_scale;
        }
    }
    return val;
}

// ---------------------------------------------------------------------------
// Kernel 1: GPU-Driven Zero-Sync Grouped M=1 Gate+Up+SiLU
//   Grid:  (ceil(I_local / 128), P, 1)
//   Local: (512, 1, 1)  (32 SGs of SIMD16)
//   Fast W2D path (K=4 / K=3): Gate (sg 0..15) & Up (sg 16..31) run IN PARALLEL (2x ILP, 2 barriers total!),
//   using 2D m8k16v1 / m8k16v1+m4k16v1 weight loads + Xe2 XMX FP16 DPAS (dpas.8x1).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_moe_grouped_m1_gateup_silu(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_topk_ids,
    __global const ushort                   *__restrict d_x_bf16,
    __global ushort                         *__restrict d_exp_act,
    const ulong expert_stride_bytes,
    const uint  suh_stride,
    const uint  svh_stride,
    const int   H,
    const int   I_local,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size,
    const int   top_k
) {
    __local float slm_red[4][128];
    __local float slm_red_u[4][128];
    __local float slm_gate[128];
    __local half slm_xf[2][16][128];
    __local ushort slm_tw[32][96];

    const int wg_n0 = (int)get_group_id(0) * 128;
    const int p     = (int)get_group_id(1);
    if (wg_n0 >= I_local) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int lid  = sg * 16 + lane;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (lid < 128 && wg_n0 + lid < I_local) {
            d_exp_act[(size_t)p * (size_t)I_local + (size_t)(wg_n0 + lid)] = (ushort)0;
        }
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    __global const uchar  *slot_base = d_slab + (ulong)slot_e * expert_stride_bytes;
    __global const ushort *suh_base  = d_suh_all + (size_t)slot_e * (size_t)suh_stride;
    __global const half   *svh_base  = d_svh_all + (size_t)slot_e * (size_t)svh_stride;
    const int tok_idx = (top_k > 0) ? (p / top_k) : 0;
    __global const ushort *x_tok     = d_x_bf16 + (size_t)tok_idx * (size_t)H;

    const int tiles_n = I_local >> 4;
    const int tiles_k = H >> 4;
    const int n_kblk  = (H + 127) >> 7;

#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
    const bool fast_w2d =
        ((meta.gate_flags & meta.up_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u) &&
        ((H & 127) == 0) && ((I_local & 127) == 0) &&
        ((meta.gate_flags & XF_MOE_FLAG_IS_B18) == 0u) &&
        ((meta.up_flags   & XF_MOE_FLAG_IS_B18) == 0u) &&
        (meta.gate_mask16 == 0u) && (meta.up_mask16 == 0u) &&
        ((meta.gate_n16 == 64u || meta.gate_n16 == 48u) &&
         (meta.up_n16   == 64u || meta.up_n16   == 48u));
    if (fast_w2d) {
        const int sg_p   = sg >> 5;        // 0 = Gate, 1 = Up (32 SGs each = 64 SGs/WG = 100% XeCore occupancy!)
        const int sg_loc = sg & 31;        // 0..15 fill slm_xf in parallel
        const int sg_k   = (sg >> 3) & 3;  // 4 K-slices per proj (exact 1:1 with ks0..ks3!)
        const int sg_n   = sg & 7;         // 8 N-tiles (128 cols)
        const int tn     = (wg_n0 >> 4) + sg_n;
        const int w_x0   = tn * 16;
        const int w_wb   = I_local * 4;
        const bool share_x = ((meta.gate_flags & XF_MOE_FLAG_SHARE_GU_SUH) != 0u);
        const int xp_sel = share_x ? 0 : sg_p;

        const uint p_off   = (sg_p == 0) ? meta.gate_off   : meta.up_off;
        const uint p_n16   = (sg_p == 0) ? meta.gate_n16   : meta.up_n16;
        const uint p_flags = (sg_p == 0) ? meta.gate_flags : meta.up_flags;
        __global const uchar  *w_p   = slot_base + (ulong)p_off;
        __global const ushort *suh_p = suh_base + (size_t)(sg_p * H);
        const int p_hin  = (int)((p_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
        const int p_hout = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
        const int p_usuh = (int)((p_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
        const int w_rows = (p_n16 == 64u) ? (tiles_k * 2) : ((tiles_k * 3) >> 1);

        float acc_e = 0.0f, acc_o = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int b0 = 0; b0 < n_kblk; b0 += 16) {
            const int b_end = min(b0 + 16, n_kblk);
            if (sg_loc < 16 && (!share_x || sg_p == 0)) {
                const int blk_fill = b0 + sg_loc;
                if (blk_fill < b_end) {
                    const int k_base = blk_fill << 7;
                    const ushort8 xr = intel_sub_group_block_read_us8(x_tok + k_base);
                    const ushort8 sr = (p_usuh != 0) ? intel_sub_group_block_read_us8(suh_p + k_base) : (ushort8)(0x3F80u);
                    float v[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float xv = xm_bf16_to_f32(xr[j]);
                        if (p_usuh == 1) xv *= xm_bf16_to_f32(sr[j]);
                        else if (p_usuh == 2) xv *= (float)as_half(sr[j]);
                        v[j] = xv;
                    }
                    if (p_hin == 2) {
                        xm_fwht128_sg16(v, lane);
                    } else if (p_hin == 1) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) v[j] = xm_fwht16_lane(v[j], lane) * XM_INV_SQRT16;
                    }
                    const half8 hv = (half8)(
                        (half)v[0], (half)v[1], (half)v[2], (half)v[3],
                        (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
                    intel_sub_group_block_write_us8((__local ushort *)&slm_xf[sg_p][sg_loc][0], as_ushort8(hv));
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (p_n16 == 64u) {
                __attribute__((opencl_unroll_hint(1)))
                for (int blk = b0 + sg_k; blk < b_end; blk += 4) {
                    const ushort8 xraw = intel_sub_group_block_read_us8((__local const ushort *)&slm_xf[xp_sel][blk - b0][0]);
                    xm_dec_step_k4_blk_w2d(w_p, w_wb, w_rows, w_x0, blk, xraw, &acc_e, &acc_o, lane);
                }
            } else {
                __attribute__((opencl_unroll_hint(1)))
                for (int blk = b0 + sg_k; blk < b_end; blk += 4) {
                    const ushort8 xraw = intel_sub_group_block_read_us8((__local const ushort *)&slm_xf[xp_sel][blk - b0][0]);
                    xm_dec_step_k3_blk_w2d(w_p, w_wb, w_rows, w_x0, blk, xraw, &acc_e, &acc_o, lane);
                }
            }
            if (b_end < n_kblk) barrier(CLK_LOCAL_MEM_FENCE);
        }

        const float acc = acc_e + acc_o;
        const int c128 = sg_n * 16 + lane;
        if (sg_p == 0) slm_red[sg_k][c128]   = acc;
        else           slm_red_u[sg_k][c128] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg_k == 0) {
            if (sg_p == 0) {
                const float s = (slm_red[0][c128] + slm_red[1][c128])
                              + (slm_red[2][c128] + slm_red[3][c128]);
                slm_red[0][c128] = (p_hout != 0) ? xm_fwht16_lane(s, lane) : s;
            } else {
                const float s = (slm_red_u[0][c128] + slm_red_u[1][c128])
                              + (slm_red_u[2][c128] + slm_red_u[3][c128]);
                slm_red_u[0][c128] = (p_hout != 0) ? xm_fwht16_lane(s, lane) : s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg_p == 0 && sg_k == 0) {
            const int gn = wg_n0 + c128;
            if (gn < I_local) {
                const int g_hout = (int)((meta.gate_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
                const int u_hout = (int)((meta.up_flags   >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
                float g_val, u_val;
                if (g_hout == 2) {
                    g_val = xm_h8_row(
                        slm_red[0][  0 + lane], slm_red[0][ 16 + lane],
                        slm_red[0][ 32 + lane], slm_red[0][ 48 + lane],
                        slm_red[0][ 64 + lane], slm_red[0][ 80 + lane],
                        slm_red[0][ 96 + lane], slm_red[0][112 + lane], sg_n);
                } else {
                    const float s = slm_red[0][c128];
                    g_val = (g_hout == 1) ? (s * XM_INV_SQRT16) : s;
                }
                if (u_hout == 2) {
                    u_val = xm_h8_row(
                        slm_red_u[0][  0 + lane], slm_red_u[0][ 16 + lane],
                        slm_red_u[0][ 32 + lane], slm_red_u[0][ 48 + lane],
                        slm_red_u[0][ 64 + lane], slm_red_u[0][ 80 + lane],
                        slm_red_u[0][ 96 + lane], slm_red_u[0][112 + lane], sg_n);
                } else {
                    const float s = slm_red_u[0][c128];
                    u_val = (u_hout == 1) ? (s * XM_INV_SQRT16) : s;
                }
                g_val = (g_val * (float)svh_base[gn]) * (meta.gate_g * XM_FOLD3_ALPHA);
                u_val = (u_val * (float)svh_base[I_local + gn]) * (meta.up_g * XM_FOLD3_ALPHA);
                const float gf = xm_bf16_to_f32(xm_f32_to_bf16_rne(g_val));
                const float uf = xm_bf16_to_f32(xm_f32_to_bf16_rne(u_val));
                const float out_f = (gf / (1.0f + exp(-gf))) * uf;
                d_exp_act[(size_t)p * (size_t)I_local + (size_t)gn] = xm_f32_to_bf16_rne(out_f);
            }
        }
        return;
    }
#endif

    // Phase B3 Crown: 64-SG parallel Gate (sg 0..31) + Up (sg 32..63) for ALL even B16 n16 in [12..80]
    // (zero slm_tw use -> 2x occupancy + 1-pass SiLU*Up fusion for mixed/fractional/4-bucket experts!).
    const bool fast_par_even =
        ((meta.gate_flags & XF_MOE_FLAG_IS_B18) == 0u) &&
        ((meta.up_flags   & XF_MOE_FLAG_IS_B18) == 0u) &&
        (meta.gate_n16 >= 12u && meta.gate_n16 <= 80u && (meta.gate_n16 & 1u) == 0u) &&
        (meta.up_n16   >= 12u && meta.up_n16   <= 80u && (meta.up_n16   & 1u) == 0u);
    if (fast_par_even) {
        const int sg_p   = sg >> 5;
        const int sg_loc = sg & 31;
        const int sg_k   = (sg >> 3) & 3;
        const int sg_n   = sg & 7;
        const int odd    = lane & 1;
        const int tn     = (wg_n0 >> 4) + sg_n;
        const bool share_x = ((meta.gate_flags & XF_MOE_FLAG_SHARE_GU_SUH) != 0u);
        const int xp_sel = share_x ? 0 : sg_p;

        const uint p_off   = (sg_p == 0) ? meta.gate_off    : meta.up_off;
        const uint p_n16   = (sg_p == 0) ? meta.gate_n16    : meta.up_n16;
        const uint p_mask  = (sg_p == 0) ? meta.gate_mask16 : meta.up_mask16;
        const uint p_flags = (sg_p == 0) ? meta.gate_flags  : meta.up_flags;
        __global const uchar  *w_p   = slot_base + (ulong)p_off;
        __global const ushort *suh_p = suh_base + (size_t)(sg_p * H);
        const int p_hin  = (int)((p_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
        const int p_hout = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
        const int p_usuh = (int)((p_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
        const bool p_w2d =
            ((p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u) &&
            ((H & 127) == 0) && ((I_local & 127) == 0) &&
            (p_mask == 0u) && (p_n16 == 64u || p_n16 == 48u);
        const int w_x0   = tn * 16;
        const int w_wb   = I_local * 4;
        const int w_rows = (p_n16 == 64u) ? (tiles_k * 2) : ((tiles_k * 3) >> 1);
#else
        const bool p_w2d = false;
#endif

        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int b0 = 0; b0 < n_kblk; b0 += 16) {
            const int b_end = min(b0 + 16, n_kblk);
            if (sg_loc < 16 && (!share_x || sg_p == 0)) {
                const int blk_fill = b0 + sg_loc;
                if (blk_fill < b_end) {
                    const int k_base = blk_fill << 7;
                    float v[8];
                    if (k_base + 128 <= H) {
                        const ushort8 xr = intel_sub_group_block_read_us8(x_tok + k_base);
                        const ushort8 sr = (p_usuh != 0) ? intel_sub_group_block_read_us8(suh_p + k_base) : (ushort8)(0x3F80u);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float xv = xm_bf16_to_f32(xr[j]);
                            if (p_usuh == 1) xv *= xm_bf16_to_f32(sr[j]);
                            else if (p_usuh == 2) xv *= (float)as_half(sr[j]);
                            v[j] = xv;
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int idx = k_base + (j << 4) + lane;
                            if (idx < H) {
                                float xv = xm_bf16_to_f32(x_tok[idx]);
                                if (p_usuh == 1) xv *= xm_bf16_to_f32(suh_p[idx]);
                                else if (p_usuh == 2) xv *= (float)as_half(suh_p[idx]);
                                v[j] = xv;
                            } else {
                                v[j] = 0.0f;
                            }
                        }
                    }
                    if (p_hin == 2) {
                        xm_fwht128_sg16(v, lane);
                    } else if (p_hin == 1) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) v[j] = xm_fwht16_lane(v[j], lane) * XM_INV_SQRT16;
                    }
                    const half8 hv = (half8)(
                        (half)v[0], (half)v[1], (half)v[2], (half)v[3],
                        (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
                    intel_sub_group_block_write_us8((__local ushort *)&slm_xf[sg_p][sg_loc][0], as_ushort8(hv));
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (tn < tiles_n) {
#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
                if (p_w2d) {
                    if (p_n16 == 64u) {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int blk = b0 + sg_k; blk < b_end; blk += 4) {
                            const ushort8 xraw = intel_sub_group_block_read_us8((__local const ushort *)&slm_xf[xp_sel][blk - b0][0]);
                            xm_dec_step_k4_blk_w2d(w_p, w_wb, w_rows, w_x0, blk, xraw, &acc0, &acc1, lane);
                        }
                    } else {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int blk = b0 + sg_k; blk < b_end; blk += 4) {
                            const ushort8 xraw = intel_sub_group_block_read_us8((__local const ushort *)&slm_xf[xp_sel][blk - b0][0]);
                            xm_dec_step_k3_blk_w2d(w_p, w_wb, w_rows, w_x0, blk, xraw, &acc0, &acc1, lane);
                        }
                    }
                } else
#endif
                {
                    __attribute__((opencl_unroll_hint(1)))
                    for (int blk = b0 + sg_k; blk < b_end; blk += 4) {
                        __local const half *xp_blk = slm_xf[xp_sel][blk - b0] + (odd << 2);
                        xm_accum_kblk_even(w_p, xp_blk, blk << 3, tiles_k, tiles_n, tn,
                                           p_n16, p_mask, lane, &acc0, &acc1);
                    }
                }
            }
            if (b_end < n_kblk) barrier(CLK_LOCAL_MEM_FENCE);
        }

        float acc_comb;
        int dst_c;
        if (p_w2d) {
            acc_comb = acc0 + acc1;
            dst_c = sg_n * 16 + lane;
        } else {
            const float s0 = acc0 + sub_group_shuffle_xor(acc0, 1);
            const float s1 = acc1 + sub_group_shuffle_xor(acc1, 1);
            acc_comb = (odd == 0) ? s0 : s1;
            const int mc16 = (lane >> 1) + ((lane & 1) << 3);
            dst_c = sg_n * 16 + mc16;
        }
        if (sg_p == 0) slm_red[sg_k][dst_c]   = acc_comb;
        else           slm_red_u[sg_k][dst_c] = acc_comb;
        barrier(CLK_LOCAL_MEM_FENCE);

        const int c128 = sg_n * 16 + lane;
        if (sg_k == 0) {
            if (sg_p == 0) {
                const float s = (slm_red[0][c128] + slm_red[1][c128])
                              + (slm_red[2][c128] + slm_red[3][c128]);
                slm_red[0][c128] = (p_hout != 0) ? xm_fwht16_lane(s, lane) : s;
            } else {
                const float s = (slm_red_u[0][c128] + slm_red_u[1][c128])
                              + (slm_red_u[2][c128] + slm_red_u[3][c128]);
                slm_red_u[0][c128] = (p_hout != 0) ? xm_fwht16_lane(s, lane) : s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg_p == 0 && sg_k == 0) {
            const int gn = wg_n0 + c128;
            if (gn < I_local) {
                const int g_hout = (int)((meta.gate_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
                const int u_hout = (int)((meta.up_flags   >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
                float g_val, u_val;
                if (g_hout == 2) {
                    g_val = xm_h8_row(
                        slm_red[0][  0 + lane], slm_red[0][ 16 + lane],
                        slm_red[0][ 32 + lane], slm_red[0][ 48 + lane],
                        slm_red[0][ 64 + lane], slm_red[0][ 80 + lane],
                        slm_red[0][ 96 + lane], slm_red[0][112 + lane], sg_n);
                } else {
                    const float s = slm_red[0][c128];
                    g_val = (g_hout == 1) ? (s * XM_INV_SQRT16) : s;
                }
                if (u_hout == 2) {
                    u_val = xm_h8_row(
                        slm_red_u[0][  0 + lane], slm_red_u[0][ 16 + lane],
                        slm_red_u[0][ 32 + lane], slm_red_u[0][ 48 + lane],
                        slm_red_u[0][ 64 + lane], slm_red_u[0][ 80 + lane],
                        slm_red_u[0][ 96 + lane], slm_red_u[0][112 + lane], sg_n);
                } else {
                    const float s = slm_red_u[0][c128];
                    u_val = (u_hout == 1) ? (s * XM_INV_SQRT16) : s;
                }
                g_val = (g_val * (float)svh_base[gn]) * (meta.gate_g * XM_FOLD3_ALPHA);
                u_val = (u_val * (float)svh_base[I_local + gn]) * (meta.up_g * XM_FOLD3_ALPHA);
                const float gf = xm_bf16_to_f32(xm_f32_to_bf16_rne(g_val));
                const float uf = xm_bf16_to_f32(xm_f32_to_bf16_rne(u_val));
                const float out_f = (gf / (1.0f + exp(-gf))) * uf;
                d_exp_act[(size_t)p * (size_t)I_local + (size_t)gn] = xm_f32_to_bf16_rne(out_f);
            }
        }
        return;
    }

    const int sg_n    = sg & 7;
    const int sg_k    = sg >> 3;
    const int odd     = lane & 1;
    const int tn      = (wg_n0 >> 4) + sg_n;
    const int n_j     = (n_kblk + 3) >> 2;
    const int share_x = (int)((meta.gate_flags & XF_MOE_FLAG_SHARE_GU_SUH) != 0u) && (n_kblk <= 16);

    __attribute__((opencl_unroll_hint(1)))
    for (int pj = 0; pj < 2; ++pj) {
        const uint p_off   = (pj == 0) ? meta.gate_off    : meta.up_off;
        const uint p_n16   = (pj == 0) ? meta.gate_n16    : meta.up_n16;
        const uint p_mask  = (pj == 0) ? meta.gate_mask16 : meta.up_mask16;
        const uint p_flags = (pj == 0) ? meta.gate_flags  : meta.up_flags;
        const float p_g_raw = (pj == 0) ? meta.gate_g     : meta.up_g;
        __global const uchar  *w_p   = slot_base + (ulong)p_off;
        __global const ushort *suh_p = suh_base + (size_t)(pj * H);
        __global const half   *svh_p = svh_base + (size_t)(pj * I_local);

        const int p_b18  = (int)(p_flags & XF_MOE_FLAG_IS_B18);
        const int p_hin  = (int)((p_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
        const int p_hout = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
        const int p_usuh = (int)((p_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
        const float p_g  = p_g_raw * ((p_b18 == 0 && p_n16 >= 12u && p_n16 <= 80u && (p_n16 & 1u) == 0u) ? XM_FOLD3_ALPHA : 1.0f);

        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int j0 = 0; j0 < n_j; j0 += 4) {
            const int j_end = min(j0 + 4, n_j);
            if (pj == 0 || !share_x) {
                xm_fill_slm_xf16(slm_xf[0], j0, j_end, n_kblk, x_tok, suh_p, H, p_usuh, p_hin, sg, lane);
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (sg < 32 && tn < tiles_n) {
                __attribute__((opencl_unroll_hint(1)))
                for (int j = j0; j < j_end; ++j) {
                    const int k_blk = j * 4 + sg_k;
                    if (k_blk < n_kblk) {
                        __local const half *xp_blk = slm_xf[0][((j - j0) << 2) + sg_k] + (odd << 2);
                        xm_accum_kblk(w_p, xp_blk, slm_tw[sg], k_blk << 3, tiles_k, tiles_n, tn,
                                      p_n16, p_mask, p_b18, lane, &acc0, &acc1);
                    }
                }
            }
            if (j_end < n_j && (pj == 0 || !share_x)) barrier(CLK_LOCAL_MEM_FENCE);
        }

        int gn = 0;
        const float val = xm_reduce_128_proj(acc0, acc1, odd, wg_n0, I_local, sg_n, sg_k, lane,
                                             svh_p, p_g, p_hout, slm_red, &gn);
        if (pj == 0) {
            if (sg_k == 0) {
                slm_gate[sg_n * 16 + lane] = xm_bf16_to_f32(xm_f32_to_bf16_rne(val));
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        } else if (sg_k == 0 && gn < I_local) {
            const float gf = slm_gate[sg_n * 16 + lane];
            const float uf = xm_bf16_to_f32(xm_f32_to_bf16_rne(val));
            const float out_f = (gf / (1.0f + exp(-gf))) * uf;
            d_exp_act[(size_t)p * (size_t)I_local + (size_t)gn] = xm_f32_to_bf16_rne(out_f);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: GPU-Driven Zero-Sync Grouped M=1 Down Projection (2 K-slices, 16 SGs = 256 threads!)
//   Grid:  (ceil(H / 128), P, 1)  -> 128 WGs on H=2048, top_k=8 (4 WGs/XeCore = 64 SGs/XeCore = 100% occ!)
//   Local: (256, 1, 1)            -> 16 SGs (8 N-tiles x 2 K-slices), 0 spills bmg_g21+bmg_g31
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_grouped_m1_down(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_topk_ids,
    __global const ushort                   *__restrict d_exp_act,
    __global ushort                         *__restrict d_exp_out,
    const ulong expert_stride_bytes,
    const uint  suh_stride,
    const uint  svh_stride,
    const int   H,
    const int   I_local,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_kred[4][8][16];
    __local float slm_red[8][16];
    __local half slm_xf[8][128];
    __local ushort slm_tw[8][96];

    const int wg_n0 = (int)get_group_id(0) * 128;
    const int p     = (int)get_group_id(1);
    if (wg_n0 >= H) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_n = sg & 7;
    const int sg_k = sg >> 3;  // 0 or 1 (2 K-slices -> 16 SGs/WG x 4 WGs/XeCore = 64 SGs/XeCore = 100% occupancy!)
    const int lid  = sg_n * 16 + lane;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (sg_k == 0 && wg_n0 + lid < H) {
            d_exp_out[(size_t)p * (size_t)H + (size_t)(wg_n0 + lid)] = (ushort)0;
        }
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    __global const uchar  *w_down = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.down_off;
    __global const ushort *suh_d  = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * H);
    __global const half   *svh_d  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(2 * I_local);
    __global const ushort *act_p  = d_exp_act + (size_t)p * (size_t)I_local;

    const int d_b18  = (int)(meta.down_flags & XF_MOE_FLAG_IS_B18);
    const int d_hin  = (int)((meta.down_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int d_hout = (int)((meta.down_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);

    const int tiles_n = H >> 4;
    const int tiles_k = I_local >> 4;
    const int tn      = (wg_n0 >> 4) + sg_n;
    const int n_kblk  = (I_local + 127) >> 7;
    const int gn      = wg_n0 + lid;

#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
    const bool fast_w2d =
        ((meta.down_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u) &&
        ((I_local & 127) == 0) && ((H & 127) == 0) &&
        (d_b18 == 0) && (meta.down_mask16 == 0u) &&
        (meta.down_n16 == 64u || meta.down_n16 == 48u);
    if (fast_w2d) {
        const int w_wb   = H * 4;
        const int w_rows = (meta.down_n16 == 64u) ? (tiles_k * 2) : ((tiles_k * 3) >> 1);
        const int w_x0   = tn * 16;
        float ks_a = 0.0f, ks_b = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int b0 = 0; b0 < n_kblk; b0 += 8) {
            const int b_end = min(b0 + 8, n_kblk);
            if (sg < 8) {
                const int blk_fill = b0 + sg;
                if (blk_fill < b_end) {
                    const int k_base = blk_fill << 7;
                    const ushort8 xr = intel_sub_group_block_read_us8(act_p + k_base);
                    const ushort8 sr = (d_usuh != 0) ? intel_sub_group_block_read_us8(suh_d + k_base) : (ushort8)(0x3F80u);
                    float v[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float xv = xm_bf16_to_f32(xr[j]);
                        if (d_usuh == 1) xv *= xm_bf16_to_f32(sr[j]);
                        else if (d_usuh == 2) xv *= (float)as_half(sr[j]);
                        v[j] = xv;
                    }
                    if (d_hin == 2) {
                        xm_fwht128_sg16(v, lane);
                    } else if (d_hin == 1) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) v[j] = xm_fwht16_lane(v[j], lane) * XM_INV_SQRT16;
                    }
                    const half8 hv = (half8)(
                        (half)v[0], (half)v[1], (half)v[2], (half)v[3],
                        (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
                    intel_sub_group_block_write_us8((__local ushort *)&slm_xf[sg][0], as_ushort8(hv));
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (meta.down_n16 == 64u) {
                __attribute__((opencl_unroll_hint(1)))
                for (int blk = b0 + sg_k; blk < b_end; blk += 2) {
                    const ushort8 xraw = intel_sub_group_block_read_us8((__local const ushort *)&slm_xf[blk - b0][0]);
                    float ae = 0.0f, ao = 0.0f;
                    xm_dec_step_k4_blk_w2d(w_down, w_wb, w_rows, w_x0, blk, xraw, &ae, &ao, lane);
                    const float acc = ae + ao;
                    if ((blk & 2) == 0) ks_a += acc;
                    else                ks_b += acc;
                }
            } else {
                __attribute__((opencl_unroll_hint(1)))
                for (int blk = b0 + sg_k; blk < b_end; blk += 2) {
                    const ushort8 xraw = intel_sub_group_block_read_us8((__local const ushort *)&slm_xf[blk - b0][0]);
                    float ae = 0.0f, ao = 0.0f;
                    xm_dec_step_k3_blk_w2d(w_down, w_wb, w_rows, w_x0, blk, xraw, &ae, &ao, lane);
                    const float acc = ae + ao;
                    if ((blk & 2) == 0) ks_a += acc;
                    else                ks_b += acc;
                }
            }
            if (b_end < n_kblk) barrier(CLK_LOCAL_MEM_FENCE);
        }
        slm_kred[sg_k][sg_n][lane]     = ks_a;
        slm_kred[sg_k + 2][sg_n][lane] = ks_b;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_k == 0) {
            const float acc = (slm_kred[0][sg_n][lane] + slm_kred[1][sg_n][lane])
                            + (slm_kred[2][sg_n][lane] + slm_kred[3][sg_n][lane]);
            if (d_hout == 2) slm_red[sg_n][lane] = xm_fwht16_lane(acc, lane);
            else             slm_red[sg_n][lane] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_k == 0 && gn < H) {
            float out_f = slm_red[sg_n][lane];
            if (d_hout == 2) {
                out_f = xm_h8_row(
                    slm_red[0][lane], slm_red[1][lane], slm_red[2][lane], slm_red[3][lane],
                    slm_red[4][lane], slm_red[5][lane], slm_red[6][lane], slm_red[7][lane], sg_n);
            } else if (d_hout == 1) {
                out_f = xm_fwht16_lane(out_f, lane) * XM_INV_SQRT16;
            }
            d_exp_out[(size_t)p * (size_t)H + (size_t)gn] = xm_f32_to_bf16_rne(out_f * (float)svh_d[gn] * (meta.down_g * XM_FOLD3_ALPHA));
        }
        return;
    }
#endif

    const int odd = lane & 1;
    const bool d_even_fast = (d_b18 == 0 && meta.down_n16 >= 12u && meta.down_n16 <= 80u && (meta.down_n16 & 1u) == 0u);
    float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int b0 = 0; b0 < n_kblk; b0 += 8) {
        const int b_end = min(b0 + 8, n_kblk);
        if (sg < 8) {
            const int blk_fill = b0 + sg;
            if (blk_fill < b_end) {
                const int k_base = blk_fill << 7;
                float v[8];
                if (k_base + 128 <= I_local) {
                    const ushort8 xr = intel_sub_group_block_read_us8(act_p + k_base);
                    const ushort8 sr = (d_usuh != 0) ? intel_sub_group_block_read_us8(suh_d + k_base) : (ushort8)(0x3F80u);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float xv = xm_bf16_to_f32(xr[j]);
                        if (d_usuh == 1) xv *= xm_bf16_to_f32(sr[j]);
                        else if (d_usuh == 2) xv *= (float)as_half(sr[j]);
                        v[j] = xv;
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int idx = k_base + (j << 4) + lane;
                        if (idx < I_local) {
                            float xv = xm_bf16_to_f32(act_p[idx]);
                            if (d_usuh == 1) xv *= xm_bf16_to_f32(suh_d[idx]);
                            else if (d_usuh == 2) xv *= (float)as_half(suh_d[idx]);
                            v[j] = xv;
                        } else {
                            v[j] = 0.0f;
                        }
                    }
                }
                if (d_hin == 2) {
                    xm_fwht128_sg16(v, lane);
                } else if (d_hin == 1) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = xm_fwht16_lane(v[j], lane) * XM_INV_SQRT16;
                }
                __local half *dst = slm_xf[sg];
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[(j << 4) + lane] = (half)v[j];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (d_even_fast) {
            if (tn < tiles_n) {
                __attribute__((opencl_unroll_hint(1)))
                for (int blk = b0 + sg_k; blk < b_end; blk += 2) {
                    float a0 = 0.0f, a1 = 0.0f;
                    __local const half *xp_blk = slm_xf[blk - b0] + (odd << 2);
                    xm_accum_kblk_even(w_down, xp_blk, blk << 3, tiles_k, tiles_n, tn,
                                       meta.down_n16, meta.down_mask16, lane, &a0, &a1);
                    const float s0 = a0 + sub_group_shuffle_xor(a0, 1);
                    const float s1 = a1 + sub_group_shuffle_xor(a1, 1);
                    const float sv = (odd == 0) ? s0 : s1;
                    if ((blk & 2) == 0) ks0 += sv;
                    else                ks1 += sv;
                }
            }
        } else if (sg_k == 0 && tn < tiles_n) {
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = b0; blk < b_end; ++blk) {
                float a0 = 0.0f, a1 = 0.0f;
                __local const half *xp_blk = slm_xf[blk - b0] + (odd << 2);
                xm_accum_kblk_slow(w_down, xp_blk, slm_tw[sg_n], blk << 3, tiles_k, tiles_n, tn,
                                   meta.down_n16, meta.down_mask16, d_b18, lane, &a0, &a1);
                const float s0 = a0 + sub_group_shuffle_xor(a0, 1);
                const float s1 = a1 + sub_group_shuffle_xor(a1, 1);
                const float sv = (odd == 0) ? s0 : s1;
                const int b4 = blk & 3;
                if (b4 == 0) ks0 += sv;
                else if (b4 == 1) ks1 += sv;
                else if (b4 == 2) ks2 += sv;
                else ks3 += sv;
            }
        }
        if (b_end < n_kblk) barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int mc16 = (lane >> 1) + ((lane & 1) << 3);
    if (d_even_fast) {
        slm_kred[sg_k][sg_n][mc16]     = ks0;
        slm_kred[sg_k + 2][sg_n][mc16] = ks1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_k == 0) {
            const float val = (slm_kred[0][sg_n][lane] + slm_kred[1][sg_n][lane])
                            + (slm_kred[2][sg_n][lane] + slm_kred[3][sg_n][lane]);
            if (d_hout == 2) slm_red[sg_n][lane] = xm_fwht16_lane(val, lane);
            else             slm_red[sg_n][lane] = val;
        }
    } else if (sg_k == 0) {
        const float acc_comb = (ks0 + ks1) + (ks2 + ks3);
        slm_red[sg_n][mc16] = acc_comb;
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        float val = slm_red[sg_n][lane];
        if (d_hout == 2) slm_red[sg_n][lane] = xm_fwht16_lane(val, lane);
        else             slm_red[sg_n][lane] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_k == 0 && gn < H) {
        float val = slm_red[sg_n][lane];
        if (d_hout == 2) {
            val = xm_h8_row(
                slm_red[0][lane], slm_red[1][lane], slm_red[2][lane], slm_red[3][lane],
                slm_red[4][lane], slm_red[5][lane], slm_red[6][lane], slm_red[7][lane], sg_n);
        } else if (d_hout == 1) {
            val = xm_fwht16_lane(val, lane) * XM_INV_SQRT16;
        }
        const float d_g = meta.down_g * (d_even_fast ? XM_FOLD3_ALPHA : 1.0f);
        d_exp_out[(size_t)p * (size_t)H + (size_t)gn] = xm_f32_to_bf16_rne(val * (float)svh_d[gn] * d_g);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Flat [n, I] gate + [n, I] up -> [n, I] SiLU(gate) * up (zero repack D2D!)
//   Grid:  (ceil(I / 2048), n, 1), Local: (256, 1, 1)
// ---------------------------------------------------------------------------
__kernel void xefitq_v4_moe_repack_silu_mul(
    __global const ushort *__restrict d_gate, // [n, I] BF16
    __global const ushort *__restrict d_up,   // [n, I] BF16
    __global ushort       *__restrict d_act,  // [n, I] BF16
    const int I
) {
    const int tid  = (int)get_global_id(0);
    const int row  = (int)get_group_id(1);
    const int base = tid << 3;
    if (base >= I) return;
    __global const ushort *gr = d_gate + (size_t)row * (size_t)I;
    __global const ushort *ur = d_up   + (size_t)row * (size_t)I;
    __global ushort       *orow = d_act + (size_t)row * (size_t)I;
    if ((I & 7) == 0 && base + 8 <= I) {
        const uint4 gv = vload4((size_t)tid, (__global const uint *)gr);
        const uint4 uv = vload4((size_t)tid, (__global const uint *)ur);
        ushort ov[8];
        #define XM_SM_PAIR(GW, UW, D0, D1) do { \
            const float _g0 = as_float(((GW) & 0xFFFFu) << 16); \
            const float _u0 = as_float(((UW) & 0xFFFFu) << 16); \
            (D0) = xm_f32_to_bf16_rne((_g0 / (1.0f + exp(-_g0))) * _u0); \
            const float _g1 = as_float((GW) & 0xFFFF0000u); \
            const float _u1 = as_float((UW) & 0xFFFF0000u); \
            (D1) = xm_f32_to_bf16_rne((_g1 / (1.0f + exp(-_g1))) * _u1); \
        } while (0)
        XM_SM_PAIR(gv.x, uv.x, ov[0], ov[1]);
        XM_SM_PAIR(gv.y, uv.y, ov[2], ov[3]);
        XM_SM_PAIR(gv.z, uv.z, ov[4], ov[5]);
        XM_SM_PAIR(gv.w, uv.w, ov[6], ov[7]);
        #undef XM_SM_PAIR
        const uint4 out4 = (uint4)(
            (uint)ov[0] | ((uint)ov[1] << 16),
            (uint)ov[2] | ((uint)ov[3] << 16),
            (uint)ov[4] | ((uint)ov[5] << 16),
            (uint)ov[6] | ((uint)ov[7] << 16));
        vstore4(out4, (size_t)tid, (__global uint *)orow);
    } else {
        for (int j = 0; j < 8; ++j) {
            const int i = base + j;
            if (i < I) {
                const float g = xm_bf16_to_f32(gr[i]);
                const float u = xm_bf16_to_f32(ur[i]);
                orow[i] = xm_f32_to_bf16_rne((g / (1.0f + exp(-g))) * u);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Batched Row Scatter d_src[r, H] -> d_dst[d_dst_idx[r], H]
//   Grid:  (n, 1, 1), Local: (256, 1, 1)
// ---------------------------------------------------------------------------
__kernel void xefitq_v4_moe_scatter_rows(
    __global const ushort *__restrict d_src,     // [n, H] BF16
    __global ushort       *__restrict d_dst,     // [P, H] BF16
    __global const int    *__restrict d_dst_idx, // [n] destination row index p
    const int H
) {
    const int row   = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int dst_p = d_dst_idx[row];
    if (dst_p < 0) return;
    if ((H & 7) == 0) {
        const int n_vec = H >> 3;
        __global const uint4 *s4 = (__global const uint4 *)(d_src + (size_t)row * (size_t)H);
        __global uint4       *d4 = (__global uint4 *)(d_dst + (size_t)dst_p * (size_t)H);
        for (int v = lid; v < n_vec; v += 256) {
            d4[v] = s4[v];
        }
    } else {
        __global const ushort *s = d_src + (size_t)row * (size_t)H;
        __global ushort       *d = d_dst + (size_t)dst_p * (size_t)H;
        for (int h = lid; h < H; h += 256) {
            d[h] = s[h];
        }
    }
}

// ===========================================================================
// Wave 5: Zero-Sync GPU-Driven Bucketed INT8 XMX Prefill MoE (M > grouped_max_m)
// Eliminates host d2h/h2d/sync AND per-expert launch storms (2,304 -> 6 launches/layer!).
// Pure 128-GRF, 0 B spill on bmg_g21 & bmg_g31, 0 FP64.
// ===========================================================================

#define XM_C0_3600_BITS     0x1F6Cu
#define XM_C1_3600_BITS     0x08BFu
#define XM_BIAS_3600        0x3600u
#define XM_SW_3600_F32      0.031926673228f
#define XM_FP32_MAGIC_BIAS  12582912.0f

#ifdef XEFITQ_PORTABLE_CPU
inline ushort xm_f32_to_bf16_hw(const float f) { return xm_f32_to_bf16_rne(f); }
inline void xm_sg_store_uc8(__global uchar *p, const uchar8 v, const int lane) {
    p[0 * 16 + lane] = v.s0; p[1 * 16 + lane] = v.s1;
    p[2 * 16 + lane] = v.s2; p[3 * 16 + lane] = v.s3;
    p[4 * 16 + lane] = v.s4; p[5 * 16 + lane] = v.s5;
    p[6 * 16 + lane] = v.s6; p[7 * 16 + lane] = v.s7;
}
inline ushort8 xm_sg_load_us8(__global const ushort *p, const int lane) {
    return (ushort8)(
        p[0 * 16 + lane], p[1 * 16 + lane], p[2 * 16 + lane], p[3 * 16 + lane],
        p[4 * 16 + lane], p[5 * 16 + lane], p[6 * 16 + lane], p[7 * 16 + lane]);
}
inline void xm_sg_store_us8(__global ushort *p, const ushort8 v, const int lane) {
    p[0 * 16 + lane] = v.s0; p[1 * 16 + lane] = v.s1;
    p[2 * 16 + lane] = v.s2; p[3 * 16 + lane] = v.s3;
    p[4 * 16 + lane] = v.s4; p[5 * 16 + lane] = v.s5;
    p[6 * 16 + lane] = v.s6; p[7 * 16 + lane] = v.s7;
}
inline float8 xm_sg_load_f8(__global const float *p, const int lane) {
    return (float8)(
        p[0 * 16 + lane], p[1 * 16 + lane], p[2 * 16 + lane], p[3 * 16 + lane],
        p[4 * 16 + lane], p[5 * 16 + lane], p[6 * 16 + lane], p[7 * 16 + lane]);
}
inline void xm_sg_zero_f8(__global float *p, const int lane) {
    p[0 * 16 + lane] = 0.0f; p[1 * 16 + lane] = 0.0f;
    p[2 * 16 + lane] = 0.0f; p[3 * 16 + lane] = 0.0f;
    p[4 * 16 + lane] = 0.0f; p[5 * 16 + lane] = 0.0f;
    p[6 * 16 + lane] = 0.0f; p[7 * 16 + lane] = 0.0f;
}
#else
inline ushort xm_f32_to_bf16_hw(const float f) { return intel_convert_bfloat16_as_ushort(f); }
inline void xm_sg_store_uc8(__global uchar *p, const uchar8 v, const int lane) {
    (void)lane;
    intel_sub_group_block_write_uc8(p, v);
}
inline ushort8 xm_sg_load_us8(__global const ushort *p, const int lane) {
    (void)lane;
    return intel_sub_group_block_read_us8(p);
}
inline void xm_sg_store_us8(__global ushort *p, const ushort8 v, const int lane) {
    (void)lane;
    intel_sub_group_block_write_us8(p, v);
}
inline float8 xm_sg_load_f8(__global const float *p, const int lane) {
    (void)lane;
    return as_float8(intel_sub_group_block_read8((__global const uint *)p));
}
inline void xm_sg_zero_f8(__global float *p, const int lane) {
    (void)lane;
    intel_sub_group_block_write8((__global uint *)p, (uint8)(0u));
}
#endif

// Exact FP32 stage-pipelined 16-point Sylvester FWHT on float8 (0-ULP bit-exact, zero selects, 0 extra GRFs)
inline float8 xm_fwht16_fast_f8(float8 x, const uint m1, const uint m2, const uint m4, const uint m8) {
#define XM_F16_S(V, STEP, MASK) do { \
    const float8 _o = (float8)( \
        sub_group_shuffle_xor((V).s0, STEP), sub_group_shuffle_xor((V).s1, STEP), \
        sub_group_shuffle_xor((V).s2, STEP), sub_group_shuffle_xor((V).s3, STEP), \
        sub_group_shuffle_xor((V).s4, STEP), sub_group_shuffle_xor((V).s5, STEP), \
        sub_group_shuffle_xor((V).s6, STEP), sub_group_shuffle_xor((V).s7, STEP)); \
    (V) = (float8)( \
        as_float(as_uint((V).s0) ^ (MASK)) + _o.s0, as_float(as_uint((V).s1) ^ (MASK)) + _o.s1, \
        as_float(as_uint((V).s2) ^ (MASK)) + _o.s2, as_float(as_uint((V).s3) ^ (MASK)) + _o.s3, \
        as_float(as_uint((V).s4) ^ (MASK)) + _o.s4, as_float(as_uint((V).s5) ^ (MASK)) + _o.s5, \
        as_float(as_uint((V).s6) ^ (MASK)) + _o.s6, as_float(as_uint((V).s7) ^ (MASK)) + _o.s7); \
} while (0)
    XM_F16_S(x, 1, m1);
    XM_F16_S(x, 2, m2);
    XM_F16_S(x, 4, m4);
    XM_F16_S(x, 8, m8);
#undef XM_F16_S
    return x;
}

inline float8 xm_fwht128_fp32(const float8 x, const uint m1, const uint m2, const uint m4, const uint m8) {
    const float8 t = xm_fwht16_fast_f8(x, m1, m2, m4, m8);
    const float a0 = t.s0 + t.s1, a1 = t.s0 - t.s1, a2 = t.s2 + t.s3, a3 = t.s2 - t.s3;
    const float a4 = t.s4 + t.s5, a5 = t.s4 - t.s5, a6 = t.s6 + t.s7, a7 = t.s6 - t.s7;
    const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    return (float8)(
        (b0 + b4) * XM_INV_SQRT128, (b1 + b5) * XM_INV_SQRT128,
        (b2 + b6) * XM_INV_SQRT128, (b3 + b7) * XM_INV_SQRT128,
        (b0 - b4) * XM_INV_SQRT128, (b1 - b5) * XM_INV_SQRT128,
        (b2 - b6) * XM_INV_SQRT128, (b3 - b7) * XM_INV_SQRT128);
}

#ifndef XEFITQ_PORTABLE_CPU
// XMX FP16 DPAS H_16 unit matrix (+/-1.0h: 0x3C00 / 0xBC00, 10-bit mantissa + FP32 acc)
inline int8 xm_build_h16_f16_unit(const int lane) {
    int8 b;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const ushort h0 = (popcount((uint)((2 * i)     & lane)) & 1u) ? (ushort)0xBC00u : (ushort)0x3C00u;
        const ushort h1 = (popcount((uint)((2 * i + 1) & lane)) & 1u) ? (ushort)0xBC00u : (ushort)0x3C00u;
        b[i] = as_int((ushort2)(h0, h1));
    }
    return b;
}

// 22-bit EXACT int32->(hi,lo) FP16 2-DPAS 16-pt Sylvester FWHT for INT8 DPAS accumulators (0-ULP bit-exact!)
inline float8 xm_fwht16_dpas_exact_i8(const int8 a, const int8 h16_f16) {
    const int8   lo_i = a & (int8)(0x7FF);
    const int8   hi_i = a >> 11;
    const float8 t0   = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(convert_half8(hi_i)), h16_f16, (float8)(0.0f));
    return intel_sub_group_f16_f16_matrix_mad_k16(as_short8(convert_half8(lo_i)), h16_f16, t0 * 2048.0f);
}

// Exact FP32 128-point scaled Sylvester FWHT (0-ULP bit-exact with xf_fwht128_sg16)
#define XM_FWHT_INIT() \
    const uint _xm_m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint _xm_m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint _xm_m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint _xm_m8 = (lane & 8) ? 0x80000000u : 0u;
#define XM_FWHT128_SCALED(X) xm_fwht128_fp32((X), _xm_m1, _xm_m2, _xm_m4, _xm_m8)
#else
#define XM_FWHT_INIT() \
    const uint _xm_m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint _xm_m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint _xm_m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint _xm_m8 = (lane & 8) ? 0x80000000u : 0u;
#define XM_FWHT128_SCALED(X) xm_fwht128_fp32((X), _xm_m1, _xm_m2, _xm_m4, _xm_m8)
#endif

inline float xm_suh_decode(const ushort raw, const int use_suh) {
    return (use_suh == 1) ? xm_bf16_to_f32(raw) : ((use_suh == 2) ? (float)as_half(raw) : 1.0f);
}

inline float8 xm_mul_suh_f8(const float8 x, const ushort8 sr, const int use_suh) {
    if (use_suh == 2) {
        return (float8)(
            x.s0 * (float)as_half(sr.s0), x.s1 * (float)as_half(sr.s1),
            x.s2 * (float)as_half(sr.s2), x.s3 * (float)as_half(sr.s3),
            x.s4 * (float)as_half(sr.s4), x.s5 * (float)as_half(sr.s5),
            x.s6 * (float)as_half(sr.s6), x.s7 * (float)as_half(sr.s7));
    }
    if (use_suh == 1) {
        return (float8)(
            x.s0 * xm_bf16_to_f32(sr.s0), x.s1 * xm_bf16_to_f32(sr.s1),
            x.s2 * xm_bf16_to_f32(sr.s2), x.s3 * xm_bf16_to_f32(sr.s3),
            x.s4 * xm_bf16_to_f32(sr.s4), x.s5 * xm_bf16_to_f32(sr.s5),
            x.s6 * xm_bf16_to_f32(sr.s6), x.s7 * xm_bf16_to_f32(sr.s7));
    }
    return x;
}

inline void xm_rot_vec8(float v[8], const int h_in_mode, const int lane) {
    if (h_in_mode == 2) {
        xm_fwht128_sg16(v, lane);
    } else if (h_in_mode == 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = xm_fwht16_lane(v[j], lane) * XM_INV_SQRT16;
    }
}

inline void xm_zero_a8_row(__global char *op, __global float *d_sx, const int row, const int K, const int sg, const int lane) {
    if (sg == 0 && lane == 0) d_sx[row] = 1e-12f;
    const int n128 = K >> 7;
    const uchar8 z = (uchar8)(0);
    for (int blk = sg; blk < n128; blk += 8) {
        xm_sg_store_uc8((__global uchar *)(op + (blk << 7)), z, lane);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Bucketed Gather + Suh + Hadamard + INT8 ActQ (Gate/Up)
//   Grid:  (P, 1, 1), Local: (128, 1, 1) (8 SGs of SIMD16)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_bucket_actq_s8(
    __global const ushort                   *__restrict d_x_bf16,
    __global const int                      *__restrict d_perm,
    __global const int                      *__restrict d_topk_ids,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global char                           *__restrict d_a8,
    __global float                          *__restrict d_sx,
    const uint suh_stride,
    const int  K,
    const int  top_k,
    const int  pj,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    __local float slm_red[8];
    const int r    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int p    = d_perm[r];
    __global char *op = d_a8 + (size_t)r * (size_t)K;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        xm_zero_a8_row(op, d_sx, r, K, sg, lane);
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_flags = (pj == 0) ? meta.gate_flags : meta.up_flags;
    const int  p_hin   = (int)((p_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int  p_usuh  = (int)((p_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int  tok_idx = (top_k > 0) ? (p / top_k) : 0;
    __global const ushort *xp    = d_x_bf16 + (size_t)tok_idx * (size_t)K;
    __global const ushort *suh_p = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(pj * K);
    const int n128 = K >> 7;

    if (n128 <= 16) {
        float vb[2][8];
        float sg_max = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                const int k0 = blk << 7;
                const ushort8 xr = xm_sg_load_us8(xp + k0, lane);
                const ushort8 sr = (p_usuh != 0) ? xm_sg_load_us8(suh_p + k0, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = xm_bf16_to_f32(xr[j]) * xm_suh_decode(sr[j], p_usuh);
                xm_rot_vec8(v, p_hin, lane);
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
        if (sg == 0 && lane == 0) d_sx[r] = scale;
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = valid_rmax ? vb[bi][j] : 0.0f;
                    ob[j] = (uchar)(as_uint(fma(val, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu);
                }
                xm_sg_store_uc8((__global uchar *)(op + (blk << 7)), ob, lane);
            }
        }
        return;
    }

    float sg_max = 0.0f;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 xr = xm_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (p_usuh != 0) ? xm_sg_load_us8(suh_p + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = xm_bf16_to_f32(xr[j]) * xm_suh_decode(sr[j], p_usuh);
        xm_rot_vec8(v, p_hin, lane);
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
    if (sg == 0 && lane == 0) d_sx[r] = scale;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 xr = xm_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (p_usuh != 0) ? xm_sg_load_us8(suh_p + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = xm_bf16_to_f32(xr[j]) * xm_suh_decode(sr[j], p_usuh);
        xm_rot_vec8(v, p_hin, lane);
        uchar8 ob;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = valid_rmax ? v[j] : 0.0f;
            ob[j] = (uchar)(as_uint(fma(val, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu);
        }
        xm_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5b: Token-Order Dual Gate+Up Suh + Hadamard + INT8 ActQ (K == 2048, top_k <= 8)
//   1 WG per token (Local=256 = 16 SGs = 128 cols/SG): reads X_bf16[tok] ONCE
//   into registers across all top_k experts, processes 2 experts per barrier
//   (halves barriers 8->4 & overlaps Suh loads!), and scatters via d_inv_perm.
//   Exact FP32 FWHT128 -> 0-ULP bit-identical to xefitq_v4_moe_bucket_actq_s8.
//   Grid: (M, 1, 1), Local: (256, 1, 1)  [128-GRF, 0 B spill]
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_bucket_actq_gu_tok_s8(
    __global const ushort                   *__restrict d_x_bf16,   // [M, 2048] BF16
    __global const int                      *__restrict d_inv_perm, // [P] orig -> bucket row
    __global const int                      *__restrict d_topk_ids, // [P]
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, // [E_loc]
    __global const ushort                   *__restrict d_suh_all,  // [E_loc, suh_stride]
    __global char                           *__restrict d_a8_g,     // [P, 2048] INT8
    __global char                           *__restrict d_a8_u,     // [P, 2048] INT8
    __global float                          *__restrict d_sx_g,     // [P] FP32
    __global float                          *__restrict d_sx_u,     // [P] FP32
    const uint suh_stride,
    const int  M,
    const int  K,
    const int  top_k,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    __local float slm_mg[8][16];
    __local float slm_mu[8][16];
    __local float slm_scg[8];
    __local float slm_scu[8];
    __local int   slm_pos[8];
    const int tok  = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (tok >= M || K != 2048 || top_k > 8) return;
    const int k0 = sg << 7;
    const ushort8 xr = xm_sg_load_us8(d_x_bf16 + (size_t)tok * (size_t)K + (size_t)k0, lane);
    const float8 xf = (float8)(
        xm_bf16_to_f32(xr.s0), xm_bf16_to_f32(xr.s1), xm_bf16_to_f32(xr.s2), xm_bf16_to_f32(xr.s3),
        xm_bf16_to_f32(xr.s4), xm_bf16_to_f32(xr.s5), xm_bf16_to_f32(xr.s6), xm_bf16_to_f32(xr.s7));
    const uint m1 = (lane & 1) ? 0x80000000u : 0u;
    const uint m2 = (lane & 2) ? 0x80000000u : 0u;
    const uint m4 = (lane & 4) ? 0x80000000u : 0u;
    const uint m8 = (lane & 8) ? 0x80000000u : 0u;
    const bool ep1 = (ep_size <= 1);
    const int base_orig = tok * top_k;
    for (int ki = 0; ki < top_k; ki += 2) {
        const int orig0 = base_orig + ki;
        const int pos0  = d_inv_perm[orig0];
        const int e0    = d_topk_ids[orig0];
        const int se0   = ep1 ? ((e0 >= 0 && e0 < E_total) ? e0 : -1)
                              : xm_resolve_local_slot(e0, E_total, E_loc, ep_rank, ep_size);
        const bool has1 = (ki + 1 < top_k);
        const int orig1 = has1 ? (orig0 + 1) : orig0;
        const int pos1  = has1 ? d_inv_perm[orig1] : 0;
        const int e1    = has1 ? d_topk_ids[orig1] : -1;
        const int se1   = has1 ? (ep1 ? ((e1 >= 0 && e1 < E_total) ? e1 : -1)
                                      : xm_resolve_local_slot(e1, E_total, E_loc, ep_rank, ep_size)) : -1;
        if (sg == 0 && lane == 0) {
            slm_pos[ki] = pos0;
            if (has1) slm_pos[ki + 1] = pos1;
        }

        int gu0 = 0, uu0 = 0, gu1 = 0, uu1 = 0;
        ushort8 sgr0 = (ushort8)(0x3F80u), sur0 = (ushort8)(0x3F80u);
        ushort8 sgr1 = (ushort8)(0x3F80u), sur1 = (ushort8)(0x3F80u);
        if (se0 >= 0) {
            const uint gf0 = d_exp_meta[se0].gate_flags;
            const uint uf0 = d_exp_meta[se0].up_flags;
            gu0 = (int)((gf0 >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
            uu0 = (int)((uf0 >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
            __global const ushort *sb0 = d_suh_all + (size_t)se0 * (size_t)suh_stride + (size_t)k0;
            if (gu0 != 0) sgr0 = xm_sg_load_us8(sb0, lane);
            if (uu0 != 0) sur0 = xm_sg_load_us8(sb0 + (size_t)K, lane);
        }
        if (se1 >= 0) {
            const uint gf1 = d_exp_meta[se1].gate_flags;
            const uint uf1 = d_exp_meta[se1].up_flags;
            gu1 = (int)((gf1 >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
            uu1 = (int)((uf1 >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
            __global const ushort *sb1 = d_suh_all + (size_t)se1 * (size_t)suh_stride + (size_t)k0;
            if (gu1 != 0) sgr1 = xm_sg_load_us8(sb1, lane);
            if (uu1 != 0) sur1 = xm_sg_load_us8(sb1 + (size_t)K, lane);
        }

        float8 vg0 = (float8)(0.0f), vu0 = (float8)(0.0f);
        float8 vg1 = (float8)(0.0f), vu1 = (float8)(0.0f);
        if (se0 >= 0) {
            float8 xg0, xu0;
            if (gu0 == 1 && uu0 == 1) {
                xg0 = xf * as_float8(convert_uint8(sgr0) << 16);
                xu0 = xf * as_float8(convert_uint8(sur0) << 16);
            } else {
                xg0 = xm_mul_suh_f8(xf, sgr0, gu0);
                xu0 = xm_mul_suh_f8(xf, sur0, uu0);
            }
            vg0 = xm_fwht128_fp32(xg0, m1, m2, m4, m8);
            vu0 = xm_fwht128_fp32(xu0, m1, m2, m4, m8);
            const float mg0 = sub_group_reduce_max(fmax(
                fmax(fmax(fabs(vg0.s0), fabs(vg0.s1)), fmax(fabs(vg0.s2), fabs(vg0.s3))),
                fmax(fmax(fabs(vg0.s4), fabs(vg0.s5)), fmax(fabs(vg0.s6), fabs(vg0.s7)))));
            const float mu0 = sub_group_reduce_max(fmax(
                fmax(fmax(fabs(vu0.s0), fabs(vu0.s1)), fmax(fabs(vu0.s2), fabs(vu0.s3))),
                fmax(fmax(fabs(vu0.s4), fabs(vu0.s5)), fmax(fabs(vu0.s6), fabs(vu0.s7)))));
            if (lane == 0) { slm_mg[ki][sg] = mg0; slm_mu[ki][sg] = mu0; }
        } else {
            const uchar8 z = (uchar8)(0);
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos0 * (size_t)K + (size_t)k0), z, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos0 * (size_t)K + (size_t)k0), z, lane);
            if (sg == 0 && lane == 0) { slm_scg[ki] = 1e-12f; slm_scu[ki] = 1e-12f; }
        }
        if (se1 >= 0) {
            float8 xg1, xu1;
            if (gu1 == 1 && uu1 == 1) {
                xg1 = xf * as_float8(convert_uint8(sgr1) << 16);
                xu1 = xf * as_float8(convert_uint8(sur1) << 16);
            } else {
                xg1 = xm_mul_suh_f8(xf, sgr1, gu1);
                xu1 = xm_mul_suh_f8(xf, sur1, uu1);
            }
            vg1 = xm_fwht128_fp32(xg1, m1, m2, m4, m8);
            vu1 = xm_fwht128_fp32(xu1, m1, m2, m4, m8);
            const float mg1 = sub_group_reduce_max(fmax(
                fmax(fmax(fabs(vg1.s0), fabs(vg1.s1)), fmax(fabs(vg1.s2), fabs(vg1.s3))),
                fmax(fmax(fabs(vg1.s4), fabs(vg1.s5)), fmax(fabs(vg1.s6), fabs(vg1.s7)))));
            const float mu1 = sub_group_reduce_max(fmax(
                fmax(fmax(fabs(vu1.s0), fabs(vu1.s1)), fmax(fabs(vu1.s2), fabs(vu1.s3))),
                fmax(fmax(fabs(vu1.s4), fabs(vu1.s5)), fmax(fabs(vu1.s6), fabs(vu1.s7)))));
            if (lane == 0) { slm_mg[ki + 1][sg] = mg1; slm_mu[ki + 1][sg] = mu1; }
        } else if (has1) {
            const uchar8 z = (uchar8)(0);
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos1 * (size_t)K + (size_t)k0), z, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos1 * (size_t)K + (size_t)k0), z, lane);
            if (sg == 0 && lane == 0) { slm_scg[ki + 1] = 1e-12f; slm_scu[ki + 1] = 1e-12f; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (se0 >= 0) {
            const float rmg = sub_group_reduce_max(slm_mg[ki][lane]);
            const float rmu = sub_group_reduce_max(slm_mu[ki][lane]);
            const bool vkg  = isfinite(rmg) && (rmg > 1e-12f);
            const bool vku  = isfinite(rmu) && (rmu > 1e-12f);
            const float ig  = vkg ? (127.0f / rmg) : 0.0f;
            const float iu  = vku ? (127.0f / rmu) : 0.0f;
            if (sg == 0 && lane == 0) {
                slm_scg[ki] = vkg ? fmax(rmg * (1.0f / 127.0f), 1e-12f) : 1e-12f;
                slm_scu[ki] = vku ? fmax(rmu * (1.0f / 127.0f), 1e-12f) : 1e-12f;
            }
            const uchar8 qg = (uchar8)(
                (uchar)(as_uint(fma(vkg ? vg0.s0 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s1 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s2 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s3 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s4 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s5 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s6 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s7 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            const uchar8 qu = (uchar8)(
                (uchar)(as_uint(fma(vku ? vu0.s0 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s1 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s2 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s3 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s4 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s5 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s6 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s7 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos0 * (size_t)K + (size_t)k0), qg, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos0 * (size_t)K + (size_t)k0), qu, lane);
        }
        if (se1 >= 0) {
            const float rmg = sub_group_reduce_max(slm_mg[ki + 1][lane]);
            const float rmu = sub_group_reduce_max(slm_mu[ki + 1][lane]);
            const bool vkg  = isfinite(rmg) && (rmg > 1e-12f);
            const bool vku  = isfinite(rmu) && (rmu > 1e-12f);
            const float ig  = vkg ? (127.0f / rmg) : 0.0f;
            const float iu  = vku ? (127.0f / rmu) : 0.0f;
            if (sg == 0 && lane == 0) {
                slm_scg[ki + 1] = vkg ? fmax(rmg * (1.0f / 127.0f), 1e-12f) : 1e-12f;
                slm_scu[ki + 1] = vku ? fmax(rmu * (1.0f / 127.0f), 1e-12f) : 1e-12f;
            }
            const uchar8 qg = (uchar8)(
                (uchar)(as_uint(fma(vkg ? vg1.s0 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s1 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s2 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s3 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s4 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s5 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s6 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s7 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            const uchar8 qu = (uchar8)(
                (uchar)(as_uint(fma(vku ? vu1.s0 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s1 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s2 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s3 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s4 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s5 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s6 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s7 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos1 * (size_t)K + (size_t)k0), qg, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos1 * (size_t)K + (size_t)k0), qu, lane);
        }
    }
    if (sg == 0) {
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < top_k) {
            const int p = slm_pos[lane];
            d_sx_g[p] = slm_scg[lane];
            d_sx_u[p] = slm_scu[lane];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 5c: Wave 7 Tile-Driven Bucket-Order Dual Gate+Up Suh + FWHT128 + INT8 ActQ
//   K == 2048. Grid: (max_tiles, tile_splits, 1), Local: (256, 1, 1) [128-GRF, 0 B spill].
//   Each WG processes a contiguous [r_beg, r_end) slice of ONE expert tile:
//     - Loads suh_g[e] and suh_u[e] ONCE into registers for all rows in the slice (16-32x less suh BW)
//     - Writes d_a8_g[row0 + rr] and d_a8_u[row0 + rr] 100% SEQUENTIALLY (no random scatter!)
//     - Reads d_x_bf16[tok] ONCE per (tok, e) pair for BOTH Gate & Up
//     - Processes 2 rows per barrier to halve barrier overhead
//     - Works for both C=16 (tile_sz=32, splits=1) and Prefill (tile_sz=64/128, splits=2/4)
//     - 0-ULP bit-identical to xefitq_v4_moe_bucket_actq_s8.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_bucket_actq_gu_tile_s8(
    __global const ushort                   *__restrict d_x_bf16,   // [M, 2048] BF16
    __global const int                      *__restrict d_tiles,    // [max_tiles, 3] (e, row0, nr)
    __global const int                      *__restrict d_ntiles,   // [1]
    __global const int                      *__restrict d_perm,     // [P] bucket row -> orig
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, // [E_loc]
    __global const ushort                   *__restrict d_suh_all,  // [E_loc, suh_stride]
    __global char                           *__restrict d_a8_g,     // [P, 2048] INT8
    __global char                           *__restrict d_a8_u,     // [P, 2048] INT8
    __global float                          *__restrict d_sx_g,     // [P] FP32
    __global float                          *__restrict d_sx_u,     // [P] FP32
    const uint suh_stride,
    const int  K,
    const int  top_k,
    const int  rows_per_wg,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    __local float slm_mg[2][16];
    __local float slm_mu[2][16];
    const int t    = (int)get_group_id(0);
    const int sp   = (int)get_group_id(1);
    if (t >= d_ntiles[0] || K != 2048) return;
    const int e    = d_tiles[3 * t + 0];
    const int row0 = d_tiles[3 * t + 1];
    const int nr   = d_tiles[3 * t + 2];
    const int r_beg = sp * rows_per_wg;
    if (r_beg >= nr) return;
    const int r_end = min(nr, r_beg + rows_per_wg);

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int k0   = sg << 7;
    const int se   = (ep_size <= 1) ? ((e >= 0 && e < E_total) ? e : -1)
                                    : xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (se < 0) {
        const uchar8 z = (uchar8)(0);
        for (int rr = r_beg; rr < r_end; ++rr) {
            const int pos = row0 + rr;
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos * (size_t)K + (size_t)k0), z, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos * (size_t)K + (size_t)k0), z, lane);
            if (sg == 0 && lane == 0) {
                d_sx_g[pos] = 1e-12f;
                d_sx_u[pos] = 1e-12f;
            }
        }
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[se];
    const int gu = (int)((meta.gate_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int uu = (int)((meta.up_flags   >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    __global const ushort *sb = d_suh_all + (size_t)se * (size_t)suh_stride + (size_t)k0;
    const ushort8 sgr = (gu != 0) ? xm_sg_load_us8(sb, lane) : (ushort8)(0x3F80u);
    const ushort8 sur = (uu != 0) ? xm_sg_load_us8(sb + (size_t)K, lane) : (ushort8)(0x3F80u);
    const float8 sg_f = xm_mul_suh_f8((float8)(1.0f), sgr, gu);
    const float8 su_f = xm_mul_suh_f8((float8)(1.0f), sur, uu);

    const uint m1 = (lane & 1) ? 0x80000000u : 0u;
    const uint m2 = (lane & 2) ? 0x80000000u : 0u;
    const uint m4 = (lane & 4) ? 0x80000000u : 0u;
    const uint m8 = (lane & 8) ? 0x80000000u : 0u;

    for (int rr = r_beg; rr < r_end; rr += 2) {
        const int pos0 = row0 + rr;
        const int tok0 = d_perm[pos0] / top_k;
        const ushort8 xr0 = xm_sg_load_us8(d_x_bf16 + (size_t)tok0 * (size_t)K + (size_t)k0, lane);
        const float8 xf0 = (float8)(
            xm_bf16_to_f32(xr0.s0), xm_bf16_to_f32(xr0.s1), xm_bf16_to_f32(xr0.s2), xm_bf16_to_f32(xr0.s3),
            xm_bf16_to_f32(xr0.s4), xm_bf16_to_f32(xr0.s5), xm_bf16_to_f32(xr0.s6), xm_bf16_to_f32(xr0.s7));
        const float8 vg0 = xm_fwht128_fp32(xf0 * sg_f, m1, m2, m4, m8);
        const float8 vu0 = xm_fwht128_fp32(xf0 * su_f, m1, m2, m4, m8);
        const float mg0 = sub_group_reduce_max(fmax(
            fmax(fmax(fabs(vg0.s0), fabs(vg0.s1)), fmax(fabs(vg0.s2), fabs(vg0.s3))),
            fmax(fmax(fabs(vg0.s4), fabs(vg0.s5)), fmax(fabs(vg0.s6), fabs(vg0.s7)))));
        const float mu0 = sub_group_reduce_max(fmax(
            fmax(fmax(fabs(vu0.s0), fabs(vu0.s1)), fmax(fabs(vu0.s2), fabs(vu0.s3))),
            fmax(fmax(fabs(vu0.s4), fabs(vu0.s5)), fmax(fabs(vu0.s6), fabs(vu0.s7)))));
        if (lane == 0) { slm_mg[0][sg] = mg0; slm_mu[0][sg] = mu0; }

        const bool has1 = (rr + 1 < r_end);
        const int pos1 = pos0 + 1;
        float8 vg1 = (float8)(0.0f), vu1 = (float8)(0.0f);
        if (has1) {
            const int tok1 = d_perm[pos1] / top_k;
            const ushort8 xr1 = xm_sg_load_us8(d_x_bf16 + (size_t)tok1 * (size_t)K + (size_t)k0, lane);
            const float8 xf1 = (float8)(
                xm_bf16_to_f32(xr1.s0), xm_bf16_to_f32(xr1.s1), xm_bf16_to_f32(xr1.s2), xm_bf16_to_f32(xr1.s3),
                xm_bf16_to_f32(xr1.s4), xm_bf16_to_f32(xr1.s5), xm_bf16_to_f32(xr1.s6), xm_bf16_to_f32(xr1.s7));
            vg1 = xm_fwht128_fp32(xf1 * sg_f, m1, m2, m4, m8);
            vu1 = xm_fwht128_fp32(xf1 * su_f, m1, m2, m4, m8);
            const float mg1 = sub_group_reduce_max(fmax(
                fmax(fmax(fabs(vg1.s0), fabs(vg1.s1)), fmax(fabs(vg1.s2), fabs(vg1.s3))),
                fmax(fmax(fabs(vg1.s4), fabs(vg1.s5)), fmax(fabs(vg1.s6), fabs(vg1.s7)))));
            const float mu1 = sub_group_reduce_max(fmax(
                fmax(fmax(fabs(vu1.s0), fabs(vu1.s1)), fmax(fabs(vu1.s2), fabs(vu1.s3))),
                fmax(fmax(fabs(vu1.s4), fabs(vu1.s5)), fmax(fabs(vu1.s6), fabs(vu1.s7)))));
            if (lane == 0) { slm_mg[1][sg] = mg1; slm_mu[1][sg] = mu1; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        {
            const float rmg = sub_group_reduce_max(slm_mg[0][lane]);
            const float rmu = sub_group_reduce_max(slm_mu[0][lane]);
            const bool vkg  = isfinite(rmg) && (rmg > 1e-12f);
            const bool vku  = isfinite(rmu) && (rmu > 1e-12f);
            const float ig  = vkg ? (127.0f / rmg) : 0.0f;
            const float iu  = vku ? (127.0f / rmu) : 0.0f;
            if (sg == 0 && lane == 0) {
                d_sx_g[pos0] = vkg ? fmax(rmg * (1.0f / 127.0f), 1e-12f) : 1e-12f;
                d_sx_u[pos0] = vku ? fmax(rmu * (1.0f / 127.0f), 1e-12f) : 1e-12f;
            }
            const uchar8 qg = (uchar8)(
                (uchar)(as_uint(fma(vkg ? vg0.s0 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s1 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s2 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s3 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s4 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s5 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s6 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg0.s7 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            const uchar8 qu = (uchar8)(
                (uchar)(as_uint(fma(vku ? vu0.s0 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s1 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s2 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s3 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s4 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s5 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s6 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu0.s7 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos0 * (size_t)K + (size_t)k0), qg, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos0 * (size_t)K + (size_t)k0), qu, lane);
        }
        if (has1) {
            const float rmg = sub_group_reduce_max(slm_mg[1][lane]);
            const float rmu = sub_group_reduce_max(slm_mu[1][lane]);
            const bool vkg  = isfinite(rmg) && (rmg > 1e-12f);
            const bool vku  = isfinite(rmu) && (rmu > 1e-12f);
            const float ig  = vkg ? (127.0f / rmg) : 0.0f;
            const float iu  = vku ? (127.0f / rmu) : 0.0f;
            if (sg == 0 && lane == 0) {
                d_sx_g[pos1] = vkg ? fmax(rmg * (1.0f / 127.0f), 1e-12f) : 1e-12f;
                d_sx_u[pos1] = vku ? fmax(rmu * (1.0f / 127.0f), 1e-12f) : 1e-12f;
            }
            const uchar8 qg = (uchar8)(
                (uchar)(as_uint(fma(vkg ? vg1.s0 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s1 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s2 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s3 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s4 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s5 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s6 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg1.s7 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            const uchar8 qu = (uchar8)(
                (uchar)(as_uint(fma(vku ? vu1.s0 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s1 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s2 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s3 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s4 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s5 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s6 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu1.s7 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos1 * (size_t)K + (size_t)k0), qg, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos1 * (size_t)K + (size_t)k0), qu, lane);
        }
        if (rr + 2 < r_end) barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Bucketed Fused SiLU(gate)*up + Down Suh + Hadamard + INT8 ActQ
//   Grid:  (P, 1, 1), Local: (128, 1, 1) (8 SGs of SIMD16)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_bucket_silu_actq_s8(
    __global const ushort                   *__restrict d_gate,
    __global const ushort                   *__restrict d_up,
    __global const int                      *__restrict d_perm,
    __global const int                      *__restrict d_topk_ids,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global char                           *__restrict d_a8,
    __global float                          *__restrict d_sx,
    const uint suh_stride,
    const int  H,
    const int  I_local,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    __local float slm_red[8];
    const int r    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int p    = d_perm[r];
    __global char *op = d_a8 + (size_t)r * (size_t)I_local;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        xm_zero_a8_row(op, d_sx, r, I_local, sg, lane);
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const int d_hin  = (int)((meta.down_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    __global const ushort *gp    = d_gate + (size_t)r * (size_t)I_local;
    __global const ushort *up    = d_up   + (size_t)r * (size_t)I_local;
    __global const ushort *suh_d = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * H);
    const int n128 = I_local >> 7;

    if (n128 <= 16) {
        float vb[2][8];
        float sg_max = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                const int k0 = blk << 7;
                const ushort8 gr = xm_sg_load_us8(gp + k0, lane);
                const ushort8 ur = xm_sg_load_us8(up + k0, lane);
                const ushort8 sr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + k0, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float gf = xm_bf16_to_f32(gr[j]);
                    const float uf = xm_bf16_to_f32(ur[j]);
                    const float af = xm_bf16_to_f32(xm_f32_to_bf16_rne((gf / (1.0f + exp(-gf))) * uf));
                    v[j] = af * xm_suh_decode(sr[j], d_usuh);
                }
                xm_rot_vec8(v, d_hin, lane);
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
        if (sg == 0 && lane == 0) d_sx[r] = scale;
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = sg + (bi << 3);
            if (blk < n128) {
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = valid_rmax ? vb[bi][j] : 0.0f;
                    ob[j] = (uchar)(as_uint(fma(val, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu);
                }
                xm_sg_store_uc8((__global uchar *)(op + (blk << 7)), ob, lane);
            }
        }
        return;
    }

    float sg_max = 0.0f;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 gr = xm_sg_load_us8(gp + k0, lane);
        const ushort8 ur = xm_sg_load_us8(up + k0, lane);
        const ushort8 sr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gf = xm_bf16_to_f32(gr[j]);
            const float uf = xm_bf16_to_f32(ur[j]);
            const float af = xm_bf16_to_f32(xm_f32_to_bf16_rne((gf / (1.0f + exp(-gf))) * uf));
            v[j] = af * xm_suh_decode(sr[j], d_usuh);
        }
        xm_rot_vec8(v, d_hin, lane);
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
    if (sg == 0 && lane == 0) d_sx[r] = scale;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 gr = xm_sg_load_us8(gp + k0, lane);
        const ushort8 ur = xm_sg_load_us8(up + k0, lane);
        const ushort8 sr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gf = xm_bf16_to_f32(gr[j]);
            const float uf = xm_bf16_to_f32(ur[j]);
            const float af = xm_bf16_to_f32(xm_f32_to_bf16_rne((gf / (1.0f + exp(-gf))) * uf));
            v[j] = af * xm_suh_decode(sr[j], d_usuh);
        }
        xm_rot_vec8(v, d_hin, lane);
        uchar8 ob;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = valid_rmax ? v[j] : 0.0f;
            ob[j] = (uchar)(as_uint(fma(val, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu);
        }
        xm_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
    }
}

inline void xm_zero_a8_row_g128(
    __global char *op, __global float *d_sx,
    const int row, const int P, const int K, const int sg, const int lane
) {
    const int n128 = K >> 7;
    const uchar8 z = (uchar8)(0);
    for (int blk = sg; blk < n128; blk += 8) {
        if (lane == 0) d_sx[(size_t)blk * (size_t)P + (size_t)row] = 1e-12f;
        xm_sg_store_uc8((__global uchar *)(op + (blk << 7)), z, lane);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5c: Bucketed Gather + Suh + Hadamard + Per-128-Group (g128) INT8 ActQ
//   0 B SLM, 0 barriers! Writes d_sx in [K/128, P] layout.
//   Grid: (P, 1, 1), Local: (128, 1, 1) (8 SGs of SIMD16) [128-GRF, 0 B spill]
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_bucket_actq_g128_s8(
    __global const ushort                   *__restrict d_x_bf16,
    __global const int                      *__restrict d_perm,
    __global const int                      *__restrict d_topk_ids,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global char                           *__restrict d_a8,
    __global float                          *__restrict d_sx,
    const uint suh_stride,
    const int  K,
    const int  P,
    const int  top_k,
    const int  pj,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    const int r    = (int)get_group_id(0);
    if (r >= P) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int p    = d_perm[r];
    __global char *op = d_a8 + (size_t)r * (size_t)K;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        xm_zero_a8_row_g128(op, d_sx, r, P, K, sg, lane);
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_flags = (pj == 0) ? meta.gate_flags : meta.up_flags;
    const int  p_hin   = (int)((p_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int  p_usuh  = (int)((p_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int  tok_idx = (top_k > 0) ? (p / top_k) : 0;
    __global const ushort *xp    = d_x_bf16 + (size_t)tok_idx * (size_t)K;
    __global const ushort *suh_p = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(pj * K);
    const int n128 = K >> 7;

    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 xr = xm_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (p_usuh != 0) ? xm_sg_load_us8(suh_p + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = xm_bf16_to_f32(xr[j]) * xm_suh_decode(sr[j], p_usuh);
        xm_rot_vec8(v, p_hin, lane);
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmax(mx, fabs(v[j]));
        const float gmax = sub_group_reduce_max(mx);
        const bool valid = isfinite(gmax) && (gmax > 1e-12f);
        const float scale = valid ? fmax(gmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        const float inv_s = valid ? (127.0f / gmax) : 0.0f;
        if (lane == 0) d_sx[(size_t)blk * (size_t)P + (size_t)r] = scale;
        uchar8 ob;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = valid ? v[j] : 0.0f;
            ob[j] = (uchar)(as_uint(fma(val, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu);
        }
        xm_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5d: Token-Order Dual Gate+Up Suh + FWHT128 + Per-128-Group (g128) ActQ
//   K == 2048, top_k <= 8. 1 WG/token (16 SGs = 128 cols/SG = 1 g128 group/SG).
//   0 B SLM, 0 barriers! Writes d_sx_g / d_sx_u in [16, P] layout.
//   Grid: (M, 1, 1), Local: (256, 1, 1) [128-GRF, 0 B spill]
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_bucket_actq_gu_tok_g128_s8(
    __global const ushort                   *__restrict d_x_bf16,   // [M, 2048] BF16
    __global const int                      *__restrict d_inv_perm, // [P] orig -> bucket row
    __global const int                      *__restrict d_topk_ids, // [P]
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, // [E_loc]
    __global const ushort                   *__restrict d_suh_all,  // [E_loc, suh_stride]
    __global char                           *__restrict d_a8_g,     // [P, 2048] INT8
    __global char                           *__restrict d_a8_u,     // [P, 2048] INT8
    __global float                          *__restrict d_sx_g,     // [16, P] FP32
    __global float                          *__restrict d_sx_u,     // [16, P] FP32
    const uint suh_stride,
    const int  M,
    const int  K,
    const int  top_k,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    const int tok  = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (tok >= M || K != 2048 || top_k <= 0 || top_k > 8) return;
    const int P  = M * top_k;
    const int k0 = sg << 7;
    const ushort8 xr = xm_sg_load_us8(d_x_bf16 + (size_t)tok * (size_t)K + (size_t)k0, lane);
    const float8 xf = (float8)(
        xm_bf16_to_f32(xr.s0), xm_bf16_to_f32(xr.s1), xm_bf16_to_f32(xr.s2), xm_bf16_to_f32(xr.s3),
        xm_bf16_to_f32(xr.s4), xm_bf16_to_f32(xr.s5), xm_bf16_to_f32(xr.s6), xm_bf16_to_f32(xr.s7));
    const uint m1 = (lane & 1) ? 0x80000000u : 0u;
    const uint m2 = (lane & 2) ? 0x80000000u : 0u;
    const uint m4 = (lane & 4) ? 0x80000000u : 0u;
    const uint m8 = (lane & 8) ? 0x80000000u : 0u;
    const bool ep1 = (ep_size <= 1);
    const int base_orig = tok * top_k;
    const size_t sx_grp_off = (size_t)sg * (size_t)P;

    for (int ki = 0; ki < top_k; ++ki) {
        const int orig = base_orig + ki;
        const int pos  = d_inv_perm[orig];
        const int e    = d_topk_ids[orig];
        const int se   = ep1 ? ((e >= 0 && e < E_total) ? e : -1)
                             : xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
        if (se < 0) {
            const uchar8 z = (uchar8)(0);
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos * (size_t)K + (size_t)k0), z, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos * (size_t)K + (size_t)k0), z, lane);
            if (lane == 0) {
                d_sx_g[sx_grp_off + (size_t)pos] = 1e-12f;
                d_sx_u[sx_grp_off + (size_t)pos] = 1e-12f;
            }
            continue;
        }
        const uint gf = d_exp_meta[se].gate_flags;
        const uint uf = d_exp_meta[se].up_flags;
        const int gu = (int)((gf >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
        const int uu = (int)((uf >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
        __global const ushort *sb = d_suh_all + (size_t)se * (size_t)suh_stride + (size_t)k0;
        const ushort8 sgr = (gu != 0) ? xm_sg_load_us8(sb, lane) : (ushort8)(0x3F80u);
        const ushort8 sur = (uu != 0) ? xm_sg_load_us8(sb + (size_t)K, lane) : (ushort8)(0x3F80u);
        const float8 xg = xm_mul_suh_f8(xf, sgr, gu);
        const float8 xu = xm_mul_suh_f8(xf, sur, uu);
        const float8 vg = xm_fwht128_fp32(xg, m1, m2, m4, m8);
        const float8 vu = xm_fwht128_fp32(xu, m1, m2, m4, m8);
        const float rmg = sub_group_reduce_max(fmax(
            fmax(fmax(fabs(vg.s0), fabs(vg.s1)), fmax(fabs(vg.s2), fabs(vg.s3))),
            fmax(fmax(fabs(vg.s4), fabs(vg.s5)), fmax(fabs(vg.s6), fabs(vg.s7)))));
        const float rmu = sub_group_reduce_max(fmax(
            fmax(fmax(fabs(vu.s0), fabs(vu.s1)), fmax(fabs(vu.s2), fabs(vu.s3))),
            fmax(fmax(fabs(vu.s4), fabs(vu.s5)), fmax(fabs(vu.s6), fabs(vu.s7)))));
        const bool vkg = isfinite(rmg) && (rmg > 1e-12f);
        const bool vku = isfinite(rmu) && (rmu > 1e-12f);
        const float ig = vkg ? (127.0f / rmg) : 0.0f;
        const float iu = vku ? (127.0f / rmu) : 0.0f;
        if (lane == 0) {
            d_sx_g[sx_grp_off + (size_t)pos] = vkg ? fmax(rmg * (1.0f / 127.0f), 1e-12f) : 1e-12f;
            d_sx_u[sx_grp_off + (size_t)pos] = vku ? fmax(rmu * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        }
        const uchar8 qg = (uchar8)(
            (uchar)(as_uint(fma(vkg ? vg.s0 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vkg ? vg.s1 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vkg ? vg.s2 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vkg ? vg.s3 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vkg ? vg.s4 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vkg ? vg.s5 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vkg ? vg.s6 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vkg ? vg.s7 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu));
        const uchar8 qu = (uchar8)(
            (uchar)(as_uint(fma(vku ? vu.s0 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vku ? vu.s1 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vku ? vu.s2 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vku ? vu.s3 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vku ? vu.s4 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vku ? vu.s5 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vku ? vu.s6 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
            (uchar)(as_uint(fma(vku ? vu.s7 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu));
        xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos * (size_t)K + (size_t)k0), qg, lane);
        xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos * (size_t)K + (size_t)k0), qu, lane);
    }
}

// ---------------------------------------------------------------------------
// Kernel 6a-tile: Tile-driven single-pass Gate+Up g128 INT8 ActQ (0 B SLM, 0 barriers!)
//   Loads expert suh_g + suh_u ONCE per tile (32-128x fewer suh loads vs per-token),
//   reads L2-resident d_x_bf16[tok] (2-row overlapped), writes CONTIGUOUS d_a8_g / d_a8_u
//   and d_sx_g / d_sx_u in [16, P] layout. 0-ULP bit-identical to actq_gu_tok_g128_s8.
//   Grid: (max_tiles, splits, 1), Local: (256, 1, 1) [128-GRF, 0 B spill]
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_bucket_actq_gu_tile_g128_s8(
    __global const ushort                   *__restrict d_x_bf16,   // [M, 2048] BF16
    __global const int                      *__restrict d_tiles,    // [max_tiles, 3] (e, row0, nr)
    __global const int                      *__restrict d_ntiles,   // [1]
    __global const int                      *__restrict d_perm,     // [P] bucket row -> orig
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, // [E_loc]
    __global const ushort                   *__restrict d_suh_all,  // [E_loc, suh_stride]
    __global char                           *__restrict d_a8_g,     // [P, 2048] INT8
    __global char                           *__restrict d_a8_u,     // [P, 2048] INT8
    __global float                          *__restrict d_sx_g,     // [16, P] FP32
    __global float                          *__restrict d_sx_u,     // [16, P] FP32
    const uint suh_stride,
    const int  P,
    const int  K,
    const int  top_k,
    const int  rows_per_wg,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    const int t  = (int)get_group_id(0);
    const int sp = (int)get_group_id(1);
    if (t >= d_ntiles[0] || K != 2048 || top_k <= 0) return;
    const int e     = d_tiles[3 * t + 0];
    const int row0  = d_tiles[3 * t + 1];
    const int nr    = d_tiles[3 * t + 2];
    const int r_beg = sp * rows_per_wg;
    if (r_beg >= nr) return;
    const int r_end = min(nr, r_beg + rows_per_wg);

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int k0   = sg << 7;
    const size_t sx_grp_off = (size_t)sg * (size_t)P;
    const int se   = (ep_size <= 1) ? ((e >= 0 && e < E_total) ? e : -1)
                                    : xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (se < 0) {
        const uchar8 z = (uchar8)(0);
        for (int rr = r_beg; rr < r_end; ++rr) {
            const int pos = row0 + rr;
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos * (size_t)K + (size_t)k0), z, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos * (size_t)K + (size_t)k0), z, lane);
            if (lane == 0) {
                d_sx_g[sx_grp_off + (size_t)pos] = 1e-12f;
                d_sx_u[sx_grp_off + (size_t)pos] = 1e-12f;
            }
        }
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[se];
    const int gu = (int)((meta.gate_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int uu = (int)((meta.up_flags   >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    __global const ushort *sb = d_suh_all + (size_t)se * (size_t)suh_stride + (size_t)k0;
    const ushort8 sgr = (gu != 0) ? xm_sg_load_us8(sb, lane) : (ushort8)(0x3F80u);
    const ushort8 sur = (uu != 0) ? xm_sg_load_us8(sb + (size_t)K, lane) : (ushort8)(0x3F80u);
    const float8 sg_f = xm_mul_suh_f8((float8)(1.0f), sgr, gu);
    const float8 su_f = xm_mul_suh_f8((float8)(1.0f), sur, uu);

    const uint m1 = (lane & 1) ? 0x80000000u : 0u;
    const uint m2 = (lane & 2) ? 0x80000000u : 0u;
    const uint m4 = (lane & 4) ? 0x80000000u : 0u;
    const uint m8 = (lane & 8) ? 0x80000000u : 0u;
    const bool tk8 = (top_k == 8);

    for (int rr = r_beg; rr < r_end; rr += 2) {
        const int pos0 = row0 + rr;
        const int p0   = d_perm[pos0];
        const int tok0 = tk8 ? (p0 >> 3) : (p0 / top_k);
        const ushort8 xr0 = xm_sg_load_us8(d_x_bf16 + (size_t)tok0 * (size_t)K + (size_t)k0, lane);

        const bool has1 = (rr + 1 < r_end);
        const int pos1  = pos0 + 1;
        ushort8 xr1 = (ushort8)(0);
        if (has1) {
            const int p1   = d_perm[pos1];
            const int tok1 = tk8 ? (p1 >> 3) : (p1 / top_k);
            xr1 = xm_sg_load_us8(d_x_bf16 + (size_t)tok1 * (size_t)K + (size_t)k0, lane);
        }

        {
            const float8 xf = (float8)(
                xm_bf16_to_f32(xr0.s0), xm_bf16_to_f32(xr0.s1), xm_bf16_to_f32(xr0.s2), xm_bf16_to_f32(xr0.s3),
                xm_bf16_to_f32(xr0.s4), xm_bf16_to_f32(xr0.s5), xm_bf16_to_f32(xr0.s6), xm_bf16_to_f32(xr0.s7));
            const float8 vg = xm_fwht128_fp32(xf * sg_f, m1, m2, m4, m8);
            const float8 vu = xm_fwht128_fp32(xf * su_f, m1, m2, m4, m8);
            const float rmg = sub_group_reduce_max(fmax(
                fmax(fmax(fabs(vg.s0), fabs(vg.s1)), fmax(fabs(vg.s2), fabs(vg.s3))),
                fmax(fmax(fabs(vg.s4), fabs(vg.s5)), fmax(fabs(vg.s6), fabs(vg.s7)))));
            const float rmu = sub_group_reduce_max(fmax(
                fmax(fmax(fabs(vu.s0), fabs(vu.s1)), fmax(fabs(vu.s2), fabs(vu.s3))),
                fmax(fmax(fabs(vu.s4), fabs(vu.s5)), fmax(fabs(vu.s6), fabs(vu.s7)))));
            const bool vkg = isfinite(rmg) && (rmg > 1e-12f);
            const bool vku = isfinite(rmu) && (rmu > 1e-12f);
            const float ig = vkg ? (127.0f / rmg) : 0.0f;
            const float iu = vku ? (127.0f / rmu) : 0.0f;
            if (lane == 0) {
                d_sx_g[sx_grp_off + (size_t)pos0] = vkg ? fmax(rmg * (1.0f / 127.0f), 1e-12f) : 1e-12f;
                d_sx_u[sx_grp_off + (size_t)pos0] = vku ? fmax(rmu * (1.0f / 127.0f), 1e-12f) : 1e-12f;
            }
            const uchar8 qg = (uchar8)(
                (uchar)(as_uint(fma(vkg ? vg.s0 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s1 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s2 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s3 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s4 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s5 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s6 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s7 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            const uchar8 qu = (uchar8)(
                (uchar)(as_uint(fma(vku ? vu.s0 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s1 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s2 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s3 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s4 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s5 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s6 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s7 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos0 * (size_t)K + (size_t)k0), qg, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos0 * (size_t)K + (size_t)k0), qu, lane);
        }

        if (has1) {
            const float8 xf = (float8)(
                xm_bf16_to_f32(xr1.s0), xm_bf16_to_f32(xr1.s1), xm_bf16_to_f32(xr1.s2), xm_bf16_to_f32(xr1.s3),
                xm_bf16_to_f32(xr1.s4), xm_bf16_to_f32(xr1.s5), xm_bf16_to_f32(xr1.s6), xm_bf16_to_f32(xr1.s7));
            const float8 vg = xm_fwht128_fp32(xf * sg_f, m1, m2, m4, m8);
            const float8 vu = xm_fwht128_fp32(xf * su_f, m1, m2, m4, m8);
            const float rmg = sub_group_reduce_max(fmax(
                fmax(fmax(fabs(vg.s0), fabs(vg.s1)), fmax(fabs(vg.s2), fabs(vg.s3))),
                fmax(fmax(fabs(vg.s4), fabs(vg.s5)), fmax(fabs(vg.s6), fabs(vg.s7)))));
            const float rmu = sub_group_reduce_max(fmax(
                fmax(fmax(fabs(vu.s0), fabs(vu.s1)), fmax(fabs(vu.s2), fabs(vu.s3))),
                fmax(fmax(fabs(vu.s4), fabs(vu.s5)), fmax(fabs(vu.s6), fabs(vu.s7)))));
            const bool vkg = isfinite(rmg) && (rmg > 1e-12f);
            const bool vku = isfinite(rmu) && (rmu > 1e-12f);
            const float ig = vkg ? (127.0f / rmg) : 0.0f;
            const float iu = vku ? (127.0f / rmu) : 0.0f;
            if (lane == 0) {
                d_sx_g[sx_grp_off + (size_t)pos1] = vkg ? fmax(rmg * (1.0f / 127.0f), 1e-12f) : 1e-12f;
                d_sx_u[sx_grp_off + (size_t)pos1] = vku ? fmax(rmu * (1.0f / 127.0f), 1e-12f) : 1e-12f;
            }
            const uchar8 qg = (uchar8)(
                (uchar)(as_uint(fma(vkg ? vg.s0 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s1 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s2 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s3 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s4 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s5 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s6 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vkg ? vg.s7 : 0.0f, ig, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            const uchar8 qu = (uchar8)(
                (uchar)(as_uint(fma(vku ? vu.s0 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s1 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s2 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s3 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s4 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s5 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s6 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu),
                (uchar)(as_uint(fma(vku ? vu.s7 : 0.0f, iu, XM_FP32_MAGIC_BIAS)) & 0xFFu));
            xm_sg_store_uc8((__global uchar *)(d_a8_g + (size_t)pos1 * (size_t)K + (size_t)k0), qg, lane);
            xm_sg_store_uc8((__global uchar *)(d_a8_u + (size_t)pos1 * (size_t)K + (size_t)k0), qu, lane);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 6b: Bucketed Fused SiLU(gate)*up + Down Suh + Hadamard + g128 INT8 ActQ
//   0 B SLM, 0 barriers! Writes d_sx in [I_local/128, P] layout.
//   Grid: (P, 1, 1), Local: (128, 1, 1) (8 SGs of SIMD16) [128-GRF, 0 B spill]
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_bucket_silu_actq_g128_s8(
    __global const ushort                   *__restrict d_gate,
    __global const ushort                   *__restrict d_up,
    __global const int                      *__restrict d_perm,
    __global const int                      *__restrict d_topk_ids,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global char                           *__restrict d_a8,
    __global float                          *__restrict d_sx,
    const uint suh_stride,
    const int  H,
    const int  I_local,
    const int  P,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    const int r    = (int)get_group_id(0);
    if (r >= P) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int p    = d_perm[r];
    __global char *op = d_a8 + (size_t)r * (size_t)I_local;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        xm_zero_a8_row_g128(op, d_sx, r, P, I_local, sg, lane);
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const int d_hin  = (int)((meta.down_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    __global const ushort *gp    = d_gate + (size_t)r * (size_t)I_local;
    __global const ushort *up    = d_up   + (size_t)r * (size_t)I_local;
    __global const ushort *suh_d = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * H);
    const int n128 = I_local >> 7;

    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 gr = xm_sg_load_us8(gp + k0, lane);
        const ushort8 ur = xm_sg_load_us8(up + k0, lane);
        const ushort8 sr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gf = xm_bf16_to_f32(gr[j]);
            const float uf = xm_bf16_to_f32(ur[j]);
            const float af = xm_bf16_to_f32(xm_f32_to_bf16_rne((gf / (1.0f + exp(-gf))) * uf));
            v[j] = af * xm_suh_decode(sr[j], d_usuh);
        }
        xm_rot_vec8(v, d_hin, lane);
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmax(mx, fabs(v[j]));
        const float gmax = sub_group_reduce_max(mx);
        const bool valid = isfinite(gmax) && (gmax > 1e-12f);
        const float scale = valid ? fmax(gmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        const float inv_s = valid ? (127.0f / gmax) : 0.0f;
        if (lane == 0) d_sx[(size_t)blk * (size_t)P + (size_t)r] = scale;
        uchar8 ob;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = valid ? v[j] : 0.0f;
            ob[j] = (uchar)(as_uint(fma(val, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu);
        }
        xm_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
    }
}


// ---------------------------------------------------------------------------
// Direct-register VNNI B-operand unpackers for Bucketed XMX (zero-shuffle ch=lane>>3)
// ---------------------------------------------------------------------------
inline uint xm_quad_s8_3600(const ushort s0, const ushort s1, const ushort s2, const ushort s3) {
    const ushort2 b01 = (ushort2)((ushort)xm_bsum_b16_6400(s0), (ushort)xm_bsum_b16_6400(s1));
    const ushort2 b23 = (ushort2)((ushort)xm_bsum_b16_6400(s2), (ushort)xm_bsum_b16_6400(s3));
    const half2 c_h  = (half2)(as_half((ushort)XM_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)XM_D_H_BITS));
    const half2 c1_h = (half2)(as_half((ushort)XM_C1_3600_BITS));
    const half2 c0_h = (half2)(as_half((ushort)XM_C0_3600_BITS));
    const half2 bs_h = (half2)(as_half((ushort)XM_BIAS_3600));
    const half2 t01 = fma(as_half2(b01), c_h, d_h);
    const half2 t23 = fma(as_half2(b23), c_h, d_h);
    const half2 y01 = fma(t01, fma(c1_h, t01 * t01, c0_h), bs_h);
    const half2 y23 = fma(t23, fma(c1_h, t23 * t23, c0_h), bs_h);
    const ushort2 u01 = as_ushort2(y01);
    const ushort2 u23 = as_ushort2(y23);
    return as_uint((uchar4)((uchar)u01.s0, (uchar)u01.s1, (uchar)u23.s0, (uchar)u23.s1));
}

inline uint xm_rotl4_lane(uint v, const int lane) {
    const uint p1 = sub_group_shuffle_xor(v, 3);
    v = (((lane ^ (lane >> 1)) & 1) != 0) ? p1 : v;
    const uint p2 = sub_group_shuffle_xor(v, 6);
    v = ((((lane >> 1) ^ (lane >> 2)) & 1) != 0) ? p2 : v;
    const uint p3 = sub_group_shuffle_xor(v, 12);
    v = ((((lane >> 2) ^ (lane >> 3)) & 1) != 0) ? p3 : v;
    return v;
}

inline int4 xm_quads_to_vnni_col(const uint c0_lo, const uint c0_hi,
                                 const uint c1_lo, const uint c1_hi,
                                 const int lane) {
    const int odd = lane & 1;
    const uint recv_lo = sub_group_shuffle_xor((odd == 0) ? c1_lo : c0_lo, 1);
    const uint recv_hi = sub_group_shuffle_xor((odd == 0) ? c1_hi : c0_hi, 1);
    const uint q0 = (odd == 0) ? c0_lo : recv_lo;
    const uint q1 = (odd == 0) ? recv_lo : c1_lo;
    const uint q2 = (odd == 0) ? c0_hi : recv_hi;
    const uint q3 = (odd == 0) ? recv_hi : c1_hi;
    return (int4)(
        as_int(xm_rotl4_lane(q0, lane)),
        as_int(xm_rotl4_lane(q1, lane)),
        as_int(xm_rotl4_lane(q2, lane)),
        as_int(xm_rotl4_lane(q3, lane)));
}

inline float xm_h4(const float v0, const float v1, const float v2, const float v3, const int s) {
    const float a0 = v0 + ((s & 1) ? -v1 : v1);
    const float a1 = v2 + ((s & 1) ? -v3 : v3);
    return a0 + ((s & 2) ? -a1 : a1);
}

inline uint xm_wrap_idx(const uint idx, const uint n) { return (idx >= n) ? (idx - n) : idx; }

// Direct-VNNI K=4 loader + unpacker: eliminates xm_rotl4_lane & xm_quads_to_vnni_col (15 -> 3 shuffles, 0-ULP bit-exact).
inline uint2 xm_load_k4_raw(__global const uint *__restrict tw, const int lane) {
    return vload2((size_t)(((lane & 7) << 1) | (lane >> 3)), tw);
}

inline int4 xm_unpack_k4_raw(const uint2 raw, const int lane) {
    const int  ch   = lane >> 3;
    const uint px   = sub_group_shuffle_xor(raw.x, 8u);
    const uint py   = sub_group_shuffle_xor(raw.y, 8u);
    const uint ry_o = (ch == 0) ? py : raw.y;
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev_ry = select(sub_group_shuffle_up(ry_o, 1u), sub_group_broadcast(raw.y, 15u), (lane & 7) == 0);
#else
    const uint prev_ry = intel_sub_group_shuffle_up(ry_o, ry_o, 1u);
#endif
    const ushort2 hx = as_ushort2(raw.x), hy = as_ushort2(raw.y);
    const ushort2 hpx = as_ushort2(px),   hpy = as_ushort2(py);
    const ushort2 hpr = as_ushort2(prev_ry);
    const uint v0_e = as_uint((ushort2)((ch == 0) ? hx.s0  : hpx.s1, (ch == 0) ? hpr.s1 : hpx.s0));
    const uint v1_e = as_uint((ushort2)((ch == 0) ? hy.s0  : hpy.s1, (ch == 0) ? hx.s1  : hpy.s0));
    const uint v0_o = as_uint((ushort2)((ch == 0) ? hpx.s0 : hx.s1,  (ch == 0) ? hy.s1  : hx.s0));
    const uint v1_o = as_uint((ushort2)((ch == 0) ? hpy.s0 : hy.s1,  (ch == 0) ? hpx.s1 : hy.s0));
    const uint q0 = xm_quad_s8_3600((ushort)(v0_e >> 12), (ushort)(v0_e >> 8), (ushort)(v1_e >> 12), (ushort)(v1_e >> 8));
    const uint q1 = xm_quad_s8_3600((ushort)(v0_o >> 12), (ushort)(v0_o >> 8), (ushort)(v1_o >> 12), (ushort)(v1_o >> 8));
    const uint q2 = xm_quad_s8_3600((ushort)(v0_e >>  4), (ushort)(v0_e >> 0), (ushort)(v1_e >>  4), (ushort)(v1_e >> 0));
    const uint q3 = xm_quad_s8_3600((ushort)(v0_o >>  4), (ushort)(v0_o >> 0), (ushort)(v1_o >>  4), (ushort)(v1_o >> 0));
    return (int4)(as_int(q0), as_int(q1), as_int(q2), as_int(q3));
}

inline int4 xm_unpack_k4_vnni(__global const uint *__restrict tw, const int lane) {
    return xm_unpack_k4_raw(xm_load_k4_raw(tw, lane), lane);
}

inline uint2 xm_load_k3_raw(__global const uint *__restrict tw32, const int lane) {
    const int base = (lane & 7) * 3 + (lane >> 3);
    return (uint2)(tw32[base], tw32[base + 1]);
}

inline int4 xm_unpack_k3_t012_s8(const uint t0, const uint t1, const uint t2, const int lane) {
    const int  ch   = lane >> 3;
    const uint u2_o = t2 >> 16;
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev_e = select(sub_group_shuffle_up(u2_o, 1u), sub_group_broadcast(u2_o, 7u), (lane & 7) == 0);
#else
    const uint prev_e = intel_sub_group_shuffle_up(u2_o, u2_o, 1u);
#endif
    const uint u0_e = t0 & 0xFFFFu, u1_e = t0 >> 16;
    const uint u2_e = t1 & 0xFFFFu, u0_o = t1 >> 16;
    const uint u1_o = t2 & 0xFFFFu;
    uint q0, q2;
    {
        const uint hi_e = (prev_e << 16) | u0_e;
        const uint lo_e = (u1_e << 16) | u2_e;
        const uint a_e  = (ch == 0) ? hi_e : ((hi_e << 12) | (lo_e >> 20));
        const uint b_e  = (ch == 0) ? ((hi_e << 20) | (lo_e >> 12)) : lo_e;
        q0 = xm_quad_s8_3600((ushort)(a_e >> 13), (ushort)(a_e >> 10), (ushort)(b_e >> 9), (ushort)(b_e >> 6));
        q2 = xm_quad_s8_3600((ushort)(a_e >>  7), (ushort)(a_e >>  4), (ushort)(b_e >> 3), (ushort)(b_e >> 0));
    }
    const uint hi_o = (u2_e << 16) | u0_o;
    const uint lo_o = (u1_o << 16) | u2_o;
    const uint a_o  = (ch == 0) ? hi_o : ((hi_o << 12) | (lo_o >> 20));
    const uint b_o  = (ch == 0) ? ((hi_o << 20) | (lo_o >> 12)) : lo_o;
    const uint q1 = xm_quad_s8_3600((ushort)(a_o >> 13), (ushort)(a_o >> 10), (ushort)(b_o >> 9), (ushort)(b_o >> 6));
    const uint q3 = xm_quad_s8_3600((ushort)(a_o >>  7), (ushort)(a_o >>  4), (ushort)(b_o >> 3), (ushort)(b_o >> 0));
    return (int4)(as_int(q0), as_int(q1), as_int(q2), as_int(q3));
}

inline int4 xm_unpack_k3_raw(const uint2 raw, const int lane) {
    const int  ch = lane >> 3;
    const uint p0 = sub_group_shuffle_xor(raw.x, 8u);
    const uint p1 = sub_group_shuffle_xor(raw.y, 8u);
    return xm_unpack_k3_t012_s8((ch == 0) ? raw.x : p0, (ch == 0) ? raw.y : raw.x, (ch == 0) ? p1 : raw.y, lane);
}

inline int8 xm_unpack_k3_pair_2d_s8(const uint w0, const uint w1, const uint w2, const int lane) {
    const int  ch = lane >> 3;
    const uint p0 = sub_group_shuffle_xor(w0, 8u);
    const uint p1 = sub_group_shuffle_xor(w1, 8u);
    const uint p2 = sub_group_shuffle_xor(w2, 8u);
    return (int8)(
        xm_unpack_k3_t012_s8((ch == 0) ? w0 : p0, (ch == 0) ? w1 : p1, (ch == 0) ? p0 : w0, lane),
        xm_unpack_k3_t012_s8((ch == 0) ? w2 : p2, (ch == 0) ? p1 : w1, (ch == 0) ? p2 : w2, lane));
}

#define XM_SHL96_STEP(HI, MI, LO, KA, M16, J, OUT) \
    do { \
        const uint _k = (KA) + (((M16) >> (J)) & 1u); \
        if (_k != 0u) { \
            const uint _r = 32u - _k; \
            (HI) = ((HI) << _k) | ((MI) >> _r); \
            (MI) = ((MI) << _k) | ((LO) >> _r); \
            (LO) = (LO) << _k; \
        } \
        (OUT) = (ushort)((HI) >> 16); \
    } while (0)

inline int4 xm_unpack_generic_u16_vnni(
    __global const ushort *__restrict tw,
    const uint n16,
    const uint w0_i, const uint boff16, const uint rsh16, const uint nz_mask16,
    const uint ka, const uint m16, const int lane
) {
    const uint w1_i = xm_wrap_idx(w0_i + 1u, n16);
    const uint w2_i = xm_wrap_idx(w1_i + 1u, n16);
    const uint w3_i = xm_wrap_idx(w2_i + 1u, n16);
    const uint w4_i = xm_wrap_idx(w3_i + 1u, n16);
    const uint w5_i = xm_wrap_idx(w4_i + 1u, n16);
    const uint w6_i = xm_wrap_idx(w5_i + 1u, n16);
    const uint a0 = ((uint)tw[w0_i] << 16) | (uint)tw[w1_i];
    const uint a1 = ((uint)tw[w2_i] << 16) | (uint)tw[w3_i];
    const uint a2 = ((uint)tw[w4_i] << 16) | (uint)tw[w5_i];
    const uint a3 = ((uint)tw[w6_i] << 16);
    uint hi = (a0 << boff16) | ((a1 >> rsh16) & nz_mask16);
    uint mi = (a1 << boff16) | ((a2 >> rsh16) & nz_mask16);
    uint lo = (a2 << boff16) | ((a3 >> rsh16) & nz_mask16);
    ushort s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  0u, s0);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  1u, s1);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  2u, s2);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  3u, s3);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  4u, s4);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  5u, s5);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  6u, s6);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  7u, s7);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  8u, s8);
    XM_SHL96_STEP(hi, mi, lo, ka, m16,  9u, s9);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 10u, s10);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 11u, s11);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 12u, s12);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 13u, s13);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 14u, s14);
    XM_SHL96_STEP(hi, mi, lo, ka, m16, 15u, s15);
    const uint c0_lo = xm_quad_s8_3600(s0, s1, s8,  s9);
    const uint c0_hi = xm_quad_s8_3600(s2, s3, s10, s11);
    const uint c1_lo = xm_quad_s8_3600(s4, s5, s12, s13);
    const uint c1_hi = xm_quad_s8_3600(s6, s7, s14, s15);
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Phase B3 Crown: K=3.5 (n16=56, mask16=0xAAAA, 28 u32/tile) direct L1 + constant-shift VNNI unpack
inline int4 xm_unpack_k3p5_vnni(__global const uint *__restrict tw32, const int lane) {
    const uint sb = (uint)lane * 56u;
    const uint u0 = sb >> 5;
    const uint u1 = u0 + 1u;
    const uint u2 = select(u1 + 1u, 0u, u1 + 1u == 28u);
    const uint boff = sb & 31u;
    const uint rsh  = (32u - boff) & 31u;
    const uint nz   = (uint)(-(int)(boff != 0u));
    const uint a0 = rotate(tw32[u0], 16u);
    const uint a1 = rotate(tw32[u1], 16u);
    const uint a2 = rotate(tw32[u2], 16u);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = xm_shfl_prev_u32(v1 >> 8, sub_group_broadcast(v1 >> 8, 15u), lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16);
    const uint m1 = (v0 << 16) | (v1 >> 16);
    const uint c0_lo = xm_quad_s8_3600((ushort)(m0 >> 13), (ushort)(m0 >>  9), (ushort)(v0 >>  1), (ushort)(m1 >> 13));
    const uint c0_hi = xm_quad_s8_3600((ushort)(m0 >>  6), (ushort)(m0 >>  2), (ushort)(m1 >> 10), (ushort)(m1 >>  6));
    const uint c1_lo = xm_quad_s8_3600((ushort)(v0 >> 15), (ushort)(v0 >> 11), (ushort)(m1 >>  3), (ushort)(v1 >> 15));
    const uint c1_hi = xm_quad_s8_3600((ushort)(v0 >>  8), (ushort)(v0 >>  4), (ushort)(v1 >> 12), (ushort)(v1 >>  8));
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Phase B3 Crown: K=5.0 (n16=80, mask16=0, 40 u32/tile) direct L1 3-word + constant-shift VNNI unpack (zero rotate/boff)
inline int4 xm_unpack_k5_vnni(__global const uint *__restrict tw32, const int lane) {
    const int  odd = lane & 1;
    const uint p5  = (uint)((lane >> 1) * 5 + (odd << 1));
    const uint w0  = tw32[p5];
    const uint w1  = tw32[p5 + 1u];
    const uint w2  = tw32[p5 + 2u];
    const uint u0 = (odd != 0) ? (w0 >> 16)     : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu) : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)     : (w1 & 0xFFFFu);
    const uint u3 = (odd != 0) ? (w2 & 0xFFFFu) : (w1 >> 16);
    const uint u4 = (odd != 0) ? (w2 >> 16)     : (w2 & 0xFFFFu);
    const uint up = xm_shfl_prev_u32(u4, sub_group_broadcast(u4, 15u), lane);
    const uint m0 = (up << 16) | u0;
    const uint v0 = (u0 << 16) | u1;
    const uint m1 = (u1 << 16) | u2;
    const uint v1 = (u2 << 16) | u3;
    const uint m2 = (u3 << 16) | u4;
    const uint c0_lo = xm_quad_s8_3600((ushort)(m0 >> 11), (ushort)(m0 >>  6), (ushort)(m1 >>  3), (ushort)(v1 >> 14));
    const uint c0_hi = xm_quad_s8_3600((ushort)(m0 >>  1), (ushort)(v0 >> 12), (ushort)(v1 >>  9), (ushort)(v1 >>  4));
    const uint c1_lo = xm_quad_s8_3600((ushort)(v0 >>  7), (ushort)(v0 >>  2), (ushort)(m2 >> 15), (ushort)(m2 >> 10));
    const uint c1_hi = xm_quad_s8_3600((ushort)(m1 >> 13), (ushort)(m1 >>  8), (ushort)(m2 >>  5), (ushort)(m2));
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Crown v2.2: K=1.0 (n16=16, mask16=0, 8 u32/tile) direct half-lane load + constant shifts
inline int4 xm_unpack_k1_vnni(__global const uint *__restrict tw32, const int lane) {
    const uint w32  = tw32[lane >> 1];
    const uint cur  = ((lane & 1) != 0) ? (w32 >> 16) : (w32 & 0xFFFFu);
    const uint prev = xm_shfl_prev_u32(cur, sub_group_broadcast(cur, 15u), lane);
    const uint m0   = (prev << 16) | cur;
    const uint c0_lo = xm_quad_s8_3600((ushort)(m0 >> 15), (ushort)(m0 >> 14), (ushort)(m0 >> 7), (ushort)(m0 >> 6));
    const uint c0_hi = xm_quad_s8_3600((ushort)(m0 >> 13), (ushort)(m0 >> 12), (ushort)(m0 >> 5), (ushort)(m0 >> 4));
    const uint c1_lo = xm_quad_s8_3600((ushort)(m0 >> 11), (ushort)(m0 >> 10), (ushort)(m0 >> 3), (ushort)(m0 >> 2));
    const uint c1_hi = xm_quad_s8_3600((ushort)(m0 >>  9), (ushort)(m0 >>  8), (ushort)(m0 >> 1), (ushort)(m0));
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Crown v2.2: K=1.5 (n16=24, mask16=0xAAAA, 12 u32/tile) 2-word direct L1 + constant shifts
inline int4 xm_unpack_k1p5_vnni(__global const uint *__restrict tw32, const int lane) {
    const uint sb   = (uint)lane * 24u;
    const uint u0   = sb >> 5;
    const uint u1   = xm_wrap_idx(u0 + 1u, 12u);
    const uint boff = sb & 31u;
    const uint rsh  = (32u - boff) & 31u;
    const uint nz   = (uint)(-(int)(boff != 0u));
    const uint a0   = rotate(tw32[u0], 16u);
    const uint a1   = rotate(tw32[u1], 16u);
    const uint v0   = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint lo16 = (v0 >> 8) & 0xFFFFu;
    const uint prev16 = xm_shfl_prev_u32(lo16, sub_group_broadcast(lo16, 15u), lane);
    const uint m0   = (prev16 << 16) | (v0 >> 16);
    const uint m1   = ((prev16 & 0xFFu) << 24) | (v0 >> 8);
    const uint c0_lo = xm_quad_s8_3600((ushort)(m0 >> 15), (ushort)(m0 >> 13), (ushort)(m0 >> 3), (ushort)(m0 >> 1));
    const uint c0_hi = xm_quad_s8_3600((ushort)(m0 >> 12), (ushort)(m0 >> 10), (ushort)(m0),      (ushort)(m1 >> 6));
    const uint c1_lo = xm_quad_s8_3600((ushort)(m0 >>  9), (ushort)(m0 >>  7), (ushort)(m1 >> 5), (ushort)(m1 >> 3));
    const uint c1_hi = xm_quad_s8_3600((ushort)(m0 >>  6), (ushort)(m0 >>  4), (ushort)(m1 >> 2), (ushort)(m1));
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Crown v2.2: K=2.0 (n16=32, mask16=0, 16 u32/tile) 1 coalesced load/lane + constant shifts
inline int4 xm_unpack_k2_vnni(__global const uint *__restrict tw32, const int lane) {
    const uint w    = rotate(tw32[lane], 16u);
    const uint prev = xm_shfl_prev_u32(w, sub_group_broadcast(w, 15u), lane);
    const uint m0   = (prev << 16) | (w >> 16);
    const uint c0_lo = xm_quad_s8_3600((ushort)(m0 >> 14), (ushort)(m0 >> 12), (ushort)(w >> 14), (ushort)(w >> 12));
    const uint c0_hi = xm_quad_s8_3600((ushort)(m0 >> 10), (ushort)(m0 >>  8), (ushort)(w >> 10), (ushort)(w >>  8));
    const uint c1_lo = xm_quad_s8_3600((ushort)(m0 >>  6), (ushort)(m0 >>  4), (ushort)(w >>  6), (ushort)(w >>  4));
    const uint c1_hi = xm_quad_s8_3600((ushort)(m0 >>  2), (ushort)(m0),       (ushort)(w >>  2), (ushort)(w));
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Crown v2.2: K=2.5 (n16=40, mask16=0xAAAA, 20 u32/tile) 2-word direct L1 + constant shifts
inline int4 xm_unpack_k2p5_vnni(__global const uint *__restrict tw32, const int lane) {
    const uint sb   = (uint)lane * 40u;
    const uint u0   = sb >> 5;
    const uint u1   = xm_wrap_idx(u0 + 1u, 20u);
    const uint boff = sb & 31u;
    const uint rsh  = (32u - boff) & 31u;
    const uint nz   = (uint)(-(int)(boff != 0u));
    const uint a0   = rotate(tw32[u0], 16u);
    const uint a1   = rotate(tw32[u1], 16u);
    const uint v0   = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1   = a1 << boff;
    const uint m1   = (v0 << 16) | (v1 >> 16);
    const uint prev16 = xm_shfl_prev_u32(m1 >> 8, sub_group_broadcast(m1 >> 8, 15u), lane);
    const uint m0   = (prev16 << 16) | (v0 >> 16);
    const uint c0_lo = xm_quad_s8_3600((ushort)(m0 >> 14), (ushort)(m0 >> 11), (ushort)(v0 >> 10), (ushort)(v0 >>  7));
    const uint c0_hi = xm_quad_s8_3600((ushort)(m0 >>  9), (ushort)(m0 >>  6), (ushort)(v0 >>  5), (ushort)(v0 >>  2));
    const uint c1_lo = xm_quad_s8_3600((ushort)(m0 >>  4), (ushort)(m0 >>  1), (ushort)(v0),       (ushort)(m1 >> 13));
    const uint c1_hi = xm_quad_s8_3600((ushort)(v0 >> 15), (ushort)(v0 >> 12), (ushort)(m1 >> 11), (ushort)(m1 >>  8));
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Wave 10A: K=4.5 (n16=72, mask16=0xAAAA, 36 u32/tile) 3-load constant-shift VNNI unpack (0 wraps!)
inline int4 xm_unpack_k4p5_vnni(__global const uint *__restrict tw32, const int lane) {
    const uint sb   = (uint)lane * 72u;
    const uint u0   = sb >> 5;
    const uint u1   = u0 + 1u;
    const uint u2   = u0 + 2u;
    const uint boff = sb & 31u;
    const uint rsh  = (32u - boff) & 31u;
    const uint nz   = (uint)(-(int)(boff != 0u));
    const uint a0   = rotate(tw32[u0], 16u);
    const uint a1   = rotate(tw32[u1], 16u);
    const uint a2   = rotate(tw32[u2], 16u);
    const uint v0   = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1   = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint v2   = a2 << boff;
    const uint m2   = (v1 << 16) | (v2 >> 16);
    const uint prev16 = xm_shfl_prev_u32(m2 >> 8, sub_group_broadcast(m2 >> 8, 15u), lane);
    const uint m0   = (prev16 << 16) | (v0 >> 16);
    const uint m1   = (v0 << 16) | (v1 >> 16);
    const uint c0_lo = xm_quad_s8_3600((ushort)(m0 >> 12), (ushort)(m0 >>  7), (ushort)(m1 >>  8), (ushort)(m1 >>  3));
    const uint c0_hi = xm_quad_s8_3600((ushort)(m0 >>  3), (ushort)(v0 >> 14), (ushort)(v1 >> 15), (ushort)(v1 >> 10));
    const uint c1_lo = xm_quad_s8_3600((ushort)(v0 >> 10), (ushort)(v0 >>  5), (ushort)(v1 >>  6), (ushort)(v1 >>  1));
    const uint c1_hi = xm_quad_s8_3600((ushort)(v0 >>  1), (ushort)(m1 >> 12), (ushort)(m2 >> 13), (ushort)(m2 >>  8));
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Wave 10A: Zero-loop, zero-shuffle precomputed shift unpacker for ALL even n16 in [12..96] (e.g. 68, 70).
// Replaces the 16-iteration 128-bit serial shift chain (~240 ALU ops/tile) with direct ulong extracts.
inline void xm_prep_even_shifts(
    const uint n16, const uint m16,
    uint *sh_p0, uint *sh_p1, uint *sh_p2, uint *sh_p3, uint *lo_m
) {
    const uint ka   = n16 >> 4;
    const uint gt80 = (n16 > 80u) ? 1u : 0u;
    uint eb = 0u, p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, lm = 0u;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        eb += ka + ((m16 >> j) & 1u);
        uint sh;
        if (eb <= 48u) {
            sh = 48u - eb;
            lm |= (1u << j);
        } else {
            sh = (gt80 != 0u) ? (96u - eb) : (80u - eb);
        }
        const uint bsh = (j & 3u) << 3;
        if (j < 4u)       p0 |= sh << bsh;
        else if (j < 8u)  p1 |= sh << bsh;
        else if (j < 12u) p2 |= sh << bsh;
        else              p3 |= sh << bsh;
    }
    *sh_p0 = p0; *sh_p1 = p1; *sh_p2 = p2; *sh_p3 = p3; *lo_m = lm;
}

inline int4 xm_unpack_even_fast_vnni(
    __global const uint *__restrict tw32,
    const uint n16,
    const uint u0_i, const uint u1_i, const uint u2_i, const uint u3_i, const uint u4_i,
    const uint boff, const uint rsh, const uint nz_m,
    const uint sh_p0, const uint sh_p1, const uint sh_p2, const uint sh_p3, const uint lo_m,
    const int lane
) {
    const uint a0 = rotate(tw32[u0_i], 16u);
    const uint a1 = rotate(tw32[u1_i], 16u);
    const uint a2 = rotate(tw32[u2_i], 16u);
    const uint a3 = (n16 > 48u) ? rotate(tw32[u3_i], 16u) : 0u;
    const uint a4 = (n16 > 80u) ? rotate(tw32[u4_i], 16u) : 0u;
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz_m);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz_m);
    const uint d2 = (n16 > 48u) ? ((a2 << boff) | ((a3 >> rsh) & nz_m)) : 0u;
    const uint d3 = (n16 > 80u) ? ((a3 << boff) | ((a4 >> rsh) & nz_m)) : 0u;
    const ulong w_lo = ((ulong)d0 << 32) | (ulong)d1;
    const ulong w_hi = (n16 > 80u)
        ? (((ulong)(d1 & 0xFFFFu) << 48) | ((ulong)d2 << 16) | (ulong)(d3 >> 16))
        : (((ulong)d1 << 32) | (ulong)d2);
    const ushort s0  = (ushort)(w_lo >> ((sh_p0 >>  0) & 0x3Fu));
    const ushort s1  = (ushort)(w_lo >> ((sh_p0 >>  8) & 0x3Fu));
    const ushort s2  = (ushort)(w_lo >> ((sh_p0 >> 16) & 0x3Fu));
    const ushort s3  = (ushort)(w_lo >> ((sh_p0 >> 24) & 0x3Fu));
    const ushort s4  = (ushort)(w_lo >> ((sh_p1 >>  0) & 0x3Fu));
    const ushort s5  = (ushort)(w_lo >> ((sh_p1 >>  8) & 0x3Fu));
    const ushort s6  = (ushort)(w_lo >> ((sh_p1 >> 16) & 0x3Fu));
    const ushort s7  = (ushort)(w_lo >> ((sh_p1 >> 24) & 0x3Fu));
    const ushort s8  = (ushort)((((lo_m >>  8u) & 1u) ? w_lo : w_hi) >> ((sh_p2 >>  0) & 0x3Fu));
    const ushort s9  = (ushort)((((lo_m >>  9u) & 1u) ? w_lo : w_hi) >> ((sh_p2 >>  8) & 0x3Fu));
    const ushort s10 = (ushort)((((lo_m >> 10u) & 1u) ? w_lo : w_hi) >> ((sh_p2 >> 16) & 0x3Fu));
    const ushort s11 = (ushort)((((lo_m >> 11u) & 1u) ? w_lo : w_hi) >> ((sh_p2 >> 24) & 0x3Fu));
    const ushort s12 = (ushort)((((lo_m >> 12u) & 1u) ? w_lo : w_hi) >> ((sh_p3 >>  0) & 0x3Fu));
    const ushort s13 = (ushort)((((lo_m >> 13u) & 1u) ? w_lo : w_hi) >> ((sh_p3 >>  8) & 0x3Fu));
    const ushort s14 = (ushort)((((lo_m >> 14u) & 1u) ? w_lo : w_hi) >> ((sh_p3 >> 16) & 0x3Fu));
    const ushort s15 = (ushort)((((lo_m >> 15u) & 1u) ? w_lo : w_hi) >> ((sh_p3 >> 24) & 0x3Fu));
    const uint c0_lo = xm_quad_s8_3600(s0, s1, s8,  s9);
    const uint c0_hi = xm_quad_s8_3600(s2, s3, s10, s11);
    const uint c1_lo = xm_quad_s8_3600(s4, s5, s12, s13);
    const uint c1_hi = xm_quad_s8_3600(s6, s7, s14, s15);
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Phase B3 Crown: Direct L1 uint32 VNNI unpack for ANY even n16 in [12..96]
inline int4 xm_unpack_even_u32_vnni(
    __global const uint *__restrict tw32,
    const uint n16,
    const uint u0_i, const uint boff, const uint rsh, const uint nz_m,
    const uint ka, const uint m16, const int lane
) {
    const uint n32  = n16 >> 1;
    const uint u1_i = xm_wrap_idx(u0_i + 1u, n32);
    const uint u2_i = xm_wrap_idx(u1_i + 1u, n32);
    const uint u3_i = xm_wrap_idx(u2_i + 1u, n32);
    const uint a0 = rotate(tw32[u0_i], 16u);
    const uint a1 = rotate(tw32[u1_i], 16u);
    const uint a2 = rotate(tw32[u2_i], 16u);
    const uint a3 = rotate(tw32[u3_i], 16u);
    uint hi = (a0 << boff) | ((a1 >> rsh) & nz_m);
    uint mi = (a1 << boff) | ((a2 >> rsh) & nz_m);
    uint lo = (a2 << boff) | ((a3 >> rsh) & nz_m);
    uint ex = 0u;
    if (n16 > 80u) {
        const uint u4_i = xm_wrap_idx(u3_i + 1u, n32);
        const uint a4 = rotate(tw32[u4_i], 16u);
        ex = (a3 << boff) | ((a4 >> rsh) & nz_m);
    }
    ushort s[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        const uint _k = ka + ((m16 >> j) & 1u);
        if (_k != 0u) {
            const uint _r = 32u - _k;
            hi = (hi << _k) | (mi >> _r);
            mi = (mi << _k) | (lo >> _r);
            lo = (lo << _k) | (ex >> _r);
            ex = ex << _k;
        }
        s[j] = (ushort)(hi >> 16);
    }
    const uint c0_lo = xm_quad_s8_3600(s[0], s[1], s[8],  s[9]);
    const uint c0_hi = xm_quad_s8_3600(s[2], s[3], s[10], s[11]);
    const uint c1_lo = xm_quad_s8_3600(s[4], s[5], s[12], s[13]);
    const uint c1_hi = xm_quad_s8_3600(s[6], s[7], s[14], s[15]);
    return xm_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}
#undef XM_SHL96_STEP

#ifdef XEFITQ_PORTABLE_CPU
inline int8 xm_cpu_dpas_col(__global const char *A_i8, const int P, const int K,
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
#define XM_M32_DPAS_BODY \
    c0 = xm_cpu_dpas_col(d_a8, P, K, row0 +  0, kt << 4, b_lo, b_hi, c0); \
    if (nr >  8) c1 = xm_cpu_dpas_col(d_a8, P, K, row0 +  8, kt << 4, b_lo, b_hi, c1); \
    if (nr > 16) c2 = xm_cpu_dpas_col(d_a8, P, K, row0 + 16, kt << 4, b_lo, b_hi, c2); \
    if (nr > 24) c3 = xm_cpu_dpas_col(d_a8, P, K, row0 + 24, kt << 4, b_lo, b_hi, c3);
#define XM_BLOCK_WRITE8(Y, N, P, COLX, ROW0, OB) \
    do { for (int _rr = 0; _rr < 8; ++_rr) (Y)[(long)((ROW0) + _rr) * (N) + (COLX) + lane] = (OB)[_rr]; } while (0)
#else
#define XM_M32_DPAS_BODY \
    { \
        const int8 _b = (int8)(b_lo, b_hi); \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0), _a0); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, c0); \
        if (nr >  8) c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, c1); \
        if (nr > 16) c2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, c2); \
        if (nr > 24) c3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, c3); \
    }
#define XM_BLOCK_WRITE8(Y, N, P, COLX, ROW0, OB) \
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)(Y), (N) * 2, (P), (N) * 2, (int2)((COLX), (ROW0)), (OB))
#endif

#define XM_REDUCE_K_I8(C_VEC, SLMI) \
    do { \
        if (sg_k != 0) { \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) (SLMI)[sg_k - 1][sg_n][_e][lane] = (C_VEC)[_e]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg_k == 0) { \
            _Pragma("unroll") \
            for (int _ks = 0; _ks < 3; ++_ks) { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) (C_VEC)[_e] += (SLMI)[_ks][sg_n][_e][lane]; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } while (0)

#define XM_EPI_CHUNK_BUCKET(F_VEC, ROFF) \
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
                        slm_h[sg_n][_e][lane] = xm_fwht16_lane(_t, lane); \
                    } \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
                if (sg_k == 0 && live_n) { \
                    if (fast_st && ((ROFF) + 8 <= nr)) { \
                        const float8 _scv = vload8(0, d_sx + row0 + (ROFF)) * k_h128; \
                        ushort _y[8]; \
                        _Pragma("unroll") \
                        for (int _e = 0; _e < 8; ++_e) { \
                            const float _h = xm_h4(slm_h[odd_n + 0][_e][lane], slm_h[odd_n + 2][_e][lane], \
                                                   slm_h[odd_n + 4][_e][lane], slm_h[odd_n + 6][_e][lane], sn); \
                            _y[_e] = xm_f32_to_bf16_hw(_h * (_scv[_e] * sv)); \
                        } \
                        XM_BLOCK_WRITE8(Y_out, N, P, n0, row0 + (ROFF), _y); \
                    } else if (ok_col) { \
                        _Pragma("unroll") \
                        for (int _e = 0; _e < 8; ++_e) { \
                            const int _rl = (ROFF) + _e; \
                            if (_rl < nr) { \
                                const int _gm = row0 + _rl; \
                                const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                                const float _h = xm_h4(slm_h[odd_n + 0][_e][lane], slm_h[odd_n + 2][_e][lane], \
                                                       slm_h[odd_n + 4][_e][lane], slm_h[odd_n + 6][_e][lane], sn); \
                                Y_out[(long)_dst_r * N + col] = xm_f32_to_bf16_hw(_h * (d_sx[_gm] * k_h128 * sv)); \
                            } \
                        } \
                    } \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
            } else if (sg_k == 0 && live_n && ok_col) { \
                const float _ksc = (p_hout == 1) ? (w_scale * XM_INV_SQRT16) : w_scale; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _rl = (ROFF) + _e; \
                    if (_rl < nr) { \
                        const int _gm = row0 + _rl; \
                        const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                        float _v = (F_VEC)[_e]; \
                        if (p_hout == 1) _v = xm_fwht16_lane(_v, lane); \
                        Y_out[(long)_dst_r * N + col] = xm_f32_to_bf16_hw(_v * (d_sx[_gm] * _ksc * sv)); \
                    } \
                } \
            } \
        } \
    } while (0)

// ---------------------------------------------------------------------------
// Kernel 7 & 8: Zero-Sync Bucketed INT8 XMX M32 MoE (K4 fast + generic B=16)
//   Grid:  (ceil(N / 128), max_tiles, proj_cnt), Local: (512, 1, 1)
// ---------------------------------------------------------------------------
#define XM_DEFINE_BUCKET_XMX_M32(KNAME, IS_K4) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global ushort                         *__restrict d_out, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   proj_base, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_f[8][8][16]; \
    __local float slm_h[8][8][16]; \
    __local int   slm_i[3][8][8][16]; \
    const int wg_x = (int)get_group_id(0); \
    const int t    = (int)get_group_id(1); \
    const int gz   = (int)get_group_id(2); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int sg_n = sg & 7; \
    const int sg_k = sg >> 3; \
    const int pj   = proj_base + gz; \
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        if (pj == 2) { \
            const int lid = sg * 16 + lane; \
            const int col = wg_x * 128 + (lid & 127); \
            if (col < N) { \
                for (int rr = (lid >> 7); rr < nr; rr += 4) { \
                    const int gm = row0 + rr; \
                    const int dst_r = (d_perm != 0) ? d_perm[gm] : gm; \
                    Y_out[(long)dst_r * N + col] = (ushort)0; \
                } \
            } \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off); \
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags); \
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g); \
    const int p_hout   = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u); \
    const float w_scale = XM_SW_3600_F32 * p_g; \
    const float k_h128  = w_scale * XM_INV_SQRT128; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off; \
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local); \
    const int sn     = sg_n >> 1; \
    const int odd_n  = sg_n & 1; \
    const int n_tile = wg_x * 8 + sg_n; \
    const int n0     = n_tile << 4; \
    const int col    = n0 + lane; \
    const bool live_n = (n0 < N); \
    const bool ok_col = (col < N); \
    const bool use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
    if (live_n) { \
        if (IS_K4) { \
            __global const uint *tw_base = (__global const uint *)w_base; \
            if (use_w2d) { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = sg_k * 2; kt < k_tiles; kt += 8) { \
                    const uint2 r_lo = (uint2)(tw_base[(long)(2 * kt + 0) * N + col], tw_base[(long)(2 * kt + 1) * N + col]); \
                    const uint2 r_hi = (uint2)(tw_base[(long)(2 * kt + 2) * N + col], tw_base[(long)(2 * kt + 3) * N + col]); \
                    const int4 b_lo = xm_unpack_k4_raw(r_lo, lane); \
                    const int4 b_hi = xm_unpack_k4_raw(r_hi, lane); \
                    XM_M32_DPAS_BODY \
                } \
            } else { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = sg_k * 2; kt < k_tiles; kt += 8) { \
                    const int4 b_lo = xm_unpack_k4_vnni(tw_base + ((long)kt * n_tiles_n + n_tile) * 32L, lane); \
                    const int4 b_hi = xm_unpack_k4_vnni(tw_base + ((long)(kt + 1) * n_tiles_n + n_tile) * 32L, lane); \
                    XM_M32_DPAS_BODY \
                } \
            } \
        } else { \
            const uint n16 = (pj == 0) ? meta.gate_n16 : ((pj == 1) ? meta.up_n16 : meta.down_n16); \
            const uint m16 = (pj == 0) ? meta.gate_mask16 : ((pj == 1) ? meta.up_mask16 : meta.down_mask16); \
            if (use_w2d && n16 == 64u && m16 == 0u) { \
                __global const uint *tw_base = (__global const uint *)w_base; \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = sg_k * 2; kt < k_tiles; kt += 8) { \
                    const uint2 r_lo = (uint2)(tw_base[(long)(2 * kt + 0) * N + col], tw_base[(long)(2 * kt + 1) * N + col]); \
                    const uint2 r_hi = (uint2)(tw_base[(long)(2 * kt + 2) * N + col], tw_base[(long)(2 * kt + 3) * N + col]); \
                    const int4 b_lo = xm_unpack_k4_raw(r_lo, lane); \
                    const int4 b_hi = xm_unpack_k4_raw(r_hi, lane); \
                    XM_M32_DPAS_BODY \
                } \
            } else if (use_w2d && n16 == 48u && m16 == 0u) { \
                __global const uint *tw_base = (__global const uint *)w_base; \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = sg_k * 2; kt < k_tiles; kt += 8) { \
                    const long y0 = (long)(kt >> 1) * 3L; \
                    const int8 b01 = xm_unpack_k3_pair_2d_s8(tw_base[(y0 + 0L) * N + col], \
                                                             tw_base[(y0 + 1L) * N + col], \
                                                             tw_base[(y0 + 2L) * N + col], lane); \
                    const int4 b_lo = b01.lo; \
                    const int4 b_hi = b01.hi; \
                    XM_M32_DPAS_BODY \
                } \
            } else { \
                const uint ka  = n16 >> 4; \
                const uint end_b = (uint)lane * n16; \
                const uint sb  = (end_b < 16u) ? (n16 * 16u + end_b - 16u) : (end_b - 16u); \
                const uint w0i = sb >> 4; \
                const uint boff16 = sb & 15u; \
                const uint rsh16  = (32u - boff16) & 31u; \
                const uint nz16   = (uint)(-(int)(boff16 != 0u)); \
                __global const ushort *tw_base = (__global const ushort *)w_base; \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = sg_k * 2; kt < k_tiles; kt += 8) { \
                    const int4 b_lo = xm_unpack_generic_u16_vnni(tw_base + ((long)kt * n_tiles_n + n_tile) * (long)n16, \
                                                                 n16, w0i, boff16, rsh16, nz16, ka, m16, lane); \
                    const int4 b_hi = xm_unpack_generic_u16_vnni(tw_base + ((long)(kt + 1) * n_tiles_n + n_tile) * (long)n16, \
                                                                 n16, w0i, boff16, rsh16, nz16, ka, m16, lane); \
                    XM_M32_DPAS_BODY \
                } \
            } \
        } \
    } \
    XM_REDUCE_K_I8(c0, slm_i); \
    if (nr >  8) XM_REDUCE_K_I8(c1, slm_i); \
    if (nr > 16) XM_REDUCE_K_I8(c2, slm_i); \
    if (nr > 24) XM_REDUCE_K_I8(c3, slm_i); \
    const float sv = ok_col ? (float)svh_p[col] : 0.0f; \
    const bool fast_st = (d_perm == 0) && ((N & 31) == 0) && ((n0 & 3) == 0) && (wg_x * 128 + sn * 32 + 32 <= N); \
    const float8 f0 = convert_float8(c0); \
    XM_EPI_CHUNK_BUCKET(f0,  0); \
    if (nr >  8) { const float8 f1 = convert_float8(c1); XM_EPI_CHUNK_BUCKET(f1,  8); } \
    if (nr > 16) { const float8 f2 = convert_float8(c2); XM_EPI_CHUNK_BUCKET(f2, 16); } \
    if (nr > 24) { const float8 f3 = convert_float8(c3); XM_EPI_CHUNK_BUCKET(f3, 24); } \
}

XM_DEFINE_BUCKET_XMX_M32(xefitq_v4_moe_bucket_xmx_m32_k4,      1)
XM_DEFINE_BUCKET_XMX_M32(xefitq_v4_moe_bucket_xmx_m32_generic, 0)

// ---------------------------------------------------------------------------
// Kernel 9: Zero-Sync Bucketed INT8 XMX M64 K4 (halves weight reads at pp2048/pp4096)
//   Grid:  (ceil(N / 128), max_tiles, proj_cnt), Local: (512, 1, 1)
// ---------------------------------------------------------------------------
#ifdef XEFITQ_PORTABLE_CPU
#define XM_M64_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        C0 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  0, kt << 4, b_lo, b_hi, C0); \
        if (nr > (ROFF_BASE) +  8) C1 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  8, kt << 4, b_lo, b_hi, C1); \
        if (nr > (ROFF_BASE) + 16) C2 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 16, kt << 4, b_lo, b_hi, C2); \
        if (nr > (ROFF_BASE) + 24) C3 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 24, kt << 4, b_lo, b_hi, C3); \
    }
#else
#define XM_M64_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        const int8 _b = (int8)(b_lo, b_hi); \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0 + (ROFF_BASE)), _a0); \
        C0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, C0); \
        if (nr > (ROFF_BASE) +  8) C1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, C1); \
        if (nr > (ROFF_BASE) + 16) C2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, C2); \
        if (nr > (ROFF_BASE) + 24) C3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, C3); \
    }
#endif

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m64_k4(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_tiles,
    __global const int                      *__restrict d_ntiles,
    __global const int                      *__restrict d_perm,
    __global const char                     *__restrict d_a8,
    __global const float                    *__restrict d_sx,
    __global ushort                         *__restrict d_out,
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
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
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
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const float w_scale = XM_SW_3600_F32 * p_g;
    const float k_h128  = w_scale * XM_INV_SQRT128;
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
    if (live_n) {
        __global const uint *tw_base = (__global const uint *)w_base;
        __attribute__((opencl_unroll_hint(1)))
        for (int kt = sg_k * 2; kt < k_tiles; kt += 8) {
            const int4 b_lo = xm_unpack_k4_vnni(tw_base + ((long)kt * n_tiles_n + n_tile) * 32L, lane);
            const int4 b_hi = xm_unpack_k4_vnni(tw_base + ((long)(kt + 1) * n_tiles_n + n_tile) * 32L, lane);
            XM_M64_DPAS_HALF(c0, c1, c2, c3,  0,  0);
            XM_M64_DPAS_HALF(c4, c5, c6, c7, 32, 32);
        }
    }
    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 31) == 0) && ((n0 & 3) == 0) && (wg_x * 128 + sn * 32 + 32 <= N);
    XM_REDUCE_K_I8(c0, slm_i);
    if (nr >  8) XM_REDUCE_K_I8(c1, slm_i);
    if (nr > 16) XM_REDUCE_K_I8(c2, slm_i);
    if (nr > 24) XM_REDUCE_K_I8(c3, slm_i);
    { const float8 f0 = convert_float8(c0); XM_EPI_CHUNK_BUCKET(f0,  0); }
    if (nr >  8) { const float8 f1 = convert_float8(c1); XM_EPI_CHUNK_BUCKET(f1,  8); }
    if (nr > 16) { const float8 f2 = convert_float8(c2); XM_EPI_CHUNK_BUCKET(f2, 16); }
    if (nr > 24) { const float8 f3 = convert_float8(c3); XM_EPI_CHUNK_BUCKET(f3, 24); }
    if (nr > 32) {
        XM_REDUCE_K_I8(c4, slm_i);
        if (nr > 40) XM_REDUCE_K_I8(c5, slm_i);
        if (nr > 48) XM_REDUCE_K_I8(c6, slm_i);
        if (nr > 56) XM_REDUCE_K_I8(c7, slm_i);
        { const float8 f4 = convert_float8(c4); XM_EPI_CHUNK_BUCKET(f4, 32); }
        if (nr > 40) { const float8 f5 = convert_float8(c5); XM_EPI_CHUNK_BUCKET(f5, 40); }
        if (nr > 48) { const float8 f6 = convert_float8(c6); XM_EPI_CHUNK_BUCKET(f6, 48); }
        if (nr > 56) { const float8 f7 = convert_float8(c7); XM_EPI_CHUNK_BUCKET(f7, 56); }
    }
}
#undef XM_M64_DPAS_HALF

// ---------------------------------------------------------------------------
// Kernel 10: Zero-K-Split Bucketed INT8 XMX M64xN512 K4 (0 K-reduce barriers,
//   4x fewer A reads on N=512 gate/up, contiguous n_tile DRAM access,
//   1-stage vload2 software pipeline + A_i8 32r16x2c prefetch, H16-first epilogue)
//   Grid:  (N / 512, max_tiles, proj_cnt), Local: (512, 1, 1)  [requires N % 512 == 0]
// ---------------------------------------------------------------------------
#ifdef XEFITQ_PORTABLE_CPU
#define XM_N512_PREFETCH_A(KT_POS) ((void)0)
#else
#define XM_N512_PREFETCH_A(KT_POS) \
    do { \
        if (sg < 2 && (sg * 32) < nr) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)d_a8, K, P, K, (int2)((KT_POS) << 3, row0 + sg * 32)); \
        } \
    } while (0)
#endif

#define XM_N512_FLUSH8(C_VEC, RB) \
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
                        slm_h[hb][sg_n][_e][lane] = xm_fwht16_lane(_t, lane); \
                    } \
                } \
                barrier(CLK_LOCAL_MEM_FENCE); \
                if (fast_st && ((RB) + 8 <= nr)) { \
                    const float8 _scv = vload8(0, d_sx + row0 + (RB)) * k_h128; \
                    ushort _y[8]; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _h = xm_h4(slm_h[hb][odd_n + 0][_e][lane], slm_h[hb][odd_n + 2][_e][lane], \
                                               slm_h[hb][odd_n + 4][_e][lane], slm_h[hb][odd_n + 6][_e][lane], sn); \
                        _y[_e] = xm_f32_to_bf16_hw(_h * (_scv[_e] * sv)); \
                    } \
                    XM_BLOCK_WRITE8(Y_out, N, P, n0, row0 + (RB), _y); \
                } else if (ok_col) { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const int _rl = (RB) + _e; \
                        if (_rl < nr) { \
                            const int _gm = row0 + _rl; \
                            const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                            const float _h = xm_h4(slm_h[hb][odd_n + 0][_e][lane], slm_h[hb][odd_n + 2][_e][lane], \
                                                   slm_h[hb][odd_n + 4][_e][lane], slm_h[hb][odd_n + 6][_e][lane], sn); \
                            Y_out[(long)_dst_r * N + col] = xm_f32_to_bf16_hw(_h * (d_sx[_gm] * k_h128 * sv)); \
                        } \
                    } \
                } \
                if ((RB) + 8 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
            } else if (ok_col) { \
                const float _ksc = (p_hout == 1) ? (w_scale * XM_INV_SQRT16) : w_scale; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _rl = (RB) + _e; \
                    if (_rl < nr) { \
                        const int _gm = row0 + _rl; \
                        const int _dst_r = (d_perm != 0) ? d_perm[_gm] : _gm; \
                        float _v = _fv[_e]; \
                        if (p_hout == 1) _v = xm_fwht16_lane(_v, lane); \
                        Y_out[(long)_dst_r * N + col] = xm_f32_to_bf16_hw(_v * (d_sx[_gm] * _ksc * sv)); \
                    } \
                } \
            } \
        } \
    } while (0)

#ifdef XEFITQ_PORTABLE_CPU
#define XM_N512_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        C0 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  0, kt << 4, b_lo, b_hi, C0); \
        if (nr > (ROFF_BASE) +  8) C1 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  8, kt << 4, b_lo, b_hi, C1); \
        if (nr > (ROFF_BASE) + 16) C2 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 16, kt << 4, b_lo, b_hi, C2); \
        if (nr > (ROFF_BASE) + 24) C3 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 24, kt << 4, b_lo, b_hi, C3); \
    }
#else
#define XM_N512_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        const int8 _b = (int8)(b_lo, b_hi); \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0 + (ROFF_BASE)), _a0); \
        C0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, C0); \
        if (nr > (ROFF_BASE) +  8) C1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, C1); \
        if (nr > (ROFF_BASE) + 16) C2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, C2); \
        if (nr > (ROFF_BASE) + 24) C3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, C3); \
    }
#endif

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m64_n512_k4(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_tiles,
    __global const int                      *__restrict d_ntiles,
    __global const int                      *__restrict d_perm,
    __global const char                     *__restrict d_a8,
    __global const float                    *__restrict d_sx,
    __global ushort                         *__restrict d_out,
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
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int hb    = sg >> 3;
    const int sg_n  = sg & 7;
    const int sn    = sg_n >> 1;
    const int odd_n = sg_n & 1;
    const int pj    = proj_base + gz;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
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
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const float w_scale = XM_SW_3600_F32 * p_g;
    const float k_h128  = w_scale * XM_INV_SQRT128;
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

    XM_N512_PREFETCH_A(0);
    uint2 raw_lo = xm_load_k4_raw(tw_p, lane);
    uint2 raw_hi = xm_load_k4_raw(tw_p + tw_step, lane);

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    __attribute__((opencl_unroll_hint(1)))
    for (int kt = 0; kt < k_tiles; kt += 2) {
        if ((kt & 3) == 0 && (kt + 4 < k_tiles)) {
            XM_N512_PREFETCH_A(kt + 4);
        }
        uint2 n_lo = raw_lo, n_hi = raw_hi;
        if (kt + 2 < k_tiles) {
            __global const uint *tw_next = tw_p + (long)(kt + 2) * tw_step;
            n_lo = xm_load_k4_raw(tw_next, lane);
            n_hi = xm_load_k4_raw(tw_next + tw_step, lane);
        }
        const int4 b_lo = xm_unpack_k4_raw(raw_lo, lane);
        const int4 b_hi = xm_unpack_k4_raw(raw_hi, lane);
        XM_N512_DPAS_HALF(c0, c1, c2, c3,  0,  0);
        XM_N512_DPAS_HALF(c4, c5, c6, c7, 32, 32);
        raw_lo = n_lo;
        raw_hi = n_hi;
    }

    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 15) == 0) && (n0 + 16 <= N);
    XM_N512_FLUSH8(c0,  0); XM_N512_FLUSH8(c1,  8);
    XM_N512_FLUSH8(c2, 16); XM_N512_FLUSH8(c3, 24);
    XM_N512_FLUSH8(c4, 32); XM_N512_FLUSH8(c5, 40);
    XM_N512_FLUSH8(c6, 48); XM_N512_FLUSH8(c7, 56);
}
#undef XM_N512_DPAS_HALF
#undef XM_N512_PREFETCH_A

// ---------------------------------------------------------------------------
// Kernel 11: Zero-K-Split Bucketed INT8 XMX M64xN512 K3 (n16=48, 3.000 bpw)
//   Direct-VNNI ch=lane>>3 K=3 unpacker (15 -> 2 shuffles, 0-ULP bit-exact).
//   Grid:  (N / 512, max_tiles, proj_cnt), Local: (512, 1, 1)  [requires N % 512 == 0]
// ---------------------------------------------------------------------------
#ifdef XEFITQ_PORTABLE_CPU
#define XM_N512K3_PREFETCH_A(KT_POS) ((void)0)
#define XM_N512K3_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        C0 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  0, kt << 4, b_lo, b_hi, C0); \
        if (nr > (ROFF_BASE) +  8) C1 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) +  8, kt << 4, b_lo, b_hi, C1); \
        if (nr > (ROFF_BASE) + 16) C2 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 16, kt << 4, b_lo, b_hi, C2); \
        if (nr > (ROFF_BASE) + 24) C3 = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF_BASE) + 24, kt << 4, b_lo, b_hi, C3); \
    }
#else
#define XM_N512K3_PREFETCH_A(KT_POS) \
    do { \
        if (sg < 2 && (sg * 32) < nr) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)d_a8, K, P, K, (int2)((KT_POS) << 3, row0 + sg * 32)); \
        } \
    } while (0)
#define XM_N512K3_DPAS_HALF(C0, C1, C2, C3, ROFF_BASE, NR_LIM) \
    if (nr > (NR_LIM)) { \
        const int8 _b = (int8)(b_lo, b_hi); \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_a8, K, P, K, (int2)(kt << 3, row0 + (ROFF_BASE)), _a0); \
        C0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, C0); \
        C1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, C1); \
        C2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, C2); \
        C3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, C3); \
    }
#endif

#ifndef XF_MOE_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m64_n512_k3(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_tiles,
    __global const int                      *__restrict d_ntiles,
    __global const int                      *__restrict d_perm,
    __global const char                     *__restrict d_a8,
    __global const float                    *__restrict d_sx,
    __global ushort                         *__restrict d_out,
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
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int hb    = sg >> 3;
    const int sg_n  = sg & 7;
    const int sn    = sg_n >> 1;
    const int odd_n = sg_n & 1;
    const int pj    = proj_base + gz;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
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
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const float w_scale = XM_SW_3600_F32 * p_g;
    const float k_h128  = w_scale * XM_INV_SQRT128;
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

    XM_N512K3_PREFETCH_A(0);
    uint2 raw_lo = xm_load_k3_raw(tw_p, lane);
    uint2 raw_hi = xm_load_k3_raw(tw_p + tw_step, lane);

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    __attribute__((opencl_unroll_hint(1)))
    for (int kt = 0; kt < k_tiles; kt += 2) {
        if ((kt & 3) == 0 && (kt + 4 < k_tiles)) {
            XM_N512K3_PREFETCH_A(kt + 4);
        }
        uint2 n_lo = raw_lo, n_hi = raw_hi;
        if (kt + 2 < k_tiles) {
            __global const uint *tw_next = tw_p + (long)(kt + 2) * tw_step;
            n_lo = xm_load_k3_raw(tw_next, lane);
            n_hi = xm_load_k3_raw(tw_next + tw_step, lane);
        }
        const int4 b_lo = xm_unpack_k3_raw(raw_lo, lane);
        const int4 b_hi = xm_unpack_k3_raw(raw_hi, lane);
        XM_N512K3_DPAS_HALF(c0, c1, c2, c3,  0,  0);
        XM_N512K3_DPAS_HALF(c4, c5, c6, c7, 32, 32);
        raw_lo = n_lo;
        raw_hi = n_hi;
    }

    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 15) == 0) && (n0 + 16 <= N);
    XM_N512_FLUSH8(c0,  0); XM_N512_FLUSH8(c1,  8);
    XM_N512_FLUSH8(c2, 16); XM_N512_FLUSH8(c3, 24);
    XM_N512_FLUSH8(c4, 32); XM_N512_FLUSH8(c5, 40);
    XM_N512_FLUSH8(c6, 48); XM_N512_FLUSH8(c7, 56);
}
#endif // !XF_MOE_DECODE128_ONLY

// Kernel 12: Bucketed INT8 XMX M64xN128 K3 (n16=48, 3.000 bpw, arbitrary N%128)
//   Exact K=3 twin of m64_k4 for TP=2 (I_local=256) where N%512 != 0.
//   Grid:  (ceil(N / 128), max_tiles, proj_cnt), Local: (512, 1, 1)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_moe_bucket_xmx_m64_k3(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_tiles,
    __global const int                      *__restrict d_ntiles,
    __global const int                      *__restrict d_perm,
    __global const char                     *__restrict d_a8,
    __global const float                    *__restrict d_sx,
    __global ushort                         *__restrict d_out,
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
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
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
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    const float p_g    = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int p_hout   = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const float w_scale = XM_SW_3600_F32 * p_g;
    const float k_h128  = w_scale * XM_INV_SQRT128;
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
    if (live_n) {
        const long tw_step = (long)n_tiles_n * 24L;
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 24L;
        __attribute__((opencl_unroll_hint(1)))
        for (int kt = sg_k * 2; kt < k_tiles; kt += 8) {
            __global const uint *tw_cur = tw_p + (long)kt * tw_step;
            const int4 b_lo = xm_unpack_k3_raw(xm_load_k3_raw(tw_cur, lane), lane);
            const int4 b_hi = xm_unpack_k3_raw(xm_load_k3_raw(tw_cur + tw_step, lane), lane);
            XM_N512K3_DPAS_HALF(c0, c1, c2, c3,  0,  0);
            XM_N512K3_DPAS_HALF(c4, c5, c6, c7, 32, 32);
        }
    }
    const float sv = ok_col ? (float)svh_p[col] : 0.0f;
    const bool fast_st = (d_perm == 0) && ((N & 31) == 0) && ((n0 & 3) == 0) && (wg_x * 128 + sn * 32 + 32 <= N);
    XM_REDUCE_K_I8(c0, slm_i);
    if (nr >  8) XM_REDUCE_K_I8(c1, slm_i);
    if (nr > 16) XM_REDUCE_K_I8(c2, slm_i);
    if (nr > 24) XM_REDUCE_K_I8(c3, slm_i);
    { const float8 f0 = convert_float8(c0); XM_EPI_CHUNK_BUCKET(f0,  0); }
    if (nr >  8) { const float8 f1 = convert_float8(c1); XM_EPI_CHUNK_BUCKET(f1,  8); }
    if (nr > 16) { const float8 f2 = convert_float8(c2); XM_EPI_CHUNK_BUCKET(f2, 16); }
    if (nr > 24) { const float8 f3 = convert_float8(c3); XM_EPI_CHUNK_BUCKET(f3, 24); }
    if (nr > 32) {
        XM_REDUCE_K_I8(c4, slm_i);
        if (nr > 40) XM_REDUCE_K_I8(c5, slm_i);
        if (nr > 48) XM_REDUCE_K_I8(c6, slm_i);
        if (nr > 56) XM_REDUCE_K_I8(c7, slm_i);
        { const float8 f4 = convert_float8(c4); XM_EPI_CHUNK_BUCKET(f4, 32); }
        if (nr > 40) { const float8 f5 = convert_float8(c5); XM_EPI_CHUNK_BUCKET(f5, 40); }
        if (nr > 48) { const float8 f6 = convert_float8(c6); XM_EPI_CHUNK_BUCKET(f6, 48); }
        if (nr > 56) { const float8 f7 = convert_float8(c7); XM_EPI_CHUNK_BUCKET(f7, 56); }
    }
}
#undef XM_N512K3_DPAS_HALF
#undef XM_N512K3_PREFETCH_A
#undef XM_N512_FLUSH8

// ===========================================================================
// Wave 7 Rocket A: 128-GRF Zero-K-Split W2D Grouped XMX M=2..32 MoE Decode
//   - Local=128 (8 SGs = 1 H_128 block, 4 KiB SLM, 0 K-reduce barriers,
//     up to 8 WGs/XeCore = 256 resident WGs on B70!)
//   - Dual-input gz=2 Gate+Up single launch OR gz=1 Down launch
//   - Uniform nr<=8 / nr<=16 / nr<=32 DPAS paths (1 DPAS/K32 for 95%+ tiles at C=16!)
//   - W2D flat 2D block reads (m8k16v1/m4k16v1) + raw fallback, 0-ULP bit-exact
//   - Compiled in BOTH xefitq_v4_moe_decode128 (128-GRF) and xefitq_v4_moe
// ===========================================================================
#ifdef XEFITQ_PORTABLE_CPU
#define XM_GRP32_USE_2DW 0
#define XM_GRP32_DPAS_8(KT, B, C0) \
    do { (C0) = xm_cpu_dpas_col(d_a8, P, K, row0 + 0, (KT) << 4, (B).lo, (B).hi, (C0)); } while (0)
#define XM_GRP32_DPAS_16(KT, B, C0, C1) \
    do { \
        (C0) = xm_cpu_dpas_col(d_a8, P, K, row0 + 0, (KT) << 4, (B).lo, (B).hi, (C0)); \
        (C1) = xm_cpu_dpas_col(d_a8, P, K, row0 + 8, (KT) << 4, (B).lo, (B).hi, (C1)); \
    } while (0)
#define XM_GRP32_DPAS_32(KT, B, C0, C1, C2, C3) \
    do { \
        (C0) = xm_cpu_dpas_col(d_a8, P, K, row0 +  0, (KT) << 4, (B).lo, (B).hi, (C0)); \
        (C1) = xm_cpu_dpas_col(d_a8, P, K, row0 +  8, (KT) << 4, (B).lo, (B).hi, (C1)); \
        (C2) = xm_cpu_dpas_col(d_a8, P, K, row0 + 16, (KT) << 4, (B).lo, (B).hi, (C2)); \
        if (nr > 24) (C3) = xm_cpu_dpas_col(d_a8, P, K, row0 + 24, (KT) << 4, (B).lo, (B).hi, (C3)); \
    } while (0)
#define XM_GRP32_SLM_W8(SG, W8) \
    do { _Pragma("unroll") for (int _e = 0; _e < 8; ++_e) slm_epi[(SG)][_e][lane] = (W8)[_e]; } while (0)
#elif defined(XE_TARGET_DG2)
#define XM_GRP32_USE_2DW 0
#define XM_GRP32_DPAS_8(KT, B, C0) \
    do { \
        const short8 _x0 = xm_load_a8_k32(d_a8, P, K, row0 + 0, (KT) << 4, lane); \
        (C0) = intel_sub_group_i8_i8_matrix_mad_k32(_x0, (B), (C0)); \
    } while (0)
#define XM_GRP32_DPAS_16(KT, B, C0, C1) \
    do { \
        const int _k0 = (KT) << 4; \
        (C0) = intel_sub_group_i8_i8_matrix_mad_k32(xm_load_a8_k32(d_a8, P, K, row0 + 0, _k0, lane), (B), (C0)); \
        (C1) = intel_sub_group_i8_i8_matrix_mad_k32(xm_load_a8_k32(d_a8, P, K, row0 + 8, _k0, lane), (B), (C1)); \
    } while (0)
#define XM_GRP32_DPAS_32(KT, B, C0, C1, C2, C3) \
    do { \
        const int _k0 = (KT) << 4; \
        (C0) = intel_sub_group_i8_i8_matrix_mad_k32(xm_load_a8_k32(d_a8, P, K, row0 +  0, _k0, lane), (B), (C0)); \
        (C1) = intel_sub_group_i8_i8_matrix_mad_k32(xm_load_a8_k32(d_a8, P, K, row0 +  8, _k0, lane), (B), (C1)); \
        (C2) = intel_sub_group_i8_i8_matrix_mad_k32(xm_load_a8_k32(d_a8, P, K, row0 + 16, _k0, lane), (B), (C2)); \
        if (nr > 24) (C3) = intel_sub_group_i8_i8_matrix_mad_k32(xm_load_a8_k32(d_a8, P, K, row0 + 24, _k0, lane), (B), (C3)); \
    } while (0)
#define XM_GRP32_SLM_W8(SG, W8) \
    intel_sub_group_block_write8((__local uint *)&slm_epi[(SG)][0][0], as_uint8(W8))
#else
#define XM_GRP32_USE_2DW 1
#define XM_GRP32_DPAS_8(KT, B, C0) \
    do { \
        ushort _a0[8]; \
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)d_a8, K, P, K, (int2)((KT) << 3, row0), _a0); \
        (C0) = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])), (B), (C0)); \
    } while (0)
#define XM_GRP32_DPAS_16(KT, B, C0, C1) \
    do { \
        ushort _a[16]; \
        intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)d_a8, K, P, K, (int2)((KT) << 3, row0), _a); \
        (C0) = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a[0])), (B), (C0)); \
        (C1) = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a[8])), (B), (C1)); \
    } while (0)
#define XM_GRP32_DPAS_32(KT, B, C0, C1, C2, C3) \
    do { \
        ushort _a0[16]; \
        intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)d_a8, K, P, K, (int2)((KT) << 3, row0), _a0); \
        (C0) = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])), (B), (C0)); \
        (C1) = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])), (B), (C1)); \
        ushort _a1[16]; \
        intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)d_a8, K, P, K, (int2)((KT) << 3, row0 + 16), _a1); \
        (C2) = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a1[0])), (B), (C2)); \
        if (nr > 24) (C3) = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a1[8])), (B), (C3)); \
    } while (0)
#define XM_GRP32_SLM_W8(SG, W8) \
    intel_sub_group_block_write8((__local uint *)&slm_epi[(SG)][0][0], as_uint8(W8))
#endif

#define XM_GRP32_DPAS_DISPATCH(KT, B) \
    do { \
        if (nr <= 8) { \
            XM_GRP32_DPAS_8((KT), (B), c0); \
        } else if (nr <= 16) { \
            XM_GRP32_DPAS_16((KT), (B), c0, c1); \
        } else { \
            XM_GRP32_DPAS_32((KT), (B), c0, c1, c2, c3); \
        } \
    } while (0)

#define XM_GRP32_EPI8(A_VEC, ROFF) \
    do { \
        if ((ROFF) < nr) { \
            if (p_hout == 2) { \
                const float8 _w = xm_fwht16_fast_f8(convert_float8(A_VEC), m1, m2, m4, m8); \
                XM_GRP32_SLM_W8(sg, _w); \
                barrier(CLK_LOCAL_MEM_FENCE); \
                const int _rl = (ROFF) + sg; \
                if (_rl < nr) { \
                    const float _s0 = slm_epi[0][sg][lane]; \
                    const float _s1 = slm_epi[1][sg][lane]; \
                    const float _s2 = slm_epi[2][sg][lane]; \
                    const float _s3 = slm_epi[3][sg][lane]; \
                    const float _s4 = slm_epi[4][sg][lane]; \
                    const float _s5 = slm_epi[5][sg][lane]; \
                    const float _s6 = slm_epi[6][sg][lane]; \
                    const float _s7 = slm_epi[7][sg][lane]; \
                    const float _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                    const float _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                    const float _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                    const float _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                    const float _sc = d_sx[row0 + _rl] * k_h128; \
                    const ushort8 _ob = (ushort8)( \
                        xm_f32_to_bf16_hw((_b0 + _b4) * (_sc * sv0)), \
                        xm_f32_to_bf16_hw((_b1 + _b5) * (_sc * sv1)), \
                        xm_f32_to_bf16_hw((_b2 + _b6) * (_sc * sv2)), \
                        xm_f32_to_bf16_hw((_b3 + _b7) * (_sc * sv3)), \
                        xm_f32_to_bf16_hw((_b0 - _b4) * (_sc * sv4)), \
                        xm_f32_to_bf16_hw((_b1 - _b5) * (_sc * sv5)), \
                        xm_f32_to_bf16_hw((_b2 - _b6) * (_sc * sv6)), \
                        xm_f32_to_bf16_hw((_b3 - _b7) * (_sc * sv7))); \
                    const long _dr = (d_perm != 0) ? (long)d_perm[row0 + _rl] : (long)(row0 + _rl); \
                    xm_sg_store_us8(Y_out + _dr * (long)N + (long)wg_n0, _ob, lane); \
                } \
                if ((ROFF) + 8 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
            } else { \
                const float _ksc = (p_hout == 1) ? (w_scale * XM_INV_SQRT16) : w_scale; \
                const float8 _fv = convert_float8(A_VEC); \
                const int _col = wg_n0 + sg * 16 + lane; \
                const float _sv = (float)svh_p[_col]; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _rl = (ROFF) + _e; \
                    if (_rl < nr) { \
                        const int _gm = row0 + _rl; \
                        const long _dr = (d_perm != 0) ? (long)d_perm[_gm] : (long)_gm; \
                        float _v = _fv[_e]; \
                        if (p_hout == 1) _v = xm_fwht16_lane(_v, lane); \
                        Y_out[_dr * (long)N + (long)_col] = xm_f32_to_bf16_hw(_v * (d_sx[_gm] * _ksc * _sv)); \
                    } \
                } \
            } \
        } \
    } while (0)

#if XM_GRP32_USE_2DW
#define XM_GRP32_KLOOP_K4() \
    if (use_w2d && ((k_tiles & 3) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = k_tiles * 2; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 4) { \
            if (kt + 4 < k_tiles) { \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, (kt + 4) * 2)); \
            } \
            const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
                (long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2)); \
            const int8 b0 = (int8)(xm_unpack_k4_raw((uint2)(_w.s0, _w.s1), lane), \
                                   xm_unpack_k4_raw((uint2)(_w.s2, _w.s3), lane)); \
            XM_GRP32_DPAS_DISPATCH(kt, b0); \
            const int8 b1 = (int8)(xm_unpack_k4_raw((uint2)(_w.s4, _w.s5), lane), \
                                   xm_unpack_k4_raw((uint2)(_w.s6, _w.s7), lane)); \
            XM_GRP32_DPAS_DISPATCH(kt + 2, b1); \
        } \
    } else { \
        const long tw_step = (long)n_tiles_n * 32L; \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 32L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 2) { \
            __global const uint *tw_cur = tw_p + (long)kt * tw_step; \
            const int8 b0 = (int8)(xm_unpack_k4_raw(xm_load_k4_raw(tw_cur, lane), lane), \
                                   xm_unpack_k4_raw(xm_load_k4_raw(tw_cur + tw_step, lane), lane)); \
            XM_GRP32_DPAS_DISPATCH(kt, b0); \
        } \
    }

#define XM_GRP32_KLOOP_K3() \
    if (use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = (k_tiles * 3) >> 1; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            const int y0 = (kt >> 1) * 3; \
            if (kt + 8 < k_tiles) { \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, y0 + 12)); \
            } \
            const uint8 wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
                (long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0)); \
            const int8 b0 = xm_unpack_k3_pair_2d_s8(wa.s0, wa.s1, wa.s2, lane); \
            XM_GRP32_DPAS_DISPATCH(kt, b0); \
            const int8 b1 = xm_unpack_k3_pair_2d_s8(wa.s3, wa.s4, wa.s5, lane); \
            XM_GRP32_DPAS_DISPATCH(kt + 2, b1); \
            const uint4 wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1( \
                (long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0 + 8)); \
            const int8 b2 = xm_unpack_k3_pair_2d_s8(wa.s6, wa.s7, wb.s0, lane); \
            XM_GRP32_DPAS_DISPATCH(kt + 4, b2); \
            const int8 b3 = xm_unpack_k3_pair_2d_s8(wb.s1, wb.s2, wb.s3, lane); \
            XM_GRP32_DPAS_DISPATCH(kt + 6, b3); \
        } \
    } else { \
        const long tw_step = (long)n_tiles_n * 24L; \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 24L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 2) { \
            __global const uint *tw_cur = tw_p + (long)kt * tw_step; \
            const int8 b0 = (int8)(xm_unpack_k3_raw(xm_load_k3_raw(tw_cur, lane), lane), \
                                   xm_unpack_k3_raw(xm_load_k3_raw(tw_cur + tw_step, lane), lane)); \
            XM_GRP32_DPAS_DISPATCH(kt, b0); \
        } \
    }
#else
#define XM_GRP32_KLOOP_K4() \
    { \
        const long tw_step = (long)n_tiles_n * 32L; \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 32L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 2) { \
            __global const uint *tw_cur = tw_p + (long)kt * tw_step; \
            const int8 b0 = (int8)(xm_unpack_k4_raw(xm_load_k4_raw(tw_cur, lane), lane), \
                                   xm_unpack_k4_raw(xm_load_k4_raw(tw_cur + tw_step, lane), lane)); \
            XM_GRP32_DPAS_DISPATCH(kt, b0); \
        } \
    }
#define XM_GRP32_KLOOP_K3() \
    { \
        const long tw_step = (long)n_tiles_n * 24L; \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 24L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 2) { \
            __global const uint *tw_cur = tw_p + (long)kt * tw_step; \
            const int8 b0 = (int8)(xm_unpack_k3_raw(xm_load_k3_raw(tw_cur, lane), lane), \
                                   xm_unpack_k3_raw(xm_load_k3_raw(tw_cur + tw_step, lane), lane)); \
            XM_GRP32_DPAS_DISPATCH(kt, b0); \
        } \
    }
#endif

#define XM_DEFINE_GRP_XMX_M32(KNAME, KLOOP_MACRO) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const char                     *__restrict d_a8_0, \
    __global const float                    *__restrict d_sx_0, \
    __global const char                     *__restrict d_a8_1, \
    __global const float                    *__restrict d_sx_1, \
    __global ushort                         *__restrict d_out, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   proj_base, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[8][8][16] __attribute__((aligned(64))); \
    const int wg_x = (int)get_group_id(0); \
    const int t    = (int)get_group_id(1); \
    const int gz   = (int)get_group_id(2); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int pj   = proj_base + gz; \
    const int wg_n0 = wg_x << 7; \
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        if (pj == 2) { \
            const int col = wg_n0 + sg * 16 + lane; \
            if (col < N) { \
                for (int rr = 0; rr < nr; ++rr) { \
                    const int gm = row0 + rr; \
                    const long dr = (d_perm != 0) ? (long)d_perm[gm] : (long)gm; \
                    Y_out[dr * (long)N + (long)col] = (ushort)0; \
                } \
            } \
        } \
        return; \
    } \
    __global const char  *d_a8 = (gz == 0) ? d_a8_0 : d_a8_1; \
    __global const float *d_sx = (gz == 0) ? d_sx_0 : d_sx_1; \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const uint  p_off   = (pj == 0) ? meta.gate_off   : ((pj == 1) ? meta.up_off   : meta.down_off); \
    const uint  p_flags = (pj == 0) ? meta.gate_flags : ((pj == 1) ? meta.up_flags : meta.down_flags); \
    if ((p_flags & XF_MOE_FLAG_EXACT_FP16) != 0u) return; \
    const bool  use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float p_g     = (pj == 0) ? meta.gate_g     : ((pj == 1) ? meta.up_g     : meta.down_g); \
    const int   p_hout  = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u); \
    const float w_scale = XM_SW_3600_F32 * p_g; \
    const float k_h128  = w_scale * XM_INV_SQRT128; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off; \
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local); \
    const int n_tile    = (wg_n0 >> 4) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
    KLOOP_MACRO() \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + wg_n0), lane); \
    const float sv0 = (float)as_half(svr.s0), sv1 = (float)as_half(svr.s1); \
    const float sv2 = (float)as_half(svr.s2), sv3 = (float)as_half(svr.s3); \
    const float sv4 = (float)as_half(svr.s4), sv5 = (float)as_half(svr.s5); \
    const float sv6 = (float)as_half(svr.s6), sv7 = (float)as_half(svr.s7); \
    XM_GRP32_EPI8(c0,  0); \
    XM_GRP32_EPI8(c1,  8); \
    XM_GRP32_EPI8(c2, 16); \
    XM_GRP32_EPI8(c3, 24); \
}

XM_DEFINE_GRP_XMX_M32(xefitq_v4_moe_grp_xmx_m32_k4, XM_GRP32_KLOOP_K4)
XM_DEFINE_GRP_XMX_M32(xefitq_v4_moe_grp_xmx_m32_k3, XM_GRP32_KLOOP_K3)

// Phase B3 Crown: 128-GRF g128 grouped MoE XMX (k4, k3, generic B16 [12..96])
// Closes A8 per-row Bypass #2 at C=2..32 AND lifts the mixed-n16 / 4-bucket cliff!
inline float8 xm_grp_load_sx8(__global const float *sxg, const int off, const int nr) {
    if (off + 8 <= nr) return vload8(0, sxg + off);
    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (off + i < nr) s[i] = sxg[off + i];
    }
    return (float8)(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
}

#define XM_GRP32_G128_RESCALE(G_IDX) \
    do { \
        __global const float *_sxg = d_sx + (size_t)(G_IDX) * (size_t)P + (size_t)row0; \
        f0 = fma(convert_float8(c0), xm_grp_load_sx8(_sxg,  0, nr), f0); \
        if (nr >  8) f1 = fma(convert_float8(c1), xm_grp_load_sx8(_sxg,  8, nr), f1); \
        if (nr > 16) f2 = fma(convert_float8(c2), xm_grp_load_sx8(_sxg, 16, nr), f2); \
        if (nr > 24) f3 = fma(convert_float8(c3), xm_grp_load_sx8(_sxg, 24, nr), f3); \
    } while (0)

#define XM_GRP32_G128_EPI8(F_VEC, ROFF) \
    do { \
        if ((ROFF) < nr) { \
            if (p_hout == 2) { \
                const float8 _w = xm_fwht16_fast_f8((F_VEC), m1, m2, m4, m8); \
                XM_GRP32_SLM_W8(sg, _w); \
                barrier(CLK_LOCAL_MEM_FENCE); \
                const int _rl = (ROFF) + sg; \
                if (_rl < nr) { \
                    const float _s0 = slm_epi[0][sg][lane]; \
                    const float _s1 = slm_epi[1][sg][lane]; \
                    const float _s2 = slm_epi[2][sg][lane]; \
                    const float _s3 = slm_epi[3][sg][lane]; \
                    const float _s4 = slm_epi[4][sg][lane]; \
                    const float _s5 = slm_epi[5][sg][lane]; \
                    const float _s6 = slm_epi[6][sg][lane]; \
                    const float _s7 = slm_epi[7][sg][lane]; \
                    const float _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                    const float _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                    const float _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                    const float _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                    const ushort8 _ob = (ushort8)( \
                        xm_f32_to_bf16_hw((_b0 + _b4) * (k_h128 * sv0)), \
                        xm_f32_to_bf16_hw((_b1 + _b5) * (k_h128 * sv1)), \
                        xm_f32_to_bf16_hw((_b2 + _b6) * (k_h128 * sv2)), \
                        xm_f32_to_bf16_hw((_b3 + _b7) * (k_h128 * sv3)), \
                        xm_f32_to_bf16_hw((_b0 - _b4) * (k_h128 * sv4)), \
                        xm_f32_to_bf16_hw((_b1 - _b5) * (k_h128 * sv5)), \
                        xm_f32_to_bf16_hw((_b2 - _b6) * (k_h128 * sv6)), \
                        xm_f32_to_bf16_hw((_b3 - _b7) * (k_h128 * sv7))); \
                    const long _dr = (d_perm != 0) ? (long)d_perm[row0 + _rl] : (long)(row0 + _rl); \
                    xm_sg_store_us8(Y_out + _dr * (long)N + (long)wg_n0, _ob, lane); \
                } \
                if ((ROFF) + 8 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
            } else { \
                const float _ksc = (p_hout == 1) ? (w_scale * XM_INV_SQRT16) : w_scale; \
                const int _col = wg_n0 + sg * 16 + lane; \
                const float _sv = (float)svh_p[_col]; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _rl = (ROFF) + _e; \
                    if (_rl < nr) { \
                        const int _gm = row0 + _rl; \
                        const long _dr = (d_perm != 0) ? (long)d_perm[_gm] : (long)_gm; \
                        float _v = (F_VEC)[_e]; \
                        if (p_hout == 1) _v = xm_fwht16_lane(_v, lane); \
                        Y_out[_dr * (long)N + (long)_col] = xm_f32_to_bf16_hw(_v * (_ksc * _sv)); \
                    } \
                } \
            } \
        } \
    } while (0)

#if XM_GRP32_USE_2DW
#define XM_GRP32_G128_KLOOP_K4() \
    if (use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = k_tiles * 2; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            if (kt + 8 < k_tiles) { \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, (kt + 8) * 2)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, (kt + 8) * 2 + 8)); \
            } \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            const uint8 _wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2)); \
            const int8 b0 = (int8)(xm_unpack_k4_raw((uint2)(_wa.s0, _wa.s1), lane), xm_unpack_k4_raw((uint2)(_wa.s2, _wa.s3), lane)); \
            XM_GRP32_DPAS_DISPATCH(kt, b0); \
            const int8 b1 = (int8)(xm_unpack_k4_raw((uint2)(_wa.s4, _wa.s5), lane), xm_unpack_k4_raw((uint2)(_wa.s6, _wa.s7), lane)); \
            XM_GRP32_DPAS_DISPATCH(kt + 2, b1); \
            const uint8 _wb = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2 + 8)); \
            const int8 b2 = (int8)(xm_unpack_k4_raw((uint2)(_wb.s0, _wb.s1), lane), xm_unpack_k4_raw((uint2)(_wb.s2, _wb.s3), lane)); \
            XM_GRP32_DPAS_DISPATCH(kt + 4, b2); \
            const int8 b3 = (int8)(xm_unpack_k4_raw((uint2)(_wb.s4, _wb.s5), lane), xm_unpack_k4_raw((uint2)(_wb.s6, _wb.s7), lane)); \
            XM_GRP32_DPAS_DISPATCH(kt + 6, b3); \
            XM_GRP32_G128_RESCALE(kt >> 3); \
        } \
    } else { \
        const long tw_step = (long)n_tiles_n * 32L; \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 32L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int ks = 0; ks < 8; ks += 2) { \
                __global const uint *tw_cur = tw_p + (long)(kt + ks) * tw_step; \
                const int8 b0 = (int8)(xm_unpack_k4_raw(xm_load_k4_raw(tw_cur, lane), lane), \
                                       xm_unpack_k4_raw(xm_load_k4_raw(tw_cur + tw_step, lane), lane)); \
                XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
            } \
            XM_GRP32_G128_RESCALE(kt >> 3); \
        } \
    }

#define XM_GRP32_G128_KLOOP_K3() \
    if (use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = (k_tiles * 3) >> 1; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            const int y0 = (kt >> 1) * 3; \
            if (kt + 8 < k_tiles) { \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, y0 + 12)); \
            } \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            const uint8 wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0)); \
            const int8 b0 = xm_unpack_k3_pair_2d_s8(wa.s0, wa.s1, wa.s2, lane); \
            XM_GRP32_DPAS_DISPATCH(kt, b0); \
            const int8 b1 = xm_unpack_k3_pair_2d_s8(wa.s3, wa.s4, wa.s5, lane); \
            XM_GRP32_DPAS_DISPATCH(kt + 2, b1); \
            const uint4 wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0 + 8)); \
            const int8 b2 = xm_unpack_k3_pair_2d_s8(wa.s6, wa.s7, wb.s0, lane); \
            XM_GRP32_DPAS_DISPATCH(kt + 4, b2); \
            const int8 b3 = xm_unpack_k3_pair_2d_s8(wb.s1, wb.s2, wb.s3, lane); \
            XM_GRP32_DPAS_DISPATCH(kt + 6, b3); \
            XM_GRP32_G128_RESCALE(kt >> 3); \
        } \
    } else { \
        const long tw_step = (long)n_tiles_n * 24L; \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 24L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int ks = 0; ks < 8; ks += 2) { \
                __global const uint *tw_cur = tw_p + (long)(kt + ks) * tw_step; \
                const int8 b0 = (int8)(xm_unpack_k3_raw(xm_load_k3_raw(tw_cur, lane), lane), \
                                       xm_unpack_k3_raw(xm_load_k3_raw(tw_cur + tw_step, lane), lane)); \
                XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
            } \
            XM_GRP32_G128_RESCALE(kt >> 3); \
        } \
    }
#else
#define XM_GRP32_G128_KLOOP_K4() \
    { \
        const long tw_step = (long)n_tiles_n * 32L; \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 32L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int ks = 0; ks < 8; ks += 2) { \
                __global const uint *tw_cur = tw_p + (long)(kt + ks) * tw_step; \
                const int8 b0 = (int8)(xm_unpack_k4_raw(xm_load_k4_raw(tw_cur, lane), lane), \
                                       xm_unpack_k4_raw(xm_load_k4_raw(tw_cur + tw_step, lane), lane)); \
                XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
            } \
            XM_GRP32_G128_RESCALE(kt >> 3); \
        } \
    }
#define XM_GRP32_G128_KLOOP_K3() \
    { \
        const long tw_step = (long)n_tiles_n * 24L; \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 24L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int ks = 0; ks < 8; ks += 2) { \
                __global const uint *tw_cur = tw_p + (long)(kt + ks) * tw_step; \
                const int8 b0 = (int8)(xm_unpack_k3_raw(xm_load_k3_raw(tw_cur, lane), lane), \
                                       xm_unpack_k3_raw(xm_load_k3_raw(tw_cur + tw_step, lane), lane)); \
                XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
            } \
            XM_GRP32_G128_RESCALE(kt >> 3); \
        } \
    }
#endif

#define XM_GRP32_G128_KLOOP_K3P5() \
    { \
        const long tw_step = (long)n_tiles_n * 28L; \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 28L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int ks = 0; ks < 8; ks += 2) { \
                __global const uint *tw_cur = tw_p + (long)(kt + ks) * tw_step; \
                const int8 b0 = (int8)(xm_unpack_k3p5_vnni(tw_cur, lane), \
                                       xm_unpack_k3p5_vnni(tw_cur + tw_step, lane)); \
                XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
            } \
            XM_GRP32_G128_RESCALE(kt >> 3); \
        } \
    }

#define XM_GRP32_G128_KLOOP_K5() \
    { \
        const long tw_step = (long)n_tiles_n * 40L; \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * 40L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int ks = 0; ks < 8; ks += 2) { \
                __global const uint *tw_cur = tw_p + (long)(kt + ks) * tw_step; \
                const int8 b0 = (int8)(xm_unpack_k5_vnni(tw_cur, lane), \
                                       xm_unpack_k5_vnni(tw_cur + tw_step, lane)); \
                XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
            } \
            XM_GRP32_G128_RESCALE(kt >> 3); \
        } \
    }

#define XM_GRP32_G128_KLOOP_GENERIC() \
    { \
        const uint _n16   = (pj == 0) ? meta.gate_n16    : ((pj == 1) ? meta.up_n16    : meta.down_n16); \
        const uint _m16   = (pj == 0) ? meta.gate_mask16 : ((pj == 1) ? meta.up_mask16 : meta.down_mask16); \
        if (_n16 == 64u && _m16 == 0u) { \
            XM_GRP32_G128_KLOOP_K4() \
        } else if (_n16 == 48u && _m16 == 0u) { \
            XM_GRP32_G128_KLOOP_K3() \
        } else if (_n16 == 56u && _m16 == 0xAAAAu) { \
            XM_GRP32_G128_KLOOP_K3P5() \
        } else if (_n16 == 72u && _m16 == 0xAAAAu) { \
            const long _tw_step = (long)n_tiles_n * 36L; \
            __global const uint *_tw_p = (__global const uint *)w_base + (long)n_tile * 36L; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                __attribute__((opencl_unroll_hint(1))) \
                for (int ks = 0; ks < 8; ks += 2) { \
                    __global const uint *_twc = _tw_p + (long)(kt + ks) * _tw_step; \
                    const int8 b0 = (int8)(xm_unpack_k4p5_vnni(_twc, lane), \
                                           xm_unpack_k4p5_vnni(_twc + _tw_step, lane)); \
                    XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
                } \
                XM_GRP32_G128_RESCALE(kt >> 3); \
            } \
        } else if (_n16 == 80u && _m16 == 0u) { \
            XM_GRP32_G128_KLOOP_K5() \
        } else if (_n16 == 40u && _m16 == 0xAAAAu) { \
            const long _tw_step = (long)n_tiles_n * 20L; \
            __global const uint *_tw_p = (__global const uint *)w_base + (long)n_tile * 20L; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                __attribute__((opencl_unroll_hint(1))) \
                for (int ks = 0; ks < 8; ks += 2) { \
                    __global const uint *_twc = _tw_p + (long)(kt + ks) * _tw_step; \
                    const int8 b0 = (int8)(xm_unpack_k2p5_vnni(_twc, lane), \
                                           xm_unpack_k2p5_vnni(_twc + _tw_step, lane)); \
                    XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
                } \
                XM_GRP32_G128_RESCALE(kt >> 3); \
            } \
        } else if (_n16 == 32u && _m16 == 0u) { \
            const long _tw_step = (long)n_tiles_n * 16L; \
            __global const uint *_tw_p = (__global const uint *)w_base + (long)n_tile * 16L; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                __attribute__((opencl_unroll_hint(1))) \
                for (int ks = 0; ks < 8; ks += 2) { \
                    __global const uint *_twc = _tw_p + (long)(kt + ks) * _tw_step; \
                    const int8 b0 = (int8)(xm_unpack_k2_vnni(_twc, lane), \
                                           xm_unpack_k2_vnni(_twc + _tw_step, lane)); \
                    XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
                } \
                XM_GRP32_G128_RESCALE(kt >> 3); \
            } \
        } else if (_n16 == 24u && _m16 == 0xAAAAu) { \
            const long _tw_step = (long)n_tiles_n * 12L; \
            __global const uint *_tw_p = (__global const uint *)w_base + (long)n_tile * 12L; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                __attribute__((opencl_unroll_hint(1))) \
                for (int ks = 0; ks < 8; ks += 2) { \
                    __global const uint *_twc = _tw_p + (long)(kt + ks) * _tw_step; \
                    const int8 b0 = (int8)(xm_unpack_k1p5_vnni(_twc, lane), \
                                           xm_unpack_k1p5_vnni(_twc + _tw_step, lane)); \
                    XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
                } \
                XM_GRP32_G128_RESCALE(kt >> 3); \
            } \
        } else if (_n16 == 16u && _m16 == 0u) { \
            const long _tw_step = (long)n_tiles_n * 8L; \
            __global const uint *_tw_p = (__global const uint *)w_base + (long)n_tile * 8L; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                __attribute__((opencl_unroll_hint(1))) \
                for (int ks = 0; ks < 8; ks += 2) { \
                    __global const uint *_twc = _tw_p + (long)(kt + ks) * _tw_step; \
                    const int8 b0 = (int8)(xm_unpack_k1_vnni(_twc, lane), \
                                           xm_unpack_k1_vnni(_twc + _tw_step, lane)); \
                    XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
                } \
                XM_GRP32_G128_RESCALE(kt >> 3); \
            } \
        } else if ((_n16 & 1u) == 0u) { \
            const uint _end_b = (uint)lane * _n16; \
            const uint _sb    = (_end_b < 16u) ? (_n16 * 16u + _end_b - 16u) : (_end_b - 16u); \
            const uint _n32   = _n16 >> 1; \
            const uint _u0i   = _sb >> 5; \
            const uint _u1i   = xm_wrap_idx(_u0i + 1u, _n32); \
            const uint _u2i   = xm_wrap_idx(_u1i + 1u, _n32); \
            const uint _u3i   = xm_wrap_idx(_u2i + 1u, _n32); \
            const uint _u4i   = xm_wrap_idx(_u3i + 1u, _n32); \
            const uint _boff  = _sb & 31u; \
            const uint _rsh   = (32u - _boff) & 31u; \
            const uint _nz    = (uint)(-(int)(_boff != 0u)); \
            uint _sp0, _sp1, _sp2, _sp3, _lom; \
            xm_prep_even_shifts(_n16, _m16, &_sp0, &_sp1, &_sp2, &_sp3, &_lom); \
            const long _tw_step = (long)n_tiles_n * (long)_n32; \
            __global const uint *_tw_p = (__global const uint *)w_base + (long)n_tile * (long)_n32; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                __attribute__((opencl_unroll_hint(1))) \
                for (int ks = 0; ks < 8; ks += 2) { \
                    __global const uint *_twc = _tw_p + (long)(kt + ks) * _tw_step; \
                    const int8 b0 = (int8)( \
                        xm_unpack_even_fast_vnni(_twc,            _n16, _u0i, _u1i, _u2i, _u3i, _u4i, _boff, _rsh, _nz, _sp0, _sp1, _sp2, _sp3, _lom, lane), \
                        xm_unpack_even_fast_vnni(_twc + _tw_step, _n16, _u0i, _u1i, _u2i, _u3i, _u4i, _boff, _rsh, _nz, _sp0, _sp1, _sp2, _sp3, _lom, lane)); \
                    XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
                } \
                XM_GRP32_G128_RESCALE(kt >> 3); \
            } \
        } else { \
            const uint _ka    = _n16 >> 4; \
            const uint _end_b = (uint)lane * _n16; \
            const uint _sb    = (_end_b < 16u) ? (_n16 * 16u + _end_b - 16u) : (_end_b - 16u); \
            const uint _w0i   = _sb >> 4; \
            const uint _boff  = _sb & 15u; \
            const uint _rsh   = (32u - _boff) & 31u; \
            const uint _nz    = (uint)(-(int)(_boff != 0u)); \
            const long _tw_step = (long)n_tiles_n * (long)_n16; \
            __global const ushort *_tw_p = (__global const ushort *)w_base + (long)n_tile * (long)_n16; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                __attribute__((opencl_unroll_hint(1))) \
                for (int ks = 0; ks < 8; ks += 2) { \
                    __global const ushort *_twc = _tw_p + (long)(kt + ks) * _tw_step; \
                    const int8 b0 = (int8)( \
                        xm_unpack_generic_u16_vnni(_twc,            _n16, _w0i, _boff, _rsh, _nz, _ka, _m16, lane), \
                        xm_unpack_generic_u16_vnni(_twc + _tw_step, _n16, _w0i, _boff, _rsh, _nz, _ka, _m16, lane)); \
                    XM_GRP32_DPAS_DISPATCH(kt + ks, b0); \
                } \
                XM_GRP32_G128_RESCALE(kt >> 3); \
            } \
        } \
    }

#define XM_DEFINE_GRP_XMX_M32_G128(KNAME, KLOOP_MACRO) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const char                     *__restrict d_a8_0, \
    __global const float                    *__restrict d_sx_0, \
    __global const char                     *__restrict d_a8_1, \
    __global const float                    *__restrict d_sx_1, \
    __global ushort                         *__restrict d_out, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   proj_base, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[8][8][16] __attribute__((aligned(64))); \
    const int wg_x = (int)get_group_id(0); \
    const int t    = (int)get_group_id(1); \
    const int gz   = (int)get_group_id(2); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int pj   = proj_base + gz; \
    const int wg_n0 = wg_x << 7; \
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        if (pj == 2) { \
            const int col = wg_n0 + sg * 16 + lane; \
            if (col < N) { \
                for (int rr = 0; rr < nr; ++rr) { \
                    const int gm = row0 + rr; \
                    const long dr = (d_perm != 0) ? (long)d_perm[gm] : (long)gm; \
                    Y_out[dr * (long)N + (long)col] = (ushort)0; \
                } \
            } \
        } \
        return; \
    } \
    __global const char  *d_a8 = (gz == 0) ? d_a8_0 : d_a8_1; \
    __global const float *d_sx = (gz == 0) ? d_sx_0 : d_sx_1; \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const uint  p_off   = (pj == 0) ? meta.gate_off   : ((pj == 1) ? meta.up_off   : meta.down_off); \
    const uint  p_flags = (pj == 0) ? meta.gate_flags : ((pj == 1) ? meta.up_flags : meta.down_flags); \
    if ((p_flags & XF_MOE_FLAG_EXACT_FP16) != 0u) return; \
    const bool  use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float p_g     = (pj == 0) ? meta.gate_g     : ((pj == 1) ? meta.up_g     : meta.down_g); \
    const int   p_hout  = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u); \
    const float w_scale = XM_SW_3600_F32 * p_g; \
    const float k_h128  = w_scale * XM_INV_SQRT128; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off; \
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local); \
    const int n_tile    = (wg_n0 >> 4) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f); \
    KLOOP_MACRO() \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + wg_n0), lane); \
    const float sv0 = (float)as_half(svr.s0), sv1 = (float)as_half(svr.s1); \
    const float sv2 = (float)as_half(svr.s2), sv3 = (float)as_half(svr.s3); \
    const float sv4 = (float)as_half(svr.s4), sv5 = (float)as_half(svr.s5); \
    const float sv6 = (float)as_half(svr.s6), sv7 = (float)as_half(svr.s7); \
    XM_GRP32_G128_EPI8(f0,  0); \
    XM_GRP32_G128_EPI8(f1,  8); \
    XM_GRP32_G128_EPI8(f2, 16); \
    XM_GRP32_G128_EPI8(f3, 24); \
}

XM_DEFINE_GRP_XMX_M32_G128(xefitq_v4_moe_grp_xmx_m32_g128_k4,      XM_GRP32_G128_KLOOP_K4)
XM_DEFINE_GRP_XMX_M32_G128(xefitq_v4_moe_grp_xmx_m32_g128_k3,      XM_GRP32_G128_KLOOP_K3)
XM_DEFINE_GRP_XMX_M32_G128(xefitq_v4_moe_grp_xmx_m32_g128_k3p5,    XM_GRP32_G128_KLOOP_K3P5)
XM_DEFINE_GRP_XMX_M32_G128(xefitq_v4_moe_grp_xmx_m32_g128_k5,      XM_GRP32_G128_KLOOP_K5)
XM_DEFINE_GRP_XMX_M32_G128(xefitq_v4_moe_grp_xmx_m32_g128_generic, XM_GRP32_G128_KLOOP_GENERIC)

#undef XM_DEFINE_GRP_XMX_M32_G128
#undef XM_GRP32_G128_KLOOP_GENERIC
#undef XM_GRP32_G128_KLOOP_K5
#undef XM_GRP32_G128_KLOOP_K3P5
#undef XM_GRP32_G128_KLOOP_K3
#undef XM_GRP32_G128_KLOOP_K4
#undef XM_GRP32_G128_EPI8
#undef XM_GRP32_G128_RESCALE

#undef XM_DEFINE_GRP_XMX_M32
#undef XM_GRP32_KLOOP_K4
#undef XM_GRP32_KLOOP_K3
#undef XM_GRP32_EPI8
#undef XM_GRP32_DPAS_DISPATCH
#undef XM_GRP32_DPAS_8
#undef XM_GRP32_DPAS_16
#undef XM_GRP32_DPAS_32
#undef XM_GRP32_SLM_W8
#undef XM_GRP32_USE_2DW

// ===========================================================================
// Wave 10A: Zero-Sync Grouped Exact-FP16 Horner cubic02 XMX MoE Kernels (128-GRF, 0 B spill)
//   For KroQ v4 routed-expert projections with zeroslm_3600 = 0 (e.g. down_proj at >=4.5 bpw).
//   Compiles in BOTH xefitq_v4_moe_decode128 (128-GRF) and xefitq_v4_moe (256-GRF).
// ===========================================================================

inline uint xm_pair_f16_cubic02(const ushort s0, const ushort s1) {
    const uint b0 = xm_bsum_b16_6400(s0);
    const uint b1 = xm_bsum_b16_6400(s1);
    const half2 c_h  = (half2)(as_half((ushort)XM_C_H_BITS), as_half((ushort)XM_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)XM_D_H_BITS), as_half((ushort)XM_D_H_BITS));
    const half2 c0_h = (half2)(as_half((ushort)XM_CUBIC_C0_H_BITS), as_half((ushort)XM_CUBIC_C0_H_BITS));
    const half2 c1_h = (half2)(as_half((ushort)XM_CUBIC_C1_H_BITS), as_half((ushort)XM_CUBIC_C1_H_BITS));
    const half2 t    = fma(as_half2(b0 | (b1 << 16)), c_h, d_h);
    return as_uint(t * fma(c1_h, t * t, c0_h));
}

// Returns FP16 VNNI B-operand (16K x 16N, 8 packed half2 words per lane) in
// permuted column order: lane l holds column my_col = (l >> 1) | ((l & 1) << 3).
// Eliminates all rotl4 shuffles in K-loop; epilogue unpermutes via slm_epi[sg][r][my_col].
inline int8 xm_pairs_to_vnni_f16_perm(
    const uint c0_lo_x, const uint c0_lo_y,
    const uint c0_hi_x, const uint c0_hi_y,
    const uint c1_lo_x, const uint c1_lo_y,
    const uint c1_hi_x, const uint c1_hi_y,
    const int lane
) {
    const int odd = lane & 1;
    const uint r_lo_x = sub_group_shuffle_xor((odd == 0) ? c1_lo_x : c0_lo_x, 1);
    const uint r_lo_y = sub_group_shuffle_xor((odd == 0) ? c1_lo_y : c0_lo_y, 1);
    const uint r_hi_x = sub_group_shuffle_xor((odd == 0) ? c1_hi_x : c0_hi_x, 1);
    const uint r_hi_y = sub_group_shuffle_xor((odd == 0) ? c1_hi_y : c0_hi_y, 1);
    return (int8)(
        as_int((odd == 0) ? c0_lo_x : r_lo_x),
        as_int((odd == 0) ? c0_lo_y : r_lo_y),
        as_int((odd == 0) ? r_lo_x  : c1_lo_x),
        as_int((odd == 0) ? r_lo_y  : c1_lo_y),
        as_int((odd == 0) ? c0_hi_x : r_hi_x),
        as_int((odd == 0) ? c0_hi_y : r_hi_y),
        as_int((odd == 0) ? r_hi_x  : c1_hi_x),
        as_int((odd == 0) ? r_hi_y  : c1_hi_y)
    );
}

inline int8 xm_unpack_k4_w2d_f16_nat(const uint2 raw, const int lane) {
    const int  ch   = lane >> 3;
    const uint px   = sub_group_shuffle_xor(raw.x, 8u);
    const uint py   = sub_group_shuffle_xor(raw.y, 8u);
    const uint ry_o = (ch == 0) ? py : raw.y;
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev_ry = select(sub_group_shuffle_up(ry_o, 1u), sub_group_broadcast(raw.y, 15u), (lane & 7) == 0);
#else
    const uint prev_ry = intel_sub_group_shuffle_up(ry_o, ry_o, 1u);
#endif
    const ushort2 hx = as_ushort2(raw.x), hy = as_ushort2(raw.y);
    const ushort2 hpx = as_ushort2(px),   hpy = as_ushort2(py);
    const ushort2 hpr = as_ushort2(prev_ry);
    const uint v0_e = as_uint((ushort2)((ch == 0) ? hx.s0  : hpx.s1, (ch == 0) ? hpr.s1 : hpx.s0));
    const uint v1_e = as_uint((ushort2)((ch == 0) ? hy.s0  : hpy.s1, (ch == 0) ? hx.s1  : hpy.s0));
    const uint v0_o = as_uint((ushort2)((ch == 0) ? hpx.s0 : hx.s1,  (ch == 0) ? hy.s1  : hx.s0));
    const uint v1_o = as_uint((ushort2)((ch == 0) ? hpy.s0 : hy.s1,  (ch == 0) ? hpx.s1 : hy.s0));
    return (int8)(
        as_int(xm_pair_f16_cubic02((ushort)(v0_e >> 12), (ushort)(v0_e >> 8))),
        as_int(xm_pair_f16_cubic02((ushort)(v1_e >> 12), (ushort)(v1_e >> 8))),
        as_int(xm_pair_f16_cubic02((ushort)(v0_o >> 12), (ushort)(v0_o >> 8))),
        as_int(xm_pair_f16_cubic02((ushort)(v1_o >> 12), (ushort)(v1_o >> 8))),
        as_int(xm_pair_f16_cubic02((ushort)(v0_e >>  4), (ushort)(v0_e >> 0))),
        as_int(xm_pair_f16_cubic02((ushort)(v1_e >>  4), (ushort)(v1_e >> 0))),
        as_int(xm_pair_f16_cubic02((ushort)(v0_o >>  4), (ushort)(v0_o >> 0))),
        as_int(xm_pair_f16_cubic02((ushort)(v1_o >>  4), (ushort)(v1_o >> 0)))
    );
}

inline int8 xm_unpack_k3_t012_f16_nat(const uint t0, const uint t1, const uint t2, const int lane) {
    const int  ch   = lane >> 3;
    const uint u2_o = t2 >> 16;
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev_e = select(sub_group_shuffle_up(u2_o, 1u), sub_group_broadcast(u2_o, 7u), (lane & 7) == 0);
#else
    const uint prev_e = intel_sub_group_shuffle_up(u2_o, u2_o, 1u);
#endif
    const uint u0_e = t0 & 0xFFFFu, u1_e = t0 >> 16;
    const uint u2_e = t1 & 0xFFFFu, u0_o = t1 >> 16;
    const uint u1_o = t2 & 0xFFFFu;
    const uint hi_e = (prev_e << 16) | u0_e;
    const uint lo_e = (u1_e << 16) | u2_e;
    const uint a_e  = (ch == 0) ? hi_e : ((hi_e << 12) | (lo_e >> 20));
    const uint b_e  = (ch == 0) ? ((hi_e << 20) | (lo_e >> 12)) : lo_e;
    const uint hi_o = (u2_e << 16) | u0_o;
    const uint lo_o = (u1_o << 16) | u2_o;
    const uint a_o  = (ch == 0) ? hi_o : ((hi_o << 12) | (lo_o >> 20));
    const uint b_o  = (ch == 0) ? ((hi_o << 20) | (lo_o >> 12)) : lo_o;
    return (int8)(
        as_int(xm_pair_f16_cubic02((ushort)(a_e >> 13), (ushort)(a_e >> 10))),
        as_int(xm_pair_f16_cubic02((ushort)(b_e >>  9), (ushort)(b_e >>  6))),
        as_int(xm_pair_f16_cubic02((ushort)(a_o >> 13), (ushort)(a_o >> 10))),
        as_int(xm_pair_f16_cubic02((ushort)(b_o >>  9), (ushort)(b_o >>  6))),
        as_int(xm_pair_f16_cubic02((ushort)(a_e >>  7), (ushort)(a_e >>  4))),
        as_int(xm_pair_f16_cubic02((ushort)(b_e >>  3), (ushort)(b_e >>  0))),
        as_int(xm_pair_f16_cubic02((ushort)(a_o >>  7), (ushort)(a_o >>  4))),
        as_int(xm_pair_f16_cubic02((ushort)(b_o >>  3), (ushort)(b_o >>  0)))
    );
}

inline int8 xm_unpack_k4_f16_perm(__global const uint *__restrict tw32, const int lane) {
    const uint2 w01 = vload2((size_t)lane, tw32);
    const uint w0   = rotate(w01.x, 16u);
    const uint w1   = rotate(w01.y, 16u);
    const uint prev = xm_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane);
    const uint m0   = (prev << 16) | (w0 >> 16);
    const uint m1   = (w0   << 16) | (w1 >> 16);
    return xm_pairs_to_vnni_f16_perm(
        xm_pair_f16_cubic02((ushort)(m0 >> 12), (ushort)(m0 >>  8)),
        xm_pair_f16_cubic02((ushort)(m1 >> 12), (ushort)(m1 >>  8)),
        xm_pair_f16_cubic02((ushort)(m0 >>  4), (ushort)(m0)),
        xm_pair_f16_cubic02((ushort)(m1 >>  4), (ushort)(m1)),
        xm_pair_f16_cubic02((ushort)(w0 >> 12), (ushort)(w0 >>  8)),
        xm_pair_f16_cubic02((ushort)(w1 >> 12), (ushort)(w1 >>  8)),
        xm_pair_f16_cubic02((ushort)(w0 >>  4), (ushort)(w0)),
        xm_pair_f16_cubic02((ushort)(w1 >>  4), (ushort)(w1)),
        lane
    );
}

inline int8 xm_unpack_k3_f16_perm(__global const uint *__restrict tw32, const int lane) {
    const int odd = lane & 1;
    const int p3  = (lane >> 1) * 3;
    const uint w0 = tw32[p3 + odd];
    const uint w1 = tw32[p3 + odd + 1];
    const uint u0 = (odd != 0) ? (w0 >> 16)     : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu) : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)     : (w1 & 0xFFFFu);
    const uint up = xm_shfl_prev_u32(u2, sub_group_broadcast(u2, 15u), lane);
    const uint hi  = (up << 16) | u0;
    const uint mid = (u0 << 16) | u1;
    const uint lo  = (u1 << 16) | u2;
    return xm_pairs_to_vnni_f16_perm(
        xm_pair_f16_cubic02((ushort)(hi  >> 13), (ushort)(hi  >> 10)),
        xm_pair_f16_cubic02((ushort)(mid >>  5), (ushort)(mid >>  2)),
        xm_pair_f16_cubic02((ushort)(hi  >>  7), (ushort)(hi  >>  4)),
        xm_pair_f16_cubic02((ushort)(lo  >> 15), (ushort)(lo  >> 12)),
        xm_pair_f16_cubic02((ushort)(hi  >>  1), (ushort)(mid >> 14)),
        xm_pair_f16_cubic02((ushort)(lo  >>  9), (ushort)(lo  >>  6)),
        xm_pair_f16_cubic02((ushort)(mid >> 11), (ushort)(mid >>  8)),
        xm_pair_f16_cubic02((ushort)(lo  >>  3), (ushort)(lo)),
        lane
    );
}

inline int8 xm_unpack_k3p5_f16_perm(__global const uint *__restrict tw32, const int lane) {
    const uint sb = (uint)lane * 56u;
    const uint u0 = sb >> 5;
    const uint u1 = u0 + 1u;
    const uint u2 = select(u1 + 1u, 0u, u1 + 1u == 28u);
    const uint boff = sb & 31u;
    const uint rsh  = (32u - boff) & 31u;
    const uint nz   = (uint)(-(int)(boff != 0u));
    const uint a0 = rotate(tw32[u0], 16u);
    const uint a1 = rotate(tw32[u1], 16u);
    const uint a2 = rotate(tw32[u2], 16u);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = xm_shfl_prev_u32(v1 >> 8, sub_group_broadcast(v1 >> 8, 15u), lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16);
    const uint m1 = (v0 << 16) | (v1 >> 16);
    return xm_pairs_to_vnni_f16_perm(
        xm_pair_f16_cubic02((ushort)(m0 >> 13), (ushort)(m0 >>  9)),
        xm_pair_f16_cubic02((ushort)(v0 >>  1), (ushort)(m1 >> 13)),
        xm_pair_f16_cubic02((ushort)(m0 >>  6), (ushort)(m0 >>  2)),
        xm_pair_f16_cubic02((ushort)(m1 >> 10), (ushort)(m1 >>  6)),
        xm_pair_f16_cubic02((ushort)(v0 >> 15), (ushort)(v0 >> 11)),
        xm_pair_f16_cubic02((ushort)(m1 >>  3), (ushort)(v1 >> 15)),
        xm_pair_f16_cubic02((ushort)(v0 >>  8), (ushort)(v0 >>  4)),
        xm_pair_f16_cubic02((ushort)(v1 >> 12), (ushort)(v1 >>  8)),
        lane
    );
}

inline int8 xm_unpack_k4p5_f16_perm(__global const uint *__restrict tw32, const int lane) {
    const uint sb = (uint)lane * 72u;
    const uint u0 = sb >> 5;
    const uint u1 = u0 + 1u;
    const uint u2 = u0 + 2u;
    const uint boff = sb & 31u;
    const uint rsh  = (32u - boff) & 31u;
    const uint nz   = (uint)(-(int)(boff != 0u));
    const uint a0 = rotate(tw32[u0], 16u);
    const uint a1 = rotate(tw32[u1], 16u);
    const uint a2 = rotate(tw32[u2], 16u);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint v2 = a2 << boff;
    const uint m2 = (v1 << 16) | (v2 >> 16);
    const uint prev16 = xm_shfl_prev_u32(m2 >> 8, sub_group_broadcast(m2 >> 8, 15u), lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16);
    const uint m1 = (v0 << 16) | (v1 >> 16);
    return xm_pairs_to_vnni_f16_perm(
        xm_pair_f16_cubic02((ushort)(m0 >> 12), (ushort)(m0 >>  7)),
        xm_pair_f16_cubic02((ushort)(m1 >>  8), (ushort)(m1 >>  3)),
        xm_pair_f16_cubic02((ushort)(m0 >>  3), (ushort)(v0 >> 14)),
        xm_pair_f16_cubic02((ushort)(v1 >> 15), (ushort)(v1 >> 10)),
        xm_pair_f16_cubic02((ushort)(v0 >> 10), (ushort)(v0 >>  5)),
        xm_pair_f16_cubic02((ushort)(v1 >>  6), (ushort)(v1 >>  1)),
        xm_pair_f16_cubic02((ushort)(v0 >>  1), (ushort)(m1 >> 12)),
        xm_pair_f16_cubic02((ushort)(m2 >> 13), (ushort)(m2 >>  8)),
        lane
    );
}

inline int8 xm_unpack_k5_f16_perm(__global const uint *__restrict tw32, const int lane) {
    const int  odd = lane & 1;
    const uint p5  = (uint)((lane >> 1) * 5 + (odd << 1));
    const uint w0  = tw32[p5];
    const uint w1  = tw32[p5 + 1u];
    const uint w2  = tw32[p5 + 2u];
    const uint u0 = (odd != 0) ? (w0 >> 16)     : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu) : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)     : (w1 & 0xFFFFu);
    const uint u3 = (odd != 0) ? (w2 & 0xFFFFu) : (w1 >> 16);
    const uint u4 = (odd != 0) ? (w2 >> 16)     : (w2 & 0xFFFFu);
    const uint up = xm_shfl_prev_u32(u4, sub_group_broadcast(u4, 15u), lane);
    const uint m0 = (up << 16) | u0;
    const uint v0 = (u0 << 16) | u1;
    const uint m1 = (u1 << 16) | u2;
    const uint v1 = (u2 << 16) | u3;
    const uint m2 = (u3 << 16) | u4;
    return xm_pairs_to_vnni_f16_perm(
        xm_pair_f16_cubic02((ushort)(m0 >> 11), (ushort)(m0 >>  6)),
        xm_pair_f16_cubic02((ushort)(m1 >>  3), (ushort)(v1 >> 14)),
        xm_pair_f16_cubic02((ushort)(m0 >>  1), (ushort)(v0 >> 12)),
        xm_pair_f16_cubic02((ushort)(v1 >>  9), (ushort)(v1 >>  4)),
        xm_pair_f16_cubic02((ushort)(v0 >>  7), (ushort)(v0 >>  2)),
        xm_pair_f16_cubic02((ushort)(m2 >> 15), (ushort)(m2 >> 10)),
        xm_pair_f16_cubic02((ushort)(m1 >> 13), (ushort)(m1 >>  8)),
        xm_pair_f16_cubic02((ushort)(m2 >>  5), (ushort)(m2)),
        lane
    );
}

inline int8 xm_unpack_even_fast_f16_perm(
    __global const uint *__restrict tw32,
    const uint n16,
    const uint u0_i, const uint u1_i, const uint u2_i, const uint u3_i, const uint u4_i,
    const uint boff, const uint rsh, const uint nz_m,
    const uint sh_p0, const uint sh_p1, const uint sh_p2, const uint sh_p3, const uint lo_m,
    const int lane
) {
    const uint a0 = rotate(tw32[u0_i], 16u);
    const uint a1 = rotate(tw32[u1_i], 16u);
    const uint a2 = rotate(tw32[u2_i], 16u);
    const uint a3 = (n16 > 48u) ? rotate(tw32[u3_i], 16u) : 0u;
    const uint a4 = (n16 > 80u) ? rotate(tw32[u4_i], 16u) : 0u;
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz_m);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz_m);
    const uint d2 = (n16 > 48u) ? ((a2 << boff) | ((a3 >> rsh) & nz_m)) : 0u;
    const uint d3 = (n16 > 80u) ? ((a3 << boff) | ((a4 >> rsh) & nz_m)) : 0u;
    const ulong w_lo = ((ulong)d0 << 32) | (ulong)d1;
    const ulong w_hi = (n16 > 80u)
        ? (((ulong)(d1 & 0xFFFFu) << 48) | ((ulong)d2 << 16) | (ulong)(d3 >> 16))
        : (((ulong)d1 << 32) | (ulong)d2);
    const ushort s0  = (ushort)(w_lo >> ((sh_p0 >>  0) & 0x3Fu));
    const ushort s1  = (ushort)(w_lo >> ((sh_p0 >>  8) & 0x3Fu));
    const ushort s2  = (ushort)(w_lo >> ((sh_p0 >> 16) & 0x3Fu));
    const ushort s3  = (ushort)(w_lo >> ((sh_p0 >> 24) & 0x3Fu));
    const ushort s4  = (ushort)(w_lo >> ((sh_p1 >>  0) & 0x3Fu));
    const ushort s5  = (ushort)(w_lo >> ((sh_p1 >>  8) & 0x3Fu));
    const ushort s6  = (ushort)(w_lo >> ((sh_p1 >> 16) & 0x3Fu));
    const ushort s7  = (ushort)(w_lo >> ((sh_p1 >> 24) & 0x3Fu));
    const ushort s8  = (ushort)((((lo_m >>  8u) & 1u) ? w_lo : w_hi) >> ((sh_p2 >>  0) & 0x3Fu));
    const ushort s9  = (ushort)((((lo_m >>  9u) & 1u) ? w_lo : w_hi) >> ((sh_p2 >>  8) & 0x3Fu));
    const ushort s10 = (ushort)((((lo_m >> 10u) & 1u) ? w_lo : w_hi) >> ((sh_p2 >> 16) & 0x3Fu));
    const ushort s11 = (ushort)((((lo_m >> 11u) & 1u) ? w_lo : w_hi) >> ((sh_p2 >> 24) & 0x3Fu));
    const ushort s12 = (ushort)((((lo_m >> 12u) & 1u) ? w_lo : w_hi) >> ((sh_p3 >>  0) & 0x3Fu));
    const ushort s13 = (ushort)((((lo_m >> 13u) & 1u) ? w_lo : w_hi) >> ((sh_p3 >>  8) & 0x3Fu));
    const ushort s14 = (ushort)((((lo_m >> 14u) & 1u) ? w_lo : w_hi) >> ((sh_p3 >> 16) & 0x3Fu));
    const ushort s15 = (ushort)((((lo_m >> 15u) & 1u) ? w_lo : w_hi) >> ((sh_p3 >> 24) & 0x3Fu));
    return xm_pairs_to_vnni_f16_perm(
        xm_pair_f16_cubic02(s0,  s1),  xm_pair_f16_cubic02(s8,  s9),
        xm_pair_f16_cubic02(s2,  s3),  xm_pair_f16_cubic02(s10, s11),
        xm_pair_f16_cubic02(s4,  s5),  xm_pair_f16_cubic02(s12, s13),
        xm_pair_f16_cubic02(s6,  s7),  xm_pair_f16_cubic02(s14, s15),
        lane
    );
}

inline int8 xm_unpack_generic_u16_f16_perm(
    __global const ushort *__restrict tw,
    const uint n16,
    const uint w0_i, const uint boff16, const uint rsh16, const uint nz16,
    const uint ka, const uint m16, const int lane
) {
    const uint w1_i = xm_wrap_idx(w0_i + 1u, n16);
    const uint w2_i = xm_wrap_idx(w1_i + 1u, n16);
    const uint w3_i = xm_wrap_idx(w2_i + 1u, n16);
    const uint w4_i = xm_wrap_idx(w3_i + 1u, n16);
    const uint w5_i = xm_wrap_idx(w4_i + 1u, n16);
    const uint w6_i = xm_wrap_idx(w5_i + 1u, n16);
    const uint a0 = ((uint)tw[w0_i] << 16) | (uint)tw[w1_i];
    const uint a1 = ((uint)tw[w2_i] << 16) | (uint)tw[w3_i];
    const uint a2 = ((uint)tw[w4_i] << 16) | (uint)tw[w5_i];
    const uint a3 = ((uint)tw[w6_i] << 16);
    uint hi = (a0 << boff16) | ((a1 >> rsh16) & nz16);
    uint mi = (a1 << boff16) | ((a2 >> rsh16) & nz16);
    uint lo = (a2 << boff16) | ((a3 >> rsh16) & nz16);
    uint ex = 0u;
    if (n16 > 80u) {
        const uint w7_i = xm_wrap_idx(w6_i + 1u, n16);
        const uint a4 = ((uint)tw[w6_i] << 16) | (uint)tw[w7_i];
        lo = (a2 << boff16) | ((a4 >> rsh16) & nz16);
        ex = a4 << boff16;
    }
    ushort s[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        const uint _k = ka + ((m16 >> j) & 1u);
        if (_k != 0u) {
            const uint _r = 32u - _k;
            hi = (hi << _k) | (mi >> _r);
            mi = (mi << _k) | (lo >> _r);
            lo = (lo << _k) | (ex >> _r);
            ex = ex << _k;
        }
        s[j] = (ushort)(hi >> 16);
    }
    return xm_pairs_to_vnni_f16_perm(
        xm_pair_f16_cubic02(s[0], s[1]), xm_pair_f16_cubic02(s[8],  s[9]),
        xm_pair_f16_cubic02(s[2], s[3]), xm_pair_f16_cubic02(s[10], s[11]),
        xm_pair_f16_cubic02(s[4], s[5]), xm_pair_f16_cubic02(s[12], s[13]),
        xm_pair_f16_cubic02(s[6], s[7]), xm_pair_f16_cubic02(s[14], s[15]),
        lane
    );
}

// Exact-FP16 Kernel A: Bucketed Gather + Suh + Hadamard -> FP16 [P, K]
//   Grid: (P, 1, 1), Local: (128, 1, 1) (8 SGs of SIMD16) [128-GRF, 0 B spill]
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_bucket_rot_f16(
    __global const ushort                   *__restrict d_x_bf16,
    __global const int                      *__restrict d_perm,
    __global const int                      *__restrict d_topk_ids,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global half                           *__restrict d_h16,
    const uint suh_stride,
    const int  K,
    const int  top_k,
    const int  pj,
    const int  filter_exact_only,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    const int r    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int p    = d_perm[r];
    __global ushort *op = (__global ushort *)(d_h16 + (size_t)r * (size_t)K);
    const int n128 = K >> 7;
    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        const ushort8 z = (ushort8)(0u);
        for (int blk = sg; blk < n128; blk += 8) xm_sg_store_us8(op + (blk << 7), z, lane);
        return;
    }
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint p_flags = (pj == 0) ? meta.gate_flags : meta.up_flags;
    if (filter_exact_only != 0 && (p_flags & XF_MOE_FLAG_EXACT_FP16) == 0u) return;
    const int  p_hin   = (int)((p_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int  p_usuh  = (int)((p_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int  tok_idx = (top_k > 0) ? (p / top_k) : 0;
    __global const ushort *xp    = d_x_bf16 + (size_t)tok_idx * (size_t)K;
    __global const ushort *suh_p = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(pj * K);
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 xr = xm_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (p_usuh != 0) ? xm_sg_load_us8(suh_p + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = xm_bf16_to_f32(xr[j]) * xm_suh_decode(sr[j], p_usuh);
        xm_rot_vec8(v, p_hin, lane);
        const half8 hv = (half8)(
            (half)v[0], (half)v[1], (half)v[2], (half)v[3],
            (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
        xm_sg_store_us8(op + k0, as_ushort8(hv), lane);
    }
}

// Exact-FP16 Kernel A2: 1-Launch Fused Gate+Up Input Suh + Hadamard -> FP16 [P, K] x 2
//   Reads d_x_bf16 once per pair and rotates Gate & Up in one launch (saves 40 launches/step!).
//   Grid: (P, 1, 1), Local: (128, 1, 1) (8 SGs of SIMD16) [128-GRF, 0 B spill]
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_bucket_rot_f16_gu(
    __global const ushort                   *__restrict d_x_bf16,
    __global const int                      *__restrict d_perm,
    __global const int                      *__restrict d_topk_ids,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global half                           *__restrict d_h16_g,
    __global half                           *__restrict d_h16_u,
    const uint suh_stride,
    const int  K,
    const int  top_k,
    const int  filter_exact_only,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    const int r    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int p    = d_perm[r];
    __global ushort *op_g = (__global ushort *)(d_h16_g + (size_t)r * (size_t)K);
    __global ushort *op_u = (__global ushort *)(d_h16_u + (size_t)r * (size_t)K);
    const int n128 = K >> 7;
    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        const ushort8 z = (ushort8)(0u);
        for (int blk = sg; blk < n128; blk += 8) {
            xm_sg_store_us8(op_g + (blk << 7), z, lane);
            xm_sg_store_us8(op_u + (blk << 7), z, lane);
        }
        return;
    }
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const bool do_g = (filter_exact_only == 0) || ((meta.gate_flags & XF_MOE_FLAG_EXACT_FP16) != 0u);
    const bool do_u = (filter_exact_only == 0) || ((meta.up_flags   & XF_MOE_FLAG_EXACT_FP16) != 0u);
    if (!do_g && !do_u) return;
    const int g_hin  = (int)((meta.gate_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int g_usuh = (int)((meta.gate_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int u_hin  = (int)((meta.up_flags   >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int u_usuh = (int)((meta.up_flags   >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int tok_idx = (top_k > 0) ? (p / top_k) : 0;
    __global const ushort *xp    = d_x_bf16 + (size_t)tok_idx * (size_t)K;
    __global const ushort *suh_g = d_suh_all + (size_t)slot_e * (size_t)suh_stride;
    __global const ushort *suh_u = suh_g + (size_t)K;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 xr = xm_sg_load_us8(xp + k0, lane);
        if (do_g) {
            const ushort8 sr = (g_usuh != 0) ? xm_sg_load_us8(suh_g + k0, lane) : (ushort8)(0x3F80u);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = xm_bf16_to_f32(xr[j]) * xm_suh_decode(sr[j], g_usuh);
            xm_rot_vec8(v, g_hin, lane);
            const half8 hv = (half8)(
                (half)v[0], (half)v[1], (half)v[2], (half)v[3],
                (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
            xm_sg_store_us8(op_g + k0, as_ushort8(hv), lane);
        }
        if (do_u) {
            const ushort8 sr = (u_usuh != 0) ? xm_sg_load_us8(suh_u + k0, lane) : (ushort8)(0x3F80u);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = xm_bf16_to_f32(xr[j]) * xm_suh_decode(sr[j], u_usuh);
            xm_rot_vec8(v, u_hin, lane);
            const half8 hv = (half8)(
                (half)v[0], (half)v[1], (half)v[2], (half)v[3],
                (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
            xm_sg_store_us8(op_u + k0, as_ushort8(hv), lane);
        }
    }
}

// Exact-FP16 Kernel B: Bucketed SiLU(gate)*up + Down-Suh + Hadamard -> FP16 [P, I_local]
//   Grid: (P, 1, 1), Local: (128, 1, 1) (8 SGs of SIMD16) [128-GRF, 0 B spill]
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_bucket_silu_rot_f16(
    __global const ushort                   *__restrict d_gate,
    __global const ushort                   *__restrict d_up,
    __global const int                      *__restrict d_perm,
    __global const int                      *__restrict d_topk_ids,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global half                           *__restrict d_h16,
    const uint suh_stride,
    const int  H,
    const int  I_local,
    const int  filter_exact_only,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size
) {
    const int r    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int p    = d_perm[r];
    __global ushort *op = (__global ushort *)(d_h16 + (size_t)r * (size_t)I_local);
    const int n128 = I_local >> 7;
    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        const ushort8 z = (ushort8)(0u);
        for (int blk = sg; blk < n128; blk += 8) xm_sg_store_us8(op + (blk << 7), z, lane);
        return;
    }
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    if (filter_exact_only != 0 && (meta.down_flags & XF_MOE_FLAG_EXACT_FP16) == 0u) return;
    const int d_hin  = (int)((meta.down_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    __global const ushort *gp    = d_gate + (size_t)r * (size_t)I_local;
    __global const ushort *up    = d_up   + (size_t)r * (size_t)I_local;
    __global const ushort *suh_d = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * H);
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk << 7;
        const ushort8 gr = xm_sg_load_us8(gp + k0, lane);
        const ushort8 ur = xm_sg_load_us8(up + k0, lane);
        const ushort8 sr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gf = xm_bf16_to_f32(gr[j]);
            const float uf = xm_bf16_to_f32(ur[j]);
            const float act = xm_bf16_to_f32(xm_f32_to_bf16_hw((gf / (1.0f + exp(-gf))) * uf));
            v[j] = act * xm_suh_decode(sr[j], d_usuh);
        }
        xm_rot_vec8(v, d_hin, lane);
        const half8 hv = (half8)(
            (half)v[0], (half)v[1], (half)v[2], (half)v[3],
            (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
        xm_sg_store_us8(op + k0, as_ushort8(hv), lane);
    }
}

#ifdef XEFITQ_PORTABLE_CPU
inline float8 xm_cpu_dpas_f16_col(__global const half *A_f16, const int P, const int K,
                                  const int m0, const int k0, const int8 b_vec, float8 acc) {
    const uint bw[8] = {
        as_uint(b_vec.s0), as_uint(b_vec.s1), as_uint(b_vec.s2), as_uint(b_vec.s3),
        as_uint(b_vec.s4), as_uint(b_vec.s5), as_uint(b_vec.s6), as_uint(b_vec.s7)
    };
    float r[8] = { acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7 };
    for (int mi = 0; mi < 8; ++mi) {
        const int gm = m0 + mi;
        if (gm < P) {
            float s = r[mi];
            __global const half *ap = A_f16 + (long)gm * K + k0;
            for (int d = 0; d < 8; ++d) {
                const half2 h2 = as_half2(bw[d]);
                s = fma((float)ap[2 * d + 0], (float)h2.x, s);
                s = fma((float)ap[2 * d + 1], (float)h2.y, s);
            }
            r[mi] = s;
        }
    }
    return (float8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}
#define XM_F16_GRP32_DPAS(KT, BV) \
    do { \
        f0 = xm_cpu_dpas_f16_col(d_h16, P, K, row0 +  0, (KT) << 4, (BV), f0); \
        if (nr >  8) f1 = xm_cpu_dpas_f16_col(d_h16, P, K, row0 +  8, (KT) << 4, (BV), f1); \
        if (nr > 16) f2 = xm_cpu_dpas_f16_col(d_h16, P, K, row0 + 16, (KT) << 4, (BV), f2); \
        if (nr > 24) f3 = xm_cpu_dpas_f16_col(d_h16, P, K, row0 + 24, (KT) << 4, (BV), f3); \
    } while (0)
#else
#define XM_F16_GRP32_DPAS(KT, BV) \
    do { \
        if (nr <= 8) { \
            ushort _a0[8]; \
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)d_h16, K * 2, P, K * 2, (int2)((KT) << 4, row0), _a0); \
            f0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[0])), (BV), f0); \
        } else if (nr <= 16) { \
            ushort _a0[16]; \
            intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)d_h16, K * 2, P, K * 2, (int2)((KT) << 4, row0), _a0); \
            f0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[0])), (BV), f0); \
            f1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[8])), (BV), f1); \
        } else { \
            ushort _a0[32]; \
            intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_h16, K * 2, P, K * 2, (int2)((KT) << 4, row0), _a0); \
            f0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[0])),  (BV), f0); \
            f1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[8])),  (BV), f1); \
            f2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[16])), (BV), f2); \
            if (nr > 24) f3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[24])), (BV), f3); \
        } \
    } while (0)
#endif

// Exact-FP16 Kernel C: Zero-Sync Grouped Exact-FP16 Horner cubic02 XMX (TILE_M=32, 128-GRF, 0 B spill)
//   Grid: (ceil(N/128), max_tiles, proj_cnt), Local: (128, 1, 1) (8 SGs = 128 cols)
//   Handles ALL B16 KroQ v4 bitrates n16 in [12..96] (specialized 48, 56, 64, 72, 80 + fast even + odd)
//   with ZERO 0x3600 LUT clipping, ZERO host sync, and full L0 Graph replay safety.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_grp_xmx_f16_m32_generic(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_tiles,
    __global const int                      *__restrict d_ntiles,
    __global const int                      *__restrict d_perm,
    __global const half                     *__restrict d_h16_0,
    __global const half                     *__restrict d_h16_1,
    __global ushort                         *__restrict d_out,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   P,
    const int   K,
    const int   N,
    const int   I_local,
    const int   proj_base,
    const int   filter_exact_only,
    const int   row_splits,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_epi[8][8][16] __attribute__((aligned(64)));
    const int wg_x   = (int)get_group_id(0);
    const int t      = (int)get_group_id(1);
    const int raw_z  = (int)get_group_id(2);
    const int rs     = (row_splits > 1) ? row_splits : 1;
    const int gz     = raw_z / rs;
    const int r_blk  = (raw_z % rs) << 5;
    if (t >= d_ntiles[0]) return;
    const int e        = d_tiles[3 * t + 0];
    const int row0_tot = d_tiles[3 * t + 1];
    const int nr_tot   = d_tiles[3 * t + 2];
    if (r_blk >= nr_tot) return;
    const int row0 = row0_tot + r_blk;
    const int nr   = (nr_tot - r_blk < 32) ? (nr_tot - r_blk) : 32;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int pj   = proj_base + gz;
    const int wg_n0 = wg_x << 7;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (pj == 2) {
            const int col = wg_n0 + sg * 16 + lane;
            if (col < N) {
                for (int rr = 0; rr < nr; ++rr) {
                    const int gm = row0 + rr;
                    const long dr = (d_perm != 0) ? (long)d_perm[gm] : (long)gm;
                    Y_out[dr * (long)N + (long)col] = (ushort)0;
                }
            }
        }
        return;
    }
    __global const half *d_h16 = (gz == 0) ? d_h16_0 : d_h16_1;
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint  p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint  p_n16   = (pj == 0) ? meta.gate_n16    : ((pj == 1) ? meta.up_n16    : meta.down_n16);
    const uint  p_m16   = (pj == 0) ? meta.gate_mask16 : ((pj == 1) ? meta.up_mask16 : meta.down_mask16);
    const uint  p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    if (filter_exact_only != 0 && (p_flags & XF_MOE_FLAG_EXACT_FP16) == 0u) return;
    const bool  use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u;
    const float p_g     = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g);
    const int   p_hout  = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const float k_h128  = p_g * XM_INV_SQRT128;
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off;
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local);
    const int n_tile    = (wg_n0 >> 4) + sg;
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);
    bool is_nat_col = false;
#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
    if (use_w2d && p_n16 == 64u && p_m16 == 0u && ((k_tiles & 3) == 0)) {
        is_nat_col = true;
        const int w_wb   = N * 4;
        const int w_rows = k_tiles * 2;
        const int w_x0   = n_tile * 16;
        __attribute__((opencl_unroll_hint(1)))
        for (int kt = 0; kt < k_tiles; kt += 4) {
            const uint8 w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(
                (long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2));
            XM_F16_GRP32_DPAS(kt + 0, xm_unpack_k4_w2d_f16_nat((uint2)(w.s0, w.s1), lane));
            XM_F16_GRP32_DPAS(kt + 1, xm_unpack_k4_w2d_f16_nat((uint2)(w.s2, w.s3), lane));
            XM_F16_GRP32_DPAS(kt + 2, xm_unpack_k4_w2d_f16_nat((uint2)(w.s4, w.s5), lane));
            XM_F16_GRP32_DPAS(kt + 3, xm_unpack_k4_w2d_f16_nat((uint2)(w.s6, w.s7), lane));
        }
    } else if (use_w2d && p_n16 == 48u && p_m16 == 0u && ((k_tiles & 7) == 0)) {
        is_nat_col = true;
        const int w_wb   = N * 4;
        const int w_rows = (k_tiles * 3) >> 1;
        const int w_x0   = n_tile * 16;
        const int ch     = lane >> 3;
        #define XM_F16_K3_PAIR(W0, W1, W2, KT0) do { \
            const uint _p0 = sub_group_shuffle_xor((W0), 8u); \
            const uint _p1 = sub_group_shuffle_xor((W1), 8u); \
            const uint _p2 = sub_group_shuffle_xor((W2), 8u); \
            XM_F16_GRP32_DPAS((KT0) + 0, xm_unpack_k3_t012_f16_nat((ch == 0) ? (W0) : _p0, (ch == 0) ? (W1) : _p1, (ch == 0) ? _p0 : (W0), lane)); \
            XM_F16_GRP32_DPAS((KT0) + 1, xm_unpack_k3_t012_f16_nat((ch == 0) ? (W2) : _p2, (ch == 0) ? _p1 : (W1), (ch == 0) ? _p2 : (W2), lane)); \
        } while (0)
        __attribute__((opencl_unroll_hint(1)))
        for (int kt = 0; kt < k_tiles; kt += 8) {
            const int y0 = (kt >> 1) * 3;
            const uint8 wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(
                (long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0));
            const uint4 wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1(
                (long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0 + 8));
            XM_F16_K3_PAIR(wa.s0, wa.s1, wa.s2, kt + 0);
            XM_F16_K3_PAIR(wa.s3, wa.s4, wa.s5, kt + 2);
            XM_F16_K3_PAIR(wa.s6, wa.s7, wb.s0, kt + 4);
            XM_F16_K3_PAIR(wb.s1, wb.s2, wb.s3, kt + 6);
        }
        #undef XM_F16_K3_PAIR
    } else
#endif
    {
        // Subgroup-uniform dispatch mode (0 divergence across all 128 threads in WG).
        int mode = 6;
        if (p_n16 == 64u && p_m16 == 0u)          mode = 0;
        else if (p_n16 == 48u && p_m16 == 0u)     mode = 1;
        else if (p_n16 == 56u && p_m16 == 0xAAAAu) mode = 2;
        else if (p_n16 == 72u && p_m16 == 0xAAAAu) mode = 3;
        else if (p_n16 == 80u && p_m16 == 0u)     mode = 4;
        else if ((p_n16 & 1u) == 0u)              mode = 5;

        uint u0i = 0u, u1i = 0u, u2i = 0u, u3i = 0u, u4i = 0u;
        uint boff = 0u, rsh = 0u, nz = 0u, ka = p_n16 >> 4;
        uint sp0 = 0u, sp1 = 0u, sp2 = 0u, sp3 = 0u, lom = 0u;
        if (mode == 5) {
            const uint end_b = (uint)lane * p_n16;
            const uint sb    = (end_b < 16u) ? (p_n16 * 16u + end_b - 16u) : (end_b - 16u);
            const uint n32   = p_n16 >> 1;
            u0i  = sb >> 5;
            u1i  = xm_wrap_idx(u0i + 1u, n32);
            u2i  = xm_wrap_idx(u1i + 1u, n32);
            u3i  = xm_wrap_idx(u2i + 1u, n32);
            u4i  = xm_wrap_idx(u3i + 1u, n32);
            boff = sb & 31u;
            rsh  = (32u - boff) & 31u;
            nz   = (uint)(-(int)(boff != 0u));
            xm_prep_even_shifts(p_n16, p_m16, &sp0, &sp1, &sp2, &sp3, &lom);
        } else if (mode == 6) {
            const uint end_b = (uint)lane * p_n16;
            const uint sb    = (end_b < 16u) ? (p_n16 * 16u + end_b - 16u) : (end_b - 16u);
            u0i  = sb >> 4;
            boff = sb & 15u;
            rsh  = (32u - boff) & 31u;
            nz   = (uint)(-(int)(boff != 0u));
        }
        const uint tile_u32 = p_n16 >> 1;
        const long step_u32 = (long)n_tiles_n * (long)tile_u32;
        const long step_u16 = (long)n_tiles_n * (long)p_n16;
        __global const uint   *tw32_p = (__global const uint   *)w_base + (long)n_tile * (long)tile_u32;
        __global const ushort *tw16_p = (__global const ushort *)w_base + (long)n_tile * (long)p_n16;
        __attribute__((opencl_unroll_hint(1)))
        for (int kt = 0; kt < k_tiles; ++kt) {
            int8 bv;
            if (mode == 0)      bv = xm_unpack_k4_f16_perm(tw32_p + (long)kt * step_u32, lane);
            else if (mode == 1) bv = xm_unpack_k3_f16_perm(tw32_p + (long)kt * step_u32, lane);
            else if (mode == 2) bv = xm_unpack_k3p5_f16_perm(tw32_p + (long)kt * step_u32, lane);
            else if (mode == 3) bv = xm_unpack_k4p5_f16_perm(tw32_p + (long)kt * step_u32, lane);
            else if (mode == 4) bv = xm_unpack_k5_f16_perm(tw32_p + (long)kt * step_u32, lane);
            else if (mode == 5) bv = xm_unpack_even_fast_f16_perm(tw32_p + (long)kt * step_u32, p_n16,
                                         u0i, u1i, u2i, u3i, u4i, boff, rsh, nz, sp0, sp1, sp2, sp3, lom, lane);
            else                bv = xm_unpack_generic_u16_f16_perm(tw16_p + (long)kt * step_u16, p_n16,
                                         u0i, boff, rsh, nz, ka, p_m16, lane);
            XM_F16_GRP32_DPAS(kt, bv);
        }
    }

    const int my_col = is_nat_col ? lane : ((lane >> 1) | ((lane & 1) << 3));
    const uint m1 = (lane & 1) ? 0x80000000u : 0u;
    const uint m2 = (lane & 2) ? 0x80000000u : 0u;
    const uint m4 = (lane & 4) ? 0x80000000u : 0u;
    const uint m8 = (lane & 8) ? 0x80000000u : 0u;
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + wg_n0), lane);
    const float sv0 = (float)as_half(svr.s0), sv1 = (float)as_half(svr.s1);
    const float sv2 = (float)as_half(svr.s2), sv3 = (float)as_half(svr.s3);
    const float sv4 = (float)as_half(svr.s4), sv5 = (float)as_half(svr.s5);
    const float sv6 = (float)as_half(svr.s6), sv7 = (float)as_half(svr.s7);

    #define XM_F16_GRP32_EPI8(F_VEC, ROFF) \
        do { \
            if ((ROFF) < nr) { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) slm_epi[sg][_e][my_col] = (F_VEC)[_e]; \
                sub_group_barrier(CLK_LOCAL_MEM_FENCE); \
                const float8 _nat = (float8)( \
                    slm_epi[sg][0][lane], slm_epi[sg][1][lane], slm_epi[sg][2][lane], slm_epi[sg][3][lane], \
                    slm_epi[sg][4][lane], slm_epi[sg][5][lane], slm_epi[sg][6][lane], slm_epi[sg][7][lane]); \
                if (p_hout == 2) { \
                    const float8 _w = xm_fwht16_fast_f8(_nat, m1, m2, m4, m8); \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) slm_epi[sg][_e][lane] = _w[_e]; \
                    barrier(CLK_LOCAL_MEM_FENCE); \
                    const int _rl = (ROFF) + sg; \
                    if (_rl < nr) { \
                        const float _s0 = slm_epi[0][sg][lane], _s1 = slm_epi[1][sg][lane]; \
                        const float _s2 = slm_epi[2][sg][lane], _s3 = slm_epi[3][sg][lane]; \
                        const float _s4 = slm_epi[4][sg][lane], _s5 = slm_epi[5][sg][lane]; \
                        const float _s6 = slm_epi[6][sg][lane], _s7 = slm_epi[7][sg][lane]; \
                        const float _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                        const float _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                        const float _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                        const float _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                        const ushort8 _ob = (ushort8)( \
                            xm_f32_to_bf16_hw((_b0 + _b4) * (k_h128 * sv0)), \
                            xm_f32_to_bf16_hw((_b1 + _b5) * (k_h128 * sv1)), \
                            xm_f32_to_bf16_hw((_b2 + _b6) * (k_h128 * sv2)), \
                            xm_f32_to_bf16_hw((_b3 + _b7) * (k_h128 * sv3)), \
                            xm_f32_to_bf16_hw((_b0 - _b4) * (k_h128 * sv4)), \
                            xm_f32_to_bf16_hw((_b1 - _b5) * (k_h128 * sv5)), \
                            xm_f32_to_bf16_hw((_b2 - _b6) * (k_h128 * sv6)), \
                            xm_f32_to_bf16_hw((_b3 - _b7) * (k_h128 * sv7))); \
                        const long _dr = (d_perm != 0) ? (long)d_perm[row0 + _rl] : (long)(row0 + _rl); \
                        xm_sg_store_us8(Y_out + _dr * (long)N + (long)wg_n0, _ob, lane); \
                    } \
                    if ((ROFF) + 8 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
                } else { \
                    const float _ksc = (p_hout == 1) ? (p_g * XM_INV_SQRT16) : p_g; \
                    const int _col = wg_n0 + sg * 16 + lane; \
                    const float _sv = (_col < N) ? (float)svh_p[_col] : 0.0f; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const int _rl = (ROFF) + _e; \
                        if (_rl < nr && _col < N) { \
                            const int _gm = row0 + _rl; \
                            const long _dr = (d_perm != 0) ? (long)d_perm[_gm] : (long)_gm; \
                            float _v = _nat[_e]; \
                            if (p_hout == 1) _v = xm_fwht16_lane(_v, lane); \
                            Y_out[_dr * (long)N + (long)_col] = xm_f32_to_bf16_hw(_v * (_ksc * _sv)); \
                        } \
                    } \
                    if ((ROFF) + 8 < nr) sub_group_barrier(CLK_LOCAL_MEM_FENCE); \
                } \
            } \
        } while (0)

    XM_F16_GRP32_EPI8(f0,  0);
    XM_F16_GRP32_EPI8(f1,  8);
    XM_F16_GRP32_EPI8(f2, 16);
    XM_F16_GRP32_EPI8(f3, 24);
    #undef XM_F16_GRP32_EPI8
}
#undef XM_F16_GRP32_DPAS

// ===========================================================================
// Wave 7 Strike 2: 128-GRF Fused KroQ ActQ Prologues + Atomic MoE Finish
//   All 6 kernels compile in BOTH xefitq_v4_moe_decode128 (128-GRF) and xefitq_v4_moe.
// ===========================================================================

inline uchar8 xm_quant_f8_to_u8(const float8 v, const float inv_s, const bool ok) {
    return (uchar8)(
        (uchar)(as_uint(fma(ok ? v.s0 : 0.0f, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s1 : 0.0f, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s2 : 0.0f, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s3 : 0.0f, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s4 : 0.0f, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s5 : 0.0f, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s6 : 0.0f, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s7 : 0.0f, inv_s, XM_FP32_MAGIC_BIAS)) & 0xFFu));
}

inline float xm_max_abs_f8(const float8 v) {
    return fmax(fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3))),
                fmax(fmax(fabs(v.s4), fabs(v.s5)), fmax(fabs(v.s6), fabs(v.s7))));
}

// 1) Atomic MoE Finish: out[m, h] = bf16(fma(sh_gate[m], sh_out[m, h], acc_f32[m, h]))
//    AND zeroes acc_f32[m, h] in-place so the next layer needs zero memset launch!
//    Grid: (M, 1, 1), Local: (256, 1, 1) [16 SGs, 128 cols/SG -> single-pass for H == 2048].
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_atomic_finish_sh_bf16(
    __global float        *__restrict d_acc_f32, // [M, H] FP32 (zeroed in-place!)
    __global const ushort *__restrict d_sh_out,  // [M, H] BF16
    __global const float  *__restrict d_sh_gate, // [M] FP32 (already sigmoid-applied by router!)
    __global ushort       *__restrict d_out,     // [M, H] BF16
    const int M,
    const int H
) {
    const int m    = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = H >> 7;
    const float sgate = d_sh_gate[m];
    const size_t row_off = (size_t)m * (size_t)H;
    for (int blk = sg; blk < n128; blk += 16) {
        const size_t idx = row_off + (size_t)(blk << 7);
        const float8 acc = xm_sg_load_f8(d_acc_f32 + idx, lane);
        xm_sg_zero_f8(d_acc_f32 + idx, lane);
        const ushort8 sh = xm_sg_load_us8(d_sh_out + idx, lane);
        const ushort8 ob = (ushort8)(
            xm_f32_to_bf16_hw(fma(sgate, xm_bf16_to_f32(sh.s0), acc.s0)),
            xm_f32_to_bf16_hw(fma(sgate, xm_bf16_to_f32(sh.s1), acc.s1)),
            xm_f32_to_bf16_hw(fma(sgate, xm_bf16_to_f32(sh.s2), acc.s2)),
            xm_f32_to_bf16_hw(fma(sgate, xm_bf16_to_f32(sh.s3), acc.s3)),
            xm_f32_to_bf16_hw(fma(sgate, xm_bf16_to_f32(sh.s4), acc.s4)),
            xm_f32_to_bf16_hw(fma(sgate, xm_bf16_to_f32(sh.s5), acc.s5)),
            xm_f32_to_bf16_hw(fma(sgate, xm_bf16_to_f32(sh.s6), acc.s6)),
            xm_f32_to_bf16_hw(fma(sgate, xm_bf16_to_f32(sh.s7), acc.s7)));
        xm_sg_store_us8(d_out + idx, ob, lane);
    }
}

// 2) 100%-Active Local=64 Fused SiLU(gate)*up + Suh + FWHT128 + INT8 ActQ (shared expert down K=512!)
//    Grid: (M, 1, 1), Local: (64, 1, 1) [4 SGs = 100% active on K=512, 128-GRF, 0 B spill].
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
__kernel void xefitq_v4_moe_silu_mul_actq_s8(
    __global const ushort *__restrict d_gate, // [M, row_stride] BF16
    __global const ushort *__restrict d_up,   // [M, row_stride] BF16
    __global const ushort *__restrict d_suh,  // [K] BF16/FP16 (optional)
    __global char         *__restrict d_a8,   // [M, K] INT8
    __global float        *__restrict d_sx,   // [M] FP32
    const int M,
    const int K,
    const int row_stride,
    const int use_suh,
    const int use_h128
) {
    __local float slm_max[4];
    const int m    = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    XM_FWHT_INIT();
    __global const ushort *gp = d_gate + (size_t)m * (size_t)row_stride;
    __global const ushort *up = d_up   + (size_t)m * (size_t)row_stride;
    __global char         *op = d_a8   + (size_t)m * (size_t)K;

    float8 vc[2];
    float lmax = 0.0f;
    #define XM_SMA_BLK(BLK_IDX, DST_V) do { \
        const int _k0 = (BLK_IDX) << 7; \
        const ushort8 _gr = xm_sg_load_us8(gp + _k0, lane); \
        const ushort8 _ur = xm_sg_load_us8(up + _k0, lane); \
        const ushort8 _sr = (use_suh != 0) ? xm_sg_load_us8(d_suh + _k0, lane) : (ushort8)(0x3F80u); \
        float _vv[8]; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) { \
            const float _gf = xm_bf16_to_f32(_gr[_j]); \
            const float _uf = xm_bf16_to_f32(_ur[_j]); \
            const float _sg = _gf * native_recip(1.0f + native_exp(-_gf)); \
            const float _af = xm_bf16_to_f32(xm_f32_to_bf16_hw(_sg * _uf)); \
            _vv[_j] = _af; \
        } \
        float8 _f8 = xm_mul_suh_f8((float8)(_vv[0], _vv[1], _vv[2], _vv[3], _vv[4], _vv[5], _vv[6], _vv[7]), _sr, use_suh); \
        (DST_V) = (use_h128 != 0) ? XM_FWHT128_SCALED(_f8) : _f8; \
    } while (0)

    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int blk = sg + (c << 2);
        if (blk < n128) {
            XM_SMA_BLK(blk, vc[c]);
            lmax = fmax(lmax, xm_max_abs_f8(vc[c]));
        }
    }
    for (int blk = sg + 8; blk < n128; blk += 4) {
        float8 vt;
        XM_SMA_BLK(blk, vt);
        lmax = fmax(lmax, xm_max_abs_f8(vt));
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) slm_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax = fmax(fmax(slm_max[0], slm_max[1]), fmax(slm_max[2], slm_max[3]));
    const bool ok = isfinite(rmax) && (rmax > 1e-12f);
    const float sc = ok ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float is = ok ? (127.0f / rmax) : 0.0f;
    if (sg == 0 && lane == 0) d_sx[m] = sc;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int blk = sg + (c << 2);
        if (blk < n128) {
            xm_sg_store_uc8((__global uchar *)(op + (blk << 7)), xm_quant_f8_to_u8(vc[c], is, ok), lane);
        }
    }
    for (int blk = sg + 8; blk < n128; blk += 4) {
        float8 vt;
        XM_SMA_BLK(blk, vt);
        xm_sg_store_uc8((__global uchar *)(op + (blk << 7)), xm_quant_f8_to_u8(vt, is, ok), lane);
    }
    #undef XM_SMA_BLK
}

// 3) Fused GDN Gated RMSNorm + Sigmoid Gate + KroQ Suh + FWHT128 + INT8 ActQ
//    Bit-exact to qwen4_gdn_norm_sigmoid_gate_bf16 -> xefitq_v4_prefill_had128_actq_s8!
//    Enables L2-hot WY pipeline slicing in launch_gdn_wy_l2_pipe (zero d_gdn_y_ DRAM + 30 fewer launches!).
//    Grid: (M, 1, 1), Local: (256, 1, 1) [16 SGs, single-pass for Hv <= 32, 128-GRF, 0 B spill].
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_gdn_norm_sig_actq_s8(
    __global const ushort *__restrict d_o_in,   // [M, Hv*128] BF16
    __global const ushort *__restrict d_z_in,   // [M, z_stride] BF16
    __global const ushort *__restrict d_norm_w, // [128] BF16 (plain w)
    __global const ushort *__restrict d_suh,    // [Hv*128] BF16/FP16 (optional)
    __global char         *__restrict d_a8,     // [M, Hv*128] INT8
    __global float        *__restrict d_sx,     // [M] FP32
    const int   z_offset,
    const int   z_stride,
    const int   Hv,
    const int   M,
    const float eps,
    const int   use_suh,
    const int   use_h128
) {
    __local float slm_max[16];
    const int m    = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    XM_FWHT_INIT();

    const ushort8 nw_raw = xm_sg_load_us8(d_norm_w, lane);
    const size_t o_row = (size_t)m * (size_t)(Hv * 128);
    const size_t z_row = (size_t)m * (size_t)z_stride + (size_t)z_offset;

    #define XM_GDN_ACTQ_BLK(HV_IDX, DST_V) do { \
        const size_t _off = (size_t)(HV_IDX) << 7; \
        const ushort8 _ob = xm_sg_load_us8(d_o_in + o_row + _off, lane); \
        const ushort8 _zb = xm_sg_load_us8(d_z_in + z_row + _off, lane); \
        const ushort8 _sr = (use_suh != 0) ? xm_sg_load_us8(d_suh + _off, lane) : (ushort8)(0x3F80u); \
        const float8 _ov = (float8)( \
            xm_bf16_to_f32(_ob.s0), xm_bf16_to_f32(_ob.s1), xm_bf16_to_f32(_ob.s2), xm_bf16_to_f32(_ob.s3), \
            xm_bf16_to_f32(_ob.s4), xm_bf16_to_f32(_ob.s5), xm_bf16_to_f32(_ob.s6), xm_bf16_to_f32(_ob.s7)); \
        const float _sq = fma(_ov.s0, _ov.s0, fma(_ov.s1, _ov.s1, fma(_ov.s2, _ov.s2, fma(_ov.s3, _ov.s3, \
                          fma(_ov.s4, _ov.s4, fma(_ov.s5, _ov.s5, fma(_ov.s6, _ov.s6, _ov.s7 * _ov.s7))))))); \
        const float _inv_r = rsqrt(sub_group_reduce_add(_sq) * (1.0f / 128.0f) + eps); \
        float _vv[8]; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) { \
            const float _xn = xm_bf16_to_f32(xm_f32_to_bf16_hw(_ov[_j] * _inv_r)); \
            const float _nw = xm_bf16_to_f32(nw_raw[_j]); \
            const float _gt = 1.0f / (1.0f + exp(-xm_bf16_to_f32(_zb[_j]))); \
            _vv[_j] = xm_bf16_to_f32(xm_f32_to_bf16_hw((_xn * _nw) * _gt)); \
        } \
        const float8 _f8 = xm_mul_suh_f8((float8)(_vv[0], _vv[1], _vv[2], _vv[3], _vv[4], _vv[5], _vv[6], _vv[7]), _sr, use_suh); \
        (DST_V) = (use_h128 != 0) ? XM_FWHT128_SCALED(_f8) : _f8; \
    } while (0)

    float8 vc[2];
    float lmax = 0.0f;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int hv = sg + (c << 4);
        if (hv < Hv) {
            XM_GDN_ACTQ_BLK(hv, vc[c]);
            lmax = fmax(lmax, xm_max_abs_f8(vc[c]));
        }
    }
    for (int hv = sg + 32; hv < Hv; hv += 16) {
        float8 vt;
        XM_GDN_ACTQ_BLK(hv, vt);
        lmax = fmax(lmax, xm_max_abs_f8(vt));
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) slm_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax = sub_group_reduce_max(slm_max[lane]);
    const bool ok = isfinite(rmax) && (rmax > 1e-12f);
    const float sc = ok ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float is = ok ? (127.0f / rmax) : 0.0f;
    if (sg == 0 && lane == 0) d_sx[m] = sc;
    __global uchar *op = (__global uchar *)(d_a8 + o_row);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int hv = sg + (c << 4);
        if (hv < Hv) {
            xm_sg_store_uc8(op + ((size_t)hv << 7), xm_quant_f8_to_u8(vc[c], is, ok), lane);
        }
    }
    for (int hv = sg + 32; hv < Hv; hv += 16) {
        float8 vt;
        XM_GDN_ACTQ_BLK(hv, vt);
        xm_sg_store_uc8(op + ((size_t)hv << 7), xm_quant_f8_to_u8(vt, is, ok), lane);
    }
    #undef XM_GDN_ACTQ_BLK
}

// 4) Fused Attention Sigmoid Gate + KroQ Suh + FWHT128 + INT8 ActQ (o_proj 10x!)
//    Bit-exact to qwen3_attn_gate_mul_bf16 -> xefitq_v4_prefill_had128_actq_s8!
//    Grid: (M, 1, 1), Local: (256, 1, 1) [16 SGs, single-pass for K <= 4096, 128-GRF, 0 B spill].
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_attn_gate_mul_actq_s8(
    __global const ushort *__restrict d_attn_out, // [M, K] BF16
    __global const ushort *__restrict d_gate,     // [M, K] BF16
    __global const ushort *__restrict d_suh,      // [K] BF16/FP16 (optional)
    __global char         *__restrict d_a8,       // [M, K] INT8
    __global float        *__restrict d_sx,       // [M] FP32
    const int M,
    const int K,
    const int use_suh,
    const int use_h128
) {
    __local float slm_max[16];
    const int m    = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    XM_FWHT_INIT();
    const size_t row = (size_t)m * (size_t)K;

    #define XM_AGM_ACTQ_BLK(BLK_IDX, DST_V) do { \
        const size_t _off = (size_t)(BLK_IDX) << 7; \
        const ushort8 _av = xm_sg_load_us8(d_attn_out + row + _off, lane); \
        const ushort8 _gv = xm_sg_load_us8(d_gate     + row + _off, lane); \
        const ushort8 _sr = (use_suh != 0) ? xm_sg_load_us8(d_suh + _off, lane) : (ushort8)(0x3F80u); \
        float _vv[8]; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) { \
            const float _a = xm_bf16_to_f32(_av[_j]); \
            const float _g = xm_bf16_to_f32(_gv[_j]); \
            const float _s = 1.0f / (1.0f + exp(-_g)); \
            _vv[_j] = xm_bf16_to_f32(xm_f32_to_bf16_hw(_a * _s)); \
        } \
        const float8 _f8 = xm_mul_suh_f8((float8)(_vv[0], _vv[1], _vv[2], _vv[3], _vv[4], _vv[5], _vv[6], _vv[7]), _sr, use_suh); \
        (DST_V) = (use_h128 != 0) ? XM_FWHT128_SCALED(_f8) : _f8; \
    } while (0)

    float8 vc[2];
    float lmax = 0.0f;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int blk = sg + (c << 4);
        if (blk < n128) {
            XM_AGM_ACTQ_BLK(blk, vc[c]);
            lmax = fmax(lmax, xm_max_abs_f8(vc[c]));
        }
    }
    for (int blk = sg + 32; blk < n128; blk += 16) {
        float8 vt;
        XM_AGM_ACTQ_BLK(blk, vt);
        lmax = fmax(lmax, xm_max_abs_f8(vt));
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) slm_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax = sub_group_reduce_max(slm_max[lane]);
    const bool ok = isfinite(rmax) && (rmax > 1e-12f);
    const float sc = ok ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float is = ok ? (127.0f / rmax) : 0.0f;
    if (sg == 0 && lane == 0) d_sx[m] = sc;
    __global uchar *op = (__global uchar *)(d_a8 + row);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int blk = sg + (c << 4);
        if (blk < n128) {
            xm_sg_store_uc8(op + ((size_t)blk << 7), xm_quant_f8_to_u8(vc[c], is, ok), lane);
        }
    }
    for (int blk = sg + 32; blk < n128; blk += 16) {
        float8 vt;
        XM_AGM_ACTQ_BLK(blk, vt);
        xm_sg_store_uc8(op + ((size_t)blk << 7), xm_quant_f8_to_u8(vt, is, ok), lane);
    }
    #undef XM_AGM_ACTQ_BLK
}

// 5) Fused Pair KroQ Suh + FWHT128 + INT8 ActQ (sh_gate_up 40x, gdn_qkvz 30x, K <= 2048 single-pass!)
//    Reads x[m] ONCE for 2 projections with disjoint suh_0, suh_1 -> halves x DRAM reads & launches!
//    Grid: (M, 1, 1), Local: (256, 1, 1) [16 SGs, 128-GRF, 0 B spill].
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_actq_pair_s8(
    __global const ushort *__restrict d_x,     // [M, K] BF16
    __global const ushort *__restrict d_suh0,  // [K] BF16/FP16
    __global const ushort *__restrict d_suh1,  // [K] BF16/FP16
    __global char         *__restrict d_a8_0,  // [M, K] INT8
    __global float        *__restrict d_sx_0,  // [M] FP32
    __global char         *__restrict d_a8_1,  // [M, K] INT8
    __global float        *__restrict d_sx_1,  // [M] FP32
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1,
    const int use_h128
) {
    __local float slm_m0[16];
    __local float slm_m1[16];
    const int m    = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    XM_FWHT_INIT();
    const size_t row = (size_t)m * (size_t)K;

    float8 v0 = (float8)(0.0f), v1 = (float8)(0.0f);
    float lm0 = 0.0f, lm1 = 0.0f;
    if (sg < n128) {
        const size_t off = (size_t)sg << 7;
        const ushort8 xr = xm_sg_load_us8(d_x + row + off, lane);
        const float8 xf = (float8)(
            xm_bf16_to_f32(xr.s0), xm_bf16_to_f32(xr.s1), xm_bf16_to_f32(xr.s2), xm_bf16_to_f32(xr.s3),
            xm_bf16_to_f32(xr.s4), xm_bf16_to_f32(xr.s5), xm_bf16_to_f32(xr.s6), xm_bf16_to_f32(xr.s7));
        const ushort8 s0 = (use_suh0 != 0) ? xm_sg_load_us8(d_suh0 + off, lane) : (ushort8)(0x3F80u);
        const ushort8 s1 = (use_suh1 != 0) ? xm_sg_load_us8(d_suh1 + off, lane) : (ushort8)(0x3F80u);
        const float8 f0 = xm_mul_suh_f8(xf, s0, use_suh0);
        const float8 f1 = xm_mul_suh_f8(xf, s1, use_suh1);
        v0 = (use_h128 != 0) ? XM_FWHT128_SCALED(f0) : f0;
        v1 = (use_h128 != 0) ? XM_FWHT128_SCALED(f1) : f1;
        lm0 = xm_max_abs_f8(v0);
        lm1 = xm_max_abs_f8(v1);
    }
    for (int blk = sg + 16; blk < n128; blk += 16) {
        const size_t off = (size_t)blk << 7;
        const ushort8 xr = xm_sg_load_us8(d_x + row + off, lane);
        const float8 xf = (float8)(
            xm_bf16_to_f32(xr.s0), xm_bf16_to_f32(xr.s1), xm_bf16_to_f32(xr.s2), xm_bf16_to_f32(xr.s3),
            xm_bf16_to_f32(xr.s4), xm_bf16_to_f32(xr.s5), xm_bf16_to_f32(xr.s6), xm_bf16_to_f32(xr.s7));
        const ushort8 s0 = (use_suh0 != 0) ? xm_sg_load_us8(d_suh0 + off, lane) : (ushort8)(0x3F80u);
        const ushort8 s1 = (use_suh1 != 0) ? xm_sg_load_us8(d_suh1 + off, lane) : (ushort8)(0x3F80u);
        const float8 f0 = xm_mul_suh_f8(xf, s0, use_suh0);
        const float8 f1 = xm_mul_suh_f8(xf, s1, use_suh1);
        const float8 t0 = (use_h128 != 0) ? XM_FWHT128_SCALED(f0) : f0;
        const float8 t1 = (use_h128 != 0) ? XM_FWHT128_SCALED(f1) : f1;
        lm0 = fmax(lm0, xm_max_abs_f8(t0));
        lm1 = fmax(lm1, xm_max_abs_f8(t1));
    }
    lm0 = sub_group_reduce_max(lm0);
    lm1 = sub_group_reduce_max(lm1);
    if (lane == 0) { slm_m0[sg] = lm0; slm_m1[sg] = lm1; }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rm0 = sub_group_reduce_max(slm_m0[lane]);
    const float rm1 = sub_group_reduce_max(slm_m1[lane]);
    const bool ok0 = isfinite(rm0) && (rm0 > 1e-12f);
    const bool ok1 = isfinite(rm1) && (rm1 > 1e-12f);
    const float is0 = ok0 ? (127.0f / rm0) : 0.0f;
    const float is1 = ok1 ? (127.0f / rm1) : 0.0f;
    if (sg == 0 && lane == 0) {
        d_sx_0[m] = ok0 ? fmax(rm0 * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        d_sx_1[m] = ok1 ? fmax(rm1 * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    }
    __global uchar *op0 = (__global uchar *)(d_a8_0 + row);
    __global uchar *op1 = (__global uchar *)(d_a8_1 + row);
    if (sg < n128) {
        const size_t off = (size_t)sg << 7;
        xm_sg_store_uc8(op0 + off, xm_quant_f8_to_u8(v0, is0, ok0), lane);
        xm_sg_store_uc8(op1 + off, xm_quant_f8_to_u8(v1, is1, ok1), lane);
    }
    for (int blk = sg + 16; blk < n128; blk += 16) {
        const size_t off = (size_t)blk << 7;
        const ushort8 xr = xm_sg_load_us8(d_x + row + off, lane);
        const float8 xf = (float8)(
            xm_bf16_to_f32(xr.s0), xm_bf16_to_f32(xr.s1), xm_bf16_to_f32(xr.s2), xm_bf16_to_f32(xr.s3),
            xm_bf16_to_f32(xr.s4), xm_bf16_to_f32(xr.s5), xm_bf16_to_f32(xr.s6), xm_bf16_to_f32(xr.s7));
        const ushort8 s0 = (use_suh0 != 0) ? xm_sg_load_us8(d_suh0 + off, lane) : (ushort8)(0x3F80u);
        const ushort8 s1 = (use_suh1 != 0) ? xm_sg_load_us8(d_suh1 + off, lane) : (ushort8)(0x3F80u);
        const float8 f0 = xm_mul_suh_f8(xf, s0, use_suh0);
        const float8 f1 = xm_mul_suh_f8(xf, s1, use_suh1);
        const float8 t0 = (use_h128 != 0) ? XM_FWHT128_SCALED(f0) : f0;
        const float8 t1 = (use_h128 != 0) ? XM_FWHT128_SCALED(f1) : f1;
        xm_sg_store_uc8(op0 + off, xm_quant_f8_to_u8(t0, is0, ok0), lane);
        xm_sg_store_uc8(op1 + off, xm_quant_f8_to_u8(t1, is1, ok1), lane);
    }
}

// 6) Fused Triple KroQ Suh + FWHT128 + INT8 ActQ (QSA QKV 10x, K <= 2048 single-pass!)
//    Reads x[m] ONCE for 3 projections with disjoint suh_0..2 -> 3x fewer x reads & launches!
//    Grid: (M, 1, 1), Local: (256, 1, 1) [16 SGs, 128-GRF, 0 B spill].
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_actq_triple_s8(
    __global const ushort *__restrict d_x,     // [M, K] BF16
    __global const ushort *__restrict d_suh0,  // [K] BF16/FP16
    __global const ushort *__restrict d_suh1,  // [K] BF16/FP16
    __global const ushort *__restrict d_suh2,  // [K] BF16/FP16
    __global char         *__restrict d_a8_0,  // [M, K] INT8
    __global float        *__restrict d_sx_0,  // [M] FP32
    __global char         *__restrict d_a8_1,  // [M, K] INT8
    __global float        *__restrict d_sx_1,  // [M] FP32
    __global char         *__restrict d_a8_2,  // [M, K] INT8
    __global float        *__restrict d_sx_2,  // [M] FP32
    const int M,
    const int K,
    const int use_suh0,
    const int use_suh1,
    const int use_suh2,
    const int use_h128
) {
    __local float slm_m0[16];
    __local float slm_m1[16];
    __local float slm_m2[16];
    const int m    = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    XM_FWHT_INIT();
    const size_t row = (size_t)m * (size_t)K;

    float8 v0 = (float8)(0.0f), v1 = (float8)(0.0f), v2 = (float8)(0.0f);
    float lm0 = 0.0f, lm1 = 0.0f, lm2 = 0.0f;
    if (sg < n128) {
        const size_t off = (size_t)sg << 7;
        const ushort8 xr = xm_sg_load_us8(d_x + row + off, lane);
        const float8 xf = (float8)(
            xm_bf16_to_f32(xr.s0), xm_bf16_to_f32(xr.s1), xm_bf16_to_f32(xr.s2), xm_bf16_to_f32(xr.s3),
            xm_bf16_to_f32(xr.s4), xm_bf16_to_f32(xr.s5), xm_bf16_to_f32(xr.s6), xm_bf16_to_f32(xr.s7));
        const ushort8 s0 = (use_suh0 != 0) ? xm_sg_load_us8(d_suh0 + off, lane) : (ushort8)(0x3F80u);
        const ushort8 s1 = (use_suh1 != 0) ? xm_sg_load_us8(d_suh1 + off, lane) : (ushort8)(0x3F80u);
        const ushort8 s2 = (use_suh2 != 0) ? xm_sg_load_us8(d_suh2 + off, lane) : (ushort8)(0x3F80u);
        const float8 f0 = xm_mul_suh_f8(xf, s0, use_suh0);
        const float8 f1 = xm_mul_suh_f8(xf, s1, use_suh1);
        const float8 f2 = xm_mul_suh_f8(xf, s2, use_suh2);
        v0 = (use_h128 != 0) ? XM_FWHT128_SCALED(f0) : f0;
        v1 = (use_h128 != 0) ? XM_FWHT128_SCALED(f1) : f1;
        v2 = (use_h128 != 0) ? XM_FWHT128_SCALED(f2) : f2;
        lm0 = xm_max_abs_f8(v0);
        lm1 = xm_max_abs_f8(v1);
        lm2 = xm_max_abs_f8(v2);
    }
    for (int blk = sg + 16; blk < n128; blk += 16) {
        const size_t off = (size_t)blk << 7;
        const ushort8 xr = xm_sg_load_us8(d_x + row + off, lane);
        const float8 xf = (float8)(
            xm_bf16_to_f32(xr.s0), xm_bf16_to_f32(xr.s1), xm_bf16_to_f32(xr.s2), xm_bf16_to_f32(xr.s3),
            xm_bf16_to_f32(xr.s4), xm_bf16_to_f32(xr.s5), xm_bf16_to_f32(xr.s6), xm_bf16_to_f32(xr.s7));
        const ushort8 s0 = (use_suh0 != 0) ? xm_sg_load_us8(d_suh0 + off, lane) : (ushort8)(0x3F80u);
        const ushort8 s1 = (use_suh1 != 0) ? xm_sg_load_us8(d_suh1 + off, lane) : (ushort8)(0x3F80u);
        const ushort8 s2 = (use_suh2 != 0) ? xm_sg_load_us8(d_suh2 + off, lane) : (ushort8)(0x3F80u);
        const float8 f0 = xm_mul_suh_f8(xf, s0, use_suh0);
        const float8 f1 = xm_mul_suh_f8(xf, s1, use_suh1);
        const float8 f2 = xm_mul_suh_f8(xf, s2, use_suh2);
        const float8 t0 = (use_h128 != 0) ? XM_FWHT128_SCALED(f0) : f0;
        const float8 t1 = (use_h128 != 0) ? XM_FWHT128_SCALED(f1) : f1;
        const float8 t2 = (use_h128 != 0) ? XM_FWHT128_SCALED(f2) : f2;
        lm0 = fmax(lm0, xm_max_abs_f8(t0));
        lm1 = fmax(lm1, xm_max_abs_f8(t1));
        lm2 = fmax(lm2, xm_max_abs_f8(t2));
    }
    lm0 = sub_group_reduce_max(lm0);
    lm1 = sub_group_reduce_max(lm1);
    lm2 = sub_group_reduce_max(lm2);
    if (lane == 0) { slm_m0[sg] = lm0; slm_m1[sg] = lm1; slm_m2[sg] = lm2; }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rm0 = sub_group_reduce_max(slm_m0[lane]);
    const float rm1 = sub_group_reduce_max(slm_m1[lane]);
    const float rm2 = sub_group_reduce_max(slm_m2[lane]);
    const bool ok0 = isfinite(rm0) && (rm0 > 1e-12f);
    const bool ok1 = isfinite(rm1) && (rm1 > 1e-12f);
    const bool ok2 = isfinite(rm2) && (rm2 > 1e-12f);
    const float is0 = ok0 ? (127.0f / rm0) : 0.0f;
    const float is1 = ok1 ? (127.0f / rm1) : 0.0f;
    const float is2 = ok2 ? (127.0f / rm2) : 0.0f;
    if (sg == 0 && lane == 0) {
        d_sx_0[m] = ok0 ? fmax(rm0 * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        d_sx_1[m] = ok1 ? fmax(rm1 * (1.0f / 127.0f), 1e-12f) : 1e-12f;
        d_sx_2[m] = ok2 ? fmax(rm2 * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    }
    __global uchar *op0 = (__global uchar *)(d_a8_0 + row);
    __global uchar *op1 = (__global uchar *)(d_a8_1 + row);
    __global uchar *op2 = (__global uchar *)(d_a8_2 + row);
    if (sg < n128) {
        const size_t off = (size_t)sg << 7;
        xm_sg_store_uc8(op0 + off, xm_quant_f8_to_u8(v0, is0, ok0), lane);
        xm_sg_store_uc8(op1 + off, xm_quant_f8_to_u8(v1, is1, ok1), lane);
        xm_sg_store_uc8(op2 + off, xm_quant_f8_to_u8(v2, is2, ok2), lane);
    }
    for (int blk = sg + 16; blk < n128; blk += 16) {
        const size_t off = (size_t)blk << 7;
        const ushort8 xr = xm_sg_load_us8(d_x + row + off, lane);
        const float8 xf = (float8)(
            xm_bf16_to_f32(xr.s0), xm_bf16_to_f32(xr.s1), xm_bf16_to_f32(xr.s2), xm_bf16_to_f32(xr.s3),
            xm_bf16_to_f32(xr.s4), xm_bf16_to_f32(xr.s5), xm_bf16_to_f32(xr.s6), xm_bf16_to_f32(xr.s7));
        const ushort8 s0 = (use_suh0 != 0) ? xm_sg_load_us8(d_suh0 + off, lane) : (ushort8)(0x3F80u);
        const ushort8 s1 = (use_suh1 != 0) ? xm_sg_load_us8(d_suh1 + off, lane) : (ushort8)(0x3F80u);
        const ushort8 s2 = (use_suh2 != 0) ? xm_sg_load_us8(d_suh2 + off, lane) : (ushort8)(0x3F80u);
        const float8 f0 = xm_mul_suh_f8(xf, s0, use_suh0);
        const float8 f1 = xm_mul_suh_f8(xf, s1, use_suh1);
        const float8 f2 = xm_mul_suh_f8(xf, s2, use_suh2);
        const float8 t0 = (use_h128 != 0) ? XM_FWHT128_SCALED(f0) : f0;
        const float8 t1 = (use_h128 != 0) ? XM_FWHT128_SCALED(f1) : f1;
        const float8 t2 = (use_h128 != 0) ? XM_FWHT128_SCALED(f2) : f2;
        xm_sg_store_uc8(op0 + off, xm_quant_f8_to_u8(t0, is0, ok0), lane);
        xm_sg_store_uc8(op1 + off, xm_quant_f8_to_u8(t1, is1, ok1), lane);
        xm_sg_store_uc8(op2 + off, xm_quant_f8_to_u8(t2, is2, ok2), lane);
    }
}

// ===========================================================================
// Moonshot M6: 128-GRF KroQ MoE Fusions (0 B spill bmg_g21 & bmg_g31)
//   Pillar 2 (M=1 Pre-Rotation + Shared-Expert Fold):
//     1. xefitq_v4_moe_prerot_m1             : Pre-rotates x once per active expert (+ shared) into FP16
//     2. xefitq_v4_moe_grouped_m1_gateup_silu_sh : Zero-K-barrier L1-cached gate+up+SiLU for routed + shared
//     3. xefitq_v4_moe_grouped_m1_down_sh    : Folded routed + shared down projection
//   Pillar 3B (M<=16 Speculative Verify Fused MoE Gate+Up+SiLU+DownSuh+FWHT128+ActQ):
//     4-7. xefitq_v4_moe_verify_m16_gusu_{t512,t256}_{k4,k3} : 128-GRF 0-spill fused gusu
// ===========================================================================

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_prerot_m1(
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global const int                      *__restrict d_topk_ids,
    __global const ushort                   *__restrict d_x_bf16,
    __global half                           *__restrict d_x_rot,
    __global const ushort                   *__restrict d_sh_suh_g,
    __global const ushort                   *__restrict d_sh_suh_u,
    const uint  suh_stride,
    const int   H,
    const int   P_loc,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size,
    const int   top_k,
    const int   has_sh,
    const uint  sh_g_flags,
    const uint  sh_u_flags
) {
    const int p = (int)get_group_id(0);
    if (p >= P_loc + ((has_sh != 0) ? 1 : 0)) return;
    const bool is_sh = (has_sh != 0) && (p == P_loc);

    uint g_flags = sh_g_flags;
    uint u_flags = sh_u_flags;
    __global const ushort *suh_g = d_sh_suh_g;
    __global const ushort *suh_u = d_sh_suh_u;
    if (!is_sh) {
        const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
        if (slot_e < 0) return;
        const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
        g_flags = meta.gate_flags;
        u_flags = meta.up_flags;
        __global const ushort *suh_base = d_suh_all + (size_t)slot_e * (size_t)suh_stride;
        suh_g = suh_base;
        suh_u = suh_base + (size_t)H;
    }

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tok_idx = is_sh ? 0 : ((top_k > 0) ? (p / top_k) : 0);
    __global const ushort *x_tok = d_x_bf16 + (size_t)tok_idx * (size_t)H;
    __global ushort *dst_g = (__global ushort *)(d_x_rot + ((size_t)p * 2u + 0u) * (size_t)H);
    __global ushort *dst_u = (__global ushort *)(d_x_rot + ((size_t)p * 2u + 1u) * (size_t)H);

    const bool share_x = ((g_flags & XF_MOE_FLAG_SHARE_GU_SUH) != 0u);
    const int g_hin  = (int)((g_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int g_usuh = (int)((g_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int u_hin  = (int)((u_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int u_usuh = (int)((u_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int n_kblk = H >> 7;

    __attribute__((opencl_unroll_hint(1)))
    for (int blk = sg; blk < n_kblk; blk += 16) {
        const int k_base = blk << 7;
        const ushort8 xr = xm_sg_load_us8(x_tok + k_base, lane);
        {
            const ushort8 sr = (g_usuh != 0 && suh_g != 0) ? xm_sg_load_us8(suh_g + k_base, lane) : (ushort8)(0x3F80u);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xv = xm_bf16_to_f32(xr[j]);
                if (g_usuh == 1) xv *= xm_bf16_to_f32(sr[j]);
                else if (g_usuh == 2) xv *= (float)as_half(sr[j]);
                v[j] = xv;
            }
            if (g_hin == 2) {
                xm_fwht128_sg16(v, lane);
            } else if (g_hin == 1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = xm_fwht16_lane(v[j], lane) * XM_INV_SQRT16;
            }
            const half8 hv = (half8)(
                (half)v[0], (half)v[1], (half)v[2], (half)v[3],
                (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
            xm_sg_store_us8(dst_g + k_base, as_ushort8(hv), lane);
        }
        if (!share_x) {
            const ushort8 sr = (u_usuh != 0 && suh_u != 0) ? xm_sg_load_us8(suh_u + k_base, lane) : (ushort8)(0x3F80u);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xv = xm_bf16_to_f32(xr[j]);
                if (u_usuh == 1) xv *= xm_bf16_to_f32(sr[j]);
                else if (u_usuh == 2) xv *= (float)as_half(sr[j]);
                v[j] = xv;
            }
            if (u_hin == 2) {
                xm_fwht128_sg16(v, lane);
            } else if (u_hin == 1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = xm_fwht16_lane(v[j], lane) * XM_INV_SQRT16;
            }
            const half8 hv = (half8)(
                (half)v[0], (half)v[1], (half)v[2], (half)v[3],
                (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
            xm_sg_store_us8(dst_u + k_base, as_ushort8(hv), lane);
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_moe_grouped_m1_gateup_silu_sh(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_topk_ids,
    __global const half                     *__restrict d_x_rot,
    __global ushort                         *__restrict d_exp_act,
    __global const uchar                    *__restrict d_sh_w_gate,
    __global const uchar                    *__restrict d_sh_w_up,
    __global const half                     *__restrict d_sh_svh_g,
    __global const half                     *__restrict d_sh_svh_u,
    __global ushort                         *__restrict d_sh_act,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   H,
    const int   I_local,
    const int   P_loc,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size,
    const int   has_sh,
    const uint  sh_g_n16,
    const uint  sh_u_n16,
    const uint  sh_g_flags,
    const uint  sh_u_flags,
    const float sh_g_g,
    const float sh_u_g
) {
    __local float slm_red[4][128];
    __local float slm_red_u[4][128];

    const int wg_n0 = (int)get_group_id(0) * 128;
    const int p     = (int)get_group_id(1);
    if (wg_n0 >= I_local || p >= P_loc + ((has_sh != 0) ? 1 : 0)) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int lid  = sg * 16 + lane;
    const bool is_sh = (has_sh != 0) && (p == P_loc);

    const int sg_p = sg >> 5;       // 0 = Gate, 1 = Up
    const int sg_k = (sg >> 3) & 3; // 4 K-slices per projection
    const int sg_n = sg & 7;        // 8 N-tiles (128 cols)

    __global const uchar *w_p = 0;
    __global const half  *svh_g = d_sh_svh_g;
    __global const half  *svh_u = d_sh_svh_u;
    uint  p_n16 = (sg_p == 0) ? sh_g_n16 : sh_u_n16;
    uint  p_flags = (sg_p == 0) ? sh_g_flags : sh_u_flags;
    uint  g_flags = sh_g_flags;
    uint  u_flags = sh_u_flags;
    float g_scale = sh_g_g;
    float u_scale = sh_u_g;

    if (is_sh) {
        w_p = (sg_p == 0) ? d_sh_w_gate : d_sh_w_up;
    } else {
        const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
        if (slot_e < 0) {
            if (lid < 128 && wg_n0 + lid < I_local) {
                d_exp_act[(size_t)p * (size_t)I_local + (size_t)(wg_n0 + lid)] = (ushort)0;
            }
            return;
        }
        const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
        __global const uchar *slot_base = d_slab + (ulong)slot_e * expert_stride_bytes;
        w_p     = slot_base + (ulong)((sg_p == 0) ? meta.gate_off : meta.up_off);
        p_n16   = (sg_p == 0) ? meta.gate_n16 : meta.up_n16;
        p_flags = (sg_p == 0) ? meta.gate_flags : meta.up_flags;
        g_flags = meta.gate_flags;
        u_flags = meta.up_flags;
        g_scale = meta.gate_g;
        u_scale = meta.up_g;
        svh_g   = d_svh_all + (size_t)slot_e * (size_t)svh_stride;
        svh_u   = svh_g + (size_t)I_local;
    }

    const int tiles_n = I_local >> 4;
    const int tiles_k = H >> 4;
    const int n_kblk  = H >> 7;
    const int tn      = (wg_n0 >> 4) + sg_n;
    const int p_hout  = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const bool share_x = ((g_flags & XF_MOE_FLAG_SHARE_GU_SUH) != 0u);
    const int xp_sel  = share_x ? 0 : sg_p;
    __global const ushort *x_rot_p = (__global const ushort *)(d_x_rot + ((size_t)p * 2u + (size_t)xp_sel) * (size_t)H);

    float acc_e = 0.0f, acc_o = 0.0f;
#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
    if ((p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u) {
        const int w_x0   = tn * 16;
        const int w_wb   = I_local * 4;
        const int w_rows = (p_n16 == 64u) ? (tiles_k * 2) : ((tiles_k * 3) >> 1);
        if (p_n16 == 64u) {
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = sg_k; blk < n_kblk; blk += 4) {
                const ushort8 xraw = xm_sg_load_us8(x_rot_p + (blk << 7), lane);
                xm_dec_step_k4_blk_w2d(w_p, w_wb, w_rows, w_x0, blk, xraw, &acc_e, &acc_o, lane);
            }
        } else {
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = sg_k; blk < n_kblk; blk += 4) {
                const ushort8 xraw = xm_sg_load_us8(x_rot_p + (blk << 7), lane);
                xm_dec_step_k3_blk_w2d(w_p, w_wb, w_rows, w_x0, blk, xraw, &acc_e, &acc_o, lane);
            }
        }
    } else
#endif
    {
        if (p_n16 == 64u) {
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = sg_k; blk < n_kblk; blk += 4) {
                const ushort8 xraw = xm_sg_load_us8(x_rot_p + (blk << 7), lane);
                xm_dec_step_k4_blk_raw(w_p, tiles_n, tn, blk, xraw, &acc_e, &acc_o, lane);
            }
        } else {
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = sg_k; blk < n_kblk; blk += 4) {
                const ushort8 xraw = xm_sg_load_us8(x_rot_p + (blk << 7), lane);
                xm_dec_step_k3_blk_raw(w_p, tiles_n, tn, blk, xraw, &acc_e, &acc_o, lane);
            }
        }
    }

    const float acc = acc_e + acc_o;
    const int c128 = sg_n * 16 + lane;
    if (sg_p == 0) slm_red[sg_k][c128]   = acc;
    else           slm_red_u[sg_k][c128] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_k == 0) {
        if (sg_p == 0) {
            const float s = (slm_red[0][c128] + slm_red[1][c128])
                          + (slm_red[2][c128] + slm_red[3][c128]);
            slm_red[0][c128] = (p_hout != 0) ? xm_fwht16_lane(s, lane) : s;
        } else {
            const float s = (slm_red_u[0][c128] + slm_red_u[1][c128])
                          + (slm_red_u[2][c128] + slm_red_u[3][c128]);
            slm_red_u[0][c128] = (p_hout != 0) ? xm_fwht16_lane(s, lane) : s;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_p == 0 && sg_k == 0) {
        const int gn = wg_n0 + c128;
        if (gn < I_local) {
            const int g_hout = (int)((g_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
            const int u_hout = (int)((u_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
            float g_val, u_val;
            if (g_hout == 2) {
                g_val = xm_h8_row(
                    slm_red[0][  0 + lane], slm_red[0][ 16 + lane],
                    slm_red[0][ 32 + lane], slm_red[0][ 48 + lane],
                    slm_red[0][ 64 + lane], slm_red[0][ 80 + lane],
                    slm_red[0][ 96 + lane], slm_red[0][112 + lane], sg_n);
            } else {
                const float s = slm_red[0][c128];
                g_val = (g_hout == 1) ? (s * XM_INV_SQRT16) : s;
            }
            if (u_hout == 2) {
                u_val = xm_h8_row(
                    slm_red_u[0][  0 + lane], slm_red_u[0][ 16 + lane],
                    slm_red_u[0][ 32 + lane], slm_red_u[0][ 48 + lane],
                    slm_red_u[0][ 64 + lane], slm_red_u[0][ 80 + lane],
                    slm_red_u[0][ 96 + lane], slm_red_u[0][112 + lane], sg_n);
            } else {
                const float s = slm_red_u[0][c128];
                u_val = (u_hout == 1) ? (s * XM_INV_SQRT16) : s;
            }
            g_val = (g_val * (float)svh_g[gn]) * (g_scale * XM_FOLD3_ALPHA);
            u_val = (u_val * (float)svh_u[gn]) * (u_scale * XM_FOLD3_ALPHA);
            const float gf = xm_bf16_to_f32(xm_f32_to_bf16_rne(g_val));
            const float uf = xm_bf16_to_f32(xm_f32_to_bf16_rne(u_val));
            const float out_f = (gf / (1.0f + exp(-gf))) * uf;
            const ushort out_bf16 = xm_f32_to_bf16_rne(out_f);
            if (is_sh) {
                d_sh_act[(size_t)gn] = out_bf16;
            } else {
                d_exp_act[(size_t)p * (size_t)I_local + (size_t)gn] = out_bf16;
            }
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_grouped_m1_down_sh(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_topk_ids,
    __global const ushort                   *__restrict d_exp_act,
    __global ushort                         *__restrict d_exp_out,
    __global const uchar                    *__restrict d_sh_w_down,
    __global const ushort                   *__restrict d_sh_suh_d,
    __global const half                     *__restrict d_sh_svh_d,
    __global const ushort                   *__restrict d_sh_act,
    __global ushort                         *__restrict d_sh_out,
    const ulong expert_stride_bytes,
    const uint  suh_stride,
    const uint  svh_stride,
    const int   H,
    const int   I_local,
    const int   P_loc,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size,
    const int   has_sh,
    const uint  sh_d_n16,
    const uint  sh_d_flags,
    const float sh_d_g
) {
    __local float slm_kred[4][8][16];
    __local float slm_red[8][16];
    __local half  slm_xf[8][128];

    const int wg_n0 = (int)get_group_id(0) * 128;
    const int p     = (int)get_group_id(1);
    if (wg_n0 >= H || p >= P_loc + ((has_sh != 0) ? 1 : 0)) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_n = sg & 7;
    const int sg_k = sg >> 3;
    const int lid  = sg_n * 16 + lane;
    const bool is_sh = (has_sh != 0) && (p == P_loc);

    __global const uchar  *w_down = d_sh_w_down;
    __global const ushort *suh_d  = d_sh_suh_d;
    __global const half   *svh_d  = d_sh_svh_d;
    __global const ushort *act_p  = d_sh_act;
    uint  d_n16   = sh_d_n16;
    uint  d_flags = sh_d_flags;
    float d_scale = sh_d_g;

    if (!is_sh) {
        const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
        if (slot_e < 0) {
            if (sg_k == 0 && wg_n0 + lid < H) {
                d_exp_out[(size_t)p * (size_t)H + (size_t)(wg_n0 + lid)] = (ushort)0;
            }
            return;
        }
        const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
        w_down  = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.down_off;
        suh_d   = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * H);
        svh_d   = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(2 * I_local);
        act_p   = d_exp_act + (size_t)p * (size_t)I_local;
        d_n16   = meta.down_n16;
        d_flags = meta.down_flags;
        d_scale = meta.down_g;
    }

    const int d_hin  = (int)((d_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int d_hout = (int)((d_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const int d_usuh = (int)((d_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    const int tiles_n = H >> 4;
    const int tiles_k = I_local >> 4;
    const int tn      = (wg_n0 >> 4) + sg_n;
    const int n_kblk  = I_local >> 7;
    const int gn      = wg_n0 + lid;

    float ks_a = 0.0f, ks_b = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int b0 = 0; b0 < n_kblk; b0 += 8) {
        const int b_end = min(b0 + 8, n_kblk);
        if (sg < 8) {
            const int blk_fill = b0 + sg;
            if (blk_fill < b_end) {
                const int k_base = blk_fill << 7;
                const ushort8 xr = xm_sg_load_us8(act_p + k_base, lane);
                const ushort8 sr = (d_usuh != 0 && suh_d != 0) ? xm_sg_load_us8(suh_d + k_base, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float xv = xm_bf16_to_f32(xr[j]);
                    if (d_usuh == 1) xv *= xm_bf16_to_f32(sr[j]);
                    else if (d_usuh == 2) xv *= (float)as_half(sr[j]);
                    v[j] = xv;
                }
                if (d_hin == 2) {
                    xm_fwht128_sg16(v, lane);
                } else if (d_hin == 1) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = xm_fwht16_lane(v[j], lane) * XM_INV_SQRT16;
                }
#ifdef XEFITQ_PORTABLE_CPU
                #pragma unroll
                for (int j = 0; j < 8; ++j) slm_xf[sg][(j << 4) + lane] = (half)v[j];
#else
                const half8 hv = (half8)(
                    (half)v[0], (half)v[1], (half)v[2], (half)v[3],
                    (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
                intel_sub_group_block_write_us8((__local ushort *)&slm_xf[sg][0], as_ushort8(hv));
#endif
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
        if ((d_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u) {
            const int w_wb   = H * 4;
            const int w_rows = (d_n16 == 64u) ? (tiles_k * 2) : ((tiles_k * 3) >> 1);
            const int w_x0   = tn * 16;
            if (d_n16 == 64u) {
                __attribute__((opencl_unroll_hint(1)))
                for (int blk = b0 + sg_k; blk < b_end; blk += 2) {
                    const ushort8 xraw = intel_sub_group_block_read_us8((__local const ushort *)&slm_xf[blk - b0][0]);
                    float ae = 0.0f, ao = 0.0f;
                    xm_dec_step_k4_blk_w2d(w_down, w_wb, w_rows, w_x0, blk, xraw, &ae, &ao, lane);
                    const float acc = ae + ao;
                    if ((blk & 2) == 0) ks_a += acc;
                    else                ks_b += acc;
                }
            } else {
                __attribute__((opencl_unroll_hint(1)))
                for (int blk = b0 + sg_k; blk < b_end; blk += 2) {
                    const ushort8 xraw = intel_sub_group_block_read_us8((__local const ushort *)&slm_xf[blk - b0][0]);
                    float ae = 0.0f, ao = 0.0f;
                    xm_dec_step_k3_blk_w2d(w_down, w_wb, w_rows, w_x0, blk, xraw, &ae, &ao, lane);
                    const float acc = ae + ao;
                    if ((blk & 2) == 0) ks_a += acc;
                    else                ks_b += acc;
                }
            }
        } else
#endif
        {
            if (d_n16 == 64u) {
                __attribute__((opencl_unroll_hint(1)))
                for (int blk = b0 + sg_k; blk < b_end; blk += 2) {
#ifdef XEFITQ_PORTABLE_CPU
                    __local const ushort *sp = (__local const ushort *)&slm_xf[blk - b0][0];
                    const ushort8 xraw = (ushort8)(
                        sp[0 * 16 + lane], sp[1 * 16 + lane], sp[2 * 16 + lane], sp[3 * 16 + lane],
                        sp[4 * 16 + lane], sp[5 * 16 + lane], sp[6 * 16 + lane], sp[7 * 16 + lane]);
#else
                    const ushort8 xraw = intel_sub_group_block_read_us8((__local const ushort *)&slm_xf[blk - b0][0]);
#endif
                    float ae = 0.0f, ao = 0.0f;
                    xm_dec_step_k4_blk_raw(w_down, tiles_n, tn, blk, xraw, &ae, &ao, lane);
                    const float acc = ae + ao;
                    if ((blk & 2) == 0) ks_a += acc;
                    else                ks_b += acc;
                }
            } else {
                __attribute__((opencl_unroll_hint(1)))
                for (int blk = b0 + sg_k; blk < b_end; blk += 2) {
#ifdef XEFITQ_PORTABLE_CPU
                    __local const ushort *sp = (__local const ushort *)&slm_xf[blk - b0][0];
                    const ushort8 xraw = (ushort8)(
                        sp[0 * 16 + lane], sp[1 * 16 + lane], sp[2 * 16 + lane], sp[3 * 16 + lane],
                        sp[4 * 16 + lane], sp[5 * 16 + lane], sp[6 * 16 + lane], sp[7 * 16 + lane]);
#else
                    const ushort8 xraw = intel_sub_group_block_read_us8((__local const ushort *)&slm_xf[blk - b0][0]);
#endif
                    float ae = 0.0f, ao = 0.0f;
                    xm_dec_step_k3_blk_raw(w_down, tiles_n, tn, blk, xraw, &ae, &ao, lane);
                    const float acc = ae + ao;
                    if ((blk & 2) == 0) ks_a += acc;
                    else                ks_b += acc;
                }
            }
        }
        if (b_end < n_kblk) barrier(CLK_LOCAL_MEM_FENCE);
    }

    slm_kred[sg_k][sg_n][lane]     = ks_a;
    slm_kred[sg_k + 2][sg_n][lane] = ks_b;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_k == 0) {
        const float acc = (slm_kred[0][sg_n][lane] + slm_kred[1][sg_n][lane])
                        + (slm_kred[2][sg_n][lane] + slm_kred[3][sg_n][lane]);
        if (d_hout == 2) slm_red[sg_n][lane] = xm_fwht16_lane(acc, lane);
        else             slm_red[sg_n][lane] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_k == 0 && gn < H) {
        float out_f = slm_red[sg_n][lane];
        if (d_hout == 2) {
            out_f = xm_h8_row(
                slm_red[0][lane], slm_red[1][lane], slm_red[2][lane], slm_red[3][lane],
                slm_red[4][lane], slm_red[5][lane], slm_red[6][lane], slm_red[7][lane], sg_n);
        } else if (d_hout == 1) {
            out_f = xm_fwht16_lane(out_f, lane) * XM_INV_SQRT16;
        }
        const ushort out_bf16 = xm_f32_to_bf16_rne(out_f * (float)svh_d[gn] * (d_scale * XM_FOLD3_ALPHA));
        if (is_sh) {
            d_sh_out[(size_t)gn] = out_bf16;
        } else {
            d_exp_out[(size_t)p * (size_t)H + (size_t)gn] = out_bf16;
        }
    }
}

// ---------------------------------------------------------------------------
// Pillar 3B: 128-GRF Fused Verify M<=16 MoE Gate+Up+SiLU+DownSuh+FWHT128+ActQ
//   Eliminates d_exp_gu_ DRAM round-trip & bucket_silu_actq_s8 launch on M=2..16!
//   SLM: slm_epi[NHB][8][8][16] (16 KiB for N=512, 8 KiB for N=256) + slm_max[8][NHB]
//   Loops in 16-row chunks (1 iteration for M<=16) so 4 int8 accumulators fit 128-GRF 0 B spill!
// ---------------------------------------------------------------------------
#ifdef XEFITQ_PORTABLE_CPU
#define XM_M16V_USE_2DW 0
#define XM_M16V_DPAS(APTR, KT, B, C0, C1) \
    do { \
        (C0) = xm_cpu_dpas_col((APTR), P, K, row_b + 0, (KT) << 4, (B).lo, (B).hi, (C0)); \
        if (nr_b > 8) (C1) = xm_cpu_dpas_col((APTR), P, K, row_b + 8, (KT) << 4, (B).lo, (B).hi, (C1)); \
    } while (0)
#define XM_M16V_SLM_W8(HB, NSG, W8) \
    do { _Pragma("unroll") for (int _e = 0; _e < 8; ++_e) slm_epi[(HB)][(NSG)][_e][lane] = (W8)[_e]; } while (0)
#elif defined(XE_TARGET_DG2)
#define XM_M16V_USE_2DW 0
#define XM_M16V_DPAS(APTR, KT, B, C0, C1) \
    do { \
        const int _k0 = (KT) << 4; \
        (C0) = intel_sub_group_i8_i8_matrix_mad_k32(xm_load_a8_k32((APTR), P, K, row_b + 0, _k0, lane), (B), (C0)); \
        if (nr_b > 8) (C1) = intel_sub_group_i8_i8_matrix_mad_k32(xm_load_a8_k32((APTR), P, K, row_b + 8, _k0, lane), (B), (C1)); \
    } while (0)
#define XM_M16V_SLM_W8(HB, NSG, W8) \
    intel_sub_group_block_write8((__local uint *)&slm_epi[(HB)][(NSG)][0][0], as_uint8(W8))
#else
#define XM_M16V_USE_2DW 1
#define XM_M16V_DPAS(APTR, KT, B, C0, C1) \
    do { \
        if (nr_b <= 8) { \
            ushort _a0[8]; \
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)(APTR), K, P, K, (int2)((KT) << 3, row_b), _a0); \
            (C0) = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])), (B), (C0)); \
        } else { \
            ushort _a[16]; \
            intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)(APTR), K, P, K, (int2)((KT) << 3, row_b), _a); \
            (C0) = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a[0])), (B), (C0)); \
            (C1) = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a[8])), (B), (C1)); \
        } \
    } while (0)
#define XM_M16V_SLM_W8(HB, NSG, W8) \
    intel_sub_group_block_write8((__local uint *)&slm_epi[(HB)][(NSG)][0][0], as_uint8(W8))
#endif

#if XM_M16V_USE_2DW
#define XM_M16V_KLOOP_K4(APTR, WPTR, USE_W2D, C0, C1) \
    if ((USE_W2D) && ((k_tiles & 3) == 0)) { \
        const int _w_wb   = N * 4; \
        const int _w_rows = k_tiles * 2; \
        const int _w_x0   = n_tile * 16; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 4) { \
            const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
                (long)(WPTR), _w_wb - 1, _w_rows - 1, _w_wb - 1, (int2)(_w_x0, kt * 2)); \
            const int8 _b0 = (int8)(xm_unpack_k4_raw((uint2)(_w.s0, _w.s1), lane), \
                                    xm_unpack_k4_raw((uint2)(_w.s2, _w.s3), lane)); \
            XM_M16V_DPAS((APTR), kt, _b0, (C0), (C1)); \
            const int8 _b1 = (int8)(xm_unpack_k4_raw((uint2)(_w.s4, _w.s5), lane), \
                                    xm_unpack_k4_raw((uint2)(_w.s6, _w.s7), lane)); \
            XM_M16V_DPAS((APTR), kt + 2, _b1, (C0), (C1)); \
        } \
    } else { \
        const long _tw_step = (long)n_tiles_n * 32L; \
        __global const uint *_tw_p = (__global const uint *)(WPTR) + (long)n_tile * 32L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 2) { \
            __global const uint *_tw_cur = _tw_p + (long)kt * _tw_step; \
            const int8 _b0 = (int8)(xm_unpack_k4_raw(xm_load_k4_raw(_tw_cur, lane), lane), \
                                    xm_unpack_k4_raw(xm_load_k4_raw(_tw_cur + _tw_step, lane), lane)); \
            XM_M16V_DPAS((APTR), kt, _b0, (C0), (C1)); \
        } \
    }

#define XM_M16V_KLOOP_K3(APTR, WPTR, USE_W2D, C0, C1) \
    if ((USE_W2D) && ((k_tiles & 7) == 0)) { \
        const int _w_wb   = N * 4; \
        const int _w_rows = (k_tiles * 3) >> 1; \
        const int _w_x0   = n_tile * 16; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            const int _y0 = (kt >> 1) * 3; \
            const uint8 _wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
                (long)(WPTR), _w_wb - 1, _w_rows - 1, _w_wb - 1, (int2)(_w_x0, _y0)); \
            XM_M16V_DPAS((APTR), kt,     xm_unpack_k3_pair_2d_s8(_wa.s0, _wa.s1, _wa.s2, lane), (C0), (C1)); \
            XM_M16V_DPAS((APTR), kt + 2, xm_unpack_k3_pair_2d_s8(_wa.s3, _wa.s4, _wa.s5, lane), (C0), (C1)); \
            const uint4 _wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1( \
                (long)(WPTR), _w_wb - 1, _w_rows - 1, _w_wb - 1, (int2)(_w_x0, _y0 + 8)); \
            XM_M16V_DPAS((APTR), kt + 4, xm_unpack_k3_pair_2d_s8(_wa.s6, _wa.s7, _wb.s0, lane), (C0), (C1)); \
            XM_M16V_DPAS((APTR), kt + 6, xm_unpack_k3_pair_2d_s8(_wb.s1, _wb.s2, _wb.s3, lane), (C0), (C1)); \
        } \
    } else { \
        const long _tw_step = (long)n_tiles_n * 24L; \
        __global const uint *_tw_p = (__global const uint *)(WPTR) + (long)n_tile * 24L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 2) { \
            __global const uint *_tw_cur = _tw_p + (long)kt * _tw_step; \
            const int8 _b0 = (int8)(xm_unpack_k3_raw(xm_load_k3_raw(_tw_cur, lane), lane), \
                                    xm_unpack_k3_raw(xm_load_k3_raw(_tw_cur + _tw_step, lane), lane)); \
            XM_M16V_DPAS((APTR), kt, _b0, (C0), (C1)); \
        } \
    }
#else
#define XM_M16V_KLOOP_K4(APTR, WPTR, USE_W2D, C0, C1) \
    { \
        (void)(USE_W2D); \
        const long _tw_step = (long)n_tiles_n * 32L; \
        __global const uint *_tw_p = (__global const uint *)(WPTR) + (long)n_tile * 32L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 2) { \
            __global const uint *_tw_cur = _tw_p + (long)kt * _tw_step; \
            const int8 _b0 = (int8)(xm_unpack_k4_raw(xm_load_k4_raw(_tw_cur, lane), lane), \
                                    xm_unpack_k4_raw(xm_load_k4_raw(_tw_cur + _tw_step, lane), lane)); \
            XM_M16V_DPAS((APTR), kt, _b0, (C0), (C1)); \
        } \
    }
#define XM_M16V_KLOOP_K3(APTR, WPTR, USE_W2D, C0, C1) \
    { \
        (void)(USE_W2D); \
        const long _tw_step = (long)n_tiles_n * 24L; \
        __global const uint *_tw_p = (__global const uint *)(WPTR) + (long)n_tile * 24L; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 2) { \
            __global const uint *_tw_cur = _tw_p + (long)kt * _tw_step; \
            const int8 _b0 = (int8)(xm_unpack_k3_raw(xm_load_k3_raw(_tw_cur, lane), lane), \
                                    xm_unpack_k3_raw(xm_load_k3_raw(_tw_cur + _tw_step, lane), lane)); \
            XM_M16V_DPAS((APTR), kt, _b0, (C0), (C1)); \
        } \
    }
#endif

inline float xm_m16v_silu_mul_bf16(const float g_raw, const float u_raw, const float sd_f) {
    const float gf = xm_bf16_to_f32(xm_f32_to_bf16_hw(g_raw));
    const float uf = xm_bf16_to_f32(xm_f32_to_bf16_hw(u_raw));
    const float af = xm_bf16_to_f32(xm_f32_to_bf16_hw((gf / (1.0f + exp(-gf))) * uf));
    return af * sd_f;
}

#define XM_M16V_EPI8(G_VEC, U_VEC, COFF, NHB) \
    do { \
        if ((COFF) < nr_b) { \
            const int _rl = (COFF) + n_sg; \
            const bool _ok = (_rl < nr_b); \
            const int _gm = row_b + _rl; \
            float8 _gv = (float8)(0.0f); \
            { \
                const float8 _wg = xm_fwht16_fast_f8(convert_float8(G_VEC), m1, m2, m4, m8); \
                XM_M16V_SLM_W8(hb, n_sg, _wg); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (_ok) { \
                const float _s0 = slm_epi[hb][0][n_sg][lane]; \
                const float _s1 = slm_epi[hb][1][n_sg][lane]; \
                const float _s2 = slm_epi[hb][2][n_sg][lane]; \
                const float _s3 = slm_epi[hb][3][n_sg][lane]; \
                const float _s4 = slm_epi[hb][4][n_sg][lane]; \
                const float _s5 = slm_epi[hb][5][n_sg][lane]; \
                const float _s6 = slm_epi[hb][6][n_sg][lane]; \
                const float _s7 = slm_epi[hb][7][n_sg][lane]; \
                const float _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                const float _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                const float _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                const float _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                const float _scg = d_sx_g[_gm] * k_h128_g; \
                _gv = (float8)( \
                    (_b0 + _b4) * (_scg * (float)as_half(svr_g.s0)), \
                    (_b1 + _b5) * (_scg * (float)as_half(svr_g.s1)), \
                    (_b2 + _b6) * (_scg * (float)as_half(svr_g.s2)), \
                    (_b3 + _b7) * (_scg * (float)as_half(svr_g.s3)), \
                    (_b0 - _b4) * (_scg * (float)as_half(svr_g.s4)), \
                    (_b1 - _b5) * (_scg * (float)as_half(svr_g.s5)), \
                    (_b2 - _b6) * (_scg * (float)as_half(svr_g.s6)), \
                    (_b3 - _b7) * (_scg * (float)as_half(svr_g.s7))); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            { \
                const float8 _wu = xm_fwht16_fast_f8(convert_float8(U_VEC), m1, m2, m4, m8); \
                XM_M16V_SLM_W8(hb, n_sg, _wu); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            float8 _vv = (float8)(0.0f); \
            if (_ok) { \
                const float _s0 = slm_epi[hb][0][n_sg][lane]; \
                const float _s1 = slm_epi[hb][1][n_sg][lane]; \
                const float _s2 = slm_epi[hb][2][n_sg][lane]; \
                const float _s3 = slm_epi[hb][3][n_sg][lane]; \
                const float _s4 = slm_epi[hb][4][n_sg][lane]; \
                const float _s5 = slm_epi[hb][5][n_sg][lane]; \
                const float _s6 = slm_epi[hb][6][n_sg][lane]; \
                const float _s7 = slm_epi[hb][7][n_sg][lane]; \
                const float _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                const float _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                const float _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                const float _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                const float _scu = d_sx_u[_gm] * k_h128_u; \
                const float8 _sv = (float8)( \
                    xm_m16v_silu_mul_bf16(_gv.s0, (_b0 + _b4) * (_scu * (float)as_half(svr_u.s0)), sd_v.s0), \
                    xm_m16v_silu_mul_bf16(_gv.s1, (_b1 + _b5) * (_scu * (float)as_half(svr_u.s1)), sd_v.s1), \
                    xm_m16v_silu_mul_bf16(_gv.s2, (_b2 + _b6) * (_scu * (float)as_half(svr_u.s2)), sd_v.s2), \
                    xm_m16v_silu_mul_bf16(_gv.s3, (_b3 + _b7) * (_scu * (float)as_half(svr_u.s3)), sd_v.s3), \
                    xm_m16v_silu_mul_bf16(_gv.s4, (_b0 - _b4) * (_scu * (float)as_half(svr_u.s4)), sd_v.s4), \
                    xm_m16v_silu_mul_bf16(_gv.s5, (_b1 - _b5) * (_scu * (float)as_half(svr_u.s5)), sd_v.s5), \
                    xm_m16v_silu_mul_bf16(_gv.s6, (_b2 - _b6) * (_scu * (float)as_half(svr_u.s6)), sd_v.s6), \
                    xm_m16v_silu_mul_bf16(_gv.s7, (_b3 - _b7) * (_scu * (float)as_half(svr_u.s7)), sd_v.s7)); \
                if (d_hin == 2) { \
                    _vv = xm_fwht128_fp32(_sv, m1, m2, m4, m8); \
                } else if (d_hin == 1) { \
                    _vv = xm_fwht16_fast_f8(_sv, m1, m2, m4, m8) * XM_INV_SQRT16; \
                } else { \
                    _vv = _sv; \
                } \
                const float _mx = sub_group_reduce_max(xm_max_abs_f8(_vv)); \
                if (lane == 0) slm_max[n_sg][hb] = _mx; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (_ok) { \
                float _rmx = slm_max[n_sg][0]; \
                _Pragma("unroll") \
                for (int _b = 1; _b < (NHB); ++_b) _rmx = fmax(_rmx, slm_max[n_sg][_b]); \
                const bool _vok = isfinite(_rmx) && (_rmx > 1e-12f); \
                const float _sc = _vok ? fmax(_rmx * (1.0f / 127.0f), 1e-12f) : 1e-12f; \
                const float _is = _vok ? (127.0f / _rmx) : 0.0f; \
                if (hb == 0 && lane == 0) d_out_sx[_gm] = _sc; \
                xm_sg_store_uc8((__global uchar *)(d_out_a8 + (long)_gm * (long)N + (long)hb_n0), \
                                xm_quant_f8_to_u8(_vv, _is, _vok), lane); \
            } \
            if ((COFF) + 8 < nr_b) barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } while (0)

#define XM_DEFINE_VERIFY_M16_GUSU(KNAME, NHB, LOCAL_SZ, KLOOP_MACRO) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(LOCAL_SZ, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const ushort                   *__restrict d_suh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const char                     *__restrict d_a8_g, \
    __global const float                    *__restrict d_sx_g, \
    __global const char                     *__restrict d_a8_u, \
    __global const float                    *__restrict d_sx_u, \
    __global char                           *__restrict d_out_a8, \
    __global float                          *__restrict d_out_sx, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const uint  suh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[NHB][8][8][16] __attribute__((aligned(64))); \
    __local float slm_max[8][NHB] __attribute__((aligned(64))); \
    const int t = (int)get_group_id(0); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg    = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int hb    = sg >> 3; \
    const int n_sg  = sg & 7; \
    const int hb_n0 = hb << 7; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        const int col = sg * 16 + lane; \
        for (int rr = 0; rr < nr; ++rr) { \
            d_out_a8[(long)(row0 + rr) * (long)N + (long)col] = (char)0; \
            if (sg == 0 && lane == 0) d_out_sx[row0 + rr] = 1e-12f; \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const bool  use_w2d_g = (meta.gate_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const bool  use_w2d_u = (meta.up_flags   & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float k_h128_g  = XM_SW_3600_F32 * meta.gate_g * XM_INV_SQRT128; \
    const float k_h128_u  = XM_SW_3600_F32 * meta.up_g   * XM_INV_SQRT128; \
    __global const uchar  *w_base_g = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.gate_off; \
    __global const uchar  *w_base_u = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.up_off; \
    __global const half   *svh_g    = d_svh_all + (size_t)slot_e * (size_t)svh_stride; \
    __global const half   *svh_u    = svh_g + (size_t)N; \
    __global const ushort *suh_d    = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * K); \
    const int d_hin  = (int)((meta.down_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u); \
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u); \
    const int n_tile    = sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr_g = xm_sg_load_us8((__global const ushort *)(svh_g + hb_n0), lane); \
    const ushort8 svr_u = xm_sg_load_us8((__global const ushort *)(svh_u + hb_n0), lane); \
    const ushort8 sdr   = (d_usuh != 0) ? xm_sg_load_us8(suh_d + (size_t)hb_n0, lane) : (ushort8)(0x3F80u); \
    const float8 sd_v   = xm_mul_suh_f8((float8)(1.0f), sdr, d_usuh); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int r_blk = 0; r_blk < nr; r_blk += 16) { \
        const int row_b = row0 + r_blk; \
        const int nr_b  = min(nr - r_blk, 16); \
        int8 g0 = (int8)(0), g1 = (int8)(0); \
        KLOOP_MACRO(d_a8_g, w_base_g, use_w2d_g, g0, g1); \
        int8 u0 = (int8)(0), u1 = (int8)(0); \
        KLOOP_MACRO(d_a8_u, w_base_u, use_w2d_u, u0, u1); \
        XM_M16V_EPI8(g0, u0, 0, NHB); \
        XM_M16V_EPI8(g1, u1, 8, NHB); \
        if (r_blk + 16 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}

XM_DEFINE_VERIFY_M16_GUSU(xefitq_v4_moe_verify_m16_gusu_t512_k4, 4, 512, XM_M16V_KLOOP_K4)
XM_DEFINE_VERIFY_M16_GUSU(xefitq_v4_moe_verify_m16_gusu_t512_k3, 4, 512, XM_M16V_KLOOP_K3)
XM_DEFINE_VERIFY_M16_GUSU(xefitq_v4_moe_verify_m16_gusu_t256_k4, 2, 256, XM_M16V_KLOOP_K4)
XM_DEFINE_VERIFY_M16_GUSU(xefitq_v4_moe_verify_m16_gusu_t256_k3, 2, 256, XM_M16V_KLOOP_K3)

#undef XM_DEFINE_VERIFY_M16_GUSU
#undef XM_M16V_EPI8
#undef XM_M16V_KLOOP_K4
#undef XM_M16V_KLOOP_K3
#undef XM_M16V_DPAS
#undef XM_M16V_SLM_W8
#undef XM_M16V_USE_2DW

// ===========================================================================
// Wave 6: 256-GRF Record-Breaker M128 MoE Prefill (EXL3 Xe2 XMX principles)
//   - Direct-VNNI zero-shuffle K4/K3 0x3600 unpack (15 -> 2-3 shuffles, 0-ULP)
//   - K=64 single flat 2D block read (m32k16v2) + branchless 8-DPAS chains
//   - Transposed SLM STORE32 epilogue (4 barriers vs 48, exact FP32 H16+H8 = 0-ULP!)
//   - Fused Up+SiLU(gate)*up*suh_d+FWHT128+A8 row-quant (kills silu_actq_s8 + 1.33 GB DRAM!)
//   - T256 (32.5 KiB SLM, 2 WGs/XeCore) for Down/TP2 + T512 (64.5 KiB SLM) for Gate/Up
//   - Compiled ONLY in 256-GRF xefitq_v4_moe module (#ifndef XF_MOE_DECODE128_ONLY)
// ===========================================================================
#ifndef XF_MOE_DECODE128_ONLY

#ifdef XEFITQ_PORTABLE_CPU
#define XM_M128_USE_2DW 0
#define XM_M128_DPAS_X(XV_UNUSED, B0, B1, KT_BASE, ROFF, A0, A1, A2, A3) \
    do { \
        (A0) = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF) +  0, ((KT_BASE) + 0) << 4, (B0).lo, (B0).hi, (A0)); \
        (A1) = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF) +  8, ((KT_BASE) + 0) << 4, (B0).lo, (B0).hi, (A1)); \
        (A2) = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF) + 16, ((KT_BASE) + 0) << 4, (B0).lo, (B0).hi, (A2)); \
        (A3) = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF) + 24, ((KT_BASE) + 0) << 4, (B0).lo, (B0).hi, (A3)); \
        (A0) = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF) +  0, ((KT_BASE) + 2) << 4, (B1).lo, (B1).hi, (A0)); \
        (A1) = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF) +  8, ((KT_BASE) + 2) << 4, (B1).lo, (B1).hi, (A1)); \
        (A2) = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF) + 16, ((KT_BASE) + 2) << 4, (B1).lo, (B1).hi, (A2)); \
        (A3) = xm_cpu_dpas_col(d_a8, P, K, row0 + (ROFF) + 24, ((KT_BASE) + 2) << 4, (B1).lo, (B1).hi, (A3)); \
    } while (0)
#define XM_M128_DPAS_32R(KT_BASE, B0, B1, ROFF, A0, A1, A2, A3) \
    do { if ((ROFF) < nr) { XM_M128_DPAS_X(0, (B0), (B1), (KT_BASE), (ROFF), A0, A1, A2, A3); } } while (0)
#define XM_M128_PREFETCH_A_INIT() ((void)0)
#define XM_M128_PREFETCH_A(KT_POS) ((void)0)
#define XM_M128_STEP_K64(KT_BASE, R2, R3, UNPACK_FN, B0, B1) \
    do { \
        (B1) = (int8)(UNPACK_FN((R2), lane), UNPACK_FN((R3), lane)); \
        XM_M128_DPAS_X(0, (B0), (B1), (KT_BASE),  0, c0,  c1,  c2,  c3); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 32, c4,  c5,  c6,  c7); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 64, c8,  c9,  c10, c11); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 96, c12, c13, c14, c15); \
    } while (0)
#elif defined(XE_TARGET_DG2)
#define XM_M128_USE_2DW 0
#define XM_M128_DPAS_X(XV_UNUSED, B0, B1, KT_BASE, ROFF, A0, A1, A2, A3) \
    do { \
        const int _k0 = (KT_BASE) << 4; \
        const int _r0 = row0 + (ROFF); \
        const short8 _x00 = xm_load_a8_k32(d_a8, P, K, _r0 +  0, _k0, lane); \
        const short8 _x01 = xm_load_a8_k32(d_a8, P, K, _r0 +  8, _k0, lane); \
        const short8 _x02 = xm_load_a8_k32(d_a8, P, K, _r0 + 16, _k0, lane); \
        const short8 _x03 = xm_load_a8_k32(d_a8, P, K, _r0 + 24, _k0, lane); \
        (A0) = intel_sub_group_i8_i8_matrix_mad_k32(_x00, (B0), (A0)); \
        (A1) = intel_sub_group_i8_i8_matrix_mad_k32(_x01, (B0), (A1)); \
        (A2) = intel_sub_group_i8_i8_matrix_mad_k32(_x02, (B0), (A2)); \
        (A3) = intel_sub_group_i8_i8_matrix_mad_k32(_x03, (B0), (A3)); \
        const short8 _x10 = xm_load_a8_k32(d_a8, P, K, _r0 +  0, _k0 + 32, lane); \
        const short8 _x11 = xm_load_a8_k32(d_a8, P, K, _r0 +  8, _k0 + 32, lane); \
        const short8 _x12 = xm_load_a8_k32(d_a8, P, K, _r0 + 16, _k0 + 32, lane); \
        const short8 _x13 = xm_load_a8_k32(d_a8, P, K, _r0 + 24, _k0 + 32, lane); \
        (A0) = intel_sub_group_i8_i8_matrix_mad_k32(_x10, (B1), (A0)); \
        (A1) = intel_sub_group_i8_i8_matrix_mad_k32(_x11, (B1), (A1)); \
        (A2) = intel_sub_group_i8_i8_matrix_mad_k32(_x12, (B1), (A2)); \
        (A3) = intel_sub_group_i8_i8_matrix_mad_k32(_x13, (B1), (A3)); \
    } while (0)
#define XM_M128_DPAS_32R(KT_BASE, B0, B1, ROFF, A0, A1, A2, A3) \
    do { if ((ROFF) < nr) { XM_M128_DPAS_X(0, (B0), (B1), (KT_BASE), (ROFF), A0, A1, A2, A3); } } while (0)
#define XM_M128_PREFETCH_A_INIT() ((void)0)
#define XM_M128_PREFETCH_A(KT_POS) ((void)0)
#define XM_M128_STEP_K64(KT_BASE, R2, R3, UNPACK_FN, B0, B1) \
    do { \
        (B1) = (int8)(UNPACK_FN((R2), lane), UNPACK_FN((R3), lane)); \
        XM_M128_DPAS_X(0, (B0), (B1), (KT_BASE),  0, c0,  c1,  c2,  c3); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 32, c4,  c5,  c6,  c7); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 64, c8,  c9,  c10, c11); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 96, c12, c13, c14, c15); \
    } while (0)
#else
#define XM_M128_USE_2DW 1
#define XM_M128_DPAS_X(XV, B0, B1, KT_UNUSED, ROFF_UNUSED, A0, A1, A2, A3) \
    do { \
        (A0) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8((XV), 0), (B0), (A0)); \
        (A1) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8((XV), 1), (B0), (A1)); \
        (A2) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8((XV), 2), (B0), (A2)); \
        (A3) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8((XV), 3), (B0), (A3)); \
        (A0) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8((XV), 4), (B1), (A0)); \
        (A1) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8((XV), 5), (B1), (A1)); \
        (A2) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8((XV), 6), (B1), (A2)); \
        (A3) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8((XV), 7), (B1), (A3)); \
    } while (0)
#define XM_M128_DPAS_32R(KT_BASE, B0, B1, ROFF, A0, A1, A2, A3) \
    do { \
        if ((ROFF) < nr) { \
            const xm_ushort64 _x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
                (long)d_a8, K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0 + (ROFF))); \
            XM_M128_DPAS_X(_x, (B0), (B1), (KT_BASE), (ROFF), A0, A1, A2, A3); \
        } \
    } while (0)
#define XM_M128_PREFETCH_A_INIT() \
    do { \
        if (sg < 8 && ((sg & 3) * 32) < nr && (((sg >> 2) * 4) < k_tiles)) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)d_a8, K, P, K, (int2)(((sg >> 2) * 4) << 3, row0 + (sg & 3) * 32)); \
        } \
    } while (0)
#define XM_M128_PREFETCH_A(KT_POS) \
    do { \
        if (sg < 8 && ((sg & 3) * 32) < nr) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)d_a8, K, P, K, (int2)(((KT_POS) + ((sg >> 2) << 2)) << 3, row0 + (sg & 3) * 32)); \
        } \
    } while (0)
#define XM_M128_STEP_K64(KT_BASE, R2, R3, UNPACK_FN, B0, B1) \
    do { \
        const xm_ushort64 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)d_a8, K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0)); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 0), (B0), c0); \
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 1), (B0), c1); \
        c2 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 2), (B0), c2); \
        c3 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 3), (B0), c3); \
        (B1) = (int8)(UNPACK_FN((R2), lane), UNPACK_FN((R3), lane)); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 4), (B1), c0); \
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 5), (B1), c1); \
        c2 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 6), (B1), c2); \
        c3 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 7), (B1), c3); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 32, c4,  c5,  c6,  c7); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 64, c8,  c9,  c10, c11); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 96, c12, c13, c14, c15); \
    } while (0)
// Exact EXL3_U8_BLK_b8 pipelined K=64 W2D step:
//   unpack _b0 (free 32 GRFs!) -> load _x0 (overlaps _b1!) -> unpack _b1 -> in-place NEXT_W_STMT -> ALL 32 DPAS!
#define XM_M128_STEP_K64_W2D_K4(KT_BASE, WVEC, NEXT_W_STMT) \
    do { \
        const int8 _b0 = (int8)(xm_unpack_k4_raw((uint2)((WVEC).s0, (WVEC).s1), lane), \
                                xm_unpack_k4_raw((uint2)((WVEC).s2, (WVEC).s3), lane)); \
        const xm_ushort64 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)d_a8, K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0)); \
        const int8 _b1 = (int8)(xm_unpack_k4_raw((uint2)((WVEC).s4, (WVEC).s5), lane), \
                                xm_unpack_k4_raw((uint2)((WVEC).s6, (WVEC).s7), lane)); \
        NEXT_W_STMT; \
        XM_M128_DPAS_X(_x0, _b0, _b1, (KT_BASE), 0, c0, c1, c2, c3); \
        XM_M128_DPAS_32R((KT_BASE), _b0, _b1, 32, c4,  c5,  c6,  c7); \
        XM_M128_DPAS_32R((KT_BASE), _b0, _b1, 64, c8,  c9,  c10, c11); \
        XM_M128_DPAS_32R((KT_BASE), _b0, _b1, 96, c12, c13, c14, c15); \
    } while (0)
#define XM_M128_STEP_K64_W2D_K3(KT_BASE, W0, W1, W2, W3, W4, W5, NEXT_W_STMT) \
    do { \
        const int8 _b0 = xm_unpack_k3_pair_2d_s8((W0), (W1), (W2), lane); \
        const xm_ushort64 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)d_a8, K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0)); \
        const int8 _b1 = xm_unpack_k3_pair_2d_s8((W3), (W4), (W5), lane); \
        NEXT_W_STMT; \
        XM_M128_DPAS_X(_x0, _b0, _b1, (KT_BASE), 0, c0, c1, c2, c3); \
        XM_M128_DPAS_32R((KT_BASE), _b0, _b1, 32, c4,  c5,  c6,  c7); \
        XM_M128_DPAS_32R((KT_BASE), _b0, _b1, 64, c8,  c9,  c10, c11); \
        XM_M128_DPAS_32R((KT_BASE), _b0, _b1, 96, c12, c13, c14, c15); \
    } while (0)
#endif

#ifndef XEFITQ_PORTABLE_CPU
#define XM_M128_H16_ROW(ACC_I8, ROFF_R) \
    xm_fwht16_dpas_exact_i8((ACC_I8), h16_f16)
#else
#define XM_M128_H16_ROW(ACC_I8, ROFF_R) \
    xm_fwht16_fast_f8(convert_float8(ACC_I8), m1, m2, m4, m8)
#endif

#define XM_M128_STORE32(A0, A1, A2, A3, ROFF) \
    do { \
        if ((ROFF) < nr) { \
            { \
                const float8 _w0 = XM_M128_H16_ROW((A0), (ROFF) + 0); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][ 0][0], as_uint8(_w0)); \
            } \
            if ((ROFF) + 8 < nr) { \
                const float8 _w1 = XM_M128_H16_ROW((A1), (ROFF) + 8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][ 8][0], as_uint8(_w1)); \
            } \
            if ((ROFF) + 16 < nr) { \
                const float8 _w2 = XM_M128_H16_ROW((A2), (ROFF) + 16); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][16][0], as_uint8(_w2)); \
            } \
            if ((ROFF) + 24 < nr) { \
                const float8 _w3 = XM_M128_H16_ROW((A3), (ROFF) + 24); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][24][0], as_uint8(_w3)); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            const int _r0 = n_sg * 4; \
            if ((ROFF) + _r0 < nr) { \
                const float4 _sx = vload4(0, slm_sx + (ROFF) + _r0); \
                const float4 _s0 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][0][_r0][0])); \
                const float4 _s1 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][1][_r0][0])); \
                const float4 _s2 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][2][_r0][0])); \
                const float4 _s3 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][3][_r0][0])); \
                const float4 _s4 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][4][_r0][0])); \
                const float4 _s5 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][5][_r0][0])); \
                const float4 _s6 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][6][_r0][0])); \
                const float4 _s7 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][7][_r0][0])); \
                const float4 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                const float4 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                const float4 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                const float4 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                const float4 _y0 = (_b0 + _b4) * (_sx * sv0), _y1 = (_b1 + _b5) * (_sx * sv1); \
                const float4 _y2 = (_b2 + _b6) * (_sx * sv2), _y3 = (_b3 + _b7) * (_sx * sv3); \
                const float4 _y4 = (_b0 - _b4) * (_sx * sv4), _y5 = (_b1 - _b5) * (_sx * sv5); \
                const float4 _y6 = (_b2 - _b6) * (_sx * sv6), _y7 = (_b3 - _b7) * (_sx * sv7); \
                _Pragma("unroll") \
                for (int _rr = 0; _rr < 4; ++_rr) { \
                    const int _rl = (ROFF) + _r0 + _rr; \
                    if (_rl < nr) { \
                        const ushort8 _ob = (ushort8)( \
                            xm_f32_to_bf16_hw(_y0[_rr]), xm_f32_to_bf16_hw(_y1[_rr]), \
                            xm_f32_to_bf16_hw(_y2[_rr]), xm_f32_to_bf16_hw(_y3[_rr]), \
                            xm_f32_to_bf16_hw(_y4[_rr]), xm_f32_to_bf16_hw(_y5[_rr]), \
                            xm_f32_to_bf16_hw(_y6[_rr]), xm_f32_to_bf16_hw(_y7[_rr])); \
                        const long _dr = (d_perm != 0) ? (long)d_perm[row0 + _rl] : (long)(row0 + _rl); \
                        xm_sg_store_us8(Y_out + _dr * (long)N + (long)hb_n0, _ob, lane); \
                    } \
                } \
            } \
            if ((ROFF) + 32 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } while (0)

#define XM_M128_KLOOP_RAW(TW_WORDS, LOAD_FN, UNPACK_FN) \
    do { \
        const long tw_step = (long)n_tiles_n * (long)(TW_WORDS); \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * (long)(TW_WORDS); \
        XM_M128_PREFETCH_A_INIT(); \
        uint2 r0 = LOAD_FN(tw_p, lane); \
        uint2 r1 = LOAD_FN(tw_p + tw_step, lane); \
        uint2 r2 = LOAD_FN(tw_p + 2L * tw_step, lane); \
        uint2 r3 = LOAD_FN(tw_p + 3L * tw_step, lane); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 4) { \
            const int8 b0 = (int8)(UNPACK_FN(r0, lane), UNPACK_FN(r1, lane)); \
            uint2 nr0 = r0, nr1 = r1, nr2 = r2, nr3 = r3; \
            if (kt + 4 < k_tiles) { \
                __global const uint *tw_nxt = tw_p + (long)(kt + 4) * tw_step; \
                nr0 = LOAD_FN(tw_nxt, lane); \
                nr1 = LOAD_FN(tw_nxt + tw_step, lane); \
                nr2 = LOAD_FN(tw_nxt + 2L * tw_step, lane); \
                nr3 = LOAD_FN(tw_nxt + 3L * tw_step, lane); \
                if (((kt & 4) == 0) && (kt + 8 < k_tiles)) { XM_M128_PREFETCH_A(kt + 8); } \
            } \
            int8 b1; \
            XM_M128_STEP_K64(kt, r2, r3, UNPACK_FN, b0, b1); \
            r0 = nr0; r1 = nr1; r2 = nr2; r3 = nr3; \
        } \
    } while (0)

#if XM_M128_USE_2DW
#define XM_M128_KLOOP(TW_WORDS, LOAD_FN, UNPACK_FN) \
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
    int8 c8 = (int8)(0), c9 = (int8)(0), c10 = (int8)(0), c11 = (int8)(0); \
    int8 c12 = (int8)(0), c13 = (int8)(0), c14 = (int8)(0), c15 = (int8)(0); \
    if ((TW_WORDS) == 32 && use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = k_tiles * 2; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
        XM_M128_PREFETCH_A_INIT(); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            if (kt + 8 < k_tiles) { \
                const int _ny = (kt + 8) * 2; \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny + 8)); \
                XM_M128_PREFETCH_A(kt + 8); \
            } \
            uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2)); \
            XM_M128_STEP_K64_W2D_K4(kt,     _w, _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2 + 8))); \
            XM_M128_STEP_K64_W2D_K4(kt + 4, _w, (void)0); \
        } \
    } else if ((TW_WORDS) == 24 && use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = (k_tiles * 3) >> 1; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
        XM_M128_PREFETCH_A_INIT(); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            const int y0 = (kt >> 1) * 3; \
            if (kt + 8 < k_tiles) { \
                const int y_nxt = y0 + 12; \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, y_nxt)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, y_nxt + 8)); \
                XM_M128_PREFETCH_A(kt + 8); \
            } \
            const uint8 wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0)); \
            uint4 wb; \
            XM_M128_STEP_K64_W2D_K3(kt, wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0 + 8))); \
            XM_M128_STEP_K64_W2D_K3(kt + 4, wa.s6, wa.s7, wb.s0, wb.s1, wb.s2, wb.s3, (void)0); \
        } \
    } else { \
        XM_M128_KLOOP_RAW(TW_WORDS, LOAD_FN, UNPACK_FN); \
    }
#else
#define XM_M128_KLOOP(TW_WORDS, LOAD_FN, UNPACK_FN) \
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
    int8 c8 = (int8)(0), c9 = (int8)(0), c10 = (int8)(0), c11 = (int8)(0); \
    int8 c12 = (int8)(0), c13 = (int8)(0), c14 = (int8)(0), c15 = (int8)(0); \
    XM_M128_KLOOP_RAW(TW_WORDS, LOAD_FN, UNPACK_FN);
#endif

#ifndef XEFITQ_PORTABLE_CPU
#define XM_M128_H16_INIT() \
    const int8 h16_f16 = xm_build_h16_f16_unit(lane); \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u;
#else
#define XM_M128_H16_INIT() \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u;
#endif

#define XM_DEFINE_PRE_M128_PURE(KNAME, NHB, LOCAL_SZ, TILE_N, TW_WORDS, LOAD_FN, UNPACK_FN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(LOCAL_SZ, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global ushort                         *__restrict d_out, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   proj_base, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[NHB][8][32][16] __attribute__((aligned(64))); \
    __local float slm_sx[128] __attribute__((aligned(64))); \
    const int wg_x = (int)get_group_id(0); \
    const int t    = (int)get_group_id(1); \
    const int gz   = (int)get_group_id(2); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int hb   = sg >> 3; \
    const int n_sg = sg & 7; \
    const int pj   = proj_base + gz; \
    const int wg_n0 = wg_x * (TILE_N); \
    const int hb_n0 = wg_n0 + (hb << 7); \
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        if (pj == 2) { \
            const int col = wg_n0 + sg * 16 + lane; \
            if (col < N) { \
                for (int rr = 0; rr < nr; ++rr) { \
                    const int gm = row0 + rr; \
                    const long dr = (d_perm != 0) ? (long)d_perm[gm] : (long)gm; \
                    Y_out[dr * (long)N + (long)col] = (ushort)0; \
                } \
            } \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const uint  p_off   = (pj == 0) ? meta.gate_off   : ((pj == 1) ? meta.up_off   : meta.down_off); \
    const uint  p_flags = (pj == 0) ? meta.gate_flags : ((pj == 1) ? meta.up_flags : meta.down_flags); \
    if ((p_flags & XF_MOE_FLAG_EXACT_FP16) != 0u) return; \
    const bool  use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float p_g     = (pj == 0) ? meta.gate_g     : ((pj == 1) ? meta.up_g     : meta.down_g); \
    const float k_h128 = XM_SW_3600_F32 * p_g * XM_INV_SQRT128; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off; \
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local); \
    const int n_tile    = (wg_n0 >> 4) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M128_KLOOP(TW_WORDS, LOAD_FN, UNPACK_FN) \
    if (sg < 8) { \
        const int _r = sg * 16 + lane; \
        slm_sx[_r] = (_r < nr) ? (d_sx[row0 + _r] * k_h128) : 0.0f; \
    } \
    XM_M128_H16_INIT(); \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0), sv1 = (float)as_half(svr.s1); \
    const float sv2 = (float)as_half(svr.s2), sv3 = (float)as_half(svr.s3); \
    const float sv4 = (float)as_half(svr.s4), sv5 = (float)as_half(svr.s5); \
    const float sv6 = (float)as_half(svr.s6), sv7 = (float)as_half(svr.s7); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    XM_M128_STORE32(c0,  c1,  c2,  c3,   0); \
    XM_M128_STORE32(c4,  c5,  c6,  c7,  32); \
    XM_M128_STORE32(c8,  c9,  c10, c11, 64); \
    XM_M128_STORE32(c12, c13, c14, c15, 96); \
}

// 4 x 128M Pure Gate/Down Kernels (T512=64.5 KiB SLM for Gate/Down, T256=32.5 KiB SLM 2 WGs/XeCore for Down/TP2)
#if !defined(XE_TARGET_DG2)
XM_DEFINE_PRE_M128_PURE(xefitq_v4_moe_pre_m128_t512_k4, 4, 512, 512, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M128_PURE(xefitq_v4_moe_pre_m128_t512_k3, 4, 512, 512, 24, xm_load_k3_raw, xm_unpack_k3_raw)
#endif
XM_DEFINE_PRE_M128_PURE(xefitq_v4_moe_pre_m128_t256_k4, 2, 256, 256, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M128_PURE(xefitq_v4_moe_pre_m128_t256_k3, 2, 256, 256, 24, xm_load_k3_raw, xm_unpack_k3_raw)

// Wave 7 Strike 2: Fused Down + topk_w * y -> FP32 Global Atomic Scatter into [M, H] (eliminates d_exp_out_ DRAM!)
#define XM_M128_ATOMIC_STORE32(A0, A1, A2, A3, ROFF) \
    do { \
        if ((ROFF) < nr) { \
            { \
                const float8 _w0 = XM_M128_H16_ROW((A0), (ROFF) + 0); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][ 0][0], as_uint8(_w0)); \
            } \
            if ((ROFF) + 8 < nr) { \
                const float8 _w1 = XM_M128_H16_ROW((A1), (ROFF) + 8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][ 8][0], as_uint8(_w1)); \
            } \
            if ((ROFF) + 16 < nr) { \
                const float8 _w2 = XM_M128_H16_ROW((A2), (ROFF) + 16); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][16][0], as_uint8(_w2)); \
            } \
            if ((ROFF) + 24 < nr) { \
                const float8 _w3 = XM_M128_H16_ROW((A3), (ROFF) + 24); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][24][0], as_uint8(_w3)); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            const int _r0 = n_sg * 4; \
            if ((ROFF) + _r0 < nr) { \
                const float4 _sx = vload4(0, slm_sx + (ROFF) + _r0); \
                const float4 _s0 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][0][_r0][0])); \
                const float4 _s1 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][1][_r0][0])); \
                const float4 _s2 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][2][_r0][0])); \
                const float4 _s3 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][3][_r0][0])); \
                const float4 _s4 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][4][_r0][0])); \
                const float4 _s5 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][5][_r0][0])); \
                const float4 _s6 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][6][_r0][0])); \
                const float4 _s7 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][7][_r0][0])); \
                const float4 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                const float4 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                const float4 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                const float4 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                const float4 _y0 = (_b0 + _b4) * (_sx * sv0), _y1 = (_b1 + _b5) * (_sx * sv1); \
                const float4 _y2 = (_b2 + _b6) * (_sx * sv2), _y3 = (_b3 + _b7) * (_sx * sv3); \
                const float4 _y4 = (_b0 - _b4) * (_sx * sv4), _y5 = (_b1 - _b5) * (_sx * sv5); \
                const float4 _y6 = (_b2 - _b6) * (_sx * sv6), _y7 = (_b3 - _b7) * (_sx * sv7); \
                _Pragma("unroll") \
                for (int _rr = 0; _rr < 4; ++_rr) { \
                    const int _rl = (ROFF) + _r0 + _rr; \
                    if (_rl < nr) { \
                        const long _base = (long)slm_tok[_rl] * (long)N + (long)(hb_n0 + lane); \
                        xm_atomic_add_f32(d_acc_f32 + _base +   0, _y0[_rr]); \
                        xm_atomic_add_f32(d_acc_f32 + _base +  16, _y1[_rr]); \
                        xm_atomic_add_f32(d_acc_f32 + _base +  32, _y2[_rr]); \
                        xm_atomic_add_f32(d_acc_f32 + _base +  48, _y3[_rr]); \
                        xm_atomic_add_f32(d_acc_f32 + _base +  64, _y4[_rr]); \
                        xm_atomic_add_f32(d_acc_f32 + _base +  80, _y5[_rr]); \
                        xm_atomic_add_f32(d_acc_f32 + _base +  96, _y6[_rr]); \
                        xm_atomic_add_f32(d_acc_f32 + _base + 112, _y7[_rr]); \
                    } \
                } \
            } \
            if ((ROFF) + 32 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } while (0)

#define XM_DEFINE_PRE_M128_DOWN_ATOMIC(KNAME, NHB, LOCAL_SZ, TILE_N, TW_WORDS, LOAD_FN, UNPACK_FN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(LOCAL_SZ, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const float                    *__restrict d_topk_w, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global float                          *__restrict d_acc_f32, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   top_k, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[NHB][8][32][16] __attribute__((aligned(64))); \
    __local float slm_sx[128] __attribute__((aligned(64))); \
    __local int   slm_tok[128] __attribute__((aligned(64))); \
    const int wg_x = (int)get_group_id(0); \
    const int t    = (int)get_group_id(1); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int hb   = sg >> 3; \
    const int n_sg = sg & 7; \
    const int wg_n0 = wg_x * (TILE_N); \
    const int hb_n0 = wg_n0 + (hb << 7); \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) return; \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const bool  use_w2d = (meta.down_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float k_h128  = XM_SW_3600_F32 * meta.down_g * XM_INV_SQRT128; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.down_off; \
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(2 * I_local); \
    const int n_tile    = (wg_n0 >> 4) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M128_KLOOP(TW_WORDS, LOAD_FN, UNPACK_FN) \
    if (sg < 8) { \
        const int _r = sg * 16 + lane; \
        if (_r < nr) { \
            const int _p = d_perm[row0 + _r]; \
            slm_sx[_r]  = d_sx[row0 + _r] * k_h128 * d_topk_w[_p]; \
            slm_tok[_r] = _p / top_k; \
        } else { \
            slm_sx[_r]  = 0.0f; \
            slm_tok[_r] = 0; \
        } \
    } \
    XM_M128_H16_INIT(); \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0), sv1 = (float)as_half(svr.s1); \
    const float sv2 = (float)as_half(svr.s2), sv3 = (float)as_half(svr.s3); \
    const float sv4 = (float)as_half(svr.s4), sv5 = (float)as_half(svr.s5); \
    const float sv6 = (float)as_half(svr.s6), sv7 = (float)as_half(svr.s7); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    XM_M128_ATOMIC_STORE32(c0,  c1,  c2,  c3,   0); \
    XM_M128_ATOMIC_STORE32(c4,  c5,  c6,  c7,  32); \
    XM_M128_ATOMIC_STORE32(c8,  c9,  c10, c11, 64); \
    XM_M128_ATOMIC_STORE32(c12, c13, c14, c15, 96); \
}

XM_DEFINE_PRE_M128_DOWN_ATOMIC(xefitq_v4_moe_pre_m128_t256_down_atomic_k4, 2, 256, 256, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M128_DOWN_ATOMIC(xefitq_v4_moe_pre_m128_t256_down_atomic_k3, 2, 256, 256, 24, xm_load_k3_raw, xm_unpack_k3_raw)
#undef XM_DEFINE_PRE_M128_DOWN_ATOMIC
#undef XM_M128_ATOMIC_STORE32

// Fused Up + SiLU(gate)*bf16(up)*suh_d + FP16-DPAS FWHT128 + A8 Row-Quant
inline float xm_silu_mul_bf16(const ushort gr, const float up_f, const float sd_f) {
    const float g  = xm_bf16_to_f32(gr);
    const float uf = xm_bf16_to_f32(xm_f32_to_bf16_hw(up_f));
    const float af = xm_bf16_to_f32(xm_f32_to_bf16_hw((g * native_recip(1.0f + native_exp(-g))) * uf));
    return af * sd_f;
}

inline float8 xm_silu_fwht_row(
    __global const ushort *__restrict gate_row,
    const float8 y_row,
    const float8 sd_v,
    const uint m1, const uint m2, const uint m4, const uint m8,
    const int lane,
    float *out_mx
) {
    const ushort8 gr = xm_sg_load_us8(gate_row, lane);
    const float8 sv = (float8)(
        xm_silu_mul_bf16(gr.s0, y_row.s0, sd_v.s0), xm_silu_mul_bf16(gr.s1, y_row.s1, sd_v.s1),
        xm_silu_mul_bf16(gr.s2, y_row.s2, sd_v.s2), xm_silu_mul_bf16(gr.s3, y_row.s3, sd_v.s3),
        xm_silu_mul_bf16(gr.s4, y_row.s4, sd_v.s4), xm_silu_mul_bf16(gr.s5, y_row.s5, sd_v.s5),
        xm_silu_mul_bf16(gr.s6, y_row.s6, sd_v.s6), xm_silu_mul_bf16(gr.s7, y_row.s7, sd_v.s7));
    const float8 v = xm_fwht128_fp32(sv, m1, m2, m4, m8);
    const float mx = fmax(fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3))),
                          fmax(fmax(fabs(v.s4), fabs(v.s5)), fmax(fabs(v.s6), fabs(v.s7))));
    *out_mx = sub_group_reduce_max(mx);
    return v;
}
#define XM_SILU_FWHT_CALL(GP, YR, MX) xm_silu_fwht_row((GP), (YR), sd_v, m1, m2, m4, m8, lane, &(MX))

inline void xm_silu_quant_store_row(
    const float8 v,
    const float rmx_raw,
    __global char *__restrict dst_a8,
    __global float *__restrict dst_sx,
    const int hb,
    const int lane
) {
    const float rmx = rmx_raw;
    const bool ok = isfinite(rmx) && (rmx > 1e-12f);
    const float sc = ok ? fmax(rmx * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float is = ok ? (127.0f / rmx) : 0.0f;
    if (hb == 0 && lane == 0) *dst_sx = sc;
    const uchar8 ob = (uchar8)(
        (uchar)(as_uint(fma(ok ? v.s0 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s1 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s2 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s3 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s4 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s5 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s6 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s7 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu));
    xm_sg_store_uc8((__global uchar *)dst_a8, ob, lane);
}

#define XM_SILU_QSTORE_CALL(VV, RMX, OA, OS) xm_silu_quant_store_row((VV), (RMX), (OA), (OS), hb, lane)

// 16-row SLM epilogue (32 KiB SLM vs 64 KiB, 2 rows/SG across barrier -> half register pressure & I-cache!)
#define XM_M128_SILU_STORE16(A0, A1, ROFF, NHB) \
    do { \
        if ((ROFF) < nr) { \
            { \
                const float8 _w0 = XM_M128_H16_ROW((A0), (ROFF) + 0); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][0][0], as_uint8(_w0)); \
            } \
            if ((ROFF) + 8 < nr) { \
                const float8 _w1 = XM_M128_H16_ROW((A1), (ROFF) + 8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][8][0], as_uint8(_w1)); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            const int _r0  = n_sg * 2; \
            const int _rl0 = (ROFF) + _r0; \
            const bool _ok0 = (_rl0     < nr), _ok1 = (_rl0 + 1 < nr); \
            float8 _v0 = (float8)(0.0f), _v1 = (float8)(0.0f); \
            if (_ok0) { \
                const float2 _sx = vload2(0, slm_sx + (ROFF) + _r0); \
                const float2 _s0 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][0][_r0][0])); \
                const float2 _s1 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][1][_r0][0])); \
                const float2 _s2 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][2][_r0][0])); \
                const float2 _s3 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][3][_r0][0])); \
                const float2 _s4 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][4][_r0][0])); \
                const float2 _s5 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][5][_r0][0])); \
                const float2 _s6 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][6][_r0][0])); \
                const float2 _s7 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][7][_r0][0])); \
                const float2 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                const float2 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                const float2 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                const float2 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                const float2 _y0 = (_b0 + _b4) * (_sx * sv0), _y1 = (_b1 + _b5) * (_sx * sv1); \
                const float2 _y2 = (_b2 + _b6) * (_sx * sv2), _y3 = (_b3 + _b7) * (_sx * sv3); \
                const float2 _y4 = (_b0 - _b4) * (_sx * sv4), _y5 = (_b1 - _b5) * (_sx * sv5); \
                const float2 _y6 = (_b2 - _b6) * (_sx * sv6), _y7 = (_b3 - _b7) * (_sx * sv7); \
                float _mx; \
                _v0 = XM_SILU_FWHT_CALL(d_gate + (long)(row0 + _rl0) * (long)N + (long)hb_n0, \
                    (float8)(_y0.s0, _y1.s0, _y2.s0, _y3.s0, _y4.s0, _y5.s0, _y6.s0, _y7.s0), _mx); \
                if (lane == 0) slm_max[_r0 + 0][hb] = _mx; \
                if (_ok1) { \
                    _v1 = XM_SILU_FWHT_CALL(d_gate + (long)(row0 + _rl0 + 1) * (long)N + (long)hb_n0, \
                        (float8)(_y0.s1, _y1.s1, _y2.s1, _y3.s1, _y4.s1, _y5.s1, _y6.s1, _y7.s1), _mx); \
                    if (lane == 0) slm_max[_r0 + 1][hb] = _mx; \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (_ok0) { \
                float _rmx = slm_max[_r0 + 0][0]; \
                _Pragma("unroll") \
                for (int _b = 1; _b < (NHB); ++_b) _rmx = fmax(_rmx, slm_max[_r0 + 0][_b]); \
                XM_SILU_QSTORE_CALL(_v0, _rmx, d_out_a8 + (long)(row0 + _rl0) * (long)N + (long)hb_n0, d_out_sx + (row0 + _rl0)); \
            } \
            if (_ok1) { \
                float _rmx = slm_max[_r0 + 1][0]; \
                _Pragma("unroll") \
                for (int _b = 1; _b < (NHB); ++_b) _rmx = fmax(_rmx, slm_max[_r0 + 1][_b]); \
                XM_SILU_QSTORE_CALL(_v1, _rmx, d_out_a8 + (long)(row0 + _rl0 + 1) * (long)N + (long)hb_n0, d_out_sx + (row0 + _rl0 + 1)); \
            } \
        } \
    } while (0)

#define XM_DEFINE_PRE_M128_SILU(KNAME, NHB, LOCAL_SZ, TW_WORDS, LOAD_FN, UNPACK_FN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(LOCAL_SZ, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const ushort                   *__restrict d_suh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global const ushort                   *__restrict d_gate, \
    __global char                           *__restrict d_out_a8, \
    __global float                          *__restrict d_out_sx, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const uint  suh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[NHB][8][16][16] __attribute__((aligned(64))); \
    __local float slm_max[16][NHB] __attribute__((aligned(64))); \
    __local float slm_sx[128] __attribute__((aligned(64))); \
    const int t = (int)get_group_id(0); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int hb   = sg >> 3; \
    const int n_sg = sg & 7; \
    const int hb_n0 = hb << 7; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        const int col = sg * 16 + lane; \
        for (int rr = 0; rr < nr; ++rr) { \
            d_out_a8[(long)(row0 + rr) * (long)N + (long)col] = (char)0; \
            if (sg == 0 && lane == 0) d_out_sx[row0 + rr] = 1e-12f; \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const bool  use_w2d = (meta.up_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float k_h128  = XM_SW_3600_F32 * meta.up_g * XM_INV_SQRT128; \
    __global const uchar  *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.up_off; \
    __global const half   *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)N; \
    __global const ushort *suh_d  = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * K); \
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u); \
    const int n_tile    = sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M128_KLOOP(TW_WORDS, LOAD_FN, UNPACK_FN) \
    if (sg < 8) { \
        const int _r = sg * 16 + lane; \
        slm_sx[_r] = (_r < nr) ? (d_sx[row0 + _r] * k_h128) : 0.0f; \
    } \
    XM_M128_H16_INIT(); \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0), sv1 = (float)as_half(svr.s1); \
    const float sv2 = (float)as_half(svr.s2), sv3 = (float)as_half(svr.s3); \
    const float sv4 = (float)as_half(svr.s4), sv5 = (float)as_half(svr.s5); \
    const float sv6 = (float)as_half(svr.s6), sv7 = (float)as_half(svr.s7); \
    const ushort8 sdr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + (size_t)hb_n0, lane) : (ushort8)(0x3F80u); \
    const float8 sd_v = xm_mul_suh_f8((float8)(1.0f), sdr, d_usuh); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    XM_M128_SILU_STORE16(c0,  c1,    0, NHB); \
    XM_M128_SILU_STORE16(c2,  c3,   16, NHB); \
    XM_M128_SILU_STORE16(c4,  c5,   32, NHB); \
    XM_M128_SILU_STORE16(c6,  c7,   48, NHB); \
    XM_M128_SILU_STORE16(c8,  c9,   64, NHB); \
    XM_M128_SILU_STORE16(c10, c11,  80, NHB); \
    XM_M128_SILU_STORE16(c12, c13,  96, NHB); \
    XM_M128_SILU_STORE16(c14, c15, 112, NHB); \
}

// 4 x 128M Fused Up + SiLU + Down-Suh + FWHT128 + A8 Kernels
XM_DEFINE_PRE_M128_SILU(xefitq_v4_moe_pre_m128_t512_silu_k4, 4, 512, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M128_SILU(xefitq_v4_moe_pre_m128_t512_silu_k3, 4, 512, 24, xm_load_k3_raw, xm_unpack_k3_raw)
XM_DEFINE_PRE_M128_SILU(xefitq_v4_moe_pre_m128_t256_silu_k4, 2, 256, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M128_SILU(xefitq_v4_moe_pre_m128_t256_silu_k3, 2, 256, 24, xm_load_k3_raw, xm_unpack_k3_raw)

// ===========================================================================
// Wave 6b: 256-GRF Per-128-Group (g128) M64 MoE Prefill (0 B spill, W2D-native)
//   - Outer float8 f0..f7 (64 GRFs) + inner K=128 int8 c0..c7 (64 GRFs) = 128 GRFs
//     (exact same register budget as M128's 16 int8 -> 0 B spill on g21+g31!)
//   - Eliminates per-row A8 dynamic-range crush from continuous MoE |suh| & SiLU
//   - Fused Up+SiLU+Down-Suh+FWHT128+g128 A8 eliminates slm_max + 2nd barrier!
// ===========================================================================
inline float8 xm_load_sx8(__global const float *sxg, const int off, const int nr) {
    if (off + 8 <= nr) return vload8(0, sxg + off);
    if (off >= nr) return (float8)(0.0f);
    const int rem = nr - off;
    return (float8)(
        sxg[off + 0],
        (1 < rem) ? sxg[off + 1] : 0.0f,
        (2 < rem) ? sxg[off + 2] : 0.0f,
        (3 < rem) ? sxg[off + 3] : 0.0f,
        (4 < rem) ? sxg[off + 4] : 0.0f,
        (5 < rem) ? sxg[off + 5] : 0.0f,
        (6 < rem) ? sxg[off + 6] : 0.0f,
        (7 < rem) ? sxg[off + 7] : 0.0f);
}

inline void xm_silu_quant_store_row_g128(
    const float8 v,
    const float gmx_raw,
    __global char *__restrict dst_a8,
    __global float *__restrict dst_sx,
    const int lane
) {
    const float gmx = gmx_raw;
    const bool ok = isfinite(gmx) && (gmx > 1e-12f);
    const float sc = ok ? fmax(gmx * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float is = ok ? (127.0f / gmx) : 0.0f;
    if (lane == 0) *dst_sx = sc;
    const uchar8 ob = (uchar8)(
        (uchar)(as_uint(fma(ok ? v.s0 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s1 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s2 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s3 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s4 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s5 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s6 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu),
        (uchar)(as_uint(fma(ok ? v.s7 : 0.0f, is, XM_FP32_MAGIC_BIAS)) & 0xFFu));
    xm_sg_store_uc8((__global uchar *)dst_a8, ob, lane);
}

#if XM_M128_USE_2DW
#define XM_M64_PREFETCH_A_INIT() \
    do { \
        if (sg < 4 && ((sg & 1) * 32) < nr && (((sg >> 1) * 4) < k_tiles)) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)d_a8, K, P, K, (int2)(((sg >> 1) * 4) << 3, row0 + (sg & 1) * 32)); \
        } \
    } while (0)
#define XM_M64_PREFETCH_A(KT_POS) \
    do { \
        if (sg < 4 && ((sg & 1) * 32) < nr) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)d_a8, K, P, K, (int2)(((KT_POS) + ((sg >> 1) << 2)) << 3, row0 + (sg & 1) * 32)); \
        } \
    } while (0)
#define XM_M64_STEP_K64_W2D_K4(KT_BASE, WVEC, NEXT_W_STMT) \
    do { \
        const int8 _b0 = (int8)(xm_unpack_k4_raw((uint2)((WVEC).s0, (WVEC).s1), lane), \
                                xm_unpack_k4_raw((uint2)((WVEC).s2, (WVEC).s3), lane)); \
        const xm_ushort64 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)d_a8, K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0)); \
        const int8 _b1 = (int8)(xm_unpack_k4_raw((uint2)((WVEC).s4, (WVEC).s5), lane), \
                                xm_unpack_k4_raw((uint2)((WVEC).s6, (WVEC).s7), lane)); \
        NEXT_W_STMT; \
        XM_M128_DPAS_X(_x0, _b0, _b1, (KT_BASE), 0, c0, c1, c2, c3); \
        XM_M128_DPAS_32R((KT_BASE), _b0, _b1, 32, c4, c5, c6, c7); \
    } while (0)
#define XM_M64_STEP_K64_W2D_K3(KT_BASE, W0, W1, W2, W3, W4, W5, NEXT_W_STMT) \
    do { \
        const int8 _b0 = xm_unpack_k3_pair_2d_s8((W0), (W1), (W2), lane); \
        const xm_ushort64 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)d_a8, K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0)); \
        const int8 _b1 = xm_unpack_k3_pair_2d_s8((W3), (W4), (W5), lane); \
        NEXT_W_STMT; \
        XM_M128_DPAS_X(_x0, _b0, _b1, (KT_BASE), 0, c0, c1, c2, c3); \
        XM_M128_DPAS_32R((KT_BASE), _b0, _b1, 32, c4, c5, c6, c7); \
    } while (0)
#define XM_M64_STEP_K64_RAW(KT_BASE, R2, R3, UNPACK_FN, B0, B1) \
    do { \
        const xm_ushort64 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)d_a8, K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0)); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 0), (B0), c0); \
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 1), (B0), c1); \
        c2 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 2), (B0), c2); \
        c3 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 3), (B0), c3); \
        (B1) = (int8)(UNPACK_FN((R2), lane), UNPACK_FN((R3), lane)); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 4), (B1), c0); \
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 5), (B1), c1); \
        c2 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 6), (B1), c2); \
        c3 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 7), (B1), c3); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 32, c4, c5, c6, c7); \
    } while (0)
#else
#define XM_M64_PREFETCH_A_INIT() ((void)0)
#define XM_M64_PREFETCH_A(KT_POS) ((void)0)
#define XM_M64_STEP_K64_RAW(KT_BASE, R2, R3, UNPACK_FN, B0, B1) \
    do { \
        (B1) = (int8)(UNPACK_FN((R2), lane), UNPACK_FN((R3), lane)); \
        XM_M128_DPAS_X(0, (B0), (B1), (KT_BASE),  0, c0, c1, c2, c3); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 32, c4, c5, c6, c7); \
    } while (0)
#endif

#define XM_M64_G128_RESCALE(G_IDX) \
    do { \
        __global const float *_sxg = d_sx + (size_t)(G_IDX) * (size_t)P + (size_t)row0; \
        f0 = fma(convert_float8(c0), xm_load_sx8(_sxg,  0, nr), f0); \
        f1 = fma(convert_float8(c1), xm_load_sx8(_sxg,  8, nr), f1); \
        f2 = fma(convert_float8(c2), xm_load_sx8(_sxg, 16, nr), f2); \
        f3 = fma(convert_float8(c3), xm_load_sx8(_sxg, 24, nr), f3); \
        if (nr > 32) { \
            f4 = fma(convert_float8(c4), xm_load_sx8(_sxg, 32, nr), f4); \
            f5 = fma(convert_float8(c5), xm_load_sx8(_sxg, 40, nr), f5); \
            f6 = fma(convert_float8(c6), xm_load_sx8(_sxg, 48, nr), f6); \
            f7 = fma(convert_float8(c7), xm_load_sx8(_sxg, 56, nr), f7); \
        } \
    } while (0)

#define XM_M64_G128_KLOOP_RAW(TW_WORDS, LOAD_FN, UNPACK_FN) \
    do { \
        const long tw_step = (long)n_tiles_n * (long)(TW_WORDS); \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * (long)(TW_WORDS); \
        XM_M64_PREFETCH_A_INIT(); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            if (kt + 8 < k_tiles) { XM_M64_PREFETCH_A(kt + 8); } \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
            __global const uint *tw0 = tw_p + (long)kt * tw_step; \
            const int8 b00 = (int8)(UNPACK_FN(LOAD_FN(tw0, lane), lane), UNPACK_FN(LOAD_FN(tw0 + tw_step, lane), lane)); \
            int8 b01; \
            XM_M64_STEP_K64_RAW(kt, LOAD_FN(tw0 + 2L * tw_step, lane), LOAD_FN(tw0 + 3L * tw_step, lane), UNPACK_FN, b00, b01); \
            __global const uint *tw1 = tw0 + 4L * tw_step; \
            const int8 b10 = (int8)(UNPACK_FN(LOAD_FN(tw1, lane), lane), UNPACK_FN(LOAD_FN(tw1 + tw_step, lane), lane)); \
            int8 b11; \
            XM_M64_STEP_K64_RAW(kt + 4, LOAD_FN(tw1 + 2L * tw_step, lane), LOAD_FN(tw1 + 3L * tw_step, lane), UNPACK_FN, b10, b11); \
            XM_M64_G128_RESCALE(kt >> 3); \
        } \
    } while (0)

#if XM_M128_USE_2DW
#define XM_M64_G128_KLOOP(TW_WORDS, LOAD_FN, UNPACK_FN) \
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f); \
    float8 f4 = (float8)(0.0f), f5 = (float8)(0.0f), f6 = (float8)(0.0f), f7 = (float8)(0.0f); \
    if ((TW_WORDS) == 32 && use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = k_tiles * 2; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
        XM_M64_PREFETCH_A_INIT(); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            if (kt + 8 < k_tiles) { \
                const int _ny = (kt + 8) * 2; \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny + 8)); \
                XM_M64_PREFETCH_A(kt + 8); \
            } \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
            uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2)); \
            XM_M64_STEP_K64_W2D_K4(kt,     _w, _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2 + 8))); \
            XM_M64_STEP_K64_W2D_K4(kt + 4, _w, (void)0); \
            XM_M64_G128_RESCALE(kt >> 3); \
        } \
    } else if ((TW_WORDS) == 24 && use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = (k_tiles * 3) >> 1; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
        XM_M64_PREFETCH_A_INIT(); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            const int y0 = (kt >> 1) * 3; \
            if (kt + 8 < k_tiles) { \
                const int y_nxt = y0 + 12; \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, y_nxt)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, y_nxt + 8)); \
                XM_M64_PREFETCH_A(kt + 8); \
            } \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
            const uint8 wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0)); \
            uint4 wb; \
            XM_M64_STEP_K64_W2D_K3(kt, wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0 + 8))); \
            XM_M64_STEP_K64_W2D_K3(kt + 4, wa.s6, wa.s7, wb.s0, wb.s1, wb.s2, wb.s3, (void)0); \
            XM_M64_G128_RESCALE(kt >> 3); \
        } \
    } else { \
        XM_M64_G128_KLOOP_RAW(TW_WORDS, LOAD_FN, UNPACK_FN); \
    }
#else
#define XM_M64_G128_KLOOP(TW_WORDS, LOAD_FN, UNPACK_FN) \
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f); \
    float8 f4 = (float8)(0.0f), f5 = (float8)(0.0f), f6 = (float8)(0.0f), f7 = (float8)(0.0f); \
    XM_M64_G128_KLOOP_RAW(TW_WORDS, LOAD_FN, UNPACK_FN);
#endif

#define XM_M64_G128_STORE32(F0, F1, F2, F3, ROFF) \
    do { \
        if ((ROFF) < nr) { \
            { \
                const float8 _w0 = xm_fwht16_fast_f8((F0), m1, m2, m4, m8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][ 0][0], as_uint8(_w0)); \
            } \
            if ((ROFF) + 8 < nr) { \
                const float8 _w1 = xm_fwht16_fast_f8((F1), m1, m2, m4, m8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][ 8][0], as_uint8(_w1)); \
            } \
            if ((ROFF) + 16 < nr) { \
                const float8 _w2 = xm_fwht16_fast_f8((F2), m1, m2, m4, m8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][16][0], as_uint8(_w2)); \
            } \
            if ((ROFF) + 24 < nr) { \
                const float8 _w3 = xm_fwht16_fast_f8((F3), m1, m2, m4, m8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][24][0], as_uint8(_w3)); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            const int _r0 = n_sg * 4; \
            if ((ROFF) + _r0 < nr) { \
                const float4 _s0 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][0][_r0][0])); \
                const float4 _s1 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][1][_r0][0])); \
                const float4 _s2 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][2][_r0][0])); \
                const float4 _s3 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][3][_r0][0])); \
                const float4 _s4 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][4][_r0][0])); \
                const float4 _s5 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][5][_r0][0])); \
                const float4 _s6 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][6][_r0][0])); \
                const float4 _s7 = as_float4(intel_sub_group_block_read4((__local const uint *)&slm_epi[hb][7][_r0][0])); \
                const float4 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                const float4 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                const float4 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                const float4 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                const float4 _y0 = (_b0 + _b4) * sv0, _y1 = (_b1 + _b5) * sv1; \
                const float4 _y2 = (_b2 + _b6) * sv2, _y3 = (_b3 + _b7) * sv3; \
                const float4 _y4 = (_b0 - _b4) * sv4, _y5 = (_b1 - _b5) * sv5; \
                const float4 _y6 = (_b2 - _b6) * sv6, _y7 = (_b3 - _b7) * sv7; \
                _Pragma("unroll") \
                for (int _rr = 0; _rr < 4; ++_rr) { \
                    const int _rl = (ROFF) + _r0 + _rr; \
                    if (_rl < nr) { \
                        const ushort8 _ob = (ushort8)( \
                            xm_f32_to_bf16_hw(_y0[_rr]), xm_f32_to_bf16_hw(_y1[_rr]), \
                            xm_f32_to_bf16_hw(_y2[_rr]), xm_f32_to_bf16_hw(_y3[_rr]), \
                            xm_f32_to_bf16_hw(_y4[_rr]), xm_f32_to_bf16_hw(_y5[_rr]), \
                            xm_f32_to_bf16_hw(_y6[_rr]), xm_f32_to_bf16_hw(_y7[_rr])); \
                        const long _dr = (d_perm != 0) ? (long)d_perm[row0 + _rl] : (long)(row0 + _rl); \
                        xm_sg_store_us8(Y_out + _dr * (long)N + (long)hb_n0, _ob, lane); \
                    } \
                } \
            } \
            if ((ROFF) + 32 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } while (0)

#define XM_DEFINE_PRE_M64_G128_PURE(KNAME, NHB, LOCAL_SZ, TILE_N, TW_WORDS, LOAD_FN, UNPACK_FN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(LOCAL_SZ, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global ushort                         *__restrict d_out, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   proj_base, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[NHB][8][32][16] __attribute__((aligned(64))); \
    const int wg_x = (int)get_group_id(0); \
    const int t    = (int)get_group_id(1); \
    const int gz   = (int)get_group_id(2); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int hb   = sg >> 3; \
    const int n_sg = sg & 7; \
    const int pj   = proj_base + gz; \
    const int wg_n0 = wg_x * (TILE_N); \
    const int hb_n0 = wg_n0 + (hb << 7); \
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        if (pj == 2) { \
            const int col = wg_n0 + sg * 16 + lane; \
            if (col < N) { \
                for (int rr = 0; rr < nr; ++rr) { \
                    const int gm = row0 + rr; \
                    const long dr = (d_perm != 0) ? (long)d_perm[gm] : (long)gm; \
                    Y_out[dr * (long)N + (long)col] = (ushort)0; \
                } \
            } \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const uint  p_off   = (pj == 0) ? meta.gate_off   : ((pj == 1) ? meta.up_off   : meta.down_off); \
    const uint  p_flags = (pj == 0) ? meta.gate_flags : ((pj == 1) ? meta.up_flags : meta.down_flags); \
    if ((p_flags & XF_MOE_FLAG_EXACT_FP16) != 0u) return; \
    const bool  use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float p_g     = (pj == 0) ? meta.gate_g     : ((pj == 1) ? meta.up_g     : meta.down_g); \
    const float k_h128  = XM_SW_3600_F32 * p_g * XM_INV_SQRT128; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off; \
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local); \
    const int n_tile    = (wg_n0 >> 4) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M64_G128_KLOOP(TW_WORDS, LOAD_FN, UNPACK_FN) \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0) * k_h128, sv1 = (float)as_half(svr.s1) * k_h128; \
    const float sv2 = (float)as_half(svr.s2) * k_h128, sv3 = (float)as_half(svr.s3) * k_h128; \
    const float sv4 = (float)as_half(svr.s4) * k_h128, sv5 = (float)as_half(svr.s5) * k_h128; \
    const float sv6 = (float)as_half(svr.s6) * k_h128, sv7 = (float)as_half(svr.s7) * k_h128; \
    XM_M64_G128_STORE32(f0, f1, f2, f3,  0); \
    XM_M64_G128_STORE32(f4, f5, f6, f7, 32); \
}

#if !defined(XE_TARGET_DG2)
XM_DEFINE_PRE_M64_G128_PURE(xefitq_v4_moe_pre_m64_g128_t512_k4, 4, 512, 512, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M64_G128_PURE(xefitq_v4_moe_pre_m64_g128_t512_k3, 4, 512, 512, 24, xm_load_k3_raw, xm_unpack_k3_raw)
#endif
XM_DEFINE_PRE_M64_G128_PURE(xefitq_v4_moe_pre_m64_g128_t256_k4, 2, 256, 256, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M64_G128_PURE(xefitq_v4_moe_pre_m64_g128_t256_k3, 2, 256, 256, 24, xm_load_k3_raw, xm_unpack_k3_raw)

// Fused Up + SiLU(gate)*bf16(up)*suh_d + FWHT128 + g128 A8 Quant (0 slm_max, 1 barrier/chunk!)
#define XM_M64_G128_SILU_STORE16(F0, F1, ROFF) \
    do { \
        if ((ROFF) < nr) { \
            { \
                const float8 _w0 = xm_fwht16_fast_f8((F0), m1, m2, m4, m8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][0][0], as_uint8(_w0)); \
            } \
            if ((ROFF) + 8 < nr) { \
                const float8 _w1 = xm_fwht16_fast_f8((F1), m1, m2, m4, m8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][8][0], as_uint8(_w1)); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            const int _r0  = n_sg * 2; \
            const int _rl0 = (ROFF) + _r0; \
            const bool _ok0 = (_rl0     < nr), _ok1 = (_rl0 + 1 < nr); \
            if (_ok0) { \
                const float2 _s0 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][0][_r0][0])); \
                const float2 _s1 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][1][_r0][0])); \
                const float2 _s2 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][2][_r0][0])); \
                const float2 _s3 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][3][_r0][0])); \
                const float2 _s4 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][4][_r0][0])); \
                const float2 _s5 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][5][_r0][0])); \
                const float2 _s6 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][6][_r0][0])); \
                const float2 _s7 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][7][_r0][0])); \
                const float2 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                const float2 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                const float2 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                const float2 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                const float2 _y0 = (_b0 + _b4) * sv0, _y1 = (_b1 + _b5) * sv1; \
                const float2 _y2 = (_b2 + _b6) * sv2, _y3 = (_b3 + _b7) * sv3; \
                const float2 _y4 = (_b0 - _b4) * sv4, _y5 = (_b1 - _b5) * sv5; \
                const float2 _y6 = (_b2 - _b6) * sv6, _y7 = (_b3 - _b7) * sv7; \
                float _mx0; \
                const float8 _v0 = xm_silu_fwht_row(d_gate + (long)(row0 + _rl0) * (long)N + (long)hb_n0, \
                    (float8)(_y0.s0, _y1.s0, _y2.s0, _y3.s0, _y4.s0, _y5.s0, _y6.s0, _y7.s0), sd_v, m1, m2, m4, m8, lane, &_mx0); \
                xm_silu_quant_store_row_g128(_v0, _mx0, \
                    d_out_a8 + (long)(row0 + _rl0) * (long)N + (long)hb_n0, \
                    d_out_sx + (size_t)hb * (size_t)P + (size_t)(row0 + _rl0), lane); \
                if (_ok1) { \
                    float _mx1; \
                    const float8 _v1 = xm_silu_fwht_row(d_gate + (long)(row0 + _rl0 + 1) * (long)N + (long)hb_n0, \
                        (float8)(_y0.s1, _y1.s1, _y2.s1, _y3.s1, _y4.s1, _y5.s1, _y6.s1, _y7.s1), sd_v, m1, m2, m4, m8, lane, &_mx1); \
                    xm_silu_quant_store_row_g128(_v1, _mx1, \
                        d_out_a8 + (long)(row0 + _rl0 + 1) * (long)N + (long)hb_n0, \
                        d_out_sx + (size_t)hb * (size_t)P + (size_t)(row0 + _rl0 + 1), lane); \
                } \
            } \
            if ((ROFF) + 16 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } while (0)

#define XM_DEFINE_PRE_M64_G128_SILU(KNAME, NHB, LOCAL_SZ, TW_WORDS, LOAD_FN, UNPACK_FN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(LOCAL_SZ, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const ushort                   *__restrict d_suh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global const ushort                   *__restrict d_gate, \
    __global char                           *__restrict d_out_a8, \
    __global float                          *__restrict d_out_sx, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const uint  suh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[NHB][8][16][16] __attribute__((aligned(64))); \
    const int t = (int)get_group_id(0); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int hb   = sg >> 3; \
    const int n_sg = sg & 7; \
    const int hb_n0 = hb << 7; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        const int col = sg * 16 + lane; \
        for (int rr = 0; rr < nr; ++rr) { \
            d_out_a8[(long)(row0 + rr) * (long)N + (long)col] = (char)0; \
            if (n_sg == 0 && lane == 0) d_out_sx[(size_t)hb * (size_t)P + (size_t)(row0 + rr)] = 1e-12f; \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const bool  use_w2d = (meta.up_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float k_h128  = XM_SW_3600_F32 * meta.up_g * XM_INV_SQRT128; \
    __global const uchar  *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.up_off; \
    __global const half   *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)N; \
    __global const ushort *suh_d  = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * K); \
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u); \
    const int n_tile    = sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M64_G128_KLOOP(TW_WORDS, LOAD_FN, UNPACK_FN) \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0) * k_h128, sv1 = (float)as_half(svr.s1) * k_h128; \
    const float sv2 = (float)as_half(svr.s2) * k_h128, sv3 = (float)as_half(svr.s3) * k_h128; \
    const float sv4 = (float)as_half(svr.s4) * k_h128, sv5 = (float)as_half(svr.s5) * k_h128; \
    const float sv6 = (float)as_half(svr.s6) * k_h128, sv7 = (float)as_half(svr.s7) * k_h128; \
    const ushort8 sdr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + (size_t)hb_n0, lane) : (ushort8)(0x3F80u); \
    const float8 sd_v = xm_mul_suh_f8((float8)(1.0f), sdr, d_usuh); \
    XM_M64_G128_SILU_STORE16(f0, f1,  0); \
    XM_M64_G128_SILU_STORE16(f2, f3, 16); \
    XM_M64_G128_SILU_STORE16(f4, f5, 32); \
    XM_M64_G128_SILU_STORE16(f6, f7, 48); \
}

XM_DEFINE_PRE_M64_G128_SILU(xefitq_v4_moe_pre_m64_g128_t512_silu_k4, 4, 512, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M64_G128_SILU(xefitq_v4_moe_pre_m64_g128_t512_silu_k3, 4, 512, 24, xm_load_k3_raw, xm_unpack_k3_raw)
XM_DEFINE_PRE_M64_G128_SILU(xefitq_v4_moe_pre_m64_g128_t256_silu_k4, 2, 256, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M64_G128_SILU(xefitq_v4_moe_pre_m64_g128_t256_silu_k3, 2, 256, 24, xm_load_k3_raw, xm_unpack_k3_raw)

// Phase B3 Crown: Generic B16 [12..96] M=64 g128 prefill (pure + fused SiLU-ActQ)
// Closes Bypass #1 on 38/40 mixed-n16 Qwen4 MoE layers & natively supports 4-bucket Phase B1 slabs!
#define XM_M64_G128_FAST_BRANCH_RAW(TW_WORDS, LOAD_FN, UNPACK_FN) \
    { \
        const long _tw_step = (long)n_tiles_n * (long)(TW_WORDS); \
        __global const uint *_tw_p = (__global const uint *)w_base + (long)n_tile * (long)(TW_WORDS); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            if (kt + 8 < k_tiles) { XM_M64_PREFETCH_A(kt + 8); } \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int ksub = 0; ksub < 8; ksub += 4) { \
                __global const uint *_twc = _tw_p + (long)(kt + ksub) * _tw_step; \
                const int8 _b0 = (int8)(UNPACK_FN(LOAD_FN(_twc, lane), lane), \
                                        UNPACK_FN(LOAD_FN(_twc + _tw_step, lane), lane)); \
                const int8 _b1 = (int8)(UNPACK_FN(LOAD_FN(_twc + 2L * _tw_step, lane), lane), \
                                        UNPACK_FN(LOAD_FN(_twc + 3L * _tw_step, lane), lane)); \
                XM_M128_DPAS_32R(kt + ksub, _b0, _b1,  0, c0, c1, c2, c3); \
                XM_M128_DPAS_32R(kt + ksub, _b0, _b1, 32, c4, c5, c6, c7); \
            } \
            XM_M64_G128_RESCALE(kt >> 3); \
        } \
    }

#define XM_M64_G128_FAST_BRANCH_VNNI(TW_WORDS, UNPACK_FN) \
    { \
        const long _tw_step = (long)n_tiles_n * (long)(TW_WORDS); \
        __global const uint *_tw_p = (__global const uint *)w_base + (long)n_tile * (long)(TW_WORDS); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            if (kt + 8 < k_tiles) { XM_M64_PREFETCH_A(kt + 8); } \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int ksub = 0; ksub < 8; ksub += 4) { \
                __global const uint *_twc = _tw_p + (long)(kt + ksub) * _tw_step; \
                const int8 _b0 = (int8)(UNPACK_FN(_twc, lane), UNPACK_FN(_twc + _tw_step, lane)); \
                const int8 _b1 = (int8)(UNPACK_FN(_twc + 2L * _tw_step, lane), UNPACK_FN(_twc + 3L * _tw_step, lane)); \
                XM_M128_DPAS_32R(kt + ksub, _b0, _b1,  0, c0, c1, c2, c3); \
                XM_M128_DPAS_32R(kt + ksub, _b0, _b1, 32, c4, c5, c6, c7); \
            } \
            XM_M64_G128_RESCALE(kt >> 3); \
        } \
    }

#if XM_M128_USE_2DW
#define XM_M64_G128_GEN_K4_W2D() \
    if (use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = k_tiles * 2; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            if (kt + 8 < k_tiles) { \
                const int _ny = (kt + 8) * 2; \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny + 8)); \
                XM_M64_PREFETCH_A(kt + 8); \
            } \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
            uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2)); \
            XM_M64_STEP_K64_W2D_K4(kt,     _w, _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2 + 8))); \
            XM_M64_STEP_K64_W2D_K4(kt + 4, _w, (void)0); \
            XM_M64_G128_RESCALE(kt >> 3); \
        } \
    } else XM_M64_G128_FAST_BRANCH_RAW(32, xm_load_k4_raw, xm_unpack_k4_raw)
#define XM_M64_G128_GEN_K3_W2D() \
    if (use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = (k_tiles * 3) >> 1; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            const int y0 = (kt >> 1) * 3; \
            if (kt + 8 < k_tiles) { \
                const int y_nxt = y0 + 12; \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, y_nxt)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, y_nxt + 8)); \
                XM_M64_PREFETCH_A(kt + 8); \
            } \
            int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
            int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
            const uint8 wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0)); \
            uint4 wb; \
            XM_M64_STEP_K64_W2D_K3(kt, wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0 + 8))); \
            XM_M64_STEP_K64_W2D_K3(kt + 4, wa.s6, wa.s7, wb.s0, wb.s1, wb.s2, wb.s3, (void)0); \
            XM_M64_G128_RESCALE(kt >> 3); \
        } \
    } else XM_M64_G128_FAST_BRANCH_RAW(24, xm_load_k3_raw, xm_unpack_k3_raw)
#else
#define XM_M64_G128_GEN_K4_W2D() XM_M64_G128_FAST_BRANCH_RAW(32, xm_load_k4_raw, xm_unpack_k4_raw)
#define XM_M64_G128_GEN_K3_W2D() XM_M64_G128_FAST_BRANCH_RAW(24, xm_load_k3_raw, xm_unpack_k3_raw)
#endif

#define XM_M64_G128_KLOOP_GENERIC(N16_EXPR, M16_EXPR) \
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f); \
    float8 f4 = (float8)(0.0f), f5 = (float8)(0.0f), f6 = (float8)(0.0f), f7 = (float8)(0.0f); \
    { \
        const uint _n16 = (N16_EXPR); \
        const uint _m16 = (M16_EXPR); \
        XM_M64_PREFETCH_A_INIT(); \
        if (_n16 == 64u && _m16 == 0u) { \
            XM_M64_G128_GEN_K4_W2D() \
        } else if (_n16 == 48u && _m16 == 0u) { \
            XM_M64_G128_GEN_K3_W2D() \
        } else if (_n16 == 56u && _m16 == 0xAAAAu) { \
            XM_M64_G128_FAST_BRANCH_VNNI(28, xm_unpack_k3p5_vnni) \
        } else if (_n16 == 72u && _m16 == 0xAAAAu) { \
            XM_M64_G128_FAST_BRANCH_VNNI(36, xm_unpack_k4p5_vnni) \
        } else if (_n16 == 40u && _m16 == 0xAAAAu) { \
            XM_M64_G128_FAST_BRANCH_VNNI(20, xm_unpack_k2p5_vnni) \
        } else if (_n16 == 32u && _m16 == 0u) { \
            XM_M64_G128_FAST_BRANCH_VNNI(16, xm_unpack_k2_vnni) \
        } else if (_n16 == 24u && _m16 == 0xAAAAu) { \
            XM_M64_G128_FAST_BRANCH_VNNI(12, xm_unpack_k1p5_vnni) \
        } else if (_n16 == 16u && _m16 == 0u) { \
            XM_M64_G128_FAST_BRANCH_VNNI(8, xm_unpack_k1_vnni) \
        } else if (_n16 == 80u && _m16 == 0u) { \
            XM_M64_G128_FAST_BRANCH_VNNI(40, xm_unpack_k5_vnni) \
        } else if ((_n16 & 1u) == 0u) { \
            const uint _n32   = _n16 >> 1; \
            const uint _end_b = (uint)lane * _n16; \
            const uint _sb    = (_end_b < 16u) ? (_n16 * 16u + _end_b - 16u) : (_end_b - 16u); \
            const uint _u0i   = _sb >> 5; \
            const uint _u1i   = xm_wrap_idx(_u0i + 1u, _n32); \
            const uint _u2i   = xm_wrap_idx(_u1i + 1u, _n32); \
            const uint _u3i   = xm_wrap_idx(_u2i + 1u, _n32); \
            const uint _u4i   = xm_wrap_idx(_u3i + 1u, _n32); \
            const uint _boff  = _sb & 31u; \
            const uint _rsh   = (32u - _boff) & 31u; \
            const uint _nz    = (uint)(-(int)(_boff != 0u)); \
            uint _sp0, _sp1, _sp2, _sp3, _lom; \
            xm_prep_even_shifts(_n16, _m16, &_sp0, &_sp1, &_sp2, &_sp3, &_lom); \
            const long _tw_step = (long)n_tiles_n * (long)_n32; \
            __global const uint *_tw_p = (__global const uint *)w_base + (long)n_tile * (long)_n32; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                if (kt + 8 < k_tiles) { XM_M64_PREFETCH_A(kt + 8); } \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
                __attribute__((opencl_unroll_hint(1))) \
                for (int ksub = 0; ksub < 8; ksub += 4) { \
                    __global const uint *_twc = _tw_p + (long)(kt + ksub) * _tw_step; \
                    const int8 _b0 = (int8)( \
                        xm_unpack_even_fast_vnni(_twc,             _n16, _u0i, _u1i, _u2i, _u3i, _u4i, _boff, _rsh, _nz, _sp0, _sp1, _sp2, _sp3, _lom, lane), \
                        xm_unpack_even_fast_vnni(_twc + _tw_step,  _n16, _u0i, _u1i, _u2i, _u3i, _u4i, _boff, _rsh, _nz, _sp0, _sp1, _sp2, _sp3, _lom, lane)); \
                    const int8 _b1 = (int8)( \
                        xm_unpack_even_fast_vnni(_twc + 2L * _tw_step, _n16, _u0i, _u1i, _u2i, _u3i, _u4i, _boff, _rsh, _nz, _sp0, _sp1, _sp2, _sp3, _lom, lane), \
                        xm_unpack_even_fast_vnni(_twc + 3L * _tw_step, _n16, _u0i, _u1i, _u2i, _u3i, _u4i, _boff, _rsh, _nz, _sp0, _sp1, _sp2, _sp3, _lom, lane)); \
                    XM_M128_DPAS_32R(kt + ksub, _b0, _b1,  0, c0, c1, c2, c3); \
                    XM_M128_DPAS_32R(kt + ksub, _b0, _b1, 32, c4, c5, c6, c7); \
                } \
                XM_M64_G128_RESCALE(kt >> 3); \
            } \
        } else { \
            const uint _ka    = _n16 >> 4; \
            const uint _end_b = (uint)lane * _n16; \
            const uint _sb    = (_end_b < 16u) ? (_n16 * 16u + _end_b - 16u) : (_end_b - 16u); \
            const uint _w0i   = _sb >> 4; \
            const uint _boff  = _sb & 15u; \
            const uint _rsh   = (32u - _boff) & 31u; \
            const uint _nz    = (uint)(-(int)(_boff != 0u)); \
            const long _tw_step = (long)n_tiles_n * (long)_n16; \
            __global const ushort *_tw_p = (__global const ushort *)w_base + (long)n_tile * (long)_n16; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                if (kt + 8 < k_tiles) { XM_M64_PREFETCH_A(kt + 8); } \
                int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
                int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
                __attribute__((opencl_unroll_hint(1))) \
                for (int ksub = 0; ksub < 8; ksub += 4) { \
                    __global const ushort *_twc = _tw_p + (long)(kt + ksub) * _tw_step; \
                    const int8 _b0 = (int8)( \
                        xm_unpack_generic_u16_vnni(_twc,             _n16, _w0i, _boff, _rsh, _nz, _ka, _m16, lane), \
                        xm_unpack_generic_u16_vnni(_twc + _tw_step,  _n16, _w0i, _boff, _rsh, _nz, _ka, _m16, lane)); \
                    const int8 _b1 = (int8)( \
                        xm_unpack_generic_u16_vnni(_twc + 2L * _tw_step, _n16, _w0i, _boff, _rsh, _nz, _ka, _m16, lane), \
                        xm_unpack_generic_u16_vnni(_twc + 3L * _tw_step, _n16, _w0i, _boff, _rsh, _nz, _ka, _m16, lane)); \
                    XM_M128_DPAS_32R(kt + ksub, _b0, _b1,  0, c0, c1, c2, c3); \
                    XM_M128_DPAS_32R(kt + ksub, _b0, _b1, 32, c4, c5, c6, c7); \
                } \
                XM_M64_G128_RESCALE(kt >> 3); \
            } \
        } \
    }

#define XM_DEFINE_PRE_M64_G128_PURE_GEN(KNAME, NHB, LOCAL_SZ, TILE_N) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(LOCAL_SZ, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global ushort                         *__restrict d_out, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   proj_base, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[NHB][8][32][16] __attribute__((aligned(64))); \
    const int wg_x = (int)get_group_id(0); \
    const int t    = (int)get_group_id(1); \
    const int gz   = (int)get_group_id(2); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int hb   = sg >> 3; \
    const int n_sg = sg & 7; \
    const int pj   = proj_base + gz; \
    const int wg_n0 = wg_x * (TILE_N); \
    const int hb_n0 = wg_n0 + (hb << 7); \
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        if (pj == 2) { \
            const int col = wg_n0 + sg * 16 + lane; \
            if (col < N) { \
                for (int rr = 0; rr < nr; ++rr) { \
                    const int gm = row0 + rr; \
                    const long dr = (d_perm != 0) ? (long)d_perm[gm] : (long)gm; \
                    Y_out[dr * (long)N + (long)col] = (ushort)0; \
                } \
            } \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const uint  p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off); \
    const uint  p_n16   = (pj == 0) ? meta.gate_n16    : ((pj == 1) ? meta.up_n16    : meta.down_n16); \
    const uint  p_m16   = (pj == 0) ? meta.gate_mask16 : ((pj == 1) ? meta.up_mask16 : meta.down_mask16); \
    const uint  p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags); \
    if ((p_flags & XF_MOE_FLAG_EXACT_FP16) != 0u) return; \
    const bool  use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float p_g     = (pj == 0) ? meta.gate_g      : ((pj == 1) ? meta.up_g      : meta.down_g); \
    const float k_h128 = XM_SW_3600_F32 * p_g * XM_INV_SQRT128; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off; \
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local); \
    const int n_tile    = (wg_n0 >> 4) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M64_G128_KLOOP_GENERIC(p_n16, p_m16) \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0) * k_h128, sv1 = (float)as_half(svr.s1) * k_h128; \
    const float sv2 = (float)as_half(svr.s2) * k_h128, sv3 = (float)as_half(svr.s3) * k_h128; \
    const float sv4 = (float)as_half(svr.s4) * k_h128, sv5 = (float)as_half(svr.s5) * k_h128; \
    const float sv6 = (float)as_half(svr.s6) * k_h128, sv7 = (float)as_half(svr.s7) * k_h128; \
    XM_M64_G128_STORE32(f0, f1, f2, f3,  0); \
    XM_M64_G128_STORE32(f4, f5, f6, f7, 32); \
}

#define XM_DEFINE_PRE_M64_G128_SILU_GEN(KNAME, NHB, LOCAL_SZ) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(LOCAL_SZ, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const ushort                   *__restrict d_suh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global const ushort                   *__restrict d_gate, \
    __global char                           *__restrict d_out_a8, \
    __global float                          *__restrict d_out_sx, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const uint  suh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[NHB][8][16][16] __attribute__((aligned(64))); \
    const int t = (int)get_group_id(0); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int hb   = sg >> 3; \
    const int n_sg = sg & 7; \
    const int hb_n0 = hb << 7; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        const int col = sg * 16 + lane; \
        for (int rr = 0; rr < nr; ++rr) { \
            d_out_a8[(long)(row0 + rr) * (long)N + (long)col] = (char)0; \
            if (n_sg == 0 && lane == 0) d_out_sx[(size_t)hb * (size_t)P + (size_t)(row0 + rr)] = 1e-12f; \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const bool  use_w2d = (meta.up_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float k_h128 = XM_SW_3600_F32 * meta.up_g * XM_INV_SQRT128; \
    __global const uchar  *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.up_off; \
    __global const half   *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)N; \
    __global const ushort *suh_d  = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * K); \
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u); \
    const int n_tile    = sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M64_G128_KLOOP_GENERIC(meta.up_n16, meta.up_mask16) \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0) * k_h128, sv1 = (float)as_half(svr.s1) * k_h128; \
    const float sv2 = (float)as_half(svr.s2) * k_h128, sv3 = (float)as_half(svr.s3) * k_h128; \
    const float sv4 = (float)as_half(svr.s4) * k_h128, sv5 = (float)as_half(svr.s5) * k_h128; \
    const float sv6 = (float)as_half(svr.s6) * k_h128, sv7 = (float)as_half(svr.s7) * k_h128; \
    const ushort8 sdr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + (size_t)hb_n0, lane) : (ushort8)(0x3F80u); \
    const float8 sd_v = xm_mul_suh_f8((float8)(1.0f), sdr, d_usuh); \
    XM_M64_G128_SILU_STORE16(f0, f1,  0); \
    XM_M64_G128_SILU_STORE16(f2, f3, 16); \
    XM_M64_G128_SILU_STORE16(f4, f5, 32); \
    XM_M64_G128_SILU_STORE16(f6, f7, 48); \
}

#if !defined(XE_TARGET_DG2)
XM_DEFINE_PRE_M64_G128_PURE_GEN(xefitq_v4_moe_pre_m64_g128_t512_generic, 4, 512, 512)
#endif
XM_DEFINE_PRE_M64_G128_PURE_GEN(xefitq_v4_moe_pre_m64_g128_t256_generic, 2, 256, 256)
XM_DEFINE_PRE_M64_G128_SILU_GEN(xefitq_v4_moe_pre_m64_g128_t512_silu_generic, 4, 512)
XM_DEFINE_PRE_M64_G128_SILU_GEN(xefitq_v4_moe_pre_m64_g128_t256_silu_generic, 2, 256)

#undef XM_DEFINE_PRE_M64_G128_SILU_GEN
#undef XM_DEFINE_PRE_M64_G128_PURE_GEN
#undef XM_M64_G128_KLOOP_GENERIC
#undef XM_M64_G128_GEN_K3_W2D
#undef XM_M64_G128_GEN_K4_W2D
#undef XM_DEFINE_PRE_M64_G128_SILU
#undef XM_M64_G128_SILU_STORE16
#undef XM_DEFINE_PRE_M64_G128_PURE
#undef XM_M64_G128_STORE32
#undef XM_M64_G128_KLOOP
#undef XM_M64_G128_KLOOP_RAW
#undef XM_M64_G128_RESCALE
#undef XM_M64_STEP_K64_RAW
#if XM_M128_USE_2DW
#undef XM_M64_STEP_K64_W2D_K3
#undef XM_M64_STEP_K64_W2D_K4
#endif
#undef XM_M64_PREFETCH_A
#undef XM_M64_PREFETCH_A_INIT

// ===========================================================================
// Wave 7 Rocket A: 256-GRF M=64 Fused Gate+Up+SiLU+ActQ + M=64 Down Prefill
//   Eliminates d_exp_gu_ DRAM write + read (1.28 GB @ 2K / 2.56 GB @ 4K),
//   40 kernel launches/barriers, and M=128 zero-pad waste on avg_exp=64 tiles!
// ===========================================================================
inline float8 xm_silu_fwht_row_f8(
    const float8 g_row,
    const float8 u_row,
    const float8 sd_v,
    const uint m1, const uint m2, const uint m4, const uint m8,
    float *out_mx
) {
    const float8 sv = (float8)(
        xm_silu_mul_bf16(xm_f32_to_bf16_hw(g_row.s0), u_row.s0, sd_v.s0),
        xm_silu_mul_bf16(xm_f32_to_bf16_hw(g_row.s1), u_row.s1, sd_v.s1),
        xm_silu_mul_bf16(xm_f32_to_bf16_hw(g_row.s2), u_row.s2, sd_v.s2),
        xm_silu_mul_bf16(xm_f32_to_bf16_hw(g_row.s3), u_row.s3, sd_v.s3),
        xm_silu_mul_bf16(xm_f32_to_bf16_hw(g_row.s4), u_row.s4, sd_v.s4),
        xm_silu_mul_bf16(xm_f32_to_bf16_hw(g_row.s5), u_row.s5, sd_v.s5),
        xm_silu_mul_bf16(xm_f32_to_bf16_hw(g_row.s6), u_row.s6, sd_v.s6),
        xm_silu_mul_bf16(xm_f32_to_bf16_hw(g_row.s7), u_row.s7, sd_v.s7));
    const float8 v = xm_fwht128_fp32(sv, m1, m2, m4, m8);
    const float mx = fmax(fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3))),
                          fmax(fmax(fabs(v.s4), fabs(v.s5)), fmax(fabs(v.s6), fabs(v.s7))));
    *out_mx = sub_group_reduce_max(mx);
    return v;
}
#define XM_SILU_FWHT_F8_CALL(GR, UR, MX) xm_silu_fwht_row_f8((GR), (UR), sd_v, m1, m2, m4, m8, &(MX))

#if XM_M128_USE_2DW
#define XM_M64_PREFETCH_A_INIT(APTR) \
    do { \
        if (sg < 4 && ((sg & 1) * 32) < nr && (((sg >> 1) * 4) < k_tiles)) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)(APTR), K, P, K, (int2)(((sg >> 1) * 4) << 3, row0 + (sg & 1) * 32)); \
        } \
    } while (0)
#define XM_M64_PREFETCH_A(APTR, KT_POS) \
    do { \
        if (sg < 4 && ((sg & 1) * 32) < nr) { \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                (__global void *)(APTR), K, P, K, (int2)(((KT_POS) + ((sg >> 1) << 2)) << 3, row0 + (sg & 1) * 32)); \
        } \
    } while (0)
#define XM_M64_DPAS_32R(APTR, KT_BASE, B0, B1, ROFF, A0, A1, A2, A3) \
    do { \
        if ((ROFF) < nr) { \
            const xm_ushort64 _x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
                (long)(APTR), K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0 + (ROFF))); \
            XM_M128_DPAS_X(_x, (B0), (B1), (KT_BASE), (ROFF), A0, A1, A2, A3); \
        } \
    } while (0)
#define XM_M64_STEP_K64_W2D_K4(APTR, KT_BASE, WVEC, NEXT_W_STMT, A0, A1, A2, A3, A4, A5, A6, A7) \
    do { \
        const int8 _b0 = (int8)(xm_unpack_k4_raw((uint2)((WVEC).s0, (WVEC).s1), lane), \
                                xm_unpack_k4_raw((uint2)((WVEC).s2, (WVEC).s3), lane)); \
        const xm_ushort64 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)(APTR), K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0)); \
        const int8 _b1 = (int8)(xm_unpack_k4_raw((uint2)((WVEC).s4, (WVEC).s5), lane), \
                                xm_unpack_k4_raw((uint2)((WVEC).s6, (WVEC).s7), lane)); \
        NEXT_W_STMT; \
        XM_M128_DPAS_X(_x0, _b0, _b1, (KT_BASE), 0, A0, A1, A2, A3); \
        XM_M64_DPAS_32R((APTR), (KT_BASE), _b0, _b1, 32, A4, A5, A6, A7); \
    } while (0)
#define XM_M64_STEP_K64_W2D_K3(APTR, KT_BASE, W0, W1, W2, W3, W4, W5, NEXT_W_STMT, A0, A1, A2, A3, A4, A5, A6, A7) \
    do { \
        const int8 _b0 = xm_unpack_k3_pair_2d_s8((W0), (W1), (W2), lane); \
        const xm_ushort64 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)(APTR), K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0)); \
        const int8 _b1 = xm_unpack_k3_pair_2d_s8((W3), (W4), (W5), lane); \
        NEXT_W_STMT; \
        XM_M128_DPAS_X(_x0, _b0, _b1, (KT_BASE), 0, A0, A1, A2, A3); \
        XM_M64_DPAS_32R((APTR), (KT_BASE), _b0, _b1, 32, A4, A5, A6, A7); \
    } while (0)
#define XM_M64_STEP_K64_RAW(APTR, KT_BASE, R2, R3, UNPACK_FN, B0, B1, A0, A1, A2, A3, A4, A5, A6, A7) \
    do { \
        const xm_ushort64 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)(APTR), K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0)); \
        (A0) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 0), (B0), (A0)); \
        (A1) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 1), (B0), (A1)); \
        (A2) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 2), (B0), (A2)); \
        (A3) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 3), (B0), (A3)); \
        (B1) = (int8)(UNPACK_FN((R2), lane), UNPACK_FN((R3), lane)); \
        (A0) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 4), (B1), (A0)); \
        (A1) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 5), (B1), (A1)); \
        (A2) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 6), (B1), (A2)); \
        (A3) = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8(_x0, 7), (B1), (A3)); \
        XM_M64_DPAS_32R((APTR), (KT_BASE), (B0), (B1), 32, A4, A5, A6, A7); \
    } while (0)
#else
#define XM_M64_PREFETCH_A_INIT(APTR) ((void)0)
#define XM_M64_PREFETCH_A(APTR, KT_POS) ((void)0)
#define XM_M64_STEP_K64_RAW(APTR, KT_BASE, R2, R3, UNPACK_FN, B0, B1, A0, A1, A2, A3, A4, A5, A6, A7) \
    do { \
        __global const char *_saved_a8 = d_a8; \
        d_a8 = (APTR); \
        (B1) = (int8)(UNPACK_FN((R2), lane), UNPACK_FN((R3), lane)); \
        XM_M128_DPAS_X(0, (B0), (B1), (KT_BASE), 0, A0, A1, A2, A3); \
        XM_M128_DPAS_32R((KT_BASE), (B0), (B1), 32, A4, A5, A6, A7); \
        d_a8 = _saved_a8; \
    } while (0)
#endif

#define XM_M64_KLOOP_RAW_ACC(APTR, WBASE, TW_WORDS, LOAD_FN, UNPACK_FN, A0, A1, A2, A3, A4, A5, A6, A7) \
    do { \
        const long tw_step = (long)n_tiles_n * (long)(TW_WORDS); \
        __global const uint *tw_p = (__global const uint *)(WBASE) + (long)n_tile * (long)(TW_WORDS); \
        uint2 r0 = LOAD_FN(tw_p, lane); \
        uint2 r1 = LOAD_FN(tw_p + tw_step, lane); \
        int8 b0 = (int8)(UNPACK_FN(r0, lane), UNPACK_FN(r1, lane)); \
        int8 b1 = (int8)(0); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 4) { \
            const uint2 r2 = LOAD_FN(tw_p + 2 * tw_step, lane); \
            const uint2 r3 = LOAD_FN(tw_p + 3 * tw_step, lane); \
            XM_M64_STEP_K64_RAW((APTR), kt, r2, r3, UNPACK_FN, b0, b1, A0, A1, A2, A3, A4, A5, A6, A7); \
            tw_p += 4 * tw_step; \
            if (kt + 4 < k_tiles) { \
                r0 = LOAD_FN(tw_p, lane); \
                r1 = LOAD_FN(tw_p + tw_step, lane); \
                b0 = (int8)(UNPACK_FN(r0, lane), UNPACK_FN(r1, lane)); \
            } \
        } \
    } while (0)

#if XM_M128_USE_2DW
#define XM_M64_KLOOP_ACC(APTR, WBASE, USE_W2D, TW_WORDS, LOAD_FN, UNPACK_FN, A0, A1, A2, A3, A4, A5, A6, A7) \
    do { \
        if ((TW_WORDS) == 32 && (USE_W2D) && ((k_tiles & 7) == 0)) { \
            const int w_wb   = N * 4; \
            const int w_rows = k_tiles * 2; \
            const int w_x0   = n_tile * 16; \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)(WBASE), w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)(WBASE), w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
            XM_M64_PREFETCH_A_INIT(APTR); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                if (kt + 8 < k_tiles) { \
                    const int _ny = (kt + 8) * 2; \
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)(WBASE), w_wb, w_rows, w_wb, (int2)(w_x0, _ny)); \
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)(WBASE), w_wb, w_rows, w_wb, (int2)(w_x0, _ny + 8)); \
                    XM_M64_PREFETCH_A((APTR), kt + 8); \
                } \
                uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)(WBASE), w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2)); \
                XM_M64_STEP_K64_W2D_K4((APTR), kt,     _w, _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)(WBASE), w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2 + 8)), A0, A1, A2, A3, A4, A5, A6, A7); \
                XM_M64_STEP_K64_W2D_K4((APTR), kt + 4, _w, (void)0, A0, A1, A2, A3, A4, A5, A6, A7); \
            } \
        } else if ((TW_WORDS) == 24 && (USE_W2D) && ((k_tiles & 7) == 0)) { \
            const int w_wb   = N * 4; \
            const int w_rows = (k_tiles * 3) >> 1; \
            const int w_x0   = n_tile * 16; \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)(WBASE), w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)(WBASE), w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
            XM_M64_PREFETCH_A_INIT(APTR); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                const int y0 = (kt >> 1) * 3; \
                if (kt + 8 < k_tiles) { \
                    const int y_nxt = y0 + 12; \
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)(WBASE), w_wb, w_rows, w_wb, (int2)(w_x0, y_nxt)); \
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)(WBASE), w_wb, w_rows, w_wb, (int2)(w_x0, y_nxt + 8)); \
                    XM_M64_PREFETCH_A((APTR), kt + 8); \
                } \
                const uint8 wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)(WBASE), w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0)); \
                uint4 wb; \
                XM_M64_STEP_K64_W2D_K3((APTR), kt, wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1((long)(WBASE), w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0 + 8)), A0, A1, A2, A3, A4, A5, A6, A7); \
                XM_M64_STEP_K64_W2D_K3((APTR), kt + 4, wa.s6, wa.s7, wb.s0, wb.s1, wb.s2, wb.s3, (void)0, A0, A1, A2, A3, A4, A5, A6, A7); \
            } \
        } else { \
            XM_M64_KLOOP_RAW_ACC((APTR), (WBASE), TW_WORDS, LOAD_FN, UNPACK_FN, A0, A1, A2, A3, A4, A5, A6, A7); \
        } \
    } while (0)
#else
#define XM_M64_KLOOP_ACC(APTR, WBASE, USE_W2D, TW_WORDS, LOAD_FN, UNPACK_FN, A0, A1, A2, A3, A4, A5, A6, A7) \
    XM_M64_KLOOP_RAW_ACC((APTR), (WBASE), TW_WORDS, LOAD_FN, UNPACK_FN, A0, A1, A2, A3, A4, A5, A6, A7)
#endif

// M=64 Pure Down Kernel (T256 = 32.5 KiB SLM, 2 WGs/XeCore, 64 GRFs accumulators)
#define XM_DEFINE_PRE_M64_PURE(KNAME, NHB, LOCAL_SZ, TILE_N, TW_WORDS, LOAD_FN, UNPACK_FN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(LOCAL_SZ, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global ushort                         *__restrict d_out, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   proj_base, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[NHB][8][32][16] __attribute__((aligned(64))); \
    __local float slm_sx[64] __attribute__((aligned(64))); \
    const int wg_x = (int)get_group_id(0); \
    const int t    = (int)get_group_id(1); \
    const int gz   = (int)get_group_id(2); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int hb   = sg >> 3; \
    const int n_sg = sg & 7; \
    const int pj   = proj_base + gz; \
    const int wg_n0 = wg_x * (TILE_N); \
    const int hb_n0 = wg_n0 + (hb << 7); \
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        if (pj == 2) { \
            const int col = wg_n0 + sg * 16 + lane; \
            if (col < N) { \
                for (int rr = 0; rr < nr; ++rr) { \
                    const int gm = row0 + rr; \
                    const long dr = (d_perm != 0) ? (long)d_perm[gm] : (long)gm; \
                    Y_out[dr * (long)N + (long)col] = (ushort)0; \
                } \
            } \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const uint  p_off   = (pj == 0) ? meta.gate_off   : ((pj == 1) ? meta.up_off   : meta.down_off); \
    const uint  p_flags = (pj == 0) ? meta.gate_flags : ((pj == 1) ? meta.up_flags : meta.down_flags); \
    if ((p_flags & XF_MOE_FLAG_EXACT_FP16) != 0u) return; \
    const bool  use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float p_g     = (pj == 0) ? meta.gate_g     : ((pj == 1) ? meta.up_g     : meta.down_g); \
    const float k_h128 = XM_SW_3600_F32 * p_g * XM_INV_SQRT128; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off; \
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local); \
    const int n_tile    = (wg_n0 >> 4) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0); \
    XM_M64_KLOOP_ACC(d_a8, w_base, use_w2d, TW_WORDS, LOAD_FN, UNPACK_FN, c0, c1, c2, c3, c4, c5, c6, c7); \
    if (sg < 4) { \
        const int _r = sg * 16 + lane; \
        slm_sx[_r] = (_r < nr) ? (d_sx[row0 + _r] * k_h128) : 0.0f; \
    } \
    XM_M128_H16_INIT(); \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0), sv1 = (float)as_half(svr.s1); \
    const float sv2 = (float)as_half(svr.s2), sv3 = (float)as_half(svr.s3); \
    const float sv4 = (float)as_half(svr.s4), sv5 = (float)as_half(svr.s5); \
    const float sv6 = (float)as_half(svr.s6), sv7 = (float)as_half(svr.s7); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    XM_M128_STORE32(c0, c1, c2, c3,  0); \
    XM_M128_STORE32(c4, c5, c6, c7, 32); \
}

XM_DEFINE_PRE_M64_PURE(xefitq_v4_moe_pre_m64_t256_k4, 2, 256, 256, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M64_PURE(xefitq_v4_moe_pre_m64_t256_k3, 2, 256, 256, 24, xm_load_k3_raw, xm_unpack_k3_raw)

// M=64 Fused Gate + Up + SiLU + Down-Suh + FWHT128 + A8 Epilogue (reuses 32 KiB SLM across Gate -> Up!)
#define XM_M64_GUSU_STORE16(G0, G1, U0, U1, ROFF, NHB) \
    do { \
        if ((ROFF) < nr) { \
            const int _r0  = n_sg * 2; \
            const int _rl0 = (ROFF) + _r0; \
            const bool _ok0 = (_rl0     < nr), _ok1 = (_rl0 + 1 < nr); \
            float8 _gv0 = (float8)(0.0f), _gv1 = (float8)(0.0f); \
            { \
                const float8 _w0 = XM_M128_H16_ROW((G0), (ROFF) + 0); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][0][0], as_uint8(_w0)); \
            } \
            if ((ROFF) + 8 < nr) { \
                const float8 _w1 = XM_M128_H16_ROW((G1), (ROFF) + 8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][8][0], as_uint8(_w1)); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (_ok0) { \
                const float2 _sx = vload2(0, slm_sx_g + (ROFF) + _r0); \
                const float2 _s0 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][0][_r0][0])); \
                const float2 _s1 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][1][_r0][0])); \
                const float2 _s2 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][2][_r0][0])); \
                const float2 _s3 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][3][_r0][0])); \
                const float2 _s4 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][4][_r0][0])); \
                const float2 _s5 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][5][_r0][0])); \
                const float2 _s6 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][6][_r0][0])); \
                const float2 _s7 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][7][_r0][0])); \
                const float2 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                const float2 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                const float2 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                const float2 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                const float2 _y0 = (_b0 + _b4) * (_sx * (float)as_half(svr_g.s0)); \
                const float2 _y1 = (_b1 + _b5) * (_sx * (float)as_half(svr_g.s1)); \
                const float2 _y2 = (_b2 + _b6) * (_sx * (float)as_half(svr_g.s2)); \
                const float2 _y3 = (_b3 + _b7) * (_sx * (float)as_half(svr_g.s3)); \
                const float2 _y4 = (_b0 - _b4) * (_sx * (float)as_half(svr_g.s4)); \
                const float2 _y5 = (_b1 - _b5) * (_sx * (float)as_half(svr_g.s5)); \
                const float2 _y6 = (_b2 - _b6) * (_sx * (float)as_half(svr_g.s6)); \
                const float2 _y7 = (_b3 - _b7) * (_sx * (float)as_half(svr_g.s7)); \
                _gv0 = (float8)(_y0.s0, _y1.s0, _y2.s0, _y3.s0, _y4.s0, _y5.s0, _y6.s0, _y7.s0); \
                _gv1 = (float8)(_y0.s1, _y1.s1, _y2.s1, _y3.s1, _y4.s1, _y5.s1, _y6.s1, _y7.s1); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            { \
                const float8 _w0 = XM_M128_H16_ROW((U0), (ROFF) + 0); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][0][0], as_uint8(_w0)); \
            } \
            if ((ROFF) + 8 < nr) { \
                const float8 _w1 = XM_M128_H16_ROW((U1), (ROFF) + 8); \
                intel_sub_group_block_write8((__local uint *)&slm_epi[hb][n_sg][8][0], as_uint8(_w1)); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            float8 _v0 = (float8)(0.0f), _v1 = (float8)(0.0f); \
            if (_ok0) { \
                const float2 _sx = vload2(0, slm_sx_u + (ROFF) + _r0); \
                const float2 _s0 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][0][_r0][0])); \
                const float2 _s1 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][1][_r0][0])); \
                const float2 _s2 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][2][_r0][0])); \
                const float2 _s3 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][3][_r0][0])); \
                const float2 _s4 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][4][_r0][0])); \
                const float2 _s5 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][5][_r0][0])); \
                const float2 _s6 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][6][_r0][0])); \
                const float2 _s7 = as_float2(intel_sub_group_block_read2((__local const uint *)&slm_epi[hb][7][_r0][0])); \
                const float2 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                const float2 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                const float2 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                const float2 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                const float2 _y0 = (_b0 + _b4) * (_sx * (float)as_half(svr_u.s0)); \
                const float2 _y1 = (_b1 + _b5) * (_sx * (float)as_half(svr_u.s1)); \
                const float2 _y2 = (_b2 + _b6) * (_sx * (float)as_half(svr_u.s2)); \
                const float2 _y3 = (_b3 + _b7) * (_sx * (float)as_half(svr_u.s3)); \
                const float2 _y4 = (_b0 - _b4) * (_sx * (float)as_half(svr_u.s4)); \
                const float2 _y5 = (_b1 - _b5) * (_sx * (float)as_half(svr_u.s5)); \
                const float2 _y6 = (_b2 - _b6) * (_sx * (float)as_half(svr_u.s6)); \
                const float2 _y7 = (_b3 - _b7) * (_sx * (float)as_half(svr_u.s7)); \
                float _mx; \
                _v0 = XM_SILU_FWHT_F8_CALL(_gv0, (float8)(_y0.s0, _y1.s0, _y2.s0, _y3.s0, _y4.s0, _y5.s0, _y6.s0, _y7.s0), _mx); \
                if (lane == 0) slm_max[_r0 + 0][hb] = _mx; \
                if (_ok1) { \
                    _v1 = XM_SILU_FWHT_F8_CALL(_gv1, (float8)(_y0.s1, _y1.s1, _y2.s1, _y3.s1, _y4.s1, _y5.s1, _y6.s1, _y7.s1), _mx); \
                    if (lane == 0) slm_max[_r0 + 1][hb] = _mx; \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (_ok0) { \
                float _rmx = slm_max[_r0 + 0][0]; \
                _Pragma("unroll") \
                for (int _b = 1; _b < (NHB); ++_b) _rmx = fmax(_rmx, slm_max[_r0 + 0][_b]); \
                XM_SILU_QSTORE_CALL(_v0, _rmx, d_out_a8 + (long)(row0 + _rl0) * (long)N + (long)hb_n0, d_out_sx + (row0 + _rl0)); \
            } \
            if (_ok1) { \
                float _rmx = slm_max[_r0 + 1][0]; \
                _Pragma("unroll") \
                for (int _b = 1; _b < (NHB); ++_b) _rmx = fmax(_rmx, slm_max[_r0 + 1][_b]); \
                XM_SILU_QSTORE_CALL(_v1, _rmx, d_out_a8 + (long)(row0 + _rl0 + 1) * (long)N + (long)hb_n0, d_out_sx + (row0 + _rl0 + 1)); \
            } \
            if ((ROFF) + 16 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } while (0)

#define XM_DEFINE_PRE_M64_GUSU(KNAME, NHB, LOCAL_SZ, TW_WORDS, LOAD_FN, UNPACK_FN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(LOCAL_SZ, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const ushort                   *__restrict d_suh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const char                     *__restrict d_a8_g, \
    __global const float                    *__restrict d_sx_g, \
    __global const char                     *__restrict d_a8_u, \
    __global const float                    *__restrict d_sx_u, \
    __global char                           *__restrict d_out_a8, \
    __global float                          *__restrict d_out_sx, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const uint  suh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local float slm_epi[NHB][8][16][16] __attribute__((aligned(64))); \
    __local float slm_max[16][NHB] __attribute__((aligned(64))); \
    __local float slm_sx_g[64] __attribute__((aligned(64))); \
    __local float slm_sx_u[64] __attribute__((aligned(64))); \
    const int t = (int)get_group_id(0); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int hb   = sg >> 3; \
    const int n_sg = sg & 7; \
    const int hb_n0 = hb << 7; \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        const int col = sg * 16 + lane; \
        for (int rr = 0; rr < nr; ++rr) { \
            d_out_a8[(long)(row0 + rr) * (long)N + (long)col] = (char)0; \
            if (sg == 0 && lane == 0) d_out_sx[row0 + rr] = 1e-12f; \
        } \
        return; \
    } \
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e]; \
    const bool  use_w2d_g = (meta.gate_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const bool  use_w2d_u = (meta.up_flags   & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    const float k_h128_g  = XM_SW_3600_F32 * meta.gate_g * XM_INV_SQRT128; \
    const float k_h128_u  = XM_SW_3600_F32 * meta.up_g   * XM_INV_SQRT128; \
    __global const uchar  *w_base_g = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.gate_off; \
    __global const uchar  *w_base_u = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.up_off; \
    __global const half   *svh_g    = d_svh_all + (size_t)slot_e * (size_t)svh_stride; \
    __global const half   *svh_u    = svh_g + (size_t)N; \
    __global const ushort *suh_d    = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * K); \
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u); \
    const int n_tile    = sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    __global const char *d_a8 = d_a8_g; \
    int8 g0 = (int8)(0), g1 = (int8)(0), g2 = (int8)(0), g3 = (int8)(0); \
    int8 g4 = (int8)(0), g5 = (int8)(0), g6 = (int8)(0), g7 = (int8)(0); \
    XM_M64_KLOOP_ACC(d_a8_g, w_base_g, use_w2d_g, TW_WORDS, LOAD_FN, UNPACK_FN, g0, g1, g2, g3, g4, g5, g6, g7); \
    int8 u0 = (int8)(0), u1 = (int8)(0), u2 = (int8)(0), u3 = (int8)(0); \
    int8 u4 = (int8)(0), u5 = (int8)(0), u6 = (int8)(0), u7 = (int8)(0); \
    XM_M64_KLOOP_ACC(d_a8_u, w_base_u, use_w2d_u, TW_WORDS, LOAD_FN, UNPACK_FN, u0, u1, u2, u3, u4, u5, u6, u7); \
    (void)d_a8; \
    if (sg < 4) { \
        const int _r = sg * 16 + lane; \
        slm_sx_g[_r] = (_r < nr) ? (d_sx_g[row0 + _r] * k_h128_g) : 0.0f; \
        slm_sx_u[_r] = (_r < nr) ? (d_sx_u[row0 + _r] * k_h128_u) : 0.0f; \
    } \
    XM_M128_H16_INIT(); \
    const ushort8 svr_g = xm_sg_load_us8((__global const ushort *)(svh_g + hb_n0), lane); \
    const ushort8 svr_u = xm_sg_load_us8((__global const ushort *)(svh_u + hb_n0), lane); \
    const ushort8 sdr   = (d_usuh != 0) ? xm_sg_load_us8(suh_d + (size_t)hb_n0, lane) : (ushort8)(0x3F80u); \
    const float8 sd_v   = xm_mul_suh_f8((float8)(1.0f), sdr, d_usuh); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    XM_M64_GUSU_STORE16(g0, g1, u0, u1,  0, NHB); \
    XM_M64_GUSU_STORE16(g2, g3, u2, u3, 16, NHB); \
    XM_M64_GUSU_STORE16(g4, g5, u4, u5, 32, NHB); \
    XM_M64_GUSU_STORE16(g6, g7, u6, u7, 48, NHB); \
}

#if !defined(XE_TARGET_DG2)
XM_DEFINE_PRE_M64_GUSU(xefitq_v4_moe_pre_m64_t512_gusu_k4, 4, 512, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M64_GUSU(xefitq_v4_moe_pre_m64_t512_gusu_k3, 4, 512, 24, xm_load_k3_raw, xm_unpack_k3_raw)
#endif
XM_DEFINE_PRE_M64_GUSU(xefitq_v4_moe_pre_m64_t256_gusu_k4, 2, 256, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M64_GUSU(xefitq_v4_moe_pre_m64_t256_gusu_k3, 2, 256, 24, xm_load_k3_raw, xm_unpack_k3_raw)

#undef XM_DEFINE_PRE_M64_GUSU
#undef XM_M64_GUSU_STORE16
#undef XM_DEFINE_PRE_M64_PURE
#undef XM_M64_KLOOP_ACC
#undef XM_M64_KLOOP_RAW_ACC
#undef XM_M64_STEP_K64_RAW
#if XM_M128_USE_2DW
#undef XM_M64_STEP_K64_W2D_K3
#undef XM_M64_STEP_K64_W2D_K4
#undef XM_M64_DPAS_32R
#endif
#undef XM_M64_PREFETCH_A
#undef XM_M64_PREFETCH_A_INIT
#undef XM_DEFINE_PRE_M128_SILU
#undef XM_M128_SILU_STORE16
#undef XM_SILU_FWHT_CALL
#undef XM_SILU_QSTORE_CALL
#undef XM_DEFINE_PRE_M128_PURE
#undef XM_M128_H16_INIT
#undef XM_M128_KLOOP
#undef XM_M128_KLOOP_RAW
#undef XM_M128_STORE32
#undef XM_M128_H16_ROW
// ===========================================================================
// Wave 10B Rocket 1 (v4e): Zero-Spill Double-Overlapped Ping-Pong M192 g128
//   - Full _xa/_xb ping-pong m16k16v2 A-loads (_xb hidden behind _b0/_b1 DPAS,
//     next _xa hidden behind _b2/_b3 DPAS -> ~64-cycle latency hiding)
//   - Coalesced 1-cycle intel_sub_group_block_read XM_LOAD_SX16 (eliminates
//     12 scattered loads + 8 LICM-hoisted SIMD16 clamp vectors)
//   - Zero-GRF scalar-broadcast FMA (XM_G128_FMA_SXL) + local SLM overflow loop
//     (no _xa loop-carried PHI -> 0 spills on bmg_g21 & bmg_g31!)
//   - 3-phase sequential 64-row batched epilogue (1/3/5 barriers vs 25)
//   - Dual-row d_gate preload in UpSiLU + top_k==8 shift in DownAtomic
//   - 0-ULP bit-exact vs pre_m64_g128 on all projections + DownAtomic+Finish.
// ===========================================================================
#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2) && XM_M128_USE_2DW

typedef ushort __attribute__((ext_vector_type(32))) xm_ushort32;
xm_ushort32 __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);

#define XM_SHUF8_32(X, IDX) \
    as_short8((ushort8)( \
        (X)[(IDX)*8+0], (X)[(IDX)*8+1], (X)[(IDX)*8+2], (X)[(IDX)*8+3], \
        (X)[(IDX)*8+4], (X)[(IDX)*8+5], (X)[(IDX)*8+6], (X)[(IDX)*8+7]))

// Zero-stall 4-wide batched convert + scalar-broadcast FMA rescale for 16 rows:
//   Batching convert_float4 breaks IGC's single-register r6 reuse that serialized
//   all 16 rows with {F@1} RAW stalls (~106 F@1 stalls/kt -> 0!).
#define XM_G128_FMA_SXL(F0, F1, C0, C1, SXL_VAR) \
    do { \
        const float4 _fa = convert_float4((C0).lo); \
        (F0).s0 = fma(_fa.s0, sub_group_broadcast((SXL_VAR), 0),  (F0).s0); \
        (F0).s1 = fma(_fa.s1, sub_group_broadcast((SXL_VAR), 1),  (F0).s1); \
        (F0).s2 = fma(_fa.s2, sub_group_broadcast((SXL_VAR), 2),  (F0).s2); \
        (F0).s3 = fma(_fa.s3, sub_group_broadcast((SXL_VAR), 3),  (F0).s3); \
        const float4 _fb = convert_float4((C0).hi); \
        (F0).s4 = fma(_fb.s0, sub_group_broadcast((SXL_VAR), 4),  (F0).s4); \
        (F0).s5 = fma(_fb.s1, sub_group_broadcast((SXL_VAR), 5),  (F0).s5); \
        (F0).s6 = fma(_fb.s2, sub_group_broadcast((SXL_VAR), 6),  (F0).s6); \
        (F0).s7 = fma(_fb.s3, sub_group_broadcast((SXL_VAR), 7),  (F0).s7); \
        const float4 _fc = convert_float4((C1).lo); \
        (F1).s0 = fma(_fc.s0, sub_group_broadcast((SXL_VAR), 8),  (F1).s0); \
        (F1).s1 = fma(_fc.s1, sub_group_broadcast((SXL_VAR), 9),  (F1).s1); \
        (F1).s2 = fma(_fc.s2, sub_group_broadcast((SXL_VAR), 10), (F1).s2); \
        (F1).s3 = fma(_fc.s3, sub_group_broadcast((SXL_VAR), 11), (F1).s3); \
        const float4 _fd = convert_float4((C1).hi); \
        (F1).s4 = fma(_fd.s0, sub_group_broadcast((SXL_VAR), 12), (F1).s4); \
        (F1).s5 = fma(_fd.s1, sub_group_broadcast((SXL_VAR), 13), (F1).s5); \
        (F1).s6 = fma(_fd.s2, sub_group_broadcast((SXL_VAR), 14), (F1).s6); \
        (F1).s7 = fma(_fd.s3, sub_group_broadcast((SXL_VAR), 15), (F1).s7); \
    } while (0)

// Coalesced 1-cycle subgroup block read for 16 activation scales when tile is interior;
// 32-bit clamped fallback on final tile (eliminates 22 insns of 64-bit mul/macl/mach per pass).
#define XM_LOAD_SX16(ROFF) \
    (sx_safe \
        ? as_float(intel_sub_group_block_read((__global const uint *)(_sxg_base + row0 + (ROFF)))) \
        : _sxg_base[min(row0 + (ROFF) + lane, P - 1)])

// Private per-SG SLM overflow & 64-row epilogue layout:
//   4 chunks x (NHB*8 SGs) x 16 rows x 16 cols (uint) = NHB * 8192 uints
#define XM_M192_SLM_HI(NHB, CHUNK, SG, HALF8) \
    (&slm_raw[(CHUNK) * ((NHB) << 11) + ((SG) << 8) + ((HALF8) << 7)])
#define XM_M192_SLM_EPI_C(NHB, CHUNK, HB, NSG, ROW) \
    (&slm_raw[(CHUNK) * ((NHB) << 11) + ((HB) << 11) + ((NSG) << 8) + ((ROW) << 4)])

#define XM_M192_PREFETCH_A(NHB, KT_POS) \
    do { \
        if ((NHB) == 1) { \
            if (sg < 6 && ((sg << 5) < nr)) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                    (__global void *)d_a8, K, P, K, (int2)((KT_POS) << 3, row0 + (sg << 5))); \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                    (__global void *)d_a8, K, P, K, (int2)(((KT_POS) + 4) << 3, row0 + (sg << 5))); \
            } \
        } else { \
            if (sg < 12) { \
                const int _hk = (sg >= 6) ? 4 : 0; \
                const int _hr = (sg >= 6) ? ((sg - 6) << 5) : (sg << 5); \
                if (_hr < nr) { \
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                        (__global void *)d_a8, K, P, K, (int2)(((KT_POS) + _hk) << 3, row0 + _hr)); \
                } \
            } \
        } \
    } while (0)

// Zero-mov self-contained const-SSA pass (0 copy movs, 0 spills, 0 cross-pass hoisting):
//   - _x0 and _x1 are const xm_ushort32 SSA values -> 4+4 back-to-back Atomic DPAS!
//   - _sxl is loaded AFTER _b0/_b1 DPAS so it overlaps with _b2/_b3 DPAS (no sync.allrd before DPAS 0!)
#define XM_M192_PASS_LOCAL(KT_BASE, ROFF, F0, F1) \
    do { \
        const xm_ushort32 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2( \
            (long)d_a8, K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0 + (ROFF))); \
        const xm_ushort32 _x1 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2( \
            (long)d_a8, K - 1, P - 1, K - 1, (int2)(((KT_BASE) + 4) << 3, row0 + (ROFF))); \
        const float _sxl = XM_LOAD_SX16((ROFF)); \
        int8 _c0 = (int8)(0), _c1 = (int8)(0); \
        _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 0), _b0, _c0); \
        _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 1), _b0, _c1); \
        _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 2), _b1, _c0); \
        _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 3), _b1, _c1); \
        _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 0), _b2, _c0); \
        _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 1), _b2, _c1); \
        _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 2), _b3, _c0); \
        _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 3), _b3, _c1); \
        XM_G128_FMA_SXL((F0), (F1), _c0, _c1, _sxl); \
    } while (0)

#define XM_M192_SLM_LOOP(NHB, KT_BASE) \
    do { \
        if (nr > 128) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int _c = 0; _c < 4; ++_c) { \
                const int _roff = 128 + (_c << 4); \
                if (_roff >= nr) break; \
                const xm_ushort32 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2( \
                    (long)d_a8, K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0 + _roff)); \
                const xm_ushort32 _x1 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2( \
                    (long)d_a8, K - 1, P - 1, K - 1, (int2)(((KT_BASE) + 4) << 3, row0 + _roff)); \
                const float _sxl = XM_LOAD_SX16(_roff); \
                int8 _c0 = (int8)(0), _c1 = (int8)(0); \
                _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 0), _b0, _c0); \
                _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 1), _b0, _c1); \
                _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 2), _b1, _c0); \
                _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 3), _b1, _c1); \
                _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 0), _b2, _c0); \
                _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 1), _b2, _c1); \
                _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 2), _b3, _c0); \
                _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 3), _b3, _c1); \
                float8 _p0 = ((KT_BASE) != 0) ? as_float8(intel_sub_group_block_read8(XM_M192_SLM_HI((NHB), _c, sg, 0))) : (float8)(0.0f); \
                float8 _p1 = ((KT_BASE) != 0) ? as_float8(intel_sub_group_block_read8(XM_M192_SLM_HI((NHB), _c, sg, 1))) : (float8)(0.0f); \
                XM_G128_FMA_SXL(_p0, _p1, _c0, _c1, _sxl); \
                intel_sub_group_block_write8(XM_M192_SLM_HI((NHB), _c, sg, 0), as_uint8(_p0)); \
                intel_sub_group_block_write8(XM_M192_SLM_HI((NHB), _c, sg, 1), as_uint8(_p1)); \
            } \
        } \
    } while (0)

// Nested uniform nr chain: each pass is its own BB (prevents IGC cross-pass load hoisting)
// and uses const xm_ushort32 SSA values (zero copy movs, 4+4 Atomic DPAS per pass).
#define XM_M192_TAIL(NHB, KT_BASE) \
    do { \
        if (nr > 16) { \
            XM_M192_PASS_LOCAL((KT_BASE), 16, f2, f3); \
            if (nr > 32) { \
                XM_M192_PASS_LOCAL((KT_BASE), 32, f4, f5); \
                if (nr > 48) { \
                    XM_M192_PASS_LOCAL((KT_BASE), 48, f6, f7); \
                    if (nr > 64) { \
                        XM_M192_PASS_LOCAL((KT_BASE), 64, f8, f9); \
                        if (nr > 80) { \
                            XM_M192_PASS_LOCAL((KT_BASE), 80, f10, f11); \
                            if (nr > 96) { \
                                XM_M192_PASS_LOCAL((KT_BASE), 96, f12, f13); \
                                if (nr > 112) { \
                                    XM_M192_PASS_LOCAL((KT_BASE), 112, f14, f15); \
                                    XM_M192_SLM_LOOP((NHB), (KT_BASE)); \
                                } \
                            } \
                        } \
                    } \
                } \
            } \
        } \
    } while (0)

#define XM_M192_G128_KLOOP(NHB, TW_WORDS, LOAD_FN, UNPACK_FN) \
    float8 f0  = (float8)(0.0f), f1  = (float8)(0.0f), f2  = (float8)(0.0f), f3  = (float8)(0.0f); \
    float8 f4  = (float8)(0.0f), f5  = (float8)(0.0f), f6  = (float8)(0.0f), f7  = (float8)(0.0f); \
    float8 f8  = (float8)(0.0f), f9  = (float8)(0.0f), f10 = (float8)(0.0f), f11 = (float8)(0.0f); \
    float8 f12 = (float8)(0.0f), f13 = (float8)(0.0f), f14 = (float8)(0.0f), f15 = (float8)(0.0f); \
    const bool sx_safe = (row0 + 192 <= P); \
    if ((TW_WORDS) == 32 && use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = k_tiles * 2; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
        XM_M192_PREFETCH_A((NHB), 0); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            const uint8 _w0 = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2)); \
            const uint8 _w1 = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2 + 8)); \
            const xm_ushort32 _xa0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2((long)d_a8, K - 1, P - 1, K - 1, (int2)(kt << 3, row0)); \
            __global const float *_sxg_base = d_sx + (size_t)(kt >> 3) * (size_t)P; \
            const float _sxl0 = XM_LOAD_SX16(0); \
            if (kt + 8 < k_tiles) { \
                const int _ny = (kt + 8) * 2; \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny + 8)); \
                XM_M192_PREFETCH_A((NHB), kt + 8); \
            } \
            const int8 _b0 = (int8)(xm_unpack_k4_raw((uint2)(_w0.s0, _w0.s1), lane), xm_unpack_k4_raw((uint2)(_w0.s2, _w0.s3), lane)); \
            int8 _c0 = (int8)(0), _c1 = (int8)(0); \
            _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xa0, 0), _b0, _c0); \
            _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xa0, 1), _b0, _c1); \
            const int8 _b1 = (int8)(xm_unpack_k4_raw((uint2)(_w0.s4, _w0.s5), lane), xm_unpack_k4_raw((uint2)(_w0.s6, _w0.s7), lane)); \
            _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xa0, 2), _b1, _c0); \
            _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xa0, 3), _b1, _c1); \
            const xm_ushort32 _xb0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2((long)d_a8, K - 1, P - 1, K - 1, (int2)((kt + 4) << 3, row0)); \
            const int8 _b2 = (int8)(xm_unpack_k4_raw((uint2)(_w1.s0, _w1.s1), lane), xm_unpack_k4_raw((uint2)(_w1.s2, _w1.s3), lane)); \
            _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xb0, 0), _b2, _c0); \
            _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xb0, 1), _b2, _c1); \
            const int8 _b3 = (int8)(xm_unpack_k4_raw((uint2)(_w1.s4, _w1.s5), lane), xm_unpack_k4_raw((uint2)(_w1.s6, _w1.s7), lane)); \
            _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xb0, 2), _b3, _c0); \
            _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xb0, 3), _b3, _c1); \
            XM_G128_FMA_SXL(f0, f1, _c0, _c1, _sxl0); \
            XM_M192_TAIL((NHB), kt); \
        } \
    } else if ((TW_WORDS) == 24 && use_w2d && ((k_tiles & 7) == 0)) { \
        const int w_wb   = N * 4; \
        const int w_rows = (k_tiles * 3) >> 1; \
        const int w_x0   = n_tile * 16; \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
        XM_M192_PREFETCH_A((NHB), 0); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            const int y0 = (kt >> 1) * 3; \
            const uint8 _wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0)); \
            const uint4 _wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0 + 8)); \
            const xm_ushort32 _xa0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2((long)d_a8, K - 1, P - 1, K - 1, (int2)(kt << 3, row0)); \
            __global const float *_sxg_base = d_sx + (size_t)(kt >> 3) * (size_t)P; \
            const float _sxl0 = XM_LOAD_SX16(0); \
            if (kt + 8 < k_tiles) { \
                const int y_nxt = y0 + 12; \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, y_nxt)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, y_nxt + 8)); \
                XM_M192_PREFETCH_A((NHB), kt + 8); \
            } \
            const int8 _b0 = xm_unpack_k3_pair_2d_s8(_wa.s0, _wa.s1, _wa.s2, lane); \
            int8 _c0 = (int8)(0), _c1 = (int8)(0); \
            _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xa0, 0), _b0, _c0); \
            _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xa0, 1), _b0, _c1); \
            const int8 _b1 = xm_unpack_k3_pair_2d_s8(_wa.s3, _wa.s4, _wa.s5, lane); \
            _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xa0, 2), _b1, _c0); \
            _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xa0, 3), _b1, _c1); \
            const xm_ushort32 _xb0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2((long)d_a8, K - 1, P - 1, K - 1, (int2)((kt + 4) << 3, row0)); \
            const int8 _b2 = xm_unpack_k3_pair_2d_s8(_wa.s6, _wa.s7, _wb.s0, lane); \
            _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xb0, 0), _b2, _c0); \
            _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xb0, 1), _b2, _c1); \
            const int8 _b3 = xm_unpack_k3_pair_2d_s8(_wb.s1, _wb.s2, _wb.s3, lane); \
            _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xb0, 2), _b3, _c0); \
            _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_xb0, 3), _b3, _c1); \
            XM_G128_FMA_SXL(f0, f1, _c0, _c1, _sxl0); \
            XM_M192_TAIL((NHB), kt); \
        } \
    } else { \
        const long tw_step = (long)n_tiles_n * (long)(TW_WORDS); \
        __global const uint *tw_p = (__global const uint *)w_base + (long)n_tile * (long)(TW_WORDS); \
        XM_M192_PREFETCH_A((NHB), 0); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            if (kt + 8 < k_tiles) XM_M192_PREFETCH_A((NHB), kt + 8); \
            __global const uint *tw0 = tw_p + (long)kt * tw_step; \
            __global const float *_sxg_base = d_sx + (size_t)(kt >> 3) * (size_t)P; \
            const int8 _b0 = (int8)(UNPACK_FN(LOAD_FN(tw0, lane), lane), UNPACK_FN(LOAD_FN(tw0 + tw_step, lane), lane)); \
            const int8 _b1 = (int8)(UNPACK_FN(LOAD_FN(tw0 + 2L * tw_step, lane), lane), UNPACK_FN(LOAD_FN(tw0 + 3L * tw_step, lane), lane)); \
            const int8 _b2 = (int8)(UNPACK_FN(LOAD_FN(tw0 + 4L * tw_step, lane), lane), UNPACK_FN(LOAD_FN(tw0 + 5L * tw_step, lane), lane)); \
            const int8 _b3 = (int8)(UNPACK_FN(LOAD_FN(tw0 + 6L * tw_step, lane), lane), UNPACK_FN(LOAD_FN(tw0 + 7L * tw_step, lane), lane)); \
            XM_M192_PASS_LOCAL(kt, 0, f0, f1); \
            XM_M192_TAIL((NHB), kt); \
        } \
    }

// 64-row single-loop batched epilogue (1/3/5 barriers total)
#define XM_M192_EPI_H8_LOAD(NHB, CHUNK, _R0) \
    const float2 _s0 = as_float2(intel_sub_group_block_read2(XM_M192_SLM_EPI_C((NHB), (CHUNK), hb, 0, (_R0)))); \
    const float2 _s1 = as_float2(intel_sub_group_block_read2(XM_M192_SLM_EPI_C((NHB), (CHUNK), hb, 1, (_R0)))); \
    const float2 _s2 = as_float2(intel_sub_group_block_read2(XM_M192_SLM_EPI_C((NHB), (CHUNK), hb, 2, (_R0)))); \
    const float2 _s3 = as_float2(intel_sub_group_block_read2(XM_M192_SLM_EPI_C((NHB), (CHUNK), hb, 3, (_R0)))); \
    const float2 _s4 = as_float2(intel_sub_group_block_read2(XM_M192_SLM_EPI_C((NHB), (CHUNK), hb, 4, (_R0)))); \
    const float2 _s5 = as_float2(intel_sub_group_block_read2(XM_M192_SLM_EPI_C((NHB), (CHUNK), hb, 5, (_R0)))); \
    const float2 _s6 = as_float2(intel_sub_group_block_read2(XM_M192_SLM_EPI_C((NHB), (CHUNK), hb, 6, (_R0)))); \
    const float2 _s7 = as_float2(intel_sub_group_block_read2(XM_M192_SLM_EPI_C((NHB), (CHUNK), hb, 7, (_R0)))); \
    const float2 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
    const float2 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
    const float2 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
    const float2 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
    const float2 _y0 = (_b0 + _b4) * sv0, _y1 = (_b1 + _b5) * sv1; \
    const float2 _y2 = (_b2 + _b6) * sv2, _y3 = (_b3 + _b7) * sv3; \
    const float2 _y4 = (_b0 - _b4) * sv4, _y5 = (_b1 - _b5) * sv5; \
    const float2 _y6 = (_b2 - _b6) * sv6, _y7 = (_b3 - _b7) * sv7;

#define XM_M192_CONSUME_PURE(ROFF, _R0) \
    do { \
        const int _gm0 = row0 + (ROFF) + (_R0); \
        const long _dr0 = (d_perm != 0) ? (long)d_perm[_gm0] : (long)_gm0; \
        const ushort8 _ob0 = (ushort8)( \
            xm_f32_to_bf16_hw(_y0.s0), xm_f32_to_bf16_hw(_y1.s0), \
            xm_f32_to_bf16_hw(_y2.s0), xm_f32_to_bf16_hw(_y3.s0), \
            xm_f32_to_bf16_hw(_y4.s0), xm_f32_to_bf16_hw(_y5.s0), \
            xm_f32_to_bf16_hw(_y6.s0), xm_f32_to_bf16_hw(_y7.s0)); \
        xm_sg_store_us8(Y_out + _dr0 * (long)N + (long)hb_n0, _ob0, lane); \
        if ((ROFF) + (_R0) + 1 < nr) { \
            const int _gm1 = _gm0 + 1; \
            const long _dr1 = (d_perm != 0) ? (long)d_perm[_gm1] : (long)_gm1; \
            const ushort8 _ob1 = (ushort8)( \
                xm_f32_to_bf16_hw(_y0.s1), xm_f32_to_bf16_hw(_y1.s1), \
                xm_f32_to_bf16_hw(_y2.s1), xm_f32_to_bf16_hw(_y3.s1), \
                xm_f32_to_bf16_hw(_y4.s1), xm_f32_to_bf16_hw(_y5.s1), \
                xm_f32_to_bf16_hw(_y6.s1), xm_f32_to_bf16_hw(_y7.s1)); \
            xm_sg_store_us8(Y_out + _dr1 * (long)N + (long)hb_n0, _ob1, lane); \
        } \
    } while (0)

#define XM_M192_CONSUME_SILU(ROFF, _R0) \
    do { \
        const int _gm0 = row0 + (ROFF) + (_R0); \
        const bool _has1 = ((ROFF) + (_R0) + 1 < nr); \
        const ushort8 _gr0 = xm_sg_load_us8(d_gate + (long)_gm0 * (long)N + (long)hb_n0, lane); \
        const ushort8 _gr1 = _has1 ? xm_sg_load_us8(d_gate + (long)(_gm0 + 1) * (long)N + (long)hb_n0, lane) : (ushort8)(0); \
        { \
            const float8 _sv0 = (float8)( \
                xm_silu_mul_bf16(_gr0.s0, _y0.s0, sd_v.s0), xm_silu_mul_bf16(_gr0.s1, _y1.s0, sd_v.s1), \
                xm_silu_mul_bf16(_gr0.s2, _y2.s0, sd_v.s2), xm_silu_mul_bf16(_gr0.s3, _y3.s0, sd_v.s3), \
                xm_silu_mul_bf16(_gr0.s4, _y4.s0, sd_v.s4), xm_silu_mul_bf16(_gr0.s5, _y5.s0, sd_v.s5), \
                xm_silu_mul_bf16(_gr0.s6, _y6.s0, sd_v.s6), xm_silu_mul_bf16(_gr0.s7, _y7.s0, sd_v.s7)); \
            const float8 _v0 = xm_fwht128_fp32(_sv0, m1, m2, m4, m8); \
            const float _mx0 = sub_group_reduce_max(fmax(fmax(fmax(fabs(_v0.s0), fabs(_v0.s1)), fmax(fabs(_v0.s2), fabs(_v0.s3))), \
                                                         fmax(fmax(fabs(_v0.s4), fabs(_v0.s5)), fmax(fabs(_v0.s6), fabs(_v0.s7))))); \
            xm_silu_quant_store_row_g128(_v0, _mx0, \
                d_out_a8 + (long)_gm0 * (long)N + (long)hb_n0, \
                d_out_sx + (size_t)hb_global * (size_t)P + (size_t)_gm0, lane); \
        } \
        if (_has1) { \
            const int _gm1 = _gm0 + 1; \
            const float8 _sv1 = (float8)( \
                xm_silu_mul_bf16(_gr1.s0, _y0.s1, sd_v.s0), xm_silu_mul_bf16(_gr1.s1, _y1.s1, sd_v.s1), \
                xm_silu_mul_bf16(_gr1.s2, _y2.s1, sd_v.s2), xm_silu_mul_bf16(_gr1.s3, _y3.s1, sd_v.s3), \
                xm_silu_mul_bf16(_gr1.s4, _y4.s1, sd_v.s4), xm_silu_mul_bf16(_gr1.s5, _y5.s1, sd_v.s5), \
                xm_silu_mul_bf16(_gr1.s6, _y6.s1, sd_v.s6), xm_silu_mul_bf16(_gr1.s7, _y7.s1, sd_v.s7)); \
            const float8 _v1 = xm_fwht128_fp32(_sv1, m1, m2, m4, m8); \
            const float _mx1 = sub_group_reduce_max(fmax(fmax(fmax(fabs(_v1.s0), fabs(_v1.s1)), fmax(fabs(_v1.s2), fabs(_v1.s3))), \
                                                         fmax(fmax(fabs(_v1.s4), fabs(_v1.s5)), fmax(fabs(_v1.s6), fabs(_v1.s7))))); \
            xm_silu_quant_store_row_g128(_v1, _mx1, \
                d_out_a8 + (long)_gm1 * (long)N + (long)hb_n0, \
                d_out_sx + (size_t)hb_global * (size_t)P + (size_t)_gm1, lane); \
        } \
    } while (0)

#define XM_M192_CONSUME_DOWN_ATOMIC(ROFF, _R0) \
    do { \
        const int _gm0 = row0 + (ROFF) + (_R0); \
        const bool _has1 = ((ROFF) + (_R0) + 1 < nr); \
        const int _dr0 = d_perm[_gm0]; \
        const int _dr1 = _has1 ? d_perm[_gm0 + 1] : 0; \
        const int _tok0 = (top_k == 8) ? (_dr0 >> 3) : (_dr0 / top_k); \
        const int _tok1 = _has1 ? ((top_k == 8) ? (_dr1 >> 3) : (_dr1 / top_k)) : 0; \
        const float _wt0 = d_tw[_dr0]; \
        const float _wt1 = _has1 ? d_tw[_dr1] : 0.0f; \
        __global float *_dst0 = d_acc + (long)_tok0 * (long)N + (long)hb_n0 + (long)lane; \
        if (_has1) { \
            __global float *_dst1 = d_acc + (long)_tok1 * (long)N + (long)hb_n0 + (long)lane; \
            const float _a0 = _y0.s0 * _wt0, _b0 = _y0.s1 * _wt1; \
            const float _a1 = _y1.s0 * _wt0, _b1 = _y1.s1 * _wt1; \
            const float _a2 = _y2.s0 * _wt0, _b2 = _y2.s1 * _wt1; \
            const float _a3 = _y3.s0 * _wt0, _b3 = _y3.s1 * _wt1; \
            const float _a4 = _y4.s0 * _wt0, _b4 = _y4.s1 * _wt1; \
            const float _a5 = _y5.s0 * _wt0, _b5 = _y5.s1 * _wt1; \
            const float _a6 = _y6.s0 * _wt0, _b6 = _y6.s1 * _wt1; \
            const float _a7 = _y7.s0 * _wt0, _b7 = _y7.s1 * _wt1; \
            xm_atomic_add_f32(_dst0 +   0, _a0); xm_atomic_add_f32(_dst1 +   0, _b0); \
            xm_atomic_add_f32(_dst0 +  16, _a1); xm_atomic_add_f32(_dst1 +  16, _b1); \
            xm_atomic_add_f32(_dst0 +  32, _a2); xm_atomic_add_f32(_dst1 +  32, _b2); \
            xm_atomic_add_f32(_dst0 +  48, _a3); xm_atomic_add_f32(_dst1 +  48, _b3); \
            xm_atomic_add_f32(_dst0 +  64, _a4); xm_atomic_add_f32(_dst1 +  64, _b4); \
            xm_atomic_add_f32(_dst0 +  80, _a5); xm_atomic_add_f32(_dst1 +  80, _b5); \
            xm_atomic_add_f32(_dst0 +  96, _a6); xm_atomic_add_f32(_dst1 +  96, _b6); \
            xm_atomic_add_f32(_dst0 + 112, _a7); xm_atomic_add_f32(_dst1 + 112, _b7); \
        } else { \
            xm_atomic_add_f32(_dst0 +   0, _y0.s0 * _wt0); xm_atomic_add_f32(_dst0 +  16, _y1.s0 * _wt0); \
            xm_atomic_add_f32(_dst0 +  32, _y2.s0 * _wt0); xm_atomic_add_f32(_dst0 +  48, _y3.s0 * _wt0); \
            xm_atomic_add_f32(_dst0 +  64, _y4.s0 * _wt0); xm_atomic_add_f32(_dst0 +  80, _y5.s0 * _wt0); \
            xm_atomic_add_f32(_dst0 +  96, _y6.s0 * _wt0); xm_atomic_add_f32(_dst0 + 112, _y7.s0 * _wt0); \
        } \
    } while (0)

#define XM_M192_ST_FWHT16(NHB, CHUNK, F0, F1, ROFF) \
    do { \
        if ((ROFF) < nr) { \
            const float8 _w0 = xm_fwht16_fast_f8((F0), m1, m2, m4, m8); \
            intel_sub_group_block_write8(XM_M192_SLM_HI((NHB), (CHUNK), sg, 0), as_uint8(_w0)); \
            if ((ROFF) + 8 < nr) { \
                const float8 _w1 = xm_fwht16_fast_f8((F1), m1, m2, m4, m8); \
                intel_sub_group_block_write8(XM_M192_SLM_HI((NHB), (CHUNK), sg, 1), as_uint8(_w1)); \
            } \
        } \
    } while (0)

#define XM_M192_FLUSH_64(NHB, BASE_R, CONSUME_MACRO) \
    do { \
        const int _r0 = n_sg * 2; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int _c = 0; _c < 4; ++_c) { \
            const int _roff = (BASE_R) + (_c << 4); \
            if (_roff + _r0 >= nr) break; \
            XM_M192_EPI_H8_LOAD((NHB), _c, _r0); \
            CONSUME_MACRO(_roff, _r0); \
        } \
    } while (0)

// 3-phase sequential flush: cleanly kills f0..f7 before f8..f15 without loop PHIs.
#define XM_M192_FLUSH_ALL(NHB, CONSUME_MACRO) \
    do { \
        if (nr > 128) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int _c = 0; _c < 4; ++_c) { \
                const int _rf = 128 + (_c << 4); \
                if (_rf >= nr) break; \
                const float8 _w0 = xm_fwht16_fast_f8(as_float8(intel_sub_group_block_read8(XM_M192_SLM_HI((NHB), _c, sg, 0))), m1, m2, m4, m8); \
                intel_sub_group_block_write8(XM_M192_SLM_HI((NHB), _c, sg, 0), as_uint8(_w0)); \
                if (_rf + 8 < nr) { \
                    const float8 _w1 = xm_fwht16_fast_f8(as_float8(intel_sub_group_block_read8(XM_M192_SLM_HI((NHB), _c, sg, 1))), m1, m2, m4, m8); \
                    intel_sub_group_block_write8(XM_M192_SLM_HI((NHB), _c, sg, 1), as_uint8(_w1)); \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            XM_M192_FLUSH_64((NHB), 128, CONSUME_MACRO); \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
        XM_M192_ST_FWHT16((NHB), 0, f0, f1,  0); \
        XM_M192_ST_FWHT16((NHB), 1, f2, f3, 16); \
        XM_M192_ST_FWHT16((NHB), 2, f4, f5, 32); \
        XM_M192_ST_FWHT16((NHB), 3, f6, f7, 48); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        XM_M192_FLUSH_64((NHB), 0, CONSUME_MACRO); \
        if (nr > 64) { \
            barrier(CLK_LOCAL_MEM_FENCE); \
            XM_M192_ST_FWHT16((NHB), 0, f8,  f9,   64); \
            XM_M192_ST_FWHT16((NHB), 1, f10, f11,  80); \
            XM_M192_ST_FWHT16((NHB), 2, f12, f13,  96); \
            XM_M192_ST_FWHT16((NHB), 3, f14, f15, 112); \
            barrier(CLK_LOCAL_MEM_FENCE); \
            XM_M192_FLUSH_64((NHB), 64, CONSUME_MACRO); \
        } \
    } while (0)

#define XM_DEFINE_PRE_M192_G128_PURE(KNAME, NHB, WG_SIZE, TW_WORDS, LOAD_FN, UNPACK_FN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(WG_SIZE, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global ushort                         *__restrict d_out, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   proj_base, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local uint slm_raw[(NHB) * 8192] __attribute__((aligned(64))); \
    const int t = (int)get_group_id(1); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        const int gz = (int)get_group_id(2); \
        if (proj_base + gz == 2) { \
            __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
            const int col = (int)get_group_id(0) * ((NHB) << 7) + sg * 16 + lane; \
            for (int rr = 0; rr < nr; ++rr) { \
                const int gm = row0 + rr; \
                const long dr = (d_perm != 0) ? (long)d_perm[gm] : (long)gm; \
                Y_out[dr * (long)N + (long)col] = (ushort)0; \
            } \
        } \
        return; \
    } \
    const int pj0 = proj_base + (int)get_group_id(2); \
    const uint p_off   = (pj0 == 0) ? d_exp_meta[slot_e].gate_off   : ((pj0 == 1) ? d_exp_meta[slot_e].up_off   : d_exp_meta[slot_e].down_off); \
    const uint p_flags = (pj0 == 0) ? d_exp_meta[slot_e].gate_flags : ((pj0 == 1) ? d_exp_meta[slot_e].up_flags : d_exp_meta[slot_e].down_flags); \
    const bool use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off; \
    const int n_tile    = ((int)get_group_id(0) * ((NHB) << 3)) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M192_G128_KLOOP(NHB, TW_WORDS, LOAD_FN, UNPACK_FN) \
    const int gz = (int)get_group_id(2); \
    const int pj = proj_base + gz; \
    const int hb = sg >> 3; \
    const int n_sg = sg & 7; \
    const int hb_n0 = ((int)get_group_id(0) * (NHB) + hb) << 7; \
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
    const float p_g = (pj == 0) ? d_exp_meta[slot_e].gate_g : ((pj == 1) ? d_exp_meta[slot_e].up_g : d_exp_meta[slot_e].down_g); \
    const float k_h128 = XM_SW_3600_F32 * p_g * XM_INV_SQRT128; \
    __global const half *svh_p = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local); \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0) * k_h128, sv1 = (float)as_half(svr.s1) * k_h128; \
    const float sv2 = (float)as_half(svr.s2) * k_h128, sv3 = (float)as_half(svr.s3) * k_h128; \
    const float sv4 = (float)as_half(svr.s4) * k_h128, sv5 = (float)as_half(svr.s5) * k_h128; \
    const float sv6 = (float)as_half(svr.s6) * k_h128, sv7 = (float)as_half(svr.s7) * k_h128; \
    XM_M128_GEN_FLUSH_ALL(NHB, XM_M192_CONSUME_PURE); \
}

#define XM_DEFINE_PRE_M192_G128_SILU(KNAME, NHB, WG_SIZE, TW_WORDS, LOAD_FN, UNPACK_FN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(WG_SIZE, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const ushort                   *__restrict d_suh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global const ushort                   *__restrict d_gate, \
    __global char                           *__restrict d_out_a8, \
    __global float                          *__restrict d_out_sx, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const uint  suh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local uint slm_raw[(NHB) * 8192] __attribute__((aligned(64))); \
    const int t = (int)get_group_id(1); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        const int hb_g = (int)get_group_id(0) * (NHB) + (sg >> 3); \
        const int col = (int)get_group_id(0) * ((NHB) << 7) + sg * 16 + lane; \
        for (int rr = 0; rr < nr; ++rr) { \
            d_out_a8[(long)(row0 + rr) * (long)N + (long)col] = (char)0; \
            if ((sg & 7) == 0 && lane == 0) d_out_sx[(size_t)hb_g * (size_t)P + (size_t)(row0 + rr)] = 1e-12f; \
        } \
        return; \
    } \
    const bool use_w2d = (d_exp_meta[slot_e].up_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)d_exp_meta[slot_e].up_off; \
    const int n_tile    = ((int)get_group_id(0) * ((NHB) << 3)) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M192_G128_KLOOP(NHB, TW_WORDS, LOAD_FN, UNPACK_FN) \
    const int hb = sg >> 3; \
    const int n_sg = sg & 7; \
    const int hb_global = (int)get_group_id(0) * (NHB) + hb; \
    const int hb_n0 = hb_global << 7; \
    const float k_h128 = XM_SW_3600_F32 * d_exp_meta[slot_e].up_g * XM_INV_SQRT128; \
    __global const half   *svh_p = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)N; \
    __global const ushort *suh_d = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * K); \
    const int d_usuh = (int)((d_exp_meta[slot_e].down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u); \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0) * k_h128, sv1 = (float)as_half(svr.s1) * k_h128; \
    const float sv2 = (float)as_half(svr.s2) * k_h128, sv3 = (float)as_half(svr.s3) * k_h128; \
    const float sv4 = (float)as_half(svr.s4) * k_h128, sv5 = (float)as_half(svr.s5) * k_h128; \
    const float sv6 = (float)as_half(svr.s6) * k_h128, sv7 = (float)as_half(svr.s7) * k_h128; \
    const ushort8 sdr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + (size_t)hb_n0, lane) : (ushort8)(0x3F80u); \
    const float8 sd_v = xm_mul_suh_f8((float8)(1.0f), sdr, d_usuh); \
    XM_M128_GEN_FLUSH_ALL(NHB, XM_M192_CONSUME_SILU); \
}

#define XM_DEFINE_PRE_M192_G128_DOWN_ATOMIC(KNAME, NHB, WG_SIZE, TW_WORDS, LOAD_FN, UNPACK_FN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(WG_SIZE, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const float                    *__restrict d_tw, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global float                          *__restrict d_acc, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   top_k, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local uint slm_raw[(NHB) * 8192] __attribute__((aligned(64))); \
    const int t = (int)get_group_id(1); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) return; \
    const bool use_w2d = (d_exp_meta[slot_e].down_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)d_exp_meta[slot_e].down_off; \
    const int n_tile    = ((int)get_group_id(0) * ((NHB) << 3)) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M192_G128_KLOOP(NHB, TW_WORDS, LOAD_FN, UNPACK_FN) \
    const int hb = sg >> 3; \
    const int n_sg = sg & 7; \
    const int hb_n0 = ((int)get_group_id(0) * (NHB) + hb) << 7; \
    const float k_h128 = XM_SW_3600_F32 * d_exp_meta[slot_e].down_g * XM_INV_SQRT128; \
    __global const half *svh_p = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(2 * I_local); \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0) * k_h128, sv1 = (float)as_half(svr.s1) * k_h128; \
    const float sv2 = (float)as_half(svr.s2) * k_h128, sv3 = (float)as_half(svr.s3) * k_h128; \
    const float sv4 = (float)as_half(svr.s4) * k_h128, sv5 = (float)as_half(svr.s5) * k_h128; \
    const float sv6 = (float)as_half(svr.s6) * k_h128, sv7 = (float)as_half(svr.s7) * k_h128; \
    XM_M192_FLUSH_ALL(NHB, XM_M192_CONSUME_DOWN_ATOMIC); \
}

inline int4 xm_unpack_even_le80_vnni(
    __global const uint *__restrict tw32,
    const uint n16, const uint m16, const int lane
) {
    const uint n32   = n16 >> 1;
    const uint end_b = (uint)lane * n16;
    const uint sb    = (end_b < 16u) ? (n16 * 16u + end_b - 16u) : (end_b - 16u);
    const uint u0i   = sb >> 5;
    const uint u1i   = xm_wrap_idx(u0i + 1u, n32);
    const uint u2i   = xm_wrap_idx(u1i + 1u, n32);
    const uint u3i   = xm_wrap_idx(u2i + 1u, n32);
    const uint boff  = sb & 31u;
    const uint rsh   = (32u - boff) & 31u;
    const uint nz    = (uint)(-(int)(boff != 0u));
    const uint a0 = rotate(tw32[u0i], 16u);
    const uint a1 = rotate(tw32[u1i], 16u);
    const uint a2 = rotate(tw32[u2i], 16u);
    const uint a3 = (n16 > 48u) ? rotate(tw32[u3i], 16u) : 0u;
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (n16 > 48u) ? ((a2 << boff) | ((a3 >> rsh) & nz)) : 0u;
    const ulong w_lo = ((ulong)d0 << 32) | (ulong)d1;
    const ulong w_hi = ((ulong)d1 << 32) | (ulong)d2;
    uint sp0, sp1, sp2, sp3, lom;
    xm_prep_even_shifts(n16, m16, &sp0, &sp1, &sp2, &sp3, &lom);
    const ushort s0  = (ushort)(w_lo >> ((sp0 >>  0) & 0x3Fu));
    const ushort s1  = (ushort)(w_lo >> ((sp0 >>  8) & 0x3Fu));
    const ushort s2  = (ushort)(w_lo >> ((sp0 >> 16) & 0x3Fu));
    const ushort s3  = (ushort)(w_lo >> ((sp0 >> 24) & 0x3Fu));
    const ushort s4  = (ushort)(w_lo >> ((sp1 >>  0) & 0x3Fu));
    const ushort s5  = (ushort)(w_lo >> ((sp1 >>  8) & 0x3Fu));
    const ushort s6  = (ushort)(w_lo >> ((sp1 >> 16) & 0x3Fu));
    const ushort s7  = (ushort)(w_lo >> ((sp1 >> 24) & 0x3Fu));
    const ushort s8  = (ushort)((((lom >>  8u) & 1u) ? w_lo : w_hi) >> ((sp2 >>  0) & 0x3Fu));
    const ushort s9  = (ushort)((((lom >>  9u) & 1u) ? w_lo : w_hi) >> ((sp2 >>  8) & 0x3Fu));
    const ushort s10 = (ushort)((((lom >> 10u) & 1u) ? w_lo : w_hi) >> ((sp2 >> 16) & 0x3Fu));
    const ushort s11 = (ushort)((((lom >> 11u) & 1u) ? w_lo : w_hi) >> ((sp2 >> 24) & 0x3Fu));
    const ushort s12 = (ushort)((((lom >> 12u) & 1u) ? w_lo : w_hi) >> ((sp3 >>  0) & 0x3Fu));
    const ushort s13 = (ushort)((((lom >> 13u) & 1u) ? w_lo : w_hi) >> ((sp3 >>  8) & 0x3Fu));
    const ushort s14 = (ushort)((((lom >> 14u) & 1u) ? w_lo : w_hi) >> ((sp3 >> 16) & 0x3Fu));
    const ushort s15 = (ushort)((((lom >> 15u) & 1u) ? w_lo : w_hi) >> ((sp3 >> 24) & 0x3Fu));
    return xm_quads_to_vnni_col(
        xm_quad_s8_3600(s0, s1, s8,  s9),
        xm_quad_s8_3600(s2, s3, s10, s11),
        xm_quad_s8_3600(s4, s5, s12, s13),
        xm_quad_s8_3600(s6, s7, s14, s15),
        lane
    );
}

// Wave 10A: Zero-Barrier M128 g128 Generic Mixed-Bitrate Prefill — Canonical KroQ v4 set
// {64 W2D, 48 W2D, 56, 72, 80, 40} (2.5, 3.0, 3.5, 4.0, 4.5, 5.0 bpw).
// Rows 0..63 stay in registers (f0..f7 = 64 GRFs, zero SLM traffic for P=512 / avg<=64);
// rows 64..127 spill cleanly into existing slm_raw (4 chunks x 16 rows, zero extra SLM),
// freeing 64 GRFs vs M192 so all 4 mixed-bitrate generic kernels compile with 0 B spill on bmg_g21 & bmg_g31.
#define XM_M128_GEN_PREFETCH_A(NHB, KT_POS) \
    do { \
        if (sg < 8) { \
            const int _hk = (sg >= 4) ? 4 : 0; \
            const int _hr = (sg >= 4) ? ((sg - 4) << 5) : (sg << 5); \
            if (_hr < nr) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c( \
                    (__global void *)d_a8, K, P, K, (int2)(((KT_POS) + _hk) << 3, row0 + _hr)); \
            } \
        } \
    } while (0)

#define XM_M128_GEN_SLM_LOOP(NHB, KT_BASE) \
    do { \
        if (nr > 64) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int _c = 0; _c < 4; ++_c) { \
                const int _roff = 64 + (_c << 4); \
                if (_roff >= nr) break; \
                const xm_ushort32 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2( \
                    (long)d_a8, K - 1, P - 1, K - 1, (int2)((KT_BASE) << 3, row0 + _roff)); \
                const xm_ushort32 _x1 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2( \
                    (long)d_a8, K - 1, P - 1, K - 1, (int2)(((KT_BASE) + 4) << 3, row0 + _roff)); \
                const float _sxl = XM_LOAD_SX16(_roff); \
                int8 _c0 = (int8)(0), _c1 = (int8)(0); \
                _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 0), _b0, _c0); \
                _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 1), _b0, _c1); \
                _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 2), _b1, _c0); \
                _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x0, 3), _b1, _c1); \
                _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 0), _b2, _c0); \
                _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 1), _b2, _c1); \
                _c0 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 2), _b3, _c0); \
                _c1 = intel_sub_group_i8_i8_matrix_mad_k32(XM_SHUF8_32(_x1, 3), _b3, _c1); \
                float8 _p0 = ((KT_BASE) != 0) ? as_float8(intel_sub_group_block_read8(XM_M192_SLM_HI((NHB), _c, sg, 0))) : (float8)(0.0f); \
                float8 _p1 = ((KT_BASE) != 0) ? as_float8(intel_sub_group_block_read8(XM_M192_SLM_HI((NHB), _c, sg, 1))) : (float8)(0.0f); \
                XM_G128_FMA_SXL(_p0, _p1, _c0, _c1, _sxl); \
                intel_sub_group_block_write8(XM_M192_SLM_HI((NHB), _c, sg, 0), as_uint8(_p0)); \
                intel_sub_group_block_write8(XM_M192_SLM_HI((NHB), _c, sg, 1), as_uint8(_p1)); \
            } \
        } \
    } while (0)

#define XM_M128_GEN_TAIL(NHB, KT_BASE) \
    do { \
        if (nr > 16) { \
            XM_M192_PASS_LOCAL((KT_BASE), 16, f2, f3); \
            if (nr > 32) { \
                XM_M192_PASS_LOCAL((KT_BASE), 32, f4, f5); \
                if (nr > 48) { \
                    XM_M192_PASS_LOCAL((KT_BASE), 48, f6, f7); \
                    XM_M128_GEN_SLM_LOOP((NHB), (KT_BASE)); \
                } \
            } \
        } \
    } while (0)

#define XM_M128_GEN_FLUSH_ALL(NHB, CONSUME_MACRO) \
    do { \
        if (nr > 64) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int _c = 0; _c < 4; ++_c) { \
                const int _rf = 64 + (_c << 4); \
                if (_rf >= nr) break; \
                const float8 _w0 = xm_fwht16_fast_f8(as_float8(intel_sub_group_block_read8(XM_M192_SLM_HI((NHB), _c, sg, 0))), m1, m2, m4, m8); \
                intel_sub_group_block_write8(XM_M192_SLM_HI((NHB), _c, sg, 0), as_uint8(_w0)); \
                if (_rf + 8 < nr) { \
                    const float8 _w1 = xm_fwht16_fast_f8(as_float8(intel_sub_group_block_read8(XM_M192_SLM_HI((NHB), _c, sg, 1))), m1, m2, m4, m8); \
                    intel_sub_group_block_write8(XM_M192_SLM_HI((NHB), _c, sg, 1), as_uint8(_w1)); \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            XM_M192_FLUSH_64((NHB), 64, CONSUME_MACRO); \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
        XM_M192_ST_FWHT16((NHB), 0, f0, f1,  0); \
        XM_M192_ST_FWHT16((NHB), 1, f2, f3, 16); \
        XM_M192_ST_FWHT16((NHB), 2, f4, f5, 32); \
        XM_M192_ST_FWHT16((NHB), 3, f6, f7, 48); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        XM_M192_FLUSH_64((NHB), 0, CONSUME_MACRO); \
    } while (0)

#define XM_M128_G128_KLOOP_GENERIC(NHB, N16_EXPR, M16_EXPR) \
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f); \
    float8 f4 = (float8)(0.0f), f5 = (float8)(0.0f), f6 = (float8)(0.0f), f7 = (float8)(0.0f); \
    const bool sx_safe = (row0 + 128 <= P); \
    { \
        const uint _n16 = (N16_EXPR); \
        const bool _w2d_k4 = (_n16 == 64u && use_w2d && ((k_tiles & 7) == 0)); \
        const bool _w2d_k3 = (_n16 == 48u && use_w2d && ((k_tiles & 7) == 0)); \
        const int w_wb   = N * 4; \
        const int w_rows = _w2d_k4 ? (k_tiles * 2) : ((k_tiles * 3) >> 1); \
        const int w_x0   = n_tile * 16; \
        if (_w2d_k4 || _w2d_k3) { \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 0)); \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, 8)); \
        } \
        XM_M128_GEN_PREFETCH_A((NHB), 0); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = 0; kt < k_tiles; kt += 8) { \
            if (kt + 8 < k_tiles) { \
                if (_w2d_k4) { \
                    const int _ny = (kt + 8) * 2; \
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny)); \
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny + 8)); \
                } else if (_w2d_k3) { \
                    const int _ny = ((kt + 8) >> 1) * 3; \
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny)); \
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)w_base, w_wb, w_rows, w_wb, (int2)(w_x0, _ny + 8)); \
                } \
                XM_M128_GEN_PREFETCH_A((NHB), kt + 8); \
            } \
            __global const float *_sxg_base = d_sx + (size_t)(kt >> 3) * (size_t)P; \
            int8 _b0, _b1, _b2, _b3; \
            if (_w2d_k4) { \
                const uint8 _w0 = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2)); \
                const uint8 _w1 = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2 + 8)); \
                _b0 = (int8)(xm_unpack_k4_raw((uint2)(_w0.s0, _w0.s1), lane), xm_unpack_k4_raw((uint2)(_w0.s2, _w0.s3), lane)); \
                _b1 = (int8)(xm_unpack_k4_raw((uint2)(_w0.s4, _w0.s5), lane), xm_unpack_k4_raw((uint2)(_w0.s6, _w0.s7), lane)); \
                _b2 = (int8)(xm_unpack_k4_raw((uint2)(_w1.s0, _w1.s1), lane), xm_unpack_k4_raw((uint2)(_w1.s2, _w1.s3), lane)); \
                _b3 = (int8)(xm_unpack_k4_raw((uint2)(_w1.s4, _w1.s5), lane), xm_unpack_k4_raw((uint2)(_w1.s6, _w1.s7), lane)); \
            } else if (_w2d_k3) { \
                const int y0 = (kt >> 1) * 3; \
                const uint8 _wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0)); \
                const uint4 _wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1((long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0 + 8)); \
                _b0 = xm_unpack_k3_pair_2d_s8(_wa.s0, _wa.s1, _wa.s2, lane); \
                _b1 = xm_unpack_k3_pair_2d_s8(_wa.s3, _wa.s4, _wa.s5, lane); \
                _b2 = xm_unpack_k3_pair_2d_s8(_wa.s6, _wa.s7, _wb.s0, lane); \
                _b3 = xm_unpack_k3_pair_2d_s8(_wb.s1, _wb.s2, _wb.s3, lane); \
            } else if (_n16 == 56u) { \
                const long _st = (long)n_tiles_n * 28L; \
                __global const uint *_p = (__global const uint *)w_base + ((long)kt * (long)n_tiles_n + (long)n_tile) * 28L; \
                _b0 = (int8)(xm_unpack_k3p5_vnni(_p + 0 * _st, lane), xm_unpack_k3p5_vnni(_p + 1 * _st, lane)); \
                _b1 = (int8)(xm_unpack_k3p5_vnni(_p + 2 * _st, lane), xm_unpack_k3p5_vnni(_p + 3 * _st, lane)); \
                _b2 = (int8)(xm_unpack_k3p5_vnni(_p + 4 * _st, lane), xm_unpack_k3p5_vnni(_p + 5 * _st, lane)); \
                _b3 = (int8)(xm_unpack_k3p5_vnni(_p + 6 * _st, lane), xm_unpack_k3p5_vnni(_p + 7 * _st, lane)); \
            } else if (_n16 == 72u) { \
                const long _st = (long)n_tiles_n * 36L; \
                __global const uint *_p = (__global const uint *)w_base + ((long)kt * (long)n_tiles_n + (long)n_tile) * 36L; \
                _b0 = (int8)(xm_unpack_k4p5_vnni(_p + 0 * _st, lane), xm_unpack_k4p5_vnni(_p + 1 * _st, lane)); \
                _b1 = (int8)(xm_unpack_k4p5_vnni(_p + 2 * _st, lane), xm_unpack_k4p5_vnni(_p + 3 * _st, lane)); \
                _b2 = (int8)(xm_unpack_k4p5_vnni(_p + 4 * _st, lane), xm_unpack_k4p5_vnni(_p + 5 * _st, lane)); \
                _b3 = (int8)(xm_unpack_k4p5_vnni(_p + 6 * _st, lane), xm_unpack_k4p5_vnni(_p + 7 * _st, lane)); \
            } else if (_n16 == 80u) { \
                const long _st = (long)n_tiles_n * 40L; \
                __global const uint *_p = (__global const uint *)w_base + ((long)kt * (long)n_tiles_n + (long)n_tile) * 40L; \
                _b0 = (int8)(xm_unpack_k5_vnni(_p + 0 * _st, lane), xm_unpack_k5_vnni(_p + 1 * _st, lane)); \
                _b1 = (int8)(xm_unpack_k5_vnni(_p + 2 * _st, lane), xm_unpack_k5_vnni(_p + 3 * _st, lane)); \
                _b2 = (int8)(xm_unpack_k5_vnni(_p + 4 * _st, lane), xm_unpack_k5_vnni(_p + 5 * _st, lane)); \
                _b3 = (int8)(xm_unpack_k5_vnni(_p + 6 * _st, lane), xm_unpack_k5_vnni(_p + 7 * _st, lane)); \
            } else { \
                const long _st = (long)n_tiles_n * 20L; \
                __global const uint *_p = (__global const uint *)w_base + ((long)kt * (long)n_tiles_n + (long)n_tile) * 20L; \
                _b0 = (int8)(xm_unpack_k2p5_vnni(_p + 0 * _st, lane), xm_unpack_k2p5_vnni(_p + 1 * _st, lane)); \
                _b1 = (int8)(xm_unpack_k2p5_vnni(_p + 2 * _st, lane), xm_unpack_k2p5_vnni(_p + 3 * _st, lane)); \
                _b2 = (int8)(xm_unpack_k2p5_vnni(_p + 4 * _st, lane), xm_unpack_k2p5_vnni(_p + 5 * _st, lane)); \
                _b3 = (int8)(xm_unpack_k2p5_vnni(_p + 6 * _st, lane), xm_unpack_k2p5_vnni(_p + 7 * _st, lane)); \
            } \
            XM_M192_PASS_LOCAL(kt, 0, f0, f1); \
            XM_M128_GEN_TAIL((NHB), kt); \
        } \
    }

#define XM_DEFINE_PRE_M192_G128_PURE_GEN(KNAME, NHB, WG_SIZE) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(WG_SIZE, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const int                      *__restrict d_perm, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global ushort                         *__restrict d_out, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   I_local, \
    const int   proj_base, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local uint slm_raw[(NHB) * 8192] __attribute__((aligned(64))); \
    const int t = (int)get_group_id(1); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        const int gz = (int)get_group_id(2); \
        if (proj_base + gz == 2) { \
            __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
            const int col = (int)get_group_id(0) * ((NHB) << 7) + sg * 16 + lane; \
            for (int rr = 0; rr < nr; ++rr) { \
                const int gm = row0 + rr; \
                const long dr = (d_perm != 0) ? (long)d_perm[gm] : (long)gm; \
                Y_out[dr * (long)N + (long)col] = (ushort)0; \
            } \
        } \
        return; \
    } \
    const int pj0 = proj_base + (int)get_group_id(2); \
    const uint p_off   = (pj0 == 0) ? d_exp_meta[slot_e].gate_off    : ((pj0 == 1) ? d_exp_meta[slot_e].up_off    : d_exp_meta[slot_e].down_off); \
    const uint p_n16   = (pj0 == 0) ? d_exp_meta[slot_e].gate_n16    : ((pj0 == 1) ? d_exp_meta[slot_e].up_n16    : d_exp_meta[slot_e].down_n16); \
    const uint p_m16   = (pj0 == 0) ? d_exp_meta[slot_e].gate_mask16 : ((pj0 == 1) ? d_exp_meta[slot_e].up_mask16 : d_exp_meta[slot_e].down_mask16); \
    const uint p_flags = (pj0 == 0) ? d_exp_meta[slot_e].gate_flags  : ((pj0 == 1) ? d_exp_meta[slot_e].up_flags  : d_exp_meta[slot_e].down_flags); \
    if ((p_flags & XF_MOE_FLAG_EXACT_FP16) != 0u) return; \
    const bool use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off; \
    const int n_tile    = ((int)get_group_id(0) * ((NHB) << 3)) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M128_G128_KLOOP_GENERIC(NHB, p_n16, p_m16) \
    const int gz = (int)get_group_id(2); \
    const int pj = proj_base + gz; \
    const int hb = sg >> 3; \
    const int n_sg = sg & 7; \
    const int hb_n0 = ((int)get_group_id(0) * (NHB) + hb) << 7; \
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N; \
    const float p_g = (pj == 0) ? d_exp_meta[slot_e].gate_g : ((pj == 1) ? d_exp_meta[slot_e].up_g : d_exp_meta[slot_e].down_g); \
    const float k_h128 = XM_SW_3600_F32 * p_g * XM_INV_SQRT128; \
    __global const half *svh_p = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local); \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0) * k_h128, sv1 = (float)as_half(svr.s1) * k_h128; \
    const float sv2 = (float)as_half(svr.s2) * k_h128, sv3 = (float)as_half(svr.s3) * k_h128; \
    const float sv4 = (float)as_half(svr.s4) * k_h128, sv5 = (float)as_half(svr.s5) * k_h128; \
    const float sv6 = (float)as_half(svr.s6) * k_h128, sv7 = (float)as_half(svr.s7) * k_h128; \
    XM_M128_GEN_FLUSH_ALL(NHB, XM_M192_CONSUME_PURE); \
}

#define XM_DEFINE_PRE_M192_G128_SILU_GEN(KNAME, NHB, WG_SIZE) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(WG_SIZE, 1, 1))) \
__kernel void KNAME( \
    __global const uchar                    *__restrict d_slab, \
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta, \
    __global const half                     *__restrict d_svh_all, \
    __global const ushort                   *__restrict d_suh_all, \
    __global const int                      *__restrict d_tiles, \
    __global const int                      *__restrict d_ntiles, \
    __global const char                     *__restrict d_a8, \
    __global const float                    *__restrict d_sx, \
    __global const ushort                   *__restrict d_gate, \
    __global char                           *__restrict d_out_a8, \
    __global float                          *__restrict d_out_sx, \
    const ulong expert_stride_bytes, \
    const uint  svh_stride, \
    const uint  suh_stride, \
    const int   P, \
    const int   K, \
    const int   N, \
    const int   E_total, \
    const int   E_loc, \
    const int   ep_rank, \
    const int   ep_size \
) { \
    __local uint slm_raw[(NHB) * 8192] __attribute__((aligned(64))); \
    const int t = (int)get_group_id(1); \
    if (t >= d_ntiles[0]) return; \
    const int e    = d_tiles[3 * t + 0]; \
    const int row0 = d_tiles[3 * t + 1]; \
    const int nr   = d_tiles[3 * t + 2]; \
    if (nr <= 0) return; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size); \
    if (slot_e < 0) { \
        const int hb_g = (int)get_group_id(0) * (NHB) + (sg >> 3); \
        const int col = (int)get_group_id(0) * ((NHB) << 7) + sg * 16 + lane; \
        for (int rr = 0; rr < nr; ++rr) { \
            d_out_a8[(long)(row0 + rr) * (long)N + (long)col] = (char)0; \
            if ((sg & 7) == 0 && lane == 0) d_out_sx[(size_t)hb_g * (size_t)P + (size_t)(row0 + rr)] = 1e-12f; \
        } \
        return; \
    } \
    const bool use_w2d = (d_exp_meta[slot_e].up_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u; \
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)d_exp_meta[slot_e].up_off; \
    const int n_tile    = ((int)get_group_id(0) * ((NHB) << 3)) + sg; \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    XM_M128_G128_KLOOP_GENERIC(NHB, d_exp_meta[slot_e].up_n16, d_exp_meta[slot_e].up_mask16) \
    const int hb = sg >> 3; \
    const int n_sg = sg & 7; \
    const int hb_global = (int)get_group_id(0) * (NHB) + hb; \
    const int hb_n0 = hb_global << 7; \
    const float k_h128 = XM_SW_3600_F32 * d_exp_meta[slot_e].up_g * XM_INV_SQRT128; \
    __global const half   *svh_p = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)N; \
    __global const ushort *suh_d = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * K); \
    const int d_usuh = (int)((d_exp_meta[slot_e].down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u); \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    const ushort8 svr = xm_sg_load_us8((__global const ushort *)(svh_p + hb_n0), lane); \
    const float sv0 = (float)as_half(svr.s0) * k_h128, sv1 = (float)as_half(svr.s1) * k_h128; \
    const float sv2 = (float)as_half(svr.s2) * k_h128, sv3 = (float)as_half(svr.s3) * k_h128; \
    const float sv4 = (float)as_half(svr.s4) * k_h128, sv5 = (float)as_half(svr.s5) * k_h128; \
    const float sv6 = (float)as_half(svr.s6) * k_h128, sv7 = (float)as_half(svr.s7) * k_h128; \
    const ushort8 sdr = (d_usuh != 0) ? xm_sg_load_us8(suh_d + (size_t)hb_n0, lane) : (ushort8)(0x3F80u); \
    const float8 sd_v = xm_mul_suh_f8((float8)(1.0f), sdr, d_usuh); \
    XM_M128_GEN_FLUSH_ALL(NHB, XM_M192_CONSUME_SILU); \
}

// Wave 10B Rocket 1: Zero-Spill M192 g128 (T512, T256) — 9 specialized + 4 generic mixed-bitrate = 13 kernels
XM_DEFINE_PRE_M192_G128_PURE(xefitq_v4_moe_pre_m192_g128_t512_k4, 4, 512, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M192_G128_SILU(xefitq_v4_moe_pre_m192_g128_t512_silu_k4, 4, 512, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M192_G128_DOWN_ATOMIC(xefitq_v4_moe_pre_m192_g128_t512_down_atomic_k4, 4, 512, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M192_G128_PURE(xefitq_v4_moe_pre_m192_g128_t256_k4, 2, 256, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M192_G128_PURE(xefitq_v4_moe_pre_m192_g128_t256_k3, 2, 256, 24, xm_load_k3_raw, xm_unpack_k3_raw)
XM_DEFINE_PRE_M192_G128_SILU(xefitq_v4_moe_pre_m192_g128_t256_silu_k4, 2, 256, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M192_G128_SILU(xefitq_v4_moe_pre_m192_g128_t256_silu_k3, 2, 256, 24, xm_load_k3_raw, xm_unpack_k3_raw)
XM_DEFINE_PRE_M192_G128_DOWN_ATOMIC(xefitq_v4_moe_pre_m192_g128_t256_down_atomic_k4, 2, 256, 32, xm_load_k4_raw, xm_unpack_k4_raw)
XM_DEFINE_PRE_M192_G128_DOWN_ATOMIC(xefitq_v4_moe_pre_m192_g128_t256_down_atomic_k3, 2, 256, 24, xm_load_k3_raw, xm_unpack_k3_raw)
XM_DEFINE_PRE_M192_G128_PURE_GEN(xefitq_v4_moe_pre_m128_g128_t512_generic, 4, 512)
XM_DEFINE_PRE_M192_G128_SILU_GEN(xefitq_v4_moe_pre_m128_g128_t512_silu_generic, 4, 512)
XM_DEFINE_PRE_M192_G128_PURE_GEN(xefitq_v4_moe_pre_m128_g128_t256_generic, 2, 256)
XM_DEFINE_PRE_M192_G128_SILU_GEN(xefitq_v4_moe_pre_m128_g128_t256_silu_generic, 2, 256)

#undef XM_DEFINE_PRE_M192_G128_SILU_GEN
#undef XM_DEFINE_PRE_M192_G128_PURE_GEN
#undef XM_M128_G128_KLOOP_GENERIC
#undef XM_M128_GEN_FLUSH_ALL
#undef XM_M128_GEN_TAIL
#undef XM_M128_GEN_SLM_LOOP
#undef XM_M128_GEN_PREFETCH_A

#undef XM_DEFINE_PRE_M192_G128_DOWN_ATOMIC
#undef XM_DEFINE_PRE_M192_G128_SILU
#undef XM_DEFINE_PRE_M192_G128_PURE
#undef XM_M192_FLUSH_ALL
#undef XM_M192_FLUSH_64
#undef XM_M192_ST_FWHT16
#undef XM_M192_CONSUME_DOWN_ATOMIC
#undef XM_M192_CONSUME_SILU
#undef XM_M192_CONSUME_PURE
#undef XM_M192_EPI_H8_LOAD
#undef XM_M192_G128_KLOOP
#undef XM_M192_TAIL
#undef XM_M192_SLM_LOOP
#undef XM_M192_PASS_LOCAL
#undef XM_M192_PREFETCH_A
#undef XM_M192_SLM_EPI_C
#undef XM_M192_SLM_HI
#undef XM_LOAD_SX16
#undef XM_G128_FMA_SXL
#undef XM_SHUF8_32
#endif // !XEFITQ_PORTABLE_CPU && !XE_TARGET_DG2 && XM_M128_USE_2DW
#undef XM_M128_STEP_K64
#undef XM_M128_STEP_K64_W2D_K4
#undef XM_M128_STEP_K64_W2D_K3
#undef XM_M128_PREFETCH_A
#undef XM_M128_PREFETCH_A_INIT
#undef XM_M128_DPAS_32R
#undef XM_M128_DPAS_X
#endif // !XF_MOE_DECODE128_ONLY

// ===========================================================================
// H2 Routed MoE Turbo Kernels (128-GRF in BOTH 128-GRF and 256-GRF twins, 0 B spill)
//   1. xefitq_v4_moe_rot_gu_m1_h2 + gateup_silu_prerot_h2 + down_prerot_h2:
//      Pre-rotates Gate/Up & Down inputs once, 4-acc branchless W2D + constant-shift NAT
//      for n16 in {40, 48, 56, 64, 68, 70, 72, 80}.
//   2. xefitq_v4_moe_grp_xmx_f16_m32_h2:
//      Specialized nr==1 & nr<=4 & nr<=32 DPAS + zero-copy W2D epilogue + hoisted mode
//      + 1-ahead pipelined constant-shift {56, 68, 70, 72, 80} + even/generic fallback.
// ===========================================================================

#ifndef XM_H2_USE_FOLD3_F16
#define XM_H2_USE_FOLD3_F16 0
#endif
#define XM_H2_FOLD3_C_F16_BITS 0x13D9u
#define XM_H2_FOLD3_D_F16_BITS 0xBDE1u
#define XM_H2_FOLD3_ALPHA_F16  6.692605529f

inline ushort h2m_f32_to_bf16_hw(const float f) {
#if defined(XEFITQ_PORTABLE_CPU)
    return xm_f32_to_bf16_rne(f);
#else
    return intel_convert_bfloat16_as_ushort(f);
#endif
}

inline ushort8 h2m_sg_load_us8(__global const ushort *__restrict ptr, const int lane) {
#if defined(XEFITQ_PORTABLE_CPU)
    return (ushort8)(ptr[lane], ptr[16 + lane], ptr[32 + lane], ptr[48 + lane],
                     ptr[64 + lane], ptr[80 + lane], ptr[96 + lane], ptr[112 + lane]);
#else
    (void)lane;
    return intel_sub_group_block_read_us8(ptr);
#endif
}

inline void h2m_sg_store_us8(__global ushort *__restrict ptr, const ushort8 v, const int lane) {
#if defined(XEFITQ_PORTABLE_CPU)
    ptr[lane] = v.s0; ptr[16 + lane] = v.s1; ptr[32 + lane] = v.s2; ptr[48 + lane] = v.s3;
    ptr[64 + lane] = v.s4; ptr[80 + lane] = v.s5; ptr[96 + lane] = v.s6; ptr[112 + lane] = v.s7;
#else
    (void)lane;
    intel_sub_group_block_write_us8(ptr, v);
#endif
}

inline float h2m_suh_f32(const ushort s, const int usuh) {
    if (usuh == 1) return xm_bf16_to_f32(s);
    if (usuh == 2) return (float)as_half(s);
    return 1.0f;
}

inline uint h2m_shfl_prev_u32(const uint cur, const int lane) {
    return xm_shfl_prev_u32(cur, sub_group_broadcast(cur, 15u), lane);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void xefitq_v4_moe_rot_gu_m1_h2(
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global const int                      *__restrict d_topk_ids,
    __global const ushort                   *__restrict d_x_bf16,
    __global half                           *__restrict d_x_rot_gu_f16,
    const uint suh_stride,
    const int  H,
    const int  E_total,
    const int  E_loc,
    const int  ep_rank,
    const int  ep_size,
    const int  top_k
) {
    const int blk  = (int)get_group_id(0);
    const int p    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int k0   = blk << 7;
    if (k0 >= H) return;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) return;

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const int tok_idx = (top_k > 0) ? (p / top_k) : 0;
    __global const ushort *xp = d_x_bf16 + (size_t)tok_idx * (size_t)H + (size_t)k0;
    __global const ushort *suh_base = d_suh_all + (size_t)slot_e * (size_t)suh_stride;
    const bool share_gu = ((meta.gate_flags & XF_MOE_FLAG_SHARE_GU_SUH) != 0u);
    const ushort8 xr = h2m_sg_load_us8(xp, lane);

    const int n_proj = share_gu ? 1 : 2;
    for (int pj = 0; pj < n_proj; ++pj) {
        const uint p_flags = (pj == 0) ? meta.gate_flags : meta.up_flags;
        const int  p_hin   = (int)((p_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
        const int  p_usuh  = (int)((p_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
        __global const ushort *sp = suh_base + (size_t)(pj * H + k0);
        const ushort8 sr = (p_usuh != 0) ? h2m_sg_load_us8(sp, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = xm_bf16_to_f32(xr[j]) * h2m_suh_f32(sr[j], p_usuh);
        }
        if (p_hin == 2) {
            xm_fwht128_sg16(v, lane);
        } else if (p_hin == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = xm_fwht16_lane(v[j], lane) * XM_INV_SQRT16;
        }
        const half8 hv = (half8)(
            (half)v[0], (half)v[1], (half)v[2], (half)v[3],
            (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
        __global ushort *dst = (__global ushort *)(d_x_rot_gu_f16 + ((size_t)(p * 2 + pj) * (size_t)H) + (size_t)k0);
        h2m_sg_store_us8(dst, as_ushort8(hv), lane);
    }
}

#define H2M_NAT_ACC16_2ACC(S0,S1,S2,S3,S4,S5,S6,S7,S8,S9,S10,S11,S12,S13,S14,S15, XP, A0, A1) \
    do { \
        const float4 _xl = convert_float4(vload4(0, (XP))); \
        const float4 _xh = convert_float4(vload4(2, (XP))); \
        (A0) = fma(xm_cubic02_f32_from_s16((S0)),  _xl.x, (A0)); \
        (A0) = fma(xm_cubic02_f32_from_s16((S1)),  _xl.y, (A0)); \
        (A0) = fma(xm_cubic02_f32_from_s16((S2)),  _xh.x, (A0)); \
        (A0) = fma(xm_cubic02_f32_from_s16((S3)),  _xh.y, (A0)); \
        (A1) = fma(xm_cubic02_f32_from_s16((S4)),  _xl.x, (A1)); \
        (A1) = fma(xm_cubic02_f32_from_s16((S5)),  _xl.y, (A1)); \
        (A1) = fma(xm_cubic02_f32_from_s16((S6)),  _xh.x, (A1)); \
        (A1) = fma(xm_cubic02_f32_from_s16((S7)),  _xh.y, (A1)); \
        (A0) = fma(xm_cubic02_f32_from_s16((S8)),  _xl.z, (A0)); \
        (A0) = fma(xm_cubic02_f32_from_s16((S9)),  _xl.w, (A0)); \
        (A0) = fma(xm_cubic02_f32_from_s16((S10)), _xh.z, (A0)); \
        (A0) = fma(xm_cubic02_f32_from_s16((S11)), _xh.w, (A0)); \
        (A1) = fma(xm_cubic02_f32_from_s16((S12)), _xl.z, (A1)); \
        (A1) = fma(xm_cubic02_f32_from_s16((S13)), _xl.w, (A1)); \
        (A1) = fma(xm_cubic02_f32_from_s16((S14)), _xh.z, (A1)); \
        (A1) = fma(xm_cubic02_f32_from_s16((S15)), _xh.w, (A1)); \
    } while (0)

inline void h2m_accum_kblk_nat_2acc(
    __global const uchar *__restrict w_base,
    __global const half  *__restrict x_blk_odd,
    const int tk0, const int tiles_k, const int tiles_n, const int tn,
    const uint total_u16, const uint mask16, const int lane,
    float *pa0, float *pa1
) {
    float a0 = *pa0, a1 = *pa1;
    const int p_lim = min(8, tiles_k - tk0);
    if (p_lim <= 0) return;

    if (total_u16 == 64u && mask16 == 0u) {
        const size_t tk_stride = (size_t)tiles_n * 32u;
        __global const uint *tw = (__global const uint *)w_base + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 32u;
        uint2 pa = vload2((size_t)lane, tw); tw += tk_stride;
        __attribute__((opencl_unroll_hint(1)))
        for (int p = 0; p < p_lim; ++p) {
            uint2 nxt = pa;
            if (p + 1 < p_lim) { nxt = vload2((size_t)lane, tw); tw += tk_stride; }
            const uint w0 = rotate(pa.x, 16u), w1 = rotate(pa.y, 16u);
            pa = nxt;
            const uint prev = h2m_shfl_prev_u32(w1, lane);
            const uint m0   = (prev << 16) | (w0 >> 16);
            const uint m1   = (w0   << 16) | (w1 >> 16);
            H2M_NAT_ACC16_2ACC(
                (ushort)(m0 >> 12), (ushort)(m0 >> 8), (ushort)(m0 >> 4), (ushort)(m0),
                (ushort)(w0 >> 12), (ushort)(w0 >> 8), (ushort)(w0 >> 4), (ushort)(w0),
                (ushort)(m1 >> 12), (ushort)(m1 >> 8), (ushort)(m1 >> 4), (ushort)(m1),
                (ushort)(w1 >> 12), (ushort)(w1 >> 8), (ushort)(w1 >> 4), (ushort)(w1),
                x_blk_odd + (p << 4), a0, a1);
        }
    } else if (total_u16 == 48u && mask16 == 0u) {
        const size_t tk_stride = (size_t)tiles_n * 24u;
        __global const uint *tw = (__global const uint *)w_base + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 24u;
        const int odd_l = lane & 1;
        const int p3    = (lane >> 1) * 3 + odd_l;
        uint2 r = vload2(0, tw + p3); tw += tk_stride;
        __attribute__((opencl_unroll_hint(1)))
        for (int p = 0; p < p_lim; ++p) {
            uint2 nxt = r;
            if (p + 1 < p_lim) { nxt = vload2(0, tw + p3); tw += tk_stride; }
            const uint u0 = odd_l ? (r.x >> 16)  : (r.x & 0xFFFFu);
            const uint u1 = odd_l ? (r.y & 0xFFFFu) : (r.x >> 16);
            const uint u2 = odd_l ? (r.y >> 16)  : (r.y & 0xFFFFu);
            r = nxt;
            const uint up  = h2m_shfl_prev_u32(u2, lane);
            const uint hi  = (up << 16) | u0;
            const uint mid = (u0 << 16) | u1;
            const uint lo  = (u1 << 16) | u2;
            H2M_NAT_ACC16_2ACC(
                (ushort)(hi  >> 13), (ushort)(hi  >> 10), (ushort)(hi  >>  7), (ushort)(hi  >>  4),
                (ushort)(hi  >>  1), (ushort)(mid >> 14), (ushort)(mid >> 11), (ushort)(mid >>  8),
                (ushort)(mid >>  5), (ushort)(mid >>  2), (ushort)(lo  >> 15), (ushort)(lo  >> 12),
                (ushort)(lo  >>  9), (ushort)(lo  >>  6), (ushort)(lo  >>  3), (ushort)(lo),
                x_blk_odd + (p << 4), a0, a1);
        }
    } else if (total_u16 == 80u && mask16 == 0u) {
        const size_t tk_stride = (size_t)tiles_n * 40u;
        __global const uint *tw = (__global const uint *)w_base + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 40u;
        const int odd_l = lane & 1;
        const int p5    = (lane >> 1) * 5 + (odd_l << 1);
        uint2 r01 = vload2(0, tw + p5); uint r2 = tw[p5 + 2]; tw += tk_stride;
        __attribute__((opencl_unroll_hint(1)))
        for (int p = 0; p < p_lim; ++p) {
            uint2 n01 = r01; uint n2 = r2;
            if (p + 1 < p_lim) { n01 = vload2(0, tw + p5); n2 = tw[p5 + 2]; tw += tk_stride; }
            const uint p2 = h2m_shfl_prev_u32(r2, lane);
            const uint w0 = odd_l ? rotate(r01.x, 16u) : ((p2 & 0xFFFF0000u) | (r01.x & 0xFFFFu));
            const uint w1 = odd_l ? rotate(r01.y, 16u) : ((r01.x & 0xFFFF0000u) | (r01.y & 0xFFFFu));
            const uint w2 = odd_l ? rotate(r2, 16u) : ((r01.y & 0xFFFF0000u) | (r2 & 0xFFFFu));
            r01 = n01; r2 = n2;
            const uint m1 = (w0 << 16) | (w1 >> 16);
            const uint m2 = (w1 << 16) | (w2 >> 16);
            H2M_NAT_ACC16_2ACC(
                (ushort)(w0 >> 11), (ushort)(w0 >>  6), (ushort)(w0 >>  1), (ushort)(m1 >> 12),
                (ushort)(m1 >>  7), (ushort)(m1 >>  2), (ushort)(w1 >> 13), (ushort)(w1 >>  8),
                (ushort)(w1 >>  3), (ushort)(m2 >> 14), (ushort)(m2 >>  9), (ushort)(m2 >>  4),
                (ushort)(w2 >> 15), (ushort)(w2 >> 10), (ushort)(w2 >>  5), (ushort)(w2),
                x_blk_odd + (p << 4), a0, a1);
        }
    } else if ((total_u16 == 56u && mask16 == 0xAAAAu) ||
               (total_u16 == 68u && mask16 == 0x8888u) ||
               (total_u16 == 70u && mask16 == 0xA4A4u) ||
               (total_u16 == 72u && mask16 == 0xAAAAu) ||
               (total_u16 == 40u && mask16 == 0xAAAAu)) {
        const uint n32   = total_u16 >> 1;
        const uint end_b = (uint)lane * total_u16;
        const uint sb    = (end_b < 16u) ? (total_u16 * 16u + end_b - 16u) : (end_b - 16u);
        const uint u0_i  = sb >> 5;
        const uint u1_i  = select(u0_i + 1u, 0u, u0_i + 1u == n32);
        const uint u2_i  = select(u1_i + 1u, 0u, u1_i + 1u == n32);
        const bool need3 = (total_u16 > 56u);
        const uint u3_i  = need3 ? select(u2_i + 1u, 0u, u2_i + 1u == n32) : u2_i;
        const uint boff  = sb & 31u;
        const uint rsh   = (32u - boff) & 31u;
        const uint nz_m  = (uint)(-(int)(boff != 0u));
        const size_t tk_stride = (size_t)tiles_n * (size_t)n32;
        __global const uint *tw = (__global const uint *)w_base + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * (size_t)n32;
        // For 56+ bits, the final lane starts at least three words before the tile end.
        // At 40 bits the middle pair can wrap, so retain circular indexing there.
        uint r0 = tw[u0_i], r3 = need3 ? tw[u3_i] : 0u;
        uint2 r12 = total_u16 == 40u ? (uint2)(tw[u1_i], tw[u2_i]) : vload2(0, tw + u1_i);
        __attribute__((opencl_unroll_hint(1)))
        for (int p = 0; p < p_lim; ++p) {
            uint n0 = r0, n3 = r3;
            uint2 n12 = r12;
            if (p + 1 < p_lim) {
                tw += tk_stride;
                n0 = tw[u0_i];
                n12 = total_u16 == 40u ? (uint2)(tw[u1_i], tw[u2_i]) : vload2(0, tw + u1_i);
                if (need3) n3 = tw[u3_i];
            }
            const uint x0 = rotate(r0, 16u), x1 = rotate(r12.x, 16u), x2 = rotate(r12.y, 16u), x3 = need3 ? rotate(r3, 16u) : 0u;
            r0 = n0; r12 = n12; r3 = n3;
            const uint w0 = (x0 << boff) | ((x1 >> rsh) & nz_m);
            const uint w1 = (x1 << boff) | ((x2 >> rsh) & nz_m);
            const uint w2 = need3 ? ((x2 << boff) | ((x3 >> rsh) & nz_m)) : (x2 << boff);
            __global const half *xp = x_blk_odd + (p << 4);
            if (total_u16 == 72u) {
                H2M_NAT_ACC16_2ACC(
                    (ushort)(w0 >> 12), (ushort)(w0 >> 7), (ushort)(w0 >> 3), (ushort)((w0 << 2) | (w1 >> 30)),
                    (ushort)((w0 << 6) | (w1 >> 26)), (ushort)((w0 << 11) | (w1 >> 21)), (ushort)((w0 << 15) | (w1 >> 17)), (ushort)(w1 >> 12),
                    (ushort)(w1 >> 8), (ushort)(w1 >> 3), (ushort)((w1 << 1) | (w2 >> 31)), (ushort)((w1 << 6) | (w2 >> 26)),
                    (ushort)((w1 << 10) | (w2 >> 22)), (ushort)((w1 << 15) | (w2 >> 17)), (ushort)(w2 >> 13), (ushort)(w2 >> 8),
                    xp, a0, a1);
            } else if (total_u16 == 56u) {
                H2M_NAT_ACC16_2ACC(
                    (ushort)(w0 >> 13), (ushort)(w0 >> 9), (ushort)(w0 >> 6), (ushort)(w0 >> 2),
                    (ushort)((w0 << 1) | (w1 >> 31)), (ushort)((w0 << 5) | (w1 >> 27)), (ushort)((w0 << 8) | (w1 >> 24)), (ushort)((w0 << 12) | (w1 >> 20)),
                    (ushort)((w0 << 15) | (w1 >> 17)), (ushort)(w1 >> 13), (ushort)(w1 >> 10), (ushort)(w1 >> 6),
                    (ushort)(w1 >> 3), (ushort)((w1 << 1) | (w2 >> 31)), (ushort)((w1 << 4) | (w2 >> 28)), (ushort)((w1 << 8) | (w2 >> 24)),
                    xp, a0, a1);
            } else if (total_u16 == 68u) {
                H2M_NAT_ACC16_2ACC(
                    (ushort)(w0 >> 12), (ushort)(w0 >> 8), (ushort)(w0 >> 4), (ushort)((w0 << 1) | (w1 >> 31)),
                    (ushort)((w0 << 5) | (w1 >> 27)), (ushort)((w0 << 9) | (w1 >> 23)), (ushort)((w0 << 13) | (w1 >> 19)), (ushort)(w1 >> 14),
                    (ushort)(w1 >> 10), (ushort)(w1 >> 6), (ushort)(w1 >> 2), (ushort)((w1 << 3) | (w2 >> 29)),
                    (ushort)((w1 << 7) | (w2 >> 25)), (ushort)((w1 << 11) | (w2 >> 21)), (ushort)((w1 << 15) | (w2 >> 17)), (ushort)(w2 >> 12),
                    xp, a0, a1);
            } else if (total_u16 == 70u) {
                H2M_NAT_ACC16_2ACC(
                    (ushort)(w0 >> 12), (ushort)(w0 >> 8), (ushort)(w0 >> 3), (ushort)((w0 << 1) | (w1 >> 31)),
                    (ushort)((w0 << 5) | (w1 >> 27)), (ushort)((w0 << 10) | (w1 >> 22)), (ushort)((w0 << 14) | (w1 >> 18)), (ushort)(w1 >> 13),
                    (ushort)(w1 >> 9), (ushort)(w1 >> 5), (ushort)(w1 >> 0), (ushort)((w1 << 4) | (w2 >> 28)),
                    (ushort)((w1 << 8) | (w2 >> 24)), (ushort)((w1 << 13) | (w2 >> 19)), (ushort)(w2 >> 15), (ushort)(w2 >> 10),
                    xp, a0, a1);
            } else {
                H2M_NAT_ACC16_2ACC(
                    (ushort)(w0 >> 14), (ushort)(w0 >> 11), (ushort)(w0 >> 9), (ushort)(w0 >> 6),
                    (ushort)(w0 >> 4), (ushort)(w0 >> 1), (ushort)((w0 << 1) | (w1 >> 31)), (ushort)((w0 << 4) | (w1 >> 28)),
                    (ushort)((w0 << 6) | (w1 >> 26)), (ushort)((w0 << 9) | (w1 >> 23)), (ushort)((w0 << 11) | (w1 >> 21)), (ushort)((w0 << 14) | (w1 >> 18)),
                    (ushort)(w1 >> 16), (ushort)(w1 >> 13), (ushort)(w1 >> 11), (ushort)(w1 >> 8),
                    xp, a0, a1);
            }
        }
    }
    *pa0 = a0; *pa1 = a1;
}
#undef H2M_NAT_ACC16_2ACC

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_moe_grouped_m1_gateup_silu_prerot_h2(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const ushort                   *__restrict d_suh_all,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_topk_ids,
    __global const half                     *__restrict d_x_rot_gu_f16,
    __global half                           *__restrict d_act_rot_f16,
    const ulong expert_stride_bytes,
    const uint  suh_stride,
    const uint  svh_stride,
    const int   H,
    const int   I_local,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_red[4][128];
    __local float slm_red_u[4][128];

    const int wg_n0 = (int)get_group_id(0) * 128;
    const int p     = (int)get_group_id(1);
    if (wg_n0 >= I_local) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_p = sg >> 5;
    const int sg_k = (sg >> 3) & 3;
    const int sg_n = sg & 7;
    const int c128 = sg_n * 16 + lane;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (sg_p == 0 && sg_k == 0 && wg_n0 + c128 < I_local) {
            d_act_rot_f16[(size_t)p * (size_t)I_local + (size_t)(wg_n0 + c128)] = (half)0.0f;
        }
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    __global const uchar  *slot_base = d_slab + (ulong)slot_e * expert_stride_bytes;
    __global const ushort *suh_d     = d_suh_all + (size_t)slot_e * (size_t)suh_stride + (size_t)(2 * H);
    __global const half   *svh_base  = d_svh_all + (size_t)slot_e * (size_t)svh_stride;

    const bool share_gu = ((meta.gate_flags & XF_MOE_FLAG_SHARE_GU_SUH) != 0u);
    const int  xp_sel   = share_gu ? 0 : sg_p;
    __global const half *x_rot_p = d_x_rot_gu_f16 + (size_t)(p * 2 + xp_sel) * (size_t)H;

    const uint p_off   = (sg_p == 0) ? meta.gate_off    : meta.up_off;
    const uint p_n16   = (sg_p == 0) ? meta.gate_n16    : meta.up_n16;
    const uint p_mask  = (sg_p == 0) ? meta.gate_mask16 : meta.up_mask16;
    const uint p_flags = (sg_p == 0) ? meta.gate_flags  : meta.up_flags;
    __global const uchar *w_p = slot_base + (ulong)p_off;
    const int p_hout  = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const int tiles_n = I_local >> 4;
    const int tiles_k = H >> 4;
    const int n_kblk  = H >> 7;
    const int tn      = (wg_n0 >> 4) + sg_n;
    const int odd     = lane & 1;

#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
    const bool p_w2d =
        ((p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u) &&
        (p_mask == 0u) && (p_n16 == 64u || p_n16 == 48u);
#else
    const bool p_w2d = false;
#endif

    float acc0 = 0.0f, acc1 = 0.0f;
#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
    if (p_w2d) {
        const int w_wb   = I_local * 4;
        const int w_x0   = tn * 16;
        const int w_rows = (p_n16 == 64u) ? (tiles_k * 2) : ((tiles_k * 3) >> 1);
        if (p_n16 == 64u) {
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = sg_k; blk < n_kblk; blk += 4) {
                const ushort8 xraw = h2m_sg_load_us8((__global const ushort *)(x_rot_p + (blk << 7)), lane);
                xm_dec_step_k4_blk_w2d(w_p, w_wb, w_rows, w_x0, blk, xraw, &acc0, &acc1, lane);
            }
        } else {
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = sg_k; blk < n_kblk; blk += 4) {
                const ushort8 xraw = h2m_sg_load_us8((__global const ushort *)(x_rot_p + (blk << 7)), lane);
                xm_dec_step_k3_blk_w2d(w_p, w_wb, w_rows, w_x0, blk, xraw, &acc0, &acc1, lane);
            }
        }
    } else
#endif
    {
        __attribute__((opencl_unroll_hint(1)))
        for (int blk = sg_k; blk < n_kblk; blk += 4) {
            h2m_accum_kblk_nat_2acc(w_p, x_rot_p + (blk << 7) + (odd << 2),
                                    blk << 3, tiles_k, tiles_n, tn, p_n16, p_mask, lane,
                                    &acc0, &acc1);
        }
    }

    float acc_comb;
    int dst_c;
    if (p_w2d) {
        acc_comb = acc0 + acc1;
        dst_c = c128;
    } else {
        const float s0 = acc0 + sub_group_shuffle_xor(acc0, 1);
        const float s1 = acc1 + sub_group_shuffle_xor(acc1, 1);
        acc_comb = (odd == 0) ? s0 : s1;
        dst_c = sg_n * 16 + ((lane >> 1) + (odd << 3));
    }
    if (sg_p == 0) slm_red[sg_k][dst_c]   = acc_comb;
    else           slm_red_u[sg_k][dst_c] = acc_comb;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_k == 0) {
        if (sg_p == 0) {
            const float s = (slm_red[0][c128] + slm_red[1][c128])
                          + (slm_red[2][c128] + slm_red[3][c128]);
            slm_red[0][c128] = (p_hout != 0) ? xm_fwht16_lane(s, lane) : s;
        } else {
            const float s = (slm_red_u[0][c128] + slm_red_u[1][c128])
                          + (slm_red_u[2][c128] + slm_red_u[3][c128]);
            slm_red_u[0][c128] = (p_hout != 0) ? xm_fwht16_lane(s, lane) : s;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int d_hin  = (int)((meta.down_flags >> XF_MOE_FLAG_H_IN_SHIFT) & 3u);
    const int d_usuh = (int)((meta.down_flags >> XF_MOE_FLAG_USE_SUH_SHIFT) & 3u);
    if (sg_p == 0 && sg_k == 0) {
        const int gn = wg_n0 + c128;
        const int g_hout = (int)((meta.gate_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
        const int u_hout = (int)((meta.up_flags   >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
        float g_val, u_val;
        if (g_hout == 2) {
            g_val = xm_h8_row(slm_red[0][  0 + lane], slm_red[0][ 16 + lane],
                              slm_red[0][ 32 + lane], slm_red[0][ 48 + lane],
                              slm_red[0][ 64 + lane], slm_red[0][ 80 + lane],
                              slm_red[0][ 96 + lane], slm_red[0][112 + lane], sg_n);
        } else {
            const float s = slm_red[0][c128];
            g_val = (g_hout == 1) ? (s * XM_INV_SQRT16) : s;
        }
        if (u_hout == 2) {
            u_val = xm_h8_row(slm_red_u[0][  0 + lane], slm_red_u[0][ 16 + lane],
                              slm_red_u[0][ 32 + lane], slm_red_u[0][ 48 + lane],
                              slm_red_u[0][ 64 + lane], slm_red_u[0][ 80 + lane],
                              slm_red_u[0][ 96 + lane], slm_red_u[0][112 + lane], sg_n);
        } else {
            const float s = slm_red_u[0][c128];
            u_val = (u_hout == 1) ? (s * XM_INV_SQRT16) : s;
        }
        g_val = (g_val * (float)svh_base[gn]) * (meta.gate_g * XM_FOLD3_ALPHA);
        u_val = (u_val * (float)svh_base[I_local + gn]) * (meta.up_g * XM_FOLD3_ALPHA);
        const float gf = xm_bf16_to_f32(xm_f32_to_bf16_rne(g_val));
        const float uf = xm_bf16_to_f32(xm_f32_to_bf16_rne(u_val));
        const float act_bf16_f = xm_bf16_to_f32(xm_f32_to_bf16_rne((gf / (1.0f + exp(-gf))) * uf));
        const float suh_val = (d_usuh != 0) ? h2m_suh_f32(suh_d[gn], d_usuh) : 1.0f;
        // Run the lane butterflies on eight subgroups before the handoff to SG0.
        float v = act_bf16_f * suh_val;
        if (d_hin == 2 || d_hin == 1) v = xm_fwht16_lane(v, lane);
        slm_red[1][c128] = (d_hin == 1) ? v * XM_INV_SQRT16 : v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = slm_red[1][(j << 4) + lane];
        if (d_hin == 2) xm_fwht8_rows(v);
        const half8 hv = (half8)(
            (half)v[0], (half)v[1], (half)v[2], (half)v[3],
            (half)v[4], (half)v[5], (half)v[6], (half)v[7]);
        __global ushort *dst = (__global ushort *)(d_act_rot_f16 + (size_t)p * (size_t)I_local + (size_t)wg_n0);
        h2m_sg_store_us8(dst, as_ushort8(hv), lane);
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_moe_grouped_m1_down_prerot_h2(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_topk_ids,
    __global const half                     *__restrict d_act_rot_f16,
    __global ushort                         *__restrict d_exp_out,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   H,
    const int   I_local,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_kred[4][8][16];
    __local float slm_red[8][16];

    const int wg_n0 = (int)get_group_id(0) * 128;
    const int p     = (int)get_group_id(1);
    if (wg_n0 >= H) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_n = sg & 7;
    const int sg_k = sg >> 3;
    const int lid  = sg_n * 16 + lane;
    const int gn   = wg_n0 + lid;

    const int slot_e = xm_resolve_local_slot(d_topk_ids[p], E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (sg_k == 0 && gn < H) d_exp_out[(size_t)p * (size_t)H + (size_t)gn] = (ushort)0;
        return;
    }

    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    __global const uchar *w_down = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)meta.down_off;
    __global const half  *svh_d  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(2 * I_local);
    __global const half  *act_r  = d_act_rot_f16 + (size_t)p * (size_t)I_local;

    const int d_hout  = (int)((meta.down_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    const int tiles_n = H >> 4;
    const int tiles_k = I_local >> 4;
    const int n_kblk  = I_local >> 7;
    const int tn      = (wg_n0 >> 4) + sg_n;
    const int odd     = lane & 1;

#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
    const bool fast_w2d =
        ((meta.down_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u) &&
        (meta.down_mask16 == 0u) && (meta.down_n16 == 64u || meta.down_n16 == 48u);
#else
    const bool fast_w2d = false;
#endif

    float ks0 = 0.0f, ks1 = 0.0f;
#if !defined(XEFITQ_PORTABLE_CPU) && !defined(XE_TARGET_DG2)
    if (fast_w2d) {
        const int w_wb   = H * 4;
        const int w_x0   = tn * 16;
        const int w_rows = (meta.down_n16 == 64u) ? (tiles_k * 2) : ((tiles_k * 3) >> 1);
        if (meta.down_n16 == 64u) {
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = sg_k; blk < n_kblk; blk += 2) {
                const ushort8 xraw = h2m_sg_load_us8((__global const ushort *)(act_r + (blk << 7)), lane);
                float ae = 0.0f, ao = 0.0f;
                xm_dec_step_k4_blk_w2d(w_down, w_wb, w_rows, w_x0, blk, xraw, &ae, &ao, lane);
                const float acc = ae + ao;
                if ((blk & 2) == 0) ks0 += acc;
                else                ks1 += acc;
            }
        } else {
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = sg_k; blk < n_kblk; blk += 2) {
                const ushort8 xraw = h2m_sg_load_us8((__global const ushort *)(act_r + (blk << 7)), lane);
                float ae = 0.0f, ao = 0.0f;
                xm_dec_step_k3_blk_w2d(w_down, w_wb, w_rows, w_x0, blk, xraw, &ae, &ao, lane);
                const float acc = ae + ao;
                if ((blk & 2) == 0) ks0 += acc;
                else                ks1 += acc;
            }
        }
    } else
#endif
    {
        __attribute__((opencl_unroll_hint(1)))
        for (int blk = sg_k; blk < n_kblk; blk += 2) {
            float a0 = 0.0f, a1 = 0.0f;
            h2m_accum_kblk_nat_2acc(w_down, act_r + (blk << 7) + (odd << 2),
                                    blk << 3, tiles_k, tiles_n, tn, meta.down_n16, meta.down_mask16, lane,
                                    &a0, &a1);
            const float s0 = a0 + sub_group_shuffle_xor(a0, 1);
            const float s1 = a1 + sub_group_shuffle_xor(a1, 1);
            const float sv = (odd == 0) ? s0 : s1;
            if ((blk & 2) == 0) ks0 += sv;
            else                ks1 += sv;
        }
    }

    if (fast_w2d) {
        slm_kred[sg_k][sg_n][lane]     = ks0;
        slm_kred[sg_k + 2][sg_n][lane] = ks1;
    } else {
        const int mc16 = (lane >> 1) + (odd << 3);
        slm_kred[sg_k][sg_n][mc16]     = ks0;
        slm_kred[sg_k + 2][sg_n][mc16] = ks1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_k == 0) {
        const float val = (slm_kred[0][sg_n][lane] + slm_kred[1][sg_n][lane])
                        + (slm_kred[2][sg_n][lane] + slm_kred[3][sg_n][lane]);
        if (d_hout == 2) slm_red[sg_n][lane] = xm_fwht16_lane(val, lane);
        else             slm_red[sg_n][lane] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_k == 0 && gn < H) {
        float val = slm_red[sg_n][lane];
        if (d_hout == 2) {
            val = xm_h8_row(slm_red[0][lane], slm_red[1][lane], slm_red[2][lane], slm_red[3][lane],
                            slm_red[4][lane], slm_red[5][lane], slm_red[6][lane], slm_red[7][lane], sg_n);
        } else if (d_hout == 1) {
            val = xm_fwht16_lane(val, lane) * XM_INV_SQRT16;
        }
        d_exp_out[(size_t)p * (size_t)H + (size_t)gn] = xm_f32_to_bf16_rne(val * (float)svh_d[gn] * (meta.down_g * XM_FOLD3_ALPHA));
    }
}

// H2 Specialized Grouped Exact-FP16 MoE XMX (nr==1, nr<=4, nr<=32 + Zero-Copy W2D Epilogue)
inline uint h2g_pair_f16(const ushort s0, const ushort s1) {
#if XM_H2_USE_FOLD3_F16
    const uint b0 = xm_bsum_b16_6400(s0);
    const uint b1 = xm_bsum_b16_6400(s1);
    const half2 ch = (half2)(as_half((ushort)XM_H2_FOLD3_C_F16_BITS), as_half((ushort)XM_H2_FOLD3_C_F16_BITS));
    const half2 dh = (half2)(as_half((ushort)XM_H2_FOLD3_D_F16_BITS), as_half((ushort)XM_H2_FOLD3_D_F16_BITS));
    const half2 u  = fma(as_half2(b0 | (b1 << 16)), ch, dh);
    return as_uint(fma(u, u * u, u));
#else
    return xm_pair_f16_cubic02(s0, s1);
#endif
}

inline float4 h2g_fwht16_fast_f4(float4 x, const uint m1, const uint m2, const uint m4, const uint m8) {
    return (float4)(
        xm_fwht16_fast(x.s0, m1, m2, m4, m8), xm_fwht16_fast(x.s1, m1, m2, m4, m8),
        xm_fwht16_fast(x.s2, m1, m2, m4, m8), xm_fwht16_fast(x.s3, m1, m2, m4, m8));
}

inline int8 h2g_pairs_to_vnni_perm(
    const uint c0_lo_x, const uint c0_lo_y, const uint c0_hi_x, const uint c0_hi_y,
    const uint c1_lo_x, const uint c1_lo_y, const uint c1_hi_x, const uint c1_hi_y,
    const int lane
) {
    const int odd = lane & 1;
    const uint r_lo_x = sub_group_shuffle_xor((odd == 0) ? c1_lo_x : c0_lo_x, 1);
    const uint r_lo_y = sub_group_shuffle_xor((odd == 0) ? c1_lo_y : c0_lo_y, 1);
    const uint r_hi_x = sub_group_shuffle_xor((odd == 0) ? c1_hi_x : c0_hi_x, 1);
    const uint r_hi_y = sub_group_shuffle_xor((odd == 0) ? c1_hi_y : c0_hi_y, 1);
    return (int8)(
        as_int((odd == 0) ? c0_lo_x : r_lo_x), as_int((odd == 0) ? c0_lo_y : r_lo_y),
        as_int((odd == 0) ? r_lo_x  : c1_lo_x), as_int((odd == 0) ? r_lo_y  : c1_lo_y),
        as_int((odd == 0) ? c0_hi_x : r_hi_x), as_int((odd == 0) ? c0_hi_y : r_hi_y),
        as_int((odd == 0) ? r_hi_x  : c1_hi_x), as_int((odd == 0) ? r_hi_y  : c1_hi_y)
    );
}

inline int8 h2g_unpack_k4_w2d_nat(const uint2 raw, const int lane) {
    const int  c1   = (lane >= 8);
    const uint px   = sub_group_shuffle_xor(raw.x, 8u);
    const uint py   = sub_group_shuffle_xor(raw.y, 8u);
    const uint ry_o = select(py, raw.y, c1);
#if defined(XEFITQ_PORTABLE_CPU)
    const uint prev_ry = select(sub_group_shuffle_up(ry_o, 1u), sub_group_broadcast(raw.y, 15u), (lane & 7) == 0);
#else
    const uint prev_ry = intel_sub_group_shuffle_up(ry_o, ry_o, 1u);
#endif
    const ushort2 hx = as_ushort2(raw.x), hy = as_ushort2(raw.y);
    const ushort2 hpx = as_ushort2(px),   hpy = as_ushort2(py);
    const ushort2 hpr = as_ushort2(prev_ry);
    const uint v0_e = select((uint)hx.s0,  (uint)hpx.s1, c1) | (select((uint)hpr.s1, (uint)hpx.s0, c1) << 16);
    const uint v1_e = select((uint)hy.s0,  (uint)hpy.s1, c1) | (select((uint)hx.s1,  (uint)hpy.s0, c1) << 16);
    const uint v0_o = select((uint)hpx.s0, (uint)hx.s1,  c1) | (select((uint)hy.s1,  (uint)hx.s0,  c1) << 16);
    const uint v1_o = select((uint)hpy.s0, (uint)hy.s1,  c1) | (select((uint)hpx.s1, (uint)hy.s0,  c1) << 16);
    return (int8)(
        as_int(h2g_pair_f16((ushort)(v0_e >> 12), (ushort)(v0_e >> 8))),
        as_int(h2g_pair_f16((ushort)(v1_e >> 12), (ushort)(v1_e >> 8))),
        as_int(h2g_pair_f16((ushort)(v0_o >> 12), (ushort)(v0_o >> 8))),
        as_int(h2g_pair_f16((ushort)(v1_o >> 12), (ushort)(v1_o >> 8))),
        as_int(h2g_pair_f16((ushort)(v0_e >>  4), (ushort)(v0_e >> 0))),
        as_int(h2g_pair_f16((ushort)(v1_e >>  4), (ushort)(v1_e >> 0))),
        as_int(h2g_pair_f16((ushort)(v0_o >>  4), (ushort)(v0_o >> 0))),
        as_int(h2g_pair_f16((ushort)(v1_o >>  4), (ushort)(v1_o >> 0)))
    );
}

inline int8 h2g_unpack_k3_w2d_nat(const uint t0, const uint t1, const uint t2, const int lane) {
    const int  c1     = (lane >= 8);
    const uint u2_o   = t2 >> 16;
#if defined(XEFITQ_PORTABLE_CPU)
    const uint prev_e = select(sub_group_shuffle_up(u2_o, 1u), sub_group_broadcast(u2_o, 7u), (lane & 7) == 0);
#else
    const uint prev_e = intel_sub_group_shuffle_up(u2_o, u2_o, 1u);
#endif
    const uint u0_e = t0 & 0xFFFFu, u1_e = t0 >> 16;
    const uint u2_e = t1 & 0xFFFFu, u0_o = t1 >> 16;
    const uint u1_o = t2 & 0xFFFFu;
    const uint hi_e = (prev_e << 16) | u0_e;
    const uint lo_e = (u1_e << 16) | u2_e;
    const uint a_e  = select(hi_e, (hi_e << 12) | (lo_e >> 20), c1);
    const uint b_e  = select((hi_e << 20) | (lo_e >> 12), lo_e, c1);
    const uint hi_o = (u2_e << 16) | u0_o;
    const uint lo_o = (u1_o << 16) | u2_o;
    const uint a_o  = select(hi_o, (hi_o << 12) | (lo_o >> 20), c1);
    const uint b_o  = select((hi_o << 20) | (lo_o >> 12), lo_o, c1);
    return (int8)(
        as_int(h2g_pair_f16((ushort)(a_e >> 13), (ushort)(a_e >> 10))),
        as_int(h2g_pair_f16((ushort)(b_e >>  9), (ushort)(b_e >>  6))),
        as_int(h2g_pair_f16((ushort)(a_o >> 13), (ushort)(a_o >> 10))),
        as_int(h2g_pair_f16((ushort)(b_o >>  9), (ushort)(b_o >>  6))),
        as_int(h2g_pair_f16((ushort)(a_e >>  7), (ushort)(a_e >>  4))),
        as_int(h2g_pair_f16((ushort)(b_e >>  3), (ushort)(b_e >>  0))),
        as_int(h2g_pair_f16((ushort)(a_o >>  7), (ushort)(a_o >>  4))),
        as_int(h2g_pair_f16((ushort)(b_o >>  3), (ushort)(b_o >>  0)))
    );
}

inline int8 h2g_unpack_k3p5_regs(const uint r0, const uint r1, const uint r2,
                                 const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = rotate(r0, 16u), a1 = rotate(r1, 16u), a2 = rotate(r2, 16u);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = h2m_shfl_prev_u32(v1 >> 8, lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16);
    const uint m1 = (v0 << 16) | (v1 >> 16);
    return h2g_pairs_to_vnni_perm(
        h2g_pair_f16((ushort)(m0 >> 13), (ushort)(m0 >>  9)),
        h2g_pair_f16((ushort)(v0 >>  1), (ushort)(m1 >> 13)),
        h2g_pair_f16((ushort)(m0 >>  6), (ushort)(m0 >>  2)),
        h2g_pair_f16((ushort)(m1 >> 10), (ushort)(m1 >>  6)),
        h2g_pair_f16((ushort)(v0 >> 15), (ushort)(v0 >> 11)),
        h2g_pair_f16((ushort)(m1 >>  3), (ushort)(v1 >> 15)),
        h2g_pair_f16((ushort)(v0 >>  8), (ushort)(v0 >>  4)),
        h2g_pair_f16((ushort)(v1 >> 12), (ushort)(v1 >>  8)), lane);
}

inline int8 h2g_unpack_k4p25_regs(const uint r0, const uint r1, const uint r2,
                                  const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = rotate(r0, 16u), a1 = rotate(r1, 16u), a2 = rotate(r2, 16u);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = a2 << boff;
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = h2m_shfl_prev_u32(m2 >> 12, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    return h2g_pairs_to_vnni_perm(
        h2g_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  8)),
        h2g_pair_f16((ushort)(m1 >> 10), (ushort)(m1 >>  6)),
        h2g_pair_f16((ushort)(m0 >>  4), (ushort)(d0 >> 15)),
        h2g_pair_f16((ushort)(m1 >>  2), (ushort)(d1 >> 13)),
        h2g_pair_f16((ushort)(d0 >> 11), (ushort)(d0 >>  7)),
        h2g_pair_f16((ushort)(d1 >>  9), (ushort)(d1 >>  5)),
        h2g_pair_f16((ushort)(d0 >>  3), (ushort)(m1 >> 14)),
        h2g_pair_f16((ushort)(d1 >>  1), (ushort)(m2 >> 12)), lane);
}

inline int8 h2g_unpack_k4p375_regs(const uint r0, const uint r1, const uint r2, const uint r3,
                                   const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = rotate(r0, 16u), a1 = rotate(r1, 16u), a2 = rotate(r2, 16u), a3 = rotate(r3, 16u);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = h2m_shfl_prev_u32(m2 >> 10, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    return h2g_pairs_to_vnni_perm(
        h2g_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  8)),
        h2g_pair_f16((ushort)(m1 >>  9), (ushort)(m1 >>  5)),
        h2g_pair_f16((ushort)(m0 >>  3), (ushort)(d0 >> 15)),
        h2g_pair_f16((ushort)(m1),       (ushort)(d1 >> 12)),
        h2g_pair_f16((ushort)(d0 >> 11), (ushort)(d0 >>  6)),
        h2g_pair_f16((ushort)(d1 >>  8), (ushort)(d1 >>  3)),
        h2g_pair_f16((ushort)(d0 >>  2), (ushort)(m1 >> 13)),
        h2g_pair_f16((ushort)(m2 >> 15), (ushort)(m2 >> 10)), lane);
}

inline int8 h2g_unpack_k4p5_regs(const uint r0, const uint r1, const uint r2,
                                 const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = rotate(r0, 16u), a1 = rotate(r1, 16u), a2 = rotate(r2, 16u);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint v2 = a2 << boff;
    const uint m2 = (v1 << 16) | (v2 >> 16);
    const uint prev16 = h2m_shfl_prev_u32(m2 >> 8, lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16);
    const uint m1 = (v0 << 16) | (v1 >> 16);
    return h2g_pairs_to_vnni_perm(
        h2g_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  7)),
        h2g_pair_f16((ushort)(m1 >>  8), (ushort)(m1 >>  3)),
        h2g_pair_f16((ushort)(m0 >>  3), (ushort)(v0 >> 14)),
        h2g_pair_f16((ushort)(v1 >> 15), (ushort)(v1 >> 10)),
        h2g_pair_f16((ushort)(v0 >> 10), (ushort)(v0 >>  5)),
        h2g_pair_f16((ushort)(v1 >>  6), (ushort)(v1 >>  1)),
        h2g_pair_f16((ushort)(v0 >>  1), (ushort)(m1 >> 12)),
        h2g_pair_f16((ushort)(m2 >> 13), (ushort)(m2 >>  8)), lane);
}

inline int8 h2g_unpack_k5_regs(const uint w0, const uint w1, const uint w2, const int lane) {
    const int odd = lane & 1;
    const uint u0 = odd ? (w0 >> 16)     : (w0 & 0xFFFFu);
    const uint u1 = odd ? (w1 & 0xFFFFu) : (w0 >> 16);
    const uint u2 = odd ? (w1 >> 16)     : (w1 & 0xFFFFu);
    const uint u3 = odd ? (w2 & 0xFFFFu) : (w1 >> 16);
    const uint u4 = odd ? (w2 >> 16)     : (w2 & 0xFFFFu);
    const uint up = h2m_shfl_prev_u32(u4, lane);
    const uint m0 = (up << 16) | u0;
    const uint v0 = (u0 << 16) | u1;
    const uint m1 = (u1 << 16) | u2;
    const uint v1 = (u2 << 16) | u3;
    const uint m2 = (u3 << 16) | u4;
    return h2g_pairs_to_vnni_perm(
        h2g_pair_f16((ushort)(m0 >> 11), (ushort)(m0 >>  6)),
        h2g_pair_f16((ushort)(m1 >>  3), (ushort)(v1 >> 14)),
        h2g_pair_f16((ushort)(m0 >>  1), (ushort)(v0 >> 12)),
        h2g_pair_f16((ushort)(v1 >>  9), (ushort)(v1 >>  4)),
        h2g_pair_f16((ushort)(v0 >>  7), (ushort)(v0 >>  2)),
        h2g_pair_f16((ushort)(m2 >> 15), (ushort)(m2 >> 10)),
        h2g_pair_f16((ushort)(m1 >> 13), (ushort)(m1 >>  8)),
        h2g_pair_f16((ushort)(m2 >>  5), (ushort)(m2)), lane);
}

#if defined(XEFITQ_PORTABLE_CPU) || defined(XE_TARGET_DG2)
#define H2G_DPAS_R1(KT, BV)   do { (void)(KT); (void)(BV); f_s += 0.0f; } while (0)
#define H2G_DPAS_R4(KT, BV)   do { (void)(KT); (void)(BV); f4 += (float4)(0.0f); } while (0)
#define H2G_DPAS_R32(KT, BV)  do { (void)(KT); (void)(BV); f0 += (float8)(0.0f); } while (0)
#define H2G_RUN_KLOOP(DPAS_M) do { (void)use_w2d; (void)p_n16; (void)p_m16; (void)w_base; (void)n_tile; (void)n_tiles_n; (void)k_tiles; is_nat_col = true; used_fold3 = false; } while (0)
#else
#define H2G_DPAS_R1(KT, BV) \
    do { \
        const ushort _a1 = intel_sub_group_block_read_us((__global const ushort *)(d_h16 + (long)row0 * (long)K + (long)((KT) << 4))); \
        f_s = intel_sub_group_f16_f16_matrix_mad_k16(as_short(_a1), (BV), f_s); \
    } while (0)
#define H2G_DPAS_R4(KT, BV) \
    do { \
        const ushort _a0 = intel_sub_group_block_read_us((__global const ushort *)(d_h16 + (long)(row0 + 0) * (long)K + (long)((KT) << 4))); \
        const ushort _a1 = (nr > 1) ? intel_sub_group_block_read_us((__global const ushort *)(d_h16 + (long)(row0 + 1) * (long)K + (long)((KT) << 4))) : (ushort)0; \
        const ushort _a2 = (nr > 2) ? intel_sub_group_block_read_us((__global const ushort *)(d_h16 + (long)(row0 + 2) * (long)K + (long)((KT) << 4))) : (ushort)0; \
        const ushort _a3 = (nr > 3) ? intel_sub_group_block_read_us((__global const ushort *)(d_h16 + (long)(row0 + 3) * (long)K + (long)((KT) << 4))) : (ushort)0; \
        f4 = intel_sub_group_f16_f16_matrix_mad_k16(as_short4((ushort4)(_a0, _a1, _a2, _a3)), (BV), f4); \
    } while (0)
#define H2G_DPAS_R32(KT, BV) \
    do { \
        if (nr <= 8) { \
            ushort _a0[8]; \
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)d_h16, K * 2, P, K * 2, (int2)((KT) << 4, row0), _a0); \
            f0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[0])), (BV), f0); \
        } else if (nr <= 16) { \
            ushort _a0[16]; \
            intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)d_h16, K * 2, P, K * 2, (int2)((KT) << 4, row0), _a0); \
            f0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[0])), (BV), f0); \
            f1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[8])), (BV), f1); \
        } else { \
            ushort _a0[32]; \
            intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)d_h16, K * 2, P, K * 2, (int2)((KT) << 4, row0), _a0); \
            f0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[0])),  (BV), f0); \
            f1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[8])),  (BV), f1); \
            f2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[16])), (BV), f2); \
            if (nr > 24) f3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[24])), (BV), f3); \
        } \
    } while (0)

#define H2G_RUN_KLOOP(DPAS_M) \
    do { \
        if (use_w2d && p_n16 == 64u && p_m16 == 0u && ((k_tiles & 3) == 0)) { \
            is_nat_col = true; used_fold3 = (XM_H2_USE_FOLD3_F16 != 0); \
            const int w_wb = N * 4, w_rows = k_tiles * 2, w_x0 = n_tile * 16; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 4) { \
                const uint8 w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
                    (long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, kt * 2)); \
                DPAS_M(kt + 0, h2g_unpack_k4_w2d_nat((uint2)(w.s0, w.s1), lane)); \
                DPAS_M(kt + 1, h2g_unpack_k4_w2d_nat((uint2)(w.s2, w.s3), lane)); \
                DPAS_M(kt + 2, h2g_unpack_k4_w2d_nat((uint2)(w.s4, w.s5), lane)); \
                DPAS_M(kt + 3, h2g_unpack_k4_w2d_nat((uint2)(w.s6, w.s7), lane)); \
            } \
        } else if (use_w2d && p_n16 == 48u && p_m16 == 0u && ((k_tiles & 7) == 0)) { \
            is_nat_col = true; used_fold3 = (XM_H2_USE_FOLD3_F16 != 0); \
            const int w_wb = N * 4, w_rows = (k_tiles * 3) >> 1, w_x0 = n_tile * 16; \
            const int c1 = (lane >= 8); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; kt += 8) { \
                const int y0 = (kt >> 1) * 3; \
                const uint8 wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
                    (long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0)); \
                const uint4 wb = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1( \
                    (long)w_base, w_wb - 1, w_rows - 1, w_wb - 1, (int2)(w_x0, y0 + 8)); \
                { const uint p0=sub_group_shuffle_xor(wa.s0,8u), p1=sub_group_shuffle_xor(wa.s1,8u), p2=sub_group_shuffle_xor(wa.s2,8u); \
                  DPAS_M(kt+0, h2g_unpack_k3_w2d_nat(select(wa.s0,p0,c1), select(wa.s1,p1,c1), select(p0,wa.s0,c1), lane)); \
                  DPAS_M(kt+1, h2g_unpack_k3_w2d_nat(select(wa.s2,p2,c1), select(p1,wa.s1,c1), select(p2,wa.s2,c1), lane)); } \
                { const uint p0=sub_group_shuffle_xor(wa.s3,8u), p1=sub_group_shuffle_xor(wa.s4,8u), p2=sub_group_shuffle_xor(wa.s5,8u); \
                  DPAS_M(kt+2, h2g_unpack_k3_w2d_nat(select(wa.s3,p0,c1), select(wa.s4,p1,c1), select(p0,wa.s3,c1), lane)); \
                  DPAS_M(kt+3, h2g_unpack_k3_w2d_nat(select(wa.s5,p2,c1), select(p1,wa.s4,c1), select(p2,wa.s5,c1), lane)); } \
                { const uint p0=sub_group_shuffle_xor(wa.s6,8u), p1=sub_group_shuffle_xor(wa.s7,8u), p2=sub_group_shuffle_xor(wb.s0,8u); \
                  DPAS_M(kt+4, h2g_unpack_k3_w2d_nat(select(wa.s6,p0,c1), select(wa.s7,p1,c1), select(p0,wa.s6,c1), lane)); \
                  DPAS_M(kt+5, h2g_unpack_k3_w2d_nat(select(wb.s0,p2,c1), select(p1,wa.s7,c1), select(p2,wb.s0,c1), lane)); } \
                { const uint p0=sub_group_shuffle_xor(wb.s1,8u), p1=sub_group_shuffle_xor(wb.s2,8u), p2=sub_group_shuffle_xor(wb.s3,8u); \
                  DPAS_M(kt+6, h2g_unpack_k3_w2d_nat(select(wb.s1,p0,c1), select(wb.s2,p1,c1), select(p0,wb.s1,c1), lane)); \
                  DPAS_M(kt+7, h2g_unpack_k3_w2d_nat(select(wb.s3,p2,c1), select(p1,wb.s2,c1), select(p2,wb.s3,c1), lane)); } \
            } \
        } else if (p_n16 == 56u && p_m16 == 0xAAAAu) { \
            used_fold3 = (XM_H2_USE_FOLD3_F16 != 0); \
            const uint sb = (uint)lane * 56u, u0 = sb >> 5, u2 = select(u0 + 2u, 0u, u0 + 2u == 28u); \
            const uint boff = sb & 31u, rsh = (32u - boff) & 31u, nz = (uint)(-(int)(boff != 0u)); \
            const long step = (long)n_tiles_n * 28L; \
            __global const uint *tw = (__global const uint *)w_base + (long)n_tile * 28L; \
            uint2 c01 = vload2(0, tw + u0); uint c2 = tw[u2]; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; ++kt) { \
                uint2 n01 = c01; uint n2 = c2; \
                if (kt + 1 < k_tiles) { tw += step; n01 = vload2(0, tw + u0); n2 = tw[u2]; } \
                DPAS_M(kt, h2g_unpack_k3p5_regs(c01.x, c01.y, c2, boff, rsh, nz, lane)); \
                c01 = n01; c2 = n2; \
            } \
        } else if (p_n16 == 68u && p_m16 == 0x8888u) { \
            used_fold3 = (XM_H2_USE_FOLD3_F16 != 0); \
            const uint sb = (uint)lane * 68u, u0 = sb >> 5, u2 = min(u0 + 2u, 33u); \
            const uint boff = sb & 31u, rsh = (32u - boff) & 31u, nz = (uint)(-(int)(boff != 0u)); \
            const long step = (long)n_tiles_n * 34L; \
            __global const uint *tw = (__global const uint *)w_base + (long)n_tile * 34L; \
            uint2 c01 = vload2(0, tw + u0); uint c2 = tw[u2]; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; ++kt) { \
                uint2 n01 = c01; uint n2 = c2; \
                if (kt + 1 < k_tiles) { tw += step; n01 = vload2(0, tw + u0); n2 = tw[u2]; } \
                DPAS_M(kt, h2g_unpack_k4p25_regs(c01.x, c01.y, c2, boff, rsh, nz, lane)); \
                c01 = n01; c2 = n2; \
            } \
        } else if (p_n16 == 70u && p_m16 == 0xA4A4u) { \
            used_fold3 = (XM_H2_USE_FOLD3_F16 != 0); \
            const uint sb = (uint)lane * 70u, u0 = sb >> 5, u2 = min(u0 + 2u, 34u), u3 = min(u0 + 3u, 34u); \
            const uint boff = sb & 31u, rsh = (32u - boff) & 31u, nz = (uint)(-(int)(boff != 0u)); \
            const long step = (long)n_tiles_n * 35L; \
            __global const uint *tw = (__global const uint *)w_base + (long)n_tile * 35L; \
            uint2 c01 = vload2(0, tw + u0); uint c2 = tw[u2], c3 = tw[u3]; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; ++kt) { \
                uint2 n01 = c01; uint n2 = c2, n3 = c3; \
                if (kt + 1 < k_tiles) { tw += step; n01 = vload2(0, tw + u0); n2 = tw[u2]; n3 = tw[u3]; } \
                DPAS_M(kt, h2g_unpack_k4p375_regs(c01.x, c01.y, c2, c3, boff, rsh, nz, lane)); \
                c01 = n01; c2 = n2; c3 = n3; \
            } \
        } else if (p_n16 == 72u && p_m16 == 0xAAAAu) { \
            used_fold3 = (XM_H2_USE_FOLD3_F16 != 0); \
            const uint sb = (uint)lane * 72u, u0 = sb >> 5, u2 = u0 + 2u; \
            const uint boff = sb & 31u, rsh = (32u - boff) & 31u, nz = (uint)(-(int)(boff != 0u)); \
            const long step = (long)n_tiles_n * 36L; \
            __global const uint *tw = (__global const uint *)w_base + (long)n_tile * 36L; \
            uint2 c01 = vload2(0, tw + u0); uint c2 = tw[u2]; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; ++kt) { \
                uint2 n01 = c01; uint n2 = c2; \
                if (kt + 1 < k_tiles) { tw += step; n01 = vload2(0, tw + u0); n2 = tw[u2]; } \
                DPAS_M(kt, h2g_unpack_k4p5_regs(c01.x, c01.y, c2, boff, rsh, nz, lane)); \
                c01 = n01; c2 = n2; \
            } \
        } else if (p_n16 == 80u && p_m16 == 0u) { \
            used_fold3 = (XM_H2_USE_FOLD3_F16 != 0); \
            const int odd = lane & 1, p5 = (lane >> 1) * 5 + (odd << 1); \
            const long step = (long)n_tiles_n * 40L; \
            __global const uint *tw = (__global const uint *)w_base + (long)n_tile * 40L + (long)p5; \
            uint2 c01 = vload2(0, tw); uint c2 = tw[2]; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; ++kt) { \
                uint2 n01 = c01; uint n2 = c2; \
                if (kt + 1 < k_tiles) { tw += step; n01 = vload2(0, tw); n2 = tw[2]; } \
                DPAS_M(kt, h2g_unpack_k5_regs(c01.x, c01.y, c2, lane)); \
                c01 = n01; c2 = n2; \
            } \
        } else if ((p_n16 & 1u) == 0u) { \
            used_fold3 = false; \
            const uint end_b = (uint)lane * p_n16; \
            const uint sb = (end_b < 16u) ? (p_n16 * 16u + end_b - 16u) : (end_b - 16u); \
            const uint n32 = p_n16 >> 1; \
            const uint u0i = sb >> 5, u1i = xm_wrap_idx(u0i + 1u, n32), u2i = xm_wrap_idx(u1i + 1u, n32); \
            const uint u3i = xm_wrap_idx(u2i + 1u, n32), u4i = xm_wrap_idx(u3i + 1u, n32); \
            const uint boff = sb & 31u, rsh = (32u - boff) & 31u, nz = (uint)(-(int)(boff != 0u)); \
            uint sp0 = 0u, sp1 = 0u, sp2 = 0u, sp3 = 0u, lom = 0u; \
            xm_prep_even_shifts(p_n16, p_m16, &sp0, &sp1, &sp2, &sp3, &lom); \
            const long step_u32 = (long)n_tiles_n * (long)n32; \
            __global const uint *tw32_p = (__global const uint *)w_base + (long)n_tile * (long)n32; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; ++kt) { \
                DPAS_M(kt, xm_unpack_even_fast_f16_perm(tw32_p + (long)kt * step_u32, p_n16, \
                    u0i, u1i, u2i, u3i, u4i, boff, rsh, nz, sp0, sp1, sp2, sp3, lom, lane)); \
            } \
        } else { \
            used_fold3 = false; \
            const uint end_b = (uint)lane * p_n16; \
            const uint sb = (end_b < 16u) ? (p_n16 * 16u + end_b - 16u) : (end_b - 16u); \
            const uint u0i = sb >> 4, boff = sb & 15u, rsh = (32u - boff) & 31u, nz = (uint)(-(int)(boff != 0u)); \
            const uint ka = p_n16 >> 4; \
            const long step_u16 = (long)n_tiles_n * (long)p_n16; \
            __global const ushort *tw16_p = (__global const ushort *)w_base + (long)n_tile * (long)p_n16; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = 0; kt < k_tiles; ++kt) { \
                DPAS_M(kt, xm_unpack_generic_u16_f16_perm(tw16_p + (long)kt * step_u16, p_n16, \
                    u0i, boff, rsh, nz, ka, p_m16, lane)); \
            } \
        } \
    } while (0)
#endif

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_moe_grp_xmx_f16_m32_h2(
    __global const uchar                    *__restrict d_slab,
    __global const XeFitqV4MoeExpertDevMeta *__restrict d_exp_meta,
    __global const half                     *__restrict d_svh_all,
    __global const int                      *__restrict d_tiles,
    __global const int                      *__restrict d_ntiles,
    __global const int                      *__restrict d_perm,
    __global const half                     *__restrict d_h16_0,
    __global const half                     *__restrict d_h16_1,
    __global ushort                         *__restrict d_out,
    const ulong expert_stride_bytes,
    const uint  svh_stride,
    const int   P,
    const int   K,
    const int   N,
    const int   I_local,
    const int   proj_base,
    const int   filter_exact_only,
    const int   row_splits,
    const int   E_total,
    const int   E_loc,
    const int   ep_rank,
    const int   ep_size
) {
    __local float slm_epi[8][8][16] __attribute__((aligned(64)));
    const int wg_x   = (int)get_group_id(0);
    const int t      = (int)get_group_id(1);
    const int raw_z  = (int)get_group_id(2);
    const int rs     = (row_splits > 1) ? row_splits : 1;
    const int gz     = raw_z / rs;
    const int r_blk  = (raw_z % rs) << 5;
    if (t >= d_ntiles[0]) return;
    const int e        = d_tiles[3 * t + 0];
    const int row0_tot = d_tiles[3 * t + 1];
    const int nr_tot   = d_tiles[3 * t + 2];
    if (r_blk >= nr_tot) return;
    const int row0  = row0_tot + r_blk;
    const int nr    = (nr_tot - r_blk < 32) ? (nr_tot - r_blk) : 32;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int pj    = proj_base + gz;
    const int wg_n0 = wg_x << 7;
    __global ushort *Y_out = d_out + (size_t)gz * (size_t)P * (size_t)N;

    const int slot_e = xm_resolve_local_slot(e, E_total, E_loc, ep_rank, ep_size);
    if (slot_e < 0) {
        if (pj == 2) {
            const int col = wg_n0 + sg * 16 + lane;
            if (col < N) {
                for (int rr = 0; rr < nr; ++rr) {
                    const long dr = (d_perm != 0) ? (long)d_perm[row0 + rr] : (long)(row0 + rr);
                    Y_out[dr * (long)N + (long)col] = (ushort)0;
                }
            }
        }
        return;
    }

    __global const half *d_h16 = (gz == 0) ? d_h16_0 : d_h16_1;
    const XeFitqV4MoeExpertDevMeta meta = d_exp_meta[slot_e];
    const uint  p_off   = (pj == 0) ? meta.gate_off    : ((pj == 1) ? meta.up_off    : meta.down_off);
    const uint  p_n16   = (pj == 0) ? meta.gate_n16    : ((pj == 1) ? meta.up_n16    : meta.down_n16);
    const uint  p_m16   = (pj == 0) ? meta.gate_mask16 : ((pj == 1) ? meta.up_mask16 : meta.down_mask16);
    const uint  p_flags = (pj == 0) ? meta.gate_flags  : ((pj == 1) ? meta.up_flags  : meta.down_flags);
    if (filter_exact_only != 0 && (p_flags & XF_MOE_FLAG_EXACT_FP16) == 0u) return;
    const bool  use_w2d = (p_flags & XF_MOE_FLAG_W_2D_LAYOUT) != 0u;
    const float base_g  = (pj == 0) ? meta.gate_g : ((pj == 1) ? meta.up_g : meta.down_g);
    const int   p_hout  = (int)((p_flags >> XF_MOE_FLAG_H_OUT_SHIFT) & 3u);
    __global const uchar *w_base = d_slab + (ulong)slot_e * expert_stride_bytes + (ulong)p_off;
    __global const half  *svh_p  = d_svh_all + (size_t)slot_e * (size_t)svh_stride + (size_t)(pj * I_local);
    const int n_tile    = (wg_n0 >> 4) + sg;
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;
    const uint m1 = (lane & 1) ? 0x80000000u : 0u;
    const uint m2 = (lane & 2) ? 0x80000000u : 0u;
    const uint m4 = (lane & 4) ? 0x80000000u : 0u;
    const uint m8 = (lane & 8) ? 0x80000000u : 0u;

    bool is_nat_col = false;
    bool used_fold3 = false;

    if (nr == 1) {
        float f_s = 0.0f;
        H2G_RUN_KLOOP(H2G_DPAS_R1);
        const float p_g    = used_fold3 ? (base_g * XM_H2_FOLD3_ALPHA_F16) : base_g;
        const float k_h128 = p_g * XM_INV_SQRT128;
        float nat_s = f_s;
        if (!is_nat_col) {
            const int my_col = (lane >> 1) | ((lane & 1) << 3);
            slm_epi[sg][0][my_col] = f_s;
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            nat_s = slm_epi[sg][0][lane];
        }
        const long dr = (d_perm != 0) ? (long)d_perm[row0] : (long)row0;
        if (p_hout == 2) {
            slm_epi[sg][0][lane] = xm_fwht16_fast(nat_s, m1, m2, m4, m8);
            barrier(CLK_LOCAL_MEM_FENCE);
            const int col = wg_n0 + sg * 16 + lane;
            const float s0 = slm_epi[0][0][lane], s1 = slm_epi[1][0][lane];
            const float s2 = slm_epi[2][0][lane], s3 = slm_epi[3][0][lane];
            const float s4 = slm_epi[4][0][lane], s5 = slm_epi[5][0][lane];
            const float s6 = slm_epi[6][0][lane], s7 = slm_epi[7][0][lane];
            const float a0 = s0 + ((sg & 1) ? -s1 : s1), a1 = s2 + ((sg & 1) ? -s3 : s3);
            const float a2 = s4 + ((sg & 1) ? -s5 : s5), a3 = s6 + ((sg & 1) ? -s7 : s7);
            const float b0 = a0 + ((sg & 2) ? -a1 : a1), b1 = a2 + ((sg & 2) ? -a3 : a3);
            const float h  = b0 + ((sg & 4) ? -b1 : b1);
            if (col < N) Y_out[dr * (long)N + (long)col] = h2m_f32_to_bf16_hw(h * (k_h128 * (float)svh_p[col]));
        } else {
            const int col = wg_n0 + sg * 16 + lane;
            if (col < N) {
                const float ksc = (p_hout == 1) ? (p_g * XM_INV_SQRT16) : p_g;
                const float v   = (p_hout == 1) ? xm_fwht16_fast(nat_s, m1, m2, m4, m8) : nat_s;
                Y_out[dr * (long)N + (long)col] = h2m_f32_to_bf16_hw(v * (ksc * (float)svh_p[col]));
            }
        }
        return;
    }

    if (nr <= 4) {
        float4 f4 = (float4)(0.0f);
        H2G_RUN_KLOOP(H2G_DPAS_R4);
        const float p_g    = used_fold3 ? (base_g * XM_H2_FOLD3_ALPHA_F16) : base_g;
        const float k_h128 = p_g * XM_INV_SQRT128;
        float4 nat4 = f4;
        if (!is_nat_col) {
            const int my_col = (lane >> 1) | ((lane & 1) << 3);
            slm_epi[sg][0][my_col] = f4.s0; slm_epi[sg][1][my_col] = f4.s1;
            slm_epi[sg][2][my_col] = f4.s2; slm_epi[sg][3][my_col] = f4.s3;
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            nat4 = (float4)(slm_epi[sg][0][lane], slm_epi[sg][1][lane], slm_epi[sg][2][lane], slm_epi[sg][3][lane]);
        }
        if (p_hout == 2) {
            const float4 w4 = h2g_fwht16_fast_f4(nat4, m1, m2, m4, m8);
            slm_epi[sg][0][lane] = w4.s0; slm_epi[sg][1][lane] = w4.s1;
            slm_epi[sg][2][lane] = w4.s2; slm_epi[sg][3][lane] = w4.s3;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg < nr) {
                const ushort8 svr = h2m_sg_load_us8((__global const ushort *)(svh_p + wg_n0), lane);
                const float s0 = slm_epi[0][sg][lane], s1 = slm_epi[1][sg][lane];
                const float s2 = slm_epi[2][sg][lane], s3 = slm_epi[3][sg][lane];
                const float s4 = slm_epi[4][sg][lane], s5 = slm_epi[5][sg][lane];
                const float s6 = slm_epi[6][sg][lane], s7 = slm_epi[7][sg][lane];
                const float a0 = s0 + s1, a1 = s0 - s1, a2 = s2 + s3, a3 = s2 - s3;
                const float a4 = s4 + s5, a5 = s4 - s5, a6 = s6 + s7, a7 = s6 - s7;
                const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
                const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
                const ushort8 ob = (ushort8)(
                    h2m_f32_to_bf16_hw((b0 + b4) * (k_h128 * (float)as_half(svr.s0))),
                    h2m_f32_to_bf16_hw((b1 + b5) * (k_h128 * (float)as_half(svr.s1))),
                    h2m_f32_to_bf16_hw((b2 + b6) * (k_h128 * (float)as_half(svr.s2))),
                    h2m_f32_to_bf16_hw((b3 + b7) * (k_h128 * (float)as_half(svr.s3))),
                    h2m_f32_to_bf16_hw((b0 - b4) * (k_h128 * (float)as_half(svr.s4))),
                    h2m_f32_to_bf16_hw((b1 - b5) * (k_h128 * (float)as_half(svr.s5))),
                    h2m_f32_to_bf16_hw((b2 - b6) * (k_h128 * (float)as_half(svr.s6))),
                    h2m_f32_to_bf16_hw((b3 - b7) * (k_h128 * (float)as_half(svr.s7))));
                const long dr = (d_perm != 0) ? (long)d_perm[row0 + sg] : (long)(row0 + sg);
                h2m_sg_store_us8(Y_out + dr * (long)N + (long)wg_n0, ob, lane);
            }
        } else {
            const float ksc = (p_hout == 1) ? (p_g * XM_INV_SQRT16) : p_g;
            const int col = wg_n0 + sg * 16 + lane;
            const float sv = (col < N) ? (float)svh_p[col] : 0.0f;
            #pragma unroll
            for (int e_i = 0; e_i < 4; ++e_i) {
                if (e_i < nr && col < N) {
                    const long dr = (d_perm != 0) ? (long)d_perm[row0 + e_i] : (long)(row0 + e_i);
                    float v = nat4[e_i];
                    if (p_hout == 1) v = xm_fwht16_fast(v, m1, m2, m4, m8);
                    Y_out[dr * (long)N + (long)col] = h2m_f32_to_bf16_hw(v * (ksc * sv));
                }
            }
        }
        return;
    }

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);
    H2G_RUN_KLOOP(H2G_DPAS_R32);
    const float p_g    = used_fold3 ? (base_g * XM_H2_FOLD3_ALPHA_F16) : base_g;
    const float k_h128 = p_g * XM_INV_SQRT128;

    const int my_col = (lane >> 1) | ((lane & 1) << 3);
    const ushort8 svr = h2m_sg_load_us8((__global const ushort *)(svh_p + wg_n0), lane);
    const float sv0 = (float)as_half(svr.s0), sv1 = (float)as_half(svr.s1);
    const float sv2 = (float)as_half(svr.s2), sv3 = (float)as_half(svr.s3);
    const float sv4 = (float)as_half(svr.s4), sv5 = (float)as_half(svr.s5);
    const float sv6 = (float)as_half(svr.s6), sv7 = (float)as_half(svr.s7);

    #define H2G_EPI8(FV, ROFF) \
        do { \
            if ((ROFF) < nr) { \
                float8 _nat = (FV); \
                if (!is_nat_col) { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) slm_epi[sg][_e][my_col] = (FV)[_e]; \
                    sub_group_barrier(CLK_LOCAL_MEM_FENCE); \
                    _nat = (float8)(slm_epi[sg][0][lane], slm_epi[sg][1][lane], slm_epi[sg][2][lane], slm_epi[sg][3][lane], \
                                    slm_epi[sg][4][lane], slm_epi[sg][5][lane], slm_epi[sg][6][lane], slm_epi[sg][7][lane]); \
                } \
                if (p_hout == 2) { \
                    const float8 _w = xm_fwht16_fast_f8(_nat, m1, m2, m4, m8); \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) slm_epi[sg][_e][lane] = _w[_e]; \
                    barrier(CLK_LOCAL_MEM_FENCE); \
                    const int _rl = (ROFF) + sg; \
                    if (_rl < nr) { \
                        const float _s0 = slm_epi[0][sg][lane], _s1 = slm_epi[1][sg][lane]; \
                        const float _s2 = slm_epi[2][sg][lane], _s3 = slm_epi[3][sg][lane]; \
                        const float _s4 = slm_epi[4][sg][lane], _s5 = slm_epi[5][sg][lane]; \
                        const float _s6 = slm_epi[6][sg][lane], _s7 = slm_epi[7][sg][lane]; \
                        const float _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                        const float _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                        const float _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                        const float _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                        const ushort8 _ob = (ushort8)( \
                            h2m_f32_to_bf16_hw((_b0 + _b4) * (k_h128 * sv0)), h2m_f32_to_bf16_hw((_b1 + _b5) * (k_h128 * sv1)), \
                            h2m_f32_to_bf16_hw((_b2 + _b6) * (k_h128 * sv2)), h2m_f32_to_bf16_hw((_b3 + _b7) * (k_h128 * sv3)), \
                            h2m_f32_to_bf16_hw((_b0 - _b4) * (k_h128 * sv4)), h2m_f32_to_bf16_hw((_b1 - _b5) * (k_h128 * sv5)), \
                            h2m_f32_to_bf16_hw((_b2 - _b6) * (k_h128 * sv6)), h2m_f32_to_bf16_hw((_b3 - _b7) * (k_h128 * sv7))); \
                        const long _dr = (d_perm != 0) ? (long)d_perm[row0 + _rl] : (long)(row0 + _rl); \
                        h2m_sg_store_us8(Y_out + _dr * (long)N + (long)wg_n0, _ob, lane); \
                    } \
                    if ((ROFF) + 8 < nr) barrier(CLK_LOCAL_MEM_FENCE); \
                } else { \
                    const float _ksc = (p_hout == 1) ? (p_g * XM_INV_SQRT16) : p_g; \
                    const int _col = wg_n0 + sg * 16 + lane; \
                    const float _sv = (_col < N) ? (float)svh_p[_col] : 0.0f; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const int _rl = (ROFF) + _e; \
                        if (_rl < nr && _col < N) { \
                            const long _dr = (d_perm != 0) ? (long)d_perm[row0 + _rl] : (long)(row0 + _rl); \
                            float _v = _nat[_e]; \
                            if (p_hout == 1) _v = xm_fwht16_fast(_v, m1, m2, m4, m8); \
                            Y_out[_dr * (long)N + (long)_col] = h2m_f32_to_bf16_hw(_v * (_ksc * _sv)); \
                        } \
                    } \
                } \
            } \
        } while (0)
    H2G_EPI8(f0,  0);
    H2G_EPI8(f1,  8);
    H2G_EPI8(f2, 16);
    H2G_EPI8(f3, 24);
    #undef H2G_EPI8
}
#undef H2G_RUN_KLOOP
#undef H2G_DPAS_R1
#undef H2G_DPAS_R4
#undef H2G_DPAS_R32

