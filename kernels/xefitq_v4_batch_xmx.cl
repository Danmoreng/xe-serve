// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// @parity-family: kroq_decode_verify
//
// KroQ / XeFITQ v4.1 Single-Pass Direct-Register INT8 XMX Batch & Spec-Verify Kernels
// Targets: Intel Arc Pro B70 / B65 (bmg_g31, 32 Xe-cores) &
//          Intel Arc B580 / B60 / B50 (bmg_g21, 20 Xe-cores).
//
// Eliminates the 2-pass DRAM weight-strip roundtrip for M = 2..32 across ALL
// KroQ-v1 bitrates n16 in [24, 80] (state_bits == 16), WITH fused H_128_out
// epilogue + svh scaling + optional residual add + arbitrary ldc/col_off/n_out,
// plus optional zero-sync L2-resident cross-WG Split-K (k_splits > 1) for full
// wave saturation on skinny/non-64-aligned N shapes.
//
// Compiled at 128-GRF with ZERO spill on bmg_g21 & bmg_g31, ZERO FP64 in .spv,
// ZERO SLM weight LUTs, and ZERO a0 indirect register addressing.
//
// Kernels (36 total):
//   INT8 0x3600 (23 kernels = 11 bitrate modes x {m16, m32} + 1 splitk_epilogue):
//     xefitq_v4_batch_xmx_m16_{k2,k2p5,k3,k3p5,k3p75,k4,k4p5,k5,even_le48,even_gt48,generic}
//     xefitq_v4_batch_xmx_m32_{k2,k2p5,k3,k3p5,k3p75,k4,k4p5,k5,even_le48,even_gt48,generic}
//     xefitq_v4_batch_xmx_splitk_epilogue
//   Exact-FP16 Horner cubic02 (13 kernels = 6 bitrate modes x {m16, m32} + 1 f16 splitk_epilogue):
//     xefitq_v4_batch_xmx_f16_m16_{k4,k5,k5p5,k6,even_gt48,generic}
//     xefitq_v4_batch_xmx_f16_m32_{k4,k5,k5p5,k6,even_gt48,generic}
//     xefitq_v4_batch_xmx_f16_splitk_epilogue

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define XB_EXL3_MUL1_MULT   0x83DCD12Du
#define XB_EXL3_C_H_BITS    0x1EEEu
#define XB_EXL3_D_H_BITS    0xC931u
#define XB_C0_3600_BITS     0x1F6Cu
#define XB_C1_3600_BITS     0x08BFu
#define XB_BIAS_3600        0x3600u
#define XB_CUBIC_C0_BITS    0x3B95u
#define XB_CUBIC_C1_BITS    0x24D9u
#define XB_INV_SQRT128_F32  0.08838834764831845f

// Tunable K-slices per WG (4 -> Local=512 = 2 WGs/Xe-core on bmg_g21 & bmg_g31).
#ifndef XB_KS
#define XB_KS 4
#endif
#define XB_WG_THREADS (XB_KS * 128)

inline float xb_bf16_to_f32(const ushort b) {
    return as_float(((uint)b) << 16);
}

#ifdef XEFITQ_PORTABLE_CPU
inline ushort xb_f32_to_bf16(const float f) {
    const uint x = as_uint(f);
    const uint rounding_bias = 0x7FFFu + ((x >> 16) & 1u);
    return (ushort)((x + rounding_bias) >> 16);
}
inline uint xb_bsum_b16_6400(const ushort s) {
    const uint p = (uint)s * XB_EXL3_MUL1_MULT;
    return ((p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu)) + 0x6400u;
}
#else
inline ushort xb_f32_to_bf16(const float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
inline uint xb_bsum_b16_6400(const ushort s) {
    return dot_acc_sat(as_uchar4((uint)s * XB_EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
}
#endif

inline uchar xb_s8_3600_byte(const ushort s) {
    const uint b = xb_bsum_b16_6400(s);
    const half c_h  = as_half((ushort)XB_EXL3_C_H_BITS);
    const half d_h  = as_half((ushort)XB_EXL3_D_H_BITS);
    const half c0_s = as_half((ushort)XB_C0_3600_BITS);
    const half c1_s = as_half((ushort)XB_C1_3600_BITS);
    const half bias = as_half((ushort)XB_BIAS_3600);
    const half t    = fma(as_half((ushort)b), c_h, d_h);
    const half t2   = t * t;
    const half poly = fma(c1_s, t2, c0_s);
    return (uchar)(as_ushort(fma(t, poly, bias)) & 0xFFu);
}

inline uint xb_quad_s8_3600(const ushort s0, const ushort s1, const ushort s2, const ushort s3) {
    const ushort4 bv = (ushort4)(
        (ushort)xb_bsum_b16_6400(s0), (ushort)xb_bsum_b16_6400(s1),
        (ushort)xb_bsum_b16_6400(s2), (ushort)xb_bsum_b16_6400(s3));
    const half4 c_h  = (half4)(as_half((ushort)XB_EXL3_C_H_BITS));
    const half4 d_h  = (half4)(as_half((ushort)XB_EXL3_D_H_BITS));
    const half4 c0_s = (half4)(as_half((ushort)XB_C0_3600_BITS));
    const half4 c1_s = (half4)(as_half((ushort)XB_C1_3600_BITS));
    const half4 bias = (half4)(as_half((ushort)XB_BIAS_3600));
    const half4 t    = fma(as_half4(bv), c_h, d_h);
    const half4 poly = fma(c1_s, t * t, c0_s);
    const ushort4 q  = as_ushort4(fma(t, poly, bias));
    return as_uint((uchar4)((uchar)q.x, (uchar)q.y, (uchar)q.z, (uchar)q.w));
}

inline uint xb_load_be16(const uint w_le) {
    return rotate(w_le, 16u);
}

// Branchless circular lane-(lane-1) shuffle (zero redundant global load, zero a0).
inline uint xb_shfl_prev_u32(const uint cur, const int lane) {
    const uint w15 = sub_group_broadcast(cur, 15u);
    const uint up  = sub_group_shuffle_up(cur, 1u);
    return select(up, w15, lane == 0);
}

// 4-bit cyclic left-rotate pull permutation: v_out[l] = v_in[((l & 7) << 1) | ((l >> 3) & 1)]
// Used only once in the direct-store epilogue when 2D block write is active (zero K-loop cost).
inline uint xb_rotl4_lane(uint v, const int lane) {
    const uint p1 = sub_group_shuffle_xor(v, 3);
    v = (((lane ^ (lane >> 1)) & 1) != 0) ? p1 : v;
    const uint p2 = sub_group_shuffle_xor(v, 6);
    v = ((((lane >> 1) ^ (lane >> 2)) & 1) != 0) ? p2 : v;
    const uint p3 = sub_group_shuffle_xor(v, 12);
    v = ((((lane >> 2) ^ (lane >> 3)) & 1) != 0) ? p3 : v;
    return v;
}

// Returns VNNI B-operand in permuted DPAS column order:
// lane l holds column my_col = (l >> 1) | ((l & 1) << 3).
// Eliminates 24 subgroup shuffles + 24 selects per K-loop iteration (0-ULP exact).
inline int4 xb_quads_to_vnni_col(const uint c0_lo, const uint c0_hi,
                                 const uint c1_lo, const uint c1_hi,
                                 const int lane) {
    const int odd = lane & 1;
    const uint recv_lo = sub_group_shuffle_xor((odd == 0) ? c1_lo : c0_lo, 1);
    const uint recv_hi = sub_group_shuffle_xor((odd == 0) ? c1_hi : c0_hi, 1);
    return (int4)(
        as_int((odd == 0) ? c0_lo   : recv_lo),
        as_int((odd == 0) ? recv_lo : c1_lo),
        as_int((odd == 0) ? c0_hi   : recv_hi),
        as_int((odd == 0) ? recv_hi : c1_hi)
    );
}

inline float xb_fwht16_lane(float v, const int lane) {
    float o;
    o = sub_group_shuffle_xor(v, 1); v = (lane & 1) ? (o - v) : (v + o);
    o = sub_group_shuffle_xor(v, 2); v = (lane & 2) ? (o - v) : (v + o);
    o = sub_group_shuffle_xor(v, 4); v = (lane & 4) ? (o - v) : (v + o);
    o = sub_group_shuffle_xor(v, 8); v = (lane & 8) ? (o - v) : (v + o);
    return v;
}

inline float xb_h4(const float v0, const float v1, const float v2, const float v3, const int s) {
    const float a0 = v0 + ((s & 1) ? -v1 : v1);
    const float a1 = v2 + ((s & 1) ? -v3 : v3);
    return a0 + ((s & 2) ? -a1 : a1);
}

inline uint xb_wrap_idx(const uint idx, const uint n) {
    return (idx >= n) ? (idx - n) : idx;
}

// ---------------------------------------------------------------------------
// Direct-Register Bitstream Unpackers -> int4 VNNI B-operand
// Overlapping 32-bit sliding windows make EVERY state a single-insn `shr`!
// ---------------------------------------------------------------------------

// (0) K=2.0 (n16 = 32, 16 uint32/tile = 1 coalesced load/lane + shuffle_up)
inline int4 xb_unpack_k2_vnni(__global const uint *__restrict tw, const int lane) {
    const uint w    = xb_load_be16(tw[lane]);
    const uint prev = xb_shfl_prev_u32(w, lane);
    const uint m0   = (prev << 16) | (w >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 14), (ushort)(m0 >> 12), (ushort)(w >> 14), (ushort)(w >> 12));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >> 10), (ushort)(m0 >>  8), (ushort)(w >> 10), (ushort)(w >>  8));
    const uint c1_lo = xb_quad_s8_3600((ushort)(m0 >>  6), (ushort)(m0 >>  4), (ushort)(w >>  6), (ushort)(w >>  4));
    const uint c1_hi = xb_quad_s8_3600((ushort)(m0 >>  2), (ushort)(m0),       (ushort)(w >>  2), (ushort)(w));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (1) K=2.5 (n16 = 40, mask16 = 0xAAAA, 20 uint32/tile = 2 coalesced loads/lane + shuffle_up)
inline int4 xb_unpack_k2p5_vnni(
    __global const uint *__restrict tw,
    const uint u0, const uint u1, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(tw[u0]);
    const uint a1 = xb_load_be16(tw[u1]);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = a1 << boff;
    const uint m1 = (v0 << 16) | (v1 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m1 >> 8, lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 14), (ushort)(m0 >> 11), (ushort)(v0 >> 10), (ushort)(v0 >>  7));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  9), (ushort)(m0 >>  6), (ushort)(v0 >>  5), (ushort)(v0 >>  2));
    const uint c1_lo = xb_quad_s8_3600((ushort)(m0 >>  4), (ushort)(m0 >>  1), (ushort)(v0),       (ushort)(m1 >> 13));
    const uint c1_hi = xb_quad_s8_3600((ushort)(v0 >> 15), (ushort)(v0 >> 12), (ushort)(m1 >> 11), (ushort)(m1 >>  8));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (2) K=3.0 (n16 = 48, 24 uint32/tile = 2 aligned loads/lane + shuffle_up, 0 bfn/macl)
inline int4 xb_unpack_k3_vnni(__global const uint *__restrict tw32, const int lane) {
    const int odd = lane & 1;
    const int p3  = (lane >> 1) * 3;
    const uint w0 = tw32[p3 + odd];
    const uint w1 = tw32[p3 + odd + 1];
    const uint u0 = (odd != 0) ? (w0 >> 16)       : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu)   : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)       : (w1 & 0xFFFFu);
    const uint up = xb_shfl_prev_u32(u2, lane);
    const uint hi  = (up << 16) | u0;
    const uint mid = (u0 << 16) | u1;
    const uint lo  = (u1 << 16) | u2;
    const uint c0_lo = xb_quad_s8_3600((ushort)(hi >> 13), (ushort)(hi >> 10), (ushort)(mid >>  5), (ushort)(mid >>  2));
    const uint c0_hi = xb_quad_s8_3600((ushort)(hi >>  7), (ushort)(hi >>  4), (ushort)(lo  >> 15), (ushort)(lo  >> 12));
    const uint c1_lo = xb_quad_s8_3600((ushort)(hi >>  1), (ushort)(mid >> 14), (ushort)(lo  >>  9), (ushort)(lo  >>  6));
    const uint c1_hi = xb_quad_s8_3600((ushort)(mid >> 11), (ushort)(mid >>  8), (ushort)(lo  >>  3), (ushort)(lo));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (3) K=3.5 (n16 = 56, mask16 = 0xAAAA, 28 uint32/tile = 3 coalesced loads/lane + shuffle_up)
inline int4 xb_unpack_k3p5_regs(
    const uint r0, const uint r1, const uint r2, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = xb_shfl_prev_u32(v1 >> 8, lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16);
    const uint m1 = (v0 << 16) | (v1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 13), (ushort)(m0 >>  9), (ushort)(v0 >>  1), (ushort)(m1 >> 13));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  6), (ushort)(m0 >>  2), (ushort)(m1 >> 10), (ushort)(m1 >>  6));
    const uint c1_lo = xb_quad_s8_3600((ushort)(v0 >> 15), (ushort)(v0 >> 11), (ushort)(m1 >>  3), (ushort)(v1 >> 15));
    const uint c1_hi = xb_quad_s8_3600((ushort)(v0 >>  8), (ushort)(v0 >>  4), (ushort)(v1 >> 12), (ushort)(v1 >>  8));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (4) K=3.75 (n16 = 60, mask16 = 0xEEEE, 30 uint32/tile = 3 coalesced loads/lane + shuffle_up)
inline int4 xb_unpack_k3p75_regs(
    const uint r0, const uint r1, const uint r2, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = xb_shfl_prev_u32(v1 >> 4, lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16);
    const uint m1 = (v0 << 16) | (v1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 13), (ushort)(m0 >>  9), (ushort)(m1 >> 15), (ushort)(m1 >> 11));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  5), (ushort)(m0 >>  1), (ushort)(m1 >>  7), (ushort)(m1 >>  3));
    const uint c1_lo = xb_quad_s8_3600((ushort)(v0 >> 14), (ushort)(v0 >> 10), (ushort)(m1),       (ushort)(v1 >> 12));
    const uint c1_hi = xb_quad_s8_3600((ushort)(v0 >>  6), (ushort)(v0 >>  2), (ushort)(v1 >>  8), (ushort)(v1 >>  4));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (5) K=4.0 (n16 = 64, 32 uint32/tile = 2 coalesced loads/lane + shuffle_up)
inline int4 xb_unpack_k4_regs(const uint2 w01, const int lane) {
    const uint w0   = xb_load_be16(w01.x);
    const uint w1   = xb_load_be16(w01.y);
    const uint prev = xb_shfl_prev_u32(w1, lane);
    const uint m0   = (prev << 16) | (w0 >> 16);
    const uint m1   = (w0   << 16) | (w1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 12), (ushort)(m0 >>  8), (ushort)(m1 >> 12), (ushort)(m1 >>  8));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  4), (ushort)(m0),       (ushort)(m1 >>  4), (ushort)(m1));
    const uint c1_lo = xb_quad_s8_3600((ushort)(w0 >> 12), (ushort)(w0 >>  8), (ushort)(w1 >> 12), (ushort)(w1 >>  8));
    const uint c1_hi = xb_quad_s8_3600((ushort)(w0 >>  4), (ushort)(w0),       (ushort)(w1 >>  4), (ushort)(w1));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (6) K=4.5 (n16 = 72, mask16 = 0xAAAA, 36 uint32/tile = 3 coalesced loads/lane + shuffle_up)
inline int4 xb_unpack_k4p5_regs(
    const uint r0, const uint r1, const uint r2, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint v2 = a2 << boff;
    const uint m2 = (v1 << 16) | (v2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 8, lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16);
    const uint m1 = (v0 << 16) | (v1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 12), (ushort)(m0 >>  7), (ushort)(m1 >>  8), (ushort)(m1 >>  3));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  3), (ushort)(v0 >> 14), (ushort)(v1 >> 15), (ushort)(v1 >> 10));
    const uint c1_lo = xb_quad_s8_3600((ushort)(v0 >> 10), (ushort)(v0 >>  5), (ushort)(v1 >>  6), (ushort)(v1 >>  1));
    const uint c1_hi = xb_quad_s8_3600((ushort)(v0 >>  1), (ushort)(m1 >> 12), (ushort)(m2 >> 13), (ushort)(m2 >>  8));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (7) K=5.0 (n16 = 80, 40 uint32/tile = 3 aligned loads/lane + shuffle_up, 0 boff)
inline int4 xb_unpack_k5_regs(const uint w0, const uint w1, const uint w2, const int lane) {
    const int odd = lane & 1;
    const uint u0 = (odd != 0) ? (w0 >> 16)     : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu) : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)     : (w1 & 0xFFFFu);
    const uint u3 = (odd != 0) ? (w2 & 0xFFFFu) : (w1 >> 16);
    const uint u4 = (odd != 0) ? (w2 >> 16)     : (w2 & 0xFFFFu);
    const uint up = xb_shfl_prev_u32(u4, lane);
    const uint m0 = (up << 16) | u0;
    const uint v0 = (u0 << 16) | u1;
    const uint m1 = (u1 << 16) | u2;
    const uint v1 = (u2 << 16) | u3;
    const uint m2 = (u3 << 16) | u4;
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 11), (ushort)(m0 >>  6), (ushort)(m1 >>  3), (ushort)(v1 >> 14));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  1), (ushort)(v0 >> 12), (ushort)(v1 >>  9), (ushort)(v1 >>  4));
    const uint c1_lo = xb_quad_s8_3600((ushort)(v0 >>  7), (ushort)(v0 >>  2), (ushort)(m2 >> 15), (ushort)(m2 >> 10));
    const uint c1_hi = xb_quad_s8_3600((ushort)(m1 >> 13), (ushort)(m1 >>  8), (ushort)(m2 >>  5), (ushort)(m2));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Shift helpers for cold arbitrary-mask fallback modes (k_step in [0..5], UB-free for n16 >= 12).
#define XB_SHL64_STEP(HI, MI, KA, M16, J, OUT) \
    do { \
        const uint _k = (KA) + (((M16) >> (J)) & 1u); \
        if (_k != 0u) { \
            const uint _r = 32u - _k; \
            (HI) = ((HI) << _k) | ((MI) >> _r); \
            (MI) = (MI) << _k; \
        } \
        (OUT) = (ushort)((HI) >> 16); \
    } while (0)

#define XB_SHL96_STEP(HI, MI, LO, KA, M16, J, OUT) \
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

// (8) Fallback EVEN n16 in [24..46] (any mask16, 64-bit shift reg, 3 u32 loads/lane)
inline int4 xb_unpack_even_le48_vnni(
    __global const uint *__restrict tw,
    const uint u0_i, const uint u1_i, const uint u2_i,
    const uint boff, const uint rsh, const uint nz_mask,
    const uint ka, const uint m16, const int lane
) {
    const uint a0 = xb_load_be16(tw[u0_i]);
    const uint a1 = xb_load_be16(tw[u1_i]);
    const uint a2 = xb_load_be16(tw[u2_i]);
    uint hi = (a0 << boff) | ((a1 >> rsh) & nz_mask);
    uint mi = (a1 << boff) | ((a2 >> rsh) & nz_mask);
    ushort s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    XB_SHL64_STEP(hi, mi, ka, m16,  0u, s0);  XB_SHL64_STEP(hi, mi, ka, m16,  1u, s1);
    XB_SHL64_STEP(hi, mi, ka, m16,  2u, s2);  XB_SHL64_STEP(hi, mi, ka, m16,  3u, s3);
    XB_SHL64_STEP(hi, mi, ka, m16,  4u, s4);  XB_SHL64_STEP(hi, mi, ka, m16,  5u, s5);
    XB_SHL64_STEP(hi, mi, ka, m16,  6u, s6);  XB_SHL64_STEP(hi, mi, ka, m16,  7u, s7);
    XB_SHL64_STEP(hi, mi, ka, m16,  8u, s8);  XB_SHL64_STEP(hi, mi, ka, m16,  9u, s9);
    XB_SHL64_STEP(hi, mi, ka, m16, 10u, s10); XB_SHL64_STEP(hi, mi, ka, m16, 11u, s11);
    XB_SHL64_STEP(hi, mi, ka, m16, 12u, s12); XB_SHL64_STEP(hi, mi, ka, m16, 13u, s13);
    XB_SHL64_STEP(hi, mi, ka, m16, 14u, s14); XB_SHL64_STEP(hi, mi, ka, m16, 15u, s15);
    const uint c0_lo = xb_quad_s8_3600(s0, s1, s8,  s9);
    const uint c0_hi = xb_quad_s8_3600(s2, s3, s10, s11);
    const uint c1_lo = xb_quad_s8_3600(s4, s5, s12, s13);
    const uint c1_hi = xb_quad_s8_3600(s6, s7, s14, s15);
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Crown v2.3: Constant-shift 32-bit direct-register unpackers for all canonical
// 1/8-bpw Bresenham rungs in (48..96] (0 ulong, 0 runtime shift, 0 spill).
inline int4 xb_unpack_k6_regs(const uint r0, const uint r1, const uint r2, const int lane) {
    const uint w0   = xb_load_be16(r0);
    const uint w1   = xb_load_be16(r1);
    const uint w2   = xb_load_be16(r2);
    const uint prev = xb_shfl_prev_u32(w2, lane);
    const uint m0   = (prev << 16) | (w0 >> 16);
    const uint m1   = (w0   << 16) | (w1 >> 16);
    const uint m2   = (w1   << 16) | (w2 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 10), (ushort)(m0 >>  4), (ushort)(w1 >> 10), (ushort)(w1 >>  4));
    const uint c0_hi = xb_quad_s8_3600((ushort)(w0 >> 14), (ushort)(w0 >>  8), (ushort)(m2 >> 14), (ushort)(m2 >>  8));
    const uint c1_lo = xb_quad_s8_3600((ushort)(w0 >>  2), (ushort)(m1 >> 12), (ushort)(m2 >>  2), (ushort)(w2 >> 12));
    const uint c1_hi = xb_quad_s8_3600((ushort)(m1 >>  6), (ushort)(w1 >> 16), (ushort)(w2 >>  6), (ushort)(w2));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xb_unpack_k3p625_regs(
    const uint r0, const uint r1, const uint r2, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = xb_shfl_prev_u32(d1 >> 6, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 13), (ushort)(m0 >>  9), (ushort)(d0), (ushort)(m1 >> 12));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  6), (ushort)(m0 >>  2), (ushort)(m1 >>  9), (ushort)(m1 >>  5));
    const uint c1_lo = xb_quad_s8_3600((ushort)(d0 >> 14), (ushort)(d0 >> 11), (ushort)(m1 >>  1), (ushort)(d1 >> 14));
    const uint c1_hi = xb_quad_s8_3600((ushort)(d0 >>  7), (ushort)(d0 >>  3), (ushort)(d1 >> 10), (ushort)(d1 >>  6));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xb_unpack_k3p875_regs(
    const uint r0, const uint r1, const uint r2, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = xb_shfl_prev_u32(d1 >> 2, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 13), (ushort)(m0 >>  9), (ushort)(m1 >> 14), (ushort)(m1 >> 10));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  5), (ushort)(m0 >>  1), (ushort)(m1 >>  6), (ushort)(m1 >>  2));
    const uint c1_lo = xb_quad_s8_3600((ushort)(d0 >> 13), (ushort)(d0 >>  9), (ushort)(d1 >> 14), (ushort)(d1 >> 10));
    const uint c1_hi = xb_quad_s8_3600((ushort)(d0 >>  5), (ushort)(d0 >>  1), (ushort)(d1 >>  6), (ushort)(d1 >>  2));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xb_unpack_k4p125_regs(
    const uint r0, const uint r1, const uint r2, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = a2 << boff;
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 14, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 12), (ushort)(m0 >>  8), (ushort)(m1 >> 11), (ushort)(m1 >>  7));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  4), (ushort)(m0), (ushort)(m1 >>  3), (ushort)(d1 >> 15));
    const uint c1_lo = xb_quad_s8_3600((ushort)(d0 >> 12), (ushort)(d0 >>  8), (ushort)(d1 >> 11), (ushort)(d1 >>  7));
    const uint c1_hi = xb_quad_s8_3600((ushort)(d0 >>  4), (ushort)(m1 >> 15), (ushort)(d1 >>  3), (ushort)(m2 >> 14));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xb_unpack_k4p25_regs(
    const uint r0, const uint r1, const uint r2, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = a2 << boff;
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 12, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 12), (ushort)(m0 >>  8), (ushort)(m1 >> 10), (ushort)(m1 >>  6));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  4), (ushort)(d0 >> 15), (ushort)(m1 >>  2), (ushort)(d1 >> 13));
    const uint c1_lo = xb_quad_s8_3600((ushort)(d0 >> 11), (ushort)(d0 >>  7), (ushort)(d1 >>  9), (ushort)(d1 >>  5));
    const uint c1_hi = xb_quad_s8_3600((ushort)(d0 >>  3), (ushort)(m1 >> 14), (ushort)(d1 >>  1), (ushort)(m2 >> 12));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xb_unpack_k4p375_regs(
    const uint r0, const uint r1, const uint r2, const uint r3, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 10, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 12), (ushort)(m0 >>  8), (ushort)(m1 >>  9), (ushort)(m1 >>  5));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  3), (ushort)(d0 >> 15), (ushort)(m1), (ushort)(d1 >> 12));
    const uint c1_lo = xb_quad_s8_3600((ushort)(d0 >> 11), (ushort)(d0 >>  6), (ushort)(d1 >>  8), (ushort)(d1 >>  3));
    const uint c1_hi = xb_quad_s8_3600((ushort)(d0 >>  2), (ushort)(m1 >> 13), (ushort)(m2 >> 15), (ushort)(m2 >> 10));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xb_unpack_k4p625_regs(
    const uint r0, const uint r1, const uint r2, const uint r3, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 6, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 12), (ushort)(m0 >>  7), (ushort)(m1 >>  7), (ushort)(m1 >>  2));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  3), (ushort)(d0 >> 14), (ushort)(d1 >> 14), (ushort)(d1 >>  9));
    const uint c1_lo = xb_quad_s8_3600((ushort)(d0 >>  9), (ushort)(d0 >>  5), (ushort)(d1 >>  4), (ushort)(d1));
    const uint c1_hi = xb_quad_s8_3600((ushort)(d0), (ushort)(m1 >> 11), (ushort)(m2 >> 11), (ushort)(m2 >>  6));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xb_unpack_k4p75_regs(
    const uint r0, const uint r1, const uint r2, const uint r3, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 4, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 12), (ushort)(m0 >>  7), (ushort)(m1 >>  6), (ushort)(m1 >>  1));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  2), (ushort)(d0 >> 13), (ushort)(d1 >> 12), (ushort)(d1 >>  7));
    const uint c1_lo = xb_quad_s8_3600((ushort)(d0 >>  9), (ushort)(d0 >>  4), (ushort)(d1 >>  3), (ushort)(m2 >> 14));
    const uint c1_hi = xb_quad_s8_3600((ushort)(m1 >> 15), (ushort)(m1 >> 10), (ushort)(m2 >>  9), (ushort)(m2 >>  4));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xb_unpack_k4p875_regs(
    const uint r0, const uint r1, const uint r2, const uint r3, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 2, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 12), (ushort)(m0 >>  7), (ushort)(m1 >>  5), (ushort)(m1));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0 >>  2), (ushort)(d0 >> 13), (ushort)(d1 >> 11), (ushort)(d1 >>  6));
    const uint c1_lo = xb_quad_s8_3600((ushort)(d0 >>  8), (ushort)(d0 >>  3), (ushort)(d1 >>  1), (ushort)(m2 >> 12));
    const uint c1_hi = xb_quad_s8_3600((ushort)(m1 >> 14), (ushort)(m1 >>  9), (ushort)(m2 >>  7), (ushort)(m2 >>  2));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

inline int4 xb_unpack_k5p5_regs(
    const uint r0, const uint r1, const uint r2, const uint r3, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(d2 >> 8, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 11), (ushort)(m0 >>  5), (ushort)(d1 >> 15), (ushort)(d1 >>  9));
    const uint c0_hi = xb_quad_s8_3600((ushort)(m0), (ushort)(d0 >> 10), (ushort)(d1 >>  4), (ushort)(m2 >> 14));
    const uint c1_lo = xb_quad_s8_3600((ushort)(d0 >>  5), (ushort)(m1 >> 15), (ushort)(m2 >>  9), (ushort)(m2 >>  3));
    const uint c1_hi = xb_quad_s8_3600((ushort)(m1 >> 10), (ushort)(m1 >>  4), (ushort)(d2 >> 14), (ushort)(d2 >>  8));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (9) Crown v2.3: Fast EVEN n16 in [50..96] (K=6.0 3-load constant-shift fast path +
//     zero-serial-chain hi64/lo64 uniform-shift extract with prev16 shuffle_up, 0 a0, 0 spill).
inline int4 xb_unpack_even_gt48_vnni(
    __global const uint *__restrict tw,
    const uint u0_i, const uint u1_i, const uint u2_i, const uint u3_i,
    const uint boff, const uint rsh, const uint nz_mask,
    const uint is_k6, const uint gt64, const uint gt80, const uint need4, const uint tsh,
    const uint sh_p0, const uint sh_p1, const uint sh_p2, const uint sh_p3, const uint hi_m,
    const int lane
) {
    if (is_k6 != 0u) {
        const int l3 = lane * 3;
        const uint w0   = xb_load_be16(tw[l3]);
        const uint w1   = xb_load_be16(tw[l3 + 1]);
        const uint w2   = xb_load_be16(tw[l3 + 2]);
        const uint prev = xb_shfl_prev_u32(w2, lane);
        const uint m0   = (prev << 16) | (w0 >> 16);
        const uint m1   = (w0   << 16) | (w1 >> 16);
        const uint m2   = (w1   << 16) | (w2 >> 16);
        const uint c0_lo = xb_quad_s8_3600((ushort)(m0 >> 10), (ushort)(m0 >>  4), (ushort)(w1 >> 10), (ushort)(w1 >>  4));
        const uint c0_hi = xb_quad_s8_3600((ushort)(w0 >> 14), (ushort)(w0 >>  8), (ushort)(m2 >> 14), (ushort)(m2 >>  8));
        const uint c1_lo = xb_quad_s8_3600((ushort)(w0 >>  2), (ushort)(m1 >> 12), (ushort)(m2 >>  2), (ushort)(w2 >> 12));
        const uint c1_hi = xb_quad_s8_3600((ushort)(m1 >>  6), (ushort)(w1 >> 16), (ushort)(w2 >>  6), (ushort)(w2));
        return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
    }
    const uint a0 = xb_load_be16(tw[u0_i]);
    const uint a1 = xb_load_be16(tw[u1_i]);
    const uint a2 = xb_load_be16(tw[u2_i]);
    const uint a3 = (need4 != 0u) ? xb_load_be16(tw[u3_i]) : 0u;
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz_mask);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz_mask);
    const uint d2 = (gt64 != 0u) ? ((a2 << boff) | ((a3 >> rsh) & nz_mask)) : 0u;
    const ulong tpair = (gt64 != 0u) ? (((ulong)d1 << 32) | (ulong)d2)
                                     : (((ulong)d0 << 32) | (ulong)d1);
    const uint prev16 = xb_shfl_prev_u32((uint)(tpair >> tsh) & 0xFFFFu, lane);
    const ulong hi64  = ((ulong)prev16 << 48) | ((ulong)d0 << 16) | (ulong)(d1 >> 16);
    const ulong lo64  = (gt80 != 0u)
        ? (((ulong)d1 << 32) | (ulong)d2)
        : (((ulong)d0 << 48) | ((ulong)d1 << 16) | (ulong)(d2 >> 16));
    const ushort s0  = (ushort)(hi64 >> ((sh_p0 >>  0) & 0x3Fu));
    const ushort s1  = (ushort)(hi64 >> ((sh_p0 >>  8) & 0x3Fu));
    const ushort s2  = (ushort)(hi64 >> ((sh_p0 >> 16) & 0x3Fu));
    const ushort s3  = (ushort)(hi64 >> ((sh_p0 >> 24) & 0x3Fu));
    const ushort s4  = (ushort)(hi64 >> ((sh_p1 >>  0) & 0x3Fu));
    const ushort s5  = (ushort)(hi64 >> ((sh_p1 >>  8) & 0x3Fu));
    const ushort s6  = (ushort)(hi64 >> ((sh_p1 >> 16) & 0x3Fu));
    const ushort s7  = (ushort)(hi64 >> ((sh_p1 >> 24) & 0x3Fu));
    const ulong src8  = ((hi_m >>  8u) & 1u) ? hi64 : lo64;
    const ulong src9  = ((hi_m >>  9u) & 1u) ? hi64 : lo64;
    const ulong src10 = ((hi_m >> 10u) & 1u) ? hi64 : lo64;
    const ulong src11 = ((hi_m >> 11u) & 1u) ? hi64 : lo64;
    const ulong src12 = ((hi_m >> 12u) & 1u) ? hi64 : lo64;
    const ulong src13 = ((hi_m >> 13u) & 1u) ? hi64 : lo64;
    const ulong src14 = ((hi_m >> 14u) & 1u) ? hi64 : lo64;
    const ulong src15 = ((hi_m >> 15u) & 1u) ? hi64 : lo64;
    const ushort s8  = (ushort)(src8  >> ((sh_p2 >>  0) & 0x3Fu));
    const ushort s9  = (ushort)(src9  >> ((sh_p2 >>  8) & 0x3Fu));
    const ushort s10 = (ushort)(src10 >> ((sh_p2 >> 16) & 0x3Fu));
    const ushort s11 = (ushort)(src11 >> ((sh_p2 >> 24) & 0x3Fu));
    const ushort s12 = (ushort)(src12 >> ((sh_p3 >>  0) & 0x3Fu));
    const ushort s13 = (ushort)(src13 >> ((sh_p3 >>  8) & 0x3Fu));
    const ushort s14 = (ushort)(src14 >> ((sh_p3 >> 16) & 0x3Fu));
    const ushort s15 = (ushort)(src15 >> ((sh_p3 >> 24) & 0x3Fu));
    const uint c0_lo = xb_quad_s8_3600(s0, s1, s8,  s9);
    const uint c0_hi = xb_quad_s8_3600(s2, s3, s10, s11);
    const uint c1_lo = xb_quad_s8_3600(s4, s5, s12, s13);
    const uint c1_hi = xb_quad_s8_3600(s6, s7, s14, s15);
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (10) Generic ALL n16 in [24..80] (incl. odd 1/16-bpw rungs, strictly 2-byte aligned ushort loads)
inline int4 xb_unpack_generic_u16_vnni(
    __global const ushort *__restrict tw,
    const uint n16,
    const uint w0_i, const uint boff16, const uint rsh16, const uint nz_mask16,
    const uint ka, const uint m16, const int lane
) {
    const uint w1_i = xb_wrap_idx(w0_i + 1u, n16);
    const uint w2_i = xb_wrap_idx(w1_i + 1u, n16);
    const uint w3_i = xb_wrap_idx(w2_i + 1u, n16);
    const uint w4_i = xb_wrap_idx(w3_i + 1u, n16);
    const uint w5_i = xb_wrap_idx(w4_i + 1u, n16);
    const uint w6_i = xb_wrap_idx(w5_i + 1u, n16);
    const uint a0 = ((uint)tw[w0_i] << 16) | (uint)tw[w1_i];
    const uint a1 = ((uint)tw[w2_i] << 16) | (uint)tw[w3_i];
    const uint a2 = ((uint)tw[w4_i] << 16) | (uint)tw[w5_i];
    const uint a3 = ((uint)tw[w6_i] << 16);
    uint hi = (a0 << boff16) | ((a1 >> rsh16) & nz_mask16);
    uint mi = (a1 << boff16) | ((a2 >> rsh16) & nz_mask16);
    uint lo = (a2 << boff16) | ((a3 >> rsh16) & nz_mask16);
    ushort s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  0u, s0);  XB_SHL96_STEP(hi, mi, lo, ka, m16,  1u, s1);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  2u, s2);  XB_SHL96_STEP(hi, mi, lo, ka, m16,  3u, s3);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  4u, s4);  XB_SHL96_STEP(hi, mi, lo, ka, m16,  5u, s5);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  6u, s6);  XB_SHL96_STEP(hi, mi, lo, ka, m16,  7u, s7);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  8u, s8);  XB_SHL96_STEP(hi, mi, lo, ka, m16,  9u, s9);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 10u, s10); XB_SHL96_STEP(hi, mi, lo, ka, m16, 11u, s11);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 12u, s12); XB_SHL96_STEP(hi, mi, lo, ka, m16, 13u, s13);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 14u, s14); XB_SHL96_STEP(hi, mi, lo, ka, m16, 15u, s15);
    const uint c0_lo = xb_quad_s8_3600(s0, s1, s8,  s9);
    const uint c0_hi = xb_quad_s8_3600(s2, s3, s10, s11);
    const uint c1_lo = xb_quad_s8_3600(s4, s5, s12, s13);
    const uint c1_hi = xb_quad_s8_3600(s6, s7, s14, s15);
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

#ifdef XEFITQ_PORTABLE_CPU
inline int8 xb_cpu_dpas_col(
    __global const char *__restrict A_i8,
    const int M, const int K, const int m_base, const int k0,
    const int4 b_lo, const int4 b_hi, int8 acc
) {
    const int lane = (int)get_sub_group_local_id();
    const uint w0 = as_uint(b_lo.s0), w1 = as_uint(b_lo.s1), w2 = as_uint(b_lo.s2), w3 = as_uint(b_lo.s3);
    const uint w4 = as_uint(b_hi.s0), w5 = as_uint(b_hi.s1), w6 = as_uint(b_hi.s2), w7 = as_uint(b_hi.s3);
    int r[8] = { acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7 };
    for (int e = 0; e < 8; ++e) {
        const int gm = m_base + e;
        if (gm < M) {
            int s = 0;
            const __global char *a = A_i8 + (long)gm * K + k0;
            s += (int)a[ 0] * (int)(char)(w0 & 0xFFu)        + (int)a[ 1] * (int)(char)((w0 >>  8) & 0xFFu)
               + (int)a[ 2] * (int)(char)((w0 >> 16) & 0xFFu) + (int)a[ 3] * (int)(char)((w0 >> 24) & 0xFFu);
            s += (int)a[ 4] * (int)(char)(w1 & 0xFFu)        + (int)a[ 5] * (int)(char)((w1 >>  8) & 0xFFu)
               + (int)a[ 6] * (int)(char)((w1 >> 16) & 0xFFu) + (int)a[ 7] * (int)(char)((w1 >> 24) & 0xFFu);
            s += (int)a[ 8] * (int)(char)(w2 & 0xFFu)        + (int)a[ 9] * (int)(char)((w2 >>  8) & 0xFFu)
               + (int)a[10] * (int)(char)((w2 >> 16) & 0xFFu) + (int)a[11] * (int)(char)((w2 >> 24) & 0xFFu);
            s += (int)a[12] * (int)(char)(w3 & 0xFFu)        + (int)a[13] * (int)(char)((w3 >>  8) & 0xFFu)
               + (int)a[14] * (int)(char)((w3 >> 16) & 0xFFu) + (int)a[15] * (int)(char)((w3 >> 24) & 0xFFu);
            s += (int)a[16] * (int)(char)(w4 & 0xFFu)        + (int)a[17] * (int)(char)((w4 >>  8) & 0xFFu)
               + (int)a[18] * (int)(char)((w4 >> 16) & 0xFFu) + (int)a[19] * (int)(char)((w4 >> 24) & 0xFFu);
            s += (int)a[20] * (int)(char)(w5 & 0xFFu)        + (int)a[21] * (int)(char)((w5 >>  8) & 0xFFu)
               + (int)a[22] * (int)(char)((w5 >> 16) & 0xFFu) + (int)a[23] * (int)(char)((w5 >> 24) & 0xFFu);
            s += (int)a[24] * (int)(char)(w6 & 0xFFu)        + (int)a[25] * (int)(char)((w6 >>  8) & 0xFFu)
               + (int)a[26] * (int)(char)((w6 >> 16) & 0xFFu) + (int)a[27] * (int)(char)((w6 >> 24) & 0xFFu);
            s += (int)a[28] * (int)(char)(w7 & 0xFFu)        + (int)a[29] * (int)(char)((w7 >>  8) & 0xFFu)
               + (int)a[30] * (int)(char)((w7 >> 16) & 0xFFu) + (int)a[31] * (int)(char)((w7 >> 24) & 0xFFu);
            r[e] += s;
        }
    }
    (void)lane;
    return (int8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}
#define XB_BLOCK_WRITE8(Y_PTR, LDC, M_DIM, COLX0, MROW, Y_ARR) \
    do { \
        for (int _r = 0; _r < 8; ++_r) { \
            (Y_PTR)[(long)((MROW) + _r) * (LDC) + (COLX0) + lane] = (Y_ARR)[_r]; \
        } \
    } while (0)
#else
#define XB_BLOCK_WRITE8(Y_PTR, LDC, M_DIM, COLX0, MROW, Y_ARR) \
    intel_sub_group_2d_block_write_16b_8r16x1c( \
        (__global void *)(Y_PTR), (LDC) * 2, (M_DIM), (LDC) * 2, (int2)((COLX0), (MROW)), (Y_ARR))
#endif

// Exact 0-ULP H_128_out + svh + optional residual BF16 epilogue for an 8-row chunk.
// Uses 2D block write for ALL full 8-row chunks (M=8,16,24,32) while matching the
// 2-pass reference's exact rounding & signed-zero semantics (ref_fast_m vs scalar).
#define XB_EPI_CHUNK_H128_COL(F_VEC, ROFF, SLMF, SLMH, WRITE_COL) \
    do { \
        if (sg_k == 0) { \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) (SLMF)[sg_n][_e][(WRITE_COL)] = (F_VEC)[_e]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg_k == 0) { \
            const int _p0 = (sn << 1); \
            const int _p1 = _p0 + 1; \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) { \
                const float _fa = (SLMF)[_p0][_e][lane]; \
                const float _fb = (SLMF)[_p1][_e][lane]; \
                const float _t  = (odd_n == 0) ? (_fa + _fb) : (_fa - _fb); \
                (SLMH)[sg_n][_e][lane] = xb_fwht16_lane(_t, lane); \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg_k == 0 && live_m && live_n) { \
            if (fast_h128_base && (m0 + (ROFF) + 8 <= M)) { \
                const float8 _scv = vload8(0, Sx + m0 + (ROFF)) * k_h128; \
                ushort _y[8]; \
                if (ref_fast_m) { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _h = xb_h4((SLMH)[odd_n + 0][_e][lane], (SLMH)[odd_n + 2][_e][lane], \
                                               (SLMH)[odd_n + 4][_e][lane], (SLMH)[odd_n + 6][_e][lane], sn); \
                        _y[_e] = xb_f32_to_bf16(_h * (_scv[_e] * sv)); \
                    } \
                } else { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _h = xb_h4((SLMH)[odd_n + 0][_e][lane], (SLMH)[odd_n + 2][_e][lane], \
                                               (SLMH)[odd_n + 4][_e][lane], (SLMH)[odd_n + 6][_e][lane], sn); \
                        _y[_e] = xb_f32_to_bf16(_h * _scv[_e] * sv + 0.0f); \
                    } \
                } \
                XB_BLOCK_WRITE8(Y, ldc, M, colx0, m0 + (ROFF), _y); \
            } else { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _gm = m0 + (ROFF) + _e; \
                    if (_gm < M && ok_col) { \
                        const float _sc = Sx[_gm] * k_h128; \
                        const float _h = xb_h4((SLMH)[odd_n + 0][_e][lane], (SLMH)[odd_n + 2][_e][lane], \
                                               (SLMH)[odd_n + 4][_e][lane], (SLMH)[odd_n + 6][_e][lane], sn); \
                        const float _v = _h * _sc * sv; \
                        const long _off = (long)_gm * ldc + colx; \
                        const float _r = (has_residual != 0) ? xb_bf16_to_f32(Res_bf16[_off]) : 0.0f; \
                        Y[_off] = xb_f32_to_bf16(_v + _r); \
                    } \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } while (0)

#define XB_EPI_CHUNK_H128(F_VEC, ROFF, SLMF, SLMH) \
    XB_EPI_CHUNK_H128_COL(F_VEC, ROFF, SLMF, SLMH, my_col)

#define XB_EPI_CHUNK_DIRECT(F_VEC, ROFF) \
    do { \
        if (sg_k == 0 && live_m && live_n) { \
            if (fast_dir_base && (m0 + (ROFF) + 8 <= M)) { \
                const float8 _scv = vload8(0, Sx + m0 + (ROFF)) * w_scale; \
                ushort _y[8]; \
                if (ref_fast_m) { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _fv = as_float(xb_rotl4_lane(as_uint((F_VEC)[_e]), lane)); \
                        _y[_e] = xb_f32_to_bf16(_fv * (_scv[_e] * sv)); \
                    } \
                } else { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _fv = as_float(xb_rotl4_lane(as_uint((F_VEC)[_e]), lane)); \
                        _y[_e] = xb_f32_to_bf16(_fv * _scv[_e] * sv + 0.0f); \
                    } \
                } \
                XB_BLOCK_WRITE8(Y, ldc, M, colx0, m0 + (ROFF), _y); \
            } else { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _gm = m0 + (ROFF) + _e; \
                    if (_gm < M && ok_col_my) { \
                        const float _sc = Sx[_gm] * w_scale; \
                        const long _off = (long)_gm * ldc + colx_my; \
                        const float _r = (has_residual != 0) ? xb_bf16_to_f32(Res_bf16[_off]) : 0.0f; \
                        Y[_off] = xb_f32_to_bf16((F_VEC)[_e] * _sc * sv_my + _r); \
                    } \
                } \
            } \
        } \
    } while (0)

#ifdef XEFITQ_PORTABLE_CPU
#define XB_PARTIAL_WRITE8(P_PTR, C_VEC) \
    do { \
        for (int _e = 0; _e < 8; ++_e) (P_PTR)[_e * 16 + lane] = (C_VEC)[_e]; \
    } while (0)
#define XB_PARTIAL_READ8(P_PTR) \
    ((int8)((P_PTR)[0 * 16 + lane], (P_PTR)[1 * 16 + lane], (P_PTR)[2 * 16 + lane], (P_PTR)[3 * 16 + lane], \
            (P_PTR)[4 * 16 + lane], (P_PTR)[5 * 16 + lane], (P_PTR)[6 * 16 + lane], (P_PTR)[7 * 16 + lane]))
#else
#define XB_PARTIAL_WRITE8(P_PTR, C_VEC) \
    intel_sub_group_block_write8((__global uint *)(P_PTR), as_uint8(C_VEC))
#define XB_PARTIAL_READ8(P_PTR) \
    as_int8(intel_sub_group_block_read8((const __global uint *)(P_PTR)))
#endif

// Exact int32 cross-K-slice reduction via typed SLM when XB_KS > 1.
#if XB_KS > 1
#define XB_DECLARE_SLM_I __local int slm_i[XB_KS - 1][8][8][16];
#define XB_REDUCE_K_SLICE_I8(C_VEC, SLMI) \
    do { \
        if (sg_k != 0) { \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) (SLMI)[sg_k - 1][sg_n][_e][lane] = (C_VEC)[_e]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg_k == 0) { \
            _Pragma("unroll") \
            for (int _ks = 0; _ks < (XB_KS - 1); ++_ks) { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) (C_VEC)[_e] += (SLMI)[_ks][sg_n][_e][lane]; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } while (0)
#else
#define XB_DECLARE_SLM_I
#define XB_REDUCE_K_SLICE_I8(C_VEC, SLMI) do {} while (0)
#endif

// Unpack macro dispatcher for the 11 bitrate modes (strength-reduced running pointer):
//   0 = k2 (32),  1 = k2p5 (40), 2 = k3 (48), 3 = k3p5 (56), 4 = k3p75 (60),
//   5 = k4 (64),  6 = k4p5 (72), 7 = k5 (80), 8 = even_le48, 9 = even_gt48, 10 = generic
#define XB_DECLARE_UNPACK_STATE_0(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const long _row_words  = (long)(N_TILES_N) * 16L; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * 16L;
#define XB_UNPACK_LO_0(B_LO, LANE) const int4 B_LO = xb_unpack_k2_vnni(_tw_cur, (LANE));
#define XB_UNPACK_HI_0(B_HI, LANE) const int4 B_HI = xb_unpack_k2_vnni(_tw_cur + _row_words, (LANE)); _tw_cur += _step_words;

#define XB_DECLARE_UNPACK_STATE_1(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const uint _sb = (uint)(LANE) * 40u; \
    const uint _u0 = _sb >> 5; \
    const uint _u1 = _u0 + 1u; \
    const uint _boff = _sb & 31u; \
    const uint _rsh  = (32u - _boff) & 31u; \
    const uint _nz   = (uint)(-(int)(_boff != 0u)); \
    const long _row_words  = (long)(N_TILES_N) * 20L; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * 20L;
#define XB_UNPACK_LO_1(B_LO, LANE) const int4 B_LO = xb_unpack_k2p5_vnni(_tw_cur, _u0, _u1, _boff, _rsh, _nz, (LANE));
#define XB_UNPACK_HI_1(B_HI, LANE) const int4 B_HI = xb_unpack_k2p5_vnni(_tw_cur + _row_words, _u0, _u1, _boff, _rsh, _nz, (LANE)); _tw_cur += _step_words;

#define XB_DECLARE_UNPACK_STATE_2(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const long _row_words  = (long)(N_TILES_N) * 24L; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * 24L;
#define XB_UNPACK_LO_2(B_LO, LANE) const int4 B_LO = xb_unpack_k3_vnni(_tw_cur, (LANE));
#define XB_UNPACK_HI_2(B_HI, LANE) const int4 B_HI = xb_unpack_k3_vnni(_tw_cur + _row_words, (LANE)); _tw_cur += _step_words;

#define XB_DECLARE_UNPACK_STATE_3(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const uint _sb = (uint)(LANE) * 56u; \
    const uint _u0 = _sb >> 5; \
    const uint _u1 = _u0 + 1u; \
    const uint _u2 = min(_u0 + 2u, 27u); \
    const uint _boff = _sb & 31u; \
    const uint _rsh  = (32u - _boff) & 31u; \
    const uint _nz   = (uint)(-(int)(_boff != 0u)); \
    const long _row_words  = (long)(N_TILES_N) * 28L; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * 28L;
#define XB_UNPACK_PAIR_3(B_LO, B_HI, LANE) \
    const uint2 _la01 = vload2(0, _tw_cur + _u0); const uint _la2 = _tw_cur[_u2]; \
    __global const uint *_twh = _tw_cur + _row_words; \
    const uint2 _lb01 = vload2(0, _twh + _u0);    const uint _lb2 = _twh[_u2]; \
    _tw_cur += _step_words; \
    const int4 B_LO = xb_unpack_k3p5_regs(_la01.x, _la01.y, _la2, _boff, _rsh, _nz, (LANE)); \
    const int4 B_HI = xb_unpack_k3p5_regs(_lb01.x, _lb01.y, _lb2, _boff, _rsh, _nz, (LANE));

#define XB_DECLARE_UNPACK_STATE_4(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const uint _sb = (uint)(LANE) * 60u; \
    const uint _u0 = _sb >> 5; \
    const uint _u1 = _u0 + 1u; \
    const uint _u2 = min(_u0 + 2u, 29u); \
    const uint _boff = _sb & 31u; \
    const uint _rsh  = (32u - _boff) & 31u; \
    const uint _nz   = (uint)(-(int)(_boff != 0u)); \
    const long _row_words  = (long)(N_TILES_N) * 30L; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * 30L;
#define XB_UNPACK_PAIR_4(B_LO, B_HI, LANE) \
    const uint2 _la01 = vload2(0, _tw_cur + _u0); const uint _la2 = _tw_cur[_u2]; \
    __global const uint *_twh = _tw_cur + _row_words; \
    const uint2 _lb01 = vload2(0, _twh + _u0);    const uint _lb2 = _twh[_u2]; \
    _tw_cur += _step_words; \
    const int4 B_LO = xb_unpack_k3p75_regs(_la01.x, _la01.y, _la2, _boff, _rsh, _nz, (LANE)); \
    const int4 B_HI = xb_unpack_k3p75_regs(_lb01.x, _lb01.y, _lb2, _boff, _rsh, _nz, (LANE));

#define XB_DECLARE_UNPACK_STATE_5(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const long _row_words  = (long)(N_TILES_N) * 32L; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * 32L + (long)((LANE) << 1);
#define XB_UNPACK_PAIR_5(B_LO, B_HI, LANE) \
    const uint2 _la01 = vload2(0, _tw_cur); \
    const uint2 _lb01 = vload2(0, _tw_cur + _row_words); \
    _tw_cur += _step_words; \
    const int4 B_LO = xb_unpack_k4_regs(_la01, (LANE)); \
    const int4 B_HI = xb_unpack_k4_regs(_lb01, (LANE));

#define XB_DECLARE_UNPACK_STATE_6(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const uint _sb = (uint)(LANE) * 72u; \
    const uint _u0 = _sb >> 5; \
    const uint _u1 = _u0 + 1u; \
    const uint _u2 = _u0 + 2u; \
    const uint _boff = _sb & 31u; \
    const uint _rsh  = (32u - _boff) & 31u; \
    const uint _nz   = (uint)(-(int)(_boff != 0u)); \
    const long _row_words  = (long)(N_TILES_N) * 36L; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * 36L;
#define XB_UNPACK_PAIR_6(B_LO, B_HI, LANE) \
    const uint2 _la01 = vload2(0, _tw_cur + _u0); const uint _la2 = _tw_cur[_u2]; \
    __global const uint *_twh = _tw_cur + _row_words; \
    const uint2 _lb01 = vload2(0, _twh + _u0);    const uint _lb2 = _twh[_u2]; \
    _tw_cur += _step_words; \
    const int4 B_LO = xb_unpack_k4p5_regs(_la01.x, _la01.y, _la2, _boff, _rsh, _nz, (LANE)); \
    const int4 B_HI = xb_unpack_k4p5_regs(_lb01.x, _lb01.y, _lb2, _boff, _rsh, _nz, (LANE));

#define XB_DECLARE_UNPACK_STATE_7(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const int _p5 = ((LANE) >> 1) * 5 + (((LANE) & 1) << 1); \
    const long _row_words  = (long)(N_TILES_N) * 40L; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * 40L + (long)_p5;
#define XB_UNPACK_PAIR_7(B_LO, B_HI, LANE) \
    const uint2 _la01 = vload2(0, _tw_cur); const uint _la2 = _tw_cur[2]; \
    __global const uint *_twh = _tw_cur + _row_words; \
    const uint2 _lb01 = vload2(0, _twh);    const uint _lb2 = _twh[2]; \
    _tw_cur += _step_words; \
    const int4 B_LO = xb_unpack_k5_regs(_la01.x, _la01.y, _la2, (LANE)); \
    const int4 B_HI = xb_unpack_k5_regs(_lb01.x, _lb01.y, _lb2, (LANE));

#define XB_DECLARE_UNPACK_STATE_8(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const uint _n32   = (uint)(N16) >> 1; \
    const uint _end_b = (uint)(LANE) * (uint)(N16); \
    const uint _sb    = (_end_b < 16u) ? ((uint)(N16) * 16u + _end_b - 16u) : (_end_b - 16u); \
    const uint _u0  = _sb >> 5; \
    const uint _u1  = xb_wrap_idx(_u0 + 1u, _n32); \
    const uint _u2  = xb_wrap_idx(_u1 + 1u, _n32); \
    const uint _boff = _sb & 31u; \
    const uint _rsh  = (32u - _boff) & 31u; \
    const uint _nz   = (uint)(-(int)(_boff != 0u)); \
    const uint _ka   = (uint)(KA); \
    const uint _m16  = (uint)(M16) & 0xFFFFu; \
    const long _row_words  = (long)(N_TILES_N) * (long)_n32; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * (long)_n32;
#define XB_UNPACK_LO_8(B_LO, LANE) const int4 B_LO = xb_unpack_even_le48_vnni(_tw_cur, _u0, _u1, _u2, _boff, _rsh, _nz, _ka, _m16, (LANE));
#define XB_UNPACK_HI_8(B_HI, LANE) const int4 B_HI = xb_unpack_even_le48_vnni(_tw_cur + _row_words, _u0, _u1, _u2, _boff, _rsh, _nz, _ka, _m16, (LANE)); _tw_cur += _step_words;

#define XB_DECLARE_UNPACK_STATE_9(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const uint _n16   = (uint)(N16); \
    const uint _n32   = _n16 >> 1; \
    const uint _ka    = (uint)(KA); \
    const uint _m16   = (uint)(M16) & 0xFFFFu; \
    const uint _sb    = (uint)(LANE) * _n16; \
    const uint _u0    = _sb >> 5; \
    const uint _u1    = min(_u0 + 1u, _n32 - 1u); \
    const uint _u2    = min(_u0 + 2u, _n32 - 1u); \
    const uint _u3    = min(_u0 + 3u, _n32 - 1u); \
    const uint _boff  = _sb & 31u; \
    const uint _rsh   = (32u - _boff) & 31u; \
    const uint _nz    = (uint)(-(int)(_boff != 0u)); \
    const uint _is_k6 = (_n16 == 96u && _m16 == 0u) ? 1u : 0u; \
    const uint _gt64  = (_n16 > 64u) ? 1u : 0u; \
    const uint _gt80  = (_n16 > 80u) ? 1u : 0u; \
    const uint _need4 = (_n16 > 68u && _n16 != 72u && _n16 != 80u && _n16 != 96u) ? 1u : 0u; \
    const uint _tsh   = _gt64 ? (96u - _n16) : (64u - _n16); \
    uint _sh_p0 = 0u, _sh_p1 = 0u, _sh_p2 = 0u, _sh_p3 = 0u, _hi_m = 0u; \
    { \
        uint _pos = 0u; \
        const uint _lb = _gt80 ? 96u : 80u; \
        for (uint _j = 0u; _j < 16u; ++_j) { \
            _pos += _ka + ((_m16 >> _j) & 1u); \
            const uint _s = (_pos <= 48u) ? (48u - _pos) : (_lb - _pos); \
            if (_pos <= 48u) _hi_m |= (1u << _j); \
            const uint _o = (_j & 3u) << 3; \
            if (_j < 4u)       _sh_p0 |= (_s << _o); \
            else if (_j < 8u)  _sh_p1 |= (_s << _o); \
            else if (_j < 12u) _sh_p2 |= (_s << _o); \
            else               _sh_p3 |= (_s << _o); \
        } \
    } \
    const long _row_words  = (long)(N_TILES_N) * (long)_n32; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * (long)_n32;
#define XB_UNPACK_LO_9(B_LO, LANE) const int4 B_LO = xb_unpack_even_gt48_vnni(_tw_cur, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, _is_k6, _gt64, _gt80, _need4, _tsh, _sh_p0, _sh_p1, _sh_p2, _sh_p3, _hi_m, (LANE));
#define XB_UNPACK_HI_9(B_HI, LANE) const int4 B_HI = xb_unpack_even_gt48_vnni(_tw_cur + _row_words, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, _is_k6, _gt64, _gt80, _need4, _tsh, _sh_p0, _sh_p1, _sh_p2, _sh_p3, _hi_m, (LANE)); _tw_cur += _step_words;

#define XB_DECLARE_UNPACK_STATE_10(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const uint _n16   = (uint)(N16); \
    const uint _end_b = (uint)(LANE) * _n16; \
    const uint _sb    = (_end_b < 16u) ? (_n16 * 16u + _end_b - 16u) : (_end_b - 16u); \
    const uint _w0  = _sb >> 4; \
    const uint _boff16 = _sb & 15u; \
    const uint _rsh16  = (32u - _boff16) & 31u; \
    const uint _nz16   = (uint)(-(int)(_boff16 != 0u)); \
    const uint _ka   = (uint)(KA); \
    const uint _m16  = (uint)(M16) & 0xFFFFu; \
    const long _row_words  = (long)(N_TILES_N) * (long)_n16; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const ushort *_tw_cur = (__global const ushort *)(TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * (long)_n16;
#define XB_UNPACK_LO_10(B_LO, LANE) const int4 B_LO = xb_unpack_generic_u16_vnni(_tw_cur, _n16, _w0, _boff16, _rsh16, _nz16, _ka, _m16, (LANE));
#define XB_UNPACK_HI_10(B_HI, LANE) const int4 B_HI = xb_unpack_generic_u16_vnni(_tw_cur + _row_words, _n16, _w0, _boff16, _rsh16, _nz16, _ka, _m16, (LANE)); _tw_cur += _step_words;

#define XB_UNPACK_PAIR_0(B_LO, B_HI, LANE)  XB_UNPACK_LO_0(B_LO, LANE)  XB_UNPACK_HI_0(B_HI, LANE)
#define XB_UNPACK_PAIR_1(B_LO, B_HI, LANE)  XB_UNPACK_LO_1(B_LO, LANE)  XB_UNPACK_HI_1(B_HI, LANE)
#define XB_UNPACK_PAIR_2(B_LO, B_HI, LANE)  XB_UNPACK_LO_2(B_LO, LANE)  XB_UNPACK_HI_2(B_HI, LANE)
#define XB_UNPACK_PAIR_8(B_LO, B_HI, LANE)  XB_UNPACK_LO_8(B_LO, LANE)  XB_UNPACK_HI_8(B_HI, LANE)
#define XB_UNPACK_PAIR_9(B_LO, B_HI, LANE)  XB_UNPACK_LO_9(B_LO, LANE)  XB_UNPACK_HI_9(B_HI, LANE)
#define XB_UNPACK_PAIR_10(B_LO, B_HI, LANE) XB_UNPACK_LO_10(B_LO, LANE) XB_UNPACK_HI_10(B_HI, LANE)

#ifdef XEFITQ_PORTABLE_CPU
#define XB_M16_LOOP_STEP_1(MODE) \
    { XB_UNPACK_PAIR_##MODE(b_lo, b_hi, lane) \
      c0 = xb_cpu_dpas_col(A_i8, M, K, m0 + 0, kt << 4, b_lo, b_hi, c0); }
#define XB_M16_LOOP_STEP_2(MODE) \
    { XB_UNPACK_PAIR_##MODE(b_lo, b_hi, lane) \
      c0 = xb_cpu_dpas_col(A_i8, M, K, m0 + 0, kt << 4, b_lo, b_hi, c0); \
      c1 = xb_cpu_dpas_col(A_i8, M, K, m0 + 8, kt << 4, b_lo, b_hi, c1); }
#define XB_M32_LOOP_STEP(MODE) \
    { XB_UNPACK_PAIR_##MODE(b_lo, b_hi, lane) \
      c0 = xb_cpu_dpas_col(A_i8, M, K, m0 +  0, kt << 4, b_lo, b_hi, c0); \
      c1 = xb_cpu_dpas_col(A_i8, M, K, m0 +  8, kt << 4, b_lo, b_hi, c1); \
      c2 = xb_cpu_dpas_col(A_i8, M, K, m0 + 16, kt << 4, b_lo, b_hi, c2); \
      c3 = xb_cpu_dpas_col(A_i8, M, K, m0 + 24, kt << 4, b_lo, b_hi, c3); }
#define XB_M16_READ_A1
#define XB_M16_READ_A2
#define XB_M32_READ_A
#define XB_M16_DPAS_1(B_LO, B_HI) c0 = xb_cpu_dpas_col(A_i8, M, K, m0 + 0, kt << 4, (B_LO), (B_HI), c0);
#define XB_M16_DPAS_2(B_LO, B_HI) c0 = xb_cpu_dpas_col(A_i8, M, K, m0 + 0, kt << 4, (B_LO), (B_HI), c0); c1 = xb_cpu_dpas_col(A_i8, M, K, m0 + 8, kt << 4, (B_LO), (B_HI), c1);
#define XB_M32_DPAS(B_LO, B_HI)   c0 = xb_cpu_dpas_col(A_i8, M, K, m0 + 0, kt << 4, (B_LO), (B_HI), c0); c1 = xb_cpu_dpas_col(A_i8, M, K, m0 + 8, kt << 4, (B_LO), (B_HI), c1); c2 = xb_cpu_dpas_col(A_i8, M, K, m0 + 16, kt << 4, (B_LO), (B_HI), c2); c3 = xb_cpu_dpas_col(A_i8, M, K, m0 + 24, kt << 4, (B_LO), (B_HI), c3);
#else
#define XB_M16_READ_A1 \
    ushort _a0[8]; \
    intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0), _a0);
#define XB_M16_READ_A2 \
    ushort _a[16]; \
    intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0), _a);
#define XB_M32_READ_A \
    ushort _a0[32]; \
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0), _a0);
#define XB_M16_DPAS_1(B_LO, B_HI) \
    { \
        const int8 _b = (int8)((B_LO), (B_HI)); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])), _b, c0); \
    }
#define XB_M16_DPAS_2(B_LO, B_HI) \
    { \
        const int8 _b = (int8)((B_LO), (B_HI)); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a[0])), _b, c0); \
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a[8])), _b, c1); \
    }
#define XB_M32_DPAS(B_LO, B_HI) \
    { \
        const int8 _b = (int8)((B_LO), (B_HI)); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, c0); \
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, c1); \
        c2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, c2); \
        c3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, c3); \
    }
#define XB_M16_LOOP_STEP_1(MODE) \
    { \
        XB_M16_READ_A1 \
        XB_UNPACK_PAIR_##MODE(b_lo, b_hi, lane) \
        XB_M16_DPAS_1(b_lo, b_hi) \
    }
#define XB_M16_LOOP_STEP_2(MODE) \
    { \
        XB_M16_READ_A2 \
        XB_UNPACK_PAIR_##MODE(b_lo, b_hi, lane) \
        XB_M16_DPAS_2(b_lo, b_hi) \
    }
#define XB_M32_LOOP_STEP(MODE) \
    { \
        XB_M32_READ_A \
        XB_UNPACK_PAIR_##MODE(b_lo, b_hi, lane) \
        XB_M32_DPAS(b_lo, b_hi) \
    }
#endif

// Crown v2.3 Wave 5: 1-ahead software-pipelined M=16 loops (overlaps next K-pair DRAM fetch
// with current b_hi unpack + XMX DPAS, zero cold DRAM stalls, 0 spills).
#define XB_M16_PIPE_2W(FN) \
    do { \
        if (has_m1) { \
            if (kt_beg < kt_end) { \
                uint2 _ca01 = vload2(0, _tw_cur); \
                uint2 _cb01 = vload2(0, _tw_cur + _row_words); \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                    XB_M16_READ_A2 \
                    const int4 b_lo = FN(_ca01, lane); \
                    uint2 _na01 = _ca01, _nb01 = _cb01; \
                    if (kt + XB_KS * 2 < kt_end) { \
                        _tw_cur += _step_words; \
                        _na01 = vload2(0, _tw_cur); \
                        _nb01 = vload2(0, _tw_cur + _row_words); \
                    } \
                    const int4 b_hi = FN(_cb01, lane); \
                    XB_M16_DPAS_2(b_lo, b_hi) \
                    _ca01 = _na01; _cb01 = _nb01; \
                } \
            } \
        } else { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                XB_M16_READ_A1 \
                const uint2 _la01 = vload2(0, _tw_cur); \
                const uint2 _lb01 = vload2(0, _tw_cur + _row_words); \
                _tw_cur += _step_words; \
                const int4 b_lo = FN(_la01, lane); \
                const int4 b_hi = FN(_lb01, lane); \
                XB_M16_DPAS_1(b_lo, b_hi) \
            } \
        } \
    } while (0)

#define XB_M16_PIPE_3W_OFF(FN, OFF0, OFF2) \
    do { \
        if (has_m1) { \
            if (kt_beg < kt_end) { \
                uint2 _ca01 = vload2(0, _tw_cur + (OFF0)); uint _ca2 = _tw_cur[(OFF2)]; \
                __global const uint *_twh0 = _tw_cur + _row_words; \
                uint2 _cb01 = vload2(0, _twh0 + (OFF0));   uint _cb2 = _twh0[(OFF2)]; \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                    XB_M16_READ_A2 \
                    const int4 b_lo = FN(_ca01.x, _ca01.y, _ca2, _boff, _rsh, _nz, lane); \
                    uint2 _na01 = _ca01, _nb01 = _cb01; uint _na2 = _ca2, _nb2 = _cb2; \
                    if (kt + XB_KS * 2 < kt_end) { \
                        _tw_cur += _step_words; \
                        _na01 = vload2(0, _tw_cur + (OFF0)); _na2 = _tw_cur[(OFF2)]; \
                        __global const uint *_twh = _tw_cur + _row_words; \
                        _nb01 = vload2(0, _twh + (OFF0));    _nb2 = _twh[(OFF2)]; \
                    } \
                    const int4 b_hi = FN(_cb01.x, _cb01.y, _cb2, _boff, _rsh, _nz, lane); \
                    XB_M16_DPAS_2(b_lo, b_hi) \
                    _ca01 = _na01; _ca2 = _na2; _cb01 = _nb01; _cb2 = _nb2; \
                } \
            } \
        } else { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                XB_M16_READ_A1 \
                const uint2 _la01 = vload2(0, _tw_cur + (OFF0)); const uint _la2 = _tw_cur[(OFF2)]; \
                __global const uint *_twh = _tw_cur + _row_words; \
                const uint2 _lb01 = vload2(0, _twh + (OFF0));    const uint _lb2 = _twh[(OFF2)]; \
                _tw_cur += _step_words; \
                const int4 b_lo = FN(_la01.x, _la01.y, _la2, _boff, _rsh, _nz, lane); \
                const int4 b_hi = FN(_lb01.x, _lb01.y, _lb2, _boff, _rsh, _nz, lane); \
                XB_M16_DPAS_1(b_lo, b_hi) \
            } \
        } \
    } while (0)

#define XB_M16_PIPE_3W_FIXED(FN, OFF0, OFF2) \
    do { \
        if (has_m1) { \
            if (kt_beg < kt_end) { \
                uint2 _ca01 = vload2(0, _tw_cur + (OFF0)); uint _ca2 = _tw_cur[(OFF2)]; \
                __global const uint *_twh0 = _tw_cur + _row_words; \
                uint2 _cb01 = vload2(0, _twh0 + (OFF0));   uint _cb2 = _twh0[(OFF2)]; \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                    XB_M16_READ_A2 \
                    const int4 b_lo = FN(_ca01.x, _ca01.y, _ca2, lane); \
                    uint2 _na01 = _ca01, _nb01 = _cb01; uint _na2 = _ca2, _nb2 = _cb2; \
                    if (kt + XB_KS * 2 < kt_end) { \
                        _tw_cur += _step_words; \
                        _na01 = vload2(0, _tw_cur + (OFF0)); _na2 = _tw_cur[(OFF2)]; \
                        __global const uint *_twh = _tw_cur + _row_words; \
                        _nb01 = vload2(0, _twh + (OFF0));    _nb2 = _twh[(OFF2)]; \
                    } \
                    const int4 b_hi = FN(_cb01.x, _cb01.y, _cb2, lane); \
                    XB_M16_DPAS_2(b_lo, b_hi) \
                    _ca01 = _na01; _ca2 = _na2; _cb01 = _nb01; _cb2 = _nb2; \
                } \
            } \
        } else { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                XB_M16_READ_A1 \
                const uint2 _la01 = vload2(0, _tw_cur + (OFF0)); const uint _la2 = _tw_cur[(OFF2)]; \
                __global const uint *_twh = _tw_cur + _row_words; \
                const uint2 _lb01 = vload2(0, _twh + (OFF0));    const uint _lb2 = _twh[(OFF2)]; \
                _tw_cur += _step_words; \
                const int4 b_lo = FN(_la01.x, _la01.y, _la2, lane); \
                const int4 b_hi = FN(_lb01.x, _lb01.y, _lb2, lane); \
                XB_M16_DPAS_1(b_lo, b_hi) \
            } \
        } \
    } while (0)

#define XB_M16_PIPE_4W(FN) \
    do { \
        if (has_m1) { \
            if (kt_beg < kt_end) { \
                uint2 _ca01 = vload2(0, _tw_cur + _u0); uint _ca2 = _tw_cur[_u2]; uint _ca3 = _tw_cur[_u3]; \
                __global const uint *_twh0 = _tw_cur + _row_words; \
                uint2 _cb01 = vload2(0, _twh0 + _u0);   uint _cb2 = _twh0[_u2];   uint _cb3 = _twh0[_u3]; \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                    XB_M16_READ_A2 \
                    const int4 b_lo = FN(_ca01.x, _ca01.y, _ca2, _ca3, _boff, _rsh, _nz, lane); \
                    uint2 _na01 = _ca01, _nb01 = _cb01; uint _na2 = _ca2, _na3 = _ca3, _nb2 = _cb2, _nb3 = _cb3; \
                    if (kt + XB_KS * 2 < kt_end) { \
                        _tw_cur += _step_words; \
                        _na01 = vload2(0, _tw_cur + _u0); _na2 = _tw_cur[_u2]; _na3 = _tw_cur[_u3]; \
                        __global const uint *_twh = _tw_cur + _row_words; \
                        _nb01 = vload2(0, _twh + _u0);    _nb2 = _twh[_u2];    _nb3 = _twh[_u3]; \
                    } \
                    const int4 b_hi = FN(_cb01.x, _cb01.y, _cb2, _cb3, _boff, _rsh, _nz, lane); \
                    XB_M16_DPAS_2(b_lo, b_hi) \
                    _ca01 = _na01; _ca2 = _na2; _ca3 = _na3; _cb01 = _nb01; _cb2 = _nb2; _cb3 = _nb3; \
                } \
            } \
        } else { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                XB_M16_READ_A1 \
                const uint2 _la01 = vload2(0, _tw_cur + _u0); const uint _la2 = _tw_cur[_u2]; const uint _la3 = _tw_cur[_u3]; \
                __global const uint *_twh = _tw_cur + _row_words; \
                const uint2 _lb01 = vload2(0, _twh + _u0);    const uint _lb2 = _twh[_u2];    const uint _lb3 = _twh[_u3]; \
                _tw_cur += _step_words; \
                const int4 b_lo = FN(_la01.x, _la01.y, _la2, _la3, _boff, _rsh, _nz, lane); \
                const int4 b_hi = FN(_lb01.x, _lb01.y, _lb2, _lb3, _boff, _rsh, _nz, lane); \
                XB_M16_DPAS_1(b_lo, b_hi) \
            } \
        } \
    } while (0)

#define XB_PAIR_LOAD_K6(FN) \
    const uint2 _la01 = vload2(0, _tw_cur + (lane * 3)); const uint _la2 = _tw_cur[lane * 3 + 2]; \
    __global const uint *_twh = _tw_cur + _row_words; \
    const uint2 _lb01 = vload2(0, _twh + (lane * 3));    const uint _lb2 = _twh[lane * 3 + 2]; \
    _tw_cur += _step_words; \
    const int4 b_lo = FN(_la01.x, _la01.y, _la2, lane); \
    const int4 b_hi = FN(_lb01.x, _lb01.y, _lb2, lane);

#define XB_PAIR_LOAD_3W(FN) \
    const uint2 _la01 = vload2(0, _tw_cur + _u0); const uint _la2 = _tw_cur[_u2]; \
    __global const uint *_twh = _tw_cur + _row_words; \
    const uint2 _lb01 = vload2(0, _twh + _u0);    const uint _lb2 = _twh[_u2]; \
    _tw_cur += _step_words; \
    const int4 b_lo = FN(_la01.x, _la01.y, _la2, _boff, _rsh, _nz, lane); \
    const int4 b_hi = FN(_lb01.x, _lb01.y, _lb2, _boff, _rsh, _nz, lane);

#define XB_PAIR_LOAD_4W(FN) \
    const uint2 _la01 = vload2(0, _tw_cur + _u0); const uint _la2 = _tw_cur[_u2]; const uint _la3 = _tw_cur[_u3]; \
    __global const uint *_twh = _tw_cur + _row_words; \
    const uint2 _lb01 = vload2(0, _twh + _u0);    const uint _lb2 = _twh[_u2];    const uint _lb3 = _twh[_u3]; \
    _tw_cur += _step_words; \
    const int4 b_lo = FN(_la01.x, _la01.y, _la2, _la3, _boff, _rsh, _nz, lane); \
    const int4 b_hi = FN(_lb01.x, _lb01.y, _lb2, _lb3, _boff, _rsh, _nz, lane);

#define XB_PAIR_LOAD_GEN() \
    const int4 b_lo = xb_unpack_even_gt48_vnni(_tw_cur, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, 0u, _gt64, _gt80, _need4, _tsh, _sh_p0, _sh_p1, _sh_p2, _sh_p3, _hi_m, lane); \
    const int4 b_hi = xb_unpack_even_gt48_vnni(_tw_cur + _row_words, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, 0u, _gt64, _gt80, _need4, _tsh, _sh_p0, _sh_p1, _sh_p2, _sh_p3, _hi_m, lane); \
    _tw_cur += _step_words;

#define XB_M16_RUN_UNPACK(PAIR_STMT) \
    do { \
        if (has_m1) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                XB_M16_READ_A2 \
                PAIR_STMT \
                XB_M16_DPAS_2(b_lo, b_hi) \
            } \
        } else { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                XB_M16_READ_A1 \
                PAIR_STMT \
                XB_M16_DPAS_1(b_lo, b_hi) \
            } \
        } \
    } while (0)

#define XB_M32_RUN_UNPACK(PAIR_STMT) \
    do { \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
            XB_M32_READ_A \
            PAIR_STMT \
            XB_M32_DPAS(b_lo, b_hi) \
        } \
    } while (0)

#define XB_M16_GT48_K6(FN) XB_M16_PIPE_3W_FIXED(FN, (lane * 3), (lane * 3 + 2))
#define XB_M16_GT48_3W(FN) XB_M16_PIPE_3W_OFF(FN, _u0, _u2)
#define XB_M16_GT48_4W(FN) XB_M16_PIPE_4W(FN)
#define XB_M16_GT48_GEN()  XB_M16_RUN_UNPACK(XB_PAIR_LOAD_GEN())

#define XB_M32_GT48_K6(FN) XB_M32_RUN_UNPACK(XB_PAIR_LOAD_K6(FN))
#define XB_M32_GT48_3W(FN) XB_M32_RUN_UNPACK(XB_PAIR_LOAD_3W(FN))
#define XB_M32_GT48_4W(FN) XB_M32_RUN_UNPACK(XB_PAIR_LOAD_4W(FN))
#define XB_M32_GT48_GEN()  XB_M32_RUN_UNPACK(XB_PAIR_LOAD_GEN())

#define XB_RUN_GT48_DISPATCH(PFX) \
    do { \
        const uint _n16  = (uint)(n16); \
        const uint _n32  = _n16 >> 1; \
        const uint _m16  = (uint)(frac_mask16) & 0xFFFFu; \
        const uint _sb   = (uint)(lane) * _n16; \
        const uint _u0   = _sb >> 5; \
        const uint _u1   = min(_u0 + 1u, _n32 - 1u); \
        const uint _u2   = min(_u0 + 2u, _n32 - 1u); \
        const uint _u3   = min(_u0 + 3u, _n32 - 1u); \
        const uint _boff = _sb & 31u; \
        const uint _rsh  = (32u - _boff) & 31u; \
        const uint _nz   = (uint)(-(int)(_boff != 0u)); \
        const long _row_words  = (long)(n_tiles_n) * (long)_n32; \
        const long _step_words = _row_words * (long)(XB_KS * 2); \
        __global const uint *_tw_cur = (trel) + ((long)(kt_beg) * (long)(n_tiles_n) + (long)(n_tile)) * (long)_n32; \
        if (_n16 == 96u && _m16 == 0x0000u) { \
            PFX##_K6(xb_unpack_k6_regs); \
        } else if (_n16 == 58u && _m16 == 0xDADAu) { \
            PFX##_3W(xb_unpack_k3p625_regs); \
        } else if (_n16 == 62u && _m16 == 0xFEFEu) { \
            PFX##_3W(xb_unpack_k3p875_regs); \
        } else if (_n16 == 66u && _m16 == 0x8080u) { \
            PFX##_3W(xb_unpack_k4p125_regs); \
        } else if (_n16 == 68u && _m16 == 0x8888u) { \
            PFX##_3W(xb_unpack_k4p25_regs); \
        } else if (_n16 == 70u && _m16 == 0xA4A4u) { \
            PFX##_4W(xb_unpack_k4p375_regs); \
        } else if (_n16 == 74u && _m16 == 0xDADAu) { \
            PFX##_4W(xb_unpack_k4p625_regs); \
        } else if (_n16 == 76u && _m16 == 0xEEEEu) { \
            PFX##_4W(xb_unpack_k4p75_regs); \
        } else if (_n16 == 78u && _m16 == 0xFEFEu) { \
            PFX##_4W(xb_unpack_k4p875_regs); \
        } else if (_n16 == 88u && _m16 == 0xAAAAu) { \
            PFX##_4W(xb_unpack_k5p5_regs); \
        } else { \
            const uint _ka    = (uint)(ka); \
            const uint _gt64  = (_n16 > 64u) ? 1u : 0u; \
            const uint _gt80  = (_n16 > 80u) ? 1u : 0u; \
            const uint _need4 = (_n16 > 68u && _n16 != 72u && _n16 != 80u && _n16 != 96u) ? 1u : 0u; \
            const uint _tsh   = _gt64 ? (96u - _n16) : (64u - _n16); \
            uint _sh_p0 = 0u, _sh_p1 = 0u, _sh_p2 = 0u, _sh_p3 = 0u, _hi_m = 0u; \
            { \
                uint _pos = 0u; \
                const uint _lb = _gt80 ? 96u : 80u; \
                for (uint _j = 0u; _j < 16u; ++_j) { \
                    _pos += _ka + ((_m16 >> _j) & 1u); \
                    const uint _s = (_pos <= 48u) ? (48u - _pos) : (_lb - _pos); \
                    if (_pos <= 48u) _hi_m |= (1u << _j); \
                    const uint _o = (_j & 3u) << 3; \
                    if (_j < 4u)       _sh_p0 |= (_s << _o); \
                    else if (_j < 8u)  _sh_p1 |= (_s << _o); \
                    else if (_j < 12u) _sh_p2 |= (_s << _o); \
                    else               _sh_p3 |= (_s << _o); \
                } \
            } \
            PFX##_GEN(); \
        } \
    } while (0)

#define XB_M16_EXEC_0  XB_M16_EXEC_STD(0)
#define XB_M16_EXEC_1  XB_M16_EXEC_STD(1)
#define XB_M16_EXEC_2  XB_M16_EXEC_STD(2)
#define XB_M16_EXEC_3  do { XB_DECLARE_UNPACK_STATE_3(trel, n16, ka, frac_mask16, lane, n_tiles_n, n_tile, kt_beg) XB_M16_PIPE_3W_OFF(xb_unpack_k3p5_regs, _u0, _u2); } while (0)
#define XB_M16_EXEC_4  do { XB_DECLARE_UNPACK_STATE_4(trel, n16, ka, frac_mask16, lane, n_tiles_n, n_tile, kt_beg) XB_M16_PIPE_3W_OFF(xb_unpack_k3p75_regs, _u0, _u2); } while (0)
#define XB_M16_EXEC_5  do { XB_DECLARE_UNPACK_STATE_5(trel, n16, ka, frac_mask16, lane, n_tiles_n, n_tile, kt_beg) XB_M16_PIPE_2W(xb_unpack_k4_regs); } while (0)
#define XB_M16_EXEC_6  do { XB_DECLARE_UNPACK_STATE_6(trel, n16, ka, frac_mask16, lane, n_tiles_n, n_tile, kt_beg) XB_M16_PIPE_3W_OFF(xb_unpack_k4p5_regs, _u0, _u2); } while (0)
#define XB_M16_EXEC_7  do { XB_DECLARE_UNPACK_STATE_7(trel, n16, ka, frac_mask16, lane, n_tiles_n, n_tile, kt_beg) XB_M16_PIPE_3W_FIXED(xb_unpack_k5_regs, 0, 2); } while (0)
#define XB_M16_EXEC_8  XB_M16_EXEC_STD(8)
#define XB_M16_EXEC_9  XB_RUN_GT48_DISPATCH(XB_M16_GT48)
#define XB_M16_EXEC_10 XB_M16_EXEC_STD(10)

#define XB_M32_EXEC_0  XB_M32_EXEC_STD(0)
#define XB_M32_EXEC_1  XB_M32_EXEC_STD(1)
#define XB_M32_EXEC_2  XB_M32_EXEC_STD(2)
#define XB_M32_EXEC_3  XB_M32_EXEC_STD(3)
#define XB_M32_EXEC_4  XB_M32_EXEC_STD(4)
#define XB_M32_EXEC_5  XB_M32_EXEC_STD(5)
#define XB_M32_EXEC_6  XB_M32_EXEC_STD(6)
#define XB_M32_EXEC_7  XB_M32_EXEC_STD(7)
#define XB_M32_EXEC_8  XB_M32_EXEC_STD(8)
#define XB_M32_EXEC_9  XB_RUN_GT48_DISPATCH(XB_M32_GT48)
#define XB_M32_EXEC_10 XB_M32_EXEC_STD(10)

#define XB_M16_EXEC_STD(MODE) \
    do { \
        XB_DECLARE_UNPACK_STATE_##MODE(trel, n16, ka, frac_mask16, lane, n_tiles_n, n_tile, kt_beg) \
        if (has_m1) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                XB_M16_LOOP_STEP_2(MODE) \
            } \
        } else { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
                XB_M16_LOOP_STEP_1(MODE) \
            } \
        } \
    } while (0)

#define XB_M32_EXEC_STD(MODE) \
    do { \
        XB_DECLARE_UNPACK_STATE_##MODE(trel, n16, ka, frac_mask16, lane, n_tiles_n, n_tile, kt_beg) \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
            XB_M32_LOOP_STEP(MODE) \
        } \
    } while (0)

// Unified kernel generator for M16 (TILE_M=16) and M32 (TILE_M=32)
// Grid: (ceil(N / 128), ceil(M / TILE_M), k_splits), Local: (XB_WG_THREADS, 1, 1)
#define XB_DEFINE_KERNEL_M16(KNAME, MODE) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(XB_WG_THREADS, 1, 1))) \
__kernel void KNAME( \
    __global const char   *__restrict A_i8, \
    __global const float  *__restrict Sx, \
    __global const uint   *__restrict trel, \
    __global const half   *__restrict Svh, \
    __global const ushort *__restrict Res_bf16, \
    __global ushort       *__restrict Y, \
    __global int          *__restrict Partial_i32, \
    const int M, \
    const int N, \
    const int K, \
    const int ldc, \
    const int col_off, \
    const int n_out, \
    const int n16, \
    const int ka, \
    const uint frac_mask16, \
    const float w_scale, \
    const int apply_out_h128, \
    const int has_residual, \
    const int k_splits \
) { \
    __local float slm_f[8][8][16]; \
    __local float slm_h[8][8][16]; \
    XB_DECLARE_SLM_I \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int my_col = (lane >> 1) | ((lane & 1) << 3); \
    const int sg_n = sg & 7; \
    const int sg_k = sg >> 3; \
    const int sn   = sg_n >> 1; \
    const int odd_n = sg_n & 1; \
    const int wg_x = (int)get_group_id(0); \
    const int wg_y = (int)get_group_id(1); \
    const int wg_z = (int)get_group_id(2); \
    const int m0   = wg_y * 16; \
    const int n_tile = wg_x * 8 + sg_n; \
    const int n0   = n_tile << 4; \
    const bool live_m = (m0 < M); \
    const bool live_n = (n0 < N); \
    const bool has_m1 = (m0 + 8 < M); \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    const int k_pairs   = k_tiles >> 1; \
    const int p_beg     = (k_splits > 1) ? ((k_pairs * wg_z) / k_splits) : 0; \
    const int p_end     = (k_splits > 1) ? ((k_pairs * (wg_z + 1)) / k_splits) : k_pairs; \
    const int kt_beg    = (p_beg + sg_k) * 2; \
    const int kt_end    = p_end * 2; \
    int8 c0 = (int8)(0), c1 = (int8)(0); \
    if (live_m && live_n) { \
        XB_M16_EXEC_##MODE; \
    } \
    XB_REDUCE_K_SLICE_I8(c0, slm_i); \
    XB_REDUCE_K_SLICE_I8(c1, slm_i); \
    if (k_splits > 1) { \
        if (sg_k == 0 && live_m && live_n) { \
            const long _ti = ((long)wg_y * (long)n_tiles_n + (long)n_tile) * (long)k_splits + (long)wg_z; \
            __global int *_pt = Partial_i32 + (_ti << 8); \
            XB_PARTIAL_WRITE8(_pt, c0); \
            if (has_m1) XB_PARTIAL_WRITE8(_pt + 128, c1); \
        } \
        return; \
    } \
    const float sv    = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f; \
    const float sv_my = (n0 + my_col < N) ? (float)Svh[n0 + my_col] : 0.0f; \
    const int colx0   = col_off + n0; \
    const int colx    = colx0 + lane; \
    const int colx_my = colx0 + my_col; \
    const bool ok_col    = (n0 + lane < N) && (n0 + lane < n_out) && (colx < ldc); \
    const bool ok_col_my = (n0 + my_col < N) && (n0 + my_col < n_out) && (colx_my < ldc); \
    const int pair_n0 = (wg_x * 128) + (sn * 32); \
    const bool ref_fast_m = (((m0 & ~31) + 32) <= M); \
    const bool fast_h128_base = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                                ((N & 31) == 0) && \
                                (pair_n0 + 32 <= n_out) && (col_off + pair_n0 + 32 <= ldc); \
    const bool fast_dir_base  = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                                (n0 + 16 <= N) && (n0 + 16 <= n_out) && (colx0 + 16 <= ldc); \
    const float k_h128 = w_scale * XB_INV_SQRT128_F32; \
    const float8 f0 = convert_float8(c0); \
    const float8 f1 = convert_float8(c1); \
    if (apply_out_h128 != 0) { \
        XB_EPI_CHUNK_H128(f0, 0, slm_f, slm_h); \
        XB_EPI_CHUNK_H128(f1, 8, slm_f, slm_h); \
    } else { \
        XB_EPI_CHUNK_DIRECT(f0, 0); \
        XB_EPI_CHUNK_DIRECT(f1, 8); \
    } \
}

#define XB_DEFINE_KERNEL_M32(KNAME, MODE) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(XB_WG_THREADS, 1, 1))) \
__kernel void KNAME( \
    __global const char   *__restrict A_i8, \
    __global const float  *__restrict Sx, \
    __global const uint   *__restrict trel, \
    __global const half   *__restrict Svh, \
    __global const ushort *__restrict Res_bf16, \
    __global ushort       *__restrict Y, \
    __global int          *__restrict Partial_i32, \
    const int M, \
    const int N, \
    const int K, \
    const int ldc, \
    const int col_off, \
    const int n_out, \
    const int n16, \
    const int ka, \
    const uint frac_mask16, \
    const float w_scale, \
    const int apply_out_h128, \
    const int has_residual, \
    const int k_splits \
) { \
    __local float slm_f[8][8][16]; \
    __local float slm_h[8][8][16]; \
    XB_DECLARE_SLM_I \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int my_col = (lane >> 1) | ((lane & 1) << 3); \
    const int sg_n = sg & 7; \
    const int sg_k = sg >> 3; \
    const int sn   = sg_n >> 1; \
    const int odd_n = sg_n & 1; \
    const int wg_x = (int)get_group_id(0); \
    const int wg_y = (int)get_group_id(1); \
    const int wg_z = (int)get_group_id(2); \
    const int m0   = wg_y * 32; \
    const int n_tile = wg_x * 8 + sg_n; \
    const int n0   = n_tile << 4; \
    const bool live_m = (m0 < M); \
    const bool live_n = (n0 < N); \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    const int k_pairs   = k_tiles >> 1; \
    const int p_beg     = (k_splits > 1) ? ((k_pairs * wg_z) / k_splits) : 0; \
    const int p_end     = (k_splits > 1) ? ((k_pairs * (wg_z + 1)) / k_splits) : k_pairs; \
    const int kt_beg    = (p_beg + sg_k) * 2; \
    const int kt_end    = p_end * 2; \
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
    if (live_m && live_n) { \
        XB_M32_EXEC_##MODE; \
    } \
    XB_REDUCE_K_SLICE_I8(c0, slm_i); \
    XB_REDUCE_K_SLICE_I8(c1, slm_i); \
    XB_REDUCE_K_SLICE_I8(c2, slm_i); \
    XB_REDUCE_K_SLICE_I8(c3, slm_i); \
    if (k_splits > 1) { \
        if (sg_k == 0 && live_m && live_n) { \
            const long _mb0 = (long)wg_y * 2L; \
            const long _ti0 = (_mb0 * (long)n_tiles_n + (long)n_tile) * (long)k_splits + (long)wg_z; \
            __global int *_p0 = Partial_i32 + (_ti0 << 8); \
            XB_PARTIAL_WRITE8(_p0, c0); \
            XB_PARTIAL_WRITE8(_p0 + 128, c1); \
            if (m0 + 16 < M) { \
                const long _ti1 = ((_mb0 + 1L) * (long)n_tiles_n + (long)n_tile) * (long)k_splits + (long)wg_z; \
                __global int *_p1 = Partial_i32 + (_ti1 << 8); \
                XB_PARTIAL_WRITE8(_p1, c2); \
                XB_PARTIAL_WRITE8(_p1 + 128, c3); \
            } \
        } \
        return; \
    } \
    const float sv    = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f; \
    const float sv_my = (n0 + my_col < N) ? (float)Svh[n0 + my_col] : 0.0f; \
    const int colx0   = col_off + n0; \
    const int colx    = colx0 + lane; \
    const int colx_my = colx0 + my_col; \
    const bool ok_col    = (n0 + lane < N) && (n0 + lane < n_out) && (colx < ldc); \
    const bool ok_col_my = (n0 + my_col < N) && (n0 + my_col < n_out) && (colx_my < ldc); \
    const int pair_n0 = (wg_x * 128) + (sn * 32); \
    const bool ref_fast_m = (((m0 & ~31) + 32) <= M); \
    const bool fast_h128_base = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                                ((N & 31) == 0) && \
                                (pair_n0 + 32 <= n_out) && (col_off + pair_n0 + 32 <= ldc); \
    const bool fast_dir_base  = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                                (n0 + 16 <= N) && (n0 + 16 <= n_out) && (colx0 + 16 <= ldc); \
    const float k_h128 = w_scale * XB_INV_SQRT128_F32; \
    const float8 f0 = convert_float8(c0); \
    const float8 f1 = convert_float8(c1); \
    const float8 f2 = convert_float8(c2); \
    const float8 f3 = convert_float8(c3); \
    if (apply_out_h128 != 0) { \
        XB_EPI_CHUNK_H128(f0,  0, slm_f, slm_h); \
        XB_EPI_CHUNK_H128(f1,  8, slm_f, slm_h); \
        XB_EPI_CHUNK_H128(f2, 16, slm_f, slm_h); \
        XB_EPI_CHUNK_H128(f3, 24, slm_f, slm_h); \
    } else { \
        XB_EPI_CHUNK_DIRECT(f0,  0); \
        XB_EPI_CHUNK_DIRECT(f1,  8); \
        XB_EPI_CHUNK_DIRECT(f2, 16); \
        XB_EPI_CHUNK_DIRECT(f3, 24); \
    } \
}

// Split-K exact int32 reduction + fused H_128_out + svh + optional residual BF16 epilogue.
// Reads contiguous 1024 B tile-local partials via intel_sub_group_block_read8 (8x fewer sends).
// Grid: (ceil(N / 128), ceil(M / 16), 1), Local: (128, 1, 1) (8 N-SGs, 8 WGs/Xe-core).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_batch_xmx_splitk_epilogue(
    __global const int    *__restrict Partial_i32,
    __global const float  *__restrict Sx,
    __global const half   *__restrict Svh,
    __global const ushort *__restrict Res_bf16,
    __global ushort       *__restrict Y,
    const int M,
    const int N,
    const int ldc,
    const int col_off,
    const int n_out,
    const float w_scale,
    const int apply_out_h128,
    const int has_residual,
    const int k_splits
) {
    __local float slm_f[8][8][16];
    __local float slm_h[8][8][16];
    const int sg_n   = (int)get_sub_group_id();
    const int sg_k   = 0;
    const int lane   = (int)get_sub_group_local_id();
    const int my_col = (lane >> 1) | ((lane & 1) << 3);
    const int sn     = sg_n >> 1;
    const int odd_n  = sg_n & 1;
    const int wg_x   = (int)get_group_id(0);
    const int wg_y   = (int)get_group_id(1);
    const int m0     = wg_y * 16;
    const int n_tile = wg_x * 8 + sg_n;
    const int n0     = n_tile << 4;
    const bool live_m = (m0 < M);
    const bool live_n = (n0 < N);
    const bool has_m1 = (m0 + 8 < M);
    int8 r0 = (int8)(0), r1 = (int8)(0);
    if (live_m && live_n) {
        const int n_tiles_n = N >> 4;
        const long tbase = ((long)wg_y * (long)n_tiles_n + (long)n_tile) * (long)k_splits;
        __global const int *p = Partial_i32 + (tbase << 8);
        if (has_m1) {
            for (int s = 0; s < k_splits; ++s, p += 256) {
                r0 += XB_PARTIAL_READ8(p);
                r1 += XB_PARTIAL_READ8(p + 128);
            }
        } else {
            for (int s = 0; s < k_splits; ++s, p += 256) {
                r0 += XB_PARTIAL_READ8(p);
            }
        }
    }
    const float8 f0 = convert_float8(r0);
    const float8 f1 = convert_float8(r1);
    const float sv    = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f;
    const float sv_my = (n0 + my_col < N) ? (float)Svh[n0 + my_col] : 0.0f;
    const int colx0   = col_off + n0;
    const int colx    = colx0 + lane;
    const int colx_my = colx0 + my_col;
    const bool ok_col    = (n0 + lane < N) && (n0 + lane < n_out) && (colx < ldc);
    const bool ok_col_my = (n0 + my_col < N) && (n0 + my_col < n_out) && (colx_my < ldc);
    const int pair_n0 = (wg_x * 128) + (sn * 32);
    const bool ref_fast_m = (((m0 & ~31) + 32) <= M);
    const bool fast_h128_base = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) &&
                                ((N & 31) == 0) &&
                                (pair_n0 + 32 <= n_out) && (col_off + pair_n0 + 32 <= ldc);
    const bool fast_dir_base  = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) &&
                                (n0 + 16 <= N) && (n0 + 16 <= n_out) && (colx0 + 16 <= ldc);
    const float k_h128 = w_scale * XB_INV_SQRT128_F32;
    if (apply_out_h128 != 0) {
        XB_EPI_CHUNK_H128(f0, 0, slm_f, slm_h);
        XB_EPI_CHUNK_H128(f1, 8, slm_f, slm_h);
    } else {
        XB_EPI_CHUNK_DIRECT(f0, 0);
        if (has_m1) XB_EPI_CHUNK_DIRECT(f1, 8);
    }
}

// M in [2..16] (TILE_M = 16)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k2,         0)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k2p5,       1)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k3,         2)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k3p5,       3)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k3p75,      4)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k4,         5)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k4p5,       6)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k5,         7)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_even_le48,  8)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_even_gt48,  9)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_generic,   10)

// M in [17..32] (TILE_M = 32)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k2,         0)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k2p5,       1)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k3,         2)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k3p5,       3)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k3p75,      4)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k4,         5)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k4p5,       6)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k5,         7)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_even_le48,  8)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_even_gt48,  9)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_generic,   10)

// ===========================================================================
// Single-Pass Direct-Register Exact-FP16 Horner cubic02 XMX Kernels
//   For KroQ v3 / v3.1 dense spine matrices (zeroslm_3600 = 0), Gemma-4 12B,
//   and --prefill-precision bf16 (M = 2..32 and tiled M > 32).
//   Uses native FP16 XMX DPAS (intel_sub_group_f16_f16_matrix_mad_k16) directly
//   on exact IEEE-754 binary16 Horner cubic02 weights — zero 0x3600 INT8 loss,
//   zero BF16 mantissa truncation, zero L2-strip DRAM roundtrip, 128-GRF 0-spill.
// ===========================================================================

inline uint xb_pair_f16_cubic02(const ushort s0, const ushort s1) {
    const uint b0 = xb_bsum_b16_6400(s0);
    const uint b1 = xb_bsum_b16_6400(s1);
    const half2 c_h  = (half2)(as_half((ushort)XB_EXL3_C_H_BITS), as_half((ushort)XB_EXL3_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)XB_EXL3_D_H_BITS), as_half((ushort)XB_EXL3_D_H_BITS));
    const half2 c0_h = (half2)(as_half((ushort)XB_CUBIC_C0_BITS), as_half((ushort)XB_CUBIC_C0_BITS));
    const half2 c1_h = (half2)(as_half((ushort)XB_CUBIC_C1_BITS), as_half((ushort)XB_CUBIC_C1_BITS));
    const half2 t    = fma(as_half2(b0 | (b1 << 16)), c_h, d_h);
    return as_uint(t * fma(c1_h, t * t, c0_h));
}

// Returns FP16 VNNI B-operand (16K x 16N, 8 packed half2 words per lane) in
// permuted column order: lane l holds column my_col = (l >> 1) | ((l & 1) << 3).
// Only 4 xor-1 shuffles per K=16 step; exact inverse is SLM[my_col] or xb_rotl4_lane.
inline int8 xb_pairs_to_vnni_f16_col(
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

// (F0) K=4.0 (n16 = 64, 32 uint32/tile) -> exact FP16 VNNI int8
inline int8 xb_unpack_k4_f16_regs(const uint2 w01, const int lane) {
    const uint w0   = xb_load_be16(w01.x);
    const uint w1   = xb_load_be16(w01.y);
    const uint prev = xb_shfl_prev_u32(w1, lane);
    const uint m0   = (prev << 16) | (w0 >> 16);
    const uint m1   = (w0   << 16) | (w1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_pair_f16_cubic02((ushort)(m0 >> 12), (ushort)(m0 >>  8)),
        xb_pair_f16_cubic02((ushort)(m1 >> 12), (ushort)(m1 >>  8)),
        xb_pair_f16_cubic02((ushort)(m0 >>  4), (ushort)(m0)),
        xb_pair_f16_cubic02((ushort)(m1 >>  4), (ushort)(m1)),
        xb_pair_f16_cubic02((ushort)(w0 >> 12), (ushort)(w0 >>  8)),
        xb_pair_f16_cubic02((ushort)(w1 >> 12), (ushort)(w1 >>  8)),
        xb_pair_f16_cubic02((ushort)(w0 >>  4), (ushort)(w0)),
        xb_pair_f16_cubic02((ushort)(w1 >>  4), (ushort)(w1)),
        lane
    );
}

// (F1) K=5.0 (n16 = 80, 40 uint32/tile) -> exact FP16 VNNI int8
inline int8 xb_unpack_k5_f16_regs(const uint w0, const uint w1, const uint w2, const int lane) {
    const int odd = lane & 1;
    const uint u0 = (odd != 0) ? (w0 >> 16)     : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu) : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)     : (w1 & 0xFFFFu);
    const uint u3 = (odd != 0) ? (w2 & 0xFFFFu) : (w1 >> 16);
    const uint u4 = (odd != 0) ? (w2 >> 16)     : (w2 & 0xFFFFu);
    const uint up = xb_shfl_prev_u32(u4, lane);
    const uint m0 = (up << 16) | u0;
    const uint v0 = (u0 << 16) | u1;
    const uint m1 = (u1 << 16) | u2;
    const uint v1 = (u2 << 16) | u3;
    const uint m2 = (u3 << 16) | u4;
    return xb_pairs_to_vnni_f16_col(
        xb_pair_f16_cubic02((ushort)(m0 >> 11), (ushort)(m0 >>  6)),
        xb_pair_f16_cubic02((ushort)(m1 >>  3), (ushort)(v1 >> 14)),
        xb_pair_f16_cubic02((ushort)(m0 >>  1), (ushort)(v0 >> 12)),
        xb_pair_f16_cubic02((ushort)(v1 >>  9), (ushort)(v1 >>  4)),
        xb_pair_f16_cubic02((ushort)(v0 >>  7), (ushort)(v0 >>  2)),
        xb_pair_f16_cubic02((ushort)(m2 >> 15), (ushort)(m2 >> 10)),
        xb_pair_f16_cubic02((ushort)(m1 >> 13), (ushort)(m1 >>  8)),
        xb_pair_f16_cubic02((ushort)(m2 >>  5), (ushort)(m2)),
        lane
    );
}

// (F2) K=5.5 (n16 = 88, mask16 = 0xAAAA, 44 uint32/tile) -> exact FP16 VNNI int8
inline int8 xb_unpack_k5p5_f16_regs(
    const uint r0, const uint r1, const uint r2, const uint r3,
    const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(r0);
    const uint a1 = xb_load_be16(r1);
    const uint a2 = xb_load_be16(r2);
    const uint a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(d2 >> 8, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16);
    const uint m1 = (d0 << 16) | (d1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_pair_f16_cubic02((ushort)(m0 >> 11), (ushort)(m0 >>  5)),
        xb_pair_f16_cubic02((ushort)(d1 >> 15), (ushort)(d1 >>  9)),
        xb_pair_f16_cubic02((ushort)(m0),       (ushort)(d0 >> 10)),
        xb_pair_f16_cubic02((ushort)(d1 >>  4), (ushort)(m2 >> 14)),
        xb_pair_f16_cubic02((ushort)(d0 >>  5), (ushort)(m1 >> 15)),
        xb_pair_f16_cubic02((ushort)(m2 >>  9), (ushort)(m2 >>  3)),
        xb_pair_f16_cubic02((ushort)(m1 >> 10), (ushort)(m1 >>  4)),
        xb_pair_f16_cubic02((ushort)(d2 >> 14), (ushort)(d2 >>  8)),
        lane
    );
}

// (F3) K=6.0 (n16 = 96, 48 uint32/tile) -> exact FP16 VNNI int8
inline int8 xb_unpack_k6_f16_regs(const uint r0, const uint r1, const uint r2, const int lane) {
    const uint w0   = xb_load_be16(r0);
    const uint w1   = xb_load_be16(r1);
    const uint w2   = xb_load_be16(r2);
    const uint prev = xb_shfl_prev_u32(w2, lane);
    const uint m0   = (prev << 16) | (w0 >> 16);
    const uint m1   = (w0   << 16) | (w1 >> 16);
    const uint m2   = (w1   << 16) | (w2 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_pair_f16_cubic02((ushort)(m0 >> 10), (ushort)(m0 >>  4)),
        xb_pair_f16_cubic02((ushort)(w1 >> 10), (ushort)(w1 >>  4)),
        xb_pair_f16_cubic02((ushort)(w0 >> 14), (ushort)(w0 >>  8)),
        xb_pair_f16_cubic02((ushort)(m2 >> 14), (ushort)(m2 >>  8)),
        xb_pair_f16_cubic02((ushort)(w0 >>  2), (ushort)(m1 >> 12)),
        xb_pair_f16_cubic02((ushort)(m2 >>  2), (ushort)(w2 >> 12)),
        xb_pair_f16_cubic02((ushort)(m1 >>  6), (ushort)(w1 >> 16)),
        xb_pair_f16_cubic02((ushort)(w2 >>  6), (ushort)(w2)),
        lane
    );
}

// (F4) General EVEN n16 in [50..96] -> exact FP16 VNNI int8 (0 a0, 0 spill)
inline int8 xb_unpack_even_gt48_f16_vnni(
    __global const uint *__restrict tw,
    const uint u0_i, const uint u1_i, const uint u2_i, const uint u3_i,
    const uint boff, const uint rsh, const uint nz_mask,
    const uint gt64, const uint gt80, const uint need4, const uint tsh,
    const uint sh_p0, const uint sh_p1, const uint sh_p2, const uint sh_p3, const uint hi_m,
    const int lane
) {
    const uint a0 = xb_load_be16(tw[u0_i]);
    const uint a1 = xb_load_be16(tw[u1_i]);
    const uint a2 = xb_load_be16(tw[u2_i]);
    const uint a3 = (need4 != 0u) ? xb_load_be16(tw[u3_i]) : 0u;
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz_mask);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz_mask);
    const uint d2 = (gt64 != 0u) ? ((a2 << boff) | ((a3 >> rsh) & nz_mask)) : 0u;
    const ulong tpair = (gt64 != 0u) ? (((ulong)d1 << 32) | (ulong)d2)
                                     : (((ulong)d0 << 32) | (ulong)d1);
    const uint prev16 = xb_shfl_prev_u32((uint)(tpair >> tsh) & 0xFFFFu, lane);
    const ulong hi64  = ((ulong)prev16 << 48) | ((ulong)d0 << 16) | (ulong)(d1 >> 16);
    const ulong lo64  = (gt80 != 0u)
        ? (((ulong)d1 << 32) | (ulong)d2)
        : (((ulong)d0 << 48) | ((ulong)d1 << 16) | (ulong)(d2 >> 16));
    const ushort s0  = (ushort)(hi64 >> ((sh_p0 >>  0) & 0x3Fu));
    const ushort s1  = (ushort)(hi64 >> ((sh_p0 >>  8) & 0x3Fu));
    const ushort s2  = (ushort)(hi64 >> ((sh_p0 >> 16) & 0x3Fu));
    const ushort s3  = (ushort)(hi64 >> ((sh_p0 >> 24) & 0x3Fu));
    const ushort s4  = (ushort)(hi64 >> ((sh_p1 >>  0) & 0x3Fu));
    const ushort s5  = (ushort)(hi64 >> ((sh_p1 >>  8) & 0x3Fu));
    const ushort s6  = (ushort)(hi64 >> ((sh_p1 >> 16) & 0x3Fu));
    const ushort s7  = (ushort)(hi64 >> ((sh_p1 >> 24) & 0x3Fu));
    const ulong src8  = ((hi_m >>  8u) & 1u) ? hi64 : lo64;
    const ulong src9  = ((hi_m >>  9u) & 1u) ? hi64 : lo64;
    const ulong src10 = ((hi_m >> 10u) & 1u) ? hi64 : lo64;
    const ulong src11 = ((hi_m >> 11u) & 1u) ? hi64 : lo64;
    const ulong src12 = ((hi_m >> 12u) & 1u) ? hi64 : lo64;
    const ulong src13 = ((hi_m >> 13u) & 1u) ? hi64 : lo64;
    const ulong src14 = ((hi_m >> 14u) & 1u) ? hi64 : lo64;
    const ulong src15 = ((hi_m >> 15u) & 1u) ? hi64 : lo64;
    const ushort s8  = (ushort)(src8  >> ((sh_p2 >>  0) & 0x3Fu));
    const ushort s9  = (ushort)(src9  >> ((sh_p2 >>  8) & 0x3Fu));
    const ushort s10 = (ushort)(src10 >> ((sh_p2 >> 16) & 0x3Fu));
    const ushort s11 = (ushort)(src11 >> ((sh_p2 >> 24) & 0x3Fu));
    const ushort s12 = (ushort)(src12 >> ((sh_p3 >>  0) & 0x3Fu));
    const ushort s13 = (ushort)(src13 >> ((sh_p3 >>  8) & 0x3Fu));
    const ushort s14 = (ushort)(src14 >> ((sh_p3 >> 16) & 0x3Fu));
    const ushort s15 = (ushort)(src15 >> ((sh_p3 >> 24) & 0x3Fu));
    return xb_pairs_to_vnni_f16_col(
        xb_pair_f16_cubic02(s0,  s1),  xb_pair_f16_cubic02(s8,  s9),
        xb_pair_f16_cubic02(s2,  s3),  xb_pair_f16_cubic02(s10, s11),
        xb_pair_f16_cubic02(s4,  s5),  xb_pair_f16_cubic02(s12, s13),
        xb_pair_f16_cubic02(s6,  s7),  xb_pair_f16_cubic02(s14, s15),
        lane
    );
}

#define XB_SHL128_STEP(HI, MI, LO, XL, KA, M16, J, OUT) \
    do { \
        const uint _k = (KA) + (((M16) >> (J)) & 1u); \
        if (_k != 0u) { \
            const uint _r = 32u - _k; \
            (HI) = ((HI) << _k) | ((MI) >> _r); \
            (MI) = ((MI) << _k) | ((LO) >> _r); \
            (LO) = ((LO) << _k) | ((XL) >> _r); \
            (XL) = (XL) << _k; \
        } \
        (OUT) = (ushort)((HI) >> 16); \
    } while (0)

// (F5) Generic ALL n16 in [12..96] (even & odd 1/16-bpw rungs, B=16, 128-bit window)
inline int8 xb_unpack_generic_u16_f16_vnni(
    __global const ushort *__restrict tw,
    const uint n16,
    const uint w0_i, const uint boff16, const uint rsh16, const uint nz_mask16,
    const uint ka, const uint m16, const int lane
) {
    const uint w1_i = xb_wrap_idx(w0_i + 1u, n16);
    const uint w2_i = xb_wrap_idx(w1_i + 1u, n16);
    const uint w3_i = xb_wrap_idx(w2_i + 1u, n16);
    const uint w4_i = xb_wrap_idx(w3_i + 1u, n16);
    const uint w5_i = xb_wrap_idx(w4_i + 1u, n16);
    const uint w6_i = xb_wrap_idx(w5_i + 1u, n16);
    const uint w7_i = xb_wrap_idx(w6_i + 1u, n16);
    const uint a0 = ((uint)tw[w0_i] << 16) | (uint)tw[w1_i];
    const uint a1 = ((uint)tw[w2_i] << 16) | (uint)tw[w3_i];
    const uint a2 = ((uint)tw[w4_i] << 16) | (uint)tw[w5_i];
    const uint a3 = ((uint)tw[w6_i] << 16) | (uint)tw[w7_i];
    uint hi = (a0 << boff16) | ((a1 >> rsh16) & nz_mask16);
    uint mi = (a1 << boff16) | ((a2 >> rsh16) & nz_mask16);
    uint lo = (a2 << boff16) | ((a3 >> rsh16) & nz_mask16);
    uint xl = (a3 << boff16);
    ushort s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    XB_SHL128_STEP(hi, mi, lo, xl, ka, m16,  0u, s0);  XB_SHL128_STEP(hi, mi, lo, xl, ka, m16,  1u, s1);
    XB_SHL128_STEP(hi, mi, lo, xl, ka, m16,  2u, s2);  XB_SHL128_STEP(hi, mi, lo, xl, ka, m16,  3u, s3);
    XB_SHL128_STEP(hi, mi, lo, xl, ka, m16,  4u, s4);  XB_SHL128_STEP(hi, mi, lo, xl, ka, m16,  5u, s5);
    XB_SHL128_STEP(hi, mi, lo, xl, ka, m16,  6u, s6);  XB_SHL128_STEP(hi, mi, lo, xl, ka, m16,  7u, s7);
    XB_SHL128_STEP(hi, mi, lo, xl, ka, m16,  8u, s8);  XB_SHL128_STEP(hi, mi, lo, xl, ka, m16,  9u, s9);
    XB_SHL128_STEP(hi, mi, lo, xl, ka, m16, 10u, s10); XB_SHL128_STEP(hi, mi, lo, xl, ka, m16, 11u, s11);
    XB_SHL128_STEP(hi, mi, lo, xl, ka, m16, 12u, s12); XB_SHL128_STEP(hi, mi, lo, xl, ka, m16, 13u, s13);
    XB_SHL128_STEP(hi, mi, lo, xl, ka, m16, 14u, s14); XB_SHL128_STEP(hi, mi, lo, xl, ka, m16, 15u, s15);
    return xb_pairs_to_vnni_f16_col(
        xb_pair_f16_cubic02(s0,  s1),  xb_pair_f16_cubic02(s8,  s9),
        xb_pair_f16_cubic02(s2,  s3),  xb_pair_f16_cubic02(s10, s11),
        xb_pair_f16_cubic02(s4,  s5),  xb_pair_f16_cubic02(s12, s13),
        xb_pair_f16_cubic02(s6,  s7),  xb_pair_f16_cubic02(s14, s15),
        lane
    );
}

#ifdef XEFITQ_PORTABLE_CPU
inline float8 xb_cpu_dpas_f16_col(
    __global const ushort *__restrict A_f16,
    const int M, const int K, const int m_base, const int k0,
    const int8 b, float8 acc
) {
    const uint w[8] = {
        as_uint(b.s0), as_uint(b.s1), as_uint(b.s2), as_uint(b.s3),
        as_uint(b.s4), as_uint(b.s5), as_uint(b.s6), as_uint(b.s7)
    };
    float r[8] = { acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7 };
    for (int e = 0; e < 8; ++e) {
        const int gm = m_base + e;
        if (gm < M) {
            float s = r[e];
            const __global ushort *a = A_f16 + (long)gm * K + k0;
            for (int p = 0; p < 8; ++p) {
                const half2 wh = as_half2(w[p]);
                s += (float)as_half(a[p * 2 + 0]) * (float)wh.x;
                s += (float)as_half(a[p * 2 + 1]) * (float)wh.y;
            }
            r[e] = s;
        }
    }
    return (float8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}
#define XB_F16_PARTIAL_WRITE8(P_PTR, C_VEC) \
    do { \
        for (int _e = 0; _e < 8; ++_e) (P_PTR)[_e * 16 + lane] = (C_VEC)[_e]; \
    } while (0)
#define XB_F16_PARTIAL_READ8(P_PTR) \
    ((float8)((P_PTR)[0 * 16 + lane], (P_PTR)[1 * 16 + lane], (P_PTR)[2 * 16 + lane], (P_PTR)[3 * 16 + lane], \
              (P_PTR)[4 * 16 + lane], (P_PTR)[5 * 16 + lane], (P_PTR)[6 * 16 + lane], (P_PTR)[7 * 16 + lane]))
#define XB_F16_M16_READ_A1
#define XB_F16_M16_READ_A2
#define XB_F16_M32_READ_A
#define XB_F16_M16_DPAS_1(B_VEC) c0 = xb_cpu_dpas_f16_col(A_f16, M, K, m0 + 0, kt << 4, (B_VEC), c0);
#define XB_F16_M16_DPAS_2(B_VEC) c0 = xb_cpu_dpas_f16_col(A_f16, M, K, m0 + 0, kt << 4, (B_VEC), c0); c1 = xb_cpu_dpas_f16_col(A_f16, M, K, m0 + 8, kt << 4, (B_VEC), c1);
#define XB_F16_M32_DPAS(B_VEC)   c0 = xb_cpu_dpas_f16_col(A_f16, M, K, m0 + 0, kt << 4, (B_VEC), c0); c1 = xb_cpu_dpas_f16_col(A_f16, M, K, m0 + 8, kt << 4, (B_VEC), c1); c2 = xb_cpu_dpas_f16_col(A_f16, M, K, m0 + 16, kt << 4, (B_VEC), c2); c3 = xb_cpu_dpas_f16_col(A_f16, M, K, m0 + 24, kt << 4, (B_VEC), c3);
#else
#define XB_F16_PARTIAL_WRITE8(P_PTR, C_VEC) \
    intel_sub_group_block_write8((__global uint *)(P_PTR), as_uint8(C_VEC))
#define XB_F16_PARTIAL_READ8(P_PTR) \
    as_float8(intel_sub_group_block_read8((const __global uint *)(P_PTR)))
#define XB_F16_M16_READ_A1 \
    ushort _a0[8]; \
    intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_f16, K * 2, M, K * 2, (int2)(kt << 4, m0), _a0);
#define XB_F16_M16_READ_A2 \
    ushort _a[16]; \
    intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)A_f16, K * 2, M, K * 2, (int2)(kt << 4, m0), _a);
#define XB_F16_M32_READ_A \
    ushort _a0[32]; \
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)A_f16, K * 2, M, K * 2, (int2)(kt << 4, m0), _a0);
#define XB_F16_M16_DPAS_1(B_VEC) \
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[0])), (B_VEC), c0);
#define XB_F16_M16_DPAS_2(B_VEC) \
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a[0])), (B_VEC), c0); \
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a[8])), (B_VEC), c1);
#define XB_F16_M32_DPAS(B_VEC) \
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[0])),  (B_VEC), c0); \
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[8])),  (B_VEC), c1); \
    c2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[16])), (B_VEC), c2); \
    c3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_a0[24])), (B_VEC), c3);
#endif

#if XB_KS > 1
#define XB_DECLARE_SLM_FK __local float slm_k[XB_KS - 1][8][8][16];
#define XB_REDUCE_K_SLICE_F32(C_VEC, SLMK) \
    do { \
        if (sg_k != 0) { \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) (SLMK)[sg_k - 1][sg_n][_e][lane] = (C_VEC)[_e]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg_k == 0) { \
            _Pragma("unroll") \
            for (int _ks = 0; _ks < (XB_KS - 1); ++_ks) { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) (C_VEC)[_e] += (SLMK)[_ks][sg_n][_e][lane]; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } while (0)
#else
#define XB_DECLARE_SLM_FK
#define XB_REDUCE_K_SLICE_F32(C_VEC, SLMK) do {} while (0)
#endif

// Exact FP16 epilogue (no Sx array; matches xefitq_v4_gemm_f16_32x32_h128_epilogue sc = k_h128 * sv)
#define XB_F16_EPI_CHUNK_H128(F_VEC, ROFF, SLMF, SLMH) \
    do { \
        if (sg_k == 0) { \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) (SLMF)[sg_n][_e][my_col] = (F_VEC)[_e]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg_k == 0) { \
            const int _p0 = (sn << 1); \
            const int _p1 = _p0 + 1; \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) { \
                const float _fa = (SLMF)[_p0][_e][lane]; \
                const float _fb = (SLMF)[_p1][_e][lane]; \
                const float _t  = (odd_n == 0) ? (_fa + _fb) : (_fa - _fb); \
                (SLMH)[sg_n][_e][lane] = xb_fwht16_lane(_t, lane); \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg_k == 0 && live_m && live_n) { \
            const float _sc = k_h128 * sv; \
            if (fast_h128_base && (m0 + (ROFF) + 8 <= M)) { \
                ushort _y[8]; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const float _h = xb_h4((SLMH)[odd_n + 0][_e][lane], (SLMH)[odd_n + 2][_e][lane], \
                                           (SLMH)[odd_n + 4][_e][lane], (SLMH)[odd_n + 6][_e][lane], sn); \
                    _y[_e] = xb_f32_to_bf16(_h * _sc); \
                } \
                XB_BLOCK_WRITE8(Y, ldc, M, colx0, m0 + (ROFF), _y); \
            } else { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _gm = m0 + (ROFF) + _e; \
                    if (_gm < M && ok_col) { \
                        const float _h = xb_h4((SLMH)[odd_n + 0][_e][lane], (SLMH)[odd_n + 2][_e][lane], \
                                               (SLMH)[odd_n + 4][_e][lane], (SLMH)[odd_n + 6][_e][lane], sn); \
                        const float _v = _h * _sc; \
                        const long _off = (long)_gm * ldc + colx; \
                        const float _r = (has_residual != 0) ? xb_bf16_to_f32(Res_bf16[_off]) : 0.0f; \
                        Y[_off] = xb_f32_to_bf16(_v + _r); \
                    } \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } while (0)

#define XB_F16_EPI_CHUNK_DIRECT(F_VEC, ROFF) \
    do { \
        if (sg_k == 0 && live_m && live_n) { \
            if (fast_dir_base && (m0 + (ROFF) + 8 <= M)) { \
                const float _sc = w_scale * sv; \
                ushort _y[8]; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const float _fv = as_float(xb_rotl4_lane(as_uint((F_VEC)[_e]), lane)); \
                    _y[_e] = xb_f32_to_bf16(_fv * _sc); \
                } \
                XB_BLOCK_WRITE8(Y, ldc, M, colx0, m0 + (ROFF), _y); \
            } else { \
                const float _sc = w_scale * sv_my; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _gm = m0 + (ROFF) + _e; \
                    if (_gm < M && ok_col_my) { \
                        const long _off = (long)_gm * ldc + colx_my; \
                        const float _r = (has_residual != 0) ? xb_bf16_to_f32(Res_bf16[_off]) : 0.0f; \
                        Y[_off] = xb_f32_to_bf16((F_VEC)[_e] * _sc + _r); \
                    } \
                } \
            } \
        } \
    } while (0)

// 1-ahead software-pipelined K-loop bodies for FP16 modes (0=k4, 1=k5, 2=k5p5, 3=k6, 4=even_gt48, 5=generic)
#define XB_F16_PIPE_2W_M16(FN) \
    do { \
        const long _step_words = (long)(n_tiles_n) * 32L * (long)XB_KS; \
        __global const uint *_tw_cur = (trel) + ((long)(kt_beg) * (long)(n_tiles_n) + (long)(n_tile)) * 32L + (long)(lane << 1); \
        if (kt_beg < kt_end) { \
            uint2 _c01 = vload2(0, _tw_cur); \
            if (has_m1) { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A2 \
                    uint2 _n01 = _c01; \
                    if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur); } \
                    const int8 _b = FN(_c01, lane); \
                    XB_F16_M16_DPAS_2(_b) \
                    _c01 = _n01; \
                } \
            } else { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A1 \
                    uint2 _n01 = _c01; \
                    if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur); } \
                    const int8 _b = FN(_c01, lane); \
                    XB_F16_M16_DPAS_1(_b) \
                    _c01 = _n01; \
                } \
            } \
        } \
    } while (0)

#define XB_F16_PIPE_2W_M32(FN) \
    do { \
        const long _step_words = (long)(n_tiles_n) * 32L * (long)XB_KS; \
        __global const uint *_tw_cur = (trel) + ((long)(kt_beg) * (long)(n_tiles_n) + (long)(n_tile)) * 32L + (long)(lane << 1); \
        if (kt_beg < kt_end) { \
            uint2 _c01 = vload2(0, _tw_cur); \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                XB_F16_M32_READ_A \
                uint2 _n01 = _c01; \
                if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur); } \
                const int8 _b = FN(_c01, lane); \
                XB_F16_M32_DPAS(_b) \
                _c01 = _n01; \
            } \
        } \
    } while (0)

#define XB_F16_PIPE_3W_FIXED_M16(FN, WORDS_PER_TILE, LANE_OFF) \
    do { \
        const long _step_words = (long)(n_tiles_n) * (long)(WORDS_PER_TILE) * (long)XB_KS; \
        __global const uint *_tw_cur = (trel) + ((long)(kt_beg) * (long)(n_tiles_n) + (long)(n_tile)) * (long)(WORDS_PER_TILE) + (long)(LANE_OFF); \
        if (kt_beg < kt_end) { \
            uint2 _c01 = vload2(0, _tw_cur); uint _c2 = _tw_cur[2]; \
            if (has_m1) { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A2 \
                    uint2 _n01 = _c01; uint _n2 = _c2; \
                    if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur); _n2 = _tw_cur[2]; } \
                    const int8 _b = FN(_c01.x, _c01.y, _c2, lane); \
                    XB_F16_M16_DPAS_2(_b) \
                    _c01 = _n01; _c2 = _n2; \
                } \
            } else { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A1 \
                    uint2 _n01 = _c01; uint _n2 = _c2; \
                    if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur); _n2 = _tw_cur[2]; } \
                    const int8 _b = FN(_c01.x, _c01.y, _c2, lane); \
                    XB_F16_M16_DPAS_1(_b) \
                    _c01 = _n01; _c2 = _n2; \
                } \
            } \
        } \
    } while (0)

#define XB_F16_PIPE_3W_FIXED_M32(FN, WORDS_PER_TILE, LANE_OFF) \
    do { \
        const long _step_words = (long)(n_tiles_n) * (long)(WORDS_PER_TILE) * (long)XB_KS; \
        __global const uint *_tw_cur = (trel) + ((long)(kt_beg) * (long)(n_tiles_n) + (long)(n_tile)) * (long)(WORDS_PER_TILE) + (long)(LANE_OFF); \
        if (kt_beg < kt_end) { \
            uint2 _c01 = vload2(0, _tw_cur); uint _c2 = _tw_cur[2]; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                XB_F16_M32_READ_A \
                uint2 _n01 = _c01; uint _n2 = _c2; \
                if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur); _n2 = _tw_cur[2]; } \
                const int8 _b = FN(_c01.x, _c01.y, _c2, lane); \
                XB_F16_M32_DPAS(_b) \
                _c01 = _n01; _c2 = _n2; \
            } \
        } \
    } while (0)

#define XB_F16_PIPE_4W_K5P5_M16() \
    do { \
        const uint _sb = (uint)(lane) * 88u; \
        const uint _u0 = _sb >> 5; \
        const uint _u2 = min(_u0 + 2u, 43u); \
        const uint _u3 = min(_u0 + 3u, 43u); \
        const uint _boff = _sb & 31u; \
        const uint _rsh  = (32u - _boff) & 31u; \
        const uint _nz   = (uint)(-(int)(_boff != 0u)); \
        const long _step_words = (long)(n_tiles_n) * 44L * (long)XB_KS; \
        __global const uint *_tw_cur = (trel) + ((long)(kt_beg) * (long)(n_tiles_n) + (long)(n_tile)) * 44L; \
        if (kt_beg < kt_end) { \
            uint2 _c01 = vload2(0, _tw_cur + _u0); uint _c2 = _tw_cur[_u2]; uint _c3 = _tw_cur[_u3]; \
            if (has_m1) { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A2 \
                    uint2 _n01 = _c01; uint _n2 = _c2, _n3 = _c3; \
                    if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur + _u0); _n2 = _tw_cur[_u2]; _n3 = _tw_cur[_u3]; } \
                    const int8 _b = xb_unpack_k5p5_f16_regs(_c01.x, _c01.y, _c2, _c3, _boff, _rsh, _nz, lane); \
                    XB_F16_M16_DPAS_2(_b) \
                    _c01 = _n01; _c2 = _n2; _c3 = _n3; \
                } \
            } else { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A1 \
                    uint2 _n01 = _c01; uint _n2 = _c2, _n3 = _c3; \
                    if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur + _u0); _n2 = _tw_cur[_u2]; _n3 = _tw_cur[_u3]; } \
                    const int8 _b = xb_unpack_k5p5_f16_regs(_c01.x, _c01.y, _c2, _c3, _boff, _rsh, _nz, lane); \
                    XB_F16_M16_DPAS_1(_b) \
                    _c01 = _n01; _c2 = _n2; _c3 = _n3; \
                } \
            } \
        } \
    } while (0)

#define XB_F16_PIPE_4W_K5P5_M32() \
    do { \
        const uint _sb = (uint)(lane) * 88u; \
        const uint _u0 = _sb >> 5; \
        const uint _u2 = min(_u0 + 2u, 43u); \
        const uint _u3 = min(_u0 + 3u, 43u); \
        const uint _boff = _sb & 31u; \
        const uint _rsh  = (32u - _boff) & 31u; \
        const uint _nz   = (uint)(-(int)(_boff != 0u)); \
        const long _step_words = (long)(n_tiles_n) * 44L * (long)XB_KS; \
        __global const uint *_tw_cur = (trel) + ((long)(kt_beg) * (long)(n_tiles_n) + (long)(n_tile)) * 44L; \
        if (kt_beg < kt_end) { \
            uint2 _c01 = vload2(0, _tw_cur + _u0); uint _c2 = _tw_cur[_u2]; uint _c3 = _tw_cur[_u3]; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                XB_F16_M32_READ_A \
                uint2 _n01 = _c01; uint _n2 = _c2, _n3 = _c3; \
                if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur + _u0); _n2 = _tw_cur[_u2]; _n3 = _tw_cur[_u3]; } \
                const int8 _b = xb_unpack_k5p5_f16_regs(_c01.x, _c01.y, _c2, _c3, _boff, _rsh, _nz, lane); \
                XB_F16_M32_DPAS(_b) \
                _c01 = _n01; _c2 = _n2; _c3 = _n3; \
            } \
        } \
    } while (0)

#define XB_F16_DECL_EVEN_GT48() \
    const uint _n16   = (uint)(n16); \
    const uint _n32   = _n16 >> 1; \
    const uint _ka    = (uint)(ka); \
    const uint _m16   = (uint)(frac_mask16) & 0xFFFFu; \
    const uint _sb    = (uint)(lane) * _n16; \
    const uint _u0    = _sb >> 5; \
    const uint _u1    = min(_u0 + 1u, _n32 - 1u); \
    const uint _u2    = min(_u0 + 2u, _n32 - 1u); \
    const uint _u3    = min(_u0 + 3u, _n32 - 1u); \
    const uint _boff  = _sb & 31u; \
    const uint _rsh   = (32u - _boff) & 31u; \
    const uint _nz    = (uint)(-(int)(_boff != 0u)); \
    const uint _gt64  = (_n16 > 64u) ? 1u : 0u; \
    const uint _gt80  = (_n16 > 80u) ? 1u : 0u; \
    const uint _need4 = (_n16 > 68u && _n16 != 72u && _n16 != 80u && _n16 != 96u) ? 1u : 0u; \
    const uint _tsh   = _gt64 ? (96u - _n16) : (64u - _n16); \
    uint _sh_p0 = 0u, _sh_p1 = 0u, _sh_p2 = 0u, _sh_p3 = 0u, _hi_m = 0u; \
    { \
        uint _pos = 0u; \
        const uint _lb = _gt80 ? 96u : 80u; \
        for (uint _j = 0u; _j < 16u; ++_j) { \
            _pos += _ka + ((_m16 >> _j) & 1u); \
            const uint _s = (_pos <= 48u) ? (48u - _pos) : (_lb - _pos); \
            if (_pos <= 48u) _hi_m |= (1u << _j); \
            const uint _o = (_j & 3u) << 3; \
            if (_j < 4u)       _sh_p0 |= (_s << _o); \
            else if (_j < 8u)  _sh_p1 |= (_s << _o); \
            else if (_j < 12u) _sh_p2 |= (_s << _o); \
            else               _sh_p3 |= (_s << _o); \
        } \
    } \
    const long _step_words = (long)(n_tiles_n) * (long)_n32 * (long)XB_KS; \
    __global const uint *_tw_cur = (trel) + ((long)(kt_beg) * (long)(n_tiles_n) + (long)(n_tile)) * (long)_n32;

#define XB_F16_DECL_GENERIC() \
    const uint _n16   = (uint)(n16); \
    const uint _end_b = (uint)(lane) * _n16; \
    const uint _sb    = (_end_b < 16u) ? (_n16 * 16u + _end_b - 16u) : (_end_b - 16u); \
    const uint _w0    = _sb >> 4; \
    const uint _boff16 = _sb & 15u; \
    const uint _rsh16  = (32u - _boff16) & 31u; \
    const uint _nz16   = (uint)(-(int)(_boff16 != 0u)); \
    const uint _ka     = (uint)(ka); \
    const uint _m16    = (uint)(frac_mask16) & 0xFFFFu; \
    const long _step_words = (long)(n_tiles_n) * (long)_n16 * (long)XB_KS; \
    __global const ushort *_tw_cur = (__global const ushort *)(trel) + ((long)(kt_beg) * (long)(n_tiles_n) + (long)(n_tile)) * (long)_n16;

#define XB_F16_M16_EXEC_0 XB_F16_PIPE_2W_M16(xb_unpack_k4_f16_regs)
#define XB_F16_M16_EXEC_1 XB_F16_PIPE_3W_FIXED_M16(xb_unpack_k5_f16_regs, 40, (((lane) >> 1) * 5 + (((lane) & 1) << 1)))
#define XB_F16_M16_EXEC_2 XB_F16_PIPE_4W_K5P5_M16()
#define XB_F16_M16_EXEC_3 XB_F16_PIPE_3W_FIXED_M16(xb_unpack_k6_f16_regs, 48, ((lane) * 3))
#define XB_F16_M16_EXEC_4 \
    do { \
        XB_F16_DECL_EVEN_GT48() \
        if (has_m1) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                XB_F16_M16_READ_A2 \
                const int8 _b = xb_unpack_even_gt48_f16_vnni(_tw_cur, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, _gt64, _gt80, _need4, _tsh, _sh_p0, _sh_p1, _sh_p2, _sh_p3, _hi_m, lane); \
                _tw_cur += _step_words; \
                XB_F16_M16_DPAS_2(_b) \
            } \
        } else { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                XB_F16_M16_READ_A1 \
                const int8 _b = xb_unpack_even_gt48_f16_vnni(_tw_cur, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, _gt64, _gt80, _need4, _tsh, _sh_p0, _sh_p1, _sh_p2, _sh_p3, _hi_m, lane); \
                _tw_cur += _step_words; \
                XB_F16_M16_DPAS_1(_b) \
            } \
        } \
    } while (0)
#define XB_F16_M16_EXEC_5 \
    do { \
        XB_F16_DECL_GENERIC() \
        if (has_m1) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                XB_F16_M16_READ_A2 \
                const int8 _b = xb_unpack_generic_u16_f16_vnni(_tw_cur, _n16, _w0, _boff16, _rsh16, _nz16, _ka, _m16, lane); \
                _tw_cur += _step_words; \
                XB_F16_M16_DPAS_2(_b) \
            } \
        } else { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                XB_F16_M16_READ_A1 \
                const int8 _b = xb_unpack_generic_u16_f16_vnni(_tw_cur, _n16, _w0, _boff16, _rsh16, _nz16, _ka, _m16, lane); \
                _tw_cur += _step_words; \
                XB_F16_M16_DPAS_1(_b) \
            } \
        } \
    } while (0)

#define XB_F16_M32_EXEC_0 XB_F16_PIPE_2W_M32(xb_unpack_k4_f16_regs)
#define XB_F16_M32_EXEC_1 XB_F16_PIPE_3W_FIXED_M32(xb_unpack_k5_f16_regs, 40, (((lane) >> 1) * 5 + (((lane) & 1) << 1)))
#define XB_F16_M32_EXEC_2 XB_F16_PIPE_4W_K5P5_M32()
#define XB_F16_M32_EXEC_3 XB_F16_PIPE_3W_FIXED_M32(xb_unpack_k6_f16_regs, 48, ((lane) * 3))
#define XB_F16_M32_EXEC_4 \
    do { \
        XB_F16_DECL_EVEN_GT48() \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
            XB_F16_M32_READ_A \
            const int8 _b = xb_unpack_even_gt48_f16_vnni(_tw_cur, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, _gt64, _gt80, _need4, _tsh, _sh_p0, _sh_p1, _sh_p2, _sh_p3, _hi_m, lane); \
            _tw_cur += _step_words; \
            XB_F16_M32_DPAS(_b) \
        } \
    } while (0)
#define XB_F16_M32_EXEC_5 \
    do { \
        XB_F16_DECL_GENERIC() \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
            XB_F16_M32_READ_A \
            const int8 _b = xb_unpack_generic_u16_f16_vnni(_tw_cur, _n16, _w0, _boff16, _rsh16, _nz16, _ka, _m16, lane); \
            _tw_cur += _step_words; \
            XB_F16_M32_DPAS(_b) \
        } \
    } while (0)

#define XB_DEFINE_F16_KERNEL_M16(KNAME, MODE) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(XB_WG_THREADS, 1, 1))) \
__kernel void KNAME( \
    __global const ushort *__restrict A_f16, \
    __global const uint   *__restrict trel, \
    __global const half   *__restrict Svh, \
    __global const ushort *__restrict Res_bf16, \
    __global ushort       *__restrict Y, \
    __global float        *__restrict Partial_f32, \
    const int M, \
    const int N, \
    const int K, \
    const int ldc, \
    const int col_off, \
    const int n_out, \
    const int n16, \
    const int ka, \
    const uint frac_mask16, \
    const float w_scale, \
    const int apply_out_h128, \
    const int has_residual, \
    const int k_splits \
) { \
    __local float slm_f[8][8][16]; \
    __local float slm_h[8][8][16]; \
    XB_DECLARE_SLM_FK \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int my_col = (lane >> 1) | ((lane & 1) << 3); \
    const int sg_n = sg & 7; \
    const int sg_k = sg >> 3; \
    const int sn   = sg_n >> 1; \
    const int odd_n = sg_n & 1; \
    const int wg_x = (int)get_group_id(0); \
    const int wg_y = (int)get_group_id(1); \
    const int wg_z = (int)get_group_id(2); \
    const int m0   = wg_y * 16; \
    const int n_tile = wg_x * 8 + sg_n; \
    const int n0   = n_tile << 4; \
    const bool live_m = (m0 < M); \
    const bool live_n = (n0 < N); \
    const bool has_m1 = (m0 + 8 < M); \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    const int t_beg     = (k_splits > 1) ? ((k_tiles * wg_z) / k_splits) : 0; \
    const int t_end     = (k_splits > 1) ? ((k_tiles * (wg_z + 1)) / k_splits) : k_tiles; \
    const int kt_beg    = t_beg + sg_k; \
    const int kt_end    = t_end; \
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f); \
    if (live_m && live_n) { \
        XB_F16_M16_EXEC_##MODE; \
    } \
    XB_REDUCE_K_SLICE_F32(c0, slm_k); \
    XB_REDUCE_K_SLICE_F32(c1, slm_k); \
    if (k_splits > 1) { \
        if (sg_k == 0 && live_m && live_n) { \
            const long _ti = ((long)wg_y * (long)n_tiles_n + (long)n_tile) * (long)k_splits + (long)wg_z; \
            __global float *_pt = Partial_f32 + (_ti << 8); \
            XB_F16_PARTIAL_WRITE8(_pt, c0); \
            if (has_m1) XB_F16_PARTIAL_WRITE8(_pt + 128, c1); \
        } \
        return; \
    } \
    const float sv    = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f; \
    const float sv_my = (n0 + my_col < N) ? (float)Svh[n0 + my_col] : 0.0f; \
    const int colx0   = col_off + n0; \
    const int colx    = colx0 + lane; \
    const int colx_my = colx0 + my_col; \
    const bool ok_col    = (n0 + lane < N) && (n0 + lane < n_out) && (colx < ldc); \
    const bool ok_col_my = (n0 + my_col < N) && (n0 + my_col < n_out) && (colx_my < ldc); \
    const int pair_n0 = (wg_x * 128) + (sn * 32); \
    const bool fast_h128_base = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                                ((N & 31) == 0) && \
                                (pair_n0 + 32 <= n_out) && (col_off + pair_n0 + 32 <= ldc); \
    const bool fast_dir_base  = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                                (n0 + 16 <= N) && (n0 + 16 <= n_out) && (colx0 + 16 <= ldc); \
    const float k_h128 = w_scale * XB_INV_SQRT128_F32; \
    if (apply_out_h128 != 0) { \
        XB_F16_EPI_CHUNK_H128(c0, 0, slm_f, slm_h); \
        XB_F16_EPI_CHUNK_H128(c1, 8, slm_f, slm_h); \
    } else { \
        XB_F16_EPI_CHUNK_DIRECT(c0, 0); \
        XB_F16_EPI_CHUNK_DIRECT(c1, 8); \
    } \
}

#define XB_DEFINE_F16_KERNEL_M32(KNAME, MODE) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(XB_WG_THREADS, 1, 1))) \
__kernel void KNAME( \
    __global const ushort *__restrict A_f16, \
    __global const uint   *__restrict trel, \
    __global const half   *__restrict Svh, \
    __global const ushort *__restrict Res_bf16, \
    __global ushort       *__restrict Y, \
    __global float        *__restrict Partial_f32, \
    const int M, \
    const int N, \
    const int K, \
    const int ldc, \
    const int col_off, \
    const int n_out, \
    const int n16, \
    const int ka, \
    const uint frac_mask16, \
    const float w_scale, \
    const int apply_out_h128, \
    const int has_residual, \
    const int k_splits \
) { \
    __local float slm_f[8][8][16]; \
    __local float slm_h[8][8][16]; \
    XB_DECLARE_SLM_FK \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int my_col = (lane >> 1) | ((lane & 1) << 3); \
    const int sg_n = sg & 7; \
    const int sg_k = sg >> 3; \
    const int sn   = sg_n >> 1; \
    const int odd_n = sg_n & 1; \
    const int wg_x = (int)get_group_id(0); \
    const int wg_y = (int)get_group_id(1); \
    const int wg_z = (int)get_group_id(2); \
    const int m0   = wg_y * 32; \
    const int n_tile = wg_x * 8 + sg_n; \
    const int n0   = n_tile << 4; \
    const bool live_m = (m0 < M); \
    const bool live_n = (n0 < N); \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    const int t_beg     = (k_splits > 1) ? ((k_tiles * wg_z) / k_splits) : 0; \
    const int t_end     = (k_splits > 1) ? ((k_tiles * (wg_z + 1)) / k_splits) : k_tiles; \
    const int kt_beg    = t_beg + sg_k; \
    const int kt_end    = t_end; \
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f); \
    if (live_m && live_n) { \
        XB_F16_M32_EXEC_##MODE; \
    } \
    XB_REDUCE_K_SLICE_F32(c0, slm_k); \
    XB_REDUCE_K_SLICE_F32(c1, slm_k); \
    XB_REDUCE_K_SLICE_F32(c2, slm_k); \
    XB_REDUCE_K_SLICE_F32(c3, slm_k); \
    if (k_splits > 1) { \
        if (sg_k == 0 && live_m && live_n) { \
            const long _mb0 = (long)wg_y * 2L; \
            const long _ti0 = (_mb0 * (long)n_tiles_n + (long)n_tile) * (long)k_splits + (long)wg_z; \
            __global float *_p0 = Partial_f32 + (_ti0 << 8); \
            XB_F16_PARTIAL_WRITE8(_p0, c0); \
            XB_F16_PARTIAL_WRITE8(_p0 + 128, c1); \
            if (m0 + 16 < M) { \
                const long _ti1 = ((_mb0 + 1L) * (long)n_tiles_n + (long)n_tile) * (long)k_splits + (long)wg_z; \
                __global float *_p1 = Partial_f32 + (_ti1 << 8); \
                XB_F16_PARTIAL_WRITE8(_p1, c2); \
                XB_F16_PARTIAL_WRITE8(_p1 + 128, c3); \
            } \
        } \
        return; \
    } \
    const float sv    = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f; \
    const float sv_my = (n0 + my_col < N) ? (float)Svh[n0 + my_col] : 0.0f; \
    const int colx0   = col_off + n0; \
    const int colx    = colx0 + lane; \
    const int colx_my = colx0 + my_col; \
    const bool ok_col    = (n0 + lane < N) && (n0 + lane < n_out) && (colx < ldc); \
    const bool ok_col_my = (n0 + my_col < N) && (n0 + my_col < n_out) && (colx_my < ldc); \
    const int pair_n0 = (wg_x * 128) + (sn * 32); \
    const bool fast_h128_base = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                                ((N & 31) == 0) && \
                                (pair_n0 + 32 <= n_out) && (col_off + pair_n0 + 32 <= ldc); \
    const bool fast_dir_base  = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                                (n0 + 16 <= N) && (n0 + 16 <= n_out) && (colx0 + 16 <= ldc); \
    const float k_h128 = w_scale * XB_INV_SQRT128_F32; \
    if (apply_out_h128 != 0) { \
        XB_F16_EPI_CHUNK_H128(c0,  0, slm_f, slm_h); \
        XB_F16_EPI_CHUNK_H128(c1,  8, slm_f, slm_h); \
        XB_F16_EPI_CHUNK_H128(c2, 16, slm_f, slm_h); \
        XB_F16_EPI_CHUNK_H128(c3, 24, slm_f, slm_h); \
    } else { \
        XB_F16_EPI_CHUNK_DIRECT(c0,  0); \
        XB_F16_EPI_CHUNK_DIRECT(c1,  8); \
        XB_F16_EPI_CHUNK_DIRECT(c2, 16); \
        XB_F16_EPI_CHUNK_DIRECT(c3, 24); \
    } \
}

// Exact FP32 Split-K reduction + fused H_128_out + svh + optional residual BF16 epilogue.
// Grid: (ceil(N / 128), ceil(M / 16), 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_batch_xmx_f16_splitk_epilogue(
    __global const float  *__restrict Partial_f32,
    __global const half   *__restrict Svh,
    __global const ushort *__restrict Res_bf16,
    __global ushort       *__restrict Y,
    const int M,
    const int N,
    const int ldc,
    const int col_off,
    const int n_out,
    const float w_scale,
    const int apply_out_h128,
    const int has_residual,
    const int k_splits
) {
    __local float slm_f[8][8][16];
    __local float slm_h[8][8][16];
    const int sg_n   = (int)get_sub_group_id();
    const int sg_k   = 0;
    const int lane   = (int)get_sub_group_local_id();
    const int my_col = (lane >> 1) | ((lane & 1) << 3);
    const int sn     = sg_n >> 1;
    const int odd_n  = sg_n & 1;
    const int wg_x   = (int)get_group_id(0);
    const int wg_y   = (int)get_group_id(1);
    const int m0     = wg_y * 16;
    const int n_tile = wg_x * 8 + sg_n;
    const int n0     = n_tile << 4;
    const bool live_m = (m0 < M);
    const bool live_n = (n0 < N);
    const bool has_m1 = (m0 + 8 < M);
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f);
    if (live_m && live_n) {
        const int n_tiles_n = N >> 4;
        const long tbase = ((long)wg_y * (long)n_tiles_n + (long)n_tile) * (long)k_splits;
        __global const float *p = Partial_f32 + (tbase << 8);
        if (has_m1) {
            for (int s = 0; s < k_splits; ++s, p += 256) {
                f0 += XB_F16_PARTIAL_READ8(p);
                f1 += XB_F16_PARTIAL_READ8(p + 128);
            }
        } else {
            for (int s = 0; s < k_splits; ++s, p += 256) {
                f0 += XB_F16_PARTIAL_READ8(p);
            }
        }
    }
    const float sv    = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f;
    const float sv_my = (n0 + my_col < N) ? (float)Svh[n0 + my_col] : 0.0f;
    const int colx0   = col_off + n0;
    const int colx    = colx0 + lane;
    const int colx_my = colx0 + my_col;
    const bool ok_col    = (n0 + lane < N) && (n0 + lane < n_out) && (colx < ldc);
    const bool ok_col_my = (n0 + my_col < N) && (n0 + my_col < n_out) && (colx_my < ldc);
    const int pair_n0 = (wg_x * 128) + (sn * 32);
    const bool fast_h128_base = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) &&
                                ((N & 31) == 0) &&
                                (pair_n0 + 32 <= n_out) && (col_off + pair_n0 + 32 <= ldc);
    const bool fast_dir_base  = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) &&
                                (n0 + 16 <= N) && (n0 + 16 <= n_out) && (colx0 + 16 <= ldc);
    const float k_h128 = w_scale * XB_INV_SQRT128_F32;
    if (apply_out_h128 != 0) {
        XB_F16_EPI_CHUNK_H128(f0, 0, slm_f, slm_h);
        XB_F16_EPI_CHUNK_H128(f1, 8, slm_f, slm_h);
    } else {
        XB_F16_EPI_CHUNK_DIRECT(f0, 0);
        if (has_m1) XB_F16_EPI_CHUNK_DIRECT(f1, 8);
    }
}

// Exact-FP16 M in [2..16] (TILE_M = 16)
XB_DEFINE_F16_KERNEL_M16(xefitq_v4_batch_xmx_f16_m16_k4,         0)
XB_DEFINE_F16_KERNEL_M16(xefitq_v4_batch_xmx_f16_m16_k5,         1)
XB_DEFINE_F16_KERNEL_M16(xefitq_v4_batch_xmx_f16_m16_k5p5,       2)
XB_DEFINE_F16_KERNEL_M16(xefitq_v4_batch_xmx_f16_m16_k6,         3)
XB_DEFINE_F16_KERNEL_M16(xefitq_v4_batch_xmx_f16_m16_even_gt48,  4)
XB_DEFINE_F16_KERNEL_M16(xefitq_v4_batch_xmx_f16_m16_generic,    5)

// Exact-FP16 M in [17..32] (TILE_M = 32)
XB_DEFINE_F16_KERNEL_M32(xefitq_v4_batch_xmx_f16_m32_k4,         0)
XB_DEFINE_F16_KERNEL_M32(xefitq_v4_batch_xmx_f16_m32_k5,         1)
XB_DEFINE_F16_KERNEL_M32(xefitq_v4_batch_xmx_f16_m32_k5p5,       2)
XB_DEFINE_F16_KERNEL_M32(xefitq_v4_batch_xmx_f16_m32_k6,         3)
XB_DEFINE_F16_KERNEL_M32(xefitq_v4_batch_xmx_f16_m32_even_gt48,  4)
XB_DEFINE_F16_KERNEL_M32(xefitq_v4_batch_xmx_f16_m32_generic,    5)
// ===========================================================================

#ifndef XB_H2_USE_FOLD3
#define XB_H2_USE_FOLD3 0
#endif
#define XB_H2_FOLD3_C_F16_BITS 0x13D9u
#define XB_H2_FOLD3_D_F16_BITS 0xBDE1u
#define XB_H2_FOLD3_ALPHA_F16  6.692605529f

inline uint xb_h2_pair_f16(const ushort s0, const ushort s1) {
#if XB_H2_USE_FOLD3
    const uint b0 = xb_bsum_b16_6400(s0);
    const uint b1 = xb_bsum_b16_6400(s1);
    const half2 ch = (half2)(as_half((ushort)XB_H2_FOLD3_C_F16_BITS), as_half((ushort)XB_H2_FOLD3_C_F16_BITS));
    const half2 dh = (half2)(as_half((ushort)XB_H2_FOLD3_D_F16_BITS), as_half((ushort)XB_H2_FOLD3_D_F16_BITS));
    const half2 u  = fma(as_half2(b0 | (b1 << 16)), ch, dh);
    return as_uint(fma(u, u * u, u));
#else
    return xb_pair_f16_cubic02(s0, s1);
#endif
}

inline float xb_h2_h8_row(const float s0, const float s1, const float s2, const float s3,
                          const float s4, const float s5, const float s6, const float s7,
                          const int sg_n) {
    const float a0 = s0 + ((sg_n & 1) ? -s1 : s1);
    const float a1 = s2 + ((sg_n & 1) ? -s3 : s3);
    const float a2 = s4 + ((sg_n & 1) ? -s5 : s5);
    const float a3 = s6 + ((sg_n & 1) ? -s7 : s7);
    const float b0 = a0 + ((sg_n & 2) ? -a1 : a1);
    const float b1 = a2 + ((sg_n & 2) ? -a3 : a3);
    return b0 + ((sg_n & 4) ? -b1 : b1);
}

// Constant-shift FP16 VNNI unpackers for ALL canonical Muse + Qwen4 even rungs [56..96]
inline int8 xb_h2_unpack_k3p5_f16(const uint r0, const uint r1, const uint r2,
                                  const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = xb_shfl_prev_u32(v1 >> 8, lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16), m1 = (v0 << 16) | (v1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 13), (ushort)(m0 >>  9)), xb_h2_pair_f16((ushort)(v0 >>  1), (ushort)(m1 >> 13)),
        xb_h2_pair_f16((ushort)(m0 >>  6), (ushort)(m0 >>  2)), xb_h2_pair_f16((ushort)(m1 >> 10), (ushort)(m1 >>  6)),
        xb_h2_pair_f16((ushort)(v0 >> 15), (ushort)(v0 >> 11)), xb_h2_pair_f16((ushort)(m1 >>  3), (ushort)(v1 >> 15)),
        xb_h2_pair_f16((ushort)(v0 >>  8), (ushort)(v0 >>  4)), xb_h2_pair_f16((ushort)(v1 >> 12), (ushort)(v1 >>  8)), lane);
}

inline int8 xb_h2_unpack_k3p625_f16(const uint r0, const uint r1, const uint r2,
                                    const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = xb_shfl_prev_u32(d1 >> 6, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16), m1 = (d0 << 16) | (d1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 13), (ushort)(m0 >>  9)), xb_h2_pair_f16((ushort)(d0),       (ushort)(m1 >> 12)),
        xb_h2_pair_f16((ushort)(m0 >>  6), (ushort)(m0 >>  2)), xb_h2_pair_f16((ushort)(m1 >>  9), (ushort)(m1 >>  5)),
        xb_h2_pair_f16((ushort)(d0 >> 14), (ushort)(d0 >> 11)), xb_h2_pair_f16((ushort)(m1 >>  1), (ushort)(d1 >> 14)),
        xb_h2_pair_f16((ushort)(d0 >>  7), (ushort)(d0 >>  3)), xb_h2_pair_f16((ushort)(d1 >> 10), (ushort)(d1 >>  6)), lane);
}

inline int8 xb_h2_unpack_k3p75_f16(const uint r0, const uint r1, const uint r2,
                                   const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = xb_shfl_prev_u32(v1 >> 4, lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16), m1 = (v0 << 16) | (v1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 13), (ushort)(m0 >>  9)), xb_h2_pair_f16((ushort)(m1 >> 15), (ushort)(m1 >> 11)),
        xb_h2_pair_f16((ushort)(m0 >>  5), (ushort)(m0 >>  1)), xb_h2_pair_f16((ushort)(m1 >>  7), (ushort)(m1 >>  3)),
        xb_h2_pair_f16((ushort)(v0 >> 14), (ushort)(v0 >> 10)), xb_h2_pair_f16((ushort)(m1),       (ushort)(v1 >> 12)),
        xb_h2_pair_f16((ushort)(v0 >>  6), (ushort)(v0 >>  2)), xb_h2_pair_f16((ushort)(v1 >>  8), (ushort)(v1 >>  4)), lane);
}

inline int8 xb_h2_unpack_k3p875_f16(const uint r0, const uint r1, const uint r2,
                                    const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint prev16 = xb_shfl_prev_u32(d1 >> 2, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16), m1 = (d0 << 16) | (d1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 13), (ushort)(m0 >>  9)), xb_h2_pair_f16((ushort)(m1 >> 14), (ushort)(m1 >> 10)),
        xb_h2_pair_f16((ushort)(m0 >>  5), (ushort)(m0 >>  1)), xb_h2_pair_f16((ushort)(m1 >>  6), (ushort)(m1 >>  2)),
        xb_h2_pair_f16((ushort)(d0 >> 13), (ushort)(d0 >>  9)), xb_h2_pair_f16((ushort)(d1 >> 14), (ushort)(d1 >> 10)),
        xb_h2_pair_f16((ushort)(d0 >>  5), (ushort)(d0 >>  1)), xb_h2_pair_f16((ushort)(d1 >>  6), (ushort)(d1 >>  2)), lane);
}

inline int8 xb_h2_unpack_k4_f16(const uint2 w01, const int lane) {
    const uint w0 = xb_load_be16(w01.x), w1 = xb_load_be16(w01.y);
    const uint prev = xb_shfl_prev_u32(w1, lane);
    const uint m0 = (prev << 16) | (w0 >> 16), m1 = (w0 << 16) | (w1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  8)), xb_h2_pair_f16((ushort)(m1 >> 12), (ushort)(m1 >>  8)),
        xb_h2_pair_f16((ushort)(m0 >>  4), (ushort)(m0)),       xb_h2_pair_f16((ushort)(m1 >>  4), (ushort)(m1)),
        xb_h2_pair_f16((ushort)(w0 >> 12), (ushort)(w0 >>  8)), xb_h2_pair_f16((ushort)(w1 >> 12), (ushort)(w1 >>  8)),
        xb_h2_pair_f16((ushort)(w0 >>  4), (ushort)(w0)),       xb_h2_pair_f16((ushort)(w1 >>  4), (ushort)(w1)), lane);
}

inline int8 xb_h2_unpack_k4p125_f16(const uint r0, const uint r1, const uint r2,
                                    const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = a2 << boff;
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 14, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16), m1 = (d0 << 16) | (d1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  8)), xb_h2_pair_f16((ushort)(m1 >> 11), (ushort)(m1 >>  7)),
        xb_h2_pair_f16((ushort)(m0 >>  4), (ushort)(m0)),       xb_h2_pair_f16((ushort)(m1 >>  3), (ushort)(d1 >> 15)),
        xb_h2_pair_f16((ushort)(d0 >> 12), (ushort)(d0 >>  8)), xb_h2_pair_f16((ushort)(d1 >> 11), (ushort)(d1 >>  7)),
        xb_h2_pair_f16((ushort)(d0 >>  4), (ushort)(m1 >> 15)), xb_h2_pair_f16((ushort)(d1 >>  3), (ushort)(m2 >> 14)), lane);
}

inline int8 xb_h2_unpack_k4p25_f16(const uint r0, const uint r1, const uint r2,
                                   const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = a2 << boff;
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 12, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16), m1 = (d0 << 16) | (d1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  8)), xb_h2_pair_f16((ushort)(m1 >> 10), (ushort)(m1 >>  6)),
        xb_h2_pair_f16((ushort)(m0 >>  4), (ushort)(d0 >> 15)), xb_h2_pair_f16((ushort)(m1 >>  2), (ushort)(d1 >> 13)),
        xb_h2_pair_f16((ushort)(d0 >> 11), (ushort)(d0 >>  7)), xb_h2_pair_f16((ushort)(d1 >>  9), (ushort)(d1 >>  5)),
        xb_h2_pair_f16((ushort)(d0 >>  3), (ushort)(m1 >> 14)), xb_h2_pair_f16((ushort)(d1 >>  1), (ushort)(m2 >> 12)), lane);
}

inline int8 xb_h2_unpack_k4p375_f16(const uint r0, const uint r1, const uint r2, const uint r3,
                                    const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2), a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 10, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16), m1 = (d0 << 16) | (d1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  8)), xb_h2_pair_f16((ushort)(m1 >>  9), (ushort)(m1 >>  5)),
        xb_h2_pair_f16((ushort)(m0 >>  3), (ushort)(d0 >> 15)), xb_h2_pair_f16((ushort)(m1),       (ushort)(d1 >> 12)),
        xb_h2_pair_f16((ushort)(d0 >> 11), (ushort)(d0 >>  6)), xb_h2_pair_f16((ushort)(d1 >>  8), (ushort)(d1 >>  3)),
        xb_h2_pair_f16((ushort)(d0 >>  2), (ushort)(m1 >> 13)), xb_h2_pair_f16((ushort)(m2 >> 15), (ushort)(m2 >> 10)), lane);
}

inline int8 xb_h2_unpack_k4p5_f16(const uint r0, const uint r1, const uint r2,
                                  const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2);
    const uint v0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint v1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint v2 = a2 << boff;
    const uint m2 = (v1 << 16) | (v2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 8, lane);
    const uint m0 = (prev16 << 16) | (v0 >> 16), m1 = (v0 << 16) | (v1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  7)), xb_h2_pair_f16((ushort)(m1 >>  8), (ushort)(m1 >>  3)),
        xb_h2_pair_f16((ushort)(m0 >>  3), (ushort)(v0 >> 14)), xb_h2_pair_f16((ushort)(v1 >> 15), (ushort)(v1 >> 10)),
        xb_h2_pair_f16((ushort)(v0 >> 10), (ushort)(v0 >>  5)), xb_h2_pair_f16((ushort)(v1 >>  6), (ushort)(v1 >>  1)),
        xb_h2_pair_f16((ushort)(v0 >>  1), (ushort)(m1 >> 12)), xb_h2_pair_f16((ushort)(m2 >> 13), (ushort)(m2 >>  8)), lane);
}

inline int8 xb_h2_unpack_k4p625_f16(const uint r0, const uint r1, const uint r2, const uint r3,
                                    const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2), a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 6, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16), m1 = (d0 << 16) | (d1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  7)), xb_h2_pair_f16((ushort)(m1 >>  7), (ushort)(m1 >>  2)),
        xb_h2_pair_f16((ushort)(m0 >>  3), (ushort)(d0 >> 14)), xb_h2_pair_f16((ushort)(d1 >> 14), (ushort)(d1 >>  9)),
        xb_h2_pair_f16((ushort)(d0 >>  9), (ushort)(d0 >>  5)), xb_h2_pair_f16((ushort)(d1 >>  4), (ushort)(d1)),
        xb_h2_pair_f16((ushort)(d0),       (ushort)(m1 >> 11)), xb_h2_pair_f16((ushort)(m2 >> 11), (ushort)(m2 >>  6)), lane);
}

inline int8 xb_h2_unpack_k4p75_f16(const uint r0, const uint r1, const uint r2, const uint r3,
                                   const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2), a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 4, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16), m1 = (d0 << 16) | (d1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  7)), xb_h2_pair_f16((ushort)(m1 >>  6), (ushort)(m1 >>  1)),
        xb_h2_pair_f16((ushort)(m0 >>  2), (ushort)(d0 >> 13)), xb_h2_pair_f16((ushort)(d1 >> 12), (ushort)(d1 >>  7)),
        xb_h2_pair_f16((ushort)(d0 >>  9), (ushort)(d0 >>  4)), xb_h2_pair_f16((ushort)(d1 >>  3), (ushort)(m2 >> 14)),
        xb_h2_pair_f16((ushort)(m1 >> 15), (ushort)(m1 >> 10)), xb_h2_pair_f16((ushort)(m2 >>  9), (ushort)(m2 >>  4)), lane);
}

inline int8 xb_h2_unpack_k4p875_f16(const uint r0, const uint r1, const uint r2, const uint r3,
                                    const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2), a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(m2 >> 2, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16), m1 = (d0 << 16) | (d1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 12), (ushort)(m0 >>  7)), xb_h2_pair_f16((ushort)(m1 >>  5), (ushort)(m1)),
        xb_h2_pair_f16((ushort)(m0 >>  2), (ushort)(d0 >> 13)), xb_h2_pair_f16((ushort)(d1 >> 11), (ushort)(d1 >>  6)),
        xb_h2_pair_f16((ushort)(d0 >>  8), (ushort)(d0 >>  3)), xb_h2_pair_f16((ushort)(d1 >>  1), (ushort)(m2 >> 12)),
        xb_h2_pair_f16((ushort)(m1 >> 14), (ushort)(m1 >>  9)), xb_h2_pair_f16((ushort)(m2 >>  7), (ushort)(m2 >>  2)), lane);
}

inline int8 xb_h2_unpack_k5_f16(const uint w0, const uint w1, const uint w2, const int lane) {
    const int odd = lane & 1;
    const uint u0 = (odd != 0) ? (w0 >> 16)     : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu) : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)     : (w1 & 0xFFFFu);
    const uint u3 = (odd != 0) ? (w2 & 0xFFFFu) : (w1 >> 16);
    const uint u4 = (odd != 0) ? (w2 >> 16)     : (w2 & 0xFFFFu);
    const uint up = xb_shfl_prev_u32(u4, lane);
    const uint m0 = (up << 16) | u0, v0 = (u0 << 16) | u1, m1 = (u1 << 16) | u2, v1 = (u2 << 16) | u3, m2 = (u3 << 16) | u4;
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 11), (ushort)(m0 >>  6)), xb_h2_pair_f16((ushort)(m1 >>  3), (ushort)(v1 >> 14)),
        xb_h2_pair_f16((ushort)(m0 >>  1), (ushort)(v0 >> 12)), xb_h2_pair_f16((ushort)(v1 >>  9), (ushort)(v1 >>  4)),
        xb_h2_pair_f16((ushort)(v0 >>  7), (ushort)(v0 >>  2)), xb_h2_pair_f16((ushort)(m2 >> 15), (ushort)(m2 >> 10)),
        xb_h2_pair_f16((ushort)(m1 >> 13), (ushort)(m1 >>  8)), xb_h2_pair_f16((ushort)(m2 >>  5), (ushort)(m2)), lane);
}

inline int8 xb_h2_unpack_k5p5_f16(const uint r0, const uint r1, const uint r2, const uint r3,
                                  const uint boff, const uint rsh, const uint nz, const int lane) {
    const uint a0 = xb_load_be16(r0), a1 = xb_load_be16(r1), a2 = xb_load_be16(r2), a3 = xb_load_be16(r3);
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz);
    const uint d2 = (a2 << boff) | ((a3 >> rsh) & nz);
    const uint m2 = (d1 << 16) | (d2 >> 16);
    const uint prev16 = xb_shfl_prev_u32(d2 >> 8, lane);
    const uint m0 = (prev16 << 16) | (d0 >> 16), m1 = (d0 << 16) | (d1 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 11), (ushort)(m0 >>  5)), xb_h2_pair_f16((ushort)(d1 >> 15), (ushort)(d1 >>  9)),
        xb_h2_pair_f16((ushort)(m0),       (ushort)(d0 >> 10)), xb_h2_pair_f16((ushort)(d1 >>  4), (ushort)(m2 >> 14)),
        xb_h2_pair_f16((ushort)(d0 >>  5), (ushort)(m1 >> 15)), xb_h2_pair_f16((ushort)(m2 >>  9), (ushort)(m2 >>  3)),
        xb_h2_pair_f16((ushort)(m1 >> 10), (ushort)(m1 >>  4)), xb_h2_pair_f16((ushort)(d2 >> 14), (ushort)(d2 >>  8)), lane);
}

inline int8 xb_h2_unpack_k6_f16(const uint r0, const uint r1, const uint r2, const int lane) {
    const uint w0 = xb_load_be16(r0), w1 = xb_load_be16(r1), w2 = xb_load_be16(r2);
    const uint prev = xb_shfl_prev_u32(w2, lane);
    const uint m0 = (prev << 16) | (w0 >> 16), m1 = (w0 << 16) | (w1 >> 16), m2 = (w1 << 16) | (w2 >> 16);
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16((ushort)(m0 >> 10), (ushort)(m0 >>  4)), xb_h2_pair_f16((ushort)(w1 >> 10), (ushort)(w1 >>  4)),
        xb_h2_pair_f16((ushort)(w0 >> 14), (ushort)(w0 >>  8)), xb_h2_pair_f16((ushort)(m2 >> 14), (ushort)(m2 >>  8)),
        xb_h2_pair_f16((ushort)(w0 >>  2), (ushort)(m1 >> 12)), xb_h2_pair_f16((ushort)(m2 >>  2), (ushort)(w2 >> 12)),
        xb_h2_pair_f16((ushort)(m1 >>  6), (ushort)(w1 >> 16)), xb_h2_pair_f16((ushort)(w2 >>  6), (ushort)(w2)), lane);
}

inline int8 xb_h2_unpack_even_gt48_f16(
    __global const uint *__restrict tw,
    const uint u0_i, const uint u1_i, const uint u2_i, const uint u3_i,
    const uint boff, const uint rsh, const uint nz_mask,
    const uint gt64, const uint gt80, const uint need4, const uint tsh,
    const uint sh_p0, const uint sh_p1, const uint sh_p2, const uint sh_p3, const uint hi_m,
    const int lane
) {
    const uint a0 = xb_load_be16(tw[u0_i]), a1 = xb_load_be16(tw[u1_i]), a2 = xb_load_be16(tw[u2_i]);
    const uint a3 = (need4 != 0u) ? xb_load_be16(tw[u3_i]) : 0u;
    const uint d0 = (a0 << boff) | ((a1 >> rsh) & nz_mask);
    const uint d1 = (a1 << boff) | ((a2 >> rsh) & nz_mask);
    const uint d2 = (gt64 != 0u) ? ((a2 << boff) | ((a3 >> rsh) & nz_mask)) : 0u;
    const ulong tpair = (gt64 != 0u) ? (((ulong)d1 << 32) | (ulong)d2) : (((ulong)d0 << 32) | (ulong)d1);
    const uint prev16 = xb_shfl_prev_u32((uint)(tpair >> tsh) & 0xFFFFu, lane);
    const ulong hi64 = ((ulong)prev16 << 48) | ((ulong)d0 << 16) | (ulong)(d1 >> 16);
    const ulong lo64 = (gt80 != 0u) ? (((ulong)d1 << 32) | (ulong)d2)
                                    : (((ulong)d0 << 48) | ((ulong)d1 << 16) | (ulong)(d2 >> 16));
    const ushort s0  = (ushort)(hi64 >> ((sh_p0 >>  0) & 0x3Fu)), s1  = (ushort)(hi64 >> ((sh_p0 >>  8) & 0x3Fu));
    const ushort s2  = (ushort)(hi64 >> ((sh_p0 >> 16) & 0x3Fu)), s3  = (ushort)(hi64 >> ((sh_p0 >> 24) & 0x3Fu));
    const ushort s4  = (ushort)(hi64 >> ((sh_p1 >>  0) & 0x3Fu)), s5  = (ushort)(hi64 >> ((sh_p1 >>  8) & 0x3Fu));
    const ushort s6  = (ushort)(hi64 >> ((sh_p1 >> 16) & 0x3Fu)), s7  = (ushort)(hi64 >> ((sh_p1 >> 24) & 0x3Fu));
    const ushort s8  = (ushort)((((hi_m >>  8u) & 1u) ? hi64 : lo64) >> ((sh_p2 >>  0) & 0x3Fu));
    const ushort s9  = (ushort)((((hi_m >>  9u) & 1u) ? hi64 : lo64) >> ((sh_p2 >>  8) & 0x3Fu));
    const ushort s10 = (ushort)((((hi_m >> 10u) & 1u) ? hi64 : lo64) >> ((sh_p2 >> 16) & 0x3Fu));
    const ushort s11 = (ushort)((((hi_m >> 11u) & 1u) ? hi64 : lo64) >> ((sh_p2 >> 24) & 0x3Fu));
    const ushort s12 = (ushort)((((hi_m >> 12u) & 1u) ? hi64 : lo64) >> ((sh_p3 >>  0) & 0x3Fu));
    const ushort s13 = (ushort)((((hi_m >> 13u) & 1u) ? hi64 : lo64) >> ((sh_p3 >>  8) & 0x3Fu));
    const ushort s14 = (ushort)((((hi_m >> 14u) & 1u) ? hi64 : lo64) >> ((sh_p3 >> 16) & 0x3Fu));
    const ushort s15 = (ushort)((((hi_m >> 15u) & 1u) ? hi64 : lo64) >> ((sh_p3 >> 24) & 0x3Fu));
    return xb_pairs_to_vnni_f16_col(
        xb_h2_pair_f16(s0,  s1),  xb_h2_pair_f16(s8,  s9),  xb_h2_pair_f16(s2,  s3),  xb_h2_pair_f16(s10, s11),
        xb_h2_pair_f16(s4,  s5),  xb_h2_pair_f16(s12, s13), xb_h2_pair_f16(s6,  s7),  xb_h2_pair_f16(s14, s15), lane);
}

#define XB_H2_F16_PIPE_3W(FN) \
    do { \
        if (kt_beg < kt_end) { \
            uint2 _c01 = vload2(0, _tw_cur + _u0); uint _c2 = _tw_cur[_u2]; \
            if (has_m1) { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A2 \
                    uint2 _n01 = _c01; uint _n2 = _c2; \
                    if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur + _u0); _n2 = _tw_cur[_u2]; } \
                    const int8 _b = FN(_c01.x, _c01.y, _c2, _boff, _rsh, _nz, lane); \
                    XB_F16_M16_DPAS_2(_b) \
                    _c01 = _n01; _c2 = _n2; \
                } \
            } else { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A1 \
                    uint2 _n01 = _c01; uint _n2 = _c2; \
                    if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur + _u0); _n2 = _tw_cur[_u2]; } \
                    const int8 _b = FN(_c01.x, _c01.y, _c2, _boff, _rsh, _nz, lane); \
                    XB_F16_M16_DPAS_1(_b) \
                    _c01 = _n01; _c2 = _n2; \
                } \
            } \
        } \
    } while (0)

#define XB_H2_F16_PIPE_4W(FN) \
    do { \
        if (kt_beg < kt_end) { \
            uint2 _c01 = vload2(0, _tw_cur + _u0); uint _c2 = _tw_cur[_u2]; uint _c3 = _tw_cur[_u3]; \
            if (has_m1) { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A2 \
                    uint2 _n01 = _c01; uint _n2 = _c2, _n3 = _c3; \
                    if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur + _u0); _n2 = _tw_cur[_u2]; _n3 = _tw_cur[_u3]; } \
                    const int8 _b = FN(_c01.x, _c01.y, _c2, _c3, _boff, _rsh, _nz, lane); \
                    XB_F16_M16_DPAS_2(_b) \
                    _c01 = _n01; _c2 = _n2; _c3 = _n3; \
                } \
            } else { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A1 \
                    uint2 _n01 = _c01; uint _n2 = _c2, _n3 = _c3; \
                    if (kt + XB_KS < kt_end) { _tw_cur += _step_words; _n01 = vload2(0, _tw_cur + _u0); _n2 = _tw_cur[_u2]; _n3 = _tw_cur[_u3]; } \
                    const int8 _b = FN(_c01.x, _c01.y, _c2, _c3, _boff, _rsh, _nz, lane); \
                    XB_F16_M16_DPAS_1(_b) \
                    _c01 = _n01; _c2 = _n2; _c3 = _n3; \
                } \
            } \
        } \
    } while (0)

#define XB_H2_F16_MIXED_EVEN_KLOOP \
    do { \
        const uint _n16 = (uint)n16; \
        const uint _n32 = _n16 >> 1; \
        const uint _m16 = (uint)frac_mask16 & 0xFFFFu; \
        const uint _sb  = (uint)lane * _n16; \
        const uint _u0  = _sb >> 5; \
        const uint _u1  = min(_u0 + 1u, _n32 - 1u); \
        const uint _u2  = min(_u0 + 2u, _n32 - 1u); \
        const uint _u3  = min(_u0 + 3u, _n32 - 1u); \
        const uint _boff = _sb & 31u; \
        const uint _rsh  = (32u - _boff) & 31u; \
        const uint _nz   = (uint)(-(int)(_boff != 0u)); \
        const long _step_words = (long)n_tiles_n * (long)_n32 * (long)XB_KS; \
        __global const uint *_tw_cur = trel + ((long)kt_beg * (long)n_tiles_n + (long)n_tile) * (long)_n32; \
        if (_n16 == 80u && _m16 == 0u) { \
            const int _p5 = (lane >> 1) * 5 + ((lane & 1) << 1); \
            XB_F16_PIPE_3W_FIXED_M16(xb_h2_unpack_k5_f16, 40, _p5); \
        } else if (_n16 == 96u && _m16 == 0u) { \
            XB_F16_PIPE_3W_FIXED_M16(xb_h2_unpack_k6_f16, 48, lane * 3); \
        } else if (_n16 == 64u && _m16 == 0u) { \
            XB_F16_PIPE_2W_M16(xb_h2_unpack_k4_f16); \
        } else if (_n16 == 56u && _m16 == 0xAAAAu) { \
            XB_H2_F16_PIPE_3W(xb_h2_unpack_k3p5_f16); \
        } else if (_n16 == 58u && _m16 == 0xDADAu) { \
            XB_H2_F16_PIPE_3W(xb_h2_unpack_k3p625_f16); \
        } else if (_n16 == 60u && _m16 == 0xEEEEu) { \
            XB_H2_F16_PIPE_3W(xb_h2_unpack_k3p75_f16); \
        } else if (_n16 == 62u && _m16 == 0xFEFEu) { \
            XB_H2_F16_PIPE_3W(xb_h2_unpack_k3p875_f16); \
        } else if (_n16 == 66u && _m16 == 0x8080u) { \
            XB_H2_F16_PIPE_3W(xb_h2_unpack_k4p125_f16); \
        } else if (_n16 == 68u && _m16 == 0x8888u) { \
            XB_H2_F16_PIPE_3W(xb_h2_unpack_k4p25_f16); \
        } else if (_n16 == 70u && _m16 == 0xA4A4u) { \
            XB_H2_F16_PIPE_4W(xb_h2_unpack_k4p375_f16); \
        } else if (_n16 == 72u && _m16 == 0xAAAAu) { \
            XB_H2_F16_PIPE_3W(xb_h2_unpack_k4p5_f16); \
        } else if (_n16 == 74u && _m16 == 0xDADAu) { \
            XB_H2_F16_PIPE_4W(xb_h2_unpack_k4p625_f16); \
        } else if (_n16 == 76u && _m16 == 0xEEEEu) { \
            XB_H2_F16_PIPE_4W(xb_h2_unpack_k4p75_f16); \
        } else if (_n16 == 78u && _m16 == 0xFEFEu) { \
            XB_H2_F16_PIPE_4W(xb_h2_unpack_k4p875_f16); \
        } else if (_n16 == 88u && _m16 == 0xAAAAu) { \
            XB_H2_F16_PIPE_4W(xb_h2_unpack_k5p5_f16); \
        } else { \
            const uint _ka    = _n16 >> 4; \
            const uint _gt64  = (_n16 > 64u) ? 1u : 0u; \
            const uint _gt80  = (_n16 > 80u) ? 1u : 0u; \
            const uint _need4 = (_n16 > 68u && _n16 != 72u && _n16 != 80u && _n16 != 96u) ? 1u : 0u; \
            const uint _tsh   = _gt64 ? (96u - _n16) : (64u - _n16); \
            uint _sh_p0 = 0u, _sh_p1 = 0u, _sh_p2 = 0u, _sh_p3 = 0u, _hi_m = 0u; \
            { \
                uint _pos = 0u; \
                const uint _lb = _gt80 ? 96u : 80u; \
                for (uint _j = 0u; _j < 16u; ++_j) { \
                    _pos += _ka + ((_m16 >> _j) & 1u); \
                    const uint _s = (_pos <= 48u) ? (48u - _pos) : (_lb - _pos); \
                    if (_pos <= 48u) _hi_m |= (1u << _j); \
                    const uint _o = (_j & 3u) << 3; \
                    if (_j < 4u)       _sh_p0 |= (_s << _o); \
                    else if (_j < 8u)  _sh_p1 |= (_s << _o); \
                    else if (_j < 12u) _sh_p2 |= (_s << _o); \
                    else               _sh_p3 |= (_s << _o); \
                } \
            } \
            if (has_m1) { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A2 \
                    const int8 _b = xb_h2_unpack_even_gt48_f16(_tw_cur, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, \
                                                               _gt64, _gt80, _need4, _tsh, _sh_p0, _sh_p1, _sh_p2, _sh_p3, _hi_m, lane); \
                    _tw_cur += _step_words; \
                    XB_F16_M16_DPAS_2(_b) \
                } \
            } else { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int kt = kt_beg; kt < kt_end; kt += XB_KS) { \
                    XB_F16_M16_READ_A1 \
                    const int8 _b = xb_h2_unpack_even_gt48_f16(_tw_cur, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, \
                                                               _gt64, _gt80, _need4, _tsh, _sh_p0, _sh_p1, _sh_p2, _sh_p3, _hi_m, lane); \
                    _tw_cur += _step_words; \
                    XB_F16_M16_DPAS_1(_b) \
                } \
            } \
        } \
    } while (0)

// Exact 0-ULP 3-Barrier Epilogue (vs 10-barrier baseline) with in-register xb_rotl4_lane
// and exact H_2 -> fwht16 -> H_4 butterfly matching XB_F16_EPI_CHUNK_H128 bit-for-bit.
#define XB_H2_2BARRIER_EPI_F16 \
    do { \
        if (sg_k != 0) { \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) { \
                slm_k[sg_k - 1][sg_n][_e][lane] = c0[_e]; \
                if (has_m1) slm_k[sg_k - 1][sg_n][8 + _e][lane] = c1[_e]; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (sg_k == 0 && live_m) { \
            _Pragma("unroll") \
            for (int _ks = 0; _ks < (XB_KS - 1); ++_ks) { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    c0[_e] += slm_k[_ks][sg_n][_e][lane]; \
                    if (has_m1) c1[_e] += slm_k[_ks][sg_n][8 + _e][lane]; \
                } \
            } \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) { \
                const float _v0 = as_float(xb_rotl4_lane(as_uint(c0[_e]), lane)); \
                c0[_e] = _v0; \
                if (apply_out_h128 != 0) slm_k[0][sg_n][_e][lane] = _v0; \
                if (has_m1) { \
                    const float _v1 = as_float(xb_rotl4_lane(as_uint(c1[_e]), lane)); \
                    c1[_e] = _v1; \
                    if (apply_out_h128 != 0) slm_k[0][sg_n][8 + _e][lane] = _v1; \
                } \
            } \
        } \
        if (apply_out_h128 != 0) { \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (sg_k == 0 && live_m) { \
                const int _sn = sg_n >> 1, _odd_n = sg_n & 1; \
                const int _p0 = _sn << 1, _p1 = _p0 + 1; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const float _fa = slm_k[0][_p0][_e][lane]; \
                    const float _fb = slm_k[0][_p1][_e][lane]; \
                    slm_k[1][sg_n][_e][lane] = xb_fwht16_lane((_odd_n == 0) ? (_fa + _fb) : (_fa - _fb), lane); \
                    if (has_m1) { \
                        const float _fa1 = slm_k[0][_p0][8 + _e][lane]; \
                        const float _fb1 = slm_k[0][_p1][8 + _e][lane]; \
                        slm_k[1][sg_n][8 + _e][lane] = xb_fwht16_lane((_odd_n == 0) ? (_fa1 + _fb1) : (_fa1 - _fb1), lane); \
                    } \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
        if (sg_k == 0 && live_m && live_n) { \
            const int _sn = sg_n >> 1, _odd_n = sg_n & 1; \
            const float _alpha = (XB_H2_USE_FOLD3 != 0) ? XB_H2_FOLD3_ALPHA_F16 : 1.0f; \
            const float _sv  = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f; \
            const float _sc  = ((apply_out_h128 != 0) ? (w_scale * _alpha * XB_INV_SQRT128_F32) \
                                                      : (w_scale * _alpha)) * _sv; \
            const int _colx0 = col_off + n0; \
            const int _colx  = _colx0 + lane; \
            const bool _ok_c = (n0 + lane < n_out) && (_colx < ldc); \
            const bool _fast = (has_residual == 0) && (ldc >= 32) && ((ldc & 3) == 0) && ((_colx0 & 3) == 0) && \
                               (n0 + 16 <= n_out) && (_colx0 + 16 <= ldc); \
            if (_fast && m0 + 8 <= M) { \
                ushort _y0[8]; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const float _h = (apply_out_h128 != 0) \
                        ? xb_h4(slm_k[1][_odd_n + 0][_e][lane], slm_k[1][_odd_n + 2][_e][lane], \
                                slm_k[1][_odd_n + 4][_e][lane], slm_k[1][_odd_n + 6][_e][lane], _sn) \
                        : c0[_e]; \
                    _y0[_e] = xb_f32_to_bf16(_h * _sc); \
                } \
                XB_BLOCK_WRITE8(Y, ldc, M, _colx0, m0, _y0); \
            } else { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _gm = m0 + _e; \
                    if (_gm < M && _ok_c) { \
                        const float _h = (apply_out_h128 != 0) \
                            ? xb_h4(slm_k[1][_odd_n + 0][_e][lane], slm_k[1][_odd_n + 2][_e][lane], \
                                    slm_k[1][_odd_n + 4][_e][lane], slm_k[1][_odd_n + 6][_e][lane], _sn) \
                            : c0[_e]; \
                        const long _off = (long)_gm * ldc + _colx; \
                        const float _r = (has_residual != 0) ? xb_bf16_to_f32(Res_bf16[_off]) : 0.0f; \
                        Y[_off] = xb_f32_to_bf16(_h * _sc + _r); \
                    } \
                } \
            } \
            if (has_m1) { \
                if (_fast && m0 + 16 <= M) { \
                    ushort _y1[8]; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _h = (apply_out_h128 != 0) \
                            ? xb_h4(slm_k[1][_odd_n + 0][8 + _e][lane], slm_k[1][_odd_n + 2][8 + _e][lane], \
                                    slm_k[1][_odd_n + 4][8 + _e][lane], slm_k[1][_odd_n + 6][8 + _e][lane], _sn) \
                            : c1[_e]; \
                        _y1[_e] = xb_f32_to_bf16(_h * _sc); \
                    } \
                    XB_BLOCK_WRITE8(Y, ldc, M, _colx0, m0 + 8, _y1); \
                } else { \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const int _gm = m0 + 8 + _e; \
                        if (_gm < M && _ok_c) { \
                            const float _h = (apply_out_h128 != 0) \
                                ? xb_h4(slm_k[1][_odd_n + 0][8 + _e][lane], slm_k[1][_odd_n + 2][8 + _e][lane], \
                                        slm_k[1][_odd_n + 4][8 + _e][lane], slm_k[1][_odd_n + 6][8 + _e][lane], _sn) \
                                : c1[_e]; \
                            const long _off = (long)_gm * ldc + _colx; \
                            const float _r = (has_residual != 0) ? xb_bf16_to_f32(Res_bf16[_off]) : 0.0f; \
                            Y[_off] = xb_f32_to_bf16(_h * _sc + _r); \
                        } \
                    } \
                } \
            } \
        } \
    } while (0)

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(XB_WG_THREADS, 1, 1)))
__kernel void xefitq_v4_dense_batch_xmx_f16_m16_even_h2(
    __global const ushort *__restrict A_f16,
    __global const uint   *__restrict trel,
    __global const half   *__restrict Svh,
    __global const ushort *__restrict Res_bf16,
    __global ushort       *__restrict Y,
    const int M, const int N, const int K,
    const int ldc, const int col_off, const int n_out,
    const int n16, const uint frac_mask16,
    const float w_scale, const int apply_out_h128, const int has_residual
) {
    __local float slm_k[XB_KS - 1][8][16][16] __attribute__((aligned(64)));
    const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
    const int sg_n = sg & 7, sg_k = sg >> 3;
    const int m0 = (int)get_group_id(1) * 16;
    const int n_tile = (int)get_group_id(0) * 8 + sg_n;
    const int n0 = n_tile << 4;
    const bool live_m = (m0 < M), live_n = (n0 < N), has_m1 = (m0 + 8 < M);
    const int n_tiles_n = N >> 4, kt_beg = sg_k, kt_end = K >> 4;
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
    if (live_m && live_n) { XB_H2_F16_MIXED_EVEN_KLOOP; }
    XB_H2_2BARRIER_EPI_F16;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(XB_WG_THREADS, 1, 1)))
__kernel void xefitq_v4_pair_batch_xmx_f16_m16_even_h2(
    __global const ushort *__restrict A0_f16,
    __global const ushort *__restrict A1_f16,
    __global const uint   *__restrict W0,
    __global const uint   *__restrict W1,
    __global const half   *__restrict Svh0,
    __global const half   *__restrict Svh1,
    __global ushort       *__restrict Y0,
    __global ushort       *__restrict Y1,
    const int M, const int K,
    const int N0, const int n_out0, const int ldc0, const int col_off0, const int n16_0, const uint m16_0, const float ws0,
    const int N1, const int n_out1, const int ldc1, const int col_off1, const int n16_1, const uint m16_1, const float ws1,
    const int apply_out_h128
) {
    __local float slm_k[XB_KS - 1][8][16][16] __attribute__((aligned(64)));
    const int t0 = N0 >> 7, gx = (int)get_group_id(0);
    const int w  = (gx < t0) ? 0 : 1;
    const int lg = w ? (gx - t0) : gx;
    __global const ushort *A_f16 = w ? A1_f16 : A0_f16;
    __global const uint   *trel  = w ? W1     : W0;
    __global const half   *Svh   = w ? Svh1   : Svh0;
    __global ushort       *Y     = w ? Y1     : Y0;
    __global const ushort *Res_bf16 = Y;
    const int N = w ? N1 : N0, n_out = w ? n_out1 : n_out0, ldc = w ? ldc1 : ldc0, col_off = w ? col_off1 : col_off0;
    const int n16 = w ? n16_1 : n16_0;
    const uint frac_mask16 = w ? m16_1 : m16_0;
    const float w_scale = w ? ws1 : ws0;
    const int has_residual = 0;

    const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
    const int sg_n = sg & 7, sg_k = sg >> 3;
    const int m0 = (int)get_group_id(1) * 16;
    const int n_tile = lg * 8 + sg_n, n0 = n_tile << 4;
    const bool live_m = (m0 < M), live_n = (n0 < N), has_m1 = (m0 + 8 < M);
    const int n_tiles_n = N >> 4, kt_beg = sg_k, kt_end = K >> 4;
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
    if (live_m && live_n) { XB_H2_F16_MIXED_EVEN_KLOOP; }
    XB_H2_2BARRIER_EPI_F16;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(XB_WG_THREADS, 1, 1)))
__kernel void xefitq_v4_triple_batch_xmx_f16_m16_even_h2(
    __global const ushort *__restrict A0_f16,
    __global const ushort *__restrict A1_f16,
    __global const ushort *__restrict A2_f16,
    __global const uint   *__restrict W0,
    __global const uint   *__restrict W1,
    __global const uint   *__restrict W2,
    __global const half   *__restrict Svh0,
    __global const half   *__restrict Svh1,
    __global const half   *__restrict Svh2,
    __global ushort       *__restrict Y0,
    __global ushort       *__restrict Y1,
    __global ushort       *__restrict Y2,
    const int M, const int K,
    const int N0, const int n_out0, const int ldc0, const int col_off0, const int n16_0, const uint m16_0, const float ws0,
    const int N1, const int n_out1, const int ldc1, const int col_off1, const int n16_1, const uint m16_1, const float ws1,
    const int N2, const int n_out2, const int ldc2, const int col_off2, const int n16_2, const uint m16_2, const float ws2,
    const int apply_out_h128
) {
    __local float slm_k[XB_KS - 1][8][16][16] __attribute__((aligned(64)));
    const int t0 = N0 >> 7, t1 = N1 >> 7, gx = (int)get_group_id(0);
    const int w  = (gx < t0) ? 0 : ((gx < t0 + t1) ? 1 : 2);
    const int lg = (w == 0) ? gx : ((w == 1) ? (gx - t0) : (gx - t0 - t1));
    __global const ushort *A_f16 = (w == 0) ? A0_f16 : ((w == 1) ? A1_f16 : A2_f16);
    __global const uint   *trel  = (w == 0) ? W0     : ((w == 1) ? W1     : W2);
    __global const half   *Svh   = (w == 0) ? Svh0   : ((w == 1) ? Svh1   : Svh2);
    __global ushort       *Y     = (w == 0) ? Y0     : ((w == 1) ? Y1     : Y2);
    __global const ushort *Res_bf16 = Y;
    const int N       = (w == 0) ? N0       : ((w == 1) ? N1       : N2);
    const int n_out   = (w == 0) ? n_out0   : ((w == 1) ? n_out1   : n_out2);
    const int ldc     = (w == 0) ? ldc0     : ((w == 1) ? ldc1     : ldc2);
    const int col_off = (w == 0) ? col_off0 : ((w == 1) ? col_off1 : col_off2);
    const int n16     = (w == 0) ? n16_0    : ((w == 1) ? n16_1    : n16_2);
    const uint frac_mask16 = (w == 0) ? m16_0 : ((w == 1) ? m16_1 : m16_2);
    const float w_scale = (w == 0) ? ws0 : ((w == 1) ? ws1 : ws2);
    const int has_residual = 0;

    const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
    const int sg_n = sg & 7, sg_k = sg >> 3;
    const int m0 = (int)get_group_id(1) * 16;
    const int n_tile = lg * 8 + sg_n, n0 = n_tile << 4;
    const bool live_m = (m0 < M), live_n = (n0 < N), has_m1 = (m0 + 8 < M);
    const int n_tiles_n = N >> 4, kt_beg = sg_k, kt_end = K >> 4;
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
    if (live_m && live_n) { XB_H2_F16_MIXED_EVEN_KLOOP; }
    XB_H2_2BARRIER_EPI_F16;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(XB_WG_THREADS, 1, 1)))
__kernel void xefitq_v4_quad_batch_xmx_f16_m16_even_h2(
    __global const ushort *__restrict A0_f16,
    __global const ushort *__restrict A1_f16,
    __global const ushort *__restrict A2_f16,
    __global const ushort *__restrict A3_f16,
    __global const uint   *__restrict W0,
    __global const uint   *__restrict W1,
    __global const uint   *__restrict W2,
    __global const uint   *__restrict W3,
    __global const half   *__restrict Svh0,
    __global const half   *__restrict Svh1,
    __global const half   *__restrict Svh2,
    __global const half   *__restrict Svh3,
    __global ushort       *__restrict Y0,
    __global ushort       *__restrict Y1,
    __global ushort       *__restrict Y2,
    __global ushort       *__restrict Y3,
    const int M, const int K,
    const int N0, const int n_out0, const int n16_0, const uint m16_0, const float ws0,
    const int N1, const int n_out1, const int n16_1, const uint m16_1, const float ws1,
    const int N2, const int n_out2, const int n16_2, const uint m16_2, const float ws2,
    const int N3, const int n_out3, const int n16_3, const uint m16_3, const float ws3,
    const int apply_out_h128
) {
    __local float slm_k[XB_KS - 1][8][16][16] __attribute__((aligned(64)));
    const int t0 = N0 >> 7, t1 = N1 >> 7, t2 = N2 >> 7, gx = (int)get_group_id(0);
    const int w  = (gx < t0) ? 0 : ((gx < t0 + t1) ? 1 : ((gx < t0 + t1 + t2) ? 2 : 3));
    const int lg = (w == 0) ? gx : ((w == 1) ? (gx - t0) : ((w == 2) ? (gx - t0 - t1) : (gx - t0 - t1 - t2)));
    __global const ushort *A_f16 = (w == 0) ? A0_f16 : ((w == 1) ? A1_f16 : ((w == 2) ? A2_f16 : A3_f16));
    __global const uint   *trel  = (w == 0) ? W0     : ((w == 1) ? W1     : ((w == 2) ? W2     : W3));
    __global const half   *Svh   = (w == 0) ? Svh0   : ((w == 1) ? Svh1   : ((w == 2) ? Svh2   : Svh3));
    __global ushort       *Y     = (w == 0) ? Y0     : ((w == 1) ? Y1     : ((w == 2) ? Y2     : Y3));
    __global const ushort *Res_bf16 = Y;
    const int N     = (w == 0) ? N0     : ((w == 1) ? N1     : ((w == 2) ? N2     : N3));
    const int n_out = (w == 0) ? n_out0 : ((w == 1) ? n_out1 : ((w == 2) ? n_out2 : n_out3));
    const int n16   = (w == 0) ? n16_0  : ((w == 1) ? n16_1  : ((w == 2) ? n16_2  : n16_3));
    const uint frac_mask16 = (w == 0) ? m16_0 : ((w == 1) ? m16_1 : ((w == 2) ? m16_2 : m16_3));
    const float w_scale = (w == 0) ? ws0 : ((w == 1) ? ws1 : ((w == 2) ? ws2 : ws3));
    const int ldc = n_out, col_off = 0, has_residual = 0;

    const int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();
    const int sg_n = sg & 7, sg_k = sg >> 3;
    const int m0 = (int)get_group_id(1) * 16;
    const int n_tile = lg * 8 + sg_n, n0 = n_tile << 4;
    const bool live_m = (m0 < M), live_n = (n0 < N), has_m1 = (m0 + 8 < M);
    const int n_tiles_n = N >> 4, kt_beg = sg_k, kt_end = K >> 4;
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f);
    if (live_m && live_n) { XB_H2_F16_MIXED_EVEN_KLOOP; }
    XB_H2_2BARRIER_EPI_F16;
}

#undef XB_H2_F16_PIPE_3W
#undef XB_H2_F16_PIPE_4W
#undef XB_H2_F16_MIXED_EVEN_KLOOP
#undef XB_H2_2BARRIER_EPI_F16
