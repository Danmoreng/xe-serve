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
// Kernels (23 total = 11 bitrate modes x {m16, m32} + 1 splitk_epilogue):
//   M in [2..16]  (TILE_M = 16, 128 cols/WG, Local = XB_KS*128):
//     xefitq_v4_batch_xmx_m16_{k2,k2p5,k3,k3p5,k3p75,k4,k4p5,k5,even_le48,even_gt48,generic}
//   M in [17..32] (TILE_M = 32, 128 cols/WG, Local = XB_KS*128):
//     xefitq_v4_batch_xmx_m32_{k2,k2p5,k3,k3p5,k3p75,k4,k4p5,k5,even_le48,even_gt48,generic}
//   Split-K reduction + fused H_128_out + svh + residual BF16 epilogue (Local = 128):
//     xefitq_v4_batch_xmx_splitk_epilogue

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
    return as_uint((uchar4)(
        xb_s8_3600_byte(s0), xb_s8_3600_byte(s1),
        xb_s8_3600_byte(s2), xb_s8_3600_byte(s3)));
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
inline int4 xb_unpack_k3p5_vnni(
    __global const uint *__restrict tw,
    const uint u0, const uint u1, const uint u2, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(tw[u0]);
    const uint a1 = xb_load_be16(tw[u1]);
    const uint a2 = xb_load_be16(tw[u2]);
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
inline int4 xb_unpack_k3p75_vnni(
    __global const uint *__restrict tw,
    const uint u0, const uint u1, const uint u2, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(tw[u0]);
    const uint a1 = xb_load_be16(tw[u1]);
    const uint a2 = xb_load_be16(tw[u2]);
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
inline int4 xb_unpack_k4_vnni(__global const uint *__restrict tw, const int lane) {
    const uint w0   = xb_load_be16(tw[lane * 2]);
    const uint w1   = xb_load_be16(tw[lane * 2 + 1]);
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
inline int4 xb_unpack_k4p5_vnni(
    __global const uint *__restrict tw,
    const uint u0, const uint u1, const uint u2, const uint boff, const uint rsh, const uint nz, const int lane
) {
    const uint a0 = xb_load_be16(tw[u0]);
    const uint a1 = xb_load_be16(tw[u1]);
    const uint a2 = xb_load_be16(tw[u2]);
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
inline int4 xb_unpack_k5_vnni(__global const uint *__restrict tw32, const int lane) {
    const int odd = lane & 1;
    const int p5  = (lane >> 1) * 5 + (odd << 1);
    const uint w0 = tw32[p5];
    const uint w1 = tw32[p5 + 1];
    const uint w2 = tw32[p5 + 2];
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

// Shift helpers for cold arbitrary-mask fallback modes (k_step in [1..5], UB-free).
#define XB_SHL64_STEP(HI, MI, KA, M16, J, OUT) \
    do { \
        const uint _k = (KA) + (((M16) >> (J)) & 1u); \
        const uint _r = 32u - _k; \
        (HI) = ((HI) << _k) | ((MI) >> _r); \
        (MI) = (MI) << _k; \
        (OUT) = (ushort)((HI) >> 16); \
    } while (0)

#define XB_SHL96_STEP(HI, MI, LO, KA, M16, J, OUT) \
    do { \
        const uint _k = (KA) + (((M16) >> (J)) & 1u); \
        const uint _r = 32u - _k; \
        (HI) = ((HI) << _k) | ((MI) >> _r); \
        (MI) = ((MI) << _k) | ((LO) >> _r); \
        (LO) = (LO) << _k; \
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

// (9) Fallback EVEN n16 in [50..80] (any mask16, 96-bit shift reg, 4 u32 loads/lane)
inline int4 xb_unpack_even_gt48_vnni(
    __global const uint *__restrict tw,
    const uint u0_i, const uint u1_i, const uint u2_i, const uint u3_i,
    const uint boff, const uint rsh, const uint nz_mask,
    const uint ka, const uint m16, const int lane
) {
    const uint a0 = xb_load_be16(tw[u0_i]);
    const uint a1 = xb_load_be16(tw[u1_i]);
    const uint a2 = xb_load_be16(tw[u2_i]);
    const uint a3 = xb_load_be16(tw[u3_i]);
    uint hi = (a0 << boff) | ((a1 >> rsh) & nz_mask);
    uint mi = (a1 << boff) | ((a2 >> rsh) & nz_mask);
    uint lo = (a2 << boff) | ((a3 >> rsh) & nz_mask);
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
#define XB_UNPACK_LO_3(B_LO, LANE) const int4 B_LO = xb_unpack_k3p5_vnni(_tw_cur, _u0, _u1, _u2, _boff, _rsh, _nz, (LANE));
#define XB_UNPACK_HI_3(B_HI, LANE) const int4 B_HI = xb_unpack_k3p5_vnni(_tw_cur + _row_words, _u0, _u1, _u2, _boff, _rsh, _nz, (LANE)); _tw_cur += _step_words;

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
#define XB_UNPACK_LO_4(B_LO, LANE) const int4 B_LO = xb_unpack_k3p75_vnni(_tw_cur, _u0, _u1, _u2, _boff, _rsh, _nz, (LANE));
#define XB_UNPACK_HI_4(B_HI, LANE) const int4 B_HI = xb_unpack_k3p75_vnni(_tw_cur + _row_words, _u0, _u1, _u2, _boff, _rsh, _nz, (LANE)); _tw_cur += _step_words;

#define XB_DECLARE_UNPACK_STATE_5(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const long _row_words  = (long)(N_TILES_N) * 32L; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * 32L;
#define XB_UNPACK_LO_5(B_LO, LANE) const int4 B_LO = xb_unpack_k4_vnni(_tw_cur, (LANE));
#define XB_UNPACK_HI_5(B_HI, LANE) const int4 B_HI = xb_unpack_k4_vnni(_tw_cur + _row_words, (LANE)); _tw_cur += _step_words;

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
#define XB_UNPACK_LO_6(B_LO, LANE) const int4 B_LO = xb_unpack_k4p5_vnni(_tw_cur, _u0, _u1, _u2, _boff, _rsh, _nz, (LANE));
#define XB_UNPACK_HI_6(B_HI, LANE) const int4 B_HI = xb_unpack_k4p5_vnni(_tw_cur + _row_words, _u0, _u1, _u2, _boff, _rsh, _nz, (LANE)); _tw_cur += _step_words;

#define XB_DECLARE_UNPACK_STATE_7(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const long _row_words  = (long)(N_TILES_N) * 40L; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * 40L;
#define XB_UNPACK_LO_7(B_LO, LANE) const int4 B_LO = xb_unpack_k5_vnni(_tw_cur, (LANE));
#define XB_UNPACK_HI_7(B_HI, LANE) const int4 B_HI = xb_unpack_k5_vnni(_tw_cur + _row_words, (LANE)); _tw_cur += _step_words;

#define XB_DECLARE_UNPACK_STATE_8(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const uint _n32 = (uint)(N16) >> 1; \
    const uint _sb  = ((LANE) == 0) ? ((uint)(N16) * 16u - 16u) : ((uint)(LANE) * (uint)(N16) - 16u); \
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
    const uint _n32 = (uint)(N16) >> 1; \
    const uint _sb  = ((LANE) == 0) ? ((uint)(N16) * 16u - 16u) : ((uint)(LANE) * (uint)(N16) - 16u); \
    const uint _u0  = _sb >> 5; \
    const uint _u1  = xb_wrap_idx(_u0 + 1u, _n32); \
    const uint _u2  = xb_wrap_idx(_u1 + 1u, _n32); \
    const uint _u3  = xb_wrap_idx(_u2 + 1u, _n32); \
    const uint _boff = _sb & 31u; \
    const uint _rsh  = (32u - _boff) & 31u; \
    const uint _nz   = (uint)(-(int)(_boff != 0u)); \
    const uint _ka   = (uint)(KA); \
    const uint _m16  = (uint)(M16) & 0xFFFFu; \
    const long _row_words  = (long)(N_TILES_N) * (long)_n32; \
    const long _step_words = _row_words * (long)(XB_KS * 2); \
    __global const uint *_tw_cur = (TREL) + ((long)(KT_BEG) * (long)(N_TILES_N) + (long)(N_TILE)) * (long)_n32;
#define XB_UNPACK_LO_9(B_LO, LANE) const int4 B_LO = xb_unpack_even_gt48_vnni(_tw_cur, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, _ka, _m16, (LANE));
#define XB_UNPACK_HI_9(B_HI, LANE) const int4 B_HI = xb_unpack_even_gt48_vnni(_tw_cur + _row_words, _u0, _u1, _u2, _u3, _boff, _rsh, _nz, _ka, _m16, (LANE)); _tw_cur += _step_words;

#define XB_DECLARE_UNPACK_STATE_10(TREL, N16, KA, M16, LANE, N_TILES_N, N_TILE, KT_BEG) \
    const uint _n16 = (uint)(N16); \
    const uint _sb  = ((LANE) == 0) ? (_n16 * 16u - 16u) : ((uint)(LANE) * _n16 - 16u); \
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

#ifdef XEFITQ_PORTABLE_CPU
#define XB_M16_LOOP_STEP_1(MODE) \
    XB_UNPACK_LO_##MODE(b_lo, lane) \
    XB_UNPACK_HI_##MODE(b_hi, lane) \
    c0 = xb_cpu_dpas_col(A_i8, M, K, m0 + 0, kt << 4, b_lo, b_hi, c0);
#define XB_M16_LOOP_STEP_2(MODE) \
    XB_UNPACK_LO_##MODE(b_lo, lane) \
    XB_UNPACK_HI_##MODE(b_hi, lane) \
    c0 = xb_cpu_dpas_col(A_i8, M, K, m0 + 0, kt << 4, b_lo, b_hi, c0); \
    c1 = xb_cpu_dpas_col(A_i8, M, K, m0 + 8, kt << 4, b_lo, b_hi, c1);
#define XB_M32_LOOP_STEP(MODE) \
    XB_UNPACK_LO_##MODE(b_lo, lane) \
    XB_UNPACK_HI_##MODE(b_hi, lane) \
    c0 = xb_cpu_dpas_col(A_i8, M, K, m0 +  0, kt << 4, b_lo, b_hi, c0); \
    c1 = xb_cpu_dpas_col(A_i8, M, K, m0 +  8, kt << 4, b_lo, b_hi, c1); \
    c2 = xb_cpu_dpas_col(A_i8, M, K, m0 + 16, kt << 4, b_lo, b_hi, c2); \
    c3 = xb_cpu_dpas_col(A_i8, M, K, m0 + 24, kt << 4, b_lo, b_hi, c3);
#else
#define XB_M16_LOOP_STEP_1(MODE) \
    { \
        XB_UNPACK_LO_##MODE(b_lo, lane) \
        XB_UNPACK_HI_##MODE(b_hi, lane) \
        ushort _a0[8]; \
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0), _a0); \
        const int8 _b = (int8)(b_lo, b_hi); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])), _b, c0); \
    }
#define XB_M16_LOOP_STEP_2(MODE) \
    { \
        XB_UNPACK_LO_##MODE(b_lo, lane) \
        XB_UNPACK_HI_##MODE(b_hi, lane) \
        ushort _a[16]; \
        intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0), _a); \
        const int8 _b = (int8)(b_lo, b_hi); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a[0])), _b, c0); \
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a[8])), _b, c1); \
    }
#define XB_M32_LOOP_STEP(MODE) \
    { \
        XB_UNPACK_LO_##MODE(b_lo, lane) \
        XB_UNPACK_HI_##MODE(b_hi, lane) \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0), _a0); \
        const int8 _b = (int8)(b_lo, b_hi); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, c0); \
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, c1); \
        c2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, c2); \
        c3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, c3); \
    }
#endif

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
        XB_DECLARE_UNPACK_STATE_##MODE(trel, n16, ka, frac_mask16, lane, n_tiles_n, n_tile, kt_beg) \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = kt_beg; kt < kt_end; kt += XB_KS * 2) { \
            XB_M32_LOOP_STEP(MODE) \
        } \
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
