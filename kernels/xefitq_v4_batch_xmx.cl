// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// KroQ / XeFITQ v4.1 Single-Pass Direct-Register INT8 XMX Batch & Spec-Verify Kernels
// Targets: Intel Arc Pro B70 / B65 (bmg_g31, 32 Xe-cores) &
//          Intel Arc B580 / B60 / B50 (bmg_g21, 20 Xe-cores).
//
// Eliminates the 2-pass DRAM weight-strip roundtrip for M = 2..32 across ALL
// KroQ-v1 bitrates n16 in [24, 80] (state_bits == 16), WITH fused H_128_out
// epilogue + svh scaling + optional residual add + arbitrary ldc/col_off/n_out.
//
// Compiled at 128-GRF with ZERO spill on bmg_g21 & bmg_g31, ZERO FP64 in .spv,
// ZERO SLM weight LUTs, and ZERO a0 indirect register addressing.
//
// Kernels (12 total):
//   M in [2..16]  (TILE_M = 16, 128 cols/WG, Local = 512 = 4 K-slices x 8 N-SGs):
//     xefitq_v4_batch_xmx_m16_k2         (n16 == 32, 2.000 bpw)
//     xefitq_v4_batch_xmx_m16_k3         (n16 == 48, 3.000 bpw)
//     xefitq_v4_batch_xmx_m16_k4         (n16 == 64, 4.000 bpw)
//     xefitq_v4_batch_xmx_m16_even_le48  (even n16 in [24..46])
//     xefitq_v4_batch_xmx_m16_even_gt48  (even n16 in [50..80])
//     xefitq_v4_batch_xmx_m16_generic    (any n16 in [24..80], incl. odd 1/16-bpw)
//   M in [17..32] (TILE_M = 32, 128 cols/WG, Local = 512 = 4 K-slices x 8 N-SGs):
//     xefitq_v4_batch_xmx_m32_k2
//     xefitq_v4_batch_xmx_m32_k3
//     xefitq_v4_batch_xmx_m32_k4
//     xefitq_v4_batch_xmx_m32_even_le48
//     xefitq_v4_batch_xmx_m32_even_gt48
//     xefitq_v4_batch_xmx_m32_generic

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

// Tunable K-slices per WG (1 -> Local=128, 2 -> Local=256, 4 -> Local=512, 8 -> Local=1024).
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

inline uint xb_pack4_lo_from_u32_pairs(const uint p0, const uint p1) {
    return (p0 & 0xFFu)
         | ((p0 >> 8) & 0xFF00u)
         | ((p1 & 0xFFu) << 16)
         | ((p1 & 0xFF0000u) << 8);
}

inline uint xb_pair_bias_3600_u32(const uint b0, const uint b1) {
    const half2 c_h  = (half2)(as_half((ushort)XB_EXL3_C_H_BITS), as_half((ushort)XB_EXL3_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)XB_EXL3_D_H_BITS), as_half((ushort)XB_EXL3_D_H_BITS));
    const half2 c0_s = (half2)(as_half((ushort)XB_C0_3600_BITS), as_half((ushort)XB_C0_3600_BITS));
    const half2 c1_s = (half2)(as_half((ushort)XB_C1_3600_BITS), as_half((ushort)XB_C1_3600_BITS));
    const half2 bias = (half2)(as_half((ushort)XB_BIAS_3600), as_half((ushort)XB_BIAS_3600));
    const half2 t    = fma(as_half2(b0 | (b1 << 16)), c_h, d_h);
    const half2 t2   = t * t;
    const half2 poly = fma(c1_s, t2, c0_s);
    return as_uint(fma(t, poly, bias));
}

inline uint xb_quad_s8_3600(const ushort s0, const ushort s1, const ushort s2, const ushort s3) {
    const uint b0 = xb_bsum_b16_6400(s0);
    const uint b1 = xb_bsum_b16_6400(s1);
    const uint b2 = xb_bsum_b16_6400(s2);
    const uint b3 = xb_bsum_b16_6400(s3);
    return xb_pack4_lo_from_u32_pairs(xb_pair_bias_3600_u32(b0, b1), xb_pair_bias_3600_u32(b2, b3));
}

inline uint xb_load_be16(const uint w_le) {
    return rotate(w_le, 16u);
}

inline ushort xb_extract_k4_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 20u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

inline ushort xb_extract_k2_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 18u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

// Branchless circular lane-(lane-1) shuffle (zero redundant global load, zero a0).
inline uint xb_shfl_prev_u32(const uint cur, const int lane) {
    const uint w15 = sub_group_broadcast(cur, 15u);
    const uint up  = sub_group_shuffle_up(cur, 1u);
    return select(up, w15, lane == 0);
}

// 4-bit cyclic left-rotate pull permutation: v_out[l] = v_in[((l & 7) << 1) | ((l >> 3) & 1)]
// Maps DPAS lane column ordering -> linear column ordering (col = n0 + lane) with a0 = 0.
inline uint xb_rotl4_lane(uint v, const int lane) {
    const uint p1 = sub_group_shuffle_xor(v, 3);
    v = (((lane ^ (lane >> 1)) & 1) != 0) ? p1 : v;
    const uint p2 = sub_group_shuffle_xor(v, 6);
    v = ((((lane >> 1) ^ (lane >> 2)) & 1) != 0) ? p2 : v;
    const uint p3 = sub_group_shuffle_xor(v, 12);
    v = ((((lane >> 2) ^ (lane >> 3)) & 1) != 0) ? p3 : v;
    return v;
}

inline int4 xb_quads_to_vnni_col(const uint c0_lo, const uint c0_hi,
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
        as_int(xb_rotl4_lane(q0, lane)),
        as_int(xb_rotl4_lane(q1, lane)),
        as_int(xb_rotl4_lane(q2, lane)),
        as_int(xb_rotl4_lane(q3, lane))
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
// Direct-Register Bitstream Unpackers -> int4 VNNI B-operand (col = n0 + lane, k=0..15)
// ---------------------------------------------------------------------------

// (1) Specialized K=2.0 (n16 = 32, 16 uint32/tile = 1 coalesced load/lane, ZERO redundant load)
inline int4 xb_unpack_k2_vnni(__global const uint *__restrict tw, const int lane) {
    const uint w    = xb_load_be16(tw[lane]);
    const uint prev = xb_shfl_prev_u32(w, lane);
    const uint c0_lo = xb_quad_s8_3600(
        xb_extract_k2_b16(w, prev, 30u), xb_extract_k2_b16(w, prev, 28u),
        (ushort)(w >> 14), (ushort)(w >> 12));
    const uint c0_hi = xb_quad_s8_3600(
        xb_extract_k2_b16(w, prev, 26u), xb_extract_k2_b16(w, prev, 24u),
        (ushort)(w >> 10), (ushort)(w >>  8));
    const uint c1_lo = xb_quad_s8_3600(
        xb_extract_k2_b16(w, prev, 22u), xb_extract_k2_b16(w, prev, 20u),
        (ushort)(w >>  6), (ushort)(w >>  4));
    const uint c1_hi = xb_quad_s8_3600(
        xb_extract_k2_b16(w, prev, 18u), xb_extract_k2_b16(w, prev, 16u),
        (ushort)(w >>  2), (ushort)(w >>  0));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (2) Specialized K=3.0 (n16 = 48, 24 uint32/tile, 2 aligned uint32 loads/lane + shuffle_up, 0 ulong)
inline int4 xb_unpack_k3_vnni(__global const uint *__restrict tw32, const int lane) {
    const int odd = lane & 1;
    const int p3  = (lane >> 1) * 3;
    const uint w0 = tw32[p3 + odd];
    const uint w1 = tw32[p3 + odd + 1];
    const uint u0 = (odd != 0) ? (w0 >> 16)       : (w0 & 0xFFFFu);
    const uint u1 = (odd != 0) ? (w1 & 0xFFFFu)   : (w0 >> 16);
    const uint u2 = (odd != 0) ? (w1 >> 16)       : (w1 & 0xFFFFu);
    const uint up = xb_shfl_prev_u32(u2, lane);
    const uint hi = (up << 16) | u0;
    const uint lo = (u1 << 16) | u2;
    const uint c0_lo = xb_quad_s8_3600(
        (ushort)(hi >> 13), (ushort)(hi >> 10),
        (ushort)((u0 << 11) | (u1 >> 5)), (ushort)((u0 << 14) | (u1 >> 2)));
    const uint c0_hi = xb_quad_s8_3600(
        (ushort)(hi >>  7), (ushort)(hi >>  4),
        (ushort)(lo >> 15), (ushort)(lo >> 12));
    const uint c1_lo = xb_quad_s8_3600(
        (ushort)(hi >>  1), (ushort)((hi << 2) | (u1 >> 14)),
        (ushort)(lo >>  9), (ushort)(lo >>  6));
    const uint c1_hi = xb_quad_s8_3600(
        (ushort)((u0 << 5) | (u1 >> 11)), (ushort)((u0 << 8) | (u1 >> 8)),
        (ushort)(lo >>  3), (ushort)(lo >>  0));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (3) Specialized K=4.0 (n16 = 64, 32 uint32/tile = 2 loads/lane + shuffle_up)
inline int4 xb_unpack_k4_vnni(__global const uint *__restrict tw, const int lane) {
    const uint w0   = xb_load_be16(tw[lane * 2]);
    const uint w1   = xb_load_be16(tw[lane * 2 + 1]);
    const uint prev = xb_shfl_prev_u32(w1, lane);
    const uint c0_lo = xb_quad_s8_3600(
        xb_extract_k4_b16(w0, prev, 28u), xb_extract_k4_b16(w0, prev, 24u),
        xb_extract_k4_b16(w1, w0,   28u), xb_extract_k4_b16(w1, w0,   24u));
    const uint c0_hi = xb_quad_s8_3600(
        xb_extract_k4_b16(w0, prev, 20u), xb_extract_k4_b16(w0, prev, 16u),
        xb_extract_k4_b16(w1, w0,   20u), xb_extract_k4_b16(w1, w0,   16u));
    const uint c1_lo = xb_quad_s8_3600(
        xb_extract_k4_b16(w0, prev, 12u), xb_extract_k4_b16(w0, prev,  8u),
        xb_extract_k4_b16(w1, w0,   12u), xb_extract_k4_b16(w1, w0,    8u));
    const uint c1_hi = xb_quad_s8_3600(
        xb_extract_k4_b16(w0, prev,  4u), xb_extract_k4_b16(w0, prev,  0u),
        xb_extract_k4_b16(w1, w0,    4u), xb_extract_k4_b16(w1, w0,    0u));
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// Shift helpers (k_step strictly in [1..5] for all n16 in [24..80] -> 32-k_step in [27..31], UB-free)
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

// (4) Fast generic EVEN n16 in [24..46] (64-bit shift register, 3 coalesced u32 loads/lane, 0 ulong)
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
    XB_SHL64_STEP(hi, mi, ka, m16,  0u, s0);
    XB_SHL64_STEP(hi, mi, ka, m16,  1u, s1);
    XB_SHL64_STEP(hi, mi, ka, m16,  2u, s2);
    XB_SHL64_STEP(hi, mi, ka, m16,  3u, s3);
    XB_SHL64_STEP(hi, mi, ka, m16,  4u, s4);
    XB_SHL64_STEP(hi, mi, ka, m16,  5u, s5);
    XB_SHL64_STEP(hi, mi, ka, m16,  6u, s6);
    XB_SHL64_STEP(hi, mi, ka, m16,  7u, s7);
    XB_SHL64_STEP(hi, mi, ka, m16,  8u, s8);
    XB_SHL64_STEP(hi, mi, ka, m16,  9u, s9);
    XB_SHL64_STEP(hi, mi, ka, m16, 10u, s10);
    XB_SHL64_STEP(hi, mi, ka, m16, 11u, s11);
    XB_SHL64_STEP(hi, mi, ka, m16, 12u, s12);
    XB_SHL64_STEP(hi, mi, ka, m16, 13u, s13);
    XB_SHL64_STEP(hi, mi, ka, m16, 14u, s14);
    XB_SHL64_STEP(hi, mi, ka, m16, 15u, s15);
    const uint c0_lo = xb_quad_s8_3600(s0, s1, s8,  s9);
    const uint c0_hi = xb_quad_s8_3600(s2, s3, s10, s11);
    const uint c1_lo = xb_quad_s8_3600(s4, s5, s12, s13);
    const uint c1_hi = xb_quad_s8_3600(s6, s7, s14, s15);
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (5) Fast generic EVEN n16 in [50..80] (96-bit shift register, 4 coalesced u32 loads/lane, 0 ulong)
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
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  0u, s0);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  1u, s1);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  2u, s2);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  3u, s3);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  4u, s4);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  5u, s5);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  6u, s6);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  7u, s7);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  8u, s8);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  9u, s9);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 10u, s10);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 11u, s11);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 12u, s12);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 13u, s13);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 14u, s14);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 15u, s15);
    const uint c0_lo = xb_quad_s8_3600(s0, s1, s8,  s9);
    const uint c0_hi = xb_quad_s8_3600(s2, s3, s10, s11);
    const uint c1_lo = xb_quad_s8_3600(s4, s5, s12, s13);
    const uint c1_hi = xb_quad_s8_3600(s6, s7, s14, s15);
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

// (6) Generic ALL n16 in [24..80] (incl. odd 1/16-bpw rungs, strictly 2-byte aligned ushort loads)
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
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  0u, s0);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  1u, s1);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  2u, s2);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  3u, s3);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  4u, s4);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  5u, s5);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  6u, s6);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  7u, s7);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  8u, s8);
    XB_SHL96_STEP(hi, mi, lo, ka, m16,  9u, s9);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 10u, s10);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 11u, s11);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 12u, s12);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 13u, s13);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 14u, s14);
    XB_SHL96_STEP(hi, mi, lo, ka, m16, 15u, s15);
    const uint c0_lo = xb_quad_s8_3600(s0, s1, s8,  s9);
    const uint c0_hi = xb_quad_s8_3600(s2, s3, s10, s11);
    const uint c1_lo = xb_quad_s8_3600(s4, s5, s12, s13);
    const uint c1_hi = xb_quad_s8_3600(s6, s7, s14, s15);
    return xb_quads_to_vnni_col(c0_lo, c0_hi, c1_lo, c1_hi, lane);
}

#ifdef XEFITQ_PORTABLE_CPU
inline int8 xb_cpu_dpas_col(
    __global const char *A_i8,
    const int M, const int K,
    const int m0, const int k0,
    const int4 b_lo, const int4 b_hi,
    int8 acc
) {
    const uint bw[8] = {
        as_uint(b_lo.s0), as_uint(b_lo.s1), as_uint(b_lo.s2), as_uint(b_lo.s3),
        as_uint(b_hi.s0), as_uint(b_hi.s1), as_uint(b_hi.s2), as_uint(b_hi.s3)
    };
    int r[8] = { acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7 };
    for (int mi = 0; mi < 8; ++mi) {
        const int gm = m0 + mi;
        if (gm < M) {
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
#define XB_BLOCK_WRITE8(Y, LDC, M, COLX, ROW0, OB) \
    do { for (int _rr = 0; _rr < 8; ++_rr) (Y)[(long)((ROW0) + _rr) * (LDC) + (COLX) + lane] = (OB)[_rr]; } while (0)
#else
#define XB_BLOCK_WRITE8(Y, LDC, M, COLX, ROW0, OB) \
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)(Y), (LDC) * 2, (M), (LDC) * 2, (int2)((COLX), (ROW0)), (OB))
#endif

// Exact fused epilogue matching xefitq_v4_gemm_s8s8_32x32_h128_epilogue bit-for-bit:
//   - Optional H_128_out across the 8 N-SGs in the WG (exact H_2 -> H_16 -> H_4 order)
//   - Sx[m] * w_scale * svh[n] (+ optional residual Res_bf16)
//   - Tail clamping on M, n_out, ldc, col_off
//   - Uniform barriers across all threads in the WG (even when XB_KS > 1).
#define XB_EPI_CHUNK_H128(F_VEC, ROFF, SLMF, SLMH) \
    do { \
        if (sg_k == 0) { \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) (SLMF)[sg_n][_e][lane] = (F_VEC)[_e]; \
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
            if (fast_h128_st) { \
                const float8 _scv = vload8(0, Sx + m0 + (ROFF)) * k_h128; \
                ushort _y[8]; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const float _h = xb_h4((SLMH)[odd_n + 0][_e][lane], (SLMH)[odd_n + 2][_e][lane], \
                                           (SLMH)[odd_n + 4][_e][lane], (SLMH)[odd_n + 6][_e][lane], sn); \
                    _y[_e] = xb_f32_to_bf16(_h * (_scv[_e] * sv)); \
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

#define XB_EPI_CHUNK_DIRECT(F_VEC, ROFF) \
    do { \
        if (sg_k == 0 && live_m && live_n) { \
            if (fast_dir_st) { \
                const float8 _scv = vload8(0, Sx + m0 + (ROFF)) * w_scale; \
                ushort _y[8]; \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) _y[_e] = xb_f32_to_bf16((F_VEC)[_e] * (_scv[_e] * sv)); \
                XB_BLOCK_WRITE8(Y, ldc, M, colx0, m0 + (ROFF), _y); \
            } else { \
                _Pragma("unroll") \
                for (int _e = 0; _e < 8; ++_e) { \
                    const int _gm = m0 + (ROFF) + _e; \
                    if (_gm < M && ok_col) { \
                        const float _sc = Sx[_gm] * w_scale; \
                        const long _off = (long)_gm * ldc + colx; \
                        const float _r = (has_residual != 0) ? xb_bf16_to_f32(Res_bf16[_off]) : 0.0f; \
                        Y[_off] = xb_f32_to_bf16((F_VEC)[_e] * _sc * sv + _r); \
                    } \
                } \
            } \
        } \
    } while (0)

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

// Unpack macro dispatcher for the 6 bitrate modes:
//   0 = k2 (n16=32, u32)
//   1 = k3 (n16=48, u16)
//   2 = k4 (n16=64, u32)
//   3 = even_le48 (u32, 64-bit shift reg)
//   4 = even_gt48 (u32, 96-bit shift reg)
//   5 = generic (u16, 96-bit shift reg, incl. odd 1/16-bpw)
#define XB_DECLARE_UNPACK_STATE_0(TREL, N16, KA, M16, LANE) \
    const int _tile_words = 16; \
    __global const uint *_tw_base = (TREL);
#define XB_UNPACK_TILE_0(KT, N_TILES_N, N_TILE, LANE) \
    xb_unpack_k2_vnni(_tw_base + ((long)(KT) * (N_TILES_N) + (N_TILE)) * 16L, (LANE))

#define XB_DECLARE_UNPACK_STATE_1(TREL, N16, KA, M16, LANE) \
    const int _tile_words = 24; \
    __global const uint *_tw_base = (TREL);
#define XB_UNPACK_TILE_1(KT, N_TILES_N, N_TILE, LANE) \
    xb_unpack_k3_vnni(_tw_base + ((long)(KT) * (N_TILES_N) + (N_TILE)) * 24L, (LANE))

#define XB_DECLARE_UNPACK_STATE_2(TREL, N16, KA, M16, LANE) \
    const int _tile_words = 32; \
    __global const uint *_tw_base = (TREL);
#define XB_UNPACK_TILE_2(KT, N_TILES_N, N_TILE, LANE) \
    xb_unpack_k4_vnni(_tw_base + ((long)(KT) * (N_TILES_N) + (N_TILE)) * 32L, (LANE))

#define XB_DECLARE_UNPACK_STATE_3(TREL, N16, KA, M16, LANE) \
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
    const long _tile_words = (long)_n32; \
    __global const uint *_tw_base = (TREL);
#define XB_UNPACK_TILE_3(KT, N_TILES_N, N_TILE, LANE) \
    xb_unpack_even_le48_vnni(_tw_base + ((long)(KT) * (N_TILES_N) + (N_TILE)) * _tile_words, \
                             _u0, _u1, _u2, _boff, _rsh, _nz, _ka, _m16, (LANE))

#define XB_DECLARE_UNPACK_STATE_4(TREL, N16, KA, M16, LANE) \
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
    const long _tile_words = (long)_n32; \
    __global const uint *_tw_base = (TREL);
#define XB_UNPACK_TILE_4(KT, N_TILES_N, N_TILE, LANE) \
    xb_unpack_even_gt48_vnni(_tw_base + ((long)(KT) * (N_TILES_N) + (N_TILE)) * _tile_words, \
                             _u0, _u1, _u2, _u3, _boff, _rsh, _nz, _ka, _m16, (LANE))

#define XB_DECLARE_UNPACK_STATE_5(TREL, N16, KA, M16, LANE) \
    const uint _n16 = (uint)(N16); \
    const uint _sb  = ((LANE) == 0) ? (_n16 * 16u - 16u) : ((uint)(LANE) * _n16 - 16u); \
    const uint _w0  = _sb >> 4; \
    const uint _boff16 = _sb & 15u; \
    const uint _rsh16  = (32u - _boff16) & 31u; \
    const uint _nz16   = (uint)(-(int)(_boff16 != 0u)); \
    const uint _ka   = (uint)(KA); \
    const uint _m16  = (uint)(M16) & 0xFFFFu; \
    const long _tile_words = (long)_n16; \
    __global const ushort *_tw_base = (__global const ushort *)(TREL);
#define XB_UNPACK_TILE_5(KT, N_TILES_N, N_TILE, LANE) \
    xb_unpack_generic_u16_vnni(_tw_base + ((long)(KT) * (N_TILES_N) + (N_TILE)) * _tile_words, \
                               _n16, _w0, _boff16, _rsh16, _nz16, _ka, _m16, (LANE))

// Unified kernel generator for M16 (TILE_M=16) and M32 (TILE_M=32)
// Grid: (ceil(N / 128), ceil(M / TILE_M), 1), Local: (XB_WG_THREADS, 1, 1)
// Note: when apply_out_h128 != 0, N must be a multiple of 128 (guaranteed by KroQ n_pad).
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
    const int has_residual \
) { \
    __local float slm_f[8][8][16]; \
    __local float slm_h[8][8][16]; \
    XB_DECLARE_SLM_I \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int sg_n = sg & 7; \
    const int sg_k = sg >> 3; \
    const int sn   = sg_n >> 1; \
    const int odd_n = sg_n & 1; \
    const int wg_x = (int)get_group_id(0); \
    const int wg_y = (int)get_group_id(1); \
    const int m0   = wg_y * 16; \
    const int n_tile = wg_x * 8 + sg_n; \
    const int n0   = n_tile << 4; \
    const bool live_m = (m0 < M); \
    const bool live_n = (n0 < N); \
    const bool has_m1 = (m0 + 8 < M); \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    int8 c0 = (int8)(0), c1 = (int8)(0); \
    if (live_m && live_n) { \
        XB_DECLARE_UNPACK_STATE_##MODE(trel, n16, ka, frac_mask16, lane) \
        (void)_tile_words; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = sg_k * 2; kt < k_tiles; kt += XB_KS * 2) { \
            const int4 b_lo = XB_UNPACK_TILE_##MODE(kt,     n_tiles_n, n_tile, lane); \
            const int4 b_hi = XB_UNPACK_TILE_##MODE(kt + 1, n_tiles_n, n_tile, lane); \
            XB_M16_DPAS_BODY \
        } \
    } \
    XB_REDUCE_K_SLICE_I8(c0, slm_i); \
    XB_REDUCE_K_SLICE_I8(c1, slm_i); \
    const float sv = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f; \
    const int colx0 = col_off + n0; \
    const int colx  = colx0 + lane; \
    const bool ok_col = (n0 + lane < N) && (n0 + lane < n_out) && (colx < ldc); \
    const int pair_n0 = (wg_x * 128) + (sn * 32); \
    const bool fast_h128_st = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                              ((N & 31) == 0) && (m0 + 32 <= M) && \
                              (pair_n0 + 32 <= n_out) && (col_off + pair_n0 + 32 <= ldc); \
    const bool fast_dir_st  = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                              ((N & 31) == 0) && (m0 + 32 <= M) && \
                              (pair_n0 + 32 <= n_out) && (col_off + pair_n0 + 32 <= ldc); \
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
    const int has_residual \
) { \
    __local float slm_f[8][8][16]; \
    __local float slm_h[8][8][16]; \
    XB_DECLARE_SLM_I \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int sg_n = sg & 7; \
    const int sg_k = sg >> 3; \
    const int sn   = sg_n >> 1; \
    const int odd_n = sg_n & 1; \
    const int wg_x = (int)get_group_id(0); \
    const int wg_y = (int)get_group_id(1); \
    const int m0   = wg_y * 32; \
    const int n_tile = wg_x * 8 + sg_n; \
    const int n0   = n_tile << 4; \
    const bool live_m = (m0 < M); \
    const bool live_n = (n0 < N); \
    const int n_tiles_n = N >> 4; \
    const int k_tiles   = K >> 4; \
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0); \
    if (live_m && live_n) { \
        XB_DECLARE_UNPACK_STATE_##MODE(trel, n16, ka, frac_mask16, lane) \
        (void)_tile_words; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kt = sg_k * 2; kt < k_tiles; kt += XB_KS * 2) { \
            const int4 b_lo = XB_UNPACK_TILE_##MODE(kt,     n_tiles_n, n_tile, lane); \
            const int4 b_hi = XB_UNPACK_TILE_##MODE(kt + 1, n_tiles_n, n_tile, lane); \
            XB_M32_DPAS_BODY \
        } \
    } \
    XB_REDUCE_K_SLICE_I8(c0, slm_i); \
    XB_REDUCE_K_SLICE_I8(c1, slm_i); \
    XB_REDUCE_K_SLICE_I8(c2, slm_i); \
    XB_REDUCE_K_SLICE_I8(c3, slm_i); \
    const float sv = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f; \
    const int colx0 = col_off + n0; \
    const int colx  = colx0 + lane; \
    const bool ok_col = (n0 + lane < N) && (n0 + lane < n_out) && (colx < ldc); \
    const int pair_n0 = (wg_x * 128) + (sn * 32); \
    const bool fast_h128_st = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                              ((N & 31) == 0) && (m0 + 32 <= M) && \
                              (pair_n0 + 32 <= n_out) && (col_off + pair_n0 + 32 <= ldc); \
    const bool fast_dir_st  = (has_residual == 0) && ((ldc & 3) == 0) && ((colx0 & 3) == 0) && \
                              ((N & 31) == 0) && (m0 + 32 <= M) && \
                              (pair_n0 + 32 <= n_out) && (col_off + pair_n0 + 32 <= ldc); \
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

#ifdef XEFITQ_PORTABLE_CPU
#define XB_M16_DPAS_BODY \
    c0 = xb_cpu_dpas_col(A_i8, M, K, m0 + 0, kt << 4, b_lo, b_hi, c0); \
    if (has_m1) c1 = xb_cpu_dpas_col(A_i8, M, K, m0 + 8, kt << 4, b_lo, b_hi, c1);
#define XB_M32_DPAS_BODY \
    c0 = xb_cpu_dpas_col(A_i8, M, K, m0 +  0, kt << 4, b_lo, b_hi, c0); \
    c1 = xb_cpu_dpas_col(A_i8, M, K, m0 +  8, kt << 4, b_lo, b_hi, c1); \
    c2 = xb_cpu_dpas_col(A_i8, M, K, m0 + 16, kt << 4, b_lo, b_hi, c2); \
    c3 = xb_cpu_dpas_col(A_i8, M, K, m0 + 24, kt << 4, b_lo, b_hi, c3);
#else
#define XB_M16_DPAS_BODY \
    { \
        const int8 _b = (int8)(b_lo, b_hi); \
        ushort _a0[8]; \
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0), _a0); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])), _b, c0); \
        if (has_m1) { \
            ushort _a1[8]; \
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0 + 8), _a1); \
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a1[0])), _b, c1); \
        } \
    }
#define XB_M32_DPAS_BODY \
    { \
        const int8 _b = (int8)(b_lo, b_hi); \
        ushort _a0[32]; \
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0), _a0); \
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[0])),  _b, c0); \
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[8])),  _b, c1); \
        c2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[16])), _b, c2); \
        c3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &_a0[24])), _b, c3); \
    }
#endif

// M in [2..16] (TILE_M = 16)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k2,        0)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k3,        1)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_k4,        2)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_even_le48, 3)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_even_gt48, 4)
XB_DEFINE_KERNEL_M16(xefitq_v4_batch_xmx_m16_generic,   5)

// M in [17..32] (TILE_M = 32)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k2,        0)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k3,        1)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_k4,        2)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_even_le48, 3)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_even_gt48, 4)
XB_DEFINE_KERNEL_M32(xefitq_v4_batch_xmx_m32_generic,   5)
