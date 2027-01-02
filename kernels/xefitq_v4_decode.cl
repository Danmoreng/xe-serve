// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// @parity-family: kroq_decode_verify
//
// XeFITQ-KFC v4.1 (wire_ver=4.0/4.1, XEV4/XEZ4) Xe2 Decode, Speculative Verify,
// Zipf-MCKP Embedding Gather & Rotated LoRA Merge Kernels.
//
// Targets (pure 128-GRF, 0 B spill on bmg_g21 & bmg_g31, 0 FP64 in portable SPIR-V):
//   - Intel Arc Pro B70 / B65 (bmg_g31): 32 Xe-cores, 128-GRF = 2,048 HW threads.
//   - Intel Arc B580 / B60 / B50 (bmg_g21): 20 Xe-cores, 128-GRF = 1,280 HW threads.
//
// Xe2 Silicon Contracts:
//   1. Zero SLM LUTs (zero bank conflicts).
//   2. Zero lane divergence (uniform branches or select/bit-shifts only).
//   3. Zero ushort2 packing (always b0 | (b1 << 16)).
//   4. Cross-lane circular bitstream sharing via sub_group_shuffle_up + broadcast(15).
//   5. Dual K-slices per subgroup in separate FP32 accumulators (bit-exact order).
//   6. Zero-clamp 0x3600 (0.375h) magic-bias Horner FMA -> packed int8x4 DPAS B-operands
//      (0 B SLM, 0 barriers, 0 a0 indirect regs).
//   7. Full 1/8 bpw (and 1/16 bpw) Bresenham fractional schedule (n16 in [24, 96]).
//   8. M=1 vs M=2..16 raw-bit invariance inside DPAS verify kernels.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// ---------------------------------------------------------------------------
// Normative XeTrellis-v4 / EXL3-mul1 Constants (all strictly normal binary16)
// ---------------------------------------------------------------------------
#define EXL3_MUL1_MULT      0x83DCD12Du
#define EXL3_C_H_BITS       0x1EEEu     //  0.00676727294921875h
#define EXL3_D_H_BITS       0xC931u     // -10.3828125h
#define EXL3_C_MUL1_F32     0.00676727294921875f
#define EXL3_D_MUL1_F32     (-10.3828125f)

// Horner cubic_warp(beta=0.02): y = t * fma(c1_h, t*t, c0_h)
#define V4_CUBIC_C0_BITS    0x3B95u     //  0.94775390625h
#define V4_CUBIC_C1_BITS    0x24D9u     //  0.0189361572265625h

// Folded zero-clamp 0x3600 (0.375h = 1536 * 2^-12, ULP = 2^-12) Horner constants
// Guarantees biased result in [0x3581, 0x367F] -> low byte in [-127, +127] for all 1,021 bsums.
#define V4_C0_3600_BITS     0x1F6Cu     //  7.2479248046875e-3h (normal)
#define V4_C1_3600_BITS     0x08BFu     //  1.4483928680419922e-4h (normal)
#define V4_BIAS_3600_BITS   0x3600u     //  0.375h
#define V4_SCALE_3600_F32   0.031926673228f // max_abs(y) / 127 = 4.0546875 / 127

// FP32 magic bias for exact RNE A8 row quantization (ULP = 1.0 in [12582912 - 127, +127])
#define V4_FP32_MAGIC_BIAS  12582912.0f // 0x4B400000

// Orthonormal Hadamard scaling constants
#define V4_INV_SQRT16       0.25f
#define V4_INV_SQRT128      0.08838834764831845f

// Zipf-MCKP (KRZ1 / XEZ4) kernel flag bits (bit-1 suh is unconditionally bit==1 => -1.0f)
#define V4_ZIPF_FLAG_ROW_TIER_NIBBLE4   (1u << 2)
#define V4_ZIPF_FLAG_HAS_ROW_OFFSET     (1u << 3)
#define V4_ZIPF_FLAG_BIT1_SUH           (1u << 4)
#define V4_ZIPF_FLAG_REAL_TRELLIS       (1u << 5)
#define V4_ZIPF_FLAG_USE_H16            (1u << 6)

// ---------------------------------------------------------------------------
// Low-level Bit, Packing, and BF16 Helpers (ZERO ushort2!)
// ---------------------------------------------------------------------------
inline uint v4_load_word_be16(const uint w_le) {
    return rotate(w_le, 16u);
}

inline uint v4_pack_u16_pair(const uint b0, const uint b1) {
    // Callers ensure b0 in [0..65535] (dot_acc_sat max is 0x67FC < 0x10000)
    return b0 | (b1 << 16);
}

inline uint v4_pack4_lo8(const uint a0, const uint a1, const uint a2, const uint a3) {
    return (a0 & 0xFFu)
         | ((a1 & 0xFFu) << 8)
         | ((a2 & 0xFFu) << 16)
         | ((a3 & 0xFFu) << 24);
}

inline ushort v4_f32_to_bf16_rne(const float f) {
    const uint u = as_uint(f);
    const uint round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)((u + round_bias) >> 16);
}

inline float v4_bf16_to_f32(const ushort b) {
    return as_float(((uint)b) << 16);
}

inline float v4_silu_f32(const float x) {
    return x / (1.0f + native_exp(-x));
}

// Bresenham 16-bit fractional step mask for p = n16 & 15 in [0..15]
inline uint v4_bresenham_mask16(const uint p) {
    uint mask = 0u;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        const uint d = (((j + 1u) * p) >> 4) - ((j * p) >> 4);
        mask |= (d << j);
    }
    return mask;
}

// Branchless circular lane-(lane-1) shuffle using sub_group_shuffle_up.
// lane 1..15 receive cur from lane-1; lane 0 receives wrap_lane15 (from lane 15).
inline uint v4_shfl_prev_u32(const uint cur, const uint wrap_lane15, const int lane) {
    const uint up = sub_group_shuffle_up(cur, 1u);
    return select(up, wrap_lane15, lane == 0);
}

inline uint v4_shfl_prev_u16(const uint cur, const uint wrap_lane15, const int lane) {
    const uint up = sub_group_shuffle_up(cur, 1u);
    return select(up, wrap_lane15, lane == 0);
}

// In-subgroup H_16 butterfly (exact, zero SLM, 4 shuffle_xor instructions)
inline float v4_fwht16_lane(float x, const int lane) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x;
}

// In-subgroup H_128 butterfly over 8 elements/lane (zero SLM, exact H_8 x H_16)
inline void v4_fwht128_sg16(float v[8], const int lane) {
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
        v[j] = (a + b) * V4_INV_SQRT128;
        v[j + 4] = (a - b) * V4_INV_SQRT128;
    }
}

// Exact H_8 row butterfly across 8 blocks of 16, scaled by 1/sqrt(128)
inline float v4_h8_row(const float s0, const float s1, const float s2, const float s3,
                       const float s4, const float s5, const float s6, const float s7,
                       const int n_grp) {
    const float a0 = s0 + ((n_grp & 1) ? -s1 : s1);
    const float a1 = s2 + ((n_grp & 1) ? -s3 : s3);
    const float a2 = s4 + ((n_grp & 1) ? -s5 : s5);
    const float a3 = s6 + ((n_grp & 1) ? -s7 : s7);
    const float b0 = a0 + ((n_grp & 2) ? -a1 : a1);
    const float b1 = a2 + ((n_grp & 2) ? -a3 : a3);
    return (b0 + ((n_grp & 4) ? -b1 : b1)) * V4_INV_SQRT128;
}

// ---------------------------------------------------------------------------
// UB-Free Constant-Folding Bitstream State Extractors (MSB-first circular ring)
// ---------------------------------------------------------------------------
// K=4, B=16: r in {28, 24, 20, 16, 12, 8, 4, 0}
inline ushort v4_extract_k4_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 20u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

// K=4, B=18: r in {28, 24, 20, 16, 12, 8, 4, 0}
inline uint v4_extract_k4_b18(const uint cur_be, const uint prev_be, const uint r) {
    return ((r >= 16u)
        ? ((cur_be >> r) | (prev_be << (32u - r)))
        : (cur_be >> r)) & 0x3FFFFu;
}

// K=2, B=16: r in {30, 28, 26, ..., 0} (16 weights per 32-bit word)
inline ushort v4_extract_k2_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 18u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

// Extract a 16-bit circular state ending at end_bit (exclusive, in [1..total_bits])
// from a circular MSB-first uint16 tile stream of total_u16 words.
// Works for all bitrates K in [1.5, 6.0] (n16 in [24, 96]) incl. 1/2, 1/8, 1/16 grids.
inline ushort v4_extract_u16_endbit(
    __global const ushort *__restrict tw16,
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
    // Shift amount = 16 - bit_in is strictly in [1..16] (UB-free)
    return (ushort)(pair >> (16u - bit_in));
}

// ---------------------------------------------------------------------------
// Register-Only Codebook Decode Primitives (ZERO SLM, ZERO ushort2!)
// ---------------------------------------------------------------------------
inline uint v4_bsum_b16_6400(const ushort s) {
#ifdef XEFITQ_PORTABLE_CPU
    const uint p = (uint)s * EXL3_MUL1_MULT;
    return 0x6400u + (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);
#else
    return dot_acc_sat(as_uchar4((uint)s * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
#endif
}

inline uint v4_bsum_b18_6400(const uint s18) {
#ifdef XEFITQ_PORTABLE_CPU
    const uint p = (s18 & 0x3FFFFu) * EXL3_MUL1_MULT;
    return 0x6400u + (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);
#else
    return dot_acc_sat(as_uchar4((s18 & 0x3FFFFu) * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
#endif
}

// 1. Baseline EXL3 3INST pair -> raw (1024 + bsum) in half2 (deferred affine epilogue)
inline half2 v4_pair_raw1024_h2(const ushort s0, const ushort s1) {
    const uint b0 = v4_bsum_b16_6400(s0);
    const uint b1 = v4_bsum_b16_6400(s1);
    return as_half2(v4_pack_u16_pair(b0, b1));
}

// 3. XeTrellis-v4 Horner cubic_warp(0.02) -> exact 0-ULP FP16 half2 (NO ushort2)
inline half2 v4_pair_cubic02_f16(const ushort s0, const ushort s1) {
    const uint b0 = v4_bsum_b16_6400(s0);
    const uint b1 = v4_bsum_b16_6400(s1);
    const half2 c_h  = (half2)(as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)EXL3_D_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    const half2 c0_h = (half2)(as_half((ushort)V4_CUBIC_C0_BITS), as_half((ushort)V4_CUBIC_C0_BITS));
    const half2 c1_h = (half2)(as_half((ushort)V4_CUBIC_C1_BITS), as_half((ushort)V4_CUBIC_C1_BITS));
    const half2 t    = fma(as_half2(v4_pack_u16_pair(b0, b1)), c_h, d_h);
    const half2 t2   = t * t;
    return t * fma(c1_h, t2, c0_h);
}

// Scalar single-state Horner cubic_warp(0.02) -> FP32
inline float v4_scalar_cubic02_f32(const ushort s) {
    const uint b0 = v4_bsum_b16_6400(s);
    const half t  = fma(as_half((ushort)b0), as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    const half y  = t * fma(as_half((ushort)V4_CUBIC_C1_BITS), t * t, as_half((ushort)V4_CUBIC_C0_BITS));
    return (float)y;
}

// 4. XeTrellis-v4 zero-SLM folded 0x3600 magic-bias Horner -> packed uint16 pair
//    Low byte of each 16-bit lane is the exact two's-complement int8 (0 clamp, 0 SLM).
inline uint v4_pair_cubic02_3600_u32(const uint b0, const uint b1) {
    const half2 c_h  = (half2)(as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)EXL3_D_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    const half2 c0_s = (half2)(as_half((ushort)V4_C0_3600_BITS), as_half((ushort)V4_C0_3600_BITS));
    const half2 c1_s = (half2)(as_half((ushort)V4_C1_3600_BITS), as_half((ushort)V4_C1_3600_BITS));
    const half2 bias = (half2)(as_half((ushort)V4_BIAS_3600_BITS), as_half((ushort)V4_BIAS_3600_BITS));
    const half2 t    = fma(as_half2(v4_pack_u16_pair(b0, b1)), c_h, d_h);
    const half2 t2   = t * t;
    const half2 poly = fma(c1_s, t2, c0_s);
    const half2 y_b  = fma(t, poly, bias);
    return as_uint(y_b);
}

// 5. XeTrellis-v4 quad -> packed int8x4 DPAS B-operand (B=16, zero SLM, zero ushort2)
inline int v4_quad_cubic02_3600_i8(const ushort s0, const ushort s1, const ushort s2, const ushort s3) {
    const uint b0 = v4_bsum_b16_6400(s0);
    const uint b1 = v4_bsum_b16_6400(s1);
    const uint b2 = v4_bsum_b16_6400(s2);
    const uint b3 = v4_bsum_b16_6400(s3);
    const uint p0 = v4_pair_cubic02_3600_u32(b0, b1);
    const uint p1 = v4_pair_cubic02_3600_u32(b2, b3);
    return as_int(v4_pack4_lo8(p0, p0 >> 16, p1, p1 >> 16));
}

// 6. B=18 twin (0x3FFFF mask) -> packed int8x4 DPAS B-operand
inline int v4_quad_cubic02_3600_i8_b18(const uint s0, const uint s1, const uint s2, const uint s3) {
    const uint b0 = v4_bsum_b18_6400(s0);
    const uint b1 = v4_bsum_b18_6400(s1);
    const uint b2 = v4_bsum_b18_6400(s2);
    const uint b3 = v4_bsum_b18_6400(s3);
    const uint p0 = v4_pair_cubic02_3600_u32(b0, b1);
    const uint p1 = v4_pair_cubic02_3600_u32(b2, b3);
    return as_int(v4_pack4_lo8(p0, p0 >> 16, p1, p1 >> 16));
}

// Exact FP16 Horner cubic_warp(0.02) from precomputed bsums (supports both B=16 and B=18)
inline half2 v4_pair_cubic02_f16_bsum(const uint b0, const uint b1) {
    const half2 c_h  = (half2)(as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)EXL3_D_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    const half2 c0_h = (half2)(as_half((ushort)V4_CUBIC_C0_BITS), as_half((ushort)V4_CUBIC_C0_BITS));
    const half2 c1_h = (half2)(as_half((ushort)V4_CUBIC_C1_BITS), as_half((ushort)V4_CUBIC_C1_BITS));
    const half2 t    = fma(as_half2(v4_pack_u16_pair(b0, b1)), c_h, d_h);
    const half2 t2   = t * t;
    return t * fma(c1_h, t2, c0_h);
}

// Generic circular 18-bit state extractor (MSB-first uint16 ring, UB-free)
inline uint v4_extract_u16_endbit_b18(
    __global const ushort *__restrict tw16,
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

inline uint v4_extract_bsum_circ(
    __global const ushort *__restrict tw16,
    const uint end_bit,
    const uint total_bits,
    const uint total_u16,
    const int is_b18
) {
    if (is_b18 != 0) {
        return v4_bsum_b18_6400(v4_extract_u16_endbit_b18(tw16, end_bit, total_bits, total_u16));
    }
    return v4_bsum_b16_6400(v4_extract_u16_endbit(tw16, end_bit, total_bits, total_u16));
}

// ---------------------------------------------------------------------------
// Coalesced Tile Load Helpers + Canonical 16x16 Tensor-Core perm_a Accumulator
//
// Canonical KRQ1 layout: W_trel[tiles_k, tiles_n, n16] uint16 where
//   tiles_k = K_pad / 16, tiles_n = N_pad / 16.
// Within each 16x16 tile, trellis step s = lane*16 + j (lane in 0..15, j in 0..15)
// maps to (rk, cn) via perm_a[s]:
//   cg = lane >> 1 (0..7), odd = lane & 1 (0..1), c0 = cg, c1 = cg + 8:
//   j=0..3:   rk = {odd*4+0, odd*4+1, odd*4+8, odd*4+9},   cn = c0 (acc0)
//   j=4..7:   rk = {odd*4+0, odd*4+1, odd*4+8, odd*4+9},   cn = c1 (acc1)
//   j=8..11:  rk = {odd*4+2, odd*4+3, odd*4+10, odd*4+11}, cn = c0 (acc0)
//   j=12..15: rk = {odd*4+2, odd*4+3, odd*4+10, odd*4+11}, cn = c1 (acc1)
// Therefore each lane loads ONLY 8 halfs:
//   xlo = xp[odd*4 + 0..3], xhi = xp[8 + odd*4 + 0..3]
// and accumulates directly into (acc0, acc1) with ZERO SLM, ZERO inner barriers,
// and ZERO sub_group_reduce_add!
// ---------------------------------------------------------------------------
#ifdef XEFITQ_PORTABLE_CPU
#define V4_READ_TILE_K4_PAIR(tw, lane, w0, w1) \
    const uint w0 = v4_load_word_be16((tw)[(lane) * 2 + 0]); \
    const uint w1 = v4_load_word_be16((tw)[(lane) * 2 + 1]);
#define V4_READ_TILE_K2(tw, lane, w0) \
    const uint w0 = v4_load_word_be16((tw)[(lane)]);
#else
#define V4_READ_TILE_K4_PAIR(tw, lane, w0, w1) \
    const uint2 _v4_p2_##w0 = vload2((size_t)(lane), (tw)); \
    const uint w0 = v4_load_word_be16(_v4_p2_##w0.x); \
    const uint w1 = v4_load_word_be16(_v4_p2_##w0.y);
#define V4_READ_TILE_K2(tw, lane, w0) \
    const uint w0 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tw)));
#endif

#define V4_ACCUM_16_STATES(S00,S01,S02,S03,S04,S05,S06,S07,S10,S11,S12,S13,S14,S15,S16,S17, XLO, XHI, ACC0, ACC1) \
    do { \
        half2 _w; \
        _w = v4_pair_cubic02_f16((S00), (S01)); (ACC0) = fma((float)_w.x, (XLO).x, (ACC0)); (ACC0) = fma((float)_w.y, (XLO).y, (ACC0)); \
        _w = v4_pair_cubic02_f16((S02), (S03)); (ACC0) = fma((float)_w.x, (XHI).x, (ACC0)); (ACC0) = fma((float)_w.y, (XHI).y, (ACC0)); \
        _w = v4_pair_cubic02_f16((S04), (S05)); (ACC1) = fma((float)_w.x, (XLO).x, (ACC1)); (ACC1) = fma((float)_w.y, (XLO).y, (ACC1)); \
        _w = v4_pair_cubic02_f16((S06), (S07)); (ACC1) = fma((float)_w.x, (XHI).x, (ACC1)); (ACC1) = fma((float)_w.y, (XHI).y, (ACC1)); \
        _w = v4_pair_cubic02_f16((S10), (S11)); (ACC0) = fma((float)_w.x, (XLO).z, (ACC0)); (ACC0) = fma((float)_w.y, (XLO).w, (ACC0)); \
        _w = v4_pair_cubic02_f16((S12), (S13)); (ACC0) = fma((float)_w.x, (XHI).z, (ACC0)); (ACC0) = fma((float)_w.y, (XHI).w, (ACC0)); \
        _w = v4_pair_cubic02_f16((S14), (S15)); (ACC1) = fma((float)_w.x, (XLO).z, (ACC1)); (ACC1) = fma((float)_w.y, (XLO).w, (ACC1)); \
        _w = v4_pair_cubic02_f16((S16), (S17)); (ACC1) = fma((float)_w.x, (XHI).z, (ACC1)); (ACC1) = fma((float)_w.y, (XHI).w, (ACC1)); \
    } while (0)

// Canonical 16x16 K=4.0 (32 u32/tile = 128 B/tile, coalesced uint2/lane + 1 shuffle)
inline void v4_tile16_accum_k4(
    __global const uint *__restrict tw,
    const float4 xlo, const float4 xhi,
    const int lane,
    float *acc0, float *acc1
) {
    V4_READ_TILE_K4_PAIR(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane);
    float a0 = *acc0, a1 = *acc1;
    V4_ACCUM_16_STATES(
        v4_extract_k4_b16(w0, prev0, 28u), v4_extract_k4_b16(w0, prev0, 24u),
        v4_extract_k4_b16(w0, prev0, 20u), v4_extract_k4_b16(w0, prev0, 16u),
        v4_extract_k4_b16(w0, prev0, 12u), v4_extract_k4_b16(w0, prev0,  8u),
        v4_extract_k4_b16(w0, prev0,  4u), v4_extract_k4_b16(w0, prev0,  0u),
        v4_extract_k4_b16(w1, w0,    28u), v4_extract_k4_b16(w1, w0,    24u),
        v4_extract_k4_b16(w1, w0,    20u), v4_extract_k4_b16(w1, w0,    16u),
        v4_extract_k4_b16(w1, w0,    12u), v4_extract_k4_b16(w1, w0,     8u),
        v4_extract_k4_b16(w1, w0,     4u), v4_extract_k4_b16(w1, w0,     0u),
        xlo, xhi, a0, a1);
    *acc0 = a0; *acc1 = a1;
}

// ===========================================================================
// Optional Micro-Audit Kernels (compiled only with -DXEFITQ_INCLUDE_AUDIT)
// ===========================================================================
#ifdef XEFITQ_INCLUDE_AUDIT
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void xefitq_v4_audit_3inst_k4(
    __global const uint *__restrict trel,
    __global const half *__restrict x_in,
    __global float *__restrict y_out
) {
    const int tile = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    __global const uint *tw = trel + (size_t)tile * 32u;
    V4_READ_TILE_K4_PAIR(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane);
    float acc = 0.0f;
    float asum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint r0 = (uint)(28 - i * 8);
        const uint r1 = r0 - 4u;
        const half2 b0 = v4_pair_raw1024_h2(v4_extract_k4_b16(w0, prev0, r0), v4_extract_k4_b16(w0, prev0, r1));
        const float2 x0 = vload_half2(lane * 8 + i, x_in);
        acc = fma((float)b0.x, x0.x, acc); asum += x0.x;
        acc = fma((float)b0.y, x0.y, acc); asum += x0.y;
        const half2 b1 = v4_pair_raw1024_h2(v4_extract_k4_b16(w1, w0, r0), v4_extract_k4_b16(w1, w0, r1));
        const float2 x1 = vload_half2(lane * 8 + 4 + i, x_in);
        acc = fma((float)b1.x, x1.x, acc); asum += x1.x;
        acc = fma((float)b1.y, x1.y, acc); asum += x1.y;
    }
    const float red = fma(sub_group_reduce_add(acc), EXL3_C_MUL1_F32, sub_group_reduce_add(asum) * EXL3_D_MUL1_F32);
    y_out[tile] = red;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void xefitq_v4_audit_horner_k4(
    __global const uint *__restrict trel,
    __global const half *__restrict x_in,
    __global float *__restrict y_out
) {
    const int tile = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    const int odd  = lane & 1;
    const float4 xlo = vload_half4((size_t)odd, x_in);
    const float4 xhi = vload_half4((size_t)(2 + odd), x_in);
    float a0 = 0.0f, a1 = 0.0f;
    v4_tile16_accum_k4(trel + (size_t)tile * 32u, xlo, xhi, lane, &a0, &a1);
    y_out[tile] = sub_group_reduce_add(a0 + a1);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void xefitq_v4_audit_0x3600_i8_k4(
    __global const uint *__restrict trel,
    __global int *__restrict b_strip_i8
) {
    const int tile = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    __global const uint *tw = trel + (size_t)tile * 32u;
    V4_READ_TILE_K4_PAIR(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane);
    const int q0 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w0, prev0, 28u), v4_extract_k4_b16(w0, prev0, 24u),
        v4_extract_k4_b16(w0, prev0, 20u), v4_extract_k4_b16(w0, prev0, 16u));
    const int q1 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w0, prev0, 12u), v4_extract_k4_b16(w0, prev0, 8u),
        v4_extract_k4_b16(w0, prev0, 4u),  v4_extract_k4_b16(w0, prev0, 0u));
    const int q2 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w1, w0, 28u), v4_extract_k4_b16(w1, w0, 24u),
        v4_extract_k4_b16(w1, w0, 20u), v4_extract_k4_b16(w1, w0, 16u));
    const int q3 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w1, w0, 12u), v4_extract_k4_b16(w1, w0, 8u),
        v4_extract_k4_b16(w1, w0, 4u),  v4_extract_k4_b16(w1, w0, 0u));
    __global int *dst = b_strip_i8 + (size_t)tile * 64u;
    dst[lane * 4 + 0] = q0;
    dst[lane * 4 + 1] = q1;
    dst[lane * 4 + 2] = q2;
    dst[lane * 4 + 3] = q3;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void xefitq_v4_audit_0x3600_i8_b18_k4(
    __global const uint *__restrict trel,
    __global int *__restrict b_strip_i8
) {
    const int tile = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    __global const uint *tw = trel + (size_t)tile * 32u;
    V4_READ_TILE_K4_PAIR(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane);
    const int q0 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w0, prev0, 28u), v4_extract_k4_b18(w0, prev0, 24u),
        v4_extract_k4_b18(w0, prev0, 20u), v4_extract_k4_b18(w0, prev0, 16u));
    const int q1 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w0, prev0, 12u), v4_extract_k4_b18(w0, prev0, 8u),
        v4_extract_k4_b18(w0, prev0, 4u),  v4_extract_k4_b18(w0, prev0, 0u));
    const int q2 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w1, w0, 28u), v4_extract_k4_b18(w1, w0, 24u),
        v4_extract_k4_b18(w1, w0, 20u), v4_extract_k4_b18(w1, w0, 16u));
    const int q3 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w1, w0, 12u), v4_extract_k4_b18(w1, w0, 8u),
        v4_extract_k4_b18(w1, w0, 4u),  v4_extract_k4_b18(w1, w0, 0u));
    __global int *dst = b_strip_i8 + (size_t)tile * 64u;
    dst[lane * 4 + 0] = q0;
    dst[lane * 4 + 1] = q1;
    dst[lane * 4 + 2] = q2;
    dst[lane * 4 + 3] = q3;
}
#endif // XEFITQ_INCLUDE_AUDIT

// ===========================================================================
// (A) M=1 Canonical 16x16 Xe2 XMX DPAS Decode
//     Local=512 (32 SGs = 8 N-tiles x 4 K-slices), Grid=(ceil(N_pad/128), k_splits, 1)
//     - ZERO K-loop barriers and ZERO SLM x-cache: each SG rotates its 128-K block
//       directly into registers (ushort8 xh = 4 GRFs; X_in/Suh are 100% L1 hits).
//     - ZERO dynamic sub_group_shuffle (0 a0.0 indirect GRF regs across all 22 rungs).
//     - 2x/4x tile software pipelining to hide DRAM/L2 latency per subgroup.
//     - Scalar-half Horner cubic_warp + 4x sub_group_shuffle_xor(1) -> DPAS f16xk16.
//     - Optional split-K via gy = k_splits -> Partial[k_splits, N] + splitk epilogue.
// ===========================================================================
inline ushort8 v4_rot_block128_to_u16x8(
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh,
    const int k_base,
    const int K,
    const int use_suh,
    const int h_in_mode,
    const int lane
) {
    if (h_in_mode < 0) {
        if (k_base + 128 <= K) {
#ifdef XEFITQ_PORTABLE_CPU
            return (ushort8)(
                X_in[k_base +  0 + lane], X_in[k_base +  16 + lane],
                X_in[k_base + 32 + lane], X_in[k_base +  48 + lane],
                X_in[k_base + 64 + lane], X_in[k_base +  80 + lane],
                X_in[k_base + 96 + lane], X_in[k_base + 112 + lane]
            );
#else
            return intel_sub_group_block_read_us8(X_in + k_base);
#endif
        }
        ushort8 r = (ushort8)(0);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = k_base + (p << 4) + lane;
            r[p] = (idx < K) ? X_in[idx] : (ushort)0;
        }
        return r;
    }
    float v[8];
    if (k_base + 128 <= K) {
#ifdef XEFITQ_PORTABLE_CPU
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = k_base + (p << 4) + lane;
            float xv = v4_bf16_to_f32(X_in[idx]);
            if (use_suh == 1) xv *= v4_bf16_to_f32(Suh[idx]);
            else if (use_suh == 2) xv *= (float)as_half(Suh[idx]);
            v[p] = xv;
        }
#else
        const ushort8 xr = intel_sub_group_block_read_us8(X_in + k_base);
        const ushort8 sr = (use_suh != 0) ? intel_sub_group_block_read_us8(Suh + k_base) : (ushort8)(0x3F80u);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            float xv = v4_bf16_to_f32(xr[p]);
            if (use_suh == 1) xv *= v4_bf16_to_f32(sr[p]);
            else if (use_suh == 2) xv *= (float)as_half(sr[p]);
            v[p] = xv;
        }
#endif
    } else {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = k_base + (p << 4) + lane;
            if (idx < K) {
                float xv = v4_bf16_to_f32(X_in[idx]);
                if (use_suh == 1) xv *= v4_bf16_to_f32(Suh[idx]);
                else if (use_suh == 2) xv *= (float)as_half(Suh[idx]);
                v[p] = xv;
            } else {
                v[p] = 0.0f;
            }
        }
    }
    if (h_in_mode == 2) {
        v4_fwht128_sg16(v, lane);
    } else if (h_in_mode == 1) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            v[p] = v4_fwht16_lane(v[p], lane) * V4_INV_SQRT16;
        }
    }
    return (ushort8)(
        as_ushort((half)v[0]), as_ushort((half)v[1]),
        as_ushort((half)v[2]), as_ushort((half)v[3]),
        as_ushort((half)v[4]), as_ushort((half)v[5]),
        as_ushort((half)v[6]), as_ushort((half)v[7])
    );
}

inline short v4_sel_xh1(const ushort8 xh, const int p) {
    const short lo = (p < 2) ? ((p == 0) ? (short)xh.s0 : (short)xh.s1)
                             : ((p == 2) ? (short)xh.s2 : (short)xh.s3);
    const short hi = (p < 6) ? ((p == 4) ? (short)xh.s4 : (short)xh.s5)
                             : ((p == 6) ? (short)xh.s6 : (short)xh.s7);
    return (p < 4) ? lo : hi;
}

#define V4_SEL_XH_PAIR(XH, PH, X0, X1) \
    const short X0 = ((PH) == 0) ? (short)(XH).s0 : (((PH) == 1) ? (short)(XH).s2 : (((PH) == 2) ? (short)(XH).s4 : (short)(XH).s6)); \
    const short X1 = ((PH) == 0) ? (short)(XH).s1 : (((PH) == 1) ? (short)(XH).s3 : (((PH) == 2) ? (short)(XH).s5 : (short)(XH).s7));

inline uint v4_bsum_b16_fp32_bias(const ushort s) {
#ifdef XEFITQ_PORTABLE_CPU
    const uint p = (uint)s * EXL3_MUL1_MULT;
    return 0x4B000000u + (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);
#else
    return dot_acc_sat(as_uchar4((uint)s * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x4B000000u);
#endif
}

inline float v4_cubic02_f32_from_s16(const ushort s) {
    const float bf = as_float(v4_bsum_b16_fp32_bias(s));
    const float t  = fma(bf, EXL3_C_MUL1_F32, -56771.453125f);
    return t * fma(0.0189361572265625f, t * t, 0.94775390625f);
}

// 3-op algebraically folded cubic_warp(0.02):
//   t_tilde = fma(bf, ct, dt) = sqrt(c1/c0) * t,  w = alpha * fma(t_tilde, t_tilde * t_tilde, t_tilde)
// Global minimax float32 constants across all 1021 bsum values [0..1020]:
//   max_abs_err = 1.92e-4, rms_err = 7.58e-5 (10x tighter than normative cubic02_f16: max 1.91e-3).
// alpha is folded once into slm_xf in V4_FILL_SLM_XF16 -> 0 inner-loop cost, -1 FP32 mul/weight!
#define V4_FOLD3_C_F32   0.0009569108951836824f
#define V4_FOLD3_D_F32   (-8027.638671875f)
#define V4_FOLD3_ALPHA   6.701884746551514f

inline float v4_cubic02_fold3_f32_from_s16(const ushort s) {
    const float bf = as_float(v4_bsum_b16_fp32_bias(s));
    const float t  = fma(bf, V4_FOLD3_C_F32, V4_FOLD3_D_F32);
    return fma(t, t * t, t);
}

inline ushort v4_ext_64_to_16(const uint hi, const uint lo, const uint sh) {
    if (sh >= 32u) return (ushort)(hi >> (sh - 32u));
    if (sh <= 16u) return (ushort)(lo >> sh);
    return (ushort)((hi << (32u - sh)) | (lo >> sh));
}

#define V4_INIT_CUBIC_LUT(SLM_LUT) do { (void)(SLM_LUT); } while (0)

#define V4_FILL_SLM_XF16(SLM_XF, MY_K0, KS_STEP, J0, J_END, N_KBLK, X_IN, SUH, K, USE_SUH, H_IN_MODE, SG, LANE) \
    do { \
        const int _n_fill = ((J_END) - (J0)) << 2; \
        if ((SG) < _n_fill) { \
            const int _jj = (J0) + ((SG) >> 2); \
            const int _rk = (SG) & 3; \
            const int _kb = (MY_K0) + _jj * (KS_STEP) + _rk; \
            if (_kb < (N_KBLK)) { \
                const ushort8 _xh = v4_rot_block128_to_u16x8((X_IN), (SUH), _kb << 7, (K), (USE_SUH), (H_IN_MODE), (LANE)); \
                __local float *_dst = (SLM_XF)[(SG)]; \
                _dst[  0 + (LANE)] = (float)as_half(_xh.s0) * V4_FOLD3_ALPHA; \
                _dst[ 16 + (LANE)] = (float)as_half(_xh.s1) * V4_FOLD3_ALPHA; \
                _dst[ 32 + (LANE)] = (float)as_half(_xh.s2) * V4_FOLD3_ALPHA; \
                _dst[ 48 + (LANE)] = (float)as_half(_xh.s3) * V4_FOLD3_ALPHA; \
                _dst[ 64 + (LANE)] = (float)as_half(_xh.s4) * V4_FOLD3_ALPHA; \
                _dst[ 80 + (LANE)] = (float)as_half(_xh.s5) * V4_FOLD3_ALPHA; \
                _dst[ 96 + (LANE)] = (float)as_half(_xh.s6) * V4_FOLD3_ALPHA; \
                _dst[112 + (LANE)] = (float)as_half(_xh.s7) * V4_FOLD3_ALPHA; \
            } \
        } \
    } while (0)

#define V4_SLM_ACCUM_16(S00,S01,S02,S03,S04,S05,S06,S07,S10,S11,S12,S13,S14,S15,S16,S17, XP, ACC0, ACC1) \
    do { \
        const float4 _xl = vload4(0, (XP)); \
        const float4 _xh = vload4(2, (XP)); \
        (ACC0) = fma(v4_cubic02_fold3_f32_from_s16((S00)), _xl.x, (ACC0)); \
        (ACC0) = fma(v4_cubic02_fold3_f32_from_s16((S01)), _xl.y, (ACC0)); \
        (ACC0) = fma(v4_cubic02_fold3_f32_from_s16((S02)), _xh.x, (ACC0)); \
        (ACC0) = fma(v4_cubic02_fold3_f32_from_s16((S03)), _xh.y, (ACC0)); \
        (ACC1) = fma(v4_cubic02_fold3_f32_from_s16((S04)), _xl.x, (ACC1)); \
        (ACC1) = fma(v4_cubic02_fold3_f32_from_s16((S05)), _xl.y, (ACC1)); \
        (ACC1) = fma(v4_cubic02_fold3_f32_from_s16((S06)), _xh.x, (ACC1)); \
        (ACC1) = fma(v4_cubic02_fold3_f32_from_s16((S07)), _xh.y, (ACC1)); \
        (ACC0) = fma(v4_cubic02_fold3_f32_from_s16((S10)), _xl.z, (ACC0)); \
        (ACC0) = fma(v4_cubic02_fold3_f32_from_s16((S11)), _xl.w, (ACC0)); \
        (ACC0) = fma(v4_cubic02_fold3_f32_from_s16((S12)), _xh.z, (ACC0)); \
        (ACC0) = fma(v4_cubic02_fold3_f32_from_s16((S13)), _xh.w, (ACC0)); \
        (ACC1) = fma(v4_cubic02_fold3_f32_from_s16((S14)), _xl.z, (ACC1)); \
        (ACC1) = fma(v4_cubic02_fold3_f32_from_s16((S15)), _xl.w, (ACC1)); \
        (ACC1) = fma(v4_cubic02_fold3_f32_from_s16((S16)), _xh.z, (ACC1)); \
        (ACC1) = fma(v4_cubic02_fold3_f32_from_s16((S17)), _xh.w, (ACC1)); \
    } while (0)

#define V4_K2_STEP_SLM(W0, XP, LANE, ACC0, ACC1) \
    do { \
        const uint _k2_prev = v4_shfl_prev_u32((W0), sub_group_broadcast((W0), 15u), (LANE)); \
        V4_SLM_ACCUM_16( \
            v4_extract_k2_b16((W0), _k2_prev, 30u), v4_extract_k2_b16((W0), _k2_prev, 28u), \
            v4_extract_k2_b16((W0), _k2_prev, 26u), v4_extract_k2_b16((W0), _k2_prev, 24u), \
            v4_extract_k2_b16((W0), _k2_prev, 22u), v4_extract_k2_b16((W0), _k2_prev, 20u), \
            v4_extract_k2_b16((W0), _k2_prev, 18u), v4_extract_k2_b16((W0), _k2_prev, 16u), \
            v4_extract_k2_b16((W0), _k2_prev, 14u), v4_extract_k2_b16((W0), _k2_prev, 12u), \
            v4_extract_k2_b16((W0), _k2_prev, 10u), v4_extract_k2_b16((W0), _k2_prev,  8u), \
            v4_extract_k2_b16((W0), _k2_prev,  6u), v4_extract_k2_b16((W0), _k2_prev,  4u), \
            v4_extract_k2_b16((W0), _k2_prev,  2u), v4_extract_k2_b16((W0), _k2_prev,  0u), \
            (XP), (ACC0), (ACC1)); \
    } while (0)

#define V4_K4_STEP_SLM(W0, W1, XP, LANE, ACC0, ACC1) \
    do { \
        const uint _k4_prev = v4_shfl_prev_u32((W1), sub_group_broadcast((W1), 15u), (LANE)); \
        V4_SLM_ACCUM_16( \
            v4_extract_k4_b16((W0), _k4_prev, 28u), v4_extract_k4_b16((W0), _k4_prev, 24u), \
            v4_extract_k4_b16((W0), _k4_prev, 20u), v4_extract_k4_b16((W0), _k4_prev, 16u), \
            v4_extract_k4_b16((W0), _k4_prev, 12u), v4_extract_k4_b16((W0), _k4_prev,  8u), \
            v4_extract_k4_b16((W0), _k4_prev,  4u), v4_extract_k4_b16((W0), _k4_prev,  0u), \
            v4_extract_k4_b16((W1), (W0), 28u), v4_extract_k4_b16((W1), (W0), 24u), \
            v4_extract_k4_b16((W1), (W0), 20u), v4_extract_k4_b16((W1), (W0), 16u), \
            v4_extract_k4_b16((W1), (W0), 12u), v4_extract_k4_b16((W1), (W0),  8u), \
            v4_extract_k4_b16((W1), (W0),  4u), v4_extract_k4_b16((W1), (W0),  0u), \
            (XP), (ACC0), (ACC1)); \
    } while (0)

#ifdef XEFITQ_PORTABLE_CPU
#define V4_READ_TILE_K4_RAW(TW, LANE, V_OUT) \
    const uint2 V_OUT = (uint2)((TW)[(LANE) * 2 + 0], (TW)[(LANE) * 2 + 1])
#define V4_READ_TILE_K3_RAW(TW, P3_OFF, V_OUT) \
    const uint2 V_OUT = (uint2)((TW)[(P3_OFF)], (TW)[(P3_OFF) + 1])
#else
#define V4_READ_TILE_K4_RAW(TW, LANE, V_OUT) \
    const uint2 V_OUT = vload2((size_t)(LANE), (TW))
#define V4_READ_TILE_K3_RAW(TW, P3_OFF, V_OUT) \
    const uint2 V_OUT = vload2(0, (TW) + (P3_OFF))
#endif

// Zero-cross-boundary K=4.0 unpack: m0 = (prev_u3<<16)|u0, m1 = (u1<<16)|u2 -> 1-op shr per state!
#define V4_K4_STEP_SLM_RAW(VA, XP, LANE, ACC0, ACC1) \
    do { \
        const uint _p_le = v4_shfl_prev_u32((VA).y, sub_group_broadcast((VA).y, 15u), (LANE)); \
        const uint _m0   = (_p_le & 0xFFFF0000u) | ((VA).x & 0xFFFFu); \
        const uint _m1   = ((VA).x & 0xFFFF0000u) | ((VA).y & 0xFFFFu); \
        const uint _w0   = v4_load_word_be16((VA).x); \
        const uint _w1   = v4_load_word_be16((VA).y); \
        V4_SLM_ACCUM_16( \
            (ushort)(_m0 >> 12), (ushort)(_m0 >>  8), (ushort)(_m0 >>  4), (ushort)(_w0 >> 16), \
            (ushort)(_w0 >> 12), (ushort)(_w0 >>  8), (ushort)(_w0 >>  4), (ushort)(_w0), \
            (ushort)(_m1 >> 12), (ushort)(_m1 >>  8), (ushort)(_m1 >>  4), (ushort)(_w1 >> 16), \
            (ushort)(_w1 >> 12), (ushort)(_w1 >>  8), (ushort)(_w1 >>  4), (ushort)(_w1), \
            (XP), (ACC0), (ACC1)); \
    } while (0)

// Single-send coalesced vload2 + zero-cross-boundary (hi, mid, lo) K=3.0 unpack!
#define V4_K3_STEP_SLM_RAW(VA, ODD, XP, LANE, ACC0, ACC1) \
    do { \
        const uint _p_le = v4_shfl_prev_u32((VA).y, sub_group_broadcast((VA).y, 15u), (LANE)); \
        const uint _rx   = v4_load_word_be16((VA).x); \
        const uint _ml   = ((VA).x & 0xFFFF0000u) | ((VA).y & 0xFFFFu); \
        const uint _hi   = (ODD) ? _rx : ((_p_le & 0xFFFF0000u) | ((VA).x & 0xFFFFu)); \
        const uint _mid  = (ODD) ? _ml : _rx; \
        const uint _lo   = (ODD) ? v4_load_word_be16((VA).y) : _ml; \
        V4_SLM_ACCUM_16( \
            (ushort)(_hi  >> 13), (ushort)(_hi  >> 10), (ushort)(_hi  >>  7), (ushort)(_hi  >>  4), \
            (ushort)(_hi  >>  1), (ushort)(_mid >> 14), (ushort)(_mid >> 11), (ushort)(_mid >>  8), \
            (ushort)(_mid >>  5), (ushort)(_mid >>  2), (ushort)(_lo  >> 15), (ushort)(_lo  >> 12), \
            (ushort)(_lo  >>  9), (ushort)(_lo  >>  6), (ushort)(_lo  >>  3), (ushort)(_lo), \
            (XP), (ACC0), (ACC1)); \
    } while (0)

#define V4_M1_LUT_EPILOGUE_128(ACC0, ACC1, ODD, WG_N0, N_PAD, N_OUT, SG_N, SG_K, LANE, KS_WG, K_SPLITS, SVH, OUT_BF16, PARTIAL, H_MODE, SLM_RED) \
    do { \
        const float _s0 = (ACC0) + sub_group_shuffle_xor((ACC0), 1); \
        const float _s1 = (ACC1) + sub_group_shuffle_xor((ACC1), 1); \
        const float _acc_comb = ((ODD) == 0) ? _s0 : _s1; \
        V4_M1_DPAS_EPILOGUE_128(_acc_comb, WG_N0, N_PAD, N_OUT, SG_N, SG_K, LANE, KS_WG, K_SPLITS, SVH, OUT_BF16, PARTIAL, H_MODE, SLM_RED); \
    } while (0)

#define V4_M1_DPAS_EPILOGUE_128(ACC, WG_N0, N_PAD, N_OUT, SG_N, SG_K, LANE, KS_WG, K_SPLITS, SVH, OUT_BF16, PARTIAL, H_MODE, SLM_RED) \
    do { \
        const int _mc16 = ((LANE) >> 1) + (((LANE) & 1) << 3); \
        (SLM_RED)[(SG_K)][(SG_N) * 16 + _mc16] = (ACC); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if ((K_SPLITS) > 1) { \
            if ((SG_K) == 0) { \
                const int _c128 = (SG_N) * 16 + (LANE); \
                const int _gn = (WG_N0) + _c128; \
                if (_gn < (N_PAD)) { \
                    const float _sum4 = ((SLM_RED)[0][_c128] + (SLM_RED)[1][_c128]) \
                                      + ((SLM_RED)[2][_c128] + (SLM_RED)[3][_c128]); \
                    (PARTIAL)[(size_t)(KS_WG) * (size_t)(N_PAD) + (size_t)_gn] = _sum4; \
                } \
            } \
        } else if ((H_MODE) == 2) { \
            if ((SG_K) == 0) { \
                const int _c128 = (SG_N) * 16 + (LANE); \
                const float _sum4 = ((SLM_RED)[0][_c128] + (SLM_RED)[1][_c128]) \
                                  + ((SLM_RED)[2][_c128] + (SLM_RED)[3][_c128]); \
                (SLM_RED)[0][_c128] = v4_fwht16_lane(_sum4, (LANE)); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if ((SG_K) == 0) { \
                const float _h128 = v4_h8_row( \
                    (SLM_RED)[0][0 * 16 + (LANE)], (SLM_RED)[0][1 * 16 + (LANE)], \
                    (SLM_RED)[0][2 * 16 + (LANE)], (SLM_RED)[0][3 * 16 + (LANE)], \
                    (SLM_RED)[0][4 * 16 + (LANE)], (SLM_RED)[0][5 * 16 + (LANE)], \
                    (SLM_RED)[0][6 * 16 + (LANE)], (SLM_RED)[0][7 * 16 + (LANE)], (SG_N)); \
                const int _gn = (WG_N0) + (SG_N) * 16 + (LANE); \
                if (_gn < (N_OUT)) { \
                    (OUT_BF16)[_gn] = v4_f32_to_bf16_rne(_h128 * (float)(SVH)[_gn]); \
                } \
            } \
        } else if ((SG_K) == 0) { \
            const int _c128 = (SG_N) * 16 + (LANE); \
            float _v = ((SLM_RED)[0][_c128] + (SLM_RED)[1][_c128]) \
                     + ((SLM_RED)[2][_c128] + (SLM_RED)[3][_c128]); \
            if ((H_MODE) == 1) { \
                _v = v4_fwht16_lane(_v, (LANE)) * V4_INV_SQRT16; \
            } \
            const int _gn = (WG_N0) + _c128; \
            if (_gn < (N_OUT)) { \
                (OUT_BF16)[_gn] = v4_f32_to_bf16_rne(_v * (float)(SVH)[_gn]); \
            } \
        } \
    } while (0)

#define V4_WRAP_U32_IDX(IDX, DELTA, N32) \
    (((IDX) + (DELTA) >= (uint)(N32)) ? ((IDX) + (DELTA) - (uint)(N32)) : ((IDX) + (DELTA)))

// (1) Specialized K=4.0 (32 u32/tile = 128 B/tile, 2-tile pipelined, SLM LUT + direct FMA)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_dec_m1_dual_kslice_k4(
    __global const uint   *__restrict W_trel,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh,
    __global const half   *__restrict Svh,
    __global ushort       *__restrict Out_bf16,
    __global float        *__restrict Partial,
    const int N,
    const int n_out,
    const int K,
    const int use_suh,
    const int h_in_mode,
    const int h_mode
) {
    __local float slm_red[4][128];
    __local float slm_xf[16][128];
    const int wg_n0    = (int)get_group_id(0) * 128;
    if (wg_n0 >= N) return;
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int ks_wg    = (int)get_group_id(1);
    const int k_splits = (int)get_num_groups(1);
    const int sg_n     = sg & 7;
    const int sg_k     = sg >> 3;
    const int odd      = lane & 1;
    const int tiles_n  = N >> 4;
    const int tiles_k  = K >> 4;
    const int tn       = (wg_n0 >> 4) + sg_n;
    const int n_kblk   = (K + 127) >> 7;
    const int ks_step  = k_splits * 4;
    const int my_k0    = ks_wg * 4;
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0;
    const size_t tk_stride = (size_t)tiles_n * 32u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j0 = 0; j0 < n_j; j0 += 4) {
        const int j_end = min(j0 + 4, n_j);
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tn < tiles_n) {
            __attribute__((opencl_unroll_hint(1)))
            for (int j = j0; j < j_end; ++j) {
                const int k_blk = my_k0 + j * ks_step + sg_k;
                if (k_blk < n_kblk) {
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2);
                    const int tk0 = k_blk << 3;
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 32u;
                    if (tk0 + 8 <= tiles_k) {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int ph = 0; ph < 4; ++ph) {
                            __local const float *xp = xp_blk + (ph << 5);
                            V4_READ_TILE_K4_RAW(tw, lane, va);
                            V4_READ_TILE_K4_RAW(tw + tk_stride, lane, vb);
                            tw += 2u * tk_stride;
                            V4_K4_STEP_SLM_RAW(va, xp, lane, acc0, acc1);
                            V4_K4_STEP_SLM_RAW(vb, xp + 16, lane, acc0, acc1);
                        }
                    } else {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int p = 0; p < 8; ++p) {
                            if (tk0 + p < tiles_k) {
                                V4_READ_TILE_K4_RAW(tw, lane, va);
                                V4_K4_STEP_SLM_RAW(va, xp_blk + (p << 4), lane, acc0, acc1);
                                tw += tk_stride;
                            }
                        }
                    }
                }
            }
        }
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE);
    }
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);
}

// (2) Generic all-rung (1/8 & 1/16 bpw Bresenham mask16, n16 in [24, 96], B=16 and B=18)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_dec_m1_dual_kslice(
    __global const ushort *__restrict W_trel,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh,
    __global const half   *__restrict Svh,
    __global ushort       *__restrict Out_bf16,
    __global float        *__restrict Partial,
    const int N,
    const int n_out,
    const int K,
    const int ka,
    const uint frac_mask16,
    const uint total_u16,
    const int is_b18,
    const int use_suh,
    const int h_in_mode,
    const int h_mode
) {
    __local float slm_red[4][128];
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int wg_n0    = (int)get_group_id(0) * 128;
    if (wg_n0 >= N) return;
    const int ks_wg    = (int)get_group_id(1);
    const int k_splits = (int)get_num_groups(1);
    const int sg_n     = sg & 7;
    const int sg_k     = sg >> 3;
    const int odd      = lane & 1;
    const int tiles_n  = N >> 4;
    const int tiles_k  = K >> 4;
    const int tn       = (wg_n0 >> 4) + sg_n;
    const int n_kblk   = (K + 127) >> 7;
    const int ks_glob  = ks_wg * 4 + sg_k;
    const int ks_step  = k_splits * 4;

    const uint total_bits = total_u16 << 4;
    const uint base_bit   = (uint)lane * total_u16;

    float acc = 0.0f;
    if (tn < tiles_n) {
        __attribute__((opencl_unroll_hint(1)))
        for (int k_blk = ks_glob; k_blk < n_kblk; k_blk += ks_step) {
            const ushort8 xh = v4_rot_block128_to_u16x8(X_in, Suh, k_blk << 7, K, use_suh, h_in_mode, lane);
            const int tk0 = k_blk << 3;
            __attribute__((opencl_unroll_hint(1)))
            for (int p = 0; p < 8; ++p) {
                const int tk = tk0 + p;
                if (tk < tiles_k) {
                    const short x0 = v4_sel_xh1(xh, p);
                    __global const ushort *tw = W_trel + ((size_t)tk * (size_t)tiles_n + (size_t)tn) * (size_t)total_u16;
                    uint bit_off = base_bit;
                    int pairs[8];
                    __attribute__((opencl_unroll_hint(1)))
                    for (uint pi = 0u; pi < 8u; ++pi) {
                        bit_off += (uint)ka + ((frac_mask16 >> (pi * 2u + 0u)) & 1u);
                        const uint b0 = v4_extract_bsum_circ(tw, bit_off, total_bits, total_u16, is_b18);
                        bit_off += (uint)ka + ((frac_mask16 >> (pi * 2u + 1u)) & 1u);
                        const uint b1 = v4_extract_bsum_circ(tw, bit_off, total_bits, total_u16, is_b18);
                        pairs[pi] = as_int(v4_pair_cubic02_f16_bsum(b0, b1));
                    }
                    const int r0 = sub_group_shuffle_xor((odd == 0) ? pairs[2] : pairs[0], 1);
                    const int r1 = sub_group_shuffle_xor((odd == 0) ? pairs[6] : pairs[4], 1);
                    const int r2 = sub_group_shuffle_xor((odd == 0) ? pairs[3] : pairs[1], 1);
                    const int r3 = sub_group_shuffle_xor((odd == 0) ? pairs[7] : pairs[5], 1);
#ifdef XEFITQ_PORTABLE_CPU
                    const int b[8] = {
                        (odd == 0) ? pairs[0] : r0, (odd == 0) ? pairs[4] : r1,
                        (odd == 0) ? r0 : pairs[2], (odd == 0) ? r1 : pairs[6],
                        (odd == 0) ? pairs[1] : r2, (odd == 0) ? pairs[5] : r3,
                        (odd == 0) ? r2 : pairs[3], (odd == 0) ? r3 : pairs[7]
                    };
                    #pragma unroll
                    for (int bi = 0; bi < 8; ++bi) {
                        const half2 bh = as_half2(b[bi]);
                        const float xf0 = (float)as_half(sub_group_broadcast(x0, (uint)(bi * 2 + 0)));
                        const float xf1 = (float)as_half(sub_group_broadcast(x0, (uint)(bi * 2 + 1)));
                        acc = fma((float)bh.x, xf0, fma((float)bh.y, xf1, acc));
                    }
#else
                    const int8 bm = (int8)(
                        (odd == 0) ? pairs[0] : r0,
                        (odd == 0) ? pairs[4] : r1,
                        (odd == 0) ? r0 : pairs[2],
                        (odd == 0) ? r1 : pairs[6],
                        (odd == 0) ? pairs[1] : r2,
                        (odd == 0) ? pairs[5] : r3,
                        (odd == 0) ? r2 : pairs[3],
                        (odd == 0) ? r3 : pairs[7]
                    );
                    acc = intel_sub_group_f16_f16_matrix_mad_k16(x0, bm, acc);
#endif
                }
            }
        }
    }
    V4_M1_DPAS_EPILOGUE_128(acc, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);
}

// (2b) Standalone H_128 epilogue (retained for ABI compatibility)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_h128_svh_epilogue(
    __global const float *__restrict DotScratch, // [N]
    __global const half *__restrict Svh,         // [N]
    __global ushort *__restrict Out_bf16,        // [N]
    const int N
) {
    __local float slm_blk[8][16];
    __local float slm_h16[8][16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 128;
    if (n0 >= N) return;
    if (sg < 8) {
        slm_blk[sg][lane] = DotScratch[n0 + sg * 16 + lane];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 8) {
        slm_h16[sg][lane] = v4_fwht16_lane(slm_blk[sg][lane], lane);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 8) {
        const float v = v4_h8_row(
            slm_h16[0][lane], slm_h16[1][lane], slm_h16[2][lane], slm_h16[3][lane],
            slm_h16[4][lane], slm_h16[5][lane], slm_h16[6][lane], slm_h16[7][lane], sg);
        const int row = n0 + sg * 16 + lane;
        Out_bf16[row] = v4_f32_to_bf16_rne(v * (float)Svh[row]);
    }
}

// (2c) Split-K reduction + H_128/H_16/Identity + Svh + n_out guard epilogue
//      Grid: (ceil(N_pad / 128) * 128, 1, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_splitk_h128_epilogue(
    __global const float *__restrict Partial,  // [k_splits, N_pad]
    __global const half  *__restrict Svh,      // [N_pad]
    __global ushort      *__restrict Out_bf16, // [n_out]
    const int N,
    const int n_out,
    const int k_splits,
    const int h_mode
) {
    __local float slm_h16[8][16];
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N) return;
    const int col = wg_n0 + sg * 16 + lane;
    float sum = 0.0f;
    if (col < N) {
        for (int ks = 0; ks < k_splits; ++ks) {
            sum += Partial[(size_t)ks * (size_t)N + (size_t)col];
        }
    }
    if (h_mode == 2) {
        slm_h16[sg][lane] = v4_fwht16_lane(sum, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        const float h128 = v4_h8_row(
            slm_h16[0][lane], slm_h16[1][lane], slm_h16[2][lane], slm_h16[3][lane],
            slm_h16[4][lane], slm_h16[5][lane], slm_h16[6][lane], slm_h16[7][lane], sg);
        if (col < n_out) {
            Out_bf16[col] = v4_f32_to_bf16_rne(h128 * (float)Svh[col]);
        }
    } else {
        if (h_mode == 1) {
            sum = v4_fwht16_lane(sum, lane) * V4_INV_SQRT16;
        }
        if (col < n_out) {
            Out_bf16[col] = v4_f32_to_bf16_rne(sum * (float)Svh[col]);
        }
    }
}

// (3) Specialized K=2.0 (16 u32/tile = 64 B, 4-tile pipelined, SLM LUT + direct FMA)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_dec_m1_dual_kslice_k2(
    __global const uint   *__restrict W_trel,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh,
    __global const half   *__restrict Svh,
    __global ushort       *__restrict Out_bf16,
    __global float        *__restrict Partial,
    const int N, const int n_out, const int K,
    const int use_suh, const int h_in_mode, const int h_mode
) {
    __local float slm_red[4][128];
    __local float slm_xf[16][128];
    const int wg_n0    = (int)get_group_id(0) * 128;
    if (wg_n0 >= N) return;
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int ks_wg    = (int)get_group_id(1);
    const int k_splits = (int)get_num_groups(1);
    const int sg_n     = sg & 7;
    const int sg_k     = sg >> 3;
    const int odd      = lane & 1;
    const int tiles_n  = N >> 4;
    const int tiles_k  = K >> 4;
    const int tn       = (wg_n0 >> 4) + sg_n;
    const int n_kblk   = (K + 127) >> 7;
    const int ks_step  = k_splits * 4;
    const int my_k0    = ks_wg * 4;
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0;
    const size_t tk_stride = (size_t)tiles_n * 16u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j0 = 0; j0 < n_j; j0 += 4) {
        const int j_end = min(j0 + 4, n_j);
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tn < tiles_n) {
            __attribute__((opencl_unroll_hint(1)))
            for (int j = j0; j < j_end; ++j) {
                const int k_blk = my_k0 + j * ks_step + sg_k;
                if (k_blk < n_kblk) {
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2);
                    const int tk0 = k_blk << 3;
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 16u;
                    if (tk0 + 8 <= tiles_k) {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int ph = 0; ph < 2; ++ph) {
                            __local const float *xp = xp_blk + (ph << 6);
                            V4_READ_TILE_K2(tw,                    lane, w0);
                            V4_READ_TILE_K2(tw + 1u * tk_stride,   lane, w1);
                            V4_READ_TILE_K2(tw + 2u * tk_stride,   lane, w2);
                            V4_READ_TILE_K2(tw + 3u * tk_stride,   lane, w3);
                            tw += 4u * tk_stride;
                            V4_K2_STEP_SLM(w0, xp,      lane, acc0, acc1);
                            V4_K2_STEP_SLM(w1, xp + 16, lane, acc0, acc1);
                            V4_K2_STEP_SLM(w2, xp + 32, lane, acc0, acc1);
                            V4_K2_STEP_SLM(w3, xp + 48, lane, acc0, acc1);
                        }
                    } else {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int p = 0; p < 8; ++p) {
                            if (tk0 + p < tiles_k) {
                                V4_READ_TILE_K2(tw, lane, w0);
                                V4_K2_STEP_SLM(w0, xp_blk + (p << 4), lane, acc0, acc1);
                                tw += tk_stride;
                            }
                        }
                    }
                }
            }
        }
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE);
    }
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);
}

// (4) Specialized K=5.0 (80 u16/tile = 160 B, 5 u16/lane + 1 shuffle + direct FMA)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_dec_m1_dual_kslice_k5(
    __global const ushort *__restrict W_trel,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh,
    __global const half   *__restrict Svh,
    __global ushort       *__restrict Out_bf16,
    __global float        *__restrict Partial,
    const int N, const int n_out, const int K,
    const int use_suh, const int h_in_mode, const int h_mode
) {
    __local float slm_red[4][128];
    __local float slm_xf[16][128];
    const int wg_n0    = (int)get_group_id(0) * 128;
    if (wg_n0 >= N) return;
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int ks_wg    = (int)get_group_id(1);
    const int k_splits = (int)get_num_groups(1);
    const int sg_n     = sg & 7;
    const int sg_k     = sg >> 3;
    const int odd      = lane & 1;
    const int tiles_n  = N >> 4;
    const int tiles_k  = K >> 4;
    const int tn       = (wg_n0 >> 4) + sg_n;
    const int n_kblk   = (K + 127) >> 7;
    const int ks_step  = k_splits * 4;
    const int my_k0    = ks_wg * 4;
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0;
    const size_t tk_stride = (size_t)tiles_n * 80u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j0 = 0; j0 < n_j; j0 += 4) {
        const int j_end = min(j0 + 4, n_j);
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tn < tiles_n) {
            __attribute__((opencl_unroll_hint(1)))
            for (int j = j0; j < j_end; ++j) {
                const int k_blk = my_k0 + j * ks_step + sg_k;
                if (k_blk < n_kblk) {
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2);
                    const int tk0 = k_blk << 3;
                    __global const ushort *tw16 = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 80u;
                    __attribute__((opencl_unroll_hint(1)))
                    for (int p = 0; p < 8; ++p) {
                        if (tk0 + p < tiles_k) {
                            const uint u0 = (uint)tw16[lane * 5 + 0];
                            const uint u1 = (uint)tw16[lane * 5 + 1];
                            const uint u2 = (uint)tw16[lane * 5 + 2];
                            const uint u3 = (uint)tw16[lane * 5 + 3];
                            const uint u4 = (uint)tw16[lane * 5 + 4];
                            const uint prev_u = v4_shfl_prev_u16(u4, sub_group_broadcast(u4, 15u), lane);
                            const ulong win0 = ((ulong)prev_u << 48) | ((ulong)u0 << 32) | ((ulong)u1 << 16) | (ulong)u2;
                            const ulong win1 = ((ulong)u1     << 48) | ((ulong)u2 << 32) | ((ulong)u3 << 16) | (ulong)u4;
                            V4_SLM_ACCUM_16(
                                (ushort)(win0 >> 43), (ushort)(win0 >> 38), (ushort)(win0 >> 33), (ushort)(win0 >> 28),
                                (ushort)(win0 >> 23), (ushort)(win0 >> 18), (ushort)(win0 >> 13), (ushort)(win0 >>  8),
                                (ushort)(win1 >> 35), (ushort)(win1 >> 30), (ushort)(win1 >> 25), (ushort)(win1 >> 20),
                                (ushort)(win1 >> 15), (ushort)(win1 >> 10), (ushort)(win1 >>  5), (ushort)(win1 >>  0),
                                xp_blk + (p << 4), acc0, acc1);
                            tw16 += tk_stride;
                        }
                    }
                }
            }
        }
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE);
    }
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);
}

// (5) Direct-L1 Zero-a0.0, Zero-K-Barrier, 2-Tile-Pipelined, Zero-SLM Horner-FMA 1/8-bpw Kernels:
//     - N16 in [24..48] (N32 in [12..24]): direct L1 tw[u0_i..u2_i] (incl. K=3.0!)
//     - N16 in [50..62] (N32 in [25..31]): direct L1 tw[u0_i..u3_i]
#define V4_LE48_STEP_SLM(W0, W1, W2, BOFF, RSH, NZ_MASK, XP, ACC0, ACC1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15) \
    do { \
        const uint _hi = ((W0) << (BOFF)) | (((W1) >> (RSH)) & (NZ_MASK)); \
        const uint _lo = ((W1) << (BOFF)) | (((W2) >> (RSH)) & (NZ_MASK)); \
        V4_SLM_ACCUM_16( \
            v4_ext_64_to_16(_hi, _lo, 48u - (E0)),  v4_ext_64_to_16(_hi, _lo, 48u - (E1)), \
            v4_ext_64_to_16(_hi, _lo, 48u - (E2)),  v4_ext_64_to_16(_hi, _lo, 48u - (E3)), \
            v4_ext_64_to_16(_hi, _lo, 48u - (E4)),  v4_ext_64_to_16(_hi, _lo, 48u - (E5)), \
            v4_ext_64_to_16(_hi, _lo, 48u - (E6)),  v4_ext_64_to_16(_hi, _lo, 48u - (E7)), \
            v4_ext_64_to_16(_hi, _lo, 48u - (E8)),  v4_ext_64_to_16(_hi, _lo, 48u - (E9)), \
            v4_ext_64_to_16(_hi, _lo, 48u - (E10)), v4_ext_64_to_16(_hi, _lo, 48u - (E11)), \
            v4_ext_64_to_16(_hi, _lo, 48u - (E12)), v4_ext_64_to_16(_hi, _lo, 48u - (E13)), \
            v4_ext_64_to_16(_hi, _lo, 48u - (E14)), v4_ext_64_to_16(_hi, _lo, 48u - (E15)), \
            (XP), (ACC0), (ACC1)); \
    } while (0)

#define V4_DEFINE_M1_N16_LE48(KNAME, N16, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1))) \
__kernel void KNAME( \
    __global const uint   *__restrict W_trel, \
    __global const ushort *__restrict X_in, \
    __global const ushort *__restrict Suh, \
    __global const half   *__restrict Svh, \
    __global ushort       *__restrict Out_bf16, \
    __global float        *__restrict Partial, \
    const int N, const int n_out, const int K, \
    const int use_suh, const int h_in_mode, const int h_mode \
) { \
    __local float slm_red[4][128]; \
    __local float slm_xf[16][128]; \
    const int wg_n0    = (int)get_group_id(0) * 128; \
    if (wg_n0 >= N) return; \
    const int sg       = (int)get_sub_group_id(); \
    const int lane     = (int)get_sub_group_local_id(); \
    const int ks_wg    = (int)get_group_id(1); \
    const int k_splits = (int)get_num_groups(1); \
    const int sg_n     = sg & 7; \
    const int sg_k     = sg >> 3; \
    const int odd      = lane & 1; \
    const int tiles_n  = N >> 4; \
    const int tiles_k  = K >> 4; \
    const int tn       = (wg_n0 >> 4) + sg_n; \
    const int n_kblk   = (K + 127) >> 7; \
    const int ks_step  = k_splits * 4; \
    const int my_k0    = ks_wg * 4; \
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0; \
    const uint n32     = (uint)(N16) >> 1; \
    const uint sb      = (lane == 0) ? ((uint)(N16) * 16u - 16u) : ((uint)lane * (uint)(N16) - 16u); \
    const uint u0_i    = sb >> 5; \
    const uint u1_i    = V4_WRAP_U32_IDX(u0_i, 1u, n32); \
    const uint u2_i    = V4_WRAP_U32_IDX(u0_i, 2u, n32); \
    const uint boff    = sb & 31u; \
    const uint rsh     = (32u - boff) & 31u; \
    const uint nz_mask = (uint)(-(int)(boff != 0u)); \
    const size_t tk_stride = (size_t)tiles_n * (size_t)n32; \
    float acc0 = 0.0f, acc1 = 0.0f; \
    for (int j0 = 0; j0 < n_j; j0 += 4) { \
        const int j_end = min(j0 + 4, n_j); \
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (tn < tiles_n) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int j = j0; j < j_end; ++j) { \
                const int k_blk = my_k0 + j * ks_step + sg_k; \
                if (k_blk < n_kblk) { \
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2); \
                    const int tk0 = k_blk << 3; \
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * (size_t)n32; \
                    if (tk0 + 8 <= tiles_k) { \
                        __attribute__((opencl_unroll_hint(1))) \
                        for (int ph = 0; ph < 4; ++ph) { \
                            __local const float *xp = xp_blk + (ph << 5); \
                            __global const uint *twB = tw + tk_stride; \
                            const uint a0 = rotate(tw[u0_i],  16u), a1 = rotate(tw[u1_i],  16u), a2 = rotate(tw[u2_i],  16u); \
                            const uint b0 = rotate(twB[u0_i], 16u), b1 = rotate(twB[u1_i], 16u), b2 = rotate(twB[u2_i], 16u); \
                            tw += 2u * tk_stride; \
                            V4_LE48_STEP_SLM(a0, a1, a2, boff, rsh, nz_mask, xp,      acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                            V4_LE48_STEP_SLM(b0, b1, b2, boff, rsh, nz_mask, xp + 16, acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                        } \
                    } else { \
                        __attribute__((opencl_unroll_hint(1))) \
                        for (int p = 0; p < 8; ++p) { \
                            if (tk0 + p < tiles_k) { \
                                const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u), a2 = rotate(tw[u2_i], 16u); \
                                V4_LE48_STEP_SLM(a0, a1, a2, boff, rsh, nz_mask, xp_blk + (p << 4), acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                                tw += tk_stride; \
                            } \
                        } \
                    } \
                } \
            } \
        } \
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red); \
}

#define V4_50_62_STEP_SLM(W0, W1, W2, W3, BOFF, RSH, NZ_MASK, XP, ACC0, ACC1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15) \
    do { \
        const uint _hi0 = ((W0) << (BOFF)) | (((W1) >> (RSH)) & (NZ_MASK)); \
        const uint _mid = ((W1) << (BOFF)) | (((W2) >> (RSH)) & (NZ_MASK)); \
        const uint _lo1 = ((W2) << (BOFF)) | (((W3) >> (RSH)) & (NZ_MASK)); \
        V4_SLM_ACCUM_16( \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E0)),  v4_ext_64_to_16(_hi0, _mid, 48u - (E1)), \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E2)),  v4_ext_64_to_16(_hi0, _mid, 48u - (E3)), \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E4)),  v4_ext_64_to_16(_hi0, _mid, 48u - (E5)), \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E6)),  v4_ext_64_to_16(_hi0, _mid, 48u - (E7)), \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E8)),  v4_ext_64_to_16(_hi0, _mid, 48u - (E9)), \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E10)), v4_ext_64_to_16(_hi0, _mid, 48u - (E11)), \
            v4_ext_64_to_16(_mid, _lo1, 80u - (E12)), v4_ext_64_to_16(_mid, _lo1, 80u - (E13)), \
            v4_ext_64_to_16(_mid, _lo1, 80u - (E14)), v4_ext_64_to_16(_mid, _lo1, 80u - (E15)), \
            (XP), (ACC0), (ACC1)); \
    } while (0)

#define V4_DEFINE_M1_N16_50_62(KNAME, N16, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1))) \
__kernel void KNAME( \
    __global const uint   *__restrict W_trel, \
    __global const ushort *__restrict X_in, \
    __global const ushort *__restrict Suh, \
    __global const half   *__restrict Svh, \
    __global ushort       *__restrict Out_bf16, \
    __global float        *__restrict Partial, \
    const int N, const int n_out, const int K, \
    const int use_suh, const int h_in_mode, const int h_mode \
) { \
    __local float slm_red[4][128]; \
    __local float slm_xf[16][128]; \
    const int wg_n0    = (int)get_group_id(0) * 128; \
    if (wg_n0 >= N) return; \
    const int sg       = (int)get_sub_group_id(); \
    const int lane     = (int)get_sub_group_local_id(); \
    const int ks_wg    = (int)get_group_id(1); \
    const int k_splits = (int)get_num_groups(1); \
    const int sg_n     = sg & 7; \
    const int sg_k     = sg >> 3; \
    const int odd      = lane & 1; \
    const int tiles_n  = N >> 4; \
    const int tiles_k  = K >> 4; \
    const int tn       = (wg_n0 >> 4) + sg_n; \
    const int n_kblk   = (K + 127) >> 7; \
    const int ks_step  = k_splits * 4; \
    const int my_k0    = ks_wg * 4; \
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0; \
    const uint n32     = (uint)(N16) >> 1; \
    const uint sb      = (lane == 0) ? ((uint)(N16) * 16u - 16u) : ((uint)lane * (uint)(N16) - 16u); \
    const uint u0_i    = sb >> 5; \
    const uint u1_i    = V4_WRAP_U32_IDX(u0_i, 1u, n32); \
    const uint u2_i    = V4_WRAP_U32_IDX(u0_i, 2u, n32); \
    const uint u3_i    = V4_WRAP_U32_IDX(u0_i, 3u, n32); \
    const uint boff    = sb & 31u; \
    const uint rsh     = (32u - boff) & 31u; \
    const uint nz_mask = (uint)(-(int)(boff != 0u)); \
    const size_t tk_stride = (size_t)tiles_n * (size_t)n32; \
    float acc0 = 0.0f, acc1 = 0.0f; \
    for (int j0 = 0; j0 < n_j; j0 += 4) { \
        const int j_end = min(j0 + 4, n_j); \
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (tn < tiles_n) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int j = j0; j < j_end; ++j) { \
                const int k_blk = my_k0 + j * ks_step + sg_k; \
                if (k_blk < n_kblk) { \
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2); \
                    const int tk0 = k_blk << 3; \
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * (size_t)n32; \
                    if (tk0 + 8 <= tiles_k) { \
                        __attribute__((opencl_unroll_hint(1))) \
                        for (int ph = 0; ph < 4; ++ph) { \
                            __local const float *xp = xp_blk + (ph << 5); \
                            __global const uint *twB = tw + tk_stride; \
                            const uint a0 = rotate(tw[u0_i],  16u), a1 = rotate(tw[u1_i],  16u), a2 = rotate(tw[u2_i],  16u), a3 = rotate(tw[u3_i],  16u); \
                            const uint b0 = rotate(twB[u0_i], 16u), b1 = rotate(twB[u1_i], 16u), b2 = rotate(twB[u2_i], 16u), b3 = rotate(twB[u3_i], 16u); \
                            tw += 2u * tk_stride; \
                            V4_50_62_STEP_SLM(a0, a1, a2, a3, boff, rsh, nz_mask, xp,      acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                            V4_50_62_STEP_SLM(b0, b1, b2, b3, boff, rsh, nz_mask, xp + 16, acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                        } \
                    } else { \
                        __attribute__((opencl_unroll_hint(1))) \
                        for (int p = 0; p < 8; ++p) { \
                            if (tk0 + p < tiles_k) { \
                                const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u), a2 = rotate(tw[u2_i], 16u), a3 = rotate(tw[u3_i], 16u); \
                                V4_50_62_STEP_SLM(a0, a1, a2, a3, boff, rsh, nz_mask, xp_blk + (p << 4), acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                                tw += tk_stride; \
                            } \
                        } \
                    } \
                } \
            } \
        } \
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red); \
}

V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k1p5,   24,  1,  3,  4,  6,  7,  9, 10, 12, 13, 15, 16, 18, 19, 21, 22, 24)
V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k1p625, 26,  1,  3,  4,  6,  8,  9, 11, 13, 14, 16, 17, 19, 21, 22, 24, 26)
V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k1p75,  28,  1,  3,  5,  7,  8, 10, 12, 14, 15, 17, 19, 21, 22, 24, 26, 28)
V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k1p875, 30,  1,  3,  5,  7,  9, 11, 13, 15, 16, 18, 20, 22, 24, 26, 28, 30)
V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k2p125, 34,  2,  4,  6,  8, 10, 12, 14, 17, 19, 21, 23, 25, 27, 29, 31, 34)
V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k2p25,  36,  2,  4,  6,  9, 11, 13, 15, 18, 20, 22, 24, 27, 29, 31, 33, 36)
V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k2p375, 38,  2,  4,  7,  9, 11, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 38)
V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k2p5,   40,  2,  5,  7, 10, 12, 15, 17, 20, 22, 25, 27, 30, 32, 35, 37, 40)
V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k2p625, 42,  2,  5,  7, 10, 13, 15, 18, 21, 23, 26, 28, 31, 34, 36, 39, 42)
V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k2p75,  44,  2,  5,  8, 11, 13, 16, 19, 22, 24, 27, 30, 33, 35, 38, 41, 44)
V4_DEFINE_M1_N16_LE48 (xefitq_v4_dec_m1_dual_kslice_k2p875, 46,  2,  5,  8, 11, 14, 17, 20, 23, 25, 28, 31, 34, 37, 40, 43, 46)
// Specialized K=3.0 (24 u32/tile = 96 B): 1x coalesced vload2 + zero-cross-boundary (hi,mid,lo) + 3-op folded cubic!
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_dec_m1_dual_kslice_k3(
    __global const uint   *__restrict W_trel,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh,
    __global const half   *__restrict Svh,
    __global ushort       *__restrict Out_bf16,
    __global float        *__restrict Partial,
    const int N, const int n_out, const int K,
    const int use_suh, const int h_in_mode, const int h_mode
) {
    __local float slm_red[4][128];
    __local float slm_xf[16][128];
    const int wg_n0    = (int)get_group_id(0) * 128;
    if (wg_n0 >= N) return;
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int ks_wg    = (int)get_group_id(1);
    const int k_splits = (int)get_num_groups(1);
    const int sg_n     = sg & 7;
    const int sg_k     = sg >> 3;
    const int odd      = lane & 1;
    const int tiles_n  = N >> 4;
    const int tiles_k  = K >> 4;
    const int tn       = (wg_n0 >> 4) + sg_n;
    const int n_kblk   = (K + 127) >> 7;
    const int ks_step  = k_splits * 4;
    const int my_k0    = ks_wg * 4;
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0;
    const int p3_off   = (lane >> 1) * 3 + odd;
    const size_t tk_stride = (size_t)tiles_n * 24u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j0 = 0; j0 < n_j; j0 += 4) {
        const int j_end = min(j0 + 4, n_j);
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tn < tiles_n) {
            __attribute__((opencl_unroll_hint(1)))
            for (int j = j0; j < j_end; ++j) {
                const int k_blk = my_k0 + j * ks_step + sg_k;
                if (k_blk < n_kblk) {
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2);
                    const int tk0 = k_blk << 3;
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 24u;
                    if (tk0 + 8 <= tiles_k) {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int ph = 0; ph < 4; ++ph) {
                            __local const float *xp = xp_blk + (ph << 5);
                            V4_READ_TILE_K3_RAW(tw, p3_off, va);
                            V4_READ_TILE_K3_RAW(tw + tk_stride, p3_off, vb);
                            tw += 2u * tk_stride;
                            V4_K3_STEP_SLM_RAW(va, odd, xp,      lane, acc0, acc1);
                            V4_K3_STEP_SLM_RAW(vb, odd, xp + 16, lane, acc0, acc1);
                        }
                    } else {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int p = 0; p < 8; ++p) {
                            if (tk0 + p < tiles_k) {
                                V4_READ_TILE_K3_RAW(tw, p3_off, va);
                                V4_K3_STEP_SLM_RAW(va, odd, xp_blk + (p << 4), lane, acc0, acc1);
                                tw += tk_stride;
                            }
                        }
                    }
                }
            }
        }
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE);
    }
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);
}
V4_DEFINE_M1_N16_50_62(xefitq_v4_dec_m1_dual_kslice_k3p125, 50,  3,  6,  9, 12, 15, 18, 21, 25, 28, 31, 34, 37, 40, 43, 46, 50)
V4_DEFINE_M1_N16_50_62(xefitq_v4_dec_m1_dual_kslice_k3p25,  52,  3,  6,  9, 13, 16, 19, 22, 26, 29, 32, 35, 39, 42, 45, 48, 52)
V4_DEFINE_M1_N16_50_62(xefitq_v4_dec_m1_dual_kslice_k3p375, 54,  3,  6, 10, 13, 16, 20, 23, 27, 30, 33, 37, 40, 43, 47, 50, 54)
V4_DEFINE_M1_N16_50_62(xefitq_v4_dec_m1_dual_kslice_k3p5,   56,  3,  7, 10, 14, 17, 21, 24, 28, 31, 35, 38, 42, 45, 49, 52, 56)
V4_DEFINE_M1_N16_50_62(xefitq_v4_dec_m1_dual_kslice_k3p625, 58,  3,  7, 10, 14, 18, 21, 25, 29, 32, 36, 39, 43, 47, 50, 54, 58)
V4_DEFINE_M1_N16_50_62(xefitq_v4_dec_m1_dual_kslice_k3p75,  60,  3,  7, 11, 15, 18, 22, 26, 30, 33, 37, 41, 45, 48, 52, 56, 60)
V4_DEFINE_M1_N16_50_62(xefitq_v4_dec_m1_dual_kslice_k3p875, 62,  3,  7, 11, 15, 19, 23, 27, 31, 34, 38, 42, 46, 50, 54, 58, 62)

#define V4_66_78_STEP_SLM(W0, W1, W2, W3, BOFF, RSH, NZ_MASK, XP, ACC0, ACC1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15) \
    do { \
        const uint _hi0 = ((W0) << (BOFF)) | (((W1) >> (RSH)) & (NZ_MASK)); \
        const uint _mid = ((W1) << (BOFF)) | (((W2) >> (RSH)) & (NZ_MASK)); \
        const uint _lo1 = ((W2) << (BOFF)) | (((W3) >> (RSH)) & (NZ_MASK)); \
        V4_SLM_ACCUM_16( \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E0)),  v4_ext_64_to_16(_hi0, _mid, 48u - (E1)), \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E2)),  v4_ext_64_to_16(_hi0, _mid, 48u - (E3)), \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E4)),  v4_ext_64_to_16(_hi0, _mid, 48u - (E5)), \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E6)),  v4_ext_64_to_16(_hi0, _mid, 48u - (E7)), \
            v4_ext_64_to_16(_hi0, _mid, 48u - (E8)),  v4_ext_64_to_16(_hi0, _mid, 48u - (E9)), \
            v4_ext_64_to_16(_mid, _lo1, 80u - (E10)), v4_ext_64_to_16(_mid, _lo1, 80u - (E11)), \
            v4_ext_64_to_16(_mid, _lo1, 80u - (E12)), v4_ext_64_to_16(_mid, _lo1, 80u - (E13)), \
            v4_ext_64_to_16(_mid, _lo1, 80u - (E14)), v4_ext_64_to_16(_mid, _lo1, 80u - (E15)), \
            (XP), (ACC0), (ACC1)); \
    } while (0)

#define V4_DEFINE_M1_N16_66_78(KNAME, N16, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1))) \
__kernel void KNAME( \
    __global const uint   *__restrict W_trel, \
    __global const ushort *__restrict X_in, \
    __global const ushort *__restrict Suh, \
    __global const half   *__restrict Svh, \
    __global ushort       *__restrict Out_bf16, \
    __global float        *__restrict Partial, \
    const int N, const int n_out, const int K, \
    const int use_suh, const int h_in_mode, const int h_mode \
) { \
    __local float slm_red[4][128]; \
    __local float slm_xf[16][128]; \
    const int wg_n0    = (int)get_group_id(0) * 128; \
    if (wg_n0 >= N) return; \
    const int sg       = (int)get_sub_group_id(); \
    const int lane     = (int)get_sub_group_local_id(); \
    const int ks_wg    = (int)get_group_id(1); \
    const int k_splits = (int)get_num_groups(1); \
    const int sg_n     = sg & 7; \
    const int sg_k     = sg >> 3; \
    const int odd      = lane & 1; \
    const int tiles_n  = N >> 4; \
    const int tiles_k  = K >> 4; \
    const int tn       = (wg_n0 >> 4) + sg_n; \
    const int n_kblk   = (K + 127) >> 7; \
    const int ks_step  = k_splits * 4; \
    const int my_k0    = ks_wg * 4; \
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0; \
    const uint n32     = (uint)(N16) >> 1; \
    const uint sb      = (lane == 0) ? ((uint)(N16) * 16u - 16u) : ((uint)lane * (uint)(N16) - 16u); \
    const uint u0_i    = sb >> 5; \
    const uint u1_i    = V4_WRAP_U32_IDX(u0_i, 1u, n32); \
    const uint u2_i    = V4_WRAP_U32_IDX(u0_i, 2u, n32); \
    const uint u3_i    = V4_WRAP_U32_IDX(u0_i, 3u, n32); \
    const uint boff    = sb & 31u; \
    const uint rsh     = (32u - boff) & 31u; \
    const uint nz_mask = (uint)(-(int)(boff != 0u)); \
    const size_t tk_stride = (size_t)tiles_n * (size_t)n32; \
    float acc0 = 0.0f, acc1 = 0.0f; \
    for (int j0 = 0; j0 < n_j; j0 += 4) { \
        const int j_end = min(j0 + 4, n_j); \
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (tn < tiles_n) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int j = j0; j < j_end; ++j) { \
                const int k_blk = my_k0 + j * ks_step + sg_k; \
                if (k_blk < n_kblk) { \
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2); \
                    const int tk0 = k_blk << 3; \
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * (size_t)n32; \
                    if (tk0 + 8 <= tiles_k) { \
                        __attribute__((opencl_unroll_hint(1))) \
                        for (int ph = 0; ph < 4; ++ph) { \
                            __local const float *xp = xp_blk + (ph << 5); \
                            __global const uint *twB = tw + tk_stride; \
                            const uint a0 = rotate(tw[u0_i],  16u), a1 = rotate(tw[u1_i],  16u), a2 = rotate(tw[u2_i],  16u), a3 = rotate(tw[u3_i],  16u); \
                            const uint b0 = rotate(twB[u0_i], 16u), b1 = rotate(twB[u1_i], 16u), b2 = rotate(twB[u2_i], 16u), b3 = rotate(twB[u3_i], 16u); \
                            tw += 2u * tk_stride; \
                            V4_66_78_STEP_SLM(a0, a1, a2, a3, boff, rsh, nz_mask, xp,      acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                            V4_66_78_STEP_SLM(b0, b1, b2, b3, boff, rsh, nz_mask, xp + 16, acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                        } \
                    } else { \
                        __attribute__((opencl_unroll_hint(1))) \
                        for (int p = 0; p < 8; ++p) { \
                            if (tk0 + p < tiles_k) { \
                                const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u), a2 = rotate(tw[u2_i], 16u), a3 = rotate(tw[u3_i], 16u); \
                                V4_66_78_STEP_SLM(a0, a1, a2, a3, boff, rsh, nz_mask, xp_blk + (p << 4), acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                                tw += tk_stride; \
                            } \
                        } \
                    } \
                } \
            } \
        } \
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red); \
}

V4_DEFINE_M1_N16_66_78(xefitq_v4_dec_m1_dual_kslice_k4p125, 66,  4,  8, 12, 16, 20, 24, 28, 33, 37, 41, 45, 49, 53, 57, 61, 66)
V4_DEFINE_M1_N16_66_78(xefitq_v4_dec_m1_dual_kslice_k4p25,  68,  4,  8, 12, 17, 21, 25, 29, 34, 38, 42, 46, 51, 55, 59, 63, 68)
V4_DEFINE_M1_N16_66_78(xefitq_v4_dec_m1_dual_kslice_k4p375, 70,  4,  8, 13, 17, 21, 26, 30, 35, 39, 43, 48, 52, 56, 61, 65, 70)
V4_DEFINE_M1_N16_66_78(xefitq_v4_dec_m1_dual_kslice_k4p5,   72,  4,  9, 13, 18, 22, 27, 31, 36, 40, 45, 49, 54, 58, 63, 67, 72)
V4_DEFINE_M1_N16_66_78(xefitq_v4_dec_m1_dual_kslice_k4p625, 74,  4,  9, 13, 18, 23, 27, 32, 37, 41, 46, 50, 55, 60, 64, 69, 74)
V4_DEFINE_M1_N16_66_78(xefitq_v4_dec_m1_dual_kslice_k4p75,  76,  4,  9, 14, 19, 23, 28, 33, 38, 42, 47, 52, 57, 61, 66, 71, 76)
V4_DEFINE_M1_N16_66_78(xefitq_v4_dec_m1_dual_kslice_k4p875, 78,  4,  9, 14, 19, 24, 29, 34, 39, 43, 48, 53, 58, 63, 68, 73, 78)

// (5b) Specialized M=1 KroQ decode for n16 in [82..96] even (5.125..6.0 bpw).
//      5 uint32 words shifted by boff -> 4 uint32 words (128-bit window >= 16 + 96).
inline ushort v4_ext_128_to_16(
    const uint w0, const uint w1, const uint w2, const uint w3, const uint e_off
) {
    if (e_off <= 48u) return v4_ext_64_to_16(w0, w1, 48u - e_off);
    if (e_off <= 80u) return v4_ext_64_to_16(w1, w2, 80u - e_off);
    return v4_ext_64_to_16(w2, w3, 112u - e_off);
}

#define V4_82_96_STEP_SLM(W0, W1, W2, W3, W4, BOFF, RSH, NZ_MASK, XP, ACC0, ACC1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15) \
    do { \
        const uint _s0 = ((W0) << (BOFF)) | (((W1) >> (RSH)) & (NZ_MASK)); \
        const uint _s1 = ((W1) << (BOFF)) | (((W2) >> (RSH)) & (NZ_MASK)); \
        const uint _s2 = ((W2) << (BOFF)) | (((W3) >> (RSH)) & (NZ_MASK)); \
        const uint _s3 = ((W3) << (BOFF)) | (((W4) >> (RSH)) & (NZ_MASK)); \
        V4_SLM_ACCUM_16( \
            v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E0)),  v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E1)), \
            v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E2)),  v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E3)), \
            v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E4)),  v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E5)), \
            v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E6)),  v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E7)), \
            v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E8)),  v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E9)), \
            v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E10)), v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E11)), \
            v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E12)), v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E13)), \
            v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E14)), v4_ext_128_to_16(_s0, _s1, _s2, _s3, (E15)), \
            (XP), (ACC0), (ACC1)); \
    } while (0)

#define V4_DEFINE_M1_N16_82_96(KNAME, N16, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1))) \
__kernel void KNAME( \
    __global const uint   *__restrict W_trel, \
    __global const ushort *__restrict X_in, \
    __global const ushort *__restrict Suh, \
    __global const half   *__restrict Svh, \
    __global ushort       *__restrict Out_bf16, \
    __global float        *__restrict Partial, \
    const int N, const int n_out, const int K, \
    const int use_suh, const int h_in_mode, const int h_mode \
) { \
    __local float slm_red[4][128]; \
    __local float slm_xf[16][128]; \
    const int wg_n0    = (int)get_group_id(0) * 128; \
    if (wg_n0 >= N) return; \
    const int sg       = (int)get_sub_group_id(); \
    const int lane     = (int)get_sub_group_local_id(); \
    const int ks_wg    = (int)get_group_id(1); \
    const int k_splits = (int)get_num_groups(1); \
    const int sg_n     = sg & 7; \
    const int sg_k     = sg >> 3; \
    const int odd      = lane & 1; \
    const int tiles_n  = N >> 4; \
    const int tiles_k  = K >> 4; \
    const int tn       = (wg_n0 >> 4) + sg_n; \
    const int n_kblk   = (K + 127) >> 7; \
    const int ks_step  = k_splits * 4; \
    const int my_k0    = ks_wg * 4; \
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0; \
    const uint n32     = (uint)(N16) >> 1; \
    const uint sb      = (lane == 0) ? ((uint)(N16) * 16u - 16u) : ((uint)lane * (uint)(N16) - 16u); \
    const uint u0_i    = sb >> 5; \
    const uint u1_i    = V4_WRAP_U32_IDX(u0_i, 1u, n32); \
    const uint u2_i    = V4_WRAP_U32_IDX(u0_i, 2u, n32); \
    const uint u3_i    = V4_WRAP_U32_IDX(u0_i, 3u, n32); \
    const uint u4_i    = V4_WRAP_U32_IDX(u0_i, 4u, n32); \
    const uint boff    = sb & 31u; \
    const uint rsh     = (32u - boff) & 31u; \
    const uint nz_mask = (uint)(-(int)(boff != 0u)); \
    const size_t tk_stride = (size_t)tiles_n * (size_t)n32; \
    float acc0 = 0.0f, acc1 = 0.0f; \
    for (int j0 = 0; j0 < n_j; j0 += 4) { \
        const int j_end = min(j0 + 4, n_j); \
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (tn < tiles_n) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int j = j0; j < j_end; ++j) { \
                const int k_blk = my_k0 + j * ks_step + sg_k; \
                if (k_blk < n_kblk) { \
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2); \
                    const int tk0 = k_blk << 3; \
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * (size_t)n32; \
                    if (tk0 + 8 <= tiles_k) { \
                        __attribute__((opencl_unroll_hint(1))) \
                        for (int ph = 0; ph < 4; ++ph) { \
                            __local const float *xp = xp_blk + (ph << 5); \
                            __global const uint *twB = tw + tk_stride; \
                            const uint a0 = rotate(tw[u0_i],  16u), a1 = rotate(tw[u1_i],  16u), a2 = rotate(tw[u2_i],  16u), a3 = rotate(tw[u3_i],  16u), a4 = rotate(tw[u4_i],  16u); \
                            const uint b0 = rotate(twB[u0_i], 16u), b1 = rotate(twB[u1_i], 16u), b2 = rotate(twB[u2_i], 16u), b3 = rotate(twB[u3_i], 16u), b4 = rotate(twB[u4_i], 16u); \
                            tw += 2u * tk_stride; \
                            V4_82_96_STEP_SLM(a0, a1, a2, a3, a4, boff, rsh, nz_mask, xp,      acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                            V4_82_96_STEP_SLM(b0, b1, b2, b3, b4, boff, rsh, nz_mask, xp + 16, acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                        } \
                    } else { \
                        __attribute__((opencl_unroll_hint(1))) \
                        for (int p = 0; p < 8; ++p) { \
                            if (tk0 + p < tiles_k) { \
                                const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u), a2 = rotate(tw[u2_i], 16u), a3 = rotate(tw[u3_i], 16u), a4 = rotate(tw[u4_i], 16u); \
                                V4_82_96_STEP_SLM(a0, a1, a2, a3, a4, boff, rsh, nz_mask, xp_blk + (p << 4), acc0, acc1, E0,E1,E2,E3,E4,E5,E6,E7,E8,E9,E10,E11,E12,E13,E14,E15); \
                                tw += tk_stride; \
                            } \
                        } \
                    } \
                } \
            } \
        } \
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red); \
}

V4_DEFINE_M1_N16_82_96(xefitq_v4_dec_m1_dual_kslice_k5p125, 82,  5, 10, 15, 20, 25, 30, 35, 41, 46, 51, 56, 61, 66, 71, 76, 82)
V4_DEFINE_M1_N16_82_96(xefitq_v4_dec_m1_dual_kslice_k5p25,  84,  5, 10, 15, 21, 26, 31, 36, 42, 47, 52, 57, 63, 68, 73, 78, 84)
V4_DEFINE_M1_N16_82_96(xefitq_v4_dec_m1_dual_kslice_k5p375, 86,  5, 10, 16, 21, 26, 32, 37, 43, 48, 53, 59, 64, 69, 75, 80, 86)
V4_DEFINE_M1_N16_82_96(xefitq_v4_dec_m1_dual_kslice_k5p5,   88,  5, 11, 16, 22, 27, 33, 38, 44, 49, 55, 60, 66, 71, 77, 82, 88)
V4_DEFINE_M1_N16_82_96(xefitq_v4_dec_m1_dual_kslice_k5p625, 90,  5, 11, 16, 22, 28, 33, 39, 45, 50, 56, 61, 67, 73, 78, 84, 90)
V4_DEFINE_M1_N16_82_96(xefitq_v4_dec_m1_dual_kslice_k5p75,  92,  5, 11, 17, 23, 28, 34, 40, 46, 51, 57, 63, 69, 74, 80, 86, 92)
V4_DEFINE_M1_N16_82_96(xefitq_v4_dec_m1_dual_kslice_k5p875, 94,  5, 11, 17, 23, 29, 35, 41, 47, 52, 58, 64, 70, 76, 82, 88, 94)
V4_DEFINE_M1_N16_82_96(xefitq_v4_dec_m1_dual_kslice_k6,     96,  6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96)

// ===========================================================================
// (6) M=1 Fused W_gate + W_up + SiLU(gate)*up (canonical [K/16, N/16, 32] uint32)
//     Grid: (N / 16 * 256, 1, 1), Local: (256, 1, 1) (16 SGs = 16 K-slices for 1 N-tile)
// ===========================================================================
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_pair_dec_gateup_silu(
    __global const uint *__restrict W_gate,  // [K/16, N/16, 32] uint32 (K=4.0 fast path)
    __global const uint *__restrict W_up,    // [K/16, N/16, 32] uint32 (K=4.0 fast path)
    __global const half *__restrict x_raw,   // [K]
    __global const half *__restrict suh,     // [K] (may be NULL if apply_in_h16==0)
    __global const half *__restrict Svh_g,   // [N]
    __global const half *__restrict Svh_u,   // [N]
    __global ushort *__restrict Out_bf16,    // [N] = SiLU(gate) * up
    const int N,
    const int K,
    const int apply_in_h16,
    const int apply_out_h16
) {
    __local half  slm_x[256];
    __local float slm_g[16][16];
    __local float slm_u[16][16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tid  = (int)get_local_id(0);
    const int tn   = (int)get_group_id(0);
    const int n0   = tn * 16;
    if (n0 >= N) return;
    const int cg      = lane >> 1;
    const int odd     = lane & 1;
    const int tiles_n = N >> 4;
    const int n_blk   = K >> 8;

    float g_acc0 = 0.0f, g_acc1 = 0.0f;
    float u_acc0 = 0.0f, u_acc1 = 0.0f;

    for (int t = 0; t < n_blk; ++t) {
        const int x_idx = t * 256 + tid;
        float xv = (float)x_raw[x_idx];
        if (apply_in_h16) {
            if (suh != 0) xv *= (float)suh[x_idx];
            xv = v4_fwht16_lane(xv, lane) * V4_INV_SQRT16;
        }
        slm_x[tid] = (half)xv;
        barrier(CLK_LOCAL_MEM_FENCE);

        const int tk = t * 16 + sg;
        const size_t tile_off = ((size_t)tk * (size_t)tiles_n + (size_t)tn) * 32u;
        const int xo = sg * 16 + odd * 4;
        const float4 xlo = (float4)((float)slm_x[xo + 0], (float)slm_x[xo + 1], (float)slm_x[xo + 2], (float)slm_x[xo + 3]);
        const float4 xhi = (float4)((float)slm_x[xo + 8], (float)slm_x[xo + 9], (float)slm_x[xo + 10], (float)slm_x[xo + 11]);
        v4_tile16_accum_k4(W_gate + tile_off, xlo, xhi, lane, &g_acc0, &g_acc1);
        v4_tile16_accum_k4(W_up   + tile_off, xlo, xhi, lane, &u_acc0, &u_acc1);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int my_col = (odd == 0) ? cg : (cg + 8);
    slm_g[sg][my_col] = (odd == 0) ? (g_acc0 + sub_group_shuffle_xor(g_acc0, 1)) : (g_acc1 + sub_group_shuffle_xor(g_acc1, 1));
    slm_u[sg][my_col] = (odd == 0) ? (u_acc0 + sub_group_shuffle_xor(u_acc0, 1)) : (u_acc1 + sub_group_shuffle_xor(u_acc1, 1));
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        float g_dot = 0.0f, u_dot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            g_dot += slm_g[s][lane];
            u_dot += slm_u[s][lane];
        }
        if (apply_out_h16) {
            g_dot = v4_fwht16_lane(g_dot, lane) * V4_INV_SQRT16;
            u_dot = v4_fwht16_lane(u_dot, lane) * V4_INV_SQRT16;
        }
        const float gv = g_dot * (float)Svh_g[n0 + lane];
        const float uv = u_dot * (float)Svh_u[n0 + lane];
        Out_bf16[n0 + lane] = v4_f32_to_bf16_rne(v4_silu_f32(gv) * uv);
    }
}

// ===========================================================================
// (7) M=1 Fused Triple Q+K+V Decode (canonical [K/16, N/16, 32] uint32)
//     Grid: (N_q / 16 * 256, 1, 1), Local: (256, 1, 1)
// ===========================================================================
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_triple_dec_qkv(
    __global const uint *__restrict W_q,     // [K/16, N_q/16,  32]
    __global const uint *__restrict W_k,     // [K/16, N_kv/16, 32]
    __global const uint *__restrict W_v,     // [K/16, N_kv/16, 32]
    __global const half *__restrict x_raw,   // [K]
    __global const half *__restrict suh,     // [K] (may be NULL if apply_in_h16==0)
    __global const half *__restrict Svh_q,   // [N_q]
    __global const half *__restrict Svh_k,   // [N_kv]
    __global const half *__restrict Svh_v,   // [N_kv]
    __global ushort *__restrict Out_q,       // [N_q]
    __global ushort *__restrict Out_k,       // [N_kv]
    __global ushort *__restrict Out_v,       // [N_kv]
    const int N_q,
    const int N_kv,
    const int K,
    const int apply_in_h16,
    const int apply_out_h16
) {
    __local half  slm_x[256];
    __local float slm_q[16][16];
    __local float slm_k[16][16];
    __local float slm_v[16][16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tid  = (int)get_local_id(0);
    const int tn   = (int)get_group_id(0);
    const int n0   = tn * 16;
    if (n0 >= N_q) return;
    const int cg        = lane >> 1;
    const int odd       = lane & 1;
    const int do_kv     = (n0 < N_kv);
    const int tiles_nq  = N_q >> 4;
    const int tiles_nkv = N_kv >> 4;
    const int n_blk     = K >> 8;

    float q_acc0 = 0.0f, q_acc1 = 0.0f;
    float k_acc0 = 0.0f, k_acc1 = 0.0f;
    float v_acc0 = 0.0f, v_acc1 = 0.0f;

    for (int t = 0; t < n_blk; ++t) {
        const int x_idx = t * 256 + tid;
        float xv = (float)x_raw[x_idx];
        if (apply_in_h16) {
            if (suh != 0) xv *= (float)suh[x_idx];
            xv = v4_fwht16_lane(xv, lane) * V4_INV_SQRT16;
        }
        slm_x[tid] = (half)xv;
        barrier(CLK_LOCAL_MEM_FENCE);

        const int tk = t * 16 + sg;
        const int xo = sg * 16 + odd * 4;
        const float4 xlo = (float4)((float)slm_x[xo + 0], (float)slm_x[xo + 1], (float)slm_x[xo + 2], (float)slm_x[xo + 3]);
        const float4 xhi = (float4)((float)slm_x[xo + 8], (float)slm_x[xo + 9], (float)slm_x[xo + 10], (float)slm_x[xo + 11]);
        v4_tile16_accum_k4(W_q + ((size_t)tk * (size_t)tiles_nq + (size_t)tn) * 32u, xlo, xhi, lane, &q_acc0, &q_acc1);
        if (do_kv) {
            const size_t kv_off = ((size_t)tk * (size_t)tiles_nkv + (size_t)tn) * 32u;
            v4_tile16_accum_k4(W_k + kv_off, xlo, xhi, lane, &k_acc0, &k_acc1);
            v4_tile16_accum_k4(W_v + kv_off, xlo, xhi, lane, &v_acc0, &v_acc1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int my_col = (odd == 0) ? cg : (cg + 8);
    slm_q[sg][my_col] = (odd == 0) ? (q_acc0 + sub_group_shuffle_xor(q_acc0, 1)) : (q_acc1 + sub_group_shuffle_xor(q_acc1, 1));
    if (do_kv) {
        slm_k[sg][my_col] = (odd == 0) ? (k_acc0 + sub_group_shuffle_xor(k_acc0, 1)) : (k_acc1 + sub_group_shuffle_xor(k_acc1, 1));
        slm_v[sg][my_col] = (odd == 0) ? (v_acc0 + sub_group_shuffle_xor(v_acc0, 1)) : (v_acc1 + sub_group_shuffle_xor(v_acc1, 1));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        float q_dot = 0.0f, k_dot = 0.0f, v_dot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            q_dot += slm_q[s][lane];
            if (do_kv) { k_dot += slm_k[s][lane]; v_dot += slm_v[s][lane]; }
        }
        if (apply_out_h16) {
            q_dot = v4_fwht16_lane(q_dot, lane) * V4_INV_SQRT16;
            if (do_kv) {
                k_dot = v4_fwht16_lane(k_dot, lane) * V4_INV_SQRT16;
                v_dot = v4_fwht16_lane(v_dot, lane) * V4_INV_SQRT16;
            }
        }
        Out_q[n0 + lane] = v4_f32_to_bf16_rne(q_dot * (float)Svh_q[n0 + lane]);
        if (do_kv) {
            Out_k[n0 + lane] = v4_f32_to_bf16_rne(k_dot * (float)Svh_k[n0 + lane]);
            Out_v[n0 + lane] = v4_f32_to_bf16_rne(v_dot * (float)Svh_v[n0 + lane]);
        }
    }
}

// ===========================================================================
// (7b) M=1 concat-grid pair/triple dual-K-slice decode with in-WG H_128.
//      One launch covers 2 or 3 independently scaled projections that share X.
//      Grid = sum_i ceil(N_i / 128) work-groups; each WG is bit-identical to
//      the matching single-projection dual_kslice kernel (k_splits = 1).
//      Qwen4 KroQ stores distinct suh per part, so each WG rotates X with its
//      own Suh. K=4.0 uses the uint32 K4 unpack; K=3.0 uses the n16=48 path.
// ===========================================================================
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_pair_dec_m1_k4(
    __global const uint   *__restrict W_a,
    __global const uint   *__restrict W_b,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh_a,
    __global const ushort *__restrict Suh_b,
    __global const half   *__restrict Svh_a,
    __global const half   *__restrict Svh_b,
    __global ushort       *__restrict Out_a,
    __global ushort       *__restrict Out_b,
    __global float        *__restrict Partial_a,
    __global float        *__restrict Partial_b,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int K,
    const int use_suh_a, const int use_suh_b,
    const int h_in_mode, const int h_mode,
    const int k_splits_a, const int k_splits_b
) {
    __local float slm_red[4][128];
    __local float slm_xf[16][128];
    const int tiles_a  = N_a >> 7;
    const int gid      = (int)get_group_id(0);
    const int which    = (gid < tiles_a) ? 0 : 1;
    __global const uint   *W_trel = which ? W_b : W_a;
    __global const ushort *Suh    = which ? Suh_b : Suh_a;
    __global const half   *Svh    = which ? Svh_b : Svh_a;
    __global ushort       *Out_bf16 = which ? Out_b : Out_a;
    __global float        *Partial = which ? Partial_b : Partial_a;
    const int N        = which ? N_b : N_a;
    const int n_out    = which ? n_out_b : n_out_a;
    const int use_suh  = which ? use_suh_b : use_suh_a;
    const int wg_n0    = (which ? (gid - tiles_a) : gid) * 128;
    if (wg_n0 >= N) return;
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int ks_wg    = (int)get_group_id(1);
    const int k_splits = which ? k_splits_b : k_splits_a;
    if (ks_wg >= k_splits) return;
    const int sg_n     = sg & 7;
    const int sg_k     = sg >> 3;
    const int odd      = lane & 1;
    const int tiles_n  = N >> 4;
    const int tiles_k  = K >> 4;
    const int tn       = (wg_n0 >> 4) + sg_n;
    const int n_kblk   = (K + 127) >> 7;
    const int ks_step  = k_splits * 4;
    const int my_k0    = ks_wg * 4;
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0;
    const size_t tk_stride = (size_t)tiles_n * 32u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j0 = 0; j0 < n_j; j0 += 4) {
        const int j_end = min(j0 + 4, n_j);
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tn < tiles_n) {
            __attribute__((opencl_unroll_hint(1)))
            for (int j = j0; j < j_end; ++j) {
                const int k_blk = my_k0 + j * ks_step + sg_k;
                if (k_blk < n_kblk) {
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2);
                    const int tk0 = k_blk << 3;
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 32u;
                    if (tk0 + 8 <= tiles_k) {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int ph = 0; ph < 4; ++ph) {
                            __local const float *xp = xp_blk + (ph << 5);
                            V4_READ_TILE_K4_RAW(tw, lane, va);
                            V4_READ_TILE_K4_RAW(tw + tk_stride, lane, vb);
                            tw += 2u * tk_stride;
                            V4_K4_STEP_SLM_RAW(va, xp, lane, acc0, acc1);
                            V4_K4_STEP_SLM_RAW(vb, xp + 16, lane, acc0, acc1);
                        }
                    } else {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int p = 0; p < 8; ++p) {
                            if (tk0 + p < tiles_k) {
                                V4_READ_TILE_K4_RAW(tw, lane, va);
                                V4_K4_STEP_SLM_RAW(va, xp_blk + (p << 4), lane, acc0, acc1);
                                tw += tk_stride;
                            }
                        }
                    }
                }
            }
        }
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE);
    }
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_triple_dec_m1_k4(
    __global const uint   *__restrict W_a,
    __global const uint   *__restrict W_b,
    __global const uint   *__restrict W_c,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh_a,
    __global const ushort *__restrict Suh_b,
    __global const ushort *__restrict Suh_c,
    __global const half   *__restrict Svh_a,
    __global const half   *__restrict Svh_b,
    __global const half   *__restrict Svh_c,
    __global ushort       *__restrict Out_a,
    __global ushort       *__restrict Out_b,
    __global ushort       *__restrict Out_c,
    __global float        *__restrict Partial_a,
    __global float        *__restrict Partial_b,
    __global float        *__restrict Partial_c,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int N_c, const int n_out_c,
    const int K,
    const int use_suh_a, const int use_suh_b, const int use_suh_c,
    const int h_in_mode, const int h_mode,
    const int k_splits_a, const int k_splits_b, const int k_splits_c
) {
    __local float slm_red[4][128];
    __local float slm_xf[16][128];
    const int tiles_a  = N_a >> 7;
    const int tiles_b  = N_b >> 7;
    const int gid      = (int)get_group_id(0);
    const int which    = (gid < tiles_a) ? 0 : ((gid < tiles_a + tiles_b) ? 1 : 2);
    __global const uint   *W_trel = (which == 0) ? W_a : ((which == 1) ? W_b : W_c);
    __global const ushort *Suh    = (which == 0) ? Suh_a : ((which == 1) ? Suh_b : Suh_c);
    __global const half   *Svh    = (which == 0) ? Svh_a : ((which == 1) ? Svh_b : Svh_c);
    __global ushort       *Out_bf16 = (which == 0) ? Out_a : ((which == 1) ? Out_b : Out_c);
    __global float        *Partial = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : Partial_c);
    const int N        = (which == 0) ? N_a : ((which == 1) ? N_b : N_c);
    const int n_out    = (which == 0) ? n_out_a : ((which == 1) ? n_out_b : n_out_c);
    const int use_suh  = (which == 0) ? use_suh_a : ((which == 1) ? use_suh_b : use_suh_c);
    const int local_gid = (which == 0) ? gid : ((which == 1) ? (gid - tiles_a) : (gid - tiles_a - tiles_b));
    const int wg_n0    = local_gid * 128;
    if (wg_n0 >= N) return;
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int ks_wg    = (int)get_group_id(1);
    const int k_splits = (which == 0) ? k_splits_a : ((which == 1) ? k_splits_b : k_splits_c);
    if (ks_wg >= k_splits) return;
    const int sg_n     = sg & 7;
    const int sg_k     = sg >> 3;
    const int odd      = lane & 1;
    const int tiles_n  = N >> 4;
    const int tiles_k  = K >> 4;
    const int tn       = (wg_n0 >> 4) + sg_n;
    const int n_kblk   = (K + 127) >> 7;
    const int ks_step  = k_splits * 4;
    const int my_k0    = ks_wg * 4;
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0;
    const size_t tk_stride = (size_t)tiles_n * 32u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j0 = 0; j0 < n_j; j0 += 4) {
        const int j_end = min(j0 + 4, n_j);
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tn < tiles_n) {
            __attribute__((opencl_unroll_hint(1)))
            for (int j = j0; j < j_end; ++j) {
                const int k_blk = my_k0 + j * ks_step + sg_k;
                if (k_blk < n_kblk) {
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2);
                    const int tk0 = k_blk << 3;
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 32u;
                    if (tk0 + 8 <= tiles_k) {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int ph = 0; ph < 4; ++ph) {
                            __local const float *xp = xp_blk + (ph << 5);
                            V4_READ_TILE_K4_RAW(tw, lane, va);
                            V4_READ_TILE_K4_RAW(tw + tk_stride, lane, vb);
                            tw += 2u * tk_stride;
                            V4_K4_STEP_SLM_RAW(va, xp, lane, acc0, acc1);
                            V4_K4_STEP_SLM_RAW(vb, xp + 16, lane, acc0, acc1);
                        }
                    } else {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int p = 0; p < 8; ++p) {
                            if (tk0 + p < tiles_k) {
                                V4_READ_TILE_K4_RAW(tw, lane, va);
                                V4_K4_STEP_SLM_RAW(va, xp_blk + (p << 4), lane, acc0, acc1);
                                tw += tk_stride;
                            }
                        }
                    }
                }
            }
        }
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE);
    }
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);
}

#define V4_PAIR_TRIPLE_K3_SELECT_PAIR \
    const int tiles_a  = N_a >> 7; \
    const int gid      = (int)get_group_id(0); \
    const int which    = (gid < tiles_a) ? 0 : 1; \
    __global const uint   *W_trel = which ? W_b : W_a; \
    __global const ushort *Suh    = which ? Suh_b : Suh_a; \
    __global const half   *Svh    = which ? Svh_b : Svh_a; \
    __global ushort       *Out_bf16 = which ? Out_b : Out_a; \
    __global float        *Partial = which ? Partial_b : Partial_a; \
    const int N        = which ? N_b : N_a; \
    const int n_out    = which ? n_out_b : n_out_a; \
    const int use_suh  = which ? use_suh_b : use_suh_a; \
    const int wg_n0    = (which ? (gid - tiles_a) : gid) * 128; \
    const int k_splits = which ? k_splits_b : k_splits_a;

#define V4_K3_M1_BODY_WITH_KS(KS_WG_EXPR) \
    if (wg_n0 >= N) return; \
    const int sg       = (int)get_sub_group_id(); \
    const int lane     = (int)get_sub_group_local_id(); \
    const int ks_wg    = (KS_WG_EXPR); \
    if (ks_wg >= k_splits) return; \
    const int sg_n     = sg & 7; \
    const int sg_k     = sg >> 3; \
    const int odd      = lane & 1; \
    const int tiles_n  = N >> 4; \
    const int tiles_k  = K >> 4; \
    const int tn       = (wg_n0 >> 4) + sg_n; \
    const int n_kblk   = (K + 127) >> 7; \
    const int ks_step  = k_splits * 4; \
    const int my_k0    = ks_wg * 4; \
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0; \
    const int p3_off   = (lane >> 1) * 3 + odd; \
    const size_t tk_stride = (size_t)tiles_n * 24u; \
    float acc0 = 0.0f, acc1 = 0.0f; \
    for (int j0 = 0; j0 < n_j; j0 += 4) { \
        const int j_end = min(j0 + 4, n_j); \
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (tn < tiles_n) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int j = j0; j < j_end; ++j) { \
                const int k_blk = my_k0 + j * ks_step + sg_k; \
                if (k_blk < n_kblk) { \
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2); \
                    const int tk0 = k_blk << 3; \
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 24u; \
                    if (tk0 + 8 <= tiles_k) { \
                        __attribute__((opencl_unroll_hint(1))) \
                        for (int ph = 0; ph < 4; ++ph) { \
                            __local const float *xp = xp_blk + (ph << 5); \
                            V4_READ_TILE_K3_RAW(tw, p3_off, va); \
                            V4_READ_TILE_K3_RAW(tw + tk_stride, p3_off, vb); \
                            tw += 2u * tk_stride; \
                            V4_K3_STEP_SLM_RAW(va, odd, xp,      lane, acc0, acc1); \
                            V4_K3_STEP_SLM_RAW(vb, odd, xp + 16, lane, acc0, acc1); \
                        } \
                    } else { \
                        __attribute__((opencl_unroll_hint(1))) \
                        for (int p = 0; p < 8; ++p) { \
                            if (tk0 + p < tiles_k) { \
                                V4_READ_TILE_K3_RAW(tw, p3_off, va); \
                                V4_K3_STEP_SLM_RAW(va, odd, xp_blk + (p << 4), lane, acc0, acc1); \
                                tw += tk_stride; \
                            } \
                        } \
                    } \
                } \
            } \
        } \
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);

#define V4_K3_M1_BODY V4_K3_M1_BODY_WITH_KS((int)get_group_id(1))

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_pair_dec_m1_k3(
    __global const uint   *__restrict W_a,
    __global const uint   *__restrict W_b,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh_a,
    __global const ushort *__restrict Suh_b,
    __global const half   *__restrict Svh_a,
    __global const half   *__restrict Svh_b,
    __global ushort       *__restrict Out_a,
    __global ushort       *__restrict Out_b,
    __global float        *__restrict Partial_a,
    __global float        *__restrict Partial_b,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int K,
    const int use_suh_a, const int use_suh_b,
    const int h_in_mode, const int h_mode,
    const int k_splits_a, const int k_splits_b
) {
    __local float slm_red[4][128];
    __local float slm_xf[16][128];
    V4_PAIR_TRIPLE_K3_SELECT_PAIR
    V4_K3_M1_BODY
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_triple_dec_m1_k3(
    __global const uint   *__restrict W_a,
    __global const uint   *__restrict W_b,
    __global const uint   *__restrict W_c,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh_a,
    __global const ushort *__restrict Suh_b,
    __global const ushort *__restrict Suh_c,
    __global const half   *__restrict Svh_a,
    __global const half   *__restrict Svh_b,
    __global const half   *__restrict Svh_c,
    __global ushort       *__restrict Out_a,
    __global ushort       *__restrict Out_b,
    __global ushort       *__restrict Out_c,
    __global float        *__restrict Partial_a,
    __global float        *__restrict Partial_b,
    __global float        *__restrict Partial_c,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int N_c, const int n_out_c,
    const int K,
    const int use_suh_a, const int use_suh_b, const int use_suh_c,
    const int h_in_mode, const int h_mode,
    const int k_splits_a, const int k_splits_b, const int k_splits_c
) {
    __local float slm_red[4][128];
    __local float slm_xf[16][128];
    const int tiles_a  = N_a >> 7;
    const int tiles_b  = N_b >> 7;
    const int gid      = (int)get_group_id(0);
    const int which    = (gid < tiles_a) ? 0 : ((gid < tiles_a + tiles_b) ? 1 : 2);
    __global const uint   *W_trel = (which == 0) ? W_a : ((which == 1) ? W_b : W_c);
    __global const ushort *Suh    = (which == 0) ? Suh_a : ((which == 1) ? Suh_b : Suh_c);
    __global const half   *Svh    = (which == 0) ? Svh_a : ((which == 1) ? Svh_b : Svh_c);
    __global ushort       *Out_bf16 = (which == 0) ? Out_a : ((which == 1) ? Out_b : Out_c);
    __global float        *Partial = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : Partial_c);
    const int N        = (which == 0) ? N_a : ((which == 1) ? N_b : N_c);
    const int n_out    = (which == 0) ? n_out_a : ((which == 1) ? n_out_b : n_out_c);
    const int use_suh  = (which == 0) ? use_suh_a : ((which == 1) ? use_suh_b : use_suh_c);
    const int local_gid = (which == 0) ? gid : ((which == 1) ? (gid - tiles_a) : (gid - tiles_a - tiles_b));
    const int wg_n0    = local_gid * 128;
    const int k_splits = (which == 0) ? k_splits_a : ((which == 1) ? k_splits_b : k_splits_c);
    V4_K3_M1_BODY
}

// ---------------------------------------------------------------------------
// Packed 4-way fused M=1 decode (Q+Gate+K+V for Muse-30B-KroQ):
//   1D packed grid gx = tiles_a*ks_a + tiles_b*ks_b + tiles_c*ks_c + tiles_d*ks_d, gy = 1.
//   ZERO idle work-groups! For Muse Q(4096,ks=2)+Gate(4096,ks=2)+K(512,ks=8)+V(512,ks=8):
//   64 + 64 + 32 + 32 = 192 WGs = 3.000 full waves on 64-slot B70!
// ---------------------------------------------------------------------------
#define V4_QUAD_PACKED_SELECT \
    const int tiles_a = N_a >> 7; \
    const int tiles_b = N_b >> 7; \
    const int tiles_c = N_c >> 7; \
    const int tiles_d = N_d >> 7; \
    const int w_a = tiles_a * k_splits_a; \
    const int w_b = tiles_b * k_splits_b; \
    const int w_c = tiles_c * k_splits_c; \
    const int wg  = (int)get_group_id(0); \
    const int which = (wg < w_a) ? 0 : ((wg < w_a + w_b) ? 1 : ((wg < w_a + w_b + w_c) ? 2 : 3)); \
    const int loc   = (which == 0) ? wg : ((which == 1) ? (wg - w_a) : ((which == 2) ? (wg - w_a - w_b) : (wg - w_a - w_b - w_c))); \
    const int tiles_p  = (which == 0) ? tiles_a : ((which == 1) ? tiles_b : ((which == 2) ? tiles_c : tiles_d)); \
    const int k_splits = (which == 0) ? k_splits_a : ((which == 1) ? k_splits_b : ((which == 2) ? k_splits_c : k_splits_d)); \
    const int ks_wg_p  = loc / tiles_p; \
    const int local_gid = loc - ks_wg_p * tiles_p; \
    __global const uint   *W_trel   = (which == 0) ? W_a   : ((which == 1) ? W_b   : ((which == 2) ? W_c   : W_d)); \
    __global const ushort *Suh      = (which == 0) ? Suh_a : ((which == 1) ? Suh_b : ((which == 2) ? Suh_c : Suh_d)); \
    __global const half   *Svh      = (which == 0) ? Svh_a : ((which == 1) ? Svh_b : ((which == 2) ? Svh_c : Svh_d)); \
    __global ushort       *Out_bf16 = (which == 0) ? Out_a : ((which == 1) ? Out_b : ((which == 2) ? Out_c : Out_d)); \
    __global float        *Partial  = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : ((which == 2) ? Partial_c : Partial_d)); \
    const int N       = (which == 0) ? N_a : ((which == 1) ? N_b : ((which == 2) ? N_c : N_d)); \
    const int n_out   = (which == 0) ? n_out_a : ((which == 1) ? n_out_b : ((which == 2) ? n_out_c : n_out_d)); \
    const int use_suh = (which == 0) ? use_suh_a : ((which == 1) ? use_suh_b : ((which == 2) ? use_suh_c : use_suh_d)); \
    const int wg_n0   = local_gid * 128;

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_quad_dec_m1_k4(
    __global const uint   *__restrict W_a,
    __global const uint   *__restrict W_b,
    __global const uint   *__restrict W_c,
    __global const uint   *__restrict W_d,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh_a,
    __global const ushort *__restrict Suh_b,
    __global const ushort *__restrict Suh_c,
    __global const ushort *__restrict Suh_d,
    __global const half   *__restrict Svh_a,
    __global const half   *__restrict Svh_b,
    __global const half   *__restrict Svh_c,
    __global const half   *__restrict Svh_d,
    __global ushort       *__restrict Out_a,
    __global ushort       *__restrict Out_b,
    __global ushort       *__restrict Out_c,
    __global ushort       *__restrict Out_d,
    __global float        *__restrict Partial_a,
    __global float        *__restrict Partial_b,
    __global float        *__restrict Partial_c,
    __global float        *__restrict Partial_d,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int N_c, const int n_out_c,
    const int N_d, const int n_out_d,
    const int K,
    const int use_suh_a, const int use_suh_b, const int use_suh_c, const int use_suh_d,
    const int h_in_mode, const int h_mode,
    const int k_splits_a, const int k_splits_b, const int k_splits_c, const int k_splits_d
) {
    __local float slm_red[4][128];
    __local float slm_xf[16][128];
    V4_QUAD_PACKED_SELECT
    if (wg_n0 >= N || ks_wg_p >= k_splits) return;
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int ks_wg    = ks_wg_p;
    const int sg_n     = sg & 7;
    const int sg_k     = sg >> 3;
    const int odd      = lane & 1;
    const int tiles_n  = N >> 4;
    const int tiles_k  = K >> 4;
    const int tn       = (wg_n0 >> 4) + sg_n;
    const int n_kblk   = (K + 127) >> 7;
    const int ks_step  = k_splits * 4;
    const int my_k0    = ks_wg * 4;
    const int n_j      = (n_kblk > my_k0) ? (((n_kblk - my_k0) + ks_step - 1) / ks_step) : 0;
    const size_t tk_stride = (size_t)tiles_n * 32u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j0 = 0; j0 < n_j; j0 += 4) {
        const int j_end = min(j0 + 4, n_j);
        V4_FILL_SLM_XF16(slm_xf, my_k0, ks_step, j0, j_end, n_kblk, X_in, Suh, K, use_suh, h_in_mode, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tn < tiles_n) {
            __attribute__((opencl_unroll_hint(1)))
            for (int j = j0; j < j_end; ++j) {
                const int k_blk = my_k0 + j * ks_step + sg_k;
                if (k_blk < n_kblk) {
                    __local const float *xp_blk = slm_xf[((j - j0) << 2) + sg_k] + (odd << 2);
                    const int tk0 = k_blk << 3;
                    __global const uint *tw = W_trel + ((size_t)tk0 * (size_t)tiles_n + (size_t)tn) * 32u;
                    if (tk0 + 8 <= tiles_k) {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int ph = 0; ph < 4; ++ph) {
                            __local const float *xp = xp_blk + (ph << 5);
                            V4_READ_TILE_K4_RAW(tw, lane, va);
                            V4_READ_TILE_K4_RAW(tw + tk_stride, lane, vb);
                            tw += 2u * tk_stride;
                            V4_K4_STEP_SLM_RAW(va, xp, lane, acc0, acc1);
                            V4_K4_STEP_SLM_RAW(vb, xp + 16, lane, acc0, acc1);
                        }
                    } else {
                        __attribute__((opencl_unroll_hint(1)))
                        for (int p = 0; p < 8; ++p) {
                            if (tk0 + p < tiles_k) {
                                V4_READ_TILE_K4_RAW(tw, lane, va);
                                V4_K4_STEP_SLM_RAW(va, xp_blk + (p << 4), lane, acc0, acc1);
                                tw += tk_stride;
                            }
                        }
                    }
                }
            }
        }
        if (j_end < n_j) barrier(CLK_LOCAL_MEM_FENCE);
    }
    V4_M1_LUT_EPILOGUE_128(acc0, acc1, odd, wg_n0, N, n_out, sg_n, sg_k, lane, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_quad_dec_m1_k3(
    __global const uint   *__restrict W_a,
    __global const uint   *__restrict W_b,
    __global const uint   *__restrict W_c,
    __global const uint   *__restrict W_d,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh_a,
    __global const ushort *__restrict Suh_b,
    __global const ushort *__restrict Suh_c,
    __global const ushort *__restrict Suh_d,
    __global const half   *__restrict Svh_a,
    __global const half   *__restrict Svh_b,
    __global const half   *__restrict Svh_c,
    __global const half   *__restrict Svh_d,
    __global ushort       *__restrict Out_a,
    __global ushort       *__restrict Out_b,
    __global ushort       *__restrict Out_c,
    __global ushort       *__restrict Out_d,
    __global float        *__restrict Partial_a,
    __global float        *__restrict Partial_b,
    __global float        *__restrict Partial_c,
    __global float        *__restrict Partial_d,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int N_c, const int n_out_c,
    const int N_d, const int n_out_d,
    const int K,
    const int use_suh_a, const int use_suh_b, const int use_suh_c, const int use_suh_d,
    const int h_in_mode, const int h_mode,
    const int k_splits_a, const int k_splits_b, const int k_splits_c, const int k_splits_d
) {
    __local float slm_red[4][128];
    __local float slm_xf[16][128];
    V4_QUAD_PACKED_SELECT
    V4_K3_M1_BODY_WITH_KS(ks_wg_p)
}

// Single-launch fused split-K H_128 epilogue for up to 4 projections (Q+Gate+K+V).
// Launch gx = t_a + t_b + t_c + t_d where t_p = (k_splits_p > 1) ? (N_p >> 7) : 0, Local = 128.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_quad_splitk_h128_epilogue(
    __global const float *__restrict Partial_a,
    __global const float *__restrict Partial_b,
    __global const float *__restrict Partial_c,
    __global const float *__restrict Partial_d,
    __global const half  *__restrict Svh_a,
    __global const half  *__restrict Svh_b,
    __global const half  *__restrict Svh_c,
    __global const half  *__restrict Svh_d,
    __global ushort      *__restrict Out_a,
    __global ushort      *__restrict Out_b,
    __global ushort      *__restrict Out_c,
    __global ushort      *__restrict Out_d,
    const int N_a, const int n_out_a, const int ks_a,
    const int N_b, const int n_out_b, const int ks_b,
    const int N_c, const int n_out_c, const int ks_c,
    const int N_d, const int n_out_d, const int ks_d,
    const int h_mode
) {
    __local float slm_h16[8][16];
    const int ta = (ks_a > 1) ? (N_a >> 7) : 0;
    const int tb = (ks_b > 1) ? (N_b >> 7) : 0;
    const int tc = (ks_c > 1) ? (N_c >> 7) : 0;
    const int gid = (int)get_group_id(0);
    const int which = (gid < ta) ? 0 : ((gid < ta + tb) ? 1 : ((gid < ta + tb + tc) ? 2 : 3));
    const int lgid  = (which == 0) ? gid : ((which == 1) ? (gid - ta) : ((which == 2) ? (gid - ta - tb) : (gid - ta - tb - tc)));
    __global const float *Partial = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : ((which == 2) ? Partial_c : Partial_d));
    __global const half  *Svh     = (which == 0) ? Svh_a     : ((which == 1) ? Svh_b     : ((which == 2) ? Svh_c     : Svh_d));
    __global ushort      *Out_bf16= (which == 0) ? Out_a     : ((which == 1) ? Out_b     : ((which == 2) ? Out_c     : Out_d));
    const int N        = (which == 0) ? N_a     : ((which == 1) ? N_b     : ((which == 2) ? N_c     : N_d));
    const int n_out    = (which == 0) ? n_out_a : ((which == 1) ? n_out_b : ((which == 2) ? n_out_c : n_out_d));
    const int k_splits = (which == 0) ? ks_a    : ((which == 1) ? ks_b    : ((which == 2) ? ks_c    : ks_d));
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int wg_n0 = lgid * 128;
    if (wg_n0 >= N || k_splits <= 1) return;
    const int col = wg_n0 + sg * 16 + lane;
    float sum = 0.0f;
    if (col < N) {
        for (int ks = 0; ks < k_splits; ++ks) {
            sum += Partial[(size_t)ks * (size_t)N + (size_t)col];
        }
    }
    if (h_mode == 2) {
        slm_h16[sg][lane] = v4_fwht16_lane(sum, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        const float h128 = v4_h8_row(
            slm_h16[0][lane], slm_h16[1][lane], slm_h16[2][lane], slm_h16[3][lane],
            slm_h16[4][lane], slm_h16[5][lane], slm_h16[6][lane], slm_h16[7][lane], sg);
        if (col < n_out) {
            Out_bf16[col] = v4_f32_to_bf16_rne(h128 * (float)Svh[col]);
        }
    } else {
        if (h_mode == 1) {
            sum = v4_fwht16_lane(sum, lane) * V4_INV_SQRT16;
        }
        if (col < n_out) {
            Out_bf16[col] = v4_f32_to_bf16_rne(sum * (float)Svh[col]);
        }
    }
}

// ===========================================================================
// (7c) Wave 8B SIMD32 L=1024/L=512 Pre-Rotated L1-X M=1 KroQ Decode (k=3 & k=4)
//      1. xefitq_v4_rot_x_m1: rotates X once into [n_mats, K_pad] FP32 in the exact
//         interleaved float8 layout (* V4_FOLD3_ALPHA) so all decode WGs read L1-hot
//         vload8 with ZERO slm_xf fills, ZERO K-loop barriers, and 2048B SLM.
//      2. SIMD32 (2 K-tiles/SG, half_sg=lane32>>4) + 4 independent accumulators
//         (a0,b0,a1,b1) unlocks Xe2 FPU+INT dual-issue (k=3 +24-25% -> 90-95% STREAM)
//         and lifts k=4 G+Up and Quad Q+Gate+K+V at 128-GRF, 0 B spill (g21 & g31).
// ===========================================================================
inline uint v4_shfl_prev16_in_s32(const uint v, const int half_sg, const int lane16) {
    const uint sh    = sub_group_shuffle_up(v, 1u);
    const uint wrap0 = sub_group_broadcast(v, 15u);
    const uint wrap1 = sub_group_broadcast(v, 31u);
    return (lane16 == 0) ? (half_sg ? wrap1 : wrap0) : sh;
}

#ifdef XEFITQ_PORTABLE_CPU
#define V4_VLOAD8_F32(PTR) \
    (float8)((PTR)[0], (PTR)[1], (PTR)[2], (PTR)[3], (PTR)[4], (PTR)[5], (PTR)[6], (PTR)[7])
#else
#define V4_VLOAD8_F32(PTR) vload8(0, (PTR))
#endif

// Exact perm_a 16-weight 4-accumulator FMA core matching V4_SLM_ACCUM_16.
// XF holds [0,1,8,9, 2,3,10,11] for odd==0 and [4,5,12,13, 6,7,14,15] for odd==1.
#define V4_ACCUM16_F8_4ACC(S00,S01,S02,S03,S04,S05,S06,S07,S10,S11,S12,S13,S14,S15,S16,S17, XF, A0, B0, A1, B1) \
    do { \
        (A0) = fma(v4_cubic02_fold3_f32_from_s16((S00)), (XF).s0, (A0)); \
        (B0) = fma(v4_cubic02_fold3_f32_from_s16((S01)), (XF).s1, (B0)); \
        (A1) = fma(v4_cubic02_fold3_f32_from_s16((S04)), (XF).s0, (A1)); \
        (B1) = fma(v4_cubic02_fold3_f32_from_s16((S05)), (XF).s1, (B1)); \
        (A0) = fma(v4_cubic02_fold3_f32_from_s16((S02)), (XF).s2, (A0)); \
        (B0) = fma(v4_cubic02_fold3_f32_from_s16((S03)), (XF).s3, (B0)); \
        (A1) = fma(v4_cubic02_fold3_f32_from_s16((S06)), (XF).s2, (A1)); \
        (B1) = fma(v4_cubic02_fold3_f32_from_s16((S07)), (XF).s3, (B1)); \
        (A0) = fma(v4_cubic02_fold3_f32_from_s16((S10)), (XF).s4, (A0)); \
        (B0) = fma(v4_cubic02_fold3_f32_from_s16((S11)), (XF).s5, (B0)); \
        (A1) = fma(v4_cubic02_fold3_f32_from_s16((S14)), (XF).s4, (A1)); \
        (B1) = fma(v4_cubic02_fold3_f32_from_s16((S15)), (XF).s5, (B1)); \
        (A0) = fma(v4_cubic02_fold3_f32_from_s16((S12)), (XF).s6, (A0)); \
        (B0) = fma(v4_cubic02_fold3_f32_from_s16((S13)), (XF).s7, (B0)); \
        (A1) = fma(v4_cubic02_fold3_f32_from_s16((S16)), (XF).s6, (A1)); \
        (B1) = fma(v4_cubic02_fold3_f32_from_s16((S17)), (XF).s7, (B1)); \
    } while (0)

#define V4_K3_STEP_S32_F8(VA, ODD, XF, HALF_SG, LANE16, A0, B0, A1, B1) \
    do { \
        const uint _p_le = v4_shfl_prev16_in_s32((VA).y, (HALF_SG), (LANE16)); \
        const uint _rx   = v4_load_word_be16((VA).x); \
        const uint _ml   = ((VA).x & 0xFFFF0000u) | ((VA).y & 0xFFFFu); \
        const uint _hi   = (ODD) ? _rx : ((_p_le & 0xFFFF0000u) | ((VA).x & 0xFFFFu)); \
        const uint _mid  = (ODD) ? _ml : _rx; \
        const uint _lo   = (ODD) ? v4_load_word_be16((VA).y) : _ml; \
        V4_ACCUM16_F8_4ACC( \
            (ushort)(_hi  >> 13), (ushort)(_hi  >> 10), (ushort)(_hi  >>  7), (ushort)(_hi  >>  4), \
            (ushort)(_hi  >>  1), (ushort)(_mid >> 14), (ushort)(_mid >> 11), (ushort)(_mid >>  8), \
            (ushort)(_mid >>  5), (ushort)(_mid >>  2), (ushort)(_lo  >> 15), (ushort)(_lo  >> 12), \
            (ushort)(_lo  >>  9), (ushort)(_lo  >>  6), (ushort)(_lo  >>  3), (ushort)(_lo), \
            (XF), (A0), (B0), (A1), (B1)); \
    } while (0)

#define V4_K4_STEP_S32_F8(VA, XF, HALF_SG, LANE16, A0, B0, A1, B1) \
    do { \
        const uint _p_le = v4_shfl_prev16_in_s32((VA).y, (HALF_SG), (LANE16)); \
        const uint _m0   = (_p_le & 0xFFFF0000u) | ((VA).x & 0xFFFFu); \
        const uint _m1   = ((VA).x & 0xFFFF0000u) | ((VA).y & 0xFFFFu); \
        const uint _w0   = v4_load_word_be16((VA).x); \
        const uint _w1   = v4_load_word_be16((VA).y); \
        V4_ACCUM16_F8_4ACC( \
            (ushort)(_m0 >> 12), (ushort)(_m0 >>  8), (ushort)(_m0 >>  4), (ushort)(_w0 >> 16), \
            (ushort)(_w0 >> 12), (ushort)(_w0 >>  8), (ushort)(_w0 >>  4), (ushort)(_w0), \
            (ushort)(_m1 >> 12), (ushort)(_m1 >>  8), (ushort)(_m1 >>  4), (ushort)(_w1 >> 16), \
            (ushort)(_w1 >> 12), (ushort)(_w1 >>  8), (ushort)(_w1 >>  4), (ushort)(_w1), \
            (XF), (A0), (B0), (A1), (B1)); \
    } while (0)

#define V4_M1_S32_EPILOGUE_128(A0, B0, A1, B1, HALF_SG, LANE16, ODD, WG_ACTIVE, WG_N0, N_PAD, N_OUT, SG_N, SG_K, N_SGK, KS_WG, K_SPLITS, SVH, OUT_BF16, PARTIAL, H_MODE, SLM_RED) \
    do { \
        const float _r0 = (A0) + (B0); \
        const float _r1 = (A1) + (B1); \
        const float _u0 = _r0 + sub_group_shuffle_xor(_r0, 16); \
        const float _u1 = _r1 + sub_group_shuffle_xor(_r1, 16); \
        const float _s0 = _u0 + sub_group_shuffle_xor(_u0, 1); \
        const float _s1 = _u1 + sub_group_shuffle_xor(_u1, 1); \
        if ((HALF_SG) == 0) { \
            const int _mc16 = ((LANE16) >> 1) + ((ODD) << 3); \
            (SLM_RED)[(SG_K)][(SG_N) * 16 + _mc16] = ((ODD) == 0) ? _s0 : _s1; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int _tid = (int)get_local_id(0); \
        if ((K_SPLITS) > 1) { \
            if ((WG_ACTIVE) && _tid < 128) { \
                const int _gn = (WG_N0) + _tid; \
                if (_gn < (N_PAD)) { \
                    const float _sum = ((N_SGK) == 4) \
                        ? (((SLM_RED)[0][_tid] + (SLM_RED)[1][_tid]) + ((SLM_RED)[2][_tid] + (SLM_RED)[3][_tid])) \
                        : ((SLM_RED)[0][_tid] + (SLM_RED)[1][_tid]); \
                    (PARTIAL)[(size_t)(KS_WG) * (size_t)(N_PAD) + (size_t)_gn] = _sum; \
                } \
            } \
        } else if ((H_MODE) == 2) { \
            if (_tid < 128) { \
                const float _sum = ((N_SGK) == 4) \
                    ? (((SLM_RED)[0][_tid] + (SLM_RED)[1][_tid]) + ((SLM_RED)[2][_tid] + (SLM_RED)[3][_tid])) \
                    : ((SLM_RED)[0][_tid] + (SLM_RED)[1][_tid]); \
                (SLM_RED)[0][_tid] = v4_fwht16_lane(_sum, _tid & 15); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if ((WG_ACTIVE) && _tid < 128) { \
                const int _l16 = _tid & 15; \
                const int _grp = _tid >> 4; \
                const float _h128 = v4_h8_row( \
                    (SLM_RED)[0][0 * 16 + _l16], (SLM_RED)[0][1 * 16 + _l16], \
                    (SLM_RED)[0][2 * 16 + _l16], (SLM_RED)[0][3 * 16 + _l16], \
                    (SLM_RED)[0][4 * 16 + _l16], (SLM_RED)[0][5 * 16 + _l16], \
                    (SLM_RED)[0][6 * 16 + _l16], (SLM_RED)[0][7 * 16 + _l16], _grp); \
                const int _gn = (WG_N0) + _tid; \
                if (_gn < (N_OUT)) { \
                    (OUT_BF16)[_gn] = v4_f32_to_bf16_rne(_h128 * (float)(SVH)[_gn]); \
                } \
            } \
        } else { \
            if (_tid < 128) { \
                float _v = ((N_SGK) == 4) \
                    ? (((SLM_RED)[0][_tid] + (SLM_RED)[1][_tid]) + ((SLM_RED)[2][_tid] + (SLM_RED)[3][_tid])) \
                    : ((SLM_RED)[0][_tid] + (SLM_RED)[1][_tid]); \
                if ((H_MODE) == 1) { \
                    _v = v4_fwht16_lane(_v, _tid & 15) * V4_INV_SQRT16; \
                } \
                if (WG_ACTIVE) { \
                    const int _gn = (WG_N0) + _tid; \
                    if (_gn < (N_OUT)) { \
                        (OUT_BF16)[_gn] = v4_f32_to_bf16_rne(_v * (float)(SVH)[_gn]); \
                    } \
                } \
            } \
        } \
    } while (0)

// SIMD32 in-subgroup 4-elem/lane H_128 butterfly (zero SLM, exact H_32 x H_4)
inline void v4_fwht128_4elem_s32(float *v0, float *v1, float *v2, float *v3, const int lane32, const int stages) {
    float a = *v0, b = *v1, c = *v2, d = *v3;
    const float t0 = a + b, t1 = a - b, t2 = c + d, t3 = c - d;
    a = t0 + t2; b = t1 + t3; c = t0 - t2; d = t1 - t3;
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        if (s <= stages) {
            const float pa = sub_group_shuffle_xor(a, (uint)s);
            const float pb = sub_group_shuffle_xor(b, (uint)s);
            const float pc = sub_group_shuffle_xor(c, (uint)s);
            const float pd = sub_group_shuffle_xor(d, (uint)s);
            const int hi = (lane32 & s);
            a = hi ? (pa - a) : (a + pa);
            b = hi ? (pb - b) : (b + pb);
            c = hi ? (pc - c) : (c + pc);
            d = hi ? (pd - d) : (d + pd);
        }
    }
    *v0 = a; *v1 = b; *v2 = c; *v3 = d;
}

// Pre-rotate X_in once into [n_mats, K] FP32 interleaved float8 layout (* V4_FOLD3_ALPHA).
// Grid: (K / 128, n_mats, 1), Local: (32, 1, 1) — coalesced SIMD32 vload4/vstore4 (~1.06 us)!
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(32, 1, 1)))
__kernel void xefitq_v4_rot_x_m1(
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh0,
    __global const ushort *__restrict Suh1,
    __global const ushort *__restrict Suh2,
    __global const ushort *__restrict Suh3,
    __global float        *__restrict Out_f32,
    const int K,
    const int use_suh0, const int use_suh1, const int use_suh2, const int use_suh3,
    const int h_in_mode
) {
    const int blk    = (int)get_group_id(0);
    const int mat    = (int)get_group_id(1);
    const int lane32 = (int)get_sub_group_local_id();
    __global const ushort *Suh = (mat == 0) ? Suh0 : ((mat == 1) ? Suh1 : ((mat == 2) ? Suh2 : Suh3));
    const int use_suh = (mat == 0) ? use_suh0 : ((mat == 1) ? use_suh1 : ((mat == 2) ? use_suh2 : use_suh3));
    const int base = (blk << 7) + (lane32 << 2);
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (base + 4 <= K) {
        const ushort4 xr = vload4(0, X_in + base);
        if (h_in_mode < 0) {
            v0 = (float)as_half(xr.s0);
            v1 = (float)as_half(xr.s1);
            v2 = (float)as_half(xr.s2);
            v3 = (float)as_half(xr.s3);
        } else {
            v0 = v4_bf16_to_f32(xr.s0);
            v1 = v4_bf16_to_f32(xr.s1);
            v2 = v4_bf16_to_f32(xr.s2);
            v3 = v4_bf16_to_f32(xr.s3);
            if (use_suh == 1) {
                const ushort4 sr = vload4(0, Suh + base);
                v0 *= v4_bf16_to_f32(sr.s0);
                v1 *= v4_bf16_to_f32(sr.s1);
                v2 *= v4_bf16_to_f32(sr.s2);
                v3 *= v4_bf16_to_f32(sr.s3);
            } else if (use_suh == 2) {
                const ushort4 sr = vload4(0, Suh + base);
                v0 *= (float)as_half(sr.s0);
                v1 *= (float)as_half(sr.s1);
                v2 *= (float)as_half(sr.s2);
                v3 *= (float)as_half(sr.s3);
            }
        }
    } else {
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = base + i;
            if (idx < K) {
                if (h_in_mode < 0) {
                    tmp[i] = (float)as_half(X_in[idx]);
                } else {
                    float xv = v4_bf16_to_f32(X_in[idx]);
                    if (use_suh == 1)      xv *= v4_bf16_to_f32(Suh[idx]);
                    else if (use_suh == 2) xv *= (float)as_half(Suh[idx]);
                    tmp[i] = xv;
                }
            }
        }
        v0 = tmp[0]; v1 = tmp[1]; v2 = tmp[2]; v3 = tmp[3];
    }
    if (h_in_mode == 2) {
        v4_fwht128_4elem_s32(&v0, &v1, &v2, &v3, lane32, 16);
        v0 *= V4_INV_SQRT128;
        v1 *= V4_INV_SQRT128;
        v2 *= V4_INV_SQRT128;
        v3 *= V4_INV_SQRT128;
    } else if (h_in_mode == 1) {
        v4_fwht128_4elem_s32(&v0, &v1, &v2, &v3, lane32, 2);
        v0 *= V4_INV_SQRT16;
        v1 *= V4_INV_SQRT16;
        v2 *= V4_INV_SQRT16;
        v3 *= V4_INV_SQRT16;
    }
    // Pack as half2 uint before XOR-2 shuffle: guarantees exact IEEE FP16 round-trip matching
    // v4_rot_block128_to_u16x8 (IGC cannot fold across uint pack/shuffle) AND halves shuffle cost!
    const uint p01 = as_uint((half2)(convert_half_rte(v0), convert_half_rte(v1)));
    const uint p23 = as_uint((half2)(convert_half_rte(v2), convert_half_rte(v3)));
    const int is_hi = (lane32 & 2);
    const uint send_p = is_hi ? p01 : p23;
    const uint recv_p = sub_group_shuffle_xor(send_p, 2u);
    const half2 lo2 = as_half2(is_hi ? recv_p : p01);
    const half2 hi2 = as_half2(is_hi ? p23    : recv_p);
    const float4 out4 = (float4)(
        (float)lo2.x * V4_FOLD3_ALPHA,
        (float)lo2.y * V4_FOLD3_ALPHA,
        (float)hi2.x * V4_FOLD3_ALPHA,
        (float)hi2.y * V4_FOLD3_ALPHA
    );
    const int t16 = lane32 >> 2;
    const int q4  = lane32 & 3;
    const int map_q4 = ((q4 & 1) << 1) | ((q4 >> 1) & 1);
    __global float *dst = Out_f32 + (size_t)mat * (size_t)K + (size_t)(blk << 7) + (size_t)((t16 << 4) + (map_q4 << 2));
    vstore4(out4, 0, dst);
}

#define V4_S32_M1_BODY(IS_K4, N_SGK, KS_WG_EXPR, XR_PTR) \
    const int ks_wg     = (KS_WG_EXPR); \
    const int wg_active = (wg_n0 < N && ks_wg < k_splits); \
    const int sg      = (int)get_sub_group_id(); \
    const int lane32  = (int)get_sub_group_local_id(); \
    const int half_sg = lane32 >> 4; \
    const int lane16  = lane32 & 15; \
    const int odd     = lane16 & 1; \
    const int sg_n    = sg & 7; \
    const int sg_k    = sg >> 3; \
    const int tiles_n = N >> 4; \
    const int tiles_k = K >> 4; \
    const int tn      = (wg_n0 >> 4) + sg_n; \
    const uint twords = (IS_K4) ? 32u : 24u; \
    const size_t tk_stride = (size_t)tiles_n * (size_t)twords; \
    const size_t loff = (IS_K4) ? (size_t)(lane16 * 2) : (size_t)((lane16 >> 1) * 3 + odd); \
    const int n_kblk  = K >> 7; \
    const int w_start = (ks_wg * n_kblk) / k_splits; \
    const int w_end   = ((ks_wg + 1) * n_kblk) / k_splits; \
    const int tk0     = w_start << 3; \
    const int tk1     = min(tiles_k, w_end << 3); \
    const int k_step  = (N_SGK) * 2; \
    float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f; \
    if (wg_active && tn < tiles_n && tk0 < tk1) { \
        const int tk_base = tk0 + sg_k * 2 + half_sg; \
        __global const uint *tw = W_trel + ((size_t)tk_base * (size_t)tiles_n + (size_t)tn) * (size_t)twords + loff; \
        __global const float *xp = (XR_PTR) + (tk_base << 4) + (odd << 3); \
        const size_t w_step = (size_t)k_step * tk_stride; \
        const int x_step    = k_step << 4; \
        int tk = tk0 + sg_k * 2; \
        __attribute__((opencl_unroll_hint(1))) \
        for (; tk + k_step < tk1; tk += 2 * k_step) { \
            const uint2 va = vload2(0, tw); \
            const uint2 vb = vload2(0, tw + w_step); \
            tw += 2u * w_step; \
            const float8 xa = V4_VLOAD8_F32(xp); \
            const float8 xb = V4_VLOAD8_F32(xp + x_step); \
            xp += 2 * x_step; \
            if (IS_K4) { \
                V4_K4_STEP_S32_F8(va, xa, half_sg, lane16, a0, b0, a1, b1); \
                V4_K4_STEP_S32_F8(vb, xb, half_sg, lane16, a0, b0, a1, b1); \
            } else { \
                V4_K3_STEP_S32_F8(va, odd, xa, half_sg, lane16, a0, b0, a1, b1); \
                V4_K3_STEP_S32_F8(vb, odd, xb, half_sg, lane16, a0, b0, a1, b1); \
            } \
        } \
        if (tk < tk1) { \
            const uint2 va = vload2(0, tw); \
            const float8 xa = V4_VLOAD8_F32(xp); \
            if (IS_K4) { V4_K4_STEP_S32_F8(va, xa, half_sg, lane16, a0, b0, a1, b1); } \
            else       { V4_K3_STEP_S32_F8(va, odd, xa, half_sg, lane16, a0, b0, a1, b1); } \
        } \
    } \
    V4_M1_S32_EPILOGUE_128(a0, b0, a1, b1, half_sg, lane16, odd, wg_active, wg_n0, N, n_out, sg_n, sg_k, N_SGK, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);

// Solo M=1 SIMD32 L=1024 (k=3 & k=4) and L=512 (k=4, 0-ULP reference for Quad k=4)
#define V4_DEFINE_SOLO_S32(KNAME, IS_K4, LSIZE, N_SGK) \
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(LSIZE, 1, 1))) \
__kernel void KNAME( \
    __global const uint  *__restrict W_trel, \
    __global const float *__restrict X_rot, \
    __global const half  *__restrict Svh, \
    __global ushort      *__restrict Out_bf16, \
    __global float       *__restrict Partial, \
    const int N, const int n_out, const int K, const int h_mode \
) { \
    __local float slm_red[N_SGK][128]; \
    const int wg_n0    = (int)get_group_id(0) * 128; \
    const int k_splits = (int)get_num_groups(1); \
    V4_S32_M1_BODY(IS_K4, N_SGK, (int)get_group_id(1), X_rot) \
}

V4_DEFINE_SOLO_S32(xefitq_v4_dec_m1_s32_k3,      0, 1024, 4)
V4_DEFINE_SOLO_S32(xefitq_v4_dec_m1_s32_k4,      1, 1024, 4)
V4_DEFINE_SOLO_S32(xefitq_v4_dec_m1_s32_l512_k3, 0,  512, 2)
V4_DEFINE_SOLO_S32(xefitq_v4_dec_m1_s32_l512_k4, 1,  512, 2)

// Pair M=1 SIMD32 L=1024 (k=3 & k=4)
#define V4_DEFINE_PAIR_S32(KNAME, IS_K4) \
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1))) \
__kernel void KNAME( \
    __global const uint  *__restrict W_a, \
    __global const uint  *__restrict W_b, \
    __global const float *__restrict X_rot, \
    __global const half  *__restrict Svh_a, \
    __global const half  *__restrict Svh_b, \
    __global ushort      *__restrict Out_a, \
    __global ushort      *__restrict Out_b, \
    __global float       *__restrict Partial_a, \
    __global float       *__restrict Partial_b, \
    const int N_a, const int n_out_a, \
    const int N_b, const int n_out_b, \
    const int K, const int h_mode, \
    const int k_splits_a, const int k_splits_b, \
    const int xr_stride \
) { \
    __local float slm_red[4][128]; \
    const int tiles_a = N_a >> 7; \
    const int gid     = (int)get_group_id(0); \
    const int which   = (gid < tiles_a) ? 0 : 1; \
    __global const uint  *W_trel   = which ? W_b       : W_a; \
    __global const half  *Svh      = which ? Svh_b     : Svh_a; \
    __global ushort      *Out_bf16 = which ? Out_b     : Out_a; \
    __global float       *Partial  = which ? Partial_b : Partial_a; \
    const int N        = which ? N_b        : N_a; \
    const int n_out    = which ? n_out_b    : n_out_a; \
    const int wg_n0    = (which ? (gid - tiles_a) : gid) * 128; \
    const int k_splits = which ? k_splits_b : k_splits_a; \
    __global const float *Xr = X_rot + (size_t)(which * xr_stride); \
    V4_S32_M1_BODY(IS_K4, 4, (int)get_group_id(1), Xr) \
}

V4_DEFINE_PAIR_S32(xefitq_v4_pair_dec_m1_s32_k3, 0)
V4_DEFINE_PAIR_S32(xefitq_v4_pair_dec_m1_s32_k4, 1)

// Triple M=1 SIMD32 L=1024 (k=3 & k=4)
#define V4_DEFINE_TRIPLE_S32(KNAME, IS_K4) \
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1))) \
__kernel void KNAME( \
    __global const uint  *__restrict W_a, \
    __global const uint  *__restrict W_b, \
    __global const uint  *__restrict W_c, \
    __global const float *__restrict X_rot, \
    __global const half  *__restrict Svh_a, \
    __global const half  *__restrict Svh_b, \
    __global const half  *__restrict Svh_c, \
    __global ushort      *__restrict Out_a, \
    __global ushort      *__restrict Out_b, \
    __global ushort      *__restrict Out_c, \
    __global float       *__restrict Partial_a, \
    __global float       *__restrict Partial_b, \
    __global float       *__restrict Partial_c, \
    const int N_a, const int n_out_a, \
    const int N_b, const int n_out_b, \
    const int N_c, const int n_out_c, \
    const int K, const int h_mode, \
    const int k_splits_a, const int k_splits_b, const int k_splits_c, \
    const int xr_stride \
) { \
    __local float slm_red[4][128]; \
    const int tiles_a = N_a >> 7; \
    const int tiles_b = N_b >> 7; \
    const int gid     = (int)get_group_id(0); \
    const int which   = (gid < tiles_a) ? 0 : ((gid < tiles_a + tiles_b) ? 1 : 2); \
    __global const uint  *W_trel   = (which == 0) ? W_a       : ((which == 1) ? W_b       : W_c); \
    __global const half  *Svh      = (which == 0) ? Svh_a     : ((which == 1) ? Svh_b     : Svh_c); \
    __global ushort      *Out_bf16 = (which == 0) ? Out_a     : ((which == 1) ? Out_b     : Out_c); \
    __global float       *Partial  = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : Partial_c); \
    const int N        = (which == 0) ? N_a        : ((which == 1) ? N_b        : N_c); \
    const int n_out    = (which == 0) ? n_out_a    : ((which == 1) ? n_out_b    : n_out_c); \
    const int lgid     = (which == 0) ? gid        : ((which == 1) ? (gid - tiles_a) : (gid - tiles_a - tiles_b)); \
    const int wg_n0    = lgid * 128; \
    const int k_splits = (which == 0) ? k_splits_a : ((which == 1) ? k_splits_b : k_splits_c); \
    __global const float *Xr = X_rot + (size_t)(which * xr_stride); \
    V4_S32_M1_BODY(IS_K4, 4, (int)get_group_id(1), Xr) \
}

V4_DEFINE_TRIPLE_S32(xefitq_v4_triple_dec_m1_s32_k3, 0)
V4_DEFINE_TRIPLE_S32(xefitq_v4_triple_dec_m1_s32_k4, 1)

// ===========================================================================
// (7d) Phase B3 Crown: SIMD32 L=1024 M=1 KroQ Decode for k3p5 (n16=56),
//      k5 (n16=80), and gen_even (ALL even n16 in [12..96], including mixed-n16
//      pairs & triples) — eliminates the -33.4 tok/s mixed-n16 dense cliff!
// ===========================================================================
#define V4_SHL128_STEP(W0, W1, W2, W3, ST, S_OUT) \
    do { \
        const uint _st = (ST); \
        const uint _nz = (uint)(-(int)(_st != 0u)); \
        const uint _rs = (32u - _st) & 31u; \
        (W0) = ((W0) << _st) | (((W1) >> _rs) & _nz); \
        (W1) = ((W1) << _st) | (((W2) >> _rs) & _nz); \
        (W2) = ((W2) << _st) | (((W3) >> _rs) & _nz); \
        (W3) = ((W3) << _st); \
        (S_OUT) = (ushort)((W0) >> 16); \
    } while (0)

#define V4_K3P5_STEP_S32_F8(R0, R1, R2, BOFF, RSH, NZM, XF, A0, B0, A1, B1) \
    do { \
        const uint _a0 = v4_load_word_be16((R0)); \
        const uint _a1 = v4_load_word_be16((R1)); \
        const uint _a2 = v4_load_word_be16((R2)); \
        const uint _w0 = (_a0 << (BOFF)) | ((_a1 >> (RSH)) & (NZM)); \
        const uint _w1 = (_a1 << (BOFF)) | ((_a2 >> (RSH)) & (NZM)); \
        const uint _w2 = (_a2 << (BOFF)); \
        V4_ACCUM16_F8_4ACC( \
            (ushort)(_w0 >> 13), (ushort)(_w0 >> 9), (ushort)(_w0 >> 6), (ushort)(_w0 >> 2), \
            (ushort)((_w0 <<  1) | (_w1 >> 31)), (ushort)((_w0 <<  5) | (_w1 >> 27)), \
            (ushort)((_w0 <<  8) | (_w1 >> 24)), (ushort)((_w0 << 12) | (_w1 >> 20)), \
            (ushort)((_w0 << 15) | (_w1 >> 17)), (ushort)(_w1 >> 13), (ushort)(_w1 >> 10), (ushort)(_w1 >> 6), \
            (ushort)(_w1 >>  3), (ushort)((_w1 <<  1) | (_w2 >> 31)), \
            (ushort)((_w1 <<  4) | (_w2 >> 28)), (ushort)((_w1 <<  8) | (_w2 >> 24)), \
            (XF), (A0), (B0), (A1), (B1)); \
    } while (0)

#define V4_K5_FAST_STEP_S32_XP(R0, R1, R2, ODD, HALF_SG, LANE16, XP, A0, B0, A1, B1) \
    do { \
        const uint _p2 = v4_shfl_prev16_in_s32((R2), (HALF_SG), (LANE16)); \
        const uint _w0 = (ODD) ? v4_load_word_be16((R0)) : ((_p2 & 0xFFFF0000u) | ((R0) & 0xFFFFu)); \
        const uint _w1 = (ODD) ? v4_load_word_be16((R1)) : (((R0) & 0xFFFF0000u) | ((R1) & 0xFFFFu)); \
        const uint _w2 = (ODD) ? v4_load_word_be16((R2)) : (((R1) & 0xFFFF0000u) | ((R2) & 0xFFFFu)); \
        const uint _m1 = (_w0 << 16) | (_w1 >> 16); \
        const uint _m2 = (_w1 << 16) | (_w2 >> 16); \
        { \
            const float4 _xl = vload4(0, (XP)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w0 >> 11)), _xl.x, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w0 >>  6)), _xl.y, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m1 >>  7)), _xl.x, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m1 >>  2)), _xl.y, (B1)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w0 >>  1)), _xl.z, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m1 >> 12)), _xl.w, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w1 >> 13)), _xl.z, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w1 >>  8)), _xl.w, (B1)); \
        } \
        { \
            const float4 _xh = vload4(1, (XP)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w1 >>  3)), _xh.x, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m2 >> 14)), _xh.y, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w2 >> 15)), _xh.x, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w2 >> 10)), _xh.y, (B1)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m2 >>  9)), _xh.z, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m2 >>  4)), _xh.w, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w2 >>  5)), _xh.z, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w2)),       _xh.w, (B1)); \
        } \
    } while (0)

#define V4_K6_FAST_STEP_S32_XP(R0, R1, R2, HALF_SG, LANE16, XP, A0, B0, A1, B1) \
    do { \
        const uint _p2 = v4_shfl_prev16_in_s32((R2), (HALF_SG), (LANE16)); \
        const uint _m0 = (_p2 & 0xFFFF0000u) | ((R0) & 0xFFFFu); \
        const uint _w0 = v4_load_word_be16((R0)); \
        const uint _w1 = v4_load_word_be16((R1)); \
        const uint _w2 = v4_load_word_be16((R2)); \
        const uint _m1 = (_w0 << 16) | (_w1 >> 16); \
        const uint _m2 = (_w1 << 16) | (_w2 >> 16); \
        { \
            const float4 _xl = vload4(0, (XP)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m0 >> 10)), _xl.x, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m0 >>  4)), _xl.y, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w0 >>  2)), _xl.x, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m1 >> 12)), _xl.y, (B1)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w0 >> 14)), _xl.z, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w0 >>  8)), _xl.w, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m1 >>  6)), _xl.z, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w1 >> 16)), _xl.w, (B1)); \
        } \
        { \
            const float4 _xh = vload4(1, (XP)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w1 >> 10)), _xh.x, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w1 >>  4)), _xh.y, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m2 >>  2)), _xh.x, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w2 >> 12)), _xh.y, (B1)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m2 >> 14)), _xh.z, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m2 >>  8)), _xh.w, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w2 >>  6)), _xh.z, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w2)),       _xh.w, (B1)); \
        } \
    } while (0)

#define V4_SEL_W4(W0, W1, W2, W3, IDX) \
    (((IDX) == 0u) ? (W0) : (((IDX) == 1u) ? (W1) : (((IDX) == 2u) ? (W2) : (W3))))

// Crown v2.3: Overlapping 32-bit sliding-window constant-shift extractor:
// Every weight is a SINGLE 32-bit right-shift `(ushort)(W >> sh)` (0 OR, 0 variable shift).
#define V4_EXTR16_OVL(M0, D0, M1, D1, M2, D2, E) \
    ((ushort)( \
        ((E) <= 16u) ? ((M0) >> (16u - (E))) : \
        ((E) <= 32u) ? ((D0) >> (32u - (E))) : \
        ((E) <= 48u) ? ((M1) >> (48u - (E))) : \
        ((E) <= 64u) ? ((D1) >> (64u - (E))) : \
        ((E) <= 80u) ? ((M2) >> (80u - (E))) : \
                       ((D2) >> (96u - (E))) ))

#define V4_BRES_STEP_S32_XP(R0, R1, R2, R3, N16_C, KA_C, M16_C, BOFF, RSH, NZM, HALF_SG, LANE16, XP, A0, B0, A1, B1) \
    do { \
        const uint _a0 = v4_load_word_be16((R0)); \
        const uint _a1 = v4_load_word_be16((R1)); \
        const uint _a2 = v4_load_word_be16((R2)); \
        const uint _a3 = (((N16_C) > 68u && (N16_C) != 72u && (N16_C) != 80u && (N16_C) != 96u) ? v4_load_word_be16((R3)) : 0u); \
        const uint _d0 = (_a0 << (BOFF)) | ((_a1 >> (RSH)) & (NZM)); \
        const uint _d1 = (_a1 << (BOFF)) | ((_a2 >> (RSH)) & (NZM)); \
        const uint _d2 = ((N16_C) > 64u) ? ((((N16_C) > 68u && (N16_C) != 72u && (N16_C) != 80u && (N16_C) != 96u) ? ((_a2 << (BOFF)) | ((_a3 >> (RSH)) & (NZM))) : (_a2 << (BOFF)))) : 0u; \
        const uint _m2 = ((N16_C) > 64u) ? ((_d1 << 16) | (_d2 >> 16)) : 0u; \
        enum { \
            _e00  = (KA_C) + (((M16_C) >>  0) & 1u),        _e01 = _e00 + (KA_C) + (((M16_C) >>  1) & 1u), \
            _e02  = _e01 + (KA_C) + (((M16_C) >>  2) & 1u), _e03 = _e02 + (KA_C) + (((M16_C) >>  3) & 1u), \
            _e04  = _e03 + (KA_C) + (((M16_C) >>  4) & 1u), _e05 = _e04 + (KA_C) + (((M16_C) >>  5) & 1u), \
            _e06  = _e05 + (KA_C) + (((M16_C) >>  6) & 1u), _e07 = _e06 + (KA_C) + (((M16_C) >>  7) & 1u), \
            _e10  = _e07 + (KA_C) + (((M16_C) >>  8) & 1u), _e11 = _e10 + (KA_C) + (((M16_C) >>  9) & 1u), \
            _e12  = _e11 + (KA_C) + (((M16_C) >> 10) & 1u), _e13 = _e12 + (KA_C) + (((M16_C) >> 11) & 1u), \
            _e14  = _e13 + (KA_C) + (((M16_C) >> 12) & 1u), _e15 = _e14 + (KA_C) + (((M16_C) >> 13) & 1u), \
            _e16  = _e15 + (KA_C) + (((M16_C) >> 14) & 1u), _e17 = _e16 + (KA_C) + (((M16_C) >> 15) & 1u) \
        }; \
        const uint _my_tail = (((N16_C) <= 64u) ? (_d1 >> (64u - (N16_C))) \
                             : (((N16_C) <= 80u) ? (_m2 >> (80u - (N16_C))) \
                                                 : (_d2 >> (96u - (N16_C))))) & 0xFFFFu; \
        const uint _p16 = v4_shfl_prev16_in_s32(_my_tail, (HALF_SG), (LANE16)); \
        const uint _m0  = (_p16 << 16) | (_d0 >> 16); \
        const uint _m1  = (_d0 << 16)  | (_d1 >> 16); \
        { \
            const float4 _xl = vload4(0, (XP)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e00)), _xl.x, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e01)), _xl.y, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e04)), _xl.x, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e05)), _xl.y, (B1)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e02)), _xl.z, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e03)), _xl.w, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e06)), _xl.z, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e07)), _xl.w, (B1)); \
        } \
        { \
            const float4 _xh = vload4(1, (XP)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e10)), _xh.x, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e11)), _xh.y, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e14)), _xh.x, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e15)), _xh.y, (B1)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e12)), _xh.z, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e13)), _xh.w, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e16)), _xh.z, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16(V4_EXTR16_OVL(_m0, _d0, _m1, _d1, _m2, _d2, _e17)), _xh.w, (B1)); \
        } \
    } while (0)

#define V4_BRES_RUNG_LOOP(N16_C, KA_C, M16_C) \
    do { \
        const uint _n32   = (N16_C) >> 1; \
        const uint _sb    = (uint)lane16 * (N16_C); \
        const uint _u0    = _sb >> 5; \
        const uint _u2    = min(_u0 + 2u, _n32 - 1u); \
        const uint _u3    = min(_u0 + 3u, _n32 - 1u); \
        const uint _boff  = _sb & 31u; \
        const uint _rsh   = (32u - _boff) & 31u; \
        const uint _nz_m  = (uint)(-(int)(_boff != 0u)); \
        const int _need4  = ((N16_C) > 68u && (N16_C) != 72u && (N16_C) != 80u && (N16_C) != 96u); \
        int tk = tk0 + sg_k * 2; \
        __attribute__((opencl_unroll_hint(1))) \
        for (; tk + k_step < tk1; tk += 2 * k_step) { \
            const uint2 _va01 = vload2(0, tw + _u0); \
            const uint _ra2   = tw[_u2]; \
            const uint _ra3   = _need4 ? tw[_u3] : 0u; \
            __global const uint *twb = tw + w_step; \
            const uint2 _vb01 = vload2(0, twb + _u0); \
            const uint _rb2   = twb[_u2]; \
            const uint _rb3   = _need4 ? twb[_u3] : 0u; \
            tw += 2u * w_step; \
            V4_BRES_STEP_S32_XP(_va01.x, _va01.y, _ra2, _ra3, N16_C, KA_C, M16_C, _boff, _rsh, _nz_m, half_sg, lane16, xp, a0, b0, a1, b1); \
            V4_BRES_STEP_S32_XP(_vb01.x, _vb01.y, _rb2, _rb3, N16_C, KA_C, M16_C, _boff, _rsh, _nz_m, half_sg, lane16, xp + x_step, a0, b0, a1, b1); \
            xp += 2 * x_step; \
        } \
        if (tk < tk1) { \
            const uint2 _va01 = vload2(0, tw + _u0); \
            const uint _ra2   = tw[_u2]; \
            const uint _ra3   = _need4 ? tw[_u3] : 0u; \
            V4_BRES_STEP_S32_XP(_va01.x, _va01.y, _ra2, _ra3, N16_C, KA_C, M16_C, _boff, _rsh, _nz_m, half_sg, lane16, xp, a0, b0, a1, b1); \
        } \
    } while (0)

#define V4_M05_SEL_LO(B8, M0, M1, M2) \
    ((ushort)(((((B8) >> 4) & 7u) == 0u ? (M0) : ((((B8) >> 4) & 7u) == 1u ? (M1) : (M2))) >> ((B8) & 15u)))

#define V4_M05_SEL_ALL(B8, M0, M1, M2, M3, M4, M5) \
    ((ushort)((((((B8) >> 4) & 7u) < 3u) \
        ? ((((B8) >> 4) & 7u) == 0u ? (M0) : ((((B8) >> 4) & 7u) == 1u ? (M1) : (M2))) \
        : ((((B8) >> 4) & 7u) == 3u ? (M3) : ((((B8) >> 4) & 7u) == 4u ? (M4) : (M5)))) >> ((B8) & 15u)))

// Pure 32-bit zero-serial-chain unpack fallback for non-canonical even n16 in [16..96].
#define V4_GEN_EVEN_M05_STEP_XP(R0, R1, R2, R3, BOFF, RSH, NZM, GT64, TSH, TSH_GE32, TSH_GT16, TSH_LSH, TSH_SUB32, HR0, HR1, HR2, HR3, HALF_SG, LANE16, XP, A0, B0, A1, B1) \
    do { \
        const uint _a0 = v4_load_word_be16((R0)); \
        const uint _a1 = v4_load_word_be16((R1)); \
        const uint _a2 = v4_load_word_be16((R2)); \
        const uint _a3 = v4_load_word_be16((R3)); \
        const uint _d0 = (_a0 << (BOFF)) | ((_a1 >> (RSH)) & (NZM)); \
        const uint _d1 = (_a1 << (BOFF)) | ((_a2 >> (RSH)) & (NZM)); \
        const uint _d2 = (GT64) ? ((_a2 << (BOFF)) | ((_a3 >> (RSH)) & (NZM))) : 0u; \
        const uint _my_tail = (GT64) \
            ? ((((TSH_GT16) ? (_d1 << (TSH_LSH)) : 0u) | (_d2 >> (TSH))) & 0xFFFFu) \
            : (((TSH_GE32) ? (_d0 >> (TSH_SUB32)) : (((TSH_GT16) ? (_d0 << (TSH_LSH)) : 0u) | (_d1 >> (TSH)))) & 0xFFFFu); \
        const uint _p16 = v4_shfl_prev16_in_s32(_my_tail, (HALF_SG), (LANE16)); \
        const uint _m0 = (_p16 << 16) | (_d0 >> 16); \
        const uint _m2 = (_d0 << 16) | (_d1 >> 16); \
        { \
            const float4 _xl = vload4(0, (XP)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_LO(((HR0)      ), _m0, _d0, _m2)), _xl.x, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_LO(((HR0) >>  8), _m0, _d0, _m2)), _xl.y, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_LO(((HR1)      ), _m0, _d0, _m2)), _xl.x, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_LO(((HR1) >>  8), _m0, _d0, _m2)), _xl.y, (B1)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_LO(((HR0) >> 16), _m0, _d0, _m2)), _xl.z, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_LO(((HR0) >> 24), _m0, _d0, _m2)), _xl.w, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_LO(((HR1) >> 16), _m0, _d0, _m2)), _xl.z, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_LO(((HR1) >> 24), _m0, _d0, _m2)), _xl.w, (B1)); \
        } \
        { \
            const uint _m4 = (_d1 << 16) | (_d2 >> 16); \
            const float4 _xh = vload4(1, (XP)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_ALL(((HR2)      ), _m0, _d0, _m2, _d1, _m4, _d2)), _xh.x, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_ALL(((HR2) >>  8), _m0, _d0, _m2, _d1, _m4, _d2)), _xh.y, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_ALL(((HR3)      ), _m0, _d0, _m2, _d1, _m4, _d2)), _xh.x, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_ALL(((HR3) >>  8), _m0, _d0, _m2, _d1, _m4, _d2)), _xh.y, (B1)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_ALL(((HR2) >> 16), _m0, _d0, _m2, _d1, _m4, _d2)), _xh.z, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_ALL(((HR2) >> 24), _m0, _d0, _m2, _d1, _m4, _d2)), _xh.w, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_ALL(((HR3) >> 16), _m0, _d0, _m2, _d1, _m4, _d2)), _xh.z, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16(V4_M05_SEL_ALL(((HR3) >> 24), _m0, _d0, _m2, _d1, _m4, _d2)), _xh.w, (B1)); \
        } \
    } while (0)

#define V4_GEN_EVEN_STEP_S32_REGS(R0, R1, R2, R3, R4, NEED5, BOFF, RSH, NZM, KA, M16, XP_PTR, A0, B0, A1, B1) \
    do { \
        const uint _a0 = v4_load_word_be16((R0)); \
        const uint _a1 = v4_load_word_be16((R1)); \
        const uint _a2 = v4_load_word_be16((R2)); \
        const uint _a3 = v4_load_word_be16((R3)); \
        const uint _a4 = (NEED5) ? v4_load_word_be16((R4)) : 0u; \
        uint _w0 = (_a0 << (BOFF)) | ((_a1 >> (RSH)) & (NZM)); \
        uint _w1 = (_a1 << (BOFF)) | ((_a2 >> (RSH)) & (NZM)); \
        uint _w2 = (_a2 << (BOFF)) | ((_a3 >> (RSH)) & (NZM)); \
        uint _w3 = (NEED5) ? ((_a3 << (BOFF)) | ((_a4 >> (RSH)) & (NZM))) : 0u; \
        __attribute__((opencl_unroll_hint(1))) \
        for (uint _h = 0u; _h < 2u; ++_h) { \
            const float4 _x4 = vload4(_h, (XP_PTR)); \
            const uint _m8 = ((M16) >> (_h << 3)) & 0xFFu; \
            ushort _s; \
            V4_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m8 >> 0u) & 1u), _s); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16(_s), _x4.x, (A0)); \
            V4_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m8 >> 1u) & 1u), _s); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16(_s), _x4.y, (B0)); \
            V4_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m8 >> 2u) & 1u), _s); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16(_s), _x4.z, (A0)); \
            V4_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m8 >> 3u) & 1u), _s); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16(_s), _x4.w, (B0)); \
            V4_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m8 >> 4u) & 1u), _s); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16(_s), _x4.x, (A1)); \
            V4_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m8 >> 5u) & 1u), _s); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16(_s), _x4.y, (B1)); \
            V4_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m8 >> 6u) & 1u), _s); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16(_s), _x4.z, (A1)); \
            V4_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m8 >> 7u) & 1u), _s); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16(_s), _x4.w, (B1)); \
        } \
    } while (0)

// MODE: 1 = k3p5 (n16=56), 2 = k5 (n16=80), 0 = gen_even (any even n16 in [12..96])
#define V4_S32_M1_BODY_EVEN(MODE, N16_EXPR, M16_EXPR, N_SGK, KS_WG_EXPR, XR_PTR) \
    const int ks_wg     = (KS_WG_EXPR); \
    const int wg_active = (wg_n0 < N && ks_wg < k_splits); \
    const int sg      = (int)get_sub_group_id(); \
    const int lane32  = (int)get_sub_group_local_id(); \
    const int half_sg = lane32 >> 4; \
    const int lane16  = lane32 & 15; \
    const int odd     = lane16 & 1; \
    const int sg_n    = sg & 7; \
    const int sg_k    = sg >> 3; \
    const int tiles_n = N >> 4; \
    const int tiles_k = K >> 4; \
    const int tn      = (wg_n0 >> 4) + sg_n; \
    const uint n16_v  = ((MODE) == 1) ? 56u : (((MODE) == 2) ? 80u : (uint)(N16_EXPR)); \
    const uint m16_v  = ((MODE) == 1) ? 0xAAAAu : (((MODE) == 2) ? 0u : ((uint)(M16_EXPR) & 0xFFFFu)); \
    const uint ka_v   = n16_v >> 4; \
    const uint n32    = n16_v >> 1; \
    const size_t tk_stride = (size_t)tiles_n * (size_t)n32; \
    const int n_kblk  = K >> 7; \
    const int w_start = (ks_wg * n_kblk) / k_splits; \
    const int w_end   = ((ks_wg + 1) * n_kblk) / k_splits; \
    const int tk0     = w_start << 3; \
    const int tk1     = min(tiles_k, w_end << 3); \
    const int k_step  = (N_SGK) * 2; \
    float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f; \
    if (wg_active && tn < tiles_n && tk0 < tk1) { \
        const int tk_base = tk0 + sg_k * 2 + half_sg; \
        __global const uint *tw = W_trel + ((size_t)tk_base * (size_t)tiles_n + (size_t)tn) * (size_t)n32; \
        __global const float *xp = (XR_PTR) + (tk_base << 4) + (odd << 3); \
        const size_t w_step = (size_t)k_step * tk_stride; \
        const int x_step    = k_step << 4; \
        if ((MODE) == 1) { \
            V4_BRES_RUNG_LOOP(56u, 3u, 0xAAAAu); \
        } else if ((MODE) == 2) { \
            tw += (size_t)((lane16 >> 1) * 5 + (odd << 1)); \
            int tk = tk0 + sg_k * 2; \
            __attribute__((opencl_unroll_hint(1))) \
            for (; tk + k_step < tk1; tk += 2 * k_step) { \
                const uint2 va01 = vload2(0, tw); \
                const uint ra2 = tw[2]; \
                __global const uint *twb = tw + w_step; \
                const uint2 vb01 = vload2(0, twb); \
                const uint rb2 = twb[2]; \
                tw += 2u * w_step; \
                V4_K5_FAST_STEP_S32_XP(va01.x, va01.y, ra2, odd, half_sg, lane16, xp, a0, b0, a1, b1); \
                V4_K5_FAST_STEP_S32_XP(vb01.x, vb01.y, rb2, odd, half_sg, lane16, xp + x_step, a0, b0, a1, b1); \
                xp += 2 * x_step; \
            } \
            if (tk < tk1) { \
                const uint2 va01 = vload2(0, tw); \
                const uint ra2 = tw[2]; \
                V4_K5_FAST_STEP_S32_XP(va01.x, va01.y, ra2, odd, half_sg, lane16, xp, a0, b0, a1, b1); \
            } \
        } else if (n16_v == 64u && m16_v == 0u) { \
            tw += (size_t)(lane16 << 1); \
            int tk = tk0 + sg_k * 2; \
            __attribute__((opencl_unroll_hint(1))) \
            for (; tk + k_step < tk1; tk += 2 * k_step) { \
                const uint2 va = vload2(0, tw); \
                const uint2 vb = vload2(0, tw + w_step); \
                tw += 2u * w_step; \
                const float8 xa = V4_VLOAD8_F32(xp); \
                const float8 xb = V4_VLOAD8_F32(xp + x_step); \
                xp += 2 * x_step; \
                V4_K4_STEP_S32_F8(va, xa, half_sg, lane16, a0, b0, a1, b1); \
                V4_K4_STEP_S32_F8(vb, xb, half_sg, lane16, a0, b0, a1, b1); \
            } \
            if (tk < tk1) { \
                const uint2 va = vload2(0, tw); \
                const float8 xa = V4_VLOAD8_F32(xp); \
                V4_K4_STEP_S32_F8(va, xa, half_sg, lane16, a0, b0, a1, b1); \
            } \
        } else if (n16_v == 80u && m16_v == 0u) { \
            tw += (size_t)((lane16 >> 1) * 5 + (odd << 1)); \
            int tk = tk0 + sg_k * 2; \
            __attribute__((opencl_unroll_hint(1))) \
            for (; tk + k_step < tk1; tk += 2 * k_step) { \
                const uint2 va01 = vload2(0, tw); \
                const uint ra2 = tw[2]; \
                __global const uint *twb = tw + w_step; \
                const uint2 vb01 = vload2(0, twb); \
                const uint rb2 = twb[2]; \
                tw += 2u * w_step; \
                V4_K5_FAST_STEP_S32_XP(va01.x, va01.y, ra2, odd, half_sg, lane16, xp, a0, b0, a1, b1); \
                V4_K5_FAST_STEP_S32_XP(vb01.x, vb01.y, rb2, odd, half_sg, lane16, xp + x_step, a0, b0, a1, b1); \
                xp += 2 * x_step; \
            } \
            if (tk < tk1) { \
                const uint2 va01 = vload2(0, tw); \
                const uint ra2 = tw[2]; \
                V4_K5_FAST_STEP_S32_XP(va01.x, va01.y, ra2, odd, half_sg, lane16, xp, a0, b0, a1, b1); \
            } \
        } else if (n16_v == 96u && m16_v == 0u) { \
            tw += (size_t)(lane16 * 3); \
            int tk = tk0 + sg_k * 2; \
            __attribute__((opencl_unroll_hint(1))) \
            for (; tk + k_step < tk1; tk += 2 * k_step) { \
                const uint2 va01 = vload2(0, tw); \
                const uint ra2 = tw[2]; \
                __global const uint *twb = tw + w_step; \
                const uint2 vb01 = vload2(0, twb); \
                const uint rb2 = twb[2]; \
                tw += 2u * w_step; \
                V4_K6_FAST_STEP_S32_XP(va01.x, va01.y, ra2, half_sg, lane16, xp, a0, b0, a1, b1); \
                V4_K6_FAST_STEP_S32_XP(vb01.x, vb01.y, rb2, half_sg, lane16, xp + x_step, a0, b0, a1, b1); \
                xp += 2 * x_step; \
            } \
            if (tk < tk1) { \
                const uint2 va01 = vload2(0, tw); \
                const uint ra2 = tw[2]; \
                V4_K6_FAST_STEP_S32_XP(va01.x, va01.y, ra2, half_sg, lane16, xp, a0, b0, a1, b1); \
            } \
        } else if (n16_v == 56u && m16_v == 0xAAAAu) { V4_BRES_RUNG_LOOP(56u, 3u, 0xAAAAu); \
        } else if (n16_v == 58u && m16_v == 0xDADAu) { V4_BRES_RUNG_LOOP(58u, 3u, 0xDADAu); \
        } else if (n16_v == 60u && m16_v == 0xEEEEu) { V4_BRES_RUNG_LOOP(60u, 3u, 0xEEEEu); \
        } else if (n16_v == 62u && m16_v == 0xFEFEu) { V4_BRES_RUNG_LOOP(62u, 3u, 0xFEFEu); \
        } else if (n16_v == 66u && m16_v == 0x8080u) { V4_BRES_RUNG_LOOP(66u, 4u, 0x8080u); \
        } else if (n16_v == 68u && m16_v == 0x8888u) { V4_BRES_RUNG_LOOP(68u, 4u, 0x8888u); \
        } else if (n16_v == 70u && m16_v == 0xA4A4u) { V4_BRES_RUNG_LOOP(70u, 4u, 0xA4A4u); \
        } else if (n16_v == 72u && m16_v == 0xAAAAu) { V4_BRES_RUNG_LOOP(72u, 4u, 0xAAAAu); \
        } else if (n16_v == 74u && m16_v == 0xDADAu) { V4_BRES_RUNG_LOOP(74u, 4u, 0xDADAu); \
        } else if (n16_v == 76u && m16_v == 0xEEEEu) { V4_BRES_RUNG_LOOP(76u, 4u, 0xEEEEu); \
        } else if (n16_v == 78u && m16_v == 0xFEFEu) { V4_BRES_RUNG_LOOP(78u, 4u, 0xFEFEu); \
        } else if (n16_v == 88u && m16_v == 0xAAAAu) { V4_BRES_RUNG_LOOP(88u, 5u, 0xAAAAu); \
        } else if (n16_v >= 16u && n16_v <= 96u) { \
            const uint sb    = (uint)lane16 * n16_v; \
            const uint u0_i  = sb >> 5; \
            const uint u1_i  = min(u0_i + 1u, n32 - 1u); \
            const uint u2_i  = min(u0_i + 2u, n32 - 1u); \
            const uint u3_i  = min(u0_i + 3u, n32 - 1u); \
            const uint boff  = sb & 31u; \
            const uint rsh   = (32u - boff) & 31u; \
            const uint nz_m  = (uint)(-(int)(boff != 0u)); \
            const int need4  = (n16_v > 68u && n16_v != 72u && n16_v != 80u && n16_v != 96u); \
            const int gt64   = (n16_v > 64u); \
            const uint tsh   = gt64 ? (96u - n16_v) : (64u - n16_v); \
            const int tsh_ge32 = (tsh >= 32u); \
            const int tsh_gt16 = (tsh > 16u); \
            const uint tsh_lsh = (32u - tsh) & 31u; \
            const uint tsh_sub32 = (tsh - 32u) & 31u; \
            uint hr_arr[4] = {0u, 0u, 0u, 0u}; \
            { \
                uint _pos = 0u; \
                __attribute__((opencl_unroll_hint(16))) \
                for (uint _i = 0u; _i < 16u; ++_i) { \
                    _pos += ka_v + ((m16_v >> _i) & 1u); \
                    const uint _h = (_pos - 1u) >> 4; \
                    const uint _r = ((_h + 1u) << 4) - _pos; \
                    hr_arr[_i >> 2] |= (((_h << 4) | _r) << ((_i & 3u) << 3)); \
                } \
            } \
            const uint hr0 = hr_arr[0], hr1 = hr_arr[1], hr2 = hr_arr[2], hr3 = hr_arr[3]; \
            int tk = tk0 + sg_k * 2; \
            __attribute__((opencl_unroll_hint(1))) \
            for (; tk + k_step < tk1; tk += 2 * k_step) { \
                const uint ra0 = tw[u0_i]; \
                const uint ra1 = tw[u1_i]; \
                const uint ra2 = tw[u2_i]; \
                const uint ra3 = need4 ? tw[u3_i] : 0u; \
                __global const uint *twb = tw + w_step; \
                const uint rb0 = twb[u0_i]; \
                const uint rb1 = twb[u1_i]; \
                const uint rb2 = twb[u2_i]; \
                const uint rb3 = need4 ? twb[u3_i] : 0u; \
                tw += 2u * w_step; \
                V4_GEN_EVEN_M05_STEP_XP(ra0, ra1, ra2, ra3, boff, rsh, nz_m, gt64, tsh, tsh_ge32, tsh_gt16, tsh_lsh, tsh_sub32, hr0, hr1, hr2, hr3, half_sg, lane16, xp, a0, b0, a1, b1); \
                V4_GEN_EVEN_M05_STEP_XP(rb0, rb1, rb2, rb3, boff, rsh, nz_m, gt64, tsh, tsh_ge32, tsh_gt16, tsh_lsh, tsh_sub32, hr0, hr1, hr2, hr3, half_sg, lane16, xp + x_step, a0, b0, a1, b1); \
                xp += 2 * x_step; \
            } \
            if (tk < tk1) { \
                const uint ra0 = tw[u0_i]; \
                const uint ra1 = tw[u1_i]; \
                const uint ra2 = tw[u2_i]; \
                const uint ra3 = need4 ? tw[u3_i] : 0u; \
                V4_GEN_EVEN_M05_STEP_XP(ra0, ra1, ra2, ra3, boff, rsh, nz_m, gt64, tsh, tsh_ge32, tsh_gt16, tsh_lsh, tsh_sub32, hr0, hr1, hr2, hr3, half_sg, lane16, xp, a0, b0, a1, b1); \
            } \
        } else { \
            const uint end_b = (uint)lane16 * n16_v; \
            const uint sb    = (end_b < 16u) ? ((n16_v << 4) + end_b - 16u) : (end_b - 16u); \
            const uint u0_i  = sb >> 5; \
            const uint u1_i  = select(u0_i + 1u, 0u, u0_i + 1u == n32); \
            const uint u2_i  = select(u1_i + 1u, 0u, u1_i + 1u == n32); \
            const uint u3_i  = select(u2_i + 1u, 0u, u2_i + 1u == n32); \
            const uint boff  = sb & 31u; \
            const uint rsh   = (32u - boff) & 31u; \
            const uint nz_m  = (uint)(-(int)(boff != 0u)); \
            int tk = tk0 + sg_k * 2; \
            __attribute__((opencl_unroll_hint(1))) \
            for (; tk < tk1; tk += k_step) { \
                const uint r0 = tw[u0_i]; \
                const uint r1 = tw[u1_i]; \
                const uint r2 = tw[u2_i]; \
                const uint r3 = tw[u3_i]; \
                tw += w_step; \
                V4_GEN_EVEN_STEP_S32_REGS(r0, r1, r2, r3, 0u, 0, boff, rsh, nz_m, ka_v, m16_v, xp, a0, b0, a1, b1); \
                xp += x_step; \
            } \
        } \
    } \
    V4_M1_S32_EPILOGUE_128(a0, b0, a1, b1, half_sg, lane16, odd, wg_active, wg_n0, N, n_out, sg_n, sg_k, N_SGK, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);

#define V4_DEFINE_SOLO_S32_CONST_EVEN(KNAME, MODE) \
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1))) \
__kernel void KNAME( \
    __global const uint  *__restrict W_trel, \
    __global const float *__restrict X_rot, \
    __global const half  *__restrict Svh, \
    __global ushort      *__restrict Out_bf16, \
    __global float       *__restrict Partial, \
    const int N, const int n_out, const int K, const int h_mode \
) { \
    __local float slm_red[4][128]; \
    const int wg_n0    = (int)get_group_id(0) * 128; \
    const int k_splits = (int)get_num_groups(1); \
    V4_S32_M1_BODY_EVEN(MODE, 0u, 0u, 4, (int)get_group_id(1), X_rot) \
}

V4_DEFINE_SOLO_S32_CONST_EVEN(xefitq_v4_dec_m1_s32_k3p5, 1)
V4_DEFINE_SOLO_S32_CONST_EVEN(xefitq_v4_dec_m1_s32_k5,   2)

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_dec_m1_s32_gen_even(
    __global const uint  *__restrict W_trel,
    __global const float *__restrict X_rot,
    __global const half  *__restrict Svh,
    __global ushort      *__restrict Out_bf16,
    __global float       *__restrict Partial,
    const int N, const int n_out, const int K, const int h_mode,
    const uint n16_in, const uint mask16_in
) {
    __local float slm_red[4][128];
    const int wg_n0    = (int)get_group_id(0) * 128;
    const int k_splits = (int)get_num_groups(1);
    V4_S32_M1_BODY_EVEN(0, n16_in, mask16_in, 4, (int)get_group_id(1), X_rot)
}

#define V4_DEFINE_PAIR_S32_CONST_EVEN(KNAME, MODE) \
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1))) \
__kernel void KNAME( \
    __global const uint  *__restrict W_a, \
    __global const uint  *__restrict W_b, \
    __global const float *__restrict X_rot, \
    __global const half  *__restrict Svh_a, \
    __global const half  *__restrict Svh_b, \
    __global ushort      *__restrict Out_a, \
    __global ushort      *__restrict Out_b, \
    __global float       *__restrict Partial_a, \
    __global float       *__restrict Partial_b, \
    const int N_a, const int n_out_a, \
    const int N_b, const int n_out_b, \
    const int K, const int h_mode, \
    const int k_splits_a, const int k_splits_b, \
    const int xr_stride \
) { \
    __local float slm_red[4][128]; \
    const int tiles_a = N_a >> 7; \
    const int gid     = (int)get_group_id(0); \
    const int which   = (gid < tiles_a) ? 0 : 1; \
    __global const uint  *W_trel   = which ? W_b       : W_a; \
    __global const half  *Svh      = which ? Svh_b     : Svh_a; \
    __global ushort      *Out_bf16 = which ? Out_b     : Out_a; \
    __global float       *Partial  = which ? Partial_b : Partial_a; \
    const int N        = which ? N_b        : N_a; \
    const int n_out    = which ? n_out_b    : n_out_a; \
    const int wg_n0    = (which ? (gid - tiles_a) : gid) * 128; \
    const int k_splits = which ? k_splits_b : k_splits_a; \
    __global const float *Xr = X_rot + (size_t)(which * xr_stride); \
    V4_S32_M1_BODY_EVEN(MODE, 0u, 0u, 4, (int)get_group_id(1), Xr) \
}

V4_DEFINE_PAIR_S32_CONST_EVEN(xefitq_v4_pair_dec_m1_s32_k3p5, 1)
V4_DEFINE_PAIR_S32_CONST_EVEN(xefitq_v4_pair_dec_m1_s32_k5,   2)

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_pair_dec_m1_s32_gen_even(
    __global const uint  *__restrict W_a,
    __global const uint  *__restrict W_b,
    __global const float *__restrict X_rot,
    __global const half  *__restrict Svh_a,
    __global const half  *__restrict Svh_b,
    __global ushort      *__restrict Out_a,
    __global ushort      *__restrict Out_b,
    __global float       *__restrict Partial_a,
    __global float       *__restrict Partial_b,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int K, const int h_mode,
    const int k_splits_a, const int k_splits_b,
    const int xr_stride,
    const uint n16_a, const uint mask16_a,
    const uint n16_b, const uint mask16_b
) {
    __local float slm_red[4][128];
    const int tiles_a = N_a >> 7;
    const int gid     = (int)get_group_id(0);
    const int which   = (gid < tiles_a) ? 0 : 1;
    __global const uint  *W_trel   = which ? W_b       : W_a;
    __global const half  *Svh      = which ? Svh_b     : Svh_a;
    __global ushort      *Out_bf16 = which ? Out_b     : Out_a;
    __global float       *Partial  = which ? Partial_b : Partial_a;
    const int N        = which ? N_b        : N_a;
    const int n_out    = which ? n_out_b    : n_out_a;
    const int wg_n0    = (which ? (gid - tiles_a) : gid) * 128;
    const int k_splits = which ? k_splits_b : k_splits_a;
    const uint n16_p   = which ? n16_b      : n16_a;
    const uint m16_p   = which ? mask16_b   : mask16_a;
    __global const float *Xr = X_rot + (size_t)(which * xr_stride);
    V4_S32_M1_BODY_EVEN(0, n16_p, m16_p, 4, (int)get_group_id(1), Xr)
}

#define V4_DEFINE_TRIPLE_S32_CONST_EVEN(KNAME, MODE) \
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1))) \
__kernel void KNAME( \
    __global const uint  *__restrict W_a, \
    __global const uint  *__restrict W_b, \
    __global const uint  *__restrict W_c, \
    __global const float *__restrict X_rot, \
    __global const half  *__restrict Svh_a, \
    __global const half  *__restrict Svh_b, \
    __global const half  *__restrict Svh_c, \
    __global ushort      *__restrict Out_a, \
    __global ushort      *__restrict Out_b, \
    __global ushort      *__restrict Out_c, \
    __global float       *__restrict Partial_a, \
    __global float       *__restrict Partial_b, \
    __global float       *__restrict Partial_c, \
    const int N_a, const int n_out_a, \
    const int N_b, const int n_out_b, \
    const int N_c, const int n_out_c, \
    const int K, const int h_mode, \
    const int k_splits_a, const int k_splits_b, const int k_splits_c, \
    const int xr_stride \
) { \
    __local float slm_red[4][128]; \
    const int tiles_a = N_a >> 7; \
    const int tiles_b = N_b >> 7; \
    const int gid     = (int)get_group_id(0); \
    const int which   = (gid < tiles_a) ? 0 : ((gid < tiles_a + tiles_b) ? 1 : 2); \
    __global const uint  *W_trel   = (which == 0) ? W_a       : ((which == 1) ? W_b       : W_c); \
    __global const half  *Svh      = (which == 0) ? Svh_a     : ((which == 1) ? Svh_b     : Svh_c); \
    __global ushort      *Out_bf16 = (which == 0) ? Out_a     : ((which == 1) ? Out_b     : Out_c); \
    __global float       *Partial  = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : Partial_c); \
    const int N        = (which == 0) ? N_a        : ((which == 1) ? N_b        : N_c); \
    const int n_out    = (which == 0) ? n_out_a    : ((which == 1) ? n_out_b    : n_out_c); \
    const int lgid     = (which == 0) ? gid        : ((which == 1) ? (gid - tiles_a) : (gid - tiles_a - tiles_b)); \
    const int wg_n0    = lgid * 128; \
    const int k_splits = (which == 0) ? k_splits_a : ((which == 1) ? k_splits_b : k_splits_c); \
    __global const float *Xr = X_rot + (size_t)(which * xr_stride); \
    V4_S32_M1_BODY_EVEN(MODE, 0u, 0u, 4, (int)get_group_id(1), Xr) \
}

V4_DEFINE_TRIPLE_S32_CONST_EVEN(xefitq_v4_triple_dec_m1_s32_k3p5, 1)
V4_DEFINE_TRIPLE_S32_CONST_EVEN(xefitq_v4_triple_dec_m1_s32_k5,   2)

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_triple_dec_m1_s32_gen_even(
    __global const uint  *__restrict W_a,
    __global const uint  *__restrict W_b,
    __global const uint  *__restrict W_c,
    __global const float *__restrict X_rot,
    __global const half  *__restrict Svh_a,
    __global const half  *__restrict Svh_b,
    __global const half  *__restrict Svh_c,
    __global ushort      *__restrict Out_a,
    __global ushort      *__restrict Out_b,
    __global ushort      *__restrict Out_c,
    __global float       *__restrict Partial_a,
    __global float       *__restrict Partial_b,
    __global float       *__restrict Partial_c,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int N_c, const int n_out_c,
    const int K, const int h_mode,
    const int k_splits_a, const int k_splits_b, const int k_splits_c,
    const int xr_stride,
    const uint n16_a, const uint mask16_a,
    const uint n16_b, const uint mask16_b,
    const uint n16_c, const uint mask16_c
) {
    __local float slm_red[4][128];
    const int tiles_a = N_a >> 7;
    const int tiles_b = N_b >> 7;
    const int gid     = (int)get_group_id(0);
    const int which   = (gid < tiles_a) ? 0 : ((gid < tiles_a + tiles_b) ? 1 : 2);
    __global const uint  *W_trel   = (which == 0) ? W_a       : ((which == 1) ? W_b       : W_c);
    __global const half  *Svh      = (which == 0) ? Svh_a     : ((which == 1) ? Svh_b     : Svh_c);
    __global ushort      *Out_bf16 = (which == 0) ? Out_a     : ((which == 1) ? Out_b     : Out_c);
    __global float       *Partial  = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : Partial_c);
    const int N        = (which == 0) ? N_a        : ((which == 1) ? N_b        : N_c);
    const int n_out    = (which == 0) ? n_out_a    : ((which == 1) ? n_out_b    : n_out_c);
    const int lgid     = (which == 0) ? gid        : ((which == 1) ? (gid - tiles_a) : (gid - tiles_a - tiles_b));
    const int wg_n0    = lgid * 128;
    const int k_splits = (which == 0) ? k_splits_a : ((which == 1) ? k_splits_b : k_splits_c);
    const uint n16_p   = (which == 0) ? n16_a      : ((which == 1) ? n16_b      : n16_c);
    const uint m16_p   = (which == 0) ? mask16_a   : ((which == 1) ? mask16_b   : mask16_c);
    __global const float *Xr = X_rot + (size_t)(which * xr_stride);
    V4_S32_M1_BODY_EVEN(0, n16_p, m16_p, 4, (int)get_group_id(1), Xr)
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(512, 1, 1)))
__kernel void xefitq_v4_quad_dec_m1_s32_gen_even(
    __global const uint  *__restrict W_a,
    __global const uint  *__restrict W_b,
    __global const uint  *__restrict W_c,
    __global const uint  *__restrict W_d,
    __global const float *__restrict X_rot,
    __global const half  *__restrict Svh_a,
    __global const half  *__restrict Svh_b,
    __global const half  *__restrict Svh_c,
    __global const half  *__restrict Svh_d,
    __global ushort      *__restrict Out_a,
    __global ushort      *__restrict Out_b,
    __global ushort      *__restrict Out_c,
    __global ushort      *__restrict Out_d,
    __global float       *__restrict Partial_a,
    __global float       *__restrict Partial_b,
    __global float       *__restrict Partial_c,
    __global float       *__restrict Partial_d,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int N_c, const int n_out_c,
    const int N_d, const int n_out_d,
    const int K, const int h_mode,
    const int k_splits_a, const int k_splits_b, const int k_splits_c, const int k_splits_d,
    const int xr_stride,
    const uint n16_a, const uint mask16_a,
    const uint n16_b, const uint mask16_b,
    const uint n16_c, const uint mask16_c,
    const uint n16_d, const uint mask16_d
) {
    __local float slm_red[2][128];
    const int tiles_a = N_a >> 7;
    const int tiles_b = N_b >> 7;
    const int tiles_c = N_c >> 7;
    const int w_a = tiles_a * k_splits_a;
    const int w_b = tiles_b * k_splits_b;
    const int w_c = tiles_c * k_splits_c;
    const int wg  = (int)get_group_id(0);
    const int which = (wg < w_a) ? 0 : ((wg < w_a + w_b) ? 1 : ((wg < w_a + w_b + w_c) ? 2 : 3));
    const int loc   = (which == 0) ? wg : ((which == 1) ? (wg - w_a) : ((which == 2) ? (wg - w_a - w_b) : (wg - w_a - w_b - w_c)));
    const int tiles_p  = (which == 0) ? tiles_a    : ((which == 1) ? tiles_b    : ((which == 2) ? tiles_c    : (N_d >> 7)));
    const int k_splits = (which == 0) ? k_splits_a : ((which == 1) ? k_splits_b : ((which == 2) ? k_splits_c : k_splits_d));
    const int ks_wg_p  = loc / tiles_p;
    const int local_gid = loc - ks_wg_p * tiles_p;
    __global const uint  *W_trel   = (which == 0) ? W_a       : ((which == 1) ? W_b       : ((which == 2) ? W_c       : W_d));
    __global const half  *Svh      = (which == 0) ? Svh_a     : ((which == 1) ? Svh_b     : ((which == 2) ? Svh_c     : Svh_d));
    __global ushort      *Out_bf16 = (which == 0) ? Out_a     : ((which == 1) ? Out_b     : ((which == 2) ? Out_c     : Out_d));
    __global float       *Partial  = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : ((which == 2) ? Partial_c : Partial_d));
    const int N       = (which == 0) ? N_a     : ((which == 1) ? N_b     : ((which == 2) ? N_c     : N_d));
    const int n_out   = (which == 0) ? n_out_a : ((which == 1) ? n_out_b : ((which == 2) ? n_out_c : n_out_d));
    const uint n16_p  = (which == 0) ? n16_a   : ((which == 1) ? n16_b   : ((which == 2) ? n16_c   : n16_d));
    const uint m16_p  = (which == 0) ? mask16_a : ((which == 1) ? mask16_b : ((which == 2) ? mask16_c : mask16_d));
    const int wg_n0   = local_gid * 128;
    __global const float *Xr = X_rot + (size_t)(which * xr_stride);
    V4_S32_M1_BODY_EVEN(0, n16_p, m16_p, 2, ks_wg_p, Xr)
}

// H2 Flattened-1D L=1024 (N_SGK=4) Pair/Triple twins (0 dead Split-K WGs, 0-ULP identical to L=1024 Arm A!)
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_pair_dec_m1_s32_k5_flat_h2(
    __global const uint  *__restrict W_a,
    __global const uint  *__restrict W_b,
    __global const float *__restrict X_rot,
    __global const half  *__restrict Svh_a,
    __global const half  *__restrict Svh_b,
    __global ushort      *__restrict Out_a,
    __global ushort      *__restrict Out_b,
    __global float       *__restrict Partial_a,
    __global float       *__restrict Partial_b,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int K, const int h_mode,
    const int k_splits_a, const int k_splits_b,
    const int xr_stride
) {
    __local float slm_red[4][128];
    const int tiles_a = N_a >> 7;
    const int w_a     = tiles_a * k_splits_a;
    const int wg      = (int)get_group_id(0);
    const int which   = (wg < w_a) ? 0 : 1;
    const int loc     = which ? (wg - w_a) : wg;
    const int tiles_p = which ? (N_b >> 7) : tiles_a;
    const int k_splits = which ? k_splits_b : k_splits_a;
    const int ks_wg_p  = loc / tiles_p;
    const int wg_n0    = (loc - ks_wg_p * tiles_p) * 128;
    __global const uint  *W_trel   = which ? W_b       : W_a;
    __global const half  *Svh      = which ? Svh_b     : Svh_a;
    __global ushort      *Out_bf16 = which ? Out_b     : Out_a;
    __global float       *Partial  = which ? Partial_b : Partial_a;
    const int N     = which ? N_b     : N_a;
    const int n_out = which ? n_out_b : n_out_a;
    __global const float *Xr = X_rot + (size_t)(which * xr_stride);
    V4_S32_M1_BODY_EVEN(2, 0u, 0u, 4, ks_wg_p, Xr)
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_pair_dec_m1_s32_gen_even_flat_h2(
    __global const uint  *__restrict W_a,
    __global const uint  *__restrict W_b,
    __global const float *__restrict X_rot,
    __global const half  *__restrict Svh_a,
    __global const half  *__restrict Svh_b,
    __global ushort      *__restrict Out_a,
    __global ushort      *__restrict Out_b,
    __global float       *__restrict Partial_a,
    __global float       *__restrict Partial_b,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int K, const int h_mode,
    const int k_splits_a, const int k_splits_b,
    const int xr_stride,
    const uint n16_a, const uint mask16_a,
    const uint n16_b, const uint mask16_b
) {
    __local float slm_red[4][128];
    const int tiles_a = N_a >> 7;
    const int w_a     = tiles_a * k_splits_a;
    const int wg      = (int)get_group_id(0);
    const int which   = (wg < w_a) ? 0 : 1;
    const int loc     = which ? (wg - w_a) : wg;
    const int tiles_p = which ? (N_b >> 7) : tiles_a;
    const int k_splits = which ? k_splits_b : k_splits_a;
    const int ks_wg_p  = loc / tiles_p;
    const int wg_n0    = (loc - ks_wg_p * tiles_p) * 128;
    __global const uint  *W_trel   = which ? W_b       : W_a;
    __global const half  *Svh      = which ? Svh_b     : Svh_a;
    __global ushort      *Out_bf16 = which ? Out_b     : Out_a;
    __global float       *Partial  = which ? Partial_b : Partial_a;
    const int N        = which ? N_b        : N_a;
    const int n_out    = which ? n_out_b    : n_out_a;
    const uint n16_p   = which ? n16_b      : n16_a;
    const uint m16_p   = which ? mask16_b   : mask16_a;
    __global const float *Xr = X_rot + (size_t)(which * xr_stride);
    V4_S32_M1_BODY_EVEN(0, n16_p, m16_p, 4, ks_wg_p, Xr)
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_triple_dec_m1_s32_gen_even_flat_h2(
    __global const uint  *__restrict W_a,
    __global const uint  *__restrict W_b,
    __global const uint  *__restrict W_c,
    __global const float *__restrict X_rot,
    __global const half  *__restrict Svh_a,
    __global const half  *__restrict Svh_b,
    __global const half  *__restrict Svh_c,
    __global ushort      *__restrict Out_a,
    __global ushort      *__restrict Out_b,
    __global ushort      *__restrict Out_c,
    __global float       *__restrict Partial_a,
    __global float       *__restrict Partial_b,
    __global float       *__restrict Partial_c,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int N_c, const int n_out_c,
    const int K, const int h_mode,
    const int k_splits_a, const int k_splits_b, const int k_splits_c,
    const int xr_stride,
    const uint n16_a, const uint mask16_a,
    const uint n16_b, const uint mask16_b,
    const uint n16_c, const uint mask16_c
) {
    __local float slm_red[4][128];
    const int tiles_a = N_a >> 7;
    const int tiles_b = N_b >> 7;
    const int w_a     = tiles_a * k_splits_a;
    const int w_b     = tiles_b * k_splits_b;
    const int wg      = (int)get_group_id(0);
    const int which   = (wg < w_a) ? 0 : ((wg < w_a + w_b) ? 1 : 2);
    const int loc     = (which == 0) ? wg : ((which == 1) ? (wg - w_a) : (wg - w_a - w_b));
    const int tiles_p  = (which == 0) ? tiles_a    : ((which == 1) ? tiles_b    : (N_c >> 7));
    const int k_splits = (which == 0) ? k_splits_a : ((which == 1) ? k_splits_b : k_splits_c);
    const int ks_wg_p  = loc / tiles_p;
    const int wg_n0    = (loc - ks_wg_p * tiles_p) * 128;
    __global const uint  *W_trel   = (which == 0) ? W_a       : ((which == 1) ? W_b       : W_c);
    __global const half  *Svh      = (which == 0) ? Svh_a     : ((which == 1) ? Svh_b     : Svh_c);
    __global ushort      *Out_bf16 = (which == 0) ? Out_a     : ((which == 1) ? Out_b     : Out_c);
    __global float       *Partial  = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : Partial_c);
    const int N        = (which == 0) ? N_a        : ((which == 1) ? N_b        : N_c);
    const int n_out    = (which == 0) ? n_out_a    : ((which == 1) ? n_out_b    : n_out_c);
    const uint n16_p   = (which == 0) ? n16_a      : ((which == 1) ? n16_b      : n16_c);
    const uint m16_p   = (which == 0) ? mask16_a   : ((which == 1) ? mask16_b   : mask16_c);
    __global const float *Xr = X_rot + (size_t)(which * xr_stride);
    V4_S32_M1_BODY_EVEN(0, n16_p, m16_p, 4, ks_wg_p, Xr)
}

#undef V4_DEFINE_TRIPLE_S32_CONST_EVEN
#undef V4_DEFINE_PAIR_S32_CONST_EVEN
#undef V4_DEFINE_SOLO_S32_CONST_EVEN
#undef V4_S32_M1_BODY_EVEN
#undef V4_GEN_EVEN_STEP_S32_REGS
#undef V4_GEN_EVEN_M05_STEP_XP
#undef V4_BRES_RUNG_LOOP
#undef V4_BRES_STEP_S32_XP
#undef V4_EXTR16_C
#undef V4_SEL_W4
#undef V4_M05_SEL_ALL
#undef V4_M05_SEL_LO
#undef V4_K6_FAST_STEP_S32_XP
#undef V4_K5_FAST_STEP_S32_XP
#undef V4_SHL128_STEP
#undef V4_K3P5_STEP_S32_F8

// Packed 4-way Quad M=1 SIMD32 (both k=3 & k=4: L=512 N_SGK=2 for wave-balanced 224-WG split-K on 32 Xe-cores)
#define V4_DEFINE_QUAD_S32(KNAME, IS_K4, LSIZE, N_SGK) \
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(LSIZE, 1, 1))) \
__kernel void KNAME( \
    __global const uint  *__restrict W_a, \
    __global const uint  *__restrict W_b, \
    __global const uint  *__restrict W_c, \
    __global const uint  *__restrict W_d, \
    __global const float *__restrict X_rot, \
    __global const half  *__restrict Svh_a, \
    __global const half  *__restrict Svh_b, \
    __global const half  *__restrict Svh_c, \
    __global const half  *__restrict Svh_d, \
    __global ushort      *__restrict Out_a, \
    __global ushort      *__restrict Out_b, \
    __global ushort      *__restrict Out_c, \
    __global ushort      *__restrict Out_d, \
    __global float       *__restrict Partial_a, \
    __global float       *__restrict Partial_b, \
    __global float       *__restrict Partial_c, \
    __global float       *__restrict Partial_d, \
    const int N_a, const int n_out_a, \
    const int N_b, const int n_out_b, \
    const int N_c, const int n_out_c, \
    const int N_d, const int n_out_d, \
    const int K, const int h_mode, \
    const int k_splits_a, const int k_splits_b, const int k_splits_c, const int k_splits_d, \
    const int xr_stride \
) { \
    __local float slm_red[N_SGK][128]; \
    const int tiles_a = N_a >> 7; \
    const int tiles_b = N_b >> 7; \
    const int tiles_c = N_c >> 7; \
    const int tiles_d = N_d >> 7; \
    const int w_a = tiles_a * k_splits_a; \
    const int w_b = tiles_b * k_splits_b; \
    const int w_c = tiles_c * k_splits_c; \
    const int wg  = (int)get_group_id(0); \
    const int which = (wg < w_a) ? 0 : ((wg < w_a + w_b) ? 1 : ((wg < w_a + w_b + w_c) ? 2 : 3)); \
    const int loc   = (which == 0) ? wg : ((which == 1) ? (wg - w_a) : ((which == 2) ? (wg - w_a - w_b) : (wg - w_a - w_b - w_c))); \
    const int tiles_p  = (which == 0) ? tiles_a    : ((which == 1) ? tiles_b    : ((which == 2) ? tiles_c    : tiles_d)); \
    const int k_splits = (which == 0) ? k_splits_a : ((which == 1) ? k_splits_b : ((which == 2) ? k_splits_c : k_splits_d)); \
    const int ks_wg_p  = loc / tiles_p; \
    const int local_gid = loc - ks_wg_p * tiles_p; \
    __global const uint  *W_trel   = (which == 0) ? W_a       : ((which == 1) ? W_b       : ((which == 2) ? W_c       : W_d)); \
    __global const half  *Svh      = (which == 0) ? Svh_a     : ((which == 1) ? Svh_b     : ((which == 2) ? Svh_c     : Svh_d)); \
    __global ushort      *Out_bf16 = (which == 0) ? Out_a     : ((which == 1) ? Out_b     : ((which == 2) ? Out_c     : Out_d)); \
    __global float       *Partial  = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : ((which == 2) ? Partial_c : Partial_d)); \
    const int N       = (which == 0) ? N_a     : ((which == 1) ? N_b     : ((which == 2) ? N_c     : N_d)); \
    const int n_out   = (which == 0) ? n_out_a : ((which == 1) ? n_out_b : ((which == 2) ? n_out_c : n_out_d)); \
    const int wg_n0   = local_gid * 128; \
    __global const float *Xr = X_rot + (size_t)(which * xr_stride); \
    V4_S32_M1_BODY(IS_K4, N_SGK, ks_wg_p, Xr) \
}

V4_DEFINE_QUAD_S32(xefitq_v4_quad_dec_m1_s32_k3, 0, 512, 2)
V4_DEFINE_QUAD_S32(xefitq_v4_quad_dec_m1_s32_k4, 1, 512, 2)

// ===========================================================================
// (8) Fused RMSNorm + suh + H_16 (+ Optional Zero-Clamp 0x4B400000 A8 Quant)
//     1 WG per token row, Local = 128 (8 SGs x 16 lanes).
//     suh_mode: 0 = none, 1 = bit-1 packed uint8 (+1/-1), 2 = fp16_sq half[K]
//     emit_a8:  0 = FP16 x_h16 only, 1 = also emit char A_i8 + float A_scale
// ===========================================================================
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_rmsnorm_had16_fuse(
    __global const ushort *__restrict X_bf16,    // [M, K] BF16 input
    __global const ushort *__restrict NormW_bf16,// [K] BF16 RMSNorm weight
    __global const uchar  *__restrict Suh_bit1,  // [K/8] bit-1 Rademacher (suh_mode==1)
    __global const half   *__restrict Suh_f16,   // [K] fp16_sq scales (suh_mode==2)
    __global half         *__restrict Out_h16,   // [M, K] FP16 transformed output
    __global char         *__restrict Out_a8,    // [M, K] INT8 output (emit_a8!=0)
    __global float        *__restrict Out_asc,   // [M] FP32 row scale (emit_a8!=0)
    const int M,
    const int K,
    const float eps,
    const int suh_mode,
    const int emit_a8
) {
    __local float slm_red[8];
    __local float slm_amax[8];
    const int row  = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (row >= M) return;

    __global const ushort *xr = X_bf16 + (size_t)row * (size_t)K;
    __global half *yr         = Out_h16 + (size_t)row * (size_t)K;

    float sum_sq = 0.0f;
    for (int k = tid; k < K; k += 128) {
        const float v = v4_bf16_to_f32(xr[k]);
        sum_sq = fma(v, v, sum_sq);
    }
    const float sg_sum = sub_group_reduce_add(sum_sq);
    if (lane == 0) slm_red[sg] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float total_sq = (slm_red[0] + slm_red[1]) + (slm_red[2] + slm_red[3])
                         + (slm_red[4] + slm_red[5]) + (slm_red[6] + slm_red[7]);
    const float inv_rms = rsqrt(total_sq / (float)K + eps);

    float local_amax = 0.0f;
    for (int k_blk = sg * 16; k_blk < K; k_blk += 128) {
        const int idx = k_blk + lane;
        float v = v4_bf16_to_f32(xr[idx]) * inv_rms * v4_bf16_to_f32(NormW_bf16[idx]);
        if (suh_mode == 1) {
            const uint bit = (uint)((Suh_bit1[idx >> 3] >> (idx & 7)) & 1u);
            v = select(v, -v, bit != 0u);
        } else if (suh_mode == 2) {
            v *= (float)Suh_f16[idx];
        }
        const float h = v4_fwht16_lane(v, lane) * V4_INV_SQRT16;
        yr[idx] = (half)h;
        if (emit_a8) local_amax = fmax(local_amax, fabs(h));
    }

    if (emit_a8) {
        const float sg_amax = sub_group_reduce_max(local_amax);
        if (lane == 0) slm_amax[sg] = sg_amax;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float row_amax = fmax(
            fmax(fmax(slm_amax[0], slm_amax[1]), fmax(slm_amax[2], slm_amax[3])),
            fmax(fmax(slm_amax[4], slm_amax[5]), fmax(slm_amax[6], slm_amax[7])));
        const float a_scale = fmax(row_amax * (1.0f / 127.0f), 1e-8f);
        const float inv_s   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        if (tid == 0) Out_asc[row] = a_scale;

        __global char *ar = Out_a8 + (size_t)row * (size_t)K;
        for (int k = tid; k < K; k += 128) {
            const float biased = fma((float)yr[k], inv_s, V4_FP32_MAGIC_BIAS);
            ar[k] = (char)(as_uint(biased) & 0xFFu);
        }
    }
}

// ===========================================================================
// (9, 10) M = 1..16 Speculative Verify — Zero-SLM 0x3600 INT8 DPAS
//         Bit-identical across M = 1, 2, 4, 8, 16 (raw-bit invariant).
//         Grid: (N / 64 * 64, ceil(M / 16), 1), Local: (64, 1, 1)
// ===========================================================================
inline float8 v4_load_f8_bounded(__global const float *ptr, const int avail) {
    if (avail >= 8) return vload8(0, ptr);
    return (float8)(
        (0 < avail) ? ptr[0] : 0.0f, (1 < avail) ? ptr[1] : 0.0f,
        (2 < avail) ? ptr[2] : 0.0f, (3 < avail) ? ptr[3] : 0.0f,
        (4 < avail) ? ptr[4] : 0.0f, (5 < avail) ? ptr[5] : 0.0f,
        (6 < avail) ? ptr[6] : 0.0f, (7 < avail) ? ptr[7] : 0.0f);
}

// Unpack one canonical 16x16 K=4.0 tile into 4 packed int8x4 words (k=0..15) for lane's
// own column col = (lane >> 1) + ((lane & 1) << 3) using ONLY 2 shuffle_xor(..., 1).
inline int4 v4_tile16_i8_k4(__global const uint *__restrict tw, const int lane) {
    V4_READ_TILE_K4_PAIR(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane);
    const int c0_lo = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w0, prev0, 28u), v4_extract_k4_b16(w0, prev0, 24u),
        v4_extract_k4_b16(w1, w0,    28u), v4_extract_k4_b16(w1, w0,    24u));
    const int c0_hi = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w0, prev0, 20u), v4_extract_k4_b16(w0, prev0, 16u),
        v4_extract_k4_b16(w1, w0,    20u), v4_extract_k4_b16(w1, w0,    16u));
    const int c1_lo = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w0, prev0, 12u), v4_extract_k4_b16(w0, prev0,  8u),
        v4_extract_k4_b16(w1, w0,    12u), v4_extract_k4_b16(w1, w0,     8u));
    const int c1_hi = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w0, prev0,  4u), v4_extract_k4_b16(w0, prev0,  0u),
        v4_extract_k4_b16(w1, w0,     4u), v4_extract_k4_b16(w1, w0,     0u));
    const int odd = lane & 1;
    const int recv_lo = sub_group_shuffle_xor((odd == 0) ? c1_lo : c0_lo, 1);
    const int recv_hi = sub_group_shuffle_xor((odd == 0) ? c1_hi : c0_hi, 1);
    return (int4)(
        (odd == 0) ? c0_lo : recv_lo,
        (odd == 0) ? recv_lo : c1_lo,
        (odd == 0) ? c0_hi : recv_hi,
        (odd == 0) ? recv_hi : c1_hi);
}

// Same for canonical 16x16 K=2.0 tile (16 u32/tile = 64 B)
inline int4 v4_tile16_i8_k2(__global const uint *__restrict tw, const int lane) {
    V4_READ_TILE_K2(tw, lane, w0);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w0, 15u), lane);
    const int c0_lo = v4_quad_cubic02_3600_i8(
        v4_extract_k2_b16(w0, prev0, 30u), v4_extract_k2_b16(w0, prev0, 28u),
        v4_extract_k2_b16(w0, prev0, 14u), v4_extract_k2_b16(w0, prev0, 12u));
    const int c0_hi = v4_quad_cubic02_3600_i8(
        v4_extract_k2_b16(w0, prev0, 26u), v4_extract_k2_b16(w0, prev0, 24u),
        v4_extract_k2_b16(w0, prev0, 10u), v4_extract_k2_b16(w0, prev0,  8u));
    const int c1_lo = v4_quad_cubic02_3600_i8(
        v4_extract_k2_b16(w0, prev0, 22u), v4_extract_k2_b16(w0, prev0, 20u),
        v4_extract_k2_b16(w0, prev0,  6u), v4_extract_k2_b16(w0, prev0,  4u));
    const int c1_hi = v4_quad_cubic02_3600_i8(
        v4_extract_k2_b16(w0, prev0, 18u), v4_extract_k2_b16(w0, prev0, 16u),
        v4_extract_k2_b16(w0, prev0,  2u), v4_extract_k2_b16(w0, prev0,  0u));
    const int odd = lane & 1;
    const int recv_lo = sub_group_shuffle_xor((odd == 0) ? c1_lo : c0_lo, 1);
    const int recv_hi = sub_group_shuffle_xor((odd == 0) ? c1_hi : c0_hi, 1);
    return (int4)(
        (odd == 0) ? c0_lo : recv_lo,
        (odd == 0) ? recv_lo : c1_lo,
        (odd == 0) ? c0_hi : recv_hi,
        (odd == 0) ? recv_hi : c1_hi);
}

// 4-bit cyclic left-rotate pull permutation: v_out[l] = v_in[((l & 7) << 1) | ((l >> 3) & 1)]
// Maps permuted DPAS column order my_col = (l >> 1) | ((l & 1) << 3) back to natural lane order.
inline float v4_rotl4_lane_f32(float v, const int lane) {
    const float p1 = sub_group_shuffle_xor(v, 3);
    v = (((lane ^ (lane >> 1)) & 1) != 0) ? p1 : v;
    const float p2 = sub_group_shuffle_xor(v, 6);
    v = ((((lane >> 1) ^ (lane >> 2)) & 1) != 0) ? p2 : v;
    const float p3 = sub_group_shuffle_xor(v, 12);
    v = ((((lane >> 2) ^ (lane >> 3)) & 1) != 0) ? p3 : v;
    return v;
}

// Unpack canonical 16x16 K=4.0 tile (32 u32/tile) into natural column order col = n0 + lane.
inline int4 v4_tile16_i8_k4_nat(__global const uint *__restrict tw, const int lane) {
    const uint2 raw = vload2((size_t)(((lane & 7) << 1) | (lane >> 3)), tw);
    const int  ch   = lane >> 3;
    const uint px   = sub_group_shuffle_xor(raw.x, 8u);
    const uint py   = sub_group_shuffle_xor(raw.y, 8u);
    const uint ry_o = (ch == 0) ? py : raw.y;
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev_ry = select(sub_group_shuffle_up(ry_o, 1u), sub_group_broadcast(raw.y, 15u), (lane & 7) == 0);
#else
    const uint prev_ry = intel_sub_group_shuffle_up(ry_o, ry_o, 1u);
#endif
    const ushort2 hx  = as_ushort2(raw.x), hy  = as_ushort2(raw.y);
    const ushort2 hpx = as_ushort2(px),    hpy = as_ushort2(py);
    const ushort2 hpr = as_ushort2(prev_ry);
    const uint v0_e = as_uint((ushort2)((ch == 0) ? hx.s0  : hpx.s1, (ch == 0) ? hpr.s1 : hpx.s0));
    const uint v1_e = as_uint((ushort2)((ch == 0) ? hy.s0  : hpy.s1, (ch == 0) ? hx.s1  : hpy.s0));
    const uint v0_o = as_uint((ushort2)((ch == 0) ? hpx.s0 : hx.s1,  (ch == 0) ? hy.s1  : hx.s0));
    const uint v1_o = as_uint((ushort2)((ch == 0) ? hpy.s0 : hy.s1,  (ch == 0) ? hpx.s1 : hy.s0));
    const int q0 = v4_quad_cubic02_3600_i8((ushort)(v0_e >> 12), (ushort)(v0_e >> 8), (ushort)(v1_e >> 12), (ushort)(v1_e >> 8));
    const int q1 = v4_quad_cubic02_3600_i8((ushort)(v0_o >> 12), (ushort)(v0_o >> 8), (ushort)(v1_o >> 12), (ushort)(v1_o >> 8));
    const int q2 = v4_quad_cubic02_3600_i8((ushort)(v0_e >>  4), (ushort)(v0_e >> 0), (ushort)(v1_e >>  4), (ushort)(v1_e >> 0));
    const int q3 = v4_quad_cubic02_3600_i8((ushort)(v0_o >>  4), (ushort)(v0_o >> 0), (ushort)(v1_o >>  4), (ushort)(v1_o >> 0));
    return (int4)(q0, q1, q2, q3);
}

// Unpack canonical 16x16 K=3.0 tile (24 u32/tile) into natural column order col = n0 + lane.
inline int4 v4_tile16_i8_k3_nat(__global const uint *__restrict tw, const int lane) {
    const int base = (lane & 7) * 3 + (lane >> 3);
    const uint r0 = tw[base];
    const uint r1 = tw[base + 1];
    const int  ch = lane >> 3;
    const uint p0 = sub_group_shuffle_xor(r0, 8u);
    const uint p1 = sub_group_shuffle_xor(r1, 8u);
    const uint t0 = (ch == 0) ? r0 : p0;
    const uint t1 = (ch == 0) ? r1 : r0;
    const uint t2 = (ch == 0) ? p1 : r1;
    const uint u2_o = t2 >> 16;
#ifdef XEFITQ_PORTABLE_CPU
    const uint prev_e = select(sub_group_shuffle_up(u2_o, 1u), sub_group_broadcast(u2_o, 7u), (lane & 7) == 0);
#else
    const uint prev_e = intel_sub_group_shuffle_up(u2_o, u2_o, 1u);
#endif
    const uint u0_e = t0 & 0xFFFFu, u1_e = t0 >> 16;
    const uint u2_e = t1 & 0xFFFFu, u0_o = t1 >> 16;
    const uint u1_o = t2 & 0xFFFFu;
    int q0, q2;
    {
        const uint hi_e = (prev_e << 16) | u0_e;
        const uint lo_e = (u1_e << 16) | u2_e;
        const uint a_e  = (ch == 0) ? hi_e : ((hi_e << 12) | (lo_e >> 20));
        const uint b_e  = (ch == 0) ? ((hi_e << 20) | (lo_e >> 12)) : lo_e;
        q0 = v4_quad_cubic02_3600_i8((ushort)(a_e >> 13), (ushort)(a_e >> 10), (ushort)(b_e >> 9), (ushort)(b_e >> 6));
        q2 = v4_quad_cubic02_3600_i8((ushort)(a_e >>  7), (ushort)(a_e >>  4), (ushort)(b_e >> 3), (ushort)(b_e >> 0));
    }
    const uint hi_o = (u2_e << 16) | u0_o;
    const uint lo_o = (u1_o << 16) | u2_o;
    const uint a_o  = (ch == 0) ? hi_o : ((hi_o << 12) | (lo_o >> 20));
    const uint b_o  = (ch == 0) ? ((hi_o << 20) | (lo_o >> 12)) : lo_o;
    const int q1 = v4_quad_cubic02_3600_i8((ushort)(a_o >> 13), (ushort)(a_o >> 10), (ushort)(b_o >> 9), (ushort)(b_o >> 6));
    const int q3 = v4_quad_cubic02_3600_i8((ushort)(a_o >>  7), (ushort)(a_o >>  4), (ushort)(b_o >> 3), (ushort)(b_o >> 0));
    return (int4)(q0, q1, q2, q3);
}

#ifndef XEFITQ_PORTABLE_CPU
// (9) K=4.0 Xe2 hardware INT8 DPAS verify (canonical [K/16, N/16, 32] uint32, 0 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
__kernel void xefitq_v4_xmx_m16_i8_verify(
    __global const char  *__restrict A_i8,   // [M, K] INT8 activations
    __global const float *__restrict A_sc,   // [M] FP32 activation row scales
    __global const uint  *__restrict W_t16,  // [K/16, N/16, 32] uint32
    __global const half  *__restrict Svh,    // [N] FP16 output scales
    __global ushort      *__restrict C_bf16, // [M, N] BF16 output
    const int M,
    const int K,
    const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tn   = (int)get_group_id(0) * 4 + sg;
    const int n0   = tn << 4;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int my_col  = (lane >> 1) + ((lane & 1) << 3);
    const int col     = n0 + my_col;
    const int tiles_n = N >> 4;
    const int tiles_k = K >> 4;
    const bool has_m1 = (rm0 + 8 < M);

    int8 c0 = (int8)(0);
    int8 c1 = (int8)(0);

    for (int tk = 0; tk < tiles_k; tk += 2) {
        const int4 b_lo = v4_tile16_i8_k4(W_t16 + ((size_t)tk * (size_t)tiles_n + (size_t)tn) * 32u, lane);
        const int4 b_hi = v4_tile16_i8_k4(W_t16 + ((size_t)(tk + 1) * (size_t)tiles_n + (size_t)tn) * 32u, lane);
        const int8 b_vec = (int8)(b_lo, b_hi);
        const int k0 = tk << 4;
        ushort ab0[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab0);
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab0[0])), b_vec, c0);
        if (has_m1) {
            ushort ab1[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab1);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab1[0])), b_vec, c1);
        }
    }

    const float sc_w = V4_SCALE_3600_F32 * (float)Svh[col];
    const float8 sa0 = v4_load_f8_bounded(A_sc + rm0, M - rm0);
    const float8 f0  = convert_float8(c0) * (sa0 * sc_w);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (rm0 + r < M) C_bf16[(size_t)(rm0 + r) * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(f0[r]);
    }
    if (has_m1) {
        const float8 sa1 = v4_load_f8_bounded(A_sc + rm0 + 8, M - (rm0 + 8));
        const float8 f1  = convert_float8(c1) * (sa1 * sc_w);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + 8 + r < M) C_bf16[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(f1[r]);
        }
    }
}

// (9b) K=3.0 twin for M = 1..16 speculative verify (canonical [K/16, N/16, 24] uint32, 0 B SLM)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
__kernel void xefitq_v4_xmx_m16_i8_verify_k3(
    __global const char  *__restrict A_i8,
    __global const float *__restrict A_sc,
    __global const uint  *__restrict W_t16,  // [K/16, N/16, 24] uint32
    __global const half  *__restrict Svh,
    __global ushort      *__restrict C_bf16,
    const int M,
    const int K,
    const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tn   = (int)get_group_id(0) * 4 + sg;
    const int n0   = tn << 4;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col     = n0 + lane;
    const int tiles_n = N >> 4;
    const int tiles_k = K >> 4;
    const bool has_m1 = (rm0 + 8 < M);

    int8 c0 = (int8)(0);
    int8 c1 = (int8)(0);

    for (int tk = 0; tk < tiles_k; tk += 2) {
        const int4 b_lo = v4_tile16_i8_k3_nat(W_t16 + ((size_t)tk * (size_t)tiles_n + (size_t)tn) * 24u, lane);
        const int4 b_hi = v4_tile16_i8_k3_nat(W_t16 + ((size_t)(tk + 1) * (size_t)tiles_n + (size_t)tn) * 24u, lane);
        const int8 b_vec = (int8)(b_lo, b_hi);
        const int k0 = tk << 4;
        ushort ab0[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab0);
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab0[0])), b_vec, c0);
        if (has_m1) {
            ushort ab1[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab1);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab1[0])), b_vec, c1);
        }
    }

    const float sc_w = V4_SCALE_3600_F32 * (float)Svh[col];
    const float8 sa0 = v4_load_f8_bounded(A_sc + rm0, M - rm0);
    const float8 f0  = convert_float8(c0) * (sa0 * sc_w);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (rm0 + r < M) C_bf16[(size_t)(rm0 + r) * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(f0[r]);
    }
    if (has_m1) {
        const float8 sa1 = v4_load_f8_bounded(A_sc + rm0 + 8, M - (rm0 + 8));
        const float8 f1  = convert_float8(c1) * (sa1 * sc_w);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + 8 + r < M) C_bf16[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(f1[r]);
        }
    }
}

// (10) K=2.0 twin for M = 1..16 speculative verify (canonical [K/16, N/16, 16] uint32)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
__kernel void xefitq_v4_xmx_m16_i8_verify_k2(
    __global const char  *__restrict A_i8,
    __global const float *__restrict A_sc,
    __global const uint  *__restrict W_t16,  // [K/16, N/16, 16] uint32
    __global const half  *__restrict Svh,
    __global ushort      *__restrict C_bf16,
    const int M,
    const int K,
    const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tn   = (int)get_group_id(0) * 4 + sg;
    const int n0   = tn << 4;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int my_col  = (lane >> 1) + ((lane & 1) << 3);
    const int col     = n0 + my_col;
    const int tiles_n = N >> 4;
    const int tiles_k = K >> 4;
    const bool has_m1 = (rm0 + 8 < M);

    int8 c0 = (int8)(0);
    int8 c1 = (int8)(0);

    for (int tk = 0; tk < tiles_k; tk += 2) {
        const int4 b_lo = v4_tile16_i8_k2(W_t16 + ((size_t)tk * (size_t)tiles_n + (size_t)tn) * 16u, lane);
        const int4 b_hi = v4_tile16_i8_k2(W_t16 + ((size_t)(tk + 1) * (size_t)tiles_n + (size_t)tn) * 16u, lane);
        const int8 b_vec = (int8)(b_lo, b_hi);
        const int k0 = tk << 4;
        ushort ab0[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab0);
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab0[0])), b_vec, c0);
        if (has_m1) {
            ushort ab1[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab1);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab1[0])), b_vec, c1);
        }
    }

    const float sc_w = V4_SCALE_3600_F32 * (float)Svh[col];
    const float8 sa0 = v4_load_f8_bounded(A_sc + rm0, M - rm0);
    const float8 f0  = convert_float8(c0) * (sa0 * sc_w);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (rm0 + r < M) C_bf16[(size_t)(rm0 + r) * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(f0[r]);
    }
    if (has_m1) {
        const float8 sa1 = v4_load_f8_bounded(A_sc + rm0 + 8, M - (rm0 + 8));
        const float8 f1  = convert_float8(c1) * (sa1 * sc_w);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + 8 + r < M) C_bf16[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(f1[r]);
        }
    }
}

// (10b) M = 1..16 Speculative Verify with Fused H_128_out + Arbitrary ldc/col_off/n_out (k=4, k=3, k=2)
//       Grid: (N / 128, ceil(M / 16), 1), Local: (128, 1, 1) (8 SGs x 16 cols = 1 full H_128 block).
//       4 KiB SLM (slm_epi[8][8][16]), 128-GRF 0 B spill, bit-identical across M = 1, 2, 4, 8, 16!
#define V4_VERIFY_H128_EPI8(CVEC, ROFF, UNPERM) \
    do { \
        if (apply_h128 != 0) { \
            float8 _fv = convert_float8(CVEC); \
            if (UNPERM) { \
                _fv = (float8)( \
                    v4_rotl4_lane_f32(_fv.s0, lane), v4_rotl4_lane_f32(_fv.s1, lane), \
                    v4_rotl4_lane_f32(_fv.s2, lane), v4_rotl4_lane_f32(_fv.s3, lane), \
                    v4_rotl4_lane_f32(_fv.s4, lane), v4_rotl4_lane_f32(_fv.s5, lane), \
                    v4_rotl4_lane_f32(_fv.s6, lane), v4_rotl4_lane_f32(_fv.s7, lane)); \
            } \
            const float8 _w = (float8)( \
                v4_fwht16_lane(_fv.s0, lane), v4_fwht16_lane(_fv.s1, lane), \
                v4_fwht16_lane(_fv.s2, lane), v4_fwht16_lane(_fv.s3, lane), \
                v4_fwht16_lane(_fv.s4, lane), v4_fwht16_lane(_fv.s5, lane), \
                v4_fwht16_lane(_fv.s6, lane), v4_fwht16_lane(_fv.s7, lane)); \
            intel_sub_group_block_write8((__local uint *)&slm_epi[sg][0][0], as_uint8(_w)); \
            barrier(CLK_LOCAL_MEM_FENCE); \
            const int _row = rm0 + (ROFF) + sg; \
            if (_row < M) { \
                const float _s0 = slm_epi[0][sg][lane], _s1 = slm_epi[1][sg][lane]; \
                const float _s2 = slm_epi[2][sg][lane], _s3 = slm_epi[3][sg][lane]; \
                const float _s4 = slm_epi[4][sg][lane], _s5 = slm_epi[5][sg][lane]; \
                const float _s6 = slm_epi[6][sg][lane], _s7 = slm_epi[7][sg][lane]; \
                const float _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
                const float _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
                const float _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
                const float _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
                const float _sc = A_sc[_row] * (w_scale * V4_INV_SQRT128); \
                const float _y0 = (_b0 + _b4) * (_sc * (float)Svh[wg_n0 +   0 + lane]); \
                const float _y1 = (_b1 + _b5) * (_sc * (float)Svh[wg_n0 +  16 + lane]); \
                const float _y2 = (_b2 + _b6) * (_sc * (float)Svh[wg_n0 +  32 + lane]); \
                const float _y3 = (_b3 + _b7) * (_sc * (float)Svh[wg_n0 +  48 + lane]); \
                const float _y4 = (_b0 - _b4) * (_sc * (float)Svh[wg_n0 +  64 + lane]); \
                const float _y5 = (_b1 - _b5) * (_sc * (float)Svh[wg_n0 +  80 + lane]); \
                const float _y6 = (_b2 - _b6) * (_sc * (float)Svh[wg_n0 +  96 + lane]); \
                const float _y7 = (_b3 - _b7) * (_sc * (float)Svh[wg_n0 + 112 + lane]); \
                __global ushort *_dst = C_bf16 + (size_t)_row * (size_t)ldc + (size_t)(col_off + wg_n0); \
                if (wg_n0 +   0 + lane < n_out) _dst[  0 + lane] = v4_f32_to_bf16_rne(_y0); \
                if (wg_n0 +  16 + lane < n_out) _dst[ 16 + lane] = v4_f32_to_bf16_rne(_y1); \
                if (wg_n0 +  32 + lane < n_out) _dst[ 32 + lane] = v4_f32_to_bf16_rne(_y2); \
                if (wg_n0 +  48 + lane < n_out) _dst[ 48 + lane] = v4_f32_to_bf16_rne(_y3); \
                if (wg_n0 +  64 + lane < n_out) _dst[ 64 + lane] = v4_f32_to_bf16_rne(_y4); \
                if (wg_n0 +  80 + lane < n_out) _dst[ 80 + lane] = v4_f32_to_bf16_rne(_y5); \
                if (wg_n0 +  96 + lane < n_out) _dst[ 96 + lane] = v4_f32_to_bf16_rne(_y6); \
                if (wg_n0 + 112 + lane < n_out) _dst[112 + lane] = v4_f32_to_bf16_rne(_y7); \
            } \
        } else { \
            const int _col = wg_n0 + sg * 16 + (UNPERM ? ((lane >> 1) + ((lane & 1) << 3)) : lane); \
            if (_col < n_out) { \
                const float _sc_w = w_scale * (float)Svh[_col]; \
                const float8 _sa  = v4_load_f8_bounded(A_sc + rm0 + (ROFF), M - (rm0 + (ROFF))); \
                const float8 _f   = convert_float8(CVEC) * (_sa * _sc_w); \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { \
                    if (rm0 + (ROFF) + _r < M) { \
                        C_bf16[(size_t)(rm0 + (ROFF) + _r) * (size_t)ldc + (size_t)(col_off + _col)] = v4_f32_to_bf16_rne(_f[_r]); \
                    } \
                } \
            } \
        } \
    } while (0)

#define V4_DEFINE_VERIFY_H128(KNAME, TWORDS, UNPACK_FN, UNPERM) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1))) \
__kernel void KNAME( \
    __global const char  *__restrict A_i8, \
    __global const float *__restrict A_sc, \
    __global const uint  *__restrict W_t16, \
    __global const half  *__restrict Svh, \
    __global ushort      *__restrict C_bf16, \
    const int M, \
    const int K, \
    const int N, \
    const int n_out, \
    const int ldc, \
    const int col_off, \
    const float w_scale, \
    const int apply_h128 \
) { \
    __local float slm_epi[8][8][16] __attribute__((aligned(64))); \
    const int sg    = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int wg_n0 = (int)get_group_id(0) * 128; \
    const int tn    = (wg_n0 >> 4) + sg; \
    const int rm0   = (int)get_group_id(1) * 16; \
    if (rm0 >= M || wg_n0 >= N) return; \
    const int tiles_n = N >> 4; \
    const int tiles_k = K >> 4; \
    const bool has_m1 = (rm0 + 8 < M); \
    int8 c0 = (int8)(0); \
    int8 c1 = (int8)(0); \
    if (tn < tiles_n) { \
        __attribute__((opencl_unroll_hint(1))) \
        for (int tk = 0; tk < tiles_k; tk += 2) { \
            const int4 b_lo = UNPACK_FN(W_t16 + ((size_t)tk * (size_t)tiles_n + (size_t)tn) * (size_t)(TWORDS), lane); \
            const int4 b_hi = UNPACK_FN(W_t16 + ((size_t)(tk + 1) * (size_t)tiles_n + (size_t)tn) * (size_t)(TWORDS), lane); \
            const int8 b_vec = (int8)(b_lo, b_hi); \
            const int k0 = tk << 4; \
            ushort ab0[8]; \
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab0); \
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab0[0])), b_vec, c0); \
            if (has_m1) { \
                ushort ab1[8]; \
                intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab1); \
                c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab1[0])), b_vec, c1); \
            } \
        } \
    } \
    V4_VERIFY_H128_EPI8(c0, 0, UNPERM); \
    if (has_m1) { \
        if (apply_h128 != 0) barrier(CLK_LOCAL_MEM_FENCE); \
        V4_VERIFY_H128_EPI8(c1, 8, UNPERM); \
    } \
}

V4_DEFINE_VERIFY_H128(xefitq_v4_xmx_m16_i8_verify_h128_k4, 32u, v4_tile16_i8_k4_nat, 0)
V4_DEFINE_VERIFY_H128(xefitq_v4_xmx_m16_i8_verify_h128_k3, 24u, v4_tile16_i8_k3_nat, 0)
V4_DEFINE_VERIFY_H128(xefitq_v4_xmx_m16_i8_verify_h128_k2, 16u, v4_tile16_i8_k2,     1)
#undef V4_DEFINE_VERIFY_H128
#undef V4_VERIFY_H128_EPI8
#else
// Portable CPU reference sharing the exact 0x3600 canonical 16x16 perm_a unpack helpers
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
__kernel void xefitq_v4_xmx_m16_i8_verify_ref(
    __global const char  *__restrict A_i8,
    __global const float *__restrict A_sc,
    __global const uint  *__restrict W_t16,
    __global const half  *__restrict Svh,
    __global ushort      *__restrict C_bf16,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tn   = (int)get_group_id(0) * 4 + sg;
    const int n0   = tn << 4;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;
    const int my_col  = (lane >> 1) + ((lane & 1) << 3);
    const int col     = n0 + my_col;
    const int tiles_n = N >> 4;
    const int tiles_k = K >> 4;

    int acc[16];
    for (int r = 0; r < 16; ++r) acc[r] = 0;
    for (int tk = 0; tk < tiles_k; tk += 2) {
        const int4 b_lo = v4_tile16_i8_k4(W_t16 + ((size_t)tk * (size_t)tiles_n + (size_t)tn) * 32u, lane);
        const int4 b_hi = v4_tile16_i8_k4(W_t16 + ((size_t)(tk + 1) * (size_t)tiles_n + (size_t)tn) * 32u, lane);
        const int b[8] = { b_lo.s0, b_lo.s1, b_lo.s2, b_lo.s3, b_hi.s0, b_hi.s1, b_hi.s2, b_hi.s3 };
        const int k0 = tk << 4;
        for (int r = 0; r < 16; ++r) {
            if (rm0 + r >= M) break;
            __global const char *ar = A_i8 + (size_t)(rm0 + r) * (size_t)K + (size_t)k0;
            for (int j = 0; j < 8; ++j) {
                const char4 bv = as_char4(b[j]);
                const char4 av = vload4(j, ar);
                acc[r] += (int)av.x * (int)bv.x + (int)av.y * (int)bv.y
                        + (int)av.z * (int)bv.z + (int)av.w * (int)bv.w;
            }
        }
    }
    const float sc_w = V4_SCALE_3600_F32 * (float)Svh[col];
    for (int r = 0; r < 16; ++r) {
        if (rm0 + r < M) {
            C_bf16[(size_t)(rm0 + r) * (size_t)N + (size_t)col] =
                v4_f32_to_bf16_rne((float)acc[r] * (A_sc[rm0 + r] * sc_w));
        }
    }
}
#endif // XEFITQ_PORTABLE_CPU

// ===========================================================================
// (11) O(1) Zipf-MCKP (KRZ1 / XEZ4) Tied embed_tokens Row Gather -> BF16
//      Uses row_tier + row_tier_block_prefix (block=64) for O(1) tier-local
//      row indexing, exact 1/8 bpw Bresenham unpack (scalar mid-rise or real
//      trellis cubic02), in-SG H_128/H_16, row_scale/row_offset, and bit-1 suh.
//      Grid: (M * 128, 1, 1), Local: (128, 1, 1) (1 WG per token row, 32 B SLM).
// ===========================================================================
inline uint v4_zipf_read_tier(__global const uchar *row_tier, const int idx, const int nibble4) {
    if (nibble4) {
        const uchar b = row_tier[idx >> 1];
        return (uint)((b >> ((idx & 1) << 2)) & 0x0Fu);
    }
    return (uint)row_tier[idx];
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_zipf_embed_gather_bf16(
    __global const int    *__restrict Token_ids,          // [M] token indices
    __global const uchar  *__restrict Row_tier,           // [(V+1)/2] if nibble4 else [V]
    __global const uint   *__restrict Block_prefix,       // [ceil(V/64), num_tiers]
    __global const ushort *__restrict Tier_bpw_n16,       // [num_tiers] n16 in [24..96]
    __global const ulong  *__restrict Tier_payload_off,   // [num_tiers] uint16 offset in Payload_all
    __global const ushort *__restrict Payload_all,        // concatenated tier payloads (uint16)
    __global const half   *__restrict Row_scale,          // [V] FP16 per-row scale
    __global const half   *__restrict Row_offset,         // [V] optional FP16 per-row offset (NULL if unused)
    __global const uchar  *__restrict Suh_bit1,           // [(K_pad+7)/8] bit-1 Rademacher signs
    __global ushort       *__restrict Out_bf16,           // [M, K_in] output embeddings
    const int M,
    const int V,
    const int K_in,
    const int K_pad,
    const int num_tiers,
    const uint z_flags
) {
    __local uint slm_cnt[8];
    const int m    = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (m >= M) return;

    __global ushort *dst = Out_bf16 + (size_t)m * (size_t)K_in;
    const int tok = Token_ids[m];
    if (tok < 0 || tok >= V) {
        for (int k = tid; k < K_in; k += 128) dst[k] = 0u;
        return;
    }

    const int nibble4 = ((z_flags & V4_ZIPF_FLAG_ROW_TIER_NIBBLE4) != 0u) ? 1 : 0;
    const uint t_id   = v4_zipf_read_tier(Row_tier, tok, nibble4);
    const int blk     = tok >> 6;
    const int blk0    = blk << 6;
    const int rem     = tok - blk0;

    // Parallel count of rows in [blk0 .. tok-1] sharing tier t_id (block=64, <=1 read/thread)
    const uint lc = (tid < rem && v4_zipf_read_tier(Row_tier, blk0 + tid, nibble4) == t_id) ? 1u : 0u;
    const uint sg_c = sub_group_reduce_add(lc);
    if (lane == 0) slm_cnt[sg] = sg_c;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint in_blk_cnt = (slm_cnt[0] + slm_cnt[1]) + (slm_cnt[2] + slm_cnt[3])
                          + (slm_cnt[4] + slm_cnt[5]) + (slm_cnt[6] + slm_cnt[7]);
    const uint local_idx  = Block_prefix[(size_t)blk * (size_t)num_tiers + (size_t)t_id] + in_blk_cnt;

    const uint n16        = (uint)Tier_bpw_n16[t_id];
    const uint ka         = n16 >> 4;
    const uint p_frac     = n16 & 15u;
    const uint mask16     = v4_bresenham_mask16(p_frac);
    const uint total_bits = n16 << 4;
    const uint kt         = ka + ((mask16 >> (uint)lane) & 1u);
    const uint lane_mask  = (lane == 0) ? 0u : ((1u << (uint)lane) - 1u);
    const uint pref_lane  = (uint)lane * ka + (uint)popcount(mask16 & lane_mask);
    const float half_lvl  = (float)(1u << (kt - 1u));
    const float sc        = (float)Row_scale[tok];
    const float off       = ((z_flags & V4_ZIPF_FLAG_HAS_ROW_OFFSET) != 0u && Row_offset != 0)
                          ? (float)Row_offset[tok] : 0.0f;
    const bool is_trellis = ((z_flags & V4_ZIPF_FLAG_REAL_TRELLIS) != 0u);
    const bool use_h16    = ((z_flags & V4_ZIPF_FLAG_USE_H16) != 0u);
    const bool use_suh    = ((z_flags & V4_ZIPF_FLAG_BIT1_SUH) != 0u) && (Suh_bit1 != 0);

    const int n_tiles = K_pad >> 8;
    const int n_blk128 = K_pad >> 7;
    __global const ushort *row_pk = Payload_all + Tier_payload_off[t_id]
                                  + (size_t)local_idx * (size_t)n_tiles * (size_t)n16;

    for (int b128 = sg; b128 < n_blk128; b128 += 8) {
        const int tile_i  = b128 >> 1;
        const int half_i  = b128 & 1;
        __global const ushort *tpk = row_pk + (size_t)tile_i * (size_t)n16;

        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint g16 = (uint)(half_i * 8 + j);
            const uint bit_pos = g16 * n16 + pref_lane;
            if (is_trellis) {
                const ushort st = v4_extract_u16_endbit(tpk, bit_pos + kt, total_bits, n16);
                v[j] = fma(v4_scalar_cubic02_f32(st), sc, off);
            } else {
                const uint wi = bit_pos >> 4;
                const uint bi = bit_pos & 15u;
                const uint w0 = (uint)tpk[wi];
                const uint w1 = (wi + 1u < n16) ? (uint)tpk[wi + 1u] : 0u;
                const uint pair = (w0 << 16) | w1;
                const uint code = (pair >> (32u - bi - kt)) & ((1u << kt) - 1u);
                v[j] = fma((float)code - half_lvl + 0.5f, sc, off);
            }
        }

        if (use_h16) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = v4_fwht16_lane(v[j], lane) * V4_INV_SQRT16;
            }
        } else {
            v4_fwht128_sg16(v, lane);
        }

        const int k_base = b128 * 128;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k_idx = k_base + j * 16 + lane;
            if (k_idx < K_in) {
                float val = v[j];
                if (use_suh) {
                    const uint bit = (uint)((Suh_bit1[k_idx >> 3] >> (k_idx & 7)) & 1u);
                    val = select(val, -val, bit != 0u);
                }
                dst[k_idx] = v4_f32_to_bf16_rne(val);
            }
        }
    }
}

// ===========================================================================
// (12) Optional Rotated XeFITQ-LoRA Double-Fusion Merge Epilogue -> BF16
//      h_mode == 0: Y[m, n] = Base[m, n] + lora_scale * dot(B[n, :], H_lora[m, :])
//      h_mode == 1: Y[m, n] = Svh[n] * H_16(Base[m, :] + lora_scale * B_rot @ H_lora)[n]
//      h_mode == 2: Y[m, n] = Svh[n] * H_128(Base[m, :] + lora_scale * B_rot @ H_lora)[n]
//      When lora_scale == 0.0f and h_mode == 0, output is bit-exact Base_bf16.
//      Grid: (ceil(N / 128) * 128, M, 1), Local: (128, 1, 1) (8 SGs x 16 lanes).
// ===========================================================================
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_lora_merge_rot_bf16(
    __global const ushort *__restrict Base_bf16, // [M, N] BF16 base output
    __global const half   *__restrict B_mat,     // [N, R] FP16 B or pre-rotated B_rot
    __global const float  *__restrict H_lora,    // [M, R] FP32 A_rot @ x_rot
    __global const half   *__restrict Svh,       // [N] optional FP16 scale (used if h_mode!=0)
    __global ushort       *__restrict Out_bf16,  // [M, N] BF16 output (may alias Base_bf16)
    const int M,
    const int N,
    const int R,
    const float lora_scale,
    const int h_mode
) {
    __local float slm_h[8][16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 128;
    const int m    = (int)get_group_id(1);
    if (m >= M || n0 >= N) return;

    const int col = n0 + sg * 16 + lane;
    const bool ok = (col < N);

    float val = 0.0f;
    if (ok) {
        const float base = v4_bf16_to_f32(Base_bf16[(size_t)m * (size_t)N + (size_t)col]);
        if (lora_scale != 0.0f && R > 0) {
            __global const half  *brow = B_mat  + (size_t)col * (size_t)R;
            __global const float *hrow = H_lora + (size_t)m * (size_t)R;
            float delta = 0.0f;
            for (int r = 0; r < R; ++r) {
                delta = fma((float)brow[r], hrow[r], delta);
            }
            val = fma(lora_scale, delta, base);
        } else {
            val = base;
        }
    }

    if (h_mode == 0) {
        if (ok) Out_bf16[(size_t)m * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(val);
    } else if (h_mode == 1) {
        val = v4_fwht16_lane(val, lane) * V4_INV_SQRT16;
        if (ok) {
            if (Svh != 0) val *= (float)Svh[col];
            Out_bf16[(size_t)m * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(val);
        }
    } else {
        const float h16 = v4_fwht16_lane(val, lane);
        slm_h[sg][lane] = h16;
        barrier(CLK_LOCAL_MEM_FENCE);
        float out_v = v4_h8_row(
            slm_h[0][lane], slm_h[1][lane], slm_h[2][lane], slm_h[3][lane],
            slm_h[4][lane], slm_h[5][lane], slm_h[6][lane], slm_h[7][lane], sg);
        if (ok) {
            if (Svh != 0) out_v *= (float)Svh[col];
            Out_bf16[(size_t)m * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(out_v);
        }
    }
}

// ===========================================================================
// (13) Native Quantized KRZ1 / XEZ4 Zipf-MCKP Tied lm_head GEMV (M=1 per launch)
//      Exploits exact adjoint identity:
//        <x_pad, S * H * q_tok> == <H * S * x_pad, q_tok>
//      so FWHT (H_16 / H_128) + bit-1 suh runs ONCE per 2048-elem chunk per WG
//      into bank-conflict-free stride-17 SLM (8.7 KiB), never per vocab row.
//      Iterates tier-grouped sorted rows (zero tier divergence, 100% coalesced)
//      and scatters FP32 logits via Inv_perm into L2-resident logits buffer.
//      Grid: (ceil(tier_rows / 64) * 256, 1, 1), Local: (256, 1, 1).
// ===========================================================================
#define V4_ZIPF_LMH_ROWS_PER_SG 4
#define V4_ZIPF_LMH_CHUNK_TILES 8

#define V4_ZIPF_DOT16_F32_V4(S0,S1,S2,S3,S4,S5,S6,S7,S8,S9,S10,S11,S12,S13,S14,S15, XP, ACC) \
    do { \
        const float4 _x0 = vload4(0, (XP)); \
        const float4 _x1 = vload4(1, (XP)); \
        const float4 _x2 = vload4(2, (XP)); \
        const float4 _x3 = vload4(3, (XP)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S0)),  _x0.x, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S1)),  _x0.y, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S2)),  _x0.z, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S3)),  _x0.w, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S4)),  _x1.x, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S5)),  _x1.y, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S6)),  _x1.z, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S7)),  _x1.w, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S8)),  _x2.x, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S9)),  _x2.y, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S10)), _x2.z, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S11)), _x2.w, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S12)), _x3.x, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S13)), _x3.y, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S14)), _x3.z, (ACC)); \
        (ACC) = fma(v4_cubic02_f32_from_s16((S15)), _x3.w, (ACC)); \
    } while (0)

#define V4_ZIPF_K4_DOT(W0, W1, LANE, XP, ACC) \
    do { \
        const uint _p0 = v4_shfl_prev_u32((W1), sub_group_broadcast((W1), 15u), (LANE)); \
        V4_ZIPF_DOT16_F32_V4( \
            v4_extract_k4_b16((W0), _p0,  28u), v4_extract_k4_b16((W0), _p0,  24u), \
            v4_extract_k4_b16((W0), _p0,  20u), v4_extract_k4_b16((W0), _p0,  16u), \
            v4_extract_k4_b16((W0), _p0,  12u), v4_extract_k4_b16((W0), _p0,   8u), \
            v4_extract_k4_b16((W0), _p0,   4u), v4_extract_k4_b16((W0), _p0,   0u), \
            v4_extract_k4_b16((W1), (W0), 28u), v4_extract_k4_b16((W1), (W0), 24u), \
            v4_extract_k4_b16((W1), (W0), 20u), v4_extract_k4_b16((W1), (W0), 16u), \
            v4_extract_k4_b16((W1), (W0), 12u), v4_extract_k4_b16((W1), (W0),  8u), \
            v4_extract_k4_b16((W1), (W0),  4u), v4_extract_k4_b16((W1), (W0),  0u), \
            (XP), (ACC)); \
    } while (0)

#define V4_ZIPF_K3P5_DOT(A0, A1, A2, A3, BOFF, RSH, NZ, XP, ACC) \
    do { \
        const uint _hi  = ((A0) << (BOFF)) | (((A1) >> (RSH)) & (NZ)); \
        const uint _mid = ((A1) << (BOFF)) | (((A2) >> (RSH)) & (NZ)); \
        const uint _lo  = ((A2) << (BOFF)) | (((A3) >> (RSH)) & (NZ)); \
        V4_ZIPF_DOT16_F32_V4( \
            v4_ext_64_to_16(_hi,  _mid, 45u), v4_ext_64_to_16(_hi,  _mid, 41u), \
            v4_ext_64_to_16(_hi,  _mid, 38u), v4_ext_64_to_16(_hi,  _mid, 34u), \
            v4_ext_64_to_16(_hi,  _mid, 31u), v4_ext_64_to_16(_hi,  _mid, 27u), \
            v4_ext_64_to_16(_hi,  _mid, 24u), v4_ext_64_to_16(_hi,  _mid, 20u), \
            v4_ext_64_to_16(_hi,  _mid, 17u), v4_ext_64_to_16(_hi,  _mid, 13u), \
            v4_ext_64_to_16(_hi,  _mid, 10u), v4_ext_64_to_16(_hi,  _mid,  6u), \
            v4_ext_64_to_16(_hi,  _mid,  3u), v4_ext_64_to_16(_mid, _lo,  31u), \
            v4_ext_64_to_16(_mid, _lo,  28u), v4_ext_64_to_16(_mid, _lo,  24u), \
            (XP), (ACC)); \
    } while (0)

#define V4_ZIPF_K6_DOT(W0, W1, W2, LANE, XP, ACC) \
    do { \
        const uint _p0 = v4_shfl_prev_u32((W2), sub_group_broadcast((W2), 15u), (LANE)); \
        V4_ZIPF_DOT16_F32_V4( \
            (ushort)((_p0 <<  6) | ((W0) >> 26)), (ushort)((_p0 << 12) | ((W0) >> 20)), \
            (ushort)((W0) >> 14),                 (ushort)((W0) >>  8), \
            (ushort)((W0) >>  2),                 (ushort)(((W0) <<  4) | ((W1) >> 28)), \
            (ushort)(((W0) << 10) | ((W1) >> 22)), (ushort)((W1) >> 16), \
            (ushort)((W1) >> 10),                 (ushort)((W1) >>  4), \
            (ushort)(((W1) <<  2) | ((W2) >> 30)), (ushort)(((W1) <<  8) | ((W2) >> 24)), \
            (ushort)(((W1) << 14) | ((W2) >> 18)), (ushort)((W2) >> 12), \
            (ushort)((W2) >>  6),                 (ushort)((W2) >>  0), \
            (XP), (ACC)); \
    } while (0)

#define V4_ZIPF_K4P5_DOT(A0, A1, A2, A3, BOFF, RSH, NZ, XP, ACC) \
    do { \
        const uint _hi  = ((A0) << (BOFF)) | (((A1) >> (RSH)) & (NZ)); \
        const uint _mid = ((A1) << (BOFF)) | (((A2) >> (RSH)) & (NZ)); \
        const uint _lo  = ((A2) << (BOFF)) | (((A3) >> (RSH)) & (NZ)); \
        V4_ZIPF_DOT16_F32_V4( \
            v4_ext_64_to_16(_hi,  _mid, 44u), v4_ext_64_to_16(_hi,  _mid, 39u), \
            v4_ext_64_to_16(_hi,  _mid, 35u), v4_ext_64_to_16(_hi,  _mid, 30u), \
            v4_ext_64_to_16(_hi,  _mid, 26u), v4_ext_64_to_16(_hi,  _mid, 21u), \
            v4_ext_64_to_16(_hi,  _mid, 17u), v4_ext_64_to_16(_hi,  _mid, 12u), \
            v4_ext_64_to_16(_hi,  _mid,  8u), v4_ext_64_to_16(_hi,  _mid,  3u), \
            v4_ext_64_to_16(_mid, _lo,  31u), v4_ext_64_to_16(_mid, _lo,  26u), \
            v4_ext_64_to_16(_mid, _lo,  22u), v4_ext_64_to_16(_mid, _lo,  17u), \
            v4_ext_64_to_16(_mid, _lo,  13u), v4_ext_64_to_16(_mid, _lo,   8u), \
            (XP), (ACC)); \
    } while (0)

#define V4_ZIPF_K5_DOT(A0, A1, A2, A3, BOFF, RSH, NZ, XP, ACC) \
    do { \
        const uint _hi  = ((A0) << (BOFF)) | (((A1) >> (RSH)) & (NZ)); \
        const uint _mid = ((A1) << (BOFF)) | (((A2) >> (RSH)) & (NZ)); \
        const uint _lo  = ((A2) << (BOFF)) | (((A3) >> (RSH)) & (NZ)); \
        V4_ZIPF_DOT16_F32_V4( \
            v4_ext_64_to_16(_hi,  _mid, 43u), v4_ext_64_to_16(_hi,  _mid, 38u), \
            v4_ext_64_to_16(_hi,  _mid, 33u), v4_ext_64_to_16(_hi,  _mid, 28u), \
            v4_ext_64_to_16(_hi,  _mid, 23u), v4_ext_64_to_16(_hi,  _mid, 18u), \
            v4_ext_64_to_16(_hi,  _mid, 13u), v4_ext_64_to_16(_hi,  _mid,  8u), \
            v4_ext_64_to_16(_hi,  _mid,  3u), v4_ext_64_to_16(_mid, _lo,  30u), \
            v4_ext_64_to_16(_mid, _lo,  25u), v4_ext_64_to_16(_mid, _lo,  20u), \
            v4_ext_64_to_16(_mid, _lo,  15u), v4_ext_64_to_16(_mid, _lo,  10u), \
            v4_ext_64_to_16(_mid, _lo,   5u), v4_ext_64_to_16(_mid, _lo,   0u), \
            (XP), (ACC)); \
    } while (0)

#define V4_ZIPF_SHL128_STEP(W0, W1, W2, W3, ST, S_OUT) \
    do { \
        const uint _st = (ST); \
        const uint _rs = 32u - _st; \
        (W0) = ((W0) << _st) | ((W1) >> _rs); \
        (W1) = ((W1) << _st) | ((W2) >> _rs); \
        (W2) = ((W2) << _st) | ((W3) >> _rs); \
        (W3) = ((W3) << _st); \
        (S_OUT) = (ushort)((W0) >> 16); \
    } while (0)

#define V4_ZIPF_GEN_EVEN_DOT(A0, A1, A2, A3, A4, NEED4, NEED5, BOFF, RSH, NZ, KA, M16, XP, ACC) \
    do { \
        uint _w0 = ((A0) << (BOFF)) | (((A1) >> (RSH)) & (NZ)); \
        uint _w1 = ((A1) << (BOFF)) | (((A2) >> (RSH)) & (NZ)); \
        uint _w2 = (NEED4) ? (((A2) << (BOFF)) | (((A3) >> (RSH)) & (NZ))) : ((A2) << (BOFF)); \
        uint _w3 = (NEED5) ? (((A3) << (BOFF)) | (((A4) >> (RSH)) & (NZ))) : 0u; \
        __attribute__((opencl_unroll_hint(1))) \
        for (uint _q = 0u; _q < 4u; ++_q) { \
            const float4 _x4 = vload4(_q, (XP)); \
            const uint _m4 = ((M16) >> (_q << 2)) & 0xFu; \
            ushort _s; \
            V4_ZIPF_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m4 >> 0u) & 1u), _s); \
            (ACC) = fma(v4_cubic02_f32_from_s16(_s), _x4.x, (ACC)); \
            V4_ZIPF_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m4 >> 1u) & 1u), _s); \
            (ACC) = fma(v4_cubic02_f32_from_s16(_s), _x4.y, (ACC)); \
            V4_ZIPF_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m4 >> 2u) & 1u), _s); \
            (ACC) = fma(v4_cubic02_f32_from_s16(_s), _x4.z, (ACC)); \
            V4_ZIPF_SHL128_STEP(_w0, _w1, _w2, _w3, (KA) + ((_m4 >> 3u) & 1u), _s); \
            (ACC) = fma(v4_cubic02_f32_from_s16(_s), _x4.w, (ACC)); \
        } \
    } while (0)

inline float v4_zipf_fill_slm_x_chunk(
    __global const ushort *__restrict X_bf16,
    __global const uchar  *__restrict Suh_bit1,
    __local float         *__restrict slm_x,
    const int chunk_t0,
    const int chunk_tiles,
    const int K_in,
    const uint z_flags,
    const int sg,
    const int lane
) {
    const bool use_h16 = ((z_flags & V4_ZIPF_FLAG_USE_H16) != 0u);
    const bool use_suh = ((z_flags & V4_ZIPF_FLAG_BIT1_SUH) != 0u) && (Suh_bit1 != 0);
    const int chunk_b128 = chunk_tiles << 1;
    float sum_part = 0.0f;
    for (int b128 = sg; b128 < chunk_b128; b128 += 16) {
        const int g_b128 = (chunk_t0 << 1) + b128;
        const int k_base = g_b128 << 7;
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k_idx = k_base + (j << 4) + lane;
            float xv = (k_idx < K_in) ? v4_bf16_to_f32(X_bf16[k_idx]) : 0.0f;
            sum_part += xv;
            if (use_suh && k_idx < K_in) {
                const uint bit = (uint)((Suh_bit1[k_idx >> 3] >> (k_idx & 7)) & 1u);
                xv = select(xv, -xv, bit != 0u);
            }
            v[j] = xv;
        }
        if (use_h16) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = v4_fwht16_lane(v[j], lane) * V4_INV_SQRT16;
            }
        } else {
            v4_fwht128_sg16(v, lane);
        }
        const int t_loc = b128 >> 1;
        const int half_i = b128 & 1;
        __local float *dst = slm_x + t_loc * 320 + half_i * 160;
        // Crown v2.3: 20-float (80B) lane stride kills 8-way SLM bank conflicts on vload4 (16B aligned).
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[j * 20 + lane] = v[j];
        }
    }
    return sum_part;
}

// (13a) Specialized tier kernel for n16 = 64 (K=4.0 exact, real trellis, no row_offset).
//       64 rows/WG (4 rows/SG x 16 SGs), 2-tile pipelined, float4 SLM broadcast reads.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k4_m1(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    __local float slm_x[V4_ZIPF_LMH_CHUNK_TILES * 320];
    const int wg_row0 = (int)get_group_id(0) * (16 * V4_ZIPF_LMH_ROWS_PER_SG);
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 32u;

    float acc[V4_ZIPF_LMH_ROWS_PER_SG];
    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (int ct0 = 0; ct0 < n_tiles; ct0 += V4_ZIPF_LMH_CHUNK_TILES) {
        const int c_tiles = min(V4_ZIPF_LMH_CHUNK_TILES, n_tiles - ct0);
        (void)v4_zipf_fill_slm_x_chunk(X_bf16, Suh_bit1, slm_x, ct0, c_tiles, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        const int n_pairs = c_tiles >> 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
            const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
            if (lrow < tier_rows) {
                __global const uint *tw_row = Tier_payload + (size_t)lrow * row_stride + (size_t)ct0 * 32u;
                float a = acc[r];
                __attribute__((opencl_unroll_hint(1)))
                for (int ph = 0; ph < n_pairs; ++ph) {
                    const int ti = ph << 1;
                    __global const uint *twA = tw_row + (size_t)ti * 32u;
                    __global const uint *twB = twA + 32u;
                    V4_READ_TILE_K4_PAIR(twA, lane, w0a, w1a);
                    V4_READ_TILE_K4_PAIR(twB, lane, w0b, w1b);
                    __local const float *xpA = slm_x + ti * 320 + lane * 20;
                    V4_ZIPF_K4_DOT(w0a, w1a, lane, xpA,       a);
                    V4_ZIPF_K4_DOT(w0b, w1b, lane, xpA + 320, a);
                }
                if (c_tiles & 1) {
                    const int ti = c_tiles - 1;
                    __global const uint *tw = tw_row + (size_t)ti * 32u;
                    V4_READ_TILE_K4_PAIR(tw, lane, w0, w1);
                    V4_ZIPF_K4_DOT(w0, w1, lane, slm_x + ti * 320 + lane * 20, a);
                }
                acc[r] = a;
            }
        }
        if (ct0 + V4_ZIPF_LMH_CHUNK_TILES < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
        const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
        if (lrow < tier_rows) {
            const float dot = sub_group_reduce_add(acc[r]);
            if (lane == 0) {
                const uint orig = Inv_perm[tier_row_off + (uint)lrow];
                Logits[orig] = dot * (float)Row_scale[orig];
            }
        }
    }
}

// (13b) Specialized tier kernel for n16 = 56 (K=3.5 exact, real trellis, no row_offset).
//       64 rows/WG, 2-tile pipelined, float4 SLM reads.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k3p5_m1(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    __local float slm_x[V4_ZIPF_LMH_CHUNK_TILES * 320];
    const int wg_row0 = (int)get_group_id(0) * (16 * V4_ZIPF_LMH_ROWS_PER_SG);
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 28u;
    const uint sb      = (lane == 0) ? (56u * 16u - 16u) : ((uint)lane * 56u - 16u);
    const uint u0_i    = sb >> 5;
    const uint u1_i    = V4_WRAP_U32_IDX(u0_i, 1u, 28u);
    const uint u2_i    = V4_WRAP_U32_IDX(u0_i, 2u, 28u);
    const uint u3_i    = V4_WRAP_U32_IDX(u0_i, 3u, 28u);
    const uint boff    = sb & 31u;
    const uint rsh     = (32u - boff) & 31u;
    const uint nz_mask = (uint)(-(int)(boff != 0u));

    float acc[V4_ZIPF_LMH_ROWS_PER_SG];
    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (int ct0 = 0; ct0 < n_tiles; ct0 += V4_ZIPF_LMH_CHUNK_TILES) {
        const int c_tiles = min(V4_ZIPF_LMH_CHUNK_TILES, n_tiles - ct0);
        (void)v4_zipf_fill_slm_x_chunk(X_bf16, Suh_bit1, slm_x, ct0, c_tiles, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        const int n_pairs = c_tiles >> 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
            const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
            if (lrow < tier_rows) {
                __global const uint *tw_row = Tier_payload + (size_t)lrow * row_stride + (size_t)ct0 * 28u;
                float a = acc[r];
                __attribute__((opencl_unroll_hint(1)))
                for (int ph = 0; ph < n_pairs; ++ph) {
                    const int ti = ph << 1;
                    __global const uint *twA = tw_row + (size_t)ti * 28u;
                    __global const uint *twB = twA + 28u;
                    const uint a0 = rotate(twA[u0_i], 16u), a1 = rotate(twA[u1_i], 16u);
                    const uint a2 = rotate(twA[u2_i], 16u), a3 = rotate(twA[u3_i], 16u);
                    const uint b0 = rotate(twB[u0_i], 16u), b1 = rotate(twB[u1_i], 16u);
                    const uint b2 = rotate(twB[u2_i], 16u), b3 = rotate(twB[u3_i], 16u);
                    __local const float *xpA = slm_x + ti * 320 + lane * 20;
                    V4_ZIPF_K3P5_DOT(a0, a1, a2, a3, boff, rsh, nz_mask, xpA,       a);
                    V4_ZIPF_K3P5_DOT(b0, b1, b2, b3, boff, rsh, nz_mask, xpA + 320, a);
                }
                if (c_tiles & 1) {
                    const int ti = c_tiles - 1;
                    __global const uint *tw = tw_row + (size_t)ti * 28u;
                    const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u);
                    const uint a2 = rotate(tw[u2_i], 16u), a3 = rotate(tw[u3_i], 16u);
                    V4_ZIPF_K3P5_DOT(a0, a1, a2, a3, boff, rsh, nz_mask, slm_x + ti * 320 + lane * 20, a);
                }
                acc[r] = a;
            }
        }
        if (ct0 + V4_ZIPF_LMH_CHUNK_TILES < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
        const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
        if (lrow < tier_rows) {
            const float dot = sub_group_reduce_add(acc[r]);
            if (lane == 0) {
                const uint orig = Inv_perm[tier_row_off + (uint)lrow];
                Logits[orig] = dot * (float)Row_scale[orig];
            }
        }
    }
}

// (13c) Specialized tier kernel for n16 = 96 (K=6.0 exact, real trellis, no row_offset).
//       64 rows/WG, 2-tile pipelined, float4 SLM reads.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k6_m1(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    __local float slm_x[V4_ZIPF_LMH_CHUNK_TILES * 320];
    const int wg_row0 = (int)get_group_id(0) * (16 * V4_ZIPF_LMH_ROWS_PER_SG);
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 48u;

    float acc[V4_ZIPF_LMH_ROWS_PER_SG];
    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (int ct0 = 0; ct0 < n_tiles; ct0 += V4_ZIPF_LMH_CHUNK_TILES) {
        const int c_tiles = min(V4_ZIPF_LMH_CHUNK_TILES, n_tiles - ct0);
        (void)v4_zipf_fill_slm_x_chunk(X_bf16, Suh_bit1, slm_x, ct0, c_tiles, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        const int n_pairs = c_tiles >> 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
            const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
            if (lrow < tier_rows) {
                __global const uint *tw_row = Tier_payload + (size_t)lrow * row_stride + (size_t)ct0 * 48u;
                float a = acc[r];
                __attribute__((opencl_unroll_hint(1)))
                for (int ph = 0; ph < n_pairs; ++ph) {
                    const int ti = ph << 1;
                    __global const uint *twA = tw_row + (size_t)ti * 48u;
                    __global const uint *twB = twA + 48u;
                    const uint a0 = rotate(twA[lane * 3 + 0], 16u);
                    const uint a1 = rotate(twA[lane * 3 + 1], 16u);
                    const uint a2 = rotate(twA[lane * 3 + 2], 16u);
                    const uint b0 = rotate(twB[lane * 3 + 0], 16u);
                    const uint b1 = rotate(twB[lane * 3 + 1], 16u);
                    const uint b2 = rotate(twB[lane * 3 + 2], 16u);
                    __local const float *xpA = slm_x + ti * 320 + lane * 20;
                    V4_ZIPF_K6_DOT(a0, a1, a2, lane, xpA,       a);
                    V4_ZIPF_K6_DOT(b0, b1, b2, lane, xpA + 320, a);
                }
                if (c_tiles & 1) {
                    const int ti = c_tiles - 1;
                    __global const uint *tw = tw_row + (size_t)ti * 48u;
                    const uint w0 = rotate(tw[lane * 3 + 0], 16u);
                    const uint w1 = rotate(tw[lane * 3 + 1], 16u);
                    const uint w2 = rotate(tw[lane * 3 + 2], 16u);
                    V4_ZIPF_K6_DOT(w0, w1, w2, lane, slm_x + ti * 320 + lane * 20, a);
                }
                acc[r] = a;
            }
        }
        if (ct0 + V4_ZIPF_LMH_CHUNK_TILES < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
        const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
        if (lrow < tier_rows) {
            const float dot = sub_group_reduce_add(acc[r]);
            if (lane == 0) {
                const uint orig = Inv_perm[tier_row_off + (uint)lrow];
                Logits[orig] = dot * (float)Row_scale[orig];
            }
        }
    }
}

// (13d) Generic tier kernel for any n16 in [24..96], trellis or mid-rise, optional row_offset.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_generic_m1(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const half   *__restrict Row_offset,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int K_in,
    const int K_pad,
    const uint n16,
    const uint z_flags
) {
    __local float slm_x[V4_ZIPF_LMH_CHUNK_TILES * 320];
    __local float slm_sum[16];
    const int wg_row0 = (int)get_group_id(0) * (16 * V4_ZIPF_LMH_ROWS_PER_SG);
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const uint ka         = n16 >> 4;
    const uint mask16     = v4_bresenham_mask16(n16 & 15u);
    const uint total_bits = n16 << 4;
    const uint kt         = ka + ((mask16 >> (uint)lane) & 1u);
    const uint lane_mask  = (lane == 0) ? 0u : ((1u << (uint)lane) - 1u);
    const uint pref_lane  = (uint)lane * ka + (uint)popcount(mask16 & lane_mask);
    const float half_lvl  = (float)(1u << (kt - 1u));
    const bool is_trellis = ((z_flags & V4_ZIPF_FLAG_REAL_TRELLIS) != 0u);
    const bool has_off    = ((z_flags & V4_ZIPF_FLAG_HAS_ROW_OFFSET) != 0u) && (Row_offset != 0);
    const size_t row_stride = (size_t)n_tiles * (size_t)n16;

    float sum_x_acc = 0.0f;
    float acc[V4_ZIPF_LMH_ROWS_PER_SG];
    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (int ct0 = 0; ct0 < n_tiles; ct0 += V4_ZIPF_LMH_CHUNK_TILES) {
        const int c_tiles = min(V4_ZIPF_LMH_CHUNK_TILES, n_tiles - ct0);
        sum_x_acc += v4_zipf_fill_slm_x_chunk(X_bf16, Suh_bit1, slm_x, ct0, c_tiles, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
            const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
            if (lrow < tier_rows) {
                __global const ushort *row_pk = Tier_payload + (size_t)lrow * row_stride + (size_t)ct0 * (size_t)n16;
                float a = acc[r];
                __attribute__((opencl_unroll_hint(1)))
                for (int ti = 0; ti < c_tiles; ++ti) {
                    __global const ushort *tpk = row_pk + (size_t)ti * (size_t)n16;
                    __local const float *xp = slm_x + ti * 320;
                    __attribute__((opencl_unroll_hint(1)))
                    for (uint g16 = 0u; g16 < 16u; ++g16) {
                        const uint bit_pos = g16 * n16 + pref_lane;
                        float wv;
                        if (is_trellis) {
                            const ushort st = v4_extract_u16_endbit(tpk, bit_pos + kt, total_bits, n16);
                            wv = v4_cubic02_f32_from_s16(st);
                        } else {
                            const uint wi = bit_pos >> 4;
                            const uint bi = bit_pos & 15u;
                            const uint w0 = (uint)tpk[wi];
                            const uint w1 = (wi + 1u < n16) ? (uint)tpk[wi + 1u] : 0u;
                            const uint code = (((w0 << 16) | w1) >> (32u - bi - kt)) & ((1u << kt) - 1u);
                            wv = (float)code - half_lvl + 0.5f;
                        }
                        a = fma(wv, xp[g16 * 20u + (uint)lane], a);
                    }
                }
                acc[r] = a;
            }
        }
        if (ct0 + V4_ZIPF_LMH_CHUNK_TILES < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }

    float sum_x = 0.0f;
    if (has_off) {
        const float sg_sx = sub_group_reduce_add(sum_x_acc);
        if (lane == 0) slm_sum[sg] = sg_sx;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 0; s < 16; ++s) sum_x += slm_sum[s];
    }

    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
        const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
        if (lrow < tier_rows) {
            const float dot = sub_group_reduce_add(acc[r]);
            if (lane == 0) {
                const uint orig = Inv_perm[tier_row_off + (uint)lrow];
                const float off = has_off ? (float)Row_offset[orig] : 0.0f;
                Logits[orig] = fma(dot, (float)Row_scale[orig], off * sum_x);
            }
        }
    }
}

// (13e) Specialized tier kernel for n16 = 72 (K=4.5 exact, real trellis, no row_offset).
//       64 rows/WG, 2-tile pipelined, direct L1 uint reads + float4 SLM reads.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k4p5_m1(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    __local float slm_x[V4_ZIPF_LMH_CHUNK_TILES * 320];
    const int wg_row0 = (int)get_group_id(0) * (16 * V4_ZIPF_LMH_ROWS_PER_SG);
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 36u;
    const uint sb      = (lane == 0) ? (72u * 16u - 16u) : ((uint)lane * 72u - 16u);
    const uint u0_i    = sb >> 5;
    const uint u1_i    = V4_WRAP_U32_IDX(u0_i, 1u, 36u);
    const uint u2_i    = V4_WRAP_U32_IDX(u0_i, 2u, 36u);
    const uint u3_i    = V4_WRAP_U32_IDX(u0_i, 3u, 36u);
    const uint boff    = sb & 31u;
    const uint rsh     = (32u - boff) & 31u;
    const uint nz_mask = (uint)(-(int)(boff != 0u));

    float acc[V4_ZIPF_LMH_ROWS_PER_SG];
    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (int ct0 = 0; ct0 < n_tiles; ct0 += V4_ZIPF_LMH_CHUNK_TILES) {
        const int c_tiles = min(V4_ZIPF_LMH_CHUNK_TILES, n_tiles - ct0);
        (void)v4_zipf_fill_slm_x_chunk(X_bf16, Suh_bit1, slm_x, ct0, c_tiles, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        const int n_pairs = c_tiles >> 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
            const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
            if (lrow < tier_rows) {
                __global const uint *tw_row = Tier_payload + (size_t)lrow * row_stride + (size_t)ct0 * 36u;
                float a = acc[r];
                __attribute__((opencl_unroll_hint(1)))
                for (int ph = 0; ph < n_pairs; ++ph) {
                    const int ti = ph << 1;
                    __global const uint *twA = tw_row + (size_t)ti * 36u;
                    __global const uint *twB = twA + 36u;
                    const uint a0 = rotate(twA[u0_i], 16u), a1 = rotate(twA[u1_i], 16u);
                    const uint a2 = rotate(twA[u2_i], 16u), a3 = rotate(twA[u3_i], 16u);
                    const uint b0 = rotate(twB[u0_i], 16u), b1 = rotate(twB[u1_i], 16u);
                    const uint b2 = rotate(twB[u2_i], 16u), b3 = rotate(twB[u3_i], 16u);
                    __local const float *xpA = slm_x + ti * 320 + lane * 20;
                    V4_ZIPF_K4P5_DOT(a0, a1, a2, a3, boff, rsh, nz_mask, xpA,       a);
                    V4_ZIPF_K4P5_DOT(b0, b1, b2, b3, boff, rsh, nz_mask, xpA + 320, a);
                }
                if (c_tiles & 1) {
                    const int ti = c_tiles - 1;
                    __global const uint *tw = tw_row + (size_t)ti * 36u;
                    const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u);
                    const uint a2 = rotate(tw[u2_i], 16u), a3 = rotate(tw[u3_i], 16u);
                    V4_ZIPF_K4P5_DOT(a0, a1, a2, a3, boff, rsh, nz_mask, slm_x + ti * 320 + lane * 20, a);
                }
                acc[r] = a;
            }
        }
        if (ct0 + V4_ZIPF_LMH_CHUNK_TILES < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
        const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
        if (lrow < tier_rows) {
            const float dot = sub_group_reduce_add(acc[r]);
            if (lane == 0) {
                const uint orig = Inv_perm[tier_row_off + (uint)lrow];
                Logits[orig] = dot * (float)Row_scale[orig];
            }
        }
    }
}

// (13f) Specialized tier kernel for n16 = 80 (K=5.0 exact, real trellis, no row_offset).
//       64 rows/WG, 2-tile pipelined, direct L1 uint reads + float4 SLM reads.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k5_m1(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    __local float slm_x[V4_ZIPF_LMH_CHUNK_TILES * 320];
    const int wg_row0 = (int)get_group_id(0) * (16 * V4_ZIPF_LMH_ROWS_PER_SG);
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 40u;
    const uint sb      = (lane == 0) ? (80u * 16u - 16u) : ((uint)lane * 80u - 16u);
    const uint u0_i    = sb >> 5;
    const uint u1_i    = V4_WRAP_U32_IDX(u0_i, 1u, 40u);
    const uint u2_i    = V4_WRAP_U32_IDX(u0_i, 2u, 40u);
    const uint u3_i    = V4_WRAP_U32_IDX(u0_i, 3u, 40u);
    const uint boff    = sb & 31u;
    const uint rsh     = (32u - boff) & 31u;
    const uint nz_mask = (uint)(-(int)(boff != 0u));

    float acc[V4_ZIPF_LMH_ROWS_PER_SG];
    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (int ct0 = 0; ct0 < n_tiles; ct0 += V4_ZIPF_LMH_CHUNK_TILES) {
        const int c_tiles = min(V4_ZIPF_LMH_CHUNK_TILES, n_tiles - ct0);
        (void)v4_zipf_fill_slm_x_chunk(X_bf16, Suh_bit1, slm_x, ct0, c_tiles, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        const int n_pairs = c_tiles >> 1;
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
            const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
            if (lrow < tier_rows) {
                __global const uint *tw_row = Tier_payload + (size_t)lrow * row_stride + (size_t)ct0 * 40u;
                float a = acc[r];
                __attribute__((opencl_unroll_hint(1)))
                for (int ph = 0; ph < n_pairs; ++ph) {
                    const int ti = ph << 1;
                    __global const uint *twA = tw_row + (size_t)ti * 40u;
                    __global const uint *twB = twA + 40u;
                    const uint a0 = rotate(twA[u0_i], 16u), a1 = rotate(twA[u1_i], 16u);
                    const uint a2 = rotate(twA[u2_i], 16u), a3 = rotate(twA[u3_i], 16u);
                    const uint b0 = rotate(twB[u0_i], 16u), b1 = rotate(twB[u1_i], 16u);
                    const uint b2 = rotate(twB[u2_i], 16u), b3 = rotate(twB[u3_i], 16u);
                    __local const float *xpA = slm_x + ti * 320 + lane * 20;
                    V4_ZIPF_K5_DOT(a0, a1, a2, a3, boff, rsh, nz_mask, xpA,       a);
                    V4_ZIPF_K5_DOT(b0, b1, b2, b3, boff, rsh, nz_mask, xpA + 320, a);
                }
                if (c_tiles & 1) {
                    const int ti = c_tiles - 1;
                    __global const uint *tw = tw_row + (size_t)ti * 40u;
                    const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u);
                    const uint a2 = rotate(tw[u2_i], 16u), a3 = rotate(tw[u3_i], 16u);
                    V4_ZIPF_K5_DOT(a0, a1, a2, a3, boff, rsh, nz_mask, slm_x + ti * 320 + lane * 20, a);
                }
                acc[r] = a;
            }
        }
        if (ct0 + V4_ZIPF_LMH_CHUNK_TILES < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
        const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
        if (lrow < tier_rows) {
            const float dot = sub_group_reduce_add(acc[r]);
            if (lane == 0) {
                const uint orig = Inv_perm[tier_row_off + (uint)lrow];
                Logits[orig] = dot * (float)Row_scale[orig];
            }
        }
    }
}

// (13g) Vectorized tier kernel for ALL even n16 in [16..96] (real trellis, no row_offset).
//       Direct L1 uint reads (rotate(tw[u_i], 16u)), 0 scalar ushort loads, software-pipelined tiles.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_gen_even_m1(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int K_in,
    const int K_pad,
    const uint n16,
    const uint z_flags
) {
    __local float slm_x[V4_ZIPF_LMH_CHUNK_TILES * 320];
    const int wg_row0 = (int)get_group_id(0) * (16 * V4_ZIPF_LMH_ROWS_PER_SG);
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const uint n32     = n16 >> 1;
    const uint ka      = n16 >> 4;
    const uint mask16  = v4_bresenham_mask16(n16 & 15u);
    const uint sb      = (lane == 0) ? ((n16 << 4) - 16u) : ((uint)lane * n16 - 16u);
    const uint u0_i    = sb >> 5;
    const uint u1_i    = select(u0_i + 1u, 0u, u0_i + 1u == n32);
    const uint u2_i    = select(u1_i + 1u, 0u, u1_i + 1u == n32);
    const uint u3_i    = select(u2_i + 1u, 0u, u2_i + 1u == n32);
    const uint u4_i    = select(u3_i + 1u, 0u, u3_i + 1u == n32);
    const uint boff    = sb & 31u;
    const uint rsh     = (32u - boff) & 31u;
    const uint nz_mask = (uint)(-(int)(boff != 0u));
    const int need4    = (n16 > 48u);
    const int need5    = (n16 > 80u);
    const size_t row_stride = (size_t)n_tiles * (size_t)n32;

    float acc[V4_ZIPF_LMH_ROWS_PER_SG];
    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (int ct0 = 0; ct0 < n_tiles; ct0 += V4_ZIPF_LMH_CHUNK_TILES) {
        const int c_tiles = min(V4_ZIPF_LMH_CHUNK_TILES, n_tiles - ct0);
        (void)v4_zipf_fill_slm_x_chunk(X_bf16, Suh_bit1, slm_x, ct0, c_tiles, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
            const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
            if (lrow < tier_rows && c_tiles > 0) {
                __global const uint *tw_row = Tier_payload + (size_t)lrow * row_stride + (size_t)ct0 * (size_t)n32;
                float a = acc[r];
                uint a0 = rotate(tw_row[u0_i], 16u);
                uint a1 = rotate(tw_row[u1_i], 16u);
                uint a2 = rotate(tw_row[u2_i], 16u);
                uint a3 = need4 ? rotate(tw_row[u3_i], 16u) : 0u;
                uint a4 = need5 ? rotate(tw_row[u4_i], 16u) : 0u;
                __attribute__((opencl_unroll_hint(1)))
                for (int ti = 0; ti < c_tiles; ++ti) {
                    uint n0 = a0, n1 = a1, n2 = a2, n3 = a3, n4 = a4;
                    if (ti + 1 < c_tiles) {
                        __global const uint *twN = tw_row + (size_t)(ti + 1) * (size_t)n32;
                        n0 = rotate(twN[u0_i], 16u);
                        n1 = rotate(twN[u1_i], 16u);
                        n2 = rotate(twN[u2_i], 16u);
                        if (need4) n3 = rotate(twN[u3_i], 16u);
                        if (need5) n4 = rotate(twN[u4_i], 16u);
                    }
                    __local const float *xp = slm_x + ti * 320 + lane * 20;
                    V4_ZIPF_GEN_EVEN_DOT(a0, a1, a2, a3, a4, need4, need5, boff, rsh, nz_mask, ka, mask16, xp, a);
                    a0 = n0; a1 = n1; a2 = n2; a3 = n3; a4 = n4;
                }
                acc[r] = a;
            }
        }
        if (ct0 + V4_ZIPF_LMH_CHUNK_TILES < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int r = 0; r < V4_ZIPF_LMH_ROWS_PER_SG; ++r) {
        const int lrow = wg_row0 + sg * V4_ZIPF_LMH_ROWS_PER_SG + r;
        if (lrow < tier_rows) {
            const float dot = sub_group_reduce_add(acc[r]);
            if (lane == 0) {
                const uint orig = Inv_perm[tier_row_off + (uint)lrow];
                Logits[orig] = dot * (float)Row_scale[orig];
            }
        }
    }
}

// ===========================================================================
// (14) Batched M=2..16 KroQ Zipf-MCKP Tied lm_head XMX BF16 GEMM (Crown v2.3)
//      Zero-SLM-W 2-Pass Packed-Pair Direct-Register BF16 DPAS:
//      - Transposed bank-conflict-free slm_x_j[16][17][18] (9.56 KiB, 16/16 distinct
//        banks on write & vload8 read, ZERO slm_w, ZERO sub_group_barrier).
//      - 2-pass (j=0..7 then j=8..15) with uint row-pair packing (4 GRFs per j = 32 GRFs
//        peak!) guarantees 0 B spill at 128-GRF on BOTH bmg_g21 and bmg_g31.
//      - Local=(128,1,1) (8 SGs/WG x 16 rows/SG = 128 rows/WG): 2x occupancy + 2x faster
//        FWHT128(X) vs 4-SG/26.8 KiB SLM design.
//      Grid: (ceil(tier_rows / 128), 1, 1), Local: (128, 1, 1).
// ===========================================================================
inline void v4_zipf_fill_slm_x_bf16_j(
    __global const ushort *__restrict X_bf16,
    __global const uchar  *__restrict Suh_bit1,
    __local ushort slm_x_j[16][17][18],
    const int ti,
    const int M,
    const int K_in,
    const uint z_flags,
    const int sg,
    const int lane
) {
    const bool use_h16 = ((z_flags & V4_ZIPF_FLAG_USE_H16) != 0u);
    const bool use_suh = ((z_flags & V4_ZIPF_FLAG_BIT1_SUH) != 0u) && (Suh_bit1 != 0);
    for (int m = sg; m < M; m += 8) {
        __global const ushort *xrow = X_bf16 + (size_t)m * (size_t)K_in;
        __attribute__((opencl_unroll_hint(1)))
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int k_base = (ti << 8) + (half_i << 7);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k_idx = k_base + (j << 4) + lane;
                float xv = (k_idx < K_in) ? v4_bf16_to_f32(xrow[k_idx]) : 0.0f;
                if (use_suh && k_idx < K_in) {
                    const uint bit = (uint)((Suh_bit1[k_idx >> 3] >> (k_idx & 7)) & 1u);
                    xv = select(xv, -xv, bit != 0u);
                }
                v[j] = xv;
            }
            if (use_h16) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = v4_fwht16_lane(v[j], lane) * V4_INV_SQRT16;
            } else {
                v4_fwht128_sg16(v, lane);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                slm_x_j[lane][m][half_i * 8 + j] = v4_f32_to_bf16_rne(v[j]);
            }
        }
    }
}

inline uint v4_zipf_s16_to_bf16_u(const ushort s) {
    return (uint)v4_f32_to_bf16_rne(v4_cubic02_f32_from_s16(s));
}

inline void v4_zipf_store_xmx_m16(
    const float8 acc,
    const int sg_row0,
    const int tier_rows,
    const uint tier_row_off,
    __global const uint *__restrict Inv_perm,
    __global const half *__restrict Row_scale,
    __global float      *__restrict Logits,
    const int M,
    const int V,
    const int lane
) {
    if (lane < M) {
        __global float *lrow_out = Logits + (size_t)lane * (size_t)V;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lrow = sg_row0 + r;
            if (lrow < tier_rows) {
                const uint orig = Inv_perm[tier_row_off + (uint)lrow];
                lrow_out[orig] = acc[r] * (float)Row_scale[orig];
            }
        }
    }
}

#define V4_ZM16_PACK_EVEN(LANE_FIELD, S0, S1, S2, S3, S4, S5, S6, S7) \
    p0.LANE_FIELD = v4_zipf_s16_to_bf16_u((S0)); p1.LANE_FIELD = v4_zipf_s16_to_bf16_u((S1)); \
    p2.LANE_FIELD = v4_zipf_s16_to_bf16_u((S2)); p3.LANE_FIELD = v4_zipf_s16_to_bf16_u((S3)); \
    p4.LANE_FIELD = v4_zipf_s16_to_bf16_u((S4)); p5.LANE_FIELD = v4_zipf_s16_to_bf16_u((S5)); \
    p6.LANE_FIELD = v4_zipf_s16_to_bf16_u((S6)); p7.LANE_FIELD = v4_zipf_s16_to_bf16_u((S7));

#define V4_ZM16_PACK_ODD(LANE_FIELD, S0, S1, S2, S3, S4, S5, S6, S7) \
    p0.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S0)) << 16); p1.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S1)) << 16); \
    p2.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S2)) << 16); p3.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S3)) << 16); \
    p4.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S4)) << 16); p5.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S5)) << 16); \
    p6.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S6)) << 16); p7.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S7)) << 16);

#define V4_ZM16_DPAS_J(J, P_VEC, ACC_VAR) \
    do { \
        const int8 _xb = valid_m ? as_int8(vload8(0, (const __local uint *)(&slm_x_j[(J)][lane][0]))) : (int8)(0); \
        (ACC_VAR) = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8((P_VEC)), _xb, (ACC_VAR)); \
    } while (0)

#define V4_ZM16_PASS8(BLK_ROW0, ACC_VAR, J_BASE, ROW_EVEN_M, ROW_ODD_M) \
    do { \
        uint4 p0 = (uint4)(0u), p1 = (uint4)(0u), p2 = (uint4)(0u), p3 = (uint4)(0u); \
        uint4 p4 = (uint4)(0u), p5 = (uint4)(0u), p6 = (uint4)(0u), p7 = (uint4)(0u); \
        { const int lrow = (BLK_ROW0) + 0; if (lrow < tier_rows) { ROW_EVEN_M(x) } } \
        { const int lrow = (BLK_ROW0) + 1; if (lrow < tier_rows) { ROW_ODD_M(x)  } } \
        { const int lrow = (BLK_ROW0) + 2; if (lrow < tier_rows) { ROW_EVEN_M(y) } } \
        { const int lrow = (BLK_ROW0) + 3; if (lrow < tier_rows) { ROW_ODD_M(y)  } } \
        { const int lrow = (BLK_ROW0) + 4; if (lrow < tier_rows) { ROW_EVEN_M(z) } } \
        { const int lrow = (BLK_ROW0) + 5; if (lrow < tier_rows) { ROW_ODD_M(z)  } } \
        { const int lrow = (BLK_ROW0) + 6; if (lrow < tier_rows) { ROW_EVEN_M(w) } } \
        { const int lrow = (BLK_ROW0) + 7; if (lrow < tier_rows) { ROW_ODD_M(w)  } } \
        const bool valid_m = (lane < M); \
        V4_ZM16_DPAS_J((J_BASE) + 0, p0, ACC_VAR); \
        V4_ZM16_DPAS_J((J_BASE) + 1, p1, ACC_VAR); \
        V4_ZM16_DPAS_J((J_BASE) + 2, p2, ACC_VAR); \
        V4_ZM16_DPAS_J((J_BASE) + 3, p3, ACC_VAR); \
        V4_ZM16_DPAS_J((J_BASE) + 4, p4, ACC_VAR); \
        V4_ZM16_DPAS_J((J_BASE) + 5, p5, ACC_VAR); \
        V4_ZM16_DPAS_J((J_BASE) + 6, p6, ACC_VAR); \
        V4_ZM16_DPAS_J((J_BASE) + 7, p7, ACC_VAR); \
    } while (0)

#define V4_ZIPF_M16_2PASS_DPAS(BLK_ROW0, ACC_VAR, LO_EVEN_M, LO_ODD_M, HI_EVEN_M, HI_ODD_M) \
    if ((BLK_ROW0) < tier_rows) { \
        V4_ZM16_PASS8(BLK_ROW0, ACC_VAR, 0, LO_EVEN_M, LO_ODD_M); \
        V4_ZM16_PASS8(BLK_ROW0, ACC_VAR, 8, HI_EVEN_M, HI_ODD_M); \
    }

#define V4_ZM16_PACK4_EVEN(LANE_FIELD, S0, S1, S2, S3) \
    p0.LANE_FIELD = v4_zipf_s16_to_bf16_u((S0)); p1.LANE_FIELD = v4_zipf_s16_to_bf16_u((S1)); \
    p2.LANE_FIELD = v4_zipf_s16_to_bf16_u((S2)); p3.LANE_FIELD = v4_zipf_s16_to_bf16_u((S3));

#define V4_ZM16_PACK4_ODD(LANE_FIELD, S0, S1, S2, S3) \
    p0.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S0)) << 16); p1.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S1)) << 16); \
    p2.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S2)) << 16); p3.LANE_FIELD |= (v4_zipf_s16_to_bf16_u((S3)) << 16);

#define V4_ZM16_PASS4(BLK_ROW0, ACC_VAR, J_BASE, ROW_EVEN_M, ROW_ODD_M) \
    do { \
        uint4 p0 = (uint4)(0u), p1 = (uint4)(0u), p2 = (uint4)(0u), p3 = (uint4)(0u); \
        { const int lrow = (BLK_ROW0) + 0; if (lrow < tier_rows) { ROW_EVEN_M(x) } } \
        { const int lrow = (BLK_ROW0) + 1; if (lrow < tier_rows) { ROW_ODD_M(x)  } } \
        { const int lrow = (BLK_ROW0) + 2; if (lrow < tier_rows) { ROW_EVEN_M(y) } } \
        { const int lrow = (BLK_ROW0) + 3; if (lrow < tier_rows) { ROW_ODD_M(y)  } } \
        { const int lrow = (BLK_ROW0) + 4; if (lrow < tier_rows) { ROW_EVEN_M(z) } } \
        { const int lrow = (BLK_ROW0) + 5; if (lrow < tier_rows) { ROW_ODD_M(z)  } } \
        { const int lrow = (BLK_ROW0) + 6; if (lrow < tier_rows) { ROW_EVEN_M(w) } } \
        { const int lrow = (BLK_ROW0) + 7; if (lrow < tier_rows) { ROW_ODD_M(w)  } } \
        const bool valid_m = (lane < M); \
        V4_ZM16_DPAS_J((J_BASE) + 0, p0, ACC_VAR); \
        V4_ZM16_DPAS_J((J_BASE) + 1, p1, ACC_VAR); \
        V4_ZM16_DPAS_J((J_BASE) + 2, p2, ACC_VAR); \
        V4_ZM16_DPAS_J((J_BASE) + 3, p3, ACC_VAR); \
    } while (0)

// (14a) Batched Zipf lm_head XMX: n16 = 64 (K=4.0 exact, real trellis, no row_offset).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k4_m16(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int M,
    const int V,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    __local ushort slm_x_j[16][17][18];
    const int wg_row0 = (int)get_group_id(0) * 128;
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 32u;
    const int sg_row0 = wg_row0 + sg * 16;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int ti = 0; ti < n_tiles; ++ti) {
        v4_zipf_fill_slm_x_bf16_j(X_bf16, Suh_bit1, slm_x_j, ti, M, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
#define V4_K4_LO(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 32u; \
        V4_READ_TILE_K4_PAIR(tw, lane, w0, w1); \
        const uint p0_w = v4_shfl_prev_u32(w1, sub_group_broadcast(w1, 15u), lane); \
        PACK_M(LF, \
            v4_extract_k4_b16(w0, p0_w, 28u), v4_extract_k4_b16(w0, p0_w, 24u), \
            v4_extract_k4_b16(w0, p0_w, 20u), v4_extract_k4_b16(w0, p0_w, 16u), \
            v4_extract_k4_b16(w0, p0_w, 12u), v4_extract_k4_b16(w0, p0_w,  8u), \
            v4_extract_k4_b16(w0, p0_w,  4u), v4_extract_k4_b16(w0, p0_w,  0u))
#define V4_K4_HI(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 32u; \
        V4_READ_TILE_K4_PAIR(tw, lane, w0, w1); \
        PACK_M(LF, \
            v4_extract_k4_b16(w1, w0, 28u), v4_extract_k4_b16(w1, w0, 24u), \
            v4_extract_k4_b16(w1, w0, 20u), v4_extract_k4_b16(w1, w0, 16u), \
            v4_extract_k4_b16(w1, w0, 12u), v4_extract_k4_b16(w1, w0,  8u), \
            v4_extract_k4_b16(w1, w0,  4u), v4_extract_k4_b16(w1, w0,  0u))
#define V4_K4_LO_E(LF) V4_K4_LO(V4_ZM16_PACK_EVEN, LF)
#define V4_K4_LO_O(LF) V4_K4_LO(V4_ZM16_PACK_ODD,  LF)
#define V4_K4_HI_E(LF) V4_K4_HI(V4_ZM16_PACK_EVEN, LF)
#define V4_K4_HI_O(LF) V4_K4_HI(V4_ZM16_PACK_ODD,  LF)
        V4_ZIPF_M16_2PASS_DPAS(sg_row0 + 0, acc0, V4_K4_LO_E, V4_K4_LO_O, V4_K4_HI_E, V4_K4_HI_O)
        V4_ZIPF_M16_2PASS_DPAS(sg_row0 + 8, acc1, V4_K4_LO_E, V4_K4_LO_O, V4_K4_HI_E, V4_K4_HI_O)
#undef V4_K4_LO
#undef V4_K4_HI
#undef V4_K4_LO_E
#undef V4_K4_LO_O
#undef V4_K4_HI_E
#undef V4_K4_HI_O
        if (ti + 1 < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    v4_zipf_store_xmx_m16(acc0, sg_row0 + 0, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
    v4_zipf_store_xmx_m16(acc1, sg_row0 + 8, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
}

// (14b) Batched Zipf lm_head XMX: n16 = 56 (K=3.5 exact, real trellis, no row_offset).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k3p5_m16(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int M,
    const int V,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    __local ushort slm_x_j[16][17][18];
    const int wg_row0 = (int)get_group_id(0) * 128;
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 28u;
    const uint sb      = (lane == 0) ? (56u * 16u - 16u) : ((uint)lane * 56u - 16u);
    const uint u0_i    = sb >> 5;
    const uint u1_i    = V4_WRAP_U32_IDX(u0_i, 1u, 28u);
    const uint u2_i    = V4_WRAP_U32_IDX(u0_i, 2u, 28u);
    const uint u3_i    = V4_WRAP_U32_IDX(u0_i, 3u, 28u);
    const uint boff    = sb & 31u;
    const uint rsh     = (32u - boff) & 31u;
    const uint nz_mask = (uint)(-(int)(boff != 0u));
    const int sg_row0  = wg_row0 + sg * 16;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int ti = 0; ti < n_tiles; ++ti) {
        v4_zipf_fill_slm_x_bf16_j(X_bf16, Suh_bit1, slm_x_j, ti, M, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
#define V4_K3P5_LO(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 28u; \
        const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u), a2 = rotate(tw[u2_i], 16u); \
        const uint hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask); \
        const uint mid = (a1 << boff) | ((a2 >> rsh) & nz_mask); \
        PACK_M(LF, \
            v4_ext_64_to_16(hi, mid, 45u), v4_ext_64_to_16(hi, mid, 41u), \
            v4_ext_64_to_16(hi, mid, 38u), v4_ext_64_to_16(hi, mid, 34u), \
            v4_ext_64_to_16(hi, mid, 31u), v4_ext_64_to_16(hi, mid, 27u), \
            v4_ext_64_to_16(hi, mid, 24u), v4_ext_64_to_16(hi, mid, 20u))
#define V4_K3P5_HI(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 28u; \
        const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u); \
        const uint a2 = rotate(tw[u2_i], 16u), a3 = rotate(tw[u3_i], 16u); \
        const uint hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask); \
        const uint mid = (a1 << boff) | ((a2 >> rsh) & nz_mask); \
        const uint lo  = (a2 << boff) | ((a3 >> rsh) & nz_mask); \
        PACK_M(LF, \
            v4_ext_64_to_16(hi,  mid, 17u), v4_ext_64_to_16(hi,  mid, 13u), \
            v4_ext_64_to_16(hi,  mid, 10u), v4_ext_64_to_16(hi,  mid,  6u), \
            v4_ext_64_to_16(hi,  mid,  3u), v4_ext_64_to_16(mid, lo,  31u), \
            v4_ext_64_to_16(mid, lo,  28u), v4_ext_64_to_16(mid, lo,  24u))
#define V4_K3P5_LO_E(LF) V4_K3P5_LO(V4_ZM16_PACK_EVEN, LF)
#define V4_K3P5_LO_O(LF) V4_K3P5_LO(V4_ZM16_PACK_ODD,  LF)
#define V4_K3P5_HI_E(LF) V4_K3P5_HI(V4_ZM16_PACK_EVEN, LF)
#define V4_K3P5_HI_O(LF) V4_K3P5_HI(V4_ZM16_PACK_ODD,  LF)
        V4_ZIPF_M16_2PASS_DPAS(sg_row0 + 0, acc0, V4_K3P5_LO_E, V4_K3P5_LO_O, V4_K3P5_HI_E, V4_K3P5_HI_O)
        V4_ZIPF_M16_2PASS_DPAS(sg_row0 + 8, acc1, V4_K3P5_LO_E, V4_K3P5_LO_O, V4_K3P5_HI_E, V4_K3P5_HI_O)
#undef V4_K3P5_LO
#undef V4_K3P5_HI
#undef V4_K3P5_LO_E
#undef V4_K3P5_LO_O
#undef V4_K3P5_HI_E
#undef V4_K3P5_HI_O
        if (ti + 1 < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    v4_zipf_store_xmx_m16(acc0, sg_row0 + 0, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
    v4_zipf_store_xmx_m16(acc1, sg_row0 + 8, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
}

// (14c) Batched Zipf lm_head XMX: n16 = 72 (K=4.5 exact, real trellis, no row_offset).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k4p5_m16(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int M,
    const int V,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    __local ushort slm_x_j[16][17][18];
    const int wg_row0 = (int)get_group_id(0) * 128;
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 36u;
    const uint sb      = (lane == 0) ? (72u * 16u - 16u) : ((uint)lane * 72u - 16u);
    const uint u0_i    = sb >> 5;
    const uint u1_i    = V4_WRAP_U32_IDX(u0_i, 1u, 36u);
    const uint u2_i    = V4_WRAP_U32_IDX(u0_i, 2u, 36u);
    const uint u3_i    = V4_WRAP_U32_IDX(u0_i, 3u, 36u);
    const uint boff    = sb & 31u;
    const uint rsh     = (32u - boff) & 31u;
    const uint nz_mask = (uint)(-(int)(boff != 0u));
    const int sg_row0  = wg_row0 + sg * 16;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int ti = 0; ti < n_tiles; ++ti) {
        v4_zipf_fill_slm_x_bf16_j(X_bf16, Suh_bit1, slm_x_j, ti, M, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
#define V4_K4P5_LO(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 36u; \
        const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u), a2 = rotate(tw[u2_i], 16u); \
        const uint hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask); \
        const uint mid = (a1 << boff) | ((a2 >> rsh) & nz_mask); \
        PACK_M(LF, \
            v4_ext_64_to_16(hi, mid, 44u), v4_ext_64_to_16(hi, mid, 39u), \
            v4_ext_64_to_16(hi, mid, 35u), v4_ext_64_to_16(hi, mid, 30u), \
            v4_ext_64_to_16(hi, mid, 26u), v4_ext_64_to_16(hi, mid, 21u), \
            v4_ext_64_to_16(hi, mid, 17u), v4_ext_64_to_16(hi, mid, 12u))
#define V4_K4P5_HI(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 36u; \
        const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u); \
        const uint a2 = rotate(tw[u2_i], 16u), a3 = rotate(tw[u3_i], 16u); \
        const uint hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask); \
        const uint mid = (a1 << boff) | ((a2 >> rsh) & nz_mask); \
        const uint lo  = (a2 << boff) | ((a3 >> rsh) & nz_mask); \
        PACK_M(LF, \
            v4_ext_64_to_16(hi,  mid,  8u), v4_ext_64_to_16(hi,  mid,  3u), \
            v4_ext_64_to_16(mid, lo,  31u), v4_ext_64_to_16(mid, lo,  26u), \
            v4_ext_64_to_16(mid, lo,  22u), v4_ext_64_to_16(mid, lo,  17u), \
            v4_ext_64_to_16(mid, lo,  13u), v4_ext_64_to_16(mid, lo,   8u))
#define V4_K4P5_LO_E(LF) V4_K4P5_LO(V4_ZM16_PACK_EVEN, LF)
#define V4_K4P5_LO_O(LF) V4_K4P5_LO(V4_ZM16_PACK_ODD,  LF)
#define V4_K4P5_HI_E(LF) V4_K4P5_HI(V4_ZM16_PACK_EVEN, LF)
#define V4_K4P5_HI_O(LF) V4_K4P5_HI(V4_ZM16_PACK_ODD,  LF)
        V4_ZIPF_M16_2PASS_DPAS(sg_row0 + 0, acc0, V4_K4P5_LO_E, V4_K4P5_LO_O, V4_K4P5_HI_E, V4_K4P5_HI_O)
        V4_ZIPF_M16_2PASS_DPAS(sg_row0 + 8, acc1, V4_K4P5_LO_E, V4_K4P5_LO_O, V4_K4P5_HI_E, V4_K4P5_HI_O)
#undef V4_K4P5_LO
#undef V4_K4P5_HI
#undef V4_K4P5_LO_E
#undef V4_K4P5_LO_O
#undef V4_K4P5_HI_E
#undef V4_K4P5_HI_O
        if (ti + 1 < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    v4_zipf_store_xmx_m16(acc0, sg_row0 + 0, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
    v4_zipf_store_xmx_m16(acc1, sg_row0 + 8, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
}

// (14d) Batched Zipf lm_head XMX: n16 = 80 (K=5.0 exact, real trellis, no row_offset).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k5_m16(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int M,
    const int V,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    __local ushort slm_x_j[16][17][18];
    const int wg_row0 = (int)get_group_id(0) * 128;
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 40u;
    const uint sb      = (lane == 0) ? (80u * 16u - 16u) : ((uint)lane * 80u - 16u);
    const uint u0_i    = sb >> 5;
    const uint u1_i    = V4_WRAP_U32_IDX(u0_i, 1u, 40u);
    const uint u2_i    = V4_WRAP_U32_IDX(u0_i, 2u, 40u);
    const uint u3_i    = V4_WRAP_U32_IDX(u0_i, 3u, 40u);
    const uint boff    = sb & 31u;
    const uint rsh     = (32u - boff) & 31u;
    const uint nz_mask = (uint)(-(int)(boff != 0u));
    const int sg_row0  = wg_row0 + sg * 16;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int ti = 0; ti < n_tiles; ++ti) {
        v4_zipf_fill_slm_x_bf16_j(X_bf16, Suh_bit1, slm_x_j, ti, M, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
#define V4_K5_LO(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 40u; \
        const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u), a2 = rotate(tw[u2_i], 16u); \
        const uint hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask); \
        const uint mid = (a1 << boff) | ((a2 >> rsh) & nz_mask); \
        PACK_M(LF, \
            v4_ext_64_to_16(hi, mid, 43u), v4_ext_64_to_16(hi, mid, 38u), \
            v4_ext_64_to_16(hi, mid, 33u), v4_ext_64_to_16(hi, mid, 28u), \
            v4_ext_64_to_16(hi, mid, 23u), v4_ext_64_to_16(hi, mid, 18u), \
            v4_ext_64_to_16(hi, mid, 13u), v4_ext_64_to_16(hi, mid,  8u))
#define V4_K5_HI(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 40u; \
        const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u); \
        const uint a2 = rotate(tw[u2_i], 16u), a3 = rotate(tw[u3_i], 16u); \
        const uint hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask); \
        const uint mid = (a1 << boff) | ((a2 >> rsh) & nz_mask); \
        const uint lo  = (a2 << boff) | ((a3 >> rsh) & nz_mask); \
        PACK_M(LF, \
            v4_ext_64_to_16(hi,  mid,  3u), v4_ext_64_to_16(mid, lo,  30u), \
            v4_ext_64_to_16(mid, lo,  25u), v4_ext_64_to_16(mid, lo,  20u), \
            v4_ext_64_to_16(mid, lo,  15u), v4_ext_64_to_16(mid, lo,  10u), \
            v4_ext_64_to_16(mid, lo,   5u), v4_ext_64_to_16(mid, lo,   0u))
#define V4_K5_LO_E(LF) V4_K5_LO(V4_ZM16_PACK_EVEN, LF)
#define V4_K5_LO_O(LF) V4_K5_LO(V4_ZM16_PACK_ODD,  LF)
#define V4_K5_HI_E(LF) V4_K5_HI(V4_ZM16_PACK_EVEN, LF)
#define V4_K5_HI_O(LF) V4_K5_HI(V4_ZM16_PACK_ODD,  LF)
        V4_ZIPF_M16_2PASS_DPAS(sg_row0 + 0, acc0, V4_K5_LO_E, V4_K5_LO_O, V4_K5_HI_E, V4_K5_HI_O)
        V4_ZIPF_M16_2PASS_DPAS(sg_row0 + 8, acc1, V4_K5_LO_E, V4_K5_LO_O, V4_K5_HI_E, V4_K5_HI_O)
#undef V4_K5_LO
#undef V4_K5_HI
#undef V4_K5_LO_E
#undef V4_K5_LO_O
#undef V4_K5_HI_E
#undef V4_K5_HI_O
        if (ti + 1 < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    v4_zipf_store_xmx_m16(acc0, sg_row0 + 0, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
    v4_zipf_store_xmx_m16(acc1, sg_row0 + 8, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
}

// (14e) Batched Zipf lm_head XMX: n16 = 96 (K=6.0 exact, real trellis, no row_offset).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k6_m16(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int M,
    const int V,
    const int K_in,
    const int K_pad,
    const uint z_flags
) {
    __local ushort slm_x_j[16][17][18];
    const int wg_row0 = (int)get_group_id(0) * 128;
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 48u;
    const int sg_row0 = wg_row0 + sg * 16;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int ti = 0; ti < n_tiles; ++ti) {
        v4_zipf_fill_slm_x_bf16_j(X_bf16, Suh_bit1, slm_x_j, ti, M, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
#define V4_K6_Q0(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 48u; \
        const uint w0 = rotate(tw[lane * 3 + 0], 16u); \
        const uint w2 = rotate(tw[lane * 3 + 2], 16u); \
        const uint p0_w = v4_shfl_prev_u32(w2, sub_group_broadcast(w2, 15u), lane); \
        PACK_M(LF, \
            (ushort)((p0_w <<  6) | (w0 >> 26)), (ushort)((p0_w << 12) | (w0 >> 20)), \
            (ushort)(w0 >> 14),                  (ushort)(w0 >>  8))
#define V4_K6_Q1(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 48u; \
        const uint w0 = rotate(tw[lane * 3 + 0], 16u); \
        const uint w1 = rotate(tw[lane * 3 + 1], 16u); \
        PACK_M(LF, \
            (ushort)(w0 >>  2),                  (ushort)((w0 <<  4) | (w1 >> 28)), \
            (ushort)((w0 << 10) | (w1 >> 22)),   (ushort)(w1 >> 16))
#define V4_K6_Q2(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 48u; \
        const uint w1 = rotate(tw[lane * 3 + 1], 16u); \
        const uint w2 = rotate(tw[lane * 3 + 2], 16u); \
        PACK_M(LF, \
            (ushort)(w1 >> 10),                (ushort)(w1 >>  4), \
            (ushort)((w1 <<  2) | (w2 >> 30)), (ushort)((w1 <<  8) | (w2 >> 24)))
#define V4_K6_Q3(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 48u; \
        const uint w1 = rotate(tw[lane * 3 + 1], 16u); \
        const uint w2 = rotate(tw[lane * 3 + 2], 16u); \
        PACK_M(LF, \
            (ushort)((w1 << 14) | (w2 >> 18)), (ushort)(w2 >> 12), \
            (ushort)(w2 >>  6),                (ushort)(w2 >>  0))
#define V4_K6_Q0_E(LF) V4_K6_Q0(V4_ZM16_PACK4_EVEN, LF)
#define V4_K6_Q0_O(LF) V4_K6_Q0(V4_ZM16_PACK4_ODD,  LF)
#define V4_K6_Q1_E(LF) V4_K6_Q1(V4_ZM16_PACK4_EVEN, LF)
#define V4_K6_Q1_O(LF) V4_K6_Q1(V4_ZM16_PACK4_ODD,  LF)
#define V4_K6_Q2_E(LF) V4_K6_Q2(V4_ZM16_PACK4_EVEN, LF)
#define V4_K6_Q2_O(LF) V4_K6_Q2(V4_ZM16_PACK4_ODD,  LF)
#define V4_K6_Q3_E(LF) V4_K6_Q3(V4_ZM16_PACK4_EVEN, LF)
#define V4_K6_Q3_O(LF) V4_K6_Q3(V4_ZM16_PACK4_ODD,  LF)
        if (sg_row0 + 0 < tier_rows) {
            V4_ZM16_PASS4(sg_row0 + 0, acc0,  0, V4_K6_Q0_E, V4_K6_Q0_O);
            V4_ZM16_PASS4(sg_row0 + 0, acc0,  4, V4_K6_Q1_E, V4_K6_Q1_O);
            V4_ZM16_PASS4(sg_row0 + 0, acc0,  8, V4_K6_Q2_E, V4_K6_Q2_O);
            V4_ZM16_PASS4(sg_row0 + 0, acc0, 12, V4_K6_Q3_E, V4_K6_Q3_O);
        }
        if (sg_row0 + 8 < tier_rows) {
            V4_ZM16_PASS4(sg_row0 + 8, acc1,  0, V4_K6_Q0_E, V4_K6_Q0_O);
            V4_ZM16_PASS4(sg_row0 + 8, acc1,  4, V4_K6_Q1_E, V4_K6_Q1_O);
            V4_ZM16_PASS4(sg_row0 + 8, acc1,  8, V4_K6_Q2_E, V4_K6_Q2_O);
            V4_ZM16_PASS4(sg_row0 + 8, acc1, 12, V4_K6_Q3_E, V4_K6_Q3_O);
        }
#undef V4_K6_Q0
#undef V4_K6_Q1
#undef V4_K6_Q2
#undef V4_K6_Q3
#undef V4_K6_Q0_E
#undef V4_K6_Q0_O
#undef V4_K6_Q1_E
#undef V4_K6_Q1_O
#undef V4_K6_Q2_E
#undef V4_K6_Q2_O
#undef V4_K6_Q3_E
#undef V4_K6_Q3_O
        if (ti + 1 < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    v4_zipf_store_xmx_m16(acc0, sg_row0 + 0, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
    v4_zipf_store_xmx_m16(acc1, sg_row0 + 8, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
}

// (14f) Batched Zipf lm_head XMX: ALL even n16 in [16..96] (real trellis, no row_offset).
//       Zero-SLM-W 2-pass Direct-Register DPAS + per-SG SLM tile staging (slm_tw[8][48] = 1.5 KiB).
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_gen_even_m16(
    __global const ushort *__restrict X_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uchar  *__restrict Suh_bit1,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int tier_rows,
    const int M,
    const int V,
    const int K_in,
    const int K_pad,
    const uint n16,
    const uint z_flags
) {
    __local ushort slm_x_j[16][17][18];
    __local uint   slm_tw[8][48];
    const int wg_row0 = (int)get_group_id(0) * 128;
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const uint n32    = n16 >> 1;
    const uint ka     = n16 >> 4;
    const uint mask16 = v4_bresenham_mask16(n16 & 15u);
    const size_t row_stride = (size_t)n_tiles * (size_t)n32;
    const int sg_row0 = wg_row0 + sg * 16;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int ti = 0; ti < n_tiles; ++ti) {
        v4_zipf_fill_slm_x_bf16_j(X_bf16, Suh_bit1, slm_x_j, ti, M, K_in, z_flags, sg, lane);
        barrier(CLK_LOCAL_MEM_FENCE);
#define V4_GEN_LOAD_W \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * (size_t)n32; \
        for (uint i = (uint)lane; i < n32; i += 16u) { slm_tw[sg][i] = rotate(tw[i], 16u); } \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE); \
        const uint sb      = (lane == 0) ? ((n16 << 4) - 16u) : ((uint)lane * n16 - 16u); \
        const uint boff    = sb & 31u; \
        const uint rsh     = (32u - boff) & 31u; \
        const uint nz_mask = (uint)(-(int)(boff != 0u)); \
        uint ui = sb >> 5; \
        const uint a0 = slm_tw[sg][ui]; ui = select(ui + 1u, 0u, ui + 1u == n32); \
        const uint a1 = slm_tw[sg][ui]; uint w0 = (a0 << boff) | ((a1 >> rsh) & nz_mask); \
        ui = select(ui + 1u, 0u, ui + 1u == n32); \
        const uint a2 = slm_tw[sg][ui]; uint w1 = (a1 << boff) | ((a2 >> rsh) & nz_mask); \
        ui = select(ui + 1u, 0u, ui + 1u == n32); \
        const uint a3 = (n16 > 48u) ? slm_tw[sg][ui] : 0u; \
        uint w2 = (n16 > 48u) ? ((a2 << boff) | ((a3 >> rsh) & nz_mask)) : (a2 << boff); \
        ui = select(ui + 1u, 0u, ui + 1u == n32); \
        const uint a4 = (n16 > 80u) ? slm_tw[sg][ui] : 0u; \
        uint w3 = (n16 > 80u) ? ((a3 << boff) | ((a4 >> rsh) & nz_mask)) : 0u;
#define V4_GEN_LO(PACK_M, LF) \
        { V4_GEN_LOAD_W \
          ushort s0, s1, s2, s3, s4, s5, s6, s7; \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 0u) & 1u), s0); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 1u) & 1u), s1); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 2u) & 1u), s2); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 3u) & 1u), s3); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 4u) & 1u), s4); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 5u) & 1u), s5); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 6u) & 1u), s6); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 7u) & 1u), s7); \
          PACK_M(LF, s0, s1, s2, s3, s4, s5, s6, s7); \
          sub_group_barrier(CLK_LOCAL_MEM_FENCE); }
#define V4_GEN_HI(PACK_M, LF) \
        { V4_GEN_LOAD_W \
          ushort st; \
          for (uint q = 0u; q < 8u; ++q) { V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> q) & 1u), st); } \
          ushort s0, s1, s2, s3, s4, s5, s6, s7; \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >>  8u) & 1u), s0); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >>  9u) & 1u), s1); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 10u) & 1u), s2); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 11u) & 1u), s3); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 12u) & 1u), s4); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 13u) & 1u), s5); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 14u) & 1u), s6); \
          V4_ZIPF_SHL128_STEP(w0, w1, w2, w3, ka + ((mask16 >> 15u) & 1u), s7); \
          PACK_M(LF, s0, s1, s2, s3, s4, s5, s6, s7); \
          sub_group_barrier(CLK_LOCAL_MEM_FENCE); }
#define V4_GEN_LO_E(LF) V4_GEN_LO(V4_ZM16_PACK_EVEN, LF)
#define V4_GEN_LO_O(LF) V4_GEN_LO(V4_ZM16_PACK_ODD,  LF)
#define V4_GEN_HI_E(LF) V4_GEN_HI(V4_ZM16_PACK_EVEN, LF)
#define V4_GEN_HI_O(LF) V4_GEN_HI(V4_ZM16_PACK_ODD,  LF)
        V4_ZIPF_M16_2PASS_DPAS(sg_row0 + 0, acc0, V4_GEN_LO_E, V4_GEN_LO_O, V4_GEN_HI_E, V4_GEN_HI_O)
        V4_ZIPF_M16_2PASS_DPAS(sg_row0 + 8, acc1, V4_GEN_LO_E, V4_GEN_LO_O, V4_GEN_HI_E, V4_GEN_HI_O)
#undef V4_GEN_LOAD_W
#undef V4_GEN_LO
#undef V4_GEN_HI
#undef V4_GEN_LO_E
#undef V4_GEN_LO_O
#undef V4_GEN_HI_E
#undef V4_GEN_HI_O
        if (ti + 1 < n_tiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    v4_zipf_store_xmx_m16(acc0, sg_row0 + 0, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
    v4_zipf_store_xmx_m16(acc1, sg_row0 + 8, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
}

// ===========================================================================
// (15) H2 Xe2 Turbo Decode Kernels (Pure 128-GRF, 0 B Spill on bmg_g21 & bmg_g31):
//   - Dedicated SIMD32 k6 (n16=96) L=1024 solo + flattened-1D pair/triple twins
//     (0 dead Split-K WGs, exact L=1024 N_SGK=4 0-ULP parity).
//   - Fused 2-launch shared expert M=1 (SIMD32 L=1024 N_SGK=4 pair_sk_rot_m1_k6_h2 +
//     sh_sk_silu_down_m1_k6_h2, exact 0-ULP parity, -240 launches/step).
//   - Pre-rotated zero-SLM zero-barrier 2-tile-unrolled Zipf lm_head M=1 & M=16 (k5, k6).
// ===========================================================================
#define H2Z_USE_FOLD3 0
#define H2Z_ROWS_PER_SG 4

inline ushort h2d_f32_to_bf16_hw(const float f) {
#ifdef XEFITQ_PORTABLE_CPU
    return v4_f32_to_bf16_rne(f);
#else
    return intel_convert_bfloat16_as_ushort(f);
#endif
}

inline uint h2d_shfl_prev16(const uint v, const int lane) {
    const uint w15 = sub_group_broadcast(v, 15u);
    const uint up  = sub_group_shuffle_up(v, 1u);
    return select(up, w15, lane == 0);
}

#define H2D_K6_STEP_S32_XP(R0, R1, R2, HALF_SG, LANE16, XP, A0, B0, A1, B1) \
    do { \
        const uint _p2 = v4_shfl_prev16_in_s32((R2), (HALF_SG), (LANE16)); \
        const uint _m0 = (_p2 & 0xFFFF0000u) | ((R0) & 0xFFFFu); \
        const uint _w0 = v4_load_word_be16((R0)); \
        const uint _w1 = v4_load_word_be16((R1)); \
        const uint _w2 = v4_load_word_be16((R2)); \
        const uint _m1 = (_w0 << 16) | (_w1 >> 16); \
        const uint _m2 = (_w1 << 16) | (_w2 >> 16); \
        { \
            const float4 _xl = vload4(0, (XP)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m0 >> 10)), _xl.x, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m0 >>  4)), _xl.y, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w0 >>  2)), _xl.x, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m1 >> 12)), _xl.y, (B1)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w0 >> 14)), _xl.z, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w0 >>  8)), _xl.w, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m1 >>  6)), _xl.z, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w1 >> 16)), _xl.w, (B1)); \
        } \
        { \
            const float4 _xh = vload4(1, (XP)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w1 >> 10)), _xh.x, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w1 >>  4)), _xh.y, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m2 >>  2)), _xh.x, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w2 >> 12)), _xh.y, (B1)); \
            (A0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m2 >> 14)), _xh.z, (A0)); \
            (B0) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_m2 >>  8)), _xh.w, (B0)); \
            (A1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w2 >>  6)), _xh.z, (A1)); \
            (B1) = fma(v4_cubic02_fold3_f32_from_s16((ushort)(_w2)),       _xh.w, (B1)); \
        } \
    } while (0)

#define H2D_S32_K6_LOOP(KS_WG_EXPR, XR_PTR) \
    const int ks_wg     = (KS_WG_EXPR); \
    const int wg_active = (wg_n0 < N && ks_wg < k_splits); \
    const int sg      = (int)get_sub_group_id(); \
    const int lane32  = (int)get_sub_group_local_id(); \
    const int half_sg = lane32 >> 4; \
    const int lane16  = lane32 & 15; \
    const int odd     = lane16 & 1; \
    const int sg_n    = sg & 7; \
    const int sg_k    = sg >> 3; \
    const int tiles_n = N >> 4; \
    const int tiles_k = K >> 4; \
    const int tn      = (wg_n0 >> 4) + sg_n; \
    const size_t tk_stride = (size_t)tiles_n * 48u; \
    const size_t loff = (size_t)(lane16 * 3); \
    const int n_kblk  = K >> 7; \
    const int w_start = (ks_wg * n_kblk) / k_splits; \
    const int w_end   = ((ks_wg + 1) * n_kblk) / k_splits; \
    const int tk0     = w_start << 3; \
    const int tk1     = min(tiles_k, w_end << 3); \
    const int k_step  = 8; \
    float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f; \
    if (wg_active && tn < tiles_n && tk0 < tk1) { \
        const int tk_base = tk0 + sg_k * 2 + half_sg; \
        __global const uint  *tw = W_trel + ((size_t)tk_base * (size_t)tiles_n + (size_t)tn) * 48u + loff; \
        __global const float *xp = (XR_PTR) + (tk_base << 4) + (odd << 3); \
        const size_t w_step = (size_t)k_step * tk_stride; \
        const int    x_step = k_step << 4; \
        int tk = tk0 + sg_k * 2; \
        __attribute__((opencl_unroll_hint(1))) \
        for (; tk + k_step < tk1; tk += 2 * k_step) { \
            const uint2 va01 = vload2(0, tw);          const uint va2 = tw[2]; \
            const uint2 vb01 = vload2(0, tw + w_step); const uint vb2 = tw[w_step + 2]; \
            tw += 2u * w_step; \
            H2D_K6_STEP_S32_XP(va01.x, va01.y, va2, half_sg, lane16, xp,          a0, b0, a1, b1); \
            H2D_K6_STEP_S32_XP(vb01.x, vb01.y, vb2, half_sg, lane16, xp + x_step, a0, b0, a1, b1); \
            xp += 2 * x_step; \
        } \
        if (tk < tk1) { \
            const uint2 va01 = vload2(0, tw); const uint va2 = tw[2]; \
            H2D_K6_STEP_S32_XP(va01.x, va01.y, va2, half_sg, lane16, xp, a0, b0, a1, b1); \
        } \
    } \
    V4_M1_S32_EPILOGUE_128(a0, b0, a1, b1, half_sg, lane16, odd, wg_active, wg_n0, N, n_out, sg_n, sg_k, 4, ks_wg, k_splits, Svh, Out_bf16, Partial, h_mode, slm_red);

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_dec_m1_s32_k6_h2(
    __global const uint  *__restrict W_trel,
    __global const float *__restrict X_rot,
    __global const half  *__restrict Svh,
    __global ushort      *__restrict Out_bf16,
    __global float       *__restrict Partial,
    const int N, const int n_out, const int K, const int h_mode
) {
    __local float slm_red[4][128];
    const int wg_n0    = (int)get_group_id(0) * 128;
    const int k_splits = (int)get_num_groups(1);
    H2D_S32_K6_LOOP((int)get_group_id(1), X_rot)
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_pair_dec_m1_s32_k6_flat_h2(
    __global const uint  *__restrict W_a,
    __global const uint  *__restrict W_b,
    __global const float *__restrict X_rot,
    __global const half  *__restrict Svh_a,
    __global const half  *__restrict Svh_b,
    __global ushort      *__restrict Out_a,
    __global ushort      *__restrict Out_b,
    __global float       *__restrict Partial_a,
    __global float       *__restrict Partial_b,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int K, const int h_mode,
    const int k_splits_a, const int k_splits_b,
    const int xr_stride
) {
    __local float slm_red[4][128];
    const int tiles_a = N_a >> 7;
    const int w_a     = tiles_a * k_splits_a;
    const int wg      = (int)get_group_id(0);
    const int which   = (wg < w_a) ? 0 : 1;
    const int loc     = which ? (wg - w_a) : wg;
    const int tiles_p = which ? (N_b >> 7) : tiles_a;
    const int k_splits = which ? k_splits_b : k_splits_a;
    const int ks_wg_p  = loc / tiles_p;
    const int wg_n0    = (loc - ks_wg_p * tiles_p) * 128;
    __global const uint  *W_trel   = which ? W_b       : W_a;
    __global const half  *Svh      = which ? Svh_b     : Svh_a;
    __global ushort      *Out_bf16 = which ? Out_b     : Out_a;
    __global float       *Partial  = which ? Partial_b : Partial_a;
    const int N     = which ? N_b     : N_a;
    const int n_out = which ? n_out_b : n_out_a;
    __global const float *Xr = X_rot + (size_t)(which * xr_stride);
    H2D_S32_K6_LOOP(ks_wg_p, Xr)
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_triple_dec_m1_s32_k6_flat_h2(
    __global const uint  *__restrict W_a,
    __global const uint  *__restrict W_b,
    __global const uint  *__restrict W_c,
    __global const float *__restrict X_rot,
    __global const half  *__restrict Svh_a,
    __global const half  *__restrict Svh_b,
    __global const half  *__restrict Svh_c,
    __global ushort      *__restrict Out_a,
    __global ushort      *__restrict Out_b,
    __global ushort      *__restrict Out_c,
    __global float       *__restrict Partial_a,
    __global float       *__restrict Partial_b,
    __global float       *__restrict Partial_c,
    const int N_a, const int n_out_a,
    const int N_b, const int n_out_b,
    const int N_c, const int n_out_c,
    const int K, const int h_mode,
    const int k_splits_a, const int k_splits_b, const int k_splits_c,
    const int xr_stride
) {
    __local float slm_red[4][128];
    const int tiles_a = N_a >> 7;
    const int tiles_b = N_b >> 7;
    const int w_a     = tiles_a * k_splits_a;
    const int w_b     = tiles_b * k_splits_b;
    const int wg      = (int)get_group_id(0);
    const int which   = (wg < w_a) ? 0 : ((wg < w_a + w_b) ? 1 : 2);
    const int loc     = (which == 0) ? wg : ((which == 1) ? (wg - w_a) : (wg - w_a - w_b));
    const int tiles_p  = (which == 0) ? tiles_a    : ((which == 1) ? tiles_b    : (N_c >> 7));
    const int k_splits = (which == 0) ? k_splits_a : ((which == 1) ? k_splits_b : k_splits_c);
    const int ks_wg_p  = loc / tiles_p;
    const int wg_n0    = (loc - ks_wg_p * tiles_p) * 128;
    __global const uint  *W_trel   = (which == 0) ? W_a       : ((which == 1) ? W_b       : W_c);
    __global const half  *Svh      = (which == 0) ? Svh_a     : ((which == 1) ? Svh_b     : Svh_c);
    __global ushort      *Out_bf16 = (which == 0) ? Out_a     : ((which == 1) ? Out_b     : Out_c);
    __global float       *Partial  = (which == 0) ? Partial_a : ((which == 1) ? Partial_b : Partial_c);
    const int N     = (which == 0) ? N_a     : ((which == 1) ? N_b     : N_c);
    const int n_out = (which == 0) ? n_out_a : ((which == 1) ? n_out_b : n_out_c);
    __global const float *Xr = X_rot + (size_t)(which * xr_stride);
    H2D_S32_K6_LOOP(ks_wg_p, Xr)
}

#undef H2D_S32_K6_LOOP

// Fused 2-Launch Shared Expert M=1 (Exact SIMD32 L=1024 N_SGK=4 -> 0-ULP parity, -240 launches/step!)
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_pair_sk_rot_m1_k6_h2(
    __global const uint   *__restrict W_g,
    __global const uint   *__restrict W_u,
    __global const ushort *__restrict X_in,
    __global const ushort *__restrict Suh_g,
    __global const ushort *__restrict Suh_u,
    __global float        *__restrict Part,
    const int I,
    const int K,
    const int use_suh_g,
    const int use_suh_u,
    const int h_in_mode
) {
    __local float slm_xf[4][128];
    __local float slm_red[4][128];

    const int tiles_i = I >> 7;
    const int gid     = (int)get_group_id(0);
    const int which   = (gid < tiles_i) ? 0 : 1;
    const int lgid    = which ? (gid - tiles_i) : gid;
    const int ks_wg   = (int)get_group_id(1);
    const int SK      = (int)get_num_groups(1);
    const int wg_n0   = lgid * 128;
    if (wg_n0 >= I) return;

    const int sg      = (int)get_sub_group_id();
    const int lane32  = (int)get_sub_group_local_id();
    const int half_sg = lane32 >> 4;
    const int lane16  = lane32 & 15;
    const int odd     = lane16 & 1;
    const int sg_n    = sg & 7;
    const int sg_k    = sg >> 3;

    __global const uint   *W_p   = which ? W_u : W_g;
    __global const ushort *Suh_p = which ? Suh_u : Suh_g;
    const int use_suh            = which ? use_suh_u : use_suh_g;

    const int n_kblk  = K >> 7;
    const int w_start = (ks_wg * n_kblk) / SK;
    const int w_end   = ((ks_wg + 1) * n_kblk) / SK;
    const int tiles_n = I >> 4;
    const int tn      = (wg_n0 >> 4) + sg_n;
    const size_t tk_stride = (size_t)tiles_n * 48u;
    const size_t w_step    = 8u * tk_stride;
    const size_t loff      = (size_t)(lane16 * 3);

    float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int b0_i = w_start; b0_i < w_end; b0_i += 4) {
        const int bn = min(4, w_end - b0_i);
        if (sg < bn) {
            const int base = ((b0_i + sg) << 7) + (lane32 << 2);
            const ushort4 xr = vload4(0, X_in + base);
            float v0 = v4_bf16_to_f32(xr.s0);
            float v1 = v4_bf16_to_f32(xr.s1);
            float v2 = v4_bf16_to_f32(xr.s2);
            float v3 = v4_bf16_to_f32(xr.s3);
            if (use_suh == 1) {
                const ushort4 sr = vload4(0, Suh_p + base);
                v0 *= v4_bf16_to_f32(sr.s0);
                v1 *= v4_bf16_to_f32(sr.s1);
                v2 *= v4_bf16_to_f32(sr.s2);
                v3 *= v4_bf16_to_f32(sr.s3);
            } else if (use_suh == 2) {
                const ushort4 sr = vload4(0, Suh_p + base);
                v0 *= (float)as_half(sr.s0);
                v1 *= (float)as_half(sr.s1);
                v2 *= (float)as_half(sr.s2);
                v3 *= (float)as_half(sr.s3);
            }
            if (h_in_mode == 2) {
                v4_fwht128_4elem_s32(&v0, &v1, &v2, &v3, lane32, 16);
                v0 *= V4_INV_SQRT128; v1 *= V4_INV_SQRT128; v2 *= V4_INV_SQRT128; v3 *= V4_INV_SQRT128;
            } else if (h_in_mode == 1) {
                v4_fwht128_4elem_s32(&v0, &v1, &v2, &v3, lane32, 2);
                v0 *= V4_INV_SQRT16; v1 *= V4_INV_SQRT16; v2 *= V4_INV_SQRT16; v3 *= V4_INV_SQRT16;
            }
            const uint p01 = as_uint((half2)(convert_half_rte(v0), convert_half_rte(v1)));
            const uint p23 = as_uint((half2)(convert_half_rte(v2), convert_half_rte(v3)));
            const int is_hi = (lane32 & 2);
            const uint recv_p = sub_group_shuffle_xor(is_hi ? p01 : p23, 2u);
            const half2 lo2 = as_half2(is_hi ? recv_p : p01);
            const half2 hi2 = as_half2(is_hi ? p23    : recv_p);
            const float4 out4 = (float4)(
                (float)lo2.x * V4_FOLD3_ALPHA, (float)lo2.y * V4_FOLD3_ALPHA,
                (float)hi2.x * V4_FOLD3_ALPHA, (float)hi2.y * V4_FOLD3_ALPHA);
            const int t16 = lane32 >> 2;
            const int q4  = lane32 & 3;
            const int map_q4 = ((q4 & 1) << 1) | ((q4 >> 1) & 1);
            vstore4(out4, 0, &slm_xf[sg][(t16 << 4) + (map_q4 << 2)]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int tk0 = b0_i << 3;
        const int tk_cnt = bn << 3;
        const int tk_base = tk0 + sg_k * 2 + half_sg;
        __global const uint *tw = W_p + ((size_t)tk_base * (size_t)tiles_n + (size_t)tn) * 48u + loff;
        __local const float *xp = &slm_xf[0][0] + ((sg_k * 2 + half_sg) << 4) + (odd << 3);
        int t_loc = sg_k * 2;
        __attribute__((opencl_unroll_hint(1)))
        for (; t_loc + 8 < tk_cnt; t_loc += 16) {
            const uint2 va01 = vload2(0, tw);          const uint va2 = tw[2];
            const uint2 vb01 = vload2(0, tw + w_step); const uint vb2 = tw[w_step + 2];
            tw += 2u * w_step;
            H2D_K6_STEP_S32_XP(va01.x, va01.y, va2, half_sg, lane16, xp,       a0, b0, a1, b1);
            H2D_K6_STEP_S32_XP(vb01.x, vb01.y, vb2, half_sg, lane16, xp + 128, a0, b0, a1, b1);
            xp += 256;
        }
        if (t_loc < tk_cnt) {
            const uint2 va01 = vload2(0, tw); const uint va2 = tw[2];
            H2D_K6_STEP_S32_XP(va01.x, va01.y, va2, half_sg, lane16, xp, a0, b0, a1, b1);
        }
        if (b0_i + 4 < w_end) barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float r0 = a0 + b0;
    const float r1 = a1 + b1;
    const float u0 = r0 + sub_group_shuffle_xor(r0, 16);
    const float u1 = r1 + sub_group_shuffle_xor(r1, 16);
    const float s0 = u0 + sub_group_shuffle_xor(u0, 1);
    const float s1 = u1 + sub_group_shuffle_xor(u1, 1);
    if (half_sg == 0) {
        const int mc16 = (lane16 >> 1) + (odd << 3);
        slm_red[sg_k][sg_n * 16 + mc16] = (odd == 0) ? s0 : s1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int tid = (int)get_local_id(0);
    if (tid < 128) {
        const float sum = (slm_red[0][tid] + slm_red[1][tid]) + (slm_red[2][tid] + slm_red[3][tid]);
        Part[((size_t)ks_wg * 2u + (size_t)which) * (size_t)I + (size_t)(wg_n0 + tid)] = sum;
    }
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(1024, 1, 1)))
__kernel void xefitq_v4_sh_sk_silu_down_m1_k6_h2(
    __global const float  *__restrict Part,
    __global const half   *__restrict Svh_g,
    __global const half   *__restrict Svh_u,
    __global const ushort *__restrict Suh_d,
    __global const uint   *__restrict W_down,
    __global const half   *__restrict Svh_d,
    __global ushort       *__restrict Out_bf16,
    const int I,
    const int N,
    const int SK,
    const int use_suh_d,
    const int h_in_d,
    const int h_out_gu,
    const int h_out_d
) {
    __local float  slm_p[4][2][128];
    __local ushort slm_act[512];
    __local float  slm_xf[4][128];
    __local float  slm_red[4][128];

    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N) return;
    const int tid     = (int)get_local_id(0);
    const int sg      = (int)get_sub_group_id();
    const int lane32  = (int)get_sub_group_local_id();
    const int half_sg = lane32 >> 4;
    const int lane16  = lane32 & 15;
    const int odd     = lane16 & 1;
    const int sg_n    = sg & 7;
    const int sg_k    = sg >> 3;

    // Step 1: Exact Split-K epilogue (raw sum -> fwht16 -> h8 -> Svh -> rne BF16) + exact qwen4_silu_mul_vec_bf16
    if (tid < 512) {
        const int blk_i = tid >> 7;
        const int c128  = tid & 127;
        float ag = 0.0f, au = 0.0f;
        for (int s = 0; s < SK; ++s) {
            const size_t base = (size_t)s * (size_t)(2 * I) + (size_t)tid;
            ag += Part[base];
            au += Part[base + (size_t)I];
        }
        slm_p[blk_i][0][c128] = (h_out_gu != 0) ? v4_fwht16_lane(ag, c128 & 15) : ag;
        slm_p[blk_i][1][c128] = (h_out_gu != 0) ? v4_fwht16_lane(au, c128 & 15) : au;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 512) {
        const int blk_i = tid >> 7;
        const int c128  = tid & 127;
        const int grp   = c128 >> 4;
        const int l16   = c128 & 15;
        float gv = slm_p[blk_i][0][c128];
        float uv = slm_p[blk_i][1][c128];
        if (h_out_gu == 2) {
            gv = v4_h8_row(slm_p[blk_i][0][  0 + l16], slm_p[blk_i][0][ 16 + l16],
                           slm_p[blk_i][0][ 32 + l16], slm_p[blk_i][0][ 48 + l16],
                           slm_p[blk_i][0][ 64 + l16], slm_p[blk_i][0][ 80 + l16],
                           slm_p[blk_i][0][ 96 + l16], slm_p[blk_i][0][112 + l16], grp);
            uv = v4_h8_row(slm_p[blk_i][1][  0 + l16], slm_p[blk_i][1][ 16 + l16],
                           slm_p[blk_i][1][ 32 + l16], slm_p[blk_i][1][ 48 + l16],
                           slm_p[blk_i][1][ 64 + l16], slm_p[blk_i][1][ 80 + l16],
                           slm_p[blk_i][1][ 96 + l16], slm_p[blk_i][1][112 + l16], grp);
        } else if (h_out_gu == 1) {
            gv *= V4_INV_SQRT16;
            uv *= V4_INV_SQRT16;
        }
        const float gf = v4_bf16_to_f32(v4_f32_to_bf16_rne(gv * (float)Svh_g[tid]));
        const float uf = v4_bf16_to_f32(v4_f32_to_bf16_rne(uv * (float)Svh_u[tid]));
#ifdef XEFITQ_PORTABLE_CPU
        slm_act[tid] = v4_f32_to_bf16_rne(v4_silu_f32(gf) * uf);
#else
        slm_act[tid] = intel_convert_bfloat16_as_ushort(v4_silu_f32(gf) * uf);
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 2: Exact xefitq_v4_rot_x_m1 on slm_act[512] into slm_xf[4][128]
    if (sg < 4) {
        const int base = (sg << 7) + (lane32 << 2);
        const ushort4 xr = vload4(0, slm_act + base);
        float v0 = v4_bf16_to_f32(xr.s0);
        float v1 = v4_bf16_to_f32(xr.s1);
        float v2 = v4_bf16_to_f32(xr.s2);
        float v3 = v4_bf16_to_f32(xr.s3);
        if (use_suh_d == 1) {
            const ushort4 sr = vload4(0, Suh_d + base);
            v0 *= v4_bf16_to_f32(sr.s0);
            v1 *= v4_bf16_to_f32(sr.s1);
            v2 *= v4_bf16_to_f32(sr.s2);
            v3 *= v4_bf16_to_f32(sr.s3);
        } else if (use_suh_d == 2) {
            const ushort4 sr = vload4(0, Suh_d + base);
            v0 *= (float)as_half(sr.s0);
            v1 *= (float)as_half(sr.s1);
            v2 *= (float)as_half(sr.s2);
            v3 *= (float)as_half(sr.s3);
        }
        if (h_in_d == 2) {
            v4_fwht128_4elem_s32(&v0, &v1, &v2, &v3, lane32, 16);
            v0 *= V4_INV_SQRT128; v1 *= V4_INV_SQRT128; v2 *= V4_INV_SQRT128; v3 *= V4_INV_SQRT128;
        } else if (h_in_d == 1) {
            v4_fwht128_4elem_s32(&v0, &v1, &v2, &v3, lane32, 2);
            v0 *= V4_INV_SQRT16; v1 *= V4_INV_SQRT16; v2 *= V4_INV_SQRT16; v3 *= V4_INV_SQRT16;
        }
        const uint p01 = as_uint((half2)(convert_half_rte(v0), convert_half_rte(v1)));
        const uint p23 = as_uint((half2)(convert_half_rte(v2), convert_half_rte(v3)));
        const int is_hi = (lane32 & 2);
        const uint recv_p = sub_group_shuffle_xor(is_hi ? p01 : p23, 2u);
        const half2 lo2 = as_half2(is_hi ? recv_p : p01);
        const half2 hi2 = as_half2(is_hi ? p23    : recv_p);
        const float4 out4 = (float4)(
            (float)lo2.x * V4_FOLD3_ALPHA, (float)lo2.y * V4_FOLD3_ALPHA,
            (float)hi2.x * V4_FOLD3_ALPHA, (float)hi2.y * V4_FOLD3_ALPHA);
        const int t16 = lane32 >> 2;
        const int q4  = lane32 & 3;
        const int map_q4 = ((q4 & 1) << 1) | ((q4 >> 1) & 1);
        vstore4(out4, 0, &slm_xf[sg][(t16 << 4) + (map_q4 << 2)]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 3: Exact SIMD32 L=1024 N_SGK=4 k6 GEMV over K=512 (32 tiles -> 2 unrolled pairs) + V4_M1_S32_EPILOGUE_128
    const int tiles_n = N >> 4;
    const int tn      = (wg_n0 >> 4) + sg_n;
    const size_t tk_stride = (size_t)tiles_n * 48u;
    const size_t w_step    = 8u * tk_stride;
    const int tk_base      = sg_k * 2 + half_sg;
    __global const uint *tw = W_down + ((size_t)tk_base * (size_t)tiles_n + (size_t)tn) * 48u + (size_t)(lane16 * 3);
    __local const float *xp = &slm_xf[0][0] + (tk_base << 4) + (odd << 3);
    float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int tk = sg_k * 2; tk + 8 < 32; tk += 16) {
        const uint2 va01 = vload2(0, tw);          const uint va2 = tw[2];
        const uint2 vb01 = vload2(0, tw + w_step); const uint vb2 = tw[w_step + 2];
        tw += 2u * w_step;
        H2D_K6_STEP_S32_XP(va01.x, va01.y, va2, half_sg, lane16, xp,       a0, b0, a1, b1);
        H2D_K6_STEP_S32_XP(vb01.x, vb01.y, vb2, half_sg, lane16, xp + 128, a0, b0, a1, b1);
        xp += 256;
    }
    V4_M1_S32_EPILOGUE_128(a0, b0, a1, b1, half_sg, lane16, odd, 1, wg_n0, N, N, sg_n, sg_k, 4, 0, 1, Svh_d, Out_bf16, ((__global float *)0), h_out_d, slm_red);
}
#undef H2D_K6_STEP_S32_XP

// Pre-Rotated Zero-SLM, Zero-Barrier Zipf lm_head M=1 & M=16 Turbo (k5, k6 — 0-ULP bit-exact!)
inline float h2z_w_f32_from_s16(const ushort s) {
#if H2Z_USE_FOLD3
    return v4_cubic02_fold3_f32_from_s16(s);
#else
    return v4_cubic02_f32_from_s16(s);
#endif
}

inline uint h2z_s16_to_bf16_u(const ushort s) {
    return (uint)h2d_f32_to_bf16_hw(h2z_w_f32_from_s16(s));
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void xefitq_v4_zipf_rot_x_m1_h2(
    __global const ushort *__restrict X_bf16,
    __global const uchar  *__restrict Suh_bit1,
    __global float        *__restrict X_rot_f32,
    const int  K_in,
    const int  K_pad,
    const uint z_flags
) {
    const int b128   = (int)get_group_id(0);
    const int lane   = (int)get_sub_group_local_id();
    const int k_base = b128 << 7;
    if (k_base >= K_pad) return;
    const bool use_h16 = ((z_flags & V4_ZIPF_FLAG_USE_H16) != 0u);
    const bool use_suh = ((z_flags & V4_ZIPF_FLAG_BIT1_SUH) != 0u) && (Suh_bit1 != 0);

    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int k_idx = k_base + (j << 4) + lane;
        float xv = (k_idx < K_in) ? v4_bf16_to_f32(X_bf16[k_idx]) : 0.0f;
        if (use_suh && k_idx < K_in) {
            const uint bit = (uint)((Suh_bit1[k_idx >> 3] >> (k_idx & 7)) & 1u);
            xv = select(xv, -xv, bit != 0u);
        }
        v[j] = xv;
    }
    if (use_h16) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = v4_fwht16_lane(v[j], lane) * V4_INV_SQRT16;
    } else {
        v4_fwht128_sg16(v, lane);
    }

    const int ti     = b128 >> 1;
    const int half_i = b128 & 1;
    __global float *dst = X_rot_f32 + (size_t)ti * 256u + (size_t)(half_i * 128);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
#if H2Z_USE_FOLD3
        dst[j * 16 + lane] = v[j] * V4_FOLD3_ALPHA;
#else
        dst[j * 16 + lane] = v[j];
#endif
    }
}

// A pair of lanes shares five words. Carry the previous 16 bits across the tile seam.
inline uint3 v4_zipf_k5_window(__global const uint *tw, const int lane) {
    const int off = (lane >> 1) * 5 + ((lane & 1) << 1);
    const uint2 r = vload2(0, tw + off);
    const uint z = tw[off + 2];
    const uint prev = v4_shfl_prev_u32(z, sub_group_broadcast(z, 15u), lane);
    const uint w0 = (lane & 1) ? rotate(r.x, 16u) : ((prev & 0xffff0000u) | (r.x & 0xffffu));
    const uint w1 = (lane & 1) ? rotate(r.y, 16u) : ((r.x & 0xffff0000u) | (r.y & 0xffffu));
    const uint w2 = (lane & 1) ? rotate(z, 16u) : ((r.y & 0xffff0000u) | (z & 0xffffu));
    return (uint3)(w0, w1, w2);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k5_m1_h2(
    __global const float *__restrict X_rot_f32,
    __global const uint  *__restrict Tier_payload,
    __global const half  *__restrict Row_scale,
    __global const uint  *__restrict Inv_perm,
    __global float       *__restrict Logits,
    const uint tier_row_off,
    const int  tier_rows,
    const int  K_pad
) {
    const int wg_row0 = (int)get_group_id(0) * (16 * H2Z_ROWS_PER_SG);
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const int n_pairs = n_tiles >> 1;
    const size_t row_stride = (size_t)n_tiles * 40u;

    __attribute__((opencl_unroll_hint(1)))
    for (int r = 0; r < H2Z_ROWS_PER_SG; ++r) {
        const int lrow = wg_row0 + sg * H2Z_ROWS_PER_SG + r;
        if (lrow >= tier_rows) break;
        __global const uint *tw_row = Tier_payload + (size_t)lrow * row_stride;
        float a = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int ph = 0; ph < n_pairs; ++ph) {
            const int ti = ph << 1;
            __global const uint *twA = tw_row + (size_t)ti * 40u;
            __global const uint *twB = twA + 40u;
            const uint3 wa = v4_zipf_k5_window(twA, lane);
            const uint3 wb = v4_zipf_k5_window(twB, lane);
            __global const float *xpA = X_rot_f32 + (size_t)ti * 256u + (size_t)(lane * 16);
            V4_ZIPF_K5_DOT(wa.x, wa.y, wa.z, 0u, 0u, 0u, 0u, xpA,       a);
            V4_ZIPF_K5_DOT(wb.x, wb.y, wb.z, 0u, 0u, 0u, 0u, xpA + 256, a);
        }
        if (n_tiles & 1) {
            const int ti = n_tiles - 1;
            __global const uint *tw = tw_row + (size_t)ti * 40u;
            const uint3 wa = v4_zipf_k5_window(tw, lane);
            V4_ZIPF_K5_DOT(wa.x, wa.y, wa.z, 0u, 0u, 0u, 0u, X_rot_f32 + (size_t)ti * 256u + (size_t)(lane * 16), a);
        }
        const float dot = sub_group_reduce_add(a);
        if (lane == 0) {
            const uint orig = Inv_perm[tier_row_off + (uint)lrow];
            Logits[orig] = dot * (float)Row_scale[orig];
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k6_m1_h2(
    __global const float *__restrict X_rot_f32,
    __global const uint  *__restrict Tier_payload,
    __global const half  *__restrict Row_scale,
    __global const uint  *__restrict Inv_perm,
    __global float       *__restrict Logits,
    const uint tier_row_off,
    const int  tier_rows,
    const int  K_pad
) {
    const int wg_row0 = (int)get_group_id(0) * (16 * H2Z_ROWS_PER_SG);
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const int n_pairs = n_tiles >> 1;
    const size_t row_stride = (size_t)n_tiles * 48u;
    const int loff = lane * 3;

    __attribute__((opencl_unroll_hint(1)))
    for (int r = 0; r < H2Z_ROWS_PER_SG; ++r) {
        const int lrow = wg_row0 + sg * H2Z_ROWS_PER_SG + r;
        if (lrow >= tier_rows) break;
        __global const uint *tw_row = Tier_payload + (size_t)lrow * row_stride + (size_t)loff;
        float a = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int ph = 0; ph < n_pairs; ++ph) {
            const int ti = ph << 1;
            __global const uint *twA = tw_row + (size_t)ti * 48u;
            __global const uint *twB = twA + 48u;
            const uint2 va01 = vload2(0, twA); const uint va2 = twA[2];
            const uint2 vb01 = vload2(0, twB); const uint vb2 = twB[2];
            const uint a0 = rotate(va01.x, 16u), a1 = rotate(va01.y, 16u), a2 = rotate(va2, 16u);
            const uint b0 = rotate(vb01.x, 16u), b1 = rotate(vb01.y, 16u), b2 = rotate(vb2, 16u);
            __global const float *xpA = X_rot_f32 + (size_t)ti * 256u + (size_t)(lane * 16);
            V4_ZIPF_K6_DOT(a0, a1, a2, lane, xpA,       a);
            V4_ZIPF_K6_DOT(b0, b1, b2, lane, xpA + 256, a);
        }
        if (n_tiles & 1) {
            const int ti = n_tiles - 1;
            __global const uint *tw = tw_row + (size_t)ti * 48u;
            const uint2 va01 = vload2(0, tw); const uint va2 = tw[2];
            const uint w0 = rotate(va01.x, 16u), w1 = rotate(va01.y, 16u), w2 = rotate(va2, 16u);
            V4_ZIPF_K6_DOT(w0, w1, w2, lane, X_rot_f32 + (size_t)ti * 256u + (size_t)(lane * 16), a);
        }
        const float dot = sub_group_reduce_add(a);
        if (lane == 0) {
            const uint orig = Inv_perm[tier_row_off + (uint)lrow];
            Logits[orig] = dot * (float)Row_scale[orig];
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void xefitq_v4_zipf_rot_x_m16_h2(
    __global const ushort *__restrict X_bf16,
    __global const uchar  *__restrict Suh_bit1,
    __global ushort       *__restrict X_rot_bf16,
    const int  M,
    const int  K_in,
    const int  K_pad,
    const uint z_flags
) {
    const int b128   = (int)get_group_id(0);
    const int m      = (int)get_group_id(1);
    const int lane   = (int)get_sub_group_local_id();
    const int k_base = b128 << 7;
    if (m >= M || k_base >= K_pad) return;
    const bool use_h16 = ((z_flags & V4_ZIPF_FLAG_USE_H16) != 0u);
    const bool use_suh = ((z_flags & V4_ZIPF_FLAG_BIT1_SUH) != 0u) && (Suh_bit1 != 0);

    __global const ushort *xrow = X_bf16 + (size_t)m * (size_t)K_in;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int k_idx = k_base + (j << 4) + lane;
        float xv = (k_idx < K_in) ? v4_bf16_to_f32(xrow[k_idx]) : 0.0f;
        if (use_suh && k_idx < K_in) {
            const uint bit = (uint)((Suh_bit1[k_idx >> 3] >> (k_idx & 7)) & 1u);
            xv = select(xv, -xv, bit != 0u);
        }
        v[j] = xv;
    }
    if (use_h16) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = v4_fwht16_lane(v[j], lane) * V4_INV_SQRT16;
    } else {
        v4_fwht128_sg16(v, lane);
    }

    const int ti     = b128 >> 1;
    const int half_i = b128 & 1;
    const float sc   = H2Z_USE_FOLD3 ? V4_FOLD3_ALPHA : 1.0f;
    __global ushort *dst = X_rot_bf16 + (((size_t)ti * 16u + (size_t)lane) * 16u + (size_t)m) * 16u + (size_t)(half_i * 8);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dst[j] = h2d_f32_to_bf16_hw(v[j] * sc);
    }
}

#define H2Z_PACK8_E(F, S0,S1,S2,S3,S4,S5,S6,S7) \
    p0.F = h2z_s16_to_bf16_u((S0)); p1.F = h2z_s16_to_bf16_u((S1)); \
    p2.F = h2z_s16_to_bf16_u((S2)); p3.F = h2z_s16_to_bf16_u((S3)); \
    p4.F = h2z_s16_to_bf16_u((S4)); p5.F = h2z_s16_to_bf16_u((S5)); \
    p6.F = h2z_s16_to_bf16_u((S6)); p7.F = h2z_s16_to_bf16_u((S7));

#define H2Z_PACK8_O(F, S0,S1,S2,S3,S4,S5,S6,S7) \
    p0.F |= (h2z_s16_to_bf16_u((S0)) << 16); p1.F |= (h2z_s16_to_bf16_u((S1)) << 16); \
    p2.F |= (h2z_s16_to_bf16_u((S2)) << 16); p3.F |= (h2z_s16_to_bf16_u((S3)) << 16); \
    p4.F |= (h2z_s16_to_bf16_u((S4)) << 16); p5.F |= (h2z_s16_to_bf16_u((S5)) << 16); \
    p6.F |= (h2z_s16_to_bf16_u((S6)) << 16); p7.F |= (h2z_s16_to_bf16_u((S7)) << 16);

#ifdef XEFITQ_PORTABLE_CPU
#define H2Z_DPAS_J(J, P_VEC, ACC_VAR) do { (void)(J); (void)(P_VEC); (ACC_VAR) += (float8)(0.0f); } while (0)
#else
#define H2Z_DPAS_J(J, P_VEC, ACC_VAR) \
    do { \
        const __global uint *_xp = (const __global uint *)(X_rot_bf16 + (((size_t)ti * 16u + (size_t)(J)) * 16u + (size_t)lane) * 16u); \
        const int8 _xb = valid_m ? as_int8(vload8(0, _xp)) : (int8)(0); \
        (ACC_VAR) = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8((P_VEC)), _xb, (ACC_VAR)); \
    } while (0)
#endif

#define H2Z_RUN_PASS8(ROW0, ACC, J0, RM) \
    if ((ROW0) < tier_rows) { \
        uint4 p0 = (uint4)(0u), p1 = (uint4)(0u), p2 = (uint4)(0u), p3 = (uint4)(0u); \
        uint4 p4 = (uint4)(0u), p5 = (uint4)(0u), p6 = (uint4)(0u), p7 = (uint4)(0u); \
        { const int lrow = (ROW0) + 0; if (lrow < tier_rows) { RM(H2Z_PACK8_E, x) } } \
        { const int lrow = (ROW0) + 1; if (lrow < tier_rows) { RM(H2Z_PACK8_O, x) } } \
        { const int lrow = (ROW0) + 2; if (lrow < tier_rows) { RM(H2Z_PACK8_E, y) } } \
        { const int lrow = (ROW0) + 3; if (lrow < tier_rows) { RM(H2Z_PACK8_O, y) } } \
        { const int lrow = (ROW0) + 4; if (lrow < tier_rows) { RM(H2Z_PACK8_E, z) } } \
        { const int lrow = (ROW0) + 5; if (lrow < tier_rows) { RM(H2Z_PACK8_O, z) } } \
        { const int lrow = (ROW0) + 6; if (lrow < tier_rows) { RM(H2Z_PACK8_E, w) } } \
        { const int lrow = (ROW0) + 7; if (lrow < tier_rows) { RM(H2Z_PACK8_O, w) } } \
        H2Z_DPAS_J((J0) + 0, p0, ACC); H2Z_DPAS_J((J0) + 1, p1, ACC); \
        H2Z_DPAS_J((J0) + 2, p2, ACC); H2Z_DPAS_J((J0) + 3, p3, ACC); \
        H2Z_DPAS_J((J0) + 4, p4, ACC); H2Z_DPAS_J((J0) + 5, p5, ACC); \
        H2Z_DPAS_J((J0) + 6, p6, ACC); H2Z_DPAS_J((J0) + 7, p7, ACC); \
    }

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k5_m16_h2(
    __global const ushort *__restrict X_rot_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int  tier_rows,
    const int  M,
    const int  V,
    const int  K_pad
) {
    const int wg_row0 = (int)get_group_id(0) * 128;
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 40u;
    const uint sb      = (lane == 0) ? (80u * 16u - 16u) : ((uint)lane * 80u - 16u);
    const uint u0_i    = sb >> 5;
    const uint u1_i    = select(u0_i + 1u, 0u, u0_i + 1u == 40u);
    const uint u2_i    = select(u1_i + 1u, 0u, u1_i + 1u == 40u);
    const uint u3_i    = select(u2_i + 1u, 0u, u2_i + 1u == 40u);
    const uint boff    = sb & 31u;
    const uint rsh     = (32u - boff) & 31u;
    const uint nz_mask = (uint)(-(int)(boff != 0u));
    const int  sg_row0 = wg_row0 + sg * 16;
    const bool valid_m = (lane < M);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int ti = 0; ti < n_tiles; ++ti) {
#define H2Z_K5_LO(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 40u; \
        const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u), a2 = rotate(tw[u2_i], 16u); \
        const uint hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask); \
        const uint mid = (a1 << boff) | ((a2 >> rsh) & nz_mask); \
        PACK_M(LF, \
            v4_ext_64_to_16(hi, mid, 43u), v4_ext_64_to_16(hi, mid, 38u), \
            v4_ext_64_to_16(hi, mid, 33u), v4_ext_64_to_16(hi, mid, 28u), \
            v4_ext_64_to_16(hi, mid, 23u), v4_ext_64_to_16(hi, mid, 18u), \
            v4_ext_64_to_16(hi, mid, 13u), v4_ext_64_to_16(hi, mid,  8u))
#define H2Z_K5_HI(PACK_M, LF) \
        __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 40u; \
        const uint a0 = rotate(tw[u0_i], 16u), a1 = rotate(tw[u1_i], 16u), a2 = rotate(tw[u2_i], 16u), a3 = rotate(tw[u3_i], 16u); \
        const uint hi  = (a0 << boff) | ((a1 >> rsh) & nz_mask); \
        const uint mid = (a1 << boff) | ((a2 >> rsh) & nz_mask); \
        const uint lo  = (a2 << boff) | ((a3 >> rsh) & nz_mask); \
        PACK_M(LF, \
            v4_ext_64_to_16(hi,  mid,  3u), v4_ext_64_to_16(mid, lo,  30u), \
            v4_ext_64_to_16(mid, lo,  25u), v4_ext_64_to_16(mid, lo,  20u), \
            v4_ext_64_to_16(mid, lo,  15u), v4_ext_64_to_16(mid, lo,  10u), \
            v4_ext_64_to_16(mid, lo,   5u), v4_ext_64_to_16(mid, lo,   0u))
        H2Z_RUN_PASS8(sg_row0 + 0, acc0, 0, H2Z_K5_LO)
        H2Z_RUN_PASS8(sg_row0 + 0, acc0, 8, H2Z_K5_HI)
        H2Z_RUN_PASS8(sg_row0 + 8, acc1, 0, H2Z_K5_LO)
        H2Z_RUN_PASS8(sg_row0 + 8, acc1, 8, H2Z_K5_HI)
#undef H2Z_K5_LO
#undef H2Z_K5_HI
    }
    v4_zipf_store_xmx_m16(acc0, sg_row0 + 0, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
    v4_zipf_store_xmx_m16(acc1, sg_row0 + 8, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void xefitq_v4_zipf_lmhead_k6_m16_h2(
    __global const ushort *__restrict X_rot_bf16,
    __global const uint   *__restrict Tier_payload,
    __global const half   *__restrict Row_scale,
    __global const uint   *__restrict Inv_perm,
    __global float        *__restrict Logits,
    const uint tier_row_off,
    const int  tier_rows,
    const int  M,
    const int  V,
    const int  K_pad
) {
    const int wg_row0 = (int)get_group_id(0) * 128;
    if (wg_row0 >= tier_rows) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_tiles = K_pad >> 8;
    const size_t row_stride = (size_t)n_tiles * 48u;
    const int sg_row0 = wg_row0 + sg * 16;
    const bool valid_m = (lane < M);

    __attribute__((opencl_unroll_hint(1)))
    for (int grp = 0; grp < 2; ++grp) {
        const int r_base = sg_row0 + grp * 8;
        if (r_base >= tier_rows) break;
        float8 acc = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int ti = 0; ti < n_tiles; ++ti) {
#define H2Z_K6_LO(PACK_M, LF) \
            __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 48u + (size_t)(lane * 3); \
            const uint2 r01 = vload2(0, tw); const uint r2 = tw[2]; \
            const uint w0 = rotate(r01.x, 16u), w1 = rotate(r01.y, 16u), w2 = rotate(r2, 16u); \
            const uint p0_w = h2d_shfl_prev16(w2, lane); \
            PACK_M(LF, \
                (ushort)((p0_w <<  6) | (w0 >> 26)), (ushort)((p0_w << 12) | (w0 >> 20)), \
                (ushort)(w0 >> 14),                  (ushort)(w0 >>  8), \
                (ushort)(w0 >>  2),                  (ushort)((w0 <<  4) | (w1 >> 28)), \
                (ushort)((w0 << 10) | (w1 >> 22)),   (ushort)(w1 >> 16))
#define H2Z_K6_HI(PACK_M, LF) \
            __global const uint *tw = Tier_payload + (size_t)lrow * row_stride + (size_t)ti * 48u + (size_t)(lane * 3); \
            const uint w1 = rotate(tw[1], 16u), w2 = rotate(tw[2], 16u); \
            PACK_M(LF, \
                (ushort)(w1 >> 10),                  (ushort)(w1 >>  4), \
                (ushort)((w1 <<  2) | (w2 >> 30)),   (ushort)((w1 <<  8) | (w2 >> 24)), \
                (ushort)((w1 << 14) | (w2 >> 18)),   (ushort)(w2 >> 12), \
                (ushort)(w2 >>  6),                  (ushort)(w2))
            H2Z_RUN_PASS8(r_base, acc, 0, H2Z_K6_LO)
            H2Z_RUN_PASS8(r_base, acc, 8, H2Z_K6_HI)
#undef H2Z_K6_LO
#undef H2Z_K6_HI
        }
        v4_zipf_store_xmx_m16(acc, r_base, tier_rows, tier_row_off, Inv_perm, Row_scale, Logits, M, V, lane);
    }
}
#undef H2Z_RUN_PASS8
#undef H2Z_DPAS_J
#undef H2Z_PACK8_O
#undef H2Z_PACK8_E

