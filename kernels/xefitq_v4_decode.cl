// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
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

// Same extractor against a subgroup-local SLM tile (filled by coalesced loads).
inline ushort v4_extract_u16_endbit_local(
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

// Compile-time n16 extract: end_off is a constant Bresenham prefix, so the
// Horner inner loop issues zero ka/mask arithmetic and zero subgroup shuffles.
inline ushort v4_extract_n16_const(
    __local const ushort *__restrict tw16,
    const uint lane_base_bit,
    const uint end_off,
    const uint n16
) {
    return v4_extract_u16_endbit_local(tw16, lane_base_bit + end_off, n16 << 4, n16);
}

// Coalesced subgroup fill of one n16-word tile into SLM (n16 in [24, 96]).
// Even tiles use vectorized ushort2/ushort4 loads; odd 1/16-grid tiles stay
// coalesced ushort. Zero scalar gather, zero non-uniform shuffles.
inline void v4_fill_tile_u16_slm(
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

// Exact B=16 circular state extraction from 3 contiguous u16 words + prev_u16 (K=3.0)
inline ushort v4_extract_4u16_end(const uint w_hi, const uint w_lo, const uint end_bit_64) {
    const uint start_64 = end_bit_64 - 16u;
    const uint idx = start_64 >> 4;     // 0..3
    const uint bi  = start_64 & 15u;    // 0..15
    const uint a0 = (idx == 0u) ? (w_hi >> 16)
                  : (idx == 1u) ? (w_hi & 0xFFFFu)
                  : (idx == 2u) ? (w_lo >> 16)
                  : (w_lo & 0xFFFFu);
    const uint a1 = (idx == 0u) ? (w_hi & 0xFFFFu)
                  : (idx == 1u) ? (w_lo >> 16)
                  : (w_lo & 0xFFFFu);
    return (ushort)(((a0 << 16) | a1) >> (16u - bi));
}

// Extract 16-bit state for K=5.0 from 6 uint16 words (prev_u16, u0..u4) -> 96-bit window.
inline ushort v4_extract_6u16_end(
    const uint p_hi, const uint p_mid, const uint p_lo,
    const uint start_96
) {
    const uint idx = start_96 >> 4;     // 0..4
    const uint bi  = start_96 & 15u;    // 0..15
    const uint w0 = (idx == 0u) ? (p_hi >> 16)
                  : (idx == 1u) ? (p_hi & 0xFFFFu)
                  : (idx == 2u) ? (p_mid >> 16)
                  : (idx == 3u) ? (p_mid & 0xFFFFu)
                  : (idx == 4u) ? (p_lo >> 16)
                  : (p_lo & 0xFFFFu);
    const uint w1 = (idx == 0u) ? (p_hi & 0xFFFFu)
                  : (idx == 1u) ? (p_mid >> 16)
                  : (idx == 2u) ? (p_mid & 0xFFFFu)
                  : (idx == 3u) ? (p_lo >> 16)
                  : (p_lo & 0xFFFFu);
    return (ushort)(((w0 << 16) | w1) >> (16u - bi));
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

// 2. Baseline EXL3 3INST pair -> FP16 linear y = fma(b, c, d)
inline half2 v4_pair_3inst_f16(const ushort s0, const ushort s1) {
    const uint b0 = v4_bsum_b16_6400(s0);
    const uint b1 = v4_bsum_b16_6400(s1);
    const half2 c_h = (half2)(as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_C_H_BITS));
    const half2 d_h = (half2)(as_half((ushort)EXL3_D_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    return fma(as_half2(v4_pack_u16_pair(b0, b1)), c_h, d_h);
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

// ---------------------------------------------------------------------------
// Coalesced Tile Load + Shuffle Helpers (K = 4.0 & K = 2.0)
// ---------------------------------------------------------------------------
#ifdef XEFITQ_PORTABLE_CPU
#define V4_READ_TILE_K4(tw, lane, w0, w1) \
    const uint w0 = v4_load_word_be16((tw)[(lane)]); \
    const uint w1 = v4_load_word_be16((tw)[(lane) + 16]);
#define V4_READ_TILE_K2(tw, lane, w0) \
    const uint w0 = v4_load_word_be16((tw)[(lane)]);
#else
#define V4_READ_TILE_K4(tw, lane, w0, w1) \
    const uint2 _v4_blk2_##w0 = intel_sub_group_block_read2((__global const uint *)(tw)); \
    const uint w0 = v4_load_word_be16(_v4_blk2_##w0.x); \
    const uint w1 = v4_load_word_be16(_v4_blk2_##w0.y);
#define V4_READ_TILE_K2(tw, lane, w0) \
    const uint w0 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tw)));
#endif

// Dot one 256-weight K=4.0 tile using Horner cubic_warp(0.02), coalesced block_read2 + shuffle_up
inline float v4_dot_tile_k4_horner(
    __global const uint *__restrict tw,
    __global const half *__restrict xp,
    const int lane
) {
    V4_READ_TILE_K4(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w1, 15u), lane);
    const uint prev1 = v4_shfl_prev_u32(w1, sub_group_broadcast(w0, 15u), lane);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint r0 = (uint)(28 - i * 8);
        const uint r1 = r0 - 4u;
        const half2 wp0 = v4_pair_cubic02_f16(
            v4_extract_k4_b16(w0, prev0, r0),
            v4_extract_k4_b16(w0, prev0, r1));
        const float2 x0 = vload_half2(lane * 4 + i, xp);
        acc = fma((float)wp0.x, x0.x, acc);
        acc = fma((float)wp0.y, x0.y, acc);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint r0 = (uint)(28 - i * 8);
        const uint r1 = r0 - 4u;
        const half2 wp1 = v4_pair_cubic02_f16(
            v4_extract_k4_b16(w1, prev1, r0),
            v4_extract_k4_b16(w1, prev1, r1));
        const float2 x1 = vload_half2(64 + lane * 4 + i, xp);
        acc = fma((float)wp1.x, x1.x, acc);
        acc = fma((float)wp1.y, x1.y, acc);
    }
    return acc;
}

// Dot one 256-weight K=2.0 tile (16 u32 = 64 B = 1 cache line) using Horner cubic_warp(0.02)
inline float v4_dot_tile_k2_horner(
    __global const uint *__restrict tw,
    __global const half *__restrict xp,
    const int lane
) {
    V4_READ_TILE_K2(tw, lane, w0);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w0, 15u), lane);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint r0 = (uint)(30 - i * 4);
        const uint r1 = r0 - 2u;
        const half2 wp = v4_pair_cubic02_f16(
            v4_extract_k2_b16(w0, prev0, r0),
            v4_extract_k2_b16(w0, prev0, r1));
        const float2 xv = vload_half2(lane * 8 + i, xp);
        acc = fma((float)wp.x, xv.x, acc);
        acc = fma((float)wp.y, xv.y, acc);
    }
    return acc;
}

// Dot one 256-weight K=3.0 tile (48 u16 = 96 B, coalesced 3-word register load + shuffle)
inline float v4_dot_tile_k3_horner(
    __global const ushort *__restrict tw16,
    __global const half *__restrict xp,
    const int lane
) {
    const uint u0 = (uint)tw16[lane * 3 + 0];
    const uint u1 = (uint)tw16[lane * 3 + 1];
    const uint u2 = (uint)tw16[lane * 3 + 2];
    const uint prev_u = v4_shfl_prev_u16(u2, sub_group_broadcast(u2, 15u), lane);
    const uint w_hi = (prev_u << 16) | u0;
    const uint w_lo = (u1 << 16) | u2;
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint e0 = (uint)(16 + (i * 2 + 1) * 3);
        const uint e1 = e0 + 3u;
        const half2 wp = v4_pair_cubic02_f16(
            v4_extract_4u16_end(w_hi, w_lo, e0),
            v4_extract_4u16_end(w_hi, w_lo, e1));
        const float2 xv = vload_half2(lane * 8 + i, xp);
        acc = fma((float)wp.x, xv.x, acc);
        acc = fma((float)wp.y, xv.y, acc);
    }
    return acc;
}

// Dot one 256-weight K=5.0 tile (80 u16 = 160 B, 5 u16/lane + shuffle_up, 0 dup global loads)
inline float v4_dot_tile_k5_horner(
    __global const ushort *__restrict tw16,
    __global const half *__restrict xp,
    const int lane
) {
    const uint u0 = (uint)tw16[lane * 5 + 0];
    const uint u1 = (uint)tw16[lane * 5 + 1];
    const uint u2 = (uint)tw16[lane * 5 + 2];
    const uint u3 = (uint)tw16[lane * 5 + 3];
    const uint u4 = (uint)tw16[lane * 5 + 4];
    const uint prev_u = v4_shfl_prev_u16(u4, sub_group_broadcast(u4, 15u), lane);
    const uint p_hi  = (prev_u << 16) | u0;
    const uint p_mid = (u1 << 16) | u2;
    const uint p_lo  = (u3 << 16) | u4;
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint st0 = (uint)((i * 2 + 1) * 5);
        const uint st1 = st0 + 5u;
        const half2 wp = v4_pair_cubic02_f16(
            v4_extract_6u16_end(p_hi, p_mid, p_lo, st0),
            v4_extract_6u16_end(p_hi, p_mid, p_lo, st1));
        const float2 xv = vload_half2(lane * 8 + i, xp);
        acc = fma((float)wp.x, xv.x, acc);
        acc = fma((float)wp.y, xv.y, acc);
    }
    return acc;
}

// Generic all-rung dot (K in [1.5, 6.0] incl. 1/2, 1/8, 1/16 Bresenham fractional grids)
// Coalesced subgroup loads -> SLM tile cache, then SLM bit extract (0 scalar global gathers).
inline float v4_dot_tile_generic_horner(
    __global const ushort *__restrict tw16,
    __global const half *__restrict xp,
    const int ka,
    const uint frac_mask16,
    const uint total_u16,
    const int lane,
    __local ushort *__restrict slm_tw
) {
    v4_fill_tile_u16_slm(tw16, slm_tw, total_u16, lane);
    const uint total_bits = total_u16 << 4;
    const uint cycle_bits = (uint)ka * 16u + (uint)popcount(frac_mask16);
    const uint base_cyc = (uint)lane * cycle_bits;
    float acc = 0.0f;
    uint bit_off = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint rem0 = (uint)(i * 2);
        const uint rem1 = rem0 + 1u;
        bit_off += (uint)ka + ((frac_mask16 >> rem0) & 1u);
        const uint end0 = base_cyc + bit_off;
        bit_off += (uint)ka + ((frac_mask16 >> rem1) & 1u);
        const uint end1 = base_cyc + bit_off;
        const half2 wp = v4_pair_cubic02_f16(
            v4_extract_u16_endbit_local(slm_tw, end0, total_bits, total_u16),
            v4_extract_u16_endbit_local(slm_tw, end1, total_bits, total_u16));
        const float2 xv = vload_half2(lane * 8 + i, xp);
        acc = fma((float)wp.x, xv.x, acc);
        acc = fma((float)wp.y, xv.y, acc);
    }
    return acc;
}

#define V4_N16_PAIR(SLM, XP, LANE, BASE, N16, EA, EB, I, ACC) \
    do { \
        const half2 _wp = v4_pair_cubic02_f16( \
            v4_extract_n16_const((SLM), (BASE), (uint)(EA), (uint)(N16)), \
            v4_extract_n16_const((SLM), (BASE), (uint)(EB), (uint)(N16))); \
        const float2 _xv = vload_half2((LANE) * 8 + (I), (XP)); \
        (ACC) = fma((float)_wp.x, _xv.x, (ACC)); \
        (ACC) = fma((float)_wp.y, _xv.y, (ACC)); \
    } while (0)

// Specialized compile-time Horner for one 1/8-bpw n16 rung. End offsets are
// constant Bresenham prefixes; the inner loop has zero ka/mask math and zero
// non-uniform shuffles.
#define V4_DEFINE_N16_DOT(FNAME, N16, E0, E1, E2, E3, E4, E5, E6, E7, E8, E9, E10, E11, E12, E13, E14, E15) \
inline float FNAME( \
    __global const ushort *__restrict tw16, \
    __global const half *__restrict xp, \
    const int lane, \
    __local ushort *__restrict slm_tw \
) { \
    v4_fill_tile_u16_slm(tw16, slm_tw, (uint)(N16), lane); \
    const uint base = (uint)lane * (uint)(N16); \
    float acc = 0.0f; \
    V4_N16_PAIR(slm_tw, xp, lane, base, N16, E0,  E1,  0, acc); \
    V4_N16_PAIR(slm_tw, xp, lane, base, N16, E2,  E3,  1, acc); \
    V4_N16_PAIR(slm_tw, xp, lane, base, N16, E4,  E5,  2, acc); \
    V4_N16_PAIR(slm_tw, xp, lane, base, N16, E6,  E7,  3, acc); \
    V4_N16_PAIR(slm_tw, xp, lane, base, N16, E8,  E9,  4, acc); \
    V4_N16_PAIR(slm_tw, xp, lane, base, N16, E10, E11, 5, acc); \
    V4_N16_PAIR(slm_tw, xp, lane, base, N16, E12, E13, 6, acc); \
    V4_N16_PAIR(slm_tw, xp, lane, base, N16, E14, E15, 7, acc); \
    return acc; \
}

V4_DEFINE_N16_DOT(v4_dot_tile_n16_24, 24,  1,  3,  4,  6,  7,  9, 10, 12, 13, 15, 16, 18, 19, 21, 22, 24)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_26, 26,  1,  3,  4,  6,  8,  9, 11, 13, 14, 16, 17, 19, 21, 22, 24, 26)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_28, 28,  1,  3,  5,  7,  8, 10, 12, 14, 15, 17, 19, 21, 22, 24, 26, 28)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_30, 30,  1,  3,  5,  7,  9, 11, 13, 15, 16, 18, 20, 22, 24, 26, 28, 30)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_34, 34,  2,  4,  6,  8, 10, 12, 14, 17, 19, 21, 23, 25, 27, 29, 31, 34)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_36, 36,  2,  4,  6,  9, 11, 13, 15, 18, 20, 22, 24, 27, 29, 31, 33, 36)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_38, 38,  2,  4,  7,  9, 11, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 38)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_40, 40,  2,  5,  7, 10, 12, 15, 17, 20, 22, 25, 27, 30, 32, 35, 37, 40)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_42, 42,  2,  5,  7, 10, 13, 15, 18, 21, 23, 26, 28, 31, 34, 36, 39, 42)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_44, 44,  2,  5,  8, 11, 13, 16, 19, 22, 24, 27, 30, 33, 35, 38, 41, 44)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_46, 46,  2,  5,  8, 11, 14, 17, 20, 23, 25, 28, 31, 34, 37, 40, 43, 46)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_50, 50,  3,  6,  9, 12, 15, 18, 21, 25, 28, 31, 34, 37, 40, 43, 46, 50)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_52, 52,  3,  6,  9, 13, 16, 19, 22, 26, 29, 32, 35, 39, 42, 45, 48, 52)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_54, 54,  3,  6, 10, 13, 16, 20, 23, 27, 30, 33, 37, 40, 43, 47, 50, 54)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_56, 56,  3,  7, 10, 14, 17, 21, 24, 28, 31, 35, 38, 42, 45, 49, 52, 56)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_58, 58,  3,  7, 10, 14, 18, 21, 25, 29, 32, 36, 39, 43, 47, 50, 54, 58)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_60, 60,  3,  7, 11, 15, 18, 22, 26, 30, 33, 37, 41, 45, 48, 52, 56, 60)
V4_DEFINE_N16_DOT(v4_dot_tile_n16_62, 62,  3,  7, 11, 15, 19, 23, 27, 31, 34, 38, 42, 46, 50, 54, 58, 62)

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
    V4_READ_TILE_K4(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w1, 15u), lane);
    const uint prev1 = v4_shfl_prev_u32(w1, sub_group_broadcast(w0, 15u), lane);
    float acc = 0.0f;
    float asum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint r0 = (uint)(28 - i * 8);
        const uint r1 = r0 - 4u;
        const half2 b0 = v4_pair_raw1024_h2(v4_extract_k4_b16(w0, prev0, r0), v4_extract_k4_b16(w0, prev0, r1));
        const float2 x0 = vload_half2(lane * 4 + i, x_in);
        acc = fma((float)b0.x, x0.x, acc); asum += x0.x;
        acc = fma((float)b0.y, x0.y, acc); asum += x0.y;
        const half2 b1 = v4_pair_raw1024_h2(v4_extract_k4_b16(w1, prev1, r0), v4_extract_k4_b16(w1, prev1, r1));
        const float2 x1 = vload_half2(64 + lane * 4 + i, x_in);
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
    const float acc = v4_dot_tile_k4_horner(trel + (size_t)tile * 32u, x_in, lane);
    y_out[tile] = sub_group_reduce_add(acc);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void xefitq_v4_audit_0x3600_i8_k4(
    __global const uint *__restrict trel,
    __global int *__restrict b_strip_i8
) {
    const int tile = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    __global const uint *tw = trel + (size_t)tile * 32u;
    V4_READ_TILE_K4(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w1, 15u), lane);
    const uint prev1 = v4_shfl_prev_u32(w1, sub_group_broadcast(w0, 15u), lane);
    const int q0 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w0, prev0, 28u), v4_extract_k4_b16(w0, prev0, 24u),
        v4_extract_k4_b16(w0, prev0, 20u), v4_extract_k4_b16(w0, prev0, 16u));
    const int q1 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w0, prev0, 12u), v4_extract_k4_b16(w0, prev0, 8u),
        v4_extract_k4_b16(w0, prev0, 4u),  v4_extract_k4_b16(w0, prev0, 0u));
    const int q2 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w1, prev1, 28u), v4_extract_k4_b16(w1, prev1, 24u),
        v4_extract_k4_b16(w1, prev1, 20u), v4_extract_k4_b16(w1, prev1, 16u));
    const int q3 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w1, prev1, 12u), v4_extract_k4_b16(w1, prev1, 8u),
        v4_extract_k4_b16(w1, prev1, 4u),  v4_extract_k4_b16(w1, prev1, 0u));
    __global int *dst = b_strip_i8 + (size_t)tile * 64u;
    dst[lane * 2 + 0]      = q0;
    dst[lane * 2 + 1]      = q1;
    dst[32 + lane * 2 + 0] = q2;
    dst[32 + lane * 2 + 1] = q3;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void xefitq_v4_audit_0x3600_i8_b18_k4(
    __global const uint *__restrict trel,
    __global int *__restrict b_strip_i8
) {
    const int tile = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    __global const uint *tw = trel + (size_t)tile * 32u;
    V4_READ_TILE_K4(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w1, 15u), lane);
    const uint prev1 = v4_shfl_prev_u32(w1, sub_group_broadcast(w0, 15u), lane);
    const int q0 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w0, prev0, 28u), v4_extract_k4_b18(w0, prev0, 24u),
        v4_extract_k4_b18(w0, prev0, 20u), v4_extract_k4_b18(w0, prev0, 16u));
    const int q1 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w0, prev0, 12u), v4_extract_k4_b18(w0, prev0, 8u),
        v4_extract_k4_b18(w0, prev0, 4u),  v4_extract_k4_b18(w0, prev0, 0u));
    const int q2 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w1, prev1, 28u), v4_extract_k4_b18(w1, prev1, 24u),
        v4_extract_k4_b18(w1, prev1, 20u), v4_extract_k4_b18(w1, prev1, 16u));
    const int q3 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w1, prev1, 12u), v4_extract_k4_b18(w1, prev1, 8u),
        v4_extract_k4_b18(w1, prev1, 4u),  v4_extract_k4_b18(w1, prev1, 0u));
    __global int *dst = b_strip_i8 + (size_t)tile * 64u;
    dst[lane * 2 + 0]      = q0;
    dst[lane * 2 + 1]      = q1;
    dst[32 + lane * 2 + 0] = q2;
    dst[32 + lane * 2 + 1] = q3;
}
#endif // XEFITQ_INCLUDE_AUDIT

// ===========================================================================
// (A) M=1 Wave-Filling Dual-K-Slice Decode (Local=256, 16 SGs, 2 K-slices/SG)
//     Each SG owns 1 output row & accumulates 2 K-slices in separate FP32 accs.
//     h_mode: 0 = identity, 1 = H_16 (scale 0.25), 2 = H_128 = H_8 x H_16
// ===========================================================================

#define V4_DUAL_KSLICE_EPILOGUE_16(DOT_W, N0, SG, LANE, SVH, OUT_BF16, H_MODE, SLM16) \
    if ((H_MODE) == 0) { \
        if ((LANE) == 0) { \
            const int _row = (N0) + (SG); \
            (OUT_BF16)[_row] = v4_f32_to_bf16_rne((DOT_W) * (float)(SVH)[_row]); \
        } \
    } else { \
        if ((LANE) == 0) (SLM16)[(SG)] = (DOT_W); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if ((SG) == 0) { \
            const float _hv = v4_fwht16_lane((SLM16)[(LANE)], (LANE)) * V4_INV_SQRT16; \
            const int _row = (N0) + (LANE); \
            (OUT_BF16)[_row] = v4_f32_to_bf16_rne(_hv * (float)(SVH)[_row]); \
        } \
    }

#define V4_M1_STORE_DOT_OR_H16(DOT_W, N0, SG, LANE, SVH, OUT_BF16, H_MODE, SLM16, DOTS) \
    if ((H_MODE) == 2) { \
        if ((LANE) == 0) (DOTS)[(N0) + (SG)] = (DOT_W); \
    } else { \
        V4_DUAL_KSLICE_EPILOGUE_16((DOT_W), (N0), (SG), (LANE), (SVH), (OUT_BF16), (H_MODE), (SLM16)); \
    }

// (1) Specialized K=4.0 (32 u32/tile, coalesced block_read2 + shuffle_up, 0 SLM LUT)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_dec_m1_dual_kslice_k4(
    __global const uint *__restrict W_trel, // [N, K/256, 32] uint32
    __global const half *__restrict x_h16,  // [K]
    __global const half *__restrict Svh,    // [N]
    __global ushort *__restrict Out_bf16,   // [N]
    __global float *__restrict DotScratch,  // [N] FP32 dots when h_mode==2
    const int N,
    const int K,
    const int h_mode                        // 0 = none, 1 = H_16, 2 = H_128 (uniform)
) {
    __local float slm_row[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    const int row  = n0 + sg;
    if (n0 >= N) return;

    const int n_tiles = K >> 8;
    __global const uint *wrow = W_trel + (size_t)row * (size_t)n_tiles * 32u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int t = 0;
    for (; t + 1 < n_tiles; t += 2) {
        acc0 += v4_dot_tile_k4_horner(wrow + (size_t)(t + 0) * 32u, x_h16 + (size_t)(t + 0) * 256u, lane);
        acc1 += v4_dot_tile_k4_horner(wrow + (size_t)(t + 1) * 32u, x_h16 + (size_t)(t + 1) * 256u, lane);
    }
    if (t < n_tiles) {
        acc0 += v4_dot_tile_k4_horner(wrow + (size_t)t * 32u, x_h16 + (size_t)t * 256u, lane);
    }
    const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
    V4_M1_STORE_DOT_OR_H16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_row, DotScratch);
}

// (2) Generic all-rung (1/8 & 1/16 bpw Bresenham mask16, n16 in [24, 96]) w/ H_16 & H_128
//     16-row work-groups for every h_mode. H_128 writes FP32 dots; host launches the epilogue.
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_dec_m1_dual_kslice(
    __global const ushort *__restrict W_trel, // [N, K/256, total_u16] uint16
    __global const half *__restrict x_h16,    // [K]
    __global const half *__restrict Svh,      // [N]
    __global ushort *__restrict Out_bf16,     // [N]
    __global float *__restrict DotScratch,    // [N] FP32 dots when h_mode==2
    const int N,
    const int K,
    const int ka,                             // floor(b_rung) in {1..6}
    const uint frac_mask16,                   // 16-bit Bresenham step mask
    const uint total_u16,                     // n16 = 16*ka + popcount(frac_mask16)
    const int h_mode                          // 0 = none, 1 = H_16, 2 = H_128 (uniform)
) {
    __local float slm_row[16];
    __local ushort slm_tile[16][96];          // per-SG coalesced tile cache (n16 <= 96)
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_tiles = K >> 8;
    const int n0 = (int)get_group_id(0) * 16;
    if (n0 >= N) return;
    const int row = n0 + sg;
    __global const ushort *wrow = W_trel + (size_t)row * (size_t)n_tiles * (size_t)total_u16;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int t = 0;
    for (; t + 1 < n_tiles; t += 2) {
        acc0 += v4_dot_tile_generic_horner(wrow + (size_t)(t + 0) * total_u16, x_h16 + (size_t)(t + 0) * 256u, ka, frac_mask16, total_u16, lane, slm_tile[sg]);
        acc1 += v4_dot_tile_generic_horner(wrow + (size_t)(t + 1) * total_u16, x_h16 + (size_t)(t + 1) * 256u, ka, frac_mask16, total_u16, lane, slm_tile[sg]);
    }
    if (t < n_tiles) {
        acc0 += v4_dot_tile_generic_horner(wrow + (size_t)t * total_u16, x_h16 + (size_t)t * 256u, ka, frac_mask16, total_u16, lane, slm_tile[sg]);
    }
    const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
    V4_M1_STORE_DOT_OR_H16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_row, DotScratch);
}

// (2b) H_128 epilogue: H_16 within each 16-row block, then H_8 across 8 blocks, then Svh.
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

// (3) Specialized K=2.0 (16 u32/tile = 64 B = 1 cache line), Dual-K-Slice
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_dec_m1_dual_kslice_k2(
    __global const uint *__restrict W_trel,
    __global const half *__restrict x_h16,
    __global const half *__restrict Svh,
    __global ushort *__restrict Out_bf16,
    __global float *__restrict DotScratch,
    const int N, const int K, const int h_mode
) {
    __local float slm_row[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    if (n0 >= N) return;
    const int n_tiles = K >> 8;
    __global const uint *wrow = W_trel + (size_t)(n0 + sg) * (size_t)n_tiles * 16u;
    float acc0 = 0.0f, acc1 = 0.0f;
    int t = 0;
    for (; t + 1 < n_tiles; t += 2) {
        acc0 += v4_dot_tile_k2_horner(wrow + (size_t)(t + 0) * 16u, x_h16 + (size_t)(t + 0) * 256u, lane);
        acc1 += v4_dot_tile_k2_horner(wrow + (size_t)(t + 1) * 16u, x_h16 + (size_t)(t + 1) * 256u, lane);
    }
    if (t < n_tiles) acc0 += v4_dot_tile_k2_horner(wrow + (size_t)t * 16u, x_h16 + (size_t)t * 256u, lane);
    const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
    V4_M1_STORE_DOT_OR_H16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_row, DotScratch);
}

// (4) Specialized K=3.0 (48 u16/tile = 96 B, 3 u16/lane + shuffle_up), Dual-K-Slice
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_dec_m1_dual_kslice_k3(
    __global const ushort *__restrict W_trel,
    __global const half *__restrict x_h16,
    __global const half *__restrict Svh,
    __global ushort *__restrict Out_bf16,
    __global float *__restrict DotScratch,
    const int N, const int K, const int h_mode
) {
    __local float slm_row[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    if (n0 >= N) return;
    const int n_tiles = K >> 8;
    __global const ushort *wrow = W_trel + (size_t)(n0 + sg) * (size_t)n_tiles * 48u;
    float acc0 = 0.0f, acc1 = 0.0f;
    int t = 0;
    for (; t + 1 < n_tiles; t += 2) {
        acc0 += v4_dot_tile_k3_horner(wrow + (size_t)(t + 0) * 48u, x_h16 + (size_t)(t + 0) * 256u, lane);
        acc1 += v4_dot_tile_k3_horner(wrow + (size_t)(t + 1) * 48u, x_h16 + (size_t)(t + 1) * 256u, lane);
    }
    if (t < n_tiles) acc0 += v4_dot_tile_k3_horner(wrow + (size_t)t * 48u, x_h16 + (size_t)t * 256u, lane);
    const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
    V4_M1_STORE_DOT_OR_H16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_row, DotScratch);
}

// (5) Specialized K=5.0 (80 u16/tile = 160 B, 5 u16/lane + shuffle_up), Dual-K-Slice
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_dec_m1_dual_kslice_k5(
    __global const ushort *__restrict W_trel,
    __global const half *__restrict x_h16,
    __global const half *__restrict Svh,
    __global ushort *__restrict Out_bf16,
    __global float *__restrict DotScratch,
    const int N, const int K, const int h_mode
) {
    __local float slm_row[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    if (n0 >= N) return;
    const int n_tiles = K >> 8;
    __global const ushort *wrow = W_trel + (size_t)(n0 + sg) * (size_t)n_tiles * 80u;
    float acc0 = 0.0f, acc1 = 0.0f;
    int t = 0;
    for (; t + 1 < n_tiles; t += 2) {
        acc0 += v4_dot_tile_k5_horner(wrow + (size_t)(t + 0) * 80u, x_h16 + (size_t)(t + 0) * 256u, lane);
        acc1 += v4_dot_tile_k5_horner(wrow + (size_t)(t + 1) * 80u, x_h16 + (size_t)(t + 1) * 256u, lane);
    }
    if (t < n_tiles) acc0 += v4_dot_tile_k5_horner(wrow + (size_t)t * 80u, x_h16 + (size_t)t * 256u, lane);
    const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
    V4_M1_STORE_DOT_OR_H16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_row, DotScratch);
}

#define V4_DEFINE_M1_N16_KERNEL(KNAME, N16, DOTFN) \
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1))) \
__kernel void KNAME( \
    __global const ushort *__restrict W_trel, \
    __global const half *__restrict x_h16, \
    __global const half *__restrict Svh, \
    __global ushort *__restrict Out_bf16, \
    __global float *__restrict DotScratch, \
    const int N, const int K, const int h_mode \
) { \
    __local float slm_row[16]; \
    __local ushort slm_tile[16][96]; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int n0   = (int)get_group_id(0) * 16; \
    if (n0 >= N) return; \
    const int n_tiles = K >> 8; \
    __global const ushort *wrow = W_trel + (size_t)(n0 + sg) * (size_t)n_tiles * (size_t)(N16); \
    float acc0 = 0.0f, acc1 = 0.0f; \
    int t = 0; \
    for (; t + 1 < n_tiles; t += 2) { \
        acc0 += DOTFN(wrow + (size_t)(t + 0) * (size_t)(N16), x_h16 + (size_t)(t + 0) * 256u, lane, slm_tile[sg]); \
        acc1 += DOTFN(wrow + (size_t)(t + 1) * (size_t)(N16), x_h16 + (size_t)(t + 1) * 256u, lane, slm_tile[sg]); \
    } \
    if (t < n_tiles) acc0 += DOTFN(wrow + (size_t)t * (size_t)(N16), x_h16 + (size_t)t * 256u, lane, slm_tile[sg]); \
    const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1); \
    V4_M1_STORE_DOT_OR_H16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_row, DotScratch); \
}

// (5b) Specialized 1/8-bpw compile-time Horner rungs (h_mode in {0,1,2}).
// Integer k2/k3/k4/k5 keep their coalesced register + shuffle_up paths.
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k1p5,   24, v4_dot_tile_n16_24)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k1p625, 26, v4_dot_tile_n16_26)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k1p75,  28, v4_dot_tile_n16_28)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k1p875, 30, v4_dot_tile_n16_30)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k2p125, 34, v4_dot_tile_n16_34)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k2p25,  36, v4_dot_tile_n16_36)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k2p375, 38, v4_dot_tile_n16_38)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k2p5,   40, v4_dot_tile_n16_40)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k2p625, 42, v4_dot_tile_n16_42)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k2p75,  44, v4_dot_tile_n16_44)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k2p875, 46, v4_dot_tile_n16_46)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k3p125, 50, v4_dot_tile_n16_50)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k3p25,  52, v4_dot_tile_n16_52)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k3p375, 54, v4_dot_tile_n16_54)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k3p5,   56, v4_dot_tile_n16_56)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k3p625, 58, v4_dot_tile_n16_58)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k3p75,  60, v4_dot_tile_n16_60)
V4_DEFINE_M1_N16_KERNEL(xefitq_v4_dec_m1_dual_kslice_k3p875, 62, v4_dot_tile_n16_62)

// ===========================================================================
// (6) M=1 Fused W_gate + W_up + SiLU(gate)*up (1 launch, 0 intermediate DRAM)
//     Grid: (N / 16 * 256, 1, 1), Local: (256, 1, 1)
// ===========================================================================
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_pair_dec_gateup_silu(
    __global const uint *__restrict W_gate,  // [N, K/256, 32] uint32 (K=4.0 fast path)
    __global const uint *__restrict W_up,    // [N, K/256, 32] uint32 (K=4.0 fast path)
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
    __local float slm_g[16];
    __local float slm_u[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tid  = (int)get_local_id(0);
    const int n0   = (int)get_group_id(0) * 16;
    if (n0 >= N) return;
    const int row     = n0 + sg;
    const int n_tiles = K >> 8;
    __global const uint *wg = W_gate + (size_t)row * (size_t)n_tiles * 32u;
    __global const uint *wu = W_up   + (size_t)row * (size_t)n_tiles * 32u;

    float g_acc0 = 0.0f, g_acc1 = 0.0f;
    float u_acc0 = 0.0f, u_acc1 = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        const int x_idx = t * 256 + tid;
        float xv = (float)x_raw[x_idx];
        if (apply_in_h16) {
            if (suh != 0) xv *= (float)suh[x_idx];
            xv = v4_fwht16_lane(xv, lane) * V4_INV_SQRT16;
        }
        slm_x[tid] = (half)xv;
        barrier(CLK_LOCAL_MEM_FENCE);

        __global const uint *twg = wg + (size_t)t * 32u;
        __global const uint *twu = wu + (size_t)t * 32u;
        V4_READ_TILE_K4(twg, lane, gw0, gw1);
        const uint gprev0 = v4_shfl_prev_u32(gw0, sub_group_broadcast(gw1, 15u), lane);
        const uint gprev1 = v4_shfl_prev_u32(gw1, sub_group_broadcast(gw0, 15u), lane);
        V4_READ_TILE_K4(twu, lane, uw0, uw1);
        const uint uprev0 = v4_shfl_prev_u32(uw0, sub_group_broadcast(uw1, 15u), lane);
        const uint uprev1 = v4_shfl_prev_u32(uw1, sub_group_broadcast(uw0, 15u), lane);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r0 = (uint)(28 - i * 8);
            const uint r1 = r0 - 4u;
            const int o0 = lane * 8 + i * 2;
            const int o1 = 128 + lane * 8 + i * 2;
            const float x0a = (float)slm_x[o0 + 0], x0b = (float)slm_x[o0 + 1];
            const float x1a = (float)slm_x[o1 + 0], x1b = (float)slm_x[o1 + 1];

            const half2 gp0 = v4_pair_cubic02_f16(v4_extract_k4_b16(gw0, gprev0, r0), v4_extract_k4_b16(gw0, gprev0, r1));
            const half2 up0 = v4_pair_cubic02_f16(v4_extract_k4_b16(uw0, uprev0, r0), v4_extract_k4_b16(uw0, uprev0, r1));
            g_acc0 = fma((float)gp0.x, x0a, g_acc0); g_acc0 = fma((float)gp0.y, x0b, g_acc0);
            u_acc0 = fma((float)up0.x, x0a, u_acc0); u_acc0 = fma((float)up0.y, x0b, u_acc0);

            const half2 gp1 = v4_pair_cubic02_f16(v4_extract_k4_b16(gw1, gprev1, r0), v4_extract_k4_b16(gw1, gprev1, r1));
            const half2 up1 = v4_pair_cubic02_f16(v4_extract_k4_b16(uw1, uprev1, r0), v4_extract_k4_b16(uw1, uprev1, r1));
            g_acc1 = fma((float)gp1.x, x1a, g_acc1); g_acc1 = fma((float)gp1.y, x1b, g_acc1);
            u_acc1 = fma((float)up1.x, x1a, u_acc1); u_acc1 = fma((float)up1.y, x1b, u_acc1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float g_dot = sub_group_reduce_add(g_acc0) + sub_group_reduce_add(g_acc1);
    const float u_dot = sub_group_reduce_add(u_acc0) + sub_group_reduce_add(u_acc1);
    if (apply_out_h16) {
        if (lane == 0) { slm_g[sg] = g_dot; slm_u[sg] = u_dot; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float gv = v4_fwht16_lane(slm_g[lane], lane) * V4_INV_SQRT16 * (float)Svh_g[n0 + lane];
            const float uv = v4_fwht16_lane(slm_u[lane], lane) * V4_INV_SQRT16 * (float)Svh_u[n0 + lane];
            Out_bf16[n0 + lane] = v4_f32_to_bf16_rne(v4_silu_f32(gv) * uv);
        }
    } else if (lane == 0) {
        const float gv = g_dot * (float)Svh_g[row];
        const float uv = u_dot * (float)Svh_u[row];
        Out_bf16[row] = v4_f32_to_bf16_rne(v4_silu_f32(gv) * uv);
    }
}

// ===========================================================================
// (7) M=1 Fused Triple Q+K+V Decode (1 launch instead of 3, shared x + H_16)
//     Grid: (N_q / 16 * 256, 1, 1), Local: (256, 1, 1)
// ===========================================================================
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void xefitq_v4_triple_dec_qkv(
    __global const uint *__restrict W_q,     // [N_q,  K/256, 32]
    __global const uint *__restrict W_k,     // [N_kv, K/256, 32]
    __global const uint *__restrict W_v,     // [N_kv, K/256, 32]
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
    __local float slm_q[16];
    __local float slm_k[16];
    __local float slm_v[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tid  = (int)get_local_id(0);
    const int n0   = (int)get_group_id(0) * 16;
    if (n0 >= N_q) return;
    const int row     = n0 + sg;
    const int do_kv   = (n0 < N_kv);         // uniform across entire WG
    const int n_tiles = K >> 8;

    __global const uint *wq = W_q + (size_t)row * (size_t)n_tiles * 32u;
    __global const uint *wk = W_k + (size_t)(do_kv ? row : 0) * (size_t)n_tiles * 32u;
    __global const uint *wv = W_v + (size_t)(do_kv ? row : 0) * (size_t)n_tiles * 32u;

    float q_acc0 = 0.0f, q_acc1 = 0.0f;
    float k_acc0 = 0.0f, k_acc1 = 0.0f;
    float v_acc0 = 0.0f, v_acc1 = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        const int x_idx = t * 256 + tid;
        float xv = (float)x_raw[x_idx];
        if (apply_in_h16) {
            if (suh != 0) xv *= (float)suh[x_idx];
            xv = v4_fwht16_lane(xv, lane) * V4_INV_SQRT16;
        }
        slm_x[tid] = (half)xv;
        barrier(CLK_LOCAL_MEM_FENCE);

        __global const uint *twq = wq + (size_t)t * 32u;
        V4_READ_TILE_K4(twq, lane, qw0, qw1);
        const uint qprev0 = v4_shfl_prev_u32(qw0, sub_group_broadcast(qw1, 15u), lane);
        const uint qprev1 = v4_shfl_prev_u32(qw1, sub_group_broadcast(qw0, 15u), lane);

        uint kw0 = 0u, kw1 = 0u, kprev0 = 0u, kprev1 = 0u;
        uint vw0 = 0u, vw1 = 0u, vprev0 = 0u, vprev1 = 0u;
        if (do_kv) {
            __global const uint *twk = wk + (size_t)t * 32u;
            __global const uint *twv = wv + (size_t)t * 32u;
            V4_READ_TILE_K4(twk, lane, _kw0, _kw1);
            kw0 = _kw0; kw1 = _kw1;
            kprev0 = v4_shfl_prev_u32(kw0, sub_group_broadcast(kw1, 15u), lane);
            kprev1 = v4_shfl_prev_u32(kw1, sub_group_broadcast(kw0, 15u), lane);
            V4_READ_TILE_K4(twv, lane, _vw0, _vw1);
            vw0 = _vw0; vw1 = _vw1;
            vprev0 = v4_shfl_prev_u32(vw0, sub_group_broadcast(vw1, 15u), lane);
            vprev1 = v4_shfl_prev_u32(vw1, sub_group_broadcast(vw0, 15u), lane);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r0 = (uint)(28 - i * 8);
            const uint r1 = r0 - 4u;
            const int o0 = lane * 8 + i * 2;
            const int o1 = 128 + lane * 8 + i * 2;
            const float x0a = (float)slm_x[o0 + 0], x0b = (float)slm_x[o0 + 1];
            const float x1a = (float)slm_x[o1 + 0], x1b = (float)slm_x[o1 + 1];

            const half2 qp0 = v4_pair_cubic02_f16(v4_extract_k4_b16(qw0, qprev0, r0), v4_extract_k4_b16(qw0, qprev0, r1));
            const half2 qp1 = v4_pair_cubic02_f16(v4_extract_k4_b16(qw1, qprev1, r0), v4_extract_k4_b16(qw1, qprev1, r1));
            q_acc0 = fma((float)qp0.x, x0a, q_acc0); q_acc0 = fma((float)qp0.y, x0b, q_acc0);
            q_acc1 = fma((float)qp1.x, x1a, q_acc1); q_acc1 = fma((float)qp1.y, x1b, q_acc1);

            if (do_kv) {
                const half2 kp0 = v4_pair_cubic02_f16(v4_extract_k4_b16(kw0, kprev0, r0), v4_extract_k4_b16(kw0, kprev0, r1));
                const half2 kp1 = v4_pair_cubic02_f16(v4_extract_k4_b16(kw1, kprev1, r0), v4_extract_k4_b16(kw1, kprev1, r1));
                k_acc0 = fma((float)kp0.x, x0a, k_acc0); k_acc0 = fma((float)kp0.y, x0b, k_acc0);
                k_acc1 = fma((float)kp1.x, x1a, k_acc1); k_acc1 = fma((float)kp1.y, x1b, k_acc1);
                const half2 vp0 = v4_pair_cubic02_f16(v4_extract_k4_b16(vw0, vprev0, r0), v4_extract_k4_b16(vw0, vprev0, r1));
                const half2 vp1 = v4_pair_cubic02_f16(v4_extract_k4_b16(vw1, vprev1, r0), v4_extract_k4_b16(vw1, vprev1, r1));
                v_acc0 = fma((float)vp0.x, x0a, v_acc0); v_acc0 = fma((float)vp0.y, x0b, v_acc0);
                v_acc1 = fma((float)vp1.x, x1a, v_acc1); v_acc1 = fma((float)vp1.y, x1b, v_acc1);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float q_dot = sub_group_reduce_add(q_acc0) + sub_group_reduce_add(q_acc1);
    const float k_dot = do_kv ? (sub_group_reduce_add(k_acc0) + sub_group_reduce_add(k_acc1)) : 0.0f;
    const float v_dot = do_kv ? (sub_group_reduce_add(v_acc0) + sub_group_reduce_add(v_acc1)) : 0.0f;
    if (apply_out_h16) {
        if (lane == 0) {
            slm_q[sg] = q_dot;
            if (do_kv) { slm_k[sg] = k_dot; slm_v[sg] = v_dot; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float qv = v4_fwht16_lane(slm_q[lane], lane) * V4_INV_SQRT16 * (float)Svh_q[n0 + lane];
            Out_q[n0 + lane] = v4_f32_to_bf16_rne(qv);
            if (do_kv) {
                const float kv = v4_fwht16_lane(slm_k[lane], lane) * V4_INV_SQRT16 * (float)Svh_k[n0 + lane];
                const float vv = v4_fwht16_lane(slm_v[lane], lane) * V4_INV_SQRT16 * (float)Svh_v[n0 + lane];
                Out_k[n0 + lane] = v4_f32_to_bf16_rne(kv);
                Out_v[n0 + lane] = v4_f32_to_bf16_rne(vv);
            }
        }
    } else if (lane == 0) {
        Out_q[row] = v4_f32_to_bf16_rne(q_dot * (float)Svh_q[row]);
        if (do_kv) {
            Out_k[row] = v4_f32_to_bf16_rne(k_dot * (float)Svh_k[row]);
            Out_v[row] = v4_f32_to_bf16_rne(v_dot * (float)Svh_v[row]);
        }
    }
}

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

#ifndef XEFITQ_PORTABLE_CPU
// (9) K=4.0 Xe2 hardware INT8 DPAS verify (0 B SLM, 0 barriers, 0 B spill)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
__kernel void xefitq_v4_xmx_m16_i8_verify(
    __global const char  *__restrict A_i8,   // [M, K] INT8 activations
    __global const float *__restrict A_sc,   // [M] FP32 activation row scales
    __global const uint  *__restrict W_t16,  // [N/16, K/256, 32, 16] uint32
    __global const half  *__restrict Svh,    // [N] FP16 output scales
    __global ushort      *__restrict C_bf16, // [M, N] BF16 output
    const int M,
    const int K,
    const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col    = n0 + lane;
    const int n_tile = K >> 8;
    const bool has_m1 = (rm0 + 8 < M);
    __global const uint *wt = W_t16 + (size_t)(n0 >> 4) * (size_t)n_tile * 512u;

    int8 c0 = (int8)(0);
    int8 c1 = (int8)(0);

    for (int t = 0; t < n_tile; ++t) {
        __global const uint *tw = wt + (size_t)t * 512u;
        const uint w_last = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tw + 31u * 16u)));
        uint prev = w_last;
        const int k_tile_base = t << 8;

        #pragma unroll 4
        for (int k32 = 0; k32 < 8; ++k32) {
            __global const uint *tk = tw + (uint)(k32 * 4) * 16u;
            const uint w0 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk +  0u)));
            const uint w1 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk + 16u)));
            const uint w2 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk + 32u)));
            const uint w3 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk + 48u)));

            const int b0 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w0, prev, 28u), v4_extract_k4_b16(w0, prev, 24u),
                v4_extract_k4_b16(w0, prev, 20u), v4_extract_k4_b16(w0, prev, 16u));
            const int b1 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w0, prev, 12u), v4_extract_k4_b16(w0, prev, 8u),
                v4_extract_k4_b16(w0, prev, 4u),  v4_extract_k4_b16(w0, prev, 0u));
            const int b2 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w1, w0, 28u), v4_extract_k4_b16(w1, w0, 24u),
                v4_extract_k4_b16(w1, w0, 20u), v4_extract_k4_b16(w1, w0, 16u));
            const int b3 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w1, w0, 12u), v4_extract_k4_b16(w1, w0, 8u),
                v4_extract_k4_b16(w1, w0, 4u),  v4_extract_k4_b16(w1, w0, 0u));
            const int b4 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w2, w1, 28u), v4_extract_k4_b16(w2, w1, 24u),
                v4_extract_k4_b16(w2, w1, 20u), v4_extract_k4_b16(w2, w1, 16u));
            const int b5 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w2, w1, 12u), v4_extract_k4_b16(w2, w1, 8u),
                v4_extract_k4_b16(w2, w1, 4u),  v4_extract_k4_b16(w2, w1, 0u));
            const int b6 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w3, w2, 28u), v4_extract_k4_b16(w3, w2, 24u),
                v4_extract_k4_b16(w3, w2, 20u), v4_extract_k4_b16(w3, w2, 16u));
            const int b7 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w3, w2, 12u), v4_extract_k4_b16(w3, w2, 8u),
                v4_extract_k4_b16(w3, w2, 4u),  v4_extract_k4_b16(w3, w2, 0u));
            prev = w3;

            const int8 b_vec = (int8)(b0, b1, b2, b3, b4, b5, b6, b7);
            const int k0 = k_tile_base + (k32 << 5);
            ushort ab0[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab0);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab0[0])), b_vec, c0);
            if (has_m1) {
                ushort ab1[8];
                intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab1);
                c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab1[0])), b_vec, c1);
            }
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

// (10) K=2.0 twin for M = 1..16 speculative verify
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
__kernel void xefitq_v4_xmx_m16_i8_verify_k2(
    __global const char  *__restrict A_i8,
    __global const float *__restrict A_sc,
    __global const uint  *__restrict W_t16,  // [N/16, K/256, 16, 16] uint32
    __global const half  *__restrict Svh,
    __global ushort      *__restrict C_bf16,
    const int M,
    const int K,
    const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col    = n0 + lane;
    const int n_tile = K >> 8;
    const bool has_m1 = (rm0 + 8 < M);
    __global const uint *wt = W_t16 + (size_t)(n0 >> 4) * (size_t)n_tile * 256u;

    int8 c0 = (int8)(0);
    int8 c1 = (int8)(0);

    for (int t = 0; t < n_tile; ++t) {
        __global const uint *tw = wt + (size_t)t * 256u;
        uint prev = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tw + 15u * 16u)));
        const int k_tile_base = t << 8;

        #pragma unroll 4
        for (int k32 = 0; k32 < 8; ++k32) {
            __global const uint *tk = tw + (uint)(k32 * 2) * 16u;
            const uint w0 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk +  0u)));
            const uint w1 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk + 16u)));
            const int b0 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w0, prev, 30u), v4_extract_k2_b16(w0, prev, 28u),
                v4_extract_k2_b16(w0, prev, 26u), v4_extract_k2_b16(w0, prev, 24u));
            const int b1 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w0, prev, 22u), v4_extract_k2_b16(w0, prev, 20u),
                v4_extract_k2_b16(w0, prev, 18u), v4_extract_k2_b16(w0, prev, 16u));
            const int b2 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w0, prev, 14u), v4_extract_k2_b16(w0, prev, 12u),
                v4_extract_k2_b16(w0, prev, 10u), v4_extract_k2_b16(w0, prev, 8u));
            const int b3 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w0, prev, 6u),  v4_extract_k2_b16(w0, prev, 4u),
                v4_extract_k2_b16(w0, prev, 2u),  v4_extract_k2_b16(w0, prev, 0u));
            const int b4 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w1, w0, 30u), v4_extract_k2_b16(w1, w0, 28u),
                v4_extract_k2_b16(w1, w0, 26u), v4_extract_k2_b16(w1, w0, 24u));
            const int b5 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w1, w0, 22u), v4_extract_k2_b16(w1, w0, 20u),
                v4_extract_k2_b16(w1, w0, 18u), v4_extract_k2_b16(w1, w0, 16u));
            const int b6 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w1, w0, 14u), v4_extract_k2_b16(w1, w0, 12u),
                v4_extract_k2_b16(w1, w0, 10u), v4_extract_k2_b16(w1, w0, 8u));
            const int b7 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w1, w0, 6u),  v4_extract_k2_b16(w1, w0, 4u),
                v4_extract_k2_b16(w1, w0, 2u),  v4_extract_k2_b16(w1, w0, 0u));
            prev = w1;

            const int8 b_vec = (int8)(b0, b1, b2, b3, b4, b5, b6, b7);
            const int k0 = k_tile_base + (k32 << 5);
            ushort ab0[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab0);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab0[0])), b_vec, c0);
            if (has_m1) {
                ushort ab1[8];
                intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab1);
                c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab1[0])), b_vec, c1);
            }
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
#else
// Portable CPU reference sharing the exact 0x3600 unpack helpers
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
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;
    const int col    = n0 + lane;
    const int n_tile = K >> 8;
    __global const uint *wt = W_t16 + (size_t)(n0 >> 4) * (size_t)n_tile * 512u;

    int acc[16];
    for (int r = 0; r < 16; ++r) acc[r] = 0;
    for (int t = 0; t < n_tile; ++t) {
        __global const uint *tw = wt + (size_t)t * 512u;
        uint prev = v4_load_word_be16(tw[31u * 16u + (uint)lane]);
        for (int k32 = 0; k32 < 8; ++k32) {
            int b[8];
            const uint w0 = v4_load_word_be16(tw[(uint)(k32 * 4 + 0) * 16u + (uint)lane]);
            const uint w1 = v4_load_word_be16(tw[(uint)(k32 * 4 + 1) * 16u + (uint)lane]);
            const uint w2 = v4_load_word_be16(tw[(uint)(k32 * 4 + 2) * 16u + (uint)lane]);
            const uint w3 = v4_load_word_be16(tw[(uint)(k32 * 4 + 3) * 16u + (uint)lane]);
            b[0] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w0, prev, 28u), v4_extract_k4_b16(w0, prev, 24u), v4_extract_k4_b16(w0, prev, 20u), v4_extract_k4_b16(w0, prev, 16u));
            b[1] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w0, prev, 12u), v4_extract_k4_b16(w0, prev, 8u),  v4_extract_k4_b16(w0, prev, 4u),  v4_extract_k4_b16(w0, prev, 0u));
            b[2] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w1, w0, 28u),   v4_extract_k4_b16(w1, w0, 24u),   v4_extract_k4_b16(w1, w0, 20u),   v4_extract_k4_b16(w1, w0, 16u));
            b[3] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w1, w0, 12u),   v4_extract_k4_b16(w1, w0, 8u),    v4_extract_k4_b16(w1, w0, 4u),    v4_extract_k4_b16(w1, w0, 0u));
            b[4] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w2, w1, 28u),   v4_extract_k4_b16(w2, w1, 24u),   v4_extract_k4_b16(w2, w1, 20u),   v4_extract_k4_b16(w2, w1, 16u));
            b[5] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w2, w1, 12u),   v4_extract_k4_b16(w2, w1, 8u),    v4_extract_k4_b16(w2, w1, 4u),    v4_extract_k4_b16(w2, w1, 0u));
            b[6] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w3, w2, 28u),   v4_extract_k4_b16(w3, w2, 24u),   v4_extract_k4_b16(w3, w2, 20u),   v4_extract_k4_b16(w3, w2, 16u));
            b[7] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w3, w2, 12u),   v4_extract_k4_b16(w3, w2, 8u),    v4_extract_k4_b16(w3, w2, 4u),    v4_extract_k4_b16(w3, w2, 0u));
            prev = w3;
            const int k0 = (t << 8) + (k32 << 5);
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
