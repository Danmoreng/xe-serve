// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Shared 0-spill Intel Xe2 (Battlemage bmg_g21 & bmg_g31) OpenCL C 3.0 inline primitives.
// Included by OpenCL kernel modules (ocloc) and optionally by host C/C++ unit tests (outside __OPENCL_VERSION__).

#ifndef XE2_COMMON_H
#define XE2_COMMON_H

// OCP E2M1 (MXFP4 / NVFP4) and E4M3 -> FP16 bits, exact for every code. Each lane moves its code to the top of a
// signed 16-bit lane; one arithmetic shift places the exponent and mantissa while it keeps the sign, one mask clears
// the sign copies. Values stay scaled: E2M1 by 2^-14, E4M3 by 2^-8. Shared with the host exhaustive test.
// Use these where codes were widened one at a time. Unpackers that already mask two codes per 32-bit operation
// (ink2_e2m1_pairs, fp4_dot_tile) are as fast or faster as they are.
#define XE2_E2M1_F16_SHIFT 3
#define XE2_E2M1_F16_MASK  0x8E00
#define XE2_E4M3_F16_SHIFT 1
#define XE2_E4M3_F16_MASK  0xBF80
#define XE2_E2M1_LANES8(w) (short)((w) << 12), (short)((w) << 8), (short)((w) << 4), (short)(w), \
                           (short)((w) >> 4), (short)((w) >> 8), (short)((w) >> 12), (short)((w) >> 16)
#define XE2_E4M3_LANES4(w) (short)((w) << 8), (short)(w), (short)((w) >> 8), (short)((w) >> 16)

#ifdef __OPENCL_VERSION__

inline half8 xe2_e2m1_u32_to_h8(const uint w) {
    return as_half8(((short8)(XE2_E2M1_LANES8(w)) >> (short8)XE2_E2M1_F16_SHIFT) & (short8)(short)XE2_E2M1_F16_MASK);
}
inline half8 xe2_e4m3_u32x2_to_h8(const uint w0, const uint w1) {
    return as_half8(((short8)(XE2_E4M3_LANES4(w0), XE2_E4M3_LANES4(w1)) >> (short8)XE2_E4M3_F16_SHIFT) & (short8)(short)XE2_E4M3_F16_MASK);
}

// Hardware FP32 -> BF16 round-to-nearest-even (0-spill, single Xe2 instruction).
// Define XE2_USE_IB_FTOBF to call __builtin_IB_ftobf_1 directly; defaults to intel_convert_bfloat16_as_ushort.
#ifdef XE2_USE_IB_FTOBF
ushort __builtin_IB_ftobf_1(float f);
inline ushort xe2_f32_to_bf16_rne(const float f) {
    return __builtin_IB_ftobf_1(f);
}
#else
inline ushort xe2_f32_to_bf16_rne(const float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
#endif

// Hardware BF16 -> FP32 exact bit expansion.
inline float xe2_bf16_to_f32(const ushort b) {
    return intel_convert_as_bfloat16_float(b);
}

// Canonical 16-lane register-only normalized FWHT-128 (0 SLM, 0 barriers, 0 spills).
// Element k = j * 16 + lane lives in v[j] (j = 0..7); bit-exact with q4o_fwht128_sg16 / q4_fwht128_sg16.
inline void xe2_fwht128_sg16(float v[8], const int lane) {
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
    const float inv_s = 0.088388347648f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = (a + b) * inv_s;
        v[j + 4] = (a - b) * inv_s;
    }
}

// Hardware Xe2 INT4xINT4 DPAS (734 TOPS on 32-core Battlemage, SIMD16: M=8, N=16, K=64 signed 4-bit nibbles).
//   a   : short8 — 8 rows x 64 signed 4-bit two's-complement nibbles (16 lanes x 4 consecutive K-nibbles/lane)
//   b   : int8   — 64 signed 4-bit two's-complement nibbles x 16 cols (8 dwords x 8 consecutive K-nibbles/lane)
//   acc : int8   — 8 rows x 16 cols int32 accumulator
//   Define XE2_USE_IB_IDPAS_S4 to call __builtin_IB_sub_group16_idpas_s4_s4_8_8 directly; defaults to the
//   cl_intel_subgroup_matrix_multiply_accumulate builtin intel_sub_group_i4_i4_matrix_mad_k64.
#ifdef XE2_USE_IB_IDPAS_S4
int8 __builtin_IB_sub_group16_idpas_s4_s4_8_8(int8 acc, short8 a, int8 b);
inline int8 xe2_dpas_s4_s4_8x8_k64(const short8 a, const int8 b, const int8 acc) {
    return __builtin_IB_sub_group16_idpas_s4_s4_8_8(acc, a, b);
}
#else
inline int8 xe2_dpas_s4_s4_8x8_k64(const short8 a, const int8 b, const int8 acc) {
    return intel_sub_group_i4_i4_matrix_mad_k64(a, b, acc);
}
#endif

#else // Host C / C++ preprocess & CPU unit-test fallback

static inline unsigned short xe2_f32_to_bf16_rne(const float f) {
    union { float fv; unsigned int uv; } u;
    u.fv = f;
    if ((u.uv & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u.uv >> 16) | 0x0040u);
    const unsigned int lsb = (u.uv >> 16) & 1u;
    return (unsigned short)((u.uv + 0x7FFFu + lsb) >> 16);
}

static inline float xe2_bf16_to_f32(const unsigned short b) {
    union { float fv; unsigned int uv; } u;
    u.uv = ((unsigned int)b) << 16;
    return u.fv;
}

#endif // __OPENCL_VERSION__

#endif // XE2_COMMON_H
