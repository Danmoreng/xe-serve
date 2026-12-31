// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#include "dg2_dpas.h"
// Qwen4 QSA ManifoldKV cache (--kv-quant manifold_2b|manifold_s4d2b|manifold_3b|manifold_4b|manifold_4b_s4d2b|manifold_5b), head_dim 256.
//
// Features (all zero-overhead in rotated domain):
//   - 0-byte Cauchy-Schwarz preconditioning from (q_norm_w, k_norm_w), pair-shared on RoPE dims 0..63
//   - Orthonormal in-register FWHT-256 (scale 1/16, self-inverse, zero SLM)
//   - Exact symmetric N(0, 1) Lloyd-Max codebooks for 2, 3, 4, and 5 bits (64/96/128/160 B + 4 B FP32 scale)
//   - Signed-4D 16-shape (S4D-2b++) 2-bit vector quantizer with cosine-optimal radial search & SWAR sign-XOR LUT
//     (64 B + 4 B scale; 1-to-1 Xe2 16-lane subgroup shuffle, 0 SLM) + online P=16 Value-Coherence c_b*
//   - Asymmetric optimal scaling with NoPE/high-gain Erasure-Zeroing scale guard:
//     Key exact projection s_k* = ||y||^2 / <c, y>, Value OLS s_v = <c, y> / ||c||^2
//   - Exact 4-token rotated BF16 attention sinks (pos 0..3) in k_sink / v_sink ([4, Hkv, 256] BF16)

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}

constant float kMfCb2[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

// Signed-4D 16-shape (S4D-2b) positive-orthant 4D codebook: 16 shapes fit 1-to-1 in Xe2 SG16 lanes.
// Byte layout: (sign_bits << 4) | shape_idx (bit 4+j = 1 iff coord j < 0). Exact 2.00 bpw.
constant float4 kMfS4dShapes[16] = {
    (float4)(0.3606643f, 0.3606643f, 0.3606643f, 0.3606643f), // 0:  orbit 0
    (float4)(1.1860672f, 0.4364638f, 0.4364638f, 0.4364638f), // 1:  orbit 1 (0)
    (float4)(0.4364638f, 1.1860672f, 0.4364638f, 0.4364638f), // 2:  orbit 1 (1)
    (float4)(0.4364638f, 0.4364638f, 1.1860672f, 0.4364638f), // 3:  orbit 1 (2)
    (float4)(0.4364638f, 0.4364638f, 0.4364638f, 1.1860672f), // 4:  orbit 1 (3)
    (float4)(1.4812199f, 1.4812199f, 0.5284678f, 0.5284678f), // 5:  orbit 2 (0,1)
    (float4)(1.4812199f, 0.5284678f, 1.4812199f, 0.5284678f), // 6:  orbit 2 (0,2)
    (float4)(1.4812199f, 0.5284678f, 0.5284678f, 1.4812199f), // 7:  orbit 2 (0,3)
    (float4)(0.5284678f, 1.4812199f, 1.4812199f, 0.5284678f), // 8:  orbit 2 (1,2)
    (float4)(0.5284678f, 1.4812199f, 0.5284678f, 1.4812199f), // 9:  orbit 2 (1,3)
    (float4)(0.5284678f, 0.5284678f, 1.4812199f, 1.4812199f), // 10: orbit 2 (2,3)
    (float4)(2.3034594f, 0.5920911f, 0.5920911f, 0.5920911f), // 11: orbit 3 (0)
    (float4)(0.5920911f, 2.3034594f, 0.5920911f, 0.5920911f), // 12: orbit 3 (1)
    (float4)(0.5920911f, 0.5920911f, 2.3034594f, 0.5920911f), // 13: orbit 3 (2)
    (float4)(0.5920911f, 0.5920911f, 0.5920911f, 2.3034594f), // 14: orbit 3 (3)
    (float4)(1.4932555f, 1.4932555f, 1.4932555f, 1.4932555f)  // 15: orbit 4
};

constant float kMfCb3[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};

constant float kMfCb4[16] = {
    -2.7325926f, -2.0690169f, -1.6180494f, -1.2561598f,
    -0.9423438f, -0.6567580f, -0.3880492f, -0.1283978f,
     0.1283978f,  0.3880492f,  0.6567580f,  0.9423438f,
     1.2561598f,  1.6180494f,  2.0690169f,  2.7325926f
};

constant float kMfCb5[32] = {
    -3.2607325f, -2.6911196f, -2.3177394f, -2.0287284f,
    -1.7872332f, -1.5762281f, -1.3863403f, -1.2118044f,
    -1.0487833f, -0.8945651f, -0.7471357f, -0.6049336f,
    -0.4666995f, -0.3313783f, -0.1980518f, -0.0658897f,
     0.0658897f,  0.1980518f,  0.3313783f,  0.4666995f,
     0.6049336f,  0.7471357f,  0.8945651f,  1.0487833f,
     1.2118044f,  1.3863403f,  1.5762281f,  1.7872332f,
     2.0287284f,  2.3177394f,  2.6911196f,  3.2607325f
};

inline uint q4mf_quant_2b(float z) {
    float a = fabs(z);
    uint hi = (a > 0.9815988f) ? 1u : 0u;
    return (z < 0.0f) ? (1u - hi) : (2u + hi);
}

inline uint q4mf_quant_3b(float z) {
    float a = fabs(z);
    uint p = (a < 1.0499573f) ? ((a < 0.5005497f) ? 0u : 1u)
                              : ((a < 1.7479275f) ? 2u : 3u);
    return (z < 0.0f) ? (3u - p) : (4u + p);
}

inline uint q4mf_quant_4b(float z) {
    float a = fabs(z);
    uint p;
    if (a < 1.0992518f) {
        if (a < 0.5224036f) p = (a < 0.2582235f) ? 0u : 1u;
        else                p = (a < 0.7995509f) ? 2u : 3u;
    } else {
        if (a < 1.84353315f) p = (a < 1.4371046f) ? 4u : 5u;
        else                 p = (a < 2.40080475f) ? 6u : 7u;
    }
    return (z < 0.0f) ? (7u - p) : (8u + p);
}

inline uint q4mf_quant_5b(float z) {
    float a = fabs(z);
    uint p;
    #define MF5_TH(I) (0.5f * (kMfCb5[(I)] + kMfCb5[(I) + 1]))
    if (a > MF5_TH(23)) {
        if (a > MF5_TH(27)) {
            p = (a > MF5_TH(29)) ? ((a > MF5_TH(30)) ? 15u : 14u)
                                 : ((a > MF5_TH(28)) ? 13u : 12u);
        } else {
            p = (a > MF5_TH(25)) ? ((a > MF5_TH(26)) ? 11u : 10u)
                                 : ((a > MF5_TH(24)) ?  9u :  8u);
        }
    } else {
        if (a > MF5_TH(19)) {
            p = (a > MF5_TH(21)) ? ((a > MF5_TH(22)) ?  7u :  6u)
                                 : ((a > MF5_TH(20)) ?  5u :  4u);
        } else {
            p = (a > MF5_TH(17)) ? ((a > MF5_TH(18)) ?  3u :  2u)
                                 : ((a > MF5_TH(16)) ?  1u :  0u);
        }
    }
    #undef MF5_TH
    return (z < 0.0f) ? (15u - p) : (16u + p);
}

// Orthonormal FWHT-256 across 16 sub-group lanes: v0 = [8*lane..8*lane+7], v1 = [128+8*lane..128+8*lane+7].
#define MF_BFLY(A, B) { float _x = (A); float _y = (B); (A) = _x + _y; (B) = _x - _y; }
#define MF_BFLY8(V) { \
    MF_BFLY((V).s0, (V).s1); MF_BFLY((V).s2, (V).s3); MF_BFLY((V).s4, (V).s5); MF_BFLY((V).s6, (V).s7); \
    MF_BFLY((V).s0, (V).s2); MF_BFLY((V).s1, (V).s3); MF_BFLY((V).s4, (V).s6); MF_BFLY((V).s5, (V).s7); \
    MF_BFLY((V).s0, (V).s4); MF_BFLY((V).s1, (V).s5); MF_BFLY((V).s2, (V).s6); MF_BFLY((V).s3, (V).s7); \
}
#define MF_SHUF_STAGE(V, MASK, HI) { \
    float _p0 = intel_sub_group_shuffle_xor((V).s0, (MASK)); (V).s0 = (HI) ? (_p0 - (V).s0) : ((V).s0 + _p0); \
    float _p1 = intel_sub_group_shuffle_xor((V).s1, (MASK)); (V).s1 = (HI) ? (_p1 - (V).s1) : ((V).s1 + _p1); \
    float _p2 = intel_sub_group_shuffle_xor((V).s2, (MASK)); (V).s2 = (HI) ? (_p2 - (V).s2) : ((V).s2 + _p2); \
    float _p3 = intel_sub_group_shuffle_xor((V).s3, (MASK)); (V).s3 = (HI) ? (_p3 - (V).s3) : ((V).s3 + _p3); \
    float _p4 = intel_sub_group_shuffle_xor((V).s4, (MASK)); (V).s4 = (HI) ? (_p4 - (V).s4) : ((V).s4 + _p4); \
    float _p5 = intel_sub_group_shuffle_xor((V).s5, (MASK)); (V).s5 = (HI) ? (_p5 - (V).s5) : ((V).s5 + _p5); \
    float _p6 = intel_sub_group_shuffle_xor((V).s6, (MASK)); (V).s6 = (HI) ? (_p6 - (V).s6) : ((V).s6 + _p6); \
    float _p7 = intel_sub_group_shuffle_xor((V).s7, (MASK)); (V).s7 = (HI) ? (_p7 - (V).s7) : ((V).s7 + _p7); \
}

__attribute__((always_inline))
inline void q4mf_fwht256_sg16(float8* v0, float8* v1, int lane) {
    float8 a = *v0;
    float8 b = *v1;
    MF_BFLY8(a);
    MF_BFLY8(b);
    const int h1 = (lane & 1) != 0;
    const int h2 = (lane & 2) != 0;
    const int h4 = (lane & 4) != 0;
    const int h8 = (lane & 8) != 0;
    MF_SHUF_STAGE(a, 1u, h1); MF_SHUF_STAGE(b, 1u, h1);
    MF_SHUF_STAGE(a, 2u, h2); MF_SHUF_STAGE(b, 2u, h2);
    MF_SHUF_STAGE(a, 4u, h4); MF_SHUF_STAGE(b, 4u, h4);
    MF_SHUF_STAGE(a, 8u, h8); MF_SHUF_STAGE(b, 8u, h8);
    *v0 = (a + b) * 0.0625f;
    *v1 = (a - b) * 0.0625f;
}

inline float8 q4mf_load_bf16_8(global const ushort* p) {
    uint4 pk = *((global const uint4*)p);
    return (float8)(
        as_float(pk.x << 16), as_float(pk.x & 0xFFFF0000u),
        as_float(pk.y << 16), as_float(pk.y & 0xFFFF0000u),
        as_float(pk.z << 16), as_float(pk.z & 0xFFFF0000u),
        as_float(pk.w << 16), as_float(pk.w & 0xFFFF0000u)
    );
}

inline void q4mf_store_bf16_8(global ushort* p, float8 r) {
    uint4 pk;
    pk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
    pk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
    pk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
    pk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
    *((global uint4*)p) = pk;
}

inline float q4mf_dot8(float8 a, float8 b) {
    float s = a.s0 * b.s0;
    s = fma(a.s1, b.s1, s); s = fma(a.s2, b.s2, s); s = fma(a.s3, b.s3, s);
    s = fma(a.s4, b.s4, s); s = fma(a.s5, b.s5, s); s = fma(a.s6, b.s6, s);
    s = fma(a.s7, b.s7, s);
    return s;
}

// Zero-SLM 16-lane subgroup-shuffle LUTs for 2b (1 GRF/lane) and S4D-2b (2 GRFs/lane);
// bank-conflict-free 2-element packed-BF16 SLM LUT decoders for 3b/4b/5b (8 SGs cooperatively fill).
#define Q4MF_DEC_LUT_DECL_2(DLUT) \
    const uint DLUT = (uint)f32_to_bf16(kMfCb2[lane & 3]) | ((uint)f32_to_bf16(kMfCb2[lane >> 2]) << 16);
#define Q4MF_DEC_LUT_DECL_s4d2(DLUT) \
    const uint2 DLUT = (uint2)( \
        (uint)f32_to_bf16(kMfS4dShapes[lane].x) | ((uint)f32_to_bf16(kMfS4dShapes[lane].y) << 16), \
        (uint)f32_to_bf16(kMfS4dShapes[lane].z) | ((uint)f32_to_bf16(kMfS4dShapes[lane].w) << 16));
#define Q4MF_DEC_LUT_DECL_3(DLUT) \
    local uint DLUT[1024] __attribute__((aligned(64))); \
    { \
        const ushort _cb = f32_to_bf16(kMfCb3[lane & 7]); \
        const int _nsg = (int)get_num_sub_groups(); \
        for (int _r = sg; _r < 8; _r += _nsg) { \
            const int _b0 = _r * 8; \
            intel_sub_group_block_write8((DLUT) + _r * 128, (uint8)( \
                (uint)sub_group_broadcast(_cb, ((_b0+0) & 3) | (((_b0+0) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+0) >> 2) & 3) | (((_b0+0) >> 3) & 4)) << 16), \
                (uint)sub_group_broadcast(_cb, ((_b0+1) & 3) | (((_b0+1) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+1) >> 2) & 3) | (((_b0+1) >> 3) & 4)) << 16), \
                (uint)sub_group_broadcast(_cb, ((_b0+2) & 3) | (((_b0+2) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+2) >> 2) & 3) | (((_b0+2) >> 3) & 4)) << 16), \
                (uint)sub_group_broadcast(_cb, ((_b0+3) & 3) | (((_b0+3) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+3) >> 2) & 3) | (((_b0+3) >> 3) & 4)) << 16), \
                (uint)sub_group_broadcast(_cb, ((_b0+4) & 3) | (((_b0+4) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+4) >> 2) & 3) | (((_b0+4) >> 3) & 4)) << 16), \
                (uint)sub_group_broadcast(_cb, ((_b0+5) & 3) | (((_b0+5) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+5) >> 2) & 3) | (((_b0+5) >> 3) & 4)) << 16), \
                (uint)sub_group_broadcast(_cb, ((_b0+6) & 3) | (((_b0+6) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+6) >> 2) & 3) | (((_b0+6) >> 3) & 4)) << 16), \
                (uint)sub_group_broadcast(_cb, ((_b0+7) & 3) | (((_b0+7) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+7) >> 2) & 3) | (((_b0+7) >> 3) & 4)) << 16))); \
        } \
    }
#define Q4MF_DEC_LUT_FILL16(DLUT, CB_VAL) \
    local uint DLUT[4096] __attribute__((aligned(64))); \
    { \
        const ushort _cb = f32_to_bf16(CB_VAL); \
        const uint _l0 = (uint)sub_group_broadcast(_cb, 0),  _l1 = (uint)sub_group_broadcast(_cb, 1); \
        const uint _l2 = (uint)sub_group_broadcast(_cb, 2),  _l3 = (uint)sub_group_broadcast(_cb, 3); \
        const uint _l4 = (uint)sub_group_broadcast(_cb, 4),  _l5 = (uint)sub_group_broadcast(_cb, 5); \
        const uint _l6 = (uint)sub_group_broadcast(_cb, 6),  _l7 = (uint)sub_group_broadcast(_cb, 7); \
        const uint _l8 = (uint)sub_group_broadcast(_cb, 8),  _l9 = (uint)sub_group_broadcast(_cb, 9); \
        const uint _la = (uint)sub_group_broadcast(_cb, 10), _lb = (uint)sub_group_broadcast(_cb, 11); \
        const uint _lc = (uint)sub_group_broadcast(_cb, 12), _ld = (uint)sub_group_broadcast(_cb, 13); \
        const uint _le = (uint)sub_group_broadcast(_cb, 14), _lf = (uint)sub_group_broadcast(_cb, 15); \
        const int _nsg = (int)get_num_sub_groups(); \
        for (int _r = sg; _r < 8; _r += _nsg) { \
            const uint _hi0 = (uint)sub_group_broadcast(_cb, _r * 2) << 16; \
            const uint _hi1 = (uint)sub_group_broadcast(_cb, _r * 2 + 1) << 16; \
            intel_sub_group_block_write8((DLUT) + (_r * 2 + 0) * 256,       (uint8)(_l0|_hi0, _l1|_hi0, _l2|_hi0, _l3|_hi0, _l4|_hi0, _l5|_hi0, _l6|_hi0, _l7|_hi0)); \
            intel_sub_group_block_write8((DLUT) + (_r * 2 + 0) * 256 + 128, (uint8)(_l8|_hi0, _l9|_hi0, _la|_hi0, _lb|_hi0, _lc|_hi0, _ld|_hi0, _le|_hi0, _lf|_hi0)); \
            intel_sub_group_block_write8((DLUT) + (_r * 2 + 1) * 256,       (uint8)(_l0|_hi1, _l1|_hi1, _l2|_hi1, _l3|_hi1, _l4|_hi1, _l5|_hi1, _l6|_hi1, _l7|_hi1)); \
            intel_sub_group_block_write8((DLUT) + (_r * 2 + 1) * 256 + 128, (uint8)(_l8|_hi1, _l9|_hi1, _la|_hi1, _lb|_hi1, _lc|_hi1, _ld|_hi1, _le|_hi1, _lf|_hi1)); \
        } \
    }
#define Q4MF_DEC_LUT_DECL_4(DLUT) Q4MF_DEC_LUT_FILL16(DLUT, kMfCb4[lane])
#define Q4MF_DEC_LUT_DECL_5(DLUT) Q4MF_DEC_LUT_FILL16(DLUT, kMfCb5[16 + lane])

inline float8 q4mf_bf16pairs_to_f8(uint p0, uint p1, uint p2, uint p3) {
    return (float8)(
        as_float(p0 << 16), as_float(p0 & 0xFFFF0000u),
        as_float(p1 << 16), as_float(p1 & 0xFFFF0000u),
        as_float(p2 << 16), as_float(p2 & 0xFFFF0000u),
        as_float(p3 << 16), as_float(p3 & 0xFFFF0000u)
    );
}

inline float8 q4mf_dec8_2b(uint u16, uint dlut, int lane) {
    (void)lane;
    return q4mf_bf16pairs_to_f8(
        intel_sub_group_shuffle(dlut, (u16 >>  0) & 15u),
        intel_sub_group_shuffle(dlut, (u16 >>  4) & 15u),
        intel_sub_group_shuffle(dlut, (u16 >>  8) & 15u),
        intel_sub_group_shuffle(dlut, (u16 >> 12) & 15u)
    );
}
inline uint2 q4mf_dec4_s4d2_u2(uint b, uint2 sh_lut) {
    // 16-shape SWAR sign-XOR LUT: sh_lut holds positive BF16 shapes 1-to-1 across 16 SG lanes.
    const uint s = b & 15u;
    const uint p0 = intel_sub_group_shuffle(sh_lut.x, s) ^ ((b << 11) & 0x8000u) ^ ((b << 26) & 0x80000000u);
    const uint p1 = intel_sub_group_shuffle(sh_lut.y, s) ^ ((b <<  9) & 0x8000u) ^ ((b << 24) & 0x80000000u);
    return (uint2)(p0, p1);
}
inline float8 q4mf_dec8_s4d2b(uint u16, uint2 sh_lut, int lane) {
    (void)lane;
    const uint2 a = q4mf_dec4_s4d2_u2(u16 & 255u, sh_lut);
    const uint2 b = q4mf_dec4_s4d2_u2((u16 >> 8) & 255u, sh_lut);
    return q4mf_bf16pairs_to_f8(a.x, a.y, b.x, b.y);
}
inline float8 q4mf_dec8_4b(uint u32, const local uint* dlut, int lane) {
    return q4mf_bf16pairs_to_f8(
        dlut[((u32 <<  4) & 0xFF0u) + lane],
        dlut[((u32 >>  4) & 0xFF0u) + lane],
        dlut[((u32 >> 12) & 0xFF0u) + lane],
        dlut[((u32 >> 20) & 0xFF0u) + lane]
    );
}
inline float8 q4mf_dec8_5b_ms(uint m32, uint s8, const local uint* dlut, int lane) {
    const uint p0 = dlut[((m32 <<  4) & 0xFF0u) + lane] | ((s8 << 15) & 0x8000u) | ((s8 << 30) & 0x80000000u);
    const uint p1 = dlut[((m32 >>  4) & 0xFF0u) + lane] | ((s8 << 13) & 0x8000u) | ((s8 << 28) & 0x80000000u);
    const uint p2 = dlut[((m32 >> 12) & 0xFF0u) + lane] | ((s8 << 11) & 0x8000u) | ((s8 << 26) & 0x80000000u);
    const uint p3 = dlut[((m32 >> 20) & 0xFF0u) + lane] | ((s8 <<  9) & 0x8000u) | ((s8 << 24) & 0x80000000u);
    return q4mf_bf16pairs_to_f8(p0, p1, p2, p3);
}
inline float8 q4mf_dec8_3b_lh(uint lo16, uint hi8, const local uint* dlut, int lane) {
    const uint i0 = (((lo16 >>  0) & 15u) | (((hi8 >> 0) & 3u) << 4)) << 4;
    const uint i1 = (((lo16 >>  4) & 15u) | (((hi8 >> 2) & 3u) << 4)) << 4;
    const uint i2 = (((lo16 >>  8) & 15u) | (((hi8 >> 4) & 3u) << 4)) << 4;
    const uint i3 = (((lo16 >> 12) & 15u) | (((hi8 >> 6) & 3u) << 4)) << 4;
    return q4mf_bf16pairs_to_f8(dlut[i0 + lane], dlut[i1 + lane], dlut[i2 + lane], dlut[i3 + lane]);
}

inline uint8 q4mf_pack_v_pairs_from_u4(uint4 pa, uint4 pb) {
    return (uint8)(
        (pa.s0 & 0xFFFFu) | (pb.s0 << 16), (pa.s0 >> 16) | (pb.s0 & 0xFFFF0000u),
        (pa.s1 & 0xFFFFu) | (pb.s1 << 16), (pa.s1 >> 16) | (pb.s1 & 0xFFFF0000u),
        (pa.s2 & 0xFFFFu) | (pb.s2 << 16), (pa.s2 >> 16) | (pb.s2 & 0xFFFF0000u),
        (pa.s3 & 0xFFFFu) | (pb.s3 << 16), (pa.s3 >> 16) | (pb.s3 & 0xFFFF0000u)
    );
}
inline void q4mf_store_v_pairs_from_u4(local uint* dst, uint4 pa, uint4 pb) {
    vstore8(q4mf_pack_v_pairs_from_u4(pa, pb), 0, dst);
}

inline uint q4mf_dec_k_5b_s(uint m_byte, uint s_bits, int j, const local uint* lut, int lane) {
    return lut[(m_byte << 4) + lane] | ((s_bits << (15 - 2 * j)) & 0x8000u) | ((s_bits << (30 - 2 * j)) & 0x80000000u);
}

// Extract lane's two 8-element blocks from a staged SLM row (planar 2+1 for 3b, 4+1 sign-mag for 5b).
inline void q4mf_slm_unpack_k_2b(const local uint* row, int lane, uint dlut, float8* out0, float8* out1) {
    const ushort2 p = intel_sub_group_block_read_us2((const local ushort*)row);
    *out0 = q4mf_dec8_2b((uint)p.s0, dlut, lane);
    *out1 = q4mf_dec8_2b((uint)p.s1, dlut, lane);
}
inline void q4mf_slm_unpack_v_2b(const local uint* row, int lane, uint dlut, float8* out0, float8* out1) {
    q4mf_slm_unpack_k_2b(row, lane, dlut, out0, out1);
}
inline void q4mf_slm_unpack_k_s4d2b(const local uint* row, int lane, uint2 dlut, float8* out0, float8* out1) {
    const ushort2 p = intel_sub_group_block_read_us2((const local ushort*)row);
    *out0 = q4mf_dec8_s4d2b((uint)p.s0, dlut, lane);
    *out1 = q4mf_dec8_s4d2b((uint)p.s1, dlut, lane);
}
inline void q4mf_slm_unpack_v_s4d2b(const local uint* row, int lane, uint2 dlut, float8* out0, float8* out1) {
    q4mf_slm_unpack_k_s4d2b(row, lane, dlut, out0, out1);
}
inline void q4mf_slm_unpack_k_3b(const local uint* row, int lane, const local uint* dlut, float8* out0, float8* out1) {
    const local uchar* rb = (const local uchar*)row;
    const ushort2 lo = intel_sub_group_block_read_us2((const local ushort*)rb);
    const uchar2  hi = intel_sub_group_block_read_uc2(rb + 64);
    *out0 = q4mf_dec8_3b_lh((uint)lo.s0, (uint)hi.s0, dlut, lane);
    *out1 = q4mf_dec8_3b_lh((uint)lo.s1, (uint)hi.s1, dlut, lane);
}
inline void q4mf_slm_unpack_v_3b(const local uint* row, int lane, const local uint* dlut, float8* out0, float8* out1) {
    const local uchar* rb = (const local uchar*)row;
    const ushort lo0 = intel_sub_group_block_read_us((const local ushort*)rb);
    const uchar  hi0 = intel_sub_group_block_read_uc(rb + 32);
    const ushort lo1 = intel_sub_group_block_read_us((const local ushort*)(rb + 48));
    const uchar  hi1 = intel_sub_group_block_read_uc(rb + 80);
    *out0 = q4mf_dec8_3b_lh((uint)lo0, (uint)hi0, dlut, lane);
    *out1 = q4mf_dec8_3b_lh((uint)lo1, (uint)hi1, dlut, lane);
}
inline void q4mf_slm_unpack_k_4b(const local uint* row, int lane, const local uint* dlut, float8* out0, float8* out1) {
    const uint2 p = intel_sub_group_block_read2(row);
    *out0 = q4mf_dec8_4b(p.s0, dlut, lane);
    *out1 = q4mf_dec8_4b(p.s1, dlut, lane);
}
inline void q4mf_slm_unpack_v_4b(const local uint* row, int lane, const local uint* dlut, float8* out0, float8* out1) {
    q4mf_slm_unpack_k_4b(row, lane, dlut, out0, out1);
}
inline void q4mf_slm_unpack_k_5b(const local uint* row, int lane, const local uint* dlut, float8* out0, float8* out1) {
    const local uchar* rb = (const local uchar*)row;
    const uint2  m = intel_sub_group_block_read2((const local uint*)rb);
    const uchar2 s = intel_sub_group_block_read_uc2(rb + 128);
    *out0 = q4mf_dec8_5b_ms(m.s0, (uint)s.s0, dlut, lane);
    *out1 = q4mf_dec8_5b_ms(m.s1, (uint)s.s1, dlut, lane);
}
inline void q4mf_slm_unpack_v_5b(const local uint* row, int lane, const local uint* dlut, float8* out0, float8* out1) {
    const local uchar* rb = (const local uchar*)row;
    const uint  m0 = intel_sub_group_block_read((const local uint*)rb);
    const uchar s0 = intel_sub_group_block_read_uc(rb + 64);
    const uint  m1 = intel_sub_group_block_read((const local uint*)(rb + 80));
    const uchar s1 = intel_sub_group_block_read_uc(rb + 144);
    *out0 = q4mf_dec8_5b_ms(m0, (uint)s0, dlut, lane);
    *out1 = q4mf_dec8_5b_ms(m1, (uint)s1, dlut, lane);
}

inline void q4mf_unpack_kv_2b(global const uchar* kp, global const uchar* vp, int lane, uint dlut,
                              float8* kf0, float8* kf1, float8* vf0, float8* vf1) {
    const ushort2 pk = intel_sub_group_block_read_us2((global const ushort*)kp);
    const ushort2 pv = intel_sub_group_block_read_us2((global const ushort*)vp);
    *kf0 = q4mf_dec8_2b((uint)pk.s0, dlut, lane);
    *kf1 = q4mf_dec8_2b((uint)pk.s1, dlut, lane);
    *vf0 = q4mf_dec8_2b((uint)pv.s0, dlut, lane);
    *vf1 = q4mf_dec8_2b((uint)pv.s1, dlut, lane);
}
inline void q4mf_unpack_kv_s4d2b(global const uchar* kp, global const uchar* vp, int lane, uint2 dlut,
                                 float8* kf0, float8* kf1, float8* vf0, float8* vf1) {
    const ushort2 pk = intel_sub_group_block_read_us2((global const ushort*)kp);
    const ushort2 pv = intel_sub_group_block_read_us2((global const ushort*)vp);
    *kf0 = q4mf_dec8_s4d2b((uint)pk.s0, dlut, lane);
    *kf1 = q4mf_dec8_s4d2b((uint)pk.s1, dlut, lane);
    *vf0 = q4mf_dec8_s4d2b((uint)pv.s0, dlut, lane);
    *vf1 = q4mf_dec8_s4d2b((uint)pv.s1, dlut, lane);
}
inline void q4mf_unpack_kv_3b(global const uchar* kp, global const uchar* vp, int lane, const local uint* dlut,
                              float8* kf0, float8* kf1, float8* vf0, float8* vf1) {
    const ushort2 klo = intel_sub_group_block_read_us2((global const ushort*)kp);
    const uchar2  khi = intel_sub_group_block_read_uc2(kp + 64);
    const ushort  vlo0 = intel_sub_group_block_read_us((global const ushort*)vp);
    const uchar   vhi0 = intel_sub_group_block_read_uc(vp + 32);
    const ushort  vlo1 = intel_sub_group_block_read_us((global const ushort*)(vp + 48));
    const uchar   vhi1 = intel_sub_group_block_read_uc(vp + 80);
    *kf0 = q4mf_dec8_3b_lh((uint)klo.s0, (uint)khi.s0, dlut, lane);
    *kf1 = q4mf_dec8_3b_lh((uint)klo.s1, (uint)khi.s1, dlut, lane);
    *vf0 = q4mf_dec8_3b_lh((uint)vlo0, (uint)vhi0, dlut, lane);
    *vf1 = q4mf_dec8_3b_lh((uint)vlo1, (uint)vhi1, dlut, lane);
}
inline void q4mf_unpack_kv_4b(global const uchar* kp, global const uchar* vp, int lane, const local uint* dlut,
                              float8* kf0, float8* kf1, float8* vf0, float8* vf1) {
    const uint2 pk = intel_sub_group_block_read2((global const uint*)kp);
    const uint2 pv = intel_sub_group_block_read2((global const uint*)vp);
    *kf0 = q4mf_dec8_4b(pk.s0, dlut, lane);
    *kf1 = q4mf_dec8_4b(pk.s1, dlut, lane);
    *vf0 = q4mf_dec8_4b(pv.s0, dlut, lane);
    *vf1 = q4mf_dec8_4b(pv.s1, dlut, lane);
}
inline void q4mf_unpack_kv_4_s4d2b(global const uchar* kp, global const uchar* vp, int lane,
                                   const local uint* k_dlut, uint2 v_dlut,
                                   float8* kf0, float8* kf1, float8* vf0, float8* vf1) {
    const uint2 pk = intel_sub_group_block_read2((global const uint*)kp);
    const ushort2 pv = intel_sub_group_block_read_us2((global const ushort*)vp);
    *kf0 = q4mf_dec8_4b(pk.s0, k_dlut, lane);
    *kf1 = q4mf_dec8_4b(pk.s1, k_dlut, lane);
    *vf0 = q4mf_dec8_s4d2b((uint)pv.s0, v_dlut, lane);
    *vf1 = q4mf_dec8_s4d2b((uint)pv.s1, v_dlut, lane);
}
inline void q4mf_unpack_kv_5b(global const uchar* kp, global const uchar* vp, int lane, const local uint* dlut,
                              float8* kf0, float8* kf1, float8* vf0, float8* vf1) {
    const uint2  km = intel_sub_group_block_read2((global const uint*)kp);
    const uchar2 ks = intel_sub_group_block_read_uc2(kp + 128);
    const uint   vm0 = intel_sub_group_block_read((global const uint*)vp);
    const uchar  vs0 = intel_sub_group_block_read_uc(vp + 64);
    const uint   vm1 = intel_sub_group_block_read((global const uint*)(vp + 80));
    const uchar  vs1 = intel_sub_group_block_read_uc(vp + 144);
    *kf0 = q4mf_dec8_5b_ms(km.s0, (uint)ks.s0, dlut, lane);
    *kf1 = q4mf_dec8_5b_ms(km.s1, (uint)ks.s1, dlut, lane);
    *vf0 = q4mf_dec8_5b_ms(vm0, (uint)vs0, dlut, lane);
    *vf1 = q4mf_dec8_5b_ms(vm1, (uint)vs1, dlut, lane);
}

inline void q4mf_store_kv_2b(global uchar* dst, int is_value, int lane, uint8 q0, uint8 q1) {
    (void)is_value; (void)lane;
    const ushort lo0 = (ushort)(q0.s0 | (q0.s1 << 2) | (q0.s2 << 4) | (q0.s3 << 6) |
                                (q0.s4 << 8) | (q0.s5 << 10) | (q0.s6 << 12) | (q0.s7 << 14));
    const ushort lo1 = (ushort)(q1.s0 | (q1.s1 << 2) | (q1.s2 << 4) | (q1.s3 << 6) |
                                (q1.s4 << 8) | (q1.s5 << 10) | (q1.s6 << 12) | (q1.s7 << 14));
    intel_sub_group_block_write_us2((global ushort*)dst, (ushort2)(lo0, lo1));
}
inline void q4mf_store_kv_3b(global uchar* dst, int is_value, int lane, uint8 q0, uint8 q1) {
    (void)lane;
    const ushort lo0 = (ushort)((q0.s0 & 3u) | ((q0.s1 & 3u) << 2) | ((q0.s2 & 3u) << 4) | ((q0.s3 & 3u) << 6) |
                                ((q0.s4 & 3u) << 8) | ((q0.s5 & 3u) << 10) | ((q0.s6 & 3u) << 12) | ((q0.s7 & 3u) << 14));
    const ushort lo1 = (ushort)((q1.s0 & 3u) | ((q1.s1 & 3u) << 2) | ((q1.s2 & 3u) << 4) | ((q1.s3 & 3u) << 6) |
                                ((q1.s4 & 3u) << 8) | ((q1.s5 & 3u) << 10) | ((q1.s6 & 3u) << 12) | ((q1.s7 & 3u) << 14));
    const uchar hi0 = (uchar)(((q0.s0 >> 2) & 1u) | (((q0.s1 >> 2) & 1u) << 1) | (((q0.s2 >> 2) & 1u) << 2) | (((q0.s3 >> 2) & 1u) << 3) |
                              (((q0.s4 >> 2) & 1u) << 4) | (((q0.s5 >> 2) & 1u) << 5) | (((q0.s6 >> 2) & 1u) << 6) | (((q0.s7 >> 2) & 1u) << 7));
    const uchar hi1 = (uchar)(((q1.s0 >> 2) & 1u) | (((q1.s1 >> 2) & 1u) << 1) | (((q1.s2 >> 2) & 1u) << 2) | (((q1.s3 >> 2) & 1u) << 3) |
                              (((q1.s4 >> 2) & 1u) << 4) | (((q1.s5 >> 2) & 1u) << 5) | (((q1.s6 >> 2) & 1u) << 6) | (((q1.s7 >> 2) & 1u) << 7));
    if (is_value) {
        intel_sub_group_block_write_us((global ushort*)dst, lo0);
        intel_sub_group_block_write_uc(dst + 32, hi0);
        intel_sub_group_block_write_us((global ushort*)(dst + 48), lo1);
        intel_sub_group_block_write_uc(dst + 80, hi1);
    } else {
        intel_sub_group_block_write_us2((global ushort*)dst, (ushort2)(lo0, lo1));
        intel_sub_group_block_write_uc2(dst + 64, (uchar2)(hi0, hi1));
    }
}
inline void q4mf_store_kv_4b(global uchar* dst, int is_value, int lane, uint8 q0, uint8 q1) {
    (void)is_value; (void)lane;
    const uint w0 = q0.s0 | (q0.s1 << 4) | (q0.s2 << 8) | (q0.s3 << 12) |
                    (q0.s4 << 16) | (q0.s5 << 20) | (q0.s6 << 24) | (q0.s7 << 28);
    const uint w1 = q1.s0 | (q1.s1 << 4) | (q1.s2 << 8) | (q1.s3 << 12) |
                    (q1.s4 << 16) | (q1.s5 << 20) | (q1.s6 << 24) | (q1.s7 << 28);
    intel_sub_group_block_write2((global uint*)dst, (uint2)(w0, w1));
}
inline uint q4mf_mag4_8_5b(uint8 q) {
    #define Q4MF_M5(X) (((X) & 16u) ? ((X) & 15u) : ((~(X)) & 15u))
    return Q4MF_M5(q.s0) | (Q4MF_M5(q.s1) << 4) | (Q4MF_M5(q.s2) << 8) | (Q4MF_M5(q.s3) << 12) |
           (Q4MF_M5(q.s4) << 16) | (Q4MF_M5(q.s5) << 20) | (Q4MF_M5(q.s6) << 24) | (Q4MF_M5(q.s7) << 28);
    #undef Q4MF_M5
}
inline uchar q4mf_s1_8_5b(uint8 q) {
    #define Q4MF_S5(X) (((X) >> 4) ^ 1u)
    return (uchar)(Q4MF_S5(q.s0) | (Q4MF_S5(q.s1) << 1) | (Q4MF_S5(q.s2) << 2) | (Q4MF_S5(q.s3) << 3) |
                   (Q4MF_S5(q.s4) << 4) | (Q4MF_S5(q.s5) << 5) | (Q4MF_S5(q.s6) << 6) | (Q4MF_S5(q.s7) << 7));
    #undef Q4MF_S5
}
inline void q4mf_store_kv_5b(global uchar* dst, int is_value, int lane, uint8 q0, uint8 q1) {
    (void)lane;
    const uint m0 = q4mf_mag4_8_5b(q0), m1 = q4mf_mag4_8_5b(q1);
    const uchar s0 = q4mf_s1_8_5b(q0), s1 = q4mf_s1_8_5b(q1);
    if (is_value) {
        intel_sub_group_block_write((global uint*)dst, m0);
        intel_sub_group_block_write_uc(dst + 64, s0);
        intel_sub_group_block_write((global uint*)(dst + 80), m1);
        intel_sub_group_block_write_uc(dst + 144, s1);
    } else {
        intel_sub_group_block_write2((global uint*)dst, (uint2)(m0, m1));
        intel_sub_group_block_write_uc2(dst + 128, (uchar2)(s0, s1));
    }
}

// =========================================================================
// 0b. Split-KV Stage 2 Reduce + Fused Inverse FWHT-256 (16 SGs parallel over D=256,
//     then SG 0 runs 1x FWHT-256 per Q head instead of 64x in stage1!).
//     Grid: (Hq, M, 1), Local: (256, 1, 1).
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_attn_gqa_stage2_mf(
    global const float* restrict mid_o,
    global const float* restrict mid_ml,
    global ushort* restrict out,
    const int Hq,
    const int D,
    const int num_splits
) {
    const int hq   = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const long ml_base = ((long)m * Hq + hq) * num_splits * 2;
    const long o_base  = ((long)m * Hq + hq) * num_splits * D;

    local float o_slm[256] __attribute__((aligned(64)));

    float local_m = -1e30f;
    for (int s0 = 0; s0 < num_splits; s0 += 16) {
        const int s = s0 + lane;
        if (s < num_splits) {
            const float l = mid_ml[ml_base + (long)s * 2 + 1];
            if (l > 0.0f) local_m = fmax(local_m, mid_ml[ml_base + (long)s * 2]);
        }
    }
    const float global_m = sub_group_reduce_max(local_m);
    const float LOG2E = 1.4426950408889634f;

    float total_l = 0.0f;
    float acc = 0.0f;
    for (int s0 = 0; s0 < num_splits; s0 += 16) {
        const int s = s0 + lane;
        float w_l = 0.0f, l_l = 0.0f;
        if (s < num_splits) {
            l_l = mid_ml[ml_base + (long)s * 2 + 1];
            if (l_l > 0.0f) {
                const float ms = mid_ml[ml_base + (long)s * 2];
                w_l = native_exp2((ms - global_m) * LOG2E);
            }
        }
        const int n = min(16, num_splits - s0);
        for (int j = 0; j < n; ++j) {
            const float w = intel_sub_group_shuffle(w_l, (uint)j);
            const float l = intel_sub_group_shuffle(l_l, (uint)j);
            if (l > 0.0f) {
                total_l = fma(l, w, total_l);
                acc = fma(mid_o[o_base + (long)(s0 + j) * D + lid], w, acc);
            }
        }
    }
    const float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    o_slm[lid] = acc * inv_l;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float8 ov0 = vload8(0, o_slm + lane * 8);
        float8 ov1 = vload8(0, o_slm + 128 + lane * 8);
        q4mf_fwht256_sg16(&ov0, &ov1, lane);
        global ushort* dst = out + ((long)m * Hq + hq) * D;
        q4mf_store_bf16_8(dst + lane * 8,       ov0);
        q4mf_store_bf16_8(dst + 128 + lane * 8, ov1);
    }
}

// Compute 0-byte Cauchy-Schwarz gain: for Q returns d_c* = clip(sqrt(g_k / max(g_q, 1e-4)), 0.25, 4.0);
// for K returns 1 / d_c* = clip(sqrt(max(g_q, 1e-4) / max(g_k, 1e-12)), 0.25, 4.0) (no vector division!).
// Reuses already-loaded (w0, w1) for the active side (Q or K) to halve norm-weight loads.
__attribute__((always_inline))
inline void q4mf_cs_gains(
    int is_q,
    float8 w_self0,
    float8 w_self1,
    global const ushort* restrict other_norm_w,
    int lane,
    float8* d0_out,
    float8* d1_out
) {
    const float8 w_oth0 = (float8)(1.0f) + q4mf_load_bf16_8(other_norm_w + lane * 8);
    const float8 w_oth1 = (float8)(1.0f) + q4mf_load_bf16_8(other_norm_w + 128 + lane * 8);
    const float8 wq0 = is_q ? w_self0 : w_oth0;
    const float8 wk0 = is_q ? w_oth0  : w_self0;
    const float8 wq1 = is_q ? w_self1 : w_oth1;
    const float8 wk1 = is_q ? w_oth1  : w_self1;

    float8 d0;
    #define CS_PAIR_COMP(C) { \
        float _qk = wq0.s##C * wq0.s##C; \
        float _kk = wk0.s##C * wk0.s##C; \
        float _qkp = intel_sub_group_shuffle_xor(_qk, 4u); \
        float _kkp = intel_sub_group_shuffle_xor(_kk, 4u); \
        float _gq = (lane < 8) ? sqrt(0.5f * (_qk + _qkp)) : fabs(wq0.s##C); \
        float _gk = (lane < 8) ? sqrt(0.5f * (_kk + _kkp)) : fabs(wk0.s##C); \
        float _dc = clamp(sqrt(_gk / fmax(_gq, 1e-4f)), 0.25f, 4.0f); \
        d0.s##C = is_q ? _dc : native_recip(_dc); \
    }
    CS_PAIR_COMP(0) CS_PAIR_COMP(1) CS_PAIR_COMP(2) CS_PAIR_COMP(3)
    CS_PAIR_COMP(4) CS_PAIR_COMP(5) CS_PAIR_COMP(6) CS_PAIR_COMP(7)
    #undef CS_PAIR_COMP

    float8 d1 = clamp(sqrt(fabs(wk1) / fmax(fabs(wq1), (float8)(1e-4f))), (float8)(0.25f), (float8)(4.0f));
    *d0_out = d0;
    *d1_out = is_q ? d1 : native_recip(d1);
}

// Apply partial RoPE (dims 0..63, pairs (i, i+32)) in-register across lane 0..3 <-> lane 4..7.
__attribute__((always_inline))
inline void q4mf_partial_rope(
    float8* v0,
    int lane,
    int is_mrope,
    int kv_pos,
    global const int* restrict mrope_pos,
    int m,
    global const float* restrict inv_freq
) {
    float8 x = *v0;
    float8 p;
    p.s0 = intel_sub_group_shuffle_xor(x.s0, 4u);
    p.s1 = intel_sub_group_shuffle_xor(x.s1, 4u);
    p.s2 = intel_sub_group_shuffle_xor(x.s2, 4u);
    p.s3 = intel_sub_group_shuffle_xor(x.s3, 4u);
    p.s4 = intel_sub_group_shuffle_xor(x.s4, 4u);
    p.s5 = intel_sub_group_shuffle_xor(x.s5, 4u);
    p.s6 = intel_sub_group_shuffle_xor(x.s6, 4u);
    p.s7 = intel_sub_group_shuffle_xor(x.s7, 4u);

    if (lane < 8) {
        const int pair_base = (lane & 3) * 8;
        const int is_hi = (lane >= 4);
        #define MF_ROPE_LANE(J) { \
            const int _fi = pair_base + (J); \
            const int _rp = is_mrope ? mrope_pos[m * 3 + (_fi % 3)] : kv_pos; \
            const float _ang = (float)_rp * inv_freq[_fi]; \
            const float _cs = cos(_ang); \
            const float _sn = sin(_ang); \
            const float _lo = is_hi ? p.s##J : x.s##J; \
            const float _hi = is_hi ? x.s##J : p.s##J; \
            x.s##J = is_hi ? fma(_hi, _cs, _lo * _sn) : fma(_lo, _cs, -_hi * _sn); \
        }
        MF_ROPE_LANE(0) MF_ROPE_LANE(1) MF_ROPE_LANE(2) MF_ROPE_LANE(3)
        MF_ROPE_LANE(4) MF_ROPE_LANE(5) MF_ROPE_LANE(6) MF_ROPE_LANE(7)
        #undef MF_ROPE_LANE
    }
    *v0 = x;
}

// SLM stride in uints (padded by +2 for unaligned 3b/5b word shifts) & cooperative global load/stage macros.
#define Q4MF_SLM_UINTS_2    20
#define Q4MF_SLM_UINTS_s4d2 20
#define Q4MF_SLM_UINTS_3    24
#define Q4MF_SLM_UINTS_4    36
#define Q4MF_SLM_UINTS_5    40

#define Q4MF_ISSUE_s4d2 Q4MF_ISSUE_2
#define Q4MF_STAGE_s4d2 Q4MF_STAGE_2
#define Q4MF_STAGE_TO_s4d2 Q4MF_STAGE_TO_2

#define Q4MF_ISSUE_2(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint K_IN0 = intel_sub_group_block_read((global const uint*)(K_cache + (SO) * 64)); \
    const uint K_IN1 = 0u, K_IN2 = 0u; \
    const uint V_IN0 = intel_sub_group_block_read((global const uint*)(V_cache + (SO) * 64)); \
    const uint V_IN1 = 0u, V_IN2 = 0u;
#define Q4MF_STAGE_2(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    Q4MF_STAGE_TO_2(k_slm, v_slm, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2)
#define Q4MF_STAGE_TO_2(KSLM, VSLM, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    (KSLM)[(BUF)][sg][lane] = K_IN0; \
    (VSLM)[(BUF)][sg][lane] = V_IN0;

#define Q4MF_ISSUE_3(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint K_IN0 = intel_sub_group_block_read((global const uint*)(K_cache + (SO) * 96)); \
    const uint K_IN1 = (uint)intel_sub_group_block_read_us((global const ushort*)(K_cache + (SO) * 96 + 64)); \
    const uint K_IN2 = 0u; \
    const uint V_IN0 = intel_sub_group_block_read((global const uint*)(V_cache + (SO) * 96)); \
    const uint V_IN1 = (uint)intel_sub_group_block_read_us((global const ushort*)(V_cache + (SO) * 96 + 64)); \
    const uint V_IN2 = 0u;
#define Q4MF_STAGE_3(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    Q4MF_STAGE_TO_3(k_slm, v_slm, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2)
#define Q4MF_STAGE_TO_3(KSLM, VSLM, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    (KSLM)[(BUF)][sg][lane] = K_IN0; \
    ((local ushort*)((KSLM)[(BUF)][sg] + 16))[lane] = (ushort)K_IN1; \
    (VSLM)[(BUF)][sg][lane] = V_IN0; \
    ((local ushort*)((VSLM)[(BUF)][sg] + 16))[lane] = (ushort)V_IN1;

#define Q4MF_ISSUE_4(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint2 _kp = intel_sub_group_block_read2((global const uint*)(K_cache + (SO) * 128)); \
    const uint2 _vp = intel_sub_group_block_read2((global const uint*)(V_cache + (SO) * 128)); \
    const uint K_IN0 = _kp.s0, K_IN1 = _kp.s1, K_IN2 = 0u; \
    const uint V_IN0 = _vp.s0, V_IN1 = _vp.s1, V_IN2 = 0u;
#define Q4MF_STAGE_4(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    Q4MF_STAGE_TO_4(k_slm, v_slm, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2)
#define Q4MF_STAGE_TO_4(KSLM, VSLM, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    (KSLM)[(BUF)][sg][     lane] = K_IN0; \
    (KSLM)[(BUF)][sg][16 + lane] = K_IN1; \
    (VSLM)[(BUF)][sg][     lane] = V_IN0; \
    (VSLM)[(BUF)][sg][16 + lane] = V_IN1;

#define Q4MF_ISSUE_4_s4d2(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint2 _kp = intel_sub_group_block_read2((global const uint*)(K_cache + (SO) * 128)); \
    const uint K_IN0 = _kp.s0, K_IN1 = _kp.s1, K_IN2 = 0u; \
    const uint V_IN0 = intel_sub_group_block_read((global const uint*)(V_cache + (SO) * 64)); \
    const uint V_IN1 = 0u, V_IN2 = 0u;
#define Q4MF_STAGE_4_s4d2(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    Q4MF_STAGE_TO_4_s4d2(k_slm, v_slm, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2)
#define Q4MF_STAGE_TO_4_s4d2(KSLM, VSLM, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    (KSLM)[(BUF)][sg][     lane] = K_IN0; \
    (KSLM)[(BUF)][sg][16 + lane] = K_IN1; \
    (VSLM)[(BUF)][sg][     lane] = V_IN0;

#define Q4MF_ISSUE_5(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint2 _kp = intel_sub_group_block_read2((global const uint*)(K_cache + (SO) * 160)); \
    const uint  K_IN2 = (uint)intel_sub_group_block_read_us((global const ushort*)(K_cache + (SO) * 160 + 128)); \
    const uint2 _vp = intel_sub_group_block_read2((global const uint*)(V_cache + (SO) * 160)); \
    const uint  V_IN2 = (uint)intel_sub_group_block_read_us((global const ushort*)(V_cache + (SO) * 160 + 128)); \
    const uint K_IN0 = _kp.s0, K_IN1 = _kp.s1; \
    const uint V_IN0 = _vp.s0, V_IN1 = _vp.s1;
#define Q4MF_STAGE_5(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    Q4MF_STAGE_TO_5(k_slm, v_slm, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2)
#define Q4MF_STAGE_TO_5(KSLM, VSLM, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    (KSLM)[(BUF)][sg][     lane] = K_IN0; \
    (KSLM)[(BUF)][sg][16 + lane] = K_IN1; \
    ((local ushort*)((KSLM)[(BUF)][sg] + 32))[lane] = (ushort)K_IN2; \
    (VSLM)[(BUF)][sg][     lane] = V_IN0; \
    (VSLM)[(BUF)][sg][16 + lane] = V_IN1; \
    ((local ushort*)((VSLM)[(BUF)][sg] + 32))[lane] = (ushort)V_IN2;

#define Q4MF_PRE_KT 2048
#define Q4MF_PRE_VT 2048
#define Q4MF_PRE_XT 2048

inline int q4mf_pre_tile_token(const int J, const int lane, const int is_sparse, const int k_end,
                               const int n_main, const int tail_min, const int tail_span) {
    if (!is_sparse) {
        const int t = J * 16 + lane;
        return (t < k_end) ? t : -1;
    }
    return (J == n_main && lane < tail_span) ? (tail_min + lane) : -1;
}

inline uint q4mf_pre_tile_mask(const int J, const int tl, const int is_sparse, const int8 pr, const int pos_min) {
    if (!is_sparse) {
        if (J * 16 + 15 <= pos_min) return 0xFFu;
        if (tl < 0) return 0u;
        return (uint)(tl <= pr.s0)        | ((uint)(tl <= pr.s1) << 1) | ((uint)(tl <= pr.s2) << 2) |
               ((uint)(tl <= pr.s3) << 3) | ((uint)(tl <= pr.s4) << 4) | ((uint)(tl <= pr.s5) << 5) |
               ((uint)(tl <= pr.s6) << 6) | ((uint)(tl <= pr.s7) << 7);
    }
    if (tl < 0) return 0u;
    uint am = 0u;
    #define Q4MF_TAIL_BIT(R) { \
        const int _q4ts = ((pr.s##R + 1) >> 2) * 4; \
        if (pr.s##R >= 0 && tl >= _q4ts && tl <= pr.s##R) am |= (1u << (R)); \
    }
    Q4MF_TAIL_BIT(0) Q4MF_TAIL_BIT(1) Q4MF_TAIL_BIT(2) Q4MF_TAIL_BIT(3)
    Q4MF_TAIL_BIT(4) Q4MF_TAIL_BIT(5) Q4MF_TAIL_BIT(6) Q4MF_TAIL_BIT(7)
    #undef Q4MF_TAIL_BIT
    return am;
}

// Per-bit-width aligned/coalesced global load, zero-SLM (2b/s4d2) or SLM (3b/4b/5b) LUT & unpack macros for XMX prefill.
#define Q4MF_LUT_DECL_2(LUT, LID) \
    const uint LUT = (uint)f32_to_bf16(kMfCb2[lane & 3]) | ((uint)f32_to_bf16(kMfCb2[lane >> 2]) << 16);
#define Q4MF_LUT_DECL_s4d2(LUT, LID) \
    const uint2 LUT = (uint2)( \
        (uint)f32_to_bf16(kMfS4dShapes[lane].x) | ((uint)f32_to_bf16(kMfS4dShapes[lane].y) << 16), \
        (uint)f32_to_bf16(kMfS4dShapes[lane].z) | ((uint)f32_to_bf16(kMfS4dShapes[lane].w) << 16));
#define Q4MF_LUT_DECL_3(LUT, LID) \
    local uint LUT[1024] __attribute__((aligned(64))); \
    { \
        const ushort _cb = f32_to_bf16(kMfCb3[lane & 7]); \
        const int _b0 = sg * 4; \
        const uint4 _w = (uint4)( \
            (uint)sub_group_broadcast(_cb, ((_b0+0) & 3) | (((_b0+0) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+0) >> 2) & 3) | (((_b0+0) >> 3) & 4)) << 16), \
            (uint)sub_group_broadcast(_cb, ((_b0+1) & 3) | (((_b0+1) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+1) >> 2) & 3) | (((_b0+1) >> 3) & 4)) << 16), \
            (uint)sub_group_broadcast(_cb, ((_b0+2) & 3) | (((_b0+2) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+2) >> 2) & 3) | (((_b0+2) >> 3) & 4)) << 16), \
            (uint)sub_group_broadcast(_cb, ((_b0+3) & 3) | (((_b0+3) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+3) >> 2) & 3) | (((_b0+3) >> 3) & 4)) << 16)); \
        intel_sub_group_block_write4((LUT) + sg * 64, _w); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE);
#define Q4MF_LUT_DECL_4(LUT, LID) \
    local uint LUT[4096] __attribute__((aligned(64))); \
    Q4MF_LUT_FILL_4(LUT) \
    barrier(CLK_LOCAL_MEM_FENCE);
// Fills the 4096-word BF16 pair LUT; subgroups 0..15 each write 256 words.
#define Q4MF_LUT_FILL_4(LUT) \
    { \
        const ushort _cb = f32_to_bf16(kMfCb4[lane]); \
        const uint _hi = (uint)sub_group_broadcast(_cb, sg) << 16; \
        intel_sub_group_block_write8((LUT) + sg * 256, (uint8)( \
            (uint)sub_group_broadcast(_cb, 0) | _hi, (uint)sub_group_broadcast(_cb, 1) | _hi, \
            (uint)sub_group_broadcast(_cb, 2) | _hi, (uint)sub_group_broadcast(_cb, 3) | _hi, \
            (uint)sub_group_broadcast(_cb, 4) | _hi, (uint)sub_group_broadcast(_cb, 5) | _hi, \
            (uint)sub_group_broadcast(_cb, 6) | _hi, (uint)sub_group_broadcast(_cb, 7) | _hi)); \
        intel_sub_group_block_write8((LUT) + sg * 256 + 128, (uint8)( \
            (uint)sub_group_broadcast(_cb, 8) | _hi, (uint)sub_group_broadcast(_cb, 9) | _hi, \
            (uint)sub_group_broadcast(_cb, 10) | _hi, (uint)sub_group_broadcast(_cb, 11) | _hi, \
            (uint)sub_group_broadcast(_cb, 12) | _hi, (uint)sub_group_broadcast(_cb, 13) | _hi, \
            (uint)sub_group_broadcast(_cb, 14) | _hi, (uint)sub_group_broadcast(_cb, 15) | _hi)); \
    }
#define Q4MF_LUT_DECL_5(LUT, LID) \
    local uint LUT[4096] __attribute__((aligned(64))); \
    { \
        const ushort _cb = f32_to_bf16(kMfCb5[16 + lane]); \
        const uint _hi = (uint)sub_group_broadcast(_cb, sg) << 16; \
        intel_sub_group_block_write8((LUT) + sg * 256, (uint8)( \
            (uint)sub_group_broadcast(_cb, 0) | _hi, (uint)sub_group_broadcast(_cb, 1) | _hi, \
            (uint)sub_group_broadcast(_cb, 2) | _hi, (uint)sub_group_broadcast(_cb, 3) | _hi, \
            (uint)sub_group_broadcast(_cb, 4) | _hi, (uint)sub_group_broadcast(_cb, 5) | _hi, \
            (uint)sub_group_broadcast(_cb, 6) | _hi, (uint)sub_group_broadcast(_cb, 7) | _hi)); \
        intel_sub_group_block_write8((LUT) + sg * 256 + 128, (uint8)( \
            (uint)sub_group_broadcast(_cb, 8) | _hi, (uint)sub_group_broadcast(_cb, 9) | _hi, \
            (uint)sub_group_broadcast(_cb, 10) | _hi, (uint)sub_group_broadcast(_cb, 11) | _hi, \
            (uint)sub_group_broadcast(_cb, 12) | _hi, (uint)sub_group_broadcast(_cb, 13) | _hi, \
            (uint)sub_group_broadcast(_cb, 14) | _hi, (uint)sub_group_broadcast(_cb, 15) | _hi)); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define Q4MF_PRE_K_STORE_IMPL(KDST, TL_K, DEC8) { \
    uint8 _kraw = (uint8)(0u); \
    if ((TL_K) >= 4) { _kraw = DEC8; } \
    else if ((TL_K) >= 0) { _kraw = vload8(0, (global const uint*)(k_sink + ((long)(TL_K) * Hkv + hk) * 256 + sg * 16)); } \
    intel_sub_group_block_write8((KDST), _kraw); \
}
#define Q4MF_PRE_V_STORE_IMPL(DST, TA, TB, DEC_A, DEC_B) { \
    uint4 _pa, _pb; \
    if ((TA) >= 4 && (TB) >= 4) { \
        _pa = DEC_A; _pb = DEC_B; \
    } else { \
        _pa = ((TA) >= 0 && (TA) < 4) ? vload4(0, (global const uint*)(v_sink + ((long)(TA) * Hkv + hk) * 256 + vh * 128 + lane * 8)) : (((TA) >= 4) ? (DEC_A) : (uint4)(0u)); \
        _pb = ((TB) >= 0 && (TB) < 4) ? vload4(0, (global const uint*)(v_sink + ((long)(TB) * Hkv + hk) * 256 + vh * 128 + lane * 8)) : (((TB) >= 4) ? (DEC_B) : (uint4)(0u)); \
    } \
    q4mf_store_v_pairs_from_u4((DST), _pa, _pb); \
}

#define Q4MF_PRE_K_DECL_2(SG) uint kr = 0u; global const uchar* kc = k_cache + (long)hk * 64 + (SG) * 4;
#define Q4MF_PRE_K_LOAD_2(TL) if ((TL) >= 4) kr = *((global const uint*)(kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok_k));
#define Q4MF_PRE_K_STORE_2(KDST, TL_K, LUT) Q4MF_PRE_K_STORE_IMPL(KDST, TL_K, ((uint8)( \
    intel_sub_group_shuffle((LUT), (kr >>  0) & 15u), intel_sub_group_shuffle((LUT), (kr >>  4) & 15u), \
    intel_sub_group_shuffle((LUT), (kr >>  8) & 15u), intel_sub_group_shuffle((LUT), (kr >> 12) & 15u), \
    intel_sub_group_shuffle((LUT), (kr >> 16) & 15u), intel_sub_group_shuffle((LUT), (kr >> 20) & 15u), \
    intel_sub_group_shuffle((LUT), (kr >> 24) & 15u), intel_sub_group_shuffle((LUT), (kr >> 28) & 15u))))
#define Q4MF_PRE_V_DECL_2(VH) ushort va = 0, vb = 0; global const uchar* vc = v_cache + (long)hk * 64 + (VH) * 32;
#define Q4MF_PRE_V_LOAD_A_2(TK) if ((TK) >= 4) va = intel_sub_group_block_read_us((global const ushort*)(vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok_v));
#define Q4MF_PRE_V_LOAD_B_2(TK) if ((TK) >= 4) vb = intel_sub_group_block_read_us((global const ushort*)(vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok_v));
#define Q4MF_PRE_V_DEC2(V, LUT) ((uint4)( \
    intel_sub_group_shuffle((LUT), ((uint)(V) >>  0) & 15u), intel_sub_group_shuffle((LUT), ((uint)(V) >>  4) & 15u), \
    intel_sub_group_shuffle((LUT), ((uint)(V) >>  8) & 15u), intel_sub_group_shuffle((LUT), ((uint)(V) >> 12) & 15u)))
#define Q4MF_PRE_V_STORE_2(DST, TA, TB, LUT) Q4MF_PRE_V_STORE_IMPL(DST, TA, TB, Q4MF_PRE_V_DEC2(va, LUT), Q4MF_PRE_V_DEC2(vb, LUT))

#define Q4MF_PRE_K_DECL_s4d2(SG) Q4MF_PRE_K_DECL_2(SG)
#define Q4MF_PRE_K_LOAD_s4d2(TL) Q4MF_PRE_K_LOAD_2(TL)
inline uint8 q4mf_pre_k_dec_s4d2(uint kr, uint2 sh_lut) {
    const uint2 a = q4mf_dec4_s4d2_u2((kr >>  0) & 255u, sh_lut);
    const uint2 b = q4mf_dec4_s4d2_u2((kr >>  8) & 255u, sh_lut);
    const uint2 c = q4mf_dec4_s4d2_u2((kr >> 16) & 255u, sh_lut);
    const uint2 d = q4mf_dec4_s4d2_u2((kr >> 24) & 255u, sh_lut);
    return (uint8)(a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y);
}
inline uint4 q4mf_pre_v_dec_s4d2(ushort v, uint2 sh_lut) {
    const uint2 a = q4mf_dec4_s4d2_u2((uint)v & 255u, sh_lut);
    const uint2 b = q4mf_dec4_s4d2_u2(((uint)v >> 8) & 255u, sh_lut);
    return (uint4)(a.x, a.y, b.x, b.y);
}
#define Q4MF_PRE_K_STORE_s4d2(KDST, TL_K, LUT) Q4MF_PRE_K_STORE_IMPL(KDST, TL_K, q4mf_pre_k_dec_s4d2(kr, (LUT)))
#define Q4MF_PRE_V_DECL_s4d2(VH) Q4MF_PRE_V_DECL_2(VH)
#define Q4MF_PRE_V_LOAD_A_s4d2(TK) Q4MF_PRE_V_LOAD_A_2(TK)
#define Q4MF_PRE_V_LOAD_B_s4d2(TK) Q4MF_PRE_V_LOAD_B_2(TK)
#define Q4MF_PRE_V_STORE_s4d2(DST, TA, TB, LUT) Q4MF_PRE_V_STORE_IMPL(DST, TA, TB, q4mf_pre_v_dec_s4d2(va, (LUT)), q4mf_pre_v_dec_s4d2(vb, (LUT)))

#define Q4MF_P3_IDX(LO, HI, J) (((((LO) >> ((J) * 4)) & 15u) | ((((HI) >> ((J) * 2)) & 3u) << 4)) << 4)
#define Q4MF_PRE_K_DECL_3(SG) uint kr_lo = 0u, kr_hi = 0u; global const uchar* kc = k_cache + (long)hk * 96;
#define Q4MF_PRE_K_LOAD_3(TL) if ((TL) >= 4) { global const uchar* _kp = kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok_k; kr_lo = *((global const uint*)(_kp + sg * 4)); kr_hi = (uint)(*((global const ushort*)(_kp + 64 + sg * 2))); }
#define Q4MF_PRE_K_STORE_3(KDST, TL_K, LUT) Q4MF_PRE_K_STORE_IMPL(KDST, TL_K, ((uint8)( \
    (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 0) + lane], (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 1) + lane], (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 2) + lane], (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 3) + lane], \
    (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 4) + lane], (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 5) + lane], (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 6) + lane], (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 7) + lane])))
#define Q4MF_PRE_V_DECL_3(VH) uint vab_lo = 0u, vab_hi = 0u; global const uchar* vc = v_cache + (long)hk * 96 + (VH) * 48;
#define Q4MF_PRE_V_LOAD_A_3(TK) if ((TK) >= 4) { global const uchar* _vp = vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok_v; vab_lo = (uint)intel_sub_group_block_read_us((global const ushort*)_vp); vab_hi = (uint)intel_sub_group_block_read_uc(_vp + 32); }
#define Q4MF_PRE_V_LOAD_B_3(TK) if ((TK) >= 4) { global const uchar* _vp = vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok_v; vab_lo = (vab_lo & 0xFFFFu) | ((uint)intel_sub_group_block_read_us((global const ushort*)_vp) << 16); vab_hi = (vab_hi & 0xFFu) | ((uint)intel_sub_group_block_read_uc(_vp + 32) << 8); }
#define Q4MF_PRE_V_DEC3(LO, HI, LUT) ((uint4)((LUT)[Q4MF_P3_IDX(LO, HI, 0) + lane], (LUT)[Q4MF_P3_IDX(LO, HI, 1) + lane], (LUT)[Q4MF_P3_IDX(LO, HI, 2) + lane], (LUT)[Q4MF_P3_IDX(LO, HI, 3) + lane]))
#define Q4MF_PRE_V_STORE_3(DST, TA, TB, LUT) { \
    const uint _al = vab_lo & 0xFFFFu, _ah = vab_hi & 0xFFu, _bl = vab_lo >> 16, _bh = (vab_hi >> 8) & 0xFFu; \
    Q4MF_PRE_V_STORE_IMPL(DST, TA, TB, Q4MF_PRE_V_DEC3(_al, _ah, LUT), Q4MF_PRE_V_DEC3(_bl, _bh, LUT)) \
}

#define Q4MF_PRE_K_DECL_4(SG) uint2 kr = (uint2)(0u); global const uchar* kc = k_cache + (long)hk * 128 + (SG) * 8;
#define Q4MF_PRE_K_LOAD_4(TL) if ((TL) >= 4) kr = vload2(0, (global const uint*)(kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok_k));
#define Q4MF_PRE_K_STORE_4(KDST, TL_K, LUT) Q4MF_PRE_K_STORE_IMPL(KDST, TL_K, ((uint8)( \
    (LUT)[((kr.s0 <<  4) & 0xFF0u) + lane], (LUT)[((kr.s0 >>  4) & 0xFF0u) + lane], (LUT)[((kr.s0 >> 12) & 0xFF0u) + lane], (LUT)[((kr.s0 >> 20) & 0xFF0u) + lane], \
    (LUT)[((kr.s1 <<  4) & 0xFF0u) + lane], (LUT)[((kr.s1 >>  4) & 0xFF0u) + lane], (LUT)[((kr.s1 >> 12) & 0xFF0u) + lane], (LUT)[((kr.s1 >> 20) & 0xFF0u) + lane])))
#define Q4MF_PRE_V_DECL_4(VH) uint va = 0u, vb = 0u; global const uchar* vc = v_cache + (long)hk * 128 + (VH) * 64;
#define Q4MF_PRE_V_LOAD_A_4(TK) if ((TK) >= 4) va = intel_sub_group_block_read((global const uint*)(vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok_v));
#define Q4MF_PRE_V_LOAD_B_4(TK) if ((TK) >= 4) vb = intel_sub_group_block_read((global const uint*)(vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok_v));
#define Q4MF_PRE_V_DEC4(V, LUT) ((uint4)((LUT)[(((V) << 4) & 0xFF0u) + lane], (LUT)[(((V) >> 4) & 0xFF0u) + lane], (LUT)[(((V) >> 12) & 0xFF0u) + lane], (LUT)[(((V) >> 20) & 0xFF0u) + lane]))
#define Q4MF_PRE_V_STORE_4(DST, TA, TB, LUT) Q4MF_PRE_V_STORE_IMPL(DST, TA, TB, Q4MF_PRE_V_DEC4(va, LUT), Q4MF_PRE_V_DEC4(vb, LUT))

#define Q4MF_PRE_K_DECL_5(SG) uint2 kr_m = (uint2)(0u); uint kr_s = 0u; global const uchar* kc = k_cache + (long)hk * 160;
#define Q4MF_PRE_K_LOAD_5(TL) if ((TL) >= 4) { global const uchar* _kp = kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok_k; kr_m = vload2(0, (global const uint*)(_kp + sg * 8)); kr_s = (uint)(*((global const ushort*)(_kp + 128 + sg * 2))); }
#define Q4MF_PRE_K_STORE_5(KDST, TL_K, LUT) Q4MF_PRE_K_STORE_IMPL(KDST, TL_K, ((uint8)( \
    q4mf_dec_k_5b_s((kr_m.s0 >>  0) & 255u, kr_s, 0, (LUT), lane), q4mf_dec_k_5b_s((kr_m.s0 >>  8) & 255u, kr_s, 1, (LUT), lane), \
    q4mf_dec_k_5b_s((kr_m.s0 >> 16) & 255u, kr_s, 2, (LUT), lane), q4mf_dec_k_5b_s((kr_m.s0 >> 24) & 255u, kr_s, 3, (LUT), lane), \
    q4mf_dec_k_5b_s((kr_m.s1 >>  0) & 255u, kr_s, 4, (LUT), lane), q4mf_dec_k_5b_s((kr_m.s1 >>  8) & 255u, kr_s, 5, (LUT), lane), \
    q4mf_dec_k_5b_s((kr_m.s1 >> 16) & 255u, kr_s, 6, (LUT), lane), q4mf_dec_k_5b_s((kr_m.s1 >> 24) & 255u, kr_s, 7, (LUT), lane))))
#define Q4MF_PRE_V_DECL_5(VH) uint va_m = 0u, vb_m = 0u, vab_s = 0u; global const uchar* vc = v_cache + (long)hk * 160 + (VH) * 80;
#define Q4MF_PRE_V_LOAD_A_5(TK) if ((TK) >= 4) { global const uchar* _vp = vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok_v; va_m = intel_sub_group_block_read((global const uint*)_vp); vab_s = (uint)intel_sub_group_block_read_uc(_vp + 64); }
#define Q4MF_PRE_V_LOAD_B_5(TK) if ((TK) >= 4) { global const uchar* _vp = vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok_v; vb_m = intel_sub_group_block_read((global const uint*)_vp); vab_s = (vab_s & 0xFFu) | ((uint)intel_sub_group_block_read_uc(_vp + 64) << 8); }
#define Q4MF_PRE_V_DEC5(M, S, LUT) ((uint4)(q4mf_dec_k_5b_s(((M) >> 0) & 255u, S, 0, (LUT), lane), q4mf_dec_k_5b_s(((M) >> 8) & 255u, S, 1, (LUT), lane), q4mf_dec_k_5b_s(((M) >> 16) & 255u, S, 2, (LUT), lane), q4mf_dec_k_5b_s(((M) >> 24) & 255u, S, 3, (LUT), lane)))
#define Q4MF_PRE_V_STORE_5(DST, TA, TB, LUT) { \
    const uint _as = vab_s & 0xFFu, _bs = (vab_s >> 8) & 0xFFu; \
    Q4MF_PRE_V_STORE_IMPL(DST, TA, TB, Q4MF_PRE_V_DEC5(va_m, _as, LUT), Q4MF_PRE_V_DEC5(vb_m, _bs, LUT)) \
}

#define Q4MF_TILE(J, TOK, AM) { \
    const int _q4j = (J); \
    if (is_sparse && _q4j < n_main) { \
        if ((_q4j & 3) == 0) { \
            gw = gw_nxt; mw = mw_nxt; \
            const int _q4n = _q4j * 4 + 16; \
            if (_q4n < n_union) { \
                gw_nxt = intel_sub_group_block_read((global const uint*)ug + _q4n); \
                mw_nxt = intel_sub_group_block_read_uc(um + _q4n); \
            } \
        } \
        const uint _q4ix = (uint)(((_q4j & 3) << 2) + (lane >> 2)); \
        const uint _q4g  = intel_sub_group_shuffle(gw, _q4ix); \
        const uint _q4m  = (uint)intel_sub_group_shuffle(mw, _q4ix); \
        const int  _q4ok = (_q4j * 4 + (lane >> 2)) < n_union; \
        TOK = _q4ok ? (int)(_q4g << 2) + (lane & 3) : -1; \
        AM  = _q4ok ? _q4m : 0u; \
    } else { \
        TOK = q4mf_pre_tile_token(_q4j, lane, is_sparse, k_end, n_main, tail_min, tail_span); \
        AM  = q4mf_pre_tile_mask(_q4j, TOK, is_sparse, pr, pos_min); \
    } \
}
#define Q4MF_SCALE(S, TL) (((TL) >= 4) ? (S)[(ulong)(uint)(TL) * (ulong)(uint)Hkv + hk] : (((TL) >= 0) ? 1.0f : 0.0f))
#define Q4MF_STORE_K_LUT(BITS, B, TL_K, LUT) \
    Q4MF_PRE_K_STORE_##BITS(k_slm + (B) * Q4MF_PRE_KT + sg * 128, (TL_K), (LUT))
#define Q4MF_STORE_K(BITS, B, TL_K) Q4MF_STORE_K_LUT(BITS, B, TL_K, lut_slm)
#define Q4MF_LOAD_V(BITS, TL) { \
    ta_cur = sub_group_broadcast((TL), 2 * vp); \
    tb_cur = sub_group_broadcast((TL), 2 * vp + 1); \
    Q4MF_PRE_V_LOAD_A_##BITS(ta_cur) \
    Q4MF_PRE_V_LOAD_B_##BITS(tb_cur) \
}
#define Q4MF_STORE_V_LUT(BITS, B, TA, TB, LUT) { \
    local uint* _vdst = v_slm + (B) * Q4MF_PRE_VT + vh * 1024 + (lane >> 1) * 128 + vp * 16 + (lane & 1) * 8; \
    Q4MF_PRE_V_STORE_##BITS(_vdst, (TA), (TB), (LUT)) \
}
#define Q4MF_STORE_V(BITS, B, TA, TB) Q4MF_STORE_V_LUT(BITS, B, TA, TB, lut_slm)
#define Q4MF_EPI_STAGE_BF16(R) if ((R) < q_cnt) { \
    const float _l = sub_group_reduce_add(lp.s##R); \
    const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; \
    local ushort* _wp = ((local ushort*)fwht_u_slm) + (gqa_h * 8 + (R)) * 256 + dh * 128; \
    intel_sub_group_block_write_us8(_wp, (ushort8)( \
        f32_to_bf16(o0.s##R * _i), f32_to_bf16(o1.s##R * _i), f32_to_bf16(o2.s##R * _i), f32_to_bf16(o3.s##R * _i), \
        f32_to_bf16(o4.s##R * _i), f32_to_bf16(o5.s##R * _i), f32_to_bf16(o6.s##R * _i), f32_to_bf16(o7.s##R * _i))); \
}
#define Q4MF_EPI_STORE_BF16(R) if ((R) < q_cnt) { \
    local const ushort* _rp = ((local const ushort*)fwht_u_slm) + (gqa_h * 8 + (R)) * 256; \
    const uint4 _pk0 = vload4(0, (local const uint*)(_rp + lane * 8)); \
    const uint4 _pk1 = vload4(0, (local const uint*)(_rp + 128 + lane * 8)); \
    float8 _v0 = q4mf_bf16pairs_to_f8(_pk0.x, _pk0.y, _pk0.z, _pk0.w); \
    float8 _v1 = q4mf_bf16pairs_to_f8(_pk1.x, _pk1.y, _pk1.z, _pk1.w); \
    q4mf_fwht256_sg16(&_v0, &_v1, lane); \
    global ushort* _dst = out_direct + ((long)(m0 + (R)) * Hq + hq) * 256; \
    q4mf_store_bf16_8(_dst + lane * 8, _v0); \
    q4mf_store_bf16_8(_dst + 128 + lane * 8, _v1); \
}

#define Q4MF_ONLINE_SOFTMAX(SC, VS) \
    if ((SC) > m_max) { \
        const float _al = native_exp2(m_max - (SC)); \
        ov0 = fma(vf0, (float8)(VS), ov0 * _al); \
        ov1 = fma(vf1, (float8)(VS), ov1 * _al); \
        l_sum = fma(l_sum, _al, 1.0f); \
        m_max = (SC); \
    } else { \
        const float _bt = native_exp2((SC) - m_max); \
        const float _pv = _bt * (VS); \
        ov0 = fma(vf0, (float8)(_pv), ov0); \
        ov1 = fma(vf1, (float8)(_pv), ov1); \
        l_sum += _bt; \
    }

#define Q4MF_LOAD_SINK_KV(KSK, VSK, SLOT) { \
    const long _so = ((long)(SLOT) * Hkv + hkv) * 256; \
    kf0 = q4mf_load_bf16_8((KSK) + _so + lane * 8); \
    kf1 = q4mf_load_bf16_8((KSK) + _so + 128 + lane * 8); \
    vf0 = q4mf_load_bf16_8((VSK) + _so + lane * 8); \
    vf1 = q4mf_load_bf16_8((VSK) + _so + 128 + lane * 8); \
}

#define Q4MF_SPARSE_NEXT2(TP_OUT, NTOK_OUT) { \
    int _nt = 0, _grps = 0; \
    while (bi < nb && _grps < 2) { \
        const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
        ++bi; \
        if (_g == -1) continue; \
        const int _bp = (_g == -2) ? tail_start : (_g << 2); \
        const int _gl = (_g == -2) ? tail_len : 4; \
        if (sg >= _nt && sg < _nt + _gl) (TP_OUT) = _bp + (sg - _nt); \
        _nt += _gl; \
        ++_grps; \
    } \
    (NTOK_OUT) = _nt; \
}

#define Q4MF_MS_LOAD_PTRS(KC, VC, KS, VS, KSK, VSK) \
    const int _ms_m = (int)get_group_id(2); \
    global const uchar*  KC  = (global const uchar*)k_ptrs[_ms_m]; \
    global const uchar*  VC  = (global const uchar*)v_ptrs[_ms_m]; \
    global const float*  KS  = (global const float*)ks_ptrs[_ms_m]; \
    global const float*  VS  = (global const float*)vs_ptrs[_ms_m]; \
    global const ushort* KSK = (global const ushort*)ksink_ptrs[_ms_m]; \
    global const ushort* VSK = (global const ushort*)vsink_ptrs[_ms_m];

#define Q4MF_DEC_LUT_KV_DECL_2      Q4MF_DEC_LUT_DECL_2(dec_lut_k)
#define Q4MF_DEC_LUT_KV_DECL_s4d2   Q4MF_DEC_LUT_DECL_s4d2(dec_lut_k)
#define Q4MF_DEC_LUT_KV_DECL_3      Q4MF_DEC_LUT_DECL_3(dec_lut_k)
#define Q4MF_DEC_LUT_KV_DECL_4      Q4MF_DEC_LUT_DECL_4(dec_lut_k)
#define Q4MF_DEC_LUT_KV_DECL_5      Q4MF_DEC_LUT_DECL_5(dec_lut_k)
#define Q4MF_DEC_LUT_KV_DECL_4_s4d2 Q4MF_DEC_LUT_DECL_4(dec_lut_k) Q4MF_DEC_LUT_DECL_s4d2(dec_lut_v)
#define Q4MF_DEC_VLUT_2      dec_lut_k
#define Q4MF_DEC_VLUT_s4d2   dec_lut_k
#define Q4MF_DEC_VLUT_3      dec_lut_k
#define Q4MF_DEC_VLUT_4      dec_lut_k
#define Q4MF_DEC_VLUT_5      dec_lut_k
#define Q4MF_DEC_VLUT_4_s4d2 dec_lut_v

#define Q4MF_UNPACK_GLOBAL_2(KP, VP)      q4mf_unpack_kv_2b((KP), (VP), lane, dec_lut_k, &kf0, &kf1, &vf0, &vf1);
#define Q4MF_UNPACK_GLOBAL_s4d2(KP, VP)   q4mf_unpack_kv_s4d2b((KP), (VP), lane, dec_lut_k, &kf0, &kf1, &vf0, &vf1);
#define Q4MF_UNPACK_GLOBAL_3(KP, VP)      q4mf_unpack_kv_3b((KP), (VP), lane, dec_lut_k, &kf0, &kf1, &vf0, &vf1);
#define Q4MF_UNPACK_GLOBAL_4(KP, VP)      q4mf_unpack_kv_4b((KP), (VP), lane, dec_lut_k, &kf0, &kf1, &vf0, &vf1);
#define Q4MF_UNPACK_GLOBAL_5(KP, VP)      q4mf_unpack_kv_5b((KP), (VP), lane, dec_lut_k, &kf0, &kf1, &vf0, &vf1);
#define Q4MF_UNPACK_GLOBAL_4_s4d2(KP, VP) q4mf_unpack_kv_4_s4d2b((KP), (VP), lane, dec_lut_k, dec_lut_v, &kf0, &kf1, &vf0, &vf1);

#define Q4MF_ATTN_GQA_BODY_KV(TAG, KBITS, KROW, VBITS, VROW) \
    const int sp   = (int)get_group_id(0); \
    const int hkv  = (int)get_group_id(1); \
    const int m    = (int)get_group_id(2); \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int G    = Hq / Hkv; \
    const int hq   = hkv * G + sg; \
    const int pos  = positions[m]; \
    int row_splits = (sliding_window > 0) ? ((pos < 128) ? 1 : 16) \
        : ((pos < 16) ? 1 : ((pos < 128) ? 4 : ((pos < 2048) ? 16 : \
          ((pos < 8192) ? 16 : ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128)))))); \
    if (row_splits > num_splits) row_splits = num_splits; \
    if (sp >= row_splits) { \
        if (num_splits > 1 && lane == 0) { \
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2; \
            mid_ml[base_ml]     = -1e30f; \
            mid_ml[base_ml + 1] = 0.0f; \
        } \
        return; \
    } \
    const int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0; \
    const int t_end   = pos + 1; \
    const int total_len = t_end - t_start; \
    const int chunk = (total_len + row_splits - 1) / row_splits; \
    const int s0 = t_start + sp * chunk; \
    int s1 = s0 + chunk; \
    if (s1 > t_end) s1 = t_end; \
    Q4MF_DEC_LUT_KV_DECL_##TAG \
    global const ushort* qptr = q_in + ((long)m * Hq + hq) * D; \
    const float LOG2E = 1.4426950408889634f; \
    const float INV_LOG2E = 0.6931471805599453f; \
    const float scale_l2 = scale * LOG2E; \
    float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale_l2; \
    float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale_l2; \
    float8 ov0 = (float8)(0.0f); \
    float8 ov1 = (float8)(0.0f); \
    float m_max = -1e30f; \
    float l_sum = 0.0f; \
    local uint  dk_slm[2][8][Q4MF_SLM_UINTS_##KBITS] __attribute__((aligned(64))); \
    local uint  dv_slm[2][8][Q4MF_SLM_UINTS_##VBITS] __attribute__((aligned(64))); \
    local float dks_slm[2][8]; \
    local float dvs_slm[2][8]; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (G == 8 && ring_cap == 0) { \
        int tb = s0; \
        while (tb < s1 && tb < 4) { \
            float8 kf0, kf1, vf0, vf1; \
            Q4MF_LOAD_SINK_KV(k_sink, v_sink, tb) \
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)); \
            Q4MF_ONLINE_SOFTMAX(sc, 1.0f) \
            ++tb; \
        } \
        global const uchar* K_cache = k_cache; \
        global const uchar* V_cache = v_cache; \
        int cur_ntok = min(8, max(0, s1 - tb)); \
        if (cur_ntok > 0) { \
            const int my_t = (sg < cur_ntok) ? (tb + sg) : tb; \
            const long so_ = (long)my_t * Hkv + hkv; \
            Q4MF_ISSUE_##TAG(so_, ki0, ki1, ki2, vi0, vi1, vi2) \
            const float ksi = k_scale[so_]; \
            const float vsi = v_scale[so_]; \
            if (sg < cur_ntok) { \
                Q4MF_STAGE_TO_##TAG(dk_slm, dv_slm, 0, ki0, ki1, ki2, vi0, vi1, vi2) \
                if (lane == 0) { dks_slm[0][sg] = ksi; dvs_slm[0][sg] = vsi; } \
            } \
        } \
        int cur_buf = 0; \
        tb += cur_ntok; \
        while (cur_ntok > 0) { \
            barrier(CLK_LOCAL_MEM_FENCE); \
            const int nxt_buf = cur_buf ^ 1; \
            const int nxt_ntok = min(8, max(0, s1 - tb)); \
            const int nxt_t = (nxt_ntok > 0) ? ((sg < nxt_ntok) ? (tb + sg) : tb) : 0; \
            const long nso_ = (long)nxt_t * Hkv + hkv; \
            Q4MF_ISSUE_##TAG(nso_, nki0, nki1, nki2, nvi0, nvi1, nvi2) \
            const float nksi = k_scale[nso_]; \
            const float nvsi = v_scale[nso_]; \
            for (int j = 0; j < cur_ntok; ++j) { \
                float8 kf0, kf1, vf0, vf1; \
                q4mf_slm_unpack_k_##KBITS##b(dk_slm[cur_buf][j], lane, dec_lut_k, &kf0, &kf1); \
                q4mf_slm_unpack_v_##VBITS##b(dv_slm[cur_buf][j], lane, Q4MF_DEC_VLUT_##TAG, &vf0, &vf1); \
                const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * dks_slm[cur_buf][j]; \
                Q4MF_ONLINE_SOFTMAX(sc, dvs_slm[cur_buf][j]) \
            } \
            if (sg < nxt_ntok) { \
                Q4MF_STAGE_TO_##TAG(dk_slm, dv_slm, nxt_buf, nki0, nki1, nki2, nvi0, nvi1, nvi2) \
                if (lane == 0) { dks_slm[nxt_buf][sg] = nksi; dvs_slm[nxt_buf][sg] = nvsi; } \
            } \
            cur_buf = nxt_buf; \
            cur_ntok = nxt_ntok; \
            tb += nxt_ntok; \
        } \
    } else { \
        for (int t = s0; t < s1; ++t) { \
            const int slot = (ring_cap > 0) ? (t % ring_cap) : t; \
            float8 kf0, kf1, vf0, vf1; \
            float ks, vs; \
            if (t < 4) { \
                Q4MF_LOAD_SINK_KV(k_sink, v_sink, t) \
                ks = 1.0f; vs = 1.0f; \
            } else { \
                const long kv_row = (long)slot * Hkv + hkv; \
                Q4MF_UNPACK_GLOBAL_##TAG(k_cache + kv_row * (KROW), v_cache + kv_row * (VROW)) \
                ks = k_scale[kv_row]; vs = v_scale[kv_row]; \
            } \
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks; \
            Q4MF_ONLINE_SOFTMAX(sc, vs) \
        } \
    } \
    if (num_splits == 1) { \
        q4mf_fwht256_sg16(&ov0, &ov1, lane); \
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f; \
        global ushort* dst = out_direct + ((long)m * Hq + hq) * D; \
        q4mf_store_bf16_8(dst + lane * 8, ov0 * inv_l); \
        q4mf_store_bf16_8(dst + 128 + lane * 8, ov1 * inv_l); \
    } else { \
        const long base_o = (((long)m * Hq + hq) * num_splits + sp) * D; \
        vstore8(ov0, 0, mid_o + base_o + lane * 8); \
        vstore8(ov1, 0, mid_o + base_o + 128 + lane * 8); \
        if (lane == 0) { \
            const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2; \
            mid_ml[base_ml]     = m_max * INV_LOG2E; \
            mid_ml[base_ml + 1] = l_sum; \
        } \
    }

#define Q4MF_ATTN_GQA_BODY(BITS, ROWBYTES) \
    Q4MF_ATTN_GQA_BODY_KV(BITS, BITS, ROWBYTES, BITS, ROWBYTES)

#define Q4MF_SPARSE_S1_BODY_KV(TAG, KBITS, VBITS) \
    const int hkv  = (int)get_group_id(0); \
    const int sid  = (int)get_group_id(1); \
    const int m    = (int)get_group_id(2); \
    const int lid  = (int)get_local_id(0); \
    const int sg   = lid >> 4; \
    const int lane = lid & 15; \
    const int gqa  = Hq / Hkv; \
    const int hq   = hkv * gqa + min(head_base + sg, gqa - 1); \
    local uint  k_slm[2][8][Q4MF_SLM_UINTS_##KBITS] __attribute__((aligned(64))); \
    local uint  v_slm[2][8][Q4MF_SLM_UINTS_##VBITS] __attribute__((aligned(64))); \
    local float ks_slm[2][8]; \
    local float vs_slm[2][8]; \
    local int   tp_slm[2][8]; \
    local int   g_slm[64]; \
    Q4MF_DEC_LUT_KV_DECL_##TAG \
    const int pos  = positions[m]; \
    const int comp_g = (pos + 1) >> 2; \
    const int tail_start = comp_g * 4; \
    const int tail_len = (pos + 1) - tail_start; \
    const int total_blks = 512 + (tail_len > 0 ? 1 : 0); \
    const int b0 = (sid * total_blks) / num_splits; \
    const int b1 = ((sid + 1) * total_blks) / num_splits; \
    const int nb = max(0, b1 - b0); \
    global const int* sgrp = sel_groups + (long)m * 512; \
    if (lid < nb && lid < 64) { \
        const int blk = b0 + lid; \
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2; \
    } \
    global const ushort* qptr = Q + ((long)m * Hq + hq) * 256; \
    const float LOG2E = 1.4426950408889634f; \
    const float INV_LOG2E = 0.6931471805599453f; \
    const float scale_l2 = scale * LOG2E; \
    float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale_l2; \
    float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale_l2; \
    float8 ov0 = (float8)(0.0f); \
    float8 ov1 = (float8)(0.0f); \
    float m_max = -1e30f; \
    float l_sum = 0.0f; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int bi = 0, cur_ntok = 0; \
    { \
        int tp = -1; \
        Q4MF_SPARSE_NEXT2(tp, cur_ntok) \
        const long so_ = (long)max(tp, 0) * Hkv + hkv; \
        Q4MF_ISSUE_##TAG(so_, ki0, ki1, ki2, vi0, vi1, vi2) \
        const float ksi = K_scale[so_], vsi = V_scale[so_]; \
        if (tp >= 0) { \
            Q4MF_STAGE_##TAG(0, ki0, ki1, ki2, vi0, vi1, vi2) \
            if (lane == 0) { ks_slm[0][sg] = ksi; vs_slm[0][sg] = vsi; tp_slm[0][sg] = tp; } \
        } \
    } \
    int cur_buf = 0; \
    while (cur_ntok > 0) { \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int nxt_buf = cur_buf ^ 1; \
        int nxt_ntok = 0, nxt_tp = -1; \
        Q4MF_SPARSE_NEXT2(nxt_tp, nxt_ntok) \
        const long nso_ = (long)max(nxt_tp, 0) * Hkv + hkv; \
        Q4MF_ISSUE_##TAG(nso_, nki0, nki1, nki2, nvi0, nvi1, nvi2) \
        const float nksi = K_scale[nso_], nvsi = V_scale[nso_]; \
        if (!sub_group_any(lane < cur_ntok && tp_slm[cur_buf][lane] < 4)) { \
            for (int t = 0; t < cur_ntok; ++t) { \
                float8 kf0, kf1, vf0, vf1; \
                q4mf_slm_unpack_k_##KBITS##b(k_slm[cur_buf][t], lane, dec_lut_k, &kf0, &kf1); \
                q4mf_slm_unpack_v_##VBITS##b(v_slm[cur_buf][t], lane, Q4MF_DEC_VLUT_##TAG, &vf0, &vf1); \
                const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks_slm[cur_buf][t]; \
                Q4MF_ONLINE_SOFTMAX(sc, vs_slm[cur_buf][t]) \
            } \
        } else { \
            for (int t = 0; t < cur_ntok; ++t) { \
                const int tp = tp_slm[cur_buf][t]; \
                float8 kf0, kf1, vf0, vf1; \
                float ks, vs; \
                if (tp < 4) { \
                    Q4MF_LOAD_SINK_KV(K_sink, V_sink, tp) \
                    ks = 1.0f; vs = 1.0f; \
                } else { \
                    q4mf_slm_unpack_k_##KBITS##b(k_slm[cur_buf][t], lane, dec_lut_k, &kf0, &kf1); \
                    q4mf_slm_unpack_v_##VBITS##b(v_slm[cur_buf][t], lane, Q4MF_DEC_VLUT_##TAG, &vf0, &vf1); \
                    ks = ks_slm[cur_buf][t]; vs = vs_slm[cur_buf][t]; \
                } \
                const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks; \
                Q4MF_ONLINE_SOFTMAX(sc, vs) \
            } \
        } \
        if (nxt_tp >= 0) { \
            Q4MF_STAGE_##TAG(nxt_buf, nki0, nki1, nki2, nvi0, nvi1, nvi2) \
            if (lane == 0) { ks_slm[nxt_buf][sg] = nksi; vs_slm[nxt_buf][sg] = nvsi; tp_slm[nxt_buf][sg] = nxt_tp; } \
        } \
        cur_buf = nxt_buf; \
        cur_ntok = nxt_ntok; \
    } \
    if (head_base + sg < gqa) { \
        const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256; \
        vstore8(ov0, 0, Mid_o + mo + lane * 8); \
        vstore8(ov1, 0, Mid_o + mo + 128 + lane * 8); \
        if (lane == 0) { \
            const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2; \
            Mid_ml[ml + 0] = m_max * INV_LOG2E; \
            Mid_ml[ml + 1] = l_sum; \
        } \
    }

#define Q4MF_SPARSE_S1_BODY(BITS) Q4MF_SPARSE_S1_BODY_KV(BITS, BITS, BITS)

// =========================================================================
// Templated generator for 2b, s4d2b, 3b, 4b, 5b ManifoldKV kernels (zero runtime branches!)
// =========================================================================
inline uchar q4mf_s4d_encode4_sg16(float4 z, float4 my_sh, float my_sq, float4* c_out) {
    const float4 az = fabs(z);
    float best_d = 1e30f;
    uint best_s = 0u;
    float4 best_c = (float4)(0.0f);
    for (uint s = 0u; s < 16u; ++s) {
        const float4 sh = (float4)(
            sub_group_broadcast(my_sh.x, s),
            sub_group_broadcast(my_sh.y, s),
            sub_group_broadcast(my_sh.z, s),
            sub_group_broadcast(my_sh.w, s));
        const float sq = sub_group_broadcast(my_sq, s);
        const float d = sq - 2.0f * (az.x * sh.x + az.y * sh.y + az.z * sh.z + az.w * sh.w);
        if (d < best_d) {
            best_d = d;
            best_s = s;
            best_c = sh;
        }
    }
    const uint n0 = (z.x < 0.0f) ? 1u : 0u;
    const uint n1 = (z.y < 0.0f) ? 1u : 0u;
    const uint n2 = (z.z < 0.0f) ? 1u : 0u;
    const uint n3 = (z.w < 0.0f) ? 1u : 0u;
    *c_out = (float4)(n0 ? -best_c.x : best_c.x, n1 ? -best_c.y : best_c.y,
                      n2 ? -best_c.z : best_c.z, n3 ? -best_c.w : best_c.w);
    return (uchar)(((n0 | (n1 << 1) | (n2 << 2) | (n3 << 3)) << 4) | best_s);
}

__attribute__((always_inline))
inline void q4mf_quant_store_s4d2b(
    float8 y0, float8 y1, int lane, int is_value,
    global uchar* restrict dst_row, global float* restrict dst_scale,
    int kv_pos, global ushort* restrict sink_row
) {
    if (kv_pos >= 0 && kv_pos < 4) {
        q4mf_store_bf16_8(sink_row + lane * 8, y0);
        q4mf_store_bf16_8(sink_row + 128 + lane * 8, y1);
    }
    const float yy = sub_group_reduce_add(q4mf_dot8(y0, y0) + q4mf_dot8(y1, y1));
    if (!(yy > 1e-12f) || !isfinite(yy)) {
        intel_sub_group_block_write_us2((global ushort*)dst_row, (ushort2)(0, 0));
        if (lane == 0) *dst_scale = 0.0f;
        return;
    }
    const float sigma = sqrt(yy * (1.0f / 256.0f));
    const float inv_sigma = 1.0f / sigma;
    const float8 z0 = y0 * inv_sigma;
    const float8 z1 = y1 * inv_sigma;
    const float4 my_sh = kMfS4dShapes[lane];
    const float my_sq = my_sh.x * my_sh.x + my_sh.y * my_sh.y + my_sh.z * my_sh.z + my_sh.w * my_sh.w;
    // S4D-2b++ cosine-optimal radial-scale search (5-point gain grid + 2 coordinate-descent steps, 0 extra wire bytes).
    const float inv_gains[5] = { 1.0f / 0.85f, 1.0f / 0.93f, 1.0f, 1.0f / 1.08f, 1.0f / 1.18f };
    uchar best_b0 = 0, best_b1 = 0, best_b2 = 0, best_b3 = 0;
    float best_score = -1.0f;
    float best_cz = 0.0f, best_cc = 0.0f;
    for (int it = 0; it < 7; ++it) {
        const float inv_lam = (it < 5)
            ? inv_gains[it]
            : (1.0f / ((best_cc > 1e-12f) ? clamp(best_cz / best_cc, 0.25f, 4.0f) : 1.0f));
        float4 c0a, c0b, c1a, c1b;
        const uchar b0 = q4mf_s4d_encode4_sg16(z0.lo * inv_lam, my_sh, my_sq, &c0a);
        const uchar b1 = q4mf_s4d_encode4_sg16(z0.hi * inv_lam, my_sh, my_sq, &c0b);
        const uchar b2 = q4mf_s4d_encode4_sg16(z1.lo * inv_lam, my_sh, my_sq, &c1a);
        const uchar b3 = q4mf_s4d_encode4_sg16(z1.hi * inv_lam, my_sh, my_sq, &c1b);
        const float8 c0 = (float8)(c0a, c0b);
        const float8 c1 = (float8)(c1a, c1b);
        const float cz = sub_group_reduce_add(q4mf_dot8(c0, z0) + q4mf_dot8(c1, z1));
        const float cc = sub_group_reduce_add(q4mf_dot8(c0, c0) + q4mf_dot8(c1, c1));
        const float score = (cz > 0.0f && cc > 1e-12f) ? ((cz * cz) / cc) : 0.0f;
        if (score > best_score) {
            best_score = score;
            best_cz = cz;
            best_cc = cc;
            best_b0 = b0; best_b1 = b1; best_b2 = b2; best_b3 = b3;
        }
    }
    const float cy = best_cz * sigma;
    // NoPE / high-gain Erasure-Zeroing scale guard: zero degenerate/non-finite scales instead of noise.
    float sc = is_value ? ((best_cc > 1e-12f && cy > 0.0f) ? fmin(cy / best_cc, 65504.0f) : 0.0f)
                        : ((cy > 1e-12f) ? fmin(yy / cy, 65504.0f) : 0.0f);
    if (!isfinite(sc)) sc = 0.0f;
    const ushort lo0 = (ushort)((uint)best_b0 | ((uint)best_b1 << 8));
    const ushort lo1 = (ushort)((uint)best_b2 | ((uint)best_b3 << 8));
    intel_sub_group_block_write_us2((global ushort*)dst_row, (ushort2)(lo0, lo1));
    if (lane == 0) *dst_scale = sc;
}

#define DEFINE_MANIFOLD_SCALAR_QUANT(BITS, QUANT_FN, CB_ARR) \
__attribute__((always_inline)) \
inline void q4mf_quant_store_##BITS##b( \
    float8 y0, float8 y1, int lane, int is_value, \
    global uchar* restrict dst_row, global float* restrict dst_scale, \
    int kv_pos, global ushort* restrict sink_row \
) { \
    if (kv_pos >= 0 && kv_pos < 4) { \
        q4mf_store_bf16_8(sink_row + lane * 8, y0); \
        q4mf_store_bf16_8(sink_row + 128 + lane * 8, y1); \
    } \
    const float yy = sub_group_reduce_add(q4mf_dot8(y0, y0) + q4mf_dot8(y1, y1)); \
    const int valid = (yy > 1e-12f) && isfinite(yy); \
    const float sigma = valid ? sqrt(yy * (1.0f / 256.0f)) : 0.0f; \
    const float inv_sigma = (sigma > 1e-12f) ? (1.0f / sigma) : 0.0f; \
    const float8 z0 = valid ? (y0 * inv_sigma) : (float8)(0.0f); \
    const float8 z1 = valid ? (y1 * inv_sigma) : (float8)(0.0f); \
    uint8 q0 = (uint8)( \
        QUANT_FN(z0.s0), QUANT_FN(z0.s1), QUANT_FN(z0.s2), QUANT_FN(z0.s3), \
        QUANT_FN(z0.s4), QUANT_FN(z0.s5), QUANT_FN(z0.s6), QUANT_FN(z0.s7)); \
    uint8 q1 = (uint8)( \
        QUANT_FN(z1.s0), QUANT_FN(z1.s1), QUANT_FN(z1.s2), QUANT_FN(z1.s3), \
        QUANT_FN(z1.s4), QUANT_FN(z1.s5), QUANT_FN(z1.s6), QUANT_FN(z1.s7)); \
    float8 c0 = (float8)( \
        CB_ARR[q0.s0], CB_ARR[q0.s1], CB_ARR[q0.s2], CB_ARR[q0.s3], \
        CB_ARR[q0.s4], CB_ARR[q0.s5], CB_ARR[q0.s6], CB_ARR[q0.s7]); \
    float8 c1 = (float8)( \
        CB_ARR[q1.s0], CB_ARR[q1.s1], CB_ARR[q1.s2], CB_ARR[q1.s3], \
        CB_ARR[q1.s4], CB_ARR[q1.s5], CB_ARR[q1.s6], CB_ARR[q1.s7]); \
    const float cy = sub_group_reduce_add(q4mf_dot8(c0, y0) + q4mf_dot8(c1, y1)); \
    const float cc = sub_group_reduce_add(q4mf_dot8(c0, c0) + q4mf_dot8(c1, c1)); \
    float sc = 0.0f; \
    if (valid) { \
        if (is_value) { \
            sc = (cc > 1e-12f && cy > 0.0f) ? fmin(cy / cc, 65504.0f) : 0.0f; \
        } else { \
            sc = (cy > 1e-12f) ? fmin(yy / cy, 65504.0f) : 0.0f; \
        } \
        if (!isfinite(sc)) sc = 0.0f; \
    } \
    q4mf_store_kv_##BITS##b(dst_row, is_value, lane, q0, q1); \
    if (lane == 0) *dst_scale = sc; \
}

// Online per-page (P=16) Value-Coherence c_b* refinement for S4D-2b++ Values (Prop. 1(3), 0 extra wire bytes).
// Grid: (M / 16, Hkv, 1), Local: (256, 1, 1) [16 SGs = 16 tokens of a P=16 page].
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_mf_value_coherence_p16_s4d2(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,   // [M]
    global const uchar*  restrict v_cache,     // [max_seq, Hkv, 64] S4D-2b++ codes
    global float*        restrict v_scale,     // [max_seq, Hkv] FP32 (updated in-place by * c_b*)
    const int Hq, const int Hkv
) {
    const int page = (int)get_group_id(0);
    const int hk   = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();       // 0..15 -> token within P=16 page
    const int lane = (int)get_sub_group_local_id(); // 0..15 -> 8 dims in lo + 8 dims in hi
    const int m = page * 16 + sg;
    const int kv_pos = positions[m];
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    Q4MF_DEC_LUT_DECL_s4d2(v_dlut)

    local float yv_slm[16][256] __attribute__((aligned(64)));
    local float yh_slm[16][256] __attribute__((aligned(64)));
    local float s_yy[16], s_hh[16], s_hy[16];
    local float r_yv[16], r_eta[16];
    local float c_star_slm;

    float8 yv0 = (float8)(0.0f), yv1 = (float8)(0.0f);
    float8 yh0 = (float8)(0.0f), yh1 = (float8)(0.0f);
    float vs = 0.0f;
    long kv_row = 0;
    const int active = (kv_pos >= 4);
    if (active) {
        global const ushort* vsrc = qkv_gate_in + (long)m * row_stride + (long)Hq * 512 + (long)(Hkv + hk) * 256;
        yv0 = q4mf_load_bf16_8(vsrc + lane * 8);
        yv1 = q4mf_load_bf16_8(vsrc + 128 + lane * 8);
        q4mf_fwht256_sg16(&yv0, &yv1, lane);
        kv_row = (long)kv_pos * Hkv + hk;
        vs = v_scale[kv_row];
        if (isfinite(vs) && vs > 0.0f) {
            const ushort2 pv = intel_sub_group_block_read_us2((global const ushort*)(v_cache + kv_row * 64));
            yh0 = q4mf_dec8_s4d2b((uint)pv.s0, v_dlut, lane) * vs;
            yh1 = q4mf_dec8_s4d2b((uint)pv.s1, v_dlut, lane) * vs;
        } else {
            yv0 = (float8)(0.0f); yv1 = (float8)(0.0f);
            vs = 0.0f;
        }
    }
    const float yy_t = sub_group_reduce_add(q4mf_dot8(yv0, yv0) + q4mf_dot8(yv1, yv1));
    const float hh_t = sub_group_reduce_add(q4mf_dot8(yh0, yh0) + q4mf_dot8(yh1, yh1));
    const float hy_t = sub_group_reduce_add(q4mf_dot8(yh0, yv0) + q4mf_dot8(yh1, yv1));
    if (lane == 0) {
        s_yy[sg] = isfinite(yy_t) ? yy_t : 0.0f;
        s_hh[sg] = isfinite(hh_t) ? hh_t : 0.0f;
        s_hy[sg] = isfinite(hy_t) ? hy_t : 0.0f;
    }
    vstore8(yv0, 0, &yv_slm[sg][lane * 8]);
    vstore8(yv1, 0, &yv_slm[sg][128 + lane * 8]);
    vstore8(yh0, 0, &yh_slm[sg][lane * 8]);
    vstore8(yh1, 0, &yh_slm[sg][128 + lane * 8]);
    barrier(CLK_LOCAL_MEM_FENCE);

    const float sig_e = sub_group_reduce_add(s_yy[lane]);
    const float hh_e  = sub_group_reduce_add(s_hh[lane]);
    const float hy_e  = sub_group_reduce_add(s_hy[lane]);
    const float err_e = fmax(0.0f, sig_e - 2.0f * hy_e + hh_e);
    const float delta_b = (sig_e > 1e-12f) ? clamp(err_e / sig_e, 0.0f, 0.99f) : 0.0f;
    const float omd = 1.0f - delta_b;
    const float eta_e = fmax(0.0f, hh_e - 2.0f * omd * hy_e + omd * omd * sig_e);

    float sum_y_d = 0.0f;
    float sum_h_d = 0.0f;
    for (int t = 0; t < 16; ++t) {
        sum_y_d += yv_slm[t][lid];
        sum_h_d += yh_slm[t][lid];
    }
    const float sum_eta_d = sum_h_d - omd * sum_y_d;
    const float sg_yv_sq  = sub_group_reduce_add(sum_y_d * sum_y_d);
    const float sg_eta_sq = sub_group_reduce_add(sum_eta_d * sum_eta_d);
    if (lane == 0) {
        r_yv[sg]  = sg_yv_sq;
        r_eta[sg] = sg_eta_sq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float sum_yv_sq  = sub_group_reduce_add(r_yv[lane]);
        const float sum_eta_sq = sub_group_reduce_add(r_eta[lane]);
        if (lane == 0) {
            float c_star = 1.0f;
            if (sig_e > 1e-12f && delta_b > 1e-9f) {
                const float rho_v = sum_yv_sq / sig_e;
                const float rho_eta = (eta_e > 1e-12f) ? (sum_eta_sq / eta_e) : rho_v;
                const float denom = omd + delta_b * (rho_eta / fmax(rho_v, 1.0f));
                const float max_gain = 1.0f / fmax(omd, 1e-2f);
                c_star = clamp(1.0f / fmax(denom, 1e-6f), 1.0f, max_gain);
                if (!isfinite(c_star)) c_star = 1.0f;
            }
            c_star_slm = c_star;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && lane == 0 && vs > 0.0f) {
        const float sc_new = fmin(vs * c_star_slm, 65504.0f);
        if (isfinite(sc_new)) v_scale[kv_row] = sc_new;
    }
}

#define DEFINE_MANIFOLD_ENTRYPOINTS_KV(TAG, KBITS, KROW, VBITS, VROW) \
__attribute__((always_inline)) \
inline void q4mf_store_body_##TAG##b( \
    const int is_mrope, \
    const int m, \
    global const ushort* restrict qkv_gate_in, \
    global const int*    restrict kv_positions, \
    global const int*    restrict mrope_pos, \
    global const float*  restrict inv_freq, \
    global const ushort* restrict q_norm_w, \
    global const ushort* restrict k_norm_w, \
    global ushort*       restrict q_out, \
    global ushort*       restrict gate_out, \
    global uchar*        restrict k_cache, \
    global uchar*        restrict v_cache, \
    global float*        restrict k_scale, \
    global float*        restrict v_scale, \
    global ushort*       restrict k_sink, \
    global ushort*       restrict v_sink, \
    const int Hq, const int Hkv, const float eps \
) { \
    const int h    = (int)get_group_id(0); \
    const int lane = (int)get_sub_group_local_id(); \
    const int kv_pos = kv_positions[m]; \
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256; \
    global const ushort* row = qkv_gate_in + (long)m * row_stride; \
    if (h >= Hq + Hkv) { \
        const int hk = h - (Hq + Hkv); \
        global const ushort* vsrc = row + (long)Hq * 512 + (long)(Hkv + hk) * 256; \
        float8 u0 = q4mf_load_bf16_8(vsrc + lane * 8); \
        float8 u1 = q4mf_load_bf16_8(vsrc + 128 + lane * 8); \
        q4mf_fwht256_sg16(&u0, &u1, lane); \
        const long kv_row = (long)kv_pos * Hkv + hk; \
        const long sink_off = ((long)clamp(kv_pos, 0, 3) * Hkv + hk) * 256; \
        q4mf_quant_store_##VBITS##b(u0, u1, lane, 1, v_cache + kv_row * (VROW), v_scale + kv_row, kv_pos, v_sink + sink_off); \
        return; \
    } \
    const int is_q = (h < Hq); \
    const int hk   = h - Hq; \
    global const ushort* src = is_q ? (row + (long)h * 512) \
                                    : (row + (long)Hq * 512 + (long)hk * 256); \
    float8 v0 = q4mf_load_bf16_8(src + lane * 8); \
    float8 v1 = q4mf_load_bf16_8(src + 128 + lane * 8); \
    const float sq = sub_group_reduce_add(q4mf_dot8(v0, v0) + q4mf_dot8(v1, v1)); \
    const float inv_r = rsqrt(sq * (1.0f / 256.0f) + eps); \
    global const ushort* nw = is_q ? q_norm_w : k_norm_w; \
    float8 w0 = (float8)(1.0f) + q4mf_load_bf16_8(nw + lane * 8); \
    float8 w1 = (float8)(1.0f) + q4mf_load_bf16_8(nw + 128 + lane * 8); \
    v0 = v0 * inv_r * w0; \
    v1 = v1 * inv_r * w1; \
    q4mf_partial_rope(&v0, lane, is_mrope, kv_pos, mrope_pos, m, inv_freq); \
    float8 cs0, cs1; \
    q4mf_cs_gains(is_q, w0, w1, is_q ? k_norm_w : q_norm_w, lane, &cs0, &cs1); \
    v0 *= cs0; \
    v1 *= cs1; \
    q4mf_fwht256_sg16(&v0, &v1, lane); \
    if (is_q) { \
        global ushort* qd = q_out + ((long)m * Hq + h) * 256; \
        q4mf_store_bf16_8(qd + lane * 8, v0); \
        q4mf_store_bf16_8(qd + 128 + lane * 8, v1); \
        global const uint4* gs = (global const uint4*)(row + (long)h * 512 + 256); \
        global uint4* gd = (global uint4*)(gate_out + ((long)m * Hq + h) * 256); \
        gd[lane]      = gs[lane]; \
        gd[16 + lane] = gs[16 + lane]; \
    } else { \
        const long kv_row = (long)kv_pos * Hkv + hk; \
        const long sink_off = ((long)clamp(kv_pos, 0, 3) * Hkv + hk) * 256; \
        q4mf_quant_store_##KBITS##b(v0, v1, lane, 0, k_cache + kv_row * (KROW), k_scale + kv_row, kv_pos, k_sink + sink_off); \
    } \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qkv_gate_norm_rope_store_m##TAG( \
    global const ushort* restrict qkv_gate_in, \
    global const int*    restrict positions, \
    global const float*  restrict inv_freq, \
    global const ushort* restrict q_norm_w, \
    global const ushort* restrict k_norm_w, \
    global ushort*       restrict q_out, \
    global ushort*       restrict gate_out, \
    global uchar*        restrict k_cache, \
    global uchar*        restrict v_cache, \
    global float*        restrict k_scale, \
    global float*        restrict v_scale, \
    global ushort*       restrict k_sink, \
    global ushort*       restrict v_sink, \
    const int Hq, const int Hkv, const float eps \
) { \
    q4mf_store_body_##TAG##b(0, (int)get_group_id(1), qkv_gate_in, positions, (global const int*)0, inv_freq, q_norm_w, k_norm_w, \
                              q_out, gate_out, k_cache, v_cache, k_scale, v_scale, k_sink, v_sink, Hq, Hkv, eps); \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qkv_gate_norm_mrope_store_m##TAG( \
    global const ushort* restrict qkv_gate_in, \
    global const int*    restrict kv_positions, \
    global const int*    restrict mrope_pos, \
    global const float*  restrict inv_freq, \
    global const ushort* restrict q_norm_w, \
    global const ushort* restrict k_norm_w, \
    global ushort*       restrict q_out, \
    global ushort*       restrict gate_out, \
    global uchar*        restrict k_cache, \
    global uchar*        restrict v_cache, \
    global float*        restrict k_scale, \
    global float*        restrict v_scale, \
    global ushort*       restrict k_sink, \
    global ushort*       restrict v_sink, \
    const int Hq, const int Hkv, const float eps \
) { \
    q4mf_store_body_##TAG##b(1, (int)get_group_id(1), qkv_gate_in, kv_positions, mrope_pos, inv_freq, q_norm_w, k_norm_w, \
                              q_out, gate_out, k_cache, v_cache, k_scale, v_scale, k_sink, v_sink, Hq, Hkv, eps); \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_ms_qkv_gate_rope_store_m##TAG( \
    global const ushort* restrict qkv_gate_in, \
    global const int*    restrict positions, \
    global const float*  restrict inv_freq, \
    global const ushort* restrict q_norm_w, \
    global const ushort* restrict k_norm_w, \
    global const ulong*  restrict k_ptrs, \
    global const ulong*  restrict v_ptrs, \
    global const ulong*  restrict ks_ptrs, \
    global const ulong*  restrict vs_ptrs, \
    global const ulong*  restrict ksink_ptrs, \
    global const ulong*  restrict vsink_ptrs, \
    global ushort*       restrict q_out, \
    global ushort*       restrict gate_out, \
    const int Hq, const int Hkv, const float eps \
) { \
    const int m = (int)get_group_id(2); \
    q4mf_store_body_##TAG##b(0, m, qkv_gate_in, positions, (global const int*)0, inv_freq, q_norm_w, k_norm_w, \
                              q_out, gate_out, \
                              (global uchar*)k_ptrs[m], (global uchar*)v_ptrs[m], \
                              (global float*)ks_ptrs[m], (global float*)vs_ptrs[m], \
                              (global ushort*)ksink_ptrs[m], (global ushort*)vsink_ptrs[m], \
                              Hq, Hkv, eps); \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_attn_gqa_m##TAG##_d256( \
    global const ushort* restrict q_in, \
    global const uchar*  restrict k_cache, \
    global const uchar*  restrict v_cache, \
    global const float*  restrict k_scale, \
    global const float*  restrict v_scale, \
    global const ushort* restrict k_sink, \
    global const ushort* restrict v_sink, \
    global const int*    restrict positions, \
    global float*        restrict mid_o, \
    global float*        restrict mid_ml, \
    global ushort*       restrict out_direct, \
    const int Hq, const int Hkv, const int D, const int num_splits, \
    const int sliding_window, const int ring_cap, const float scale \
) { \
    Q4MF_ATTN_GQA_BODY_KV(TAG, KBITS, KROW, VBITS, VROW) \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_ms_attn_gqa_m##TAG##_d256_s1( \
    global const ushort* restrict q_in, \
    global const ulong*  restrict k_ptrs, \
    global const ulong*  restrict v_ptrs, \
    global const ulong*  restrict ks_ptrs, \
    global const ulong*  restrict vs_ptrs, \
    global const ulong*  restrict ksink_ptrs, \
    global const ulong*  restrict vsink_ptrs, \
    global const int*    restrict positions, \
    global float*        restrict mid_o, \
    global float*        restrict mid_ml, \
    global ushort*       restrict out_direct, \
    const int Hq, const int Hkv, const int D, const int num_splits, const float scale \
) { \
    Q4MF_MS_LOAD_PTRS(k_cache, v_cache, k_scale, v_scale, k_sink, v_sink) \
    const int sliding_window = 0, ring_cap = 0; \
    Q4MF_ATTN_GQA_BODY_KV(TAG, KBITS, KROW, VBITS, VROW) \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qsa_sparse_attn_stage1_m##TAG( \
    global const ushort* restrict Q, \
    global const uchar*  restrict K_cache, \
    global const uchar*  restrict V_cache, \
    global const float*  restrict K_scale, \
    global const float*  restrict V_scale, \
    global const ushort* restrict K_sink, \
    global const ushort* restrict V_sink, \
    global const int*    restrict sel_groups, \
    global const int*    restrict positions, \
    global float*        restrict Mid_o, \
    global float*        restrict Mid_ml, \
    const int Hq, const int Hkv, const int num_splits, const float scale, const int head_base \
) { \
    Q4MF_SPARSE_S1_BODY_KV(TAG, KBITS, VBITS) \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_ms_qsa_sparse_s1_m##TAG( \
    global const ushort* restrict Q, \
    global const ulong*  restrict k_ptrs, \
    global const ulong*  restrict v_ptrs, \
    global const ulong*  restrict ks_ptrs, \
    global const ulong*  restrict vs_ptrs, \
    global const ulong*  restrict ksink_ptrs, \
    global const ulong*  restrict vsink_ptrs, \
    global const int*    restrict sel_groups, \
    global const int*    restrict positions, \
    global float*        restrict Mid_o, \
    global float*        restrict Mid_ml, \
    const int Hq, const int Hkv, const int num_splits, const float scale, const int head_base \
) { \
    Q4MF_MS_LOAD_PTRS(K_cache, V_cache, K_scale, V_scale, K_sink, V_sink) \
    Q4MF_SPARSE_S1_BODY_KV(TAG, KBITS, VBITS) \
}

#define DEFINE_MANIFOLD_ENTRYPOINTS(BITS, ROWBYTES) \
    DEFINE_MANIFOLD_ENTRYPOINTS_KV(BITS, BITS, ROWBYTES, BITS, ROWBYTES)

#define Q4MF_LUT_KV_DECL_2      Q4MF_LUT_DECL_2(klut_slm, 0)
#define Q4MF_LUT_KV_DECL_s4d2   Q4MF_LUT_DECL_s4d2(klut_slm, 0)
#define Q4MF_LUT_KV_DECL_3      Q4MF_LUT_DECL_3(klut_slm, 0)
#define Q4MF_LUT_KV_DECL_4      Q4MF_LUT_DECL_4(klut_slm, 0)
#define Q4MF_LUT_KV_DECL_5      Q4MF_LUT_DECL_5(klut_slm, 0)
#define Q4MF_LUT_KV_DECL_4_s4d2 Q4MF_LUT_DECL_4(klut_slm, 0) Q4MF_LUT_DECL_s4d2(vlut_reg, 0)
#define Q4MF_PRE_VLUT_2      klut_slm
#define Q4MF_PRE_VLUT_s4d2   klut_slm
#define Q4MF_PRE_VLUT_3      klut_slm
#define Q4MF_PRE_VLUT_4      klut_slm
#define Q4MF_PRE_VLUT_5      klut_slm
#define Q4MF_PRE_VLUT_4_s4d2 vlut_reg

#define DEFINE_MANIFOLD_PREFILL_KERNEL_KV(TAG, KBITS, KROW, VBITS, VROW) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qsa_xmx_prefill_v2_m##TAG( \
    global const ushort* restrict q_in, \
    global const uchar*  restrict k_cache, \
    global const uchar*  restrict v_cache, \
    global const float*  restrict k_scale, \
    global const float*  restrict v_scale, \
    global const ushort* restrict k_sink, \
    global const ushort* restrict v_sink, \
    global const int*    restrict union_g, \
    global const uchar*  restrict union_mask, \
    global const int*    restrict union_cnt, \
    global const int*    restrict positions, \
    global ushort*       restrict out_direct, \
    const int M, const int Hq, const int Hkv, const float scale, const int is_sparse, const int head_base \
) { \
    local uint slm_raw[2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT + 2 * Q4MF_PRE_XT] __attribute__((aligned(64))); \
    local uint*  k_slm      = slm_raw; \
    local uint*  v_slm      = slm_raw + 2 * Q4MF_PRE_KT; \
    local float* x_slm      = (local float*)(slm_raw + 2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT); \
    local uint*  fwht_u_slm = slm_raw; \
    const int wg_q   = (int)get_group_id(0); \
    const int hk     = (int)get_group_id(1); \
    const int sg     = (int)get_sub_group_id(); \
    const int lane   = (int)get_sub_group_local_id(); \
    Q4MF_LUT_KV_DECL_##TAG \
    const int gqa_h  = sg >> 1; \
    const int dh     = sg & 1; \
    const int gqa_n  = Hq / Hkv; \
    const int hvalid = (head_base + gqa_h) < gqa_n; \
    const int hq     = hk * gqa_n + head_base + gqa_h; \
    const int m0     = wg_q * 8; \
    const int q_cnt  = min(8, M - m0); \
    const int kv_tok_k = Hkv * (KROW); \
    const int kv_tok_v = Hkv * (VROW); \
    const int vp     = sg & 7; \
    const int vh     = sg >> 3; \
    const float LOG2E = 1.4426950408889634f; \
    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1; \
    int8 pr; \
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1); \
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3); \
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5); \
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7); \
    const int pos_last  = sub_group_broadcast(pos_l, q_cnt - 1); \
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX); \
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu; \
    global const int*   ug = union_g + (long)wg_q * 4096; \
    global const uchar* um = union_mask + (long)wg_q * 4096; \
    int k_end = 0, n_union = 0, n_main = 0, tail_min = 0, tail_span = 0, n_tiles; \
    if (!is_sparse) { \
        k_end = pos_last + 1; \
        n_tiles = (k_end + 15) >> 4; \
    } else { \
        n_union = union_cnt[wg_q]; \
        n_main = (n_union + 3) >> 2; \
        tail_min = ((pr.s0 + 1) >> 2) * 4; \
        tail_span = min(pos_last - tail_min + 1, 16); \
        n_tiles = n_main + ((tail_span > 0) ? 1 : 0); \
    } \
    Q4MF_PRE_K_DECL_##KBITS(sg) \
    Q4MF_PRE_V_DECL_##VBITS(vh) \
    int ta_cur = -1, tb_cur = -1; \
    uint  gw = 0u, gw_nxt = 0u; \
    uchar mw = 0,  mw_nxt = 0; \
    if (is_sparse && n_union > 0) { \
        gw_nxt = intel_sub_group_block_read((global const uint*)ug); \
        mw_nxt = intel_sub_group_block_read_uc(um); \
    } \
    int t0, t1, t2, t3; \
    uint _am0, _am1, _am2, _am3; \
    Q4MF_TILE(0, t0, _am0); \
    Q4MF_TILE(1, t1, _am1); \
    Q4MF_TILE(2, t2, _am2); \
    Q4MF_TILE(3, t3, _am3); \
    uint am_q = (_am0 & 0xFFu) | ((_am1 & 0xFFu) << 8) | ((_am2 & 0xFFu) << 16) | ((_am3 & 0xFFu) << 24); \
    Q4MF_PRE_K_LOAD_##KBITS(t0); Q4MF_STORE_K_LUT(KBITS, 0, t0, klut_slm); \
    Q4MF_PRE_K_LOAD_##KBITS(t1); Q4MF_STORE_K_LUT(KBITS, 1, t1, klut_slm); \
    Q4MF_LOAD_V(VBITS, t0); Q4MF_STORE_V_LUT(VBITS, 0, ta_cur, tb_cur, Q4MF_PRE_VLUT_##TAG); \
    Q4MF_PRE_K_LOAD_##KBITS(t2); \
    Q4MF_LOAD_V(VBITS, t1); \
    float ks0 = Q4MF_SCALE(k_scale, t0), ks1 = Q4MF_SCALE(k_scale, t1), ks2 = Q4MF_SCALE(k_scale, t2); \
    float vs0 = Q4MF_SCALE(v_scale, t0), vs1 = Q4MF_SCALE(v_scale, t1), vs2 = Q4MF_SCALE(v_scale, t2); \
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0); \
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0); \
    if (hvalid) { \
        if (0 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 0) * Hq + hq) * 256 + dh * 128); q0.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (1 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 1) * Hq + hq) * 256 + dh * 128); q0.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (2 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 2) * Hq + hq) * 256 + dh * 128); q0.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (3 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 3) * Hq + hq) * 256 + dh * 128); q0.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (4 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 4) * Hq + hq) * 256 + dh * 128); q0.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (5 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 5) * Hq + hq) * 256 + dh * 128); q0.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (6 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 6) * Hq + hq) * 256 + dh * 128); q0.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (7 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 7) * Hq + hq) * 256 + dh * 128); q0.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f); \
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f); \
    float8 lp = (float8)(0.0f); \
    float8 m_max = (float8)(-1e29f); \
    local const uint*  kqp = k_slm + 1024 * dh; \
    local const uint*  vqp = v_slm + 1024 * dh; \
    local uint*        xwp = (local uint*)(x_slm + sg * 128); \
    local const uint*  xrp = (local const uint*)(x_slm + (sg ^ 1) * 128); \
    for (int i = 0; i < n_tiles; ++i) { \
        const int cur = i & 1; \
        float8 sc = (float8)(0.0f); \
        if (hvalid) { \
            local const uint* kb = kqp + cur * Q4MF_PRE_KT; \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kb + 128 * 0)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kb + 128 * 1)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kb + 128 * 2)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kb + 128 * 3)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(intel_sub_group_block_read8(kb + 128 * 4)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(intel_sub_group_block_read8(kb + 128 * 5)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(intel_sub_group_block_read8(kb + 128 * 6)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(intel_sub_group_block_read8(kb + 128 * 7)), sc); \
            intel_sub_group_block_write8(xwp + cur * Q4MF_PRE_XT, as_uint8(sc)); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        Q4MF_STORE_K_LUT(KBITS, cur, t2, klut_slm); \
        Q4MF_PRE_K_LOAD_##KBITS(t3); \
        Q4MF_STORE_V_LUT(VBITS, cur ^ 1, ta_cur, tb_cur, Q4MF_PRE_VLUT_##TAG); \
        Q4MF_LOAD_V(VBITS, t2); \
        if (hvalid) { \
            sc += as_float8(intel_sub_group_block_read8(xrp + cur * Q4MF_PRE_XT)); \
            sc *= ks0; \
            const uint _amc = am_q & 0xFFu; \
            if (is_sparse || sub_group_ballot((_amc | inv_rows) != 0xFFu).x != 0u) { \
                sc.s0 = ((_amc >> 0) & 1u) ? sc.s0 : -1e30f; sc.s1 = ((_amc >> 1) & 1u) ? sc.s1 : -1e30f; \
                sc.s2 = ((_amc >> 2) & 1u) ? sc.s2 : -1e30f; sc.s3 = ((_amc >> 3) & 1u) ? sc.s3 : -1e30f; \
                sc.s4 = ((_amc >> 4) & 1u) ? sc.s4 : -1e30f; sc.s5 = ((_amc >> 5) & 1u) ? sc.s5 : -1e30f; \
                sc.s6 = ((_amc >> 6) & 1u) ? sc.s6 : -1e30f; sc.s7 = ((_amc >> 7) & 1u) ? sc.s7 : -1e30f; \
            } \
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) | \
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7); \
            if (sub_group_ballot(inc != 0).x != 0u) { \
                float8 nm; \
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1)); \
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3)); \
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5)); \
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7)); \
                const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max)); \
                m_max = nm; \
                o0 *= al; o1 *= al; o2 *= al; o3 *= al; o4 *= al; o5 *= al; o6 *= al; o7 *= al; \
                lp *= al; \
            } \
            const float8 p = native_exp2((sc - m_max) * LOG2E); \
            lp += p; \
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(p * vs0)); \
            local const uint* vb_ = vqp + cur * Q4MF_PRE_VT; \
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 0)), o0); \
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 1)), o1); \
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 2)), o2); \
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 3)), o3); \
            o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 4)), o4); \
            o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 5)), o5); \
            o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 6)), o6); \
            o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 7)), o7); \
        } \
        t2 = t3; \
        uint _am_n; \
        Q4MF_TILE(i + 4, t3, _am_n); \
        am_q = (am_q >> 8) | ((_am_n & 0xFFu) << 24); \
        ks0 = ks1; ks1 = ks2; \
        vs0 = vs1; vs1 = vs2; \
        if (t2 >= 4) { \
            const ulong _so2 = (ulong)(uint)t2 * (ulong)(uint)Hkv + hk; \
            ks2 = k_scale[_so2]; \
            vs2 = v_scale[_so2]; \
        } else { \
            const float _s2 = (t2 >= 0) ? 1.0f : 0.0f; \
            ks2 = _s2; vs2 = _s2; \
        } \
    } \
    /* Fused in-epilogue FWHT-256 via SLM reuse (stages all 8 rows as BF16 in 32 KiB, 1 barrier). */ \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (hvalid) { \
        Q4MF_EPI_STAGE_BF16(0) Q4MF_EPI_STAGE_BF16(1) Q4MF_EPI_STAGE_BF16(2) Q4MF_EPI_STAGE_BF16(3) \
        Q4MF_EPI_STAGE_BF16(4) Q4MF_EPI_STAGE_BF16(5) Q4MF_EPI_STAGE_BF16(6) Q4MF_EPI_STAGE_BF16(7) \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (hvalid) { \
        Q4MF_EPI_STORE_BF16(dh) Q4MF_EPI_STORE_BF16(dh + 2) Q4MF_EPI_STORE_BF16(dh + 4) Q4MF_EPI_STORE_BF16(dh + 6) \
    } \
}

#define DEFINE_MANIFOLD_PREFILL_KERNEL(BITS, ROWBYTES) \
    DEFINE_MANIFOLD_PREFILL_KERNEL_KV(BITS, BITS, ROWBYTES, BITS, ROWBYTES)

// Compact 1 KiB (256-entry) packed-BF16 LUT for verify kernels (4b and 5b): drops SLM from 65,536 B
// (exact 64 KiB boundary) to 50,176 B (49 KiB) with identical decoded BF16 values.
inline uint q4mf_dec_k_5b_s_lut256(uint m_byte, uint s_bits, int j, const local uint* lut) {
    return lut[m_byte] | ((s_bits << (15 - 2 * j)) & 0x8000u) | ((s_bits << (30 - 2 * j)) & 0x80000000u);
}
#define Q4MF_VLUT_DECL_2(LUT, LID)    Q4MF_LUT_DECL_2(LUT, LID)
#define Q4MF_VLUT_DECL_s4d2(LUT, LID) Q4MF_LUT_DECL_s4d2(LUT, LID)
#define Q4MF_VLUT_DECL_3(LUT, LID)    Q4MF_LUT_DECL_3(LUT, LID)
#define Q4MF_VLUT_DECL_4(LUT, LID) \
    local uint LUT[256] __attribute__((aligned(64))); \
    { \
        const ushort _cb = f32_to_bf16(kMfCb4[lane]); \
        const uint _hi = (uint)sub_group_broadcast(_cb, sg) << 16; \
        (LUT)[sg * 16 + lane] = (uint)_cb | _hi; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE);
#define Q4MF_VLUT_DECL_5(LUT, LID) \
    local uint LUT[256] __attribute__((aligned(64))); \
    { \
        const ushort _cb = f32_to_bf16(kMfCb5[16 + lane]); \
        const uint _hi = (uint)sub_group_broadcast(_cb, sg) << 16; \
        (LUT)[sg * 16 + lane] = (uint)_cb | _hi; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define Q4MF_VER_K_STORE_2(KDST, TL_K, LUT)    Q4MF_PRE_K_STORE_2(KDST, TL_K, LUT)
#define Q4MF_VER_K_STORE_s4d2(KDST, TL_K, LUT) Q4MF_PRE_K_STORE_s4d2(KDST, TL_K, LUT)
#define Q4MF_VER_K_STORE_3(KDST, TL_K, LUT)    Q4MF_PRE_K_STORE_3(KDST, TL_K, LUT)
#define Q4MF_VER_K_STORE_4(KDST, TL_K, LUT) Q4MF_PRE_K_STORE_IMPL(KDST, TL_K, ((uint8)( \
    (LUT)[(kr.s0      ) & 0xFFu], (LUT)[(kr.s0 >>  8) & 0xFFu], (LUT)[(kr.s0 >> 16) & 0xFFu], (LUT)[(kr.s0 >> 24) & 0xFFu], \
    (LUT)[(kr.s1      ) & 0xFFu], (LUT)[(kr.s1 >>  8) & 0xFFu], (LUT)[(kr.s1 >> 16) & 0xFFu], (LUT)[(kr.s1 >> 24) & 0xFFu])))
#define Q4MF_VER_K_STORE_5(KDST, TL_K, LUT) Q4MF_PRE_K_STORE_IMPL(KDST, TL_K, ((uint8)( \
    q4mf_dec_k_5b_s_lut256((kr_m.s0 >>  0) & 255u, kr_s, 0, (LUT)), q4mf_dec_k_5b_s_lut256((kr_m.s0 >>  8) & 255u, kr_s, 1, (LUT)), \
    q4mf_dec_k_5b_s_lut256((kr_m.s0 >> 16) & 255u, kr_s, 2, (LUT)), q4mf_dec_k_5b_s_lut256((kr_m.s0 >> 24) & 255u, kr_s, 3, (LUT)), \
    q4mf_dec_k_5b_s_lut256((kr_m.s1 >>  0) & 255u, kr_s, 4, (LUT)), q4mf_dec_k_5b_s_lut256((kr_m.s1 >>  8) & 255u, kr_s, 5, (LUT)), \
    q4mf_dec_k_5b_s_lut256((kr_m.s1 >> 16) & 255u, kr_s, 6, (LUT)), q4mf_dec_k_5b_s_lut256((kr_m.s1 >> 24) & 255u, kr_s, 7, (LUT)))))

#define Q4MF_VER_V_STORE_2(DST, TA, TB, LUT)    Q4MF_PRE_V_STORE_2(DST, TA, TB, LUT)
#define Q4MF_VER_V_STORE_s4d2(DST, TA, TB, LUT) Q4MF_PRE_V_STORE_s4d2(DST, TA, TB, LUT)
#define Q4MF_VER_V_STORE_3(DST, TA, TB, LUT)    Q4MF_PRE_V_STORE_3(DST, TA, TB, LUT)
#define Q4MF_VER_V_DEC4(V, LUT) ((uint4)((LUT)[(V) & 0xFFu], (LUT)[((V) >> 8) & 0xFFu], (LUT)[((V) >> 16) & 0xFFu], (LUT)[((V) >> 24) & 0xFFu]))
#define Q4MF_VER_V_STORE_4(DST, TA, TB, LUT) Q4MF_PRE_V_STORE_IMPL(DST, TA, TB, Q4MF_VER_V_DEC4(va, LUT), Q4MF_VER_V_DEC4(vb, LUT))
#define Q4MF_VER_V_DEC5(M, S, LUT) ((uint4)( \
    q4mf_dec_k_5b_s_lut256(((M) >>  0) & 255u, S, 0, (LUT)), q4mf_dec_k_5b_s_lut256(((M) >>  8) & 255u, S, 1, (LUT)), \
    q4mf_dec_k_5b_s_lut256(((M) >> 16) & 255u, S, 2, (LUT)), q4mf_dec_k_5b_s_lut256(((M) >> 24) & 255u, S, 3, (LUT))))
#define Q4MF_VER_V_STORE_5(DST, TA, TB, LUT) { \
    const uint _as = vab_s & 0xFFu, _bs = (vab_s >> 8) & 0xFFu; \
    Q4MF_PRE_V_STORE_IMPL(DST, TA, TB, Q4MF_VER_V_DEC5(va_m, _as, LUT), Q4MF_VER_V_DEC5(vb_m, _bs, LUT)) \
}

#define Q4MF_VSTORE_K_LUT(BITS, B, TL_K, LUT) \
    Q4MF_VER_K_STORE_##BITS(k_slm + (B) * Q4MF_PRE_KT + sg * 128, (TL_K), (LUT))
#define Q4MF_VSTORE_K(BITS, B, TL_K) Q4MF_VSTORE_K_LUT(BITS, B, TL_K, lut_slm)
#define Q4MF_VSTORE_V_LUT(BITS, B, TA, TB, LUT) { \
    local uint* _vdst = v_slm + (B) * Q4MF_PRE_VT + vh * 1024 + (lane >> 1) * 128 + vp * 16 + (lane & 1) * 8; \
    Q4MF_VER_V_STORE_##BITS(_vdst, (TA), (TB), (LUT)) \
}
#define Q4MF_VSTORE_V(BITS, B, TA, TB) Q4MF_VSTORE_V_LUT(BITS, B, TA, TB, lut_slm)

#define Q4MF_VLUT_KV_DECL_2      Q4MF_VLUT_DECL_2(klut_slm, 0)
#define Q4MF_VLUT_KV_DECL_s4d2   Q4MF_VLUT_DECL_s4d2(klut_slm, 0)
#define Q4MF_VLUT_KV_DECL_3      Q4MF_VLUT_DECL_3(klut_slm, 0)
#define Q4MF_VLUT_KV_DECL_4      Q4MF_VLUT_DECL_4(klut_slm, 0)
#define Q4MF_VLUT_KV_DECL_5      Q4MF_VLUT_DECL_5(klut_slm, 0)
#define Q4MF_VLUT_KV_DECL_4_s4d2 Q4MF_VLUT_DECL_4(klut_slm, 0) Q4MF_VLUT_DECL_s4d2(vlut_reg, 0)

#define DEFINE_MANIFOLD_SPARSE_VERIFY_KERNEL_KV(TAG, KBITS, KROW, VBITS, VROW) \
__attribute__((intel_reqd_sub_group_size(16))) \
__attribute__((reqd_work_group_size(256, 1, 1))) \
kernel void qwen4_qsa_sparse_verify_xmx_s1_m##TAG( \
    global const ushort* restrict q_in, \
    global const uchar*  restrict k_cache, \
    global const uchar*  restrict v_cache, \
    global const float*  restrict k_scale, \
    global const float*  restrict v_scale, \
    global const ushort* restrict k_sink, \
    global const ushort* restrict v_sink, \
    global const int*    restrict union_g, \
    global const uchar*  restrict union_mask, \
    global const int*    restrict union_cnt, \
    global const int*    restrict positions, \
    global float*        restrict Mid_o, \
    global float*        restrict Mid_ml, \
    const int M, const int Hq, const int Hkv, const int num_splits, const float scale, const int head_base \
) { \
    local uint slm_raw[2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT + 2 * Q4MF_PRE_XT] __attribute__((aligned(64))); \
    local uint*  k_slm = slm_raw; \
    local uint*  v_slm = slm_raw + 2 * Q4MF_PRE_KT; \
    local float* x_slm = (local float*)(slm_raw + 2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT); \
    const int wg_q   = (int)get_group_id(0); \
    const int hk     = (int)get_group_id(1); \
    const int sid    = (int)get_group_id(2); \
    const int sg     = (int)get_sub_group_id(); \
    const int lane   = (int)get_sub_group_local_id(); \
    Q4MF_VLUT_KV_DECL_##TAG \
    const int gqa_h  = sg >> 1; \
    const int dh     = sg & 1; \
    const int gqa_n  = Hq / Hkv; \
    const int hvalid = (head_base + gqa_h) < gqa_n; \
    const int hq     = hk * gqa_n + head_base + gqa_h; \
    const int m0     = wg_q * 8; \
    const int q_cnt  = min(8, M - m0); \
    if (q_cnt <= 0) return; \
    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1; \
    int8 pr; \
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1); \
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3); \
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5); \
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7); \
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX); \
    const int pos_max   = sub_group_reduce_max((lane < q_cnt) ? pos_l : -1); \
    const int n_union   = union_cnt[wg_q]; \
    const int n_main    = (n_union + 3) >> 2; \
    const int tail_min  = ((pos_min + 1) >> 2) * 4; \
    const int tail_span = min(max(pos_max - tail_min + 1, 0), 16); \
    const int n_tiles   = n_main + ((tail_span > 0) ? 1 : 0); \
    const int t_per     = (n_tiles + num_splits - 1) / num_splits; \
    const int j_beg     = sid * t_per; \
    const int j_end     = min(j_beg + t_per, n_tiles); \
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f); \
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f); \
    float8 lp = (float8)(0.0f); \
    float8 m_max = (float8)(-1e29f); \
    if (j_beg < j_end) { \
        const int kv_tok_k = Hkv * (KROW); \
        const int kv_tok_v = Hkv * (VROW); \
        const int vp     = sg & 7; \
        const int vh     = sg >> 3; \
        const float LOG2E = 1.4426950408889634f; \
        global const int*   ug = union_g + (long)wg_q * 4096; \
        global const uchar* um = union_mask + (long)wg_q * 4096; \
        Q4MF_PRE_K_DECL_##KBITS(sg) \
        Q4MF_PRE_V_DECL_##VBITS(vh) \
        int ta_cur = -1, tb_cur = -1; \
        uint  gw = 0u, gw_nxt = 0u; \
        uchar mw = 0,  mw_nxt = 0; \
        if (j_beg < n_main) { \
            const int w0 = (j_beg & ~3) * 4; \
            if ((j_beg & 3) == 0) { \
                if (w0 < n_union) { \
                    gw_nxt = intel_sub_group_block_read((global const uint*)ug + w0); \
                    mw_nxt = intel_sub_group_block_read_uc(um + w0); \
                } \
            } else { \
                if (w0 < n_union) { \
                    gw = intel_sub_group_block_read((global const uint*)ug + w0); \
                    mw = intel_sub_group_block_read_uc(um + w0); \
                } \
                if (w0 + 16 < n_union) { \
                    gw_nxt = intel_sub_group_block_read((global const uint*)ug + w0 + 16); \
                    mw_nxt = intel_sub_group_block_read_uc(um + w0 + 16); \
                } \
            } \
        } \
        int t0, t1, t2, t3; \
        uint _am0, _am1, _am2, _am3; \
        Q4MF_VTILE(j_beg + 0, t0, _am0); \
        Q4MF_VTILE(j_beg + 1, t1, _am1); \
        Q4MF_VTILE(j_beg + 2, t2, _am2); \
        Q4MF_VTILE(j_beg + 3, t3, _am3); \
        uint am_q = (_am0 & 0xFFu) | ((_am1 & 0xFFu) << 8) | ((_am2 & 0xFFu) << 16) | ((_am3 & 0xFFu) << 24); \
        Q4MF_PRE_K_LOAD_##KBITS(t0); Q4MF_VSTORE_K_LUT(KBITS, 0, t0, klut_slm); \
        Q4MF_PRE_K_LOAD_##KBITS(t1); Q4MF_VSTORE_K_LUT(KBITS, 1, t1, klut_slm); \
        Q4MF_LOAD_V(VBITS, t0); Q4MF_VSTORE_V_LUT(VBITS, 0, ta_cur, tb_cur, Q4MF_PRE_VLUT_##TAG); \
        Q4MF_PRE_K_LOAD_##KBITS(t2); \
        Q4MF_LOAD_V(VBITS, t1); \
        float ks0 = Q4MF_SCALE(k_scale, t0), ks1 = Q4MF_SCALE(k_scale, t1), ks2 = Q4MF_SCALE(k_scale, t2); \
        float vs0 = Q4MF_SCALE(v_scale, t0), vs1 = Q4MF_SCALE(v_scale, t1), vs2 = Q4MF_SCALE(v_scale, t2); \
        short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0); \
        short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0); \
        if (hvalid) { \
            if (0 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 0) * Hq + hq) * 256 + dh * 128); q0.s0=(short)_qv.s0; q1.s0=(short)_qv.s1; q2.s0=(short)_qv.s2; q3.s0=(short)_qv.s3; q4.s0=(short)_qv.s4; q5.s0=(short)_qv.s5; q6.s0=(short)_qv.s6; q7.s0=(short)_qv.s7; } \
            if (1 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 1) * Hq + hq) * 256 + dh * 128); q0.s1=(short)_qv.s0; q1.s1=(short)_qv.s1; q2.s1=(short)_qv.s2; q3.s1=(short)_qv.s3; q4.s1=(short)_qv.s4; q5.s1=(short)_qv.s5; q6.s1=(short)_qv.s6; q7.s1=(short)_qv.s7; } \
            if (2 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 2) * Hq + hq) * 256 + dh * 128); q0.s2=(short)_qv.s0; q1.s2=(short)_qv.s1; q2.s2=(short)_qv.s2; q3.s2=(short)_qv.s3; q4.s2=(short)_qv.s4; q5.s2=(short)_qv.s5; q6.s2=(short)_qv.s6; q7.s2=(short)_qv.s7; } \
            if (3 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 3) * Hq + hq) * 256 + dh * 128); q0.s3=(short)_qv.s0; q1.s3=(short)_qv.s1; q2.s3=(short)_qv.s2; q3.s3=(short)_qv.s3; q4.s3=(short)_qv.s4; q5.s3=(short)_qv.s5; q6.s3=(short)_qv.s6; q7.s3=(short)_qv.s7; } \
            if (4 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 4) * Hq + hq) * 256 + dh * 128); q0.s4=(short)_qv.s0; q1.s4=(short)_qv.s1; q2.s4=(short)_qv.s2; q3.s4=(short)_qv.s3; q4.s4=(short)_qv.s4; q5.s4=(short)_qv.s5; q6.s4=(short)_qv.s6; q7.s4=(short)_qv.s7; } \
            if (5 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 5) * Hq + hq) * 256 + dh * 128); q0.s5=(short)_qv.s0; q1.s5=(short)_qv.s1; q2.s5=(short)_qv.s2; q3.s5=(short)_qv.s3; q4.s5=(short)_qv.s4; q5.s5=(short)_qv.s5; q6.s5=(short)_qv.s6; q7.s5=(short)_qv.s7; } \
            if (6 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 6) * Hq + hq) * 256 + dh * 128); q0.s6=(short)_qv.s0; q1.s6=(short)_qv.s1; q2.s6=(short)_qv.s2; q3.s6=(short)_qv.s3; q4.s6=(short)_qv.s4; q5.s6=(short)_qv.s5; q6.s6=(short)_qv.s6; q7.s6=(short)_qv.s7; } \
            if (7 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 7) * Hq + hq) * 256 + dh * 128); q0.s7=(short)_qv.s0; q1.s7=(short)_qv.s1; q2.s7=(short)_qv.s2; q3.s7=(short)_qv.s3; q4.s7=(short)_qv.s4; q5.s7=(short)_qv.s5; q6.s7=(short)_qv.s6; q7.s7=(short)_qv.s7; } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        local const uint* kqp = k_slm + 1024 * dh; \
        local const uint* vqp = v_slm + 1024 * dh; \
        local uint*       xwp = (local uint*)(x_slm + sg * 128); \
        local const uint* xrp = (local const uint*)(x_slm + (sg ^ 1) * 128); \
        for (int i = j_beg; i < j_end; ++i) { \
            const int cur = (i - j_beg) & 1; \
            float8 sc = (float8)(0.0f); \
            if (hvalid) { \
                local const uint* kb = kqp + cur * Q4MF_PRE_KT; \
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kb + 128 * 0)), sc); \
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kb + 128 * 1)), sc); \
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kb + 128 * 2)), sc); \
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kb + 128 * 3)), sc); \
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(intel_sub_group_block_read8(kb + 128 * 4)), sc); \
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(intel_sub_group_block_read8(kb + 128 * 5)), sc); \
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(intel_sub_group_block_read8(kb + 128 * 6)), sc); \
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(intel_sub_group_block_read8(kb + 128 * 7)), sc); \
                intel_sub_group_block_write8(xwp + cur * Q4MF_PRE_XT, as_uint8(sc)); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            Q4MF_VSTORE_K_LUT(KBITS, cur, t2, klut_slm); \
            Q4MF_PRE_K_LOAD_##KBITS(t3); \
            Q4MF_VSTORE_V_LUT(VBITS, cur ^ 1, ta_cur, tb_cur, Q4MF_PRE_VLUT_##TAG); \
            Q4MF_LOAD_V(VBITS, t2); \
            if (hvalid) { \
                sc = (sc + as_float8(intel_sub_group_block_read8(xrp + cur * Q4MF_PRE_XT))) * (scale * ks0); \
                const uint _amc = am_q & 0xFFu; \
                sc.s0 = ((_amc >> 0) & 1u) ? sc.s0 : -1e30f; sc.s1 = ((_amc >> 1) & 1u) ? sc.s1 : -1e30f; \
                sc.s2 = ((_amc >> 2) & 1u) ? sc.s2 : -1e30f; sc.s3 = ((_amc >> 3) & 1u) ? sc.s3 : -1e30f; \
                sc.s4 = ((_amc >> 4) & 1u) ? sc.s4 : -1e30f; sc.s5 = ((_amc >> 5) & 1u) ? sc.s5 : -1e30f; \
                sc.s6 = ((_amc >> 6) & 1u) ? sc.s6 : -1e30f; sc.s7 = ((_amc >> 7) & 1u) ? sc.s7 : -1e30f; \
                const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) | \
                                (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7); \
                if (sub_group_ballot(inc != 0).x != 0u) { \
                    float8 nm; \
                    nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1)); \
                    nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3)); \
                    nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5)); \
                    nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7)); \
                    const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max)); \
                    m_max = nm; \
                    o0 *= al; o1 *= al; o2 *= al; o3 *= al; o4 *= al; o5 *= al; o6 *= al; o7 *= al; \
                    lp *= al; \
                } \
                const float8 p = select((float8)(0.0f), native_exp2((sc - m_max) * LOG2E), isgreater(sc, -1e28f)); \
                lp += p; \
                const float8  pv      = p * vs0; \
                const ushort8 pb_hi_u = intel_convert_bfloat168_as_ushort8(pv); \
                const float8  pv_rem  = pv - as_float8(convert_uint8(pb_hi_u) << 16); \
                const short8  pb_hi   = as_short8(pb_hi_u); \
                const short8  pb_lo   = as_short8(intel_convert_bfloat168_as_ushort8(pv_rem)); \
                local const uint* vb_ = vqp + cur * Q4MF_PRE_VT; \
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 0)); o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o0); o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o0); } \
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 1)); o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o1); o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o1); } \
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 2)); o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o2); o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o2); } \
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 3)); o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o3); o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o3); } \
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 4)); o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o4); o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o4); } \
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 5)); o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o5); o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o5); } \
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 6)); o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o6); o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o6); } \
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 7)); o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o7); o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o7); } \
            } \
            t2 = t3; \
            uint _am_n; \
            Q4MF_VTILE(i + 4, t3, _am_n); \
            am_q = (am_q >> 8) | ((_am_n & 0xFFu) << 24); \
            ks0 = ks1; ks1 = ks2; \
            vs0 = vs1; vs1 = vs2; \
            if (t2 >= 4) { \
                const ulong _so2 = (ulong)(uint)t2 * (ulong)(uint)Hkv + hk; \
                ks2 = k_scale[_so2]; \
                vs2 = v_scale[_so2]; \
            } else { \
                const float _s2 = (t2 >= 0) ? 1.0f : 0.0f; \
                ks2 = _s2; vs2 = _s2; \
            } \
        } \
    } \
    if (hvalid) { \
        const long mo_h = (long)hq * num_splits + sid; \
        const long q_step_o  = (long)Hq * num_splits * 256; \
        const long q_step_ml = (long)Hq * num_splits * 2; \
        const long base_o  = ((long)m0 * Hq * num_splits + mo_h) * 256 + dh * 128; \
        const long base_ml = ((long)m0 * Hq * num_splits + mo_h) * 2; \
        Q4MF_VSTORE_ROW(0) Q4MF_VSTORE_ROW(1) Q4MF_VSTORE_ROW(2) Q4MF_VSTORE_ROW(3) \
        Q4MF_VSTORE_ROW(4) Q4MF_VSTORE_ROW(5) Q4MF_VSTORE_ROW(6) Q4MF_VSTORE_ROW(7) \
    } \
}

#define DEFINE_MANIFOLD_SPARSE_VERIFY_KERNEL(BITS, ROWBYTES) \
    DEFINE_MANIFOLD_SPARSE_VERIFY_KERNEL_KV(BITS, BITS, ROWBYTES, BITS, ROWBYTES)

#define DEFINE_MANIFOLD_KERNELS(BITS, BPER8, ROWBYTES, QUANT_FN, CB_ARR) \
    DEFINE_MANIFOLD_SCALAR_QUANT(BITS, QUANT_FN, CB_ARR) \
    DEFINE_MANIFOLD_ENTRYPOINTS(BITS, ROWBYTES)

DEFINE_MANIFOLD_KERNELS(2, 2,  64, q4mf_quant_2b, kMfCb2)
DEFINE_MANIFOLD_ENTRYPOINTS(s4d2, 64)
DEFINE_MANIFOLD_KERNELS(3, 3,  96, q4mf_quant_3b, kMfCb3)
DEFINE_MANIFOLD_KERNELS(4, 4, 128, q4mf_quant_4b, kMfCb4)
DEFINE_MANIFOLD_ENTRYPOINTS_KV(4_s4d2, 4, 128, s4d2, 64)
DEFINE_MANIFOLD_KERNELS(5, 5, 160, q4mf_quant_5b, kMfCb5)
#ifndef QWEN4_KV_MANIFOLD_DECODE128_ONLY
DEFINE_MANIFOLD_PREFILL_KERNEL(2,    64)
DEFINE_MANIFOLD_PREFILL_KERNEL(s4d2, 64)
DEFINE_MANIFOLD_PREFILL_KERNEL(3,    96)
DEFINE_MANIFOLD_PREFILL_KERNEL(4,   128)
DEFINE_MANIFOLD_PREFILL_KERNEL_KV(4_s4d2, 4, 128, s4d2, 64)
DEFINE_MANIFOLD_PREFILL_KERNEL(5,   160)
#define Q4MF_VTILE(J, TOK, AM) { \
    const int _q4j = (J); \
    if (_q4j >= j_end) { \
        TOK = -1; AM = 0u; \
    } else if (_q4j < n_main) { \
        if ((_q4j & 3) == 0) { \
            gw = gw_nxt; mw = mw_nxt; \
            const int _q4n = _q4j * 4 + 16; \
            if (_q4n < n_union) { \
                gw_nxt = intel_sub_group_block_read((global const uint*)ug + _q4n); \
                mw_nxt = intel_sub_group_block_read_uc(um + _q4n); \
            } \
        } \
        const uint _q4ix = (uint)(((_q4j & 3) << 2) + (lane >> 2)); \
        const uint _q4g  = intel_sub_group_shuffle(gw, _q4ix); \
        const uint _q4m  = (uint)intel_sub_group_shuffle(mw, _q4ix); \
        const int  _q4ok = (_q4j * 4 + (lane >> 2)) < n_union; \
        TOK = _q4ok ? (int)(_q4g << 2) + (lane & 3) : -1; \
        AM  = _q4ok ? _q4m : 0u; \
    } else { \
        TOK = (_q4j == n_main && lane < tail_span) ? (tail_min + lane) : -1; \
        AM  = q4mf_pre_tile_mask(_q4j, TOK, 1, pr, pos_min); \
    } \
}
#define Q4MF_VSTORE_ROW(R) if ((R) < q_cnt) { \
    intel_sub_group_block_write8( \
        (global uint*)(Mid_o + base_o + (long)(R) * q_step_o), \
        as_uint8((float8)(o0.s##R, o1.s##R, o2.s##R, o3.s##R, o4.s##R, o5.s##R, o6.s##R, o7.s##R))); \
    const float _l = sub_group_reduce_add(lp.s##R); \
    if (dh == 0 && lane == 0) { \
        Mid_ml[base_ml + (long)(R) * q_step_ml + 0] = (_l > 0.0f) ? m_max.s##R : -1e30f; \
        Mid_ml[base_ml + (long)(R) * q_step_ml + 1] = _l; \
    } \
}
DEFINE_MANIFOLD_SPARSE_VERIFY_KERNEL(2,    64)
DEFINE_MANIFOLD_SPARSE_VERIFY_KERNEL(s4d2, 64)
DEFINE_MANIFOLD_SPARSE_VERIFY_KERNEL(3,    96)
DEFINE_MANIFOLD_SPARSE_VERIFY_KERNEL(4,   128)
DEFINE_MANIFOLD_SPARSE_VERIFY_KERNEL_KV(4_s4d2, 4, 128, s4d2, 64)
DEFINE_MANIFOLD_SPARSE_VERIFY_KERNEL(5,   160)
#endif // QWEN4_KV_MANIFOLD_DECODE128_ONLY

// =========================================================================
// Asymmetric KV: K = INT8, V = Manifold4b (1M-context single-card layout).
//   K row: 256 B INT8 + FP32 scale (260 B), V row: 128 B 4-bit codes + FP32 scale (132 B), per (token, KV head).
//   Both sides live in the rotated domain (Cauchy-Schwarz gain + FWHT-256 on K, FWHT-256 on V), exactly like the
//   symmetric ManifoldKV kernels; only the K row format differs. K has no sink rows: positions 0..3 are INT8 like
//   every other token. V keeps the 4 exact rotated BF16 sink rows ([4, Hkv, 256]).
//   Attention output keeps the stage-2 FP32 layout: mid_o [M, Hq, num_splits, 256], mid_ml [M, Hq, num_splits, 2].
// =========================================================================

// INT8 rotated K: per-(token, head) scale amax / 127, round half to even, clamp +-127 (the rule of
// qwen4_qkv_gate_norm_rope_store_i8, applied after the FWHT). Lane owns dims 8*lane.. and 128 + 8*lane..
__attribute__((always_inline))
inline void q4ki8_store(float8 y0, float8 y1, int lane, global char* restrict dst_row, global float* restrict dst_scale) {
    const float8 a = fmax(fabs(y0), fabs(y1));
    const float m = fmax(fmax(fmax(a.s0, a.s1), fmax(a.s2, a.s3)), fmax(fmax(a.s4, a.s5), fmax(a.s6, a.s7)));
    const float amax = sub_group_reduce_max(m);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    vstore8(convert_char8(clamp(rint(y0 * inv), -127.0f, 127.0f)), 0, dst_row + lane * 8);
    vstore8(convert_char8(clamp(rint(y1 * inv), -127.0f, 127.0f)), 0, dst_row + 128 + lane * 8);
    if (lane == 0) *dst_scale = amax / 127.0f;
}

inline float8 q4ki8_dec8(uint2 w) {
    return convert_float8(as_char8(w));
}

// Grid: (Hq + Hkv, M, 1), Local: (16, 1, 1). Same Q / gate outputs as qwen4_qkv_gate_norm_rope_store_m4.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qkv_gate_rope_ki8_vmf4(
    global const ushort* restrict qkv_gate_in,  // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,    // [M]
    global const float*  restrict inv_freq,     // [32]
    global const ushort* restrict q_norm_w,     // [256] (1+w)
    global const ushort* restrict k_norm_w,     // [256] (1+w)
    global ushort*       restrict q_out,        // [M, Hq, 256] rotated BF16
    global ushort*       restrict gate_out,     // [M, Hq, 256]
    global char*         restrict k_cache,      // [max_seq, Hkv, 256] INT8 rotated
    global uchar*        restrict v_cache,      // [max_seq, Hkv, 128] Manifold4b codes
    global float*        restrict k_scale,      // [max_seq, Hkv] FP32
    global float*        restrict v_scale,      // [max_seq, Hkv] FP32
    global ushort*       restrict v_sink,       // [4, Hkv, 256] BF16 rotated
    const int Hq, const int Hkv, const float eps
) {
    const int h    = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int kv_pos = positions[m];
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;
    const int is_q = (h < Hq);
    const int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 512) : (row + (long)Hq * 512 + (long)hk * 256);
    float8 v0 = q4mf_load_bf16_8(src + lane * 8);
    float8 v1 = q4mf_load_bf16_8(src + 128 + lane * 8);
    const float sq = sub_group_reduce_add(q4mf_dot8(v0, v0) + q4mf_dot8(v1, v1));
    const float inv_r = rsqrt(sq * (1.0f / 256.0f) + eps);
    global const ushort* nw = is_q ? q_norm_w : k_norm_w;
    const float8 w0 = (float8)(1.0f) + q4mf_load_bf16_8(nw + lane * 8);
    const float8 w1 = (float8)(1.0f) + q4mf_load_bf16_8(nw + 128 + lane * 8);
    v0 = v0 * inv_r * w0;
    v1 = v1 * inv_r * w1;
    q4mf_partial_rope(&v0, lane, 0, kv_pos, (global const int*)0, m, inv_freq);
    float8 cs0, cs1;
    q4mf_cs_gains(is_q, w0, w1, is_q ? k_norm_w : q_norm_w, lane, &cs0, &cs1);
    v0 *= cs0;
    v1 *= cs1;
    q4mf_fwht256_sg16(&v0, &v1, lane);
    if (is_q) {
        global ushort* qd = q_out + ((long)m * Hq + h) * 256;
        q4mf_store_bf16_8(qd + lane * 8, v0);
        q4mf_store_bf16_8(qd + 128 + lane * 8, v1);
        global const uint4* gs = (global const uint4*)(row + (long)h * 512 + 256);
        global uint4* gd = (global uint4*)(gate_out + ((long)m * Hq + h) * 256);
        gd[lane]      = gs[lane];
        gd[16 + lane] = gs[16 + lane];
    } else {
        const long kv_row = (long)kv_pos * Hkv + hk;
        q4ki8_store(v0, v1, lane, k_cache + kv_row * 256, k_scale + kv_row);
        global const ushort* vsrc = row + (long)Hq * 512 + (long)(Hkv + hk) * 256;
        float8 u0 = q4mf_load_bf16_8(vsrc + lane * 8);
        float8 u1 = q4mf_load_bf16_8(vsrc + 128 + lane * 8);
        q4mf_fwht256_sg16(&u0, &u1, lane);
        const long sink_off = ((long)clamp(kv_pos, 0, 3) * Hkv + hk) * 256;
        q4mf_quant_store_4b(u0, u1, lane, 1, v_cache + kv_row * 128, v_scale + kv_row, kv_pos, v_sink + sink_off);
    }
}

// Decode attention. Grid: (num_splits, Hkv, M), Local: (16 * Hq / Hkv, 1, 1). Same split schedule and outputs as
// qwen4_attn_gqa_m4_d256.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_attn_gqa_ki8_vmf4_d256(
    global const ushort* restrict q_in,         // [M, Hq, 256] rotated BF16
    global const char*   restrict k_cache,      // [max_seq, Hkv, 256] INT8 rotated
    global const uchar*  restrict v_cache,      // [max_seq, Hkv, 128] Manifold4b codes
    global const float*  restrict k_scale,
    global const float*  restrict v_scale,
    global const ushort* restrict v_sink,       // [4, Hkv, 256] BF16 rotated
    global const int*    restrict positions,
    global float*        restrict mid_o,
    global float*        restrict mid_ml,
    global ushort*       restrict out_direct,
    const int Hq, const int Hkv, const int D, const int num_splits,
    const int sliding_window, const int ring_cap, const float scale
) {
    const int sp   = (int)get_group_id(0);
    const int hkv  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    const int hq   = hkv * G + sg;
    const int pos  = positions[m];
    int row_splits = (sliding_window > 0) ? ((pos < 128) ? 1 : 16)
        : ((pos < 16) ? 1 : ((pos < 128) ? 4 : ((pos < 2048) ? 16 :
          ((pos < 8192) ? 16 : ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))))));
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = -1e30f;
            mid_ml[base_ml + 1] = 0.0f;
        }
        return;
    }
    const int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    const int t_end   = pos + 1;
    const int total_len = t_end - t_start;
    const int chunk = (total_len + row_splits - 1) / row_splits;
    const int s0 = t_start + sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > t_end) s1 = t_end;
    Q4MF_DEC_LUT_DECL_4(dec_lut)
    barrier(CLK_LOCAL_MEM_FENCE);
    global const ushort* qptr = q_in + ((long)m * Hq + hq) * D;
    const float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale;
    const float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale;
    float8 ov0 = (float8)(0.0f);
    float8 ov1 = (float8)(0.0f);
    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    // G >= 8 (Qwen4 G=8 and Flash-Next G=12): 8 sub-groups stage 8 tokens' K/V rows into SLM once instead of G times.
    local uint  dk_slm[8][64] __attribute__((aligned(64)));
    local uint  dv_slm[8][32] __attribute__((aligned(64)));
    local float dks_slm[8];
    local float dvs_slm[8];
    if (G >= 8) {
        const int ring_step8 = (ring_cap > 0) ? (8 % ring_cap) : 8;
        const int ring_sg = (ring_cap > 0) ? (sg % ring_cap) : sg;
        int tb_slot = (ring_cap > 0) ? (s0 % ring_cap) : s0;
        for (int tb = s0; tb < s1; tb += 8) {
            const int ntok = min(8, s1 - tb);
            if (sg < ntok) {
                int my_slot = tb_slot + ring_sg;
                if (ring_cap > 0 && my_slot >= ring_cap) my_slot -= ring_cap;
                const long so_ = (long)my_slot * Hkv + hkv;
                const uint4 kp = intel_sub_group_block_read4((global const uint*)(k_cache + so_ * 256));
                const uint2 vp = intel_sub_group_block_read2((global const uint*)(v_cache + so_ * 128));
                const float ksi = k_scale[so_];
                const float vsi = v_scale[so_];
                dk_slm[sg][lane] = kp.s0; dk_slm[sg][16 + lane] = kp.s1;
                dk_slm[sg][32 + lane] = kp.s2; dk_slm[sg][48 + lane] = kp.s3;
                dv_slm[sg][lane] = vp.s0; dv_slm[sg][16 + lane] = vp.s1;
                if (lane == 0) { dks_slm[sg] = ksi; dvs_slm[sg] = vsi; }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            int slot = tb_slot;
            for (int j = 0; j < ntok; ++j) {
                const float8 kf0 = q4ki8_dec8(vload2(lane, dk_slm[j]));
                const float8 kf1 = q4ki8_dec8(vload2(16 + lane, dk_slm[j]));
                float8 vf0, vf1;
                float vs;
                if (slot < 4) {
                    const long so = ((long)slot * Hkv + hkv) * 256;
                    vf0 = q4mf_load_bf16_8(v_sink + so + lane * 8);
                    vf1 = q4mf_load_bf16_8(v_sink + so + 128 + lane * 8);
                    vs = 1.0f;
                } else {
                    q4mf_slm_unpack_v_4b(dv_slm[j], lane, dec_lut, &vf0, &vf1);
                    vs = dvs_slm[j];
                }
                const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * dks_slm[j];
                const float new_m = fmax(m_max, sc);
                const float alpha = native_exp2((m_max - new_m) * LOG2E);
                const float beta  = native_exp2((sc - new_m) * LOG2E);
                ov0 = fma(vf0, (float8)(beta * vs), ov0 * alpha);
                ov1 = fma(vf1, (float8)(beta * vs), ov1 * alpha);
                l_sum = fma(l_sum, alpha, beta);
                m_max = new_m;
                slot = (ring_cap > 0 && slot + 1 == ring_cap) ? 0 : slot + 1;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            tb_slot += ring_step8;
            if (ring_cap > 0 && tb_slot >= ring_cap) tb_slot -= ring_cap;
        }
    } else {
        int slot = (ring_cap > 0) ? (s0 % ring_cap) : s0;
        for (int t = s0; t < s1; ++t) {
            const long kv_row = (long)slot * Hkv + hkv;
            global const char* kp = k_cache + kv_row * 256;
            const float8 kf0 = convert_float8(vload8(0, kp + lane * 8));
            const float8 kf1 = convert_float8(vload8(0, kp + 128 + lane * 8));
            float8 vf0, vf1;
            float vs;
            if (slot < 4) {
                const long so = ((long)slot * Hkv + hkv) * 256;
                vf0 = q4mf_load_bf16_8(v_sink + so + lane * 8);
                vf1 = q4mf_load_bf16_8(v_sink + so + 128 + lane * 8);
                vs = 1.0f;
            } else {
                const uint2 pv = intel_sub_group_block_read2((global const uint*)(v_cache + kv_row * 128));
                vf0 = q4mf_dec8_4b(pv.s0, dec_lut, lane);
                vf1 = q4mf_dec8_4b(pv.s1, dec_lut, lane);
                vs = v_scale[kv_row];
            }
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * k_scale[kv_row];
            const float new_m = fmax(m_max, sc);
            const float alpha = native_exp2((m_max - new_m) * LOG2E);
            const float beta  = native_exp2((sc - new_m) * LOG2E);
            ov0 = fma(vf0, (float8)(beta * vs), ov0 * alpha);
            ov1 = fma(vf1, (float8)(beta * vs), ov1 * alpha);
            l_sum = fma(l_sum, alpha, beta);
            m_max = new_m;
            slot = (ring_cap > 0 && slot + 1 == ring_cap) ? 0 : slot + 1;
        }
    }
    q4mf_fwht256_sg16(&ov0, &ov1, lane);
    if (num_splits == 1) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global ushort* dst = out_direct + ((long)m * Hq + hq) * D;
        q4mf_store_bf16_8(dst + lane * 8, ov0 * inv_l);
        q4mf_store_bf16_8(dst + 128 + lane * 8, ov1 * inv_l);
    } else {
        const long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;
        vstore8(ov0, 0, mid_o + base_o + lane * 8);
        vstore8(ov1, 0, mid_o + base_o + 128 + lane * 8);
        if (lane == 0) {
            const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = m_max;
            mid_ml[base_ml + 1] = l_sum;
        }
    }
}

// Sparse QSA stage 1 over the indexer's selected 4-token groups (+ the causal tail). Grid: (Hkv, num_splits, M),
// Local: (128, 1, 1). Same group schedule, double-buffered SLM staging, and Mid_o / Mid_ml outputs as
// qwen4_qsa_sparse_attn_stage1_m4.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_sparse_s1_ki8_vmf4(
    global const ushort* restrict Q,            // [M, Hq, 256] rotated BF16
    global const char*   restrict K_cache,      // [max_seq, Hkv, 256] INT8 rotated
    global const uchar*  restrict V_cache,      // [max_seq, Hkv, 128] Manifold4b codes
    global const float*  restrict K_scale,
    global const float*  restrict V_scale,
    global const ushort* restrict V_sink,       // [4, Hkv, 256] BF16 rotated
    global const int*    restrict sel_groups,   // [M, 512] group ids, -1 = empty
    global const int*    restrict positions,
    global float*        restrict Mid_o,
    global float*        restrict Mid_ml,
    const int Hq, const int Hkv, const int num_splits, const float scale, const int head_base
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int gqa  = Hq / Hkv;
    const int hq   = hkv * gqa + min(head_base + sg, gqa - 1);
    local uint  k_slm[2][8][64] __attribute__((aligned(64)));
    local uint  v_slm[2][8][32] __attribute__((aligned(64)));
    local float ks_slm[2][8];
    local float vs_slm[2][8];
    local int   tp_slm[2][8];
    local int   g_slm[64];
    const int pos  = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;
    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int b0 = (sid * total_blks) / num_splits;
    const int b1 = ((sid + 1) * total_blks) / num_splits;
    const int nb = max(0, b1 - b0);
    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }
    Q4MF_DEC_LUT_DECL_4(dec_lut)
    global const ushort* qptr = Q + ((long)m * Hq + hq) * 256;
    const float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale;
    const float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale;
    float8 ov0 = (float8)(0.0f);
    float8 ov1 = (float8)(0.0f);
    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    int bi = 0;
    int cur_ntok = 0;
    {
        int tp = -1;
        int _nt = 0, _grps = 0;
        while (bi < nb && _grps < 2) {
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2);
            ++bi;
            if (_g == -1) continue;
            const int _bp = (_g == -2) ? tail_start : (_g << 2);
            const int _gl = (_g == -2) ? tail_len : 4;
            if (sg >= _nt && sg < _nt + _gl) tp = _bp + (sg - _nt);
            _nt += _gl;
            ++_grps;
        }
        cur_ntok = _nt;
        const long so_ = (long)max(tp, 0) * Hkv + hkv;
        const uint4 kp = intel_sub_group_block_read4((global const uint*)(K_cache + so_ * 256));
        const uint2 vp = intel_sub_group_block_read2((global const uint*)(V_cache + so_ * 128));
        const float ksi = K_scale[so_];
        const float vsi = V_scale[so_];
        if (tp >= 0) {
            k_slm[0][sg][lane] = kp.s0; k_slm[0][sg][16 + lane] = kp.s1;
            k_slm[0][sg][32 + lane] = kp.s2; k_slm[0][sg][48 + lane] = kp.s3;
            v_slm[0][sg][lane] = vp.s0; v_slm[0][sg][16 + lane] = vp.s1;
            if (lane == 0) { ks_slm[0][sg] = ksi; vs_slm[0][sg] = vsi; tp_slm[0][sg] = tp; }
        }
    }
    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        int nxt_tp = -1;
        {
            int _nt = 0, _grps = 0;
            while (bi < nb && _grps < 2) {
                const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2);
                ++bi;
                if (_g == -1) continue;
                const int _bp = (_g == -2) ? tail_start : (_g << 2);
                const int _gl = (_g == -2) ? tail_len : 4;
                if (sg >= _nt && sg < _nt + _gl) nxt_tp = _bp + (sg - _nt);
                _nt += _gl;
                ++_grps;
            }
            nxt_ntok = _nt;
        }
        const long nso_ = (long)max(nxt_tp, 0) * Hkv + hkv;
        const uint4 nkp = intel_sub_group_block_read4((global const uint*)(K_cache + nso_ * 256));
        const uint2 nvp = intel_sub_group_block_read2((global const uint*)(V_cache + nso_ * 128));
        const float nksi = K_scale[nso_];
        const float nvsi = V_scale[nso_];
        for (int t = 0; t < cur_ntok; ++t) {
            const int tp = tp_slm[cur_buf][t];
            const float8 kf0 = q4ki8_dec8(vload2(lane, k_slm[cur_buf][t]));
            const float8 kf1 = q4ki8_dec8(vload2(16 + lane, k_slm[cur_buf][t]));
            float8 vf0, vf1;
            float vs;
            if (tp < 4) {
                const long so = ((long)tp * Hkv + hkv) * 256;
                vf0 = q4mf_load_bf16_8(V_sink + so + lane * 8);
                vf1 = q4mf_load_bf16_8(V_sink + so + 128 + lane * 8);
                vs = 1.0f;
            } else {
                q4mf_slm_unpack_v_4b(v_slm[cur_buf][t], lane, dec_lut, &vf0, &vf1);
                vs = vs_slm[cur_buf][t];
            }
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks_slm[cur_buf][t];
            const float new_m = fmax(m_max, sc);
            const float alpha = native_exp2((m_max - new_m) * LOG2E);
            const float p_val = native_exp2((sc - new_m) * LOG2E);
            ov0 = fma(vf0, (float8)(p_val * vs), ov0 * alpha);
            ov1 = fma(vf1, (float8)(p_val * vs), ov1 * alpha);
            l_sum = fma(l_sum, alpha, p_val);
            m_max = new_m;
        }
        if (nxt_tp >= 0) {
            k_slm[nxt_buf][sg][lane] = nkp.s0; k_slm[nxt_buf][sg][16 + lane] = nkp.s1;
            k_slm[nxt_buf][sg][32 + lane] = nkp.s2; k_slm[nxt_buf][sg][48 + lane] = nkp.s3;
            v_slm[nxt_buf][sg][lane] = nvp.s0; v_slm[nxt_buf][sg][16 + lane] = nvp.s1;
            if (lane == 0) { ks_slm[nxt_buf][sg] = nksi; vs_slm[nxt_buf][sg] = nvsi; tp_slm[nxt_buf][sg] = nxt_tp; }
        }
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    if (head_base + sg < gqa) {
        q4mf_fwht256_sg16(&ov0, &ov1, lane);
        const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
        vstore8(ov0, 0, Mid_o + mo + lane * 8);
        vstore8(ov1, 0, Mid_o + mo + 128 + lane * 8);
        if (lane == 0) {
            const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
            Mid_ml[ml + 0] = m_max;
            Mid_ml[ml + 1] = l_sum;
        }
    }
}

// 1-pass GQA-12 sparse QSA stage 1 for asymmetric K = INT8 / V = Manifold4b (Flash-Next 180B: Hq=24, Hkv=2, gqa=12).
// Grid: (Hkv, num_splits, M), Local: (192, 1, 1) = 12 subgroups (all 12 GQA heads in ONE launch).
// SGs 0..7 stage 8 tokens (2 groups) into SLM; all 12 SGs read each tile once (2x less KV DRAM traffic,
// 2x fewer launches vs two head_base=0,8 passes). 0-ULP bit-identical to qwen4_qsa_sparse_s1_ki8_vmf4.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_sparse_s1_ki8_vmf4_g12(
    global const ushort* restrict Q,            // [M, Hq, 256] rotated BF16
    global const char*   restrict K_cache,      // [max_seq, Hkv, 256] INT8 rotated
    global const uchar*  restrict V_cache,      // [max_seq, Hkv, 128] Manifold4b codes
    global const float*  restrict K_scale,
    global const float*  restrict V_scale,
    global const ushort* restrict V_sink,       // [4, Hkv, 256] BF16 rotated
    global const int*    restrict sel_groups,   // [M, 512] group ids, -1 = empty
    global const int*    restrict positions,
    global float*        restrict Mid_o,
    global float*        restrict Mid_ml,
    const int Hq, const int Hkv, const int num_splits, const float scale
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..11
    const int lane = lid & 15;
    const int hq   = hkv * 12 + sg;
    local uint  k_slm[2][8][64] __attribute__((aligned(64)));
    local uint  v_slm[2][8][32] __attribute__((aligned(64)));
    local float ks_slm[2][8];
    local float vs_slm[2][8];
    local int   tp_slm[2][8];
    local int   g_slm[64];
    const int pos  = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;
    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int b0 = (sid * total_blks) / num_splits;
    const int b1 = ((sid + 1) * total_blks) / num_splits;
    const int nb = max(0, b1 - b0);
    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }
    Q4MF_DEC_LUT_DECL_4(dec_lut)
    global const ushort* qptr = Q + ((long)m * Hq + hq) * 256;
    const float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale;
    const float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale;
    float8 ov0 = (float8)(0.0f);
    float8 ov1 = (float8)(0.0f);
    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    int bi = 0;
    int cur_ntok = 0;
    {
        int tp = -1;
        int _nt = 0, _grps = 0;
        while (bi < nb && _grps < 2) {
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2);
            ++bi;
            if (_g == -1) continue;
            const int _bp = (_g == -2) ? tail_start : (_g << 2);
            const int _gl = (_g == -2) ? tail_len : 4;
            if (sg < 8 && sg >= _nt && sg < _nt + _gl) tp = _bp + (sg - _nt);
            _nt += _gl;
            ++_grps;
        }
        cur_ntok = _nt;
        if (sg < 8) {
            const long so_ = (long)max(tp, 0) * Hkv + hkv;
            const uint4 kp = intel_sub_group_block_read4((global const uint*)(K_cache + so_ * 256));
            const uint2 vp = intel_sub_group_block_read2((global const uint*)(V_cache + so_ * 128));
            const float ksi = K_scale[so_];
            const float vsi = V_scale[so_];
            if (tp >= 0) {
                k_slm[0][sg][lane] = kp.s0; k_slm[0][sg][16 + lane] = kp.s1;
                k_slm[0][sg][32 + lane] = kp.s2; k_slm[0][sg][48 + lane] = kp.s3;
                v_slm[0][sg][lane] = vp.s0; v_slm[0][sg][16 + lane] = vp.s1;
                if (lane == 0) { ks_slm[0][sg] = ksi; vs_slm[0][sg] = vsi; tp_slm[0][sg] = tp; }
            }
        }
    }
    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        int nxt_tp = -1;
        {
            int _nt = 0, _grps = 0;
            while (bi < nb && _grps < 2) {
                const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2);
                ++bi;
                if (_g == -1) continue;
                const int _bp = (_g == -2) ? tail_start : (_g << 2);
                const int _gl = (_g == -2) ? tail_len : 4;
                if (sg < 8 && sg >= _nt && sg < _nt + _gl) nxt_tp = _bp + (sg - _nt);
                _nt += _gl;
                ++_grps;
            }
            nxt_ntok = _nt;
        }
        uint4 nkp = (uint4)(0u);
        uint2 nvp = (uint2)(0u);
        float nksi = 0.0f, nvsi = 0.0f;
        if (sg < 8) {
            const long nso_ = (long)max(nxt_tp, 0) * Hkv + hkv;
            nkp = intel_sub_group_block_read4((global const uint*)(K_cache + nso_ * 256));
            nvp = intel_sub_group_block_read2((global const uint*)(V_cache + nso_ * 128));
            nksi = K_scale[nso_];
            nvsi = V_scale[nso_];
        }
        for (int t = 0; t < cur_ntok; ++t) {
            const int tp = tp_slm[cur_buf][t];
            const float8 kf0 = q4ki8_dec8(vload2(lane, k_slm[cur_buf][t]));
            const float8 kf1 = q4ki8_dec8(vload2(16 + lane, k_slm[cur_buf][t]));
            float8 vf0, vf1;
            float vs;
            if (tp < 4) {
                const long so = ((long)tp * Hkv + hkv) * 256;
                vf0 = q4mf_load_bf16_8(V_sink + so + lane * 8);
                vf1 = q4mf_load_bf16_8(V_sink + so + 128 + lane * 8);
                vs = 1.0f;
            } else {
                q4mf_slm_unpack_v_4b(v_slm[cur_buf][t], lane, dec_lut, &vf0, &vf1);
                vs = vs_slm[cur_buf][t];
            }
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks_slm[cur_buf][t];
            const float new_m = fmax(m_max, sc);
            const float alpha = native_exp2((m_max - new_m) * LOG2E);
            const float p_val = native_exp2((sc - new_m) * LOG2E);
            ov0 = fma(vf0, (float8)(p_val * vs), ov0 * alpha);
            ov1 = fma(vf1, (float8)(p_val * vs), ov1 * alpha);
            l_sum = fma(l_sum, alpha, p_val);
            m_max = new_m;
        }
        if (sg < 8 && nxt_tp >= 0) {
            k_slm[nxt_buf][sg][lane] = nkp.s0; k_slm[nxt_buf][sg][16 + lane] = nkp.s1;
            k_slm[nxt_buf][sg][32 + lane] = nkp.s2; k_slm[nxt_buf][sg][48 + lane] = nkp.s3;
            v_slm[nxt_buf][sg][lane] = nvp.s0; v_slm[nxt_buf][sg][16 + lane] = nvp.s1;
            if (lane == 0) { ks_slm[nxt_buf][sg] = nksi; vs_slm[nxt_buf][sg] = nvsi; tp_slm[nxt_buf][sg] = nxt_tp; }
        }
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    q4mf_fwht256_sg16(&ov0, &ov1, lane);
    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
    vstore8(ov0, 0, Mid_o + mo + lane * 8);
    vstore8(ov1, 0, Mid_o + mo + 128 + lane * 8);
    if (lane == 0) {
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
        Mid_ml[ml + 0] = m_max;
        Mid_ml[ml + 1] = l_sum;
    }
}

// Compact 1 KiB (256-entry) packed-BF16 Manifold4b LUT in SLM (16x smaller than 16 KiB lut_slm[4096],
// 1-cycle SLM gather without slow cross-lane sub_group_shuffle!).
#define Q4MF_LUT256_FILL_4(LUT) \
    if (sg == 0) { \
        const ushort _cb_l = f32_to_bf16(kMfCb4[lane]); \
        for (int _hi_i = 0; _hi_i < 16; ++_hi_i) { \
            const uint _hi_v = (uint)sub_group_broadcast(_cb_l, _hi_i) << 16; \
            (LUT)[_hi_i * 16 + lane] = (uint)_cb_l | _hi_v; \
        } \
    }
inline void q4mf_slm_unpack_v_4b_lut256(const local uint* row, const local uint* dlut, float8* out0, float8* out1) {
    const uint2 p = intel_sub_group_block_read2(row);
    const uint v0 = p.s0, v1 = p.s1;
    *out0 = q4mf_bf16pairs_to_f8(dlut[v0 & 0xFFu], dlut[(v0 >> 8) & 0xFFu], dlut[(v0 >> 16) & 0xFFu], dlut[(v0 >> 24) & 0xFFu]);
    *out1 = q4mf_bf16pairs_to_f8(dlut[v1 & 0xFFu], dlut[(v1 >> 8) & 0xFFu], dlut[(v1 >> 16) & 0xFFu], dlut[(v1 >> 24) & 0xFFu]);
}
inline uint4 q4mf_dec8_4b_lut256_u4(uint v, const local uint* dlut) {
    return (uint4)(dlut[v & 0xFFu], dlut[(v >> 8) & 0xFFu], dlut[(v >> 16) & 0xFFu], dlut[(v >> 24) & 0xFFu]);
}

// 1-pass GQA-12 sparse QSA stage 1, 1 Q head/SG (12 SGs = 192 thr), 1 KiB lut256 -> 7,616 B SLM (vs 22,976 B).
// Eliminates the 16 KiB per-WG LUT fill on short decode/verify splits; 0-ULP bit-identical to g12.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(192, 1, 1)))
kernel void qwen4_qsa_sparse_s1_ki8_vmf4_g12_lut256(
    global const ushort* restrict Q,            // [M, Hq, 256] rotated BF16
    global const char*   restrict K_cache,      // [max_seq, Hkv, 256] INT8 rotated
    global const uchar*  restrict V_cache,      // [max_seq, Hkv, 128] Manifold4b codes
    global const float*  restrict K_scale,
    global const float*  restrict V_scale,
    global const ushort* restrict V_sink,       // [4, Hkv, 256] BF16 rotated
    global const int*    restrict sel_groups,   // [M, 512] group ids, -1 = empty
    global const int*    restrict positions,
    global float*        restrict Mid_o,
    global float*        restrict Mid_ml,
    const int Hq, const int Hkv, const int num_splits, const float scale
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..11
    const int lane = lid & 15;
    const int hq   = hkv * 12 + sg;
    local uint  k_slm[2][8][64] __attribute__((aligned(64)));
    local uint  v_slm[2][8][32] __attribute__((aligned(64)));
    local uint  lut256[256]     __attribute__((aligned(64)));
    local float ks_slm[2][8];
    local float vs_slm[2][8];
    local int   tp_slm[2][8];
    local int   g_slm[64];
    Q4MF_LUT256_FILL_4(lut256)
    const int pos  = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;
    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int b0 = (sid * total_blks) / num_splits;
    const int b1 = ((sid + 1) * total_blks) / num_splits;
    const int nb = max(0, b1 - b0);
    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }
    global const ushort* qptr = Q + ((long)m * Hq + hq) * 256;
    const float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale;
    const float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale;
    float8 ov0 = (float8)(0.0f);
    float8 ov1 = (float8)(0.0f);
    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    int bi = 0, cur_ntok = 0;
    {
        int tp = -1;
        int _nt = 0, _grps = 0;
        while (bi < nb && _grps < 2) {
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2);
            ++bi;
            if (_g == -1) continue;
            const int _bp = (_g == -2) ? tail_start : (_g << 2);
            const int _gl = (_g == -2) ? tail_len : 4;
            if (sg < 8 && sg >= _nt && sg < _nt + _gl) tp = _bp + (sg - _nt);
            _nt += _gl;
            ++_grps;
        }
        cur_ntok = _nt;
        if (sg < 8) {
            const long so_ = (long)max(tp, 0) * Hkv + hkv;
            const uint4 kp = intel_sub_group_block_read4((global const uint*)(K_cache + so_ * 256));
            const uint2 vp = intel_sub_group_block_read2((global const uint*)(V_cache + so_ * 128));
            const float ksi = K_scale[so_];
            const float vsi = V_scale[so_];
            if (tp >= 0) {
                k_slm[0][sg][lane] = kp.s0; k_slm[0][sg][16 + lane] = kp.s1;
                k_slm[0][sg][32 + lane] = kp.s2; k_slm[0][sg][48 + lane] = kp.s3;
                v_slm[0][sg][lane] = vp.s0; v_slm[0][sg][16 + lane] = vp.s1;
                if (lane == 0) { ks_slm[0][sg] = ksi; vs_slm[0][sg] = vsi; tp_slm[0][sg] = tp; }
            }
        }
    }
    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0, nxt_tp = -1;
        {
            int _nt = 0, _grps = 0;
            while (bi < nb && _grps < 2) {
                const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2);
                ++bi;
                if (_g == -1) continue;
                const int _bp = (_g == -2) ? tail_start : (_g << 2);
                const int _gl = (_g == -2) ? tail_len : 4;
                if (sg < 8 && sg >= _nt && sg < _nt + _gl) nxt_tp = _bp + (sg - _nt);
                _nt += _gl;
                ++_grps;
            }
            nxt_ntok = _nt;
        }
        uint4 nkp = (uint4)(0u);
        uint2 nvp = (uint2)(0u);
        float nksi = 0.0f, nvsi = 0.0f;
        if (sg < 8) {
            const long nso_ = (long)max(nxt_tp, 0) * Hkv + hkv;
            nkp = intel_sub_group_block_read4((global const uint*)(K_cache + nso_ * 256));
            nvp = intel_sub_group_block_read2((global const uint*)(V_cache + nso_ * 128));
            nksi = K_scale[nso_];
            nvsi = V_scale[nso_];
        }
        for (int t = 0; t < cur_ntok; ++t) {
            const int tp = tp_slm[cur_buf][t];
            const float8 kf0 = q4ki8_dec8(vload2(lane, k_slm[cur_buf][t]));
            const float8 kf1 = q4ki8_dec8(vload2(16 + lane, k_slm[cur_buf][t]));
            float8 vf0, vf1;
            float vs;
            if (tp < 4) {
                const long so = ((long)tp * Hkv + hkv) * 256;
                vf0 = q4mf_load_bf16_8(V_sink + so + lane * 8);
                vf1 = q4mf_load_bf16_8(V_sink + so + 128 + lane * 8);
                vs = 1.0f;
            } else {
                q4mf_slm_unpack_v_4b_lut256(v_slm[cur_buf][t], lut256, &vf0, &vf1);
                vs = vs_slm[cur_buf][t];
            }
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks_slm[cur_buf][t];
            const float new_m = fmax(m_max, sc);
            const float alpha = native_exp2((m_max - new_m) * LOG2E);
            const float p_val = native_exp2((sc - new_m) * LOG2E);
            ov0 = fma(vf0, (float8)(p_val * vs), ov0 * alpha);
            ov1 = fma(vf1, (float8)(p_val * vs), ov1 * alpha);
            l_sum = fma(l_sum, alpha, p_val);
            m_max = new_m;
        }
        if (sg < 8 && nxt_tp >= 0) {
            k_slm[nxt_buf][sg][lane] = nkp.s0; k_slm[nxt_buf][sg][16 + lane] = nkp.s1;
            k_slm[nxt_buf][sg][32 + lane] = nkp.s2; k_slm[nxt_buf][sg][48 + lane] = nkp.s3;
            v_slm[nxt_buf][sg][lane] = nvp.s0; v_slm[nxt_buf][sg][16 + lane] = nvp.s1;
            if (lane == 0) { ks_slm[nxt_buf][sg] = nksi; vs_slm[nxt_buf][sg] = nvsi; tp_slm[nxt_buf][sg] = nxt_tp; }
        }
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    q4mf_fwht256_sg16(&ov0, &ov1, lane);
    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
    vstore8(ov0, 0, Mid_o + mo + lane * 8);
    vstore8(ov1, 0, Mid_o + mo + 128 + lane * 8);
    if (lane == 0) {
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
        Mid_ml[ml + 0] = m_max;
        Mid_ml[ml + 1] = l_sum;
    }
}

// 1-pass GQA-12 sparse QSA stage 1, 2 Q heads/SG (6 SGs = 96 thr, 1 KiB lut256 -> 7,616 B SLM).
// Fits 10 WGs/Xe-core = 320 WGs/wave on B70 (covers M=1..10 at Hkv=1, splits=32 in 1 wave vs 5 WGs/core cliff at M=6).
// 0-ULP bit-identical to qwen4_qsa_sparse_s1_ki8_vmf4_g12 and shares every K/V unpack across 2 heads.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(96, 1, 1)))
kernel void qwen4_qsa_sparse_s1_ki8_vmf4_g12_h2(
    global const ushort* restrict Q,            // [M, Hq, 256] rotated BF16
    global const char*   restrict K_cache,      // [max_seq, Hkv, 256] INT8 rotated
    global const uchar*  restrict V_cache,      // [max_seq, Hkv, 128] Manifold4b codes
    global const float*  restrict K_scale,
    global const float*  restrict V_scale,
    global const ushort* restrict V_sink,       // [4, Hkv, 256] BF16 rotated
    global const int*    restrict sel_groups,   // [M, 512] group ids, -1 = empty
    global const int*    restrict positions,
    global float*        restrict Mid_o,
    global float*        restrict Mid_ml,
    const int Hq, const int Hkv, const int num_splits, const float scale
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..5 (owns heads 2*sg and 2*sg+1)
    const int lane = lid & 15;
    const int hq0  = hkv * 12 + sg * 2;
    const int hq1  = hq0 + 1;
    local uint  k_slm[2][8][64] __attribute__((aligned(64)));
    local uint  v_slm[2][8][32] __attribute__((aligned(64)));
    local uint  lut256[256]     __attribute__((aligned(64)));
    local float ks_slm[2][8];
    local float vs_slm[2][8];
    local int   tp_slm[2][8];
    local int   g_slm[64];
    Q4MF_LUT256_FILL_4(lut256)
    const int pos  = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;
    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int b0 = (sid * total_blks) / num_splits;
    const int b1 = ((sid + 1) * total_blks) / num_splits;
    const int nb = max(0, b1 - b0);
    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }
    // Keep Q packed as BF16 uint4 (8 GRFs total vs 32 GRFs for float8) so 2-head SG stays 0-spill at 128-GRF!
    global const uint4* qptr0 = (global const uint4*)(Q + ((long)m * Hq + hq0) * 256);
    global const uint4* qptr1 = (global const uint4*)(Q + ((long)m * Hq + hq1) * 256);
    const uint4 q0a_pk = qptr0[lane], q0b_pk = qptr0[16 + lane];
    const uint4 q1a_pk = qptr1[lane], q1b_pk = qptr1[16 + lane];
    float8 o0a = (float8)(0.0f), o0b = (float8)(0.0f);
    float8 o1a = (float8)(0.0f), o1b = (float8)(0.0f);
    const float LOG2E = 1.4426950408889634f;
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    const int has_s1 = (sg < 2);
    const int slot1  = sg + 6;
    barrier(CLK_LOCAL_MEM_FENCE);
    int bi = 0, cur_ntok = 0;
    {
        int tp0 = -1, tp1 = -1;
        int _nt = 0, _grps = 0;
        while (bi < nb && _grps < 2) {
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2);
            ++bi;
            if (_g == -1) continue;
            const int _bp = (_g == -2) ? tail_start : (_g << 2);
            const int _gl = (_g == -2) ? tail_len : 4;
            if (sg >= _nt && sg < _nt + _gl) tp0 = _bp + (sg - _nt);
            if (has_s1 && slot1 >= _nt && slot1 < _nt + _gl) tp1 = _bp + (slot1 - _nt);
            _nt += _gl;
            ++_grps;
        }
        cur_ntok = _nt;
        {
            const long so_ = (long)max(tp0, 0) * Hkv + hkv;
            const uint4 kp = intel_sub_group_block_read4((global const uint*)(K_cache + so_ * 256));
            const uint2 vp = intel_sub_group_block_read2((global const uint*)(V_cache + so_ * 128));
            const float ksi = K_scale[so_], vsi = V_scale[so_];
            if (tp0 >= 0) {
                k_slm[0][sg][lane] = kp.s0; k_slm[0][sg][16 + lane] = kp.s1;
                k_slm[0][sg][32 + lane] = kp.s2; k_slm[0][sg][48 + lane] = kp.s3;
                v_slm[0][sg][lane] = vp.s0; v_slm[0][sg][16 + lane] = vp.s1;
                if (lane == 0) { ks_slm[0][sg] = ksi; vs_slm[0][sg] = vsi; tp_slm[0][sg] = tp0; }
            }
        }
        if (has_s1) {
            const long so_ = (long)max(tp1, 0) * Hkv + hkv;
            const uint4 kp = intel_sub_group_block_read4((global const uint*)(K_cache + so_ * 256));
            const uint2 vp = intel_sub_group_block_read2((global const uint*)(V_cache + so_ * 128));
            const float ksi = K_scale[so_], vsi = V_scale[so_];
            if (tp1 >= 0) {
                k_slm[0][slot1][lane] = kp.s0; k_slm[0][slot1][16 + lane] = kp.s1;
                k_slm[0][slot1][32 + lane] = kp.s2; k_slm[0][slot1][48 + lane] = kp.s3;
                v_slm[0][slot1][lane] = vp.s0; v_slm[0][slot1][16 + lane] = vp.s1;
                if (lane == 0) { ks_slm[0][slot1] = ksi; vs_slm[0][slot1] = vsi; tp_slm[0][slot1] = tp1; }
            }
        }
    }
    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0, ntp0 = -1, ntp1 = -1;
        {
            int _nt = 0, _grps = 0;
            while (bi < nb && _grps < 2) {
                const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2);
                ++bi;
                if (_g == -1) continue;
                const int _bp = (_g == -2) ? tail_start : (_g << 2);
                const int _gl = (_g == -2) ? tail_len : 4;
                if (sg >= _nt && sg < _nt + _gl) ntp0 = _bp + (sg - _nt);
                if (has_s1 && slot1 >= _nt && slot1 < _nt + _gl) ntp1 = _bp + (slot1 - _nt);
                _nt += _gl;
                ++_grps;
            }
            nxt_ntok = _nt;
        }
        const long nso0 = (long)max(ntp0, 0) * Hkv + hkv;
        const uint4 nkp0 = intel_sub_group_block_read4((global const uint*)(K_cache + nso0 * 256));
        const uint2 nvp0 = intel_sub_group_block_read2((global const uint*)(V_cache + nso0 * 128));
        const float nks0 = K_scale[nso0], nvs0 = V_scale[nso0];
        for (int t = 0; t < cur_ntok; ++t) {
            const int tp = tp_slm[cur_buf][t];
            const float8 kf0 = q4ki8_dec8(vload2(lane, k_slm[cur_buf][t]));
            const float8 kf1 = q4ki8_dec8(vload2(16 + lane, k_slm[cur_buf][t]));
            const float ks = ks_slm[cur_buf][t] * scale;
            const float sc0 = sub_group_reduce_add(
                q4mf_dot8(q4mf_bf16pairs_to_f8(q0a_pk.x, q0a_pk.y, q0a_pk.z, q0a_pk.w), kf0) +
                q4mf_dot8(q4mf_bf16pairs_to_f8(q0b_pk.x, q0b_pk.y, q0b_pk.z, q0b_pk.w), kf1)) * ks;
            const float sc1 = sub_group_reduce_add(
                q4mf_dot8(q4mf_bf16pairs_to_f8(q1a_pk.x, q1a_pk.y, q1a_pk.z, q1a_pk.w), kf0) +
                q4mf_dot8(q4mf_bf16pairs_to_f8(q1b_pk.x, q1b_pk.y, q1b_pk.z, q1b_pk.w), kf1)) * ks;
            float8 vf0, vf1;
            float vs;
            if (tp < 4) {
                const long so = ((long)tp * Hkv + hkv) * 256;
                vf0 = q4mf_load_bf16_8(V_sink + so + lane * 8);
                vf1 = q4mf_load_bf16_8(V_sink + so + 128 + lane * 8);
                vs = 1.0f;
            } else {
                q4mf_slm_unpack_v_4b_lut256(v_slm[cur_buf][t], lut256, &vf0, &vf1);
                vs = vs_slm[cur_buf][t];
            }
            {
                const float nm = fmax(m0, sc0);
                const float al = native_exp2((m0 - nm) * LOG2E);
                const float pv = native_exp2((sc0 - nm) * LOG2E);
                o0a = fma(vf0, (float8)(pv * vs), o0a * al);
                o0b = fma(vf1, (float8)(pv * vs), o0b * al);
                l0 = fma(l0, al, pv);
                m0 = nm;
            }
            {
                const float nm = fmax(m1, sc1);
                const float al = native_exp2((m1 - nm) * LOG2E);
                const float pv = native_exp2((sc1 - nm) * LOG2E);
                o1a = fma(vf0, (float8)(pv * vs), o1a * al);
                o1b = fma(vf1, (float8)(pv * vs), o1b * al);
                l1 = fma(l1, al, pv);
                m1 = nm;
            }
        }
        if (ntp0 >= 0) {
            k_slm[nxt_buf][sg][lane] = nkp0.s0; k_slm[nxt_buf][sg][16 + lane] = nkp0.s1;
            k_slm[nxt_buf][sg][32 + lane] = nkp0.s2; k_slm[nxt_buf][sg][48 + lane] = nkp0.s3;
            v_slm[nxt_buf][sg][lane] = nvp0.s0; v_slm[nxt_buf][sg][16 + lane] = nvp0.s1;
            if (lane == 0) { ks_slm[nxt_buf][sg] = nks0; vs_slm[nxt_buf][sg] = nvs0; tp_slm[nxt_buf][sg] = ntp0; }
        }
        if (has_s1 && ntp1 >= 0) {
            const long nso1 = (long)ntp1 * Hkv + hkv;
            const uint4 nkp1 = intel_sub_group_block_read4((global const uint*)(K_cache + nso1 * 256));
            const uint2 nvp1 = intel_sub_group_block_read2((global const uint*)(V_cache + nso1 * 128));
            const float nks1 = K_scale[nso1], nvs1 = V_scale[nso1];
            k_slm[nxt_buf][slot1][lane] = nkp1.s0; k_slm[nxt_buf][slot1][16 + lane] = nkp1.s1;
            k_slm[nxt_buf][slot1][32 + lane] = nkp1.s2; k_slm[nxt_buf][slot1][48 + lane] = nkp1.s3;
            v_slm[nxt_buf][slot1][lane] = nvp1.s0; v_slm[nxt_buf][slot1][16 + lane] = nvp1.s1;
            if (lane == 0) { ks_slm[nxt_buf][slot1] = nks1; vs_slm[nxt_buf][slot1] = nvs1; tp_slm[nxt_buf][slot1] = ntp1; }
        }
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    q4mf_fwht256_sg16(&o0a, &o0b, lane);
    {
        const long mo = (((long)m * Hq + hq0) * num_splits + sid) * 256;
        vstore8(o0a, 0, Mid_o + mo + lane * 8);
        vstore8(o0b, 0, Mid_o + mo + 128 + lane * 8);
        if (lane == 0) {
            const long ml = (((long)m * Hq + hq0) * num_splits + sid) * 2;
            Mid_ml[ml + 0] = m0; Mid_ml[ml + 1] = l0;
        }
    }
    q4mf_fwht256_sg16(&o1a, &o1b, lane);
    {
        const long mo = (((long)m * Hq + hq1) * num_splits + sid) * 256;
        vstore8(o1a, 0, Mid_o + mo + lane * 8);
        vstore8(o1b, 0, Mid_o + mo + 128 + lane * 8);
        if (lane == 0) {
            const long ml = (((long)m * Hq + hq1) * num_splits + sid) * 2;
            Mid_ml[ml + 0] = m1; Mid_ml[ml + 1] = l1;
        }
    }
}

// =========================================================================
// Asymmetric K = INT8 / V = Manifold4b XMX FlashAttention prefill v2.
//   Grid: ((M + 7) / 8, Hkv, 1), Local: (256, 1, 1) [16 SGs = 8 GQA heads x 2 D-halves].
//   qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12: same grid, Local (384, 1, 1) [24 SGs = 12 GQA heads x 2 D-halves], so a
//   gqa = 12 model stages each K/V tile once instead of once per 8-head pass. Both kernels run one body: subgroup
//   (head, D-half) does the same arithmetic on the same SLM tile, so the output bits match the two-pass launch.
//   Covers both dense (is_sparse = 0) and sparse QSA (is_sparse = 1, union_g / union_mask / union_cnt).
//   K is rotated INT8 with no sink rows (positions 0..3 use k_cache + k_scale like every other token;
//   INT8 -> BF16 conversion is exact). V is rotated Manifold4b with 4 exact rotated BF16 sink rows in
//   v_sink (positions 0..3 use v_sink with vs = 1.0f; positions >= 4 decode via the 16 KiB BF16 LUT with
//   v_scale). Fused in-epilogue FWHT-256 unrotates output back to model space in BF16.
// =========================================================================
#ifndef QWEN4_KV_MANIFOLD_DECODE128_ONLY
#define Q4KI8_SCALE(S, TL) (((TL) >= 0) ? (S)[(ulong)(uint)(TL) * (ulong)(uint)Hkv + hk] : 0.0f)
// Branchless clamped loads: INT8 K and 4-bit Manifold LUT indices are always finite, so clamping <0 to token 0
// removes the branch/PHI join that otherwise forces an immediate blocking stall on the global K/V loads.
#define Q4KI8_PRE_K_LOAD(TL) { \
    const int _q4tk = max((TL), 0); \
    kr8 = vload4(0, (global const uint*)(kc + (ulong)(uint)_q4tk * (ulong)(uint)kv_tok_k)); \
}
#define Q4KI8_LOAD_V(TL) { \
    ta_cur = sub_group_broadcast((TL), 2 * vp); \
    tb_cur = sub_group_broadcast((TL), 2 * vp + 1); \
    const int _q4va = max(ta_cur, 0); \
    const int _q4vb = max(tb_cur, 0); \
    va = intel_sub_group_block_read((global const uint*)(vc + (ulong)(uint)_q4va * (ulong)(uint)kv_tok)); \
    vb = intel_sub_group_block_read((global const uint*)(vc + (ulong)(uint)_q4vb * (ulong)(uint)kv_tok)); \
}
#define Q4KI8_PRE_K_STORE(B) \
    intel_sub_group_block_write8( \
        k_slm + (B) * Q4MF_PRE_KT + sg * 128, \
        as_uint8(intel_convert_bfloat1616_as_ushort16(convert_float16(as_char16(kr8)))) \
    );

#define Q4KI8_PRE_PARAMS \
    global const ushort* restrict q_in,       /* [M, Hq, 256] rotated BF16 */ \
    global const char*   restrict k_cache,    /* [max_seq, Hkv, 256] INT8 rotated */ \
    global const uchar*  restrict v_cache,    /* [max_seq, Hkv, 128] Manifold4b codes */ \
    global const float*  restrict k_scale,    /* [max_seq, Hkv] FP32 */ \
    global const float*  restrict v_scale,    /* [max_seq, Hkv] FP32 */ \
    global const ushort* restrict v_sink,     /* [4, Hkv, 256] BF16 rotated */ \
    global const int*    restrict union_g,    /* [num_tiles, 4096] */ \
    global const uchar*  restrict union_mask, /* [num_tiles, 4096] */ \
    global const int*    restrict union_cnt,  /* [num_tiles] */ \
    global const int*    restrict positions,  /* [M] */ \
    global ushort*       restrict out_direct, /* [M, Hq, 256] unrotated BF16 */ \
    const int M, const int Hq, const int Hkv, const float scale, const int is_sparse
#define Q4KI8_PRE_ARGS \
    q_in, k_cache, v_cache, k_scale, v_scale, v_sink, union_g, union_mask, union_cnt, positions, out_direct, \
    M, Hq, Hkv, scale, is_sparse

// N_SG subgroups compute N_SG / 2 heads from head_base; subgroups 0..15 stage K/V (16 tokens x 256 dims per tile).
// x_tile is the per-buffer size of the score exchange (N_SG * 128 floats). The caller fills lut_slm and syncs.
__attribute__((always_inline))
inline void q4ki8_xmx_prefill_v2_body(
    Q4KI8_PRE_PARAMS, const int head_base,
    local uint* slm_raw, local const uint* lut_slm, const int N_SG, const int x_tile
) {
    local uint*  k_slm      = slm_raw;
    local uint*  v_slm      = slm_raw + 2 * Q4MF_PRE_KT;
    local float* x_slm      = (local float*)(slm_raw + 2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT);
    local uint*  fwht_u_slm = slm_raw;
    const int wg_q   = (int)get_group_id(0);
    const int hk     = (int)get_group_id(1);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int stage  = (N_SG == 16) || (sg < 16);
    const int gqa_h  = sg >> 1;
    const int dh     = sg & 1;
    const int gqa_n  = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;
    const int hq     = hk * gqa_n + head_base + gqa_h;
    const int m0     = wg_q * 8;
    const int q_cnt  = min(8, M - m0);
    const int kv_tok_k = Hkv * 256;
    const int kv_tok   = Hkv * 128; // used by Q4MF_PRE_V_LOAD_{A,B}_4
    const int vp     = sg & 7;
    const int vh     = sg >> 3;
    const float LOG2E = 1.4426950408889634f;
    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last  = sub_group_broadcast(pos_l, q_cnt - 1);
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;
    global const int*   ug = union_g + (long)wg_q * 4096;
    global const uchar* um = union_mask + (long)wg_q * 4096;
    int k_end = 0, n_union = 0, n_main = 0, tail_min = 0, tail_span = 0, n_tiles;
    if (!is_sparse) {
        k_end = pos_last + 1;
        n_tiles = (k_end + 15) >> 4;
    } else {
        n_union = union_cnt[wg_q];
        n_main = (n_union + 3) >> 2;
        tail_min = ((pr.s0 + 1) >> 2) * 4;
        tail_span = min(pos_last - tail_min + 1, 16);
        n_tiles = n_main + ((tail_span > 0) ? 1 : 0);
    }
    uint4 kr8 = (uint4)(0u);
    global const uchar* kc = (global const uchar*)k_cache + (long)hk * 256 + sg * 16;
    Q4MF_PRE_V_DECL_4(vh)
    int ta_cur = -1, tb_cur = -1;
    uint  gw = 0u, gw_nxt = 0u;
    uchar mw = 0,  mw_nxt = 0;
    if (is_sparse && n_union > 0) {
        gw_nxt = intel_sub_group_block_read((global const uint*)ug);
        mw_nxt = intel_sub_group_block_read_uc(um);
    }
    int t0, t1, t2, t3;
    uint _am0, _am1, _am2, _am3;
    Q4MF_TILE(0, t0, _am0);
    Q4MF_TILE(1, t1, _am1);
    Q4MF_TILE(2, t2, _am2);
    Q4MF_TILE(3, t3, _am3);
    uint am_q = (_am0 & 0xFFu) | ((_am1 & 0xFFu) << 8) | ((_am2 & 0xFFu) << 16) | ((_am3 & 0xFFu) << 24);
    if (stage) {
        Q4KI8_PRE_K_LOAD(t0); Q4KI8_PRE_K_STORE(0);
        Q4KI8_PRE_K_LOAD(t1); Q4KI8_PRE_K_STORE(1);
        Q4KI8_LOAD_V(t0); Q4MF_STORE_V(4, 0, ta_cur, tb_cur);
        Q4KI8_PRE_K_LOAD(t2);
        Q4KI8_LOAD_V(t1);
    }
    float ks0 = Q4KI8_SCALE(k_scale, t0), ks1 = Q4KI8_SCALE(k_scale, t1), ks2 = Q4KI8_SCALE(k_scale, t2);
    float vs0 = Q4MF_SCALE(v_scale, t0),  vs1 = Q4MF_SCALE(v_scale, t1),  vs2 = Q4MF_SCALE(v_scale, t2);
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define Q4KI8_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s0) * scale); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s1) * scale); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s2) * scale); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s3) * scale); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s4) * scale); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s5) * scale); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s6) * scale); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s7) * scale); \
        }
        Q4KI8_LOAD_Q_ROW(0) Q4KI8_LOAD_Q_ROW(1) Q4KI8_LOAD_Q_ROW(2) Q4KI8_LOAD_Q_ROW(3)
        Q4KI8_LOAD_Q_ROW(4) Q4KI8_LOAD_Q_ROW(5) Q4KI8_LOAD_Q_ROW(6) Q4KI8_LOAD_Q_ROW(7)
        #undef Q4KI8_LOAD_Q_ROW
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    local const uint*  kqp = k_slm + 1024 * dh;
    local const uint*  vqp = v_slm + 1024 * dh;
    local uint*        xwp = (local uint*)(x_slm + sg * 128);
    local const uint*  xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);
    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * Q4MF_PRE_KT;
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kb + 128 * 0)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kb + 128 * 1)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kb + 128 * 2)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kb + 128 * 3)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(intel_sub_group_block_read8(kb + 128 * 4)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(intel_sub_group_block_read8(kb + 128 * 5)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(intel_sub_group_block_read8(kb + 128 * 6)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(intel_sub_group_block_read8(kb + 128 * 7)), sc);
            intel_sub_group_block_write8(xwp + cur * x_tile, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (stage) {
            Q4KI8_PRE_K_STORE(cur);
            Q4KI8_PRE_K_LOAD(t3);
            Q4MF_STORE_V(4, cur ^ 1, ta_cur, tb_cur);
            Q4KI8_LOAD_V(t2);
        }
        if (hvalid) {
            sc += as_float8(intel_sub_group_block_read8(xrp + cur * x_tile));
            sc *= ks0;
            const uint _amc = am_q & 0xFFu;
            if (is_sparse || sub_group_ballot((_amc | inv_rows) != 0xFFu).x != 0u) {
                sc.s0 = ((_amc >> 0) & 1u) ? sc.s0 : -1e30f; sc.s1 = ((_amc >> 1) & 1u) ? sc.s1 : -1e30f;
                sc.s2 = ((_amc >> 2) & 1u) ? sc.s2 : -1e30f; sc.s3 = ((_amc >> 3) & 1u) ? sc.s3 : -1e30f;
                sc.s4 = ((_amc >> 4) & 1u) ? sc.s4 : -1e30f; sc.s5 = ((_amc >> 5) & 1u) ? sc.s5 : -1e30f;
                sc.s6 = ((_amc >> 6) & 1u) ? sc.s6 : -1e30f; sc.s7 = ((_amc >> 7) & 1u) ? sc.s7 : -1e30f;
            }
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al; o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p = native_exp2((sc - m_max) * LOG2E);
            lp += p;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(p * vs0));
            local const uint* vb_ = vqp + cur * Q4MF_PRE_VT;
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 0)), o0);
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 1)), o1);
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 2)), o2);
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 3)), o3);
            o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 4)), o4);
            o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 5)), o5);
            o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 6)), o6);
            o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 7)), o7);
        }
        t2 = t3;
        uint _am_n;
        Q4MF_TILE(i + 4, t3, _am_n);
        am_q = (am_q >> 8) | ((_am_n & 0xFFu) << 24);
        ks0 = ks1; ks1 = ks2; ks2 = Q4KI8_SCALE(k_scale, t2);
        vs0 = vs1; vs1 = vs2; vs2 = Q4MF_SCALE(v_scale, t2);
    }
    // Fused in-epilogue FWHT-256 via SLM reuse (stages all 8 rows as BF16 in 32 KiB, 1 barrier).
    barrier(CLK_LOCAL_MEM_FENCE);
    if (hvalid) {
        Q4MF_EPI_STAGE_BF16(0) Q4MF_EPI_STAGE_BF16(1) Q4MF_EPI_STAGE_BF16(2) Q4MF_EPI_STAGE_BF16(3)
        Q4MF_EPI_STAGE_BF16(4) Q4MF_EPI_STAGE_BF16(5) Q4MF_EPI_STAGE_BF16(6) Q4MF_EPI_STAGE_BF16(7)
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (hvalid) {
        Q4MF_EPI_STORE_BF16(dh) Q4MF_EPI_STORE_BF16(dh + 2) Q4MF_EPI_STORE_BF16(dh + 4) Q4MF_EPI_STORE_BF16(dh + 6)
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_xmx_prefill_v2_ki8_vmf4(Q4KI8_PRE_PARAMS, const int head_base) {
    local uint slm_raw[2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT + 2 * Q4MF_PRE_XT] __attribute__((aligned(64)));
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    Q4MF_LUT_DECL_4(lut_slm, 0)
    q4ki8_xmx_prefill_v2_body(Q4KI8_PRE_ARGS, head_base, slm_raw, lut_slm, 16, Q4MF_PRE_XT);
}

// gqa = 12 in one pass: 24 subgroups, heads 0..11. The 48 KiB FWHT epilogue (12 heads x 8 rows x 256 BF16) fits the
// 56 KiB of K/V/score buffers it reuses.
// DG2/Xe1: SLM 72 KiB > the 64 KiB per-workgroup limit, so the module would be rejected at zeModuleCreate on DG2.
// acm_g10 keeps the two-pass 8-head kernel above (qwen4_qsa_xmx_prefill_v2_ki8_vmf4), which stages the same
// operands through the same body and produces bit-identical output.
#define Q4KI8_G12_XT (24 * 128)
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(384, 1, 1)))
kernel void qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12(Q4KI8_PRE_PARAMS) {
    local uint slm_raw[2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT + 2 * Q4KI8_G12_XT] __attribute__((aligned(64)));
    local uint lut_slm[4096] __attribute__((aligned(64)));
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (sg < 16) Q4MF_LUT_FILL_4(lut_slm)
    barrier(CLK_LOCAL_MEM_FENCE);
    q4ki8_xmx_prefill_v2_body(Q4KI8_PRE_ARGS, 0, slm_raw, lut_slm, 24, Q4KI8_G12_XT);
}
#endif // !XE_TARGET_DG2 (g12: 72 KiB SLM)

// -------------------------------------------------------------------------
// 16-row QSA tile-union deduplication for M=16 XMX prefill (16-bit row mask).
// Uses the same 16 KiB SLM bitmask (8192 groups/stripe, 2 B/group) as tile8_union.
// Grid: (ceil(M / 16), 1, 1), Local: (256, 1, 1).
// Outputs union_g [num_tiles16, 8192] int, union_mask [num_tiles16, 8192] ushort, union_cnt [num_tiles16] int.
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_tile16_union(
    global const int*    restrict sel_groups, // [M, 512]
    global const int*    restrict positions,  // [M]
    global int*          restrict union_g,    // [num_tiles16, 8192]
    global ushort*       restrict union_mask, // [num_tiles16, 8192]
    global int*          restrict union_cnt,  // [num_tiles16]
    const int M
) {
    const int tile  = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int m0    = tile * 16;
    const int m_end = (m0 + 16 < M) ? (m0 + 16) : M;
    const int q_cnt = m_end - m0;
    if (q_cnt <= 0) return;

    const int max_comp_g = (positions[m_end - 1] + 1) >> 2;
    local uint mask_words[4096]; // 16 KiB SLM -> 8192 groups per stripe (2x16b per uint)
    local uint out_cnt;
    local uint sg_tot[16];
    if (lid == 0) out_cnt = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    const long out_base = (long)tile * 8192;
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    for (int s_base = 0; s_base < max_comp_g; s_base += 8192) {
        int s_len = max_comp_g - s_base;
        if (s_len > 8192) s_len = 8192;
        const int n_words = (s_len + 1) >> 1;

        for (int w = lid; w < n_words; w += 256) mask_words[w] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);

        const int s_end = s_base + s_len;
        for (int q = 0; q < q_cnt; ++q) {
            global const int* row = sel_groups + (long)(m0 + q) * 512;
            const uint bit = 1u << q;
            const int g0 = row[lid];
            if (g0 >= s_base && g0 < s_end) {
                const int lg = g0 - s_base;
                atomic_or(&mask_words[lg >> 1], bit << ((lg & 1) * 16));
            }
            const int g1 = row[lid + 256];
            if (g1 >= s_base && g1 < s_end) {
                const int lg = g1 - s_base;
                atomic_or(&mask_words[lg >> 1], bit << ((lg & 1) * 16));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int w0 = 0; w0 < n_words; w0 += 256) {
            const int w = w0 + lid;
            const uint mw = (w < n_words) ? mask_words[w] : 0u;
            const uint m_lo = mw & 0xFFFFu;
            const uint m_hi = mw >> 16;
            const uint c = (m_lo != 0u ? 1u : 0u) + (m_hi != 0u ? 1u : 0u);
            const uint lane_off = sub_group_scan_exclusive_add(c);
            if (lane == 15) sg_tot[sg] = lane_off + c;
            barrier(CLK_LOCAL_MEM_FENCE);
            uint blk_tot = 0u;
            if (sg == 0) {
                const uint st = sg_tot[lane];
                const uint s_off = sub_group_scan_exclusive_add(st);
                sg_tot[lane] = s_off;
                blk_tot = s_off + st;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            uint slot = out_cnt + sg_tot[sg] + lane_off;
            if (mw != 0u) {
                const int g_base = s_base + (w << 1);
                if (m_lo != 0u) {
                    if (slot < 8192u) {
                        union_g[out_base + slot]    = g_base;
                        union_mask[out_base + slot] = (ushort)m_lo;
                    }
                    ++slot;
                }
                if (m_hi != 0u) {
                    if (slot < 8192u) {
                        union_g[out_base + slot]    = g_base + 1;
                        union_mask[out_base + slot] = (ushort)m_hi;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg == 0 && lane == 15) out_cnt += blk_tot;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (lid == 0) union_cnt[tile] = (int)min(out_cnt, 8192u);
}

inline int q4ki8_m16_tile_token(const int J, const int lane, const int is_sparse, const int k_end,
                                const int n_main, const int tail_min, const int tail_len) {
    if (!is_sparse) {
        const int t = J * 16 + lane;
        return (t < k_end) ? t : -1;
    }
    const int tj = J - n_main;
    const int t = tail_min + tj * 16 + lane;
    return (tj >= 0 && t < tail_min + tail_len) ? t : -1;
}

inline uint q4ki8_m16_tile_mask(const int J, const int tl, const int is_sparse, const int8 pr, const int pos_min) {
    if (!is_sparse) {
        if (J * 16 + 15 <= pos_min) return 0xFFu;
        if (tl < 0) return 0u;
        return (uint)(tl <= pr.s0)        | ((uint)(tl <= pr.s1) << 1) | ((uint)(tl <= pr.s2) << 2) |
               ((uint)(tl <= pr.s3) << 3) | ((uint)(tl <= pr.s4) << 4) | ((uint)(tl <= pr.s5) << 5) |
               ((uint)(tl <= pr.s6) << 6) | ((uint)(tl <= pr.s7) << 7);
    }
    if (tl < 0) return 0u;
    uint am = 0u;
    #define Q4KI8_M16_TB(R) { \
        const int _ts = ((pr.s##R + 1) >> 2) * 4; \
        if (pr.s##R >= 0 && tl >= _ts && tl <= pr.s##R) am |= (1u << (R)); \
    }
    Q4KI8_M16_TB(0) Q4KI8_M16_TB(1) Q4KI8_M16_TB(2) Q4KI8_M16_TB(3)
    Q4KI8_M16_TB(4) Q4KI8_M16_TB(5) Q4KI8_M16_TB(6) Q4KI8_M16_TB(7)
    #undef Q4KI8_M16_TB
    return am;
}

// -------------------------------------------------------------------------
// 16-SG M=16 x 4 GQA heads Asymmetric K=INT8 / V=Manifold4b XMX prefill (EXACT 64 KiB SLM, 0-spill 256-GRF):
//   Grid: ((M + 15) / 16, Hkv, 1), Local: (256, 1, 1) [16 SGs = 2 M8-halves x 4 heads x 2 D-halves].
//   - EXACT 2 WGs/Xe-core = 32/32 SGs (100% occupancy at 256-GRF!) and 100% active SGs on BOTH staging and compute.
//   - Conflict-free 16 KiB lut_slm[4096] (zero SLM bank conflicts!).
//   - Branchless max(t, 0) global K/V loads overlap cleanly with standard unrolled M=8 BF16 DPAS.
//   - 2x KV reuse across 16 Q rows; 1-pass FWHT-256 epilogue (32 KiB <= 48 KiB slm_raw).
//   - For gqa=12, launch head_base = 0, 4, 8 with qwen4_qsa_tile16_union (or pair hb=0 M=8 + hb=8 M=16).
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g4_m16(
    global const ushort* restrict q_in,       // [M, Hq, 256] rotated BF16
    global const char*   restrict k_cache,    // [max_seq, Hkv, 256] INT8 rotated
    global const uchar*  restrict v_cache,    // [max_seq, Hkv, 128] Manifold4b codes
    global const float*  restrict k_scale,    // [max_seq, Hkv] FP32
    global const float*  restrict v_scale,    // [max_seq, Hkv] FP32
    global const ushort* restrict v_sink,     // [4, Hkv, 256] BF16 rotated
    global const int*    restrict union_g,    // [num_tiles16, 8192]
    global const ushort* restrict union_mask, // [num_tiles16, 8192]
    global const int*    restrict union_cnt,  // [num_tiles16]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256] unrotated BF16
    const int M, const int Hq, const int Hkv, const float scale, const int is_sparse, const int head_base
) {
    // 16 KiB (K) + 16 KiB (V) + 16 KiB (X) + 16 KiB (lut_slm) = EXACTLY 64 KiB -> 2 WGs/Xe-core = 32/32 SGs!
    local uint slm_raw[2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT + 2 * Q4MF_PRE_XT] __attribute__((aligned(64)));
    local uint lut_slm[4096] __attribute__((aligned(64)));
    local uint*  k_slm      = slm_raw;
    local uint*  v_slm      = slm_raw + 2 * Q4MF_PRE_KT;
    local float* x_slm      = (local float*)(slm_raw + 2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT);
    local uint*  fwht_u_slm = slm_raw;
    const int wg_q    = (int)get_group_id(0);
    const int hk      = (int)get_group_id(1);
    const int sg      = (int)get_sub_group_id();     // 0..15
    const int lane    = (int)get_sub_group_local_id();
    const int m_half  = sg >> 3;                     // 0 -> rows 0..7, 1 -> rows 8..15
    const int sgl     = sg & 7;                      // 0..7
    const int gqa_h   = sgl >> 1;                    // 0..3
    const int dh      = sgl & 1;                     // 0..1
    const int gqa_n   = Hq / Hkv;
    const int hvalid_h = (head_base + gqa_h) < gqa_n;
    const int hq      = hk * gqa_n + head_base + gqa_h;
    const int wg_m0   = wg_q * 16;
    const int q_cnt16 = min(16, M - wg_m0);
    const int m0      = wg_m0 + m_half * 8;
    const int q_cnt   = clamp(M - m0, 0, 8);
    const int hvalid  = hvalid_h && (q_cnt > 0);
    const int kv_tok_k = Hkv * 256;
    const int kv_tok   = Hkv * 128;
    const int vp      = sg & 7;
    const int vh      = sg >> 3;
    const float LOG2E = 1.4426950408889634f;
    Q4MF_LUT_FILL_4(lut_slm)
    barrier(CLK_LOCAL_MEM_FENCE);

    const int pos16_l   = (lane < q_cnt16) ? positions[wg_m0 + lane] : -1;
    const int pos_first = sub_group_broadcast(pos16_l, 0);
    const int pos_last  = sub_group_broadcast(pos16_l, q_cnt16 - 1);
    const int pos_l     = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_min   = (q_cnt > 0) ? sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX) : INT_MAX;
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    global const int*    ug = union_g + (long)wg_q * 8192;
    global const ushort* um = union_mask + (long)wg_q * 8192;
    int k_end = 0, n_union = 0, n_main = 0, tail_min = 0, tail_len = 0, n_tiles;
    if (!is_sparse) {
        k_end   = pos_last + 1;
        n_tiles = (k_end + 15) >> 4;
    } else {
        n_union  = union_cnt[wg_q];
        n_main   = (n_union + 3) >> 2;
        tail_min = ((pos_first + 1) >> 2) * 4;
        tail_len = max(0, pos_last - tail_min + 1);
        n_tiles  = n_main + ((tail_len + 15) >> 4);
    }

    uint4 kr8 = (uint4)(0u);
    global const uchar* kc = (global const uchar*)k_cache + (long)hk * 256 + sg * 16;
    Q4MF_PRE_V_DECL_4(vh)
    int ta_cur = -1, tb_cur = -1;
    uint   gw = 0u, gw_nxt = 0u;
    ushort mw = 0,  mw_nxt = 0;
    if (is_sparse && n_union > 0) {
        gw_nxt = intel_sub_group_block_read((global const uint*)ug);
        mw_nxt = intel_sub_group_block_read_us(um);
    }
    #define Q4KI8_G4M16_TILE(J, TOK, AM) { \
        const int _q4j = (J); \
        if (is_sparse && _q4j < n_main) { \
            if ((_q4j & 3) == 0) { \
                gw = gw_nxt; mw = mw_nxt; \
                const int _q4n = _q4j * 4 + 16; \
                if (_q4n < n_union) { \
                    gw_nxt = intel_sub_group_block_read((global const uint*)ug + _q4n); \
                    mw_nxt = intel_sub_group_block_read_us(um + _q4n); \
                } \
            } \
            const uint _q4ix = (uint)(((_q4j & 3) << 2) + (lane >> 2)); \
            const uint _q4g  = intel_sub_group_shuffle(gw, _q4ix); \
            const uint _q4m  = (uint)intel_sub_group_shuffle(mw, _q4ix); \
            const int  _q4ok = (_q4j * 4 + (lane >> 2)) < n_union; \
            TOK = _q4ok ? (int)(_q4g << 2) + (lane & 3) : -1; \
            AM  = _q4ok ? ((_q4m >> (m_half * 8)) & 0xFFu) : 0u; \
        } else { \
            TOK = q4ki8_m16_tile_token(_q4j, lane, is_sparse, k_end, n_main, tail_min, tail_len); \
            AM  = q4ki8_m16_tile_mask(_q4j, TOK, is_sparse, pr, pos_min); \
        } \
    }
    int t0, t1, t2, t3;
    uint _am0, _am1, _am2, _am3;
    Q4KI8_G4M16_TILE(0, t0, _am0);
    Q4KI8_G4M16_TILE(1, t1, _am1);
    Q4KI8_G4M16_TILE(2, t2, _am2);
    Q4KI8_G4M16_TILE(3, t3, _am3);
    uint am_q = (_am0 & 0xFFu) | ((_am1 & 0xFFu) << 8) | ((_am2 & 0xFFu) << 16) | ((_am3 & 0xFFu) << 24);
    Q4KI8_PRE_K_LOAD(t0); Q4KI8_PRE_K_STORE(0);
    Q4KI8_PRE_K_LOAD(t1); Q4KI8_PRE_K_STORE(1);
    Q4KI8_LOAD_V(t0); Q4MF_STORE_V(4, 0, ta_cur, tb_cur);
    Q4KI8_PRE_K_LOAD(t2);
    Q4KI8_LOAD_V(t1);
    float ks0 = Q4KI8_SCALE(k_scale, t0), ks1 = Q4KI8_SCALE(k_scale, t1), ks2 = Q4KI8_SCALE(k_scale, t2);
    float vs0 = Q4MF_SCALE(v_scale, t0),  vs1 = Q4MF_SCALE(v_scale, t1),  vs2 = Q4MF_SCALE(v_scale, t2);
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define Q4KI8_G4M16_LQ(R) if ((R) < q_cnt) { \
            const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s0) * scale); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s1) * scale); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s2) * scale); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s3) * scale); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s4) * scale); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s5) * scale); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s6) * scale); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s7) * scale); \
        }
        Q4KI8_G4M16_LQ(0) Q4KI8_G4M16_LQ(1) Q4KI8_G4M16_LQ(2) Q4KI8_G4M16_LQ(3)
        Q4KI8_G4M16_LQ(4) Q4KI8_G4M16_LQ(5) Q4KI8_G4M16_LQ(6) Q4KI8_G4M16_LQ(7)
        #undef Q4KI8_G4M16_LQ
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    local const uint* kqp = k_slm + 1024 * dh;
    local const uint* vqp = v_slm + 1024 * dh;
    local uint*       xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);
    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * Q4MF_PRE_KT;
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kb + 128 * 0)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kb + 128 * 1)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kb + 128 * 2)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kb + 128 * 3)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(intel_sub_group_block_read8(kb + 128 * 4)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(intel_sub_group_block_read8(kb + 128 * 5)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(intel_sub_group_block_read8(kb + 128 * 6)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(intel_sub_group_block_read8(kb + 128 * 7)), sc);
            intel_sub_group_block_write8(xwp + cur * Q4MF_PRE_XT, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        Q4KI8_PRE_K_STORE(cur);
        Q4KI8_PRE_K_LOAD(t3);
        Q4MF_STORE_V(4, cur ^ 1, ta_cur, tb_cur);
        Q4KI8_LOAD_V(t2);
        if (hvalid) {
            sc += as_float8(intel_sub_group_block_read8(xrp + cur * Q4MF_PRE_XT));
            sc *= ks0;
            const uint _amc = am_q & 0xFFu;
            if (is_sparse || sub_group_ballot((_amc | inv_rows) != 0xFFu).x != 0u) {
                sc.s0 = ((_amc >> 0) & 1u) ? sc.s0 : -1e30f; sc.s1 = ((_amc >> 1) & 1u) ? sc.s1 : -1e30f;
                sc.s2 = ((_amc >> 2) & 1u) ? sc.s2 : -1e30f; sc.s3 = ((_amc >> 3) & 1u) ? sc.s3 : -1e30f;
                sc.s4 = ((_amc >> 4) & 1u) ? sc.s4 : -1e30f; sc.s5 = ((_amc >> 5) & 1u) ? sc.s5 : -1e30f;
                sc.s6 = ((_amc >> 6) & 1u) ? sc.s6 : -1e30f; sc.s7 = ((_amc >> 7) & 1u) ? sc.s7 : -1e30f;
            }
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al; o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p = native_exp2((sc - m_max) * LOG2E);
            lp += p;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(p * vs0));
            local const uint* vb_ = vqp + cur * Q4MF_PRE_VT;
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 0)), o0);
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 1)), o1);
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 2)), o2);
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 3)), o3);
            o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 4)), o4);
            o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 5)), o5);
            o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 6)), o6);
            o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 7)), o7);
        }
        t2 = t3;
        uint _am_n;
        Q4KI8_G4M16_TILE(i + 4, t3, _am_n);
        am_q = (am_q >> 8) | ((_am_n & 0xFFu) << 24);
        ks0 = ks1; ks1 = ks2; ks2 = Q4KI8_SCALE(k_scale, t2);
        vs0 = vs1; vs1 = vs2; vs2 = Q4MF_SCALE(v_scale, t2);
    }
    #undef Q4KI8_G4M16_TILE
    // Single-pass FWHT-256 epilogue: 8 (m_half, gqa_h) slots x 8 rows x 256 BF16 = 32 KiB <= 48 KiB slm_raw.
    const int epi_slot = m_half * 4 + gqa_h;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (hvalid) {
        #define Q4KI8_G4M16_ST(R) if ((R) < q_cnt) { \
            const float _l = sub_group_reduce_add(lp.s##R); \
            const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; \
            local ushort* _wp = ((local ushort*)fwht_u_slm) + (epi_slot * 8 + (R)) * 256 + dh * 128; \
            intel_sub_group_block_write_us8(_wp, (ushort8)( \
                f32_to_bf16(o0.s##R * _i), f32_to_bf16(o1.s##R * _i), f32_to_bf16(o2.s##R * _i), f32_to_bf16(o3.s##R * _i), \
                f32_to_bf16(o4.s##R * _i), f32_to_bf16(o5.s##R * _i), f32_to_bf16(o6.s##R * _i), f32_to_bf16(o7.s##R * _i))); \
        }
        Q4KI8_G4M16_ST(0) Q4KI8_G4M16_ST(1) Q4KI8_G4M16_ST(2) Q4KI8_G4M16_ST(3)
        Q4KI8_G4M16_ST(4) Q4KI8_G4M16_ST(5) Q4KI8_G4M16_ST(6) Q4KI8_G4M16_ST(7)
        #undef Q4KI8_G4M16_ST
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (hvalid) {
        #define Q4KI8_G4M16_LD(R) if ((R) < q_cnt) { \
            local const ushort* _rp = ((local const ushort*)fwht_u_slm) + (epi_slot * 8 + (R)) * 256; \
            const uint4 _pk0 = vload4(0, (local const uint*)(_rp + lane * 8)); \
            const uint4 _pk1 = vload4(0, (local const uint*)(_rp + 128 + lane * 8)); \
            float8 _v0 = q4mf_bf16pairs_to_f8(_pk0.x, _pk0.y, _pk0.z, _pk0.w); \
            float8 _v1 = q4mf_bf16pairs_to_f8(_pk1.x, _pk1.y, _pk1.z, _pk1.w); \
            q4mf_fwht256_sg16(&_v0, &_v1, lane); \
            global ushort* _dst = out_direct + ((long)(m0 + (R)) * Hq + hq) * 256; \
            q4mf_store_bf16_8(_dst + lane * 8, _v0); \
            q4mf_store_bf16_8(_dst + 128 + lane * 8, _v1); \
        }
        Q4KI8_G4M16_LD(dh) Q4KI8_G4M16_LD(dh + 2) Q4KI8_G4M16_LD(dh + 4) Q4KI8_G4M16_LD(dh + 6)
        #undef Q4KI8_G4M16_LD
    }
}
// Split-K shared-KV sparse verify for Asymmetric K=INT8 / V=Manifold4b KV (gqa=8 and gqa=12 via head_base).
// Grid: (ceil(M / 8), Hkv, num_splits), Local: (256, 1, 1). Feeds qwen4_attn_gqa_stage2_mf.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_qsa_sparse_verify_xmx_s1_ki8_vmf4(
    global const ushort* restrict q_in,       // [M, Hq, 256] rotated BF16
    global const char*   restrict k_cache,    // [max_seq, Hkv, 256] INT8 rotated
    global const uchar*  restrict v_cache,    // [max_seq, Hkv, 128] Manifold4b codes
    global const float*  restrict k_scale,    // [max_seq, Hkv] FP32
    global const float*  restrict v_scale,    // [max_seq, Hkv] FP32
    global const ushort* restrict v_sink,     // [4, Hkv, 256] BF16 rotated
    global const int*    restrict union_g,    // [num_tiles_q, 4096]
    global const uchar*  restrict union_mask, // [num_tiles_q, 4096]
    global const int*    restrict union_cnt,  // [num_tiles_q]
    global const int*    restrict positions,  // [M]
    global float*        restrict Mid_o,      // [M, Hq, num_splits, 256] rotated FP32
    global float*        restrict Mid_ml,     // [M, Hq, num_splits, 2]
    const int M, const int Hq, const int Hkv, const int num_splits, const float scale, const int head_base
) {
    local uint slm_raw[2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT + 2 * Q4MF_PRE_XT] __attribute__((aligned(64)));
    local uint*  k_slm = slm_raw;
    local uint*  v_slm = slm_raw + 2 * Q4MF_PRE_KT;
    local float* x_slm = (local float*)(slm_raw + 2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT);
    const int wg_q   = (int)get_group_id(0);
    const int hk     = (int)get_group_id(1);
    const int sid    = (int)get_group_id(2);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    Q4MF_VLUT_DECL_4(lut_slm, 0)
    const int gqa_h  = sg >> 1;
    const int dh     = sg & 1;
    const int gqa_n  = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;
    const int hq     = hk * gqa_n + head_base + gqa_h;
    const int m0     = wg_q * 8;
    const int q_cnt  = min(8, M - m0);
    if (q_cnt <= 0) return;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const int pos_max   = sub_group_reduce_max((lane < q_cnt) ? pos_l : -1);
    const int n_union   = union_cnt[wg_q];
    const int n_main    = (n_union + 3) >> 2;
    const int tail_min  = ((pos_min + 1) >> 2) * 4;
    const int tail_span = min(max(pos_max - tail_min + 1, 0), 16);
    const int n_tiles   = n_main + ((tail_span > 0) ? 1 : 0);
    const int t_per     = (n_tiles + num_splits - 1) / num_splits;
    const int j_beg     = sid * t_per;
    const int j_end     = min(j_beg + t_per, n_tiles);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    if (j_beg < j_end) {
        const int kv_tok_k = Hkv * 256;
        const int kv_tok   = Hkv * 128;
        const int vp       = sg & 7;
        const int vh       = sg >> 3;
        const float LOG2E  = 1.4426950408889634f;
        global const int*   ug = union_g + (long)wg_q * 4096;
        global const uchar* um = union_mask + (long)wg_q * 4096;
        uint4 kr8 = (uint4)(0u);
        global const uchar* kc = (global const uchar*)k_cache + (long)hk * 256 + sg * 16;
        Q4MF_PRE_V_DECL_4(vh)
        int ta_cur = -1, tb_cur = -1;
        uint  gw = 0u, gw_nxt = 0u;
        uchar mw = 0,  mw_nxt = 0;
        if (j_beg < n_main) {
            const int w0 = (j_beg & ~3) * 4;
            if ((j_beg & 3) == 0) {
                if (w0 < n_union) {
                    gw_nxt = intel_sub_group_block_read((global const uint*)ug + w0);
                    mw_nxt = intel_sub_group_block_read_uc(um + w0);
                }
            } else {
                if (w0 < n_union) {
                    gw = intel_sub_group_block_read((global const uint*)ug + w0);
                    mw = intel_sub_group_block_read_uc(um + w0);
                }
                if (w0 + 16 < n_union) {
                    gw_nxt = intel_sub_group_block_read((global const uint*)ug + w0 + 16);
                    mw_nxt = intel_sub_group_block_read_uc(um + w0 + 16);
                }
            }
        }
        int t0, t1, t2, t3;
        uint _am0, _am1, _am2, _am3;
        Q4MF_VTILE(j_beg + 0, t0, _am0);
        Q4MF_VTILE(j_beg + 1, t1, _am1);
        Q4MF_VTILE(j_beg + 2, t2, _am2);
        Q4MF_VTILE(j_beg + 3, t3, _am3);
        uint am_q = (_am0 & 0xFFu) | ((_am1 & 0xFFu) << 8) | ((_am2 & 0xFFu) << 16) | ((_am3 & 0xFFu) << 24);
        Q4KI8_PRE_K_LOAD(t0); Q4KI8_PRE_K_STORE(0);
        Q4KI8_PRE_K_LOAD(t1); Q4KI8_PRE_K_STORE(1);
        Q4KI8_LOAD_V(t0); Q4MF_VSTORE_V(4, 0, ta_cur, tb_cur);
        Q4KI8_PRE_K_LOAD(t2);
        Q4KI8_LOAD_V(t1);
        float ks0 = Q4KI8_SCALE(k_scale, t0), ks1 = Q4KI8_SCALE(k_scale, t1), ks2 = Q4KI8_SCALE(k_scale, t2);
        float vs0 = Q4MF_SCALE(v_scale, t0),  vs1 = Q4MF_SCALE(v_scale, t1),  vs2 = Q4MF_SCALE(v_scale, t2);
        short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
        short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
        if (hvalid) {
            #define Q4KI8_VLQ(R) if ((R) < q_cnt) { \
                const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128); \
                q0.s##R = (short)_qv.s0; q1.s##R = (short)_qv.s1; q2.s##R = (short)_qv.s2; q3.s##R = (short)_qv.s3; \
                q4.s##R = (short)_qv.s4; q5.s##R = (short)_qv.s5; q6.s##R = (short)_qv.s6; q7.s##R = (short)_qv.s7; \
            }
            Q4KI8_VLQ(0) Q4KI8_VLQ(1) Q4KI8_VLQ(2) Q4KI8_VLQ(3)
            Q4KI8_VLQ(4) Q4KI8_VLQ(5) Q4KI8_VLQ(6) Q4KI8_VLQ(7)
            #undef Q4KI8_VLQ
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        local const uint* kqp = k_slm + 1024 * dh;
        local const uint* vqp = v_slm + 1024 * dh;
        local uint*       xwp = (local uint*)(x_slm + sg * 128);
        local const uint* xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);
        for (int i = j_beg; i < j_end; ++i) {
            const int cur = (i - j_beg) & 1;
            float8 sc = (float8)(0.0f);
            if (hvalid) {
                local const uint* kb = kqp + cur * Q4MF_PRE_KT;
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kb + 128 * 0)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kb + 128 * 1)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kb + 128 * 2)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kb + 128 * 3)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(intel_sub_group_block_read8(kb + 128 * 4)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(intel_sub_group_block_read8(kb + 128 * 5)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(intel_sub_group_block_read8(kb + 128 * 6)), sc);
                sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(intel_sub_group_block_read8(kb + 128 * 7)), sc);
                intel_sub_group_block_write8(xwp + cur * Q4MF_PRE_XT, as_uint8(sc));
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            Q4KI8_PRE_K_STORE(cur);
            Q4KI8_PRE_K_LOAD(t3);
            Q4MF_VSTORE_V(4, cur ^ 1, ta_cur, tb_cur);
            Q4KI8_LOAD_V(t2);
            if (hvalid) {
                sc = (sc + as_float8(intel_sub_group_block_read8(xrp + cur * Q4MF_PRE_XT))) * (scale * ks0);
                const uint _amc = am_q & 0xFFu;
                sc.s0 = ((_amc >> 0) & 1u) ? sc.s0 : -1e30f; sc.s1 = ((_amc >> 1) & 1u) ? sc.s1 : -1e30f;
                sc.s2 = ((_amc >> 2) & 1u) ? sc.s2 : -1e30f; sc.s3 = ((_amc >> 3) & 1u) ? sc.s3 : -1e30f;
                sc.s4 = ((_amc >> 4) & 1u) ? sc.s4 : -1e30f; sc.s5 = ((_amc >> 5) & 1u) ? sc.s5 : -1e30f;
                sc.s6 = ((_amc >> 6) & 1u) ? sc.s6 : -1e30f; sc.s7 = ((_amc >> 7) & 1u) ? sc.s7 : -1e30f;
                const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                                (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
                if (sub_group_ballot(inc != 0).x != 0u) {
                    float8 nm;
                    nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                    nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                    nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                    nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                    const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max));
                    m_max = nm;
                    o0 *= al; o1 *= al; o2 *= al; o3 *= al; o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                    lp *= al;
                }
                const float8 p = select((float8)(0.0f), native_exp2((sc - m_max) * LOG2E), isgreater(sc, -1e28f));
                lp += p;
                const float8  pv      = p * vs0;
                const ushort8 pb_hi_u = intel_convert_bfloat168_as_ushort8(pv);
                const float8  pv_rem  = pv - as_float8(convert_uint8(pb_hi_u) << 16);
                const short8  pb_hi   = as_short8(pb_hi_u);
                const short8  pb_lo   = as_short8(intel_convert_bfloat168_as_ushort8(pv_rem));
                local const uint* vb_ = vqp + cur * Q4MF_PRE_VT;
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 0)); o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o0); o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o0); }
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 1)); o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o1); o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o1); }
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 2)); o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o2); o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o2); }
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 3)); o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o3); o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o3); }
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 4)); o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o4); o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o4); }
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 5)); o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o5); o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o5); }
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 6)); o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o6); o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o6); }
                { const int8 _v = as_int8(intel_sub_group_block_read8(vb_ + 128 * 7)); o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_hi, _v, o7); o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb_lo, _v, o7); }
            }
            t2 = t3;
            uint _am_n;
            Q4MF_VTILE(i + 4, t3, _am_n);
            am_q = (am_q >> 8) | ((_am_n & 0xFFu) << 24);
            ks0 = ks1; ks1 = ks2; ks2 = Q4KI8_SCALE(k_scale, t2);
            vs0 = vs1; vs1 = vs2; vs2 = Q4MF_SCALE(v_scale, t2);
        }
    }
    if (hvalid) {
        const long mo_h = (long)hq * num_splits + sid;
        const long q_step_o  = (long)Hq * num_splits * 256;
        const long q_step_ml = (long)Hq * num_splits * 2;
        const long base_o  = ((long)m0 * Hq * num_splits + mo_h) * 256 + dh * 128;
        const long base_ml = ((long)m0 * Hq * num_splits + mo_h) * 2;
        Q4MF_VSTORE_ROW(0) Q4MF_VSTORE_ROW(1) Q4MF_VSTORE_ROW(2) Q4MF_VSTORE_ROW(3)
        Q4MF_VSTORE_ROW(4) Q4MF_VSTORE_ROW(5) Q4MF_VSTORE_ROW(6) Q4MF_VSTORE_ROW(7)
    }
}
#undef Q4MF_VSTORE_ROW
#undef Q4MF_VTILE
#undef Q4KI8_G12_XT
#undef Q4KI8_PRE_ARGS
#undef Q4KI8_PRE_PARAMS
#undef Q4KI8_PRE_K_STORE
#undef Q4KI8_PRE_K_LOAD
#undef Q4KI8_LOAD_V
#undef Q4KI8_SCALE
#endif // QWEN4_KV_MANIFOLD_DECODE128_ONLY
