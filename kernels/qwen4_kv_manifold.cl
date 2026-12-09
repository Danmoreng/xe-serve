// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
// Qwen4 QSA ManifoldKV cache (--kv-quant manifold_2b|manifold_3b|manifold_4b|manifold_5b), head_dim 256.
//
// Features (all zero-overhead in rotated domain):
//   - 0-byte Cauchy-Schwarz preconditioning from (q_norm_w, k_norm_w), pair-shared on RoPE dims 0..63
//   - Orthonormal in-register FWHT-256 (scale 1/16, self-inverse, zero SLM)
//   - Exact symmetric N(0, 1) Lloyd-Max codebooks for 2, 3, 4, and 5 bits (64/96/128/160 B + 4 B FP32 scale)
//   - Asymmetric optimal scaling: Key exact projection s_k* = ||y||^2 / <c, y>, Value OLS s_v = <c, y> / ||c||^2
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
    uint lo = 16u, hi = 31u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        float th = 0.5f * (kMfCb5[mid] + kMfCb5[mid + 1]);
        if (a > th) lo = mid + 1u;
        else hi = mid;
    }
    uint p = lo - 16u;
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
        as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
        as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
        as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
        as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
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

// Fast register-resident codebook decoders (zero global/SLM codebook loads in hot loops!).
// Each lane holds 1 centroid in `cb_reg`; 2-bit is pure 2-op ALU, 3/4/5-bit use 1-cycle sub-group shuffle.
inline float q4mf_cb_reg_2b(int lane) { (void)lane; return 0.0f; }
inline float q4mf_cb_reg_3b(int lane) { return kMfCb3[lane & 7]; }
inline float q4mf_cb_reg_4b(int lane) { return kMfCb4[lane]; }
inline float q4mf_cb_reg_5b(int lane) { return kMfCb5[16 + lane]; }

inline float q4mf_dec_2b(uint q, float cb_reg) {
    (void)cb_reg;
    const uint m = (q ^ (q >> 1)) & 1u;
    const float mag = m ? 0.4527800f : 1.5104176f;
    return (q & 2u) ? mag : -mag;
}
inline float q4mf_dec_3b(uint q, float cb_reg) {
    return intel_sub_group_shuffle(cb_reg, q);
}
inline float q4mf_dec_4b(uint q, float cb_reg) {
    return intel_sub_group_shuffle(cb_reg, q);
}
inline float q4mf_dec_5b(uint q, float cb_reg) {
    const uint neg = (q < 16u) ? 1u : 0u;
    const uint idx = neg ? (15u - q) : (q - 16u);
    const float v = intel_sub_group_shuffle(cb_reg, idx);
    return as_float(as_uint(v) | (neg << 31));
}

inline float8 q4mf_dec8_2b(uint u16, float cb_reg) {
    return (float8)(
        q4mf_dec_2b((u16 >>  0) & 3u, cb_reg), q4mf_dec_2b((u16 >>  2) & 3u, cb_reg),
        q4mf_dec_2b((u16 >>  4) & 3u, cb_reg), q4mf_dec_2b((u16 >>  6) & 3u, cb_reg),
        q4mf_dec_2b((u16 >>  8) & 3u, cb_reg), q4mf_dec_2b((u16 >> 10) & 3u, cb_reg),
        q4mf_dec_2b((u16 >> 12) & 3u, cb_reg), q4mf_dec_2b((u16 >> 14) & 3u, cb_reg)
    );
}
inline float8 q4mf_dec8_3b(uint u24, float cb_reg) {
    return (float8)(
        q4mf_dec_3b((u24 >>  0) & 7u, cb_reg), q4mf_dec_3b((u24 >>  3) & 7u, cb_reg),
        q4mf_dec_3b((u24 >>  6) & 7u, cb_reg), q4mf_dec_3b((u24 >>  9) & 7u, cb_reg),
        q4mf_dec_3b((u24 >> 12) & 7u, cb_reg), q4mf_dec_3b((u24 >> 15) & 7u, cb_reg),
        q4mf_dec_3b((u24 >> 18) & 7u, cb_reg), q4mf_dec_3b((u24 >> 21) & 7u, cb_reg)
    );
}
inline float8 q4mf_dec8_4b(uint u32, float cb_reg) {
    return (float8)(
        q4mf_dec_4b((u32 >>  0) & 15u, cb_reg), q4mf_dec_4b((u32 >>  4) & 15u, cb_reg),
        q4mf_dec_4b((u32 >>  8) & 15u, cb_reg), q4mf_dec_4b((u32 >> 12) & 15u, cb_reg),
        q4mf_dec_4b((u32 >> 16) & 15u, cb_reg), q4mf_dec_4b((u32 >> 20) & 15u, cb_reg),
        q4mf_dec_4b((u32 >> 24) & 15u, cb_reg), q4mf_dec_4b((u32 >> 28) & 15u, cb_reg)
    );
}
inline float8 q4mf_dec8_5b(ulong u40, float cb_reg) {
    return (float8)(
        q4mf_dec_5b((uint)((u40 >>  0) & 31ul), cb_reg), q4mf_dec_5b((uint)((u40 >>  5) & 31ul), cb_reg),
        q4mf_dec_5b((uint)((u40 >> 10) & 31ul), cb_reg), q4mf_dec_5b((uint)((u40 >> 15) & 31ul), cb_reg),
        q4mf_dec_5b((uint)((u40 >> 20) & 31ul), cb_reg), q4mf_dec_5b((uint)((u40 >> 25) & 31ul), cb_reg),
        q4mf_dec_5b((uint)((u40 >> 30) & 31ul), cb_reg), q4mf_dec_5b((uint)((u40 >> 35) & 31ul), cb_reg)
    );
}

// Extract lane's two 8-element blocks from a staged SLM row (zero byte loads!).
inline void q4mf_slm_unpack_2b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    (void)lane;
    const ushort2 p = intel_sub_group_block_read_us2((const local ushort*)row);
    *out0 = q4mf_dec8_2b((uint)p.s0, cb_reg);
    *out1 = q4mf_dec8_2b((uint)p.s1, cb_reg);
}
inline void q4mf_slm_unpack_3b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    const int off0 = lane * 3;
    const int w0 = off0 >> 2, sh0 = (off0 & 3) * 8;
    const uint u0 = (sh0 == 0) ? row[w0] : ((row[w0] >> sh0) | (row[w0 + 1] << (32 - sh0)));
    const int off1 = 48 + off0;
    const int w1 = off1 >> 2, sh1 = (off1 & 3) * 8;
    const uint u1 = (sh1 == 0) ? row[w1] : ((row[w1] >> sh1) | (row[w1 + 1] << (32 - sh1)));
    *out0 = q4mf_dec8_3b(u0, cb_reg);
    *out1 = q4mf_dec8_3b(u1, cb_reg);
}
inline void q4mf_slm_unpack_4b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    (void)lane;
    const uint2 p = intel_sub_group_block_read2(row);
    *out0 = q4mf_dec8_4b(p.s0, cb_reg);
    *out1 = q4mf_dec8_4b(p.s1, cb_reg);
}
inline void q4mf_slm_unpack_5b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    const int off0 = lane * 5;
    const int w0 = off0 >> 2, sh0 = (off0 & 3) * 8;
    const ulong u0 = ((ulong)row[w0] | ((ulong)row[w0 + 1] << 32)) >> sh0;
    const int off1 = 80 + off0;
    const int w1 = off1 >> 2, sh1 = (off1 & 3) * 8;
    const ulong u1 = ((ulong)row[w1] | ((ulong)row[w1 + 1] << 32)) >> sh1;
    *out0 = q4mf_dec8_5b(u0, cb_reg);
    *out1 = q4mf_dec8_5b(u1, cb_reg);
}

// Unpack 8 codes from a global pointer using register-resident codebook (zero constant-table spills).
inline float8 q4mf_unpack8_2b(global const uchar* p, float cb_reg) {
    uint u16 = (uint)p[0] | ((uint)p[1] << 8);
    return q4mf_dec8_2b(u16, cb_reg);
}
inline float8 q4mf_unpack8_3b(global const uchar* p, float cb_reg) {
    uint u24 = (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16);
    return q4mf_dec8_3b(u24, cb_reg);
}
inline float8 q4mf_unpack8_4b(global const uchar* p, float cb_reg) {
    uint u32 = *((global const uint*)p);
    return q4mf_dec8_4b(u32, cb_reg);
}
inline float8 q4mf_unpack8_5b(global const uchar* p, float cb_reg) {
    ulong u40 = (ulong)p[0] | ((ulong)p[1] << 8) | ((ulong)p[2] << 16) | ((ulong)p[3] << 24) | ((ulong)p[4] << 32);
    return q4mf_dec8_5b(u40, cb_reg);
}

inline void q4mf_pack8_2b(global uchar* p, uint8 q) {
    p[0] = (uchar)(q.s0 | (q.s1 << 2) | (q.s2 << 4) | (q.s3 << 6));
    p[1] = (uchar)(q.s4 | (q.s5 << 2) | (q.s6 << 4) | (q.s7 << 6));
}
inline void q4mf_pack8_3b(global uchar* p, uint8 q) {
    uint u = q.s0 | (q.s1 << 3) | (q.s2 << 6) | (q.s3 << 9) |
             (q.s4 << 12) | (q.s5 << 15) | (q.s6 << 18) | (q.s7 << 21);
    p[0] = (uchar)(u & 0xFFu);
    p[1] = (uchar)((u >> 8) & 0xFFu);
    p[2] = (uchar)((u >> 16) & 0xFFu);
}
inline void q4mf_pack8_4b(global uchar* p, uint8 q) {
    uint u = q.s0 | (q.s1 << 4) | (q.s2 << 8) | (q.s3 << 12) |
             (q.s4 << 16) | (q.s5 << 20) | (q.s6 << 24) | (q.s7 << 28);
    *((global uint*)p) = u;
}
inline void q4mf_pack8_5b(global uchar* p, uint8 q) {
    ulong u = (ulong)q.s0 | ((ulong)q.s1 << 5) | ((ulong)q.s2 << 10) | ((ulong)q.s3 << 15) |
              ((ulong)q.s4 << 20) | ((ulong)q.s5 << 25) | ((ulong)q.s6 << 30) | ((ulong)q.s7 << 35);
    p[0] = (uchar)(u & 0xFFul);
    p[1] = (uchar)((u >> 8) & 0xFFul);
    p[2] = (uchar)((u >> 16) & 0xFFul);
    p[3] = (uchar)((u >> 24) & 0xFFul);
    p[4] = (uchar)((u >> 32) & 0xFFul);
}

// =========================================================================
// 0. In-place FWHT-256 on BF16 rows [N, 256] (unrotates XMX prefill output).
//    Grid: (N, 1, 1), Local: (16, 1, 1).
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_fwht256_bf16_inplace(
    global ushort* restrict x,
    const int N
) {
    const int row  = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    if (row >= N) return;
    global ushort* p = x + (long)row * 256;
    float8 v0 = q4mf_load_bf16_8(p + lane * 8);
    float8 v1 = q4mf_load_bf16_8(p + 128 + lane * 8);
    q4mf_fwht256_sg16(&v0, &v1, lane);
    q4mf_store_bf16_8(p + lane * 8, v0);
    q4mf_store_bf16_8(p + 128 + lane * 8, v1);
}

// Compute 0-byte Cauchy-Schwarz gain d_c* = clip(sqrt(g_k / max(g_q, 1e-4)), 0.25, 4.0)
// Pair-shared on RoPE dims 0..63 (lane 0..7 in v0, paired across lane^4), per-dim on NoPE dims 64..255.
__attribute__((always_inline))
inline void q4mf_cs_gains(
    global const ushort* restrict q_norm_w,
    global const ushort* restrict k_norm_w,
    int lane,
    float8* d0_out,
    float8* d1_out
) {
    float8 wq0 = (float8)(1.0f) + q4mf_load_bf16_8(q_norm_w + lane * 8);
    float8 wk0 = (float8)(1.0f) + q4mf_load_bf16_8(k_norm_w + lane * 8);
    float8 wq1 = (float8)(1.0f) + q4mf_load_bf16_8(q_norm_w + 128 + lane * 8);
    float8 wk1 = (float8)(1.0f) + q4mf_load_bf16_8(k_norm_w + 128 + lane * 8);

    float8 d0;
    #define CS_PAIR_COMP(C) { \
        float _qk = wq0.s##C * wq0.s##C; \
        float _kk = wk0.s##C * wk0.s##C; \
        float _qkp = intel_sub_group_shuffle_xor(_qk, 4u); \
        float _kkp = intel_sub_group_shuffle_xor(_kk, 4u); \
        float _gq = (lane < 8) ? sqrt(0.5f * (_qk + _qkp)) : fabs(wq0.s##C); \
        float _gk = (lane < 8) ? sqrt(0.5f * (_kk + _kkp)) : fabs(wk0.s##C); \
        d0.s##C = clamp(sqrt(_gk / fmax(_gq, 1e-4f)), 0.25f, 4.0f); \
    }
    CS_PAIR_COMP(0) CS_PAIR_COMP(1) CS_PAIR_COMP(2) CS_PAIR_COMP(3)
    CS_PAIR_COMP(4) CS_PAIR_COMP(5) CS_PAIR_COMP(6) CS_PAIR_COMP(7)
    #undef CS_PAIR_COMP

    float8 d1 = clamp(sqrt(fabs(wk1) / fmax(fabs(wq1), (float8)(1e-4f))), (float8)(0.25f), (float8)(4.0f));
    *d0_out = d0;
    *d1_out = d1;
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
#define Q4MF_SLM_UINTS_2 16
#define Q4MF_SLM_UINTS_3 26
#define Q4MF_SLM_UINTS_4 32
#define Q4MF_SLM_UINTS_5 42

#define Q4MF_ISSUE_2(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint K_IN0 = intel_sub_group_block_read((global const uint*)(K_cache + (SO) * 64)); \
    const uint K_IN1 = 0u, K_IN2 = 0u; \
    const uint V_IN0 = intel_sub_group_block_read((global const uint*)(V_cache + (SO) * 64)); \
    const uint V_IN1 = 0u, V_IN2 = 0u;
#define Q4MF_STAGE_2(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    k_slm[(BUF)][sg][lane] = K_IN0; \
    v_slm[(BUF)][sg][lane] = V_IN0;

#define Q4MF_ISSUE_3(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    global const uint* _kg = (global const uint*)(K_cache + (SO) * 96); \
    global const uint* _vg = (global const uint*)(V_cache + (SO) * 96); \
    const uint K_IN0 = intel_sub_group_block_read(_kg); \
    const uint K_IN1 = (lane < 8) ? _kg[16 + lane] : 0u; \
    const uint K_IN2 = 0u; \
    const uint V_IN0 = intel_sub_group_block_read(_vg); \
    const uint V_IN1 = (lane < 8) ? _vg[16 + lane] : 0u; \
    const uint V_IN2 = 0u;
#define Q4MF_STAGE_3(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    k_slm[(BUF)][sg][lane] = K_IN0; \
    v_slm[(BUF)][sg][lane] = V_IN0; \
    if (lane < 8) { k_slm[(BUF)][sg][16 + lane] = K_IN1; v_slm[(BUF)][sg][16 + lane] = V_IN1; }

#define Q4MF_ISSUE_4(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint2 _kp = intel_sub_group_block_read2((global const uint*)(K_cache + (SO) * 128)); \
    const uint2 _vp = intel_sub_group_block_read2((global const uint*)(V_cache + (SO) * 128)); \
    const uint K_IN0 = _kp.s0, K_IN1 = _kp.s1, K_IN2 = 0u; \
    const uint V_IN0 = _vp.s0, V_IN1 = _vp.s1, V_IN2 = 0u;
#define Q4MF_STAGE_4(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    k_slm[(BUF)][sg][     lane] = K_IN0; \
    k_slm[(BUF)][sg][16 + lane] = K_IN1; \
    v_slm[(BUF)][sg][     lane] = V_IN0; \
    v_slm[(BUF)][sg][16 + lane] = V_IN1;

#define Q4MF_ISSUE_5(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    global const uint* _kg = (global const uint*)(K_cache + (SO) * 160); \
    global const uint* _vg = (global const uint*)(V_cache + (SO) * 160); \
    const uint2 _kp = intel_sub_group_block_read2(_kg); \
    const uint  K_IN2 = (lane < 8) ? _kg[32 + lane] : 0u; \
    const uint2 _vp = intel_sub_group_block_read2(_vg); \
    const uint  V_IN2 = (lane < 8) ? _vg[32 + lane] : 0u; \
    const uint K_IN0 = _kp.s0, K_IN1 = _kp.s1; \
    const uint V_IN0 = _vp.s0, V_IN1 = _vp.s1;
#define Q4MF_STAGE_5(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    k_slm[(BUF)][sg][     lane] = K_IN0; \
    k_slm[(BUF)][sg][16 + lane] = K_IN1; \
    v_slm[(BUF)][sg][     lane] = V_IN0; \
    v_slm[(BUF)][sg][16 + lane] = V_IN1; \
    if (lane < 8) { k_slm[(BUF)][sg][32 + lane] = K_IN2; v_slm[(BUF)][sg][32 + lane] = V_IN2; }

// =========================================================================
// Templated generator for 2b, 3b, 4b, 5b ManifoldKV kernels (zero runtime branches!)
// =========================================================================
#define DEFINE_MANIFOLD_KERNELS(BITS, BPER8, ROWBYTES, QUANT_FN, CB_ARR, PACK_FN, UNPACK_FN) \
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
    const float sigma = sqrt(yy * (1.0f / 256.0f)); \
    const float inv_sigma = (sigma > 1e-12f) ? (1.0f / sigma) : 0.0f; \
    const float8 z0 = y0 * inv_sigma; \
    const float8 z1 = y1 * inv_sigma; \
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
    if (is_value) { \
        sc = (cc > 1e-12f) ? (cy / cc) : sigma; \
    } else { \
        sc = (cy > 1e-12f) ? (yy / cy) : sigma; \
    } \
    PACK_FN(dst_row + lane * (BPER8), q0); \
    PACK_FN(dst_row + 16 * (BPER8) + lane * (BPER8), q1); \
    if (lane == 0) *dst_scale = sc; \
} \
\
__attribute__((always_inline)) \
inline void q4mf_store_body_##BITS##b( \
    const int is_mrope, \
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
    const int m    = (int)get_group_id(1); \
    const int lane = (int)get_sub_group_local_id(); \
    const int kv_pos = kv_positions[m]; \
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256; \
    global const ushort* row = qkv_gate_in + (long)m * row_stride; \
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
    q4mf_cs_gains(q_norm_w, k_norm_w, lane, &cs0, &cs1); \
    if (is_q) { \
        v0 *= cs0; \
        v1 *= cs1; \
        q4mf_fwht256_sg16(&v0, &v1, lane); \
        global ushort* qd = q_out + ((long)m * Hq + h) * 256; \
        q4mf_store_bf16_8(qd + lane * 8, v0); \
        q4mf_store_bf16_8(qd + 128 + lane * 8, v1); \
        global const uint4* gs = (global const uint4*)(row + (long)h * 512 + 256); \
        global uint4* gd = (global uint4*)(gate_out + ((long)m * Hq + h) * 256); \
        gd[lane]      = gs[lane]; \
        gd[16 + lane] = gs[16 + lane]; \
    } else { \
        v0 /= cs0; \
        v1 /= cs1; \
        q4mf_fwht256_sg16(&v0, &v1, lane); \
        const long kv_row = (long)kv_pos * Hkv + hk; \
        const long sink_off = ((long)clamp(kv_pos, 0, 3) * Hkv + hk) * 256; \
        q4mf_quant_store_##BITS##b(v0, v1, lane, 0, k_cache + kv_row * (ROWBYTES), k_scale + kv_row, kv_pos, k_sink + sink_off); \
        global const ushort* vsrc = row + (long)Hq * 512 + (long)(Hkv + hk) * 256; \
        float8 u0 = q4mf_load_bf16_8(vsrc + lane * 8); \
        float8 u1 = q4mf_load_bf16_8(vsrc + 128 + lane * 8); \
        q4mf_fwht256_sg16(&u0, &u1, lane); \
        q4mf_quant_store_##BITS##b(u0, u1, lane, 1, v_cache + kv_row * (ROWBYTES), v_scale + kv_row, kv_pos, v_sink + sink_off); \
    } \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qkv_gate_norm_rope_store_m##BITS( \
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
    q4mf_store_body_##BITS##b(0, qkv_gate_in, positions, (global const int*)0, inv_freq, q_norm_w, k_norm_w, \
                              q_out, gate_out, k_cache, v_cache, k_scale, v_scale, k_sink, v_sink, Hq, Hkv, eps); \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qkv_gate_norm_mrope_store_m##BITS( \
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
    q4mf_store_body_##BITS##b(1, qkv_gate_in, kv_positions, mrope_pos, inv_freq, q_norm_w, k_norm_w, \
                              q_out, gate_out, k_cache, v_cache, k_scale, v_scale, k_sink, v_sink, Hq, Hkv, eps); \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_attn_gqa_m##BITS##_d256( \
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
    const float cb_reg = q4mf_cb_reg_##BITS##b(lane); \
    global const ushort* qptr = q_in + ((long)m * Hq + hq) * D; \
    float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale; \
    float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale; \
    float8 ov0 = (float8)(0.0f); \
    float8 ov1 = (float8)(0.0f); \
    const float LOG2E = 1.4426950408889634f; \
    float m_max = -1e30f; \
    float l_sum = 0.0f; \
    /* Cooperative 8-SG SLM staging when G == 8 (standard Qwen4 GQA) for 8x less global bandwidth! */ \
    local uint  dk_slm[8][Q4MF_SLM_UINTS_##BITS] __attribute__((aligned(64))); \
    local uint  dv_slm[8][Q4MF_SLM_UINTS_##BITS] __attribute__((aligned(64))); \
    local float dks_slm[8]; \
    local float dvs_slm[8]; \
    if (G == 8) { \
        for (int tb = s0; tb < s1; tb += 8) { \
            const int ntok = min(8, s1 - tb); \
            const int my_t = (sg < ntok) ? (tb + sg) : tb; \
            const int my_slot = (ring_cap > 0) ? (my_t % ring_cap) : my_t; \
            const long so_ = (long)my_slot * Hkv + hkv; \
            global const uchar* K_cache = k_cache; \
            global const uchar* V_cache = v_cache; \
            Q4MF_ISSUE_##BITS(so_, ki0, ki1, ki2, vi0, vi1, vi2) \
            const float ksi = k_scale[so_]; \
            const float vsi = v_scale[so_]; \
            if (sg < ntok) { \
                if (BITS == 2) { dk_slm[sg][lane] = ki0; dv_slm[sg][lane] = vi0; } \
                else if (BITS == 3) { dk_slm[sg][lane] = ki0; dv_slm[sg][lane] = vi0; if (lane < 8) { dk_slm[sg][16 + lane] = ki1; dv_slm[sg][16 + lane] = vi1; } } \
                else if (BITS == 4) { dk_slm[sg][lane] = ki0; dk_slm[sg][16 + lane] = ki1; dv_slm[sg][lane] = vi0; dv_slm[sg][16 + lane] = vi1; } \
                else { dk_slm[sg][lane] = ki0; dk_slm[sg][16 + lane] = ki1; dv_slm[sg][lane] = vi0; dv_slm[sg][16 + lane] = vi1; if (lane < 8) { dk_slm[sg][32 + lane] = ki2; dv_slm[sg][32 + lane] = vi2; } } \
                if (lane == 0) { dks_slm[sg] = ksi; dvs_slm[sg] = vsi; } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            for (int j = 0; j < ntok; ++j) { \
                const int slot = (ring_cap > 0) ? ((tb + j) % ring_cap) : (tb + j); \
                float8 kf0, kf1, vf0, vf1; \
                float ks, vs; \
                if (slot < 4) { \
                    const long so = ((long)slot * Hkv + hkv) * 256; \
                    kf0 = q4mf_load_bf16_8(k_sink + so + lane * 8); \
                    kf1 = q4mf_load_bf16_8(k_sink + so + 128 + lane * 8); \
                    vf0 = q4mf_load_bf16_8(v_sink + so + lane * 8); \
                    vf1 = q4mf_load_bf16_8(v_sink + so + 128 + lane * 8); \
                    ks = 1.0f; vs = 1.0f; \
                } else { \
                    q4mf_slm_unpack_##BITS##b(dk_slm[j], lane, cb_reg, &kf0, &kf1); \
                    q4mf_slm_unpack_##BITS##b(dv_slm[j], lane, cb_reg, &vf0, &vf1); \
                    ks = dks_slm[j]; \
                    vs = dvs_slm[j]; \
                } \
                const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks; \
                const float new_m = fmax(m_max, sc); \
                const float alpha = native_exp2((m_max - new_m) * LOG2E); \
                const float beta  = native_exp2((sc - new_m) * LOG2E); \
                ov0 = fma(vf0, (float8)(beta * vs), ov0 * alpha); \
                ov1 = fma(vf1, (float8)(beta * vs), ov1 * alpha); \
                l_sum = fma(l_sum, alpha, beta); \
                m_max = new_m; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } else { \
        for (int t = s0; t < s1; ++t) { \
            const int slot = (ring_cap > 0) ? (t % ring_cap) : t; \
            float8 kf0, kf1, vf0, vf1; \
            float ks, vs; \
            if (slot < 4) { \
                const long so = ((long)slot * Hkv + hkv) * 256; \
                kf0 = q4mf_load_bf16_8(k_sink + so + lane * 8); \
                kf1 = q4mf_load_bf16_8(k_sink + so + 128 + lane * 8); \
                vf0 = q4mf_load_bf16_8(v_sink + so + lane * 8); \
                vf1 = q4mf_load_bf16_8(v_sink + so + 128 + lane * 8); \
                ks = 1.0f; vs = 1.0f; \
            } else { \
                const long kv_row = (long)slot * Hkv + hkv; \
                global const uchar* kp = k_cache + kv_row * (ROWBYTES); \
                global const uchar* vp = v_cache + kv_row * (ROWBYTES); \
                kf0 = UNPACK_FN(kp + lane * (BPER8), cb_reg); \
                kf1 = UNPACK_FN(kp + 16 * (BPER8) + lane * (BPER8), cb_reg); \
                vf0 = UNPACK_FN(vp + lane * (BPER8), cb_reg); \
                vf1 = UNPACK_FN(vp + 16 * (BPER8) + lane * (BPER8), cb_reg); \
                ks = k_scale[kv_row]; \
                vs = v_scale[kv_row]; \
            } \
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks; \
            const float new_m = fmax(m_max, sc); \
            const float alpha = native_exp2((m_max - new_m) * LOG2E); \
            const float beta  = native_exp2((sc - new_m) * LOG2E); \
            ov0 = fma(vf0, (float8)(beta * vs), ov0 * alpha); \
            ov1 = fma(vf1, (float8)(beta * vs), ov1 * alpha); \
            l_sum = fma(l_sum, alpha, beta); \
            m_max = new_m; \
        } \
    } \
    q4mf_fwht256_sg16(&ov0, &ov1, lane); \
    if (num_splits == 1) { \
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
            mid_ml[base_ml]     = m_max; \
            mid_ml[base_ml + 1] = l_sum; \
        } \
    } \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qsa_sparse_attn_stage1_m##BITS( \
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
    const int hkv  = (int)get_group_id(0); \
    const int sid  = (int)get_group_id(1); \
    const int m    = (int)get_group_id(2); \
    const int lid  = (int)get_local_id(0); \
    const int sg   = lid >> 4; \
    const int lane = lid & 15; \
    const int gqa  = Hq / Hkv; \
    const int hq   = hkv * gqa + min(head_base + sg, gqa - 1); \
    local uint  k_slm[2][8][Q4MF_SLM_UINTS_##BITS] __attribute__((aligned(64))); \
    local uint  v_slm[2][8][Q4MF_SLM_UINTS_##BITS] __attribute__((aligned(64))); \
    local float ks_slm[2][8]; \
    local float vs_slm[2][8]; \
    local int   tp_slm[2][8]; \
    local int   g_slm[64]; \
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
    const float cb_reg = q4mf_cb_reg_##BITS##b(lane); \
    global const ushort* qptr = Q + ((long)m * Hq + hq) * 256; \
    float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale; \
    float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale; \
    float8 ov0 = (float8)(0.0f); \
    float8 ov1 = (float8)(0.0f); \
    const float LOG2E = 1.4426950408889634f; \
    float m_max = -1e30f; \
    float l_sum = 0.0f; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int bi = 0; \
    int cur_ntok = 0; \
    { \
        int tp = -1; \
        int _nt = 0, _grps = 0; \
        while (bi < nb && _grps < 2) { \
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
            ++bi; \
            if (_g == -1) continue; \
            const int _bp = (_g == -2) ? tail_start : (_g << 2); \
            const int _gl = (_g == -2) ? tail_len : 4; \
            if (sg >= _nt && sg < _nt + _gl) tp = _bp + (sg - _nt); \
            _nt += _gl; \
            ++_grps; \
        } \
        cur_ntok = _nt; \
        const long so_ = (long)max(tp, 0) * Hkv + hkv; \
        Q4MF_ISSUE_##BITS(so_, ki0, ki1, ki2, vi0, vi1, vi2) \
        const float ksi = K_scale[so_]; \
        const float vsi = V_scale[so_]; \
        if (tp >= 0) { \
            Q4MF_STAGE_##BITS(0, ki0, ki1, ki2, vi0, vi1, vi2) \
            if (lane == 0) { ks_slm[0][sg] = ksi; vs_slm[0][sg] = vsi; tp_slm[0][sg] = tp; } \
        } \
    } \
    int cur_buf = 0; \
    while (cur_ntok > 0) { \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int nxt_buf = cur_buf ^ 1; \
        int nxt_ntok = 0; \
        int nxt_tp = -1; \
        { \
            int _nt = 0, _grps = 0; \
            while (bi < nb && _grps < 2) { \
                const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
                ++bi; \
                if (_g == -1) continue; \
                const int _bp = (_g == -2) ? tail_start : (_g << 2); \
                const int _gl = (_g == -2) ? tail_len : 4; \
                if (sg >= _nt && sg < _nt + _gl) nxt_tp = _bp + (sg - _nt); \
                _nt += _gl; \
                ++_grps; \
            } \
            nxt_ntok = _nt; \
        } \
        const long nso_ = (long)max(nxt_tp, 0) * Hkv + hkv; \
        Q4MF_ISSUE_##BITS(nso_, nki0, nki1, nki2, nvi0, nvi1, nvi2) \
        const float nksi = K_scale[nso_]; \
        const float nvsi = V_scale[nso_]; \
        for (int t = 0; t < cur_ntok; ++t) { \
            const int tp = tp_slm[cur_buf][t]; \
            float8 kf0, kf1, vf0, vf1; \
            float ks, vs; \
            if (tp < 4) { \
                const long so = ((long)tp * Hkv + hkv) * 256; \
                kf0 = q4mf_load_bf16_8(K_sink + so + lane * 8); \
                kf1 = q4mf_load_bf16_8(K_sink + so + 128 + lane * 8); \
                vf0 = q4mf_load_bf16_8(V_sink + so + lane * 8); \
                vf1 = q4mf_load_bf16_8(V_sink + so + 128 + lane * 8); \
                ks = 1.0f; vs = 1.0f; \
            } else { \
                q4mf_slm_unpack_##BITS##b(k_slm[cur_buf][t], lane, cb_reg, &kf0, &kf1); \
                q4mf_slm_unpack_##BITS##b(v_slm[cur_buf][t], lane, cb_reg, &vf0, &vf1); \
                ks = ks_slm[cur_buf][t]; \
                vs = vs_slm[cur_buf][t]; \
            } \
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks; \
            const float new_m = fmax(m_max, sc); \
            const float alpha = native_exp2((m_max - new_m) * LOG2E); \
            const float p_val = native_exp2((sc - new_m) * LOG2E); \
            ov0 = fma(vf0, (float8)(p_val * vs), ov0 * alpha); \
            ov1 = fma(vf1, (float8)(p_val * vs), ov1 * alpha); \
            l_sum = fma(l_sum, alpha, p_val); \
            m_max = new_m; \
        } \
        if (nxt_tp >= 0) { \
            Q4MF_STAGE_##BITS(nxt_buf, nki0, nki1, nki2, nvi0, nvi1, nvi2) \
            if (lane == 0) { ks_slm[nxt_buf][sg] = nksi; vs_slm[nxt_buf][sg] = nvsi; tp_slm[nxt_buf][sg] = nxt_tp; } \
        } \
        cur_buf = nxt_buf; \
        cur_ntok = nxt_ntok; \
    } \
    q4mf_fwht256_sg16(&ov0, &ov1, lane); \
    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256; \
    vstore8(ov0, 0, Mid_o + mo + lane * 8); \
    vstore8(ov1, 0, Mid_o + mo + 128 + lane * 8); \
    if (lane == 0) { \
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2; \
        Mid_ml[ml + 0] = m_max; \
        Mid_ml[ml + 1] = l_sum; \
    } \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qsa_xmx_prefill_v2_m##BITS( \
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
    local uint  k_slm[2048] __attribute__((aligned(64))); \
    local uint  v_slm[2048] __attribute__((aligned(64))); \
    local float x_slm[2048] __attribute__((aligned(64))); \
    const int wg_q   = (int)get_group_id(0); \
    const int hk     = (int)get_group_id(1); \
    const int sg     = (int)get_sub_group_id(); \
    const int lane   = (int)get_sub_group_local_id(); \
    const int gqa_h  = sg >> 1; \
    const int dh     = sg & 1; \
    const int gqa_n  = Hq / Hkv; \
    const int hvalid = (head_base + gqa_h) < gqa_n; \
    const int hq     = hk * gqa_n + head_base + gqa_h; \
    const int m0     = wg_q * 8; \
    const int q_cnt  = min(8, M - m0); \
    const int vp     = sg & 7; \
    const int vh     = sg >> 3; \
    const float LOG2E = 1.4426950408889634f; \
    const float cb_reg = q4mf_cb_reg_##BITS##b(lane); \
    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1; \
    int8 pr; \
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1); \
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3); \
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5); \
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7); \
    const int pos_last  = sub_group_broadcast(pos_l, q_cnt - 1); \
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX); \
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu; \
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
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f); \
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f); \
    float8 lp = (float8)(0.0f); \
    float8 m_max = (float8)(-1e29f); \
    local const uint*  kqp = k_slm + 1024 * dh; \
    local const uint*  vqp = v_slm + 1024 * dh; \
    local uint*        xwp = (local uint*)(x_slm + sg * 128); \
    local const uint*  xrp = (local const uint*)(x_slm + (sg ^ 1) * 128); \
    for (int i = 0; i < n_tiles; ++i) { \
        int tl = -1; \
        uint am = 0u; \
        if (is_sparse && i < n_main) { \
            const int uix = i * 4 + (lane >> 2); \
            if (uix < n_union) { \
                tl = (ug[uix] << 2) + (lane & 3); \
                am = (uint)um[uix]; \
            } \
        } else { \
            tl = (!is_sparse) ? (((i * 16 + lane) < k_end) ? (i * 16 + lane) : -1) \
                              : ((i == n_main && lane < tail_span) ? (tail_min + lane) : -1); \
            if (!is_sparse) { \
                if (i * 16 + 15 <= pos_min) am = 0xFFu; \
                else if (tl >= 0) { \
                    am = (uint)(tl <= pr.s0) | ((uint)(tl <= pr.s1) << 1) | ((uint)(tl <= pr.s2) << 2) | \
                         ((uint)(tl <= pr.s3) << 3) | ((uint)(tl <= pr.s4) << 4) | ((uint)(tl <= pr.s5) << 5) | \
                         ((uint)(tl <= pr.s6) << 6) | ((uint)(tl <= pr.s7) << 7); \
                } \
            } else if (tl >= 0) { \
                if (pr.s0 >= 0 && tl >= (((pr.s0+1)>>2)*4) && tl <= pr.s0) am |= 1u; \
                if (pr.s1 >= 0 && tl >= (((pr.s1+1)>>2)*4) && tl <= pr.s1) am |= 2u; \
                if (pr.s2 >= 0 && tl >= (((pr.s2+1)>>2)*4) && tl <= pr.s2) am |= 4u; \
                if (pr.s3 >= 0 && tl >= (((pr.s3+1)>>2)*4) && tl <= pr.s3) am |= 8u; \
                if (pr.s4 >= 0 && tl >= (((pr.s4+1)>>2)*4) && tl <= pr.s4) am |= 16u; \
                if (pr.s5 >= 0 && tl >= (((pr.s5+1)>>2)*4) && tl <= pr.s5) am |= 32u; \
                if (pr.s6 >= 0 && tl >= (((pr.s6+1)>>2)*4) && tl <= pr.s6) am |= 64u; \
                if (pr.s7 >= 0 && tl >= (((pr.s7+1)>>2)*4) && tl <= pr.s7) am |= 128u; \
            } \
        } \
        /* Stage K (SG sg stages dims 16*sg .. 16*sg+15 of lane's key tl) */ \
        { \
            float16 kf = (float16)(0.0f); \
            if (tl >= 0) { \
                if (tl < 4) { \
                    const long so = ((long)tl * Hkv + hk) * 256 + sg * 16; \
                    kf = (float16)(q4mf_load_bf16_8(k_sink + so), q4mf_load_bf16_8(k_sink + so + 8)); \
                } else { \
                    const long kv_row = (long)tl * Hkv + hk; \
                    global const uchar* kp = k_cache + kv_row * (ROWBYTES) + sg * 2 * (BPER8); \
                    const float ks = k_scale[kv_row]; \
                    kf = (float16)(UNPACK_FN(kp, cb_reg), UNPACK_FN(kp + (BPER8), cb_reg)) * ks; \
                } \
            } \
            intel_sub_group_block_write8(k_slm + sg * 128, as_uint8(intel_convert_bfloat1616_as_ushort16(kf))); \
        } \
        /* Stage V (SG (vh, vp) stages half vh of keys 2*vp and 2*vp+1) */ \
        { \
            const int ta = sub_group_broadcast(tl, 2 * vp); \
            const int tb = sub_group_broadcast(tl, 2 * vp + 1); \
            float8 fa = (float8)(0.0f), fb = (float8)(0.0f); \
            if (ta >= 0) { \
                if (ta < 4) fa = q4mf_load_bf16_8(v_sink + ((long)ta * Hkv + hk) * 256 + vh * 128 + lane * 8); \
                else { \
                    const long r = (long)ta * Hkv + hk; \
                    fa = UNPACK_FN(v_cache + r * (ROWBYTES) + (vh * 16 + lane) * (BPER8), cb_reg) * v_scale[r]; \
                } \
            } \
            if (tb >= 0) { \
                if (tb < 4) fb = q4mf_load_bf16_8(v_sink + ((long)tb * Hkv + hk) * 256 + vh * 128 + lane * 8); \
                else { \
                    const long r = (long)tb * Hkv + hk; \
                    fb = UNPACK_FN(v_cache + r * (ROWBYTES) + (vh * 16 + lane) * (BPER8), cb_reg) * v_scale[r]; \
                } \
            } \
            const ushort8 ua = intel_convert_bfloat168_as_ushort8(fa); \
            const ushort8 ub = intel_convert_bfloat168_as_ushort8(fb); \
            vstore8(upsample(ub, ua), 0, v_slm + vh * 1024 + (lane >> 1) * 128 + vp * 16 + (lane & 1) * 8); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float8 sc = (float8)(0.0f); \
        if (hvalid) { \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kqp + 128 * 0)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kqp + 128 * 1)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kqp + 128 * 2)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kqp + 128 * 3)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(intel_sub_group_block_read8(kqp + 128 * 4)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(intel_sub_group_block_read8(kqp + 128 * 5)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(intel_sub_group_block_read8(kqp + 128 * 6)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(intel_sub_group_block_read8(kqp + 128 * 7)), sc); \
            intel_sub_group_block_write8(xwp, as_uint8(sc)); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (hvalid) { \
            sc += as_float8(intel_sub_group_block_read8(xrp)); \
            if (is_sparse || sub_group_ballot((am | inv_rows) != 0xFFu).x != 0u) { \
                sc.s0 = ((am >> 0) & 1u) ? sc.s0 : -1e30f; sc.s1 = ((am >> 1) & 1u) ? sc.s1 : -1e30f; \
                sc.s2 = ((am >> 2) & 1u) ? sc.s2 : -1e30f; sc.s3 = ((am >> 3) & 1u) ? sc.s3 : -1e30f; \
                sc.s4 = ((am >> 4) & 1u) ? sc.s4 : -1e30f; sc.s5 = ((am >> 5) & 1u) ? sc.s5 : -1e30f; \
                sc.s6 = ((am >> 6) & 1u) ? sc.s6 : -1e30f; sc.s7 = ((am >> 7) & 1u) ? sc.s7 : -1e30f; \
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
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(p)); \
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vqp + 128 * 0)), o0); \
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vqp + 128 * 1)), o1); \
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vqp + 128 * 2)), o2); \
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vqp + 128 * 3)), o3); \
            o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vqp + 128 * 4)), o4); \
            o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vqp + 128 * 5)), o5); \
            o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vqp + 128 * 6)), o6); \
            o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vqp + 128 * 7)), o7); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (hvalid) { \
        if (0 < q_cnt) { const float _l = sub_group_reduce_add(lp.s0); const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; intel_sub_group_block_write_us8(out_direct + ((long)(m0 + 0) * Hq + hq) * 256 + dh * 128, (ushort8)(f32_to_bf16(o0.s0*_i), f32_to_bf16(o1.s0*_i), f32_to_bf16(o2.s0*_i), f32_to_bf16(o3.s0*_i), f32_to_bf16(o4.s0*_i), f32_to_bf16(o5.s0*_i), f32_to_bf16(o6.s0*_i), f32_to_bf16(o7.s0*_i))); } \
        if (1 < q_cnt) { const float _l = sub_group_reduce_add(lp.s1); const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; intel_sub_group_block_write_us8(out_direct + ((long)(m0 + 1) * Hq + hq) * 256 + dh * 128, (ushort8)(f32_to_bf16(o0.s1*_i), f32_to_bf16(o1.s1*_i), f32_to_bf16(o2.s1*_i), f32_to_bf16(o3.s1*_i), f32_to_bf16(o4.s1*_i), f32_to_bf16(o5.s1*_i), f32_to_bf16(o6.s1*_i), f32_to_bf16(o7.s1*_i))); } \
        if (2 < q_cnt) { const float _l = sub_group_reduce_add(lp.s2); const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; intel_sub_group_block_write_us8(out_direct + ((long)(m0 + 2) * Hq + hq) * 256 + dh * 128, (ushort8)(f32_to_bf16(o0.s2*_i), f32_to_bf16(o1.s2*_i), f32_to_bf16(o2.s2*_i), f32_to_bf16(o3.s2*_i), f32_to_bf16(o4.s2*_i), f32_to_bf16(o5.s2*_i), f32_to_bf16(o6.s2*_i), f32_to_bf16(o7.s2*_i))); } \
        if (3 < q_cnt) { const float _l = sub_group_reduce_add(lp.s3); const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; intel_sub_group_block_write_us8(out_direct + ((long)(m0 + 3) * Hq + hq) * 256 + dh * 128, (ushort8)(f32_to_bf16(o0.s3*_i), f32_to_bf16(o1.s3*_i), f32_to_bf16(o2.s3*_i), f32_to_bf16(o3.s3*_i), f32_to_bf16(o4.s3*_i), f32_to_bf16(o5.s3*_i), f32_to_bf16(o6.s3*_i), f32_to_bf16(o7.s3*_i))); } \
        if (4 < q_cnt) { const float _l = sub_group_reduce_add(lp.s4); const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; intel_sub_group_block_write_us8(out_direct + ((long)(m0 + 4) * Hq + hq) * 256 + dh * 128, (ushort8)(f32_to_bf16(o0.s4*_i), f32_to_bf16(o1.s4*_i), f32_to_bf16(o2.s4*_i), f32_to_bf16(o3.s4*_i), f32_to_bf16(o4.s4*_i), f32_to_bf16(o5.s4*_i), f32_to_bf16(o6.s4*_i), f32_to_bf16(o7.s4*_i))); } \
        if (5 < q_cnt) { const float _l = sub_group_reduce_add(lp.s5); const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; intel_sub_group_block_write_us8(out_direct + ((long)(m0 + 5) * Hq + hq) * 256 + dh * 128, (ushort8)(f32_to_bf16(o0.s5*_i), f32_to_bf16(o1.s5*_i), f32_to_bf16(o2.s5*_i), f32_to_bf16(o3.s5*_i), f32_to_bf16(o4.s5*_i), f32_to_bf16(o5.s5*_i), f32_to_bf16(o6.s5*_i), f32_to_bf16(o7.s5*_i))); } \
        if (6 < q_cnt) { const float _l = sub_group_reduce_add(lp.s6); const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; intel_sub_group_block_write_us8(out_direct + ((long)(m0 + 6) * Hq + hq) * 256 + dh * 128, (ushort8)(f32_to_bf16(o0.s6*_i), f32_to_bf16(o1.s6*_i), f32_to_bf16(o2.s6*_i), f32_to_bf16(o3.s6*_i), f32_to_bf16(o4.s6*_i), f32_to_bf16(o5.s6*_i), f32_to_bf16(o6.s6*_i), f32_to_bf16(o7.s6*_i))); } \
        if (7 < q_cnt) { const float _l = sub_group_reduce_add(lp.s7); const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; intel_sub_group_block_write_us8(out_direct + ((long)(m0 + 7) * Hq + hq) * 256 + dh * 128, (ushort8)(f32_to_bf16(o0.s7*_i), f32_to_bf16(o1.s7*_i), f32_to_bf16(o2.s7*_i), f32_to_bf16(o3.s7*_i), f32_to_bf16(o4.s7*_i), f32_to_bf16(o5.s7*_i), f32_to_bf16(o6.s7*_i), f32_to_bf16(o7.s7*_i))); } \
    } \
}

DEFINE_MANIFOLD_KERNELS(2, 2,  64, q4mf_quant_2b, kMfCb2, q4mf_pack8_2b, q4mf_unpack8_2b)
DEFINE_MANIFOLD_KERNELS(3, 3,  96, q4mf_quant_3b, kMfCb3, q4mf_pack8_3b, q4mf_unpack8_3b)
DEFINE_MANIFOLD_KERNELS(4, 4, 128, q4mf_quant_4b, kMfCb4, q4mf_pack8_4b, q4mf_unpack8_4b)
DEFINE_MANIFOLD_KERNELS(5, 5, 160, q4mf_quant_5b, kMfCb5, q4mf_pack8_5b, q4mf_unpack8_5b)
