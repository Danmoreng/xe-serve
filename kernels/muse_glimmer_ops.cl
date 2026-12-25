// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "xe2_common.h"
// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"

// ============================================================================================================
// Muse Glimmer 1.5 (30B) + DFlash-2 Assistant Xe2 Kernels (bmg_g21 / bmg_g31, hard 0 B spill gate).
//   * Target: dim=6656, inter=19968, H_q=32, H_kv=2, D=128, vocab=202048, SWA=2048 (39 SWA RoPE + 13 Global NoPE)
//   * DFlash-2 Assistant: dim=6656, inter=19968, H_q=32, H_kv=8, D=128, B=16, 5 layers, grouped conv (taps=2, G=16)
//   * Native weight formats:
//       - fractional_q4 (gs=256): Wp[N, K/2] uchar (q_even=b&0xF, q_odd=b>>4), Wsc/Woff[N, K/256] half, w=(q+off)*sc
//       - ModelOpt W4A16_NVFP4 (gs=16): Wp[N, K/2] uchar (OCP e2m1), Wsc_e4m3[N, K/16] uchar (e4m3fn), Wsc2 float
//       - BF16 [N, K] ushort
//   * Native KV cache formats:
//       - BF16 [ring_cap, H_kv, 128] (SWA ring or Global linear)
//       - QAT fractional_q4 (gs=32) Global NoPE: K_q4/V_q4[max_seq, H_kv, 64] uchar, sc/off[max_seq, H_kv, 4] half
//   * Two GRF builds from one source:
//       - muse_glimmer_ops_decode128 (-DMG_DECODE128_ONLY): 68 lean 128-GRF decode/verify/batch/strip/splitkv/tp2/vision kernels (+1 symtab = 69; 0 B spill, GRF=128)
//       - muse_glimmer_ops (-cl-intel-256-GRF-per-thread): all 78 kernels (+1 symtab = 79; L2-strip INT8 XMX DPAS + GQA XMX prefill)
// ============================================================================================================

#define MG_SG 16
#define MG_LOG2E 1.4426950408889634f

inline float mg_bf2f(ushort b) { return intel_convert_as_bfloat16_float(b); }

inline ushort mg_f2bf(float f) { return intel_convert_bfloat16_as_ushort(f); }

inline float mg_bfr(float f) { return mg_bf2f(mg_f2bf(f)); }

inline float mg_silu(float x) { return x / (1.0f + native_exp(-x)); }

inline float mg_sigmoid(float x) { return 1.0f / (1.0f + native_exp(-x)); }

inline float mg_softcap(float v, float out_mult, float softcap) {
    float x = v * out_mult;
    if (softcap > 0.0f) {
        x = softcap * tanh(x / softcap);
    }
    return x;
}

inline float8 mg_unpack_bf16_8(uint4 pk) {
    const ushort8 u = as_ushort8(pk);
    return (float8)(
        mg_bf2f(u.s0), mg_bf2f(u.s1), mg_bf2f(u.s2), mg_bf2f(u.s3),
        mg_bf2f(u.s4), mg_bf2f(u.s5), mg_bf2f(u.s6), mg_bf2f(u.s7)
    );
}

inline uint4 mg_pack_bf16_8(float8 r) {
    return as_uint4(intel_convert_bfloat168_as_ushort8(r));
}

// Unpack 8 unsigned 4-bit nibbles -> float8 (low nibble first) for multi-row weight reuse.
inline float8 mg_unpack_q4_u32_f8(uint u) {
    return (float8)(
        (float)( u        & 15u), (float)((u >>  4) & 15u),
        (float)((u >>  8) & 15u), (float)((u >> 12) & 15u),
        (float)((u >> 16) & 15u), (float)((u >> 20) & 15u),
        (float)((u >> 24) & 15u), (float)((u >> 28) & 15u)
    );
}

// Unpack 8 unsigned 4-bit nibbles -> 2 packed uints of 8 positive int8 bytes in [0, 15] for INT8 DPAS B-operand.
inline uint2 mg_q4_u32_to_i8x8(uint u) {
    // 8 nibbles -> 8 bytes (nibble i -> byte i): 14 ALU ops instead of 21 (spread 16 bits -> 2 x 16 bits -> 4 x 8 bits).
    const uint x0 = u & 0xFFFFu;
    const uint x1 = u >> 16;
    uint a0 = (x0 | (x0 << 8)) & 0x00FF00FFu;
    uint a1 = (x1 | (x1 << 8)) & 0x00FF00FFu;
    a0 = (a0 | (a0 << 4)) & 0x0F0F0F0Fu;
    a1 = (a1 | (a1 << 4)) & 0x0F0F0F0Fu;
    return (uint2)(a0, a1);
}

inline float8 mg_load_half8_bounded(const global half* p, int n) {
    if (n >= 8) return convert_float8(vload8(0, p));
    return (float8)(
        (0 < n) ? (float)p[0] : 0.0f, (1 < n) ? (float)p[1] : 0.0f,
        (2 < n) ? (float)p[2] : 0.0f, (3 < n) ? (float)p[3] : 0.0f,
        (4 < n) ? (float)p[4] : 0.0f, (5 < n) ? (float)p[5] : 0.0f,
        (6 < n) ? (float)p[6] : 0.0f, (7 < n) ? (float)p[7] : 0.0f
    );
}

inline float8 mg_load_f8_bounded(const global float* p, int n) {
    if (n >= 8) return vload8(0, p);
    return (float8)(
        (0 < n) ? p[0] : 0.0f, (1 < n) ? p[1] : 0.0f,
        (2 < n) ? p[2] : 0.0f, (3 < n) ? p[3] : 0.0f,
        (4 < n) ? p[4] : 0.0f, (5 < n) ? p[5] : 0.0f,
        (6 < n) ? p[6] : 0.0f, (7 < n) ? p[7] : 0.0f
    );
}

// Exact OCP E2M1 (4-bit) -> fp32 unscaled (2^-14 * val) and packed 8-nibble unpack.
inline float mg_e2m1_raw(uint c) {
    ushort h = (ushort)(((c & 7u) << 9) | ((c & 8u) << 12));
    return convert_float(as_half(h));
}

inline float8 mg_e2m1_u32_to_f8_raw(uint w) { return convert_float8(xe2_e2m1_u32_to_h8(w)); }

// Exact FP8 E4M3FN (8-bit) -> fp32 (full value = raw * 256.0f).
inline float mg_e4m3_to_f(uint c) {
    ushort h = (ushort)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
    return convert_float(as_half(h)) * 256.0f;
}

// Dot of 8 fp32 activations with 8 unsigned 4-bit nibbles packed in 1 uint (low nibble first).
inline float mg_dot_f8_q4u32(float8 x, uint u) {
    float acc = 0.0f;
    acc = fma(x.s0, (float)( u        & 15u), acc);
    acc = fma(x.s1, (float)((u >>  4) & 15u), acc);
    acc = fma(x.s2, (float)((u >>  8) & 15u), acc);
    acc = fma(x.s3, (float)((u >> 12) & 15u), acc);
    acc = fma(x.s4, (float)((u >> 16) & 15u), acc);
    acc = fma(x.s5, (float)((u >> 20) & 15u), acc);
    acc = fma(x.s6, (float)((u >> 24) & 15u), acc);
    acc = fma(x.s7, (float)((u >> 28) & 15u), acc);
    return acc;
}

inline float mg_sum_f8(float8 x) {
    return ((x.s0 + x.s1) + (x.s2 + x.s3)) + ((x.s4 + x.s5) + (x.s6 + x.s7));
}

inline float mg_dot_f8_f8(float8 a, float8 b) {
    float acc = 0.0f;
    acc = fma(a.s0, b.s0, acc);
    acc = fma(a.s1, b.s1, acc);
    acc = fma(a.s2, b.s2, acc);
    acc = fma(a.s3, b.s3, acc);
    acc = fma(a.s4, b.s4, acc);
    acc = fma(a.s5, b.s5, acc);
    acc = fma(a.s6, b.s6, acc);
    acc = fma(a.s7, b.s7, acc);
    return acc;
}

inline uint mg_quant4_pack(float a, float b, float c, float d, float inv_sc, int* acc_sum) {
    const int q0 = clamp((int)rint(a * inv_sc), -127, 127);
    const int q1 = clamp((int)rint(b * inv_sc), -127, 127);
    const int q2 = clamp((int)rint(c * inv_sc), -127, 127);
    const int q3 = clamp((int)rint(d * inv_sc), -127, 127);
    *acc_sum += (q0 + q1) + (q2 + q3);
    return ((uint)(uchar)(char)q0)       | (((uint)(uchar)(char)q1) << 8) |
           (((uint)(uchar)(char)q2) << 16) | (((uint)(uchar)(char)q3) << 24);
}

// Unpack 8 OCP E2M1 nibbles * blk_sc_raw -> 4 packed BF16 pairs for BF16 DPAS B-operand.
inline uint4 mg_nvfp4_u32_to_bf16x8(uint u, float blk_sc_raw) {
    const float8 w = mg_e2m1_u32_to_f8_raw(u) * blk_sc_raw;
    return mg_pack_bf16_8(w);
}

// Exact BF16-rounded silu(gate) * up for 8 packed BF16 elements (0-ULP identical to mg_silu_mul_bf16 -> readback).
inline float8 mg_silu_mul_bfr8(uint4 gp, uint4 up) {
    const float8 g = mg_unpack_bf16_8(gp);
    const float8 u = mg_unpack_bf16_8(up);
    const float8 r = (float8)(
        mg_silu(g.s0) * u.s0, mg_silu(g.s1) * u.s1,
        mg_silu(g.s2) * u.s2, mg_silu(g.s3) * u.s3,
        mg_silu(g.s4) * u.s4, mg_silu(g.s5) * u.s5,
        mg_silu(g.s6) * u.s6, mg_silu(g.s7) * u.s7
    );
    return mg_unpack_bf16_8(mg_pack_bf16_8(r));
}

// ============================================================================================================
// 1-2. Embeddings (fractional_q4 gs=256 & BF16) with optional weightless RMSNorm
// ============================================================================================================

// 1. fractional_q4 gs=256 embedding lookup + optional weightless RMSNorm -> BF16.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_embed_bf16(
    const global uchar*  restrict Wp,
    const global half*   restrict Wsc,
    const global half*   restrict Woff,
    const global int*    restrict ids,
    global ushort*       restrict out,
    const int M, const int D, const int apply_norm, const float eps
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid = (int)get_local_id(0);
    const int id = ids[m];
    const int D2 = D >> 1;
    const int G  = D >> 8;
    global ushort* dst = out + (size_t)m * (size_t)D;

    if (id < 0) {
        for (int d = tid; d < D; d += 256) dst[d] = (ushort)0;
        return;
    }

    const global uchar* wrow = Wp   + (size_t)id * (size_t)D2;
    const global half*  srow = Wsc  + (size_t)id * (size_t)G;
    const global half*  orow = Woff + (size_t)id * (size_t)G;

    if (!apply_norm) {
        for (int i = tid; i < D2; i += 256) {
            const uint b = (uint)wrow[i];
            const int g = i >> 7;
            const float sc  = (float)srow[g];
            const float off = (float)orow[g];
            const float v0 = ((float)(b & 15u) + off) * sc;
            const float v1 = ((float)(b >> 4)  + off) * sc;
            dst[2 * i]     = mg_f2bf(v0);
            dst[2 * i + 1] = mg_f2bf(v1);
        }
        return;
    }

    float sum2 = 0.0f;
    for (int i = tid; i < D2; i += 256) {
        const uint b = (uint)wrow[i];
        const int g = i >> 7;
        const float sc  = (float)srow[g];
        const float off = (float)orow[g];
        const float v0 = ((float)(b & 15u) + off) * sc;
        const float v1 = ((float)(b >> 4)  + off) * sc;
        sum2 = fma(v0, v0, sum2);
        sum2 = fma(v1, v1, sum2);
    }

    local float sg_red[16];
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_red[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int i = tid; i < D2; i += 256) {
        const uint b = (uint)wrow[i];
        const int g = i >> 7;
        const float sc  = (float)srow[g] * inv;
        const float off = (float)orow[g];
        const float v0 = ((float)(b & 15u) + off) * sc;
        const float v1 = ((float)(b >> 4)  + off) * sc;
        dst[2 * i]     = mg_f2bf(v0);
        dst[2 * i + 1] = mg_f2bf(v1);
    }
}

// 2. BF16 embedding lookup + optional weightless RMSNorm -> BF16.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_bf16_embed_bf16(
    const global ushort* restrict W,
    const global int*    restrict ids,
    global ushort*       restrict out,
    const int M, const int D, const int apply_norm, const float eps
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid = (int)get_local_id(0);
    const int id = ids[m];
    global ushort* dst = out + (size_t)m * (size_t)D;

    if (id < 0) {
        for (int d = tid; d < D; d += 256) dst[d] = (ushort)0;
        return;
    }

    const global ushort* wrow = W + (size_t)id * (size_t)D;
    const int n4 = D >> 2;
    const global uint2* wv = (const global uint2*)wrow;
    global uint2* dv = (global uint2*)dst;

    if (!apply_norm) {
        for (int i = tid; i < n4; i += 256) dv[i] = wv[i];
        for (int d = (n4 << 2) + tid; d < D; d += 256) dst[d] = wrow[d];
        return;
    }

    float sum2 = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        const ushort4 v = as_ushort4(wv[i]);
        const float f0 = mg_bf2f(v.s0), f1 = mg_bf2f(v.s1), f2 = mg_bf2f(v.s2), f3 = mg_bf2f(v.s3);
        sum2 = fma(f0, f0, fma(f1, f1, fma(f2, f2, fma(f3, f3, sum2))));
    }
    for (int d = (n4 << 2) + tid; d < D; d += 256) {
        const float f0 = mg_bf2f(wrow[d]);
        sum2 = fma(f0, f0, sum2);
    }

    local float sg_red[16];
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_red[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int i = tid; i < n4; i += 256) {
        const ushort4 v = as_ushort4(wv[i]);
        dv[i] = as_uint2((ushort4)(
            mg_f2bf(mg_bf2f(v.s0) * inv), mg_f2bf(mg_bf2f(v.s1) * inv),
            mg_f2bf(mg_bf2f(v.s2) * inv), mg_f2bf(mg_bf2f(v.s3) * inv)
        ));
    }
    for (int d = (n4 << 2) + tid; d < D; d += 256) {
        dst[d] = mg_f2bf(mg_bf2f(wrow[d]) * inv);
    }
}

// ============================================================================================================
// 3-5. Centered / Standard RMSNorm + Fused Sandwich Post-Norm / Residual Add / Pre-Norm
// ============================================================================================================

// 3. Centered (1+w) or standard (w) RMSNorm [M, D] BF16 -> BF16.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_centered_rmsnorm_bf16(
    const global ushort* restrict x,
    const global ushort* restrict w,
    global ushort*       restrict out,
    const int M, const int D, const float eps, const int centered
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid = (int)get_local_id(0);
    const global ushort* xr = x + (size_t)m * (size_t)D;
    global ushort* yr = out + (size_t)m * (size_t)D;

    const int n4 = D >> 2;
    const global uint2* xv = (const global uint2*)xr;
    const global uint2* wv = (const global uint2*)w;
    global uint2* yv = (global uint2*)yr;

    float sum2 = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        const ushort4 v = as_ushort4(xv[i]);
        const float f0 = mg_bf2f(v.s0), f1 = mg_bf2f(v.s1), f2 = mg_bf2f(v.s2), f3 = mg_bf2f(v.s3);
        sum2 = fma(f0, f0, fma(f1, f1, fma(f2, f2, fma(f3, f3, sum2))));
    }
    for (int d = (n4 << 2) + tid; d < D; d += 256) {
        const float f0 = mg_bf2f(xr[d]);
        sum2 = fma(f0, f0, sum2);
    }

    local float sg_red[16];
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_red[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];
    const float bias = centered ? 1.0f : 0.0f;

    for (int i = tid; i < n4; i += 256) {
        const ushort4 u = as_ushort4(xv[i]);
        const ushort4 g = as_ushort4(wv[i]);
        yv[i] = as_uint2((ushort4)(
            mg_f2bf(mg_bf2f(u.s0) * inv * (bias + mg_bf2f(g.s0))),
            mg_f2bf(mg_bf2f(u.s1) * inv * (bias + mg_bf2f(g.s1))),
            mg_f2bf(mg_bf2f(u.s2) * inv * (bias + mg_bf2f(g.s2))),
            mg_f2bf(mg_bf2f(u.s3) * inv * (bias + mg_bf2f(g.s3)))
        ));
    }
    for (int d = (n4 << 2) + tid; d < D; d += 256) {
        yr[d] = mg_f2bf(mg_bf2f(xr[d]) * inv * (bias + mg_bf2f(w[d])));
    }
}

// 4. Vectorized (uint4 = 8 BF16/lane) fused sandwich residual:
//      r = residual + centered_rmsnorm(sub_out, post_w, post_eps)
//      residual = r
//      norm_out = centered_rmsnorm(r, pre_w, pre_eps)
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_post_norm_add_pre_norm_bf16(
    global ushort*       restrict residual,
    const global ushort* restrict sub_out,
    const global ushort* restrict post_w,
    const global ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    const int M, const int D, const float post_eps, const float pre_eps
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid = (int)get_local_id(0);
    global ushort*       rr = residual + (size_t)m * (size_t)D;
    const global ushort* sr = sub_out  + (size_t)m * (size_t)D;
    global ushort*       nr = norm_out + (size_t)m * (size_t)D;

    const int n8 = D >> 3;
    const bool use_slm = ((D & 7) == 0) && (n8 <= 1024);
    global uint4*       rv  = (global uint4*)rr;
    const global uint4* sv  = (const global uint4*)sr;
    const global uint4* pwv = (const global uint4*)post_w;
    const global uint4* prw = (const global uint4*)pre_w;
    global uint4*       nv  = (global uint4*)nr;

    local uint4 slm_u[1024]; // 16 KiB SLM: caches sub_out then residual for D <= 8192 (eliminates 2 full VRAM reads!)

    // Pass 1: RMS of sub_out (uint4 = 8 BF16/lane = 256B/SG coalesced!)
    float sum2_s = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const uint4 raw = sv[i];
        if (use_slm) slm_u[i] = raw;
        const float8 v = mg_unpack_bf16_8(raw);
        sum2_s = fma(v.s0, v.s0, fma(v.s1, v.s1, fma(v.s2, v.s2, fma(v.s3, v.s3, sum2_s))));
        sum2_s = fma(v.s4, v.s4, fma(v.s5, v.s5, fma(v.s6, v.s6, fma(v.s7, v.s7, sum2_s))));
    }
    for (int d = (n8 << 3) + tid; d < D; d += 256) {
        const float f0 = mg_bf2f(sr[d]);
        sum2_s = fma(f0, f0, sum2_s);
    }

    local float sg_red[16];
    // One slot per reduction result: the next pass writes its partial sums to sg_red[] while slower
    // sub-groups may still be reading the previous result, so a result must not live in sg_red[0].
    local float sg_res[2];
    float sgs = sub_group_reduce_add(sum2_s);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_res[0] = rsqrt(tot / (float)D + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    // Pass 2: r = residual + centered_rmsnorm(sub_out), write residual, accumulate RMS of r
    float sum2_r = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const float8 u   = mg_unpack_bf16_8(use_slm ? slm_u[i] : sv[i]);
        const float8 pw  = mg_unpack_bf16_8(pwv[i]);
        const float8 rv0 = mg_unpack_bf16_8(rv[i]);
        const float8 r = (float8)(
            mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
            mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
            mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
            mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
            mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
            mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
            mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
            mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
        );
        const uint4 rp = mg_pack_bf16_8(r);
        rv[i] = rp;
        if (use_slm) slm_u[i] = rp;
        sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
        sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
    }
    for (int d = (n8 << 3) + tid; d < D; d += 256) {
        const float r0 = mg_bfr(mg_bf2f(rr[d]) + mg_bfr(mg_bf2f(sr[d]) * inv_post * (1.0f + mg_bf2f(post_w[d]))));
        rr[d] = mg_f2bf(r0);
        sum2_r = fma(r0, r0, sum2_r);
    }

    sgs = sub_group_reduce_add(sum2_r);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_res[1] = rsqrt(tot / (float)D + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    // Pass 3: norm_out = centered_rmsnorm(residual, pre_w, pre_eps) (SLM-hot when D <= 8192!)
    for (int i = tid; i < n8; i += 256) {
        const float8 r  = mg_unpack_bf16_8(use_slm ? slm_u[i] : rv[i]);
        const float8 pw = mg_unpack_bf16_8(prw[i]);
        const float8 o  = r * inv_pre * ((float8)(1.0f) + pw);
        nv[i] = mg_pack_bf16_8(o);
    }
    for (int d = (n8 << 3) + tid; d < D; d += 256) {
        nr[d] = mg_f2bf(mg_bf2f(rr[d]) * inv_pre * (1.0f + mg_bf2f(pre_w[d])));
    }
}

// 4b. Wave-6 Fused Sandwich Norm + Dynamic Per-Token INT8 ActQuant (128-GRF, 0 B spill, 0-ULP bit-exact!).
//     Eliminates 103 mg_act_quant_i8 launches + 103 full GDDR6 reads of norm_out per step (L1-hot handoff).
//     Requires D % 256 == 0.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_post_norm_add_pre_norm_quant_i8_bf16(
    global ushort*       restrict residual,
    const global ushort* restrict sub_out,
    const global ushort* restrict post_w,
    const global ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    global char*         restrict x_i8,
    global half*         restrict x_sc,
    global float*        restrict x_gsum_T,
    const int M, const int D, const float post_eps, const float pre_eps
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid  = (int)get_local_id(0);
    const int sg   = tid >> 4;
    const int lane = tid & 15;
    global ushort*       rr = residual + (size_t)m * (size_t)D;
    const global ushort* sr = sub_out  + (size_t)m * (size_t)D;
    global ushort*       nr = norm_out + (size_t)m * (size_t)D;
    global char*         dr = x_i8     + (size_t)m * (size_t)D;

    const int n8 = D >> 3;
    const int G  = D >> 8;
    global uint4*       rv  = (global uint4*)rr;
    const global uint4* sv  = (const global uint4*)sr;
    const global uint4* pwv = (const global uint4*)post_w;
    const global uint4* prw = (const global uint4*)pre_w;
    global uint4*       nv  = (global uint4*)nr;

    // Pass 1: RMS of sub_out
    float sum2_s = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const float8 v = mg_unpack_bf16_8(sv[i]);
        sum2_s = fma(v.s0, v.s0, fma(v.s1, v.s1, fma(v.s2, v.s2, fma(v.s3, v.s3, sum2_s))));
        sum2_s = fma(v.s4, v.s4, fma(v.s5, v.s5, fma(v.s6, v.s6, fma(v.s7, v.s7, sum2_s))));
    }

    local float sg_red[16];
    // One slot per reduction result: the next pass writes its partial sums to sg_red[] while slower
    // sub-groups may still be reading the previous result, so a result must not live in sg_red[0].
    local float sg_res[3];
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_res[0] = rsqrt(tot / (float)D + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    // Pass 2: r = residual + centered_rmsnorm(sub_out), write residual, accumulate RMS of r
    float sum2_r = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const float8 u   = mg_unpack_bf16_8(sv[i]);
        const float8 pw  = mg_unpack_bf16_8(pwv[i]);
        const float8 rv0 = mg_unpack_bf16_8(rv[i]);
        const float8 r = (float8)(
            mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
            mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
            mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
            mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
            mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
            mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
            mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
            mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
        );
        rv[i] = mg_pack_bf16_8(r);
        sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
        sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
    }

    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_res[1] = rsqrt(tot / (float)D + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    // Pass 3: compute BF16 norm_out + track exact per-token amax in one sweep
    float lmax = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const float8 r  = mg_unpack_bf16_8(rv[i]);
        const float8 pw = mg_unpack_bf16_8(prw[i]);
        const float8 o  = r * inv_pre * ((float8)(1.0f) + pw);
        const uint4 pk  = mg_pack_bf16_8(o);
        nv[i] = pk;
        const float8 a  = mg_unpack_bf16_8(pk);
        const float m0  = fmax(fmax(fabs(a.s0), fabs(a.s1)), fmax(fabs(a.s2), fabs(a.s3)));
        const float m1  = fmax(fmax(fabs(a.s4), fabs(a.s5)), fmax(fabs(a.s6), fabs(a.s7)));
        lmax = fmax(lmax, fmax(m0, m1));
    }

    const float sm = sub_group_reduce_max(lmax);
    if (lane == 0) sg_red[sg] = sm;
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    if (tid < 16) {
        const float amax = sub_group_reduce_max(sg_red[tid]);
        if (tid == 0) {
            const half sc_h = (half)fmax(amax * (1.0f / 127.0f), 0x1p-24f);
            x_sc[m] = sc_h;
            sg_res[2] = (float)sc_h;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sc_f   = sg_res[2];
    const float inv_sc = 1.0f / sc_f;

    // Pass 4: L1-hot per-256-group symmetric INT8 quantization + transposed x_gsum_T[G, M]
    for (int g = sg; g < G; g += 16) {
        const size_t k_off = ((size_t)g << 8) + ((size_t)lane << 4);
        const global uint4* xp = (const global uint4*)(nr + k_off);
        int lsum = 0;
        uint4 qpk;
        {
            const float8 a0 = mg_unpack_bf16_8(xp[0]);
            qpk.x = mg_quant4_pack(a0.s0, a0.s1, a0.s2, a0.s3, inv_sc, &lsum);
            qpk.y = mg_quant4_pack(a0.s4, a0.s5, a0.s6, a0.s7, inv_sc, &lsum);
        }
        {
            const float8 a1 = mg_unpack_bf16_8(xp[1]);
            qpk.z = mg_quant4_pack(a1.s0, a1.s1, a1.s2, a1.s3, inv_sc, &lsum);
            qpk.w = mg_quant4_pack(a1.s4, a1.s5, a1.s6, a1.s7, inv_sc, &lsum);
        }
        *(global uint4*)(dr + k_off) = qpk;
        const int gsum = sub_group_reduce_add(lsum);
        if (lane == 0) x_gsum_T[(size_t)g * (size_t)M + (size_t)m] = (float)gsum * sc_f;
    }
}

// 5. Final-layer residual finish: residual += centered_rmsnorm(sub_out, post_w, post_eps).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_post_norm_add_bf16(
    global ushort*       restrict residual,
    const global ushort* restrict sub_out,
    const global ushort* restrict post_w,
    const int M, const int D, const float post_eps
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid = (int)get_local_id(0);
    global ushort*       rr = residual + (size_t)m * (size_t)D;
    const global ushort* sr = sub_out  + (size_t)m * (size_t)D;

    const int n4 = D >> 2;
    global uint2*       rv  = (global uint2*)rr;
    const global uint2* sv  = (const global uint2*)sr;
    const global uint2* pwv = (const global uint2*)post_w;

    float sum2 = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        const ushort4 v = as_ushort4(sv[i]);
        const float f0 = mg_bf2f(v.s0), f1 = mg_bf2f(v.s1), f2 = mg_bf2f(v.s2), f3 = mg_bf2f(v.s3);
        sum2 = fma(f0, f0, fma(f1, f1, fma(f2, f2, fma(f3, f3, sum2))));
    }
    for (int d = (n4 << 2) + tid; d < D; d += 256) {
        const float f0 = mg_bf2f(sr[d]);
        sum2 = fma(f0, f0, sum2);
    }

    local float sg_red[16];
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_red[0] = rsqrt(tot / (float)D + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int i = tid; i < n4; i += 256) {
        const ushort4 u  = as_ushort4(sv[i]);
        const ushort4 pw = as_ushort4(pwv[i]);
        const ushort4 r  = as_ushort4(rv[i]);
        rv[i] = as_uint2((ushort4)(
            mg_f2bf(mg_bf2f(r.s0) + mg_bfr(mg_bf2f(u.s0) * inv * (1.0f + mg_bf2f(pw.s0)))),
            mg_f2bf(mg_bf2f(r.s1) + mg_bfr(mg_bf2f(u.s1) * inv * (1.0f + mg_bf2f(pw.s1)))),
            mg_f2bf(mg_bf2f(r.s2) + mg_bfr(mg_bf2f(u.s2) * inv * (1.0f + mg_bf2f(pw.s2)))),
            mg_f2bf(mg_bf2f(r.s3) + mg_bfr(mg_bf2f(u.s3) * inv * (1.0f + mg_bf2f(pw.s3))))
        ));
    }
    for (int d = (n4 << 2) + tid; d < D; d += 256) {
        rr[d] = mg_f2bf(mg_bf2f(rr[d]) + mg_bfr(mg_bf2f(sr[d]) * inv * (1.0f + mg_bf2f(post_w[d]))));
    }
}

// ============================================================================================================
// 6-8. High-MBU 128-GRF fractional_q4 (gs=256) Decode/Verify GEMV + Fused Gate/Up SiLU
//   Exact Xe2 alignment: 16 lanes x uint2 (8B = 16 nibbles) = 256 weights = EXACTLY 1 gs=256 group!
//   16 groups of Wsc/Woff preloaded in one coalesced SG load & broadcast via sub_group_broadcast.
//   Algebraic identity: sum(x * (q + off) * sc) = (dot(x, q) + off * sum(x)) * sc.
//   Identical per-group FP32 order for M=1 and M>1 -> 100% M-invariant (ndiff = 0)!
// ============================================================================================================

// 6. fractional_q4 (gs=256) GEMV -> BF16 (1 row/SG, 8 rows/WG; transposed Wsc_T/Woff_T [G, N]).
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_gemv_bf16(
    const global ushort* restrict x,
    const global uchar*  restrict Wp,
    const global half*   restrict Wsc_T,
    const global half*   restrict Woff_T,
    global ushort*       restrict y,
    const int M, const int K, const int N
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    const int G  = K >> 8;
    const int K2 = K >> 1;
    const global uchar* wrow = Wp + (size_t)n * (size_t)K2;

    if (M == 1) {
        float acc = 0.0f;
        for (int g = 0; g < G; ++g) {
            const size_t gn = (size_t)g * (size_t)N + (size_t)n;
            const float sc  = (float)Wsc_T[gn];
            const float off = (float)Woff_T[gn];
            const uint2 wv = *(const global uint2*)(wrow + ((size_t)g << 7) + ((size_t)lane << 3));
            const global uint4* xp = (const global uint4*)(x + ((size_t)g << 8) + ((size_t)lane << 4));
            const float8 x0 = mg_unpack_bf16_8(xp[0]);
            const float8 x1 = mg_unpack_bf16_8(xp[1]);
            const float dq = mg_dot_f8_q4u32(x0, wv.x) + mg_dot_f8_q4u32(x1, wv.y);
            const float sx = mg_sum_f8(x0) + mg_sum_f8(x1);
            acc = fma(fma(off, sx, dq), sc, acc);
        }
        const float tot = sub_group_reduce_add(acc);
        if (lane == 0) y[n] = mg_f2bf(tot);
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int rem = min(4, M - m0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const global ushort* x_r0 = x + (size_t)m0 * (size_t)K;
        const global ushort* x_r1 = (rem > 1) ? (x_r0 + (size_t)K) : x_r0;
        const global ushort* x_r2 = (rem > 2) ? (x_r0 + (size_t)2 * (size_t)K) : x_r0;
        const global ushort* x_r3 = (rem > 3) ? (x_r0 + (size_t)3 * (size_t)K) : x_r0;

        for (int g = 0; g < G; ++g) {
            const size_t gn = (size_t)g * (size_t)N + (size_t)n;
            const float sc  = (float)Wsc_T[gn];
            const float off = (float)Woff_T[gn];
            const uint2 wv = *(const global uint2*)(wrow + ((size_t)g << 7) + ((size_t)lane << 3));
            const size_t xoff = ((size_t)g << 8) + ((size_t)lane << 4);
            {
                const global uint4* xp = (const global uint4*)(x_r0 + xoff);
                const float8 a0 = mg_unpack_bf16_8(xp[0]);
                const float8 a1 = mg_unpack_bf16_8(xp[1]);
                acc0 = fma(fma(off, mg_sum_f8(a0) + mg_sum_f8(a1),
                               mg_dot_f8_q4u32(a0, wv.x) + mg_dot_f8_q4u32(a1, wv.y)), sc, acc0);
            }
            if (rem > 1) {
                const global uint4* xp = (const global uint4*)(x_r1 + xoff);
                const float8 a0 = mg_unpack_bf16_8(xp[0]);
                const float8 a1 = mg_unpack_bf16_8(xp[1]);
                acc1 = fma(fma(off, mg_sum_f8(a0) + mg_sum_f8(a1),
                               mg_dot_f8_q4u32(a0, wv.x) + mg_dot_f8_q4u32(a1, wv.y)), sc, acc1);
            }
            if (rem > 2) {
                const global uint4* xp = (const global uint4*)(x_r2 + xoff);
                const float8 a0 = mg_unpack_bf16_8(xp[0]);
                const float8 a1 = mg_unpack_bf16_8(xp[1]);
                acc2 = fma(fma(off, mg_sum_f8(a0) + mg_sum_f8(a1),
                               mg_dot_f8_q4u32(a0, wv.x) + mg_dot_f8_q4u32(a1, wv.y)), sc, acc2);
            }
            if (rem > 3) {
                const global uint4* xp = (const global uint4*)(x_r3 + xoff);
                const float8 a0 = mg_unpack_bf16_8(xp[0]);
                const float8 a1 = mg_unpack_bf16_8(xp[1]);
                acc3 = fma(fma(off, mg_sum_f8(a0) + mg_sum_f8(a1),
                               mg_dot_f8_q4u32(a0, wv.x) + mg_dot_f8_q4u32(a1, wv.y)), sc, acc3);
            }
        }
        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = (rem > 1) ? sub_group_reduce_add(acc1) : 0.0f;
        const float t2 = (rem > 2) ? sub_group_reduce_add(acc2) : 0.0f;
        const float t3 = (rem > 3) ? sub_group_reduce_add(acc3) : 0.0f;
        if (lane == 0) {
            y[(size_t)(m0 + 0) * (size_t)N + (size_t)n] = mg_f2bf(t0);
            if (rem > 1) y[(size_t)(m0 + 1) * (size_t)N + (size_t)n] = mg_f2bf(t1);
            if (rem > 2) y[(size_t)(m0 + 2) * (size_t)N + (size_t)n] = mg_f2bf(t2);
            if (rem > 3) y[(size_t)(m0 + 3) * (size_t)N + (size_t)n] = mg_f2bf(t3);
        }
    }
}

// 7. Ultra-high-MBU 128-GRF fractional_q4 (gs=256) LM-Head GEMV -> FP32 with fused out_mult & softcap.
//    2 rows/SG (16 rows/WG), transposed Wsc_T/Woff_T [G, N].
// Grid: (ceil(N / 16), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_gemv_f32(
    const global ushort* restrict x,
    const global uchar*  restrict Wp,
    const global half*   restrict Wsc_T,
    const global half*   restrict Woff_T,
    global float*        restrict y,
    const int M, const int K, const int N,
    const float out_mult, const float softcap
) {
    const int n0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N) return;
    const int has1 = (n0 + 1 < N);
    const int n1 = has1 ? (n0 + 1) : n0;

    const int G  = K >> 8;
    const int K2 = K >> 1;

    if (M == 1) {
        const global uchar* wrow0 = Wp + (size_t)n0 * (size_t)K2;
        const global uchar* wrow1 = Wp + (size_t)n1 * (size_t)K2;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int g = 0; g < G; ++g) {
            const size_t woff = ((size_t)g << 7) + ((size_t)lane << 3);
            const uint2 wv0 = *(const global uint2*)(wrow0 + woff);
            const uint2 wv1 = *(const global uint2*)(wrow1 + woff);
            const global uint4* xp = (const global uint4*)(x + ((size_t)g << 8) + ((size_t)lane << 4));
            const float8 x0 = mg_unpack_bf16_8(xp[0]);
            const float8 x1 = mg_unpack_bf16_8(xp[1]);
            const float sx = mg_sum_f8(x0) + mg_sum_f8(x1);
            const size_t goff = (size_t)g * (size_t)N;
            {
                const float sc  = (float)Wsc_T[goff + (size_t)n0];
                const float off = (float)Woff_T[goff + (size_t)n0];
                const float dq  = mg_dot_f8_q4u32(x0, wv0.x) + mg_dot_f8_q4u32(x1, wv0.y);
                acc0 = fma(fma(off, sx, dq), sc, acc0);
            }
            {
                const float sc  = (float)Wsc_T[goff + (size_t)n1];
                const float off = (float)Woff_T[goff + (size_t)n1];
                const float dq  = mg_dot_f8_q4u32(x0, wv1.x) + mg_dot_f8_q4u32(x1, wv1.y);
                acc1 = fma(fma(off, sx, dq), sc, acc1);
            }
        }
        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = sub_group_reduce_add(acc1);
        if (lane == 0) {
            y[n0] = mg_softcap(t0, out_mult, softcap);
            if (has1) y[n1] = mg_softcap(t1, out_mult, softcap);
        }
        return;
    }

    for (int ri = 0; ri < 2; ++ri) {
        if (ri == 1 && !has1) break;
        const int n = n0 + ri;
        const global uchar* wrow = Wp + (size_t)n * (size_t)K2;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int rem = min(4, M - m0);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const global ushort* x_r0 = x + (size_t)m0 * (size_t)K;
            const global ushort* x_r1 = (rem > 1) ? (x_r0 + (size_t)K) : x_r0;
            const global ushort* x_r2 = (rem > 2) ? (x_r0 + (size_t)2 * (size_t)K) : x_r0;
            const global ushort* x_r3 = (rem > 3) ? (x_r0 + (size_t)3 * (size_t)K) : x_r0;
            for (int g = 0; g < G; ++g) {
                const size_t gn = (size_t)g * (size_t)N + (size_t)n;
                const float sc  = (float)Wsc_T[gn];
                const float off = (float)Woff_T[gn];
                const uint2 wv = *(const global uint2*)(wrow + ((size_t)g << 7) + ((size_t)lane << 3));
                const size_t xoff = ((size_t)g << 8) + ((size_t)lane << 4);
                {
                    const global uint4* xp = (const global uint4*)(x_r0 + xoff);
                    const float8 a0 = mg_unpack_bf16_8(xp[0]), a1 = mg_unpack_bf16_8(xp[1]);
                    acc0 = fma(fma(off, mg_sum_f8(a0) + mg_sum_f8(a1),
                                   mg_dot_f8_q4u32(a0, wv.x) + mg_dot_f8_q4u32(a1, wv.y)), sc, acc0);
                }
                if (rem > 1) {
                    const global uint4* xp = (const global uint4*)(x_r1 + xoff);
                    const float8 a0 = mg_unpack_bf16_8(xp[0]), a1 = mg_unpack_bf16_8(xp[1]);
                    acc1 = fma(fma(off, mg_sum_f8(a0) + mg_sum_f8(a1),
                                   mg_dot_f8_q4u32(a0, wv.x) + mg_dot_f8_q4u32(a1, wv.y)), sc, acc1);
                }
                if (rem > 2) {
                    const global uint4* xp = (const global uint4*)(x_r2 + xoff);
                    const float8 a0 = mg_unpack_bf16_8(xp[0]), a1 = mg_unpack_bf16_8(xp[1]);
                    acc2 = fma(fma(off, mg_sum_f8(a0) + mg_sum_f8(a1),
                                   mg_dot_f8_q4u32(a0, wv.x) + mg_dot_f8_q4u32(a1, wv.y)), sc, acc2);
                }
                if (rem > 3) {
                    const global uint4* xp = (const global uint4*)(x_r3 + xoff);
                    const float8 a0 = mg_unpack_bf16_8(xp[0]), a1 = mg_unpack_bf16_8(xp[1]);
                    acc3 = fma(fma(off, mg_sum_f8(a0) + mg_sum_f8(a1),
                                   mg_dot_f8_q4u32(a0, wv.x) + mg_dot_f8_q4u32(a1, wv.y)), sc, acc3);
                }
            }
            const float t0 = sub_group_reduce_add(acc0);
            const float t1 = (rem > 1) ? sub_group_reduce_add(acc1) : 0.0f;
            const float t2 = (rem > 2) ? sub_group_reduce_add(acc2) : 0.0f;
            const float t3 = (rem > 3) ? sub_group_reduce_add(acc3) : 0.0f;
            if (lane == 0) {
                y[(size_t)(m0 + 0) * (size_t)N + (size_t)n] = mg_softcap(t0, out_mult, softcap);
                if (rem > 1) y[(size_t)(m0 + 1) * (size_t)N + (size_t)n] = mg_softcap(t1, out_mult, softcap);
                if (rem > 2) y[(size_t)(m0 + 2) * (size_t)N + (size_t)n] = mg_softcap(t2, out_mult, softcap);
                if (rem > 3) y[(size_t)(m0 + 3) * (size_t)N + (size_t)n] = mg_softcap(t3, out_mult, softcap);
            }
        }
    }
}

// ============================================================================================================
// 9-10. Elementwise Activations & Attention Sigmoid Gate
// ============================================================================================================

// 9. Vectorized (uint4 = 8 BF16/thread) elementwise silu(gate) * up -> BF16.
// Grid: (ceil(n / 2048), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_silu_mul_bf16(
    const global ushort* restrict gate,
    const global ushort* restrict up,
    global ushort*       restrict out,
    const int n
) {
    const int i0 = (int)get_global_id(0) * 8;
    if (i0 + 8 <= n) {
        const float8 g = mg_unpack_bf16_8(*(const global uint4*)(gate + i0));
        const float8 u = mg_unpack_bf16_8(*(const global uint4*)(up   + i0));
        const float8 r = (float8)(
            mg_silu(g.s0) * u.s0, mg_silu(g.s1) * u.s1,
            mg_silu(g.s2) * u.s2, mg_silu(g.s3) * u.s3,
            mg_silu(g.s4) * u.s4, mg_silu(g.s5) * u.s5,
            mg_silu(g.s6) * u.s6, mg_silu(g.s7) * u.s7
        );
        *(global uint4*)(out + i0) = mg_pack_bf16_8(r);
    } else {
        for (int j = 0; j < 8 && i0 + j < n; ++j) {
            const int idx = i0 + j;
            out[idx] = mg_f2bf(mg_silu(mg_bf2f(gate[idx])) * mg_bf2f(up[idx]));
        }
    }
}

// 9b. Wave-6 Split-Row SwiGLU consumer for fused [mlp_gate | mlp_up] -> BF16 (128-GRF, uint4-vectorized).
//     Reads gu[m, 0..inter-1] (gate) and gu[m, inter..2*inter-1] (up), writes out[m, 0..inter-1].
// Grid: (ceil(inter / 2048), M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_silu_mul_split_bf16(
    const global ushort* restrict gu,
    global ushort*       restrict out,
    const int M, const int inter
) {
    const int i0 = (int)get_global_id(0) * 8;
    const int m  = (int)get_group_id(1);
    if (m >= M || i0 >= inter) return;
    const global ushort* gate = gu + (size_t)m * (size_t)(2 * inter);
    const global ushort* up   = gate + (size_t)inter;
    global ushort*       dst  = out + (size_t)m * (size_t)inter;
    if ((inter & 7) == 0 && i0 + 8 <= inter) {
        const float8 g = mg_unpack_bf16_8(*(const global uint4*)(gate + i0));
        const float8 u = mg_unpack_bf16_8(*(const global uint4*)(up   + i0));
        const float8 r = (float8)(
            mg_silu(g.s0) * u.s0, mg_silu(g.s1) * u.s1,
            mg_silu(g.s2) * u.s2, mg_silu(g.s3) * u.s3,
            mg_silu(g.s4) * u.s4, mg_silu(g.s5) * u.s5,
            mg_silu(g.s6) * u.s6, mg_silu(g.s7) * u.s7
        );
        *(global uint4*)(dst + i0) = mg_pack_bf16_8(r);
    } else {
        for (int j = 0; j < 8 && i0 + j < inter; ++j) {
            const int idx = i0 + j;
            dst[idx] = mg_f2bf(mg_silu(mg_bf2f(gate[idx])) * mg_bf2f(up[idx]));
        }
    }
}

// 9c. Wave-6 Fused Split-Row SwiGLU + Dynamic Per-Token INT8 ActQuant (128-GRF, 0 B spill, 0-ULP bit-exact!).
//     Eliminates d_mlp_act global write/read + 52 act_quant launches/step; rounds silu(gate)*up to BF16
//     before amax/quant so output is 0-ULP identical to unfused mg_silu_mul_bf16 + mg_act_quant_i8.
//     Requires inter % 256 == 0.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_silu_mul_split_quant_i8_bf16(
    const global ushort* restrict gu,
    global char*         restrict x_i8,
    global half*         restrict x_sc,
    global float*        restrict x_gsum_T,
    const int M, const int inter
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid  = (int)get_local_id(0);
    const int sg   = tid >> 4;
    const int lane = tid & 15;
    const int n8   = inter >> 3;
    const int G    = inter >> 8;

    const global ushort* gate_r = gu + (size_t)m * (size_t)(2 * inter);
    const global ushort* up_r   = gate_r + (size_t)inter;
    global char*         dr     = x_i8 + (size_t)m * (size_t)inter;

    const global uint4* gv = (const global uint4*)gate_r;
    const global uint4* uv = (const global uint4*)up_r;

    // Pass 1: per-token amax of exact BF16-rounded silu(gate) * up
    float lmax = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const float8 a = mg_silu_mul_bfr8(gv[i], uv[i]);
        const float m0 = fmax(fmax(fabs(a.s0), fabs(a.s1)), fmax(fabs(a.s2), fabs(a.s3)));
        const float m1 = fmax(fmax(fabs(a.s4), fabs(a.s5)), fmax(fabs(a.s6), fabs(a.s7)));
        lmax = fmax(lmax, fmax(m0, m1));
    }

    local float sg_max[16];
    const float sm = sub_group_reduce_max(lmax);
    if (lane == 0) sg_max[sg] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float amax = sub_group_reduce_max(sg_max[tid]);
        if (tid == 0) {
            const half sc_h = (half)fmax(amax * (1.0f / 127.0f), 0x1p-24f);
            x_sc[m] = sc_h;
            sg_max[0] = (float)sc_h;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sc_f   = sg_max[0];
    const float inv_sc = 1.0f / sc_f;

    // Pass 2: per-256-group symmetric INT8 quant + transposed x_gsum_T[G, M]
    for (int g = sg; g < G; g += 16) {
        const size_t k_off = ((size_t)g << 8) + ((size_t)lane << 4);
        const global uint4* gp = (const global uint4*)(gate_r + k_off);
        const global uint4* up = (const global uint4*)(up_r   + k_off);
        int lsum = 0;
        uint4 qpk;
        {
            const float8 a0 = mg_silu_mul_bfr8(gp[0], up[0]);
            qpk.x = mg_quant4_pack(a0.s0, a0.s1, a0.s2, a0.s3, inv_sc, &lsum);
            qpk.y = mg_quant4_pack(a0.s4, a0.s5, a0.s6, a0.s7, inv_sc, &lsum);
        }
        {
            const float8 a1 = mg_silu_mul_bfr8(gp[1], up[1]);
            qpk.z = mg_quant4_pack(a1.s0, a1.s1, a1.s2, a1.s3, inv_sc, &lsum);
            qpk.w = mg_quant4_pack(a1.s4, a1.s5, a1.s6, a1.s7, inv_sc, &lsum);
        }
        *(global uint4*)(dr + k_off) = qpk;
        const int gsum = sub_group_reduce_add(lsum);
        if (lane == 0) x_gsum_T[(size_t)g * (size_t)M + (size_t)m] = (float)gsum * sc_f;
    }
}

// 9d. SLM-cached variant of 9c for small M (verify): BF16 silu*up kept in 40 KiB SLM between amax and quant passes
//     (one global read + one silu evaluation per element instead of two). Bit-identical output. Requires inter <= 20480.
// (9c) Wave-6 Fused Split-Row SwiGLU + Dynamic Per-Token INT8 ActQuant (128-GRF, 0 B spill, 0-ULP bit-exact!).
//     Eliminates d_mlp_act global write/read + 52 act_quant launches/step; rounds silu(gate)*up to BF16
//     before amax/quant so output is 0-ULP identical to unfused mg_silu_mul_bf16 + mg_act_quant_i8.
//     Requires inter % 256 == 0.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_silu_mul_split_quant_i8_slm_bf16(
    const global ushort* restrict gu,
    global char*         restrict x_i8,
    global half*         restrict x_sc,
    global float*        restrict x_gsum_T,
    const int M, const int inter
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid  = (int)get_local_id(0);
    const int sg   = tid >> 4;
    const int lane = tid & 15;
    const int n8   = inter >> 3;
    const int G    = inter >> 8;

    const global ushort* gate_r = gu + (size_t)m * (size_t)(2 * inter);
    const global ushort* up_r   = gate_r + (size_t)inter;
    global char*         dr     = x_i8 + (size_t)m * (size_t)inter;

    local uint4 sm_act[2560];
    const global uint4* gv = (const global uint4*)gate_r;
    const global uint4* uv = (const global uint4*)up_r;

    // Pass 1: per-token amax of exact BF16-rounded silu(gate) * up
    float lmax = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const float8 a = mg_silu_mul_bfr8(gv[i], uv[i]);
        sm_act[i] = mg_pack_bf16_8(a);
        const float m0 = fmax(fmax(fabs(a.s0), fabs(a.s1)), fmax(fabs(a.s2), fabs(a.s3)));
        const float m1 = fmax(fmax(fabs(a.s4), fabs(a.s5)), fmax(fabs(a.s6), fabs(a.s7)));
        lmax = fmax(lmax, fmax(m0, m1));
    }

    local float sg_max[16];
    const float sm = sub_group_reduce_max(lmax);
    if (lane == 0) sg_max[sg] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float amax = sub_group_reduce_max(sg_max[tid]);
        if (tid == 0) {
            const half sc_h = (half)fmax(amax * (1.0f / 127.0f), 0x1p-24f);
            x_sc[m] = sc_h;
            sg_max[0] = (float)sc_h;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sc_f   = sg_max[0];
    const float inv_sc = 1.0f / sc_f;

    // Pass 2: per-256-group symmetric INT8 quant + transposed x_gsum_T[G, M]
    for (int g = sg; g < G; g += 16) {
        const size_t k_off = ((size_t)g << 8) + ((size_t)lane << 4);
        const int sidx = (int)(k_off >> 3);
        int lsum = 0;
        uint4 qpk;
        {
            const float8 a0 = mg_unpack_bf16_8(sm_act[sidx]);
            qpk.x = mg_quant4_pack(a0.s0, a0.s1, a0.s2, a0.s3, inv_sc, &lsum);
            qpk.y = mg_quant4_pack(a0.s4, a0.s5, a0.s6, a0.s7, inv_sc, &lsum);
        }
        {
            const float8 a1 = mg_unpack_bf16_8(sm_act[sidx + 1]);
            qpk.z = mg_quant4_pack(a1.s0, a1.s1, a1.s2, a1.s3, inv_sc, &lsum);
            qpk.w = mg_quant4_pack(a1.s4, a1.s5, a1.s6, a1.s7, inv_sc, &lsum);
        }
        *(global uint4*)(dr + k_off) = qpk;
        const int gsum = sub_group_reduce_add(lsum);
        if (lane == 0) x_gsum_T[(size_t)g * (size_t)M + (size_t)m] = (float)gsum * sc_f;
    }
}

// 10. Elementwise attn_out *= sigmoid(gate).
// Grid: (ceil(n / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_attn_sigmoid_gate_bf16(
    global ushort*       restrict attn_out,
    const global ushort* restrict gate,
    const int n
) {
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    const float a = mg_bf2f(attn_out[i]);
    const float g = mg_bf2f(gate[i]);
    attn_out[i] = mg_f2bf(a * mg_sigmoid(g));
}

// 10b. Zero-copy strided gate consumer (uint4 vectorized 8 BF16/thread when aligned):
//      attn_out[m, d] *= sigmoid(qkvg[m * qkvg_stride + gate_off + d]).
// Grid: (ceil(Q_dim / 2048), M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_attn_sigmoid_gate_strided_bf16(
    global ushort*       restrict attn_out,
    const global ushort* restrict qkvg,
    const int M, const int Q_dim,
    const int gate_off, const int qkvg_stride
) {
    const int d0 = (int)get_global_id(0) * 8;
    const int m  = (int)get_group_id(1);
    if (d0 >= Q_dim || m >= M) return;
    const size_t a_idx = (size_t)m * (size_t)Q_dim + (size_t)d0;
    const size_t g_idx = (size_t)m * (size_t)qkvg_stride + (size_t)gate_off + (size_t)d0;
    if (d0 + 8 <= Q_dim && ((Q_dim | gate_off | qkvg_stride) & 7) == 0) {
        const float8 av = mg_unpack_bf16_8(*(const global uint4*)(attn_out + a_idx));
        const float8 gv = mg_unpack_bf16_8(*(const global uint4*)(qkvg + g_idx));
        const float8 sv = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-gv));
        *(global uint4*)(attn_out + a_idx) = mg_pack_bf16_8(av * sv);
    } else {
        for (int i = 0; i < 8 && d0 + i < Q_dim; ++i) {
            const float a = mg_bf2f(attn_out[a_idx + (size_t)i]);
            const float g = mg_bf2f(qkvg[g_idx + (size_t)i]);
            attn_out[a_idx + (size_t)i] = mg_f2bf(a * mg_sigmoid(g));
        }
    }
}

// ============================================================================================================
// 11-12. Fused QK-Norm + Optional Half-Split RoPE + KV Cache Store (BF16 & QAT fractional_q4 gs=32)
// ============================================================================================================

// 11. Fused weightless QK-norm (Q * qk_scale, K) + optional half-split RoPE + BF16 KV store at (pos0+m)%ring_cap.
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_rope_kv_bf16(
    global ushort*       restrict Q,
    const global ushort* restrict K_in,
    const global ushort* restrict V_in,
    global ushort*       restrict K_cache,
    global ushort*       restrict V_cache,
    const int M, const int H_q, const int H_kv, const int D,
    const int pos0, const int ring_cap, const int use_rope,
    const float rope_theta, const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid    = (int)get_local_id(0);
    const int sg     = tid >> 4;
    const int lane   = tid & 15;
    const int half_d = D >> 1;
    const int pos    = pos0 + m;
    const float neg_log2_theta_over_d = use_rope ? (-2.0f * log2(rope_theta) / (float)D) : 0.0f;
    local float sg_red[4];

    if (h_idx < H_q) {
        global ushort* qr = Q + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(qr[i]);
            const float x1 = mg_bf2f(qr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(qr[i]) * inv;
            float x1 = mg_bf2f(qr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = native_exp2((float)i * neg_log2_theta_over_d);
                const float ang = (float)pos * inv_freq;
                float c;
                const float s = sincos(ang, &c);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            qr[i]          = mg_f2bf(x0);
            qr[i + half_d] = mg_f2bf(x1);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        const size_t src_off = ((size_t)m * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const size_t dst_off = ((size_t)slot * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const global ushort* kr = K_in + src_off;
        const global ushort* vr = V_in + src_off;
        global ushort* kd = K_cache + dst_off;
        global ushort* vd = V_cache + dst_off;

        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(kr[i]);
            const float x1 = mg_bf2f(kr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps);

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(kr[i]) * inv;
            float x1 = mg_bf2f(kr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = native_exp2((float)i * neg_log2_theta_over_d);
                const float ang = (float)pos * inv_freq;
                float c;
                const float s = sincos(ang, &c);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            kd[i]          = mg_f2bf(x0);
            kd[i + half_d] = mg_f2bf(x1);
            vd[i]          = vr[i];
            vd[i + half_d] = vr[i + half_d];
        }
    }
}

// 11b. Zero-copy strided QKVG consumer: reads Q at m*qkvg_stride + 0, K at + H_q*D, V at + (H_q+H_kv)*D;
//      writes normed+RoPE Q to q_out [M, H_q*D], normed+RoPE K to K_cache, V to V_cache.
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_rope_kv_qkvg_bf16(
    const global ushort* restrict qkvg,
    global ushort*       restrict q_out,
    global ushort*       restrict K_cache,
    global ushort*       restrict V_cache,
    const int M, const int H_q, const int H_kv, const int D,
    const int qkvg_stride,
    const int pos0, const int ring_cap, const int use_rope,
    const float rope_theta, const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid    = (int)get_local_id(0);
    const int sg     = tid >> 4;
    const int lane   = tid & 15;
    const int half_d = D >> 1;
    const int pos    = pos0 + m;
    const size_t row_base = (size_t)m * (size_t)qkvg_stride;
    local float sg_red[4];

    if (h_idx < H_q) {
        const global ushort* qr = qkvg  + row_base + (size_t)h_idx * (size_t)D;
        global ushort*       qd = q_out + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(qr[i]);
            const float x1 = mg_bf2f(qr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(qr[i]) * inv;
            float x1 = mg_bf2f(qr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                const float ang = (float)pos * inv_freq;
                const float c = cos(ang);
                const float s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            qd[i]          = mg_f2bf(x0);
            qd[i + half_d] = mg_f2bf(x1);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        const size_t dst_off = ((size_t)slot * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const global ushort* kr = qkvg + row_base + (size_t)(H_q + h_kv) * (size_t)D;
        const global ushort* vr = qkvg + row_base + (size_t)(H_q + H_kv + h_kv) * (size_t)D;
        global ushort* kd = K_cache + dst_off;
        global ushort* vd = V_cache + dst_off;

        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(kr[i]);
            const float x1 = mg_bf2f(kr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps);

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(kr[i]) * inv;
            float x1 = mg_bf2f(kr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                const float ang = (float)pos * inv_freq;
                const float c = cos(ang);
                const float s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            kd[i]          = mg_f2bf(x0);
            kd[i + half_d] = mg_f2bf(x1);
            vd[i]          = vr[i];
            vd[i + half_d] = vr[i + half_d];
        }
    }
}

// 12. Global NoPE QK-norm + exact QAT fractional_q4 (group_size=32) KV quantization & store.
//     4 SGs x 16 lanes x 2 elems = 128 dims -> each SG quantizes 1 exact gs=32 group with 0 barriers!
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_kv_q4_global(
    global ushort*       restrict Q,
    const global ushort* restrict K_in,
    const global ushort* restrict V_in,
    global uchar*        restrict K_q4,
    global half*         restrict K_sc,
    global half*         restrict K_off,
    global uchar*        restrict V_q4,
    global half*         restrict V_sc,
    global half*         restrict V_off,
    const int M, const int H_q, const int H_kv, const int D,
    const int pos0, const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid  = (int)get_local_id(0);
    const int sg   = tid >> 4;
    const int lane = tid & 15;
    const int D2   = D >> 1;
    const int D32  = D >> 5;
    local float sg_red[4];

    if (h_idx < H_q) {
        global ushort* qr = Q + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(qr[2 * i]);
            const float x1 = mg_bf2f(qr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < D2; i += 64) {
            qr[2 * i]     = mg_f2bf(mg_bf2f(qr[2 * i])     * inv);
            qr[2 * i + 1] = mg_f2bf(mg_bf2f(qr[2 * i + 1]) * inv);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int pos  = pos0 + m;
        const size_t src_off = ((size_t)m * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const size_t q4_base = ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D2;
        const size_t sc_base = ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D32;
        const global ushort* kr = K_in + src_off;
        const global ushort* vr = V_in + src_off;

        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(kr[2 * i]);
            const float x1 = mg_bf2f(kr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv_k = rsqrt(tot / (float)D + eps);

        // Each SG handles gs=32 groups: g = sg, sg+4, ... (1 iteration for D=128)
        for (int g = sg; g < D32; g += 4) {
            const int d0 = (g << 5) + (lane << 1);
            // Quantize K (after weightless RMSNorm)
            {
                const float k0 = mg_bf2f(kr[d0])     * inv_k;
                const float k1 = mg_bf2f(kr[d0 + 1]) * inv_k;
                const float low  = sub_group_reduce_min(fmin(k0, k1));
                const float high = sub_group_reduce_max(fmax(k0, k1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(k0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(k1 * inv_s - off_f), 0, 15);
                K_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    K_sc[sc_base + (size_t)g]  = sc_h;
                    K_off[sc_base + (size_t)g] = off_h;
                }
            }
            // Quantize V
            {
                const float v0 = mg_bf2f(vr[d0]);
                const float v1 = mg_bf2f(vr[d0 + 1]);
                const float low  = sub_group_reduce_min(fmin(v0, v1));
                const float high = sub_group_reduce_max(fmax(v0, v1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(v0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(v1 * inv_s - off_f), 0, 15);
                V_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    V_sc[sc_base + (size_t)g]  = sc_h;
                    V_off[sc_base + (size_t)g] = off_h;
                }
            }
        }
    }
}

// 12b. Zero-copy strided QKVG consumer for Global NoPE QK-norm + QAT fractional_q4 (gs=32) KV store.
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_kv_q4_global_qkvg(
    const global ushort* restrict qkvg,
    global ushort*       restrict q_out,
    global uchar*        restrict K_q4,
    global half*         restrict K_sc,
    global half*         restrict K_off,
    global uchar*        restrict V_q4,
    global half*         restrict V_sc,
    global half*         restrict V_off,
    const int M, const int H_q, const int H_kv, const int D,
    const int qkvg_stride,
    const int pos0, const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid  = (int)get_local_id(0);
    const int sg   = tid >> 4;
    const int lane = tid & 15;
    const int D2   = D >> 1;
    const int D32  = D >> 5;
    const size_t row_base = (size_t)m * (size_t)qkvg_stride;
    local float sg_red[4];

    if (h_idx < H_q) {
        const global ushort* qr = qkvg  + row_base + (size_t)h_idx * (size_t)D;
        global ushort*       qd = q_out + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(qr[2 * i]);
            const float x1 = mg_bf2f(qr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < D2; i += 64) {
            qd[2 * i]     = mg_f2bf(mg_bf2f(qr[2 * i])     * inv);
            qd[2 * i + 1] = mg_f2bf(mg_bf2f(qr[2 * i + 1]) * inv);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int pos  = pos0 + m;
        const size_t q4_base = ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D2;
        const size_t sc_base = ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D32;
        const global ushort* kr = qkvg + row_base + (size_t)(H_q + h_kv) * (size_t)D;
        const global ushort* vr = qkvg + row_base + (size_t)(H_q + H_kv + h_kv) * (size_t)D;

        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(kr[2 * i]);
            const float x1 = mg_bf2f(kr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv_k = rsqrt(tot / (float)D + eps);

        for (int g = sg; g < D32; g += 4) {
            const int d0 = (g << 5) + (lane << 1);
            {
                const float k0 = mg_bf2f(kr[d0])     * inv_k;
                const float k1 = mg_bf2f(kr[d0 + 1]) * inv_k;
                const float low  = sub_group_reduce_min(fmin(k0, k1));
                const float high = sub_group_reduce_max(fmax(k0, k1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(k0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(k1 * inv_s - off_f), 0, 15);
                K_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    K_sc[sc_base + (size_t)g]  = sc_h;
                    K_off[sc_base + (size_t)g] = off_h;
                }
            }
            {
                const float v0 = mg_bf2f(vr[d0]);
                const float v1 = mg_bf2f(vr[d0 + 1]);
                const float low  = sub_group_reduce_min(fmin(v0, v1));
                const float high = sub_group_reduce_max(fmax(v0, v1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(v0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(v1 * inv_s - off_f), 0, 15);
                V_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    V_sc[sc_base + (size_t)g]  = sc_h;
                    V_off[sc_base + (size_t)g] = off_h;
                }
            }
        }
    }
}

// ============================================================================================================
// 13-14. Grouped-by-hkv Cooperative 128-GRF SLM Split-KV FlashDecoding (D=128, BF16 & QAT fractional_q4 gs=32 KV)
//   16 SGs share 1 KV head in 8 KiB SLM (16x less KV DRAM traffic!) + 4-row shared-KV verify (64x less!).
//   Exact per-row [sp_start_r, sp_end_r) sequential online softmax -> 0-ULP M-invariant (ndiff = 0)!
// ============================================================================================================

// 14b. Grouped-by-hkv Cooperative SLM Split-KV FlashDecoding Stage 1 (BF16 KV, D=128, M=1..16 M-invariant!).
//      16 SGs share 1 KV head in 8 KiB SLM (16x less KV DRAM traffic!), split across n_splits WGs -> 32-64 WGs at M=1!
// Grid: (H_kv, n_splits, M), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_splitkv_s1_bf16_d128(
    const global ushort* restrict Q,
    const global ushort* restrict K_cache,
    const global ushort* restrict V_cache,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const int M, const int H_q, const int H_kv,
    const int pos0, const int ring_cap, const int swa_window,
    const float attn_scale, const int n_splits
) {
    const int hkv = (int)get_group_id(0);
    const int sp  = (int)get_group_id(1);
    const int m   = (int)get_group_id(2);
    if (hkv >= H_kv || sp >= n_splits || m >= M) return;

    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int G    = H_q / H_kv;
    const bool q_active = (sg < G);
    const int hq   = hkv * G + sg;

    const int q_pos    = pos0 + m;
    const int t_start  = (swa_window > 0 && (q_pos + 1) > swa_window) ? (q_pos + 1 - swa_window) : 0;
    const int t_end    = q_pos + 1;
    const int tot      = t_end - t_start;
    const int chunk    = (tot + n_splits - 1) / n_splits;
    const int sp_start = t_start + sp * chunk;
    const int sp_end   = min(t_end, sp_start + chunk);

    float8 ov   = (float8)(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    local uint4 sm_k[16][16];
    local uint4 sm_v[16][16];

    if (sp_start < sp_end) {
        float8 qv = (float8)(0.0f);
        if (q_active) {
            const global uint4* qptr = (const global uint4*)(Q + ((size_t)m * (size_t)H_q + (size_t)hq) * 128ULL);
            qv = mg_unpack_bf16_8(qptr[lane]) * attn_scale;
        }
        for (int t0 = sp_start; t0 < sp_end; t0 += 16) {
            const int t_ld = t0 + sg;
            if (t_ld < sp_end) {
                const int sl = (ring_cap > 0) ? (t_ld % ring_cap) : t_ld;
                const size_t off = ((size_t)sl * (size_t)H_kv + (size_t)hkv) * 128ULL;
                sm_k[sg][lane] = ((const global uint4*)(K_cache + off))[lane];
                sm_v[sg][lane] = ((const global uint4*)(V_cache + off))[lane];
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (q_active) {
                const int valid_t = min(16, sp_end - t0);
                for (int ti = 0; ti < valid_t; ++ti) {
                    const uint4 kp = sm_k[ti][lane];
                    const uint4 vp = sm_v[ti][lane];
                    float dot = 0.0f;
                    dot = fma(qv.s0, as_float((kp.x & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s1, as_float(kp.x & 0xFFFF0000u),      dot);
                    dot = fma(qv.s2, as_float((kp.y & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s3, as_float(kp.y & 0xFFFF0000u),      dot);
                    dot = fma(qv.s4, as_float((kp.z & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s5, as_float(kp.z & 0xFFFF0000u),      dot);
                    dot = fma(qv.s6, as_float((kp.w & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s7, as_float(kp.w & 0xFFFF0000u),      dot);
                    const float sc    = sub_group_reduce_add(dot);
                    const float new_m = fmax(m_max, sc);
                    const float alpha = native_exp2((m_max - new_m) * MG_LOG2E);
                    const float beta  = native_exp2((sc - new_m) * MG_LOG2E);
                    const float8 vf   = mg_unpack_bf16_8(vp);
                    ov    = fma(ov, (float8)(alpha), vf * beta);
                    l_sum = fma(l_sum, alpha, beta);
                    m_max = new_m;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (q_active) {
        const size_t ps_idx = ((size_t)m * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            part_m[ps_idx] = m_max;
            part_l[ps_idx] = l_sum;
        }
        vstore8(ov, 0, part_o + ps_idx * 128ULL + (size_t)lane * 8ULL);
    }
}

// 14c. Grouped-by-hkv Cooperative SLM Split-KV FlashDecoding Stage 1 (QAT fractional_q4 gs=32 Global KV, D=128).
//      16 SGs cooperatively dequant 16 Q4 KV tokens into 8 KiB FP16 SLM (11-bit mantissa -> lossless for Q4!).
// Grid: (H_kv, n_splits, M), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_splitkv_s1_q4_d128(
    const global ushort* restrict Q,
    const global uchar*  restrict K_q4,
    const global half*   restrict K_sc,
    const global half*   restrict K_off,
    const global uchar*  restrict V_q4,
    const global half*   restrict V_sc,
    const global half*   restrict V_off,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const int M, const int H_q, const int H_kv,
    const int pos0, const float attn_scale, const int n_splits
) {
    const int hkv = (int)get_group_id(0);
    const int sp  = (int)get_group_id(1);
    const int m   = (int)get_group_id(2);
    if (hkv >= H_kv || sp >= n_splits || m >= M) return;

    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int grp  = lane >> 2;                     // 0..3 (gs=32 group)
    const int G    = H_q / H_kv;
    const bool q_active = (sg < G);
    const int hq   = hkv * G + sg;

    const int t_end    = pos0 + m + 1;
    const int chunk    = (t_end + n_splits - 1) / n_splits;
    const int sp_start = sp * chunk;
    const int sp_end   = min(t_end, sp_start + chunk);

    float8 ov   = (float8)(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    local half sm_k[16][128];
    local half sm_v[16][128];

    if (sp_start < sp_end) {
        float8 qv = (float8)(0.0f);
        if (q_active) {
            const global uint4* qptr = (const global uint4*)(Q + ((size_t)m * (size_t)H_q + (size_t)hq) * 128ULL);
            qv = mg_unpack_bf16_8(qptr[lane]) * attn_scale;
        }
        for (int t0 = sp_start; t0 < sp_end; t0 += 16) {
            const int t_ld = t0 + sg;
            if (t_ld < sp_end) {
                const size_t q4_off = ((size_t)t_ld * (size_t)H_kv + (size_t)hkv) * 64ULL;
                const size_t sc_off = ((size_t)t_ld * (size_t)H_kv + (size_t)hkv) * 4ULL + (size_t)grp;
                const uint k_u32 = ((const global uint*)(K_q4 + q4_off))[lane];
                const uint v_u32 = ((const global uint*)(V_q4 + q4_off))[lane];
                const float ksc  = (float)K_sc[sc_off];
                const float kbi  = (float)K_off[sc_off] * ksc;
                const float vsc  = (float)V_sc[sc_off];
                const float vbi  = (float)V_off[sc_off] * vsc;
                const float8 kf = fma(mg_unpack_q4_u32_f8(k_u32), (float8)(ksc), (float8)(kbi));
                const float8 vf = fma(mg_unpack_q4_u32_f8(v_u32), (float8)(vsc), (float8)(vbi));
                vstore8(convert_half8(kf), 0, &sm_k[sg][lane * 8]);
                vstore8(convert_half8(vf), 0, &sm_v[sg][lane * 8]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (q_active) {
                const int valid_t = min(16, sp_end - t0);
                for (int ti = 0; ti < valid_t; ++ti) {
                    const float8 kf = convert_float8(vload8(0, &sm_k[ti][lane * 8]));
                    const float8 vf = convert_float8(vload8(0, &sm_v[ti][lane * 8]));
                    const float dot = mg_dot_f8_f8(qv, kf);
                    const float sc    = sub_group_reduce_add(dot);
                    const float new_m = fmax(m_max, sc);
                    const float alpha = native_exp2((m_max - new_m) * MG_LOG2E);
                    const float beta  = native_exp2((sc - new_m) * MG_LOG2E);
                    ov    = fma(ov, (float8)(alpha), vf * beta);
                    l_sum = fma(l_sum, alpha, beta);
                    m_max = new_m;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (q_active) {
        const size_t ps_idx = ((size_t)m * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            part_m[ps_idx] = m_max;
            part_l[ps_idx] = l_sum;
        }
        vstore8(ov, 0, part_o + ps_idx * 128ULL + (size_t)lane * 8ULL);
    }
}

// 14c2. Wave-6 4-Row Shared-KV Cooperative SLM Split-KV Stage 1 (BF16 KV, D=128, 128-GRF, 0 B spill, 0-ULP ndiff=0!).
//       Shares each 16-token KV tile across 16 Q heads x 4 verify rows (64x less KV DRAM traffic!).
//       Exact per-row [sp_start_r, sp_end_r) sequential online softmax -> 0-ULP bit-exact with M=1!
// Grid: (H_kv, n_splits, ceil(M / 4)), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_splitkv_s1_bf16_m4_d128(
    const global ushort* restrict Q,
    const global ushort* restrict K_cache,
    const global ushort* restrict V_cache,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const int M, const int H_q, const int H_kv,
    const int pos0, const int ring_cap, const int swa_window,
    const float attn_scale, const int n_splits
) {
    const int hkv    = (int)get_group_id(0);
    const int sp     = (int)get_group_id(1);
    const int m_base = (int)get_group_id(2) * 4;
    if (hkv >= H_kv || sp >= n_splits || m_base >= M) return;

    const int m_cnt    = min(4, M - m_base);
    const int sg       = (int)get_sub_group_id();       // 0..15
    const int lane     = (int)get_sub_group_local_id(); // 0..15
    const int G        = H_q / H_kv;
    const bool q_active = (sg < G);
    const int hq       = hkv * G + sg;

    int ss0 = 0, se0 = 0, ss1 = 0, se1 = 0, ss2 = 0, se2 = 0, ss3 = 0, se3 = 0;
    int t_min = INT_MAX, t_max = INT_MIN;
    {
        const int qp = pos0 + m_base + 0;
        const int ts = (swa_window > 0 && (qp + 1) > swa_window) ? (qp + 1 - swa_window) : 0;
        const int te = qp + 1;
        const int ch = (te - ts + n_splits - 1) / n_splits;
        ss0 = ts + sp * ch; se0 = min(te, ss0 + ch);
        if (ss0 < se0) { t_min = min(t_min, ss0); t_max = max(t_max, se0); }
    }
    if (m_cnt > 1) {
        const int qp = pos0 + m_base + 1;
        const int ts = (swa_window > 0 && (qp + 1) > swa_window) ? (qp + 1 - swa_window) : 0;
        const int te = qp + 1;
        const int ch = (te - ts + n_splits - 1) / n_splits;
        ss1 = ts + sp * ch; se1 = min(te, ss1 + ch);
        if (ss1 < se1) { t_min = min(t_min, ss1); t_max = max(t_max, se1); }
    }
    if (m_cnt > 2) {
        const int qp = pos0 + m_base + 2;
        const int ts = (swa_window > 0 && (qp + 1) > swa_window) ? (qp + 1 - swa_window) : 0;
        const int te = qp + 1;
        const int ch = (te - ts + n_splits - 1) / n_splits;
        ss2 = ts + sp * ch; se2 = min(te, ss2 + ch);
        if (ss2 < se2) { t_min = min(t_min, ss2); t_max = max(t_max, se2); }
    }
    if (m_cnt > 3) {
        const int qp = pos0 + m_base + 3;
        const int ts = (swa_window > 0 && (qp + 1) > swa_window) ? (qp + 1 - swa_window) : 0;
        const int te = qp + 1;
        const int ch = (te - ts + n_splits - 1) / n_splits;
        ss3 = ts + sp * ch; se3 = min(te, ss3 + ch);
        if (ss3 < se3) { t_min = min(t_min, ss3); t_max = max(t_max, se3); }
    }

    float8 ov0 = (float8)(0.0f), ov1 = (float8)(0.0f), ov2 = (float8)(0.0f), ov3 = (float8)(0.0f);
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

    local uint4 sm_k[16][16];
    local uint4 sm_v[16][16];

    if (t_min < t_max) {
        uint4 qpk0 = (uint4)(0u), qpk1 = (uint4)(0u), qpk2 = (uint4)(0u), qpk3 = (uint4)(0u);
        if (q_active) {
            const size_t q_row_stride = (size_t)H_q * 128ULL;
            const global ushort* qb = Q + ((size_t)m_base * (size_t)H_q + (size_t)hq) * 128ULL;
            qpk0 = ((const global uint4*)(qb))[lane];
            if (m_cnt > 1) qpk1 = ((const global uint4*)(qb + 1ULL * q_row_stride))[lane];
            if (m_cnt > 2) qpk2 = ((const global uint4*)(qb + 2ULL * q_row_stride))[lane];
            if (m_cnt > 3) qpk3 = ((const global uint4*)(qb + 3ULL * q_row_stride))[lane];
        }

        for (int t0 = t_min; t0 < t_max; t0 += 16) {
            const int t_ld = t0 + sg;
            if (t_ld < t_max) {
                const int sl = (ring_cap > 0) ? (t_ld % ring_cap) : t_ld;
                const size_t off = ((size_t)sl * (size_t)H_kv + (size_t)hkv) * 128ULL;
                sm_k[sg][lane] = ((const global uint4*)(K_cache + off))[lane];
                sm_v[sg][lane] = ((const global uint4*)(V_cache + off))[lane];
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (q_active) {
                const int valid_t = min(16, t_max - t0);
                #pragma unroll 1
                for (int ti = 0; ti < valid_t; ++ti) {
                    const int t = t0 + ti;
                    const bool a0 = (t >= ss0 && t < se0);
                    const bool a1 = (m_cnt > 1 && t >= ss1 && t < se1);
                    const bool a2 = (m_cnt > 2 && t >= ss2 && t < se2);
                    const bool a3 = (m_cnt > 3 && t >= ss3 && t < se3);
                    if (!(a0 || a1 || a2 || a3)) continue;

                    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
                    {
                        const uint4 kp = sm_k[ti][lane];
                        const float8 kf = (float8)(
                            as_float((kp.x & 0xFFFFu) << 16), as_float(kp.x & 0xFFFF0000u),
                            as_float((kp.y & 0xFFFFu) << 16), as_float(kp.y & 0xFFFF0000u),
                            as_float((kp.z & 0xFFFFu) << 16), as_float(kp.z & 0xFFFF0000u),
                            as_float((kp.w & 0xFFFFu) << 16), as_float(kp.w & 0xFFFF0000u)
                        );
                        if (a0) sc0 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk0) * attn_scale, kf));
                        if (a1) sc1 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk1) * attn_scale, kf));
                        if (a2) sc2 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk2) * attn_scale, kf));
                        if (a3) sc3 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk3) * attn_scale, kf));
                    }
                    {
                        const float8 vf = mg_unpack_bf16_8(sm_v[ti][lane]);
                        if (a0) {
                            const float nm = fmax(m0, sc0);
                            const float al = native_exp2((m0 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc0 - nm) * MG_LOG2E);
                            ov0 = fma(ov0, (float8)(al), vf * be);
                            l0  = fma(l0, al, be);
                            m0  = nm;
                        }
                        if (a1) {
                            const float nm = fmax(m1, sc1);
                            const float al = native_exp2((m1 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc1 - nm) * MG_LOG2E);
                            ov1 = fma(ov1, (float8)(al), vf * be);
                            l1  = fma(l1, al, be);
                            m1  = nm;
                        }
                        if (a2) {
                            const float nm = fmax(m2, sc2);
                            const float al = native_exp2((m2 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc2 - nm) * MG_LOG2E);
                            ov2 = fma(ov2, (float8)(al), vf * be);
                            l2  = fma(l2, al, be);
                            m2  = nm;
                        }
                        if (a3) {
                            const float nm = fmax(m3, sc3);
                            const float al = native_exp2((m3 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc3 - nm) * MG_LOG2E);
                            ov3 = fma(ov3, (float8)(al), vf * be);
                            l3  = fma(l3, al, be);
                            m3  = nm;
                        }
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (q_active) {
        const size_t ps_row_stride = (size_t)H_q * (size_t)n_splits;
        const size_t ps0 = ((size_t)m_base * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            part_m[ps0] = m0; part_l[ps0] = l0;
            if (m_cnt > 1) { part_m[ps0 + 1ULL * ps_row_stride] = m1; part_l[ps0 + 1ULL * ps_row_stride] = l1; }
            if (m_cnt > 2) { part_m[ps0 + 2ULL * ps_row_stride] = m2; part_l[ps0 + 2ULL * ps_row_stride] = l2; }
            if (m_cnt > 3) { part_m[ps0 + 3ULL * ps_row_stride] = m3; part_l[ps0 + 3ULL * ps_row_stride] = l3; }
        }
        vstore8(ov0, 0, part_o + ps0 * 128ULL + (size_t)lane * 8ULL);
        if (m_cnt > 1) vstore8(ov1, 0, part_o + (ps0 + 1ULL * ps_row_stride) * 128ULL + (size_t)lane * 8ULL);
        if (m_cnt > 2) vstore8(ov2, 0, part_o + (ps0 + 2ULL * ps_row_stride) * 128ULL + (size_t)lane * 8ULL);
        if (m_cnt > 3) vstore8(ov3, 0, part_o + (ps0 + 3ULL * ps_row_stride) * 128ULL + (size_t)lane * 8ULL);
    }
}

// 14c3. Wave-6 4-Row Shared-KV Cooperative SLM Split-KV Stage 1 (QAT fractional_q4 gs=32 Global KV, D=128, 128-GRF, 0 B spill!).
//       Cooperatively dequants 16 Q4 KV tokens ONCE into 8 KiB FP16 SLM, shared across 16 Q heads x 4 verify rows (64x reuse!).
//       Exact per-row [sp_start_r, sp_end_r) sequential online softmax -> 0-ULP bit-exact with M=1!
// Grid: (H_kv, n_splits, ceil(M / 4)), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_splitkv_s1_q4_m4_d128(
    const global ushort* restrict Q,
    const global uchar*  restrict K_q4,
    const global half*   restrict K_sc,
    const global half*   restrict K_off,
    const global uchar*  restrict V_q4,
    const global half*   restrict V_sc,
    const global half*   restrict V_off,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const int M, const int H_q, const int H_kv,
    const int pos0, const float attn_scale, const int n_splits
) {
    const int hkv    = (int)get_group_id(0);
    const int sp     = (int)get_group_id(1);
    const int m_base = (int)get_group_id(2) * 4;
    if (hkv >= H_kv || sp >= n_splits || m_base >= M) return;

    const int m_cnt    = min(4, M - m_base);
    const int sg       = (int)get_sub_group_id();       // 0..15
    const int lane     = (int)get_sub_group_local_id(); // 0..15
    const int grp      = lane >> 2;                     // 0..3 (gs=32 group)
    const int G        = H_q / H_kv;
    const bool q_active = (sg < G);
    const int hq       = hkv * G + sg;

    int ss0 = 0, se0 = 0, ss1 = 0, se1 = 0, ss2 = 0, se2 = 0, ss3 = 0, se3 = 0;
    int t_min = INT_MAX, t_max = INT_MIN;
    {
        const int te = pos0 + m_base + 1;
        const int ch = (te + n_splits - 1) / n_splits;
        ss0 = sp * ch; se0 = min(te, ss0 + ch);
        if (ss0 < se0) { t_min = min(t_min, ss0); t_max = max(t_max, se0); }
    }
    if (m_cnt > 1) {
        const int te = pos0 + m_base + 2;
        const int ch = (te + n_splits - 1) / n_splits;
        ss1 = sp * ch; se1 = min(te, ss1 + ch);
        if (ss1 < se1) { t_min = min(t_min, ss1); t_max = max(t_max, se1); }
    }
    if (m_cnt > 2) {
        const int te = pos0 + m_base + 3;
        const int ch = (te + n_splits - 1) / n_splits;
        ss2 = sp * ch; se2 = min(te, ss2 + ch);
        if (ss2 < se2) { t_min = min(t_min, ss2); t_max = max(t_max, se2); }
    }
    if (m_cnt > 3) {
        const int te = pos0 + m_base + 4;
        const int ch = (te + n_splits - 1) / n_splits;
        ss3 = sp * ch; se3 = min(te, ss3 + ch);
        if (ss3 < se3) { t_min = min(t_min, ss3); t_max = max(t_max, se3); }
    }

    float8 ov0 = (float8)(0.0f), ov1 = (float8)(0.0f), ov2 = (float8)(0.0f), ov3 = (float8)(0.0f);
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

    local half sm_k[16][128];
    local half sm_v[16][128];

    if (t_min < t_max) {
        uint4 qpk0 = (uint4)(0u), qpk1 = (uint4)(0u), qpk2 = (uint4)(0u), qpk3 = (uint4)(0u);
        if (q_active) {
            const size_t q_row_stride = (size_t)H_q * 128ULL;
            const global ushort* qb = Q + ((size_t)m_base * (size_t)H_q + (size_t)hq) * 128ULL;
            qpk0 = ((const global uint4*)(qb))[lane];
            if (m_cnt > 1) qpk1 = ((const global uint4*)(qb + 1ULL * q_row_stride))[lane];
            if (m_cnt > 2) qpk2 = ((const global uint4*)(qb + 2ULL * q_row_stride))[lane];
            if (m_cnt > 3) qpk3 = ((const global uint4*)(qb + 3ULL * q_row_stride))[lane];
        }

        for (int t0 = t_min; t0 < t_max; t0 += 16) {
            const int t_ld = t0 + sg;
            if (t_ld < t_max) {
                const size_t q4_off = ((size_t)t_ld * (size_t)H_kv + (size_t)hkv) * 64ULL;
                const size_t sc_off = ((size_t)t_ld * (size_t)H_kv + (size_t)hkv) * 4ULL + (size_t)grp;
                {
                    const uint k_u32 = ((const global uint*)(K_q4 + q4_off))[lane];
                    const float ksc  = (float)K_sc[sc_off];
                    const float kbi  = (float)K_off[sc_off] * ksc;
                    const float8 kf  = fma(mg_unpack_q4_u32_f8(k_u32), (float8)(ksc), (float8)(kbi));
                    vstore8(convert_half8(kf), 0, &sm_k[sg][lane * 8]);
                }
                {
                    const uint v_u32 = ((const global uint*)(V_q4 + q4_off))[lane];
                    const float vsc  = (float)V_sc[sc_off];
                    const float vbi  = (float)V_off[sc_off] * vsc;
                    const float8 vf  = fma(mg_unpack_q4_u32_f8(v_u32), (float8)(vsc), (float8)(vbi));
                    vstore8(convert_half8(vf), 0, &sm_v[sg][lane * 8]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (q_active) {
                const int valid_t = min(16, t_max - t0);
                #pragma unroll 1
                for (int ti = 0; ti < valid_t; ++ti) {
                    const int t = t0 + ti;
                    const bool a0 = (t >= ss0 && t < se0);
                    const bool a1 = (m_cnt > 1 && t >= ss1 && t < se1);
                    const bool a2 = (m_cnt > 2 && t >= ss2 && t < se2);
                    const bool a3 = (m_cnt > 3 && t >= ss3 && t < se3);
                    if (!(a0 || a1 || a2 || a3)) continue;

                    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
                    {
                        const float8 kf = convert_float8(vload8(0, &sm_k[ti][lane * 8]));
                        if (a0) sc0 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk0) * attn_scale, kf));
                        if (a1) sc1 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk1) * attn_scale, kf));
                        if (a2) sc2 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk2) * attn_scale, kf));
                        if (a3) sc3 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk3) * attn_scale, kf));
                    }
                    {
                        const float8 vf = convert_float8(vload8(0, &sm_v[ti][lane * 8]));
                        if (a0) {
                            const float nm = fmax(m0, sc0);
                            const float al = native_exp2((m0 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc0 - nm) * MG_LOG2E);
                            ov0 = fma(ov0, (float8)(al), vf * be);
                            l0  = fma(l0, al, be);
                            m0  = nm;
                        }
                        if (a1) {
                            const float nm = fmax(m1, sc1);
                            const float al = native_exp2((m1 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc1 - nm) * MG_LOG2E);
                            ov1 = fma(ov1, (float8)(al), vf * be);
                            l1  = fma(l1, al, be);
                            m1  = nm;
                        }
                        if (a2) {
                            const float nm = fmax(m2, sc2);
                            const float al = native_exp2((m2 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc2 - nm) * MG_LOG2E);
                            ov2 = fma(ov2, (float8)(al), vf * be);
                            l2  = fma(l2, al, be);
                            m2  = nm;
                        }
                        if (a3) {
                            const float nm = fmax(m3, sc3);
                            const float al = native_exp2((m3 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc3 - nm) * MG_LOG2E);
                            ov3 = fma(ov3, (float8)(al), vf * be);
                            l3  = fma(l3, al, be);
                            m3  = nm;
                        }
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (q_active) {
        const size_t ps_row_stride = (size_t)H_q * (size_t)n_splits;
        const size_t ps0 = ((size_t)m_base * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            part_m[ps0] = m0; part_l[ps0] = l0;
            if (m_cnt > 1) { part_m[ps0 + 1ULL * ps_row_stride] = m1; part_l[ps0 + 1ULL * ps_row_stride] = l1; }
            if (m_cnt > 2) { part_m[ps0 + 2ULL * ps_row_stride] = m2; part_l[ps0 + 2ULL * ps_row_stride] = l2; }
            if (m_cnt > 3) { part_m[ps0 + 3ULL * ps_row_stride] = m3; part_l[ps0 + 3ULL * ps_row_stride] = l3; }
        }
        vstore8(ov0, 0, part_o + ps0 * 128ULL + (size_t)lane * 8ULL);
        if (m_cnt > 1) vstore8(ov1, 0, part_o + (ps0 + 1ULL * ps_row_stride) * 128ULL + (size_t)lane * 8ULL);
        if (m_cnt > 2) vstore8(ov2, 0, part_o + (ps0 + 2ULL * ps_row_stride) * 128ULL + (size_t)lane * 8ULL);
        if (m_cnt > 3) vstore8(ov3, 0, part_o + (ps0 + 3ULL * ps_row_stride) * 128ULL + (size_t)lane * 8ULL);
    }
}

// 14d. Split-KV FlashDecoding Stage 2: deterministic reduction over sp = 0..n_splits-1 -> BF16 O[M, H_q, 128].
// Grid: (H_q, M, 1), Local: (16, 1, 1)
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_splitkv_s2_bf16(
    const global float* restrict part_m,
    const global float* restrict part_l,
    const global float* restrict part_o,
    global ushort*      restrict O,
    const int M, const int H_q, const int n_splits
) {
    const int hq   = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (hq >= H_q || m >= M) return;

    const size_t base = ((size_t)m * (size_t)H_q + (size_t)hq) * (size_t)n_splits;
    float g_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (part_l[base + (size_t)sp] > 0.0f) {
            g_max = fmax(g_max, part_m[base + (size_t)sp]);
        }
    }

    float tot_l  = 0.0f;
    float8 tot_o = (float8)(0.0f);
    for (int sp = 0; sp < n_splits; ++sp) {
        const float sl_v = part_l[base + (size_t)sp];
        if (sl_v > 0.0f) {
            const float w = native_exp2((part_m[base + (size_t)sp] - g_max) * MG_LOG2E);
            tot_l = fma(sl_v, w, tot_l);
            const float8 po = vload8(0, part_o + (base + (size_t)sp) * 128ULL + (size_t)lane * 8ULL);
            tot_o = fma(po, (float8)(w), tot_o);
        }
    }
    const float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
    global uint4* dst = (global uint4*)(O + ((size_t)m * (size_t)H_q + (size_t)hq) * 128ULL);
    dst[lane] = mg_pack_bf16_8(tot_o * inv_l);
}

// ============================================================================================================
// 15. High-MBU 128-GRF BF16 GEMV (BF16 & FP32+softcap outputs)
// ============================================================================================================

// 15a. BF16 GEMV -> BF16 (8 SGs/WG, 1 row/SG, 256B coalesced uint4 loads).
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_bf16_gemv_bf16(
    const global ushort* restrict x,
    const global ushort* restrict W,
    global ushort*       restrict y,
    const int M, const int K, const int N
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    const global ushort* wrow = W + (size_t)n * (size_t)K;
    const int k_vec = K & ~127;

    if (M == 1) {
        float acc = 0.0f;
        for (int k = lane * 8; k < k_vec; k += 128) {
            const float8 wv = mg_unpack_bf16_8(*(const global uint4*)(wrow + k));
            const float8 av = mg_unpack_bf16_8(*(const global uint4*)(x + k));
            acc += mg_dot_f8_f8(av, wv);
        }
        for (int k = k_vec + lane; k < K; k += 16) {
            acc = fma(mg_bf2f(x[k]), mg_bf2f(wrow[k]), acc);
        }
        const float tot = sub_group_reduce_add(acc);
        if (lane == 0) y[n] = mg_f2bf(tot);
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int rem = min(4, M - m0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const global ushort* x_r0 = x + (size_t)m0 * (size_t)K;
        const global ushort* x_r1 = (rem > 1) ? (x_r0 + (size_t)K) : x_r0;
        const global ushort* x_r2 = (rem > 2) ? (x_r0 + (size_t)2 * (size_t)K) : x_r0;
        const global ushort* x_r3 = (rem > 3) ? (x_r0 + (size_t)3 * (size_t)K) : x_r0;

        for (int k = lane * 8; k < k_vec; k += 128) {
            const float8 wv = mg_unpack_bf16_8(*(const global uint4*)(wrow + k));
            acc0 += mg_dot_f8_f8(mg_unpack_bf16_8(*(const global uint4*)(x_r0 + k)), wv);
            if (rem > 1) acc1 += mg_dot_f8_f8(mg_unpack_bf16_8(*(const global uint4*)(x_r1 + k)), wv);
            if (rem > 2) acc2 += mg_dot_f8_f8(mg_unpack_bf16_8(*(const global uint4*)(x_r2 + k)), wv);
            if (rem > 3) acc3 += mg_dot_f8_f8(mg_unpack_bf16_8(*(const global uint4*)(x_r3 + k)), wv);
        }
        for (int k = k_vec + lane; k < K; k += 16) {
            const float w = mg_bf2f(wrow[k]);
            acc0 = fma(mg_bf2f(x_r0[k]), w, acc0);
            if (rem > 1) acc1 = fma(mg_bf2f(x_r1[k]), w, acc1);
            if (rem > 2) acc2 = fma(mg_bf2f(x_r2[k]), w, acc2);
            if (rem > 3) acc3 = fma(mg_bf2f(x_r3[k]), w, acc3);
        }
        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = (rem > 1) ? sub_group_reduce_add(acc1) : 0.0f;
        const float t2 = (rem > 2) ? sub_group_reduce_add(acc2) : 0.0f;
        const float t3 = (rem > 3) ? sub_group_reduce_add(acc3) : 0.0f;
        if (lane == 0) {
            y[(size_t)(m0 + 0) * (size_t)N + (size_t)n] = mg_f2bf(t0);
            if (rem > 1) y[(size_t)(m0 + 1) * (size_t)N + (size_t)n] = mg_f2bf(t1);
            if (rem > 2) y[(size_t)(m0 + 2) * (size_t)N + (size_t)n] = mg_f2bf(t2);
            if (rem > 3) y[(size_t)(m0 + 3) * (size_t)N + (size_t)n] = mg_f2bf(t3);
        }
    }
}

// 15b. BF16 GEMV -> FP32 with optional fused out_mult & softcap.
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_bf16_gemv_f32(
    const global ushort* restrict x,
    const global ushort* restrict W,
    global float*        restrict y,
    const int M, const int K, const int N,
    const float out_mult, const float softcap
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    const global ushort* wrow = W + (size_t)n * (size_t)K;
    const int k_vec = K & ~127;

    if (M == 1) {
        float acc = 0.0f;
        for (int k = lane * 8; k < k_vec; k += 128) {
            const float8 wv = mg_unpack_bf16_8(*(const global uint4*)(wrow + k));
            const float8 av = mg_unpack_bf16_8(*(const global uint4*)(x + k));
            acc += mg_dot_f8_f8(av, wv);
        }
        for (int k = k_vec + lane; k < K; k += 16) {
            acc = fma(mg_bf2f(x[k]), mg_bf2f(wrow[k]), acc);
        }
        const float tot = sub_group_reduce_add(acc);
        if (lane == 0) y[n] = mg_softcap(tot, out_mult, softcap);
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int rem = min(4, M - m0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const global ushort* x_r0 = x + (size_t)m0 * (size_t)K;
        const global ushort* x_r1 = (rem > 1) ? (x_r0 + (size_t)K) : x_r0;
        const global ushort* x_r2 = (rem > 2) ? (x_r0 + (size_t)2 * (size_t)K) : x_r0;
        const global ushort* x_r3 = (rem > 3) ? (x_r0 + (size_t)3 * (size_t)K) : x_r0;

        for (int k = lane * 8; k < k_vec; k += 128) {
            const float8 wv = mg_unpack_bf16_8(*(const global uint4*)(wrow + k));
            acc0 += mg_dot_f8_f8(mg_unpack_bf16_8(*(const global uint4*)(x_r0 + k)), wv);
            if (rem > 1) acc1 += mg_dot_f8_f8(mg_unpack_bf16_8(*(const global uint4*)(x_r1 + k)), wv);
            if (rem > 2) acc2 += mg_dot_f8_f8(mg_unpack_bf16_8(*(const global uint4*)(x_r2 + k)), wv);
            if (rem > 3) acc3 += mg_dot_f8_f8(mg_unpack_bf16_8(*(const global uint4*)(x_r3 + k)), wv);
        }
        for (int k = k_vec + lane; k < K; k += 16) {
            const float w = mg_bf2f(wrow[k]);
            acc0 = fma(mg_bf2f(x_r0[k]), w, acc0);
            if (rem > 1) acc1 = fma(mg_bf2f(x_r1[k]), w, acc1);
            if (rem > 2) acc2 = fma(mg_bf2f(x_r2[k]), w, acc2);
            if (rem > 3) acc3 = fma(mg_bf2f(x_r3[k]), w, acc3);
        }
        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = (rem > 1) ? sub_group_reduce_add(acc1) : 0.0f;
        const float t2 = (rem > 2) ? sub_group_reduce_add(acc2) : 0.0f;
        const float t3 = (rem > 3) ? sub_group_reduce_add(acc3) : 0.0f;
        if (lane == 0) {
            y[(size_t)(m0 + 0) * (size_t)N + (size_t)n] = mg_softcap(t0, out_mult, softcap);
            if (rem > 1) y[(size_t)(m0 + 1) * (size_t)N + (size_t)n] = mg_softcap(t1, out_mult, softcap);
            if (rem > 2) y[(size_t)(m0 + 2) * (size_t)N + (size_t)n] = mg_softcap(t2, out_mult, softcap);
            if (rem > 3) y[(size_t)(m0 + 3) * (size_t)N + (size_t)n] = mg_softcap(t3, out_mult, softcap);
        }
    }
}

// ============================================================================================================
// 16. Native ModelOpt W4A16_NVFP4 (gs=16, e2m1 x e4m3 x Wsc2) 128-GRF GEMV (BF16 & FP32+softcap)
//   Each lane handles 1 exact gs=16 block (uint2 = 8B = 16 nibbles + 1 e4m3 byte); 16 lanes = 128B coalesced!
// ============================================================================================================

// 16a. NVFP4 GEMV -> BF16.
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_nvfp4_gemv_bf16(
    const global ushort* restrict x,
    const global uchar*  restrict Wp,
    const global uchar*  restrict Wsc_e4m3,
    const float Wsc2,
    global ushort*       restrict y,
    const int M, const int K, const int N
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    const int K2  = K >> 1;
    const int K16 = K >> 4;
    const float sc2_16k = Wsc2 * 16384.0f;
    const global uchar* wrow = Wp       + (size_t)n * (size_t)K2;
    const global uchar* srow = Wsc_e4m3 + (size_t)n * (size_t)K16;

    if (M == 1) {
        float acc = 0.0f;
        for (int b = lane; b < K16; b += 16) {
            const float blk_sc = mg_e4m3_to_f((uint)srow[b]) * sc2_16k;
            const uint2 wv = *(const global uint2*)(wrow + ((size_t)b << 3));
            const float8 w0 = mg_e2m1_u32_to_f8_raw(wv.x);
            const float8 w1 = mg_e2m1_u32_to_f8_raw(wv.y);
            const global uint4* xp = (const global uint4*)(x + ((size_t)b << 4));
            const float dot = mg_dot_f8_f8(mg_unpack_bf16_8(xp[0]), w0)
                            + mg_dot_f8_f8(mg_unpack_bf16_8(xp[1]), w1);
            acc = fma(dot, blk_sc, acc);
        }
        const float tot = sub_group_reduce_add(acc);
        if (lane == 0) y[n] = mg_f2bf(tot);
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int rem = min(4, M - m0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const global ushort* x_r0 = x + (size_t)m0 * (size_t)K;
        const global ushort* x_r1 = (rem > 1) ? (x_r0 + (size_t)K) : x_r0;
        const global ushort* x_r2 = (rem > 2) ? (x_r0 + (size_t)2 * (size_t)K) : x_r0;
        const global ushort* x_r3 = (rem > 3) ? (x_r0 + (size_t)3 * (size_t)K) : x_r0;

        for (int b = lane; b < K16; b += 16) {
            const float blk_sc = mg_e4m3_to_f((uint)srow[b]) * sc2_16k;
            const uint2 wv = *(const global uint2*)(wrow + ((size_t)b << 3));
            const float8 w0 = mg_e2m1_u32_to_f8_raw(wv.x);
            const float8 w1 = mg_e2m1_u32_to_f8_raw(wv.y);
            const size_t xoff = (size_t)b << 4;
            {
                const global uint4* xp = (const global uint4*)(x_r0 + xoff);
                acc0 = fma(mg_dot_f8_f8(mg_unpack_bf16_8(xp[0]), w0) + mg_dot_f8_f8(mg_unpack_bf16_8(xp[1]), w1), blk_sc, acc0);
            }
            if (rem > 1) {
                const global uint4* xp = (const global uint4*)(x_r1 + xoff);
                acc1 = fma(mg_dot_f8_f8(mg_unpack_bf16_8(xp[0]), w0) + mg_dot_f8_f8(mg_unpack_bf16_8(xp[1]), w1), blk_sc, acc1);
            }
            if (rem > 2) {
                const global uint4* xp = (const global uint4*)(x_r2 + xoff);
                acc2 = fma(mg_dot_f8_f8(mg_unpack_bf16_8(xp[0]), w0) + mg_dot_f8_f8(mg_unpack_bf16_8(xp[1]), w1), blk_sc, acc2);
            }
            if (rem > 3) {
                const global uint4* xp = (const global uint4*)(x_r3 + xoff);
                acc3 = fma(mg_dot_f8_f8(mg_unpack_bf16_8(xp[0]), w0) + mg_dot_f8_f8(mg_unpack_bf16_8(xp[1]), w1), blk_sc, acc3);
            }
        }
        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = (rem > 1) ? sub_group_reduce_add(acc1) : 0.0f;
        const float t2 = (rem > 2) ? sub_group_reduce_add(acc2) : 0.0f;
        const float t3 = (rem > 3) ? sub_group_reduce_add(acc3) : 0.0f;
        if (lane == 0) {
            y[(size_t)(m0 + 0) * (size_t)N + (size_t)n] = mg_f2bf(t0);
            if (rem > 1) y[(size_t)(m0 + 1) * (size_t)N + (size_t)n] = mg_f2bf(t1);
            if (rem > 2) y[(size_t)(m0 + 2) * (size_t)N + (size_t)n] = mg_f2bf(t2);
            if (rem > 3) y[(size_t)(m0 + 3) * (size_t)N + (size_t)n] = mg_f2bf(t3);
        }
    }
}

// 16b. NVFP4 GEMV -> FP32 with fused out_mult & softcap.
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_nvfp4_gemv_f32(
    const global ushort* restrict x,
    const global uchar*  restrict Wp,
    const global uchar*  restrict Wsc_e4m3,
    const float Wsc2,
    global float*        restrict y,
    const int M, const int K, const int N,
    const float out_mult, const float softcap
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    const int K2  = K >> 1;
    const int K16 = K >> 4;
    const float sc2_16k = Wsc2 * 16384.0f;
    const global uchar* wrow = Wp       + (size_t)n * (size_t)K2;
    const global uchar* srow = Wsc_e4m3 + (size_t)n * (size_t)K16;

    if (M == 1) {
        float acc = 0.0f;
        for (int b = lane; b < K16; b += 16) {
            const float blk_sc = mg_e4m3_to_f((uint)srow[b]) * sc2_16k;
            const uint2 wv = *(const global uint2*)(wrow + ((size_t)b << 3));
            const float8 w0 = mg_e2m1_u32_to_f8_raw(wv.x);
            const float8 w1 = mg_e2m1_u32_to_f8_raw(wv.y);
            const global uint4* xp = (const global uint4*)(x + ((size_t)b << 4));
            const float dot = mg_dot_f8_f8(mg_unpack_bf16_8(xp[0]), w0)
                            + mg_dot_f8_f8(mg_unpack_bf16_8(xp[1]), w1);
            acc = fma(dot, blk_sc, acc);
        }
        const float tot = sub_group_reduce_add(acc);
        if (lane == 0) y[n] = mg_softcap(tot, out_mult, softcap);
        return;
    }

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int rem = min(4, M - m0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const global ushort* x_r0 = x + (size_t)m0 * (size_t)K;
        const global ushort* x_r1 = (rem > 1) ? (x_r0 + (size_t)K) : x_r0;
        const global ushort* x_r2 = (rem > 2) ? (x_r0 + (size_t)2 * (size_t)K) : x_r0;
        const global ushort* x_r3 = (rem > 3) ? (x_r0 + (size_t)3 * (size_t)K) : x_r0;

        for (int b = lane; b < K16; b += 16) {
            const float blk_sc = mg_e4m3_to_f((uint)srow[b]) * sc2_16k;
            const uint2 wv = *(const global uint2*)(wrow + ((size_t)b << 3));
            const float8 w0 = mg_e2m1_u32_to_f8_raw(wv.x);
            const float8 w1 = mg_e2m1_u32_to_f8_raw(wv.y);
            const size_t xoff = (size_t)b << 4;
            {
                const global uint4* xp = (const global uint4*)(x_r0 + xoff);
                acc0 = fma(mg_dot_f8_f8(mg_unpack_bf16_8(xp[0]), w0) + mg_dot_f8_f8(mg_unpack_bf16_8(xp[1]), w1), blk_sc, acc0);
            }
            if (rem > 1) {
                const global uint4* xp = (const global uint4*)(x_r1 + xoff);
                acc1 = fma(mg_dot_f8_f8(mg_unpack_bf16_8(xp[0]), w0) + mg_dot_f8_f8(mg_unpack_bf16_8(xp[1]), w1), blk_sc, acc1);
            }
            if (rem > 2) {
                const global uint4* xp = (const global uint4*)(x_r2 + xoff);
                acc2 = fma(mg_dot_f8_f8(mg_unpack_bf16_8(xp[0]), w0) + mg_dot_f8_f8(mg_unpack_bf16_8(xp[1]), w1), blk_sc, acc2);
            }
            if (rem > 3) {
                const global uint4* xp = (const global uint4*)(x_r3 + xoff);
                acc3 = fma(mg_dot_f8_f8(mg_unpack_bf16_8(xp[0]), w0) + mg_dot_f8_f8(mg_unpack_bf16_8(xp[1]), w1), blk_sc, acc3);
            }
        }
        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = (rem > 1) ? sub_group_reduce_add(acc1) : 0.0f;
        const float t2 = (rem > 2) ? sub_group_reduce_add(acc2) : 0.0f;
        const float t3 = (rem > 3) ? sub_group_reduce_add(acc3) : 0.0f;
        if (lane == 0) {
            y[(size_t)(m0 + 0) * (size_t)N + (size_t)n] = mg_softcap(t0, out_mult, softcap);
            if (rem > 1) y[(size_t)(m0 + 1) * (size_t)N + (size_t)n] = mg_softcap(t1, out_mult, softcap);
            if (rem > 2) y[(size_t)(m0 + 2) * (size_t)N + (size_t)n] = mg_softcap(t2, out_mult, softcap);
            if (rem > 3) y[(size_t)(m0 + 3) * (size_t)N + (size_t)n] = mg_softcap(t3, out_mult, softcap);
        }
    }
}

// ============================================================================================================
// 17. Exact QAT Dynamic Per-Token Symmetric INT8 Activation Quantization + Per-256-Group Sum
//   Pass 1: per-token amax -> x_sc[m] = (half)fmax(amax/127, 2^-24).
//   Pass 2: each SG owns 1 exact 256-element group (16 elems/lane -> 0 barriers, 256B coalesced writes!).
// ============================================================================================================

// 17. Vectorized dynamic per-token INT8 quant + transposed per-256-group x_gsum_T[G, M] = sum(q_i8) * scale.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_act_quant_i8(
    const global ushort* restrict x,
    global char*         restrict x_i8,
    global half*         restrict x_sc,
    global float*        restrict x_gsum_T,
    const int M, const int K
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid  = (int)get_local_id(0);
    const int sg   = tid >> 4;
    const int lane = tid & 15;
    const int G    = K >> 8;

    const global ushort* xr = x    + (size_t)m * (size_t)K;
    global char*         dr = x_i8 + (size_t)m * (size_t)K;

    // Pass 1: vectorized uint4 (8 BF16 elements = 16B/lane = 256B/SG coalesced!) per-token amax
    const int n8 = K >> 3;
    const global uint4* xv = (const global uint4*)xr;
    float lmax = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const float8 a = mg_unpack_bf16_8(xv[i]);
        const float m0 = fmax(fmax(fabs(a.s0), fabs(a.s1)), fmax(fabs(a.s2), fabs(a.s3)));
        const float m1 = fmax(fmax(fabs(a.s4), fabs(a.s5)), fmax(fabs(a.s6), fabs(a.s7)));
        lmax = fmax(lmax, fmax(m0, m1));
    }
    local float sg_max[16];
    const float sm = sub_group_reduce_max(lmax);
    if (lane == 0) sg_max[sg] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float amax = sub_group_reduce_max(sg_max[tid]);
        if (tid == 0) {
            const half sc_h = (half)fmax(amax * (1.0f / 127.0f), 0x1p-24f);
            x_sc[m] = sc_h;
            sg_max[0] = (float)sc_h;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sc_f   = sg_max[0];
    const float inv_sc = 1.0f / sc_f;

    // Pass 2: each SG handles 1 complete 256-element group (16 lanes x 16 elems = 256 -> 0 barriers!)
    for (int g = sg; g < G; g += 16) {
        const size_t k_off = ((size_t)g << 8) + ((size_t)lane << 4);
        const global uint4* xp = (const global uint4*)(xr + k_off);
        const float8 a0 = mg_unpack_bf16_8(xp[0]);
        const float8 a1 = mg_unpack_bf16_8(xp[1]);
        int lsum = 0;
        uint4 qpk;
        qpk.x = mg_quant4_pack(a0.s0, a0.s1, a0.s2, a0.s3, inv_sc, &lsum);
        qpk.y = mg_quant4_pack(a0.s4, a0.s5, a0.s6, a0.s7, inv_sc, &lsum);
        qpk.z = mg_quant4_pack(a1.s0, a1.s1, a1.s2, a1.s3, inv_sc, &lsum);
        qpk.w = mg_quant4_pack(a1.s4, a1.s5, a1.s6, a1.s7, inv_sc, &lsum);
        *(global uint4*)(dr + k_off) = qpk;
        const int gsum = sub_group_reduce_add(lsum);
        if (lane == 0) x_gsum_T[(size_t)g * (size_t)M + (size_t)m] = (float)gsum * sc_f;
    }
}

// ============================================================================================================
// 18-20. DFlash-2 Assistant Kernels (Grouped Conv taps=2, Learned-Weight QK-Norm+RoPE, Bidirectional Attn)
// ============================================================================================================

// 18. DFlashGroupedConv (taps=2):
//       out[m, ch] = (base[side,0,ch] + delta[m, side*2+0, ch/G]) * x[m,ch]
//                  + ((m % block_size >= 1) ? (base[side,1,ch] + delta[m, side*2+1, ch/G]) * x[m-1,ch] : 0)
// Grid: (ceil(D / 256), M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_dflash_grouped_conv_bf16(
    const global ushort* restrict x,
    const global ushort* restrict delta,
    const global ushort* restrict base_k,
    global ushort*       restrict out,
    const int M, const int D, const int block_size,
    const int group_size, const int side
) {
    const int ch = (int)get_global_id(0);
    const int m  = (int)get_group_id(1);
    if (ch >= D || m >= M) return;

    const int n_groups = D / group_size;
    const int g = ch / group_size;

    const size_t b0_off = ((size_t)side * 2ULL + 0ULL) * (size_t)D + (size_t)ch;
    const size_t d0_off = (((size_t)m * 2ULL + (size_t)side) * 2ULL + 0ULL) * (size_t)n_groups + (size_t)g;
    const float c0 = mg_bf2f(base_k[b0_off]) + mg_bf2f(delta[d0_off]);
    float acc = c0 * mg_bf2f(x[(size_t)m * (size_t)D + (size_t)ch]);

    const bool has_prev = (block_size > 0) ? ((m % block_size) >= 1) : (m >= 1);
    if (has_prev) {
        const size_t b1_off = ((size_t)side * 2ULL + 1ULL) * (size_t)D + (size_t)ch;
        const size_t d1_off = (((size_t)m * 2ULL + (size_t)side) * 2ULL + 1ULL) * (size_t)n_groups + (size_t)g;
        const float c1 = mg_bf2f(base_k[b1_off]) + mg_bf2f(delta[d1_off]);
        acc = fma(c1, mg_bf2f(x[(size_t)(m - 1) * (size_t)D + (size_t)ch]), acc);
    }
    out[(size_t)m * (size_t)D + (size_t)ch] = mg_f2bf(acc);
}

// 19. DFlash-2 Qwen3-style learned-weight Q/K RMSNorm + half-split RoPE (in-place on Q and K).
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_dflash_qk_norm_rope_bf16(
    global ushort*       restrict Q,
    global ushort*       restrict K,
    const global ushort* restrict q_w,
    const global ushort* restrict k_w,
    const int M, const int H_q, const int H_kv, const int D,
    const int pos0, const float rope_theta, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid    = (int)get_local_id(0);
    const int sg     = tid >> 4;
    const int lane   = tid & 15;
    const int half_d = D >> 1;
    const int pos    = pos0 + m;
    const bool is_q  = (h_idx < H_q);

    global ushort* row = is_q
        ? (Q + ((size_t)m * (size_t)H_q  + (size_t)h_idx) * (size_t)D)
        : (K + ((size_t)m * (size_t)H_kv + (size_t)(h_idx - H_q)) * (size_t)D);
    const global ushort* nw = is_q ? q_w : k_w;

    float sum2 = 0.0f;
    for (int i = tid; i < half_d; i += 64) {
        const float x0 = mg_bf2f(row[i]);
        const float x1 = mg_bf2f(row[i + half_d]);
        sum2 = fma(x0, x0, fma(x1, x1, sum2));
    }
    local float sg_red[4];
    const float sgs = sub_group_reduce_add(sum2);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
    const float inv = rsqrt(tot / (float)D + eps);

    for (int i = tid; i < half_d; i += 64) {
        const float x0 = mg_bf2f(row[i])          * inv * mg_bf2f(nw[i]);
        const float x1 = mg_bf2f(row[i + half_d]) * inv * mg_bf2f(nw[i + half_d]);
        const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
        const float ang = (float)pos * inv_freq;
        const float c = cos(ang);
        const float s = sin(ang);
        row[i]          = mg_f2bf(fma(x0, c, -x1 * s));
        row[i + half_d] = mg_f2bf(fma(x1, c,  x0 * s));
    }
}

// 20. Wave-6 Cooperative SLM Split-KV DFlash-2 Bidirectional Attention Stage 1 (is_causal=false, D=128, 128-GRF, 0 B spill!).
//     16 SGs cooperatively load 16 KV tokens into 8 KiB SLM and share across all G Q-heads x 4 draft rows!
//     Consumed by mg_gqa_splitkv_s2_bf16 -> slashes 64K/128K DFlash-2 attention GDDR6 reads by up to 64x!
// Grid: (H_kv, n_splits, ceil(B / 4)), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_dflash_bidir_attn_slm_s1_d128(
    const global ushort* restrict Q,
    const global ushort* restrict K_ctx,
    const global ushort* restrict V_ctx,
    const global ushort* restrict K_blk,
    const global ushort* restrict V_blk,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const int B, const int ctx_len, const int ring_cap, const int ctx_start,
    const int H_q, const int H_kv, const float attn_scale, const int n_splits
) {
    const int hkv    = (int)get_group_id(0);
    const int sp     = (int)get_group_id(1);
    const int b_base = (int)get_group_id(2) * 4;
    if (hkv >= H_kv || sp >= n_splits || b_base >= B) return;

    const int b_cnt    = min(4, B - b_base);
    const int sg       = (int)get_sub_group_id();       // 0..15
    const int lane     = (int)get_sub_group_local_id(); // 0..15
    const int G        = H_q / H_kv;
    const bool q_active = (sg < G);
    const int hq       = hkv * G + sg;

    const int tot_keys = ctx_len + B;
    const int chunk    = (tot_keys + n_splits - 1) / n_splits;
    const int sp_start = sp * chunk;
    const int sp_end   = min(tot_keys, sp_start + chunk);

    float8 ov0 = (float8)(0.0f), ov1 = (float8)(0.0f), ov2 = (float8)(0.0f), ov3 = (float8)(0.0f);
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

    local uint4 sm_k[16][16];
    local uint4 sm_v[16][16];

    if (sp_start < sp_end) {
        uint4 qpk0 = (uint4)(0u), qpk1 = (uint4)(0u), qpk2 = (uint4)(0u), qpk3 = (uint4)(0u);
        if (q_active) {
            const size_t q_row_stride = (size_t)H_q * 128ULL;
            const global ushort* qb = Q + ((size_t)b_base * (size_t)H_q + (size_t)hq) * 128ULL;
            qpk0 = ((const global uint4*)(qb))[lane];
            if (b_cnt > 1) qpk1 = ((const global uint4*)(qb + 1ULL * q_row_stride))[lane];
            if (b_cnt > 2) qpk2 = ((const global uint4*)(qb + 2ULL * q_row_stride))[lane];
            if (b_cnt > 3) qpk3 = ((const global uint4*)(qb + 3ULL * q_row_stride))[lane];
        }

        for (int t0 = sp_start; t0 < sp_end; t0 += 16) {
            const int idx = t0 + sg;
            if (idx < sp_end) {
                if (idx < ctx_len) {
                    const int raw_pos = ctx_start + idx;
                    const int sl = (ring_cap > 0) ? (raw_pos % ring_cap) : raw_pos;
                    const size_t off = ((size_t)sl * (size_t)H_kv + (size_t)hkv) * 128ULL;
                    sm_k[sg][lane] = ((const global uint4*)(K_ctx + off))[lane];
                    sm_v[sg][lane] = ((const global uint4*)(V_ctx + off))[lane];
                } else {
                    const int bi = idx - ctx_len;
                    const size_t off = ((size_t)bi * (size_t)H_kv + (size_t)hkv) * 128ULL;
                    sm_k[sg][lane] = ((const global uint4*)(K_blk + off))[lane];
                    sm_v[sg][lane] = ((const global uint4*)(V_blk + off))[lane];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (q_active) {
                const int valid_t = min(16, sp_end - t0);
                #pragma unroll 1
                for (int ti = 0; ti < valid_t; ++ti) {
                    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
                    {
                        const uint4 kp = sm_k[ti][lane];
                        const float8 kf = (float8)(
                            as_float((kp.x & 0xFFFFu) << 16), as_float(kp.x & 0xFFFF0000u),
                            as_float((kp.y & 0xFFFFu) << 16), as_float(kp.y & 0xFFFF0000u),
                            as_float((kp.z & 0xFFFFu) << 16), as_float(kp.z & 0xFFFF0000u),
                            as_float((kp.w & 0xFFFFu) << 16), as_float(kp.w & 0xFFFF0000u)
                        );
                        sc0 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk0) * attn_scale, kf));
                        if (b_cnt > 1) sc1 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk1) * attn_scale, kf));
                        if (b_cnt > 2) sc2 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk2) * attn_scale, kf));
                        if (b_cnt > 3) sc3 = sub_group_reduce_add(mg_dot_f8_f8(mg_unpack_bf16_8(qpk3) * attn_scale, kf));
                    }
                    {
                        const float8 vf = mg_unpack_bf16_8(sm_v[ti][lane]);
                        {
                            const float nm = fmax(m0, sc0);
                            const float al = native_exp2((m0 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc0 - nm) * MG_LOG2E);
                            ov0 = fma(ov0, (float8)(al), vf * be);
                            l0  = fma(l0, al, be);
                            m0  = nm;
                        }
                        if (b_cnt > 1) {
                            const float nm = fmax(m1, sc1);
                            const float al = native_exp2((m1 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc1 - nm) * MG_LOG2E);
                            ov1 = fma(ov1, (float8)(al), vf * be);
                            l1  = fma(l1, al, be);
                            m1  = nm;
                        }
                        if (b_cnt > 2) {
                            const float nm = fmax(m2, sc2);
                            const float al = native_exp2((m2 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc2 - nm) * MG_LOG2E);
                            ov2 = fma(ov2, (float8)(al), vf * be);
                            l2  = fma(l2, al, be);
                            m2  = nm;
                        }
                        if (b_cnt > 3) {
                            const float nm = fmax(m3, sc3);
                            const float al = native_exp2((m3 - nm) * MG_LOG2E);
                            const float be = native_exp2((sc3 - nm) * MG_LOG2E);
                            ov3 = fma(ov3, (float8)(al), vf * be);
                            l3  = fma(l3, al, be);
                            m3  = nm;
                        }
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (q_active) {
        const size_t ps_row_stride = (size_t)H_q * (size_t)n_splits;
        const size_t ps0 = ((size_t)b_base * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            part_m[ps0] = m0; part_l[ps0] = l0;
            if (b_cnt > 1) { part_m[ps0 + 1ULL * ps_row_stride] = m1; part_l[ps0 + 1ULL * ps_row_stride] = l1; }
            if (b_cnt > 2) { part_m[ps0 + 2ULL * ps_row_stride] = m2; part_l[ps0 + 2ULL * ps_row_stride] = l2; }
            if (b_cnt > 3) { part_m[ps0 + 3ULL * ps_row_stride] = m3; part_l[ps0 + 3ULL * ps_row_stride] = l3; }
        }
        vstore8(ov0, 0, part_o + ps0 * 128ULL + (size_t)lane * 8ULL);
        if (b_cnt > 1) vstore8(ov1, 0, part_o + (ps0 + 1ULL * ps_row_stride) * 128ULL + (size_t)lane * 8ULL);
        if (b_cnt > 2) vstore8(ov2, 0, part_o + (ps0 + 2ULL * ps_row_stride) * 128ULL + (size_t)lane * 8ULL);
        if (b_cnt > 3) vstore8(ov3, 0, part_o + (ps0 + 3ULL * ps_row_stride) * 128ULL + (size_t)lane * 8ULL);
    }
}

// ============================================================================================================
// 21-22. TP2 P2P Add, Single-Pass GPU Top-64 Logit Extraction, Add / Copy / Tap Packing Helpers
// ============================================================================================================

// 21a. Fast TP2 P2P BF16 elementwise add: dst[i] += peer_buf[i] (host-relay fallback).
// Grid: (ceil(n / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_add_bf16(
    global ushort*       restrict dst,
    const global ushort* restrict peer_buf,
    const int n
) {
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    dst[i] = mg_f2bf(mg_bf2f(dst[i]) + mg_bf2f(peer_buf[i]));
}

// 21e. Zero-Host-Sync Small-M (M <= 16) TP2 P2P BF16 AllReduce (exact ordered add rank==0 ? a+b : b+a).
//      Modeled verbatim on verified nc_tp2_ar_bf16; H must be multiple of 8 (6656).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_p2p_bf16(
    global ushort*      restrict buf,
    global const ulong* restrict peer_bufs,
    global const ulong* restrict peer_flags,
    global uint*        restrict sync,
    const int rank, const int M, const int H, const int slot_stride
) {
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int  bail_slm;
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep   = ep_slm;
    const uint slot = ep & 1u;
    const int n_vec = H >> 3;
    const long row_off  = (long)m * (long)H;
    const long slot_off = (long)slot * (long)slot_stride;
    global const uint4* src_v = (global const uint4*)(buf + row_off);
    global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);
    for (int v = lid; v < n_vec; v += 256) pdst[v] = src_v[v];

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* cnt = (volatile global atomic_uint*)(sync + 8);
        const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == (int)get_num_groups(0) - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
            sync[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        }
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        uint spins = 0u;
        while ((int)(atomic_load_explicit(&mf[peer], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; bail = 1; break; }
        }
        bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (bail_slm) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    global const uint4* recv_v = (global const uint4*)(((global ushort*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off);
    global uint4* out_v = (global uint4*)(buf + row_off);
    for (int v = lid; v < n_vec; v += 256) {
        const ushort8 a = as_ushort8(src_v[v]);
        const ushort8 b = as_ushort8(recv_v[v]);
        ushort8 s;
        if (rank == 0) {
            s = (ushort8)(mg_f2bf(mg_bf2f(a.s0) + mg_bf2f(b.s0)), mg_f2bf(mg_bf2f(a.s1) + mg_bf2f(b.s1)),
                          mg_f2bf(mg_bf2f(a.s2) + mg_bf2f(b.s2)), mg_f2bf(mg_bf2f(a.s3) + mg_bf2f(b.s3)),
                          mg_f2bf(mg_bf2f(a.s4) + mg_bf2f(b.s4)), mg_f2bf(mg_bf2f(a.s5) + mg_bf2f(b.s5)),
                          mg_f2bf(mg_bf2f(a.s6) + mg_bf2f(b.s6)), mg_f2bf(mg_bf2f(a.s7) + mg_bf2f(b.s7)));
        } else {
            s = (ushort8)(mg_f2bf(mg_bf2f(b.s0) + mg_bf2f(a.s0)), mg_f2bf(mg_bf2f(b.s1) + mg_bf2f(a.s1)),
                          mg_f2bf(mg_bf2f(b.s2) + mg_bf2f(a.s2)), mg_f2bf(mg_bf2f(b.s3) + mg_bf2f(a.s3)),
                          mg_f2bf(mg_bf2f(b.s4) + mg_bf2f(a.s4)), mg_f2bf(mg_bf2f(b.s5) + mg_bf2f(a.s5)),
                          mg_f2bf(mg_bf2f(b.s6) + mg_bf2f(a.s6)), mg_f2bf(mg_bf2f(b.s7) + mg_bf2f(a.s7)));
        }
        out_v[v] = as_uint4(s);
    }
}

// 21f. Single-thread cross-GPU P2P barrier for large-M prefill chunks (M > 16).
// Grid: (1, 1, 1), Local: (1, 1, 1)
kernel void mg_tp2_barrier_peer(
    global const ulong* restrict peer_flags,
    global uint*        restrict sync,
    const int rank
) {
    if (get_global_id(0) != 0) return;
    const int peer = 1 - rank;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
    const uint ep = ++sync[0];
    volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
    atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
    volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
    uint spins = 0u;
    while ((int)(atomic_load_explicit(&mf[peer], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
        if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; return; }
    }
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
}

// 21g. Large-M TP2 INT8 Per-Row Symmetric Quantized Pack (2x less PCIe P2P traffic!; handles H=6656 -> n16=416).
//      Writes INT8 bytes to dst[m*H .. +H-1] and FP32 row scale to ((global float*)(dst + sc_off))[m],
//      where sc_off = (((long)total_M * H + 15L) & ~15L). H must be multiple of 16.
// Grid: (total_M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_pack_i8_p2p(
    global const ushort* restrict src,
    global uchar*        restrict dst,
    const int total_M, const int H
) {
    const int m   = (int)get_group_id(0);
    if (m >= total_M) return;
    const int lid = (int)get_local_id(0);
    const int n16 = H >> 4;
    global const ushort* srow = src + (long)m * (long)H;
    global uint4* dst16 = (global uint4*)(dst + (long)m * (long)H);
    const long sc_off = (((long)total_M * (long)H + 15L) & ~15L);

    float amax = 0.0f;
    for (int i = lid; i < n16; i += 256) {
        const int d = i << 4;
        const float8 a = mg_unpack_bf16_8(*(global const uint4*)(srow + d));
        const float8 b = mg_unpack_bf16_8(*(global const uint4*)(srow + d + 8));
        const float ma = fmax(fmax(fmax(fabs(a.s0), fabs(a.s1)), fmax(fabs(a.s2), fabs(a.s3))),
                              fmax(fmax(fabs(a.s4), fabs(a.s5)), fmax(fabs(a.s6), fabs(a.s7))));
        const float mb = fmax(fmax(fmax(fabs(b.s0), fabs(b.s1)), fmax(fabs(b.s2), fabs(b.s3))),
                              fmax(fmax(fabs(b.s4), fabs(b.s5)), fmax(fabs(b.s6), fabs(b.s7))));
        amax = fmax(amax, fmax(ma, mb));
    }

    local float sg_max[16];
    const float sm = sub_group_reduce_max(amax);
    if (get_sub_group_local_id() == 0) sg_max[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float gm = sub_group_reduce_max(sg_max[lid]);
        if (lid == 0) sg_max[0] = gm;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float gmax   = sg_max[0];
    const float sc     = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
    const float inv_sc = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (lid == 0) ((global float*)(dst + sc_off))[m] = sc;

    for (int i = lid; i < n16; i += 256) {
        const int d = i << 4;
        const float8 a = mg_unpack_bf16_8(*(global const uint4*)(srow + d));
        const float8 b = mg_unpack_bf16_8(*(global const uint4*)(srow + d + 8));
        int dummy = 0;
        const uint p0 = mg_quant4_pack(a.s0, a.s1, a.s2, a.s3, inv_sc, &dummy);
        const uint p1 = mg_quant4_pack(a.s4, a.s5, a.s6, a.s7, inv_sc, &dummy);
        const uint p2 = mg_quant4_pack(b.s0, b.s1, b.s2, b.s3, inv_sc, &dummy);
        const uint p3 = mg_quant4_pack(b.s4, b.s5, b.s6, b.s7, inv_sc, &dummy);
        dst16[i] = (uint4)(p0, p1, p2, p3);
    }
}

// 21h. Large-M TP2 INT8 Per-Row Dequant + In-Place BF16 Add from my_slot (vectorized uint4 = 16B loads!).
// Grid: (total_M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_unpack_add_i8(
    global ushort*      restrict buf,
    global const uchar* restrict my_slot,
    const int total_M, const int H
) {
    const int m   = (int)get_group_id(0);
    if (m >= total_M) return;
    const int lid = (int)get_local_id(0);
    const long sc_off = (((long)total_M * (long)H + 15L) & ~15L);
    const float sc = ((global const float*)(my_slot + sc_off))[m];
    global ushort*     arow = buf + (long)m * (long)H;
    global const char* qrow = (global const char*)(my_slot + (long)m * (long)H);
    const int n16 = H >> 4;
    for (int i = lid; i < n16; i += 256) {
        const int d = i << 4;
        const char16 q = vload16(0, qrow + d);
        global uint4* ap = (global uint4*)(arow + d);
        const float8 a0 = mg_unpack_bf16_8(ap[0]);
        const float8 a1 = mg_unpack_bf16_8(ap[1]);
        const float8 o0 = (float8)(
            a0.s0 + (float)q.s0 * sc, a0.s1 + (float)q.s1 * sc,
            a0.s2 + (float)q.s2 * sc, a0.s3 + (float)q.s3 * sc,
            a0.s4 + (float)q.s4 * sc, a0.s5 + (float)q.s5 * sc,
            a0.s6 + (float)q.s6 * sc, a0.s7 + (float)q.s7 * sc);
        const float8 o1 = (float8)(
            a1.s0 + (float)q.s8 * sc, a1.s1 + (float)q.s9 * sc,
            a1.s2 + (float)q.sa * sc, a1.s3 + (float)q.sb * sc,
            a1.s4 + (float)q.sc * sc, a1.s5 + (float)q.sd * sc,
            a1.s6 + (float)q.se * sc, a1.s7 + (float)q.sf * sc);
        ap[0] = mg_pack_bf16_8(o0);
        ap[1] = mg_pack_bf16_8(o1);
    }
}

// Bit-exact fusion of mg_tp2_ar_unpack_add_i8 + mg_post_norm_add_pre_norm_bf16 for TP=2 prefill (D <= 8192, D % 16 == 0).
// Supports sliced P2P INT8 buffers (sm rows per slice, slice_bytes stride) in a single M-WG launch.
// Eliminates writing/re-reading sub_out and re-reading residual (22.5 GB saved per 4K Muse prefill).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void mg_tp2_ar_unpack_add_i8_post_pre_norm_bf16(
    global ushort*       restrict residual,
    const global ushort* restrict sub_out,
    const global uchar*  restrict my_slot,
    const global ushort* restrict post_w,
    const global ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    const int M, const int D, const int sm, const long slice_bytes,
    const float post_eps, const float pre_eps
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int tid = (int)get_local_id(0);

    const int si = m / sm;
    const int lm = m - si * sm;
    const global uchar* sbase = my_slot + (long)si * slice_bytes;
    const long sc_off = (((long)sm * (long)D + 15L) & ~15L);
    const float sc = ((const global float*)(sbase + sc_off))[lm];

    const global ushort* sr = sub_out  + (size_t)m * (size_t)D;
    const global char*   qr = (const global char*)(sbase + (long)lm * (long)D);
    global ushort*       rr = residual + (size_t)m * (size_t)D;
    global ushort*       nr = norm_out + (size_t)m * (size_t)D;

    const int n16 = D >> 4;
    const int n8  = D >> 3;
    local uint4 slm_u[1024]; // 16 KiB SLM for D <= 8192

    // Step 1: Unpack peer INT8 + add local sub_out -> BF16 in SLM (0 global writes to sub_out!)
    for (int i = tid; i < n16; i += 256) {
        const int d = i << 4;
        const char16 q = vload16(0, qr + d);
        const global uint4* ap = (const global uint4*)(sr + d);
        const float8 a0 = mg_unpack_bf16_8(ap[0]);
        const float8 a1 = mg_unpack_bf16_8(ap[1]);
        const float8 o0 = (float8)(
            a0.s0 + (float)q.s0 * sc, a0.s1 + (float)q.s1 * sc,
            a0.s2 + (float)q.s2 * sc, a0.s3 + (float)q.s3 * sc,
            a0.s4 + (float)q.s4 * sc, a0.s5 + (float)q.s5 * sc,
            a0.s6 + (float)q.s6 * sc, a0.s7 + (float)q.s7 * sc);
        const float8 o1 = (float8)(
            a1.s0 + (float)q.s8 * sc, a1.s1 + (float)q.s9 * sc,
            a1.s2 + (float)q.sa * sc, a1.s3 + (float)q.sb * sc,
            a1.s4 + (float)q.sc * sc, a1.s5 + (float)q.sd * sc,
            a1.s6 + (float)q.se * sc, a1.s7 + (float)q.sf * sc);
        slm_u[i * 2]     = mg_pack_bf16_8(o0);
        slm_u[i * 2 + 1] = mg_pack_bf16_8(o1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 1: RMS of summed sub_out from SLM (exact same thread/iteration order as mg_post_norm_add_pre_norm_bf16!)
    float sum2_s = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const float8 v = mg_unpack_bf16_8(slm_u[i]);
        sum2_s = fma(v.s0, v.s0, fma(v.s1, v.s1, fma(v.s2, v.s2, fma(v.s3, v.s3, sum2_s))));
        sum2_s = fma(v.s4, v.s4, fma(v.s5, v.s5, fma(v.s6, v.s6, fma(v.s7, v.s7, sum2_s))));
    }
    local float sg_red[16];
    local float sg_res[2];
    float sgs = sub_group_reduce_add(sum2_s);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_res[0] = rsqrt(tot / (float)D + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    // Pass 2: r = residual + centered_rmsnorm(sub_out), write residual + cache in SLM, accumulate RMS of r
    global uint4*       rv  = (global uint4*)rr;
    const global uint4* pwv = (const global uint4*)post_w;
    const global uint4* prw = (const global uint4*)pre_w;
    global uint4*       nv  = (global uint4*)nr;
    float sum2_r = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const float8 u   = mg_unpack_bf16_8(slm_u[i]);
        const float8 pw  = mg_unpack_bf16_8(pwv[i]);
        const float8 rv0 = mg_unpack_bf16_8(rv[i]);
        const float8 r = (float8)(
            mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
            mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
            mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
            mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
            mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
            mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
            mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
            mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
        );
        const uint4 rp = mg_pack_bf16_8(r);
        rv[i] = rp;
        slm_u[i] = rp;
        sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
        sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
    }

    sgs = sub_group_reduce_add(sum2_r);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_res[1] = rsqrt(tot / (float)D + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    // Pass 3: norm_out = centered_rmsnorm(residual, pre_w, pre_eps) from SLM
    for (int i = tid; i < n8; i += 256) {
        const float8 r  = mg_unpack_bf16_8(slm_u[i]);
        const float8 pw = mg_unpack_bf16_8(prw[i]);
        const float8 o  = r * inv_pre * ((float8)(1.0f) + pw);
        nv[i] = mg_pack_bf16_8(o);
    }
}

// Register-only bitonic top-64 helpers (value descending, index ascending; non-finite -> -INF).
inline bool mg_tk_better(const float av, const int ai, const float bv, const int bi) {
    return av > bv || (av == bv && ai < bi);
}

inline void mg_tk_stage(float v[4], int ix[4], const int k, const int d, const int lane) {
    if (d >= 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float ov = sub_group_shuffle_xor(v[j], d >> 2);
            const int   oi = sub_group_shuffle_xor(ix[j], d >> 2);
            const int p = 4 * lane + j;
            const bool keep_better = ((p & d) == 0) == ((p & k) == 0);
            const bool take = keep_better ? mg_tk_better(ov, oi, v[j], ix[j]) : mg_tk_better(v[j], ix[j], ov, oi);
            if (take) { v[j] = ov; ix[j] = oi; }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((j & d) == 0) {
                const int q = j | d;
                const bool desc = ((4 * lane + j) & k) == 0;
                const bool swap = desc ? mg_tk_better(v[q], ix[q], v[j], ix[j]) : mg_tk_better(v[j], ix[j], v[q], ix[q]);
                if (swap) {
                    const float tv = v[j]; v[j] = v[q]; v[q] = tv;
                    const int   ti = ix[j]; ix[j] = ix[q]; ix[q] = ti;
                }
            }
        }
    }
}

inline void mg_tk_clean64(float v[4], int ix[4], const int lane) {
    mg_tk_stage(v, ix, 64, 32, lane); mg_tk_stage(v, ix, 64, 16, lane); mg_tk_stage(v, ix, 64, 8, lane);
    mg_tk_stage(v, ix, 64, 4, lane);  mg_tk_stage(v, ix, 64, 2, lane);  mg_tk_stage(v, ix, 64, 1, lane);
}

inline void mg_tk_sort64(float v[4], int ix[4], const int lane) {
    mg_tk_stage(v, ix, 2, 1, lane);
    mg_tk_stage(v, ix, 4, 2, lane);   mg_tk_stage(v, ix, 4, 1, lane);
    mg_tk_stage(v, ix, 8, 4, lane);   mg_tk_stage(v, ix, 8, 2, lane);   mg_tk_stage(v, ix, 8, 1, lane);
    mg_tk_stage(v, ix, 16, 8, lane);  mg_tk_stage(v, ix, 16, 4, lane);  mg_tk_stage(v, ix, 16, 2, lane);
    mg_tk_stage(v, ix, 16, 1, lane);
    mg_tk_stage(v, ix, 32, 16, lane); mg_tk_stage(v, ix, 32, 8, lane);  mg_tk_stage(v, ix, 32, 4, lane);
    mg_tk_stage(v, ix, 32, 2, lane);  mg_tk_stage(v, ix, 32, 1, lane);
    mg_tk_clean64(v, ix, lane);
}

inline void mg_tk_merge64(float av[4], int ai[4], const float bv[4], const int bi[4], const int lane) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float rv = sub_group_shuffle_xor(bv[3 - j], 15);
        const int   ri = sub_group_shuffle_xor(bi[3 - j], 15);
        if (mg_tk_better(rv, ri, av[j], ai[j])) { av[j] = rv; ai[j] = ri; }
    }
    mg_tk_clean64(av, ai, lane);
}

// 21b. Single-pass GPU exact top-64 (sorted descending; out_ids[m*64+0] is exact argmax, 0 full-vocab D2H!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_argmax_top64_f32(
    const global float* restrict logits,
    global int*         restrict out_ids,
    global float*       restrict out_vals,
    const int M, const int V
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const global float* row = logits + (size_t)m * (size_t)V;

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }

    for (int b0 = sg * 64; b0 < V; b0 += 16 * 64) {
        const int i0 = b0 + 4 * lane;
        float bv[4];
        int   bi[4];
        if (i0 + 3 < V) {
            const float4 x = vload4(0, row + i0);
            bv[0] = x.s0; bv[1] = x.s1; bv[2] = x.s2; bv[3] = x.s3;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = (i0 + j < V) ? row[i0 + j] : -INFINITY;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            bi[j] = i0 + j;
            if (!isfinite(bv[j])) bv[j] = -INFINITY;
        }
        const float tv = sub_group_broadcast(lv[3], 15);
        const int   ti = sub_group_broadcast(li[3], 15);
        const bool enters = mg_tk_better(bv[0], bi[0], tv, ti) || mg_tk_better(bv[1], bi[1], tv, ti) ||
                            mg_tk_better(bv[2], bi[2], tv, ti) || mg_tk_better(bv[3], bi[3], tv, ti);
        if (sub_group_any(enters)) {
            mg_tk_sort64(bv, bi, lane);
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
    }

    local float s_v[8][64];
    local int   s_i[8][64];
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_v[sg >> 1][4 * lane + j] = lv[j];
                s_i[sg >> 1][4 * lane + j] = li[j];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            float bv[4];
            int   bi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bv[j] = s_v[src][4 * lane + j];
                bi[j] = s_i[src][4 * lane + j];
            }
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sg == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = 4 * lane + j;
            out_vals[(size_t)m * 64ULL + (size_t)p] = lv[j];
            out_ids[(size_t)m * 64ULL + (size_t)p]  = (lv[j] > -INFINITY) ? li[j] : 0;
        }
    }
}

// 21c. 2-Stage Parallel Top-64 Stage 1: splits vocab V across n_parts WGs per row (e.g. n_parts=32 -> all Xe-cores!).
//      Writes sorted 64 (id, val) per (m, p) preserving INT_MAX sentinels for exact tie-breaking parity with mg_argmax_top64_f32.
// Grid: (n_parts, M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_top64_s1_f32(
    const global float* restrict logits,
    global int*         restrict part_ids,
    global float*       restrict part_vals,
    const int M, const int V, const int n_parts
) {
    const int p = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    if (p >= n_parts || m >= M) return;
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const global float* row = logits + (size_t)m * (size_t)V;

    const int n_blocks = (V + 63) >> 6;
    const int b_per_p  = (n_blocks + n_parts - 1) / n_parts;
    const int p_start  = min(V, p * b_per_p * 64);
    const int p_end    = min(V, (p + 1) * b_per_p * 64);

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }

    for (int b0 = p_start + sg * 64; b0 < p_end; b0 += 16 * 64) {
        const int i0 = b0 + 4 * lane;
        float bv[4];
        int   bi[4];
        if (i0 + 3 < p_end) {
            const float4 x = vload4(0, row + i0);
            bv[0] = x.s0; bv[1] = x.s1; bv[2] = x.s2; bv[3] = x.s3;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bi[j] = i0 + j;
                if (!isfinite(bv[j])) bv[j] = -INFINITY;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (i0 + j < p_end) {
                    const float v = row[i0 + j];
                    bv[j] = isfinite(v) ? v : -INFINITY;
                    bi[j] = i0 + j;
                } else {
                    bv[j] = -INFINITY;
                    bi[j] = INT_MAX;
                }
            }
        }
        const float tv = sub_group_broadcast(lv[3], 15);
        const int   ti = sub_group_broadcast(li[3], 15);
        const bool enters = mg_tk_better(bv[0], bi[0], tv, ti) || mg_tk_better(bv[1], bi[1], tv, ti) ||
                            mg_tk_better(bv[2], bi[2], tv, ti) || mg_tk_better(bv[3], bi[3], tv, ti);
        if (sub_group_any(enters)) {
            mg_tk_sort64(bv, bi, lane);
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
    }

    local float s_v[8][64];
    local int   s_i[8][64];
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_v[sg >> 1][4 * lane + j] = lv[j];
                s_i[sg >> 1][4 * lane + j] = li[j];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            float bv[4];
            int   bi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bv[j] = s_v[src][4 * lane + j];
                bi[j] = s_i[src][4 * lane + j];
            }
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sg == 0) {
        const size_t base = ((size_t)m * (size_t)n_parts + (size_t)p) * 64ULL;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = 4 * lane + j;
            part_vals[base + (size_t)pos] = lv[j];
            part_ids[base + (size_t)pos]  = li[j];
        }
    }
}

// 21d. 2-Stage Parallel Top-64 Stage 2: merges n_parts sorted partial top-64 blocks into exact global top-64.
//      Bit-identical to single-stage mg_argmax_top64_f32 (higher val, lower idx tie-breaking).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_top64_s2_f32(
    const global int*   restrict part_ids,
    const global float* restrict part_vals,
    global int*         restrict out_ids,
    global float*       restrict out_vals,
    const int M, const int n_parts
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }

    for (int p = sg; p < n_parts; p += 16) {
        const size_t base = ((size_t)m * (size_t)n_parts + (size_t)p) * 64ULL + (size_t)(4 * lane);
        const float4 xv = vload4(0, part_vals + base);
        const int4   xi = vload4(0, part_ids  + base);
        float bv[4];
        int   bi[4];
        bv[0] = xv.s0; bv[1] = xv.s1; bv[2] = xv.s2; bv[3] = xv.s3;
        bi[0] = xi.s0; bi[1] = xi.s1; bi[2] = xi.s2; bi[3] = xi.s3;
        if (p == sg) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { lv[j] = bv[j]; li[j] = bi[j]; }
        } else {
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
    }

    local float s_v[8][64];
    local int   s_i[8][64];
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_v[sg >> 1][4 * lane + j] = lv[j];
                s_i[sg >> 1][4 * lane + j] = li[j];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            float bv[4];
            int   bi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bv[j] = s_v[src][4 * lane + j];
                bi[j] = s_i[src][4 * lane + j];
            }
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sg == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = 4 * lane + j;
            out_vals[(size_t)m * 64ULL + (size_t)pos] = lv[j];
            out_ids[(size_t)m * 64ULL + (size_t)pos]  = (lv[j] > -INFINITY) ? li[j] : 0;
        }
    }
}

// 21e. Strided 2-Stage Parallel Top-64 Stage 1: reads padded rows (stride_in >= V) directly so EXL3 lm_head
//      skips the full-vocab mg_logit_scale_softcap_f32 copy pass on top64-only verify/decode steps.
// Grid: (n_parts, M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_top64_s1_strided_f32(
    const global float* restrict logits,
    global int*         restrict part_ids,
    global float*       restrict part_vals,
    const int M, const int V, const int stride_in, const int n_parts
) {
    const int p = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    if (p >= n_parts || m >= M) return;
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const global float* row = logits + (size_t)m * (size_t)stride_in;

    const int n_blocks = (V + 63) >> 6;
    const int b_per_p  = (n_blocks + n_parts - 1) / n_parts;
    const int p_start  = min(V, p * b_per_p * 64);
    const int p_end    = min(V, (p + 1) * b_per_p * 64);

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }

    for (int b0 = p_start + sg * 64; b0 < p_end; b0 += 16 * 64) {
        const int i0 = b0 + 4 * lane;
        float bv[4];
        int   bi[4];
        if (i0 + 3 < p_end) {
            const float4 x = vload4(0, row + i0);
            bv[0] = x.s0; bv[1] = x.s1; bv[2] = x.s2; bv[3] = x.s3;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bi[j] = i0 + j;
                if (!isfinite(bv[j])) bv[j] = -INFINITY;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (i0 + j < p_end) {
                    const float v = row[i0 + j];
                    bv[j] = isfinite(v) ? v : -INFINITY;
                    bi[j] = i0 + j;
                } else {
                    bv[j] = -INFINITY;
                    bi[j] = INT_MAX;
                }
            }
        }
        const float tv = sub_group_broadcast(lv[3], 15);
        const int   ti = sub_group_broadcast(li[3], 15);
        const bool enters = mg_tk_better(bv[0], bi[0], tv, ti) || mg_tk_better(bv[1], bi[1], tv, ti) ||
                            mg_tk_better(bv[2], bi[2], tv, ti) || mg_tk_better(bv[3], bi[3], tv, ti);
        if (sub_group_any(enters)) {
            mg_tk_sort64(bv, bi, lane);
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
    }

    local float s_v[8][64];
    local int   s_i[8][64];
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_v[sg >> 1][4 * lane + j] = lv[j];
                s_i[sg >> 1][4 * lane + j] = li[j];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            float bv[4];
            int   bi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bv[j] = s_v[src][4 * lane + j];
                bi[j] = s_i[src][4 * lane + j];
            }
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sg == 0) {
        const size_t base = ((size_t)m * (size_t)n_parts + (size_t)p) * 64ULL;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = 4 * lane + j;
            part_vals[base + (size_t)pos] = lv[j];
            part_ids[base + (size_t)pos]  = li[j];
        }
    }
}

// 21f. 2-Stage Parallel Top-64 Stage 2 with fused monotonic out_mult + softcap transform on the 64 winners only.
//      Exact for out_mult > 0, softcap >= 0 (eliminates full-vocab DRAM R/W + 3.2M tanh() per verify step!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_top64_s2_scaled_f32(
    const global int*   restrict part_ids,
    const global float* restrict part_vals,
    global int*         restrict out_ids,
    global float*       restrict out_vals,
    const int M, const int n_parts,
    const float out_mult, const float softcap
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }

    for (int p = sg; p < n_parts; p += 16) {
        const size_t base = ((size_t)m * (size_t)n_parts + (size_t)p) * 64ULL + (size_t)(4 * lane);
        const float4 xv = vload4(0, part_vals + base);
        const int4   xi = vload4(0, part_ids  + base);
        float bv[4];
        int   bi[4];
        bv[0] = xv.s0; bv[1] = xv.s1; bv[2] = xv.s2; bv[3] = xv.s3;
        bi[0] = xi.s0; bi[1] = xi.s1; bi[2] = xi.s2; bi[3] = xi.s3;
        if (p == sg) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { lv[j] = bv[j]; li[j] = bi[j]; }
        } else {
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
    }

    local float s_v[8][64];
    local int   s_i[8][64];
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_v[sg >> 1][4 * lane + j] = lv[j];
                s_i[sg >> 1][4 * lane + j] = li[j];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            float bv[4];
            int   bi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bv[j] = s_v[src][4 * lane + j];
                bi[j] = s_i[src][4 * lane + j];
            }
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sg == 0) {
        const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = 4 * lane + j;
            float v = lv[j];
            if (v > -INFINITY) {
                v *= out_mult;
                if (softcap > 0.0f) v = softcap * tanh(v * inv_sc);
            }
            out_vals[(size_t)m * 64ULL + (size_t)pos] = v;
            out_ids[(size_t)m * 64ULL + (size_t)pos]  = (lv[j] > -INFINITY) ? li[j] : 0;
        }
    }
}

// 21g. General Top-64 Pair-List Merger: reduces n_pairs (val, idx) outputs from muse_xedraft_v2_head_w4_top16_m16
//      into sorted top-64 (out_ids, out_vals) per row with optional out_mult + softcap transform.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_top64_merge_pairs_f32(
    const global float* restrict in_vals,
    const global int*   restrict in_ids,
    global int*         restrict out_ids,
    global float*       restrict out_vals,
    const int M, const int n_pairs,
    const float out_mult, const float softcap
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const global float* rv = in_vals + (size_t)m * (size_t)n_pairs;
    const global int*   ri = in_ids  + (size_t)m * (size_t)n_pairs;

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }

    for (int b0 = sg * 64; b0 < n_pairs; b0 += 16 * 64) {
        const int i0 = b0 + 4 * lane;
        float bv[4];
        int   bi[4];
        if (i0 + 3 < n_pairs) {
            const float4 xv = vload4(0, rv + i0);
            const int4   xi = vload4(0, ri + i0);
            bv[0] = xv.s0; bv[1] = xv.s1; bv[2] = xv.s2; bv[3] = xv.s3;
            bi[0] = xi.s0; bi[1] = xi.s1; bi[2] = xi.s2; bi[3] = xi.s3;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!isfinite(bv[j])) { bv[j] = -INFINITY; bi[j] = INT_MAX; }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (i0 + j < n_pairs) {
                    const float v = rv[i0 + j];
                    if (isfinite(v)) { bv[j] = v; bi[j] = ri[i0 + j]; }
                    else             { bv[j] = -INFINITY; bi[j] = INT_MAX; }
                } else {
                    bv[j] = -INFINITY;
                    bi[j] = INT_MAX;
                }
            }
        }
        const float tv = sub_group_broadcast(lv[3], 15);
        const int   ti = sub_group_broadcast(li[3], 15);
        const bool enters = mg_tk_better(bv[0], bi[0], tv, ti) || mg_tk_better(bv[1], bi[1], tv, ti) ||
                            mg_tk_better(bv[2], bi[2], tv, ti) || mg_tk_better(bv[3], bi[3], tv, ti);
        if (sub_group_any(enters)) {
            mg_tk_sort64(bv, bi, lane);
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
    }

    local float s_v[8][64];
    local int   s_i[8][64];
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_v[sg >> 1][4 * lane + j] = lv[j];
                s_i[sg >> 1][4 * lane + j] = li[j];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            float bv[4];
            int   bi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bv[j] = s_v[src][4 * lane + j];
                bi[j] = s_i[src][4 * lane + j];
            }
            mg_tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sg == 0) {
        const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = 4 * lane + j;
            float v = lv[j];
            if (v > -INFINITY) {
                v *= out_mult;
                if (softcap > 0.0f) v = softcap * tanh(v * inv_sc);
            }
            out_vals[(size_t)m * 64ULL + (size_t)pos] = v;
            out_ids[(size_t)m * 64ULL + (size_t)pos]  = (lv[j] > -INFINITY) ? li[j] : 0;
        }
    }
}

// 22a. Elementwise in-place BF16 add: a[i] += b[i].
// Grid: (ceil(n / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_add_bf16(
    global ushort*       restrict a,
    const global ushort* restrict b,
    const int n
) {
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    a[i] = mg_f2bf(mg_bf2f(a[i]) + mg_bf2f(b[i]));
}

// 22b. Elementwise BF16 copy: dst[i] = src[i].
// Grid: (ceil(n / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_copy_bf16(
    global ushort*       restrict dst,
    const global ushort* restrict src,
    const int n
) {
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    dst[i] = src[i];
}

// 22c. Pack 5 target hidden taps [M, D] into dst[M, 5*D] for DFlash-2 fc projection.
// Grid: (ceil(D / 256), M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_pack_taps_bf16(
    const global ushort* restrict tap0,
    const global ushort* restrict tap1,
    const global ushort* restrict tap2,
    const global ushort* restrict tap3,
    const global ushort* restrict tap4,
    global ushort*       restrict dst,
    const int M, const int D
) {
    const int d = (int)get_global_id(0);
    const int m = (int)get_group_id(1);
    if (d >= D || m >= M) return;
    const size_t src_off = (size_t)m * (size_t)D + (size_t)d;
    const size_t dst_row = (size_t)m * 5ULL * (size_t)D + (size_t)d;
    dst[dst_row + 0ULL * (size_t)D] = tap0[src_off];
    dst[dst_row + 1ULL * (size_t)D] = tap1[src_off];
    dst[dst_row + 2ULL * (size_t)D] = tap2[src_off];
    dst[dst_row + 3ULL * (size_t)D] = tap3[src_off];
    dst[dst_row + 4ULL * (size_t)D] = tap4[src_off];
}

// ============================================================================================================
// Wave 3/4 (128-GRF): 0-ULP dp4a GEMV + Direct Register-Unpack M<=16 XMX Verify + L2-Strip Dequant + g256 INT4 ActQ
//   All fractional_q4 linear layers use transposed Wsc_T[G, N] / Woff_T[G, N] and A_gsum_T[G, M] for 100% coalescing!
// ============================================================================================================

// Hardware dp4a exact int32 dot of 16 signed int8 activations (uint4) with 16 unsigned 4-bit nibbles (uint2).
inline int mg_dp4a_q4_i8x16(uint4 av, uint2 wv) {
    const uint2 p0 = mg_q4_u32_to_i8x8(wv.x);
    const uint2 p1 = mg_q4_u32_to_i8x8(wv.y);
    int d = dot_acc_sat(as_char4(av.x), as_char4(p0.x), 0);
    d = dot_acc_sat(as_char4(av.y), as_char4(p0.y), d);
    d = dot_acc_sat(as_char4(av.z), as_char4(p1.x), d);
    d = dot_acc_sat(as_char4(av.w), as_char4(p1.y), d);
    return d;
}

// W5.1a. High-MBU 128-GRF 2 rows/SG fractional_q4 (gs=256) x INT8 dp4a GEMV -> BF16 (Wsc_T/Woff_T [G,N], A_gsum_T [G,M]).
//        Scale/offset/gsum loads + FP32 rescale run ONLY on lane 0 (16x fewer scale loads, 0-ULP exact with XMX!).
// Grid: (ceil(N / 16), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_gemv_2r_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uchar* restrict Wp,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict y,
    const int M, const int K, const int N
) {
    const int n0   = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N) return;
    const int has1 = (n0 + 1 < N);
    const int n1   = has1 ? (n0 + 1) : n0;

    const int G  = K >> 8;
    const int K2 = K >> 1;
    const global uchar* wrow0 = Wp + (size_t)n0 * (size_t)K2;
    const global uchar* wrow1 = Wp + (size_t)n1 * (size_t)K2;

    for (int m = 0; m < M; ++m) {
        const float sa = (float)A_sc[m];
        const global char* arow = A_i8 + (size_t)m * (size_t)K;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (int g = 0; g < G; ++g) {
            const size_t woff = ((size_t)g << 7) + ((size_t)lane << 3);
            const uint2 wv0 = *(const global uint2*)(wrow0 + woff);
            const uint2 wv1 = *(const global uint2*)(wrow1 + woff);
            const uint4 av  = *(const global uint4*)(arow + ((size_t)g << 8) + ((size_t)lane << 4));
            const size_t goff_n = (size_t)g * (size_t)N;
            const float gs      = A_gsum_T[(size_t)g * (size_t)M + (size_t)m];
            const float sc_w0   = (float)Wsc_T[goff_n + (size_t)n0];
            const float sc_off0 = sc_w0 * (float)Woff_T[goff_n + (size_t)n0];
            const float sc_w1   = (float)Wsc_T[goff_n + (size_t)n1];
            const float sc_off1 = sc_w1 * (float)Woff_T[goff_n + (size_t)n1];
            const int dot0  = sub_group_reduce_add(mg_dp4a_q4_i8x16(av, wv0));
            const int dot1  = sub_group_reduce_add(mg_dp4a_q4_i8x16(av, wv1));
            acc0 = fma((float)dot0 * sc_w0, sa, fma(gs, sc_off0, acc0));
            acc1 = fma((float)dot1 * sc_w1, sa, fma(gs, sc_off1, acc1));
        }
        if (lane == 0) {
            global ushort* yrow = y + (size_t)m * (size_t)N;
            yrow[n0] = mg_f2bf(acc0);
            if (has1) yrow[n1] = mg_f2bf(acc1);
        }
    }
}

// W5.1b. High-MBU 128-GRF 2 rows/SG fractional_q4 (gs=256) x INT8 dp4a LM-Head GEMV -> FP32 + softcap.
//        Lane-0 uniform scale loads + rescale -> 0-ULP bit-exact with mg_q4_xmx_m16_i8_f32!
// Grid: (ceil(N / 16), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_gemv_2r_i8_f32(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uchar* restrict Wp,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global float*       restrict y,
    const int M, const int K, const int N,
    const float out_mult, const float softcap
) {
    const int n0   = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N) return;
    const int has1 = (n0 + 1 < N);
    const int n1   = has1 ? (n0 + 1) : n0;

    const int G  = K >> 8;
    const int K2 = K >> 1;
    const global uchar* wrow0 = Wp + (size_t)n0 * (size_t)K2;
    const global uchar* wrow1 = Wp + (size_t)n1 * (size_t)K2;

    for (int m = 0; m < M; ++m) {
        const float sa = (float)A_sc[m];
        const global char* arow = A_i8 + (size_t)m * (size_t)K;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (int g = 0; g < G; ++g) {
            const size_t woff = ((size_t)g << 7) + ((size_t)lane << 3);
            const uint2 wv0 = *(const global uint2*)(wrow0 + woff);
            const uint2 wv1 = *(const global uint2*)(wrow1 + woff);
            const uint4 av  = *(const global uint4*)(arow + ((size_t)g << 8) + ((size_t)lane << 4));
            const size_t goff_n = (size_t)g * (size_t)N;
            const float gs      = A_gsum_T[(size_t)g * (size_t)M + (size_t)m];
            const float sc_w0   = (float)Wsc_T[goff_n + (size_t)n0];
            const float sc_off0 = sc_w0 * (float)Woff_T[goff_n + (size_t)n0];
            const float sc_w1   = (float)Wsc_T[goff_n + (size_t)n1];
            const float sc_off1 = sc_w1 * (float)Woff_T[goff_n + (size_t)n1];
            const int dot0  = sub_group_reduce_add(mg_dp4a_q4_i8x16(av, wv0));
            const int dot1  = sub_group_reduce_add(mg_dp4a_q4_i8x16(av, wv1));
            acc0 = fma((float)dot0 * sc_w0, sa, fma(gs, sc_off0, acc0));
            acc1 = fma((float)dot1 * sc_w1, sa, fma(gs, sc_off1, acc1));
        }
        if (lane == 0) {
            global float* yrow = y + (size_t)m * (size_t)N;
            yrow[n0] = mg_softcap(acc0, out_mult, softcap);
            if (has1) yrow[n1] = mg_softcap(acc1, out_mult, softcap);
        }
    }
}

// W5.2a. Single-Launch Direct Register-Unpack M<=16 XMX INT8 Verify GEMM -> BF16 (128-GRF, 0 B SLM, 0 barriers!).
//        Reads weights ONCE directly into registers (0-SLM beats SLM-transpose by 17 ms on B70!) with 0-ULP ndiff=0!
// Grid: (ceil(N / 64), ceil(M / 16), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_xmx_m16_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uchar* restrict Wp,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const int K2   = K >> 1;
    const global uchar* wrow = Wp + (size_t)wcol * (size_t)K2;

    const bool has_m1 = (rm0 + 8 < M);
    const float8 sa0  = mg_load_half8_bounded(A_sc + rm0, M - rm0);
    const float8 sa1  = has_m1 ? mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8)) : (float8)(0.0f);
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f);

    for (int g = 0; g < G; ++g) {
        int8 c0 = (int8)(0), c1 = (int8)(0);
        #pragma unroll 4
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint4 wq0 = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
            const uint4 wq1 = *(const global uint4*)(wrow + (((size_t)k0 + 32ULL) >> 1));
            short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab);
                a00 = as_short8(vload8(0, &ab[0]));
                a01 = as_short8(vload8(0, &ab[8]));
            }
            if (has_m1) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab);
                a10 = as_short8(vload8(0, &ab[0]));
                a11 = as_short8(vload8(0, &ab[8]));
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq0.x);
                const uint2 p1 = mg_q4_u32_to_i8x8(wq0.y);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq0.z);
                const uint2 p3 = mg_q4_u32_to_i8x8(wq0.w);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a00, b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a10, b0, c1);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq1.x);
                const uint2 p1 = mg_q4_u32_to_i8x8(wq1.y);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq1.z);
                const uint2 p3 = mg_q4_u32_to_i8x8(wq1.w);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a01, b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a11, b1, c1);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        {
            const float8 gs0 = mg_load_f8_bounded(A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0, M - rm0);
            f0 = fma(convert_float8(c0) * sc_w, sa0, fma(gs0, (float8)(sc_off), f0));
        }
        if (has_m1) {
            const float8 gs1 = mg_load_f8_bounded(A_gsum_T + (size_t)g * (size_t)M + (size_t)(rm0 + 8), M - (rm0 + 8));
            f1 = fma(convert_float8(c1) * sc_w, sa1, fma(gs1, (float8)(sc_off), f1));
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)     C[(size_t)(rm0 + r)     * (size_t)N + (size_t)col] = mg_f2bf(f0[r]);
            if (rm0 + 8 + r < M) C[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = mg_f2bf(f1[r]);
        }
    }
}

// W5.2c. Coalesced 16-row tiles for the W4A8 projection. Same arithmetic as the row-major path.
//        Wp_t16 is [N/16, K/32, 4, 16] uint32 so each 64-column step needs one contiguous 512-byte subgroup read.
// Grid: (N / 64, ceil(M / 16), 1), Local: (64, 1, 1)  (requires N % 64 == 0, K % 256 == 0)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_t16_xmx_m16_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uint*  restrict Wp_t16,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const global uint* wtile = Wp_t16 + (size_t)(n0 >> 4) * (size_t)(K >> 5) * 64ULL;

    const bool has_m1 = (rm0 + 8 < M);
    const float8 sa0  = mg_load_half8_bounded(A_sc + rm0, M - rm0);
    const float8 sa1  = has_m1 ? mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8)) : (float8)(0.0f);
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f);

    for (int g = 0; g < G; ++g) {
        int8 c0 = (int8)(0), c1 = (int8)(0);
        #pragma unroll 4
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint8 wq = intel_sub_group_block_read8(wtile + (size_t)(k0 >> 5) * 64ULL);
            short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab);
                a00 = as_short8(vload8(0, &ab[0]));
                a01 = as_short8(vload8(0, &ab[8]));
            }
            if (has_m1) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab);
                a10 = as_short8(vload8(0, &ab[0]));
                a11 = as_short8(vload8(0, &ab[8]));
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq.s0);
                const uint2 p1 = mg_q4_u32_to_i8x8(wq.s1);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq.s2);
                const uint2 p3 = mg_q4_u32_to_i8x8(wq.s3);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a00, b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a10, b0, c1);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq.s4);
                const uint2 p1 = mg_q4_u32_to_i8x8(wq.s5);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq.s6);
                const uint2 p3 = mg_q4_u32_to_i8x8(wq.s7);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a01, b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a11, b1, c1);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        {
            const float8 gs0 = mg_load_f8_bounded(A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0, M - rm0);
            f0 = fma(convert_float8(c0) * sc_w, sa0, fma(gs0, (float8)(sc_off), f0));
        }
        if (has_m1) {
            const float8 gs1 = mg_load_f8_bounded(A_gsum_T + (size_t)g * (size_t)M + (size_t)(rm0 + 8), M - (rm0 + 8));
            f1 = fma(convert_float8(c1) * sc_w, sa1, fma(gs1, (float8)(sc_off), f1));
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)     C[(size_t)(rm0 + r)     * (size_t)N + (size_t)col] = mg_f2bf(f0[r]);
            if (rm0 + 8 + r < M) C[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = mg_f2bf(f1[r]);
        }
    }
}

// W5.2d. Half-row tiled projection: 0-ULP identical to mg_q4_xmx_m16_i8_bf16 and mg_q4_t16_xmx_m16_i8_bf16.
//        Each subgroup takes 8 of the 16 rows, so narrow projections (N = 6656) keep twice as many hardware threads
//        busy, and the freed registers hold the four weight blocks of a 256-column group in flight at once. The two
//        subgroups of a tile read the same weights from L2. Group order and FP32 accumulation order are unchanged.
// Grid: (N / 32, ceil(M / 16), 1), Local: (64, 1, 1)  (requires N % 32 == 0, K % 256 == 0)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_t16_xmx_m8x2_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uint*  restrict Wp_t16,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();       // 0..3 = 2 tiles x 2 row halves
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 32 + (sg >> 1) * 16;
    const int rm0  = (int)get_group_id(1) * 16 + (sg & 1) * 8;
    if (rm0 >= M || n0 >= N) return;

    const int col = n0 + lane;
    const int G   = K >> 8;
    const global uint* wtile = Wp_t16 + (size_t)(n0 >> 4) * (size_t)(K >> 5) * 64ULL;
    const float8 sa = mg_load_half8_bounded(A_sc + rm0, M - rm0);
    float8 f = (float8)(0.0f);

    for (int g = 0; g < G; ++g) {
        uint8 wq[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) wq[s] = intel_sub_group_block_read8(wtile + (size_t)((g << 3) + (s << 1)) * 64ULL);
        int8 c = (int8)(0);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab);
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq[s].s0), p1 = mg_q4_u32_to_i8x8(wq[s].s1);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq[s].s2), p3 = mg_q4_u32_to_i8x8(wq[s].s3);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, c);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq[s].s4), p1 = mg_q4_u32_to_i8x8(wq[s].s5);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq[s].s6), p3 = mg_q4_u32_to_i8x8(wq[s].s7);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, c);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)col;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        const float8 gs = mg_load_f8_bounded(A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0, M - rm0);
        f = fma(convert_float8(c) * sc_w, sa, fma(gs, (float8)(sc_off), f));
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (rm0 + r < M) C[(size_t)(rm0 + r) * (size_t)N + (size_t)col] = mg_f2bf(f[r]);
    }
}

// W5.2d1. Single-row tiled projection: 0-ULP identical to mg_q4_gemv_2r_i8_bf16. Eight subgroups compute the exact int32
//         dots of their own 256-column groups in parallel; subgroup 0 then folds all groups in ascending order, so the
//         FP32 order never changes. s_v holds [dot * scale] and [scale * offset] per group and lane.
// Grid: (N / 16, 1, 1), Local: (128, 1, 1) -> 16 KiB SLM  (requires M == 1, N % 16 == 0, K % 256 == 0, K <= 32768)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_t16_gemv_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uint*  restrict Wp_t16,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict y,
    const int M, const int K, const int N
) {
    local float s_v[128][2][16];
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 16;
    const int G    = K >> 8;
    if (M != 1 || n0 >= N || G > 128) return;

    const global uint* wtile = Wp_t16 + (size_t)(n0 >> 4) * (size_t)(K >> 5) * 64ULL;
    const int g_begin = (G * sg) >> 3;
    const int g_end   = (G * (sg + 1)) >> 3;
    for (int g = g_begin; g < g_end; ++g) {
        uint8 wq[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) wq[s] = intel_sub_group_block_read8(wtile + (size_t)((g << 3) + (s << 1)) * 64ULL);
        const ushort8 a = intel_sub_group_block_read_us8((const global ushort*)(A_i8 + ((size_t)g << 8)));
        int c = 0;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq[s].s0), p1 = mg_q4_u32_to_i8x8(wq[s].s1);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq[s].s2), p3 = mg_q4_u32_to_i8x8(wq[s].s3);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c = intel_sub_group_i8_i8_matrix_mad_k32(as_short(a[s * 2]), b0, c);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq[s].s4), p1 = mg_q4_u32_to_i8x8(wq[s].s5);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq[s].s6), p3 = mg_q4_u32_to_i8x8(wq[s].s7);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c = intel_sub_group_i8_i8_matrix_mad_k32(as_short(a[s * 2 + 1]), b1, c);
            }
        }
        const size_t gn  = (size_t)g * (size_t)N + (size_t)(n0 + lane);
        const float sc_w = (float)Wsc_T[gn];
        s_v[g][0][lane] = (float)c * sc_w;
        s_v[g][1][lane] = sc_w * (float)Woff_T[gn];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float sa = (float)A_sc[0];
        float acc = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < G; ++g) acc = fma(s_v[g][0][lane], sa, fma(A_gsum_T[g], s_v[g][1][lane], acc));
        y[n0 + lane] = mg_f2bf(acc);
    }
}

// W5.2e. Row-major fractional_q4 [16 rows, K/8] uint32 -> 16-row tile [K/32, 4, 16] uint32 (load time, lossless).
//        Rows are addressed from 0 in both buffers; n_cnt % 16 == 0, K % 32 == 0.
// Grid: (n_cnt / 16, K / 128, 1), Local: (16, 1, 1)
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_repack_t16(
    const global uint* restrict Wp,
    global uint*       restrict Wp_t16,
    const int K
) {
    const int lane = (int)get_sub_group_local_id();
    const int nt   = (int)get_group_id(0);
    const int w0   = (int)get_group_id(1) * 16;
    const size_t words = (size_t)(K >> 3);
    const global uint* row = Wp + ((size_t)nt * 16 + (size_t)lane) * words + (size_t)w0;
    global uint*       out = Wp_t16 + ((size_t)nt * words + (size_t)w0) * 16;
    const uint16 v = vload16(0, row);
    intel_sub_group_block_write8(out, v.lo);
    intel_sub_group_block_write8(out + 128, v.hi);
}

// W5.2f. mg_q4_strip_dequant_i8 for 16-row tiles: same Wq_strip bytes, no SLM transpose.
// Grid: (ceil(n_cnt / 64), K / 256, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_t16_strip_dequant_i8(
    const global uint* restrict Wp_t16,
    global uint*       restrict Wq_strip,
    const int n_begin, const int n_cnt, const int K
) {
    const int nt = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    if (nt >= (n_cnt >> 4)) return;
    const size_t kb_tot = (size_t)(K >> 5);
    const size_t kb0    = (size_t)get_group_id(1) * 8;
    const global uint* src = Wp_t16 + ((size_t)((n_begin >> 4) + nt) * kb_tot + kb0) * 64;
    global uint*       dst = Wq_strip + ((size_t)nt * kb_tot + kb0) * 128;
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        const uint4 w = intel_sub_group_block_read4(src + kb * 64);
        const uint2 p0 = mg_q4_u32_to_i8x8(w.x), p1 = mg_q4_u32_to_i8x8(w.y);
        const uint2 p2 = mg_q4_u32_to_i8x8(w.z), p3 = mg_q4_u32_to_i8x8(w.w);
        intel_sub_group_block_write8(dst + kb * 128, (uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
    }
}

// W5.2b. Single-Launch Direct Register-Unpack M<=16 XMX INT8 LM-Head Verify GEMM -> FP32 + softcap (0 B SLM, 0 barriers!).
// Grid: (ceil(N / 64), ceil(M / 16), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_xmx_m16_i8_f32(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uchar* restrict Wp,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global float*       restrict C,
    const int M, const int K, const int N,
    const float out_mult, const float softcap
) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const int K2   = K >> 1;
    const global uchar* wrow = Wp + (size_t)wcol * (size_t)K2;

    const bool has_m1 = (rm0 + 8 < M);
    const float8 sa0  = mg_load_half8_bounded(A_sc + rm0, M - rm0);
    const float8 sa1  = has_m1 ? mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8)) : (float8)(0.0f);
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f);

    for (int g = 0; g < G; ++g) {
        int8 c0 = (int8)(0), c1 = (int8)(0);
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint4 wq0 = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
            const uint4 wq1 = *(const global uint4*)(wrow + (((size_t)k0 + 32ULL) >> 1));
            short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab);
                a00 = as_short8(vload8(0, &ab[0]));
                a01 = as_short8(vload8(0, &ab[8]));
            }
            if (has_m1) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab);
                a10 = as_short8(vload8(0, &ab[0]));
                a11 = as_short8(vload8(0, &ab[8]));
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq0.x);
                const uint2 p1 = mg_q4_u32_to_i8x8(wq0.y);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq0.z);
                const uint2 p3 = mg_q4_u32_to_i8x8(wq0.w);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a00, b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a10, b0, c1);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq1.x);
                const uint2 p1 = mg_q4_u32_to_i8x8(wq1.y);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq1.z);
                const uint2 p3 = mg_q4_u32_to_i8x8(wq1.w);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a01, b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a11, b1, c1);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        {
            const float8 gs0 = mg_load_f8_bounded(A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0, M - rm0);
            f0 = fma(convert_float8(c0) * sc_w, sa0, fma(gs0, (float8)(sc_off), f0));
        }
        if (has_m1) {
            const float8 gs1 = mg_load_f8_bounded(A_gsum_T + (size_t)g * (size_t)M + (size_t)(rm0 + 8), M - (rm0 + 8));
            f1 = fma(convert_float8(c1) * sc_w, sa1, fma(gs1, (float8)(sc_off), f1));
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)     C[(size_t)(rm0 + r)     * (size_t)N + (size_t)col] = mg_softcap(f0[r], out_mult, softcap);
            if (rm0 + 8 + r < M) C[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = mg_softcap(f1[r], out_mult, softcap);
        }
    }
}

// W4.3a. L2-Strip Dequant-Once INT8 (0 WG barriers, 100% coalesced 64B Wp reads + 512B VNNI Wq_strip writes).
//        Dequants Wp[n_begin..n_begin+n_cnt, 0..K) into Wq_strip[n_cnt/16][K/32][8][16] (positive i8 in [0..15]).
//        n_cnt % 16 == 0, K % 256 == 0. Supports Grid=(ceil(n_cnt/64), K/256, 1) or (ceil(n_cnt/64), 1, 1), Local=(64,1,1).
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_strip_dequant_i8(
    const global uchar* restrict Wp,
    global uint*        restrict Wq_strip,
    const int n_begin, const int n_cnt, const int K
) {
    const int sg     = (int)get_sub_group_id();       // 0..3
    const int lane   = (int)get_sub_group_local_id(); // 0..15
    const int nt     = (int)get_group_id(0) * 4 + sg;
    const int nt_tot = n_cnt >> 4;
    if (nt >= nt_tot) return;

    const int G      = K >> 8;
    const int K2     = K >> 1;
    const int kb_tot = K >> 5;
    const int n0     = n_begin + nt * 16;
    const int st_kh  = lane >> 2;       // 0..3
    const int st_d0  = (lane & 3) * 2;  // 0, 2, 4, 6
    const int st_d1  = st_d0 + 1;
    const int g_step = (int)get_num_groups(1);

    global uint* wt = Wq_strip + (long)nt * (long)kb_tot * 128L;
    local uint s_T[4][4][8][17];

    for (int g = (int)get_group_id(1); g < G; g += g_step) {
        #pragma unroll 1
        for (int half_g = 0; half_g < 2; ++half_g) {
            const size_t ku = ((size_t)g << 5) + ((size_t)half_g << 4) + (size_t)lane;
            #pragma unroll 1
            for (int r = 0; r < 16; r += 4) {
                const uint w0 = ((const global uint*)(Wp + (size_t)(n0 + r + 0) * (size_t)K2))[ku];
                const uint w1 = ((const global uint*)(Wp + (size_t)(n0 + r + 1) * (size_t)K2))[ku];
                const uint w2 = ((const global uint*)(Wp + (size_t)(n0 + r + 2) * (size_t)K2))[ku];
                const uint w3 = ((const global uint*)(Wp + (size_t)(n0 + r + 3) * (size_t)K2))[ku];
                const uint2 p0 = mg_q4_u32_to_i8x8(w0);
                const uint2 p1 = mg_q4_u32_to_i8x8(w1);
                const uint2 p2 = mg_q4_u32_to_i8x8(w2);
                const uint2 p3 = mg_q4_u32_to_i8x8(w3);
                s_T[sg][st_kh][st_d0][r + 0] = p0.x; s_T[sg][st_kh][st_d1][r + 0] = p0.y;
                s_T[sg][st_kh][st_d0][r + 1] = p1.x; s_T[sg][st_kh][st_d1][r + 1] = p1.y;
                s_T[sg][st_kh][st_d0][r + 2] = p2.x; s_T[sg][st_kh][st_d1][r + 2] = p2.y;
                s_T[sg][st_kh][st_d0][r + 3] = p3.x; s_T[sg][st_kh][st_d1][r + 3] = p3.y;
            }
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            const int kb_base = (g << 3) + (half_g << 2);
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                const uint8 ov = (uint8)(
                    s_T[sg][kh][0][lane], s_T[sg][kh][1][lane],
                    s_T[sg][kh][2][lane], s_T[sg][kh][3][lane],
                    s_T[sg][kh][4][lane], s_T[sg][kh][5][lane],
                    s_T[sg][kh][6][lane], s_T[sg][kh][7][lane]
                );
                intel_sub_group_block_write8(wt + (long)(kb_base + kh) * 128L, ov);
            }
            if (half_g == 0 || g + g_step < G) sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}

// ============================================================================================================
// Vision Encoder Kernels (128-GRF, 0 B spill on bmg_g21 / bmg_g31): Muse Glimmer 1.5 ViT-G/14 (50L, D=1536, H=16)
// ============================================================================================================

// V1. Dequantize int4_affine (gs=32) weight matrix [N, K/2] U8 + [N, K/32] F16 scale/min -> BF16 [N, K].
//     1 subgroup (16 lanes) handles 1 group of 32 cols (16 coalesced bytes -> 16 coalesced uint BF16 pairs).
// Grid: (ceil((N * (K / 32)) / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_vis_dequant_q4_g32_bf16(
    const global uchar* restrict Wp,
    const global half*  restrict Wsc,
    const global half*  restrict Wmn,
    global ushort*      restrict out,
    const int N, const int K
) {
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int total_g = N * (K >> 5);
    const int grp  = (int)get_group_id(0) * 8 + sg;
    if (grp >= total_g) return;

    const float sc = (float)Wsc[grp];
    const float mn = (float)Wmn[grp];
    const size_t idx = (size_t)grp * 16ULL + (size_t)lane;
    const uint p = (uint)Wp[idx];
    const ushort b0 = mg_f2bf(fma((float)(p & 15u), sc, mn));
    const ushort b1 = mg_f2bf(fma((float)(p >> 4),  sc, mn));
    ((global uint*)out)[idx] = (uint)b0 | ((uint)b1 << 16);
}

// V2. Dequantize int8_symmetric (gs=32) weight matrix [N, K] I8 + [N, K/32] F16 scale -> BF16 [N, K].
//     1 subgroup (16 lanes) handles 1 group of 32 cols (16 coalesced char2 -> 16 coalesced uint BF16 pairs).
// Grid: (ceil((N * (K / 32)) / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_vis_dequant_i8_g32_bf16(
    const global char* restrict W,
    const global half* restrict Wsc,
    global ushort*     restrict out,
    const int N, const int K
) {
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int total_g = N * (K >> 5);
    const int grp  = (int)get_group_id(0) * 8 + sg;
    if (grp >= total_g) return;

    const float sc = (float)Wsc[grp];
    const size_t idx = (size_t)grp * 16ULL + (size_t)lane;
    const char2 v = ((const global char2*)W)[idx];
    const ushort b0 = mg_f2bf((float)v.x * sc);
    const ushort b1 = mg_f2bf((float)v.y * sc);
    ((global uint*)out)[idx] = (uint)b0 | ((uint)b1 << 16);
}

// V3. Bilinear 4-tap position embedding add: x[p, d] += bf16(sum_{t=0..3} w4[p,t] * table[idx4[p,t], d]).
// Grid: (ceil(D / 128), N_p, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_vis_add_pos_emb_bf16(
    global ushort*       restrict x,
    const global ushort* restrict table,
    const global int*    restrict idx4,
    const global float*  restrict w4,
    const int N_p, const int D
) {
    const int d = (int)get_global_id(0);
    const int p = (int)get_group_id(1);
    if (d >= D || p >= N_p) return;

    const size_t b4 = (size_t)p * 4ULL;
    const int i0 = idx4[b4 + 0];
    const int i1 = idx4[b4 + 1];
    const int i2 = idx4[b4 + 2];
    const int i3 = idx4[b4 + 3];
    const float wt0 = w4[b4 + 0];
    const float wt1 = w4[b4 + 1];
    const float wt2 = w4[b4 + 2];
    const float wt3 = w4[b4 + 3];

    float pe = wt0 * mg_bf2f(table[(size_t)i0 * (size_t)D + (size_t)d]);
    pe = fma(wt1, mg_bf2f(table[(size_t)i1 * (size_t)D + (size_t)d]), pe);
    pe = fma(wt2, mg_bf2f(table[(size_t)i2 * (size_t)D + (size_t)d]), pe);
    pe = fma(wt3, mg_bf2f(table[(size_t)i3 * (size_t)D + (size_t)d]), pe);
    const float pe_bf = mg_bfr(pe);
    const size_t off = (size_t)p * (size_t)D + (size_t)d;
    x[off] = mg_f2bf(mg_bf2f(x[off]) + pe_bf);
}

// V4. Vision LayerNorm (mode==0: w*norm+b, two-pass FP32) or weightless RMSNorm (mode!=0: perception_emb_norm).
//     No restrict on x/out/w/b so in-place RMSNorm (out==x, dummy w/b) is safe.
// Grid: (N, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_vis_norm_bf16(
    const global ushort* x,
    const global ushort* w,
    const global ushort* b,
    global ushort*       out,
    const int N, const int D, const float eps, const int mode
) {
    const int row = (int)get_group_id(0);
    if (row >= N) return;
    const int tid = (int)get_local_id(0);
    const global ushort* xr = x + (size_t)row * (size_t)D;
    global ushort* yr = out + (size_t)row * (size_t)D;
    local float sg_red[16];
    // One slot per reduction result: the next pass writes its partial sums to sg_red[] while slower
    // sub-groups may still be reading the previous result, so a result must not live in sg_red[0].
    local float sg_res[2];

    if (mode != 0) {
        float sum2 = 0.0f;
        for (int i = tid; i < D; i += 256) {
            const float v = mg_bf2f(xr[i]);
            sum2 = fma(v, v, sum2);
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 16) {
            const float tot = sub_group_reduce_add(sg_red[tid]);
            if (tid == 0) sg_red[0] = rsqrt(tot / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv = sg_red[0];
        for (int i = tid; i < D; i += 256) {
            yr[i] = mg_f2bf(mg_bf2f(xr[i]) * inv);
        }
        return;
    }

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) {
        sum += mg_bf2f(xr[i]);
    }
    const float sgs_m = sub_group_reduce_add(sum);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs_m;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_res[0] = tot / (float)D;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float mean = sg_res[0];

    float var_sum = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float diff = mg_bf2f(xr[i]) - mean;
        var_sum = fma(diff, diff, var_sum);
    }
    const float sgs_v = sub_group_reduce_add(var_sum);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs_v;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float tot = sub_group_reduce_add(sg_red[tid]);
        if (tid == 0) sg_res[1] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_std = sg_res[1];

    for (int i = tid; i < D; i += 256) {
        const float norm = (mg_bf2f(xr[i]) - mean) * inv_std;
        yr[i] = mg_f2bf(fma(norm, mg_bf2f(w[i]), mg_bf2f(b[i])));
    }
}

// V5. Elementwise Bias + Activation / Residual Epilogue for BF16 XMX Vision GEMM outputs.
//     has_bias!=0: v = bf16(x + bias[d]) else v = x.
//     act_mode==0: out = v; act_mode==1: out = exact_gelu(v); act_mode==2: out = res + v.
//     No restrict so in-place (out==x or out==res) is safe.
// Grid: (ceil(D / 128), N, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_vis_add_bias_act_res_bf16(
    const global ushort* x,
    const global ushort* bias,
    const global ushort* res,
    global ushort*       out,
    const int N, const int D, const int has_bias, const int act_mode
) {
    const int d = (int)get_global_id(0);
    const int row = (int)get_group_id(1);
    if (d >= D || row >= N) return;

    const size_t off = (size_t)row * (size_t)D + (size_t)d;
    float v = mg_bf2f(x[off]);
    if (has_bias) {
        v = mg_bfr(v + mg_bf2f(bias[d]));
    }
    if (act_mode == 1) {
        v = 0.5f * v * (1.0f + erf(v * 0.7071067811865475244f));
    } else if (act_mode == 2) {
        v = mg_bf2f(res[off]) + v;
    }
    out[off] = mg_f2bf(v);
}

// V6. Row gather for window reorder and reverse reorder: dst[row, d] = src[index[row], d].
// Grid: (ceil(D / 128), N, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_vis_gather_rows_bf16(
    const global ushort* restrict src,
    const global int*    restrict index,
    global ushort*       restrict dst,
    const int N, const int D
) {
    const int d = (int)get_global_id(0);
    const int row = (int)get_group_id(1);
    if (d >= D || row >= N) return;

    const int src_row = index[row];
    dst[(size_t)row * (size_t)D + (size_t)d] = src[(size_t)src_row * (size_t)D + (size_t)d];
}

// V7. In-place 2D axial Vision RoPE (rotate_half, FP32 compute -> BF16) on Q and K [N, H, D].
// Grid: (ceil((H * (D / 2)) / 128), N, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_vis_rope_2d_bf16(
    global ushort*      restrict Q,
    global ushort*      restrict K,
    const global float* restrict cos_tbl,
    const global float* restrict sin_tbl,
    const int N, const int H, const int D
) {
    const int idx = (int)get_global_id(0);
    const int n = (int)get_group_id(1);
    const int half_d = D >> 1;
    if (n >= N || idx >= H * half_d) return;

    const int h = idx / half_d;
    const int d = idx - h * half_d;
    const size_t cs_base = (size_t)n * (size_t)D;
    const float c0 = cos_tbl[cs_base + (size_t)d];
    const float s0 = sin_tbl[cs_base + (size_t)d];
    const float c1 = cos_tbl[cs_base + (size_t)(d + half_d)];
    const float s1 = sin_tbl[cs_base + (size_t)(d + half_d)];

    const size_t base = ((size_t)n * (size_t)H + (size_t)h) * (size_t)D;
    const float q0 = mg_bf2f(Q[base + (size_t)d]);
    const float q1 = mg_bf2f(Q[base + (size_t)(d + half_d)]);
    Q[base + (size_t)d]            = mg_f2bf(fma(q0, c0, -q1 * s0));
    Q[base + (size_t)(d + half_d)] = mg_f2bf(fma(q1, c1,  q0 * s1));

    const float k0 = mg_bf2f(K[base + (size_t)d]);
    const float k1 = mg_bf2f(K[base + (size_t)(d + half_d)]);
    K[base + (size_t)d]            = mg_f2bf(fma(k0, c0, -k1 * s0));
    K[base + (size_t)(d + half_d)] = mg_f2bf(fma(k1, c1,  k0 * s1));
}

// V8. Bidirectional Variable-Length Vision Attention (D=96, online FP32 softmax, 1 SG per (q_row, head)).
//     Register-light (0 SLM, 0 barriers, ~28 GRFs -> guaranteed 0 B spill on 128-GRF bmg_g21 / bmg_g31).
// Grid: (ceil(N_p / 8), H, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_vis_attn_bf16(
    const global ushort* restrict Q,
    const global ushort* restrict K,
    const global ushort* restrict V,
    const global int*    restrict cu_seqlens,
    global ushort*       restrict O,
    const int n_segs, const int N_p, const int H, const int D, const float scale
) {
    const int sg    = (int)get_sub_group_id();       // 0..7
    const int lane  = (int)get_sub_group_local_id(); // 0..15
    const int q_row = (int)get_group_id(0) * 8 + sg;
    const int h     = (int)get_group_id(1);
    if (q_row >= N_p || h >= H || D != 96) return;

    int lo = 0;
    int hi = n_segs - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (cu_seqlens[mid] <= q_row) lo = mid;
        else hi = mid - 1;
    }
    const int seg_start = cu_seqlens[lo];
    const int seg_end   = cu_seqlens[lo + 1];

    const size_t stride_tok = (size_t)H * 96ULL;
    const float qk_scale = scale * MG_LOG2E;
    const global ushort* qp = Q + ((size_t)q_row * (size_t)H + (size_t)h) * 96ULL + (size_t)lane;
    const float q0 = mg_bf2f(qp[ 0]) * qk_scale;
    const float q1 = mg_bf2f(qp[16]) * qk_scale;
    const float q2 = mg_bf2f(qp[32]) * qk_scale;
    const float q3 = mg_bf2f(qp[48]) * qk_scale;
    const float q4 = mg_bf2f(qp[64]) * qk_scale;
    const float q5 = mg_bf2f(qp[80]) * qk_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f;
    float m_val = -1e30f;
    float l_val = 0.0f;

    const global ushort* k_base = K + (size_t)h * 96ULL + (size_t)lane;
    const global ushort* v_base = V + (size_t)h * 96ULL + (size_t)lane;

    for (int kv = seg_start; kv < seg_end; ++kv) {
        const global ushort* kp = k_base + (size_t)kv * stride_tok;
        float dot = q0 * mg_bf2f(kp[ 0]);
        dot = fma(q1, mg_bf2f(kp[16]), dot);
        dot = fma(q2, mg_bf2f(kp[32]), dot);
        dot = fma(q3, mg_bf2f(kp[48]), dot);
        dot = fma(q4, mg_bf2f(kp[64]), dot);
        dot = fma(q5, mg_bf2f(kp[80]), dot);
        const float score = sub_group_reduce_add(dot);

        const float new_m = (kv == seg_start) ? score : fmax(m_val, score);
        const float alpha = (kv == seg_start) ? 0.0f  : native_exp2(m_val - new_m);
        const float p     = native_exp2(score - new_m);
        m_val = new_m;
        l_val = fma(l_val, alpha, p);

        const global ushort* vp = v_base + (size_t)kv * stride_tok;
        o0 = fma(o0, alpha, p * mg_bf2f(vp[ 0]));
        o1 = fma(o1, alpha, p * mg_bf2f(vp[16]));
        o2 = fma(o2, alpha, p * mg_bf2f(vp[32]));
        o3 = fma(o3, alpha, p * mg_bf2f(vp[48]));
        o4 = fma(o4, alpha, p * mg_bf2f(vp[64]));
        o5 = fma(o5, alpha, p * mg_bf2f(vp[80]));
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    global ushort* op = O + ((size_t)q_row * (size_t)H + (size_t)h) * 96ULL + (size_t)lane;
    op[ 0] = mg_f2bf(o0 * inv_l);
    op[16] = mg_f2bf(o1 * inv_l);
    op[32] = mg_f2bf(o2 * inv_l);
    op[48] = mg_f2bf(o3 * inv_l);
    op[64] = mg_f2bf(o4 * inv_l);
    op[80] = mg_f2bf(o5 * inv_l);
}

// V9. 2x2 Spatial Pixel Shuffle: [grid_h * grid_w, D] -> [(grid_h/2) * (grid_w/2), D * 4]
//     out[tok, c * 4 + (dy * 2 + dx)] = src[(by * 2 + dy) * grid_w + (bx * 2 + dx), c].
// Grid: (ceil(D / 128), (grid_h / 2) * (grid_w / 2), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_vis_pixel_shuffle_bf16(
    const global ushort* restrict src,
    global ushort*       restrict dst,
    const int grid_h, const int grid_w, const int D
) {
    const int c = (int)get_global_id(0);
    const int tok = (int)get_group_id(1);
    const int bw = grid_w >> 1;
    const int n_tok = (grid_h >> 1) * bw;
    if (c >= D || tok >= n_tok) return;

    const int by = tok / bw;
    const int bx = tok - by * bw;
    const size_t r00 = (size_t)(by * 2) * (size_t)grid_w + (size_t)(bx * 2);
    const size_t r01 = r00 + 1ULL;
    const size_t r10 = r00 + (size_t)grid_w;
    const size_t r11 = r10 + 1ULL;
    const ushort4 v = (ushort4)(
        src[r00 * (size_t)D + (size_t)c],
        src[r01 * (size_t)D + (size_t)c],
        src[r10 * (size_t)D + (size_t)c],
        src[r11 * (size_t)D + (size_t)c]
    );
    ((global uint2*)(dst + (size_t)tok * (size_t)(D * 4)))[c] = as_uint2(v);
}

// EXL3 lm_head post-transform: compacts padded vocab stride (e.g. 202112 -> 202048) and applies
// Muse output_multiplier + final_logit_softcapping in one 128-GRF 0-spill pass.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_logit_scale_softcap_f32(
    global const float* restrict in_logits,
    global float*       restrict out_logits,
    int M, int V, int stride_in, float out_mult, float softcap)
{
    const int v4 = (int)get_global_id(0) * 4;
    const int m  = (int)get_global_id(1);
    if (v4 >= V || m >= M) return;
    const size_t in_off  = (size_t)m * (size_t)stride_in + (size_t)v4;
    const size_t out_off = (size_t)m * (size_t)V + (size_t)v4;
    if (v4 + 4 <= V) {
        float4 val = vload4(0, in_logits + in_off) * out_mult;
        if (softcap > 0.0f) {
            const float inv_sc = 1.0f / softcap;
            val = softcap * tanh(val * inv_sc);
        }
        vstore4(val, 0, out_logits + out_off);
    } else {
        const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        for (int k = 0; k < 4 && (v4 + k) < V; ++k) {
            float val = in_logits[in_off + (size_t)k] * out_mult;
            if (softcap > 0.0f) val = softcap * tanh(val * inv_sc);
            out_logits[out_off + (size_t)k] = val;
        }
    }
}

// ============================================================================================================
// Multi-Slot Continuous Batching Kernels (128-GRF, 0 B spill on bmg_g21 / bmg_g31):
//   Fused QK-norm/RoPE/KV-store and Split-KV Stage-1 kernels across mixed multi-slot decode/verify batches.
// ============================================================================================================

// B1. Fused QK-norm + RoPE/NoPE + per-row multi-slot BF16 KV store from strided fused qkvg.
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_rope_kv_qkvg_batch_bf16(
    const global ushort* restrict qkvg,
    global ushort*       restrict q_out,
    global ushort*       restrict K_cache,
    global ushort*       restrict V_cache,
    const global int*    restrict slot_ids,
    const global int*    restrict pos_ids,
    const int M, const int H_q, const int H_kv, const int D,
    const int qkvg_stride, const ulong slot_kv_stride,
    const int ring_cap, const int use_rope,
    const float rope_theta, const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid     = (int)get_local_id(0);
    const int sg      = tid >> 4;
    const int lane    = tid & 15;
    const int half_d  = D >> 1;
    const int pos     = pos_ids[m];
    const int slot_id = slot_ids[m];
    const size_t row_base = (size_t)m * (size_t)qkvg_stride;
    local float sg_red[4];

    if (h_idx < H_q) {
        const global ushort* qr = qkvg  + row_base + (size_t)h_idx * (size_t)D;
        global ushort*       qd = q_out + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(qr[i]);
            const float x1 = mg_bf2f(qr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(qr[i]) * inv;
            float x1 = mg_bf2f(qr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                const float ang = (float)pos * inv_freq;
                const float c = cos(ang);
                const float s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            qd[i]          = mg_f2bf(x0);
            qd[i + half_d] = mg_f2bf(x1);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        const size_t dst_off = (size_t)slot_id * (size_t)slot_kv_stride +
                               ((size_t)slot * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const global ushort* kr = qkvg + row_base + (size_t)(H_q + h_kv) * (size_t)D;
        const global ushort* vr = qkvg + row_base + (size_t)(H_q + H_kv + h_kv) * (size_t)D;
        global ushort* kd = K_cache + dst_off;
        global ushort* vd = V_cache + dst_off;

        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(kr[i]);
            const float x1 = mg_bf2f(kr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps);

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(kr[i]) * inv;
            float x1 = mg_bf2f(kr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                const float ang = (float)pos * inv_freq;
                const float c = cos(ang);
                const float s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            kd[i]          = mg_f2bf(x0);
            kd[i + half_d] = mg_f2bf(x1);
            vd[i]          = vr[i];
            vd[i + half_d] = vr[i + half_d];
        }
    }
}

// B2. Fused QK-norm + RoPE/NoPE + per-row multi-slot BF16 KV store (unfused Q/K/V fallback).
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_rope_kv_batch_bf16(
    global ushort*       restrict Q,
    const global ushort* restrict K,
    const global ushort* restrict V,
    global ushort*       restrict K_cache,
    global ushort*       restrict V_cache,
    const global int*    restrict slot_ids,
    const global int*    restrict pos_ids,
    const int M, const int H_q, const int H_kv, const int D,
    const ulong slot_kv_stride,
    const int ring_cap, const int use_rope,
    const float rope_theta, const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid     = (int)get_local_id(0);
    const int sg      = tid >> 4;
    const int lane    = tid & 15;
    const int half_d  = D >> 1;
    const int pos     = pos_ids[m];
    const int slot_id = slot_ids[m];
    local float sg_red[4];

    if (h_idx < H_q) {
        global ushort* qr = Q + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(qr[i]);
            const float x1 = mg_bf2f(qr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(qr[i]) * inv;
            float x1 = mg_bf2f(qr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                const float ang = (float)pos * inv_freq;
                const float c = cos(ang);
                const float s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            qr[i]          = mg_f2bf(x0);
            qr[i + half_d] = mg_f2bf(x1);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        const size_t src_off = ((size_t)m * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const size_t dst_off = (size_t)slot_id * (size_t)slot_kv_stride +
                               ((size_t)slot * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const global ushort* kr = K + src_off;
        const global ushort* vr = V + src_off;
        global ushort* kd = K_cache + dst_off;
        global ushort* vd = V_cache + dst_off;

        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(kr[i]);
            const float x1 = mg_bf2f(kr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps);

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(kr[i]) * inv;
            float x1 = mg_bf2f(kr[i + half_d]) * inv;
            if (use_rope) {
                const float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                const float ang = (float)pos * inv_freq;
                const float c = cos(ang);
                const float s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            kd[i]          = mg_f2bf(x0);
            kd[i + half_d] = mg_f2bf(x1);
            vd[i]          = vr[i];
            vd[i + half_d] = vr[i + half_d];
        }
    }
}

// B3. Global NoPE QK-norm + exact QAT fractional_q4 (gs=32) per-row multi-slot KV store from strided qkvg.
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_kv_q4_global_qkvg_batch(
    const global ushort* restrict qkvg,
    global ushort*       restrict q_out,
    global uchar*        restrict K_q4,
    global half*         restrict K_sc,
    global half*         restrict K_off,
    global uchar*        restrict V_q4,
    global half*         restrict V_sc,
    global half*         restrict V_off,
    const global int*    restrict slot_ids,
    const global int*    restrict pos_ids,
    const int M, const int H_q, const int H_kv, const int D,
    const int qkvg_stride, const ulong slot_q4_stride, const ulong slot_sc_stride,
    const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid  = (int)get_local_id(0);
    const int sg   = tid >> 4;
    const int lane = tid & 15;
    const int D2   = D >> 1;
    const int D32  = D >> 5;
    const size_t row_base = (size_t)m * (size_t)qkvg_stride;
    local float sg_red[4];

    if (h_idx < H_q) {
        const global ushort* qr = qkvg  + row_base + (size_t)h_idx * (size_t)D;
        global ushort*       qd = q_out + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(qr[2 * i]);
            const float x1 = mg_bf2f(qr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < D2; i += 64) {
            qd[2 * i]     = mg_f2bf(mg_bf2f(qr[2 * i])     * inv);
            qd[2 * i + 1] = mg_f2bf(mg_bf2f(qr[2 * i + 1]) * inv);
        }
    } else {
        const int h_kv    = h_idx - H_q;
        const int pos     = pos_ids[m];
        const int slot_id = slot_ids[m];
        const size_t q4_base = (size_t)slot_id * (size_t)slot_q4_stride +
                               ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D2;
        const size_t sc_base = (size_t)slot_id * (size_t)slot_sc_stride +
                               ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D32;
        const global ushort* kr = qkvg + row_base + (size_t)(H_q + h_kv) * (size_t)D;
        const global ushort* vr = qkvg + row_base + (size_t)(H_q + H_kv + h_kv) * (size_t)D;

        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(kr[2 * i]);
            const float x1 = mg_bf2f(kr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv_k = rsqrt(tot / (float)D + eps);

        for (int g = sg; g < D32; g += 4) {
            const int d0 = (g << 5) + (lane << 1);
            {
                const float k0 = mg_bf2f(kr[d0])     * inv_k;
                const float k1 = mg_bf2f(kr[d0 + 1]) * inv_k;
                const float low  = sub_group_reduce_min(fmin(k0, k1));
                const float high = sub_group_reduce_max(fmax(k0, k1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(k0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(k1 * inv_s - off_f), 0, 15);
                K_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    K_sc[sc_base + (size_t)g]  = sc_h;
                    K_off[sc_base + (size_t)g] = off_h;
                }
            }
            {
                const float v0 = mg_bf2f(vr[d0]);
                const float v1 = mg_bf2f(vr[d0 + 1]);
                const float low  = sub_group_reduce_min(fmin(v0, v1));
                const float high = sub_group_reduce_max(fmax(v0, v1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(v0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(v1 * inv_s - off_f), 0, 15);
                V_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    V_sc[sc_base + (size_t)g]  = sc_h;
                    V_off[sc_base + (size_t)g] = off_h;
                }
            }
        }
    }
}

// B4. Global NoPE QK-norm + exact QAT fractional_q4 (gs=32) per-row multi-slot KV store (unfused fallback).
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_kv_q4_global_batch(
    global ushort*       restrict Q,
    const global ushort* restrict K,
    const global ushort* restrict V,
    global uchar*        restrict K_q4,
    global half*         restrict K_sc,
    global half*         restrict K_off,
    global uchar*        restrict V_q4,
    global half*         restrict V_sc,
    global half*         restrict V_off,
    const global int*    restrict slot_ids,
    const global int*    restrict pos_ids,
    const int M, const int H_q, const int H_kv, const int D,
    const ulong slot_q4_stride, const ulong slot_sc_stride,
    const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid  = (int)get_local_id(0);
    const int sg   = tid >> 4;
    const int lane = tid & 15;
    const int D2   = D >> 1;
    const int D32  = D >> 5;
    local float sg_red[4];

    if (h_idx < H_q) {
        global ushort* qr = Q + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(qr[2 * i]);
            const float x1 = mg_bf2f(qr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < D2; i += 64) {
            qr[2 * i]     = mg_f2bf(mg_bf2f(qr[2 * i])     * inv);
            qr[2 * i + 1] = mg_f2bf(mg_bf2f(qr[2 * i + 1]) * inv);
        }
    } else {
        const int h_kv    = h_idx - H_q;
        const int pos     = pos_ids[m];
        const int slot_id = slot_ids[m];
        const size_t src_off = ((size_t)m * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const size_t q4_base = (size_t)slot_id * (size_t)slot_q4_stride +
                               ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D2;
        const size_t sc_base = (size_t)slot_id * (size_t)slot_sc_stride +
                               ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D32;
        const global ushort* kr = K + src_off;
        const global ushort* vr = V + src_off;

        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(kr[2 * i]);
            const float x1 = mg_bf2f(kr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv_k = rsqrt(tot / (float)D + eps);

        for (int g = sg; g < D32; g += 4) {
            const int d0 = (g << 5) + (lane << 1);
            {
                const float k0 = mg_bf2f(kr[d0])     * inv_k;
                const float k1 = mg_bf2f(kr[d0 + 1]) * inv_k;
                const float low  = sub_group_reduce_min(fmin(k0, k1));
                const float high = sub_group_reduce_max(fmax(k0, k1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(k0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(k1 * inv_s - off_f), 0, 15);
                K_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    K_sc[sc_base + (size_t)g]  = sc_h;
                    K_off[sc_base + (size_t)g] = off_h;
                }
            }
            {
                const float v0 = mg_bf2f(vr[d0]);
                const float v1 = mg_bf2f(vr[d0 + 1]);
                const float low  = sub_group_reduce_min(fmin(v0, v1));
                const float high = sub_group_reduce_max(fmax(v0, v1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(v0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(v1 * inv_s - off_f), 0, 15);
                V_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    V_sc[sc_base + (size_t)g]  = sc_h;
                    V_off[sc_base + (size_t)g] = off_h;
                }
            }
        }
    }
}

// B5. Multi-slot Cooperative SLM Split-KV FlashDecoding Stage 1 (BF16 KV, D=128).
//     Each WG serves one query row m reading its own slot_ids[m] and pos_ids[m] (0-ULP vs single-slot).
// Grid: (H_kv, n_splits, M), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_splitkv_s1_batch_bf16_d128(
    const global ushort* restrict Q,
    const global ushort* restrict K_cache,
    const global ushort* restrict V_cache,
    const global int*    restrict slot_ids,
    const global int*    restrict pos_ids,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const int M, const int H_q, const int H_kv,
    const ulong slot_kv_stride, const int ring_cap, const int swa_window,
    const float attn_scale, const int n_splits
) {
    const int hkv = (int)get_group_id(0);
    const int sp  = (int)get_group_id(1);
    const int m   = (int)get_group_id(2);
    if (hkv >= H_kv || sp >= n_splits || m >= M) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = H_q / H_kv;
    const bool q_active = (sg < G);
    const int hq   = hkv * G + sg;

    const int slot_id  = slot_ids[m];
    const int q_pos    = pos_ids[m];
    const global ushort* Ks = K_cache + (size_t)slot_id * (size_t)slot_kv_stride;
    const global ushort* Vs = V_cache + (size_t)slot_id * (size_t)slot_kv_stride;

    const int t_start  = (swa_window > 0 && (q_pos + 1) > swa_window) ? (q_pos + 1 - swa_window) : 0;
    const int t_end    = q_pos + 1;
    const int tot      = t_end - t_start;
    const int chunk    = (tot + n_splits - 1) / n_splits;
    const int sp_start = t_start + sp * chunk;
    const int sp_end   = min(t_end, sp_start + chunk);

    float8 ov   = (float8)(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    local uint4 sm_k[16][16];
    local uint4 sm_v[16][16];

    if (sp_start < sp_end) {
        float8 qv = (float8)(0.0f);
        if (q_active) {
            const global uint4* qptr = (const global uint4*)(Q + ((size_t)m * (size_t)H_q + (size_t)hq) * 128ULL);
            qv = mg_unpack_bf16_8(qptr[lane]) * attn_scale;
        }
        for (int t0 = sp_start; t0 < sp_end; t0 += 16) {
            const int t_ld = t0 + sg;
            if (t_ld < sp_end) {
                const int sl = (ring_cap > 0) ? (t_ld % ring_cap) : t_ld;
                const size_t off = ((size_t)sl * (size_t)H_kv + (size_t)hkv) * 128ULL;
                sm_k[sg][lane] = ((const global uint4*)(Ks + off))[lane];
                sm_v[sg][lane] = ((const global uint4*)(Vs + off))[lane];
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (q_active) {
                const int valid_t = min(16, sp_end - t0);
                for (int ti = 0; ti < valid_t; ++ti) {
                    const uint4 kp = sm_k[ti][lane];
                    const uint4 vp = sm_v[ti][lane];
                    float dot = 0.0f;
                    dot = fma(qv.s0, as_float((kp.x & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s1, as_float(kp.x & 0xFFFF0000u),      dot);
                    dot = fma(qv.s2, as_float((kp.y & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s3, as_float(kp.y & 0xFFFF0000u),      dot);
                    dot = fma(qv.s4, as_float((kp.z & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s5, as_float(kp.z & 0xFFFF0000u),      dot);
                    dot = fma(qv.s6, as_float((kp.w & 0xFFFFu) << 16), dot);
                    dot = fma(qv.s7, as_float(kp.w & 0xFFFF0000u),      dot);
                    const float sc    = sub_group_reduce_add(dot);
                    const float new_m = fmax(m_max, sc);
                    const float alpha = native_exp2((m_max - new_m) * MG_LOG2E);
                    const float beta  = native_exp2((sc - new_m) * MG_LOG2E);
                    const float8 vf   = mg_unpack_bf16_8(vp);
                    ov    = fma(ov, (float8)(alpha), vf * beta);
                    l_sum = fma(l_sum, alpha, beta);
                    m_max = new_m;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (q_active) {
        const size_t ps_idx = ((size_t)m * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            part_m[ps_idx] = m_max;
            part_l[ps_idx] = l_sum;
        }
        vstore8(ov, 0, part_o + ps_idx * 128ULL + (size_t)lane * 8ULL);
    }
}

// B6. Multi-slot Cooperative SLM Split-KV FlashDecoding Stage 1 (QAT fractional_q4 gs=32 Global KV, D=128).
// Grid: (H_kv, n_splits, M), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_splitkv_s1_batch_q4_d128(
    const global ushort* restrict Q,
    const global uchar*  restrict K_q4,
    const global half*   restrict K_sc,
    const global half*   restrict K_off,
    const global uchar*  restrict V_q4,
    const global half*   restrict V_sc,
    const global half*   restrict V_off,
    const global int*    restrict slot_ids,
    const global int*    restrict pos_ids,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const int M, const int H_q, const int H_kv,
    const ulong slot_q4_stride, const ulong slot_sc_stride,
    const float attn_scale, const int n_splits
) {
    const int hkv = (int)get_group_id(0);
    const int sp  = (int)get_group_id(1);
    const int m   = (int)get_group_id(2);
    if (hkv >= H_kv || sp >= n_splits || m >= M) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int grp  = lane >> 2;
    const int G    = H_q / H_kv;
    const bool q_active = (sg < G);
    const int hq   = hkv * G + sg;

    const int slot_id = slot_ids[m];
    const int t_end   = pos_ids[m] + 1;
    const size_t q4s  = (size_t)slot_id * (size_t)slot_q4_stride;
    const size_t scs  = (size_t)slot_id * (size_t)slot_sc_stride;
    const global uchar* Kq = K_q4  + q4s;
    const global half*  Ks = K_sc  + scs;
    const global half*  Ko = K_off + scs;
    const global uchar* Vq = V_q4  + q4s;
    const global half*  Vs = V_sc  + scs;
    const global half*  Vo = V_off + scs;

    const int chunk    = (t_end + n_splits - 1) / n_splits;
    const int sp_start = sp * chunk;
    const int sp_end   = min(t_end, sp_start + chunk);

    float8 ov   = (float8)(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    local half sm_k[16][128];
    local half sm_v[16][128];

    if (sp_start < sp_end) {
        float8 qv = (float8)(0.0f);
        if (q_active) {
            const global uint4* qptr = (const global uint4*)(Q + ((size_t)m * (size_t)H_q + (size_t)hq) * 128ULL);
            qv = mg_unpack_bf16_8(qptr[lane]) * attn_scale;
        }
        for (int t0 = sp_start; t0 < sp_end; t0 += 16) {
            const int t_ld = t0 + sg;
            if (t_ld < sp_end) {
                const size_t q4_off = ((size_t)t_ld * (size_t)H_kv + (size_t)hkv) * 64ULL;
                const size_t sc_off = ((size_t)t_ld * (size_t)H_kv + (size_t)hkv) * 4ULL + (size_t)grp;
                const uint k_u32 = ((const global uint*)(Kq + q4_off))[lane];
                const uint v_u32 = ((const global uint*)(Vq + q4_off))[lane];
                const float ksc  = (float)Ks[sc_off];
                const float kbi  = (float)Ko[sc_off] * ksc;
                const float vsc  = (float)Vs[sc_off];
                const float vbi  = (float)Vo[sc_off] * vsc;
                const float8 kf = fma(mg_unpack_q4_u32_f8(k_u32), (float8)(ksc), (float8)(kbi));
                const float8 vf = fma(mg_unpack_q4_u32_f8(v_u32), (float8)(vsc), (float8)(vbi));
                vstore8(convert_half8(kf), 0, &sm_k[sg][lane * 8]);
                vstore8(convert_half8(vf), 0, &sm_v[sg][lane * 8]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (q_active) {
                const int valid_t = min(16, sp_end - t0);
                for (int ti = 0; ti < valid_t; ++ti) {
                    const float8 kf = convert_float8(vload8(0, &sm_k[ti][lane * 8]));
                    const float8 vf = convert_float8(vload8(0, &sm_v[ti][lane * 8]));
                    const float dot = mg_dot_f8_f8(qv, kf);
                    const float sc    = sub_group_reduce_add(dot);
                    const float new_m = fmax(m_max, sc);
                    const float alpha = native_exp2((m_max - new_m) * MG_LOG2E);
                    const float beta  = native_exp2((sc - new_m) * MG_LOG2E);
                    ov    = fma(ov, (float8)(alpha), vf * beta);
                    l_sum = fma(l_sum, alpha, beta);
                    m_max = new_m;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (q_active) {
        const size_t ps_idx = ((size_t)m * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            part_m[ps_idx] = m_max;
            part_l[ps_idx] = l_sum;
        }
        vstore8(ov, 0, part_o + ps_idx * 128ULL + (size_t)lane * 8ULL);
    }
}

// ============================================================================================================
// 29a/29b. Single-Launch 128-GRF Direct Register-Unpack M<=32 XMX INT8 GEMMs (0 B SLM, 0 barriers, 0 spills!).
//   Uses single hardware m32k16v2 block read for all 32 rows x 64 k-bytes + loads A_sc/A_gsum in-loop to fit 128-GRF!
//   0-ULP bit-exact with mg_q4_gemv_2r_i8_{bf16,f32} and mg_q4_xmx_m16_i8_{bf16,f32}.
// ============================================================================================================
typedef ushort mg_ushort64 __attribute__((ext_vector_type(64)));
mg_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#define MG_AROW(XB, RB) as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, \
    8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))

// Grid: (ceil(N / 64), ceil(M / 32), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_xmx_m32_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uchar* restrict Wp,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 32;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const int K2   = K >> 1;
    const global uchar* wrow = Wp + (size_t)wcol * (size_t)K2;

    const bool has_m1 = (rm0 + 8  < M);
    const bool has_m2 = (rm0 + 16 < M);
    const bool has_m3 = (rm0 + 24 < M);
    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0;

    for (int g = 0; g < G; ++g) {
        int8 c0 = (int8)(0), c1 = c0, c2 = c0, c3 = c0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint4 wq0 = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
            const uint4 wq1 = *(const global uint4*)(wrow + (((size_t)k0 + 32ULL) >> 1));
            const mg_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A_i8, K - 1, M - 1, K - 1, (int2)(k0 >> 1, rm0));
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq0.x);
                const uint2 p1 = mg_q4_u32_to_i8x8(wq0.y);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq0.z);
                const uint2 p3 = mg_q4_u32_to_i8x8(wq0.w);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 0), b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 1), b0, c1);
                if (has_m2) c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 2), b0, c2);
                if (has_m3) c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 3), b0, c3);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq1.x);
                const uint2 p1 = mg_q4_u32_to_i8x8(wq1.y);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq1.z);
                const uint2 p3 = mg_q4_u32_to_i8x8(wq1.w);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 4), b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 5), b1, c1);
                if (has_m2) c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 6), b1, c2);
                if (has_m3) c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 7), b1, c3);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        const global float* gsg = A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0;
        const float8 sa0 = mg_load_half8_bounded(A_sc + rm0, M - rm0);
        const float8 gs0 = mg_load_f8_bounded(gsg, M - rm0);
        f0 = fma(convert_float8(c0) * sc_w, sa0, fma(gs0, (float8)(sc_off), f0));
        if (has_m1) {
            const float8 sa1 = mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8));
            const float8 gs1 = mg_load_f8_bounded(gsg + 8, M - (rm0 + 8));
            f1 = fma(convert_float8(c1) * sc_w, sa1, fma(gs1, (float8)(sc_off), f1));
        }
        if (has_m2) {
            const float8 sa2 = mg_load_half8_bounded(A_sc + rm0 + 16, M - (rm0 + 16));
            const float8 gs2 = mg_load_f8_bounded(gsg + 16, M - (rm0 + 16));
            f2 = fma(convert_float8(c2) * sc_w, sa2, fma(gs2, (float8)(sc_off), f2));
        }
        if (has_m3) {
            const float8 sa3 = mg_load_half8_bounded(A_sc + rm0 + 24, M - (rm0 + 24));
            const float8 gs3 = mg_load_f8_bounded(gsg + 24, M - (rm0 + 24));
            f3 = fma(convert_float8(c3) * sc_w, sa3, fma(gs3, (float8)(sc_off), f3));
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)      C[(size_t)(rm0 + r)      * (size_t)N + (size_t)col] = mg_f2bf(f0[r]);
            if (rm0 + 8 + r < M)  C[(size_t)(rm0 + 8 + r)  * (size_t)N + (size_t)col] = mg_f2bf(f1[r]);
            if (rm0 + 16 + r < M) C[(size_t)(rm0 + 16 + r) * (size_t)N + (size_t)col] = mg_f2bf(f2[r]);
            if (rm0 + 24 + r < M) C[(size_t)(rm0 + 24 + r) * (size_t)N + (size_t)col] = mg_f2bf(f3[r]);
        }
    }
}

// Grid: (ceil(N / 64), ceil(M / 32), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_xmx_m32_i8_f32(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uchar* restrict Wp,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global float*       restrict C,
    const int M, const int K, const int N,
    const float out_mult, const float softcap
) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 32;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const int K2   = K >> 1;
    const global uchar* wrow = Wp + (size_t)wcol * (size_t)K2;

    const bool has_m1 = (rm0 + 8  < M);
    const bool has_m2 = (rm0 + 16 < M);
    const bool has_m3 = (rm0 + 24 < M);
    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0;

    for (int g = 0; g < G; ++g) {
        int8 c0 = (int8)(0), c1 = c0, c2 = c0, c3 = c0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint4 wq0 = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
            const uint4 wq1 = *(const global uint4*)(wrow + (((size_t)k0 + 32ULL) >> 1));
            const mg_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A_i8, K - 1, M - 1, K - 1, (int2)(k0 >> 1, rm0));
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq0.x);
                const uint2 p1 = mg_q4_u32_to_i8x8(wq0.y);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq0.z);
                const uint2 p3 = mg_q4_u32_to_i8x8(wq0.w);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 0), b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 1), b0, c1);
                if (has_m2) c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 2), b0, c2);
                if (has_m3) c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 3), b0, c3);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq1.x);
                const uint2 p1 = mg_q4_u32_to_i8x8(wq1.y);
                const uint2 p2 = mg_q4_u32_to_i8x8(wq1.z);
                const uint2 p3 = mg_q4_u32_to_i8x8(wq1.w);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 4), b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 5), b1, c1);
                if (has_m2) c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 6), b1, c2);
                if (has_m3) c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 7), b1, c3);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        const global float* gsg = A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0;
        const float8 sa0 = mg_load_half8_bounded(A_sc + rm0, M - rm0);
        const float8 gs0 = mg_load_f8_bounded(gsg, M - rm0);
        f0 = fma(convert_float8(c0) * sc_w, sa0, fma(gs0, (float8)(sc_off), f0));
        if (has_m1) {
            const float8 sa1 = mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8));
            const float8 gs1 = mg_load_f8_bounded(gsg + 8, M - (rm0 + 8));
            f1 = fma(convert_float8(c1) * sc_w, sa1, fma(gs1, (float8)(sc_off), f1));
        }
        if (has_m2) {
            const float8 sa2 = mg_load_half8_bounded(A_sc + rm0 + 16, M - (rm0 + 16));
            const float8 gs2 = mg_load_f8_bounded(gsg + 16, M - (rm0 + 16));
            f2 = fma(convert_float8(c2) * sc_w, sa2, fma(gs2, (float8)(sc_off), f2));
        }
        if (has_m3) {
            const float8 sa3 = mg_load_half8_bounded(A_sc + rm0 + 24, M - (rm0 + 24));
            const float8 gs3 = mg_load_f8_bounded(gsg + 24, M - (rm0 + 24));
            f3 = fma(convert_float8(c3) * sc_w, sa3, fma(gs3, (float8)(sc_off), f3));
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)      C[(size_t)(rm0 + r)      * (size_t)N + (size_t)col] = mg_softcap(f0[r], out_mult, softcap);
            if (rm0 + 8 + r < M)  C[(size_t)(rm0 + 8 + r)  * (size_t)N + (size_t)col] = mg_softcap(f1[r], out_mult, softcap);
            if (rm0 + 16 + r < M) C[(size_t)(rm0 + 16 + r) * (size_t)N + (size_t)col] = mg_softcap(f2[r], out_mult, softcap);
            if (rm0 + 24 + r < M) C[(size_t)(rm0 + 24 + r) * (size_t)N + (size_t)col] = mg_softcap(f3[r], out_mult, softcap);
        }
    }
}

// ============================================================================================================
// 29c-f. Split-K 128-GRF Direct Register-Unpack XMX INT8 GEMMs (tile_n=16, 0 B spill on bmg_g21 / bmg_g31).
//   Raises WG count & DRAM/L2 concurrency on narrow-N / large-K projections (mlp_down, o_proj, batched lm_head).
// ============================================================================================================

// 29c. M<=16, split-K=4 contiguous G chunks, tile_n=16, local=(64,1,1) -> 3 KiB SLM.
// Grid: (ceil(N / 16), ceil(M / 16), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_xmx_m16_sk4_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uchar* restrict Wp,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int K, const int N
) {
    local float s_acc[3][2][8][16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const int K2   = K >> 1;
    const global uchar* wrow = Wp + (size_t)wcol * (size_t)K2;
    const bool has_m1 = (rm0 + 8 < M);
    const float8 sa0 = mg_load_half8_bounded(A_sc + rm0, M - rm0);
    const float8 sa1 = has_m1 ? mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8)) : (float8)(0.0f);
    float8 f0 = (float8)(0.0f), f1 = f0;

    const int g_chunk = (G + 3) >> 2;
    const int g0 = sg * g_chunk;
    const int g1 = min(G, g0 + g_chunk);
    for (int g = g0; g < g1; ++g) {
        int8 c0 = (int8)(0), c1 = c0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint4 wq0 = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
            const uint4 wq1 = *(const global uint4*)(wrow + (((size_t)k0 + 32ULL) >> 1));
            short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab);
                a00 = as_short8(vload8(0, &ab[0])); a01 = as_short8(vload8(0, &ab[8]));
            }
            if (has_m1) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab);
                a10 = as_short8(vload8(0, &ab[0])); a11 = as_short8(vload8(0, &ab[8]));
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq0.x), p1 = mg_q4_u32_to_i8x8(wq0.y), p2 = mg_q4_u32_to_i8x8(wq0.z), p3 = mg_q4_u32_to_i8x8(wq0.w);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a00, b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a10, b0, c1);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq1.x), p1 = mg_q4_u32_to_i8x8(wq1.y), p2 = mg_q4_u32_to_i8x8(wq1.z), p3 = mg_q4_u32_to_i8x8(wq1.w);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a01, b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a11, b1, c1);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        const global float* gsg = A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0;
        f0 = fma(convert_float8(c0) * sc_w, sa0, fma(mg_load_f8_bounded(gsg, M - rm0), (float8)(sc_off), f0));
        if (has_m1) f1 = fma(convert_float8(c1) * sc_w, sa1, fma(mg_load_f8_bounded(gsg + 8, M - (rm0 + 8)), (float8)(sc_off), f1));
    }
    if (sg > 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_acc[sg - 1][0][r][lane] = f0[r];
            s_acc[sg - 1][1][r][lane] = f1[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)     C[(size_t)(rm0 + r)     * (size_t)N + (size_t)col] = mg_f2bf(f0[r] + s_acc[0][0][r][lane] + s_acc[1][0][r][lane] + s_acc[2][0][r][lane]);
            if (rm0 + 8 + r < M) C[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = mg_f2bf(f1[r] + s_acc[0][1][r][lane] + s_acc[1][1][r][lane] + s_acc[2][1][r][lane]);
        }
    }
}

// 29d. M<=16, split-K=8 contiguous G chunks, tile_n=16, local=(128,1,1) -> 7 KiB SLM.
// Grid: (ceil(N / 16), ceil(M / 16), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_xmx_m16_sk8_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uchar* restrict Wp,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int K, const int N
) {
    local float s_acc[7][2][8][16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const int K2   = K >> 1;
    const global uchar* wrow = Wp + (size_t)wcol * (size_t)K2;
    const bool has_m1 = (rm0 + 8 < M);
    const float8 sa0 = mg_load_half8_bounded(A_sc + rm0, M - rm0);
    const float8 sa1 = has_m1 ? mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8)) : (float8)(0.0f);
    float8 f0 = (float8)(0.0f), f1 = f0;

    const int g_chunk = (G + 7) >> 3;
    const int g0 = sg * g_chunk;
    const int g1 = min(G, g0 + g_chunk);
    for (int g = g0; g < g1; ++g) {
        int8 c0 = (int8)(0), c1 = c0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint4 wq0 = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
            const uint4 wq1 = *(const global uint4*)(wrow + (((size_t)k0 + 32ULL) >> 1));
            short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab);
                a00 = as_short8(vload8(0, &ab[0])); a01 = as_short8(vload8(0, &ab[8]));
            }
            if (has_m1) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab);
                a10 = as_short8(vload8(0, &ab[0])); a11 = as_short8(vload8(0, &ab[8]));
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq0.x), p1 = mg_q4_u32_to_i8x8(wq0.y), p2 = mg_q4_u32_to_i8x8(wq0.z), p3 = mg_q4_u32_to_i8x8(wq0.w);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a00, b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a10, b0, c1);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq1.x), p1 = mg_q4_u32_to_i8x8(wq1.y), p2 = mg_q4_u32_to_i8x8(wq1.z), p3 = mg_q4_u32_to_i8x8(wq1.w);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a01, b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a11, b1, c1);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        const global float* gsg = A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0;
        f0 = fma(convert_float8(c0) * sc_w, sa0, fma(mg_load_f8_bounded(gsg, M - rm0), (float8)(sc_off), f0));
        if (has_m1) f1 = fma(convert_float8(c1) * sc_w, sa1, fma(mg_load_f8_bounded(gsg + 8, M - (rm0 + 8)), (float8)(sc_off), f1));
    }
    if (sg > 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_acc[sg - 1][0][r][lane] = f0[r];
            s_acc[sg - 1][1][r][lane] = f1[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M) {
                float s = f0[r];
                #pragma unroll
                for (int i = 0; i < 7; ++i) s += s_acc[i][0][r][lane];
                C[(size_t)(rm0 + r) * (size_t)N + (size_t)col] = mg_f2bf(s);
            }
            if (rm0 + 8 + r < M) {
                float s = f1[r];
                #pragma unroll
                for (int i = 0; i < 7; ++i) s += s_acc[i][1][r][lane];
                C[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = mg_f2bf(s);
            }
        }
    }
}

// 29c-t16. Coalesced 16-row-tiled M<=16, split-K=4 contiguous G chunks, tile_n=16, local=(64,1,1) -> 3 KiB SLM.
// Grid: (N / 16, ceil(M / 16), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_t16_xmx_m16_sk4_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uint*  restrict Wp_t16,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int K, const int N
) {
    local float s_acc[3][2][8][16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const global uint* wtile = Wp_t16 + (size_t)(n0 >> 4) * (size_t)(K >> 5) * 64ULL;
    const bool has_m1 = (rm0 + 8 < M);
    const float8 sa0 = mg_load_half8_bounded(A_sc + rm0, M - rm0);
    const float8 sa1 = has_m1 ? mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8)) : (float8)(0.0f);
    float8 f0 = (float8)(0.0f), f1 = f0;

    const int g_chunk = (G + 3) >> 2;
    const int g0 = sg * g_chunk;
    const int g1 = min(G, g0 + g_chunk);
    for (int g = g0; g < g1; ++g) {
        int8 c0 = (int8)(0), c1 = c0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint8 wq = intel_sub_group_block_read8(wtile + (size_t)(k0 >> 5) * 64ULL);
            short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab);
                a00 = as_short8(vload8(0, &ab[0])); a01 = as_short8(vload8(0, &ab[8]));
            }
            if (has_m1) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab);
                a10 = as_short8(vload8(0, &ab[0])); a11 = as_short8(vload8(0, &ab[8]));
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq.s0), p1 = mg_q4_u32_to_i8x8(wq.s1), p2 = mg_q4_u32_to_i8x8(wq.s2), p3 = mg_q4_u32_to_i8x8(wq.s3);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a00, b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a10, b0, c1);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq.s4), p1 = mg_q4_u32_to_i8x8(wq.s5), p2 = mg_q4_u32_to_i8x8(wq.s6), p3 = mg_q4_u32_to_i8x8(wq.s7);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a01, b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a11, b1, c1);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        const global float* gsg = A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0;
        f0 = fma(convert_float8(c0) * sc_w, sa0, fma(mg_load_f8_bounded(gsg, M - rm0), (float8)(sc_off), f0));
        if (has_m1) f1 = fma(convert_float8(c1) * sc_w, sa1, fma(mg_load_f8_bounded(gsg + 8, M - (rm0 + 8)), (float8)(sc_off), f1));
    }
    if (sg > 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_acc[sg - 1][0][r][lane] = f0[r];
            s_acc[sg - 1][1][r][lane] = f1[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)     C[(size_t)(rm0 + r)     * (size_t)N + (size_t)col] = mg_f2bf(f0[r] + s_acc[0][0][r][lane] + s_acc[1][0][r][lane] + s_acc[2][0][r][lane]);
            if (rm0 + 8 + r < M) C[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = mg_f2bf(f1[r] + s_acc[0][1][r][lane] + s_acc[1][1][r][lane] + s_acc[2][1][r][lane]);
        }
    }
}

// 29d-t16. Coalesced 16-row-tiled M<=16, split-K=8 contiguous G chunks, tile_n=16, local=(128,1,1) -> 7 KiB SLM.
// Grid: (N / 16, ceil(M / 16), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_t16_xmx_m16_sk8_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uint*  restrict Wp_t16,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int K, const int N
) {
    local float s_acc[7][2][8][16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const global uint* wtile = Wp_t16 + (size_t)(n0 >> 4) * (size_t)(K >> 5) * 64ULL;
    const bool has_m1 = (rm0 + 8 < M);
    const float8 sa0 = mg_load_half8_bounded(A_sc + rm0, M - rm0);
    const float8 sa1 = has_m1 ? mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8)) : (float8)(0.0f);
    float8 f0 = (float8)(0.0f), f1 = f0;

    const int g_chunk = (G + 7) >> 3;
    const int g0 = sg * g_chunk;
    const int g1 = min(G, g0 + g_chunk);
    for (int g = g0; g < g1; ++g) {
        int8 c0 = (int8)(0), c1 = c0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint8 wq = intel_sub_group_block_read8(wtile + (size_t)(k0 >> 5) * 64ULL);
            short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab);
                a00 = as_short8(vload8(0, &ab[0])); a01 = as_short8(vload8(0, &ab[8]));
            }
            if (has_m1) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab);
                a10 = as_short8(vload8(0, &ab[0])); a11 = as_short8(vload8(0, &ab[8]));
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq.s0), p1 = mg_q4_u32_to_i8x8(wq.s1), p2 = mg_q4_u32_to_i8x8(wq.s2), p3 = mg_q4_u32_to_i8x8(wq.s3);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a00, b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a10, b0, c1);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq.s4), p1 = mg_q4_u32_to_i8x8(wq.s5), p2 = mg_q4_u32_to_i8x8(wq.s6), p3 = mg_q4_u32_to_i8x8(wq.s7);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(a01, b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(a11, b1, c1);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        const global float* gsg = A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0;
        f0 = fma(convert_float8(c0) * sc_w, sa0, fma(mg_load_f8_bounded(gsg, M - rm0), (float8)(sc_off), f0));
        if (has_m1) f1 = fma(convert_float8(c1) * sc_w, sa1, fma(mg_load_f8_bounded(gsg + 8, M - (rm0 + 8)), (float8)(sc_off), f1));
    }
    if (sg > 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_acc[sg - 1][0][r][lane] = f0[r];
            s_acc[sg - 1][1][r][lane] = f1[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M) {
                float s = f0[r];
                #pragma unroll
                for (int i = 0; i < 7; ++i) s += s_acc[i][0][r][lane];
                C[(size_t)(rm0 + r) * (size_t)N + (size_t)col] = mg_f2bf(s);
            }
            if (rm0 + 8 + r < M) {
                float s = f1[r];
                #pragma unroll
                for (int i = 0; i < 7; ++i) s += s_acc[i][1][r][lane];
                C[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = mg_f2bf(s);
            }
        }
    }
}

// 29e. M<=32, split-K=8 contiguous G chunks, tile_n=16, local=(128,1,1) -> 14 KiB SLM.
// Grid: (ceil(N / 16), ceil(M / 32), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_xmx_m32_sk8_i8_bf16(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uchar* restrict Wp,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int K, const int N
) {
    local float s_acc[7][4][8][16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    const int rm0  = (int)get_group_id(1) * 32;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const int K2   = K >> 1;
    const global uchar* wrow = Wp + (size_t)wcol * (size_t)K2;
    const bool has_m1 = (rm0 + 8  < M);
    const bool has_m2 = (rm0 + 16 < M);
    const bool has_m3 = (rm0 + 24 < M);
    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0;

    const int g_chunk = (G + 7) >> 3;
    const int g0 = sg * g_chunk;
    const int g1 = min(G, g0 + g_chunk);
    for (int g = g0; g < g1; ++g) {
        int8 c0 = (int8)(0), c1 = c0, c2 = c0, c3 = c0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint4 wq0 = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
            const uint4 wq1 = *(const global uint4*)(wrow + (((size_t)k0 + 32ULL) >> 1));
            const mg_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A_i8, K - 1, M - 1, K - 1, (int2)(k0 >> 1, rm0));
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq0.x), p1 = mg_q4_u32_to_i8x8(wq0.y), p2 = mg_q4_u32_to_i8x8(wq0.z), p3 = mg_q4_u32_to_i8x8(wq0.w);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 0), b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 1), b0, c1);
                if (has_m2) c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 2), b0, c2);
                if (has_m3) c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 3), b0, c3);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq1.x), p1 = mg_q4_u32_to_i8x8(wq1.y), p2 = mg_q4_u32_to_i8x8(wq1.z), p3 = mg_q4_u32_to_i8x8(wq1.w);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 4), b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 5), b1, c1);
                if (has_m2) c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 6), b1, c2);
                if (has_m3) c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 7), b1, c3);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        const global float* gsg = A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0;
        f0 = fma(convert_float8(c0) * sc_w, mg_load_half8_bounded(A_sc + rm0, M - rm0), fma(mg_load_f8_bounded(gsg, M - rm0), (float8)(sc_off), f0));
        if (has_m1) f1 = fma(convert_float8(c1) * sc_w, mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8)), fma(mg_load_f8_bounded(gsg + 8, M - (rm0 + 8)), (float8)(sc_off), f1));
        if (has_m2) f2 = fma(convert_float8(c2) * sc_w, mg_load_half8_bounded(A_sc + rm0 + 16, M - (rm0 + 16)), fma(mg_load_f8_bounded(gsg + 16, M - (rm0 + 16)), (float8)(sc_off), f2));
        if (has_m3) f3 = fma(convert_float8(c3) * sc_w, mg_load_half8_bounded(A_sc + rm0 + 24, M - (rm0 + 24)), fma(mg_load_f8_bounded(gsg + 24, M - (rm0 + 24)), (float8)(sc_off), f3));
    }
    if (sg > 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_acc[sg - 1][0][r][lane] = f0[r]; s_acc[sg - 1][1][r][lane] = f1[r];
            s_acc[sg - 1][2][r][lane] = f2[r]; s_acc[sg - 1][3][r][lane] = f3[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)      { float s = f0[r]; for (int i = 0; i < 7; ++i) s += s_acc[i][0][r][lane]; C[(size_t)(rm0 + r)      * (size_t)N + (size_t)col] = mg_f2bf(s); }
            if (rm0 + 8 + r < M)  { float s = f1[r]; for (int i = 0; i < 7; ++i) s += s_acc[i][1][r][lane]; C[(size_t)(rm0 + 8 + r)  * (size_t)N + (size_t)col] = mg_f2bf(s); }
            if (rm0 + 16 + r < M) { float s = f2[r]; for (int i = 0; i < 7; ++i) s += s_acc[i][2][r][lane]; C[(size_t)(rm0 + 16 + r) * (size_t)N + (size_t)col] = mg_f2bf(s); }
            if (rm0 + 24 + r < M) { float s = f3[r]; for (int i = 0; i < 7; ++i) s += s_acc[i][3][r][lane]; C[(size_t)(rm0 + 24 + r) * (size_t)N + (size_t)col] = mg_f2bf(s); }
        }
    }
}

// 29f. M<=32 LM-head, split-K=4 strided G, tile_n=16, local=(64,1,1) -> 6 KiB SLM.
// Grid: (ceil(N / 16), ceil(M / 32), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_xmx_m32_sk4_i8_f32(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uchar* restrict Wp,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global float*       restrict C,
    const int M, const int K, const int N,
    const float out_mult, const float softcap
) {
    local float s_acc[3][4][8][16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    const int rm0  = (int)get_group_id(1) * 32;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const int K2   = K >> 1;
    const global uchar* wrow = Wp + (size_t)wcol * (size_t)K2;
    const bool has_m1 = (rm0 + 8  < M);
    const bool has_m2 = (rm0 + 16 < M);
    const bool has_m3 = (rm0 + 24 < M);
    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0;

    for (int g = sg; g < G; g += 4) {
        int8 c0 = (int8)(0), c1 = c0, c2 = c0, c3 = c0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int k0 = (g << 8) + (s << 6);
            const uint4 wq0 = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
            const uint4 wq1 = *(const global uint4*)(wrow + (((size_t)k0 + 32ULL) >> 1));
            const mg_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A_i8, K - 1, M - 1, K - 1, (int2)(k0 >> 1, rm0));
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq0.x), p1 = mg_q4_u32_to_i8x8(wq0.y), p2 = mg_q4_u32_to_i8x8(wq0.z), p3 = mg_q4_u32_to_i8x8(wq0.w);
                const int8 b0 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 0), b0, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 1), b0, c1);
                if (has_m2) c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 2), b0, c2);
                if (has_m3) c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 3), b0, c3);
            }
            {
                const uint2 p0 = mg_q4_u32_to_i8x8(wq1.x), p1 = mg_q4_u32_to_i8x8(wq1.y), p2 = mg_q4_u32_to_i8x8(wq1.z), p3 = mg_q4_u32_to_i8x8(wq1.w);
                const int8 b1 = as_int8((uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
                c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 4), b1, c0);
                if (has_m1) c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 5), b1, c1);
                if (has_m2) c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 6), b1, c2);
                if (has_m3) c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 7), b1, c3);
            }
        }
        const size_t gn    = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc_w   = (float)Wsc_T[gn];
        const float sc_off = sc_w * (float)Woff_T[gn];
        const global float* gsg = A_gsum_T + (size_t)g * (size_t)M + (size_t)rm0;
        f0 = fma(convert_float8(c0) * sc_w, mg_load_half8_bounded(A_sc + rm0, M - rm0), fma(mg_load_f8_bounded(gsg, M - rm0), (float8)(sc_off), f0));
        if (has_m1) f1 = fma(convert_float8(c1) * sc_w, mg_load_half8_bounded(A_sc + rm0 + 8, M - (rm0 + 8)), fma(mg_load_f8_bounded(gsg + 8, M - (rm0 + 8)), (float8)(sc_off), f1));
        if (has_m2) f2 = fma(convert_float8(c2) * sc_w, mg_load_half8_bounded(A_sc + rm0 + 16, M - (rm0 + 16)), fma(mg_load_f8_bounded(gsg + 16, M - (rm0 + 16)), (float8)(sc_off), f2));
        if (has_m3) f3 = fma(convert_float8(c3) * sc_w, mg_load_half8_bounded(A_sc + rm0 + 24, M - (rm0 + 24)), fma(mg_load_f8_bounded(gsg + 24, M - (rm0 + 24)), (float8)(sc_off), f3));
    }
    if (sg > 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_acc[sg - 1][0][r][lane] = f0[r]; s_acc[sg - 1][1][r][lane] = f1[r];
            s_acc[sg - 1][2][r][lane] = f2[r]; s_acc[sg - 1][3][r][lane] = f3[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)      C[(size_t)(rm0 + r)      * (size_t)N + (size_t)col] = mg_softcap(f0[r] + s_acc[0][0][r][lane] + s_acc[1][0][r][lane] + s_acc[2][0][r][lane], out_mult, softcap);
            if (rm0 + 8 + r < M)  C[(size_t)(rm0 + 8 + r)  * (size_t)N + (size_t)col] = mg_softcap(f1[r] + s_acc[0][1][r][lane] + s_acc[1][1][r][lane] + s_acc[2][1][r][lane], out_mult, softcap);
            if (rm0 + 16 + r < M) C[(size_t)(rm0 + 16 + r) * (size_t)N + (size_t)col] = mg_softcap(f2[r] + s_acc[0][2][r][lane] + s_acc[1][2][r][lane] + s_acc[2][2][r][lane], out_mult, softcap);
            if (rm0 + 24 + r < M) C[(size_t)(rm0 + 24 + r) * (size_t)N + (size_t)col] = mg_softcap(f3[r] + s_acc[0][3][r][lane] + s_acc[1][3][r][lane] + s_acc[2][3][r][lane], out_mult, softcap);
        }
    }
}

// N1a. Single-Launch Direct Register-Unpack M<=16 NVFP4 XMX BF16 Verify GEMM -> BF16 (128-GRF, 0 B SLM, 0 barriers!).
//      Reads Wp/Wsc_e4m3 ONCE directly into registers. K % 32 == 0, N % 16 == 0.
// Grid: (ceil(N / 64), ceil(M / 16), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_nvfp4_xmx_m16_bf16(
    const global ushort* restrict A,
    const global uchar*  restrict Wp,
    const global uchar*  restrict Wsc_e4m3,
    const float Wsc2,
    global ushort*       restrict C,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int K2   = K >> 1;
    const int K16  = K >> 4;
    const int a_pitch = K * 2;
    const float sc2_16k = Wsc2 * 16384.0f;
    const global uchar* wrow = Wp       + (size_t)wcol * (size_t)K2;
    const global uchar* srow = Wsc_e4m3 + (size_t)wcol * (size_t)K16;

    const bool has_m1 = (rm0 + 8 < M);
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f);

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
        const uint4 wq = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
        const uint sp  = (uint)(*(const global ushort*)(srow + (k0 >> 4)));
        short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(k0, rm0), ab);
            a00 = as_short8(vload8(0, &ab[0]));
            a01 = as_short8(vload8(0, &ab[8]));
        }
        if (has_m1) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(k0, rm0 + 8), ab);
            a10 = as_short8(vload8(0, &ab[0]));
            a11 = as_short8(vload8(0, &ab[8]));
        }
        {
            const float s0 = mg_e4m3_to_f(sp & 0xFFu) * sc2_16k;
            const int8 b0 = as_int8((uint8)(mg_nvfp4_u32_to_bf16x8(wq.x, s0),
                                            mg_nvfp4_u32_to_bf16x8(wq.y, s0)));
            f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, f0);
            if (has_m1) f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, f1);
        }
        {
            const float s1 = mg_e4m3_to_f(sp >> 8) * sc2_16k;
            const int8 b1 = as_int8((uint8)(mg_nvfp4_u32_to_bf16x8(wq.z, s1),
                                            mg_nvfp4_u32_to_bf16x8(wq.w, s1)));
            f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, f0);
            if (has_m1) f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, f1);
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)     C[(size_t)(rm0 + r)     * (size_t)N + (size_t)col] = mg_f2bf(f0[r]);
            if (rm0 + 8 + r < M) C[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = mg_f2bf(f1[r]);
        }
    }
}

// N1b. Single-Launch Direct Register-Unpack M<=16 NVFP4 XMX BF16 LM-Head Verify GEMM -> FP32 + softcap (0 B SLM, 0 barriers!).
// Grid: (ceil(N / 64), ceil(M / 16), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_nvfp4_xmx_m16_f32(
    const global ushort* restrict A,
    const global uchar*  restrict Wp,
    const global uchar*  restrict Wsc_e4m3,
    const float Wsc2,
    global float*        restrict C,
    const int M, const int K, const int N,
    const float out_mult, const float softcap
) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int K2   = K >> 1;
    const int K16  = K >> 4;
    const int a_pitch = K * 2;
    const float sc2_16k = Wsc2 * 16384.0f;
    const global uchar* wrow = Wp       + (size_t)wcol * (size_t)K2;
    const global uchar* srow = Wsc_e4m3 + (size_t)wcol * (size_t)K16;

    const bool has_m1 = (rm0 + 8 < M);
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f);

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
        const uint4 wq = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
        const uint sp  = (uint)(*(const global ushort*)(srow + (k0 >> 4)));
        short8 a00, a01, a10 = (short8)(0), a11 = (short8)(0);
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(k0, rm0), ab);
            a00 = as_short8(vload8(0, &ab[0]));
            a01 = as_short8(vload8(0, &ab[8]));
        }
        if (has_m1) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(k0, rm0 + 8), ab);
            a10 = as_short8(vload8(0, &ab[0]));
            a11 = as_short8(vload8(0, &ab[8]));
        }
        {
            const float s0 = mg_e4m3_to_f(sp & 0xFFu) * sc2_16k;
            const int8 b0 = as_int8((uint8)(mg_nvfp4_u32_to_bf16x8(wq.x, s0),
                                            mg_nvfp4_u32_to_bf16x8(wq.y, s0)));
            f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, f0);
            if (has_m1) f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, f1);
        }
        {
            const float s1 = mg_e4m3_to_f(sp >> 8) * sc2_16k;
            const int8 b1 = as_int8((uint8)(mg_nvfp4_u32_to_bf16x8(wq.z, s1),
                                            mg_nvfp4_u32_to_bf16x8(wq.w, s1)));
            f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, f0);
            if (has_m1) f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, f1);
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + r < M)     C[(size_t)(rm0 + r)     * (size_t)N + (size_t)col] = mg_softcap(f0[r], out_mult, softcap);
            if (rm0 + 8 + r < M) C[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = mg_softcap(f1[r], out_mult, softcap);
        }
    }
}

// N2. L2-Strip Dequant-Once NVFP4 -> VNNI BF16 (0 WG barriers, 100% coalesced 64B Wp reads + 512B VNNI W_strip writes).
//     Dequants Wp[n_begin..n_begin+n_cnt, 0..K) into W_strip[n_cnt/16][K/16][8][16] (packed BF16 pairs).
//     n_cnt % 16 == 0, K % 128 == 0. Grid: (ceil(n_cnt / 64), K / 128, 1), Local: (64, 1, 1).
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_nvfp4_strip_dequant_bf16(
    const global uchar* restrict Wp,
    const global uchar* restrict Wsc_e4m3,
    const float Wsc2,
    global uint*        restrict W_strip,
    const int n_begin, const int n_cnt, const int K
) {
    const int sg     = (int)get_sub_group_id();       // 0..3
    const int lane   = (int)get_sub_group_local_id(); // 0..15
    const int nt     = (int)get_group_id(0) * 4 + sg;
    const int nt_tot = n_cnt >> 4;
    if (nt >= nt_tot) return;

    const int G      = K >> 7;
    const int K2     = K >> 1;
    const int K16    = K >> 4;
    const int kb_tot = K16;
    const int n0     = n_begin + nt * 16;
    const int blk_l  = lane >> 1;        // 0..7 (8 gs=16 blocks per 128-K group)
    const int p0     = (lane & 1) << 2;  // 0 or 4 (4 packed BF16 pairs per uint)
    const int g_step = (int)get_num_groups(1);
    const float sc2_16k = Wsc2 * 16384.0f;

    global uint* wt = W_strip + (long)nt * (long)kb_tot * 128L;
    local uint s_T[4][8][8][17];

    for (int g = (int)get_group_id(1); g < G; g += g_step) {
        const size_t ku = ((size_t)g << 4) + (size_t)lane;
        const size_t su = ((size_t)g << 3) + (size_t)blk_l;
        #pragma unroll 1
        for (int r = 0; r < 16; r += 4) {
            const uint w0 = ((const global uint*)(Wp + (size_t)(n0 + r + 0) * (size_t)K2))[ku];
            const uint w1 = ((const global uint*)(Wp + (size_t)(n0 + r + 1) * (size_t)K2))[ku];
            const uint w2 = ((const global uint*)(Wp + (size_t)(n0 + r + 2) * (size_t)K2))[ku];
            const uint w3 = ((const global uint*)(Wp + (size_t)(n0 + r + 3) * (size_t)K2))[ku];
            const float s0 = mg_e4m3_to_f((uint)Wsc_e4m3[(size_t)(n0 + r + 0) * (size_t)K16 + su]) * sc2_16k;
            const float s1 = mg_e4m3_to_f((uint)Wsc_e4m3[(size_t)(n0 + r + 1) * (size_t)K16 + su]) * sc2_16k;
            const float s2 = mg_e4m3_to_f((uint)Wsc_e4m3[(size_t)(n0 + r + 2) * (size_t)K16 + su]) * sc2_16k;
            const float s3 = mg_e4m3_to_f((uint)Wsc_e4m3[(size_t)(n0 + r + 3) * (size_t)K16 + su]) * sc2_16k;
            const uint4 q0 = mg_nvfp4_u32_to_bf16x8(w0, s0);
            const uint4 q1 = mg_nvfp4_u32_to_bf16x8(w1, s1);
            const uint4 q2 = mg_nvfp4_u32_to_bf16x8(w2, s2);
            const uint4 q3 = mg_nvfp4_u32_to_bf16x8(w3, s3);
            s_T[sg][blk_l][p0 + 0][r + 0] = q0.x; s_T[sg][blk_l][p0 + 1][r + 0] = q0.y;
            s_T[sg][blk_l][p0 + 2][r + 0] = q0.z; s_T[sg][blk_l][p0 + 3][r + 0] = q0.w;
            s_T[sg][blk_l][p0 + 0][r + 1] = q1.x; s_T[sg][blk_l][p0 + 1][r + 1] = q1.y;
            s_T[sg][blk_l][p0 + 2][r + 1] = q1.z; s_T[sg][blk_l][p0 + 3][r + 1] = q1.w;
            s_T[sg][blk_l][p0 + 0][r + 2] = q2.x; s_T[sg][blk_l][p0 + 1][r + 2] = q2.y;
            s_T[sg][blk_l][p0 + 2][r + 2] = q2.z; s_T[sg][blk_l][p0 + 3][r + 2] = q2.w;
            s_T[sg][blk_l][p0 + 0][r + 3] = q3.x; s_T[sg][blk_l][p0 + 1][r + 3] = q3.y;
            s_T[sg][blk_l][p0 + 2][r + 3] = q3.z; s_T[sg][blk_l][p0 + 3][r + 3] = q3.w;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        const int kb_base = g << 3;
        #pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            global uint* dst = wt + (long)(kb_base + b) * 128L;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                dst[p * 16 + lane] = s_T[sg][b][p][lane];
            }
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ============================================================================================================
// 23-28. 256-GRF ONLY: Xe2 XMX DPAS High-Throughput Prefill Kernels (BF16, NVFP4, L2-Strip exact QAT INT8)
// ============================================================================================================
// ============================================================================================================
// Graph-Replay Position-Invariant Meta, Tree KV Compaction, Fused DFlash QKV-Split, & Fused TP2 P2P AR+Norm
//   11 lean 128-GRF kernels (0 B spill on bmg_g21 / bmg_g31).
//   step_meta layout (int32[66]): [0]=pos0, [1]=is_tree, [2..33]=depths[32], [34..65]=anc_mask[32]
//   df_meta   layout (int32[4]):  [0]=pos0, [1]=ctx_len, [2]=ctx_start, [3]=reserved
// ============================================================================================================

// M1. Device-meta QK-norm + precomputed-table half-split RoPE (zero pow()) + BF16 KV store (linear & tree).
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_rope_kv_meta_bf16(
    global ushort*       restrict Q,
    const global ushort* restrict K_in,
    const global ushort* restrict V_in,
    global ushort*       restrict K_cache,
    global ushort*       restrict V_cache,
    const global int*    restrict step_meta,
    const global float*  restrict rope_inv_freq,
    const int M, const int H_q, const int H_kv, const int D,
    const int ring_cap, const int use_rope,
    const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid      = (int)get_local_id(0);
    const int sg       = tid >> 4;
    const int lane     = tid & 15;
    const int half_d   = D >> 1;
    const int pos0     = step_meta[0];
    const int is_tree  = step_meta[1];
    const int kv_pos   = pos0 + m;
    const int rope_pos = is_tree ? (pos0 + step_meta[2 + m]) : kv_pos;
    local float sg_red[4];

    if (h_idx < H_q) {
        global ushort* qr = Q + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(qr[i]);
            const float x1 = mg_bf2f(qr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(qr[i]) * inv;
            float x1 = mg_bf2f(qr[i + half_d]) * inv;
            if (use_rope) {
                const float ang = (float)rope_pos * rope_inv_freq[i];
                const float c = cos(ang);
                const float s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            qr[i]          = mg_f2bf(x0);
            qr[i + half_d] = mg_f2bf(x1);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int slot = (ring_cap > 0) ? (kv_pos % ring_cap) : kv_pos;
        const size_t src_off = ((size_t)m * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const size_t dst_off = ((size_t)slot * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const global ushort* kr = K_in + src_off;
        const global ushort* vr = V_in + src_off;
        global ushort* kd = K_cache + dst_off;
        global ushort* vd = V_cache + dst_off;

        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(kr[i]);
            const float x1 = mg_bf2f(kr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps);

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(kr[i]) * inv;
            float x1 = mg_bf2f(kr[i + half_d]) * inv;
            if (use_rope) {
                const float ang = (float)rope_pos * rope_inv_freq[i];
                const float c = cos(ang);
                const float s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            kd[i]          = mg_f2bf(x0);
            kd[i + half_d] = mg_f2bf(x1);
            vd[i]          = vr[i];
            vd[i + half_d] = vr[i + half_d];
        }
    }
}

// M2. Device-meta strided QKVG consumer + precomputed-table RoPE + BF16 KV store (linear & tree).
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_rope_kv_qkvg_meta_bf16(
    const global ushort* restrict qkvg,
    global ushort*       restrict q_out,
    global ushort*       restrict K_cache,
    global ushort*       restrict V_cache,
    const global int*    restrict step_meta,
    const global float*  restrict rope_inv_freq,
    const int M, const int H_q, const int H_kv, const int D,
    const int qkvg_stride, const int ring_cap, const int use_rope,
    const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid      = (int)get_local_id(0);
    const int sg       = tid >> 4;
    const int lane     = tid & 15;
    const int half_d   = D >> 1;
    const int pos0     = step_meta[0];
    const int is_tree  = step_meta[1];
    const int kv_pos   = pos0 + m;
    const int rope_pos = is_tree ? (pos0 + step_meta[2 + m]) : kv_pos;
    const size_t row_base = (size_t)m * (size_t)qkvg_stride;
    local float sg_red[4];

    if (h_idx < H_q) {
        const global ushort* qr = qkvg  + row_base + (size_t)h_idx * (size_t)D;
        global ushort*       qd = q_out + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(qr[i]);
            const float x1 = mg_bf2f(qr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(qr[i]) * inv;
            float x1 = mg_bf2f(qr[i + half_d]) * inv;
            if (use_rope) {
                const float ang = (float)rope_pos * rope_inv_freq[i];
                const float c = cos(ang);
                const float s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            qd[i]          = mg_f2bf(x0);
            qd[i + half_d] = mg_f2bf(x1);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int slot = (ring_cap > 0) ? (kv_pos % ring_cap) : kv_pos;
        const size_t dst_off = ((size_t)slot * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const global ushort* kr = qkvg + row_base + (size_t)(H_q + h_kv) * (size_t)D;
        const global ushort* vr = qkvg + row_base + (size_t)(H_q + H_kv + h_kv) * (size_t)D;
        global ushort* kd = K_cache + dst_off;
        global ushort* vd = V_cache + dst_off;

        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(kr[i]);
            const float x1 = mg_bf2f(kr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps);

        for (int i = tid; i < half_d; i += 64) {
            float x0 = mg_bf2f(kr[i]) * inv;
            float x1 = mg_bf2f(kr[i + half_d]) * inv;
            if (use_rope) {
                const float ang = (float)rope_pos * rope_inv_freq[i];
                const float c = cos(ang);
                const float s = sin(ang);
                const float r0 = fma(x0, c, -x1 * s);
                const float r1 = fma(x1, c,  x0 * s);
                x0 = r0;
                x1 = r1;
            }
            kd[i]          = mg_f2bf(x0);
            kd[i + half_d] = mg_f2bf(x1);
            vd[i]          = vr[i];
            vd[i + half_d] = vr[i + half_d];
        }
    }
}

// M3. Device-meta Global NoPE QK-norm + QAT fractional_q4 (gs=32) KV store.
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_kv_q4_global_meta(
    global ushort*       restrict Q,
    const global ushort* restrict K_in,
    const global ushort* restrict V_in,
    global uchar*        restrict K_q4,
    global half*         restrict K_sc,
    global half*         restrict K_off,
    global uchar*        restrict V_q4,
    global half*         restrict V_sc,
    global half*         restrict V_off,
    const global int*    restrict step_meta,
    const int M, const int H_q, const int H_kv, const int D,
    const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid  = (int)get_local_id(0);
    const int sg   = tid >> 4;
    const int lane = tid & 15;
    const int D2   = D >> 1;
    const int D32  = D >> 5;
    local float sg_red[4];

    if (h_idx < H_q) {
        global ushort* qr = Q + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(qr[2 * i]);
            const float x1 = mg_bf2f(qr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < D2; i += 64) {
            qr[2 * i]     = mg_f2bf(mg_bf2f(qr[2 * i])     * inv);
            qr[2 * i + 1] = mg_f2bf(mg_bf2f(qr[2 * i + 1]) * inv);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int pos  = step_meta[0] + m;
        const size_t src_off = ((size_t)m * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        const size_t q4_base = ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D2;
        const size_t sc_base = ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D32;
        const global ushort* kr = K_in + src_off;
        const global ushort* vr = V_in + src_off;

        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(kr[2 * i]);
            const float x1 = mg_bf2f(kr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv_k = rsqrt(tot / (float)D + eps);

        for (int g = sg; g < D32; g += 4) {
            const int d0 = (g << 5) + (lane << 1);
            {
                const float k0 = mg_bf2f(kr[d0])     * inv_k;
                const float k1 = mg_bf2f(kr[d0 + 1]) * inv_k;
                const float low  = sub_group_reduce_min(fmin(k0, k1));
                const float high = sub_group_reduce_max(fmax(k0, k1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(k0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(k1 * inv_s - off_f), 0, 15);
                K_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    K_sc[sc_base + (size_t)g]  = sc_h;
                    K_off[sc_base + (size_t)g] = off_h;
                }
            }
            {
                const float v0 = mg_bf2f(vr[d0]);
                const float v1 = mg_bf2f(vr[d0 + 1]);
                const float low  = sub_group_reduce_min(fmin(v0, v1));
                const float high = sub_group_reduce_max(fmax(v0, v1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(v0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(v1 * inv_s - off_f), 0, 15);
                V_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    V_sc[sc_base + (size_t)g]  = sc_h;
                    V_off[sc_base + (size_t)g] = off_h;
                }
            }
        }
    }
}

// M4. Device-meta strided QKVG consumer for Global NoPE QK-norm + QAT fractional_q4 (gs=32) KV store.
// Grid: (H_q + H_kv, M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_qk_norm_kv_q4_global_qkvg_meta(
    const global ushort* restrict qkvg,
    global ushort*       restrict q_out,
    global uchar*        restrict K_q4,
    global half*         restrict K_sc,
    global half*         restrict K_off,
    global uchar*        restrict V_q4,
    global half*         restrict V_sc,
    global half*         restrict V_off,
    const global int*    restrict step_meta,
    const int M, const int H_q, const int H_kv, const int D,
    const int qkvg_stride, const float qk_scale, const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= M || h_idx >= H_q + H_kv) return;

    const int tid  = (int)get_local_id(0);
    const int sg   = tid >> 4;
    const int lane = tid & 15;
    const int D2   = D >> 1;
    const int D32  = D >> 5;
    const size_t row_base = (size_t)m * (size_t)qkvg_stride;
    local float sg_red[4];

    if (h_idx < H_q) {
        const global ushort* qr = qkvg  + row_base + (size_t)h_idx * (size_t)D;
        global ushort*       qd = q_out + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(qr[2 * i]);
            const float x1 = mg_bf2f(qr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps) * qk_scale;

        for (int i = tid; i < D2; i += 64) {
            qd[2 * i]     = mg_f2bf(mg_bf2f(qr[2 * i])     * inv);
            qd[2 * i + 1] = mg_f2bf(mg_bf2f(qr[2 * i + 1]) * inv);
        }
    } else {
        const int h_kv = h_idx - H_q;
        const int pos  = step_meta[0] + m;
        const size_t q4_base = ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D2;
        const size_t sc_base = ((size_t)pos * (size_t)H_kv + (size_t)h_kv) * (size_t)D32;
        const global ushort* kr = qkvg + row_base + (size_t)(H_q + h_kv) * (size_t)D;
        const global ushort* vr = qkvg + row_base + (size_t)(H_q + H_kv + h_kv) * (size_t)D;

        float sum2 = 0.0f;
        for (int i = tid; i < D2; i += 64) {
            const float x0 = mg_bf2f(kr[2 * i]);
            const float x1 = mg_bf2f(kr[2 * i + 1]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv_k = rsqrt(tot / (float)D + eps);

        for (int g = sg; g < D32; g += 4) {
            const int d0 = (g << 5) + (lane << 1);
            {
                const float k0 = mg_bf2f(kr[d0])     * inv_k;
                const float k1 = mg_bf2f(kr[d0 + 1]) * inv_k;
                const float low  = sub_group_reduce_min(fmin(k0, k1));
                const float high = sub_group_reduce_max(fmax(k0, k1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(k0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(k1 * inv_s - off_f), 0, 15);
                K_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    K_sc[sc_base + (size_t)g]  = sc_h;
                    K_off[sc_base + (size_t)g] = off_h;
                }
            }
            {
                const float v0 = mg_bf2f(vr[d0]);
                const float v1 = mg_bf2f(vr[d0 + 1]);
                const float low  = sub_group_reduce_min(fmin(v0, v1));
                const float high = sub_group_reduce_max(fmax(v0, v1));
                const float span = high - low;
                const float sc_raw = fmax(fmax(span * (1.0f / 15.0f), 0x1p-24f), fabs(low) * (1.0f / 65000.0f));
                const half  sc_h  = (half)sc_raw;
                const float sc_f  = (float)sc_h;
                const half  off_h = (half)(low / sc_f);
                const float off_f = (float)off_h;
                const float inv_s = 1.0f / sc_f;
                const uint q0 = (uint)clamp((int)rint(v0 * inv_s - off_f), 0, 15);
                const uint q1 = (uint)clamp((int)rint(v1 * inv_s - off_f), 0, 15);
                V_q4[q4_base + (size_t)(g << 4) + (size_t)lane] = (uchar)(q0 | (q1 << 4));
                if (lane == 0) {
                    V_sc[sc_base + (size_t)g]  = sc_h;
                    V_off[sc_base + (size_t)g] = off_h;
                }
            }
        }
    }
}

// M5. 1-launch multi-layer ascending-depth BF16 KV tree compaction (D=128, zero race: path_nodes[d] >= d).
// Grid: (n_layers, H_kv, 1), Local: (16, 1, 1)
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_kv_compact_bf16_all(
    const global ulong* restrict k_ptrs,
    const global ulong* restrict v_ptrs,
    const global int*   restrict ring_caps,
    const global int*   restrict path_nodes,
    const int n_layers, const int pos0, const int n_commit, const int H_kv
) {
    const int li   = (int)get_group_id(0);
    const int hkv  = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (li >= n_layers || hkv >= H_kv) return;

    global ushort* kc = (global ushort*)(uintptr_t)k_ptrs[li];
    global ushort* vc = (global ushort*)(uintptr_t)v_ptrs[li];
    const int rc = ring_caps[li];
    for (int d = 1; d < n_commit; ++d) {
        const int src_node = path_nodes[d];
        if (src_node == d) continue;
        const int src_pos = pos0 + src_node;
        const int dst_pos = pos0 + d;
        const int src_sl  = (rc > 0) ? (src_pos % rc) : src_pos;
        const int dst_sl  = (rc > 0) ? (dst_pos % rc) : dst_pos;
        const size_t src_off = ((size_t)src_sl * (size_t)H_kv + (size_t)hkv) * 128ULL;
        const size_t dst_off = ((size_t)dst_sl * (size_t)H_kv + (size_t)hkv) * 128ULL;
        ((global uint4*)(kc + dst_off))[lane] = ((const global uint4*)(kc + src_off))[lane];
        ((global uint4*)(vc + dst_off))[lane] = ((const global uint4*)(vc + src_off))[lane];
    }
}

// M6. 1-launch multi-layer ascending-depth Q4 Global KV tree compaction (D=128, gs=32, zero race).
// Grid: (n_layers, H_kv, 1), Local: (16, 1, 1)
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_kv_compact_q4_all(
    const global ulong* restrict kq_ptrs,
    const global ulong* restrict ksc_ptrs,
    const global ulong* restrict koff_ptrs,
    const global ulong* restrict vq_ptrs,
    const global ulong* restrict vsc_ptrs,
    const global ulong* restrict voff_ptrs,
    const global int*   restrict path_nodes,
    const int n_layers, const int pos0, const int n_commit, const int H_kv
) {
    const int li   = (int)get_group_id(0);
    const int hkv  = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (li >= n_layers || hkv >= H_kv) return;

    global uchar* kq   = (global uchar*)(uintptr_t)kq_ptrs[li];
    global half*  ksc  = (global half*) (uintptr_t)ksc_ptrs[li];
    global half*  koff = (global half*) (uintptr_t)koff_ptrs[li];
    global uchar* vq   = (global uchar*)(uintptr_t)vq_ptrs[li];
    global half*  vsc  = (global half*) (uintptr_t)vsc_ptrs[li];
    global half*  voff = (global half*) (uintptr_t)voff_ptrs[li];

    for (int d = 1; d < n_commit; ++d) {
        const int src_node = path_nodes[d];
        if (src_node == d) continue;
        const int src_pos = pos0 + src_node;
        const int dst_pos = pos0 + d;
        const size_t src_q = ((size_t)src_pos * (size_t)H_kv + (size_t)hkv) * 64ULL;
        const size_t dst_q = ((size_t)dst_pos * (size_t)H_kv + (size_t)hkv) * 64ULL;
        ((global uint*)(kq + dst_q))[lane] = ((const global uint*)(kq + src_q))[lane];
        ((global uint*)(vq + dst_q))[lane] = ((const global uint*)(vq + src_q))[lane];
        if (lane < 4) {
            const size_t src_s = ((size_t)src_pos * (size_t)H_kv + (size_t)hkv) * 4ULL + (size_t)lane;
            const size_t dst_s = ((size_t)dst_pos * (size_t)H_kv + (size_t)hkv) * 4ULL + (size_t)lane;
            ksc[dst_s]  = ksc[src_s];
            koff[dst_s] = koff[src_s];
            vsc[dst_s]  = vsc[src_s];
            voff[dst_s] = voff[src_s];
        }
    }
}

// M7. 1-launch indexed tap gather for accepted tree path: dst[d, 5*D] = concat_t(tap_t[path_nodes[d], :]).
// Grid: (ceil(D / 256), n_commit, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_pack_taps_indexed_bf16(
    const global ushort* restrict tap0,
    const global ushort* restrict tap1,
    const global ushort* restrict tap2,
    const global ushort* restrict tap3,
    const global ushort* restrict tap4,
    const global int*    restrict path_nodes,
    global ushort*       restrict dst,
    const int n_commit, const int D
) {
    const int d = (int)get_global_id(0);
    const int m = (int)get_group_id(1);
    if (d >= D || m >= n_commit) return;
    const int src_m = path_nodes[m];
    const size_t src_off = (size_t)src_m * (size_t)D + (size_t)d;
    const size_t dst_row = (size_t)m * 5ULL * (size_t)D + (size_t)d;
    dst[dst_row + 0ULL * (size_t)D] = tap0[src_off];
    dst[dst_row + 1ULL * (size_t)D] = tap1[src_off];
    dst[dst_row + 2ULL * (size_t)D] = tap2[src_off];
    dst[dst_row + 3ULL * (size_t)D] = tap3[src_off];
    dst[dst_row + 4ULL * (size_t)D] = tap4[src_off];
}

// M8. Fused DFlash-2 strided QKV split + learned Q/K RMSNorm + precomputed-table RoPE (eliminates 15 d2d_2d + pow()).
// Grid: (H_q + H_kv, B, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_dflash_qkv_norm_rope_split_bf16(
    const global ushort* restrict qkv,
    global ushort*       restrict Q_out,
    global ushort*       restrict K_out,
    global ushort*       restrict V_out,
    const global ushort* restrict q_w,
    const global ushort* restrict k_w,
    const global int*    restrict df_meta,
    const global float*  restrict rope_inv_freq,
    const int B, const int H_q, const int H_kv, const int D,
    const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= B || h_idx >= H_q + H_kv) return;

    const int tid    = (int)get_local_id(0);
    const int sg     = tid >> 4;
    const int lane   = tid & 15;
    const int half_d = D >> 1;
    const int pos    = df_meta[0] + m;
    const int qkv_stride = (H_q + 2 * H_kv) * D;
    const size_t row_base = (size_t)m * (size_t)qkv_stride;
    local float sg_red[4];

    if (h_idx < H_q) {
        const global ushort* sr = qkv   + row_base + (size_t)h_idx * (size_t)D;
        global ushort*       dr = Q_out + ((size_t)m * (size_t)H_q + (size_t)h_idx) * (size_t)D;
        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(sr[i]);
            const float x1 = mg_bf2f(sr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps);
        for (int i = tid; i < half_d; i += 64) {
            const float x0  = mg_bf2f(sr[i])          * inv * mg_bf2f(q_w[i]);
            const float x1  = mg_bf2f(sr[i + half_d]) * inv * mg_bf2f(q_w[i + half_d]);
            const float ang = (float)pos * rope_inv_freq[i];
            const float c = cos(ang);
            const float s = sin(ang);
            dr[i]          = mg_f2bf(fma(x0, c, -x1 * s));
            dr[i + half_d] = mg_f2bf(fma(x1, c,  x0 * s));
        }
    } else {
        const int h_kv = h_idx - H_q;
        const global ushort* kr = qkv + row_base + (size_t)(H_q + h_kv) * (size_t)D;
        const global ushort* vr = qkv + row_base + (size_t)(H_q + H_kv + h_kv) * (size_t)D;
        const size_t dst_off = ((size_t)m * (size_t)H_kv + (size_t)h_kv) * (size_t)D;
        global ushort* kd = K_out + dst_off;
        global ushort* vd = V_out + dst_off;
        float sum2 = 0.0f;
        for (int i = tid; i < half_d; i += 64) {
            const float x0 = mg_bf2f(kr[i]);
            const float x1 = mg_bf2f(kr[i + half_d]);
            sum2 = fma(x0, x0, fma(x1, x1, sum2));
        }
        const float sgs = sub_group_reduce_add(sum2);
        if (lane == 0) sg_red[sg] = sgs;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        const float inv = rsqrt(tot / (float)D + eps);
        for (int i = tid; i < half_d; i += 64) {
            const float x0  = mg_bf2f(kr[i])          * inv * mg_bf2f(k_w[i]);
            const float x1  = mg_bf2f(kr[i + half_d]) * inv * mg_bf2f(k_w[i + half_d]);
            const float ang = (float)pos * rope_inv_freq[i];
            const float c = cos(ang);
            const float s = sin(ang);
            kd[i]          = mg_f2bf(fma(x0, c, -x1 * s));
            kd[i + half_d] = mg_f2bf(fma(x1, c,  x0 * s));
            vd[i]          = vr[i];
            vd[i + half_d] = vr[i + half_d];
        }
    }
}

// M9. Device-meta in-place DFlash-2 Q/K RMSNorm + precomputed-table RoPE (for unfused Q/K/V assistants).
// Grid: (H_q + H_kv, B, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_dflash_qk_norm_rope_meta_bf16(
    global ushort*       restrict Q,
    global ushort*       restrict K,
    const global ushort* restrict q_w,
    const global ushort* restrict k_w,
    const global int*    restrict df_meta,
    const global float*  restrict rope_inv_freq,
    const int B, const int H_q, const int H_kv, const int D,
    const float eps
) {
    const int h_idx = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    if (m >= B || h_idx >= H_q + H_kv) return;

    const int tid    = (int)get_local_id(0);
    const int sg     = tid >> 4;
    const int lane   = tid & 15;
    const int half_d = D >> 1;
    const int pos    = df_meta[0] + m;
    const bool is_q  = (h_idx < H_q);

    global ushort* row = is_q
        ? (Q + ((size_t)m * (size_t)H_q  + (size_t)h_idx) * (size_t)D)
        : (K + ((size_t)m * (size_t)H_kv + (size_t)(h_idx - H_q)) * (size_t)D);
    const global ushort* nw = is_q ? q_w : k_w;

    float sum2 = 0.0f;
    for (int i = tid; i < half_d; i += 64) {
        const float x0 = mg_bf2f(row[i]);
        const float x1 = mg_bf2f(row[i + half_d]);
        sum2 = fma(x0, x0, fma(x1, x1, sum2));
    }
    local float sg_red[4];
    const float sgs = sub_group_reduce_add(sum2);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
    const float inv = rsqrt(tot / (float)D + eps);

    for (int i = tid; i < half_d; i += 64) {
        const float x0  = mg_bf2f(row[i])          * inv * mg_bf2f(nw[i]);
        const float x1  = mg_bf2f(row[i + half_d]) * inv * mg_bf2f(nw[i + half_d]);
        const float ang = (float)pos * rope_inv_freq[i];
        const float c = cos(ang);
        const float s = sin(ang);
        row[i]          = mg_f2bf(fma(x0, c, -x1 * s));
        row[i + half_d] = mg_f2bf(fma(x1, c,  x0 * s));
    }
}

// M10. Fused 0-ULP BF16 TP2 P2P AllReduce + Sandwich Post/Pre RMSNorm (16 KiB SLM, D <= 8192, D % 8 == 0).
//      Eliminates 103 separate AR launches + 103 global d_sub_out round-trips per step on 2x B70!
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_p2p_post_pre_norm_bf16(
    global ushort*       restrict residual,
    const global ushort* restrict sub_out,
    const global ushort* restrict post_w,
    const global ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    global const ulong*  restrict peer_bufs,
    global const ulong*  restrict peer_flags,
    global uint*         restrict sync,
    const int rank, const int M, const int D, const int slot_stride,
    const float post_eps, const float pre_eps, const int pre_centered
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int lid  = (int)get_local_id(0);
    const int peer = 1 - rank;
    const int n8   = D >> 3;

    local uint  ep_slm;
    local int   bail_slm;
    local float sg_red[16];
    local float sg_res[2];
    local uint4 s_ar[1024]; // 16 KiB SLM -> supports D up to 8192 (Muse D=6656 -> 832 uint4)

    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep   = ep_slm;
    const uint slot = ep & 1u;
    const long row_off  = (long)m * (long)D;
    const long slot_off = (long)slot * (long)slot_stride;

    const global uint4* src_v = (const global uint4*)(sub_out + row_off);
    global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);
    for (int v = lid; v < n8; v += 256) pdst[v] = src_v[v];

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* cnt = (volatile global atomic_uint*)(sync + 8);
        const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == (int)get_num_groups(0) - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
            sync[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        }
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        uint spins = 0u;
        while ((int)(atomic_load_explicit(&mf[peer], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; bail = 1; break; }
        }
        bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (bail_slm) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    // Pass 1: ordered BF16 AllReduce into SLM + accumulate RMS of reduced sub_out (0-ULP bit-exact!)
    const global uint4* recv_v = (const global uint4*)(((global ushort*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off);
    float sum2_s = 0.0f;
    for (int v = lid; v < n8; v += 256) {
        const float8 a = mg_unpack_bf16_8(src_v[v]);
        const float8 b = mg_unpack_bf16_8(recv_v[v]);
        const float8 s = (rank == 0) ? (a + b) : (b + a);
        const uint4 pk = mg_pack_bf16_8(s);
        s_ar[v] = pk;
        const float8 sf = mg_unpack_bf16_8(pk);
        sum2_s = fma(sf.s0, sf.s0, fma(sf.s1, sf.s1, fma(sf.s2, sf.s2, fma(sf.s3, sf.s3, sum2_s))));
        sum2_s = fma(sf.s4, sf.s4, fma(sf.s5, sf.s5, fma(sf.s6, sf.s6, fma(sf.s7, sf.s7, sum2_s))));
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float tot = sub_group_reduce_add(sg_red[lid]);
        if (lid == 0) sg_res[0] = rsqrt(tot / (float)D + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    // Pass 2: residual += centered_rmsnorm(s_ar, post_w), write residual & s_ar, accumulate RMS of residual
    global uint4*       rv  = (global uint4*)(residual + row_off);
    const global uint4* pwv = (const global uint4*)post_w;
    const global uint4* prw = (const global uint4*)pre_w;
    global uint4*       nv  = (global uint4*)(norm_out + row_off);

    float sum2_r = 0.0f;
    for (int v = lid; v < n8; v += 256) {
        const float8 u   = mg_unpack_bf16_8(s_ar[v]);
        const float8 pw  = mg_unpack_bf16_8(pwv[v]);
        const float8 rv0 = mg_unpack_bf16_8(rv[v]);
        const float8 r = (float8)(
            mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
            mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
            mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
            mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
            mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
            mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
            mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
            mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
        );
        const uint4 rpk = mg_pack_bf16_8(r);
        rv[v]   = rpk;
        s_ar[v] = rpk;
        sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
        sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float tot = sub_group_reduce_add(sg_red[lid]);
        if (lid == 0) sg_res[1] = rsqrt(tot / (float)D + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    // Pass 3: norm_out = rmsnorm(s_ar, pre_w) (pre_centered=1 -> 1+w, pre_centered=0 -> w for final_norm)
    for (int v = lid; v < n8; v += 256) {
        const float8 r  = mg_unpack_bf16_8(s_ar[v]);
        const float8 pw = mg_unpack_bf16_8(prw[v]);
        const float8 w  = pre_centered ? ((float8)(1.0f) + pw) : pw;
        nv[v] = mg_pack_bf16_8(r * inv_pre * w);
    }
}

// M11. Fused INT8-g32 P2P AllReduce (-46.9% PCIe bytes AND -46.9% PCIe TLPs via coalesced uint4 SLM staging!)
//      + Sandwich Post/Pre RMSNorm. Symmetric rank-identical reconstruction: both ranks sum
//      dequant(quant(local)) + dequant(peer) in rank-0 order so ranks stay 100% bit-identical.
// Grid: (M, 1, 1), Local: (256, 1, 1); requires D <= 8192 and D % 32 == 0.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_p2p_i8_g32_post_pre_norm_bf16(
    global ushort*       restrict residual,
    const global ushort* restrict sub_out,
    const global ushort* restrict post_w,
    const global ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    global const ulong*  restrict peer_bufs,
    global const ulong*  restrict peer_flags,
    global uint*         restrict sync,
    const int rank, const int M, const int D, const int slot_stride,
    const float post_eps, const float pre_eps, const int pre_centered
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int peer = 1 - rank;
    const int n32  = D >> 5;
    const int n8   = D >> 3;

    local uint  ep_slm;
    local int   bail_slm;
    local float sg_red[16];
    local float sg_res[2];
    local uint4 s_ar[1024];  // 16 KiB SLM (reused as local ushort2[4096] for g32 pack/unpack)
    local uint4 s_wire[544]; // 8704 B SLM: [D bytes INT8 q | n32*2 bytes FP16 scales] -> 100% coalesced uint4 PCIe bursts!
    local ushort2* s_ar2 = (local ushort2*)s_ar;
    local ushort*  sw_q  = (local ushort*)s_wire;
    local half*    sw_sc = (local half*)(((local uchar*)s_wire) + D);

    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep   = ep_slm;
    const uint slot = ep & 1u;
    const long row_off  = (long)m * (long)D;
    const long slot_off_bytes = (long)slot * (long)slot_stride * 2L;
    const long wire_row_bytes = (((long)D + (long)n32 * 2L + 15L) & ~15L);
    const int  wire_n16       = (int)(wire_row_bytes >> 4);
    const long my_wire_off    = slot_off_bytes + (long)m * wire_row_bytes;

    if (lid == 0) s_wire[wire_n16 - 1] = (uint4)(0u);
    barrier(CLK_LOCAL_MEM_FENCE);

    // Stage 1: quantize local row per gs=32 into SLM s_wire (0 PCIe scalar writes!)
    const global ushort2* src2 = (const global ushort2*)(sub_out + row_off);
    for (int g = sg; g < n32; g += 16) {
        const int idx2 = (g << 4) + lane;
        const ushort2 raw = src2[idx2];
        const float x0 = mg_bf2f(raw.x);
        const float x1 = mg_bf2f(raw.y);
        const float amax = sub_group_reduce_max(fmax(fabs(x0), fabs(x1)));
        const half  sc_h = (half)(amax * (1.0f / 127.0f));
        const float sc   = (float)sc_h;
        const float inv  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const int q0 = clamp((int)rint(x0 * inv), -127, 127);
        const int q1 = clamp((int)rint(x1 * inv), -127, 127);
        sw_q[idx2] = (ushort)(((uint)(uchar)(char)q0) | (((uint)(uchar)(char)q1) << 8));
        if (lane == 0) sw_sc[g] = sc_h;
        // Cache symmetric local dequant in SLM so both ranks sum identical quantized values
        s_ar2[idx2] = (ushort2)(mg_f2bf((float)q0 * sc), mg_f2bf((float)q1 * sc));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Stage 2: blast wire payload to peer VRAM using ONLY 16-byte coalesced uint4 PCIe bursts!
    global uint4* peer_v = (global uint4*)(((global uchar*)(uintptr_t)peer_bufs[peer]) + my_wire_off);
    for (int v = lid; v < wire_n16; v += 256) peer_v[v] = s_wire[v];

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* cnt = (volatile global atomic_uint*)(sync + 8);
        const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == (int)get_num_groups(0) - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
            sync[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        }
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        uint spins = 0u;
        while ((int)(atomic_load_explicit(&mf[peer], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; bail = 1; break; }
        }
        bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (bail_slm) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    // Stage 3: pull peer wire payload from local VRAM into SLM via coalesced 16-byte uint4 reads
    const global uint4* my_v = (const global uint4*)(((const global uchar*)(uintptr_t)peer_bufs[rank]) + my_wire_off);
    for (int v = lid; v < wire_n16; v += 256) s_wire[v] = my_v[v];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 1: dequant peer INT8-g32 from SLM + ordered BF16 add with cached local dequant + accumulate RMS
    float sum2_s = 0.0f;
    for (int g = sg; g < n32; g += 16) {
        const int idx2 = (g << 4) + lane;
        const float psc = (float)sw_sc[g];
        const ushort pq = sw_q[idx2];
        const float p0  = (float)(char)(pq & 0xFFu) * psc;
        const float p1  = (float)(char)(pq >> 8)    * psc;
        const ushort2 la = s_ar2[idx2];
        const float a0 = mg_bf2f(la.x);
        const float a1 = mg_bf2f(la.y);
        const ushort r0 = mg_f2bf((rank == 0) ? (a0 + p0) : (p0 + a0));
        const ushort r1 = mg_f2bf((rank == 0) ? (a1 + p1) : (p1 + a1));
        s_ar2[idx2] = (ushort2)(r0, r1);
        const float f0 = mg_bf2f(r0);
        const float f1 = mg_bf2f(r1);
        sum2_s = fma(f0, f0, fma(f1, f1, sum2_s));
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float tot = sub_group_reduce_add(sg_red[lid]);
        if (lid == 0) sg_res[0] = rsqrt(tot / (float)D + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    // Pass 2 & 3: identical uint4 vectorized sandwich norm from SLM
    global uint4*       rv  = (global uint4*)(residual + row_off);
    const global uint4* pwv = (const global uint4*)post_w;
    const global uint4* prw = (const global uint4*)pre_w;
    global uint4*       nv  = (global uint4*)(norm_out + row_off);

    float sum2_r = 0.0f;
    for (int v = lid; v < n8; v += 256) {
        const float8 u   = mg_unpack_bf16_8(s_ar[v]);
        const float8 pw  = mg_unpack_bf16_8(pwv[v]);
        const float8 rv0 = mg_unpack_bf16_8(rv[v]);
        const float8 r = (float8)(
            mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
            mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
            mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
            mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
            mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
            mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
            mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
            mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
        );
        const uint4 rpk = mg_pack_bf16_8(r);
        rv[v]   = rpk;
        s_ar[v] = rpk;
        sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
        sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float tot = sub_group_reduce_add(sg_red[lid]);
        if (lid == 0) sg_res[1] = rsqrt(tot / (float)D + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    for (int v = lid; v < n8; v += 256) {
        const float8 r  = mg_unpack_bf16_8(s_ar[v]);
        const float8 pw = mg_unpack_bf16_8(prw[v]);
        const float8 w  = pre_centered ? ((float8)(1.0f) + pw) : pw;
        nv[v] = mg_pack_bf16_8(r * inv_pre * w);
    }
}

// ============================================================================================================
// Device-Meta Async Post-Verify Graph Kernels (128-GRF, 0 B spill):
//   post_meta layout (36 int32 = 144 B): [0]=pos0, [1]=n_commit, [2]=do_compact, [3]=0, [4..35]=path_nodes[0..31]
//   Enables recording compact_kv_tree + dflash_ingest_tree_path into ONE async replay-queue graph (zero imm_dirty!).
// ============================================================================================================

// M12. Device-meta multi-layer ascending-depth BF16 KV tree compaction (no-op early return when do_compact==0).
// Grid: (n_layers, H_kv, 1), Local: (16, 1, 1)
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_kv_compact_bf16_all_meta(
    const global ulong* restrict k_ptrs,
    const global ulong* restrict v_ptrs,
    const global int*   restrict ring_caps,
    const global int*   restrict post_meta,
    const int n_layers, const int H_kv
) {
    if (post_meta[2] == 0) return;
    const int pos0     = post_meta[0];
    const int n_commit = post_meta[1];
    if (n_commit <= 1) return;
    const int li   = (int)get_group_id(0);
    const int hkv  = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (li >= n_layers || hkv >= H_kv) return;

    global ushort* kc = (global ushort*)(uintptr_t)k_ptrs[li];
    global ushort* vc = (global ushort*)(uintptr_t)v_ptrs[li];
    const int rc = ring_caps[li];
    const global int* path_nodes = post_meta + 4;
    for (int d = 1; d < n_commit; ++d) {
        const int src_node = path_nodes[d];
        if (src_node == d) continue;
        const int src_pos = pos0 + src_node;
        const int dst_pos = pos0 + d;
        const int src_sl  = (rc > 0) ? (src_pos % rc) : src_pos;
        const int dst_sl  = (rc > 0) ? (dst_pos % rc) : dst_pos;
        const size_t src_off = ((size_t)src_sl * (size_t)H_kv + (size_t)hkv) * 128ULL;
        const size_t dst_off = ((size_t)dst_sl * (size_t)H_kv + (size_t)hkv) * 128ULL;
        ((global uint4*)(kc + dst_off))[lane] = ((const global uint4*)(kc + src_off))[lane];
        ((global uint4*)(vc + dst_off))[lane] = ((const global uint4*)(vc + src_off))[lane];
    }
}

// M13. Device-meta multi-layer ascending-depth Q4 Global KV tree compaction (D=128, gs=32).
// Grid: (n_layers, H_kv, 1), Local: (16, 1, 1)
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_kv_compact_q4_all_meta(
    const global ulong* restrict kq_ptrs,
    const global ulong* restrict ksc_ptrs,
    const global ulong* restrict koff_ptrs,
    const global ulong* restrict vq_ptrs,
    const global ulong* restrict vsc_ptrs,
    const global ulong* restrict voff_ptrs,
    const global int*   restrict post_meta,
    const int n_layers, const int H_kv
) {
    if (post_meta[2] == 0) return;
    const int pos0     = post_meta[0];
    const int n_commit = post_meta[1];
    if (n_commit <= 1) return;
    const int li   = (int)get_group_id(0);
    const int hkv  = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (li >= n_layers || hkv >= H_kv) return;

    global uchar* kq   = (global uchar*)(uintptr_t)kq_ptrs[li];
    global half*  ksc  = (global half*) (uintptr_t)ksc_ptrs[li];
    global half*  koff = (global half*) (uintptr_t)koff_ptrs[li];
    global uchar* vq   = (global uchar*)(uintptr_t)vq_ptrs[li];
    global half*  vsc  = (global half*) (uintptr_t)vsc_ptrs[li];
    global half*  voff = (global half*) (uintptr_t)voff_ptrs[li];
    const global int* path_nodes = post_meta + 4;

    for (int d = 1; d < n_commit; ++d) {
        const int src_node = path_nodes[d];
        if (src_node == d) continue;
        const int src_pos = pos0 + src_node;
        const int dst_pos = pos0 + d;
        const size_t src_q = ((size_t)src_pos * (size_t)H_kv + (size_t)hkv) * 64ULL;
        const size_t dst_q = ((size_t)dst_pos * (size_t)H_kv + (size_t)hkv) * 64ULL;
        ((global uint*)(kq + dst_q))[lane] = ((const global uint*)(kq + src_q))[lane];
        ((global uint*)(vq + dst_q))[lane] = ((const global uint*)(vq + src_q))[lane];
        if (lane < 4) {
            const size_t src_s = ((size_t)src_pos * (size_t)H_kv + (size_t)hkv) * 4ULL + (size_t)lane;
            const size_t dst_s = ((size_t)dst_pos * (size_t)H_kv + (size_t)hkv) * 4ULL + (size_t)lane;
            ksc[dst_s]  = ksc[src_s];
            koff[dst_s] = koff[src_s];
            vsc[dst_s]  = vsc[src_s];
            voff[dst_s] = voff[src_s];
        }
    }
}

// M14. Device-meta indexed tap gather for committed path: dst[m, 5*D] = concat_t(tap_t[post_meta[4 + m], :]).
// Grid: (ceil(D / 256), n_rows, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_pack_taps_indexed_meta_bf16(
    const global ushort* restrict tap0,
    const global ushort* restrict tap1,
    const global ushort* restrict tap2,
    const global ushort* restrict tap3,
    const global ushort* restrict tap4,
    const global int*    restrict post_meta,
    global ushort*       restrict dst,
    const int D
) {
    const int d = (int)get_global_id(0);
    const int m = (int)get_group_id(1);
    const int n_commit = post_meta[1];
    if (d >= D || m >= n_commit) return;
    const int src_m = post_meta[4 + m];
    const size_t src_off = (size_t)src_m * (size_t)D + (size_t)d;
    const size_t dst_row = (size_t)m * 5ULL * (size_t)D + (size_t)d;
    dst[dst_row + 0ULL * (size_t)D] = tap0[src_off];
    dst[dst_row + 1ULL * (size_t)D] = tap1[src_off];
    dst[dst_row + 2ULL * (size_t)D] = tap2[src_off];
    dst[dst_row + 3ULL * (size_t)D] = tap3[src_off];
    dst[dst_row + 4ULL * (size_t)D] = tap4[src_off];
}

// M15. Device-meta fused DFlash-2 context K RMSNorm + precomputed-table RoPE + direct SWA ring KV write.
//      Eliminates both pow() in k_df_qk_norm_rope AND all per-layer host-scheduled d2d ring scatter copies!
// Grid: (H_kv, n_rows, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_dflash_ctx_kv_write_meta_bf16(
    const global ushort* restrict ctx_k,
    const global ushort* restrict ctx_v,
    const global ushort* restrict k_w,
    global ushort*       restrict k_cache,
    global ushort*       restrict v_cache,
    const global int*    restrict post_meta,
    const global float*  restrict rope_inv_freq,
    const int H_kv, const int D, const int ring_cap,
    const float eps
) {
    const int hkv = (int)get_group_id(0);
    const int m   = (int)get_group_id(1);
    const int n_commit = post_meta[1];
    if (hkv >= H_kv || m >= n_commit) return;

    const int tid    = (int)get_local_id(0);
    const int sg     = tid >> 4;
    const int lane   = tid & 15;
    const int half_d = D >> 1;
    const int pos    = post_meta[0] + m;
    const int slot   = pos % ring_cap;

    const size_t src_off = ((size_t)m    * (size_t)H_kv + (size_t)hkv) * (size_t)D;
    const size_t dst_off = ((size_t)slot * (size_t)H_kv + (size_t)hkv) * (size_t)D;
    const global ushort* kr = ctx_k   + src_off;
    const global ushort* vr = ctx_v   + src_off;
    global ushort*       kd = k_cache + dst_off;
    global ushort*       vd = v_cache + dst_off;

    float sum2 = 0.0f;
    for (int i = tid; i < half_d; i += 64) {
        const float x0 = mg_bf2f(kr[i]);
        const float x1 = mg_bf2f(kr[i + half_d]);
        sum2 = fma(x0, x0, fma(x1, x1, sum2));
    }
    local float sg_red[4];
    const float sgs = sub_group_reduce_add(sum2);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float tot = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
    const float inv = rsqrt(tot / (float)D + eps);

    for (int i = tid; i < half_d; i += 64) {
        const float x0  = mg_bf2f(kr[i])          * inv * mg_bf2f(k_w[i]);
        const float x1  = mg_bf2f(kr[i + half_d]) * inv * mg_bf2f(k_w[i + half_d]);
        const float ang = (float)pos * rope_inv_freq[i];
        const float c = cos(ang);
        const float s = sin(ang);
        kd[i]          = mg_f2bf(fma(x0, c, -x1 * s));
        kd[i + half_d] = mg_f2bf(fma(x1, c,  x0 * s));
        vd[i]          = vr[i];
        vd[i + half_d] = vr[i + half_d];
    }
}


// ============================================================================================================
// Wave-2 128-GRF Decode + Prefill Fusions (0 B spill on bmg_g21 / bmg_g31)
// ============================================================================================================

// 21e2. 512-lane fused TP2 P2P BF16 AR + sandwich RMSNorm + 1..4-way EXL3 (Suh + FWHT128 + Asum, n_part=1).
//       Doubles parallel PCIe lanes vs 256-lane kernel, cuts register cache loc[4]->loc[2], and eliminates
//       global norm_out round-trip + exl3_quad_rot_asum_mwg launch (102/103 AR sites!).
//       When n_proj == 0, writes global norm_out instead of rotating. Strictly M-invariant (ndiff = 0).
inline float mg_exl3_fwht16_lane(float x, const int lane) {
    #pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
        const float p = sub_group_shuffle_xor(x, s);
        x = (lane & s) ? (p - x) : (x + p);
    }
    return x;
}

inline void mg_exl3_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = mg_exl3_fwht16_lane(v[j], lane);
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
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
        v[j]     = (a + b) * 0.08838834764831845f;
        v[j + 4] = (a - b) * 0.08838834764831845f;
    }
}


// Grid: (M, 1, 1), Local: (512, 1, 1)
__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_p2p_post_pre_norm_exl3_rot_asum_bf16(
    global const ushort* restrict sub_out,
    global ushort*       restrict residual,
    global const ushort* restrict post_w,
    global const ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    global const half*   restrict Suh0,
    global const half*   restrict Suh1,
    global const half*   restrict Suh2,
    global const half*   restrict Suh3,
    global half*         restrict A_f16,
    global float*        restrict Asum,
    global const ulong*  restrict peer_bufs,
    global const ulong*  restrict peer_flags,
    global uint*         restrict sync,
    const int rank, const int M, const int H, const int slot_stride,
    const float post_eps, const float pre_eps, const int n_proj, const int pre_centered
) {
    const int m    = (int)get_group_id(0);
    const int n_wg = (int)get_num_groups(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int peer = 1 - rank;
    local uint   ep_slm;
    local int    bail_slm;
    local float  sg_red[32];
    local float  sg_res[2];
    local float  slm_sum[32];
    local ushort slm_norm[8192];
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep   = ep_slm;
    const uint slot = ep & 1u;
    const int n_vec = H >> 3;
    const long row_off  = (long)m * (long)H;
    const long slot_off = (long)slot * (long)slot_stride;

    global const uint4* src_v = (global const uint4*)(sub_out + row_off);
    global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);

    uint4 loc[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v = lid + k * 512;
        if (v < n_vec) {
            const uint4 x = src_v[v];
            loc[k] = x;
            pdst[v] = x;
        }
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* cnt = (volatile global atomic_uint*)(sync + 8);
        const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == n_wg - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
            sync[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        }
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        uint spins = 0u;
        while ((int)(atomic_load_explicit(&mf[peer], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; bail = 1; break; }
        }
        bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (bail_slm) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    global const uint4* recv_v = (global const uint4*)(((global ushort*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off);
    float sum2_s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v = lid + k * 512;
        if (v < n_vec) {
            const ushort8 a = as_ushort8(loc[k]);
            const ushort8 b = as_ushort8(recv_v[v]);
            ushort8 s;
            if (rank == 0) {
                s = (ushort8)(mg_f2bf(mg_bf2f(a.s0) + mg_bf2f(b.s0)), mg_f2bf(mg_bf2f(a.s1) + mg_bf2f(b.s1)),
                              mg_f2bf(mg_bf2f(a.s2) + mg_bf2f(b.s2)), mg_f2bf(mg_bf2f(a.s3) + mg_bf2f(b.s3)),
                              mg_f2bf(mg_bf2f(a.s4) + mg_bf2f(b.s4)), mg_f2bf(mg_bf2f(a.s5) + mg_bf2f(b.s5)),
                              mg_f2bf(mg_bf2f(a.s6) + mg_bf2f(b.s6)), mg_f2bf(mg_bf2f(a.s7) + mg_bf2f(b.s7)));
            } else {
                s = (ushort8)(mg_f2bf(mg_bf2f(b.s0) + mg_bf2f(a.s0)), mg_f2bf(mg_bf2f(b.s1) + mg_bf2f(a.s1)),
                              mg_f2bf(mg_bf2f(b.s2) + mg_bf2f(a.s2)), mg_f2bf(mg_bf2f(b.s3) + mg_bf2f(a.s3)),
                              mg_f2bf(mg_bf2f(b.s4) + mg_bf2f(a.s4)), mg_f2bf(mg_bf2f(b.s5) + mg_bf2f(a.s5)),
                              mg_f2bf(mg_bf2f(b.s6) + mg_bf2f(a.s6)), mg_f2bf(mg_bf2f(b.s7) + mg_bf2f(a.s7)));
            }
            const uint4 sp = as_uint4(s);
            loc[k] = sp;
            const float8 fv = mg_unpack_bf16_8(sp);
            sum2_s = fma(fv.s0, fv.s0, fma(fv.s1, fv.s1, fma(fv.s2, fv.s2, fma(fv.s3, fv.s3, sum2_s))));
            sum2_s = fma(fv.s4, fv.s4, fma(fv.s5, fv.s5, fma(fv.s6, fv.s6, fma(fv.s7, fv.s7, sum2_s))));
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[lane] + sg_red[lane + 16]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    global uint4*       rv  = (global uint4*)(residual + row_off);
    global const uint4* pwv = (global const uint4*)post_w;
    float sum2_r = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v = lid + k * 512;
        if (v < n_vec) {
            const float8 u   = mg_unpack_bf16_8(loc[k]);
            const float8 pw  = mg_unpack_bf16_8(pwv[v]);
            const float8 rv0 = mg_unpack_bf16_8(rv[v]);
            const float8 r = (float8)(
                mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
                mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
                mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
                mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
                mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
                mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
                mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
                mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
            );
            const uint4 rp = mg_pack_bf16_8(r);
            rv[v]  = rp;
            loc[k] = rp;
            sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
            sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[lane] + sg_red[lane + 16]);
        if (lane == 0) sg_res[1] = rsqrt(tot / (float)H + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    global const uint4* prw = (global const uint4*)pre_w;
    if (n_proj <= 0) {
        global uint4* nv = (global uint4*)(norm_out + row_off);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v = lid + k * 512;
            if (v < n_vec) {
                const float8 r  = mg_unpack_bf16_8(loc[k]);
                const float8 pw = mg_unpack_bf16_8(prw[v]);
                const float8 pscale = (pre_centered != 0) ? ((float8)(1.0f) + pw) : pw;
                nv[v] = mg_pack_bf16_8(r * inv_pre * pscale);
            }
        }
        return;
    }

    local uint4* slm_v = (local uint4*)slm_norm;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v = lid + k * 512;
        if (v < n_vec) {
            const float8 r  = mg_unpack_bf16_8(loc[k]);
            const float8 pw = mg_unpack_bf16_8(prw[v]);
            const float8 pscale = (pre_centered != 0) ? ((float8)(1.0f) + pw) : pw;
            slm_v[v] = mg_pack_bf16_8(r * inv_pre * pscale);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int n_blk = H >> 7;
    for (int z = 0; z < n_proj; ++z) {
        global const half* sp = (z == 0) ? Suh0 : ((z == 1) ? Suh1 : ((z == 2) ? Suh2 : Suh3));
        global half*       op = A_f16 + ((long)z * M + m) * H;
        float sg_sum = 0.0f;
        for (int blk = sg; blk < n_blk; blk += 32) {
            const int k0 = blk * 128;
            const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(sp + k0));
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = mg_bf2f(slm_norm[k0 + j * 16 + lane]) * (float)as_half(sraw[j]);
            }
            mg_exl3_fwht128_sg16(v, lane);
            ushort8 out_h;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const half hj = (half)v[j];
                out_h[j] = as_ushort(hj);
                sg_sum += (float)hj;
            }
            intel_sub_group_block_write_us8((global ushort*)(op + k0), out_h);
        }
        sg_sum = sub_group_reduce_add(sg_sum);
        if (lane == 0) slm_sum[sg] = sg_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float tot = sub_group_reduce_add(slm_sum[lane] + slm_sum[lane + 16]);
            if (lane == 0) Asum[((long)z * M + m) * 64 + 0] = tot;
        }
        if (z + 1 < n_proj) barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// 21e3. Lean 256-lane single-barrier g128 INT8 TP2 P2P AR + sandwich RMSNorm (no slm_norm, 128 B SLM).


// 21e2b. 1x GPU 512-lane fused sandwich RMSNorm + 1..4-way EXL3 Suh/FWHT128/Asum (M=1..64, H <= 8192, H % 128 == 0).
//        Eliminates 104 exl3_quad_rot_asum_mwg launches and d_norm DRAM round-trips per verify step on 1x B70.
// Grid: (M, 1, 1), Local: (512, 1, 1)
__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_post_norm_add_pre_norm_exl3_rot_asum_bf16(
    global const ushort* restrict sub_out,
    global ushort*       restrict residual,
    global const ushort* restrict post_w,
    global const ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    global const half*   restrict Suh0,
    global const half*   restrict Suh1,
    global const half*   restrict Suh2,
    global const half*   restrict Suh3,
    global half*         restrict A_f16,
    global float*        restrict Asum,
    const int M, const int H, const float post_eps, const float pre_eps,
    const int n_proj, const int pre_centered
) {
    const int m    = (int)get_group_id(0);
    if (m >= M) return;
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_vec = H >> 3;
    const long row_off = (long)m * (long)H;
    local float  sg_red[32];
    local float  sg_res[2];
    local float  slm_sum[32];
    local ushort slm_norm[8192];

    global const uint4* sv = (global const uint4*)(sub_out + row_off);
    uint4 loc[2];
    float sum2_s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v = lid + k * 512;
        if (v < n_vec) {
            const uint4 sp = sv[v];
            loc[k] = sp;
            const float8 fv = mg_unpack_bf16_8(sp);
            sum2_s = fma(fv.s0, fv.s0, fma(fv.s1, fv.s1, fma(fv.s2, fv.s2, fma(fv.s3, fv.s3, sum2_s))));
            sum2_s = fma(fv.s4, fv.s4, fma(fv.s5, fv.s5, fma(fv.s6, fv.s6, fma(fv.s7, fv.s7, sum2_s))));
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[lane] + sg_red[lane + 16]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    global uint4*       rv  = (global uint4*)(residual + row_off);
    global const uint4* pwv = (global const uint4*)post_w;
    float sum2_r = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v = lid + k * 512;
        if (v < n_vec) {
            const float8 u   = mg_unpack_bf16_8(loc[k]);
            const float8 pw  = mg_unpack_bf16_8(pwv[v]);
            const float8 rv0 = mg_unpack_bf16_8(rv[v]);
            const float8 r = (float8)(
                mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
                mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
                mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
                mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
                mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
                mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
                mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
                mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
            );
            const uint4 rp = mg_pack_bf16_8(r);
            rv[v]  = rp;
            loc[k] = rp;
            sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
            sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[lane] + sg_red[lane + 16]);
        if (lane == 0) sg_res[1] = rsqrt(tot / (float)H + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    global const uint4* prw = (global const uint4*)pre_w;
    if (n_proj <= 0) {
        global uint4* nv = (global uint4*)(norm_out + row_off);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int v = lid + k * 512;
            if (v < n_vec) {
                const float8 r  = mg_unpack_bf16_8(loc[k]);
                const float8 pw = mg_unpack_bf16_8(prw[v]);
                const float8 pscale = (pre_centered != 0) ? ((float8)(1.0f) + pw) : pw;
                nv[v] = mg_pack_bf16_8(r * inv_pre * pscale);
            }
        }
        return;
    }

    local uint4* slm_v = (local uint4*)slm_norm;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v = lid + k * 512;
        if (v < n_vec) {
            const float8 r  = mg_unpack_bf16_8(loc[k]);
            const float8 pw = mg_unpack_bf16_8(prw[v]);
            const float8 pscale = (pre_centered != 0) ? ((float8)(1.0f) + pw) : pw;
            slm_v[v] = mg_pack_bf16_8(r * inv_pre * pscale);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int n_blk = H >> 7;
    for (int z = 0; z < n_proj; ++z) {
        global const half* sp = (z == 0) ? Suh0 : ((z == 1) ? Suh1 : ((z == 2) ? Suh2 : Suh3));
        global half*       op = A_f16 + ((long)z * M + m) * H;
        float sg_sum = 0.0f;
        for (int blk = sg; blk < n_blk; blk += 32) {
            const int k0 = blk * 128;
            const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(sp + k0));
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = mg_bf2f(slm_norm[k0 + j * 16 + lane]) * (float)as_half(sraw[j]);
            }
            mg_exl3_fwht128_sg16(v, lane);
            ushort8 out_h;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const half hj = (half)v[j];
                out_h[j] = as_ushort(hj);
                sg_sum += (float)hj;
            }
            intel_sub_group_block_write_us8((global ushort*)(op + k0), out_h);
        }
        sg_sum = sub_group_reduce_add(sg_sum);
        if (lane == 0) slm_sum[sg] = sg_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float tot = sub_group_reduce_add(slm_sum[lane] + slm_sum[lane + 16]);
            if (lane == 0) Asum[((long)z * M + m) * 64 + 0] = tot;
        }
        if (z + 1 < n_proj) barrier(CLK_LOCAL_MEM_FENCE);
    }
}

//      Layout: [total_M, H] int8 followed immediately by [total_M, H/128] half scales at offset (total_M * H).
// Grid: (total_M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_pack_i8_g128_p2p(
    global const ushort* restrict src,
    global uchar*        restrict dst,
    const int total_M, const int H
) {
    const int m = (int)get_group_id(0);
    if (m >= total_M) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int tid   = (int)get_local_id(0);
    const int n_grp = H >> 7;
    const long sc_off = (long)total_M * (long)H;
    global const uint4* srow_v = (global const uint4*)(src + (long)m * (long)H);
    global uint2*       qrow_v = (global uint2*)(dst + (long)m * (long)H);
    global half*        sc_row = ((global half*)(dst + sc_off)) + (long)m * (long)n_grp;
    local ushort slm_sc[64];

    for (int g = sg; g < n_grp; g += 16) {
        const int idx = (g << 4) + lane;
        const float8 a = mg_unpack_bf16_8(srow_v[idx]);
        const float lm = fmax(fmax(fmax(fabs(a.s0), fabs(a.s1)), fmax(fabs(a.s2), fabs(a.s3))),
                              fmax(fmax(fabs(a.s4), fabs(a.s5)), fmax(fabs(a.s6), fabs(a.s7))));
        const float gmax = sub_group_reduce_max(lm);
        const half  sc_h = (half)((gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f);
        const float sc_f = (float)sc_h;
        const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        int dummy = 0;
        const uint p0 = mg_quant4_pack(a.s0, a.s1, a.s2, a.s3, inv_sc, &dummy);
        const uint p1 = mg_quant4_pack(a.s4, a.s5, a.s6, a.s7, inv_sc, &dummy);
        qrow_v[idx] = (uint2)(p0, p1);
        if (lane == 0) {
            if (g < 64) slm_sc[g] = as_ushort(sc_h);
            else sc_row[g] = sc_h;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int sc_lim = (n_grp < 64) ? n_grp : 64;
    if ((n_grp & 1) == 0) {
        const int n_pairs = sc_lim >> 1;
        if (tid < n_pairs) {
            ((global uint*)sc_row)[tid] = (uint)slm_sc[2 * tid] | ((uint)slm_sc[2 * tid + 1] << 16);
        }
    } else if (tid < sc_lim) {
        ((global ushort*)sc_row)[tid] = slm_sc[tid];
    }
}

// 21j. Zero-Barrier Per-128-Group INT8 Dequant + In-Place BF16 Add (H % 128 == 0, 100% coalesced).
// Grid: (total_M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_unpack_add_i8_g128(
    global ushort*      restrict buf,
    global const uchar* restrict my_slot,
    const int total_M, const int H
) {
    const int m = (int)get_group_id(0);
    if (m >= total_M) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int n_grp = H >> 7;
    const long sc_off = (long)total_M * (long)H;
    global const half*  sc_row = ((global const half*)(my_slot + sc_off)) + (long)m * (long)n_grp;
    global uint4*       arow_v = (global uint4*)(buf + (long)m * (long)H);
    global const uint2* qrow_v = (global const uint2*)(my_slot + (long)m * (long)H);

    for (int g = sg; g < n_grp; g += 16) {
        const int idx = (g << 4) + lane;
        const float sc = (float)sc_row[g];
        const char8 q  = as_char8(qrow_v[idx]);
        const float8 a = mg_unpack_bf16_8(arow_v[idx]);
        const float8 o = fma(convert_float8(q), (float8)(sc), a);
        arow_v[idx] = mg_pack_bf16_8(o);
    }
}

// 21k. Fused Prefill Per-128-Group INT8 Dequant + Add + Centered Sandwich Norm (0-ULP vs 21j + 4a, 0 sub_out writeback!).
//      Register-cached uint4 loc[4] requires H <= 8192 and H % 128 == 0.
// Grid: (total_M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_unpack_add_i8_g128_post_pre_norm_bf16(
    global const uchar*  restrict my_slot,
    global const ushort* restrict sub_out,
    global ushort*       restrict residual,
    global const ushort* restrict post_w,
    global const ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    const int total_M, const int H, const float post_eps, const float pre_eps
) {
    const int m = (int)get_group_id(0);
    if (m >= total_M) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int lid   = (int)get_local_id(0);
    const int n_grp = H >> 7;
    const int n_vec = H >> 3;
    const long row_off = (long)m * (long)H;
    const long sc_off  = (long)total_M * (long)H;
    global const half*  sc_row = ((global const half*)(my_slot + sc_off)) + (long)m * (long)n_grp;
    global const uint2* qrow_v = (global const uint2*)(my_slot + row_off);
    global const uint4* sv     = (global const uint4*)(sub_out + row_off);

    local float sg_red[16];
    local float sg_res[2];
    uint4 loc[4];
    float sum2_s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int g = sg + k * 16;
        if (g < n_grp) {
            const int idx  = (g << 4) + lane;
            const float sc = (float)sc_row[g];
            const char8 q  = as_char8(qrow_v[idx]);
            const float8 a = mg_unpack_bf16_8(sv[idx]);
            const float8 o = fma(convert_float8(q), (float8)(sc), a);
            const uint4 sp = mg_pack_bf16_8(o);
            loc[k] = sp;
            const float8 fv = mg_unpack_bf16_8(sp);
            sum2_s = fma(fv.s0, fv.s0, fma(fv.s1, fv.s1, fma(fv.s2, fv.s2, fma(fv.s3, fv.s3, sum2_s))));
            sum2_s = fma(fv.s4, fv.s4, fma(fv.s5, fv.s5, fma(fv.s6, fv.s6, fma(fv.s7, fv.s7, sum2_s))));
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[lane]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    global uint4*       rv  = (global uint4*)(residual + row_off);
    global const uint4* pwv = (global const uint4*)post_w;
    float sum2_r = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = lid + k * 256;
        if (v < n_vec) {
            const float8 u   = mg_unpack_bf16_8(loc[k]);
            const float8 pw  = mg_unpack_bf16_8(pwv[v]);
            const float8 rv0 = mg_unpack_bf16_8(rv[v]);
            const float8 r = (float8)(
                mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
                mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
                mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
                mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
                mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
                mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
                mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
                mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
            );
            const uint4 rp = mg_pack_bf16_8(r);
            rv[v]  = rp;
            loc[k] = rp;
            sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
            sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[lane]);
        if (lane == 0) sg_res[1] = rsqrt(tot / (float)H + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    global const uint4* prw = (global const uint4*)pre_w;
    global uint4*       nv  = (global uint4*)(norm_out + row_off);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = lid + k * 256;
        if (v < n_vec) {
            const float8 r  = mg_unpack_bf16_8(loc[k]);
            const float8 pw = mg_unpack_bf16_8(prw[v]);
            nv[v] = mg_pack_bf16_8(r * inv_pre * ((float8)(1.0f) + pw));
        }
    }
}

// 21l. Zero-Barrier Per-64-Group Signed INT4 TP2 Prefill Pack (~1.91x less PCIe traffic vs INT8!).
//      Layout: [total_M, H/2] packed s4 nibbles (uint = 8 elems) + [total_M, H/64] half scales at offset (total_M * H/2).
//      Requires H % 128 == 0 and H <= 8192 (n_grp64 <= 128).

//      256B/128B-aligned uint bursts (no ushort PCIe writes, no misaligned uint4 writes, 2.3 KiB SLM):
//      [total_M, H/2] low 4-bit nibbles (uint), [total_M, H/4] high 2-bit pairs (uint),
//      then [total_M, H/64] half scales. Requires H % 128 == 0 and H <= 8192.
// Grid: (total_M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_pack_i6_g64_p2p(
    global const ushort* restrict src,
    global uchar*        restrict dst,
    const int total_M, const int H
) {
    const int m = (int)get_group_id(0);
    if (m >= total_M) return;
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int tid      = (int)get_local_id(0);
    const int n_grp128 = H >> 7;
    const int n_grp64  = H >> 6;
    const long hi_off  = (long)total_M * (long)(H >> 1);
    const long sc_off  = hi_off + (long)total_M * (long)(H >> 2);
    global const uint4* srow_v = (global const uint4*)(src + (long)m * (long)H);
    global uint*        lo_v   = (global uint*)(dst + (long)m * (long)(H >> 1));
    global uint*        hi_u32 = (global uint*)(dst + hi_off + (long)m * (long)(H >> 2));
    global half*        sc_row = ((global half*)(dst + sc_off)) + (long)m * (long)n_grp64;
    local uint   slm_hi[512];
    local ushort slm_sc[128];

    for (int g = sg; g < n_grp128; g += 16) {
        const int idx = (g << 4) + lane;
        const float8 a = mg_unpack_bf16_8(srow_v[idx]);
        float amax = fmax(fmax(fmax(fabs(a.s0), fabs(a.s1)), fmax(fabs(a.s2), fabs(a.s3))),
                          fmax(fmax(fabs(a.s4), fabs(a.s5)), fmax(fabs(a.s6), fabs(a.s7))));
        amax = fmax(amax, sub_group_shuffle_xor(amax, 1u));
        amax = fmax(amax, sub_group_shuffle_xor(amax, 2u));
        amax = fmax(amax, sub_group_shuffle_xor(amax, 4u));
        const half  sc_h = (half)((amax > 0.0f) ? (amax * (1.0f / 31.0f)) : 0.0f);
        const float sc_f = (float)sc_h;
        const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const uint u0 = (uint)(clamp((int)rint(a.s0 * inv_sc), -31, 31) + 32);
        const uint u1 = (uint)(clamp((int)rint(a.s1 * inv_sc), -31, 31) + 32);
        const uint u2 = (uint)(clamp((int)rint(a.s2 * inv_sc), -31, 31) + 32);
        const uint u3 = (uint)(clamp((int)rint(a.s3 * inv_sc), -31, 31) + 32);
        const uint u4 = (uint)(clamp((int)rint(a.s4 * inv_sc), -31, 31) + 32);
        const uint u5 = (uint)(clamp((int)rint(a.s5 * inv_sc), -31, 31) + 32);
        const uint u6 = (uint)(clamp((int)rint(a.s6 * inv_sc), -31, 31) + 32);
        const uint u7 = (uint)(clamp((int)rint(a.s7 * inv_sc), -31, 31) + 32);
        const uint lo = (u0 & 15u) | ((u1 & 15u) << 4) | ((u2 & 15u) << 8) | ((u3 & 15u) << 12)
                      | ((u4 & 15u) << 16) | ((u5 & 15u) << 20) | ((u6 & 15u) << 24) | ((u7 & 15u) << 28);
        const uint hi = ((u0 >> 4) & 3u) | (((u1 >> 4) & 3u) << 2) | (((u2 >> 4) & 3u) << 4) | (((u3 >> 4) & 3u) << 6)
                      | (((u4 >> 4) & 3u) << 8) | (((u5 >> 4) & 3u) << 10) | (((u6 >> 4) & 3u) << 12) | (((u7 >> 4) & 3u) << 14);
        lo_v[idx] = lo;
        const uint hi_pair = (hi & 0xFFFFu) | ((sub_group_shuffle_xor(hi, 1u) & 0xFFFFu) << 16);
        if ((lane & 1) == 0) {
            const int hidx = idx >> 1;
            if (hidx < 512) slm_hi[hidx] = hi_pair;
            else hi_u32[hidx] = hi_pair;
        }
        if ((lane & 7) == 0) {
            const int g64 = (g << 1) + (lane >> 3);
            if (g64 < 128) slm_sc[g64] = as_ushort(sc_h);
            else sc_row[g64] = sc_h;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int n_hi = ((H >> 4) < 512) ? (H >> 4) : 512;
    for (int i = tid; i < n_hi; i += 256) hi_u32[i] = slm_hi[i];
    const int n_pairs = ((n_grp64 < 128) ? n_grp64 : 128) >> 1;
    if (tid < n_pairs) {
        ((global uint*)sc_row)[tid] = (uint)slm_sc[2 * tid] | ((uint)slm_sc[2 * tid + 1] << 16);
    }
}

// 21q. Fused Prefill Per-64-Group Signed INT6 Dequant + Add + Centered Sandwich Norm.
//      Register-cached uint4 loc[4] requires H <= 8192 and H % 128 == 0.
// Grid: (total_M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_unpack_add_i6_g64_post_pre_norm_bf16(
    global const uchar*  restrict my_slot,
    global const ushort* restrict sub_out,
    global ushort*       restrict residual,
    global const ushort* restrict post_w,
    global const ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    const int total_M, const int H, const float post_eps, const float pre_eps
) {
    const int m = (int)get_group_id(0);
    if (m >= total_M) return;
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int lid      = (int)get_local_id(0);
    const int n_grp128 = H >> 7;
    const int n_grp64  = H >> 6;
    const int n_vec    = H >> 3;
    const long row_off = (long)m * (long)H;
    const long hi_off  = (long)total_M * (long)(H >> 1);
    const long sc_off  = hi_off + (long)total_M * (long)(H >> 2);
    global const uint*   lo_v   = (global const uint*)(my_slot + (long)m * (long)(H >> 1));
    global const ushort* hi_v   = ((global const ushort*)(my_slot + hi_off)) + (long)m * (long)(H >> 3);
    global const half*   sc_row = ((global const half*)(my_slot + sc_off)) + (long)m * (long)n_grp64;
    global const uint4*  sv     = (global const uint4*)(sub_out + row_off);

    local float sg_red[16];
    local float sg_res[2];
    uint4 loc[4];
    float sum2_s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int g = sg + k * 16;
        if (g < n_grp128) {
            const int idx  = (g << 4) + lane;
            const float sc = (float)sc_row[(g << 1) + (lane >> 3)];
            const uint lo  = lo_v[idx];
            const uint hi  = (uint)hi_v[idx];
            const float8 a = mg_unpack_bf16_8(sv[idx]);
            const float8 o = (float8)(
                fma((float)((int)(( lo        & 15u) | (( hi        & 3u) << 4)) - 32), sc, a.s0),
                fma((float)((int)(((lo >>  4) & 15u) | (((hi >>  2) & 3u) << 4)) - 32), sc, a.s1),
                fma((float)((int)(((lo >>  8) & 15u) | (((hi >>  4) & 3u) << 4)) - 32), sc, a.s2),
                fma((float)((int)(((lo >> 12) & 15u) | (((hi >>  6) & 3u) << 4)) - 32), sc, a.s3),
                fma((float)((int)(((lo >> 16) & 15u) | (((hi >>  8) & 3u) << 4)) - 32), sc, a.s4),
                fma((float)((int)(((lo >> 20) & 15u) | (((hi >> 10) & 3u) << 4)) - 32), sc, a.s5),
                fma((float)((int)(((lo >> 24) & 15u) | (((hi >> 12) & 3u) << 4)) - 32), sc, a.s6),
                fma((float)((int)(((lo >> 28) & 15u) | (((hi >> 14) & 3u) << 4)) - 32), sc, a.s7)
            );
            const uint4 sp = mg_pack_bf16_8(o);
            loc[k] = sp;
            const float8 fv = mg_unpack_bf16_8(sp);
            sum2_s = fma(fv.s0, fv.s0, fma(fv.s1, fv.s1, fma(fv.s2, fv.s2, fma(fv.s3, fv.s3, sum2_s))));
            sum2_s = fma(fv.s4, fv.s4, fma(fv.s5, fv.s5, fma(fv.s6, fv.s6, fma(fv.s7, fv.s7, sum2_s))));
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[lane]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    global uint4*       rv  = (global uint4*)(residual + row_off);
    global const uint4* pwv = (global const uint4*)post_w;
    float sum2_r = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = lid + k * 256;
        if (v < n_vec) {
            const float8 u   = mg_unpack_bf16_8(loc[k]);
            const float8 pw  = mg_unpack_bf16_8(pwv[v]);
            const float8 rv0 = mg_unpack_bf16_8(rv[v]);
            const float8 r = (float8)(
                mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
                mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
                mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
                mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
                mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
                mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
                mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
                mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
            );
            const uint4 rp = mg_pack_bf16_8(r);
            rv[v]  = rp;
            loc[k] = rp;
            sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
            sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[lane]);
        if (lane == 0) sg_res[1] = rsqrt(tot / (float)H + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    global const uint4* prw = (global const uint4*)pre_w;
    global uint4*       nv  = (global uint4*)(norm_out + row_off);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = lid + k * 256;
        if (v < n_vec) {
            const float8 r  = mg_unpack_bf16_8(loc[k]);
            const float8 pw = mg_unpack_bf16_8(prw[v]);
            nv[v] = mg_pack_bf16_8(r * inv_pre * ((float8)(1.0f) + pw));
        }
    }
}

// Fuses mg_gqa_splitkv_s2_bf16 + optional mg_attn_sigmoid_gate_bf16 + exl3_quad_rot_asum_mwg (1-way o_proj, n_part=1).
// Eliminates d_attn_o VRAM write/read and collapses 3 launches -> 1 per layer (also serves DFlash with has_gate=0).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_splitkv_s2_gate_exl3_rot_sum_bf16(
    const global float*  restrict part_m,
    const global float*  restrict part_l,
    const global float*  restrict part_o,
    const global ushort* restrict gate,
    const global half*   restrict Suh,
    global half*         restrict Out_f16,
    global float*        restrict Asum,
    const int M, const int H_q, const int n_splits, const int has_gate
) {
    local ushort slm_h[16][128];
    local float  slm_sum[16];
    const int m    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (m >= M) return;

    const int K = H_q * 128;
    global half* op = Out_f16 + (long)m * (long)K;
    float sg_sum = 0.0f;

    for (int hq = sg; hq < H_q; hq += 16) {
        const size_t base = ((size_t)m * (size_t)H_q + (size_t)hq) * (size_t)n_splits;
        float g_max = -1e30f;
        for (int sp = 0; sp < n_splits; ++sp) {
            if (part_l[base + (size_t)sp] > 0.0f) {
                g_max = fmax(g_max, part_m[base + (size_t)sp]);
            }
        }
        float tot_l  = 0.0f;
        float8 tot_o = (float8)(0.0f);
        for (int sp = 0; sp < n_splits; ++sp) {
            const float sl_v = part_l[base + (size_t)sp];
            if (sl_v > 0.0f) {
                const float w = native_exp2((part_m[base + (size_t)sp] - g_max) * MG_LOG2E);
                tot_l = fma(sl_v, w, tot_l);
                const float8 po = vload8(0, part_o + (base + (size_t)sp) * 128ULL + (size_t)lane * 8ULL);
                tot_o = fma(po, (float8)(w), tot_o);
            }
        }
        const float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
        const ushort8 o_bf = as_ushort8(mg_pack_bf16_8(tot_o * inv_l));
        const int l8 = lane * 8;
        if (has_gate != 0) {
            const ushort8 g_bf = as_ushort8(((const global uint4*)(gate + ((size_t)m * (size_t)H_q + (size_t)hq) * 128ULL))[lane]);
            slm_h[sg][l8 + 0] = mg_f2bf(mg_bf2f(o_bf.s0) * mg_sigmoid(mg_bf2f(g_bf.s0)));
            slm_h[sg][l8 + 1] = mg_f2bf(mg_bf2f(o_bf.s1) * mg_sigmoid(mg_bf2f(g_bf.s1)));
            slm_h[sg][l8 + 2] = mg_f2bf(mg_bf2f(o_bf.s2) * mg_sigmoid(mg_bf2f(g_bf.s2)));
            slm_h[sg][l8 + 3] = mg_f2bf(mg_bf2f(o_bf.s3) * mg_sigmoid(mg_bf2f(g_bf.s3)));
            slm_h[sg][l8 + 4] = mg_f2bf(mg_bf2f(o_bf.s4) * mg_sigmoid(mg_bf2f(g_bf.s4)));
            slm_h[sg][l8 + 5] = mg_f2bf(mg_bf2f(o_bf.s5) * mg_sigmoid(mg_bf2f(g_bf.s5)));
            slm_h[sg][l8 + 6] = mg_f2bf(mg_bf2f(o_bf.s6) * mg_sigmoid(mg_bf2f(g_bf.s6)));
            slm_h[sg][l8 + 7] = mg_f2bf(mg_bf2f(o_bf.s7) * mg_sigmoid(mg_bf2f(g_bf.s7)));
        } else {
            slm_h[sg][l8 + 0] = o_bf.s0;
            slm_h[sg][l8 + 1] = o_bf.s1;
            slm_h[sg][l8 + 2] = o_bf.s2;
            slm_h[sg][l8 + 3] = o_bf.s3;
            slm_h[sg][l8 + 4] = o_bf.s4;
            slm_h[sg][l8 + 5] = o_bf.s5;
            slm_h[sg][l8 + 6] = o_bf.s6;
            slm_h[sg][l8 + 7] = o_bf.s7;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);

        const int k0 = hq * 128;
        const ushort8 sraw = intel_sub_group_block_read_us8((const global ushort*)(Suh + k0));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = mg_bf2f(slm_h[sg][j * 16 + lane]) * (float)as_half(sraw[j]);
        }
        mg_exl3_fwht128_sg16(v, lane);
        ushort8 out_h;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const half hj = (half)v[j];
            out_h[j] = as_ushort(hj);
            sg_sum += (float)hj;
        }
        intel_sub_group_block_write_us8((global ushort*)(op + k0), out_h);
    }

    sg_sum = sub_group_reduce_add(sg_sum);
    if (lane == 0) slm_sum[sg] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(slm_sum[lane]);
        if (lane == 0) Asum[(long)m * 64 + 0] = tot;
    }
}

// Fused attention sigmoid output gate + EXL3 Suh/FWHT128 + per-row INT8 quantization for prefill o_proj.
// Eliminates 52 mg_attn_sigmoid_gate_bf16 + 52 exl3_input_had128_actq_row launches and 1.75 GB GDDR6 traffic/4K chunk.
// Requires K % 128 == 0 && K <= 4096.
// Grid: (M, 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_attn_sigmoid_gate_had128_actq_row(
    global const ushort* restrict Attn_o,
    global const ushort* restrict Gate,
    global const half*   restrict Suh,
    global char*         restrict Out_i8,
    global float*        restrict Sx,
    global float*        restrict Xhat_sum,
    const int M, const int K
) {
    local float  slm_red[8];
    local ushort slm_rot[4096];
    const int m    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (m >= M) return;
    const int n_blk = K >> 7;
    global const ushort* ap = Attn_o + (long)m * K;
    global const ushort* gp = Gate   + (long)m * K;
    global char*         op = Out_i8 + (long)m * K;

    float sg_max = 0.0f;
    for (int blk = sg; blk < n_blk; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 araw = intel_sub_group_block_read_us8(ap + k0);
        const ushort8 graw = intel_sub_group_block_read_us8(gp + k0);
        const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(Suh + k0));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float av = mg_bf2f(araw[j]);
            const float gv = mg_bf2f(graw[j]);
            const float sig = 1.0f / (1.0f + native_exp(-gv));
            v[j] = mg_bfr(av * sig) * (float)as_half(sraw[j]);
        }
        mg_exl3_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sg_max = fmax(sg_max, fabs(v[j]));
            slm_rot[k0 + j * 16 + lane] = as_ushort((half)v[j]);
        }
    }
    sg_max = sub_group_reduce_max(sg_max);
    if (lane == 0) slm_red[sg] = sg_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    float rmax = 0.0f;
    #pragma unroll
    for (int s_i = 0; s_i < 8; ++s_i) rmax = fmax(rmax, slm_red[s_i]);
    const float scale = fmax(rmax / 127.0f, 1e-12f);
    const float inv_s = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;

    int sg_qsum = 0;
    for (int blk = sg; blk < n_blk; blk += 8) {
        const int k0 = blk * 128;
        uchar8 q_vec;
        int gsum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float vj = (float)as_half(slm_rot[k0 + j * 16 + lane]);
            const int q = clamp((int)rint(vj * inv_s), -127, 127);
            q_vec[j] = (uchar)(char)q;
            gsum += q;
        }
        intel_sub_group_block_write_uc8((global uchar*)(op + k0), q_vec);
        sg_qsum += sub_group_reduce_add(gsum);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) slm_red[sg] = (float)sg_qsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int s_i = 0; s_i < 8; ++s_i) tot += slm_red[s_i];
        Sx[m] = scale;
        Xhat_sum[m] = scale * tot;
    }
}

// Fused attention sigmoid output gate + EXL3 Suh/FWHT128 + per-row INT4 quantization for StripInt4 prefill o_proj.
// Requires K % 128 == 0 && K <= 4096. Grid: (M, 1, 1), Local: (128, 1, 1)
inline void mg_exl3_store_i4_blk128(global uchar* dst64, const int q[8], const int lane) {
    const int p0 = (q[0] & 15) | ((sub_group_shuffle_xor(q[0], 1) & 15) << 4);
    const int p1 = (q[1] & 15) | ((sub_group_shuffle_xor(q[1], 1) & 15) << 4);
    const int p2 = (q[2] & 15) | ((sub_group_shuffle_xor(q[2], 1) & 15) << 4);
    const int p3 = (q[3] & 15) | ((sub_group_shuffle_xor(q[3], 1) & 15) << 4);
    const int p4 = (q[4] & 15) | ((sub_group_shuffle_xor(q[4], 1) & 15) << 4);
    const int p5 = (q[5] & 15) | ((sub_group_shuffle_xor(q[5], 1) & 15) << 4);
    const int p6 = (q[6] & 15) | ((sub_group_shuffle_xor(q[6], 1) & 15) << 4);
    const int p7 = (q[7] & 15) | ((sub_group_shuffle_xor(q[7], 1) & 15) << 4);
    const uint src = (uint)((lane & 7) << 1);
    const int hi = lane >= 8;
    const int s0 = sub_group_shuffle(p0, src), s1 = sub_group_shuffle(p1, src);
    const int s2 = sub_group_shuffle(p2, src), s3 = sub_group_shuffle(p3, src);
    const int s4 = sub_group_shuffle(p4, src), s5 = sub_group_shuffle(p5, src);
    const int s6 = sub_group_shuffle(p6, src), s7 = sub_group_shuffle(p7, src);
    const uchar b0 = (uchar)(hi ? s1 : s0);
    const uchar b1 = (uchar)(hi ? s3 : s2);
    const uchar b2 = (uchar)(hi ? s5 : s4);
    const uchar b3 = (uchar)(hi ? s7 : s6);
    intel_sub_group_block_write_uc4(dst64, (uchar4)(b0, b1, b2, b3));
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_attn_sigmoid_gate_had128_actq_i4_row(
    global const ushort* restrict Attn_o,
    global const ushort* restrict Gate,
    global const half*   restrict Suh,
    global uchar*        restrict Out_i4,
    global float*        restrict Sx,
    global float*        restrict Xhat_sum,
    const int M, const int K
) {
    local float  slm_red[8];
    local ushort slm_rot[4096];
    const int m    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (m >= M) return;
    const int n_blk = K >> 7;
    global const ushort* ap = Attn_o + (long)m * K;
    global const ushort* gp = Gate   + (long)m * K;
    global uchar*        op = Out_i4 + (long)m * (K >> 1);

    float sg_max = 0.0f;
    for (int blk = sg; blk < n_blk; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 araw = intel_sub_group_block_read_us8(ap + k0);
        const ushort8 graw = intel_sub_group_block_read_us8(gp + k0);
        const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(Suh + k0));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float av = mg_bf2f(araw[j]);
            const float gv = mg_bf2f(graw[j]);
            const float sig = 1.0f / (1.0f + native_exp(-gv));
            v[j] = mg_bfr(av * sig) * (float)as_half(sraw[j]);
        }
        mg_exl3_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sg_max = fmax(sg_max, fabs(v[j]));
            slm_rot[k0 + j * 16 + lane] = as_ushort((half)v[j]);
        }
    }
    sg_max = sub_group_reduce_max(sg_max);
    if (lane == 0) slm_red[sg] = sg_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    float rmax = 0.0f;
    #pragma unroll
    for (int s_i = 0; s_i < 8; ++s_i) rmax = fmax(rmax, slm_red[s_i]);
    const float scale = fmax(rmax * (1.0f / 7.0f), 1e-12f);
    const float inv_s = (rmax > 1e-12f) ? (7.0f / rmax) : 0.0f;

    int sg_qsum = 0;
    for (int blk = sg; blk < n_blk; blk += 8) {
        const int k0 = blk * 128;
        int q[8];
        int gsum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float vj = (float)as_half(slm_rot[k0 + j * 16 + lane]);
            q[j] = clamp((int)rint(vj * inv_s), -7, 7);
            gsum += q[j];
        }
        mg_exl3_store_i4_blk128(op + blk * 64, q, lane);
        sg_qsum += sub_group_reduce_add(gsum);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) slm_red[sg] = (float)sg_qsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int s_i = 0; s_i < 8; ++s_i) tot += slm_red[s_i];
        Sx[m] = scale;
        Xhat_sum[m] = scale * tot;
    }
}

#ifdef MG_DECODE128_ONLY
// 128-GRF 1-pass zero-SLM fused attention sigmoid gate + EXL3 Suh/FWHT128 + per-256-group INT4 quantizer (K % 256 == 0).
// Grid: (M, 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_attn_sigmoid_gate_had128_actq_i4_g256(
    global const ushort* restrict Attn_o,
    global const ushort* restrict Gate,
    global const half*   restrict Suh,
    global uchar*        restrict Out_i4,
    global float*        restrict Sx,
    global float*        restrict Xhat_sum,
    const int M, const int K
) {
    local float sg_sum[8];
    const int m    = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (m >= M) return;
    const int n_grp = K >> 8;
    global const ushort* ap = Attn_o + (long)m * K;
    global const ushort* gp = Gate   + (long)m * K;
    global uchar*        op = Out_i4 + (long)m * (K >> 1);
    float xhat_acc = 0.0f;

    for (int g = sg; g < n_grp; g += 8) {
        const int k0 = g << 8;
        float v0[8], v1[8];
        {
            const ushort8 araw = intel_sub_group_block_read_us8(ap + k0);
            const ushort8 graw = intel_sub_group_block_read_us8(gp + k0);
            const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(Suh + k0));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float av = mg_bf2f(araw[j]);
                const float gv = mg_bf2f(graw[j]);
                const float sig = 1.0f / (1.0f + native_exp(-gv));
                v0[j] = mg_bfr(av * sig) * (float)as_half(sraw[j]);
            }
            mg_exl3_fwht128_sg16(v0, lane);
        }
        {
            const ushort8 araw = intel_sub_group_block_read_us8(ap + k0 + 128);
            const ushort8 graw = intel_sub_group_block_read_us8(gp + k0 + 128);
            const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(Suh + k0 + 128));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float av = mg_bf2f(araw[j]);
                const float gv = mg_bf2f(graw[j]);
                const float sig = 1.0f / (1.0f + native_exp(-gv));
                v1[j] = mg_bfr(av * sig) * (float)as_half(sraw[j]);
            }
            mg_exl3_fwht128_sg16(v1, lane);
        }
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmax(amax, fmax(fabs(v0[j]), fabs(v1[j])));
        amax = sub_group_reduce_max(amax);
        const float sf   = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f;
        const float invs = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        int q0[8], q1[8];
        int qsum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            q0[j] = clamp((int)rint(v0[j] * invs), -7, 7);
            q1[j] = clamp((int)rint(v1[j] * invs), -7, 7);
            qsum += q0[j] + q1[j];
        }
        mg_exl3_store_i4_blk128(op + g * 128,      q0, lane);
        mg_exl3_store_i4_blk128(op + g * 128 + 64, q1, lane);
        xhat_acc = fma((float)sub_group_reduce_add(qsum), sf, xhat_acc);
        if (lane == 0) Sx[(long)g * M + m] = sf;
    }
    if (lane == 0) sg_sum[sg] = xhat_acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int s_i = 0; s_i < 8; ++s_i) tot += sg_sum[s_i];
        Xhat_sum[m] = tot;
    }
}

// 128-GRF Fused TP=2 i6_g64 Unpack + Add + Centered Sandwich Norm + Paired EXL3 Suh/FWHT128 per-256-group INT4 Quant.
// Eliminates d_h DRAM write (when write_norm_out==0) + d_h DRAM read + separate actq_i4_g256_pair launch!
// Supports zero-copy row-sliced BCS AllReduce via sx_stride (total chunk M).
// Requires H % 256 == 0 && H <= 8192. Grid: (slice_M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_unpack_add_i6_g64_post_pre_norm_actq_i4_g256_pair(
    global const uchar*  restrict my_slot,
    global const ushort* restrict sub_out,
    global ushort*       restrict residual,
    global const ushort* restrict post_w,
    global const ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    global const half*   restrict Suh0,
    global const half*   restrict Suh1,
    global uchar*        restrict A0_i4,
    global float*        restrict Sx0,
    global float*        restrict Xhat0,
    global uchar*        restrict A1_i4,
    global float*        restrict Sx1,
    global float*        restrict Xhat1,
    const int slice_M, const int H, const float post_eps, const float pre_eps,
    const int sx_stride, const int write_norm_out
) {
    const int m = (int)get_group_id(0);
    if (m >= slice_M) return;
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int n_grp256 = H >> 8;
    const int n_grp64  = H >> 6;
    const long row_off = (long)m * (long)H;
    const long hi_off  = (long)slice_M * (long)(H >> 1);
    const long sc_off  = hi_off + (long)slice_M * (long)(H >> 2);
    global const uint*   lo_v   = (global const uint*)(my_slot + (long)m * (long)(H >> 1));
    global const ushort* hi_v   = ((global const ushort*)(my_slot + hi_off)) + (long)m * (long)(H >> 3);
    global const half*   sc_row = ((global const half*)(my_slot + sc_off)) + (long)m * (long)n_grp64;
    global const uint4*  sv     = (global const uint4*)(sub_out + row_off);

    local float  sg_red[16];
    local float  sg_red1[16];
    local float  sg_res[2];
    local ushort slm_h[16][256];
    uint4 loc[4];
    float sum2_s = 0.0f;

    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int g = sg + ki * 16;
        if (g < n_grp256) {
            #pragma unroll
            for (int hb = 0; hb < 2; ++hb) {
                const int b    = (g << 1) + hb;
                const int idx  = (b << 4) + lane;
                const float sc = (float)sc_row[(b << 1) + (lane >> 3)];
                const uint lo  = lo_v[idx];
                const uint hi  = (uint)hi_v[idx];
                const float8 a = mg_unpack_bf16_8(sv[idx]);
                const float8 o = (float8)(
                    fma((float)((int)(( lo        & 15u) | (( hi        & 3u) << 4)) - 32), sc, a.s0),
                    fma((float)((int)(((lo >>  4) & 15u) | (((hi >>  2) & 3u) << 4)) - 32), sc, a.s1),
                    fma((float)((int)(((lo >>  8) & 15u) | (((hi >>  4) & 3u) << 4)) - 32), sc, a.s2),
                    fma((float)((int)(((lo >> 12) & 15u) | (((hi >>  6) & 3u) << 4)) - 32), sc, a.s3),
                    fma((float)((int)(((lo >> 16) & 15u) | (((hi >>  8) & 3u) << 4)) - 32), sc, a.s4),
                    fma((float)((int)(((lo >> 20) & 15u) | (((hi >> 10) & 3u) << 4)) - 32), sc, a.s5),
                    fma((float)((int)(((lo >> 24) & 15u) | (((hi >> 12) & 3u) << 4)) - 32), sc, a.s6),
                    fma((float)((int)(((lo >> 28) & 15u) | (((hi >> 14) & 3u) << 4)) - 32), sc, a.s7)
                );
                const uint4 sp = mg_pack_bf16_8(o);
                loc[ki * 2 + hb] = sp;
                const float8 fv = mg_unpack_bf16_8(sp);
                sum2_s = fma(fv.s0, fv.s0, fma(fv.s1, fv.s1, fma(fv.s2, fv.s2, fma(fv.s3, fv.s3, sum2_s))));
                sum2_s = fma(fv.s4, fv.s4, fma(fv.s5, fv.s5, fma(fv.s6, fv.s6, fma(fv.s7, fv.s7, sum2_s))));
            }
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[lane]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    global uint4*       rv  = (global uint4*)(residual + row_off);
    global const uint4* pwv = (global const uint4*)post_w;
    float sum2_r = 0.0f;
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int g = sg + ki * 16;
        if (g < n_grp256) {
            #pragma unroll
            for (int hb = 0; hb < 2; ++hb) {
                const int idx    = (((g << 1) + hb) << 4) + lane;
                const float8 u   = mg_unpack_bf16_8(loc[ki * 2 + hb]);
                const float8 pw  = mg_unpack_bf16_8(pwv[idx]);
                const float8 rv0 = mg_unpack_bf16_8(rv[idx]);
                const float8 r = (float8)(
                    mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
                    mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
                    mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
                    mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
                    mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
                    mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
                    mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
                    mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
                );
                const uint4 rp = mg_pack_bf16_8(r);
                rv[idx] = rp;
                loc[ki * 2 + hb] = rp;
                sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
                sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
            }
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[lane]);
        if (lane == 0) sg_res[1] = rsqrt(tot / (float)H + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    global const uint4* prw = (global const uint4*)pre_w;
    global uint4*       nv  = (global uint4*)(norm_out + row_off);
    global uchar*       ar0 = A0_i4 + (long)m * (H >> 1);
    global uchar*       ar1 = A1_i4 + (long)m * (H >> 1);
    float xhat_acc0 = 0.0f, xhat_acc1 = 0.0f;

    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int g = sg + ki * 16;
        if (g < n_grp256) {
            const int idx0 = ((g << 1) << 4) + lane;
            const int idx1 = (((g << 1) + 1) << 4) + lane;
            const uint4 h0 = mg_pack_bf16_8(mg_unpack_bf16_8(loc[ki * 2 + 0]) * inv_pre * ((float8)(1.0f) + mg_unpack_bf16_8(prw[idx0])));
            const uint4 h1 = mg_pack_bf16_8(mg_unpack_bf16_8(loc[ki * 2 + 1]) * inv_pre * ((float8)(1.0f) + mg_unpack_bf16_8(prw[idx1])));
            if (write_norm_out != 0) {
                nv[idx0] = h0;
                nv[idx1] = h1;
            }
            ((local uint4*)slm_h[sg])[lane]      = h0;
            ((local uint4*)slm_h[sg])[16 + lane] = h1;
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);

            const int k0 = g << 8;
            {
                const ushort8 s0 = intel_sub_group_block_read_us8((global const ushort*)(Suh0 + k0));
                const ushort8 s1 = intel_sub_group_block_read_us8((global const ushort*)(Suh0 + k0 + 128));
                float v0[8], v1[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v0[j] = mg_bf2f(slm_h[sg][j * 16 + lane])       * (float)as_half(s0[j]);
                    v1[j] = mg_bf2f(slm_h[sg][128 + j * 16 + lane]) * (float)as_half(s1[j]);
                }
                mg_exl3_fwht128_sg16(v0, lane);
                mg_exl3_fwht128_sg16(v1, lane);
                float amax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) amax = fmax(amax, fmax(fabs(v0[j]), fabs(v1[j])));
                amax = sub_group_reduce_max(amax);
                const float sf   = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f;
                const float invs = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                int q0[8], q1[8];
                int qsum = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    q0[j] = clamp((int)rint(v0[j] * invs), -7, 7);
                    q1[j] = clamp((int)rint(v1[j] * invs), -7, 7);
                    qsum += q0[j] + q1[j];
                }
                mg_exl3_store_i4_blk128(ar0 + g * 128,      q0, lane);
                mg_exl3_store_i4_blk128(ar0 + g * 128 + 64, q1, lane);
                xhat_acc0 = fma((float)sub_group_reduce_add(qsum), sf, xhat_acc0);
                if (lane == 0) Sx0[(long)g * sx_stride + m] = sf;
            }
            {
                const ushort8 s0 = intel_sub_group_block_read_us8((global const ushort*)(Suh1 + k0));
                const ushort8 s1 = intel_sub_group_block_read_us8((global const ushort*)(Suh1 + k0 + 128));
                float v0[8], v1[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v0[j] = mg_bf2f(slm_h[sg][j * 16 + lane])       * (float)as_half(s0[j]);
                    v1[j] = mg_bf2f(slm_h[sg][128 + j * 16 + lane]) * (float)as_half(s1[j]);
                }
                mg_exl3_fwht128_sg16(v0, lane);
                mg_exl3_fwht128_sg16(v1, lane);
                float amax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) amax = fmax(amax, fmax(fabs(v0[j]), fabs(v1[j])));
                amax = sub_group_reduce_max(amax);
                const float sf   = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f;
                const float invs = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                int q0[8], q1[8];
                int qsum = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    q0[j] = clamp((int)rint(v0[j] * invs), -7, 7);
                    q1[j] = clamp((int)rint(v1[j] * invs), -7, 7);
                    qsum += q0[j] + q1[j];
                }
                mg_exl3_store_i4_blk128(ar1 + g * 128,      q0, lane);
                mg_exl3_store_i4_blk128(ar1 + g * 128 + 64, q1, lane);
                xhat_acc1 = fma((float)sub_group_reduce_add(qsum), sf, xhat_acc1);
                if (lane == 0) Sx1[(long)g * sx_stride + m] = sf;
            }
        }
    }
    if (lane == 0) { sg_red[sg] = xhat_acc0; sg_red1[sg] = xhat_acc1; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t0 = sub_group_reduce_add(sg_red[lane]);
        const float t1 = sub_group_reduce_add(sg_red1[lane]);
        if (lane == 0) { Xhat0[m] = t0; Xhat1[m] = t1; }
    }
}

// 128-GRF 0-SLM-transpose Orthogonal-RMS Fused post_norm + residual add + pre_norm + paired per-row INT4 quantizer (1x/PP2, H <= 8192, H % 128 == 0).
// Uses block_read_us8/block_write_us8 directly in FWHT128 [j*16+lane] layout (136 B SLM total, 0 transpose barriers, 100% occupancy).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_post_norm_add_pre_norm_actq_i4_row_pair(
    global const ushort* restrict sub_out,
    global ushort*       restrict residual,
    global const ushort* restrict post_w,
    global const ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    global const half*   restrict Suh0,
    global const half*   restrict Suh1,
    global uchar*        restrict A0_i4,
    global float*        restrict Sx0,
    global float*        restrict Xhat0,
    global uchar*        restrict A1_i4,
    global float*        restrict Sx1,
    global float*        restrict Xhat1,
    const int M,
    const int H,
    const float post_eps,
    const float pre_eps,
    const int write_norm_out
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int n_blk = H >> 7;
    const long row_off = (long)m * (long)H;
    global const ushort* sr = sub_out + row_off;
    global ushort*       rr = residual + row_off;
    global ushort*       nr = norm_out + row_off;

    local float sg_red0[16];
    local float sg_red1[16];
    local float sg_res[2];
    ushort8 loc[4];
    float sum2_s = 0.0f;

    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const ushort8 sp = intel_sub_group_block_read_us8(sr + (b << 7));
            loc[bi] = sp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float fv = mg_bf2f(sp[j]);
                sum2_s = fma(fv, fv, sum2_s);
            }
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red0[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red0[lane]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    float sum2_r = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int k0     = b << 7;
            const ushort8 sp = loc[bi];
            const ushort8 pw = intel_sub_group_block_read_us8(post_w + k0);
            const ushort8 r0 = intel_sub_group_block_read_us8(rr + k0);
            ushort8 rp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float rv = mg_bfr(mg_bf2f(r0[j]) + mg_bfr(mg_bf2f(sp[j]) * inv_post * (1.0f + mg_bf2f(pw[j]))));
                rp[j] = mg_f2bf(rv);
                sum2_r = fma(rv, rv, sum2_r);
            }
            intel_sub_group_block_write_us8(rr + k0, rp);
            loc[bi] = rp;
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red0[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red0[lane]);
        if (lane == 0) sg_res[1] = rsqrt(tot / (float)H + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    float ssq0 = 0.0f, ssq1 = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int k0     = b << 7;
            const ushort8 rp = loc[bi];
            const ushort8 pw = intel_sub_group_block_read_us8(pre_w + k0);
            const ushort8 s0 = intel_sub_group_block_read_us8((global const ushort*)(Suh0 + k0));
            const ushort8 s1 = intel_sub_group_block_read_us8((global const ushort*)(Suh1 + k0));
            ushort8 hp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const ushort hb = mg_f2bf(mg_bf2f(rp[j]) * inv_pre * (1.0f + mg_bf2f(pw[j])));
                hp[j] = hb;
                const float hf = mg_bf2f(hb);
                const float x0 = hf * (float)as_half(s0[j]);
                const float x1 = hf * (float)as_half(s1[j]);
                ssq0 = fma(x0, x0, ssq0);
                ssq1 = fma(x1, x1, ssq1);
            }
            if (write_norm_out != 0) intel_sub_group_block_write_us8(nr + k0, hp);
            loc[bi] = hp;
        }
    }
    ssq0 = sub_group_reduce_add(ssq0);
    ssq1 = sub_group_reduce_add(ssq1);
    if (lane == 0) { sg_red0[sg] = ssq0; sg_red1[sg] = ssq1; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t0 = sub_group_reduce_add(sg_red0[lane]);
        const float t1 = sub_group_reduce_add(sg_red1[lane]);
        if (lane == 0) {
            const float r0 = sqrt(t0 / (float)H);
            const float r1 = sqrt(t1 / (float)H);
            sg_res[0] = (r0 > 1e-12f) ? (3.2f * r0 * (1.0f / 7.0f)) : 0.0f;
            sg_res[1] = (r1 > 1e-12f) ? (3.2f * r1 * (1.0f / 7.0f)) : 0.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sc0 = sg_res[0], is0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
    const float sc1 = sg_res[1], is1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;

    global uchar* ar0 = A0_i4 + (long)m * (H >> 1);
    global uchar* ar1 = A1_i4 + (long)m * (H >> 1);
    int qsum0 = 0, qsum1 = 0;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int k0 = b << 7;
            const ushort8 hp = loc[bi];
            float hb[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) hb[j] = mg_bf2f(hp[j]);
            {
                const ushort8 s0 = intel_sub_group_block_read_us8((global const ushort*)(Suh0 + k0));
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = hb[j] * (float)as_half(s0[j]);
                mg_exl3_fwht128_sg16(v, lane);
                int q[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { q[j] = clamp((int)rint(v[j] * is0), -7, 7); qsum0 += q[j]; }
                mg_exl3_store_i4_blk128(ar0 + (long)b * 64, q, lane);
            }
            {
                const ushort8 s1 = intel_sub_group_block_read_us8((global const ushort*)(Suh1 + k0));
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = hb[j] * (float)as_half(s1[j]);
                mg_exl3_fwht128_sg16(v, lane);
                int q[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { q[j] = clamp((int)rint(v[j] * is1), -7, 7); qsum1 += q[j]; }
                mg_exl3_store_i4_blk128(ar1 + (long)b * 64, q, lane);
            }
        }
    }
    const int sgt0 = sub_group_reduce_add(qsum0);
    const int sgt1 = sub_group_reduce_add(qsum1);
    if (lane == 0) { sg_red0[sg] = (float)sgt0; sg_red1[sg] = (float)sgt1; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t0 = sub_group_reduce_add(sg_red0[lane]);
        const float t1 = sub_group_reduce_add(sg_red1[lane]);
        if (lane == 0) {
            Sx0[m] = sc0; Xhat0[m] = sc0 * t0;
            Sx1[m] = sc1; Xhat1[m] = sc1 * t1;
        }
    }
}

// 128-GRF 0-SLM-transpose Orthogonal-RMS Fused post_norm + residual add + pre_norm + QUAD (Q/K/V/Gate) per-row INT4 quantizer (1x/PP2).
// Direct block_read_us8/block_write_us8 in FWHT128 layout (272 B SLM total, 0 transpose barriers, 100% occupancy).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_post_norm_add_pre_norm_actq_i4_row_quad(
    global const ushort* restrict sub_out,
    global ushort*       restrict residual,
    global const ushort* restrict post_w,
    global const ushort* restrict pre_w,
    global const half*   restrict Suh0,
    global const half*   restrict Suh1,
    global const half*   restrict Suh2,
    global const half*   restrict Suh3,
    global uchar*        restrict A0_i4,
    global float*        restrict Sx0,
    global float*        restrict Xhat0,
    global uchar*        restrict A1_i4,
    global float*        restrict Sx1,
    global float*        restrict Xhat1,
    global uchar*        restrict A2_i4,
    global float*        restrict Sx2,
    global float*        restrict Xhat2,
    global uchar*        restrict A3_i4,
    global float*        restrict Sx3,
    global float*        restrict Xhat3,
    const int M,
    const int H,
    const float post_eps,
    const float pre_eps
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int n_blk = H >> 7;
    const long row_off = (long)m * (long)H;
    global const ushort* sr = sub_out + row_off;
    global ushort*       rr = residual + row_off;

    local float sg_red[4][16];
    local float sg_res[4];
    ushort8 loc[4];
    float sum2_s = 0.0f;

    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const ushort8 sp = intel_sub_group_block_read_us8(sr + (b << 7));
            loc[bi] = sp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float fv = mg_bf2f(sp[j]);
                sum2_s = fma(fv, fv, sum2_s);
            }
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red[0][sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[0][lane]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    float sum2_r = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int k0     = b << 7;
            const ushort8 sp = loc[bi];
            const ushort8 pw = intel_sub_group_block_read_us8(post_w + k0);
            const ushort8 r0 = intel_sub_group_block_read_us8(rr + k0);
            ushort8 rp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float rv = mg_bfr(mg_bf2f(r0[j]) + mg_bfr(mg_bf2f(sp[j]) * inv_post * (1.0f + mg_bf2f(pw[j]))));
                rp[j] = mg_f2bf(rv);
                sum2_r = fma(rv, rv, sum2_r);
            }
            intel_sub_group_block_write_us8(rr + k0, rp);
            loc[bi] = rp;
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red[0][sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[0][lane]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[0];

    float ssq0 = 0.0f, ssq1 = 0.0f, ssq2 = 0.0f, ssq3 = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int k0     = b << 7;
            const ushort8 rp = loc[bi];
            const ushort8 pw = intel_sub_group_block_read_us8(pre_w + k0);
            const ushort8 s0 = intel_sub_group_block_read_us8((global const ushort*)(Suh0 + k0));
            const ushort8 s1 = intel_sub_group_block_read_us8((global const ushort*)(Suh1 + k0));
            const ushort8 s2 = intel_sub_group_block_read_us8((global const ushort*)(Suh2 + k0));
            const ushort8 s3 = intel_sub_group_block_read_us8((global const ushort*)(Suh3 + k0));
            ushort8 hp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const ushort hb = mg_f2bf(mg_bf2f(rp[j]) * inv_pre * (1.0f + mg_bf2f(pw[j])));
                hp[j] = hb;
                const float hf = mg_bf2f(hb);
                const float x0 = hf * (float)as_half(s0[j]);
                const float x1 = hf * (float)as_half(s1[j]);
                const float x2 = hf * (float)as_half(s2[j]);
                const float x3 = hf * (float)as_half(s3[j]);
                ssq0 = fma(x0, x0, ssq0);
                ssq1 = fma(x1, x1, ssq1);
                ssq2 = fma(x2, x2, ssq2);
                ssq3 = fma(x3, x3, ssq3);
            }
            loc[bi] = hp;
        }
    }
    ssq0 = sub_group_reduce_add(ssq0); ssq1 = sub_group_reduce_add(ssq1);
    ssq2 = sub_group_reduce_add(ssq2); ssq3 = sub_group_reduce_add(ssq3);
    if (lane == 0) { sg_red[0][sg] = ssq0; sg_red[1][sg] = ssq1; sg_red[2][sg] = ssq2; sg_red[3][sg] = ssq3; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 4) {
        const float t = sub_group_reduce_add(sg_red[sg][lane]);
        if (lane == 0) {
            const float r = sqrt(t / (float)H);
            sg_res[sg] = (r > 1e-12f) ? (3.2f * r * (1.0f / 7.0f)) : 0.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sc0 = sg_res[0], is0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
    const float sc1 = sg_res[1], is1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
    const float sc2 = sg_res[2], is2 = (sc2 > 0.0f) ? (1.0f / sc2) : 0.0f;
    const float sc3 = sg_res[3], is3 = (sc3 > 0.0f) ? (1.0f / sc3) : 0.0f;

    global uchar* ar0 = A0_i4 + (long)m * (H >> 1);
    global uchar* ar1 = A1_i4 + (long)m * (H >> 1);
    global uchar* ar2 = A2_i4 + (long)m * (H >> 1);
    global uchar* ar3 = A3_i4 + (long)m * (H >> 1);
    int qsum0 = 0, qsum1 = 0, qsum2 = 0, qsum3 = 0;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int k0 = b << 7;
            const ushort8 hp = loc[bi];
            float hb[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) hb[j] = mg_bf2f(hp[j]);
            #define MG_QUAD_PROJ(SUH, IS, AR, QS) { \
                const ushort8 _s = intel_sub_group_block_read_us8((global const ushort*)((SUH) + k0)); \
                float _v[8]; \
                _Pragma("unroll") \
                for (int _j = 0; _j < 8; ++_j) _v[_j] = hb[_j] * (float)as_half(_s[_j]); \
                mg_exl3_fwht128_sg16(_v, lane); \
                int _q[8]; \
                _Pragma("unroll") \
                for (int _j = 0; _j < 8; ++_j) { _q[_j] = clamp((int)rint(_v[_j] * (IS)), -7, 7); (QS) += _q[_j]; } \
                mg_exl3_store_i4_blk128((AR) + (long)b * 64, _q, lane); \
            }
            MG_QUAD_PROJ(Suh0, is0, ar0, qsum0)
            MG_QUAD_PROJ(Suh1, is1, ar1, qsum1)
            MG_QUAD_PROJ(Suh2, is2, ar2, qsum2)
            MG_QUAD_PROJ(Suh3, is3, ar3, qsum3)
            #undef MG_QUAD_PROJ
        }
    }
    const int sgt0 = sub_group_reduce_add(qsum0);
    const int sgt1 = sub_group_reduce_add(qsum1);
    const int sgt2 = sub_group_reduce_add(qsum2);
    const int sgt3 = sub_group_reduce_add(qsum3);
    if (lane == 0) { sg_red[0][sg] = (float)sgt0; sg_red[1][sg] = (float)sgt1; sg_red[2][sg] = (float)sgt2; sg_red[3][sg] = (float)sgt3; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t0 = sub_group_reduce_add(sg_red[0][lane]);
        const float t1 = sub_group_reduce_add(sg_red[1][lane]);
        const float t2 = sub_group_reduce_add(sg_red[2][lane]);
        const float t3 = sub_group_reduce_add(sg_red[3][lane]);
        if (lane == 0) {
            Sx0[m] = sc0; Xhat0[m] = sc0 * t0;
            Sx1[m] = sc1; Xhat1[m] = sc1 * t1;
            Sx2[m] = sc2; Xhat2[m] = sc2 * t2;
            Sx3[m] = sc3; Xhat3[m] = sc3 * t3;
        }
    }
}

// 128-GRF 0-slm_rot Orthogonal-RMS Fused TP=2 i6_g64 unpack+add + sandwich norm + paired per-row INT4 quantizer (H <= 8192).
// Grid: (slice_M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_unpack_add_i6_g64_post_pre_norm_actq_i4_row_pair(
    global const uchar*  restrict my_slot,
    global const ushort* restrict sub_out,
    global ushort*       restrict residual,
    global const ushort* restrict post_w,
    global const ushort* restrict pre_w,
    global ushort*       restrict norm_out,
    global const half*   restrict Suh0,
    global const half*   restrict Suh1,
    global uchar*        restrict A0_i4,
    global float*        restrict Sx0,
    global float*        restrict Xhat0,
    global uchar*        restrict A1_i4,
    global float*        restrict Sx1,
    global float*        restrict Xhat1,
    const int slice_M,
    const int H,
    const float post_eps,
    const float pre_eps,
    const int write_norm_out
) {
    const int m = (int)get_group_id(0);
    if (m >= slice_M) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_blk   = H >> 7;
    const int n_grp64 = H >> 6;
    const long row_off = (long)m * (long)H;
    const long hi_off  = (long)slice_M * (long)(H >> 1);
    const long sc_off  = hi_off + (long)slice_M * (long)(H >> 2);
    global const uint*   lo_v   = (global const uint*)(my_slot + (long)m * (long)(H >> 1));
    global const ushort* hi_v   = ((global const ushort*)(my_slot + hi_off)) + (long)m * (long)(H >> 3);
    global const half*   sc_row = ((global const half*)(my_slot + sc_off)) + (long)m * (long)n_grp64;
    global const uint4*  sv     = (global const uint4*)(sub_out + row_off);

    local float  sg_red0[16];
    local float  sg_red1[16];
    local float  sg_res[2];
    local ushort slm_h[16][128];
    uint4 loc[4];
    float sum2_s = 0.0f;

    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int idx  = (b << 4) + lane;
            const float sc = (float)sc_row[(b << 1) + (lane >> 3)];
            const uint lo  = lo_v[idx];
            const uint hi  = (uint)hi_v[idx];
            const float8 a = mg_unpack_bf16_8(sv[idx]);
            const float8 o = (float8)(
                fma((float)((int)(( lo        & 15u) | (( hi        & 3u) << 4)) - 32), sc, a.s0),
                fma((float)((int)(((lo >>  4) & 15u) | (((hi >>  2) & 3u) << 4)) - 32), sc, a.s1),
                fma((float)((int)(((lo >>  8) & 15u) | (((hi >>  4) & 3u) << 4)) - 32), sc, a.s2),
                fma((float)((int)(((lo >> 12) & 15u) | (((hi >>  6) & 3u) << 4)) - 32), sc, a.s3),
                fma((float)((int)(((lo >> 16) & 15u) | (((hi >>  8) & 3u) << 4)) - 32), sc, a.s4),
                fma((float)((int)(((lo >> 20) & 15u) | (((hi >> 10) & 3u) << 4)) - 32), sc, a.s5),
                fma((float)((int)(((lo >> 24) & 15u) | (((hi >> 12) & 3u) << 4)) - 32), sc, a.s6),
                fma((float)((int)(((lo >> 28) & 15u) | (((hi >> 14) & 3u) << 4)) - 32), sc, a.s7)
            );
            const uint4 sp = mg_pack_bf16_8(o);
            loc[bi] = sp;
            const float8 fv = mg_unpack_bf16_8(sp);
            sum2_s = fma(fv.s0, fv.s0, fma(fv.s1, fv.s1, fma(fv.s2, fv.s2, fma(fv.s3, fv.s3, sum2_s))));
            sum2_s = fma(fv.s4, fv.s4, fma(fv.s5, fv.s5, fma(fv.s6, fv.s6, fma(fv.s7, fv.s7, sum2_s))));
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red0[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red0[lane]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    global uint4*       rv  = (global uint4*)(residual + row_off);
    global const uint4* pwv = (global const uint4*)post_w;
    global const uint4* prw = (global const uint4*)pre_w;
    global uint4*       nv  = (global uint4*)(norm_out + row_off);
    float sum2_r = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int idx    = (b << 4) + lane;
            const float8 u   = mg_unpack_bf16_8(loc[bi]);
            const float8 pw  = mg_unpack_bf16_8(pwv[idx]);
            const float8 rv0 = mg_unpack_bf16_8(rv[idx]);
            const float8 r = (float8)(
                mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
                mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
                mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
                mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
                mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
                mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
                mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
                mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
            );
            const uint4 rp = mg_pack_bf16_8(r);
            rv[idx] = rp;
            loc[bi] = rp;
            sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
            sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red0[sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red0[lane]);
        if (lane == 0) sg_res[1] = rsqrt(tot / (float)H + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[1];

    global const half8* sh0v = (global const half8*)Suh0;
    global const half8* sh1v = (global const half8*)Suh1;
    float ssq0 = 0.0f, ssq1 = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int idx = (b << 4) + lane;
            const uint4 hp = mg_pack_bf16_8(mg_unpack_bf16_8(loc[bi]) * inv_pre * ((float8)(1.0f) + mg_unpack_bf16_8(prw[idx])));
            if (write_norm_out != 0) nv[idx] = hp;
            loc[bi] = hp;
            const float8 hf = mg_unpack_bf16_8(hp);
            const float8 x0 = hf * convert_float8(sh0v[idx]);
            const float8 x1 = hf * convert_float8(sh1v[idx]);
            ssq0 = fma(x0.s0, x0.s0, fma(x0.s1, x0.s1, fma(x0.s2, x0.s2, fma(x0.s3, x0.s3, ssq0))));
            ssq0 = fma(x0.s4, x0.s4, fma(x0.s5, x0.s5, fma(x0.s6, x0.s6, fma(x0.s7, x0.s7, ssq0))));
            ssq1 = fma(x1.s0, x1.s0, fma(x1.s1, x1.s1, fma(x1.s2, x1.s2, fma(x1.s3, x1.s3, ssq1))));
            ssq1 = fma(x1.s4, x1.s4, fma(x1.s5, x1.s5, fma(x1.s6, x1.s6, fma(x1.s7, x1.s7, ssq1))));
        }
    }
    ssq0 = sub_group_reduce_add(ssq0);
    ssq1 = sub_group_reduce_add(ssq1);
    if (lane == 0) { sg_red0[sg] = ssq0; sg_red1[sg] = ssq1; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t0 = sub_group_reduce_add(sg_red0[lane]);
        const float t1 = sub_group_reduce_add(sg_red1[lane]);
        if (lane == 0) {
            const float r0 = sqrt(t0 / (float)H);
            const float r1 = sqrt(t1 / (float)H);
            sg_res[0] = (r0 > 1e-12f) ? (3.2f * r0 * (1.0f / 7.0f)) : 0.0f;
            sg_res[1] = (r1 > 1e-12f) ? (3.2f * r1 * (1.0f / 7.0f)) : 0.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sc0 = sg_res[0], is0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
    const float sc1 = sg_res[1], is1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;

    global uchar* ar0 = A0_i4 + (long)m * (H >> 1);
    global uchar* ar1 = A1_i4 + (long)m * (H >> 1);
    int qsum0 = 0, qsum1 = 0;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int k0 = b << 7;
            ((local uint4*)slm_h[sg])[lane] = loc[bi];
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            float hb[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) hb[j] = mg_bf2f(slm_h[sg][j * 16 + lane]);
            {
                const ushort8 s0 = intel_sub_group_block_read_us8((global const ushort*)(Suh0 + k0));
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = hb[j] * (float)as_half(s0[j]);
                mg_exl3_fwht128_sg16(v, lane);
                int q[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { q[j] = clamp((int)rint(v[j] * is0), -7, 7); qsum0 += q[j]; }
                mg_exl3_store_i4_blk128(ar0 + (long)b * 64, q, lane);
            }
            {
                const ushort8 s1 = intel_sub_group_block_read_us8((global const ushort*)(Suh1 + k0));
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = hb[j] * (float)as_half(s1[j]);
                mg_exl3_fwht128_sg16(v, lane);
                int q[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { q[j] = clamp((int)rint(v[j] * is1), -7, 7); qsum1 += q[j]; }
                mg_exl3_store_i4_blk128(ar1 + (long)b * 64, q, lane);
            }
        }
    }
    const int sgt0 = sub_group_reduce_add(qsum0);
    const int sgt1 = sub_group_reduce_add(qsum1);
    if (lane == 0) { sg_red0[sg] = (float)sgt0; sg_red1[sg] = (float)sgt1; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t0 = sub_group_reduce_add(sg_red0[lane]);
        const float t1 = sub_group_reduce_add(sg_red1[lane]);
        if (lane == 0) {
            Sx0[m] = sc0; Xhat0[m] = sc0 * t0;
            Sx1[m] = sc1; Xhat1[m] = sc1 * t1;
        }
    }
}

// 128-GRF 0-slm_rot Orthogonal-RMS Fused TP=2 i6_g64 unpack+add + sandwich norm + QUAD (Q/K/V/Gate) per-row INT4 quantizer.
// Grid: (slice_M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_tp2_ar_unpack_add_i6_g64_post_pre_norm_actq_i4_row_quad(
    global const uchar*  restrict my_slot,
    global const ushort* restrict sub_out,
    global ushort*       restrict residual,
    global const ushort* restrict post_w,
    global const ushort* restrict pre_w,
    global const half*   restrict Suh0,
    global const half*   restrict Suh1,
    global const half*   restrict Suh2,
    global const half*   restrict Suh3,
    global uchar*        restrict A0_i4,
    global float*        restrict Sx0,
    global float*        restrict Xhat0,
    global uchar*        restrict A1_i4,
    global float*        restrict Sx1,
    global float*        restrict Xhat1,
    global uchar*        restrict A2_i4,
    global float*        restrict Sx2,
    global float*        restrict Xhat2,
    global uchar*        restrict A3_i4,
    global float*        restrict Sx3,
    global float*        restrict Xhat3,
    const int slice_M,
    const int H,
    const float post_eps,
    const float pre_eps
) {
    const int m = (int)get_group_id(0);
    if (m >= slice_M) return;
    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int n_blk   = H >> 7;
    const int n_grp64 = H >> 6;
    const long row_off = (long)m * (long)H;
    const long hi_off  = (long)slice_M * (long)(H >> 1);
    const long sc_off  = hi_off + (long)slice_M * (long)(H >> 2);
    global const uint*   lo_v   = (global const uint*)(my_slot + (long)m * (long)(H >> 1));
    global const ushort* hi_v   = ((global const ushort*)(my_slot + hi_off)) + (long)m * (long)(H >> 3);
    global const half*   sc_row = ((global const half*)(my_slot + sc_off)) + (long)m * (long)n_grp64;
    global const uint4*  sv     = (global const uint4*)(sub_out + row_off);

    local float  sg_red[4][16];
    local float  sg_res[4];
    local ushort slm_h[16][128];
    uint4 loc[4];
    float sum2_s = 0.0f;

    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int idx  = (b << 4) + lane;
            const float sc = (float)sc_row[(b << 1) + (lane >> 3)];
            const uint lo  = lo_v[idx];
            const uint hi  = (uint)hi_v[idx];
            const float8 a = mg_unpack_bf16_8(sv[idx]);
            const float8 o = (float8)(
                fma((float)((int)(( lo        & 15u) | (( hi        & 3u) << 4)) - 32), sc, a.s0),
                fma((float)((int)(((lo >>  4) & 15u) | (((hi >>  2) & 3u) << 4)) - 32), sc, a.s1),
                fma((float)((int)(((lo >>  8) & 15u) | (((hi >>  4) & 3u) << 4)) - 32), sc, a.s2),
                fma((float)((int)(((lo >> 12) & 15u) | (((hi >>  6) & 3u) << 4)) - 32), sc, a.s3),
                fma((float)((int)(((lo >> 16) & 15u) | (((hi >>  8) & 3u) << 4)) - 32), sc, a.s4),
                fma((float)((int)(((lo >> 20) & 15u) | (((hi >> 10) & 3u) << 4)) - 32), sc, a.s5),
                fma((float)((int)(((lo >> 24) & 15u) | (((hi >> 12) & 3u) << 4)) - 32), sc, a.s6),
                fma((float)((int)(((lo >> 28) & 15u) | (((hi >> 14) & 3u) << 4)) - 32), sc, a.s7)
            );
            const uint4 sp = mg_pack_bf16_8(o);
            loc[bi] = sp;
            const float8 fv = mg_unpack_bf16_8(sp);
            sum2_s = fma(fv.s0, fv.s0, fma(fv.s1, fv.s1, fma(fv.s2, fv.s2, fma(fv.s3, fv.s3, sum2_s))));
            sum2_s = fma(fv.s4, fv.s4, fma(fv.s5, fv.s5, fma(fv.s6, fv.s6, fma(fv.s7, fv.s7, sum2_s))));
        }
    }
    float sgs = sub_group_reduce_add(sum2_s);
    if (lane == 0) sg_red[0][sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[0][lane]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + post_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_post = sg_res[0];

    global uint4*       rv  = (global uint4*)(residual + row_off);
    global const uint4* pwv = (global const uint4*)post_w;
    global const uint4* prw = (global const uint4*)pre_w;
    float sum2_r = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int idx    = (b << 4) + lane;
            const float8 u   = mg_unpack_bf16_8(loc[bi]);
            const float8 pw  = mg_unpack_bf16_8(pwv[idx]);
            const float8 rv0 = mg_unpack_bf16_8(rv[idx]);
            const float8 r = (float8)(
                mg_bfr(rv0.s0 + mg_bfr(u.s0 * inv_post * (1.0f + pw.s0))),
                mg_bfr(rv0.s1 + mg_bfr(u.s1 * inv_post * (1.0f + pw.s1))),
                mg_bfr(rv0.s2 + mg_bfr(u.s2 * inv_post * (1.0f + pw.s2))),
                mg_bfr(rv0.s3 + mg_bfr(u.s3 * inv_post * (1.0f + pw.s3))),
                mg_bfr(rv0.s4 + mg_bfr(u.s4 * inv_post * (1.0f + pw.s4))),
                mg_bfr(rv0.s5 + mg_bfr(u.s5 * inv_post * (1.0f + pw.s5))),
                mg_bfr(rv0.s6 + mg_bfr(u.s6 * inv_post * (1.0f + pw.s6))),
                mg_bfr(rv0.s7 + mg_bfr(u.s7 * inv_post * (1.0f + pw.s7)))
            );
            const uint4 rp = mg_pack_bf16_8(r);
            rv[idx] = rp;
            loc[bi] = rp;
            sum2_r = fma(r.s0, r.s0, fma(r.s1, r.s1, fma(r.s2, r.s2, fma(r.s3, r.s3, sum2_r))));
            sum2_r = fma(r.s4, r.s4, fma(r.s5, r.s5, fma(r.s6, r.s6, fma(r.s7, r.s7, sum2_r))));
        }
    }
    sgs = sub_group_reduce_add(sum2_r);
    if (lane == 0) sg_red[0][sg] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(sg_red[0][lane]);
        if (lane == 0) sg_res[0] = rsqrt(tot / (float)H + pre_eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_pre = sg_res[0];

    global const half8* sh0v = (global const half8*)Suh0;
    global const half8* sh1v = (global const half8*)Suh1;
    global const half8* sh2v = (global const half8*)Suh2;
    global const half8* sh3v = (global const half8*)Suh3;
    float ssq0 = 0.0f, ssq1 = 0.0f, ssq2 = 0.0f, ssq3 = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int idx = (b << 4) + lane;
            const uint4 hp = mg_pack_bf16_8(mg_unpack_bf16_8(loc[bi]) * inv_pre * ((float8)(1.0f) + mg_unpack_bf16_8(prw[idx])));
            loc[bi] = hp;
            const float8 hf = mg_unpack_bf16_8(hp);
            const float8 x0 = hf * convert_float8(sh0v[idx]);
            const float8 x1 = hf * convert_float8(sh1v[idx]);
            const float8 x2 = hf * convert_float8(sh2v[idx]);
            const float8 x3 = hf * convert_float8(sh3v[idx]);
            ssq0 = fma(x0.s0, x0.s0, fma(x0.s1, x0.s1, fma(x0.s2, x0.s2, fma(x0.s3, x0.s3, ssq0))));
            ssq0 = fma(x0.s4, x0.s4, fma(x0.s5, x0.s5, fma(x0.s6, x0.s6, fma(x0.s7, x0.s7, ssq0))));
            ssq1 = fma(x1.s0, x1.s0, fma(x1.s1, x1.s1, fma(x1.s2, x1.s2, fma(x1.s3, x1.s3, ssq1))));
            ssq1 = fma(x1.s4, x1.s4, fma(x1.s5, x1.s5, fma(x1.s6, x1.s6, fma(x1.s7, x1.s7, ssq1))));
            ssq2 = fma(x2.s0, x2.s0, fma(x2.s1, x2.s1, fma(x2.s2, x2.s2, fma(x2.s3, x2.s3, ssq2))));
            ssq2 = fma(x2.s4, x2.s4, fma(x2.s5, x2.s5, fma(x2.s6, x2.s6, fma(x2.s7, x2.s7, ssq2))));
            ssq3 = fma(x3.s0, x3.s0, fma(x3.s1, x3.s1, fma(x3.s2, x3.s2, fma(x3.s3, x3.s3, ssq3))));
            ssq3 = fma(x3.s4, x3.s4, fma(x3.s5, x3.s5, fma(x3.s6, x3.s6, fma(x3.s7, x3.s7, ssq3))));
        }
    }
    ssq0 = sub_group_reduce_add(ssq0); ssq1 = sub_group_reduce_add(ssq1);
    ssq2 = sub_group_reduce_add(ssq2); ssq3 = sub_group_reduce_add(ssq3);
    if (lane == 0) { sg_red[0][sg] = ssq0; sg_red[1][sg] = ssq1; sg_red[2][sg] = ssq2; sg_red[3][sg] = ssq3; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 4) {
        const float t = sub_group_reduce_add(sg_red[sg][lane]);
        if (lane == 0) {
            const float r = sqrt(t / (float)H);
            sg_res[sg] = (r > 1e-12f) ? (3.2f * r * (1.0f / 7.0f)) : 0.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sc0 = sg_res[0], is0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
    const float sc1 = sg_res[1], is1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
    const float sc2 = sg_res[2], is2 = (sc2 > 0.0f) ? (1.0f / sc2) : 0.0f;
    const float sc3 = sg_res[3], is3 = (sc3 > 0.0f) ? (1.0f / sc3) : 0.0f;

    global uchar* ar0 = A0_i4 + (long)m * (H >> 1);
    global uchar* ar1 = A1_i4 + (long)m * (H >> 1);
    global uchar* ar2 = A2_i4 + (long)m * (H >> 1);
    global uchar* ar3 = A3_i4 + (long)m * (H >> 1);
    int qsum0 = 0, qsum1 = 0, qsum2 = 0, qsum3 = 0;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int b = sg + bi * 16;
        if (b < n_blk) {
            const int k0 = b << 7;
            ((local uint4*)slm_h[sg])[lane] = loc[bi];
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            float hb[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) hb[j] = mg_bf2f(slm_h[sg][j * 16 + lane]);
            #define MG_TP_QUAD_PROJ(SUH, IS, AR, QS) { \
                const ushort8 _s = intel_sub_group_block_read_us8((global const ushort*)((SUH) + k0)); \
                float _v[8]; \
                _Pragma("unroll") \
                for (int _j = 0; _j < 8; ++_j) _v[_j] = hb[_j] * (float)as_half(_s[_j]); \
                mg_exl3_fwht128_sg16(_v, lane); \
                int _q[8]; \
                _Pragma("unroll") \
                for (int _j = 0; _j < 8; ++_j) { _q[_j] = clamp((int)rint(_v[_j] * (IS)), -7, 7); (QS) += _q[_j]; } \
                mg_exl3_store_i4_blk128((AR) + (long)b * 64, _q, lane); \
            }
            MG_TP_QUAD_PROJ(Suh0, is0, ar0, qsum0)
            MG_TP_QUAD_PROJ(Suh1, is1, ar1, qsum1)
            MG_TP_QUAD_PROJ(Suh2, is2, ar2, qsum2)
            MG_TP_QUAD_PROJ(Suh3, is3, ar3, qsum3)
            #undef MG_TP_QUAD_PROJ
        }
    }
    const int sgt0 = sub_group_reduce_add(qsum0);
    const int sgt1 = sub_group_reduce_add(qsum1);
    const int sgt2 = sub_group_reduce_add(qsum2);
    const int sgt3 = sub_group_reduce_add(qsum3);
    if (lane == 0) { sg_red[0][sg] = (float)sgt0; sg_red[1][sg] = (float)sgt1; sg_red[2][sg] = (float)sgt2; sg_red[3][sg] = (float)sgt3; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t0 = sub_group_reduce_add(sg_red[0][lane]);
        const float t1 = sub_group_reduce_add(sg_red[1][lane]);
        const float t2 = sub_group_reduce_add(sg_red[2][lane]);
        const float t3 = sub_group_reduce_add(sg_red[3][lane]);
        if (lane == 0) {
            Sx0[m] = sc0; Xhat0[m] = sc0 * t0;
            Sx1[m] = sc1; Xhat1[m] = sc1 * t1;
            Sx2[m] = sc2; Xhat2[m] = sc2 * t2;
            Sx3[m] = sc3; Xhat3[m] = sc3 * t3;
        }
    }
}
#endif // MG_DECODE128_ONLY

#ifndef MG_DECODE128_ONLY

// Unpack 8 unsigned 4-bit nibbles -> 4 packed BF16 pairs for BF16 DPAS B-operand: w = fma(q, sc, bias).
inline uint4 mg_q4_u32_to_bf16x8(uint u, float sc, float bias) {
    const uint p0 = (uint)mg_f2bf(fma((float)( u        & 15u), sc, bias))
                  | ((uint)mg_f2bf(fma((float)((u >>  4) & 15u), sc, bias)) << 16);
    const uint p1 = (uint)mg_f2bf(fma((float)((u >>  8) & 15u), sc, bias))
                  | ((uint)mg_f2bf(fma((float)((u >> 12) & 15u), sc, bias)) << 16);
    const uint p2 = (uint)mg_f2bf(fma((float)((u >> 16) & 15u), sc, bias))
                  | ((uint)mg_f2bf(fma((float)((u >> 20) & 15u), sc, bias)) << 16);
    const uint p3 = (uint)mg_f2bf(fma((float)((u >> 24) & 15u), sc, bias))
                  | ((uint)mg_f2bf(fma((float)((u >> 28) & 15u), sc, bias)) << 16);
    return (uint4)(p0, p1, p2, p3);
}

// 23. Xe2 XMX BF16 DPAS fractional_q4 (gs=256) GEMM -> BF16 (32M x 64N/WG, 4 SGs, transposed Wsc_T/Woff_T [G, N]).
// Grid: (ceil(N / 64), ceil(M / 32), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_gemm_xmx_bf16(
    const global ushort* restrict A,
    const global uchar*  restrict Wp,
    const global half*   restrict Wsc_T,
    const global half*   restrict Woff_T,
    global ushort*       restrict C,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int m0   = (int)get_group_id(1) * 32;
    if (m0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const int K2   = K >> 1;
    const int a_pitch = K * 2;
    const global uchar* wrow = Wp + (size_t)wcol * (size_t)K2;

    const bool has_m1 = (m0 + 8  < M);
    const bool has_m2 = (m0 + 16 < M);
    const bool has_m3 = (m0 + 24 < M);

    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0;

    for (int g = 0; g < G; ++g) {
        const size_t gn  = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc   = (float)Wsc_T[gn];
        const float bias = (float)Woff_T[gn] * sc;
        for (int s = 0; s < 8; ++s) {
            const int k0 = (g << 8) + (s << 5);
            const mg_ushort64 xb = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A, a_pitch - 1, M - 1, a_pitch - 1, (int2)(k0, m0));
            const uint4 wq = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
            {
                const int8 b0 = as_int8((uint8)(mg_q4_u32_to_bf16x8(wq.x, sc, bias),
                                                mg_q4_u32_to_bf16x8(wq.y, sc, bias)));
                c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 0), b0, c0);
                if (has_m1) c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 1), b0, c1);
                if (has_m2) c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 2), b0, c2);
                if (has_m3) c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 3), b0, c3);
            }
            {
                const int8 b1 = as_int8((uint8)(mg_q4_u32_to_bf16x8(wq.z, sc, bias),
                                                mg_q4_u32_to_bf16x8(wq.w, sc, bias)));
                c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 4), b1, c0);
                if (has_m1) c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 5), b1, c1);
                if (has_m2) c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 6), b1, c2);
                if (has_m3) c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 7), b1, c3);
            }
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r < M)      C[(size_t)(m0 + r)      * (size_t)N + (size_t)col] = mg_f2bf(c0[r]);
            if (m0 + 8 + r < M)  C[(size_t)(m0 + 8 + r)  * (size_t)N + (size_t)col] = mg_f2bf(c1[r]);
            if (m0 + 16 + r < M) C[(size_t)(m0 + 16 + r) * (size_t)N + (size_t)col] = mg_f2bf(c2[r]);
            if (m0 + 24 + r < M) C[(size_t)(m0 + 24 + r) * (size_t)N + (size_t)col] = mg_f2bf(c3[r]);
        }
    }
}

// 24. Xe2 XMX BF16 DPAS fractional_q4 (gs=256) LM-Head GEMM -> FP32 + softcap (transposed Wsc_T/Woff_T [G, N]).
// Grid: (ceil(N / 64), ceil(M / 32), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_q4_gemm_xmx_f32(
    const global ushort* restrict A,
    const global uchar*  restrict Wp,
    const global half*   restrict Wsc_T,
    const global half*   restrict Woff_T,
    global float*        restrict C,
    const int M, const int K, const int N,
    const float out_mult, const float softcap
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int m0   = (int)get_group_id(1) * 32;
    if (m0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int G    = K >> 8;
    const int K2   = K >> 1;
    const int a_pitch = K * 2;
    const global uchar* wrow = Wp + (size_t)wcol * (size_t)K2;

    const bool has_m1 = (m0 + 8  < M);
    const bool has_m2 = (m0 + 16 < M);
    const bool has_m3 = (m0 + 24 < M);

    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0;

    for (int g = 0; g < G; ++g) {
        const size_t gn  = (size_t)g * (size_t)N + (size_t)wcol;
        const float sc   = (float)Wsc_T[gn];
        const float bias = (float)Woff_T[gn] * sc;
        for (int s = 0; s < 8; ++s) {
            const int k0 = (g << 8) + (s << 5);
            const mg_ushort64 xb = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A, a_pitch - 1, M - 1, a_pitch - 1, (int2)(k0, m0));
            const uint4 wq = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
            {
                const int8 b0 = as_int8((uint8)(mg_q4_u32_to_bf16x8(wq.x, sc, bias),
                                                mg_q4_u32_to_bf16x8(wq.y, sc, bias)));
                c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 0), b0, c0);
                if (has_m1) c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 1), b0, c1);
                if (has_m2) c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 2), b0, c2);
                if (has_m3) c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 3), b0, c3);
            }
            {
                const int8 b1 = as_int8((uint8)(mg_q4_u32_to_bf16x8(wq.z, sc, bias),
                                                mg_q4_u32_to_bf16x8(wq.w, sc, bias)));
                c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 4), b1, c0);
                if (has_m1) c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 5), b1, c1);
                if (has_m2) c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 6), b1, c2);
                if (has_m3) c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 7), b1, c3);
            }
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r < M)      C[(size_t)(m0 + r)      * (size_t)N + (size_t)col] = mg_softcap(c0[r], out_mult, softcap);
            if (m0 + 8 + r < M)  C[(size_t)(m0 + 8 + r)  * (size_t)N + (size_t)col] = mg_softcap(c1[r], out_mult, softcap);
            if (m0 + 16 + r < M) C[(size_t)(m0 + 16 + r) * (size_t)N + (size_t)col] = mg_softcap(c2[r], out_mult, softcap);
            if (m0 + 24 + r < M) C[(size_t)(m0 + 24 + r) * (size_t)N + (size_t)col] = mg_softcap(c3[r], out_mult, softcap);
        }
    }
}

// 26. Native ModelOpt W4A16_NVFP4 (gs=16) Xe2 XMX BF16 DPAS GEMM -> BF16.
// Grid: (ceil(N / 64), ceil(M / 32), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_nvfp4_gemm_xmx_bf16(
    const global ushort* restrict A,
    const global uchar*  restrict Wp,
    const global uchar*  restrict Wsc_e4m3,
    const float Wsc2,
    global ushort*       restrict C,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int m0   = (int)get_group_id(1) * 32;
    if (m0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int K2   = K >> 1;
    const int K16  = K >> 4;
    const int a_pitch = K * 2;
    const float sc2_16k = Wsc2 * 16384.0f;
    const global uchar* wrow = Wp       + (size_t)wcol * (size_t)K2;
    const global uchar* srow = Wsc_e4m3 + (size_t)wcol * (size_t)K16;

    const bool has_m1 = (m0 + 8  < M);
    const bool has_m2 = (m0 + 16 < M);
    const bool has_m3 = (m0 + 24 < M);

    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0;

    for (int k0 = 0; k0 < K; k0 += 32) {
        const mg_ushort64 xb = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
            (long)A, a_pitch - 1, M - 1, a_pitch - 1, (int2)(k0, m0));
        const uint4 wq = *(const global uint4*)(wrow + ((size_t)k0 >> 1));
        const int blk0 = k0 >> 4;
        {
            const float s0 = mg_e4m3_to_f((uint)srow[blk0]) * sc2_16k;
            const int8 b0 = as_int8((uint8)(mg_nvfp4_u32_to_bf16x8(wq.x, s0),
                                            mg_nvfp4_u32_to_bf16x8(wq.y, s0)));
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 0), b0, c0);
            if (has_m1) c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 1), b0, c1);
            if (has_m2) c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 2), b0, c2);
            if (has_m3) c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 3), b0, c3);
        }
        {
            const float s1 = mg_e4m3_to_f((uint)srow[blk0 + 1]) * sc2_16k;
            const int8 b1 = as_int8((uint8)(mg_nvfp4_u32_to_bf16x8(wq.z, s1),
                                            mg_nvfp4_u32_to_bf16x8(wq.w, s1)));
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 4), b1, c0);
            if (has_m1) c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 5), b1, c1);
            if (has_m2) c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 6), b1, c2);
            if (has_m3) c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 7), b1, c3);
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r < M)      C[(size_t)(m0 + r)      * (size_t)N + (size_t)col] = mg_f2bf(c0[r]);
            if (m0 + 8 + r < M)  C[(size_t)(m0 + 8 + r)  * (size_t)N + (size_t)col] = mg_f2bf(c1[r]);
            if (m0 + 16 + r < M) C[(size_t)(m0 + 16 + r) * (size_t)N + (size_t)col] = mg_f2bf(c2[r]);
            if (m0 + 24 + r < M) C[(size_t)(m0 + 24 + r) * (size_t)N + (size_t)col] = mg_f2bf(c3[r]);
        }
    }
}

// 27. Standard BF16 Xe2 XMX DPAS GEMM: C[M, N] = A[M, K] @ B[N, K]^T (K % 32 == 0).
// Grid: (ceil(N / 64), ceil(M / 32), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_bf16_gemm_xmx_bf16(
    const global ushort* restrict A,
    const global ushort* restrict B,
    global ushort*       restrict C,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int m0   = (int)get_group_id(1) * 32;
    if (m0 >= M || n0 >= N) return;

    const int col  = n0 + lane;
    const int wcol = min(col, N - 1);
    const int a_pitch = K * 2;
    const global ushort* brow = B + (size_t)wcol * (size_t)K;

    const bool has_m1 = (m0 + 8  < M);
    const bool has_m2 = (m0 + 16 < M);
    const bool has_m3 = (m0 + 24 < M);

    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0;

    for (int k0 = 0; k0 < K; k0 += 32) {
        const mg_ushort64 xb = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
            (long)A, a_pitch - 1, M - 1, a_pitch - 1, (int2)(k0, m0));
        const global uint4* bp = (const global uint4*)(brow + k0);
        const int8 b0 = as_int8((uint8)(bp[0], bp[1]));
        const int8 b1 = as_int8((uint8)(bp[2], bp[3]));
        c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 0), b0, c0);
        c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 4), b1, c0);
        if (has_m1) {
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 1), b0, c1);
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 5), b1, c1);
        }
        if (has_m2) {
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 2), b0, c2);
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 6), b1, c2);
        }
        if (has_m3) {
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 3), b0, c3);
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(xb, 7), b1, c3);
        }
    }

    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r < M)      C[(size_t)(m0 + r)      * (size_t)N + (size_t)col] = mg_f2bf(c0[r]);
            if (m0 + 8 + r < M)  C[(size_t)(m0 + 8 + r)  * (size_t)N + (size_t)col] = mg_f2bf(c1[r]);
            if (m0 + 16 + r < M) C[(size_t)(m0 + 16 + r) * (size_t)N + (size_t)col] = mg_f2bf(c2[r]);
            if (m0 + 24 + r < M) C[(size_t)(m0 + 24 + r) * (size_t)N + (size_t)col] = mg_f2bf(c3[r]);
        }
    }
}

// 27b. Same product for many rows: one 256 x 128 tile per work-group (8 x 4 sub-groups of 32 x 32), so a weight tile is
//      read from L2 once per 256 rows instead of once per 32. Every operand arrives by 2D block messages in DPAS layout.
//      A, B, C must be 64-byte aligned, K % 32 == 0, N % 32 == 0. Bytes of a row do not depend on M.
// Grid: (ceil(N / 128), ceil(M / 256), 1), Local: (512, 1, 1)
__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_bf16_gemm_xmx_wide_bf16(
    const global ushort* restrict A,
    const global ushort* restrict B,
    global ushort*       restrict C,
    const int M, const int K, const int N
) {
    const int sg = (int)get_sub_group_id();
    const int m0 = (int)get_group_id(1) * 256 + (sg >> 2) * 32;
    const int n0 = (int)get_group_id(0) * 128 + (sg & 3) * 32;
    if (m0 >= M || n0 >= N) return;
    const int pitch = K * 2;

    float8 c0 = (float8)(0.0f), c1 = c0, c2 = c0, c3 = c0, d0 = c0, d1 = c0, d2 = c0, d3 = c0;
    for (int k0 = 0; k0 < K; k0 += 32) {
        const mg_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
            (long)A, pitch - 1, M - 1, pitch - 1, (int2)(k0, m0));
        uint t[8];
        #define MGW_STEP(ACC, H, DN) { \
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)B, pitch, N, pitch, (int2)((k0 >> 1) + 8 * (H), n0 + (DN)), t); \
            const int8 _b = as_int8(vload8(0, t)); \
            ACC##0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 0 + 4 * (H)), _b, ACC##0); \
            ACC##1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 1 + 4 * (H)), _b, ACC##1); \
            ACC##2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 2 + 4 * (H)), _b, ACC##2); \
            ACC##3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 3 + 4 * (H)), _b, ACC##3); }
        MGW_STEP(c, 0, 0)
        MGW_STEP(c, 1, 0)
        MGW_STEP(d, 0, 16)
        MGW_STEP(d, 1, 16)
        #undef MGW_STEP
    }
    // Rows and columns outside C are dropped by the 2D write.
    #define MGW_STORE(V, DM, DN) { ushort _o[8]; vstore8(intel_convert_bfloat168_as_ushort8(V), 0, _o); \
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C, N * 2, M, N * 2, (int2)(n0 + (DN), m0 + (DM)), _o); }
    MGW_STORE(c0, 0, 0)  MGW_STORE(c1, 8, 0)  MGW_STORE(c2, 16, 0)  MGW_STORE(c3, 24, 0)
    MGW_STORE(d0, 0, 16) MGW_STORE(d1, 8, 16) MGW_STORE(d2, 16, 16) MGW_STORE(d3, 24, 16)
    #undef MGW_STORE
}

// V8x. XMX form of mg_vis_attn_bf16 (256-GRF module): one sub-group owns 16 query rows of one head and walks the 16-token
//      tiles of its segment. Each tile is read once, by 2D block messages that deliver the DPAS layout, and serves both
//      8-row halves. No SLM and no barrier: neighbouring sub-groups hit the same tiles in L1.
//      p is applied in BF16 and l sums the same rounded p, so the weights of a row add up to one.
// Grid: (ceil(N_p / 128), H, 1), Local: (128, 1, 1)
#define MGV_READ_K(N) intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)K, pitch, N_p, pitch, (int2)(h * 48 + 8 * (N), t0), t)
#define MGV_READ_V(N) intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)V, pitch, N_p, pitch, (int2)(h * 96 + 16 * (N), t0), t)
#define MGV_READ_Q(DST, R0, N) { ushort _q[8]; \
    intel_sub_group_2d_block_read_16b_8r16x1c((global void*)Q, pitch, N_p, pitch, (int2)(h * 96 + 16 * (N), (R0)), _q); \
    DST = (short8)((short)_q[0], (short)_q[1], (short)_q[2], (short)_q[3], (short)_q[4], (short)_q[5], (short)_q[6], (short)_q[7]); }
#define MGV_TILE (int8)((int)t[0], (int)t[1], (int)t[2], (int)t[3], (int)t[4], (int)t[5], (int)t[6], (int)t[7])

// Raises the running maximum of 8 rows to cover the scores of this tile. Returns the factor for the older sums.
inline float8 mgv_raise_max(const float8 sc, float8* m_max) {
    float8 nm;
    #define MGV_NM(R) nm.s##R = fmax((*m_max).s##R, sub_group_reduce_max(sc.s##R));
    MGV_NM(0) MGV_NM(1) MGV_NM(2) MGV_NM(3) MGV_NM(4) MGV_NM(5) MGV_NM(6) MGV_NM(7)
    #undef MGV_NM
    const float8 al = select((float8)(1.0f), native_exp2(*m_max - nm), isgreater(nm, *m_max));
    *m_max = nm;
    return al;
}
inline int mgv_any_above(const float8 sc, const float8 m) {
    const int8 g = isgreater(sc, m);
    const int4 a = g.lo | g.hi;
    const int2 b = a.lo | a.hi;
    return sub_group_ballot((b.x | b.y) != 0).x != 0u;
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_vis_attn_xmx_d96_bf16(
    const global ushort* restrict Q,
    const global ushort* restrict K,
    const global ushort* restrict V,
    const global int*    restrict cu_seqlens,
    global ushort*       restrict O,
    const int n_segs, const int N_p, const int H, const int D, const float scale
) {
    const int lane = (int)get_sub_group_local_id();
    const int q0   = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 16;
    const int h    = (int)get_group_id(1);
    if (q0 >= N_p || h >= H || D != 96) return;
    const int pitch = H * 192;
    const float qk_scale = scale * MG_LOG2E;

    // Segment of the first row; the following rows step forward from there. Lane r holds the bounds of row q0 + r.
    int lo = 0, hi = n_segs - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (cu_seqlens[mid] <= q0) lo = mid;
        else hi = mid - 1;
    }
    const int row = min(q0 + lane, N_p - 1);
    while (cu_seqlens[lo + 1] <= row) ++lo;
    const int r_lo = cu_seqlens[lo], r_hi = cu_seqlens[lo + 1];
    const int all_lo = sub_group_reduce_max(r_lo), all_hi = sub_group_reduce_min(r_hi);
    const int any_lo = sub_group_reduce_min(r_lo), any_hi = sub_group_reduce_max(r_hi);

    short8 qa0, qa1, qa2, qa3, qa4, qa5, qb0, qb1, qb2, qb3, qb4, qb5;
    MGV_READ_Q(qa0, q0, 0) MGV_READ_Q(qa1, q0, 1) MGV_READ_Q(qa2, q0, 2) MGV_READ_Q(qa3, q0, 3) MGV_READ_Q(qa4, q0, 4) MGV_READ_Q(qa5, q0, 5)
    MGV_READ_Q(qb0, q0 + 8, 0) MGV_READ_Q(qb1, q0 + 8, 1) MGV_READ_Q(qb2, q0 + 8, 2) MGV_READ_Q(qb3, q0 + 8, 3) MGV_READ_Q(qb4, q0 + 8, 4) MGV_READ_Q(qb5, q0 + 8, 5)

    float8 oa0 = (float8)(0.0f), oa1 = oa0, oa2 = oa0, oa3 = oa0, oa4 = oa0, oa5 = oa0;
    float8 ob0 = oa0, ob1 = oa0, ob2 = oa0, ob3 = oa0, ob4 = oa0, ob5 = oa0;
    float8 la = oa0, lb = oa0, ma = (float8)(-1e29f), mb = ma;

    for (int t0 = any_lo & ~15; t0 < any_hi; t0 += 16) {
        uint t[8];
        float8 sa = (float8)(0.0f), sb = (float8)(0.0f);
        #define MGV_QK(N) { MGV_READ_K(N); const int8 _t = MGV_TILE; \
            sa = intel_sub_group_bf16_bf16_matrix_mad_k16(qa##N, _t, sa); \
            sb = intel_sub_group_bf16_bf16_matrix_mad_k16(qb##N, _t, sb); }
        MGV_QK(0) MGV_QK(1) MGV_QK(2) MGV_QK(3) MGV_QK(4) MGV_QK(5)
        #undef MGV_QK
        sa *= qk_scale;
        sb *= qk_scale;
        if (t0 < all_lo || t0 + 16 > all_hi) {
            const int tok = t0 + lane;
            #define MGV_MASK(S, R, L) if (tok < sub_group_broadcast(r_lo, L) || tok >= sub_group_broadcast(r_hi, L)) S.s##R = -1e30f;
            MGV_MASK(sa, 0, 0) MGV_MASK(sa, 1, 1) MGV_MASK(sa, 2,  2) MGV_MASK(sa, 3,  3) MGV_MASK(sa, 4,  4) MGV_MASK(sa, 5,  5) MGV_MASK(sa, 6,  6) MGV_MASK(sa, 7,  7)
            MGV_MASK(sb, 0, 8) MGV_MASK(sb, 1, 9) MGV_MASK(sb, 2, 10) MGV_MASK(sb, 3, 11) MGV_MASK(sb, 4, 12) MGV_MASK(sb, 5, 13) MGV_MASK(sb, 6, 14) MGV_MASK(sb, 7, 15)
            #undef MGV_MASK
        }
        if (mgv_any_above(sa, ma)) {
            const float8 al = mgv_raise_max(sa, &ma);
            oa0 *= al; oa1 *= al; oa2 *= al; oa3 *= al; oa4 *= al; oa5 *= al; la *= al;
        }
        if (mgv_any_above(sb, mb)) {
            const float8 al = mgv_raise_max(sb, &mb);
            ob0 *= al; ob1 *= al; ob2 *= al; ob3 *= al; ob4 *= al; ob5 *= al; lb *= al;
        }
        const ushort8 pa = intel_convert_bfloat168_as_ushort8(native_exp2(sa - ma));
        const ushort8 pb = intel_convert_bfloat168_as_ushort8(native_exp2(sb - mb));
        la += as_float8(convert_uint8(pa) << 16);
        lb += as_float8(convert_uint8(pb) << 16);
        #define MGV_PV(N) { MGV_READ_V(N); const int8 _t = MGV_TILE; \
            oa##N = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(pa), _t, oa##N); \
            ob##N = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(pb), _t, ob##N); }
        MGV_PV(0) MGV_PV(1) MGV_PV(2) MGV_PV(3) MGV_PV(4) MGV_PV(5)
        #undef MGV_PV
    }

    #define MGV_OUT(X, R) mg_f2bf((X).s##R * _i)
    #define MGV_STORE(P, L, R, R0) if (q0 + (R0) + (R) < N_p) { \
        const float _l = sub_group_reduce_add(L.s##R); \
        const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; \
        global ushort* _o = O + ((size_t)(q0 + (R0) + (R)) * (size_t)H + (size_t)h) * 96ULL + (size_t)lane; \
        _o[ 0] = MGV_OUT(P##0, R); _o[16] = MGV_OUT(P##1, R); _o[32] = MGV_OUT(P##2, R); \
        _o[48] = MGV_OUT(P##3, R); _o[64] = MGV_OUT(P##4, R); _o[80] = MGV_OUT(P##5, R); }
    MGV_STORE(oa, la, 0, 0) MGV_STORE(oa, la, 1, 0) MGV_STORE(oa, la, 2, 0) MGV_STORE(oa, la, 3, 0)
    MGV_STORE(oa, la, 4, 0) MGV_STORE(oa, la, 5, 0) MGV_STORE(oa, la, 6, 0) MGV_STORE(oa, la, 7, 0)
    MGV_STORE(ob, lb, 0, 8) MGV_STORE(ob, lb, 1, 8) MGV_STORE(ob, lb, 2, 8) MGV_STORE(ob, lb, 3, 8)
    MGV_STORE(ob, lb, 4, 8) MGV_STORE(ob, lb, 5, 8) MGV_STORE(ob, lb, 6, 8) MGV_STORE(ob, lb, 7, 8)
    #undef MGV_STORE
    #undef MGV_OUT
}

// 28. Xe2 XMX DPAS Causal GQA Prefill (D=128, up to 16:1 GQA = all 16 SGs active!, BF16 KV, SWA + Global + Ring).
//     Double-buffered 16 KiB SLM (1 barrier/tile), split-BF16 P=hi+lo for ~2^-17 PV precision, reverse WG scheduling.
// Grid: (ceil(M / 8), H_kv, 1), Local: (256, 1, 1)
#define MGX_KT 1024
#define MGX_VT 1024

// KV tile loads: one 2D message per sub-group fetches 16 tokens x 16 dims. Sub-groups 8..15 read K transposed (dword
// columns = VNNI rows), 0..7 read V VNNI-packed. y = cache row of the tile's first token, rows = readable cache rows;
// rows past the surface read as 0. A tile that wraps at the ring end takes its second part from a read at y - ring_cap.
inline uint8 mgx_read_k16(const global ushort* c, const int pitch, const int rows, const int x, const int y) {
    uint d[8];
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)c, pitch, rows, pitch, (int2)(x >> 1, y), d);
    return vload8(0, d);
}
inline uint8 mgx_read_v16(const global ushort* c, const int pitch, const int rows, const int x, const int y) {
    uint d[8];
    intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)c, pitch, rows, pitch, (int2)(x, y), d);
    return vload8(0, d);
}
#define MGX_LOAD_TILE(FN, R, C, SL) { \
    const int _y = sub_group_broadcast((SL), 0); \
    if (_y >= 0) { \
        R = FN(C, kv_pitch, kv_rows, kv_x, _y); \
        if (ring_cap > 0 && _y + 16 > ring_cap) R |= FN(C, kv_pitch, kv_rows, kv_x, _y - ring_cap); \
    } \
}
#define MGX_LOAD_K(SL) if (sg >= 8) MGX_LOAD_TILE(mgx_read_k16, kr, K_cache, SL)
#define MGX_LOAD_V(SL) if (sg <  8) MGX_LOAD_TILE(mgx_read_v16, vr, V_cache, SL)
#define MGX_STORE_K(B) if (sg >= 8) intel_sub_group_block_write8(k_slm + (B) * MGX_KT + (sg & 7) * 128, kr);
#define MGX_STORE_V(B) if (sg <  8) intel_sub_group_block_write8(v_slm + (B) * MGX_VT + (sg & 7) * 128, vr);

inline int mgx_tile_slot(const int J, const int lane, const int k_start, const int k_end, const int ring_cap) {
    const int k_pos = k_start + J * 16 + lane;
    if (k_pos >= k_end) return -1;
    return (ring_cap > 0) ? (k_pos % ring_cap) : k_pos;
}

inline uint mgx_tile_mask(const int J, const int lane, const int k_start, const int k_end,
                          const int pos_first, const int q_cnt, const int swa_window) {
    const int t0 = k_start + J * 16;
    const int k_pos = t0 + lane;
    if (k_pos >= k_end) return 0u;
    const int pos_last = pos_first + q_cnt - 1;
    if (t0 + 15 <= pos_first && (swa_window <= 0 || t0 > pos_last - swa_window)) return 0xFFu;
    uint mask = 0u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int qr = pos_first + r;
        const bool ok = (r < q_cnt) && (k_pos <= qr) && (swa_window <= 0 || k_pos > qr - swa_window);
        mask |= ((uint)ok << r);
    }
    return mask;
}

// Shared body of BF16 causal GQA prefill attention (D=128, SWA + Global + Ring).
//   nsg = 16: 8 query rows/WG (WGS=256); nsg = 32: 16 query rows/WG (WGS=512, even/odd tile ownership, 1 barrier/tile).
__attribute__((always_inline))
void mgx_bf16_prefill_attn(
    const global ushort* restrict Q,
    const global ushort* restrict K_cache,
    const global ushort* restrict V_cache,
    global ushort*       restrict O,
    const int M, const int H_q, const int H_kv,
    const int pos0, const int ring_cap, const int swa_window,
    const float attn_scale, const int wg_q, const int hk, const int nsg,
    local uint* k_slm, local uint* v_slm
) {
    const int wg_rows = nsg >> 1;
    const int m_wg    = wg_q * wg_rows;
    if (m_wg >= M || hk >= H_kv) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int gqa_n = H_q / H_kv;
    const int m0    = m_wg + (sg >> 4) * 8;
    const int q_cnt = clamp(M - m0, 0, 8);
    const int hvalid = ((sg & 15) < gqa_n) && (q_cnt > 0);
    const int hq    = hk * gqa_n + (sg & 15);
    const float qk_scale = attn_scale * MG_LOG2E;

    const int wg_pos_first = pos0 + m_wg;
    const int wg_pos_last  = pos0 + min(M, m_wg + wg_rows) - 1;
    const int k_start      = (swa_window > 0 && (wg_pos_first + 1) > swa_window) ? (wg_pos_first + 1 - swa_window) : 0;
    const int k_end        = wg_pos_last + 1;
    const int n_tiles      = (k_end > k_start) ? ((k_end - k_start + 15) >> 4) : 0;
    const int pos_first    = pos0 + m0;
    const uint inv_rows    = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid && n_tiles > 0) {
        #define MGX_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        MGX_LOAD_Q_ROW(0) MGX_LOAD_Q_ROW(1) MGX_LOAD_Q_ROW(2) MGX_LOAD_Q_ROW(3)
        MGX_LOAD_Q_ROW(4) MGX_LOAD_Q_ROW(5) MGX_LOAD_Q_ROW(6) MGX_LOAD_Q_ROW(7)
        #undef MGX_LOAD_Q_ROW
    }

    const int nb   = nsg >> 4;
    const int x16  = sg & 7;
    const int is_k = (sg >> 3) & 1;
    const int mine = sg >> 4;
    uint8 kr = (uint8)(0u), vr = (uint8)(0u);
    const int kv_pitch = H_kv * 256;
    const int kv_rows  = (ring_cap > 0) ? min(ring_cap, k_end) : k_end;
    const int kv_x     = hk * 128 + x16 * 16;

    #define MGX_OWN_B(J) ((nb == 1) || (((J) & 1) == mine))
    #define MGX_FETCH_B(J) if ((J) < n_tiles && MGX_OWN_B(J)) { \
        const int _sl = mgx_tile_slot((J), lane, k_start, k_end, ring_cap); \
        if (is_k) { MGX_LOAD_TILE(mgx_read_k16, kr, K_cache, _sl); } \
        else      { MGX_LOAD_TILE(mgx_read_v16, vr, V_cache, _sl); } \
    }
    #define MGX_PUT_B(J) if ((J) < n_tiles && MGX_OWN_B(J)) { \
        if (is_k) intel_sub_group_block_write8(k_slm + ((J) & 1) * MGX_KT + x16 * 128, kr); \
        else      intel_sub_group_block_write8(v_slm + ((J) & 1) * MGX_VT + x16 * 128, vr); \
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    MGX_FETCH_B(0) MGX_PUT_B(0)
    MGX_FETCH_B(1)
    for (int i = 0; i < n_tiles; ++i) {
        barrier(CLK_LOCAL_MEM_FENCE);
        MGX_PUT_B(i + 1)
        MGX_FETCH_B(i + 2)
        if (!hvalid) continue;
        const int cur = i & 1;
        const uint am = mgx_tile_mask(i, lane, k_start, k_end, pos_first, q_cnt, swa_window);
        float8 sc = (float8)(0.0f);
        local const uint* kb = k_slm + cur * MGX_KT;
        #define MGX_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
        MGX_QK(0) MGX_QK(1) MGX_QK(2) MGX_QK(3) MGX_QK(4) MGX_QK(5) MGX_QK(6) MGX_QK(7)
        #undef MGX_QK
        sc *= qk_scale;
        if (sub_group_ballot((am | inv_rows) != 0xFFu).x != 0u) {
            #define MGX_MASK_ROW(R) sc.s##R = ((am >> (R)) & 1u) ? sc.s##R : -1e30f;
            MGX_MASK_ROW(0) MGX_MASK_ROW(1) MGX_MASK_ROW(2) MGX_MASK_ROW(3)
            MGX_MASK_ROW(4) MGX_MASK_ROW(5) MGX_MASK_ROW(6) MGX_MASK_ROW(7)
            #undef MGX_MASK_ROW
        }
        const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                        (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
        if (sub_group_ballot(inc != 0).x != 0u) {
            float8 nm;
            nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
            nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
            nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
            nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
            const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
            m_max = nm;
            o0 *= al; o1 *= al; o2 *= al; o3 *= al;
            o4 *= al; o5 *= al; o6 *= al; o7 *= al;
            lp *= al;
        }
        const float8 p = native_exp2(sc - m_max);
        lp += p;
        const ushort8 ph = intel_convert_bfloat168_as_ushort8(p);
        const short8 pb = as_short8(ph);
        const short8 pl = as_short8(intel_convert_bfloat168_as_ushort8(p - as_float8(convert_uint8(ph) << 16)));
        local const uint* vb_ = v_slm + cur * MGX_VT;
        #define MGX_PV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
            o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, _nvb, o##N); \
            o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, _nvb, o##N); }
        MGX_PV(0) MGX_PV(1) MGX_PV(2) MGX_PV(3) MGX_PV(4) MGX_PV(5) MGX_PV(6) MGX_PV(7)
        #undef MGX_PV
    }
    #undef MGX_PUT_B
    #undef MGX_FETCH_B
    #undef MGX_OWN_B

    if (hvalid) {
        #define MGX_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const float _ni = (_nl > 0.0f) ? (1.0f / _nl) : 0.0f; \
            intel_sub_group_block_write_us8(O + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL, (ushort8)( \
                mg_f2bf(o0.s##R * _ni), mg_f2bf(o1.s##R * _ni), mg_f2bf(o2.s##R * _ni), mg_f2bf(o3.s##R * _ni), \
                mg_f2bf(o4.s##R * _ni), mg_f2bf(o5.s##R * _ni), mg_f2bf(o6.s##R * _ni), mg_f2bf(o7.s##R * _ni))); \
        }
        MGX_STORE_ROW(0) MGX_STORE_ROW(1) MGX_STORE_ROW(2) MGX_STORE_ROW(3)
        MGX_STORE_ROW(4) MGX_STORE_ROW(5) MGX_STORE_ROW(6) MGX_STORE_ROW(7)
        #undef MGX_STORE_ROW
    }
}

#define MGX_DEFINE_PREFILL_BF16(KNAME, WGS) \
__attribute__((reqd_work_group_size(WGS, 1, 1))) \
__attribute__((intel_reqd_sub_group_size(MG_SG))) \
kernel void KNAME( \
    const global ushort* restrict Q, \
    const global ushort* restrict K_cache, \
    const global ushort* restrict V_cache, \
    global ushort*       restrict O, \
    const int M, const int H_q, const int H_kv, \
    const int pos0, const int ring_cap, const int swa_window, \
    const float attn_scale \
) { \
    local uint k_slm[2 * MGX_KT] __attribute__((aligned(64))); \
    local uint v_slm[2 * MGX_VT] __attribute__((aligned(64))); \
    mgx_bf16_prefill_attn(Q, K_cache, V_cache, O, M, H_q, H_kv, pos0, ring_cap, swa_window, attn_scale, \
                          (int)get_num_groups(0) - 1 - (int)get_group_id(0), (int)get_group_id(1), (WGS) >> 4, k_slm, v_slm); \
}
MGX_DEFINE_PREFILL_BF16(mg_gqa_prefill_xmx_d128, 256)
MGX_DEFINE_PREFILL_BF16(mg_gqa_prefill_xmx_r16_d128, 512)

// 28b. Fast BC=32 BF16 GQA Prefill (D=128, 16 query rows/WG, WGS=512):
//      All 32 SGs cooperatively load 32 KV tokens/iter (2x16 double-buffered in 32 KiB SLM = 1 barrier per 32 KV tokens),
//      joint 32-token softmax rescale (halves o*=al & reduce_max), and single-BF16 PV DPAS (halves PV DPAS vs split hi+lo).
// Grid: (ceil(M / 16), H_kv, 1), Local: (512, 1, 1)
__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_prefill_xmx_r16_bc32_fast_d128(
    const global ushort* restrict Q,
    const global ushort* restrict K_cache,
    const global ushort* restrict V_cache,
    global ushort*       restrict O,
    const int M, const int H_q, const int H_kv,
    const int pos0, const int ring_cap, const int swa_window,
    const float attn_scale
) {
    local uint k_slm[4 * MGX_KT] __attribute__((aligned(64)));
    local uint v_slm[4 * MGX_VT] __attribute__((aligned(64)));

    const int wg_q  = (int)get_num_groups(0) - 1 - (int)get_group_id(0);
    const int hk    = (int)get_group_id(1);
    const int m_wg  = wg_q * 16;
    if (m_wg >= M || hk >= H_kv) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int gqa_n = H_q / H_kv;
    const int m0    = m_wg + (sg >> 4) * 8;
    const int q_cnt = clamp(M - m0, 0, 8);
    const int hvalid = ((sg & 15) < gqa_n) && (q_cnt > 0);
    const int hq    = hk * gqa_n + (sg & 15);
    const float qk_scale = attn_scale * MG_LOG2E;

    const int wg_pos_first = pos0 + m_wg;
    const int wg_pos_last  = pos0 + min(M, m_wg + 16) - 1;
    const int k_start      = (swa_window > 0 && (wg_pos_first + 1) > swa_window) ? (wg_pos_first + 1 - swa_window) : 0;
    const int k_end        = wg_pos_last + 1;
    const int n_tiles16    = (k_end > k_start) ? ((k_end - k_start + 15) >> 4) : 0;
    const int n_tiles32    = (n_tiles16 + 1) >> 1;
    const int pos_first    = pos0 + m0;
    const uint inv_rows    = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid && n_tiles16 > 0) {
        #define MGXF_LOAD_Q(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        MGXF_LOAD_Q(0) MGXF_LOAD_Q(1) MGXF_LOAD_Q(2) MGXF_LOAD_Q(3)
        MGXF_LOAD_Q(4) MGXF_LOAD_Q(5) MGXF_LOAD_Q(6) MGXF_LOAD_Q(7)
        #undef MGXF_LOAD_Q
    }

    const int x16   = sg & 7;
    const int is_k  = (sg >> 3) & 1;
    const int sub_t = (sg >> 4) & 1;
    uint8 kr = (uint8)(0u), vr = (uint8)(0u);
    const int kv_pitch = H_kv * 256;
    const int kv_rows  = (ring_cap > 0) ? min(ring_cap, k_end) : k_end;
    const int kv_x     = hk * 128 + x16 * 16;

    #define MGXF_FETCH32(T) { \
        const int _J = ((T) << 1) + sub_t; \
        if (_J < n_tiles16) { \
            const int _sl = mgx_tile_slot(_J, lane, k_start, k_end, ring_cap); \
            if (is_k) { MGX_LOAD_TILE(mgx_read_k16, kr, K_cache, _sl); } \
            else      { MGX_LOAD_TILE(mgx_read_v16, vr, V_cache, _sl); } \
        } \
    }
    #define MGXF_PUT32(T) { \
        const int _J = ((T) << 1) + sub_t; \
        if (_J < n_tiles16) { \
            const int _b = (((T) & 1) << 1) + sub_t; \
            if (is_k) intel_sub_group_block_write8(k_slm + _b * MGX_KT + x16 * 128, kr); \
            else      intel_sub_group_block_write8(v_slm + _b * MGX_VT + x16 * 128, vr); \
        } \
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    MGXF_FETCH32(0) MGXF_PUT32(0)
    MGXF_FETCH32(1)
    for (int t = 0; t < n_tiles32; ++t) {
        barrier(CLK_LOCAL_MEM_FENCE);
        MGXF_PUT32(t + 1)
        MGXF_FETCH32(t + 2)
        if (!hvalid) continue;
        const int cur  = (t & 1) << 1;
        const int j0   = t << 1;
        const int j1   = j0 + 1;
        const bool has1 = (j1 < n_tiles16);

        const uint am0 = mgx_tile_mask(j0, lane, k_start, k_end, pos_first, q_cnt, swa_window);
        float8 sc0 = (float8)(0.0f);
        local const uint* kb0 = k_slm + cur * MGX_KT;
        #define MGXF_QK0(N) sc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb0 + 128 * N)), sc0);
        MGXF_QK0(0) MGXF_QK0(1) MGXF_QK0(2) MGXF_QK0(3) MGXF_QK0(4) MGXF_QK0(5) MGXF_QK0(6) MGXF_QK0(7)
        #undef MGXF_QK0
        sc0 *= qk_scale;
        if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
            #define MGXF_MR0(R) sc0.s##R = ((am0 >> (R)) & 1u) ? sc0.s##R : -1e30f;
            MGXF_MR0(0) MGXF_MR0(1) MGXF_MR0(2) MGXF_MR0(3) MGXF_MR0(4) MGXF_MR0(5) MGXF_MR0(6) MGXF_MR0(7)
            #undef MGXF_MR0
        }

        float8 sc1 = (float8)(-1e30f);
        if (has1) {
            const uint am1 = mgx_tile_mask(j1, lane, k_start, k_end, pos_first, q_cnt, swa_window);
            sc1 = (float8)(0.0f);
            local const uint* kb1 = k_slm + (cur + 1) * MGX_KT;
            #define MGXF_QK1(N) sc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb1 + 128 * N)), sc1);
            MGXF_QK1(0) MGXF_QK1(1) MGXF_QK1(2) MGXF_QK1(3) MGXF_QK1(4) MGXF_QK1(5) MGXF_QK1(6) MGXF_QK1(7)
            #undef MGXF_QK1
            sc1 *= qk_scale;
            if (sub_group_ballot((am1 | inv_rows) != 0xFFu).x != 0u) {
                #define MGXF_MR1(R) sc1.s##R = ((am1 >> (R)) & 1u) ? sc1.s##R : -1e30f;
                MGXF_MR1(0) MGXF_MR1(1) MGXF_MR1(2) MGXF_MR1(3) MGXF_MR1(4) MGXF_MR1(5) MGXF_MR1(6) MGXF_MR1(7)
                #undef MGXF_MR1
            }
        }

        const float8 scm = fmax(sc0, sc1);
        const int inc = (scm.s0 > m_max.s0) | (scm.s1 > m_max.s1) | (scm.s2 > m_max.s2) | (scm.s3 > m_max.s3) |
                        (scm.s4 > m_max.s4) | (scm.s5 > m_max.s5) | (scm.s6 > m_max.s6) | (scm.s7 > m_max.s7);
        if (sub_group_ballot(inc != 0).x != 0u) {
            float8 nm;
            nm.s0 = fmax(m_max.s0, sub_group_reduce_max(scm.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(scm.s1));
            nm.s2 = fmax(m_max.s2, sub_group_reduce_max(scm.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(scm.s3));
            nm.s4 = fmax(m_max.s4, sub_group_reduce_max(scm.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(scm.s5));
            nm.s6 = fmax(m_max.s6, sub_group_reduce_max(scm.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(scm.s7));
            const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
            m_max = nm;
            o0 *= al; o1 *= al; o2 *= al; o3 *= al;
            o4 *= al; o5 *= al; o6 *= al; o7 *= al;
            lp *= al;
        }

        {
            const float8 p0 = native_exp2(sc0 - m_max);
            lp += p0;
            const short8 pb0 = as_short8(intel_convert_bfloat168_as_ushort8(p0));
            local const uint* vb0 = v_slm + cur * MGX_VT;
            #define MGXF_PV0(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb0, as_int8(intel_sub_group_block_read8(vb0 + 128 * N)), o##N);
            MGXF_PV0(0) MGXF_PV0(1) MGXF_PV0(2) MGXF_PV0(3) MGXF_PV0(4) MGXF_PV0(5) MGXF_PV0(6) MGXF_PV0(7)
            #undef MGXF_PV0
        }
        if (has1) {
            const float8 p1 = native_exp2(sc1 - m_max);
            lp += p1;
            const short8 pb1 = as_short8(intel_convert_bfloat168_as_ushort8(p1));
            local const uint* vb1 = v_slm + (cur + 1) * MGX_VT;
            #define MGXF_PV1(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb1, as_int8(intel_sub_group_block_read8(vb1 + 128 * N)), o##N);
            MGXF_PV1(0) MGXF_PV1(1) MGXF_PV1(2) MGXF_PV1(3) MGXF_PV1(4) MGXF_PV1(5) MGXF_PV1(6) MGXF_PV1(7)
            #undef MGXF_PV1
        }
    }
    #undef MGXF_PUT32
    #undef MGXF_FETCH32

    if (hvalid) {
        #define MGXF_STORE(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const float _ni = (_nl > 0.0f) ? (1.0f / _nl) : 0.0f; \
            intel_sub_group_block_write_us8(O + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL, (ushort8)( \
                mg_f2bf(o0.s##R * _ni), mg_f2bf(o1.s##R * _ni), mg_f2bf(o2.s##R * _ni), mg_f2bf(o3.s##R * _ni), \
                mg_f2bf(o4.s##R * _ni), mg_f2bf(o5.s##R * _ni), mg_f2bf(o6.s##R * _ni), mg_f2bf(o7.s##R * _ni))); \
        }
        MGXF_STORE(0) MGXF_STORE(1) MGXF_STORE(2) MGXF_STORE(3)
        MGXF_STORE(4) MGXF_STORE(5) MGXF_STORE(6) MGXF_STORE(7)
        #undef MGXF_STORE
    }
}

// 27d. Xe2 XMX DPAS GQA prefill (D=128, BF16 KV, SWA + Global + Ring):
//      64 Q rows x 4 Q heads per WG (32/32 SGs active = 100% XMX util for gqa_n divisible by 4, e.g. Muse gqa_n=12),
//      double-buffered Bc=32 K/V SLM with 4x K/V reuse (256 Q-head-rows/WG vs 192 in r16_bc32_fast),
//      per-row-group causal/SWA tile skip, and fast unmasked interior branch.
// Grid: (ceil(M / 64), H_kv * (gqa_n / 4), 1), Local: (512, 1, 1)
__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_prefill_xmx_r64_h4_bc32_d128(
    const global ushort* restrict Q,
    const global ushort* restrict K_cache,
    const global ushort* restrict V_cache,
    global ushort*       restrict O,
    const int M, const int H_q, const int H_kv,
    const int pos0, const int ring_cap, const int swa_window,
    const float attn_scale
) {
    local uint k_slm[4 * MGX_KT] __attribute__((aligned(64)));
    local uint v_slm[4 * MGX_VT] __attribute__((aligned(64)));

    const int wg_q  = (int)get_num_groups(0) - 1 - (int)get_group_id(0);
    const int hg    = (int)get_group_id(1);
    const int gqa_n = H_q / H_kv;
    const int n_hg  = gqa_n >> 2;
    const int hk    = hg / n_hg;
    const int h_grp = hg - hk * n_hg;
    const int m_wg  = wg_q * 64;
    if (m_wg >= M || hk >= H_kv) return;

    const int sg      = (int)get_sub_group_id();
    const int lane    = (int)get_sub_group_local_id();
    const int row_grp = sg >> 2; // 0..7 -> 64 Q rows
    const int h_sub   = sg & 3;  // 0..3 -> 4 Q heads (32/32 SGs active!)
    const int m0      = m_wg + row_grp * 8;
    const int q_cnt   = clamp(M - m0, 0, 8);
    const int hvalid  = (q_cnt > 0);
    const int hq      = hk * gqa_n + (h_grp << 2) + h_sub;
    const float qk_scale = attn_scale * MG_LOG2E;

    const int wg_pos_first = pos0 + m_wg;
    const int wg_pos_last  = pos0 + min(M, m_wg + 64) - 1;
    const int k_start      = (swa_window > 0 && (wg_pos_first + 1) > swa_window) ? (wg_pos_first + 1 - swa_window) : 0;
    const int k_end        = wg_pos_last + 1;
    const int n_tiles16    = (k_end > k_start) ? ((k_end - k_start + 15) >> 4) : 0;
    const int n_tiles32    = (n_tiles16 + 1) >> 1;
    const int pos_first    = pos0 + m0;
    const int my_k_lo      = (swa_window > 0 && (pos_first + 1) > swa_window) ? (pos_first + 1 - swa_window) : 0;
    const int my_k_hi      = pos_first + q_cnt;
    const int my_unmask_lo = (swa_window > 0) ? (pos_first + 8 - swa_window) : 0;
    const uint inv_rows    = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid && n_tiles16 > 0) {
        #define MGX64_LOAD_Q(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        MGX64_LOAD_Q(0) MGX64_LOAD_Q(1) MGX64_LOAD_Q(2) MGX64_LOAD_Q(3)
        MGX64_LOAD_Q(4) MGX64_LOAD_Q(5) MGX64_LOAD_Q(6) MGX64_LOAD_Q(7)
        #undef MGX64_LOAD_Q
    }

    const int x16   = sg & 7;
    const int is_k  = (sg >> 3) & 1;
    const int sub_t = (sg >> 4) & 1;
    uint8 kr = (uint8)(0u), vr = (uint8)(0u);
    const int kv_pitch = H_kv * 256;
    const int kv_rows  = (ring_cap > 0) ? min(ring_cap, k_end) : k_end;
    const int kv_x     = hk * 128 + x16 * 16;

    #define MGX64_FETCH32(T) { \
        const int _J = ((T) << 1) + sub_t; \
        if (_J < n_tiles16) { \
            const int _sl = mgx_tile_slot(_J, lane, k_start, k_end, ring_cap); \
            if (is_k) { MGX_LOAD_TILE(mgx_read_k16, kr, K_cache, _sl); } \
            else      { MGX_LOAD_TILE(mgx_read_v16, vr, V_cache, _sl); } \
        } \
    }
    #define MGX64_PUT32(T) { \
        const int _J = ((T) << 1) + sub_t; \
        if (_J < n_tiles16) { \
            const int _b = (((T) & 1) << 1) + sub_t; \
            if (is_k) intel_sub_group_block_write8(k_slm + _b * MGX_KT + x16 * 128, kr); \
            else      intel_sub_group_block_write8(v_slm + _b * MGX_VT + x16 * 128, vr); \
        } \
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    MGX64_FETCH32(0) MGX64_PUT32(0)
    MGX64_FETCH32(1)
    for (int t = 0; t < n_tiles32; ++t) {
        barrier(CLK_LOCAL_MEM_FENCE);
        MGX64_PUT32(t + 1)
        MGX64_FETCH32(t + 2)
        if (!hvalid) continue;

        const int j0   = t << 1;
        const int j1   = j0 + 1;
        const int t_k0 = k_start + (j0 << 4);
        const int t_k1 = min(k_end, t_k0 + 32);
        if (t_k0 >= my_k_hi || t_k1 <= my_k_lo) continue;

        const int cur = (t & 1) << 1;
        const int k0_end = min(k_end, t_k0 + 16);
        const bool has0_my = (t_k0 < my_k_hi) && (k0_end > my_k_lo);
        const bool has1_my = (j1 < n_tiles16) && ((t_k0 + 16) < my_k_hi) && (t_k1 > my_k_lo);

        float8 sc0 = (float8)(-1e30f);
        if (has0_my) {
            sc0 = (float8)(0.0f);
            local const uint* kb0 = k_slm + cur * MGX_KT;
            #define MGX64_QK0(N) sc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb0 + 128 * N)), sc0);
            MGX64_QK0(0) MGX64_QK0(1) MGX64_QK0(2) MGX64_QK0(3) MGX64_QK0(4) MGX64_QK0(5) MGX64_QK0(6) MGX64_QK0(7)
            #undef MGX64_QK0
            sc0 *= qk_scale;
            const bool unmasked0 = (q_cnt == 8) && (k0_end <= pos_first) && (swa_window == 0 || t_k0 >= my_unmask_lo);
            if (!unmasked0) {
                const uint am0 = mgx_tile_mask(j0, lane, k_start, k_end, pos_first, q_cnt, swa_window);
                if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                    #define MGX64_MR0(R) sc0.s##R = ((am0 >> (R)) & 1u) ? sc0.s##R : -1e30f;
                    MGX64_MR0(0) MGX64_MR0(1) MGX64_MR0(2) MGX64_MR0(3) MGX64_MR0(4) MGX64_MR0(5) MGX64_MR0(6) MGX64_MR0(7)
                    #undef MGX64_MR0
                }
            }
        }

        float8 sc1 = (float8)(-1e30f);
        if (has1_my) {
            sc1 = (float8)(0.0f);
            local const uint* kb1 = k_slm + (cur + 1) * MGX_KT;
            #define MGX64_QK1(N) sc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb1 + 128 * N)), sc1);
            MGX64_QK1(0) MGX64_QK1(1) MGX64_QK1(2) MGX64_QK1(3) MGX64_QK1(4) MGX64_QK1(5) MGX64_QK1(6) MGX64_QK1(7)
            #undef MGX64_QK1
            sc1 *= qk_scale;
            const bool unmasked1 = (q_cnt == 8) && (t_k1 <= pos_first) && (swa_window == 0 || (t_k0 + 16) >= my_unmask_lo);
            if (!unmasked1) {
                const uint am1 = mgx_tile_mask(j1, lane, k_start, k_end, pos_first, q_cnt, swa_window);
                if (sub_group_ballot((am1 | inv_rows) != 0xFFu).x != 0u) {
                    #define MGX64_MR1(R) sc1.s##R = ((am1 >> (R)) & 1u) ? sc1.s##R : -1e30f;
                    MGX64_MR1(0) MGX64_MR1(1) MGX64_MR1(2) MGX64_MR1(3) MGX64_MR1(4) MGX64_MR1(5) MGX64_MR1(6) MGX64_MR1(7)
                    #undef MGX64_MR1
                }
            }
        }

        const float8 scm = fmax(sc0, sc1);
        const int inc = (scm.s0 > m_max.s0) | (scm.s1 > m_max.s1) | (scm.s2 > m_max.s2) | (scm.s3 > m_max.s3) |
                        (scm.s4 > m_max.s4) | (scm.s5 > m_max.s5) | (scm.s6 > m_max.s6) | (scm.s7 > m_max.s7);
        if (sub_group_ballot(inc != 0).x != 0u) {
            float8 nm;
            nm.s0 = fmax(m_max.s0, sub_group_reduce_max(scm.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(scm.s1));
            nm.s2 = fmax(m_max.s2, sub_group_reduce_max(scm.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(scm.s3));
            nm.s4 = fmax(m_max.s4, sub_group_reduce_max(scm.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(scm.s5));
            nm.s6 = fmax(m_max.s6, sub_group_reduce_max(scm.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(scm.s7));
            const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
            m_max = nm;
            o0 *= al; o1 *= al; o2 *= al; o3 *= al;
            o4 *= al; o5 *= al; o6 *= al; o7 *= al;
            lp *= al;
        }

        if (has0_my) {
            const float8 p0 = native_exp2(sc0 - m_max);
            lp += p0;
            const short8 pb0 = as_short8(intel_convert_bfloat168_as_ushort8(p0));
            local const uint* vb0 = v_slm + cur * MGX_VT;
            #define MGX64_PV0(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb0, as_int8(intel_sub_group_block_read8(vb0 + 128 * N)), o##N);
            MGX64_PV0(0) MGX64_PV0(1) MGX64_PV0(2) MGX64_PV0(3) MGX64_PV0(4) MGX64_PV0(5) MGX64_PV0(6) MGX64_PV0(7)
            #undef MGX64_PV0
        }
        if (has1_my) {
            const float8 p1 = native_exp2(sc1 - m_max);
            lp += p1;
            const short8 pb1 = as_short8(intel_convert_bfloat168_as_ushort8(p1));
            local const uint* vb1 = v_slm + (cur + 1) * MGX_VT;
            #define MGX64_PV1(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb1, as_int8(intel_sub_group_block_read8(vb1 + 128 * N)), o##N);
            MGX64_PV1(0) MGX64_PV1(1) MGX64_PV1(2) MGX64_PV1(3) MGX64_PV1(4) MGX64_PV1(5) MGX64_PV1(6) MGX64_PV1(7)
            #undef MGX64_PV1
        }
    }
    #undef MGX64_PUT32
    #undef MGX64_FETCH32

    if (hvalid) {
        #define MGX64_STORE(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const float _ni = (_nl > 0.0f) ? (1.0f / _nl) : 0.0f; \
            intel_sub_group_block_write_us8(O + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL, (ushort8)( \
                mg_f2bf(o0.s##R * _ni), mg_f2bf(o1.s##R * _ni), mg_f2bf(o2.s##R * _ni), mg_f2bf(o3.s##R * _ni), \
                mg_f2bf(o4.s##R * _ni), mg_f2bf(o5.s##R * _ni), mg_f2bf(o6.s##R * _ni), mg_f2bf(o7.s##R * _ni))); \
        }
        MGX64_STORE(0) MGX64_STORE(1) MGX64_STORE(2) MGX64_STORE(3)
        MGX64_STORE(4) MGX64_STORE(5) MGX64_STORE(6) MGX64_STORE(7)
        #undef MGX64_STORE
    }
}


// 28a. Xe2 XMX DPAS Split-KV GQA verify attention (D=128, BF16 KV, SWA + Global + Ring) for M <= 16 verify rows.
//      Same tile pipeline and split-BF16 P=hi+lo PV as mg_gqa_prefill_xmx_d128, but the KV range is partitioned over
//      n_splits work-groups (grid z) and each one writes an unnormalised (m, l, o) partial for mg_gqa_splitkv_s2_bf16.
//      Replaces the scalar mg_gqa_splitkv_s1_*_m4 kernels, which are FMA/shuffle-bound at long context.
//      M-invariant: KV tiles are absolute 16-token blocks and split sp owns the tiles with (tile % n_splits) == sp, walked
//      in ascending order. A row therefore sees the same per-split tile sequence (masked tiles are exact no-ops) for any
//      M, so M=1 and M=2..16 rows are bit-identical (serial/verify greedy parity).
// Grid: (ceil(M / 8), H_kv, n_splits), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_splitkv_xmx_d128(
    const global ushort* restrict Q,
    const global ushort* restrict K_cache,
    const global ushort* restrict V_cache,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const int M, const int H_q, const int H_kv,
    const int pos0, const int ring_cap, const int swa_window,
    const float attn_scale, const int n_splits
) {
    local uint k_slm[2 * MGX_KT] __attribute__((aligned(64)));
    local uint v_slm[2 * MGX_VT] __attribute__((aligned(64)));

    const int wg_q  = (int)get_group_id(0);
    const int hk    = (int)get_group_id(1);
    const int sp    = (int)get_group_id(2);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int gqa_n = H_q / H_kv;
    const int hvalid = (sg < gqa_n);
    const int hq    = hk * gqa_n + sg;
    const int m0    = wg_q * 8;
    if (m0 >= M || hk >= H_kv || sp >= n_splits) return;
    const int q_cnt = min(8, M - m0);
    const float qk_scale = attn_scale * MG_LOG2E;

    const int pos_first = pos0 + m0;
    const int pos_last  = pos_first + q_cnt - 1;
    const int k_start_f = (swa_window > 0 && (pos_first + 1) > swa_window) ? (pos_first + 1 - swa_window) : 0;
    const int k_end     = pos_last + 1;
    const int t_lo      = k_start_f >> 4;
    const int t_hi      = (k_end - 1) >> 4;
    const int a0        = t_lo + (((sp - t_lo) % n_splits) + n_splits) % n_splits;
    const int n_tiles   = (a0 <= t_hi) ? ((t_hi - a0) / n_splits + 1) : 0;
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid && n_tiles > 0) {
        #define MGX_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        MGX_LOAD_Q_ROW(0) MGX_LOAD_Q_ROW(1) MGX_LOAD_Q_ROW(2) MGX_LOAD_Q_ROW(3)
        MGX_LOAD_Q_ROW(4) MGX_LOAD_Q_ROW(5) MGX_LOAD_Q_ROW(6) MGX_LOAD_Q_ROW(7)
        #undef MGX_LOAD_Q_ROW
    }

    uint8 kr = (uint8)(0u), vr = (uint8)(0u);
    const int kv_pitch = H_kv * 256;
    const int kv_rows  = (ring_cap > 0) ? min(ring_cap, k_end) : k_end;
    const int kv_x     = hk * 128 + (sg & 7) * 16;

    #define MGX_TILE(J, SL, AM) { \
        const int _nt0 = (a0 + (J) * n_splits) << 4; \
        SL = mgx_tile_slot(0, lane, _nt0, k_end, ring_cap); \
        AM = mgx_tile_mask(0, lane, _nt0, k_end, pos_first, q_cnt, swa_window); \
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    if (n_tiles > 0) {
        int s0, s1, s2, s3;
        uint am0, am1, am2, am3;
        MGX_TILE(0, s0, am0);
        MGX_TILE(1, s1, am1);
        MGX_TILE(2, s2, am2);
        MGX_TILE(3, s3, am3);
        MGX_LOAD_K(s0); MGX_STORE_K(0);
        MGX_LOAD_K(s1); MGX_STORE_K(1);
        MGX_LOAD_V(s0); MGX_STORE_V(0);
        MGX_LOAD_K(s2);
        MGX_LOAD_V(s1);
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int i = 0; i < n_tiles; ++i) {
            const int cur = i & 1;
            float8 sc = (float8)(0.0f);
            if (hvalid) {
                local const uint* kb = k_slm + cur * MGX_KT;
                #define MGX_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
                MGX_QK(0) MGX_QK(1) MGX_QK(2) MGX_QK(3) MGX_QK(4) MGX_QK(5) MGX_QK(6) MGX_QK(7)
                #undef MGX_QK
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            MGX_STORE_K(cur);
            MGX_LOAD_K(s3);
            MGX_STORE_V(cur ^ 1);
            MGX_LOAD_V(s2);
            if (hvalid) {
                sc *= qk_scale;
                if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                    #define MGX_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                    MGX_MASK_ROW(0) MGX_MASK_ROW(1) MGX_MASK_ROW(2) MGX_MASK_ROW(3)
                    MGX_MASK_ROW(4) MGX_MASK_ROW(5) MGX_MASK_ROW(6) MGX_MASK_ROW(7)
                    #undef MGX_MASK_ROW
                }
                const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                                (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
                if (sub_group_ballot(inc != 0).x != 0u) {
                    float8 nm;
                    nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                    nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                    nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                    nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                    const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
                    m_max = nm;
                    o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                    o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                    lp *= al;
                }
                const float8 p = native_exp2(sc - m_max);
                lp += p;
                const ushort8 ph = intel_convert_bfloat168_as_ushort8(p);
                const short8 pb = as_short8(ph);
                const short8 pl = as_short8(intel_convert_bfloat168_as_ushort8(p - as_float8(convert_uint8(ph) << 16)));
                local const uint* vb_ = v_slm + cur * MGX_VT;
                #define MGX_PV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
                    o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, _nvb, o##N); \
                    o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, _nvb, o##N); }
                MGX_PV(0) MGX_PV(1) MGX_PV(2) MGX_PV(3) MGX_PV(4) MGX_PV(5) MGX_PV(6) MGX_PV(7)
                #undef MGX_PV
            }
            am0 = am1; am1 = am2; am2 = am3;
            s2 = s3;
            MGX_TILE(i + 4, s3, am3);
        }
    }
    #undef MGX_TILE

    if (hvalid) {
        // m is kept in the log2 domain here; mg_gqa_splitkv_s2_bf16 expects natural-log units (exp2((m_i - m_g) * log2e)).
        #define MGX_STORE_PART(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const size_t _ps = ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp; \
            if (lane == 0) { part_m[_ps] = m_max.s##R * 0.6931471805599453f; part_l[_ps] = _nl; } \
            global float* _po = part_o + _ps * 128ULL + (size_t)lane; \
            _po[  0] = o0.s##R; _po[ 16] = o1.s##R; _po[ 32] = o2.s##R; _po[ 48] = o3.s##R; \
            _po[ 64] = o4.s##R; _po[ 80] = o5.s##R; _po[ 96] = o6.s##R; _po[112] = o7.s##R; \
        }
        MGX_STORE_PART(0) MGX_STORE_PART(1) MGX_STORE_PART(2) MGX_STORE_PART(3)
        MGX_STORE_PART(4) MGX_STORE_PART(5) MGX_STORE_PART(6) MGX_STORE_PART(7)
        #undef MGX_STORE_PART
    }
}

// 28c. Xe2 XMX DPAS DFlash-2 bidirectional (is_causal=false) Split-KV attention for the drafter block (D=128, BF16 KV ring + block KV).
//      Same DPAS tile pipeline as mg_gqa_splitkv_xmx_d128: each active sub-group owns (one Q head, 8 draft rows), keys are
//      16-token tiles of [ctx ring | draft block] and every key is visible to every row (no causal mask).
//      Consumed by mg_gqa_splitkv_s2_bf16 (same partial layout as mg_dflash_bidir_attn_slm_s1_d128).
// Grid: (H_kv, n_splits, 1), Local: (256, 1, 1); needs (H_q / H_kv) * ceil(B / 8) <= 16 sub-groups, B <= 16.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_dflash_bidir_attn_xmx_d128(
    const global ushort* restrict Q,
    const global ushort* restrict K_ctx,
    const global ushort* restrict V_ctx,
    const global ushort* restrict K_blk,
    const global ushort* restrict V_blk,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const int B, const int ctx_len, const int ring_cap, const int ctx_start,
    const int H_q, const int H_kv, const float attn_scale, const int n_splits
) {
    local uint k_slm[2 * MGX_KT] __attribute__((aligned(64)));
    local uint v_slm[2 * MGX_VT] __attribute__((aligned(64)));

    const int hk    = (int)get_group_id(0);
    const int sp    = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    if (hk >= H_kv || sp >= n_splits) return;
    const int gqa_n = H_q / H_kv;
    const int n_rt  = (B + 7) >> 3;
    const bool hvalid = (sg < gqa_n * n_rt);
    const int hl    = sg % gqa_n;
    const int rt    = sg / gqa_n;
    const int hq    = hk * gqa_n + hl;
    const int r0    = rt * 8;
    const int q_cnt = hvalid ? min(8, B - r0) : 0;
    const ulong kv_tok = (ulong)H_kv * 128ULL;
    const int vp    = sg & 7;
    const int vh    = sg >> 3;
    const float qk_scale = attn_scale * MG_LOG2E;

    const int tot_keys = ctx_len + B;
    const int chunk    = (tot_keys + n_splits - 1) / n_splits;
    const int sp_start = sp * chunk;
    const int sp_end   = min(tot_keys, sp_start + chunk);
    const int n_tiles  = (sp_end > sp_start) ? ((sp_end - sp_start + 15) >> 4) : 0;
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid && n_tiles > 0) {
        #define DFX_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(r0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        DFX_LOAD_Q_ROW(0) DFX_LOAD_Q_ROW(1) DFX_LOAD_Q_ROW(2) DFX_LOAD_Q_ROW(3)
        DFX_LOAD_Q_ROW(4) DFX_LOAD_Q_ROW(5) DFX_LOAD_Q_ROW(6) DFX_LOAD_Q_ROW(7)
        #undef DFX_LOAD_Q_ROW
    }

    uint4   kr = (uint4)(0u);
    ushort4 va = (ushort4)(0), vb = (ushort4)(0);
    const global ushort* kc_ctx = K_ctx + (size_t)hk * 128ULL + (size_t)sg * 8ULL;
    const global ushort* kc_blk = K_blk + (size_t)hk * 128ULL + (size_t)sg * 8ULL;
    const global ushort* vc_ctx = V_ctx + (size_t)hk * 128ULL + (size_t)vh * 64ULL;
    const global ushort* vc_blk = V_blk + (size_t)hk * 128ULL + (size_t)vh * 64ULL;

    // Slot code: >= 0 ctx ring slot, <= -2 draft-block row (-2 - row), -1 invalid.
    #define DFX_SLOT(J) ({ const int _ix = sp_start + (J) * 16 + lane; \
        (_ix >= sp_end) ? -1 : ((_ix < ctx_len) ? ((ring_cap > 0) ? ((ctx_start + _ix) % ring_cap) : (ctx_start + _ix)) \
                                                : (-2 - (_ix - ctx_len))); })
    #define DFX_MASK(J) ((sp_start + (J) * 16 + lane < sp_end) ? 0xFFu : 0u)
    #define DFX_LOAD_K(SL) { \
        if ((SL) >= 0) kr = vload4(0, (const global uint*)(kc_ctx + (ulong)(uint)(SL) * kv_tok)); \
        else if ((SL) <= -2) kr = vload4(0, (const global uint*)(kc_blk + (ulong)(uint)(-2 - (SL)) * kv_tok)); \
    }
    #define DFX_RD_V(NT) (((NT) >= 0) ? intel_sub_group_block_read_us4(vc_ctx + (ulong)(uint)(NT) * kv_tok) : \
                          (((NT) <= -2) ? intel_sub_group_block_read_us4(vc_blk + (ulong)(uint)(-2 - (NT)) * kv_tok) : (ushort4)(0)))
    #define DFX_LOAD_V(SL) { \
        const int _nta = sub_group_broadcast((SL), 2 * vp); \
        const int _ntb = sub_group_broadcast((SL), 2 * vp + 1); \
        va = DFX_RD_V(_nta); \
        vb = DFX_RD_V(_ntb); \
    }
    #define DFX_STORE_K(Bf) intel_sub_group_block_write4(k_slm + (Bf) * MGX_KT + sg * 64, kr);
    #define DFX_STORE_V(Bf) { \
        local uint* _nvs = v_slm + (Bf) * MGX_VT + vh * 512 + vp * 16; \
        intel_sub_group_block_write(_nvs +   0, as_uint((ushort2)(va.s0, vb.s0))); \
        intel_sub_group_block_write(_nvs + 128, as_uint((ushort2)(va.s1, vb.s1))); \
        intel_sub_group_block_write(_nvs + 256, as_uint((ushort2)(va.s2, vb.s2))); \
        intel_sub_group_block_write(_nvs + 384, as_uint((ushort2)(va.s3, vb.s3))); \
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    if (n_tiles > 0) {
        int s0 = DFX_SLOT(0), s1 = DFX_SLOT(1), s2 = DFX_SLOT(2), s3 = DFX_SLOT(3);
        uint am0 = DFX_MASK(0), am1 = DFX_MASK(1), am2 = DFX_MASK(2), am3 = DFX_MASK(3);
        DFX_LOAD_K(s0); DFX_STORE_K(0);
        DFX_LOAD_K(s1); DFX_STORE_K(1);
        DFX_LOAD_V(s0); DFX_STORE_V(0);
        DFX_LOAD_K(s2);
        DFX_LOAD_V(s1);
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int i = 0; i < n_tiles; ++i) {
            const int cur = i & 1;
            float8 sc = (float8)(0.0f);
            if (hvalid) {
                local const uint* kb = k_slm + cur * MGX_KT;
                #define DFX_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
                DFX_QK(0) DFX_QK(1) DFX_QK(2) DFX_QK(3) DFX_QK(4) DFX_QK(5) DFX_QK(6) DFX_QK(7)
                #undef DFX_QK
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            DFX_STORE_K(cur);
            DFX_LOAD_K(s3);
            DFX_STORE_V(cur ^ 1);
            DFX_LOAD_V(s2);
            if (hvalid) {
                sc *= qk_scale;
                if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                    #define DFX_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                    DFX_MASK_ROW(0) DFX_MASK_ROW(1) DFX_MASK_ROW(2) DFX_MASK_ROW(3)
                    DFX_MASK_ROW(4) DFX_MASK_ROW(5) DFX_MASK_ROW(6) DFX_MASK_ROW(7)
                    #undef DFX_MASK_ROW
                }
                const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                                (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
                if (sub_group_ballot(inc != 0).x != 0u) {
                    float8 nm;
                    nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                    nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                    nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                    nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                    const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
                    m_max = nm;
                    o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                    o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                    lp *= al;
                }
                const float8 p = native_exp2(sc - m_max);
                lp += p;
                const ushort8 ph = intel_convert_bfloat168_as_ushort8(p);
                const short8 pb = as_short8(ph);
                const short8 pl = as_short8(intel_convert_bfloat168_as_ushort8(p - as_float8(convert_uint8(ph) << 16)));
                local const uint* vb_ = v_slm + cur * MGX_VT;
                #define DFX_PV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
                    o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, _nvb, o##N); \
                    o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, _nvb, o##N); }
                DFX_PV(0) DFX_PV(1) DFX_PV(2) DFX_PV(3) DFX_PV(4) DFX_PV(5) DFX_PV(6) DFX_PV(7)
                #undef DFX_PV
            }
            am0 = am1; am1 = am2; am2 = am3;
            s2 = s3;
            s3 = DFX_SLOT(i + 4);
            am3 = DFX_MASK(i + 4);
        }
    }
    #undef DFX_MASK
    #undef DFX_SLOT
    #undef DFX_STORE_V
    #undef DFX_STORE_K
    #undef DFX_LOAD_V
    #undef DFX_RD_V
    #undef DFX_LOAD_K

    if (hvalid) {
        #define DFX_STORE_PART(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const size_t _ps = ((size_t)(r0 + (R)) * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp; \
            if (lane == 0) { part_m[_ps] = m_max.s##R * 0.6931471805599453f; part_l[_ps] = _nl; } \
            global float* _po = part_o + _ps * 128ULL + (size_t)lane; \
            _po[  0] = o0.s##R; _po[ 16] = o1.s##R; _po[ 32] = o2.s##R; _po[ 48] = o3.s##R; \
            _po[ 64] = o4.s##R; _po[ 80] = o5.s##R; _po[ 96] = o6.s##R; _po[112] = o7.s##R; \
        }
        DFX_STORE_PART(0) DFX_STORE_PART(1) DFX_STORE_PART(2) DFX_STORE_PART(3)
        DFX_STORE_PART(4) DFX_STORE_PART(5) DFX_STORE_PART(6) DFX_STORE_PART(7)
        #undef DFX_STORE_PART
    }
}

// Q4 KV tile, first half: raw registers. One transposed 2D message per sub-group brings two dwords (16 dims) of 16 tokens
// (lane = token), plus the gs=32 scale and bias of those tokens. Tokens past the last row become 0.
typedef struct { uint d0, d1; float sc, bi; } mgx_q4_raw;

inline mgx_q4_raw mgx_q4_fetch(
    const global uchar* q4, const global half* scale, const global half* off,
    const int x16, const int hk, const int H_kv, const int t0, const int t_end, const int lane
) {
    mgx_q4_raw r;
    uint d[8];
    const int pitch = H_kv * 64;
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)q4, pitch, t_end, pitch, (int2)(hk * 16 + x16 * 2, t0), d);
    r.d0 = d[0];
    r.d1 = d[1];
    const int tok = t0 + lane;
    const size_t so = ((size_t)min(tok, t_end - 1) * (size_t)H_kv + (size_t)hk) * 4ULL + (size_t)(x16 >> 1);
    const float sc = (float)scale[so];
    const float bi = (float)off[so] * sc;
    r.sc = (tok < t_end) ? sc : 0.0f;
    r.bi = (tok < t_end) ? bi : 0.0f;
    return r;
}

// Q4 KV tile, second half: BF16 VNNI rows for DPAS. K: rows = dim pairs, lane = token.
inline uint8 mgx_q4_k_tile(const mgx_q4_raw r) {
    return (uint8)(mg_q4_u32_to_bf16x8(r.d0, r.sc, r.bi), mg_q4_u32_to_bf16x8(r.d1, r.sc, r.bi));
}
// Every lane must execute both broadcasts, including the lane supplying the token.
inline uint mgx_q4_v_bits(const mgx_q4_raw r, const int lane, const uint token) {
    const uint lo = sub_group_broadcast(r.d0, token);
    const uint hi = sub_group_broadcast(r.d1, token);
    const uint word = lane < 8 ? lo : hi;
    const uint code = (word >> ((lane & 7) * 4)) & 15u;
    return (uint)as_ushort(convert_half(fma((float)code, sub_group_broadcast(r.sc, token),
                                                        sub_group_broadcast(r.bi, token))));
}

// V as FP16: rows = token pairs, lane = dim.
inline uint8 mgx_q4_v_tile(const mgx_q4_raw r, const int lane) {
    uint8 v;
    #define MGX_V2(P) v.s##P = mgx_q4_v_bits(r, lane, 2 * P) | (mgx_q4_v_bits(r, lane, 2 * P + 1) << 16);
    MGX_V2(0) MGX_V2(1) MGX_V2(2) MGX_V2(3) MGX_V2(4) MGX_V2(5) MGX_V2(6) MGX_V2(7)
    #undef MGX_V2
    return v;
}

// Shared body of the Q4 (gs=32) global KV attention kernels, D=128, up to 16:1 GQA.
//   nsg = 16: 8 query rows per work-group; nsg = 32: 16 rows, so two row blocks share one unpacked tile.
//   n_splits = 0: whole KV range, normalised BF16 rows to O (prefill).
//   n_splits > 0: this work-group owns the absolute 16-token tiles with (tile % n_splits) == sp and writes (m, l, o)
//                 partials for mg_gqa_splitkv_s2_bf16. The tile sequence of a row does not depend on M: M=1 = M=2..16.
// Sub-groups 0..7 unpack V, 8..15 unpack K of a tile, once per work-group into double-buffered SLM.
__attribute__((always_inline))
void mgx_q4_attn(
    const global ushort* restrict Q,
    const global uchar* restrict K_q4, const global half* restrict K_sc, const global half* restrict K_off,
    const global uchar* restrict V_q4, const global half* restrict V_sc, const global half* restrict V_off,
    global ushort* restrict O,
    global float* restrict part_m, global float* restrict part_l, global float* restrict part_o,
    const int M, const int H_q, const int H_kv, const int pos0, const float attn_scale,
    const int n_splits, const int wg_q, const int hk, const int sp, const int nsg,
    local uint* k_slm, local uint* v_slm
) {
    const int wg_rows = nsg >> 1;
    const int m_wg    = wg_q * wg_rows;
    if (m_wg >= M || hk >= H_kv || (n_splits > 0 && sp >= n_splits)) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int gqa_n = H_q / H_kv;
    const int m0    = m_wg + (sg >> 4) * 8;
    const int q_cnt = clamp(M - m0, 0, 8);
    const int hvalid = ((sg & 15) < gqa_n) && (q_cnt > 0);
    const int hq    = hk * gqa_n + (sg & 15);
    const float qk_scale = attn_scale * MG_LOG2E;

    const int pos_first = pos0 + m0;
    const int k_end     = pos0 + min(M, m_wg + wg_rows);
    const int t_hi      = (k_end - 1) >> 4;
    const int step      = (n_splits > 0) ? n_splits : 1;
    const int a0        = (n_splits > 0) ? sp : 0;
    const int n_tiles   = (a0 <= t_hi) ? ((t_hi - a0) / step + 1) : 0;
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid && n_tiles > 0) {
        #define MGX_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        MGX_LOAD_Q_ROW(0) MGX_LOAD_Q_ROW(1) MGX_LOAD_Q_ROW(2) MGX_LOAD_Q_ROW(3)
        MGX_LOAD_Q_ROW(4) MGX_LOAD_Q_ROW(5) MGX_LOAD_Q_ROW(6) MGX_LOAD_Q_ROW(7)
        #undef MGX_LOAD_Q_ROW
    }

    // nsg = 16: every sub-group unpacks a part of every tile. nsg = 32: row block 0 takes the even tiles, 1 the odd ones.
    const int nb   = nsg >> 4;
    const int x16  = sg & 7;
    const int is_k = (sg >> 3) & 1;
    const int mine = sg >> 4;
    mgx_q4_raw raw = {0u, 0u, 0.0f, 0.0f};
    #define MGX_T0(J)    ((a0 + (J) * step) << 4)
    #define MGX_OWN(J)   ((nb == 1) || (((J) & 1) == mine))
    #define MGX_FETCH(J) if ((J) < n_tiles && MGX_OWN(J)) { \
        if (is_k) raw = mgx_q4_fetch(K_q4, K_sc, K_off, x16, hk, H_kv, MGX_T0(J), k_end, lane); \
        else      raw = mgx_q4_fetch(V_q4, V_sc, V_off, x16, hk, H_kv, MGX_T0(J), k_end, lane); \
    }
    #define MGX_PUT(J) if ((J) < n_tiles && MGX_OWN(J)) { \
        if (is_k) intel_sub_group_block_write8(k_slm + ((J) & 1) * MGX_KT + x16 * 128, mgx_q4_k_tile(raw)); \
        else      intel_sub_group_block_write8(v_slm + ((J) & 1) * MGX_VT + x16 * 128, mgx_q4_v_tile(raw, lane)); \
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    // Tile i is read from SLM buffer i & 1 while tile i + 1 is written to the other one: one barrier per tile.
    MGX_FETCH(0) MGX_PUT(0)
    MGX_FETCH(1)
    for (int i = 0; i < n_tiles; ++i) {
        barrier(CLK_LOCAL_MEM_FENCE);
        MGX_PUT(i + 1)
        MGX_FETCH(i + 2)
        if (!hvalid) continue;
        const int cur = i & 1;
        const uint am = mgx_tile_mask(0, lane, MGX_T0(i), k_end, pos_first, q_cnt, 0);
        float8 sc = (float8)(0.0f);
        local const uint* kb = k_slm + cur * MGX_KT;
        #define MGX_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
        MGX_QK(0) MGX_QK(1) MGX_QK(2) MGX_QK(3) MGX_QK(4) MGX_QK(5) MGX_QK(6) MGX_QK(7)
        #undef MGX_QK
        sc *= qk_scale;
        if (sub_group_ballot((am | inv_rows) != 0xFFu).x != 0u) {
            #define MGX_MASK_ROW(R) sc.s##R = ((am >> (R)) & 1u) ? sc.s##R : -1e30f;
            MGX_MASK_ROW(0) MGX_MASK_ROW(1) MGX_MASK_ROW(2) MGX_MASK_ROW(3)
            MGX_MASK_ROW(4) MGX_MASK_ROW(5) MGX_MASK_ROW(6) MGX_MASK_ROW(7)
            #undef MGX_MASK_ROW
        }
        const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                        (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
        if (sub_group_ballot(inc != 0).x != 0u) {
            float8 nm;
            nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
            nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
            nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
            nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
            const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
            m_max = nm;
            o0 *= al; o1 *= al; o2 *= al; o3 *= al;
            o4 *= al; o5 *= al; o6 *= al; o7 *= al;
            lp *= al;
        }
        const float8 p = native_exp2(sc - m_max);
        lp += p;
        // Tiny weights can add up over long contexts. Since p <= 1, scaling
        // by 2^14 before the FP16 conversion keeps p >= 2^-28 normal.
        // The softmax denominator stays in FP32 at its original scale.
        const short8 ph = as_short8(convert_half8(p * 0x1.0p14f));
        local const uint* vb_ = v_slm + cur * MGX_VT;
        #define MGX_PV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
            o##N = intel_sub_group_f16_f16_matrix_mad_k16(ph, _nvb, o##N); }
        MGX_PV(0) MGX_PV(1) MGX_PV(2) MGX_PV(3) MGX_PV(4) MGX_PV(5) MGX_PV(6) MGX_PV(7)
        #undef MGX_PV
    }
    #undef MGX_PUT
    #undef MGX_FETCH
    #undef MGX_OWN
    #undef MGX_T0

    if (!hvalid) return;
    // Undo the common scale once on the FP32 numerator for both output paths.
    o0 *= 0x1.0p-14f; o1 *= 0x1.0p-14f; o2 *= 0x1.0p-14f; o3 *= 0x1.0p-14f;
    o4 *= 0x1.0p-14f; o5 *= 0x1.0p-14f; o6 *= 0x1.0p-14f; o7 *= 0x1.0p-14f;
    if (n_splits > 0) {
        // m is kept in the log2 domain here; mg_gqa_splitkv_s2_bf16 expects natural-log units.
        #define MGX_STORE_PART(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const size_t _ps = ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp; \
            if (lane == 0) { part_m[_ps] = m_max.s##R * 0.6931471805599453f; part_l[_ps] = _nl; } \
            global float* _po = part_o + _ps * 128ULL + (size_t)lane; \
            _po[  0] = o0.s##R; _po[ 16] = o1.s##R; _po[ 32] = o2.s##R; _po[ 48] = o3.s##R; \
            _po[ 64] = o4.s##R; _po[ 80] = o5.s##R; _po[ 96] = o6.s##R; _po[112] = o7.s##R; \
        }
        MGX_STORE_PART(0) MGX_STORE_PART(1) MGX_STORE_PART(2) MGX_STORE_PART(3)
        MGX_STORE_PART(4) MGX_STORE_PART(5) MGX_STORE_PART(6) MGX_STORE_PART(7)
        #undef MGX_STORE_PART
    } else {
        #define MGX_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const float _ni = (_nl > 0.0f) ? (1.0f / _nl) : 0.0f; \
            intel_sub_group_block_write_us8(O + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL, (ushort8)( \
                mg_f2bf(o0.s##R * _ni), mg_f2bf(o1.s##R * _ni), mg_f2bf(o2.s##R * _ni), mg_f2bf(o3.s##R * _ni), \
                mg_f2bf(o4.s##R * _ni), mg_f2bf(o5.s##R * _ni), mg_f2bf(o6.s##R * _ni), mg_f2bf(o7.s##R * _ni))); \
        }
        MGX_STORE_ROW(0) MGX_STORE_ROW(1) MGX_STORE_ROW(2) MGX_STORE_ROW(3)
        MGX_STORE_ROW(4) MGX_STORE_ROW(5) MGX_STORE_ROW(6) MGX_STORE_ROW(7)
        #undef MGX_STORE_ROW
    }
}

// 28b. Causal GQA prefill over the Q4 global KV. Reverse work-group order: the longest rows start first.
// mg_gqa_prefill_q4_xmx_d128:    grid (ceil(M / 8),  H_kv, 1), local (256, 1, 1)
// mg_gqa_prefill_q4_xmx_r16_d128: grid (ceil(M / 16), H_kv, 1), local (512, 1, 1)
#define MGX_DEFINE_PREFILL_Q4(KNAME, WGS) \
__attribute__((reqd_work_group_size(WGS, 1, 1))) \
__attribute__((intel_reqd_sub_group_size(MG_SG))) \
kernel void KNAME( \
    const global ushort* restrict Q, \
    const global uchar*  restrict K_q4, const global half* restrict K_sc, const global half* restrict K_off, \
    const global uchar*  restrict V_q4, const global half* restrict V_sc, const global half* restrict V_off, \
    global ushort*       restrict O, \
    const int M, const int H_q, const int H_kv, const int pos0, const float attn_scale \
) { \
    local uint k_slm[2 * MGX_KT] __attribute__((aligned(64))); \
    local uint v_slm[2 * MGX_VT] __attribute__((aligned(64))); \
    mgx_q4_attn(Q, K_q4, K_sc, K_off, V_q4, V_sc, V_off, O, 0, 0, 0, M, H_q, H_kv, pos0, attn_scale, 0, \
                (int)get_num_groups(0) - 1 - (int)get_group_id(0), (int)get_group_id(1), 0, (WGS) >> 4, k_slm, v_slm); \
}
MGX_DEFINE_PREFILL_Q4(mg_gqa_prefill_q4_xmx_d128, 256)
MGX_DEFINE_PREFILL_Q4(mg_gqa_prefill_q4_xmx_r16_d128, 512)

// V as FP16 into SLM: rows = token pairs (0..7), cols = dims (0..15).
// Pair-exchange between even/odd token lanes (lane ^ 1): 4 shuffles total (was 64 broadcasts), 2x fewer FMAs, 0 sc/bi broadcasts.
inline void mgx_q4_put_v_tile(local uint* dst, const mgx_q4_raw r, const int lane) {
    const float8 f0 = fma(mg_unpack_q4_u32_f8(r.d0), (float8)(r.sc), (float8)(r.bi));
    const float8 f1 = fma(mg_unpack_q4_u32_f8(r.d1), (float8)(r.sc), (float8)(r.bi));
    const uint4 h0  = as_uint4(convert_half8(f0));
    const uint4 h1  = as_uint4(convert_half8(f1));
    const int odd   = lane & 1;
    const uint4 snd = odd ? h0 : h1;
    const uint4 mine = odd ? h1 : h0;
    const uint4 rcv = (uint4)(
        sub_group_shuffle_xor(snd.x, 1u),
        sub_group_shuffle_xor(snd.y, 1u),
        sub_group_shuffle_xor(snd.z, 1u),
        sub_group_shuffle_xor(snd.w, 1u));
    const uint4 ev = odd ? rcv : mine;
    const uint4 od = odd ? mine : rcv;
    local uint4* dst4 = (local uint4*)dst;
    dst4[lane * 2 + 0] = (uint4)(
        (ev.x & 0xFFFFu) | ((od.x & 0xFFFFu) << 16),
        (ev.x >> 16)     |  (od.x & 0xFFFF0000u),
        (ev.y & 0xFFFFu) | ((od.y & 0xFFFFu) << 16),
        (ev.y >> 16)     |  (od.y & 0xFFFF0000u));
    dst4[lane * 2 + 1] = (uint4)(
        (ev.z & 0xFFFFu) | ((od.z & 0xFFFFu) << 16),
        (ev.z >> 16)     |  (od.z & 0xFFFF0000u),
        (ev.w & 0xFFFFu) | ((od.w & 0xFFFFu) << 16),
        (ev.w >> 16)     |  (od.w & 0xFFFF0000u));
}

inline mgx_q4_raw mgx_q4_fetch_fast(
    const global uchar* q4, const global half* scale, const global half* off,
    const int x16, const int hk, const int H_kv, const int t0, const int t_end
) {
    mgx_q4_raw r;
    uint d[8];
    const int pitch = H_kv * 64;
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)q4, pitch, t_end, pitch, (int2)(hk * 16 + x16 * 2, t0), d);
    r.d0 = d[0];
    r.d1 = d[1];
    const int tok = t0 + (int)get_sub_group_local_id();
    const size_t so = ((size_t)tok * (size_t)H_kv + (size_t)hk) * 4ULL + (size_t)(x16 >> 1);
    const float sc = (float)scale[so];
    r.sc = sc;
    r.bi = (float)off[so] * sc;
    return r;
}

__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_gqa_prefill_q4_xmx_r16_bc32_d128(
    const global ushort* restrict Q,
    const global uchar*  restrict K_q4, const global half* restrict K_sc, const global half* restrict K_off,
    const global uchar*  restrict V_q4, const global half* restrict V_sc, const global half* restrict V_off,
    global ushort*       restrict O,
    const int M, const int H_q, const int H_kv, const int pos0, const float attn_scale
) {
    local uint k_slm[4 * MGX_KT] __attribute__((aligned(64)));
    local uint v_slm[4 * MGX_VT] __attribute__((aligned(64)));

    const int wg_q  = (int)get_num_groups(0) - 1 - (int)get_group_id(0);
    const int hk    = (int)get_group_id(1);
    const int m_wg  = wg_q * 16;
    if (m_wg >= M || hk >= H_kv) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int gqa_n = H_q / H_kv;
    const int m0    = m_wg + (sg >> 4) * 8;
    const int q_cnt = clamp(M - m0, 0, 8);
    const int hvalid = ((sg & 15) < gqa_n) && (q_cnt > 0);
    const int hq    = hk * gqa_n + (sg & 15);
    const float qk_scale = attn_scale * MG_LOG2E;

    const int pos_first = pos0 + m0;
    const int k_end     = pos0 + min(M, m_wg + 16);
    const int n_tiles   = (k_end > 0) ? (((k_end - 1) >> 4) + 1) : 0;
    const int pos_wg    = pos0 + m_wg;
    const int n_full    = clamp(pos_wg >> 4, 0, n_tiles);
    const int n_fp      = n_full >> 1;
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid && n_tiles > 0) {
        #define MGB_LDQ(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        MGB_LDQ(0) MGB_LDQ(1) MGB_LDQ(2) MGB_LDQ(3)
        MGB_LDQ(4) MGB_LDQ(5) MGB_LDQ(6) MGB_LDQ(7)
        #undef MGB_LDQ
    }

    const int x16  = sg & 7;
    const int is_k = (sg >> 3) & 1;
    const int mine = sg >> 4;
    mgx_q4_raw raw = {0u, 0u, 0.0f, 0.0f};

    #define MGB_FETCH_PAIR(J) if ((J) < n_fp) { \
        const int _t0 = (((J) << 1) + mine) << 4; \
        if (is_k) raw = mgx_q4_fetch_fast(K_q4, K_sc, K_off, x16, hk, H_kv, _t0, k_end); \
        else      raw = mgx_q4_fetch_fast(V_q4, V_sc, V_off, x16, hk, H_kv, _t0, k_end); \
    }
    #define MGB_PUT_PAIR(J) if ((J) < n_fp) { \
        const int _sl = (((J) & 1) << 1) + mine; \
        if (is_k) intel_sub_group_block_write8(k_slm + _sl * MGX_KT + x16 * 128, mgx_q4_k_tile(raw)); \
        else      mgx_q4_put_v_tile(v_slm + _sl * MGX_VT + x16 * 128, raw, lane); \
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    if (n_fp > 0) {
        MGB_FETCH_PAIR(0)
        MGB_PUT_PAIR(0)
        MGB_FETCH_PAIR(1)
        for (int j = 0; j < n_fp; ++j) {
            barrier(CLK_LOCAL_MEM_FENCE);
            MGB_PUT_PAIR(j + 1)
            MGB_FETCH_PAIR(j + 2)
            if (!hvalid) continue;
            const int base = (j & 1) << 1;
            local const uint* kb0 = k_slm + (base + 0) * MGX_KT;
            local const uint* kb1 = k_slm + (base + 1) * MGX_KT;
            float8 sc0 = (float8)(0.0f), sc1 = (float8)(0.0f);
            #define MGB_QK2(N) \
                sc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb0 + 128 * N)), sc0); \
                sc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb1 + 128 * N)), sc1);
            MGB_QK2(0) MGB_QK2(1) MGB_QK2(2) MGB_QK2(3)
            MGB_QK2(4) MGB_QK2(5) MGB_QK2(6) MGB_QK2(7)
            #undef MGB_QK2
            sc0 *= qk_scale;
            sc1 *= qk_scale;
            const float8 sm = fmax(sc0, sc1);
            const int inc = (sm.s0 > m_max.s0) | (sm.s1 > m_max.s1) | (sm.s2 > m_max.s2) | (sm.s3 > m_max.s3) |
                            (sm.s4 > m_max.s4) | (sm.s5 > m_max.s5) | (sm.s6 > m_max.s6) | (sm.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sm.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sm.s1));
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sm.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sm.s3));
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sm.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sm.s5));
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sm.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sm.s7));
                const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p0 = native_exp2(sc0 - m_max);
            const float8 p1 = native_exp2(sc1 - m_max);
            lp += p0 + p1;
            const short8 ph0 = as_short8(convert_half8(p0 * 0x1.0p14f));
            const short8 ph1 = as_short8(convert_half8(p1 * 0x1.0p14f));
            local const uint* vb0 = v_slm + (base + 0) * MGX_VT;
            local const uint* vb1 = v_slm + (base + 1) * MGX_VT;
            #define MGB_PV2(N) \
                o##N = intel_sub_group_f16_f16_matrix_mad_k16(ph0, as_int8(intel_sub_group_block_read8(vb0 + 128 * N)), o##N); \
                o##N = intel_sub_group_f16_f16_matrix_mad_k16(ph1, as_int8(intel_sub_group_block_read8(vb1 + 128 * N)), o##N);
            MGB_PV2(0) MGB_PV2(1) MGB_PV2(2) MGB_PV2(3)
            MGB_PV2(4) MGB_PV2(5) MGB_PV2(6) MGB_PV2(7)
            #undef MGB_PV2
        }
    }
    #undef MGB_PUT_PAIR
    #undef MGB_FETCH_PAIR

    const int i_tail = n_fp << 1;
    if (i_tail < n_tiles) {
        for (int i = i_tail; i < n_tiles; ++i) {
            barrier(CLK_LOCAL_MEM_FENCE);
            if (mine == 0) {
                if (is_k) raw = mgx_q4_fetch(K_q4, K_sc, K_off, x16, hk, H_kv, i << 4, k_end, lane);
                else      raw = mgx_q4_fetch(V_q4, V_sc, V_off, x16, hk, H_kv, i << 4, k_end, lane);
                if (is_k) intel_sub_group_block_write8(k_slm + x16 * 128, mgx_q4_k_tile(raw));
                else      mgx_q4_put_v_tile(v_slm + x16 * 128, raw, lane);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (hvalid) {
                const uint am = mgx_tile_mask(0, lane, i << 4, k_end, pos_first, q_cnt, 0);
                float8 sc = (float8)(0.0f);
                local const uint* kb = k_slm;
                #define MGB_QKT(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
                MGB_QKT(0) MGB_QKT(1) MGB_QKT(2) MGB_QKT(3) MGB_QKT(4) MGB_QKT(5) MGB_QKT(6) MGB_QKT(7)
                #undef MGB_QKT
                sc *= qk_scale;
                if (sub_group_ballot((am | inv_rows) != 0xFFu).x != 0u) {
                    #define MGB_MSK(R) sc.s##R = ((am >> (R)) & 1u) ? sc.s##R : -1e30f;
                    MGB_MSK(0) MGB_MSK(1) MGB_MSK(2) MGB_MSK(3) MGB_MSK(4) MGB_MSK(5) MGB_MSK(6) MGB_MSK(7)
                    #undef MGB_MSK
                }
                const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                                (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
                if (sub_group_ballot(inc != 0).x != 0u) {
                    float8 nm;
                    nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                    nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                    nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                    nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                    const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
                    m_max = nm;
                    o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                    o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                    lp *= al;
                }
                const float8 p = native_exp2(sc - m_max);
                lp += p;
                const short8 ph = as_short8(convert_half8(p * 0x1.0p14f));
                local const uint* vb = v_slm;
                #define MGB_PVT(N) o##N = intel_sub_group_f16_f16_matrix_mad_k16(ph, as_int8(intel_sub_group_block_read8(vb + 128 * N)), o##N);
                MGB_PVT(0) MGB_PVT(1) MGB_PVT(2) MGB_PVT(3) MGB_PVT(4) MGB_PVT(5) MGB_PVT(6) MGB_PVT(7)
                #undef MGB_PVT
            }
        }
    }

    if (!hvalid) return;
    o0 *= 0x1.0p-14f; o1 *= 0x1.0p-14f; o2 *= 0x1.0p-14f; o3 *= 0x1.0p-14f;
    o4 *= 0x1.0p-14f; o5 *= 0x1.0p-14f; o6 *= 0x1.0p-14f; o7 *= 0x1.0p-14f;
    #define MGB_ST(R) if ((R) < q_cnt) { \
        const float _nl = sub_group_reduce_add(lp.s##R); \
        const float _ni = (_nl > 0.0f) ? (1.0f / _nl) : 0.0f; \
        intel_sub_group_block_write_us8(O + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL, (ushort8)( \
            mg_f2bf(o0.s##R * _ni), mg_f2bf(o1.s##R * _ni), mg_f2bf(o2.s##R * _ni), mg_f2bf(o3.s##R * _ni), \
            mg_f2bf(o4.s##R * _ni), mg_f2bf(o5.s##R * _ni), mg_f2bf(o6.s##R * _ni), mg_f2bf(o7.s##R * _ni))); \
    }
    MGB_ST(0) MGB_ST(1) MGB_ST(2) MGB_ST(3) MGB_ST(4) MGB_ST(5) MGB_ST(6) MGB_ST(7)
    #undef MGB_ST
}

// 28e. 32 Q-rows/WG Q4 (gs=32) global KV causal prefill (WGS=512, 2x8 Q-rows/SG sharing unpacked SLM K/V tiles).
//      Keeps oa/ob in regs (160 GRFs) and reloads Q from L1 per tile (0 B spill, 2x fewer DRAM KV reads & unpacks vs r16!).


// 28d. Split-KV verify attention over the Q4 global KV, M <= 16; replaces the scalar mg_gqa_splitkv_s1_q4_{,m4_}d128.
// mg_gqa_splitkv_q4_xmx_d128:     grid (ceil(M / 8),  H_kv, n_splits), local (256, 1, 1)
// mg_gqa_splitkv_q4_xmx_r16_d128: grid (ceil(M / 16), H_kv, n_splits), local (512, 1, 1)
#define MGX_DEFINE_SPLITKV_Q4(KNAME, WGS) \
__attribute__((reqd_work_group_size(WGS, 1, 1))) \
__attribute__((intel_reqd_sub_group_size(MG_SG))) \
kernel void KNAME( \
    const global ushort* restrict Q, \
    const global uchar*  restrict K_q4, const global half* restrict K_sc, const global half* restrict K_off, \
    const global uchar*  restrict V_q4, const global half* restrict V_sc, const global half* restrict V_off, \
    global float*        restrict part_m, global float* restrict part_l, global float* restrict part_o, \
    const int M, const int H_q, const int H_kv, const int pos0, const float attn_scale, const int n_splits \
) { \
    local uint k_slm[2 * MGX_KT] __attribute__((aligned(64))); \
    local uint v_slm[2 * MGX_VT] __attribute__((aligned(64))); \
    mgx_q4_attn(Q, K_q4, K_sc, K_off, V_q4, V_sc, V_off, 0, part_m, part_l, part_o, M, H_q, H_kv, pos0, attn_scale, n_splits, \
                (int)get_group_id(0), (int)get_group_id(1), (int)get_group_id(2), (WGS) >> 4, k_slm, v_slm); \
}
MGX_DEFINE_SPLITKV_Q4(mg_gqa_splitkv_q4_xmx_d128, 256)
MGX_DEFINE_SPLITKV_Q4(mg_gqa_splitkv_q4_xmx_r16_d128, 512)

// ============================================================================================================
// 28. Wave 4/6 (256-GRF): L2-Strip Dequant-Once XMX Prefill GEMM (0 SLM, 0 barriers, 100% coalesced scales!)
//   WG_TM=128, WG_TN=128, 16 SGs (4x4, 32M x 32N/SG), L2-fitted PANEL_M=8 swizzle (1024 A_i8 rows + 12 MiB Wq_strip < 24 MiB L2!).
//   Uses transposed Wsc_T/Woff_T [G, N_full] and A_gsum_T [G, M].
// ============================================================================================================

#define MG_DP_PANEL_M 8
#define MG_DP_WG_SWIZZLE(WG_X, WG_Y) \
    const int _gx_tot = (int)get_num_groups(0); \
    const int _gy_tot = (int)get_num_groups(1); \
    const int _lin    = (int)get_group_id(1) * _gx_tot + (int)get_group_id(0); \
    const int _wpp    = MG_DP_PANEL_M * _gx_tot; \
    const int _pid    = _lin / _wpp; \
    const int _rem    = _lin - _pid * _wpp; \
    const int _fny    = _pid * MG_DP_PANEL_M; \
    const int _pnh    = min(MG_DP_PANEL_M, _gy_tot - _fny); \
    const int WG_X    = _rem / _pnh; \
    const int WG_Y    = _fny + (_rem - WG_X * _pnh);

#define MG_DP_LDB(WT, KB) as_int8(intel_sub_group_block_read8((WT) + (long)(KB) * 128L))

#define MG_DP_STORE8_BF16(COLX, ROW0, FA) { \
    const int _r0 = (ROW0); \
    const int _cx = (COLX); \
    if (_r0 < M) { \
        ushort _ob[8]; \
        _Pragma("unroll") \
        for (int _rr = 0; _rr < 8; ++_rr) _ob[_rr] = mg_f2bf((FA)[_rr]); \
        if (_r0 + 8 <= M && _cx + 16 <= N_full && (N_full & 3) == 0) { \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C, N_full * 2, M, N_full * 2, (int2)(_cx, _r0), _ob); \
        } else if (_cx + lane < N_full) { \
            _Pragma("unroll") \
            for (int _rr = 0; _rr < 8; ++_rr) { \
                if (_r0 + _rr < M) C[(size_t)(_r0 + _rr) * (size_t)N_full + (size_t)(_cx + lane)] = _ob[_rr]; \
            } \
        } \
    } \
}

// 28. L2-Strip Exact QAT INT8 XMX DPAS Prefill GEMM -> BF16 (0 SLM, 0 barriers, 100% coalesced A_gsum_T & Wsc_T/Woff_T!).
//     WG_TM=128, WG_TN=128, 16 SGs (4x4, 32M x 32N/SG). 0-ULP bit-exact with mg_q4_gemv_2r_i8_bf16 & mg_q4_xmx_m16_i8_bf16!
// Grid: (ceil(n_cnt / 128), ceil(M / 128), 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_dp_gemm_i8(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uint*  restrict Wq_strip,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int n_cnt, const int K, const int N_full, const int n_begin
) {
    MG_DP_WG_SWIZZLE(wg_x, wg_y)
    const int sg     = (int)get_sub_group_id();       // 0..15
    const int lane   = (int)get_sub_group_local_id(); // 0..15
    const int sgm    = sg >> 2;                       // 0..3
    const int sgn    = sg & 3;                        // 0..3
    const int rm0    = wg_y * 128 + sgm * 32;
    const int nt_tot = n_cnt >> 4;
    const int nt0    = wg_x * 8 + sgn * 2;
    if (rm0 >= M || nt0 >= nt_tot) return;

    const bool live_n1 = (nt0 + 1 < nt_tot);
    const int ntc1     = live_n1 ? (nt0 + 1) : 0;
    const int kb_tot   = K >> 5;
    const int G        = K >> 8;
    const global uint* wt0 = Wq_strip + (long)nt0  * (long)kb_tot * 128L;
    const global uint* wt1 = Wq_strip + (long)ntc1 * (long)kb_tot * 128L;

    const int colx0 = n_begin + nt0 * 16;
    const int colx1 = colx0 + 16;
    const int wcol0 = min(colx0 + lane, N_full - 1);
    const int wcol1 = min(colx1 + lane, N_full - 1);

    const bool m_full = (rm0 + 32 <= M);
    const bool has_m1 = (rm0 + 8  < M);
    const bool has_m2 = (rm0 + 16 < M);
    const bool has_m3 = (rm0 + 24 < M);
    const float8 sa0 = mg_load_half8_bounded(A_sc + rm0, M - rm0);
    const float8 sa1 = has_m1 ? mg_load_half8_bounded(A_sc + rm0 + 8,  M - (rm0 + 8))  : (float8)(0.0f);
    const float8 sa2 = has_m2 ? mg_load_half8_bounded(A_sc + rm0 + 16, M - (rm0 + 16)) : (float8)(0.0f);
    const float8 sa3 = has_m3 ? mg_load_half8_bounded(A_sc + rm0 + 24, M - (rm0 + 24)) : (float8)(0.0f);

    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0;

    for (int g = 0; g < G; ++g) {
        const int kb = g << 3;
        int8 c0 = (int8)(0), c1 = c0, c2 = c0, c3 = c0, d0 = c0, d1 = c0, d2 = c0, d3 = c0;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int kbh = kb + 2 * h;
            const int kp  = kbh + 4;
            if (kp < kb_tot) {
                if (sgn == 0) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(kp * 16, rm0));
                }
                if (sgm == 0) {
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
                }
            }
            const mg_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A_i8, K - 1, M - 1, K - 1, (int2)(kbh * 16, rm0));
            const int8 b00 = MG_DP_LDB(wt0, kbh),     b01 = MG_DP_LDB(wt1, kbh);
            const int8 b10 = MG_DP_LDB(wt0, kbh + 1), b11 = MG_DP_LDB(wt1, kbh + 1);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 0), b00, c0); d0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 0), b01, d0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 1), b00, c1); d1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 1), b01, d1);
            c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 2), b00, c2); d2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 2), b01, d2);
            c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 3), b00, c3); d3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 3), b01, d3);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 4), b10, c0); d0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 4), b11, d0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 5), b10, c1); d1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 5), b11, d1);
            c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 6), b10, c2); d2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 6), b11, d2);
            c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 7), b10, c3); d3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 7), b11, d3);
        }
        const size_t goff_n = (size_t)g * (size_t)N_full;
        const float sc_w0   = (float)Wsc_T[goff_n + (size_t)wcol0];
        const float sc_off0 = sc_w0 * (float)Woff_T[goff_n + (size_t)wcol0];
        const float sc_w1   = (float)Wsc_T[goff_n + (size_t)wcol1];
        const float sc_off1 = sc_w1 * (float)Woff_T[goff_n + (size_t)wcol1];
        const global float* gsg = A_gsum_T + (long)g * (long)M + rm0;
        float8 gs0, gs1, gs2, gs3;
        if (m_full) {
            gs0 = vload8(0, gsg);      gs1 = vload8(0, gsg + 8);
            gs2 = vload8(0, gsg + 16); gs3 = vload8(0, gsg + 24);
        } else {
            gs0 = mg_load_f8_bounded(gsg, M - rm0);
            gs1 = has_m1 ? mg_load_f8_bounded(gsg + 8,  M - (rm0 + 8))  : (float8)(0.0f);
            gs2 = has_m2 ? mg_load_f8_bounded(gsg + 16, M - (rm0 + 16)) : (float8)(0.0f);
            gs3 = has_m3 ? mg_load_f8_bounded(gsg + 24, M - (rm0 + 24)) : (float8)(0.0f);
        }
        f0 = fma(convert_float8(c0) * sc_w0, sa0, fma(gs0, (float8)(sc_off0), f0));
        f1 = fma(convert_float8(c1) * sc_w0, sa1, fma(gs1, (float8)(sc_off0), f1));
        f2 = fma(convert_float8(c2) * sc_w0, sa2, fma(gs2, (float8)(sc_off0), f2));
        f3 = fma(convert_float8(c3) * sc_w0, sa3, fma(gs3, (float8)(sc_off0), f3));
        f4 = fma(convert_float8(d0) * sc_w1, sa0, fma(gs0, (float8)(sc_off1), f4));
        f5 = fma(convert_float8(d1) * sc_w1, sa1, fma(gs1, (float8)(sc_off1), f5));
        f6 = fma(convert_float8(d2) * sc_w1, sa2, fma(gs2, (float8)(sc_off1), f6));
        f7 = fma(convert_float8(d3) * sc_w1, sa3, fma(gs3, (float8)(sc_off1), f7));
    }

    MG_DP_STORE8_BF16(colx0, rm0 +  0, f0);
    MG_DP_STORE8_BF16(colx0, rm0 +  8, f1);
    MG_DP_STORE8_BF16(colx0, rm0 + 16, f2);
    MG_DP_STORE8_BF16(colx0, rm0 + 24, f3);
    if (live_n1) {
        MG_DP_STORE8_BF16(colx1, rm0 +  0, f4);
        MG_DP_STORE8_BF16(colx1, rm0 +  8, f5);
        MG_DP_STORE8_BF16(colx1, rm0 + 16, f6);
        MG_DP_STORE8_BF16(colx1, rm0 + 24, f7);
    }
}

// 28b. Small-M / narrow-strip variant: WG_TM=64, WG_TN=128 (8 SGs = 2x4) to double WGs on mlp_down @ M<=768.
// Grid: (ceil(n_cnt / 128), ceil(M / 64), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_dp_gemm_i8_sm(
    const global char*  restrict A_i8,
    const global half*  restrict A_sc,
    const global float* restrict A_gsum_T,
    const global uint*  restrict Wq_strip,
    const global half*  restrict Wsc_T,
    const global half*  restrict Woff_T,
    global ushort*      restrict C,
    const int M, const int n_cnt, const int K, const int N_full, const int n_begin
) {
    MG_DP_WG_SWIZZLE(wg_x, wg_y)
    const int sg     = (int)get_sub_group_id();       // 0..7
    const int lane   = (int)get_sub_group_local_id(); // 0..15
    const int sgm    = sg >> 2;                       // 0..1
    const int sgn    = sg & 3;                        // 0..3
    const int rm0    = wg_y * 64 + sgm * 32;
    const int nt_tot = n_cnt >> 4;
    const int nt0    = wg_x * 8 + sgn * 2;
    if (rm0 >= M || nt0 >= nt_tot) return;

    const bool live_n1 = (nt0 + 1 < nt_tot);
    const int ntc1     = live_n1 ? (nt0 + 1) : 0;
    const int kb_tot   = K >> 5;
    const int G        = K >> 8;
    const global uint* wt0 = Wq_strip + (long)nt0  * (long)kb_tot * 128L;
    const global uint* wt1 = Wq_strip + (long)ntc1 * (long)kb_tot * 128L;

    const int colx0 = n_begin + nt0 * 16;
    const int colx1 = colx0 + 16;
    const int wcol0 = min(colx0 + lane, N_full - 1);
    const int wcol1 = min(colx1 + lane, N_full - 1);

    const bool m_full = (rm0 + 32 <= M);
    const bool has_m1 = (rm0 + 8  < M);
    const bool has_m2 = (rm0 + 16 < M);
    const bool has_m3 = (rm0 + 24 < M);
    const float8 sa0 = mg_load_half8_bounded(A_sc + rm0, M - rm0);
    const float8 sa1 = has_m1 ? mg_load_half8_bounded(A_sc + rm0 + 8,  M - (rm0 + 8))  : (float8)(0.0f);
    const float8 sa2 = has_m2 ? mg_load_half8_bounded(A_sc + rm0 + 16, M - (rm0 + 16)) : (float8)(0.0f);
    const float8 sa3 = has_m3 ? mg_load_half8_bounded(A_sc + rm0 + 24, M - (rm0 + 24)) : (float8)(0.0f);

    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0;

    for (int g = 0; g < G; ++g) {
        const int kb = g << 3;
        int8 c0 = (int8)(0), c1 = c0, c2 = c0, c3 = c0, d0 = c0, d1 = c0, d2 = c0, d3 = c0;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int kbh = kb + 2 * h;
            const int kp  = kbh + 4;
            if (kp < kb_tot) {
                if (sgn == 0) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(kp * 16, rm0));
                }
                if (sgm == 0) {
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
                }
            }
            const mg_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A_i8, K - 1, M - 1, K - 1, (int2)(kbh * 16, rm0));
            const int8 b00 = MG_DP_LDB(wt0, kbh),     b01 = MG_DP_LDB(wt1, kbh);
            const int8 b10 = MG_DP_LDB(wt0, kbh + 1), b11 = MG_DP_LDB(wt1, kbh + 1);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 0), b00, c0); d0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 0), b01, d0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 1), b00, c1); d1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 1), b01, d1);
            c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 2), b00, c2); d2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 2), b01, d2);
            c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 3), b00, c3); d3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 3), b01, d3);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 4), b10, c0); d0 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 4), b11, d0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 5), b10, c1); d1 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 5), b11, d1);
            c2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 6), b10, c2); d2 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 6), b11, d2);
            c3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 7), b10, c3); d3 = intel_sub_group_i8_i8_matrix_mad_k32(MG_AROW(x, 7), b11, d3);
        }
        const size_t goff_n = (size_t)g * (size_t)N_full;
        const float sc_w0   = (float)Wsc_T[goff_n + (size_t)wcol0];
        const float sc_off0 = sc_w0 * (float)Woff_T[goff_n + (size_t)wcol0];
        const float sc_w1   = (float)Wsc_T[goff_n + (size_t)wcol1];
        const float sc_off1 = sc_w1 * (float)Woff_T[goff_n + (size_t)wcol1];
        const global float* gsg = A_gsum_T + (long)g * (long)M + rm0;
        float8 gs0, gs1, gs2, gs3;
        if (m_full) {
            gs0 = vload8(0, gsg);      gs1 = vload8(0, gsg + 8);
            gs2 = vload8(0, gsg + 16); gs3 = vload8(0, gsg + 24);
        } else {
            gs0 = mg_load_f8_bounded(gsg, M - rm0);
            gs1 = has_m1 ? mg_load_f8_bounded(gsg + 8,  M - (rm0 + 8))  : (float8)(0.0f);
            gs2 = has_m2 ? mg_load_f8_bounded(gsg + 16, M - (rm0 + 16)) : (float8)(0.0f);
            gs3 = has_m3 ? mg_load_f8_bounded(gsg + 24, M - (rm0 + 24)) : (float8)(0.0f);
        }
        f0 = fma(convert_float8(c0) * sc_w0, sa0, fma(gs0, (float8)(sc_off0), f0));
        f1 = fma(convert_float8(c1) * sc_w0, sa1, fma(gs1, (float8)(sc_off0), f1));
        f2 = fma(convert_float8(c2) * sc_w0, sa2, fma(gs2, (float8)(sc_off0), f2));
        f3 = fma(convert_float8(c3) * sc_w0, sa3, fma(gs3, (float8)(sc_off0), f3));
        f4 = fma(convert_float8(d0) * sc_w1, sa0, fma(gs0, (float8)(sc_off1), f4));
        f5 = fma(convert_float8(d1) * sc_w1, sa1, fma(gs1, (float8)(sc_off1), f5));
        f6 = fma(convert_float8(d2) * sc_w1, sa2, fma(gs2, (float8)(sc_off1), f6));
        f7 = fma(convert_float8(d3) * sc_w1, sa3, fma(gs3, (float8)(sc_off1), f7));
    }

    MG_DP_STORE8_BF16(colx0, rm0 +  0, f0);
    MG_DP_STORE8_BF16(colx0, rm0 +  8, f1);
    MG_DP_STORE8_BF16(colx0, rm0 + 16, f2);
    MG_DP_STORE8_BF16(colx0, rm0 + 24, f3);
    if (live_n1) {
        MG_DP_STORE8_BF16(colx1, rm0 +  0, f4);
        MG_DP_STORE8_BF16(colx1, rm0 +  8, f5);
        MG_DP_STORE8_BF16(colx1, rm0 + 16, f6);
        MG_DP_STORE8_BF16(colx1, rm0 + 24, f7);
    }
}

// 28c. L2-Strip NVFP4 Dequant-Once BF16 XMX DPAS Prefill GEMM -> BF16 (0 SLM, 0 barriers, PANEL_M=4 L2 swizzle).
//      WG_TM=128, WG_TN=128, 16 SGs (4x4, 32M x 32N/SG). Consumes W_strip[n_cnt/16][K/16][8][16] (packed BF16 pairs).
// Grid: (ceil(n_cnt / 128), ceil(M / 128), 1), Local: (256, 1, 1)
#define MG_NVP_PANEL_M 4
#define MG_NVP_WG_SWIZZLE(WG_X, WG_Y) \
    const int _gx_tot = (int)get_num_groups(0); \
    const int _gy_tot = (int)get_num_groups(1); \
    const int _lin    = (int)get_group_id(1) * _gx_tot + (int)get_group_id(0); \
    const int _wpp    = MG_NVP_PANEL_M * _gx_tot; \
    const int _pid    = _lin / _wpp; \
    const int _rem    = _lin - _pid * _wpp; \
    const int _fny    = _pid * MG_NVP_PANEL_M; \
    const int _pnh    = min(MG_NVP_PANEL_M, _gy_tot - _fny); \
    const int WG_X    = _rem / _pnh; \
    const int WG_Y    = _fny + (_rem - WG_X * _pnh);

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_nvfp4_dp_gemm_bf16(
    const global ushort* restrict A,
    const global uint*   restrict W_strip,
    global ushort*       restrict C,
    const int M, const int n_cnt, const int K, const int N_full, const int n_begin
) {
    MG_NVP_WG_SWIZZLE(wg_x, wg_y)
    const int sg     = (int)get_sub_group_id();       // 0..15
    const int lane   = (int)get_sub_group_local_id(); // 0..15
    const int sgm    = sg >> 2;                       // 0..3
    const int sgn    = sg & 3;                        // 0..3
    const int rm0    = wg_y * 128 + sgm * 32;
    const int nt_tot = n_cnt >> 4;
    const int nt0    = wg_x * 8 + sgn * 2;
    if (rm0 >= M || nt0 >= nt_tot) return;

    const bool live_n1 = (nt0 + 1 < nt_tot);
    const int ntc1     = live_n1 ? (nt0 + 1) : 0;
    const int kb_tot   = K >> 4;
    const int a_pitch  = K * 2;
    const global uint* wt0 = W_strip + (long)nt0  * (long)kb_tot * 128L;
    const global uint* wt1 = W_strip + (long)ntc1 * (long)kb_tot * 128L;

    const int colx0 = n_begin + nt0 * 16;
    const int colx1 = colx0 + 16;

    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0;

    #pragma unroll 1
    for (int kbh = 0; kbh < kb_tot; kbh += 2) {
        const int kp = kbh + 4;
        if (kp < kb_tot) {
            if (sgn == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(kp * 16, rm0));
            }
            if (sgm == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
            }
        }
        const mg_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
            (long)A, a_pitch - 1, M - 1, a_pitch - 1, (int2)(kbh * 16, rm0));
        const int8 b00 = MG_DP_LDB(wt0, kbh),     b01 = MG_DP_LDB(wt1, kbh);
        const int8 b10 = MG_DP_LDB(wt0, kbh + 1), b11 = MG_DP_LDB(wt1, kbh + 1);
        f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 0), b00, f0); f4 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 0), b01, f4);
        f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 1), b00, f1); f5 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 1), b01, f5);
        f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 2), b00, f2); f6 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 2), b01, f6);
        f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 3), b00, f3); f7 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 3), b01, f7);
        f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 4), b10, f0); f4 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 4), b11, f4);
        f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 5), b10, f1); f5 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 5), b11, f5);
        f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 6), b10, f2); f6 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 6), b11, f6);
        f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 7), b10, f3); f7 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 7), b11, f7);
    }

    MG_DP_STORE8_BF16(colx0, rm0 +  0, f0);
    MG_DP_STORE8_BF16(colx0, rm0 +  8, f1);
    MG_DP_STORE8_BF16(colx0, rm0 + 16, f2);
    MG_DP_STORE8_BF16(colx0, rm0 + 24, f3);
    if (live_n1) {
        MG_DP_STORE8_BF16(colx1, rm0 +  0, f4);
        MG_DP_STORE8_BF16(colx1, rm0 +  8, f5);
        MG_DP_STORE8_BF16(colx1, rm0 + 16, f6);
        MG_DP_STORE8_BF16(colx1, rm0 + 24, f7);
    }
}

// 28d. Small-M / narrow-strip NVFP4 BF16 XMX variant: WG_TM=64, WG_TN=128 (8 SGs = 2x4).
// Grid: (ceil(n_cnt / 128), ceil(M / 64), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_nvfp4_dp_gemm_bf16_sm(
    const global ushort* restrict A,
    const global uint*   restrict W_strip,
    global ushort*       restrict C,
    const int M, const int n_cnt, const int K, const int N_full, const int n_begin
) {
    MG_NVP_WG_SWIZZLE(wg_x, wg_y)
    const int sg     = (int)get_sub_group_id();       // 0..7
    const int lane   = (int)get_sub_group_local_id(); // 0..15
    const int sgm    = sg >> 2;                       // 0..1
    const int sgn    = sg & 3;                        // 0..3
    const int rm0    = wg_y * 64 + sgm * 32;
    const int nt_tot = n_cnt >> 4;
    const int nt0    = wg_x * 8 + sgn * 2;
    if (rm0 >= M || nt0 >= nt_tot) return;

    const bool live_n1 = (nt0 + 1 < nt_tot);
    const int ntc1     = live_n1 ? (nt0 + 1) : 0;
    const int kb_tot   = K >> 4;
    const int a_pitch  = K * 2;
    const global uint* wt0 = W_strip + (long)nt0  * (long)kb_tot * 128L;
    const global uint* wt1 = W_strip + (long)ntc1 * (long)kb_tot * 128L;

    const int colx0 = n_begin + nt0 * 16;
    const int colx1 = colx0 + 16;

    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0;

    #pragma unroll 1
    for (int kbh = 0; kbh < kb_tot; kbh += 2) {
        const int kp = kbh + 4;
        if (kp < kb_tot) {
            if (sgn == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(kp * 16, rm0));
            }
            if (sgm == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
            }
        }
        const mg_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
            (long)A, a_pitch - 1, M - 1, a_pitch - 1, (int2)(kbh * 16, rm0));
        const int8 b00 = MG_DP_LDB(wt0, kbh),     b01 = MG_DP_LDB(wt1, kbh);
        const int8 b10 = MG_DP_LDB(wt0, kbh + 1), b11 = MG_DP_LDB(wt1, kbh + 1);
        f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 0), b00, f0); f4 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 0), b01, f4);
        f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 1), b00, f1); f5 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 1), b01, f5);
        f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 2), b00, f2); f6 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 2), b01, f6);
        f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 3), b00, f3); f7 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 3), b01, f7);
        f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 4), b10, f0); f4 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 4), b11, f4);
        f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 5), b10, f1); f5 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 5), b11, f5);
        f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 6), b10, f2); f6 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 6), b11, f6);
        f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 7), b10, f3); f7 = intel_sub_group_bf16_bf16_matrix_mad_k16(MG_AROW(x, 7), b11, f7);
    }

    MG_DP_STORE8_BF16(colx0, rm0 +  0, f0);
    MG_DP_STORE8_BF16(colx0, rm0 +  8, f1);
    MG_DP_STORE8_BF16(colx0, rm0 + 16, f2);
    MG_DP_STORE8_BF16(colx0, rm0 + 24, f3);
    if (live_n1) {
        MG_DP_STORE8_BF16(colx1, rm0 +  0, f4);
        MG_DP_STORE8_BF16(colx1, rm0 +  8, f5);
        MG_DP_STORE8_BF16(colx1, rm0 + 16, f6);
        MG_DP_STORE8_BF16(colx1, rm0 + 24, f7);
    }
}

#undef MG_NVP_WG_SWIZZLE
#undef MG_NVP_PANEL_M
#undef MG_DP_STORE8_BF16
#undef MG_DP_LDB
#undef MG_DP_WG_SWIZZLE
#undef MG_DP_PANEL_M

// ============================================================================================================
// Graph-Replay Device-Meta & Tree-Attention XMX Split-KV Kernels (5 kernels, 256-GRF, 0 B spill!)
//   - mg_gqa_splitkv_xmx_meta_d128       (WGS=256, 8 rows/WG, BF16 KV, linear & tree anc_mask)
//   - mg_gqa_splitkv_xmx_r16_meta_d128   (WGS=512, 16 rows/WG -> 2x less BF16 KV reads at M=9..32!)
//   - mg_dflash_bidir_attn_xmx_meta_d128 (WGS=256, device df_meta for DFlash-2 propose graph replay)
//   - mg_gqa_splitkv_q4_xmx_meta_d128    (WGS=256, Q4 Global KV, linear & tree anc_mask)
//   - mg_gqa_splitkv_q4_xmx_r16_meta_d128(WGS=512, Q4 Global KV, 16 rows/WG, linear & tree anc_mask)
// ============================================================================================================

inline int mgx_kth_bit(uint mask, int k) {
    for (int i = 0; i < k; ++i) mask &= (mask - 1u);
    return mask ? (int)ctz(mask) : -1;
}

inline mgx_q4_raw mgx_q4_gather(
    const global uchar* q4, const global half* scale, const global half* off,
    const int x16, const int hk, const int H_kv, const int phys
) {
    mgx_q4_raw r;
    if (phys >= 0) {
        const global uint* qp = (const global uint*)(q4 + ((size_t)phys * (size_t)H_kv + (size_t)hk) * 64ULL + (size_t)(x16 * 8));
        r.d0 = qp[0];
        r.d1 = qp[1];
        const size_t so = ((size_t)phys * (size_t)H_kv + (size_t)hk) * 4ULL + (size_t)(x16 >> 1);
        const float sc = (float)scale[so];
        r.sc = sc;
        r.bi = (float)off[so] * sc;
    } else {
        r.d0 = 0u;
        r.d1 = 0u;
        r.sc = 0.0f;
        r.bi = 0.0f;
    }
    return r;
}

inline uint mgx_tile_mask_meta(
    const int lane, const int t0, const int k_end,
    const int pos0, const int m0, const int q_cnt, const int swa_window,
    const int is_tree, const int max_depth, const global int* restrict step_meta
) {
    const int k_pos = t0 + lane;
    if (k_pos >= k_end) return 0u;
    if (!is_tree) {
        const int pos_first = pos0 + m0;
        const int pos_last  = pos_first + q_cnt - 1;
        if (t0 + 15 <= pos_first && (swa_window <= 0 || t0 > pos_last - swa_window)) return 0xFFu;
        uint mask = 0u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qr = pos_first + r;
            const bool ok = (r < q_cnt) && (k_pos <= qr) && (swa_window <= 0 || k_pos > qr - swa_window);
            mask |= ((uint)ok << r);
        }
        return mask;
    }
    if (t0 + 15 < pos0 && (swa_window <= 0 || t0 > pos0 + max_depth - swa_window)) return 0xFFu;
    uint mask = 0u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < q_cnt) {
            const int gm = m0 + r;
            bool ok;
            if (k_pos < pos0) {
                ok = (swa_window <= 0) || (k_pos > (pos0 + step_meta[2 + gm]) - swa_window);
            } else {
                const int j = k_pos - pos0;
                ok = (j < 32) && ((((uint)step_meta[34 + gm]) >> j) & 1u) != 0u;
            }
            mask |= ((uint)ok << r);
        }
    }
    return mask;
}

__attribute__((always_inline))
void mgx_bf16_splitkv_meta(
    const global ushort* restrict Q,
    const global ushort* restrict K_cache,
    const global ushort* restrict V_cache,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const global int*    restrict step_meta,
    const int M, const int H_q, const int H_kv,
    const int ring_cap, const int swa_window,
    const float attn_scale, const int n_splits,
    const int wg_q, const int hk, const int sp, const int nsg,
    local uint* k_slm, local uint* v_slm
) {
    const int wg_rows = nsg >> 1;
    const int m_wg    = wg_q * wg_rows;
    if (m_wg >= M || hk >= H_kv || sp >= n_splits) return;
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int sgl    = sg & 15;
    const int mine   = sg >> 4;
    const int nb     = nsg >> 4;
    const int gqa_n  = H_q / H_kv;
    const int m0     = m_wg + mine * 8;
    const int q_cnt  = clamp(M - m0, 0, 8);
    const int hvalid = (sgl < gqa_n) && (q_cnt > 0);
    const int hq     = hk * gqa_n + sgl;
    const float qk_scale = attn_scale * MG_LOG2E;

    const int pos0      = step_meta[0];
    const int is_tree   = step_meta[1];
    const int pos_min   = is_tree ? pos0 : (pos0 + m_wg);
    const int k_start_f = (swa_window > 0 && (pos_min + 1) > swa_window) ? (pos_min + 1 - swa_window) : 0;
    const int k_end     = pos0 + min(M, m_wg + wg_rows);
    const int t_lo      = k_start_f >> 4;
    const int t_hi      = (k_end - 1) >> 4;
    const int t_split   = pos0 >> 4;
    const int t_loop_hi = is_tree ? (t_split - 1) : t_hi;
    const int a0        = t_lo + (((sp - t_lo) % n_splits) + n_splits) % n_splits;
    const int n_tiles   = (a0 <= t_loop_hi) ? ((t_loop_hi - a0) / n_splits + 1) : 0;
    const int t_tail0   = t_split + (((sp - t_split) % n_splits) + n_splits) % n_splits;
    const int has_tail  = is_tree && (t_tail0 <= t_hi);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;
    const int max_depth = M - 1;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid && (n_tiles > 0 || has_tail)) {
        #define MGXM_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        MGXM_LOAD_Q_ROW(0) MGXM_LOAD_Q_ROW(1) MGXM_LOAD_Q_ROW(2) MGXM_LOAD_Q_ROW(3)
        MGXM_LOAD_Q_ROW(4) MGXM_LOAD_Q_ROW(5) MGXM_LOAD_Q_ROW(6) MGXM_LOAD_Q_ROW(7)
        #undef MGXM_LOAD_Q_ROW
    }

    uint8 kr = (uint8)(0u), vr = (uint8)(0u);
    const int kv_pitch = H_kv * 256;
    const int kv_rows  = (ring_cap > 0) ? min(ring_cap, k_end) : k_end;
    const int kv_x     = hk * 128 + (sgl & 7) * 16;
    const int is_k     = (sgl >= 8);

    #define MGXM_T0(J)    ((a0 + (J) * n_splits) << 4)
    #define MGXM_OWN(J)   ((nb == 1) || (((J) & 1) == mine))
    #define MGXM_FETCH(J) if ((J) < n_tiles && MGXM_OWN(J)) { \
        const int _sl = mgx_tile_slot(0, lane, MGXM_T0(J), k_end, ring_cap); \
        const int _y  = sub_group_broadcast(_sl, 0); \
        if (_y >= 0) { \
            if (is_k) { \
                kr = mgx_read_k16(K_cache, kv_pitch, kv_rows, kv_x, _y); \
                if (ring_cap > 0 && _y + 16 > ring_cap) kr |= mgx_read_k16(K_cache, kv_pitch, kv_rows, kv_x, _y - ring_cap); \
            } else { \
                vr = mgx_read_v16(V_cache, kv_pitch, kv_rows, kv_x, _y); \
                if (ring_cap > 0 && _y + 16 > ring_cap) vr |= mgx_read_v16(V_cache, kv_pitch, kv_rows, kv_x, _y - ring_cap); \
            } \
        } \
    }
    #define MGXM_PUT(J) if ((J) < n_tiles && MGXM_OWN(J)) { \
        if (is_k) intel_sub_group_block_write8(k_slm + ((J) & 1) * MGX_KT + (sgl & 7) * 128, kr); \
        else      intel_sub_group_block_write8(v_slm + ((J) & 1) * MGX_VT + (sgl & 7) * 128, vr); \
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    MGXM_FETCH(0) MGXM_PUT(0)
    MGXM_FETCH(1)
    for (int i = 0; i < n_tiles; ++i) {
        barrier(CLK_LOCAL_MEM_FENCE);
        MGXM_PUT(i + 1)
        MGXM_FETCH(i + 2)
        if (!hvalid) continue;
        const int cur = i & 1;
        const uint am = mgx_tile_mask_meta(lane, MGXM_T0(i), k_end, pos0, m0, q_cnt, swa_window, is_tree, max_depth, step_meta);
        float8 sc = (float8)(0.0f);
        local const uint* kb = k_slm + cur * MGX_KT;
        #define MGXM_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
        MGXM_QK(0) MGXM_QK(1) MGXM_QK(2) MGXM_QK(3) MGXM_QK(4) MGXM_QK(5) MGXM_QK(6) MGXM_QK(7)
        #undef MGXM_QK
        sc *= qk_scale;
        if (sub_group_ballot((am | inv_rows) != 0xFFu).x != 0u) {
            #define MGXM_MASK_ROW(R) sc.s##R = ((am >> (R)) & 1u) ? sc.s##R : -1e30f;
            MGXM_MASK_ROW(0) MGXM_MASK_ROW(1) MGXM_MASK_ROW(2) MGXM_MASK_ROW(3)
            MGXM_MASK_ROW(4) MGXM_MASK_ROW(5) MGXM_MASK_ROW(6) MGXM_MASK_ROW(7)
            #undef MGXM_MASK_ROW
        }
        const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                        (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
        if (sub_group_ballot(inc != 0).x != 0u) {
            float8 nm;
            nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
            nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
            nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
            nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
            const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
            m_max = nm;
            o0 *= al; o1 *= al; o2 *= al; o3 *= al;
            o4 *= al; o5 *= al; o6 *= al; o7 *= al;
            lp *= al;
        }
        const float8 p = native_exp2(sc - m_max);
        lp += p;
        const ushort8 ph = intel_convert_bfloat168_as_ushort8(p);
        const short8 pb = as_short8(ph);
        const short8 pl = as_short8(intel_convert_bfloat168_as_ushort8(p - as_float8(convert_uint8(ph) << 16)));
        local const uint* vb_ = v_slm + cur * MGX_VT;
        #define MGXM_PV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
            o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, _nvb, o##N); \
            o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, _nvb, o##N); }
        MGXM_PV(0) MGXM_PV(1) MGXM_PV(2) MGXM_PV(3) MGXM_PV(4) MGXM_PV(5) MGXM_PV(6) MGXM_PV(7)
        #undef MGXM_PV
    }
    #undef MGXM_PUT
    #undef MGXM_FETCH
    #undef MGXM_OWN
    #undef MGXM_T0

    if (has_tail) {
        const int x16 = sgl & 7;
        for (int t_tail = t_tail0; t_tail <= t_hi; t_tail += n_splits) {
            const int t0_tail = t_tail << 4;
            for (int r = 0; r < 8; ++r) {
                barrier(CLK_LOCAL_MEM_FENCE);
                const int gm = m0 + r;
                const int d_r = (r < q_cnt) ? step_meta[2 + gm] : -1;
                const int pos_r = pos0 + d_r;
                const bool row_live = (r < q_cnt) && (pos_r >= t0_tail);
                const int log_pos = t0_tail + lane;
                const bool ok = row_live && (log_pos <= pos_r) &&
                                (swa_window <= 0 || log_pos > pos_r - swa_window);
                if (row_live) {
                    int phys = -1;
                    if (ok) {
                        if (log_pos < pos0) {
                            phys = log_pos;
                        } else {
                            const int node = mgx_kth_bit((uint)step_meta[34 + gm], log_pos - pos0);
                            if (node >= 0) phys = pos0 + node;
                        }
                    }
                    const int sl = (phys >= 0) ? ((ring_cap > 0) ? (phys % ring_cap) : phys) : -1;
                    if (is_k) {
                        uint8 kt = (uint8)(0u);
                        if (sl >= 0) {
                            const global uint* kp = (const global uint*)(K_cache + ((size_t)sl * (size_t)H_kv + (size_t)hk) * 128ULL + (size_t)(x16 * 16));
                            kt = vload8(0, kp);
                        }
                        intel_sub_group_block_write8(k_slm + mine * MGX_KT + x16 * 128, kt);
                    } else {
                        uint8 vt = (uint8)(0u);
                        #define MGXM_TV2(P) { \
                            const int _s0 = sub_group_broadcast(sl, 2 * (P)); \
                            const int _s1 = sub_group_broadcast(sl, 2 * (P) + 1); \
                            const ushort _v0 = (_s0 >= 0) ? V_cache[((size_t)_s0 * (size_t)H_kv + (size_t)hk) * 128ULL + (size_t)(x16 * 16 + lane)] : (ushort)0; \
                            const ushort _v1 = (_s1 >= 0) ? V_cache[((size_t)_s1 * (size_t)H_kv + (size_t)hk) * 128ULL + (size_t)(x16 * 16 + lane)] : (ushort)0; \
                            vt.s##P = (uint)_v0 | ((uint)_v1 << 16); \
                        }
                        MGXM_TV2(0) MGXM_TV2(1) MGXM_TV2(2) MGXM_TV2(3)
                        MGXM_TV2(4) MGXM_TV2(5) MGXM_TV2(6) MGXM_TV2(7)
                        #undef MGXM_TV2
                        intel_sub_group_block_write8(v_slm + mine * MGX_VT + x16 * 128, vt);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (hvalid && row_live) {
                    const uint am = ok ? (1u << r) : 0u;
                    float8 sc = (float8)(0.0f);
                    local const uint* kb = k_slm + mine * MGX_KT;
                    #define MGXM_TQK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
                    MGXM_TQK(0) MGXM_TQK(1) MGXM_TQK(2) MGXM_TQK(3) MGXM_TQK(4) MGXM_TQK(5) MGXM_TQK(6) MGXM_TQK(7)
                    #undef MGXM_TQK
                    sc *= qk_scale;
                    #define MGXM_TMASK(R) sc.s##R = ((am >> (R)) & 1u) ? sc.s##R : -1e30f;
                    MGXM_TMASK(0) MGXM_TMASK(1) MGXM_TMASK(2) MGXM_TMASK(3)
                    MGXM_TMASK(4) MGXM_TMASK(5) MGXM_TMASK(6) MGXM_TMASK(7)
                    #undef MGXM_TMASK
                    const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                                    (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
                    if (sub_group_ballot(inc != 0).x != 0u) {
                        float8 nm;
                        nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                        nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                        nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                        nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                        const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
                        m_max = nm;
                        o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                        o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                        lp *= al;
                    }
                    const float8 p = native_exp2(sc - m_max);
                    lp += p;
                    const ushort8 ph = intel_convert_bfloat168_as_ushort8(p);
                    const short8 pb = as_short8(ph);
                    const short8 pl = as_short8(intel_convert_bfloat168_as_ushort8(p - as_float8(convert_uint8(ph) << 16)));
                    local const uint* vb_ = v_slm + mine * MGX_VT;
                    #define MGXM_TPV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
                        o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, _nvb, o##N); \
                        o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, _nvb, o##N); }
                    MGXM_TPV(0) MGXM_TPV(1) MGXM_TPV(2) MGXM_TPV(3) MGXM_TPV(4) MGXM_TPV(5) MGXM_TPV(6) MGXM_TPV(7)
                    #undef MGXM_TPV
                }
            }
        }
    }

    if (hvalid) {
        #define MGXM_STORE_PART(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const size_t _ps = ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp; \
            if (lane == 0) { part_m[_ps] = m_max.s##R * 0.6931471805599453f; part_l[_ps] = _nl; } \
            global float* _po = part_o + _ps * 128ULL + (size_t)lane; \
            _po[  0] = o0.s##R; _po[ 16] = o1.s##R; _po[ 32] = o2.s##R; _po[ 48] = o3.s##R; \
            _po[ 64] = o4.s##R; _po[ 80] = o5.s##R; _po[ 96] = o6.s##R; _po[112] = o7.s##R; \
        }
        MGXM_STORE_PART(0) MGXM_STORE_PART(1) MGXM_STORE_PART(2) MGXM_STORE_PART(3)
        MGXM_STORE_PART(4) MGXM_STORE_PART(5) MGXM_STORE_PART(6) MGXM_STORE_PART(7)
        #undef MGXM_STORE_PART
    }
}

#define MGX_DEFINE_SPLITKV_BF16_META(KNAME, WGS) \
__attribute__((reqd_work_group_size(WGS, 1, 1))) \
__attribute__((intel_reqd_sub_group_size(MG_SG))) \
kernel void KNAME( \
    const global ushort* restrict Q, \
    const global ushort* restrict K_cache, \
    const global ushort* restrict V_cache, \
    global float*        restrict part_m, \
    global float*        restrict part_l, \
    global float*        restrict part_o, \
    const global int*    restrict step_meta, \
    const int M, const int H_q, const int H_kv, \
    const int ring_cap, const int swa_window, \
    const float attn_scale, const int n_splits \
) { \
    local uint k_slm[2 * MGX_KT] __attribute__((aligned(64))); \
    local uint v_slm[2 * MGX_VT] __attribute__((aligned(64))); \
    mgx_bf16_splitkv_meta(Q, K_cache, V_cache, part_m, part_l, part_o, step_meta, \
                          M, H_q, H_kv, ring_cap, swa_window, attn_scale, n_splits, \
                          (int)get_group_id(0), (int)get_group_id(1), (int)get_group_id(2), (WGS) >> 4, k_slm, v_slm); \
}
MGX_DEFINE_SPLITKV_BF16_META(mg_gqa_splitkv_xmx_meta_d128, 256)
MGX_DEFINE_SPLITKV_BF16_META(mg_gqa_splitkv_xmx_r16_meta_d128, 512)

// Device-meta DFlash-2 bidirectional XMX Split-KV attention for L0 recorded graph replay.
// Grid: (H_kv, n_splits, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MG_SG)))
kernel void mg_dflash_bidir_attn_xmx_meta_d128(
    const global ushort* restrict Q,
    const global ushort* restrict K_ctx,
    const global ushort* restrict V_ctx,
    const global ushort* restrict K_blk,
    const global ushort* restrict V_blk,
    global float*        restrict part_m,
    global float*        restrict part_l,
    global float*        restrict part_o,
    const global int*    restrict df_meta,
    const int B, const int ring_cap,
    const int H_q, const int H_kv, const float attn_scale, const int n_splits
) {
    local uint k_slm[2 * MGX_KT] __attribute__((aligned(64)));
    local uint v_slm[2 * MGX_VT] __attribute__((aligned(64)));

    const int hk    = (int)get_group_id(0);
    const int sp    = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    if (hk >= H_kv || sp >= n_splits) return;
    const int ctx_len   = df_meta[1];
    const int ctx_start = df_meta[2];
    const int gqa_n = H_q / H_kv;
    const int n_rt  = (B + 7) >> 3;
    const bool hvalid = (sg < gqa_n * n_rt);
    const int hl    = sg % gqa_n;
    const int rt    = sg / gqa_n;
    const int hq    = hk * gqa_n + hl;
    const int r0    = rt * 8;
    const int q_cnt = hvalid ? min(8, B - r0) : 0;
    const ulong kv_tok = (ulong)H_kv * 128ULL;
    const int vp    = sg & 7;
    const int vh    = sg >> 3;
    const float qk_scale = attn_scale * MG_LOG2E;

    const int tot_keys = ctx_len + B;
    const int chunk    = (tot_keys + n_splits - 1) / n_splits;
    const int sp_start = sp * chunk;
    const int sp_end   = min(tot_keys, sp_start + chunk);
    const int n_tiles  = (sp_end > sp_start) ? ((sp_end - sp_start + 15) >> 4) : 0;
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid && n_tiles > 0) {
        #define DFXM_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(r0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        DFXM_LOAD_Q_ROW(0) DFXM_LOAD_Q_ROW(1) DFXM_LOAD_Q_ROW(2) DFXM_LOAD_Q_ROW(3)
        DFXM_LOAD_Q_ROW(4) DFXM_LOAD_Q_ROW(5) DFXM_LOAD_Q_ROW(6) DFXM_LOAD_Q_ROW(7)
        #undef DFXM_LOAD_Q_ROW
    }

    uint4   kr = (uint4)(0u);
    ushort4 va = (ushort4)(0), vb = (ushort4)(0);
    const global ushort* kc_ctx = K_ctx + (size_t)hk * 128ULL + (size_t)sg * 8ULL;
    const global ushort* kc_blk = K_blk + (size_t)hk * 128ULL + (size_t)sg * 8ULL;
    const global ushort* vc_ctx = V_ctx + (size_t)hk * 128ULL + (size_t)vh * 64ULL;
    const global ushort* vc_blk = V_blk + (size_t)hk * 128ULL + (size_t)vh * 64ULL;

    #define DFXM_SLOT(J) ({ const int _ix = sp_start + (J) * 16 + lane; \
        (_ix >= sp_end) ? -1 : ((_ix < ctx_len) ? ((ring_cap > 0) ? ((ctx_start + _ix) % ring_cap) : (ctx_start + _ix)) \
                                                : (-2 - (_ix - ctx_len))); })
    #define DFXM_MASK(J) ((sp_start + (J) * 16 + lane < sp_end) ? 0xFFu : 0u)
    #define DFXM_LOAD_K(SL) { \
        if ((SL) >= 0) kr = vload4(0, (const global uint*)(kc_ctx + (ulong)(uint)(SL) * kv_tok)); \
        else if ((SL) <= -2) kr = vload4(0, (const global uint*)(kc_blk + (ulong)(uint)(-2 - (SL)) * kv_tok)); \
    }
    #define DFXM_RD_V(NT) (((NT) >= 0) ? intel_sub_group_block_read_us4(vc_ctx + (ulong)(uint)(NT) * kv_tok) : \
                           (((NT) <= -2) ? intel_sub_group_block_read_us4(vc_blk + (ulong)(uint)(-2 - (NT)) * kv_tok) : (ushort4)(0)))
    #define DFXM_LOAD_V(SL) { \
        const int _nta = sub_group_broadcast((SL), 2 * vp); \
        const int _ntb = sub_group_broadcast((SL), 2 * vp + 1); \
        va = DFXM_RD_V(_nta); \
        vb = DFXM_RD_V(_ntb); \
    }
    #define DFXM_STORE_K(Bf) intel_sub_group_block_write4(k_slm + (Bf) * MGX_KT + sg * 64, kr);
    #define DFXM_STORE_V(Bf) { \
        local uint* _nvs = v_slm + (Bf) * MGX_VT + vh * 512 + vp * 16; \
        intel_sub_group_block_write(_nvs +   0, as_uint((ushort2)(va.s0, vb.s0))); \
        intel_sub_group_block_write(_nvs + 128, as_uint((ushort2)(va.s1, vb.s1))); \
        intel_sub_group_block_write(_nvs + 256, as_uint((ushort2)(va.s2, vb.s2))); \
        intel_sub_group_block_write(_nvs + 384, as_uint((ushort2)(va.s3, vb.s3))); \
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    if (n_tiles > 0) {
        int s0 = DFXM_SLOT(0), s1 = DFXM_SLOT(1), s2 = DFXM_SLOT(2), s3 = DFXM_SLOT(3);
        uint am0 = DFXM_MASK(0), am1 = DFXM_MASK(1), am2 = DFXM_MASK(2), am3 = DFXM_MASK(3);
        DFXM_LOAD_K(s0); DFXM_STORE_K(0);
        DFXM_LOAD_K(s1); DFXM_STORE_K(1);
        DFXM_LOAD_V(s0); DFXM_STORE_V(0);
        DFXM_LOAD_K(s2);
        DFXM_LOAD_V(s1);
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int i = 0; i < n_tiles; ++i) {
            const int cur = i & 1;
            float8 sc = (float8)(0.0f);
            if (hvalid) {
                local const uint* kb = k_slm + cur * MGX_KT;
                #define DFXM_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
                DFXM_QK(0) DFXM_QK(1) DFXM_QK(2) DFXM_QK(3) DFXM_QK(4) DFXM_QK(5) DFXM_QK(6) DFXM_QK(7)
                #undef DFXM_QK
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            DFXM_STORE_K(cur);
            DFXM_LOAD_K(s3);
            DFXM_STORE_V(cur ^ 1);
            DFXM_LOAD_V(s2);
            if (hvalid) {
                sc *= qk_scale;
                if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                    #define DFXM_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                    DFXM_MASK_ROW(0) DFXM_MASK_ROW(1) DFXM_MASK_ROW(2) DFXM_MASK_ROW(3)
                    DFXM_MASK_ROW(4) DFXM_MASK_ROW(5) DFXM_MASK_ROW(6) DFXM_MASK_ROW(7)
                    #undef DFXM_MASK_ROW
                }
                const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                                (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
                if (sub_group_ballot(inc != 0).x != 0u) {
                    float8 nm;
                    nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                    nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                    nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                    nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                    const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
                    m_max = nm;
                    o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                    o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                    lp *= al;
                }
                const float8 p = native_exp2(sc - m_max);
                lp += p;
                const ushort8 ph = intel_convert_bfloat168_as_ushort8(p);
                const short8 pb = as_short8(ph);
                const short8 pl = as_short8(intel_convert_bfloat168_as_ushort8(p - as_float8(convert_uint8(ph) << 16)));
                local const uint* vb_ = v_slm + cur * MGX_VT;
                #define DFXM_PV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
                    o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, _nvb, o##N); \
                    o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, _nvb, o##N); }
                DFXM_PV(0) DFXM_PV(1) DFXM_PV(2) DFXM_PV(3) DFXM_PV(4) DFXM_PV(5) DFXM_PV(6) DFXM_PV(7)
                #undef DFXM_PV
            }
            am0 = am1; am1 = am2; am2 = am3;
            s2 = s3;
            s3 = DFXM_SLOT(i + 4);
            am3 = DFXM_MASK(i + 4);
        }
    }
    #undef DFXM_MASK
    #undef DFXM_SLOT
    #undef DFXM_STORE_V
    #undef DFXM_STORE_K
    #undef DFXM_LOAD_V
    #undef DFXM_RD_V
    #undef DFXM_LOAD_K

    if (hvalid) {
        #define DFXM_STORE_PART(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const size_t _ps = ((size_t)(r0 + (R)) * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp; \
            if (lane == 0) { part_m[_ps] = m_max.s##R * 0.6931471805599453f; part_l[_ps] = _nl; } \
            global float* _po = part_o + _ps * 128ULL + (size_t)lane; \
            _po[  0] = o0.s##R; _po[ 16] = o1.s##R; _po[ 32] = o2.s##R; _po[ 48] = o3.s##R; \
            _po[ 64] = o4.s##R; _po[ 80] = o5.s##R; _po[ 96] = o6.s##R; _po[112] = o7.s##R; \
        }
        DFXM_STORE_PART(0) DFXM_STORE_PART(1) DFXM_STORE_PART(2) DFXM_STORE_PART(3)
        DFXM_STORE_PART(4) DFXM_STORE_PART(5) DFXM_STORE_PART(6) DFXM_STORE_PART(7)
        #undef DFXM_STORE_PART
    }
}

__attribute__((always_inline))
void mgx_q4_splitkv_meta(
    const global ushort* restrict Q,
    const global uchar* restrict K_q4, const global half* restrict K_sc, const global half* restrict K_off,
    const global uchar* restrict V_q4, const global half* restrict V_sc, const global half* restrict V_off,
    global float* restrict part_m, global float* restrict part_l, global float* restrict part_o,
    const global int* restrict step_meta,
    const int M, const int H_q, const int H_kv, const float attn_scale,
    const int n_splits, const int wg_q, const int hk, const int sp, const int nsg,
    local uint* k_slm, local uint* v_slm
) {
    const int wg_rows = nsg >> 1;
    const int m_wg    = wg_q * wg_rows;
    if (m_wg >= M || hk >= H_kv || sp >= n_splits) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int gqa_n = H_q / H_kv;
    const int m0    = m_wg + (sg >> 4) * 8;
    const int q_cnt = clamp(M - m0, 0, 8);
    const int hvalid = ((sg & 15) < gqa_n) && (q_cnt > 0);
    const int hq    = hk * gqa_n + (sg & 15);
    const float qk_scale = attn_scale * MG_LOG2E;

    const int pos0      = step_meta[0];
    const int is_tree   = step_meta[1];
    const int k_end     = pos0 + min(M, m_wg + wg_rows);
    const int t_hi      = (k_end - 1) >> 4;
    const int t_split   = pos0 >> 4;
    const int t_loop_hi = is_tree ? (t_split - 1) : t_hi;
    const int a0        = sp;
    const int n_tiles   = (a0 <= t_loop_hi) ? ((t_loop_hi - a0) / n_splits + 1) : 0;
    const int t_tail0   = t_split + (((sp - t_split) % n_splits) + n_splits) % n_splits;
    const int has_tail  = is_tree && (t_tail0 <= t_hi);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid && (n_tiles > 0 || has_tail)) {
        #define MGXQM_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(Q + ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * 128ULL); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        MGXQM_LOAD_Q_ROW(0) MGXQM_LOAD_Q_ROW(1) MGXQM_LOAD_Q_ROW(2) MGXQM_LOAD_Q_ROW(3)
        MGXQM_LOAD_Q_ROW(4) MGXQM_LOAD_Q_ROW(5) MGXQM_LOAD_Q_ROW(6) MGXQM_LOAD_Q_ROW(7)
        #undef MGXQM_LOAD_Q_ROW
    }

    const int nb   = nsg >> 4;
    const int x16  = sg & 7;
    const int is_k = (sg >> 3) & 1;
    const int mine = sg >> 4;
    mgx_q4_raw raw = {0u, 0u, 0.0f, 0.0f};
    #define MGXQM_T0(J)    ((a0 + (J) * n_splits) << 4)
    #define MGXQM_OWN(J)   ((nb == 1) || (((J) & 1) == mine))
    #define MGXQM_FETCH(J) if ((J) < n_tiles && MGXQM_OWN(J)) { \
        if (is_k) raw = mgx_q4_fetch(K_q4, K_sc, K_off, x16, hk, H_kv, MGXQM_T0(J), k_end, lane); \
        else      raw = mgx_q4_fetch(V_q4, V_sc, V_off, x16, hk, H_kv, MGXQM_T0(J), k_end, lane); \
    }
    #define MGXQM_PUT(J) if ((J) < n_tiles && MGXQM_OWN(J)) { \
        if (is_k) intel_sub_group_block_write8(k_slm + ((J) & 1) * MGX_KT + x16 * 128, mgx_q4_k_tile(raw)); \
        else      intel_sub_group_block_write8(v_slm + ((J) & 1) * MGX_VT + x16 * 128, mgx_q4_v_tile(raw, lane)); \
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    MGXQM_FETCH(0) MGXQM_PUT(0)
    MGXQM_FETCH(1)
    for (int i = 0; i < n_tiles; ++i) {
        barrier(CLK_LOCAL_MEM_FENCE);
        MGXQM_PUT(i + 1)
        MGXQM_FETCH(i + 2)
        if (!hvalid) continue;
        const int cur = i & 1;
        const uint am = mgx_tile_mask_meta(lane, MGXQM_T0(i), k_end, pos0, m0, q_cnt, 0, is_tree, 0, step_meta);
        float8 sc = (float8)(0.0f);
        local const uint* kb = k_slm + cur * MGX_KT;
        #define MGXQM_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
        MGXQM_QK(0) MGXQM_QK(1) MGXQM_QK(2) MGXQM_QK(3) MGXQM_QK(4) MGXQM_QK(5) MGXQM_QK(6) MGXQM_QK(7)
        #undef MGXQM_QK
        sc *= qk_scale;
        if (sub_group_ballot((am | inv_rows) != 0xFFu).x != 0u) {
            #define MGXQM_MASK_ROW(R) sc.s##R = ((am >> (R)) & 1u) ? sc.s##R : -1e30f;
            MGXQM_MASK_ROW(0) MGXQM_MASK_ROW(1) MGXQM_MASK_ROW(2) MGXQM_MASK_ROW(3)
            MGXQM_MASK_ROW(4) MGXQM_MASK_ROW(5) MGXQM_MASK_ROW(6) MGXQM_MASK_ROW(7)
            #undef MGXQM_MASK_ROW
        }
        const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                        (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
        if (sub_group_ballot(inc != 0).x != 0u) {
            float8 nm;
            nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
            nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
            nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
            nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
            const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
            m_max = nm;
            o0 *= al; o1 *= al; o2 *= al; o3 *= al;
            o4 *= al; o5 *= al; o6 *= al; o7 *= al;
            lp *= al;
        }
        const float8 p = native_exp2(sc - m_max);
        lp += p;
        const short8 ph = as_short8(convert_half8(p * 0x1.0p14f));
        local const uint* vb_ = v_slm + cur * MGX_VT;
        #define MGXQM_PV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
            o##N = intel_sub_group_f16_f16_matrix_mad_k16(ph, _nvb, o##N); }
        MGXQM_PV(0) MGXQM_PV(1) MGXQM_PV(2) MGXQM_PV(3) MGXQM_PV(4) MGXQM_PV(5) MGXQM_PV(6) MGXQM_PV(7)
        #undef MGXQM_PV
    }
    #undef MGXQM_PUT
    #undef MGXQM_FETCH
    #undef MGXQM_OWN
    #undef MGXQM_T0

    if (has_tail) {
        for (int t_tail = t_tail0; t_tail <= t_hi; t_tail += n_splits) {
            const int t0_tail = t_tail << 4;
            for (int r = 0; r < 8; ++r) {
                barrier(CLK_LOCAL_MEM_FENCE);
                const int gm = m0 + r;
                const int d_r = (r < q_cnt) ? step_meta[2 + gm] : -1;
                const int pos_r = pos0 + d_r;
                const bool row_live = (r < q_cnt) && (pos_r >= t0_tail);
                const int log_pos = t0_tail + lane;
                const bool ok = row_live && (log_pos <= pos_r);
                if (row_live) {
                    int phys = -1;
                    if (ok) {
                        if (log_pos < pos0) {
                            phys = log_pos;
                        } else {
                            const int node = mgx_kth_bit((uint)step_meta[34 + gm], log_pos - pos0);
                            if (node >= 0) phys = pos0 + node;
                        }
                    }
                    if (is_k) {
                        const mgx_q4_raw rt = mgx_q4_gather(K_q4, K_sc, K_off, x16, hk, H_kv, phys);
                        intel_sub_group_block_write8(k_slm + mine * MGX_KT + x16 * 128, mgx_q4_k_tile(rt));
                    } else {
                        const mgx_q4_raw rt = mgx_q4_gather(V_q4, V_sc, V_off, x16, hk, H_kv, phys);
                        intel_sub_group_block_write8(v_slm + mine * MGX_VT + x16 * 128, mgx_q4_v_tile(rt, lane));
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (hvalid && row_live) {
                    const uint am = ok ? (1u << r) : 0u;
                    float8 sc = (float8)(0.0f);
                    local const uint* kb = k_slm + mine * MGX_KT;
                    #define MGXQM_TQK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
                    MGXQM_TQK(0) MGXQM_TQK(1) MGXQM_TQK(2) MGXQM_TQK(3) MGXQM_TQK(4) MGXQM_TQK(5) MGXQM_TQK(6) MGXQM_TQK(7)
                    #undef MGXQM_TQK
                    sc *= qk_scale;
                    #define MGXQM_TMASK(R) sc.s##R = ((am >> (R)) & 1u) ? sc.s##R : -1e30f;
                    MGXQM_TMASK(0) MGXQM_TMASK(1) MGXQM_TMASK(2) MGXQM_TMASK(3)
                    MGXQM_TMASK(4) MGXQM_TMASK(5) MGXQM_TMASK(6) MGXQM_TMASK(7)
                    #undef MGXQM_TMASK
                    const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                                    (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
                    if (sub_group_ballot(inc != 0).x != 0u) {
                        float8 nm;
                        nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                        nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                        nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                        nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                        const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
                        m_max = nm;
                        o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                        o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                        lp *= al;
                    }
                    const float8 p = native_exp2(sc - m_max);
                    lp += p;
                    const short8 ph = as_short8(convert_half8(p * 0x1.0p14f));
                    local const uint* vb_ = v_slm + mine * MGX_VT;
                    #define MGXQM_TPV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
                        o##N = intel_sub_group_f16_f16_matrix_mad_k16(ph, _nvb, o##N); }
                    MGXQM_TPV(0) MGXQM_TPV(1) MGXQM_TPV(2) MGXQM_TPV(3) MGXQM_TPV(4) MGXQM_TPV(5) MGXQM_TPV(6) MGXQM_TPV(7)
                    #undef MGXQM_TPV
                }
            }
        }
    }

    if (!hvalid) return;
    o0 *= 0x1.0p-14f; o1 *= 0x1.0p-14f; o2 *= 0x1.0p-14f; o3 *= 0x1.0p-14f;
    o4 *= 0x1.0p-14f; o5 *= 0x1.0p-14f; o6 *= 0x1.0p-14f; o7 *= 0x1.0p-14f;
    #define MGXQM_STORE_PART(R) if ((R) < q_cnt) { \
        const float _nl = sub_group_reduce_add(lp.s##R); \
        const size_t _ps = ((size_t)(m0 + (R)) * (size_t)H_q + (size_t)hq) * (size_t)n_splits + (size_t)sp; \
        if (lane == 0) { part_m[_ps] = m_max.s##R * 0.6931471805599453f; part_l[_ps] = _nl; } \
        global float* _po = part_o + _ps * 128ULL + (size_t)lane; \
        _po[  0] = o0.s##R; _po[ 16] = o1.s##R; _po[ 32] = o2.s##R; _po[ 48] = o3.s##R; \
        _po[ 64] = o4.s##R; _po[ 80] = o5.s##R; _po[ 96] = o6.s##R; _po[112] = o7.s##R; \
    }
    MGXQM_STORE_PART(0) MGXQM_STORE_PART(1) MGXQM_STORE_PART(2) MGXQM_STORE_PART(3)
    MGXQM_STORE_PART(4) MGXQM_STORE_PART(5) MGXQM_STORE_PART(6) MGXQM_STORE_PART(7)
    #undef MGXQM_STORE_PART
}

#define MGX_DEFINE_SPLITKV_Q4_META(KNAME, WGS) \
__attribute__((reqd_work_group_size(WGS, 1, 1))) \
__attribute__((intel_reqd_sub_group_size(MG_SG))) \
kernel void KNAME( \
    const global ushort* restrict Q, \
    const global uchar*  restrict K_q4, const global half* restrict K_sc, const global half* restrict K_off, \
    const global uchar*  restrict V_q4, const global half* restrict V_sc, const global half* restrict V_off, \
    global float*        restrict part_m, global float* restrict part_l, global float* restrict part_o, \
    const global int*    restrict step_meta, \
    const int M, const int H_q, const int H_kv, const float attn_scale, const int n_splits \
) { \
    local uint k_slm[2 * MGX_KT] __attribute__((aligned(64))); \
    local uint v_slm[2 * MGX_VT] __attribute__((aligned(64))); \
    mgx_q4_splitkv_meta(Q, K_q4, K_sc, K_off, V_q4, V_sc, V_off, part_m, part_l, part_o, step_meta, \
                        M, H_q, H_kv, attn_scale, n_splits, \
                        (int)get_group_id(0), (int)get_group_id(1), (int)get_group_id(2), (WGS) >> 4, k_slm, v_slm); \
}
MGX_DEFINE_SPLITKV_Q4_META(mg_gqa_splitkv_q4_xmx_meta_d128, 256)
MGX_DEFINE_SPLITKV_Q4_META(mg_gqa_splitkv_q4_xmx_r16_meta_d128, 512)

#endif // !MG_DECODE128_ONLY
