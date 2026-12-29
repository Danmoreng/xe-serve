// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifdef cl_ext_float_atomics
#pragma OPENCL EXTENSION cl_ext_float_atomics : enable
#endif

// ============================================================================================================
// NemoChonk / Mistral 5 Xe2 kernels (bmg_g21 / bmg_g31, hard 0 B spill gate).
// Covers both Nano 95B-A7B and Flash 422B-A24B architectures:
//   * 3-stream Wide Residual (init, read+RMSNorm, fused write+read+RMSNorm)
//   * Row-invariant BF16 XMX GEMM (M=1..N identical DPAS reduction order -> ndiff=0 for serial vs MTP verify)
//   * FP8 e4m3 (1x32 ue8m0) GEMV + XMX GEMM for qscale_weight layers
//   * Gated DeltaProduct (GDP): causal conv1d+SiLU, register-resident H=3 Householder recurrence, gated group RMSNorm
//   * Clamped Squared-ReLU: relu(scale * tanh(x / scale))^2
//   * Shortcut Latent MXFP4 (e2m1 + 1x32 ue8m0) MoE: sigmoid+bias top-k router, fused w1+clamped_relu2, w2, reduce+RMSNorm
//   * DSA Sparse MQA (head_dim=256, n_kv_heads=1, NoPE): 528B FP8 KV store/attn, BF16 MTP KV store/attn,
//     FP8 Lightning Indexer (LayerNorm + ReLU(q.k)*w + causal top-k)
//   * EP-2 FP32/BF16 peer-reduce + 2-stage vocab argmax
// ============================================================================================================

#include "xe2_common.h"

#define NC_SG 16

inline float nc_bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort nc_f2bf(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float nc_bfr(float f) { return nc_bf2f(nc_f2bf(f)); }
inline float nc_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float nc_silu(float x) { return x / (1.0f + exp(-x)); }
inline float nc_softplus(float x) { return x <= 20.0f ? log(1.0f + exp(x)) : x; }

// Exact OCP E2M1 (4-bit) -> fp32 unscaled (2^-14 * val) and full value.
// Folding * 16384.0f into the block UE8M0 scale gives 0-ULP identical FP32 math with 16 fewer fmuls per block!
inline float nc_e2m1_raw(uint c) {
    ushort h = (ushort)(((c & 7u) << 9) | ((c & 8u) << 12));
    return convert_float(as_half(h));
}
inline half8 nc_e2m1_u32_to_h8(uint w) { return xe2_e2m1_u32_to_h8(w); }
inline float8 nc_e2m1_u32_to_f8(uint w) { return convert_float8(nc_e2m1_u32_to_h8(w)); }
inline float nc_e2m1_to_f(uint c) { return nc_e2m1_raw(c) * 16384.0f; }
// Exact FP8 E4M3FN (8-bit) -> fp32 unscaled (2^-8 * val) and full value.
inline float nc_e4m3_raw(uint c) {
    ushort h = (ushort)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
    return convert_float(as_half(h));
}
inline half8 nc_e4m3_u32x2_to_h8(uint w0, uint w1) { return xe2_e4m3_u32x2_to_h8(w0, w1); }
inline float8 nc_e4m3_u32x2_to_f8(uint w0, uint w1) { return convert_float8(nc_e4m3_u32x2_to_h8(w0, w1)); }
inline float nc_e4m3_to_f(uint c) { return nc_e4m3_raw(c) * 256.0f; }
// Exact UE8M0 -> 2^(c - 127)
inline float nc_e8m0_to_f(uint c) { return c == 0u ? 0x1p-127f : as_float((c & 0xFFu) << 23); }

// Upward power-of-two scale matching Triton's ((bits + 0x7FFFFF) & 0x7F800000)
inline float nc_pow2_ceil(float v) {
    if (v <= 0.0f) return 0.0f;
    uint bits = (as_uint(v) + 0x007FFFFFu) & 0x7F800000u;
    return as_float(bits);
}

// fp32 -> e4m3fn (round-to-nearest-even, clamped to [-448, 448])
inline uchar nc_f_to_e4m3(float x) {
    uint sign = (as_uint(x) >> 24) & 0x80u;
    float a = fabs(x);
    if (a > 448.0f) a = 448.0f;
    if (a < 0x1p-6f) {
        uint m = (uint)rint(a * 512.0f);
        return (uchar)(sign | m);
    }
    uint b = as_uint(a);
    uint r = (b + 0x7FFFFu + ((b >> 20) & 1u)) & 0xFFF00000u;
    uint e = (r >> 23) - 120u;
    return (uchar)(sign | (e << 3) | ((r >> 20) & 7u));
}

// Fast exact E4M3FN byte * 2^(e8-127) -> BF16 bits: normal FP8 uses 2 integer ops (0 fp16/fp32/fmul!).
inline uint nc_e4m3_to_bf16_u16(uint b, uint e8_bias, float sc256) {
    if ((b & 0x78u) != 0u) {
        return ((b & 0x80u) << 8) | (e8_bias + ((b & 0x7Fu) << 4));
    }
    if ((b & 7u) == 0u) return 0u;
    return as_uint(nc_e4m3_raw(b) * sc256) >> 16;
}

// Unpack 4 E4M3FN bytes * 2^(e8-127) -> 2 packed uints of BF16 pairs (exact: E4M3 has 3 mantissa bits <= 7 in BF16!).
inline uint2 nc_fp8_u32_to_bf16x4(uint v, uint e8, float sc256) {
    if (e8 >= 8u && e8 <= 246u) {
        const uint eb = (e8 - 7u) << 7;
        uint b0 = nc_e4m3_to_bf16_u16(v & 0xFFu, eb, sc256);
        uint b1 = nc_e4m3_to_bf16_u16((v >> 8) & 0xFFu, eb, sc256);
        uint b2 = nc_e4m3_to_bf16_u16((v >> 16) & 0xFFu, eb, sc256);
        uint b3 = nc_e4m3_to_bf16_u16((v >> 24) & 0xFFu, eb, sc256);
        return (uint2)(b0 | (b1 << 16), b2 | (b3 << 16));
    }
    uint u0 = as_uint(nc_e4m3_raw(v & 0xFFu) * sc256);
    uint u1 = as_uint(nc_e4m3_raw((v >> 8) & 0xFFu) * sc256);
    uint u2 = as_uint(nc_e4m3_raw((v >> 16) & 0xFFu) * sc256);
    uint u3 = as_uint(nc_e4m3_raw((v >> 24) & 0xFFu) * sc256);
    return (uint2)((u0 >> 16) | (u1 & 0xFFFF0000u), (u2 >> 16) | (u3 & 0xFFFF0000u));
}

// Branchless 0-ULP exact E4M3FN[8] * power-of-two scale (sc256 = scale * 256.0f) -> 4 packed uints of BF16 pairs.
// Since E4M3FN has <=3 mantissa bits and scale is a power of two (nc_pow2_ceil), the low 16 bits of FP32 are identically 0.
inline uint4 nc_fp8_u32x2_to_bf16x8(uint w0, uint w1, float sc256) {
    const uint8 u = as_uint8(convert_float8(nc_e4m3_u32x2_to_h8(w0, w1)) * sc256);
    return (uint4)(
        (u.s0 >> 16) | (u.s1 & 0xFFFF0000u),
        (u.s2 >> 16) | (u.s3 & 0xFFFF0000u),
        (u.s4 >> 16) | (u.s5 & 0xFFFF0000u),
        (u.s6 >> 16) | (u.s7 & 0xFFFF0000u));
}

// Branchless exact E2M1 nibble * 2^(e8-127) -> BF16 bits in 4 integer ops (0 branches, 0 fp16/fp32/fmul!).
inline uint nc_e2m1_to_bf16_u16(uint c, uint bf_base) {
    uint mag = c & 7u;
    uint nz = (mag != 0u) ? 0xFFFFu : 0u;
    int off = ((int)mag - 2 - (int)(mag == 1u)) << 6;
    return nz & (((c & 8u) << 12) | ((bf_base + (uint)off) & 0x7FFFu));
}

// Fast branchless unpack of 8 E2M1 nibbles in 1 uint * 2^(e8-127) -> 4 packed uints of BF16 pairs.
inline uint4 nc_e2m1_u32_to_bf16x8_fast(uint v, uint e8) {
    if (e8 >= 1u && e8 <= 252u) {
        const uint bf_base = e8 << 7;
        uint b0 = nc_e2m1_to_bf16_u16(v & 15u, bf_base);
        uint b1 = nc_e2m1_to_bf16_u16((v >> 4) & 15u, bf_base);
        uint b2 = nc_e2m1_to_bf16_u16((v >> 8) & 15u, bf_base);
        uint b3 = nc_e2m1_to_bf16_u16((v >> 12) & 15u, bf_base);
        uint b4 = nc_e2m1_to_bf16_u16((v >> 16) & 15u, bf_base);
        uint b5 = nc_e2m1_to_bf16_u16((v >> 20) & 15u, bf_base);
        uint b6 = nc_e2m1_to_bf16_u16((v >> 24) & 15u, bf_base);
        uint b7 = nc_e2m1_to_bf16_u16((v >> 28) & 15u, bf_base);
        return (uint4)(b0 | (b1 << 16), b2 | (b3 << 16), b4 | (b5 << 16), b6 | (b7 << 16));
    }
    const float sc16k = nc_e8m0_to_f(e8) * 16384.0f;
    uint u0 = as_uint(nc_e2m1_raw(v & 15u) * sc16k);
    uint u1 = as_uint(nc_e2m1_raw((v >> 4) & 15u) * sc16k);
    uint u2 = as_uint(nc_e2m1_raw((v >> 8) & 15u) * sc16k);
    uint u3 = as_uint(nc_e2m1_raw((v >> 12) & 15u) * sc16k);
    uint u4 = as_uint(nc_e2m1_raw((v >> 16) & 15u) * sc16k);
    uint u5 = as_uint(nc_e2m1_raw((v >> 20) & 15u) * sc16k);
    uint u6 = as_uint(nc_e2m1_raw((v >> 24) & 15u) * sc16k);
    uint u7 = as_uint(nc_e2m1_raw((v >> 28) & 15u) * sc16k);
    return (uint4)((u0 >> 16) | (u1 & 0xFFFF0000u),
                   (u2 >> 16) | (u3 & 0xFFFF0000u),
                   (u4 >> 16) | (u5 & 0xFFFF0000u),
                   (u6 >> 16) | (u7 & 0xFFFF0000u));
}

// Fast exact-to-BF16 unpack of 32 MXFP4 E2M1 nibbles * 2^(ea-127) directly into SLM using hardware FP16->FP32
// conversion and a hoisted UE8M0 exponent scale (exact for ea in [0, 240], including ea=0 -> 2^-113 normal FP32).
inline void nc_deq32_f16_to_slm(uint4 qa, uint ea, local uint* d0, local uint* d1) {
    if (ea <= 240u) {
        const float sc = as_float((ea + 14u) << 23);
        #define NC_DEQ8_F16(Q, D, OFF) { \
            float8 f_ = nc_e2m1_u32_to_f8(Q) * sc; \
            (D)[((OFF) + 0) * 16] = (as_uint(f_.s0) >> 16) | (as_uint(f_.s1) & 0xFFFF0000u); \
            (D)[((OFF) + 1) * 16] = (as_uint(f_.s2) >> 16) | (as_uint(f_.s3) & 0xFFFF0000u); \
            (D)[((OFF) + 2) * 16] = (as_uint(f_.s4) >> 16) | (as_uint(f_.s5) & 0xFFFF0000u); \
            (D)[((OFF) + 3) * 16] = (as_uint(f_.s6) >> 16) | (as_uint(f_.s7) & 0xFFFF0000u); \
        }
        NC_DEQ8_F16(qa.x, d0, 0);
        NC_DEQ8_F16(qa.y, d0, 4);
        NC_DEQ8_F16(qa.z, d1, 0);
        NC_DEQ8_F16(qa.w, d1, 4);
        #undef NC_DEQ8_F16
    } else {
        { const uint4 u = nc_e2m1_u32_to_bf16x8_fast(qa.x, ea); d0[0*16] = u.x; d0[1*16] = u.y; d0[2*16] = u.z; d0[3*16] = u.w; }
        { const uint4 u = nc_e2m1_u32_to_bf16x8_fast(qa.y, ea); d0[4*16] = u.x; d0[5*16] = u.y; d0[6*16] = u.z; d0[7*16] = u.w; }
        { const uint4 u = nc_e2m1_u32_to_bf16x8_fast(qa.z, ea); d1[0*16] = u.x; d1[1*16] = u.y; d1[2*16] = u.z; d1[3*16] = u.w; }
        { const uint4 u = nc_e2m1_u32_to_bf16x8_fast(qa.w, ea); d1[4*16] = u.x; d1[5*16] = u.y; d1[6*16] = u.z; d1[7*16] = u.w; }
    }
}

// Exact 2 * E2M1 nibble -> signed int8 byte in {-12,-8,-6,-4,-3,-2,-1,0,+1,+2,+3,+4,+6,+8,+12} (ZERO quant error!).
// Carry-free 4-lane SWAR: nibbles in bits [3:0], [11:8], [19:16], [27:24] -> signed int8 bytes.
inline uint nc_e2m1_swar4_to_i8x4(uint nib) {
    const uint e    = (nib >> 1) & 0x03030303u;
    const uint m    = nib & 0x01010101u;
    const uint nz   = (e | (e >> 1)) & 0x01010101u;
    const uint mant = (nz << 1) + m;
    const uint sh   = e - nz;
    const uint s1   = sh & 0x01010101u;
    const uint s2   = (sh >> 1) & 0x01010101u;
    const uint m1   = (s1 << 8) - s1;
    const uint m2   = (s2 << 8) - s2;
    uint mag        = mant + (mant & m1);
    mag             = (mag & ~m2) | ((mag & m2) << 2);
    const uint sbit = (nib >> 3) & 0x01010101u;
    const uint sb   = (sbit << 8) - sbit;
    const uint x    = mag ^ sb;
    return ((x & 0x7F7F7F7Fu) + sbit) ^ (x & 0x80808080u);
}

inline uint2 nc_e2m1_u32_to_i8x8(uint v) {
    const uint e4 = nc_e2m1_swar4_to_i8x4(v & 0x0F0F0F0Fu);
    const uint o4 = nc_e2m1_swar4_to_i8x4((v >> 4) & 0x0F0F0F0Fu);
    const uint lo = (e4 & 0x000000FFu)
                  | ((o4 & 0x000000FFu) << 8)
                  | ((e4 & 0x0000FF00u) << 8)
                  | ((o4 & 0x0000FF00u) << 16);
    const uint hi = ((e4 >> 16) & 0x000000FFu)
                  | ((o4 >> 8)  & 0x0000FF00u)
                  | ((e4 >> 8)  & 0x00FF0000u)
                  | (o4         & 0xFF000000u);
    return (uint2)(lo, hi);
}

// Branchless exact-to-BF16 clamped ReLU^2: avoids SIMD16 branch divergence so Xe2 overlaps native_exp2/native_recip
// across unrolled epilogue lanes. Clamping z <= 9.0f keeps exp2 finite (~6.6e7 -> exact-to-BF16 1.0f); fmax(NaN,0)=0.
inline ushort nc_clamped_relu2_fast(float v, float clamp_scale, float inv_clamp_scale) {
    const float z = fmin(fmax(v, 0.0f) * inv_clamp_scale, 9.0f);
    const float t = 1.0f - 2.0f * native_recip(native_exp2(2.8853900818f * z) + 1.0f);
    const float c = nc_bfr(clamp_scale * t);
    return nc_f2bf(c * c);
}

// ------------------------------------------------------------------------------------------------------------
// 1. Wide Residual (3 streams) + RMSNorm + LayerNorm
// ------------------------------------------------------------------------------------------------------------

// Copy token embeddings [M, D] into 3 residual streams [M, 3, D].
// Grid: (ceil(M*D/256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_init_bf16(
    global const ushort* restrict emb,
    global ushort*       restrict streams,
    const int M, const int D
) {
    long idx = (long)get_global_id(0);
    long tot = (long)M * D;
    if (idx >= tot) return;
    long m = idx / D;
    long d = idx - m * D;
    ushort v = emb[idx];
    long base = m * 3L * D + d;
    streams[base] = v;
    streams[base + D] = v;
    streams[base + 2L * D] = v;
}

// Read 3 residual streams with sigmoid(read_logit) + RMSNorm -> [M, D] BF16.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_read_rmsnorm_bf16(
    global const ushort* restrict streams,    // [M, 3*D]
    global const ushort* restrict read_logit, // [3]
    global const ushort* restrict norm_w,     // [D]
    global ushort*       restrict out_bf16,   // [M, D]
    const int D, const float eps
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const float f0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[0])));
    const float f1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[1])));
    const float f2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[2])));
    global const ushort* srow = streams + (long)m * 3L * D;

    float sum2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float x = f0 * nc_bf2f(srow[d]) + f1 * nc_bf2f(srow[D + d]) + f2 * nc_bf2f(srow[2 * D + d]);
        float xb = nc_bfr(x);
        sum2 += xb * xb;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    global ushort* dst = out_bf16 + (long)m * D;
    for (int d = tid; d < D; d += 256) {
        float x = f0 * nc_bf2f(srow[d]) + f1 * nc_bf2f(srow[D + d]) + f2 * nc_bf2f(srow[2 * D + d]);
        float xb = nc_bfr(x);
        dst[d] = nc_f2bf(xb * inv * nc_bf2f(norm_w[d]));
    }
}

// Fused dual wide-residual read + RMSNorm for ShortcutMoE blocks (reads streams ONCE for both mixer & shortcut inputs).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_read2_rmsnorm_bf16(
    global const ushort* restrict streams,     // [M, 3*D]
    global const ushort* restrict read_logit0, // [3]
    global const ushort* restrict norm_w0,     // [D]
    global ushort*       restrict out_bf16_0,  // [M, D]
    global const ushort* restrict read_logit1, // [3]
    global const ushort* restrict norm_w1,     // [D]
    global ushort*       restrict out_bf16_1,  // [M, D]
    const int D, const float eps
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const float a0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[0])));
    const float a1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[1])));
    const float a2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[2])));
    const float b0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[0])));
    const float b1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[1])));
    const float b2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[2])));
    global const ushort* srow = streams + (long)m * 3L * D;

    float sum2_0 = 0.0f, sum2_1 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float s0 = nc_bf2f(srow[d]), s1 = nc_bf2f(srow[D + d]), s2 = nc_bf2f(srow[2 * D + d]);
        float x0 = nc_bfr(a0 * s0 + a1 * s1 + a2 * s2);
        float x1 = nc_bfr(b0 * s0 + b1 * s1 + b2 * s2);
        sum2_0 += x0 * x0;
        sum2_1 += x1 * x1;
    }
    local float sg_red0[16], sg_red1[16];
    float sgs0 = sub_group_reduce_add(sum2_0);
    float sgs1 = sub_group_reduce_add(sum2_1);
    if (get_sub_group_local_id() == 0) {
        sg_red0[get_sub_group_id()] = sgs0;
        sg_red1[get_sub_group_id()] = sgs1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        float t0 = sub_group_reduce_add(sg_red0[tid]);
        float t1 = sub_group_reduce_add(sg_red1[tid]);
        if (tid == 0) {
            sg_red0[0] = rsqrt(t0 / (float)D + eps);
            sg_red1[0] = rsqrt(t1 / (float)D + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv0 = sg_red0[0];
    const float inv1 = sg_red1[0];

    global ushort* dst0 = out_bf16_0 + (long)m * D;
    global ushort* dst1 = out_bf16_1 + (long)m * D;
    for (int d = tid; d < D; d += 256) {
        float s0 = nc_bf2f(srow[d]), s1 = nc_bf2f(srow[D + d]), s2 = nc_bf2f(srow[2 * D + d]);
        float x0 = nc_bfr(a0 * s0 + a1 * s1 + a2 * s2);
        float x1 = nc_bfr(b0 * s0 + b1 * s1 + b2 * s2);
        dst0[d] = nc_f2bf(x0 * inv0 * nc_bf2f(norm_w0[d]));
        dst1[d] = nc_f2bf(x1 * inv1 * nc_bf2f(norm_w1[d]));
    }
}

// Write update (+ optional extra_update) into 3 residual streams in-place.
// Grid: (ceil(M*D/256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_write_bf16(
    global ushort*       restrict streams,      // [M, 3*D]
    global const ushort* restrict update,       // [M, D]
    global const ushort* restrict extra_update, // [M, D] (may alias update when has_extra==0)
    global const ushort* restrict write_logit,  // [3]
    global const ushort* restrict ret_logit,    // [3]
    const int M, const int D, const float max_forget, const int has_extra
) {
    long idx = (long)get_global_id(0);
    long tot = (long)M * D;
    if (idx >= tot) return;
    long m = idx / D;
    long d = idx - m * D;
    float u = nc_bf2f(update[idx]);
    if (has_extra) u += nc_bf2f(extra_update[idx]);

    long base = m * 3L * D + d;
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        float w = 2.0f * nc_sigmoid(nc_bf2f(write_logit[s]));
        float ret = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[s]));
        float x = nc_bf2f(streams[base + (long)s * D]);
        streams[base + (long)s * D] = nc_f2bf(x * ret + u * w);
    }
}

// Fused write + next read + RMSNorm (avoids writing & re-reading 3*D streams between sublayers).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_write_read_rmsnorm_bf16(
    global ushort*       restrict streams,      // [M, 3*D] updated in place
    global const ushort* restrict update,       // [M, D]
    global const ushort* restrict extra_update, // [M, D]
    global const ushort* restrict write_logit,  // [3]
    global const ushort* restrict ret_logit,    // [3]
    global const ushort* restrict read_logit,   // [3]
    global const ushort* restrict norm_w,       // [D]
    global ushort*       restrict out_bf16,     // [M, D]
    const int D, const float max_forget, const float eps, const int has_extra
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const float w0 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[0]));
    const float w1 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[1]));
    const float w2 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[2]));
    const float r0 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[0]));
    const float r1 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[1]));
    const float r2 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[2]));
    const float f0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[0])));
    const float f1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[1])));
    const float f2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[2])));

    global ushort* srow = streams + (long)m * 3L * D;
    global const ushort* urow = update + (long)m * D;
    global const ushort* erow = extra_update + (long)m * D;
    global ushort* dst = out_bf16 + (long)m * D;

    const int n4 = D >> 2;
    global uint2* s0_v = (global uint2*)srow;
    global uint2* s1_v = (global uint2*)(srow + D);
    global uint2* s2_v = (global uint2*)(srow + 2 * D);
    global const uint2* u_v = (global const uint2*)urow;
    global const uint2* e_v = (global const uint2*)erow;
    global const uint2* nw_v = (global const uint2*)norm_w;
    global uint2* d_v = (global uint2*)dst;

    float4 x_reg[4]; // up to 4 * 256 * 4 = 4096 (covers Nano D=3072 & Flash D=4096 with 0 DRAM roundtrip!)
    float sum2 = 0.0f;
    int it = 0;
    for (int i = tid; i < n4; i += 256, ++it) {
        const ushort4 uv = as_ushort4(u_v[i]);
        float4 uf = (float4)(nc_bf2f(uv.s0), nc_bf2f(uv.s1), nc_bf2f(uv.s2), nc_bf2f(uv.s3));
        if (has_extra) {
            const ushort4 ev = as_ushort4(e_v[i]);
            uf += (float4)(nc_bf2f(ev.s0), nc_bf2f(ev.s1), nc_bf2f(ev.s2), nc_bf2f(ev.s3));
        }
        const ushort4 sv0 = as_ushort4(s0_v[i]);
        const ushort4 sv1 = as_ushort4(s1_v[i]);
        const ushort4 sv2 = as_ushort4(s2_v[i]);
        const float4 f_s0 = (float4)(nc_bfr(nc_bf2f(sv0.s0) * r0 + uf.s0 * w0), nc_bfr(nc_bf2f(sv0.s1) * r0 + uf.s1 * w0),
                                     nc_bfr(nc_bf2f(sv0.s2) * r0 + uf.s2 * w0), nc_bfr(nc_bf2f(sv0.s3) * r0 + uf.s3 * w0));
        const float4 f_s1 = (float4)(nc_bfr(nc_bf2f(sv1.s0) * r1 + uf.s0 * w1), nc_bfr(nc_bf2f(sv1.s1) * r1 + uf.s1 * w1),
                                     nc_bfr(nc_bf2f(sv1.s2) * r1 + uf.s2 * w1), nc_bfr(nc_bf2f(sv1.s3) * r1 + uf.s3 * w1));
        const float4 f_s2 = (float4)(nc_bfr(nc_bf2f(sv2.s0) * r2 + uf.s0 * w2), nc_bfr(nc_bf2f(sv2.s1) * r2 + uf.s1 * w2),
                                     nc_bfr(nc_bf2f(sv2.s2) * r2 + uf.s2 * w2), nc_bfr(nc_bf2f(sv2.s3) * r2 + uf.s3 * w2));
        s0_v[i] = as_uint2((ushort4)(nc_f2bf(f_s0.s0), nc_f2bf(f_s0.s1), nc_f2bf(f_s0.s2), nc_f2bf(f_s0.s3)));
        s1_v[i] = as_uint2((ushort4)(nc_f2bf(f_s1.s0), nc_f2bf(f_s1.s1), nc_f2bf(f_s1.s2), nc_f2bf(f_s1.s3)));
        s2_v[i] = as_uint2((ushort4)(nc_f2bf(f_s2.s0), nc_f2bf(f_s2.s1), nc_f2bf(f_s2.s2), nc_f2bf(f_s2.s3)));
        const float4 xb = (float4)(nc_bfr(f0 * f_s0.s0 + f1 * f_s1.s0 + f2 * f_s2.s0),
                                   nc_bfr(f0 * f_s0.s1 + f1 * f_s1.s1 + f2 * f_s2.s1),
                                   nc_bfr(f0 * f_s0.s2 + f1 * f_s1.s2 + f2 * f_s2.s2),
                                   nc_bfr(f0 * f_s0.s3 + f1 * f_s1.s3 + f2 * f_s2.s3));
        if (it < 4) x_reg[it] = xb;
        else d_v[i] = as_uint2((ushort4)(nc_f2bf(xb.s0), nc_f2bf(xb.s1), nc_f2bf(xb.s2), nc_f2bf(xb.s3)));
        sum2 += xb.s0 * xb.s0 + xb.s1 * xb.s1 + xb.s2 * xb.s2 + xb.s3 * xb.s3;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    it = 0;
    for (int i = tid; i < n4; i += 256, ++it) {
        const ushort4 nwv = as_ushort4(nw_v[i]);
        float4 xb;
        if (it < 4) {
            xb = x_reg[it];
        } else {
            const ushort4 dv = as_ushort4(d_v[i]);
            xb = (float4)(nc_bf2f(dv.s0), nc_bf2f(dv.s1), nc_bf2f(dv.s2), nc_bf2f(dv.s3));
        }
        d_v[i] = as_uint2((ushort4)(nc_f2bf(xb.s0 * inv * nc_bf2f(nwv.s0)),
                                    nc_f2bf(xb.s1 * inv * nc_bf2f(nwv.s1)),
                                    nc_f2bf(xb.s2 * inv * nc_bf2f(nwv.s2)),
                                    nc_f2bf(xb.s3 * inv * nc_bf2f(nwv.s3))));
    }
}

// Fused block-boundary write + dual read + dual RMSNorm (fuses end-of-block wide_write with next ShortcutMoE block's wide_read2_rmsnorm!).
// Eliminates 28+ kernel launches/token and cuts s_streams DRAM round-trips in half (bit-exact ndiff=0!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_write_read2_rmsnorm_bf16(
    global ushort*       restrict streams,      // [M, 3*D] updated in place
    global const ushort* restrict update,       // [M, D]
    global const ushort* restrict extra_update, // [M, D]
    global const ushort* restrict write_logit,  // [3]
    global const ushort* restrict ret_logit,    // [3]
    global const ushort* restrict read_logit0,  // [3]
    global const ushort* restrict norm_w0,      // [D]
    global ushort*       restrict out_bf16_0,   // [M, D]
    global const ushort* restrict read_logit1,  // [3]
    global const ushort* restrict norm_w1,      // [D]
    global ushort*       restrict out_bf16_1,   // [M, D]
    const int D, const float max_forget, const float eps, const int has_extra
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const float w0 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[0]));
    const float w1 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[1]));
    const float w2 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[2]));
    const float r0 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[0]));
    const float r1 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[1]));
    const float r2 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[2]));
    const float a0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[0])));
    const float a1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[1])));
    const float a2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[2])));
    const float b0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[0])));
    const float b1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[1])));
    const float b2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[2])));

    global ushort* srow = streams + (long)m * 3L * D;
    global const ushort* urow = update + (long)m * D;
    global const ushort* erow = extra_update + (long)m * D;
    global ushort* dst0 = out_bf16_0 + (long)m * D;
    global ushort* dst1 = out_bf16_1 + (long)m * D;

    const int n4 = D >> 2;
    global uint2* s0_v = (global uint2*)srow;
    global uint2* s1_v = (global uint2*)(srow + D);
    global uint2* s2_v = (global uint2*)(srow + 2 * D);
    global const uint2* u_v = (global const uint2*)urow;
    global const uint2* e_v = (global const uint2*)erow;
    global const uint2* nw0_v = (global const uint2*)norm_w0;
    global const uint2* nw1_v = (global const uint2*)norm_w1;
    global uint2* d0_v = (global uint2*)dst0;
    global uint2* d1_v = (global uint2*)dst1;

    float4 x0_reg[4], x1_reg[4];
    float sum2_0 = 0.0f, sum2_1 = 0.0f;
    int it = 0;
    for (int i = tid; i < n4; i += 256, ++it) {
        const ushort4 uv = as_ushort4(u_v[i]);
        float4 uf = (float4)(nc_bf2f(uv.s0), nc_bf2f(uv.s1), nc_bf2f(uv.s2), nc_bf2f(uv.s3));
        if (has_extra) {
            const ushort4 ev = as_ushort4(e_v[i]);
            uf += (float4)(nc_bf2f(ev.s0), nc_bf2f(ev.s1), nc_bf2f(ev.s2), nc_bf2f(ev.s3));
        }
        const ushort4 sv0 = as_ushort4(s0_v[i]);
        const ushort4 sv1 = as_ushort4(s1_v[i]);
        const ushort4 sv2 = as_ushort4(s2_v[i]);
        const float4 f_s0 = (float4)(nc_bfr(nc_bf2f(sv0.s0) * r0 + uf.s0 * w0), nc_bfr(nc_bf2f(sv0.s1) * r0 + uf.s1 * w0),
                                     nc_bfr(nc_bf2f(sv0.s2) * r0 + uf.s2 * w0), nc_bfr(nc_bf2f(sv0.s3) * r0 + uf.s3 * w0));
        const float4 f_s1 = (float4)(nc_bfr(nc_bf2f(sv1.s0) * r1 + uf.s0 * w1), nc_bfr(nc_bf2f(sv1.s1) * r1 + uf.s1 * w1),
                                     nc_bfr(nc_bf2f(sv1.s2) * r1 + uf.s2 * w1), nc_bfr(nc_bf2f(sv1.s3) * r1 + uf.s3 * w1));
        const float4 f_s2 = (float4)(nc_bfr(nc_bf2f(sv2.s0) * r2 + uf.s0 * w2), nc_bfr(nc_bf2f(sv2.s1) * r2 + uf.s1 * w2),
                                     nc_bfr(nc_bf2f(sv2.s2) * r2 + uf.s2 * w2), nc_bfr(nc_bf2f(sv2.s3) * r2 + uf.s3 * w2));
        s0_v[i] = as_uint2((ushort4)(nc_f2bf(f_s0.s0), nc_f2bf(f_s0.s1), nc_f2bf(f_s0.s2), nc_f2bf(f_s0.s3)));
        s1_v[i] = as_uint2((ushort4)(nc_f2bf(f_s1.s0), nc_f2bf(f_s1.s1), nc_f2bf(f_s1.s2), nc_f2bf(f_s1.s3)));
        s2_v[i] = as_uint2((ushort4)(nc_f2bf(f_s2.s0), nc_f2bf(f_s2.s1), nc_f2bf(f_s2.s2), nc_f2bf(f_s2.s3)));
        const float4 x0 = (float4)(nc_bfr(a0 * f_s0.s0 + a1 * f_s1.s0 + a2 * f_s2.s0),
                                   nc_bfr(a0 * f_s0.s1 + a1 * f_s1.s1 + a2 * f_s2.s1),
                                   nc_bfr(a0 * f_s0.s2 + a1 * f_s1.s2 + a2 * f_s2.s2),
                                   nc_bfr(a0 * f_s0.s3 + a1 * f_s1.s3 + a2 * f_s2.s3));
        const float4 x1 = (float4)(nc_bfr(b0 * f_s0.s0 + b1 * f_s1.s0 + b2 * f_s2.s0),
                                   nc_bfr(b0 * f_s0.s1 + b1 * f_s1.s1 + b2 * f_s2.s1),
                                   nc_bfr(b0 * f_s0.s2 + b1 * f_s1.s2 + b2 * f_s2.s2),
                                   nc_bfr(b0 * f_s0.s3 + b1 * f_s1.s3 + b2 * f_s2.s3));
        if (it < 4) { x0_reg[it] = x0; x1_reg[it] = x1; }
        else {
            d0_v[i] = as_uint2((ushort4)(nc_f2bf(x0.s0), nc_f2bf(x0.s1), nc_f2bf(x0.s2), nc_f2bf(x0.s3)));
            d1_v[i] = as_uint2((ushort4)(nc_f2bf(x1.s0), nc_f2bf(x1.s1), nc_f2bf(x1.s2), nc_f2bf(x1.s3)));
        }
        sum2_0 += x0.s0 * x0.s0 + x0.s1 * x0.s1 + x0.s2 * x0.s2 + x0.s3 * x0.s3;
        sum2_1 += x1.s0 * x1.s0 + x1.s1 * x1.s1 + x1.s2 * x1.s2 + x1.s3 * x1.s3;
    }
    local float sg_red0[16], sg_red1[16];
    float sgs0 = sub_group_reduce_add(sum2_0);
    float sgs1 = sub_group_reduce_add(sum2_1);
    if (get_sub_group_local_id() == 0) {
        sg_red0[get_sub_group_id()] = sgs0;
        sg_red1[get_sub_group_id()] = sgs1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        float t0 = sub_group_reduce_add(sg_red0[tid]);
        float t1 = sub_group_reduce_add(sg_red1[tid]);
        if (tid == 0) {
            sg_red0[0] = rsqrt(t0 / (float)D + eps);
            sg_red1[0] = rsqrt(t1 / (float)D + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv0 = sg_red0[0];
    const float inv1 = sg_red1[0];
    it = 0;
    for (int i = tid; i < n4; i += 256, ++it) {
        const ushort4 nw0 = as_ushort4(nw0_v[i]);
        const ushort4 nw1 = as_ushort4(nw1_v[i]);
        float4 x0, x1;
        if (it < 4) {
            x0 = x0_reg[it]; x1 = x1_reg[it];
        } else {
            const ushort4 d0 = as_ushort4(d0_v[i]);
            const ushort4 d1 = as_ushort4(d1_v[i]);
            x0 = (float4)(nc_bf2f(d0.s0), nc_bf2f(d0.s1), nc_bf2f(d0.s2), nc_bf2f(d0.s3));
            x1 = (float4)(nc_bf2f(d1.s0), nc_bf2f(d1.s1), nc_bf2f(d1.s2), nc_bf2f(d1.s3));
        }
        d0_v[i] = as_uint2((ushort4)(nc_f2bf(x0.s0 * inv0 * nc_bf2f(nw0.s0)),
                                     nc_f2bf(x0.s1 * inv0 * nc_bf2f(nw0.s1)),
                                     nc_f2bf(x0.s2 * inv0 * nc_bf2f(nw0.s2)),
                                     nc_f2bf(x0.s3 * inv0 * nc_bf2f(nw0.s3))));
        d1_v[i] = as_uint2((ushort4)(nc_f2bf(x1.s0 * inv1 * nc_bf2f(nw1.s0)),
                                     nc_f2bf(x1.s1 * inv1 * nc_bf2f(nw1.s1)),
                                     nc_f2bf(x1.s2 * inv1 * nc_bf2f(nw1.s2)),
                                     nc_f2bf(x1.s3 * inv1 * nc_bf2f(nw1.s3))));
    }
}

// Standard RMSNorm: [M, D] BF16 -> [M, D] BF16 (with optional residual add: r += x before norm when add_res!=0).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_rmsnorm_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global ushort*       restrict y,
    global ushort*       restrict res_io, // optional residual updated in place when add_res!=0
    const int D, const float eps, const int add_res
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    global const ushort* xr = x + (long)m * D;
    global ushort* yr = y + (long)m * D;
    global ushort* rr = res_io + (long)m * D;

    float sum2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = nc_bf2f(xr[d]);
        if (add_res) {
            v = nc_bfr(v + nc_bf2f(rr[d]));
            rr[d] = nc_f2bf(v);
        }
        sum2 += v * v;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int d = tid; d < D; d += 256) {
        float v = add_res ? nc_bf2f(rr[d]) : nc_bf2f(xr[d]);
        yr[d] = nc_f2bf(v * inv * nc_bf2f(w[d]));
    }
}

// Standard LayerNorm (with mean subtraction + affine weight/bias): [M, D] BF16 -> [M, D] BF16.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_layernorm_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global const ushort* restrict b,
    global ushort*       restrict y,
    const int D, const float eps
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    global const ushort* xr = x + (long)m * D;
    global ushort* yr = y + (long)m * D;

    float s1 = 0.0f;
    for (int d = tid; d < D; d += 256) s1 += nc_bf2f(xr[d]);
    local float sg_red[16];
    // One slot per reduction result: the next pass writes its partial sums to sg_red[] while slower
    // sub-groups may still be reading the previous result, so a result must not live in sg_red[0].
    local float sg_res[2];
    float sgs = sub_group_reduce_add(s1);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot1 = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) tot1 = sub_group_reduce_add(tot1);
    if (tid == 0) sg_res[0] = tot1 / (float)D;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float mean = sg_res[0];

    float s2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float diff = nc_bf2f(xr[d]) - mean;
        s2 += diff * diff;
    }
    float sgs2 = sub_group_reduce_add(s2);
    barrier(CLK_LOCAL_MEM_FENCE);  // every subgroup has read the previous partials before sg_red is reused
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs2;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot2 = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) tot2 = sub_group_reduce_add(tot2);
    if (tid == 0) sg_res[1] = rsqrt(tot2 / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_res[1];

    for (int d = tid; d < D; d += 256) {
        float v = (nc_bf2f(xr[d]) - mean) * inv * nc_bf2f(w[d]) + nc_bf2f(b[d]);
        yr[d] = nc_f2bf(v);
    }
}

// MTP input concat + dual RMSNorm: [RMSNorm(e, norm_e), RMSNorm(h, norm_h)] -> [M, 2*D] BF16.
// Grid: (M, 2, 1), Local: (256, 1, 1)  (group_id(1) == 0 -> e half, 1 -> h half)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mtp_concat_rmsnorm_bf16(
    global const ushort* restrict e_in,
    global const ushort* restrict h_in,
    global const ushort* restrict norm_e,
    global const ushort* restrict norm_h,
    global ushort*       restrict out_cat, // [M, 2*D]
    const int D, const float eps
) {
    const int m = (int)get_group_id(0);
    const int half_id = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);
    global const ushort* src = (half_id == 0 ? e_in : h_in) + (long)m * D;
    global const ushort* nw = (half_id == 0 ? norm_e : norm_h);
    global ushort* dst = out_cat + (long)m * (2L * D) + (long)half_id * D;

    float sum2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = nc_bf2f(src[d]);
        sum2 += v * v;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int d = tid; d < D; d += 256) {
        dst[d] = nc_f2bf(nc_bf2f(src[d]) * inv * nc_bf2f(nw[d]));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 2. Row-Invariant BF16 XMX GEMM (M=1..N identical DPAS reduction order!) + FP8 (1x32 ue8m0) Linear
// ------------------------------------------------------------------------------------------------------------

// Computes C[M, c_stride] (at col c_col_off) = A[M, K] @ W[N, K]^T in BF16 (out_f32==0) or FP32 (out_f32!=0)
// using Xe2 XMX DPAS with L2-resident 128-col weight panels (M varying fastest).
// Identical ascending 16-wide DPAS K-steps for M=1..N -> bit-exact row invariance (ndiff=0 for serial vs MTP verify!).
// Requires: K % 32 == 0, A row pitch (K*2) 16B aligned.
// Grid: (ceil(M / 32) * ceil(N / 128), 1, 1), Local: (128, 1, 1)
#ifndef NC_DECODE128_ONLY
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_xmx_gemm(
    global const ushort* restrict A, // [M, a_stride] BF16
    global const ushort* restrict W, // [N, K] BF16
    global void*         restrict C, // [M, c_stride] BF16 or FP32
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off, const int out_f32
) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int m_groups = (M + 31) / 32;
    const int lin = (int)get_group_id(0);
    const int mb = lin % m_groups;
    const int nb = lin / m_groups;
    const int m0 = mb * 32 + (sg >> 2) * 16;   // 2 M blocks of 8
    const int n0 = nb * 128 + (sg & 3) * 32;   // 2 N panels of 16
    if (m0 >= M || n0 >= N) return;

    const int col0 = n0 + lane, col1 = n0 + 16 + lane;
    const int wcol0 = min(col0, N - 1), wcol1 = min(col1, N - 1);
    global const ushort* wrow0 = W + (size_t)wcol0 * (size_t)K;
    global const ushort* wrow1 = W + (size_t)wcol1 * (size_t)K;
    const bool has_m1 = (m0 + 8 < M);
    const int a_pitch = a_stride * 2;
    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;

    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(k0, m0), ab0);
        if (has_m1)
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(k0, m0 + 8), ab1);
        const short8 x00 = as_short8(vload8(0, &ab0[0]));
        const short8 x01 = as_short8(vload8(0, &ab0[8]));
        short8 x10 = x00, x11 = x01;
        if (has_m1) {
            x10 = as_short8(vload8(0, &ab1[0]));
            x11 = as_short8(vload8(0, &ab1[8]));
        }
        {
            global const uint4* wp = (global const uint4*)(wrow0 + k0);
            const int8 w0 = as_int8((uint8)(wp[0], wp[1]));
            const int8 w1 = as_int8((uint8)(wp[2], wp[3]));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
            if (has_m1) {
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c10);
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c10);
            }
        }
        {
            global const uint4* wp = (global const uint4*)(wrow1 + k0);
            const int8 w0 = as_int8((uint8)(wp[0], wp[1]));
            const int8 w1 = as_int8((uint8)(wp[2], wp[3]));
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c01);
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c01);
            if (has_m1) {
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c11);
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c11);
            }
        }
    }

    if (col0 < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) {
                size_t off = (size_t)row * (size_t)c_stride + (size_t)(c_col_off + col0);
                if (out_f32) ((global float*)C)[off] = c00[r];
                else         ((global ushort*)C)[off] = nc_f2bf(c00[r]);
            }
            const int row1 = row + 8;
            if (has_m1 && row1 < M) {
                size_t off = (size_t)row1 * (size_t)c_stride + (size_t)(c_col_off + col0);
                if (out_f32) ((global float*)C)[off] = c10[r];
                else         ((global ushort*)C)[off] = nc_f2bf(c10[r]);
            }
        }
    }
    if (col1 < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) {
                size_t off = (size_t)row * (size_t)c_stride + (size_t)(c_col_off + col1);
                if (out_f32) ((global float*)C)[off] = c01[r];
                else         ((global ushort*)C)[off] = nc_f2bf(c01[r]);
            }
            const int row1 = row + 8;
            if (has_m1 && row1 < M) {
                size_t off = (size_t)row1 * (size_t)c_stride + (size_t)(c_col_off + col1);
                if (out_f32) ((global float*)C)[off] = c11[r];
                else         ((global ushort*)C)[off] = nc_f2bf(c11[r]);
            }
        }
    }
}

// Coalesced FP8 E4M3 (1x32 UE8M0) -> BF16 dequant for L2-strip prefill with 75-TFLOP/s 2D-block-read nc_bf16_xmx_gemm!
// Each WG (256 threads) dequants 1 row x 256 cols (8 blocks of 32) with 100% coalesced reads & writes.
// Grid: (N, K / 256, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_dequant_bf16(
    global const uchar* restrict W,     // [N, K] E4M3FN
    global const uchar* restrict W_sc,  // [N, K/32] UE8M0
    global ushort*      restrict W_out, // [N, K] BF16
    const int N, const int K
) {
    const int n = (int)get_group_id(0);
    if (n >= N) return;
    const int k_base = (int)get_group_id(1) * 256;
    const int tid = (int)get_local_id(0);
    const int k = k_base + tid;
    if (k >= K) return;
    const int K32 = K >> 5;
    const int blk = k >> 5;
    const uint e8 = (uint)W_sc[(size_t)n * (size_t)K32 + (size_t)blk];
    const uint b = (uint)W[(size_t)n * (size_t)K + (size_t)k];
    ushort out_v;
    if (e8 >= 8u && e8 <= 246u) {
        out_v = (ushort)nc_e4m3_to_bf16_u16(b, (e8 - 7u) << 7, nc_e8m0_to_f(e8) * 256.0f);
    } else {
        out_v = nc_f2bf(nc_e4m3_raw(b) * (nc_e8m0_to_f(e8) * 256.0f));
    }
    W_out[(size_t)n * (size_t)K + (size_t)k] = out_v;
}

// 0-SLM 0-Barrier VNNI-Tile FP8 E4M3 (1x32 UE8M0) -> Wt_vnni[N/16, K/16, 8, 16] uint32 for 140-TFLOP/s nc_bf16_xmx_gemm_nt!
// 4 SGs/WG = 64 rows x 32 K (1 UE8M0 scale block): each lane reads 32 FP8 bytes & block-writes 2x 512B contiguous VNNI tiles!
// Grid: (ceil(N / 64), K / 32, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_dequant_bf16_t(
    global const uchar* restrict W,       // [N, K] E4M3FN
    global const uchar* restrict W_sc,    // [N, K/32] UE8M0
    global uint*        restrict Wt_vnni, // [ceil(N/16), K/16, 128] uint (packed BF16 VNNI)
    const int N, const int K
) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nt = (int)get_group_id(0) * 4 + sg;
    if (nt * 16 >= N) return;
    const int kblk = (int)get_group_id(1);
    const int n = nt * 16 + lane;
    const int K32 = K >> 5;
    const int k16_tot = K >> 4;
    uint8 v0 = (uint8)(0u), v1 = (uint8)(0u);
    if (n < N) {
        const uint e8 = (uint)W_sc[(size_t)n * (size_t)K32 + (size_t)kblk];
        const float sc256 = nc_e8m0_to_f(e8) * 256.0f;
        global const uint4* wp = (global const uint4*)(W + (size_t)n * (size_t)K + (size_t)(kblk << 5));
        const uint4 q0 = wp[0];
        const uint4 q1 = wp[1];
        const uint2 b0 = nc_fp8_u32_to_bf16x4(q0.x, e8, sc256);
        const uint2 b1 = nc_fp8_u32_to_bf16x4(q0.y, e8, sc256);
        const uint2 b2 = nc_fp8_u32_to_bf16x4(q0.z, e8, sc256);
        const uint2 b3 = nc_fp8_u32_to_bf16x4(q0.w, e8, sc256);
        v0 = (uint8)(b0.x, b0.y, b1.x, b1.y, b2.x, b2.y, b3.x, b3.y);
        const uint2 c0 = nc_fp8_u32_to_bf16x4(q1.x, e8, sc256);
        const uint2 c1 = nc_fp8_u32_to_bf16x4(q1.y, e8, sc256);
        const uint2 c2 = nc_fp8_u32_to_bf16x4(q1.z, e8, sc256);
        const uint2 c3 = nc_fp8_u32_to_bf16x4(q1.w, e8, sc256);
        v1 = (uint8)(c0.x, c0.y, c1.x, c1.y, c2.x, c2.y, c3.x, c3.y);
    }
    global uint* dst = Wt_vnni + ((size_t)nt * (size_t)k16_tot + (size_t)(kblk * 2)) * 128ULL;
    intel_sub_group_block_write8(dst, v0);
    intel_sub_group_block_write8(dst + 128, v1);
}

// 0-SLM 0-Barrier VNNI-Tile BF16 [N, K] -> Wt_vnni[N/16, K/16, 8, 16] uint32 for 140-TFLOP/s nc_bf16_xmx_gemm_nt!
// Grid: (ceil(N / 64), K / 32, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_transpose_t(
    global const ushort* restrict W,       // [N, K] BF16
    global uint*         restrict Wt_vnni, // [ceil(N/16), K/16, 128] uint (packed BF16 VNNI)
    const int N, const int K
) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nt = (int)get_group_id(0) * 4 + sg;
    if (nt * 16 >= N) return;
    const int kblk = (int)get_group_id(1);
    const int n = nt * 16 + lane;
    const int k16_tot = K >> 4;
    uint8 v0 = (uint8)(0u), v1 = (uint8)(0u);
    if (n < N) {
        global const uint4* wp = (global const uint4*)(W + (size_t)n * (size_t)K + (size_t)(kblk << 5));
        const uint4 q0 = wp[0], q1 = wp[1], q2 = wp[2], q3 = wp[3];
        v0 = (uint8)(q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w);
        v1 = (uint8)(q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w);
    }
    global uint* dst = Wt_vnni + ((size_t)nt * (size_t)k16_tot + (size_t)(kblk * 2)) * 128ULL;
    intel_sub_group_block_write8(dst, v0);
    intel_sub_group_block_write8(dst + 128, v1);
}

// 140-TFLOP/s 16-SG (Local=256) Pre-VNNI + 2D-Block-Read 128M x 128N BF16 XMX GEMM (32M x 32N/SG = 64 acc GRFs -> 2x occupancy!):
//   C[M, c_stride] (at col c_col_off) = A[M, a_stride] @ Wt_vnni[N/16, K/16, 8, 16]
// * Matches exl3_dp_gemm_f16 architecture: 4M x 4N SGs/WG -> 4x L1 A & B sharing, cooperative sgn==0/sgm==0 prefetches,
//   512B contiguous block_read8 for VNNI weights + 32r16x2c 2D reads for A!
// * Identical ascending K-order for all M -> 100% row-invariant (ndiff=0)!
// Requires: K % 32 == 0, N % 16 == 0, a_stride % 8 == 0.
// Grid: (ceil(N / 128), ceil(M / 128), 1), Local: (256, 1, 1)
// 128M x 256N High-AI VNNI BF16 XMX GEMM (32M x 64N per SG -> 16 float8 accs = 128 GRFs, 2x fewer A loads!).
// Grid: (ceil(N/256), ceil(M/128), 1), Local: (256, 1, 1)
// 256M x 128N (32 SGs = 512 threads, 32M x 32N/SG = 8 float8 accs, PANEL_N=8, PF_DIST=1) VNNI BF16 XMX GEMM!
// Matches exl3_dp_gemm_f16 peak-TOPS B70 tile geometry: 8x weight reuse across SG_M=8 (-50% L2->L1 B traffic) & 0 reg pressure!
// Grid: (ceil(N/128), ceil(M/256), 1), Local: (512, 1, 1)
__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_xmx_gemm_nt(
    global const ushort* restrict A,       // [M, a_stride] BF16
    global const uint*   restrict Wt_vnni, // [N/16, K/16, 128] uint VNNI
    global ushort*       restrict C,       // [M, c_stride] BF16
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off
) {
    const int lane = (int)get_sub_group_local_id();
    const int sg = (int)get_sub_group_id(); // 0..31 = 8M x 4N
    int gx = (int)get_group_id(0), gy = (int)get_group_id(1);
    const int nx = (int)get_num_groups(0), ny = (int)get_num_groups(1);
    // L2-resident N-panel swizzle (8 N-WGs wide = 1024 cols per L2 strip)
    {
        const int flat = gy * nx + gx;
        const int blk = flat / (8 * ny);
        const int rem = flat % (8 * ny);
        const int x0 = blk * 8;
        const int pw = min(8, nx - x0);
        gy = rem / pw;
        gx = x0 + (rem % pw);
    }
    const int sgm = sg >> 2; // 0..7
    const int sgn = sg & 3;  // 0..3
    const int m0 = gy * 256 + sgm * 32;
    const int nt0 = gx * 8 + sgn * 2;
    const int n0 = nt0 * 16;
    if (m0 >= M || n0 >= N) return;
    const int nt_tot = N >> 4;
    const bool has_n1 = (nt0 + 1 < nt_tot);
    const int k16_tot = K >> 4;
    const int k32_tot = K >> 5;
    const size_t w_stride = (size_t)k16_tot * 128ULL;
    global const uint* wt0 = Wt_vnni + (size_t)nt0 * w_stride;
    global const uint* wt1 = has_n1 ? (wt0 + w_stride) : wt0;

    const int a_pitch = a_stride * 2;
    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0;
    float8 g0 = (float8)(0.0f), g1 = g0, g2 = g0, g3 = g0;

    for (int kk = 0; kk < k32_tot; ++kk) {
        if (kk + 4 < k32_tot) {
            const int kp = kk + 4;
            if (sgn == 0)
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(kp * 32, m0));
            if (sgm == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, k16_tot * 8, 64, (int2)(0, kp * 16));
                if (has_n1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, k16_tot * 8, 64, (int2)(0, kp * 16));
            }
        }
        ushort ab[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(kk * 32, m0), ab);
        {
            const size_t koff = (size_t)(kk * 2) * 128ULL;
            const int8 b0 = as_int8(intel_sub_group_block_read8(wt0 + koff));
            const int8 b1 = as_int8(intel_sub_group_block_read8(wt1 + koff));
            const short8 a0 = as_short8(vload8(0, &ab[0]));
            const short8 a1 = as_short8(vload8(0, &ab[8]));
            const short8 a2 = as_short8(vload8(0, &ab[16]));
            const short8 a3 = as_short8(vload8(0, &ab[24]));
            f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, f0); g0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b1, g0);
            f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b0, f1); g1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g1);
            f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, b0, f2); g2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, b1, g2);
            f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, b0, f3); g3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, b1, g3);
        }
        {
            const size_t koff = (size_t)(kk * 2 + 1) * 128ULL;
            const int8 b0 = as_int8(intel_sub_group_block_read8(wt0 + koff));
            const int8 b1 = as_int8(intel_sub_group_block_read8(wt1 + koff));
            const short8 a4 = as_short8(vload8(0, &ab[32]));
            const short8 a5 = as_short8(vload8(0, &ab[40]));
            const short8 a6 = as_short8(vload8(0, &ab[48]));
            const short8 a7 = as_short8(vload8(0, &ab[56]));
            f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a4, b0, f0); g0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a4, b1, g0);
            f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a5, b0, f1); g1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a5, b1, g1);
            f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a6, b0, f2); g2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a6, b1, g2);
            f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a7, b0, f3); g3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a7, b1, g3);
        }
    }

    const int c_pitch = c_stride * 2;
    const bool aligned_pitch = ((c_pitch & 15) == 0);
    #define NC_NT256_ST_COL(HAS, NOFF, R0, V) { \
        if (HAS) { \
            const int ncol = n0 + (NOFF); \
            ushort outv[8]; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) outv[r] = intel_convert_bfloat16_as_ushort((V)[r]); \
            if (aligned_pitch && (ncol + 16 <= N) && ((R0) + 8 <= M)) { \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C, c_pitch, M, c_pitch, (int2)(c_col_off + ncol, (R0)), outv); \
            } else if (ncol + lane < N) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    const int row = (R0) + r; \
                    if (row < M) C[(size_t)row * (size_t)c_stride + (size_t)(c_col_off + ncol + lane)] = outv[r]; \
                } \
            } \
        } \
    }
    #define NC_NT256_ST(QI, V0, V1) { \
        const int r0 = m0 + (QI) * 8; \
        if (r0 < M) { \
            NC_NT256_ST_COL(true,    0, r0, V0); \
            NC_NT256_ST_COL(has_n1, 16, r0, V1); \
        } \
    }
    NC_NT256_ST(0, f0, g0);
    NC_NT256_ST(1, f1, g1);
    NC_NT256_ST(2, f2, g2);
    NC_NT256_ST(3, f3, g3);
    #undef NC_NT256_ST
    #undef NC_NT256_ST_COL
}

// Fast 128x128 VNNI BF16 XMX GEMM with FP32 output (routes all 28 MoE routers through 128x128 XMX instead of slow 32x128!).
// Grid: (ceil(N/128), ceil(M/128), 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_xmx_gemm_nt_f32(
    global const ushort* restrict A,       // [M, a_stride] BF16
    global const uint*   restrict Wt_vnni, // [N/16, K/16, 128] uint VNNI
    global float*        restrict C,       // [M, c_stride] FP32
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off
) {
    const int lane = (int)get_sub_group_local_id();
    const int sg = (int)get_sub_group_id(); // 0..15 = 4M x 4N
    int gx = (int)get_group_id(0), gy = (int)get_group_id(1);
    const int nx = (int)get_num_groups(0), ny = (int)get_num_groups(1);
    {
        const int flat = gy * nx + gx;
        const int blk = flat / (4 * ny);
        const int rem = flat % (4 * ny);
        const int x0 = blk * 4;
        const int pw = min(4, nx - x0);
        gy = rem / pw;
        gx = x0 + (rem % pw);
    }
    const int sgm = sg >> 2;
    const int sgn = sg & 3;
    const int m0 = gy * 128 + sgm * 32;
    const int nt0 = gx * 8 + sgn * 2;
    const int n0 = nt0 * 16;
    if (m0 >= M || n0 >= N) return;
    const int nt_tot = N >> 4;
    const bool has_n1 = (nt0 + 1 < nt_tot);
    const int k16_tot = K >> 4;
    const int k32_tot = K >> 5;
    global const uint* wt0 = Wt_vnni + (size_t)nt0 * (size_t)k16_tot * 128ULL;
    global const uint* wt1 = has_n1 ? (wt0 + (size_t)k16_tot * 128ULL) : wt0;

    const int a_pitch = a_stride * 2;
    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0;
    float8 g0 = (float8)(0.0f), g1 = g0, g2 = g0, g3 = g0;

    for (int kk = 0; kk < k32_tot; ++kk) {
        if (kk + 4 < k32_tot) {
            const int kp = kk + 4;
            if (sgn == 0)
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(kp * 32, m0));
            if (sgm == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, k16_tot * 8, 64, (int2)(0, kp * 16));
                if (has_n1)
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, k16_tot * 8, 64, (int2)(0, kp * 16));
            }
        }
        ushort ab[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(kk * 32, m0), ab);
        const int8 b00 = as_int8(intel_sub_group_block_read8(wt0 + (size_t)(kk * 2) * 128ULL));
        const int8 b01 = as_int8(intel_sub_group_block_read8(wt1 + (size_t)(kk * 2) * 128ULL));
        const int8 b10 = as_int8(intel_sub_group_block_read8(wt0 + (size_t)(kk * 2 + 1) * 128ULL));
        const int8 b11 = as_int8(intel_sub_group_block_read8(wt1 + (size_t)(kk * 2 + 1) * 128ULL));
        const short8 a0 = as_short8(vload8(0, &ab[0]));
        const short8 a1 = as_short8(vload8(0, &ab[8]));
        const short8 a2 = as_short8(vload8(0, &ab[16]));
        const short8 a3 = as_short8(vload8(0, &ab[24]));
        f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b00, f0); g0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b01, g0);
        f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b00, f1); g1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b01, g1);
        f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, b00, f2); g2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, b01, g2);
        f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, b00, f3); g3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, b01, g3);
        const short8 a4 = as_short8(vload8(0, &ab[32]));
        const short8 a5 = as_short8(vload8(0, &ab[40]));
        const short8 a6 = as_short8(vload8(0, &ab[48]));
        const short8 a7 = as_short8(vload8(0, &ab[56]));
        f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a4, b10, f0); g0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a4, b11, g0);
        f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a5, b10, f1); g1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a5, b11, g1);
        f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a6, b10, f2); g2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a6, b11, g2);
        f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a7, b10, f3); g3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a7, b11, g3);
    }

    const int col0 = n0 + lane;
    const int col1 = n0 + 16 + lane;
    #define NC_NTF_ST(QI, V0, V1) { \
        const int r0 = m0 + (QI) * 8; \
        if (r0 < M) { \
            if (col0 < N) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    const int row = r0 + r; \
                    if (row < M) C[(size_t)row * (size_t)c_stride + (size_t)(c_col_off + col0)] = (V0)[r]; \
                } \
            } \
            if (has_n1 && col1 < N) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    const int row = r0 + r; \
                    if (row < M) C[(size_t)row * (size_t)c_stride + (size_t)(c_col_off + col1)] = (V1)[r]; \
                } \
            } \
        } \
    }
    NC_NTF_ST(0, f0, g0);
    NC_NTF_ST(1, f1, g1);
    NC_NTF_ST(2, f2, g2);
    NC_NTF_ST(3, f3, g3);
    #undef NC_NTF_ST
}

// Gather token latent activations u_in[pair_tok[p], :] -> contiguous u_sorted[p, :] for 2D-block-read MXFP4 MoE prefill.
// Grid: (n_pairs, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_moe_gather_bf16(
    global const ushort* restrict src,      // [M, K] BF16
    global const int*    restrict pair_tok, // [n_pairs]
    global ushort*       restrict dst,      // [n_pairs, K] BF16
    const int K
) {
    const int p = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const int tok = pair_tok[p];
    const int n_vec = K >> 3; // uint4 = 8 ushorts = 16 B
    global const uint4* sp = (global const uint4*)(src + (size_t)tok * (size_t)K);
    global uint4* dp = (global uint4*)(dst + (size_t)p * (size_t)K);
    for (int v = tid; v < n_vec; v += 256) dp[v] = sp[v];
}

// Swapped-DPAS Coalesced FP8 E4M3 (1x32 UE8M0) XMX GEMM: C[M, N] = A[M, K] @ dequant(W[N, K], W_sc[N, K/32])^T.
// Uses C^T = W @ A^T in DPAS so lanes 0..15 read 16 contiguous FP8 bytes per row of W -> 100% coalesced cache-line
// loads, ZERO SLM, ZERO barriers, exact 2-op integer E4M3->BF16 synthesis, 8 SGs x (16N x 32M) = 32M x 128N per WG!
// Grid: (ceil(M / 32) * ceil(N / 128), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_xmx_gemm(
    global const ushort* restrict A,    // [M, a_stride] BF16
    global const uchar*  restrict W,    // [N, K] E4M3FN
    global const uchar*  restrict W_sc, // [N, K/32] UE8M0
    global ushort*       restrict C,    // [M, c_stride] BF16
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off
) {
    const int sg = (int)get_sub_group_id();        // 0..7 -> 16 N-rows each = 128 N/WG
    const int lane = (int)get_sub_group_local_id(); // 0..15 -> 16 K-cols (for W) / 16 M-rows (for A & C)
    const int m_groups = (M + 31) / 32;
    const int lin = (int)get_group_id(0);
    const int mb = lin % m_groups;
    const int nb = lin / m_groups;
    const int m0 = mb * 32;
    const int n0 = nb * 128 + sg * 16;
    if (m0 >= M || n0 >= N) return;

    const int K32 = K >> 5;
    const int rm0 = m0 + lane;
    const int rm1 = m0 + 16 + lane;
    const bool valid_m0 = (rm0 < M);
    const bool valid_m1 = (rm1 < M);
    const bool has_m1 = (m0 + 16 < M);
    const bool has_n1 = (n0 + 8 < N);

    global const ushort* arow0 = A + (size_t)min(rm0, M - 1) * (size_t)a_stride;
    global const ushort* arow1 = A + (size_t)min(rm1, M - 1) * (size_t)a_stride;

    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;

    for (int blk = 0; blk < K32; ++blk) {
        const int k0 = blk << 5;
        int8 a00 = (int8)(0), a01 = (int8)(0);
        if (valid_m0) {
            global const uint4* ap = (global const uint4*)(arow0 + k0);
            a00 = as_int8((uint8)(ap[0], ap[1]));
            a01 = as_int8((uint8)(ap[2], ap[3]));
        }
        int8 a10 = (int8)(0), a11 = (int8)(0);
        if (has_m1 && valid_m1) {
            global const uint4* ap = (global const uint4*)(arow1 + k0);
            a10 = as_int8((uint8)(ap[0], ap[1]));
            a11 = as_int8((uint8)(ap[2], ap[3]));
        }

        // First 8 N-rows [n0 .. n0+7]: coalesced 16-byte subgroup reads on W!
        {
            ushort w0a[8], w1a[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int nr = min(n0 + r, N - 1);
                const uint e8 = (uint)W_sc[(size_t)nr * (size_t)K32 + (size_t)blk];
                global const uchar* wr = W + (size_t)nr * (size_t)K + k0;
                const uint b0 = (uint)wr[lane];
                const uint b1 = (uint)wr[16 + lane];
                if (e8 >= 8u && e8 <= 246u) {
                    const uint eb = (e8 - 7u) << 7;
                    const float sc = nc_e8m0_to_f(e8) * 256.0f;
                    w0a[r] = (ushort)nc_e4m3_to_bf16_u16(b0, eb, sc);
                    w1a[r] = (ushort)nc_e4m3_to_bf16_u16(b1, eb, sc);
                } else {
                    const float sc = nc_e8m0_to_f(e8) * 256.0f;
                    w0a[r] = nc_f2bf(nc_e4m3_raw(b0) * sc);
                    w1a[r] = nc_f2bf(nc_e4m3_raw(b1) * sc);
                }
            }
            const short8 w0 = as_short8(vload8(0, w0a));
            const short8 w1 = as_short8(vload8(0, w1a));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, a00, c00);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, a01, c00);
            if (has_m1) {
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, a10, c10);
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, a11, c10);
            }
        }
        // Second 8 N-rows [n0+8 .. n0+15]
        if (has_n1) {
            ushort w0a[8], w1a[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int nr = min(n0 + 8 + r, N - 1);
                const uint e8 = (uint)W_sc[(size_t)nr * (size_t)K32 + (size_t)blk];
                global const uchar* wr = W + (size_t)nr * (size_t)K + k0;
                const uint b0 = (uint)wr[lane];
                const uint b1 = (uint)wr[16 + lane];
                if (e8 >= 8u && e8 <= 246u) {
                    const uint eb = (e8 - 7u) << 7;
                    const float sc = nc_e8m0_to_f(e8) * 256.0f;
                    w0a[r] = (ushort)nc_e4m3_to_bf16_u16(b0, eb, sc);
                    w1a[r] = (ushort)nc_e4m3_to_bf16_u16(b1, eb, sc);
                } else {
                    const float sc = nc_e8m0_to_f(e8) * 256.0f;
                    w0a[r] = nc_f2bf(nc_e4m3_raw(b0) * sc);
                    w1a[r] = nc_f2bf(nc_e4m3_raw(b1) * sc);
                }
            }
            const short8 w0 = as_short8(vload8(0, w0a));
            const short8 w1 = as_short8(vload8(0, w1a));
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, a00, c01);
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, a01, c01);
            if (has_m1) {
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, a10, c11);
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, a11, c11);
            }
        }
    }

    if (valid_m0) {
        global ushort* crow = C + (size_t)rm0 * (size_t)c_stride + (size_t)(c_col_off + n0);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r < N) crow[r] = nc_f2bf(c00[r]);
            if (has_n1 && n0 + 8 + r < N) crow[8 + r] = nc_f2bf(c01[r]);
        }
    }
    if (has_m1 && valid_m1) {
        global ushort* crow = C + (size_t)rm1 * (size_t)c_stride + (size_t)(c_col_off + n0);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r < N) crow[r] = nc_f2bf(c10[r]);
            if (has_n1 && n0 + 8 + r < N) crow[8 + r] = nc_f2bf(c11[r]);
        }
    }
}

#endif

// 128-GRF High-Bandwidth Vectorized BF16 Decode/Verify GEMV (M = 1..4, out_f32 = 0|1).
// 8 subgroups/WG (Local=128) -> 2x L1 activation sharing & 2x fewer WG launches; branchless M==1 fast path (ndiff=0)!
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_gemv_bf16(
    global const ushort* restrict A, // [M, a_stride] BF16
    global const ushort* restrict W, // [N, K] BF16
    global void*         restrict C, // [M, c_stride] BF16 or FP32
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off, const int out_f32
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    global const ushort* wrow = W + (size_t)n * (size_t)K;
    if (M == 1) {
        float acc0 = 0.0f;
        for (int k = lane * 8; k < K; k += 128) {
            ushort8 wv = as_ushort8(*(global const uint4*)(wrow + k));
            ushort8 av = as_ushort8(*(global const uint4*)(A + k));
            acc0 += nc_bf2f(av.s0)*nc_bf2f(wv.s0) + nc_bf2f(av.s1)*nc_bf2f(wv.s1)
                  + nc_bf2f(av.s2)*nc_bf2f(wv.s2) + nc_bf2f(av.s3)*nc_bf2f(wv.s3)
                  + nc_bf2f(av.s4)*nc_bf2f(wv.s4) + nc_bf2f(av.s5)*nc_bf2f(wv.s5)
                  + nc_bf2f(av.s6)*nc_bf2f(wv.s6) + nc_bf2f(av.s7)*nc_bf2f(wv.s7);
        }
        float t0 = sub_group_reduce_add(acc0);
        if (lane == 0) {
            size_t o0 = (size_t)(c_col_off + n);
            if (out_f32) ((global float*)C)[o0] = t0;
            else         ((global ushort*)C)[o0] = nc_f2bf(t0);
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k = lane * 8; k < K; k += 128) {
        ushort8 wv = as_ushort8(*(global const uint4*)(wrow + k));
        float w0 = nc_bf2f(wv.s0), w1 = nc_bf2f(wv.s1), w2 = nc_bf2f(wv.s2), w3 = nc_bf2f(wv.s3);
        float w4 = nc_bf2f(wv.s4), w5 = nc_bf2f(wv.s5), w6 = nc_bf2f(wv.s6), w7 = nc_bf2f(wv.s7);
        {
            ushort8 av = as_ushort8(*(global const uint4*)(A + k));
            acc0 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)a_stride + k));
            acc1 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        if (M > 2) {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)2 * a_stride + k));
            acc2 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        if (M > 3) {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)3 * a_stride + k));
            acc3 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
    }
    float t0 = sub_group_reduce_add(acc0);
    float t1 = sub_group_reduce_add(acc1);
    float t2 = (M > 2) ? sub_group_reduce_add(acc2) : 0.0f;
    float t3 = (M > 3) ? sub_group_reduce_add(acc3) : 0.0f;
    if (lane == 0) {
        size_t o0 = (size_t)(c_col_off + n);
        if (out_f32) {
            ((global float*)C)[o0] = t0;
            ((global float*)C)[o0 + (size_t)c_stride] = t1;
            if (M > 2) ((global float*)C)[o0 + (size_t)2 * c_stride] = t2;
            if (M > 3) ((global float*)C)[o0 + (size_t)3 * c_stride] = t3;
        } else {
            ((global ushort*)C)[o0] = nc_f2bf(t0);
            ((global ushort*)C)[o0 + (size_t)c_stride] = nc_f2bf(t1);
            if (M > 2) ((global ushort*)C)[o0 + (size_t)2 * c_stride] = nc_f2bf(t2);
            if (M > 3) ((global ushort*)C)[o0 + (size_t)3 * c_stride] = nc_f2bf(t3);
        }
    }
}

// 128-GRF High-MBU Narrow BF16 Router GEMV (N <= 1024, M = 1..4, FP32 output).
// 1 output row per WG with 4 subgroups cooperatively splitting K -> 512 WGs on B70 (>=80% MBU vs 20% MBU!).
// Deterministic fixed reduction order sg[0]+sg[1]+sg[2]+sg[3] -> 100% M-invariant (ndiff=0)!
// Grid: (N, 1, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_narrow_gemv_f32(
    global const ushort* restrict A,
    global const ushort* restrict W,
    global float*        restrict C,
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    const int n = (int)get_group_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    global const ushort* wrow = W + (size_t)n * (size_t)K;
    local float sg_red[4][4];
    if (M == 1) {
        float acc0 = 0.0f;
        for (int k = (sg * 16 + lane) * 8; k < K; k += 512) {
            ushort8 wv = as_ushort8(*(global const uint4*)(wrow + k));
            ushort8 av = as_ushort8(*(global const uint4*)(A + k));
            acc0 += nc_bf2f(av.s0)*nc_bf2f(wv.s0) + nc_bf2f(av.s1)*nc_bf2f(wv.s1)
                  + nc_bf2f(av.s2)*nc_bf2f(wv.s2) + nc_bf2f(av.s3)*nc_bf2f(wv.s3)
                  + nc_bf2f(av.s4)*nc_bf2f(wv.s4) + nc_bf2f(av.s5)*nc_bf2f(wv.s5)
                  + nc_bf2f(av.s6)*nc_bf2f(wv.s6) + nc_bf2f(av.s7)*nc_bf2f(wv.s7);
        }
        float s0 = sub_group_reduce_add(acc0);
        if (lane == 0) sg_red[0][sg] = s0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0 && lane == 0) {
            C[(size_t)(c_col_off + n)] = (sg_red[0][0] + sg_red[0][1]) + (sg_red[0][2] + sg_red[0][3]);
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k = (sg * 16 + lane) * 8; k < K; k += 512) {
        ushort8 wv = as_ushort8(*(global const uint4*)(wrow + k));
        float w0 = nc_bf2f(wv.s0), w1 = nc_bf2f(wv.s1), w2 = nc_bf2f(wv.s2), w3 = nc_bf2f(wv.s3);
        float w4 = nc_bf2f(wv.s4), w5 = nc_bf2f(wv.s5), w6 = nc_bf2f(wv.s6), w7 = nc_bf2f(wv.s7);
        {
            ushort8 av = as_ushort8(*(global const uint4*)(A + k));
            acc0 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)a_stride + k));
            acc1 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        if (M > 2) {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)2 * (size_t)a_stride + k));
            acc2 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        if (M > 3) {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)3 * (size_t)a_stride + k));
            acc3 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
    }
    float s0 = sub_group_reduce_add(acc0);
    float s1 = sub_group_reduce_add(acc1);
    float s2 = (M > 2) ? sub_group_reduce_add(acc2) : 0.0f;
    float s3 = (M > 3) ? sub_group_reduce_add(acc3) : 0.0f;
    if (lane == 0) {
        sg_red[0][sg] = s0; sg_red[1][sg] = s1; sg_red[2][sg] = s2; sg_red[3][sg] = s3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        size_t o0 = (size_t)(c_col_off + n);
        C[o0] = (sg_red[0][0] + sg_red[0][1]) + (sg_red[0][2] + sg_red[0][3]);
        C[o0 + (size_t)c_stride] = (sg_red[1][0] + sg_red[1][1]) + (sg_red[1][2] + sg_red[1][3]);
        if (M > 2) C[o0 + (size_t)2 * (size_t)c_stride] = (sg_red[2][0] + sg_red[2][1]) + (sg_red[2][2] + sg_red[2][3]);
        if (M > 3) C[o0 + (size_t)3 * (size_t)c_stride] = (sg_red[3][0] + sg_red[3][1]) + (sg_red[3][2] + sg_red[3][3]);
    }
}

// 128-GRF High-Bandwidth W8A16 Per-Row INT8 Decode/Verify GEMV (M = 1..4, out_f32 = 0|1).
// Used for fast INT8 lm_head (0.75 GiB vs 1.50 GiB -> 2x faster lm_head on every decode & MTP step!).
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
// 128-GRF 0-SLM 0-Barrier 2-Rows/SG 256B-Burst W8A16 Per-Row INT8 Decode/Verify GEMV (M = 1..4)!
// * 8 SGs/WG (Local=128) x 2 rows/SG = 16 rows/WG -> converts A[0..M-1] ONCE per 2 rows (2x less A L1 & ALU!),
//   ZERO SLM, ZERO barriers, 100% 256B contiguous weight bursts, identical K-order across M=1..4 (ndiff=0)!
// Grid: (ceil(N / 16), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_i8_row_gemv(
    global const ushort* restrict A,     // [M, a_stride] BF16
    global const char*   restrict W,     // [N, K] INT8
    global const float*  restrict W_sc,  // [N] FP32 per-row scale
    global void*         restrict C,     // [M, c_stride] BF16 or FP32
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off, const int out_f32
) {
    const int n0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N) return;
    const int has1 = (n0 + 1 < N);
    const int n1 = has1 ? (n0 + 1) : n0;

    global const char* wrow0 = W + (size_t)n0 * (size_t)K;
    global const char* wrow1 = W + (size_t)n1 * (size_t)K;
    const float sc0 = W_sc[n0];
    const float sc1 = W_sc[n1];

    if (M == 1) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int k = lane * 16; k < K; k += 256) {
            const char16 wq0 = as_char16(*(global const uint4*)(wrow0 + k));
            const char16 wq1 = as_char16(*(global const uint4*)(wrow1 + k));
            global const uint4* ap = (global const uint4*)(A + k);
            const ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
            const float8 af0 = (float8)(nc_bf2f(a0.s0), nc_bf2f(a0.s1), nc_bf2f(a0.s2), nc_bf2f(a0.s3),
                                        nc_bf2f(a0.s4), nc_bf2f(a0.s5), nc_bf2f(a0.s6), nc_bf2f(a0.s7));
            const float8 af1 = (float8)(nc_bf2f(a1.s0), nc_bf2f(a1.s1), nc_bf2f(a1.s2), nc_bf2f(a1.s3),
                                        nc_bf2f(a1.s4), nc_bf2f(a1.s5), nc_bf2f(a1.s6), nc_bf2f(a1.s7));
            {
                const float8 p = af0 * convert_float8(wq0.lo) + af1 * convert_float8(wq0.hi);
                acc0 += (p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7);
            }
            {
                const float8 p = af0 * convert_float8(wq1.lo) + af1 * convert_float8(wq1.hi);
                acc1 += (p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7);
            }
        }
        const float t0 = sub_group_reduce_add(acc0) * sc0;
        const float t1 = sub_group_reduce_add(acc1) * sc1;
        if (lane == 0) {
            const size_t o0 = (size_t)(c_col_off + n0);
            if (out_f32) {
                ((global float*)C)[o0] = t0;
                if (has1) ((global float*)C)[o0 + 1] = t1;
            } else {
                ((global ushort*)C)[o0] = nc_f2bf(t0);
                if (has1) ((global ushort*)C)[o0 + 1] = nc_f2bf(t1);
            }
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    for (int k = lane * 16; k < K; k += 256) {
        const char16 wq0 = as_char16(*(global const uint4*)(wrow0 + k));
        const char16 wq1 = as_char16(*(global const uint4*)(wrow1 + k));
        const float8 w0_lo = convert_float8(wq0.lo), w0_hi = convert_float8(wq0.hi);
        const float8 w1_lo = convert_float8(wq1.lo), w1_hi = convert_float8(wq1.hi);
        #define NC_I8_2R_DOT(ROW, ACC0, ACC1) { \
            global const uint4* ap = (global const uint4*)(A + (size_t)(ROW) * (size_t)a_stride + k); \
            const ushort8 u0 = as_ushort8(ap[0]), u1 = as_ushort8(ap[1]); \
            const float8 af0 = (float8)(nc_bf2f(u0.s0), nc_bf2f(u0.s1), nc_bf2f(u0.s2), nc_bf2f(u0.s3), \
                                        nc_bf2f(u0.s4), nc_bf2f(u0.s5), nc_bf2f(u0.s6), nc_bf2f(u0.s7)); \
            const float8 af1 = (float8)(nc_bf2f(u1.s0), nc_bf2f(u1.s1), nc_bf2f(u1.s2), nc_bf2f(u1.s3), \
                                        nc_bf2f(u1.s4), nc_bf2f(u1.s5), nc_bf2f(u1.s6), nc_bf2f(u1.s7)); \
            { float8 p = af0 * w0_lo + af1 * w0_hi; ACC0 += (p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7); } \
            { float8 p = af0 * w1_lo + af1 * w1_hi; ACC1 += (p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7); } \
        }
        NC_I8_2R_DOT(0, a00, a10);
        NC_I8_2R_DOT(1, a01, a11);
        if (M > 2) NC_I8_2R_DOT(2, a02, a12);
        if (M > 3) NC_I8_2R_DOT(3, a03, a13);
        #undef NC_I8_2R_DOT
    }
    const float r00 = sub_group_reduce_add(a00) * sc0, r10 = sub_group_reduce_add(a10) * sc1;
    const float r01 = sub_group_reduce_add(a01) * sc0, r11 = sub_group_reduce_add(a11) * sc1;
    const float r02 = (M > 2) ? (sub_group_reduce_add(a02) * sc0) : 0.0f;
    const float r12 = (M > 2) ? (sub_group_reduce_add(a12) * sc1) : 0.0f;
    const float r03 = (M > 3) ? (sub_group_reduce_add(a03) * sc0) : 0.0f;
    const float r13 = (M > 3) ? (sub_group_reduce_add(a13) * sc1) : 0.0f;
    if (lane == 0) {
        const size_t o0 = (size_t)(c_col_off + n0);
        if (out_f32) {
            ((global float*)C)[o0] = r00;
            ((global float*)C)[o0 + (size_t)c_stride] = r01;
            if (M > 2) ((global float*)C)[o0 + (size_t)2 * c_stride] = r02;
            if (M > 3) ((global float*)C)[o0 + (size_t)3 * c_stride] = r03;
            if (has1) {
                ((global float*)C)[o0 + 1] = r10;
                ((global float*)C)[o0 + 1 + (size_t)c_stride] = r11;
                if (M > 2) ((global float*)C)[o0 + 1 + (size_t)2 * c_stride] = r12;
                if (M > 3) ((global float*)C)[o0 + 1 + (size_t)3 * c_stride] = r13;
            }
        } else {
            ((global ushort*)C)[o0] = nc_f2bf(r00);
            ((global ushort*)C)[o0 + (size_t)c_stride] = nc_f2bf(r01);
            if (M > 2) ((global ushort*)C)[o0 + (size_t)2 * c_stride] = nc_f2bf(r02);
            if (M > 3) ((global ushort*)C)[o0 + (size_t)3 * c_stride] = nc_f2bf(r03);
            if (has1) {
                ((global ushort*)C)[o0 + 1] = nc_f2bf(r10);
                ((global ushort*)C)[o0 + 1 + (size_t)c_stride] = nc_f2bf(r11);
                if (M > 2) ((global ushort*)C)[o0 + 1 + (size_t)2 * c_stride] = nc_f2bf(r12);
                if (M > 3) ((global ushort*)C)[o0 + 1 + (size_t)3 * c_stride] = nc_f2bf(r13);
            }
        }
    }
}

// 128-GRF 0-SLM 0-Barrier 2-Rows/SG 256B-Burst Q4_0 (group-32 INT4 + FP16 scale) MTP-Only Shadow Head GEMV (M = 1)!
// Cuts 3x MTP draft lm_head latency in HALF (0.674 -> ~0.35 ms/draft = -0.95 ms/round, 100% target ndiff=0)!
// Grid: (ceil(N / 16), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_q4_0_gemv_f32(
    global const ushort* restrict A,     // [1, K] BF16
    global const uchar*  restrict W_q4,  // [N, K/2] packed unsigned 4-bit (val = nibble - 8)
    global const ushort* restrict W_sc,  // [N, K/32] BF16 per-32 scale
    global float*        restrict C,     // [N] FP32
    const int N, const int K
) {
    const int n0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N) return;
    const int has1 = (n0 + 1 < N);
    const int n1 = has1 ? (n0 + 1) : n0;
    const int K2 = K >> 1;
    const int K32 = K >> 5;
    global const uchar* wrow0 = W_q4 + (size_t)n0 * (size_t)K2;
    global const uchar* wrow1 = W_q4 + (size_t)n1 * (size_t)K2;
    global const ushort* srow0 = W_sc + (size_t)n0 * (size_t)K32;
    global const ushort* srow1 = W_sc + (size_t)n1 * (size_t)K32;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int kb0 = 0; kb0 < K32; kb0 += 16) {
        const int kb = kb0 + lane;
        if (kb < K32) {
            const float sc0 = nc_bf2f(srow0[kb]);
            const float sc1 = nc_bf2f(srow1[kb]);
            const uint4 wv0 = *(global const uint4*)(wrow0 + (kb << 4));
            const uint4 wv1 = *(global const uint4*)(wrow1 + (kb << 4));
            global const uint4* ap = (global const uint4*)(A + (kb << 5));
            const ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
            const ushort8 a2 = as_ushort8(ap[2]), a3 = as_ushort8(ap[3]);
            const float8 af0 = (float8)(nc_bf2f(a0.s0), nc_bf2f(a0.s1), nc_bf2f(a0.s2), nc_bf2f(a0.s3),
                                        nc_bf2f(a0.s4), nc_bf2f(a0.s5), nc_bf2f(a0.s6), nc_bf2f(a0.s7));
            const float8 af1 = (float8)(nc_bf2f(a1.s0), nc_bf2f(a1.s1), nc_bf2f(a1.s2), nc_bf2f(a1.s3),
                                        nc_bf2f(a1.s4), nc_bf2f(a1.s5), nc_bf2f(a1.s6), nc_bf2f(a1.s7));
            const float8 af2 = (float8)(nc_bf2f(a2.s0), nc_bf2f(a2.s1), nc_bf2f(a2.s2), nc_bf2f(a2.s3),
                                        nc_bf2f(a2.s4), nc_bf2f(a2.s5), nc_bf2f(a2.s6), nc_bf2f(a2.s7));
            const float8 af3 = (float8)(nc_bf2f(a3.s0), nc_bf2f(a3.s1), nc_bf2f(a3.s2), nc_bf2f(a3.s3),
                                        nc_bf2f(a3.s4), nc_bf2f(a3.s5), nc_bf2f(a3.s6), nc_bf2f(a3.s7));
            #define NC_Q4_U32_F8(U) (float8)( \
                (float)((int)((U) & 15u) - 8), (float)((int)(((U) >> 4) & 15u) - 8), \
                (float)((int)(((U) >> 8) & 15u) - 8), (float)((int)(((U) >> 12) & 15u) - 8), \
                (float)((int)(((U) >> 16) & 15u) - 8), (float)((int)(((U) >> 20) & 15u) - 8), \
                (float)((int)(((U) >> 24) & 15u) - 8), (float)((int)(((U) >> 28) & 15u) - 8))
            {
                const float8 p = af0 * NC_Q4_U32_F8(wv0.x) + af1 * NC_Q4_U32_F8(wv0.y)
                               + af2 * NC_Q4_U32_F8(wv0.z) + af3 * NC_Q4_U32_F8(wv0.w);
                acc0 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc0;
            }
            {
                const float8 p = af0 * NC_Q4_U32_F8(wv1.x) + af1 * NC_Q4_U32_F8(wv1.y)
                               + af2 * NC_Q4_U32_F8(wv1.z) + af3 * NC_Q4_U32_F8(wv1.w);
                acc1 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc1;
            }
            #undef NC_Q4_U32_F8
        }
    }
    const float t0 = sub_group_reduce_add(acc0);
    const float t1 = sub_group_reduce_add(acc1);
    if (lane == 0) {
        C[n0] = t0;
        if (has1) C[n0 + 1] = t1;
    }
}

// Intel's BF16 conversion on complete tiles. Keep the bit-shift path on tails.
inline __attribute__((always_inline)) float8 nc_expand_bf8(ushort8 v, int full) {
    if (!full) return as_float8(convert_uint8(v) << 16);
    return (float8)(xe2_bf16_to_f32(v.s0), xe2_bf16_to_f32(v.s1), xe2_bf16_to_f32(v.s2), xe2_bf16_to_f32(v.s3),
                    xe2_bf16_to_f32(v.s4), xe2_bf16_to_f32(v.s5), xe2_bf16_to_f32(v.s6), xe2_bf16_to_f32(v.s7));
}

// Each subgroup shares its BF16 input between two output channels. Both the
// general kernel and the full tiles use the same lane assignment and K order.
inline __attribute__((always_inline)) void nc_fp8_u8_gemv_impl(
    global const ushort* restrict A,     // [M, a_stride] BF16
    global const uchar*  restrict W,     // [N, K] E4M3FN
    global const uchar*  restrict W_sc,  // [N, K/32] UE8M0
    global ushort*       restrict C,     // [M, c_stride] BF16
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off,
    const int groups, const int full
) {
    const int n0 = ((int)get_group_id(0) * groups + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (!full && n0 >= N) return;
    const int has1 = full || n0 + 1 < N;
    const int n1 = has1 ? (n0 + 1) : n0;

    const int K32 = K >> 5;
    const int bsub = lane >> 1, hh = lane & 1;
    global const uchar* wrow0 = W + (size_t)n0 * (size_t)K;
    global const uchar* srow0 = W_sc + (size_t)n0 * (size_t)K32;
    global const uchar* wrow1 = W + (size_t)n1 * (size_t)K;
    global const uchar* srow1 = W_sc + (size_t)n1 * (size_t)K32;

    if (M == 1) {
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll 2
        for (int kb0 = 0; kb0 < K32; kb0 += 8) {
            const int kb = kb0 + bsub;
            if (full || kb < K32) {
                const int k = (kb << 5) + (hh << 4);
                const float sc0 = nc_e8m0_to_f((uint)srow0[kb]) * 256.0f;
                const float sc1 = nc_e8m0_to_f((uint)srow1[kb]) * 256.0f;
                const uint4 wq0 = *(global const uint4*)(wrow0 + k);
                const uint4 wq1 = *(global const uint4*)(wrow1 + k);
                global const uint4* ap = (global const uint4*)(A + k);
                const ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                const float8 af0 = nc_expand_bf8(a0, full);
                const float8 af1 = nc_expand_bf8(a1, full);
                {
                    const float8 p = af0 * nc_e4m3_u32x2_to_f8(wq0.x, wq0.y)
                                   + af1 * nc_e4m3_u32x2_to_f8(wq0.z, wq0.w);
                    acc0 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc0;
                }
                {
                    const float8 p = af0 * nc_e4m3_u32x2_to_f8(wq1.x, wq1.y)
                                   + af1 * nc_e4m3_u32x2_to_f8(wq1.z, wq1.w);
                    acc1 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc1;
                }
            }
        }
        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = sub_group_reduce_add(acc1);
        if (lane == 0) {
            const size_t o0 = (size_t)(c_col_off + n0);
            C[o0] = nc_f2bf(t0);
            if (has1) C[o0 + 1] = nc_f2bf(t1);
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    for (int kb0 = 0; kb0 < K32; kb0 += 8) {
        const int kb = kb0 + bsub;
        if (full || kb < K32) {
            const int k = (kb << 5) + (hh << 4);
            const float sc0 = nc_e8m0_to_f((uint)srow0[kb]) * 256.0f;
            const float sc1 = nc_e8m0_to_f((uint)srow1[kb]) * 256.0f;
            const uint4 wq0 = *(global const uint4*)(wrow0 + k);
            const uint4 wq1 = *(global const uint4*)(wrow1 + k);
            const float8 w0_lo = nc_e4m3_u32x2_to_f8(wq0.x, wq0.y);
            const float8 w0_hi = nc_e4m3_u32x2_to_f8(wq0.z, wq0.w);
            const float8 w1_lo = nc_e4m3_u32x2_to_f8(wq1.x, wq1.y);
            const float8 w1_hi = nc_e4m3_u32x2_to_f8(wq1.z, wq1.w);
            #define NC_FP8_2R_DOT(ROW, ACC0, ACC1) { \
                global const uint4* ap = (global const uint4*)(A + (size_t)(ROW) * (size_t)a_stride + k); \
                const ushort16 wide = M == 4 && full ? as_ushort16(vload8(0, (global const uint*)ap)) : \
                                         (ushort16)(as_ushort8(ap[0]), as_ushort8(ap[1])); \
                const ushort8 u0 = wide.lo, u1 = wide.hi; \
                const float8 af0 = nc_expand_bf8(u0, full); \
                const float8 af1 = nc_expand_bf8(u1, full); \
                { float8 p = af0 * w0_lo + af1 * w0_hi; ACC0 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc0; } \
                { float8 p = af0 * w1_lo + af1 * w1_hi; ACC1 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc1; } \
            }
            NC_FP8_2R_DOT(0, a00, a10);
            NC_FP8_2R_DOT(1, a01, a11);
            if (M > 2) NC_FP8_2R_DOT(2, a02, a12);
            if (M > 3) NC_FP8_2R_DOT(3, a03, a13);
            #undef NC_FP8_2R_DOT
        }
    }
    const float r00 = sub_group_reduce_add(a00), r10 = sub_group_reduce_add(a10);
    const float r01 = sub_group_reduce_add(a01), r11 = sub_group_reduce_add(a11);
    const float r02 = (M > 2) ? sub_group_reduce_add(a02) : 0.0f;
    const float r12 = (M > 2) ? sub_group_reduce_add(a12) : 0.0f;
    const float r03 = (M > 3) ? sub_group_reduce_add(a03) : 0.0f;
    const float r13 = (M > 3) ? sub_group_reduce_add(a13) : 0.0f;
    if (lane == 0) {
        const size_t o0 = (size_t)(c_col_off + n0);
        C[o0] = nc_f2bf(r00);
        C[o0 + (size_t)c_stride] = nc_f2bf(r01);
        if (M > 2) C[o0 + (size_t)2 * (size_t)c_stride] = nc_f2bf(r02);
        if (M > 3) C[o0 + (size_t)3 * (size_t)c_stride] = nc_f2bf(r03);
        if (has1) {
            C[o0 + 1] = nc_f2bf(r10);
            C[o0 + 1 + (size_t)c_stride] = nc_f2bf(r11);
            if (M > 2) C[o0 + 1 + (size_t)2 * (size_t)c_stride] = nc_f2bf(r12);
            if (M > 3) C[o0 + 1 + (size_t)3 * (size_t)c_stride] = nc_f2bf(r13);
        }
    }
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_u8_gemv_bf16(
    global const ushort* restrict A,     // [M, a_stride] BF16
    global const uchar*  restrict W,     // [N, K] E4M3FN
    global const uchar*  restrict W_sc,  // [N, K/32] UE8M0
    global ushort*       restrict C,     // [M, c_stride] BF16
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    nc_fp8_u8_gemv_impl(A, W, W_sc, C, M, N, K, a_stride, c_stride, c_col_off, 8, 0);
}

#ifdef NC_DECODE128_ONLY
// Specialize complete 8 x 256 output/input tiles by token count. The general
// entry point above still handles edge tiles and older packs keep working.
#define NC_FP8_FULL(NAME, ROWS) \
__attribute__((reqd_work_group_size(64, 1, 1))) \
__attribute__((intel_reqd_sub_group_size(NC_SG))) \
kernel void NAME(global const ushort* restrict A, global const uchar* restrict W, \
                 global const uchar* restrict W_sc, global ushort* restrict C, \
                 const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off) { \
    nc_fp8_u8_gemv_impl(A, W, W_sc, C, ROWS, N, K, a_stride, c_stride, c_col_off, 4, 1); \
}
NC_FP8_FULL(nc_fp8_u8_gemv_bf16_full_m1, 1)
NC_FP8_FULL(nc_fp8_u8_gemv_bf16_full_m2, 2)
NC_FP8_FULL(nc_fp8_u8_gemv_bf16_full_m3, 3)
NC_FP8_FULL(nc_fp8_u8_gemv_bf16_full_m4, 4)
#undef NC_FP8_FULL
#endif

// 128-GRF High-MBU Narrow FP8 E4M3 (1x32 UE8M0) Decode/Verify GEMV (N <= 1024, M = 1..4, K % 512 == 0).
// 1 output row per WG with 4 subgroups cooperatively splitting K -> 768 WGs on moe_down (8x higher occupancy, >=85% MBU!).
// Deterministic fixed reduction order (sg0+sg1)+(sg2+sg3) -> 100% M-invariant (ndiff=0)!
// Grid: (N, 1, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_narrow_gemv_bf16(
    global const ushort* restrict A,     // [M, a_stride] BF16
    global const uchar*  restrict W,     // [N, K] E4M3FN
    global const uchar*  restrict W_sc,  // [N, K/32] UE8M0
    global ushort*       restrict C,     // [M, c_stride] BF16
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    const int n = (int)get_group_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    const int K32 = K >> 5;
    const int bsub = lane >> 1, hh = lane & 1;
    global const uchar* wrow = W + (size_t)n * (size_t)K;
    global const uchar* srow = W_sc + (size_t)n * (size_t)K32;
    local float sg_red[4][4];

    if (M == 1) {
        float acc0 = 0.0f;
        for (int kb0 = sg * 8; kb0 < K32; kb0 += 32) {
            const int kb = kb0 + bsub;
            if (kb < K32) {
                const float sc = nc_e8m0_to_f((uint)srow[kb]) * 256.0f;
                const int k = (kb << 5) + (hh << 4);
                const uint4 wq = *(global const uint4*)(wrow + k);
                const float8 wf0 = nc_e4m3_u32x2_to_f8(wq.x, wq.y);
                const float8 wf1 = nc_e4m3_u32x2_to_f8(wq.z, wq.w);
                global const uint4* ap = (global const uint4*)(A + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc0 += d * sc;
            }
        }
        float s0 = sub_group_reduce_add(acc0);
        if (lane == 0) sg_red[0][sg] = s0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0 && lane == 0) {
            C[(size_t)(c_col_off + n)] = nc_f2bf((sg_red[0][0] + sg_red[0][1]) + (sg_red[0][2] + sg_red[0][3]));
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb0 = sg * 8; kb0 < K32; kb0 += 32) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const float sc = nc_e8m0_to_f((uint)srow[kb]) * 256.0f;
            const int k = (kb << 5) + (hh << 4);
            const uint4 wq = *(global const uint4*)(wrow + k);
            const float8 wf0 = nc_e4m3_u32x2_to_f8(wq.x, wq.y);
            const float8 wf1 = nc_e4m3_u32x2_to_f8(wq.z, wq.w);
            {
                global const uint4* ap = (global const uint4*)(A + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc0 += d * sc;
            }
            {
                global const uint4* ap = (global const uint4*)(A + (size_t)a_stride + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc1 += d * sc;
            }
            if (M > 2) {
                global const uint4* ap = (global const uint4*)(A + (size_t)2 * (size_t)a_stride + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc2 += d * sc;
            }
            if (M > 3) {
                global const uint4* ap = (global const uint4*)(A + (size_t)3 * (size_t)a_stride + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc3 += d * sc;
            }
        }
    }
    float s0 = sub_group_reduce_add(acc0);
    float s1 = sub_group_reduce_add(acc1);
    float s2 = (M > 2) ? sub_group_reduce_add(acc2) : 0.0f;
    float s3 = (M > 3) ? sub_group_reduce_add(acc3) : 0.0f;
    if (lane == 0) {
        sg_red[0][sg] = s0; sg_red[1][sg] = s1; sg_red[2][sg] = s2; sg_red[3][sg] = s3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        size_t o0 = (size_t)(c_col_off + n);
        C[o0] = nc_f2bf((sg_red[0][0] + sg_red[0][1]) + (sg_red[0][2] + sg_red[0][3]));
        C[o0 + (size_t)c_stride] = nc_f2bf((sg_red[1][0] + sg_red[1][1]) + (sg_red[1][2] + sg_red[1][3]));
        if (M > 2) C[o0 + (size_t)2 * c_stride] = nc_f2bf((sg_red[2][0] + sg_red[2][1]) + (sg_red[2][2] + sg_red[2][3]));
        if (M > 3) C[o0 + (size_t)3 * c_stride] = nc_f2bf((sg_red[3][0] + sg_red[3][1]) + (sg_red[3][2] + sg_red[3][3]));
    }
}

// ============================================================================================================
// M = 5..16 Single-Pass Row-Invariant Weight-Sharing GEMV Twins (128-GRF, 0 B spill, ndiff=0 vs M=1!).
// Used by shared multi-slot decode steps (M=5..16) and non-slot FP8 M=5..8 tails so weights are read ONCE
// instead of ceil(M/4) times (2x less weight traffic at M=8, 4x less at M=16, exact K-reduction order!).
// ============================================================================================================

#define NC_M16_SWITCH(M, BODY) \
    BODY(0, a0); BODY(1, a1); BODY(2, a2); BODY(3, a3); \
    if ((M) > 4)  { BODY(4,  a4);  } \
    if ((M) > 5)  { BODY(5,  a5);  } \
    if ((M) > 6)  { BODY(6,  a6);  } \
    if ((M) > 7)  { BODY(7,  a7);  } \
    if ((M) > 8)  { BODY(8,  a8);  } \
    if ((M) > 9)  { BODY(9,  a9);  } \
    if ((M) > 10) { BODY(10, a10); } \
    if ((M) > 11) { BODY(11, a11); } \
    if ((M) > 12) { BODY(12, a12); } \
    if ((M) > 13) { BODY(13, a13); } \
    if ((M) > 14) { BODY(14, a14); } \
    if ((M) > 15) { BODY(15, a15); }

// 1 row/SG x 8 SGs/WG (Local=128) -> 16 FP32 accumulators/thread, 1x weight read across M=1..16!
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_gemv_bf16_m16(
    global const ushort* restrict A,
    global const ushort* restrict W,
    global void*         restrict C,
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off, const int out_f32
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;
    global const ushort* wrow = W + (size_t)n * (size_t)K;
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;
    for (int k = lane * 8; k < K; k += 128) {
        const ushort8 wv = as_ushort8(*(global const uint4*)(wrow + k));
        const float w0 = nc_bf2f(wv.s0), w1 = nc_bf2f(wv.s1), w2 = nc_bf2f(wv.s2), w3 = nc_bf2f(wv.s3);
        const float w4 = nc_bf2f(wv.s4), w5 = nc_bf2f(wv.s5), w6 = nc_bf2f(wv.s6), w7 = nc_bf2f(wv.s7);
        #define NC_BF16_M16_DOT(R, ACC) { \
            const ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)(R) * (size_t)a_stride + k)); \
            ACC += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3 \
                 + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7; \
        }
        NC_M16_SWITCH(M, NC_BF16_M16_DOT)
        #undef NC_BF16_M16_DOT
    }
    const size_t o0 = (size_t)(c_col_off + n);
    #define NC_BF16_M16_RED(R, ACC) { \
        const float t = sub_group_reduce_add(ACC); \
        if (lane == 0) { \
            if (out_f32) ((global float*)C)[o0 + (size_t)(R) * (size_t)c_stride] = t; \
            else         ((global ushort*)C)[o0 + (size_t)(R) * (size_t)c_stride] = nc_f2bf(t); \
        } \
    }
    NC_M16_SWITCH(M, NC_BF16_M16_RED)
    #undef NC_BF16_M16_RED
}

// 1 row/WG x 4 SGs/WG (Local=64) K-split narrow BF16 router GEMV (N<=1024, M=1..16, FP32 output, 1x weight read)!
// Grid: (N, 1, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_narrow_gemv_f32_m16(
    global const ushort* restrict A,
    global const ushort* restrict W,
    global float*        restrict C,
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    const int n = (int)get_group_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;
    global const ushort* wrow = W + (size_t)n * (size_t)K;
    local float sg_red[16][4];
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;
    for (int k = (sg * 16 + lane) * 8; k < K; k += 512) {
        const ushort8 wv = as_ushort8(*(global const uint4*)(wrow + k));
        const float w0 = nc_bf2f(wv.s0), w1 = nc_bf2f(wv.s1), w2 = nc_bf2f(wv.s2), w3 = nc_bf2f(wv.s3);
        const float w4 = nc_bf2f(wv.s4), w5 = nc_bf2f(wv.s5), w6 = nc_bf2f(wv.s6), w7 = nc_bf2f(wv.s7);
        #define NC_BF16N_M16_DOT(R, ACC) { \
            const ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)(R) * (size_t)a_stride + k)); \
            ACC += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3 \
                 + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7; \
        }
        NC_M16_SWITCH(M, NC_BF16N_M16_DOT)
        #undef NC_BF16N_M16_DOT
    }
    #define NC_BF16N_M16_SG(R, ACC) { const float s = sub_group_reduce_add(ACC); if (lane == 0) sg_red[R][sg] = s; }
    NC_M16_SWITCH(M, NC_BF16N_M16_SG)
    #undef NC_BF16N_M16_SG
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        const size_t o0 = (size_t)(c_col_off + n);
        #define NC_BF16N_M16_ST(R, ACC) C[o0 + (size_t)(R) * (size_t)c_stride] = (sg_red[R][0] + sg_red[R][1]) + (sg_red[R][2] + sg_red[R][3]);
        NC_M16_SWITCH(M, NC_BF16N_M16_ST)
        #undef NC_BF16N_M16_ST
    }
}

// 1 row/SG x 8 SGs/WG (Local=128) W8A16 per-row INT8 GEMV (M=1..16, 1x weight read — huge for 262K lm_head!).
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_i8_row_gemv_m16(
    global const ushort* restrict A,
    global const char*   restrict W,
    global const float*  restrict W_sc,
    global void*         restrict C,
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off, const int out_f32
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;
    global const char* wrow = W + (size_t)n * (size_t)K;
    const float sc = W_sc[n];
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;
    for (int k = lane * 16; k < K; k += 256) {
        const char16 wq = as_char16(*(global const uint4*)(wrow + k));
        const float8 w_lo = convert_float8(wq.lo), w_hi = convert_float8(wq.hi);
        #define NC_I8_M16_DOT(R, ACC) { \
            global const uint4* ap = (global const uint4*)(A + (size_t)(R) * (size_t)a_stride + k); \
            const ushort8 u0 = as_ushort8(ap[0]), u1 = as_ushort8(ap[1]); \
            const float8 af0 = (float8)(nc_bf2f(u0.s0), nc_bf2f(u0.s1), nc_bf2f(u0.s2), nc_bf2f(u0.s3), \
                                        nc_bf2f(u0.s4), nc_bf2f(u0.s5), nc_bf2f(u0.s6), nc_bf2f(u0.s7)); \
            const float8 af1 = (float8)(nc_bf2f(u1.s0), nc_bf2f(u1.s1), nc_bf2f(u1.s2), nc_bf2f(u1.s3), \
                                        nc_bf2f(u1.s4), nc_bf2f(u1.s5), nc_bf2f(u1.s6), nc_bf2f(u1.s7)); \
            const float8 p = af0 * w_lo + af1 * w_hi; \
            ACC += (p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7); \
        }
        NC_M16_SWITCH(M, NC_I8_M16_DOT)
        #undef NC_I8_M16_DOT
    }
    const size_t o0 = (size_t)(c_col_off + n);
    #define NC_I8_M16_RED(R, ACC) { \
        const float t = sub_group_reduce_add(ACC) * sc; \
        if (lane == 0) { \
            if (out_f32) ((global float*)C)[o0 + (size_t)(R) * (size_t)c_stride] = t; \
            else         ((global ushort*)C)[o0 + (size_t)(R) * (size_t)c_stride] = nc_f2bf(t); \
        } \
    }
    NC_M16_SWITCH(M, NC_I8_M16_RED)
    #undef NC_I8_M16_RED
}

#ifdef NC_DECODE128_ONLY
// Two columns per SIMD16 subgroup, five to eight verification rows.
// Same K traversal and reduction as serial GEMV. The host checks complete
// pairs, aligned BF16 input rows and K divisible by 256.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_u8_gemv_bf16_pair8(
    global const ushort* restrict A,
    global const uchar*  restrict W,
    global const uchar*  restrict W_sc,
    global ushort*       restrict C,
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col = n * 2;
    if (col + 1 >= N || M < 5 || M > 8 || (K & 255) != 0) return;
    const int K32 = K >> 5;
    const int bsub = lane >> 1, hh = lane & 1;
    global const uchar* wrow0 = W + (size_t)col * (size_t)K;
    global const uchar* srow0 = W_sc + (size_t)col * (size_t)K32;
    global const uchar* wrow1 = wrow0 + K;
    global const uchar* srow1 = srow0 + K32;
    float a00=0,a01=0,a02=0,a03=0,a04=0,a05=0,a06=0,a07=0;
    float a10=0,a11=0,a12=0,a13=0,a14=0,a15=0,a16=0,a17=0;
    // Eight full 32-element blocks per SG. Preserve the existing
    // per-lane K traversal and FP32 addition order before reduction.
    __attribute__((opencl_unroll_hint(1)))
    for (int kb0 = 0; kb0 < K32; kb0 += 8) {
        const int kb = kb0 + bsub;
        const int k = (kb << 5) + (hh << 4);
        const float sc0 = nc_e8m0_to_f((uint)srow0[kb]) * 256.0f;
        const float sc1 = nc_e8m0_to_f((uint)srow1[kb]) * 256.0f;
        const uint4 wq0 = *(global const uint4*)(wrow0 + k);
        const uint4 wq1 = *(global const uint4*)(wrow1 + k);
        const float8 w0_lo = convert_float8(nc_e4m3_u32x2_to_h8(wq0.x, wq0.y));
        const float8 w0_hi = convert_float8(nc_e4m3_u32x2_to_h8(wq0.z, wq0.w));
        const float8 w1_lo = convert_float8(nc_e4m3_u32x2_to_h8(wq1.x, wq1.y));
        const float8 w1_hi = convert_float8(nc_e4m3_u32x2_to_h8(wq1.z, wq1.w));
        #define NC_FP8_PAIR8_DOT(ROW, ACC0, ACC1) { \
            global const uint4* ap = (global const uint4*)(A + (size_t)(ROW) * (size_t)a_stride + k); \
            const ushort8 u0 = as_ushort8(ap[0]), u1 = as_ushort8(ap[1]); \
            const float8 af0 = (float8)(nc_bf2f(u0.s0), nc_bf2f(u0.s1), nc_bf2f(u0.s2), nc_bf2f(u0.s3), \
                                        nc_bf2f(u0.s4), nc_bf2f(u0.s5), nc_bf2f(u0.s6), nc_bf2f(u0.s7)); \
            const float8 af1 = (float8)(nc_bf2f(u1.s0), nc_bf2f(u1.s1), nc_bf2f(u1.s2), nc_bf2f(u1.s3), \
                                        nc_bf2f(u1.s4), nc_bf2f(u1.s5), nc_bf2f(u1.s6), nc_bf2f(u1.s7)); \
            { float8 p = af0 * w0_lo + af1 * w0_hi; ACC0 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc0; } \
            { float8 p = af0 * w1_lo + af1 * w1_hi; ACC1 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc1; } \
        }
        NC_FP8_PAIR8_DOT(0, a00, a10);
        NC_FP8_PAIR8_DOT(1, a01, a11);
        NC_FP8_PAIR8_DOT(2, a02, a12);
        NC_FP8_PAIR8_DOT(3, a03, a13);
        NC_FP8_PAIR8_DOT(4, a04, a14);
        if (M > 5) NC_FP8_PAIR8_DOT(5, a05, a15);
        if (M > 6) NC_FP8_PAIR8_DOT(6, a06, a16);
        if (M > 7) NC_FP8_PAIR8_DOT(7, a07, a17);
        #undef NC_FP8_PAIR8_DOT
    }
    const size_t base = (size_t)(c_col_off + col);
    #define NC_FP8_PAIR8_RED(R, ACC0, ACC1) { \
        const float t0 = sub_group_reduce_add(ACC0); \
        const float t1 = sub_group_reduce_add(ACC1); \
        if (lane == 0) { \
            const size_t dst = base + (size_t)(R) * (size_t)c_stride; \
            C[dst]     = nc_f2bf(t0); \
            C[dst + 1] = nc_f2bf(t1); \
        } \
    }
    NC_FP8_PAIR8_RED(0, a00, a10);
    NC_FP8_PAIR8_RED(1, a01, a11);
    NC_FP8_PAIR8_RED(2, a02, a12);
    NC_FP8_PAIR8_RED(3, a03, a13);
    NC_FP8_PAIR8_RED(4, a04, a14);
    if (M > 5) NC_FP8_PAIR8_RED(5, a05, a15);
    if (M > 6) NC_FP8_PAIR8_RED(6, a06, a16);
    if (M > 7) NC_FP8_PAIR8_RED(7, a07, a17);
    #undef NC_FP8_PAIR8_RED
}
#endif

// 1 row/SG x 8 SGs/WG (Local=128) FP8 E4M3 (1x32 UE8M0) GEMV (M=1..16, 1x weight read, exact kb0+=8 order)!
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_u8_gemv_bf16_m16(
    global const ushort* restrict A,
    global const uchar*  restrict W,
    global const uchar*  restrict W_sc,
    global ushort*       restrict C,
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;
    const int K32 = K >> 5;
    const int bsub = lane >> 1, hh = lane & 1;
    global const uchar* wrow = W + (size_t)n * (size_t)K;
    global const uchar* srow = W_sc + (size_t)n * (size_t)K32;
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;
    for (int kb0 = 0; kb0 < K32; kb0 += 8) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const int k = (kb << 5) + (hh << 4);
            const float sc = nc_e8m0_to_f((uint)srow[kb]) * 256.0f;
            const uint4 wq = *(global const uint4*)(wrow + k);
            const float8 wf0 = convert_float8(nc_e4m3_u32x2_to_h8(wq.x, wq.y));
            const float8 wf1 = convert_float8(nc_e4m3_u32x2_to_h8(wq.z, wq.w));
            #define NC_FP8_M16_DOT(R, ACC) { \
                global const uint4* ap = (global const uint4*)(A + (size_t)(R) * (size_t)a_stride + k); \
                const ushort8 u0 = as_ushort8(ap[0]), u1 = as_ushort8(ap[1]); \
                const float8 af0 = (float8)(nc_bf2f(u0.s0), nc_bf2f(u0.s1), nc_bf2f(u0.s2), nc_bf2f(u0.s3), \
                                            nc_bf2f(u0.s4), nc_bf2f(u0.s5), nc_bf2f(u0.s6), nc_bf2f(u0.s7)); \
                const float8 af1 = (float8)(nc_bf2f(u1.s0), nc_bf2f(u1.s1), nc_bf2f(u1.s2), nc_bf2f(u1.s3), \
                                            nc_bf2f(u1.s4), nc_bf2f(u1.s5), nc_bf2f(u1.s6), nc_bf2f(u1.s7)); \
                const float8 p = af0 * wf0 + af1 * wf1; \
                ACC += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc; \
            }
            NC_M16_SWITCH(M, NC_FP8_M16_DOT)
            #undef NC_FP8_M16_DOT
        }
    }
    const size_t o0 = (size_t)(c_col_off + n);
    #define NC_FP8_M16_RED(R, ACC) { const float t = sub_group_reduce_add(ACC); if (lane == 0) C[o0 + (size_t)(R) * (size_t)c_stride] = nc_f2bf(t); }
    NC_M16_SWITCH(M, NC_FP8_M16_RED)
    #undef NC_FP8_M16_RED
}

// 1 row/WG x 4 SGs/WG (Local=64) narrow FP8 E4M3 GEMV (N<=1024, K%512==0, M=1..16, 1x weight read)!
// Grid: (N, 1, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_narrow_gemv_bf16_m16(
    global const ushort* restrict A,
    global const uchar*  restrict W,
    global const uchar*  restrict W_sc,
    global ushort*       restrict C,
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    const int n = (int)get_group_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;
    const int K32 = K >> 5;
    const int bsub = lane >> 1, hh = lane & 1;
    global const uchar* wrow = W + (size_t)n * (size_t)K;
    global const uchar* srow = W_sc + (size_t)n * (size_t)K32;
    local float sg_red[16][4];
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;
    for (int kb0 = sg * 8; kb0 < K32; kb0 += 32) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const float sc = nc_e8m0_to_f((uint)srow[kb]) * 256.0f;
            const int k = (kb << 5) + (hh << 4);
            const uint4 wq = *(global const uint4*)(wrow + k);
            const float8 wf0 = convert_float8(nc_e4m3_u32x2_to_h8(wq.x, wq.y));
            const float8 wf1 = convert_float8(nc_e4m3_u32x2_to_h8(wq.z, wq.w));
            #define NC_FP8N_M16_DOT(R, ACC) { \
                global const uint4* ap = (global const uint4*)(A + (size_t)(R) * (size_t)a_stride + k); \
                const ushort8 u0 = as_ushort8(ap[0]), u1 = as_ushort8(ap[1]); \
                float d = nc_bf2f(u0.s0)*wf0.s0 + nc_bf2f(u0.s1)*wf0.s1 + nc_bf2f(u0.s2)*wf0.s2 + nc_bf2f(u0.s3)*wf0.s3 \
                        + nc_bf2f(u0.s4)*wf0.s4 + nc_bf2f(u0.s5)*wf0.s5 + nc_bf2f(u0.s6)*wf0.s6 + nc_bf2f(u0.s7)*wf0.s7 \
                        + nc_bf2f(u1.s0)*wf1.s0 + nc_bf2f(u1.s1)*wf1.s1 + nc_bf2f(u1.s2)*wf1.s2 + nc_bf2f(u1.s3)*wf1.s3 \
                        + nc_bf2f(u1.s4)*wf1.s4 + nc_bf2f(u1.s5)*wf1.s5 + nc_bf2f(u1.s6)*wf1.s6 + nc_bf2f(u1.s7)*wf1.s7; \
                ACC += d * sc; \
            }
            NC_M16_SWITCH(M, NC_FP8N_M16_DOT)
            #undef NC_FP8N_M16_DOT
        }
    }
    #define NC_FP8N_M16_SG(R, ACC) { const float s = sub_group_reduce_add(ACC); if (lane == 0) sg_red[R][sg] = s; }
    NC_M16_SWITCH(M, NC_FP8N_M16_SG)
    #undef NC_FP8N_M16_SG
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        const size_t o0 = (size_t)(c_col_off + n);
        #define NC_FP8N_M16_ST(R, ACC) C[o0 + (size_t)(R) * (size_t)c_stride] = nc_f2bf((sg_red[R][0] + sg_red[R][1]) + (sg_red[R][2] + sg_red[R][3]));
        NC_M16_SWITCH(M, NC_FP8N_M16_ST)
        #undef NC_FP8N_M16_ST
    }
}

// 1 row/SG x 8 SGs/WG (Local=128) small-K (K<=1024) FP8 E4M3 GEMV (M=1..16, 1x weight read, exact kb0+=4 order)!
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_smallk_gemv_bf16_m16(
    global const ushort* restrict A,
    global const uchar*  restrict W,
    global const uchar*  restrict W_sc,
    global ushort*       restrict C,
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;
    const int K32 = K >> 5;
    const int bsub = lane >> 2, q4 = lane & 3;
    global const uchar* wrow = W + (size_t)n * (size_t)K;
    global const uchar* srow = W_sc + (size_t)n * (size_t)K32;
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;
    for (int kb0 = 0; kb0 < K32; kb0 += 4) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const float sc = nc_e8m0_to_f((uint)srow[kb]) * 256.0f;
            const int k = (kb << 5) + (q4 << 3);
            const uint2 wq = *(global const uint2*)(wrow + k);
            const float8 wf = convert_float8(nc_e4m3_u32x2_to_h8(wq.x, wq.y));
            #define NC_FP8SK_M16_DOT(R, ACC) { \
                const ushort8 u0 = as_ushort8(*(global const uint4*)(A + (size_t)(R) * (size_t)a_stride + k)); \
                const float8 af0 = (float8)(nc_bf2f(u0.s0), nc_bf2f(u0.s1), nc_bf2f(u0.s2), nc_bf2f(u0.s3), \
                                            nc_bf2f(u0.s4), nc_bf2f(u0.s5), nc_bf2f(u0.s6), nc_bf2f(u0.s7)); \
                const float8 p = af0 * wf; \
                ACC += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc; \
            }
            NC_M16_SWITCH(M, NC_FP8SK_M16_DOT)
            #undef NC_FP8SK_M16_DOT
        }
    }
    const size_t o0 = (size_t)(c_col_off + n);
    #define NC_FP8SK_M16_RED(R, ACC) { const float t = sub_group_reduce_add(ACC); if (lane == 0) C[o0 + (size_t)(R) * (size_t)c_stride] = nc_f2bf(t); }
    NC_M16_SWITCH(M, NC_FP8SK_M16_RED)
    #undef NC_FP8SK_M16_RED
}

// 1-WG Exact Small-M MoE Grouper for M=5..16 (M*top_k <= 256 -> groups into np<=4 tiles for small_grouped!).
// Eliminates duplicate expert weight reads across 4-row chunks while staying bit-exact ndiff=0 vs M=1!
// Grid: (1, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_moe_group_m16(
    global const int* restrict topk_ids,
    global const int* restrict slot_map,
    global int*       restrict tiles,
    global int*       restrict pair_tok,
    global int*       restrict pair_mk,
    global int*       restrict tile_cnt,
    const int M, const int top_k
) {
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int total = M * top_k;
    local int slots[256];
    local int head_p0[256];
    local int sg_tc[16];
    local int sg_pc[16];

    int sl = -1;
    if (lid < total) {
        const int e = topk_ids[lid];
        sl = (e >= 0) ? slot_map[e] : -1;
    }
    slots[lid] = sl;
    head_p0[lid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    int rank_in_exp = 0;
    int total_same = 0;
    int my_head = -1;
    if (lid < total && sl >= 0) {
        for (int j = 0; j < total; ++j) {
            if (slots[j] == sl) {
                if (j < lid) ++rank_in_exp;
                ++total_same;
            }
        }
        const int target_rank = rank_in_exp & ~3;
        int seen = 0;
        for (int j = 0; j <= lid; ++j) {
            if (slots[j] == sl) {
                if (seen == target_rank) { my_head = j; break; }
                ++seen;
            }
        }
    }
    const int is_head = (lid < total && sl >= 0 && (rank_in_exp & 3) == 0) ? 1 : 0;
    const int my_np = is_head ? min(4, total_same - rank_in_exp) : 0;

    const int ti_in_sg = sub_group_scan_exclusive_add(is_head);
    const int p0_in_sg = sub_group_scan_exclusive_add(my_np);
    const int ti_sg_sum = sub_group_reduce_add(is_head);
    const int p0_sg_sum = sub_group_reduce_add(my_np);
    if (lane == 0) { sg_tc[sg] = ti_sg_sum; sg_pc[sg] = p0_sg_sum; }
    barrier(CLK_LOCAL_MEM_FENCE);

    int ti_base = 0, p0_base = 0;
    for (int i = 0; i < sg; ++i) { ti_base += sg_tc[i]; p0_base += sg_pc[i]; }
    const int my_ti = ti_base + ti_in_sg;
    const int my_p0 = p0_base + p0_in_sg;
    if (is_head) {
        head_p0[lid] = my_p0;
        tiles[3 * my_ti + 0] = sl;
        tiles[3 * my_ti + 1] = my_p0;
        tiles[3 * my_ti + 2] = my_np;
    }
    if (lid == 0) {
        int tot_t = 0;
        for (int i = 0; i < 16; ++i) tot_t += sg_tc[i];
        tile_cnt[0] = tot_t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < total && sl >= 0) {
        const int pos = head_p0[my_head] + (rank_in_exp & 3);
        pair_mk[pos] = lid;
        pair_tok[pos] = lid / top_k;
    }
}
#undef NC_M16_SWITCH

// Clamped Squared-ReLU: relu(scale * tanh(x / scale))^2 in-place or out-of-place.
// Vectorized uint4 (8 BF16s/thread) + fast exp2 tanh skipping v<=0 (~8x faster on 4K prefill!).
// Grid: (ceil(total/256), 1, 1) OR (ceil((total+7)/8/256), 1, 1) — keeps backwards-compatible grid: each thread handles 8 elems when total >= 2048 & (total & 7) == 0 via host stride, or strided loop!
// Grid: (ceil((total + 7) / 8 / 256), 1, 1) when vectorized — wait: host passes ceil(total/256), so handle 8 elems per thread if host passes ceil(total/2048)!
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_clamped_relu2_bf16(
    global const ushort* restrict x,
    global ushort*       restrict y,
    const long total, const float clamp_scale, const float inv_clamp_scale
) {
    const long vidx = (long)get_global_id(0);
    const long base = vidx * 8L;
    if (base + 8L <= total) {
        const uint4 xv = *(global const uint4*)(x + base);
        const ushort8 a = as_ushort8(xv);
        const ushort8 o = (ushort8)(
            nc_clamped_relu2_fast(nc_bf2f(a.s0), clamp_scale, inv_clamp_scale),
            nc_clamped_relu2_fast(nc_bf2f(a.s1), clamp_scale, inv_clamp_scale),
            nc_clamped_relu2_fast(nc_bf2f(a.s2), clamp_scale, inv_clamp_scale),
            nc_clamped_relu2_fast(nc_bf2f(a.s3), clamp_scale, inv_clamp_scale),
            nc_clamped_relu2_fast(nc_bf2f(a.s4), clamp_scale, inv_clamp_scale),
            nc_clamped_relu2_fast(nc_bf2f(a.s5), clamp_scale, inv_clamp_scale),
            nc_clamped_relu2_fast(nc_bf2f(a.s6), clamp_scale, inv_clamp_scale),
            nc_clamped_relu2_fast(nc_bf2f(a.s7), clamp_scale, inv_clamp_scale));
        *(global uint4*)(y + base) = as_uint4(o);
        return;
    }
    for (long idx = base; idx < total; ++idx) {
        y[idx] = nc_clamped_relu2_fast(nc_bf2f(x[idx]), clamp_scale, inv_clamp_scale);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 3. Gated DeltaProduct (GDP): conv1d(k=4)+SiLU, register-resident H=3 recurrence, gated group RMSNorm
// ------------------------------------------------------------------------------------------------------------

// Causal depthwise Conv1D (k=4, no bias) + SiLU over [M, C] (Q|K|V channels).
// Reads initial 3-row history from conv_ring[3, C] (oldest=0, newest=2) when has_init!=0.
// Updates conv_ring with final 3 raw input rows when commit_ring!=0.
// When write_snap!=0, stores per-token post-update ring into conv_snap[t, 3, C] for exact MTP rollback.
// Grid: (ceil(C / 256), 1, 1), Local: (256, 1, 1)
inline __attribute__((always_inline)) void nc_gdp_conv_silu_bf16_impl(
    global const ushort* restrict qkv_in,    // [M, in_stride] BF16 (channel c at col c)
    global const ushort* restrict conv_w,    // [C, 4] BF16
    global ushort*       restrict conv_ring, // [3, C] BF16 (row 0 = t-3, row 1 = t-2, row 2 = t-1)
    global ushort*       restrict conv_snap, // [M, 3, C] BF16 (when write_snap!=0, else may alias conv_ring)
    global ushort*       restrict qkv_out,   // [M, C] BF16
    const int M, const int C, const int in_stride, const int has_init, const int commit_ring, const int write_snap,
    const int capacity, global const uint* restrict ancestors
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;

    const float w0 = nc_bf2f(conv_w[(long)c * 4 + 0]);
    const float w1 = nc_bf2f(conv_w[(long)c * 4 + 1]);
    const float w2 = nc_bf2f(conv_w[(long)c * 4 + 2]);
    const float w3 = nc_bf2f(conv_w[(long)c * 4 + 3]);

    float h0 = has_init ? nc_bf2f(conv_ring[0L * C + c]) : 0.0f;
    float h1 = has_init ? nc_bf2f(conv_ring[1L * C + c]) : 0.0f;
    float h2 = has_init ? nc_bf2f(conv_ring[2L * C + c]) : 0.0f;

    for (int t = 0; t < M; ++t) {
        // Branches that extend the previous row reuse its registers. At a
        // fork the same work item reloads its own saved slice of the parent.
        if (ancestors && t > 0 && !(ancestors[t] & (1u << (t - 1)))) {
            const int parent = 31 - (int)clz(ancestors[t] & ((1u << t) - 1u));
            int slot = write_snap - 1 + parent;
            if (slot >= capacity) slot -= capacity;
            const long sb = (long)slot * 3L * C + c;
            h0 = nc_bf2f(conv_snap[sb]);
            h1 = nc_bf2f(conv_snap[sb + C]);
            h2 = nc_bf2f(conv_snap[sb + 2L * C]);
        }
        float x = nc_bf2f(qkv_in[(long)t * in_stride + c]);
        float acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        qkv_out[(long)t * C + c] = nc_f2bf(nc_silu(acc));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (write_snap > 0) {
            int ss = (write_snap - 1) + t;
            if (ss >= capacity) ss -= capacity;
            long sb = (long)ss * 3L * C + c;
            conv_snap[sb] = nc_f2bf(h0);
            conv_snap[sb + C] = nc_f2bf(h1);
            conv_snap[sb + 2L * C] = nc_f2bf(h2);
        }
    }
    if (commit_ring) {
        conv_ring[0L * C + c] = nc_f2bf(h0);
        conv_ring[1L * C + c] = nc_f2bf(h1);
        conv_ring[2L * C + c] = nc_f2bf(h2);
    }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_conv_silu_bf16(
    global const ushort* restrict qkv_in,    // [M, in_stride] BF16 (channel c at col c)
    global const ushort* restrict conv_w,    // [C, 4] BF16
    global ushort*       restrict conv_ring, // [3, C] BF16 (row 0 = t-3, row 1 = t-2, row 2 = t-1)
    global ushort*       restrict conv_snap, // [M, 3, C] BF16 (when write_snap!=0, else may alias conv_ring)
    global ushort*       restrict qkv_out,   // [M, C] BF16
    const int M, const int C, const int in_stride, const int has_init, const int commit_ring, const int write_snap
) {
    nc_gdp_conv_silu_bf16_impl(qkv_in, conv_w, conv_ring, conv_snap, qkv_out, M, C, in_stride,
        has_init, commit_ring, write_snap, 5, (global const uint*)0);
}

// Topological batch of up to 16 rows, with a circular snapshot per node.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_conv_tree_bf16(
    global const ushort* restrict qkv_in,    // [M, in_stride] BF16 (channel c at col c)
    global const ushort* restrict conv_w,    // [C, 4] BF16
    global ushort*       restrict conv_ring, // [3, C] BF16 (row 0 = t-3, row 1 = t-2, row 2 = t-1)
    global ushort*       restrict conv_snap, // [M, 3, C] BF16 (when write_snap!=0, else may alias conv_ring)
    global ushort*       restrict qkv_out,   // [M, C] BF16
    const int M, const int C, const int in_stride, const int first, const int capacity, global const uint* restrict ancestors
) {
    nc_gdp_conv_silu_bf16_impl(qkv_in, conv_w, conv_ring, conv_snap, qkv_out, M, C, in_stride,
        1, 0, first + 1, capacity, ancestors);
}

// Device-slot ring Conv1D+SiLU for L0 graph replay (reads cur_slot = pos_dev[4]).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_conv_ring_dev_bf16(
    global const ushort* restrict qkv_in,         // [M, in_stride] BF16
    global const ushort* restrict conv_w,         // [C, 4] BF16
    global ushort*       restrict conv_ring_base, // [capacity, 3, C] BF16
    global ushort*       restrict qkv_out,        // [M, C] BF16
    const int M, const int C, const int in_stride,
    const int capacity, const int do_snap,
    global const int*    restrict pos_dev,        // pos_dev[4] = gdp_cur_slot
    global const uint*   restrict ancestors       // NULL for chain/M=1, else tree masks
) {
    const int cur_slot = pos_dev[4];
    global ushort* live_c = conv_ring_base + (long)cur_slot * 3L * (long)C;
    const int write_snap = do_snap ? (((cur_slot + 1) % capacity) + 1) : 0;
    nc_gdp_conv_silu_bf16_impl(qkv_in, conv_w, live_c, conv_ring_base, qkv_out, M, C, in_stride,
        1, do_snap ? 0 : 1, write_snap, capacity, ancestors);
}

// ---- Shared decode step of several sequence slots: row m of the batch belongs to slot row_slot[m] ----
// Each *_slots kernel repeats, for one row, exactly the arithmetic of its single-sequence kernel with M = 1, so a
// batched row has the bytes of that sequence decoded alone (tests/test_nemochonk_slots_ocl_cpu.cpp).
// Per-slot state is addressed through device tables of slot base pointers (`*_tab[slot]`, one entry per slot, built
// once at load): every slot owns its own allocation or virtual KV range, so slots need not be contiguous.
// Table reads use max(slot, 0) although padding rows (slot < 0) return first: a compiler may hoist the load above the
// early return (the OpenCL CPU runtime does, and faults on tab[-1]).

// Multi-slot causal depthwise Conv1D (k=4) + SiLU for ONE new token per row, committing each row's ring.
// Same arithmetic as nc_gdp_conv_silu_bf16 with M = 1, commit_ring = 1, write_snap = 0.
// Grid: (ceil(C / 256), M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_conv_silu_slots_bf16(
    global const ushort* restrict qkv_in,     // [M, in_stride] BF16 (channel c at col c)
    global const ushort* restrict conv_w,     // [C, 4] BF16
    global const ulong*  restrict conv_tab,   // [n_slots] -> slot ring [ring_slots, 3, C] BF16 (row 0 = t-3, 1 = t-2, 2 = t-1)
    global ushort*       restrict qkv_out,    // [M, C] BF16
    global const int*    restrict row_slot,   // [M] slot id per row (< 0 = padding)
    global const int*    restrict row_ring,   // [M] live ring entry of the row's slot (gdp_cur_slot)
    const int C, const int in_stride, const int has_init
) {
    const int c = (int)get_global_id(0);
    const int m = (int)get_group_id(1);
    if (c >= C) return;
    const int slot = row_slot[m];
    if (slot < 0) return;
    global ushort* conv_ring = (global ushort*)conv_tab[max(slot, 0)] + (long)row_ring[m] * 3L * C;

    const float w0 = nc_bf2f(conv_w[(long)c * 4 + 0]);
    const float w1 = nc_bf2f(conv_w[(long)c * 4 + 1]);
    const float w2 = nc_bf2f(conv_w[(long)c * 4 + 2]);
    const float w3 = nc_bf2f(conv_w[(long)c * 4 + 3]);

    float h0 = has_init ? nc_bf2f(conv_ring[0L * C + c]) : 0.0f;
    float h1 = has_init ? nc_bf2f(conv_ring[1L * C + c]) : 0.0f;
    float h2 = has_init ? nc_bf2f(conv_ring[2L * C + c]) : 0.0f;

    float x = nc_bf2f(qkv_in[(long)m * in_stride + c]);
    float acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
    qkv_out[(long)m * C + c] = nc_f2bf(nc_silu(acc));
    h0 = h1;
    h1 = h2;
    h2 = x;
    conv_ring[0L * C + c] = nc_f2bf(h0);
    conv_ring[1L * C + c] = nc_f2bf(h1);
    conv_ring[2L * C + c] = nc_f2bf(h2);
}

// Parallel Vectorized T-Blocked (T=32, 8 channels/thread via uint4!) Prefill Conv1D (k=4, no bias) + SiLU over [M, C]:
// 8x wider coalesced memory transactions + native_exp2 SiLU (~5x faster on 4K prefill!).
// Grid: (ceil((C/8) / 128), ceil(M / 32), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_conv_silu_prefill_bf16(
    global const ushort* restrict qkv_in,    // [M, in_stride] BF16 (in_stride % 8 == 0)
    global const ushort* restrict conv_w,    // [C, 4] BF16 (C % 8 == 0)
    global const ushort* restrict conv_ring, // [3, C] BF16 (read-only!)
    global ushort*       restrict qkv_out,   // [M, C] BF16
    const int M, const int C, const int in_stride, const int has_init
) {
    const int c0 = (int)get_global_id(0) * 8;
    if (c0 >= C) return;
    const int t0 = (int)get_group_id(1) * 32;
    const int t1 = min(M, t0 + 32);
    if (t0 >= t1) return;

    float8 w0, w1, w2, w3;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const ushort4 cw = vload4(0, conv_w + (long)(c0 + i) * 4L);
        w0[i] = nc_bf2f(cw.s0); w1[i] = nc_bf2f(cw.s1);
        w2[i] = nc_bf2f(cw.s2); w3[i] = nc_bf2f(cw.s3);
    }

    #define NC_CONV_LD8(PTR) ({ \
        const ushort8 _b = as_ushort8(*(global const uint4*)(PTR)); \
        (float8)(nc_bf2f(_b.s0), nc_bf2f(_b.s1), nc_bf2f(_b.s2), nc_bf2f(_b.s3), \
                 nc_bf2f(_b.s4), nc_bf2f(_b.s5), nc_bf2f(_b.s6), nc_bf2f(_b.s7)); \
    })
    float8 h0 = (t0 >= 3) ? NC_CONV_LD8(qkv_in + (long)(t0 - 3) * in_stride + c0)
                          : (has_init ? NC_CONV_LD8(conv_ring + (long)t0 * C + c0) : (float8)(0.0f));
    float8 h1 = (t0 >= 2) ? NC_CONV_LD8(qkv_in + (long)(t0 - 2) * in_stride + c0)
                          : (has_init ? NC_CONV_LD8(conv_ring + (long)(t0 + 1) * C + c0) : (float8)(0.0f));
    float8 h2 = (t0 >= 1) ? NC_CONV_LD8(qkv_in + (long)(t0 - 1) * in_stride + c0)
                          : (has_init ? NC_CONV_LD8(conv_ring + (long)(t0 + 2) * C + c0) : (float8)(0.0f));

    for (int t = t0; t < t1; ++t) {
        const float8 x = NC_CONV_LD8(qkv_in + (long)t * in_stride + c0);
        const float8 acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        const float8 y = acc / (1.0f + native_exp2(-1.4426950408889634f * acc));
        const ushort8 ob = intel_convert_bfloat168_as_ushort8(y);
        *(global uint4*)(qkv_out + (long)t * C + c0) = as_uint4(ob);
        h0 = h1; h1 = h2; h2 = x;
    }
    #undef NC_CONV_LD8
}

// Commit final 3 raw rows of [M, in_stride] into conv_ring[3, C] after nc_gdp_conv_silu_prefill_bf16 (M >= 3).
// Grid: (ceil(C / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_conv_commit_ring_bf16(
    global const ushort* restrict qkv_in,    // [M, in_stride] BF16
    global ushort*       restrict conv_ring, // [3, C] BF16
    const int M, const int C, const int in_stride
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;
    conv_ring[0L * C + c] = qkv_in[(long)(M - 3) * in_stride + c];
    conv_ring[1L * C + c] = qkv_in[(long)(M - 2) * in_stride + c];
    conv_ring[2L * C + c] = qkv_in[(long)(M - 1) * in_stride + c];
}

// Register-resident Gated DeltaProduct recurrence (dk=128, dv=64, num_householder=3).
// Each subgroup (16 lanes) owns 4 V-rows x 128 K-cols (each lane holds 4x8=32 FP32 state regs = 16 GRFs -> 0 B spill!).
// Reads S_state ONCE, runs all M tokens x 3 Householder updates in registers, writes S_state ONCE!
// When write_snap!=0, also writes post-token state to S_snap[t, n_heads, 64, 128] for exact MTP rollback (ndiff=0!).
// Identical FP32 arithmetic for M=1 decode, M=4 verify, and M=N prefill -> ndiff=0!
// Grid: (n_heads * 8, 1, 1), Local: (32, 1, 1)  [2 subgroups/WG x 4 V-rows = 8 V-rows/WG; 8 WGs/head = 64 V-rows -> 96 WGs on TP2 = 0 wave quantization!]
inline __attribute__((always_inline)) void nc_gdp_recur_h3_bf16_impl(
    global const ushort* restrict qkv_conv,  // [M, Q_dim + K_dim + V_dim] BF16
    global const ushort* restrict db_raw,    // [M, db_stride] BF16 (decay(H) | beta(3*H) at col db_off)
    global const ushort* restrict a_log,     // [n_heads] BF16
    global const ushort* restrict dt_bias,   // [n_heads] BF16
    global float*        restrict S_state,   // [n_heads, 64, 128] FP32
    global float*        restrict S_snap,    // [M, n_heads, 64, 128] FP32 (when write_snap!=0, else aliases S_state)
    global ushort*       restrict out_bf16,  // [M, n_heads, 64] BF16
    const int M, const int n_heads, const int db_stride, const int db_off,
    const int has_lb, const float lb, const int write_state, const int write_snap,
    const int capacity, global const uint* restrict ancestors
) {
    const int gid = (int)get_group_id(0);
    const int h = gid >> 3;
    const int v_blk = (gid & 7) * 8 + (int)get_sub_group_id() * 4; // 0,4,8,...,60
    const int lane = (int)get_sub_group_local_id();
    const int k_base = lane * 8; // 8 K-cols per lane -> 16*8 = 128

    const long q_dim = (long)n_heads * 128L;
    const long k_dim = (long)n_heads * 3L * 128L;
    const long v_dim = (long)n_heads * 3L * 64L;
    const long conv_stride = q_dim + k_dim + v_dim;

    global float* sh = S_state + (long)h * 64L * 128L;
    float8 s0 = vload8(0, sh + (long)(v_blk + 0) * 128L + k_base);
    float8 s1 = vload8(0, sh + (long)(v_blk + 1) * 128L + k_base);
    float8 s2 = vload8(0, sh + (long)(v_blk + 2) * 128L + k_base);
    float8 s3 = vload8(0, sh + (long)(v_blk + 3) * 128L + k_base);

    const float alog_exp = exp(nc_bf2f(a_log[h]));
    const float dtb = nc_bf2f(dt_bias[h]);
    const float qscale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int t = 0; t < M; ++t) {
        // Branches that extend the previous row reuse its registers. At a
        // fork the same work item reloads its own saved slice of the parent.
        if (ancestors && t > 0 && !(ancestors[t] & (1u << (t - 1)))) {
            const int parent = 31 - (int)clz(ancestors[t] & ((1u << t) - 1u));
            int slot = write_snap - 1 + parent;
            if (slot >= capacity) slot -= capacity;
            global const float* parent_s = S_snap + ((long)slot * n_heads + h) * 64L * 128L;
            s0 = vload8(0, parent_s + (long)(v_blk + 0) * 128L + k_base);
            s1 = vload8(0, parent_s + (long)(v_blk + 1) * 128L + k_base);
            s2 = vload8(0, parent_s + (long)(v_blk + 2) * 128L + k_base);
            s3 = vload8(0, parent_s + (long)(v_blk + 3) * 128L + k_base);
        }
        // 1. Decay S once per token
        global const ushort* db_row = db_raw + (long)t * (long)db_stride + db_off;
        float g = -alog_exp * nc_softplus(nc_bf2f(db_row[h]) + dtb);
        if (has_lb && g < lb) g = lb;
        float dec = exp(g);
        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;

        global const ushort* row = qkv_conv + (long)t * conv_stride;
        global const ushort* k_head = row + q_dim + (long)h * 384L;
        global const ushort* v_head = row + q_dim + k_dim + (long)h * 192L;

        // 2. Three sequential Householder delta-rule updates
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            ushort8 kb = vload8(0, k_head + (long)r * 128L + k_base);
            float8 kf = (float8)(nc_bf2f(kb.s0), nc_bf2f(kb.s1), nc_bf2f(kb.s2), nc_bf2f(kb.s3),
                                 nc_bf2f(kb.s4), nc_bf2f(kb.s5), nc_bf2f(kb.s6), nc_bf2f(kb.s7));
            float kn2 = kf.s0*kf.s0 + kf.s1*kf.s1 + kf.s2*kf.s2 + kf.s3*kf.s3
                      + kf.s4*kf.s4 + kf.s5*kf.s5 + kf.s6*kf.s6 + kf.s7*kf.s7;
            float kinv = rsqrt(sub_group_reduce_add(kn2) + 1e-6f);
            kf *= kinv;

            float p0 = s0.s0*kf.s0 + s0.s1*kf.s1 + s0.s2*kf.s2 + s0.s3*kf.s3
                     + s0.s4*kf.s4 + s0.s5*kf.s5 + s0.s6*kf.s6 + s0.s7*kf.s7;
            float p1 = s1.s0*kf.s0 + s1.s1*kf.s1 + s1.s2*kf.s2 + s1.s3*kf.s3
                     + s1.s4*kf.s4 + s1.s5*kf.s5 + s1.s6*kf.s6 + s1.s7*kf.s7;
            float p2 = s2.s0*kf.s0 + s2.s1*kf.s1 + s2.s2*kf.s2 + s2.s3*kf.s3
                     + s2.s4*kf.s4 + s2.s5*kf.s5 + s2.s6*kf.s6 + s2.s7*kf.s7;
            float p3 = s3.s0*kf.s0 + s3.s1*kf.s1 + s3.s2*kf.s2 + s3.s3*kf.s3
                     + s3.s4*kf.s4 + s3.s5*kf.s5 + s3.s6*kf.s6 + s3.s7*kf.s7;
            p0 = sub_group_reduce_add(p0);
            p1 = sub_group_reduce_add(p1);
            p2 = sub_group_reduce_add(p2);
            p3 = sub_group_reduce_add(p3);

            float br = nc_sigmoid(nc_bf2f(db_row[n_heads + h * 3 + r]));
            global const ushort* vr = v_head + (long)r * 64L + v_blk;
            float d0 = br * (nc_bf2f(vr[0]) - p0);
            float d1 = br * (nc_bf2f(vr[1]) - p1);
            float d2 = br * (nc_bf2f(vr[2]) - p2);
            float d3 = br * (nc_bf2f(vr[3]) - p3);

            s0 = fma(kf, (float8)(d0), s0);
            s1 = fma(kf, (float8)(d1), s1);
            s2 = fma(kf, (float8)(d2), s2);
            s3 = fma(kf, (float8)(d3), s3);
        }

        // 3. Read output once with L2-normalized Q * (1/sqrt(128))
        ushort8 qb = vload8(0, row + (long)h * 128L + k_base);
        float8 qf = (float8)(nc_bf2f(qb.s0), nc_bf2f(qb.s1), nc_bf2f(qb.s2), nc_bf2f(qb.s3),
                             nc_bf2f(qb.s4), nc_bf2f(qb.s5), nc_bf2f(qb.s6), nc_bf2f(qb.s7));
        float qn2 = qf.s0*qf.s0 + qf.s1*qf.s1 + qf.s2*qf.s2 + qf.s3*qf.s3
                  + qf.s4*qf.s4 + qf.s5*qf.s5 + qf.s6*qf.s6 + qf.s7*qf.s7;
        float qinv = qscale * rsqrt(sub_group_reduce_add(qn2) + 1e-6f);
        qf *= qinv;

        float o0 = sub_group_reduce_add(s0.s0*qf.s0 + s0.s1*qf.s1 + s0.s2*qf.s2 + s0.s3*qf.s3
                                      + s0.s4*qf.s4 + s0.s5*qf.s5 + s0.s6*qf.s6 + s0.s7*qf.s7);
        float o1 = sub_group_reduce_add(s1.s0*qf.s0 + s1.s1*qf.s1 + s1.s2*qf.s2 + s1.s3*qf.s3
                                      + s1.s4*qf.s4 + s1.s5*qf.s5 + s1.s6*qf.s6 + s1.s7*qf.s7);
        float o2 = sub_group_reduce_add(s2.s0*qf.s0 + s2.s1*qf.s1 + s2.s2*qf.s2 + s2.s3*qf.s3
                                      + s2.s4*qf.s4 + s2.s5*qf.s5 + s2.s6*qf.s6 + s2.s7*qf.s7);
        float o3 = sub_group_reduce_add(s3.s0*qf.s0 + s3.s1*qf.s1 + s3.s2*qf.s2 + s3.s3*qf.s3
                                      + s3.s4*qf.s4 + s3.s5*qf.s5 + s3.s6*qf.s6 + s3.s7*qf.s7);
        if (lane == 0) {
            global ushort* dst = out_bf16 + ((long)t * n_heads + h) * 64L + v_blk;
            dst[0] = nc_f2bf(o0);
            dst[1] = nc_f2bf(o1);
            dst[2] = nc_f2bf(o2);
            dst[3] = nc_f2bf(o3);
        }
        if (write_snap > 0) {
            int ss = (write_snap - 1) + t;
            if (ss >= capacity) ss -= capacity;
            global float* sn = S_snap + ((long)ss * n_heads + h) * 64L * 128L;
            vstore8(s0, 0, sn + (long)(v_blk + 0) * 128L + k_base);
            vstore8(s1, 0, sn + (long)(v_blk + 1) * 128L + k_base);
            vstore8(s2, 0, sn + (long)(v_blk + 2) * 128L + k_base);
            vstore8(s3, 0, sn + (long)(v_blk + 3) * 128L + k_base);
        }
    }

    if (write_state) {
        vstore8(s0, 0, sh + (long)(v_blk + 0) * 128L + k_base);
        vstore8(s1, 0, sh + (long)(v_blk + 1) * 128L + k_base);
        vstore8(s2, 0, sh + (long)(v_blk + 2) * 128L + k_base);
        vstore8(s3, 0, sh + (long)(v_blk + 3) * 128L + k_base);
    }
}

__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_recur_h3_bf16(
    global const ushort* restrict qkv_conv,  // [M, Q_dim + K_dim + V_dim] BF16
    global const ushort* restrict db_raw,    // [M, db_stride] BF16 (decay(H) | beta(3*H) at col db_off)
    global const ushort* restrict a_log,     // [n_heads] BF16
    global const ushort* restrict dt_bias,   // [n_heads] BF16
    global float*        restrict S_state,   // [n_heads, 64, 128] FP32
    global float*        restrict S_snap,    // [M, n_heads, 64, 128] FP32 (when write_snap!=0, else aliases S_state)
    global ushort*       restrict out_bf16,  // [M, n_heads, 64] BF16
    const int M, const int n_heads, const int db_stride, const int db_off,
    const int has_lb, const float lb, const int write_state, const int write_snap
) {
    nc_gdp_recur_h3_bf16_impl(qkv_conv, db_raw, a_log, dt_bias, S_state, S_snap, out_bf16, M, n_heads, db_stride, db_off, has_lb, lb,
        write_state, write_snap, 5, (global const uint*)0);
}

// Topological batch of up to 16 rows, with a circular snapshot per node.
__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_recur_tree_bf16(
    global const ushort* restrict qkv_conv,  // [M, Q_dim + K_dim + V_dim] BF16
    global const ushort* restrict db_raw,    // [M, db_stride] BF16 (decay(H) | beta(3*H) at col db_off)
    global const ushort* restrict a_log,     // [n_heads] BF16
    global const ushort* restrict dt_bias,   // [n_heads] BF16
    global float*        restrict S_state,   // [n_heads, 64, 128] FP32
    global float*        restrict S_snap,    // [M, n_heads, 64, 128] FP32 (when write_snap!=0, else aliases S_state)
    global ushort*       restrict out_bf16,  // [M, n_heads, 64] BF16
    const int M, const int n_heads, const int db_stride, const int db_off,
    const int has_lb, const float lb, const int first, const int capacity, global const uint* restrict ancestors
) {
    nc_gdp_recur_h3_bf16_impl(qkv_conv, db_raw, a_log, dt_bias, S_state, S_snap, out_bf16, M, n_heads, db_stride, db_off, has_lb, lb,
        0, first + 1, capacity, ancestors);
}

#ifdef NC_DECODE128_ONLY
// Two independent causal spans per launch. The spans share the projected
// inputs, but keep separate history and five-entry rollback rings. A single
// row commits directly, just as in the one-slot path.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_conv_pair_bf16(
    global const ushort* qkv_in, global const ushort* conv_w,
    global ushort* ring_a, global ushort* ring_b, global ushort* qkv_out,
    const int M, const int split, const int cur_a, const int cur_b,
    const int C, const int stride
) {
    const int b = (int)get_group_id(1);
    const int off = b ? split : 0, count = b ? M - split : split;
    const int cur = b ? cur_b : cur_a;
    global ushort* ring = b ? ring_b : ring_a;
    const int snap = count > 1 ? (cur + 1) % 5 + 1 : 0;
    nc_gdp_conv_silu_bf16_impl(qkv_in + (long)off * stride, conv_w, ring + (long)cur * 3 * C, ring,
        qkv_out + (long)off * C, count, C, stride, 1, !snap, snap, 5, (global const uint*)0);
}

__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_recur_h3_pair_bf16(
    global const ushort* qkv_conv, global const ushort* db_raw,
    global const ushort* a_log, global const ushort* dt_bias,
    global float* state_a, global float* state_b, global ushort* out_bf16,
    const int M, const int split, const int cur_a, const int cur_b,
    const int heads, const int stride, const int db_off, const int has_lb, const float lb
) {
    const int b = (int)get_group_id(1);
    const int off = b ? split : 0, count = b ? M - split : split;
    const int cur = b ? cur_b : cur_a;
    global float* state = b ? state_b : state_a;
    const int snap = count > 1 ? (cur + 1) % 5 + 1 : 0;
    nc_gdp_recur_h3_bf16_impl(qkv_conv + (long)off * heads * (128 + 384 + 192), db_raw + (long)off * stride,
        a_log, dt_bias, state + (long)cur * heads * 64 * 128, state, out_bf16 + (long)off * heads * 64,
        count, heads, stride, db_off, has_lb, lb, !snap, snap, 5, (global const uint*)0);
}
#endif

// Device-slot ring Gated DeltaProduct recurrence (dk=128, dv=64, H=3) for L0 graph replay (reads cur_slot = pos_dev[4]).
__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_recur_ring_dev_bf16(
    global const ushort* restrict qkv_conv,  // [M, Q_dim + K_dim + V_dim] BF16
    global const ushort* restrict db_raw,    // [M, db_stride] BF16 (decay(H) | beta(3*H) at col db_off)
    global const ushort* restrict a_log,     // [n_heads] BF16
    global const ushort* restrict dt_bias,   // [n_heads] BF16
    global float*        restrict S_base,    // [capacity, n_heads, 64, 128] FP32
    global ushort*       restrict out_bf16,  // [M, n_heads, 64] BF16
    const int M, const int n_heads, const int db_stride, const int db_off,
    const int has_lb, const float lb, const int capacity, const int do_snap,
    global const int*    restrict pos_dev,   // pos_dev[4] = gdp_cur_slot
    global const uint*   restrict ancestors  // NULL for chain/M=1, else tree masks
) {
    const int cur_slot = pos_dev[4];
    global float* live_s = S_base + (long)cur_slot * (long)n_heads * 64L * 128L;
    const int write_snap = do_snap ? (((cur_slot + 1) % capacity) + 1) : 0;
    nc_gdp_recur_h3_bf16_impl(qkv_conv, db_raw, a_log, dt_bias, live_s, S_base, out_bf16,
        M, n_heads, db_stride, db_off, has_lb, lb,
        do_snap ? 0 : 1, write_snap, capacity, ancestors);
}

// Multi-slot register-resident Gated DeltaProduct recurrence (dk=128, dv=64, H=3) for ONE token per row.
// Same arithmetic as nc_gdp_recur_h3_bf16 with M = 1, write_state = 1, write_snap = 0.
// Grid: (n_heads * 8, M, 1), Local: (32, 1, 1)
__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_recur_h3_slots_bf16(
    global const ushort* restrict qkv_conv,  // [M, Q_dim + K_dim + V_dim] BF16
    global const ushort* restrict db_raw,    // [M, db_stride] BF16 (decay(H) | beta(3*H) at col db_off)
    global const ushort* restrict a_log,     // [n_heads] BF16
    global const ushort* restrict dt_bias,   // [n_heads] BF16
    global const ulong*  restrict S_tab,     // [n_slots] -> slot state ring [ring_slots, n_heads, 64, 128] FP32
    global ushort*       restrict out_bf16,  // [M, n_heads, 64] BF16
    global const int*    restrict row_slot,  // [M] slot id per row (< 0 = padding)
    global const int*    restrict row_ring,  // [M] live ring entry of the row's slot (gdp_cur_slot)
    const int n_heads, const int db_stride, const int db_off,
    const int has_lb, const float lb
) {
    const int gid = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    const int slot = row_slot[t];
    if (slot < 0) return;
    const int h = gid >> 3;
    const int v_blk = (gid & 7) * 8 + (int)get_sub_group_id() * 4; // 0,4,8,...,60
    const int lane = (int)get_sub_group_local_id();
    const int k_base = lane * 8; // 8 K-cols per lane -> 16*8 = 128

    const long q_dim = (long)n_heads * 128L;
    const long k_dim = (long)n_heads * 3L * 128L;
    const long v_dim = (long)n_heads * 3L * 64L;
    const long conv_stride = q_dim + k_dim + v_dim;

    global float* sh = (global float*)S_tab[max(slot, 0)] + ((long)row_ring[t] * n_heads + h) * 64L * 128L;
    float8 s0 = vload8(0, sh + (long)(v_blk + 0) * 128L + k_base);
    float8 s1 = vload8(0, sh + (long)(v_blk + 1) * 128L + k_base);
    float8 s2 = vload8(0, sh + (long)(v_blk + 2) * 128L + k_base);
    float8 s3 = vload8(0, sh + (long)(v_blk + 3) * 128L + k_base);

    const float alog_exp = exp(nc_bf2f(a_log[h]));
    const float dtb = nc_bf2f(dt_bias[h]);
    const float qscale = 0.08838834764831845f; // 1 / sqrt(128)

    // 1. Decay S once per token
    global const ushort* db_row = db_raw + (long)t * (long)db_stride + db_off;
    float g = -alog_exp * nc_softplus(nc_bf2f(db_row[h]) + dtb);
    if (has_lb && g < lb) g = lb;
    float dec = exp(g);
    s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;

    global const ushort* row = qkv_conv + (long)t * conv_stride;
    global const ushort* k_head = row + q_dim + (long)h * 384L;
    global const ushort* v_head = row + q_dim + k_dim + (long)h * 192L;

    // 2. Three sequential Householder delta-rule updates
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        ushort8 kb = vload8(0, k_head + (long)r * 128L + k_base);
        float8 kf = (float8)(nc_bf2f(kb.s0), nc_bf2f(kb.s1), nc_bf2f(kb.s2), nc_bf2f(kb.s3),
                             nc_bf2f(kb.s4), nc_bf2f(kb.s5), nc_bf2f(kb.s6), nc_bf2f(kb.s7));
        float kn2 = kf.s0*kf.s0 + kf.s1*kf.s1 + kf.s2*kf.s2 + kf.s3*kf.s3
                  + kf.s4*kf.s4 + kf.s5*kf.s5 + kf.s6*kf.s6 + kf.s7*kf.s7;
        float kinv = rsqrt(sub_group_reduce_add(kn2) + 1e-6f);
        kf *= kinv;

        float p0 = s0.s0*kf.s0 + s0.s1*kf.s1 + s0.s2*kf.s2 + s0.s3*kf.s3
                 + s0.s4*kf.s4 + s0.s5*kf.s5 + s0.s6*kf.s6 + s0.s7*kf.s7;
        float p1 = s1.s0*kf.s0 + s1.s1*kf.s1 + s1.s2*kf.s2 + s1.s3*kf.s3
                 + s1.s4*kf.s4 + s1.s5*kf.s5 + s1.s6*kf.s6 + s1.s7*kf.s7;
        float p2 = s2.s0*kf.s0 + s2.s1*kf.s1 + s2.s2*kf.s2 + s2.s3*kf.s3
                 + s2.s4*kf.s4 + s2.s5*kf.s5 + s2.s6*kf.s6 + s2.s7*kf.s7;
        float p3 = s3.s0*kf.s0 + s3.s1*kf.s1 + s3.s2*kf.s2 + s3.s3*kf.s3
                 + s3.s4*kf.s4 + s3.s5*kf.s5 + s3.s6*kf.s6 + s3.s7*kf.s7;
        p0 = sub_group_reduce_add(p0);
        p1 = sub_group_reduce_add(p1);
        p2 = sub_group_reduce_add(p2);
        p3 = sub_group_reduce_add(p3);

        float br = nc_sigmoid(nc_bf2f(db_row[n_heads + h * 3 + r]));
        global const ushort* vr = v_head + (long)r * 64L + v_blk;
        float d0 = br * (nc_bf2f(vr[0]) - p0);
        float d1 = br * (nc_bf2f(vr[1]) - p1);
        float d2 = br * (nc_bf2f(vr[2]) - p2);
        float d3 = br * (nc_bf2f(vr[3]) - p3);

        s0 = fma(kf, (float8)(d0), s0);
        s1 = fma(kf, (float8)(d1), s1);
        s2 = fma(kf, (float8)(d2), s2);
        s3 = fma(kf, (float8)(d3), s3);
    }

    // 3. Read output once with L2-normalized Q * (1/sqrt(128))
    ushort8 qb = vload8(0, row + (long)h * 128L + k_base);
    float8 qf = (float8)(nc_bf2f(qb.s0), nc_bf2f(qb.s1), nc_bf2f(qb.s2), nc_bf2f(qb.s3),
                         nc_bf2f(qb.s4), nc_bf2f(qb.s5), nc_bf2f(qb.s6), nc_bf2f(qb.s7));
    float qn2 = qf.s0*qf.s0 + qf.s1*qf.s1 + qf.s2*qf.s2 + qf.s3*qf.s3
              + qf.s4*qf.s4 + qf.s5*qf.s5 + qf.s6*qf.s6 + qf.s7*qf.s7;
    float qinv = qscale * rsqrt(sub_group_reduce_add(qn2) + 1e-6f);
    qf *= qinv;

    float o0 = sub_group_reduce_add(s0.s0*qf.s0 + s0.s1*qf.s1 + s0.s2*qf.s2 + s0.s3*qf.s3
                                  + s0.s4*qf.s4 + s0.s5*qf.s5 + s0.s6*qf.s6 + s0.s7*qf.s7);
    float o1 = sub_group_reduce_add(s1.s0*qf.s0 + s1.s1*qf.s1 + s1.s2*qf.s2 + s1.s3*qf.s3
                                  + s1.s4*qf.s4 + s1.s5*qf.s5 + s1.s6*qf.s6 + s1.s7*qf.s7);
    float o2 = sub_group_reduce_add(s2.s0*qf.s0 + s2.s1*qf.s1 + s2.s2*qf.s2 + s2.s3*qf.s3
                                  + s2.s4*qf.s4 + s2.s5*qf.s5 + s2.s6*qf.s6 + s2.s7*qf.s7);
    float o3 = sub_group_reduce_add(s3.s0*qf.s0 + s3.s1*qf.s1 + s3.s2*qf.s2 + s3.s3*qf.s3
                                  + s3.s4*qf.s4 + s3.s5*qf.s5 + s3.s6*qf.s6 + s3.s7*qf.s7);
    if (lane == 0) {
        global ushort* dst = out_bf16 + ((long)t * n_heads + h) * 64L + v_blk;
        dst[0] = nc_f2bf(o0);
        dst[1] = nc_f2bf(o1);
        dst[2] = nc_f2bf(o2);
        dst[3] = nc_f2bf(o3);
    }

    vstore8(s0, 0, sh + (long)(v_blk + 0) * 128L + k_base);
    vstore8(s1, 0, sh + (long)(v_blk + 1) * 128L + k_base);
    vstore8(s2, 0, sh + (long)(v_blk + 2) * 128L + k_base);
    vstore8(s3, 0, sh + (long)(v_blk + 3) * 128L + k_base);
}

// Replay-safe device-position DFlash2 tree mask for sparse DSA indexer scores.
// Reads (prefix = start_pos, stride = seq_len) from pos_ptr so branched DFlash2 verify graphs replay in 1 L0 submit!
// Grid: (1, nm, 1), Local: (16, 1, 1)
__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void nc_tree_mask_scores_dev(
    global float* restrict scores,
    global const uint* restrict ancestors,
    global const int* restrict pos_ptr,
    const int first_row
) {
    const int prefix = pos_ptr[0];
    const int stride = pos_ptr[1];
    const int col = (int)get_local_id(0);
    const int row = (int)get_group_id(1);
    if (prefix + col < stride && !(ancestors[first_row + row] & (1u << col)))
        scores[(size_t)row * (size_t)stride + (size_t)(prefix + col)] = -INFINITY;
}

// Replay-safe device-position DFlash2 dense tree index table builder (bit-exact with dflash2_tree_dense_indices).
// Writes [0..prefix-1], compacted ancestor positions [prefix..prefix+popcount-1], and -1 up to constant stride.
// Grid: (ceil(stride / 128), M, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void nc_tree_dense_indices_dev(
    global int* restrict indices,
    global const uint* restrict ancestors,
    global const int* restrict pos_ptr,
    const int stride
) {
    const int row = (int)get_group_id(1);
    const int col = (int)get_global_id(0);
    if (col >= stride) return;
    const int prefix = pos_ptr[0];
    const int seq_len = pos_ptr[1];
    uint mask = ancestors[row];
    if (prefix + (int)popcount(mask) > stride) return;
    int pos = -1;
    if (col < prefix) {
        pos = col;
    } else if (col < seq_len) {
        for (int j = prefix; j < col && mask; ++j) mask &= mask - 1u;
        pos = mask ? prefix + (int)ctz(mask) : -1;
    }
    indices[(size_t)row * (size_t)stride + (size_t)col] = pos;
}

#ifndef NC_DECODE128_ONLY
// Chunkwise WY XMX Prep for Gated DeltaProduct (H=3, C=16 tokens -> B=48 sub-steps, dk=128, dv=64).
// Maps each token's 3 Householder updates to 3 sub-steps with G_sub[3*t+r] = G_tok[t] <= 0 (every exp in (0,1]!).
// Exact FP32 48x48 block-16 triangular inverse T = (I + A)^-1 + Xe2 XMX DPAS for A, QK, W, U.
// Grid: (n_chunks, n_heads, 1), Local: (96, 1, 1)  [6 SGs = 3 block-rows of 16 -> 48 sub-steps]
__attribute__((reqd_work_group_size(96, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_wy_prep_c16(
    global const ushort* restrict qkv_conv,    // [M, Q_dim + K_dim + V_dim] BF16
    global const ushort* restrict db_raw,      // [M, db_stride] BF16 (decay(H) | beta(3*H) at col db_off)
    global const ushort* restrict a_log,       // [n_heads] BF16
    global const ushort* restrict dt_bias,     // [n_heads] BF16
    global ushort*       restrict wy_w,        // [n_heads, n_chunks, 48, 128] BF16
    global ushort*       restrict wy_u,        // [n_heads, n_chunks, 48, 64] BF16
    global ushort*       restrict wy_kd,       // [n_heads, n_chunks, 128, 48] BF16 (transposed!)
    global ushort*       restrict wy_qd,       // [n_heads, n_chunks, 16, 128] BF16
    global ushort*       restrict wy_qk,       // [n_heads, n_chunks, 16, 48] BF16
    global float*        restrict chunk_g_end, // [n_heads, n_chunks] FP32
    const int M, const int n_heads, const int n_chunks,
    const int db_stride, const int db_off, const int has_lb, const float lb
) {
    const int c = (int)get_group_id(0);
    const int h = (int)get_group_id(1);
    const int lid = (int)get_local_id(0); // 0..95
    const int sg = lid >> 4;              // 0..5
    const int lane = lid & 15;            // 0..15
    const int t0 = c * 16;
    const int L = min(16, M - t0);
    const int B_eff = L * 3;
    const int i0 = sg * 8;
    const int bi = sg >> 1;               // 0, 1, 2

    const long q_dim = (long)n_heads * 128L;
    const long k_dim = (long)n_heads * 3L * 128L;
    const long v_dim = (long)n_heads * 3L * 64L;
    const long conv_stride = q_dim + k_dim + v_dim;

    local ushort K_row[48][132] __attribute__((aligned(64))); // +4 pad = +2 banks/row -> 0 bank conflicts!
    local float  T_mat[48][49]  __attribute__((aligned(64))); // +1 float pad -> 0 bank conflicts!
    // Reuse non-overlapping SLM phases (Q_row -> X21_tmp -> V_row): shrinks total SLM 34.4 KiB -> 28.4 KiB (2 WGs/Xe-core = 2x occupancy!)
    local union {
        ushort Q_row[16][132];
        float  X21_tmp[16][17];
        ushort V_row[48][68];
    } sh __attribute__((aligned(64)));
    local float  G_tok[16];
    local float  G_sub[48];
    local float  bet_sub[48];
    const float kLog2E = 1.4426950408889634f;

    // 1. Exact FP32 cumulative log-decay G_tok[0..15] <= 0 and per-substep G_sub/bet_sub
    if (lid < 16) {
        const float alog_exp = native_exp2(nc_bf2f(a_log[h]) * kLog2E);
        const float dtb = nc_bf2f(dt_bias[h]);
        float g = 0.0f;
        if (lid < L) {
            global const ushort* db_row = db_raw + (long)(t0 + lid) * (long)db_stride + db_off;
            g = -alog_exp * nc_softplus(nc_bf2f(db_row[h]) + dtb);
            if (has_lb && g < lb) g = lb;
        }
        G_tok[lid] = sub_group_scan_inclusive_add(g);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float G_end = (L > 0) ? G_tok[L - 1] : 0.0f;
    if (lid == 0) chunk_g_end[(long)h * (long)n_chunks + c] = native_exp2(G_end * kLog2E);
    if (lid < 48) {
        const int lt = lid / 3;
        const int lr = lid - lt * 3;
        G_sub[lid] = (lt < L) ? G_tok[lt] : G_end;
        if (lt < L) {
            global const ushort* db_row = db_raw + (long)(t0 + lt) * (long)db_stride + db_off;
            bet_sub[lid] = nc_sigmoid(nc_bf2f(db_row[n_heads + h * 3 + lr]));
        } else {
            bet_sub[lid] = 0.0f;
        }
    }

    // 2. Load & L2-normalize K_sub[48, 128] and load/L2-norm Q_tok[16, 128] into sh.Q_row
    const int k_base = lane * 8;
    for (int r = 0; r < 8; ++r) {
        const int s = i0 + r;
        if (s < B_eff) {
            const int lt = s / 3;
            const int lr = s - lt * 3;
            global const ushort* row = qkv_conv + (long)(t0 + lt) * conv_stride;
            global const ushort* kp = row + q_dim + (long)h * 384L + (long)lr * 128L + k_base;
            ushort8 kb = vload8(0, kp);
            float8 kf = (float8)(nc_bf2f(kb.s0), nc_bf2f(kb.s1), nc_bf2f(kb.s2), nc_bf2f(kb.s3),
                                 nc_bf2f(kb.s4), nc_bf2f(kb.s5), nc_bf2f(kb.s6), nc_bf2f(kb.s7));
            float kn2 = kf.s0*kf.s0 + kf.s1*kf.s1 + kf.s2*kf.s2 + kf.s3*kf.s3
                      + kf.s4*kf.s4 + kf.s5*kf.s5 + kf.s6*kf.s6 + kf.s7*kf.s7;
            float kinv = rsqrt(sub_group_reduce_add(kn2) + 1e-6f);
            ushort8 kn = intel_convert_bfloat168_as_ushort8(kf * kinv);
            vstore8(kn, 0, &K_row[s][k_base]);
        } else {
            vstore8((ushort8)(0), 0, &K_row[s][k_base]);
        }
    }
    if (sg < 2) {
        const float qscale = 0.08838834764831845f;
        for (int r = 0; r < 8; ++r) {
            const int lt = sg * 8 + r;
            if (lt < L) {
                global const ushort* qp = qkv_conv + (long)(t0 + lt) * conv_stride + (long)h * 128L + k_base;
                ushort8 qb = vload8(0, qp);
                float8 qf = (float8)(nc_bf2f(qb.s0), nc_bf2f(qb.s1), nc_bf2f(qb.s2), nc_bf2f(qb.s3),
                                     nc_bf2f(qb.s4), nc_bf2f(qb.s5), nc_bf2f(qb.s6), nc_bf2f(qb.s7));
                float qn2 = qf.s0*qf.s0 + qf.s1*qf.s1 + qf.s2*qf.s2 + qf.s3*qf.s3
                          + qf.s4*qf.s4 + qf.s5*qf.s5 + qf.s6*qf.s6 + qf.s7*qf.s7;
                float qinv = qscale * rsqrt(sub_group_reduce_add(qn2) + 1e-6f);
                float8 qn = qf * qinv;
                vstore8(intel_convert_bfloat168_as_ushort8(qn), 0, &sh.Q_row[lt][k_base]);
                const float eg = native_exp2(G_tok[lt] * kLog2E);
                global ushort* qd_dst = wy_qd + ((long)h * n_chunks + c) * (16L * 128L) + (long)lt * 128L + k_base;
                vstore8(intel_convert_bfloat168_as_ushort8(qn * eg), 0, qd_dst);
            } else {
                vstore8((ushort8)(0), 0, &sh.Q_row[lt][k_base]);
                global ushort* qd_dst = wy_qd + ((long)h * n_chunks + c) * (16L * 128L) + (long)lt * 128L + k_base;
                vstore8((ushort8)(0), 0, qd_dst);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3. Strictly lower-triangular A[48, 48] = bet_i * exp(G_i - G_j) * (K @ K^T) via XMX DPAS (0 SLM bank conflicts!)
    short8 k_a[8];
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        ushort ka[8];
        const int col = kb * 16 + lane;
        #pragma unroll
        for (int r = 0; r < 8; ++r) ka[r] = K_row[i0 + r][col];
        k_a[kb] = as_short8(vload8(0, ka));
    }
    for (int jb = 0; jb < 3; ++jb) {
        const int jj = jb * 16 + lane;
        if (jb <= bi) {
            float8 acc = (float8)(0.0f);
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int8 bk = as_int8(vload8(0, (const local uint*)(&K_row[jj][kb * 16])));
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(k_a[kb], bk, acc);
            }
            const float gj = G_sub[jj];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ii = i0 + r;
                float v = 0.0f;
                if (ii < B_eff && jj < ii) v = bet_sub[ii] * native_exp2((G_sub[ii] - gj) * kLog2E) * acc[r];
                else if (ii == jj)         v = 1.0f;
                T_mat[ii][jj] = v;
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) T_mat[i0 + r][jj] = 0.0f;
        }
    }

    // 3b. Causal QK[16, 48] = exp(G_tok[t] - G_sub[j]) * (Q_tok[t] . K_sub[j]) for j <= 3*t + 2
    if (sg < 2) {
        const int t_base = sg * 8;
        short8 q_a[8];
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            ushort qa[8];
            const int col = kb * 16 + lane;
            #pragma unroll
            for (int r = 0; r < 8; ++r) qa[r] = sh.Q_row[t_base + r][col];
            q_a[kb] = as_short8(vload8(0, qa));
        }
        global ushort* qk_base = wy_qk + ((long)h * n_chunks + c) * (16L * 48L);
        for (int jb = 0; jb < 3; ++jb) {
            const int jj = jb * 16 + lane;
            float8 acc = (float8)(0.0f);
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int8 bk = as_int8(vload8(0, (const local uint*)(&K_row[jj][kb * 16])));
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(q_a[kb], bk, acc);
            }
            const float gj = G_sub[jj];
            ushort qko[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int tt = t_base + r;
                qko[r] = (tt < L && jj <= 3 * tt + 2) ? nc_f2bf(native_exp2((G_tok[tt] - gj) * kLog2E) * acc[r]) : (ushort)0;
            }
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)qk_base, 48 * 2, 16, 48 * 2, (int2)(jb * 16, t_base), qko);
        }
    }

    // 3c. Emit TRANSPOSED wy_kd[128, 48] = exp(G_end - G_sub[s]) * K_sub[s, k] (all 6 SGs cover 128 k-cols!)
    {
        float sc_s[3];
        #pragma unroll
        for (int jb = 0; jb < 3; ++jb) {
            const int ss = jb * 16 + lane;
            sc_s[jb] = (ss < B_eff) ? native_exp2((G_end - G_sub[ss]) * kLog2E) : 0.0f;
        }
        global ushort* kd_base = wy_kd + ((long)h * n_chunks + c) * (128L * 48L);
        for (int k = sg; k < 128; k += 6) {
            global ushort* krow = kd_base + (long)k * 48L;
            #pragma unroll
            for (int jb = 0; jb < 3; ++jb) {
                const int ss = jb * 16 + lane;
                krow[ss] = (ss < B_eff) ? nc_f2bf(nc_bf2f(K_row[ss][k]) * sc_s[jb]) : (ushort)0;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4. Exact FP32 Block-16 Triangular Inverse T = (I + A)^-1 (48x48 = 3x3 blocks of 16x16)
    // 4a. Invert the 3 diagonal 16x16 blocks in registers (sg = 0, 1, 2)
    if (sg < 3) {
        const int b0 = sg * 16;
        float col_t[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) col_t[r] = T_mat[b0 + r][b0 + lane];
        for (int i = 1; i < 16; ++i) {
            float s = (lane < i) ? -col_t[i] : ((lane == i) ? 1.0f : 0.0f);
            for (int m = 0; m < i; ++m) {
                float a_im = sub_group_broadcast(col_t[i], m);
                if (lane < m) s = fma(-a_im, col_t[m], s);
            }
            col_t[i] = s;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) T_mat[b0 + r][b0 + lane] = col_t[r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4b. Parallel 4-SG T10 = -T11 @ A10 @ T00 (sg 0..1) and T21 = -T22 @ A21 @ T11 (sg 2..3)
    // T10 overwrites A10 in place, and sg 1 reads all 16 rows of A10 that sg 0 overwrites: every subgroup finishes
    // its reads (tmp) before any writes, with a barrier in uniform control flow between the two phases.
    {
        const int is_21 = sg >> 1;
        const int r_lo = (sg & 1) * 8;
        const int br = is_21 ? 32 : 16;
        const int bc = is_21 ? 16 : 0;
        float tmp[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float s = 0.0f;
            if (sg < 4 && r < r_lo + 8) {
                for (int m = 0; m < 16; ++m) s = fma(T_mat[br + r][bc + m], T_mat[bc + m][bc + lane], s);
            }
            tmp[r] = s;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 4) {
            #pragma unroll
            for (int r = r_lo; r < r_lo + 8; ++r) {
                float s = 0.0f;
                for (int m = 0; m <= r; ++m) s = fma(-T_mat[br + r][br + m], tmp[m], s);
                if (!is_21) T_mat[br + r][bc + lane] = s;
                else        sh.X21_tmp[r][lane] = s;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4c. Parallel 2-SG T20 = -T22 @ (A20 @ T00 + A21 @ T10) (sg 0..1)
    // T20 overwrites A20 in place and sg 1 reads the rows sg 0 overwrites: reads, barrier, then writes.
    {
        const int r_lo = (sg & 1) * 8;
        float tmp[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float s = 0.0f;
            if (sg < 2 && r < r_lo + 8) {
                for (int m = 0; m < 16; ++m) {
                    s = fma(T_mat[32 + r][m], T_mat[m][lane], s);
                    s = fma(T_mat[32 + r][16 + m], T_mat[16 + m][lane], s);
                }
            }
            tmp[r] = s;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 2) {
            #pragma unroll
            for (int r = r_lo; r < r_lo + 8; ++r) {
                float s = 0.0f;
                for (int m = 0; m <= r; ++m) s = fma(-T_mat[32 + r][32 + m], tmp[m], s);
                T_mat[32 + r][lane] = s;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 1) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) T_mat[32 + r][16 + lane] = sh.X21_tmp[r][lane];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Load V_sub[48, 64] into sh.V_row now that sh.X21_tmp is committed to T_mat!
    for (int r = 0; r < 8; ++r) {
        const int s = i0 + r;
        if (s < B_eff) {
            const int lt = s / 3;
            const int lr = s - lt * 3;
            global const ushort* vp = qkv_conv + (long)(t0 + lt) * conv_stride + q_dim + k_dim + (long)h * 192L + (long)lr * 64L + lane * 4;
            vstore4(vload4(0, vp), 0, &sh.V_row[s][lane * 4]);
        } else {
            vstore4((ushort4)(0), 0, &sh.V_row[s][lane * 4]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 5. Emit wy_w[48, 128] = T @ (bet * exp(G) * K) and wy_u[48, 64] = T @ (bet * V) via XMX DPAS + 2D Block Writes!
    short8 a_tw[3], a_tu[3];
    #pragma unroll
    for (int jb = 0; jb < 3; ++jb) {
        a_tw[jb] = (short8)(0);
        a_tu[jb] = (short8)(0);
        if (jb <= bi) {
            const int jj = jb * 16 + lane;
            const float bt = (jj < B_eff) ? bet_sub[jj] : 0.0f;
            const float sc = (jj < B_eff) ? (bt * native_exp2(G_sub[jj] * kLog2E)) : 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ii = i0 + r;
                if (ii < B_eff) {
                    const float tv = T_mat[ii][jj];
                    a_tw[jb][r] = (short)nc_f2bf(tv * sc);
                    a_tu[jb][r] = (short)nc_f2bf(tv * bt);
                }
            }
        }
    }
    global ushort* w_base = wy_w + ((long)h * n_chunks + c) * (48L * 128L);
    for (int db = 0; db < 8; ++db) {
        const int col = db * 16 + lane;
        float8 acc = (float8)(0.0f);
        for (int jb = 0; jb <= bi; ++jb) {
            uint bp[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int s0 = jb * 16 + 2 * p;
                bp[p] = (uint)K_row[s0][col] | ((uint)K_row[s0 + 1][col] << 16);
            }
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a_tw[jb], as_int8(vload8(0, bp)), acc);
        }
        ushort wo[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) wo[r] = (i0 + r < B_eff) ? nc_f2bf(acc[r]) : (ushort)0;
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)w_base, 128 * 2, 48, 128 * 2, (int2)(db * 16, i0), wo);
    }
    global ushort* u_base = wy_u + ((long)h * n_chunks + c) * (48L * 64L);
    for (int db = 0; db < 4; ++db) {
        const int col = db * 16 + lane;
        float8 acc = (float8)(0.0f);
        for (int jb = 0; jb <= bi; ++jb) {
            uint bp[8];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int s0 = jb * 16 + 2 * p;
                bp[p] = (uint)sh.V_row[s0][col] | ((uint)sh.V_row[s0 + 1][col] << 16);
            }
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a_tu[jb], as_int8(vload8(0, bp)), acc);
        }
        ushort uo[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) uo[r] = (i0 + r < B_eff) ? nc_f2bf(acc[r]) : (ushort)0;
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)u_base, 64 * 2, 48, 64 * 2, (int2)(db * 16, i0), uo);
    }
}

// Chunkwise WY XMX Recurrence for Gated DeltaProduct (H=3, C=16 tokens -> B=48 sub-steps, dk=128, dv=64).
// 4 WGs/head x 16 V-rows/WG = 64 V-rows -> 48 WGs on TP2 (12 heads), 5.5 KiB SLM, balanced across 20 Xe-cores!
// Grid: (4, n_heads, 1), Local: (128, 1, 1)  [8 SGs: each holds 16 V-rows (lane) x 16 K-cols (sg*16..+15)]
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_wy_recur_c16(
    global const ushort* restrict wy_w,        // [n_heads, n_chunks, 48, 128] BF16
    global const ushort* restrict wy_u,        // [n_heads, n_chunks, 48, 64] BF16
    global const ushort* restrict wy_kd,       // [n_heads, n_chunks, 128, 48] BF16
    global const ushort* restrict wy_qd,       // [n_heads, n_chunks, 16, 128] BF16
    global const ushort* restrict wy_qk,       // [n_heads, n_chunks, 16, 48] BF16
    global const float*  restrict chunk_g_end, // [n_heads, n_chunks] FP32
    global float*        restrict S_state,     // [n_heads, 64, 128] FP32
    global ushort*       restrict out_bf16,    // [M, n_heads, 64] BF16
    const int M, const int n_heads, const int n_chunks
) {
    const int vblk = (int)get_group_id(0); // 0..3 -> 16 V-rows/WG
    const int h = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);  // 0..127
    const int sg = lid >> 4;               // 0..7
    const int lane = lid & 15;             // 0..15 -> v = v0 + lane
    const int v0 = vblk * 16;

    global float* s_row = S_state + ((long)h * 64L + (long)(v0 + lane)) * 128L + (long)(sg * 16);
    float8 s0 = vload8(0, s_row), s1 = vload8(1, s_row);

    local uint S_blk[8 * 128] __attribute__((aligned(64)));
    local uint U_pk[16][24]   __attribute__((aligned(64)));

    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * 16;
        const int L = min(16, M - t0);
        const int B_eff = L * 3;
        const long c_w  = ((long)h * n_chunks + c) * (48L * 128L);
        const long c_u  = ((long)h * n_chunks + c) * (48L * 64L);
        const long c_qd = ((long)h * n_chunks + c) * (16L * 128L);
        const long c_qk = ((long)h * n_chunks + c) * (16L * 48L);
        const float g_end = chunk_g_end[(long)h * n_chunks + c];

        intel_sub_group_block_write8(S_blk + sg * 128, (uint8)(
            (uint)nc_f2bf(s0.s0) | ((uint)nc_f2bf(s0.s1) << 16),
            (uint)nc_f2bf(s0.s2) | ((uint)nc_f2bf(s0.s3) << 16),
            (uint)nc_f2bf(s0.s4) | ((uint)nc_f2bf(s0.s5) << 16),
            (uint)nc_f2bf(s0.s6) | ((uint)nc_f2bf(s0.s7) << 16),
            (uint)nc_f2bf(s1.s0) | ((uint)nc_f2bf(s1.s1) << 16),
            (uint)nc_f2bf(s1.s2) | ((uint)nc_f2bf(s1.s3) << 16),
            (uint)nc_f2bf(s1.s4) | ((uint)nc_f2bf(s1.s5) << 16),
            (uint)nc_f2bf(s1.s6) | ((uint)nc_f2bf(s1.s7) << 16)));
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 o_acc = (float8)(0.0f);
        if (sg < 6) {
            const int i0 = sg * 8;
            global const ushort* w_ptr = wy_w + c_w;
            float8 ws = (float8)(0.0f);
            #pragma unroll
            for (int kb2 = 0; kb2 < 4; ++kb2) {
                ushort wb[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)w_ptr, 128 * 2, 48, 128 * 2, (int2)(kb2 * 32, i0), wb);
                const short8 wa0 = as_short8(vload8(0, &wb[0]));
                const short8 wa1 = as_short8(vload8(0, &wb[8]));
                const int8 bs0 = as_int8(intel_sub_group_block_read8(S_blk + (kb2 * 2 + 0) * 128));
                const int8 bs1 = as_int8(intel_sub_group_block_read8(S_blk + (kb2 * 2 + 1) * 128));
                ws = intel_sub_group_bf16_bf16_matrix_mad_k16(wa0, bs0, ws);
                ws = intel_sub_group_bf16_bf16_matrix_mad_k16(wa1, bs1, ws);
            }
            global const ushort* u_ptr = wy_u + c_u;
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                const int s_idx = i0 + r;
                ushort u0a = (s_idx     < B_eff) ? nc_f2bf(nc_bf2f(u_ptr[(long)s_idx       * 64L + v0 + lane]) - ws[r])     : (ushort)0;
                ushort u1a = (s_idx + 1 < B_eff) ? nc_f2bf(nc_bf2f(u_ptr[(long)(s_idx + 1) * 64L + v0 + lane]) - ws[r + 1]) : (ushort)0;
                U_pk[lane][s_idx >> 1] = (uint)u0a | ((uint)u1a << 16);
            }
        } else {
            const int t_off = (sg - 6) * 8;
            global const ushort* qd_ptr = wy_qd + c_qd;
            #pragma unroll
            for (int kb2 = 0; kb2 < 4; ++kb2) {
                ushort qb[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qd_ptr, 128 * 2, 16, 128 * 2, (int2)(kb2 * 32, t_off), qb);
                const short8 qa0 = as_short8(vload8(0, &qb[0]));
                const short8 qa1 = as_short8(vload8(0, &qb[8]));
                const int8 bs0 = as_int8(intel_sub_group_block_read8(S_blk + (kb2 * 2 + 0) * 128));
                const int8 bs1 = as_int8(intel_sub_group_block_read8(S_blk + (kb2 * 2 + 1) * 128));
                o_acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qa0, bs0, o_acc);
                o_acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qa1, bs1, o_acc);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg >= 6) {
            const int t_off = (sg - 6) * 8;
            global const ushort* qk_ptr = wy_qk + c_qk;
            #pragma unroll
            for (int jb = 0; jb < 3; ++jb) {
                ushort qka[8];
                intel_sub_group_2d_block_read_16b_8r16x1c((global void*)qk_ptr, 48 * 2, 16, 48 * 2, (int2)(jb * 16, t_off), qka);
                const short8 qa = as_short8(vload8(0, qka));
                o_acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(vload8(0, &U_pk[lane][jb * 8])), o_acc);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int tt = t_off + r;
                if (tt < L) {
                    const long ooff = ((long)(t0 + tt) * n_heads + h) * 64L + v0;
                    out_bf16[ooff + lane] = nc_f2bf(o_acc[r]);
                }
            }
        }

        s0 *= g_end; s1 *= g_end;
        global const ushort* kd_ptr = wy_kd + c_w;
        const int k_sg = sg * 16;
        #pragma unroll
        for (int jb = 0; jb < 3; ++jb) {
            const int s_off = jb * 16;
            if (s_off >= B_eff) break;
            ushort ka[16];
            intel_sub_group_2d_block_read_16b_16r16x1c((global void*)kd_ptr, 48 * 2, 128, 48 * 2, (int2)(s_off, k_sg), ka);
            const short8 ka0 = as_short8(vload8(0, &ka[0]));
            const short8 ka1 = as_short8(vload8(0, &ka[8]));
            const int8 bu = as_int8(vload8(0, &U_pk[lane][jb * 8]));
            s0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka0, bu, s0);
            s1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka1, bu, s1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    vstore8(s0, 0, s_row); vstore8(s1, 1, s_row);
}
#endif

// Gated Group RMSNorm (norm_before_gate=false, activation=silu, group_size=64):
//   u = o * silu(gate), out = rmsnorm_group64(u) * w
// Grid: (M * n_heads, 1, 1), Local: (64, 1, 1)  [1 WG of 64 threads = 1 head of 64 elems]
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_gated_rmsnorm_bf16(
    global const ushort* restrict o_in,     // [M, n_heads * 64]
    global const ushort* restrict gate_in,  // [M, gate_stride] (gate at col gate_off + h*64)
    global const ushort* restrict norm_w,   // [n_heads * 64]
    global ushort*       restrict out_bf16, // [M, n_heads * 64]
    const int n_heads, const int gate_stride, const int gate_off, const float eps
) {
    const int gid = (int)get_group_id(0);
    const int m = gid / n_heads;
    const int h = gid - m * n_heads;
    const int tid = (int)get_local_id(0); // 0..63
    const int col = h * 64 + tid;

    float o = nc_bf2f(o_in[(long)m * (n_heads * 64) + col]);
    float g = nc_bf2f(gate_in[(long)m * gate_stride + gate_off + col]);
    float u = o * nc_silu(g);

    local float sg_red[4];
    float sgs = sub_group_reduce_add(u * u);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];
    float inv = rsqrt(total * 0.015625f + eps); // / 64.0f
    out_bf16[(long)m * (n_heads * 64) + col] = nc_f2bf(u * inv * nc_bf2f(norm_w[col]));
}

// ------------------------------------------------------------------------------------------------------------
// 4. Shortcut Latent MXFP4 MoE (E=512, top_k=10, latent=768/1536, inter=4096/7168)
// ------------------------------------------------------------------------------------------------------------

// 4-SG Low-Register Sigmoid + Load-Balancing Bias Top-K Router (E <= 512, K <= 16, exact lowest-id tie-break!).
// 8 experts/lane in 4 SGs -> 4x fewer serial comparisons & 4x fewer registers than 1-SG!
// Grid: (M, 1, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_router_sigmoid_topk_f32(
    global const float* restrict logits, // [M, E]
    global const float* restrict bias,   // [E]
    global int*         restrict out_ids,// [M, K]
    global float*       restrict out_w,  // [M, K]
    const int E, const int K, const float routed_scale, const int bias_on_logits
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0); // 0..63
    const int sg = (int)get_sub_group_id(); // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15
    global const float* lrow = logits + (long)m * E;

    float kv[8], sv[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int e = tid + u * 64;
        if (e < E) {
            const float l = lrow[e];
            const float s = nc_sigmoid(l);
            float k = bias_on_logits ? (l + bias[e]) : (s + bias[e]);
            if (isnan(k)) k = -INFINITY;
            kv[u] = k;
            sv[u] = s;
        } else {
            kv[u] = -INFINITY;
            sv[u] = 0.0f;
        }
    }

    local float sg_val[4];
    local int   sg_idx[4];
    local float sg_sc[4];
    local int   win_e_slm;

    int   picked_ids[16];
    float picked_sc[16];

    for (int step = 0; step < K; ++step) {
        float bv = kv[0];
        int   be = tid;
        float bs = sv[0];
        #pragma unroll
        for (int u = 1; u < 8; ++u) {
            if (kv[u] > bv) { bv = kv[u]; be = tid + u * 64; bs = sv[u]; }
        }
        const float smax = sub_group_reduce_max(bv);
        const int se = sub_group_reduce_min((bv == smax) ? be : 0x7FFFFFFF);
        const float ss = sub_group_reduce_max((be == se) ? bs : -INFINITY);
        if (lane == 0) {
            sg_val[sg] = smax;
            sg_idx[sg] = se;
            sg_sc[sg]  = ss;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) {
            float gv = sg_val[0]; int ge = sg_idx[0]; float gs = sg_sc[0];
            #pragma unroll
            for (int i = 1; i < 4; ++i) {
                if (sg_val[i] > gv || (sg_val[i] == gv && sg_idx[i] < ge)) {
                    gv = sg_val[i]; ge = sg_idx[i]; gs = sg_sc[i];
                }
            }
            win_e_slm = ge;
            picked_ids[step] = ge;
            picked_sc[step]  = gs;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int win_e = win_e_slm;
        if ((win_e & 63) == tid) {
            const int u = win_e >> 6;
            if (u >= 0 && u < 8) kv[u] = -INFINITY;
        }
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += picked_sc[k];
        const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < K; ++k) {
            out_ids[(long)m * K + k] = picked_ids[k];
            out_w[(long)m * K + k]   = picked_sc[k] * inv;
        }
    }
}

// 128-GRF 2-Row/SG 128B-Burst Coalesced MXFP4 Expert W1 + Clamped ReLU2 (M=1 / ungrouped decode)!
// 8 blocks/step (2 lanes/block, uint2 = 8B/lane) -> 3 full waves on Nano K32=24, 6 full waves on Flash K32=48 (0 idle lanes!).
// Exact ascending kb0 += 8 reduction order matches nc_mxfp4_moe_w1_small_grouped (ndiff=0)!
// Grid: (ceil(N_inter / 8), M * top_k, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w1_relu2_bf16(
    global const ushort* restrict u_in,      // [M, K_lat] BF16
    global const int*    restrict topk_ids,  // [M, top_k]
    global const int*    restrict slot_map,  // [num_experts] -> slot id or -1
    global const uchar*  restrict w1_u8,     // [num_slots, N_inter, K_lat/2] packed e2m1
    global const uchar*  restrict w1_sc_u8,  // [num_slots, N_inter, K_lat/32] ue8m0
    global ushort*       restrict h_out,     // [M * top_k, N_inter] BF16
    const int top_k, const int N_inter, const int K_lat,
    const float clamp_scale, const float inv_clamp_scale
) {
    const int mk = (int)get_group_id(1);
    const int e = topk_ids[mk];
    const int slot = (e >= 0) ? slot_map[e] : -1;
    if (slot < 0) return;

    const int n0 = ((int)get_group_id(0) * 4 + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N_inter) return;
    const bool has_n1 = (n0 + 1 < N_inter);

    const int m = mk / top_k;
    const int K2 = K_lat >> 1;
    const int K32 = K_lat >> 5;
    const int bsub = lane >> 1;
    const int hh = lane & 1;

    global const ushort* arow = u_in + (long)m * K_lat;
    global const uchar*  wrow0 = w1_u8 + ((long)slot * N_inter + n0) * K2;
    global const uchar*  srow0 = w1_sc_u8 + ((long)slot * N_inter + n0) * K32;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int kb0 = 0; kb0 < K32; kb0 += 8) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const int k = (kb << 5) + (hh << 4);
            global const uint4* ap = (global const uint4*)(arow + k);
            const ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
            const float8 af0 = (float8)(nc_bf2f(a0.s0), nc_bf2f(a0.s1), nc_bf2f(a0.s2), nc_bf2f(a0.s3),
                                        nc_bf2f(a0.s4), nc_bf2f(a0.s5), nc_bf2f(a0.s6), nc_bf2f(a0.s7));
            const float8 af1 = (float8)(nc_bf2f(a1.s0), nc_bf2f(a1.s1), nc_bf2f(a1.s2), nc_bf2f(a1.s3),
                                        nc_bf2f(a1.s4), nc_bf2f(a1.s5), nc_bf2f(a1.s6), nc_bf2f(a1.s7));
            const int woff = (kb << 4) + (hh << 3);
            {
                const float sc = nc_e8m0_to_f((uint)srow0[kb]) * 16384.0f;
                const uint2 wv = *(global const uint2*)(wrow0 + woff);
                float8 p = af0 * nc_e2m1_u32_to_f8(wv.x) + af1 * nc_e2m1_u32_to_f8(wv.y);
                acc0 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc;
            }
            if (has_n1) {
                const float sc = nc_e8m0_to_f((uint)srow0[K32 + kb]) * 16384.0f;
                const uint2 wv = *(global const uint2*)(wrow0 + K2 + woff);
                float8 p = af0 * nc_e2m1_u32_to_f8(wv.x) + af1 * nc_e2m1_u32_to_f8(wv.y);
                acc1 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc;
            }
        }
    }
    const float t0 = sub_group_reduce_add(acc0);
    const float t1 = has_n1 ? sub_group_reduce_add(acc1) : 0.0f;
    if (lane == 0) {
        global ushort* dst = h_out + (long)mk * N_inter + n0;
        dst[0] = nc_clamped_relu2_fast(t0, clamp_scale, inv_clamp_scale);
        if (has_n1) dst[1] = nc_clamped_relu2_fast(t1, clamp_scale, inv_clamp_scale);
    }
}

// 128-GRF 2-Row/SG 256B-Burst Coalesced MXFP4 Expert W2 GEMV (M=1 / ungrouped decode)!
// 1 lane = 1 FULL 32-elem MXFP4 block (uint4 = 16B/lane -> 256B/SG coalesced burst!), 2 rows/SG halves h_in L1 traffic & ALU!
// Exact ascending kb0 += 16 reduction order matches nc_mxfp4_moe_w2_small_grouped (ndiff=0)!
// Grid: (ceil(N_lat / 8), M * top_k, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w2_bf16(
    global const ushort* restrict h_in,      // [M * top_k, K_inter] BF16
    global const int*    restrict topk_ids,  // [M, top_k]
    global const int*    restrict slot_map,  // [num_experts] -> slot id or -1
    global const uchar*  restrict w2_u8,     // [num_slots, N_lat, K_inter/2] packed e2m1
    global const uchar*  restrict w2_sc_u8,  // [num_slots, N_lat, K_inter/32] ue8m0
    global ushort*       restrict y_out,     // [M * top_k, N_lat] BF16
    const int N_lat, const int K_inter
) {
    const int mk = (int)get_group_id(1);
    const int e = topk_ids[mk];
    const int slot = (e >= 0) ? slot_map[e] : -1;
    if (slot < 0) return;

    const int n0 = ((int)get_group_id(0) * 4 + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N_lat) return;
    const bool has_n1 = (n0 + 1 < N_lat);

    const int K2 = K_inter >> 1;
    const int K32 = K_inter >> 5;
    global const ushort* arow = h_in + (long)mk * K_inter;
    global const uchar*  wrow0 = w2_u8 + ((long)slot * N_lat + n0) * K2;
    global const uchar*  srow0 = w2_sc_u8 + ((long)slot * N_lat + n0) * K32;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int kb0 = 0; kb0 < K32; kb0 += 16) {
        const int kb = kb0 + lane;
        if (kb < K32) {
            global const uint4* ap = (global const uint4*)(arow + (kb << 5));
            const ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
            const ushort8 a2 = as_ushort8(ap[2]), a3 = as_ushort8(ap[3]);
            const float8 af0 = (float8)(nc_bf2f(a0.s0), nc_bf2f(a0.s1), nc_bf2f(a0.s2), nc_bf2f(a0.s3),
                                        nc_bf2f(a0.s4), nc_bf2f(a0.s5), nc_bf2f(a0.s6), nc_bf2f(a0.s7));
            const float8 af1 = (float8)(nc_bf2f(a1.s0), nc_bf2f(a1.s1), nc_bf2f(a1.s2), nc_bf2f(a1.s3),
                                        nc_bf2f(a1.s4), nc_bf2f(a1.s5), nc_bf2f(a1.s6), nc_bf2f(a1.s7));
            const float8 af2 = (float8)(nc_bf2f(a2.s0), nc_bf2f(a2.s1), nc_bf2f(a2.s2), nc_bf2f(a2.s3),
                                        nc_bf2f(a2.s4), nc_bf2f(a2.s5), nc_bf2f(a2.s6), nc_bf2f(a2.s7));
            const float8 af3 = (float8)(nc_bf2f(a3.s0), nc_bf2f(a3.s1), nc_bf2f(a3.s2), nc_bf2f(a3.s3),
                                        nc_bf2f(a3.s4), nc_bf2f(a3.s5), nc_bf2f(a3.s6), nc_bf2f(a3.s7));
            {
                const float sc = nc_e8m0_to_f((uint)srow0[kb]) * 16384.0f;
                const uint4 wv = *(global const uint4*)(wrow0 + (kb << 4));
                float8 p = af0 * nc_e2m1_u32_to_f8(wv.x) + af1 * nc_e2m1_u32_to_f8(wv.y)
                         + af2 * nc_e2m1_u32_to_f8(wv.z) + af3 * nc_e2m1_u32_to_f8(wv.w);
                acc0 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc;
            }
            if (has_n1) {
                const float sc = nc_e8m0_to_f((uint)srow0[K32 + kb]) * 16384.0f;
                const uint4 wv = *(global const uint4*)(wrow0 + K2 + (kb << 4));
                float8 p = af0 * nc_e2m1_u32_to_f8(wv.x) + af1 * nc_e2m1_u32_to_f8(wv.y)
                         + af2 * nc_e2m1_u32_to_f8(wv.z) + af3 * nc_e2m1_u32_to_f8(wv.w);
                acc1 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc;
            }
        }
    }
    const float t0 = sub_group_reduce_add(acc0);
    const float t1 = has_n1 ? sub_group_reduce_add(acc1) : 0.0f;
    if (lane == 0) {
        global ushort* dst = y_out + (long)mk * N_lat + n0;
        dst[0] = nc_f2bf(t0);
        if (has_n1) dst[1] = nc_f2bf(t1);
    }
}

// Parallel 4-SG Zero-host-sync GPU-side expert deduplication for small verify batches (M = 2..4, M*top_k <= 64).
// All 64 threads work in parallel with 0 global loops & 0 atomics (~2 us vs 41 us -> -1.08 ms/step on Nano!).
// Grid: (1, 1, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_moe_group_small_m(
    global const int* restrict topk_ids,  // [M * top_k]
    global const int* restrict slot_map,  // [num_experts] -> slot or -1
    global int*       restrict tiles,     // [M * top_k, 3] = (slot, p0, np)
    global int*       restrict pair_tok,  // [M * top_k]
    global int*       restrict pair_mk,   // [M * top_k]
    global int*       restrict tile_cnt,  // [1] -> n_tiles
    const int M, const int top_k
) {
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int total = M * top_k;
    local int slots[64];
    local int head_p0[64];
    local int sg_tc[4];
    local int sg_pc[4];

    int sl = -1;
    if (lid < total) {
        const int e = topk_ids[lid];
        sl = (e >= 0) ? slot_map[e] : -1;
    }
    slots[lid] = sl;
    head_p0[lid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    int rank_in_exp = 0;
    int total_same = 0;
    int my_head = -1;
    if (lid < total && sl >= 0) {
        for (int j = 0; j < total; ++j) {
            if (slots[j] == sl) {
                if (j < lid) ++rank_in_exp;
                ++total_same;
            }
        }
        const int target_rank = rank_in_exp & ~3;
        int seen = 0;
        for (int j = 0; j <= lid; ++j) {
            if (slots[j] == sl) {
                if (seen == target_rank) { my_head = j; break; }
                ++seen;
            }
        }
    }
    const int is_head = (lid < total && sl >= 0 && (rank_in_exp & 3) == 0) ? 1 : 0;
    const int my_np = is_head ? min(4, total_same - rank_in_exp) : 0;

    const int ti_in_sg = sub_group_scan_exclusive_add(is_head);
    const int p0_in_sg = sub_group_scan_exclusive_add(my_np);
    const int ti_sg_sum = sub_group_reduce_add(is_head);
    const int p0_sg_sum = sub_group_reduce_add(my_np);
    if (lane == 0) { sg_tc[sg] = ti_sg_sum; sg_pc[sg] = p0_sg_sum; }
    barrier(CLK_LOCAL_MEM_FENCE);

    int ti_base = 0, p0_base = 0;
    for (int i = 0; i < sg; ++i) { ti_base += sg_tc[i]; p0_base += sg_pc[i]; }
    const int my_ti = ti_base + ti_in_sg;
    const int my_p0 = p0_base + p0_in_sg;
    if (is_head) {
        head_p0[lid] = my_p0;
        tiles[3 * my_ti + 0] = sl;
        tiles[3 * my_ti + 1] = my_p0;
        tiles[3 * my_ti + 2] = my_np;
    }
    if (lid == 0) {
        tile_cnt[0] = sg_tc[0] + sg_tc[1] + sg_tc[2] + sg_tc[3];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < total && sl >= 0) {
        const int pos = head_p0[my_head] + (rank_in_exp & 3);
        pair_mk[pos] = lid;
        pair_tok[pos] = lid / top_k;
    }
}

// 128-GRF 2-Row/SG 128B-Burst Coalesced Small-M Grouped MXFP4 MoE W1 + Clamped ReLU2 (M=2..4 verify, np <= 4, Local=128)!
// Strided-t loop eliminates ~68% dead unowned WGs on EP2 + 2x L1 activation reuse!
// IDENTICAL kb0 += 8 reduction order as M=1 nc_mxfp4_moe_w1_relu2_bf16 -> ndiff=0!
// Grid: (ceil(N_inter / 16), min(M * top_k, 16 on EP2), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w1_small_grouped(
    global const ushort* restrict u_in,
    global const int*    restrict tiles,
    global const int*    restrict pair_tok,
    global const int*    restrict pair_mk,
    global const int*    restrict tile_cnt,
    global const uchar*  restrict w1_u8,
    global const uchar*  restrict w1_sc_u8,
    global ushort*       restrict h_out,
    const int N_inter, const int K_lat, const float clamp_scale, const float inv_clamp_scale
) {
    const int nt = tile_cnt[0];
    const int t0 = (int)get_group_id(1);
    if (t0 >= nt) return;
    const int n0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N_inter) return;
    const bool has_n1 = (n0 + 1 < N_inter);
    const int t_step = (int)get_num_groups(1);
    const int K2 = K_lat >> 1;
    const int K32 = K_lat >> 5;
    const int bsub = lane >> 1;
    const int hh = lane & 1;

    for (int t = t0; t < nt; t += t_step) {
        const int slot = tiles[3 * t];
        const int p0 = tiles[3 * t + 1];
        const int np = tiles[3 * t + 2];
        const int m0 = pair_tok[p0];
        const int m1 = (np > 1) ? pair_tok[p0 + 1] : m0;
        const int m2 = (np > 2) ? pair_tok[p0 + 2] : m0;
        const int m3 = (np > 3) ? pair_tok[p0 + 3] : m0;

        global const uchar* wrow0 = w1_u8 + ((long)slot * N_inter + n0) * K2;
        global const uchar* srow0 = w1_sc_u8 + ((long)slot * N_inter + n0) * K32;

        if (np == 1) {
            float a00 = 0.0f, a10 = 0.0f;
            global const ushort* urow = u_in + (long)m0 * K_lat;
            for (int kb0 = 0; kb0 < K32; kb0 += 8) {
                const int kb = kb0 + bsub;
                if (kb < K32) {
                    const int woff = (kb << 4) + (hh << 3);
                    const float sc0 = nc_e8m0_to_f((uint)srow0[kb]) * 16384.0f;
                    const uint2 wv0 = *(global const uint2*)(wrow0 + woff);
                    const float8 wf00 = nc_e2m1_u32_to_f8(wv0.x);
                    const float8 wf01 = nc_e2m1_u32_to_f8(wv0.y);
                    const int k = (kb << 5) + (hh << 4);
                    global const uint4* ap = (global const uint4*)(urow + k);
                    const ushort8 u0 = as_ushort8(ap[0]), u1 = as_ushort8(ap[1]);
                    const float8 af0 = (float8)(nc_bf2f(u0.s0), nc_bf2f(u0.s1), nc_bf2f(u0.s2), nc_bf2f(u0.s3),
                                                nc_bf2f(u0.s4), nc_bf2f(u0.s5), nc_bf2f(u0.s6), nc_bf2f(u0.s7));
                    const float8 af1 = (float8)(nc_bf2f(u1.s0), nc_bf2f(u1.s1), nc_bf2f(u1.s2), nc_bf2f(u1.s3),
                                                nc_bf2f(u1.s4), nc_bf2f(u1.s5), nc_bf2f(u1.s6), nc_bf2f(u1.s7));
                    { float8 p = af0 * wf00 + af1 * wf01; a00 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc0; }
                    if (has_n1) {
                        const float sc1 = nc_e8m0_to_f((uint)srow0[K32 + kb]) * 16384.0f;
                        const uint2 wv1 = *(global const uint2*)(wrow0 + K2 + woff);
                        float8 p = af0 * nc_e2m1_u32_to_f8(wv1.x) + af1 * nc_e2m1_u32_to_f8(wv1.y);
                        a10 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc1;
                    }
                }
            }
            const float r00 = sub_group_reduce_add(a00);
            const float r10 = has_n1 ? sub_group_reduce_add(a10) : 0.0f;
            if (lane == 0) {
                global ushort* dst = h_out + (long)pair_mk[p0] * N_inter + n0;
                dst[0] = nc_clamped_relu2_fast(r00, clamp_scale, inv_clamp_scale);
                if (has_n1) dst[1] = nc_clamped_relu2_fast(r10, clamp_scale, inv_clamp_scale);
            }
            continue;
        }

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        for (int kb0 = 0; kb0 < K32; kb0 += 8) {
            const int kb = kb0 + bsub;
            if (kb < K32) {
                const int woff = (kb << 4) + (hh << 3);
                const float sc0 = nc_e8m0_to_f((uint)srow0[kb]) * 16384.0f;
                const uint2 wv0 = *(global const uint2*)(wrow0 + woff);
                const float8 wf00 = nc_e2m1_u32_to_f8(wv0.x);
                const float8 wf01 = nc_e2m1_u32_to_f8(wv0.y);
                float sc1 = 0.0f;
                float8 wf10 = (float8)(0.0f), wf11 = (float8)(0.0f);
                if (has_n1) {
                    sc1 = nc_e8m0_to_f((uint)srow0[K32 + kb]) * 16384.0f;
                    const uint2 wv1 = *(global const uint2*)(wrow0 + K2 + woff);
                    wf10 = nc_e2m1_u32_to_f8(wv1.x);
                    wf11 = nc_e2m1_u32_to_f8(wv1.y);
                }
                const int k = (kb << 5) + (hh << 4);
                #define NC_SMG2R_DOT(MROW, ACC0, ACC1) { \
                    global const uint4* ap = (global const uint4*)(u_in + (long)(MROW) * K_lat + k); \
                    const ushort8 u0 = as_ushort8(ap[0]), u1 = as_ushort8(ap[1]); \
                    const float8 af0 = (float8)(nc_bf2f(u0.s0), nc_bf2f(u0.s1), nc_bf2f(u0.s2), nc_bf2f(u0.s3), \
                                                nc_bf2f(u0.s4), nc_bf2f(u0.s5), nc_bf2f(u0.s6), nc_bf2f(u0.s7)); \
                    const float8 af1 = (float8)(nc_bf2f(u1.s0), nc_bf2f(u1.s1), nc_bf2f(u1.s2), nc_bf2f(u1.s3), \
                                                nc_bf2f(u1.s4), nc_bf2f(u1.s5), nc_bf2f(u1.s6), nc_bf2f(u1.s7)); \
                    { float8 p = af0 * wf00 + af1 * wf01; ACC0 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc0; } \
                    if (has_n1) { float8 p = af0 * wf10 + af1 * wf11; ACC1 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc1; } \
                }
                NC_SMG2R_DOT(m0, a00, a10);
                if (np > 1) NC_SMG2R_DOT(m1, a01, a11);
                if (np > 2) NC_SMG2R_DOT(m2, a02, a12);
                if (np > 3) NC_SMG2R_DOT(m3, a03, a13);
                #undef NC_SMG2R_DOT
            }
        }
        const float r00 = sub_group_reduce_add(a00);
        const float r01 = (np > 1) ? sub_group_reduce_add(a01) : 0.0f;
        const float r02 = (np > 2) ? sub_group_reduce_add(a02) : 0.0f;
        const float r03 = (np > 3) ? sub_group_reduce_add(a03) : 0.0f;
        const float r10 = has_n1 ? sub_group_reduce_add(a10) : 0.0f;
        const float r11 = (has_n1 && np > 1) ? sub_group_reduce_add(a11) : 0.0f;
        const float r12 = (has_n1 && np > 2) ? sub_group_reduce_add(a12) : 0.0f;
        const float r13 = (has_n1 && np > 3) ? sub_group_reduce_add(a13) : 0.0f;
        if (lane == 0) {
            #define NC_SMG2R_ST(PIDX, V0, V1) { \
                global ushort* dst = h_out + (long)pair_mk[PIDX] * N_inter + n0; \
                dst[0] = nc_clamped_relu2_fast((V0), clamp_scale, inv_clamp_scale); \
                if (has_n1) dst[1] = nc_clamped_relu2_fast((V1), clamp_scale, inv_clamp_scale); \
            }
            NC_SMG2R_ST(p0, r00, r10);
            if (np > 1) NC_SMG2R_ST(p0 + 1, r01, r11);
            if (np > 2) NC_SMG2R_ST(p0 + 2, r02, r12);
            if (np > 3) NC_SMG2R_ST(p0 + 3, r03, r13);
            #undef NC_SMG2R_ST
        }
    }
}

// 128-GRF 2-Row/SG 256B-Burst Coalesced Small-M Grouped MXFP4 MoE W2 (M=2..4 verify, np <= 4, Local=64)!
// 2 rows/SG halves h_in L1 traffic & BF16->FP32 conversion; strided-t loop eliminates dead WGs + 0 B spill!
// IDENTICAL kb0 += 16 reduction order & post-sum *sc as M=1 nc_mxfp4_moe_w2_bf16 -> ndiff=0!
// Grid: (ceil(N_lat / 8), min(M * top_k, 24 on EP2), 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w2_small_grouped(
    global const ushort* restrict h_in,
    global const int*    restrict tiles,
    global const int*    restrict pair_mk,
    global const int*    restrict tile_cnt,
    global const uchar*  restrict w2_u8,
    global const uchar*  restrict w2_sc_u8,
    global ushort*       restrict y_out,
    const int N_lat, const int K_inter
) {
    const int nt = tile_cnt[0];
    const int t0 = (int)get_group_id(1);
    if (t0 >= nt) return;
    const int n0 = ((int)get_group_id(0) * 4 + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N_lat) return;
    const bool has_n1 = (n0 + 1 < N_lat);
    const int t_step = (int)get_num_groups(1);
    const int K2 = K_inter >> 1;
    const int K32 = K_inter >> 5;

    for (int t = t0; t < nt; t += t_step) {
        const int slot = tiles[3 * t];
        const int p0 = tiles[3 * t + 1];
        const int np = tiles[3 * t + 2];
        const int mk0 = pair_mk[p0];
        const int mk1 = (np > 1) ? pair_mk[p0 + 1] : mk0;
        const int mk2 = (np > 2) ? pair_mk[p0 + 2] : mk0;
        const int mk3 = (np > 3) ? pair_mk[p0 + 3] : mk0;

        global const uchar* wrow0 = w2_u8 + ((long)slot * N_lat + n0) * K2;
        global const uchar* srow0 = w2_sc_u8 + ((long)slot * N_lat + n0) * K32;

        if (np == 1) {
            float acc0 = 0.0f, acc1 = 0.0f;
            global const ushort* hrow = h_in + (long)mk0 * K_inter;
            for (int kb0 = 0; kb0 < K32; kb0 += 16) {
                const int kb = kb0 + lane;
                if (kb < K32) {
                    global const uint4* ap = (global const uint4*)(hrow + (kb << 5));
                    const ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                    const ushort8 a2 = as_ushort8(ap[2]), a3 = as_ushort8(ap[3]);
                    const float8 af0 = (float8)(nc_bf2f(a0.s0), nc_bf2f(a0.s1), nc_bf2f(a0.s2), nc_bf2f(a0.s3),
                                                nc_bf2f(a0.s4), nc_bf2f(a0.s5), nc_bf2f(a0.s6), nc_bf2f(a0.s7));
                    const float8 af1 = (float8)(nc_bf2f(a1.s0), nc_bf2f(a1.s1), nc_bf2f(a1.s2), nc_bf2f(a1.s3),
                                                nc_bf2f(a1.s4), nc_bf2f(a1.s5), nc_bf2f(a1.s6), nc_bf2f(a1.s7));
                    const float8 af2 = (float8)(nc_bf2f(a2.s0), nc_bf2f(a2.s1), nc_bf2f(a2.s2), nc_bf2f(a2.s3),
                                                nc_bf2f(a2.s4), nc_bf2f(a2.s5), nc_bf2f(a2.s6), nc_bf2f(a2.s7));
                    const float8 af3 = (float8)(nc_bf2f(a3.s0), nc_bf2f(a3.s1), nc_bf2f(a3.s2), nc_bf2f(a3.s3),
                                                nc_bf2f(a3.s4), nc_bf2f(a3.s5), nc_bf2f(a3.s6), nc_bf2f(a3.s7));
                    {
                        const float sc = nc_e8m0_to_f((uint)srow0[kb]) * 16384.0f;
                        const uint4 wv = *(global const uint4*)(wrow0 + (kb << 4));
                        float8 p = af0 * nc_e2m1_u32_to_f8(wv.x) + af1 * nc_e2m1_u32_to_f8(wv.y)
                                 + af2 * nc_e2m1_u32_to_f8(wv.z) + af3 * nc_e2m1_u32_to_f8(wv.w);
                        acc0 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc;
                    }
                    if (has_n1) {
                        const float sc = nc_e8m0_to_f((uint)srow0[K32 + kb]) * 16384.0f;
                        const uint4 wv = *(global const uint4*)(wrow0 + K2 + (kb << 4));
                        float8 p = af0 * nc_e2m1_u32_to_f8(wv.x) + af1 * nc_e2m1_u32_to_f8(wv.y)
                                 + af2 * nc_e2m1_u32_to_f8(wv.z) + af3 * nc_e2m1_u32_to_f8(wv.w);
                        acc1 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc;
                    }
                }
            }
            const float t0_r = sub_group_reduce_add(acc0);
            const float t1_r = has_n1 ? sub_group_reduce_add(acc1) : 0.0f;
            if (lane == 0) {
                global ushort* dst = y_out + (long)mk0 * N_lat + n0;
                dst[0] = nc_f2bf(t0_r);
                if (has_n1) dst[1] = nc_f2bf(t1_r);
            }
            continue;
        }

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        for (int kb0 = 0; kb0 < K32; kb0 += 16) {
            const int kb = kb0 + lane;
            if (kb < K32) {
                const int k = kb << 5;
                {
                    const float sc0 = nc_e8m0_to_f((uint)srow0[kb]) * 16384.0f;
                    const uint4 wv0 = *(global const uint4*)(wrow0 + (kb << 4));
                    const float8 w0a = nc_e2m1_u32_to_f8(wv0.x), w0b = nc_e2m1_u32_to_f8(wv0.y);
                    const float8 w0c = nc_e2m1_u32_to_f8(wv0.z), w0d = nc_e2m1_u32_to_f8(wv0.w);
                    #define NC_SMG2_1R_DOT(MKROW, ACC) { \
                        global const uint4* ap = (global const uint4*)(h_in + (long)(MKROW) * K_inter + k); \
                        const ushort8 u0 = as_ushort8(ap[0]), u1 = as_ushort8(ap[1]); \
                        const ushort8 u2 = as_ushort8(ap[2]), u3 = as_ushort8(ap[3]); \
                        float8 p = (float8)(nc_bf2f(u0.s0), nc_bf2f(u0.s1), nc_bf2f(u0.s2), nc_bf2f(u0.s3), \
                                            nc_bf2f(u0.s4), nc_bf2f(u0.s5), nc_bf2f(u0.s6), nc_bf2f(u0.s7)) * w0a \
                                 + (float8)(nc_bf2f(u1.s0), nc_bf2f(u1.s1), nc_bf2f(u1.s2), nc_bf2f(u1.s3), \
                                            nc_bf2f(u1.s4), nc_bf2f(u1.s5), nc_bf2f(u1.s6), nc_bf2f(u1.s7)) * w0b \
                                 + (float8)(nc_bf2f(u2.s0), nc_bf2f(u2.s1), nc_bf2f(u2.s2), nc_bf2f(u2.s3), \
                                            nc_bf2f(u2.s4), nc_bf2f(u2.s5), nc_bf2f(u2.s6), nc_bf2f(u2.s7)) * w0c \
                                 + (float8)(nc_bf2f(u3.s0), nc_bf2f(u3.s1), nc_bf2f(u3.s2), nc_bf2f(u3.s3), \
                                            nc_bf2f(u3.s4), nc_bf2f(u3.s5), nc_bf2f(u3.s6), nc_bf2f(u3.s7)) * w0d; \
                        ACC += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc0; \
                    }
                    NC_SMG2_1R_DOT(mk0, a00);
                    if (np > 1) NC_SMG2_1R_DOT(mk1, a01);
                    if (np > 2) NC_SMG2_1R_DOT(mk2, a02);
                    if (np > 3) NC_SMG2_1R_DOT(mk3, a03);
                    #undef NC_SMG2_1R_DOT
                }
                if (has_n1) {
                    const float sc1 = nc_e8m0_to_f((uint)srow0[K32 + kb]) * 16384.0f;
                    const uint4 wv1 = *(global const uint4*)(wrow0 + K2 + (kb << 4));
                    const float8 w1a = nc_e2m1_u32_to_f8(wv1.x), w1b = nc_e2m1_u32_to_f8(wv1.y);
                    const float8 w1c = nc_e2m1_u32_to_f8(wv1.z), w1d = nc_e2m1_u32_to_f8(wv1.w);
                    #define NC_SMG2_1R_DOT(MKROW, ACC) { \
                        global const uint4* ap = (global const uint4*)(h_in + (long)(MKROW) * K_inter + k); \
                        const ushort8 u0 = as_ushort8(ap[0]), u1 = as_ushort8(ap[1]); \
                        const ushort8 u2 = as_ushort8(ap[2]), u3 = as_ushort8(ap[3]); \
                        float8 p = (float8)(nc_bf2f(u0.s0), nc_bf2f(u0.s1), nc_bf2f(u0.s2), nc_bf2f(u0.s3), \
                                            nc_bf2f(u0.s4), nc_bf2f(u0.s5), nc_bf2f(u0.s6), nc_bf2f(u0.s7)) * w1a \
                                 + (float8)(nc_bf2f(u1.s0), nc_bf2f(u1.s1), nc_bf2f(u1.s2), nc_bf2f(u1.s3), \
                                            nc_bf2f(u1.s4), nc_bf2f(u1.s5), nc_bf2f(u1.s6), nc_bf2f(u1.s7)) * w1b \
                                 + (float8)(nc_bf2f(u2.s0), nc_bf2f(u2.s1), nc_bf2f(u2.s2), nc_bf2f(u2.s3), \
                                            nc_bf2f(u2.s4), nc_bf2f(u2.s5), nc_bf2f(u2.s6), nc_bf2f(u2.s7)) * w1c \
                                 + (float8)(nc_bf2f(u3.s0), nc_bf2f(u3.s1), nc_bf2f(u3.s2), nc_bf2f(u3.s3), \
                                            nc_bf2f(u3.s4), nc_bf2f(u3.s5), nc_bf2f(u3.s6), nc_bf2f(u3.s7)) * w1d; \
                        ACC += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc1; \
                    }
                    NC_SMG2_1R_DOT(mk0, a10);
                    if (np > 1) NC_SMG2_1R_DOT(mk1, a11);
                    if (np > 2) NC_SMG2_1R_DOT(mk2, a12);
                    if (np > 3) NC_SMG2_1R_DOT(mk3, a13);
                    #undef NC_SMG2_1R_DOT
                }
            }
        }
        const float r00 = sub_group_reduce_add(a00), r10 = has_n1 ? sub_group_reduce_add(a10) : 0.0f;
        const float r01 = (np > 1) ? sub_group_reduce_add(a01) : 0.0f, r11 = (has_n1 && np > 1) ? sub_group_reduce_add(a11) : 0.0f;
        const float r02 = (np > 2) ? sub_group_reduce_add(a02) : 0.0f, r12 = (has_n1 && np > 2) ? sub_group_reduce_add(a12) : 0.0f;
        const float r03 = (np > 3) ? sub_group_reduce_add(a03) : 0.0f, r13 = (has_n1 && np > 3) ? sub_group_reduce_add(a13) : 0.0f;
        if (lane == 0) {
            #define NC_SMG2_ST(MKROW, V0, V1) { global ushort* d = y_out + (long)(MKROW) * N_lat + n0; d[0] = nc_f2bf(V0); if (has_n1) d[1] = nc_f2bf(V1); }
            NC_SMG2_ST(mk0, r00, r10);
            if (np > 1) NC_SMG2_ST(mk1, r01, r11);
            if (np > 2) NC_SMG2_ST(mk2, r02, r12);
            if (np > 3) NC_SMG2_ST(mk3, r03, r13);
            #undef NC_SMG2_ST
        }
    }
}

#ifndef NC_DECODE128_ONLY

// 64B-Coalesced SLM-Transposed + Hardware 2D-Block-Read 32M x 128N XMX Grouped MXFP4 MoE W1 + Clamped ReLU2!
// * u_sorted[p0..p0+np-1, K_lat] is 100% contiguous (64B-aligned) -> hardware 2D block read for A!
// * All 128 threads cooperatively load 128 rows x 64B (128 K = 4 blocks = 1 FULL 64B cache line/row!) into 8.5 KiB
//   bank-conflict-free transposed SLM W_raw[16][128] + S_raw[4][128] -> ONLY 1 barrier per 128 K!
// High-Occupancy 16-SG (Local=256) Double-Buffered 32.9 KiB-SLM 128M x 128N XMX Grouped MXFP4 GEMM Core!
// * 256 threads = 128 output rows x 2 K=32 blocks -> overlaps kb+2 global load + FP16->FP32 hoisted-scale dequant with XMX DPAS!
// * 8x SLM weight reuse across 8 sg_m subgroups (16M x 64N/SG = ONLY 8 float8 accs -> 0 B spill!), 1 barrier per K=64!
// Requires K_IN >= 64 and K_IN % 64 == 0.
#define NC_MOE_XMX_64X128_BODY(A_BASE, W_U8, W_SC, N_OUT, K_IN) \
    const int tid = (int)get_local_id(0); \
    const int sg = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int sg_m = sg >> 1; \
    const int sg_n = sg & 1; \
    const int m_base = sg_m * 16; \
    const int n0_base = wg_n0 + sg_n * 64; \
    const int col0 = n0_base + lane; \
    const int col1 = col0 + 16; \
    const int col2 = col0 + 32; \
    const int col3 = col0 + 48; \
    const int K2 = (K_IN) >> 1; \
    const int K32 = (K_IN) >> 5; \
    const int a_pitch = (K_IN) * 2; \
    global const uchar* w_base = (W_U8) + (size_t)slot * (size_t)(N_OUT) * (size_t)K2; \
    global const uchar* s_base = (W_SC) + (size_t)slot * (size_t)(N_OUT) * (size_t)K32; \
    local uint W_bf16[2][4 * 1028] __attribute__((aligned(64))); \
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f); \
    float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f); \
    float8 h0 = (float8)(0.0f), h1 = (float8)(0.0f); \
    float8 j0 = (float8)(0.0f), j1 = (float8)(0.0f); \
    const int w_row = tid >> 1; \
    const int w_q = tid & 1; \
    const int n_a = min(wg_n0 + w_row, (N_OUT) - 1); \
    const int np_a = w_row >> 4; \
    const int nl = w_row & 15; \
    global const uchar* wrow = w_base + (size_t)n_a * (size_t)K2; \
    global const uchar* srow = s_base + (size_t)n_a * (size_t)K32; \
    const int slm0 = (w_q * 2 + 0) * 1028 + np_a * 128 + nl; \
    const int slm1 = (w_q * 2 + 1) * 1028 + np_a * 128 + nl; \
    const bool do_m1 = (m_base + 8 < np); \
    const int sg_n_off = sg_n * 512; \
    { \
        const uint4 qa = *(global const uint4*)(wrow + (size_t)(w_q << 4)); \
        const uint ea = (uint)srow[w_q]; \
        nc_deq32_f16_to_slm(qa, ea, &W_bf16[0][slm0], &W_bf16[0][slm1]); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int wbuf = 0; \
    for (int kb = 0; kb < K32; kb += 2) { \
        const int nbuf = wbuf ^ 1; \
        const bool has_nxt = (kb + 2 < K32); \
        if (has_nxt) { \
            const int kn = kb + 2 + w_q; \
            const uint4 qa = *(global const uint4*)(wrow + (size_t)(kn << 4)); \
            const uint ea = (uint)srow[kn]; \
            nc_deq32_f16_to_slm(qa, ea, &W_bf16[nbuf][slm0], &W_bf16[nbuf][slm1]); \
        } \
        if (m_base < np) { \
            _Pragma("unroll") \
            for (int ks = 0; ks < 2; ++ks) { \
                ushort ab[32]; \
                intel_sub_group_2d_block_read_16b_16r16x2c((global void*)(A_BASE), a_pitch, np, a_pitch, (int2)((kb + ks) << 5, m_base), ab); \
                const int s0_off = (ks * 2 + 0) * 1028 + sg_n_off; \
                const int s1_off = (ks * 2 + 1) * 1028 + sg_n_off; \
                { \
                    const int8 w0 = as_int8(intel_sub_group_block_read8(&W_bf16[wbuf][s0_off])); \
                    const int8 w1 = as_int8(intel_sub_group_block_read8(&W_bf16[wbuf][s0_off + 128])); \
                    const int8 w2 = as_int8(intel_sub_group_block_read8(&W_bf16[wbuf][s0_off + 256])); \
                    const int8 w3 = as_int8(intel_sub_group_block_read8(&W_bf16[wbuf][s0_off + 384])); \
                    const short8 a0 = as_short8(vload8(0, &ab[0])); \
                    f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, w0, f0); g0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, w1, g0); \
                    h0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, w2, h0); j0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, w3, j0); \
                    if (do_m1) { const short8 a1 = as_short8(vload8(0, &ab[8])); \
                        f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, w0, f1); g1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, w1, g1); \
                        h1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, w2, h1); j1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, w3, j1); } \
                } \
                { \
                    const int8 w0 = as_int8(intel_sub_group_block_read8(&W_bf16[wbuf][s1_off])); \
                    const int8 w1 = as_int8(intel_sub_group_block_read8(&W_bf16[wbuf][s1_off + 128])); \
                    const int8 w2 = as_int8(intel_sub_group_block_read8(&W_bf16[wbuf][s1_off + 256])); \
                    const int8 w3 = as_int8(intel_sub_group_block_read8(&W_bf16[wbuf][s1_off + 384])); \
                    const short8 a2 = as_short8(vload8(0, &ab[16])); \
                    f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, w0, f0); g0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, w1, g0); \
                    h0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, w2, h0); j0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, w3, j0); \
                    if (do_m1) { const short8 a3 = as_short8(vload8(0, &ab[24])); \
                        f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, w0, f1); g1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, w1, g1); \
                        h1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, w2, h1); j1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, w3, j1); } \
                } \
            } \
        } \
        if (has_nxt) { barrier(CLK_LOCAL_MEM_FENCE); wbuf = nbuf; } \
    }

// 16-SG (Local=256) 128M x 128N XMX Grouped MXFP4 MoE W1 + Clamped ReLU2!
// Grid: (ceil(N_inter / 128), n_tiles, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w1_grouped_bf16(
    global const ushort* restrict u_sorted,  // [n_pairs, K_lat] contiguous BF16
    global const int*    restrict tiles,     // [n_tiles, 3] = (slot, p0, np <= 128)
    global const uchar*  restrict w1_u8,     // [num_slots, N_inter, K_lat/2]
    global const uchar*  restrict w1_sc_u8,  // [num_slots, N_inter, K_lat/32]
    global ushort*       restrict h_sorted,  // [n_pairs, N_inter] contiguous BF16
    const int N_inter, const int K_lat, const float clamp_scale, const float inv_clamp_scale
) {
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N_inter) return;
    const int t = (int)get_group_id(1);
    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    global const ushort* a_base = u_sorted + (size_t)p0 * (size_t)K_lat;

    NC_MOE_XMX_64X128_BODY(a_base, w1_u8, w1_sc_u8, N_inter, K_lat)

    if (m_base < np) {
        global ushort* h_base = h_sorted + (size_t)p0 * (size_t)N_inter;
        const int h_pitch = N_inter * 2;
        const bool pitch_ok = ((h_pitch & 15) == 0);
        #define NC_W1_ST_COL(NOFF, COL, R0, V) { \
            if (pitch_ok && (n0_base + (NOFF) + 16 <= N_inter) && ((R0) + 8 <= np)) { \
                ushort outv[8]; \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) outv[r] = nc_clamped_relu2_fast((V)[r], clamp_scale, inv_clamp_scale); \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)h_base, h_pitch, np, h_pitch, (int2)(n0_base + (NOFF), (R0)), outv); \
            } else if ((COL) < N_inter) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) \
                    if ((R0) + r < np) h_base[(size_t)((R0) + r) * (size_t)N_inter + (size_t)(COL)] = nc_clamped_relu2_fast((V)[r], clamp_scale, inv_clamp_scale); \
            } \
        }
        #define NC_W1_ST_Q(R0, V0, V1, V2, V3) { \
            const int r0 = (R0); \
            if (r0 < np) { \
                NC_W1_ST_COL(0,  col0, r0, V0); \
                NC_W1_ST_COL(16, col1, r0, V1); \
                NC_W1_ST_COL(32, col2, r0, V2); \
                NC_W1_ST_COL(48, col3, r0, V3); \
            } \
        }
        NC_W1_ST_Q(m_base,     f0, g0, h0, j0);
        NC_W1_ST_Q(m_base + 8, f1, g1, h1, j1);
        #undef NC_W1_ST_Q
        #undef NC_W1_ST_COL
    }
}

// 16-SG (Local=256) 128M x 128N XMX Grouped MXFP4 MoE W2!
// Grid: (ceil(N_lat / 128), n_tiles, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w2_grouped_bf16(
    global const ushort* restrict h_sorted,  // [n_pairs, K_inter] contiguous BF16
    global const int*    restrict tiles,     // [n_tiles, 3] = (slot, p0, np <= 128)
    global const int*    restrict pair_mk,   // [n_pairs] -> output row mk in y_out
    global const uchar*  restrict w2_u8,     // [num_slots, N_lat, K_inter/2]
    global const uchar*  restrict w2_sc_u8,  // [num_slots, N_lat, K_inter/32]
    global ushort*       restrict y_out,     // [M * top_k, N_lat] BF16
    const int N_lat, const int K_inter
) {
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N_lat) return;
    const int t = (int)get_group_id(1);
    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    global const ushort* a_base = h_sorted + (size_t)p0 * (size_t)K_inter;

    NC_MOE_XMX_64X128_BODY(a_base, w2_u8, w2_sc_u8, N_lat, K_inter)

    if (m_base < np) {
        const bool ok0 = (col0 < N_lat), ok1 = (col1 < N_lat), ok2 = (col2 < N_lat), ok3 = (col3 < N_lat);
        #define NC_W2_ST_Q(R0, V0, V1, V2, V3) { \
            const int r0 = (R0); \
            if (r0 < np) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    if (r0 + r < np) { \
                        const size_t row_off = (size_t)pair_mk[p0 + r0 + r] * (size_t)N_lat; \
                        if (ok0) y_out[row_off + (size_t)col0] = nc_f2bf((V0)[r]); \
                        if (ok1) y_out[row_off + (size_t)col1] = nc_f2bf((V1)[r]); \
                        if (ok2) y_out[row_off + (size_t)col2] = nc_f2bf((V2)[r]); \
                        if (ok3) y_out[row_off + (size_t)col3] = nc_f2bf((V3)[r]); \
                    } \
                } \
            } \
        }
        NC_W2_ST_Q(m_base,     f0, g0, h0, j0);
        NC_W2_ST_Q(m_base + 8, f1, g1, h1, j1);
        #undef NC_W2_ST_Q
    }
}

// 100% GPU-Side Zero-Host-Sync Resident MoE Prefill Planner (128-token tiles for 128M x 128N XMX)!
// Writes meta[0] = n_pairs, meta[1] = n_tiles.
// Grid: (1, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_moe_group_prefill_plan(
    global const int* restrict topk_ids,  // [M * top_k]
    global const int* restrict slot_map,  // [num_experts] -> slot [0..n_slots-1] or -1
    global int*       restrict tiles,     // [max_tiles, 3] = (slot, p0, np <= 128)
    global int*       restrict pair_tok,  // [M * top_k]
    global int*       restrict pair_mk,   // [M * top_k]
    global int*       restrict meta,      // [2] = {n_pairs, n_tiles}
    const int M, const int top_k, const int E, const int n_slots
) {
    const int tid = (int)get_local_id(0);
    const int total_mk = M * top_k;
    local int counts[512];
    local int offs[512];
    local int tile_offs[512];
    local int cur[512];

    for (int sl = tid; sl < n_slots; sl += 256) counts[sl] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int mk = tid; mk < total_mk; mk += 256) {
        const int e = topk_ids[mk];
        if (e >= 0 && e < E) {
            const int sl = slot_map[e];
            if (sl >= 0 && sl < n_slots) atomic_inc((volatile local int*)&counts[sl]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0) {
        int p_run = 0;
        int t_run = 0;
        for (int sl = 0; sl < n_slots; ++sl) {
            const int c = counts[sl];
            offs[sl] = p_run;
            cur[sl] = p_run;
            tile_offs[sl] = t_run;
            p_run += c;
            t_run += (c + 127) >> 7;
        }
        meta[0] = p_run;
        meta[1] = t_run;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int sl = tid; sl < n_slots; sl += 256) {
        const int c = counts[sl];
        const int base = offs[sl];
        int ti = tile_offs[sl];
        for (int off = 0; off < c; off += 128) {
            tiles[3 * ti + 0] = sl;
            tiles[3 * ti + 1] = base + off;
            tiles[3 * ti + 2] = min(128, c - off);
            ++ti;
        }
    }

    for (int mk = tid; mk < total_mk; mk += 256) {
        const int e = topk_ids[mk];
        if (e >= 0 && e < E) {
            const int sl = slot_map[e];
            if (sl >= 0 && sl < n_slots) {
                const int pos = atomic_inc((volatile local int*)&cur[sl]);
                pair_mk[pos] = mk;
                pair_tok[pos] = mk / top_k;
            }
        }
    }
}

// Dynamic-count GPU-resident gather: checks p < meta[0] (zero host sync!).
// Grid: (max_pairs, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_moe_gather_bf16_dyn(
    global const ushort* restrict src,
    global const int*    restrict pair_tok,
    global const int*    restrict meta, // meta[0] = n_pairs
    global ushort*       restrict dst,
    const int K
) {
    const int p = (int)get_group_id(0);
    if (p >= meta[0]) return;
    const int tid = (int)get_local_id(0);
    const int tok = pair_tok[p];
    const int n_vec = K >> 3;
    global const uint4* sp = (global const uint4*)(src + (size_t)tok * (size_t)K);
    global uint4* dp = (global uint4*)(dst + (size_t)p * (size_t)K);
    for (int v = tid; v < n_vec; v += 256) dp[v] = sp[v];
}

// Dynamic-tile-count 16-SG (Local=256) 128M x 128N Grouped MXFP4 MoE W1 (zero host sync: checks t < meta[1]!).
// Grid: (ceil(N_inter / 128), max_tiles, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w1_grouped_dyn(
    global const ushort* restrict u_sorted,
    global const int*    restrict tiles,
    global const int*    restrict meta, // meta[1] = n_tiles
    global const uchar*  restrict w1_u8,
    global const uchar*  restrict w1_sc_u8,
    global ushort*       restrict h_sorted,
    const int N_inter, const int K_lat, const float clamp_scale, const float inv_clamp_scale
) {
    const int t = (int)get_group_id(1);
    if (t >= meta[1]) return;
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N_inter) return;
    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    global const ushort* a_base = u_sorted + (size_t)p0 * (size_t)K_lat;

    NC_MOE_XMX_64X128_BODY(a_base, w1_u8, w1_sc_u8, N_inter, K_lat)

    if (m_base < np) {
        global ushort* h_base = h_sorted + (size_t)p0 * (size_t)N_inter;
        const int h_pitch = N_inter * 2;
        const bool pitch_ok = ((h_pitch & 15) == 0);
        #define NC_W1D_ST_COL(NOFF, COL, R0, V) { \
            if (pitch_ok && (n0_base + (NOFF) + 16 <= N_inter) && ((R0) + 8 <= np)) { \
                ushort outv[8]; \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) outv[r] = nc_clamped_relu2_fast((V)[r], clamp_scale, inv_clamp_scale); \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)h_base, h_pitch, np, h_pitch, (int2)(n0_base + (NOFF), (R0)), outv); \
            } else if ((COL) < N_inter) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) \
                    if ((R0) + r < np) h_base[(size_t)((R0) + r) * (size_t)N_inter + (size_t)(COL)] = nc_clamped_relu2_fast((V)[r], clamp_scale, inv_clamp_scale); \
            } \
        }
        #define NC_W1D_ST_Q(R0, V0, V1, V2, V3) { \
            const int r0 = (R0); \
            if (r0 < np) { \
                NC_W1D_ST_COL(0,  col0, r0, V0); \
                NC_W1D_ST_COL(16, col1, r0, V1); \
                NC_W1D_ST_COL(32, col2, r0, V2); \
                NC_W1D_ST_COL(48, col3, r0, V3); \
            } \
        }
        NC_W1D_ST_Q(m_base,     f0, g0, h0, j0);
        NC_W1D_ST_Q(m_base + 8, f1, g1, h1, j1);
        #undef NC_W1D_ST_Q
        #undef NC_W1D_ST_COL
    }
}

// Dynamic-tile-count 16-SG (Local=256) 128M x 128N Grouped MXFP4 MoE W2 (zero host sync: checks t < meta[1]!).
// Grid: (ceil(N_lat / 128), max_tiles, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w2_grouped_dyn(
    global const ushort* restrict h_sorted,
    global const int*    restrict tiles,
    global const int*    restrict pair_mk,
    global const int*    restrict meta, // meta[1] = n_tiles
    global const uchar*  restrict w2_u8,
    global const uchar*  restrict w2_sc_u8,
    global ushort*       restrict y_out,
    const int N_lat, const int K_inter
) {
    const int t = (int)get_group_id(1);
    if (t >= meta[1]) return;
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N_lat) return;
    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    global const ushort* a_base = h_sorted + (size_t)p0 * (size_t)K_inter;

    NC_MOE_XMX_64X128_BODY(a_base, w2_u8, w2_sc_u8, N_lat, K_inter)

    if (m_base < np) {
        const bool ok0 = (col0 < N_lat), ok1 = (col1 < N_lat), ok2 = (col2 < N_lat), ok3 = (col3 < N_lat);
        #define NC_W2D_ST_Q(R0, V0, V1, V2, V3) { \
            const int r0 = (R0); \
            if (r0 < np) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    if (r0 + r < np) { \
                        const size_t row_off = (size_t)pair_mk[p0 + r0 + r] * (size_t)N_lat; \
                        if (ok0) y_out[row_off + (size_t)col0] = nc_f2bf((V0)[r]); \
                        if (ok1) y_out[row_off + (size_t)col1] = nc_f2bf((V1)[r]); \
                        if (ok2) y_out[row_off + (size_t)col2] = nc_f2bf((V2)[r]); \
                        if (ok3) y_out[row_off + (size_t)col3] = nc_f2bf((V3)[r]); \
                    } \
                } \
            } \
        }
        NC_W2D_ST_Q(m_base,     f0, g0, h0, j0);
        NC_W2D_ST_Q(m_base + 8, f1, g1, h1, j1);
        #undef NC_W2D_ST_Q
    }
}

// Direct-Weighted-Accumulate Grouped MXFP4 MoE W2 -> FP32 [M, N_lat] for 1-sweep 16K-32K Flash 422B wide prefill!
// Uses native Xe2 hardware LSC ATOMIC_FADD when cl_ext_float_atomics is available (10x faster than CAS spin-loop!).
inline void nc_atomic_add_f32(global float* addr, float val) {
#if defined(__opencl_c_ext_fp32_global_atomic_add)
    atomic_fetch_add_explicit((volatile global atomic_float*)addr, val, memory_order_relaxed, memory_scope_device);
#else
    volatile global atomic_uint* uaddr = (volatile global atomic_uint*)addr;
    uint expected = atomic_load_explicit(uaddr, memory_order_relaxed, memory_scope_device);
    while (true) {
        uint desired = as_uint(as_float(expected) + val);
        if (atomic_compare_exchange_weak_explicit(uaddr, &expected, desired,
                                                  memory_order_relaxed, memory_order_relaxed, memory_scope_device))
            break;
    }
#endif
}

// Grid: (ceil(N_lat / 128), n_tiles, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w2_grouped_accum_f32(
    global const ushort* restrict h_sorted,
    global const int*    restrict tiles,
    global const int*    restrict pair_tok,
    global const int*    restrict pair_mk,
    global const float*  restrict topk_w,
    global const uchar*  restrict w2_u8,
    global const uchar*  restrict w2_sc_u8,
    global float*        restrict lat_f32, // [M, N_lat] zeroed before layer's stripes
    const int N_lat, const int K_inter
) {
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N_lat) return;
    const int t = (int)get_group_id(1);
    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    global const ushort* a_base = h_sorted + (size_t)p0 * (size_t)K_inter;

    NC_MOE_XMX_64X128_BODY(a_base, w2_u8, w2_sc_u8, N_lat, K_inter)

    if (m_base < np) {
        const bool ok0 = (col0 < N_lat), ok1 = (col1 < N_lat), ok2 = (col2 < N_lat), ok3 = (col3 < N_lat);
        #define NC_W2A_ST_Q(R0, V0, V1, V2, V3) { \
            const int r0 = (R0); \
            if (r0 < np) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    if (r0 + r < np) { \
                        const int p = p0 + r0 + r; \
                        const float w = topk_w[pair_mk[p]]; \
                        const size_t row_off = (size_t)pair_tok[p] * (size_t)N_lat; \
                        if (ok0) nc_atomic_add_f32(&lat_f32[row_off + (size_t)col0], w * nc_bfr((V0)[r])); \
                        if (ok1) nc_atomic_add_f32(&lat_f32[row_off + (size_t)col1], w * nc_bfr((V1)[r])); \
                        if (ok2) nc_atomic_add_f32(&lat_f32[row_off + (size_t)col2], w * nc_bfr((V2)[r])); \
                        if (ok3) nc_atomic_add_f32(&lat_f32[row_off + (size_t)col3], w * nc_bfr((V3)[r])); \
                    } \
                } \
            } \
        }
        NC_W2A_ST_Q(m_base,     f0, g0, h0, j0);
        NC_W2A_ST_Q(m_base + 8, f1, g1, h1, j1);
        #undef NC_W2A_ST_Q
    }
}
#undef NC_MOE_XMX_64X128_BODY

// ============================================================================================================
// INT8 W8A8 Grouped MXFP4 MoE XMX (2x hardware TOPS via intel_sub_group_i8_i8_matrix_mad_k32!)
// * 2 * e2m1 in {-12..+12} is 100.000% EXACT in signed int8 (ZERO weight quantization error!).
// * Double-buffered 18 KiB SLM (W_i8[2][2*1028] + S_w[2][2*128]) -> 1 barrier per K=64, 4 WGs/Xe-core!
// * Activations quantized per-32 (u_i8 / h_i8 = HALF GDDR6 bandwidth, fused into gather & W1 epilogue -> 0 extra launches!).
// ============================================================================================================
typedef ushort nc_ushort64 __attribute__((ext_vector_type(64)));
nc_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#define NC_I8_AROW(XB, RB) as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, \
    8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))

inline float8 nc_load_f8_bounded(global const float* p, int n) {
    if (n >= 8) return vload8(0, p);
    return (float8)(
        (0 < n) ? p[0] : 0.0f, (1 < n) ? p[1] : 0.0f, (2 < n) ? p[2] : 0.0f, (3 < n) ? p[3] : 0.0f,
        (4 < n) ? p[4] : 0.0f, (5 < n) ? p[5] : 0.0f, (6 < n) ? p[6] : 0.0f, (7 < n) ? p[7] : 0.0f);
}

// Gather u[pair_tok[p]] -> int8 [P, K] + column-major scale [K/32, sc_stride] (1 WG per row, Local=128 = 8 SGs).
// Grid: (n_pairs or max_pairs, 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_moe_gather_i8_g32(
    global const ushort* restrict src,      // [M, K] BF16
    global const int*    restrict pair_tok, // [P]
    global const int*    restrict meta,     // nullable if use_meta==0; else meta[0] = n_pairs
    global char*         restrict dst_i8,   // [P, K] int8
    global float*        restrict dst_sc,   // [K/32, sc_stride] FP32
    const int K, const int sc_stride, const int use_meta
) {
    const int p = (int)get_group_id(0);
    if (use_meta && p >= meta[0]) return;
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tok = pair_tok[p];
    const int K32 = K >> 5;
    global const ushort* srow = src + (size_t)tok * (size_t)K;
    global char* drow = dst_i8 + (size_t)p * (size_t)K;
    for (int kb = sg; kb < K32; kb += 8) {
        const int k0 = kb << 5;
        const float v0 = nc_bf2f(srow[k0 + lane]);
        const float v1 = nc_bf2f(srow[k0 + 16 + lane]);
        const float mx = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        const float sc = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        drow[k0 + lane]      = (char)(int)rint(v0 * inv);
        drow[k0 + 16 + lane] = (char)(int)rint(v1 * inv);
        if (lane == 0) dst_sc[(size_t)kb * (size_t)sc_stride + (size_t)p] = sc;
    }
}

/* One row of the KS2 step: load only this row's activation/scale, then both MADs.
   Hoisting all four rows' a/sa values (as before) kept 8 extra vectors live
   across the whole step and spilled 256-576 B on IGC 26.44; per-row live
   ranges keep the same per-accumulator accumulation order. */
#define NC_I8_KS2_ROW(R, DO, RB, WA, WB, SA, SB, AA, AB) { \
    if (DO) { \
        const short8 a_r = NC_I8_AROW(xb, (RB) + (R)); \
        const float8 sa_r = nc_load_f8_bounded(asp + 8 * (R), np - (m_base + 8 * (R))); \
        AA = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a_r, WA, (int8)(0))) * SA, sa_r, AA); \
        AB = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a_r, WB, (int8)(0))) * SB, sa_r, AB); \
    } \
}
#define NC_MOE_I8_KS2_STEP(KS2, RB, A_SC, SC_STRIDE) { \
    const int soff = (KS2) * 1028 + sg_n * 512; \
    const int swo = (KS2) * 128 + sg_n * 64 + lane; \
    global const float* asp = (A_SC) + (size_t)(kb + (KS2)) * (size_t)(SC_STRIDE) + (size_t)(p0 + m_base); \
    { \
        const int8 w0 = as_int8(intel_sub_group_block_read8(&W_i8[wbuf][soff])); \
        const int8 w1 = as_int8(intel_sub_group_block_read8(&W_i8[wbuf][soff + 128])); \
        const float sw0 = S_w[wbuf][swo], sw1 = S_w[wbuf][swo + 16]; \
        NC_I8_KS2_ROW(0, true,   (RB), w0, w1, sw0, sw1, f0, g0); \
        NC_I8_KS2_ROW(1, do_m1,  (RB), w0, w1, sw0, sw1, f1, g1); \
        NC_I8_KS2_ROW(2, do_m2,  (RB), w0, w1, sw0, sw1, f2, g2); \
        NC_I8_KS2_ROW(3, do_m3,  (RB), w0, w1, sw0, sw1, f3, g3); \
    } \
    { \
        const int8 w2 = as_int8(intel_sub_group_block_read8(&W_i8[wbuf][soff + 256])); \
        const int8 w3 = as_int8(intel_sub_group_block_read8(&W_i8[wbuf][soff + 384])); \
        const float sw2 = S_w[wbuf][swo + 32], sw3 = S_w[wbuf][swo + 48]; \
        NC_I8_KS2_ROW(0, true,   (RB), w2, w3, sw2, sw3, h0, j0); \
        NC_I8_KS2_ROW(1, do_m1,  (RB), w2, w3, sw2, sw3, h1, j1); \
        NC_I8_KS2_ROW(2, do_m2,  (RB), w2, w3, sw2, sw3, h2, j2); \
        NC_I8_KS2_ROW(3, do_m3,  (RB), w2, w3, sw2, sw3, h3, j3); \
    } \
}

#define NC_MOE_XMX_I8_64X128_BODY(A_I8_BASE, A_SC, SC_STRIDE, W_U8, W_SC, N_OUT, K_IN) \
    const int tid = (int)get_local_id(0); \
    const int sg = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int sg_m = sg >> 1; \
    const int sg_n = sg & 1; \
    const int m_base = sg_m * 32; \
    const int n0_base = wg_n0 + sg_n * 64; \
    const int col0 = n0_base + lane; \
    const int col1 = col0 + 16; \
    const int col2 = col0 + 32; \
    const int col3 = col0 + 48; \
    const int K2 = (K_IN) >> 1; \
    const int K32 = (K_IN) >> 5; \
    global const uchar* w_base = (W_U8) + (size_t)slot * (size_t)(N_OUT) * (size_t)K2; \
    global const uchar* s_base = (W_SC) + (size_t)slot * (size_t)(N_OUT) * (size_t)K32; \
    local uint  W_i8[2][2 * 1028] __attribute__((aligned(64))); \
    local float S_w[2][2 * 128]   __attribute__((aligned(64))); \
    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0; \
    float8 g0 = (float8)(0.0f), g1 = g0, g2 = g0, g3 = g0; \
    float8 h0 = (float8)(0.0f), h1 = h0, h2 = h0, h3 = h0; \
    float8 j0 = (float8)(0.0f), j1 = j0, j2 = j0, j3 = j0; \
    const int w_row = tid >> 1; \
    const int w_q = tid & 1; \
    const int n_a = min(wg_n0 + w_row, (N_OUT) - 1); \
    const int n_b = min(wg_n0 + w_row + 64, (N_OUT) - 1); \
    const int np_a = w_row >> 4; \
    const int nl = w_row & 15; \
    global const uchar* wrow_a = w_base + (size_t)n_a * (size_t)K2; \
    global const uchar* srow_a = s_base + (size_t)n_a * (size_t)K32; \
    global const uchar* wrow_b = w_base + (size_t)n_b * (size_t)K2; \
    global const uchar* srow_b = s_base + (size_t)n_b * (size_t)K32; \
    const int slm_a = w_q * 1028 + np_a * 128 + nl; \
    const int slm_b = slm_a + 4 * 128; \
    const int sc_a = w_q * 128 + w_row; \
    const int sc_b = sc_a + 64; \
    { \
        const uint4 qa = *(global const uint4*)(wrow_a + (size_t)(w_q << 4)); \
        const uint4 qb = *(global const uint4*)(wrow_b + (size_t)(w_q << 4)); \
        S_w[0][sc_a] = nc_e8m0_to_f((uint)srow_a[w_q]) * 0.5f; \
        S_w[0][sc_b] = nc_e8m0_to_f((uint)srow_b[w_q]) * 0.5f; \
        local uint* da = &W_i8[0][slm_a]; \
        { const uint2 u = nc_e2m1_u32_to_i8x8(qa.x); da[0*16] = u.x; da[1*16] = u.y; } \
        { const uint2 u = nc_e2m1_u32_to_i8x8(qa.y); da[2*16] = u.x; da[3*16] = u.y; } \
        { const uint2 u = nc_e2m1_u32_to_i8x8(qa.z); da[4*16] = u.x; da[5*16] = u.y; } \
        { const uint2 u = nc_e2m1_u32_to_i8x8(qa.w); da[6*16] = u.x; da[7*16] = u.y; } \
        local uint* db = &W_i8[0][slm_b]; \
        { const uint2 u = nc_e2m1_u32_to_i8x8(qb.x); db[0*16] = u.x; db[1*16] = u.y; } \
        { const uint2 u = nc_e2m1_u32_to_i8x8(qb.y); db[2*16] = u.x; db[3*16] = u.y; } \
        { const uint2 u = nc_e2m1_u32_to_i8x8(qb.z); db[4*16] = u.x; db[5*16] = u.y; } \
        { const uint2 u = nc_e2m1_u32_to_i8x8(qb.w); db[6*16] = u.x; db[7*16] = u.y; } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    const bool do_m1 = (m_base + 8 < np); \
    const bool do_m2 = (m_base + 16 < np); \
    const bool do_m3 = (m_base + 24 < np); \
    int wbuf = 0; \
    for (int kb = 0; kb < K32; kb += 2) { \
        const int nbuf = wbuf ^ 1; \
        const bool has_nxt = (kb + 2 < K32); \
        if (has_nxt) { \
            const int kn = kb + 2 + w_q; \
            const uint4 nqa = *(global const uint4*)(wrow_a + (size_t)(kn << 4)); \
            const uint4 nqb = *(global const uint4*)(wrow_b + (size_t)(kn << 4)); \
            S_w[nbuf][sc_a] = nc_e8m0_to_f((uint)srow_a[kn]) * 0.5f; \
            S_w[nbuf][sc_b] = nc_e8m0_to_f((uint)srow_b[kn]) * 0.5f; \
            local uint* da = &W_i8[nbuf][slm_a]; \
            { const uint2 u = nc_e2m1_u32_to_i8x8(nqa.x); da[0*16] = u.x; da[1*16] = u.y; } \
            { const uint2 u = nc_e2m1_u32_to_i8x8(nqa.y); da[2*16] = u.x; da[3*16] = u.y; } \
            { const uint2 u = nc_e2m1_u32_to_i8x8(nqa.z); da[4*16] = u.x; da[5*16] = u.y; } \
            { const uint2 u = nc_e2m1_u32_to_i8x8(nqa.w); da[6*16] = u.x; da[7*16] = u.y; } \
            local uint* db = &W_i8[nbuf][slm_b]; \
            { const uint2 u = nc_e2m1_u32_to_i8x8(nqb.x); db[0*16] = u.x; db[1*16] = u.y; } \
            { const uint2 u = nc_e2m1_u32_to_i8x8(nqb.y); db[2*16] = u.x; db[3*16] = u.y; } \
            { const uint2 u = nc_e2m1_u32_to_i8x8(nqb.z); db[4*16] = u.x; db[5*16] = u.y; } \
            { const uint2 u = nc_e2m1_u32_to_i8x8(nqb.w); db[6*16] = u.x; db[7*16] = u.y; } \
        } \
        if (m_base < np) { \
            const nc_ushort64 xb = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
                (long)(A_I8_BASE), (K_IN) - 1, np - 1, (K_IN) - 1, (int2)(kb * 16, m_base)); \
            NC_MOE_I8_KS2_STEP(0, 0, A_SC, SC_STRIDE) \
            NC_MOE_I8_KS2_STEP(1, 4, A_SC, SC_STRIDE) \
        } \
        if (has_nxt) { \
            barrier(CLK_LOCAL_MEM_FENCE); \
            wbuf = nbuf; \
        } \
    }

// INT8 W8A8 Grouped MXFP4 MoE W1 + Clamped ReLU2 + Fused Per-32 INT8 Re-Quantization for W2!
// Grid: (ceil(N_inter / 128), n_tiles or max_tiles, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w1_grouped_i8(
    global const char*  restrict u_i8,      // [P, K_lat] int8
    global const float* restrict u_sc,      // [K_lat/32, sc_stride] FP32
    global const int*   restrict tiles,     // [n_tiles, 3]
    global const int*   restrict meta,      // meta[1] = n_tiles when use_meta!=0
    global const uchar* restrict w1_u8,
    global const uchar* restrict w1_sc_u8,
    global char*        restrict h_i8,      // [P, N_inter] int8
    global float*       restrict h_sc,      // [N_inter/32, sc_stride] FP32
    const int N_inter, const int K_lat, const int sc_stride,
    const float clamp_scale, const float inv_clamp_scale, const int use_meta
) {
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N_inter) return;
    const int t = (int)get_group_id(1);
    if (use_meta && t >= meta[1]) return;
    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    global const char* a_base = u_i8 + (size_t)p0 * (size_t)K_lat;

    NC_MOE_XMX_I8_64X128_BODY(a_base, u_sc, sc_stride, w1_u8, w1_sc_u8, N_inter, K_lat)

    if (m_base < np) {
        const int g0_idx = (n0_base >> 5);
        const int g1_idx = g0_idx + 1;
        #define NC_W1I8_ST_PAIR(R0, V0, V1, C0, C1, GIDX) { \
            const int r0 = (R0); \
            if (r0 < np) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    if (r0 + r < np) { \
                        const size_t row = (size_t)(p0 + r0 + r); \
                        const float a0 = nc_bf2f(nc_clamped_relu2_fast((V0)[r], clamp_scale, inv_clamp_scale)); \
                        const float a1 = nc_bf2f(nc_clamped_relu2_fast((V1)[r], clamp_scale, inv_clamp_scale)); \
                        const float mx = sub_group_reduce_max(fmax(a0, a1)); \
                        const float sc = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f; \
                        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f; \
                        global char* hrow = h_i8 + row * (size_t)N_inter; \
                        if ((C0) < N_inter) hrow[(C0)] = (char)(int)rint(a0 * inv); \
                        if ((C1) < N_inter) hrow[(C1)] = (char)(int)rint(a1 * inv); \
                        if (lane == 0 && ((GIDX) << 5) < N_inter) h_sc[(size_t)(GIDX) * (size_t)sc_stride + row] = sc; \
                    } \
                } \
            } \
        }
        NC_W1I8_ST_PAIR(m_base,      f0, g0, col0, col1, g0_idx);
        NC_W1I8_ST_PAIR(m_base,      h0, j0, col2, col3, g1_idx);
        NC_W1I8_ST_PAIR(m_base + 8,  f1, g1, col0, col1, g0_idx);
        NC_W1I8_ST_PAIR(m_base + 8,  h1, j1, col2, col3, g1_idx);
        NC_W1I8_ST_PAIR(m_base + 16, f2, g2, col0, col1, g0_idx);
        NC_W1I8_ST_PAIR(m_base + 16, h2, j2, col2, col3, g1_idx);
        NC_W1I8_ST_PAIR(m_base + 24, f3, g3, col0, col1, g0_idx);
        NC_W1I8_ST_PAIR(m_base + 24, h3, j3, col2, col3, g1_idx);
        #undef NC_W1I8_ST_PAIR
    }
}

// INT8 W8A8 Grouped MXFP4 MoE W2 -> BF16 y_out (resident Nano 95B & standard 3-tier prefill!).
// Grid: (ceil(N_lat / 128), n_tiles or max_tiles, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w2_grouped_i8(
    global const char*  restrict h_i8,      // [P, K_inter] int8
    global const float* restrict h_sc,      // [K_inter/32, sc_stride] FP32
    global const int*   restrict tiles,
    global const int*   restrict pair_mk,
    global const int*   restrict meta,      // meta[1] = n_tiles when use_meta!=0
    global const uchar* restrict w2_u8,
    global const uchar* restrict w2_sc_u8,
    global ushort*      restrict y_out,     // [M * top_k, N_lat] BF16
    const int N_lat, const int K_inter, const int sc_stride, const int use_meta
) {
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N_lat) return;
    const int t = (int)get_group_id(1);
    if (use_meta && t >= meta[1]) return;
    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    global const char* a_base = h_i8 + (size_t)p0 * (size_t)K_inter;

    NC_MOE_XMX_I8_64X128_BODY(a_base, h_sc, sc_stride, w2_u8, w2_sc_u8, N_lat, K_inter)

    if (m_base < np) {
        const bool ok0 = (col0 < N_lat), ok1 = (col1 < N_lat), ok2 = (col2 < N_lat), ok3 = (col3 < N_lat);
        #define NC_W2I8_ST_Q(R0, V0, V1, V2, V3) { \
            const int r0 = (R0); \
            if (r0 < np) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    if (r0 + r < np) { \
                        const size_t row_off = (size_t)pair_mk[p0 + r0 + r] * (size_t)N_lat; \
                        if (ok0) y_out[row_off + (size_t)col0] = nc_f2bf((V0)[r]); \
                        if (ok1) y_out[row_off + (size_t)col1] = nc_f2bf((V1)[r]); \
                        if (ok2) y_out[row_off + (size_t)col2] = nc_f2bf((V2)[r]); \
                        if (ok3) y_out[row_off + (size_t)col3] = nc_f2bf((V3)[r]); \
                    } \
                } \
            } \
        }
        NC_W2I8_ST_Q(m_base,      f0, g0, h0, j0);
        NC_W2I8_ST_Q(m_base + 8,  f1, g1, h1, j1);
        NC_W2I8_ST_Q(m_base + 16, f2, g2, h2, j2);
        NC_W2I8_ST_Q(m_base + 24, f3, g3, h3, j3);
        #undef NC_W2I8_ST_Q
    }
}

// INT8 W8A8 Grouped MXFP4 MoE W2 -> Direct Hardware FP32 Atomic Accumulate (Flash 422B 1-sweep wide prefill!).
// Grid: (ceil(N_lat / 128), n_tiles, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w2_grouped_i8_accum_f32(
    global const char*  restrict h_i8,
    global const float* restrict h_sc,
    global const int*   restrict tiles,
    global const int*   restrict pair_tok,
    global const int*   restrict pair_mk,
    global const float* restrict topk_w,
    global const uchar* restrict w2_u8,
    global const uchar* restrict w2_sc_u8,
    global float*       restrict lat_f32,
    const int N_lat, const int K_inter, const int sc_stride
) {
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N_lat) return;
    const int t = (int)get_group_id(1);
    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    global const char* a_base = h_i8 + (size_t)p0 * (size_t)K_inter;

    NC_MOE_XMX_I8_64X128_BODY(a_base, h_sc, sc_stride, w2_u8, w2_sc_u8, N_lat, K_inter)

    if (m_base < np) {
        const bool ok0 = (col0 < N_lat), ok1 = (col1 < N_lat), ok2 = (col2 < N_lat), ok3 = (col3 < N_lat);
        #define NC_W2IA_ST_Q(R0, V0, V1, V2, V3) { \
            const int r0 = (R0); \
            if (r0 < np) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    if (r0 + r < np) { \
                        const int p = p0 + r0 + r; \
                        const float w = topk_w[pair_mk[p]]; \
                        const size_t row_off = (size_t)pair_tok[p] * (size_t)N_lat; \
                        if (ok0) nc_atomic_add_f32(&lat_f32[row_off + (size_t)col0], w * nc_bfr((V0)[r])); \
                        if (ok1) nc_atomic_add_f32(&lat_f32[row_off + (size_t)col1], w * nc_bfr((V1)[r])); \
                        if (ok2) nc_atomic_add_f32(&lat_f32[row_off + (size_t)col2], w * nc_bfr((V2)[r])); \
                        if (ok3) nc_atomic_add_f32(&lat_f32[row_off + (size_t)col3], w * nc_bfr((V3)[r])); \
                    } \
                } \
            } \
        }
        NC_W2IA_ST_Q(m_base,      f0, g0, h0, j0);
        NC_W2IA_ST_Q(m_base + 8,  f1, g1, h1, j1);
        NC_W2IA_ST_Q(m_base + 16, f2, g2, h2, j2);
        NC_W2IA_ST_Q(m_base + 24, f3, g3, h3, j3);
        #undef NC_W2IA_ST_Q
    }
}
#undef NC_MOE_XMX_I8_64X128_BODY
#undef NC_MOE_I8_KS2_STEP
#undef NC_I8_KS2_ROW

// ============================================================================================================
// 367-TOPS Dense FP8 -> INT8 (g128) XMX Prefill GEMM (2x hardware TOPS vs BF16, 1/2 scratch bandwidth!)
// * 100% row-invariant & TP2-invariant (K_grp = 128 divides all NemoChonk K on 1x and 2x --tp 2).
// * 4 INT8 DPAS (K=128) accumulated in int32 per single float8 rescale -> 100% XMX-bound, 0 B spill!
// ============================================================================================================
inline uint nc_u32_max_u7(uint v) {
    uint m = max(v & 0x7Fu, (v >> 8) & 0x7Fu);
    m = max(m, (v >> 16) & 0x7Fu);
    return max(m, (v >> 24) & 0x7Fu);
}

inline uint2 nc_fp8_u32x2_to_i8x8(uint w0, uint w1, float mul) {
    const float8 f = nc_e4m3_u32x2_to_f8(w0, w1) * mul;
    const int8 q = clamp(convert_int8_rte(f), (int8)(-127), (int8)(127));
    const uint u0 = ((uint)(uchar)(char)q.s0)
                  | (((uint)(uchar)(char)q.s1) << 8)
                  | (((uint)(uchar)(char)q.s2) << 16)
                  | (((uint)(uchar)(char)q.s3) << 24);
    const uint u1 = ((uint)(uchar)(char)q.s4)
                  | (((uint)(uchar)(char)q.s5) << 8)
                  | (((uint)(uchar)(char)q.s6) << 16)
                  | (((uint)(uchar)(char)q.s7) << 24);
    return (uint2)(u0, u1);
}

// Quantize BF16 activations A[M, a_stride] -> contiguous INT8 A_i8[M, K] + column-major A_sc[K/128, M].
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_act_bf16_to_i8_g128(
    global const ushort* restrict A,     // [M, a_stride] BF16
    global char*         restrict A_i8,  // [M, K] int8
    global float*        restrict A_sc,  // [K/128, M] FP32
    const int M, const int K, const int a_stride
) {
    const int row = (int)get_group_id(0);
    if (row >= M) return;
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int k128_tot = K >> 7;
    global const ushort* arow = A + (size_t)row * (size_t)a_stride;
    global char* drow = A_i8 + (size_t)row * (size_t)K;
    for (int k128 = sg; k128 < k128_tot; k128 += 16) {
        const int k0 = k128 << 7;
        const ushort8 xraw = intel_sub_group_block_read_us8(arow + k0);
        float v[8];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = nc_bf2f(xraw[j]);
            mx = fmax(mx, fabs(v[j]));
        }
        mx = sub_group_reduce_max(mx);
        const float sc = mx * (1.0f / 127.0f);
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        uchar8 qv;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            qv[j] = (uchar)(char)clamp((int)rint(v[j] * inv), -127, 127);
        }
        intel_sub_group_block_write_uc8((global uchar*)(drow + k0), qv);
        if (lane == 0) A_sc[(size_t)k128 * (size_t)M + (size_t)row] = sc;
    }
}

// 0-SLM 0-Barrier FP8 E4M3 (1x32 UE8M0) -> INT8 VNNI Wt_vnni_i8[N/16, K/32, 128] uint + Wt_sc[N/16, K/128, 16] float.
// Grid: (ceil(N / 64), K / 128, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_dequant_i8_g128_t(
    global const uchar* restrict W,           // [N, K] E4M3FN
    global const uchar* restrict W_sc,        // [N, K/32] UE8M0
    global uint*        restrict Wt_vnni_i8,  // [ceil(N/16), K/32, 128] uint
    global float*       restrict Wt_sc,       // [ceil(N/16), K/128, 16] float
    const int N, const int K
) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nt = (int)get_group_id(0) * 4 + sg;
    if (nt * 16 >= N) return;
    const int k128 = (int)get_group_id(1);
    const int n = nt * 16 + lane;
    const int K32 = K >> 5;
    const int k128_tot = K >> 7;
    global uint* dst = Wt_vnni_i8 + ((size_t)nt * (size_t)K32 + (size_t)(k128 * 4)) * 128ULL;
    global float* dst_sc = Wt_sc + ((size_t)nt * (size_t)k128_tot + (size_t)k128) * 16ULL;

    if (n >= N) {
        dst_sc[lane] = 0.0f;
        const uint8 z = (uint8)(0u);
        intel_sub_group_block_write8(dst +   0, z);
        intel_sub_group_block_write8(dst + 128, z);
        intel_sub_group_block_write8(dst + 256, z);
        intel_sub_group_block_write8(dst + 384, z);
        return;
    }

    global const uint4* wp = (global const uint4*)(W + (size_t)n * (size_t)K + (size_t)(k128 << 7));
    global const uchar* sp = W_sc + (size_t)n * (size_t)K32 + (size_t)(k128 << 2);
    float mx = 0.0f;
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const uint4 q0 = wp[sub * 2 + 0];
        const uint4 q1 = wp[sub * 2 + 1];
        uint m7 = max(max(nc_u32_max_u7(q0.x), nc_u32_max_u7(q0.y)),
                      max(nc_u32_max_u7(q0.z), nc_u32_max_u7(q0.w)));
        m7 = max(m7, max(max(nc_u32_max_u7(q1.x), nc_u32_max_u7(q1.y)),
                         max(nc_u32_max_u7(q1.z), nc_u32_max_u7(q1.w))));
        const float sc256 = nc_e8m0_to_f((uint)sp[sub]) * 256.0f;
        mx = fmax(mx, nc_e4m3_raw(min(m7, 0x7Eu)) * sc256);
    }
    const float sw = mx * (1.0f / 127.0f);
    const float inv_w = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    dst_sc[lane] = sw;

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const uint4 q0 = wp[sub * 2 + 0];
        const uint4 q1 = wp[sub * 2 + 1];
        const float mul = nc_e8m0_to_f((uint)sp[sub]) * 256.0f * inv_w;
        const uint2 p0 = nc_fp8_u32x2_to_i8x8(q0.x, q0.y, mul);
        const uint2 p1 = nc_fp8_u32x2_to_i8x8(q0.z, q0.w, mul);
        const uint2 p2 = nc_fp8_u32x2_to_i8x8(q1.x, q1.y, mul);
        const uint2 p3 = nc_fp8_u32x2_to_i8x8(q1.z, q1.w, mul);
        const uint8 vi = (uint8)(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
        intel_sub_group_block_write8(dst + (size_t)sub * 128ULL, vi);
    }
}

// 256M x 128N (32 SGs = 512 threads, 32M x 32N/SG) 367-TOPS INT8 g128 VNNI XMX GEMM!
// Grid: (ceil(N/128), ceil(M/256), 1), Local: (512, 1, 1)
__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_i8_xmx_gemm_nt_g128(
    global const char*   restrict A_i8,       // [M, K] int8
    global const float*  restrict A_sc,       // [K/128, M] float
    global const uint*   restrict Wt_vnni_i8, // [N/16, K/32, 128] uint
    global const float*  restrict Wt_sc,      // [N/16, K/128, 16] float
    global ushort*       restrict C,          // [M, c_stride] BF16
    const int M, const int N, const int K, const int c_stride, const int c_col_off
) {
    const int lane = (int)get_sub_group_local_id();
    const int sg = (int)get_sub_group_id(); // 0..31 = 8M x 4N
    int gx = (int)get_group_id(0), gy = (int)get_group_id(1);
    const int nx = (int)get_num_groups(0), ny = (int)get_num_groups(1);
    {
        const int flat = gy * nx + gx;
        const int blk = flat / (8 * ny);
        const int rem = flat % (8 * ny);
        const int x0 = blk * 8;
        const int pw = min(8, nx - x0);
        gy = rem / pw;
        gx = x0 + (rem % pw);
    }
    const int sgm = sg >> 2;
    const int sgn = sg & 3;
    const int m0 = gy * 256 + sgm * 32;
    const int nt0 = gx * 8 + sgn * 2;
    const int n0 = nt0 * 16;
    if (m0 >= M || n0 >= N) return;
    const int nt_tot = N >> 4;
    const bool has_n1 = (nt0 + 1 < nt_tot);
    const int k32_tot = K >> 5;
    const int k128_tot = K >> 7;
    const size_t w_stride = (size_t)k32_tot * 128ULL;
    const size_t sc_stride = (size_t)k128_tot * 16ULL;
    global const uint* wt0 = Wt_vnni_i8 + (size_t)nt0 * w_stride;
    global const uint* wt1 = has_n1 ? (wt0 + w_stride) : wt0;
    global const float* wsc0 = Wt_sc + (size_t)nt0 * sc_stride + (size_t)lane;
    global const float* wsc1 = has_n1 ? (wsc0 + sc_stride) : wsc0;

    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0;
    float8 g0 = (float8)(0.0f), g1 = g0, g2 = g0, g3 = g0;

    __attribute__((opencl_unroll_hint(1)))
    for (int k128 = 0; k128 < k128_tot; ++k128) {
        if (k128 + 2 < k128_tot) {
            const int kp = k128 + 2;
            if (sgn == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(kp * 64,      m0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(kp * 64 + 32, m0));
            }
            if (sgm == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, k32_tot * 8, 64, (int2)(0, kp * 32));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, k32_tot * 8, 64, (int2)(0, kp * 32 + 16));
                if (has_n1) {
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, k32_tot * 8, 64, (int2)(0, kp * 32));
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, k32_tot * 8, 64, (int2)(0, kp * 32 + 16));
                }
            }
        }
        int8 df0 = (int8)(0), df1 = (int8)(0), df2 = (int8)(0), df3 = (int8)(0);
        int8 dg0 = (int8)(0), dg1 = (int8)(0), dg2 = (int8)(0), dg3 = (int8)(0);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const nc_ushort64 xb = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A_i8, K - 1, M - 1, K - 1, (int2)((k128 * 2 + ks) * 32, m0));
            {
                const size_t koff = (size_t)(k128 * 4 + ks * 2) * 128ULL;
                const int8 b0 = as_int8(intel_sub_group_block_read8(wt0 + koff));
                const int8 b1 = as_int8(intel_sub_group_block_read8(wt1 + koff));
                df0 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 0), b0, df0);
                dg0 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 0), b1, dg0);
                df1 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 1), b0, df1);
                dg1 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 1), b1, dg1);
                df2 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 2), b0, df2);
                dg2 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 2), b1, dg2);
                df3 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 3), b0, df3);
                dg3 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 3), b1, dg3);
            }
            {
                const size_t koff = (size_t)(k128 * 4 + ks * 2 + 1) * 128ULL;
                const int8 b0 = as_int8(intel_sub_group_block_read8(wt0 + koff));
                const int8 b1 = as_int8(intel_sub_group_block_read8(wt1 + koff));
                df0 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 4), b0, df0);
                dg0 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 4), b1, dg0);
                df1 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 5), b0, df1);
                dg1 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 5), b1, dg1);
                df2 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 6), b0, df2);
                dg2 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 6), b1, dg2);
                df3 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 7), b0, df3);
                dg3 = intel_sub_group_i8_i8_matrix_mad_k32(NC_I8_AROW(xb, 7), b1, dg3);
            }
        }
        const float sw0 = wsc0[(size_t)k128 * 16ULL];
        const float sw1 = wsc1[(size_t)k128 * 16ULL];
        global const float* asp = A_sc + (size_t)k128 * (size_t)M + (size_t)m0;
        {
            const float8 sa = nc_load_f8_bounded(asp + 0, M - m0);
            f0 = fma(convert_float8(df0) * sw0, sa, f0);
            g0 = fma(convert_float8(dg0) * sw1, sa, g0);
        }
        if (m0 + 8 < M) {
            const float8 sa = nc_load_f8_bounded(asp + 8, M - (m0 + 8));
            f1 = fma(convert_float8(df1) * sw0, sa, f1);
            g1 = fma(convert_float8(dg1) * sw1, sa, g1);
        }
        if (m0 + 16 < M) {
            const float8 sa = nc_load_f8_bounded(asp + 16, M - (m0 + 16));
            f2 = fma(convert_float8(df2) * sw0, sa, f2);
            g2 = fma(convert_float8(dg2) * sw1, sa, g2);
        }
        if (m0 + 24 < M) {
            const float8 sa = nc_load_f8_bounded(asp + 24, M - (m0 + 24));
            f3 = fma(convert_float8(df3) * sw0, sa, f3);
            g3 = fma(convert_float8(dg3) * sw1, sa, g3);
        }
    }

    const int c_pitch = c_stride * 2;
    const bool aligned_pitch = ((c_pitch & 15) == 0);
    #define NC_I8_NT256_ST_COL(HAS, NOFF, R0, V) { \
        if (HAS) { \
            const int ncol = n0 + (NOFF); \
            ushort outv[8]; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) outv[r] = intel_convert_bfloat16_as_ushort((V)[r]); \
            if (aligned_pitch && (ncol + 16 <= N) && ((R0) + 8 <= M)) { \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C, c_pitch, M, c_pitch, (int2)(c_col_off + ncol, (R0)), outv); \
            } else if (ncol + lane < N) { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    const int row = (R0) + r; \
                    if (row < M) C[(size_t)row * (size_t)c_stride + (size_t)(c_col_off + ncol + lane)] = outv[r]; \
                } \
            } \
        } \
    }
    #define NC_I8_NT256_ST(QI, V0, V1) { \
        const int r0 = m0 + (QI) * 8; \
        if (r0 < M) { \
            NC_I8_NT256_ST_COL(true,    0, r0, V0); \
            NC_I8_NT256_ST_COL(has_n1, 16, r0, V1); \
        } \
    }
    NC_I8_NT256_ST(0, f0, g0);
    NC_I8_NT256_ST(1, f1, g1);
    NC_I8_NT256_ST(2, f2, g2);
    NC_I8_NT256_ST(3, f3, g3);
    #undef NC_I8_NT256_ST
    #undef NC_I8_NT256_ST_COL
}
#undef NC_I8_AROW

// Convert accumulated FP32 latent [M, N_lat] -> BF16 rounded + RMSNorm -> BF16 [M, N_lat] (for direct-accum wide prefill).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_lat_f32_to_rmsnorm_bf16(
    global const float*  restrict lat_f32,
    global const ushort* restrict norm_w,
    global ushort*       restrict out_bf16,
    const int N_lat, const float eps
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    float sum2 = 0.0f;
    for (int d = tid; d < N_lat; d += 256) {
        float ab = nc_bfr(lat_f32[(long)m * N_lat + d]);
        out_bf16[(long)m * N_lat + d] = nc_f2bf(ab);
        sum2 += ab * ab;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)N_lat + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];
    for (int d = tid; d < N_lat; d += 256) {
        float v = nc_bf2f(out_bf16[(long)m * N_lat + d]);
        out_bf16[(long)m * N_lat + d] = nc_f2bf(v * inv * nc_bf2f(norm_w[d]));
    }
}
#endif

// Weighted reduce over top_k routed latent outputs -> FP32 [M, N_lat] (for optional EP-2 all-reduce),
// or fused reduce + latent RMSNorm -> BF16 [M, N_lat] when do_norm != 0 (EP-1 fast path!).
// Vectorized ushort4 -> float4 with pre-filtered SLM owned_mk/owned_w (0 modulo & 4x coalesced bursts!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_moe_latent_reduce_rmsnorm_bf16(
    global const ushort* restrict y_k,      // [M * top_k, N_lat] BF16
    global const float*  restrict topk_w,   // [M, top_k]
    global const int*    restrict topk_ids, // [M, top_k]
    global const ushort* restrict norm_w,   // [N_lat] BF16
    global float*        restrict out_f32,  // [M, N_lat] FP32 (written when do_norm==0)
    global ushort*       restrict out_bf16, // [M, N_lat] BF16 (written when do_norm!=0)
    const int top_k, const int N_lat, const float eps,
    const int ep_rank, const int ep_size, const int do_norm
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    local int owned_mk[32];
    local float owned_w[32];
    local int n_own_slm;

    if (tid == 0) {
        int cnt = 0;
        const long base_mk = (long)m * top_k;
        for (int k = 0; k < top_k && cnt < 32; ++k) {
            const int e = topk_ids[base_mk + k];
            if (e >= 0 && (e % ep_size) == ep_rank) {
                owned_mk[cnt] = (int)(base_mk + k);
                owned_w[cnt] = topk_w[base_mk + k];
                ++cnt;
            }
        }
        n_own_slm = cnt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int n_own = n_own_slm;
    const int nv = N_lat >> 2;
    global const ushort4* yv = (global const ushort4*)y_k;

    if (!do_norm) {
        global float4* ov = (global float4*)(out_f32 + (long)m * N_lat);
        for (int v = tid; v < nv; v += 256) {
            float4 acc = (float4)(0.0f);
            for (int i = 0; i < n_own; ++i) {
                const float w = owned_w[i];
                const ushort4 y4 = yv[(long)owned_mk[i] * nv + v];
                acc.s0 += w * nc_bf2f(y4.s0);
                acc.s1 += w * nc_bf2f(y4.s1);
                acc.s2 += w * nc_bf2f(y4.s2);
                acc.s3 += w * nc_bf2f(y4.s3);
            }
            ov[v] = acc;
        }
        return;
    }

    global ushort4* obv = (global ushort4*)(out_bf16 + (long)m * N_lat);
    global const ushort4* nwv = (global const ushort4*)norm_w;
    float4 xbuf[2];
    float sum2 = 0.0f;
    int bi = 0;
    for (int v = tid; v < nv; v += 256, ++bi) {
        float4 acc = (float4)(0.0f);
        for (int i = 0; i < n_own; ++i) {
            const float w = owned_w[i];
            const ushort4 y4 = yv[(long)owned_mk[i] * nv + v];
            acc.s0 += w * nc_bf2f(y4.s0);
            acc.s1 += w * nc_bf2f(y4.s1);
            acc.s2 += w * nc_bf2f(y4.s2);
            acc.s3 += w * nc_bf2f(y4.s3);
        }
        const float4 ab = (float4)(nc_bfr(acc.s0), nc_bfr(acc.s1), nc_bfr(acc.s2), nc_bfr(acc.s3));
        if (bi < 2) xbuf[bi] = ab;
        else obv[v] = (ushort4)(nc_f2bf(ab.s0), nc_f2bf(ab.s1), nc_f2bf(ab.s2), nc_f2bf(ab.s3));
        sum2 += ab.s0 * ab.s0 + ab.s1 * ab.s1 + ab.s2 * ab.s2 + ab.s3 * ab.s3;
    }

    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)N_lat + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    bi = 0;
    for (int v = tid; v < nv; v += 256, ++bi) {
        const ushort4 nw = nwv[v];
        float4 ab;
        if (bi < 2) ab = xbuf[bi];
        else {
            const ushort4 d4 = obv[v];
            ab = (float4)(nc_bf2f(d4.s0), nc_bf2f(d4.s1), nc_bf2f(d4.s2), nc_bf2f(d4.s3));
        }
        obv[v] = (ushort4)(
            nc_f2bf(ab.s0 * inv * nc_bf2f(nw.s0)),
            nc_f2bf(ab.s1 * inv * nc_bf2f(nw.s1)),
            nc_f2bf(ab.s2 * inv * nc_bf2f(nw.s2)),
            nc_f2bf(ab.s3 * inv * nc_bf2f(nw.s3)));
    }
}

// EP-2 latent add + RMSNorm: sums local_f32 + peer_f32, applies latent RMSNorm -> BF16 [M, N_lat].
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_ep2_latent_sum_rmsnorm_bf16(
    global const float*  restrict local_f32,
    global const float*  restrict peer_f32,
    global const ushort* restrict norm_w,
    global ushort*       restrict out_bf16,
    const int N_lat, const float eps
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    float sum2 = 0.0f;
    for (int d = tid; d < N_lat; d += 256) {
        float ab = nc_bfr(local_f32[(long)m * N_lat + d] + peer_f32[(long)m * N_lat + d]);
        out_bf16[(long)m * N_lat + d] = nc_f2bf(ab);
        sum2 += ab * ab;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)N_lat + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int d = tid; d < N_lat; d += 256) {
        float v = nc_bf2f(out_bf16[(long)m * N_lat + d]);
        out_bf16[(long)m * N_lat + d] = nc_f2bf(v * inv * nc_bf2f(norm_w[d]));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 5. DSA Sparse MQA (head_dim=256, n_kv_heads=1, NoPE) + 528B FP8 KV Cache + FP8 Lightning Indexer
// ------------------------------------------------------------------------------------------------------------

// Every KV array (FP8 / BF16 KV rows, indexer keys, key scales) is addressed in blocks of 128 rows: row `pos` lives at
// (pos >> 7) * blk + (pos & 127) * row bytes. An array of its own ([max_seq, row]) passes blk = 128 * row, which is
// pos * row; the slots' KV memory groups every array of a slot in one range (blk = the bytes of all its arrays per
// 128 tokens), so that the range rounds to whole pages once. Only the address changes; no value does.
#define NC_KV_BLK_SHIFT 7
inline long nc_kv_off(const int pos, const uint blk, const uint row) {
    return (long)((ulong)(uint)(pos >> NC_KV_BLK_SHIFT) * (ulong)blk +
                  (ulong)((uint)(pos & ((1 << NC_KV_BLK_SHIFT) - 1)) * row));
}

// Store M tokens of K[M,256] and V[M,256] into 528-byte FP8 rows:
//   [K_fp8(256B) | V_fp8(256B) | 4 x FP32 pow2_ceil scales (1 per 128 elems)]
// Grid: (M, 4, 1), Local: (128, 1, 1)  [group_id(1) = 0:K0, 1:K1, 2:V0, 3:V1]
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_kv_store_fp8(
    global const ushort* restrict k_bf16,    // [M, k_stride] (K at col k_off)
    global const ushort* restrict v_bf16,    // [M, v_stride] (V at col v_off)
    global uchar*        restrict kv_cache,  // [max_seq, 528]
    const int start_pos, const int k_stride, const int k_off, const int v_stride, const int v_off,
    global const int*    restrict pos_ptr,
    const uint kv_blk                        // bytes per 128-row block (128 * 528 for an array of its own)
) {
    const int sp = (pos_ptr[0] >= 0) ? pos_ptr[0] : start_pos;
    const int m = (int)get_group_id(0);
    const int grp = (int)get_group_id(1); // 0..3
    const int tid = (int)get_local_id(0); // 0..127
    const int is_v = grp >> 1;
    const int half_idx = grp & 1;

    global const ushort* src = is_v ? (v_bf16 + (long)m * v_stride + v_off + half_idx * 128)
                                    : (k_bf16 + (long)m * k_stride + k_off + half_idx * 128);
    float x = nc_bf2f(src[tid]);
    float ax = fabs(x);
    local float sg_max[8];
    float sm = sub_group_reduce_max(ax);
    if (get_sub_group_local_id() == 0) sg_max[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmax(amax, sg_max[i]);
    float scale = nc_pow2_ceil(amax * (1.0f / 448.0f));
    float inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    global uchar* row = kv_cache + nc_kv_off(sp + m, kv_blk, 528u);
    row[grp * 128 + tid] = nc_f_to_e4m3(x * inv);
    if (tid == 0) {
        global float* scales = (global float*)(row + 512);
        scales[grp] = scale;
    }
}

// Multi-slot (continuous batching) FP8 KV store: row m writes session row_slot[m]'s cache at row_pos[m].
// Same arithmetic as nc_dsa_kv_store_fp8 for one row. kv_tab[slot] -> [max_seq, 528]. row_slot[m] < 0 = padding.
// Grid: (M, 4, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_kv_store_fp8_slots(
    global const ushort* restrict k_bf16,    // [M, k_stride] (K at col k_off)
    global const ushort* restrict v_bf16,    // [M, v_stride] (V at col v_off)
    global const ulong*  restrict kv_tab,    // [n_slots] -> slot KV [max_seq, 528]
    global const int*    restrict row_slot,  // [M]
    global const int*    restrict row_pos,   // [M] absolute position of the row inside its session
    const int max_seq, const int k_stride, const int k_off, const int v_stride, const int v_off, const uint kv_blk
) {
    const int m = (int)get_group_id(0);
    const int grp = (int)get_group_id(1); // 0..3
    const int tid = (int)get_local_id(0); // 0..127
    const int slot = row_slot[m];
    const int pos = row_pos[m];
    if (slot < 0 || pos < 0 || pos >= max_seq) return;  // padding row / defence in depth (host validates positions)
    const int is_v = grp >> 1;
    const int half_idx = grp & 1;

    global const ushort* src = is_v ? (v_bf16 + (long)m * v_stride + v_off + half_idx * 128)
                                    : (k_bf16 + (long)m * k_stride + k_off + half_idx * 128);
    float x = nc_bf2f(src[tid]);
    float ax = fabs(x);
    local float sg_max[8];
    float sm = sub_group_reduce_max(ax);
    if (get_sub_group_local_id() == 0) sg_max[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmax(amax, sg_max[i]);
    float scale = nc_pow2_ceil(amax * (1.0f / 448.0f));
    float inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    global uchar* row = (global uchar*)kv_tab[max(slot, 0)] + nc_kv_off(pos, kv_blk, 528u);
    row[grp * 128 + tid] = nc_f_to_e4m3(x * inv);
    if (tid == 0) {
        global float* scales = (global float*)(row + 512);
        scales[grp] = scale;
    }
}

// Store M tokens of K[M,256] and V[M,256] into BF16 rows [max_seq, 512] (for MTP).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_kv_store_bf16(
    global const ushort* restrict k_bf16,
    global const ushort* restrict v_bf16,
    global ushort*       restrict kv_cache, // [max_seq, 512]
    const int start_pos, const int k_stride, const int k_off, const int v_stride, const int v_off,
    global const int*    restrict pos_ptr,
    const uint kv_blk
) {
    const int sp = (pos_ptr[0] >= 0) ? pos_ptr[0] : start_pos;
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    global ushort* row = (global ushort*)((global uchar*)kv_cache + nc_kv_off(sp + m, kv_blk, 1024u));
    row[tid]       = k_bf16[(long)m * k_stride + k_off + tid];
    row[256 + tid] = v_bf16[(long)m * v_stride + v_off + tid];
}

// Fused DSA Indexer K LayerNorm(128) + FP8 quantize + store into [max_seq, 128] + [max_seq] scales.
// Grid: (M, 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_k_store_fp8(
    global const ushort* restrict k_raw,    // [M, k_stride] BF16 (K at col 0..127)
    global const ushort* restrict ln_w,     // [128]
    global const ushort* restrict ln_b,     // [128]
    global uchar*        restrict k_fp8,    // [max_seq, 128]
    global float*        restrict k_scale,  // [max_seq]
    const int start_pos, const int k_stride, const float eps,
    global const int*    restrict pos_ptr,
    const uint k_blk, const uint sc_blk
) {
    const int sp = (pos_ptr[0] >= 0) ? pos_ptr[0] : start_pos;
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    float x = nc_bf2f(k_raw[(long)m * k_stride + tid]);

    local float sg_red[8];
    float s1 = sub_group_reduce_add(x);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = s1;
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) mean += sg_red[i];
    mean *= 0.0078125f; // / 128

    float diff = x - mean;
    float s2 = sub_group_reduce_add(diff * diff);
    barrier(CLK_LOCAL_MEM_FENCE);  // every subgroup has read the previous partials before sg_red is reused
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    float var = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) var += sg_red[i];
    float rstd = rsqrt(var * 0.0078125f + eps);

    float normed = nc_bfr(diff * rstd * nc_bf2f(ln_w[tid]) + nc_bf2f(ln_b[tid]));
    float sm = sub_group_reduce_max(fabs(normed));
    barrier(CLK_LOCAL_MEM_FENCE);  // every subgroup has read the previous partials before sg_red is reused
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = 1e-10f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmax(amax, sg_red[i]);
    float scale = nc_pow2_ceil(amax * (1.0f / 448.0f));
    float inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    k_fp8[nc_kv_off(sp + m, k_blk, 128u) + tid] = nc_f_to_e4m3(normed * inv);
    if (tid == 0) *(global float*)((global uchar*)k_scale + nc_kv_off(sp + m, sc_blk, 4u)) = scale;
}

// Multi-slot fused DSA Indexer K LayerNorm(128) + FP8 quantize + store. Same arithmetic as nc_dsa_idx_k_store_fp8
// for one row; idxk_tab[slot] -> [max_seq, 128], idxsc_tab[slot] -> [max_seq]. row_slot[m] < 0 = padding.
// Grid: (M, 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_k_store_fp8_slots(
    global const ushort* restrict k_raw,        // [M, k_stride] BF16 (K at col 0..127)
    global const ushort* restrict ln_w,         // [128]
    global const ushort* restrict ln_b,         // [128]
    global const ulong*  restrict idxk_tab,     // [n_slots] -> slot indexer keys [max_seq, 128] FP8
    global const ulong*  restrict idxsc_tab,    // [n_slots] -> slot indexer key scales [max_seq] FP32
    global const int*    restrict row_slot,     // [M]
    global const int*    restrict row_pos,      // [M]
    const int max_seq, const int k_stride, const float eps,
    const uint k_blk, const uint sc_blk
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const int slot = row_slot[m];
    if (slot < 0 || row_pos[m] < 0 || row_pos[m] >= max_seq) return;  // padding row / defence in depth
    const int dst = row_pos[m];
    global uchar* k_fp8_pool = (global uchar*)idxk_tab[max(slot, 0)];
    global float* k_scale_pool = (global float*)idxsc_tab[max(slot, 0)];
    float x = nc_bf2f(k_raw[(long)m * k_stride + tid]);

    local float sg_red[8];
    float s1 = sub_group_reduce_add(x);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = s1;
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) mean += sg_red[i];
    mean *= 0.0078125f; // / 128

    float diff = x - mean;
    float s2 = sub_group_reduce_add(diff * diff);
    barrier(CLK_LOCAL_MEM_FENCE);  // every subgroup has read the previous partials before sg_red is reused
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    float var = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) var += sg_red[i];
    float rstd = rsqrt(var * 0.0078125f + eps);

    float normed = nc_bfr(diff * rstd * nc_bf2f(ln_w[tid]) + nc_bf2f(ln_b[tid]));
    float sm = sub_group_reduce_max(fabs(normed));
    barrier(CLK_LOCAL_MEM_FENCE);  // every subgroup has read the previous partials before sg_red is reused
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = 1e-10f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmax(amax, sg_red[i]);
    float scale = nc_pow2_ceil(amax * (1.0f / 448.0f));
    float inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    k_fp8_pool[nc_kv_off(dst, k_blk, 128u) + tid] = nc_f_to_e4m3(normed * inv);
    if (tid == 0) *(global float*)((global uchar*)k_scale_pool + nc_kv_off(dst, sc_blk, 4u)) = scale;
}

// Quantize DSA Indexer Q[M, n_idx_heads, 128] -> FP8 + fold q_scale * weights_scale into w_scaled[M, n_idx_heads].
// Grid: (M, n_idx_heads, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_q_quant_fp8(
    global const ushort* restrict q_bf16,    // [M, n_idx_heads, 128]
    global const ushort* restrict w_bf16,    // [M, w_stride] (weights at col w_off)
    global uchar*        restrict q_fp8,     // [M, n_idx_heads, 128]
    global float*        restrict w_scaled,  // [M, n_idx_heads]
    const int n_idx_heads, const int w_stride, const int w_off, const float weights_scale
) {
    const int m = (int)get_group_id(0);
    const int h = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);
    const long q_off = ((long)m * n_idx_heads + h) * 128L + tid;
    float x = nc_bf2f(q_bf16[q_off]);

    local float sg_max[8];
    float sm = sub_group_reduce_max(fabs(x));
    if (get_sub_group_local_id() == 0) sg_max[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = 1e-10f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmax(amax, sg_max[i]);
    float scale = nc_pow2_ceil(amax * (1.0f / 448.0f));
    float inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    q_fp8[q_off] = nc_f_to_e4m3(x * inv);
    if (tid == 0) {
        w_scaled[(long)m * n_idx_heads + h] = nc_bf2f(w_bf16[(long)m * w_stride + w_off + h]) * scale * weights_scale;
    }
}

// Register-hoisted 16-key/SG DSA Indexer causal score computation:
//   scores[m, s] = k_scale[s] * sum_{h=0..H-1} w_scaled[m, h] * ReLU(dot(q_fp8[m, h], k_fp8[s]))
// Hoists all 4 query heads (Nano & Flash) into registers ONCE per 16 keys -> eliminates 16x redundant Q reads!
// Grid: (ceil(seq_len / 128), M, 1), Local: (128, 1, 1) [8 subgroups x 16 keys = 128 keys/WG]
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_score_fp8(
    global const uchar* restrict q_fp8,     // [M, n_idx_heads, 128]
    global const float* restrict w_scaled,  // [M, n_idx_heads]
    global const uchar* restrict k_fp8,     // [max_seq, 128]
    global const float* restrict k_scale,   // [max_seq]
    global float*       restrict scores,    // [M, seq_len]
    const int start_pos, const int seq_len, const int n_idx_heads,
    global const int*   restrict pos_ptr,
    const uint k_blk, const uint sc_blk
) {
    const int sp = (pos_ptr[0] >= 0) ? pos_ptr[0] : start_pos;
    const int sl = (pos_ptr[0] >= 0) ? pos_ptr[1] : seq_len;
    const int s0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 16;
    const int m = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (s0 >= sl) return;
    const int q_pos = sp + m;
    const int s_end = min(sl, s0 + 16);
    global float* s_dst = scores + (long)m * sl;

    if (s0 > q_pos) {
        const int s = s0 + lane;
        if (s < s_end) s_dst[s] = -INFINITY;
        return;
    }

    if (n_idx_heads == 4) {
        global const uchar* qb = q_fp8 + (long)m * 512L + lane * 8;
        uchar8 qv0 = vload8(0, qb + 0);
        uchar8 qv1 = vload8(0, qb + 128);
        uchar8 qv2 = vload8(0, qb + 256);
        uchar8 qv3 = vload8(0, qb + 384);
        float8 q0 = (float8)(nc_e4m3_raw(qv0.s0), nc_e4m3_raw(qv0.s1), nc_e4m3_raw(qv0.s2), nc_e4m3_raw(qv0.s3),
                             nc_e4m3_raw(qv0.s4), nc_e4m3_raw(qv0.s5), nc_e4m3_raw(qv0.s6), nc_e4m3_raw(qv0.s7));
        float8 q1 = (float8)(nc_e4m3_raw(qv1.s0), nc_e4m3_raw(qv1.s1), nc_e4m3_raw(qv1.s2), nc_e4m3_raw(qv1.s3),
                             nc_e4m3_raw(qv1.s4), nc_e4m3_raw(qv1.s5), nc_e4m3_raw(qv1.s6), nc_e4m3_raw(qv1.s7));
        float8 q2 = (float8)(nc_e4m3_raw(qv2.s0), nc_e4m3_raw(qv2.s1), nc_e4m3_raw(qv2.s2), nc_e4m3_raw(qv2.s3),
                             nc_e4m3_raw(qv2.s4), nc_e4m3_raw(qv2.s5), nc_e4m3_raw(qv2.s6), nc_e4m3_raw(qv2.s7));
        float8 q3 = (float8)(nc_e4m3_raw(qv3.s0), nc_e4m3_raw(qv3.s1), nc_e4m3_raw(qv3.s2), nc_e4m3_raw(qv3.s3),
                             nc_e4m3_raw(qv3.s4), nc_e4m3_raw(qv3.s5), nc_e4m3_raw(qv3.s6), nc_e4m3_raw(qv3.s7));
        global const float* wp = w_scaled + (long)m * 4L;
        const float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];

        for (int s = s0; s < s_end; ++s) {
            if (s > q_pos) {
                if (lane == 0) s_dst[s] = -INFINITY;
                continue;
            }
            const uint2 kv = *(global const uint2*)(k_fp8 + nc_kv_off(s, k_blk, 128u) + lane * 8);
            const float8 kf = nc_e4m3_u32x2_to_f8(kv.x, kv.y);
            float d0 = sub_group_reduce_add(q0.s0*kf.s0 + q0.s1*kf.s1 + q0.s2*kf.s2 + q0.s3*kf.s3
                                          + q0.s4*kf.s4 + q0.s5*kf.s5 + q0.s6*kf.s6 + q0.s7*kf.s7);
            float d1 = sub_group_reduce_add(q1.s0*kf.s0 + q1.s1*kf.s1 + q1.s2*kf.s2 + q1.s3*kf.s3
                                          + q1.s4*kf.s4 + q1.s5*kf.s5 + q1.s6*kf.s6 + q1.s7*kf.s7);
            float d2 = sub_group_reduce_add(q2.s0*kf.s0 + q2.s1*kf.s1 + q2.s2*kf.s2 + q2.s3*kf.s3
                                          + q2.s4*kf.s4 + q2.s5*kf.s5 + q2.s6*kf.s6 + q2.s7*kf.s7);
            float d3 = sub_group_reduce_add(q3.s0*kf.s0 + q3.s1*kf.s1 + q3.s2*kf.s2 + q3.s3*kf.s3
                                          + q3.s4*kf.s4 + q3.s5*kf.s5 + q3.s6*kf.s6 + q3.s7*kf.s7);
            if (lane == 0) {
                float total = (d0 > 0.0f ? w0 * d0 : 0.0f) + (d1 > 0.0f ? w1 * d1 : 0.0f)
                            + (d2 > 0.0f ? w2 * d2 : 0.0f) + (d3 > 0.0f ? w3 * d3 : 0.0f);
                s_dst[s] = total * (*(global const float*)((global const uchar*)k_scale + nc_kv_off(s, sc_blk, 4u)) * 65536.0f);
            }
        }
        return;
    }

    for (int s = s0; s < s_end; ++s) {
        if (s > q_pos) {
            if (lane == 0) s_dst[s] = -INFINITY;
            continue;
        }
        uchar8 kv = vload8(0, k_fp8 + nc_kv_off(s, k_blk, 128u) + lane * 8);
        float8 kf = (float8)(nc_e4m3_raw(kv.s0), nc_e4m3_raw(kv.s1), nc_e4m3_raw(kv.s2), nc_e4m3_raw(kv.s3),
                             nc_e4m3_raw(kv.s4), nc_e4m3_raw(kv.s5), nc_e4m3_raw(kv.s6), nc_e4m3_raw(kv.s7));
        float total = 0.0f;
        for (int h = 0; h < n_idx_heads; ++h) {
            uchar8 qv = vload8(0, q_fp8 + ((long)m * n_idx_heads + h) * 128L + lane * 8);
            float d = nc_e4m3_raw(qv.s0) * kf.s0 + nc_e4m3_raw(qv.s1) * kf.s1
                    + nc_e4m3_raw(qv.s2) * kf.s2 + nc_e4m3_raw(qv.s3) * kf.s3
                    + nc_e4m3_raw(qv.s4) * kf.s4 + nc_e4m3_raw(qv.s5) * kf.s5
                    + nc_e4m3_raw(qv.s6) * kf.s6 + nc_e4m3_raw(qv.s7) * kf.s7;
            float hd = sub_group_reduce_add(d);
            if (hd > 0.0f) total += w_scaled[(long)m * n_idx_heads + h] * hd;
        }
        if (lane == 0) s_dst[s] = total * (*(global const float*)((global const uchar*)k_scale + nc_kv_off(s, sc_blk, 4u)) * 65536.0f);
    }
}

// Replay-safe 128-GRF 16-key/SG DSA Indexer Scorer + exact 8-key block_max emitter (M=1..16 decode/verify).
// Bit-identical to nc_dsa_idx_score_fp8; tracks 2x 8-key block_max in lane 0 at zero extra DRAM reads so
// nc_dsa_topk_blockmax replaces 8-launch multi-pass radix scans at 32K..1M decode inside graph replay!
// Grid: (ceil(seq_len / 128), M, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_score_fp8_bm(
    global const uchar* restrict q_fp8,     // [M, n_idx_heads, 128]
    global const float* restrict w_scaled,  // [M, n_idx_heads]
    global const uchar* restrict k_fp8,     // [max_seq, 128]
    global const float* restrict k_scale,   // [max_seq]
    global float*       restrict scores,    // [M, sl]
    global float*       restrict block_max, // [M, ceil(sl/8)]
    const int start_pos, const int seq_len, const int n_idx_heads,
    global const int*   restrict pos_ptr,
    const uint k_blk, const uint sc_blk
) {
    const int sp = (pos_ptr[0] >= 0) ? pos_ptr[0] : start_pos;
    const int sl = (pos_ptr[0] >= 0) ? pos_ptr[1] : seq_len;
    const int s0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 16;
    const int m = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (s0 >= sl) return;
    const int nb = (sl + 7) >> 3;
    const int b0 = s0 >> 3;
    const int q_pos = sp + m;
    const int s_end = min(sl, s0 + 16);
    global float* s_dst = scores + (long)m * sl;
    global float* b_dst = block_max + (long)m * nb;

    if (s0 > q_pos) {
        const int s = s0 + lane;
        if (s < s_end) s_dst[s] = -INFINITY;
        if (lane < 2 && b0 + lane < nb) b_dst[b0 + lane] = -INFINITY;
        return;
    }

    float bm0 = -INFINITY, bm1 = -INFINITY;
    if (n_idx_heads == 4) {
        global const uchar* qb = q_fp8 + (long)m * 512L + lane * 8;
        const uint2 qv0 = *(global const uint2*)(qb + 0);
        const uint2 qv1 = *(global const uint2*)(qb + 128);
        const uint2 qv2 = *(global const uint2*)(qb + 256);
        const uint2 qv3 = *(global const uint2*)(qb + 384);
        const float8 q0 = nc_e4m3_u32x2_to_f8(qv0.x, qv0.y);
        const float8 q1 = nc_e4m3_u32x2_to_f8(qv1.x, qv1.y);
        const float8 q2 = nc_e4m3_u32x2_to_f8(qv2.x, qv2.y);
        const float8 q3 = nc_e4m3_u32x2_to_f8(qv3.x, qv3.y);
        global const float* wp = w_scaled + (long)m * 4L;
        const float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];

        for (int s = s0; s < s_end; ++s) {
            if (s > q_pos) {
                if (lane == 0) s_dst[s] = -INFINITY;
                continue;
            }
            const uint2 kv = *(global const uint2*)(k_fp8 + nc_kv_off(s, k_blk, 128u) + lane * 8);
            const float8 kf = nc_e4m3_u32x2_to_f8(kv.x, kv.y);
            float d0 = sub_group_reduce_add(q0.s0*kf.s0 + q0.s1*kf.s1 + q0.s2*kf.s2 + q0.s3*kf.s3
                                          + q0.s4*kf.s4 + q0.s5*kf.s5 + q0.s6*kf.s6 + q0.s7*kf.s7);
            float d1 = sub_group_reduce_add(q1.s0*kf.s0 + q1.s1*kf.s1 + q1.s2*kf.s2 + q1.s3*kf.s3
                                          + q1.s4*kf.s4 + q1.s5*kf.s5 + q1.s6*kf.s6 + q1.s7*kf.s7);
            float d2 = sub_group_reduce_add(q2.s0*kf.s0 + q2.s1*kf.s1 + q2.s2*kf.s2 + q2.s3*kf.s3
                                          + q2.s4*kf.s4 + q2.s5*kf.s5 + q2.s6*kf.s6 + q2.s7*kf.s7);
            float d3 = sub_group_reduce_add(q3.s0*kf.s0 + q3.s1*kf.s1 + q3.s2*kf.s2 + q3.s3*kf.s3
                                          + q3.s4*kf.s4 + q3.s5*kf.s5 + q3.s6*kf.s6 + q3.s7*kf.s7);
            if (lane == 0) {
                float total = (d0 > 0.0f ? w0 * d0 : 0.0f) + (d1 > 0.0f ? w1 * d1 : 0.0f)
                            + (d2 > 0.0f ? w2 * d2 : 0.0f) + (d3 > 0.0f ? w3 * d3 : 0.0f);
                const float val = total * (*(global const float*)((global const uchar*)k_scale + nc_kv_off(s, sc_blk, 4u)) * 65536.0f);
                s_dst[s] = val;
                if ((s - s0) < 8) bm0 = fmax(bm0, val);
                else bm1 = fmax(bm1, val);
            }
        }
        if (lane == 0) {
            if (b0 < nb) b_dst[b0] = bm0;
            if (b0 + 1 < nb) b_dst[b0 + 1] = bm1;
        }
        return;
    }

    for (int s = s0; s < s_end; ++s) {
        if (s > q_pos) {
            if (lane == 0) s_dst[s] = -INFINITY;
            continue;
        }
        const uint2 kv = *(global const uint2*)(k_fp8 + nc_kv_off(s, k_blk, 128u) + lane * 8);
        const float8 kf = nc_e4m3_u32x2_to_f8(kv.x, kv.y);
        float total = 0.0f;
        for (int h = 0; h < n_idx_heads; ++h) {
            const uint2 qv = *(global const uint2*)(q_fp8 + ((long)m * n_idx_heads + h) * 128L + lane * 8);
            const float8 qf = nc_e4m3_u32x2_to_f8(qv.x, qv.y);
            float d = qf.s0*kf.s0 + qf.s1*kf.s1 + qf.s2*kf.s2 + qf.s3*kf.s3
                    + qf.s4*kf.s4 + qf.s5*kf.s5 + qf.s6*kf.s6 + qf.s7*kf.s7;
            float hd = sub_group_reduce_add(d);
            if (hd > 0.0f) total += w_scaled[(long)m * n_idx_heads + h] * hd;
        }
        if (lane == 0) {
            const float val = total * (*(global const float*)((global const uchar*)k_scale + nc_kv_off(s, sc_blk, 4u)) * 65536.0f);
            s_dst[s] = val;
            if ((s - s0) < 8) bm0 = fmax(bm0, val);
            else bm1 = fmax(bm1, val);
        }
    }
    if (lane == 0) {
        if (b0 < nb) b_dst[b0] = bm0;
        if (b0 + 1 < nb) b_dst[b0 + 1] = bm1;
    }
}

#ifdef NC_DECODE128_ONLY
typedef struct {
    float8 q0, q1, q2, q3;
    float4 w;
} NcIndexQuery4;

inline NcIndexQuery4 nc_load_index_query4(global const uchar* q_fp8, global const float* w_scaled, int m, int lane) {
    global const uchar* qb = q_fp8 + (long)m * 512L + lane * 8;
    const uint2 qv0 = *(global const uint2*)(qb + 0);
    const uint2 qv1 = *(global const uint2*)(qb + 128);
    const uint2 qv2 = *(global const uint2*)(qb + 256);
    const uint2 qv3 = *(global const uint2*)(qb + 384);
    const float8 q0 = nc_e4m3_u32x2_to_f8(qv0.x, qv0.y);
    const float8 q1 = nc_e4m3_u32x2_to_f8(qv1.x, qv1.y);
    const float8 q2 = nc_e4m3_u32x2_to_f8(qv2.x, qv2.y);
    const float8 q3 = nc_e4m3_u32x2_to_f8(qv3.x, qv3.y);
    NcIndexQuery4 q = {q0, q1, q2, q3, vload4(m, w_scaled)};
    return q;
}

// The product of two raw E4M3 values is exact in FP32, even at their
// smallest nonzero magnitude. Contract only these products. The per-lane
// accumulation order, subgroup reduction and head weighting are unchanged.
inline float nc_index_dot8(float8 q, float8 k) {
    float dot = q.s0 * k.s0;
    #pragma unroll
    for (int i = 1; i < 8; ++i) dot = fma(q[i], k[i], dot);
    return sub_group_reduce_add(dot);
}

inline float nc_score_index_query4(NcIndexQuery4 q, float8 kf) {
    const float d0 = nc_index_dot8(q.q0, kf), d1 = nc_index_dot8(q.q1, kf);
    const float d2 = nc_index_dot8(q.q2, kf), d3 = nc_index_dot8(q.q3, kf);
    return (d0 > 0.0f ? q.w.s0 * d0 : 0.0f) + (d1 > 0.0f ? q.w.s1 * d1 : 0.0f)
         + (d2 > 0.0f ? q.w.s2 * d2 : 0.0f) + (d3 > 0.0f ? q.w.s3 * d3 : 0.0f);
}

// Consecutive queries of one sequence read the same cache. Unpack each
// FP8 key just once. Each row still has its own causal limit.
inline __attribute__((always_inline)) void nc_score_query_group(
    global const uchar* q_fp8, global const float* w_scaled, global const uchar* k_fp8,
    global const float* k_scale, global float* scores,
    int first, int count, int pos, int sl, uint k_blk, uint sc_blk
) {
    const int s0 = (int)get_group_id(0) * (int)get_local_size(0) + (int)get_sub_group_id() * 16;
    const int stop = min(s0 + 16, min(pos + count, sl));
    if (s0 >= stop) return;
    const int lane = (int)get_sub_group_local_id();
    NcIndexQuery4 q[3];
    float lane_dot[3];
    #pragma unroll
    for (int r = 0; r < count; ++r) {
        q[r] = nc_load_index_query4(q_fp8, w_scaled, first + r, lane);
        lane_dot[r] = 0.f;
    }
    // A group of 16 keys starts at a multiple of 16 so it cannot cross a
    // 128-token KV block. Every lane keeps one key's score for the final
    // contiguous store instead of serializing all stores through lane zero.
    const global uchar* kp = k_fp8 + nc_kv_off(s0, k_blk, 128u) + lane * 8;
    const global float* scp = (global const float*)((global const uchar*)k_scale + nc_kv_off(s0, sc_blk, 4u));
    const float scale = s0 + lane < stop ? scp[lane] * 65536.f : 0.f;
    __attribute__((opencl_unroll_hint(1)))
    for (int j = 0; j < stop - s0; ++j) {
        const uint2 kv = *(global const uint2*)(kp + j * 128);
        const float8 kf = nc_e4m3_u32x2_to_f8(kv.x, kv.y);
        #pragma unroll
        for (int r = 0; r < count; ++r) {
            const float dot = nc_score_index_query4(q[r], kf);
            if (lane == j) lane_dot[r] = dot;
        }
    }
    #pragma unroll
    for (int r = 0; r < count; ++r) {
        if (s0 + lane <= pos + r && s0 + lane < stop)
            scores[(long)(first + r) * sl + s0 + lane] = lane_dot[r] * scale;
    }
}

#define NC_SCORE_GROUP(NAME, ROWS, WG) \
__attribute__((reqd_work_group_size(WG, 1, 1))) \
__attribute__((intel_reqd_sub_group_size(NC_SG))) \
kernel void NAME(global const uchar* q, global const float* w, global const uchar* k, global const float* sc, \
                 global float* scores, int start, int seq_len, global const int* ptr, \
                 uint k_blk, uint sc_blk) { \
    const int first = (int)get_group_id(1) * ROWS; \
    const int sp = ptr[0] >= 0 ? ptr[0] : start; \
    const int sl = ptr[0] >= 0 ? ptr[1] : seq_len; \
    nc_score_query_group(q, w, k, sc, scores, first, ROWS, sp + first, sl, k_blk, sc_blk); \
}
NC_SCORE_GROUP(nc_dsa_idx_score_fp8_rows2, 2, 16)
NC_SCORE_GROUP(nc_dsa_idx_score_fp8_rows3, 3, 64)
#undef NC_SCORE_GROUP

__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_score_fp8_rows2_slots(
    global const uchar* q, global const float* w, global const ulong* idxk_tab, global const ulong* idxsc_tab,
    global float* scores, global const int* row_slot, global const int* row_pos,
    int stride, uint k_blk, uint sc_blk
) {
    const int first = (int)get_group_id(1) * 2;
    const int slot = row_slot[first];
    if (slot < 0) return;
    nc_score_query_group(q, w, (global const uchar*)idxk_tab[max(slot, 0)], (global const float*)idxsc_tab[max(slot, 0)],
                         scores, first, 2, row_pos[first], stride, k_blk, sc_blk);
}
#endif

// Multi-slot DSA indexer causal score: row m scores session row_slot[m]'s keys 0..row_pos[m] into scores[m, :].
// Same arithmetic as nc_dsa_idx_score_fp8 for that session alone (M = 1, start_pos = row_pos[m]).
// Grid: (ceil(max(row_pos) + 1, 128), M, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_score_fp8_slots(
    global const uchar* restrict q_fp8,     // [M, n_idx_heads, 128]
    global const float* restrict w_scaled,  // [M, n_idx_heads]
    global const ulong* restrict idxk_tab,     // [n_slots] -> slot indexer keys [max_seq, 128] FP8
    global const ulong* restrict idxsc_tab,    // [n_slots] -> slot indexer key scales [max_seq] FP32
    global float*       restrict scores,       // [M, score_stride]
    global const int*   restrict row_slot,     // [M] (< 0 = padding)
    global const int*   restrict row_pos,      // [M] position of the row's token inside its session
    const int score_stride, const int n_idx_heads, const uint k_blk, const uint sc_blk
) {
    const int m = (int)get_group_id(1);
    const int slot = row_slot[m];
    if (slot < 0) return;
    const int q_pos = row_pos[m];
    const int sl = q_pos + 1;
    const int s0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 16;
    const int lane = (int)get_sub_group_local_id();
    if (s0 >= sl) return;
    const int s_end = min(sl, s0 + 16);
    global float* s_dst = scores + (long)m * score_stride;
    global const uchar* k_fp8 = (global const uchar*)idxk_tab[max(slot, 0)];
    global const float* k_scale = (global const float*)idxsc_tab[max(slot, 0)];

    if (s0 > q_pos) {
        const int s = s0 + lane;
        if (s < s_end) s_dst[s] = -INFINITY;
        return;
    }

    if (n_idx_heads == 4) {
        global const uchar* qb = q_fp8 + (long)m * 512L + lane * 8;
        uchar8 qv0 = vload8(0, qb + 0);
        uchar8 qv1 = vload8(0, qb + 128);
        uchar8 qv2 = vload8(0, qb + 256);
        uchar8 qv3 = vload8(0, qb + 384);
        float8 q0 = (float8)(nc_e4m3_raw(qv0.s0), nc_e4m3_raw(qv0.s1), nc_e4m3_raw(qv0.s2), nc_e4m3_raw(qv0.s3),
                             nc_e4m3_raw(qv0.s4), nc_e4m3_raw(qv0.s5), nc_e4m3_raw(qv0.s6), nc_e4m3_raw(qv0.s7));
        float8 q1 = (float8)(nc_e4m3_raw(qv1.s0), nc_e4m3_raw(qv1.s1), nc_e4m3_raw(qv1.s2), nc_e4m3_raw(qv1.s3),
                             nc_e4m3_raw(qv1.s4), nc_e4m3_raw(qv1.s5), nc_e4m3_raw(qv1.s6), nc_e4m3_raw(qv1.s7));
        float8 q2 = (float8)(nc_e4m3_raw(qv2.s0), nc_e4m3_raw(qv2.s1), nc_e4m3_raw(qv2.s2), nc_e4m3_raw(qv2.s3),
                             nc_e4m3_raw(qv2.s4), nc_e4m3_raw(qv2.s5), nc_e4m3_raw(qv2.s6), nc_e4m3_raw(qv2.s7));
        float8 q3 = (float8)(nc_e4m3_raw(qv3.s0), nc_e4m3_raw(qv3.s1), nc_e4m3_raw(qv3.s2), nc_e4m3_raw(qv3.s3),
                             nc_e4m3_raw(qv3.s4), nc_e4m3_raw(qv3.s5), nc_e4m3_raw(qv3.s6), nc_e4m3_raw(qv3.s7));
        global const float* wp = w_scaled + (long)m * 4L;
        const float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];

        for (int s = s0; s < s_end; ++s) {
            if (s > q_pos) {
                if (lane == 0) s_dst[s] = -INFINITY;
                continue;
            }
            const uint2 kv = *(global const uint2*)(k_fp8 + nc_kv_off(s, k_blk, 128u) + lane * 8);
            const float8 kf = nc_e4m3_u32x2_to_f8(kv.x, kv.y);
            float d0 = sub_group_reduce_add(q0.s0*kf.s0 + q0.s1*kf.s1 + q0.s2*kf.s2 + q0.s3*kf.s3
                                          + q0.s4*kf.s4 + q0.s5*kf.s5 + q0.s6*kf.s6 + q0.s7*kf.s7);
            float d1 = sub_group_reduce_add(q1.s0*kf.s0 + q1.s1*kf.s1 + q1.s2*kf.s2 + q1.s3*kf.s3
                                          + q1.s4*kf.s4 + q1.s5*kf.s5 + q1.s6*kf.s6 + q1.s7*kf.s7);
            float d2 = sub_group_reduce_add(q2.s0*kf.s0 + q2.s1*kf.s1 + q2.s2*kf.s2 + q2.s3*kf.s3
                                          + q2.s4*kf.s4 + q2.s5*kf.s5 + q2.s6*kf.s6 + q2.s7*kf.s7);
            float d3 = sub_group_reduce_add(q3.s0*kf.s0 + q3.s1*kf.s1 + q3.s2*kf.s2 + q3.s3*kf.s3
                                          + q3.s4*kf.s4 + q3.s5*kf.s5 + q3.s6*kf.s6 + q3.s7*kf.s7);
            if (lane == 0) {
                float total = (d0 > 0.0f ? w0 * d0 : 0.0f) + (d1 > 0.0f ? w1 * d1 : 0.0f)
                            + (d2 > 0.0f ? w2 * d2 : 0.0f) + (d3 > 0.0f ? w3 * d3 : 0.0f);
                s_dst[s] = total * (*(global const float*)((global const uchar*)k_scale + nc_kv_off(s, sc_blk, 4u)) * 65536.0f);
            }
        }
        return;
    }

    for (int s = s0; s < s_end; ++s) {
        if (s > q_pos) {
            if (lane == 0) s_dst[s] = -INFINITY;
            continue;
        }
        uchar8 kv = vload8(0, k_fp8 + nc_kv_off(s, k_blk, 128u) + lane * 8);
        float8 kf = (float8)(nc_e4m3_raw(kv.s0), nc_e4m3_raw(kv.s1), nc_e4m3_raw(kv.s2), nc_e4m3_raw(kv.s3),
                             nc_e4m3_raw(kv.s4), nc_e4m3_raw(kv.s5), nc_e4m3_raw(kv.s6), nc_e4m3_raw(kv.s7));
        float total = 0.0f;
        for (int h = 0; h < n_idx_heads; ++h) {
            uchar8 qv = vload8(0, q_fp8 + ((long)m * n_idx_heads + h) * 128L + lane * 8);
            float d = nc_e4m3_raw(qv.s0) * kf.s0 + nc_e4m3_raw(qv.s1) * kf.s1
                    + nc_e4m3_raw(qv.s2) * kf.s2 + nc_e4m3_raw(qv.s3) * kf.s3
                    + nc_e4m3_raw(qv.s4) * kf.s4 + nc_e4m3_raw(qv.s5) * kf.s5
                    + nc_e4m3_raw(qv.s6) * kf.s6 + nc_e4m3_raw(qv.s7) * kf.s7;
            float hd = sub_group_reduce_add(d);
            if (hd > 0.0f) total += w_scaled[(long)m * n_idx_heads + h] * hd;
        }
        if (lane == 0) s_dst[s] = total * (*(global const float*)((global const uchar*)k_scale + nc_kv_off(s, sc_blk, 4u)) * 65536.0f);
    }
}

#ifndef NC_DECODE128_ONLY
inline uint nc_e4m3_to_bf16_exact(uint b) {
    if ((b & 0x78u) != 0u) return ((b & 0x80u) << 8) | (0x3C00u + ((b & 0x7Fu) << 4));
    if ((b & 7u) == 0u) return 0u;
    return as_uint(nc_e4m3_raw(b) * 256.0f) >> 16;
}
inline uint2 nc_fp8_u32_to_bf16x4_exact(uint v) {
    return (uint2)(
        nc_e4m3_to_bf16_exact(v & 0xFFu) | (nc_e4m3_to_bf16_exact((v >> 8) & 0xFFu) << 16),
        nc_e4m3_to_bf16_exact((v >> 16) & 0xFFu) | (nc_e4m3_to_bf16_exact((v >> 24) & 0xFFu) << 16));
}

// 16-Query x 128-Key XMX DPAS FP8 Lightning Indexer Scorer (n_idx_heads == 4):
// 0-ULP exact E4M3FN -> BF16 conversion, 16x less k_fp8 global bandwidth + XMX DPAS (~10x faster on 4K-256K prefill!).
// Grid: (ceil(seq_len / 128), ceil(M / 16), 1), Local: (128, 1, 1) [8 SGs x 16 keys = 128 keys/WG]
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_score_fp8_xmx(
    global const uchar* restrict q_fp8,     // [M, n_idx_heads, 128]
    global const float* restrict w_scaled,  // [M, n_idx_heads]
    global const uchar* restrict k_fp8,     // [max_seq, 128]
    global const float* restrict k_scale,   // [max_seq]
    global float*       restrict scores,    // [M, seq_len]
    const int M, const int start_pos, const int seq_len, const int n_idx_heads, const uint k_blk, const uint sc_blk
) {
    const int wg_s0 = (int)get_group_id(0) * 128;
    const int m0 = (int)get_group_id(1) * 16;
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();        // 0..7 -> 16 keys/SG
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int nm = min(16, M - m0);
    if (nm <= 0 || wg_s0 >= seq_len) return;

    const int max_qpos = start_pos + m0 + nm - 1;
    if (wg_s0 > max_qpos) {
        const int s = wg_s0 + tid;
        if (s < seq_len) {
            for (int r = 0; r < nm; ++r) scores[(long)(m0 + r) * seq_len + s] = -INFINITY;
        }
        return;
    }

    const int s0 = wg_s0 + sg * 16;
    const int s = s0 + lane;
    const bool s_ok = (s < seq_len) && (s <= max_qpos);

    // Cooperatively load & exact-convert Q[m0..m0+15, h0..h0+3, 128] -> Q_slm[4][16][128] (16 KiB)
    // Loops over head groups of 4 -> supports BOTH Nano (n_idx_heads=4) AND Flash 422B (n_idx_heads=8)!
    local ushort Q_slm[4][16][128] __attribute__((aligned(64)));
    local float  W_slm[16][4];
    const int qr = tid >> 3;
    const int qseg = tid & 7;
    const int qd = qseg * 16;
    global const uchar* krow = s_ok ? (k_fp8 + nc_kv_off(s, k_blk, 128u)) : k_fp8;

    float8 tot0 = (float8)(0.0f);
    float8 tot1 = (float8)(0.0f);

    for (int h0 = 0; h0 < n_idx_heads; h0 += 4) {
        if (tid < 64) {
            const int r = tid >> 2;
            const int h = tid & 3;
            W_slm[r][h] = (r < nm) ? w_scaled[(long)(m0 + r) * (long)n_idx_heads + (h0 + h)] : 0.0f;
        }
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            local uint* dst = (local uint*)(&Q_slm[h][qr][qd]);
            if (qr < nm) {
                const uint4 qv = *(global const uint4*)(q_fp8 + ((long)(m0 + qr) * (long)n_idx_heads + (h0 + h)) * 128L + qd);
                const uint2 b0 = nc_fp8_u32_to_bf16x4_exact(qv.x);
                const uint2 b1 = nc_fp8_u32_to_bf16x4_exact(qv.y);
                const uint2 b2 = nc_fp8_u32_to_bf16x4_exact(qv.z);
                const uint2 b3 = nc_fp8_u32_to_bf16x4_exact(qv.w);
                dst[0] = b0.x; dst[1] = b0.y; dst[2] = b1.x; dst[3] = b1.y;
                dst[4] = b2.x; dst[5] = b2.y; dst[6] = b3.x; dst[7] = b3.y;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[i] = 0u;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (s0 < seq_len && s0 <= max_qpos) {
            float8 d0_0 = (float8)(0.0f), d0_1 = (float8)(0.0f), d0_2 = (float8)(0.0f), d0_3 = (float8)(0.0f);
            float8 d1_0 = (float8)(0.0f), d1_1 = (float8)(0.0f), d1_2 = (float8)(0.0f), d1_3 = (float8)(0.0f);

            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                int8 kpack = (int8)(0);
                if (s_ok) {
                    const uint4 kv = *(global const uint4*)(krow + kb * 16);
                    const uint2 b0 = nc_fp8_u32_to_bf16x4_exact(kv.x);
                    const uint2 b1 = nc_fp8_u32_to_bf16x4_exact(kv.y);
                    const uint2 b2 = nc_fp8_u32_to_bf16x4_exact(kv.z);
                    const uint2 b3 = nc_fp8_u32_to_bf16x4_exact(kv.w);
                    kpack = as_int8((uint8)(b0.x, b0.y, b1.x, b1.y, b2.x, b2.y, b3.x, b3.y));
                }
                const int dcol = kb * 16 + lane;
                #define NC_IDX_HEAD(H, A0, A1) { \
                    const short8 qa0 = as_short8((ushort8)(Q_slm[H][0][dcol], Q_slm[H][1][dcol], Q_slm[H][2][dcol], Q_slm[H][3][dcol], \
                                                           Q_slm[H][4][dcol], Q_slm[H][5][dcol], Q_slm[H][6][dcol], Q_slm[H][7][dcol])); \
                    A0 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa0, kpack, A0); \
                    if (nm > 8) { \
                        const short8 qa1 = as_short8((ushort8)(Q_slm[H][8][dcol], Q_slm[H][9][dcol], Q_slm[H][10][dcol], Q_slm[H][11][dcol], \
                                                               Q_slm[H][12][dcol], Q_slm[H][13][dcol], Q_slm[H][14][dcol], Q_slm[H][15][dcol])); \
                        A1 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa1, kpack, A1); \
                    } \
                }
                NC_IDX_HEAD(0, d0_0, d1_0);
                NC_IDX_HEAD(1, d0_1, d1_1);
                NC_IDX_HEAD(2, d0_2, d1_2);
                NC_IDX_HEAD(3, d0_3, d1_3);
                #undef NC_IDX_HEAD
            }

            if (s < seq_len) {
                const int n0 = min(8, nm);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < n0) {
                        tot0[r] += (d0_0[r] > 0.0f ? W_slm[r][0] * d0_0[r] : 0.0f)
                                 + (d0_1[r] > 0.0f ? W_slm[r][1] * d0_1[r] : 0.0f)
                                 + (d0_2[r] > 0.0f ? W_slm[r][2] * d0_2[r] : 0.0f)
                                 + (d0_3[r] > 0.0f ? W_slm[r][3] * d0_3[r] : 0.0f);
                    }
                }
                if (nm > 8) {
                    const int n1 = nm - 8;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < n1) {
                            const int rr = 8 + r;
                            tot1[r] += (d1_0[r] > 0.0f ? W_slm[rr][0] * d1_0[r] : 0.0f)
                                     + (d1_1[r] > 0.0f ? W_slm[rr][1] * d1_1[r] : 0.0f)
                                     + (d1_2[r] > 0.0f ? W_slm[rr][2] * d1_2[r] : 0.0f)
                                     + (d1_3[r] > 0.0f ? W_slm[rr][3] * d1_3[r] : 0.0f);
                        }
                    }
                }
            }
        }
        if (h0 + 4 < n_idx_heads) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (s0 >= seq_len) return;
    if (s0 > max_qpos) {
        if (s < seq_len) {
            for (int r = 0; r < nm; ++r) scores[(long)(m0 + r) * seq_len + s] = -INFINITY;
        }
        return;
    }

    if (s < seq_len) {
        const float ksc = s_ok ? *(global const float*)((global const uchar*)k_scale + nc_kv_off(s, sc_blk, 4u)) : 0.0f;
        const int n0 = min(8, nm);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < n0) {
                scores[(long)(m0 + r) * seq_len + s] = (s > start_pos + m0 + r) ? -INFINITY : (tot0[r] * ksc);
            }
        }
        if (nm > 8) {
            const int n1 = nm - 8;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < n1) {
                    const int rr = 8 + r;
                    scores[(long)(m0 + rr) * seq_len + s] = (s > start_pos + m0 + rr) ? -INFINITY : (tot1[r] * ksc);
                }
            }
        }
    }
}

// 32-Query x 128-Key L2-ordered XMX DPAS FP8 Lightning Indexer Scorer + exact 8-key block_max emitter:
// - 2x lower k_fp8 DRAM traffic (32 Q rows/WG) + L2-shared kb_id-outer / qt_id-inner grid
// - Transposed bank-conflict-free Q_slm for single-instruction vload8 reads (no 8x scalar SLM gather)
// - Emits per-8-key causal block_max[M, ceil(seq_len/8)] at zero extra reads for exact 2-stage nc_dsa_topk_blockmax
// Grid: (ceil(M / 32) * ceil(seq_len / 128), 1, 1), Local: (128, 1, 1) [8 SGs x 16 keys = 128 keys/WG]
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_score_fp8_xmx_bm(
    global const uchar* restrict q_fp8,     // [M, n_idx_heads, 128]
    global const float* restrict w_scaled,  // [M, n_idx_heads]
    global const uchar* restrict k_fp8,     // [max_seq, 128]
    global const float* restrict k_scale,   // [max_seq]
    global float*       restrict scores,    // [M, seq_len]
    global float*       restrict block_max, // [M, n_blocks] where n_blocks = ceil(seq_len / 8)
    const int M, const int start_pos, const int seq_len, const int n_idx_heads, const uint k_blk, const uint sc_blk
) {
    const int n_qtiles = (M + 31) >> 5;
    const int gid = (int)get_group_id(0);
    const int kb_id = gid / n_qtiles;
    const int qt_id = gid - kb_id * n_qtiles;
    const int wg_s0 = kb_id * 128;
    const int m0 = qt_id * 32;
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();          // 0..7 -> 16 keys/SG
    const int lane = (int)get_sub_group_local_id();  // 0..15
    const int nm = min(32, M - m0);
    const int n_blocks = (seq_len + 7) >> 3;
    if (nm <= 0 || wg_s0 >= seq_len) return;

    const int max_qpos = start_pos + m0 + nm - 1;
    if (wg_s0 > max_qpos) {
        const int s = wg_s0 + tid;
        if (s < seq_len) {
            for (int r = 0; r < nm; ++r) scores[(long)(m0 + r) * seq_len + s] = -INFINITY;
        }
        if (tid < 16) {
            const int blk = (wg_s0 >> 3) + tid;
            if (blk < n_blocks) {
                for (int r = 0; r < nm; ++r) block_max[(long)(m0 + r) * n_blocks + blk] = -INFINITY;
            }
        }
        return;
    }

    const int s0 = wg_s0 + sg * 16;
    const int s = s0 + lane;
    const bool s_ok = (s < seq_len) && (s <= max_qpos);
    global const uchar* krow = s_ok ? (k_fp8 + nc_kv_off(s, k_blk, 128u)) : k_fp8;

    // Transposed bank-conflict-free Q_slm[4][8][16][34] (34 KiB): Q_slm[h][kb][d_lane][r] -> contiguous vload8!
    local ushort Q_slm[4][8][16][34] __attribute__((aligned(64)));
    local float  W_slm[32][4];
    const int qr = tid >> 2;    // 0..31 (exact row r)
    const int qseg = tid & 3;   // 0..3 -> 2 k-blocks (32 dims)

    float tot0[8], tot1[8], tot2[8], tot3[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { tot0[r] = 0.0f; tot1[r] = 0.0f; tot2[r] = 0.0f; tot3[r] = 0.0f; }

    for (int h0 = 0; h0 < n_idx_heads; h0 += 4) {
        W_slm[qr][qseg] = (qr < nm) ? w_scaled[(long)(m0 + qr) * (long)n_idx_heads + (h0 + qseg)] : 0.0f;
        #pragma unroll 1
        for (int h = 0; h < 4; ++h) {
            if (qr < nm) {
                global const uchar* qp = q_fp8 + ((long)(m0 + qr) * (long)n_idx_heads + (h0 + h)) * 128L + (qseg * 32);
                #pragma unroll 1
                for (int p = 0; p < 2; ++p) {
                    const int kb = qseg * 2 + p;
                    const uint4 qv = *(global const uint4*)(qp + p * 16);
                    const ushort8 lo = as_ushort8(nc_e4m3_u32x2_to_h8(qv.x, qv.y) * (half8)(256.0h));
                    const ushort8 hi = as_ushort8(nc_e4m3_u32x2_to_h8(qv.z, qv.w) * (half8)(256.0h));
                    Q_slm[h][kb][0][qr]  = lo.s0; Q_slm[h][kb][1][qr]  = lo.s1;
                    Q_slm[h][kb][2][qr]  = lo.s2; Q_slm[h][kb][3][qr]  = lo.s3;
                    Q_slm[h][kb][4][qr]  = lo.s4; Q_slm[h][kb][5][qr]  = lo.s5;
                    Q_slm[h][kb][6][qr]  = lo.s6; Q_slm[h][kb][7][qr]  = lo.s7;
                    Q_slm[h][kb][8][qr]  = hi.s0; Q_slm[h][kb][9][qr]  = hi.s1;
                    Q_slm[h][kb][10][qr] = hi.s2; Q_slm[h][kb][11][qr] = hi.s3;
                    Q_slm[h][kb][12][qr] = hi.s4; Q_slm[h][kb][13][qr] = hi.s5;
                    Q_slm[h][kb][14][qr] = hi.s6; Q_slm[h][kb][15][qr] = hi.s7;
                }
            } else {
                #pragma unroll 1
                for (int p = 0; p < 2; ++p) {
                    const int kb = qseg * 2 + p;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) Q_slm[h][kb][i][qr] = (ushort)0;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (s0 < seq_len && s0 <= max_qpos) {
            // Half-tile 0: query rows 0..15 across all 4 heads (8 FP16 DPAS per branchless kpack unpack, 0 B spill!).
            {
                float8 d0_0 = (float8)(0.0f), d0_1 = (float8)(0.0f), d0_2 = (float8)(0.0f), d0_3 = (float8)(0.0f);
                float8 d1_0 = (float8)(0.0f), d1_1 = (float8)(0.0f), d1_2 = (float8)(0.0f), d1_3 = (float8)(0.0f);
                #pragma unroll 1
                for (int kb = 0; kb < 8; ++kb) {
                    int8 kpack = (int8)(0);
                    if (s_ok) {
                        const uint4 kv = *(global const uint4*)(krow + kb * 16);
                        const uint4 lo = as_uint4(nc_e4m3_u32x2_to_h8(kv.x, kv.y) * (half8)(256.0h));
                        const uint4 hi = as_uint4(nc_e4m3_u32x2_to_h8(kv.z, kv.w) * (half8)(256.0h));
                        kpack = as_int8((uint8)(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w));
                    }
                    #define NC_IDX_BM_H(H, A0, A1, OFF0, OFF1, COND1) { \
                        const short8 qa0 = as_short8(vload8(0, &Q_slm[H][kb][lane][OFF0])); \
                        A0 = intel_sub_group_f16_f16_matrix_mad_k16(qa0, kpack, A0); \
                        if (COND1) { \
                            const short8 qa1 = as_short8(vload8(0, &Q_slm[H][kb][lane][OFF1])); \
                            A1 = intel_sub_group_f16_f16_matrix_mad_k16(qa1, kpack, A1); \
                        } \
                    }
                    NC_IDX_BM_H(0, d0_0, d1_0, 0, 8, nm > 8);
                    NC_IDX_BM_H(1, d0_1, d1_1, 0, 8, nm > 8);
                    NC_IDX_BM_H(2, d0_2, d1_2, 0, 8, nm > 8);
                    NC_IDX_BM_H(3, d0_3, d1_3, 0, 8, nm > 8);
                    #undef NC_IDX_BM_H
                }
                if (s < seq_len) {
                    const int n0 = min(8, nm);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < n0) {
                            tot0[r] += (d0_0[r] > 0.0f ? W_slm[r][0] * d0_0[r] : 0.0f)
                                     + (d0_1[r] > 0.0f ? W_slm[r][1] * d0_1[r] : 0.0f)
                                     + (d0_2[r] > 0.0f ? W_slm[r][2] * d0_2[r] : 0.0f)
                                     + (d0_3[r] > 0.0f ? W_slm[r][3] * d0_3[r] : 0.0f);
                        }
                    }
                    if (nm > 8) {
                        const int n1 = min(8, nm - 8);
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            if (r < n1) {
                                const int rr = 8 + r;
                                tot1[r] += (d1_0[r] > 0.0f ? W_slm[rr][0] * d1_0[r] : 0.0f)
                                         + (d1_1[r] > 0.0f ? W_slm[rr][1] * d1_1[r] : 0.0f)
                                         + (d1_2[r] > 0.0f ? W_slm[rr][2] * d1_2[r] : 0.0f)
                                         + (d1_3[r] > 0.0f ? W_slm[rr][3] * d1_3[r] : 0.0f);
                            }
                        }
                    }
                }
            }
            // Half-tile 1: query rows 16..31 across all 4 heads (krow hot in 256 KiB L1!).
            if (nm > 16) {
                float8 d2_0 = (float8)(0.0f), d2_1 = (float8)(0.0f), d2_2 = (float8)(0.0f), d2_3 = (float8)(0.0f);
                float8 d3_0 = (float8)(0.0f), d3_1 = (float8)(0.0f), d3_2 = (float8)(0.0f), d3_3 = (float8)(0.0f);
                #pragma unroll 1
                for (int kb = 0; kb < 8; ++kb) {
                    int8 kpack = (int8)(0);
                    if (s_ok) {
                        const uint4 kv = *(global const uint4*)(krow + kb * 16);
                        const uint4 lo = as_uint4(nc_e4m3_u32x2_to_h8(kv.x, kv.y) * (half8)(256.0h));
                        const uint4 hi = as_uint4(nc_e4m3_u32x2_to_h8(kv.z, kv.w) * (half8)(256.0h));
                        kpack = as_int8((uint8)(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w));
                    }
                    #define NC_IDX_BM_H(H, A0, A1, OFF0, OFF1, COND1) { \
                        const short8 qa0 = as_short8(vload8(0, &Q_slm[H][kb][lane][OFF0])); \
                        A0 = intel_sub_group_f16_f16_matrix_mad_k16(qa0, kpack, A0); \
                        if (COND1) { \
                            const short8 qa1 = as_short8(vload8(0, &Q_slm[H][kb][lane][OFF1])); \
                            A1 = intel_sub_group_f16_f16_matrix_mad_k16(qa1, kpack, A1); \
                        } \
                    }
                    NC_IDX_BM_H(0, d2_0, d3_0, 16, 24, nm > 24);
                    NC_IDX_BM_H(1, d2_1, d3_1, 16, 24, nm > 24);
                    NC_IDX_BM_H(2, d2_2, d3_2, 16, 24, nm > 24);
                    NC_IDX_BM_H(3, d2_3, d3_3, 16, 24, nm > 24);
                    #undef NC_IDX_BM_H
                }
                if (s < seq_len) {
                    const int n2 = min(8, nm - 16);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < n2) {
                            const int rr = 16 + r;
                            tot2[r] += (d2_0[r] > 0.0f ? W_slm[rr][0] * d2_0[r] : 0.0f)
                                     + (d2_1[r] > 0.0f ? W_slm[rr][1] * d2_1[r] : 0.0f)
                                     + (d2_2[r] > 0.0f ? W_slm[rr][2] * d2_2[r] : 0.0f)
                                     + (d2_3[r] > 0.0f ? W_slm[rr][3] * d2_3[r] : 0.0f);
                        }
                    }
                    if (nm > 24) {
                        const int n3 = nm - 24;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            if (r < n3) {
                                const int rr = 24 + r;
                                tot3[r] += (d3_0[r] > 0.0f ? W_slm[rr][0] * d3_0[r] : 0.0f)
                                         + (d3_1[r] > 0.0f ? W_slm[rr][1] * d3_1[r] : 0.0f)
                                         + (d3_2[r] > 0.0f ? W_slm[rr][2] * d3_2[r] : 0.0f)
                                         + (d3_3[r] > 0.0f ? W_slm[rr][3] * d3_3[r] : 0.0f);
                            }
                        }
                    }
                }
            }
        }
        if (h0 + 4 < n_idx_heads) barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (s0 >= seq_len) return;
    const float ksc = s_ok ? *(global const float*)((global const uchar*)k_scale + nc_kv_off(s, sc_blk, 4u)) : 0.0f;
    const int my_blk = (s0 >> 3) + (lane >> 3);

    #define NC_IDX_EMIT_ROW(ROW_OFF, TOT_ARR, N_CNT) { \
        _Pragma("unroll") \
        for (int r = 0; r < 8; ++r) { \
            if (r < (N_CNT)) { \
                const int rr = (ROW_OFF) + r; \
                const float v = (s < seq_len && s <= start_pos + m0 + rr) ? ((TOT_ARR)[r] * ksc) : -INFINITY; \
                if (s < seq_len) scores[(long)(m0 + rr) * seq_len + s] = v; \
                float bm = fmax(v, sub_group_shuffle_xor(v, 1)); \
                bm = fmax(bm, sub_group_shuffle_xor(bm, 2)); \
                bm = fmax(bm, sub_group_shuffle_xor(bm, 4)); \
                if ((lane & 7) == 0 && my_blk < n_blocks) { \
                    block_max[(long)(m0 + rr) * n_blocks + my_blk] = bm; \
                } \
            } \
        } \
    }
    NC_IDX_EMIT_ROW(0, tot0, min(8, nm));
    if (nm > 8)  NC_IDX_EMIT_ROW(8,  tot1, min(8, nm - 8));
    if (nm > 16) NC_IDX_EMIT_ROW(16, tot2, min(8, nm - 16));
    if (nm > 24) NC_IDX_EMIT_ROW(24, tot3, nm - 24);
    #undef NC_IDX_EMIT_ROW
}
#endif

// Order-preserving float -> uint key (larger float => larger uint).
inline uint nc_ord_key(const float v) {
    const uint u = as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline void nc_rs_pick(local uint* hist, local uint* pick, const uint need) {
    const int lid = (int)get_local_id(0);
    const uint c = hist[255 - lid];
    const uint cum = work_group_scan_inclusive_add(c);
    if (cum >= need && cum - c < need) { pick[0] = (uint)(255 - lid); pick[1] = cum - c; }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Exact 4-level radix-select top-k over causal indexer scores [M, seq_len].
// Writes top-k positions in ascending position order (ties -> lower position), padded with -1.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_topk_sorted(
    global const float* restrict scores, // [M, seq_len]
    global int*         restrict out_idx,// [M, topk]
    const int start_pos, const int seq_len, const int topk,
    global const int*   restrict pos_ptr
) {
    const int sp = (pos_ptr[0] >= 0) ? pos_ptr[0] : start_pos;
    const int sl = (pos_ptr[0] >= 0) ? pos_ptr[1] : seq_len;
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    const int lim = min(sl, sp + m + 1);
    global const float* sr = scores + (long)m * sl;
    global int* orow = out_idx + (long)m * topk;

    if (lim <= topk) {
        for (int i = lid; i < topk; i += 256) orow[i] = (i < lim) ? i : -1;
        return;
    }

    local uint hist[256];
    local uint pick[2];
    local int seg_cnt[2][16];
    local uint key_and, key_or;

    uint prefix = 0u, pmask = 0u, need = (uint)topk;
    int k = 0, all = 0;
    for (int level = 0; level < 4; ++level) {
        const int shift = 24 - 8 * level;
        hist[lid] = 0u;
        if (lid == 0) { key_and = 0xFFFFFFFFu; key_or = 0u; }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint my_and = 0xFFFFFFFFu, my_or = 0u;
        for (int t = lid; t < lim; t += 256) {
            const float v = sr[t];
            if (v > -INFINITY) {
                const uint key = nc_ord_key(v);
                if ((key & pmask) == prefix) {
                    atomic_inc(&hist[(key >> shift) & 255u]);
                    my_and &= key;
                    my_or |= key;
                }
            }
        }
        atomic_and(&key_and, my_and);
        atomic_or(&key_or, my_or);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (level == 0) {
            const int n_fin = work_group_reduce_add((int)hist[lid]);
            k = min(topk, n_fin);
            all = (k == n_fin);
            if (all) break;
            need = (uint)k;
        }
        nc_rs_pick(hist, pick, need);
        prefix |= pick[0] << shift;
        pmask |= 0xFFu << shift;
        need -= pick[1];
        const uint low = shift ? ((1u << shift) - 1u) : 0u;
        const int done = ((key_and ^ key_or) & low) == 0u;
        if (done) prefix |= key_and & low;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (done) break;
    }

    const uint thr = prefix;
    const int tie_take = all ? 0 : (int)need;
    const int seg = (((lim + 15) >> 4) + 15) & ~15;
    const int t_beg = min(lim, sg * seg), t_end = min(lim, t_beg + seg);
    int n_gt = 0, n_tie = 0;
    for (int t = t_beg + lane; t < t_end; t += NC_SG) {
        const float v = sr[t];
        if (v > -INFINITY) {
            const uint key = nc_ord_key(v);
            n_gt += (all || key > thr);
            n_tie += (!all && key == thr);
        }
    }
    n_gt = sub_group_reduce_add(n_gt);
    n_tie = sub_group_reduce_add(n_tie);
    if (lane == 0) { seg_cnt[0][sg] = n_gt; seg_cnt[1][sg] = n_tie; }
    barrier(CLK_LOCAL_MEM_FENCE);
    int gt_base = 0, tie_base = 0;
    for (int i = 0; i < sg; ++i) { gt_base += seg_cnt[0][i]; tie_base += seg_cnt[1][i]; }
    int written = gt_base + min(tie_base, tie_take);
    for (int t0 = t_beg; t0 < t_end; t0 += NC_SG) {
        const int t = t0 + lane;
        int is_gt = 0, is_tie = 0;
        if (t < t_end) {
            const float v = sr[t];
            if (v > -INFINITY) {
                const uint key = nc_ord_key(v);
                is_gt = (all || key > thr);
                is_tie = (!all && key == thr);
            }
        }
        const int tie_rank = tie_base + sub_group_scan_exclusive_add(is_tie);
        const int take = is_gt || (is_tie && tie_rank < tie_take);
        const int slot = written + sub_group_scan_exclusive_add(take);
        if (take) orow[slot] = t;
        written += sub_group_reduce_add(take);
        tie_base += sub_group_reduce_add(is_tie);
    }
    for (int i = k + lid; i < topk; i += 256) orow[i] = -1;
}

// Multi-slot exact radix-select top-k: row m selects over its own causal span 0..row_pos[m].
// Same arithmetic and output as nc_dsa_topk_sorted for that session alone (which the multi-WG radix path matches
// bit for bit at long context), so a batched row never depends on the other rows' lengths.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_topk_sorted_slots(
    global const float* restrict scores,  // [M, score_stride]
    global int*         restrict out_idx, // [M, topk]
    global const int*   restrict row_slot,// [M] (< 0 = padding)
    global const int*   restrict row_pos, // [M]
    const int score_stride, const int topk
) {
    const int m = (int)get_group_id(0);
    if (row_slot[m] < 0) return;
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    const int lim = row_pos[m] + 1;
    global const float* sr = scores + (long)m * score_stride;
    global int* orow = out_idx + (long)m * topk;

    if (lim <= topk) {
        for (int i = lid; i < topk; i += 256) orow[i] = (i < lim) ? i : -1;
        return;
    }

    local uint hist[256];
    local uint pick[2];
    local int seg_cnt[2][16];
    local uint key_and, key_or;

    uint prefix = 0u, pmask = 0u, need = (uint)topk;
    int k = 0, all = 0;
    for (int level = 0; level < 4; ++level) {
        const int shift = 24 - 8 * level;
        hist[lid] = 0u;
        if (lid == 0) { key_and = 0xFFFFFFFFu; key_or = 0u; }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint my_and = 0xFFFFFFFFu, my_or = 0u;
        for (int t = lid; t < lim; t += 256) {
            const float v = sr[t];
            if (v > -INFINITY) {
                const uint key = nc_ord_key(v);
                if ((key & pmask) == prefix) {
                    atomic_inc(&hist[(key >> shift) & 255u]);
                    my_and &= key;
                    my_or |= key;
                }
            }
        }
        atomic_and(&key_and, my_and);
        atomic_or(&key_or, my_or);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (level == 0) {
            const int n_fin = work_group_reduce_add((int)hist[lid]);
            k = min(topk, n_fin);
            all = (k == n_fin);
            if (all) break;
            need = (uint)k;
        }
        nc_rs_pick(hist, pick, need);
        prefix |= pick[0] << shift;
        pmask |= 0xFFu << shift;
        need -= pick[1];
        const uint low = shift ? ((1u << shift) - 1u) : 0u;
        const int done = ((key_and ^ key_or) & low) == 0u;
        if (done) prefix |= key_and & low;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (done) break;
    }

    const uint thr = prefix;
    const int tie_take = all ? 0 : (int)need;
    const int seg = (((lim + 15) >> 4) + 15) & ~15;
    const int t_beg = min(lim, sg * seg), t_end = min(lim, t_beg + seg);
    int n_gt = 0, n_tie = 0;
    for (int t = t_beg + lane; t < t_end; t += NC_SG) {
        const float v = sr[t];
        if (v > -INFINITY) {
            const uint key = nc_ord_key(v);
            n_gt += (all || key > thr);
            n_tie += (!all && key == thr);
        }
    }
    n_gt = sub_group_reduce_add(n_gt);
    n_tie = sub_group_reduce_add(n_tie);
    if (lane == 0) { seg_cnt[0][sg] = n_gt; seg_cnt[1][sg] = n_tie; }
    barrier(CLK_LOCAL_MEM_FENCE);
    int gt_base = 0, tie_base = 0;
    for (int i = 0; i < sg; ++i) { gt_base += seg_cnt[0][i]; tie_base += seg_cnt[1][i]; }
    int written = gt_base + min(tie_base, tie_take);
    for (int t0 = t_beg; t0 < t_end; t0 += NC_SG) {
        const int t = t0 + lane;
        int is_gt = 0, is_tie = 0;
        if (t < t_end) {
            const float v = sr[t];
            if (v > -INFINITY) {
                const uint key = nc_ord_key(v);
                is_gt = (all || key > thr);
                is_tie = (!all && key == thr);
            }
        }
        const int tie_rank = tie_base + sub_group_scan_exclusive_add(is_tie);
        const int take = is_gt || (is_tie && tie_rank < tie_take);
        const int slot = written + sub_group_scan_exclusive_add(take);
        if (take) orow[slot] = t;
        written += sub_group_reduce_add(take);
        tie_base += sub_group_reduce_add(is_tie);
    }
    for (int i = k + lid; i < topk; i += 256) orow[i] = -1;
}

// Multi-WG Exact 32-bit Radix Top-K for Long-Context Decode/Verify (M <= 16, seq_len >= 8192):
// Splits seq_len across 32 WGs (all 32 Xe-cores on B70!) using 3 x 11/11/10-bit passes + 2-pass WG scatter.
// Produces BIT-FOR-BIT IDENTICAL ascending-position orow[0..topk-1] as nc_dsa_topk_sorted (ndiff=0)!
// meta[m*8 + 0..5] = {prefix, pmask, need, k, all, reserved}
// Pass 0/1/2 Histogram: Grid: (32, M, 1), Local: (256, 1, 1)
// Slot batches use a fixed stride and a separate position per request or
// draft. A regular replay instead supplies the start and stride in pos_ptr.
inline int2 nc_radix_row_bounds(int m, int start, int seq_len, global const int* pos_ptr) {
    if (start == -1) return (int2)(seq_len, clamp(pos_ptr[m] + 1, 0, seq_len));
    const int sp = pos_ptr[0] >= 0 ? pos_ptr[0] : start;
    const int sl = pos_ptr[0] >= 0 ? pos_ptr[1] : seq_len;
    return (int2)(sl, min(sl, sp + m + 1));
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_topk_hist_wg(
    global const float* restrict scores, // [M, seq_len]
    global const uint*  restrict meta,   // [M, 8]
    global uint*        restrict g_hist, // [M, 2048] (must be zeroed before pass; pick zeroes it after!)
    const int start_pos, const int seq_len, const int pass,
    global const int*   restrict pos_ptr
) {
    const int w = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int2 bounds = nc_radix_row_bounds(m, start_pos, seq_len, pos_ptr);
    const int sl = bounds.x, lim = bounds.y;
    const uint prefix = (pass == 0) ? 0u : meta[m * 8 + 0];
    const uint pmask  = (pass == 0) ? 0u : meta[m * 8 + 1];
    if (pass > 0 && meta[m * 8 + 4] != 0u) return;

    const int n_bins = (pass < 2) ? 2048 : 1024;
    const int shift  = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
    const uint bmask = (uint)(n_bins - 1);

    local uint l_hist[2048];
    for (int i = lid; i < n_bins; i += 256) l_hist[i] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    const int seg = (((lim + 31) >> 5) + 15) & ~15;
    const int t_beg = min(lim, w * seg);
    const int t_end = min(lim, t_beg + seg);
    global const float* sr = scores + (long)m * sl;
    for (int t = t_beg + lid; t < t_end; t += 256) {
        const float v = sr[t];
        if (v > -INFINITY) {
            const uint key = nc_ord_key(v);
            if ((key & pmask) == prefix) {
                atomic_inc((volatile local uint*)&l_hist[(key >> shift) & bmask]);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    global uint* gh = g_hist + (long)m * 2048L;
    for (int i = lid; i < n_bins; i += 256) {
        const uint c = l_hist[i];
        if (c) atomic_add((volatile global uint*)&gh[i], c);
    }
}

// Pass 0/1/2 Pick & Zero g_hist: Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_topk_pick(
    global uint* restrict g_hist, // [M, 2048] (zeroed on exit!)
    global uint* restrict meta,   // [M, 8]: {prefix, pmask, need, k, all, 0, 0, 0}
    const int topk, const int pass
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int n_bins = (pass < 2) ? 2048 : 1024;
    const int shift  = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
    const uint bmask = (uint)(n_bins - 1);
    const int n_chunks = n_bins >> 8; // 8 for 2048, 4 for 1024
    global uint* gh = g_hist + (long)m * 2048L;
    global uint* mm = meta + m * 8;

    if (pass > 0 && mm[4] != 0u) return;

    uint reg_v[8];
    local uint chunk_sum[8];
    local uint loc_h[256];
    local uint pick[2];
    local uint win_c_slm;
    local uint need_rem_slm;

    uint total_all = 0u;
    for (int c = 0; c < n_chunks; ++c) {
        const int b = (n_chunks - 1 - c) * 256 + lid;
        const uint v = gh[b];
        gh[b] = 0u;
        reg_v[c] = v;
        const uint s = work_group_reduce_add(v);
        if (lid == 0) chunk_sum[c] = s;
        total_all += s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (pass == 0) {
        const uint k = (uint)min((uint)topk, total_all);
        const uint all = (k == total_all) ? 1u : 0u;
        if (lid == 0) {
            mm[0] = 0u;
            mm[1] = 0u;
            mm[2] = k;
            mm[3] = k;
            mm[4] = all;
        }
        if (all) return;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint need = mm[2];
    if (lid == 0) {
        uint cum = 0u;
        uint wc = (uint)(n_chunks - 1);
        need_rem_slm = need;
        for (int c = 0; c < n_chunks; ++c) {
            const uint cs = chunk_sum[c];
            if (cum + cs >= need) {
                wc = (uint)c;
                need_rem_slm = need - cum;
                break;
            }
            cum += cs;
        }
        win_c_slm = wc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int wc = (int)win_c_slm;
    loc_h[lid] = reg_v[wc];
    barrier(CLK_LOCAL_MEM_FENCE);

    nc_rs_pick(loc_h, pick, need_rem_slm);
    if (lid == 0) {
        const uint bin = (uint)(n_chunks - 1 - wc) * 256u + pick[0];
        mm[0] |= bin << shift;
        mm[1] |= bmask << shift;
        mm[2] = need_rem_slm - pick[1];
    }
}

// Pass 3: Per-WG count of (n_gt, n_tie) over contiguous slices of [0..lim).
// Grid: (32, M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_topk_wg_count(
    global const float* restrict scores, // [M, seq_len]
    global const uint*  restrict meta,   // [M, 8]
    global int*         restrict wg_cnt, // [M, 32, 2]
    const int start_pos, const int seq_len,
    global const int*   restrict pos_ptr
) {
    const int w = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int2 bounds = nc_radix_row_bounds(m, start_pos, seq_len, pos_ptr);
    const int sl = bounds.x, lim = bounds.y;
    const uint thr = meta[m * 8 + 0];
    const int all = (meta[m * 8 + 4] != 0u) ? 1 : 0;

    const int seg = (((lim + 31) >> 5) + 15) & ~15;
    const int t_beg = min(lim, w * seg);
    const int t_end = min(lim, t_beg + seg);
    global const float* sr = scores + (long)m * sl;

    int n_gt = 0, n_tie = 0;
    for (int t = t_beg + lid; t < t_end; t += 256) {
        const float v = sr[t];
        if (v > -INFINITY) {
            const uint key = nc_ord_key(v);
            n_gt += (all || key > thr);
            n_tie += (!all && key == thr);
        }
    }
    n_gt = work_group_reduce_add(n_gt);
    n_tie = work_group_reduce_add(n_tie);
    if (lid == 0) {
        wg_cnt[(m * 32 + w) * 2 + 0] = n_gt;
        wg_cnt[(m * 32 + w) * 2 + 1] = n_tie;
    }
}

// Pass 4: Exact deterministic ascending-position scatter across 32 WGs (bit-exact with nc_dsa_topk_sorted!).
// Grid: (32, M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_topk_wg_scatter(
    global const float* restrict scores, // [M, seq_len]
    global const uint*  restrict meta,   // [M, 8]
    global const int*   restrict wg_cnt, // [M, 32, 2]
    global int*         restrict out_idx,// [M, topk]
    const int start_pos, const int seq_len, const int topk,
    global const int*   restrict pos_ptr
) {
    const int w = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int2 bounds = nc_radix_row_bounds(m, start_pos, seq_len, pos_ptr);
    const int sl = bounds.x, lim = bounds.y;
    const uint thr = meta[m * 8 + 0];
    const int all = (meta[m * 8 + 4] != 0u) ? 1 : 0;
    const int tie_take = all ? 0 : (int)meta[m * 8 + 2];
    const int k = (int)meta[m * 8 + 3];

    global const float* sr = scores + (long)m * sl;
    global int* orow = out_idx + (long)m * topk;

    int wg_gt_base = 0, wg_tie_base = 0;
    for (int i = 0; i < w; ++i) {
        wg_gt_base  += wg_cnt[(m * 32 + i) * 2 + 0];
        wg_tie_base += wg_cnt[(m * 32 + i) * 2 + 1];
    }

    const int w_seg = (((lim + 31) >> 5) + 15) & ~15;
    const int w_beg = min(lim, w * w_seg);
    const int w_end = min(lim, w_beg + w_seg);
    const int w_len = w_end - w_beg;
    const int s_seg = (((w_len + 15) >> 4) + 15) & ~15;
    const int t_beg = min(w_end, w_beg + sg * s_seg);
    const int t_end = min(w_end, t_beg + s_seg);

    int n_gt = 0, n_tie = 0;
    for (int t = t_beg + lane; t < t_end; t += NC_SG) {
        const float v = sr[t];
        if (v > -INFINITY) {
            const uint key = nc_ord_key(v);
            n_gt += (all || key > thr);
            n_tie += (!all && key == thr);
        }
    }
    n_gt = sub_group_reduce_add(n_gt);
    n_tie = sub_group_reduce_add(n_tie);
    local int seg_cnt[2][16];
    if (lane == 0) { seg_cnt[0][sg] = n_gt; seg_cnt[1][sg] = n_tie; }
    barrier(CLK_LOCAL_MEM_FENCE);

    int gt_base = wg_gt_base, tie_base = wg_tie_base;
    for (int i = 0; i < sg; ++i) { gt_base += seg_cnt[0][i]; tie_base += seg_cnt[1][i]; }
    int written = gt_base + min(tie_base, tie_take);

    for (int t0 = t_beg; t0 < t_end; t0 += NC_SG) {
        const int t = t0 + lane;
        int is_gt = 0, is_tie = 0;
        if (t < t_end) {
            const float v = sr[t];
            if (v > -INFINITY) {
                const uint key = nc_ord_key(v);
                is_gt = (all || key > thr);
                is_tie = (!all && key == thr);
            }
        }
        const int tie_rank = tie_base + sub_group_scan_exclusive_add(is_tie);
        const int take = is_gt || (is_tie && tie_rank < tie_take);
        const int slot = written + sub_group_scan_exclusive_add(take);
        if (take) orow[slot] = t;
        written += sub_group_reduce_add(take);
        tie_base += sub_group_reduce_add(is_tie);
    }

    if (w == 0) {
        for (int i = k + lid; i < topk; i += 256) orow[i] = -1;
    }
}

// Exact 2-stage Block-Max Radix Top-K for Long-Context Prefill & Decode (bit-for-bit identical to nc_dsa_topk_sorted!):
// Stage 1: Exact 4-level radix select over 8-key block_max[m, 0..nb-1] (8x smaller, fits L2) finds T_tile = K-th block_max.
//          Proof: >= K disjoint blocks have max >= T_tile => >= K keys have score >= T_tile => any block with max < T_tile
//          has zero keys in top-K (not even tie-breakers).
// Stage 2: Compact surviving blocks (typically ~2048 blocks = 16K keys even at 256K-1M!) in ascending order into SLM
//          and run exact 4-level radix + count + scatter using 8-bank SLM histograms (eliminates Pass-0 atomic stalls!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_topk_blockmax(
    global const float* restrict scores,    // [M, sl]
    global const float* restrict block_max, // [M, ceil(sl/8)]
    global int*         restrict out_idx,   // [M, topk]
    const int start_pos, const int seq_len, const int topk,
    global const int*   restrict pos_ptr
) {
    const int sp = (pos_ptr[0] >= 0) ? pos_ptr[0] : start_pos;
    const int sl = (pos_ptr[0] >= 0) ? pos_ptr[1] : seq_len;
    const int n_blocks = (sl + 7) >> 3;
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int bank = sg & 7;

    const int lim = min(sl, sp + m + 1);
    global const float* sr = scores + (long)m * sl;
    global const float* bm = block_max + (long)m * n_blocks;
    global int* orow = out_idx + (long)m * topk;

    if (lim <= topk) {
        for (int i = lid; i < topk; i += 256) orow[i] = (i < lim) ? i : -1;
        return;
    }

    local uint hist[8][256];
    local uint pick[2];
    local int  seg_cnt[2][16];
    local uint key_and, key_or;
    local int  surv[4096];

    const int nb = (lim + 7) >> 3;
    int use_surv = 0;
    int n_surv = 0;

    // Stage 1: Block-max pruning when nb > topk (e.g. lim > 16384 for topk=2048).
    if (nb > topk) {
        uint b_prefix = 0u, b_pmask = 0u, b_need = (uint)topk;
        int b_all = 0, b_empty = 0;
        for (int level = 0; level < 4; ++level) {
            const int shift = 24 - 8 * level;
            #pragma unroll
            for (int b = 0; b < 8; ++b) hist[b][lid] = 0u;
            if (lid == 0) { key_and = 0xFFFFFFFFu; key_or = 0u; }
            barrier(CLK_LOCAL_MEM_FENCE);
            uint my_and = 0xFFFFFFFFu, my_or = 0u;
            for (int bi = lid; bi < nb; bi += 256) {
                const float v = bm[bi];
                if (v > -INFINITY) {
                    const uint key = nc_ord_key(v);
                    if ((key & b_pmask) == b_prefix) {
                        atomic_inc(&hist[bank][(key >> shift) & 255u]);
                        my_and &= key;
                        my_or |= key;
                    }
                }
            }
            atomic_and(&key_and, my_and);
            atomic_or(&key_or, my_or);
            barrier(CLK_LOCAL_MEM_FENCE);
            const uint hsum = hist[0][lid] + hist[1][lid] + hist[2][lid] + hist[3][lid]
                            + hist[4][lid] + hist[5][lid] + hist[6][lid] + hist[7][lid];
            barrier(CLK_LOCAL_MEM_FENCE);
            hist[0][lid] = hsum;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (level == 0) {
                const int n_fin_b = work_group_reduce_add((int)hsum);
                if (n_fin_b == 0) { b_empty = 1; break; }
                if (n_fin_b <= topk) { b_all = 1; break; }
                b_need = (uint)topk;
            }
            nc_rs_pick(hist[0], pick, b_need);
            b_prefix |= pick[0] << shift;
            b_pmask |= 0xFFu << shift;
            b_need -= pick[1];
            const uint low = shift ? ((1u << shift) - 1u) : 0u;
            const int done = ((key_and ^ key_or) & low) == 0u;
            if (done) b_prefix |= key_and & low;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (done) break;
        }
        if (b_empty) {
            for (int i = lid; i < topk; i += 256) orow[i] = -1;
            return;
        }
        const uint t_tile = b_prefix;
        const int b_seg = (((nb + 15) >> 4) + 15) & ~15;
        const int b_beg = min(nb, sg * b_seg);
        const int b_end = min(nb, b_beg + b_seg);
        int my_s = 0;
        for (int bi = b_beg + lane; bi < b_end; bi += NC_SG) {
            const float v = bm[bi];
            if (v > -INFINITY && (b_all || nc_ord_key(v) >= t_tile)) ++my_s;
        }
        my_s = sub_group_reduce_add(my_s);
        if (lane == 0) seg_cnt[0][sg] = my_s;
        barrier(CLK_LOCAL_MEM_FENCE);
        int s_base = 0, total_surv = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int c = seg_cnt[0][i];
            if (i < sg) s_base += c;
            total_surv += c;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (total_surv <= 4096) {
            int cur = s_base;
            for (int bi0 = b_beg; bi0 < b_end; bi0 += NC_SG) {
                const int bi = bi0 + lane;
                int keep = 0;
                if (bi < b_end) {
                    const float v = bm[bi];
                    keep = (v > -INFINITY && (b_all || nc_ord_key(v) >= t_tile)) ? 1 : 0;
                }
                const int pos = cur + sub_group_scan_exclusive_add(keep);
                if (keep) surv[pos] = bi;
                cur += sub_group_reduce_add(keep);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            use_surv = 1;
            n_surv = total_surv;
        }
    }

    // Stage 2: Exact 4-level radix select over surviving blocks (or full [0, lim) fallback).
    uint prefix = 0u, pmask = 0u, need = (uint)topk;
    int k = 0, all = 0;
    const int cand_n = use_surv ? (n_surv << 3) : lim;
    for (int level = 0; level < 4; ++level) {
        const int shift = 24 - 8 * level;
        #pragma unroll
        for (int b = 0; b < 8; ++b) hist[b][lid] = 0u;
        if (lid == 0) { key_and = 0xFFFFFFFFu; key_or = 0u; }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint my_and = 0xFFFFFFFFu, my_or = 0u;
        if (use_surv) {
            for (int i = lid; i < cand_n; i += 256) {
                const int t = (surv[i >> 3] << 3) + (i & 7);
                if (t < lim) {
                    const float v = sr[t];
                    if (v > -INFINITY) {
                        const uint key = nc_ord_key(v);
                        if ((key & pmask) == prefix) {
                            atomic_inc(&hist[bank][(key >> shift) & 255u]);
                            my_and &= key;
                            my_or |= key;
                        }
                    }
                }
            }
        } else {
            for (int t = lid; t < lim; t += 256) {
                const float v = sr[t];
                if (v > -INFINITY) {
                    const uint key = nc_ord_key(v);
                    if ((key & pmask) == prefix) {
                        atomic_inc(&hist[bank][(key >> shift) & 255u]);
                        my_and &= key;
                        my_or |= key;
                    }
                }
            }
        }
        atomic_and(&key_and, my_and);
        atomic_or(&key_or, my_or);
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint hsum = hist[0][lid] + hist[1][lid] + hist[2][lid] + hist[3][lid]
                        + hist[4][lid] + hist[5][lid] + hist[6][lid] + hist[7][lid];
        barrier(CLK_LOCAL_MEM_FENCE);
        hist[0][lid] = hsum;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (level == 0) {
            const int n_fin = work_group_reduce_add((int)hsum);
            k = min(topk, n_fin);
            all = (k == n_fin);
            if (all) break;
            need = (uint)k;
        }
        nc_rs_pick(hist[0], pick, need);
        prefix |= pick[0] << shift;
        pmask |= 0xFFu << shift;
        need -= pick[1];
        const uint low = shift ? ((1u << shift) - 1u) : 0u;
        const int done = ((key_and ^ key_or) & low) == 0u;
        if (done) prefix |= key_and & low;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (done) break;
    }

    const uint thr = prefix;
    const int tie_take = all ? 0 : (int)need;

    if (use_surv) {
        const int sb_seg = (n_surv + 15) >> 4;
        const int bi_beg = min(n_surv, sg * sb_seg);
        const int bi_end = min(n_surv, bi_beg + sb_seg);
        int n_gt = 0, n_tie = 0;
        for (int bi = bi_beg; bi < bi_end; bi += 2) {
            const int b_idx = bi + (lane >> 3);
            if (b_idx < bi_end) {
                const int t = (surv[b_idx] << 3) + (lane & 7);
                if (t < lim) {
                    const float v = sr[t];
                    if (v > -INFINITY) {
                        const uint key = nc_ord_key(v);
                        n_gt += (all || key > thr);
                        n_tie += (!all && key == thr);
                    }
                }
            }
        }
        n_gt = sub_group_reduce_add(n_gt);
        n_tie = sub_group_reduce_add(n_tie);
        if (lane == 0) { seg_cnt[0][sg] = n_gt; seg_cnt[1][sg] = n_tie; }
        barrier(CLK_LOCAL_MEM_FENCE);
        int gt_base = 0, tie_base = 0;
        for (int i = 0; i < sg; ++i) { gt_base += seg_cnt[0][i]; tie_base += seg_cnt[1][i]; }
        int written = gt_base + min(tie_base, tie_take);
        for (int bi = bi_beg; bi < bi_end; bi += 2) {
            const int b_idx = bi + (lane >> 3);
            int t = lim, is_gt = 0, is_tie = 0;
            if (b_idx < bi_end) {
                t = (surv[b_idx] << 3) + (lane & 7);
                if (t < lim) {
                    const float v = sr[t];
                    if (v > -INFINITY) {
                        const uint key = nc_ord_key(v);
                        is_gt = (all || key > thr);
                        is_tie = (!all && key == thr);
                    }
                }
            }
            const int tie_rank = tie_base + sub_group_scan_exclusive_add(is_tie);
            const int take = is_gt || (is_tie && tie_rank < tie_take);
            const int slot = written + sub_group_scan_exclusive_add(take);
            if (take) orow[slot] = t;
            written += sub_group_reduce_add(take);
            tie_base += sub_group_reduce_add(is_tie);
        }
    } else {
        const int seg = (((lim + 15) >> 4) + 15) & ~15;
        const int t_beg = min(lim, sg * seg), t_end = min(lim, t_beg + seg);
        int n_gt = 0, n_tie = 0;
        for (int t = t_beg + lane; t < t_end; t += NC_SG) {
            const float v = sr[t];
            if (v > -INFINITY) {
                const uint key = nc_ord_key(v);
                n_gt += (all || key > thr);
                n_tie += (!all && key == thr);
            }
        }
        n_gt = sub_group_reduce_add(n_gt);
        n_tie = sub_group_reduce_add(n_tie);
        if (lane == 0) { seg_cnt[0][sg] = n_gt; seg_cnt[1][sg] = n_tie; }
        barrier(CLK_LOCAL_MEM_FENCE);
        int gt_base = 0, tie_base = 0;
        for (int i = 0; i < sg; ++i) { gt_base += seg_cnt[0][i]; tie_base += seg_cnt[1][i]; }
        int written = gt_base + min(tie_base, tie_take);
        for (int t0 = t_beg; t0 < t_end; t0 += NC_SG) {
            const int t = t0 + lane;
            int is_gt = 0, is_tie = 0;
            if (t < t_end) {
                const float v = sr[t];
                if (v > -INFINITY) {
                    const uint key = nc_ord_key(v);
                    is_gt = (all || key > thr);
                    is_tie = (!all && key == thr);
                }
            }
            const int tie_rank = tie_base + sub_group_scan_exclusive_add(is_tie);
            const int take = is_gt || (is_tie && tie_rank < tie_take);
            const int slot = written + sub_group_scan_exclusive_add(take);
            if (take) orow[slot] = t;
            written += sub_group_reduce_add(take);
            tie_base += sub_group_reduce_add(is_tie);
        }
    }
    for (int i = k + lid; i < topk; i += 256) orow[i] = -1;
}

// Zero-barrier Subgroup DSA Sparse/Dense MQA Attention (head_dim=256, n_kv_heads=1, FP8 528B KV rows).
// 1 subgroup (16 lanes) owns 1 head (16 D-elements/lane = 4 x uint4/uchar4); 4 subgroups = 4 heads/WG!
// ZERO workgroup barriers inside the key loop -> 10x+ faster at 2048 sparse keys!
// Grid: (ceil(n_heads / 4), M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_fp8_bf16(
    global const ushort* restrict q_bf16,    // [M, q_stride] BF16 (head h at h*256)
    global const uchar*  restrict kv_cache,  // [max_seq, 528]
    global const int*    restrict topk_idx,  // [M, topk] (unused when is_sparse==0)
    global ushort*       restrict out_bf16,  // [M, n_heads * 256]
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale, const uint kv_blk
) {
    const int h = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id(); // 0..15 -> 16 D-cols: d = lane*16 .. lane*16+15
    if (h >= n_heads) return;
    const int d0 = lane * 16;
    const int grp = lane >> 3; // 0 for d<128 (lanes 0..7), 1 for d>=128 (lanes 8..15)

    global const uint4* qp = (global const uint4*)(q_bf16 + (long)m * q_stride + (long)h * 256L + d0);
    ushort8 qb0 = as_ushort8(qp[0]);
    ushort8 qb1 = as_ushort8(qp[1]);
    float8 q0 = (float8)(nc_bf2f(qb0.s0), nc_bf2f(qb0.s1), nc_bf2f(qb0.s2), nc_bf2f(qb0.s3),
                         nc_bf2f(qb0.s4), nc_bf2f(qb0.s5), nc_bf2f(qb0.s6), nc_bf2f(qb0.s7)) * scale;
    float8 q1 = (float8)(nc_bf2f(qb1.s0), nc_bf2f(qb1.s1), nc_bf2f(qb1.s2), nc_bf2f(qb1.s3),
                         nc_bf2f(qb1.s4), nc_bf2f(qb1.s5), nc_bf2f(qb1.s6), nc_bf2f(qb1.s7)) * scale;

    const int n_steps = is_sparse ? topk : (start_pos + m + 1);
    float emax = -INFINITY;
    float esum = 0.0f;
    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);

    for (int i = 0; i < n_steps; ++i) {
        int pos = is_sparse ? topk_idx[(long)m * topk + i] : i;
        if (pos < 0) continue;
        global const uchar* row = kv_cache + nc_kv_off(pos, kv_blk, 528u);
        global const float* scales = (global const float*)(row + 512);
        float ksc = scales[grp] * 256.0f;
        uint4 kq = *(global const uint4*)(row + d0);
        float dot = (q0.s0*nc_e4m3_raw(kq.x & 255u)        + q0.s1*nc_e4m3_raw((kq.x >> 8) & 255u)
                   + q0.s2*nc_e4m3_raw((kq.x >> 16) & 255u)+ q0.s3*nc_e4m3_raw((kq.x >> 24) & 255u)
                   + q0.s4*nc_e4m3_raw(kq.y & 255u)        + q0.s5*nc_e4m3_raw((kq.y >> 8) & 255u)
                   + q0.s6*nc_e4m3_raw((kq.y >> 16) & 255u)+ q0.s7*nc_e4m3_raw((kq.y >> 24) & 255u)
                   + q1.s0*nc_e4m3_raw(kq.z & 255u)        + q1.s1*nc_e4m3_raw((kq.z >> 8) & 255u)
                   + q1.s2*nc_e4m3_raw((kq.z >> 16) & 255u)+ q1.s3*nc_e4m3_raw((kq.z >> 24) & 255u)
                   + q1.s4*nc_e4m3_raw(kq.w & 255u)        + q1.s5*nc_e4m3_raw((kq.w >> 8) & 255u)
                   + q1.s6*nc_e4m3_raw((kq.w >> 16) & 255u)+ q1.s7*nc_e4m3_raw((kq.w >> 24) & 255u)) * ksc;
        float score = sub_group_reduce_add(dot);

        float nmax = fmax(emax, score);
        float corr = (emax == -INFINITY) ? 0.0f : exp(emax - nmax);
        float p = exp(score - nmax);
        esum = esum * corr + p;
        emax = nmax;

        float vsc = scales[2 + grp] * (p * 256.0f);
        uint4 vq = *(global const uint4*)(row + 256 + d0);
        float8 vf0 = (float8)(nc_e4m3_raw(vq.x & 255u),        nc_e4m3_raw((vq.x >> 8) & 255u),
                              nc_e4m3_raw((vq.x >> 16) & 255u),nc_e4m3_raw((vq.x >> 24) & 255u),
                              nc_e4m3_raw(vq.y & 255u),        nc_e4m3_raw((vq.y >> 8) & 255u),
                              nc_e4m3_raw((vq.y >> 16) & 255u),nc_e4m3_raw((vq.y >> 24) & 255u));
        float8 vf1 = (float8)(nc_e4m3_raw(vq.z & 255u),        nc_e4m3_raw((vq.z >> 8) & 255u),
                              nc_e4m3_raw((vq.z >> 16) & 255u),nc_e4m3_raw((vq.z >> 24) & 255u),
                              nc_e4m3_raw(vq.w & 255u),        nc_e4m3_raw((vq.w >> 8) & 255u),
                              nc_e4m3_raw((vq.w >> 16) & 255u),nc_e4m3_raw((vq.w >> 24) & 255u));
        a0 = a0 * corr + vf0 * vsc;
        a1 = a1 * corr + vf1 * vsc;
    }

    float inv = (esum > 0.0f) ? (1.0f / esum) : 0.0f;
    a0 *= inv; a1 *= inv;
    global ushort* dst = out_bf16 + (long)m * (n_heads * 256L) + (long)h * 256L + d0;
    dst[0]=nc_f2bf(a0.s0); dst[1]=nc_f2bf(a0.s1); dst[2]=nc_f2bf(a0.s2); dst[3]=nc_f2bf(a0.s3);
    dst[4]=nc_f2bf(a0.s4); dst[5]=nc_f2bf(a0.s5); dst[6]=nc_f2bf(a0.s6); dst[7]=nc_f2bf(a0.s7);
    dst[8]=nc_f2bf(a1.s0); dst[9]=nc_f2bf(a1.s1); dst[10]=nc_f2bf(a1.s2); dst[11]=nc_f2bf(a1.s3);
    dst[12]=nc_f2bf(a1.s4); dst[13]=nc_f2bf(a1.s5); dst[14]=nc_f2bf(a1.s6); dst[15]=nc_f2bf(a1.s7);
}

// Zero-barrier Subgroup MQA Attention for MTP's BF16 KV cache ([max_seq, 512] BF16).
// Grid: (ceil(n_heads / 4), M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_bf16_bf16(
    global const ushort* restrict q_bf16,
    global const ushort* restrict kv_cache, // [max_seq, 512] BF16
    global const int*    restrict topk_idx,
    global ushort*       restrict out_bf16,
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale, const uint kv_blk
) {
    const int h = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (h >= n_heads) return;
    const int d0 = lane * 16;

    global const uint4* qp = (global const uint4*)(q_bf16 + (long)m * q_stride + (long)h * 256L + d0);
    ushort8 qb0 = as_ushort8(qp[0]);
    ushort8 qb1 = as_ushort8(qp[1]);
    float8 q0 = (float8)(nc_bf2f(qb0.s0), nc_bf2f(qb0.s1), nc_bf2f(qb0.s2), nc_bf2f(qb0.s3),
                         nc_bf2f(qb0.s4), nc_bf2f(qb0.s5), nc_bf2f(qb0.s6), nc_bf2f(qb0.s7)) * scale;
    float8 q1 = (float8)(nc_bf2f(qb1.s0), nc_bf2f(qb1.s1), nc_bf2f(qb1.s2), nc_bf2f(qb1.s3),
                         nc_bf2f(qb1.s4), nc_bf2f(qb1.s5), nc_bf2f(qb1.s6), nc_bf2f(qb1.s7)) * scale;

    const int n_steps = is_sparse ? topk : (start_pos + m + 1);
    float emax = -INFINITY;
    float esum = 0.0f;
    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);

    for (int i = 0; i < n_steps; ++i) {
        int pos = is_sparse ? topk_idx[(long)m * topk + i] : i;
        if (pos < 0) continue;
        global const ushort* row = (global const ushort*)((global const uchar*)kv_cache + nc_kv_off(pos, kv_blk, 1024u));
        global const uint4* kp = (global const uint4*)(row + d0);
        ushort8 k0 = as_ushort8(kp[0]);
        ushort8 k1 = as_ushort8(kp[1]);
        float dot = q0.s0*nc_bf2f(k0.s0) + q0.s1*nc_bf2f(k0.s1) + q0.s2*nc_bf2f(k0.s2) + q0.s3*nc_bf2f(k0.s3)
                  + q0.s4*nc_bf2f(k0.s4) + q0.s5*nc_bf2f(k0.s5) + q0.s6*nc_bf2f(k0.s6) + q0.s7*nc_bf2f(k0.s7)
                  + q1.s0*nc_bf2f(k1.s0) + q1.s1*nc_bf2f(k1.s1) + q1.s2*nc_bf2f(k1.s2) + q1.s3*nc_bf2f(k1.s3)
                  + q1.s4*nc_bf2f(k1.s4) + q1.s5*nc_bf2f(k1.s5) + q1.s6*nc_bf2f(k1.s6) + q1.s7*nc_bf2f(k1.s7);
        float score = sub_group_reduce_add(dot);

        float nmax = fmax(emax, score);
        float corr = (emax == -INFINITY) ? 0.0f : exp(emax - nmax);
        float p = exp(score - nmax);
        esum = esum * corr + p;
        emax = nmax;

        global const uint4* vp = (global const uint4*)(row + 256 + d0);
        ushort8 v0 = as_ushort8(vp[0]);
        ushort8 v1 = as_ushort8(vp[1]);
        a0 = a0 * corr + (float8)(nc_bf2f(v0.s0), nc_bf2f(v0.s1), nc_bf2f(v0.s2), nc_bf2f(v0.s3),
                                  nc_bf2f(v0.s4), nc_bf2f(v0.s5), nc_bf2f(v0.s6), nc_bf2f(v0.s7)) * p;
        a1 = a1 * corr + (float8)(nc_bf2f(v1.s0), nc_bf2f(v1.s1), nc_bf2f(v1.s2), nc_bf2f(v1.s3),
                                  nc_bf2f(v1.s4), nc_bf2f(v1.s5), nc_bf2f(v1.s6), nc_bf2f(v1.s7)) * p;
    }

    float inv = (esum > 0.0f) ? (1.0f / esum) : 0.0f;
    a0 *= inv; a1 *= inv;
    global ushort* dst = out_bf16 + (long)m * (n_heads * 256L) + (long)h * 256L + d0;
    dst[0]=nc_f2bf(a0.s0); dst[1]=nc_f2bf(a0.s1); dst[2]=nc_f2bf(a0.s2); dst[3]=nc_f2bf(a0.s3);
    dst[4]=nc_f2bf(a0.s4); dst[5]=nc_f2bf(a0.s5); dst[6]=nc_f2bf(a0.s6); dst[7]=nc_f2bf(a0.s7);
    dst[8]=nc_f2bf(a1.s0); dst[9]=nc_f2bf(a1.s1); dst[10]=nc_f2bf(a1.s2); dst[11]=nc_f2bf(a1.s3);
    dst[12]=nc_f2bf(a1.s4); dst[13]=nc_f2bf(a1.s5); dst[14]=nc_f2bf(a1.s6); dst[15]=nc_f2bf(a1.s7);
}

// SIMD Split-K FlashDecoding for DSA FP8 MQA Attention (8 heads/WG Local=128 -> all 8 TP2 heads share 1 L1 cacheline of KV!).
// Uses SIMD nc_e4m3_u32x2_to_f8 (4 calls/key instead of 32 scalar ops!) + fixed 64-key chunks (100% M-invariant ndiff=0!).
// Grid: (ceil(n_heads / 4), M, n_splits), Local: (64, 1, 1)  [32-key chunks -> 4x WG occupancy!]
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_fp8_splitk(
    global const ushort* restrict q_bf16,
    global const uchar*  restrict kv_cache,
    global const int*    restrict topk_idx,
    global float*        restrict part_max,  // [M, n_heads, n_splits]
    global float*        restrict part_sum,  // [M, n_heads, n_splits]
    global float*        restrict part_out,  // [M, n_heads, n_splits, 256]
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale, const int n_splits,
    global const int*    restrict pos_ptr,
    const uint kv_blk
) {
    const int sp = (pos_ptr[0] >= 0) ? pos_ptr[0] : start_pos;
    const int h = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m = (int)get_group_id(1);
    const int s = (int)get_group_id(2);
    const int lane = (int)get_sub_group_local_id();
    if (h >= n_heads) return;

    const int n_steps = is_sparse ? topk : (sp + m + 1);
    const int i0 = s * 32;
    const int i1 = min(n_steps, i0 + 32);
    const long slot = ((long)m * n_heads + h) * n_splits + s;
    const int d0 = lane * 16;

    if (i0 >= i1) {
        if (lane == 0) { part_max[slot] = -INFINITY; part_sum[slot] = 0.0f; }
        return;
    }

    const int grp = lane >> 3;
    global const uint4* qp = (global const uint4*)(q_bf16 + (long)m * q_stride + (long)h * 256L + d0);
    ushort8 qb0 = as_ushort8(qp[0]);
    ushort8 qb1 = as_ushort8(qp[1]);
    float8 q0 = (float8)(nc_bf2f(qb0.s0), nc_bf2f(qb0.s1), nc_bf2f(qb0.s2), nc_bf2f(qb0.s3),
                         nc_bf2f(qb0.s4), nc_bf2f(qb0.s5), nc_bf2f(qb0.s6), nc_bf2f(qb0.s7)) * scale;
    float8 q1 = (float8)(nc_bf2f(qb1.s0), nc_bf2f(qb1.s1), nc_bf2f(qb1.s2), nc_bf2f(qb1.s3),
                         nc_bf2f(qb1.s4), nc_bf2f(qb1.s5), nc_bf2f(qb1.s6), nc_bf2f(qb1.s7)) * scale;

    float emax = -INFINITY;
    float esum = 0.0f;
    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);

    for (int i = i0; i < i1; ++i) {
        int pos = is_sparse ? topk_idx[(long)m * topk + i] : i;
        if (pos < 0) continue;
        global const uchar* row = kv_cache + nc_kv_off(pos, kv_blk, 528u);
        global const float* scales = (global const float*)(row + 512);
        const float ksc = scales[grp] * 256.0f;
        const uint4 kq = *(global const uint4*)(row + d0);
        const float8 p = q0 * nc_e4m3_u32x2_to_f8(kq.x, kq.y) + q1 * nc_e4m3_u32x2_to_f8(kq.z, kq.w);
        const float dot = ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * ksc;
        const float score = sub_group_reduce_add(dot);

        const float nmax = fmax(emax, score);
        const float corr = (emax == -INFINITY) ? 0.0f : exp(emax - nmax);
        const float pv = exp(score - nmax);
        esum = esum * corr + pv;
        emax = nmax;

        const float vsc = scales[2 + grp] * (pv * 256.0f);
        const uint4 vq = *(global const uint4*)(row + 256 + d0);
        a0 = a0 * corr + nc_e4m3_u32x2_to_f8(vq.x, vq.y) * vsc;
        a1 = a1 * corr + nc_e4m3_u32x2_to_f8(vq.z, vq.w) * vsc;
    }

    if (lane == 0) { part_max[slot] = emax; part_sum[slot] = esum; }
    global float* dst = part_out + slot * 256L + d0;
    vstore8(a0, 0, dst);
    vstore8(a1, 0, dst + 8);
}

// Multi-slot split-K FlashDecoding for DSA FP8 MQA: row m attends session row_slot[m]'s cache, dense over
// 0..row_pos[m] or sparse over its own top-k once row_pos[m] + 1 > topk. Same arithmetic as
// nc_dsa_mqa_attn_fp8_splitk for that session alone. n_splits is the batch maximum: splits past a row's own span
// write (max = -inf, sum = 0), which nc_dsa_mqa_splitk_reduce skips, so the reduced row is bit-identical to the
// row reduced with its own n_splits. Grid: (ceil(n_heads / 4), M, n_splits), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_fp8_splitk_slots(
    global const ushort* restrict q_bf16,
    global const ulong*  restrict kv_tab,    // [n_slots] -> slot KV [max_seq, 528]
    global const int*    restrict topk_idx,  // [M, topk] (read only by sparse rows)
    global float*        restrict part_max,  // [M, n_heads, n_splits]
    global float*        restrict part_sum,  // [M, n_heads, n_splits]
    global float*        restrict part_out,  // [M, n_heads, n_splits, 256]
    global const int*    restrict row_slot,  // [M] (< 0 = padding)
    global const int*    restrict row_pos,   // [M]
    const int n_heads, const int q_stride,
    const int topk, const int has_indexer, const float scale, const int n_splits, const uint kv_blk
) {
    const int h = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m = (int)get_group_id(1);
    const int s = (int)get_group_id(2);
    const int lane = (int)get_sub_group_local_id();
    if (h >= n_heads) return;

    const int slot_id = row_slot[m];
    const int is_sparse = (slot_id >= 0) && has_indexer && (row_pos[m] + 1 > topk);
    const int n_steps = (slot_id < 0) ? 0 : (is_sparse ? topk : (row_pos[m] + 1));
    global const uchar* kv_cache = (global const uchar*)kv_tab[max(slot_id, 0)];
    const int i0 = s * 32;
    const int i1 = min(n_steps, i0 + 32);
    const long slot = ((long)m * n_heads + h) * n_splits + s;
    const int d0 = lane * 16;

    if (i0 >= i1) {
        if (lane == 0) { part_max[slot] = -INFINITY; part_sum[slot] = 0.0f; }
        return;
    }

    const int grp = lane >> 3;
    global const uint4* qp = (global const uint4*)(q_bf16 + (long)m * q_stride + (long)h * 256L + d0);
    ushort8 qb0 = as_ushort8(qp[0]);
    ushort8 qb1 = as_ushort8(qp[1]);
    float8 q0 = (float8)(nc_bf2f(qb0.s0), nc_bf2f(qb0.s1), nc_bf2f(qb0.s2), nc_bf2f(qb0.s3),
                         nc_bf2f(qb0.s4), nc_bf2f(qb0.s5), nc_bf2f(qb0.s6), nc_bf2f(qb0.s7)) * scale;
    float8 q1 = (float8)(nc_bf2f(qb1.s0), nc_bf2f(qb1.s1), nc_bf2f(qb1.s2), nc_bf2f(qb1.s3),
                         nc_bf2f(qb1.s4), nc_bf2f(qb1.s5), nc_bf2f(qb1.s6), nc_bf2f(qb1.s7)) * scale;

    float emax = -INFINITY;
    float esum = 0.0f;
    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);

    for (int i = i0; i < i1; ++i) {
        int pos = is_sparse ? topk_idx[(long)m * topk + i] : i;
        if (pos < 0) continue;
        global const uchar* row = kv_cache + nc_kv_off(pos, kv_blk, 528u);
        global const float* scales = (global const float*)(row + 512);
        const float ksc = scales[grp] * 256.0f;
        const uint4 kq = *(global const uint4*)(row + d0);
        const float8 p = q0 * nc_e4m3_u32x2_to_f8(kq.x, kq.y) + q1 * nc_e4m3_u32x2_to_f8(kq.z, kq.w);
        const float dot = ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * ksc;
        const float score = sub_group_reduce_add(dot);

        const float nmax = fmax(emax, score);
        const float corr = (emax == -INFINITY) ? 0.0f : exp(emax - nmax);
        const float pv = exp(score - nmax);
        esum = esum * corr + pv;
        emax = nmax;

        const float vsc = scales[2 + grp] * (pv * 256.0f);
        const uint4 vq = *(global const uint4*)(row + 256 + d0);
        a0 = a0 * corr + nc_e4m3_u32x2_to_f8(vq.x, vq.y) * vsc;
        a1 = a1 * corr + nc_e4m3_u32x2_to_f8(vq.z, vq.w) * vsc;
    }

    if (lane == 0) { part_max[slot] = emax; part_sum[slot] = esum; }
    global float* dst = part_out + slot * 256L + d0;
    vstore8(a0, 0, dst);
    vstore8(a1, 0, dst + 8);
}

// Split-K FlashDecoding for MTP BF16 MQA Attention (fixed 64-key chunks -> 100% M-invariant ndiff=0!).
// Grid: (ceil(n_heads / 4), M, n_splits), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_bf16_splitk(
    global const ushort* restrict q_bf16,
    global const ushort* restrict kv_cache,
    global const int*    restrict topk_idx,
    global float*        restrict part_max,
    global float*        restrict part_sum,
    global float*        restrict part_out,
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale, const int n_splits,
    global const int*    restrict pos_ptr,
    const uint kv_blk
) {
    const int sp = (pos_ptr[0] >= 0) ? pos_ptr[0] : start_pos;
    const int h = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m = (int)get_group_id(1);
    const int s = (int)get_group_id(2);
    const int lane = (int)get_sub_group_local_id();
    if (h >= n_heads) return;

    const int n_steps = is_sparse ? topk : (sp + m + 1);
    const int i0 = s * 32;
    const int i1 = min(n_steps, i0 + 32);
    const long slot = ((long)m * n_heads + h) * n_splits + s;
    const int d0 = lane * 16;

    if (i0 >= i1) {
        if (lane == 0) { part_max[slot] = -INFINITY; part_sum[slot] = 0.0f; }
        return;
    }

    global const uint4* qp = (global const uint4*)(q_bf16 + (long)m * q_stride + (long)h * 256L + d0);
    ushort8 qb0 = as_ushort8(qp[0]);
    ushort8 qb1 = as_ushort8(qp[1]);
    float8 q0 = (float8)(nc_bf2f(qb0.s0), nc_bf2f(qb0.s1), nc_bf2f(qb0.s2), nc_bf2f(qb0.s3),
                         nc_bf2f(qb0.s4), nc_bf2f(qb0.s5), nc_bf2f(qb0.s6), nc_bf2f(qb0.s7)) * scale;
    float8 q1 = (float8)(nc_bf2f(qb1.s0), nc_bf2f(qb1.s1), nc_bf2f(qb1.s2), nc_bf2f(qb1.s3),
                         nc_bf2f(qb1.s4), nc_bf2f(qb1.s5), nc_bf2f(qb1.s6), nc_bf2f(qb1.s7)) * scale;

    float emax = -INFINITY;
    float esum = 0.0f;
    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);

    for (int i = i0; i < i1; ++i) {
        int pos = is_sparse ? topk_idx[(long)m * topk + i] : i;
        if (pos < 0) continue;
        global const ushort* row = (global const ushort*)((global const uchar*)kv_cache + nc_kv_off(pos, kv_blk, 1024u));
        global const uint4* kp = (global const uint4*)(row + d0);
        ushort8 k0 = as_ushort8(kp[0]);
        ushort8 k1 = as_ushort8(kp[1]);
        float dot = q0.s0*nc_bf2f(k0.s0) + q0.s1*nc_bf2f(k0.s1) + q0.s2*nc_bf2f(k0.s2) + q0.s3*nc_bf2f(k0.s3)
                  + q0.s4*nc_bf2f(k0.s4) + q0.s5*nc_bf2f(k0.s5) + q0.s6*nc_bf2f(k0.s6) + q0.s7*nc_bf2f(k0.s7)
                  + q1.s0*nc_bf2f(k1.s0) + q1.s1*nc_bf2f(k1.s1) + q1.s2*nc_bf2f(k1.s2) + q1.s3*nc_bf2f(k1.s3)
                  + q1.s4*nc_bf2f(k1.s4) + q1.s5*nc_bf2f(k1.s5) + q1.s6*nc_bf2f(k1.s6) + q1.s7*nc_bf2f(k1.s7);
        float score = sub_group_reduce_add(dot);

        float nmax = fmax(emax, score);
        float corr = (emax == -INFINITY) ? 0.0f : exp(emax - nmax);
        float p = exp(score - nmax);
        esum = esum * corr + p;
        emax = nmax;

        global const uint4* vp = (global const uint4*)(row + 256 + d0);
        ushort8 v0 = as_ushort8(vp[0]);
        ushort8 v1 = as_ushort8(vp[1]);
        a0 = a0 * corr + (float8)(nc_bf2f(v0.s0), nc_bf2f(v0.s1), nc_bf2f(v0.s2), nc_bf2f(v0.s3),
                                  nc_bf2f(v0.s4), nc_bf2f(v0.s5), nc_bf2f(v0.s6), nc_bf2f(v0.s7)) * p;
        a1 = a1 * corr + (float8)(nc_bf2f(v1.s0), nc_bf2f(v1.s1), nc_bf2f(v1.s2), nc_bf2f(v1.s3),
                                  nc_bf2f(v1.s4), nc_bf2f(v1.s5), nc_bf2f(v1.s6), nc_bf2f(v1.s7)) * p;
    }

    if (lane == 0) { part_max[slot] = emax; part_sum[slot] = esum; }
    global float* dst = part_out + slot * 256L + d0;
    vstore8(a0, 0, dst);
    vstore8(a1, 0, dst + 8);
}

// Deterministic Split-K FlashDecoding reduction across n_splits -> BF16 [M, n_heads * 256].
// Grid: (n_heads, M, 1), Local: (64, 1, 1)  [64 threads x 4 D-cols = 256]
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_splitk_reduce(
    global const float* restrict part_max,
    global const float* restrict part_sum,
    global const float* restrict part_out,
    global ushort*      restrict out_bf16,
    const int n_heads, const int n_splits
) {
    const int h = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int tid = (int)get_local_id(0); // 0..63 -> d = tid*4 .. tid*4+3
    const long base = ((long)m * n_heads + h) * n_splits;

    float gmax = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        float pm = part_max[base + s];
        if (pm > gmax) gmax = pm;
    }
    float gsum = 0.0f;
    float4 acc = (float4)(0.0f);
    const int d0 = tid * 4;
    for (int s = 0; s < n_splits; ++s) {
        float ps = part_sum[base + s];
        if (ps == 0.0f) continue;
        float w = exp(part_max[base + s] - gmax);
        gsum += ps * w;
        float4 po = vload4(0, part_out + (base + s) * 256L + d0);
        acc = fma(po, (float4)(w), acc);
    }
    float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    acc *= inv;
    global ushort* dst = out_bf16 + ((long)m * n_heads + h) * 256L + d0;
    dst[0] = nc_f2bf(acc.s0);
    dst[1] = nc_f2bf(acc.s1);
    dst[2] = nc_f2bf(acc.s2);
    dst[3] = nc_f2bf(acc.s3);
}

// ------------------------------------------------------------------------------------------------------------
// 6. Elementwise add + 2-stage Vocab Argmax (tie-break lowest token id)
// ------------------------------------------------------------------------------------------------------------

// Vectorized out[i] = bf16(a[i] + b[i]) (8 BF16s/thread via uint4!)
// Grid: (ceil((total+7)/8/256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_add_bf16(
    global const ushort* restrict a,
    global const ushort* restrict b,
    global ushort*       restrict out,
    const long total
) {
    const long base = (long)get_global_id(0) * 8L;
    if (base + 8L <= total) {
        const ushort8 av = as_ushort8(*(global const uint4*)(a + base));
        const ushort8 bv = as_ushort8(*(global const uint4*)(b + base));
        const ushort8 ov = (ushort8)(
            nc_f2bf(nc_bf2f(av.s0) + nc_bf2f(bv.s0)), nc_f2bf(nc_bf2f(av.s1) + nc_bf2f(bv.s1)),
            nc_f2bf(nc_bf2f(av.s2) + nc_bf2f(bv.s2)), nc_f2bf(nc_bf2f(av.s3) + nc_bf2f(bv.s3)),
            nc_f2bf(nc_bf2f(av.s4) + nc_bf2f(bv.s4)), nc_f2bf(nc_bf2f(av.s5) + nc_bf2f(bv.s5)),
            nc_f2bf(nc_bf2f(av.s6) + nc_bf2f(bv.s6)), nc_f2bf(nc_bf2f(av.s7) + nc_bf2f(bv.s7)));
        *(global uint4*)(out + base) = as_uint4(ov);
        return;
    }
    for (long idx = base; idx < total; ++idx) {
        out[idx] = nc_f2bf(nc_bf2f(a[idx]) + nc_bf2f(b[idx]));
    }
}

// Fast 2-stage argmax over FP32 logits [M, V]
// Stage 1: Grid: (num_wg, M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_argmax_f32_s1(
    global const float* restrict logits,
    global float*       restrict wg_val,
    global int*         restrict wg_idx,
    const int V, const int num_wg
) {
    const int wg = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);
    global const float* row = logits + (long)m * V;

    float bv = -INFINITY;
    int bi = 0;
    for (int i = wg * 256 + tid; i < V; i += num_wg * 256) {
        float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    local float sv[256];
    local int si[256];
    sv[tid] = bv;
    si[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sv[tid + off];
            int oi = si[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        wg_val[(long)m * num_wg + wg] = sv[0];
        wg_idx[(long)m * num_wg + wg] = si[0];
    }
}

// Stage 2: Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_argmax_f32_s2(
    global const float* restrict wg_val,
    global const int*   restrict wg_idx,
    global int*         restrict out_tok,
    const int num_wg
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    float bv = -INFINITY;
    int bi = 0;
    for (int i = tid; i < num_wg; i += 256) {
        float v = wg_val[(long)m * num_wg + i];
        int idx = wg_idx[(long)m * num_wg + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    local float sv[256];
    local int si[256];
    sv[tid] = bv;
    si[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sv[tid + off];
            int oi = si[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) out_tok[m] = si[0];
}

// Stage 2 with max value output (for --tp 2 sharded vocab lm_head).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_argmax_f32_s2_val(
    global const float* restrict wg_val,
    global const int*   restrict wg_idx,
    global int*         restrict out_tok,
    global float*       restrict out_val,
    const int num_wg
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    float bv = -INFINITY;
    int bi = 0;
    for (int i = tid; i < num_wg; i += 256) {
        float v = wg_val[(long)m * num_wg + i];
        int idx = wg_idx[(long)m * num_wg + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    local float sv[256];
    local int si[256];
    sv[tid] = bv;
    si[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sv[tid + off];
            int oi = si[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        out_tok[m] = si[0];
        out_val[m] = sv[0];
    }
}

#ifndef NC_DECODE128_ONLY
// 256-GRF XMX DPAS MQA FlashAttention for FP8 528B KV cache during prefill (M > 8, n_heads % 8 == 0).
// 2 subgroups (32 threads) split D=256 (sg0: d=0..127, sg1: d=128..255) over 8 Q-heads x 16 keys/tile:
//   * Q@K^T via 8x16x16 BF16 XMX DPAS (zero SLM for K; exact 2-op integer E4M3->BF16 bit synthesis)
//   * Online softmax + P@V via 8x16x16 BF16 XMX DPAS using 8 KiB SLM V_slm[16][256]
// Reads each KV row ONCE across 8 Q-heads -> 8x lower KV bandwidth + full Xe2 XMX Tensor Core throughput!
// Grid: (ceil(n_heads / 8), M, 1), Local: (32, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_fp8_xmx_prefill(
    global const ushort* restrict q_bf16,    // [M, q_stride] BF16
    global const uchar*  restrict kv_cache,  // [max_seq, 528]
    global const int*    restrict topk_idx,  // [M, topk] (unused when is_sparse==0)
    global ushort*       restrict out_bf16,  // [M, n_heads * 256]
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale, const uint kv_blk
) {
    const int h0 = (int)get_group_id(0) * 8;
    const int m = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();        // 0..3 -> d_sg = sg * 64 (4 x 16 cols/SG)
    const int lane = (int)get_sub_group_local_id(); // 0..15
    if (h0 >= n_heads) return;

    const int d_sg = sg * 64;
    global const ushort* q_base = q_bf16 + (long)m * q_stride;

    // Hoist Q[h0..h0+7, d_sg..d_sg+63] into 4 short8 DPAS tiles (only 16 GRFs!)
    short8 q_reg[4];
    #pragma unroll
    for (int k_blk = 0; k_blk < 4; ++k_blk) {
        ushort qa[8];
        const int d = d_sg + k_blk * 16 + lane;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int hr = min(h0 + r, n_heads - 1);
            qa[r] = q_base[(long)hr * 256L + d];
        }
        q_reg[k_blk] = as_short8(vload8(0, qa));
    }

    float emax[8], esum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { emax[r] = -INFINITY; esum[r] = 0.0f; }
    float8 o_acc[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) o_acc[c] = (float8)(0.0f);

    local int    pos_slm[16];
    local float  S_slm[4][8][16];
    local ushort K_slm[16][264] __attribute__((aligned(64)));
    local uint   V_slm[8][256]  __attribute__((aligned(64))); // V_slm[jp][d] = v[2*jp][d] | (v[2*jp+1][d] << 16)

    const int n_steps = is_sparse ? topk : (start_pos + m + 1);
    const int kv_col16 = lane * 16;
    const int kv_grp16 = lane >> 3; // 0 for d<128, 1 for d>=128

    for (int i0 = 0; i0 < n_steps; i0 += 16) {
        if (tid < 16) {
            const int idx = i0 + tid;
            pos_slm[tid] = (idx < n_steps) ? (is_sparse ? topk_idx[(long)m * topk + idx] : idx) : -1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 1. Single-pass K & packed-V cooperative dequant: each of 4 SGs handles only 2 key-pairs (4 keys)!
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int jp = sg * 2 + p; // 0..7 -> keys j0 = 2*jp, j1 = 2*jp + 1
            const int j0 = jp * 2;
            const int j1 = j0 + 1;
            const int kvp0 = pos_slm[j0];
            const int kvp1 = pos_slm[j1];
            uint2 v0_0 = (uint2)(0u), v0_1 = (uint2)(0u), v0_2 = (uint2)(0u), v0_3 = (uint2)(0u);
            uint2 v1_0 = (uint2)(0u), v1_1 = (uint2)(0u), v1_2 = (uint2)(0u), v1_3 = (uint2)(0u);

            local uint4* kdst0 = (local uint4*)(&K_slm[j0][kv_col16]);
            if (kvp0 >= 0) {
                global const uchar* row = kv_cache + nc_kv_off(kvp0, kv_blk, 528u);
                global const float* scs = (global const float*)(row + 512);
                const float ksc = scs[kv_grp16];
                const uint k_e8 = (ksc == 0.0f) ? 0u : ((as_uint(ksc) >> 23) & 0xFFu);
                const float k_sc256 = ksc * 256.0f;
                const uint4 kv = *(global const uint4*)(row + kv_col16);
                const uint2 b0 = nc_fp8_u32_to_bf16x4(kv.x, k_e8, k_sc256);
                const uint2 b1 = nc_fp8_u32_to_bf16x4(kv.y, k_e8, k_sc256);
                const uint2 b2 = nc_fp8_u32_to_bf16x4(kv.z, k_e8, k_sc256);
                const uint2 b3 = nc_fp8_u32_to_bf16x4(kv.w, k_e8, k_sc256);
                kdst0[0] = (uint4)(b0.x, b0.y, b1.x, b1.y);
                kdst0[1] = (uint4)(b2.x, b2.y, b3.x, b3.y);

                const float vsc = scs[2 + kv_grp16];
                const uint v_e8 = (vsc == 0.0f) ? 0u : ((as_uint(vsc) >> 23) & 0xFFu);
                const float v_sc256 = vsc * 256.0f;
                const uint4 vv = *(global const uint4*)(row + 256 + kv_col16);
                v0_0 = nc_fp8_u32_to_bf16x4(vv.x, v_e8, v_sc256);
                v0_1 = nc_fp8_u32_to_bf16x4(vv.y, v_e8, v_sc256);
                v0_2 = nc_fp8_u32_to_bf16x4(vv.z, v_e8, v_sc256);
                v0_3 = nc_fp8_u32_to_bf16x4(vv.w, v_e8, v_sc256);
            } else {
                kdst0[0] = (uint4)(0u);
                kdst0[1] = (uint4)(0u);
            }

            local uint4* kdst1 = (local uint4*)(&K_slm[j1][kv_col16]);
            if (kvp1 >= 0) {
                global const uchar* row = kv_cache + nc_kv_off(kvp1, kv_blk, 528u);
                global const float* scs = (global const float*)(row + 512);
                const float ksc = scs[kv_grp16];
                const uint k_e8 = (ksc == 0.0f) ? 0u : ((as_uint(ksc) >> 23) & 0xFFu);
                const float k_sc256 = ksc * 256.0f;
                const uint4 kv = *(global const uint4*)(row + kv_col16);
                const uint2 b0 = nc_fp8_u32_to_bf16x4(kv.x, k_e8, k_sc256);
                const uint2 b1 = nc_fp8_u32_to_bf16x4(kv.y, k_e8, k_sc256);
                const uint2 b2 = nc_fp8_u32_to_bf16x4(kv.z, k_e8, k_sc256);
                const uint2 b3 = nc_fp8_u32_to_bf16x4(kv.w, k_e8, k_sc256);
                kdst1[0] = (uint4)(b0.x, b0.y, b1.x, b1.y);
                kdst1[1] = (uint4)(b2.x, b2.y, b3.x, b3.y);

                const float vsc = scs[2 + kv_grp16];
                const uint v_e8 = (vsc == 0.0f) ? 0u : ((as_uint(vsc) >> 23) & 0xFFu);
                const float v_sc256 = vsc * 256.0f;
                const uint4 vv = *(global const uint4*)(row + 256 + kv_col16);
                v1_0 = nc_fp8_u32_to_bf16x4(vv.x, v_e8, v_sc256);
                v1_1 = nc_fp8_u32_to_bf16x4(vv.y, v_e8, v_sc256);
                v1_2 = nc_fp8_u32_to_bf16x4(vv.z, v_e8, v_sc256);
                v1_3 = nc_fp8_u32_to_bf16x4(vv.w, v_e8, v_sc256);
            } else {
                kdst1[0] = (uint4)(0u);
                kdst1[1] = (uint4)(0u);
            }

            // Pack (v0, v1) pairs directly into V_slm[jp][kv_col16..+15] for 1-load uint DPAS reads!
            local uint4* vdst = (local uint4*)(&V_slm[jp][kv_col16]);
            vdst[0] = (uint4)((v0_0.x & 0xFFFFu) | ((v1_0.x & 0xFFFFu) << 16),
                              (v0_0.x >> 16)     | (v1_0.x & 0xFFFF0000u),
                              (v0_0.y & 0xFFFFu) | ((v1_0.y & 0xFFFFu) << 16),
                              (v0_0.y >> 16)     | (v1_0.y & 0xFFFF0000u));
            vdst[1] = (uint4)((v0_1.x & 0xFFFFu) | ((v1_1.x & 0xFFFFu) << 16),
                              (v0_1.x >> 16)     | (v1_1.x & 0xFFFF0000u),
                              (v0_1.y & 0xFFFFu) | ((v1_1.y & 0xFFFFu) << 16),
                              (v0_1.y >> 16)     | (v1_1.y & 0xFFFF0000u));
            vdst[2] = (uint4)((v0_2.x & 0xFFFFu) | ((v1_2.x & 0xFFFFu) << 16),
                              (v0_2.x >> 16)     | (v1_2.x & 0xFFFF0000u),
                              (v0_2.y & 0xFFFFu) | ((v1_2.y & 0xFFFFu) << 16),
                              (v0_2.y >> 16)     | (v1_2.y & 0xFFFF0000u));
            vdst[3] = (uint4)((v0_3.x & 0xFFFFu) | ((v1_3.x & 0xFFFFu) << 16),
                              (v0_3.x >> 16)     | (v1_3.x & 0xFFFF0000u),
                              (v0_3.y & 0xFFFFu) | ((v1_3.y & 0xFFFFu) << 16),
                              (v0_3.y >> 16)     | (v1_3.y & 0xFFFF0000u));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. Q @ K^T via 4 XMX DPAS per SG from bank-conflict-free K_slm (unconditional DPAS across all 16 lanes!)
        const int kp = pos_slm[lane];
        float8 s_part = (float8)(0.0f);
        #pragma unroll
        for (int k_blk = 0; k_blk < 4; ++k_blk) {
            const int8 kb = (kp >= 0) ? as_int8(vload8(0, (const local uint*)(&K_slm[lane][d_sg + k_blk * 16]))) : (int8)(0);
            s_part = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[k_blk], kb, s_part);
        }
        S_slm[sg][0][lane] = s_part.s0; S_slm[sg][1][lane] = s_part.s1;
        S_slm[sg][2][lane] = s_part.s2; S_slm[sg][3][lane] = s_part.s3;
        S_slm[sg][4][lane] = s_part.s4; S_slm[sg][5][lane] = s_part.s5;
        S_slm[sg][6][lane] = s_part.s6; S_slm[sg][7][lane] = s_part.s7;
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Online softmax over 16 keys for all 8 heads
        short p_arr[8];
        float corr_arr[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float sc_val = (kp >= 0)
                ? (((S_slm[0][r][lane] + S_slm[1][r][lane]) + (S_slm[2][r][lane] + S_slm[3][r][lane])) * scale)
                : -INFINITY;
            const float tmax = sub_group_reduce_max(sc_val);
            const float nmax = fmax(emax[r], tmax);
            const float corr = (emax[r] == -INFINITY || nmax == -INFINITY) ? 0.0f : exp(emax[r] - nmax);
            const float pv = (kp >= 0 && nmax > -INFINITY) ? exp(sc_val - nmax) : 0.0f;
            esum[r] = esum[r] * corr + sub_group_reduce_add(pv);
            emax[r] = nmax;
            corr_arr[r] = corr;
            p_arr[r] = (short)nc_f2bf(pv);
        }
        const short8 p_bf16 = vload8(0, p_arr);
        const float8 corr_v = (float8)(corr_arr[0], corr_arr[1], corr_arr[2], corr_arr[3],
                                       corr_arr[4], corr_arr[5], corr_arr[6], corr_arr[7]);

        // 4. P @ V via 4 XMX DPAS per SG with 1-load uint V_slm reads (0 shifts, 0 ORs!)
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            o_acc[c] *= corr_v;
            const int d = d_sg + c * 16 + lane;
            const int8 vb = as_int8((uint8)(V_slm[0][d], V_slm[1][d], V_slm[2][d], V_slm[3][d],
                                            V_slm[4][d], V_slm[5][d], V_slm[6][d], V_slm[7][d]));
            o_acc[c] = intel_sub_group_bf16_bf16_matrix_mad_k16(p_bf16, vb, o_acc[c]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) inv[r] = (esum[r] > 0.0f) ? (1.0f / esum[r]) : 0.0f;
    global ushort* out_m = out_bf16 + (long)m * (n_heads * 256L);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int d = d_sg + c * 16 + lane;
        const float8 ov = o_acc[c];
        if (h0 + 0 < n_heads) out_m[(long)(h0 + 0) * 256L + d] = nc_f2bf(ov.s0 * inv[0]);
        if (h0 + 1 < n_heads) out_m[(long)(h0 + 1) * 256L + d] = nc_f2bf(ov.s1 * inv[1]);
        if (h0 + 2 < n_heads) out_m[(long)(h0 + 2) * 256L + d] = nc_f2bf(ov.s2 * inv[2]);
        if (h0 + 3 < n_heads) out_m[(long)(h0 + 3) * 256L + d] = nc_f2bf(ov.s3 * inv[3]);
        if (h0 + 4 < n_heads) out_m[(long)(h0 + 4) * 256L + d] = nc_f2bf(ov.s4 * inv[4]);
        if (h0 + 5 < n_heads) out_m[(long)(h0 + 5) * 256L + d] = nc_f2bf(ov.s5 * inv[5]);
        if (h0 + 6 < n_heads) out_m[(long)(h0 + 6) * 256L + d] = nc_f2bf(ov.s6 * inv[6]);
        if (h0 + 7 < n_heads) out_m[(long)(h0 + 7) * 256L + d] = nc_f2bf(ov.s7 * inv[7]);
    }
}

// 4-Token Tiled 256-GRF XMX DPAS MQA FlashAttention for dense causal FP8 KV prefill (!is_sparse, M > 8, n_heads % 8 == 0).
// 8 SGs (Local=128) = 4 tokens x 2 D-halves share ONE cooperative load of K_slm[16][256] + V_slm[16][256] (16 KiB SLM)
// -> 4x lower FP8 KV cache bandwidth & 4x fewer FP8->BF16 dequants!
// Grid: (n_heads / 8, ceil(M / 4), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_fp8_xmx_prefill_m4(
    global const ushort* restrict q_bf16,    // [M, q_stride] BF16
    global const uchar*  restrict kv_cache,  // [max_seq, 528]
    global ushort*       restrict out_bf16,  // [M, n_heads * 256]
    const int M, const int start_pos, const int n_heads, const int q_stride, const float scale, const uint kv_blk
) {
    const int h0 = (int)get_group_id(0) * 8;
    const int m_base = (int)get_group_id(1) * 4;
    const int tid = (int)get_local_id(0);           // 0..127
    const int sg = (int)get_sub_group_id();         // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int tm = sg >> 1;                         // 0..3 (token offset in WG)
    const int dh = sg & 1;                          // 0: d=0..127, 1: d=128..255
    const int m = m_base + tm;
    const bool m_valid = (m < M);
    const int d_half = dh * 128;

    short8 q_reg[8];
    if (m_valid) {
        global const ushort* q_base = q_bf16 + (long)m * q_stride;
        #pragma unroll
        for (int k_blk = 0; k_blk < 8; ++k_blk) {
            ushort qa[8];
            const int d = d_half + k_blk * 16 + lane;
            #pragma unroll
            for (int r = 0; r < 8; ++r) qa[r] = q_base[(long)(h0 + r) * 256L + d];
            q_reg[k_blk] = as_short8(vload8(0, qa));
        }
    } else {
        #pragma unroll
        for (int k_blk = 0; k_blk < 8; ++k_blk) q_reg[k_blk] = (short8)(0);
    }

    float emax[8], esum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { emax[r] = -INFINITY; esum[r] = 0.0f; }
    float8 o_acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) o_acc[c] = (float8)(0.0f);

    local ushort K_slm[16][264] __attribute__((aligned(64))); // +8 pad = +4 banks/row -> 0 bank conflicts!
    local ushort V_slm[16][264] __attribute__((aligned(64)));
    local float  S_slm[4][2][8][16];

    const int max_causal = start_pos + min(M - 1, m_base + 3) + 1;
    const int my_causal = start_pos + m + 1;
    // 128 threads cooperatively dequant 16 keys x 256 dims of K and V:
    // sg (0..7) loads keys j = sg*2, sg*2+1; lane (0..15) loads 16 bytes at col = lane*16!
    const int col16 = lane * 16;
    const int grp16 = lane >> 3; // 0 for d<128, 1 for d>=128

    for (int i0 = 0; i0 < max_causal; i0 += 16) {
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = sg * 2 + jj;
            const int kp = i0 + j;
            local uint4* kdst = (local uint4*)(&K_slm[j][col16]);
            local uint4* vdst = (local uint4*)(&V_slm[j][col16]);
            if (kp < max_causal) {
                global const uchar* row = kv_cache + nc_kv_off(kp, kv_blk, 528u);
                global const float* scs = (global const float*)(row + 512);
                {
                    const float ksc = scs[grp16];
                    const uint e8 = (ksc == 0.0f) ? 0u : ((as_uint(ksc) >> 23) & 0xFFu);
                    const float sc256 = ksc * 256.0f;
                    const uint4 kv = *(global const uint4*)(row + col16);
                    const uint2 b0 = nc_fp8_u32_to_bf16x4(kv.x, e8, sc256);
                    const uint2 b1 = nc_fp8_u32_to_bf16x4(kv.y, e8, sc256);
                    const uint2 b2 = nc_fp8_u32_to_bf16x4(kv.z, e8, sc256);
                    const uint2 b3 = nc_fp8_u32_to_bf16x4(kv.w, e8, sc256);
                    kdst[0] = (uint4)(b0.x, b0.y, b1.x, b1.y);
                    kdst[1] = (uint4)(b2.x, b2.y, b3.x, b3.y);
                }
                {
                    const float vsc = scs[2 + grp16];
                    const uint e8 = (vsc == 0.0f) ? 0u : ((as_uint(vsc) >> 23) & 0xFFu);
                    const float sc256 = vsc * 256.0f;
                    const uint4 vv = *(global const uint4*)(row + 256 + col16);
                    const uint2 b0 = nc_fp8_u32_to_bf16x4(vv.x, e8, sc256);
                    const uint2 b1 = nc_fp8_u32_to_bf16x4(vv.y, e8, sc256);
                    const uint2 b2 = nc_fp8_u32_to_bf16x4(vv.z, e8, sc256);
                    const uint2 b3 = nc_fp8_u32_to_bf16x4(vv.w, e8, sc256);
                    vdst[0] = (uint4)(b0.x, b0.y, b1.x, b1.y);
                    vdst[1] = (uint4)(b2.x, b2.y, b3.x, b3.y);
                }
            } else {
                kdst[0] = (uint4)(0u); kdst[1] = (uint4)(0u);
                vdst[0] = (uint4)(0u); vdst[1] = (uint4)(0u);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m_valid && i0 < my_causal) {
            float8 s_part = (float8)(0.0f);
            #pragma unroll
            for (int k_blk = 0; k_blk < 8; ++k_blk) {
                const int8 kb = as_int8(vload8(0, (const local uint*)(&K_slm[lane][d_half + k_blk * 16])));
                s_part = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[k_blk], kb, s_part);
            }
            S_slm[tm][dh][0][lane] = s_part.s0; S_slm[tm][dh][1][lane] = s_part.s1;
            S_slm[tm][dh][2][lane] = s_part.s2; S_slm[tm][dh][3][lane] = s_part.s3;
            S_slm[tm][dh][4][lane] = s_part.s4; S_slm[tm][dh][5][lane] = s_part.s5;
            S_slm[tm][dh][6][lane] = s_part.s6; S_slm[tm][dh][7][lane] = s_part.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m_valid && i0 < my_causal) {
            const int kp = i0 + lane;
            const bool k_ok = (kp < my_causal);
            short p_arr[8];
            float corr_arr[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float sc_val = k_ok ? ((S_slm[tm][0][r][lane] + S_slm[tm][1][r][lane]) * scale) : -INFINITY;
                const float tmax = sub_group_reduce_max(sc_val);
                const float nmax = fmax(emax[r], tmax);
                const float corr = (emax[r] == -INFINITY || nmax == -INFINITY) ? 0.0f : exp(emax[r] - nmax);
                const float pv = (k_ok && nmax > -INFINITY) ? exp(sc_val - nmax) : 0.0f;
                esum[r] = esum[r] * corr + sub_group_reduce_add(pv);
                emax[r] = nmax;
                corr_arr[r] = corr;
                p_arr[r] = (short)nc_f2bf(pv);
            }
            const short8 p_bf16 = vload8(0, p_arr);
            const float8 corr_v = (float8)(corr_arr[0], corr_arr[1], corr_arr[2], corr_arr[3],
                                           corr_arr[4], corr_arr[5], corr_arr[6], corr_arr[7]);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                o_acc[c] *= corr_v;
                const int d = d_half + c * 16 + lane;
                uint vp_arr[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vp_arr[j] = (uint)V_slm[2 * j][d] | ((uint)V_slm[2 * j + 1][d] << 16);
                }
                o_acc[c] = intel_sub_group_bf16_bf16_matrix_mad_k16(p_bf16, as_int8(vload8(0, vp_arr)), o_acc[c]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (m_valid) {
        float inv[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) inv[r] = (esum[r] > 0.0f) ? (1.0f / esum[r]) : 0.0f;
        global ushort* out_m = out_bf16 + (long)m * (n_heads * 256L);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = d_half + c * 16 + lane;
            const float8 ov = o_acc[c];
            out_m[(long)(h0 + 0) * 256L + d] = nc_f2bf(ov.s0 * inv[0]);
            out_m[(long)(h0 + 1) * 256L + d] = nc_f2bf(ov.s1 * inv[1]);
            out_m[(long)(h0 + 2) * 256L + d] = nc_f2bf(ov.s2 * inv[2]);
            out_m[(long)(h0 + 3) * 256L + d] = nc_f2bf(ov.s3 * inv[3]);
            out_m[(long)(h0 + 4) * 256L + d] = nc_f2bf(ov.s4 * inv[4]);
            out_m[(long)(h0 + 5) * 256L + d] = nc_f2bf(ov.s5 * inv[5]);
            out_m[(long)(h0 + 6) * 256L + d] = nc_f2bf(ov.s6 * inv[6]);
            out_m[(long)(h0 + 7) * 256L + d] = nc_f2bf(ov.s7 * inv[7]);
        }
    }
}

// Bulk FP8 KV [seq_len, 528] -> BF16 KV [seq_len, 512] dequant (~10 us for 4K, ~45 us for 24K!).
// Eliminates ~67M redundant per-token FP8->BF16 conversions in sparse DSA prefill!
// Grid: (seq_len, 1, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_kv_dequant_fp8_to_bf16(
    global const uchar* restrict kv_fp8,   // [max_seq, 528]
    global ushort*      restrict kv_bf16,  // [seq_len, 512]
    const int seq_len, const uint kv_blk
) {
    const int pos = (int)get_group_id(0);
    const int lid = (int)get_local_id(0); // 0..63 -> 0..31 K (4 bytes each), 32..63 V (4 bytes each)
    if (pos >= seq_len) return;
    global const uchar* row = kv_fp8 + nc_kv_off(pos, kv_blk, 528u);
    global const float* scs = (global const float*)(row + 512);
    const int is_v = lid >> 5;             // 0: K, 1: V
    const int grp = (lid & 31) >> 4;       // 0 for d<128, 1 for d>=128
    const int off8 = (lid & 31) << 3;      // 0,8,...,248
    const float sc = scs[is_v * 2 + grp];
    const uint e8 = (sc == 0.0f) ? 0u : ((as_uint(sc) >> 23) & 0xFFu);
    const float sc256 = sc * 256.0f;
    const uint2 qv = *(global const uint2*)(row + is_v * 256 + off8);
    const uint2 b0 = nc_fp8_u32_to_bf16x4(qv.x, e8, sc256);
    const uint2 b1 = nc_fp8_u32_to_bf16x4(qv.y, e8, sc256);
    *(global uint4*)(kv_bf16 + (long)pos * 512L + is_v * 256 + off8) = (uint4)(b0.x, b0.y, b1.x, b1.y);
}

// 8-SG (Local=128) ZERO-K-SLM Pre-Dequantized BF16 XMX Sparse MQA Attention (8 Q-heads/WG, 32 D-cols/SG!).
// * ZERO FP8->BF16 ALU! ZERO K_slm (Q@K^T reads kv_bf16 directly from L2 cache)!
// * 8 SGs -> only 2 DPAS/SG for K and 2 DPAS/SG for V, only 1 key-pair/SG for packed V_slm[8][256]!
// 4-Query KV-Reusing BF16 XMX DPAS Dense Causal MQA FlashAttention (reads pre-dequantized kv_bf16 + native_exp2!).
// Eliminates all redundant FP8 dequant inside the 128-iter dense loop (~3x faster than fp8_xmx_prefill_m4!).
// Grid: (n_heads / 8, ceil(M / 4), 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_bf16_xmx_prefill_m4(
    global const ushort* restrict q_bf16,    // [M, q_stride] BF16
    global const ushort* restrict kv_bf16,   // [seq_len, 512] pre-dequantized BF16 (K[256] | V[256])
    global ushort*       restrict out_bf16,  // [M, n_heads * 256]
    const int M, const int start_pos, const int n_heads, const int q_stride, const float scale
) {
    const int h0 = (int)get_group_id(0) * 8;
    const int m_base = (int)get_group_id(1) * 4;
    const int sg = (int)get_sub_group_id();         // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int tm = sg >> 1;                         // 0..3
    const int dh = sg & 1;                          // 0: d=0..127, 1: d=128..255
    const int m = m_base + tm;
    const bool m_valid = (m < M);
    const int d_half = dh * 128;
    const float scale_log2 = scale * 1.4426950408889634f;

    short8 q_reg[8];
    if (m_valid) {
        global const ushort* q_base = q_bf16 + (long)m * q_stride;
        #pragma unroll
        for (int k_blk = 0; k_blk < 8; ++k_blk) {
            ushort qa[8];
            const int d = d_half + k_blk * 16 + lane;
            #pragma unroll
            for (int r = 0; r < 8; ++r) qa[r] = q_base[(long)(h0 + r) * 256L + d];
            q_reg[k_blk] = as_short8(vload8(0, qa));
        }
    } else {
        #pragma unroll
        for (int k_blk = 0; k_blk < 8; ++k_blk) q_reg[k_blk] = (short8)(0);
    }

    float emax[8], esum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { emax[r] = -INFINITY; esum[r] = 0.0f; }
    float8 o_acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) o_acc[c] = (float8)(0.0f);

    local ushort K_slm[16][264] __attribute__((aligned(64)));
    local uint   V_slm[8][256]  __attribute__((aligned(64))); // pre-packed V pairs: 8 KiB!
    local float  S_slm[4][2][8][16];

    const int max_causal = start_pos + min(M - 1, m_base + 3) + 1;
    const int my_causal = start_pos + m + 1;
    const int col16 = lane * 16;

    for (int i0 = 0; i0 < max_causal; i0 += 16) {
        const int kp0 = i0 + sg * 2;
        const int kp1 = kp0 + 1;
        // Load K[kp0, kp1] directly via uint4 (zero FP8 dequant!)
        {
            local uint4* kdst0 = (local uint4*)(&K_slm[sg * 2][col16]);
            local uint4* kdst1 = (local uint4*)(&K_slm[sg * 2 + 1][col16]);
            if (kp0 < max_causal) {
                global const uint4* kp = (global const uint4*)(kv_bf16 + (long)kp0 * 512L + col16);
                kdst0[0] = kp[0]; kdst0[1] = kp[1];
            } else { kdst0[0] = (uint4)(0u); kdst0[1] = (uint4)(0u); }
            if (kp1 < max_causal) {
                global const uint4* kp = (global const uint4*)(kv_bf16 + (long)kp1 * 512L + col16);
                kdst1[0] = kp[0]; kdst1[1] = kp[1];
            } else { kdst1[0] = (uint4)(0u); kdst1[1] = (uint4)(0u); }
        }
        // Load & pre-pack V[kp0, kp1] pairs into V_slm[sg] (1 load/col during P@V!)
        {
            uint4 v0a = (uint4)(0u), v0b = (uint4)(0u), v1a = (uint4)(0u), v1b = (uint4)(0u);
            if (kp0 < max_causal) {
                global const uint4* vp = (global const uint4*)(kv_bf16 + (long)kp0 * 512L + 256 + col16);
                v0a = vp[0]; v0b = vp[1];
            }
            if (kp1 < max_causal) {
                global const uint4* vp = (global const uint4*)(kv_bf16 + (long)kp1 * 512L + 256 + col16);
                v1a = vp[0]; v1b = vp[1];
            }
            local uint4* vdst = (local uint4*)(&V_slm[sg][col16]);
            vdst[0] = (uint4)((v0a.x & 0xFFFFu) | ((v1a.x & 0xFFFFu) << 16), (v0a.x >> 16) | (v1a.x & 0xFFFF0000u),
                              (v0a.y & 0xFFFFu) | ((v1a.y & 0xFFFFu) << 16), (v0a.y >> 16) | (v1a.y & 0xFFFF0000u));
            vdst[1] = (uint4)((v0a.z & 0xFFFFu) | ((v1a.z & 0xFFFFu) << 16), (v0a.z >> 16) | (v1a.z & 0xFFFF0000u),
                              (v0a.w & 0xFFFFu) | ((v1a.w & 0xFFFFu) << 16), (v0a.w >> 16) | (v1a.w & 0xFFFF0000u));
            vdst[2] = (uint4)((v0b.x & 0xFFFFu) | ((v1b.x & 0xFFFFu) << 16), (v0b.x >> 16) | (v1b.x & 0xFFFF0000u),
                              (v0b.y & 0xFFFFu) | ((v1b.y & 0xFFFFu) << 16), (v0b.y >> 16) | (v1b.y & 0xFFFF0000u));
            vdst[3] = (uint4)((v0b.z & 0xFFFFu) | ((v1b.z & 0xFFFFu) << 16), (v0b.z >> 16) | (v1b.z & 0xFFFF0000u),
                              (v0b.w & 0xFFFFu) | ((v1b.w & 0xFFFFu) << 16), (v0b.w >> 16) | (v1b.w & 0xFFFF0000u));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m_valid && i0 < my_causal) {
            float8 s_part = (float8)(0.0f);
            #pragma unroll
            for (int k_blk = 0; k_blk < 8; ++k_blk) {
                const int8 kb = as_int8(vload8(0, (const local uint*)(&K_slm[lane][d_half + k_blk * 16])));
                s_part = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[k_blk], kb, s_part);
            }
            S_slm[tm][dh][0][lane] = s_part.s0; S_slm[tm][dh][1][lane] = s_part.s1;
            S_slm[tm][dh][2][lane] = s_part.s2; S_slm[tm][dh][3][lane] = s_part.s3;
            S_slm[tm][dh][4][lane] = s_part.s4; S_slm[tm][dh][5][lane] = s_part.s5;
            S_slm[tm][dh][6][lane] = s_part.s6; S_slm[tm][dh][7][lane] = s_part.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m_valid && i0 < my_causal) {
            const int kp = i0 + lane;
            const bool k_ok = (kp < my_causal);
            short p_arr[8];
            float corr_arr[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float sc_val = k_ok ? ((S_slm[tm][0][r][lane] + S_slm[tm][1][r][lane]) * scale_log2) : -INFINITY;
                const float tmax = sub_group_reduce_max(sc_val);
                const float nmax = fmax(emax[r], tmax);
                const float corr = (emax[r] == -INFINITY || nmax == -INFINITY) ? 0.0f : native_exp2(emax[r] - nmax);
                const float pv = (k_ok && nmax > -INFINITY) ? native_exp2(sc_val - nmax) : 0.0f;
                esum[r] = esum[r] * corr + sub_group_reduce_add(pv);
                emax[r] = nmax;
                corr_arr[r] = corr;
                p_arr[r] = (short)nc_f2bf(pv);
            }
            const short8 p_bf16 = vload8(0, p_arr);
            const float8 corr_v = (float8)(corr_arr[0], corr_arr[1], corr_arr[2], corr_arr[3],
                                           corr_arr[4], corr_arr[5], corr_arr[6], corr_arr[7]);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                o_acc[c] *= corr_v;
                const int d = d_half + c * 16 + lane;
                const int8 vb = as_int8((uint8)(V_slm[0][d], V_slm[1][d], V_slm[2][d], V_slm[3][d],
                                                V_slm[4][d], V_slm[5][d], V_slm[6][d], V_slm[7][d]));
                o_acc[c] = intel_sub_group_bf16_bf16_matrix_mad_k16(p_bf16, vb, o_acc[c]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (m_valid) {
        float inv[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) inv[r] = (esum[r] > 0.0f) ? (1.0f / esum[r]) : 0.0f;
        global ushort* out_m = out_bf16 + (long)m * (n_heads * 256L);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = d_half + c * 16 + lane;
            const float8 ov = o_acc[c];
            out_m[(long)(h0 + 0) * 256L + d] = nc_f2bf(ov.s0 * inv[0]);
            out_m[(long)(h0 + 1) * 256L + d] = nc_f2bf(ov.s1 * inv[1]);
            out_m[(long)(h0 + 2) * 256L + d] = nc_f2bf(ov.s2 * inv[2]);
            out_m[(long)(h0 + 3) * 256L + d] = nc_f2bf(ov.s3 * inv[3]);
            out_m[(long)(h0 + 4) * 256L + d] = nc_f2bf(ov.s4 * inv[4]);
            out_m[(long)(h0 + 5) * 256L + d] = nc_f2bf(ov.s5 * inv[5]);
            out_m[(long)(h0 + 6) * 256L + d] = nc_f2bf(ov.s6 * inv[6]);
            out_m[(long)(h0 + 7) * 256L + d] = nc_f2bf(ov.s7 * inv[7]);
        }
    }
}

// 32-Key-Per-Iter BF16 XMX DPAS Sparse MQA FlashAttention (2x fewer barriers + native_exp2 -> ~2.2x faster!).
// Grid: (ceil(n_heads / 8), M, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_bf16_xmx_prefill(
    global const ushort* restrict q_bf16,    // [M, q_stride] BF16
    global const ushort* restrict kv_bf16,   // [seq_len, 512] pre-dequantized BF16 (K[256] | V[256])
    global const int*    restrict topk_idx,  // [M, topk]
    global ushort*       restrict out_bf16,  // [M, n_heads * 256]
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale
) {
    const int h0 = (int)get_group_id(0) * 8;
    const int m = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();        // 0..7 -> d_sg = sg * 32
    const int lane = (int)get_sub_group_local_id(); // 0..15
    if (h0 >= n_heads) return;

    const int d_sg = sg * 32;
    const float scale_log2 = scale * 1.4426950408889634f;
    global const ushort* q_base = q_bf16 + (long)m * q_stride;

    short8 q_reg[2];
    #pragma unroll
    for (int k_blk = 0; k_blk < 2; ++k_blk) {
        ushort qa[8];
        const int d = d_sg + k_blk * 16 + lane;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int hr = min(h0 + r, n_heads - 1);
            qa[r] = q_base[(long)hr * 256L + d];
        }
        q_reg[k_blk] = as_short8(vload8(0, qa));
    }

    float emax[8], esum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { emax[r] = -INFINITY; esum[r] = 0.0f; }
    float8 o_acc[2];
    o_acc[0] = (float8)(0.0f);
    o_acc[1] = (float8)(0.0f);

    local int   pos_slm[32];
    local float S_slm[2][8][8][16];
    local uint  V_slm[2][8][256] __attribute__((aligned(64))); // 16 KiB SLM for 32 keys!

    const int n_steps = is_sparse ? topk : (start_pos + m + 1);
    const int kv_col16 = lane * 16;

    if (tid < 32) {
        pos_slm[tid] = (tid < n_steps) ? (is_sparse ? topk_idx[(long)m * topk + tid] : tid) : -1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int i0 = 0; i0 < n_steps; i0 += 32) {
        // 1. Compute Q @ K^T for BOTH 16-key halves + load BOTH V halves before a SINGLE barrier!
        #pragma unroll
        for (int h_i = 0; h_i < 2; ++h_i) {
            const int kp = pos_slm[h_i * 16 + lane];
            int8 kb0 = (int8)(0), kb1 = (int8)(0);
            if (kp >= 0) {
                global const uint* krow = (global const uint*)(kv_bf16 + (long)kp * 512L + d_sg);
                kb0 = as_int8(vload8(0, krow));
                kb1 = as_int8(vload8(0, krow + 8));
            }
            float8 s_part = (float8)(0.0f);
            s_part = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[0], kb0, s_part);
            s_part = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[1], kb1, s_part);
            S_slm[h_i][sg][0][lane] = s_part.s0; S_slm[h_i][sg][1][lane] = s_part.s1;
            S_slm[h_i][sg][2][lane] = s_part.s2; S_slm[h_i][sg][3][lane] = s_part.s3;
            S_slm[h_i][sg][4][lane] = s_part.s4; S_slm[h_i][sg][5][lane] = s_part.s5;
            S_slm[h_i][sg][6][lane] = s_part.s6; S_slm[h_i][sg][7][lane] = s_part.s7;

            const int kvp0 = pos_slm[h_i * 16 + sg * 2];
            const int kvp1 = pos_slm[h_i * 16 + sg * 2 + 1];
            uint4 v0a = (uint4)(0u), v0b = (uint4)(0u), v1a = (uint4)(0u), v1b = (uint4)(0u);
            if (kvp0 >= 0) {
                global const uint4* vp = (global const uint4*)(kv_bf16 + (long)kvp0 * 512L + 256 + kv_col16);
                v0a = vp[0]; v0b = vp[1];
            }
            if (kvp1 >= 0) {
                global const uint4* vp = (global const uint4*)(kv_bf16 + (long)kvp1 * 512L + 256 + kv_col16);
                v1a = vp[0]; v1b = vp[1];
            }
            local uint4* vdst = (local uint4*)(&V_slm[h_i][sg][kv_col16]);
            vdst[0] = (uint4)((v0a.x & 0xFFFFu) | ((v1a.x & 0xFFFFu) << 16), (v0a.x >> 16) | (v1a.x & 0xFFFF0000u),
                              (v0a.y & 0xFFFFu) | ((v1a.y & 0xFFFFu) << 16), (v0a.y >> 16) | (v1a.y & 0xFFFF0000u));
            vdst[1] = (uint4)((v0a.z & 0xFFFFu) | ((v1a.z & 0xFFFFu) << 16), (v0a.z >> 16) | (v1a.z & 0xFFFF0000u),
                              (v0a.w & 0xFFFFu) | ((v1a.w & 0xFFFFu) << 16), (v0a.w >> 16) | (v1a.w & 0xFFFF0000u));
            vdst[2] = (uint4)((v0b.x & 0xFFFFu) | ((v1b.x & 0xFFFFu) << 16), (v0b.x >> 16) | (v1b.x & 0xFFFF0000u),
                              (v0b.y & 0xFFFFu) | ((v1b.y & 0xFFFFu) << 16), (v0b.y >> 16) | (v1b.y & 0xFFFF0000u));
            vdst[3] = (uint4)((v0b.z & 0xFFFFu) | ((v1b.z & 0xFFFFu) << 16), (v0b.z >> 16) | (v1b.z & 0xFFFF0000u),
                              (v0b.w & 0xFFFFu) | ((v1b.w & 0xFFFFu) << 16), (v0b.w >> 16) | (v1b.w & 0xFFFF0000u));
        }
        const int kp0 = pos_slm[lane];
        const int kp1 = pos_slm[16 + lane];
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. Joint 32-key online softmax + 4 XMX DPAS (only 2 barriers per 32 keys!)
        short p0_arr[8], p1_arr[8];
        float corr_arr[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float a0 = (S_slm[0][0][r][lane] + S_slm[0][1][r][lane]) + (S_slm[0][2][r][lane] + S_slm[0][3][r][lane]);
            const float b0 = (S_slm[0][4][r][lane] + S_slm[0][5][r][lane]) + (S_slm[0][6][r][lane] + S_slm[0][7][r][lane]);
            const float sc0 = (kp0 >= 0) ? ((a0 + b0) * scale_log2) : -INFINITY;

            const float a1 = (S_slm[1][0][r][lane] + S_slm[1][1][r][lane]) + (S_slm[1][2][r][lane] + S_slm[1][3][r][lane]);
            const float b1 = (S_slm[1][4][r][lane] + S_slm[1][5][r][lane]) + (S_slm[1][6][r][lane] + S_slm[1][7][r][lane]);
            const float sc1 = (kp1 >= 0) ? ((a1 + b1) * scale_log2) : -INFINITY;

            const float tmax = sub_group_reduce_max(fmax(sc0, sc1));
            const float nmax = fmax(emax[r], tmax);
            const float corr = (emax[r] == -INFINITY || nmax == -INFINITY) ? 0.0f : native_exp2(emax[r] - nmax);
            const float pv0 = (kp0 >= 0 && nmax > -INFINITY) ? native_exp2(sc0 - nmax) : 0.0f;
            const float pv1 = (kp1 >= 0 && nmax > -INFINITY) ? native_exp2(sc1 - nmax) : 0.0f;
            esum[r] = esum[r] * corr + sub_group_reduce_add(pv0 + pv1);
            emax[r] = nmax;
            corr_arr[r] = corr;
            p0_arr[r] = (short)nc_f2bf(pv0);
            p1_arr[r] = (short)nc_f2bf(pv1);
        }
        const short8 p0_bf16 = vload8(0, p0_arr);
        const short8 p1_bf16 = vload8(0, p1_arr);
        const float8 corr_v = (float8)(corr_arr[0], corr_arr[1], corr_arr[2], corr_arr[3],
                                       corr_arr[4], corr_arr[5], corr_arr[6], corr_arr[7]);

        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            o_acc[c] *= corr_v;
            const int d = d_sg + c * 16 + lane;
            const int8 vb0 = as_int8((uint8)(V_slm[0][0][d], V_slm[0][1][d], V_slm[0][2][d], V_slm[0][3][d],
                                             V_slm[0][4][d], V_slm[0][5][d], V_slm[0][6][d], V_slm[0][7][d]));
            o_acc[c] = intel_sub_group_bf16_bf16_matrix_mad_k16(p0_bf16, vb0, o_acc[c]);
            const int8 vb1 = as_int8((uint8)(V_slm[1][0][d], V_slm[1][1][d], V_slm[1][2][d], V_slm[1][3][d],
                                             V_slm[1][4][d], V_slm[1][5][d], V_slm[1][6][d], V_slm[1][7][d]));
            o_acc[c] = intel_sub_group_bf16_bf16_matrix_mad_k16(p1_bf16, vb1, o_acc[c]);
        }
        if (tid < 32 && i0 + 32 < n_steps) {
            const int idx = i0 + 32 + tid;
            pos_slm[tid] = (idx < n_steps) ? (is_sparse ? topk_idx[(long)m * topk + idx] : idx) : -1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) inv[r] = (esum[r] > 0.0f) ? (1.0f / esum[r]) : 0.0f;
    global ushort* out_m = out_bf16 + (long)m * (n_heads * 256L);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int d = d_sg + c * 16 + lane;
        const float8 ov = o_acc[c];
        if (h0 + 0 < n_heads) out_m[(long)(h0 + 0) * 256L + d] = nc_f2bf(ov.s0 * inv[0]);
        if (h0 + 1 < n_heads) out_m[(long)(h0 + 1) * 256L + d] = nc_f2bf(ov.s1 * inv[1]);
        if (h0 + 2 < n_heads) out_m[(long)(h0 + 2) * 256L + d] = nc_f2bf(ov.s2 * inv[2]);
        if (h0 + 3 < n_heads) out_m[(long)(h0 + 3) * 256L + d] = nc_f2bf(ov.s3 * inv[3]);
        if (h0 + 4 < n_heads) out_m[(long)(h0 + 4) * 256L + d] = nc_f2bf(ov.s4 * inv[4]);
        if (h0 + 5 < n_heads) out_m[(long)(h0 + 5) * 256L + d] = nc_f2bf(ov.s5 * inv[5]);
        if (h0 + 6 < n_heads) out_m[(long)(h0 + 6) * 256L + d] = nc_f2bf(ov.s6 * inv[6]);
        if (h0 + 7 < n_heads) out_m[(long)(h0 + 7) * 256L + d] = nc_f2bf(ov.s7 * inv[7]);
    }
}

// 32-Key-Per-Iter Direct-FP8 XMX DPAS Sparse/Dense MQA FlashAttention (8 SGs / 128 threads, zero K_slm, native_exp2).
// Reads packed 528B/row FP8 KV cache directly (2x lower KV DRAM bandwidth than BF16, zero 80K dequant scratch cliff)
// and unpacks via nc_fp8_u32_to_bf16x4 for bit-identical KV values to nc_dsa_kv_dequant_fp8_to_bf16 + bf16_xmx_prefill.
// Grid: (ceil(n_heads / 8), M, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_fp8_xmx_prefill_v2(
    global const ushort* restrict q_bf16,    // [M, q_stride] BF16
    global const uchar*  restrict kv_fp8,    // [max_seq, 528] FP8 KV (K[256] | V[256] | 4x float scales)
    global const int*    restrict topk_idx,  // [M, topk]
    global ushort*       restrict out_bf16,  // [M, n_heads * 256]
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale, const uint kv_blk
) {
    const int h0 = (int)get_group_id(0) * 8;
    const int m = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();        // 0..7 -> d_sg = sg * 32
    const int lane = (int)get_sub_group_local_id(); // 0..15
    if (h0 >= n_heads) return;

    const int d_sg = sg * 32;
    const int k_grp = sg >> 2;                     // 0: d=0..127, 1: d=128..255
    const int v_grp = lane >> 3;                   // 0: col16=0..112, 1: col16=128..240
    const float scale_log2 = scale * 1.4426950408889634f;
    global const ushort* q_base = q_bf16 + (long)m * q_stride;

    short8 q_reg[2];
    #pragma unroll
    for (int k_blk = 0; k_blk < 2; ++k_blk) {
        ushort qa[8];
        const int d = d_sg + k_blk * 16 + lane;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int hr = min(h0 + r, n_heads - 1);
            qa[r] = q_base[(long)hr * 256L + d];
        }
        q_reg[k_blk] = as_short8(vload8(0, qa));
    }

    float emax[8], esum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { emax[r] = -INFINITY; esum[r] = 0.0f; }
    float8 o_acc[2];
    o_acc[0] = (float8)(0.0f);
    o_acc[1] = (float8)(0.0f);

    local int   pos_slm[2][32];
    local float S_slm[2][8][8][16];
    local uint  V_slm[2][8][256] __attribute__((aligned(64)));

    const int n_steps = is_sparse ? topk : (start_pos + m + 1);
    const int kv_col16 = lane * 16;

    if (tid < 32) {
        pos_slm[0][tid] = (tid < n_steps) ? (is_sparse ? topk_idx[(long)m * topk + tid] : tid) : -1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int pbuf = 0;
    for (int i0 = 0; i0 < n_steps; i0 += 32) {
        #pragma unroll
        for (int h_i = 0; h_i < 2; ++h_i) {
            const int kp = pos_slm[pbuf][h_i * 16 + lane];
            int8 kb0 = (int8)(0), kb1 = (int8)(0);
            if (kp >= 0) {
                global const uchar* krow = kv_fp8 + nc_kv_off(kp, kv_blk, 528u);
                const float ksc256 = ((global const float*)(krow + 512))[k_grp] * 256.0f;
                const uint4 q0 = *(global const uint4*)(krow + d_sg);
                const uint4 q1 = *(global const uint4*)(krow + d_sg + 16);
                const uint4 a0 = nc_fp8_u32x2_to_bf16x8(q0.x, q0.y, ksc256);
                const uint4 a1 = nc_fp8_u32x2_to_bf16x8(q0.z, q0.w, ksc256);
                kb0 = as_int8((uint8)(a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w));
                const uint4 b0 = nc_fp8_u32x2_to_bf16x8(q1.x, q1.y, ksc256);
                const uint4 b1 = nc_fp8_u32x2_to_bf16x8(q1.z, q1.w, ksc256);
                kb1 = as_int8((uint8)(b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w));
            }
            float8 s_part = (float8)(0.0f);
            s_part = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[0], kb0, s_part);
            s_part = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[1], kb1, s_part);
            S_slm[h_i][sg][0][lane] = s_part.s0; S_slm[h_i][sg][1][lane] = s_part.s1;
            S_slm[h_i][sg][2][lane] = s_part.s2; S_slm[h_i][sg][3][lane] = s_part.s3;
            S_slm[h_i][sg][4][lane] = s_part.s4; S_slm[h_i][sg][5][lane] = s_part.s5;
            S_slm[h_i][sg][6][lane] = s_part.s6; S_slm[h_i][sg][7][lane] = s_part.s7;

            const int kvp0 = pos_slm[pbuf][h_i * 16 + sg * 2];
            const int kvp1 = pos_slm[pbuf][h_i * 16 + sg * 2 + 1];
            uint4 v0a = (uint4)(0u), v0b = (uint4)(0u), v1a = (uint4)(0u), v1b = (uint4)(0u);
            if (kvp0 >= 0) {
                global const uchar* vr0 = kv_fp8 + nc_kv_off(kvp0, kv_blk, 528u);
                const float s0 = ((global const float*)(vr0 + 512))[2 + v_grp] * 256.0f;
                const uint4 qv0 = *(global const uint4*)(vr0 + 256 + kv_col16);
                v0a = nc_fp8_u32x2_to_bf16x8(qv0.x, qv0.y, s0);
                v0b = nc_fp8_u32x2_to_bf16x8(qv0.z, qv0.w, s0);
            }
            if (kvp1 >= 0) {
                global const uchar* vr1 = kv_fp8 + nc_kv_off(kvp1, kv_blk, 528u);
                const float s1 = ((global const float*)(vr1 + 512))[2 + v_grp] * 256.0f;
                const uint4 qv1 = *(global const uint4*)(vr1 + 256 + kv_col16);
                v1a = nc_fp8_u32x2_to_bf16x8(qv1.x, qv1.y, s1);
                v1b = nc_fp8_u32x2_to_bf16x8(qv1.z, qv1.w, s1);
            }
            local uint4* vdst = (local uint4*)(&V_slm[h_i][sg][kv_col16]);
            vdst[0] = (uint4)((v0a.x & 0xFFFFu) | ((v1a.x & 0xFFFFu) << 16), (v0a.x >> 16) | (v1a.x & 0xFFFF0000u),
                              (v0a.y & 0xFFFFu) | ((v1a.y & 0xFFFFu) << 16), (v0a.y >> 16) | (v1a.y & 0xFFFF0000u));
            vdst[1] = (uint4)((v0a.z & 0xFFFFu) | ((v1a.z & 0xFFFFu) << 16), (v0a.z >> 16) | (v1a.z & 0xFFFF0000u),
                              (v0a.w & 0xFFFFu) | ((v1a.w & 0xFFFFu) << 16), (v0a.w >> 16) | (v1a.w & 0xFFFF0000u));
            vdst[2] = (uint4)((v0b.x & 0xFFFFu) | ((v1b.x & 0xFFFFu) << 16), (v0b.x >> 16) | (v1b.x & 0xFFFF0000u),
                              (v0b.y & 0xFFFFu) | ((v1b.y & 0xFFFFu) << 16), (v0b.y >> 16) | (v1b.y & 0xFFFF0000u));
            vdst[3] = (uint4)((v0b.z & 0xFFFFu) | ((v1b.z & 0xFFFFu) << 16), (v0b.z >> 16) | (v1b.z & 0xFFFF0000u),
                              (v0b.w & 0xFFFFu) | ((v1b.w & 0xFFFFu) << 16), (v0b.w >> 16) | (v1b.w & 0xFFFF0000u));
        }
        const int kp0 = pos_slm[pbuf][lane];
        const int kp1 = pos_slm[pbuf][16 + lane];
        const int nbuf = pbuf ^ 1;
        if (tid < 32 && i0 + 32 < n_steps) {
            const int idx = i0 + 32 + tid;
            pos_slm[nbuf][tid] = (idx < n_steps) ? (is_sparse ? topk_idx[(long)m * topk + idx] : idx) : -1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        short p0_arr[8], p1_arr[8];
        float corr_arr[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float a0 = (S_slm[0][0][r][lane] + S_slm[0][1][r][lane]) + (S_slm[0][2][r][lane] + S_slm[0][3][r][lane]);
            const float b0 = (S_slm[0][4][r][lane] + S_slm[0][5][r][lane]) + (S_slm[0][6][r][lane] + S_slm[0][7][r][lane]);
            const float sc0 = (kp0 >= 0) ? ((a0 + b0) * scale_log2) : -INFINITY;

            const float a1 = (S_slm[1][0][r][lane] + S_slm[1][1][r][lane]) + (S_slm[1][2][r][lane] + S_slm[1][3][r][lane]);
            const float b1 = (S_slm[1][4][r][lane] + S_slm[1][5][r][lane]) + (S_slm[1][6][r][lane] + S_slm[1][7][r][lane]);
            const float sc1 = (kp1 >= 0) ? ((a1 + b1) * scale_log2) : -INFINITY;

            const float tmax = sub_group_reduce_max(fmax(sc0, sc1));
            const float nmax = fmax(emax[r], tmax);
            const float corr = (emax[r] == -INFINITY || nmax == -INFINITY) ? 0.0f : native_exp2(emax[r] - nmax);
            const float pv0 = (kp0 >= 0 && nmax > -INFINITY) ? native_exp2(sc0 - nmax) : 0.0f;
            const float pv1 = (kp1 >= 0 && nmax > -INFINITY) ? native_exp2(sc1 - nmax) : 0.0f;
            esum[r] = esum[r] * corr + sub_group_reduce_add(pv0 + pv1);
            emax[r] = nmax;
            corr_arr[r] = corr;
            p0_arr[r] = (short)nc_f2bf(pv0);
            p1_arr[r] = (short)nc_f2bf(pv1);
        }
        const short8 p0_bf16 = vload8(0, p0_arr);
        const short8 p1_bf16 = vload8(0, p1_arr);
        const float8 corr_v = (float8)(corr_arr[0], corr_arr[1], corr_arr[2], corr_arr[3],
                                       corr_arr[4], corr_arr[5], corr_arr[6], corr_arr[7]);

        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            o_acc[c] *= corr_v;
            const int d = d_sg + c * 16 + lane;
            const int8 vb0 = as_int8((uint8)(V_slm[0][0][d], V_slm[0][1][d], V_slm[0][2][d], V_slm[0][3][d],
                                             V_slm[0][4][d], V_slm[0][5][d], V_slm[0][6][d], V_slm[0][7][d]));
            o_acc[c] = intel_sub_group_bf16_bf16_matrix_mad_k16(p0_bf16, vb0, o_acc[c]);
            const int8 vb1 = as_int8((uint8)(V_slm[1][0][d], V_slm[1][1][d], V_slm[1][2][d], V_slm[1][3][d],
                                             V_slm[1][4][d], V_slm[1][5][d], V_slm[1][6][d], V_slm[1][7][d]));
            o_acc[c] = intel_sub_group_bf16_bf16_matrix_mad_k16(p1_bf16, vb1, o_acc[c]);
        }
        pbuf = nbuf;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) inv[r] = (esum[r] > 0.0f) ? (1.0f / esum[r]) : 0.0f;
    global ushort* out_m = out_bf16 + (long)m * (n_heads * 256L);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int d = d_sg + c * 16 + lane;
        const float8 ov = o_acc[c];
        if (h0 + 0 < n_heads) out_m[(long)(h0 + 0) * 256L + d] = nc_f2bf(ov.s0 * inv[0]);
        if (h0 + 1 < n_heads) out_m[(long)(h0 + 1) * 256L + d] = nc_f2bf(ov.s1 * inv[1]);
        if (h0 + 2 < n_heads) out_m[(long)(h0 + 2) * 256L + d] = nc_f2bf(ov.s2 * inv[2]);
        if (h0 + 3 < n_heads) out_m[(long)(h0 + 3) * 256L + d] = nc_f2bf(ov.s3 * inv[3]);
        if (h0 + 4 < n_heads) out_m[(long)(h0 + 4) * 256L + d] = nc_f2bf(ov.s4 * inv[4]);
        if (h0 + 5 < n_heads) out_m[(long)(h0 + 5) * 256L + d] = nc_f2bf(ov.s5 * inv[5]);
        if (h0 + 6 < n_heads) out_m[(long)(h0 + 6) * 256L + d] = nc_f2bf(ov.s6 * inv[6]);
        if (h0 + 7 < n_heads) out_m[(long)(h0 + 7) * 256L + d] = nc_f2bf(ov.s7 * inv[7]);
    }
}
#endif

// ------------------------------------------------------------------------------------------------------------
// 7. Zero-CPU-Sync GPU-Direct P2P AllReduce for --tp 2 / --ep 2 (dual Arc Pro B70)
// ------------------------------------------------------------------------------------------------------------

// Small-M (M <= 32) in-place BF16 P2P AllReduce: peer-store + atomic arrival + bounded peer-flag wait + ordered add.
// Grid: (M, 1, 1), Local: (256, 1, 1). H must be multiple of 8 (3072 Nano, 4096 Flash).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_ar_bf16(
    global ushort*      restrict buf,        // [M, H] BF16 in-place
    global const ulong* restrict peer_bufs,  // [2] device ptrs to each rank's recv buf (2 slots x slot_stride ushorts)
    global const ulong* restrict peer_flags, // [2] device ptrs to each rank's flag array (uint[2])
    global uint*        restrict sync,       // [0] epoch, [8] arrival counter, [16] error flag
    const int rank, const int M, const int H, const int slot_stride
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int bail_slm;
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const int n_vec = H >> 3; // uint4 = 8 ushorts = 16 B
    const long row_off = (long)m * (long)H;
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
        ushort8 a = as_ushort8(src_v[v]);
        ushort8 b = as_ushort8(recv_v[v]);
        ushort8 s;
        if (rank == 0) {
            s = (ushort8)(nc_f2bf(nc_bf2f(a.s0) + nc_bf2f(b.s0)), nc_f2bf(nc_bf2f(a.s1) + nc_bf2f(b.s1)),
                          nc_f2bf(nc_bf2f(a.s2) + nc_bf2f(b.s2)), nc_f2bf(nc_bf2f(a.s3) + nc_bf2f(b.s3)),
                          nc_f2bf(nc_bf2f(a.s4) + nc_bf2f(b.s4)), nc_f2bf(nc_bf2f(a.s5) + nc_bf2f(b.s5)),
                          nc_f2bf(nc_bf2f(a.s6) + nc_bf2f(b.s6)), nc_f2bf(nc_bf2f(a.s7) + nc_bf2f(b.s7)));
        } else {
            s = (ushort8)(nc_f2bf(nc_bf2f(b.s0) + nc_bf2f(a.s0)), nc_f2bf(nc_bf2f(b.s1) + nc_bf2f(a.s1)),
                          nc_f2bf(nc_bf2f(b.s2) + nc_bf2f(a.s2)), nc_f2bf(nc_bf2f(b.s3) + nc_bf2f(a.s3)),
                          nc_f2bf(nc_bf2f(b.s4) + nc_bf2f(a.s4)), nc_f2bf(nc_bf2f(b.s5) + nc_bf2f(a.s5)),
                          nc_f2bf(nc_bf2f(b.s6) + nc_bf2f(a.s6)), nc_f2bf(nc_bf2f(b.s7) + nc_bf2f(a.s7)));
        }
        out_v[v] = as_uint4(s);
    }
}

// Small-M (M <= 32) Fused MoE Latent FP32 P2P AllReduce + BF16 round + RMSNorm -> out_bf16 [M, L].
// Zero CPU syncs, ONE kernel launch per MoE layer!
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_ar_latent_rmsnorm(
    global const float*  restrict local_f32,  // [M, L] FP32
    global const ushort* restrict norm_w,     // [L] BF16
    global ushort*       restrict out_bf16,   // [M, L] BF16
    global const ulong*  restrict peer_bufs,  // [2] device ptrs to each rank's recv buf (2 slots x slot_stride floats)
    global const ulong*  restrict peer_flags, // [2] device ptrs to each rank's flag array (uint[2])
    global uint*         restrict sync,       // [0] epoch, [8] arrival counter, [16] error flag
    const int rank, const int L, const int slot_stride, const float eps
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int bail_slm;
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const int n_vec = L >> 2;
    const long row_off = (long)m * (long)L;
    const long slot_off = (long)slot * (long)slot_stride;
    global const float4* src_v = (global const float4*)(local_f32 + row_off);
    global float4* pdst = (global float4*)(((global float*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);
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

    global const float* recv_f = ((global const float*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off;
    global const float* loc_f = local_f32 + row_off;
    float sum2 = 0.0f;
    for (int d = lid; d < L; d += 256) {
        float ab = nc_bfr((rank == 0) ? (loc_f[d] + recv_f[d]) : (recv_f[d] + loc_f[d]));
        out_bf16[row_off + d] = nc_f2bf(ab);
        sum2 += ab * ab;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (lid < 16) ? sg_red[lid] : 0.0f;
    if (lid < 16) total = sub_group_reduce_add(total);
    if (lid == 0) sg_red[0] = rsqrt(total / (float)L + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];
    for (int d = lid; d < L; d += 256) {
        float v = nc_bf2f(out_bf16[row_off + d]);
        out_bf16[row_off + d] = nc_f2bf(v * inv * nc_bf2f(norm_w[d]));
    }
}

// Small-M (M <= 32) Fused BF16 pre-add + P2P AllReduce: buf = AllReduce(bf16(buf + extra)) in ONE kernel (-28 launches/tok!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_ar_add_bf16(
    global ushort*       restrict buf,        // [M, H] BF16 in-place
    global const ushort* restrict extra,      // [M, H] BF16 (added before peer-store)
    global const ulong*  restrict peer_bufs,  // [2]
    global const ulong*  restrict peer_flags, // [2]
    global uint*         restrict sync,       // [0] epoch, [8] arrival counter, [16] error flag
    const int rank, const int M, const int H, const int slot_stride
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int bail_slm;
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const int n_vec = H >> 3;
    const long row_off = (long)m * (long)H;
    const long slot_off = (long)slot * (long)slot_stride;
    global uint4* src_v = (global uint4*)(buf + row_off);
    global const uint4* ext_v = (global const uint4*)(extra + row_off);
    global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);
    for (int v = lid; v < n_vec; v += 256) {
        ushort8 a = as_ushort8(src_v[v]);
        ushort8 e = as_ushort8(ext_v[v]);
        ushort8 sum = (ushort8)(
            nc_f2bf(nc_bf2f(a.s0) + nc_bf2f(e.s0)), nc_f2bf(nc_bf2f(a.s1) + nc_bf2f(e.s1)),
            nc_f2bf(nc_bf2f(a.s2) + nc_bf2f(e.s2)), nc_f2bf(nc_bf2f(a.s3) + nc_bf2f(e.s3)),
            nc_f2bf(nc_bf2f(a.s4) + nc_bf2f(e.s4)), nc_f2bf(nc_bf2f(a.s5) + nc_bf2f(e.s5)),
            nc_f2bf(nc_bf2f(a.s6) + nc_bf2f(e.s6)), nc_f2bf(nc_bf2f(a.s7) + nc_bf2f(e.s7)));
        uint4 u = as_uint4(sum);
        src_v[v] = u;
        pdst[v] = u;
    }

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
    for (int v = lid; v < n_vec; v += 256) {
        ushort8 a = as_ushort8(src_v[v]);
        ushort8 b = as_ushort8(recv_v[v]);
        ushort8 s;
        if (rank == 0) {
            s = (ushort8)(nc_f2bf(nc_bf2f(a.s0) + nc_bf2f(b.s0)), nc_f2bf(nc_bf2f(a.s1) + nc_bf2f(b.s1)),
                          nc_f2bf(nc_bf2f(a.s2) + nc_bf2f(b.s2)), nc_f2bf(nc_bf2f(a.s3) + nc_bf2f(b.s3)),
                          nc_f2bf(nc_bf2f(a.s4) + nc_bf2f(b.s4)), nc_f2bf(nc_bf2f(a.s5) + nc_bf2f(b.s5)),
                          nc_f2bf(nc_bf2f(a.s6) + nc_bf2f(b.s6)), nc_f2bf(nc_bf2f(a.s7) + nc_bf2f(b.s7)));
        } else {
            s = (ushort8)(nc_f2bf(nc_bf2f(b.s0) + nc_bf2f(a.s0)), nc_f2bf(nc_bf2f(b.s1) + nc_bf2f(a.s1)),
                          nc_f2bf(nc_bf2f(b.s2) + nc_bf2f(a.s2)), nc_f2bf(nc_bf2f(b.s3) + nc_bf2f(a.s3)),
                          nc_f2bf(nc_bf2f(b.s4) + nc_bf2f(a.s4)), nc_f2bf(nc_bf2f(b.s5) + nc_bf2f(a.s5)),
                          nc_f2bf(nc_bf2f(b.s6) + nc_bf2f(a.s6)), nc_f2bf(nc_bf2f(b.s7) + nc_bf2f(a.s7)));
        }
        src_v[v] = as_uint4(s);
    }
}

// Small-M (M <= 32) Fused MoE top-k weighted reduce + FP32 P2P AllReduce + BF16 round + RMSNorm -> out_bf16 [M, L].
// Eliminates 28 launches/tok + eliminates s_moe_lat_f32 global write/read (100% bit-exact ndiff=0)!
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_moe_reduce_ar_rmsnorm(
    global const ushort* restrict y_k,        // [M * top_k, L] BF16
    global const float*  restrict topk_w,     // [M, top_k]
    global const int*    restrict topk_ids,   // [M, top_k]
    global const ushort* restrict norm_w,     // [L] BF16
    global ushort*       restrict out_bf16,   // [M, L] BF16
    global const ulong*  restrict peer_bufs,  // [2]
    global const ulong*  restrict peer_flags, // [2]
    global uint*         restrict sync,       // [0] epoch, [8] arrival counter, [16] error flag
    const int rank_mode, const int top_k, const int L, const int slot_stride, const float eps
) {
    // rank_mode = rank | (mode << 8): 0 P2P exchange (peer store + flag wait), 1 and 2 the two halves of the same
    // arithmetic around a host relay (XE_TP_NO_P2P=1), so both transports give the same bits.
    const int rank = rank_mode & 1;
    const int xmode = rank_mode >> 8;
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int bail_slm;
    local float loc_slm[1536]; // fits L=768 (Nano) & L=1536 (Flash) = 6 KiB SLM!
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const long row_off = (long)m * (long)L;
    const long slot_off = (long)slot * (long)slot_stride;
    global float* pdst = ((global float*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off;

    for (int d = lid; d < L; d += 256) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int e = topk_ids[(long)m * top_k + k];
            if (e >= 0 && (e & 1) == rank) {
                acc += topk_w[(long)m * top_k + k] * nc_bf2f(y_k[((long)m * top_k + k) * L + d]);
            }
        }
        loc_slm[d] = acc;
        if (xmode != 2) pdst[d] = acc;
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (xmode == 1) return;               // host relay, phase 1: the contribution is in peer_bufs[peer]
    if (lid == 0 && xmode != 0) bail_slm = 0;  // phase 2: the peer's contribution is already in peer_bufs[rank]
    if (lid == 0 && xmode == 0) {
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

    global const float* recv_f = ((global const float*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off;
    float sum2 = 0.0f;
    // Same summation order as nc_tp2_ar_mix_moe_wide_read_bf16: a row keeps its bits whichever of the two kernels runs.
    if ((L & 3) == 0) {
        const int L4 = L >> 2;
        global const float4* recv_f4 = (global const float4*)recv_f;
        for (int i = lid; i < L4; i += 256) {
            const float4 rf = recv_f4[i];
            const int d0 = i << 2;
            const float a0 = nc_bfr((rank == 0) ? (loc_slm[d0 + 0] + rf.s0) : (rf.s0 + loc_slm[d0 + 0]));
            const float a1 = nc_bfr((rank == 0) ? (loc_slm[d0 + 1] + rf.s1) : (rf.s1 + loc_slm[d0 + 1]));
            const float a2 = nc_bfr((rank == 0) ? (loc_slm[d0 + 2] + rf.s2) : (rf.s2 + loc_slm[d0 + 2]));
            const float a3 = nc_bfr((rank == 0) ? (loc_slm[d0 + 3] + rf.s3) : (rf.s3 + loc_slm[d0 + 3]));
            loc_slm[d0 + 0] = a0; loc_slm[d0 + 1] = a1; loc_slm[d0 + 2] = a2; loc_slm[d0 + 3] = a3;
            sum2 += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        }
    } else {
        for (int d = lid; d < L; d += 256) {
            const float ab = nc_bfr((rank == 0) ? (loc_slm[d] + recv_f[d]) : (recv_f[d] + loc_slm[d]));
            loc_slm[d] = ab;
            sum2 += ab * ab;
        }
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (lid < 16) ? sg_red[lid] : 0.0f;
    if (lid < 16) total = sub_group_reduce_add(total);
    if (lid == 0) sg_red[0] = rsqrt(total / (float)L + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];
    for (int d = lid; d < L; d += 256) {
        out_bf16[row_off + d] = nc_f2bf(loc_slm[d] * inv * nc_bf2f(norm_w[d]));
    }
}

// Single-thread cross-GPU P2P barrier for large prefill chunks (M > 32) between d2d copy and reduce.
// Grid: (1, 1, 1), Local: (1, 1, 1)
kernel void nc_tp2_barrier_peer(
    global const ulong* restrict peer_flags, // [2]
    global uint*        restrict sync,       // [0] epoch, [16] error flag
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

// Ordered in-place BF16 add for large-M TP2 P2P and XE_TP_NO_P2P=1 host-relay fallback.
// Grid: (ceil(total / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_reduce_bf16(
    global ushort*       restrict acc,
    global const ushort* restrict peer_buf,
    const long total, const int rank
) {
    long idx = (long)get_global_id(0);
    if (idx >= total) return;
    float a = nc_bf2f(acc[idx]);
    float b = nc_bf2f(peer_buf[idx]);
    acc[idx] = nc_f2bf((rank == 0) ? (a + b) : (b + a));
}

// High-Occupancy Small-K (K <= 1024, M = 1..4) FP8 E4M3 (1x32 UE8M0) Decode/Verify GEMV (4 rows/WG Local=64 -> 2x WGs on gdp_wo & moe_up!).
// Grid: (ceil(N / 4), 1, 1), Local: (64, 1, 1)
// 128-GRF 0-SLM 0-Barrier 2-Rows/SG 256B-Burst Small-K FP8 E4M3 (1x32 UE8M0) Decode/Verify GEMV (M = 1..4)!
// Upgraded to Local=128 (8 SGs x 2 rows/SG = 16 rows/WG -> 2x A reuse & 4x fewer WGs, matching 89% MBU nc_fp8_u8_gemv_bf16!).
// Grid: (ceil(N / 16), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_smallk_gemv_bf16(
    global const ushort* restrict A,     // [M, a_stride] BF16
    global const uchar*  restrict W,     // [N, K] E4M3FN
    global const uchar*  restrict W_sc,  // [N, K/32] UE8M0
    global ushort*       restrict C,     // [M, c_stride] BF16
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    const int n0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 2;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N) return;
    const int has1 = (n0 + 1 < N);
    const int n1 = has1 ? (n0 + 1) : n0;

    const int K32 = K >> 5;
    // 4 blocks/step (uint2 = 8B/lane = 128B coalesced burst) -> ZERO idle lanes for K=384 (K32=12), 512, 768, 1024!
    const int bsub = lane >> 2, q4 = lane & 3;
    global const uchar* wrow0 = W + (size_t)n0 * (size_t)K;
    global const uchar* srow0 = W_sc + (size_t)n0 * (size_t)K32;
    global const uchar* wrow1 = W + (size_t)n1 * (size_t)K;
    global const uchar* srow1 = W_sc + (size_t)n1 * (size_t)K32;

    if (M == 1) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int kb0 = 0; kb0 < K32; kb0 += 4) {
            const int kb = kb0 + bsub;
            if (kb < K32) {
                const float sc0 = nc_e8m0_to_f((uint)srow0[kb]) * 256.0f;
                const float sc1 = nc_e8m0_to_f((uint)srow1[kb]) * 256.0f;
                const int k = (kb << 5) + (q4 << 3);
                const uint2 wq0 = *(global const uint2*)(wrow0 + k);
                const uint2 wq1 = *(global const uint2*)(wrow1 + k);
                const ushort8 a0 = as_ushort8(*(global const uint4*)(A + k));
                const float8 af0 = (float8)(nc_bf2f(a0.s0), nc_bf2f(a0.s1), nc_bf2f(a0.s2), nc_bf2f(a0.s3),
                                            nc_bf2f(a0.s4), nc_bf2f(a0.s5), nc_bf2f(a0.s6), nc_bf2f(a0.s7));
                {
                    const float8 p = af0 * nc_e4m3_u32x2_to_f8(wq0.x, wq0.y);
                    acc0 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc0;
                }
                {
                    const float8 p = af0 * nc_e4m3_u32x2_to_f8(wq1.x, wq1.y);
                    acc1 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc1;
                }
            }
        }
        const float t0 = sub_group_reduce_add(acc0);
        const float t1 = sub_group_reduce_add(acc1);
        if (lane == 0) {
            const size_t o0 = (size_t)(c_col_off + n0);
            C[o0] = nc_f2bf(t0);
            if (has1) C[o0 + 1] = nc_f2bf(t1);
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    for (int kb0 = 0; kb0 < K32; kb0 += 4) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const float sc0 = nc_e8m0_to_f((uint)srow0[kb]) * 256.0f;
            const float sc1 = nc_e8m0_to_f((uint)srow1[kb]) * 256.0f;
            const int k = (kb << 5) + (q4 << 3);
            const uint2 wq0 = *(global const uint2*)(wrow0 + k);
            const uint2 wq1 = *(global const uint2*)(wrow1 + k);
            const half8 wh0 = nc_e4m3_u32x2_to_h8(wq0.x, wq0.y);
            const half8 wh1 = nc_e4m3_u32x2_to_h8(wq1.x, wq1.y);
            #define NC_SK2R_DOT(ROW, ACC0, ACC1) { \
                const ushort8 u0 = as_ushort8(*(global const uint4*)(A + (size_t)(ROW) * (size_t)a_stride + k)); \
                const float8 af0 = (float8)(nc_bf2f(u0.s0), nc_bf2f(u0.s1), nc_bf2f(u0.s2), nc_bf2f(u0.s3), \
                                            nc_bf2f(u0.s4), nc_bf2f(u0.s5), nc_bf2f(u0.s6), nc_bf2f(u0.s7)); \
                { float8 p = af0 * convert_float8(wh0); ACC0 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc0; } \
                { float8 p = af0 * convert_float8(wh1); ACC1 += ((p.s0 + p.s1 + p.s2 + p.s3) + (p.s4 + p.s5 + p.s6 + p.s7)) * sc1; } \
            }
            NC_SK2R_DOT(0, a00, a10);
            NC_SK2R_DOT(1, a01, a11);
            if (M > 2) NC_SK2R_DOT(2, a02, a12);
            if (M > 3) NC_SK2R_DOT(3, a03, a13);
            #undef NC_SK2R_DOT
        }
    }
    const float r00 = sub_group_reduce_add(a00), r10 = sub_group_reduce_add(a10);
    const float r01 = sub_group_reduce_add(a01), r11 = sub_group_reduce_add(a11);
    const float r02 = (M > 2) ? sub_group_reduce_add(a02) : 0.0f;
    const float r12 = (M > 2) ? sub_group_reduce_add(a12) : 0.0f;
    const float r03 = (M > 3) ? sub_group_reduce_add(a03) : 0.0f;
    const float r13 = (M > 3) ? sub_group_reduce_add(a13) : 0.0f;
    if (lane == 0) {
        const size_t o0 = (size_t)(c_col_off + n0);
        C[o0] = nc_f2bf(r00);
        C[o0 + (size_t)c_stride] = nc_f2bf(r01);
        if (M > 2) C[o0 + (size_t)2 * c_stride] = nc_f2bf(r02);
        if (M > 3) C[o0 + (size_t)3 * c_stride] = nc_f2bf(r03);
        if (has1) {
            C[o0 + 1] = nc_f2bf(r10);
            C[o0 + 1 + (size_t)c_stride] = nc_f2bf(r11);
            if (M > 2) C[o0 + 1 + (size_t)2 * c_stride] = nc_f2bf(r12);
            if (M > 3) C[o0 + 1 + (size_t)3 * c_stride] = nc_f2bf(r13);
        }
    }
}

// Lean cross-GPU P2P barrier for 256-thread NemoChonk TP2 all-reduce kernels.
// Skips the redundant multi-WG arrival atomic/acq_rel fence when get_num_groups(0) == 1
// and polls the local peer flag with relaxed ordering before a single WG-wide acquire fence.
// Returns 0 when the caller must stop (peer timeout, or phase 1 of a host relay).
inline int nc_tp2_barrier_256(
    global const ulong* restrict peer_flags,
    global uint*        restrict sync,
    const int rank, const int peer, const int lid, const uint ep,
    local int* bail_slm, const int xmode
) {
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    // Host relay: phase 1 stops here (its contribution is in peer_bufs[peer]); phase 2 goes on with no flags,
    // the peer's contribution is already in peer_bufs[rank].
    if (xmode != 0) return xmode == 2;
    if (lid == 0) {
        int is_last = 1;
        if (get_num_groups(0) == 1u) {
            sync[0] = ep;
        } else {
            volatile global atomic_uint* cnt = (volatile global atomic_uint*)(sync + 8);
            const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
            is_last = ((int)old == (int)get_num_groups(0) - 1);
            if (is_last) {
                atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
                sync[0] = ep;
                atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            }
        }
        if (is_last) {
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        }
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        uint spins = 0u;
        while ((int)(atomic_load_explicit(&mf[peer], memory_order_relaxed, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; bail = 1; break; }
        }
        *bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (*bail_slm) return 0;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
    return 1;
}

// Small-M (M <= 32) Fused TP2 P2P AllReduce (+ optional pre-add extra) + Wide Residual Write + Next Read + RMSNorm!
// Eliminates 44 launches/tok + 44 intermediate [M, D] VRAM write/read roundtrips.
// Lean M==1 barrier + uint4 vectorized wide-residual/RMSNorm with zero register-array pressure.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_ar_wide_write_read_rmsnorm_bf16(
    global ushort*       restrict streams,      // [M, 3*D] updated in-place
    global const ushort* restrict update,       // [M, D] local partial
    global const ushort* restrict extra_update, // [M, D] optional local partial added before AR (when has_extra!=0)
    global const ushort* restrict write_logit,  // [3]
    global const ushort* restrict ret_logit,    // [3]
    global const ushort* restrict read_logit,   // [3]
    global const ushort* restrict norm_w,       // [D]
    global ushort*       restrict out_bf16,     // [M, D]
    global const ulong*  restrict peer_bufs,    // [2]
    global const ulong*  restrict peer_flags,   // [2]
    global uint*         restrict sync,         // [0] epoch, [8] arrival counter, [16] error flag
    const int rank_mode, const int D, const int slot_stride,
    const float max_forget, const float eps, const int has_extra
) {
    // rank_mode = rank | (mode << 8): 0 P2P exchange (peer store + flag wait), 1 and 2 the two halves of the same
    // arithmetic around a host relay (XE_TP_NO_P2P=1), so both transports give the same bits.
    const int rank = rank_mode & 1;
    const int xmode = rank_mode >> 8;
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int bail_slm;
    local float sg_red[16];
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const int n_vec = D >> 3;
    const long row_off = (long)m * (long)D;
    const long slot_off = (long)slot * (long)slot_stride;

    global const uint4* src_v = (global const uint4*)(update + row_off);
    global const uint4* ext_v = (global const uint4*)(extra_update + row_off);
    global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);
    global ushort* dst = out_bf16 + row_off;
    global uint4* dst_v = (global uint4*)dst;

    if (has_extra) {
        for (int v = lid; v < n_vec; v += 256) {
            const ushort8 a = as_ushort8(src_v[v]);
            const ushort8 e = as_ushort8(ext_v[v]);
            const ushort8 sum = (ushort8)(
                nc_f2bf(nc_bf2f(a.s0) + nc_bf2f(e.s0)), nc_f2bf(nc_bf2f(a.s1) + nc_bf2f(e.s1)),
                nc_f2bf(nc_bf2f(a.s2) + nc_bf2f(e.s2)), nc_f2bf(nc_bf2f(a.s3) + nc_bf2f(e.s3)),
                nc_f2bf(nc_bf2f(a.s4) + nc_bf2f(e.s4)), nc_f2bf(nc_bf2f(a.s5) + nc_bf2f(e.s5)),
                nc_f2bf(nc_bf2f(a.s6) + nc_bf2f(e.s6)), nc_f2bf(nc_bf2f(a.s7) + nc_bf2f(e.s7)));
            const uint4 u = as_uint4(sum);
            if (xmode != 2) pdst[v] = u;
            dst_v[v] = u;
        }
    } else {
        if (xmode != 2) for (int v = lid; v < n_vec; v += 256) pdst[v] = src_v[v];
    }

    // Hoist scalar logits ahead of the P2P spin so exp()/sigmoid() hides inside peer wait.
    const float w0 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[0]));
    const float w1 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[1]));
    const float w2 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[2]));
    const float r0 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[0]));
    const float r1 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[1]));
    const float r2 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[2]));
    const float f0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[0])));
    const float f1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[1])));
    const float f2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[2])));

    if (!nc_tp2_barrier_256(peer_flags, sync, rank, peer, lid, ep, &bail_slm, xmode)) return;

    global ushort* srow = streams + (long)m * 3L * D;
    global uint4* s0_v = (global uint4*)srow;
    global uint4* s1_v = (global uint4*)(srow + D);
    global uint4* s2_v = (global uint4*)(srow + 2 * D);
    global const uint4* loc_u_v = has_extra ? (global const uint4*)dst : src_v;
    global const uint4* recv_v = (global const uint4*)(((global ushort*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off);
    global const uint4* nw_v = (global const uint4*)norm_w;

    float sum2 = 0.0f;
    for (int v = lid; v < n_vec; v += 256) {
        const ushort8 av = as_ushort8(loc_u_v[v]);
        const ushort8 bv = as_ushort8(recv_v[v]);
        const ushort8 sv0 = as_ushort8(s0_v[v]);
        const ushort8 sv1 = as_ushort8(s1_v[v]);
        const ushort8 sv2 = as_ushort8(s2_v[v]);
        const float u0 = nc_bfr((rank == 0) ? (nc_bf2f(av.s0) + nc_bf2f(bv.s0)) : (nc_bf2f(bv.s0) + nc_bf2f(av.s0)));
        const float u1 = nc_bfr((rank == 0) ? (nc_bf2f(av.s1) + nc_bf2f(bv.s1)) : (nc_bf2f(bv.s1) + nc_bf2f(av.s1)));
        const float u2 = nc_bfr((rank == 0) ? (nc_bf2f(av.s2) + nc_bf2f(bv.s2)) : (nc_bf2f(bv.s2) + nc_bf2f(av.s2)));
        const float u3 = nc_bfr((rank == 0) ? (nc_bf2f(av.s3) + nc_bf2f(bv.s3)) : (nc_bf2f(bv.s3) + nc_bf2f(av.s3)));
        const float u4 = nc_bfr((rank == 0) ? (nc_bf2f(av.s4) + nc_bf2f(bv.s4)) : (nc_bf2f(bv.s4) + nc_bf2f(av.s4)));
        const float u5 = nc_bfr((rank == 0) ? (nc_bf2f(av.s5) + nc_bf2f(bv.s5)) : (nc_bf2f(bv.s5) + nc_bf2f(av.s5)));
        const float u6 = nc_bfr((rank == 0) ? (nc_bf2f(av.s6) + nc_bf2f(bv.s6)) : (nc_bf2f(bv.s6) + nc_bf2f(av.s6)));
        const float u7 = nc_bfr((rank == 0) ? (nc_bf2f(av.s7) + nc_bf2f(bv.s7)) : (nc_bf2f(bv.s7) + nc_bf2f(av.s7)));
        #define NC_WW_LANE(k, uk) \
            const float s0_##k = nc_bfr(nc_bf2f(sv0.s##k) * r0 + (uk) * w0); \
            const float s1_##k = nc_bfr(nc_bf2f(sv1.s##k) * r1 + (uk) * w1); \
            const float s2_##k = nc_bfr(nc_bf2f(sv2.s##k) * r2 + (uk) * w2); \
            const float xb_##k = nc_bfr(f0 * s0_##k + f1 * s1_##k + f2 * s2_##k); \
            sum2 += xb_##k * xb_##k;
        NC_WW_LANE(0, u0); NC_WW_LANE(1, u1); NC_WW_LANE(2, u2); NC_WW_LANE(3, u3);
        NC_WW_LANE(4, u4); NC_WW_LANE(5, u5); NC_WW_LANE(6, u6); NC_WW_LANE(7, u7);
        #undef NC_WW_LANE
        s0_v[v] = as_uint4((ushort8)(nc_f2bf(s0_0), nc_f2bf(s0_1), nc_f2bf(s0_2), nc_f2bf(s0_3),
                                     nc_f2bf(s0_4), nc_f2bf(s0_5), nc_f2bf(s0_6), nc_f2bf(s0_7)));
        s1_v[v] = as_uint4((ushort8)(nc_f2bf(s1_0), nc_f2bf(s1_1), nc_f2bf(s1_2), nc_f2bf(s1_3),
                                     nc_f2bf(s1_4), nc_f2bf(s1_5), nc_f2bf(s1_6), nc_f2bf(s1_7)));
        s2_v[v] = as_uint4((ushort8)(nc_f2bf(s2_0), nc_f2bf(s2_1), nc_f2bf(s2_2), nc_f2bf(s2_3),
                                     nc_f2bf(s2_4), nc_f2bf(s2_5), nc_f2bf(s2_6), nc_f2bf(s2_7)));
        dst_v[v] = as_uint4((ushort8)(nc_f2bf(xb_0), nc_f2bf(xb_1), nc_f2bf(xb_2), nc_f2bf(xb_3),
                                      nc_f2bf(xb_4), nc_f2bf(xb_5), nc_f2bf(xb_6), nc_f2bf(xb_7)));
    }
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float total = sub_group_reduce_add(sg_red[lid]);
        if (lid == 0) sg_red[0] = rsqrt(total / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];
    for (int v = lid; v < n_vec; v += 256) {
        const ushort8 xv = as_ushort8(dst_v[v]);
        const ushort8 nv = as_ushort8(nw_v[v]);
        dst_v[v] = as_uint4((ushort8)(
            nc_f2bf(nc_bf2f(xv.s0) * inv * nc_bf2f(nv.s0)), nc_f2bf(nc_bf2f(xv.s1) * inv * nc_bf2f(nv.s1)),
            nc_f2bf(nc_bf2f(xv.s2) * inv * nc_bf2f(nv.s2)), nc_f2bf(nc_bf2f(xv.s3) * inv * nc_bf2f(nv.s3)),
            nc_f2bf(nc_bf2f(xv.s4) * inv * nc_bf2f(nv.s4)), nc_f2bf(nc_bf2f(xv.s5) * inv * nc_bf2f(nv.s5)),
            nc_f2bf(nc_bf2f(xv.s6) * inv * nc_bf2f(nv.s6)), nc_f2bf(nc_bf2f(xv.s7) * inv * nc_bf2f(nv.s7))));
    }
}

// Small-M (M <= 32) Fused TP2 P2P AllReduce (+ optional pre-add extra) + Wide Residual Write + Dual Read + Dual RMSNorm!
// Eliminates 28 launches/tok + 28 intermediate [M, D] VRAM roundtrips at ShortcutMoE block boundaries.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_ar_wide_write_read2_rmsnorm_bf16(
    global ushort*       restrict streams,      // [M, 3*D] updated in-place
    global const ushort* restrict update,       // [M, D]
    global const ushort* restrict extra_update, // [M, D]
    global const ushort* restrict write_logit,  // [3]
    global const ushort* restrict ret_logit,    // [3]
    global const ushort* restrict read_logit0,  // [3]
    global const ushort* restrict norm_w0,      // [D]
    global ushort*       restrict out_bf16_0,   // [M, D]
    global const ushort* restrict read_logit1,  // [3]
    global const ushort* restrict norm_w1,      // [D]
    global ushort*       restrict out_bf16_1,   // [M, D]
    global const ulong*  restrict peer_bufs,    // [2]
    global const ulong*  restrict peer_flags,   // [2]
    global uint*         restrict sync,         // [0] epoch, [8] arrival counter, [16] error flag
    const int rank_mode, const int D, const int slot_stride,
    const float max_forget, const float eps, const int has_extra
) {
    // rank_mode = rank | (mode << 8): 0 P2P exchange (peer store + flag wait), 1 and 2 the two halves of the same
    // arithmetic around a host relay (XE_TP_NO_P2P=1), so both transports give the same bits.
    const int rank = rank_mode & 1;
    const int xmode = rank_mode >> 8;
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int bail_slm;
    local float sg_red0[16], sg_red1[16];
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const int n_vec = D >> 3;
    const long row_off = (long)m * (long)D;
    const long slot_off = (long)slot * (long)slot_stride;

    global const uint4* src_v = (global const uint4*)(update + row_off);
    global const uint4* ext_v = (global const uint4*)(extra_update + row_off);
    global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);
    global ushort* dst0 = out_bf16_0 + row_off;
    global ushort* dst1 = out_bf16_1 + row_off;
    global uint4* dst0_v = (global uint4*)dst0;
    global uint4* dst1_v = (global uint4*)dst1;

    if (has_extra) {
        for (int v = lid; v < n_vec; v += 256) {
            const ushort8 a = as_ushort8(src_v[v]);
            const ushort8 e = as_ushort8(ext_v[v]);
            const ushort8 sum = (ushort8)(
                nc_f2bf(nc_bf2f(a.s0) + nc_bf2f(e.s0)), nc_f2bf(nc_bf2f(a.s1) + nc_bf2f(e.s1)),
                nc_f2bf(nc_bf2f(a.s2) + nc_bf2f(e.s2)), nc_f2bf(nc_bf2f(a.s3) + nc_bf2f(e.s3)),
                nc_f2bf(nc_bf2f(a.s4) + nc_bf2f(e.s4)), nc_f2bf(nc_bf2f(a.s5) + nc_bf2f(e.s5)),
                nc_f2bf(nc_bf2f(a.s6) + nc_bf2f(e.s6)), nc_f2bf(nc_bf2f(a.s7) + nc_bf2f(e.s7)));
            const uint4 u = as_uint4(sum);
            if (xmode != 2) pdst[v] = u;
            dst0_v[v] = u;
        }
    } else {
        if (xmode != 2) for (int v = lid; v < n_vec; v += 256) pdst[v] = src_v[v];
    }

    const float w0 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[0]));
    const float w1 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[1]));
    const float w2 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[2]));
    const float r0 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[0]));
    const float r1 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[1]));
    const float r2 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[2]));
    const float a0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[0])));
    const float a1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[1])));
    const float a2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[2])));
    const float b0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[0])));
    const float b1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[1])));
    const float b2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[2])));

    if (!nc_tp2_barrier_256(peer_flags, sync, rank, peer, lid, ep, &bail_slm, xmode)) return;

    global ushort* srow = streams + (long)m * 3L * D;
    global uint4* s0_v = (global uint4*)srow;
    global uint4* s1_v = (global uint4*)(srow + D);
    global uint4* s2_v = (global uint4*)(srow + 2 * D);
    global const uint4* loc_u_v = has_extra ? (global const uint4*)dst0 : src_v;
    global const uint4* recv_v = (global const uint4*)(((global ushort*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off);
    global const uint4* nw0_v = (global const uint4*)norm_w0;
    global const uint4* nw1_v = (global const uint4*)norm_w1;

    float sum2_0 = 0.0f, sum2_1 = 0.0f;
    for (int v = lid; v < n_vec; v += 256) {
        const ushort8 av = as_ushort8(loc_u_v[v]);
        const ushort8 bv = as_ushort8(recv_v[v]);
        const ushort8 sv0 = as_ushort8(s0_v[v]);
        const ushort8 sv1 = as_ushort8(s1_v[v]);
        const ushort8 sv2 = as_ushort8(s2_v[v]);
        const float u0 = nc_bfr((rank == 0) ? (nc_bf2f(av.s0) + nc_bf2f(bv.s0)) : (nc_bf2f(bv.s0) + nc_bf2f(av.s0)));
        const float u1 = nc_bfr((rank == 0) ? (nc_bf2f(av.s1) + nc_bf2f(bv.s1)) : (nc_bf2f(bv.s1) + nc_bf2f(av.s1)));
        const float u2 = nc_bfr((rank == 0) ? (nc_bf2f(av.s2) + nc_bf2f(bv.s2)) : (nc_bf2f(bv.s2) + nc_bf2f(av.s2)));
        const float u3 = nc_bfr((rank == 0) ? (nc_bf2f(av.s3) + nc_bf2f(bv.s3)) : (nc_bf2f(bv.s3) + nc_bf2f(av.s3)));
        const float u4 = nc_bfr((rank == 0) ? (nc_bf2f(av.s4) + nc_bf2f(bv.s4)) : (nc_bf2f(bv.s4) + nc_bf2f(av.s4)));
        const float u5 = nc_bfr((rank == 0) ? (nc_bf2f(av.s5) + nc_bf2f(bv.s5)) : (nc_bf2f(bv.s5) + nc_bf2f(av.s5)));
        const float u6 = nc_bfr((rank == 0) ? (nc_bf2f(av.s6) + nc_bf2f(bv.s6)) : (nc_bf2f(bv.s6) + nc_bf2f(av.s6)));
        const float u7 = nc_bfr((rank == 0) ? (nc_bf2f(av.s7) + nc_bf2f(bv.s7)) : (nc_bf2f(bv.s7) + nc_bf2f(av.s7)));
        #define NC_WW2_LANE(k, uk) \
            const float s0_##k = nc_bfr(nc_bf2f(sv0.s##k) * r0 + (uk) * w0); \
            const float s1_##k = nc_bfr(nc_bf2f(sv1.s##k) * r1 + (uk) * w1); \
            const float s2_##k = nc_bfr(nc_bf2f(sv2.s##k) * r2 + (uk) * w2); \
            const float x0_##k = nc_bfr(a0 * s0_##k + a1 * s1_##k + a2 * s2_##k); \
            const float x1_##k = nc_bfr(b0 * s0_##k + b1 * s1_##k + b2 * s2_##k); \
            sum2_0 += x0_##k * x0_##k; \
            sum2_1 += x1_##k * x1_##k;
        NC_WW2_LANE(0, u0); NC_WW2_LANE(1, u1); NC_WW2_LANE(2, u2); NC_WW2_LANE(3, u3);
        NC_WW2_LANE(4, u4); NC_WW2_LANE(5, u5); NC_WW2_LANE(6, u6); NC_WW2_LANE(7, u7);
        #undef NC_WW2_LANE
        s0_v[v] = as_uint4((ushort8)(nc_f2bf(s0_0), nc_f2bf(s0_1), nc_f2bf(s0_2), nc_f2bf(s0_3),
                                     nc_f2bf(s0_4), nc_f2bf(s0_5), nc_f2bf(s0_6), nc_f2bf(s0_7)));
        s1_v[v] = as_uint4((ushort8)(nc_f2bf(s1_0), nc_f2bf(s1_1), nc_f2bf(s1_2), nc_f2bf(s1_3),
                                     nc_f2bf(s1_4), nc_f2bf(s1_5), nc_f2bf(s1_6), nc_f2bf(s1_7)));
        s2_v[v] = as_uint4((ushort8)(nc_f2bf(s2_0), nc_f2bf(s2_1), nc_f2bf(s2_2), nc_f2bf(s2_3),
                                     nc_f2bf(s2_4), nc_f2bf(s2_5), nc_f2bf(s2_6), nc_f2bf(s2_7)));
        dst0_v[v] = as_uint4((ushort8)(nc_f2bf(x0_0), nc_f2bf(x0_1), nc_f2bf(x0_2), nc_f2bf(x0_3),
                                       nc_f2bf(x0_4), nc_f2bf(x0_5), nc_f2bf(x0_6), nc_f2bf(x0_7)));
        dst1_v[v] = as_uint4((ushort8)(nc_f2bf(x1_0), nc_f2bf(x1_1), nc_f2bf(x1_2), nc_f2bf(x1_3),
                                       nc_f2bf(x1_4), nc_f2bf(x1_5), nc_f2bf(x1_6), nc_f2bf(x1_7)));
    }
    const float sgs0 = sub_group_reduce_add(sum2_0);
    const float sgs1 = sub_group_reduce_add(sum2_1);
    if (get_sub_group_local_id() == 0) {
        sg_red0[get_sub_group_id()] = sgs0;
        sg_red1[get_sub_group_id()] = sgs1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float t0 = sub_group_reduce_add(sg_red0[lid]);
        const float t1 = sub_group_reduce_add(sg_red1[lid]);
        if (lid == 0) {
            sg_red0[0] = rsqrt(t0 / (float)D + eps);
            sg_red1[0] = rsqrt(t1 / (float)D + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv0 = sg_red0[0];
    const float inv1 = sg_red1[0];
    for (int v = lid; v < n_vec; v += 256) {
        const ushort8 x0v = as_ushort8(dst0_v[v]);
        const ushort8 x1v = as_ushort8(dst1_v[v]);
        const ushort8 n0v = as_ushort8(nw0_v[v]);
        const ushort8 n1v = as_ushort8(nw1_v[v]);
        dst0_v[v] = as_uint4((ushort8)(
            nc_f2bf(nc_bf2f(x0v.s0) * inv0 * nc_bf2f(n0v.s0)), nc_f2bf(nc_bf2f(x0v.s1) * inv0 * nc_bf2f(n0v.s1)),
            nc_f2bf(nc_bf2f(x0v.s2) * inv0 * nc_bf2f(n0v.s2)), nc_f2bf(nc_bf2f(x0v.s3) * inv0 * nc_bf2f(n0v.s3)),
            nc_f2bf(nc_bf2f(x0v.s4) * inv0 * nc_bf2f(n0v.s4)), nc_f2bf(nc_bf2f(x0v.s5) * inv0 * nc_bf2f(n0v.s5)),
            nc_f2bf(nc_bf2f(x0v.s6) * inv0 * nc_bf2f(n0v.s6)), nc_f2bf(nc_bf2f(x0v.s7) * inv0 * nc_bf2f(n0v.s7))));
        dst1_v[v] = as_uint4((ushort8)(
            nc_f2bf(nc_bf2f(x1v.s0) * inv1 * nc_bf2f(n1v.s0)), nc_f2bf(nc_bf2f(x1v.s1) * inv1 * nc_bf2f(n1v.s1)),
            nc_f2bf(nc_bf2f(x1v.s2) * inv1 * nc_bf2f(n1v.s2)), nc_f2bf(nc_bf2f(x1v.s3) * inv1 * nc_bf2f(n1v.s3)),
            nc_f2bf(nc_bf2f(x1v.s4) * inv1 * nc_bf2f(n1v.s4)), nc_f2bf(nc_bf2f(x1v.s5) * inv1 * nc_bf2f(n1v.s5)),
            nc_f2bf(nc_bf2f(x1v.s6) * inv1 * nc_bf2f(n1v.s6)), nc_f2bf(nc_bf2f(x1v.s7) * inv1 * nc_bf2f(n1v.s7))));
    }
}

#ifndef NC_DECODE128_ONLY
// Large-M (M > 32) INT8 Per-Row Quantized P2P Pack -> peer_slot (cuts PCIe AllReduce bytes in HALF: 1B/elem + 4B scale!).
// peer_slot layout: [M, H] char followed at byte offset ((M * H + 15) & ~15) by [M] float row scales.
// Single-pass register-cached INT8 Per-Row Quantized Pack (+ optional fused in-place src += extra & row_off for 2-half pipelining!).
// Grid: (rows_to_pack, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_ar_pack_i8_p2p(
    global ushort*       restrict src,      // [total_M, H] BF16 (updated in-place when has_extra != 0)
    global const ushort* restrict extra,    // [total_M, H] BF16 (may alias src when has_extra == 0)
    global uchar*        restrict peer_dst, // local or peer dst base
    const int total_M, const int H, const int row_off, const int has_extra
) {
    const int m = row_off + (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    global ushort* srow = src + (long)m * H;
    global const ushort* erow = extra + (long)m * H;
    const int n16 = H >> 4;
    global uint4* dst16 = (global uint4*)(peer_dst + (long)m * H);
    const long sc_off = (((long)total_M * (long)H + 15L) & ~15L);
    local float sg_max[16];

    if (n16 <= 256) {
        // Single-pass register-cached path (covers Nano H=3072 -> n16=192 AND Flash H=4096 -> n16=256!)
        ushort8 a = (ushort8)(0), b = (ushort8)(0);
        float amax = 0.0f;
        if (lid < n16) {
            const int d = lid << 4;
            a = as_ushort8(*(global const uint4*)(srow + d));
            b = as_ushort8(*(global const uint4*)(srow + d + 8));
            if (has_extra) {
                const ushort8 ea = as_ushort8(*(global const uint4*)(erow + d));
                const ushort8 eb = as_ushort8(*(global const uint4*)(erow + d + 8));
                a = (ushort8)(nc_f2bf(nc_bf2f(a.s0) + nc_bf2f(ea.s0)), nc_f2bf(nc_bf2f(a.s1) + nc_bf2f(ea.s1)),
                              nc_f2bf(nc_bf2f(a.s2) + nc_bf2f(ea.s2)), nc_f2bf(nc_bf2f(a.s3) + nc_bf2f(ea.s3)),
                              nc_f2bf(nc_bf2f(a.s4) + nc_bf2f(ea.s4)), nc_f2bf(nc_bf2f(a.s5) + nc_bf2f(ea.s5)),
                              nc_f2bf(nc_bf2f(a.s6) + nc_bf2f(ea.s6)), nc_f2bf(nc_bf2f(a.s7) + nc_bf2f(ea.s7)));
                b = (ushort8)(nc_f2bf(nc_bf2f(b.s0) + nc_bf2f(eb.s0)), nc_f2bf(nc_bf2f(b.s1) + nc_bf2f(eb.s1)),
                              nc_f2bf(nc_bf2f(b.s2) + nc_bf2f(eb.s2)), nc_f2bf(nc_bf2f(b.s3) + nc_bf2f(eb.s3)),
                              nc_f2bf(nc_bf2f(b.s4) + nc_bf2f(eb.s4)), nc_f2bf(nc_bf2f(b.s5) + nc_bf2f(eb.s5)),
                              nc_f2bf(nc_bf2f(b.s6) + nc_bf2f(eb.s6)), nc_f2bf(nc_bf2f(b.s7) + nc_bf2f(eb.s7)));
                *(global uint4*)(srow + d) = as_uint4(a);
                *(global uint4*)(srow + d + 8) = as_uint4(b);
            }
            amax = fmax(fmax(fmax(fabs(nc_bf2f(a.s0)), fabs(nc_bf2f(a.s1))), fmax(fabs(nc_bf2f(a.s2)), fabs(nc_bf2f(a.s3)))),
                        fmax(fmax(fabs(nc_bf2f(a.s4)), fabs(nc_bf2f(a.s5))), fmax(fabs(nc_bf2f(a.s6)), fabs(nc_bf2f(a.s7)))));
            const float amaxb = fmax(fmax(fmax(fabs(nc_bf2f(b.s0)), fabs(nc_bf2f(b.s1))), fmax(fabs(nc_bf2f(b.s2)), fabs(nc_bf2f(b.s3)))),
                                     fmax(fmax(fabs(nc_bf2f(b.s4)), fabs(nc_bf2f(b.s5))), fmax(fabs(nc_bf2f(b.s6)), fabs(nc_bf2f(b.s7)))));
            amax = fmax(amax, amaxb);
        }
        const float sm = sub_group_reduce_max(amax);
        if (get_sub_group_local_id() == 0) sg_max[get_sub_group_id()] = sm;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 16) {
            const float gm = sub_group_reduce_max(sg_max[lid]);
            if (lid == 0) sg_max[0] = gm;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float gmax = sg_max[0];
        const float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
        const float inv_sc = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
        if (lid == 0) ((global float*)(peer_dst + sc_off))[m] = sc;
        if (lid < n16) {
            const uint p0 = ((uint)(clamp((int)rint(nc_bf2f(a.s0) * inv_sc), -127, 127) & 0xFF))
                          | (((uint)(clamp((int)rint(nc_bf2f(a.s1) * inv_sc), -127, 127) & 0xFF)) << 8)
                          | (((uint)(clamp((int)rint(nc_bf2f(a.s2) * inv_sc), -127, 127) & 0xFF)) << 16)
                          | (((uint)(clamp((int)rint(nc_bf2f(a.s3) * inv_sc), -127, 127) & 0xFF)) << 24);
            const uint p1 = ((uint)(clamp((int)rint(nc_bf2f(a.s4) * inv_sc), -127, 127) & 0xFF))
                          | (((uint)(clamp((int)rint(nc_bf2f(a.s5) * inv_sc), -127, 127) & 0xFF)) << 8)
                          | (((uint)(clamp((int)rint(nc_bf2f(a.s6) * inv_sc), -127, 127) & 0xFF)) << 16)
                          | (((uint)(clamp((int)rint(nc_bf2f(a.s7) * inv_sc), -127, 127) & 0xFF)) << 24);
            const uint p2 = ((uint)(clamp((int)rint(nc_bf2f(b.s0) * inv_sc), -127, 127) & 0xFF))
                          | (((uint)(clamp((int)rint(nc_bf2f(b.s1) * inv_sc), -127, 127) & 0xFF)) << 8)
                          | (((uint)(clamp((int)rint(nc_bf2f(b.s2) * inv_sc), -127, 127) & 0xFF)) << 16)
                          | (((uint)(clamp((int)rint(nc_bf2f(b.s3) * inv_sc), -127, 127) & 0xFF)) << 24);
            const uint p3 = ((uint)(clamp((int)rint(nc_bf2f(b.s4) * inv_sc), -127, 127) & 0xFF))
                          | (((uint)(clamp((int)rint(nc_bf2f(b.s5) * inv_sc), -127, 127) & 0xFF)) << 8)
                          | (((uint)(clamp((int)rint(nc_bf2f(b.s6) * inv_sc), -127, 127) & 0xFF)) << 16)
                          | (((uint)(clamp((int)rint(nc_bf2f(b.s7) * inv_sc), -127, 127) & 0xFF)) << 24);
            dst16[lid] = (uint4)(p0, p1, p2, p3);
        }
        return;
    }

    float amax = 0.0f;
    for (int i = lid; i < n16; i += 256) {
        const int d = i << 4;
        ushort8 a = as_ushort8(*(global const uint4*)(srow + d));
        ushort8 b = as_ushort8(*(global const uint4*)(srow + d + 8));
        if (has_extra) {
            const ushort8 ea = as_ushort8(*(global const uint4*)(erow + d));
            const ushort8 eb = as_ushort8(*(global const uint4*)(erow + d + 8));
            a = (ushort8)(nc_f2bf(nc_bf2f(a.s0) + nc_bf2f(ea.s0)), nc_f2bf(nc_bf2f(a.s1) + nc_bf2f(ea.s1)),
                          nc_f2bf(nc_bf2f(a.s2) + nc_bf2f(ea.s2)), nc_f2bf(nc_bf2f(a.s3) + nc_bf2f(ea.s3)),
                          nc_f2bf(nc_bf2f(a.s4) + nc_bf2f(ea.s4)), nc_f2bf(nc_bf2f(a.s5) + nc_bf2f(ea.s5)),
                          nc_f2bf(nc_bf2f(a.s6) + nc_bf2f(ea.s6)), nc_f2bf(nc_bf2f(a.s7) + nc_bf2f(ea.s7)));
            b = (ushort8)(nc_f2bf(nc_bf2f(b.s0) + nc_bf2f(eb.s0)), nc_f2bf(nc_bf2f(b.s1) + nc_bf2f(eb.s1)),
                          nc_f2bf(nc_bf2f(b.s2) + nc_bf2f(eb.s2)), nc_f2bf(nc_bf2f(b.s3) + nc_bf2f(eb.s3)),
                          nc_f2bf(nc_bf2f(b.s4) + nc_bf2f(eb.s4)), nc_f2bf(nc_bf2f(b.s5) + nc_bf2f(eb.s5)),
                          nc_f2bf(nc_bf2f(b.s6) + nc_bf2f(eb.s6)), nc_f2bf(nc_bf2f(b.s7) + nc_bf2f(eb.s7)));
            *(global uint4*)(srow + d) = as_uint4(a);
            *(global uint4*)(srow + d + 8) = as_uint4(b);
        }
        amax = fmax(amax, fmax(fmax(fmax(fabs(nc_bf2f(a.s0)), fabs(nc_bf2f(a.s1))), fmax(fabs(nc_bf2f(a.s2)), fabs(nc_bf2f(a.s3)))),
                               fmax(fmax(fabs(nc_bf2f(a.s4)), fabs(nc_bf2f(a.s5))), fmax(fabs(nc_bf2f(a.s6)), fabs(nc_bf2f(a.s7))))));
        amax = fmax(amax, fmax(fmax(fmax(fabs(nc_bf2f(b.s0)), fabs(nc_bf2f(b.s1))), fmax(fabs(nc_bf2f(b.s2)), fabs(nc_bf2f(b.s3)))),
                               fmax(fmax(fabs(nc_bf2f(b.s4)), fabs(nc_bf2f(b.s5))), fmax(fabs(nc_bf2f(b.s6)), fabs(nc_bf2f(b.s7))))));
    }
    const float sm = sub_group_reduce_max(amax);
    if (get_sub_group_local_id() == 0) sg_max[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float gm = sub_group_reduce_max(sg_max[lid]);
        if (lid == 0) sg_max[0] = gm;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float gmax = sg_max[0];
    const float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
    const float inv_sc = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (lid == 0) ((global float*)(peer_dst + sc_off))[m] = sc;

    for (int i = lid; i < n16; i += 256) {
        const int d = i << 4;
        const ushort8 a = as_ushort8(*(global const uint4*)(srow + d));
        const ushort8 b = as_ushort8(*(global const uint4*)(srow + d + 8));
        const uint p0 = ((uint)(clamp((int)rint(nc_bf2f(a.s0) * inv_sc), -127, 127) & 0xFF))
                      | (((uint)(clamp((int)rint(nc_bf2f(a.s1) * inv_sc), -127, 127) & 0xFF)) << 8)
                      | (((uint)(clamp((int)rint(nc_bf2f(a.s2) * inv_sc), -127, 127) & 0xFF)) << 16)
                      | (((uint)(clamp((int)rint(nc_bf2f(a.s3) * inv_sc), -127, 127) & 0xFF)) << 24);
        const uint p1 = ((uint)(clamp((int)rint(nc_bf2f(a.s4) * inv_sc), -127, 127) & 0xFF))
                      | (((uint)(clamp((int)rint(nc_bf2f(a.s5) * inv_sc), -127, 127) & 0xFF)) << 8)
                      | (((uint)(clamp((int)rint(nc_bf2f(a.s6) * inv_sc), -127, 127) & 0xFF)) << 16)
                      | (((uint)(clamp((int)rint(nc_bf2f(a.s7) * inv_sc), -127, 127) & 0xFF)) << 24);
        const uint p2 = ((uint)(clamp((int)rint(nc_bf2f(b.s0) * inv_sc), -127, 127) & 0xFF))
                      | (((uint)(clamp((int)rint(nc_bf2f(b.s1) * inv_sc), -127, 127) & 0xFF)) << 8)
                      | (((uint)(clamp((int)rint(nc_bf2f(b.s2) * inv_sc), -127, 127) & 0xFF)) << 16)
                      | (((uint)(clamp((int)rint(nc_bf2f(b.s3) * inv_sc), -127, 127) & 0xFF)) << 24);
        const uint p3 = ((uint)(clamp((int)rint(nc_bf2f(b.s4) * inv_sc), -127, 127) & 0xFF))
                      | (((uint)(clamp((int)rint(nc_bf2f(b.s5) * inv_sc), -127, 127) & 0xFF)) << 8)
                      | (((uint)(clamp((int)rint(nc_bf2f(b.s6) * inv_sc), -127, 127) & 0xFF)) << 16)
                      | (((uint)(clamp((int)rint(nc_bf2f(b.s7) * inv_sc), -127, 127) & 0xFF)) << 24);
        dst16[i] = (uint4)(p0, p1, p2, p3);
    }
}

// Large-M (M > 32) INT8 Per-Row Dequant + In-Place BF16 Add from my_slot (vectorized uint4 = 16B loads!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_ar_unpack_add_i8(
    global ushort*      restrict acc,     // [M, H] BF16 in-place
    global const uchar* restrict my_recv, // local recv slot base
    const int M, const int H
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const long sc_off = (((long)M * (long)H + 15L) & ~15L);
    const float sc = ((global const float*)(my_recv + sc_off))[m];
    global ushort* arow = acc + (long)m * H;
    global const char* qrow = (global const char*)(my_recv + (long)m * H);
    const int n16 = H >> 4;
    for (int i = lid; i < n16; i += 256) {
        const int d = i << 4;
        const char16 q = vload16(0, qrow + d);
        global uint4* ap = (global uint4*)(arow + d);
        const ushort8 a0 = as_ushort8(ap[0]);
        const ushort8 a1 = as_ushort8(ap[1]);
        const ushort8 o0 = (ushort8)(
            nc_f2bf(nc_bf2f(a0.s0) + (float)q.s0 * sc), nc_f2bf(nc_bf2f(a0.s1) + (float)q.s1 * sc),
            nc_f2bf(nc_bf2f(a0.s2) + (float)q.s2 * sc), nc_f2bf(nc_bf2f(a0.s3) + (float)q.s3 * sc),
            nc_f2bf(nc_bf2f(a0.s4) + (float)q.s4 * sc), nc_f2bf(nc_bf2f(a0.s5) + (float)q.s5 * sc),
            nc_f2bf(nc_bf2f(a0.s6) + (float)q.s6 * sc), nc_f2bf(nc_bf2f(a0.s7) + (float)q.s7 * sc));
        const ushort8 o1 = (ushort8)(
            nc_f2bf(nc_bf2f(a1.s0) + (float)q.s8 * sc), nc_f2bf(nc_bf2f(a1.s1) + (float)q.s9 * sc),
            nc_f2bf(nc_bf2f(a1.s2) + (float)q.sa * sc), nc_f2bf(nc_bf2f(a1.s3) + (float)q.sb * sc),
            nc_f2bf(nc_bf2f(a1.s4) + (float)q.sc * sc), nc_f2bf(nc_bf2f(a1.s5) + (float)q.sd * sc),
            nc_f2bf(nc_bf2f(a1.s6) + (float)q.se * sc), nc_f2bf(nc_bf2f(a1.s7) + (float)q.sf * sc));
        ap[0] = as_uint4(o0);
        ap[1] = as_uint4(o1);
    }
}

// Single-pass register-cached INT8 Per-Row Quantized Pack for FP32 EP2 Latent (4x smaller than FP32!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_ep2_ar_pack_i8_p2p(
    global const float* restrict src_f32,  // [M, L] FP32
    global uchar*       restrict peer_dst, // local or peer dst base
    const int M, const int L
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    global const float* srow = src_f32 + (long)m * L;
    const int n4 = L >> 2;
    global uint* dst4 = (global uint*)(peer_dst + (long)m * L);
    const long sc_off = (((long)M * (long)L + 15L) & ~15L);
    local float sg_max[16];

    if (n4 <= 256) {
        float4 v = (float4)(0.0f);
        float amax = 0.0f;
        if (lid < n4) {
            v = *(global const float4*)(srow + (lid << 2));
            amax = fmax(fmax(fabs(v.x), fabs(v.y)), fmax(fabs(v.z), fabs(v.w)));
        }
        const float sm = sub_group_reduce_max(amax);
        if (get_sub_group_local_id() == 0) sg_max[get_sub_group_id()] = sm;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 16) {
            const float gm = sub_group_reduce_max(sg_max[lid]);
            if (lid == 0) sg_max[0] = gm;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float gmax = sg_max[0];
        const float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
        const float inv_sc = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
        if (lid == 0) ((global float*)(peer_dst + sc_off))[m] = sc;
        if (lid < n4) {
            const int q0 = clamp((int)rint(v.x * inv_sc), -127, 127);
            const int q1 = clamp((int)rint(v.y * inv_sc), -127, 127);
            const int q2 = clamp((int)rint(v.z * inv_sc), -127, 127);
            const int q3 = clamp((int)rint(v.w * inv_sc), -127, 127);
            dst4[lid] = ((uint)(q0 & 0xFF)) | (((uint)(q1 & 0xFF)) << 8)
                      | (((uint)(q2 & 0xFF)) << 16) | (((uint)(q3 & 0xFF)) << 24);
        }
        return;
    }

    float amax = 0.0f;
    for (int i = lid; i < n4; i += 256) {
        const float4 v = *(global const float4*)(srow + (i << 2));
        amax = fmax(amax, fmax(fmax(fabs(v.x), fabs(v.y)), fmax(fabs(v.z), fabs(v.w))));
    }
    const float sm = sub_group_reduce_max(amax);
    if (get_sub_group_local_id() == 0) sg_max[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float gm = sub_group_reduce_max(sg_max[lid]);
        if (lid == 0) sg_max[0] = gm;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float gmax = sg_max[0];
    const float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
    const float inv_sc = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (lid == 0) ((global float*)(peer_dst + sc_off))[m] = sc;

    for (int i = lid; i < n4; i += 256) {
        const float4 v = *(global const float4*)(srow + (i << 2));
        const int q0 = clamp((int)rint(v.x * inv_sc), -127, 127);
        const int q1 = clamp((int)rint(v.y * inv_sc), -127, 127);
        const int q2 = clamp((int)rint(v.z * inv_sc), -127, 127);
        const int q3 = clamp((int)rint(v.w * inv_sc), -127, 127);
        dst4[i] = ((uint)(q0 & 0xFF)) | (((uint)(q1 & 0xFF)) << 8)
                | (((uint)(q2 & 0xFF)) << 16) | (((uint)(q3 & 0xFF)) << 24);
    }
}

// Large-M (M > 32) EP2 Latent Dequant INT8 + Add Local FP32 + BF16 Round + RMSNorm -> out_bf16 [M, L].
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_ep2_ar_unpack_rmsnorm_i8(
    global const float*  restrict loc_f32,  // [M, L] FP32
    global const uchar*  restrict my_recv,  // local recv slot base
    global const ushort* restrict norm_w,   // [L] BF16
    global ushort*       restrict out_bf16, // [M, L] BF16
    const int M, const int L, const float eps
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const long sc_off = (((long)M * (long)L + 15L) & ~15L);
    const float sc = ((global const float*)(my_recv + sc_off))[m];
    global const float* lrow = loc_f32 + (long)m * L;
    global const char* qrow = (global const char*)(my_recv + (long)m * L);
    global ushort* orow = out_bf16 + (long)m * L;

    float sum2 = 0.0f;
    for (int d = lid; d < L; d += 256) {
        const float ab = nc_bfr(lrow[d] + (float)qrow[d] * sc);
        orow[d] = nc_f2bf(ab);
        sum2 += ab * ab;
    }
    local float sg_red[16];
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (lid < 16) ? sg_red[lid] : 0.0f;
    if (lid < 16) total = sub_group_reduce_add(total);
    if (lid == 0) sg_red[0] = rsqrt(total / (float)L + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];
    for (int d = lid; d < L; d += 256) {
        orow[d] = nc_f2bf(nc_bf2f(orow[d]) * inv * nc_bf2f(norm_w[d]));
    }
}

// Prefill Fused INT8 P2P AR Unpack + Wide Residual Write + Read + RMSNorm (ushort4/char4 vectorized + zero dst re-read!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_write_ar_i8_read_rmsnorm_bf16(
    global ushort*       restrict streams,     // [M, 3*D] updated in-place
    global const ushort* restrict loc_u,       // [M, D] local partial BF16
    global const uchar*  restrict my_recv,     // peer INT8 packed [M, D] + [M] FP32 scales
    global const ushort* restrict write_logit, // [3]
    global const ushort* restrict ret_logit,   // [3]
    global const ushort* restrict read_logit,  // [3]
    global const ushort* restrict norm_w,      // [D]
    global ushort*       restrict out_bf16,    // [M, D]
    const int M, const int D, const float max_forget, const float eps
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const long sc_off = (((long)M * (long)D + 15L) & ~15L);
    const float sc = ((global const float*)(my_recv + sc_off))[m];
    const float w0 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[0]));
    const float w1 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[1]));
    const float w2 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[2]));
    const float r0 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[0]));
    const float r1 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[1]));
    const float r2 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[2]));
    const float f0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[0])));
    const float f1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[1])));
    const float f2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[2])));

    global ushort4* s0v = (global ushort4*)(streams + (long)m * 3L * D);
    global ushort4* s1v = (global ushort4*)(streams + (long)m * 3L * D + D);
    global ushort4* s2v = (global ushort4*)(streams + (long)m * 3L * D + 2L * D);
    global const ushort4* uv = (global const ushort4*)(loc_u + (long)m * D);
    global const char4*   qv = (global const char4*)(my_recv + (long)m * D);
    global const ushort4* nwv = (global const ushort4*)norm_w;
    global ushort4* dstv = (global ushort4*)(out_bf16 + (long)m * D);
    const int nv = D >> 2;

    float4 xbuf[4];
    float sum2 = 0.0f;
    int bi = 0;
    for (int v = lid; v < nv; v += 256, ++bi) {
        const ushort4 lu = uv[v];
        const char4   lq = qv[v];
        const ushort4 ls0 = s0v[v];
        const ushort4 ls1 = s1v[v];
        const ushort4 ls2 = s2v[v];
        const float u0 = nc_bfr(nc_bf2f(lu.s0) + (float)lq.s0 * sc);
        const float u1 = nc_bfr(nc_bf2f(lu.s1) + (float)lq.s1 * sc);
        const float u2 = nc_bfr(nc_bf2f(lu.s2) + (float)lq.s2 * sc);
        const float u3 = nc_bfr(nc_bf2f(lu.s3) + (float)lq.s3 * sc);
        const float a0 = nc_bfr(nc_bf2f(ls0.s0) * r0 + u0 * w0);
        const float a1 = nc_bfr(nc_bf2f(ls0.s1) * r0 + u1 * w0);
        const float a2 = nc_bfr(nc_bf2f(ls0.s2) * r0 + u2 * w0);
        const float a3 = nc_bfr(nc_bf2f(ls0.s3) * r0 + u3 * w0);
        const float b0 = nc_bfr(nc_bf2f(ls1.s0) * r1 + u0 * w1);
        const float b1 = nc_bfr(nc_bf2f(ls1.s1) * r1 + u1 * w1);
        const float b2 = nc_bfr(nc_bf2f(ls1.s2) * r1 + u2 * w1);
        const float b3 = nc_bfr(nc_bf2f(ls1.s3) * r1 + u3 * w1);
        const float c0 = nc_bfr(nc_bf2f(ls2.s0) * r2 + u0 * w2);
        const float c1 = nc_bfr(nc_bf2f(ls2.s1) * r2 + u1 * w2);
        const float c2 = nc_bfr(nc_bf2f(ls2.s2) * r2 + u2 * w2);
        const float c3 = nc_bfr(nc_bf2f(ls2.s3) * r2 + u3 * w2);
        s0v[v] = (ushort4)(nc_f2bf(a0), nc_f2bf(a1), nc_f2bf(a2), nc_f2bf(a3));
        s1v[v] = (ushort4)(nc_f2bf(b0), nc_f2bf(b1), nc_f2bf(b2), nc_f2bf(b3));
        s2v[v] = (ushort4)(nc_f2bf(c0), nc_f2bf(c1), nc_f2bf(c2), nc_f2bf(c3));
        const float4 xb = (float4)(
            nc_bfr(f0 * a0 + f1 * b0 + f2 * c0),
            nc_bfr(f0 * a1 + f1 * b1 + f2 * c1),
            nc_bfr(f0 * a2 + f1 * b2 + f2 * c2),
            nc_bfr(f0 * a3 + f1 * b3 + f2 * c3));
        if (bi < 4) xbuf[bi] = xb;
        else dstv[v] = (ushort4)(nc_f2bf(xb.s0), nc_f2bf(xb.s1), nc_f2bf(xb.s2), nc_f2bf(xb.s3));
        sum2 += xb.s0 * xb.s0 + xb.s1 * xb.s1 + xb.s2 * xb.s2 + xb.s3 * xb.s3;
    }
    local float sg_red[16];
    const float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (lid < 16) ? sg_red[lid] : 0.0f;
    if (lid < 16) total = sub_group_reduce_add(total);
    if (lid == 0) sg_red[0] = rsqrt(total / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];
    bi = 0;
    for (int v = lid; v < nv; v += 256, ++bi) {
        const ushort4 nw = nwv[v];
        float4 xb;
        if (bi < 4) xb = xbuf[bi];
        else {
            const ushort4 dv = dstv[v];
            xb = (float4)(nc_bf2f(dv.s0), nc_bf2f(dv.s1), nc_bf2f(dv.s2), nc_bf2f(dv.s3));
        }
        dstv[v] = (ushort4)(
            nc_f2bf(xb.s0 * inv * nc_bf2f(nw.s0)),
            nc_f2bf(xb.s1 * inv * nc_bf2f(nw.s1)),
            nc_f2bf(xb.s2 * inv * nc_bf2f(nw.s2)),
            nc_f2bf(xb.s3 * inv * nc_bf2f(nw.s3)));
    }
}

// Prefill Fused INT8 P2P AR Unpack + Wide Residual Write + Dual Read + Dual RMSNorm (ushort4/char4 vectorized!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_write_ar_i8_read2_rmsnorm_bf16(
    global ushort*       restrict streams,      // [M, 3*D] updated in-place
    global const ushort* restrict loc_u,        // [M, D] local partial BF16
    global const uchar*  restrict my_recv,      // peer INT8 packed [M, D] + [M] FP32 scales
    global const ushort* restrict write_logit,  // [3]
    global const ushort* restrict ret_logit,    // [3]
    global const ushort* restrict read_logit1,  // [3]
    global const ushort* restrict norm_w1,      // [D]
    global ushort*       restrict out1_bf16,    // [M, D]
    global const ushort* restrict read_logit2,  // [3]
    global const ushort* restrict norm_w2,      // [D]
    global ushort*       restrict out2_bf16,    // [M, D]
    const int M, const int D, const float max_forget, const float eps
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const long sc_off = (((long)M * (long)D + 15L) & ~15L);
    const float sc = ((global const float*)(my_recv + sc_off))[m];
    const float w0 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[0]));
    const float w1 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[1]));
    const float w2 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[2]));
    const float r0 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[0]));
    const float r1 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[1]));
    const float r2 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[2]));
    const float f10 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[0])));
    const float f11 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[1])));
    const float f12 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[2])));
    const float f20 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit2[0])));
    const float f21 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit2[1])));
    const float f22 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit2[2])));

    global ushort4* s0v = (global ushort4*)(streams + (long)m * 3L * D);
    global ushort4* s1v = (global ushort4*)(streams + (long)m * 3L * D + D);
    global ushort4* s2v = (global ushort4*)(streams + (long)m * 3L * D + 2L * D);
    global const ushort4* uv = (global const ushort4*)(loc_u + (long)m * D);
    global const char4*   qv = (global const char4*)(my_recv + (long)m * D);
    global const ushort4* nw1v = (global const ushort4*)norm_w1;
    global const ushort4* nw2v = (global const ushort4*)norm_w2;
    global ushort4* dst1v = (global ushort4*)(out1_bf16 + (long)m * D);
    global ushort4* dst2v = (global ushort4*)(out2_bf16 + (long)m * D);
    const int nv = D >> 2;

    float4 x1buf[4];
    float4 x2buf[4];
    float sum2_1 = 0.0f, sum2_2 = 0.0f;
    int bi = 0;
    for (int v = lid; v < nv; v += 256, ++bi) {
        const ushort4 lu = uv[v];
        const char4   lq = qv[v];
        const ushort4 ls0 = s0v[v];
        const ushort4 ls1 = s1v[v];
        const ushort4 ls2 = s2v[v];
        const float u0 = nc_bfr(nc_bf2f(lu.s0) + (float)lq.s0 * sc);
        const float u1 = nc_bfr(nc_bf2f(lu.s1) + (float)lq.s1 * sc);
        const float u2 = nc_bfr(nc_bf2f(lu.s2) + (float)lq.s2 * sc);
        const float u3 = nc_bfr(nc_bf2f(lu.s3) + (float)lq.s3 * sc);
        const float a0 = nc_bfr(nc_bf2f(ls0.s0) * r0 + u0 * w0);
        const float a1 = nc_bfr(nc_bf2f(ls0.s1) * r0 + u1 * w0);
        const float a2 = nc_bfr(nc_bf2f(ls0.s2) * r0 + u2 * w0);
        const float a3 = nc_bfr(nc_bf2f(ls0.s3) * r0 + u3 * w0);
        const float b0 = nc_bfr(nc_bf2f(ls1.s0) * r1 + u0 * w1);
        const float b1 = nc_bfr(nc_bf2f(ls1.s1) * r1 + u1 * w1);
        const float b2 = nc_bfr(nc_bf2f(ls1.s2) * r1 + u2 * w1);
        const float b3 = nc_bfr(nc_bf2f(ls1.s3) * r1 + u3 * w1);
        const float c0 = nc_bfr(nc_bf2f(ls2.s0) * r2 + u0 * w2);
        const float c1 = nc_bfr(nc_bf2f(ls2.s1) * r2 + u1 * w2);
        const float c2 = nc_bfr(nc_bf2f(ls2.s2) * r2 + u2 * w2);
        const float c3 = nc_bfr(nc_bf2f(ls2.s3) * r2 + u3 * w2);
        s0v[v] = (ushort4)(nc_f2bf(a0), nc_f2bf(a1), nc_f2bf(a2), nc_f2bf(a3));
        s1v[v] = (ushort4)(nc_f2bf(b0), nc_f2bf(b1), nc_f2bf(b2), nc_f2bf(b3));
        s2v[v] = (ushort4)(nc_f2bf(c0), nc_f2bf(c1), nc_f2bf(c2), nc_f2bf(c3));
        const float4 x1 = (float4)(
            nc_bfr(f10 * a0 + f11 * b0 + f12 * c0),
            nc_bfr(f10 * a1 + f11 * b1 + f12 * c1),
            nc_bfr(f10 * a2 + f11 * b2 + f12 * c2),
            nc_bfr(f10 * a3 + f11 * b3 + f12 * c3));
        const float4 x2 = (float4)(
            nc_bfr(f20 * a0 + f21 * b0 + f22 * c0),
            nc_bfr(f20 * a1 + f21 * b1 + f22 * c1),
            nc_bfr(f20 * a2 + f21 * b2 + f22 * c2),
            nc_bfr(f20 * a3 + f21 * b3 + f22 * c3));
        if (bi < 4) {
            x1buf[bi] = x1;
            x2buf[bi] = x2;
        } else {
            dst1v[v] = (ushort4)(nc_f2bf(x1.s0), nc_f2bf(x1.s1), nc_f2bf(x1.s2), nc_f2bf(x1.s3));
            dst2v[v] = (ushort4)(nc_f2bf(x2.s0), nc_f2bf(x2.s1), nc_f2bf(x2.s2), nc_f2bf(x2.s3));
        }
        sum2_1 += x1.s0 * x1.s0 + x1.s1 * x1.s1 + x1.s2 * x1.s2 + x1.s3 * x1.s3;
        sum2_2 += x2.s0 * x2.s0 + x2.s1 * x2.s1 + x2.s2 * x2.s2 + x2.s3 * x2.s3;
    }
    local float sg_red1[16];
    local float sg_red2[16];
    const float sgs1 = sub_group_reduce_add(sum2_1);
    const float sgs2 = sub_group_reduce_add(sum2_2);
    if (get_sub_group_local_id() == 0) {
        sg_red1[get_sub_group_id()] = sgs1;
        sg_red2[get_sub_group_id()] = sgs2;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float t1 = (lid < 16) ? sg_red1[lid] : 0.0f;
    float t2 = (lid < 16) ? sg_red2[lid] : 0.0f;
    if (lid < 16) {
        t1 = sub_group_reduce_add(t1);
        t2 = sub_group_reduce_add(t2);
    }
    if (lid == 0) {
        sg_red1[0] = rsqrt(t1 / (float)D + eps);
        sg_red2[0] = rsqrt(t2 / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv1 = sg_red1[0];
    const float inv2 = sg_red2[0];
    bi = 0;
    for (int v = lid; v < nv; v += 256, ++bi) {
        const ushort4 nw1 = nw1v[v];
        const ushort4 nw2 = nw2v[v];
        float4 x1, x2;
        if (bi < 4) {
            x1 = x1buf[bi];
            x2 = x2buf[bi];
        } else {
            const ushort4 d1 = dst1v[v];
            const ushort4 d2 = dst2v[v];
            x1 = (float4)(nc_bf2f(d1.s0), nc_bf2f(d1.s1), nc_bf2f(d1.s2), nc_bf2f(d1.s3));
            x2 = (float4)(nc_bf2f(d2.s0), nc_bf2f(d2.s1), nc_bf2f(d2.s2), nc_bf2f(d2.s3));
        }
        dst1v[v] = (ushort4)(
            nc_f2bf(x1.s0 * inv1 * nc_bf2f(nw1.s0)),
            nc_f2bf(x1.s1 * inv1 * nc_bf2f(nw1.s1)),
            nc_f2bf(x1.s2 * inv1 * nc_bf2f(nw1.s2)),
            nc_f2bf(x1.s3 * inv1 * nc_bf2f(nw1.s3)));
        dst2v[v] = (ushort4)(
            nc_f2bf(x2.s0 * inv2 * nc_bf2f(nw2.s0)),
            nc_f2bf(x2.s1 * inv2 * nc_bf2f(nw2.s1)),
            nc_f2bf(x2.s2 * inv2 * nc_bf2f(nw2.s2)),
            nc_f2bf(x2.s3 * inv2 * nc_bf2f(nw2.s3)));
    }
}
#endif

// Ultra-Fast 1-Pass Threshold Logit Gather (~10 us vs 512 us topk_f32_stage1/2 -> saves ~1.8 ms/step on MTP-K3!).
// Collects every logit v >= row_max[m] - margin into out_val/out_idx[m, 0..max_out-1] and counts into out_cnt[m].
// Guaranteed exact certificate: when out_cnt[m] <= max_out, EVERY unreturned logit is strictly < row_max[m] - margin!
// Grid: (32, M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_minp_gather_f32(
    global const float* restrict logits,  // [M, V]
    global const float* restrict row_max, // [M] (from nc_argmax_f32_s2_val)
    global float*       restrict out_val, // [M, max_out]
    global int*         restrict out_idx, // [M, max_out]
    global int*         restrict out_cnt, // [M] (zeroed before launch)
    const int V, const int max_out, const float margin
) {
    const int wg = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const float thr = row_max[m] - margin;
    const int n4 = V >> 2;
    global const float4* row4 = (global const float4*)(logits + (long)m * V);
    global float* dv = out_val + (long)m * max_out;
    global int* di = out_idx + (long)m * max_out;
    const int gid = wg * 256 + lid;
    const int stride = 32 * 256;

    for (int i = gid; i < n4; i += stride) {
        const float4 v = row4[i];
        if (v.x >= thr || v.y >= thr || v.z >= thr || v.w >= thr) {
            const int base = i << 2;
            if (v.x >= thr) {
                const int sl = atomic_inc(&out_cnt[m]);
                if (sl < max_out) { dv[sl] = v.x; di[sl] = base + 0; }
            }
            if (v.y >= thr) {
                const int sl = atomic_inc(&out_cnt[m]);
                if (sl < max_out) { dv[sl] = v.y; di[sl] = base + 1; }
            }
            if (v.z >= thr) {
                const int sl = atomic_inc(&out_cnt[m]);
                if (sl < max_out) { dv[sl] = v.z; di[sl] = base + 2; }
            }
            if (v.w >= thr) {
                const int sl = atomic_inc(&out_cnt[m]);
                if (sl < max_out) { dv[sl] = v.w; di[sl] = base + 3; }
            }
        }
    }
}

// 128-GRF Single-Barrier Combined Mixer + ShortcutMoE Latent TP2 AllReduce + Wide Write/Read + Latent RMSNorm!
// Because ShortcutMoE's routed branch (s_sc_x -> gate -> down_proj -> w1/w2 -> y_k) is 100% independent of the block's
// mixer output (s_mixer_out), BOTH s_mixer_out [M, D] and s_moe_lat [M, L] are exchanged in ONE SINGLE P2P BARRIER!
// Eliminates 28 P2P round-trip barriers & 28 launches per step on Nano (36 on Flash), 100% bit-exact (ndiff=0)!
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_ar_mix_moe_wide_read_bf16(
    global ushort*       restrict streams,      // [M, 3*D] updated in-place
    global const ushort* restrict mix_local,    // [M, D] local partial mixer output
    global const ushort* restrict write_logit,  // [3]
    global const ushort* restrict ret_logit,    // [3]
    global const ushort* restrict read_logit,   // [3] (for shared expert input)
    global const ushort* restrict norm_w,       // [D]
    global ushort*       restrict out_x_bf16,   // [M, D] (shared expert input)
    global const ushort* restrict y_k,          // [M * top_k, L] routed MoE W2 output
    global const float*  restrict topk_w,       // [M, top_k]
    global const int*    restrict topk_ids,     // [M, top_k]
    global const ushort* restrict lat_norm_w,   // [L]
    global ushort*       restrict out_lat_bf16, // [M, L] (up_proj input)
    global const ulong*  restrict peer_bufs,    // [2]
    global const ulong*  restrict peer_flags,   // [2]
    global uint*         restrict sync,         // [0] epoch, [8] arrival counter, [16] error flag
    const int rank_mode, const int M, const int D, const int L, const int top_k,
    const int slot_byte_stride, const int lat_byte_off,
    const float max_forget, const float eps
) {
    // rank_mode = rank | (mode << 8): 0 P2P exchange (peer store + flag wait), 1 and 2 the two halves of the same
    // arithmetic around a host relay (XE_TP_NO_P2P=1), so both transports give the same bits.
    const int rank = rank_mode & 1;
    const int xmode = rank_mode >> 8;
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int bail_slm;
    local float loc_slm[1536]; // fits L=768 (Nano) & L=1536 (Flash) = 6 KiB SLM!
    local float sg_red_x[16];
    local float sg_red_l[16];
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const size_t slot_boff = (size_t)slot * (size_t)slot_byte_stride;

    // 1. Push mixer local partial [m, 0..D-1] BF16 to peer slot (uint4 vectorized)
    const int n_vec = D >> 3;
    const long row_off_d = (long)m * (long)D;
    global const uint4* src_v = (global const uint4*)(mix_local + row_off_d);
    global uint4* pdst_d = (global uint4*)(((global uchar*)(uintptr_t)peer_bufs[peer]) + slot_boff + (size_t)row_off_d * 2u);
    if (xmode != 2) for (int v = lid; v < n_vec; v += 256) pdst_d[v] = src_v[v];

    // 2. Reduce local routed MoE latent [m, 0..L-1] FP32 -> loc_slm + 16B float4 PCIe push to peer slot
    const long row_off_l = (long)m * (long)L;
    global float* pdst_l = (global float*)(((global uchar*)(uintptr_t)peer_bufs[peer]) + slot_boff + (size_t)lat_byte_off) + row_off_l;
    if ((L & 3) == 0) {
        const int L4 = L >> 2;
        global float4* pdst_l4 = (global float4*)pdst_l;
        for (int i = lid; i < L4; i += 256) {
            float4 acc = (float4)(0.0f);
            for (int k = 0; k < top_k; ++k) {
                const int e = topk_ids[(long)m * top_k + k];
                if (e >= 0 && (e & 1) == rank) {
                    const float w = topk_w[(long)m * top_k + k];
                    const ushort4 yv = as_ushort4(((global const uint2*)(y_k + ((long)m * top_k + k) * L))[i]);
                    acc.s0 += w * nc_bf2f(yv.s0);
                    acc.s1 += w * nc_bf2f(yv.s1);
                    acc.s2 += w * nc_bf2f(yv.s2);
                    acc.s3 += w * nc_bf2f(yv.s3);
                }
            }
            const int d0 = i << 2;
            loc_slm[d0 + 0] = acc.s0;
            loc_slm[d0 + 1] = acc.s1;
            loc_slm[d0 + 2] = acc.s2;
            loc_slm[d0 + 3] = acc.s3;
            if (xmode != 2) pdst_l4[i] = acc;
        }
    } else {
        for (int d = lid; d < L; d += 256) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const int e = topk_ids[(long)m * top_k + k];
                if (e >= 0 && (e & 1) == rank) {
                    acc += topk_w[(long)m * top_k + k] * nc_bf2f(y_k[((long)m * top_k + k) * L + d]);
                }
            }
            loc_slm[d] = acc;
            if (xmode != 2) pdst_l[d] = acc;
        }
    }

    // Hoist scalar logits ahead of the P2P spin so exp()/sigmoid() hides inside peer wait.
    const float w0 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[0]));
    const float w1 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[1]));
    const float w2 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[2]));
    const float r0 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[0]));
    const float r1 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[1]));
    const float r2 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[2]));
    const float f0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[0])));
    const float f1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[1])));
    const float f2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[2])));

    // 3. SINGLE lean cross-GPU P2P barrier for BOTH payloads!
    if (!nc_tp2_barrier_256(peer_flags, sync, rank, peer, lid, ep, &bail_slm, xmode)) return;

    // 4. Finish mixer wide_write + read_rmsnorm -> out_x_bf16 AND latent AR + RMSNorm -> out_lat_bf16
    global ushort* srow = streams + (long)m * 3L * D;
    global uint4* s0_v = (global uint4*)srow;
    global uint4* s1_v = (global uint4*)(srow + D);
    global uint4* s2_v = (global uint4*)(srow + 2 * D);
    global const uint4* recv_v = (global const uint4*)(((global const uchar*)(uintptr_t)peer_bufs[rank]) + slot_boff + (size_t)row_off_d * 2u);
    global const uint4* nw_v = (global const uint4*)norm_w;
    global ushort* dst_x = out_x_bf16 + row_off_d;
    global uint4* dst_x_v = (global uint4*)dst_x;

    float sum2_x = 0.0f;
    for (int v = lid; v < n_vec; v += 256) {
        const ushort8 av = as_ushort8(src_v[v]);
        const ushort8 bv = as_ushort8(recv_v[v]);
        const ushort8 sv0 = as_ushort8(s0_v[v]);
        const ushort8 sv1 = as_ushort8(s1_v[v]);
        const ushort8 sv2 = as_ushort8(s2_v[v]);
        const float u0 = nc_bfr((rank == 0) ? (nc_bf2f(av.s0) + nc_bf2f(bv.s0)) : (nc_bf2f(bv.s0) + nc_bf2f(av.s0)));
        const float u1 = nc_bfr((rank == 0) ? (nc_bf2f(av.s1) + nc_bf2f(bv.s1)) : (nc_bf2f(bv.s1) + nc_bf2f(av.s1)));
        const float u2 = nc_bfr((rank == 0) ? (nc_bf2f(av.s2) + nc_bf2f(bv.s2)) : (nc_bf2f(bv.s2) + nc_bf2f(av.s2)));
        const float u3 = nc_bfr((rank == 0) ? (nc_bf2f(av.s3) + nc_bf2f(bv.s3)) : (nc_bf2f(bv.s3) + nc_bf2f(av.s3)));
        const float u4 = nc_bfr((rank == 0) ? (nc_bf2f(av.s4) + nc_bf2f(bv.s4)) : (nc_bf2f(bv.s4) + nc_bf2f(av.s4)));
        const float u5 = nc_bfr((rank == 0) ? (nc_bf2f(av.s5) + nc_bf2f(bv.s5)) : (nc_bf2f(bv.s5) + nc_bf2f(av.s5)));
        const float u6 = nc_bfr((rank == 0) ? (nc_bf2f(av.s6) + nc_bf2f(bv.s6)) : (nc_bf2f(bv.s6) + nc_bf2f(av.s6)));
        const float u7 = nc_bfr((rank == 0) ? (nc_bf2f(av.s7) + nc_bf2f(bv.s7)) : (nc_bf2f(bv.s7) + nc_bf2f(av.s7)));
        #define NC_MW_LANE(k, uk) \
            const float s0_##k = nc_bfr(nc_bf2f(sv0.s##k) * r0 + (uk) * w0); \
            const float s1_##k = nc_bfr(nc_bf2f(sv1.s##k) * r1 + (uk) * w1); \
            const float s2_##k = nc_bfr(nc_bf2f(sv2.s##k) * r2 + (uk) * w2); \
            const float xb_##k = nc_bfr(f0 * s0_##k + f1 * s1_##k + f2 * s2_##k); \
            sum2_x += xb_##k * xb_##k;
        NC_MW_LANE(0, u0); NC_MW_LANE(1, u1); NC_MW_LANE(2, u2); NC_MW_LANE(3, u3);
        NC_MW_LANE(4, u4); NC_MW_LANE(5, u5); NC_MW_LANE(6, u6); NC_MW_LANE(7, u7);
        #undef NC_MW_LANE
        s0_v[v] = as_uint4((ushort8)(nc_f2bf(s0_0), nc_f2bf(s0_1), nc_f2bf(s0_2), nc_f2bf(s0_3),
                                     nc_f2bf(s0_4), nc_f2bf(s0_5), nc_f2bf(s0_6), nc_f2bf(s0_7)));
        s1_v[v] = as_uint4((ushort8)(nc_f2bf(s1_0), nc_f2bf(s1_1), nc_f2bf(s1_2), nc_f2bf(s1_3),
                                     nc_f2bf(s1_4), nc_f2bf(s1_5), nc_f2bf(s1_6), nc_f2bf(s1_7)));
        s2_v[v] = as_uint4((ushort8)(nc_f2bf(s2_0), nc_f2bf(s2_1), nc_f2bf(s2_2), nc_f2bf(s2_3),
                                     nc_f2bf(s2_4), nc_f2bf(s2_5), nc_f2bf(s2_6), nc_f2bf(s2_7)));
        dst_x_v[v] = as_uint4((ushort8)(nc_f2bf(xb_0), nc_f2bf(xb_1), nc_f2bf(xb_2), nc_f2bf(xb_3),
                                        nc_f2bf(xb_4), nc_f2bf(xb_5), nc_f2bf(xb_6), nc_f2bf(xb_7)));
    }

    global const float* recv_f = (global const float*)(((global const uchar*)(uintptr_t)peer_bufs[rank]) + slot_boff + (size_t)lat_byte_off) + row_off_l;
    float sum2_l = 0.0f;
    if ((L & 3) == 0) {
        const int L4 = L >> 2;
        global const float4* recv_f4 = (global const float4*)recv_f;
        for (int i = lid; i < L4; i += 256) {
            const float4 rf = recv_f4[i];
            const int d0 = i << 2;
            const float a0 = nc_bfr((rank == 0) ? (loc_slm[d0 + 0] + rf.s0) : (rf.s0 + loc_slm[d0 + 0]));
            const float a1 = nc_bfr((rank == 0) ? (loc_slm[d0 + 1] + rf.s1) : (rf.s1 + loc_slm[d0 + 1]));
            const float a2 = nc_bfr((rank == 0) ? (loc_slm[d0 + 2] + rf.s2) : (rf.s2 + loc_slm[d0 + 2]));
            const float a3 = nc_bfr((rank == 0) ? (loc_slm[d0 + 3] + rf.s3) : (rf.s3 + loc_slm[d0 + 3]));
            loc_slm[d0 + 0] = a0; loc_slm[d0 + 1] = a1; loc_slm[d0 + 2] = a2; loc_slm[d0 + 3] = a3;
            sum2_l += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        }
    } else {
        for (int d = lid; d < L; d += 256) {
            const float ab = nc_bfr((rank == 0) ? (loc_slm[d] + recv_f[d]) : (recv_f[d] + loc_slm[d]));
            loc_slm[d] = ab;
            sum2_l += ab * ab;
        }
    }

    const float sx = sub_group_reduce_add(sum2_x);
    const float sl = sub_group_reduce_add(sum2_l);
    if (get_sub_group_local_id() == 0) {
        sg_red_x[get_sub_group_id()] = sx;
        sg_red_l[get_sub_group_id()] = sl;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float tx = sub_group_reduce_add(sg_red_x[lid]);
        const float tl = sub_group_reduce_add(sg_red_l[lid]);
        if (lid == 0) {
            sg_red_x[0] = rsqrt(tx / (float)D + eps);
            sg_red_l[0] = rsqrt(tl / (float)L + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_x = sg_red_x[0];
    const float inv_l = sg_red_l[0];
    for (int v = lid; v < n_vec; v += 256) {
        const ushort8 xv = as_ushort8(dst_x_v[v]);
        const ushort8 nv = as_ushort8(nw_v[v]);
        dst_x_v[v] = as_uint4((ushort8)(
            nc_f2bf(nc_bf2f(xv.s0) * inv_x * nc_bf2f(nv.s0)), nc_f2bf(nc_bf2f(xv.s1) * inv_x * nc_bf2f(nv.s1)),
            nc_f2bf(nc_bf2f(xv.s2) * inv_x * nc_bf2f(nv.s2)), nc_f2bf(nc_bf2f(xv.s3) * inv_x * nc_bf2f(nv.s3)),
            nc_f2bf(nc_bf2f(xv.s4) * inv_x * nc_bf2f(nv.s4)), nc_f2bf(nc_bf2f(xv.s5) * inv_x * nc_bf2f(nv.s5)),
            nc_f2bf(nc_bf2f(xv.s6) * inv_x * nc_bf2f(nv.s6)), nc_f2bf(nc_bf2f(xv.s7) * inv_x * nc_bf2f(nv.s7))));
    }
    if ((L & 3) == 0) {
        const int L4 = L >> 2;
        global const uint2* lnw4 = (global const uint2*)lat_norm_w;
        global uint2* olat4 = (global uint2*)(out_lat_bf16 + row_off_l);
        for (int i = lid; i < L4; i += 256) {
            const int d0 = i << 2;
            const ushort4 nw = as_ushort4(lnw4[i]);
            olat4[i] = as_uint2((ushort4)(
                nc_f2bf(loc_slm[d0 + 0] * inv_l * nc_bf2f(nw.s0)),
                nc_f2bf(loc_slm[d0 + 1] * inv_l * nc_bf2f(nw.s1)),
                nc_f2bf(loc_slm[d0 + 2] * inv_l * nc_bf2f(nw.s2)),
                nc_f2bf(loc_slm[d0 + 3] * inv_l * nc_bf2f(nw.s3))));
        }
    } else {
        for (int d = lid; d < L; d += 256) {
            out_lat_bf16[row_off_l + d] = nc_f2bf(loc_slm[d] * inv_l * nc_bf2f(lat_norm_w[d]));
        }
    }
}
