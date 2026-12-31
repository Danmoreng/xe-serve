// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// @parity-family: hy41_decode_prefill_verify

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// ============================================================================================================
// Hy4.1-flash (hy_v4_flash) Xe2 OpenCL kernels (bmg_g21 / bmg_g31 / portable SPIR-V, 0 B spill, zero FP64).
// Implements:
//   - Identity Hyper-Connections (iHC: 4 residual streams, no Sinkhorn)
//   - Sandwich RMSNorm (exact reference cast-before-weight-mul)
//   - Interleaved M-RoPE (trailing 64 channels)
//   - Gated Absorbed MLA with Learnable Sink (SWA-512 64H + DSA-2048 32H)
//   - Compressed Indexer (kpool=4 gated softmax pooling + deterministic top-511 group select)
//   - FP8 E4M3 128x128 block-scaled linear (BF16 scales) & BF16 linear / FP32 lm_head
//   - LatentMoE: FP32 sigmoid router top-16 + I32-packed INT4 g128 symmetric experts w/ clamped SwiGLU (limit=10)
//   - Engram per-head norm, signed-sqrt sigmoid gate, and 4-stream injection
// Sub-group size 16 everywhere.
// ============================================================================================================

#define SG 16

inline float bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort f2bf(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float bfr(float f) { return bf2f(f2bf(f)); }
inline float e4m3_to_f(uint c) {
    ushort h = (ushort)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
    return convert_float(as_half(h)) * 256.0f;
}
inline float silu_f(float g) { return g / (1.0f + exp(-g)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

// ------------------------------------------------------------------------------------------------------------
// 1. Token embedding lookup replicated across hc_mult streams: out[row, s, j] = embed[ids[row], j]
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_embed_replicate_bf16(const global int* ids, const global ushort* embed,
                                      global ushort* streams, const int H, const int hc_mult, const int M) {
    const int gid = get_global_id(0);
    const int total = M * H;
    if (gid >= total) return;
    const int row = gid / H;
    const int col = gid % H;
    const int tok = ids[row];
    const ushort v = embed[(size_t)tok * (size_t)H + (size_t)col];
    for (int s = 0; s < hc_mult; ++s) {
        streams[((size_t)row * (size_t)hc_mult + (size_t)s) * (size_t)H + (size_t)col] = v;
    }
}

// ------------------------------------------------------------------------------------------------------------
// 2. HYV4FlashRMSNorm: normalize in FP32, cast to BF16, then multiply by BF16 weight (reference order).
//    One WG (128 WI = 8 SGs) per row.
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_rmsnorm_bf16(const global ushort* x, const global ushort* w, global ushort* y,
                              const int N, const int x_stride, const int y_stride, const float eps) {
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    local float part[8];
    const global ushort* xr = x + (size_t)row * (size_t)x_stride;
    global ushort* yr = y + (size_t)row * (size_t)y_stride;

    if (((N | x_stride | y_stride) & 1) == 0 && N <= 4096) {
        const int N2 = N >> 1;
        const global uint* xr2 = (const global uint*)xr;
        const global uint* wr2 = (const global uint*)w;
        global uint* yr2 = (global uint*)yr;
        uint xv[16];
        float s = 0.0f;
        int cnt = 0;
        for (int i = lid; i < N2; i += 128) {
            const uint u = xr2[i];
            xv[cnt++] = u;
            const float v0 = as_float(u << 16);
            const float v1 = as_float(u & 0xFFFF0000u);
            s = fma(v0, v0, fma(v1, v1, s));
        }
        s = sub_group_reduce_add(s);
        if (get_sub_group_local_id() == 0) part[get_sub_group_id()] = s;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += part[i];
        const float r = rsqrt(tot / (float)N + eps);
        cnt = 0;
        for (int i = lid; i < N2; i += 128) {
            const uint u = xv[cnt++];
            const uint wu = wr2[i];
            const float n0 = bfr(as_float(u << 16) * r);
            const float n1 = bfr(as_float(u & 0xFFFF0000u) * r);
            const ushort o0 = f2bf(as_float(wu << 16) * n0);
            const ushort o1 = f2bf(as_float(wu & 0xFFFF0000u) * n1);
            yr2[i] = (uint)o0 | ((uint)o1 << 16);
        }
        return;
    }

    float s = 0.0f;
    for (int i = lid; i < N; i += 128) {
        float v = bf2f(xr[i]);
        s = fma(v, v, s);
    }
    s = sub_group_reduce_add(s);
    if (get_sub_group_local_id() == 0) part[get_sub_group_id()] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = rsqrt(tot / (float)N + eps);
    for (int i = lid; i < N; i += 128) {
        float normed = bfr(bf2f(xr[i]) * r);
        yr[i] = f2bf(bf2f(w[i]) * normed);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 3. iHC collapse: streams [M, 4, H] -> post [M, 4] (fp32) & collapsed [M, H] (bf16).
//    fn is fp32 [2*hc_mult, hc_mult*H], base is fp32 [2*hc_mult], scale is fp32 [2].
//    One WG (128 WI) per row.
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_ihc_collapse_bf16(const global ushort* streams,
                                   const global float* fn,
                                   const global float* base,
                                   const global float* scale,
                                   global float* post_out,
                                   global ushort* collapsed_out,
                                   const int H, const int hc_mult,
                                   const float norm_eps, const float hc_eps, const float hc_mag) {
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int flat_dim = hc_mult * H;
    const global ushort* sr = streams + (size_t)row * (size_t)flat_dim;

    local float part_sq[8];
    local float part[8];
    local float pre_w[8];
    local float post_w[8];

    // Pass 1: RMS over flat_dim + dot products with fn[0..2*hc_mult-1]
    float sq = 0.0f;
    float dot[8];
    for (int k = 0; k < 8; ++k) dot[k] = 0.0f;
    const int n_rows_fn = 2 * hc_mult;
    for (int i = lid; i < flat_dim; i += 128) {
        float v = bf2f(sr[i]);
        sq += v * v;
        for (int k = 0; k < n_rows_fn; ++k) {
            dot[k] = fma(v, fn[(size_t)k * (size_t)flat_dim + (size_t)i], dot[k]);
        }
    }
    sq = sub_group_reduce_add(sq);
    if (lane == 0) part_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float sq_tot = 0.0f;
    for (int i = 0; i < 8; ++i) sq_tot += part_sq[i];
    const float r = rsqrt(sq_tot / (float)flat_dim + norm_eps);

    for (int k = 0; k < n_rows_fn; ++k) {
        float d = sub_group_reduce_add(dot[k]);
        if (lane == 0) part[sg] = d;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float dtot = 0.0f;
            for (int i = 0; i < 8; ++i) dtot += part[i];
            float mix = dtot * r;
            if (k < hc_mult) {
                pre_w[k] = sigmoid_f(mix * scale[0] + base[k]) + hc_eps;
            } else {
                int pk = k - hc_mult;
                float pw = hc_mag * sigmoid_f(mix * scale[1] + base[k]) + hc_eps;
                post_w[pk] = pw;
                post_out[(size_t)row * (size_t)hc_mult + (size_t)pk] = pw;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    global ushort* co = collapsed_out + (size_t)row * (size_t)H;
    for (int j = lid; j < H; j += 128) {
        float acc = 0.0f;
        for (int s = 0; s < hc_mult; ++s) {
            acc = fma(pre_w[s], bf2f(sr[(size_t)s * (size_t)H + (size_t)j]), acc);
        }
        co[j] = f2bf(acc);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 4. iHC expand: streams[row, s, j] = bf16(post[row, s] * output[row, j] + streams[row, s, j])
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_ihc_expand_bf16(const global float* post, const global ushort* output,
                                 global ushort* streams, const int H, const int hc_mult, const int M) {
    const int gid = get_global_id(0);
    const int total = M * H;
    if (gid >= total) return;
    const int row = gid / H;
    const int j = gid % H;
    const float out_v = bf2f(output[(size_t)row * (size_t)H + (size_t)j]);
    for (int s = 0; s < hc_mult; ++s) {
        const size_t idx = ((size_t)row * (size_t)hc_mult + (size_t)s) * (size_t)H + (size_t)j;
        const float pw = post[(size_t)row * (size_t)hc_mult + (size_t)s];
        streams[idx] = f2bf(fma(pw, out_v, bf2f(streams[idx])));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 5. iHC head collapse: streams [M, hc_mult, H] -> out [M, H] (bf16).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_ihc_head_bf16(const global ushort* streams,
                               const global float* hc_fn,
                               const global float* hc_base,
                               const global float* hc_scale,
                               global ushort* out,
                               const int H, const int hc_mult,
                               const float norm_eps, const float hc_eps) {
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int flat_dim = hc_mult * H;
    const global ushort* sr = streams + (size_t)row * (size_t)flat_dim;

    local float part_sq[8];
    local float part[4][8];
    local float pre_w[8];

    if ((H & 7) == 0 && hc_mult > 0 && hc_mult <= 4) {
        const int flat_vec = flat_dim >> 3;
        const global uint4* sr4 = (const global uint4*)sr;
        float sq = 0.0f;
        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
        for (int v = lid; v < flat_vec; v += 128) {
            const uint4 u = sr4[v];
            const float f0 = as_float(u.s0 << 16);
            const float f1 = as_float(u.s0 & 0xFFFF0000u);
            const float f2 = as_float(u.s1 << 16);
            const float f3 = as_float(u.s1 & 0xFFFF0000u);
            const float f4 = as_float(u.s2 << 16);
            const float f5 = as_float(u.s2 & 0xFFFF0000u);
            const float f6 = as_float(u.s3 << 16);
            const float f7 = as_float(u.s3 & 0xFFFF0000u);
            sq = fma(f0, f0, sq); sq = fma(f1, f1, sq);
            sq = fma(f2, f2, sq); sq = fma(f3, f3, sq);
            sq = fma(f4, f4, sq); sq = fma(f5, f5, sq);
            sq = fma(f6, f6, sq); sq = fma(f7, f7, sq);

            const size_t fn_v2 = (size_t)v * 2u;
            {
                const global float4* fn4 = (const global float4*)hc_fn + fn_v2;
                const float4 a = fn4[0]; const float4 b = fn4[1];
                dot0 = fma(f0, a.s0, dot0); dot0 = fma(f1, a.s1, dot0);
                dot0 = fma(f2, a.s2, dot0); dot0 = fma(f3, a.s3, dot0);
                dot0 = fma(f4, b.s0, dot0); dot0 = fma(f5, b.s1, dot0);
                dot0 = fma(f6, b.s2, dot0); dot0 = fma(f7, b.s3, dot0);
            }
            if (hc_mult > 1) {
                const global float4* fn4 = (const global float4*)(hc_fn + (size_t)flat_dim) + fn_v2;
                const float4 a = fn4[0]; const float4 b = fn4[1];
                dot1 = fma(f0, a.s0, dot1); dot1 = fma(f1, a.s1, dot1);
                dot1 = fma(f2, a.s2, dot1); dot1 = fma(f3, a.s3, dot1);
                dot1 = fma(f4, b.s0, dot1); dot1 = fma(f5, b.s1, dot1);
                dot1 = fma(f6, b.s2, dot1); dot1 = fma(f7, b.s3, dot1);
            }
            if (hc_mult > 2) {
                const global float4* fn4 = (const global float4*)(hc_fn + (size_t)2u * (size_t)flat_dim) + fn_v2;
                const float4 a = fn4[0]; const float4 b = fn4[1];
                dot2 = fma(f0, a.s0, dot2); dot2 = fma(f1, a.s1, dot2);
                dot2 = fma(f2, a.s2, dot2); dot2 = fma(f3, a.s3, dot2);
                dot2 = fma(f4, b.s0, dot2); dot2 = fma(f5, b.s1, dot2);
                dot2 = fma(f6, b.s2, dot2); dot2 = fma(f7, b.s3, dot2);
            }
            if (hc_mult > 3) {
                const global float4* fn4 = (const global float4*)(hc_fn + (size_t)3u * (size_t)flat_dim) + fn_v2;
                const float4 a = fn4[0]; const float4 b = fn4[1];
                dot3 = fma(f0, a.s0, dot3); dot3 = fma(f1, a.s1, dot3);
                dot3 = fma(f2, a.s2, dot3); dot3 = fma(f3, a.s3, dot3);
                dot3 = fma(f4, b.s0, dot3); dot3 = fma(f5, b.s1, dot3);
                dot3 = fma(f6, b.s2, dot3); dot3 = fma(f7, b.s3, dot3);
            }
        }
        sq = sub_group_reduce_add(sq);
        dot0 = sub_group_reduce_add(dot0);
        dot1 = sub_group_reduce_add(dot1);
        dot2 = sub_group_reduce_add(dot2);
        dot3 = sub_group_reduce_add(dot3);
        if (lane == 0) {
            part_sq[sg] = sq;
            part[0][sg] = dot0;
            part[1][sg] = dot1;
            part[2][sg] = dot2;
            part[3][sg] = dot3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0 && lane < 4) {
            float sq_tot = 0.0f;
            float dtot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sq_tot += part_sq[i];
                dtot += part[lane][i];
            }
            if (lane < hc_mult) {
                const float r = rsqrt(sq_tot / (float)flat_dim + norm_eps);
                pre_w[lane] = sigmoid_f((dtot * r) * hc_scale[0] + hc_base[lane]) + hc_eps;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float pw0 = pre_w[0];
        const float pw1 = (hc_mult > 1) ? pre_w[1] : 0.0f;
        const float pw2 = (hc_mult > 2) ? pre_w[2] : 0.0f;
        const float pw3 = (hc_mult > 3) ? pre_w[3] : 0.0f;
        const int n_vec = H >> 3;
        global uint4* yr4 = (global uint4*)(out + (size_t)row * (size_t)H);
        for (int v = lid; v < n_vec; v += 128) {
            float acc[8];
            const uint4 u0 = sr4[v];
            acc[0] = pw0 * as_float(u0.s0 << 16);
            acc[1] = pw0 * as_float(u0.s0 & 0xFFFF0000u);
            acc[2] = pw0 * as_float(u0.s1 << 16);
            acc[3] = pw0 * as_float(u0.s1 & 0xFFFF0000u);
            acc[4] = pw0 * as_float(u0.s2 << 16);
            acc[5] = pw0 * as_float(u0.s2 & 0xFFFF0000u);
            acc[6] = pw0 * as_float(u0.s3 << 16);
            acc[7] = pw0 * as_float(u0.s3 & 0xFFFF0000u);
            if (hc_mult > 1) {
                const uint4 u1 = sr4[(size_t)n_vec + (size_t)v];
                acc[0] = fma(pw1, as_float(u1.s0 << 16), acc[0]);
                acc[1] = fma(pw1, as_float(u1.s0 & 0xFFFF0000u), acc[1]);
                acc[2] = fma(pw1, as_float(u1.s1 << 16), acc[2]);
                acc[3] = fma(pw1, as_float(u1.s1 & 0xFFFF0000u), acc[3]);
                acc[4] = fma(pw1, as_float(u1.s2 << 16), acc[4]);
                acc[5] = fma(pw1, as_float(u1.s2 & 0xFFFF0000u), acc[5]);
                acc[6] = fma(pw1, as_float(u1.s3 << 16), acc[6]);
                acc[7] = fma(pw1, as_float(u1.s3 & 0xFFFF0000u), acc[7]);
            }
            if (hc_mult > 2) {
                const uint4 u2 = sr4[(size_t)(2 * n_vec) + (size_t)v];
                acc[0] = fma(pw2, as_float(u2.s0 << 16), acc[0]);
                acc[1] = fma(pw2, as_float(u2.s0 & 0xFFFF0000u), acc[1]);
                acc[2] = fma(pw2, as_float(u2.s1 << 16), acc[2]);
                acc[3] = fma(pw2, as_float(u2.s1 & 0xFFFF0000u), acc[3]);
                acc[4] = fma(pw2, as_float(u2.s2 << 16), acc[4]);
                acc[5] = fma(pw2, as_float(u2.s2 & 0xFFFF0000u), acc[5]);
                acc[6] = fma(pw2, as_float(u2.s3 << 16), acc[6]);
                acc[7] = fma(pw2, as_float(u2.s3 & 0xFFFF0000u), acc[7]);
            }
            if (hc_mult > 3) {
                const uint4 u3 = sr4[(size_t)(3 * n_vec) + (size_t)v];
                acc[0] = fma(pw3, as_float(u3.s0 << 16), acc[0]);
                acc[1] = fma(pw3, as_float(u3.s0 & 0xFFFF0000u), acc[1]);
                acc[2] = fma(pw3, as_float(u3.s1 << 16), acc[2]);
                acc[3] = fma(pw3, as_float(u3.s1 & 0xFFFF0000u), acc[3]);
                acc[4] = fma(pw3, as_float(u3.s2 << 16), acc[4]);
                acc[5] = fma(pw3, as_float(u3.s2 & 0xFFFF0000u), acc[5]);
                acc[6] = fma(pw3, as_float(u3.s3 << 16), acc[6]);
                acc[7] = fma(pw3, as_float(u3.s3 & 0xFFFF0000u), acc[7]);
            }
            yr4[v] = (uint4)((uint)f2bf(acc[0]) | ((uint)f2bf(acc[1]) << 16),
                             (uint)f2bf(acc[2]) | ((uint)f2bf(acc[3]) << 16),
                             (uint)f2bf(acc[4]) | ((uint)f2bf(acc[5]) << 16),
                             (uint)f2bf(acc[6]) | ((uint)f2bf(acc[7]) << 16));
        }
        return;
    }

    float sq = 0.0f;
    float dot[4];
    for (int k = 0; k < 4; ++k) dot[k] = 0.0f;
    for (int i = lid; i < flat_dim; i += 128) {
        float v = bf2f(sr[i]);
        sq += v * v;
        for (int k = 0; k < hc_mult; ++k) {
            dot[k] = fma(v, hc_fn[(size_t)k * (size_t)flat_dim + (size_t)i], dot[k]);
        }
    }
    sq = sub_group_reduce_add(sq);
    if (lane == 0) part_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float sq_tot = 0.0f;
    for (int i = 0; i < 8; ++i) sq_tot += part_sq[i];
    const float r = rsqrt(sq_tot / (float)flat_dim + norm_eps);

    for (int k = 0; k < hc_mult; ++k) {
        float d = sub_group_reduce_add(dot[k]);
        if (lane == 0) part[0][sg] = d;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float dtot = 0.0f;
            for (int i = 0; i < 8; ++i) dtot += part[0][i];
            pre_w[k] = sigmoid_f((dtot * r) * hc_scale[0] + hc_base[k]) + hc_eps;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    global ushort* yr = out + (size_t)row * (size_t)H;
    for (int j = lid; j < H; j += 128) {
        float acc = 0.0f;
        for (int s = 0; s < hc_mult; ++s) {
            acc = fma(pre_w[s], bf2f(sr[(size_t)s * (size_t)H + (size_t)j]), acc);
        }
        yr[j] = f2bf(acc);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 6. Interleaved RoPE on trailing rope_dim channels of a [M, n_heads, head_dim] tensor in-place.
//    cos_sin_inv_freq is fp32 [rope_dim / 2]; positions is int [M] (or start_pos + row when pos_ptr == NULL).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_interleaved_rope_bf16(global ushort* x, const global float* inv_freq,
                                       const int start_pos, const int M, const int n_heads,
                                       const int head_dim, const int nope_dim, const int rope_dim) {
    const int half_r = rope_dim >> 1;
    const int gid = get_global_id(0);
    const int total = M * n_heads * half_r;
    if (gid >= total) return;
    const int pair = gid % half_r;
    const int tmp = gid / half_r;
    const int h = tmp % n_heads;
    const int row = tmp / n_heads;
    const float ang = (float)(start_pos + row) * inv_freq[pair];
    const float c = cos(ang);
    const float s = sin(ang);
    const size_t base = ((size_t)row * (size_t)n_heads + (size_t)h) * (size_t)head_dim + (size_t)nope_dim + (size_t)(pair * 2);
    const float e = bf2f(x[base]);
    const float o = bf2f(x[base + 1]);
    x[base]     = f2bf(e * c - o * s);
    x[base + 1] = f2bf(o * c + e * s);
}

// ------------------------------------------------------------------------------------------------------------
// 7. Store latent KV (kv_normed [M, kv_lora] + k_rot [M, rope_dim] rotated in-place) into KV cache.
//    For SWA (ring_cap > 0): slot = (start_pos + row) % ring_cap. For DSA (ring_cap == 0): slot = start_pos + row.
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_kv_rope_store_bf16(const global ushort* kv_latent_normed,
                                    const global ushort* kv_a_raw,
                                    const global float* inv_freq,
                                    global ushort* kv_cache,
                                    const int start_pos, const int M,
                                    const int kv_lora, const int rope_dim, const int ring_cap) {
    const int kv_dim = kv_lora + rope_dim;
    const int gid = get_global_id(0);
    const int total = M * kv_dim;
    if (gid >= total) return;
    const int row = gid / kv_dim;
    const int col = gid % kv_dim;
    const int pos = start_pos + row;
    const int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
    global ushort* dst = kv_cache + (size_t)slot * (size_t)kv_dim;
    if (col < kv_lora) {
        dst[col] = kv_latent_normed[(size_t)row * (size_t)kv_lora + (size_t)col];
    } else {
        const int r = col - kv_lora;
        const int pair = r >> 1;
        const float ang = (float)pos * inv_freq[pair];
        const float c = cos(ang);
        const float s = sin(ang);
        const size_t src_base = (size_t)row * (size_t)kv_dim + (size_t)kv_lora + (size_t)(pair * 2);
        const float e = bf2f(kv_a_raw[src_base]);
        const float o = bf2f(kv_a_raw[src_base + 1]);
        dst[col] = f2bf((r & 1) ? (o * c + e * s) : (e * c - o * s));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 8. Absorbed Q projection: q_nope [M, H, nope=192] @ W_k [H, nope=192, kv_lora=512] -> q_full [M, H, 576]
//    (also copies q_rot [M, H, 64] into trailing 64 channels of q_full).
//    W_k is stored as [H, nope + v_dim, kv_lora] (directly from kv_b_proj.weight [H*(nope+v_dim), kv_lora]!).
//    8-SG coalesced block-read kernel: Grid (ceil(576 / 128), M * n_heads, 1), Local (128, 1, 1).
//    Each SG (16 lanes) computes 16 consecutive output cols (col0..col0+15) with coalesced 32B loads of W_k[h, d, col0..col0+15]
//    and sub_group_broadcast of q_nope[d] (100% coalesced across lanes, 0 SLM, 0 barriers, 0 spills!).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_absorb_q_bf16(const global ushort* q_b,
                                   const global ushort* kv_b_weight,
                                   global ushort* q_full,
                                   const int M, const int n_heads,
                                   const int nope_dim, const int rope_dim,
                                   const int v_dim, const int kv_lora) {
    const int mh = (int)get_group_id(1);
    const int col = (int)get_group_id(0) * 128 + (int)get_local_id(0);
    const int kv_dim = kv_lora + rope_dim;
    if (mh >= M * n_heads || col >= kv_dim) return;
    const int row = mh / n_heads;
    const int h = mh % n_heads;
    const int qk_dim = nope_dim + rope_dim;
    const global ushort* qr = q_b + ((size_t)row * (size_t)n_heads + (size_t)h) * (size_t)qk_dim;
    global ushort* dst = q_full + ((size_t)row * (size_t)n_heads + (size_t)h) * (size_t)kv_dim;
    if (col >= kv_lora) {
        dst[col] = qr[nope_dim + (col - kv_lora)];
        return;
    }
    const int lane = (int)get_sub_group_local_id();
    const size_t w_head_base = (size_t)h * (size_t)(nope_dim + v_dim) * (size_t)kv_lora + (size_t)col;
    float acc = 0.0f;
    int d = 0;
    for (; d + 15 < nope_dim; d += 16) {
        const float qv = bf2f(qr[d + lane]);
        #pragma unroll 4
        for (int j = 0; j < 16; ++j) {
            const float qj = sub_group_broadcast(qv, (uint)j);
            const float wj = bf2f(kv_b_weight[w_head_base + (size_t)(d + j) * (size_t)kv_lora]);
            acc = fma(qj, wj, acc);
        }
    }
    for (; d < nope_dim; ++d) {
        acc = fma(bf2f(qr[d]), bf2f(kv_b_weight[w_head_base + (size_t)d * (size_t)kv_lora]), acc);
    }
    dst[col] = f2bf(acc);
}

// ------------------------------------------------------------------------------------------------------------
// 9. Absorbed MLA Attention with Learnable Sink (supports SWA ring buffer, DSA dense, and DSA sparse indices).
//    One WG (128 WI = 8 SGs) per (row, head).
//    q_full [M, n_heads, 576], kv_cache [cap, 576], sinks [n_heads] (fp32), out_latent [M, n_heads, 512].
//    If use_indices != 0: reads key positions from idx_table[row * idx_width + k] (until -1 or idx_len[row]).
//    Else if ring_cap > 0 (SWA): attends to [max(0, pos - window + 1) .. pos] mapped via % ring_cap.
//    Else (DSA dense): attends to [0 .. pos].
// ------------------------------------------------------------------------------------------------------------
// 8-subgroup parallel FlashDecoding online-softmax MLA attention (0 barriers inside k-loop, 1 merge barrier at end).
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_attn_bf16(const global ushort* q_full,
                               const global ushort* kv_cache,
                               const global float* sinks,
                               const global int* idx_table,
                               const global int* idx_lens,
                               global ushort* out_latent,
                               const int start_pos, const int M, const int n_heads,
                               const int kv_lora, const int rope_dim,
                               const int ring_cap, const int window,
                               const int use_indices, const int idx_width,
                               const float scale) {
    const int mh = get_group_id(0);
    const int row = mh / n_heads;
    const int h = mh % n_heads;
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int kv_dim = kv_lora + rope_dim;
    const int pos = start_pos + row;

    local float q_sh[576];
    local float sg_max[8];
    local float sg_sum[8];
    local float sg_acc[8 * 512];

    const global ushort* qr = q_full + (size_t)mh * (size_t)kv_dim;
    for (int d = lid; d < kv_dim; d += 128) q_sh[d] = bf2f(qr[d]);
    barrier(CLK_LOCAL_MEM_FENCE);

    int n_keys = 0;
    int key_start = 0;
    if (use_indices) {
        n_keys = idx_lens[row];
    } else if (ring_cap > 0) {
        key_start = (pos + 1 > window) ? (pos + 1 - window) : 0;
        n_keys = pos - key_start + 1;
    } else {
        key_start = 0;
        n_keys = pos + 1;
    }

    // Subgroup 0 initializes online softmax with learnable sink logit; subgroups 1..7 start empty.
    float max_l = (sg == 0) ? sinks[h] : -1e30f;
    float sum_e = (sg == 0) ? 1.0f : 0.0f;
    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;

    const global int* row_idx = use_indices ? (idx_table + (size_t)row * (size_t)idx_width) : 0;
    const int ring_step8 = (ring_cap > 0) ? (8 % ring_cap) : 8;
    int ring_slot = 0;
    if (!use_indices && ring_cap > 0) ring_slot = (key_start + sg) % ring_cap;
    for (int k = sg; k < n_keys; k += 8) {
        int slot;
        if (use_indices) {
            slot = row_idx[k];
            if (slot < 0) continue;
        } else if (ring_cap > 0) {
            slot = ring_slot;
            ring_slot += ring_step8;
            if (ring_slot >= ring_cap) ring_slot -= ring_cap;
        } else {
            slot = key_start + k;
        }
        const global ushort* kr = kv_cache + (size_t)slot * (size_t)kv_dim;
        float dot = 0.0f;
        float kv_v[32];
        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const int d = j * 16 + lane;
            const float v = bf2f(kr[d]);
            kv_v[j] = v;
            dot = fma(q_sh[d], v, dot);
        }
        #pragma unroll
        for (int d = kv_lora + lane; d < kv_dim; d += 16) {
            dot = fma(q_sh[d], bf2f(kr[d]), dot);
        }
        const float l = sub_group_reduce_add(dot) * scale;
        const float new_max = fmax(max_l, l);
        const float alpha = (sum_e > 0.0f) ? exp(max_l - new_max) : 0.0f;
        const float w = exp(l - new_max);
        sum_e = sum_e * alpha + w;
        max_l = new_max;
        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            acc[j] = fma(w, kv_v[j], acc[j] * alpha);
        }
    }

    if (lane == 0) {
        sg_max[sg] = max_l;
        sg_sum[sg] = sum_e;
    }
    local float* my_acc = sg_acc + sg * 512;
    #pragma unroll 4
    for (int j = 0; j < 32; ++j) {
        my_acc[j * 16 + lane] = acc[j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Final merge across 8 subgroups: each of 128 threads owns 4 channels of kv_lora=512.
    float g_max = sg_max[0];
    #pragma unroll
    for (int s = 1; s < 8; ++s) g_max = fmax(g_max, sg_max[s]);
    float g_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const float ss = sg_sum[s];
        if (ss > 0.0f) {
            const float sc = exp(sg_max[s] - g_max);
            g_sum += ss * sc;
            const local float* sa = sg_acc + s * 512;
            o0 = fma(sc, sa[lid], o0);
            o1 = fma(sc, sa[lid + 128], o1);
            o2 = fma(sc, sa[lid + 256], o2);
            o3 = fma(sc, sa[lid + 384], o3);
        }
    }
    const float inv_s = 1.0f / g_sum;
    global ushort* yr = out_latent + (size_t)mh * (size_t)kv_lora;
    yr[lid]       = f2bf(o0 * inv_s);
    yr[lid + 128] = f2bf(o1 * inv_s);
    yr[lid + 256] = f2bf(o2 * inv_s);
    yr[lid + 384] = f2bf(o3 * inv_s);
}

// ------------------------------------------------------------------------------------------------------------
// 9b. 8-Head Shared-KV Split-KV Absorbed MLA Attention (kv_lora=512, rope=64 -> kv_dim=576, packed uint T=8).
//     Grid: (n_heads / 8, n_splits, M), Local: (128, 1, 1) -> 8 subgroups of 16 lanes.
//     Each subgroup owns one head h = g_head * 8 + sg, sharing 8x fewer KV HBM/L2 reads via a 9 KiB SLM tile!
//     Loads each 576-bf16 (1152 B, 64B-aligned) KV row in 3 subgroup block reads (8 + 8 + 2 uints).
//     Block-online softmax over T=8 amortizes alpha rescale 8x and keeps peak GRFs ~60 (< 128 -> 0 B spill!).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_attn_g8_split_bf16(const global ushort* q_full,
                                        const global ushort* kv_cache,
                                        const global int* idx_table,
                                        const global int* idx_lens,
                                        global float* split_meta,
                                        global float* split_acc,
                                        const int start_pos, const int M, const int n_heads,
                                        const int ring_cap, const int window,
                                        const int use_indices, const int idx_width,
                                        const int n_splits, const float scale) {
    const int g_head = (int)get_group_id(0);
    const int split  = (int)get_group_id(1);
    const int row    = (int)get_group_id(2);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int h      = g_head * 8 + sg;
    const int mh     = row * n_heads + h;
    const int pos    = start_pos + row;

    int n_keys = 0;
    int key_start = 0;
    if (use_indices) {
        n_keys = idx_lens[row];
    } else if (ring_cap > 0) {
        key_start = (pos + 1 > window) ? (pos + 1 - window) : 0;
        n_keys = pos - key_start + 1;
    } else {
        key_start = 0;
        n_keys = pos + 1;
    }

    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int k_beg = split * chunk;
    const int k_end = (k_beg + chunk < n_keys) ? (k_beg + chunk) : n_keys;

    const size_t ms_idx = (size_t)mh * (size_t)n_splits + (size_t)split;
    if (k_beg >= k_end) {
        if (lane == 0) {
            split_meta[ms_idx * 2 + 0] = -1e30f;
            split_meta[ms_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    // Load this subgroup's Q row (576 bf16 = 288 uints = 18 uints/lane) via 3 coalesced block reads.
    const global uint* qr = (const global uint*)(q_full + (size_t)mh * (size_t)576);
    const uint8 qb0 = intel_sub_group_block_read8(qr);
    const uint8 qb1 = intel_sub_group_block_read8(qr + 128);
    const uint2 qb2 = intel_sub_group_block_read2(qr + 256);
    uint q_u[18];
    q_u[0]  = qb0.s0; q_u[1]  = qb0.s1; q_u[2]  = qb0.s2; q_u[3]  = qb0.s3;
    q_u[4]  = qb0.s4; q_u[5]  = qb0.s5; q_u[6]  = qb0.s6; q_u[7]  = qb0.s7;
    q_u[8]  = qb1.s0; q_u[9]  = qb1.s1; q_u[10] = qb1.s2; q_u[11] = qb1.s3;
    q_u[12] = qb1.s4; q_u[13] = qb1.s5; q_u[14] = qb1.s6; q_u[15] = qb1.s7;
    q_u[16] = qb2.s0; q_u[17] = qb2.s1;

    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float max_l = -1e30f;
    float sum_e = 0.0f;

    local uint kv_sh[8 * 288];
    local int valid_sh[8];
    const global int* row_idx = use_indices ? (idx_table + (size_t)row * (size_t)idx_width) : 0;

    for (int k0 = k_beg; k0 < k_end; k0 += 8) {
        const int t_cnt = (k_end - k0 < 8) ? (k_end - k0) : 8;
        // Cooperative load: subgroup sg loads KV token k0 + sg into kv_sh[sg * 288 ..].
        if (sg < t_cnt) {
            const int k = k0 + sg;
            int slot;
            if (use_indices) {
                slot = row_idx[k];
            } else if (ring_cap > 0) {
                slot = (key_start + k) % ring_cap;
            } else {
                slot = key_start + k;
            }
            if (lane == 0) valid_sh[sg] = (slot >= 0) ? 1 : 0;
            local uint* dst = kv_sh + sg * 288 + lane;
            if (slot >= 0) {
                const global uint* kr = (const global uint*)(kv_cache + (size_t)slot * (size_t)576);
                const uint8 b0 = intel_sub_group_block_read8(kr);
                const uint8 b1 = intel_sub_group_block_read8(kr + 128);
                const uint2 b2 = intel_sub_group_block_read2(kr + 256);
                dst[0  * 16] = b0.s0; dst[1  * 16] = b0.s1; dst[2  * 16] = b0.s2; dst[3  * 16] = b0.s3;
                dst[4  * 16] = b0.s4; dst[5  * 16] = b0.s5; dst[6  * 16] = b0.s6; dst[7  * 16] = b0.s7;
                dst[8  * 16] = b1.s0; dst[9  * 16] = b1.s1; dst[10 * 16] = b1.s2; dst[11 * 16] = b1.s3;
                dst[12 * 16] = b1.s4; dst[13 * 16] = b1.s5; dst[14 * 16] = b1.s6; dst[15 * 16] = b1.s7;
                dst[16 * 16] = b2.s0; dst[17 * 16] = b2.s1;
            } else {
                #pragma unroll
                for (int j = 0; j < 18; ++j) dst[j * 16] = 0u;
            }
        } else if (lane == 0) {
            valid_sh[sg] = 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (t_cnt == 8) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
            #pragma unroll 2
            for (int j = 0; j < 18; ++j) {
                const uint qu = q_u[j];
                const float q0 = as_float(qu << 16);
                const float q1 = as_float(qu & 0xFFFF0000u);
                const int off = j * 16 + lane;
                uint kv;
                kv = kv_sh[0 * 288 + off]; d0 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d0));
                kv = kv_sh[1 * 288 + off]; d1 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d1));
                kv = kv_sh[2 * 288 + off]; d2 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d2));
                kv = kv_sh[3 * 288 + off]; d3 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d3));
                kv = kv_sh[4 * 288 + off]; d4 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d4));
                kv = kv_sh[5 * 288 + off]; d5 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d5));
                kv = kv_sh[6 * 288 + off]; d6 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d6));
                kv = kv_sh[7 * 288 + off]; d7 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d7));
            }
            float sc[8];
            sc[0] = sub_group_reduce_add(d0) * scale;
            sc[1] = sub_group_reduce_add(d1) * scale;
            sc[2] = sub_group_reduce_add(d2) * scale;
            sc[3] = sub_group_reduce_add(d3) * scale;
            sc[4] = sub_group_reduce_add(d4) * scale;
            sc[5] = sub_group_reduce_add(d5) * scale;
            sc[6] = sub_group_reduce_add(d6) * scale;
            sc[7] = sub_group_reduce_add(d7) * scale;

            float tile_max = -1e30f;
            int any_valid = 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (valid_sh[t]) {
                    tile_max = fmax(tile_max, sc[t]);
                    any_valid = 1;
                }
            }
            if (any_valid) {
                const float new_max = fmax(max_l, tile_max);
                const float alpha = (sum_e > 0.0f) ? exp(max_l - new_max) : 0.0f;
                float w0 = valid_sh[0] ? exp(sc[0] - new_max) : 0.0f;
                float w1 = valid_sh[1] ? exp(sc[1] - new_max) : 0.0f;
                float w2 = valid_sh[2] ? exp(sc[2] - new_max) : 0.0f;
                float w3 = valid_sh[3] ? exp(sc[3] - new_max) : 0.0f;
                float w4 = valid_sh[4] ? exp(sc[4] - new_max) : 0.0f;
                float w5 = valid_sh[5] ? exp(sc[5] - new_max) : 0.0f;
                float w6 = valid_sh[6] ? exp(sc[6] - new_max) : 0.0f;
                float w7 = valid_sh[7] ? exp(sc[7] - new_max) : 0.0f;
                sum_e = sum_e * alpha + ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7));
                max_l = new_max;
                #pragma unroll 2
                for (int j = 0; j < 16; ++j) {
                    float a0 = acc[2 * j] * alpha;
                    float a1 = acc[2 * j + 1] * alpha;
                    const int off = j * 16 + lane;
                    uint kv;
                    kv = kv_sh[0 * 288 + off]; a0 = fma(w0, as_float(kv << 16), a0); a1 = fma(w0, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[1 * 288 + off]; a0 = fma(w1, as_float(kv << 16), a0); a1 = fma(w1, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[2 * 288 + off]; a0 = fma(w2, as_float(kv << 16), a0); a1 = fma(w2, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[3 * 288 + off]; a0 = fma(w3, as_float(kv << 16), a0); a1 = fma(w3, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[4 * 288 + off]; a0 = fma(w4, as_float(kv << 16), a0); a1 = fma(w4, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[5 * 288 + off]; a0 = fma(w5, as_float(kv << 16), a0); a1 = fma(w5, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[6 * 288 + off]; a0 = fma(w6, as_float(kv << 16), a0); a1 = fma(w6, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[7 * 288 + off]; a0 = fma(w7, as_float(kv << 16), a0); a1 = fma(w7, as_float(kv & 0xFFFF0000u), a1);
                    acc[2 * j]     = a0;
                    acc[2 * j + 1] = a1;
                }
            }
        } else {
            for (int t = 0; t < t_cnt; ++t) {
                if (!valid_sh[t]) continue;
                const local uint* kr_sh = kv_sh + t * 288 + lane;
                float dot = 0.0f;
                #pragma unroll 2
                for (int j = 0; j < 18; ++j) {
                    const uint qu = q_u[j];
                    const uint kv = kr_sh[j * 16];
                    dot = fma(as_float(qu << 16), as_float(kv << 16), dot);
                    dot = fma(as_float(qu & 0xFFFF0000u), as_float(kv & 0xFFFF0000u), dot);
                }
                const float l = sub_group_reduce_add(dot) * scale;
                const float new_max = fmax(max_l, l);
                const float alpha = (sum_e > 0.0f) ? exp(max_l - new_max) : 0.0f;
                const float w = exp(l - new_max);
                sum_e = sum_e * alpha + w;
                max_l = new_max;
                #pragma unroll 2
                for (int j = 0; j < 16; ++j) {
                    const uint kv = kr_sh[j * 16];
                    acc[2 * j]     = fma(w, as_float(kv << 16), acc[2 * j] * alpha);
                    acc[2 * j + 1] = fma(w, as_float(kv & 0xFFFF0000u), acc[2 * j + 1] * alpha);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0) {
        split_meta[ms_idx * 2 + 0] = max_l;
        split_meta[ms_idx * 2 + 1] = sum_e;
    }
    if (sum_e > 0.0f) {
        global float2* dst2 = (global float2*)(split_acc + ms_idx * (size_t)512);
        #pragma unroll 4
        for (int j = 0; j < 16; ++j) {
            dst2[j * 16 + lane] = (float2)(acc[2 * j], acc[2 * j + 1]);
        }
    }
}

// Final split-KV reduction with learnable sink logit.
// Grid: (M * n_heads, 1, 1), Local: (128, 1, 1) -> each thread owns 4 of 512 channels.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_attn_g8_reduce_bf16(const global float* split_meta,
                                         const global float* split_acc,
                                         const global float* sinks,
                                         global ushort* out_latent,
                                         const int n_heads, const int n_splits) {
    const int mh  = (int)get_group_id(0);
    const int h   = mh % n_heads;
    const int lid = (int)get_local_id(0);

    const size_t base = (size_t)mh * (size_t)n_splits;
    const float sink_l = sinks[h];
    float g_max = sink_l;
    for (int s = 0; s < n_splits; ++s) {
        const float ss = split_meta[(base + (size_t)s) * 2 + 1];
        if (ss > 0.0f) {
            g_max = fmax(g_max, split_meta[(base + (size_t)s) * 2 + 0]);
        }
    }
    float g_sum = exp(sink_l - g_max);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ss = split_meta[(base + (size_t)s) * 2 + 1];
        if (ss > 0.0f) {
            const float sc = exp(split_meta[(base + (size_t)s) * 2 + 0] - g_max);
            g_sum += ss * sc;
            const global float* sa = split_acc + (base + (size_t)s) * (size_t)512;
            o0 = fma(sc, sa[lid],       o0);
            o1 = fma(sc, sa[lid + 128], o1);
            o2 = fma(sc, sa[lid + 256], o2);
            o3 = fma(sc, sa[lid + 384], o3);
        }
    }
    const float inv_s = 1.0f / g_sum;
    global ushort* yr = out_latent + (size_t)mh * (size_t)512;
    yr[lid]       = f2bf(o0 * inv_s);
    yr[lid + 128] = f2bf(o1 * inv_s);
    yr[lid + 256] = f2bf(o2 * inv_s);
    yr[lid + 384] = f2bf(o3 * inv_s);
}


// ------------------------------------------------------------------------------------------------------------
// 10. Absorbed V up-projection + sigmoid output gate:
//     out[row, h, v] = (sum_c out_latent[row, h, c] * W_v[h, v, c]) * sigmoid(gate[row, h, v])
//     W_v[h, v, c] = kv_b_weight[(h * (nope_dim + v_dim) + nope_dim + v) * kv_lora + c].
//     8-SG coalesced block-read kernel: Grid (ceil(v_dim / 8), M * n_heads, 1), Local (128, 1, 1).
//     Each SG (16 lanes) computes ONE output v with 100% coalesced intel_sub_group_block_read_us8 across c=0..511
//     (256B bursts instead of 1024B-strided scalar loads -> ~25x faster, 0 SLM, 0 barriers, 0 spills!).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_out_gate_bf16(const global ushort* out_latent,
                                   const global ushort* kv_b_weight,
                                   const global ushort* gate_buf,
                                   global ushort* out,
                                   const int M, const int n_heads,
                                   const int nope_dim, const int v_dim, const int kv_lora) {
    const int mh = (int)get_group_id(1);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int v = (int)get_group_id(0) * 8 + sg;
    if (mh >= M * n_heads || v >= v_dim) return;
    const int h = mh % n_heads;
    const global ushort* ol = out_latent + (size_t)mh * (size_t)kv_lora;
    const global ushort* wv = kv_b_weight + ((size_t)h * (size_t)(nope_dim + v_dim) + (size_t)(nope_dim + v)) * (size_t)kv_lora;
    float acc = 0.0f;
    if (kv_lora == 512) {
        const ushort8 ov0 = intel_sub_group_block_read_us8(ol + 0);
        const ushort8 w0  = intel_sub_group_block_read_us8(wv + 0);
        const ushort8 ov1 = intel_sub_group_block_read_us8(ol + 128);
        const ushort8 w1  = intel_sub_group_block_read_us8(wv + 128);

        acc = fma(bf2f(ov0.s0), bf2f(w0.s0), acc);
        acc = fma(bf2f(ov0.s1), bf2f(w0.s1), acc);
        acc = fma(bf2f(ov0.s2), bf2f(w0.s2), acc);
        acc = fma(bf2f(ov0.s3), bf2f(w0.s3), acc);
        acc = fma(bf2f(ov0.s4), bf2f(w0.s4), acc);
        acc = fma(bf2f(ov0.s5), bf2f(w0.s5), acc);
        acc = fma(bf2f(ov0.s6), bf2f(w0.s6), acc);
        acc = fma(bf2f(ov0.s7), bf2f(w0.s7), acc);

        const ushort8 ov2 = intel_sub_group_block_read_us8(ol + 256);
        const ushort8 w2  = intel_sub_group_block_read_us8(wv + 256);

        acc = fma(bf2f(ov1.s0), bf2f(w1.s0), acc);
        acc = fma(bf2f(ov1.s1), bf2f(w1.s1), acc);
        acc = fma(bf2f(ov1.s2), bf2f(w1.s2), acc);
        acc = fma(bf2f(ov1.s3), bf2f(w1.s3), acc);
        acc = fma(bf2f(ov1.s4), bf2f(w1.s4), acc);
        acc = fma(bf2f(ov1.s5), bf2f(w1.s5), acc);
        acc = fma(bf2f(ov1.s6), bf2f(w1.s6), acc);
        acc = fma(bf2f(ov1.s7), bf2f(w1.s7), acc);

        const ushort8 ov3 = intel_sub_group_block_read_us8(ol + 384);
        const ushort8 w3  = intel_sub_group_block_read_us8(wv + 384);

        acc = fma(bf2f(ov2.s0), bf2f(w2.s0), acc);
        acc = fma(bf2f(ov2.s1), bf2f(w2.s1), acc);
        acc = fma(bf2f(ov2.s2), bf2f(w2.s2), acc);
        acc = fma(bf2f(ov2.s3), bf2f(w2.s3), acc);
        acc = fma(bf2f(ov2.s4), bf2f(w2.s4), acc);
        acc = fma(bf2f(ov2.s5), bf2f(w2.s5), acc);
        acc = fma(bf2f(ov2.s6), bf2f(w2.s6), acc);
        acc = fma(bf2f(ov2.s7), bf2f(w2.s7), acc);

        acc = fma(bf2f(ov3.s0), bf2f(w3.s0), acc);
        acc = fma(bf2f(ov3.s1), bf2f(w3.s1), acc);
        acc = fma(bf2f(ov3.s2), bf2f(w3.s2), acc);
        acc = fma(bf2f(ov3.s3), bf2f(w3.s3), acc);
        acc = fma(bf2f(ov3.s4), bf2f(w3.s4), acc);
        acc = fma(bf2f(ov3.s5), bf2f(w3.s5), acc);
        acc = fma(bf2f(ov3.s6), bf2f(w3.s6), acc);
        acc = fma(bf2f(ov3.s7), bf2f(w3.s7), acc);
    } else {
        int c = 0;
        for (; c + 127 < kv_lora; c += 128) {
            const ushort8 ov = intel_sub_group_block_read_us8(ol + c);
            const ushort8 w8 = intel_sub_group_block_read_us8(wv + c);
            acc = fma(bf2f(ov.s0), bf2f(w8.s0), acc);
            acc = fma(bf2f(ov.s1), bf2f(w8.s1), acc);
            acc = fma(bf2f(ov.s2), bf2f(w8.s2), acc);
            acc = fma(bf2f(ov.s3), bf2f(w8.s3), acc);
            acc = fma(bf2f(ov.s4), bf2f(w8.s4), acc);
            acc = fma(bf2f(ov.s5), bf2f(w8.s5), acc);
            acc = fma(bf2f(ov.s6), bf2f(w8.s6), acc);
            acc = fma(bf2f(ov.s7), bf2f(w8.s7), acc);
        }
        for (int ci = c + lane; ci < kv_lora; ci += SG) {
            acc = fma(bf2f(ol[ci]), bf2f(wv[ci]), acc);
        }
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) {
        const size_t idx = (size_t)mh * (size_t)v_dim + (size_t)v;
        const float g = sigmoid_f(bf2f(gate_buf[idx]));
        out[idx] = f2bf(bfr(acc) * g);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 11. Compressed Indexer: pool complete groups of kpool=4 normalized token keys -> group_keys [n_groups, 128]
//     with key_norm + interleaved RoPE at group's first token position.
//     One WG (128 WI) per group.
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_idx_pool_groups_bf16(const global ushort* token_keys,
                                      const global float* w_val,
                                      const global float* w_gate,
                                      const global float* ape,
                                      const global float* key_norm_w,
                                      const global float* inv_freq,
                                      global ushort* group_keys_out,
                                      const int first_group, const int kpool,
                                      const int head_dim, const int rope_dim, const float eps) {
    const int g = get_group_id(0);
    const int gid = first_group + g;
    const int d = get_local_id(0);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();

    local float tk[4][128];
    local float part[8];
    local float pooled_sh[128];

    const int base_tok = gid * kpool;
    for (int t = 0; t < kpool; ++t) {
        tk[t][d] = bf2f(token_keys[(size_t)(base_tok + t) * (size_t)head_dim + (size_t)d]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Compute values[t, d] and gates[t, d] for this channel d
    float val[4];
    float gt[4];
    float gmax = -1e30f;
    for (int t = 0; t < kpool; ++t) {
        float vv = 0.0f, gg = 0.0f;
        for (int k = 0; k < head_dim; ++k) {
            float xk = tk[t][k];
            vv = fma(xk, w_val[(size_t)d * (size_t)head_dim + (size_t)k], vv);
            gg = fma(xk, w_gate[(size_t)d * (size_t)head_dim + (size_t)k], gg);
        }
        val[t] = vv;
        gt[t] = gg + ape[(size_t)t * (size_t)head_dim + (size_t)d];
        gmax = fmax(gmax, gt[t]);
    }
    float gsum = 0.0f;
    for (int t = 0; t < kpool; ++t) {
        gt[t] = exp(gt[t] - gmax);
        gsum += gt[t];
    }
    float p = 0.0f;
    for (int t = 0; t < kpool; ++t) p = fma(val[t], gt[t] / gsum, p);

    // RMSNorm over head_dim=128
    float sq = sub_group_reduce_add(p * p);
    if (lane == 0) part[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float sq_tot = 0.0f;
    for (int i = 0; i < 8; ++i) sq_tot += part[i];
    float normed = p * rsqrt(sq_tot / (float)head_dim + eps) * key_norm_w[d];
    pooled_sh[d] = bfr(normed);
    barrier(CLK_LOCAL_MEM_FENCE);

    // Interleaved RoPE on trailing rope_dim=64 at position base_tok
    const int nope = head_dim - rope_dim;
    float out_v = pooled_sh[d];
    if (d >= nope) {
        const int r = d - nope;
        const int pair = r >> 1;
        const float ang = (float)base_tok * inv_freq[pair];
        const float c = cos(ang);
        const float s = sin(ang);
        const float e = pooled_sh[nope + pair * 2];
        const float o = pooled_sh[nope + pair * 2 + 1];
        out_v = (r & 1) ? (o * c + e * s) : (e * c - o * s);
    }
    group_keys_out[(size_t)gid * (size_t)head_dim + (size_t)d] = f2bf(out_v);
}

// ------------------------------------------------------------------------------------------------------------
// 12. Compressed Indexer score: compute fp32 score[row, g] = sum_h head_w[row, h] * relu(q[row, h] . gk[g])
//     for g < own_group(row).
//     8-SG coalesced block-read kernel: Grid (ceil(n_groups / 8), M, 1), Local (128, 1, 1).
//     Each SG (16 lanes) computes ONE group g with 100% coalesced intel_sub_group_block_read_us8 (16x fewer cache lines).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_idx_score_groups_f32(const global ushort* q_idx,
                                      const global ushort* head_w,
                                      const global ushort* group_keys,
                                      global float* scores_out,
                                      const int start_pos, const int M,
                                      const int n_groups, const int kpool,
                                      const int n_heads, const int head_dim) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int g = (int)get_group_id(0) * 8 + sg;
    const int row = (int)get_group_id(1);
    if (g >= n_groups || row >= M) return;
    const int own_group = (start_pos + row) / kpool;
    if (g >= own_group) {
        if (lane == 0) scores_out[(size_t)row * (size_t)n_groups + (size_t)g] = -1e30f;
        return;
    }
    const float wscale = rsqrt((float)n_heads * (float)head_dim);
    const global ushort* gk = group_keys + (size_t)g * (size_t)head_dim;
    const global ushort* hw = head_w + (size_t)row * (size_t)n_heads;
    float total = 0.0f;
    if (head_dim == 128) {
        const ushort8 gkv = intel_sub_group_block_read_us8(gk);
        const float g0 = bf2f(gkv.s0), g1 = bf2f(gkv.s1), g2 = bf2f(gkv.s2), g3 = bf2f(gkv.s3);
        const float g4 = bf2f(gkv.s4), g5 = bf2f(gkv.s5), g6 = bf2f(gkv.s6), g7 = bf2f(gkv.s7);
        for (int h = 0; h < n_heads; ++h) {
            const global ushort* qh = q_idx + ((size_t)row * (size_t)n_heads + (size_t)h) * 128;
            const ushort8 qv = intel_sub_group_block_read_us8(qh);
            float dot = 0.0f;
            dot = fma(bf2f(qv.s0), g0, dot);
            dot = fma(bf2f(qv.s1), g1, dot);
            dot = fma(bf2f(qv.s2), g2, dot);
            dot = fma(bf2f(qv.s3), g3, dot);
            dot = fma(bf2f(qv.s4), g4, dot);
            dot = fma(bf2f(qv.s5), g5, dot);
            dot = fma(bf2f(qv.s6), g6, dot);
            dot = fma(bf2f(qv.s7), g7, dot);
            dot = sub_group_reduce_add(dot);
            if (lane == 0 && dot > 0.0f) {
                total = fma(bf2f(hw[h]) * wscale, dot, total);
            }
        }
    } else {
        for (int h = 0; h < n_heads; ++h) {
            const global ushort* qh = q_idx + ((size_t)row * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
            float dot = 0.0f;
            for (int d = lane; d < head_dim; d += SG) dot = fma(bf2f(qh[d]), bf2f(gk[d]), dot);
            dot = sub_group_reduce_add(dot);
            if (lane == 0 && dot > 0.0f) {
                total = fma(bf2f(hw[h]) * wscale, dot, total);
            }
        }
    }
    if (lane == 0) scores_out[(size_t)row * (size_t)n_groups + (size_t)g] = total;
}

// ------------------------------------------------------------------------------------------------------------
// 12b. GPU-side DSA Indexer exact top-K group selection + ascending kpool expansion (0 host syncs!).
//      Uses 4-pass 8-bit MSB radix threshold find in 1 KiB SLM -> exact match with CPU nth_element + ascending sort
//      (including exact smaller-index tie-break) for ANY context length up to 1M (256K groups).
//      Grid: (M, 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
static inline uint hy41_f32_to_sort_u32(float v) {
    uint u = as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_idx_topk_expand_i32(const global float* scores,
                                     global int* idx_table,
                                     global int* idx_lens,
                                     const int start_pos, const int M,
                                     const int visible_groups, const int kpool,
                                     const int recall, const int idx_width) {
    const int row = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (row >= M) return;

    const int pos = start_pos + row;
    const int own_g = pos / kpool;
    const int avail_g = min(own_g, visible_groups);
    const int take = min(recall, avail_g);
    global int* dst = idx_table + (size_t)row * (size_t)idx_width;
    const global float* sc = scores + (size_t)row * (size_t)visible_groups;

    if (avail_g <= recall) {
        const int tail_n = pos - own_g * kpool + 1;
        const int total_n = avail_g * kpool + tail_n;
        for (int g = lid; g < avail_g; g += 128) {
            for (int o = 0; o < kpool; ++o) dst[g * kpool + o] = g * kpool + o;
        }
        if (lid < tail_n) {
            dst[avail_g * kpool + lid] = own_g * kpool + lid;
        }
        if (lid == 0) idx_lens[row] = total_n;
        return;
    }

    local uint hist[256];
    local uint prefix_s;
    local uint rem_s;
    local uint gt_total_s;
    local uint eq_emitted_s;
    local uint out_base_s;
    local uint sg_eq_s[8];
    local uint sg_tk_s[8];

    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    if (lid == 0) {
        prefix_s = 0u;
        rem_s = (uint)take;
        gt_total_s = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4-pass MSB 8-bit radix selection -> exact 32-bit threshold `prefix_s`
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hist[lid] = 0u;
        hist[lid + 128] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint cur_pfx = prefix_s;
        for (int g = lid; g < avail_g; g += 128) {
            const uint k = hy41_f32_to_sort_u32(sc[g]);
            if ((k & mask) == cur_pfx) {
                atomic_inc(&hist[(k >> shift) & 0xFFu]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg == 0) {
            uint blk_sum = 0u;
            const int b_hi = 255 - lane * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) blk_sum += hist[b_hi - j];
            const uint blk_pre = sub_group_scan_exclusive_add(blk_sum);
            const uint rem0 = rem_s;
            if (blk_pre < rem0 && blk_pre + blk_sum >= rem0) {
                uint rem = rem0 - blk_pre;
                uint gt_add = blk_pre;
                uint chosen = 0u;
                for (int j = 0; j < 16; ++j) {
                    const int b = b_hi - j;
                    const uint c = hist[b];
                    if (c >= rem) {
                        chosen = (uint)b;
                        break;
                    }
                    rem -= c;
                    gt_add += c;
                }
                prefix_s = cur_pfx | (chosen << shift);
                rem_s = rem;
                gt_total_s += gt_add;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Parallel 128-thread emit in exact ascending group-id order (matching CPU nth_element + sort + a < b tie-break)
    const uint thresh = prefix_s;
    const uint eq_need = (uint)take - gt_total_s;
    if (lid == 0) {
        eq_emitted_s = 0u;
        out_base_s = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int base = 0; base < avail_g; base += 128) {
        const int g = base + lid;
        uint is_gt = 0u;
        uint is_eq = 0u;
        if (g < avail_g) {
            const uint k = hy41_f32_to_sort_u32(sc[g]);
            if (k > thresh) is_gt = 1u;
            else if (k == thresh) is_eq = 1u;
        }

        const uint sg_eq_pre = sub_group_scan_exclusive_add(is_eq);
        const uint sg_eq_tot = sub_group_reduce_add(is_eq);
        if (lane == 0) sg_eq_s[sg] = sg_eq_tot;
        barrier(CLK_LOCAL_MEM_FENCE);

        uint wg_eq_off = 0u;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < sg) wg_eq_off += sg_eq_s[s];
        }
        const uint eq_rank = eq_emitted_s + wg_eq_off + sg_eq_pre;
        const uint take_me = is_gt | ((is_eq != 0u && eq_rank < eq_need) ? 1u : 0u);

        const uint sg_tk_pre = sub_group_scan_exclusive_add(take_me);
        const uint sg_tk_tot = sub_group_reduce_add(take_me);
        if (lane == 0) sg_tk_s[sg] = sg_tk_tot;
        barrier(CLK_LOCAL_MEM_FENCE);

        uint wg_tk_off = 0u;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < sg) wg_tk_off += sg_tk_s[s];
        }
        if (take_me != 0u) {
            const uint out_p = out_base_s + wg_tk_off + sg_tk_pre;
            const int g0 = g * kpool;
            if (kpool == 4) {
                ((global int4*)dst)[out_p] = (int4)(g0, g0 + 1, g0 + 2, g0 + 3);
            } else {
                for (int o = 0; o < kpool; ++o) dst[out_p * (uint)kpool + (uint)o] = g0 + o;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            uint add_tk = 0u, add_eq = 0u;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                add_tk += sg_tk_s[s];
                add_eq += sg_eq_s[s];
            }
            out_base_s += add_tk;
            eq_emitted_s = min(eq_need, eq_emitted_s + add_eq);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int tail_n = pos - own_g * kpool + 1;
    if (lid < tail_n) {
        dst[take * kpool + lid] = own_g * kpool + lid;
    }
    if (lid == 0) idx_lens[row] = take * kpool + tail_n;
}

// ------------------------------------------------------------------------------------------------------------
// 13. FP8 E4M3 128x128 block-scaled linear: Y[m, n] = sum_k X[m, k] * (e4m3(W[n, k]) * S[n/128, k/128]).
//     Vectorized uint2 (8xFP8 = 128B/SG burst) + uint4 (8xBF16) loads for >= 88% MBU at M=1..16.
//     One SG (16 lanes) computes 1 output element (m, n). Grid: (ceil(N/8), M), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_fp8_b128_linear_bf16(const global ushort* x,
                                      const global uchar* w,
                                      const global ushort* w_scale,
                                      global ushort* y,
                                      const int M, const int N, const int K) {
    const int n = get_global_id(0) / SG;
    const int m = get_global_id(1);
    const int lane = get_sub_group_local_id();
    if (n >= N || m >= M) return;
    const int k_blocks = (K + 127) >> 7;
    const int nb = n >> 7;
    const global ushort* xr = x + (size_t)m * (size_t)K;
    const global uchar* wr = w + (size_t)n * (size_t)K;
    const global ushort* sr = w_scale + (size_t)nb * (size_t)k_blocks;
    float acc = 0.0f;
    if ((K & 127) == 0) {
        const global uint4* x4 = (const global uint4*)xr;
        const global uint2* w2 = (const global uint2*)wr;
        for (int kb = 0; kb < k_blocks; ++kb) {
            const float sc = bf2f(sr[kb]);
            const int idx = (kb << 4) + lane;  // 16 lanes x 8 elements = 128 elements per block
            const uint4 xv = x4[idx];
            const uint2 wv = w2[idx];
            float blk = 0.0f;
            blk = fma(bf2f((ushort)(xv.s0 & 0xFFFFu)), e4m3_to_f(wv.s0 & 0xFFu), blk);
            blk = fma(bf2f((ushort)(xv.s0 >> 16)),     e4m3_to_f((wv.s0 >> 8) & 0xFFu), blk);
            blk = fma(bf2f((ushort)(xv.s1 & 0xFFFFu)), e4m3_to_f((wv.s0 >> 16) & 0xFFu), blk);
            blk = fma(bf2f((ushort)(xv.s1 >> 16)),     e4m3_to_f((wv.s0 >> 24) & 0xFFu), blk);
            blk = fma(bf2f((ushort)(xv.s2 & 0xFFFFu)), e4m3_to_f(wv.s1 & 0xFFu), blk);
            blk = fma(bf2f((ushort)(xv.s2 >> 16)),     e4m3_to_f((wv.s1 >> 8) & 0xFFu), blk);
            blk = fma(bf2f((ushort)(xv.s3 & 0xFFFFu)), e4m3_to_f((wv.s1 >> 16) & 0xFFu), blk);
            blk = fma(bf2f((ushort)(xv.s3 >> 16)),     e4m3_to_f((wv.s1 >> 24) & 0xFFu), blk);
            acc = fma(blk, sc, acc);
        }
    } else {
        for (int kb = 0; kb < k_blocks; ++kb) {
            const float sc = bf2f(sr[kb]);
            const int k0 = kb << 7;
            const int kend = min(k0 + 128, K);
            float blk = 0.0f;
            for (int k = k0 + lane; k < kend; k += SG) {
                blk = fma(bf2f(xr[k]), e4m3_to_f((uint)wr[k]), blk);
            }
            acc = fma(blk, sc, acc);
        }
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) y[(size_t)m * (size_t)N + (size_t)n] = f2bf(acc);
}

// ------------------------------------------------------------------------------------------------------------
// 14. BF16 linear (optional BF16 bias): Y[m, n] = sum_k X[m, k] * W[n, k] (+ bias[n]).
//     Vectorized uint4 (8xBF16 = 256B/SG burst) for >= 88% MBU at M=1..3.
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_bf16_linear_bf16(const global ushort* x,
                                  const global ushort* w,
                                  const global ushort* bias,
                                  global ushort* y,
                                  const int M, const int N, const int K, const int has_bias) {
    const int n = get_global_id(0) / SG;
    const int m = get_global_id(1);
    const int lane = get_sub_group_local_id();
    if (n >= N || m >= M) return;
    const global ushort* xr = x + (size_t)m * (size_t)K;
    const global ushort* wr = w + (size_t)n * (size_t)K;
    float acc = 0.0f;
    if ((K & 127) == 0) {
        const global uint4* x4 = (const global uint4*)xr;
        const global uint4* w4 = (const global uint4*)wr;
        const int n_vec = K >> 3;
        for (int v = lane; v < n_vec; v += SG) {
            const uint4 xv = x4[v];
            const uint4 wv = w4[v];
            acc = fma(bf2f((ushort)(xv.s0 & 0xFFFFu)), bf2f((ushort)(wv.s0 & 0xFFFFu)), acc);
            acc = fma(bf2f((ushort)(xv.s0 >> 16)),     bf2f((ushort)(wv.s0 >> 16)),     acc);
            acc = fma(bf2f((ushort)(xv.s1 & 0xFFFFu)), bf2f((ushort)(wv.s1 & 0xFFFFu)), acc);
            acc = fma(bf2f((ushort)(xv.s1 >> 16)),     bf2f((ushort)(wv.s1 >> 16)),     acc);
            acc = fma(bf2f((ushort)(xv.s2 & 0xFFFFu)), bf2f((ushort)(wv.s2 & 0xFFFFu)), acc);
            acc = fma(bf2f((ushort)(xv.s2 >> 16)),     bf2f((ushort)(wv.s2 >> 16)),     acc);
            acc = fma(bf2f((ushort)(xv.s3 & 0xFFFFu)), bf2f((ushort)(wv.s3 & 0xFFFFu)), acc);
            acc = fma(bf2f((ushort)(xv.s3 >> 16)),     bf2f((ushort)(wv.s3 >> 16)),     acc);
        }
    } else {
        for (int k = lane; k < K; k += SG) {
            acc = fma(bf2f(xr[k]), bf2f(wr[k]), acc);
        }
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) {
        if (has_bias) acc += bf2f(bias[n]);
        y[(size_t)m * (size_t)N + (size_t)n] = f2bf(acc);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 15. BF16 lm_head -> FP32 logits: vectorized uint4 (8xBF16) for >= 90% MBU.
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_bf16_lm_head_f32(const global ushort* x,
                                  const global ushort* w,
                                  global float* logits,
                                  const int M, const int N, const int K) {
    const int n = get_global_id(0) / SG;
    const int m = get_global_id(1);
    const int lane = get_sub_group_local_id();
    if (n >= N || m >= M) return;
    const global ushort* xr = x + (size_t)m * (size_t)K;
    const global ushort* wr = w + (size_t)n * (size_t)K;
    float acc = 0.0f;
    if ((K & 127) == 0) {
        const global uint4* x4 = (const global uint4*)xr;
        const global uint4* w4 = (const global uint4*)wr;
        const int n_vec = K >> 3;
        for (int v = lane; v < n_vec; v += SG) {
            const uint4 xv = x4[v];
            const uint4 wv = w4[v];
            acc = fma(bf2f((ushort)(xv.s0 & 0xFFFFu)), bf2f((ushort)(wv.s0 & 0xFFFFu)), acc);
            acc = fma(bf2f((ushort)(xv.s0 >> 16)),     bf2f((ushort)(wv.s0 >> 16)),     acc);
            acc = fma(bf2f((ushort)(xv.s1 & 0xFFFFu)), bf2f((ushort)(wv.s1 & 0xFFFFu)), acc);
            acc = fma(bf2f((ushort)(xv.s1 >> 16)),     bf2f((ushort)(wv.s1 >> 16)),     acc);
            acc = fma(bf2f((ushort)(xv.s2 & 0xFFFFu)), bf2f((ushort)(wv.s2 & 0xFFFFu)), acc);
            acc = fma(bf2f((ushort)(xv.s2 >> 16)),     bf2f((ushort)(wv.s2 >> 16)),     acc);
            acc = fma(bf2f((ushort)(xv.s3 & 0xFFFFu)), bf2f((ushort)(wv.s3 & 0xFFFFu)), acc);
            acc = fma(bf2f((ushort)(xv.s3 >> 16)),     bf2f((ushort)(wv.s3 >> 16)),     acc);
        }
    } else {
        for (int k = lane; k < K; k += SG) {
            acc = fma(bf2f(xr[k]), bf2f(wr[k]), acc);
        }
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) logits[(size_t)m * (size_t)N + (size_t)n] = acc;
}

// ------------------------------------------------------------------------------------------------------------
// 16. Plain SwiGLU (for layer-0 dense MLP and shared expert, NO clamp).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_swiglu_bf16(const global ushort* gate, const global ushort* up,
                             global ushort* out, const int total) {
    const int i = get_global_id(0);
    if (i >= total) return;
    out[i] = f2bf(silu_f(bf2f(gate[i])) * bf2f(up[i]));
}

// ------------------------------------------------------------------------------------------------------------
// 17. Router GEMV + Sigmoid + e_score_correction_bias + top-16 selection + normalize + routed_scaling_factor.
//     One WG (128 WI = 8 SGs) per token row. Supports E <= 512, top_k <= 16.
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_router_sigmoid_topk_f32(const global ushort* x,
                                         const global ushort* w_gate,
                                         const global float* e_bias,
                                         global int* topk_ids,
                                         global float* topk_weights,
                                         const int H, const int E, const int top_k,
                                         const float route_scale, const int norm_topk) {
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();

    local float prob_sh[512];
    local float score_sh[512];

    const global ushort* xr = x + (size_t)row * (size_t)H;
    // 8 SGs compute E=512 router logits (64 experts per SG)
    for (int e = sg; e < E; e += 8) {
        const global ushort* wr = w_gate + (size_t)e * (size_t)H;
        float dot = 0.0f;
        for (int k = lane; k < H; k += SG) {
            dot = fma(bf2f(xr[k]), bf2f(wr[k]), dot);
        }
        dot = sub_group_reduce_add(dot);
        if (lane == 0) {
            float p = sigmoid_f(dot);
            prob_sh[e] = p;
            score_sh[e] = p + e_bias[e];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        int sel_id[16];
        float sel_w[16];
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_s = -1e30f;
            for (int e = 0; e < E; ++e) {
                float s = score_sh[e];
                if (s > best_s) {
                    best_s = s;
                    best_e = e;
                }
            }
            score_sh[best_e] = -1e30f;
            sel_id[k] = best_e;
            sel_w[k] = prob_sh[best_e];
            wsum += sel_w[k];
        }
        const float denom = (norm_topk && wsum > 1e-20f) ? (route_scale / wsum) : route_scale;
        global int* out_id = topk_ids + (size_t)row * (size_t)top_k;
        global float* out_w = topk_weights + (size_t)row * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            out_id[k] = sel_id[k];
            out_w[k] = sel_w[k] * denom;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 18. Routed LatentMoE INT4 g128 gate_up_proj + fused clamped SwiGLU (limit = 10.0).
//     gate_up_packed: int32 [2*inter, K/8] (first inter rows = gate, next inter rows = up; 8 x 4-bit sym offset-8)
//     gate_up_scale:  bf16  [2*inter, K/128]
//     x_latent: bf16 [K=1536] -> h_out: bf16 [inter=1536].
//     Grid: (inter * SG, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_int4_g128_moe_gate_up_swiglu_bf16(const global ushort* x_latent,
                                                   const global uint* gate_up_packed,
                                                   const global ushort* gate_up_scale,
                                                   global ushort* h_out,
                                                   const int inter, const int K,
                                                   const float swiglu_limit) {
    const int n = get_global_id(0) / SG;
    const int lane = get_sub_group_local_id();
    if (n >= inter) return;
    const int k_words = K >> 3;
    const int k_groups = K >> 7;  // group_size = 128 -> 16 uint32 words per group -> 1 uint32 per lane!
    const global uint* gp = gate_up_packed + (size_t)n * (size_t)k_words;
    const global uint* up = gate_up_packed + (size_t)(n + inter) * (size_t)k_words;
    const global ushort* gs = gate_up_scale + (size_t)n * (size_t)k_groups;
    const global ushort* us = gate_up_scale + (size_t)(n + inter) * (size_t)k_groups;

    const global uint4* x4 = (const global uint4*)x_latent;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int g = 0; g < k_groups; ++g) {
        const int widx = (g << 4) + lane;
        const uint4 xv = x4[widx];
        const uint gw = gp[widx];
        const uint uw = up[widx];
        float g_blk = 0.0f;
        float u_blk = 0.0f;
        const float x0 = bf2f((ushort)(xv.s0 & 0xFFFFu));
        const float x1 = bf2f((ushort)(xv.s0 >> 16));
        const float x2 = bf2f((ushort)(xv.s1 & 0xFFFFu));
        const float x3 = bf2f((ushort)(xv.s1 >> 16));
        const float x4f = bf2f((ushort)(xv.s2 & 0xFFFFu));
        const float x5 = bf2f((ushort)(xv.s2 >> 16));
        const float x6 = bf2f((ushort)(xv.s3 & 0xFFFFu));
        const float x7 = bf2f((ushort)(xv.s3 >> 16));
        g_blk = fma(x0, (float)((int)(gw & 0xFu) - 8), g_blk);
        u_blk = fma(x0, (float)((int)(uw & 0xFu) - 8), u_blk);
        g_blk = fma(x1, (float)((int)((gw >> 4) & 0xFu) - 8), g_blk);
        u_blk = fma(x1, (float)((int)((uw >> 4) & 0xFu) - 8), u_blk);
        g_blk = fma(x2, (float)((int)((gw >> 8) & 0xFu) - 8), g_blk);
        u_blk = fma(x2, (float)((int)((uw >> 8) & 0xFu) - 8), u_blk);
        g_blk = fma(x3, (float)((int)((gw >> 12) & 0xFu) - 8), g_blk);
        u_blk = fma(x3, (float)((int)((uw >> 12) & 0xFu) - 8), u_blk);
        g_blk = fma(x4f, (float)((int)((gw >> 16) & 0xFu) - 8), g_blk);
        u_blk = fma(x4f, (float)((int)((uw >> 16) & 0xFu) - 8), u_blk);
        g_blk = fma(x5, (float)((int)((gw >> 20) & 0xFu) - 8), g_blk);
        u_blk = fma(x5, (float)((int)((uw >> 20) & 0xFu) - 8), u_blk);
        g_blk = fma(x6, (float)((int)((gw >> 24) & 0xFu) - 8), g_blk);
        u_blk = fma(x6, (float)((int)((uw >> 24) & 0xFu) - 8), u_blk);
        g_blk = fma(x7, (float)((int)((gw >> 28) & 0xFu) - 8), g_blk);
        u_blk = fma(x7, (float)((int)((uw >> 28) & 0xFu) - 8), u_blk);
        g_acc = fma(g_blk, bf2f(gs[g]), g_acc);
        u_acc = fma(u_blk, bf2f(us[g]), u_acc);
    }
    g_acc = sub_group_reduce_add(g_acc);
    u_acc = sub_group_reduce_add(u_acc);
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            g_acc = fmin(g_acc, swiglu_limit);
            u_acc = clamp(u_acc, -swiglu_limit, swiglu_limit);
        }
        h_out[n] = f2bf(silu_f(g_acc) * u_acc);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 19. Routed LatentMoE INT4 g128 down_proj + weighted accumulate into FP32 latent accumulator.
//     down_packed: uint32 [latent=1536, inter/8=192], down_scale: bf16 [latent=1536, inter/128=12].
//     Grid: (latent * SG, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_int4_g128_moe_down_accum_f32(const global ushort* h_in,
                                              const global uint* down_packed,
                                              const global ushort* down_scale,
                                              global float* acc_out,
                                              const float weight,
                                              const int latent, const int inter,
                                              const int zero_init) {
    const int n = get_global_id(0) / SG;
    const int lane = get_sub_group_local_id();
    if (n >= latent) return;
    const int k_words = inter >> 3;
    const int k_groups = inter >> 7;
    const global uint* dp = down_packed + (size_t)n * (size_t)k_words;
    const global ushort* ds = down_scale + (size_t)n * (size_t)k_groups;

    const global uint4* h4 = (const global uint4*)h_in;
    float acc = 0.0f;
    for (int g = 0; g < k_groups; ++g) {
        const int widx = (g << 4) + lane;
        const uint4 hv = h4[widx];
        const uint dw = dp[widx];
        float blk = 0.0f;
        blk = fma(bf2f((ushort)(hv.s0 & 0xFFFFu)), (float)((int)(dw & 0xFu) - 8), blk);
        blk = fma(bf2f((ushort)(hv.s0 >> 16)),     (float)((int)((dw >> 4) & 0xFu) - 8), blk);
        blk = fma(bf2f((ushort)(hv.s1 & 0xFFFFu)), (float)((int)((dw >> 8) & 0xFu) - 8), blk);
        blk = fma(bf2f((ushort)(hv.s1 >> 16)),     (float)((int)((dw >> 12) & 0xFu) - 8), blk);
        blk = fma(bf2f((ushort)(hv.s2 & 0xFFFFu)), (float)((int)((dw >> 16) & 0xFu) - 8), blk);
        blk = fma(bf2f((ushort)(hv.s2 >> 16)),     (float)((int)((dw >> 20) & 0xFu) - 8), blk);
        blk = fma(bf2f((ushort)(hv.s3 & 0xFFFFu)), (float)((int)((dw >> 24) & 0xFu) - 8), blk);
        blk = fma(bf2f((ushort)(hv.s3 >> 16)),     (float)((int)((dw >> 28) & 0xFu) - 8), blk);
        acc = fma(blk, bf2f(ds[g]), acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) {
        acc_out[n] = (zero_init ? 0.0f : acc_out[n]) + acc * weight;
    }
}

// ------------------------------------------------------------------------------------------------------------
// 20. Engram per-head weighted RMSNorm: x [M, n_heads, head_dim] -> out [M, n_heads * head_dim]
//     Matches torch.nn.RMSNorm(eps=None -> 1e-6/bf16 eps, weight applied in fp32 then cast to bf16).
//     One SG (16 lanes) per (row, head). Grid: (M * n_heads * SG, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_engram_head_rmsnorm_bf16(const global ushort* x,
                                          const global ushort* weights,
                                          global ushort* out,
                                          const int M, const int n_heads, const int head_dim) {
    const int mh = get_global_id(0) / SG;
    const int lane = get_sub_group_local_id();
    if (mh >= M * n_heads) return;
    const int h = mh % n_heads;
    const global ushort* xr = x + (size_t)mh * (size_t)head_dim;
    const global ushort* wr = weights + (size_t)h * (size_t)head_dim;
    float sq = 0.0f;
    for (int d = lane; d < head_dim; d += SG) {
        float v = bf2f(xr[d]);
        sq = fma(v, v, sq);
    }
    sq = sub_group_reduce_add(sq);
    const float r = rsqrt(sq / (float)head_dim + 1e-6f);
    global ushort* yr = out + (size_t)mh * (size_t)head_dim;
    for (int d = lane; d < head_dim; d += SG) {
        yr[d] = f2bf(bf2f(xr[d]) * r * bf2f(wr[d]));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 21. Engram gate & injection into 4 residual streams:
//     key_proj_out [M, 4, H], val_proj_out [M, H], streams [M, 4, H], mask [M] (1 = active, 0 = skip).
//     Computes norm_key, norm_query, signed-sqrt sigmoid gate, unified_pre_gamma * rms_norm(val),
//     streams[s] += mask ? (gate[s] * main + main * unified_per_hc_scales[s]) : 0.
//     One WG (128 WI = 8 SGs) per row.
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_engram_gate_add_bf16(const global ushort* key_proj,
                                      const global ushort* val_proj,
                                      const global ushort* norm_key_w,
                                      const global ushort* norm_query_w,
                                      const global ushort* pre_gamma,
                                      const global ushort* hc_scales,
                                      const global int* mask,
                                      global ushort* streams,
                                      const int H, const int hc_mult) {
    const int row = get_group_id(0);
    if (mask[row] == 0) return;
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    local float part_v[8];
    local float part_k[8];
    local float part_q[8];
    local float part_d[8];

    const float inv_sqrt_h = rsqrt((float)H);
    local uint s_mv[2048];
    if ((H & 1) == 0 && H <= 4096) {
        const int H2 = H >> 1;
        const global uint* vr2 = (const global uint*)(val_proj + (size_t)row * (size_t)H);
        const global uint* pg2 = (const global uint*)pre_gamma;
        float vsq = 0.0f;
        for (int j = lid; j < H2; j += 128) {
            const uint vu = vr2[j];
            s_mv[j] = vu;
            const float v0 = as_float(vu << 16);
            const float v1 = as_float(vu & 0xFFFF0000u);
            vsq = fma(v0, v0, fma(v1, v1, vsq));
        }
        vsq = sub_group_reduce_add(vsq);
        if (lane == 0) part_v[sg] = vsq;
        barrier(CLK_LOCAL_MEM_FENCE);
        float vtot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) vtot += part_v[i];
        const float vr_inv = rsqrt(vtot / (float)H + 1e-6f);

        for (int j = lid; j < H2; j += 128) {
            const uint vu = s_mv[j];
            const uint pgu = pg2[j];
            const ushort m0 = f2bf(as_float(pgu << 16) * bfr(as_float(vu << 16) * vr_inv));
            const ushort m1 = f2bf(as_float(pgu & 0xFFFF0000u) * bfr(as_float(vu & 0xFFFF0000u) * vr_inv));
            s_mv[j] = (uint)m0 | ((uint)m1 << 16);
        }

        for (int s = 0; s < hc_mult; ++s) {
            const global uint* kr2 = (const global uint*)(key_proj + ((size_t)row * (size_t)hc_mult + (size_t)s) * (size_t)H);
            const global uint* nkw2 = (const global uint*)(norm_key_w + (size_t)s * (size_t)H);
            const global uint* nqw2 = (const global uint*)(norm_query_w + (size_t)s * (size_t)H);
            const global uint* hcs2 = (const global uint*)(hc_scales + (size_t)s * (size_t)H);
            global uint* sr2 = (global uint*)(streams + ((size_t)row * (size_t)hc_mult + (size_t)s) * (size_t)H);

            float ksq = 0.0f, qsq = 0.0f;
            for (int j = lid; j < H2; j += 128) {
                const uint kv = kr2[j];
                const uint qv = sr2[j];
                const float k0 = as_float(kv << 16), k1 = as_float(kv & 0xFFFF0000u);
                const float q0 = as_float(qv << 16), q1 = as_float(qv & 0xFFFF0000u);
                ksq = fma(k0, k0, fma(k1, k1, ksq));
                qsq = fma(q0, q0, fma(q1, q1, qsq));
            }
            ksq = sub_group_reduce_add(ksq);
            qsq = sub_group_reduce_add(qsq);
            if (lane == 0) {
                part_k[sg] = ksq;
                part_q[sg] = qsq;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float ktot = 0.0f, qtot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ktot += part_k[i];
                qtot += part_q[i];
            }
            const float kr_inv = rsqrt(ktot / (float)H + 1e-6f);
            const float qr_inv = rsqrt(qtot / (float)H + 1e-6f);

            float dot = 0.0f;
            for (int j = lid; j < H2; j += 128) {
                const uint kv = kr2[j];
                const uint qv = sr2[j];
                const uint kw = nkw2[j];
                const uint qw = nqw2[j];
                const float kn0 = bfr(as_float(kv << 16) * kr_inv * as_float(kw << 16));
                const float qn0 = bfr(as_float(qv << 16) * qr_inv * as_float(qw << 16));
                const float kn1 = bfr(as_float(kv & 0xFFFF0000u) * kr_inv * as_float(kw & 0xFFFF0000u));
                const float qn1 = bfr(as_float(qv & 0xFFFF0000u) * qr_inv * as_float(qw & 0xFFFF0000u));
                dot = fma(kn0, qn0, fma(kn1, qn1, dot));
            }
            dot = sub_group_reduce_add(dot);
            if (lane == 0) part_d[sg] = dot;
            barrier(CLK_LOCAL_MEM_FENCE);
            float dtot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dtot += part_d[i];
            const float logit = dtot * inv_sqrt_h;
            const float sgn = (logit > 0.0f) ? 1.0f : ((logit < 0.0f) ? -1.0f : 0.0f);
            const float gate = sigmoid_f(sqrt(fmax(fabs(logit), 1e-6f)) * sgn);

            for (int j = lid; j < H2; j += 128) {
                const uint mv = s_mv[j];
                const uint qv = sr2[j];
                const uint hu = hcs2[j];
                const float u0 = as_float(mv << 16) * (gate + as_float(hu << 16));
                const float u1 = as_float(mv & 0xFFFF0000u) * (gate + as_float(hu & 0xFFFF0000u));
                const ushort o0 = f2bf(as_float(qv << 16) + u0);
                const ushort o1 = f2bf(as_float(qv & 0xFFFF0000u) + u1);
                sr2[j] = (uint)o0 | ((uint)o1 << 16);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        return;
    }

    // Step 1: RMS of val_proj[row] (generic fallback)
    const global ushort* vr = val_proj + (size_t)row * (size_t)H;
    float vsq = 0.0f;
    for (int j = lid; j < H; j += 128) {
        float v = bf2f(vr[j]);
        vsq = fma(v, v, vsq);
    }
    vsq = sub_group_reduce_add(vsq);
    if (lane == 0) part_v[sg] = vsq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float vtot = 0.0f;
    for (int i = 0; i < 8; ++i) vtot += part_v[i];
    const float vr_inv = rsqrt(vtot / (float)H + 1e-6f);

    for (int s = 0; s < hc_mult; ++s) {
        const global ushort* kr = key_proj + ((size_t)row * (size_t)hc_mult + (size_t)s) * (size_t)H;
        const global ushort* nkw = norm_key_w + (size_t)s * (size_t)H;
        const global ushort* nqw = norm_query_w + (size_t)s * (size_t)H;
        global ushort* sr = streams + ((size_t)row * (size_t)hc_mult + (size_t)s) * (size_t)H;

        float ksq = 0.0f, qsq = 0.0f;
        for (int j = lid; j < H; j += 128) {
            float kv = bf2f(kr[j]);
            float qv = bf2f(sr[j]);
            ksq = fma(kv, kv, ksq);
            qsq = fma(qv, qv, qsq);
        }
        ksq = sub_group_reduce_add(ksq);
        qsq = sub_group_reduce_add(qsq);
        if (lane == 0) {
            part_k[sg] = ksq;
            part_q[sg] = qsq;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float ktot = 0.0f, qtot = 0.0f;
        for (int i = 0; i < 8; ++i) {
            ktot += part_k[i];
            qtot += part_q[i];
        }
        const float kr_inv = rsqrt(ktot / (float)H + 1e-6f);
        const float qr_inv = rsqrt(qtot / (float)H + 1e-6f);

        float dot = 0.0f;
        for (int j = lid; j < H; j += 128) {
            float kn = bfr(bf2f(kr[j]) * kr_inv * bf2f(nkw[j]));
            float qn = bfr(bf2f(sr[j]) * qr_inv * bf2f(nqw[j]));
            dot = fma(kn, qn, dot);
        }
        dot = sub_group_reduce_add(dot);
        if (lane == 0) part_d[sg] = dot;
        barrier(CLK_LOCAL_MEM_FENCE);
        float dtot = 0.0f;
        for (int i = 0; i < 8; ++i) dtot += part_d[i];
        const float logit = dtot * inv_sqrt_h;
        const float sgn = (logit > 0.0f) ? 1.0f : ((logit < 0.0f) ? -1.0f : 0.0f);
        const float gate = sigmoid_f(sqrt(fmax(fabs(logit), 1e-6f)) * sgn);

        const global ushort* hcs = hc_scales + (size_t)s * (size_t)H;
        for (int j = lid; j < H; j += 128) {
            float main_v = bfr(bf2f(pre_gamma[j]) * bfr(bf2f(vr[j]) * vr_inv));
            float upd = main_v * (gate + bf2f(hcs[j]));
            sr[j] = f2bf(bf2f(sr[j]) + upd);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 22. Utility: add two bf16 vectors (out = a + b) and convert f32 -> bf16
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_add_bf16(const global ushort* a, const global ushort* b, global ushort* out, const int total) {
    const int i = get_global_id(0);
    if (i >= total) return;
    out[i] = f2bf(bf2f(a[i]) + bf2f(b[i]));
}

__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_f32_to_bf16(const global float* src, global ushort* dst, const int total) {
    const int i = get_global_id(0);
    if (i >= total) return;
    dst[i] = f2bf(src[i]);
}

__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_zero_f32(global float* dst, const int total) {
    const int i = get_global_id(0);
    if (i >= total) return;
    dst[i] = 0.0f;
}

// ------------------------------------------------------------------------------------------------------------
// 23. Zero-sync GPU static-VRAM EXL3 slab planner (host_lru_ == nullptr, M <= 16, top_k <= 16, P <= 256).
//     Works identically for 1x GPU and 2x GPU (--tp 2): filters by e2local[e] >= 0, stably sorts owned pairs
//     by ascending expert id (bit-exact ndiff=0), builds slab groups {slot, first, cnt}, and pads unused
//     pairs/groups with -1 so downstream slab kernels execute with ZERO host d2h/sync/h2d across all 41 layers!
//     Grid: (1, 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_exl3_plan_slab_small(const global int* topk_ids,
                                      const global float* topk_w,
                                      const global int* e2local,
                                      global int* out_tok,
                                      global float* out_pw,
                                      global int* out_ord,
                                      global int* out_slot,
                                      global int* out_grp,
                                      const int moe_base_slot,
                                      const int M, const int top_k, const int E) {
    const int P = M * top_k;
    if (P <= 0 || P > 256 || M <= 0 || M > 16 || top_k <= 0 || top_k > 16) return;

    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_sort = (P <= 128) ? 128 : 256;

    local uint  s_key[256];
    local int   s_orig_sl[256];
    local float s_orig_w[256];
    local int   s_sorted_eid[256];
    local int   s_sorted_sl[256];
    local int   s_sorted_tok[256];
    local int   s_grp_first[257];
    local int   s_sg_own[8];
    local int   s_gsum0[8];
    local int   s_gsum1[8];

    int my_owned = 0;
    for (int i = lid; i < n_sort; i += 128) {
        int sl = -1;
        uint key = 0xFFFFFFFFu;
        float w = 0.0f;
        if (i < P) {
            const int e = topk_ids[i];
            w = topk_w[i];
            if (e >= 0 && e < E) {
                const int lsl = e2local[e];
                if (lsl >= 0) {
                    sl = moe_base_slot + lsl;
                    key = (((uint)e) << 8) | (uint)i;
                    ++my_owned;
                }
            }
        }
        s_key[i] = key;
        s_orig_sl[i] = sl;
        s_orig_w[i] = w;
    }
    const int sg_o = sub_group_reduce_add(my_owned);
    if (lane == 0) s_sg_own[sg] = sg_o;
    barrier(CLK_LOCAL_MEM_FENCE);

    int owned_cnt = 0;
    #pragma unroll
    for (int s = 0; s < 8; ++s) owned_cnt += s_sg_own[s];

    // Parallel stable bitonic sort on packed key = (eid << 8) | orig_idx (0xFFFFFFFFu sentinel).
    if (n_sort == 128) {
        uint v = s_key[lid];
        for (int k = 2; k <= 128; k <<= 1) {
            const bool asc = ((lid & k) == 0);
            for (int j = k >> 1; j > 0; j >>= 1) {
                uint pv;
                if (j < 16) {
                    pv = sub_group_shuffle_xor(v, (uint)j);
                } else {
                    s_key[lid] = v;
                    barrier(CLK_LOCAL_MEM_FENCE);
                    pv = s_key[lid ^ j];
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                const bool is_lo = ((lid & j) == 0);
                v = (is_lo == asc) ? min(v, pv) : max(v, pv);
            }
        }
        if (lid < P) {
            if (lid < owned_cnt) {
                const int eid  = (int)(v >> 8);
                const int orig = (int)(v & 0xFFu);
                const int t    = orig / top_k;
                const int sl   = s_orig_sl[orig];
                out_tok[lid] = t;
                out_pw[lid] = s_orig_w[orig];
                out_slot[lid] = sl;
                s_sorted_eid[lid] = eid;
                s_sorted_sl[lid] = sl;
                s_sorted_tok[lid] = t;
            } else {
                out_tok[lid] = 0;
                out_pw[lid] = 0.0f;
                out_slot[lid] = -1;
                s_sorted_eid[lid] = -1;
                s_sorted_sl[lid] = -1;
                s_sorted_tok[lid] = -1;
            }
        }
    } else {
        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int low_mask = j - 1;
                const int a = ((lid & ~low_mask) << 1) | (lid & low_mask);
                const int b = a | j;
                const uint va = s_key[a];
                const uint vb = s_key[b];
                const bool asc = ((a & k) == 0);
                if ((va > vb) == asc) {
                    s_key[a] = vb;
                    s_key[b] = va;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        for (int rank = lid; rank < P; rank += 128) {
            if (rank < owned_cnt) {
                const uint v   = s_key[rank];
                const int eid  = (int)(v >> 8);
                const int orig = (int)(v & 0xFFu);
                const int t    = orig / top_k;
                const int sl   = s_orig_sl[orig];
                out_tok[rank] = t;
                out_pw[rank] = s_orig_w[orig];
                out_slot[rank] = sl;
                s_sorted_eid[rank] = eid;
                s_sorted_sl[rank] = sl;
                s_sorted_tok[rank] = t;
            } else {
                out_tok[rank] = 0;
                out_pw[rank] = 0.0f;
                out_slot[rank] = -1;
                s_sorted_eid[rank] = -1;
                s_sorted_sl[rank] = -1;
                s_sorted_tok[rank] = -1;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Parallel O(1) group head detection + subgroup exclusive prefix sum across [0..255].
    const int h0 = (lid < owned_cnt && (lid == 0 || s_sorted_eid[lid] != s_sorted_eid[lid - 1])) ? 1 : 0;
    const int exc0 = sub_group_scan_exclusive_add(h0);
    const int tot0 = sub_group_broadcast(exc0 + h0, 15);
    if (lane == 0) s_gsum0[sg] = tot0;

    const int i1 = lid + 128;
    const int h1 = (i1 < owned_cnt && s_sorted_eid[i1] != s_sorted_eid[i1 - 1]) ? 1 : 0;
    const int exc1 = sub_group_scan_exclusive_add(h1);
    const int tot1 = sub_group_broadcast(exc1 + h1, 15);
    if (lane == 0) s_gsum1[sg] = tot1;
    barrier(CLK_LOCAL_MEM_FENCE);

    int off0 = 0, ng0 = 0, off1 = 0, ng1 = 0;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < sg) {
            off0 += s_gsum0[s];
            off1 += s_gsum1[s];
        }
        ng0 += s_gsum0[s];
        ng1 += s_gsum1[s];
    }
    const int ng = ng0 + ng1;
    if (h0 != 0) s_grp_first[off0 + exc0] = lid;
    if (h1 != 0) s_grp_first[ng0 + off1 + exc1] = i1;
    if (lid == 0) s_grp_first[ng] = owned_cnt;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int g = lid; g < P; g += 128) {
        if (g < ng) {
            const int first = s_grp_first[g];
            const int cnt = s_grp_first[g + 1] - first;
            out_grp[3 * g + 0] = s_sorted_sl[first];
            out_grp[3 * g + 1] = first;
            out_grp[3 * g + 2] = cnt;
        } else {
            out_grp[3 * g + 0] = -1;
            out_grp[3 * g + 1] = 0;
            out_grp[3 * g + 2] = 0;
        }
    }

    // Parallel 1-SG-per-token sorted rank gather (8 tokens simultaneously in <= 8 iterations!).
    for (int t = sg; t < M; t += 8) {
        int j_base = 0;
        for (int p0 = 0; p0 < owned_cnt; p0 += 16) {
            const int p = p0 + lane;
            const int match = (p < owned_cnt && s_sorted_tok[p] == t) ? 1 : 0;
            const int off = sub_group_scan_exclusive_add(match);
            if (match != 0 && (j_base + off) < top_k) {
                out_ord[t * top_k + j_base + off] = p;
            }
            j_base += sub_group_broadcast(off + match, 15);
        }
        for (int j = j_base + lane; j < top_k; j += 16) {
            out_ord[t * top_k + j] = -1;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 24. Fused Post-Norm + iHC Expand + Optional Next iHC Collapse + Optional Next Pre-Norm
//     - hy41_post_norm_ihc_bridge_bf16 (1x GPU): collapses 5 launches -> 1 launch.
//     - hy41_tp2_ar_post_ihc_pre_bf16  (2x GPU TP=2 P2P): collapses 6 launches -> 1 launch (single P2P fence!).
//     Grid: (M, 1, 1), Local: (256, 1, 1). Supports H <= 4096, (H & 7) == 0, hc_mult <= 4 (Hy4.1: H=4096, S=4).
//     Zero extra global round-trips for AR output, post-norm output, iHC dots, or collapsed intermediate.
// ------------------------------------------------------------------------------------------------------------
static inline void hy41_unpack_u4_bf16(const uint4 u, float v[8]) {
    v[0] = as_float((u.s0 & 0xFFFFu) << 16); v[1] = as_float(u.s0 & 0xFFFF0000u);
    v[2] = as_float((u.s1 & 0xFFFFu) << 16); v[3] = as_float(u.s1 & 0xFFFF0000u);
    v[4] = as_float((u.s2 & 0xFFFFu) << 16); v[5] = as_float(u.s2 & 0xFFFF0000u);
    v[6] = as_float((u.s3 & 0xFFFFu) << 16); v[7] = as_float(u.s3 & 0xFFFF0000u);
}

static inline uint4 hy41_pack_u4_bf16(const float v[8]) {
    return (uint4)(
        (uint)f2bf(v[0]) | ((uint)f2bf(v[1]) << 16),
        (uint)f2bf(v[2]) | ((uint)f2bf(v[3]) << 16),
        (uint)f2bf(v[4]) | ((uint)f2bf(v[5]) << 16),
        (uint)f2bf(v[6]) | ((uint)f2bf(v[7]) << 16)
    );
}

__attribute__((always_inline))
static inline void hy41_ihc_bridge_core(
    uint4 a_buf[2], float post_sq, const int n_iters,
    local uint4* s_st, local float* red_post, local float* red_ihc, local float* red_pre, local float* pre_w_sh,
    const global ushort* restrict post_norm_w,
    const global float*  restrict post_in,
    global ushort*       restrict streams,
    const global float*  restrict next_fn,
    const global float*  restrict next_base,
    const global float*  restrict next_scale,
    global float*        restrict post_out,
    global ushort*       restrict collapsed_out,
    const global ushort* restrict next_pre_norm_w,
    global ushort*       restrict x_pre_out,
    const int row, const int lid, const int sg, const int lane,
    const int H, const int hc_mult,
    const float norm_eps, const float hc_eps, const float hc_mag
) {
    const int n_vec = H >> 3;
    const int flat_dim = hc_mult * H;

    // 1. Optional Post-Norm (in registers)
    if (post_norm_w != 0) {
        post_sq = sub_group_reduce_add(post_sq);
        if (lane == 0) red_post[sg] = post_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += red_post[i];
        const float r_post = rsqrt(tot / (float)H + norm_eps);
        const global uint4* pw4 = (const global uint4*)post_norm_w;
        for (int c = 0; c < n_iters; ++c) {
            const int v = lid + c * 256;
            float av[8], wv[8], ov[8];
            hy41_unpack_u4_bf16(a_buf[c], av);
            hy41_unpack_u4_bf16(pw4[v], wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ov[k] = wv[k] * bfr(av[k] * r_post);
            }
            a_buf[c] = hy41_pack_u4_bf16(ov);
        }
    }

    // 2. iHC Expand (+ fused next iHC dot & sq + SLM stream cache if next_fn != NULL)
    float pw_prev[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        pw_prev[s] = (s < hc_mult) ? post_in[(size_t)row * (size_t)hc_mult + (size_t)s] : 0.0f;
    }
    float ihc_sq = 0.0f;
    float dot[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) dot[k] = 0.0f;
    const int n_rows_fn = 2 * hc_mult;

    for (int s = 0; s < hc_mult; ++s) {
        global uint4* st4 = (global uint4*)(streams + ((size_t)row * (size_t)hc_mult + (size_t)s) * (size_t)H);
        const float pws = pw_prev[s];
        for (int c = 0; c < n_iters; ++c) {
            const int v = lid + c * 256;
            float yv[8], sv[8], nv[8];
            hy41_unpack_u4_bf16(a_buf[c], yv);
            hy41_unpack_u4_bf16(st4[v], sv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                nv[k] = fma(pws, yv[k], sv[k]);
            }
            const uint4 new_u = hy41_pack_u4_bf16(nv);
            st4[v] = new_u;
            if (next_fn != 0) {
                s_st[(size_t)s * (size_t)n_vec + (size_t)v] = new_u;
                float nf[8];
                hy41_unpack_u4_bf16(new_u, nf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) ihc_sq = fma(nf[k], nf[k], ihc_sq);
                const size_t fn_elem_off = ((size_t)s * (size_t)n_vec + (size_t)v) * 2;
                for (int k = 0; k < n_rows_fn; ++k) {
                    const global float4* fn4 = (const global float4*)(next_fn + (size_t)k * (size_t)flat_dim) + fn_elem_off;
                    const float4 f0 = fn4[0];
                    const float4 f1 = fn4[1];
                    float dk = dot[k];
                    dk = fma(nf[0], f0.s0, dk); dk = fma(nf[1], f0.s1, dk);
                    dk = fma(nf[2], f0.s2, dk); dk = fma(nf[3], f0.s3, dk);
                    dk = fma(nf[4], f1.s0, dk); dk = fma(nf[5], f1.s1, dk);
                    dk = fma(nf[6], f1.s2, dk); dk = fma(nf[7], f1.s3, dk);
                    dot[k] = dk;
                }
            }
        }
    }
    if (next_fn == 0) return;

    // 3. Single-barrier reduction of ihc_sq + all 2*hc_mult dots
    ihc_sq = sub_group_reduce_add(ihc_sq);
    if (lane == 0) red_ihc[8 * 16 + sg] = ihc_sq;
    for (int k = 0; k < n_rows_fn; ++k) {
        const float dk = sub_group_reduce_add(dot[k]);
        if (lane == 0) red_ihc[k * 16 + sg] = dk;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        float sq_tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) sq_tot += red_ihc[8 * 16 + i];
        const float r_ihc = rsqrt(sq_tot / (float)flat_dim + norm_eps);
        if (lane < n_rows_fn) {
            float dtot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) dtot += red_ihc[lane * 16 + i];
            const float mix = dtot * r_ihc;
            if (lane < hc_mult) {
                pre_w_sh[lane] = sigmoid_f(mix * next_scale[0] + next_base[lane]) + hc_eps;
            } else {
                const int pk = lane - hc_mult;
                const float pw = hc_mag * sigmoid_f(mix * next_scale[1] + next_base[lane]) + hc_eps;
                post_out[(size_t)row * (size_t)hc_mult + (size_t)pk] = pw;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4. iHC Collapse from SLM (+ optional next Pre-Norm in registers)
    float pre_sq = 0.0f;
    global uint4* col4 = (collapsed_out != 0) ? (global uint4*)(collapsed_out + (size_t)row * (size_t)H) : 0;
    for (int c = 0; c < n_iters; ++c) {
        const int v = lid + c * 256;
        float acc[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
        for (int s = 0; s < hc_mult; ++s) {
            float sv[8];
            hy41_unpack_u4_bf16(s_st[(size_t)s * (size_t)n_vec + (size_t)v], sv);
            const float pw = pre_w_sh[s];
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fma(pw, sv[k], acc[k]);
        }
        const uint4 cu = hy41_pack_u4_bf16(acc);
        a_buf[c] = cu;
        if (col4 != 0) col4[v] = cu;
        if (next_pre_norm_w != 0) {
            float cf[8];
            hy41_unpack_u4_bf16(cu, cf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) pre_sq = fma(cf[k], cf[k], pre_sq);
        }
    }

    if (next_pre_norm_w != 0) {
        pre_sq = sub_group_reduce_add(pre_sq);
        if (lane == 0) red_pre[sg] = pre_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        float pre_tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) pre_tot += red_pre[i];
        const float r_pre = rsqrt(pre_tot / (float)H + norm_eps);
        const global uint4* pre_w4 = (const global uint4*)next_pre_norm_w;
        global uint4* out4 = (global uint4*)(x_pre_out + (size_t)row * (size_t)H);
        for (int c = 0; c < n_iters; ++c) {
            const int v = lid + c * 256;
            float cf[8], wf[8], ov[8];
            hy41_unpack_u4_bf16(a_buf[c], cf);
            hy41_unpack_u4_bf16(pre_w4[v], wf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ov[k] = wf[k] * bfr(cf[k] * r_pre);
            }
            out4[v] = hy41_pack_u4_bf16(ov);
        }
    }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_post_norm_ihc_bridge_bf16(
    const global ushort* restrict sub_out,
    const global ushort* restrict post_norm_w,
    const global float*  restrict post_in,
    global ushort*       restrict streams,
    const global float*  restrict next_fn,
    const global float*  restrict next_base,
    const global float*  restrict next_scale,
    global float*        restrict post_out,
    global ushort*       restrict collapsed_out,
    const global ushort* restrict next_pre_norm_w,
    global ushort*       restrict x_pre_out,
    const int H, const int hc_mult,
    const float norm_eps, const float hc_eps, const float hc_mag
) {
    if ((H & 7) != 0 || H <= 0 || H > 4096 || hc_mult <= 0 || hc_mult > 4) return;
    const int row  = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_vec = H >> 3;

    local uint4 s_st[4 * 512];
    local float red_post[16];
    local float red_ihc[9 * 16];
    local float red_pre[16];
    local float pre_w_sh[4];

    const global uint4* src4 = (const global uint4*)(sub_out + (size_t)row * (size_t)H);
    uint4 a_buf[2];
    float post_sq = 0.0f;
    int n_iters = 0;
    for (int v = lid; v < n_vec; v += 256) {
        const uint4 u = src4[v];
        a_buf[n_iters++] = u;
        if (post_norm_w != 0) {
            float av[8];
            hy41_unpack_u4_bf16(u, av);
            #pragma unroll
            for (int k = 0; k < 8; ++k) post_sq = fma(av[k], av[k], post_sq);
        }
    }

    hy41_ihc_bridge_core(
        a_buf, post_sq, n_iters,
        s_st, red_post, red_ihc, red_pre, pre_w_sh,
        post_norm_w, post_in, streams,
        next_fn, next_base, next_scale, post_out,
        collapsed_out, next_pre_norm_w, x_pre_out,
        row, lid, sg, lane, H, hc_mult, norm_eps, hc_eps, hc_mag
    );
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_tp2_ar_post_ihc_pre_bf16(
    global ushort*       restrict sub_out,
    global const ulong*  restrict peer_bufs,
    global const ulong*  restrict peer_flags,
    global uint*         restrict sync,
    const int rank, const int slot_stride,
    const global ushort* restrict post_norm_w,
    const global float*  restrict post_in,
    global ushort*       restrict streams,
    const global float*  restrict next_fn,
    const global float*  restrict next_base,
    const global float*  restrict next_scale,
    global float*        restrict post_out,
    global ushort*       restrict collapsed_out,
    const global ushort* restrict next_pre_norm_w,
    global ushort*       restrict x_pre_out,
    const int H, const int hc_mult,
    const float norm_eps, const float hc_eps, const float hc_mag
) {
    if ((H & 7) != 0 || H <= 0 || H > 4096 || hc_mult <= 0 || hc_mult > 4) return;
    const int row  = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int peer = 1 - rank;
    const int n_vec = H >> 3;

    local uint4 s_st[4 * 512];
    local float red_post[16];
    local float red_ihc[9 * 16];
    local float red_pre[16];
    local float pre_w_sh[4];
    local uint ep_slm;
    local int  bail_slm;

    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const long row_off  = (long)row * (long)H;
    const long slot_off = (long)slot * (long)slot_stride;

    const global uint4* src_v = (const global uint4*)(sub_out + row_off);
    global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);

    uint4 a_buf[2];
    int n_iters = 0;
    for (int v = lid; v < n_vec; v += 256) {
        const uint4 u = src_v[v];
        a_buf[n_iters++] = u;
        pdst[v] = u;
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        if ((int)get_num_groups(0) == 1) {
            sync[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        } else {
            volatile global atomic_uint* cnt = (volatile global atomic_uint*)(sync + 8);
            const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
            if ((int)old == (int)get_num_groups(0) - 1) {
                atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
                sync[0] = ep;
                atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
                volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
                atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
            }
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

    const global uint4* recv_v = (const global uint4*)(((const global ushort*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off);
    float post_sq = 0.0f;
    for (int c = 0; c < n_iters; ++c) {
        const int v = lid + c * 256;
        float av[8], bv[8], sv[8];
        hy41_unpack_u4_bf16(a_buf[c], av);
        hy41_unpack_u4_bf16(recv_v[v], bv);
        if (rank == 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) sv[k] = av[k] + bv[k];
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) sv[k] = bv[k] + av[k];
        }
        const uint4 sum_u = hy41_pack_u4_bf16(sv);
        a_buf[c] = sum_u;
        if (post_norm_w != 0) {
            float rf[8];
            hy41_unpack_u4_bf16(sum_u, rf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) post_sq = fma(rf[k], rf[k], post_sq);
        }
    }

    hy41_ihc_bridge_core(
        a_buf, post_sq, n_iters,
        s_st, red_post, red_ihc, red_pre, pre_w_sh,
        post_norm_w, post_in, streams,
        next_fn, next_base, next_scale, post_out,
        collapsed_out, next_pre_norm_w, x_pre_out,
        row, lid, sg, lane, H, hc_mult, norm_eps, hc_eps, hc_mag
    );
}

// ------------------------------------------------------------------------------------------------------------
// 24b. Wave-3 Split Multi-WG iHC Bridge (0-SLM Expand + 24-WG Parallel next_fn GEMV + 0-SLM Reduce/Collapse/Norm).
//      Eliminates the 1-WG 384 KiB sequential next_fn bottleneck in hy41_tp2_ar_post_ihc_pre_bf16 (54.4 -> ~24 us).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_post_norm_ihc_expand_bf16(
    const global ushort* restrict sub_out,
    const global ushort* restrict post_norm_w,
    const global float*  restrict post_in,
    global ushort*       restrict streams,
    const int H, const int hc_mult, const float norm_eps
) {
    if ((H & 7) != 0 || H <= 0 || H > 4096 || hc_mult <= 0 || hc_mult > 4) return;
    const int row  = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_vec = H >> 3;

    local float red_post[16];
    const global uint4* src4 = (const global uint4*)(sub_out + (size_t)row * (size_t)H);
    uint4 a_buf[2];
    float post_sq = 0.0f;
    int n_iters = 0;
    for (int v = lid; v < n_vec; v += 256) {
        const uint4 u = src4[v];
        a_buf[n_iters++] = u;
        if (post_norm_w != 0) {
            float av[8];
            hy41_unpack_u4_bf16(u, av);
            #pragma unroll
            for (int k = 0; k < 8; ++k) post_sq = fma(av[k], av[k], post_sq);
        }
    }

    if (post_norm_w != 0) {
        post_sq = sub_group_reduce_add(post_sq);
        if (lane == 0) red_post[sg] = post_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += red_post[i];
        const float r_post = rsqrt(tot / (float)H + norm_eps);
        const global uint4* pw4 = (const global uint4*)post_norm_w;
        for (int c = 0; c < n_iters; ++c) {
            const int v = lid + c * 256;
            float av[8], wv[8], ov[8];
            hy41_unpack_u4_bf16(a_buf[c], av);
            hy41_unpack_u4_bf16(pw4[v], wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) ov[k] = wv[k] * bfr(av[k] * r_post);
            a_buf[c] = hy41_pack_u4_bf16(ov);
        }
    }

    for (int s = 0; s < hc_mult; ++s) {
        global uint4* st4 = (global uint4*)(streams + ((size_t)row * (size_t)hc_mult + (size_t)s) * (size_t)H);
        const float pws = post_in[(size_t)row * (size_t)hc_mult + (size_t)s];
        for (int c = 0; c < n_iters; ++c) {
            const int v = lid + c * 256;
            float yv[8], sv[8], nv[8];
            hy41_unpack_u4_bf16(a_buf[c], yv);
            hy41_unpack_u4_bf16(st4[v], sv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) nv[k] = fma(pws, yv[k], sv[k]);
            st4[v] = hy41_pack_u4_bf16(nv);
        }
    }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_tp2_ar_post_expand_bf16(
    global ushort*       restrict sub_out,
    global const ulong*  restrict peer_bufs,
    global const ulong*  restrict peer_flags,
    global uint*         restrict sync,
    const int rank, const int slot_stride,
    const global ushort* restrict post_norm_w,
    const global float*  restrict post_in,
    global ushort*       restrict streams,
    const int H, const int hc_mult, const float norm_eps
) {
    if ((H & 7) != 0 || H <= 0 || H > 4096 || hc_mult <= 0 || hc_mult > 4) return;
    const int row  = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int peer = 1 - rank;
    const int n_vec = H >> 3;

    local float red_post[16];
    local uint ep_slm;
    local int  bail_slm;

    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const long row_off  = (long)row * (long)H;
    const long slot_off = (long)slot * (long)slot_stride;

    const global uint4* src_v = (const global uint4*)(sub_out + row_off);
    global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);

    uint4 a_buf[2];
    int n_iters = 0;
    for (int v = lid; v < n_vec; v += 256) {
        const uint4 u = src_v[v];
        a_buf[n_iters++] = u;
        pdst[v] = u;
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        if ((int)get_num_groups(0) == 1) {
            sync[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        } else {
            volatile global atomic_uint* cnt = (volatile global atomic_uint*)(sync + 8);
            const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
            if ((int)old == (int)get_num_groups(0) - 1) {
                atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
                sync[0] = ep;
                atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
                volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
                atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
            }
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

    const global uint4* recv_v = (const global uint4*)(((const global ushort*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off);
    float yv[2][8];
    float post_sq = 0.0f;
    for (int c = 0; c < n_iters; ++c) {
        const int v = lid + c * 256;
        float av[8], bv[8];
        hy41_unpack_u4_bf16(a_buf[c], av);
        hy41_unpack_u4_bf16(recv_v[v], bv);
        if (rank == 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) yv[c][k] = bfr(av[k] + bv[k]);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) yv[c][k] = bfr(bv[k] + av[k]);
        }
        if (post_norm_w != 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) post_sq = fma(yv[c][k], yv[c][k], post_sq);
        }
    }

    if (post_norm_w != 0) {
        post_sq = sub_group_reduce_add(post_sq);
        if (lane == 0) red_post[sg] = post_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += red_post[i];
        const float r_post = rsqrt(tot / (float)H + norm_eps);
        const global uint4* pw4 = (const global uint4*)post_norm_w;
        for (int c = 0; c < n_iters; ++c) {
            const int v = lid + c * 256;
            float wv[8];
            hy41_unpack_u4_bf16(pw4[v], wv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) yv[c][k] = bfr(wv[k] * bfr(yv[c][k] * r_post));
        }
    }

    const global float* post_row = post_in + (size_t)row * (size_t)hc_mult;
    for (int s = 0; s < hc_mult; ++s) {
        global uint4* st4 = (global uint4*)(streams + ((size_t)row * (size_t)hc_mult + (size_t)s) * (size_t)H);
        const float pws = post_row[s];
        for (int c = 0; c < n_iters; ++c) {
            const int v = lid + c * 256;
            float sv[8], nv[8];
            hy41_unpack_u4_bf16(st4[v], sv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) nv[k] = fma(pws, yv[c][k], sv[k]);
            st4[v] = hy41_pack_u4_bf16(nv);
        }
    }
}

// Multi-WG parallel iHC dot + norm-sq across up to 32 Xe-Cores (24 WGs x 64 threads for H=3072, hc_mult=4).
// Grid: (n_parts, M, 1), Local: (64, 1, 1). Writes 9 partial floats per (row, part): [dot0..dot7, ihc_sq].
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_ihc_dot_multiwg_f32(
    const global ushort* restrict streams,
    const global float*  restrict hc_fn,
    global float*        restrict part_out,
    const int H, const int hc_mult, const int n_parts
) {
    if ((H & 7) != 0 || H <= 0 || hc_mult <= 0 || hc_mult > 4 || n_parts <= 0 || n_parts > 32) return;
    const int part = (int)get_group_id(0);
    const int row  = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int flat_dim = hc_mult * H;
    const int flat_vec = flat_dim >> 3;
    const int n_rows_fn = 2 * hc_mult;
    const int stride = n_parts * 64;

    const global uint4* st4 = (const global uint4*)(streams + (size_t)row * (size_t)flat_dim);
    float ihc_sq = 0.0f;
    float dot[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) dot[k] = 0.0f;

    for (int v = part * 64 + lid; v < flat_vec; v += stride) {
        float nf[8];
        hy41_unpack_u4_bf16(st4[v], nf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ihc_sq = fma(nf[j], nf[j], ihc_sq);
        const size_t fn_v2 = (size_t)v * 2u;
        for (int k = 0; k < n_rows_fn; ++k) {
            const global float4* fn4 = (const global float4*)(hc_fn + (size_t)k * (size_t)flat_dim) + fn_v2;
            const float4 f0 = fn4[0];
            const float4 f1 = fn4[1];
            float dk = dot[k];
            dk = fma(nf[0], f0.s0, dk); dk = fma(nf[1], f0.s1, dk);
            dk = fma(nf[2], f0.s2, dk); dk = fma(nf[3], f0.s3, dk);
            dk = fma(nf[4], f1.s0, dk); dk = fma(nf[5], f1.s1, dk);
            dk = fma(nf[6], f1.s2, dk); dk = fma(nf[7], f1.s3, dk);
            dot[k] = dk;
        }
    }

    local float red[9 * 4];
    const float sq_sg = sub_group_reduce_add(ihc_sq);
    if (lane == 0) red[8 * 4 + sg] = sq_sg;
    for (int k = 0; k < n_rows_fn; ++k) {
        const float dk = sub_group_reduce_add(dot[k]);
        if (lane == 0) red[k * 4 + sg] = dk;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0 && lane < 9) {
        float sum = 0.0f;
        if (lane < n_rows_fn || lane == 8) {
            sum = (red[lane * 4 + 0] + red[lane * 4 + 1]) + (red[lane * 4 + 2] + red[lane * 4 + 3]);
        }
        part_out[((size_t)row * (size_t)n_parts + (size_t)part) * 9u + (size_t)lane] = sum;
    }
}

// 0-SLM Reduce partial iHC dots + Collapse L2-hot streams + Optional Pre-RMSNorm in registers.
// Grid: (M, 1, 1), Local: (256, 1, 1).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_ihc_reduce_collapse_rmsnorm_bf16(
    const global ushort* restrict streams,
    const global float*  restrict part_out,
    const global float*  restrict hc_base,
    const global float*  restrict hc_scale,
    global float*        restrict post_out,
    global ushort*       restrict collapsed_out,
    const global ushort* restrict pre_norm_w,
    global ushort*       restrict x_pre_out,
    const int H, const int hc_mult, const int n_parts,
    const float norm_eps, const float hc_eps, const float hc_mag
) {
    if ((H & 7) != 0 || H <= 0 || H > 4096 || hc_mult <= 0 || hc_mult > 4 || n_parts <= 0 || n_parts > 32) return;
    const int row  = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_vec = H >> 3;
    const int flat_dim = hc_mult * H;
    const int n_rows_fn = 2 * hc_mult;

    local float dtot_sh[9];
    local float pre_w_sh[4];
    local float red_pre[16];

    // Parallelize all 9 partial reductions across subgroups 0..8 (bit-exact 0 ULP to serial sg==0 loop!).
    if (sg < n_rows_fn || sg == 8) {
        const global float* rp = part_out + (size_t)row * (size_t)n_parts * 9u;
        float lane_sum = 0.0f;
        for (int p = lane; p < n_parts; p += 16) lane_sum += rp[(size_t)p * 9u + (size_t)sg];
        const float tot = sub_group_reduce_add(lane_sum);
        if (lane == 0) dtot_sh[sg] = tot;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0 && lane < n_rows_fn) {
        const float r_ihc = rsqrt(dtot_sh[8] / (float)flat_dim + norm_eps);
        const float mix = dtot_sh[lane] * r_ihc;
        if (lane < hc_mult) {
            pre_w_sh[lane] = sigmoid_f(mix * hc_scale[0] + hc_base[lane]) + hc_eps;
        } else {
            const int pk = lane - hc_mult;
            post_out[(size_t)row * (size_t)hc_mult + (size_t)pk] =
                hc_mag * sigmoid_f(mix * hc_scale[1] + hc_base[lane]) + hc_eps;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float pw0 = pre_w_sh[0];
    const float pw1 = (hc_mult > 1) ? pre_w_sh[1] : 0.0f;
    const float pw2 = (hc_mult > 2) ? pre_w_sh[2] : 0.0f;
    const float pw3 = (hc_mult > 3) ? pre_w_sh[3] : 0.0f;

    const global uint4* st_base = (const global uint4*)(streams + (size_t)row * (size_t)flat_dim);
    global uint4* col4 = (collapsed_out != 0) ? (global uint4*)(collapsed_out + (size_t)row * (size_t)H) : 0;

    uint4 a_buf[2];
    int n_iters = 0;
    float pre_sq = 0.0f;
    for (int v = lid; v < n_vec; v += 256) {
        float acc[8];
        float sv[8];
        hy41_unpack_u4_bf16(st_base[v], sv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = pw0 * sv[k];
        if (hc_mult > 1) {
            hy41_unpack_u4_bf16(st_base[(size_t)n_vec + (size_t)v], sv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fma(pw1, sv[k], acc[k]);
        }
        if (hc_mult > 2) {
            hy41_unpack_u4_bf16(st_base[(size_t)(2 * n_vec) + (size_t)v], sv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fma(pw2, sv[k], acc[k]);
        }
        if (hc_mult > 3) {
            hy41_unpack_u4_bf16(st_base[(size_t)(3 * n_vec) + (size_t)v], sv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fma(pw3, sv[k], acc[k]);
        }
        const uint4 cu = hy41_pack_u4_bf16(acc);
        a_buf[n_iters++] = cu;
        if (col4 != 0) col4[v] = cu;
        if (pre_norm_w != 0) {
            float cf[8];
            hy41_unpack_u4_bf16(cu, cf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) pre_sq = fma(cf[k], cf[k], pre_sq);
        }
    }

    if (pre_norm_w != 0) {
        pre_sq = sub_group_reduce_add(pre_sq);
        if (lane == 0) red_pre[sg] = pre_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        float pre_tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) pre_tot += red_pre[i];
        const float r_pre = rsqrt(pre_tot / (float)H + norm_eps);
        const global uint4* pre_w4 = (const global uint4*)pre_norm_w;
        global uint4* out4 = (global uint4*)(x_pre_out + (size_t)row * (size_t)H);
        for (int c = 0; c < n_iters; ++c) {
            const int v = lid + c * 256;
            float cf[8], wf[8], ov[8];
            hy41_unpack_u4_bf16(a_buf[c], cf);
            hy41_unpack_u4_bf16(pre_w4[v], wf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) ov[k] = wf[k] * bfr(cf[k] * r_pre);
            out4[v] = hy41_pack_u4_bf16(ov);
        }
    }
}

// Position-indirect RMSNorm writing row `r` to `y_base + (pos_buf[0] + r) * out_stride` (for graph-recorded indexer).
// Grid: (M, 1, 1), Local: (128, 1, 1).
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_rmsnorm_at_pos_bf16(
    const global ushort* restrict x,
    const global ushort* restrict w,
    global ushort*       restrict y_base,
    const global int*    restrict pos_buf,
    const int D, const int in_stride, const int out_stride, const float eps
) {
    const int row  = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int dst_row = pos_buf[0] + row;

    const global ushort* xr = x + (size_t)row * (size_t)in_stride;
    global ushort* yr = y_base + (size_t)dst_row * (size_t)out_stride;

    float sq = 0.0f;
    for (int i = lid; i < D; i += 128) {
        const float v = bf2f(xr[i]);
        sq = fma(v, v, sq);
    }
    sq = sub_group_reduce_add(sq);
    local float part[8];
    if (lane == 0) part[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = rsqrt(tot / (float)D + eps);
    for (int i = lid; i < D; i += 128) {
        yr[i] = f2bf(bf2f(w[i]) * bfr(bf2f(xr[i]) * r));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 25. Coalesced Transposed-W_k^T MLA Absorb-Q + Fused Interleaved RoPE (static start_pos & _dynpos).
//     wk_t layout: [n_heads, kv_lora, nope_dim] BF16 (row-major by (h, c, d), 64B-aligned 384B rows for nope=192!).
//     Reads q_b [M, n_heads, nope_dim + rope_dim] ONCE per SG (128+64 block reads), computes 4 output cols c/SG
//     with 100% coalesced 256B+128B bursts, and in g0==0 applies interleaved RoPE to trailing rope_dim channels
//     directly into q_full [M, n_heads, kv_lora + rope_dim] (if inv_freq != NULL, else copies q_rot).
//     Grid: (ceil(kv_lora / 32), M * n_heads, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((always_inline))
static inline void hy41_mla_absorb_q_rope_t_impl(
    const global ushort* restrict q_b,
    const global ushort* restrict wk_t,
    const global float*  restrict inv_freq,
    global ushort*       restrict q_full,
    const int start_pos, const int M, const int n_heads,
    const int nope_dim, const int rope_dim, const int kv_lora
) {
    const int g0   = (int)get_group_id(0);
    const int mh   = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (mh >= M * n_heads) return;

    const int row = mh / n_heads;
    const int h   = mh % n_heads;
    const int qk_dim = nope_dim + rope_dim;
    const int kv_dim = kv_lora + rope_dim;
    const global ushort* qr = q_b + (size_t)mh * (size_t)qk_dim;
    global ushort* dst = q_full + (size_t)mh * (size_t)kv_dim;

    if (g0 == 0) {
        const int half_r = rope_dim >> 1;
        const int pos = start_pos + row;
        for (int pair = lid; pair < half_r; pair += 128) {
            const int r0 = pair * 2;
            const ushort b0 = qr[nope_dim + r0];
            const ushort b1 = qr[nope_dim + r0 + 1];
            if (inv_freq != 0) {
                const float ang = (float)pos * inv_freq[pair];
                const float c = cos(ang);
                const float s = sin(ang);
                const float e = bf2f(b0);
                const float o = bf2f(b1);
                dst[kv_lora + r0]     = f2bf(e * c - o * s);
                dst[kv_lora + r0 + 1] = f2bf(o * c + e * s);
            } else {
                dst[kv_lora + r0]     = b0;
                dst[kv_lora + r0 + 1] = b1;
            }
        }
    }

    const int c_base = g0 * 32 + sg * 4;
    if (c_base >= kv_lora) return;
    const size_t head_w_base = (size_t)h * (size_t)kv_lora * (size_t)nope_dim;

    if (nope_dim == 192) {
        const ushort8 qv0 = intel_sub_group_block_read_us8(qr);
        const ushort4 qv1 = intel_sub_group_block_read_us4(qr + 128);
        const float q0 = bf2f(qv0.s0), q1 = bf2f(qv0.s1), q2 = bf2f(qv0.s2), q3 = bf2f(qv0.s3);
        const float q4 = bf2f(qv0.s4), q5 = bf2f(qv0.s5), q6 = bf2f(qv0.s6), q7 = bf2f(qv0.s7);
        const float q8 = bf2f(qv1.s0), q9 = bf2f(qv1.s1), q10 = bf2f(qv1.s2), q11 = bf2f(qv1.s3);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = c_base + k;
            if (c < kv_lora) {
                const global ushort* wr = wk_t + head_w_base + (size_t)c * (size_t)192;
                const ushort8 w0 = intel_sub_group_block_read_us8(wr);
                const ushort4 w1 = intel_sub_group_block_read_us4(wr + 128);
                float acc = 0.0f;
                acc = fma(q0,  bf2f(w0.s0), acc);
                acc = fma(q1,  bf2f(w0.s1), acc);
                acc = fma(q2,  bf2f(w0.s2), acc);
                acc = fma(q3,  bf2f(w0.s3), acc);
                acc = fma(q4,  bf2f(w0.s4), acc);
                acc = fma(q5,  bf2f(w0.s5), acc);
                acc = fma(q6,  bf2f(w0.s6), acc);
                acc = fma(q7,  bf2f(w0.s7), acc);
                acc = fma(q8,  bf2f(w1.s0), acc);
                acc = fma(q9,  bf2f(w1.s1), acc);
                acc = fma(q10, bf2f(w1.s2), acc);
                acc = fma(q11, bf2f(w1.s3), acc);
                acc = sub_group_reduce_add(acc);
                if (lane == 0) dst[c] = f2bf(acc);
            }
        }
        return;
    }

    for (int k = 0; k < 4; ++k) {
        const int c = c_base + k;
        if (c >= kv_lora) break;
        const global ushort* wr = wk_t + head_w_base + (size_t)c * (size_t)nope_dim;
        float acc = 0.0f;
        for (int d = lane; d < nope_dim; d += SG) {
            acc = fma(bf2f(qr[d]), bf2f(wr[d]), acc);
        }
        acc = sub_group_reduce_add(acc);
        if (lane == 0) dst[c] = f2bf(acc);
    }
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_absorb_q_rope_t_bf16(
    const global ushort* restrict q_b,
    const global ushort* restrict wk_t,
    const global float*  restrict inv_freq,
    global ushort*       restrict q_full,
    const int start_pos, const int M, const int n_heads,
    const int nope_dim, const int rope_dim, const int kv_lora
) {
    hy41_mla_absorb_q_rope_t_impl(q_b, wk_t, inv_freq, q_full, start_pos, M, n_heads, nope_dim, rope_dim, kv_lora);
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_absorb_q_rope_t_dynpos_bf16(
    const global ushort* restrict q_b,
    const global ushort* restrict wk_t,
    const global float*  restrict inv_freq,
    global ushort*       restrict q_full,
    const global int*    restrict pos_buf,
    const int M, const int n_heads,
    const int nope_dim, const int rope_dim, const int kv_lora
) {
    hy41_mla_absorb_q_rope_t_impl(q_b, wk_t, inv_freq, q_full, pos_buf[0], M, n_heads, nope_dim, rope_dim, kv_lora);
}

// ------------------------------------------------------------------------------------------------------------
// 26. Fused kv_a_layernorm (kv_lora=512) + Interleaved RoPE (rope_dim=64) + KV Cache Store (static & _dynpos).
//     Exact same 128-thread uint-pair RMSNorm reduction order as hy41_rmsnorm_bf16 (100% bit-exact ndiff=0!).
//     Grid: (M, 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((always_inline))
static inline void hy41_kv_norm_rope_store_impl(
    const global ushort* restrict kv_a_raw,
    const global ushort* restrict kv_norm_w,
    const global float*  restrict inv_freq,
    global ushort*       restrict kv_cache,
    local float*         restrict part,
    const int start_pos, const int kv_lora, const int rope_dim,
    const int ring_cap, const float eps
) {
    const int row  = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int kv_dim = kv_lora + rope_dim;
    const int pos  = start_pos + row;
    const int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;

    const global ushort* src = kv_a_raw + (size_t)row * (size_t)kv_dim;
    global ushort* dst = kv_cache + (size_t)slot * (size_t)kv_dim;

    if (((kv_lora | rope_dim) & 1) == 0 && kv_lora <= 4096) {
        const int N2 = kv_lora >> 1;
        const global uint* xr2 = (const global uint*)src;
        const global uint* wr2 = (const global uint*)kv_norm_w;
        global uint* yr2 = (global uint*)dst;
        uint xv[16];
        float s = 0.0f;
        int cnt = 0;
        for (int i = lid; i < N2; i += 128) {
            const uint u = xr2[i];
            xv[cnt++] = u;
            const float v0 = as_float(u << 16);
            const float v1 = as_float(u & 0xFFFF0000u);
            s = fma(v0, v0, fma(v1, v1, s));
        }
        s = sub_group_reduce_add(s);
        if (lane == 0) part[sg] = s;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += part[i];
        const float r = rsqrt(tot / (float)kv_lora + eps);
        cnt = 0;
        for (int i = lid; i < N2; i += 128) {
            const uint u = xv[cnt++];
            const uint wu = wr2[i];
            const float n0 = bfr(as_float(u << 16) * r);
            const float n1 = bfr(as_float(u & 0xFFFF0000u) * r);
            const ushort o0 = f2bf(as_float(wu << 16) * n0);
            const ushort o1 = f2bf(as_float(wu & 0xFFFF0000u) * n1);
            yr2[i] = (uint)o0 | ((uint)o1 << 16);
        }
        const int half_r = rope_dim >> 1;
        for (int pair = lid; pair < half_r; pair += 128) {
            const uint ku = xr2[N2 + pair];
            const float e = as_float(ku << 16);
            const float o = as_float(ku & 0xFFFF0000u);
            const float ang = (float)pos * inv_freq[pair];
            const float c = cos(ang);
            const float sn = sin(ang);
            const ushort r0 = f2bf(e * c - o * sn);
            const ushort r1 = f2bf(o * c + e * sn);
            yr2[N2 + pair] = (uint)r0 | ((uint)r1 << 16);
        }
        return;
    }

    float s = 0.0f;
    for (int i = lid; i < kv_lora; i += 128) {
        const float v = bf2f(src[i]);
        s = fma(v, v, s);
    }
    s = sub_group_reduce_add(s);
    if (lane == 0) part[sg] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = rsqrt(tot / (float)kv_lora + eps);
    for (int i = lid; i < kv_lora; i += 128) {
        dst[i] = f2bf(bf2f(kv_norm_w[i]) * bfr(bf2f(src[i]) * r));
    }
    const int half_r = rope_dim >> 1;
    for (int pair = lid; pair < half_r; pair += 128) {
        const float ang = (float)pos * inv_freq[pair];
        const float c = cos(ang);
        const float sn = sin(ang);
        const float e = bf2f(src[kv_lora + pair * 2]);
        const float o = bf2f(src[kv_lora + pair * 2 + 1]);
        dst[kv_lora + pair * 2]     = f2bf(e * c - o * sn);
        dst[kv_lora + pair * 2 + 1] = f2bf(o * c + e * sn);
    }
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_kv_norm_rope_store_bf16(
    const global ushort* restrict kv_a_raw,
    const global ushort* restrict kv_norm_w,
    const global float*  restrict inv_freq,
    global ushort*       restrict kv_cache,
    const int start_pos, const int kv_lora, const int rope_dim,
    const int ring_cap, const float eps
) {
    local float part[8];
    hy41_kv_norm_rope_store_impl(kv_a_raw, kv_norm_w, inv_freq, kv_cache, part, start_pos, kv_lora, rope_dim, ring_cap, eps);
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_kv_norm_rope_store_dynpos_bf16(
    const global ushort* restrict kv_a_raw,
    const global ushort* restrict kv_norm_w,
    const global float*  restrict inv_freq,
    global ushort*       restrict kv_cache,
    const global int*    restrict pos_buf,
    const int kv_lora, const int rope_dim,
    const int ring_cap, const float eps
) {
    local float part[8];
    hy41_kv_norm_rope_store_impl(kv_a_raw, kv_norm_w, inv_freq, kv_cache, part, pos_buf[0], kv_lora, rope_dim, ring_cap, eps);
}

// ------------------------------------------------------------------------------------------------------------
// 27. Wave-3 128-Thread (8-SG) 4-Scalar-Register Parallel Router Top-K Selection (E <= 512, top_k <= 16).
//     Bit-exact with hy41_router_topk_from_logits_f32 (same score > best || (score == best && idx < best_idx)
//     tie-break, same sequential wsum order, same (w / (wsum + 1e-20f)) * route_scale).
//     Each lane holds ONLY 4 scalar floats (v0..v3, zero register arrays), double-buffered 1-barrier/round SLM!
//     Grid: (M, 1, 1), Local: (128, 1, 1) — ~4 us instead of 27.6 us (6.5x faster, saves ~0.95 ms/tok!).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_router_topk_fast_f32(
    const global float* restrict probs,
    const global float* restrict scores,
    global int*         restrict topk_ids,
    global float*       restrict topk_weights,
    const int E, const int top_k,
    const float route_scale, const int norm_topk
) {
    const int row  = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const global float* pr = probs  + (size_t)row * (size_t)E;
    const global float* sc = scores + (size_t)row * (size_t)E;

    local float cand_v[8 * 16];
    local int   cand_i[8 * 16];

    if (E <= 512 && top_k <= 16) {
        int i0 = (lid < E) ? lid : E;
        int i1 = (lid + 128 < E) ? (lid + 128) : E;
        int i2 = (lid + 256 < E) ? (lid + 256) : E;
        int i3 = (lid + 384 < E) ? (lid + 384) : E;
        float v0 = (i0 < E) ? sc[i0] : -1e30f;
        float v1 = (i1 < E) ? sc[i1] : -1e30f;
        float v2 = (i2 < E) ? sc[i2] : -1e30f;
        float v3 = (i3 < E) ? sc[i3] : -1e30f;

        // Stage 1: each SG independently extracts its local top_k in descending (score, -idx) order (0 barriers).
        for (int k = 0; k < top_k; ++k) {
            float cm = v0;
            int   ci = i0;
            if (v1 > cm) { cm = v1; ci = i1; }
            if (v2 > cm) { cm = v2; ci = i2; }
            if (v3 > cm) { cm = v3; ci = i3; }

            const float sg_v = sub_group_reduce_max(cm);
            const int   sg_i = sub_group_reduce_min((cm == sg_v) ? ci : E);
            if (lane == 0) {
                cand_v[sg * 16 + k] = sg_v;
                cand_i[sg * 16 + k] = sg_i;
            }
            if (sg_i == i0)      { v0 = -1e30f; i0 = E; }
            else if (sg_i == i1) { v1 = -1e30f; i1 = E; }
            else if (sg_i == i2) { v2 = -1e30f; i2 = E; }
            else if (sg_i == i3) { v3 = -1e30f; i3 = E; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Stage 2: SG 0 performs 8-way sorted merge of the 8 SGs' local top_k lists (0 barriers, 0-ULP tie-break).
        if (sg == 0) {
            int   pos   = 0;
            float cur_v = (lane < 8 && top_k > 0) ? cand_v[lane * 16] : -1e30f;
            int   cur_i = (lane < 8 && top_k > 0) ? cand_i[lane * 16] : E;
            int   my_id = 0;
            for (int k = 0; k < top_k; ++k) {
                const float win_v = sub_group_reduce_max(cur_v);
                const int   win_i = sub_group_reduce_min((cur_v == win_v) ? cur_i : E);
                if (lane == k) my_id = win_i;
                if (lane < 8 && cur_i == win_i && win_i < E) {
                    ++pos;
                    cur_v = (pos < top_k) ? cand_v[lane * 16 + pos] : -1e30f;
                    cur_i = (pos < top_k) ? cand_i[lane * 16 + pos] : E;
                }
            }
            const float my_w = (lane < top_k && my_id < E) ? pr[my_id] : 0.0f;
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                wsum += sub_group_broadcast(my_w, (uint)k);
            }
            if (lane < top_k) {
                const float denom = norm_topk ? (wsum + 1e-20f) : 1.0f;
                topk_ids[(size_t)row * (size_t)top_k + (size_t)lane] = my_id;
                topk_weights[(size_t)row * (size_t)top_k + (size_t)lane] = (my_w / denom) * route_scale;
            }
        }
        return;
    }

    // Generic fallback for E > 512 (sg 0 only, top_k <= 16)
    if (sg != 0) return;
    int   my_id = -1;
    float my_w  = 0.0f;
    float wsum  = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float cm = -1e30f;
        int   ci = E;
        for (int e = lane; e < E; e += 16) {
            int taken = 0;
            for (int p = 0; p < k; ++p) {
                if (sub_group_broadcast(my_id, (uint)p) == e) taken = 1;
            }
            if (taken) continue;
            const float v = sc[e];
            if (v > cm || (v == cm && e < ci)) {
                cm = v;
                ci = e;
            }
        }
        const float win_v = sub_group_reduce_max(cm);
        const int   cand  = (cm == win_v) ? ci : E;
        const int   win_i = sub_group_reduce_min(cand);
        const float pw0   = (lane == 0) ? pr[win_i] : 0.0f;
        const float pw    = sub_group_broadcast(pw0, 0);
        if (lane == k) {
            my_id = win_i;
            my_w  = pw;
        }
        wsum += pw;
    }
    if (lane < top_k) {
        const float denom = norm_topk ? (wsum + 1e-20f) : 1.0f;
        topk_ids[(size_t)row * (size_t)top_k + (size_t)lane] = my_id;
        topk_weights[(size_t)row * (size_t)top_k + (size_t)lane] = (my_w / denom) * route_scale;
    }
}

// ------------------------------------------------------------------------------------------------------------
// 28. Dynamic-Position (*_dynpos) Interleaved RoPE & MLA Attention Kernels for L0 Recorded Graphs.
//     All read `start_pos = pos_buf[0]` from device memory so recorded command lists need zero host arg patching!
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_interleaved_rope_dynpos_bf16(
    global ushort*       restrict x,
    const global float*  restrict inv_freq,
    const global int*    restrict pos_buf,
    const int M, const int n_heads,
    const int head_dim, const int nope_dim, const int rope_dim
) {
    const int half_r = rope_dim >> 1;
    const int gid = (int)get_global_id(0);
    const int total = M * n_heads * half_r;
    if (gid >= total) return;
    const int pair = gid % half_r;
    const int tmp = gid / half_r;
    const int h = tmp % n_heads;
    const int row = tmp / n_heads;
    const float ang = (float)(pos_buf[0] + row) * inv_freq[pair];
    const float c = cos(ang);
    const float s = sin(ang);
    const size_t base = ((size_t)row * (size_t)n_heads + (size_t)h) * (size_t)head_dim + (size_t)nope_dim + (size_t)(pair * 2);
    const float e = bf2f(x[base]);
    const float o = bf2f(x[base + 1]);
    x[base]     = f2bf(e * c - o * s);
    x[base + 1] = f2bf(o * c + e * s);
}

// 28b. Dynamic-position 8-Head Shared-KV Split-KV MLA Attention (exact match with hy41_mla_attn_g8_split_bf16).
//      Grid: (n_heads / 8, n_splits, M), Local: (128, 1, 1).
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_attn_g8_split_dynpos_bf16(
    const global ushort* q_full,
    const global ushort* kv_cache,
    const global int*    idx_table,
    const global int*    idx_lens,
    global float*        split_meta,
    global float*        split_acc,
    const global int*    pos_buf,
    const int M, const int n_heads,
    const int ring_cap, const int window,
    const int use_indices, const int idx_width,
    const int n_splits, const float scale
) {
    const int g_head = (int)get_group_id(0);
    const int split  = (int)get_group_id(1);
    const int row    = (int)get_group_id(2);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int h      = g_head * 8 + sg;
    const int mh     = row * n_heads + h;
    const int pos    = pos_buf[0] + row;

    int n_keys = 0;
    int key_start = 0;
    if (use_indices) {
        n_keys = idx_lens[row];
    } else if (ring_cap > 0) {
        key_start = (pos + 1 > window) ? (pos + 1 - window) : 0;
        n_keys = pos - key_start + 1;
    } else {
        key_start = 0;
        n_keys = pos + 1;
    }

    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int k_beg = split * chunk;
    const int k_end = (k_beg + chunk < n_keys) ? (k_beg + chunk) : n_keys;

    const size_t ms_idx = (size_t)mh * (size_t)n_splits + (size_t)split;
    if (k_beg >= k_end) {
        if (lane == 0) {
            split_meta[ms_idx * 2 + 0] = -1e30f;
            split_meta[ms_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    const global uint* qr = (const global uint*)(q_full + (size_t)mh * (size_t)576);
    const uint8 qb0 = intel_sub_group_block_read8(qr);
    const uint8 qb1 = intel_sub_group_block_read8(qr + 128);
    const uint2 qb2 = intel_sub_group_block_read2(qr + 256);
    uint q_u[18];
    q_u[0]  = qb0.s0; q_u[1]  = qb0.s1; q_u[2]  = qb0.s2; q_u[3]  = qb0.s3;
    q_u[4]  = qb0.s4; q_u[5]  = qb0.s5; q_u[6]  = qb0.s6; q_u[7]  = qb0.s7;
    q_u[8]  = qb1.s0; q_u[9]  = qb1.s1; q_u[10] = qb1.s2; q_u[11] = qb1.s3;
    q_u[12] = qb1.s4; q_u[13] = qb1.s5; q_u[14] = qb1.s6; q_u[15] = qb1.s7;
    q_u[16] = qb2.s0; q_u[17] = qb2.s1;

    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float max_l = -1e30f;
    float sum_e = 0.0f;

    local uint kv_sh[8 * 288];
    local int valid_sh[8];
    const global int* row_idx = use_indices ? (idx_table + (size_t)row * (size_t)idx_width) : 0;

    for (int k0 = k_beg; k0 < k_end; k0 += 8) {
        const int t_cnt = (k_end - k0 < 8) ? (k_end - k0) : 8;
        if (sg < t_cnt) {
            const int k = k0 + sg;
            int slot;
            if (use_indices) {
                slot = row_idx[k];
            } else if (ring_cap > 0) {
                slot = (key_start + k) % ring_cap;
            } else {
                slot = key_start + k;
            }
            if (lane == 0) valid_sh[sg] = (slot >= 0) ? 1 : 0;
            local uint* dst = kv_sh + sg * 288 + lane;
            if (slot >= 0) {
                const global uint* kr = (const global uint*)(kv_cache + (size_t)slot * (size_t)576);
                const uint8 b0 = intel_sub_group_block_read8(kr);
                const uint8 b1 = intel_sub_group_block_read8(kr + 128);
                const uint2 b2 = intel_sub_group_block_read2(kr + 256);
                dst[0  * 16] = b0.s0; dst[1  * 16] = b0.s1; dst[2  * 16] = b0.s2; dst[3  * 16] = b0.s3;
                dst[4  * 16] = b0.s4; dst[5  * 16] = b0.s5; dst[6  * 16] = b0.s6; dst[7  * 16] = b0.s7;
                dst[8  * 16] = b1.s0; dst[9  * 16] = b1.s1; dst[10 * 16] = b1.s2; dst[11 * 16] = b1.s3;
                dst[12 * 16] = b1.s4; dst[13 * 16] = b1.s5; dst[14 * 16] = b1.s6; dst[15 * 16] = b1.s7;
                dst[16 * 16] = b2.s0; dst[17 * 16] = b2.s1;
            } else {
                #pragma unroll
                for (int j = 0; j < 18; ++j) dst[j * 16] = 0u;
            }
        } else if (lane == 0) {
            valid_sh[sg] = 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (t_cnt == 8) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
            #pragma unroll 2
            for (int j = 0; j < 18; ++j) {
                const uint qu = q_u[j];
                const float q0 = as_float(qu << 16);
                const float q1 = as_float(qu & 0xFFFF0000u);
                const int off = j * 16 + lane;
                uint kv;
                kv = kv_sh[0 * 288 + off]; d0 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d0));
                kv = kv_sh[1 * 288 + off]; d1 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d1));
                kv = kv_sh[2 * 288 + off]; d2 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d2));
                kv = kv_sh[3 * 288 + off]; d3 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d3));
                kv = kv_sh[4 * 288 + off]; d4 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d4));
                kv = kv_sh[5 * 288 + off]; d5 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d5));
                kv = kv_sh[6 * 288 + off]; d6 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d6));
                kv = kv_sh[7 * 288 + off]; d7 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d7));
            }
            float sc[8];
            sc[0] = sub_group_reduce_add(d0) * scale;
            sc[1] = sub_group_reduce_add(d1) * scale;
            sc[2] = sub_group_reduce_add(d2) * scale;
            sc[3] = sub_group_reduce_add(d3) * scale;
            sc[4] = sub_group_reduce_add(d4) * scale;
            sc[5] = sub_group_reduce_add(d5) * scale;
            sc[6] = sub_group_reduce_add(d6) * scale;
            sc[7] = sub_group_reduce_add(d7) * scale;

            float tile_max = -1e30f;
            int any_valid = 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (valid_sh[t]) {
                    tile_max = fmax(tile_max, sc[t]);
                    any_valid = 1;
                }
            }
            if (any_valid) {
                const float new_max = fmax(max_l, tile_max);
                const float alpha = (sum_e > 0.0f) ? exp(max_l - new_max) : 0.0f;
                const float w0 = valid_sh[0] ? exp(sc[0] - new_max) : 0.0f;
                const float w1 = valid_sh[1] ? exp(sc[1] - new_max) : 0.0f;
                const float w2 = valid_sh[2] ? exp(sc[2] - new_max) : 0.0f;
                const float w3 = valid_sh[3] ? exp(sc[3] - new_max) : 0.0f;
                const float w4 = valid_sh[4] ? exp(sc[4] - new_max) : 0.0f;
                const float w5 = valid_sh[5] ? exp(sc[5] - new_max) : 0.0f;
                const float w6 = valid_sh[6] ? exp(sc[6] - new_max) : 0.0f;
                const float w7 = valid_sh[7] ? exp(sc[7] - new_max) : 0.0f;
                sum_e = sum_e * alpha + ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7));
                max_l = new_max;
                #pragma unroll 2
                for (int j = 0; j < 16; ++j) {
                    float a0 = acc[2 * j] * alpha;
                    float a1 = acc[2 * j + 1] * alpha;
                    const int off = j * 16 + lane;
                    uint kv;
                    kv = kv_sh[0 * 288 + off]; a0 = fma(w0, as_float(kv << 16), a0); a1 = fma(w0, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[1 * 288 + off]; a0 = fma(w1, as_float(kv << 16), a0); a1 = fma(w1, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[2 * 288 + off]; a0 = fma(w2, as_float(kv << 16), a0); a1 = fma(w2, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[3 * 288 + off]; a0 = fma(w3, as_float(kv << 16), a0); a1 = fma(w3, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[4 * 288 + off]; a0 = fma(w4, as_float(kv << 16), a0); a1 = fma(w4, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[5 * 288 + off]; a0 = fma(w5, as_float(kv << 16), a0); a1 = fma(w5, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[6 * 288 + off]; a0 = fma(w6, as_float(kv << 16), a0); a1 = fma(w6, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[7 * 288 + off]; a0 = fma(w7, as_float(kv << 16), a0); a1 = fma(w7, as_float(kv & 0xFFFF0000u), a1);
                    acc[2 * j]     = a0;
                    acc[2 * j + 1] = a1;
                }
            }
        } else {
            for (int t = 0; t < t_cnt; ++t) {
                if (!valid_sh[t]) continue;
                const local uint* kr_sh = kv_sh + t * 288 + lane;
                float dot = 0.0f;
                #pragma unroll 2
                for (int j = 0; j < 18; ++j) {
                    const uint qu = q_u[j];
                    const uint kv = kr_sh[j * 16];
                    dot = fma(as_float(qu << 16), as_float(kv << 16), dot);
                    dot = fma(as_float(qu & 0xFFFF0000u), as_float(kv & 0xFFFF0000u), dot);
                }
                const float l = sub_group_reduce_add(dot) * scale;
                const float new_max = fmax(max_l, l);
                const float alpha = (sum_e > 0.0f) ? exp(max_l - new_max) : 0.0f;
                const float w = exp(l - new_max);
                sum_e = sum_e * alpha + w;
                max_l = new_max;
                #pragma unroll 2
                for (int j = 0; j < 16; ++j) {
                    const uint kv = kr_sh[j * 16];
                    acc[2 * j]     = fma(w, as_float(kv << 16), acc[2 * j] * alpha);
                    acc[2 * j + 1] = fma(w, as_float(kv & 0xFFFF0000u), acc[2 * j + 1] * alpha);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0) {
        split_meta[ms_idx * 2 + 0] = max_l;
        split_meta[ms_idx * 2 + 1] = sum_e;
    }
    if (sum_e > 0.0f) {
        global float2* dst2 = (global float2*)(split_acc + ms_idx * (size_t)512);
        #pragma unroll 4
        for (int j = 0; j < 16; ++j) {
            dst2[j * 16 + lane] = (float2)(acc[2 * j], acc[2 * j + 1]);
        }
    }
}

// 28c. Dynamic-position Single-Pass 8-Head Shared-KV MLA Attention with Learnable Sink (writes BF16 directly!).
//      Eliminates split_meta/split_acc round-trips AND hy41_mla_attn_g8_reduce_bf16 when kv_len <= 128!
//      Grid: (n_heads / 8, M, 1), Local: (128, 1, 1).
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_attn_g8_single_dynpos_bf16(
    const global ushort* q_full,
    const global ushort* kv_cache,
    const global float*  sinks,
    const global int*    idx_table,
    const global int*    idx_lens,
    global ushort*       out_latent,
    const global int*    pos_buf,
    const int M, const int n_heads,
    const int ring_cap, const int window,
    const int use_indices, const int idx_width,
    const float scale
) {
    const int g_head = (int)get_group_id(0);
    const int row    = (int)get_group_id(1);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int h      = g_head * 8 + sg;
    const int mh     = row * n_heads + h;
    const int pos    = pos_buf[0] + row;

    int n_keys = 0;
    int key_start = 0;
    if (use_indices) {
        n_keys = idx_lens[row];
    } else if (ring_cap > 0) {
        key_start = (pos + 1 > window) ? (pos + 1 - window) : 0;
        n_keys = pos - key_start + 1;
    } else {
        key_start = 0;
        n_keys = pos + 1;
    }

    const global uint* qr = (const global uint*)(q_full + (size_t)mh * (size_t)576);
    const uint8 qb0 = intel_sub_group_block_read8(qr);
    const uint8 qb1 = intel_sub_group_block_read8(qr + 128);
    const uint2 qb2 = intel_sub_group_block_read2(qr + 256);
    uint q_u[18];
    q_u[0]  = qb0.s0; q_u[1]  = qb0.s1; q_u[2]  = qb0.s2; q_u[3]  = qb0.s3;
    q_u[4]  = qb0.s4; q_u[5]  = qb0.s5; q_u[6]  = qb0.s6; q_u[7]  = qb0.s7;
    q_u[8]  = qb1.s0; q_u[9]  = qb1.s1; q_u[10] = qb1.s2; q_u[11] = qb1.s3;
    q_u[12] = qb1.s4; q_u[13] = qb1.s5; q_u[14] = qb1.s6; q_u[15] = qb1.s7;
    q_u[16] = qb2.s0; q_u[17] = qb2.s1;

    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float max_l = sinks[h];
    float sum_e = 1.0f;

    local uint kv_sh[8 * 288];
    local int valid_sh[8];
    const global int* row_idx = use_indices ? (idx_table + (size_t)row * (size_t)idx_width) : 0;

    for (int k0 = 0; k0 < n_keys; k0 += 8) {
        const int t_cnt = (n_keys - k0 < 8) ? (n_keys - k0) : 8;
        if (sg < t_cnt) {
            const int k = k0 + sg;
            int slot;
            if (use_indices) {
                slot = row_idx[k];
            } else if (ring_cap > 0) {
                slot = (key_start + k) % ring_cap;
            } else {
                slot = key_start + k;
            }
            if (lane == 0) valid_sh[sg] = (slot >= 0) ? 1 : 0;
            local uint* dst = kv_sh + sg * 288 + lane;
            if (slot >= 0) {
                const global uint* kr = (const global uint*)(kv_cache + (size_t)slot * (size_t)576);
                const uint8 b0 = intel_sub_group_block_read8(kr);
                const uint8 b1 = intel_sub_group_block_read8(kr + 128);
                const uint2 b2 = intel_sub_group_block_read2(kr + 256);
                dst[0  * 16] = b0.s0; dst[1  * 16] = b0.s1; dst[2  * 16] = b0.s2; dst[3  * 16] = b0.s3;
                dst[4  * 16] = b0.s4; dst[5  * 16] = b0.s5; dst[6  * 16] = b0.s6; dst[7  * 16] = b0.s7;
                dst[8  * 16] = b1.s0; dst[9  * 16] = b1.s1; dst[10 * 16] = b1.s2; dst[11 * 16] = b1.s3;
                dst[12 * 16] = b1.s4; dst[13 * 16] = b1.s5; dst[14 * 16] = b1.s6; dst[15 * 16] = b1.s7;
                dst[16 * 16] = b2.s0; dst[17 * 16] = b2.s1;
            } else {
                #pragma unroll
                for (int j = 0; j < 18; ++j) dst[j * 16] = 0u;
            }
        } else if (lane == 0) {
            valid_sh[sg] = 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (t_cnt == 8) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
            #pragma unroll 2
            for (int j = 0; j < 18; ++j) {
                const uint qu = q_u[j];
                const float q0 = as_float(qu << 16);
                const float q1 = as_float(qu & 0xFFFF0000u);
                const int off = j * 16 + lane;
                uint kv;
                kv = kv_sh[0 * 288 + off]; d0 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d0));
                kv = kv_sh[1 * 288 + off]; d1 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d1));
                kv = kv_sh[2 * 288 + off]; d2 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d2));
                kv = kv_sh[3 * 288 + off]; d3 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d3));
                kv = kv_sh[4 * 288 + off]; d4 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d4));
                kv = kv_sh[5 * 288 + off]; d5 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d5));
                kv = kv_sh[6 * 288 + off]; d6 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d6));
                kv = kv_sh[7 * 288 + off]; d7 = fma(q0, as_float(kv << 16), fma(q1, as_float(kv & 0xFFFF0000u), d7));
            }
            float sc[8];
            sc[0] = sub_group_reduce_add(d0) * scale;
            sc[1] = sub_group_reduce_add(d1) * scale;
            sc[2] = sub_group_reduce_add(d2) * scale;
            sc[3] = sub_group_reduce_add(d3) * scale;
            sc[4] = sub_group_reduce_add(d4) * scale;
            sc[5] = sub_group_reduce_add(d5) * scale;
            sc[6] = sub_group_reduce_add(d6) * scale;
            sc[7] = sub_group_reduce_add(d7) * scale;

            float tile_max = -1e30f;
            int any_valid = 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (valid_sh[t]) {
                    tile_max = fmax(tile_max, sc[t]);
                    any_valid = 1;
                }
            }
            if (any_valid) {
                const float new_max = fmax(max_l, tile_max);
                const float alpha = exp(max_l - new_max);
                const float w0 = valid_sh[0] ? exp(sc[0] - new_max) : 0.0f;
                const float w1 = valid_sh[1] ? exp(sc[1] - new_max) : 0.0f;
                const float w2 = valid_sh[2] ? exp(sc[2] - new_max) : 0.0f;
                const float w3 = valid_sh[3] ? exp(sc[3] - new_max) : 0.0f;
                const float w4 = valid_sh[4] ? exp(sc[4] - new_max) : 0.0f;
                const float w5 = valid_sh[5] ? exp(sc[5] - new_max) : 0.0f;
                const float w6 = valid_sh[6] ? exp(sc[6] - new_max) : 0.0f;
                const float w7 = valid_sh[7] ? exp(sc[7] - new_max) : 0.0f;
                sum_e = sum_e * alpha + ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7));
                max_l = new_max;
                #pragma unroll 2
                for (int j = 0; j < 16; ++j) {
                    float a0 = acc[2 * j] * alpha;
                    float a1 = acc[2 * j + 1] * alpha;
                    const int off = j * 16 + lane;
                    uint kv;
                    kv = kv_sh[0 * 288 + off]; a0 = fma(w0, as_float(kv << 16), a0); a1 = fma(w0, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[1 * 288 + off]; a0 = fma(w1, as_float(kv << 16), a0); a1 = fma(w1, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[2 * 288 + off]; a0 = fma(w2, as_float(kv << 16), a0); a1 = fma(w2, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[3 * 288 + off]; a0 = fma(w3, as_float(kv << 16), a0); a1 = fma(w3, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[4 * 288 + off]; a0 = fma(w4, as_float(kv << 16), a0); a1 = fma(w4, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[5 * 288 + off]; a0 = fma(w5, as_float(kv << 16), a0); a1 = fma(w5, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[6 * 288 + off]; a0 = fma(w6, as_float(kv << 16), a0); a1 = fma(w6, as_float(kv & 0xFFFF0000u), a1);
                    kv = kv_sh[7 * 288 + off]; a0 = fma(w7, as_float(kv << 16), a0); a1 = fma(w7, as_float(kv & 0xFFFF0000u), a1);
                    acc[2 * j]     = a0;
                    acc[2 * j + 1] = a1;
                }
            }
        } else {
            for (int t = 0; t < t_cnt; ++t) {
                if (!valid_sh[t]) continue;
                const local uint* kr_sh = kv_sh + t * 288 + lane;
                float dot = 0.0f;
                #pragma unroll 2
                for (int j = 0; j < 18; ++j) {
                    const uint qu = q_u[j];
                    const uint kv = kr_sh[j * 16];
                    dot = fma(as_float(qu << 16), as_float(kv << 16), dot);
                    dot = fma(as_float(qu & 0xFFFF0000u), as_float(kv & 0xFFFF0000u), dot);
                }
                const float l = sub_group_reduce_add(dot) * scale;
                const float new_max = fmax(max_l, l);
                const float alpha = exp(max_l - new_max);
                const float w = exp(l - new_max);
                sum_e = sum_e * alpha + w;
                max_l = new_max;
                #pragma unroll 2
                for (int j = 0; j < 16; ++j) {
                    const uint kv = kr_sh[j * 16];
                    acc[2 * j]     = fma(w, as_float(kv << 16), acc[2 * j] * alpha);
                    acc[2 * j + 1] = fma(w, as_float(kv & 0xFFFF0000u), acc[2 * j + 1] * alpha);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float inv_s = 1.0f / sum_e;
    global uint* dst_u = (global uint*)(out_latent + (size_t)mh * (size_t)512);
    #pragma unroll 4
    for (int j = 0; j < 16; ++j) {
        const ushort o0 = f2bf(acc[2 * j] * inv_s);
        const ushort o1 = f2bf(acc[2 * j + 1] * inv_s);
        dst_u[j * 16 + lane] = (uint)o0 | ((uint)o1 << 16);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 29. Wave-4 Multi-Row (M <= 16) Weight-Reusing Coalesced W_k^T Q-Absorption + Fused Interleaved RoPE.
//     Reads W_k^T[h, c, 0..nope_dim-1] ONCE across up to 8 rows (cuts W_k^T HBM traffic up to 8x!).
//     Exact same FMA order as hy41_mla_absorb_q_rope_t_bf16 -> 100% bit-exact (ndiff=0)!
//     Grid: (ceil(kv_lora / 32), n_heads, ceil(M / 8)), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((always_inline))
static inline void hy41_mla_absorb_q_rope_t_mr_impl(
    const global ushort* restrict q_b,
    const global ushort* restrict wk_t,
    const global float*  restrict inv_freq,
    global ushort*       restrict q_full,
    const int start_pos, const int M, const int n_heads,
    const int nope_dim, const int rope_dim, const int kv_lora
) {
    const int g0   = (int)get_group_id(0);
    const int h    = (int)get_group_id(1);
    const int m0   = (int)get_group_id(2) * 8;
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (h >= n_heads || m0 >= M) return;

    const int m_cnt = min(8, M - m0);
    const int qk_dim = nope_dim + rope_dim;
    const int kv_dim = kv_lora + rope_dim;

    if (g0 == 0) {
        const int half_r = rope_dim >> 1;
        const int total_pairs = m_cnt * half_r;
        for (int idx = lid; idx < total_pairs; idx += 128) {
            const int rm = idx / half_r;
            const int pair = idx - rm * half_r;
            const int r = m0 + rm;
            const int mh = r * n_heads + h;
            const global ushort* qr = q_b + (size_t)mh * (size_t)qk_dim;
            global ushort* dst = q_full + (size_t)mh * (size_t)kv_dim;
            const int r0 = pair * 2;
            const ushort b0 = qr[nope_dim + r0];
            const ushort b1 = qr[nope_dim + r0 + 1];
            if (inv_freq != 0) {
                const float ang = (float)(start_pos + r) * inv_freq[pair];
                const float c = cos(ang);
                const float s = sin(ang);
                const float e = bf2f(b0);
                const float o = bf2f(b1);
                dst[kv_lora + r0]     = f2bf(e * c - o * s);
                dst[kv_lora + r0 + 1] = f2bf(o * c + e * s);
            } else {
                dst[kv_lora + r0]     = b0;
                dst[kv_lora + r0 + 1] = b1;
            }
        }
    }

    const int c_base = g0 * 32 + sg * 4;
    if (c_base >= kv_lora) return;
    const size_t head_w_base = (size_t)h * (size_t)kv_lora * (size_t)nope_dim;

    const int r0 = m0;
    const int r1 = (m_cnt > 1) ? (m0 + 1) : m0;
    const int r2 = (m_cnt > 2) ? (m0 + 2) : m0;
    const int r3 = (m_cnt > 3) ? (m0 + 3) : m0;
    const int r4 = (m_cnt > 4) ? (m0 + 4) : m0;
    const int r5 = (m_cnt > 5) ? (m0 + 5) : m0;
    const int r6 = (m_cnt > 6) ? (m0 + 6) : m0;
    const int r7 = (m_cnt > 7) ? (m0 + 7) : m0;

    const global ushort* qr0 = q_b + (size_t)(r0 * n_heads + h) * (size_t)qk_dim;
    const global ushort* qr1 = q_b + (size_t)(r1 * n_heads + h) * (size_t)qk_dim;
    const global ushort* qr2 = q_b + (size_t)(r2 * n_heads + h) * (size_t)qk_dim;
    const global ushort* qr3 = q_b + (size_t)(r3 * n_heads + h) * (size_t)qk_dim;
    const global ushort* qr4 = q_b + (size_t)(r4 * n_heads + h) * (size_t)qk_dim;
    const global ushort* qr5 = q_b + (size_t)(r5 * n_heads + h) * (size_t)qk_dim;
    const global ushort* qr6 = q_b + (size_t)(r6 * n_heads + h) * (size_t)qk_dim;
    const global ushort* qr7 = q_b + (size_t)(r7 * n_heads + h) * (size_t)qk_dim;

    if (nope_dim == 192) {
        for (int k = 0; k < 4; ++k) {
            const int c = c_base + k;
            if (c >= kv_lora) break;
            const global ushort* wr = wk_t + head_w_base + (size_t)c * (size_t)192;
            const ushort8 w0 = intel_sub_group_block_read_us8(wr);
            const ushort4 w1 = intel_sub_group_block_read_us4(wr + 128);
            const float wf0 = bf2f(w0.s0), wf1 = bf2f(w0.s1), wf2 = bf2f(w0.s2), wf3 = bf2f(w0.s3);
            const float wf4 = bf2f(w0.s4), wf5 = bf2f(w0.s5), wf6 = bf2f(w0.s6), wf7 = bf2f(w0.s7);
            const float wf8 = bf2f(w1.s0), wf9 = bf2f(w1.s1), wf10 = bf2f(w1.s2), wf11 = bf2f(w1.s3);

            #define HY41_AQ_ROW(qptr, rr) do { \
                const ushort8 qv0 = intel_sub_group_block_read_us8(qptr); \
                const ushort4 qv1 = intel_sub_group_block_read_us4((qptr) + 128); \
                float acc = 0.0f; \
                acc = fma(bf2f(qv0.s0), wf0,  acc); acc = fma(bf2f(qv0.s1), wf1,  acc); \
                acc = fma(bf2f(qv0.s2), wf2,  acc); acc = fma(bf2f(qv0.s3), wf3,  acc); \
                acc = fma(bf2f(qv0.s4), wf4,  acc); acc = fma(bf2f(qv0.s5), wf5,  acc); \
                acc = fma(bf2f(qv0.s6), wf6,  acc); acc = fma(bf2f(qv0.s7), wf7,  acc); \
                acc = fma(bf2f(qv1.s0), wf8,  acc); acc = fma(bf2f(qv1.s1), wf9,  acc); \
                acc = fma(bf2f(qv1.s2), wf10, acc); acc = fma(bf2f(qv1.s3), wf11, acc); \
                acc = sub_group_reduce_add(acc); \
                if (lane == 0) q_full[(size_t)((rr) * n_heads + h) * (size_t)kv_dim + (size_t)c] = f2bf(acc); \
            } while (0)

            HY41_AQ_ROW(qr0, r0);
            if (m_cnt > 1) { HY41_AQ_ROW(qr1, r1); }
            if (m_cnt > 2) { HY41_AQ_ROW(qr2, r2); }
            if (m_cnt > 3) { HY41_AQ_ROW(qr3, r3); }
            if (m_cnt > 4) { HY41_AQ_ROW(qr4, r4); }
            if (m_cnt > 5) { HY41_AQ_ROW(qr5, r5); }
            if (m_cnt > 6) { HY41_AQ_ROW(qr6, r6); }
            if (m_cnt > 7) { HY41_AQ_ROW(qr7, r7); }
            #undef HY41_AQ_ROW
        }
        return;
    }

    for (int k = 0; k < 4; ++k) {
        const int c = c_base + k;
        if (c >= kv_lora) break;
        const global ushort* wr = wk_t + head_w_base + (size_t)c * (size_t)nope_dim;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int d = lane; d < nope_dim; d += SG) {
            const float wf = bf2f(wr[d]);
            a0 = fma(bf2f(qr0[d]), wf, a0);
            if (m_cnt > 1) a1 = fma(bf2f(qr1[d]), wf, a1);
            if (m_cnt > 2) a2 = fma(bf2f(qr2[d]), wf, a2);
            if (m_cnt > 3) a3 = fma(bf2f(qr3[d]), wf, a3);
            if (m_cnt > 4) a4 = fma(bf2f(qr4[d]), wf, a4);
            if (m_cnt > 5) a5 = fma(bf2f(qr5[d]), wf, a5);
            if (m_cnt > 6) a6 = fma(bf2f(qr6[d]), wf, a6);
            if (m_cnt > 7) a7 = fma(bf2f(qr7[d]), wf, a7);
        }
        #define HY41_AQ_STORE(av, rr) do { \
            av = sub_group_reduce_add(av); \
            if (lane == 0) q_full[(size_t)((rr) * n_heads + h) * (size_t)kv_dim + (size_t)c] = f2bf(av); \
        } while (0)
        HY41_AQ_STORE(a0, r0);
        if (m_cnt > 1) { HY41_AQ_STORE(a1, r1); }
        if (m_cnt > 2) { HY41_AQ_STORE(a2, r2); }
        if (m_cnt > 3) { HY41_AQ_STORE(a3, r3); }
        if (m_cnt > 4) { HY41_AQ_STORE(a4, r4); }
        if (m_cnt > 5) { HY41_AQ_STORE(a5, r5); }
        if (m_cnt > 6) { HY41_AQ_STORE(a6, r6); }
        if (m_cnt > 7) { HY41_AQ_STORE(a7, r7); }
        #undef HY41_AQ_STORE
    }
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_absorb_q_rope_t_mr_bf16(
    const global ushort* restrict q_b,
    const global ushort* restrict wk_t,
    const global float*  restrict inv_freq,
    global ushort*       restrict q_full,
    const int start_pos, const int M, const int n_heads,
    const int nope_dim, const int rope_dim, const int kv_lora
) {
    hy41_mla_absorb_q_rope_t_mr_impl(q_b, wk_t, inv_freq, q_full, start_pos, M, n_heads, nope_dim, rope_dim, kv_lora);
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_absorb_q_rope_t_mr_dynpos_bf16(
    const global ushort* restrict q_b,
    const global ushort* restrict wk_t,
    const global float*  restrict inv_freq,
    global ushort*       restrict q_full,
    const global int*    restrict pos_buf,
    const int M, const int n_heads,
    const int nope_dim, const int rope_dim, const int kv_lora
) {
    hy41_mla_absorb_q_rope_t_mr_impl(q_b, wk_t, inv_freq, q_full, pos_buf[0], M, n_heads, nope_dim, rope_dim, kv_lora);
}

// ------------------------------------------------------------------------------------------------------------
// 30. Wave-4 1-Head-per-WG 8-SG Parallel-KV Single-Pass MLA Attention with Learnable Sink (dynpos).
//     Launches n_heads * M WGs (32 WGs SWA / 16 WGs DSA on TP=2 vs only 4 / 2 WGs in g8_single -> 8x occupancy!).
//     Zero barriers inside the KV loop; single 2-pass 8 KiB SLM reduction across the 8 SGs at the end.
//     Grid: (n_heads, M, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_mla_attn_h1_single_dynpos_bf16(
    const global ushort* q_full,
    const global ushort* kv_cache,
    const global float*  sinks,
    const global int*    idx_table,
    const global int*    idx_lens,
    global ushort*       out_latent,
    const global int*    pos_buf,
    const int M, const int n_heads,
    const int ring_cap, const int window,
    const int use_indices, const int idx_width,
    const float scale
) {
    const int h    = (int)get_group_id(0);
    const int row  = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (h >= n_heads || row >= M) return;

    const int mh  = row * n_heads + h;
    const int pos = pos_buf[0] + row;

    int n_keys = 0;
    int key_start = 0;
    if (use_indices) {
        n_keys = idx_lens[row];
    } else if (ring_cap > 0) {
        key_start = (pos + 1 > window) ? (pos + 1 - window) : 0;
        n_keys = pos - key_start + 1;
    } else {
        key_start = 0;
        n_keys = pos + 1;
    }

    const global uint* qr = (const global uint*)(q_full + (size_t)mh * (size_t)576);
    const uint8 qb0 = intel_sub_group_block_read8(qr);
    const uint8 qb1 = intel_sub_group_block_read8(qr + 128);
    const uint2 qb2 = intel_sub_group_block_read2(qr + 256);
    uint q_u[18];
    q_u[0]  = qb0.s0; q_u[1]  = qb0.s1; q_u[2]  = qb0.s2; q_u[3]  = qb0.s3;
    q_u[4]  = qb0.s4; q_u[5]  = qb0.s5; q_u[6]  = qb0.s6; q_u[7]  = qb0.s7;
    q_u[8]  = qb1.s0; q_u[9]  = qb1.s1; q_u[10] = qb1.s2; q_u[11] = qb1.s3;
    q_u[12] = qb1.s4; q_u[13] = qb1.s5; q_u[14] = qb1.s6; q_u[15] = qb1.s7;
    q_u[16] = qb2.s0; q_u[17] = qb2.s1;

    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float max_l = -1e30f;
    float sum_e = 0.0f;

    const global int* row_idx = use_indices ? (idx_table + (size_t)row * (size_t)idx_width) : 0;

    for (int k = sg; k < n_keys; k += 8) {
        int slot;
        if (use_indices) {
            slot = row_idx[k];
        } else if (ring_cap > 0) {
            slot = (key_start + k) % ring_cap;
        } else {
            slot = key_start + k;
        }
        if (slot < 0) continue;

        const global uint* kr = (const global uint*)(kv_cache + (size_t)slot * (size_t)576);
        const uint8 b0 = intel_sub_group_block_read8(kr);
        const uint8 b1 = intel_sub_group_block_read8(kr + 128);
        const uint2 b2 = intel_sub_group_block_read2(kr + 256);

        float dot = 0.0f;
        #define HY41_H1_DOT(qu, kv) do { \
            dot = fma(as_float((qu) << 16), as_float((kv) << 16), dot); \
            dot = fma(as_float((qu) & 0xFFFF0000u), as_float((kv) & 0xFFFF0000u), dot); \
        } while (0)
        HY41_H1_DOT(q_u[0],  b0.s0); HY41_H1_DOT(q_u[1],  b0.s1);
        HY41_H1_DOT(q_u[2],  b0.s2); HY41_H1_DOT(q_u[3],  b0.s3);
        HY41_H1_DOT(q_u[4],  b0.s4); HY41_H1_DOT(q_u[5],  b0.s5);
        HY41_H1_DOT(q_u[6],  b0.s6); HY41_H1_DOT(q_u[7],  b0.s7);
        HY41_H1_DOT(q_u[8],  b1.s0); HY41_H1_DOT(q_u[9],  b1.s1);
        HY41_H1_DOT(q_u[10], b1.s2); HY41_H1_DOT(q_u[11], b1.s3);
        HY41_H1_DOT(q_u[12], b1.s4); HY41_H1_DOT(q_u[13], b1.s5);
        HY41_H1_DOT(q_u[14], b1.s6); HY41_H1_DOT(q_u[15], b1.s7);
        HY41_H1_DOT(q_u[16], b2.s0); HY41_H1_DOT(q_u[17], b2.s1);
        #undef HY41_H1_DOT

        const float l = sub_group_reduce_add(dot) * scale;
        const float new_max = (sum_e > 0.0f) ? fmax(max_l, l) : l;
        const float alpha = (sum_e > 0.0f) ? exp(max_l - new_max) : 0.0f;
        const float w = exp(l - new_max);
        sum_e = sum_e * alpha + w;
        max_l = new_max;

        #define HY41_H1_ACC(idx, kv) do { \
            acc[2 * (idx)]     = fma(w, as_float((kv) << 16),          acc[2 * (idx)]     * alpha); \
            acc[2 * (idx) + 1] = fma(w, as_float((kv) & 0xFFFF0000u),  acc[2 * (idx) + 1] * alpha); \
        } while (0)
        HY41_H1_ACC(0,  b0.s0); HY41_H1_ACC(1,  b0.s1); HY41_H1_ACC(2,  b0.s2); HY41_H1_ACC(3,  b0.s3);
        HY41_H1_ACC(4,  b0.s4); HY41_H1_ACC(5,  b0.s5); HY41_H1_ACC(6,  b0.s6); HY41_H1_ACC(7,  b0.s7);
        HY41_H1_ACC(8,  b1.s0); HY41_H1_ACC(9,  b1.s1); HY41_H1_ACC(10, b1.s2); HY41_H1_ACC(11, b1.s3);
        HY41_H1_ACC(12, b1.s4); HY41_H1_ACC(13, b1.s5); HY41_H1_ACC(14, b1.s6); HY41_H1_ACC(15, b1.s7);
        #undef HY41_H1_ACC
    }

    local float s_max[8];
    local float s_sum[8];
    local float s_acc[8 * 256];
    if (lane == 0) {
        s_max[sg] = max_l;
        s_sum[sg] = sum_e;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float sink_v = sinks[h];
    float g_max = sink_v;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s_sum[s] > 0.0f) g_max = fmax(g_max, s_max[s]);
    }
    float g_sum = exp(sink_v - g_max);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s_sum[s] > 0.0f) g_sum += s_sum[s] * exp(s_max[s] - g_max);
    }
    const float my_scale = (sum_e > 0.0f) ? (exp(max_l - g_max) / g_sum) : 0.0f;

    global uint* dst_u = (global uint*)(out_latent + (size_t)mh * (size_t)512);
    for (int p = 0; p < 2; ++p) {
        const int j_base = p * 8;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = j_base + u;
            s_acc[(sg * 8 + u) * 32 + lane]      = acc[2 * j]     * my_scale;
            s_acc[(sg * 8 + u) * 32 + 16 + lane] = acc[2 * j + 1] * my_scale;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float v0 = 0.0f, v1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            v0 += s_acc[(s * 8 + sg) * 32 + lane];
            v1 += s_acc[(s * 8 + sg) * 32 + 16 + lane];
        }
        dst_u[(j_base + sg) * 16 + lane] = (uint)f2bf(v0) | ((uint)f2bf(v1) << 16);
        if (p == 0) barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#ifndef HY41_DECODE128_ONLY
// Helper: unpack 2 consecutive uint32 words (16 x 4-bit symmetric offset-8) -> 16 BF16 packed as int8 for Xe2 XMX DPAS k16
inline int8 hy41_unpack16_i4_to_bf16_b(uint w0, uint w1) {
    uint p[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ushort b0 = f2bf((float)((int)((w0 >> (i * 8)) & 0xFu) - 8));
        ushort b1 = f2bf((float)((int)((w0 >> (i * 8 + 4)) & 0xFu) - 8));
        p[i] = (uint)b0 | ((uint)b1 << 16);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ushort b0 = f2bf((float)((int)((w1 >> (i * 8)) & 0xFu) - 8));
        ushort b1 = f2bf((float)((int)((w1 >> (i * 8 + 4)) & 0xFu) - 8));
        p[4 + i] = (uint)b0 | ((uint)b1 << 16);
    }
    return as_int8((uint8)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]));
}

// ------------------------------------------------------------------------------------------------------------
// 23. Batched XMX DPAS INT4 g128 LatentMoE gate_up_proj + fused clamped SwiGLU (prefill, 256-GRF).
//     Grid: (ceil(inter / 16), ceil(M_tok / 8), 1), Local: (16, 1, 1) (1 SG per 8x16 tile, 0 B SLM, 0 B spill).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_int4_g128_xmx_gate_up_swiglu_bf16(const global ushort* x_latent,
                                                   const global int* tok_ids,
                                                   const global uint* gate_up_packed,
                                                   const global ushort* gate_up_scale,
                                                   global ushort* h_out,
                                                   const int M_tok, const int inter, const int K,
                                                   const float swiglu_limit) {
    const int n0 = (int)get_group_id(0) * 16;
    const int r0 = (int)get_group_id(1) * 8;
    const int lane = (int)get_sub_group_local_id();
    const int col = n0 + lane;
    if (r0 >= M_tok || n0 >= inter) return;
    const int wcol = min(col, inter - 1);

    int rows[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        rows[r] = (r0 + r < M_tok) ? tok_ids[r0 + r] : -1;
    }

    const int k_words = K >> 3;
    const int k_groups = K >> 7;
    const global uint* gp = gate_up_packed + (size_t)wcol * (size_t)k_words;
    const global uint* up = gate_up_packed + (size_t)(wcol + inter) * (size_t)k_words;
    const global ushort* gs = gate_up_scale + (size_t)wcol * (size_t)k_groups;
    const global ushort* us = gate_up_scale + (size_t)(wcol + inter) * (size_t)k_groups;

    float8 g_acc = (float8)(0.0f);
    float8 u_acc = (float8)(0.0f);

    for (int g = 0; g < k_groups; ++g) {
        float8 g_blk = (float8)(0.0f);
        float8 u_blk = (float8)(0.0f);
        const int wbase = g << 4;
        const int kbase = g << 7;
        for (int s = 0; s < 8; ++s) {
            const int k = kbase + (s << 4) + lane;
            short8 a;
            a.s0 = (rows[0] >= 0) ? (short)x_latent[(size_t)rows[0] * (size_t)K + (size_t)k] : (short)0;
            a.s1 = (rows[1] >= 0) ? (short)x_latent[(size_t)rows[1] * (size_t)K + (size_t)k] : (short)0;
            a.s2 = (rows[2] >= 0) ? (short)x_latent[(size_t)rows[2] * (size_t)K + (size_t)k] : (short)0;
            a.s3 = (rows[3] >= 0) ? (short)x_latent[(size_t)rows[3] * (size_t)K + (size_t)k] : (short)0;
            a.s4 = (rows[4] >= 0) ? (short)x_latent[(size_t)rows[4] * (size_t)K + (size_t)k] : (short)0;
            a.s5 = (rows[5] >= 0) ? (short)x_latent[(size_t)rows[5] * (size_t)K + (size_t)k] : (short)0;
            a.s6 = (rows[6] >= 0) ? (short)x_latent[(size_t)rows[6] * (size_t)K + (size_t)k] : (short)0;
            a.s7 = (rows[7] >= 0) ? (short)x_latent[(size_t)rows[7] * (size_t)K + (size_t)k] : (short)0;

            int8 bg = hy41_unpack16_i4_to_bf16_b(gp[wbase + s * 2], gp[wbase + s * 2 + 1]);
            int8 bu = hy41_unpack16_i4_to_bf16_b(up[wbase + s * 2], up[wbase + s * 2 + 1]);
            g_blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a, bg, g_blk);
            u_blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a, bu, u_blk);
        }
        g_acc = fma(g_blk, (float8)(bf2f(gs[g])), g_acc);
        u_acc = fma(u_blk, (float8)(bf2f(us[g])), u_acc);
    }

    if (col < inter) {
        float ga[8] = {g_acc.s0, g_acc.s1, g_acc.s2, g_acc.s3, g_acc.s4, g_acc.s5, g_acc.s6, g_acc.s7};
        float ua[8] = {u_acc.s0, u_acc.s1, u_acc.s2, u_acc.s3, u_acc.s4, u_acc.s5, u_acc.s6, u_acc.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r0 + r < M_tok) {
                float gv = (swiglu_limit > 0.0f) ? fmin(ga[r], swiglu_limit) : ga[r];
                float uv = (swiglu_limit > 0.0f) ? clamp(ua[r], -swiglu_limit, swiglu_limit) : ua[r];
                h_out[(size_t)(r0 + r) * (size_t)inter + (size_t)col] = f2bf(silu_f(gv) * uv);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 24. Batched XMX DPAS INT4 g128 LatentMoE down_proj + weighted scatter-add into FP32 latent accumulator.
//     Grid: (ceil(latent / 16), ceil(M_tok / 8), 1), Local: (16, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_int4_g128_xmx_down_scatter_f32(const global ushort* h_in,
                                                const global int* tok_ids,
                                                const global float* tok_weights,
                                                const global uint* down_packed,
                                                const global ushort* down_scale,
                                                global float* acc_out,
                                                const int M_tok, const int latent, const int inter) {
    const int n0 = (int)get_group_id(0) * 16;
    const int r0 = (int)get_group_id(1) * 8;
    const int lane = (int)get_sub_group_local_id();
    const int col = n0 + lane;
    if (r0 >= M_tok || n0 >= latent) return;
    const int wcol = min(col, latent - 1);

    const int k_words = inter >> 3;
    const int k_groups = inter >> 7;
    const global uint* dp = down_packed + (size_t)wcol * (size_t)k_words;
    const global ushort* ds = down_scale + (size_t)wcol * (size_t)k_groups;

    float8 acc = (float8)(0.0f);
    for (int g = 0; g < k_groups; ++g) {
        float8 blk = (float8)(0.0f);
        const int wbase = g << 4;
        const int kbase = g << 7;
        for (int s = 0; s < 8; ++s) {
            const int k = kbase + (s << 4) + lane;
            short8 a;
            a.s0 = (r0 + 0 < M_tok) ? (short)h_in[(size_t)(r0 + 0) * (size_t)inter + (size_t)k] : (short)0;
            a.s1 = (r0 + 1 < M_tok) ? (short)h_in[(size_t)(r0 + 1) * (size_t)inter + (size_t)k] : (short)0;
            a.s2 = (r0 + 2 < M_tok) ? (short)h_in[(size_t)(r0 + 2) * (size_t)inter + (size_t)k] : (short)0;
            a.s3 = (r0 + 3 < M_tok) ? (short)h_in[(size_t)(r0 + 3) * (size_t)inter + (size_t)k] : (short)0;
            a.s4 = (r0 + 4 < M_tok) ? (short)h_in[(size_t)(r0 + 4) * (size_t)inter + (size_t)k] : (short)0;
            a.s5 = (r0 + 5 < M_tok) ? (short)h_in[(size_t)(r0 + 5) * (size_t)inter + (size_t)k] : (short)0;
            a.s6 = (r0 + 6 < M_tok) ? (short)h_in[(size_t)(r0 + 6) * (size_t)inter + (size_t)k] : (short)0;
            a.s7 = (r0 + 7 < M_tok) ? (short)h_in[(size_t)(r0 + 7) * (size_t)inter + (size_t)k] : (short)0;

            int8 bd = hy41_unpack16_i4_to_bf16_b(dp[wbase + s * 2], dp[wbase + s * 2 + 1]);
            blk = intel_sub_group_bf16_bf16_matrix_mad_k16(a, bd, blk);
        }
        acc = fma(blk, (float8)(bf2f(ds[g])), acc);
    }

    if (col < latent) {
        float aa[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r0 + r < M_tok) {
                const int tid = tok_ids[r0 + r];
                acc_out[(size_t)tid * (size_t)latent + (size_t)col] += aa[r] * tok_weights[r0 + r];
            }
        }
    }
}

inline float8 hy41_unpack_bf16_8(uint4 pk) {
    const ushort8 u = as_ushort8(pk);
    return (float8)(
        bf2f(u.s0), bf2f(u.s1), bf2f(u.s2), bf2f(u.s3),
        bf2f(u.s4), bf2f(u.s5), bf2f(u.s6), bf2f(u.s7)
    );
}

inline uint4 hy41_pack_bf16_8(float8 r) {
    return as_uint4((ushort8)(
        f2bf(r.s0), f2bf(r.s1), f2bf(r.s2), f2bf(r.s3),
        f2bf(r.s4), f2bf(r.s5), f2bf(r.s6), f2bf(r.s7)
    ));
}

inline uint hy41_quant4_pack_i8(float a, float b, float c, float d, float inv_sc) {
    const int q0 = clamp((int)rint(a * inv_sc), -127, 127);
    const int q1 = clamp((int)rint(b * inv_sc), -127, 127);
    const int q2 = clamp((int)rint(c * inv_sc), -127, 127);
    const int q3 = clamp((int)rint(d * inv_sc), -127, 127);
    return ((uint)(uchar)(char)q0)       | (((uint)(uchar)(char)q1) << 8) |
           (((uint)(uchar)(char)q2) << 16) | (((uint)(uchar)(char)q3) << 24);
}

// ------------------------------------------------------------------------------------------------------------
// 25. TP Prefill Per-128-Group FP16-Scale INT8 Symmetric Pack (H % 128 == 0, 64B-aligned row stride).
//     Matches xe2::core::tp_int8_g128_fp16_row_stride(H): [H int8][n_grp half scales][pad to 64B].
//     Grid: (total_M, 1, 1), Local: (256, 1, 1) (16 SGs x 16 lanes, 128 elems/SG, 0 B spill).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_tp_ar_pack_i8_g128_p2p(
    const global ushort* restrict src,
    global uchar*        restrict dst,
    const int total_M, const int H
) {
    const int m = (int)get_group_id(0);
    if (m >= total_M) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int tid   = (int)get_local_id(0);
    const int n_grp = H >> 7;
    const long row_stride = ((long)H + (long)n_grp * 2L + 63L) & ~63L;
    global uchar* row_base = dst + (long)m * row_stride;
    const global uint4* srow_v = (const global uint4*)(src + (long)m * (long)H);
    global uint2*       qrow_v = (global uint2*)row_base;
    global half*        sc_row = (global half*)(row_base + H);
    local ushort slm_sc[64];

    for (int g = sg; g < n_grp; g += 16) {
        const int idx = (g << 4) + lane;
        const float8 a = hy41_unpack_bf16_8(srow_v[idx]);
        const float lm = fmax(fmax(fmax(fabs(a.s0), fabs(a.s1)), fmax(fabs(a.s2), fabs(a.s3))),
                              fmax(fmax(fabs(a.s4), fabs(a.s5)), fmax(fabs(a.s6), fabs(a.s7))));
        const float gmax = sub_group_reduce_max(lm);
        const half  sc_h = (half)((gmax > 0.0f) ? fmin(gmax * (1.0f / 127.0f), 65504.0f) : 0.0f);
        const float sc_f = (float)sc_h;
        const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const uint p0 = hy41_quant4_pack_i8(a.s0, a.s1, a.s2, a.s3, inv_sc);
        const uint p1 = hy41_quant4_pack_i8(a.s4, a.s5, a.s6, a.s7, inv_sc);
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

// ------------------------------------------------------------------------------------------------------------
// 26. TP Prefill Per-128-Group FP16-Scale INT8 Dequant + In-Place BF16 Add (zero barriers, 0 B spill).
//     Grid: (total_M, 1, 1), Local: (256, 1, 1). Supports N=2..8 by invoking once per peer recv slot.
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_tp_ar_unpack_add_i8_g128(
    global ushort*      restrict buf,
    const global uchar* restrict my_slot,
    const int total_M, const int H
) {
    const int m = (int)get_group_id(0);
    if (m >= total_M) return;
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int n_grp = H >> 7;
    const long row_stride = ((long)H + (long)n_grp * 2L + 63L) & ~63L;
    const global uchar* row_base = my_slot + (long)m * row_stride;
    const global half*  sc_row = (const global half*)(row_base + H);
    global uint4*       arow_v = (global uint4*)(buf + (long)m * (long)H);
    const global uint2* qrow_v = (const global uint2*)row_base;

    for (int g = sg; g < n_grp; g += 16) {
        const int idx = (g << 4) + lane;
        const float sc = (float)sc_row[g];
        const char8 q  = as_char8(qrow_v[idx]);
        const float8 a = hy41_unpack_bf16_8(arow_v[idx]);
        const float8 o = fma(convert_float8(q), (float8)(sc), a);
        arow_v[idx] = hy41_pack_bf16_8(o);
    }
}
#endif  // HY41_DECODE128_ONLY
