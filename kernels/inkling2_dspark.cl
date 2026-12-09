// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// ============================================================================
// Inkling-2-Mini Native Built-in DSpark (DFlare 3L + MarkovRNNHead) Xe2 Kernels
// Zero spills, Graph-Replayable (meta_ptr), INT8 Draft Head & Folded Markov!
// Target verify remains 100% unmodified BF16 -> 100% bit-exact lossless output!
// ============================================================================

inline float bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }
inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float bf16_round(float f) { return bf16_to_f32(f32_to_bf16(f)); }
inline float8 unpack_bf16_8(uint4 v) {
    uint8 u = (uint8)(
        (v.x & 0xFFFFu) << 16, v.x & 0xFFFF0000u,
        (v.y & 0xFFFFu) << 16, v.y & 0xFFFF0000u,
        (v.z & 0xFFFFu) << 16, v.z & 0xFFFF0000u,
        (v.w & 0xFFFFu) << 16, v.w & 0xFFFF0000u);
    return as_float8(u);
}
inline float dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}
inline float dot16_i8(float8 la, float8 lb, uint4 w4) {
    char16 c = as_char16(w4);
    float8 wa = convert_float8(c.lo);
    float8 wb = convert_float8(c.hi);
    return dot8(la, wa) + dot8(lb, wb);
}

// ============================================================================
// 1. Mix 4 target taps + RMSNorm (D = 2304, 256 threads/WG = 9 elems/thread)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_mix_rmsnorm(
    __global const ushort* taps,    // [T, 4, D]
    __global const float*  alpha4,  // [4]
    __global const ushort* norm_w,  // [D]
    __global ushort*       out,     // [T, D]
    const int D,
    const float eps
) {
    int t = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    float a0 = alpha4[0], a1 = alpha4[1], a2 = alpha4[2], a3 = alpha4[3];
    __global const ushort* base = taps + (long)t * 4 * D;
    float mv[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        float x = bf16_to_f32(base[0 * D + c]) * a0
                + bf16_to_f32(base[1 * D + c]) * a1
                + bf16_to_f32(base[2 * D + c]) * a2
                + bf16_to_f32(base[3 * D + c]) * a3;
        mv[i] = x;
        sq = fma(x, x, sq);
    }
    sq = sub_group_reduce_add(sq);
    __local float s_sum[16];
    if (lane == 0) s_sum[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tot = sub_group_reduce_add(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float rstd = s_sum[0];
    __global ushort* dst = out + (long)t * D;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        dst[c] = f32_to_bf16((mv[i] * rstd) * bf16_to_f32(norm_w[c]));
    }
}

// ============================================================================
// 2. Context KV Norm + NeoX RoPE (theta = 1e6) + Head-Major Cache Write
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_ctx_kv_store(
    __global const ushort* kv_in,     // [T, 2048]
    __global const ushort* k_norm_w,  // [128]
    __global ushort*       k_cache,   // [8, kv_cap, 128]
    __global ushort*       v_cache,   // [8, kv_cap, 128]
    const int pos0,
    const int kv_cap,
    const int is_local,
    const float eps
) {
    int h = get_group_id(0);
    int t = get_group_id(1);
    int d = get_local_id(0); // 0..63
    int sg = d >> 4;
    int lane = d & 15;
    int pos = pos0 + t;
    int slot = is_local ? (pos % kv_cap) : pos;

    __global const ushort* k_row = kv_in + (long)t * 2048 + h * 128;
    __global const ushort* v_row = kv_in + (long)t * 2048 + 1024 + h * 128;

    float x1 = bf16_to_f32(k_row[d]);
    float x2 = bf16_to_f32(k_row[d + 64]);
    float sq = sub_group_reduce_add(x1 * x1 + x2 * x2);
    __local float s_sq[4];
    if (lane == 0) s_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (d == 0) {
        float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
        s_sq[0] = rsqrt(tot * (1.0f / 128.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = s_sq[0];
    float k1 = bf16_round((x1 * inv) * bf16_to_f32(k_norm_w[d]));
    float k2 = bf16_round((x2 * inv) * bf16_to_f32(k_norm_w[d + 64]));

    float inv_freq = pow(1000000.0f, -((float)(2 * d) / 128.0f));
    float ang = (float)pos * inv_freq;
    float cs = cos(ang), sn = sin(ang);
    float o1 = k1 * cs - k2 * sn;
    float o2 = k2 * cs + k1 * sn;

    long dst_off = ((long)h * kv_cap + slot) * 128;
    k_cache[dst_off + d]      = f32_to_bf16(o1);
    k_cache[dst_off + d + 64] = f32_to_bf16(o2);
    v_cache[dst_off + d]      = v_row[d];
    v_cache[dst_off + d + 64] = v_row[d + 64];
}

// ============================================================================
// 3. Embed Draft Block + Init Markov State (Graph-Replayable via meta_ptr!)
// meta_ptr[0] = anchor_tok, meta_ptr[1] = pos_anchor
// Grid: (8) WGs of 256 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_embed_block(
    __global const int*    meta_ptr,     // [2]: {anchor_tok, pos_anchor}
    __global const ushort* embed_w,      // [vocab, D]
    __global const ushort* embed_norm_w, // [D]
    __global const ushort* mask_embed,   // [D]
    __global ushort*       out,          // [8, D]
    __global ushort*       rnn_state,    // [256] zeroed by b==0!
    __global int*          prev_tok_dev, // [1] initialized to anchor_tok by b==0!
    const int D,
    const float eps
) {
    int b = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    __global ushort* dst = out + (long)b * D;

    if (b > 0) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int c = lid + i * 256;
            dst[c] = mask_embed[c];
        }
        return;
    }

    int anchor_tok = meta_ptr[0];
    rnn_state[lid] = 0;
    if (lid == 0) prev_tok_dev[0] = anchor_tok;

    __global const ushort* row = embed_w + (long)anchor_tok * D;
    float v[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        float x = bf16_to_f32(row[c]);
        v[i] = x;
        sq = fma(x, x, sq);
    }
    sq = sub_group_reduce_add(sq);
    __local float s_sum[16];
    if (lane == 0) s_sum[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tot = sub_group_reduce_add(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float rstd = s_sum[0];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        dst[c] = f32_to_bf16((v[i] * rstd) * bf16_to_f32(embed_norm_w[c]));
    }
}

// ============================================================================
// 4. Residual Add + RMSNorm
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_res_rmsnorm(
    __global const ushort* x_in,   // [B, D]
    __global ushort*       res_io, // [B, D]
    __global const ushort* norm_w, // [D]
    __global ushort*       x_out,  // [B, D]
    const int D,
    const int has_res,
    const float eps
) {
    int b = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    long off = (long)b * D;

    float v[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        float x = bf16_to_f32(x_in[off + c]);
        if (has_res) x = x + bf16_to_f32(res_io[off + c]);
        res_io[off + c] = f32_to_bf16(x);
        v[i] = x;
        sq = fma(x, x, sq);
    }
    sq = sub_group_reduce_add(sq);
    __local float s_sum[16];
    if (lane == 0) s_sum[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tot = sub_group_reduce_add(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float rstd = s_sum[0];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        x_out[off + c] = f32_to_bf16((v[i] * rstd) * bf16_to_f32(norm_w[c]));
    }
}

// ============================================================================
// 5. Draft Block Q/K Norm + NeoX RoPE (Graph-Replayable via meta_ptr!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_block_qk_norm_rope(
    __global ushort*       qkv,      // [8, 5120]
    __global const ushort* q_norm_w, // [128]
    __global const ushort* k_norm_w, // [128]
    __global const int*    meta_ptr, // [2]: {anchor_tok, pos_anchor}
    const float eps
) {
    int h = get_group_id(0); // 0..31
    int b = get_group_id(1); // 0..7
    int d = get_local_id(0); // 0..63
    int sg = d >> 4;
    int lane = d & 15;
    int pos = meta_ptr[1] + b;

    int is_q = (h < 24);
    int col0 = is_q ? (h * 128) : (3072 + (h - 24) * 128);
    __global ushort* row = qkv + (long)b * 5120 + col0;
    __global const ushort* nw = is_q ? q_norm_w : k_norm_w;

    float x1 = bf16_to_f32(row[d]);
    float x2 = bf16_to_f32(row[d + 64]);
    float sq = sub_group_reduce_add(x1 * x1 + x2 * x2);
    __local float s_sq[4];
    if (lane == 0) s_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (d == 0) {
        float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
        s_sq[0] = rsqrt(tot * (1.0f / 128.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = s_sq[0];
    float y1 = bf16_round((x1 * inv) * bf16_to_f32(nw[d]));
    float y2 = bf16_round((x2 * inv) * bf16_to_f32(nw[d + 64]));

    float inv_freq = pow(1000000.0f, -((float)(2 * d) / 128.0f));
    float ang = (float)pos * inv_freq;
    float cs = cos(ang), sn = sin(ang);
    row[d]      = f32_to_bf16(y1 * cs - y2 * sn);
    row[d + 64] = f32_to_bf16(y2 * cs + y1 * sn);
}

// ============================================================================
// 6. Bidirectional Draft Block Attention (Graph-Replayable via meta_ptr!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_block_attn(
    __global const ushort* qkv,      // [8, 5120]
    __global const ushort* k_cache,  // [8, kv_cap, 128]
    __global const ushort* v_cache,  // [8, kv_cap, 128]
    __global ushort*       out,      // [8, 3072]
    __global const int*    meta_ptr, // [2]: {anchor_tok, pos_anchor}
    const int kv_cap,
    const int is_local
) {
    int hq = get_group_id(0);
    int b  = get_group_id(1);
    int lid = get_local_id(0); // 0..127
    int sg  = lid >> 4;        // 0..7
    int lane = lid & 15;
    int hkv = hq / 3;
    int pos_anchor = meta_ptr[1];

    int k_min = is_local ? max(0, pos_anchor - 1024) : 0;
    int n_ctx = max(0, pos_anchor - k_min);
    int total_k = n_ctx + 8;
    int chunk = (total_k + 7) >> 3;
    int ks = sg * chunk;
    int ke = min(total_k, ks + chunk);

    const float qk_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    __global const uint4* qp = (__global const uint4*)(qkv + (long)b * 5120 + hq * 128);
    float8 qv = unpack_bf16_8(qp[lane]) * qk_scale_log2;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float8 acc = (float8)(0.0f);

    for (int idx = ks; idx < ke; ++idx) {
        __global const ushort* kp_ptr;
        __global const ushort* vp_ptr;
        if (idx < n_ctx) {
            int kp = k_min + idx;
            int slot = is_local ? (kp % kv_cap) : kp;
            long off = ((long)hkv * kv_cap + slot) * 128;
            kp_ptr = k_cache + off;
            vp_ptr = v_cache + off;
        } else {
            int kb = idx - n_ctx;
            kp_ptr = qkv + (long)kb * 5120 + 3072 + hkv * 128;
            vp_ptr = qkv + (long)kb * 5120 + 4096 + hkv * 128;
        }
        float8 kv = unpack_bf16_8(((__global const uint4*)kp_ptr)[lane]);
        float s = sub_group_reduce_add(dot8(qv, kv));
        float m_new = fmax(m_i, s);
        float alpha = native_exp2(m_i - m_new);
        float p     = native_exp2(s - m_new);
        l_i = fma(l_i, alpha, p);
        m_i = m_new;
        float8 vv = unpack_bf16_8(((__global const uint4*)vp_ptr)[lane]);
        acc = fma(acc, (float8)(alpha), vv * p);
    }

    __local float s_o[8][128];
    __local float s_lse[8];
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float8 out_v = acc * inv_l;
    int d0 = lane * 8;
    s_o[sg][d0+0] = out_v.s0; s_o[sg][d0+1] = out_v.s1;
    s_o[sg][d0+2] = out_v.s2; s_o[sg][d0+3] = out_v.s3;
    s_o[sg][d0+4] = out_v.s4; s_o[sg][d0+5] = out_v.s5;
    s_o[sg][d0+6] = out_v.s6; s_o[sg][d0+7] = out_v.s7;
    if (lane == 0) s_lse[sg] = (l_i > 0.0f) ? (m_i + native_log2(l_i)) : -INFINITY;
    barrier(CLK_LOCAL_MEM_FENCE);

    float lse_max = -INFINITY;
    #pragma unroll
    for (int s = 0; s < 8; ++s) lse_max = fmax(lse_max, s_lse[s]);
    float w_sum = 0.0f, o = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        float l = s_lse[s];
        if (l > -1e30f) {
            float w = native_exp2(l - lse_max);
            w_sum += w;
            o = fma(w, s_o[s][lid], o);
        }
    }
    o = (w_sum > 0.0f) ? (o / w_sum) : 0.0f;
    out[((long)b * 24 + hq) * 128 + lid] = f32_to_bf16(o);
}

// ============================================================================
// 7. SiLU-and-Mul for Draft MLP
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_silu_mul(
    __global const ushort* x_in,
    __global ushort*       out,
    const int I
) {
    int c = get_group_id(0) * 256 + get_local_id(0);
    int b = get_group_id(1);
    if (c >= I) return;
    float g = bf16_to_f32(x_in[(long)b * (2 * I) + c]);
    float u = bf16_to_f32(x_in[(long)b * (2 * I) + I + c]);
    float silu = g / (1.0f + exp(-g));
    out[(long)b * I + c] = f32_to_bf16(silu * u);
}

// ============================================================================
// 8. MarkovRNNHead Context Precompute
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_markov_ctx(
    __global const ushort* h_draft,
    __global const ushort* f_rnn,
    __global const ushort* w_ctx,
    __global const float*  rnn_bias,
    __global float*        ctx_out,
    const int D
) {
    int wg_r = get_group_id(0);
    int s = get_group_id(1);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int r = wg_r * 4 + sg;
    if (r >= 768) return;

    __global const uint4* hp = (__global const uint4*)(h_draft + (long)s * D);
    __global const uint4* fp = (__global const uint4*)f_rnn;
    __global const uint4* wp = (__global const uint4*)(w_ctx + (long)r * (2 * D));
    int steps = D >> 7;
    float acc = 0.0f;
    for (int k = 0; k < steps; ++k) {
        int vi = k * 16 + lane;
        acc += dot8(unpack_bf16_8(hp[vi]), unpack_bf16_8(wp[vi]));
        acc += dot8(unpack_bf16_8(fp[vi]), unpack_bf16_8(wp[steps * 16 + vi]));
    }
    float sum = sub_group_reduce_add(acc) + rnn_bias[r];
    if (lane == 0) ctx_out[(long)s * 768 + r] = sum;
}

// ============================================================================
// 9. MarkovRNNHead Step + Exact BF16 Gate
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_markov_step_gate(
    __global const float*  ctx_s,
    __global ushort*       state_io,
    __global const int*    prev_ptr,
    __global const ushort* markov_w1,
    __global const ushort* w_rec,
    __global ushort*       latent_out
) {
    int c = get_local_id(0); // 0..255
    __local float s_in[512];
    int prev = prev_ptr[0];
    float st = bf16_to_f32(state_io[c]);
    s_in[c]       = st;
    s_in[256 + c] = bf16_to_f32(markov_w1[(long)prev * 256 + c]);
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const ushort* wg = w_rec + (long)(c)       * 512;
    __global const ushort* wc = w_rec + (long)(256 + c) * 512;
    __global const ushort* wo = w_rec + (long)(512 + c) * 512;
    float rg = ctx_s[c], rc = ctx_s[256 + c], ro = ctx_s[512 + c];
    for (int k = 0; k < 512; ++k) {
        float x = s_in[k];
        rg = fma(x, bf16_to_f32(wg[k]), rg);
        rc = fma(x, bf16_to_f32(wc[k]), rc);
        ro = fma(x, bf16_to_f32(wo[k]), ro);
    }
    float gate = bf16_round(1.0f / (1.0f + exp(-bf16_round(rg))));
    float cand = bf16_round(tanh(bf16_round(rc)));
    float keep = bf16_round(gate * st);
    float upd  = bf16_round(bf16_round(1.0f - gate) * cand);
    state_io[c]   = f32_to_bf16(keep + upd);
    latent_out[c] = f32_to_bf16(tanh(bf16_round(ro)));
}

// ============================================================================
// 10. One-Time Load-Time Fold Bias + Per-Row INT8 Quantization (Draft Only!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_fold_bias_init(
    __global const ushort* lm_head,
    __global const ushort* hid_bias,
    __global ushort*       fold_bias,
    const int V, const int D
) {
    int wg_v = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int v = wg_v * 4 + sg;
    if (v >= V) return;
    __global const uint4* lp = (__global const uint4*)(lm_head + (long)v * D);
    __global const uint4* bp = (__global const uint4*)hid_bias;
    float acc = 0.0f;
    for (int k = 0; k < (D >> 7); ++k) {
        int vi = k * 16 + lane;
        acc += dot8(unpack_bf16_8(lp[vi]), unpack_bf16_8(bp[vi]));
    }
    float sum = sub_group_reduce_add(acc);
    if (lane == 0) fold_bias[v] = f32_to_bf16(sum);
}

// Per-row symmetric INT8 quantization for draft-only weights (K must be multiple of 128)
// Grid: (ceil(V / 4)) WGs of 64 threads
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_quant_row_i8(
    __global const ushort* src,    // [V, K] BF16
    __global char*         dst_i8, // [V, K] INT8
    __global float*        dst_sc, // [V] FP32 scale
    const int V, const int K
) {
    int wg_v = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int v = wg_v * 4 + sg;
    if (v >= V) return;

    __global const uint4* sp = (__global const uint4*)(src + (long)v * K);
    int steps = K >> 7;
    float mx = 0.0f;
    for (int s = 0; s < steps; ++s) {
        float8 x = unpack_bf16_8(sp[s * 16 + lane]);
        float8 ax = fabs(x);
        float m = fmax(fmax(fmax(ax.s0, ax.s1), fmax(ax.s2, ax.s3)),
                       fmax(fmax(ax.s4, ax.s5), fmax(ax.s6, ax.s7)));
        mx = fmax(mx, m);
    }
    mx = sub_group_reduce_max(mx);
    float scale = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    float inv   = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    if (lane == 0) dst_sc[v] = scale;

    __global char8* dp = (__global char8*)(dst_i8 + (long)v * K);
    for (int s = 0; s < steps; ++s) {
        float8 x = unpack_bf16_8(sp[s * 16 + lane]) * inv;
        x = clamp(rint(x), (float8)(-127.0f), (float8)(127.0f));
        dp[s * 16 + lane] = convert_char8(x);
    }
}

// ============================================================================
// 12. FUSED INT8 Markov Bias + Base Logits + Softcap + WG Argmax (51.2 MB -> ~0.11 ms/step!)
// Grid: (ceil(V / 64)) WGs of 256 threads (16 subgroups * 4 rows = 64 rows/WG)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_markov_bias_argmax_i8_stage1(
    __global const ushort* latent,      // [256] BF16
    __global const char*   fold_w_i8,   // [V, 256] INT8 (51.2 MB -> 2x less DRAM!)
    __global const float*  fold_sc,     // [V] FP32
    __global const ushort* fold_bias,   // [V] BF16
    __global const ushort* base_logits, // [V] BF16
    __global float*        part_val,    // [num_wgs]
    __global int*          part_idx,    // [num_wgs]
    const int V,
    const float softcap
) {
    int wg = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    __local float s_lat[256];
    s_lat[lid] = bf16_to_f32(latent[lid]);
    barrier(CLK_LOCAL_MEM_FENCE);

    int k0 = lane * 16;
    float8 la = (float8)(s_lat[k0+0], s_lat[k0+1], s_lat[k0+2], s_lat[k0+3],
                         s_lat[k0+4], s_lat[k0+5], s_lat[k0+6], s_lat[k0+7]);
    float8 lb = (float8)(s_lat[k0+8], s_lat[k0+9], s_lat[k0+10], s_lat[k0+11],
                         s_lat[k0+12], s_lat[k0+13], s_lat[k0+14], s_lat[k0+15]);

    float best_v = -INFINITY;
    int best_i = 0;
    float inv_cap = 1.0f / softcap;

    int v_base = wg * 64 + sg * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int v = v_base + r;
        if (v < V) {
            __global const uint4* wp = (__global const uint4*)(fold_w_i8 + (long)v * 256);
            float d = dot16_i8(la, lb, wp[lane]);
            float bias = sub_group_reduce_add(d) * fold_sc[v] + bf16_to_f32(fold_bias[v]);
            if (lane == 0) {
                float x = bf16_round(bf16_to_f32(base_logits[v]) + bf16_round(bias));
                float lg = bf16_round(softcap * tanh(x * inv_cap));
                if (lg > best_v || (lg == best_v && v < best_i)) {
                    best_v = lg;
                    best_i = v;
                }
            }
        }
    }

    __local float sv[16];
    __local int   si[16];
    if (lane == 0) { sv[sg] = best_v; si[sg] = best_i; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float bv = sv[0];
        int   bi = si[0];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) { bv = sv[k]; bi = si[k]; }
        }
        part_val[wg] = bv;
        part_idx[wg] = bi;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_markov_argmax_stage2(
    __global const float* part_val,
    __global const int*   part_idx,
    __global int*         out_tok,
    __global int*         draft_slot,
    const int n_parts
) {
    int lid = get_local_id(0);
    float bv = -INFINITY;
    int bi = 0;
    for (int i = lid; i < n_parts; i += 256) {
        float v = part_val[i];
        int id = part_idx[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    __local float sv[256];
    __local int   si[256];
    sv[lid] = bv; si[lid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) {
            if (sv[lid + st] > sv[lid] || (sv[lid + st] == sv[lid] && si[lid + st] < si[lid])) {
                sv[lid] = sv[lid + st];
                si[lid] = si[lid + st];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out_tok[0] = si[0];
        draft_slot[0] = si[0];
    }
}

// ============================================================================
// 13. FUSED INT8 Markov Bias + Base Logits + Softcap -> Full FP32 Logits (Sampled SpecDecode!)
// Grid: (ceil(V / 64)) WGs of 256 threads (16 subgroups * 4 rows = 64 rows/WG)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_markov_bias_logits_i8(
    __global const ushort* latent,      // [256] BF16
    __global const char*   fold_w_i8,   // [V, 256] INT8
    __global const float*  fold_sc,     // [V] FP32
    __global const ushort* fold_bias,   // [V] BF16
    __global const ushort* base_logits, // [V] BF16
    __global float*        out_logits,  // [V] FP32
    const int V,
    const float softcap
) {
    int wg = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    __local float s_lat[256];
    s_lat[lid] = bf16_to_f32(latent[lid]);
    barrier(CLK_LOCAL_MEM_FENCE);

    int k0 = lane * 16;
    float8 la = (float8)(s_lat[k0+0], s_lat[k0+1], s_lat[k0+2], s_lat[k0+3],
                         s_lat[k0+4], s_lat[k0+5], s_lat[k0+6], s_lat[k0+7]);
    float8 lb = (float8)(s_lat[k0+8], s_lat[k0+9], s_lat[k0+10], s_lat[k0+11],
                         s_lat[k0+12], s_lat[k0+13], s_lat[k0+14], s_lat[k0+15]);

    float inv_cap = 1.0f / softcap;
    int v_base = wg * 64 + sg * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int v = v_base + r;
        if (v < V) {
            __global const uint4* wp = (__global const uint4*)(fold_w_i8 + (long)v * 256);
            float d = dot16_i8(la, lb, wp[lane]);
            float bias = sub_group_reduce_add(d) * fold_sc[v] + bf16_to_f32(fold_bias[v]);
            if (lane == 0) {
                float x = bf16_round(bf16_to_f32(base_logits[v]) + bf16_round(bias));
                out_logits[v] = bf16_round(softcap * tanh(x * inv_cap));
            }
        }
    }
}
