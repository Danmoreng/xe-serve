// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Intel Arc Battlemage (Xe2) OpenCL C kernels for openbmb/MiniCPM-o-5_5:
//   - Mixed multimodal row scatter (vision/audio spans into d_hidden_)
//   - Exact FP32 softmax top-8 router + independent shared-expert sigmoid gate
//   - 128-GRF device-indexed symmetric INT4 g128 & BF16 routed MoE decode (0 host sync)
//   - Deterministic ascending-expert-ID MoE reduction + shared expert add
//   - 256-GRF 100%-GPU worklist & 32M x 64N XMX DPAS INT4 g128 grouped MoE prefill
//   - Native MiniCPM-V 4.7 ViT, Whisper audio encoder, and 20L Llama Talker helpers

#define MCPO_SG 16

inline float mcpo_bf2f(ushort b) {
    return as_float((uint)b << 16);
}

inline ushort mcpo_f2bf(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

inline float mcpo_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float mcpo_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// ============================================================================
// 1. Scatter [N, H] BF16 media rows into d_hidden_[dst_idx[i], :]
//    Grid: (N * (H / 16) * 16, 1, 1) or (ceil(H/256)*256, N, 1)
//    We use Grid: (H, N, 1), Local: (256, 1, 1) where H=2048 is a multiple of 256.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_scatter_media_rows_bf16(
    const global ushort* restrict media_rows, // [N, H]
    const global int*    restrict dst_indices,// [N] row index in [0..M-1]
    global ushort*       restrict hidden_out, // [M, H]
    const int N,
    const int H
) {
    const int col = (int)get_global_id(0);
    const int row = (int)get_global_id(1);
    if (row >= N || col >= H) return;
    const int dst = dst_indices[row];
    if (dst < 0) return;
    hidden_out[(ulong)dst * (ulong)H + (ulong)col] = media_rows[(ulong)row * (ulong)H + (ulong)col];
}

// ============================================================================
// 2. Exact FP32 softmax top-8 router (E=256) + shared-expert sigmoid gate.
//    router_logits: BF16 [M, E] (E=256)
//    shared_gate_raw: BF16 [M]  (from x @ shared_expert_gate.T)
//    topk_ids: int [M, 8]
//    topk_w:   float [M, 8] (renormalized p[id]/sum(p[ids]), rounded through BF16 per eager ref)
//    shared_sig: float [M]  (sigmoid(shared_gate_raw[m]))
//    Grid: (M * 16, 1, 1), Local: (16, 1, 1) — 1 subgroup per token row.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_router_topk8_bf16(
    const global ushort* restrict router_logits,
    const global ushort* restrict shared_gate_raw,
    global int*          restrict topk_ids,
    global float*        restrict topk_w,
    global float*        restrict shared_sig,
    const int M,
    const int E
) {
    const int m = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    if (m >= M) return;

    const global ushort* row = router_logits + (ulong)m * (ulong)E;

    // 16 elements per lane for E=256 -> kept in registers (no SLM needed!)
    float vals[16];
    float mx = -3.402823466e+38f;
    for (int i = 0; i < 16; ++i) {
        const int e = i * 16 + lane;
        const float v = (e < E) ? mcpo_bf2f(row[e]) : -3.402823466e+38f;
        vals[i] = v;
        mx = fmax(mx, v);
    }
    mx = sub_group_reduce_max(mx);

    float psum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int e = i * 16 + lane;
        const float p = (e < E) ? exp(vals[i] - mx) : 0.0f;
        vals[i] = p;
        psum += p;
    }
    psum = sub_group_reduce_add(psum);
    const float inv_sum = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
    for (int i = 0; i < 16; ++i) {
        vals[i] *= inv_sum;
    }

    int sel_id[8];
    float sel_p[8];
    float top_sum = 0.0f;

    // Exact top-8 with smallest-index tie-breaking
    for (int k = 0; k < 8; ++k) {
        float best_v = -1.0f;
        int best_e = E;
        for (int i = 0; i < 16; ++i) {
            const int e = i * 16 + lane;
            const float v = vals[i];
            if (e < E && (v > best_v || (v == best_v && e < best_e))) {
                best_v = v;
                best_e = e;
            }
        }
        const float g_max = sub_group_reduce_max(best_v);
        const int cand_e = (best_v == g_max) ? best_e : E;
        const int win_e = sub_group_reduce_min(cand_e);
        sel_id[k] = win_e;
        sel_p[k] = g_max;
        top_sum += g_max;
        // Mask out winning expert in its owning lane
        if ((win_e & 15) == lane) {
            vals[win_e >> 4] = -1.0f;
        }
    }

    if (lane == 0) {
        const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.0f;
        global int* o_id = topk_ids + (ulong)m * 8ul;
        global float* o_w = topk_w + (ulong)m * 8ul;
        for (int k = 0; k < 8; ++k) {
            o_id[k] = sel_id[k];
            // Match eager Qwen3.5 MoE: renormalize in FP32, cast back to router dtype (BF16).
            o_w[k] = mcpo_bf2f(mcpo_f2bf(sel_p[k] * inv_top));
        }
        shared_sig[m] = mcpo_sigmoid(mcpo_bf2f(shared_gate_raw[m]));
    }
}

// ============================================================================
// 3. 128-GRF Device-indexed INT4 g128 MoE gate_up + SwiGLU (decode / small M).
//    gu_packed: uint32 [E, 2*inter, K/8]   (expert e: gate [0..inter), up [inter..2*inter))
//    gu_scale:  bf16   [E, 2*inter, K/128]
//    x_in:      bf16   [M, K]
//    topk_ids:  int    [M, top_k]
//    h_out:     bf16   [M * top_k, inter]
//    Grid: (inter * 16, M * top_k, 1), Local: (256, 1, 1) (16 subgroups per WG)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_int4_g128_moe_gu_swiglu_idx(
    const global ushort* restrict x_in,
    const global int*    restrict topk_ids,
    const global uint*   restrict gu_packed,
    const global ushort* restrict gu_scale,
    global ushort*       restrict h_out,
    const int M,
    const int top_k,
    const int inter,
    const int K
) {
    const int n = (int)get_global_id(0) / MCPO_SG;
    const int lane = (int)get_sub_group_local_id();
    const int slot = (int)get_global_id(1);
    if (n >= inter || slot >= M * top_k) return;

    const int m = slot / top_k;
    const int e = topk_ids[slot];
    const ulong k_words = (ulong)(K >> 3);
    const ulong k_groups = (ulong)(K >> 7);
    const ulong exp_p_stride = (ulong)(2 * inter) * k_words;
    const ulong exp_s_stride = (ulong)(2 * inter) * k_groups;

    const global uint* gp = gu_packed + (ulong)e * exp_p_stride + (ulong)n * k_words;
    const global uint* up = gu_packed + (ulong)e * exp_p_stride + (ulong)(n + inter) * k_words;
    const global ushort* gs = gu_scale + (ulong)e * exp_s_stride + (ulong)n * k_groups;
    const global ushort* us = gu_scale + (ulong)e * exp_s_stride + (ulong)(n + inter) * k_groups;
    const global uint4* x4 = (const global uint4*)(x_in + (ulong)m * (ulong)K);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    const int ng = K >> 7;
    for (int g = 0; g < ng; ++g) {
        const int widx = (g << 4) + lane;
        const uint4 xv = x4[widx];
        const uint gw = gp[widx];
        const uint uw = up[widx];
        const float x0 = mcpo_bf2f((ushort)(xv.s0 & 0xFFFFu));
        const float x1 = mcpo_bf2f((ushort)(xv.s0 >> 16));
        const float x2 = mcpo_bf2f((ushort)(xv.s1 & 0xFFFFu));
        const float x3 = mcpo_bf2f((ushort)(xv.s1 >> 16));
        const float x4f = mcpo_bf2f((ushort)(xv.s2 & 0xFFFFu));
        const float x5 = mcpo_bf2f((ushort)(xv.s2 >> 16));
        const float x6 = mcpo_bf2f((ushort)(xv.s3 & 0xFFFFu));
        const float x7 = mcpo_bf2f((ushort)(xv.s3 >> 16));

        float g_blk = 0.0f;
        float u_blk = 0.0f;
        g_blk = fma(x0,  (float)((int)(gw & 0xFu) - 8), g_blk);
        u_blk = fma(x0,  (float)((int)(uw & 0xFu) - 8), u_blk);
        g_blk = fma(x1,  (float)((int)((gw >> 4) & 0xFu) - 8), g_blk);
        u_blk = fma(x1,  (float)((int)((uw >> 4) & 0xFu) - 8), u_blk);
        g_blk = fma(x2,  (float)((int)((gw >> 8) & 0xFu) - 8), g_blk);
        u_blk = fma(x2,  (float)((int)((uw >> 8) & 0xFu) - 8), u_blk);
        g_blk = fma(x3,  (float)((int)((gw >> 12) & 0xFu) - 8), g_blk);
        u_blk = fma(x3,  (float)((int)((uw >> 12) & 0xFu) - 8), u_blk);
        g_blk = fma(x4f, (float)((int)((gw >> 16) & 0xFu) - 8), g_blk);
        u_blk = fma(x4f, (float)((int)((uw >> 16) & 0xFu) - 8), u_blk);
        g_blk = fma(x5,  (float)((int)((gw >> 20) & 0xFu) - 8), g_blk);
        u_blk = fma(x5,  (float)((int)((uw >> 20) & 0xFu) - 8), u_blk);
        g_blk = fma(x6,  (float)((int)((gw >> 24) & 0xFu) - 8), g_blk);
        u_blk = fma(x6,  (float)((int)((uw >> 24) & 0xFu) - 8), u_blk);
        g_blk = fma(x7,  (float)((int)((gw >> 28) & 0xFu) - 8), g_blk);
        u_blk = fma(x7,  (float)((int)((uw >> 28) & 0xFu) - 8), u_blk);

        g_acc = fma(g_blk, mcpo_bf2f(gs[g]), g_acc);
        u_acc = fma(u_blk, mcpo_bf2f(us[g]), u_acc);
    }
    g_acc = sub_group_reduce_add(g_acc);
    u_acc = sub_group_reduce_add(u_acc);
    if (lane == 0) {
        h_out[(ulong)slot * (ulong)inter + (ulong)n] = mcpo_f2bf(mcpo_silu(g_acc) * u_acc);
    }
}

// ============================================================================
// 4. 128-GRF Device-indexed INT4 g128 MoE down_proj -> race-free partials[M*top_k, H].
//    down_packed: uint32 [E, H, inter/8]
//    down_scale:  bf16   [E, H, inter/128]
//    Grid: (H * 16, M * top_k, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_int4_g128_moe_down_idx(
    const global ushort* restrict h_in,
    const global int*    restrict topk_ids,
    const global uint*   restrict down_packed,
    const global ushort* restrict down_scale,
    global ushort*       restrict partials_out,
    const int M,
    const int top_k,
    const int H,
    const int inter
) {
    const int n = (int)get_global_id(0) / MCPO_SG;
    const int lane = (int)get_sub_group_local_id();
    const int slot = (int)get_global_id(1);
    if (n >= H || slot >= M * top_k) return;

    const int e = topk_ids[slot];
    const ulong k_words = (ulong)(inter >> 3);
    const ulong k_groups = (ulong)(inter >> 7);
    const ulong exp_p_stride = (ulong)H * k_words;
    const ulong exp_s_stride = (ulong)H * k_groups;

    const global uint* dp = down_packed + (ulong)e * exp_p_stride + (ulong)n * k_words;
    const global ushort* ds = down_scale + (ulong)e * exp_s_stride + (ulong)n * k_groups;
    const global uint4* h4 = (const global uint4*)(h_in + (ulong)slot * (ulong)inter);

    float acc = 0.0f;
    const int ng = inter >> 7;
    for (int g = 0; g < ng; ++g) {
        const int widx = (g << 4) + lane;
        const uint4 hv = h4[widx];
        const uint dw = dp[widx];
        float blk = 0.0f;
        blk = fma(mcpo_bf2f((ushort)(hv.s0 & 0xFFFFu)), (float)((int)(dw & 0xFu) - 8), blk);
        blk = fma(mcpo_bf2f((ushort)(hv.s0 >> 16)),     (float)((int)((dw >> 4) & 0xFu) - 8), blk);
        blk = fma(mcpo_bf2f((ushort)(hv.s1 & 0xFFFFu)), (float)((int)((dw >> 8) & 0xFu) - 8), blk);
        blk = fma(mcpo_bf2f((ushort)(hv.s1 >> 16)),     (float)((int)((dw >> 12) & 0xFu) - 8), blk);
        blk = fma(mcpo_bf2f((ushort)(hv.s2 & 0xFFFFu)), (float)((int)((dw >> 16) & 0xFu) - 8), blk);
        blk = fma(mcpo_bf2f((ushort)(hv.s2 >> 16)),     (float)((int)((dw >> 20) & 0xFu) - 8), blk);
        blk = fma(mcpo_bf2f((ushort)(hv.s3 & 0xFFFFu)), (float)((int)((dw >> 24) & 0xFu) - 8), blk);
        blk = fma(mcpo_bf2f((ushort)(hv.s3 >> 16)),     (float)((int)((dw >> 28) & 0xFu) - 8), blk);
        acc = fma(blk, mcpo_bf2f(ds[g]), acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) {
        partials_out[(ulong)slot * (ulong)H + (ulong)n] = mcpo_f2bf(acc);
    }
}

// ============================================================================
// 5. 128-GRF Device-indexed BF16 MoE gate_up + SwiGLU (for unquantized BF16 base checkpoints).
//    gu_w: bf16 [E, 2*inter, K]
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_bf16_moe_gu_swiglu_idx(
    const global ushort* restrict x_in,
    const global int*    restrict topk_ids,
    const global ushort* restrict gu_w,
    global ushort*       restrict h_out,
    const int M,
    const int top_k,
    const int inter,
    const int K
) {
    const int n = (int)get_global_id(0) / MCPO_SG;
    const int lane = (int)get_sub_group_local_id();
    const int slot = (int)get_global_id(1);
    if (n >= inter || slot >= M * top_k) return;

    const int m = slot / top_k;
    const int e = topk_ids[slot];
    const ulong exp_stride = (ulong)(2 * inter) * (ulong)K;
    const global ushort* gw = gu_w + (ulong)e * exp_stride + (ulong)n * (ulong)K;
    const global ushort* uw = gu_w + (ulong)e * exp_stride + (ulong)(n + inter) * (ulong)K;
    const global ushort* xr = x_in + (ulong)m * (ulong)K;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int k = lane; k < K; k += MCPO_SG) {
        const float xv = mcpo_bf2f(xr[k]);
        g_acc = fma(xv, mcpo_bf2f(gw[k]), g_acc);
        u_acc = fma(xv, mcpo_bf2f(uw[k]), u_acc);
    }
    g_acc = sub_group_reduce_add(g_acc);
    u_acc = sub_group_reduce_add(u_acc);
    if (lane == 0) {
        h_out[(ulong)slot * (ulong)inter + (ulong)n] = mcpo_f2bf(mcpo_silu(g_acc) * u_acc);
    }
}

// ============================================================================
// 6. 128-GRF Device-indexed BF16 MoE down_proj -> partials[M*top_k, H].
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_bf16_moe_down_idx(
    const global ushort* restrict h_in,
    const global int*    restrict topk_ids,
    const global ushort* restrict down_w,
    global ushort*       restrict partials_out,
    const int M,
    const int top_k,
    const int H,
    const int inter
) {
    const int n = (int)get_global_id(0) / MCPO_SG;
    const int lane = (int)get_sub_group_local_id();
    const int slot = (int)get_global_id(1);
    if (n >= H || slot >= M * top_k) return;

    const int e = topk_ids[slot];
    const global ushort* dw = down_w + ((ulong)e * (ulong)H + (ulong)n) * (ulong)inter;
    const global ushort* hr = h_in + (ulong)slot * (ulong)inter;

    float acc = 0.0f;
    for (int k = lane; k < inter; k += MCPO_SG) {
        acc = fma(mcpo_bf2f(hr[k]), mcpo_bf2f(dw[k]), acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) {
        partials_out[(ulong)slot * (ulong)H + (ulong)n] = mcpo_f2bf(acc);
    }
}

// ============================================================================
// 7. Deterministic ascending-expert-ID MoE reduction + shared expert add.
//    Matches eager Qwen3.5-MoE: iterates active experts in ascending expert ID order,
//    adds each BF16-rounded weighted contribution sequentially, then adds sigmoid(gate)*shared.
//    Grid: (H, M, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_moe_reduce_sorted_add_shared_bf16(
    const global ushort* restrict partials,   // [M, 8, H]
    const global int*    restrict topk_ids,   // [M, 8]
    const global float*  restrict topk_w,     // [M, 8]
    const global ushort* restrict shared_out, // [M, H]
    const global float*  restrict shared_sig, // [M]
    global ushort*       restrict mlp_out,    // [M, H]
    const int M,
    const int H
) {
    const int col = (int)get_global_id(0);
    const int m = (int)get_global_id(1);
    if (m >= M || col >= H) return;

    int ids[8];
    int order[8];
    for (int k = 0; k < 8; ++k) {
        ids[k] = topk_ids[(ulong)m * 8ul + (ulong)k];
        order[k] = k;
    }
    // Insertion sort 8 elements by ascending expert ID (matches eager loop over sorted active IDs)
    for (int i = 1; i < 8; ++i) {
        const int key_id = ids[i];
        const int key_ord = order[i];
        int j = i - 1;
        while (j >= 0 && ids[j] > key_id) {
            ids[j + 1] = ids[j];
            order[j + 1] = order[j];
            --j;
        }
        ids[j + 1] = key_id;
        order[j + 1] = key_ord;
    }

    const global ushort* pbase = partials + (ulong)m * 8ul * (ulong)H;
    const global float* wbase = topk_w + (ulong)m * 8ul;

    ushort routed_bf = (ushort)0;
    for (int i = 0; i < 8; ++i) {
        const int r = order[i];
        const float term = mcpo_bf2f(mcpo_f2bf(mcpo_bf2f(pbase[(ulong)r * (ulong)H + (ulong)col]) * wbase[r]));
        routed_bf = mcpo_f2bf(mcpo_bf2f(routed_bf) + term);
    }

    const float sh = mcpo_bf2f(mcpo_f2bf(shared_sig[m] * mcpo_bf2f(shared_out[(ulong)m * (ulong)H + (ulong)col])));
    mlp_out[(ulong)m * (ulong)H + (ulong)col] = mcpo_f2bf(mcpo_bf2f(routed_bf) + sh);
}

// ============================================================================
// 8. Standard LayerNorm (BF16 -> BF16) for MiniCPM-V 4.7 ViT & Whisper Audio.
//    Grid: (M * 256, 1, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_layernorm_bf16(
    const global ushort* restrict x,
    const global ushort* restrict weight,
    const global ushort* restrict bias,
    global ushort*       restrict out,
    const int M,
    const int D,
    const float eps
) {
    const int row = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    if (row >= M) return;

    local float s_sum[16];
    local float s_sq[16];

    const global ushort* xr = x + (ulong)row * (ulong)D;
    float sum = 0.0f;
    float sq = 0.0f;
    for (int c = lid; c < D; c += 256) {
        const float v = mcpo_bf2f(xr[c]);
        sum += v;
        sq = fma(v, v, sq);
    }
    sum = sub_group_reduce_add(sum);
    sq = sub_group_reduce_add(sq);
    if (lane == 0) {
        s_sum[sg] = sum;
        s_sq[sg] = sq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float ts = sub_group_reduce_add(s_sum[lane]);
        const float tq = sub_group_reduce_add(s_sq[lane]);
        if (lane == 0) {
            const float mean = ts / (float)D;
            const float var = fmax(tq / (float)D - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0] = rsqrt(var + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float mean = s_sum[0];
    const float inv_std = s_sq[0];
    global ushort* yr = out + (ulong)row * (ulong)D;
    for (int c = lid; c < D; c += 256) {
        const float v = (mcpo_bf2f(xr[c]) - mean) * inv_std;
        yr[c] = mcpo_f2bf(fma(v, mcpo_bf2f(weight[c]), mcpo_bf2f(bias[c])));
    }
}

// ============================================================================
// 9. GELU (tanh approximation, gelu_pytorch_tanh) in-place BF16 for ViT FFN.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_gelu_tanh_bf16(
    global ushort* restrict x,
    const int total
) {
    const int i = (int)get_global_id(0);
    if (i >= total) return;
    const float v = mcpo_bf2f(x[i]);
    const float c = 0.7978845608f * (v + 0.044715f * v * v * v);
    const float y = 0.5f * v * (1.0f + tanh(c));
    x[i] = mcpo_f2bf(y);
}

// ============================================================================
// 10. Exact GELU (erf) in-place BF16 for Resampler & Whisper FFN.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_gelu_exact_bf16(
    global ushort* restrict x,
    const int total
) {
    const int i = (int)get_global_id(0);
    if (i >= total) return;
    const float v = mcpo_bf2f(x[i]);
    const float y = 0.5f * v * (1.0f + erf(v * 0.70710678118f));
    x[i] = mcpo_f2bf(y);
}

// ============================================================================
// 11. Spatial 2x2 patch concatenation [H, W, C] -> [H/2, W/2, 4*C] BF16.
//     Grid: (4*C, (H/2)*(W/2), 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_vit_concat_2x2_bf16(
    const global ushort* restrict src,
    global ushort*       restrict dst,
    global ushort*       restrict mean_dst,
    const int H,
    const int W,
    const int C,
    const int write_mean
) {
    const int out_c = (int)get_global_id(0);
    const int out_idx = (int)get_global_id(1);
    const int oh = H >> 1;
    const int ow = W >> 1;
    if (out_idx >= oh * ow || out_c >= 4 * C) return;

    const int r = out_idx / ow;
    const int c = out_idx % ow;
    const int sub = out_c / C;
    const int ch = out_c % C;
    const int sr = (r << 1) + (sub >> 1);
    const int sc = (c << 1) + (sub & 1);
    dst[(ulong)out_idx * (ulong)(4 * C) + (ulong)out_c] =
        src[((ulong)sr * (ulong)W + (ulong)sc) * (ulong)C + (ulong)ch];

    if (write_mean != 0 && sub == 0) {
        const ulong r0 = (ulong)(r << 1);
        const ulong c0 = (ulong)(c << 1);
        const float s00 = mcpo_bf2f(src[(r0 * (ulong)W + c0) * (ulong)C + (ulong)ch]);
        const float s01 = mcpo_bf2f(src[(r0 * (ulong)W + c0 + 1ul) * (ulong)C + (ulong)ch]);
        const float s10 = mcpo_bf2f(src[((r0 + 1ul) * (ulong)W + c0) * (ulong)C + (ulong)ch]);
        const float s11 = mcpo_bf2f(src[((r0 + 1ul) * (ulong)W + c0 + 1ul) * (ulong)C + (ulong)ch]);
        mean_dst[(ulong)out_idx * (ulong)C + (ulong)ch] = mcpo_f2bf(0.25f * (s00 + s01 + s10 + s11));
    }
}

// ============================================================================
// 12. Plain RMSNorm (w, NOT 1+w) for 20L Llama Talker.
//     Grid: (M * 256, 1, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_rmsnorm_plain_bf16(
    const global ushort* restrict x,
    const global ushort* restrict weight,
    global ushort*       restrict out,
    const int M,
    const int D,
    const float eps
) {
    const int row = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    if (row >= M) return;

    local float s_sq[16];
    const global ushort* xr = x + (ulong)row * (ulong)D;
    float sq = 0.0f;
    for (int c = lid; c < D; c += 256) {
        const float v = mcpo_bf2f(xr[c]);
        sq = fma(v, v, sq);
    }
    sq = sub_group_reduce_add(sq);
    if (lane == 0) s_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tq = sub_group_reduce_add(s_sq[lane]);
        if (lane == 0) s_sq[0] = rsqrt(tq / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = s_sq[0];
    global ushort* yr = out + (ulong)row * (ulong)D;
    for (int c = lid; c < D; c += 256) {
        yr[c] = mcpo_f2bf(mcpo_bf2f(xr[c]) * inv_r * mcpo_bf2f(weight[c]));
    }
}

// ============================================================================
// 13. Talker (Llama 20L, Hq=12, Hkv=12, D=64) RoPE + BF16 KV store.
//     qkv_in: BF16 [M, 3 * 768] (concatenated Q, K, V)
//     Grid: (24, M, 1), Local: (32, 1, 1) (each thread handles pair (lid, lid+32))
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_talker_rope_store_bf16(
    const global ushort* restrict qkv_in,
    const global int*    restrict positions,
    const global float*  restrict inv_freq, // [32]
    global ushort*       restrict q_out,    // [M, 12, 64]
    global ushort*       restrict k_cache,  // [max_seq, 12, 64]
    global ushort*       restrict v_cache,  // [max_seq, 12, 64]
    const int Hq,
    const int D
) {
    const int h = (int)get_group_id(0); // 0..Hq-1 -> Q, Hq..2*Hq-1 -> K+V
    const int m = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int half_d = D >> 1;
    if (lid >= half_d) return;

    const int pos = positions[m];
    const float angle = (float)pos * inv_freq[lid];
    const float cs = cos(angle);
    const float sn = sin(angle);
    const ulong hd = (ulong)Hq * (ulong)D;
    const global ushort* row = qkv_in + (ulong)m * (3ul * hd);

    if (h < Hq) {
        const global ushort* src = row + (ulong)h * (ulong)D;
        const float x0 = mcpo_bf2f(src[lid]);
        const float x1 = mcpo_bf2f(src[lid + half_d]);
        global ushort* dst = q_out + ((ulong)m * (ulong)Hq + (ulong)h) * (ulong)D;
        dst[lid] = mcpo_f2bf(fma(x0, cs, -x1 * sn));
        dst[lid + half_d] = mcpo_f2bf(fma(x1, cs, x0 * sn));
    } else {
        const int hk = h - Hq;
        const global ushort* ks = row + hd + (ulong)hk * (ulong)D;
        const global ushort* vs = row + 2ul * hd + (ulong)hk * (ulong)D;
        const float x0 = mcpo_bf2f(ks[lid]);
        const float x1 = mcpo_bf2f(ks[lid + half_d]);
        const ulong kv_off = ((ulong)pos * (ulong)Hq + (ulong)hk) * (ulong)D;
        k_cache[kv_off + (ulong)lid] = mcpo_f2bf(fma(x0, cs, -x1 * sn));
        k_cache[kv_off + (ulong)(lid + half_d)] = mcpo_f2bf(fma(x1, cs, x0 * sn));
        v_cache[kv_off + (ulong)lid] = vs[lid];
        v_cache[kv_off + (ulong)(lid + half_d)] = vs[lid + half_d];
    }
}

// ============================================================================
// 14. Talker conditioning merge: out[i] = emb_text[i] + L2Norm(proj_sem[i])
//     Grid: (N * 256, 1, 1), Local: (256, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_talker_cond_merge_bf16(
    const global ushort* restrict emb_text,
    const global ushort* restrict proj_sem,
    global ushort*       restrict out,
    const int N,
    const int D,
    const int do_l2_norm
) {
    const int row = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    if (row >= N) return;

    local float s_sq[16];
    const global ushort* er = emb_text + (ulong)row * (ulong)D;
    const global ushort* pr = proj_sem + (ulong)row * (ulong)D;
    float inv_n = 1.0f;
    if (do_l2_norm) {
        float sq = 0.0f;
        for (int c = lid; c < D; c += 256) {
            const float v = mcpo_bf2f(pr[c]);
            sq = fma(v, v, sq);
        }
        sq = sub_group_reduce_add(sq);
        if (lane == 0) s_sq[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float tq = sub_group_reduce_add(s_sq[lane]);
            if (lane == 0) s_sq[0] = rsqrt(fmax(tq, 1e-12f));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        inv_n = s_sq[0];
    }
    global ushort* yr = out + (ulong)row * (ulong)D;
    for (int c = lid; c < D; c += 256) {
        yr[c] = mcpo_f2bf(mcpo_bf2f(er[c]) + mcpo_bf2f(pr[c]) * inv_n);
    }
}

#ifndef MINICPMO55_DECODE128_ONLY

// Helper: unpack 16 symmetric INT4 weights (2 uint32 words) into int8 BF16 B-operand for XMX DPAS k16.
inline int8 mcpo_unpack16_i4_to_bf16_b(uint w0, uint w1) {
    int8 b;
    const ushort f0  = (ushort)(as_uint((float)((int)(w0 & 0xFu) - 8)) >> 16);
    const ushort f1  = (ushort)(as_uint((float)((int)((w0 >> 4) & 0xFu) - 8)) >> 16);
    const ushort f2  = (ushort)(as_uint((float)((int)((w0 >> 8) & 0xFu) - 8)) >> 16);
    const ushort f3  = (ushort)(as_uint((float)((int)((w0 >> 12) & 0xFu) - 8)) >> 16);
    const ushort f4  = (ushort)(as_uint((float)((int)((w0 >> 16) & 0xFu) - 8)) >> 16);
    const ushort f5  = (ushort)(as_uint((float)((int)((w0 >> 20) & 0xFu) - 8)) >> 16);
    const ushort f6  = (ushort)(as_uint((float)((int)((w0 >> 24) & 0xFu) - 8)) >> 16);
    const ushort f7  = (ushort)(as_uint((float)((int)((w0 >> 28) & 0xFu) - 8)) >> 16);
    const ushort f8  = (ushort)(as_uint((float)((int)(w1 & 0xFu) - 8)) >> 16);
    const ushort f9  = (ushort)(as_uint((float)((int)((w1 >> 4) & 0xFu) - 8)) >> 16);
    const ushort f10 = (ushort)(as_uint((float)((int)((w1 >> 8) & 0xFu) - 8)) >> 16);
    const ushort f11 = (ushort)(as_uint((float)((int)((w1 >> 12) & 0xFu) - 8)) >> 16);
    const ushort f12 = (ushort)(as_uint((float)((int)((w1 >> 16) & 0xFu) - 8)) >> 16);
    const ushort f13 = (ushort)(as_uint((float)((int)((w1 >> 20) & 0xFu) - 8)) >> 16);
    const ushort f14 = (ushort)(as_uint((float)((int)((w1 >> 24) & 0xFu) - 8)) >> 16);
    const ushort f15 = (ushort)(as_uint((float)((int)((w1 >> 28) & 0xFu) - 8)) >> 16);
    b.s0 = (int)((uint)f0  | ((uint)f1  << 16));
    b.s1 = (int)((uint)f2  | ((uint)f3  << 16));
    b.s2 = (int)((uint)f4  | ((uint)f5  << 16));
    b.s3 = (int)((uint)f6  | ((uint)f7  << 16));
    b.s4 = (int)((uint)f8  | ((uint)f9  << 16));
    b.s5 = (int)((uint)f10 | ((uint)f11 << 16));
    b.s6 = (int)((uint)f12 | ((uint)f13 << 16));
    b.s7 = (int)((uint)f14 | ((uint)f15 << 16));
    return b;
}

// ============================================================================
// 15. 100%-GPU MoE prefill worklist builder (zero host sync!).
//     Builds histogram over topk_ids[M*8] (E=256), exclusive prefix sum,
//     scatters wl_slots[M*8] (slot = row*8 + rank), and emits 32-row XMX tiles:
//       tile_expert[t], tile_start[t], tile_len[t], tile_count[0].
//     Grid: (256, 1, 1), Local: (256, 1, 1) — single workgroup!
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_moe_build_worklist(
    const global int* restrict topk_ids,    // [M * 8]
    global int*       restrict wl_slots,    // [M * 8] -> original slot index (row * 8 + rank)
    global int*       restrict tile_expert, // [max_tiles]
    global int*       restrict tile_start,  // [max_tiles]
    global int*       restrict tile_len,    // [max_tiles]
    global int*       restrict tile_count,  // [1]
    const int total_slots                   // M * 8
) {
    const int lid = (int)get_local_id(0); // 0..255 == expert id!
    local int counts[256];
    local int offsets[257];
    local int cursors[256];
    local int tile_offs[257];

    counts[lid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int i = lid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if (e >= 0 && e < 256) {
            atomic_inc(&counts[e]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Deterministic single-thread exclusive prefix sum over 256 experts (fast in SLM!)
    if (lid == 0) {
        int acc = 0;
        int tacc = 0;
        for (int e = 0; e < 256; ++e) {
            offsets[e] = acc;
            cursors[e] = acc;
            acc += counts[e];
            tile_offs[e] = tacc;
            tacc += (counts[e] + 31) >> 5;
        }
        offsets[256] = acc;
        tile_offs[256] = tacc;
        tile_count[0] = tacc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Scatter slots grouped by expert
    for (int i = lid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if (e >= 0 && e < 256) {
            const int dst = atomic_inc(&cursors[e]);
            wl_slots[dst] = i;
        }
    }

    // Emit 32-row XMX tiles for expert lid
    const int c = counts[lid];
    const int base_s = offsets[lid];
    const int base_t = tile_offs[lid];
    const int nt = (c + 31) >> 5;
    for (int t = 0; t < nt; ++t) {
        const int st = t << 5;
        const int ln = min(32, c - st);
        tile_expert[base_t + t] = lid;
        tile_start[base_t + t] = base_s + st;
        tile_len[base_t + t] = ln;
    }
}

// ============================================================================
// 16. 256-GRF Worklist-driven 32M x 64N XMX DPAS INT4 g128 MoE gate_up + SwiGLU.
//     Grid: (ceil(inter/64) * 128, max_tiles, 1), Local: (128, 1, 1)
//     Writes h_out[slot, inter] indexed by grouped position (tile_start + r) -> h_grouped!
// ============================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_xmx32x64_int4_g128_gu_swiglu_wl(
    const global ushort* restrict x_in,        // [M, K]
    const global int*    restrict wl_slots,    // [M * 8]
    const global int*    restrict tile_expert, // [max_tiles]
    const global int*    restrict tile_start,  // [max_tiles]
    const global int*    restrict tile_len,    // [max_tiles]
    const global int*    restrict tile_count,  // [1]
    const global uint*   restrict gu_packed,   // [E, 2*inter, K/8]
    const global ushort* restrict gu_scale,    // [E, 2*inter, K/128]
    global ushort*       restrict h_grouped,   // [M * 8, inter]
    const int inter,
    const int K
) {
    const int tid = (int)get_group_id(1);
    if (tid >= tile_count[0]) return;

    const int n_base = (int)get_group_id(0) << 6;
    if (n_base >= inter) return;

    const int e = tile_expert[tid];
    const int t_start = tile_start[tid];
    const int t_len = tile_len[tid];

    local ushort a_slm[2][32][34];

    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_n = sg >> 1;
    const int sg_m = sg & 1;
    const bool two_m = (t_len > 16);
    const int r0 = two_m ? (sg_m << 4) : (sg_m << 3);

    const int ar = lid >> 2;
    const int ac = (lid & 3) << 3;
    const int tok_row = (ar < t_len) ? (wl_slots[t_start + ar] >> 3) : -1;

    const int col = n_base + (sg_n << 4) + lane;
    const int wcol = min(col, inter - 1);
    const ulong k_words = (ulong)(K >> 3);
    const ulong k_groups = (ulong)(K >> 7);
    const ulong exp_p_stride = (ulong)(2 * inter) * k_words;
    const ulong exp_s_stride = (ulong)(2 * inter) * k_groups;

    const global uint* gp = gu_packed + (ulong)e * exp_p_stride + (ulong)wcol * k_words;
    const global uint* up = gu_packed + (ulong)e * exp_p_stride + (ulong)(wcol + inter) * k_words;
    const global ushort* gs = gu_scale + (ulong)e * exp_s_stride + (ulong)wcol * k_groups;
    const global ushort* us = gu_scale + (ulong)e * exp_s_stride + (ulong)(wcol + inter) * k_groups;

    float8 g_acc0 = (float8)(0.0f), g_acc1 = (float8)(0.0f);
    float8 u_acc0 = (float8)(0.0f), u_acc1 = (float8)(0.0f);
    int step = 0;
    const int ng = K >> 7;

    for (int g = 0; g < ng; ++g) {
        float8 g_blk0 = (float8)(0.0f), g_blk1 = (float8)(0.0f);
        float8 u_blk0 = (float8)(0.0f), u_blk1 = (float8)(0.0f);
        const int wbase = g << 4;
        const int kbase = g << 7;

        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kbase + (ks << 5);
            const int bank = step & 1;
            ++step;

            if (tok_row >= 0) {
                const ushort8 av = vload8(0, x_in + (ulong)tok_row * (ulong)K + (ulong)(k0 + ac));
                a_slm[bank][ar][ac + 0] = av.s0;
                a_slm[bank][ar][ac + 1] = av.s1;
                a_slm[bank][ar][ac + 2] = av.s2;
                a_slm[bank][ar][ac + 3] = av.s3;
                a_slm[bank][ar][ac + 4] = av.s4;
                a_slm[bank][ar][ac + 5] = av.s5;
                a_slm[bank][ar][ac + 6] = av.s6;
                a_slm[bank][ar][ac + 7] = av.s7;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_slm[bank][ar][ac + j] = (ushort)0;
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            const short8 a00 = (short8)(
                (short)a_slm[bank][r0 + 0][lane], (short)a_slm[bank][r0 + 1][lane],
                (short)a_slm[bank][r0 + 2][lane], (short)a_slm[bank][r0 + 3][lane],
                (short)a_slm[bank][r0 + 4][lane], (short)a_slm[bank][r0 + 5][lane],
                (short)a_slm[bank][r0 + 6][lane], (short)a_slm[bank][r0 + 7][lane]);
            const short8 a01 = (short8)(
                (short)a_slm[bank][r0 + 0][16 + lane], (short)a_slm[bank][r0 + 1][16 + lane],
                (short)a_slm[bank][r0 + 2][16 + lane], (short)a_slm[bank][r0 + 3][16 + lane],
                (short)a_slm[bank][r0 + 4][16 + lane], (short)a_slm[bank][r0 + 5][16 + lane],
                (short)a_slm[bank][r0 + 6][16 + lane], (short)a_slm[bank][r0 + 7][16 + lane]);

            short8 a10 = a00, a11 = a01;
            if (two_m) {
                const int r1 = r0 + 8;
                a10 = (short8)(
                    (short)a_slm[bank][r1 + 0][lane], (short)a_slm[bank][r1 + 1][lane],
                    (short)a_slm[bank][r1 + 2][lane], (short)a_slm[bank][r1 + 3][lane],
                    (short)a_slm[bank][r1 + 4][lane], (short)a_slm[bank][r1 + 5][lane],
                    (short)a_slm[bank][r1 + 6][lane], (short)a_slm[bank][r1 + 7][lane]);
                a11 = (short8)(
                    (short)a_slm[bank][r1 + 0][16 + lane], (short)a_slm[bank][r1 + 1][16 + lane],
                    (short)a_slm[bank][r1 + 2][16 + lane], (short)a_slm[bank][r1 + 3][16 + lane],
                    (short)a_slm[bank][r1 + 4][16 + lane], (short)a_slm[bank][r1 + 5][16 + lane],
                    (short)a_slm[bank][r1 + 6][16 + lane], (short)a_slm[bank][r1 + 7][16 + lane]);
            }

            const uint4 gw = vload4(0, gp + wbase + (ks << 2));
            const int8 bg0 = mcpo_unpack16_i4_to_bf16_b(gw.s0, gw.s1);
            const int8 bg1 = mcpo_unpack16_i4_to_bf16_b(gw.s2, gw.s3);
            g_blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, bg0, g_blk0);
            g_blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, bg1, g_blk0);
            if (two_m) {
                g_blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, bg0, g_blk1);
                g_blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, bg1, g_blk1);
            }

            const uint4 uw = vload4(0, up + wbase + (ks << 2));
            const int8 bu0 = mcpo_unpack16_i4_to_bf16_b(uw.s0, uw.s1);
            const int8 bu1 = mcpo_unpack16_i4_to_bf16_b(uw.s2, uw.s3);
            u_blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, bu0, u_blk0);
            u_blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, bu1, u_blk0);
            if (two_m) {
                u_blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, bu0, u_blk1);
                u_blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, bu1, u_blk1);
            }
        }

        const float gsc = mcpo_bf2f(gs[g]);
        const float usc = mcpo_bf2f(us[g]);
        g_acc0 = fma(g_blk0, (float8)(gsc), g_acc0);
        u_acc0 = fma(u_blk0, (float8)(usc), u_acc0);
        if (two_m) {
            g_acc1 = fma(g_blk1, (float8)(gsc), g_acc1);
            u_acc1 = fma(u_blk1, (float8)(usc), u_acc1);
        }
    }

    if (col < inter) {
        const float ga0[8] = {g_acc0.s0, g_acc0.s1, g_acc0.s2, g_acc0.s3, g_acc0.s4, g_acc0.s5, g_acc0.s6, g_acc0.s7};
        const float ua0[8] = {u_acc0.s0, u_acc0.s1, u_acc0.s2, u_acc0.s3, u_acc0.s4, u_acc0.s5, u_acc0.s6, u_acc0.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r0 + r < t_len) {
                h_grouped[(ulong)(t_start + r0 + r) * (ulong)inter + (ulong)col] = mcpo_f2bf(mcpo_silu(ga0[r]) * ua0[r]);
            }
        }
        if (two_m) {
            const float ga1[8] = {g_acc1.s0, g_acc1.s1, g_acc1.s2, g_acc1.s3, g_acc1.s4, g_acc1.s5, g_acc1.s6, g_acc1.s7};
            const float ua1[8] = {u_acc1.s0, u_acc1.s1, u_acc1.s2, u_acc1.s3, u_acc1.s4, u_acc1.s5, u_acc1.s6, u_acc1.s7};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r0 + 8 + r < t_len) {
                    h_grouped[(ulong)(t_start + r0 + 8 + r) * (ulong)inter + (ulong)col] = mcpo_f2bf(mcpo_silu(ga1[r]) * ua1[r]);
                }
            }
        }
    }
}

// ============================================================================
// 17. 256-GRF Worklist-driven 32M x 64N XMX DPAS INT4 g128 MoE down_proj.
//     Writes race-free partials[wl_slots[t_start + r], H] BF16 for exact sorted reduction!
//     Grid: (ceil(H/64) * 128, max_tiles, 1), Local: (128, 1, 1)
// ============================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(MCPO_SG)))
kernel void mcpo_xmx32x64_int4_g128_down_wl(
    const global ushort* restrict h_grouped,   // [M * 8, inter]
    const global int*    restrict wl_slots,    // [M * 8]
    const global int*    restrict tile_expert, // [max_tiles]
    const global int*    restrict tile_start,  // [max_tiles]
    const global int*    restrict tile_len,    // [max_tiles]
    const global int*    restrict tile_count,  // [1]
    const global uint*   restrict down_packed, // [E, H, inter/8]
    const global ushort* restrict down_scale,  // [E, H, inter/128]
    global ushort*       restrict partials_out,// [M * 8, H]
    const int H,
    const int inter
) {
    const int tid = (int)get_group_id(1);
    if (tid >= tile_count[0]) return;

    const int n_base = (int)get_group_id(0) << 6;
    if (n_base >= H) return;

    const int e = tile_expert[tid];
    const int t_start = tile_start[tid];
    const int t_len = tile_len[tid];

    local ushort a_slm[2][32][34];

    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_n = sg >> 1;
    const int sg_m = sg & 1;
    const bool two_m = (t_len > 16);
    const int r0 = two_m ? (sg_m << 4) : (sg_m << 3);

    const int ar = lid >> 2;
    const int ac = (lid & 3) << 3;

    const int col = n_base + (sg_n << 4) + lane;
    const int wcol = min(col, H - 1);
    const ulong k_words = (ulong)(inter >> 3);
    const ulong k_groups = (ulong)(inter >> 7);
    const ulong exp_p_stride = (ulong)H * k_words;
    const ulong exp_s_stride = (ulong)H * k_groups;

    const global uint* dp = down_packed + (ulong)e * exp_p_stride + (ulong)wcol * k_words;
    const global ushort* ds = down_scale + (ulong)e * exp_s_stride + (ulong)wcol * k_groups;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    int step = 0;
    const int ng = inter >> 7;

    for (int g = 0; g < ng; ++g) {
        float8 blk0 = (float8)(0.0f), blk1 = (float8)(0.0f);
        const int wbase = g << 4;
        const int kbase = g << 7;

        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = kbase + (ks << 5);
            const int bank = step & 1;
            ++step;

            if (ar < t_len) {
                const ushort8 av = vload8(0, h_grouped + (ulong)(t_start + ar) * (ulong)inter + (ulong)(k0 + ac));
                a_slm[bank][ar][ac + 0] = av.s0;
                a_slm[bank][ar][ac + 1] = av.s1;
                a_slm[bank][ar][ac + 2] = av.s2;
                a_slm[bank][ar][ac + 3] = av.s3;
                a_slm[bank][ar][ac + 4] = av.s4;
                a_slm[bank][ar][ac + 5] = av.s5;
                a_slm[bank][ar][ac + 6] = av.s6;
                a_slm[bank][ar][ac + 7] = av.s7;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a_slm[bank][ar][ac + j] = (ushort)0;
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            const short8 a00 = (short8)(
                (short)a_slm[bank][r0 + 0][lane], (short)a_slm[bank][r0 + 1][lane],
                (short)a_slm[bank][r0 + 2][lane], (short)a_slm[bank][r0 + 3][lane],
                (short)a_slm[bank][r0 + 4][lane], (short)a_slm[bank][r0 + 5][lane],
                (short)a_slm[bank][r0 + 6][lane], (short)a_slm[bank][r0 + 7][lane]);
            const short8 a01 = (short8)(
                (short)a_slm[bank][r0 + 0][16 + lane], (short)a_slm[bank][r0 + 1][16 + lane],
                (short)a_slm[bank][r0 + 2][16 + lane], (short)a_slm[bank][r0 + 3][16 + lane],
                (short)a_slm[bank][r0 + 4][16 + lane], (short)a_slm[bank][r0 + 5][16 + lane],
                (short)a_slm[bank][r0 + 6][16 + lane], (short)a_slm[bank][r0 + 7][16 + lane]);

            const uint4 dw = vload4(0, dp + wbase + (ks << 2));
            const int8 bd0 = mcpo_unpack16_i4_to_bf16_b(dw.s0, dw.s1);
            const int8 bd1 = mcpo_unpack16_i4_to_bf16_b(dw.s2, dw.s3);

            blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, bd0, blk0);
            blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, bd1, blk0);

            if (two_m) {
                const int r1 = r0 + 8;
                const short8 a10 = (short8)(
                    (short)a_slm[bank][r1 + 0][lane], (short)a_slm[bank][r1 + 1][lane],
                    (short)a_slm[bank][r1 + 2][lane], (short)a_slm[bank][r1 + 3][lane],
                    (short)a_slm[bank][r1 + 4][lane], (short)a_slm[bank][r1 + 5][lane],
                    (short)a_slm[bank][r1 + 6][lane], (short)a_slm[bank][r1 + 7][lane]);
                const short8 a11 = (short8)(
                    (short)a_slm[bank][r1 + 0][16 + lane], (short)a_slm[bank][r1 + 1][16 + lane],
                    (short)a_slm[bank][r1 + 2][16 + lane], (short)a_slm[bank][r1 + 3][16 + lane],
                    (short)a_slm[bank][r1 + 4][16 + lane], (short)a_slm[bank][r1 + 5][16 + lane],
                    (short)a_slm[bank][r1 + 6][16 + lane], (short)a_slm[bank][r1 + 7][16 + lane]);
                blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, bd0, blk1);
                blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, bd1, blk1);
            }
        }

        const float dsc = mcpo_bf2f(ds[g]);
        acc0 = fma(blk0, (float8)(dsc), acc0);
        if (two_m) acc1 = fma(blk1, (float8)(dsc), acc1);
    }

    if (col < H) {
        const float a0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r0 + r < t_len) {
                const int orig_slot = wl_slots[t_start + r0 + r];
                partials_out[(ulong)orig_slot * (ulong)H + (ulong)col] = mcpo_f2bf(a0[r]);
            }
        }
        if (two_m) {
            const float a1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r0 + 8 + r < t_len) {
                    const int orig_slot = wl_slots[t_start + r0 + 8 + r];
                    partials_out[(ulong)orig_slot * (ulong)H + (ulong)col] = mcpo_f2bf(a1[r]);
                }
            }
        }
    }
}

// ============================================================================
// 11. SigLIP2 ViT QKV pack [N, 3*heads*72] -> [heads, padded_n, 96] for vis_sdpa_xmx_bf16
//     Grid: (heads, padded_n, 1), Local: (96, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mcpo_qkv_pack_d72_pad96_bf16(
    const global ushort* restrict qkv_in,
    global ushort* restrict q_out,
    global ushort* restrict k_out,
    global ushort* restrict v_out,
    const int N,
    const int padded_n,
    const int heads
) {
    const int h   = (int)get_group_id(0);
    const int row = (int)get_group_id(1);
    const int col = (int)get_local_id(0);
    if (h >= heads || row >= padded_n || col >= 96) return;

    const ulong v_dst = ((ulong)h * 96ul + (ulong)col) * (ulong)padded_n + (ulong)row;
    if (row >= N) {
        v_out[v_dst] = 0;
        return;
    }
    const ulong qk_dst = ((ulong)h * (ulong)N + (ulong)row) * 96ul + (ulong)col;
    if (col >= 72) {
        q_out[qk_dst] = 0;
        k_out[qk_dst] = 0;
        v_out[v_dst]  = 0;
        return;
    }
    const ulong base = (ulong)row * (ulong)(3 * heads * 72);
    const ulong h_off = (ulong)h * 72ul + (ulong)col;
    q_out[qk_dst] = qkv_in[base + h_off];
    k_out[qk_dst] = qkv_in[base + (ulong)(heads * 72) + h_off];
    v_out[v_dst]  = qkv_in[base + (ulong)(2 * heads * 72) + h_off];
}

// ============================================================================
// 12. MiniCPM-V 4.7 vit_merger 2x2 window self-attention (D=72, 16 heads)
//     qkv_in: [H*W, 3*heads*72] BF16 -> out: [H*W, heads*72] BF16
//     Grid: ((H/2)*(W/2), heads, 1), Local: (16, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mcpo_vit_window2x2_attn_bf16(
    const global ushort* restrict qkv_in,
    global ushort* restrict out,
    const int H,
    const int W,
    const int heads
) {
    const int win = (int)get_group_id(0);
    const int h   = (int)get_group_id(1);
    const int lid = (int)get_local_id(0); // 0..15
    const int H2 = H >> 1;
    const int W2 = W >> 1;
    if (win >= H2 * W2 || h >= heads) return;
    const int wy = win / W2;
    const int wx = win - wy * W2;
    const int idx[4] = {
        (wy * 2 + 0) * W + (wx * 2 + 0),
        (wy * 2 + 0) * W + (wx * 2 + 1),
        (wy * 2 + 1) * W + (wx * 2 + 0),
        (wy * 2 + 1) * W + (wx * 2 + 1)
    };
    const int hd = heads * 72;
    const float scale = 0.11785113019775793f; // 1 / sqrt(72)

    // Each lane holds 5 dims: lid, lid+16, lid+32, lid+48, lid+64 (last active only for lid < 8).
    float qv[4][5];
    float kv[4][5];
    float vv[4][5];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const ulong base = (ulong)idx[t] * (ulong)(3 * hd) + (ulong)(h * 72);
        #pragma unroll
        for (int p = 0; p < 5; ++p) {
            const int d = p * 16 + lid;
            if (d < 72) {
                qv[t][p] = mcpo_bf2f(qkv_in[base + (ulong)d]);
                kv[t][p] = mcpo_bf2f(qkv_in[base + (ulong)hd + (ulong)d]);
                vv[t][p] = mcpo_bf2f(qkv_in[base + (ulong)(2 * hd) + (ulong)d]);
            } else {
                qv[t][p] = 0.0f;
                kv[t][p] = 0.0f;
                vv[t][p] = 0.0f;
            }
        }
    }

    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        float sc[4];
        float mx = -1e30f;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            float dot = 0.0f;
            #pragma unroll
            for (int p = 0; p < 5; ++p) dot = fma(qv[qi][p], kv[ki][p], dot);
            dot = sub_group_reduce_add(dot) * scale;
            sc[ki] = dot;
            mx = fmax(mx, dot);
        }
        float sum_e = 0.0f;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            sc[ki] = exp(sc[ki] - mx);
            sum_e += sc[ki];
        }
        const float inv = 1.0f / sum_e;
        const ulong dst_base = (ulong)idx[qi] * (ulong)hd + (ulong)(h * 72);
        #pragma unroll
        for (int p = 0; p < 5; ++p) {
            const int d = p * 16 + lid;
            if (d < 72) {
                float acc = 0.0f;
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) acc = fma(sc[ki] * inv, vv[ki][p], acc);
                out[dst_base + (ulong)d] = mcpo_f2bf(acc);
            }
        }
    }
}

// ============================================================================
// 13. D=64 QKV split + KV cache append (for Whisper-medium APM streaming)
//     qkv_in: [M, 3*heads*64] -> q_out: [M, heads, 64], k/v_cache[kv_start+m, heads, 64]
//     Grid: (heads, M, 1), Local: (64, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mcpo_kv_store_d64_bf16(
    const global ushort* restrict qkv_in,
    global ushort* restrict q_out,
    global ushort* restrict k_cache,
    global ushort* restrict v_cache,
    const int M,
    const int kv_start,
    const int heads
) {
    const int h = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int d = (int)get_local_id(0);
    if (h >= heads || m >= M || d >= 64) return;
    const int hd = heads * 64;
    const ulong src = (ulong)m * (ulong)(3 * hd) + (ulong)(h * 64 + d);
    const ulong qd  = ((ulong)m * (ulong)heads + (ulong)h) * 64ul + (ulong)d;
    const ulong kvd = ((ulong)(kv_start + m) * (ulong)heads + (ulong)h) * 64ul + (ulong)d;
    q_out[qd]    = qkv_in[src];
    k_cache[kvd] = qkv_in[src + (ulong)hd];
    v_cache[kvd] = qkv_in[src + (ulong)(2 * hd)];
}

// ============================================================================
// 14. D=64 Online-Softmax SDPA (Whisper APM bidirectional / Talker Llama causal)
//     q_in: [M, heads, 64], k/v_cache: [kv_total, heads, 64] -> out: [M, heads, 64]
//     Grid: (heads, M, 1), Local: (16, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mcpo_sdpa_bf16_d64(
    const global ushort* restrict q_in,
    const global ushort* restrict k_cache,
    const global ushort* restrict v_cache,
    global ushort* restrict out,
    const int M,
    const int kv_start,
    const int kv_total,
    const int heads,
    const int causal
) {
    const int h   = (int)get_group_id(0);
    const int m   = (int)get_group_id(1);
    const int lid = (int)get_local_id(0); // 0..15, holds 4 dims: lid, lid+16, lid+32, lid+48
    if (h >= heads || m >= M) return;

    const ulong qbase = ((ulong)m * (ulong)heads + (ulong)h) * 64ul;
    const float q0 = mcpo_bf2f(q_in[qbase + (ulong)lid]);
    const float q1 = mcpo_bf2f(q_in[qbase + (ulong)(lid + 16)]);
    const float q2 = mcpo_bf2f(q_in[qbase + (ulong)(lid + 32)]);
    const float q3 = mcpo_bf2f(q_in[qbase + (ulong)(lid + 48)]);

    const int kv_end = causal ? min(kv_total, kv_start + m + 1) : kv_total;
    const float scale = 0.125f; // 1 / sqrt(64)

    float mx = -1e30f;
    float l  = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = 0; t < kv_end; ++t) {
        const ulong kvbase = ((ulong)t * (ulong)heads + (ulong)h) * 64ul;
        const float k0 = mcpo_bf2f(k_cache[kvbase + (ulong)lid]);
        const float k1 = mcpo_bf2f(k_cache[kvbase + (ulong)(lid + 16)]);
        const float k2 = mcpo_bf2f(k_cache[kvbase + (ulong)(lid + 32)]);
        const float k3 = mcpo_bf2f(k_cache[kvbase + (ulong)(lid + 48)]);
        float dot = fma(q0, k0, fma(q1, k1, fma(q2, k2, q3 * k3)));
        dot = sub_group_reduce_add(dot) * scale;

        const float new_mx = fmax(mx, dot);
        const float alpha = exp(mx - new_mx);
        const float p     = exp(dot - new_mx);
        l  = fma(l, alpha, p);
        o0 = fma(o0, alpha, p * mcpo_bf2f(v_cache[kvbase + (ulong)lid]));
        o1 = fma(o1, alpha, p * mcpo_bf2f(v_cache[kvbase + (ulong)(lid + 16)]));
        o2 = fma(o2, alpha, p * mcpo_bf2f(v_cache[kvbase + (ulong)(lid + 32)]));
        o3 = fma(o3, alpha, p * mcpo_bf2f(v_cache[kvbase + (ulong)(lid + 48)]));
        mx = new_mx;
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[qbase + (ulong)lid]        = mcpo_f2bf(o0 * inv);
    out[qbase + (ulong)(lid + 16)] = mcpo_f2bf(o1 * inv);
    out[qbase + (ulong)(lid + 32)] = mcpo_f2bf(o2 * inv);
    out[qbase + (ulong)(lid + 48)] = mcpo_f2bf(o3 * inv);
}

#include "minicpmo55_voice.h"
#include "minicpmo55_asr.h"

#endif // !MINICPMO55_DECODE128_ONLY
