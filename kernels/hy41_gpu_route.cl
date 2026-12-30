// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// @parity-family: hy41_decode_prefill_verify

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// ============================================================================================================
// Hy4.1-flash (hy_v4_flash) M=1 batched GPU-routed LatentMoE INT4 g128 kernels.
// Target: bmg_g21 / bmg_g31 / portable SPIR-V, 128 GRF, 0 B register spill, zero FP64, SG=16.
// Collapses M=1 routed MoE compute from 2*K_active kernel launches per layer to 2 launches per layer:
//   1. hy41_int4_g128_moe_m1_batched_gu_swiglu   - batched gate_up_proj + clamped SwiGLU across K_active slots
//   2. hy41_int4_g128_moe_m1_batched_down_reduce - batched down_proj + weighted FP32 reduction into acc_out
// ============================================================================================================

#define SG 16

inline float hy41_gr_bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort hy41_gr_f2bf(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float hy41_gr_silu_f(float g) { return g / (1.0f + exp(-g)); }

// ------------------------------------------------------------------------------------------------------------
// 1. Batched M=1 LatentMoE INT4 g128 gate_up_proj + fused clamped SwiGLU across K_active expert slots.
//    vslots[k] < 0 marks skipped / non-owned / CPU-cold slots (exits immediately).
//    Grid: (ceil(inter / 8), K_active, 1), Local: (128, 1, 1) (8 subgroups/WG, 1 row/SG, 128 WI/WG <= 512).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_int4_g128_moe_m1_batched_gu_swiglu(const global ushort* x_latent,
                                                    const global int* vslots,
                                                    const global uchar* expert_slab,
                                                    const ulong slot_bytes,
                                                    const ulong off_gu_p,
                                                    const ulong off_gu_s,
                                                    global ushort* h_out,
                                                    const int inter,
                                                    const int latent,
                                                    const float swiglu_limit) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n = (int)get_group_id(0) * 8 + sg;
    const int k = (int)get_group_id(1);
    if (n >= inter) return;

    const int vslot = vslots[k];
    if (vslot < 0) return;

    const global uchar* ebase = expert_slab + (ulong)(uint)vslot * slot_bytes;
    const global uint* gate_up_packed = (const global uint*)(ebase + off_gu_p);
    const global ushort* gate_up_scale = (const global ushort*)(ebase + off_gu_s);

    const int k_words = latent >> 3;
    const int k_groups = latent >> 7;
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
        const float x0 = hy41_gr_bf2f((ushort)(xv.s0 & 0xFFFFu));
        const float x1 = hy41_gr_bf2f((ushort)(xv.s0 >> 16));
        const float x2 = hy41_gr_bf2f((ushort)(xv.s1 & 0xFFFFu));
        const float x3 = hy41_gr_bf2f((ushort)(xv.s1 >> 16));
        const float x4f = hy41_gr_bf2f((ushort)(xv.s2 & 0xFFFFu));
        const float x5 = hy41_gr_bf2f((ushort)(xv.s2 >> 16));
        const float x6 = hy41_gr_bf2f((ushort)(xv.s3 & 0xFFFFu));
        const float x7 = hy41_gr_bf2f((ushort)(xv.s3 >> 16));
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
        g_acc = fma(g_blk, hy41_gr_bf2f(gs[g]), g_acc);
        u_acc = fma(u_blk, hy41_gr_bf2f(us[g]), u_acc);
    }
    g_acc = sub_group_reduce_add(g_acc);
    u_acc = sub_group_reduce_add(u_acc);
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            g_acc = fmin(g_acc, swiglu_limit);
            u_acc = clamp(u_acc, -swiglu_limit, swiglu_limit);
        }
        h_out[(size_t)k * (size_t)inter + (size_t)n] = hy41_gr_f2bf(hy41_gr_silu_f(g_acc) * u_acc);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 2. Batched M=1 LatentMoE INT4 g128 down_proj + weighted register reduction into FP32 acc_out [latent].
//    Loops k = 0 .. K_active-1 (skipping vslots[k] < 0), accumulates ew * dot(h_in[k], down_w[vslots[k]]),
//    and writes acc_out[n] once (zero atomics, zero extra zero-init/reduce launches).
//    Grid: (ceil(latent / 8), 1, 1), Local: (128, 1, 1) (8 subgroups/WG, 1 row/SG, 128 WI/WG <= 512).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_int4_g128_moe_m1_batched_down_reduce(const global ushort* h_in,
                                                      const global int* vslots,
                                                      const global float* weights,
                                                      const global uchar* expert_slab,
                                                      const ulong slot_bytes,
                                                      const ulong off_dn_p,
                                                      const ulong off_dn_s,
                                                      global float* acc_out,
                                                      const int K_active,
                                                      const int latent,
                                                      const int inter) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n = (int)get_group_id(0) * 8 + sg;
    if (n >= latent) return;

    const int k_words = inter >> 3;
    const int k_groups = inter >> 7;
    const size_t n_words_off = (size_t)n * (size_t)k_words;
    const size_t n_scales_off = (size_t)n * (size_t)k_groups;

    float total_acc = 0.0f;
    for (int k = 0; k < K_active; ++k) {
        const int vslot = vslots[k];
        if (vslot < 0) continue;

        const float ew = weights[k];
        const global uchar* ebase = expert_slab + (ulong)(uint)vslot * slot_bytes;
        const global uint* dp = (const global uint*)(ebase + off_dn_p) + n_words_off;
        const global ushort* ds = (const global ushort*)(ebase + off_dn_s) + n_scales_off;
        const global uint4* h4 = (const global uint4*)(h_in + (size_t)k * (size_t)inter);

        float acc = 0.0f;
        for (int g = 0; g < k_groups; ++g) {
            const int widx = (g << 4) + lane;
            const uint4 hv = h4[widx];
            const uint dw = dp[widx];
            float blk = 0.0f;
            blk = fma(hy41_gr_bf2f((ushort)(hv.s0 & 0xFFFFu)), (float)((int)(dw & 0xFu) - 8), blk);
            blk = fma(hy41_gr_bf2f((ushort)(hv.s0 >> 16)),     (float)((int)((dw >> 4) & 0xFu) - 8), blk);
            blk = fma(hy41_gr_bf2f((ushort)(hv.s1 & 0xFFFFu)), (float)((int)((dw >> 8) & 0xFu) - 8), blk);
            blk = fma(hy41_gr_bf2f((ushort)(hv.s1 >> 16)),     (float)((int)((dw >> 12) & 0xFu) - 8), blk);
            blk = fma(hy41_gr_bf2f((ushort)(hv.s2 & 0xFFFFu)), (float)((int)((dw >> 16) & 0xFu) - 8), blk);
            blk = fma(hy41_gr_bf2f((ushort)(hv.s2 >> 16)),     (float)((int)((dw >> 20) & 0xFu) - 8), blk);
            blk = fma(hy41_gr_bf2f((ushort)(hv.s3 & 0xFFFFu)), (float)((int)((dw >> 24) & 0xFu) - 8), blk);
            blk = fma(hy41_gr_bf2f((ushort)(hv.s3 >> 16)),     (float)((int)((dw >> 28) & 0xFu) - 8), blk);
            acc = fma(blk, hy41_gr_bf2f(ds[g]), acc);
        }
        acc = sub_group_reduce_add(acc);
        if (lane == 0) {
            total_acc += acc * ew;
        }
    }
    if (lane == 0) {
        acc_out[n] = total_acc;
    }
}

inline float hy41_gr_sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

// ------------------------------------------------------------------------------------------------------------
// 3. Parallel vectorized router logits: computes sigmoid(dot(x[m], w_gate[e])) + e_bias[e] across ALL Xe-Cores.
//    Grid: (ceil(E / 8), M, 1), Local: (128, 1, 1) (64 WGs for E=512!).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_router_logits_f32(const global ushort* x,
                                   const global ushort* w_gate,
                                   const global float* e_bias,
                                   global float* probs_out,
                                   global float* scores_out,
                                   const int M, const int H, const int E) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int e = (int)get_group_id(0) * 8 + sg;
    const int m = (int)get_group_id(1);
    if (e >= E || m >= M) return;

    const global uint4* x4 = (const global uint4*)(x + (size_t)m * (size_t)H);
    const global uint4* w4 = (const global uint4*)(w_gate + (size_t)e * (size_t)H);
    const int n_vec = H >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n_vec; i += SG) {
        const uint4 xv = x4[i];
        const uint4 wv = w4[i];
        acc = fma(hy41_gr_bf2f((ushort)(xv.s0 & 0xFFFFu)), hy41_gr_bf2f((ushort)(wv.s0 & 0xFFFFu)), acc);
        acc = fma(hy41_gr_bf2f((ushort)(xv.s0 >> 16)),     hy41_gr_bf2f((ushort)(wv.s0 >> 16)),     acc);
        acc = fma(hy41_gr_bf2f((ushort)(xv.s1 & 0xFFFFu)), hy41_gr_bf2f((ushort)(wv.s1 & 0xFFFFu)), acc);
        acc = fma(hy41_gr_bf2f((ushort)(xv.s1 >> 16)),     hy41_gr_bf2f((ushort)(wv.s1 >> 16)),     acc);
        acc = fma(hy41_gr_bf2f((ushort)(xv.s2 & 0xFFFFu)), hy41_gr_bf2f((ushort)(wv.s2 & 0xFFFFu)), acc);
        acc = fma(hy41_gr_bf2f((ushort)(xv.s2 >> 16)),     hy41_gr_bf2f((ushort)(wv.s2 >> 16)),     acc);
        acc = fma(hy41_gr_bf2f((ushort)(xv.s3 & 0xFFFFu)), hy41_gr_bf2f((ushort)(wv.s3 & 0xFFFFu)), acc);
        acc = fma(hy41_gr_bf2f((ushort)(xv.s3 >> 16)),     hy41_gr_bf2f((ushort)(wv.s3 >> 16)),     acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) {
        const float p = hy41_gr_sigmoid_f(acc);
        const size_t idx = (size_t)m * (size_t)E + (size_t)e;
        probs_out[idx] = p;
        scores_out[idx] = p + e_bias[e];
    }
}

// ------------------------------------------------------------------------------------------------------------
// 4. Parallel subgroup top-K selection from router probs/scores [M, E] (E <= 512).
//    Grid: (M, 1, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_router_topk_from_logits_f32(const global float* probs,
                                             const global float* scores,
                                             global int* topk_ids,
                                             global float* topk_weights,
                                             const int E, const int top_k,
                                             const float route_scale, const int norm_topk) {
    const int row = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    local float sc_sh[512];
    local float pr_sh[512];
    local float sg_val[8];
    local int sg_idx[8];

    const global float* pr = probs + (size_t)row * (size_t)E;
    const global float* sc = scores + (size_t)row * (size_t)E;
    for (int e = lid; e < E; e += 128) {
        pr_sh[e] = pr[e];
        sc_sh[e] = sc[e];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    local int sel_id[16];
    local float sel_w[16];
    local float wsum_sh;
    if (lid == 0) wsum_sh = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 0; k < top_k; ++k) {
        float best_s = -1e30f;
        int best_e = E;
        for (int e = lid; e < E; e += 128) {
            const float s = sc_sh[e];
            if (s > best_s || (s == best_s && e < best_e)) {
                best_s = s;
                best_e = e;
            }
        }
        const float smax = sub_group_reduce_max(best_s);
        const int cand = (best_s == smax) ? best_e : E;
        const int smin_e = sub_group_reduce_min(cand);
        if (lane == 0) {
            sg_val[sg] = smax;
            sg_idx[sg] = smin_e;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float gmax = -1e30f;
            int ge = 0;
            for (int i = 0; i < 8; ++i) {
                if (sg_val[i] > gmax || (sg_val[i] == gmax && sg_idx[i] < ge)) {
                    gmax = sg_val[i];
                    ge = sg_idx[i];
                }
            }
            sel_id[k] = ge;
            sel_w[k] = pr_sh[ge];
            wsum_sh += pr_sh[ge];
            sc_sh[ge] = -1e30f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid < top_k) {
        const float denom = norm_topk ? (wsum_sh + 1e-20f) : 1.0f;
        topk_ids[(size_t)row * (size_t)top_k + (size_t)lid] = sel_id[lid];
        topk_weights[(size_t)row * (size_t)top_k + (size_t)lid] = (sel_w[lid] / denom) * route_scale;
    }
}

// ------------------------------------------------------------------------------------------------------------
// 5. Parallel vectorized iHC dot + RMS: 8 WGs per row (one WG per row k of fn[8, 4*H]); WG 0 also writes sq.
//    Grid: (2 * hc_mult, M, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_ihc_dot_f32(const global ushort* streams,
                             const global float* fn,
                             global float* dots_out,
                             const int H, const int hc_mult) {
    const int k = (int)get_group_id(0);
    const int row = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int flat_dim = hc_mult * H;
    const int n_vec = flat_dim >> 3;

    const global uint4* sr4 = (const global uint4*)(streams + (size_t)row * (size_t)flat_dim);
    const global float4* fn4 = (const global float4*)(fn + (size_t)k * (size_t)flat_dim);

    float acc = 0.0f;
    float sq = 0.0f;
    for (int i = lid; i < n_vec; i += 128) {
        const uint4 sv = sr4[i];
        const float4 f0 = fn4[i * 2];
        const float4 f1 = fn4[i * 2 + 1];
        const float v0 = hy41_gr_bf2f((ushort)(sv.s0 & 0xFFFFu));
        const float v1 = hy41_gr_bf2f((ushort)(sv.s0 >> 16));
        const float v2 = hy41_gr_bf2f((ushort)(sv.s1 & 0xFFFFu));
        const float v3 = hy41_gr_bf2f((ushort)(sv.s1 >> 16));
        const float v4 = hy41_gr_bf2f((ushort)(sv.s2 & 0xFFFFu));
        const float v5 = hy41_gr_bf2f((ushort)(sv.s2 >> 16));
        const float v6 = hy41_gr_bf2f((ushort)(sv.s3 & 0xFFFFu));
        const float v7 = hy41_gr_bf2f((ushort)(sv.s3 >> 16));
        acc = fma(v0, f0.s0, acc); acc = fma(v1, f0.s1, acc);
        acc = fma(v2, f0.s2, acc); acc = fma(v3, f0.s3, acc);
        acc = fma(v4, f1.s0, acc); acc = fma(v5, f1.s1, acc);
        acc = fma(v6, f1.s2, acc); acc = fma(v7, f1.s3, acc);
        if (k == 0) {
            sq = fma(v0, v0, sq); sq = fma(v1, v1, sq);
            sq = fma(v2, v2, sq); sq = fma(v3, v3, sq);
            sq = fma(v4, v4, sq); sq = fma(v5, v5, sq);
            sq = fma(v6, v6, sq); sq = fma(v7, v7, sq);
        }
    }
    local float part[8];
    local float part_sq[8];
    acc = sub_group_reduce_add(acc);
    if (k == 0) sq = sub_group_reduce_add(sq);
    if (lane == 0) {
        part[sg] = acc;
        if (k == 0) part_sq[sg] = sq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float dtot = 0.0f;
        for (int i = 0; i < 8; ++i) dtot += part[i];
        const int stride = 2 * hc_mult + 1;
        dots_out[(size_t)row * (size_t)stride + (size_t)k] = dtot;
        if (k == 0) {
            float stot = 0.0f;
            for (int i = 0; i < 8; ++i) stot += part_sq[i];
            dots_out[(size_t)row * (size_t)stride + (size_t)(2 * hc_mult)] = stot;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// 6. Parallel iHC collapse apply: computes pre_w/post_w from dots_out and collapses streams -> collapsed_out.
//    Grid: (ceil(H / 128), M, 1), Local: (128, 1, 1).
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void hy41_ihc_apply_bf16(const global ushort* streams,
                                const global float* dots_in,
                                const global float* base,
                                const global float* scale,
                                global float* post_out,
                                global ushort* collapsed_out,
                                const int H, const int hc_mult,
                                const float norm_eps, const float hc_eps, const float hc_mag) {
    const int j = (int)get_global_id(0);
    const int row = (int)get_group_id(1);
    if (j >= H) return;
    const int flat_dim = hc_mult * H;
    const int stride = 2 * hc_mult + 1;
    const global float* dr = dots_in + (size_t)row * (size_t)stride;
    const float r = rsqrt(dr[2 * hc_mult] / (float)flat_dim + norm_eps);

    float pre_w[4];
    for (int s = 0; s < hc_mult; ++s) {
        pre_w[s] = hy41_gr_sigmoid_f(dr[s] * r * scale[0] + base[s]) + hc_eps;
    }
    if (j < hc_mult) {
        const float pw = hc_mag * hy41_gr_sigmoid_f(dr[hc_mult + j] * r * scale[1] + base[hc_mult + j]) + hc_eps;
        post_out[(size_t)row * (size_t)hc_mult + (size_t)j] = pw;
    }
    const global ushort* sr = streams + (size_t)row * (size_t)flat_dim;
    float acc = 0.0f;
    for (int s = 0; s < hc_mult; ++s) {
        acc = fma(pre_w[s], hy41_gr_bf2f(sr[(size_t)s * (size_t)H + (size_t)j]), acc);
    }
    collapsed_out[(size_t)row * (size_t)H + (size_t)j] = hy41_gr_f2bf(acc);
}
