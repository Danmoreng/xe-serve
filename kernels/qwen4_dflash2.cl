#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
// Qwen4-35B-A3B DFlash-2 drafter kernels (RadixArk/Qwen4-35B-A3B-Dflash2, DFlash2DraftModel, BF16).
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V.
// Only the Qwen4-specific pieces live here: target-feature tap gather, causal GQA block attention
// (split-KV + merge), the anchor-reading copies of the block QKV RoPE and candidate edge scorer, the
// top-16 candidate pick and the compact draft head row gather. Norms, grouped conv and the context K/V
// store reuse qwen3_dflash2.cl (same DFlash2DraftModel math, head_dim 128, plain-w RMSNorm).
//
// propose() is replayed as a recorded command list, so per-step values cannot be by-value kernel
// arguments. anchor = {anchor_pos, anchor_tok} is a device int[2] that the step's first H2D copy writes.

inline ushort q4df_f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}
inline float q4df_bf16(ushort b) {
    return as_float(((uint)b) << 16);
}
inline float8 q4df_unpack8(uint4 p) {
    return (float8)(
        as_float((p.x & 0xFFFFu) << 16), as_float(p.x & 0xFFFF0000u),
        as_float((p.y & 0xFFFFu) << 16), as_float(p.y & 0xFFFF0000u),
        as_float((p.z & 0xFFFFu) << 16), as_float(p.z & 0xFFFF0000u),
        as_float((p.w & 0xFFFFu) << 16), as_float(p.w & 0xFFFF0000u));
}
inline float q4df_dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}
// acc + a.s0*b.s0 + ... + a.s7*b.s7 as 8 sequential fma, s0 first.
inline float q4df_fma8(float8 a, float8 b, float acc) {
    acc = fma(a.s0, b.s0, acc); acc = fma(a.s1, b.s1, acc); acc = fma(a.s2, b.s2, acc); acc = fma(a.s3, b.s3, acc);
    acc = fma(a.s4, b.s4, acc); acc = fma(a.s5, b.s5, acc); acc = fma(a.s6, b.s6, acc); acc = fma(a.s7, b.s7, acc);
    return acc;
}

// 1. Target-feature tap gather: taps [n_taps][tap_rows][H] -> out [n_rows][n_taps * H] (row r = tap row r0 + r).
//    The engine copies d_mixed_ (HC-mixed attention input of layer L+1) into tap slot j for target layer L.
//    Grid: (ceil(n_taps * H / 8 / 64), n_rows, 1), Local: (64, 1, 1); each work-item moves 8 BF16 (16 B).
kernel void q4df_taps_gather_bf16(
    global const ushort* restrict taps,
    global ushort*       restrict out,
    const int H,
    const int n_taps,
    const int tap_rows,
    const int r0
) {
    const int r = (int)get_group_id(1);
    const int i8 = (int)get_global_id(0);
    const int row_chunks = (n_taps * H) >> 3;
    if (i8 >= row_chunks) return;
    const int col = i8 << 3;
    const int t = col / H;
    const int c = col - t * H;
    global const uint4* src = (global const uint4*)(taps + ((long)t * tap_rows + (r0 + r)) * H + c);
    global uint4* dst = (global uint4*)(out + (long)r * n_taps * H + col);
    *dst = *src;
}

// 2. Sliding-window block attention, split over keys (flash-decode style partials).
//    Block row b sits at position p = anchor_pos + b. Keys: context positions [max(0, p - window + 1), anchor_pos)
//    from the ring (slot = pos % ring_cap), then block rows j < (causal ? b + 1 : B).
//    q: [B, Hq, 128]; k_ctx/v_ctx: [ring_cap, Hkv, 128]; k_blk/v_blk: [B, Hkv, 128] (all BF16).
//    part_o: [B, Hq, S, 128] FP32 (unnormalized); part_ml: [B, Hq, S, 2] FP32 (running max, sum).
//    Grid: (Hkv, B, S), Local: (16 * G, 1, 1) with G = Hq / Hkv <= 16: one subgroup per query head of the group.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_block_attn_split_bf16(
    global const ushort* restrict q,
    global const ushort* restrict k_ctx,
    global const ushort* restrict v_ctx,
    global const ushort* restrict k_blk,
    global const ushort* restrict v_blk,
    global float*        restrict part_o,
    global float*        restrict part_ml,
    global const int*    restrict anchor,  // [2] {anchor_pos, anchor_tok}
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    const int causal,
    const float scale
) {
    const int hkv  = (int)get_group_id(0);
    const int b    = (int)get_group_id(1);
    const int s    = (int)get_group_id(2);
    const int S    = (int)get_num_groups(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    const int hq   = hkv * G + sg;

    const int anchor_pos = anchor[0];
    const int p     = anchor_pos + b;
    const int c_lo  = max(0, p - (window - 1));
    const int n_ctx = anchor_pos - c_lo;
    const int n_blk = causal ? (b + 1) : B;
    const int n_tot = n_ctx + n_blk;
    const int chunk = (n_tot + S - 1) / S;
    const int t0    = s * chunk;
    const int t1    = min(n_tot, t0 + chunk);

    const float8 qv = q4df_unpack8(((global const uint4*)(q + ((long)b * Hq + hq) * 128))[lane]);
    float m = -FLT_MAX;
    float l = 0.0f;
    float8 o = (float8)(0.0f);
    for (int t = t0; t < t1; ++t) {
        global const ushort* kr;
        global const ushort* vr;
        if (t < n_ctx) {
            const long slot = (long)((c_lo + t) % ring_cap);
            kr = k_ctx + (slot * Hkv + hkv) * 128;
            vr = v_ctx + (slot * Hkv + hkv) * 128;
        } else {
            const long j = (long)(t - n_ctx);
            kr = k_blk + (j * Hkv + hkv) * 128;
            vr = v_blk + (j * Hkv + hkv) * 128;
        }
        const float8 kv = q4df_unpack8(((global const uint4*)kr)[lane]);
        const float sc = sub_group_reduce_add(q4df_dot8(qv, kv)) * scale;
        const float m_new = fmax(m, sc);
        const float corr = exp(m - m_new);
        const float pw = exp(sc - m_new);
        const float8 vv = q4df_unpack8(((global const uint4*)vr)[lane]);
        l = l * corr + pw;
        o = o * corr + vv * pw;
        m = m_new;
    }
    const long base = (long)(b * Hq + hq) * S + s;
    ((global float8*)(part_o + base * 128))[lane] = o;
    if (lane == 0) {
        part_ml[base * 2]     = m;
        part_ml[base * 2 + 1] = l;
    }
}

// 3. Merge S key-split partials -> attn_out [B, Hq * 128] BF16 (o_proj input layout).
//    Grid: (Hq, B, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_attn_merge_bf16(
    global const float* restrict part_o,
    global const float* restrict part_ml,
    global ushort*      restrict out,
    const int Hq,
    const int S
) {
    const int hq   = (int)get_group_id(0);
    const int b    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const long base = (long)(b * Hq + hq) * S;
    float mx = -FLT_MAX;
    for (int s = 0; s < S; ++s) {
        if (part_ml[(base + s) * 2 + 1] > 0.0f) mx = fmax(mx, part_ml[(base + s) * 2]);
    }
    float sum = 0.0f;
    float8 acc = (float8)(0.0f);
    for (int s = 0; s < S; ++s) {
        const float ls = part_ml[(base + s) * 2 + 1];
        if (ls > 0.0f) {
            const float w = exp(part_ml[(base + s) * 2] - mx);
            sum += ls * w;
            acc += ((global const float8*)(part_o + (base + s) * 128))[lane] * w;
        }
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    acc *= inv;
    global ushort* dst = out + ((long)b * Hq + hq) * 128 + lane * 8;
    dst[0] = q4df_f32_to_bf16(acc.s0);
    dst[1] = q4df_f32_to_bf16(acc.s1);
    dst[2] = q4df_f32_to_bf16(acc.s2);
    dst[3] = q4df_f32_to_bf16(acc.s3);
    dst[4] = q4df_f32_to_bf16(acc.s4);
    dst[5] = q4df_f32_to_bf16(acc.s5);
    dst[6] = q4df_f32_to_bf16(acc.s6);
    dst[7] = q4df_f32_to_bf16(acc.s7);
}

// 4. Block QKV split + plain Q/K RMSNorm + full 128-dim NeoX RoPE (scratch K/V only).
//    qwen3_dflash2.cl dflash2_qkv_norm_rope_bf16 with anchor_pos read from anchor[0]; same expressions in the
//    same order. qkv_in layout: [B, (Hq + 2*Hkv) * 128]. Grid: (Hq + Hkv, B, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_qkv_norm_rope_bf16(
    global const ushort* restrict qkv_in,   // [B, (Hq + 2*Hkv)*128]
    global const ushort* restrict q_norm_w, // [128] (plain w)
    global const ushort* restrict k_norm_w, // [128] (plain w)
    global const float*  restrict inv_freq, // [64]
    global ushort*       restrict q_out,    // [B, Hq, 128]
    global ushort*       restrict kb_out,   // [B, Hkv, 128]
    global ushort*       restrict vb_out,   // [B, Hkv, 128]
    global const int*    restrict anchor,   // [2] {anchor_pos, anchor_tok}
    const int Hq,
    const int Hkv,
    const float eps
) {
    int h    = (int)get_group_id(0);
    int b    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[4];

    int pos = anchor[0] + b;
    long row_stride = (long)(Hq + 2 * Hkv) * 128;
    global const ushort* row = qkv_in + (long)b * row_stride;

    int is_q = (h < Hq);
    int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 128) : (row + (long)(Hq + hk) * 128);
    global const ushort* nw  = is_q ? q_norm_w : k_norm_w;

    float x0 = q4df_bf16(src[lid]);
    float x1 = q4df_bf16(src[lid + 64]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    x0 = q4df_bf16(q4df_f32_to_bf16(x0 * inv_r * q4df_bf16(nw[lid])));
    x1 = q4df_bf16(q4df_f32_to_bf16(x1 * inv_r * q4df_bf16(nw[lid + 64])));

    float angle = (float)pos * inv_freq[lid];
    float cs = cos(angle);
    float sn = sin(angle);
    float y0 = fma(x0, cs, -x1 * sn);
    float y1 = fma(x1, cs,  x0 * sn);

    if (is_q) {
        long qo = ((long)b * Hq + h) * 128;
        q_out[qo + lid]      = q4df_f32_to_bf16(y0);
        q_out[qo + lid + 64] = q4df_f32_to_bf16(y1);
    } else {
        long ko = ((long)b * Hkv + hk) * 128;
        kb_out[ko + lid]      = q4df_f32_to_bf16(y0);
        kb_out[ko + lid + 64] = q4df_f32_to_bf16(y1);
        global const ushort* vs = row + (long)(Hq + Hkv + hk) * 128;
        vb_out[ko + lid]      = vs[lid];
        vb_out[ko + lid + 64] = vs[lid + 64];
    }
}

// 5. CandidateSelector edge scorer, all K steps x top_k predecessors x top_k successors in one launch.
//    qwen3_dflash2.cl dflash2_score_all_edges_f32 with anchor_tok read from anchor[1]; same products and the
//    same fma order. Grid: (K, top_k, 1), Local: (16, 1, 1) [1 subgroup = 16 lanes x 16 dims = rank 256]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_score_all_edges_f32(
    global const ushort* restrict pred_cb,      // [V, 256] BF16
    global const ushort* restrict succ_cb,      // [V, 256] BF16
    global const ushort* restrict hidden_proj,  // [K, 256] BF16
    global const int*    restrict cand_ids,     // [K, top_k]
    global const float*  restrict unary_logits, // [K, top_k]
    global float*        restrict scores_out,   // [K, top_k, top_k]
    global const int*    restrict anchor,       // [2] {anchor_pos, anchor_tok}
    const int top_k
) {
    const int step = (int)get_group_id(0);
    const int p    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (step == 0 && p > 0) return;

    const int prev_tok = (step == 0) ? anchor[1] : cand_ids[(step - 1) * top_k + p];
    global const uint4* pp = (global const uint4*)(pred_cb + (long)prev_tok * 256);
    global const uint4* hp = (global const uint4*)(hidden_proj + (long)step * 256);
    const float8 q0 = q4df_unpack8(pp[lane]) * q4df_unpack8(hp[lane]);
    const float8 q1 = q4df_unpack8(pp[16 + lane]) * q4df_unpack8(hp[16 + lane]);

    const long out_base = ((long)step * top_k + p) * top_k;
    for (int c = 0; c < top_k; ++c) {
        const int cid = cand_ids[step * top_k + c];
        global const uint4* sp = (global const uint4*)(succ_cb + (long)cid * 256);
        const float dot = q4df_fma8(q1, q4df_unpack8(sp[16 + lane]), q4df_fma8(q0, q4df_unpack8(sp[lane]), 0.0f));
        const float edge = sub_group_reduce_add(dot);
        if (lane == 0) {
            scores_out[out_base + c] = unary_logits[step * top_k + c] + edge;
        }
    }
}

// =========================================================================
// 6. Exact top-16 in two passes for the candidate selector (selector_top_k <= 16).
//    Same contract as qwen4_topk64_s1/s2: value descending, then index ascending; non-finite logits count
//    as -INF; output slots holding -INF are written as (-INF, 0). Both kernels rank by the same total
//    order, so the first k_out <= 16 entries match qwen4_topk64_s2 bit for bit.
//    A sub-group holds a sorted 16-entry list, entry p in lane p (qwen4_topk64 keeps 4 entries per lane).
//    Comparisons are branch-free (| and &): short-circuit || / && compiles to divergent goto/join.
// =========================================================================
#define Q4DF_TK16_CHUNK 1024  // logits per sub-group in pass 1

inline int q4df_better(const float av, const int ai, const float bv, const int bi) {
    return (av > bv) | ((av == bv) & (ai < bi));
}

// Sorted insertion of the uniform candidate (cv, ci): lane p keeps its entry, takes the candidate, or
// takes entry p - 1. Entry 15 drops out.
inline void q4df_tk16_insert(float* lv, int* li, const float cv, const int ci, const int lane) {
    const float pv = intel_sub_group_shuffle_up(*lv, *lv, 1u);
    const int   pi = intel_sub_group_shuffle_up(*li, *li, 1u);
    const int keep = q4df_better(*lv, *li, cv, ci);
    const int here = (lane == 0) | q4df_better(pv, pi, cv, ci);
    const float nv = here ? cv : pv;
    const int   ni = here ? ci : pi;
    *lv = keep ? *lv : nv;
    *li = keep ? *li : ni;
}

// Offers one unsorted candidate per lane. Each candidate that still beats entry 15 is inserted, in lane
// order; a lane-order walk over the ballot keeps the common case (no candidate qualifies) at one test.
inline void q4df_tk16_offer(float* lv, int* li, float v, const int i, const int lane) {
    v = isfinite(v) ? v : -INFINITY;
    float tv = sub_group_broadcast(*lv, 15);
    int   ti = sub_group_broadcast(*li, 15);
    uint m = sub_group_ballot(q4df_better(v, i, tv, ti)).x;
    while (m != 0u) {
        const uint src = ctz(m);
        m &= m - 1u;
        const float cv = sub_group_shuffle(v, src);
        const int   ci = sub_group_shuffle(i, src);
        if (q4df_better(cv, ci, tv, ti)) {
            q4df_tk16_insert(lv, li, cv, ci, lane);
            tv = sub_group_broadcast(*lv, 15);
            ti = sub_group_broadcast(*li, 15);
        }
    }
}

// One half-cleaner stage of the descending bitonic merge over lanes: partner lane ^ d. The lower lane of
// each pair keeps the better entry, the upper lane the other. Equal pairs are identical (-INF, INT_MAX)
// fillers, so swapping them changes nothing.
inline void q4df_tk16_half_clean(float* v, int* ix, const int d, const int lane) {
    const float ov = sub_group_shuffle_xor(*v, (uint)d);
    const int   oi = sub_group_shuffle_xor(*ix, (uint)d);
    const int take = ((lane & d) == 0) == q4df_better(ov, oi, *v, *ix);
    *v  = take ? ov : *v;
    *ix = take ? oi : *ix;
}

// Top 16 of the sorted list (av, ai) and a sorted list B given reversed (lane p holds B[15 - p]):
// A[p] vs B[15 - p] leaves the top 16 as a bitonic sequence, then 4 half-cleaner stages sort it.
inline void q4df_tk16_merge_rev(float* av, int* ai, const float rv, const int ri, const int lane) {
    const int take = q4df_better(rv, ri, *av, *ai);
    *av = take ? rv : *av;
    *ai = take ? ri : *ai;
    q4df_tk16_half_clean(av, ai, 8, lane);
    q4df_tk16_half_clean(av, ai, 4, lane);
    q4df_tk16_half_clean(av, ai, 2, lane);
    q4df_tk16_half_clean(av, ai, 1, lane);
}

inline float4 q4df_load4(global const float* row, const int i0, const int V) {
    if (i0 + 3 < V) return vload4(0, row + i0);
    float4 r = (float4)(-INFINITY);
    if (i0 + 0 < V) r.s0 = row[i0 + 0];
    if (i0 + 1 < V) r.s1 = row[i0 + 1];
    if (i0 + 2 < V) r.s2 = row[i0 + 2];
    return r;
}

// Pass 1: top-16 of each Q4DF_TK16_CHUNK-logit chunk, one sub-group per chunk. In 64-logit group g lane l
// reads logits g + 4 l .. g + 4 l + 3; three groups are in flight. Grid: (ceil(n_chunks / 4), M, 1),
// Local: (64, 1, 1). part: [M, n_chunks, 16], each list sorted.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_topk16_s1(
    global const float* restrict logits,   // [M, V]
    global float*       restrict part_val, // [M, n_chunks * 16]
    global int*         restrict part_idx, // [M, n_chunks * 16]
    const int V,
    const int n_chunks
) {
    const int lane  = (int)get_sub_group_local_id();
    const int chunk = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m     = (int)get_group_id(1);
    if (chunk >= n_chunks) return;
    global const float* row = logits + (long)m * V;
    const int i_base = chunk * Q4DF_TK16_CHUNK + 4 * lane;

    float lv = -INFINITY;
    int   li = INT_MAX;
    float4 n0 = q4df_load4(row, i_base,       V);
    float4 n1 = q4df_load4(row, i_base + 64,  V);
    float4 n2 = q4df_load4(row, i_base + 128, V);
    #pragma unroll 1
    for (int g = 0; g < Q4DF_TK16_CHUNK / 64; ++g) {
        const int i0 = i_base + 64 * g;
        const float4 x = n0;
        n0 = n1;
        n1 = n2;
        if (g + 3 < Q4DF_TK16_CHUNK / 64) n2 = q4df_load4(row, i0 + 192, V);
        q4df_tk16_offer(&lv, &li, x.s0, i0 + 0, lane);
        q4df_tk16_offer(&lv, &li, x.s1, i0 + 1, lane);
        q4df_tk16_offer(&lv, &li, x.s2, i0 + 2, lane);
        q4df_tk16_offer(&lv, &li, x.s3, i0 + 3, lane);
    }
    const long o = ((long)m * n_chunks + chunk) * 16 + lane;
    part_val[o] = lv;
    part_idx[o] = li;
}

// Pass 2: merges one row's chunk lists (SG s takes chunks s, s+16, ... with 8 loads in flight, then a
// 4-level SLM tree) and writes the first k_out <= 16 entries. Lists are read reversed for the merge; a
// list whose best entry cannot beat entry 15 is skipped. Grid: (1, M, 1), Local: (256, 1, 1). out: [M, k_out].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_topk16_s2(
    global const float* restrict part_val, // [M, n_chunks * 16]
    global const int*   restrict part_idx, // [M, n_chunks * 16]
    global float*       restrict out_val,  // [M, k_out]
    global int*         restrict out_idx,  // [M, k_out]
    const int n_chunks,
    const int k_out
) {
    local float s_v[8][16];
    local int   s_i[8][16];
    const int lane = (int)get_sub_group_local_id();
    const int sg   = (int)get_sub_group_id();
    const int m    = (int)get_group_id(1);
    global const float* pv = part_val + (long)m * n_chunks * 16 + (15 - lane);
    global const int*   pi = part_idx + (long)m * n_chunks * 16 + (15 - lane);

    float lv = -INFINITY;
    int   li = INT_MAX;
    for (int c0 = sg; c0 < n_chunks; c0 += 16 * 8) {
        float bv[8];
        int   bi[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int c = c0 + 16 * r;
            bv[r] = (c < n_chunks) ? pv[(long)c * 16] : -INFINITY;
            bi[r] = (c < n_chunks) ? pi[(long)c * 16] : INT_MAX;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (q4df_better(sub_group_broadcast(bv[r], 15), sub_group_broadcast(bi[r], 15),
                            sub_group_broadcast(lv, 15), sub_group_broadcast(li, 15))) {
                q4df_tk16_merge_rev(&lv, &li, bv[r], bi[r], lane);
            }
        }
    }
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            s_v[sg >> 1][lane] = lv;
            s_i[sg >> 1][lane] = li;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            q4df_tk16_merge_rev(&lv, &li, s_v[src][15 - lane], s_i[src][15 - lane], lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (sg == 0 && lane < k_out) {
        out_val[(long)m * k_out + lane] = lv;
        out_idx[(long)m * k_out + lane] = (lv > -INFINITY) ? li : 0;
    }
}

// 7. Compact draft head row gather (XE_DFLASH_COMPACT_V / --dflash-vocab-map): copy n INT8 lm-head rows into
//    compact head slots. pairs [n][2] = {slot, id}. Row id < split comes from w0/sc0 (the target head on this
//    rank), else row id - split of w1/sc1 (the far rows under TP). VNNI [N/16][H/32][8][16] uint32: dword r of
//    k-block kb of row v sits at ((v >> 4) * kb_tot + kb) * 128 + r * 16 + (v & 15), so t = kb * 8 + r walks
//    one row with a stride of 16 dwords. The host passes distinct slots: no two work-groups write one row.
//    Grid: (n, 1, 1), Local: (64, 1, 1)
kernel void q4df_head_gather_rows(
    global const uint*  restrict w0,       // [split/16, H/32, 8, 16]
    global const float* restrict sc0,      // [split]
    global const uint*  restrict w1,       // [(V - split)/16, H/32, 8, 16] (TP far rows; = w0 when unused)
    global const float* restrict sc1,      // [V - split]
    global const int*   restrict pairs,    // [n, 2] {slot, id}
    global uint*        restrict head_w,   // [head_v/16, H/32, 8, 16]
    global float*       restrict head_sc,  // [head_v]
    global int*         restrict head_ids, // [head_v] slot -> token id
    const int split,
    const int kb_tot
) {
    const int i    = (int)get_group_id(0);
    const int slot = pairs[2 * i];
    const int id   = pairs[2 * i + 1];
    const int far  = id >= split;
    const int row  = far ? id - split : id;
    global const uint* src = (far ? w1 : w0) + (long)(row >> 4) * kb_tot * 128 + (row & 15);
    global uint* dst = head_w + (long)(slot >> 4) * kb_tot * 128 + (slot & 15);
    for (int t = (int)get_local_id(0); t < kb_tot * 8; t += (int)get_local_size(0)) {
        dst[(long)t * 16] = src[(long)t * 16];
    }
    if (get_local_id(0) == 0) {
        head_sc[slot]  = far ? sc1[row] : sc0[row];
        head_ids[slot] = id;
    }
}

// =========================================================================
// 8. ingest_context() device-arg & fused INT8 kernels (L0 graph replay for n <= 8).
//    ingest_args = {pos0, r0} is a device int[2] written by the step's H2D copy.
// =========================================================================

// 8a. Target-feature tap gather reading r0 from ingest_args[1] (BF16 fallback graph).
//     Grid: (ceil(n_taps * H / 8 / 64), n_rows, 1), Local: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_taps_gather_dev_bf16(
    global const ushort* restrict taps,
    global ushort*       restrict out,
    global const int*    restrict ingest_args, // [2] {pos0, r0}
    const int H,
    const int n_taps,
    const int tap_rows
) {
    const int r = (int)get_group_id(1);
    const int i8 = (int)get_global_id(0);
    const int row_chunks = (n_taps * H) >> 3;
    if (i8 >= row_chunks) return;
    const int r0 = ingest_args[1];
    const int col = i8 << 3;
    const int t = col / H;
    const int c = col - t * H;
    global const uint4* src = (global const uint4*)(taps + ((long)t * tap_rows + (r0 + r)) * H + c);
    global uint4* dst = (global uint4*)(out + (long)r * n_taps * H + col);
    *dst = *src;
}

// 8b. Context KV K-RMSNorm + Full 128-dim NeoX RoPE + Ring Store reading pos0 from ingest_args[0].
//     Bit-exact with dflash2_ctx_kv_norm_rope_store_bf16.
//     Grid: (Hkv, n_ctx, 1), Local: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_ctx_kv_norm_rope_store_dev_bf16(
    global const ushort* restrict kv_in,       // [n_ctx, 2*Hkv*128]
    global const ushort* restrict k_norm_w,    // [128] (plain w)
    global const float*  restrict inv_freq,    // [64]
    global ushort*       restrict k_cache,     // [ring_cap, Hkv, 128]
    global ushort*       restrict v_cache,     // [ring_cap, Hkv, 128]
    global const int*    restrict ingest_args, // [2] {pos0, r0}
    const int Hkv,
    const int ring_cap,
    const float eps
) {
    const int hk   = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];

    const int pos = ingest_args[0] + m;
    const int slot = pos % ring_cap;
    const long row_stride = (long)2 * Hkv * 128;
    global const ushort* row = kv_in + (long)m * row_stride;
    global const ushort* ks = row + (long)hk * 128;
    global const ushort* vs = row + (long)(Hkv + hk) * 128;

    float x0 = q4df_bf16(ks[lid]);
    float x1 = q4df_bf16(ks[lid + 64]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    x0 = q4df_bf16(q4df_f32_to_bf16(x0 * inv_r * q4df_bf16(k_norm_w[lid])));
    x1 = q4df_bf16(q4df_f32_to_bf16(x1 * inv_r * q4df_bf16(k_norm_w[lid + 64])));

    const float angle = (float)pos * inv_freq[lid];
    const float cs = cos(angle);
    const float sn = sin(angle);
    const float y0 = fma(x0, cs, -x1 * sn);
    const float y1 = fma(x1, cs,  x0 * sn);

    const long dst_off = ((long)slot * Hkv + hk) * 128;
    k_cache[dst_off + lid]      = q4df_f32_to_bf16(y0);
    k_cache[dst_off + lid + 64] = q4df_f32_to_bf16(y1);
    v_cache[dst_off + lid]      = vs[lid];
    v_cache[dst_off + lid + 64] = vs[lid + 64];
}

// 8c. Fused target-feature tap gather + row-wise INT8 activation quant (reads r0 from ingest_args[1]).
//     Bit-exact with q4df_taps_gather_bf16 + qwen4_actq8_rows; skips d_ctx_in_ global round-trip.
//     H % 128 == 0. Grid: (n_rows, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_taps_gather_actq8_dev(
    global const ushort* restrict taps,        // [n_taps, tap_rows, H] BF16
    global char*         restrict X_i8,        // [n_rows, n_taps * H] INT8
    global float*        restrict X_sx,        // [n_rows] FP32
    global const int*    restrict ingest_args, // [2] {pos0, r0}
    const int H,
    const int n_taps,
    const int tap_rows
) {
    local float s_max[16];
    const int r       = (int)get_group_id(0);
    const int lid     = (int)get_local_id(0);
    const int sg      = lid >> 4;
    const int lane    = lid & 15;
    const int tap_row = ingest_args[1] + r;

    float lmax = 0.0f;
    for (int t = 0; t < n_taps; ++t) {
        global const ushort* src = taps + ((long)t * tap_rows + tap_row) * H;
        for (int b = sg * 128; b < H; b += 16 * 128) {
            const ushort8 xv = intel_sub_group_block_read_us8(src + b);
            #pragma unroll
            for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(q4df_bf16(xv[j])));
        }
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[r] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    global char* dst = X_i8 + (long)r * n_taps * H;
    for (int t = 0; t < n_taps; ++t) {
        global const ushort* src = taps + ((long)t * tap_rows + tap_row) * H;
        global char* dr = dst + (long)t * H;
        for (int b = sg * 128; b < H; b += 16 * 128) {
            const ushort8 xv = intel_sub_group_block_read_us8(src + b);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dr[b + j * 16 + lane] = (char)(int)rint(clamp(q4df_bf16(xv[j]) * inv_s, -127.0f, 127.0f));
            }
        }
    }
}

// 8d. Fused plain RMSNorm + row-wise INT8 activation quant (quantizes d_ctx_norm_ once for all 5 kv_i8 layers).
//     Bit-exact with dflash2_rmsnorm_plain_bf16 + qwen4_actq8_rows.
//     Grid: (M, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_rmsnorm_actq8(
    global const ushort* restrict x,    // [M, H] BF16
    global const ushort* restrict w,    // [H] BF16 (plain w)
    global char*         restrict X_i8, // [M, H] INT8
    global float*        restrict X_sx, // [M] FP32
    const int H,
    const float eps
) {
    local float s_sum[16];
    local float s_max[16];
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    global const ushort* xr = x + (long)m * H;
    global char* dr = X_i8 + (long)m * H;

    if (H == 2048) {
        float vals[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = q4df_bf16(xr[lid + k * 256]);
            vals[k] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) s_sum[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float t = sub_group_reduce_add(s_sum[lane]);
            if (lane == 0) s_sum[0] = rsqrt(t / 2048.0f + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_rms = s_sum[0];

        float lmax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float y = q4df_bf16(q4df_f32_to_bf16(vals[k] * inv_rms * q4df_bf16(w[lid + k * 256])));
            vals[k] = y;
            lmax = fmax(lmax, fabs(y));
        }
        lmax = sub_group_reduce_max(lmax);
        if (lane == 0) s_max[sg] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        float amax = s_max[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
        amax = fmax(amax, 1e-12f);
        if (lid == 0) X_sx[m] = amax / 127.0f;
        const float inv_s = 127.0f / amax;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dr[lid + k * 256] = (char)(int)rint(clamp(vals[k] * inv_s, -127.0f, 127.0f));
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        const float v = q4df_bf16(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) s_sum[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = s_sum[0];

    float lmax = 0.0f;
    for (int i = lid; i < H; i += 256) {
        const float y = q4df_bf16(q4df_f32_to_bf16(q4df_bf16(xr[i]) * inv_rms * q4df_bf16(w[i])));
        lmax = fmax(lmax, fabs(y));
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[m] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    for (int i = lid; i < H; i += 256) {
        const float y = q4df_bf16(q4df_f32_to_bf16(q4df_bf16(xr[i]) * inv_rms * q4df_bf16(w[i])));
        dr[i] = (char)(int)rint(clamp(y * inv_s, -127.0f, 127.0f));
    }
}

// =========================================================================
// 9. Fused propose() layer-body kernels (eliminates 30 launches + all 20 k_actq8_).
//    Every kernel rounds its intermediate to BF16 before quantizing/adding, so outputs
//    are bit-for-bit identical to the unfused sequence.
// =========================================================================

// 9a. Fused grouped causal conv (side=0, pre) + row-wise INT8 activation quant.
//     Eliminates 10 launches and d_conv_out_ traffic per propose().
//     Grid: (B, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_gconv_pre_actq8(
    global const ushort* restrict x,     // [B, H] BF16
    global const ushort* restrict coeff, // [B, 2, 2, G] BF16
    global const ushort* restrict base,  // [2, 2, H] BF16
    global char*         restrict X_i8,  // [B, H] INT8
    global float*        restrict X_sx,  // [B] FP32
    const int H,
    const int group_size
) {
    local float s_max[16];
    const int p    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int G    = H / group_size;
    global const ushort* xp = x + (long)p * H;
    global const ushort* xm = (p >= 1) ? (x + (long)(p - 1) * H) : xp;
    global const ushort* d0_row = coeff + ((long)p * 4 + 0) * G;
    global const ushort* d1_row = coeff + ((long)p * 4 + 1) * G;
    global char* dr = X_i8 + (long)p * H;

    if (H == 2048) {
        float yv[8];
        float lmax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = lid + k * 256;
            const int g = c / group_size;
            const float c0 = q4df_bf16(base[c]) + q4df_bf16(d0_row[g]);
            float acc = c0 * q4df_bf16(xp[c]);
            if (p >= 1) {
                const float c1 = q4df_bf16(base[2048 + c]) + q4df_bf16(d1_row[g]);
                acc = fma(c1, q4df_bf16(xm[c]), acc);
            }
            const float y = q4df_bf16(q4df_f32_to_bf16(acc));
            yv[k] = y;
            lmax = fmax(lmax, fabs(y));
        }
        lmax = sub_group_reduce_max(lmax);
        if (lane == 0) s_max[sg] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        float amax = s_max[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
        amax = fmax(amax, 1e-12f);
        if (lid == 0) X_sx[p] = amax / 127.0f;
        const float inv_s = 127.0f / amax;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dr[lid + k * 256] = (char)(int)rint(clamp(yv[k] * inv_s, -127.0f, 127.0f));
        }
        return;
    }

    float lmax = 0.0f;
    for (int c = lid; c < H; c += 256) {
        const int g = c / group_size;
        const float c0 = q4df_bf16(base[c]) + q4df_bf16(d0_row[g]);
        float acc = c0 * q4df_bf16(xp[c]);
        if (p >= 1) {
            const float c1 = q4df_bf16(base[H + c]) + q4df_bf16(d1_row[g]);
            acc = fma(c1, q4df_bf16(xm[c]), acc);
        }
        const float y = q4df_bf16(q4df_f32_to_bf16(acc));
        lmax = fmax(lmax, fabs(y));
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[p] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    for (int c = lid; c < H; c += 256) {
        const int g = c / group_size;
        const float c0 = q4df_bf16(base[c]) + q4df_bf16(d0_row[g]);
        float acc = c0 * q4df_bf16(xp[c]);
        if (p >= 1) {
            const float c1 = q4df_bf16(base[H + c]) + q4df_bf16(d1_row[g]);
            acc = fma(c1, q4df_bf16(xm[c]), acc);
        }
        const float y = q4df_bf16(q4df_f32_to_bf16(acc));
        dr[c] = (char)(int)rint(clamp(y * inv_s, -127.0f, 127.0f));
    }
}

inline ushort q4df_silu_mul_elem(const ushort gb, const ushort ub, float* lmax) {
    const float g = q4df_bf16(gb);
    const float u = q4df_bf16(ub);
    const float s = g / (1.0f + exp(-g));
    const ushort yb = q4df_f32_to_bf16(s * u);
    *lmax = fmax(*lmax, fabs(q4df_bf16(yb)));
    return yb;
}

inline ushort8 q4df_silu_mul_us8(const ushort8 gv, const ushort8 uv, float* lmax) {
    ushort8 y;
    y.s0 = q4df_silu_mul_elem(gv.s0, uv.s0, lmax);
    y.s1 = q4df_silu_mul_elem(gv.s1, uv.s1, lmax);
    y.s2 = q4df_silu_mul_elem(gv.s2, uv.s2, lmax);
    y.s3 = q4df_silu_mul_elem(gv.s3, uv.s3, lmax);
    y.s4 = q4df_silu_mul_elem(gv.s4, uv.s4, lmax);
    y.s5 = q4df_silu_mul_elem(gv.s5, uv.s5, lmax);
    y.s6 = q4df_silu_mul_elem(gv.s6, uv.s6, lmax);
    y.s7 = q4df_silu_mul_elem(gv.s7, uv.s7, lmax);
    return y;
}

inline void q4df_store_q8_us8(global char* dr, const int b, const int lane, const ushort8 y, const float inv_s) {
    dr[b + 0 * 16 + lane] = (char)(int)rint(clamp(q4df_bf16(y.s0) * inv_s, -127.0f, 127.0f));
    dr[b + 1 * 16 + lane] = (char)(int)rint(clamp(q4df_bf16(y.s1) * inv_s, -127.0f, 127.0f));
    dr[b + 2 * 16 + lane] = (char)(int)rint(clamp(q4df_bf16(y.s2) * inv_s, -127.0f, 127.0f));
    dr[b + 3 * 16 + lane] = (char)(int)rint(clamp(q4df_bf16(y.s3) * inv_s, -127.0f, 127.0f));
    dr[b + 4 * 16 + lane] = (char)(int)rint(clamp(q4df_bf16(y.s4) * inv_s, -127.0f, 127.0f));
    dr[b + 5 * 16 + lane] = (char)(int)rint(clamp(q4df_bf16(y.s5) * inv_s, -127.0f, 127.0f));
    dr[b + 6 * 16 + lane] = (char)(int)rint(clamp(q4df_bf16(y.s6) * inv_s, -127.0f, 127.0f));
    dr[b + 7 * 16 + lane] = (char)(int)rint(clamp(q4df_bf16(y.s7) * inv_s, -127.0f, 127.0f));
}

// 9b. Fused SwiGLU (silu(gate) * up) + row-wise INT8 activation quant.
//     Eliminates 5 launches and all d_mlp_act_ global reads/writes per propose().
//     I % 128 == 0. Grid: (B, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_silu_mul_actq8(
    global const ushort* restrict in_gu, // [B, 2*I] BF16
    global char*         restrict X_i8,  // [B, I] INT8
    global float*        restrict X_sx,  // [B] FP32
    const int I
) {
    local float s_max[16];
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    global const ushort* row = in_gu + (long)m * (2 * I);
    global char* dr = X_i8 + (long)m * I;

    if (I == 6144) {
        float lmax = 0.0f;
        const int b0 = 0    + sg * 128;
        const int b1 = 2048 + sg * 128;
        const int b2 = 4096 + sg * 128;
        const ushort8 y0 = q4df_silu_mul_us8(intel_sub_group_block_read_us8(row + b0),
                                             intel_sub_group_block_read_us8(row + 6144 + b0), &lmax);
        const ushort8 y1 = q4df_silu_mul_us8(intel_sub_group_block_read_us8(row + b1),
                                             intel_sub_group_block_read_us8(row + 6144 + b1), &lmax);
        const ushort8 y2 = q4df_silu_mul_us8(intel_sub_group_block_read_us8(row + b2),
                                             intel_sub_group_block_read_us8(row + 6144 + b2), &lmax);
        lmax = sub_group_reduce_max(lmax);
        if (lane == 0) s_max[sg] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        float amax = s_max[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
        amax = fmax(amax, 1e-12f);
        if (lid == 0) X_sx[m] = amax / 127.0f;
        const float inv_s = 127.0f / amax;

        q4df_store_q8_us8(dr, b0, lane, y0, inv_s);
        q4df_store_q8_us8(dr, b1, lane, y1, inv_s);
        q4df_store_q8_us8(dr, b2, lane, y2, inv_s);
        return;
    }

    float lmax = 0.0f;
    for (int b = sg * 128; b < I; b += 16 * 128) {
        q4df_silu_mul_us8(intel_sub_group_block_read_us8(row + b),
                          intel_sub_group_block_read_us8(row + I + b), &lmax);
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[m] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    for (int b = sg * 128; b < I; b += 16 * 128) {
        float dummy = 0.0f;
        const ushort8 y = q4df_silu_mul_us8(intel_sub_group_block_read_us8(row + b),
                                            intel_sub_group_block_read_us8(row + I + b), &dummy);
        q4df_store_q8_us8(dr, b, lane, y, inv_s);
    }
}

// 9c. Fused attention split merge + row-wise INT8 activation quant (Hq <= 16: one SG per head, 1 WG per row).
//     Eliminates 5 launches and all d_attn_out_ global reads/writes per propose().
//     Bit-exact with q4df_attn_merge_bf16 + qwen4_actq8_rows.
//     Grid: (B, 1, 1), Local: (16 * Hq, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_attn_merge_actq8(
    global const float* restrict part_o,  // [B, Hq, S, 128] FP32
    global const float* restrict part_ml, // [B, Hq, S, 2] FP32
    global char*        restrict X_i8,    // [B, Hq * 128] INT8
    global float*       restrict X_sx,    // [B] FP32
    const int Hq,
    const int S
) {
    local float s_max[16];
    const int b    = (int)get_group_id(0);
    const int hq   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const long base = (long)(b * Hq + hq) * S;

    float mx = -FLT_MAX;
    for (int s = 0; s < S; ++s) {
        if (part_ml[(base + s) * 2 + 1] > 0.0f) mx = fmax(mx, part_ml[(base + s) * 2]);
    }
    float sum = 0.0f;
    float8 acc = (float8)(0.0f);
    for (int s = 0; s < S; ++s) {
        const float ls = part_ml[(base + s) * 2 + 1];
        if (ls > 0.0f) {
            const float w = exp(part_ml[(base + s) * 2] - mx);
            sum += ls * w;
            acc += ((global const float8*)(part_o + (base + s) * 128))[lane] * w;
        }
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    acc *= inv;

    const float8 fv = (float8)(
        q4df_bf16(q4df_f32_to_bf16(acc.s0)), q4df_bf16(q4df_f32_to_bf16(acc.s1)),
        q4df_bf16(q4df_f32_to_bf16(acc.s2)), q4df_bf16(q4df_f32_to_bf16(acc.s3)),
        q4df_bf16(q4df_f32_to_bf16(acc.s4)), q4df_bf16(q4df_f32_to_bf16(acc.s5)),
        q4df_bf16(q4df_f32_to_bf16(acc.s6)), q4df_bf16(q4df_f32_to_bf16(acc.s7)));
    float lmax = fmax(fmax(fmax(fabs(fv.s0), fabs(fv.s1)), fmax(fabs(fv.s2), fabs(fv.s3))),
                      fmax(fmax(fabs(fv.s4), fabs(fv.s5)), fmax(fabs(fv.s6), fabs(fv.s7))));
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[hq] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);

    float amax = s_max[0];
    for (int i = 1; i < Hq; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (hq == 0 && lane == 0) X_sx[b] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    const char8 qv = (char8)(
        (char)(int)rint(clamp(fv.s0 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s1 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s2 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s3 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s4 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s5 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s6 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s7 * inv_s, -127.0f, 127.0f)));
    vstore8(qv, 0, X_i8 + ((long)b * Hq + hq) * 128 + lane * 8);
}

// 9d. Fused grouped causal conv (side=1, post) + residual add + plain RMSNorm.
//     Eliminates 10 launches (5 post-attn + 5 post-mlp incl. final norm) per propose().
//     Bit-exact with dflash2_grouped_conv_bf16(side=1) + dflash2_add_rmsnorm_plain_bf16.
//     Grid: (B, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_gconv_post_add_rmsnorm_bf16(
    global const ushort* restrict x,        // [B, H] BF16 (d_o_out_)
    global const ushort* restrict coeff,    // [B, 2, 2, G] BF16
    global const ushort* restrict base,     // [2, 2, H] BF16
    global ushort*       restrict hidden,   // [B, H] BF16 (d_h_, updated in place)
    global const ushort* restrict w,        // [H] BF16 (plain w)
    global ushort*       restrict norm_out, // [B, H] BF16 (d_norm_)
    const int H,
    const int group_size,
    const float eps
) {
    local float sg_sums[16];
    const int p    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int G    = H / group_size;
    global const ushort* xp = x + (long)p * H;
    global const ushort* xm = (p >= 1) ? (x + (long)(p - 1) * H) : xp;
    global const ushort* d0_row = coeff + ((long)p * 4 + 2) * G;
    global const ushort* d1_row = coeff + ((long)p * 4 + 3) * G;
    global ushort* hr   = hidden + (long)p * H;
    global ushort* orow = norm_out + (long)p * H;

    if (H == 2048) {
        float hv[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = lid + k * 256;
            const int g = c / group_size;
            const float c0 = q4df_bf16(base[2 * 2048 + c]) + q4df_bf16(d0_row[g]);
            float acc = c0 * q4df_bf16(xp[c]);
            if (p >= 1) {
                const float c1 = q4df_bf16(base[3 * 2048 + c]) + q4df_bf16(d1_row[g]);
                acc = fma(c1, q4df_bf16(xm[c]), acc);
            }
            const ushort db = q4df_f32_to_bf16(acc);
            const ushort hb = q4df_f32_to_bf16(q4df_bf16(hr[c]) + q4df_bf16(db));
            hr[c] = hb;
            const float v = q4df_bf16(hb);
            hv[k] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / 2048.0f + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_rms = sg_sums[0];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = lid + k * 256;
            orow[c] = q4df_f32_to_bf16(hv[k] * inv_rms * q4df_bf16(w[c]));
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int c = lid; c < H; c += 256) {
        const int g = c / group_size;
        const float c0 = q4df_bf16(base[(long)2 * H + c]) + q4df_bf16(d0_row[g]);
        float acc = c0 * q4df_bf16(xp[c]);
        if (p >= 1) {
            const float c1 = q4df_bf16(base[(long)3 * H + c]) + q4df_bf16(d1_row[g]);
            acc = fma(c1, q4df_bf16(xm[c]), acc);
        }
        const ushort db = q4df_f32_to_bf16(acc);
        const ushort hb = q4df_f32_to_bf16(q4df_bf16(hr[c]) + q4df_bf16(db));
        hr[c] = hb;
        const float v = q4df_bf16(hb);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = sg_sums[0];

    for (int c = lid; c < H; c += 256) {
        orow[c] = q4df_f32_to_bf16(q4df_bf16(hr[c]) * inv_rms * q4df_bf16(w[c]));
    }
}

// =========================================================================
// 10. High-BW 128-GRF Software-Pipelined INT8 VNNI DPAS Projections (M <= 8).
//     Bit-exact with qwen4_i8_vnni_dpas_m8 (exact int32 sums, same FP32 scale order).
//     Replaces strided K-split + unpipelined reads with:
//       - contiguous K-slices per SG (L2 spatial prefetcher lock-on)
//       - 2-stage register-pipelined weight loads (peak ~50 GRFs -> 128-GRF 0-spill)
//       - lockstep X_i8 L1 broadcast across multiple N-blocks per WG
//       - full 64B..256B coalesced output writes (eliminates 32B cache-line ping-pong)
// =========================================================================

// 10a. No-split DPAS for wide N >= 4096 (gate_up: N=12288, K=2048 -> 96 WGs x 8 SGs = 768 SGs).
//      0 SLM, 0 barriers, 8x X_i8 L1 broadcast, 32 contiguous K-iters/SG, 256B writes.
//      Grid: (ceil(N / 128), 1, 1), Local: (128, 1, 1). N % 16 == 0, K % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_dpas_m8_nosplit(
    global const char*  restrict X_i8,   // [M, K] INT8
    global const float* restrict X_sx,   // [M] FP32
    global const uint*  restrict W_vnni, // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,   // [N] FP32
    global ushort*      restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nb   = (int)get_group_id(0) * 8 + sg;
    if (nb * 16 >= N) return;

    const int n_k64 = K >> 6;
    global const uint* w_nb = W_vnni + (long)nb * (K >> 5) * 128;

    int8 acc = (int8)(0);
    if (n_k64 > 0) {
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + 128));
        #pragma unroll 1
        for (int j = 0; j < n_k64 - 1; ++j) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 0), ab);
            const int8 nb0 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 0) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            const int8 nb1 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 1) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
            b0 = nb0;
            b1 = nb1;
        }
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((n_k64 - 1) * 32, 0), ab);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
        }
    }

    const int col = nb * 16 + lane;
    const float wsc = W_sc[col];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            Y[(long)r * N + col] = q4df_f32_to_bf16((float)acc[r] * X_sx[r] * wsc);
        }
    }
}

// 10b. Contiguous split-K8 DPAS with 2 N-blocks per WG (qkv, o_proj, down, fc_w_).
//      2x X_i8 L1 broadcast, 64B full-cache-line writes, 8-way unrolled SLM reduce (8 KiB).
//      Grid: (ceil(N / 32), 1, 1), Local: (256, 1, 1) [16 SGs = 2 nb x 8 ks]. N % 16 == 0, K % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_dpas_m8_ks8(
    global const char*  restrict X_i8,   // [M, K] INT8
    global const float* restrict X_sx,   // [M] FP32
    global const uint*  restrict W_vnni, // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,   // [N] FP32
    global ushort*      restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    local int slm[2][8][8][16];
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int sg_n     = sg >> 3; // 0 or 1
    const int sk       = sg & 7;  // 0..7
    const int nb       = (int)get_group_id(0) * 2 + sg_n;
    const int valid_nb = (nb * 16 < N);

    const int n_k64 = K >> 6;
    const int j_per = (n_k64 + 7) >> 3;
    const int j0    = sk * j_per;
    const int j1    = min(j0 + j_per, n_k64);

    int8 acc = (int8)(0);
    if (valid_nb && j0 < j1) {
        global const uint* w_nb = W_vnni + (long)nb * (K >> 5) * 128;
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 0) * 128));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 1) * 128));
        #pragma unroll 1
        for (int j = j0; j < j1 - 1; ++j) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 0), ab);
            const int8 nb0 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 0) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            const int8 nb1 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 1) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
            b0 = nb0;
            b1 = nb1;
        }
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((j1 - 1) * 32, 0), ab);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) slm[sg_n][sk][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid_nb && sk < M) {
        int s = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s += slm[sg_n][i][sk][lane];
        const int col = nb * 16 + lane;
        Y[(long)sk * N + col] = q4df_f32_to_bf16((float)s * X_sx[sk] * W_sc[col]);
    }
}

// 10c. Contiguous split-K16 DPAS with 1 N-block per WG (narrow N < 1024, e.g. kv_proj N=512 -> 32 WGs).
//      Fills all 32 Xe-cores on B70; 16-way unrolled SLM reduce (8 KiB).
//      Grid: (N / 16, 1, 1), Local: (256, 1, 1) [16 SGs = 1 nb x 16 ks]. N % 16 == 0, K % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_dpas_m8_ks16(
    global const char*  restrict X_i8,   // [M, K] INT8
    global const float* restrict X_sx,   // [M] FP32
    global const uint*  restrict W_vnni, // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,   // [N] FP32
    global ushort*      restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    local int slm[16][8][16];
    const int nb   = (int)get_group_id(0);
    const int sk   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    const int n_k64 = K >> 6;
    const int j_per = (n_k64 + 15) >> 4;
    const int j0    = sk * j_per;
    const int j1    = min(j0 + j_per, n_k64);

    int8 acc = (int8)(0);
    if (j0 < j1) {
        global const uint* w_nb = W_vnni + (long)nb * (K >> 5) * 128;
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 0) * 128));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 1) * 128));
        #pragma unroll 1
        for (int j = j0; j < j1 - 1; ++j) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 0), ab);
            const int8 nb0 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 0) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            const int8 nb1 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 1) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
            b0 = nb0;
            b1 = nb1;
        }
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((j1 - 1) * 32, 0), ab);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) slm[sk][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sk < M && sk < 8) {
        int s = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s += slm[i][sk][lane];
        const int col = nb * 16 + lane;
        Y[(long)sk * N + col] = q4df_f32_to_bf16((float)s * X_sx[sk] * W_sc[col]);
    }
}
