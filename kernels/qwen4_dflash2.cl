#pragma OPENCL FP_CONTRACT OFF
// Qwen4-35B-A3B DFlash-2 drafter kernels (RadixArk/Qwen4-35B-A3B-Dflash2, DFlash2DraftModel, BF16).
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V.
// Only the Qwen4-specific pieces live here: target-feature tap gather and causal GQA block attention
// (split-KV + merge). Norms, grouped conv, QKV RoPE, context K/V store and the candidate selector
// reuse qwen3_dflash2.cl (same DFlash2DraftModel math, head_dim 128, plain-w RMSNorm).

inline ushort q4df_f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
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
    const int anchor_pos,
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
