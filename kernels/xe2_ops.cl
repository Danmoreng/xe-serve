#pragma OPENCL FP_CONTRACT OFF
// Optimized Xe2 Battlemage OpenCL C kernels for xe2-serve (0-spill verified).

inline float bf16_to_f32(ushort h) {
    return as_float(((uint)h) << 16);
}

inline ushort f32_to_bf16(float x) {
    uint u = as_uint(x);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

inline float gelu_tanh_f32(float x) {
    const float k = 0.7978845608028654f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanh(k * (x + 0.044715f * x3)));
}

// 1. Embedding lookup + scale
kernel void embed_lookup_scale_bf16(
    global const ushort* restrict embed,
    global const int* restrict tok_ids,
    global ushort* restrict out,
    const int H,
    const float scale
) {
    int m = (int)get_group_id(1);
    int h = (int)get_global_id(0);
    if (h >= H) return;
    int tid = tok_ids[m];
    float v = bf16_to_f32(embed[(long)tid * H + h]) * scale;
    out[(long)m * H + h] = f32_to_bf16(v);
}

// 2. RMSNorm BF16 -> BF16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void rmsnorm_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global ushort* restrict out,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];

    global const ushort* xr = x + (long)m * H;
    global ushort* orow = out + (long)m * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    for (int i = lid; i < H; i += 256) {
        orow[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * bf16_to_f32(w[i]));
    }
}

// 2b. Fused Triple Pre-FFN Norm: reads residual x ONCE, computes:
//     out1 = rmsnorm(x, w1) [MLP input]
//     out2 = rmsnorm(x, w2) [MoE input]
//     out_r = rmsnorm_noweight(x) * (1/sqrt(H)) * router_scale [Router input]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_pre_ffn_triple_norm_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w1,
    global const ushort* restrict w2,
    global const ushort* restrict r_scale,
    global ushort* restrict out1,
    global ushort* restrict out2,
    global ushort* restrict out_r,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];

    global const ushort* xr = x + (long)m * H;
    global ushort* o1 = out1 + (long)m * H;
    global ushort* o2 = out2 + (long)m * H;
    global ushort* or_ = out_r + (long)m * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];
    float root_size = rsqrt((float)H);

    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        float vn = v * inv_rms;
        o1[i] = f32_to_bf16(vn * bf16_to_f32(w1[i]));
        o2[i] = f32_to_bf16(vn * bf16_to_f32(w2[i]));
        ushort x1 = f32_to_bf16(vn);
        ushort x2 = f32_to_bf16(bf16_to_f32(x1) * root_size);
        or_[i] = f32_to_bf16(bf16_to_f32(x2) * bf16_to_f32(r_scale[i]));
    }
}

// 3. Fused RMSNorm + Residual Add
__attribute__((intel_reqd_sub_group_size(16)))
kernel void rmsnorm_add_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global const ushort* res,
    global ushort* out,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];

    global const ushort* xr = x + (long)m * H;
    global const ushort* rr = res + (long)m * H;
    global ushort* orow = out + (long)m * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    for (int i = lid; i < H; i += 256) {
        ushort normed = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * bf16_to_f32(w[i]));
        orow[i] = f32_to_bf16(bf16_to_f32(normed) + bf16_to_f32(rr[i]));
    }
}

// 4. Fused Gemma-4 Q/K/V Norm + NeoX RoPE + KV Cache Store (BF16)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_qkv_norm_rope_store_bf16(
    global const ushort* restrict qkv,
    global const ushort* restrict q_norm_w,
    global const ushort* restrict k_norm_w,
    global const int* restrict positions,
    global ushort* restrict q_out,
    global ushort* restrict k_cache,
    global ushort* restrict v_cache,
    const int Hq,
    const int Hkv,
    const int D,
    const int k_eq_v,
    const int rope_angles,
    const float rope_theta,
    const float eps,
    const int ring_cap
) {
    int wid = (int)get_group_id(0);
    int m = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];
    local float buf[512];

    int pos = positions[m];
    int q_dim = Hq * D;
    int kv_dim = Hkv * D;
    int row_stride = q_dim + (k_eq_v ? kv_dim : (2 * kv_dim));
    global const ushort* row = qkv + (long)m * row_stride;
    int half_d = D >> 1;

    if (wid < Hq) {
        global const ushort* src = row + (long)wid * D;
        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_rms = sg_sums[0];
        for (int i = lid; i < D; i += 256) {
            buf[i] = buf[i] * inv_rms * bf16_to_f32(q_norm_w[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        global ushort* dst = q_out + ((long)m * Hq + wid) * D;
        for (int i = lid; i < half_d; i += 256) {
            float x0 = buf[i];
            float x1 = buf[i + half_d];
            if (i < rope_angles) {
                float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                float ang = (float)pos * inv_freq;
                float c = cos(ang);
                float s = sin(ang);
                dst[i]          = f32_to_bf16(x0 * c - x1 * s);
                dst[i + half_d] = f32_to_bf16(x1 * c + x0 * s);
            } else {
                dst[i]          = f32_to_bf16(x0);
                dst[i + half_d] = f32_to_bf16(x1);
            }
        }
    } else {
        int hk = wid - Hq;
        int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        global const ushort* k_src = row + q_dim + (long)hk * D;
        global const ushort* v_src = k_eq_v ? k_src : (row + q_dim + kv_dim + (long)hk * D);

        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(k_src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float k_inv_rms = sg_sums[0];

        global ushort* v_dst = v_cache + ((long)slot * Hkv + hk) * D;
        if (k_eq_v) {
            for (int i = lid; i < D; i += 256) {
                v_dst[i] = f32_to_bf16(buf[i] * k_inv_rms);
            }
        }

        for (int i = lid; i < D; i += 256) {
            buf[i] = buf[i] * k_inv_rms * bf16_to_f32(k_norm_w[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        global ushort* k_dst = k_cache + ((long)slot * Hkv + hk) * D;
        for (int i = lid; i < half_d; i += 256) {
            float x0 = buf[i];
            float x1 = buf[i + half_d];
            if (i < rope_angles) {
                float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                float ang = (float)pos * inv_freq;
                float c = cos(ang);
                float s = sin(ang);
                k_dst[i]          = f32_to_bf16(x0 * c - x1 * s);
                k_dst[i + half_d] = f32_to_bf16(x1 * c + x0 * s);
            } else {
                k_dst[i]          = f32_to_bf16(x0);
                k_dst[i + half_d] = f32_to_bf16(x1);
            }
        }

        if (!k_eq_v) {
            barrier(CLK_LOCAL_MEM_FENCE);
            float vsq = 0.0f;
            for (int i = lid; i < D; i += 256) {
                float v = bf16_to_f32(v_src[i]);
                buf[i] = v;
                vsq = fma(v, v, vsq);
            }
            vsq = sub_group_reduce_add(vsq);
            if (lane == 0) sg_sums[sg] = vsq;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg == 0) {
                float t = sub_group_reduce_add(sg_sums[lane]);
                if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float v_inv_rms = sg_sums[0];
            for (int i = lid; i < D; i += 256) {
                v_dst[i] = f32_to_bf16(buf[i] * v_inv_rms);
            }
        }
    }
}

// 5. FAST ZERO-BARRIER Compile-Time-Unrolled GQA BF16 Attention Stage 1 (D=256 and D=512)!
//    Compile-time N_VEC keeps qv/ov 100% in GRFs (zero private-memory dynamic indexing!).
//    Uses native_exp2 (1-cycle Xe2 HW instruction) and skips stage2 when num_splits == 1.
#define DEFINE_ATTN_GQA_BF16(NAME, N_VEC)                                                           \
__attribute__((intel_reqd_sub_group_size(16)))                                                      \
kernel void NAME(                                                                                   \
    global const ushort* restrict q_in,                                                             \
    global const ushort* restrict k_cache,                                                          \
    global const ushort* restrict v_cache,                                                          \
    global const int* restrict positions,                                                           \
    global float* restrict mid_o,                                                                   \
    global float* restrict mid_ml,                                                                  \
    global ushort* restrict out_direct,                                                             \
    const int Hq,                                                                                   \
    const int Hkv,                                                                                  \
    const int D,                                                                                    \
    const int num_splits,                                                                           \
    const int sliding_window,                                                                       \
    const int ring_cap,                                                                             \
    const float scale                                                                               \
) {                                                                                                 \
    int sp   = (int)get_group_id(0);                                                                \
    int hkv  = (int)get_group_id(1);                                                                \
    int m    = (int)get_group_id(2);                                                                \
    int sg   = (int)get_sub_group_id();                                                             \
    int lane = (int)get_sub_group_local_id();                                                       \
    int G    = Hq / Hkv;                                                                            \
    int hq   = hkv * G + sg;                                                                        \
                                                                                                    \
    int pos = positions[m];                                                                         \
    int row_splits;                                                                                 \
    if (sliding_window > 0) {                                                                       \
        row_splits = (pos < 128) ? 1 : 16;                                                          \
    } else {                                                                                        \
        row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :                     \
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));                           \
    }                                                                                               \
    if (row_splits > num_splits) row_splits = num_splits;                                           \
    if (sp >= row_splits) {                                                                         \
        if (num_splits > 1 && lane == 0) {                                                          \
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;                             \
            mid_ml[base_ml]     = -1e30f;                                                           \
            mid_ml[base_ml + 1] = 0.0f;                                                             \
        }                                                                                           \
        return;                                                                                     \
    }                                                                                               \
    int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;\
    int t_end = pos + 1;                                                                            \
    int total_len = t_end - t_start;                                                                \
    int chunk = (total_len + row_splits - 1) / row_splits;                                          \
    int s0 = t_start + sp * chunk;                                                                  \
    int s1 = s0 + chunk;                                                                            \
    if (s1 > t_end) s1 = t_end;                                                                     \
                                                                                                    \
    float8 qv[N_VEC];                                                                               \
    float8 ov[N_VEC];                                                                               \
    global const uint4* qptr = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);               \
    _Pragma("unroll") for (int v = 0; v < N_VEC; ++v) {                                             \
        uint4 pk = qptr[v * 16 + lane];                                                             \
        qv[v] = (float8)(                                                                           \
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),                         \
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),                         \
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),                         \
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)                          \
        ) * scale;                                                                                  \
        ov[v] = (float8)(0.0f);                                                                     \
    }                                                                                               \
                                                                                                    \
    const float LOG2E = 1.4426950408889634f;                                                        \
    float m_max = -1e30f;                                                                           \
    float l_sum = 0.0f;                                                                             \
                                                                                                    \
    for (int t = s0; t < s1; ++t) {                                                                 \
        int slot = (ring_cap > 0) ? (t % ring_cap) : t;                                             \
        long kv_off = ((long)slot * Hkv + hkv) * D;                                                 \
        global const uint4* kptr = (global const uint4*)(k_cache + kv_off);                         \
        float dot = 0.0f;                                                                           \
        _Pragma("unroll") for (int v = 0; v < N_VEC; ++v) {                                         \
            uint4 kp = kptr[v * 16 + lane];                                                         \
            dot = fma(qv[v].s0, as_float((kp.x & 0xFFFFu) << 16), dot);                             \
            dot = fma(qv[v].s1, as_float(kp.x & 0xFFFF0000u),      dot);                            \
            dot = fma(qv[v].s2, as_float((kp.y & 0xFFFFu) << 16), dot);                             \
            dot = fma(qv[v].s3, as_float(kp.y & 0xFFFF0000u),      dot);                            \
            dot = fma(qv[v].s4, as_float((kp.z & 0xFFFFu) << 16), dot);                             \
            dot = fma(qv[v].s5, as_float(kp.z & 0xFFFF0000u),      dot);                            \
            dot = fma(qv[v].s6, as_float((kp.w & 0xFFFFu) << 16), dot);                             \
            dot = fma(qv[v].s7, as_float(kp.w & 0xFFFF0000u),      dot);                            \
        }                                                                                           \
        float sc = sub_group_reduce_add(dot);                                                       \
        float new_m = fmax(m_max, sc);                                                              \
        float alpha = native_exp2((m_max - new_m) * LOG2E);                                         \
        float beta  = native_exp2((sc - new_m) * LOG2E);                                            \
                                                                                                    \
        global const uint4* vptr = (global const uint4*)(v_cache + kv_off);                         \
        _Pragma("unroll") for (int v = 0; v < N_VEC; ++v) {                                         \
            uint4 vp = vptr[v * 16 + lane];                                                         \
            float8 vf = (float8)(                                                                   \
                as_float((vp.x & 0xFFFFu) << 16), as_float(vp.x & 0xFFFF0000u),                     \
                as_float((vp.y & 0xFFFFu) << 16), as_float(vp.y & 0xFFFF0000u),                     \
                as_float((vp.z & 0xFFFFu) << 16), as_float(vp.z & 0xFFFF0000u),                     \
                as_float((vp.w & 0xFFFFu) << 16), as_float(vp.w & 0xFFFF0000u)                      \
            );                                                                                      \
            ov[v] = fma(ov[v], (float8)(alpha), vf * beta);                                         \
        }                                                                                           \
        l_sum = fma(l_sum, alpha, beta);                                                            \
        m_max = new_m;                                                                              \
    }                                                                                               \
                                                                                                    \
    if (num_splits == 1) {                                                                          \
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;                                       \
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);                  \
        _Pragma("unroll") for (int v = 0; v < N_VEC; ++v) {                                         \
            float8 r = ov[v] * inv_l;                                                               \
            uint4 pk;                                                                               \
            pk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);                       \
            pk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);                       \
            pk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);                       \
            pk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);                       \
            dst[v * 16 + lane] = pk;                                                                \
        }                                                                                           \
    } else {                                                                                        \
        long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;                                  \
        _Pragma("unroll") for (int v = 0; v < N_VEC; ++v) {                                         \
            long off = base_o + (v * 16 + lane) * 8;                                                \
            vstore8(ov[v], 0, mid_o + off);                                                         \
        }                                                                                           \
        if (lane == 0) {                                                                            \
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;                             \
            mid_ml[base_ml]     = m_max;                                                            \
            mid_ml[base_ml + 1] = l_sum;                                                            \
        }                                                                                           \
    }                                                                                               \
}

DEFINE_ATTN_GQA_BF16(attn_gqa_bf16_d256, 2)
DEFINE_ATTN_GQA_BF16(attn_gqa_bf16_d512, 4)

// 5-pf. attn_gqa_bf16_d256 with the K and V rows of the next ATTN_PF_DEPTH tokens loaded ahead
//       into a register ring. The plain loop waits one memory round trip per token, so a short
//       split (pos < 128 runs 1 WG per kv head) is latency-bound. Same per-token arithmetic in
//       the same token order, so the output is bit-identical to attn_gqa_bf16_d256.
#define ATTN_PF_DEPTH 8
#define ATTN_PF_NVEC  2
#define ATTN_PF_LOAD(KB, VB, TT) {                                                                  \
    int slot_ = (ring_cap > 0) ? ((TT) % ring_cap) : (TT);                                          \
    long off_ = ((long)slot_ * Hkv + hkv) * D;                                                      \
    global const uint4* kp_ = (global const uint4*)(k_cache + off_);                                \
    global const uint4* vp_ = (global const uint4*)(v_cache + off_);                                \
    _Pragma("unroll") for (int v = 0; v < ATTN_PF_NVEC; ++v) {                                      \
        KB[v] = kp_[v * 16 + lane];                                                                 \
        VB[v] = vp_[v * 16 + lane];                                                                 \
    }                                                                                               \
}
#define ATTN_PF_STEP(KB, VB) {                                                                      \
    float dot = 0.0f;                                                                               \
    _Pragma("unroll") for (int v = 0; v < ATTN_PF_NVEC; ++v) {                                      \
        uint4 kp = KB[v];                                                                           \
        dot = fma(qv[v].s0, as_float((kp.x & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s1, as_float(kp.x & 0xFFFF0000u),      dot);                                \
        dot = fma(qv[v].s2, as_float((kp.y & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s3, as_float(kp.y & 0xFFFF0000u),      dot);                                \
        dot = fma(qv[v].s4, as_float((kp.z & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s5, as_float(kp.z & 0xFFFF0000u),      dot);                                \
        dot = fma(qv[v].s6, as_float((kp.w & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s7, as_float(kp.w & 0xFFFF0000u),      dot);                                \
    }                                                                                               \
    float sc = sub_group_reduce_add(dot);                                                           \
    float new_m = fmax(m_max, sc);                                                                  \
    float alpha = native_exp2((m_max - new_m) * LOG2E);                                             \
    float beta  = native_exp2((sc - new_m) * LOG2E);                                                \
    _Pragma("unroll") for (int v = 0; v < ATTN_PF_NVEC; ++v) {                                      \
        uint4 vp = VB[v];                                                                           \
        float8 vf = (float8)(                                                                       \
            as_float((vp.x & 0xFFFFu) << 16), as_float(vp.x & 0xFFFF0000u),                         \
            as_float((vp.y & 0xFFFFu) << 16), as_float(vp.y & 0xFFFF0000u),                         \
            as_float((vp.z & 0xFFFFu) << 16), as_float(vp.z & 0xFFFF0000u),                         \
            as_float((vp.w & 0xFFFFu) << 16), as_float(vp.w & 0xFFFF0000u)                          \
        );                                                                                          \
        ov[v] = fma(ov[v], (float8)(alpha), vf * beta);                                             \
    }                                                                                               \
    l_sum = fma(l_sum, alpha, beta);                                                                \
    m_max = new_m;                                                                                  \
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_gqa_bf16_d256_pf(
    global const ushort* restrict q_in,
    global const ushort* restrict k_cache,
    global const ushort* restrict v_cache,
    global const int* restrict positions,
    global float* restrict mid_o,
    global float* restrict mid_ml,
    global ushort* restrict out_direct,
    const int Hq,
    const int Hkv,
    const int D,
    const int num_splits,
    const int sliding_window,
    const int ring_cap,
    const float scale
) {
    int sp   = (int)get_group_id(0);
    int hkv  = (int)get_group_id(1);
    int m    = (int)get_group_id(2);
    int sg   = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int G    = Hq / Hkv;
    int hq   = hkv * G + sg;

    int pos = positions[m];
    int row_splits;
    if (sliding_window > 0) {
        row_splits = (pos < 128) ? 1 : 16;
    } else {
        row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
    }
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = -1e30f;
            mid_ml[base_ml + 1] = 0.0f;
        }
        return;
    }
    int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    int t_end = pos + 1;
    int total_len = t_end - t_start;
    int chunk = (total_len + row_splits - 1) / row_splits;
    int s0 = t_start + sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > t_end) s1 = t_end;

    float8 qv[ATTN_PF_NVEC];
    float8 ov[ATTN_PF_NVEC];
    global const uint4* qptr = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);
    #pragma unroll
    for (int v = 0; v < ATTN_PF_NVEC; ++v) {
        uint4 pk = qptr[v * 16 + lane];
        qv[v] = (float8)(
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
        ) * scale;
        ov[v] = (float8)(0.0f);
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    // Ring slot r holds token t + r. A slot is loaded only when its token is in [s0, s1),
    // and stepped under the same condition, so no load leaves the split.
    uint4 kb[ATTN_PF_DEPTH][ATTN_PF_NVEC];
    uint4 vb[ATTN_PF_DEPTH][ATTN_PF_NVEC];
    #pragma unroll
    for (int r = 0; r < ATTN_PF_DEPTH; ++r) {
        if (s0 + r < s1) ATTN_PF_LOAD(kb[r], vb[r], s0 + r);
    }
    for (int t = s0; t < s1; t += ATTN_PF_DEPTH) {
        #pragma unroll
        for (int r = 0; r < ATTN_PF_DEPTH; ++r) {
            if (t + r < s1) ATTN_PF_STEP(kb[r], vb[r]);
            if (t + r + ATTN_PF_DEPTH < s1) ATTN_PF_LOAD(kb[r], vb[r], t + r + ATTN_PF_DEPTH);
        }
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);
        #pragma unroll
        for (int v = 0; v < ATTN_PF_NVEC; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 pk;
            pk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            pk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            pk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            pk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            dst[v * 16 + lane] = pk;
        }
    } else {
        long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;
        #pragma unroll
        for (int v = 0; v < ATTN_PF_NVEC; ++v) {
            long off = base_o + (v * 16 + lane) * 8;
            vstore8(ov[v], 0, mid_o + off);
        }
        if (lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = m_max;
            mid_ml[base_ml + 1] = l_sum;
        }
    }
}
#undef ATTN_PF_STEP
#undef ATTN_PF_LOAD
#undef ATTN_PF_NVEC
#undef ATTN_PF_DEPTH

// 5b. TILED CAUSAL PREFILL GQA BF16 ATTENTION (D=256 and D=512, 0-spill bmg_g31!)
//     1 WG = 8 subgroups (128 threads) = 8 consecutive query rows sharing 1 kv_head.
//     Collaboratively stages BK=8 K and V rows into SLM (8 KB for D=256, 16 KB for D=512)
//     as uint4 vectors -> 8x lower GDDR6 KV bandwidth and 0 register spills!
#define DEFINE_ATTN_PREFILL_GQA_BF16(NAME, N_VEC)                                                   \
__attribute__((intel_reqd_sub_group_size(16)))                                                      \
kernel void NAME(                                                                                   \
    global const ushort* restrict q_in,                                                             \
    global const ushort* restrict k_cache,                                                          \
    global const ushort* restrict v_cache,                                                          \
    global const int* restrict positions,                                                           \
    global ushort* restrict out_direct,                                                             \
    const int M,                                                                                    \
    const int Hq,                                                                                   \
    const int Hkv,                                                                                  \
    const int D,                                                                                    \
    const int sliding_window,                                                                       \
    const int ring_cap,                                                                             \
    const float scale                                                                               \
) {                                                                                                 \
    const int wg_q = (int)get_group_id(0);                                                          \
    const int hq   = (int)get_group_id(1);                                                          \
    const int lid  = (int)get_local_id(0);                                                          \
    const int sg   = lid >> 4;                                                                      \
    const int lane = lid & 15;                                                                      \
    const int m    = wg_q * 8 + sg;                                                                 \
    const int gqa  = Hq / Hkv;                                                                      \
    const int hk   = hq / gqa;                                                                      \
                                                                                                    \
    const int m_first = wg_q * 8;                                                                   \
    const int m_last  = (m_first + 7 < M) ? (m_first + 7) : (M - 1);                                \
    const int pos_min = positions[m_first];                                                         \
    const int pos_max = positions[m_last];                                                          \
    const int pos_m   = (m < M) ? positions[m] : -1;                                                \
                                                                                                    \
    const int k_start = (sliding_window > 0 && pos_min + 1 > sliding_window)                        \
                        ? (pos_min + 1 - sliding_window) : 0;                                       \
    const int k_end   = pos_max + 1;                                                                \
    const int win_min_m = (sliding_window > 0 && pos_m + 1 > sliding_window)                        \
                          ? (pos_m + 1 - sliding_window) : 0;                                       \
                                                                                                    \
    local uint4 k_tile[8][N_VEC * 16];                                                              \
    local uint4 v_tile[8][N_VEC * 16];                                                              \
                                                                                                    \
    float8 qv[N_VEC];                                                                               \
    float8 ov[N_VEC];                                                                               \
    if (m < M) {                                                                                    \
        global const uint4* q4 = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);             \
        _Pragma("unroll")                                                                           \
        for (int v = 0; v < N_VEC; ++v) {                                                           \
            uint4 pk = q4[v * 16 + lane];                                                           \
            qv[v] = (float8)(                                                                       \
                as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),                     \
                as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),                     \
                as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),                     \
                as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)                      \
            ) * scale;                                                                              \
            ov[v] = (float8)(0.0f);                                                                 \
        }                                                                                           \
    } else {                                                                                        \
        _Pragma("unroll")                                                                           \
        for (int v = 0; v < N_VEC; ++v) {                                                           \
            qv[v] = (float8)(0.0f);                                                                 \
            ov[v] = (float8)(0.0f);                                                                 \
        }                                                                                           \
    }                                                                                               \
                                                                                                    \
    const float LOG2E = 1.4426950408889634f;                                                        \
    float m_max = -1e30f;                                                                           \
    float l_sum = 0.0f;                                                                             \
                                                                                                    \
    for (int t_base = k_start; t_base < k_end; t_base += 8) {                                       \
        int t_load = t_base + sg;                                                                   \
        if (t_load < k_end) {                                                                       \
            int slot = (ring_cap > 0) ? (t_load % ring_cap) : t_load;                               \
            long kv_off = ((long)slot * Hkv + hk) * D;                                              \
            global const uint4* k4 = (global const uint4*)(k_cache + kv_off);                       \
            global const uint4* v4 = (global const uint4*)(v_cache + kv_off);                       \
            _Pragma("unroll")                                                                       \
            for (int v = 0; v < N_VEC; ++v) {                                                       \
                int idx = v * 16 + lane;                                                            \
                k_tile[sg][idx] = k4[idx];                                                          \
                v_tile[sg][idx] = v4[idx];                                                          \
            }                                                                                       \
        }                                                                                           \
        barrier(CLK_LOCAL_MEM_FENCE);                                                               \
                                                                                                    \
        if (m < M) {                                                                                \
            int j_lim = (k_end - t_base < 8) ? (k_end - t_base) : 8;                                \
            for (int j = 0; j < j_lim; ++j) {                                                       \
                int t = t_base + j;                                                                 \
                if (t < win_min_m) continue;                                                        \
                if (t > pos_m) break;                                                               \
                                                                                                    \
                float8 dacc = (float8)(0.0f);                                                       \
                _Pragma("unroll")                                                                   \
                for (int v = 0; v < N_VEC; ++v) {                                                   \
                    uint4 pk = k_tile[j][v * 16 + lane];                                            \
                    float8 kv = (float8)(                                                           \
                        as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),             \
                        as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),             \
                        as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),             \
                        as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)              \
                    );                                                                              \
                    dacc = fma(qv[v], kv, dacc);                                                    \
                }                                                                                   \
                float psum = (dacc.s0 + dacc.s1) + (dacc.s2 + dacc.s3)                              \
                           + (dacc.s4 + dacc.s5) + (dacc.s6 + dacc.s7);                             \
                float score = sub_group_reduce_add(psum);                                           \
                                                                                                    \
                float m_new = (score > m_max) ? score : m_max;                                      \
                float alpha = (m_max > -1e29f) ? native_exp2((m_max - m_new) * LOG2E) : 0.0f;       \
                float p     = native_exp2((score - m_new) * LOG2E);                                 \
                l_sum = l_sum * alpha + p;                                                          \
                m_max = m_new;                                                                      \
                                                                                                    \
                _Pragma("unroll")                                                                   \
                for (int v = 0; v < N_VEC; ++v) {                                                   \
                    uint4 pv = v_tile[j][v * 16 + lane];                                            \
                    float8 vv = (float8)(                                                           \
                        as_float((pv.x & 0xFFFFu) << 16), as_float(pv.x & 0xFFFF0000u),             \
                        as_float((pv.y & 0xFFFFu) << 16), as_float(pv.y & 0xFFFF0000u),             \
                        as_float((pv.z & 0xFFFFu) << 16), as_float(pv.z & 0xFFFF0000u),             \
                        as_float((pv.w & 0xFFFFu) << 16), as_float(pv.w & 0xFFFF0000u)              \
                    );                                                                              \
                    ov[v] = fma((float8)(p), vv, ov[v] * alpha);                                    \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
        barrier(CLK_LOCAL_MEM_FENCE);                                                               \
    }                                                                                               \
                                                                                                    \
    if (m < M) {                                                                                    \
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;                                       \
        global uint4* o4 = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);                   \
        _Pragma("unroll")                                                                           \
        for (int v = 0; v < N_VEC; ++v) {                                                           \
            float8 r = ov[v] * inv_l;                                                               \
            uint4 opk;                                                                              \
            opk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);                      \
            opk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);                      \
            opk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);                      \
            opk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);                      \
            o4[v * 16 + lane] = opk;                                                                \
        }                                                                                           \
    }                                                                                               \
}

DEFINE_ATTN_PREFILL_GQA_BF16(attn_prefill_gqa_bf16_d256, 2)
DEFINE_ATTN_PREFILL_GQA_BF16(attn_prefill_gqa_bf16_d512, 4)


// 6. Attention Split-KV Stage 2 Reduce (only launched when num_splits > 1)
kernel void attn_gqa_bf16_stage2(
    global const float* restrict mid_o,
    global const float* restrict mid_ml,
    global ushort* restrict out,
    const int Hq,
    const int D,
    const int num_splits
) {
    int hq = (int)get_group_id(0);
    int m  = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int d_iters = D >> 8;

    long ml_base = ((long)m * Hq + hq) * num_splits * 2;
    float global_m = -1e30f;
    int s0 = 0;
    for (; s0 + 16 <= num_splits; s0 += 16) {
        long mb = ml_base + (long)s0 * 2;
        float m0 = mid_ml[mb + 0]; float l0 = mid_ml[mb + 1];
        float m1 = mid_ml[mb + 2]; float l1 = mid_ml[mb + 3];
        float m2 = mid_ml[mb + 4]; float l2 = mid_ml[mb + 5];
        float m3 = mid_ml[mb + 6]; float l3 = mid_ml[mb + 7];
        float m4 = mid_ml[mb + 8]; float l4 = mid_ml[mb + 9];
        float m5 = mid_ml[mb + 10]; float l5 = mid_ml[mb + 11];
        float m6 = mid_ml[mb + 12]; float l6 = mid_ml[mb + 13];
        float m7 = mid_ml[mb + 14]; float l7 = mid_ml[mb + 15];
        float m8 = mid_ml[mb + 16]; float l8 = mid_ml[mb + 17];
        float m9 = mid_ml[mb + 18]; float l9 = mid_ml[mb + 19];
        float m10 = mid_ml[mb + 20]; float l10 = mid_ml[mb + 21];
        float m11 = mid_ml[mb + 22]; float l11 = mid_ml[mb + 23];
        float m12 = mid_ml[mb + 24]; float l12 = mid_ml[mb + 25];
        float m13 = mid_ml[mb + 26]; float l13 = mid_ml[mb + 27];
        float m14 = mid_ml[mb + 28]; float l14 = mid_ml[mb + 29];
        float m15 = mid_ml[mb + 30]; float l15 = mid_ml[mb + 31];
        if (l0 > 0.0f) global_m = fmax(global_m, m0);
        if (l1 > 0.0f) global_m = fmax(global_m, m1);
        if (l2 > 0.0f) global_m = fmax(global_m, m2);
        if (l3 > 0.0f) global_m = fmax(global_m, m3);
        if (l4 > 0.0f) global_m = fmax(global_m, m4);
        if (l5 > 0.0f) global_m = fmax(global_m, m5);
        if (l6 > 0.0f) global_m = fmax(global_m, m6);
        if (l7 > 0.0f) global_m = fmax(global_m, m7);
        if (l8 > 0.0f) global_m = fmax(global_m, m8);
        if (l9 > 0.0f) global_m = fmax(global_m, m9);
        if (l10 > 0.0f) global_m = fmax(global_m, m10);
        if (l11 > 0.0f) global_m = fmax(global_m, m11);
        if (l12 > 0.0f) global_m = fmax(global_m, m12);
        if (l13 > 0.0f) global_m = fmax(global_m, m13);
        if (l14 > 0.0f) global_m = fmax(global_m, m14);
        if (l15 > 0.0f) global_m = fmax(global_m, m15);
    }
    for (; s0 < num_splits; ++s0) {
        float l = mid_ml[ml_base + s0 * 2 + 1];
        if (l > 0.0f) global_m = fmax(global_m, mid_ml[ml_base + s0 * 2]);
    }
    float total_l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    long o_base = ((long)m * Hq + hq) * num_splits * D;

    int s = 0;
    for (; s + 16 <= num_splits; s += 16) {
        long mb = ml_base + (long)s * 2;
        long ob = o_base + (long)s * D;
        float m0 = mid_ml[mb + 0]; float l0 = mid_ml[mb + 1];
        float m1 = mid_ml[mb + 2]; float l1 = mid_ml[mb + 3];
        float m2 = mid_ml[mb + 4]; float l2 = mid_ml[mb + 5];
        float m3 = mid_ml[mb + 6]; float l3 = mid_ml[mb + 7];
        float m4 = mid_ml[mb + 8]; float l4 = mid_ml[mb + 9];
        float m5 = mid_ml[mb + 10]; float l5 = mid_ml[mb + 11];
        float m6 = mid_ml[mb + 12]; float l6 = mid_ml[mb + 13];
        float m7 = mid_ml[mb + 14]; float l7 = mid_ml[mb + 15];
        float m8 = mid_ml[mb + 16]; float l8 = mid_ml[mb + 17];
        float m9 = mid_ml[mb + 18]; float l9 = mid_ml[mb + 19];
        float m10 = mid_ml[mb + 20]; float l10 = mid_ml[mb + 21];
        float m11 = mid_ml[mb + 22]; float l11 = mid_ml[mb + 23];
        float m12 = mid_ml[mb + 24]; float l12 = mid_ml[mb + 25];
        float m13 = mid_ml[mb + 26]; float l13 = mid_ml[mb + 27];
        float m14 = mid_ml[mb + 28]; float l14 = mid_ml[mb + 29];
        float m15 = mid_ml[mb + 30]; float l15 = mid_ml[mb + 31];
        float o0 = mid_o[ob + 0 * D + lid];
        float o1 = mid_o[ob + 1 * D + lid];
        float o2 = mid_o[ob + 2 * D + lid];
        float o3 = mid_o[ob + 3 * D + lid];
        float o4 = mid_o[ob + 4 * D + lid];
        float o5 = mid_o[ob + 5 * D + lid];
        float o6 = mid_o[ob + 6 * D + lid];
        float o7 = mid_o[ob + 7 * D + lid];
        float o8 = mid_o[ob + 8 * D + lid];
        float o9 = mid_o[ob + 9 * D + lid];
        float o10 = mid_o[ob + 10 * D + lid];
        float o11 = mid_o[ob + 11 * D + lid];
        float o12 = mid_o[ob + 12 * D + lid];
        float o13 = mid_o[ob + 13 * D + lid];
        float o14 = mid_o[ob + 14 * D + lid];
        float o15 = mid_o[ob + 15 * D + lid];
        float q[16];
        if (d_iters > 1) {
            q[0] = mid_o[ob + 0 * D + lid + 256];
            q[1] = mid_o[ob + 1 * D + lid + 256];
            q[2] = mid_o[ob + 2 * D + lid + 256];
            q[3] = mid_o[ob + 3 * D + lid + 256];
            q[4] = mid_o[ob + 4 * D + lid + 256];
            q[5] = mid_o[ob + 5 * D + lid + 256];
            q[6] = mid_o[ob + 6 * D + lid + 256];
            q[7] = mid_o[ob + 7 * D + lid + 256];
            q[8] = mid_o[ob + 8 * D + lid + 256];
            q[9] = mid_o[ob + 9 * D + lid + 256];
            q[10] = mid_o[ob + 10 * D + lid + 256];
            q[11] = mid_o[ob + 11 * D + lid + 256];
            q[12] = mid_o[ob + 12 * D + lid + 256];
            q[13] = mid_o[ob + 13 * D + lid + 256];
            q[14] = mid_o[ob + 14 * D + lid + 256];
            q[15] = mid_o[ob + 15 * D + lid + 256];
        }
        if (l0 > 0.0f) {
            float w = exp(m0 - global_m);
            total_l = fma(l0, w, total_l);
            acc0 = fma(o0, w, acc0);
            if (d_iters > 1) acc1 = fma(q[0], w, acc1);
        }
        if (l1 > 0.0f) {
            float w = exp(m1 - global_m);
            total_l = fma(l1, w, total_l);
            acc0 = fma(o1, w, acc0);
            if (d_iters > 1) acc1 = fma(q[1], w, acc1);
        }
        if (l2 > 0.0f) {
            float w = exp(m2 - global_m);
            total_l = fma(l2, w, total_l);
            acc0 = fma(o2, w, acc0);
            if (d_iters > 1) acc1 = fma(q[2], w, acc1);
        }
        if (l3 > 0.0f) {
            float w = exp(m3 - global_m);
            total_l = fma(l3, w, total_l);
            acc0 = fma(o3, w, acc0);
            if (d_iters > 1) acc1 = fma(q[3], w, acc1);
        }
        if (l4 > 0.0f) {
            float w = exp(m4 - global_m);
            total_l = fma(l4, w, total_l);
            acc0 = fma(o4, w, acc0);
            if (d_iters > 1) acc1 = fma(q[4], w, acc1);
        }
        if (l5 > 0.0f) {
            float w = exp(m5 - global_m);
            total_l = fma(l5, w, total_l);
            acc0 = fma(o5, w, acc0);
            if (d_iters > 1) acc1 = fma(q[5], w, acc1);
        }
        if (l6 > 0.0f) {
            float w = exp(m6 - global_m);
            total_l = fma(l6, w, total_l);
            acc0 = fma(o6, w, acc0);
            if (d_iters > 1) acc1 = fma(q[6], w, acc1);
        }
        if (l7 > 0.0f) {
            float w = exp(m7 - global_m);
            total_l = fma(l7, w, total_l);
            acc0 = fma(o7, w, acc0);
            if (d_iters > 1) acc1 = fma(q[7], w, acc1);
        }
        if (l8 > 0.0f) {
            float w = exp(m8 - global_m);
            total_l = fma(l8, w, total_l);
            acc0 = fma(o8, w, acc0);
            if (d_iters > 1) acc1 = fma(q[8], w, acc1);
        }
        if (l9 > 0.0f) {
            float w = exp(m9 - global_m);
            total_l = fma(l9, w, total_l);
            acc0 = fma(o9, w, acc0);
            if (d_iters > 1) acc1 = fma(q[9], w, acc1);
        }
        if (l10 > 0.0f) {
            float w = exp(m10 - global_m);
            total_l = fma(l10, w, total_l);
            acc0 = fma(o10, w, acc0);
            if (d_iters > 1) acc1 = fma(q[10], w, acc1);
        }
        if (l11 > 0.0f) {
            float w = exp(m11 - global_m);
            total_l = fma(l11, w, total_l);
            acc0 = fma(o11, w, acc0);
            if (d_iters > 1) acc1 = fma(q[11], w, acc1);
        }
        if (l12 > 0.0f) {
            float w = exp(m12 - global_m);
            total_l = fma(l12, w, total_l);
            acc0 = fma(o12, w, acc0);
            if (d_iters > 1) acc1 = fma(q[12], w, acc1);
        }
        if (l13 > 0.0f) {
            float w = exp(m13 - global_m);
            total_l = fma(l13, w, total_l);
            acc0 = fma(o13, w, acc0);
            if (d_iters > 1) acc1 = fma(q[13], w, acc1);
        }
        if (l14 > 0.0f) {
            float w = exp(m14 - global_m);
            total_l = fma(l14, w, total_l);
            acc0 = fma(o14, w, acc0);
            if (d_iters > 1) acc1 = fma(q[14], w, acc1);
        }
        if (l15 > 0.0f) {
            float w = exp(m15 - global_m);
            total_l = fma(l15, w, total_l);
            acc0 = fma(o15, w, acc0);
            if (d_iters > 1) acc1 = fma(q[15], w, acc1);
        }
    }
    for (; s < num_splits; ++s) {
        float l = mid_ml[ml_base + s * 2 + 1];
        if (l > 0.0f) {
            float w = exp(mid_ml[ml_base + s * 2] - global_m);
            total_l = fma(l, w, total_l);
            long off = o_base + (long)s * D;
            acc0 = fma(mid_o[off + lid], w, acc0);
            if (d_iters > 1) acc1 = fma(mid_o[off + lid + 256], w, acc1);
        }
    }
    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    global ushort* dst = out + ((long)m * Hq + hq) * D;
    dst[lid] = f32_to_bf16(acc0 * inv_l);
    if (d_iters > 1) dst[lid + 256] = f32_to_bf16(acc1 * inv_l);
}

// 7. GeLU-tanh gated multiply
kernel void gelu_tanh_mul_bf16(
    global const ushort* restrict in_gu,
    global ushort* restrict out,
    const int I
) {
    int row = (int)get_group_id(1);
    int i   = (int)get_global_id(0);
    if (i >= I) return;
    long base = (long)row * (2 * I);
    float g = bf16_to_f32(in_gu[base + i]);
    float u = bf16_to_f32(in_gu[base + I + i]);
    out[(long)row * I + i] = f32_to_bf16(gelu_tanh_f32(g) * u);
}

inline float gemma4_bf16_dot(global const ushort* x, global const ushort* w, int H, int lane) {
    global const uint4* wp = (global const uint4*)w;
    global const uint4* xp = (global const uint4*)x;
    int chunks = H >> 3;
    float acc = 0.0f;
    for (int c = lane; c < chunks; c += 16) {
        uint4 wpk = wp[c];
        uint4 xpk = xp[c];
        acc = fma(as_float((xpk.x & 0xFFFFu) << 16), as_float((wpk.x & 0xFFFFu) << 16), acc);
        acc = fma(as_float(xpk.x & 0xFFFF0000u),      as_float(wpk.x & 0xFFFF0000u),      acc);
        acc = fma(as_float((xpk.y & 0xFFFFu) << 16), as_float((wpk.y & 0xFFFFu) << 16), acc);
        acc = fma(as_float(xpk.y & 0xFFFF0000u),      as_float(wpk.y & 0xFFFF0000u),      acc);
        acc = fma(as_float((xpk.z & 0xFFFFu) << 16), as_float((wpk.z & 0xFFFFu) << 16), acc);
        acc = fma(as_float(xpk.z & 0xFFFF0000u),      as_float(wpk.z & 0xFFFF0000u),      acc);
        acc = fma(as_float((xpk.w & 0xFFFFu) << 16), as_float((wpk.w & 0xFFFFu) << 16), acc);
        acc = fma(as_float(xpk.w & 0xFFFF0000u),      as_float(wpk.w & 0xFFFF0000u),      acc);
    }
    return sub_group_reduce_add(acc);
}

// 8a. One expert output per subgroup, eight outputs per workgroup.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_router_gemv_bf16(
    global const ushort* restrict r_in, global const ushort* restrict router_proj,
    global float* restrict router_logits, const int H, const int E
) {
    int e = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    int m = (int)get_group_id(1);
    int lane = (int)get_sub_group_local_id();
    if (e >= E) return;
    float tot = gemma4_bf16_dot(r_in + (long)m * H, router_proj + (long)e * H, H, lane);
    if (lane == 0) router_logits[(long)m * E + e] = tot;
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_ple_project_bf16(
    global const ushort* restrict input, global const ushort* restrict weights,
    global ushort* restrict output, const int K, const int N, const float scale
) {
    int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    int row = (int)get_group_id(1);
    int lane = (int)get_sub_group_local_id();
    if (col >= N) return;
    float tot = gemma4_bf16_dot(input + (long)row * K, weights + (long)col * K, K, lane);
    if (lane == 0) output[(long)row * N + col] = f32_to_bf16(bf16_to_f32(f32_to_bf16(tot)) * scale);
}

// One 256-element PLE slice per (layer, token), including the BF16 rounding before scaling.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_ple_inputs_bf16(
    global const ushort* restrict projection, global const ushort* restrict norm,
    global const ushort* restrict table_low, global const ushort* restrict table_high,
    global const int* restrict tokens, global ushort* restrict output,
    const int layers, const int split_token, const float eps
) {
    int layer = (int)get_group_id(0);
    int row = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int lane = (int)get_sub_group_local_id();
    local float norm_sums[16];
    long index = ((long)row * layers + layer) * 256 + lid;
    float value = bf16_to_f32(projection[index]);
    float sum = sub_group_reduce_add(value * value);
    if (lane == 0) norm_sums[get_sub_group_id()] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_sub_group_id() == 0) {
        float total = sub_group_reduce_add(norm_sums[lane]);
        if (lane == 0) norm_sums[0] = rsqrt(total / 256.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int token = tokens[row];
    global const ushort* table = token < split_token ? table_low : table_high;
    int local_token = token < split_token ? token : token - split_token;
    long offset = ((long)local_token * layers + layer) * 256 + lid;
    float context = bf16_to_f32(f32_to_bf16(value * norm_sums[0] * bf16_to_f32(norm[lid])));
    float identity = bf16_to_f32(f32_to_bf16(bf16_to_f32(table[offset]) * 16.0f));
    float combined = bf16_to_f32(f32_to_bf16(context + identity));
    output[index] = f32_to_bf16(combined * 0.7071067811865475f);
}

kernel void gemma4_ple_gate_bf16(
    global ushort* restrict gate, global const ushort* restrict inputs, const int layer, const int layers
) {
    int lid = (int)get_local_id(0);
    int row = (int)get_group_id(1);
    long index = (long)row * 256 + lid;
    float g = bf16_to_f32(f32_to_bf16(gelu_tanh_f32(bf16_to_f32(gate[index]))));
    float value = bf16_to_f32(inputs[((long)row * layers + layer) * 256 + lid]);
    gate[index] = f32_to_bf16(g * value);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_mtp_centroids(
    global const ushort* restrict hidden, global const ushort* restrict centroids,
    global float* restrict scores, const int H
) {
    int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    float score = gemma4_bf16_dot(hidden, centroids + (long)col * H, H, lane);
    if (lane == 0) scores[col] = bf16_to_f32(f32_to_bf16(score));
}

// Use the top centroid clusters to score only their canonical vocabulary rows.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_mtp_ordered_argmax(
    global const ushort* restrict hidden, global const ushort* restrict embedding,
    global const int* restrict ordering, global const int* restrict selected,
    global float* restrict wg_val, global int* restrict wg_ids,
    const int H, const int cluster_size
) {
    int wg = (int)get_group_id(0);
    int sg = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int candidate = wg * 8 + sg;
    int token = ordering[selected[candidate / cluster_size] * cluster_size + candidate % cluster_size];
    float score = gemma4_bf16_dot(hidden, embedding + (long)token * H, H, lane);
    local float values[8];
    local int ids[8];
    if (lane == 0) {
        values[sg] = bf16_to_f32(f32_to_bf16(score));
        ids[sg] = token;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_local_id(0) == 0) {
        float best = values[0];
        int best_id = ids[0];
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best || (values[i] == best && ids[i] < best_id)) {
                best = values[i];
                best_id = ids[i];
            }
        }
        wg_val[wg] = best;
        wg_ids[wg] = best_id;
    }
}

// 8b. 100% PARALLEL 128-Thread Subgroup-Reduced Softmax-128 + TopK(8) + Renorm (<3 us!)
//     Zero serial loops! All 128 threads compute exp2 in parallel, then 8 rounds of 2-level subgroup argmax!
//     Grid: (M, 1), Local: (128, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_router_topk_only(
    global const float* restrict router_logits,
    global const ushort* restrict per_expert_scale,
    global int* restrict topk_ids,
    global float* restrict topk_weights,
    const int E,
    const int top_k
) {
    int m    = (int)get_group_id(0);
    int e    = (int)get_local_id(0);
    int sg   = e >> 4;   // 0..7
    int lane = e & 15;   // 0..15

    local float sg_max[8];
    local int   sg_idx[8];
    local float sg_sum[8];
    local float top_probs[8];
    local int   top_ids_l[8];

    float val = (e < E) ? router_logits[(long)m * E + e] : -1e30f;

    // 1. Parallel max over 128 elements
    float smax = sub_group_reduce_max(val);
    if (lane == 0) sg_max[sg] = smax;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_max[lane] : -1e30f;
        t = sub_group_reduce_max(t);
        if (lane == 0) sg_max[0] = t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float max_l = sg_max[0];

    // 2. Parallel exp2 + sum over 128 elements
    const float LOG2E = 1.4426950408889634f;
    float ev = (e < E) ? native_exp2((val - max_l) * LOG2E) : 0.0f;
    float ssum = sub_group_reduce_add(ev);
    if (lane == 0) sg_sum[sg] = ssum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sum[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sum[0] = 1.0f / t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float prob = ev * sg_sum[0];

    // 3. 8 rounds of parallel subgroup max (zero scalar 128-loops!)
    float cur = val;
    for (int k = 0; k < top_k; ++k) {
        float gm = sub_group_reduce_max(cur);
        // Tie-break: lowest lane index with cur == gm wins
        int win_lane = sub_group_reduce_min((cur == gm) ? lane : 32);
        if (lane == 0) {
            sg_max[sg] = gm;
            sg_idx[sg] = sg * 16 + win_lane;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float v8 = (lane < 8) ? sg_max[lane] : -1e30f;
            float best = sub_group_reduce_max(v8);
            int best_sg = sub_group_reduce_min((lane < 8 && v8 == best) ? lane : 32);
            if (lane == 0) {
                top_ids_l[k] = sg_idx[best_sg];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int chosen = top_ids_l[k];
        if (e == chosen) {
            top_probs[k] = prob;
            cur = -1e30f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 4. Renormalize top-K & multiply by per_expert_scale in parallel (8 lanes of sg 0)
    if (sg == 0 && lane < top_k) {
        float p = top_probs[lane];
        float renorm = 0.0f;
        for (int k = 0; k < top_k; ++k) renorm += top_probs[k];
        float inv_r = (renorm > 0.0f) ? (1.0f / renorm) : 1.0f;
        int id = top_ids_l[lane];
        topk_ids[m * top_k + lane] = id;
        topk_weights[m * top_k + lane] = p * inv_r * bf16_to_f32(per_expert_scale[id]);
    }
}

// 9. MoE Weighted Reduce
kernel void moe_weighted_reduce_bf16(
    global const ushort* restrict expert_out,
    global const float* restrict topk_weights,
    global ushort* restrict out,
    const int H,
    const int top_k
) {
    int m = (int)get_group_id(1);
    int h = (int)get_global_id(0);
    if (h >= H) return;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float w = topk_weights[m * top_k + k];
        float v = bf16_to_f32(expert_out[((long)m * top_k + k) * H + h]);
        acc = fma(w, v, acc);
    }
    out[(long)m * H + h] = f32_to_bf16(acc);
}

// 10. Fused Gemma-4 Post-FFN Combine
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_post_ffn_combine_bf16(
    global const ushort* restrict h1,
    global const ushort* restrict h2,
    global const ushort* restrict residual,
    global const ushort* restrict w_post1,
    global const ushort* restrict w_post2,
    global const ushort* restrict w_post,
    global const ushort* restrict layer_scalar_ptr,
    global ushort* restrict out,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    local float sg_s1[16];
    local float sg_s2[16];
    local float sg_sc[16];
    local float comb[2816];

    global const ushort* r1 = h1 + (long)m * H;
    global const ushort* r2 = h2 + (long)m * H;
    global const ushort* res = residual + (long)m * H;
    global ushort* dst = out + (long)m * H;

    float s1 = 0.0f, s2 = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v1 = bf16_to_f32(r1[i]);
        float v2 = bf16_to_f32(r2[i]);
        s1 = fma(v1, v1, s1);
        s2 = fma(v2, v2, s2);
    }
    s1 = sub_group_reduce_add(s1);
    s2 = sub_group_reduce_add(s2);
    if (lane == 0) { sg_s1[sg] = s1; sg_s2[sg] = s2; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t1 = sub_group_reduce_add(sg_s1[lane]);
        float t2 = sub_group_reduce_add(sg_s2[lane]);
        if (lane == 0) {
            sg_s1[0] = rsqrt(t1 / (float)H + eps);
            sg_s2[0] = rsqrt(t2 / (float)H + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv1 = sg_s1[0];
    float inv2 = sg_s2[0];

    float sc = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float a = bf16_to_f32(f32_to_bf16(bf16_to_f32(r1[i]) * inv1 * bf16_to_f32(w_post1[i])));
        float b = bf16_to_f32(f32_to_bf16(bf16_to_f32(r2[i]) * inv2 * bf16_to_f32(w_post2[i])));
        float c = bf16_to_f32(f32_to_bf16(a + b));
        comb[i] = c;
        sc = fma(c, c, sc);
    }
    sc = sub_group_reduce_add(sc);
    if (lane == 0) sg_sc[sg] = sc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tc = sub_group_reduce_add(sg_sc[lane]);
        if (lane == 0) sg_sc[0] = rsqrt(tc / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float invc = sg_sc[0];
    float lscale = bf16_to_f32(layer_scalar_ptr[0]);

    for (int i = lid; i < H; i += 256) {
        float pn = bf16_to_f32(f32_to_bf16(comb[i] * invc * bf16_to_f32(w_post[i])));
        float added = bf16_to_f32(f32_to_bf16(pn + bf16_to_f32(res[i])));
        dst[i] = f32_to_bf16(added * lscale);
    }
}


// 10b. Fused Dense Gemma-4 Post-FFN (RMSNorm + Residual Add + Layer Scalar, arbitrary H)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_dense_post_ffn_bf16(
    global const ushort* restrict mlp_out,
    global const ushort* restrict w_post,
    global const ushort* restrict residual,
    global const ushort* restrict layer_scalar_ptr,
    global ushort* restrict out,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    local float sg_sums[16];
    global const ushort* x = mlp_out + (long)m * H;
    global const ushort* res = residual + (long)m * H;
    global ushort* dst = out + (long)m * H;

    float s = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(x[i]);
        s = fma(v, v, s);
    }
    s = sub_group_reduce_add(s);
    if (lane == 0) sg_sums[sg] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = sg_sums[0];
    float lscale = bf16_to_f32(layer_scalar_ptr[0]);

    for (int i = lid; i < H; i += 256) {
        float pn = bf16_to_f32(f32_to_bf16(bf16_to_f32(x[i]) * inv * bf16_to_f32(w_post[i])));
        float added = bf16_to_f32(f32_to_bf16(pn + bf16_to_f32(res[i])));
        dst[i] = f32_to_bf16(added * lscale);
    }
}

// 11. High-bandwidth BF16 Tied LM-Head GEMV + Softcap (already hitting 525 GB/s = 100% silicon!)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void lm_head_bf16_gemv_softcap(
    global const ushort* restrict x,
    global const ushort* restrict W,
    global float* restrict logits_out,
    global float* restrict wg_max_val,
    global int* restrict wg_max_idx,
    const int M,
    const int V,
    const int H,
    const float softcap
) {
    int wgid = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int v    = wgid * 8 + sg;
    int num_wg = (int)get_num_groups(0);

    float acc[8];
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    if (v < V) {
        global const uint4* wv = (global const uint4*)(W + (long)v * H);
        int chunks = H >> 3;
        for (int c = lane; c < chunks; c += 16) {
            uint4 wpack = wv[c];
            float wf[8];
            wf[0] = as_float((wpack.x & 0xFFFFu) << 16);
            wf[1] = as_float(wpack.x & 0xFFFF0000u);
            wf[2] = as_float((wpack.y & 0xFFFFu) << 16);
            wf[3] = as_float(wpack.y & 0xFFFF0000u);
            wf[4] = as_float((wpack.z & 0xFFFFu) << 16);
            wf[5] = as_float(wpack.z & 0xFFFF0000u);
            wf[6] = as_float((wpack.w & 0xFFFFu) << 16);
            wf[7] = as_float(wpack.w & 0xFFFF0000u);

            int base_h = c << 3;
            for (int m = 0; m < M; ++m) {
                global const uint4* xm = (global const uint4*)(x + (long)m * H + base_h);
                uint4 xpack = xm[0];
                float s = acc[m];
                s = fma(as_float((xpack.x & 0xFFFFu) << 16), wf[0], s);
                s = fma(as_float(xpack.x & 0xFFFF0000u),      wf[1], s);
                s = fma(as_float((xpack.y & 0xFFFFu) << 16), wf[2], s);
                s = fma(as_float(xpack.y & 0xFFFF0000u),      wf[3], s);
                s = fma(as_float((xpack.z & 0xFFFFu) << 16), wf[4], s);
                s = fma(as_float(xpack.z & 0xFFFF0000u),      wf[5], s);
                s = fma(as_float((xpack.w & 0xFFFFu) << 16), wf[6], s);
                s = fma(as_float(xpack.w & 0xFFFF0000u),      wf[7], s);
                acc[m] = s;
            }
        }
    }

    local float sg_val[8][8];
    for (int m = 0; m < M; ++m) {
        float val = sub_group_reduce_add(acc[m]);
        if (lane == 0) {
            if (v < V) {
                if (softcap > 0.0f) val = softcap * tanh(val / softcap);
                if (logits_out != 0) logits_out[(long)m * V + v] = val;
                sg_val[m][sg] = val;
            } else {
                sg_val[m][sg] = -1e30f;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0 && lane < M) {
        int m = lane;
        float best_v = sg_val[m][0];
        int   best_i = wgid * 8;
        for (int k = 1; k < 8; ++k) {
            float cv = sg_val[m][k];
            int   ci = wgid * 8 + k;
            if (cv > best_v || (cv == best_v && ci < best_i)) {
                best_v = cv;
                best_i = ci;
            }
        }
        wg_max_val[(long)m * num_wg + wgid] = best_v;
        wg_max_idx[(long)m * num_wg + wgid] = best_i;
    }
}

// 12. Argmax Stage 2
__attribute__((intel_reqd_sub_group_size(16)))
kernel void argmax_reduce_stage2(
    global const float* restrict wg_max_val,
    global const int* restrict wg_max_idx,
    global int* restrict out_tok,
    const int num_wg
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    local float s_val[256];
    local int   s_idx[256];

    global const float* vp = wg_max_val + (long)m * num_wg;
    global const int*   ip = wg_max_idx + (long)m * num_wg;

    float bv = -1e30f;
    int   bi = 0;
    for (int i = lid; i < num_wg; i += 256) {
        float v = vp[i];
        int idx = ip[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    s_val[lid] = bv;
    s_idx[lid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) {
            if (s_val[lid + stride] > s_val[lid] || (s_val[lid + stride] == s_val[lid] && s_idx[lid + stride] < s_idx[lid])) {
                s_val[lid] = s_val[lid + stride];
                s_idx[lid] = s_idx[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out_tok[m] = s_idx[0];
}


// ============================================================================
// Phase-1B (ADR-003): Single-Tensor Shared-u KV Kernels for Gemma-4 Full Layers
//   Store u = raw_k * inv_rms ONCE (V == u; K = rope_t(u * k_norm_w) on-the-fly!).
//   - bf16-shared: 2.00x less KV VRAM & BW (rounding-only, no sub-BF16 quant!).
//   - int8-shared: 3.97x less KV VRAM & BW (1.26 GiB at 262K for all 5 full layers!).
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_qkv_norm_rope_store_shared_u_bf16(
    global const ushort* restrict qkv,
    global const ushort* restrict q_norm_w,
    global const int* restrict positions,
    global ushort* restrict q_out,
    global ushort* restrict u_cache,
    const int Hq,
    const int Hkv,
    const int D,
    const int rope_angles,
    global const float* restrict inv_freq,
    const float eps
) {
    int blk = (int)get_group_id(0);
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int sg  = lid >> 4;
    int lane = lid & 15;
    int pos = positions[m];
    int half_d = D >> 1;
    long qkv_stride = (long)(Hq + Hkv) * D;

    local float buf[512];
    local float sg_sums[16];

    if (blk < Hq) {
        int hq = blk;
        global const ushort* src = qkv + (long)m * qkv_stride + (long)hq * D;
        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_rms = sg_sums[0];
        for (int i = lid; i < D; i += 256) {
            buf[i] = buf[i] * inv_rms * bf16_to_f32(q_norm_w[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        global ushort* dst = q_out + ((long)m * Hq + hq) * D;
        for (int i = lid; i < half_d; i += 256) {
            float x0 = buf[i];
            float x1 = buf[i + half_d];
            if (i < rope_angles) {
                float ang = (float)pos * inv_freq[i];
                float c = cos(ang);
                float s = sin(ang);
                dst[i]          = f32_to_bf16(x0 * c - x1 * s);
                dst[i + half_d] = f32_to_bf16(x1 * c + x0 * s);
            } else {
                dst[i]          = f32_to_bf16(x0);
                dst[i + half_d] = f32_to_bf16(x1);
            }
        }
    } else {
        int hk = blk - Hq;
        global const ushort* k_src = qkv + (long)m * qkv_stride + (long)(Hq + hk) * D;
        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(k_src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float k_inv_rms = sg_sums[0];
        global ushort* u_dst = u_cache + ((long)pos * Hkv + hk) * D;
        for (int i = lid; i < D; i += 256) {
            u_dst[i] = f32_to_bf16(buf[i] * k_inv_rms);
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_qkv_norm_rope_store_shared_u_int8(
    global const ushort* restrict qkv,
    global const ushort* restrict q_norm_w,
    global const int* restrict positions,
    global ushort* restrict q_out,
    global char* restrict u_cache_i8,
    global float* restrict u_scales,
    const int Hq,
    const int Hkv,
    const int D,
    const int rope_angles,
    global const float* restrict inv_freq,
    const float eps
) {
    int blk = (int)get_group_id(0);
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int sg  = lid >> 4;
    int lane = lid & 15;
    int pos = positions[m];
    int half_d = D >> 1;
    long qkv_stride = (long)(Hq + Hkv) * D;

    local float buf[512];
    local float sg_sums[16];

    if (blk < Hq) {
        int hq = blk;
        global const ushort* src = qkv + (long)m * qkv_stride + (long)hq * D;
        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_rms = sg_sums[0];
        for (int i = lid; i < D; i += 256) {
            buf[i] = buf[i] * inv_rms * bf16_to_f32(q_norm_w[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        global ushort* dst = q_out + ((long)m * Hq + hq) * D;
        for (int i = lid; i < half_d; i += 256) {
            float x0 = buf[i];
            float x1 = buf[i + half_d];
            if (i < rope_angles) {
                float ang = (float)pos * inv_freq[i];
                float c = cos(ang);
                float s = sin(ang);
                dst[i]          = f32_to_bf16(x0 * c - x1 * s);
                dst[i + half_d] = f32_to_bf16(x1 * c + x0 * s);
            } else {
                dst[i]          = f32_to_bf16(x0);
                dst[i + half_d] = f32_to_bf16(x1);
            }
        }
    } else {
        int hk = blk - Hq;
        global const ushort* k_src = qkv + (long)m * qkv_stride + (long)(Hq + hk) * D;
        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(k_src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float k_inv_rms = sg_sums[0];
        float amax = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float u = buf[i] * k_inv_rms;
            buf[i] = u;
            amax = fmax(amax, fabs(u));
        }
        amax = sub_group_reduce_max(amax);
        if (lane == 0) sg_sums[sg] = amax;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float mx = sub_group_reduce_max(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = (mx > 1e-8f) ? mx : 1e-8f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float max_v = sg_sums[0];
        float scale = max_v / 127.0f;
        float inv_s = 127.0f / max_v;
        if (lid == 0) u_scales[(long)pos * Hkv + hk] = scale;
        global char* u_dst = u_cache_i8 + ((long)pos * Hkv + hk) * D;
        for (int i = lid; i < D; i += 256) {
            int qv_i = (int)rint(buf[i] * inv_s);
            if (qv_i > 127) qv_i = 127;
            if (qv_i < -127) qv_i = -127;
            u_dst[i] = (char)qv_i;
        }
    }
}

inline float8 unpack_bf16_8(uint4 pk) {
    return (float8)(
        as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
        as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
        as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
        as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
    );
}
inline float8 unpack_int8_8(uint2 pk) {
    char8 c = as_char8(pk);
    return convert_float8(c);
}
#define UNPACK_BF16_8(pk) unpack_bf16_8(pk)
#define UNPACK_INT8_8(pk) unpack_int8_8(pk)

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_gqa_bf16_shared_u_d512(
    global const ushort* restrict q_in,
    global const ushort* restrict u_cache,
    global const ushort* restrict k_norm_w,
    global const float* restrict inv_freq,
    global const int* restrict positions,
    global float* restrict mid_o,
    global float* restrict mid_ml,
    global ushort* restrict out_direct,
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale
) {
    const int split_id = (int)get_group_id(0);
    const int hk       = (int)get_group_id(1);
    const int m        = (int)get_group_id(2);
    const int lid      = (int)get_local_id(0);
    const int sg       = lid >> 4;
    const int lane     = lid & 15;
    const int gqa      = Hq / Hkv;
    const int hq       = hk * gqa + sg;
    const int pos      = positions[m];
    int row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
    if (row_splits > num_splits) row_splits = num_splits;
    if (split_id >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            long ml_off = (((long)m * Hq + hq) * num_splits + split_id) * 2;
            mid_ml[ml_off]     = -1e30f;
            mid_ml[ml_off + 1] = 0.0f;
        }
        return;
    }
    const int seq_len  = pos + 1;
    const int chunk    = (seq_len + row_splits - 1) / row_splits;
    const int t0       = split_id * chunk;
    const int t1       = (t0 + chunk < seq_len) ? (t0 + chunk) : seq_len;

    float8 qv[4];
    float8 ov[4];
    float8 w0 = (float8)(1.0f);
    float8 w2 = (float8)(1.0f);
    float8 inv_f = (float8)(0.0f);

    global const uint4* q4 = (global const uint4*)(q_in + ((long)m * Hq + hq) * 512);
    global const uint4* w4 = (global const uint4*)(k_norm_w);
    _Pragma("unroll")
    for (int v = 0; v < 4; ++v) {
        qv[v] = UNPACK_BF16_8(q4[v * 16 + lane]) * scale;
        ov[v] = (float8)(0.0f);
    }
    qv[1] *= UNPACK_BF16_8(w4[1 * 16 + lane]);
    qv[3] *= UNPACK_BF16_8(w4[3 * 16 + lane]);
    if (lane >= 8) {
        qv[0] *= UNPACK_BF16_8(w4[0 * 16 + lane]);
        qv[2] *= UNPACK_BF16_8(w4[2 * 16 + lane]);
    } else {
        w0 = UNPACK_BF16_8(w4[0 * 16 + lane]);
        w2 = UNPACK_BF16_8(w4[2 * 16 + lane]);
        global const float8* if8 = (global const float8*)inv_freq;
        inv_f = if8[lane];
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    float8 dc = (float8)(1.0f), ds = (float8)(0.0f);
    float8 rc = (float8)(1.0f), rs = (float8)(0.0f);
    if (lane < 8) {
        dc = cos(inv_f);
        ds = sin(inv_f);
        float8 ang0 = (float)t0 * inv_f;
        rc = cos(ang0);
        rs = sin(ang0);
    }

    for (int t = t0; t < t1; ++t) {
        if (lane < 8 && ((t - t0) & 255) == 0 && t > t0) {
            float8 ang = (float)t * inv_f;
            rc = cos(ang);
            rs = sin(ang);
        }
        global const uint4* u4 = (global const uint4*)(u_cache + ((long)t * Hkv + hk) * 512);
        float8 uv0 = UNPACK_BF16_8(u4[0 * 16 + lane]);
        float8 uv1 = UNPACK_BF16_8(u4[1 * 16 + lane]);
        float8 uv2 = UNPACK_BF16_8(u4[2 * 16 + lane]);
        float8 uv3 = UNPACK_BF16_8(u4[3 * 16 + lane]);

        float8 dacc = fma(qv[1], uv1, qv[3] * uv3);
        if (lane < 8) {
            float8 x0 = uv0 * w0;
            float8 x1 = uv2 * w2;
            float8 k0 = fma(-x1, rs, x0 * rc);
            float8 k1 = fma( x0, rs, x1 * rc);
            dacc = fma(qv[0], k0, fma(qv[2], k1, dacc));
            float8 rc_n = fma(-rs, ds, rc * dc);
            float8 rs_n = fma( rc, ds, rs * dc);
            rc = rc_n; rs = rs_n;
        } else {
            dacc = fma(qv[0], uv0, fma(qv[2], uv2, dacc));
        }

        float psum = (dacc.s0 + dacc.s1) + (dacc.s2 + dacc.s3) + (dacc.s4 + dacc.s5) + (dacc.s6 + dacc.s7);
        float score = sub_group_reduce_add(psum);

        float m_new = (score > m_max) ? score : m_max;
        float alpha = (m_max > -1e29f) ? native_exp2((m_max - m_new) * LOG2E) : 0.0f;
        float p     = native_exp2((score - m_new) * LOG2E);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        float8 pv = (float8)(p);
        ov[0] = fma(pv, uv0, ov[0] * alpha);
        ov[1] = fma(pv, uv1, ov[1] * alpha);
        ov[2] = fma(pv, uv2, ov[2] * alpha);
        ov[3] = fma(pv, uv3, ov[3] * alpha);
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* o4 = (global uint4*)(out_direct + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 opk;
            opk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            opk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            opk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            opk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            o4[v * 16 + lane] = opk;
        }
    } else {
        long mo_off = (((long)m * Hq + hq) * num_splits + split_id) * 512;
        global float8* mo8 = (global float8*)(mid_o + mo_off);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) mo8[v * 16 + lane] = ov[v];
        if (lane == 0) {
            long ml_off = (((long)m * Hq + hq) * num_splits + split_id) * 2;
            mid_ml[ml_off]     = m_max;
            mid_ml[ml_off + 1] = l_sum;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_gqa_int8_shared_u_d512(
    global const ushort* restrict q_in,
    global const char* restrict u_cache_i8,
    global const float* restrict u_scales,
    global const ushort* restrict k_norm_w,
    global const float* restrict inv_freq,
    global const int* restrict positions,
    global float* restrict mid_o,
    global float* restrict mid_ml,
    global ushort* restrict out_direct,
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale
) {
    const int split_id = (int)get_group_id(0);
    const int hk       = (int)get_group_id(1);
    const int m        = (int)get_group_id(2);
    const int lid      = (int)get_local_id(0);
    const int sg       = lid >> 4;
    const int lane     = lid & 15;
    const int gqa      = Hq / Hkv;
    const int hq       = hk * gqa + sg;
    const int pos      = positions[m];
    int row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
    if (row_splits > num_splits) row_splits = num_splits;
    if (split_id >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            long ml_off = (((long)m * Hq + hq) * num_splits + split_id) * 2;
            mid_ml[ml_off]     = -1e30f;
            mid_ml[ml_off + 1] = 0.0f;
        }
        return;
    }
    const int seq_len  = pos + 1;
    const int chunk    = (seq_len + row_splits - 1) / row_splits;
    const int t0       = split_id * chunk;
    const int t1       = (t0 + chunk < seq_len) ? (t0 + chunk) : seq_len;

    float8 qv[4];
    float8 ov[4];
    float8 w0 = (float8)(1.0f);
    float8 w2 = (float8)(1.0f);
    float8 inv_f = (float8)(0.0f);

    global const uint4* q4 = (global const uint4*)(q_in + ((long)m * Hq + hq) * 512);
    global const uint4* w4 = (global const uint4*)(k_norm_w);
    _Pragma("unroll")
    for (int v = 0; v < 4; ++v) {
        qv[v] = UNPACK_BF16_8(q4[v * 16 + lane]) * scale;
        ov[v] = (float8)(0.0f);
    }
    qv[1] *= UNPACK_BF16_8(w4[1 * 16 + lane]);
    qv[3] *= UNPACK_BF16_8(w4[3 * 16 + lane]);
    if (lane >= 8) {
        qv[0] *= UNPACK_BF16_8(w4[0 * 16 + lane]);
        qv[2] *= UNPACK_BF16_8(w4[2 * 16 + lane]);
    } else {
        w0 = UNPACK_BF16_8(w4[0 * 16 + lane]);
        w2 = UNPACK_BF16_8(w4[2 * 16 + lane]);
        global const float8* if8 = (global const float8*)inv_freq;
        inv_f = if8[lane];
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    float8 dc = (float8)(1.0f), ds = (float8)(0.0f);
    float8 rc = (float8)(1.0f), rs = (float8)(0.0f);
    if (lane < 8) {
        dc = cos(inv_f);
        ds = sin(inv_f);
        float8 ang0 = (float)t0 * inv_f;
        rc = cos(ang0);
        rs = sin(ang0);
    }

    for (int t = t0; t < t1; ++t) {
        if (lane < 8 && ((t - t0) & 255) == 0 && t > t0) {
            float8 ang = (float)t * inv_f;
            rc = cos(ang);
            rs = sin(ang);
        }
        float us = u_scales[(long)t * Hkv + hk];
        global const uint2* u2 = (global const uint2*)(u_cache_i8 + ((long)t * Hkv + hk) * 512);
        float8 uv0 = UNPACK_INT8_8(u2[0 * 16 + lane]);
        float8 uv1 = UNPACK_INT8_8(u2[1 * 16 + lane]);
        float8 uv2 = UNPACK_INT8_8(u2[2 * 16 + lane]);
        float8 uv3 = UNPACK_INT8_8(u2[3 * 16 + lane]);

        float8 dacc = fma(qv[1], uv1, qv[3] * uv3);
        if (lane < 8) {
            float8 x0 = uv0 * w0;
            float8 x1 = uv2 * w2;
            float8 k0 = fma(-x1, rs, x0 * rc);
            float8 k1 = fma( x0, rs, x1 * rc);
            dacc = fma(qv[0], k0, fma(qv[2], k1, dacc));
            float8 rc_n = fma(-rs, ds, rc * dc);
            float8 rs_n = fma( rc, ds, rs * dc);
            rc = rc_n; rs = rs_n;
        } else {
            dacc = fma(qv[0], uv0, fma(qv[2], uv2, dacc));
        }

        float psum = (dacc.s0 + dacc.s1) + (dacc.s2 + dacc.s3) + (dacc.s4 + dacc.s5) + (dacc.s6 + dacc.s7);
        float score = sub_group_reduce_add(psum) * us;

        float m_new = (score > m_max) ? score : m_max;
        float alpha = (m_max > -1e29f) ? native_exp2((m_max - m_new) * LOG2E) : 0.0f;
        float p     = native_exp2((score - m_new) * LOG2E);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        float8 pv = (float8)(p * us);
        ov[0] = fma(pv, uv0, ov[0] * alpha);
        ov[1] = fma(pv, uv1, ov[1] * alpha);
        ov[2] = fma(pv, uv2, ov[2] * alpha);
        ov[3] = fma(pv, uv3, ov[3] * alpha);
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* o4 = (global uint4*)(out_direct + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 opk;
            opk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            opk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            opk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            opk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            o4[v * 16 + lane] = opk;
        }
    } else {
        long mo_off = (((long)m * Hq + hq) * num_splits + split_id) * 512;
        global float8* mo8 = (global float8*)(mid_o + mo_off);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) mo8[v * 16 + lane] = ov[v];
        if (lane == 0) {
            long ml_off = (((long)m * Hq + hq) * num_splits + split_id) * 2;
            mid_ml[ml_off]     = m_max;
            mid_ml[ml_off + 1] = l_sum;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_prefill_gqa_bf16_shared_u_d512(
    global const ushort* restrict q_in,
    global const ushort* restrict u_cache,
    global const ushort* restrict k_norm_w,
    global const float* restrict inv_freq,
    global const int* restrict positions,
    global ushort* restrict out_direct,
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    const int wg_q = (int)get_group_id(0);
    const int hq   = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int m    = wg_q * 8 + sg;
    const int hk   = hq / (Hq / Hkv);

    const int m_first = wg_q * 8;
    const int m_last  = (m_first + 7 < M) ? (m_first + 7) : (M - 1);
    const int k_end   = positions[m_last] + 1;
    const int pos_m   = (m < M) ? positions[m] : -1;

    local uint4 u_tile[8][64];

    float8 qv[4];
    float8 ov[4];
    float8 w0 = (float8)(1.0f);
    float8 w2 = (float8)(1.0f);
    float8 inv_f = (float8)(0.0f);

    global const uint4* w4 = (global const uint4*)(k_norm_w);
    if (m < M) {
        global const uint4* q4 = (global const uint4*)(q_in + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            qv[v] = UNPACK_BF16_8(q4[v * 16 + lane]) * scale;
            ov[v] = (float8)(0.0f);
        }
        qv[1] *= UNPACK_BF16_8(w4[1 * 16 + lane]);
        qv[3] *= UNPACK_BF16_8(w4[3 * 16 + lane]);
        if (lane >= 8) {
            qv[0] *= UNPACK_BF16_8(w4[0 * 16 + lane]);
            qv[2] *= UNPACK_BF16_8(w4[2 * 16 + lane]);
        } else {
            w0 = UNPACK_BF16_8(w4[0 * 16 + lane]);
            w2 = UNPACK_BF16_8(w4[2 * 16 + lane]);
            global const float8* if8 = (global const float8*)inv_freq;
            inv_f = if8[lane];
        }
    } else {
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) { qv[v] = (float8)(0.0f); ov[v] = (float8)(0.0f); }
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    float8 dc = (float8)(1.0f), ds = (float8)(0.0f);
    float8 rc = (float8)(1.0f), rs = (float8)(0.0f);
    if (lane < 8) { dc = cos(inv_f); ds = sin(inv_f); }
    for (int t_base = 0; t_base < k_end; t_base += 8) {
        if (lane < 8 && (t_base & 255) == 0 && t_base > 0) {
            float8 ang = (float)t_base * inv_f;
            rc = cos(ang); rs = sin(ang);
        }
        int t_load = t_base + sg;
        if (t_load < k_end) {
            global const uint4* u4 = (global const uint4*)(u_cache + ((long)t_load * Hkv + hk) * 512);
            _Pragma("unroll")
            for (int v = 0; v < 4; ++v) u_tile[sg][v * 16 + lane] = u4[v * 16 + lane];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m < M) {
            int j_lim = (k_end - t_base < 8) ? (k_end - t_base) : 8;
            for (int j = 0; j < j_lim; ++j) {
                int t = t_base + j;
                if (t > pos_m) break;

                float8 uv0 = UNPACK_BF16_8(u_tile[j][0 * 16 + lane]);
                float8 uv1 = UNPACK_BF16_8(u_tile[j][1 * 16 + lane]);
                float8 uv2 = UNPACK_BF16_8(u_tile[j][2 * 16 + lane]);
                float8 uv3 = UNPACK_BF16_8(u_tile[j][3 * 16 + lane]);

                float8 dacc = fma(qv[1], uv1, qv[3] * uv3);
                if (lane < 8) {
                    float8 x0 = uv0 * w0;
                    float8 x1 = uv2 * w2;
                    float8 k0 = fma(-x1, rs, x0 * rc);
                    float8 k1 = fma( x0, rs, x1 * rc);
                    dacc = fma(qv[0], k0, fma(qv[2], k1, dacc));
                    float8 rc_n = fma(-rs, ds, rc * dc);
                    float8 rs_n = fma( rc, ds, rs * dc);
                    rc = rc_n; rs = rs_n;
                } else {
                    dacc = fma(qv[0], uv0, fma(qv[2], uv2, dacc));
                }

                float psum = (dacc.s0 + dacc.s1) + (dacc.s2 + dacc.s3) + (dacc.s4 + dacc.s5) + (dacc.s6 + dacc.s7);
                float score = sub_group_reduce_add(psum);

                float m_new = (score > m_max) ? score : m_max;
                float alpha = (m_max > -1e29f) ? native_exp2((m_max - m_new) * LOG2E) : 0.0f;
                float p     = native_exp2((score - m_new) * LOG2E);
                l_sum = l_sum * alpha + p;
                m_max = m_new;

                float8 pv = (float8)(p);
                ov[0] = fma(pv, uv0, ov[0] * alpha);
                ov[1] = fma(pv, uv1, ov[1] * alpha);
                ov[2] = fma(pv, uv2, ov[2] * alpha);
                ov[3] = fma(pv, uv3, ov[3] * alpha);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (m < M) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* o4 = (global uint4*)(out_direct + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 opk;
            opk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            opk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            opk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            opk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            o4[v * 16 + lane] = opk;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_prefill_gqa_int8_shared_u_d512(
    global const ushort* restrict q_in,
    global const char* restrict u_cache_i8,
    global const float* restrict u_scales,
    global const ushort* restrict k_norm_w,
    global const float* restrict inv_freq,
    global const int* restrict positions,
    global ushort* restrict out_direct,
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    const int wg_q = (int)get_group_id(0);
    const int hq   = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int m    = wg_q * 8 + sg;
    const int hk   = hq / (Hq / Hkv);

    const int m_first = wg_q * 8;
    const int m_last  = (m_first + 7 < M) ? (m_first + 7) : (M - 1);
    const int k_end   = positions[m_last] + 1;
    const int pos_m   = (m < M) ? positions[m] : -1;

    local uint2 u_tile[8][64];
    local float s_tile[8];

    float8 qv[4];
    float8 ov[4];
    float8 w0 = (float8)(1.0f);
    float8 w2 = (float8)(1.0f);
    float8 inv_f = (float8)(0.0f);

    global const uint4* w4 = (global const uint4*)(k_norm_w);
    if (m < M) {
        global const uint4* q4 = (global const uint4*)(q_in + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            qv[v] = UNPACK_BF16_8(q4[v * 16 + lane]) * scale;
            ov[v] = (float8)(0.0f);
        }
        qv[1] *= UNPACK_BF16_8(w4[1 * 16 + lane]);
        qv[3] *= UNPACK_BF16_8(w4[3 * 16 + lane]);
        if (lane >= 8) {
            qv[0] *= UNPACK_BF16_8(w4[0 * 16 + lane]);
            qv[2] *= UNPACK_BF16_8(w4[2 * 16 + lane]);
        } else {
            w0 = UNPACK_BF16_8(w4[0 * 16 + lane]);
            w2 = UNPACK_BF16_8(w4[2 * 16 + lane]);
            global const float8* if8 = (global const float8*)inv_freq;
            inv_f = if8[lane];
        }
    } else {
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) { qv[v] = (float8)(0.0f); ov[v] = (float8)(0.0f); }
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    float8 dc = (float8)(1.0f), ds = (float8)(0.0f);
    float8 rc = (float8)(1.0f), rs = (float8)(0.0f);
    if (lane < 8) { dc = cos(inv_f); ds = sin(inv_f); }
    for (int t_base = 0; t_base < k_end; t_base += 8) {
        if (lane < 8 && (t_base & 255) == 0 && t_base > 0) {
            float8 ang = (float)t_base * inv_f;
            rc = cos(ang); rs = sin(ang);
        }
        int t_load = t_base + sg;
        if (t_load < k_end) {
            if (lane == 0) s_tile[sg] = u_scales[(long)t_load * Hkv + hk];
            global const uint2* u2 = (global const uint2*)(u_cache_i8 + ((long)t_load * Hkv + hk) * 512);
            _Pragma("unroll")
            for (int v = 0; v < 4; ++v) u_tile[sg][v * 16 + lane] = u2[v * 16 + lane];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m < M) {
            int j_lim = (k_end - t_base < 8) ? (k_end - t_base) : 8;
            for (int j = 0; j < j_lim; ++j) {
                int t = t_base + j;
                if (t > pos_m) break;

                float us = s_tile[j];
                float8 uv0 = UNPACK_INT8_8(u_tile[j][0 * 16 + lane]);
                float8 uv1 = UNPACK_INT8_8(u_tile[j][1 * 16 + lane]);
                float8 uv2 = UNPACK_INT8_8(u_tile[j][2 * 16 + lane]);
                float8 uv3 = UNPACK_INT8_8(u_tile[j][3 * 16 + lane]);

                float8 dacc = fma(qv[1], uv1, qv[3] * uv3);
                if (lane < 8) {
                    float8 x0 = uv0 * w0;
                    float8 x1 = uv2 * w2;
                    float8 k0 = fma(-x1, rs, x0 * rc);
                    float8 k1 = fma( x0, rs, x1 * rc);
                    dacc = fma(qv[0], k0, fma(qv[2], k1, dacc));
                    float8 rc_n = fma(-rs, ds, rc * dc);
                    float8 rs_n = fma( rc, ds, rs * dc);
                    rc = rc_n; rs = rs_n;
                } else {
                    dacc = fma(qv[0], uv0, fma(qv[2], uv2, dacc));
                }

                float psum = (dacc.s0 + dacc.s1) + (dacc.s2 + dacc.s3) + (dacc.s4 + dacc.s5) + (dacc.s6 + dacc.s7);
                float score = sub_group_reduce_add(psum) * us;

                float m_new = (score > m_max) ? score : m_max;
                float alpha = (m_max > -1e29f) ? native_exp2((m_max - m_new) * LOG2E) : 0.0f;
                float p     = native_exp2((score - m_new) * LOG2E);
                l_sum = l_sum * alpha + p;
                m_max = m_new;

                float8 pv = (float8)(p * us);
                ov[0] = fma(pv, uv0, ov[0] * alpha);
                ov[1] = fma(pv, uv1, ov[1] * alpha);
                ov[2] = fma(pv, uv2, ov[2] * alpha);
                ov[3] = fma(pv, uv3, ov[3] * alpha);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (m < M) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* o4 = (global uint4*)(out_direct + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 opk;
            opk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            opk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            opk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            opk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            o4[v * 16 + lane] = opk;
        }
    }
}


// ============================================================================
// 13. Generic Llama / Qwen2 / Qwen3 / Nanbeige Dense Kernels (D=128 & D=256)
// ============================================================================
DEFINE_ATTN_GQA_BF16(attn_gqa_bf16_d128, 1)
DEFINE_ATTN_PREFILL_GQA_BF16(attn_prefill_gqa_bf16_d128, 1)

// Fused QKV split + optional Q/K RMSNorm (Qwen3) + NeoX half-rotation RoPE + KV Store (BF16)
// Grid: (Hq + Hkv, M, 1), Local: (D/2, 1, 1) [64 for D=128, 128 for D=256]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void llama_qkv_rope_store_bf16(
    global const ushort* restrict qkv_in,   // [M, (Hq + 2*Hkv)*D]
    global const int*    restrict positions,// [M]
    global const float*  restrict inv_freq, // [D/2] (precomputed in FP64 on host)
    global const ushort* restrict q_norm_w, // [D] or dummy when has_qk_norm==0
    global const ushort* restrict k_norm_w, // [D] or dummy when has_qk_norm==0
    global ushort*       restrict q_out,    // [M, Hq, D]
    global ushort*       restrict k_cache,  // [max_seq, Hkv, D]
    global ushort*       restrict v_cache,  // [max_seq, Hkv, D]
    const int Hq,
    const int Hkv,
    const int D,
    const int has_qk_norm,
    const float eps
) {
    int h    = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0 .. half-1
    local float sg_sq[8];
    int half_d = D >> 1;
    int pos  = positions[m];
    long qkv_stride = (long)(Hq + 2 * Hkv) * D;
    global const ushort* row = qkv_in + (long)m * qkv_stride;

    int is_q = (h < Hq);
    int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * D)
                                    : (row + (long)(Hq + hk) * D);

    float x0 = bf16_to_f32(src[lid]);
    float x1 = bf16_to_f32(src[lid + half_d]);

    if (has_qk_norm) {
        int sg = lid >> 4;
        int lane = lid & 15;
        int n_sg = half_d >> 4;
        float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
        if (lane == 0) sg_sq[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = (lane < n_sg) ? sg_sq[lane] : 0.0f;
            t = sub_group_reduce_add(t);
            if (lane == 0) sg_sq[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_r = sg_sq[0];
        global const ushort* nw = is_q ? q_norm_w : k_norm_w;
        x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * bf16_to_f32(nw[lid])));
        x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * bf16_to_f32(nw[lid + half_d])));
    }

    float angle = (float)pos * inv_freq[lid];
    float cs = cos(angle);
    float sn = sin(angle);
    float y0 = fma(x0, cs, -x1 * sn);
    float y1 = fma(x1, cs,  x0 * sn);

    if (is_q) {
        global ushort* dst = q_out + ((long)m * Hq + h) * D;
        dst[lid]        = f32_to_bf16(y0);
        dst[lid + half_d] = f32_to_bf16(y1);
    } else {
        long kv_off = ((long)pos * Hkv + hk) * D;
        k_cache[kv_off + lid]        = f32_to_bf16(y0);
        k_cache[kv_off + lid + half_d] = f32_to_bf16(y1);
        global const ushort* vsrc = row + (long)(Hq + Hkv + hk) * D;
        v_cache[kv_off + lid]        = vsrc[lid];
        v_cache[kv_off + lid + half_d] = vsrc[lid + half_d];
    }
}

// SwiGLU activation: out[m, i] = silu(gu[m, i]) * gu[m, I + i]
// Vectorized uint4 (8 BF16 elements/thread, 16B coalesced) when I % 8 == 0; exact scalar tail otherwise.
// Grid: (ceil(I / 2048), M, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void silu_mul_bf16(
    global const ushort* restrict in_gu, // [M, 2*I]
    global ushort*       restrict out,   // [M, I]
    const int I
) {
    const int tid  = (int)get_global_id(0);
    const int row  = (int)get_group_id(1);
    const int base = tid << 3;
    if (base >= I) return;
    global const ushort* r = in_gu + (long)row * (2 * I);
    global ushort*       o = out   + (long)row * I;
    if ((I & 7) == 0) {
        const uint4 gv = ((global const uint4*)r)[tid];
        const uint4 uv = ((global const uint4*)(r + I))[tid];
        ushort ov[8];
        #define SM_PAIR(GW, UW, D0, D1) { \
            const float _g0 = as_float(((GW) & 0xFFFFu) << 16); \
            const float _u0 = as_float(((UW) & 0xFFFFu) << 16); \
            D0 = f32_to_bf16((_g0 / (1.0f + exp(-_g0))) * _u0); \
            const float _g1 = as_float((GW) & 0xFFFF0000u); \
            const float _u1 = as_float((UW) & 0xFFFF0000u); \
            D1 = f32_to_bf16((_g1 / (1.0f + exp(-_g1))) * _u1); \
        }
        SM_PAIR(gv.x, uv.x, ov[0], ov[1]);
        SM_PAIR(gv.y, uv.y, ov[2], ov[3]);
        SM_PAIR(gv.z, uv.z, ov[4], ov[5]);
        SM_PAIR(gv.w, uv.w, ov[6], ov[7]);
        #undef SM_PAIR
        ((global uint4*)o)[tid] = (uint4)(
            (uint)ov[0] | ((uint)ov[1] << 16),
            (uint)ov[2] | ((uint)ov[3] << 16),
            (uint)ov[4] | ((uint)ov[5] << 16),
            (uint)ov[6] | ((uint)ov[7] << 16));
    } else {
        for (int k = 0; k < 8; ++k) {
            const int i = base + k;
            if (i < I) {
                const float g = bf16_to_f32(r[i]);
                const float u = bf16_to_f32(r[I + i]);
                o[i] = f32_to_bf16((g / (1.0f + exp(-g))) * u);
            }
        }
    }
}

// Fused residual add + RMSNorm: hidden[m] += delta[m]; norm_out[m] = rmsnorm(hidden[m], w, eps)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void add_rmsnorm_bf16(
    global ushort*       restrict hidden,   // [M, H] (updated in place)
    global const ushort* restrict delta,    // [M, H]
    global const ushort* restrict w,        // [H]
    global ushort*       restrict norm_out, // [M, H]
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];

    global ushort* hr = hidden + (long)m * H;
    global const ushort* dr = delta + (long)m * H;
    global ushort* orow = norm_out + (long)m * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        ushort hb = f32_to_bf16(bf16_to_f32(hr[i]) + bf16_to_f32(dr[i]));
        hr[i] = hb;
        float v = bf16_to_f32(hb);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    for (int i = lid; i < H; i += 256) {
        orow[i] = f32_to_bf16(bf16_to_f32(hr[i]) * inv_rms * bf16_to_f32(w[i]));
    }
}

// Residual add in place: hidden[m, i] += delta[m, i]
kernel void residual_add_bf16(
    global ushort*       restrict hidden, // [M, H]
    global const ushort* restrict delta,  // [M, H]
    const int H
) {
    int i = (int)get_global_id(0);
    int m = (int)get_group_id(1);
    if (i >= H) return;
    long off = (long)m * H + i;
    hidden[off] = f32_to_bf16(bf16_to_f32(hidden[off]) + bf16_to_f32(delta[off]));
}

// ============================================================================
// ADR-007: XMX BF16 DPAS lm_head + Fast F32 Argmax Stage1 + Exact GPU Top-K
// ============================================================================

// XMX BF16 lm_head: C[M, V] = A[M, K] @ W[V, K]^T (FP32 output, optional tanh softcap)
// Identical tiling for M=1 and M=2..16 -> row-invariant between serial and verify!
// Requires: K % 32 == 0, W 64-byte aligned, A row pitch (K*2) 16-byte aligned.
// Grid: (ceil(V / 128), ceil(M / 16), 1), Local: (64, 1, 1) [4 subgroups x 32 cols = 128 cols/WG]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void lm_head_bf16_xmx_f32(
    global const ushort* restrict A, // [M, K] BF16
    global const ushort* restrict W, // [V, K] BF16
    global float*        restrict C, // [M, V] FP32
    const int M, const int V, const int K, const float softcap
) {
    int sg = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int n0 = ((int)get_group_id(0) * 4 + sg) * 32;
    int m0 = (int)get_group_id(1) * 16;
    if (n0 >= V) return;

    int m = m0 + lane;
    bool m_valid = (m < M);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort wb[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)W, K * 2, V, K * 2, (int2)(k0, n0), wb);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m_valid) {
            global const uint4* ap = (global const uint4*)(A + (long)m * K + k0);
            a0 = as_int8((uint8)(ap[0], ap[1]));
            a1 = as_int8((uint8)(ap[2], ap[3]));
        }
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[0])),  a0, acc0);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[32])), a1, acc0);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[8])),  a0, acc1);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[40])), a1, acc1);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[16])), a0, acc2);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[48])), a1, acc2);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[24])), a0, acc3);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[56])), a1, acc3);
    }
    if (m_valid) {
        global float* crow = C + (long)m * V + n0;
        if (softcap > 0.0f) {
            float inv_sc = 1.0f / softcap;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (n0 + r      < V) crow[r]      = softcap * tanh(acc0[r] * inv_sc);
                if (n0 + 8  + r < V) crow[8  + r] = softcap * tanh(acc1[r] * inv_sc);
                if (n0 + 16 + r < V) crow[16 + r] = softcap * tanh(acc2[r] * inv_sc);
                if (n0 + 24 + r < V) crow[24 + r] = softcap * tanh(acc3[r] * inv_sc);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (n0 + r      < V) crow[r]      = acc0[r];
                if (n0 + 8  + r < V) crow[8  + r] = acc1[r];
                if (n0 + 16 + r < V) crow[16 + r] = acc2[r];
                if (n0 + 24 + r < V) crow[24 + r] = acc3[r];
            }
        }
    }
}

// Fast F32 Argmax Stage 1 (strictly finite, tie-break lowest index)
// Grid: (num_wg, M, 1), Local: (256, 1, 1); num_wg = ceil(V / 1024)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void argmax_f32_stage1(
    global const float* restrict logits, // [M, V]
    global float*       restrict wg_val, // [M, num_wg]
    global int*         restrict wg_idx, // [M, num_wg]
    const int V,
    const int num_wg
) {
    int wgid = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float s_val[16];
    local int   s_idx[16];

    global const float* row = logits + (long)m * V;
    int base = wgid * 1024 + lid;
    float best_v = -INFINITY;
    int   best_i = V;
    for (int k = 0; k < 4; ++k) {
        int idx = base + k * 256;
        if (idx < V) {
            float v = row[idx];
            if (isfinite(v) && (v > best_v || (v == best_v && idx < best_i))) {
                best_v = v;
                best_i = idx;
            }
        }
    }
    float sg_max = sub_group_reduce_max(best_v);
    int   cand_i = (best_v == sg_max && isfinite(best_v)) ? best_i : V;
    int   sg_win = sub_group_reduce_min(cand_i);
    if (lane == 0) {
        s_val[sg] = sg_max;
        s_idx[sg] = sg_win;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float v = s_val[lane];
        int   i = s_idx[lane];
        float gmax = sub_group_reduce_max(v);
        int   gi   = sub_group_reduce_min((v == gmax && isfinite(v)) ? i : V);
        if (lane == 0) {
            wg_val[(long)m * num_wg + wgid] = gmax;
            wg_idx[(long)m * num_wg + wgid] = (gi < V) ? gi : 0;
        }
    }
}

// Exact GPU Top-K Stage 1 (supports any K <= 64, V up to 327,680 with num_wg = 128!)
// Grid: (num_wg, M, 1), Local: (256, 1, 1); num_wg = 128 -> <= 10 elements/thread in registers!
__attribute__((intel_reqd_sub_group_size(16)))
kernel void topk_f32_stage1(
    global const float* restrict logits,   // [M, V]
    global float*       restrict part_val, // [M, num_wg * K]
    global int*         restrict part_idx, // [M, num_wg * K]
    const int V,
    const int K,
    const int num_wg
) {
    int wgid = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float s_val[16];
    local int   s_idx[16];
    local int   win_idx_l;

    int stride = num_wg * 256;
    int start  = wgid * 256 + lid;
    global const float* row = logits + (long)m * V;

    float vals[12];
    int   idxs[12];
    int n_loc = 0;
    for (int idx = start; idx < V && n_loc < 12; idx += stride) {
        float v = row[idx];
        vals[n_loc] = isfinite(v) ? v : -INFINITY;
        idxs[n_loc] = idx;
        n_loc++;
    }

    long out_base = ((long)m * num_wg + wgid) * K;
    for (int r = 0; r < K; ++r) {
        float best_v = -INFINITY;
        int   best_i = V;
        int   best_slot = -1;
        for (int j = 0; j < n_loc; ++j) {
            float v = vals[j];
            int   i = idxs[j];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
                best_slot = j;
            }
        }
        float sg_max = sub_group_reduce_max(best_v);
        int   sg_win = sub_group_reduce_min((best_v == sg_max && best_v > -INFINITY) ? best_i : V);
        if (lane == 0) {
            s_val[sg] = sg_max;
            s_idx[sg] = sg_win;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float v = s_val[lane];
            int   i = s_idx[lane];
            float gmax = sub_group_reduce_max(v);
            int   gi   = sub_group_reduce_min((v == gmax && gmax > -INFINITY) ? i : V);
            if (lane == 0) {
                part_val[out_base + r] = gmax;
                part_idx[out_base + r] = (gi < V) ? gi : 0;
                win_idx_l = gi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (best_slot >= 0 && best_i == win_idx_l) {
            vals[best_slot] = -INFINITY;
        }
    }
}

// Exact GPU Top-K Stage 2: reduces [M, N_cand] -> [M, K] (N_cand = num_wg * K <= 8192)
// Grid: (1, M, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void topk_f32_stage2(
    global float* restrict part_val, // [M, N_cand] (mutated in-place as scratch)
    global int*   restrict part_idx, // [M, N_cand]
    global float* restrict out_val,  // [M, K]
    global int*   restrict out_idx,  // [M, K]
    const int N_cand,
    const int K,
    const int V
) {
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float s_val[16];
    local int   s_idx[16];
    local int   s_pos[16];
    local int   win_pos_l;

    global float* pv = part_val + (long)m * N_cand;
    global const int* pi = part_idx + (long)m * N_cand;
    long ob = (long)m * K;

    for (int r = 0; r < K; ++r) {
        float best_v = -INFINITY;
        int   best_i = V;
        int   best_p = -1;
        for (int p = lid; p < N_cand; p += 256) {
            float v = pv[p];
            int   i = pi[p];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
                best_p = p;
            }
        }
        float sg_max = sub_group_reduce_max(best_v);
        int   sg_win = sub_group_reduce_min((best_v == sg_max && best_v > -INFINITY) ? best_i : V);
        int   sg_pos = sub_group_reduce_min((best_v == sg_max && best_i == sg_win) ? best_p : N_cand);
        if (lane == 0) {
            s_val[sg] = sg_max;
            s_idx[sg] = sg_win;
            s_pos[sg] = sg_pos;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float v = s_val[lane];
            int   i = s_idx[lane];
            int   p = s_pos[lane];
            float gmax = sub_group_reduce_max(v);
            int   gi   = sub_group_reduce_min((v == gmax && gmax > -INFINITY) ? i : V);
            int   gp   = sub_group_reduce_min((v == gmax && i == gi) ? p : N_cand);
            if (lane == 0) {
                out_val[ob + r] = gmax;
                out_idx[ob + r] = (gi < V) ? gi : 0;
                win_pos_l = gp;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0 && win_pos_l < N_cand) {
            pv[win_pos_l] = -INFINITY;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
}

// ============================================================================
// NemotronH (nemotron_h) decode kernels: Mamba-2 mixer step, gated group RMSNorm, relu^2, sigmoid top-k router.
// Math: src/nemotron_h_ref.hpp. One token per launch for the recurrent kernels (state advances once per call).
// ============================================================================

// Causal depthwise conv (kernel K, left history K-1 rows in `state`, oldest first) + bias + SiLU, one token:
//   out[c] = bf16(silu(b[c] + sum_{j<K-1} w[c][j] * state[j][c] + w[c][K-1] * x[c])); then state shifts by one row.
// Grid: (ceil(C / 256), 1, 1), Local: (256, 1, 1)
kernel void nh_mamba_conv_silu_step_bf16(
    global const ushort* restrict x,      // [C] BF16 (the xBC slice of in_proj's output)
    global ushort*       restrict state,  // [K-1, C] BF16
    global const ushort* restrict w,      // [C, K] BF16
    global const ushort* restrict bias,   // [C] BF16
    global ushort*       restrict out,    // [C] BF16
    const int C,
    const int K
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;
    const float xv = bf16_to_f32(x[c]);
    float acc = bf16_to_f32(bias[c]);
    for (int j = 0; j < K - 1; ++j) acc = fma(bf16_to_f32(w[(long)c * K + j]), bf16_to_f32(state[(long)j * C + c]), acc);
    acc = fma(bf16_to_f32(w[(long)c * K + K - 1]), xv, acc);
    out[c] = f32_to_bf16(acc / (1.0f + exp(-acc)));
    for (int j = 0; j < K - 2; ++j) state[(long)j * C + c] = state[(long)(j + 1) * C + c];
    state[(long)(K - 2) * C + c] = x[c];
}

// Mamba-2 selective-state step, one token. Head h, channel p, state n (G groups, head h reads group h / (H / G)):
//   dt = clamp(softplus(dt_raw[h] + dt_bias[h]), dt_min, dt_max),  dA = exp(dt * -exp(A_log[h]))
//   s[h][p][n] = s * dA + (dt * B[g][n]) * x[h][p],   y[h][p] = bf16(sum_n s * C[g][n] + D[h] * x[h][p])
// xbc = [x (H*P) | B (G*N) | C (G*N)] after the conv. State is FP32 [H, P, N].
// Grid: (H, P / 8, 1), Local: (128, 1, 1) (subgroup s owns channel p = 8 * group_id(1) + s; lane owns n = lane + 16 j)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nh_mamba_ssm_step_bf16(
    global const ushort* restrict xbc,     // [H*P + 2*G*N] BF16
    global const ushort* restrict dt_raw,  // [H] BF16 (dt slice of in_proj's output)
    global const ushort* restrict dt_bias, // [H] BF16
    global const ushort* restrict A_log,   // [H] BF16
    global const ushort* restrict Dskip,   // [H] BF16
    global float*        restrict ssm,     // [H, P, N] FP32
    global ushort*       restrict y,       // [H*P] BF16
    const int H, const int P, const int G, const int N,
    const float dt_min, const float dt_max
) {
    const int h = (int)get_group_id(0);
    const int p = (int)get_group_id(1) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (p >= P) return;
    const float v = bf16_to_f32(dt_raw[h]) + bf16_to_f32(dt_bias[h]);
    float dt = (v > 20.0f) ? v : log1p(exp(v));
    dt = fmin(fmax(dt, dt_min), dt_max);
    const float dA = exp(dt * -exp(bf16_to_f32(A_log[h])));
    const int g = h / (H / G);
    const float xv = bf16_to_f32(xbc[(long)h * P + p]);
    global const ushort* Bg = xbc + (long)H * P + (long)g * N;
    global const ushort* Cg = xbc + (long)H * P + (long)G * N + (long)g * N;
    global float* s = ssm + ((long)h * P + p) * N;
    const float dtx = dt * xv;
    float acc = 0.0f;
    for (int n = lane; n < N; n += 16) {
        const float sn = fma(s[n], dA, dtx * bf16_to_f32(Bg[n]));
        s[n] = sn;
        acc = fma(sn, bf16_to_f32(Cg[n]), acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) y[(long)h * P + p] = f32_to_bf16(fma(bf16_to_f32(Dskip[h]), xv, acc));
}

// Gated group RMSNorm (norm_before_gate = false): g = y * silu(z); out = bf16(g * rsqrt(mean_group(g^2) + eps) * w).
// Grid: (I / GS, M, 1), Local: (256, 1, 1). GS % 256 == 0, GS / 256 <= 8.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nh_gated_rmsnorm_bf16(
    global const ushort* restrict y,    // [M, I] BF16
    global const ushort* restrict z,    // [M, z_stride] BF16 (first I columns used)
    global const ushort* restrict w,    // [I] BF16
    global ushort*       restrict out,  // [M, I] BF16
    const int I, const int z_stride, const int GS, const float eps
) {
    local float sg_sums[16];
    const int grp = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const long base = (long)grp * GS;
    float gv[8];
    float ss = 0.0f;
    const int per = GS >> 8;
    for (int j = 0; j < per; ++j) {
        const long i = base + lid + (j << 8);
        const float zv = bf16_to_f32(z[(long)m * z_stride + i]);
        const float g = bf16_to_f32(y[(long)m * I + i]) * (zv / (1.0f + exp(-zv)));
        gv[j] = g;
        ss = fma(g, g, ss);
    }
    ss = sub_group_reduce_add(ss);
    if (lane == 0) sg_sums[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)GS + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float r = sg_sums[0];
    for (int j = 0; j < per; ++j) {
        const long i = base + lid + (j << 8);
        out[(long)m * I + i] = f32_to_bf16(gv[j] * r * bf16_to_f32(w[i]));
    }
}

// relu^2: out = bf16(max(x, 0)^2). Grid: (ceil(N / 256), M, 1), Local: (256, 1, 1)
kernel void nh_relu2_bf16(
    global const ushort* restrict x, global ushort* restrict out, const int N
) {
    const int i = (int)get_global_id(0);
    const int m = (int)get_group_id(1);
    if (i >= N) return;
    const float v = fmax(bf16_to_f32(x[(long)m * N + i]), 0.0f);
    out[(long)m * N + i] = f32_to_bf16(v * v);
}

// Sigmoid top-k router with selection bias (n_group = 1): score = sigmoid(logit), choice = score + bias,
// top_k largest choices (ties: lower expert index), ids written in ascending expert order, weights =
// score / (sum of selected scores in ascending order + 1e-20) * scale (norm != 0), else score * scale.
// Grid: (M, 1, 1), Local: (256, 1, 1). E <= 256, top_k <= 16.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nh_router_sigmoid_topk(
    global const float* restrict logits, // [M, E] FP32
    global const float* restrict bias,   // [E] FP32
    global int*         restrict ids,    // [M, top_k]
    global float*       restrict wts,    // [M, top_k]
    const int E, const int top_k, const int norm, const float scale
) {
    local float s_val[16];
    local int   s_idx[16];
    local int   s_sel[16];
    local float s_score[256];
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    float score = 0.0f, choice = -INFINITY;
    if (lid < E) {
        score = 1.0f / (1.0f + exp(-logits[(long)m * E + lid]));
        choice = score + bias[lid];
    }
    s_score[lid] = score;
    for (int k = 0; k < top_k; ++k) {
        const float mx = sub_group_reduce_max(choice);
        const int cand = sub_group_reduce_min((choice == mx && lid < E) ? lid : 1 << 20);
        if (lane == 0) { s_val[sg] = mx; s_idx[sg] = cand; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float v = s_val[lane];
            const float gm = sub_group_reduce_max(v);
            const int gi = sub_group_reduce_min(v == gm ? s_idx[lane] : 1 << 20);
            if (lane == 0) s_sel[k] = gi;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == s_sel[k]) choice = -INFINITY;
    }
    if (lid == 0) {
        int sel[16];
        for (int k = 0; k < top_k; ++k) {
            int v = s_sel[k], j = k;
            while (j > 0 && sel[j - 1] > v) { sel[j] = sel[j - 1]; --j; }
            sel[j] = v;
        }
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += s_score[sel[k]];
        for (int k = 0; k < top_k; ++k) {
            float wv = s_score[sel[k]];
            if (norm) wv = wv / (sum + 1e-20f);
            ids[(long)m * top_k + k] = sel[k];
            wts[(long)m * top_k + k] = wv * scale;
        }
    }
}
