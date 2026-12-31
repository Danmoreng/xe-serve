// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// GLM-5.3 Kimi Delta Attention kernels. Geometry is fixed at head_dim = 128 and a 4-tap causal depthwise
// convolution; unlike Qwen GDN the forget gate is per key dimension and its safe lower bound multiplies the sigmoid.
#define SG 16
inline float g5_bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort g5_f2bf(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}
inline float g5_dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}
inline float8 g5_bf16x8(ushort8 x) {
    return (float8)(g5_bf2f(x.s0), g5_bf2f(x.s1), g5_bf2f(x.s2), g5_bf2f(x.s3),
                    g5_bf2f(x.s4), g5_bf2f(x.s5), g5_bf2f(x.s6), g5_bf2f(x.s7));
}
inline ushort f2bf(float f) { return g5_f2bf(f); }
inline float bf2f(ushort b) { return g5_bf2f(b); }

// Depthwise causal conv1d over a fused [M, 3 * H * 128] BF16 qkv stream. conv_ring is a 16-slot ring of raw
// pre-convolution rows; raw_save receives this call's raw rows so the ring can be committed exactly once after
// any speculative outcome is known. positions[0] is the absolute position of row 0. Grid (C/256, M), local 256.
kernel void glm5_kda_conv_silu_bf16(
    global const ushort* restrict raw_in,    // [M, C]
    global const ushort* restrict conv_ring, // [16, C]
    global const ushort* restrict conv_w,    // [C, 4] BF16
    global ushort* restrict qkv_conv,        // [M, C]
    global ushort* restrict raw_save,        // [M, C]
    global const int* restrict positions,
    const int C,
    const int in_stride
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;
    const int m = (int)get_group_id(1);
    const int pos = positions[0] + m;
    const ushort cur_b = raw_in[(long)m * in_stride + c];
    raw_save[(long)m * C + c] = cur_b;
    const float p3 = (m >= 3) ? g5_bf2f(raw_in[(long)(m - 3) * in_stride + c])
                              : ((pos >= 3) ? g5_bf2f(conv_ring[(long)((pos - 3) & 15) * C + c]) : 0.0f);
    const float p2 = (m >= 2) ? g5_bf2f(raw_in[(long)(m - 2) * in_stride + c])
                              : ((pos >= 2) ? g5_bf2f(conv_ring[(long)((pos - 2) & 15) * C + c]) : 0.0f);
    const float p1 = (m >= 1) ? g5_bf2f(raw_in[(long)(m - 1) * in_stride + c])
                              : ((pos >= 1) ? g5_bf2f(conv_ring[(long)((pos - 1) & 15) * C + c]) : 0.0f);
    float acc = g5_bf2f(conv_w[(long)c * 4]) * p3;
    acc = fma(g5_bf2f(conv_w[(long)c * 4 + 1]), p2, acc);
    acc = fma(g5_bf2f(conv_w[(long)c * 4 + 2]), p1, acc);
    acc = fma(g5_bf2f(conv_w[(long)c * 4 + 3]), g5_bf2f(cur_b), acc);
    qkv_conv[(long)m * C + c] = g5_f2bf(acc / (1.0f + exp(-acc)));
}

// Commit the newest min(M, 3) raw rows into the 16-slot convolution ring at absolute positions pos0..pos0+M-1.
kernel void glm5_kda_conv_commit_bf16(
    global const ushort* restrict raw_save, // [M, C]
    global ushort* restrict conv_ring,      // [16, C]
    const int C,
    const int M,
    const int pos0
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;
    const int n = min(M, 3);
    for (int i = 0; i < n; ++i) {
        const int m = M - n + i;
        conv_ring[(long)((pos0 + m) & 15) * C + c] = raw_save[(long)m * C + c];
    }
}

// Kimi delta recurrence, FP32 state [H, 128, 128]. One subgroup owns one value row v; lanes hold key dimensions
// j*16+lane in float8 registers. a_in is the raw forget projection [M, H*128] BF16 (before dt_bias/sigmoid);
// b_in is [M, H] BF16. Grid (H, 16), local (128): subgroups 0..7 cover v rows vblk*8+sg.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_kda_step_f32(
    global const ushort* restrict qkv_conv, // [M, 3*H*128]
    global const ushort* restrict a_in,     // [M, H*128]
    global const ushort* restrict b_in,     // [M, H]
    global const float* restrict A_log,     // [H]
    global const float* restrict dt_bias,   // [H*128]
    global float* restrict S_state,         // [H, 128, 128]
    global ushort* restrict o_out,          // [M, H*128]
    const int M,
    const int H,
    const float lower_bound,
    const int commit_state,
    const int write_out
) {
    const int hv = (int)get_group_id(0);
    const int vblk = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int v = vblk * 8 + sg;
    const int qd = H * 128;
    const int cd = 3 * qd;
    const float a_exp = exp(A_log[hv]);
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    const long s_off = ((long)hv * 128 + v) * 128;
    global uint* s_ptr = (global uint*)(S_state + s_off);
    float8 s_row = as_float8(intel_sub_group_block_read8(s_ptr));

    for (int t = 0; t < M; ++t) {
        global const ushort* row = qkv_conv + (long)t * cd;
        const float8 qv0 = g5_bf16x8(intel_sub_group_block_read_us8(row + (long)hv * 128));
        const float8 kv0 = g5_bf16x8(intel_sub_group_block_read_us8(row + (long)(qd + hv * 128)));
        float8 qv = qv0;
        float8 kv = kv0;
        const float q_sq = sub_group_reduce_add(g5_dot8(qv, qv));
        const float k_sq = sub_group_reduce_add(g5_dot8(kv, kv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        kv *= rsqrt(k_sq + 1e-6f);

        // The 8 key dimensions owned by this lane are j*16+lane. dt_bias is per key dimension.
        float8 xv;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kd = j * 16 + lane;
            xv[j] = g5_bf2f(a_in[(long)t * qd + hv * 128 + kd]) + dt_bias[hv * 128 + kd];
        }
        const float8 sig = 1.0f / (1.0f + exp(-a_exp * xv));
        // g is a negative log-decay gate in the HF implementation; the multiplicative state decay is exp(g).
        const float8 decay = exp(lower_bound * sig);
        const float beta = 1.0f / (1.0f + exp(-g5_bf2f(b_in[(long)t * H + hv])));
        const float v_val = g5_bf2f(row[2 * qd + hv * 128 + v]);

        s_row *= decay;
        const float kv_mem = sub_group_reduce_add(g5_dot8(s_row, kv));
        const float delta = (v_val - kv_mem) * beta;
        s_row = fma((float8)(delta), kv, s_row);
        if (write_out) {
            const float o_val = sub_group_reduce_add(g5_dot8(s_row, qv));
            if (lane == 0) o_out[(long)t * qd + hv * 128 + v] = g5_f2bf(o_val);
        }
    }
    if (commit_state) intel_sub_group_block_write8(s_ptr, as_uint8(s_row));
}

// Per-(head, token) KDA pre-pass: normalizes q/k and computes the per-key decay and beta ONCE instead of
// once per value row (128x fewer exp/rsqrt calls in the recurrence). Outputs are FP32 arrays in natural
// [M, H, 128] / [M, H] layout. Grid (H, M, 1), local 16 (one subgroup per (head, t)).
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_kda_prep_f32(
    global const ushort* restrict qkv_conv, // [M, 3*H*128]
    global const ushort* restrict a_in,     // [M, H*128]
    global const ushort* restrict b_in,     // [M, H]
    global const float* restrict A_log,     // [H]
    global const float* restrict dt_bias,   // [H*128]
    global float* restrict q_hat,           // [M, H, 128] FP32
    global float* restrict k_hat,           // [M, H, 128] FP32
    global float* restrict decay_out,       // [M, H, 128] FP32
    global float* restrict beta_out,        // [M, H] FP32
    const int M,
    const int H,
    const float lower_bound
) {
    const int hv = (int)get_group_id(0);
    const int t = (int)get_group_id(1);
    if (hv >= H || t >= M) return;
    const int lane = (int)get_sub_group_local_id();
    const int qd = H * 128;
    const int cd = 3 * qd;
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    global const ushort* row = qkv_conv + (long)t * cd;
    const float8 qv0 = g5_bf16x8(intel_sub_group_block_read_us8(row + (long)hv * 128));
    const float8 kv0 = g5_bf16x8(intel_sub_group_block_read_us8(row + (long)(qd + hv * 128)));
    float8 qv = qv0;
    float8 kv = kv0;
    const float q_sq = sub_group_reduce_add(g5_dot8(qv, qv));
    const float k_sq = sub_group_reduce_add(g5_dot8(kv, kv));
    qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
    kv *= rsqrt(k_sq + 1e-6f);

    const float beta = 1.0f / (1.0f + native_exp(-g5_bf2f(b_in[(long)t * H + hv])));

    const long off = ((long)t * H + hv) * 128;
    intel_sub_group_block_write8((global uint*)(q_hat + off), as_uint8(qv));
    intel_sub_group_block_write8((global uint*)(k_hat + off), as_uint8(kv));
    if (lane == 0) beta_out[(long)t * H + hv] = beta;

    // lower_bound > 0 signals chunkwise WY prefill follows: kda_chunk_prep computes cumulative log-decay
    // directly from a_in, so skip reading a_in / writing the 16 MiB decay_out strip completely.
    if (lower_bound <= 0.0f) {
        const float a_exp = native_exp(A_log[hv]);
        const ushort8 ab = intel_sub_group_block_read_us8(a_in + (long)t * qd + hv * 128);
        float8 xv;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kd = j * 16 + lane;
            xv[j] = g5_bf2f(ab[j]) + dt_bias[hv * 128 + kd];
        }
        const float8 sig = 1.0f / (1.0f + native_exp(-a_exp * xv));
        const float8 decay = native_exp(lower_bound * sig);
        intel_sub_group_block_write8((global uint*)(decay_out + off), as_uint8(decay));
    }
}

// Precomputed KDA recurrence: 16 value rows per work-group (one subgroup per value row), sharing one SLM
// copy of q_hat/k_hat/decay per token across all 16 subgroups. Grid (H, 8, 1), local 256.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_kda_step_prepped_f32(
    global const ushort* restrict qkv_conv, // [M, 3*H*128] (v rows only)
    global const float* restrict q_hat,     // [M, H, 128] FP32
    global const float* restrict k_hat,     // [M, H, 128] FP32
    global const float* restrict decay_in,  // [M, H, 128] FP32
    global const float* restrict beta_in,   // [M, H] FP32
    global float* restrict S_state,         // [H, 128, 128]
    global ushort* restrict o_out,          // [M, H*128]
    const int M,
    const int H,
    const int commit_state,
    const int write_out
) {
    const int hv = (int)get_group_id(0);
    const int vblk = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int v = vblk * 16 + sg;
    const int qd = H * 128;
    const int cd = 3 * qd;

    local float q_slm[128];
    local float k_slm[128];
    local float d_slm[128];
    local float b_slm;
    local ushort o_slm[16];

    const long s_off = ((long)hv * 128 + v) * 128;
    global uint* s_ptr = (global uint*)(S_state + s_off);
    float8 s_row = as_float8(intel_sub_group_block_read8(s_ptr));

    for (int t = 0; t < M; ++t) {
        const long off = ((long)t * H + hv) * 128;
        if (lid < 128) {
            q_slm[lid] = q_hat[off + lid];
            d_slm[lid] = decay_in[off + lid];
        } else {
            k_slm[lid - 128] = k_hat[off + lid - 128];
        }
        if (lid == 0) b_slm = beta_in[(long)t * H + hv];
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 qv;
        float8 kv;
        float8 dec;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = j * 16 + lane;
            qv[j] = q_slm[d];
            kv[j] = k_slm[d];
            dec[j] = d_slm[d];
        }
        const float beta = b_slm;
        const float v_val = g5_bf2f(qkv_conv[(long)t * cd + 2 * qd + hv * 128 + v]);

        s_row *= dec;
        const float kv_mem = sub_group_reduce_add(g5_dot8(s_row, kv));
        const float delta = (v_val - kv_mem) * beta;
        s_row = fma((float8)(delta), kv, s_row);
        if (write_out) {
            const float o_val = sub_group_reduce_add(g5_dot8(s_row, qv));
            if (lane == 0) o_slm[sg] = g5_f2bf(o_val);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (write_out && sg == 0) {
            const ushort ov = o_slm[lane];
            intel_sub_group_block_write_us(o_out + (long)t * qd + hv * 128 + vblk * 16, ov);
        }
    }
    if (commit_state) intel_sub_group_block_write8(s_ptr, as_uint8(s_row));
}

// Barrier-free precomputed KDA recurrence. Same math, same operation order and same launch geometry as
// glm5_kda_step_prepped_f32 (so the results are bit-identical), but every subgroup reads the per-token q_hat /
// k_hat / decay / beta straight from global memory (the 16 subgroups of a work-group hit the same cache lines)
// instead of staging them in SLM, and each subgroup stores its own output element. There is no SLM and no
// barrier, so a subgroup never waits for the other 15 and can run ahead across tokens.
// Grid (H, 8, 1), local 256: subgroup sg of work-group (hv, vblk) owns value row v = vblk*16 + sg.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_kda_step_nobar_f32(
    global const ushort* restrict qkv_conv, // [M, 3*H*128] (v rows only)
    global const float* restrict q_hat,     // [M, H, 128] FP32
    global const float* restrict k_hat,     // [M, H, 128] FP32
    global const float* restrict decay_in,  // [M, H, 128] FP32
    global const float* restrict beta_in,   // [M, H] FP32
    global float* restrict S_state,         // [H, 128, 128]
    global ushort* restrict o_out,          // [M, H*128]
    const int M,
    const int H,
    const int commit_state,
    const int write_out
) {
    const int hv = (int)get_group_id(0);
    const int vblk = (int)get_group_id(1);
    const int sg = (int)get_local_id(0) >> 4;
    const int lane = (int)get_sub_group_local_id();
    const int v = vblk * 16 + sg;
    const int qd = H * 128;
    const int cd = 3 * qd;

    const long s_off = ((long)hv * 128 + v) * 128;
    global uint* s_ptr = (global uint*)(S_state + s_off);
    float8 s_row = as_float8(intel_sub_group_block_read8(s_ptr));

    for (int t = 0; t < M; ++t) {
        const long off = ((long)t * H + hv) * 128;
        // Lane l receives dimensions j*16+l in element j, the layout the recurrence keeps its state in.
        const float8 qv = as_float8(intel_sub_group_block_read8((global const uint*)(q_hat + off)));
        const float8 kv = as_float8(intel_sub_group_block_read8((global const uint*)(k_hat + off)));
        const float8 dec = as_float8(intel_sub_group_block_read8((global const uint*)(decay_in + off)));
        const float beta = beta_in[(long)t * H + hv];
        const float v_val = g5_bf2f(qkv_conv[(long)t * cd + 2 * qd + hv * 128 + v]);

        s_row *= dec;
        const float kv_mem = sub_group_reduce_add(g5_dot8(s_row, kv));
        const float delta = (v_val - kv_mem) * beta;
        s_row = fma((float8)(delta), kv, s_row);
        if (write_out) {
            const float o_val = sub_group_reduce_add(g5_dot8(s_row, qv));
            if (lane == 0) o_out[(long)t * qd + hv * 128 + v] = g5_f2bf(o_val);
        }
    }
    if (commit_state) intel_sub_group_block_write8(s_ptr, as_uint8(s_row));
}

// GLM gated RMSNorm: y = rmsnorm(o) * weight * sigmoid(gate). One subgroup per (head,row).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_kda_norm_gate_bf16(
    global const ushort* restrict o_in,   // [M, H*128]
    global const ushort* restrict gate,   // [M, H*128]
    global const ushort* restrict norm_w, // [128]
    global ushort* restrict y_out,        // [M, H*128]
    const int H,
    const float eps
) {
    const int hv = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const long off = ((long)m * H + hv) * 128;
    const ushort8 ob = intel_sub_group_block_read_us8(o_in + off);
    const ushort8 gb = intel_sub_group_block_read_us8(gate + off);
    const ushort8 wb = intel_sub_group_block_read_us8(norm_w);
    float ov[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) ov[j] = g5_bf2f(ob[j]);
    float part = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float tj = sub_group_reduce_add(ov[j] * ov[j]);
        if (lane == j) part = tj;
    }
    const float inv = rsqrt(sub_group_reduce_add(part) / 128.0f + eps);
    ushort yv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float z = g5_bf2f(gb[j]);
        yv[j] = g5_f2bf(ov[j] * inv * g5_bf2f(wb[j]) / (1.0f + exp(-z)));
    }
    intel_sub_group_block_write_us8(y_out + off, vload8(0, yv));
}

// Compress complete 4-token indexer groups. raw_kg is [Tvalid, 136] BF16 (128 key dims + 8 fp32-as-bf16-pair? no:
// this kernel consumes keys and fp32 gates separately), where rows are contiguous valid tokens. For each complete
// group g, weights = softmax(gate[r] + ape[r, :], axis r), out = sum_r weight[r] * key[r].
// Grid (ceil(groups*128/256)), local 256.
kernel void glm5_index_compress4_bf16(
    global const ushort* restrict keys,  // [T, 128] BF16, physically contiguous valid rows
    global const float* restrict gates,  // [T, 128] F32
    global const float* restrict ape,    // [4, 128] F32
    global ushort* restrict out,         // [groups, 128] BF16
    const int groups
) {
    const int i = (int)get_global_id(0);
    const int n = groups * 128;
    if (i >= n) return;
    const int g = i >> 7;
    const int d = i & 127;
    float w[4];
    float mx = -INFINITY;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        w[r] = gates[(long)(g * 4 + r) * 128 + d] + ape[r * 128 + d];
        mx = fmax(mx, w[r]);
    }
    float den = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) { w[r] = exp(w[r] - mx); den += w[r]; }
    float acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) acc = fma(w[r] / den, g5_bf2f(keys[(long)(g * 4 + r) * 128 + d]), acc);
    out[i] = g5_f2bf(acc);
}

// LayerNorm with weight and bias (indexer k_norm), FP32 accumulation, BF16 rows. One work-group per row.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_layernorm_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global const ushort* restrict b,
    global ushort* restrict y,
    const int N,
    const float eps
) {
    const int row = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    global const ushort* xr = x + (long)row * N;
    local float red[256];
    float ss = 0.0f, sm = 0.0f;
    for (int i = lid; i < N; i += 256) {
        const float v = g5_bf2f(xr[i]);
        sm += v;
        ss = fma(v, v, ss);
    }
    red[lid] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = red[0] / (float)N;
    barrier(CLK_LOCAL_MEM_FENCE);
    red[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(red[0] / (float)N - mean * mean + eps);
    global ushort* yr = y + (long)row * N;
    for (int i = lid; i < N; i += 256)
        yr[i] = g5_f2bf((g5_bf2f(xr[i]) - mean) * inv * g5_bf2f(w[i]) + g5_bf2f(b[i]));
}

// Expand compressed-group selections into physical token indices and append the always-selected unfinished tail.
// topk_in is [M,KG] compressed group ids (or -1); out is [M,KG*4+3]. pos0 is the absolute position of row 0.
kernel void glm5_index_expand4_bf16(
    global const int* restrict topk_in,
    global int* restrict out,
    const int M,
    const int KG,
    const int pos0
) {
    const int s = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (s >= M) return;
    global int* orow = out + (long)s * (KG * 4 + 3);
    for (int g = lid; g < KG; g += 256) {
        const int v = topk_in[(long)s * KG + g];
        for (int r = 0; r < 4; ++r) orow[g * 4 + r] = v < 0 ? -1 : v * 4 + r;
    }
    if (lid < 3) {
        const int pos = pos0 + s;
        const int complete = (pos + 1) / 4;
        const int t = complete * 4 + lid;
        orow[KG * 4 + lid] = t <= pos ? t : -1;
    }
}




// ------------------------------------------------------------------------------------------------------------
// GLM-5.3 runtime helper kernels. These are deliberately simple, shape-independent kernels used by the first
// correctness engine; hot projections still use the XMX BF16 / native EXL3 kernels of the shared packs.
// ------------------------------------------------------------------------------------------------------------

// Native FP8 e4m3 [128,128] scale_inv linear: y[m,n] = sum_kb scale[n/128,kb] * sum_{k in kb} x[m,k] * w[n,k].
// Activations stay BF16 (the checkpoint's FP8 tensors are weight-only). 8 sub-groups (8 output columns) per
// work-group share each 128-element activation tile in SLM and stream 128-byte coalesced weight blocks with
// intel_sub_group_block_read2 when K % 128 == 0, reducing across the sub-group once at the end of K.
inline float g5_e4m3_to_f_raw(uint c) {
    ushort h = (ushort)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
    return convert_float(as_half(h));
}
inline float g5_e4m3_to_f(uint c) {
    return g5_e4m3_to_f_raw(c) * 256.0f;
}
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_fp8w128_linear_bf16(
    global const ushort* restrict x,     // [M,K] BF16
    global const uchar* restrict w,      // [N,K] e4m3
    global const float* restrict scales, // [ceil(N/128),ceil(K/128)] F32 scale_inv
    global ushort* restrict y,           // [M,N] BF16 (or F32 when out_f32)
    const int M, const int N, const int K, const int out_f32
) {
    const int m = (int)get_group_id(1);
    if (m >= M) return;
    local float x_slm[128];
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n = (int)get_group_id(0) * 8 + sg;
    const int ksb = (K + 127) >> 7;
    const bool full_blk = ((K & 127) == 0);
    const global ushort* xm = x + (long)m * K;
    const global uchar* wn = (n < N) ? (w + (long)n * K) : w;
    const global float* scn = (n < N) ? (scales + (long)(n >> 7) * ksb) : scales;
    const int base0 = lane << 2;
    const int base1 = 64 + base0;
    float acc = 0.0f;
    for (int kb = 0; kb < ksb; ++kb) {
        const int k0 = kb << 7;
        const int xk = k0 + lid;
        x_slm[lid] = (xk < K) ? g5_bf2f(xm[xk]) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (n < N) {
            float part = 0.0f;
            if (full_blk) {
                const uint2 blk = intel_sub_group_block_read2((global const uint*)(wn + k0));
                const uint u0 = blk.s0;
                const uint u1 = blk.s1;
                part = fma(x_slm[base0 + 0], g5_e4m3_to_f_raw(u0 & 0xFFu), part);
                part = fma(x_slm[base0 + 1], g5_e4m3_to_f_raw((u0 >> 8) & 0xFFu), part);
                part = fma(x_slm[base0 + 2], g5_e4m3_to_f_raw((u0 >> 16) & 0xFFu), part);
                part = fma(x_slm[base0 + 3], g5_e4m3_to_f_raw(u0 >> 24), part);
                part = fma(x_slm[base1 + 0], g5_e4m3_to_f_raw(u1 & 0xFFu), part);
                part = fma(x_slm[base1 + 1], g5_e4m3_to_f_raw((u1 >> 8) & 0xFFu), part);
                part = fma(x_slm[base1 + 2], g5_e4m3_to_f_raw((u1 >> 16) & 0xFFu), part);
                part = fma(x_slm[base1 + 3], g5_e4m3_to_f_raw(u1 >> 24), part);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int off = lane + j * 16;
                    if (k0 + off < K) {
                        part = fma(x_slm[off], g5_e4m3_to_f_raw(wn[k0 + off]), part);
                    }
                }
            }
            acc = fma(part, scn[kb] * 256.0f, acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (n < N) {
        acc = sub_group_reduce_add(acc);
        if (lane == 0) {
            if (out_f32) ((global float*)y)[(long)m * N + n] = acc;
            else y[(long)m * N + n] = g5_f2bf(acc);
        }
    }
}

inline ushort g5_e4m3_raw_bf16(uint c) {
    ushort h = (ushort)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
    return (ushort)(as_uint(convert_float(as_half(h))) >> 16);
}

// Multi-row Xe2 XMX DPAS FP8 e4m3 [128,128] scale_inv GEMM:
//   32M x 64N workgroup tile (8 subgroups, Local=128, 13.0 KiB double-buffered SLM -> 8 WGs/XeCore at 128-GRF),
//   2D L2 group swizzling (GROUP_M=8 -> 256-row L2 weight reuse), exact 0-ULP E4M3->BF16 unpack, and per-128x128
//   FP32 block scale multiply. Grid: (ceil(N/64), ceil(M/32), 1), Local: (128, 1, 1).
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_fp8w128_xmx_bf16(
    global const ushort* restrict x,     // [M,K] BF16
    global const uchar* restrict w,      // [N,K] e4m3
    global const float* restrict scales, // [ceil(N/128),ceil(K/128)] F32 scale_inv
    global ushort* restrict y,           // [M,N] BF16 (or F32 when out_f32)
    const int M, const int N, const int K, const int out_f32
) {
    const int num_pid_n = (N + 63) >> 6;
    const int num_pid_m = (M + 31) >> 5;
    const int pid = (int)get_group_id(0) + (int)get_group_id(1) * num_pid_n;
    const int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;
    const int n_base = pid_n << 6;
    const int m_base = pid_m << 5;
    if (n_base >= N || m_base >= M) return;

    local ushort a_slm[2][32][34];
    local uint b_slm[2][4][16][17];

    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_n = sg >> 1;
    const int sg_m = sg & 1;
    const bool two_m = (M - m_base) > 16;
    const int r0 = two_m ? (sg_m << 4) : (sg_m << 3);

    const int ar = lid >> 2;
    const int ac = (lid & 3) << 3;
    const int gm = m_base + ar;

    const int br = lid >> 1;
    const int bh = lid & 1;
    const int gn = n_base + br;
    const int bsg = br >> 4;
    const int blane = br & 15;
    const int bp0 = bh << 3;

    const int ksb = (K + 127) >> 7;
    const global float* sc_row = scales + (long)(n_base >> 7) * ksb;

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    int step = 0;

    for (int kb = 0; kb < ksb; ++kb) {
        const int k_base = kb << 7;
        float8 blk0 = (float8)(0.0f);
        float8 blk1 = (float8)(0.0f);

        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = k_base + (ks << 5);
            if (k0 >= K) break;
            const int bank = step & 1;
            ++step;

            if (gm < M && k0 + ac + 8 <= K) {
                const ushort8 av = vload8(0, x + (size_t)gm * (size_t)K + (size_t)(k0 + ac));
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
                for (int j = 0; j < 8; ++j) {
                    const int kk = k0 + ac + j;
                    a_slm[bank][ar][ac + j] = (gm < M && kk < K) ? x[(size_t)gm * (size_t)K + (size_t)kk] : (ushort)0;
                }
            }

            const int wk0 = k0 + (bh << 4);
            if (gn < N && wk0 + 16 <= K) {
                const uchar16 wv = vload16(0, w + (size_t)gn * (size_t)K + (size_t)wk0);
                const uchar wb[16] = {
                    wv.s0, wv.s1, wv.s2, wv.s3, wv.s4, wv.s5, wv.s6, wv.s7,
                    wv.s8, wv.s9, wv.sa, wv.sb, wv.sc, wv.sd, wv.se, wv.sf
                };
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const uint lo = (uint)g5_e4m3_raw_bf16((uint)wb[2 * p]);
                    const uint hi = (uint)g5_e4m3_raw_bf16((uint)wb[2 * p + 1]);
                    b_slm[bank][bsg][bp0 + p][blane] = lo | (hi << 16);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int kk0 = wk0 + 2 * p;
                    const uint lo = (gn < N && kk0 < K) ? (uint)g5_e4m3_raw_bf16((uint)w[(size_t)gn * (size_t)K + (size_t)kk0]) : 0u;
                    const uint hi = (gn < N && kk0 + 1 < K) ? (uint)g5_e4m3_raw_bf16((uint)w[(size_t)gn * (size_t)K + (size_t)(kk0 + 1)]) : 0u;
                    b_slm[bank][bsg][bp0 + p][blane] = lo | (hi << 16);
                }
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            const int8 b0 = (int8)(
                (int)b_slm[bank][sg_n][0][lane], (int)b_slm[bank][sg_n][1][lane],
                (int)b_slm[bank][sg_n][2][lane], (int)b_slm[bank][sg_n][3][lane],
                (int)b_slm[bank][sg_n][4][lane], (int)b_slm[bank][sg_n][5][lane],
                (int)b_slm[bank][sg_n][6][lane], (int)b_slm[bank][sg_n][7][lane]);
            const int8 b1 = (int8)(
                (int)b_slm[bank][sg_n][8][lane],  (int)b_slm[bank][sg_n][9][lane],
                (int)b_slm[bank][sg_n][10][lane], (int)b_slm[bank][sg_n][11][lane],
                (int)b_slm[bank][sg_n][12][lane], (int)b_slm[bank][sg_n][13][lane],
                (int)b_slm[bank][sg_n][14][lane], (int)b_slm[bank][sg_n][15][lane]);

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
            blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, blk0);
            blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, blk0);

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
                blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, blk1);
                blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, blk1);
            }
        }

        const float sc = sc_row[kb] * 256.0f;
        acc0 = fma(blk0, (float8)(sc), acc0);
        if (two_m) acc1 = fma(blk1, (float8)(sc), acc1);
    }

    const int col = n_base + (sg_n << 4) + lane;
    if (col < N) {
        const float v0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m_base + r0 + r;
            if (row < M) {
                if (out_f32) ((global float*)y)[(size_t)row * (size_t)N + (size_t)col] = v0[r];
                else y[(size_t)row * (size_t)N + (size_t)col] = g5_f2bf(v0[r]);
            }
        }
        if (two_m) {
            const float v1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_base + r0 + 8 + r;
                if (row < M) {
                    if (out_f32) ((global float*)y)[(size_t)row * (size_t)N + (size_t)col] = v1[r];
                    else y[(size_t)row * (size_t)N + (size_t)col] = g5_f2bf(v1[r]);
                }
            }
        }
    }
}


// High-throughput prefill Xe2 XMX DPAS FP8 e4m3 [128,128] scale_inv GEMM:
//   256M x 128N workgroup tile (32 SGs = 8x4, Local=512, 256-GRF, 32Mx32N/SG),
//   ZERO SLM, ZERO BARRIERS: hardware 2D block read (16b_32r16x2c) on A, hardware 2D block transpose
//   read (32b_16r8x1c) on W, dual-operand 2D block prefetch (A + W, 2 K-steps ahead), vectorized
//   2-element E4M3->BF16 register unpack (convert_float2(as_half2(...))), 2D L2 panel swizzle (panel_n=8).
//   100% bit-exact (0-ULP) with glm5_fp8w128_xmx_bf16.
//   Requires K % 64 == 0 and 64B-aligned x. Grid: (ceil(N/128), ceil(M/256), 1), Local: (512, 1, 1).
#ifndef GLM5_DECODE128_ONLY
inline int g5_e4m3_x2_to_bf16(const uint u16) {
    const uint p = ((u16 & 0x007Fu) << 7) | ((u16 & 0x0080u) << 8)
                 | ((u16 & 0x7F00u) << 15) | ((u16 & 0x8000u) << 16);
    const float2 f = convert_float2(as_half2(p));
    return (int)((as_uint(f.x) >> 16) | (as_uint(f.y) & 0xFFFF0000u));
}
inline int8 g5_w4_e4m3_to_bf16(const uint w0, const uint w1, const uint w2, const uint w3) {
    return (int8)(
        g5_e4m3_x2_to_bf16(w0 & 0xFFFFu), g5_e4m3_x2_to_bf16(w0 >> 16),
        g5_e4m3_x2_to_bf16(w1 & 0xFFFFu), g5_e4m3_x2_to_bf16(w1 >> 16),
        g5_e4m3_x2_to_bf16(w2 & 0xFFFFu), g5_e4m3_x2_to_bf16(w2 >> 16),
        g5_e4m3_x2_to_bf16(w3 & 0xFFFFu), g5_e4m3_x2_to_bf16(w3 >> 16));
}

__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_fp8w128_xmx_bf16_512(
    global const ushort* restrict x,     // [M,K] BF16
    global const uchar* restrict w,      // [N,K] e4m3
    global const float* restrict scales, // [ceil(N/128),ceil(K/128)] F32 scale_inv
    global ushort* restrict y,           // [M,N] BF16 (or F32 when out_f32)
    const int M, const int N, const int K, const int out_f32
) {
    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    int wg_x = (int)get_group_id(0);
    int wg_y = (int)get_group_id(1);
    if (gx_tot > 1) {
        const int lin_wg = wg_y * gx_tot + wg_x;
        const int panel_n = 8;
        const int wg_per_panel = panel_n * gy_tot;
        const int panel_id = lin_wg / wg_per_panel;
        const int rem      = lin_wg - panel_id * wg_per_panel;
        const int first_nx = panel_id * panel_n;
        const int pn_w     = min(panel_n, gx_tot - first_nx);
        wg_y = rem / pn_w;
        wg_x = first_nx + (rem - wg_y * pn_w);
    }

    const int n_base = wg_x << 7;
    const int m_base = wg_y << 8;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int m0   = m_base + (sg_m << 5);
    const int n0   = n_base + (sg_n << 5);
    if (m0 >= M || n0 >= N) return;
    const bool live1 = (n0 + 16 < N);
    const int  n1_s  = live1 ? (n0 + 16) : n0;

    const int ksb = (K + 127) >> 7;
    const int x_pitch = K << 1;
    const global float* sc_row = scales + (size_t)(n_base >> 7) * (size_t)ksb;

    if (sg_n == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(0, m0));
        if (32 < K) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(32, m0));
        }
    }
    if (sg_m == 0) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w, K, N, K, (int2)(0, n0));
        if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w, K, N, K, (int2)(0, n1_s));
        if (64 < K) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w, K, N, K, (int2)(16, n0));
            if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w, K, N, K, (int2)(16, n1_s));
        }
    }

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    float8 acd0 = (float8)(0.0f), acd1 = (float8)(0.0f), acd2 = (float8)(0.0f), acd3 = (float8)(0.0f);

    #define G5F_MM(AB, OFF, B0, B1, C, D) { \
        const short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
        C = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B0, C); \
        D = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B1, D); }

    __attribute__((opencl_unroll_hint(1)))
    for (int kb = 0; kb < ksb; ++kb) {
        const int k_base = kb << 7;
        float8 blk0 = (float8)(0.0f), blk1 = (float8)(0.0f), blk2 = (float8)(0.0f), blk3 = (float8)(0.0f);
        float8 bld0 = (float8)(0.0f), bld1 = (float8)(0.0f), bld2 = (float8)(0.0f), bld3 = (float8)(0.0f);

        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = k_base + (ks << 5);
            if (k0 >= K) break;

            if (sg_n == 0 && k0 + 64 < K) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(k0 + 64, m0));
            }
            if (sg_m == 0 && ((ks & 1) == 0) && k0 + 128 < K) {
                const int kp = (k0 + 128) >> 2;
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w, K, N, K, (int2)(kp, n0));
                if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w, K, N, K, (int2)(kp, n1_s));
            }

            ushort a0[64];
            uint w0[8], w1[8];
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(k0, m0), a0);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w, K, N, K, (int2)(k0 >> 2, n0),   w0);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)w, K, N, K, (int2)(k0 >> 2, n1_s), w1);

            {
                const int8 b0 = g5_w4_e4m3_to_bf16(w0[0], w0[1], w0[2], w0[3]);
                const int8 b1 = g5_w4_e4m3_to_bf16(w1[0], w1[1], w1[2], w1[3]);
                G5F_MM(a0,  0, b0, b1, blk0, bld0);
                G5F_MM(a0,  8, b0, b1, blk1, bld1);
                G5F_MM(a0, 16, b0, b1, blk2, bld2);
                G5F_MM(a0, 24, b0, b1, blk3, bld3);
            }
            {
                const int8 b0 = g5_w4_e4m3_to_bf16(w0[4], w0[5], w0[6], w0[7]);
                const int8 b1 = g5_w4_e4m3_to_bf16(w1[4], w1[5], w1[6], w1[7]);
                G5F_MM(a0, 32, b0, b1, blk0, bld0);
                G5F_MM(a0, 40, b0, b1, blk1, bld1);
                G5F_MM(a0, 48, b0, b1, blk2, bld2);
                G5F_MM(a0, 56, b0, b1, blk3, bld3);
            }
        }

        const float sc = sc_row[kb] * 256.0f;
        acc0 = fma(blk0, (float8)(sc), acc0);
        acc1 = fma(blk1, (float8)(sc), acc1);
        acc2 = fma(blk2, (float8)(sc), acc2);
        acc3 = fma(blk3, (float8)(sc), acc3);
        acd0 = fma(bld0, (float8)(sc), acd0);
        acd1 = fma(bld1, (float8)(sc), acd1);
        acd2 = fma(bld2, (float8)(sc), acd2);
        acd3 = fma(bld3, (float8)(sc), acd3);
    }

    #undef G5F_MM

    if (!out_f32 && ((N & 31) == 0) && (m0 + 32 <= M)) {
        #define G5F_ST2(C, D, ROFF) { \
            ushort _y0[8], _y1[8]; \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { _y0[_r] = g5_f2bf((C)[_r]); _y1[_r] = g5_f2bf((D)[_r]); } \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)y, N * 2, M, N * 2, (int2)(n0,      m0 + (ROFF)), _y0); \
            if (live1) intel_sub_group_2d_block_write_16b_8r16x1c((global void*)y, N * 2, M, N * 2, (int2)(n0 + 16, m0 + (ROFF)), _y1); \
        }
        G5F_ST2(acc0, acd0,  0);
        G5F_ST2(acc1, acd1,  8);
        G5F_ST2(acc2, acd2, 16);
        G5F_ST2(acc3, acd3, 24);
        #undef G5F_ST2
    } else {
        const int col0 = n0 + lane;
        const int col1 = n0 + 16 + lane;
        const bool ok0 = (col0 < N);
        const bool ok1 = (col1 < N);
        #define G5F_SC2(C, D, ROFF) { \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                const int _gm = m0 + (ROFF) + _r; \
                if (_gm < M) { \
                    if (out_f32) { \
                        if (ok0) ((global float*)y)[(size_t)_gm * (size_t)N + (size_t)col0] = (C)[_r]; \
                        if (ok1) ((global float*)y)[(size_t)_gm * (size_t)N + (size_t)col1] = (D)[_r]; \
                    } else { \
                        if (ok0) y[(size_t)_gm * (size_t)N + (size_t)col0] = g5_f2bf((C)[_r]); \
                        if (ok1) y[(size_t)_gm * (size_t)N + (size_t)col1] = g5_f2bf((D)[_r]); \
                    } \
                } \
            } \
        }
        G5F_SC2(acc0, acd0,  0);
        G5F_SC2(acc1, acd1,  8);
        G5F_SC2(acc2, acd2, 16);
        G5F_SC2(acc3, acd3, 24);
        #undef G5F_SC2
    }
}
#endif  // GLM5_DECODE128_ONLY

// Grouped multi-expert variant of glm5_fp8w128_xmx_bf16: one y-group per <=32-row expert tile.
// Grid: (ceil(N/64), n_tiles, 1), Local: (128, 1, 1). Prefill-only: keep the lean decode128 twin free of it.
#ifndef GLM5_DECODE128_ONLY
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_fp8w128_xmx_grouped_bf16(
    global const ushort* restrict x,     // [P,K] BF16 pair rows
    global const uchar* restrict slab,   // expert slab base
    global const int* restrict tiles,    // [n_tiles,3] slot,row0,rows (rows <= 32)
    global ushort* restrict y,           // [P,N] BF16 (or F32 when out_f32)
    const long slot_stride, const long weight_off, const long scale_off,
    const int N, const int K, const int out_f32
) {
    const int tile = (int)get_group_id(1);
    const int slot = tiles[tile * 3 + 0];
    const int row0 = tiles[tile * 3 + 1];
    const int M = tiles[tile * 3 + 2];
    if (M <= 0) return;
    x += (size_t)row0 * (size_t)K;
    y = (global ushort*)((global uchar*)y + (size_t)row0 * (size_t)N * (out_f32 ? 4u : 2u));
    global const uchar* w = slab + (ulong)slot * (ulong)slot_stride + (ulong)weight_off;
    global const float* scales = (global const float*)(slab + (ulong)slot * (ulong)slot_stride + (ulong)scale_off);
    const int n_base = (int)get_group_id(0) << 6;
    const int m_base = 0;
    if (n_base >= N) return;

    local ushort a_slm[2][32][34];
    local uint b_slm[2][4][16][17];

    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_n = sg >> 1;
    const int sg_m = sg & 1;
    const bool two_m = (M - m_base) > 16;
    const int r0 = two_m ? (sg_m << 4) : (sg_m << 3);

    const int ar = lid >> 2;
    const int ac = (lid & 3) << 3;
    const int gm = m_base + ar;

    const int br = lid >> 1;
    const int bh = lid & 1;
    const int gn = n_base + br;
    const int bsg = br >> 4;
    const int blane = br & 15;
    const int bp0 = bh << 3;

    const int ksb = (K + 127) >> 7;
    const global float* sc_row = scales + (long)(n_base >> 7) * ksb;

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    int step = 0;

    for (int kb = 0; kb < ksb; ++kb) {
        const int k_base = kb << 7;
        float8 blk0 = (float8)(0.0f);
        float8 blk1 = (float8)(0.0f);

        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = k_base + (ks << 5);
            if (k0 >= K) break;
            const int bank = step & 1;
            ++step;

            if (gm < M && k0 + ac + 8 <= K) {
                const ushort8 av = vload8(0, x + (size_t)gm * (size_t)K + (size_t)(k0 + ac));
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
                for (int j = 0; j < 8; ++j) {
                    const int kk = k0 + ac + j;
                    a_slm[bank][ar][ac + j] = (gm < M && kk < K) ? x[(size_t)gm * (size_t)K + (size_t)kk] : (ushort)0;
                }
            }

            const int wk0 = k0 + (bh << 4);
            if (gn < N && wk0 + 16 <= K) {
                const uchar16 wv = vload16(0, w + (size_t)gn * (size_t)K + (size_t)wk0);
                const uchar wb[16] = {
                    wv.s0, wv.s1, wv.s2, wv.s3, wv.s4, wv.s5, wv.s6, wv.s7,
                    wv.s8, wv.s9, wv.sa, wv.sb, wv.sc, wv.sd, wv.se, wv.sf
                };
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const uint lo = (uint)g5_e4m3_raw_bf16((uint)wb[2 * p]);
                    const uint hi = (uint)g5_e4m3_raw_bf16((uint)wb[2 * p + 1]);
                    b_slm[bank][bsg][bp0 + p][blane] = lo | (hi << 16);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int kk0 = wk0 + 2 * p;
                    const uint lo = (gn < N && kk0 < K) ? (uint)g5_e4m3_raw_bf16((uint)w[(size_t)gn * (size_t)K + (size_t)kk0]) : 0u;
                    const uint hi = (gn < N && kk0 + 1 < K) ? (uint)g5_e4m3_raw_bf16((uint)w[(size_t)gn * (size_t)K + (size_t)(kk0 + 1)]) : 0u;
                    b_slm[bank][bsg][bp0 + p][blane] = lo | (hi << 16);
                }
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            const int8 b0 = (int8)(
                (int)b_slm[bank][sg_n][0][lane], (int)b_slm[bank][sg_n][1][lane],
                (int)b_slm[bank][sg_n][2][lane], (int)b_slm[bank][sg_n][3][lane],
                (int)b_slm[bank][sg_n][4][lane], (int)b_slm[bank][sg_n][5][lane],
                (int)b_slm[bank][sg_n][6][lane], (int)b_slm[bank][sg_n][7][lane]);
            const int8 b1 = (int8)(
                (int)b_slm[bank][sg_n][8][lane],  (int)b_slm[bank][sg_n][9][lane],
                (int)b_slm[bank][sg_n][10][lane], (int)b_slm[bank][sg_n][11][lane],
                (int)b_slm[bank][sg_n][12][lane], (int)b_slm[bank][sg_n][13][lane],
                (int)b_slm[bank][sg_n][14][lane], (int)b_slm[bank][sg_n][15][lane]);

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
            blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, blk0);
            blk0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, blk0);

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
                blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, blk1);
                blk1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, blk1);
            }
        }

        const float sc = sc_row[kb] * 256.0f;
        acc0 = fma(blk0, (float8)(sc), acc0);
        if (two_m) acc1 = fma(blk1, (float8)(sc), acc1);
    }

    const int col = n_base + (sg_n << 4) + lane;
    if (col < N) {
        const float v0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m_base + r0 + r;
            if (row < M) {
                if (out_f32) ((global float*)y)[(size_t)row * (size_t)N + (size_t)col] = v0[r];
                else y[(size_t)row * (size_t)N + (size_t)col] = g5_f2bf(v0[r]);
            }
        }
        if (two_m) {
            const float v1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_base + r0 + 8 + r;
                if (row < M) {
                    if (out_f32) ((global float*)y)[(size_t)row * (size_t)N + (size_t)col] = v1[r];
                    else y[(size_t)row * (size_t)N + (size_t)col] = g5_f2bf(v1[r]);
                }
            }
        }
    }
}
#endif  // GLM5_DECODE128_ONLY


// sigmoid/noaux_tc router top-k. logits are raw router GEMM outputs [S,E] BF16 or F32; bias is F32 [E].
// Selection uses sigmoid(logit)+bias, while the weight is the un-biased sigmoid normalized over top-k and scaled.
__attribute__((reqd_work_group_size(256,1,1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_router_topk_sigmoid(
    global const ushort* restrict logits,
    global const float* restrict bias,
    global int* restrict out_idx,
    global float* restrict out_w,
    const int S, const int E, const int topk, const float route_scale, const int logits_f32
) {
    const int s = (int)get_group_id(0);
    if (s >= S) return;
    const int lid = (int)get_local_id(0);
    local float sel[512];
    for (int e = lid; e < E; e += 256) {
        const float z = logits_f32 ? ((global const float*)logits)[(long)s * E + e]
                                   : g5_bf2f(logits[(long)s * E + e]);
        sel[e] = 1.0f / (1.0f + exp(-z)) + bias[e];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float wsum = 0.0f;
        int ids[16];
        float ws[16];
        for (int k = 0; k < topk; ++k) {
            float best = -INFINITY;
            int bi = 0;
            for (int e = 0; e < E; ++e) {
                const float v = sel[e];
                if (v > best || (v == best && e < bi)) { best = v; bi = e; }
            }
            const float z = logits_f32 ? ((global const float*)logits)[(long)s * E + bi]
                                       : g5_bf2f(logits[(long)s * E + bi]);
            ids[k] = bi;
            ws[k] = 1.0f / (1.0f + exp(-z));
            wsum += ws[k];
            sel[bi] = -INFINITY;
        }
        for (int k = 0; k < topk; ++k) {
            out_idx[(long)s * topk + k] = ids[k];
            out_w[(long)s * topk + k] = route_scale * ws[k] / (wsum + 1e-20f);
        }
    }
}

// Parallel twin of glm5_router_topk_sigmoid: same arguments, same launch size, same result bit for bit. All 256
// threads score the experts (score = sigmoid(logit) + bias) into SLM; each of the topk picks is a 256-thread argmax
// with the serial kernel's exact rule (larger score, then lower id) reduced by 16-lane shuffles and a 16-entry SLM
// pass, and the winner is retired by writing -INFINITY over its score. Weights are formed from the stored sigmoids in
// pick order, so the sum and the normalization are the serial kernel's operations on the serial kernel's values.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_router_topk_sigmoid_par(
    global const ushort* restrict logits,
    global const float* restrict bias,
    global int* restrict out_idx,
    global float* restrict out_w,
    const int S, const int E, const int topk, const float route_scale, const int logits_f32
) {
    const int s = (int)get_group_id(0);
    if (s >= S) return;
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    local float s_sig[512];
    local float s_sc[512];
    local float s_red[16];
    local int s_rid[16];
    local int sel_id[16];
    local float sel_sig[16];
    for (int e = lid; e < E; e += 256) {
        const float z = logits_f32 ? ((global const float*)logits)[(long)s * E + e]
                                   : g5_bf2f(logits[(long)s * E + e]);
        const float sig = 1.0f / (1.0f + exp(-z));
        s_sig[e] = sig;
        s_sc[e] = sig + bias[e];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 0; k < topk; ++k) {
        // Each thread: best over its stride-256 experts.
        float best = -INFINITY;
        int bi = 0;
        for (int e = lid; e < E; e += 256) {
            const float v = s_sc[e];
            if (v > best || (v == best && e < bi)) { best = v; bi = e; }
        }
        // 16 lanes -> subgroup winner.
        for (int d = 8; d > 0; d >>= 1) {
            const float ov = sub_group_shuffle_xor(best, d);
            const int oi = (int)sub_group_shuffle_xor(bi, d);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) { s_red[sg] = best; s_rid[sg] = bi; }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Subgroup 0: 16 subgroup winners -> work-group winner.
        if (sg == 0) {
            best = s_red[lane];
            bi = s_rid[lane];
            for (int d = 8; d > 0; d >>= 1) {
                const float ov = sub_group_shuffle_xor(best, d);
                const int oi = (int)sub_group_shuffle_xor(bi, d);
                if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
            }
            if (lane == 0) {
                s_red[0] = best;
                s_rid[0] = bi;
                sel_id[k] = bi;
                sel_sig[k] = s_sig[bi];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) s_sc[s_rid[0]] = -INFINITY;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += sel_sig[k];
        for (int k = 0; k < topk; ++k) {
            out_idx[(long)s * topk + k] = sel_id[k];
            out_w[(long)s * topk + k] = route_scale * sel_sig[k] / (wsum + 1e-20f);
        }
    }
}

// Accumulate one contiguous pair-row run of one expert. One expert appears at most once in each token's
// top-k, so the rows of this launch never race on an accumulator row. Prefill-only like the grouped producer.
#ifndef GLM5_DECODE128_ONLY
kernel void glm5_moe_accum_pair_rows_bf16(
    global float* restrict acc,          // [S,H]
    global const ushort* restrict y,     // [P,H] contiguous pair rows
    global const int* restrict toks,     // [P] token row of each pair
    global const float* restrict weights,// [P] router weight of each pair
    const int row0, const int rows, const int H
) {
    const int i = (int)get_global_id(0);
    const int r = (int)get_group_id(1);
    if (i >= H || r >= rows) return;
    const int q = row0 + r;
    const int t = toks[q];
    acc[(long)t * H + i] += weights[q] * g5_bf2f(y[(size_t)q * (size_t)H + (size_t)i]);
}
#endif  // GLM5_DECODE128_ONLY

// Add the weighted output of one routed expert into an FP32 accumulator when that expert is selected.
kernel void glm5_moe_acc_expert_bf16(
    global float* restrict acc,          // [S,H]
    global const ushort* restrict y,     // [S,H]
    global const int* restrict ids,      // [S,topk]
    global const float* restrict weights,// [S,topk]
    const int expert, const int topk, const int H
) {
    const int i = (int)get_global_id(0);
    const int s = (int)get_group_id(1);
    if (i >= H) return;
    float w = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const int e = ids[(long)s * topk + k];
        if (e == expert) w = weights[(long)s * topk + k];
    }
    if (w != 0.0f) acc[(long)s * H + i] += w * g5_bf2f(y[(long)s * H + i]);
}

// out = acc + shared, BF16 rounding at the end. One item per element.
kernel void glm5_moe_finish_shared_bf16(
    global const float* restrict acc,
    global const ushort* restrict shared,
    global ushort* restrict out,
    const int n
) {
    const int i = (int)get_global_id(0);
    if (i >= n) return;
    out[i] = g5_f2bf(acc[i] + g5_bf2f(shared[i]));
}

// Collapse hc streams by their unweighted mean: out[t,d] = mean_j x[t,j,d].
kernel void glm5_hc_mean_bf16(
    global const ushort* restrict x,
    global ushort* restrict out,
    const int H, const int hc
) {
    const int d = (int)get_global_id(0);
    const int t = (int)get_group_id(1);
    if (d >= H) return;
    float s = 0.0f;
    for (int j = 0; j < hc; ++j) s += g5_bf2f(x[((long)t * hc + j) * H + d]);
    out[(long)t * H + d] = g5_f2bf(s / (float)hc);
}

// Back-project per-head q_nope into latent space: q_lat[h,j] = sum_i q[h,i] * wk[h,i,j].
// wk is the k_nope rows of kv_b_proj, laid out [H,256,512] row-major as in the checkpoint.
// Correctness-first scalar kernel: one work-item per (row, head, latent dim).
kernel void glm5_mla_qback_bf16(
    global const ushort* restrict q,   // [M,H*256]
    global const ushort* restrict wk,  // [H,256,512]
    global ushort* restrict out,       // [M,H*512]
    const int H
) {
    const int j = (int)get_global_id(0);
    const int h = (int)get_group_id(1);
    const int m = (int)get_group_id(2);
    if (j >= 512) return;
    float acc = 0.0f;
    for (int i = 0; i < 256; ++i) {
        acc = fma(g5_bf2f(q[((long)m * H + h) * 256 + i]),
                  g5_bf2f(wk[((long)h * 512 + i) * 512 + j]), acc);
    }
    out[((long)m * H + h) * 512 + j] = g5_f2bf(acc);
}

// Project per-head latent attention output to value space: v[h,i] = sum_j lat[h,j] * wv[h,i,j].
// wv is the v rows of kv_b_proj, laid out [H,256,512] row-major in the checkpoint.
// One 16-lane subgroup per (row, head, value dim) reduces along the contiguous K=512 axis; each lane reads
// two adjacent BF16 (64 contiguous bytes per subgroup per step) and sub_group_reduce_add folds the lanes.
// Grid (16, H, M), local 256 (16 subgroups per work-group, i = group_id(0)*16 + sub_group_id()).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_mla_vproj_bf16(
    global const ushort* restrict lat, // [M,H*512]
    global const ushort* restrict wv,  // [H,256,512]
    global ushort* restrict out,       // [M,H*256]
    const int H
) {
    const int i = (int)get_group_id(0) * 16 + (int)get_sub_group_id();
    if (i >= 256) return;
    const int lane = (int)get_sub_group_local_id();
    const int h = (int)get_group_id(1);
    const int m = (int)get_group_id(2);
    global const ushort* latrow = lat + ((long)m * H + h) * 512;
    global const ushort* wrow = wv + ((long)h * 512 + 256 + i) * 512;
    float acc = 0.0f;
    #pragma unroll
    for (int k = lane * 2; k < 512; k += 32) {
        const ushort2 lv = vload2(0, latrow + k);
        const ushort2 wv2 = vload2(0, wrow + k);
        acc = fma(g5_bf2f(lv.s0), g5_bf2f(wv2.s0), acc);
        acc = fma(g5_bf2f(lv.s1), g5_bf2f(wv2.s1), acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) out[((long)m * H + h) * 256 + i] = g5_f2bf(acc);
}

// Batched BF16 XMX back-projection: same math as glm5_mla_qback_bf16, tiled 32 rows x 128 columns per
// work-group (2 M blocks of 8 x 2 N panels of 16 per 16-lane subgroup). The k_nope weight rows of
// kv_b_proj [H*512, 512] are strided along K, so each lane gathers its column's 16 K values from 16
// coalesced row segments instead of repacking the weights. Grid (ceil(M/32) * 4, H, 1), local 128.
inline int8 g5_gather_col16(global const ushort* restrict base, const int col, const int k0) {
    uint w[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const ushort lo = base[(long)(k0 + 2 * t) * 512 + col];
        const ushort hi = base[(long)(k0 + 2 * t + 1) * 512 + col];
        w[t] = (uint)lo | ((uint)hi << 16);
    }
    return as_int8((uint8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]));
}
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_mla_qback_xmx_bf16(
    global const ushort* restrict q,    // [M, H*256]
    global const ushort* restrict kv_b, // [H*512, 512] BF16 kv_b_proj
    global ushort* restrict out,        // [M, H*512]
    const int M,
    const int H
) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int m_groups = (M + 31) / 32;
    const int lin = (int)get_group_id(0);
    const int h = (int)get_group_id(1);
    const int mb = lin % m_groups;
    const int nb = lin / m_groups;
    if (M <= 8) {
        const int col0 = nb * 128 + sg * 16 + lane;
        if (col0 >= 512) return;
        global const ushort* qbase = q + (long)h * 256;
        global const ushort* wbase = kv_b + (long)h * 512 * 512;
        const int x_pitch = H * 256 * 2;
        float8 c00 = (float8)(0.0f);
        for (int k0 = 0; k0 < 256; k0 += 32) {
            ushort ab0[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qbase, 256 * 2, M, x_pitch,
                                                       (int2)(k0, 0), ab0);
            const short8 x00 = as_short8(vload8(0, &ab0[0]));
            const short8 x01 = as_short8(vload8(0, &ab0[8]));
            const int8 w0 = g5_gather_col16(wbase, col0, k0);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            const int8 w1 = g5_gather_col16(wbase, col0, k0 + 16);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
        }
        global ushort* ybase = out + (long)h * 512;
        const long y_stride = (long)H * 512;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) ybase[(long)r * y_stride + col0] = g5_f2bf(c00[r]);
        }
        return;
    }
    const int m0 = mb * 32 + (sg >> 2) * 16;
    const int n0 = nb * 128 + (sg & 3) * 32;
    if (m0 >= M || n0 >= 512) return;
    const int col0 = n0 + lane, col1 = n0 + 16 + lane;
    const bool has_m1 = m0 + 8 < M;
    global const ushort* qbase = q + (long)h * 256;
    global const ushort* wbase = kv_b + (long)h * 512 * 512;
    const int x_pitch = H * 256 * 2;
    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;
    for (int k0 = 0; k0 < 256; k0 += 32) {
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qbase, 256 * 2, M, x_pitch,
                                                   (int2)(k0, m0), ab0);
        if (has_m1)
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qbase, 256 * 2, M, x_pitch,
                                                       (int2)(k0, m0 + 8), ab1);
        const short8 x00 = as_short8(vload8(0, &ab0[0]));
        const short8 x01 = as_short8(vload8(0, &ab0[8]));
        short8 x10 = x00, x11 = x01;
        if (has_m1) {
            x10 = as_short8(vload8(0, &ab1[0]));
            x11 = as_short8(vload8(0, &ab1[8]));
        }
        {
            const int8 w0 = g5_gather_col16(wbase, col0, k0);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            if (has_m1) c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c10);
            const int8 w1 = g5_gather_col16(wbase, col0, k0 + 16);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
            if (has_m1) c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c10);
        }
        {
            const int8 w0 = g5_gather_col16(wbase, col1, k0);
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c01);
            if (has_m1) c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c11);
            const int8 w1 = g5_gather_col16(wbase, col1, k0 + 16);
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c01);
            if (has_m1) c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c11);
        }
    }
    global ushort* ybase = out + (long)h * 512;
    const long y_stride = (long)H * 512;
    if (col0 < 512) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) ybase[(long)row * y_stride + col0] = g5_f2bf(c00[r]);
            const int row1 = row + 8;
            if (has_m1 && row1 < M) ybase[(long)row1 * y_stride + col0] = g5_f2bf(c10[r]);
        }
    }
    if (col1 < 512) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) ybase[(long)row * y_stride + col1] = g5_f2bf(c01[r]);
            const int row1 = row + 8;
            if (has_m1 && row1 < M) ybase[(long)row1 * y_stride + col1] = g5_f2bf(c11[r]);
        }
    }
}

// Batched BF16 XMX value projection: same math as glm5_mla_vproj_bf16, reading the v rows of kv_b_proj
// [H*512, 512] directly (row-major [N=256, K=512] per head, no repack). Grid (ceil(M/32) * 2, H, 1),
// local 128.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_mla_vproj_xmx_bf16(
    global const ushort* restrict lat,  // [M, H*512]
    global const ushort* restrict kv_b, // [H*512, 512] BF16 kv_b_proj
    global ushort* restrict out,        // [M, H*256]
    const int M,
    const int H
) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int m_groups = (M + 31) / 32;
    const int lin = (int)get_group_id(0);
    const int h = (int)get_group_id(1);
    const int mb = lin % m_groups;
    const int nb = lin / m_groups;
    if (M <= 8) {
        const int col0 = nb * 128 + sg * 16 + lane;
        if (col0 >= 256) return;
        global const ushort* latbase = lat + (long)h * 512;
        global const ushort* wbase = kv_b + (long)(h * 512 + 256) * 512;
        global const ushort* wrow0 = wbase + (long)col0 * 512;
        const int x_pitch = H * 512 * 2;
        float8 c00 = (float8)(0.0f);
        for (int k0 = 0; k0 < 512; k0 += 32) {
            ushort ab0[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)latbase, 512 * 2, M, x_pitch,
                                                       (int2)(k0, 0), ab0);
            const short8 x00 = as_short8(vload8(0, &ab0[0]));
            const short8 x01 = as_short8(vload8(0, &ab0[8]));
            const global uint4* wp = (const global uint4*)(wrow0 + k0);
            const int8 w0 = as_int8((uint8)(wp[0], wp[1]));
            const int8 w1 = as_int8((uint8)(wp[2], wp[3]));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
        }
        global ushort* ybase = out + (long)h * 256;
        const long y_stride = (long)H * 256;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) ybase[(long)r * y_stride + col0] = g5_f2bf(c00[r]);
        }
        return;
    }
    const int m0 = mb * 32 + (sg >> 2) * 16;
    const int n0 = nb * 128 + (sg & 3) * 32;
    if (m0 >= M || n0 >= 256) return;
    const int col0 = n0 + lane, col1 = n0 + 16 + lane;
    const bool has_m1 = m0 + 8 < M;
    global const ushort* latbase = lat + (long)h * 512;
    global const ushort* wbase = kv_b + (long)(h * 512 + 256) * 512;
    global const ushort* wrow0 = wbase + (long)col0 * 512;
    global const ushort* wrow1 = wbase + (long)col1 * 512;
    const int x_pitch = H * 512 * 2;
    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;
    for (int k0 = 0; k0 < 512; k0 += 32) {
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)latbase, 512 * 2, M, x_pitch,
                                                   (int2)(k0, m0), ab0);
        if (has_m1)
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)latbase, 512 * 2, M, x_pitch,
                                                       (int2)(k0, m0 + 8), ab1);
        const short8 x00 = as_short8(vload8(0, &ab0[0]));
        const short8 x01 = as_short8(vload8(0, &ab0[8]));
        short8 x10 = x00, x11 = x01;
        if (has_m1) {
            x10 = as_short8(vload8(0, &ab1[0]));
            x11 = as_short8(vload8(0, &ab1[8]));
        }
        {
            const global uint4* wp = (const global uint4*)(wrow0 + k0);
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
            const global uint4* wp = (const global uint4*)(wrow1 + k0);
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
    global ushort* ybase = out + (long)h * 256;
    const long y_stride = (long)H * 256;
    if (col0 < 256) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) ybase[(long)row * y_stride + col0] = g5_f2bf(c00[r]);
            const int row1 = row + 8;
            if (has_m1 && row1 < M) ybase[(long)row1 * y_stride + col0] = g5_f2bf(c10[r]);
        }
    }
    if (col1 < 256) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) ybase[(long)row * y_stride + col1] = g5_f2bf(c01[r]);
            const int row1 = row + 8;
            if (has_m1 && row1 < M) ybase[(long)row1 * y_stride + col1] = g5_f2bf(c11[r]);
        }
    }
}

// VNNI-prepacked BF16 XMX MLA back-projection & value projection.
// kv_b_vnni holds [H, 131072] uint32 (exact same byte size as raw [H*512, 512] BF16 kv_b_proj):
//   First 65536 uint32/head: wk_vnni[nb=0..31][kb=0..15][t=0..7][lane=0..15] (K=256, N=512).
//   Next  65536 uint32/head: wv_vnni[nb=0..15][kb=0..31][t=0..7][lane=0..15] (N=256, K=512).
// Every DPAS B tile loads via one subgroup-uniform intel_sub_group_block_read8 (8 contiguous 64B cache lines),
// eliminating both the 16-way scalar gather in qback and the 4x stride-1024B cache-line overfetch in vproj.
// For M = 9..16 a single pass over kv_b_vnni keeps two float8 accumulators (rows 0..7 and 8..M-1), cutting
// verify HBM reads 2x while staying bit-exact (ndiff = 0) with sliced M <= 8 DPAS.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_mla_qback_vnni_bf16(
    global const ushort* restrict q,       // [M, H*256]
    global const uint* restrict kv_b_vnni, // [H, 131072] VNNI-packed BF16 pairs
    global ushort* restrict out,           // [M, H*512]
    const int M,
    const int H
) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int m_groups = (M + 31) / 32;
    const int lin = (int)get_group_id(0);
    const int h = (int)get_group_id(1);
    if (M <= 8) {
        const int nb0 = lin * 8 + sg;
        if (nb0 >= 32) return;
        const int col0 = nb0 * 16 + lane;
        global const ushort* qbase = q + (long)h * 256;
        global const uint* w_nb = kv_b_vnni + (long)h * 131072 + (long)nb0 * (16 * 128);
        const int x_pitch = H * 256 * 2;
        float8 c00 = (float8)(0.0f);
        for (int kb = 0; kb < 16; kb += 2) {
            ushort ab0[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qbase, 256 * 2, M, x_pitch,
                                                       (int2)(kb * 16, 0), ab0);
            const short8 x00 = as_short8(vload8(0, &ab0[0]));
            const short8 x01 = as_short8(vload8(0, &ab0[8]));
            const int8 w0 = as_int8(intel_sub_group_block_read8(w_nb + kb * 128));
            const int8 w1 = as_int8(intel_sub_group_block_read8(w_nb + (kb + 1) * 128));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
        }
        global ushort* ybase = out + (long)h * 512;
        const long y_stride = (long)H * 512;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) ybase[(long)r * y_stride + col0] = g5_f2bf(c00[r]);
        }
        return;
    }
    if (M <= 16) {
        const int nb0 = lin * 8 + sg;
        if (nb0 >= 32) return;
        const int col0 = nb0 * 16 + lane;
        global const ushort* qbase = q + (long)h * 256;
        global const uint* w_nb = kv_b_vnni + (long)h * 131072 + (long)nb0 * (16 * 128);
        const int x_pitch = H * 256 * 2;
        float8 c00 = (float8)(0.0f), c10 = (float8)(0.0f);
        for (int kb = 0; kb < 16; kb += 2) {
            ushort ab0[16], ab1[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qbase, 256 * 2, M, x_pitch,
                                                       (int2)(kb * 16, 0), ab0);
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qbase, 256 * 2, M, x_pitch,
                                                       (int2)(kb * 16, 8), ab1);
            const short8 x00 = as_short8(vload8(0, &ab0[0]));
            const short8 x01 = as_short8(vload8(0, &ab0[8]));
            const short8 x10 = as_short8(vload8(0, &ab1[0]));
            const short8 x11 = as_short8(vload8(0, &ab1[8]));
            const int8 w0 = as_int8(intel_sub_group_block_read8(w_nb + kb * 128));
            const int8 w1 = as_int8(intel_sub_group_block_read8(w_nb + (kb + 1) * 128));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c10);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
            c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c10);
        }
        global ushort* ybase = out + (long)h * 512;
        const long y_stride = (long)H * 512;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            ybase[(long)r * y_stride + col0] = g5_f2bf(c00[r]);
            if (r + 8 < M) ybase[(long)(r + 8) * y_stride + col0] = g5_f2bf(c10[r]);
        }
        return;
    }
    const int mb = lin % m_groups;
    const int nb = lin / m_groups;
    const int m0 = mb * 32 + (sg >> 2) * 16;
    const int n0 = nb * 128 + (sg & 3) * 32;
    if (m0 >= M || n0 >= 512) return;
    const int nb0 = n0 >> 4, nb1 = nb0 + 1;
    const int col0 = n0 + lane, col1 = n0 + 16 + lane;
    const bool has_m1 = m0 + 8 < M;
    global const ushort* qbase = q + (long)h * 256;
    global const uint* w_nb0 = kv_b_vnni + (long)h * 131072 + (long)nb0 * (16 * 128);
    global const uint* w_nb1 = kv_b_vnni + (long)h * 131072 + (long)nb1 * (16 * 128);
    const int x_pitch = H * 256 * 2;
    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;
    for (int kb = 0; kb < 16; kb += 2) {
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qbase, 256 * 2, M, x_pitch,
                                                   (int2)(kb * 16, m0), ab0);
        if (has_m1)
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)qbase, 256 * 2, M, x_pitch,
                                                       (int2)(kb * 16, m0 + 8), ab1);
        const short8 x00 = as_short8(vload8(0, &ab0[0]));
        const short8 x01 = as_short8(vload8(0, &ab0[8]));
        short8 x10 = x00, x11 = x01;
        if (has_m1) {
            x10 = as_short8(vload8(0, &ab1[0]));
            x11 = as_short8(vload8(0, &ab1[8]));
        }
        {
            const int8 w0 = as_int8(intel_sub_group_block_read8(w_nb0 + kb * 128));
            const int8 w1 = as_int8(intel_sub_group_block_read8(w_nb0 + (kb + 1) * 128));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            if (has_m1) c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c10);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
            if (has_m1) c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c10);
        }
        {
            const int8 w0 = as_int8(intel_sub_group_block_read8(w_nb1 + kb * 128));
            const int8 w1 = as_int8(intel_sub_group_block_read8(w_nb1 + (kb + 1) * 128));
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c01);
            if (has_m1) c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c11);
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c01);
            if (has_m1) c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c11);
        }
    }
    global ushort* ybase = out + (long)h * 512;
    const long y_stride = (long)H * 512;
    if (col0 < 512) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) ybase[(long)row * y_stride + col0] = g5_f2bf(c00[r]);
            const int row1 = row + 8;
            if (has_m1 && row1 < M) ybase[(long)row1 * y_stride + col0] = g5_f2bf(c10[r]);
        }
    }
    if (col1 < 512) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) ybase[(long)row * y_stride + col1] = g5_f2bf(c01[r]);
            const int row1 = row + 8;
            if (has_m1 && row1 < M) ybase[(long)row1 * y_stride + col1] = g5_f2bf(c11[r]);
        }
    }
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_mla_vproj_vnni_bf16(
    global const ushort* restrict lat,     // [M, H*512]
    global const uint* restrict kv_b_vnni, // [H, 131072] VNNI-packed BF16 pairs
    global ushort* restrict out,           // [M, H*256]
    const int M,
    const int H
) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int m_groups = (M + 31) / 32;
    const int lin = (int)get_group_id(0);
    const int h = (int)get_group_id(1);
    if (M <= 8) {
        const int nb0 = lin * 8 + sg;
        if (nb0 >= 16) return;
        const int col0 = nb0 * 16 + lane;
        global const ushort* latbase = lat + (long)h * 512;
        global const uint* w_nb = kv_b_vnni + (long)h * 131072 + 65536 + (long)nb0 * (32 * 128);
        const int x_pitch = H * 512 * 2;
        float8 c00 = (float8)(0.0f);
        for (int kb = 0; kb < 32; kb += 2) {
            ushort ab0[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)latbase, 512 * 2, M, x_pitch,
                                                       (int2)(kb * 16, 0), ab0);
            const short8 x00 = as_short8(vload8(0, &ab0[0]));
            const short8 x01 = as_short8(vload8(0, &ab0[8]));
            const int8 w0 = as_int8(intel_sub_group_block_read8(w_nb + kb * 128));
            const int8 w1 = as_int8(intel_sub_group_block_read8(w_nb + (kb + 1) * 128));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
        }
        global ushort* ybase = out + (long)h * 256;
        const long y_stride = (long)H * 256;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) ybase[(long)r * y_stride + col0] = g5_f2bf(c00[r]);
        }
        return;
    }
    if (M <= 16) {
        const int nb0 = lin * 8 + sg;
        if (nb0 >= 16) return;
        const int col0 = nb0 * 16 + lane;
        global const ushort* latbase = lat + (long)h * 512;
        global const uint* w_nb = kv_b_vnni + (long)h * 131072 + 65536 + (long)nb0 * (32 * 128);
        const int x_pitch = H * 512 * 2;
        float8 c00 = (float8)(0.0f), c10 = (float8)(0.0f);
        for (int kb = 0; kb < 32; kb += 2) {
            ushort ab0[16], ab1[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)latbase, 512 * 2, M, x_pitch,
                                                       (int2)(kb * 16, 0), ab0);
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)latbase, 512 * 2, M, x_pitch,
                                                       (int2)(kb * 16, 8), ab1);
            const short8 x00 = as_short8(vload8(0, &ab0[0]));
            const short8 x01 = as_short8(vload8(0, &ab0[8]));
            const short8 x10 = as_short8(vload8(0, &ab1[0]));
            const short8 x11 = as_short8(vload8(0, &ab1[8]));
            const int8 w0 = as_int8(intel_sub_group_block_read8(w_nb + kb * 128));
            const int8 w1 = as_int8(intel_sub_group_block_read8(w_nb + (kb + 1) * 128));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c10);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
            c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c10);
        }
        global ushort* ybase = out + (long)h * 256;
        const long y_stride = (long)H * 256;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            ybase[(long)r * y_stride + col0] = g5_f2bf(c00[r]);
            if (r + 8 < M) ybase[(long)(r + 8) * y_stride + col0] = g5_f2bf(c10[r]);
        }
        return;
    }
    const int mb = lin % m_groups;
    const int nb = lin / m_groups;
    const int m0 = mb * 32 + (sg >> 2) * 16;
    const int n0 = nb * 128 + (sg & 3) * 32;
    if (m0 >= M || n0 >= 256) return;
    const int nb0 = n0 >> 4, nb1 = nb0 + 1;
    const int col0 = n0 + lane, col1 = n0 + 16 + lane;
    const bool has_m1 = m0 + 8 < M;
    global const ushort* latbase = lat + (long)h * 512;
    global const uint* w_nb0 = kv_b_vnni + (long)h * 131072 + 65536 + (long)nb0 * (32 * 128);
    global const uint* w_nb1 = kv_b_vnni + (long)h * 131072 + 65536 + (long)nb1 * (32 * 128);
    const int x_pitch = H * 512 * 2;
    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;
    for (int kb = 0; kb < 32; kb += 2) {
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)latbase, 512 * 2, M, x_pitch,
                                                   (int2)(kb * 16, m0), ab0);
        if (has_m1)
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)latbase, 512 * 2, M, x_pitch,
                                                       (int2)(kb * 16, m0 + 8), ab1);
        const short8 x00 = as_short8(vload8(0, &ab0[0]));
        const short8 x01 = as_short8(vload8(0, &ab0[8]));
        short8 x10 = x00, x11 = x01;
        if (has_m1) {
            x10 = as_short8(vload8(0, &ab1[0]));
            x11 = as_short8(vload8(0, &ab1[8]));
        }
        {
            const int8 w0 = as_int8(intel_sub_group_block_read8(w_nb0 + kb * 128));
            const int8 w1 = as_int8(intel_sub_group_block_read8(w_nb0 + (kb + 1) * 128));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
            if (has_m1) {
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c10);
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c10);
            }
        }
        {
            const int8 w0 = as_int8(intel_sub_group_block_read8(w_nb1 + kb * 128));
            const int8 w1 = as_int8(intel_sub_group_block_read8(w_nb1 + (kb + 1) * 128));
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c01);
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c01);
            if (has_m1) {
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c11);
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c11);
            }
        }
    }
    global ushort* ybase = out + (long)h * 256;
    const long y_stride = (long)H * 256;
    if (col0 < 256) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) ybase[(long)row * y_stride + col0] = g5_f2bf(c00[r]);
            const int row1 = row + 8;
            if (has_m1 && row1 < M) ybase[(long)row1 * y_stride + col0] = g5_f2bf(c10[r]);
        }
    }
    if (col1 < 256) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) ybase[(long)row * y_stride + col1] = g5_f2bf(c01[r]);
            const int row1 = row + 8;
            if (has_m1 && row1 < M) ybase[(long)row1 * y_stride + col1] = g5_f2bf(c11[r]);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// Certified 2-stage GPU top-64 + exp-mass reduction for sampled decode & verify (128-GRF, 0 B spill).
// Order: value descending, ties broken by smaller token ID; non-finite values sort strictly last (-INF, INT_MAX)
// and any NaN in the row flags row_has_nan (encoded as negative mass = -1.0f in the 516 B packed output row).
// Matches Sampler::sample_nucleus_from_topk / GpuTop64Mass (128 chunks -> logit_mass_rel_bound(V, 128)).
// ------------------------------------------------------------------------------------------------------------
inline bool g5_tk_better(const float av, const int ai, const float bv, const int bi) {
    return av > bv || (av == bv && ai < bi);
}

inline void g5_tk_stage(float v[4], int ix[4], const int k, const int d, const int lane) {
    if (d >= 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float ov = sub_group_shuffle_xor(v[j], d >> 2);
            const int   oi = sub_group_shuffle_xor(ix[j], d >> 2);
            const int p = 4 * lane + j;
            const bool keep_better = ((p & d) == 0) == ((p & k) == 0);
            const bool take = keep_better ? g5_tk_better(ov, oi, v[j], ix[j]) : g5_tk_better(v[j], ix[j], ov, oi);
            if (take) { v[j] = ov; ix[j] = oi; }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((j & d) == 0) {
                const int q = j | d;
                const bool desc = ((4 * lane + j) & k) == 0;
                const bool swap = desc ? g5_tk_better(v[q], ix[q], v[j], ix[j]) : g5_tk_better(v[j], ix[j], v[q], ix[q]);
                if (swap) {
                    const float tv = v[j]; v[j] = v[q]; v[q] = tv;
                    const int   ti = ix[j]; ix[j] = ix[q]; ix[q] = ti;
                }
            }
        }
    }
}

inline void g5_tk_sort64(float v[4], int ix[4], const int lane) {
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int d = k >> 1; d >= 1; d >>= 1) g5_tk_stage(v, ix, k, d, lane);
    }
}

inline void g5_tk_merge64(float av[4], int ai[4], const float bv[4], const int bi[4], const int lane) {
    const int rev = 15 - lane;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float ov = sub_group_shuffle(bv[3 - j], rev);
        const int   oi = sub_group_shuffle(bi[3 - j], rev);
        if (g5_tk_better(ov, oi, av[j], ai[j])) { av[j] = ov; ai[j] = oi; }
    }
    #pragma unroll
    for (int d = 32; d >= 1; d >>= 1) g5_tk_stage(av, ai, 128, d, lane);
}

// Stage 1: per-chunk exact top-64 + chunk max + L1-hot exp-mass + NaN flag.
// Grid: (n_chunks, M, 1) [n_chunks = 128], Local: (256, 1, 1).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_topk64_mass_s1(
    global const float* restrict logits,    // [M, V]
    global float*       restrict part_val,  // [M, n_chunks * 64]
    global int*         restrict part_idx,  // [M, n_chunks * 64]
    global float*       restrict part_cmax, // [M, n_chunks]
    global float*       restrict part_mass, // [M, n_chunks]
    global int*         restrict part_nan,  // [M, n_chunks]
    const int V,
    const int n_chunks,
    const float temperature
) {
    local float s_v[8][64];
    local int   s_i[8][64];
    local float s_m[16];
    local int   s_nan[16];
    local float s_cmax;

    const int chunk = (int)get_group_id(0);
    const int m     = (int)get_group_id(1);
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();

    global const float* row = logits + (long)m * V;
    const int chunk_sz = (((V + n_chunks - 1) / n_chunks) + 63) & ~63;
    const int c0 = min(chunk * chunk_sz, V);
    const int c1 = min(c0 + chunk_sz, V);

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }
    int sg_nan = 0;

    for (int b0 = c0 + sg * 64; b0 < c1; b0 += 16 * 64) {
        const int i0 = b0 + 4 * lane;
        float bv[4];
        int   bi[4];
        if (i0 + 3 < c1) {
            const float4 x = vload4(0, row + i0);
            bv[0] = x.s0; bv[1] = x.s1; bv[2] = x.s2; bv[3] = x.s3;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = (i0 + j < c1) ? row[i0 + j] : -INFINITY;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = i0 + j;
            const bool in_b = idx < c1;
            const float raw = bv[j];
            if (in_b && isnan(raw)) sg_nan = 1;
            if (in_b && isfinite(raw)) {
                bi[j] = idx;
            } else {
                bv[j] = -INFINITY;
                bi[j] = INT_MAX;
            }
        }
        const float tv = sub_group_broadcast(lv[3], 15);
        const int   ti = sub_group_broadcast(li[3], 15);
        const bool enters = g5_tk_better(bv[0], bi[0], tv, ti) || g5_tk_better(bv[1], bi[1], tv, ti) ||
                            g5_tk_better(bv[2], bi[2], tv, ti) || g5_tk_better(bv[3], bi[3], tv, ti);
        if (sub_group_any(enters)) {
            g5_tk_sort64(bv, bi, lane);
            g5_tk_merge64(lv, li, bv, bi, lane);
        }
    }

    sg_nan = sub_group_reduce_max(sg_nan);
    if (lane == 0) s_nan[sg] = sg_nan;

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
            g5_tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const long cslot = (long)m * n_chunks + chunk;
    if (sg == 0) {
        const long o = cslot * 64 + 4 * lane;
        vstore4((float4)(lv[0], lv[1], lv[2], lv[3]), 0, part_val + o);
        vstore4((int4)(li[0], li[1], li[2], li[3]), 0, part_idx + o);
        const int wg_nan = sub_group_reduce_max(s_nan[lane]);
        if (lane == 0) {
            s_cmax = lv[0];
            s_nan[0] = wg_nan;
            part_cmax[cslot] = lv[0];
            part_nan[cslot] = wg_nan;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float cmax = s_cmax;
    const int wg_nan = s_nan[0];
    const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 0.0f;
    float ms = 0.0f;
    if (!wg_nan && inv_t > 0.0f && isfinite(inv_t) && isfinite(cmax)) {
        const float cutoff = cmax - 30.0f * temperature;
        for (int i = c0 + lid; i < c1; i += 256) {
            const float v = row[i];
            if (isfinite(v) && v > cutoff) ms += exp((v - cmax) * inv_t);
        }
    }
    ms = sub_group_reduce_add(ms);
    if (lane == 0) s_m[sg] = ms;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(s_m[lane]);
        if (lane == 0) part_mass[cslot] = tot;
    }
}

// Stage 2: merge n_chunks top-64 lists and rescale chunk exp-masses to the global max.
// Writes compact 516 B row [float val[64], int idx[64], float mass_or_neg_nan] into out_packed[m * 129].
// Grid: (1, M, 1), Local: (256, 1, 1).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_topk64_mass_s2(
    global const float* restrict part_val,   // [M, n_chunks * 64]
    global const int*   restrict part_idx,   // [M, n_chunks * 64]
    global const float* restrict part_cmax,  // [M, n_chunks]
    global const float* restrict part_mass,  // [M, n_chunks]
    global const int*   restrict part_nan,   // [M, n_chunks]
    global uint*        restrict out_packed, // [M, 129] = 516 B/row
    const int n_chunks,
    const float temperature
) {
    local float s_v[8][64];
    local int   s_i[8][64];
    local float s_m[16];
    local int   s_nan[16];
    local float s_mx;

    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const long cbase = (long)m * n_chunks;

    float lv[4];
    int   li[4];
    if (sg < n_chunks) {
        const long o = (cbase + sg) * 64 + 4 * lane;
        const float4 x = vload4(0, part_val + o);
        const int4   y = vload4(0, part_idx + o);
        lv[0] = x.s0; lv[1] = x.s1; lv[2] = x.s2; lv[3] = x.s3;
        li[0] = y.s0; li[1] = y.s1; li[2] = y.s2; li[3] = y.s3;
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }
    }
    for (int c = sg + 16; c < n_chunks; c += 16) {
        const long o = (cbase + c) * 64 + 4 * lane;
        const float4 x = vload4(0, part_val + o);
        const int4   y = vload4(0, part_idx + o);
        const float bv[4] = { x.s0, x.s1, x.s2, x.s3 };
        const int   bi[4] = { y.s0, y.s1, y.s2, y.s3 };
        g5_tk_merge64(lv, li, bv, bi, lane);
    }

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
            g5_tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (sg == 0 && lane == 0) s_mx = lv[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    const float mx = s_mx;
    const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 0.0f;
    int ln = 0;
    float lw = 0.0f;
    for (int c = lid; c < n_chunks; c += 256) {
        ln |= part_nan[cbase + c] ? 1 : 0;
        if (inv_t > 0.0f && isfinite(inv_t) && isfinite(mx)) {
            const float pm = part_mass[cbase + c];
            const float cm = part_cmax[cbase + c];
            if (pm > 0.0f && isfinite(cm)) {
                if (cm == mx) {
                    lw += pm;
                } else {
                    const float diff = (cm - mx) * inv_t;
                    if (diff > -80.0f) lw += pm * exp(diff);
                }
            }
        }
    }
    ln = sub_group_reduce_max(ln);
    lw = sub_group_reduce_add(lw);
    if (lane == 0) { s_nan[sg] = ln; s_m[sg] = lw; }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0) {
        const int any_nan = sub_group_reduce_max(s_nan[lane]);
        const float total_mass = sub_group_reduce_add(s_m[lane]);
        global uint* dst = out_packed + (long)m * 129;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = 4 * lane + j;
            dst[p]      = as_uint(lv[j]);
            dst[64 + p] = as_uint((lv[j] > -INFINITY) ? li[j] : 0);
        }
        if (lane == 0) dst[128] = as_uint(any_nan ? -1.0f : total_mass);
    }
}

// ------------------------------------------------------------------------------------------------------------
// Prefill-only kernels, 256-GRF build only: chunkwise WY Kimi delta attention and the batched mHC mix. The bodies are
// plain C in glm5_next_ops_prefill.h so tests/test_glm5_kda_chunk_cpu.cpp runs the same code work-item by work-item.
// ------------------------------------------------------------------------------------------------------------
#ifndef GLM5_DECODE128_ONLY
#include "glm5_next_ops_prefill.h"

// One (chunk, head): cumulative log-decay, the split-BF16 tiles of the chunk, QK and T = (I + L)^-1.
// Grid (n_chunks, H), local 128. Rows are relative to the strip; the state images are refreshed at chunk 0.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_kda_chunk_prep(const global float* q_hat, const global float* k_hat, const global ushort* a_in,
                                const global float* a_log, const global float* dt_bias, const global float* beta_in,
                                const global ushort* v_rows, global float* c_end,
                                global ushort* kp_hi, global ushort* kp_lo, global ushort* kc_hi, global ushort* kc_lo,
                                global ushort* vv_hi, global ushort* vv_lo, global ushort* qd_hi, global ushort* qd_lo,
                                global ushort* kd_hi, global ushort* kd_lo, global ushort* qk_hi, global ushort* qk_lo,
                                global float* t_mat, const global float* s_state, global ushort* s_hi, global ushort* s_lo,
                                const float lower_bound, const int rows, const int H, const int n_chunks) {
    local float c_slm[64 * 128];
    local float t_slm[15 * 16 * 16];
    g5_kda_chunk_prep_body(q_hat, k_hat, a_in, a_log, dt_bias, beta_in, v_rows, c_end, kp_hi, kp_lo, kc_hi, kc_lo,
                           vv_hi, vv_lo, qd_hi, qd_lo, kd_hi, kd_lo, qk_hi, qk_lo, t_mat, s_state, s_hi, s_lo, c_slm,
                           t_slm, lower_bound, rows, H, n_chunks, (int)get_group_id(0), (int)get_group_id(1),
                           (int)get_local_id(0));
}

// One strip of up to 512 rows: the chunk recurrence, outputs and the carried FP32 state. Grid (4, H), local 128.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_kda_chunk_recur(const global ushort* kc_hi, const global ushort* kc_lo, const global ushort* vv_hi,
                                 const global ushort* vv_lo, const global ushort* qd_hi, const global ushort* qd_lo,
                                 const global ushort* kd_hi, const global ushort* kd_lo, const global ushort* qk_hi,
                                 const global ushort* qk_lo, const global float* t_mat, const global float* c_end,
                                 global float* s_state, global ushort* s_hi, global ushort* s_lo, global ushort* o_out,
                                 const int rows, const int H, const int n_chunks) {
    local ushort y_hi[32 * 72], y_lo[32 * 72], d_hi[32 * 72], d_lo[32 * 72];
    local float s_f32_slm[32 * 128];
    local ushort s_hi_slm[32 * 128], s_lo_slm[32 * 128];
    g5_kda_chunk_recur_body(kc_hi, kc_lo, vv_hi, vv_lo, qd_hi, qd_lo, kd_hi, kd_lo, qk_hi, qk_lo, t_mat, c_end, s_state,
                            s_hi, s_lo, o_out, y_hi, y_lo, d_hi, d_lo, s_f32_slm, s_hi_slm, s_lo_slm,
                            rows, H, n_chunks, (int)get_group_id(0), (int)get_group_id(1), (int)get_local_id(0));
}

// FP32 mHC mix matrix -> BF16 hi / lo (rows past nrow zero). Grid (ceil(D / 256), 1), local 256.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_hc_fn_split(const global float* fn, global ushort* fn_hi, global ushort* fn_lo, const int nrow,
                             const int D) {
    g5_hc_fn_split_body(fn, fn_hi, fn_lo, nrow, D, (int)get_global_id(0), (int)get_global_size(0));
}

// mixes[row][n] = x[row] . fn[n] and sq[row] = |x[row]|^2 in FP32 on XMX. Grid (ceil(rows / 128), 1), local 128.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_hc_mix_xmx(const global ushort* x, const global ushort* fn_hi, const global ushort* fn_lo,
                            global float* mixes, global float* sq, const int D, const int rows) {
    g5_hc_mix_xmx_body(x, fn_hi, fn_lo, mixes, sq, D, rows, (int)get_group_id(0), (int)get_local_id(0));
}

// mHC Sinkhorn epilogue, one work-item per token. Grid (ceil(rows / 128), 1), local 128.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_hc_sinkhorn(const global float* mixes, const global float* sq, const global float* scale,
                             const global float* base, global float* pre, global float* post, global float* comb,
                             const int D, const float norm_eps, const float hc_eps, const int iters, const int rows) {
    g5_hc_sinkhorn_body(mixes, sq, scale, base, pre, post, comb, D, norm_eps, hc_eps, iters, rows,
                        (int)get_global_id(0), (int)get_global_size(0));
}
#endif  // GLM5_DECODE128_ONLY
