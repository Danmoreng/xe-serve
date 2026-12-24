// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
// LiquidAI LFM3 hybrid short-conv helpers (0-spill verified).

inline float lfm_bf16_to_f32(ushort h) {
    return as_float(((uint)h) << 16);
}

inline ushort lfm_f32_to_bf16(float x) {
    uint u = as_uint(x);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

inline float lfm_gated_x(global const ushort* bcx, int row, int c, int H) {
    const float b = lfm_bf16_to_f32(bcx[(long)row * (3 * H) + c]);
    const float x = lfm_bf16_to_f32(bcx[(long)row * (3 * H) + 2 * H + c]);
    return lfm_bf16_to_f32(lfm_f32_to_bf16(b * x));
}

inline float8 lfm_bf16x8_to_float8(ushort8 v) {
    return (float8)(
        as_float((uint)v.s0 << 16), as_float((uint)v.s1 << 16),
        as_float((uint)v.s2 << 16), as_float((uint)v.s3 << 16),
        as_float((uint)v.s4 << 16), as_float((uint)v.s5 << 16),
        as_float((uint)v.s6 << 16), as_float((uint)v.s7 << 16));
}

inline float8 lfm_uint4x8_to_float8(uint4 v) {
    return (float8)(
        as_float((v.x & 0xFFFFu) << 16), as_float(v.x & 0xFFFF0000u),
        as_float((v.y & 0xFFFFu) << 16), as_float(v.y & 0xFFFF0000u),
        as_float((v.z & 0xFFFFu) << 16), as_float(v.z & 0xFFFF0000u),
        as_float((v.w & 0xFFFFu) << 16), as_float(v.w & 0xFFFF0000u));
}

// Causal depthwise short convolution with the LFM3 input/output gates fused.
// bcx is [M, 3H] = [B | C | x]; the convolution input is round-to-nearest-BF16(B*x).
// state is a rollback-safe position ring [32, H]. Rows of the current speculative chunk read
// committed history from that ring; rejected trailing rows are simply never committed.
// Grid: (ceil(H/256), M), local (256).
kernel void lfm_conv_prefill_bf16(
    global const ushort* restrict bcx,
    global const ushort* restrict conv_w,  // [H, L], row-major after squeezing [H,1,L]
    global const ushort* restrict state,   // [32, H] position ring
    global const int*    restrict positions,
    global ushort*       restrict out,     // [M, H]
    const int M,
    const int H,
    const int L,
    const int state_len
) {
    const int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int m = (int)get_group_id(1);
    if (c >= H || m >= M) return;
    const int pos = positions[m];
    const int pos0 = positions[0];
    float acc = 0.0f;
    for (int k = 0; k < L; ++k) {
        const int tp = pos - (L - 1) + k;
        float xv = 0.0f;
        if (tp >= pos0) {
            const int row = tp - pos0;
            if (row <= m) xv = lfm_gated_x(bcx, row, c, H);
        } else if (tp >= 0) {
            xv = lfm_bf16_to_f32(state[(long)(tp & 31) * H + c]);
        }
        const float w = lfm_bf16_to_f32(conv_w[(long)c * L + k]);
        acc = fma(xv, w, acc);
    }
    const float cg = lfm_bf16_to_f32(bcx[(long)m * (3 * H) + H + c]);
    out[(long)m * H + c] = lfm_f32_to_bf16(cg * lfm_bf16_to_f32(lfm_f32_to_bf16(acc)));
    (void)state_len;
}

// Commits only the trailing min(32,M) rows of the current contiguous chunk into the
// position ring. This runs after every consumer of the old ring in the same ordered
// command list. One thread owns one channel, and each row/channel write is unique.
// Grid: (ceil(H/256)), local (256).
kernel void lfm_conv_state_update_bf16(
    global const ushort* restrict bcx,
    global ushort*       restrict state,
    global const int*    restrict positions,
    const int M,
    const int H,
    const int L,
    const int state_len
) {
    const int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    if (c >= H) return;
    const int r0 = max(0, M - 32);
    for (int r = r0; r < M; ++r) {
        const int pos = positions[r];
        state[(long)(pos & 31) * H + c] = lfm_f32_to_bf16(lfm_gated_x(bcx, r, c, H));
    }
    (void)L;
    (void)state_len;
}

// Fused sandwich RMSNorm + residual update + next RMSNorm for one row.
// Semantics exactly match the three-step sequence:
//   dn = bf16(rmsnorm(delta, w_delta)); hidden = bf16(hidden + dn);
//   out = bf16(rmsnorm(hidden, w_next))
// The per-thread element order is lid + k*256, identical to rmsnorm_bf16, so the
// reductions keep the baseline bit order while the temporary normalized delta pass disappears.
// Grid: (M), local (256). H <= 2048 (LFM3 hidden size).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void lfm_rmsnorm_residual_rmsnorm_bf16(
    global const ushort* restrict delta,   // [M, H] raw operator/FFN output
    global const ushort* restrict w_delta, // [H] post-operator/post-FFN norm weight
    global ushort*       restrict hidden,  // [M, H] updated in place
    global const ushort* restrict w_next,  // [H] next input norm weight
    global ushort*       restrict out,     // [M, H] next normalized input
    const int H,
    const float eps
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    if (H > 2048) return;

    local float sg_sums[16];
    local float sg_sums2[16];
    local ushort d_loc[2048];
    local ushort wd_loc[2048];
    local ushort h_loc[2048];
    local ushort wn_loc[2048];
    global const ushort* dr = delta + (long)m * H;
    global ushort* hr = hidden + (long)m * H;
    global ushort* orow = out + (long)m * H;

    if (H == 2048) {
        // Stage the four rows with wide contiguous global loads, then consume them in the
        // original lid + k*256 order. The transpose changes only where bytes are read from,
        // not one floating-point operand or reduction ordering bit.
        ((local uint4*)d_loc)[lid]  = ((global const uint4*)dr)[lid];
        ((local uint4*)wd_loc)[lid] = ((global const uint4*)w_delta)[lid];
        ((local uint4*)h_loc)[lid]  = ((global const uint4*)hr)[lid];
        ((local uint4*)wn_loc)[lid] = ((global const uint4*)w_next)[lid];
        barrier(CLK_LOCAL_MEM_FENCE);

        float xv[8], wd[8], hv[8], wn[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = lid + k * 256;
            xv[k] = lfm_bf16_to_f32(d_loc[i]);
            wd[k] = lfm_bf16_to_f32(wd_loc[i]);
            hv[k] = lfm_bf16_to_f32(h_loc[i]);
            wn[k] = lfm_bf16_to_f32(wn_loc[i]);
        }

        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum_sq = fma(xv[k], xv[k], sum_sq);
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / 2048.0f + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_delta = sg_sums[0];

        sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = lid + k * 256;
            const ushort dn = lfm_f32_to_bf16(xv[k] * inv_delta * wd[k]);
            const ushort hb = lfm_f32_to_bf16(hv[k] + lfm_bf16_to_f32(dn));
            hr[i] = hb;
            hv[k] = lfm_bf16_to_f32(hb);
            sum_sq = fma(hv[k], hv[k], sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums2[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float t = sub_group_reduce_add(sg_sums2[lane]);
            if (lane == 0) sg_sums2[0] = rsqrt(t / 2048.0f + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_next = sg_sums2[0];

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = lid + k * 256;
            orow[i] = lfm_f32_to_bf16(hv[k] * inv_next * wn[k]);
        }
        return;
    }

    float xv[8], wd[8], hv[8], wn[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = lid + k * 256;
        const bool ok = i < H;
        xv[k] = ok ? lfm_bf16_to_f32(dr[i]) : 0.0f;
        wd[k] = ok ? lfm_bf16_to_f32(w_delta[i]) : 0.0f;
        hv[k] = ok ? lfm_bf16_to_f32(hr[i]) : 0.0f;
        wn[k] = ok ? lfm_bf16_to_f32(w_next[i]) : 0.0f;
    }

    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (lid + k * 256 < H) sum_sq = fma(xv[k], xv[k], sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_delta = sg_sums[0];

    sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = lid + k * 256;
        const bool ok = i < H;
        const ushort dn = lfm_f32_to_bf16(xv[k] * inv_delta * wd[k]);
        const ushort hb = lfm_f32_to_bf16(hv[k] + lfm_bf16_to_f32(dn));
        if (ok) hr[i] = hb;
        hv[k] = lfm_bf16_to_f32(hb);
        if (ok) sum_sq = fma(hv[k], hv[k], sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums2[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums2[lane]);
        if (lane == 0) sg_sums2[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_next = sg_sums2[0];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = lid + k * 256;
        if (i < H) orow[i] = lfm_f32_to_bf16(hv[k] * inv_next * wn[k]);
    }
}


// Copies one post-FFN residual tap layer into the packed [M, num_taps * H] DFlash2 tap plane.
// Grid: (ceil(H/256), M), local (256).
kernel void lfm3_copy_taps_bf16(
    global const ushort* restrict hidden, // [M, H]
    global ushort*       restrict taps,   // [M, num_taps * H]
    const int H,
    const int tap_idx,
    const int num_taps
) {
    const int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int m = (int)get_group_id(1);
    if (c >= H) return;
    taps[(long)m * num_taps * H + (long)tap_idx * H + c] = hidden[(long)m * H + c];
}

// Applies the per-head sigmoid output gate produced by self_attn.gate_proj.
// Grid: (ceil(Hq*D/256), M), local (256).
kernel void lfm_attn_gate_mul_bf16(
    global const ushort* attn, // [M, Hq*D]; may alias out
    global const ushort* restrict gate, // [M, Hq]
    global ushort*       out,  // [M, Hq*D]
    const int Hq,
    const int D
) {
    const int i = (int)get_group_id(0) * 256 + (int)get_local_id(0);
    const int m = (int)get_group_id(1);
    const int n = Hq * D;
    if (i >= n) return;
    const int h = i / D;
    // gate_proj is zero-padded to 32 output rows for the fixed XMX linear shape; rows therefore stride 32.
    const float g = lfm_bf16_to_f32(gate[(long)m * 32 + h]);
    const float sig = lfm_bf16_to_f32(lfm_f32_to_bf16(1.0f / (1.0f + native_exp(-g))));
    const float a = lfm_bf16_to_f32(attn[(long)m * n + i]);
    out[(long)m * n + i] = lfm_f32_to_bf16(a * sig);
}
