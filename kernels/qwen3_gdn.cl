#pragma OPENCL FP_CONTRACT OFF
// Qwen3.5 / Qwen3.8 Hybrid GDN + Full-Attention OpenCL Kernels (ADR-006)
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}
inline float dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}

// 1. GemmaRMSNorm / Qwen3NextRMSNorm: y = rmsnorm(x, eps) * (1.0f + w)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_rmsnorm_1pw_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global ushort*       restrict out,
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
        float scale = 1.0f + bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * scale);
    }
}

// 2. Fused residual add + (1+w) RMSNorm
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_add_rmsnorm_1pw_bf16(
    global ushort*       restrict hidden,
    global const ushort* restrict delta,
    global const ushort* restrict w,
    global ushort*       restrict norm_out,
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
        float scale = 1.0f + bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(bf16_to_f32(hr[i]) * inv_rms * scale);
    }
}


// 2b. Fused residual add + (1+w) RMSNorm + DFlash-2 aux hidden tap write (ADR-007 B1)
//     Writes post-residual hidden (bf16(hr[i] + dr[i])) into aux_taps[m * num_taps * H + tap_idx * H + i].
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_add_rmsnorm_1pw_tap_bf16(
    global ushort*       restrict hidden,
    global const ushort* restrict delta,
    global const ushort* restrict w,
    global ushort*       restrict norm_out,
    global ushort*       restrict aux_taps,
    const int H,
    const int tap_idx,
    const int num_taps,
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
    global ushort* trow = aux_taps + ((long)m * num_taps + tap_idx) * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        ushort hb = f32_to_bf16(bf16_to_f32(hr[i]) + bf16_to_f32(dr[i]));
        hr[i] = hb;
        trow[i] = hb;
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
        float scale = 1.0f + bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(bf16_to_f32(hr[i]) * inv_rms * scale);
    }
}

// 3. Causal depthwise conv1d (kernel=4, no bias) + SiLU, safe for arbitrary M & rollback!
//    Reads raw_in[m * in_stride + c], uses ONLY pre-batch history (pos0-3..pos0-1) from conv_ring[16, C].
//    If save_raw != 0: writes raw_save[m * C + c] = raw_in[m * in_stride + c] (for speculative commit).
//    If commit_ring != 0: writes ONLY the last min(M, 3) raw positions to conv_ring[(pos0+m)&15, c].
kernel void qwen3_gdn_conv_silu_bf16(
    global const ushort* restrict raw_in,    // [M, in_stride]
    global const ushort* restrict conv_w,    // [C, 4] BF16 (oldest..newest)
    global ushort*       restrict conv_ring, // [16, C] BF16
    global ushort*       restrict qkv_conv,  // [M, C] BF16
    global ushort*       restrict raw_save,  // [M, C] BF16 or dummy
    global ushort*       restrict ab_save,   // [M, ab_dim] BF16 or dummy (copied when save_raw && ab_dim > 0)
    global const int*    restrict positions, // [M] (contiguous from pos0)
    const int M,
    const int C,
    const int in_stride,
    const int ab_offset,
    const int ab_dim,
    const int commit_ring,
    const int save_raw
) {
    int c = (int)get_global_id(0);
    if (c >= C) return;

    int pos0 = positions[0];
    float w0 = bf16_to_f32(conv_w[(long)c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[(long)c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[(long)c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[(long)c * 4 + 3]);

    float p3 = (pos0 >= 3) ? bf16_to_f32(conv_ring[(long)((pos0 - 3) & 15) * C + c]) : 0.0f;
    float p2 = (pos0 >= 2) ? bf16_to_f32(conv_ring[(long)((pos0 - 2) & 15) * C + c]) : 0.0f;
    float p1 = (pos0 >= 1) ? bf16_to_f32(conv_ring[(long)((pos0 - 1) & 15) * C + c]) : 0.0f;

    int ring_write_start = (M > 3) ? (M - 3) : 0;
    for (int m = 0; m < M; ++m) {
        ushort cur_b = raw_in[(long)m * in_stride + c];
        if (save_raw) {
            raw_save[(long)m * C + c] = cur_b;
            if (c < ab_dim) {
                ab_save[(long)m * ab_dim + c] = raw_in[(long)m * in_stride + ab_offset + c];
            }
        }
        float cur = bf16_to_f32(cur_b);
        float acc = w0 * p3;
        acc = fma(w1, p2, acc);
        acc = fma(w2, p1, acc);
        acc = fma(w3, cur, acc);
        float y = acc / (1.0f + exp(-acc));
        qkv_conv[(long)m * C + c] = f32_to_bf16(y);

        if (commit_ring && m >= ring_write_start) {
            conv_ring[(long)((pos0 + m) & 15) * C + c] = cur_b;
        }
        p3 = p2;
        p2 = p1;
        p1 = cur;
    }
}

// 4. Gated DeltaNet FP32 Recurrence (Dk=128, Dv=128) — 0-SLM, 0-spill, exact M-invariant!
//    Grid: (Hv, Dv / 8, 1), Local: (128, 1, 1) [8 subgroups x 16 lanes]
//    Each subgroup owns 1 row v of S[hv, v, 0..127] (float8 per lane = 128 FP32 dims).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_gdn_step_f32(
    global const ushort* restrict qkv_conv, // [M, 2*Hk*128 + Hv*128]
    global const ushort* restrict ab_in,    // [M, 2*Hv] (a[0..Hv-1], b[Hv..2*Hv-1])
    global const float*  restrict A_log,    // [Hv] FP32
    global const float*  restrict dt_bias,  // [Hv] FP32
    global float*        restrict S_state,  // [Hv, 128, 128] FP32
    global ushort*       restrict o_out,    // [M, Hv*128] BF16 (used when write_out != 0)
    const int M,
    const int Hk,
    const int Hv,
    const int ab_stride,
    const int commit_state,
    const int write_out
) {
    int hv   = (int)get_group_id(0);
    int vblk = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int v    = vblk * 8 + sg;
    int hk   = hv / (Hv / Hk);

    int q_dim = Hk * 128;
    int k_dim = Hk * 128;
    int c_qkv = q_dim + k_dim + Hv * 128;

    float a_exp = exp(A_log[hv]);
    float dt_b  = dt_bias[hv];
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    // Load S[hv, v, 0..127] ONCE into registers via coalesced 512B block_read8 (j*16+lane bit-exact with m8/m1)
    long s_off = ((long)hv * 128 + v) * 128;
    global uint* s_ptr = (global uint*)(S_state + s_off);
    float8 s_row = as_float8(intel_sub_group_block_read8(s_ptr));

    for (int t = 0; t < M; ++t) {
        global const ushort* row_qkv = qkv_conv + (long)t * c_qkv;
        ushort8 qp = intel_sub_group_block_read_us8(row_qkv + (long)hk * 128);
        float8 qv = (float8)(
            bf16_to_f32(qp.s0), bf16_to_f32(qp.s1), bf16_to_f32(qp.s2), bf16_to_f32(qp.s3),
            bf16_to_f32(qp.s4), bf16_to_f32(qp.s5), bf16_to_f32(qp.s6), bf16_to_f32(qp.s7)
        );
        ushort8 kp = intel_sub_group_block_read_us8(row_qkv + (long)(q_dim + hk * 128));
        float8 kv = (float8)(
            bf16_to_f32(kp.s0), bf16_to_f32(kp.s1), bf16_to_f32(kp.s2), bf16_to_f32(kp.s3),
            bf16_to_f32(kp.s4), bf16_to_f32(kp.s5), bf16_to_f32(kp.s6), bf16_to_f32(kp.s7)
        );

        float q_sq = sub_group_reduce_add(dot8(qv, qv));
        float k_sq = sub_group_reduce_add(dot8(kv, kv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        kv *= rsqrt(k_sq + 1e-6f);

        float a_val = bf16_to_f32(ab_in[(long)t * ab_stride + hv]);
        float b_val = bf16_to_f32(ab_in[(long)t * ab_stride + Hv + hv]);
        float x_a   = a_val + dt_b;
        float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float decay = exp(-a_exp * sp);
        float beta  = 1.0f / (1.0f + exp(-b_val));

        float v_val = bf16_to_f32(row_qkv[q_dim + k_dim + hv * 128 + v]);

        s_row *= decay;
        float kv_mem = sub_group_reduce_add(dot8(s_row, kv));
        float delta  = (v_val - kv_mem) * beta;
        s_row = fma((float8)(delta), kv, s_row);

        if (write_out) {
            float o_val = sub_group_reduce_add(dot8(s_row, qv));
            if (lane == 0) {
                o_out[(long)t * (Hv * 128) + hv * 128 + v] = f32_to_bf16(o_val);
            }
        }
    }

    if (commit_state) {
        intel_sub_group_block_write8(s_ptr, as_uint8(s_row));
    }
}

// 5. GDN Per-Head Gated RMSNorm (plain norm_w, NOT 1+w, norm_before_gate=True):
//    y[v] = rmsnorm(o, eps) * norm_w[v] * silu(z[v])
//    Grid: (Hv, M, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_gdn_norm_gate_bf16(
    global const ushort* restrict o_in,      // [M, Hv * 128]
    global const ushort* restrict qkvz_in,   // [M, C_qkv + Hv * 128]
    global const ushort* restrict norm_w,    // [128] BF16 (plain w!)
    global ushort*       restrict y_out,     // [M, Hv * 128]
    const int C_qkv,
    const int z_stride,
    const int Hv,
    const float eps
) {
    int hv   = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[8];

    long o_off = (long)m * (Hv * 128) + hv * 128 + lid;
    long z_off = (long)m * z_stride + C_qkv + hv * 128 + lid;

    float ov = bf16_to_f32(o_in[o_off]);
    float zv = bf16_to_f32(qkvz_in[z_off]);

    float sq = sub_group_reduce_add(ov * ov);
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sq[0];

    float normed = ov * inv_rms * bf16_to_f32(norm_w[lid]);
    float gate   = zv / (1.0f + exp(-zv));
    y_out[o_off] = f32_to_bf16(normed * gate);
}

// 6. FullAttn QKV+Gate split + (1+w) QK-RMSNorm + Partial NeoX RoPE (rotary_dim=64, D=256) + KV Store
//    qkv_gate_in layout: [M, Hq*512 + Hkv*256 + Hkv*256]
//      For q head h: q_raw = [h*512 .. h*512+255], gate = [h*512+256 .. h*512+511]
//    One thread per head: no SLM, no barriers, every row moves as 256-byte sub-group block messages, and all
//    loads (head, norm weights, gate or V) are issued before the first use.
//    Grid: (Hq + Hkv, M, 1), Local: (16, 1, 1) [x[j] of lane l = dim j*16 + l]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen3_qkv_gate_norm_rope_store_bf16(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,   // [M]
    global const float*  restrict inv_freq,    // [32] (rotary_dim/2 = 32)
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    global ushort*       restrict k_cache,     // [max_seq, Hkv, 256]
    global ushort*       restrict v_cache,     // [max_seq, Hkv, 256]
    const int Hq,
    const int Hkv,
    const float eps
) {
    const int h    = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();

    const int pos = positions[m];
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    const int is_q = (h < Hq);
    const int hk   = h - Hq;
    global const ushort* src  = is_q ? (row + (long)h * 512) : (row + (long)Hq * 512 + (long)hk * 256);
    global const ushort* copy = is_q ? (src + 256) : (row + (long)Hq * 512 + (long)(Hkv + hk) * 256);  // gate or V
    global const ushort* nw   = is_q ? q_norm_w : k_norm_w;

    const ushort8 s0 = intel_sub_group_block_read_us8(src);
    const ushort8 s1 = intel_sub_group_block_read_us8(src + 128);
    const ushort8 w0 = intel_sub_group_block_read_us8(nw);
    const ushort8 w1 = intel_sub_group_block_read_us8(nw + 128);
    const ushort8 c0 = intel_sub_group_block_read_us8(copy);
    const ushort8 c1 = intel_sub_group_block_read_us8(copy + 128);
    const uint2 ifq = intel_sub_group_block_read2((global const uint*)inv_freq);   // dims lane, 16 + lane

    float x[16], w[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = bf16_to_f32(s0[j]); x[8 + j] = bf16_to_f32(s1[j]);
        w[j] = bf16_to_f32(w0[j]); w[8 + j] = bf16_to_f32(w1[j]);
    }

    // (1+w) GemmaRMSNorm over all 256 dims. The FP32 reduction tree is fixed: eight 32-dim partials, each a
    // 16-lane reduction of fma(a, a, b*b) over the pairs (i, i+32) for dims 0..63 and (i, i+1) above, then one
    // reduction over the eight partials.
    float sq[8];
    sq[0] = sub_group_reduce_add(fma(x[0], x[0], x[2] * x[2]));
    sq[1] = sub_group_reduce_add(fma(x[1], x[1], x[3] * x[3]));
    #pragma unroll
    for (int g = 2; g < 8; ++g) {
        // dims 64 + 32*(g-2) + {2*lane, 2*lane+1}: lanes 0..7 take them from register 2g, lanes 8..15 from 2g+1.
        const uint ie = (uint)((2 * lane) & 15), io = ie + 1u;
        const float e_lo = intel_sub_group_shuffle(x[2 * g], ie), e_hi = intel_sub_group_shuffle(x[2 * g + 1], ie);
        const float o_lo = intel_sub_group_shuffle(x[2 * g], io), o_hi = intel_sub_group_shuffle(x[2 * g + 1], io);
        const float e = (lane < 8) ? e_lo : e_hi;
        const float o = (lane < 8) ? o_lo : o_hi;
        sq[g] = sub_group_reduce_add(fma(e, e, o * o));
    }
    float part = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) part = (lane == g) ? sq[g] : part;
    const float inv_r = rsqrt(sub_group_reduce_add(part) / 256.0f + eps);

    #pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = bf16_to_f32(f32_to_bf16(x[j] * inv_r * (1.0f + w[j])));

    // NeoX RoPE on the pairs (i, i+32), i < 32: registers 0/2 hold i = lane, registers 1/3 hold i = 16 + lane.
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float angle = (float)pos * as_float(ifq[j]);
        const float cs = cos(angle);
        const float sn = sin(angle);
        const float a0 = x[j], a1 = x[j + 2];
        x[j]     = fma(a0, cs, -a1 * sn);
        x[j + 2] = fma(a1, cs,  a0 * sn);
    }

    ushort y[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) y[j] = f32_to_bf16(x[j]);

    global ushort* dst;
    global ushort* copy_dst;
    if (is_q) {
        const long off = ((long)m * Hq + h) * 256;
        dst = q_out + off;
        copy_dst = gate_out + off;
    } else {
        const long off = ((long)pos * Hkv + hk) * 256;
        dst = k_cache + off;
        copy_dst = v_cache + off;
    }
    intel_sub_group_block_write_us8(dst,       vload8(0, y));
    intel_sub_group_block_write_us8(dst + 128, vload8(1, y));
    intel_sub_group_block_write_us8(copy_dst,       c0);
    intel_sub_group_block_write_us8(copy_dst + 128, c1);
}

// 7. FullAttn output sigmoid gate multiply: attn_out[i] *= sigmoid(gate[i])
kernel void qwen3_attn_gate_mul_bf16(
    global ushort*       restrict attn_out, // [M, Hq*256]
    global const ushort* restrict gate,     // [M, Hq*256]
    const int N
) {
    int i = (int)get_global_id(0);
    int m = (int)get_group_id(1);
    if (i >= N) return;
    long off = (long)m * N + i;
    float a = bf16_to_f32(attn_out[off]);
    float g = bf16_to_f32(gate[off]);
    float s = 1.0f / (1.0f + exp(-g));
    attn_out[off] = f32_to_bf16(a * s);
}
