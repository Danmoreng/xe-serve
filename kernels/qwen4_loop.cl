// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Looped-Qwen4-35B-A3B workspace entry & cross-pass mixer kernels (Intel Xe2).
// Strictly row-independent (M-invariant): every row computes identical FP32 math
// with a single round-to-nearest-even BF16 conversion at the end.

inline float bf16_to_f32(ushort u) {
    return as_float(((uint)u) << 16);
}

inline ushort f32_to_bf16_rne(float f) {
    uint u = as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 0x0040u); // NaN
    uint lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (ushort)(u >> 16);
}

// 1. Entry prep: grouped (1+w) RMSNorm on A and S_prev per stream h in 0..3.
// Grid: (4, M, 1), Local: (256, 1, 1).
// Writes out_cat[m, 0..8191] = ns, out_cat[m, 8192..16383] = na (ns FIRST, then na).
kernel void qwen4_loop_entry_prep(
    global const ushort* restrict A,         // [M, 8192] BF16
    global const ushort* restrict S_prev,    // [M, 8192] BF16
    global const float*  restrict norm_a,    // [8192] F32
    global const float*  restrict norm_s,    // [8192] F32
    global float*        restrict out_cat,   // [M, 16384] F32
    global float*        restrict out_rms_a, // [M, 4] F32
    global float*        restrict out_rms_ns,// [M, 4] F32
    const int M,
    const float eps
) {
    int h   = (int)get_group_id(0); // 0..3
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0); // 0..255
    if (m >= M) return;

    const int base_h = h * 2048;
    const size_t row8 = (size_t)m * 8192 + (size_t)base_h;
    const size_t row16 = (size_t)m * 16384 + (size_t)base_h;

    float sa = 0.0f, ss = 0.0f;
    for (int d = lid; d < 2048; d += 256) {
        float af = bf16_to_f32(A[row8 + d]);
        float sf = bf16_to_f32(S_prev[row8 + d]);
        sa += af * af;
        ss += sf * sf;
    }
    local float shm_a[256];
    local float shm_s[256];
    shm_a[lid] = sa;
    shm_s[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) {
            shm_a[lid] += shm_a[lid + st];
            shm_s[lid] += shm_s[lid + st];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float rms_a = sqrt(shm_a[0] * (1.0f / 2048.0f) + eps);
    float rms_s = sqrt(shm_s[0] * (1.0f / 2048.0f) + eps);
    float inv_a = 1.0f / rms_a;
    float inv_s = 1.0f / rms_s;

    float sns = 0.0f;
    for (int d = lid; d < 2048; d += 256) {
        float af = bf16_to_f32(A[row8 + d]);
        float sf = bf16_to_f32(S_prev[row8 + d]);
        float na = (af * inv_a) * (1.0f + norm_a[base_h + d]);
        float ns = (sf * inv_s) * (1.0f + norm_s[base_h + d]);
        out_cat[row16 + d]        = ns;
        out_cat[row16 + 8192 + d] = na;
        sns += ns * ns;
    }
    shm_s[lid] = sns;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) shm_s[lid] += shm_s[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out_rms_a[(size_t)m * 4 + h]  = rms_a;
        out_rms_ns[(size_t)m * 4 + h] = sqrt(shm_s[0] * (1.0f / 2048.0f) + eps);
    }
}

// 2. Mixer prep: grouped (1+w) RMSNorm on S_prev into FP32 [M, 8192].
// Grid: (4, M, 1), Local: (256, 1, 1).
kernel void qwen4_loop_mixer_prep(
    global const ushort* restrict S_prev, // [M, 8192] BF16
    global const float*  restrict norm_m, // [8192] F32
    global float*        restrict out_u,  // [M, 8192] F32
    const int M,
    const float eps
) {
    int h   = (int)get_group_id(0);
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    if (m >= M) return;

    const int base_h = h * 2048;
    const size_t row8 = (size_t)m * 8192 + (size_t)base_h;
    float ss = 0.0f;
    for (int d = lid; d < 2048; d += 256) {
        float sf = bf16_to_f32(S_prev[row8 + d]);
        ss += sf * sf;
    }
    local float shm[256];
    shm[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) shm[lid] += shm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_s = 1.0f / sqrt(shm[0] * (1.0f / 2048.0f) + eps);
    for (int d = lid; d < 2048; d += 256) {
        float sf = bf16_to_f32(S_prev[row8 + d]);
        out_u[row8 + d] = (sf * inv_s) * (1.0f + norm_m[base_h + d]);
    }
}

// 3. Low-rank down projection: U128[m, r] = sum_k X[m, k] * W_t[k, r].
// X: FP32 [M, K], W_t: BF16 [K, 128], U128: FP32 [M, 128].
// Grid: (8, M, 1), Local: (256, 1, 1) -> 16 output cols x 16 K-workers per WG.
// 100% coalesced BF16 reads, deterministic K-reduction, strictly M-invariant.
kernel void qwen4_loop_lr_down(
    global const float*  restrict X,     // [M, K] F32
    global const ushort* restrict W_t,   // [K, 128] BF16
    global float*        restrict U128,  // [M, 128] F32
    const int M,
    const int K
) {
    int col_blk = (int)get_group_id(0); // 0..7 -> 16 cols each
    int m       = (int)get_group_id(1);
    int lid     = (int)get_local_id(0); // 0..255
    if (m >= M) return;

    int c_local = lid & 15;             // 0..15
    int kw      = lid >> 4;             // 0..15
    int col     = col_blk * 16 + c_local;
    global const float* xr = X + (size_t)m * K;

    float acc = 0.0f;
    for (int k = kw; k < K; k += 16) {
        acc += xr[k] * bf16_to_f32(W_t[(size_t)k * 128 + col]);
    }
    local float shm[16][16];
    shm[kw][c_local] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 8; st > 0; st >>= 1) {
        if (kw < st) shm[kw][c_local] += shm[kw + st][c_local];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (kw == 0) {
        U128[(size_t)m * 128 + col] = shm[0][c_local];
    }
}

// 4. Low-rank up projection: delta[m, d] = sum_r U128[m, r] * W_t[r, d].
// U128: FP32 [M, 128], W_t: BF16 [128, 8192], delta: FP32 [M, 8192].
// Grid: (32, M, 1), Local: (256, 1, 1).
kernel void qwen4_loop_lr_up(
    global const float*  restrict U128,   // [M, 128] F32
    global const ushort* restrict W_t,    // [128, 8192] BF16
    global float*        restrict delta,  // [M, 8192] F32
    const int M
) {
    int wg  = (int)get_group_id(0); // 0..31 -> 256 cols each
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    if (m >= M) return;

    local float u_shm[128];
    if (lid < 128) u_shm[lid] = U128[(size_t)m * 128 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    int col = wg * 256 + lid;
    float acc = 0.0f;
    for (int r = 0; r < 128; ++r) {
        acc += u_shm[r] * bf16_to_f32(W_t[(size_t)r * 8192 + col]);
    }
    delta[(size_t)m * 8192 + col] = acc;
}

// 5. Entry finalize: out = bf16(A + gs_tanh*(s_hat - A) + gm_tanh*delta_hat).
// Grid: (4, M, 1), Local: (256, 1, 1).
kernel void qwen4_loop_entry_finalize(
    global const ushort* restrict A,         // [M, 8192] BF16
    global const float*  restrict cat_ns,    // [M, 16384] F32 (first 8192 = ns)
    global const float*  restrict delta,     // [M, 8192] F32
    global const float*  restrict rms_a_buf, // [M, 4] F32
    global const float*  restrict rms_ns_buf,// [M, 4] F32
    global const float*  restrict gs_tanh,   // [8192] F32
    global const float*  restrict gm_tanh,   // [8192] F32
    global ushort*       restrict out_bf16,  // [M, 8192] BF16
    const int M,
    const float eps
) {
    int h   = (int)get_group_id(0);
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    if (m >= M) return;

    const int base_h = h * 2048;
    const size_t row8  = (size_t)m * 8192  + (size_t)base_h;
    const size_t row16 = (size_t)m * 16384 + (size_t)base_h;

    float sd = 0.0f;
    for (int d = lid; d < 2048; d += 256) {
        float df = delta[row8 + d];
        sd += df * df;
    }
    local float shm[256];
    shm[lid] = sd;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) shm[lid] += shm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float rms_a  = rms_a_buf[(size_t)m * 4 + h];
    float rms_ns = rms_ns_buf[(size_t)m * 4 + h];
    float rms_d  = sqrt(shm[0] * (1.0f / 2048.0f) + eps);
    float s_scale = rms_a / rms_ns;
    float d_scale = rms_a / rms_d;

    for (int d = lid; d < 2048; d += 256) {
        float af    = bf16_to_f32(A[row8 + d]);
        float s_hat = cat_ns[row16 + d] * s_scale;
        float d_hat = delta[row8 + d]   * d_scale;
        float y = af + gs_tanh[base_h + d] * (s_hat - af) + gm_tanh[base_h + d] * d_hat;
        out_bf16[row8 + d] = f32_to_bf16_rne(y);
    }
}

// 6. Mixer finalize: out = bf16(one_plus_dkappa * X + gamma_tanh * delta_hat).
// Grid: (4, M, 1), Local: (256, 1, 1). Can operate in-place (out_bf16 == X).
kernel void qwen4_loop_mixer_finalize(
    global const ushort* restrict X,               // [M, 8192] BF16
    global const float*  restrict delta,           // [M, 8192] F32
    global const float*  restrict one_plus_dkappa, // [8192] F32
    global const float*  restrict gamma_tanh,      // [8192] F32
    global ushort*       restrict out_bf16,        // [M, 8192] BF16
    const int M,
    const float eps
) {
    int h   = (int)get_group_id(0);
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    if (m >= M) return;

    const int base_h = h * 2048;
    const size_t row8 = (size_t)m * 8192 + (size_t)base_h;

    float sx = 0.0f, sd = 0.0f;
    for (int d = lid; d < 2048; d += 256) {
        float xf = bf16_to_f32(X[row8 + d]);
        float df = delta[row8 + d];
        sx += xf * xf;
        sd += df * df;
    }
    local float shm_x[256];
    local float shm_d[256];
    shm_x[lid] = sx;
    shm_d[lid] = sd;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) {
            shm_x[lid] += shm_x[lid + st];
            shm_d[lid] += shm_d[lid + st];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float rms_x = sqrt(shm_x[0] * (1.0f / 2048.0f) + eps);
    float rms_d = sqrt(shm_d[0] * (1.0f / 2048.0f) + eps);
    float d_scale = rms_x / rms_d;

    for (int d = lid; d < 2048; d += 256) {
        float xf    = bf16_to_f32(X[row8 + d]);
        float d_hat = delta[row8 + d] * d_scale;
        float y = one_plus_dkappa[base_h + d] * xf + gamma_tanh[base_h + d] * d_hat;
        out_bf16[row8 + d] = f32_to_bf16_rne(y);
    }
}
