#pragma OPENCL FP_CONTRACT OFF

inline float f32(ushort x) { return as_float((uint)x << 16); }
inline ushort bf16(float x) {
    uint bits = as_uint(x);
    return (ushort)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// BF16 XMX tile from xe2_ops.cl's lm_head_bf16_xmx_f32. Each subgroup
// computes 16 rows and 32 columns of A @ W^T with FP32 accumulators.
inline void matmul_tile(global const ushort* A, global const ushort* correction,
                        global const ushort* W,
                        int m, int rows, int col, int cols, int width,
                        private float8 acc[4]) {
    float8 correction_acc[4] = {0, 0, 0, 0};
    for (int k = 0; k < width; k += 32) {
        ushort block[64];
        intel_sub_group_2d_block_read_16b_32r16x2c(
            (global void*)W, width * 2, cols, width * 2, (int2)(k, col), block);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m < rows) {
            global const uint4* row = (global const uint4*)(A + m * width + k);
            a0 = as_int8((uint8)(row[0], row[1]));
            a1 = as_int8((uint8)(row[2], row[3]));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                as_short8(vload8(i, block)), a0, acc[i]);
            acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                as_short8(vload8(i + 4, block)), a1, acc[i]);
        }
        if (correction) {
            if (m < rows) {
                global const uint4* row = (global const uint4*)(correction + m * width + k);
                a0 = as_int8((uint8)(row[0], row[1]));
                a1 = as_int8((uint8)(row[2], row[3]));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                correction_acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    as_short8(vload8(i, block)), a0, correction_acc[i]);
                correction_acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    as_short8(vload8(i + 4, block)), a1, correction_acc[i]);
            }
        }
    }
    if (correction) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += correction_acc[i];
    }
}

inline int tile_column() { return ((int)get_group_id(0) * 4 + get_sub_group_id()) * 32; }
inline int tile_row() { return (int)get_group_id(1) * 16 + get_sub_group_local_id(); }

// Preserve the BF16 boundary after the biased projection, then fuse the
// optional GELU or residual into the same store as the projection.
inline void vision_epilogue(global ushort* dst, float projected, int act_mode, int add_residual) {
    const ushort rounded = bf16(projected);
    const float x = f32(rounded);
    if (add_residual) {
        *dst = bf16(f32(*dst) + x);
    } else if (act_mode == 1) {
        const float inner = 0.7978845608028654f * fma(0.044715f, x * x * x, x);
        *dst = bf16(0.5f * x * (1.0f + tanh(inner)));
    } else if (act_mode == 2) {
        *dst = bf16(0.5f * x * (1.0f + erf(x * 0.7071067811865475f)));
    } else {
        *dst = rounded;
    }
}

// 64 x 64 SLM tile reused from qwen4_ops.cl (qwen4_bf16_gemm_xmx_fast).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void vision_bf16_gemm_xmx_fast(
    global const ushort* restrict A, // [M, K] BF16
    global const ushort* restrict W, // [N, K] BF16
    global const ushort* restrict bias,
    global ushort*       restrict Y, // [M, N] BF16
    const int M,
    const int N,
    const int K,
    const int act_mode,
    const int add_residual
) {
    int n_wg = (int)get_group_id(0) * 64;
    int m_wg = (int)get_group_id(1) * 64;
    int lid  = (int)get_local_id(0); // 0..127
    int sg   = lid >> 4;             // 0..7
    int lane = lid & 15;             // 0..15
    int sg_m = sg >> 2;              // 0..1 (32 rows each -> 4x float8!)
    int sg_n = sg & 3;               // 0..3 (16 cols each)

    local ushort A_slm[64][32];      // 4.0 KiB (A_slm[m][k], accessed across lanes by k=lane -> 0 bank conflicts!)
    local uint   W_slm_t[16][65];    // 4.16 KiB (packed 2xBF16 k-pairs x 64 N-cols, stride 65 -> 0 bank conflicts!)

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);

    // 128 threads load 64 rows x 4 uint4s = 256 uint4s in 2 passes (32 rows/pass!)
    int l_row0 = lid >> 2;           // 0..31
    int l_vec  = lid & 3;            // 0..3 (8 ushorts = 4 uint k-pairs!)
    int rm0 = sg_m * 32;
    int rn  = sg_n * 16 + lane;

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r = l_row0 + p * 32;
            int gm = m_wg + r;
            uint4 av = (gm < M) ? ((global const uint4*)(A + (long)gm * K + k0))[l_vec] : (uint4)(0u);
            ((local uint4*)&A_slm[r][0])[l_vec] = av;

            int gn = n_wg + r;
            uint4 wv = (gn < N) ? ((global const uint4*)(W + (long)gn * K + k0))[l_vec] : (uint4)(0u);
            int kp0 = l_vec * 4;
            W_slm_t[kp0 + 0][r] = wv.x;
            W_slm_t[kp0 + 1][r] = wv.y;
            W_slm_t[kp0 + 2][r] = wv.z;
            W_slm_t[kp0 + 3][r] = wv.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int kk = kh * 16;
            int kp = kh * 8;
            // ZERO bank conflicts: 16 lanes read consecutive W_slm_t[kp+i][rn] (rn = sg_n*16 + lane)!
            int8 b_w = (int8)(
                as_int(W_slm_t[kp + 0][rn]), as_int(W_slm_t[kp + 1][rn]),
                as_int(W_slm_t[kp + 2][rn]), as_int(W_slm_t[kp + 3][rn]),
                as_int(W_slm_t[kp + 4][rn]), as_int(W_slm_t[kp + 5][rn]),
                as_int(W_slm_t[kp + 6][rn]), as_int(W_slm_t[kp + 7][rn])
            );
            short8 a0 = (short8)(
                (short)A_slm[rm0 +  0][kk + lane], (short)A_slm[rm0 +  1][kk + lane],
                (short)A_slm[rm0 +  2][kk + lane], (short)A_slm[rm0 +  3][kk + lane],
                (short)A_slm[rm0 +  4][kk + lane], (short)A_slm[rm0 +  5][kk + lane],
                (short)A_slm[rm0 +  6][kk + lane], (short)A_slm[rm0 +  7][kk + lane]
            );
            short8 a1 = (short8)(
                (short)A_slm[rm0 +  8][kk + lane], (short)A_slm[rm0 +  9][kk + lane],
                (short)A_slm[rm0 + 10][kk + lane], (short)A_slm[rm0 + 11][kk + lane],
                (short)A_slm[rm0 + 12][kk + lane], (short)A_slm[rm0 + 13][kk + lane],
                (short)A_slm[rm0 + 14][kk + lane], (short)A_slm[rm0 + 15][kk + lane]
            );
            short8 a2 = (short8)(
                (short)A_slm[rm0 + 16][kk + lane], (short)A_slm[rm0 + 17][kk + lane],
                (short)A_slm[rm0 + 18][kk + lane], (short)A_slm[rm0 + 19][kk + lane],
                (short)A_slm[rm0 + 20][kk + lane], (short)A_slm[rm0 + 21][kk + lane],
                (short)A_slm[rm0 + 22][kk + lane], (short)A_slm[rm0 + 23][kk + lane]
            );
            short8 a3 = (short8)(
                (short)A_slm[rm0 + 24][kk + lane], (short)A_slm[rm0 + 25][kk + lane],
                (short)A_slm[rm0 + 26][kk + lane], (short)A_slm[rm0 + 27][kk + lane],
                (short)A_slm[rm0 + 28][kk + lane], (short)A_slm[rm0 + 29][kk + lane],
                (short)A_slm[rm0 + 30][kk + lane], (short)A_slm[rm0 + 31][kk + lane]
            );
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_w, c0);
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_w, c1);
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, b_w, c2);
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, b_w, c3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int col = n_wg + rn;
    if (col < N) {
        const float b = f32(bias[col]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int m = m_wg + rm0 + r;
            if (m      < M) vision_epilogue(Y + (long)m       * N + col, c0[r] + b, act_mode, add_residual);
            if (m +  8 < M) vision_epilogue(Y + (long)(m + 8) * N + col, c1[r] + b, act_mode, add_residual);
            if (m + 16 < M) vision_epilogue(Y + (long)(m +16) * N + col, c2[r] + b, act_mode, add_residual);
            if (m + 24 < M) vision_epilogue(Y + (long)(m +24) * N + col, c3[r] + b, act_mode, add_residual);
        }
    }
}

kernel void vision_add_position(global ushort* x, global const ushort* table,
                                global const int4* indices, global const float4* weights,
                                int hidden) {
    const int row = get_group_id(1), col = get_global_id(0);
    if (col >= hidden) return;
    const int4 idx = indices[row];
    const float4 w = weights[row];
    float pos = w.x * f32(table[idx.x * hidden + col]);
    pos += w.y * f32(table[idx.y * hidden + col]);
    pos += w.z * f32(table[idx.z * hidden + col]);
    pos += w.w * f32(table[idx.w * hidden + col]);
    x[row * hidden + col] = bf16(f32(x[row * hidden + col]) + f32(bf16(pos)));
}

// Vectorized FP32 Welford tree from vllm.cpp's native XPU vision
// LayerNorm, adapted from torch-xpu-ops. Apache-2.0 notice in
// third_party/torch_xpu_layer_norm/LICENSE.
inline float3 moments_add(float3 a, float value) {
    const float count = a.z + 1.0f;
    const float delta = value - a.x;
    const float mean = fma(delta, native_recip(count), a.x);
    return (float3)(mean, fma(delta, value - mean, a.y), count);
}

inline float3 moments_merge(float3 a, float3 b) {
    const float count = a.z + b.z;
    const float inverse = native_recip(count);
    const float na = b.z * inverse, nb = a.z * inverse;
    const float delta = a.x - b.x;
    return (float3)(fma(na, b.x, nb * a.x), fma(delta * delta * b.z, nb, b.y + a.y), count);
}

__attribute__((intel_reqd_sub_group_size(32)))
kernel void vision_norm(global const ushort* x, global const ushort* w, global const ushort* b,
                        global ushort* out, int width) {
    const int row = get_group_id(0), tid = get_local_id(0);
    const int lane = get_sub_group_local_id(), subgroup = get_sub_group_id();
    local float3 partial[8];
    float3 moment = (float3)(0.0f);
    for (int i = tid * 4; i < width; i += 256 * 4) {
        const ushort4 values = vload4(0, x + row * width + i);
        #pragma unroll
        for (int k = 0; k < 4; ++k) moment = moments_add(moment, f32(values[k]));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float3 shifted = (float3)(sub_group_shuffle_down(moment.x, d),
                                        sub_group_shuffle_down(moment.y, d),
                                        sub_group_shuffle_down(moment.z, d));
        moment = moments_merge(moment, shifted);
    }
    if (lane == 0) partial[subgroup] = moment;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = 4; d > 0; d >>= 1) {
        if (lane == 0 && subgroup < d) moment = moments_merge(moment, partial[subgroup + d]);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane == 0 && subgroup < d) partial[subgroup] = moment;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = partial[0].x;
    const float scale = rsqrt(partial[0].y / (float)width + 1e-6f);
    for (int i = tid; i < width; i += 256)
        out[row * width + i] = bf16(fma((f32(x[row * width + i]) - mean) * scale, f32(w[i]), f32(b[i])));
}

// Qwen4 uses all 72 dimensions of each head, with separate H/W frequencies.
// Pad Q/K to 96 for XMX reads. Transpose V for the second XMX multiplication.
kernel void vision_qkv(global const ushort* fused, global const float2* rope,
                       global ushort* q, global ushort* k, global ushort* v,
                       int rows, int padded_rows, int heads) {
    const int d = get_local_id(0), row = get_group_id(1), head = get_group_id(2);
    const int off = (head * rows + row) * 96;
    if (d >= 36) {
        if (d < 48) {
            const int pad = 72 + 2 * (d - 36);
            q[off + pad] = q[off + pad + 1] = 0;
            k[off + pad] = k[off + pad + 1] = 0;
        }
        return;
    }
    const int hidden = heads * 72;
    const int src = row * 3 * hidden + head * 72 + d;
    const float2 c = rope[row * 36 + d];
    const float q0 = f32(fused[src]), q1 = f32(fused[src + 36]);
    const float k0 = f32(fused[src + hidden]), k1 = f32(fused[src + hidden + 36]);
    q[off + d] = bf16(q0 * c.x - q1 * c.y);
    q[off + d + 36] = bf16(q1 * c.x + q0 * c.y);
    k[off + d] = bf16(k0 * c.x - k1 * c.y);
    k[off + d + 36] = bf16(k1 * c.x + k0 * c.y);
    v[(head * 96 + d) * padded_rows + row] = fused[src + 2 * hidden];
    v[(head * 96 + d + 36) * padded_rows + row] = fused[src + 2 * hidden + 36];
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void vision_qk(global const ushort* q, global const ushort* k, global float* scores,
                      int rows, int padded_rows, int start, int batch) {
    const int col = tile_column(), m = tile_row(), head = get_group_id(2);
    if (col >= rows) return;
    float8 acc[4] = {0, 0, 0, 0};
    matmul_tile(q + (head * rows + start) * 96, 0, k + head * rows * 96,
                m, batch, col, rows, 96, acc);
    if (m >= batch) return;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        vstore8(acc[i] * 0.1178511301977579f, i, scores + (head * batch + m) * padded_rows + col);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void vision_softmax(global const float* scores, global ushort* probabilities, global float* reciprocals,
                           int rows, int padded_rows) {
    const int base = (get_group_id(1) * get_num_groups(0) + get_group_id(0)) * padded_rows;
    const int tid = get_local_id(0), lane = get_sub_group_local_id(), subgroup = get_sub_group_id();
    local float reductions[8], max_score;
    float max_local = -INFINITY;
    for (int i = tid; i < rows; i += 128) max_local = fmax(max_local, scores[base + i]);
    max_local = sub_group_reduce_max(max_local);
    if (lane == 0) reductions[subgroup] = max_local;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
        max_local = sub_group_reduce_max(lane < 8 ? reductions[lane] : -INFINITY);
        if (lane == 0) max_score = max_local;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (int i = tid; i < rows; i += 128) sum += exp(scores[base + i] - max_score);
    sum = sub_group_reduce_add(sum);
    if (lane == 0) reductions[subgroup] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
        sum = sub_group_reduce_add(lane < 8 ? reductions[lane] : 0.0f);
        if (lane == 0) reciprocals[base / padded_rows] = 1.0f / sum;
    }
    global ushort* correction = probabilities + get_num_groups(0) * get_num_groups(1) * padded_rows;
    for (int i = tid; i < padded_rows; i += 128) {
        const float p = i < rows ? exp(scores[base + i] - max_score) : 0.0f;
        const ushort hi = bf16(p);
        probabilities[base + i] = hi;
        // Preserve the FP32 softmax across the BF16 matrix boundary.
        // Carry the exponent's rounding remainder into a second XMX accumulator.
        correction[base + i] = bf16(p - f32(hi));
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void vision_pv(global const ushort* probabilities, global const ushort* v,
                      global ushort* out, global const float* reciprocals, int padded_rows, int start, int batch, int heads) {
    const int col = tile_column(), m = tile_row(), head = get_group_id(2);
    if (col >= 72) return;
    float8 acc[4] = {0, 0, 0, 0};
    const int stride = batch * padded_rows;
    matmul_tile(probabilities + head * stride, probabilities + (heads + head) * stride,
                v + head * 96 * padded_rows,
                m, batch, col, 96, padded_rows, acc);
    if (m >= batch) return;
    global ushort* dst = out + ((start + m) * heads + head) * 72 + col;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (col + 8 * i >= 72) break;
        ushort8 val;
        #pragma unroll
        for (int j = 0; j < 8; ++j) val[j] = bf16(acc[i][j] * reciprocals[head * batch + m]);
        vstore8(val, i, dst);
    }
}
