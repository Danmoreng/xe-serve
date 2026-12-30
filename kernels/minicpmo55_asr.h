// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Cohere Transcribe 2 Nano, a separate recognizer for microphone captions.
// Each launch processes only valid unpadded frames. The 1x1 projections,
// feed-forwards, D96 bidirectional attention, RMS and tied output head reuse
// existing BF16/XMX kernels. All lengths are bounded in cohere_asr.cpp.

// One work group per output time-frequency cell. The first 3x3 convolution
// broadcasts one channel. The next two are depthwise, followed by GEMM.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void cohere_subsample_bf16(
    const global ushort* restrict x, const global ushort* restrict w,
    const global ushort* restrict bias, global ushort* restrict out,
    const int frames, const int bins, const int first)
{
    const int t = (int)get_group_id(0);
    const int f = (int)get_group_id(1);
    const int c = (int)get_local_id(0);
    float v = mcpo_bf2f(bias[c]);
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int row = t * 2 + i / 3 - 1;
        const int col = f * 2 + i % 3 - 1;
        if ((uint)row < (uint)frames && (uint)col < (uint)bins) {
            const int pos = row * bins + col;
            v = fma(mcpo_bf2f(x[first ? pos : pos * 256 + c]), mcpo_bf2f(w[c * 9 + i]), v);
        }
    }
    out[(t * (bins / 2) + f) * 256 + c] =
        mcpo_f2bf(first ? mcpo_silu(mcpo_bf2f(mcpo_f2bf(v))) : v);
}

// NHWC except on the last pass, where the output projection consumes T,C,F.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void cohere_subsample_silu_bf16(
    const global ushort* restrict x, global ushort* restrict out, const int bins)
{
    const int t = (int)get_group_id(0);
    const int f = (int)get_group_id(1);
    const int c = (int)get_local_id(0);
    const int src = (t * bins + f) * 256 + c;
    const int dst = bins == 16 ? (t * 256 + c) * bins + f : src;
    out[dst] = mcpo_f2bf(mcpo_silu(mcpo_bf2f(x[src])));
}

// In-place plain RMS per head, followed by non-interleaved RoPE for
// self-attention only. One SIMD16 group owns both halves of a whole head.
// The exported model rounds normalized values before multiplying the gain.
inline float cohere_round(float x) { return mcpo_bf2f(mcpo_f2bf(x)); }

__attribute__((intel_reqd_sub_group_size(16)))
kernel void cohere_qk_norm_rope_bf16(
    global ushort* restrict data, const global ushort* restrict weight,
    const global ushort* restrict rope, const int width, const int position, const float eps)
{
    const int h = (int)get_group_id(0);
    const int row = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int stride = width / 2;
    global ushort* x = data + (row * (int)get_num_groups(0) + h) * width;
    float sum = 0.0f;
    for (int i = lane; i < width; i += 16) {
        const float a = mcpo_bf2f(x[i]);
        sum = fma(a, a, sum);
    }
    const float inv = rsqrt(sub_group_reduce_add(sum) / (float)width + eps);
    for (int i = lane; i < stride; i += 16) {
        const float a = cohere_round(cohere_round(mcpo_bf2f(x[i]) * inv) * mcpo_bf2f(weight[i]));
        const float b = cohere_round(cohere_round(mcpo_bf2f(x[i + stride]) * inv) * mcpo_bf2f(weight[i + stride]));
        if (position < 0) {
            x[i] = mcpo_f2bf(a);
            x[i + stride] = mcpo_f2bf(b);
        } else {
            const int off = (position + row) * width + i;
            const float cs = mcpo_bf2f(rope[off]);
            const float sn = mcpo_bf2f(rope[off + stride]);
            x[i] = mcpo_f2bf(cohere_round(a * cs) - cohere_round(b * sn));
            x[i + stride] = mcpo_f2bf(cohere_round(b * cs) + cohere_round(a * sn));
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void cohere_glu_bf16(const global ushort* restrict x, global ushort* restrict y)
{
    const int row = (int)get_group_id(1);
    const int c = (int)get_global_id(0);
    const int off = row * 1536 + c;
    y[row * 768 + c] = mcpo_f2bf(mcpo_bf2f(x[off]) * mcpo_sigmoid(mcpo_bf2f(x[off + 768])));
}

// Same-length depthwise convolution, inference batch norm and SiLU.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void cohere_conformer_conv_bf16(
    const global ushort* restrict x, const global ushort* restrict w,
    const global ushort* restrict bias, const global ushort* restrict mean,
    const global ushort* restrict variance, const global ushort* restrict gamma,
    const global ushort* restrict beta, global ushort* restrict y, const int frames)
{
    const int row = (int)get_group_id(1);
    const int c = (int)get_global_id(0);
    float a = mcpo_bf2f(bias[c]);
    #pragma unroll
    for (int r = 0; r < 9; ++r) {
        const int t = row + r - 4;
        if ((uint)t < (uint)frames)
            a = fma(mcpo_bf2f(x[t * 768 + c]), mcpo_bf2f(w[c * 9 + r]), a);
    }
    const float norm = (cohere_round(a) - mcpo_bf2f(mean[c])) * rsqrt(mcpo_bf2f(variance[c]) + 1e-5f);
    y[row * 768 + c] = mcpo_f2bf(mcpo_silu(cohere_round(fma(norm, mcpo_bf2f(gamma[c]), mcpo_bf2f(beta[c])))));
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void cohere_residual_bf16(global ushort* restrict x, const global ushort* restrict y, const float scale)
{
    const int i = (int)get_global_id(0);
    x[i] = mcpo_f2bf(fma(scale, mcpo_bf2f(y[i]), mcpo_bf2f(x[i])));
}

// Single-token D128 decoder. Self attention reads the populated GQA cache
// only. Cross attention reads all valid encoder positions with 8 KV heads.
// A work group owns one query head, one subgroup scores one key at a time.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void cohere_decode_attention_bf16(
    const global ushort* restrict q, const global ushort* restrict k,
    const global ushort* restrict v, global ushort* restrict y,
    const int tokens, const int kv_heads)
{
    const int h = (int)get_group_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int lid = (int)get_local_id(0);
    const int kh = h / (8 / kv_heads);
    local float scores[240];
    local float partial[8];
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = mcpo_bf2f(q[h * 128 + i * 16 + lane]);
    float top = -INFINITY;
    for (int t = sg; t < tokens; t += 8) {
        const int off = (t * kv_heads + kh) * 128;
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc = fma(qv[i], mcpo_bf2f(k[off + i * 16 + lane]), acc);
        const float score = sub_group_reduce_add(acc) * 0.08838834764831845f;
        top = fmax(top, score);
        if (lane == 0) scores[t] = score;
    }
    if (lane == 0) partial[sg] = top;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float maximum = sub_group_reduce_max(lane < 8 ? partial[lane] : -INFINITY);
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (int t = lid; t < tokens; t += 128) {
        const float p = exp(scores[t] - maximum);
        sum += p;
        scores[t] = p;
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) partial[sg] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = 1.0f / sub_group_reduce_add(lane < 8 ? partial[lane] : 0.0f);
    float acc = 0.0f;
    for (int t = 0; t < tokens; ++t)
        acc = fma(scores[t], mcpo_bf2f(v[(t * kv_heads + kh) * 128 + lid]), acc);
    y[h * 128 + lid] = mcpo_f2bf(acc * inv);
}

// Silero v6 16 kHz endpointing. One row contains 64 context samples and
// 512 new samples. The exported STFT drops the first time column after
// symmetric reflection, leaving four windows starting at 0,128,256,384.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void silero_v6_features(
    const global float* restrict input, const global float* restrict basis,
    global float* restrict out)
{
    const int row = (int)get_group_id(0);
    const int f = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int start = (row % 4) * 128;
    const global float* x = input + (row / 4) * 576;
    float re = 0.0f, im = 0.0f;
    for (int j = lane; j < 256; j += 16) {
        const int off = start + j;
        const float v = x[off < 576 ? off : 1150 - off];
        re = fma(v, basis[f * 256 + j], re);
        im = fma(v, basis[(f + 129) * 256 + j], im);
    }
    re = sub_group_reduce_add(re);
    im = sub_group_reduce_add(im);
    if (!lane) out[row * 129 + f] = sqrt(re * re + im * im);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void silero_v6_conv(
    const global float* restrict input, const global float* restrict weight,
    const global float* restrict bias, global float* restrict out,
    const int width, const int stride, const int channels)
{
    const int idx = (int)get_group_id(0);
    const int f = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int center = (idx % (width / stride)) * stride;
    const int base = (idx / (width / stride)) * width;
    float acc = 0.0f;
    for (int j = 0; j < 3; ++j) {
        const int t = center + j - 1;
        if ((uint)t >= (uint)width) continue;
        for (int c = lane; c < channels; c += 16) {
            acc = fma(input[(base + t) * channels + c], weight[(f * 3 + j) * channels + c], acc);
        }
    }
    acc = sub_group_reduce_add(acc);
    if (!lane) out[idx * (int)get_num_groups(1) + f] = fmax(0.0f, acc + bias[f]);
}

// One work group updates the 128-dimensional state in chronological order.
// IOFC gate weights are packed as [input or hidden, gate, output].
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void silero_v6_lstm(
    const global float* restrict x, const global float* restrict w,
    const global float* restrict b, const global float* restrict proj,
    const global float* restrict bias, global float* restrict state,
    global float* restrict probs, const int n)
{
    const int i = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    local float prev[128], partial[8];
    float h = state[i], c = state[128 + i];
    for (int t = 0; t < n; ++t) {
        prev[i] = h;
        barrier(CLK_LOCAL_MEM_FENCE);
        float4 gates = (float4)(b[i], b[i + 128], b[i + 256], b[i + 384]);
        __attribute__((opencl_unroll_hint(4)))
        for (int k = 0; k < 256; ++k) {
            const float a = k < 128 ? x[t * 128 + k] : prev[k - 128];
            const global float* p = w + k * 512 + i;
            gates = fma((float4)(a), (float4)(p[0], p[128], p[256], p[384]), gates);
        }
        c = fma(mcpo_sigmoid(gates.z), c, mcpo_sigmoid(gates.x) * tanh(gates.w));
        h = mcpo_sigmoid(gates.y) * tanh(c);
        float s = sub_group_reduce_add(fmax(0.0f, h) * proj[i]);
        if (lane == 0) partial[sg] = s;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!sg) {
            float sum = sub_group_reduce_add(lane < 8 ? partial[lane] : 0.0f);
            if (!lane) probs[t] = mcpo_sigmoid(sum + bias[0]);
        }
    }
    state[i] = h;
    state[128 + i] = c;
}
