// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
// Ideogram 4.6 Dev. One compact, noncausal [text,references,image] segment.
#pragma OPENCL FP_CONTRACT OFF
#define D 4608
#define PITCH (3 * D)
#define SG16 __attribute__((intel_reqd_sub_group_size(16)))

inline float expand_bf(ushort b) { return as_float(((uint)b) << 16); }
inline ushort bf(float f) {
    const uint u = as_uint(f);
    return (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float round_bf(float f) { return expand_bf(bf(f)); }

// One 256-thread group per row. Modes 0/2 do pre-norm and scale, 1/3
// do post-norm, gate and residual. Bit 2 marks pre-activated modulators.
SG16 kernel void id46_norm(
    global const ushort* src, global const ushort* gain, global const ushort* mod,
    global const ushort* residual, global ushort* out, int mode
) {
    const int row = get_group_id(0), tid = get_local_id(0);
    local float sums[16];
    float sum = 0.0f;
    float values[D/256];
    #pragma unroll
    for (int r = 0; r < D/256; ++r) {
        float a = expand_bf(src[row * D + tid + r*256]);
        values[r] = a;
        sum = fma(a, a, sum);
    }
    sum = sub_group_reduce_add(sum);
    if ((tid & 15) == 0) sums[tid >> 4] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float total = sub_group_reduce_add(sums[tid]);
        if (tid == 0) sums[0] = 1.0f / sqrt(total / D + 1e-5f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sums[0];
    #pragma unroll
    for (int r = 0; r < D/256; ++r) {
        const int i = tid + r*256;
        const int j = row * D + i;
        float a = round_bf(values[r] * inv * expand_bf(gain[i]));
        float m = expand_bf(mod[(mode & 3) * D + i]);
        if (mode < 4) m = round_bf((mode & 1) ? tanh(m) : 1.0f + m);
        if (mode & 1)
            out[j] = bf(expand_bf(residual[j]) + round_bf(m * a));
        else
            out[j] = bf(m * a);
    }
}

// One subgroup owns a complete head, so in-place split-half rotation
// needs no cross-subgroup communication. Values stay in the QKV buffer.
SG16 kernel void id46_qk_rope(
    global ushort* qkv, global const ushort* qgain, global const ushort* kgain,
    global const float2* rope
) {
    const int row = get_group_id(0), head = get_group_id(1), k = get_group_id(2);
    const int lane = get_sub_group_local_id();
    global ushort* x = qkv + row * PITCH + k * D + head * 256;
    global const ushort* w = k ? kgain : qgain;
    float sum = 0.0f;
    for (int j = lane; j < 256; j += 16) {
        const float v = expand_bf(x[j]);
        sum = fma(v, v, sum);
    }
    const float inv = 1.0f / sqrt(sub_group_reduce_add(sum) / 256.0f + 1e-5f);
    for (int j = lane; j < 128; j += 16) {
        const float2 cs = rope[row * 128 + j];
        const float a = round_bf(expand_bf(x[j]) * inv * expand_bf(w[j]));
        const float b = round_bf(expand_bf(x[j+128]) * inv * expand_bf(w[j+128]));
        x[j] = bf(cs.x * a - cs.y * b);
        x[j+128] = bf(cs.y * a + cs.x * b);
    }
}

// Adjacent workgroups rotate all 36 Q/K heads from the same row.
// Each lane reads both split halves once and keeps them through RMSNorm.
SG16 kernel void id46_qk_rope_block(
    global ushort* qkv, global const ushort* qgain, global const ushort* kgain,
    global const float2* rope
) {
    const int i = get_group_id(0);
    const int row = i / 36, head = i % 18, k = (i / 18) % 2;
    const int lane = get_sub_group_local_id();
    global ushort* x = qkv + row * PITCH + k * D + head * 256;
    global const ushort* w = k ? kgain : qgain;
    ushort xval[16], wval[16];
    vstore8(intel_sub_group_block_read_us8(x),0,xval);
    vstore8(intel_sub_group_block_read_us8(x+128),1,xval);
    vstore8(intel_sub_group_block_read_us8(w),0,wval);
    vstore8(intel_sub_group_block_read_us8(w+128),1,wval);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float v = expand_bf(xval[j]);
        sum = fma(v, v, sum);
    }
    const float inv = 1.0f / sqrt(sub_group_reduce_add(sum) / 256.0f + 1e-5f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 cs = rope[row*128 + lane + 16*j];
        const float a = round_bf(expand_bf(xval[j]) * inv * expand_bf(wval[j]));
        const float b = round_bf(expand_bf(xval[j+8]) * inv * expand_bf(wval[j+8]));
        xval[j] = bf(cs.x * a - cs.y * b);
        xval[j+8] = bf(cs.y * a + cs.x * b);
    }
    intel_sub_group_block_write_us8(x,vload8(0,xval));
    intel_sub_group_block_write_us8(x+128,vload8(1,xval));
}

kernel void id46_swiglu(global ushort* gate, global const ushort* up) {
    const int j = get_global_id(0);
    const float x = expand_bf(gate[j]);
    gate[j] = bf(round_bf(x / (1.0f + exp(-x))) * expand_bf(up[j]));
}

// 8 queries x 16 keys at a time per subgroup. Xe2 2D reads zero-fill
// the last tile. Mask invalid keys *before* the online softmax reduction.
// FP32 state, BF16 XMX products. No L x L matrix and no KV cache.
// Q and V reads each cover two adjacent 16-wide blocks. The Q view
// starts at this head with the original QKV row pitch.
SG16 kernel void id46_attention(
    global const ushort* qkv, global ushort* out, int rows
) {
    const int q0 = (get_group_id(0) * (get_local_size(0)/16) + get_sub_group_id()) * 8;
    const int h = get_group_id(1) * 256;
    const int lane = get_sub_group_local_id();
    if (q0 >= rows) return;
    short8 q[16];
    float8 result[16];
    #pragma unroll
    for (int d = 0; d < 16; d += 2) {
        ushort tile[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)(qkv + h),
            2*256, rows, 2*PITCH, (int2)(d*16, q0), tile);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            q[d+i] = as_short8(vload8(i, tile));
            result[d+i] = (float8)(0);
        }
    }
    float8 maximum = (float8)(-INFINITY), sum = (float8)(0);
    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < rows; t += 16) {
        float8 score = (float8)(0);
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            uint key[8];
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)qkv,
                2*PITCH, rows, 2*PITCH, (int2)((D+h)/2 + 8*d, t), key);
            score = intel_sub_group_bf16_bf16_matrix_mad_k16(q[d], as_int8(vload8(0, key)), score);
        }
        score = t + lane < rows ? score * 0.0625f : (float8)(-INFINITY);
        // For most tiles no query sets a new running maximum. Then
        // exp(old_max - next_max) is exactly 1 for every row. One
        // uniform vote bypasses eight reductions and the rescaling
        // of all 128 accumulator registers without changing the order
        // of the DPAS operations or the online denominator updates.
        if (sub_group_any(any(score > maximum))) {
            float8 next;
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                next[r] = fmax(maximum[r], sub_group_reduce_max(score[r]));
            const float8 scale = exp(maximum - next);
            maximum = next;
            sum *= scale;
            #pragma unroll
            for (int d = 0; d < 16; ++d) result[d] *= scale;
        }
        const float8 p = exp(score - maximum);
        sum += p;
        const short8 prob = as_short8(intel_convert_bfloat168_as_ushort8(p));
        #pragma unroll
        for (int d = 0; d < 16; d += 2) {
            uint val[16];
            intel_sub_group_2d_block_read_transform_16b_16r16x2c((global void*)qkv,
                2*PITCH, rows, 2*PITCH, (int2)(2*D+h + d*16, t), val);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                result[d+i] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    prob, as_int8(vload8(i, val)), result[d+i]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float inv = 1.0f / sub_group_reduce_add(sum[r]);
        if (q0 + r < rows) {
            #pragma unroll
            for (int d = 0; d < 16; ++d)
                out[(q0+r)*D + h + 16*d + lane] = bf(result[d][r] * inv);
        }
    }
}

// H256 ConvRot import. Local size 16 reads one row per workgroup.
// Local size 256 imports 16 rows per group and packs the result for XMX.
// Row-major I8[N,K] -> BF16 with one F32 scale per output row.
// Each radix-4 digit applies the regular H4 (negative antidiagonal).
// The integer reduction is exact. Scaling at the end can round differently
// from a dense FP32 dequantize-then-multiply reference near cancellation.
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
SG16 kernel void id46_convrot(
    global const char* weight, global const float* scale, global ushort* out, int k
) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int row = get_group_id(1) * get_num_sub_groups() + sg;
    const int base = row * k + get_group_id(0) * 256;
    const float factor = scale[row] * (1.0f / 16.0f);
    global const uchar* src = (global const uchar*)weight + base;
    const char16 bytes = (char16)(as_char8(intel_sub_group_block_read_uc8(src)),
                                  as_char8(intel_sub_group_block_read_uc8(src + 128)));
    // Lane l owns bytes l + 16*j. First transform the two digits in l
    // with pair sums and shuffled differences. No workgroup barriers.
    int a[16], b[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int x = bytes[j];
        int y = sub_group_shuffle_xor(x, 1);
        x = (x + y) + sub_group_shuffle_xor(x - y, 2);
        y = sub_group_shuffle_xor(x, 4);
        a[j] = (x + y) + sub_group_shuffle_xor(x - y, 8);
    }
    // The remaining two radix-4 digits are in j, local to the lane.
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        b[j] = (a[j] + a[j ^ 1]) + (a[j ^ 2] - a[j ^ 3]);
    ushort16 result;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int sum = (b[j] + b[j ^ 4]) + (b[j ^ 8] - b[j ^ 12]);
        result[j] = bf((float)sum * factor);
    }
    if (get_num_sub_groups() == 1) {
        intel_sub_group_block_write_us8(out + base, result.lo);
        intel_sub_group_block_write_us8(out + base + 128, result.hi);
        return;
    }
    // Exchange 16 rows and 16 columns within each 16x256 group.
    // The padding shifts the bank of each row by a dword.
    local ushort tile[16][258];
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        tile[sg][16*j + lane] = result[j];
    barrier(CLK_LOCAL_MEM_FENCE);
    const int col = get_group_id(0)*256 + sg*16;
    const int dst = (row & ~31)*k + col*32 + (row & 16)*16;
    uint8 pairs;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        pairs[j] = as_uint(vload2(j, &tile[lane][16*sg]));
    intel_sub_group_block_write8((global uint*)(out+dst), pairs);
}

// Both projections use a 32-row x
// 64-column tile, four SIMD16 subgroups per workgroup. Each lane owns one
// column. Dot products and the bias addition stay FP32 until the first cast.
#define ID46_PATCH 128

SG16 kernel void id46_embed(
    global const float* latent, global const ushort* proj_w,
    global const ushort* proj_bias, global const ushort* img_roles,
    global const ushort* ref_roles, global ushort* h, int prefix, int pixels
) {
    const int row = get_group_id(1) * 32;
    const int col = get_group_id(0) * 64 + get_sub_group_id() * 16;
    const int j = col + get_sub_group_local_id();
    float8 acc[4] = {0};
    #pragma unroll
    for (int k = 0; k < ID46_PATCH; k += 16) {
        uint w[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)proj_w,
            2*ID46_PATCH, D, 2*ID46_PATCH, (int2)(k/2, col), w);
        const int8 b = as_int8(vload8(0, w));
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint x[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)latent,
                4*ID46_PATCH, pixels, 4*ID46_PATCH, (int2)(k, row + 8*r), x);
            const short8 a = as_short8(intel_convert_bfloat168_as_ushort8(as_float8(vload8(0, x))));
            acc[r] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc[r]);
        }
    }
    const float bias = expand_bf(proj_bias[j]);
    const float image = expand_bf(img_roles[D + j]);
    const float reference = expand_bf(ref_roles[j]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        ushort tile[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float projected = round_bf(acc[r][i] + bias);
            tile[i] = bf(round_bf(projected + image) + reference);
        }
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)h,
            2*D, prefix + pixels, 2*D, (int2)(col, prefix + row + 8*r), tile);
    }
}

inline float id46_row_mean(float partial, local float* sums) {
    const int tid = get_local_id(0);
    const float group_sum = sub_group_reduce_add(partial);
    if ((tid & 15) == 0) sums[tid >> 4] = group_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float total = sub_group_reduce_add(sums[tid]);
        if (tid == 0) sums[0] = total / D;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return sums[0];
}

// One group of 256 per output patch. Center before squaring for LayerNorm.
// The two reductions have separate local arrays to avoid racing readers.
SG16 kernel void id46_final_norm(
    global const ushort* h, global const ushort* scale, global ushort* norm, int prefix
) {
    const int row = get_group_id(0);
    const int tid = get_local_id(0);
    local float means[16], variances[16];
    float x[D/256];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < D/256; ++i) {
        x[i] = expand_bf(h[(prefix + row)*D + tid + i*256]);
        sum += x[i];
    }
    const float mean = id46_row_mean(sum, means);
    float squares = 0.0f;
    #pragma unroll
    for (int i = 0; i < D/256; ++i) {
        x[i] -= mean;
        squares = fma(x[i], x[i], squares);
    }
    const float inv = 1.0f / sqrt(id46_row_mean(squares, variances) + 1e-6f);
    #pragma unroll
    for (int i = 0; i < D/256; ++i) {
        const int j = tid + i*256;
        const float gain = round_bf(1.0f + expand_bf(scale[j]));
        norm[row*D + j] = bf(round_bf(x[i] * inv) * gain);
    }
}

SG16 kernel void id46_velocity(
    global const ushort* norm, global const ushort* proj_w,
    global const ushort* proj_bias, global float* velocity, int pixels
) {
    const int row = get_group_id(1) * 32;
    const int col = get_group_id(0) * 64 + get_sub_group_id() * 16;
    const int j = col + get_sub_group_local_id();
    float8 acc[4] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < D; k += 32) {
        ushort x[64];
        uint w[16];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)norm,
            2*D, pixels, 2*D, (int2)(k, row), x);
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)proj_w,
                2*D, ID46_PATCH, 2*D, (int2)(k/2 + pair*8, col), w + pair*8);
            const int8 b = as_int8(vload8(pair, w));
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const short8 a = as_short8(vload8(pair*4 + r, x));
                acc[r] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc[r]);
            }
        }
    }
    const float bias = expand_bf(proj_bias[j]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (row + r*8 + i < pixels) velocity[(row + r*8 + i)*ID46_PATCH + j] = round_bf(acc[r][i] + bias);
    }
}

#undef ID46_PATCH

// Match the ComfyUI CONST sampler: its model wrapper negates velocity,
// then the Euler derivative is taken with respect to descending sigma.
kernel void id46_euler(global float* latent, global const float* velocity,
                      float sigma, float next_sigma, int count) {
    const int j = get_global_id(0);
    if (j >= count) return;
    const float z = latent[j];
    const float denoised = z + velocity[j] * sigma;
    latent[j] = z + ((z - denoised) / sigma) * (next_sigma - sigma);
}

// Flux.2 autoencoder. NHWC throughout, bounded 16,384-pixel im2col tiles.
// An upsampling convolution reads from the lower resolution source directly.
// Nearest-neighbor expansion happens after the zero-padding boundary test.
kernel void id46_columns(global const ushort* src, global ushort* out,
                         int start, int width, int height, int channels, int mode, int count) {
    int i = get_global_id(0);
    // RGB has 27 entries in a 3x3 patch, padded to a 32-wide DPAS row.
    if (channels == 3) {
        if (i >= count) return;
        int pos = start + i;
        for (int j = 0; j < 32; ++j) {
            int y = pos / width + j/9 - 1, x = pos % width + (j/3)%3 - 1;
            out[i*32+j] = (j < 27 && (uint)y < (uint)height && (uint)x < (uint)width)
                ? src[(y*width+x)*3+j%3] : 0;
        }
        return;
    }
    int vec = channels / 8;
    if (i >= count*9*vec) return;
    int pos = start + i / (9*vec);
    int tap = (i / vec) % 9;
    // Downsampling pads the right and bottom only. Upsampling replicates
    // the source before applying a symmetric 3x3 convolution.
    int down = mode < 0, up = mode > 0;
    int y = ((pos / width) << down) + tap/3 - 1 + down;
    int x = ((pos % width) << down) + tap%3 - 1 + down;
    width <<= down;
    height <<= down;
    ushort8 v = (ushort8)(0);
    if ((uint)y < (uint)height && (uint)x < (uint)width)
        v = vload8(((y >> up) * (width >> up) + (x >> up)) * vec + i%vec, src);
    vstore8(v, i, out);
}

// Reduce per-channel statistics over pixels in 256-row chunks. GroupNorm
// uses all spatial samples (including across convolution tile boundaries).
SG16 kernel void id46_spatial(global const ushort* src, global float2* partial, int channels, int count) {
    int c = get_global_id(0), part = get_group_id(1);
    float2 s = (float2)(0);
    for (int i = 0; i < min(256, count - part*256); ++i) {
        float x = expand_bf(src[(part * 256 + i) * channels + c]);
        s += (float2)(x, x*x);
    }
    partial[part * channels + c] = s;
}

SG16 kernel void id46_statistics(global const float2* partial, global float2* stats,
                                int parts, int channels, int count) {
    int group = get_group_id(0), tid = get_local_id(0);
    int cg = channels / 32;
    float2 s = (float2)(0);
    for (int i = tid; i < parts*cg; i += 256)
        s += partial[(i/cg)*channels + group*cg + i%cg];
    local float2 tmp[16];
    s = (float2)(sub_group_reduce_add(s.x), sub_group_reduce_add(s.y));
    if ((tid & 15) == 0) tmp[tid >> 4] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        s = tmp[tid];
        s = (float2)(sub_group_reduce_add(s.x), sub_group_reduce_add(s.y)) / (float)(count*cg);
        if (!tid) stats[group] = (float2)(s.x, rsqrt(fmax(0.0f, s.y-s.x*s.x) + 1e-6f));
    }
}

kernel void id46_group_norm(global const ushort* src, global ushort* dst, global const float2* stats,
                           global const ushort* gain, global const ushort* bias, int channels, int silu) {
    int i = get_global_id(0), c = i % channels;
    float2 s = stats[c / (channels / 32)];
    float v = round_bf((expand_bf(src[i])-s.x) * s.y * expand_bf(gain[c]) + expand_bf(bias[c]));
    dst[i] = bf(silu ? v/(1.0f+exp(-v)) : v);
}

kernel void id46_bias(global ushort* dst, global const ushort* bias,
                      global const ushort* skip, int channels, int add, int count) {
    int i = get_global_id(0);
    if (i >= count) return;
    float x = round_bf(expand_bf(dst[i]) + expand_bf(bias[i%channels]));
    dst[i] = bf(add ? x + expand_bf(skip[i]) : x);
}

kernel void id46_transpose_v(global const ushort* src, global ushort* dst, int count, int stride) {
    int c = get_global_id(0), row = get_global_id(1);
    dst[c * stride + row] = row < count ? src[row * 512 + c] : 0;
}

// One group per query. One attention head of width 512 on the /8 grid.
SG16 kernel void id46_vae_softmax(global ushort* scores, int count, int stride) {
    global ushort* row = scores + get_group_id(0) * stride;
    int tid = get_local_id(0);
    local float tmp[16], maximum, inv;
    float hi = -INFINITY;
    for (int j = tid; j < count; j += 256) hi = fmax(hi, expand_bf(row[j]));
    hi = sub_group_reduce_max(hi);
    if (!(tid & 15)) tmp[tid/16] = hi;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        hi = sub_group_reduce_max(tmp[tid]);
        if (!tid) maximum = hi;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0;
    for (int j = tid; j < count; j += 256)
        sum += exp((expand_bf(row[j]) - maximum) * 0.04419417382415922f);
    sum = sub_group_reduce_add(sum);
    if (!(tid & 15)) tmp[tid/16] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        sum = sub_group_reduce_add(tmp[tid]);
        if (!tid) inv = 1.0f/sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = tid; j < stride; j += 256)
        row[j] = j < count ? bf(exp((expand_bf(row[j])-maximum)*0.04419417382415922f)*inv) : 0;
}

// Time is 1 - sigma for ComfyUI's flow sampler. Split sin and cos halves.
// The frequency exponent is FP32(-log(10000) / (2304 - 1)).
kernel void id46_time(global const float* sigma, global ushort* out) {
    const int bin = get_global_id(0), step = get_group_id(1);
    const float freq = exp((float)bin * -0x1.0618c6p-8f);
    const float angle = (10000.0f * (1.0f - sigma[step])) * freq;
    out[step*D + bin] = bf(sin(angle));
    out[step*D + D/2 + bin] = bf(cos(angle));
}

// One group per actual text token. The tapped Qwen features are FP32
// outside the DiT and cast to BF16 before the affine RMS normalization.
SG16 kernel void id46_caption_norm(
    global const float* taps, global const ushort* gain, global ushort* out
) {
    const int width = 13 * 4096;
    const int base = get_group_id(0) * width, tid = get_local_id(0);
    local float sums[16];
    float sum = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int i = tid; i < width; i += 256) {
        const float x = round_bf(taps[base+i]);
        sum = fma(x, x, sum);
    }
    const float subtotal = sub_group_reduce_add(sum);
    if ((tid & 15) == 0) sums[tid >> 4] = subtotal;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float total = sub_group_reduce_add(sums[tid]);
        if (tid == 0) sums[0] = 1.0f / sqrt(total / width + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sums[0];
    __attribute__((opencl_unroll_hint(1)))
    for (int i = tid; i < width; i += 256) {
        const float x = round_bf(taps[base+i]);
        out[base+i] = bf(x * inv * expand_bf(gain[i]));
    }
}

// One 16x64 tile per workgroup. Out-of-range rows of the 12-step and
// 29-token batches are masked by 2D reads, then skipped on writeback.
// Mode 1 folds a SiLU after the biased projection. Mode 2 also prepares
// a second SiLU for the final layer, which consumes that distinct input.
// Mode 3 prepares the four scale/gate vectors after the BF16 projection.
SG16 kernel void id46_cond_project(
    global const ushort* x, global const ushort* weight, global const ushort* bias,
    global ushort* out, int rows, int cols, int width, int stride, int mode
) {
    const int m = get_group_id(1)*16;
    const int n = get_group_id(0)*64 + get_sub_group_id()*16;
    const int j = n + get_sub_group_local_id();
    float8 acc[2] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int k = 0; k < width; k += 32) {
        ushort tile[32];
        intel_sub_group_2d_block_read_16b_16r16x2c((global void*)x,
            2*width, rows, 2*width, (int2)(k, m), tile);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint w[8];
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)weight,
                2*width, cols, 2*width, (int2)(k/2 + p*8, n), w);
            const int8 b = as_int8(vload8(0, w));
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                acc[r] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    as_short8(vload8(p*2 + r, tile)), b, acc[r]);
        }
    }
    const float add = expand_bf(bias[j]);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (m+i < rows) {
            const int index = (m+i)*stride + j;
            float y = round_bf(acc[i/8][i%8] + add);
            if (mode == 3) y = ((j/D) & 1) ? tanh(y) : 1.0f + y;
            else if (mode) y = round_bf(y / (1.0f + exp(-y)));
            out[index] = bf(y);
            if (mode == 2) out[rows*stride + index] = bf(y / (1.0f + exp(-y)));
        }
    }
}

// All text tokens use row zero of both role embeddings.
kernel void id46_caption_roles(
    global ushort* caption, global const ushort* image_role, global const ushort* ref_role
) {
    const int i = get_global_id(0), j = i % D;
    const float x = round_bf(expand_bf(caption[i]) + expand_bf(image_role[j]));
    caption[i] = bf(x + expand_bf(ref_role[j]));
}

// Qwen3-VL-8B, one text-only caption. No padding, cache, final norm or LM head.
// In the image module SG16, expand_bf and the subgroup extensions are shared.
#define ENC_WIDTH 4096
#define ENC_KV 1024

// The reference looks up BF16 embedding rows and widens them for the residual.
kernel void id46_enc_init(global const ushort* embedding, global float* residual) {
    const int i = get_global_id(0);
    residual[i] = expand_bf(embedding[i]);
}

// Apply H256 to the FP32 activation instead of expanding an entire weight
// matrix. The regular Hadamard is symmetric. Each low radix-4 digit uses
// pair sums and shuffled differences, each high digit stays in registers.
// One SIMD16 group per 256 consecutive elements. Works in place.
SG16 kernel void id46_enc_rotate(global float* x) {
    global uint* base = (global uint*)x + get_group_id(0) * 256;
    const float16 src = (float16)(as_float8(intel_sub_group_block_read8(base)),
                                  as_float8(intel_sub_group_block_read8(base + 128)));
    float a[16], b[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float u = src[j];
        float v = sub_group_shuffle_xor(u, 1);
        u = (u + v) + sub_group_shuffle_xor(u - v, 2);
        v = sub_group_shuffle_xor(u, 4);
        a[j] = (u + v) + sub_group_shuffle_xor(u - v, 8);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        b[j] = (a[j] + a[j ^ 1]) + (a[j ^ 2] - a[j ^ 3]);
    float16 dst;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        dst[j] = ((b[j] + b[j ^ 4]) + (b[j ^ 8] - b[j ^ 12])) * (1.0f / 16.0f);
    intel_sub_group_block_write8(base, as_uint8(dst.lo));
    intel_sub_group_block_write8(base + 128, as_uint8(dst.hi));
}

// Groups (out_features,ceil(tokens/32),1), local (64,1,1). Four subgroups share one
// output column. Each subgroup reads 64 K elements per iteration and
// accumulates up to eight tokens. All projection arithmetic stays FP32.
SG16 kernel void id46_enc_linear(global const float* x, global const char* weight,
    global const float* scale, global float* out, int k, int add_residual, int tokens) {
    const int col = get_group_id(0), n = get_num_groups(0);
    const int row = get_group_id(1)*32 + get_sub_group_id()*8, lane = get_sub_group_local_id();
    float4 sums[8] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int j = lane * 4; j < k; j += 64) {
        const float4 w = convert_float4(vload4(0, weight + col*k + j));
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (row+t < tokens)
                sums[t] = fma(vload4(0, x + (row+t)*k + j), w, sums[t]);
        }
    }
    const float s = scale[col];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (row+t < tokens) {
            const float2 pair = sums[t].lo + sums[t].hi;
            const float value = sub_group_reduce_add(pair.x + pair.y) * s;
            const int index = (row+t)*n + col;
            if (!lane) out[index] = add_residual ? out[index] + value : value;
        }
    }
}

// One 256-thread group per token.
SG16 kernel void id46_enc_rms(global const float* residual, global const ushort* gain,
                             global float* out) {
    const int offset = get_group_id(0) * ENC_WIDTH, tid = get_local_id(0);
    local float sums[16];
    float sum = 0.0f;
    for (int i = tid; i < ENC_WIDTH; i += 256) {
        const float v = residual[offset+i];
        sum = fma(v, v, sum);
    }
    const float partial = sub_group_reduce_add(sum);
    if (!(tid & 15)) sums[tid >> 4] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float total = sub_group_reduce_add(sums[tid]);
        if (!tid) sums[0] = 1.0f / sqrt(total / ENC_WIDTH + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sums[0];
    for (int i = tid; i < ENC_WIDTH; i += 256)
        out[offset+i] = residual[offset+i] * inv * expand_bf(gain[i]);
}

// Groups (heads,tokens,1), local (16,1,1). Text positions on all axes
// coincide. Apply per-head RMSNorm followed by split-half RoPE.
SG16 kernel void id46_enc_rope(global float* x, global const ushort* gain,
                              global const float2* angles) {
    const int row = get_group_id(1), lane = get_sub_group_local_id();
    const int offset = (row * get_num_groups(0) + get_group_id(0)) * 128;
    float sum = 0.0f;
    for (int i = lane; i < 128; i += 16) {
        const float v = x[offset+i];
        sum = fma(v, v, sum);
    }
    const float inv = 1.0f / sqrt(sub_group_reduce_add(sum) / 128.0f + 1e-6f);
    for (int i = lane; i < 64; i += 16) {
        const float2 cs = angles[row*64 + i];
        const float a = x[offset+i] * inv * expand_bf(gain[i]);
        const float b = x[offset+64+i] * inv * expand_bf(gain[64+i]);
        x[offset+i] = a*cs.x - b*cs.y;
        x[offset+64+i] = a*cs.y + b*cs.x;
    }
}

// Groups (32,tokens,1), local (16,1,1). One subgroup owns a query.
// Causal grouped-query attention, four query heads per KV head.
SG16 kernel void id46_enc_attention(global const float* q, global const float* k,
                                    global const float* v, global float* out, int past) {
    const int head = get_group_id(0), row = get_group_id(1);
    const int lane = get_sub_group_local_id();
    const int index = row * ENC_WIDTH + head * 128 + lane;
    float query[8], result[8] = {0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) query[i] = q[index + i*16];
    float maximum = -INFINITY, denom = 0.0f;
    for (int t = 0; t <= row+past; ++t) {
        const int base = t * ENC_KV + (head / 4) * 128 + lane;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fma(query[i], k[base+i*16], dot);
        const float score = sub_group_reduce_add(dot) * 0.08838834764831845f;
        const float next = fmax(maximum, score);
        const float rescale = exp(maximum - next), p = exp(score - next);
        #pragma unroll
        for (int i = 0; i < 8; ++i) result[i] = fma(p, v[base+i*16], result[i]*rescale);
        denom = denom*rescale + p;
        maximum = next;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[index + i*16] = result[i] / denom;
}

kernel void id46_enc_swiglu(global float* gate, global const float* up) {
    const int i = get_global_id(0);
    const float a = gate[i];
    gate[i] = (a / (1.0f + exp(-a))) * up[i];
}

#undef ENC_WIDTH
#undef ENC_KV

// Magic Prompt uses the same Qwen attention and normalization kernels,
// with a persistent KV buffer and separate, adapter-merged language weights.
kernel void id46_magic_cast(global float* state, global ushort* panel, int mode) {
    const int i = get_global_id(0);
    if (mode == 0) panel[i] = bf(state[i]);
    else if (mode == 1) state[i] = expand_bf(panel[i]);
    else state[i] += expand_bf(panel[i]);
}

kernel void id46_magic_add(global float* state, global const float* deep) {
    const int i = get_global_id(0);
    state[i] += deep[i];
}

// Adapter A is [rank=128,K]. The existing vision projection kernel computes
// B @ W^T and accumulates into the expanded BF16 weight, with a zero bias.
kernel void id46_magic_transpose(global const ushort* src, global ushort* dst, int width) {
    const int i = get_global_id(0);
    dst[(i%width)*128 + i/width] = bf(expand_bf(src[i])*0.25f);
}

// Single-token decode streams each BF16 row exactly once. Layer input
// and residual stay FP32. Every 16-lane subgroup owns one output channel.
SG16 kernel void id46_magic_linear(global const float* x, global const ushort* weight,
                                   global float* out, int width, int residual) {
    int col = get_group_id(0)*4 + get_sub_group_id();
    int lane = get_sub_group_local_id();
    float4 sum = (float4)(0);
    for (int j = lane*4; j < width; j += 64) {
        ushort4 w = vload4(0,weight+col*width+j);
        sum = fma(as_float4(convert_uint4(w)<<16),vload4(0,x+j),sum);
    }
    const float v = sub_group_reduce_add((sum.x + sum.z) + (sum.y + sum.w));
    if (!lane) out[col] = residual ? out[col]+v : v;
}

// Qwen text prefill. Groups (N/32,ceil(tokens/4),1), local (64,1,1).
// Share four input rows across eight columns per subgroup. The dot for
// each individual output uses the same FP32 lanes, FMA order, reduction
// tree and single output scale as id46_enc_linear, including partial tiles.
SG16 kernel void id46_enc_linear_tiled(global const float* x, global const char* weight,
    global const float* scale, global float* out, int k, int add_residual, int tokens) {
    const int col = get_group_id(0)*32 + get_sub_group_id()*8, n = get_num_groups(0)*32;
    const int row = get_group_id(1)*4, lane = get_sub_group_local_id();
    float4 sums[8][4] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int j = lane*4; j < k; j += 64) {
        float4 a[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            a[r] = row+r < tokens ? vload4(0, x + (row+r)*k + j) : (float4)(0);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 b = convert_float4(vload4(0, weight + (col+c)*k + j));
            #pragma unroll
            for (int r = 0; r < 4; ++r) sums[c][r] = fma(a[r], b, sums[c][r]);
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float s = scale[col+c];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 pair = sums[c][r].lo + sums[c][r].hi;
            const float value = sub_group_reduce_add(pair.x + pair.y) * s;
            const int index = (row+r)*n + col+c;
            if (!lane && row+r < tokens) out[index] = add_residual ? out[index] + value : value;
        }
    }
}

// Optional XMX prefill. Groups (N/128,ceil(tokens/32),1), local (64,1,1).
// Each subgroup owns 32 rows x 32 columns. Read unmodified signed INT8
// rows as transposed dwords and widen each code exactly to BF16. Split
// the rotated FP32 activation into a BF16 value and its BF16 remainder.
// The two DPAS streams accumulate independently in FP32 before scaling.
// This retains more precision than a single BF16 pass but changes rounding
// versus id46_enc_linear. No temporary weight or activation panels.
SG16 kernel void id46_enc_linear_xmx(global const float* x, global const char* weight,
    global const float* scale, global float* out, int k, int add_residual, int tokens) {
    const int col = get_group_id(0)*128 + get_sub_group_id()*32, n = get_num_groups(0)*128;
    const int row = get_group_id(1)*32, lane = get_sub_group_local_id();
    float8 major[2][4] = {0}, minor[2][4] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int j = 0; j < k; j += 32) {
        uint codes[2][8];
        #pragma unroll
        for (int c = 0; c < 2; ++c)
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)weight,
                k, n, k, (int2)(j/4, col+16*c), codes[c]);
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            int8 w[2];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const char16 bytes = as_char16(vload4(b,codes[c]));
                const ushort8 first = intel_convert_bfloat168_as_ushort8(convert_float8(bytes.lo));
                const ushort8 second = intel_convert_bfloat168_as_ushort8(convert_float8(bytes.hi));
                w[c] = as_int8((ushort16)(first, second));
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                // Xe2 block reads zero-fill rows outside the final tile.
                uint tile[8];
                intel_sub_group_2d_block_read_32b_8r16x1c((global void*)x,
                    4*k, tokens, 4*k, (int2)(j+16*b, row+8*r), tile);
                const float8 a = as_float8(vload8(0, tile));
                const ushort8 hi = intel_convert_bfloat168_as_ushort8(a);
                const float8 diff = a - as_float8(convert_uint8(hi) << 16);
                const ushort8 lo = intel_convert_bfloat168_as_ushort8(diff);
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    major[c][r] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(hi), w[c], major[c][r]);
                    minor[c][r] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(lo), w[c], minor[c][r]);
                }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int channel = col + 16*c + lane;
        const float s = scale[channel];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float8 values = (major[c][r] + minor[c][r]) * s;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = row + 8*r + i;
                const int index = t*n + channel;
                if (t < tokens) out[index] = add_residual ? out[index] + values[i] : values[i];
            }
        }
    }
}

// The input to SiLU has already been rounded to a raw BF16 word. Generate
// all possible outputs once, on the same device, with the same FP flags.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void id46_gu_table(global ushort* table) {
    const uint bits = get_global_id(0);
    const float gate = expand_bf((ushort)bits);
    table[bits] = bf(gate / (1.0f + exp(-gate)));
}

// Fixed DiT projections. Every subgroup computes 64 rows x 32 channels.
// W is [N/32,K/16,2,8,16,2] in BF16. The last two values are one DPAS
// pair. Reading a contiguous panel replaces four transposing block reads
// per K step. Keep the two 16-term products in their original order.
// The paired variant assigns both sets of accumulators to the same 16
// channels. W1 and W3 reuse A and the rounded product is the only store.
// Each entry point specializes this helper at compile time.
static inline __attribute__((always_inline)) void id46_project(
    global const ushort* restrict input, global const ushort* restrict weight,
    global const ushort* up, global ushort* restrict output, int rows, int cols, int k,
    global const ushort* silu, int paired, int tall
) {
    // Paired groups read two independent matrices. Narrower panels
    // keep the total weight footprint small enough for adjacent rows.
    const int groups = get_num_groups(0), height = get_num_groups(1);
    const int index = get_group_id(1)*groups + get_group_id(0);
    const int span = paired ? 4 : 8;
    const int panel = index / (span*height);
    const int within = index - panel*span*height;
    const int width = min(span, groups - panel*span);
    const int y = within / width, x = panel*span + within - y*width;
    const int sg = get_sub_group_id();
    const int across = tall ? 8 : 16;
    const int col = (x*across + sg%across)*(paired ? 16 : 32);
    const int row = y*(tall ? 256 : 128) + (sg/across)*64;
    if (row >= rows) return;
    float8 lo[8] = {0}, hi[8] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < k; t += 32) {
        if (sg%across == 0 && t+64 < k) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)input, 2*k, rows, 2*k, (int2)(t+64,row));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)input, 2*k, rows, 2*k, (int2)(t+64,row+32));
        }
        if (tall && sg < 8 && t+64 < k) {
            // A 32-channel panel is k rows of 64 bytes. One subgroup
            // prefetches both K16 halves for four 64-row consumers.
            global const ushort* panel_w = weight + col*k;
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)panel_w,64,k,64,(int2)(0,t+64));
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)panel_w,64,k,64,(int2)(0,t+80));
        }
        ushort a[2][64];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)input, 2*k, rows, 2*k, (int2)(t,row+32*j), a[j]);
        // Packed 32-channel tiles store the upper half 256 BF16 words
        // after the lower half. In paired mode select that half for both W.
        const int offset = (col & ~31)*k + t*32 + (col & 16)*16;
        global const uint* base = (global const uint*)(weight + offset);
        global const uint* other = paired ? (global const uint*)(up + offset) : base + 128;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int8 w0 = as_int8(intel_sub_group_block_read8(base + i*256));
            const int8 w1 = as_int8(intel_sub_group_block_read8(other + i*256));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const short8 v = as_short8(vload8(i*4+j%4, a[j/4]));
                lo[j] = intel_sub_group_bf16_bf16_matrix_mad_k16(v, w0, lo[j]);
                hi[j] = intel_sub_group_bf16_bf16_matrix_mad_k16(v, w1, hi[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        ushort c[8], d[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (paired) {
                // Preserve both projection roundings and the SiLU rounding.
                const ushort v = bf(lo[j][r]);
                c[r] = bf(expand_bf(silu[v]) * round_bf(hi[j][r]));
            } else {
                c[r] = bf(lo[j][r]);
                d[r] = bf(hi[j][r]);
            }
        }
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)output, 2*cols, rows, 2*cols, (int2)(col,row+8*j), c);
        if (!paired)
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)output, 2*cols, rows, 2*cols, (int2)(col+16,row+8*j), d);
    }
}

SG16 kernel void id46_packed_gemm(
    global const ushort* restrict input, global const ushort* restrict weight,
    global ushort* restrict output, int rows, int cols, int k
) {
    id46_project(input, weight, 0, output, rows, cols, k, 0, 0, 0);
}

// A 256 x 256 workgroup tile for attention output and FFN down on long inputs.
SG16 kernel void id46_packed_tall(
    global const ushort* restrict input, global const ushort* restrict weight,
    global ushort* restrict output, int rows, int cols, int k
) {
    id46_project(input, weight, 0, output, rows, cols, k, 0, 0, 1);
}

SG16 kernel void id46_packed_swiglu(
    global const ushort* restrict input, global const ushort* restrict gate,
    global const ushort* restrict up, global ushort* restrict output, int rows, int cols, int k,
    global const ushort* restrict silu
) {
    id46_project(input, gate, up, output, rows, cols, k, silu, 1, 0);
}

// Local size 256, one workgroup per (128 queries, head). Each of the
// 16 subgroups loads 16 channels from 16 K and V rows. Keep all subgroups
// active for the barrier, including those outside the partial query tile.
// Keep the full attention grid in both modes. Speed uses the Xe2 text
// kernel's base-2 exponential on centered logits. Quality retains exp().
static inline void id46_attention_tiles(
    global const ushort* qkv, global ushort* out, int rows, int fast,
    local uint (*keys)[16][128], local uint (*values)[16][128]
) {
    const int q0 = (get_group_id(0) * (get_local_size(0)/16) + get_sub_group_id()) * 8;
    const int h = get_group_id(1) * 256;
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    short8 q[16];
    float8 result[16];
    #pragma unroll
    for (int d = 0; d < 16; d += 2) {
        ushort tile[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)(qkv + h),
            2*256, rows, 2*PITCH, (int2)(d*16, min(q0, rows-1)), tile);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            q[d+i] = as_short8(vload8(i, tile));
            result[d+i] = (float8)(0);
        }
    }
    float8 maximum = (float8)(-INFINITY), sum = (float8)(0);
    {
        const int t = 0;
        uint key[8], val[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)qkv,
            2*PITCH, rows, 2*PITCH, (int2)((D+h)/2 + 8*sg, t), key);
        intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)qkv,
            2*PITCH, rows, 2*PITCH, (int2)(2*D+h + 16*sg, t), val);
        intel_sub_group_block_write8(keys[0][sg], vload8(0, key));
        intel_sub_group_block_write8(values[0][sg], vload8(0, val));
    }
    __attribute__((opencl_unroll_hint(1)))
    for (int t = 0; t < rows; t += 16) {
        const int bank = (t / 16) & 1;
        // Issue the next K/V reads before the SLM fence so they can
        // overlap the barrier. The last iteration discards this load.
        const int ahead = min(t + 16, rows - 1);
        uint key[8], val[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)qkv,
            2*PITCH, rows, 2*PITCH, (int2)((D+h)/2 + 8*sg, ahead), key);
        intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)qkv,
            2*PITCH, rows, 2*PITCH, (int2)(2*D+h + 16*sg, ahead), val);
        // Wait for this bank to be ready and all readers of the other
        // bank to finish before writing the next K/V tile there.
        barrier(CLK_LOCAL_MEM_FENCE);
        intel_sub_group_block_write8(keys[bank ^ 1][sg], vload8(0, key));
        intel_sub_group_block_write8(values[bank ^ 1][sg], vload8(0, val));
        // Subgroups 0 to 7 prefetch K, 8 to 15 prefetch V. Each
        // subgroup requests 16 rows of 32 contiguous BF16 values.
        const int px = D + h + (sg & 7)*32 + (sg >= 8 ? D : 0);
        const int py = min(t + 32, rows - 1);
        intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void*)qkv,
            2*PITCH, rows, 2*PITCH, (int2)(px, py));
        float8 score = (float8)(0);
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int8 k = as_int8(intel_sub_group_block_read8(keys[bank][d]));
            score = intel_sub_group_bf16_bf16_matrix_mad_k16(q[d], k, score);
        }
        score *= 0.0625f;
        if (t + 16 > rows)
            score = select(score, (float8)(-INFINITY), (int8)(-(t + lane >= rows)));
        // For most tiles no query sets a new running maximum. Then
        // exp(old_max - next_max) is exactly 1 for every row. One
        // uniform vote bypasses eight reductions and the rescaling
        // of all 128 accumulator registers without changing the order
        // of the DPAS operations or the online denominator updates.
        if (sub_group_ballot(any(score > maximum) != 0).x != 0u) {
            float8 next;
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                next[r] = fmax(maximum[r], sub_group_reduce_max(score[r]));
            const float8 scale = fast ? native_exp2((maximum - next)*1.4426950408889634f) : exp(maximum - next);
            maximum = next;
            sum *= scale;
            #pragma unroll
            for (int d = 0; d < 16; ++d) result[d] *= scale;
        }
        const float8 p = fast ? native_exp2((score - maximum)*1.4426950408889634f) : exp(score - maximum);
        sum += p;
        const short8 prob = as_short8(intel_convert_bfloat168_as_ushort8(p));
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const int8 v = as_int8(intel_sub_group_block_read8(values[bank][d]));
            result[d] = intel_sub_group_bf16_bf16_matrix_mad_k16(prob, v, result[d]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float inv = 1.0f / sub_group_reduce_add(sum[r]);
        if (q0 + r < rows) {
            #pragma unroll
            for (int d = 0; d < 16; ++d)
                out[(q0+r)*D + h + 16*d + lane] = bf(result[d][r] * inv);
        }
    }
}

__attribute__((reqd_work_group_size(256,1,1)))
SG16 kernel void id46_attention_slm(
    global const ushort* qkv, global ushort* out, int rows
) {
    // Each subgroup writes a contiguous 16x8 dword panel in DPAS lane order.
    local uint keys[2][16][128] __attribute__((aligned(64)));
    local uint values[2][16][128] __attribute__((aligned(64)));
    id46_attention_tiles(qkv, out, rows, 0, keys, values);
}

__attribute__((reqd_work_group_size(256,1,1)))
SG16 kernel void id46_attention_speed(
    global const ushort* qkv, global ushort* out, int rows
) {
    // Each subgroup writes a contiguous 16x8 dword panel in DPAS lane order.
    local uint keys[2][16][128] __attribute__((aligned(64)));
    local uint values[2][16][128] __attribute__((aligned(64)));
    id46_attention_tiles(qkv, out, rows, 1, keys, values);
}

// View each 4608-channel row as 18 rows of 256 BF16 elements. Subgroup
// lanes retain the same strided reduction order used by id46_norm.
static inline void id46_read_norm(global const ushort* src, int sg, private ushort* tile) {
    intel_sub_group_2d_block_read_16b_16r16x1c((global void*)src,
        512, 18, 512, (int2)(sg*16,0), tile);
    intel_sub_group_2d_block_read_16b_2r16x1c((global void*)src,
        512, 18, 512, (int2)(sg*16,16), tile+16);
}

static inline void id46_write_norm(global ushort* out, int sg, private ushort* tile) {
    intel_sub_group_2d_block_write_16b_8r16x1c((global void*)out,
        512, 18, 512, (int2)(sg*16,0), tile);
    intel_sub_group_2d_block_write_16b_8r16x1c((global void*)out,
        512, 18, 512, (int2)(sg*16,8), tile+8);
    intel_sub_group_2d_block_write_16b_2r16x1c((global void*)out,
        512, 18, 512, (int2)(sg*16,16), tile+16);
}

// Fuse a post-norm, gated residual update and the following pre-norm.
// A gate row is immediately followed by the next scale, even across blocks.
// The standalone final FFN has no successor and stays on id46_norm.
// As in qwen3_add_rmsnorm_1pw_bf16, cache the rounded residual in registers
// and let each subgroup reduce the same 16 partials after a single barrier.
// Preserve the original strided FMA order and separate BF16 roundings.
static inline void id46_residual_norm(
    global const ushort* src, global const ushort* post_gain, global const ushort* gate,
    global const ushort* residual, global ushort* out, global const ushort* pre_gain,
    private ushort* o, local float (*sums)[16], int prepared, int quant
) {
    const int row = get_group_id(0), tid = get_local_id(0);
    const int lane = tid & 15, sg = tid >> 4;
    float sum = 0.0f;
    float values[D/256];
    if (!quant || sg < 16) {
        ushort src_tile[18];
        id46_read_norm(src + row*D, sg, src_tile);
        #pragma unroll
        for (int r = 0; r < D/256; ++r) {
            const float v = expand_bf(src_tile[r]);
            values[r] = v;
            sum = fma(v, v, sum);
        }
        sum = sub_group_reduce_add(sum);
        if (!lane) sums[0][sg] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!quant || sg < 16) {
        const float inv = 1.0f / sqrt(sub_group_reduce_add(sums[0][lane]) / D + 1e-5f);

        sum = 0.0f;
        ushort residual_tile[18];
        id46_read_norm(residual + row*D, sg, residual_tile);
        ushort gate_tile[18];
        id46_read_norm(gate, sg, gate_tile);
        ushort post_gain_tile[18];
        id46_read_norm(post_gain, sg, post_gain_tile);
        #pragma unroll
        for (int r = 0; r < D/256; ++r) {
            const float a = round_bf(values[r] * inv * expand_bf(post_gain_tile[r]));
            float g = expand_bf(gate_tile[r]);
            if (!prepared) g = round_bf(tanh(g));
            const ushort h = bf(expand_bf(residual_tile[r]) + round_bf(g * a));
            o[r] = h;
            const float v = expand_bf(h);
            values[r] = v;
            sum = fma(v, v, sum);
        }
        id46_write_norm(out + row*D, sg, o);
        sum = sub_group_reduce_add(sum);
        if (!lane) sums[1][sg] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!quant || sg < 16) {
        const float inv_next = 1.0f / sqrt(sub_group_reduce_add(sums[1][lane]) / D + 1e-5f);
        ushort scale_tile[18];
        id46_read_norm(gate+D, sg, scale_tile);
        ushort pre_gain_tile[18];
        id46_read_norm(pre_gain, sg, pre_gain_tile);

        #pragma unroll
        for (int r = 0; r < D/256; ++r) {
            const float a = round_bf(values[r] * inv_next * expand_bf(pre_gain_tile[r]));
            float s = expand_bf(scale_tile[r]);
            if (!prepared) s = round_bf(1.0f + s);
            o[r] = bf(s * a);
        }
    }
}

__attribute__((reqd_work_group_size(256,1,1)))
SG16 kernel void id46_norm_bridge(
    global const ushort* src, global const ushort* post_gain, global const ushort* gate,
    global const ushort* residual, global ushort* out, global const ushort* pre_gain,
    global ushort* next, int prepared
) {
    local float sums[2][16];
    ushort o[18];
    id46_residual_norm(src,post_gain,gate,residual,out,pre_gain,o,sums,prepared,0);
    id46_write_norm(next + get_group_id(0)*D, get_sub_group_id(), o);
}

// Like qwen4_bf16_gemm_xmx_v2, visit all rows of a panel before advancing
// across N. Each 256-channel INT8 panel spans 1 MiB (K=4096) or 3 MiB
// (K=12288). Groups (8*ceil(tokens/4),N/256,1), local (64,1,1).
// Preserve the tiled FP32 FMA and reduction order, including for tails.
SG16 kernel void id46_enc_linear_panel(global const float* x, global const char* weight,
    global const float* scale, global float* out, int k, int add_residual, int tokens) {
    const int col = get_group_id(1)*256 + (get_group_id(0)&7)*32 + get_sub_group_id()*8;
    const int row = (get_group_id(0)>>3)*4, n = get_num_groups(1)*256;
    const int lane = get_sub_group_local_id();
    float4 sums[8][4] = {0};
    __attribute__((opencl_unroll_hint(1)))
    for (int j = 0; j < k; j += 64) {
        float4 a[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            // Duplicate the final input row for unused slots. Only live
            // rows reach the store below, so K needs no divergent branches.
            const int off = min(row+r, tokens-1)*k + j;
            a[r] = vload4(lane, x + off);
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 b = convert_float4(vload4(lane, weight + (col+c)*k + j));
            #pragma unroll
            for (int r = 0; r < 4; ++r) sums[c][r] = fma(a[r], b, sums[c][r]);
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float s = scale[col+c];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 pair = sums[c][r].lo + sums[c][r].hi;
            const float value = sub_group_reduce_add(pair.x + pair.y) * s;
            const int index = (row+r)*n + col+c;
            if (!lane && row+r < tokens) out[index] = add_residual ? out[index] + value : value;
        }
    }
}

// FWHT-256, with the normalization folded into the row scale.
inline float id46_h256_tile(ushort16 bits, float* a) {
    float b[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float x = expand_bf(bits[j]), y = sub_group_shuffle_xor(x, 1);
        x = (x + y) + sub_group_shuffle_xor(x - y, 2);
        y = sub_group_shuffle_xor(x, 4);
        a[j] = (x + y) + sub_group_shuffle_xor(x - y, 8);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        b[j] = (a[j] + a[j ^ 1]) + (a[j ^ 2] - a[j ^ 3]);
    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        a[j] = (b[j] + b[j ^ 4]) + (b[j ^ 8] - b[j ^ 12]);
        m = fmax(m, fabs(a[j]));
    }
    return sub_group_reduce_max(m);
}

inline float id46_h256(global const ushort* src, int base, float* a) {
    const ushort16 bits = (ushort16)(intel_sub_group_block_read_us8(src + base),
                                     intel_sub_group_block_read_us8(src + base + 128));
    return id46_h256_tile(bits, a);
}

inline void id46_store_codes(global uchar* dst, int base, float* a, float inv) {
    char16 codes;
    #pragma unroll
    for (int j = 0; j < 16; ++j) codes[j] = convert_char_sat_rte(inv * a[j]);
    intel_sub_group_block_write_uc8(dst + base, as_uchar8(codes.lo));
    intel_sub_group_block_write_uc8(dst + base + 128, as_uchar8(codes.hi));
}

inline void id46_quantize_hidden(ushort16 bits, global uchar* dst, global float* scales,
                                 local float* maxima) {
    const int row = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int base = row*D + sg*256;
    float a[16];
    float m = id46_h256_tile(bits, a);
    if (!lane) maxima[sg] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    m = sub_group_reduce_max(fmax(maxima[lane], maxima[min(17, lane+16)]));
    if (get_local_id(0) == 0) scales[row] = m / (127.0f * 16.0f);
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    id46_store_codes(dst, base, a, inv);
}

// Optional W8A8 attention projection. Apply the checkpoint's symmetric
// H256 basis to the activations instead of undoing it on the weights.
// Each of the 18 SG16s owns 256 columns. All 4,608 columns share one
// activation scale. Fold the Hadamard normalization into the output scale.
__attribute__((reqd_work_group_size(288,1,1)))
SG16 kernel void id46_qkv_quant(
    global const ushort* src, global uchar* dst, global float* scales
) {
    const int row = get_group_id(0), sg = get_sub_group_id();
    const int base = row*D + sg*256;
    local float maxima[18];
    const ushort16 bits = (ushort16)(intel_sub_group_block_read_us8(src + base),
                                     intel_sub_group_block_read_us8(src + base + 128));
    id46_quantize_hidden(bits, dst, scales, maxima);
}

// Sixteen subgroups keep the RMS reduction order. All eighteen then
// read one H256 panel each, avoiding a BF16 store and reload per element.
// The gate and following scale have already been prepared by generate.
__attribute__((reqd_work_group_size(288,1,1)))
SG16 kernel void id46_norm_quant(
    global const ushort* src, global const ushort* post_gain, global const ushort* gate,
    global const ushort* residual, global ushort* out, global const ushort* pre_gain,
    global uchar* dst, global float* scales
) {
    local uint tile[D/2] __attribute__((aligned(64)));
    local float sums[2][16], maxima[18];
    const int tid = get_local_id(0), sg = get_sub_group_id();
    ushort o[18];
    id46_residual_norm(src,post_gain,gate,residual,out,pre_gain,o,sums,1,1);
    if (sg < 16) {
        #pragma unroll
        for (int j = 0; j < 9; ++j)
            tile[j*256+tid] = as_uint((ushort2)(o[2*j],o[2*j+1]));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int off = (sg/2)*256;
    const uint16 packed = (uint16)(intel_sub_group_block_read8(tile+off),
                                   intel_sub_group_block_read8(tile+off+128));
    id46_quantize_hidden(convert_ushort16(packed >> ((sg&1)*16)), dst, scales, maxima);
}

// The FFN down projection has 48 groups of 256 columns. Each
// subgroup rotates two groups and shares a single scale for the row.
__attribute__((reqd_work_group_size(384,1,1)))
SG16 kernel void id46_down_quant(
    global const ushort* src, global uchar* dst, global float* scales
) {
    const int row = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int base = row*12288 + sg*512;
    float a[16], b[16];
    float m = id46_h256(src, base, a);
    m = fmax(m, id46_h256(src, base + 256, b));
    local float maxima[24];
    if (!lane) maxima[sg] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    m = sub_group_reduce_max(fmax(maxima[lane], maxima[min(23, lane+16)]));
    if (get_local_id(0) == 0) scales[row] = m / (127.0f * 16.0f);
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    id46_store_codes(dst, base, a, inv);
    id46_store_codes(dst, base+256, b, inv);
}

// Transpose groups of four signed bytes into Qwen4 VNNI order.
// Global grid (K/4, N, 1), with 16 output channels per packed tile.
kernel void id46_qkv_pack(global const uint* weight, global uint* dest, int k) {
    const int c = get_global_id(0), row = get_global_id(1);
    dest[((row/16)*(k/4) + c)*16 + row%16] = weight[row*(k/4) + c];
}

typedef ushort id46_ushort64 __attribute__((ext_vector_type(64)));
id46_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);

// Derived from qwen4_i8_row_w8a8_prefill. One workgroup handles a
// 128x128 output tile. Two separate VNNI panels share the 64x16 tile
// coordinates per subgroup and each K64 activation payload.
// Groups (N/128, ceil(M/128), 1), local (256, 1, 1). K % 64 == 0.
__attribute__((reqd_work_group_size(256,1,1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void id46_gu_w8(
    global const char*   restrict activation_codes,   // [M,K] H256 INT8
    global const float*  restrict activation_scales,  // [M]
    global const uint*   restrict packed_w1,          // [N/16,K/32,128]
    global const float*  restrict scales_w1,          // [N]
    global const uint*   restrict packed_w3,          // [N/16,K/32,128]
    global const float*  restrict scales_w3,          // [N]
    global ushort*       restrict output,             // [M,N] BF16
    const int M, const int N, const int K,
    global const ushort* restrict silu
) {
    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    const int lin_wg = (int)get_group_id(1) * gx_tot + (int)get_group_id(0);
    const int panel_n = 8;
    const int wg_per_panel = panel_n * gy_tot;
    const int panel_id = lin_wg / wg_per_panel;
    const int rem      = lin_wg - panel_id * wg_per_panel;
    const int first_nx = panel_id * panel_n;
    const int pn_w     = min(panel_n, gx_tot - first_nx);
    const int wg_y     = rem / pn_w;
    const int wg_x     = first_nx + (rem - wg_y * pn_w);

    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int rm0 = wg_y * 128 + (sg >> 3) * 64;
    const int nb = wg_x * 8 + (sg & 7);
    if (rm0 >= M || nb*16 >= N) return;
    const int kb_tot = K >> 5;
    const long offset = (long)nb * kb_tot * 128;
    global const uint* wt0 = packed_w1 + offset;
    global const uint* wt1 = packed_w3 + offset;

    // Prime the first two K64 steps.
    if ((sg & 7) == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)activation_codes, K, M, K, (int2)(0, rm0));
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)activation_codes, K, M, K, (int2)(0, rm0 + 32));
        if (2 < kb_tot) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)activation_codes, K, M, K, (int2)(32, rm0));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)activation_codes, K, M, K, (int2)(32, rm0 + 32));
        }
    }
    if ((sg >> 3) == 0) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, 0));
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, 0));
        if (2 < kb_tot) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, 16));
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, 16));
        }
    }

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);   // gate, rows  0..31
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);   // gate, rows 32..63
    int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);   // up, rows  0..31
    int8 d4 = (int8)(0), d5 = (int8)(0), d6 = (int8)(0), d7 = (int8)(0);   // up, rows 32..63

    #define W8_LDB(WT, KB) as_int8(intel_sub_group_block_read8((WT) + (long)(KB) * 128))
    // 32 rows x k64: elements 0..31 are the k32 step KB, elements 32..63 the step KB + 1 (one row per element).
    #define W8_LDX(KB, ROW) \
        __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)activation_codes, K - 1, M - 1, K - 1, (int2)((KB) * 16, (ROW)))
    #define W8_MM(XB, RB, B0, B1, C, D) { \
        const short8 _a = as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, \
                                    8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7)); \
        C = intel_sub_group_i8_i8_matrix_mad_k32(_a, B0, C); \
        D = intel_sub_group_i8_i8_matrix_mad_k32(_a, B1, D); }
    // One k32 step of one 32-row chunk: 8-row blocks RB0..RB0+3 of XB (RB0 = 0: step KB, RB0 = 4: step KB + 1).
    #define W8_GRP(XB, RB0, B0, B1, A0, A1, A2, A3, E0, E1, E2, E3) \
        W8_MM(XB, (RB0) + 0, B0, B1, A0, E0); W8_MM(XB, (RB0) + 1, B0, B1, A1, E1); \
        W8_MM(XB, (RB0) + 2, B0, B1, A2, E2); W8_MM(XB, (RB0) + 3, B0, B1, A3, E3);

    int8 ba0 = W8_LDB(wt0, 0), ba1 = W8_LDB(wt1, 0);
    for (int kb = 0; kb < kb_tot; kb += 2) {
        if (kb + 4 < kb_tot) {
            if ((sg & 7) == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)activation_codes, K, M, K, (int2)((kb + 4) * 16, rm0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)activation_codes, K, M, K, (int2)((kb + 4) * 16, rm0 + 32));
            }
            if ((sg >> 3) == 0) {
                // A column block's W is [K/32 x 512 B] contiguous: view it as 64-byte rows, 8 rows per k32 block.
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, (kb + 4) * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, (kb + 4) * 8));
            }
        }
        const id46_ushort64 x0 = W8_LDX(kb, rm0);
        const id46_ushort64 x1 = W8_LDX(kb, rm0 + 32);
        // Start x0 DPAS immediately while x1 finishes arriving; hide bb0/bb1 loads behind x1 DPAS.
        W8_GRP(x0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);
        const int8 bb0 = W8_LDB(wt0, kb + 1), bb1 = W8_LDB(wt1, kb + 1);
        W8_GRP(x1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);
        const int kn = min(kb + 2, kb_tot - 2);   // stay inside this column block's W on the last step
        ba0 = W8_LDB(wt0, kn); ba1 = W8_LDB(wt1, kn);
        W8_GRP(x0, 4, bb0, bb1, c0, c1, c2, c3, d0, d1, d2, d3);
        W8_GRP(x1, 4, bb0, bb1, c4, c5, c6, c7, d4, d5, d6, d7);
    }
    #undef W8_GRP
    #undef W8_MM
    #undef W8_LDX
    #undef W8_LDB

    // Match two W8A8 projections followed by the BF16 id46_swiglu.
    // 2D stores clip the bottom tile. Clamp only scale reads for dead rows.
    const int col = nb*16;
    const float s1 = scales_w1[col + lane], s3 = scales_w3[col + lane];
    // Four loads cover all 64 row scales. Broadcast each scale from
    // its source lane within this subgroup. Dead rows use the last scale.
    float stripe[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        stripe[i] = activation_scales[min(rm0 + i*16 + lane, M-1)];
    #define GU_STORE(C,D,OFF) { \
        float8 sx; \
        _Pragma("unroll") \
        for (int r = 0; r < 8; ++r) \
            sx[r] = sub_group_broadcast(stripe[(OFF)/16], ((OFF)+r)&15); \
        const ushort8 gate = intel_convert_bfloat168_as_ushort8(convert_float8(C) * sx * s1); \
        const ushort8 up = intel_convert_bfloat168_as_ushort8(convert_float8(D) * sx * s3); \
        float8 product; \
        _Pragma("unroll") \
        for (int r = 0; r < 8; ++r) \
            product[r] = expand_bf(silu[gate[r]]) * expand_bf(up[r]); \
        ushort tile[8]; \
        vstore8(intel_convert_bfloat168_as_ushort8(product), 0, tile); \
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)output, 2*N, M, 2*N, \
                                                    (int2)(col, rm0 + (OFF)), tile); \
    }
    GU_STORE(c0,d0, 0); GU_STORE(c1,d1, 8); GU_STORE(c2,d2,16); GU_STORE(c3,d3,24);
    GU_STORE(c4,d4,32); GU_STORE(c5,d5,40); GU_STORE(c6,d6,48); GU_STORE(c7,d7,56);
    #undef GU_STORE
}
