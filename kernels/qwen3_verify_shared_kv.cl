// SPDX-License-Identifier: Apache-2.0
#pragma OPENCL FP_CONTRACT OFF

inline ushort f32_to_bf16(float x) {
    uint u = as_uint(x);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

// Qwen3.5 FullAttn Verify, BF16 KV, 16 Q heads, 4 KV heads, D=256.
// Keep two adjacent queries per subgroup and reuse the loaded KV in registers.
// Use the original per-row split, FP32 online softmax, and stage-2 ABI.

#define Q3V_HEADS_Q 16
#define Q3V_HEADS_KV 4
#define Q3V_HEAD_DIM 256
#define Q3V_GQA 4
#define Q3V_PREFETCH_DEPTH 8

typedef struct {
    int begin;
    int end;
} Q3VerifySplit;

typedef struct {
    float8 q0;
    float8 q1;
    float8 v0;
    float8 v1;
    float maximum;
    float sum;
} Q3VerifyQuery;

inline Q3VerifySplit q3v_split_for_position(int pos, int split, int max_splits) {
    const int splits = min(max_splits, pos < 128 ? 1 : pos < 2048 ? 8 :
                           pos < 8192 ? 16 : pos < 32768 ? 32 :
                           pos < 65536 ? 64 : 128);
    if (split >= splits) return (Q3VerifySplit){0, 0};
    const int end = pos + 1;
    const int chunk = (end + splits - 1) / splits;
    const int begin = min(split * chunk, end);
    return (Q3VerifySplit){begin, min(begin + chunk, end)};
}

inline float8 q3v_unpack_bf16(uint4 p) {
    return (float8)(
        as_float((p.x & 0xFFFFu) << 16), as_float(p.x & 0xFFFF0000u),
        as_float((p.y & 0xFFFFu) << 16), as_float(p.y & 0xFFFF0000u),
        as_float((p.z & 0xFFFFu) << 16), as_float(p.z & 0xFFFF0000u),
        as_float((p.w & 0xFFFFu) << 16), as_float(p.w & 0xFFFF0000u));
}

inline Q3VerifyQuery q3v_query_init(global const uint4* input, int lane, float scale, bool valid) {
    Q3VerifyQuery q;
    q.q0 = valid ? q3v_unpack_bf16(input[lane]) * scale : (float8)(0);
    q.q1 = valid ? q3v_unpack_bf16(input[lane + 16]) * scale : (float8)(0);
    q.v0 = (float8)(0);
    q.v1 = (float8)(0);
    q.maximum = -1e30f;
    q.sum = 0.0f;
    return q;
}

inline float q3v_dot8(float a, float8 q, float8 k) {
    a = fma(q.s0, k.s0, a);
    a = fma(q.s1, k.s1, a);
    a = fma(q.s2, k.s2, a);
    a = fma(q.s3, k.s3, a);
    a = fma(q.s4, k.s4, a);
    a = fma(q.s5, k.s5, a);
    a = fma(q.s6, k.s6, a);
    return fma(q.s7, k.s7, a);
}

inline void q3v_query_step(private Q3VerifyQuery* q, float8 k0, float8 k1, float8 v0, float8 v1) {
    const float score = sub_group_reduce_add(q3v_dot8(q3v_dot8(0.0f, q->q0, k0), q->q1, k1));
    const float maximum = fmax(q->maximum, score);
    const float log2e = 1.4426950408889634f;
    const float alpha = native_exp2((q->maximum - maximum) * log2e);
    const float beta = native_exp2((score - maximum) * log2e);
    q->v0 = fma(q->v0, (float8)(alpha), v0 * beta);
    q->v1 = fma(q->v1, (float8)(alpha), v1 * beta);
    q->sum = fma(q->sum, alpha, beta);
    q->maximum = maximum;
}

inline void q3v_store_query(Q3VerifyQuery q, int row, int hq, int lane, int sp, int splits,
                        global float* mid, global float* stats, global ushort* out) {
    const int head = row * Q3V_HEADS_Q + hq;
    if (splits == 1) {
        const float inv = q.sum > 0.0f ? 1.0f / q.sum : 0.0f;
        const float8 a = q.v0 * inv, b = q.v1 * inv;
        global ushort* dest = out + head * Q3V_HEAD_DIM + lane * 8;
        vstore8((ushort8)(f32_to_bf16(a.s0), f32_to_bf16(a.s1), f32_to_bf16(a.s2), f32_to_bf16(a.s3),
                          f32_to_bf16(a.s4), f32_to_bf16(a.s5), f32_to_bf16(a.s6), f32_to_bf16(a.s7)), 0, dest);
        vstore8((ushort8)(f32_to_bf16(b.s0), f32_to_bf16(b.s1), f32_to_bf16(b.s2), f32_to_bf16(b.s3),
                          f32_to_bf16(b.s4), f32_to_bf16(b.s5), f32_to_bf16(b.s6), f32_to_bf16(b.s7)), 0, dest + 128);
    } else {
        const int partition = head * splits + sp;
        if (q.sum > 0.0f) {
            global float* dest = mid + partition * Q3V_HEAD_DIM + lane * 8;
            vstore8(q.v0, 0, dest);
            vstore8(q.v1, 0, dest + 128);
        }
        if (lane == 0) {
            stats[2 * partition] = q.maximum;
            stats[2 * partition + 1] = q.sum;
        }
    }
}

#define Q3V_LOAD_KV(R, T) do { \
    const long off = ((long)(T) * Q3V_HEADS_KV + hkv) * (Q3V_HEAD_DIM / 8) + lane; \
    key0[R] = keys[off];     key1[R] = keys[off + 16]; \
    val0[R] = values[off];   val1[R] = values[off + 16]; \
} while (0)

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void q3_attn_verify_shared_kv(
    global const uint4* restrict query,
    global const uint4* restrict keys,
    global const uint4* restrict values,
    global const int* restrict positions,
    global float* restrict mid,
    global float* restrict stats,
    global ushort* restrict out,
    int rows,
    int splits,
    float scale
) {
    const int sp = get_group_id(0);
    const int hkv = get_group_id(1);
    const int first = 2 * get_group_id(2);
    const bool paired = first + 1 < rows;
    const int lane = get_sub_group_local_id();
    const int hq = hkv * Q3V_GQA + get_sub_group_id();
    const Q3VerifySplit a = q3v_split_for_position(positions[first], sp, splits);
    const Q3VerifySplit b = paired ? q3v_split_for_position(positions[first + 1], sp, splits) : (Q3VerifySplit){0, 0};
    const bool use_a = a.begin < a.end;
    const bool use_b = b.begin < b.end;
    Q3VerifyQuery qa = q3v_query_init(query + (first * Q3V_HEADS_Q + hq) * (Q3V_HEAD_DIM / 8), lane, scale, use_a);
    const int second = paired ? first + 1 : first;
    Q3VerifyQuery qb = q3v_query_init(query + (second * Q3V_HEADS_Q + hq) * (Q3V_HEAD_DIM / 8), lane, scale, use_b);

    // Typically these spans overlap. A changed split count at a depth boundary can
    // place them far apart. Traverse that union in order without visiting its gap.
    Q3VerifySplit low = !use_a || (use_b && b.begin < a.begin) ? b : a;
    Q3VerifySplit high = !use_a || (use_b && b.begin < a.begin) ? a : b;
    if (!use_a || !use_b) high = (Q3VerifySplit){0, 0};
    if (high.begin < high.end && high.begin <= low.end) {
        low.end = max(low.end, high.end);
        high = (Q3VerifySplit){0, 0};
    }
    const int span_count = high.begin < high.end ? 2 : 1;
    for (int i = 0; i < span_count; ++i) {
        const Q3VerifySplit span = i == 0 ? low : high;
        uint4 key0[Q3V_PREFETCH_DEPTH], key1[Q3V_PREFETCH_DEPTH], val0[Q3V_PREFETCH_DEPTH], val1[Q3V_PREFETCH_DEPTH];
        #pragma unroll
        for (int r = 0; r < Q3V_PREFETCH_DEPTH; ++r) {
            if (span.begin + r < span.end) Q3V_LOAD_KV(r, span.begin + r);
        }
        for (int t = span.begin; t < span.end; t += Q3V_PREFETCH_DEPTH) {
            #pragma unroll
            for (int r = 0; r < Q3V_PREFETCH_DEPTH; ++r) {
                const int token = t + r;
                if (token < span.end) {
                    const float8 k0 = q3v_unpack_bf16(key0[r]), k1 = q3v_unpack_bf16(key1[r]);
                    const float8 v0 = q3v_unpack_bf16(val0[r]), v1 = q3v_unpack_bf16(val1[r]);
                    if (token >= a.begin && token < a.end) q3v_query_step(&qa, k0, k1, v0, v1);
                    if (token >= b.begin && token < b.end) q3v_query_step(&qb, k0, k1, v0, v1);
                }
                if (token + Q3V_PREFETCH_DEPTH < span.end) Q3V_LOAD_KV(r, token + Q3V_PREFETCH_DEPTH);
            }
        }
    }

    q3v_store_query(qa, first, hq, lane, sp, splits, mid, stats, out);
    if (paired) q3v_store_query(qb, second, hq, lane, sp, splits, mid, stats, out);
}
// Two query heads and up to two verify rows consume each K/V load.
#define Q3V_HEAD_PAIR_PREFETCH 2
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(32, 1, 1)))
kernel void q3_attn_verify_shared_kv_2x2(
    global const uint4* restrict query,
    global const uint4* restrict keys,
    global const uint4* restrict values,
    global const int* restrict positions,
    global float* restrict mid,
    global float* restrict stats,
    global ushort* restrict out,
    int rows,
    int splits,
    float scale
) {
    const int sp = get_group_id(0);
    const int hkv = get_group_id(1);
    const int first = 2 * get_group_id(2);
    const bool paired = first + 1 < rows;
    const int lane = get_sub_group_local_id();
    const int hq = hkv * Q3V_GQA + 2 * get_sub_group_id();
    const Q3VerifySplit a = q3v_split_for_position(positions[first], sp, splits);
    const Q3VerifySplit b = paired ? q3v_split_for_position(positions[first + 1], sp, splits) : (Q3VerifySplit){0, 0};
    const bool use_a = a.begin < a.end;
    const bool use_b = b.begin < b.end;
    Q3VerifyQuery qa = q3v_query_init(query + (first * Q3V_HEADS_Q + hq) * (Q3V_HEAD_DIM / 8), lane, scale, use_a);
    const int second = paired ? first + 1 : first;
    Q3VerifyQuery qb = q3v_query_init(query + (second * Q3V_HEADS_Q + hq) * (Q3V_HEAD_DIM / 8), lane, scale, use_b);

    Q3VerifyQuery qa1 = q3v_query_init(query + (first * Q3V_HEADS_Q + hq + 1) * (Q3V_HEAD_DIM / 8),
                                       lane, scale, use_a);
    Q3VerifyQuery qb1 = q3v_query_init(query + (second * Q3V_HEADS_Q + hq + 1) * (Q3V_HEAD_DIM / 8),
                                       lane, scale, use_b);

    // Typically these spans overlap. A changed split count at a depth boundary can
    // place them far apart. Traverse that union in order without visiting its gap.
    Q3VerifySplit low = !use_a || (use_b && b.begin < a.begin) ? b : a;
    Q3VerifySplit high = !use_a || (use_b && b.begin < a.begin) ? a : b;
    if (!use_a || !use_b) high = (Q3VerifySplit){0, 0};
    if (high.begin < high.end && high.begin <= low.end) {
        low.end = max(low.end, high.end);
        high = (Q3VerifySplit){0, 0};
    }
    const int span_count = high.begin < high.end ? 2 : 1;
    for (int i = 0; i < span_count; ++i) {
        const Q3VerifySplit span = i == 0 ? low : high;
        uint4 key0[Q3V_HEAD_PAIR_PREFETCH], key1[Q3V_HEAD_PAIR_PREFETCH], val0[Q3V_HEAD_PAIR_PREFETCH], val1[Q3V_HEAD_PAIR_PREFETCH];
        #pragma unroll
        for (int r = 0; r < Q3V_HEAD_PAIR_PREFETCH; ++r) {
            if (span.begin + r < span.end) Q3V_LOAD_KV(r, span.begin + r);
        }
        for (int t = span.begin; t < span.end; t += Q3V_HEAD_PAIR_PREFETCH) {
            #pragma unroll
            for (int r = 0; r < Q3V_HEAD_PAIR_PREFETCH; ++r) {
                const int token = t + r;
                if (token < span.end) {
                    const float8 k0 = q3v_unpack_bf16(key0[r]), k1 = q3v_unpack_bf16(key1[r]);
                    const float8 v0 = q3v_unpack_bf16(val0[r]), v1 = q3v_unpack_bf16(val1[r]);
                    if (token >= a.begin && token < a.end) {
                        q3v_query_step(&qa, k0, k1, v0, v1);
                        q3v_query_step(&qa1, k0, k1, v0, v1);
                    }
                    if (token >= b.begin && token < b.end) {
                        q3v_query_step(&qb, k0, k1, v0, v1);
                        q3v_query_step(&qb1, k0, k1, v0, v1);
                    }
                }
                if (token + Q3V_HEAD_PAIR_PREFETCH < span.end) Q3V_LOAD_KV(r, token + Q3V_HEAD_PAIR_PREFETCH);
            }
        }
    }

    q3v_store_query(qa, first, hq, lane, sp, splits, mid, stats, out);
    q3v_store_query(qa1, first, hq + 1, lane, sp, splits, mid, stats, out);
    if (paired) {
        q3v_store_query(qb, second, hq, lane, sp, splits, mid, stats, out);
        q3v_store_query(qb1, second, hq + 1, lane, sp, splits, mid, stats, out);
    }
}
#undef Q3V_HEAD_PAIR_PREFETCH
#undef Q3V_LOAD_KV
#undef Q3V_PREFETCH_DEPTH
#undef Q3V_GQA
#undef Q3V_HEAD_DIM
#undef Q3V_HEADS_KV
#undef Q3V_HEADS_Q
