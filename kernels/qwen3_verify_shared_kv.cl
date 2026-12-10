// SPDX-License-Identifier: Apache-2.0
#pragma OPENCL FP_CONTRACT OFF
// Qwen3 Hybrid FullAttn Verify, BF16 KV, 16 or 24 Q heads, 4 KV heads, D=256.
// Keep two adjacent queries per subgroup and reuse the loaded KV in registers.
// Use the original per-row split, FP32 online softmax, and stage-2 ABI.

#define HEADS_KV 4
#define HEAD_DIM 256
#ifndef PREFETCH_DEPTH
#define PREFETCH_DEPTH 8
#endif

typedef struct {
    int begin;
    int end;
} Split;

typedef struct {
    float8 q0;
    float8 q1;
    float8 v0;
    float8 v1;
    float maximum;
    float sum;
} Query;

inline Split split_for_position(int pos, int split, int max_splits) {
    const int splits = min(max_splits, pos < 128 ? 1 : pos < 2048 ? 8 :
                           pos < 8192 ? 16 : pos < 32768 ? 32 :
                           pos < 65536 ? 64 : 128);
    if (split >= splits) return (Split){0, 0};
    const int end = pos + 1;
    const int chunk = (end + splits - 1) / splits;
    const int begin = min(split * chunk, end);
    return (Split){begin, min(begin + chunk, end)};
}

inline float8 unpack_bf16(uint4 p) {
    return (float8)(
        as_float((p.x & 0xFFFFu) << 16), as_float(p.x & 0xFFFF0000u),
        as_float((p.y & 0xFFFFu) << 16), as_float(p.y & 0xFFFF0000u),
        as_float((p.z & 0xFFFFu) << 16), as_float(p.z & 0xFFFF0000u),
        as_float((p.w & 0xFFFFu) << 16), as_float(p.w & 0xFFFF0000u));
}

inline ushort to_bf16(float x) {
    const uint bits = as_uint(x);
    return (ushort)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

inline Query query_init(global const uint4* input, int lane, float scale, bool valid) {
    Query q;
    q.q0 = valid ? unpack_bf16(input[lane]) * scale : (float8)(0);
    q.q1 = valid ? unpack_bf16(input[lane + 16]) * scale : (float8)(0);
    q.v0 = (float8)(0);
    q.v1 = (float8)(0);
    q.maximum = -1e30f;
    q.sum = 0.0f;
    return q;
}

inline float dot8(float a, float8 q, float8 k) {
    a = fma(q.s0, k.s0, a);
    a = fma(q.s1, k.s1, a);
    a = fma(q.s2, k.s2, a);
    a = fma(q.s3, k.s3, a);
    a = fma(q.s4, k.s4, a);
    a = fma(q.s5, k.s5, a);
    a = fma(q.s6, k.s6, a);
    return fma(q.s7, k.s7, a);
}

inline void query_step(private Query* q, float8 k0, float8 k1, float8 v0, float8 v1) {
    const float score = sub_group_reduce_add(dot8(dot8(0.0f, q->q0, k0), q->q1, k1));
    const float maximum = fmax(q->maximum, score);
    const float log2e = 1.4426950408889634f;
    const float alpha = native_exp2((q->maximum - maximum) * log2e);
    const float beta = native_exp2((score - maximum) * log2e);
    q->v0 = fma(q->v0, (float8)(alpha), v0 * beta);
    q->v1 = fma(q->v1, (float8)(alpha), v1 * beta);
    q->sum = fma(q->sum, alpha, beta);
    q->maximum = maximum;
}

inline void store_query(Query q, int row, int hq, int lane, int sp, int splits, int heads_q,
                        global float* mid, global float* stats, global ushort* out) {
    const int head = row * heads_q + hq;
    if (splits == 1) {
        const float inv = q.sum > 0.0f ? 1.0f / q.sum : 0.0f;
        const float8 a = q.v0 * inv, b = q.v1 * inv;
        global ushort* dest = out + head * HEAD_DIM + lane * 8;
        vstore8((ushort8)(to_bf16(a.s0), to_bf16(a.s1), to_bf16(a.s2), to_bf16(a.s3),
                          to_bf16(a.s4), to_bf16(a.s5), to_bf16(a.s6), to_bf16(a.s7)), 0, dest);
        vstore8((ushort8)(to_bf16(b.s0), to_bf16(b.s1), to_bf16(b.s2), to_bf16(b.s3),
                          to_bf16(b.s4), to_bf16(b.s5), to_bf16(b.s6), to_bf16(b.s7)), 0, dest + 128);
    } else {
        const int partition = head * splits + sp;
        if (q.sum > 0.0f) {
            global float* dest = mid + partition * HEAD_DIM + lane * 8;
            vstore8(q.v0, 0, dest);
            vstore8(q.v1, 0, dest + 128);
        }
        if (lane == 0) {
            stats[2 * partition] = q.maximum;
            stats[2 * partition + 1] = q.sum;
        }
    }
}

#define LOAD_KV(R, T) do { \
    const long off = ((long)(T) * HEADS_KV + hkv) * (HEAD_DIM / 8) + lane; \
    key0[R] = keys[off];     key1[R] = keys[off + 16]; \
    val0[R] = values[off];   val1[R] = values[off + 16]; \
} while (0)

inline __attribute__((always_inline)) void attn_verify_shared_kv(
    global const uint4* restrict query,
    global const uint4* restrict keys,
    global const uint4* restrict values,
    global const int* restrict positions,
    global float* restrict mid,
    global float* restrict stats,
    global ushort* restrict out,
    int rows,
    int splits,
    float scale, const int heads_q
) {
    const int sp = get_group_id(0);
    const int hkv = get_group_id(1);
    const int first = 2 * get_group_id(2);
    const bool paired = first + 1 < rows;
    const int lane = get_sub_group_local_id();
    const int hq = hkv * (heads_q / HEADS_KV) + get_sub_group_id();
    const Split a = split_for_position(positions[first], sp, splits);
    const Split b = paired ? split_for_position(positions[first + 1], sp, splits) : (Split){0, 0};
    const bool use_a = a.begin < a.end;
    const bool use_b = b.begin < b.end;
    Query qa = query_init(query + (first * heads_q + hq) * (HEAD_DIM / 8), lane, scale, use_a);
    const int second = paired ? first + 1 : first;
    Query qb = query_init(query + (second * heads_q + hq) * (HEAD_DIM / 8), lane, scale, use_b);

    // Typically these spans overlap. A changed split count at a depth boundary can
    // place them far apart. Traverse that union in order without visiting its gap.
    Split low = !use_a || (use_b && b.begin < a.begin) ? b : a;
    Split high = !use_a || (use_b && b.begin < a.begin) ? a : b;
    if (!use_a || !use_b) high = (Split){0, 0};
    if (high.begin < high.end && high.begin <= low.end) {
        low.end = max(low.end, high.end);
        high = (Split){0, 0};
    }
    const int span_count = high.begin < high.end ? 2 : 1;
    for (int i = 0; i < span_count; ++i) {
        const Split span = i == 0 ? low : high;
        uint4 key0[PREFETCH_DEPTH], key1[PREFETCH_DEPTH], val0[PREFETCH_DEPTH], val1[PREFETCH_DEPTH];
        #pragma unroll
        for (int r = 0; r < PREFETCH_DEPTH; ++r) {
            if (span.begin + r < span.end) LOAD_KV(r, span.begin + r);
        }
        for (int t = span.begin; t < span.end; t += PREFETCH_DEPTH) {
            #pragma unroll
            for (int r = 0; r < PREFETCH_DEPTH; ++r) {
                const int token = t + r;
                if (token < span.end) {
                    const float8 k0 = unpack_bf16(key0[r]), k1 = unpack_bf16(key1[r]);
                    const float8 v0 = unpack_bf16(val0[r]), v1 = unpack_bf16(val1[r]);
                    if (token >= a.begin && token < a.end) query_step(&qa, k0, k1, v0, v1);
                    if (token >= b.begin && token < b.end) query_step(&qb, k0, k1, v0, v1);
                }
                if (token + PREFETCH_DEPTH < span.end) LOAD_KV(r, token + PREFETCH_DEPTH);
            }
        }
    }

    store_query(qa, first, hq, lane, sp, splits, heads_q, mid, stats, out);
    if (paired) store_query(qb, second, hq, lane, sp, splits, heads_q, mid, stats, out);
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
    const int heads_q = 16;
    const int sp = get_group_id(0);
    const int hkv = get_group_id(1);
    const int first = 2 * get_group_id(2);
    const bool paired = first + 1 < rows;
    const int lane = get_sub_group_local_id();
    const int hq = hkv * (heads_q / HEADS_KV) + 2 * get_sub_group_id();
    const Split a = split_for_position(positions[first], sp, splits);
    const Split b = paired ? split_for_position(positions[first + 1], sp, splits) : (Split){0, 0};
    const bool use_a = a.begin < a.end;
    const bool use_b = b.begin < b.end;
    Query qa = query_init(query + (first * heads_q + hq) * (HEAD_DIM / 8), lane, scale, use_a);
    const int second = paired ? first + 1 : first;
    Query qb = query_init(query + (second * heads_q + hq) * (HEAD_DIM / 8), lane, scale, use_b);

    Query qa1 = query_init(query + (first * heads_q + hq + 1) * (HEAD_DIM / 8),
                                       lane, scale, use_a);
    Query qb1 = query_init(query + (second * heads_q + hq + 1) * (HEAD_DIM / 8),
                                       lane, scale, use_b);

    // Typically these spans overlap. A changed split count at a depth boundary can
    // place them far apart. Traverse that union in order without visiting its gap.
    Split low = !use_a || (use_b && b.begin < a.begin) ? b : a;
    Split high = !use_a || (use_b && b.begin < a.begin) ? a : b;
    if (!use_a || !use_b) high = (Split){0, 0};
    if (high.begin < high.end && high.begin <= low.end) {
        low.end = max(low.end, high.end);
        high = (Split){0, 0};
    }
    const int span_count = high.begin < high.end ? 2 : 1;
    for (int i = 0; i < span_count; ++i) {
        const Split span = i == 0 ? low : high;
        uint4 key0[Q3V_HEAD_PAIR_PREFETCH], key1[Q3V_HEAD_PAIR_PREFETCH], val0[Q3V_HEAD_PAIR_PREFETCH], val1[Q3V_HEAD_PAIR_PREFETCH];
        #pragma unroll
        for (int r = 0; r < Q3V_HEAD_PAIR_PREFETCH; ++r) {
            if (span.begin + r < span.end) LOAD_KV(r, span.begin + r);
        }
        for (int t = span.begin; t < span.end; t += Q3V_HEAD_PAIR_PREFETCH) {
            #pragma unroll
            for (int r = 0; r < Q3V_HEAD_PAIR_PREFETCH; ++r) {
                const int token = t + r;
                if (token < span.end) {
                    const float8 k0 = unpack_bf16(key0[r]), k1 = unpack_bf16(key1[r]);
                    const float8 v0 = unpack_bf16(val0[r]), v1 = unpack_bf16(val1[r]);
                    if (token >= a.begin && token < a.end) {
                        query_step(&qa, k0, k1, v0, v1);
                        query_step(&qa1, k0, k1, v0, v1);
                    }
                    if (token >= b.begin && token < b.end) {
                        query_step(&qb, k0, k1, v0, v1);
                        query_step(&qb1, k0, k1, v0, v1);
                    }
                }
                if (token + Q3V_HEAD_PAIR_PREFETCH < span.end) LOAD_KV(r, token + Q3V_HEAD_PAIR_PREFETCH);
            }
        }
    }

    store_query(qa, first, hq, lane, sp, splits, heads_q, mid, stats, out);
    store_query(qa1, first, hq + 1, lane, sp, splits, heads_q, mid, stats, out);
    if (paired) {
        store_query(qb, second, hq, lane, sp, splits, heads_q, mid, stats, out);
        store_query(qb1, second, hq + 1, lane, sp, splits, heads_q, mid, stats, out);
    }
}
#undef Q3V_HEAD_PAIR_PREFETCH
#undef LOAD_KV

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(96, 1, 1)))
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
    attn_verify_shared_kv(query, keys, values, positions, mid, stats, out, rows, splits, scale, 24);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void q3_attn_verify_shared_kv_16h(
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
    attn_verify_shared_kv(query, keys, values, positions, mid, stats, out, rows, splits, scale, 16);
}
