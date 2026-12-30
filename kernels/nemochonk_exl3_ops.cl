// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Glue kernels of the NemoChonk EXL3 expert path. The projections themselves run in qwen4_exl3.cl.

#ifdef cl_ext_float_atomics
#pragma OPENCL EXTENSION cl_ext_float_atomics : enable
#endif
#pragma OPENCL EXTENSION cl_intel_bfloat16_conversions : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

inline void ncx3_atomic_add_f32(global float* addr, float val) {
#if defined(__opencl_c_ext_fp32_global_atomic_add)
    atomic_fetch_add_explicit((volatile global atomic_float*)addr, val, memory_order_relaxed, memory_scope_device);
#else
    volatile global atomic_uint* u = (volatile global atomic_uint*)addr;
    uint expected = atomic_load_explicit(u, memory_order_relaxed, memory_scope_device);
    while (!atomic_compare_exchange_weak_explicit(u, &expected, as_uint(as_float(expected) + val), memory_order_relaxed,
                                                  memory_order_relaxed, memory_scope_device)) {}
#endif
}

// Lat[PairTok[p]] += W[PairMk[p]] * Y[p] for the sorted pairs of one wide-prefill batch.
// Grid: (ceil(L / 16), P, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nc_exl3_accum_lat_f32(
    global const ushort* restrict Y,        // [P, L] BF16
    global const int*    restrict PairTok,  // [P]
    global const int*    restrict PairMk,   // [P]
    global const float*  restrict W,        // [M * top_k]
    global float*        restrict Lat,      // [M, L]
    const int P, const int L
) {
    const int p = (int)get_group_id(1);
    const int col = (int)get_group_id(0) * 16 + (int)get_sub_group_local_id();
    if (p >= P || col >= L) return;
    const float v = W[PairMk[p]] * intel_convert_as_bfloat16_float(Y[(long)p * L + col]);
    ncx3_atomic_add_f32(Lat + (long)PairTok[p] * L + col, v);
}

inline float ncx3_bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort ncx3_f2bf(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}

// Same arithmetic as nc_clamped_relu2_fast (nemochonk_ops.cl), result widened back to FP32.
inline float ncx3_clamped_relu2(float v, float clamp_scale, float inv_clamp_scale) {
    const float z = fmin(fmax(v, 0.0f) * inv_clamp_scale, 9.0f);
    const float t = 1.0f - 2.0f * native_recip(native_exp2(2.8853900818f * z) + 1.0f);
    const float c = ncx3_bf2f(ncx3_f2bf(clamp_scale * t));
    return ncx3_bf2f(ncx3_f2bf(c * c));
}

inline float ncx3_fwht16(float x, const int lane) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x;
}

// Decode / verify plan (M <= 8, M * top_k <= 128) for grouped exl3_mul1_moe_dec_b* kernels, zero host round trip.
// ids[p]: slot of pair p, -1 when this rank does not own the expert. grp: [P] slot, [P] token mask, [P] 4-bit pair ranks,
// one entry per distinct expert in order of first use; unused entries hold slot -1.
// Grid: (1, 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nc_exl3_plan_small(
    global const int* restrict topk_ids,  // [M * top_k]
    global const int* restrict slot_map,  // [num_experts] -> slot or -1
    global int*       restrict ids,       // [P]
    global int*       restrict grp,       // [3 * P]
    const int M, const int top_k, const int E
) {
    local int slots[128];
    local int heads[128];
    const int lid = (int)get_local_id(0);
    const int P = M * top_k;
    int sl = -1;
    if (lid < P) {
        const int e = topk_ids[lid];
        sl = (e >= 0 && e < E) ? slot_map[e] : -1;
        ids[lid] = sl;
    }
    slots[lid] = sl;
    barrier(CLK_LOCAL_MEM_FENCE);
    int head = (sl >= 0) ? 1 : 0;
    uint mask = 0u, rank = 0u;
    if (sl >= 0) {
        for (int p = 0; p < P; ++p) {
            if (slots[p] != sl) continue;
            if (p < lid) head = 0;
            const int t = p / top_k;
            mask |= 1u << t;
            rank |= (uint)(p - t * top_k) << (4 * t);
        }
    }
    heads[lid] = head;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid >= P) return;
    int before = 0, total = 0;
    for (int p = 0; p < P; ++p) {
        if (p < lid) before += heads[p];
        total += heads[p];
    }
    if (head) {
        grp[before] = sl;
        grp[P + before] = (int)mask;
        grp[2 * P + before] = (int)rank;
    }
    if (lid >= total) {
        grp[lid] = -1;
        grp[P + lid] = 0;
        grp[2 * P + lid] = 0;
    }
}

// Wide verify plan (M <= 16, M * top_k <= 256) for grouped exl3_mul1_moe_dec_b* (hi=1), zero host round trip.
// grp: [P] slot, [P] token mask, [P] rank_lo (t=0..7), [P] rank_hi (t=8..15).
// Grid: (1, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nc_exl3_plan_m16(
    global const int* restrict topk_ids,  // [M * top_k]
    global const int* restrict slot_map,  // [num_experts] -> slot or -1
    global int*       restrict ids,       // [P]
    global int*       restrict grp,       // [4 * P]
    const int M, const int top_k, const int E
) {
    local int slots[256];
    local int heads[256];
    const int lid = (int)get_local_id(0);
    const int P = M * top_k;
    int sl = -1;
    if (lid < P) {
        const int e = topk_ids[lid];
        sl = (e >= 0 && e < E) ? slot_map[e] : -1;
        ids[lid] = sl;
    }
    slots[lid] = sl;
    barrier(CLK_LOCAL_MEM_FENCE);
    int head = (sl >= 0) ? 1 : 0;
    uint mask = 0u, rank_lo = 0u, rank_hi = 0u;
    if (sl >= 0) {
        for (int p = 0; p < P; ++p) {
            if (slots[p] != sl) continue;
            if (p < lid) head = 0;
            const int t = p / top_k;
            mask |= 1u << t;
            const uint r = (uint)(p - t * top_k);
            if (t < 8) rank_lo |= r << (4 * t);
            else rank_hi |= r << (4 * (t - 8));
        }
    }
    heads[lid] = head;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid >= P) return;
    int before = 0, total = 0;
    for (int p = 0; p < P; ++p) {
        if (p < lid) before += heads[p];
        total += heads[p];
    }
    if (head) {
        grp[before] = sl;
        grp[P + before] = (int)mask;
        grp[2 * P + before] = (int)rank_lo;
        grp[3 * P + before] = (int)rank_hi;
    }
    if (lid >= total) {
        grp[lid] = -1;
        grp[P + lid] = 0;
        grp[2 * P + lid] = 0;
        grp[3 * P + lid] = 0;
    }
}

// Slot of every sorted prefill pair of nc_moe_group_prefill_plan; -1 behind the last pair this rank owns.
// Grid: (ceil(P / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nc_exl3_pair_slots(
    global const int* restrict topk_ids,
    global const int* restrict slot_map,
    global const int* restrict pair_mk,
    global const int* restrict meta,      // [0] = pairs
    global int*       restrict ids,       // [P]
    const int P
) {
    const int p = (int)get_global_id(0);
    if (p >= P) return;
    ids[p] = (p < meta[0]) ? slot_map[topk_ids[pair_mk[p]]] : -1;
}

// Input rotation of one EXL3 expert projection, fused with what runs before it: the gather of the pair's token row
// (pair_row != 0) and the clamped ReLU^2 of the previous projection (clamp_scale > 0). In place when out_f16 == x.
// Grid: (K / 128, P, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nc_exl3_expert_rot_f16(
    global const ushort* x_bf16,
    global const int*    pair_row,        // [P] or 0 (row = pair / in_div)
    global const half*   suh,             // [slots, K]
    global const int*    ids,             // [P] slot or -1
    global half*         out_f16,         // [P, K]
    const int P, const int K, const int in_div, const float clamp_scale, const float inv_clamp_scale
) {
    const int k0 = (int)get_group_id(0) * 128;
    const int p = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (p >= P) return;
    const int sl = ids[p];
    if (sl < 0) return;
    const int row = (pair_row != 0) ? pair_row[p] : p / in_div;
    const ushort8 xraw = intel_sub_group_block_read_us8(x_bf16 + (long)row * K + k0);
    const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(suh + (long)sl * K + k0));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float xf = ncx3_bf2f(xraw[j]);
        if (clamp_scale > 0.0f) xf = ncx3_clamped_relu2(xf, clamp_scale, inv_clamp_scale);
        v[j] = ncx3_fwht16(xf * (float)as_half(sraw[j]), lane);
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    ushort8 o;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        o[j] = as_ushort((half)((a + b) * 0.08838834764831845f));
        o[j + 4] = as_ushort((half)((a - b) * 0.08838834764831845f));
    }
    intel_sub_group_block_write_us8((global ushort*)(out_f16 + (long)p * K + k0), o);
}

// 16-SG/WG (Local=256) high-occupancy twin of nc_exl3_expert_rot_f16 (100% Xe-core occupancy, bit-exact FWHT128, 0 B spill).
// Grid: (ceil(P * (K / 128) / 16), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nc_exl3_expert_rot_f16_wg(
    global const ushort* x_bf16,
    global const int*    pair_row,        // [P] or 0 (row = pair / in_div)
    global const half*   suh,             // [slots, K]
    global const int*    ids,             // [P] slot or -1
    global half*         out_f16,         // [P, K]
    const int P, const int K, const int in_div, const float clamp_scale, const float inv_clamp_scale
) {
    const int n_blk = K >> 7;
    const int blk_gid = (int)get_group_id(0) * 16 + (int)get_sub_group_id();
    const int p = blk_gid / n_blk;
    if (p >= P) return;
    const int sl = ids[p];
    if (sl < 0) return;
    const int k0 = (blk_gid - p * n_blk) << 7;
    const int lane = (int)get_sub_group_local_id();
    const int row = (pair_row != 0) ? pair_row[p] : p / in_div;
    const ushort8 xraw = intel_sub_group_block_read_us8(x_bf16 + (long)row * K + k0);
    const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(suh + (long)sl * K + k0));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float xf = ncx3_bf2f(xraw[j]);
        if (clamp_scale > 0.0f) xf = ncx3_clamped_relu2(xf, clamp_scale, inv_clamp_scale);
        v[j] = ncx3_fwht16(xf * (float)as_half(sraw[j]), lane);
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    ushort8 o;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        o[j] = as_ushort((half)((a + b) * 0.08838834764831845f));
        o[j + 4] = as_ushort((half)((a - b) * 0.08838834764831845f));
    }
    intel_sub_group_block_write_us8((global ushort*)(out_f16 + (long)p * K + k0), o);
}

// Fused 1-WG-per-pair EXL3 input rotation -> FP16 + exact FP16 row sum out_asum[p] for raw_t256 MoE prefill.
// Grid: (P, 1, 1), Local: (256, 1, 1) (16 SGs, 0 B spill)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nc_exl3_expert_rot_f16_asum(
    global const ushort* x_bf16,
    global const int*    pair_row,        // [P] or 0 (row = pair / in_div)
    global const half*   suh,             // [slots, K]
    global const int*    ids,             // [P] slot or -1
    global half*         out_f16,         // [P, K]
    global float*        out_asum,        // [P]
    const int P, const int K, const int in_div, const float clamp_scale, const float inv_clamp_scale
) {
    local float slm_sum[16];
    const int p = (int)get_group_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (p >= P) return;
    const int sl = ids[p];
    const int n_blk = K >> 7;
    if (sl < 0) {
        for (int blk = sg; blk < n_blk; blk += 16) {
            const ushort8 z = (ushort8)(0);
            intel_sub_group_block_write_us8((global ushort*)(out_f16 + (long)p * K + blk * 128), z);
        }
        if (sg == 0 && lane == 0) out_asum[p] = 0.0f;
        return;
    }
    const int row = (pair_row != 0) ? pair_row[p] : p / in_div;
    global const ushort* xp = x_bf16 + (long)row * K;
    global const half* sp = suh + (long)sl * K;
    float sg_acc = 0.0f;
    for (int blk = sg; blk < n_blk; blk += 16) {
        const int k0 = blk * 128;
        const ushort8 xraw = intel_sub_group_block_read_us8(xp + k0);
        const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(sp + k0));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xf = ncx3_bf2f(xraw[j]);
            if (clamp_scale > 0.0f) xf = ncx3_clamped_relu2(xf, clamp_scale, inv_clamp_scale);
            v[j] = ncx3_fwht16(xf * (float)as_half(sraw[j]), lane);
        }
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const float a = v[j], b = v[j + 1];
            v[j] = a + b; v[j + 1] = a - b;
        }
        #pragma unroll
        for (int j = 0; j < 8; j += 4) {
            const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
            v[j] = a0 + b0; v[j + 2] = a0 - b0;
            v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
        }
        ushort8 o;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[j], b = v[j + 4];
            const half h0 = (half)((a + b) * 0.08838834764831845f);
            const half h1 = (half)((a - b) * 0.08838834764831845f);
            o[j] = as_ushort(h0);
            o[j + 4] = as_ushort(h1);
            sg_acc += (float)h0 + (float)h1;
        }
        intel_sub_group_block_write_us8((global ushort*)(out_f16 + (long)p * K + k0), o);
    }
    const float sg_tot = sub_group_reduce_add(sg_acc);
    if (lane == 0) slm_sum[sg] = sg_tot;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float v = slm_sum[lane];
        const float tot = sub_group_reduce_add(v);
        if (lane == 0) out_asum[p] = tot;
    }
}

// Fused 1-WG-per-pair EXL3 input rotation + per-128-group INT8 quantization for exl3_mul1_moe_pre_i8_b*.
// Fuses pair_row gather and optional clamped ReLU^2, writes Out_i8[P, K], Sx[K/128, P], Xhat_sum[P].
// Grid: (P, 1, 1), Local: (256, 1, 1) (16 SGs, 0 B spill)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nc_exl3_expert_rot_i8_g128(
    global const ushort* x_bf16,
    global const int*    pair_row,        // [P] or 0 (row = pair / in_div)
    global const half*   suh,             // [slots, K]
    global const int*    ids,             // [P] slot or -1
    global char*         out_i8,          // [P, K]
    global float*        out_sx,          // [K/128, P]
    global float*        out_xhat_sum,    // [P]
    const int P, const int K, const int in_div, const float clamp_scale, const float inv_clamp_scale
) {
    local float slm_sum[16];
    const int p = (int)get_group_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (p >= P) return;
    const int sl = ids[p];
    const int n_blk = K >> 7;
    global char* op = out_i8 + (long)p * K;
    if (sl < 0) {
        const uchar8 z = (uchar8)(0);
        for (int blk = sg; blk < n_blk; blk += 16) {
            intel_sub_group_block_write_uc8((global uchar*)(op + blk * 128), z);
            if (lane == 0) out_sx[(long)blk * P + p] = 1e-12f;
        }
        if (sg == 0 && lane == 0) out_xhat_sum[p] = 0.0f;
        return;
    }
    const int row = (pair_row != 0) ? pair_row[p] : p / in_div;
    global const ushort* xp = x_bf16 + (long)row * K;
    global const half* sp = suh + (long)sl * K;
    float sg_acc = 0.0f;
    for (int blk = sg; blk < n_blk; blk += 16) {
        const int k0 = blk * 128;
        const ushort8 xraw = intel_sub_group_block_read_us8(xp + k0);
        const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(sp + k0));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xf = ncx3_bf2f(xraw[j]);
            if (clamp_scale > 0.0f) xf = ncx3_clamped_relu2(xf, clamp_scale, inv_clamp_scale);
            v[j] = ncx3_fwht16(xf * (float)as_half(sraw[j]), lane);
        }
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const float a = v[j], b = v[j + 1];
            v[j] = a + b; v[j + 1] = a - b;
        }
        #pragma unroll
        for (int j = 0; j < 8; j += 4) {
            const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
            v[j] = a0 + b0; v[j + 2] = a0 - b0;
            v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
        }
        float r[8];
        float gmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[j], b = v[j + 4];
            r[j]     = (a + b) * 0.08838834764831845f;
            r[j + 4] = (a - b) * 0.08838834764831845f;
            gmax = fmax(gmax, fmax(fabs(r[j]), fabs(r[j + 4])));
        }
        gmax = sub_group_reduce_max(gmax);
        const float scale = fmax(gmax / 127.0f, 1e-12f);
        const float inv_s = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
        int gsum = 0;
        uchar8 qv;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = clamp((int)rint(r[j] * inv_s), -127, 127);
            qv[j] = (uchar)(char)q;
            gsum += q;
        }
        intel_sub_group_block_write_uc8((global uchar*)(op + k0), qv);
        gsum = sub_group_reduce_add(gsum);
        if (lane == 0) {
            out_sx[(long)blk * P + p] = scale;
            sg_acc += scale * (float)gsum;
        }
    }
    if (lane == 0) slm_sum[sg] = sg_acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float v = slm_sum[lane];
        const float tot = sub_group_reduce_add(v);
        if (lane == 0) out_xhat_sum[p] = tot;
    }
}
