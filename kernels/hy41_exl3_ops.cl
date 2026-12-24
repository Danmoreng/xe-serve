// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Glue kernels for Hy4.1-flash (hy_v4_flash) EXL3 (mul1) LatentMoE expert path.
// Projections themselves run in qwen4_exl3 / qwen4_exl3_decode128.
// Target: bmg_g21 / bmg_g31 / portable SPIR-V, 128 GRF, 0 B register spill, zero FP64, SG=16.

#ifdef cl_ext_float_atomics
#pragma OPENCL EXTENSION cl_ext_float_atomics : enable
#endif
#pragma OPENCL EXTENSION cl_intel_bfloat16_conversions : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

inline void hy41_x3_atomic_add_f32(global float* addr, float val) {
#if defined(__opencl_c_ext_fp32_global_atomic_add)
    atomic_fetch_add_explicit((volatile global atomic_float*)addr, val, memory_order_relaxed, memory_scope_device);
#else
    volatile global atomic_uint* u = (volatile global atomic_uint*)addr;
    uint expected = atomic_load_explicit(u, memory_order_relaxed, memory_scope_device);
    while (!atomic_compare_exchange_weak_explicit(u, &expected, as_uint(as_float(expected) + val),
                                                  memory_order_relaxed, memory_order_relaxed, memory_scope_device)) {}
#endif
}

inline float hy41_x3_fwht16(float x, const int lane) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x;
}

inline void hy41_x3_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = hy41_x3_fwht16(v[j], lane);
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b;
        v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0;
        v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1;
        v[j + 3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j]     = (a + b) * 0.08838834764831845f;
        v[j + 4] = (a - b) * 0.08838834764831845f;
    }
}

// 1. Zero-host-sync GPU planner for decode / DFly verify (M * top_k <= 128, e.g. M=1..8, top_k=16).
//    ids[p]: slot of pair p, or -1 if not owned by this TP/EP rank.
//    grp[3 * P]: [P] slot, [P] token mask (bits 0..7), [P] 4-bit pair ranks per token,
//    matching exl3_mul1_moe_dec_b* with gs = P and is_m16 = 0; unused entries hold slot = -1.
//    Grid: (1, 1, 1), Local: (128, 1, 1).
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void hy41_exl3_plan_small(
    global const int* restrict topk_ids,  // [M * top_k]
    global const int* restrict slot_map,  // [E] -> slot or -1
    global int*       restrict ids,       // [P]
    global int*       restrict grp,       // [3 * P]
    const int M, const int top_k, const int E
) {
    const int P = M * top_k;
    if (P <= 0 || P > 128 || M <= 0 || M > 8 || top_k <= 0 || top_k > 16) return;

    local int slots[128];
    local int heads[128];
    const int lid = (int)get_local_id(0);

    int sl = -1;
    if (lid < P) {
        const int e = topk_ids[lid];
        sl = (e >= 0 && e < E) ? slot_map[e] : -1;
        ids[lid] = sl;
    }
    slots[lid] = sl;
    barrier(CLK_LOCAL_MEM_FENCE);

    int head = (sl >= 0) ? 1 : 0;
    uint mask = 0u;
    uint rank = 0u;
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
    int before = 0;
    int total = 0;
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

// 2. Input Hadamard-128 rotation for routed EXL3 expert projections:
//    gathers x_latent[row, K] BF16 (row = pair_row[p] when pair_row != 0, else p / in_div),
//    multiplies by suh[slot * suh_stride + k], runs FWHT-128, writes out_f16[p, K] F16.
//    Grid: (K / 128, P, 1), Local: (16, 1, 1).
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void hy41_exl3_expert_rot_f16(
    global const ushort* restrict x_latent,   // [M, K] BF16
    global const int*    restrict pair_row,   // [P] or 0 (row = p / in_div)
    global const half*   restrict suh,        // [slots, suh_stride] F16 (or slab + suh_off)
    global const int*    restrict ids,        // [P] slot or -1
    global half*         restrict out_f16,    // [P, K] F16
    const int P, const int K, const int in_div, const ulong suh_stride
) {
    const int k0 = (int)get_group_id(0) * 128;
    const int p = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (p >= P) return;
    const int sl = ids[p];
    if (sl < 0) return;

    const int row = (pair_row != 0) ? pair_row[p] : (p / in_div);
    const ushort8 xraw = intel_sub_group_block_read_us8(x_latent + (long)row * K + k0);
    const ushort8 sraw = intel_sub_group_block_read_us8(
        (global const ushort*)(suh + (ulong)(uint)sl * suh_stride + (ulong)k0));

    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)as_half(sraw[j]);
    }
    hy41_x3_fwht128_sg16(v, lane);

    ushort8 o;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j] = as_ushort((half)v[j]);
    }
    intel_sub_group_block_write_us8((global ushort*)(out_f16 + (long)p * K + k0), o);
}

// 3. Hy4.1 clamped SwiGLU + down_proj input Hadamard-128 rotation:
//    reads gate/up BF16 (either packed gu_out [P, 2*inter] when up_bf16 == 0, or separate [P, inter] buffers),
//    applies g = fmin(gate, swiglu_limit), u = clamp(up, -swiglu_limit, swiglu_limit), h = (g / (1 + exp(-g))) * u,
//    multiplies by down_suh[slot * suh_stride + k], runs FWHT-128, writes h_rot[p, inter] F16.
//    Grid: (inter / 128, P, 1), Local: (16, 1, 1).
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void hy41_exl3_clamped_swiglu_rot_f16(
    global const ushort* restrict gate_bf16,  // [P, 2*inter] when up_bf16 == 0, else [P, inter]
    global const ushort* restrict up_bf16,    // [P, inter] or 0
    global const half*   restrict down_suh,   // [slots, suh_stride] F16 (or slab + suh_off)
    global const int*    restrict ids,        // [P] slot or -1
    global half*         restrict h_rot,      // [P, inter] F16
    const int P, const int inter, const float swiglu_limit, const ulong suh_stride
) {
    const int k0 = (int)get_group_id(0) * 128;
    const int p = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (p >= P) return;
    const int sl = ids[p];
    if (sl < 0) return;

    global const ushort* g_ptr = (up_bf16 != 0)
        ? (gate_bf16 + (long)p * inter + k0)
        : (gate_bf16 + (long)p * (2 * inter) + k0);
    global const ushort* u_ptr = (up_bf16 != 0)
        ? (up_bf16 + (long)p * inter + k0)
        : (gate_bf16 + (long)p * (2 * inter) + inter + k0);

    const ushort8 graw = intel_sub_group_block_read_us8(g_ptr);
    const ushort8 uraw = intel_sub_group_block_read_us8(u_ptr);
    const ushort8 sraw = intel_sub_group_block_read_us8(
        (global const ushort*)(down_suh + (ulong)(uint)sl * suh_stride + (ulong)k0));

    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = intel_convert_as_bfloat16_float(graw[j]);
        float u = intel_convert_as_bfloat16_float(uraw[j]);
        if (swiglu_limit > 0.0f) {
            g = fmin(g, swiglu_limit);
            u = clamp(u, -swiglu_limit, swiglu_limit);
        }
        const float h = (g / (1.0f + exp(-g))) * u;
        v[j] = h * (float)as_half(sraw[j]);
    }
    hy41_x3_fwht128_sg16(v, lane);

    ushort8 o;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j] = as_ushort((half)v[j]);
    }
    intel_sub_group_block_write_us8((global ushort*)(h_rot + (long)p * inter + k0), o);
}

// 4. Weighted FP32 accumulation: Lat[tok] += W[mk] * Y[p] for Y[P, L] BF16 -> Lat[M, L] F32.
//    Skips pairs with Ids[p] < 0 (when Ids != 0). Uses tok = PairTok[p] (or p / top_k), mk = PairMk[p] (or p).
//    Grid: (ceil(L / 16), P, 1), Local: (16, 1, 1).
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void hy41_exl3_accum_lat_f32(
    global const ushort* restrict Y,        // [P, L] BF16
    global const int*    restrict Ids,      // [P] slot or -1 (optional; 0 = all pairs valid)
    global const int*    restrict PairTok,  // [P] token row (optional; 0 = p / top_k)
    global const int*    restrict PairMk,   // [P] weight index (optional; 0 = p)
    global const float*  restrict W,        // [M * top_k] F32
    global float*        restrict Lat,      // [M, L] F32
    const int P, const int L, const int top_k
) {
    const int p = (int)get_group_id(1);
    const int col = (int)get_group_id(0) * 16 + (int)get_sub_group_local_id();
    if (col >= L) return;
    if (PairTok == 0) {
        // Deterministic zero-atomic reduction for decode/verify (grid.y = M): M-invariant for ndiff=0.
        const int tok = p;
        const int base = tok * top_k;
        if (base >= P) return;
        float sum = Lat[(long)tok * L + col];
        for (int k = 0; k < top_k; ++k) {
            const int idx = base + k;
            if (Ids != 0 && Ids[idx] < 0) continue;
            sum += W[idx] * intel_convert_as_bfloat16_float(Y[(long)idx * L + col]);
        }
        Lat[(long)tok * L + col] = sum;
        return;
    }
    if (p >= P) return;
    if (Ids != 0 && Ids[p] < 0) return;

    const int tok = PairTok[p];
    const int mk = (PairMk != 0) ? PairMk[p] : p;
    const float v = W[mk] * intel_convert_as_bfloat16_float(Y[(long)p * L + col]);
    hy41_x3_atomic_add_f32(Lat + (long)tok * L + col, v);
}
