// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Provably lossless two-stage certified lm_head kernels (Xe2 Battlemage, 256-GRF 0-spill).
//
// Stage 1 (xe_lmhead_int6_bounds_bf16):
//   SIMD16 coarse INT6-g128 matvec over every vocab row.  The packed layout matches
//   src/xe_core/certified_lm_head.hpp: per 128-weight group, lane l owns 8 weights
//   packed as 3 coalesced ushort words [word=0..2][lane=0..15], symmetric six-bit
//   values q in -31..31 biased as u = q + 32 in 1..63 (u == 0 never written), one BF16
//   group scale, one certified FP32 row radius eps_row[v] (which already includes the
//   analytic Higham gamma_H accumulation and ||x|| sqrt rounding margins for both dots).
//   Outputs directly-rounded [shat - bound, shat + bound] (nextafter outward) and
//   initializes logits_out[v] = -INFINITY.  Non-finite x / zero norm / non-finite bound
//   fails closed by emitting [-INFINITY, +INFINITY] so every row survives and the
//   >12% compact cap sends stage 2 to the full BF16 head.
//
// Compaction (xe_lmhead_compact_survivors_bf16):
//   Appends every row with ub[v] >= tau_lb (the K-th largest lower bound) to a compact
//   survivor list using a single atomic counter.  The list is fail-closed when its size
//   exceeds max_survivors; stage 2 then ignores it and rescores the full BF16 head.
//
// Stage 2 (xe_lmhead_rescore_bf16_sparse):
//   Exact BF16 matvec only over survivor_ids[0..n_surv-1] using the exact same 16-lane
//   chunk/FMA order as lm_head_bf16_gemv_softcap (xe2_ops.cl), so every survivor logit is
//   bit-identical to the full BF16 head.  Writes exact logits at the original vocab index
//   and per-workgroup argmax partials for argmax_reduce_stage2.

#pragma OPENCL EXTENSION cl_intel_subgroups : enable

inline float cert_bf16_to_f32(ushort h) {
    return as_float(((uint)h) << 16);
}

// Exact BF16 row dot for one survivor using lane chunks c = lane, lane + 16, ...
// (same accumulation order as lm_head_bf16_gemv_softcap with M = 1).
inline float cert_sparse_row_dot(global const ushort* restrict x,
                                 global const ushort* restrict W,
                                 const int v, const int H, const int lane) {
    global const uint4* wv = (global const uint4*)(W + (long)v * H);
    const int chunks = H >> 3;
    float acc = 0.0f;
    for (int c = lane; c < chunks; c += 16) {
        const uint4 wpack = wv[c];
        const float wf0 = as_float((wpack.x & 0xFFFFu) << 16);
        const float wf1 = as_float(wpack.x & 0xFFFF0000u);
        const float wf2 = as_float((wpack.y & 0xFFFFu) << 16);
        const float wf3 = as_float(wpack.y & 0xFFFF0000u);
        const float wf4 = as_float((wpack.z & 0xFFFFu) << 16);
        const float wf5 = as_float(wpack.z & 0xFFFF0000u);
        const float wf6 = as_float((wpack.w & 0xFFFFu) << 16);
        const float wf7 = as_float(wpack.w & 0xFFFF0000u);

        const int base_h = c << 3;
        const uint4 xpack = *((global const uint4*)(x + base_h));
        float s = acc;
        s = fma(as_float((xpack.x & 0xFFFFu) << 16), wf0, s);
        s = fma(as_float(xpack.x & 0xFFFF0000u),      wf1, s);
        s = fma(as_float((xpack.y & 0xFFFFu) << 16), wf2, s);
        s = fma(as_float(xpack.y & 0xFFFF0000u),      wf3, s);
        s = fma(as_float((xpack.z & 0xFFFFu) << 16), wf4, s);
        s = fma(as_float(xpack.z & 0xFFFF0000u),      wf5, s);
        s = fma(as_float((xpack.w & 0xFFFFu) << 16), wf6, s);
        s = fma(as_float(xpack.w & 0xFFFF0000u),      wf7, s);
        acc = s;
    }
    return sub_group_reduce_add(acc);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void xe_lmhead_int6_bounds_bf16(
    global const ushort* restrict x,          // [H] BF16
    global const ushort* restrict packed_w,   // [V, groups, 3, 16] ushort
    global const ushort* restrict scales,     // [V, groups] BF16
    global const float*  restrict eps_row,    // [V] certified residual radius
    global float*        restrict lb_out,     // [V]
    global float*        restrict ub_out,     // [V]
    global float*        restrict logits_out, // [V], initialized to -INFINITY
    const int V,
    const int H
) {
    const int wgid = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int v    = wgid * 8 + sg;
    if (v >= V) return;

    const int groups = H >> 7;
    const long row_base = (long)v * (long)(groups * 48);
    const long sc_base  = (long)v * (long)groups;

    float lane_acc = 0.0f;
    float lane_nx2 = 0.0f;
    for (int g = 0; g < groups; ++g) {
        global const ushort* grp = packed_w + row_base + (long)g * 48;
        const ulong bits = (ulong)grp[lane] |
                           ((ulong)grp[16 + lane] << 16) |
                           ((ulong)grp[32 + lane] << 32);
        const float scale = cert_bf16_to_f32(scales[sc_base + g]);
        const int xb = g * 128 + lane * 8;
        const uint4 xpack = *((global const uint4*)(x + xb));
        const float x0 = as_float((xpack.x & 0xFFFFu) << 16);
        const float x1 = as_float(xpack.x & 0xFFFF0000u);
        const float x2 = as_float((xpack.y & 0xFFFFu) << 16);
        const float x3 = as_float(xpack.y & 0xFFFF0000u);
        const float x4 = as_float((xpack.z & 0xFFFFu) << 16);
        const float x5 = as_float(xpack.z & 0xFFFF0000u);
        const float x6 = as_float((xpack.w & 0xFFFFu) << 16);
        const float x7 = as_float(xpack.w & 0xFFFF0000u);

        float d = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float qf = (float)((int)((bits >> (6 * j)) & 63ul) - 32);
            const float xf = (j == 0) ? x0 : (j == 1) ? x1 : (j == 2) ? x2 : (j == 3) ? x3
                           : (j == 4) ? x4 : (j == 5) ? x5 : (j == 6) ? x6 : x7;
            d = fma(qf, xf, d);
        }
        lane_acc = fma(d, scale, lane_acc);
        lane_nx2 = fma(x0, x0, lane_nx2);
        lane_nx2 = fma(x1, x1, lane_nx2);
        lane_nx2 = fma(x2, x2, lane_nx2);
        lane_nx2 = fma(x3, x3, lane_nx2);
        lane_nx2 = fma(x4, x4, lane_nx2);
        lane_nx2 = fma(x5, x5, lane_nx2);
        lane_nx2 = fma(x6, x6, lane_nx2);
        lane_nx2 = fma(x7, x7, lane_nx2);
    }

    const float shat = sub_group_reduce_add(lane_acc);
    const float nx2  = sub_group_reduce_add(lane_nx2);
    const float normx = sqrt(nx2);
    const float eps = eps_row[v];
    const float prod = normx * eps;
    const float bound = isfinite(prod) ? nextafter(prod, INFINITY) : INFINITY;
    float lb = -INFINITY;
    float ub = INFINITY;
    if (isfinite(shat) && isfinite(normx) && normx != 0.0f && isfinite(eps) && isfinite(bound)) {
        lb = nextafter(shat - bound, -INFINITY);
        ub = nextafter(shat + bound, INFINITY);
    }
    if (lane == 0) {
        lb_out[v] = lb;
        ub_out[v] = ub;
        logits_out[v] = -INFINITY;
    }
}

kernel void xe_lmhead_compact_survivors_bf16(
    global const float* restrict ub,             // [V]
    global const float* restrict tau_lb_ptr,     // device scalar: K-th largest lower bound
    global int*         restrict survivor_ids,   // [max_survivors]
    global int*         restrict survivor_count, // device scalar, zeroed before launch
    const int V,
    const int max_survivors
) {
    const float tau = *tau_lb_ptr;
    const int gid = (int)get_global_id(0);
    const int stride = (int)get_global_size(0);
    for (int v = gid; v < V; v += stride) {
        if (ub[v] >= tau) {
            const int slot = atomic_inc(survivor_count);
            if (slot < max_survivors) survivor_ids[slot] = v;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void xe_lmhead_rescore_bf16_sparse(
    global const ushort* restrict x,           // [H] BF16
    global const ushort* restrict W,           // [V, H] BF16
    global const int*    restrict survivor_ids,// [max_survivors]
    global const int*    restrict n_surv_ptr,  // device scalar: survivor_count
    global float*        restrict logits_out,  // [V] (non-survivors stay -INFINITY from stage 1)
    global float*        restrict wg_max_val,  // [num_wg]
    global int*          restrict wg_max_idx,  // [num_wg]
    const int V,
    const int H,
    const int max_survivors,
    const float softcap,
    const int write_wg_max
) {
    local float s_val[8];
    local int   s_idx[8];
    const int wgid = (int)get_group_id(0);
    const int nwg  = (int)get_num_groups(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int n_surv = *n_surv_ptr;
    const int fallback = (n_surv <= 0 || n_surv > max_survivors) ? 1 : 0;
    const int total = fallback ? V : n_surv;
    const int gslot = wgid * 8 + sg;
    const int gstride = nwg * 8;

    float best_val = -INFINITY;
    int   best_idx = V;
    for (int slot = gslot; slot < total; slot += gstride) {
        const int v = fallback ? slot : survivor_ids[slot];
        float val = cert_sparse_row_dot(x, W, v, H, lane);
        if (softcap > 0.0f) val = softcap * tanh(val / softcap);
        if (lane == 0) {
            if (logits_out != 0) logits_out[(long)v] = val;
            if (val > best_val || (val == best_val && v < best_idx)) {
                best_val = val;
                best_idx = v;
            }
        }
    }

    if (write_wg_max) {
        if (lane == 0) {
            s_val[sg] = best_val;
            s_idx[sg] = best_idx;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            float bv = s_val[0];
            int   bi = s_idx[0];
            for (int k = 1; k < 8; ++k) {
                const float cv = s_val[k];
                const int   ci = s_idx[k];
                if (cv > bv || (cv == bv && ci < bi)) {
                    bv = cv;
                    bi = ci;
                }
            }
            wg_max_val[wgid] = bv;
            wg_max_idx[wgid] = bi;
        }
    }
}
