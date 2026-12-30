// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Clean-room OpenCL C 3.0 in-graph 64B-coalesced posted-P2P / Host-USM mailbox
// collectives for N = 2..8 Intel Arc Battlemage GPUs (bmg_g21 / bmg_g31).
//
// Design invariants:
//   1. Issue #107 immunity: ALL payload stores to peer VRAM or Host-USM WC are
//      SLM-packed, 64-byte cacheline aligned uint4 bursts (4 lanes x 16 B = 64 B).
//      Zero 4-byte scalar payload writes ever cross PCIe.
//   2. Alignment-safe vector I/O: every vload8/vstore8 (BF16) and vload4/vstore4
//      (INT32) is explicitly guarded by both bounds AND 16-byte address alignment
//      (((uintptr_t)ptr & 15u) == 0u), falling back to scalar loads/stores for
//      arbitrary H (e.g. H=37) and odd-TP ring chunk starts (e.g. tp=3, total=2048).
//   3. Zero host barrier / zero zeEventHostReset: monotonic uint32 epochs live on
//      device memory and advance via GPU arrival counters (100% L0 graph-replay safe).
//      Epoch buffer layout (256 B = 64 uint32):
//        [0]  = monotonic epoch (wraps cleanly; buf_slot = ep & 1u)
//        [16] = push / done WG arrival counter
//        [32] = ring done WG arrival counter
//        [48] = sticky poison flag (non-zero after timeout or invalid grid;
//               subsequent launches fail closed in O(1) until host resets all 256 B).
//      Error flag bits (atomic OR into err_flag[0]):
//        bit 0 (1u) = bounded spin timeout
//        bit 1 (2u) = sticky poisoned epoch refused
//        bit 2 (4u) = ring co-resident WG cap exceeded (nwg > XE_MBOX_RING_MAX_CO_RESIDENT_WGS)
//   4. Exact 0 ULP (ndiff = 0) determinism for N = 2..8:
//      - xe_p2p_push_bf16_64b + xe_p2p_poll_reduce_bf16_n: split-phase BF16
//        producer/consumer with strictly ascending rank-order 0..N-1 FP32 sum ->
//        BF16 RNE (bit-identical to production qwen4_tp_ar_small_rows_bf16 across
//        P2P VRAM vs Host-USM and independent of packet arrival order). Supports
//        in-place dst == local_src cleanly. Host MUST pair push immediately followed
//        by poll on the same in-order queue so double-buffered slots never race.
//      - xe_p2p_reduce_bf16_n: standalone ascending-rank FP32->BF16 RNE reduction
//        for host/BCS-synchronized baselines (bit-identical to poll_reduce).
//      - xe_p2p_ring_rs_i32 + xe_p2p_ring_ag_i32: EXPERIMENTAL integer/fixed-point-only
//        unidirectional ring Reduce-Scatter and All-Gather steps for N = 2..8.
//        NOT a drop-in for BF16 TP AllReduce (does not quantize/dequantize BF16;
//        BF16 TP AllReduce MUST use xe_p2p_push_bf16_64b + xe_p2p_poll_reduce_bf16_n
//        to preserve ndiff = 0).
//   5. 128-GRF, 0 B spill on bmg_g21 and bmg_g31, 0 FP64 in portable SPIR-V.

#include "xe2_common.h"

#define XE_MBOX_SPIN_LIMIT               0x3FFFFFFFu
#define XE_MBOX_SLM_U4                   64
#define XE_MBOX_RING_MAX_CO_RESIDENT_WGS 16

#define XE_MBOX_ERR_TIMEOUT              1u
#define XE_MBOX_ERR_POISONED             2u
#define XE_MBOX_ERR_GRID_CAP             4u

inline void xe_mbox_record_err(global uint* err_flag, const uint code) {
    volatile global atomic_uint* ae = (volatile global atomic_uint*)err_flag;
    atomic_fetch_or_explicit(ae, code, memory_order_acq_rel, memory_scope_all_svm_devices);
}

inline void xe_mbox_set_poison(global uint* epoch_buf) {
    volatile global atomic_uint* ap = (volatile global atomic_uint*)(epoch_buf + 48);
    atomic_store_explicit(ap, 1u, memory_order_release, memory_scope_device);
}

inline uint xe_mbox_is_poisoned(global uint* epoch_buf) {
    volatile global atomic_uint* ap = (volatile global atomic_uint*)(epoch_buf + 48);
    return atomic_load_explicit(ap, memory_order_acquire, memory_scope_device);
}

inline void xe_mbox_publish_flag(volatile global uint* flag_ptr, const uint ep, const int posted_flag) {
    if (posted_flag) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
        flag_ptr[0] = ep;
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
    } else {
        volatile global atomic_uint* af = (volatile global atomic_uint*)flag_ptr;
        atomic_store_explicit(af, ep, memory_order_release, memory_scope_all_svm_devices);
    }
}

inline int xe_mbox_poll_flag(volatile global uint* flag_ptr, const uint ep, const int poll_mode) {
    uint spins = 0u;
    if (poll_mode == 0) {
        volatile global atomic_uint* af = (volatile global atomic_uint*)flag_ptr;
        while ((int)(atomic_load_explicit(af, memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins > XE_MBOX_SPIN_LIMIT) return 1;
        }
    } else {
        for (;;) {
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
            if ((int)(flag_ptr[0] - ep) >= 0) break;
            if (++spins > XE_MBOX_SPIN_LIMIT) return 1;
        }
    }
    return 0;
}

inline uint4 xe_mbox_pack_bf16_u4(global const ushort* src, const long base, const long row_end) {
    global const ushort* p = src + base;
    if (base + 8L <= row_end && ((((uintptr_t)p) & (uintptr_t)15u) == (uintptr_t)0u)) {
        const ushort8 v = vload8(0, p);
        return as_uint4(v);
    }
    ushort lane_vals[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        lane_vals[j] = (base + (long)j < row_end) ? src[base + (long)j] : (ushort)0u;
    }
    return (uint4)(
        (uint)lane_vals[0] | ((uint)lane_vals[1] << 16),
        (uint)lane_vals[2] | ((uint)lane_vals[3] << 16),
        (uint)lane_vals[4] | ((uint)lane_vals[5] << 16),
        (uint)lane_vals[6] | ((uint)lane_vals[7] << 16));
}

inline void xe_mbox_store_bf16_u8(global ushort* dst, const long elem_base, const long row_end,
                                  const ushort8 out_bf16) {
    global ushort* p = dst + elem_base;
    if (elem_base + 8L <= row_end && ((((uintptr_t)p) & (uintptr_t)15u) == (uintptr_t)0u)) {
        vstore8(out_bf16, 0, p);
    } else {
        const ushort vals[8] = {
            out_bf16.s0, out_bf16.s1, out_bf16.s2, out_bf16.s3,
            out_bf16.s4, out_bf16.s5, out_bf16.s6, out_bf16.s7
        };
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (elem_base + (long)j < row_end) dst[elem_base + (long)j] = vals[j];
        }
    }
}

inline uint4 xe_mbox_pack_i32_u4(global const int* src, const long base, const long seg_end) {
    global const int* p = src + base;
    if (base + 4L <= seg_end && ((((uintptr_t)p) & (uintptr_t)15u) == (uintptr_t)0u)) {
        const int4 v = vload4(0, p);
        return as_uint4(v);
    }
    uint w0 = (base + 0L < seg_end) ? as_uint(src[base + 0L]) : 0u;
    uint w1 = (base + 1L < seg_end) ? as_uint(src[base + 1L]) : 0u;
    uint w2 = (base + 2L < seg_end) ? as_uint(src[base + 2L]) : 0u;
    uint w3 = (base + 3L < seg_end) ? as_uint(src[base + 3L]) : 0u;
    return (uint4)(w0, w1, w2, w3);
}

// =========================================================================
// 1. Split-Phase Producer: SLM-Packed 64B-Coalesced Posted BF16 Push (N=2..8)
//    Grid: (M, 1, 1), Local: (64..256, 1, 1), SIMD16
//    - Stages up to 16 cachelines (64 x uint4 = 1024 B) in SLM per pass,
//      zero-padding any tail beyond H to an exact 64B cacheline boundary.
//    - Issues coalesced 64B uint4 posted writes into each destination mailbox
//      (peer VRAM or Host-USM WC). Zero spin-wait inside the producer.
//    - Last WG to complete flushes with memory_scope_all_svm_devices and
//      publishes the monotonic epoch flag.
//    - Host contract: pair immediately with xe_p2p_poll_reduce_bf16_n on the
//      same in-order command queue so double-buffered slots (ep & 1) never race.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xe_p2p_push_bf16_64b(
    global const ushort* restrict src,             // [M, H] local BF16 partial
    global const ulong*  restrict peer_mailboxes,  // [tp] USM ptrs to [2 * tp * slot_stride_u4] uint4
    global const ulong*  restrict peer_flags,      // [tp] USM ptrs to [tp * flag_stride_u32] uint
    global uint*         restrict my_epoch,        // [0]=epoch, [16]=WG arrival counter, [48]=poison
    const int rank,
    const int tp,
    const int H,
    const int slot_stride_u4,                      // multiple of 4 (64B aligned)
    const int row_stride_u4,                       // multiple of 4 (>= ((H+31)>>5)<<2)
    const int flag_stride_u32,                     // e.g. 16 (64B) or 32 (128B)
    const int posted_flag,                         // 1 = posted MWr + release fences; 0 = atomic_store
    const int push_self                            // 1 = also push to own slot (Host-USM slab)
) {
    const int m   = (int)get_group_id(0);
    const int nwg = (int)get_num_groups(0);
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);

    local uint  ep_slm;
    local int   bail_slm;
    local uint4 slm_pack[XE_MBOX_SLM_U4];

    if (lid == 0) {
        if (xe_mbox_is_poisoned(my_epoch) != 0u) {
            bail_slm = 1;
            ep_slm = 0u;
        } else {
            bail_slm = 0;
            ep_slm = my_epoch[0] + 1u;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (bail_slm) return;

    const uint ep       = ep_slm;
    const uint buf_slot = ep & 1u;

    const int  n_vec64  = ((H + 31) >> 5) << 2;    // exact multiple of 4 uint4s (64B cachelines)
    const long row_base = (long)m * (long)H;
    const long row_end  = row_base + (long)H;
    const long dst_u4   = ((long)(buf_slot * (uint)tp + (uint)rank)) * (long)slot_stride_u4
                        + (long)m * (long)row_stride_u4;

    for (int v0 = 0; v0 < n_vec64; v0 += XE_MBOX_SLM_U4) {
        const int tile_v = min(XE_MBOX_SLM_U4, n_vec64 - v0);
        for (int i = lid; i < tile_v; i += lsz) {
            const long elem_off = row_base + (long)((v0 + i) << 3);
            slm_pack[i] = xe_mbox_pack_bf16_u4(src, elem_off, row_end);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int dst = 0; dst < tp; ++dst) {
            if (dst == rank && !push_self) continue;
            global uint4* pdst = ((global uint4*)(uintptr_t)peer_mailboxes[dst]) + dst_u4 + (long)v0;
            for (int i = lid; i < tile_v; i += lsz) {
                pdst[i] = slm_pack[i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* cnt = (volatile global atomic_uint*)(my_epoch + 16);
        const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == nwg - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
            my_epoch[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
            for (int dst = 0; dst < tp; ++dst) {
                if (dst == rank && !push_self) continue;
                volatile global uint* pf = ((volatile global uint*)(uintptr_t)peer_flags[dst])
                                         + (long)rank * (long)flag_stride_u32;
                xe_mbox_publish_flag(pf, ep, posted_flag);
            }
        }
    }
}

// =========================================================================
// 2. Split-Phase Consumer: Epoch Poll + Deterministic Ascending-Rank FP32
//    Reduction -> BF16 RNE for N = 2..8 Ranks (0 ULP / ndiff = 0)
//    Grid: (M, 1, 1), Local: (64..256, 1, 1), SIMD16
//    - Polls local VRAM or Host-USM flags (ZERO P2P reads!).
//    - Sums partials strictly in ascending rank order r = 0..tp-1 in FP32,
//      matching production qwen4_tp_ar_small_rows_bf16 bit-for-bit across
//      P2P vs Host-USM and independent of packet arrival order.
//    - Supports in-place dst == local_src (no `restrict` between dst & local_src).
//    - On timeout: records atomic error bit, sets sticky epoch poison [48]=1,
//      joins done-arrival counter cleanly (zero stuck counters, zero silent
//      epoch advance), and fails closed on subsequent launches until host reset.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xe_p2p_poll_reduce_bf16_n(
    global ushort*                dst,             // [M, H] reduced BF16 output (may alias local_src)
    global const ushort*          local_src,       // [M, H] local partial (used when read_self == 0)
    global const uint4*  restrict my_mailbox,      // [2 * tp * slot_stride_u4] local/host receive slab
    volatile global uint*         my_flags,        // [tp * flag_stride_u32] local/host flag lines
    global uint*         restrict consumer_epoch,  // [0]=epoch, [16]=WG arrival counter, [48]=poison
    global uint*         restrict err_flag,        // [1] atomic OR error bits (1=timeout, 2=poisoned)
    const int rank,
    const int tp,
    const int H,
    const int slot_stride_u4,
    const int row_stride_u4,
    const int flag_stride_u32,
    const int read_self_from_mailbox,              // 0 = read local_src for r==rank; 1 = read my_mailbox
    const int poll_mode                            // 0 = atomic acquire (P2P VRAM); 1 = fence+volatile (Host-USM)
) {
    const int m   = (int)get_group_id(0);
    const int nwg = (int)get_num_groups(0);
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);

    local uint ep_slm;
    local int  bail_slm;
    local int  pre_poison_slm;

    if (lid == 0) {
        if (xe_mbox_is_poisoned(consumer_epoch) != 0u) {
            xe_mbox_record_err(err_flag, XE_MBOX_ERR_POISONED);
            pre_poison_slm = 1;
            bail_slm = 1;
            ep_slm = 0u;
        } else {
            pre_poison_slm = 0;
            const uint ep = consumer_epoch[0] + 1u;
            ep_slm = ep;
            int bail = 0;
            for (int src_r = 0; src_r < tp && !bail; ++src_r) {
                if (src_r == rank && !read_self_from_mailbox) continue;
                volatile global uint* pf = my_flags + (long)src_r * (long)flag_stride_u32;
                if (xe_mbox_poll_flag(pf, ep, poll_mode)) {
                    xe_mbox_record_err(err_flag, XE_MBOX_ERR_TIMEOUT);
                    xe_mbox_set_poison(consumer_epoch);
                    bail = 1;
                }
            }
            bail_slm = bail;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (pre_poison_slm) return;

    const uint ep = ep_slm;
    if (!bail_slm) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

        const uint buf_slot    = ep & 1u;
        const long slot_base   = (long)(buf_slot * (uint)tp) * (long)slot_stride_u4;
        const long row_u4_off  = (long)m * (long)row_stride_u4;
        const long row_base    = (long)m * (long)H;
        const long row_end     = row_base + (long)H;
        const int  n_vec       = (H + 7) >> 3;

        for (int v = lid; v < n_vec; v += lsz) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

            // Deterministic ascending rank order 0..tp-1 (0 ULP invariant).
            for (int r = 0; r < tp; ++r) {
                uint4 x;
                if (r == rank && !read_self_from_mailbox) {
                    x = xe_mbox_pack_bf16_u4(local_src, row_base + (long)(v << 3), row_end);
                } else {
                    const long off = slot_base + (long)r * (long)slot_stride_u4 + row_u4_off + (long)v;
                    x = my_mailbox[off];
                }
                s0 += xe2_bf16_to_f32((ushort)(x.x & 0xFFFFu));
                s1 += xe2_bf16_to_f32((ushort)(x.x >> 16));
                s2 += xe2_bf16_to_f32((ushort)(x.y & 0xFFFFu));
                s3 += xe2_bf16_to_f32((ushort)(x.y >> 16));
                s4 += xe2_bf16_to_f32((ushort)(x.z & 0xFFFFu));
                s5 += xe2_bf16_to_f32((ushort)(x.z >> 16));
                s6 += xe2_bf16_to_f32((ushort)(x.w & 0xFFFFu));
                s7 += xe2_bf16_to_f32((ushort)(x.w >> 16));
            }

            const ushort8 out_bf16 = (ushort8)(
                xe2_f32_to_bf16_rne(s0), xe2_f32_to_bf16_rne(s1),
                xe2_f32_to_bf16_rne(s2), xe2_f32_to_bf16_rne(s3),
                xe2_f32_to_bf16_rne(s4), xe2_f32_to_bf16_rne(s5),
                xe2_f32_to_bf16_rne(s6), xe2_f32_to_bf16_rne(s7));

            xe_mbox_store_bf16_u8(dst, row_base + (long)(v << 3), row_end, out_bf16);
        }
    }

    // Every WG that entered unpoisoned joins the done counter so counters never leak.
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        volatile global atomic_uint* cnt = (volatile global atomic_uint*)(consumer_epoch + 16);
        const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == nwg - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
            if (xe_mbox_is_poisoned(consumer_epoch) == 0u) {
                consumer_epoch[0] = ep;
            }
        }
    }
}

// =========================================================================
// 3. Standalone Deterministic Ascending-Rank BF16 Reduction (N = 2..8 Ranks)
//    Grid: (M, 1, 1), Local: (64..256, 1, 1), SIMD16
//    - Used after host/BCS peer-copy barriers (exact same ascending-rank FP32
//      sum -> BF16 RNE as xe_p2p_poll_reduce_bf16_n; 0 ULP / ndiff = 0).
//    - Reads peer rank r from peer_slab[r * peer_slot_elems + m * H ..] so
//      apples-to-apples BCS copy + reduce benchmarks need zero extra copies.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xe_p2p_reduce_bf16_n(
    global ushort*                dst,             // [M, H] reduced BF16 output (may alias local_src)
    global const ushort*          local_src,       // [M, H] local partial (used when read_self == 0)
    global const ushort* restrict peer_slab,       // [tp * peer_slot_elems] BF16 peer copy slab
    const int rank,
    const int tp,
    const int H,
    const int peer_slot_elems,                     // >= M * H (BF16 elements per rank slot)
    const int read_self_from_slab                  // 0 = read local_src for r==rank; 1 = read peer_slab
) {
    const int m   = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);

    const long row_base = (long)m * (long)H;
    const long row_end  = row_base + (long)H;
    const int  n_vec    = (H + 7) >> 3;

    for (int v = lid; v < n_vec; v += lsz) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

        for (int r = 0; r < tp; ++r) {
            uint4 x;
            if (r == rank && !read_self_from_slab) {
                x = xe_mbox_pack_bf16_u4(local_src, row_base + (long)(v << 3), row_end);
            } else {
                const long r_row_base = (long)r * (long)peer_slot_elems + row_base;
                const long r_row_end  = r_row_base + (long)H;
                x = xe_mbox_pack_bf16_u4(peer_slab, r_row_base + (long)(v << 3), r_row_end);
            }
            s0 += xe2_bf16_to_f32((ushort)(x.x & 0xFFFFu));
            s1 += xe2_bf16_to_f32((ushort)(x.x >> 16));
            s2 += xe2_bf16_to_f32((ushort)(x.y & 0xFFFFu));
            s3 += xe2_bf16_to_f32((ushort)(x.y >> 16));
            s4 += xe2_bf16_to_f32((ushort)(x.z & 0xFFFFu));
            s5 += xe2_bf16_to_f32((ushort)(x.z >> 16));
            s6 += xe2_bf16_to_f32((ushort)(x.w & 0xFFFFu));
            s7 += xe2_bf16_to_f32((ushort)(x.w >> 16));
        }

        const ushort8 out_bf16 = (ushort8)(
            xe2_f32_to_bf16_rne(s0), xe2_f32_to_bf16_rne(s1),
            xe2_f32_to_bf16_rne(s2), xe2_f32_to_bf16_rne(s3),
            xe2_f32_to_bf16_rne(s4), xe2_f32_to_bf16_rne(s5),
            xe2_f32_to_bf16_rne(s6), xe2_f32_to_bf16_rne(s7));

        xe_mbox_store_bf16_u8(dst, row_base + (long)(v << 3), row_end, out_bf16);
    }
}

// =========================================================================
// 4. EXPERIMENTAL Integer/Fixed-Point-Only Ring Reduce-Scatter Step (N = 2..8)
//    NOT a BF16 TP AllReduce replacement (for BF16 ndiff=0 use kernels 1+2).
//    Grid: (1..XE_MBOX_RING_MAX_CO_RESIDENT_WGS, 1, 1), Local: (64..256, 1, 1), SIMD16
//    - Fails closed (err_flag |= 4u, poison=1) if nwg > XE_MBOX_RING_MAX_CO_RESIDENT_WGS
//      so non-co-resident grids can NEVER deadlock.
//    - Alignment-safe vload4/vstore4 with automatic scalar fallback for odd-TP
//      chunk offsets (e.g. tp=3, total=2048 -> start=683).
//    - Step s in [0, N-2]:
//        send_chunk = (rank - s + N) % N
//        recv_chunk = (rank - s - 1 + N) % N
//      Writes accum_buf[recv] = local_in[recv] + incoming (chain reduction).
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xe_p2p_ring_rs_i32(
    global const int*    restrict local_in,        // [total_elems] INT32 local input
    global int*          restrict accum_buf,       // [total_elems] INT32 running reduction buffer
    global uint4*        restrict next_mailbox,    // [2 * max_chunk_u4] 64B-aligned dst mailbox on next rank
    volatile global uint*         next_flag,       // [1] flag cacheline on next rank
    global const uint4*  restrict my_mailbox,      // [2 * max_chunk_u4] 64B-aligned local receive mailbox
    volatile global uint*         my_flag,         // [1] local flag cacheline from prev rank
    global uint*         restrict my_epoch,        // [0]=epoch, [16]=push_cnt, [32]=done_cnt, [48]=poison
    global uint*         restrict err_flag,        // [1] atomic OR error bits (1=timeout, 2=poison, 4=grid_cap)
    const int send_off,
    const int send_elems,
    const int recv_off,
    const int recv_elems,
    const int step,                                // 0 = push local_in; >0 = push accum_buf
    const int max_chunk_u4,                        // multiple of 4 (64B aligned)
    const int posted_flag,
    const int poll_mode
) {
    const int wg  = (int)get_group_id(0);
    const int nwg = (int)get_num_groups(0);
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);

    local uint  ep_slm;
    local int   bail_slm;
    local int   pre_abort_slm;
    local uint4 slm_pack[XE_MBOX_SLM_U4];

    if (lid == 0) {
        if (nwg > XE_MBOX_RING_MAX_CO_RESIDENT_WGS) {
            xe_mbox_record_err(err_flag, XE_MBOX_ERR_GRID_CAP);
            xe_mbox_set_poison(my_epoch);
            pre_abort_slm = 1;
            ep_slm = 0u;
        } else if (xe_mbox_is_poisoned(my_epoch) != 0u) {
            xe_mbox_record_err(err_flag, XE_MBOX_ERR_POISONED);
            pre_abort_slm = 1;
            ep_slm = 0u;
        } else {
            pre_abort_slm = 0;
            ep_slm = my_epoch[0] + 1u;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (pre_abort_slm) return;

    const uint ep       = ep_slm;
    const uint buf_slot = ep & 1u;
    const long slot_off = (long)buf_slot * (long)max_chunk_u4;

    // 1. SLM-packed 64B-coalesced push of send_chunk to next rank's mailbox.
    const int  send_u4   = ((send_elems + 15) >> 4) << 2; // multiple of 4 uint4s (64B cachelines)
    const long send_end  = (long)send_off + (long)send_elems;
    const global int* push_src = (step == 0) ? local_in : (global const int*)accum_buf;

    for (int v0 = wg * XE_MBOX_SLM_U4; v0 < send_u4; v0 += nwg * XE_MBOX_SLM_U4) {
        const int tile_v = min(XE_MBOX_SLM_U4, send_u4 - v0);
        for (int i = lid; i < tile_v; i += lsz) {
            const long elem_off = (long)send_off + (long)((v0 + i) << 2);
            slm_pack[i] = xe_mbox_pack_i32_u4(push_src, elem_off, send_end);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        global uint4* pdst = next_mailbox + slot_off + (long)v0;
        for (int i = lid; i < tile_v; i += lsz) {
            pdst[i] = slm_pack[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 2. Release stores, count WG arrival, last WG publishes next_flag; every WG polls my_flag.
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* pcnt = (volatile global atomic_uint*)(my_epoch + 16);
        const uint old = atomic_fetch_add_explicit(pcnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == nwg - 1) {
            atomic_store_explicit(pcnt, 0u, memory_order_relaxed, memory_scope_device);
            xe_mbox_publish_flag(next_flag, ep, posted_flag);
        }
        int bail = xe_mbox_poll_flag(my_flag, ep, poll_mode);
        if (bail) {
            xe_mbox_record_err(err_flag, XE_MBOX_ERR_TIMEOUT);
            xe_mbox_set_poison(my_epoch);
        }
        bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!bail_slm) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

        // 3. Exact INT32 associative accumulation: accum_buf[recv] = local_in[recv] + incoming.
        const int  recv_u4  = (recv_elems + 3) >> 2;
        const long recv_end = (long)recv_off + (long)recv_elems;
        const global uint4* psrc = my_mailbox + slot_off;

        for (int v = wg * lsz + lid; v < recv_u4; v += nwg * lsz) {
            const int4 inc = as_int4(psrc[v]);
            const long elem_base = (long)recv_off + (long)(v << 2);
            global const int* ploc = local_in + elem_base;
            global int* pacc = accum_buf + elem_base;
            if (elem_base + 4L <= recv_end &&
                ((((uintptr_t)ploc) & (uintptr_t)15u) == (uintptr_t)0u) &&
                ((((uintptr_t)pacc) & (uintptr_t)15u) == (uintptr_t)0u)) {
                const int4 loc = vload4(0, ploc);
                vstore4(loc + inc, 0, pacc);
            } else {
                const int inc_a[4] = {inc.x, inc.y, inc.z, inc.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (elem_base + (long)j < recv_end) {
                        accum_buf[elem_base + (long)j] = local_in[elem_base + (long)j] + inc_a[j];
                    }
                }
            }
        }
    }

    // All un-aborted WGs join done_cnt so counters never leak; epoch advances only if unpoisoned.
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        volatile global atomic_uint* dcnt = (volatile global atomic_uint*)(my_epoch + 32);
        const uint old = atomic_fetch_add_explicit(dcnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == nwg - 1) {
            atomic_store_explicit(dcnt, 0u, memory_order_relaxed, memory_scope_device);
            if (xe_mbox_is_poisoned(my_epoch) == 0u) {
                my_epoch[0] = ep;
            }
        }
    }
}

// =========================================================================
// 5. EXPERIMENTAL Integer/Fixed-Point-Only Ring All-Gather Step (N = 2..8)
//    NOT a BF16 TP AllReduce replacement (for BF16 ndiff=0 use kernels 1+2).
//    Grid: (1..XE_MBOX_RING_MAX_CO_RESIDENT_WGS, 1, 1), Local: (64..256, 1, 1), SIMD16
//    - Fails closed (err_flag |= 4u, poison=1) if nwg > XE_MBOX_RING_MAX_CO_RESIDENT_WGS.
//    - Alignment-safe vload4/vstore4 with automatic scalar fallback for odd-TP chunks.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xe_p2p_ring_ag_i32(
    global int*          restrict buf,             // [total_elems] INT32 in-place all-gather buffer
    global uint4*        restrict next_mailbox,    // [2 * max_chunk_u4] 64B-aligned dst mailbox on next rank
    volatile global uint*         next_flag,       // [1] flag cacheline on next rank
    global const uint4*  restrict my_mailbox,      // [2 * max_chunk_u4] 64B-aligned local receive mailbox
    volatile global uint*         my_flag,         // [1] local flag cacheline from prev rank
    global uint*         restrict my_epoch,        // [0]=epoch, [16]=push_cnt, [32]=done_cnt, [48]=poison
    global uint*         restrict err_flag,        // [1] atomic OR error bits (1=timeout, 2=poison, 4=grid_cap)
    const int send_off,
    const int send_elems,
    const int recv_off,
    const int recv_elems,
    const int max_chunk_u4,                        // multiple of 4 (64B aligned)
    const int posted_flag,
    const int poll_mode
) {
    const int wg  = (int)get_group_id(0);
    const int nwg = (int)get_num_groups(0);
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);

    local uint  ep_slm;
    local int   bail_slm;
    local int   pre_abort_slm;
    local uint4 slm_pack[XE_MBOX_SLM_U4];

    if (lid == 0) {
        if (nwg > XE_MBOX_RING_MAX_CO_RESIDENT_WGS) {
            xe_mbox_record_err(err_flag, XE_MBOX_ERR_GRID_CAP);
            xe_mbox_set_poison(my_epoch);
            pre_abort_slm = 1;
            ep_slm = 0u;
        } else if (xe_mbox_is_poisoned(my_epoch) != 0u) {
            xe_mbox_record_err(err_flag, XE_MBOX_ERR_POISONED);
            pre_abort_slm = 1;
            ep_slm = 0u;
        } else {
            pre_abort_slm = 0;
            ep_slm = my_epoch[0] + 1u;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (pre_abort_slm) return;

    const uint ep       = ep_slm;
    const uint buf_slot = ep & 1u;
    const long slot_off = (long)buf_slot * (long)max_chunk_u4;

    // 1. SLM-packed 64B-coalesced push of buf[send] to next rank's mailbox.
    const int  send_u4  = ((send_elems + 15) >> 4) << 2;
    const long send_end = (long)send_off + (long)send_elems;

    for (int v0 = wg * XE_MBOX_SLM_U4; v0 < send_u4; v0 += nwg * XE_MBOX_SLM_U4) {
        const int tile_v = min(XE_MBOX_SLM_U4, send_u4 - v0);
        for (int i = lid; i < tile_v; i += lsz) {
            const long elem_off = (long)send_off + (long)((v0 + i) << 2);
            slm_pack[i] = xe_mbox_pack_i32_u4((global const int*)buf, elem_off, send_end);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        global uint4* pdst = next_mailbox + slot_off + (long)v0;
        for (int i = lid; i < tile_v; i += lsz) {
            pdst[i] = slm_pack[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 2. Release stores, publish epoch to next rank, poll prev rank's epoch.
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* pcnt = (volatile global atomic_uint*)(my_epoch + 16);
        const uint old = atomic_fetch_add_explicit(pcnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == nwg - 1) {
            atomic_store_explicit(pcnt, 0u, memory_order_relaxed, memory_scope_device);
            xe_mbox_publish_flag(next_flag, ep, posted_flag);
        }
        int bail = xe_mbox_poll_flag(my_flag, ep, poll_mode);
        if (bail) {
            xe_mbox_record_err(err_flag, XE_MBOX_ERR_TIMEOUT);
            xe_mbox_set_poison(my_epoch);
        }
        bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!bail_slm) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

        // 3. Copy received chunk into buf[recv].
        const int  recv_u4  = (recv_elems + 3) >> 2;
        const long recv_end = (long)recv_off + (long)recv_elems;
        const global uint4* psrc = my_mailbox + slot_off;

        for (int v = wg * lsz + lid; v < recv_u4; v += nwg * lsz) {
            const int4 inc = as_int4(psrc[v]);
            const long elem_base = (long)recv_off + (long)(v << 2);
            global int* pbuf = buf + elem_base;
            if (elem_base + 4L <= recv_end && ((((uintptr_t)pbuf) & (uintptr_t)15u) == (uintptr_t)0u)) {
                vstore4(inc, 0, pbuf);
            } else {
                const int inc_a[4] = {inc.x, inc.y, inc.z, inc.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (elem_base + (long)j < recv_end) {
                        buf[elem_base + (long)j] = inc_a[j];
                    }
                }
            }
        }
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        volatile global atomic_uint* dcnt = (volatile global atomic_uint*)(my_epoch + 32);
        const uint old = atomic_fetch_add_explicit(dcnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == nwg - 1) {
            atomic_store_explicit(dcnt, 0u, memory_order_relaxed, memory_scope_device);
            if (xe_mbox_is_poisoned(my_epoch) == 0u) {
                my_epoch[0] = ep;
            }
        }
    }
}
