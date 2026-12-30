// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Shared tensor-parallel collective geometry, 64B-coalesced mailbox/ring sizing,
// and arbitrary N = 1..8 odd-GPU / heterogeneous-VRAM partitioning (#436).
//
// Every TP rank exchanges partials either through a double-buffered 64B-aligned
// posted-P2P / Host-USM mailbox (`kernels/xe_p2p_mailbox.cl`) or legacy recv slab
// (`2 * tp * slot_stride` elements). The kernels sum in exact ascending rank order
// 0..tp-1 (or exact-associative INT32 ring) for arbitrary tp in 1..8, guaranteeing
// 0 ULP parity independent of arrival order.
//
// No GPU needed. Tested by tests/test_tp_collective_cpu.cpp and
// tests/test_ngpu_mailbox_and_uneven_tp_cpu.cpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int kMaxTpRanks = 8;

// Public live-engine TP admission stays fail-closed on {1, 2, 4} until engines consume TpShardPlan.
inline constexpr bool tp_size_supported(int tp) noexcept { return tp == 1 || tp == 2 || tp == 4; }

// Arbitrary N = 1..8 world-size predicate for TpShardPlan, 64B mailbox, and ring collective planners.
inline constexpr bool tp_plan_world_size_supported(int n) noexcept { return n >= 1 && n <= kMaxTpRanks; }

// Host-USM flag layout shared with qwen4_tp_barrier_host / q4_tp_host_signal_and_wait:
//   h_flags[((rank * 64) + slot_id) * 32]
inline constexpr int kTpHFlagsPerRank = 64;
inline constexpr int kTpHFlagStrideU32 = 32;
inline constexpr int kTpHFlagBytes = 128; // one cache line per flag slot

// 64B-coalesced posted-P2P / Host-USM mailbox alignment invariants (Issue #107 immune).
inline constexpr int kTpMailboxCachelineBytes = 64;
inline constexpr int kTpMailboxVecBytes = 16; // sizeof(uint4)
inline constexpr int kTpMailboxU4PerCacheline = kTpMailboxCachelineBytes / kTpMailboxVecBytes; // 4
inline constexpr int kTpMailboxBf16PerCacheline = kTpMailboxCachelineBytes / 2;               // 32
inline constexpr int kTpMailboxI32PerCacheline = kTpMailboxCachelineBytes / 4;                // 16
inline constexpr int kTpMailboxFlagStrideU32 = 32;                                            // 128 B isolated line
inline constexpr int kTpMailboxEpochBytes = 256; // [0]=epoch, [16]=push/done_cnt, [32]=ring_done_cnt, [48]=poison
inline constexpr int kTpMailboxDecodeMaxRows = 16; // M = 1..16 small-payload decode mailbox AR
inline constexpr int kTpRingMaxCoResidentWgs = 16; // matches XE_MBOX_RING_MAX_CO_RESIDENT_WGS
inline constexpr uint32_t kTpMailboxErrTimeout = 1u;
inline constexpr uint32_t kTpMailboxErrPoisoned = 2u;
inline constexpr uint32_t kTpMailboxErrGridCap = 4u;

// Exact host-side mirror of kernels/xe_p2p_mailbox.cl vector alignment guards.
inline constexpr bool tp_mailbox_bf16_vec8_aligned(uintptr_t base_addr, int64_t elem_index, int64_t row_end) noexcept {
    return (elem_index + 8 <= row_end) && (((base_addr + static_cast<uintptr_t>(elem_index) * 2u) & 15u) == 0u);
}

inline constexpr bool tp_mailbox_i32_vec4_aligned(uintptr_t base_addr, int64_t elem_index, int64_t seg_end) noexcept {
    return (elem_index + 4 <= seg_end) && (((base_addr + static_cast<uintptr_t>(elem_index) * 4u) & 15u) == 0u);
}

// Fail-closed host launch guard for experimental INT32 ring kernels (prevents non-co-resident deadlock).
inline void tp_ring_validate_launch(int tp, int nwg, int local_size) {
    if (!tp_plan_world_size_supported(tp) || tp < 2) {
        throw std::invalid_argument("Fail-closed: ring collective requires tp in 2..8 (got " + std::to_string(tp) + ")");
    }
    if (nwg < 1 || nwg > kTpRingMaxCoResidentWgs) {
        throw std::invalid_argument("Fail-closed: ring nwg (" + std::to_string(nwg) +
                                    ") must be in 1.." + std::to_string(kTpRingMaxCoResidentWgs) + " for co-residency");
    }
    if (local_size <= 0 || (local_size % 16) != 0 || local_size > 256) {
        throw std::invalid_argument("Fail-closed: ring local_size (" + std::to_string(local_size) +
                                    ") must be a multiple of 16 in 16..256");
    }
}

struct TpCollectiveLayout {
    int tp = 1;
    int64_t slot_stride_elems = 0; // max_batch * hidden_size
    int64_t recv_elems = 0;        // 2 epochs * tp ranks * slot_stride
    int64_t recv_host_bytes = 0;   // BF16
    int64_t device_flag_words = 0; // one uint32 flag per rank
    int64_t host_flags_bytes = 0;  // tp * 64 slots * 128 B
    int64_t ag_stride_elems = 0;   // one all-gather slot: max_batch * hc_dim
    int64_t ag_host_bytes = 0;     // 2 double-buffered all-gather slots

    bool valid() const noexcept {
        return tp_size_supported(tp) && slot_stride_elems >= 0 && ag_stride_elems >= 0 &&
               recv_elems == 2 * (int64_t)tp * slot_stride_elems &&
               recv_host_bytes == recv_elems * 2 &&
               device_flag_words == tp &&
               host_flags_bytes == (int64_t)tp * kTpHFlagsPerRank * kTpHFlagBytes &&
               ag_host_bytes == 2 * ag_stride_elems * 2;
    }
};

inline TpCollectiveLayout tp_collective_layout(int tp, int64_t slot_stride_elems, int64_t max_batch,
                                                int64_t hc_dim_elems) {
    if (!tp_size_supported(tp)) {
        throw std::invalid_argument("Fail-closed: --tp must be 1, 2 or 4 (got " + std::to_string(tp) + ")");
    }
    if (slot_stride_elems < 0 || max_batch < 0 || hc_dim_elems < 0) {
        throw std::invalid_argument("Fail-closed: TP collective dimensions must be non-negative");
    }
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    auto mul = [&](int64_t a, int64_t b, const char* what) {
        if (a != 0 && b > kMax / a) {
            throw std::invalid_argument(std::string("Fail-closed: TP collective size overflow in ") + what);
        }
        return a * b;
    };
    if (mul(max_batch, hc_dim_elems, "all-gather slot") > kMax / 4) {
        throw std::invalid_argument("Fail-closed: TP collective size overflow in all-gather bytes");
    }
    TpCollectiveLayout lay;
    lay.tp = tp;
    lay.slot_stride_elems = slot_stride_elems;
    lay.recv_elems = mul(mul(2, tp, "recv epochs"), slot_stride_elems, "recv elements");
    lay.recv_host_bytes = mul(lay.recv_elems, 2, "recv bytes");
    lay.device_flag_words = tp;
    lay.host_flags_bytes = mul(mul((int64_t)tp, (int64_t)kTpHFlagsPerRank, "host flags"),
                               (int64_t)kTpHFlagBytes, "host flag bytes");
    lay.ag_stride_elems = mul(max_batch, hc_dim_elems, "all-gather slot");
    lay.ag_host_bytes = mul(lay.ag_stride_elems, 4, "all-gather bytes");
    return lay;
}

// 64B-aligned mailbox and experimental INT32 ring buffer geometry matching kernels/xe_p2p_mailbox.cl.
struct TpMailboxLayout {
    int tp = 1;
    int max_batch = 0;
    int hidden_size = 0;
    int row_stride_u4 = 0;       // exact multiple of 4 uint4s (64 B)
    int slot_stride_u4 = 0;      // max_batch * row_stride_u4 (multiple of 4 uint4s)
    int64_t mailbox_u4 = 0;      // 2 * tp * slot_stride_u4
    int64_t mailbox_bytes = 0;   // mailbox_u4 * 16
    int flag_stride_u32 = kTpMailboxFlagStrideU32;
    int64_t flag_bytes = 0;      // tp * flag_stride_u32 * 4
    int64_t epoch_bytes = kTpMailboxEpochBytes;
    int ring_max_chunk_elems = 0;
    int ring_max_chunk_u4 = 0;   // exact multiple of 4 uint4s (64 B)
    int64_t ring_mailbox_bytes = 0; // 2 * ring_max_chunk_u4 * 16

    bool valid() const noexcept {
        return tp_plan_world_size_supported(tp) && max_batch >= 0 && hidden_size >= 0 &&
               (row_stride_u4 % kTpMailboxU4PerCacheline == 0) &&
               (slot_stride_u4 % kTpMailboxU4PerCacheline == 0) &&
               (ring_max_chunk_u4 % kTpMailboxU4PerCacheline == 0) &&
               ((mailbox_bytes % kTpMailboxCachelineBytes) == 0) &&
               ((ring_mailbox_bytes % kTpMailboxCachelineBytes) == 0) &&
               mailbox_u4 == 2LL * (int64_t)tp * (int64_t)slot_stride_u4 &&
               mailbox_bytes == mailbox_u4 * kTpMailboxVecBytes &&
               flag_bytes == (int64_t)tp * (int64_t)flag_stride_u32 * 4LL &&
               ring_mailbox_bytes == 2LL * (int64_t)ring_max_chunk_u4 * kTpMailboxVecBytes;
    }
};

// Reusable per-rank device/host state for the 64B-coalesced decode AllReduce mailbox.
struct TpMailboxRankState {
    bool  enabled    = false;
    TpMailboxLayout lay{};
    int   max_rows   = 0;
    void* d_mbox     = nullptr; // [2 * tp * slot_stride_u4] uint4
    void* d_flags    = nullptr; // [tp * 32] uint32 (128B-isolated lines)
    void* d_push_ep  = nullptr; // [256 B] producer epoch + arrival + poison
    void* d_poll_ep  = nullptr; // [256 B] consumer epoch + arrival + poison
    void* d_peer_bufs  = nullptr; // [tp] uint64_t peer/host mailbox ptrs
    void* d_peer_flags = nullptr; // [tp] uint64_t peer/host flag ptrs
    void* my_buf     = nullptr; // non-owning: d_mbox (P2P) or shared host slab
    void* my_flags   = nullptr; // non-owning: d_flags (P2P) or shared host flags
};

// Pure TP fused-HC-allreduce decision helper shared by Qwen4Engine single-slot & multi-slot paths.
// When the 64B-coalesced mailbox is enabled and active for M (default ON; rollback via XE_DISABLE_P2P_MAILBOX=1),
// fused HC+AR must stay disabled so enqueue_tp_allreduce runs the 64B mailbox on every TP layer.
// When mbox_enabled is false (e.g. XE_DISABLE_P2P_MAILBOX=1), legacy fused-AR policy is restored verbatim.
inline constexpr bool q4_should_fuse_tp_ar(bool p2p,
                                           bool has_hc_i8,
                                           bool no_fused_env,
                                           bool mbox_enabled,
                                           int tp_size = 2,
                                           int M = 1,
                                           int ar_max_m = 8,
                                           bool force_fused_ar_m8 = true,
                                           bool force_host_fused_ar = false,
                                           bool allow_host_fused_m2_plus = true) noexcept {
    if (mbox_enabled || no_fused_env || !has_hc_i8 || tp_size <= 1) return false;
    if (p2p) {
        return M == 1 || (force_fused_ar_m8 && M <= ar_max_m);
    }
    return (force_host_fused_ar && M <= ar_max_m) ||
           (allow_host_fused_m2_plus && M >= 2 && M <= ar_max_m);
}

inline TpMailboxLayout tp_mailbox_layout(int tp, int max_batch, int hidden_size,
                                         int ring_total_i32_elems = 0) {
    if (!tp_plan_world_size_supported(tp)) {
        throw std::invalid_argument("Fail-closed: mailbox world_size must be in 1..8 (got " + std::to_string(tp) + ")");
    }
    if (max_batch < 0 || hidden_size < 0 || ring_total_i32_elems < 0) {
        throw std::invalid_argument("Fail-closed: mailbox dimensions must be non-negative");
    }
    TpMailboxLayout lay;
    lay.tp = tp;
    lay.max_batch = max_batch;
    lay.hidden_size = hidden_size;
    lay.row_stride_u4 = ((hidden_size + kTpMailboxBf16PerCacheline - 1) / kTpMailboxBf16PerCacheline) *
                        kTpMailboxU4PerCacheline;
    const int64_t slot_u4_64 = (int64_t)max_batch * (int64_t)lay.row_stride_u4;
    if (slot_u4_64 > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Fail-closed: mailbox slot_stride_u4 exceeds int32");
    }
    lay.slot_stride_u4 = (int)slot_u4_64;
    lay.mailbox_u4 = 2LL * (int64_t)tp * slot_u4_64;
    lay.mailbox_bytes = lay.mailbox_u4 * kTpMailboxVecBytes;
    lay.flag_bytes = (int64_t)tp * (int64_t)lay.flag_stride_u32 * 4LL;
    const int ring_elems = ring_total_i32_elems > 0 ? ring_total_i32_elems : (max_batch * hidden_size);
    lay.ring_max_chunk_elems = (ring_elems + tp - 1) / tp;
    lay.ring_max_chunk_u4 =
        ((lay.ring_max_chunk_elems + kTpMailboxI32PerCacheline - 1) / kTpMailboxI32PerCacheline) *
        kTpMailboxU4PerCacheline;
    lay.ring_mailbox_bytes = 2LL * (int64_t)lay.ring_max_chunk_u4 * kTpMailboxVecBytes;
    return lay;
}

struct TpPartitionRange {
    int start = 0;
    int count = 0;
    int end() const noexcept { return start + count; }
};

// Exact balanced partition of `total` items across `n` ranks (base + 1 for first `total % n` ranks).
// Used for ring chunks, uneven head splits (e.g. 16 -> 6/5/5 on N=3), and homogeneous EP/PP.
inline std::vector<TpPartitionRange> tp_partition_balanced(int total, int n) {
    if (n <= 0) throw std::invalid_argument("Fail-closed: partition rank count must be positive");
    if (total < 0) throw std::invalid_argument("Fail-closed: partition total must be non-negative");
    std::vector<TpPartitionRange> out((size_t)n);
    const int base = total / n;
    const int rem = total % n;
    int cur = 0;
    for (int r = 0; r < n; ++r) {
        const int cnt = base + (r < rem ? 1 : 0);
        out[(size_t)r] = {cur, cnt};
        cur += cnt;
    }
    return out;
}

inline TpPartitionRange tp_ring_chunk_range(int total_elems, int tp, int chunk_idx) {
    if (!tp_plan_world_size_supported(tp) || chunk_idx < 0 || chunk_idx >= tp || total_elems < 0) {
        throw std::invalid_argument("Fail-closed: invalid ring chunk parameters");
    }
    const int base = total_elems / tp;
    const int rem = total_elems % tp;
    const int start = chunk_idx * base + std::min(chunk_idx, rem);
    const int count = base + (chunk_idx < rem ? 1 : 0);
    return {start, count};
}

// Largest-remainder (Hamilton) weighted partition preserving exact sum == total and `align` granularity.
// Fails closed if strict_align is true and `total % align != 0` (never silently drops 128-row alignment).
inline std::vector<TpPartitionRange> tp_partition_weighted(int total, const std::vector<double>& weights,
                                                           int align = 1, bool strict_align = true) {
    const int n = (int)weights.size();
    if (n <= 0) throw std::invalid_argument("Fail-closed: weighted partition requires at least 1 rank");
    if (total < 0 || align <= 0) throw std::invalid_argument("Fail-closed: invalid total or align");
    if (total == 0) return std::vector<TpPartitionRange>((size_t)n, {0, 0});
    if (strict_align && align > 1 && (total % align) != 0) {
        throw std::invalid_argument("Fail-closed: partition total (" + std::to_string(total) +
                                    ") must be a multiple of align (" + std::to_string(align) + ")");
    }
    const int eff_align = (total % align == 0) ? align : 1;
    const int units = total / eff_align;

    double sum_w = 0.0;
    for (double w : weights) {
        if (!std::isfinite(w) || w < 0.0) {
            throw std::invalid_argument("Fail-closed: partition weights must be finite and non-negative");
        }
        sum_w += w;
    }
    if (sum_w <= 0.0) {
        auto u = tp_partition_balanced(units, n);
        for (auto& r : u) {
            r.start *= eff_align;
            r.count *= eff_align;
        }
        return u;
    }

    std::vector<int> counts((size_t)n, 0);
    std::vector<double> frac((size_t)n, 0.0);
    int assigned = 0;
    for (int i = 0; i < n; ++i) {
        const double exact = (double)units * (weights[(size_t)i] / sum_w);
        counts[(size_t)i] = (int)std::floor(exact);
        frac[(size_t)i] = exact - (double)counts[(size_t)i];
        assigned += counts[(size_t)i];
    }
    int rem = units - assigned;
    std::vector<int> order((size_t)n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (frac[(size_t)a] != frac[(size_t)b]) return frac[(size_t)a] > frac[(size_t)b];
        if (weights[(size_t)a] != weights[(size_t)b]) return weights[(size_t)a] > weights[(size_t)b];
        return a < b;
    });
    for (int k = 0; k < rem; ++k) counts[(size_t)order[(size_t)(k % n)]]++;

    // Ensure every positive-weight rank receives at least 1 unit when units >= positive ranks.
    int n_pos = 0;
    for (double w : weights) if (w > 0.0) ++n_pos;
    if (units >= n_pos) {
        for (int i = 0; i < n; ++i) {
            if (weights[(size_t)i] > 0.0 && counts[(size_t)i] == 0) {
                int donor = -1;
                for (int j = 0; j < n; ++j) {
                    if (counts[(size_t)j] > 1 && (donor < 0 || counts[(size_t)j] > counts[(size_t)donor])) {
                        donor = j;
                    }
                }
                if (donor >= 0) {
                    counts[(size_t)donor]--;
                    counts[(size_t)i]++;
                }
            }
        }
    }

    std::vector<TpPartitionRange> out((size_t)n);
    int cur = 0;
    for (int i = 0; i < n; ++i) {
        const int c = counts[(size_t)i] * eff_align;
        out[(size_t)i] = {cur, c};
        cur += c;
    }
    return out;
}

struct TpDeviceSpec {
    int device_index = 0;
    uint64_t vram_bytes = 0;
    double bandwidth_gbps = 0.0;
};

enum class KvShardPolicy : int {
    Sharded = 0,
    Replicated = 1,
};

struct TpModelDims {
    int n_q_heads = 0;
    int n_kv_heads = 0;
    int n_gdn_v_heads = 0;
    int ffn_intermediate = 0;
    int ffn_align = 128;
    int n_experts = 0;
    int n_layers = 0;
};

struct TpRankShard {
    int rank = 0;
    int device_index = 0;
    TpPartitionRange q_heads;
    TpPartitionRange kv_heads;
    TpPartitionRange gdn_v_heads;
    TpPartitionRange ffn_cols;
    TpPartitionRange experts;
    TpPartitionRange layers;
};

struct TpShardPlan {
    int world_size = 1;
    KvShardPolicy kv_policy = KvShardPolicy::Sharded;
    bool heterogeneous_vram = false;
    bool uneven_heads = false;
    std::vector<TpRankShard> ranks;

    bool valid(const TpModelDims& dims) const noexcept {
        if (!tp_plan_world_size_supported(world_size) || (int)ranks.size() != world_size) return false;
        auto check_contiguous = [&](auto getter, int expected_total) -> bool {
            int cur = 0;
            for (int r = 0; r < world_size; ++r) {
                const TpPartitionRange rg = getter(ranks[(size_t)r]);
                if (rg.count < 0 || rg.start != cur) return false;
                cur = rg.end();
            }
            return cur == expected_total;
        };
        if (!check_contiguous([](const TpRankShard& s) { return s.q_heads; }, dims.n_q_heads)) return false;
        if (!check_contiguous([](const TpRankShard& s) { return s.gdn_v_heads; }, dims.n_gdn_v_heads)) return false;
        if (!check_contiguous([](const TpRankShard& s) { return s.ffn_cols; }, dims.ffn_intermediate)) return false;
        if (dims.ffn_align > 1) {
            for (const auto& s : ranks) {
                if ((s.ffn_cols.start % dims.ffn_align) != 0 || (s.ffn_cols.count % dims.ffn_align) != 0) return false;
            }
        }
        if (!check_contiguous([](const TpRankShard& s) { return s.experts; }, dims.n_experts)) return false;
        if (!check_contiguous([](const TpRankShard& s) { return s.layers; }, dims.n_layers)) return false;
        if (kv_policy == KvShardPolicy::Replicated) {
            for (const auto& s : ranks) {
                if (s.kv_heads.start != 0 || s.kv_heads.count != dims.n_kv_heads) return false;
            }
        } else {
            if (!check_contiguous([](const TpRankShard& s) { return s.kv_heads; }, dims.n_kv_heads)) return false;
        }
        return true;
    }
};

// Plan balanced or BW/VRAM-weighted shards for N = 1..8 GPUs (homogeneous, odd-count, or heterogeneous).
inline TpShardPlan tp_plan_shards(const TpModelDims& dims, const std::vector<TpDeviceSpec>& devices,
                                  bool allow_weighted_tp = false) {
    const int n = (int)devices.size();
    if (!tp_plan_world_size_supported(n)) {
        throw std::invalid_argument("Fail-closed: shard plan world_size must be in 1..8 (got " + std::to_string(n) + ")");
    }
    if (dims.n_q_heads < 0 || dims.n_kv_heads < 0 || dims.n_gdn_v_heads < 0 ||
        dims.ffn_intermediate < 0 || dims.n_experts < 0 || dims.n_layers < 0 || dims.ffn_align <= 0) {
        throw std::invalid_argument("Fail-closed: model dimensions must be non-negative");
    }
    if (dims.n_q_heads > 0 && dims.n_q_heads < n) {
        throw std::invalid_argument("Fail-closed: n_q_heads (" + std::to_string(dims.n_q_heads) +
                                    ") < world_size (" + std::to_string(n) + ")");
    }

    uint64_t min_vram = std::numeric_limits<uint64_t>::max();
    uint64_t max_vram = 0;
    bool all_vram_known = true;
    bool all_bw_known = true;
    double total_vram = 0.0;
    double total_bw = 0.0;
    for (const auto& d : devices) {
        if (d.vram_bytes == 0) all_vram_known = false;
        if (d.bandwidth_gbps <= 0.0) all_bw_known = false;
        min_vram = std::min(min_vram, d.vram_bytes);
        max_vram = std::max(max_vram, d.vram_bytes);
        total_vram += (double)d.vram_bytes;
        total_bw += d.bandwidth_gbps;
    }

    TpShardPlan plan;
    plan.world_size = n;
    plan.heterogeneous_vram = all_vram_known && min_vram > 0 && ((double)max_vram > (double)min_vram * 1.15);

    std::vector<double> hw_weights((size_t)n, 1.0);
    if (all_vram_known && total_vram > 0.0) {
        for (int i = 0; i < n; ++i) {
            const double v_frac = (double)devices[(size_t)i].vram_bytes / total_vram;
            if (all_bw_known && total_bw > 0.0) {
                const double bw_frac = devices[(size_t)i].bandwidth_gbps / total_bw;
                hw_weights[(size_t)i] = 0.65 * v_frac + 0.35 * bw_frac;
            } else {
                hw_weights[(size_t)i] = v_frac;
            }
        }
    }

    const bool use_weighted_tp = allow_weighted_tp && plan.heterogeneous_vram;
    const auto q_parts = use_weighted_tp ? tp_partition_weighted(dims.n_q_heads, hw_weights, 1)
                                         : tp_partition_balanced(dims.n_q_heads, n);
    const auto gdn_parts = use_weighted_tp ? tp_partition_weighted(dims.n_gdn_v_heads, hw_weights, 1)
                                           : tp_partition_balanced(dims.n_gdn_v_heads, n);
    const auto ffn_parts = use_weighted_tp ? tp_partition_weighted(dims.ffn_intermediate, hw_weights, dims.ffn_align)
                                           : tp_partition_weighted(dims.ffn_intermediate,
                                                                   std::vector<double>((size_t)n, 1.0), dims.ffn_align);
    const auto exp_parts = plan.heterogeneous_vram ? tp_partition_weighted(dims.n_experts, hw_weights, 1)
                                                   : tp_partition_balanced(dims.n_experts, n);
    const auto layer_parts = plan.heterogeneous_vram ? tp_partition_weighted(dims.n_layers, hw_weights, 1)
                                                     : tp_partition_balanced(dims.n_layers, n);

    plan.uneven_heads = false;
    if (n > 1) {
        for (int r = 1; r < n; ++r) {
            if (q_parts[(size_t)r].count != q_parts[0].count ||
                gdn_parts[(size_t)r].count != gdn_parts[0].count) {
                plan.uneven_heads = true;
                break;
            }
        }
    }

    // Replicate KV whenever Hkv < N, Hkv % N != 0, or uneven Q heads split a GQA KV group across ranks.
    const bool can_shard_kv = (dims.n_kv_heads == 0) ||
                              (dims.n_kv_heads >= n && (dims.n_kv_heads % n == 0) &&
                               !plan.uneven_heads && !use_weighted_tp &&
                               (dims.n_q_heads == 0 || (dims.n_q_heads % dims.n_kv_heads == 0)));
    plan.kv_policy = (dims.n_kv_heads > 0 && !can_shard_kv) ? KvShardPolicy::Replicated : KvShardPolicy::Sharded;
    const auto kv_parts = (plan.kv_policy == KvShardPolicy::Sharded)
                              ? tp_partition_balanced(dims.n_kv_heads, n)
                              : std::vector<TpPartitionRange>((size_t)n, {0, dims.n_kv_heads});

    plan.ranks.resize((size_t)n);
    for (int r = 0; r < n; ++r) {
        plan.ranks[(size_t)r] = TpRankShard{
            r,
            devices[(size_t)r].device_index,
            q_parts[(size_t)r],
            kv_parts[(size_t)r],
            gdn_parts[(size_t)r],
            ffn_parts[(size_t)r],
            exp_parts[(size_t)r],
            layer_parts[(size_t)r],
        };
    }
    return plan;
}

// Features whose host/kernel paths are still TP1/TP2-only. The Qwen4 core BF16/INT8
// checkpoint path (decode, verify, prefill, chunked prefill, multi-slot serve) uses the
// generic N-rank peer-store / ascending-rank sum kernels and stays available on --tp 3..8.
enum class TpFeature : int {
    PrefillInt8Collectives,
    OverlappedPrefillPipeline,
    AsymmetricRatio,
    DrafterShard,
    LoopAdapter,
    SoloSpec,
    DflashDrafter,
    SuffixDrafter,
};

inline const char* tp_feature_name(TpFeature f) noexcept {
    switch (f) {
    case TpFeature::PrefillInt8Collectives: return "--tp-collective-dtype int8";
    case TpFeature::OverlappedPrefillPipeline: return "XE_TP_OVERLAP";
    case TpFeature::AsymmetricRatio: return "--tp-ratio";
    case TpFeature::DrafterShard: return "XE_DFLASH_TP=1 drafter sharding";
    case TpFeature::LoopAdapter: return "--loop";
    case TpFeature::SoloSpec: return "--solospec";
    case TpFeature::DflashDrafter: return "--dflash";
    case TpFeature::SuffixDrafter: return "--suffix-draft";
    }
    return "unknown TP feature";
}

// TP1/TP2 support every feature their own constructors accept; TP>2 only the generic core.
inline bool tp_feature_supported(int tp, TpFeature f) noexcept {
    if (!tp_size_supported(tp)) return false;
    if (tp <= 2) return true;
    switch (f) {
    case TpFeature::PrefillInt8Collectives:
    case TpFeature::OverlappedPrefillPipeline:
    case TpFeature::AsymmetricRatio:
    case TpFeature::DrafterShard:
    case TpFeature::LoopAdapter:
    case TpFeature::SoloSpec:
    case TpFeature::DflashDrafter:
    case TpFeature::SuffixDrafter:
        return false;
    }
    return false;
}

inline void tp_require_feature(int tp, TpFeature f) {
    if (tp_feature_supported(tp, f)) return;
    throw std::runtime_error(std::string("Fail-closed: ") + tp_feature_name(f) + " is TP2-only; --tp " +
                             std::to_string(tp) + " runs the generic N-rank core path (use --tp 2)");
}

} // namespace xe2
