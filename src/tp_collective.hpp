// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Shared tensor-parallel collective geometry and TP4 readiness guards.
//
// Every Qwen4 TP rank exchanges its partial through a double-buffered peer recv slab
// (`2 * tp * slot_stride` elements) and, on the non-P2P path, a write-combined Host-USM
// recv slab plus per-rank flag lines (64 slots x 128 B). The kernels already sum in exact
// ascending rank order 0..tp-1 for arbitrary tp; this header owns the one host-side sizing
// calculation so TP1/TP2 and the TP4 path cannot drift apart, and names the features that
// still run only on TP1/TP2 so CLI validation can fail closed instead of mis-sharding.
//
// No GPU needed. Tested by tests/test_tp_collective_cpu.cpp.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace xe2 {

// Qwen4 --tp supports exactly these sizes (the same set device_topology.hpp selects).
inline constexpr bool tp_size_supported(int tp) noexcept { return tp == 1 || tp == 2 || tp == 4; }

// Host-USM flag layout shared with qwen4_tp_barrier_host / q4_tp_host_signal_and_wait:
//   h_flags[((rank * 64) + slot_id) * 32]
inline constexpr int kTpHFlagsPerRank = 64;
inline constexpr int kTpHFlagStrideU32 = 32;
inline constexpr int kTpHFlagBytes = 128; // one cache line per flag slot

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

// Features whose host/kernel paths are still TP1/TP2-only. The Qwen4 core BF16/INT8
// checkpoint path (decode, verify, prefill, chunked prefill, multi-slot serve) uses the
// generic N-rank peer-store / ascending-rank sum kernels and stays available on --tp 4.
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
