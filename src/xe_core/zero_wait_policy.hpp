// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Zero-wait host/GPU scheduling policy (Moonshot M1/M2), kept free of Level Zero types so every
// decision the runtime and the engines make about host syncs is unit-testable on the CPU.
//
//   1. Immediate-append routing: when the driver exposes zeCommandListImmediateAppendCommandListsExp
//      (ZE_experimental_immediate_command_list_append), recorded graphs can be appended onto the
//      in-order immediate list instead of the separate replay queue. Both kinds of work then share one
//      ordered stream, so neither drain_before_imm_append() nor the engines' `imm_dirty` host syncs are
//      needed before a replay.
//   2. Device-only copy events: CCS<->BCS hand-off events that the host never waits on or resets live in
//      a DEVICE-scope pool (no HOST_VISIBLE coherence traffic). The registry lets the runtime fail closed
//      if a caller tries a host wait/reset on one of them.
//   3. Pinned argument ring: chunked prefill ingest refills a tiny pinned {pos0, r0} block per chunk. A
//      ring of slots replaces "host sync after every chunk" with one sync per ring wrap.
//   4. Verify top-K cache: a verify graph that also emits the sorted top-64 rows lets read_topk_logits()
//      for M > 1 be served from pinned memory without an immediate-list launch and an extra sync.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xe2::core {

// -----------------------------------------------------------------------------
// 1. Immediate-append routing
// -----------------------------------------------------------------------------

struct ImmAppendCaps {
    bool ext_advertised = false; // driver lists ZE_experimental_immediate_command_list_append
    bool fn_resolved = false;    // a callable entry point was found
};

constexpr bool imm_append_usable(ImmAppendCaps c) noexcept { return c.ext_advertised && c.fn_resolved; }

// Routing is opt-in until a live AB/BA receipt exists for every engine (XE_L0_IMM_APPEND=1). A usable
// extension without the opt-in, or an opt-in without the extension, keeps the replay-queue path.
constexpr bool imm_append_route_enabled(ImmAppendCaps c, bool opt_in) noexcept {
    return opt_in && imm_append_usable(c);
}

// Mirrors L0Runtime::drain_before_imm_append(): the replay queue and the immediate list are not ordered
// against each other, so an append to the immediate list must first retire deferred replay work, unless
// replays were themselves appended to the immediate list.
constexpr bool needs_imm_drain(uint64_t deferred_seq, uint64_t synced_seq, bool active_is_imm,
                               bool recorded_on_imm) noexcept {
    return !recorded_on_imm && active_is_imm && deferred_seq > synced_seq;
}

// Engines keep an `imm_dirty` bit after immediate-list work and host-sync before the next graph replay.
// With replays on the immediate list, the in-order list already orders them after that work.
constexpr bool needs_replay_host_sync(bool imm_dirty, bool recorded_on_imm) noexcept {
    return imm_dirty && !recorded_on_imm;
}

// -----------------------------------------------------------------------------
// 2. Device-only event registry (fail closed on host wait/reset)
// -----------------------------------------------------------------------------

template <class Handle>
class DeviceOnlyEventSet {
    std::vector<Handle> sorted_;

public:
    void add(Handle h) {
        auto it = std::lower_bound(sorted_.begin(), sorted_.end(), h);
        if (it == sorted_.end() || *it != h) sorted_.insert(it, h);
    }
    template <class It>
    void add_range(It first, It last) {
        for (; first != last; ++first) add(*first);
    }
    bool contains(Handle h) const noexcept {
        if (sorted_.empty()) return false;
        return std::binary_search(sorted_.begin(), sorted_.end(), h);
    }
    size_t size() const noexcept { return sorted_.size(); }
    bool empty() const noexcept { return sorted_.empty(); }
    void clear() noexcept { sorted_.clear(); }
};

// Index policy for the runtime's device-only copy-event bank: a bank of `n` events serves indices
// [0, n). Callers that request more than the bank holds fall back to the host-visible bank.
constexpr bool device_only_index_ok(uint32_t idx, size_t bank_size) noexcept { return idx < bank_size; }

// -----------------------------------------------------------------------------
// 3. Pinned argument ring for chunked prefill ingest
// -----------------------------------------------------------------------------

struct PinnedArgRing {
    int slots = 1;

    constexpr int slot_of(int chunk_idx) const noexcept { return slots > 0 ? chunk_idx % slots : 0; }
    // Before chunk `chunk_idx` overwrites its slot, every chunk that read that slot earlier must have run.
    constexpr bool sync_before(int chunk_idx) const noexcept {
        return slots > 0 && chunk_idx > 0 && (chunk_idx % slots) == 0;
    }
};

// Host syncs a chunked ingest of `n_rows` rows pays.
//  legacy: one sync after every chunk but the last, plus a final one when the chunk reads pinned args.
//  ring:   one sync per ring wrap, plus the same final sync.
constexpr int ingest_host_syncs_legacy(int n_rows, int chunk_rows, bool uses_args) noexcept {
    if (n_rows <= 0 || chunk_rows <= 0) return 0;
    const int chunks = (n_rows + chunk_rows - 1) / chunk_rows;
    return (chunks - 1) + (uses_args ? 1 : 0);
}

constexpr int ingest_host_syncs_ring(int n_rows, int chunk_rows, int ring_slots, bool uses_args) noexcept {
    if (n_rows <= 0 || chunk_rows <= 0) return 0;
    const int chunks = (n_rows + chunk_rows - 1) / chunk_rows;
    if (!uses_args) return 0; // device scratch reuse is ordered by the in-order list
    const PinnedArgRing ring{ring_slots};
    int syncs = 0;
    for (int c = 0; c < chunks; ++c) syncs += ring.sync_before(c) ? 1 : 0;
    return syncs + 1;
}

// -----------------------------------------------------------------------------
// 4. Verify top-K cache (graph-folded sorted top-64 rows)
// -----------------------------------------------------------------------------

struct VerifyTopkCache {
    static constexpr int kMaxK = 64;
    int rows_ready = 0;
    int k_ready = 0;

    void arm(int rows, int k) noexcept {
        rows_ready = rows;
        k_ready = k;
    }
    void invalidate() noexcept {
        rows_ready = 0;
        k_ready = 0;
    }
    // Sorted top-k_ready rows serve any K <= k_ready: the first K entries of a sorted top-64 are the
    // sorted top-K under the same kernel tie order (the M = 1 path already serves read_topk_logits that way).
    // Rows are stored row-major with stride k_ready, so any row prefix rows <= rows_ready is valid too.
    bool can_serve(int rows, int K) const noexcept {
        return rows_ready >= 1 && rows >= 1 && rows <= rows_ready && K >= 1 && K <= k_ready && k_ready <= kMaxK;
    }
};

// Copies the first K entries of each of `rows` cached rows (row stride `k_stride`) into dense [rows, K]
// outputs, the layout read_topk_logits() returns.
template <class V, class I>
inline void verify_topk_copy_prefix(const V* src_val, const I* src_idx, int rows, int k_stride, int K, V* out_val,
                                    I* out_idx) noexcept {
    if (!src_val || !src_idx || !out_val || !out_idx || rows <= 0 || K <= 0 || K > k_stride) return;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < K; ++k) {
            out_val[(size_t)r * (size_t)K + (size_t)k] = src_val[(size_t)r * (size_t)k_stride + (size_t)k];
            out_idx[(size_t)r * (size_t)K + (size_t)k] = src_idx[(size_t)r * (size_t)k_stride + (size_t)k];
        }
    }
}

// The hint that makes the next verify graph fold the top-K: set when a multi-row read_topk_logits() had to
// launch on the immediate list, dropped when a folded result went unread (the caller stopped asking).
struct VerifyTopkHint {
    bool want = false;
    bool armed_unread = false;

    void on_immediate_read(int rows, bool graph_replay) noexcept {
        if (rows >= 2 && graph_replay) want = true;
    }
    void on_folded_replay() noexcept { armed_unread = true; }
    void on_served() noexcept { armed_unread = false; }
    // Called when the cache is invalidated (next forward, prefill read, reset).
    void on_invalidate() noexcept {
        if (armed_unread) want = false;
        armed_unread = false;
    }
    void clear() noexcept {
        want = false;
        armed_unread = false;
    }
};

// Blocking host waits of one Gemma-4 verify round at T > 0 with a GPU top-K target (the spec loop's
// verify half): graph replay sync, plus an immediate-list top-K launch and sync unless the graph folded it.
constexpr int gemma4_verify_round_syncs(bool topk_folded) noexcept { return topk_folded ? 1 : 2; }

} // namespace xe2::core
