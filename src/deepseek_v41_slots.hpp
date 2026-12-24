// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1-Flash multi-slot state, prefix snapshot, and stage hand-off structs.

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct DeepseekV41Config;

struct DsSlotStep {
    int slot = 0;
    int32_t token = 0;
    int start_pos = -1;   // optional fail-closed check against the slot's pos_
};

// Pure-CPU multi-slot helpers (shared by engine, CLI, and unit tests).
inline constexpr int kDsMaxSlots = 8;
// Validates a batched decode step list (1..num_slots, distinct slots, tokens in [0, vocab)). Throws on violation.
void dsv41_validate_slot_steps(const std::vector<DsSlotStep>& active, int num_slots, int vocab);
// Canonical chronological sliding-window ring indices for one single-token decode step at `slot_pos`.
void dsv41_slot_win_indices(int slot_pos, int win, int32_t* out);
// Total per-slot KV/compressor device bytes across layers [lb, le) for one slot.
uint64_t dsv41_slot_kv_bytes(const DeepseekV41Config& c, int max_seq_len, int lb, int le);

// What crosses a pipeline stage boundary (host copies): the residual stream and pre-mix of the last finished layer,
// plus the shared attention state of the newest compressed-KV / index-key / top-k / candidate sources.
struct DsStageState {
    int start_pos = 0;
    // First row of the call that h, pm, topk and keep hold. 0 unless YOCO prefill truncation lets the next stage skip
    // the leading rows; S when it skips the whole call (the cache rows below still move on).
    int row0 = 0;
    std::vector<uint16_t> h;      // [S - row0, hc * H] bf16
    std::vector<float> pm;        // [S - row0, hc] fp32
    int cmp_owner = -1, cmp_ratio = 0, cmp_from = 0, cmp_to = 0;
    std::vector<uint16_t> cmp_kv; // rows [cmp_from, cmp_to) x head_dim
    int idx_owner = -1, idx_ratio = 0, idx_from = 0, idx_to = 0;
    std::vector<uint16_t> idx_k;  // rows [idx_from, idx_to) x index_head_dim
    int nc = 0;
    std::vector<int32_t> topk;    // [S - row0, nc]
    int keep_tc = 0;
    int keep_nb = 0;
    std::vector<uint8_t> keep;    // [S - row0, keep_nb] block-level mask
    // Pinned prefill hand-off storage (export_shared/import_shared for S > kMaxVerify): when pinned is true the six
    // buffers above live at these offsets inside pin_base instead of pageable std::vectors. pin_base is owned by the
    // source model's double-buffered pinned arena and stays valid until that model exports two calls later.
    bool pinned = false;
    const uint8_t* pin_base = nullptr;
    size_t pin_h_off = 0, pin_pm_off = 0, pin_cmp_off = 0, pin_idx_off = 0, pin_topk_off = 0, pin_keep_off = 0;
    size_t h_elems = 0, pm_elems = 0, cmp_elems = 0, idx_elems = 0, topk_elems = 0, keep_elems = 0;
    // Optional DSpark target-layer taps [target_idx] -> [S_tail, H] bf16 if a target layer sits on an earlier stage
    int dspark_tail = 0;
    std::vector<std::vector<uint16_t>> dspark_taps;
    // Linked hand-off (DeepseekV41Pipeline::forward_ex, stages run one after another, S <= kMaxVerify): use_link lets a
    // stage with a link write the payload straight into the next stage's inbox (peer copy, or one pinned host buffer)
    // instead of the vectors above; it then sets on_device, and dspark_link_mask has bit i set when target i's tap is there.
    bool use_link = false;
    bool on_device = false;
    uint32_t dspark_link_mask = 0;
};

// Newest source of each shared attention input (layers run in order).
struct DsSharedAttn {
    void* cmp_kv = nullptr; int cmp_owner = -1, cmp_ratio = 0;
    void* idx_k = nullptr;  int idx_owner = -1, idx_ratio = 0;
    // topk / keep hold one row per query of their source layer, from position topk_pos0 / keep_pos0 on. A layer
    // that runs fewer rows (YOCO prefill truncation) reads from its own first position.
    void* topk = nullptr;   int nc = 0, topk_pos0 = 0;
    void* keep = nullptr;   int keep_tc = 0, keep_nb = 0, keep_pos0 = 0;
};

// Per-slot host state for multi-slot batched decode.
struct DsSlotState {
    int pos = 0;
    int last_verify_start_pos = -1;
    int last_verify_len = 0;
    std::vector<int64_t> ehash_history;
    std::unordered_map<int, int> exported;
    DsSharedAttn sh;
};

// Compact host-RAM checkpoint of a stage's non-KV-table state (sliding-window rings, partial compressor
// accumulators, DSpark window rings, Engram token history, exported row counts) at `pos_`. Large compressed KV
// and indexer key tables stay in VRAM at 0..pos_/r-1 and are reused in place along the same token lineage.
struct DsStagePrefixSnap {
    int pos = 0;
    int lb = 0, le = 0;
    bool has_dspark = false;
    std::vector<uint8_t> win_kv;       // [(le - lb), window, head_dim] bf16
    struct CompState {
        int layer = 0;
        std::vector<uint8_t> kv;       // [ratio, head_dim] fp32
        std::vector<uint8_t> sc;       // [ratio, head_dim] fp32
    };
    std::vector<CompState> comp;
    std::vector<uint8_t> dspark_win_kv; // [dspark_n_layers, window, head_dim] bf16
    std::vector<int64_t> ehash_history;
    std::unordered_map<int, int> exported;
    uint64_t bytes() const {
        uint64_t b = win_kv.size() + dspark_win_kv.size() + ehash_history.size() * sizeof(int64_t);
        for (const auto& c : comp) b += c.kv.size() + c.sc.size();
        return b;
    }
};

struct DsPipelinePrefixSnap {
    int pos = 0;
    bool has_dspark = false;
    std::vector<DsStagePrefixSnap> stages;
    uint64_t bytes() const {
        uint64_t b = 0;
        for (const auto& s : stages) b += s.bytes();
        return b;
    }
};

} // namespace xe2
