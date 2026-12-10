// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Block table of the block-indexed INT8 draft lm_head (q4df_i8_lm_head_inplace_m8 / _m16 in qwen4_dflash2.cl).
// Host code only; tests/test_bandwidth_drafting_cpu.cpp checks every rule against a CPU model of the kernel.
//
// Data shapes:
//   INT8 VNNI head   [rows/16][H/32][8][16] uint32: rows live in 16-row blocks, so a read covers whole blocks
//   table entry e    e >= 0: block e of the target's own lm_head, read in place (0 copied bytes)
//                    e <  0: block (-1 - e) of a copied head (the compact ring, or a whole copied head)
//   compact slot s   = 16 * i + lane of table entry i; the kernel writes logits[r][s] for s < head_v
#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int kHeadBlockRows = 16;

// Fixed compact ids read in place: the union of their 16-row blocks, each block once, ascending.
struct InPlaceBlockPlan {
    std::vector<int32_t> blocks;   // target block ids
    std::vector<int32_t> slot_ids; // [16 * blocks.size()] token id of each in-place slot (16 * block + lane)
    int requested = 0;             // ids asked for
    // slot_ids.size() / requested: rows read per row asked for. 1.0 for a block-aligned id set (the first N ids).
    double read_amplification = 1.0;
};

[[noreturn]] inline void head_blocks_fail(const std::string& why) {
    throw std::runtime_error("draft head block table: " + why + " (fail-closed)");
}

// ids: the fixed compact ids. shard_rows: rows of the target lm_head this GPU holds (ids [0, shard_rows)).
// max_read_amp > 0 stops a scattered id set whose blocks would read more than that many rows per id.
inline InPlaceBlockPlan plan_in_place_blocks(std::span<const int32_t> ids, int shard_rows, double max_read_amp) {
    if (ids.empty()) head_blocks_fail("no fixed ids to read in place");
    if (shard_rows < kHeadBlockRows) head_blocks_fail("target head shard holds fewer than 16 rows");
    std::vector<uint8_t> seen(static_cast<size_t>(shard_rows), 0);
    std::vector<uint8_t> hit(static_cast<size_t>((shard_rows + kHeadBlockRows - 1) / kHeadBlockRows), 0);
    for (const int32_t id : ids) {
        if (id < 0 || id >= shard_rows) {
            head_blocks_fail("id " + std::to_string(id) + " is outside this GPU's head rows [0, " +
                             std::to_string(shard_rows) + ")");
        }
        if (seen[static_cast<size_t>(id)]++) head_blocks_fail("id " + std::to_string(id) + " repeats");
        const int32_t b = id / kHeadBlockRows;
        if (static_cast<int64_t>(b + 1) * kHeadBlockRows > shard_rows) {
            head_blocks_fail("id " + std::to_string(id) + " sits in a partial 16-row block at the end of the head");
        }
        hit[static_cast<size_t>(b)] = 1;
    }
    InPlaceBlockPlan p;
    p.requested = static_cast<int>(ids.size());
    for (size_t b = 0; b < hit.size(); ++b) {
        if (!hit[b]) continue;
        p.blocks.push_back(static_cast<int32_t>(b));
        for (int lane = 0; lane < kHeadBlockRows; ++lane) {
            p.slot_ids.push_back(static_cast<int32_t>(b) * kHeadBlockRows + lane);
        }
    }
    p.read_amplification = static_cast<double>(p.slot_ids.size()) / static_cast<double>(p.requested);
    if (max_read_amp > 0.0 && p.read_amplification > max_read_amp) {
        head_blocks_fail("the fixed ids touch " + std::to_string(p.blocks.size()) + " blocks: " +
                         std::to_string(p.read_amplification) + "x rows read per id exceeds " +
                         std::to_string(max_read_amp) + "x (use a block-aligned vocab map or the copied head)");
    }
    return p;
}

// A compact-head id list (vocab map order, or the first N ids) whose first n_fixed ids are read in place: those
// widen to the union of their blocks, laid out block by block, and the remaining ids keep their order after them
// (they seed the copied ring). n_fixed == 0 means every id is fixed.
struct InPlaceMap {
    std::vector<int> ids;
    int n_fixed = 0;
    double read_amplification = 1.0;
};

inline InPlaceMap widen_map_in_place(const std::vector<int>& mapped, int n_fixed, int shard_rows, int vocab,
                                     double max_read_amp) {
    if (n_fixed < 0 || n_fixed > static_cast<int>(mapped.size())) {
        head_blocks_fail("n_fixed " + std::to_string(n_fixed) + " outside [0, " + std::to_string(mapped.size()) + "]");
    }
    if (shard_rows > vocab) head_blocks_fail("head shard larger than the vocabulary");
    const int n_req = n_fixed > 0 ? n_fixed : static_cast<int>(mapped.size());
    const InPlaceBlockPlan plan = plan_in_place_blocks(
        std::span<const int32_t>(mapped.data(), static_cast<size_t>(n_req)), shard_rows, max_read_amp);
    InPlaceMap m;
    m.ids.assign(plan.slot_ids.begin(), plan.slot_ids.end());
    m.n_fixed = static_cast<int>(plan.slot_ids.size());
    m.read_amplification = plan.read_amplification;
    std::vector<uint8_t> fixed(static_cast<size_t>(vocab), 0);
    for (const int id : m.ids) fixed[static_cast<size_t>(id)] = 1;
    for (const int id : mapped) {
        if (id < 0 || id >= vocab) head_blocks_fail("id " + std::to_string(id) + " outside the vocabulary");
        if (!fixed[static_cast<size_t>(id)]) m.ids.push_back(id);
    }
    return m;
}

// Device table for in_place_blocks target blocks followed by ceil(copied_rows / 16) copied blocks.
inline std::vector<int32_t> head_block_table(std::span<const int32_t> in_place_blocks, int copied_rows) {
    if (copied_rows < 0) head_blocks_fail("negative copied row count");
    std::vector<int32_t> t(in_place_blocks.begin(), in_place_blocks.end());
    for (const int32_t b : t) {
        if (b < 0) head_blocks_fail("negative target block id");
    }
    const int cp_blocks = (copied_rows + kHeadBlockRows - 1) / kHeadBlockRows;
    for (int rb = 0; rb < cp_blocks; ++rb) t.push_back(-1 - rb);
    return t;
}

// The slot -> head row map a table implies, for checks: {copied, row}. copied rows index the copied head.
struct HeadSlotRow {
    bool copied = false;
    int32_t row = 0;
};

inline HeadSlotRow head_slot_row(std::span<const int32_t> table, int slot) {
    if (slot < 0 || slot / kHeadBlockRows >= static_cast<int>(table.size())) head_blocks_fail("slot outside the table");
    const int32_t e = table[static_cast<size_t>(slot / kHeadBlockRows)];
    const int lane = slot % kHeadBlockRows;
    if (e < 0) return {true, (-1 - e) * kHeadBlockRows + lane};
    return {false, e * kHeadBlockRows + lane};
}

} // namespace xe2
