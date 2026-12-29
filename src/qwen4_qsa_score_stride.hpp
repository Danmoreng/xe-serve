// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>

namespace xe2 {

// QSA indexer geometry of a checkpoint (text_config indexer_compress_ratio / indexer_budget): one pooled index key per
// `compress_ratio` tokens, and sparse attention keeps the best budget / compress_ratio groups. Host shape math takes
// both from here; nothing below assumes the shipped 4 / 2048.
struct Q4QsaIndexGeometry {
    int compress_ratio = 0;
    int budget = 0;

    constexpr bool valid() const { return compress_ratio >= 1 && budget >= compress_ratio; }
    // Groups the indexer kernels score for a query at `pos`: the complete groups among tokens [0, pos].
    constexpr int groups_at(int pos) const { return (pos + 1) / compress_ratio; }
    constexpr int sel_groups() const { return budget / compress_ratio; }
    // First position with more complete groups than the selection holds; every earlier position attends densely.
    constexpr int first_sparse_pos() const { return (sel_groups() + 1) * compress_ratio - 1; }
    // MTP and DFlash verify [pos, pos + k] using the path of the last row.
    // Keep dense rows out of sparse attention. At the last dense position
    // verify just the current token, then allow full drafts again.
    constexpr int cap_verify_draft(int pos, int k) const {
        const int first = first_sparse_pos();
        return pos < first ? std::min(k, first - 1 - pos) : k;
    }
    // A forced structured run includes the anchor in its row budget.
    constexpr int cap_verify_rows(int pos, int rows) const {
        return rows > 0 ? 1 + cap_verify_draft(pos, rows - 1) : 0;
    }
    // The pooling, score, topk512 and sparse-attention kernels are compiled for these constants
    // (`(pos + 1) >> 2` groups, 512 selected groups); Qwen4Engine::load refuses every other geometry.
    constexpr bool kernels_support() const { return compress_ratio == 4 && budget == 2048; }
};

// Bucket-stable indexer score stride for a list that serves any position of the depth bucket (decode, verify,
// multi-slot). A prefill chunk uses its own exact or replay stride instead: see qwen4_step_graph.hpp.
constexpr int qwen4_qsa_score_stride(int bucket, int max_seq, int compress_ratio) {
    const int max_g = (max_seq + compress_ratio - 1) / compress_ratio;
    // Sparse buckets 2..4 end below 8192, 32768 and 65536 tokens: the stride covers the groups of the bucket's last
    // position, in 64-group steps (2048, 8192, 16384 at ratio 4). The dense buckets 0 and 1 never read it.
    // The deepest bucket spans every remaining position, so its width is the whole index, never a constant:
    // a fixed cap silently dropped candidates past 4 * cap tokens when --max-seq exceeded one million.
    const auto cap = [compress_ratio](int bucket_end) { return (bucket_end / compress_ratio + 63) & ~63; };
    const int caps[] = {512, 512, cap(8192), cap(32768), cap(65536), max_g};
    return std::max(1, std::min(caps[bucket], max_g));
}

// Position-aware sub-bucket indexer score stride for decode and verify steps.
// Eliminates the 4x jump at bucket 2->3 (2048 -> 8192 groups) by stepping in finer sub-buckets
// (~1024..2048 groups across 8K..32K context, then 4096/8192/16384/32768/65536/max_g) so a 9K..12K
// context runs 48 WGs (3072 groups) instead of 128 WGs (8192 groups) while staying replayable.
// Non-replayable steps use the exact 64-group aligned width for pos_max.
constexpr int qwen4_qsa_pos_score_stride(int pos_max, int max_seq, int compress_ratio, bool replayable) {
    const int max_g = (max_seq + compress_ratio - 1) / compress_ratio;
    if (pos_max < 0) return std::max(1, std::min(512, max_g));
    const int comp_g = (pos_max + 1) / compress_ratio;
    const int exact = std::max(64, (comp_g + 63) & ~63);
    if (!replayable) return std::max(1, std::min(exact, max_g));
    const int sub_caps[] = {512, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 32768, 65536, max_g};
    for (int c : sub_caps) {
        if (exact <= c) return std::max(1, std::min(c, max_g));
    }
    return std::max(1, max_g);
}

}  // namespace xe2
