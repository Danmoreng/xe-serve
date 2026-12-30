// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: Zero-sidecar Universal Suffix-Automaton (SAM) Multi-Branch Tree Drafter.
//
// Properties:
//   - O(1) amortized online token append with bounded RAM footprint (<= 8 MiB default, 0 B VRAM).
//   - Zero hot-path heap allocations across ingest_prompt, append, observe_tokens, propose_tree,
//     propose_chain, donate_branches_into, and reset.
//   - Exact longest-suffix lookup of arbitrary length plus cached top-3 recency/frequency-weighted
//     continuations per state, emitting topological M = 1..32 verification trees with exact
//     parent_idx[M], depth[M], and tree_mask[M] bitmasks in < 20 us.
//   - Supports BOTH standalone zero-sidecar self-speculation (lossless ndiff = 0 on any engine)
//     AND acting as a free tree-branch donor merged alongside DFlash-2 / MTP draft trees.
//   - Deterministic tie-breaking (reach score desc, depth asc, recency stamp desc, token id asc).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xe2::core {

inline constexpr int kMaxTreeNodes = 32;

enum class XeTreeNodeSource : uint8_t {
    Root = 0,
    Primary = 1,
    SamStandalone = 2,
    SamDonor = 3,
};

// Topological speculative verification tree (root at index 0, parent_idx[i] < i for all i > 0).
// Bit j of tree_mask[i] is 1 iff node j is an ancestor of node i (including i itself).
struct XeTreePlan {
    int32_t num_nodes = 0;
    int32_t root_match_len = 0;
    std::array<int32_t, kMaxTreeNodes> tokens{};
    std::array<int32_t, kMaxTreeNodes> parent_idx{};
    std::array<int32_t, kMaxTreeNodes> depth{};
    std::array<uint32_t, kMaxTreeNodes> tree_mask{};
    std::array<float, kMaxTreeNodes> score{};
    std::array<XeTreeNodeSource, kMaxTreeNodes> source{};

    void clear() noexcept {
        num_nodes = 0;
        root_match_len = 0;
    }

    void init_root(int32_t anchor_tok, int32_t match_len = 0) noexcept {
        num_nodes = 1;
        root_match_len = match_len;
        tokens[0] = anchor_tok;
        parent_idx[0] = -1;
        depth[0] = 0;
        tree_mask[0] = 1u;
        score[0] = 1.0f;
        source[0] = XeTreeNodeSource::Root;
    }

    int32_t add_child(int32_t parent, int32_t tok, float reach_score = 1.0f,
                      XeTreeNodeSource src = XeTreeNodeSource::Primary) noexcept {
        if (num_nodes <= 0 || num_nodes >= kMaxTreeNodes) return -1;
        if (parent < 0 || parent >= num_nodes) return -1;
        const int32_t idx = num_nodes++;
        const size_t uidx = static_cast<size_t>(idx);
        const size_t upar = static_cast<size_t>(parent);
        tokens[uidx] = tok;
        parent_idx[uidx] = parent;
        depth[uidx] = depth[upar] + 1;
        tree_mask[uidx] = tree_mask[upar] | (uint32_t{1} << static_cast<unsigned>(idx));
        score[uidx] = reach_score;
        source[uidx] = src;
        return idx;
    }

    void init_linear(int32_t anchor_tok, const int32_t* drafts, int k,
                     XeTreeNodeSource src = XeTreeNodeSource::Primary) noexcept {
        init_root(anchor_tok, 0);
        if (!drafts || k <= 0) return;
        const int take = std::min(k, kMaxTreeNodes - 1);
        for (int i = 0; i < take; ++i) {
            add_child(i, drafts[i], 1.0f, src);
        }
    }

    int32_t find_child(int32_t parent, int32_t tok) const noexcept {
        if (parent < 0 || parent >= num_nodes) return -1;
        for (int32_t c = parent + 1; c < num_nodes; ++c) {
            const size_t uc = static_cast<size_t>(c);
            if (parent_idx[uc] == parent && tokens[uc] == tok) return c;
        }
        return -1;
    }

    bool is_linear_chain() const noexcept {
        for (int32_t i = 1; i < num_nodes; ++i) {
            if (parent_idx[static_cast<size_t>(i)] != i - 1) return false;
        }
        return true;
    }

    int32_t max_depth() const noexcept {
        int32_t md = 0;
        for (int32_t i = 1; i < num_nodes; ++i) {
            const int32_t d = depth[static_cast<size_t>(i)];
            if (d > md) md = d;
        }
        return md;
    }

    bool validate() const noexcept {
        if (num_nodes < 1 || num_nodes > kMaxTreeNodes) return false;
        if (parent_idx[0] != -1 || depth[0] != 0 || tree_mask[0] != 1u) return false;
        for (int32_t i = 1; i < num_nodes; ++i) {
            const size_t ui = static_cast<size_t>(i);
            const int32_t p = parent_idx[ui];
            if (p < 0 || p >= i) return false;
            const size_t up = static_cast<size_t>(p);
            if (depth[ui] != depth[up] + 1) return false;
            const uint32_t expected_mask = tree_mask[up] | (uint32_t{1} << static_cast<unsigned>(i));
            if (tree_mask[ui] != expected_mask) return false;
            if ((tree_mask[ui] & 1u) == 0u) return false;
            for (int32_t j = p + 1; j < i; ++j) {
                const size_t uj = static_cast<size_t>(j);
                if (parent_idx[uj] == p && tokens[uj] == tokens[ui]) return false;
            }
        }
        return true;
    }
};

struct SamTreeConfig {
    // Default arena sizing:
    //   states_:  65,536 * 48 B = 3.00 MiB
    //   edges_:  131,072 * 24 B = 3.00 MiB
    //   edge_ht_: 262,144 * 4 B = 1.00 MiB
    //   ring_:    32,768 * 4 B  = 0.125 MiB
    //   Total:                    7.125 MiB (strictly <= 8 MiB!)
    int32_t max_states = 65536;
    int32_t max_edges = 131072;
    int32_t hash_bits = 18;
    int32_t ring_cap = 32768;
    int32_t retain_on_compact = 8192;
    int32_t max_branch = 3;
    int32_t min_match_len = 2;
    int32_t max_depth = 15;
    float min_reach_prob = 0.04f;
    float recency_boost = 2.0f;
};

struct SamTreeStats {
    uint64_t tokens_ingested = 0;
    uint64_t compactions = 0;
    uint64_t proposals = 0;
    uint64_t donor_merges = 0;
    uint64_t donor_nodes_added = 0;
    uint64_t donor_nodes_shared = 0;
};

class SAMTreeDrafter {
public:
    static constexpr int kTopKOut = 3;

    explicit SAMTreeDrafter(SamTreeConfig cfg = {})
        : cfg_(sanitize_config(cfg)),
          ht_mask_((size_t{1} << static_cast<unsigned>(cfg_.hash_bits)) - 1u),
          ring_mask_(static_cast<size_t>(cfg_.ring_cap) - 1u),
          states_(static_cast<size_t>(cfg_.max_states)),
          edges_(static_cast<size_t>(cfg_.max_edges)),
          edge_ht_(size_t{1} << static_cast<unsigned>(cfg_.hash_bits), -1),
          ring_(static_cast<size_t>(cfg_.ring_cap), -1) {
        init_empty_automaton();
    }

    size_t memory_bytes() const noexcept {
        return states_.capacity() * sizeof(SamState) +
               edges_.capacity() * sizeof(SamEdge) +
               edge_ht_.capacity() * sizeof(int32_t) +
               ring_.capacity() * sizeof(int32_t);
    }

    const SamTreeConfig& config() const noexcept { return cfg_; }
    const SamTreeStats& stats() const noexcept { return stats_; }
    int32_t num_states() const noexcept { return num_states_; }
    int32_t num_edges() const noexcept { return num_edges_; }
    uint64_t tokens_ingested() const noexcept { return stats_.tokens_ingested; }

    // Reset all automaton & ring state without freeing or reallocating backing storage (0 allocs).
    void reset() noexcept {
        ring_len_ = 0;
        stamp_ = 0;
        stats_ = SamTreeStats{};
        init_empty_automaton();
    }

    // O(1) amortized online token append (0 heap allocations).
    void append(int32_t tok) noexcept {
        if (tok < 0) return;
        if (need_compact(64)) {
            compact_window();
        }
        ring_[ring_len_ & ring_mask_] = tok;
        ++ring_len_;
        ++stats_.tokens_ingested;
        if (!extend_token_no_compact(tok)) {
            // Defensive: cloning a high-out-degree state needed more edges than remaining headroom.
            // Because `tok` is already at ring_[ring_len_ - 1], compact_window() rebuilds up through `tok` once.
            compact_window();
        }
    }

    void ingest_prompt(const int32_t* tokens, int n) noexcept {
        if (!tokens || n <= 0) return;
        for (int i = 0; i < n; ++i) append(tokens[i]);
    }

    void observe_tokens(const int32_t* tokens, int n) noexcept {
        ingest_prompt(tokens, n);
    }

    // Find the exact longest suffix of (ingested_history + [anchor_tok]) that appeared earlier
    // with at least one outgoing continuation edge. Returns state index (0 if none) and its length.
    int32_t match_suffix_state(int32_t anchor_tok, int32_t& out_match_len) const noexcept {
        out_match_len = 0;
        if (anchor_tok < 0 || num_states_ <= 1) return 0;

        int32_t p = last_;
        int32_t cur = 0;
        int32_t cur_len = 0;
        while (p != -1) {
            const int32_t e = find_edge(p, anchor_tok);
            if (e >= 0) {
                cur = edges_[static_cast<size_t>(e)].dst;
                cur_len = states_[static_cast<size_t>(p)].len + 1;
                break;
            }
            p = states_[static_cast<size_t>(p)].link;
        }
        // Walk suffix links until we reach a state with at least one continuation edge.
        while (cur > 0 && states_[static_cast<size_t>(cur)].first_edge < 0) {
            cur = states_[static_cast<size_t>(cur)].link;
            cur_len = (cur > 0) ? states_[static_cast<size_t>(cur)].len : 0;
        }
        if (cur <= 0 || states_[static_cast<size_t>(cur)].first_edge < 0) {
            out_match_len = 0;
            return 0;
        }
        out_match_len = cur_len;
        return cur;
    }

    // Propose a multi-branch topological verification tree of M = 1..max_nodes nodes (0 allocs).
    // Returns a plan with num_nodes == 1 (root only) if no suffix match meets min_match_len.
    XeTreePlan propose_tree(int32_t anchor_tok, int max_nodes = 16,
                            int min_match_override = -1) const noexcept {
        XeTreePlan plan;
        int32_t root_match = 0;
        const int32_t root_sam = match_suffix_state(anchor_tok, root_match);
        plan.init_root(anchor_tok, root_match);

        const int node_cap = std::clamp(max_nodes, 1, kMaxTreeNodes);
        const int min_m = (min_match_override >= 0) ? min_match_override : cfg_.min_match_len;
        if (node_cap <= 1 || root_sam <= 0 || root_match < min_m) {
            return plan;
        }

        const int depth_cap = std::min(cfg_.max_depth, node_cap - 1);
        const int branch_cap = std::clamp(cfg_.max_branch, 1, kTopKOut);

        struct FrontierItem {
            float score = 0.0f;
            int16_t parent = 0;
            int16_t depth = 0;
            int32_t tok = -1;
            int32_t sam_state = 0;
            int32_t match_len = 0;
            uint32_t stamp = 0;
        };
        auto better = [](const FrontierItem& a, const FrontierItem& b) noexcept -> bool {
            if (a.score != b.score) return a.score > b.score;
            if (a.depth != b.depth) return a.depth < b.depth;
            if (a.stamp != b.stamp) return a.stamp > b.stamp;
            return a.tok < b.tok;
        };

        // Fixed stack frontier (max 32 * 3 = 96 entries -> zero heap allocations).
        static constexpr int kMaxFrontier = kMaxTreeNodes * kTopKOut;
        std::array<FrontierItem, kMaxFrontier> frontier{};
        int f_size = 0;

        auto push_children = [&](int32_t parent_node, int32_t sam_s, int32_t cur_match,
                                 float parent_reach, int32_t parent_depth) noexcept {
            if (parent_depth >= depth_cap || sam_s <= 0) return;

            int32_t s = sam_s;
            int32_t mlen = cur_match;
            while (s > 0 && states_[static_cast<size_t>(s)].top_count == 0) {
                s = states_[static_cast<size_t>(s)].link;
                mlen = (s > 0) ? states_[static_cast<size_t>(s)].len : 0;
            }
            if (s <= 0 || mlen < 1) return;

            const SamState& st = states_[static_cast<size_t>(s)];
            const int n_cand = std::min<int>(st.top_count, branch_cap);
            if (n_cand <= 0) return;

            float weights[kTopKOut] = {};
            float total_w = 0.0f;
            for (int i = 0; i < n_cand; ++i) {
                const int32_t ei = st.top_edge[static_cast<size_t>(i)];
                if (ei < 0) continue;
                weights[i] = edge_weight(edges_[static_cast<size_t>(ei)]);
                total_w += weights[i];
            }
            if (total_w <= 0.0f) return;

            // Match-length confidence: longer exact suffix matches carry higher continuation certainty.
            const float len_conf = static_cast<float>(mlen) / (static_cast<float>(mlen) + 1.25f);

            for (int i = 0; i < n_cand; ++i) {
                const int32_t ei = st.top_edge[static_cast<size_t>(i)];
                if (ei < 0 || weights[i] <= 0.0f) continue;
                const SamEdge& e = edges_[static_cast<size_t>(ei)];
                if (e.tok < 0) continue;

                const float p_step = (weights[i] / total_w) * len_conf;
                const float reach = parent_reach * p_step;
                if (reach < cfg_.min_reach_prob && plan.num_nodes > 1) continue;

                if (f_size < kMaxFrontier) {
                    frontier[static_cast<size_t>(f_size++)] = FrontierItem{
                        reach,
                        static_cast<int16_t>(parent_node),
                        static_cast<int16_t>(parent_depth + 1),
                        e.tok,
                        e.dst,
                        mlen + 1,
                        e.stamp,
                    };
                }
            }
        };

        push_children(0, root_sam, root_match, 1.0f, 0);

        while (plan.num_nodes < node_cap && f_size > 0) {
            int best_i = 0;
            for (int i = 1; i < f_size; ++i) {
                if (better(frontier[static_cast<size_t>(i)], frontier[static_cast<size_t>(best_i)])) {
                    best_i = i;
                }
            }
            const FrontierItem item = frontier[static_cast<size_t>(best_i)];
            frontier[static_cast<size_t>(best_i)] = frontier[static_cast<size_t>(--f_size)];

            // Skip duplicate sibling under same parent.
            if (plan.find_child(item.parent, item.tok) >= 0) continue;

            // Guard trivial 3-repeat self-loop unless backed by a long verbatim match.
            if (item.depth >= 2 && item.match_len < 4) {
                const int32_t p = item.parent;
                const int32_t gp = plan.parent_idx[static_cast<size_t>(p)];
                if (gp >= 0 && plan.tokens[static_cast<size_t>(p)] == item.tok &&
                    plan.tokens[static_cast<size_t>(gp)] == item.tok) {
                    continue;
                }
            }

            const int32_t nid = plan.add_child(item.parent, item.tok, item.score, XeTreeNodeSource::SamStandalone);
            if (nid < 0) break;

            int32_t next_s = item.sam_state;
            int32_t next_mlen = item.match_len;
            while (next_s > 0 && states_[static_cast<size_t>(next_s)].top_count == 0) {
                next_s = states_[static_cast<size_t>(next_s)].link;
                next_mlen = (next_s > 0) ? states_[static_cast<size_t>(next_s)].len : 0;
            }
            push_children(nid, next_s, next_mlen, item.score, item.depth);
        }

        return plan;
    }

    // Convenience non-const wrapper that also updates proposal statistics.
    XeTreePlan propose_tree_and_count(int32_t anchor_tok, int max_nodes = 16,
                                      int min_match_override = -1) noexcept {
        XeTreePlan p = propose_tree(anchor_tok, max_nodes, min_match_override);
        if (p.num_nodes > 1) ++stats_.proposals;
        return p;
    }

    // Extract the highest-reach linear chain from the SAM (for linear-only verify engines).
    int propose_chain(int32_t anchor_tok, int32_t* out_drafts, int max_k,
                      int min_match_override = -1) const noexcept {
        if (!out_drafts || max_k <= 0) return 0;
        int32_t root_match = 0;
        int32_t cur = match_suffix_state(anchor_tok, root_match);
        const int min_m = (min_match_override >= 0) ? min_match_override : cfg_.min_match_len;
        if (cur <= 0 || root_match < min_m) return 0;

        const int cap = std::min({max_k, cfg_.max_depth, kMaxTreeNodes - 1});
        int out_len = 0;
        int32_t prev1 = anchor_tok;
        int32_t prev2 = -1;
        int32_t mlen = root_match;

        for (int step = 0; step < cap; ++step) {
            while (cur > 0 && states_[static_cast<size_t>(cur)].top_count == 0) {
                cur = states_[static_cast<size_t>(cur)].link;
                mlen = (cur > 0) ? states_[static_cast<size_t>(cur)].len : 0;
            }
            if (cur <= 0 || mlen < 1) break;
            const int32_t best_e = states_[static_cast<size_t>(cur)].top_edge[0];
            if (best_e < 0) break;
            const SamEdge& e = edges_[static_cast<size_t>(best_e)];
            if (e.tok < 0) break;
            if (step >= 2 && mlen < 4 && e.tok == prev1 && e.tok == prev2) break;
            out_drafts[out_len++] = e.tok;
            prev2 = prev1;
            prev1 = e.tok;
            cur = e.dst;
            ++mlen;
        }
        return out_len;
    }

    // Free tree-branch donor alongside DFlash-2 / MTP: merges high-confidence SAM continuation
    // branches into `primary_tree` up to `max_nodes` without overwriting or bypassing primary nodes.
    // Overlapping prefixes reuse existing nodes for free; novel SAM forks consume up to
    // `max_donate_nodes` spare slots. Returns the number of newly added donor nodes.
    int donate_branches_into(XeTreePlan& primary_tree, int max_nodes, int32_t anchor_tok,
                             int min_match_len = 3, int max_donate_nodes = 6) noexcept {
        if (primary_tree.num_nodes <= 0 || primary_tree.tokens[0] != anchor_tok) return 0;
        const int node_cap = std::clamp(max_nodes, primary_tree.num_nodes, kMaxTreeNodes);
        const int spare = std::min(node_cap - primary_tree.num_nodes, std::max(0, max_donate_nodes));
        if (spare <= 0) return 0;

        const XeTreePlan sam_tree = propose_tree(anchor_tok, std::min(node_cap, spare + 8), min_match_len);
        if (sam_tree.num_nodes <= 1) return 0;

        std::array<int32_t, kMaxTreeNodes> map_to_primary{};
        map_to_primary.fill(-1);
        map_to_primary[0] = 0;

        int added = 0;
        int shared = 0;
        for (int32_t u = 1; u < sam_tree.num_nodes; ++u) {
            const size_t uu = static_cast<size_t>(u);
            const int32_t p_sam = sam_tree.parent_idx[uu];
            const int32_t p_pri = (p_sam >= 0) ? map_to_primary[static_cast<size_t>(p_sam)] : -1;
            if (p_pri < 0) continue;

            const int32_t tok = sam_tree.tokens[uu];
            const int32_t existing = primary_tree.find_child(p_pri, tok);
            if (existing >= 0) {
                map_to_primary[uu] = existing;
                ++shared;
            } else if (added < spare && primary_tree.num_nodes < node_cap) {
                const int32_t nid = primary_tree.add_child(p_pri, tok, sam_tree.score[uu], XeTreeNodeSource::SamDonor);
                if (nid >= 0) {
                    map_to_primary[uu] = nid;
                    ++added;
                }
            }
        }
        if (added > 0 || shared > 0) {
            ++stats_.donor_merges;
            stats_.donor_nodes_added += static_cast<uint64_t>(added);
            stats_.donor_nodes_shared += static_cast<uint64_t>(shared);
        }
        return added;
    }

private:
    struct SamState {
        int32_t link = -1;
        int32_t len = 0;
        int32_t end_pos = -1;
        int32_t first_edge = -1;
        uint32_t freq = 0;
        uint32_t out_degree = 0;
        int32_t top_edge[kTopKOut] = {-1, -1, -1};
        int32_t top_count = 0;
        int32_t pad0 = 0;
        int32_t pad1 = 0;
    };
    static_assert(sizeof(SamState) == 48, "SamState must stay compact (48 B) to keep arena <= 8 MiB");

    struct SamEdge {
        int32_t state = -1;
        int32_t tok = -1;
        int32_t dst = -1;
        int32_t next_edge = -1;
        uint32_t hits = 0;
        uint32_t stamp = 0;
    };
    static_assert(sizeof(SamEdge) == 24, "SamEdge must stay compact (24 B) to keep arena <= 8 MiB");

    static SamTreeConfig sanitize_config(SamTreeConfig cfg) noexcept {
        cfg.max_states = std::clamp(cfg.max_states, 64, 65536);
        cfg.max_edges = std::clamp(cfg.max_edges, 128, 131072);
        cfg.hash_bits = std::clamp(cfg.hash_bits, 8, 18);
        // Ensure hash table has at least 2x max_edges headroom where possible.
        while ((int32_t{1} << cfg.hash_bits) < cfg.max_edges && cfg.hash_bits < 18) ++cfg.hash_bits;
        int32_t rcap = 64;
        while (rcap < cfg.ring_cap && rcap < 65536) rcap <<= 1;
        cfg.ring_cap = rcap;
        cfg.retain_on_compact = std::clamp(
            cfg.retain_on_compact, 16, std::min({cfg.ring_cap, cfg.max_states / 4, cfg.max_edges / 6}));
        cfg.max_branch = std::clamp(cfg.max_branch, 1, kTopKOut);
        cfg.min_match_len = std::clamp(cfg.min_match_len, 1, 32);
        cfg.max_depth = std::clamp(cfg.max_depth, 1, kMaxTreeNodes - 1);
        cfg.min_reach_prob = std::clamp(cfg.min_reach_prob, 0.0f, 1.0f);
        cfg.recency_boost = std::clamp(cfg.recency_boost, 0.0f, 16.0f);
        return cfg;
    }

    static inline uint64_t hash_state_tok(int32_t state, int32_t tok) noexcept {
        uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(state)) << 32) |
                     static_cast<uint64_t>(static_cast<uint32_t>(tok));
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        return k ^ (k >> 33);
    }

    void init_empty_automaton() noexcept {
        std::fill(edge_ht_.begin(), edge_ht_.end(), -1);
        num_states_ = 1;
        num_edges_ = 0;
        last_ = 0;
        states_[0] = SamState{};
        states_[0].link = -1;
        states_[0].len = 0;
        states_[0].end_pos = -1;
    }

    int32_t alloc_state(int32_t len, int32_t end_pos) noexcept {
        const int32_t idx = num_states_++;
        SamState& st = states_[static_cast<size_t>(idx)];
        st = SamState{};
        st.len = len;
        st.end_pos = end_pos;
        st.freq = 1u;
        return idx;
    }

    int32_t find_edge(int32_t state, int32_t tok) const noexcept {
        size_t slot = static_cast<size_t>(hash_state_tok(state, tok)) & ht_mask_;
        for (;;) {
            const int32_t ei = edge_ht_[slot];
            if (ei < 0) return -1;
            const SamEdge& e = edges_[static_cast<size_t>(ei)];
            if (e.state == state && e.tok == tok) return ei;
            slot = (slot + 1u) & ht_mask_;
        }
    }

    float edge_weight(const SamEdge& e) const noexcept {
        const uint32_t age = (stamp_ >= e.stamp) ? (stamp_ - e.stamp) : 0u;
        const float rec = 1.0f + cfg_.recency_boost / (1.0f + static_cast<float>(age) * (1.0f / 256.0f));
        return static_cast<float>(e.hits) * rec;
    }

    bool edge_ranks_above(const SamEdge& a, const SamEdge& b) const noexcept {
        const float wa = edge_weight(a);
        const float wb = edge_weight(b);
        if (wa != wb) return wa > wb;
        if (a.stamp != b.stamp) return a.stamp > b.stamp;
        return a.tok < b.tok;
    }

    void update_top3(int32_t state, int32_t ei) noexcept {
        SamState& st = states_[static_cast<size_t>(state)];
        int pos = -1;
        for (int i = 0; i < st.top_count; ++i) {
            if (st.top_edge[static_cast<size_t>(i)] == ei) {
                pos = i;
                break;
            }
        }
        if (pos < 0) {
            if (st.top_count < kTopKOut) {
                pos = st.top_count++;
                st.top_edge[static_cast<size_t>(pos)] = ei;
            } else {
                const int32_t worst = st.top_edge[kTopKOut - 1];
                if (!edge_ranks_above(edges_[static_cast<size_t>(ei)], edges_[static_cast<size_t>(worst)])) {
                    return;
                }
                pos = kTopKOut - 1;
                st.top_edge[static_cast<size_t>(pos)] = ei;
            }
        }
        while (pos > 0) {
            const int32_t prev = st.top_edge[static_cast<size_t>(pos - 1)];
            if (edge_ranks_above(edges_[static_cast<size_t>(ei)], edges_[static_cast<size_t>(prev)])) {
                st.top_edge[static_cast<size_t>(pos)] = prev;
                st.top_edge[static_cast<size_t>(pos - 1)] = ei;
                --pos;
            } else {
                break;
            }
        }
    }

    int32_t add_edge(int32_t state, int32_t tok, int32_t dst, uint32_t hits, uint32_t stamp) noexcept {
        const int32_t ei = num_edges_++;
        SamEdge& e = edges_[static_cast<size_t>(ei)];
        e.state = state;
        e.tok = tok;
        e.dst = dst;
        e.next_edge = states_[static_cast<size_t>(state)].first_edge;
        e.hits = hits;
        e.stamp = stamp;
        states_[static_cast<size_t>(state)].first_edge = ei;
        ++states_[static_cast<size_t>(state)].out_degree;

        size_t slot = static_cast<size_t>(hash_state_tok(state, tok)) & ht_mask_;
        while (edge_ht_[slot] >= 0) slot = (slot + 1u) & ht_mask_;
        edge_ht_[slot] = ei;

        update_top3(state, ei);
        return ei;
    }

    void touch_edge(int32_t state, int32_t ei, uint32_t stamp) noexcept {
        SamEdge& e = edges_[static_cast<size_t>(ei)];
        if (e.hits < 0xFFFFFFFEu) ++e.hits;
        e.stamp = stamp;
        update_top3(state, ei);
    }

    bool need_compact(int32_t extra_edges = 64) const noexcept {
        const int32_t ht_limit = static_cast<int32_t>((ht_mask_ + 1u) * 7u / 10u);
        const int32_t edge_limit = std::min(cfg_.max_edges, ht_limit);
        return (num_states_ + 4 >= cfg_.max_states) || (num_edges_ + extra_edges >= edge_limit);
    }

    // Bounded ring compaction: rebuilds SAM over the most recent `retain_on_compact` tokens (0 allocs).
    void compact_window() noexcept {
        ++stats_.compactions;
        init_empty_automaton();
        const size_t total_avail = std::min(ring_len_, static_cast<size_t>(cfg_.ring_cap));
        const size_t retain = std::min(total_avail, static_cast<size_t>(cfg_.retain_on_compact));
        const size_t start = ring_len_ - retain;
        for (size_t i = 0; i < retain; ++i) {
            const int32_t tok = ring_[(start + i) & ring_mask_];
            if (tok >= 0 && !extend_token_no_compact(tok)) {
                // Fail closed on unexpected rebuild overflow rather than leaving a partial automaton.
                init_empty_automaton();
                return;
            }
        }
    }

    bool extend_token_no_compact(int32_t tok) noexcept {
        if (need_compact(4)) return false;
        const uint32_t cur_stamp = ++stamp_;
        const int32_t cur_pos = static_cast<int32_t>((ring_len_ > 0 ? (ring_len_ - 1u) : 0u) & ring_mask_);
        const int32_t cur = alloc_state(states_[static_cast<size_t>(last_)].len + 1, cur_pos);
        int32_t p = last_;

        while (p != -1) {
            const int32_t e = find_edge(p, tok);
            if (e >= 0) {
                const int32_t q = edges_[static_cast<size_t>(e)].dst;
                if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len) {
                    states_[static_cast<size_t>(cur)].link = q;
                    states_[static_cast<size_t>(q)].end_pos = cur_pos;
                    if (states_[static_cast<size_t>(q)].freq < 0xFFFFFFFEu) ++states_[static_cast<size_t>(q)].freq;
                    touch_edge(p, e, cur_stamp);
                    // Also touch immediate suffix link transition if present (bounded O(1) work).
                    const int32_t pl = states_[static_cast<size_t>(p)].link;
                    if (pl >= 0) {
                        const int32_t ple = find_edge(pl, tok);
                        if (ple >= 0) touch_edge(pl, ple, cur_stamp);
                    }
                } else {
                    const uint32_t q_deg = states_[static_cast<size_t>(q)].out_degree;
                    if (need_compact(static_cast<int32_t>(q_deg) + 4)) {
                        return false;
                    }
                    const int32_t clone = alloc_state(states_[static_cast<size_t>(p)].len + 1, cur_pos);
                    states_[static_cast<size_t>(clone)].link = states_[static_cast<size_t>(q)].link;
                    states_[static_cast<size_t>(clone)].freq = states_[static_cast<size_t>(q)].freq + 1u;

                    // Copy q's outgoing edges to clone.
                    for (int32_t qe = states_[static_cast<size_t>(q)].first_edge; qe >= 0;
                         qe = edges_[static_cast<size_t>(qe)].next_edge) {
                        const SamEdge& src_e = edges_[static_cast<size_t>(qe)];
                        add_edge(clone, src_e.tok, src_e.dst, src_e.hits, src_e.stamp);
                    }

                    // Redirect transitions on tok from p.. that pointed to q -> clone.
                    while (p != -1) {
                        const int32_t pe = find_edge(p, tok);
                        if (pe >= 0 && edges_[static_cast<size_t>(pe)].dst == q) {
                            edges_[static_cast<size_t>(pe)].dst = clone;
                            touch_edge(p, pe, cur_stamp);
                            p = states_[static_cast<size_t>(p)].link;
                        } else {
                            break;
                        }
                    }
                    states_[static_cast<size_t>(q)].link = clone;
                    states_[static_cast<size_t>(cur)].link = clone;
                }
                last_ = cur;
                return true;
            }
            if (need_compact(2)) return false;
            add_edge(p, tok, cur, 1u, cur_stamp);
            p = states_[static_cast<size_t>(p)].link;
        }
        states_[static_cast<size_t>(cur)].link = 0;
        last_ = cur;
        return true;
    }

    SamTreeConfig cfg_{};
    size_t ht_mask_ = 0;
    size_t ring_mask_ = 0;
    std::vector<SamState> states_;
    std::vector<SamEdge> edges_;
    std::vector<int32_t> edge_ht_;
    std::vector<int32_t> ring_;
    int32_t num_states_ = 0;
    int32_t num_edges_ = 0;
    int32_t last_ = 0;
    size_t ring_len_ = 0;
    uint32_t stamp_ = 0;
    SamTreeStats stats_{};
};

}  // namespace xe2::core
