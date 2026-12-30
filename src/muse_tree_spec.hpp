// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure C++20 lossless coupled Gumbel-Max sampling and best-first DFlash-2 tree
// verification for Muse Glimmer 1.5 (zero Level-Zero dependencies).
//
// Mathematical guarantee (exact target marginal at any T > 0):
//   For fixed seed_key and any discrete target distribution p_target(. | y_<t),
//   let G_t(v) = -log(-log(U_t(v))) be stateless i.i.d. Gumbel(0, 1) variates
//   keyed by (seed_key, abs_pos = t, tok_id = v). Then:
//     y*_t = argmax_{v in supp(p_target)} (log p_target(v) + G_t(v))
//   has exact marginal Pr[y*_t = v] == p_target(v), independent of any draft
//   tree topology, branch count, or draft temperature. Because every verified
//   tree node computes exact causal logits for its ancestor path and uses the
//   same stateless G_{t + depth}, tree speculative decoding is bit-exact
//   (ndiff = 0) with serial coupled Gumbel-Max decoding at the same seed.

#include "sampling_params.hpp"
#include "xe_core/sam_tree_drafter.hpp"
#include "xe_core/tree_verify_driver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace xe2 {

// Shared host/device metadata for position-invariant L0 command-list replay
// and ancestor-bitmask tree attention (264 bytes, 66 int32 slots).
struct MuseStepMeta {
    static constexpr int kMaxNodes = 32;
    int32_t pos0 = 0;
    int32_t is_tree = 0; // 0 = linear causal (pos0 + m), 1 = tree (pos0 + depths[m], anc_mask[m])
    int32_t depths[kMaxNodes] = {};
    uint32_t anc_mask[kMaxNodes] = {};

    void fill_linear(int p0, int M) noexcept {
        pos0 = static_cast<int32_t>(p0);
        is_tree = 0;
        const int n = std::min(std::max(M, 0), kMaxNodes);
        for (int i = 0; i < n; ++i) {
            depths[i] = i;
            anc_mask[i] = (i == 31) ? 0xFFFFFFFFu : ((2u << static_cast<unsigned>(i)) - 1u);
        }
        for (int i = n; i < kMaxNodes; ++i) {
            depths[i] = i;
            anc_mask[i] = 0u;
        }
    }
};
static_assert(sizeof(MuseStepMeta) == (2 + 2 * MuseStepMeta::kMaxNodes) * sizeof(int32_t),
              "MuseStepMeta layout must match OpenCL int* step_meta offsets");

// Shared host/device metadata for async post-verify recorded graph replay
// (compact_kv_tree + indexed tap pack + DFlash-2 context KV ingest; 144 bytes, 36 int32 slots).
struct MusePostMeta {
    static constexpr int kMaxNodes = 32;
    int32_t pos0 = 0;
    int32_t n_commit = 0;
    int32_t do_compact = 0;
    int32_t reserved = 0;
    int32_t path_nodes[kMaxNodes] = {};

    void fill(int p0, int nc, bool compact, const int32_t* path) noexcept {
        pos0 = static_cast<int32_t>(p0);
        n_commit = static_cast<int32_t>(std::min(std::max(nc, 0), kMaxNodes));
        do_compact = compact ? 1 : 0;
        reserved = 0;
        for (int i = 0; i < n_commit; ++i) {
            path_nodes[i] = (path != nullptr) ? path[i] : i;
        }
        for (int i = n_commit; i < kMaxNodes; ++i) {
            path_nodes[i] = i;
        }
    }
};
static_assert(sizeof(MusePostMeta) == (4 + MusePostMeta::kMaxNodes) * sizeof(int32_t),
              "MusePostMeta layout must match OpenCL int* post_meta offsets");

inline uint64_t muse_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t muse_gumbel_pos_key(uint64_t seed_key, int abs_pos) noexcept {
    const uint64_t p = static_cast<uint64_t>(static_cast<uint32_t>(abs_pos));
    return muse_splitmix64(seed_key ^ (p * 0x9e3779b97f4a7c15ULL));
}

// Stateless Gumbel(0, 1) noise keyed by (pos_key, tok_id).
// Midpoint u in (0, 1) is strictly clamped below 1.0f so -log(-log(u)) is
// always finite across 202K-token vocabularies (never produces +inf / NaN).
inline float muse_gumbel_noise(uint64_t pos_key, int tok_id) noexcept {
    const uint64_t h = muse_splitmix64(pos_key ^ static_cast<uint64_t>(static_cast<uint32_t>(tok_id)));
    const float u = std::min((static_cast<float>(h >> 40) + 0.5f) * (1.0f / 16777216.0f), 0x1.fffffep-1f);
    return -std::log(-std::log(u));
}

inline float muse_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Exact finite argmax (lowest token ID wins ties).
inline int muse_argmax_finite(const float* logits, int V) noexcept {
    int best = 0;
    float bv = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && v > bv) {
            bv = v;
            best = i;
        }
    }
    return best;
}

// Build filtered support {(tok_id, logit)} matching Sampler::build_dist_from_topk:
// finite logits above max(mx - 30*T, min_p threshold), sorted by (exp weight desc, id asc),
// truncated by top_k and top_p.
inline void muse_filter_topk_support(const float* vals, const int* idxs, int K,
                                     const SamplingParams& sp,
                                     std::vector<std::pair<int, float>>& out_logits,
                                     float& out_mx) {
    out_logits.clear();
    out_mx = -std::numeric_limits<float>::infinity();
    if (K <= 0) {
        out_logits.emplace_back(0, 0.0f);
        out_mx = 0.0f;
        return;
    }
    int best_id = idxs[0];
    for (int i = 0; i < K; ++i) {
        if (std::isfinite(vals[i]) &&
            (vals[i] > out_mx || (vals[i] == out_mx && idxs[i] < best_id))) {
            out_mx = vals[i];
            best_id = idxs[i];
        }
    }
    if (!std::isfinite(out_mx)) {
        out_logits.emplace_back(idxs[0], 0.0f);
        out_mx = 0.0f;
        return;
    }
    const float inv_t = 1.0f / sp.temperature;
    if (!std::isfinite(inv_t)) {
        out_logits.emplace_back(best_id, out_mx);
        return;
    }
    const float cutoff = out_mx - 30.0f * sp.temperature;
    const bool min_p_on = sp.min_p > 0.0f;
    const float thresh = min_p_on ? std::max(cutoff, out_mx + sp.temperature * std::log(sp.min_p)) : cutoff;

    struct Cand { int id; float w; float logit; };
    std::vector<Cand> cands;
    cands.reserve(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
        const float v = vals[i];
        if (std::isfinite(v) && (min_p_on ? (v >= thresh) : (v > thresh))) {
            cands.push_back({idxs[i], std::exp((v - out_mx) * inv_t), v});
        }
    }
    if (cands.empty()) {
        out_logits.emplace_back(best_id, out_mx);
        return;
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return (a.w != b.w) ? (a.w > b.w) : (a.id < b.id);
    });
    if (sp.top_k > 0 && sp.top_k < static_cast<int>(cands.size())) {
        cands.resize(static_cast<size_t>(sp.top_k));
    }
    if (sp.top_p < 1.0f && cands.size() > 1) {
        double sum = 0.0;
        for (const auto& c : cands) sum += c.w;
        const double target = static_cast<double>(sp.top_p) * sum;
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].w;
            keep = i + 1;
            if (cum >= target) break;
        }
        cands.resize(keep);
    }
    out_logits.reserve(cands.size());
    for (const auto& c : cands) out_logits.emplace_back(c.id, c.logit);
}

// Exact coupled Gumbel-Max sample over a top-K slice (exact whenever top_k > 0 && top_k <= K,
// or when min_p proves tail_bound < thresh).
inline int muse_sample_coupled_gumbel_topk(const float* vals, const int* idxs, int K,
                                           const SamplingParams& sp,
                                           uint64_t seed_key, int abs_pos) {
    if (K <= 0) return 0;
    if (sp.temperature <= 0.0f) {
        int best = idxs[0];
        float bv = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < K; ++i) {
            if (std::isfinite(vals[i]) && (vals[i] > bv || (vals[i] == bv && idxs[i] < best))) {
                bv = vals[i];
                best = idxs[i];
            }
        }
        return best;
    }
    std::vector<std::pair<int, float>> sup;
    float mx = 0.0f;
    muse_filter_topk_support(vals, idxs, K, sp, sup, mx);
    if (sup.size() == 1) return sup[0].first;
    const float inv_t = 1.0f / sp.temperature;
    const uint64_t pkey = muse_gumbel_pos_key(seed_key, abs_pos);
    int best_id = sup[0].first;
    float best_sc = -std::numeric_limits<float>::infinity();
    for (const auto& kv : sup) {
        const float sc = (kv.second - mx) * inv_t + muse_gumbel_noise(pkey, kv.first);
        if (sc > best_sc || (sc == best_sc && kv.first < best_id)) {
            best_sc = sc;
            best_id = kv.first;
        }
    }
    return best_id;
}

// Exact coupled Gumbel-Max sample over full vocabulary logits [V].
inline int muse_sample_coupled_gumbel_full(const float* logits, int V,
                                           const SamplingParams& sp,
                                           uint64_t seed_key, int abs_pos) {
    if (V <= 0) return 0;
    if (sp.temperature <= 0.0f) return muse_argmax_finite(logits, V);

    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > mx) mx = logits[i];
    }
    if (!std::isfinite(mx)) return 0;
    const float inv_t = 1.0f / sp.temperature;
    if (!std::isfinite(inv_t)) return muse_argmax_finite(logits, V);

    const float cutoff = mx - 30.0f * sp.temperature;
    const bool min_p_on = sp.min_p > 0.0f;
    const float thresh = min_p_on ? std::max(cutoff, mx + sp.temperature * std::log(sp.min_p)) : cutoff;

    // Fast path when neither top_k nor top_p truncates: single O(V) pass with zero sorting!
    if (sp.top_k <= 0 && sp.top_p >= 1.0f) {
        const uint64_t pkey = muse_gumbel_pos_key(seed_key, abs_pos);
        int best_id = 0;
        float best_sc = -std::numeric_limits<float>::infinity();
        bool found = false;
        for (int i = 0; i < V; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v) || !(min_p_on ? (v >= thresh) : (v > thresh))) continue;
            const float sc = (v - mx) * inv_t + muse_gumbel_noise(pkey, i);
            if (!found || sc > best_sc || (sc == best_sc && i < best_id)) {
                best_sc = sc;
                best_id = i;
                found = true;
            }
        }
        return found ? best_id : muse_argmax_finite(logits, V);
    }

    struct Cand { int id; float w; float logit; };
    std::vector<Cand> cands;
    cands.reserve(256);
    for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && (min_p_on ? (v >= thresh) : (v > thresh))) {
            cands.push_back({i, std::exp((v - mx) * inv_t), v});
        }
    }
    if (cands.empty()) return muse_argmax_finite(logits, V);
    const auto cmp = [](const Cand& a, const Cand& b) {
        return (a.w != b.w) ? (a.w > b.w) : (a.id < b.id);
    };
    if (sp.top_k > 0 && sp.top_k < static_cast<int>(cands.size())) {
        std::partial_sort(cands.begin(), cands.begin() + sp.top_k, cands.end(), cmp);
        cands.resize(static_cast<size_t>(sp.top_k));
    } else if (sp.top_p < 1.0f) {
        std::sort(cands.begin(), cands.end(), cmp);
    }
    if (sp.top_p < 1.0f && cands.size() > 1) {
        double sum = 0.0;
        for (const auto& c : cands) sum += c.w;
        const double target = static_cast<double>(sp.top_p) * sum;
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].w;
            keep = i + 1;
            if (cum >= target) break;
        }
        cands.resize(keep);
    }
    if (cands.size() == 1) return cands[0].id;
    const uint64_t pkey = muse_gumbel_pos_key(seed_key, abs_pos);
    int best_id = cands[0].id;
    float best_sc = -std::numeric_limits<float>::infinity();
    for (const auto& c : cands) {
        const float sc = (c.logit - mx) * inv_t + muse_gumbel_noise(pkey, c.id);
        if (sc > best_sc || (sc == best_sc && c.id < best_id)) {
            best_sc = sc;
            best_id = c.id;
        }
    }
    return best_id;
}

// Topological speculative verification tree (root at index 0, parents[i] < i).
struct MuseTreePlan {
    static constexpr int kMaxNodes = MuseStepMeta::kMaxNodes;
    int num_nodes = 0;
    std::array<int32_t, kMaxNodes> tokens{};
    std::array<int32_t, kMaxNodes> parents{};
    std::array<int32_t, kMaxNodes> depths{};
    std::array<uint32_t, kMaxNodes> anc_mask{};
    std::array<float, kMaxNodes> node_logp{};

    void clear() { num_nodes = 0; }

    void init_root(int anchor_tok) {
        num_nodes = 1;
        tokens[0] = static_cast<int32_t>(anchor_tok);
        parents[0] = -1;
        depths[0] = 0;
        anc_mask[0] = 1u;
        node_logp[0] = 0.0f;
    }

    int add_child(int parent_idx, int tok_id, float logp = -1e9f) {
        const int idx = num_nodes++;
        tokens[static_cast<size_t>(idx)] = static_cast<int32_t>(tok_id);
        parents[static_cast<size_t>(idx)] = static_cast<int32_t>(parent_idx);
        depths[static_cast<size_t>(idx)] = depths[static_cast<size_t>(parent_idx)] + 1;
        anc_mask[static_cast<size_t>(idx)] =
            anc_mask[static_cast<size_t>(parent_idx)] | (1u << static_cast<unsigned>(idx));
        node_logp[static_cast<size_t>(idx)] = logp;
        return idx;
    }

    void init_linear(int anchor_tok, const int32_t* drafts, int k) {
        init_root(anchor_tok);
        const int take = std::min(k, kMaxNodes - 1);
        for (int i = 0; i < take; ++i) add_child(i, drafts[i]);
    }

    bool is_linear_chain() const {
        for (int i = 1; i < num_nodes; ++i) {
            if (parents[static_cast<size_t>(i)] != i - 1) return false;
        }
        return true;
    }

    void fill_step_meta(int pos0, MuseStepMeta& meta) const {
        meta.pos0 = static_cast<int32_t>(pos0);
        meta.is_tree = is_linear_chain() ? 0 : 1;
        for (int i = 0; i < num_nodes; ++i) {
            meta.depths[i] = depths[static_cast<size_t>(i)];
            meta.anc_mask[i] = anc_mask[static_cast<size_t>(i)];
        }
        for (int i = num_nodes; i < kMaxNodes; ++i) {
            meta.depths[i] = i;
            meta.anc_mask[i] = 0u;
        }
    }
};

// Best-first DFlash-2 candidate tree builder over the unary + bigram selector lattice.
// When sp.temperature > 0 && use_tree_noise, frontier scoring incorporates the exact
// stateless coupled Gumbel(0, 1) noise at each depth (anchor_pos + d), focusing tree
// branches on the exact realizations that coupled Gumbel-Max favors at target verify.
inline void muse_build_dflash_tree(int anchor_tok, int anchor_pos,
                                   int k_depth, int tree_width,
                                   const int* cand_id, const float* unary, int top_k,
                                   const uint16_t* sel_h_bf16,
                                   const uint16_t* pred_cb_bf16,
                                   const uint16_t* succ_cb_bf16,
                                   int rank, int V,
                                   const SamplingParams& sp,
                                   float tree_temp, bool use_tree_noise,
                                   uint64_t seed_key,
                                   MuseTreePlan& out_plan,
                                   float tree_slope = 0.0f) {
    out_plan.init_root(anchor_tok);
    if (k_depth <= 0 || tree_width <= 0 || top_k <= 0) return;

    const int max_nodes = std::min(tree_width + 1, MuseTreePlan::kMaxNodes);
    const float t_tree = std::max(tree_temp, 0.05f);
    const bool noisy = (sp.temperature > 0.0f) && use_tree_noise;
    const float t_draft = std::max(sp.temperature, 0.05f);
    // Only apply top_p truncation when top_k covers the sampler's full top_k (or >= 64) to avoid
    // over-truncating a 16-candidate shortlist whose probability mass is already renormalized.
    const bool can_filter_nuc = (sp.top_k > 0 && sp.top_k <= top_k) || (top_k >= 64);

    struct FrontierItem {
        float prio;
        int parent;
        int depth_slot; // 0 .. k_depth - 1
        int tok;
        bool operator<(const FrontierItem& o) const {
            if (prio != o.prio) return prio < o.prio;
            if (depth_slot != o.depth_slot) return depth_slot > o.depth_slot;
            return tok > o.tok;
        }
    };

    std::priority_queue<FrontierItem> pq;
    std::vector<float> ph(static_cast<size_t>(std::max(rank, 1)), 0.0f);
    std::vector<float> raw(static_cast<size_t>(top_k), 0.0f);
    std::vector<float> sc(static_cast<size_t>(top_k), 0.0f);
    std::vector<std::pair<int, float>> sup;
    sup.reserve(static_cast<size_t>(top_k));
    std::vector<uint64_t> pos_keys(static_cast<size_t>(k_depth), 0ULL);
    if (noisy) {
        for (int d = 0; d < k_depth; ++d) {
            pos_keys[static_cast<size_t>(d)] = muse_gumbel_pos_key(seed_key, anchor_pos + d);
        }
    }

    auto expand = [&](int parent_idx, int prev_tok, int dslot, float parent_logp) {
        if (dslot >= k_depth) return;
        const bool have_cb = (rank > 0 && sel_h_bf16 != nullptr &&
                              pred_cb_bf16 != nullptr && succ_cb_bf16 != nullptr);
        if (have_cb && prev_tok >= 0 && prev_tok < V) {
            const uint16_t* hrow = sel_h_bf16 + static_cast<size_t>(dslot) * static_cast<size_t>(rank);
            const uint16_t* prow = pred_cb_bf16 + static_cast<size_t>(prev_tok) * static_cast<size_t>(rank);
            for (int r = 0; r < rank; ++r) {
                ph[static_cast<size_t>(r)] = muse_bf16_to_f32(prow[r]) * muse_bf16_to_f32(hrow[r]);
            }
        } else {
            std::fill(ph.begin(), ph.end(), 0.0f);
        }

        const int* cid_row = cand_id + static_cast<size_t>(dslot) * static_cast<size_t>(top_k);
        const float* un_row = unary + static_cast<size_t>(dslot) * static_cast<size_t>(top_k);
        float max_raw = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < top_k; ++c) {
            const int cid = cid_row[c];
            float dot = 0.0f;
            if (have_cb && cid >= 0 && cid < V) {
                const uint16_t* srow = succ_cb_bf16 + static_cast<size_t>(cid) * static_cast<size_t>(rank);
                for (int r = 0; r < rank; ++r) {
                    dot += ph[static_cast<size_t>(r)] * muse_bf16_to_f32(srow[r]);
                }
            }
            raw[static_cast<size_t>(c)] = un_row[c] + dot;
            if (raw[static_cast<size_t>(c)] > max_raw) max_raw = raw[static_cast<size_t>(c)];
        }

        const float t_d = std::clamp(t_tree + tree_slope * static_cast<float>(dslot), 0.05f, 10.0f);
        const float inv_tt = 1.0f / t_d;

        if (noisy) {
            // Filter to exact target nucleus support (when un-truncated) BEFORE adding coupled Gumbel(0, 1)
            // noise so zero-probability tail tokens outside top_p/top_k cannot steal tree nodes.
            sup.clear();
            float mx_sup = max_raw;
            if (can_filter_nuc) {
                muse_filter_topk_support(raw.data(), cid_row, top_k, sp, sup, mx_sup);
            } else {
                for (int c = 0; c < top_k; ++c) {
                    if (cid_row[c] >= 0 && std::isfinite(raw[static_cast<size_t>(c)])) {
                        sup.emplace_back(cid_row[c], raw[static_cast<size_t>(c)]);
                    }
                }
            }
            if (sup.empty()) return;
            if (sup.size() == 1) {
                if (sup[0].first >= 0) pq.push({parent_logp, parent_idx, dslot, sup[0].first});
                return;
            }
            const float inv_td = 1.0f / t_draft;
            float sum_q = 0.0f;
            for (const auto& kv : sup) {
                sum_q += std::exp((kv.second - mx_sup) * inv_td);
            }
            const float log_z_q = std::log(std::max(sum_q, 1e-30f));
            const uint64_t pkey = pos_keys[static_cast<size_t>(dslot)];
            const size_t n_sup = sup.size();
            float max_g = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < n_sup; ++i) {
                const float log_q = (sup[i].second - mx_sup) * inv_td - log_z_q;
                const float g = log_q + muse_gumbel_noise(pkey, sup[i].first);
                sc[i] = g;
                if (g > max_g) max_g = g;
            }
            float sum_b = 0.0f;
            for (size_t i = 0; i < n_sup; ++i) sum_b += std::exp((sc[i] - max_g) * inv_tt);
            const float log_z_b = std::log(std::max(sum_b, 1e-30f));
            for (size_t i = 0; i < n_sup; ++i) {
                const int cid = sup[i].first;
                if (cid < 0) continue;
                bool dup = false;
                for (size_t j = 0; j < i; ++j) if (sup[j].first == cid) { dup = true; break; }
                if (dup) continue;
                const float lp = (sc[i] - max_g) * inv_tt - log_z_b;
                pq.push({parent_logp + lp, parent_idx, dslot, cid});
            }
        } else {
            float sum_b = 0.0f;
            for (int c = 0; c < top_k; ++c) sum_b += std::exp((raw[static_cast<size_t>(c)] - max_raw) * inv_tt);
            const float log_z_b = std::log(std::max(sum_b, 1e-30f));
            for (int c = 0; c < top_k; ++c) {
                const int cid = cid_row[c];
                if (cid < 0) continue;
                bool dup = false;
                for (int j = 0; j < c; ++j) if (cid_row[j] == cid) { dup = true; break; }
                if (dup) continue;
                const float lp = (raw[static_cast<size_t>(c)] - max_raw) * inv_tt - log_z_b;
                pq.push({parent_logp + lp, parent_idx, dslot, cid});
            }
        }
    };

    expand(0, anchor_tok, 0, 0.0f);
    while (out_plan.num_nodes < max_nodes && !pq.empty()) {
        const FrontierItem it = pq.top();
        pq.pop();
        // Prevent duplicate sibling tokens under the same parent.
        bool dup_sib = false;
        for (int i = it.parent + 1; i < out_plan.num_nodes; ++i) {
            if (out_plan.parents[static_cast<size_t>(i)] == it.parent &&
                out_plan.tokens[static_cast<size_t>(i)] == it.tok) {
                dup_sib = true;
                break;
            }
        }
        if (dup_sib) continue;
        const int nid = out_plan.add_child(it.parent, it.tok, it.prio);
        expand(nid, it.tok, it.depth_slot + 1, it.prio);
    }
}

// Graft a high-confidence suffix/n-gram continuation branch into an existing MuseTreePlan
// without exceeding max_nodes (zero extra verify rows/GPU time, 100% lossless ndiff=0 under
// both greedy and coupled Gumbel-Max verification). Only fills free capacity or replaces
// strictly lower-probability leaf nodes (never disturbs high-confidence DFlash spine nodes).
inline int muse_graft_suffix_into_tree(MuseTreePlan& plan, int max_nodes,
                                       const int32_t* suffix_toks, int suffix_len,
                                       float step_accept_prob, int max_graft = 6,
                                       float margin_logp = 0.15f) {
    if (plan.num_nodes <= 0 || !suffix_toks || suffix_len <= 0 || max_graft <= 0) return 0;
    const int cap = std::min(max_nodes, MuseTreePlan::kMaxNodes);
    if (cap <= 1) return 0;

    // 1. Follow any prefix of suffix_toks already present in plan (zero slots spent).
    int cur = 0;
    int j = 0;
    while (j < suffix_len) {
        int found = -1;
        for (int c = cur + 1; c < plan.num_nodes; ++c) {
            if (plan.parents[static_cast<size_t>(c)] == cur &&
                plan.tokens[static_cast<size_t>(c)] == suffix_toks[j]) {
                found = c;
                break;
            }
        }
        if (found < 0) break;
        cur = found;
        ++j;
    }
    if (j >= suffix_len) return 0;

    const float step_lp = std::log(std::clamp(step_accept_prob, 0.05f, 0.99f));
    float branch_lp = plan.node_logp[static_cast<size_t>(cur)];
    int grafted = 0;

    while (j < suffix_len && grafted < max_graft) {
        const int32_t tok = suffix_toks[j];
        if (tok < 0 || plan.depths[static_cast<size_t>(cur)] + 1 >= cap) break;
        branch_lp += step_lp;

        // Guard against duplicate sibling under cur.
        bool dup = false;
        for (int c = cur + 1; c < plan.num_nodes; ++c) {
            if (plan.parents[static_cast<size_t>(c)] == cur &&
                plan.tokens[static_cast<size_t>(c)] == tok) {
                cur = c;
                dup = true;
                break;
            }
        }
        if (dup) {
            ++j;
            continue;
        }

        if (plan.num_nodes >= cap) {
            // Find the lowest-logp leaf (no children) that is not `cur`.
            std::array<bool, MuseTreePlan::kMaxNodes> has_child{};
            for (int i = 1; i < plan.num_nodes; ++i) {
                const int p = plan.parents[static_cast<size_t>(i)];
                if (p >= 0 && p < plan.num_nodes) has_child[static_cast<size_t>(p)] = true;
            }
            int victim = -1;
            float worst_lp = std::numeric_limits<float>::infinity();
            for (int i = 1; i < plan.num_nodes; ++i) {
                if (has_child[static_cast<size_t>(i)] || i == cur) continue;
                const float lp = plan.node_logp[static_cast<size_t>(i)];
                if (lp < worst_lp) {
                    worst_lp = lp;
                    victim = i;
                }
            }
            if (victim < 0 || worst_lp > -3.0f || branch_lp <= worst_lp + margin_logp) break;

            // Remove leaf `victim` while preserving strict topological order (parents[i] < i).
            for (int i = victim; i + 1 < plan.num_nodes; ++i) {
                plan.tokens[static_cast<size_t>(i)] = plan.tokens[static_cast<size_t>(i + 1)];
                int p = plan.parents[static_cast<size_t>(i + 1)];
                if (p > victim) --p;
                plan.parents[static_cast<size_t>(i)] = p;
                plan.depths[static_cast<size_t>(i)] = plan.depths[static_cast<size_t>(i + 1)];
                plan.node_logp[static_cast<size_t>(i)] = plan.node_logp[static_cast<size_t>(i + 1)];
            }
            --plan.num_nodes;
            if (cur > victim) --cur;
            plan.anc_mask[0] = 1u;
            for (int i = 1; i < plan.num_nodes; ++i) {
                const int p = plan.parents[static_cast<size_t>(i)];
                plan.anc_mask[static_cast<size_t>(i)] =
                    plan.anc_mask[static_cast<size_t>(p)] | (1u << static_cast<unsigned>(i));
            }
        }

        cur = plan.add_child(cur, tok, branch_lp);
        ++grafted;
        ++j;
    }
    return grafted;
}

struct MuseTreeVerifyResult {
    int n_acc = 0;                                        // number of accepted draft tokens
    int bonus = 0;                                        // target token sampled from the last matched node
    std::array<int32_t, MuseTreePlan::kMaxNodes> path{};  // node indices [0 .. n_acc] (path[0] == 0)
    std::array<int32_t, MuseTreePlan::kMaxNodes> accepted_tokens{}; // [0 .. n_acc - 1]

    bool needs_compact(int n_commit) const {
        for (int i = 0; i < n_commit; ++i) {
            if (path[static_cast<size_t>(i)] != i) return true;
        }
        return false;
    }
};

// Walk verified tree from root (node 0) using any deterministic per-node sampler
// `sample_node(int node_idx, int abs_pos) -> int`.
// Works identically for greedy (T = 0) and lossless coupled Gumbel-Max (T > 0).
template <class SampleNodeFn>
inline MuseTreeVerifyResult muse_verify_tree_walk(const MuseTreePlan& plan, int anchor_pos,
                                                  SampleNodeFn&& sample_node) {
    MuseTreeVerifyResult res;
    if (plan.num_nodes <= 0) return res;
    int cur = 0;
    res.path[0] = 0;
    while (true) {
        const int abs_pos = anchor_pos + plan.depths[static_cast<size_t>(cur)];
        const int y_star = sample_node(cur, abs_pos);
        int matched_child = -1;
        for (int c = cur + 1; c < plan.num_nodes; ++c) {
            if (plan.parents[static_cast<size_t>(c)] == cur &&
                plan.tokens[static_cast<size_t>(c)] == y_star) {
                matched_child = c;
                break;
            }
        }
        if (matched_child >= 0) {
            res.accepted_tokens[static_cast<size_t>(res.n_acc)] = static_cast<int32_t>(y_star);
            ++res.n_acc;
            res.path[static_cast<size_t>(res.n_acc)] = static_cast<int32_t>(matched_child);
            cur = matched_child;
        } else {
            res.bonus = y_star;
            break;
        }
    }
    return res;
}

// Convert MuseTreePlan <-> xe2::core::XeTreePlan for universal SAM branch donation & TreeVerifyDriver.
inline void muse_plan_to_xe_tree(const MuseTreePlan& src, xe2::core::XeTreePlan& dst) noexcept {
    dst.clear();
    if (src.num_nodes <= 0) return;
    dst.num_nodes = std::min(src.num_nodes, xe2::core::kMaxTreeNodes);
    for (int i = 0; i < dst.num_nodes; ++i) {
        const size_t ui = static_cast<size_t>(i);
        dst.tokens[ui] = src.tokens[ui];
        dst.parent_idx[ui] = src.parents[ui];
        dst.depth[ui] = src.depths[ui];
        dst.tree_mask[ui] = src.anc_mask[ui];
        dst.score[ui] = (i == 0) ? 1.0f : 0.5f;
        dst.source[ui] = (i == 0) ? xe2::core::XeTreeNodeSource::Root : xe2::core::XeTreeNodeSource::Primary;
    }
}

inline void xe_tree_to_muse_plan(const xe2::core::XeTreePlan& src, MuseTreePlan& dst) noexcept {
    dst.clear();
    if (src.num_nodes <= 0) return;
    dst.num_nodes = std::min(src.num_nodes, MuseTreePlan::kMaxNodes);
    for (int i = 0; i < dst.num_nodes; ++i) {
        const size_t ui = static_cast<size_t>(i);
        dst.tokens[ui] = src.tokens[ui];
        dst.parents[ui] = src.parent_idx[ui];
        dst.depths[ui] = src.depth[ui];
        dst.anc_mask[ui] = src.tree_mask[ui];
    }
}

// Merge high-confidence SAM suffix-automaton donor branches into unused slots of `plan` (0 B VRAM, < 20 us).
inline int muse_donate_sam_branches(xe2::core::SAMTreeDrafter& sam, MuseTreePlan& plan,
                                    int max_nodes, int min_match_len = 3, int max_donate_nodes = 6) noexcept {
    if (plan.num_nodes <= 0 || plan.num_nodes >= max_nodes) return 0;
    xe2::core::XeTreePlan xp;
    muse_plan_to_xe_tree(plan, xp);
    const int added = sam.donate_branches_into(xp, std::min(max_nodes, MuseTreePlan::kMaxNodes),
                                               xp.tokens[0], min_match_len, max_donate_nodes);
    if (added > 0) {
        xe_tree_to_muse_plan(xp, plan);
    }
    return added;
}

// Universal TreeVerifyDriver bridge for MuseTreePlan: supports greedy (T=0) and Coupled Gumbel-Max (T>0)
// with immediate EOS break, max_tokens clamp, and alias-safe KvRemapPlan.
template <class SampleNodeFn, class IsEosFn, class OnAcceptFn>
inline xe2::core::TreeVerifyResult muse_verify_tree_with_driver(
    const MuseTreePlan& plan, int anchor_pos, SampleNodeFn&& sample_node,
    int emitted_so_far, int max_tokens, bool stop_on_eos,
    IsEosFn&& is_eos, OnAcceptFn&& on_accept) {
    xe2::core::XeTreePlan xp;
    muse_plan_to_xe_tree(plan, xp);
    return xe2::core::TreeVerifyDriver::verify_walk(
        xp, static_cast<int32_t>(anchor_pos),
        std::forward<SampleNodeFn>(sample_node),
        static_cast<int32_t>(emitted_so_far), static_cast<int32_t>(max_tokens),
        stop_on_eos, std::forward<IsEosFn>(is_eos), std::forward<OnAcceptFn>(on_accept));
}

} // namespace xe2
