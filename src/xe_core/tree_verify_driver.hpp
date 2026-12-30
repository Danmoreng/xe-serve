// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: Universal Coupled-Gumbel & Greedy Tree Verification Driver.
//
// Lifts position-keyed Coupled Gumbel-Max (src/xe_core/coupled_gumbel.hpp) into a single,
// engine-agnostic tree verification engine supporting:
//   - Greedy (T == 0) AND Coupled Gumbel-Max (T > 0, top_k, top_p, min_p), mathematically
//     guaranteed bit-identical (ndiff = 0) against serial decoding across arbitrary branching
//     trees up to M = 32 nodes.
//   - Exact history penalties (presence_penalty, frequency_penalty, repetition_penalty,
//     penalty_last_n, logit_bias, suppressed_token_id): advances penalty state step-by-step
//     along the winning tree path so child nodes see the exact same penalized logits as serial.
//   - Immediate EOS break + max_tokens clamping (exact clamp_spec_accepted_tokens semantics) +
//     winning-path extraction (accepted_node_indices, bonus_token, alias-safe KvRemapPlan).
//
// Zero virtual dispatch, zero <string>/<iostream>/<mutex>/<unordered_map>/<functional>.

#include "xe_core/coupled_gumbel.hpp"
#include "xe_core/sam_tree_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace xe2::core {

// Canonical domain-separated request seed key for universal Coupled Gumbel-Max tree verification.
inline constexpr uint64_t tree_gumbel_seed_key(uint64_t seed) noexcept {
    return splitmix64(seed ^ 0x586554726565476dULL);
}

// Lightweight sampling parameters struct (duck-type compatible with xe2::SamplingParams).
struct TreeSamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    uint64_t seed = 42;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int32_t penalty_last_n = 64;
    float repetition_penalty = 1.0f;
    int32_t suppressed_token_id = -1;
    std::vector<std::pair<int32_t, float>> logit_bias;

    bool has_history_penalties() const noexcept {
        return presence_penalty != 0.0f || frequency_penalty != 0.0f || repetition_penalty != 1.0f;
    }

    bool has_penalties() const noexcept {
        return has_history_penalties() || !logit_bias.empty();
    }

    template <class SpT>
    static TreeSamplingParams from(const SpT& sp) {
        TreeSamplingParams out;
        out.temperature = sp.temperature;
        out.top_p = sp.top_p;
        out.top_k = static_cast<int32_t>(sp.top_k);
        out.seed = sp.seed;
        out.min_p = sp.min_p;
        out.presence_penalty = sp.presence_penalty;
        out.frequency_penalty = sp.frequency_penalty;
        out.penalty_last_n = static_cast<int32_t>(sp.penalty_last_n);
        out.repetition_penalty = sp.repetition_penalty;
        out.suppressed_token_id = static_cast<int32_t>(sp.suppressed_token_id);
        out.logit_bias.assign(sp.logit_bias.begin(), sp.logit_bias.end());
        return out;
    }
};

// Flat open-addressed token penalty state (zero <unordered_map>, exact math parity with TokenPenaltyState).
class TreePenaltyState {
public:
    void clear() noexcept {
        table_.clear();
        active_tokens_.clear();
        recent_.clear();
        oldest_recent_ = 0;
        used_slots_ = 0;
    }

    bool empty() const noexcept { return active_tokens_.empty(); }

    void seed_prompt(std::span<const int32_t> prompt) {
        for (int32_t tok : prompt) {
            if (tok < 0) continue;
            Entry& e = get_or_insert(tok);
            e.seen = 1u;
        }
    }

    void seed_prompt(const std::vector<int>& prompt) {
        for (int tok : prompt) {
            if (tok < 0) continue;
            Entry& e = get_or_insert(static_cast<int32_t>(tok));
            e.seen = 1u;
        }
    }

    template <class ParamsT>
    void push_generated(int32_t token, const ParamsT& p) {
        if (token < 0) return;
        Entry& e = get_or_insert(token);
        ++e.gen_count;

        if (p.penalty_last_n <= 0 || (p.frequency_penalty == 0.0f && p.presence_penalty == 0.0f)) {
            return;
        }
        const size_t win = static_cast<size_t>(p.penalty_last_n);
        if (recent_.size() < win) {
            recent_.push_back(token);
            return;
        }
        const int32_t evicted = recent_[oldest_recent_];
        if (Entry* ev = find_mut(evicted)) {
            if (p.repetition_penalty != 1.0f) ev->seen = 1u;
            if (ev->gen_count > 0) --ev->gen_count;
        }
        recent_[oldest_recent_] = token;
        if (++oldest_recent_ == recent_.size()) oldest_recent_ = 0;
    }

    template <class ParamsT>
    static float penalized(float logit, int32_t count, const ParamsT& p) noexcept {
        if (!std::isfinite(logit)) return logit;
        double v = static_cast<double>(logit);
        v = (v > 0.0) ? (v / static_cast<double>(p.repetition_penalty))
                      : (v * static_cast<double>(p.repetition_penalty));
        if (count > 0) {
            v -= static_cast<double>(p.presence_penalty) +
                 static_cast<double>(p.frequency_penalty) * static_cast<double>(count);
        }
        constexpr double kLimit = static_cast<double>(std::numeric_limits<float>::max());
        return static_cast<float>(std::clamp(v, -kLimit, kLimit));
    }

    template <class ParamsT>
    float penalized_logit(int32_t token, float logit, const ParamsT& p) const noexcept {
        const Entry* e = find(token);
        if (!e) return logit;
        if (e->gen_count > 0) return penalized(logit, e->gen_count, p);
        if (p.repetition_penalty != 1.0f && e->seen != 0u) return penalized(logit, 0, p);
        return logit;
    }

    template <class ParamsT>
    void apply_to_logits(float* logits, int32_t vocab, const ParamsT& p) const noexcept {
        if (!logits || vocab <= 0) return;
        for (int32_t tok : active_tokens_) {
            if (tok < 0 || tok >= vocab) continue;
            const Entry* e = find(tok);
            if (!e) continue;
            if (e->gen_count > 0) {
                logits[tok] = penalized(logits[tok], e->gen_count, p);
            } else if (p.repetition_penalty != 1.0f && e->seen != 0u) {
                logits[tok] = penalized(logits[tok], 0, p);
            }
        }
        for (const auto& [id, bias] : p.logit_bias) {
            if (id < 0 || id >= vocab) continue;
            if (bias <= -100.0f) logits[id] = -std::numeric_limits<float>::infinity();
            else if (std::isfinite(logits[id])) logits[id] += bias;
        }
    }

    const std::vector<int32_t>& recent_tokens() const noexcept { return recent_; }

private:
    struct Entry {
        int32_t tok = -1;
        int32_t gen_count = 0;
        uint8_t seen = 0;
    };

    static size_t hash_tok(int32_t tok) noexcept {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tok)) * 0x9e3779b97f4a7c15ULL;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        return static_cast<size_t>(x ^ (x >> 33));
    }

    void grow() {
        const size_t new_cap = table_.empty() ? 128u : (table_.size() * 2u);
        std::vector<Entry> nt(new_cap);
        const size_t mask = new_cap - 1u;
        for (const Entry& e : table_) {
            if (e.tok < 0) continue;
            size_t slot = hash_tok(e.tok) & mask;
            while (nt[slot].tok >= 0) slot = (slot + 1u) & mask;
            nt[slot] = e;
        }
        table_.swap(nt);
    }

    Entry& get_or_insert(int32_t tok) {
        if (table_.empty() || (used_slots_ + 1u) * 10u >= table_.size() * 6u) {
            grow();
        }
        const size_t mask = table_.size() - 1u;
        size_t slot = hash_tok(tok) & mask;
        for (;;) {
            Entry& e = table_[slot];
            if (e.tok == tok) return e;
            if (e.tok < 0) {
                e.tok = tok;
                e.gen_count = 0;
                e.seen = 0;
                ++used_slots_;
                active_tokens_.push_back(tok);
                return e;
            }
            slot = (slot + 1u) & mask;
        }
    }

    const Entry* find(int32_t tok) const noexcept {
        if (table_.empty() || tok < 0) return nullptr;
        const size_t mask = table_.size() - 1u;
        size_t slot = hash_tok(tok) & mask;
        for (;;) {
            const Entry& e = table_[slot];
            if (e.tok < 0) return nullptr;
            if (e.tok == tok) return &e;
            slot = (slot + 1u) & mask;
        }
    }

    Entry* find_mut(int32_t tok) noexcept {
        return const_cast<Entry*>(find(tok));
    }

    std::vector<Entry> table_;
    std::vector<int32_t> active_tokens_;
    std::vector<int32_t> recent_;
    size_t oldest_recent_ = 0;
    size_t used_slots_ = 0;
};

// One in-place, alias-safe KV cache compaction copy: copy slot `src_pos` -> `dst_pos`.
// Ascending path order ONLY: winning-path node indices must be strictly increasing
// (`0 <= p[0] < p[1] < ... < kMaxTreeNodes` with `p[d] >= d`) so executing ops in ascending
// order satisfies `src_node > dst_offset` and never clobbers unread slots.
struct KvRemapOp {
    int32_t src_node = 0;
    int32_t dst_offset = 0;
    int32_t src_pos = 0;
    int32_t dst_pos = 0;
};

struct KvRemapPlan {
    int32_t pos0 = 0;
    int32_t n_commit = 0;
    int32_t rollback_pos = 0;
    int32_t num_copies = 0;
    bool needs_compact = false;
    bool valid = true;
    std::array<KvRemapOp, kMaxTreeNodes> ops{};

    // Verify ascending-order alias-safety invariant across all emitted copy operations.
    bool is_ascending_alias_safe() const noexcept {
        if (!valid || num_copies < 0 || num_copies > kMaxTreeNodes) return false;
        int32_t prev_dst = -1;
        int32_t prev_src = -1;
        for (int32_t i = 0; i < num_copies; ++i) {
            const KvRemapOp& op = ops[static_cast<size_t>(i)];
            if (op.dst_offset <= prev_dst || op.src_node <= prev_src ||
                op.src_node <= op.dst_offset || op.src_node >= kMaxTreeNodes ||
                op.src_pos != pos0 + op.src_node || op.dst_pos != pos0 + op.dst_offset) {
                return false;
            }
            prev_dst = op.dst_offset;
            prev_src = op.src_node;
        }
        return true;
    }
};

struct TreeVerifyResult {
    int32_t raw_accepted = 0;
    int32_t accepted = 0;
    int32_t bonus_token = 0;
    int32_t n_commit = 0;
    bool clamped = false;
    bool hit_eos = false;
    std::array<int32_t, kMaxTreeNodes> accepted_node_indices{};  // [0 .. n_commit - 1], root 0 first
    std::array<int32_t, kMaxTreeNodes> accepted_tokens{};        // [0 .. accepted - 1]
    KvRemapPlan kv_remap_plan{};

    bool needs_compact() const noexcept { return kv_remap_plan.valid && kv_remap_plan.needs_compact; }
};

// Build an exact alias-safe KV remap plan from winning path node indices [0 .. n_commit - 1].
// Fails closed (`valid = false`, `num_copies = 0`, `needs_compact = false`) if `path_nodes` is
// non-ascending or out of range so in-place compaction can never alias/clobber unread KV slots.
inline KvRemapPlan build_kv_remap_plan(int32_t pos0, const int32_t* path_nodes, int32_t n_commit) noexcept {
    KvRemapPlan plan{};
    plan.pos0 = pos0;
    if (n_commit < 0 || n_commit > static_cast<int32_t>(kMaxTreeNodes)) {
        plan.valid = false;
        plan.rollback_pos = pos0;
        return plan;
    }
    plan.n_commit = n_commit;
    plan.rollback_pos = pos0 + plan.n_commit;
    if (plan.n_commit == 0) return plan;
    if (!path_nodes) {
        plan.valid = false;
        plan.n_commit = 0;
        plan.rollback_pos = pos0;
        return plan;
    }

    int32_t prev_src = -1;
    for (int32_t d = 0; d < plan.n_commit; ++d) {
        const int32_t src_node = path_nodes[d];
        if (src_node < d || src_node >= static_cast<int32_t>(kMaxTreeNodes) || (d > 0 && src_node <= prev_src)) {
            plan.valid = false;
            plan.n_commit = 0;
            plan.rollback_pos = pos0;
            plan.num_copies = 0;
            plan.needs_compact = false;
            return plan;
        }
        prev_src = src_node;
        if (src_node != d) {
            plan.ops[static_cast<size_t>(plan.num_copies++)] = KvRemapOp{
                src_node,
                d,
                pos0 + src_node,
                pos0 + d,
            };
            plan.needs_compact = true;
        }
    }
    return plan;
}

// Exact clamp_spec_accepted_tokens semantics for tree verification results.
// Guarantees neither an EOS token's children nor tokens beyond max_tokens ever commit to KV/state.
template <class IsEosFn>
inline void clamp_tree_result(TreeVerifyResult& res, int32_t anchor_pos, int32_t emitted_so_far,
                              int32_t max_tokens, bool stop_on_eos, IsEosFn&& is_eos) noexcept {
    if (res.accepted < 0) res.accepted = 0;
    if (max_tokens > 0 && emitted_so_far >= max_tokens) {
        res.accepted = 0;
        res.n_commit = 0;
        res.clamped = true;
        res.kv_remap_plan = build_kv_remap_plan(anchor_pos, res.accepted_node_indices.data(), 0);
        return;
    }
    for (int32_t d = 0; d < res.accepted; ++d) {
        const int32_t tok = res.accepted_tokens[static_cast<size_t>(d)];
        const bool eos_hit = stop_on_eos && is_eos(tok);
        const bool len_hit = (max_tokens > 0) && (emitted_so_far + d + 1 >= max_tokens);
        if (eos_hit || len_hit) {
            res.accepted = d;
            res.bonus_token = tok;
            res.n_commit = 1 + d;
            res.clamped = true;
            res.hit_eos = eos_hit;
            res.kv_remap_plan = build_kv_remap_plan(anchor_pos, res.accepted_node_indices.data(), res.n_commit);
            return;
        }
    }
    res.n_commit = 1 + res.accepted;
    res.hit_eos = stop_on_eos && is_eos(res.bonus_token);
    res.kv_remap_plan = build_kv_remap_plan(anchor_pos, res.accepted_node_indices.data(), res.n_commit);
}

class TreeVerifyDriver {
public:
    // Exact finite argmax (lowest token ID wins ties).
    static int32_t argmax_finite(const float* logits, int32_t vocab) noexcept {
        if (!logits || vocab <= 0) return 0;
        int32_t best = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < vocab; ++i) {
            const float v = logits[i];
            if (std::isfinite(v) && v > bv) {
                bv = v;
                best = i;
            }
        }
        return best;
    }

    // Apply logit_bias (sorted or unsorted) to a single candidate logit.
    template <class ParamsT>
    static float apply_single_logit_bias(int32_t id, float v, const ParamsT& sp) noexcept {
        if (sp.logit_bias.empty()) return v;
        for (const auto& [bid, bias] : sp.logit_bias) {
            if (bid == id) {
                if (bias <= -100.0f) return -std::numeric_limits<float>::infinity();
                return std::isfinite(v) ? (v + bias) : v;
            }
        }
        return v;
    }

    // Reference exact single-row Coupled Gumbel-Max / greedy sampler over full vocabulary [vocab].
    // Identical call used by BOTH serial decode and tree verify -> guarantees ndiff = 0!
    template <class ParamsT, class PenaltyT = TreePenaltyState>
    static int32_t sample_row_full(const float* raw_logits, int32_t vocab, const ParamsT& sp,
                                   uint64_t seed_key, uint64_t abs_pos,
                                   const PenaltyT* penalty, std::vector<float>& scratch_logits) {
        if (!raw_logits || vocab <= 0) return 0;

        const bool need_modify = (penalty != nullptr && sp.has_history_penalties()) ||
                                 !sp.logit_bias.empty() ||
                                 (sp.suppressed_token_id >= 0 && sp.suppressed_token_id < vocab);
        const float* logits = raw_logits;
        if (need_modify) {
            scratch_logits.assign(raw_logits, raw_logits + static_cast<size_t>(vocab));
            if (penalty != nullptr) {
                penalty->apply_to_logits(scratch_logits.data(), vocab, sp);
            } else {
                for (const auto& [id, bias] : sp.logit_bias) {
                    if (id < 0 || id >= vocab) continue;
                    if (bias <= -100.0f) scratch_logits[static_cast<size_t>(id)] = -std::numeric_limits<float>::infinity();
                    else if (std::isfinite(scratch_logits[static_cast<size_t>(id)])) scratch_logits[static_cast<size_t>(id)] += bias;
                }
            }
            if (sp.suppressed_token_id >= 0 && sp.suppressed_token_id < vocab) {
                scratch_logits[static_cast<size_t>(sp.suppressed_token_id)] = -std::numeric_limits<float>::infinity();
            }
            logits = scratch_logits.data();
        }

        if (sp.temperature <= 0.0f) {
            return argmax_finite(logits, vocab);
        }

        float mx = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < vocab; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > mx) mx = logits[i];
        }
        if (!std::isfinite(mx)) return 0;
        const float inv_t = 1.0f / sp.temperature;
        if (!std::isfinite(inv_t)) return argmax_finite(logits, vocab);

        const float cutoff = mx - 30.0f * sp.temperature;
        const bool min_p_on = sp.min_p > 0.0f;
        const float thresh = min_p_on ? std::max(cutoff, mx + sp.temperature * std::log(sp.min_p)) : cutoff;

        // Fast O(V) single-pass path when neither top_k nor top_p truncates.
        if (sp.top_k <= 0 && sp.top_p >= 1.0f) {
            int32_t best_id = 0;
            float best_sc = -std::numeric_limits<float>::infinity();
            bool found = false;
            for (int32_t i = 0; i < vocab; ++i) {
                const float v = logits[i];
                if (!std::isfinite(v) || !(min_p_on ? (v >= thresh) : (v > thresh))) continue;
                const float sc = (v - mx) * inv_t + gumbel_noise(seed_key, abs_pos, static_cast<uint32_t>(i));
                if (!found || sc > best_sc || (sc == best_sc && i < best_id)) {
                    best_sc = sc;
                    best_id = i;
                    found = true;
                }
            }
            return found ? best_id : argmax_finite(logits, vocab);
        }

        struct Cand {
            int32_t id;
            float w;
            float logit;
        };
        std::vector<Cand> cands;
        cands.reserve(256);
        for (int32_t i = 0; i < vocab; ++i) {
            const float v = logits[i];
            if (std::isfinite(v) && (min_p_on ? (v >= thresh) : (v > thresh))) {
                cands.push_back(Cand{i, std::exp((v - mx) * inv_t), v});
            }
        }
        if (cands.empty()) return argmax_finite(logits, vocab);

        const auto cmp = [](const Cand& a, const Cand& b) noexcept {
            return (a.w != b.w) ? (a.w > b.w) : (a.id < b.id);
        };
        if (sp.top_k > 0 && sp.top_k < static_cast<int32_t>(cands.size())) {
            std::partial_sort(cands.begin(), cands.begin() + sp.top_k, cands.end(), cmp);
            cands.resize(static_cast<size_t>(sp.top_k));
        } else if (sp.top_p < 1.0f) {
            std::sort(cands.begin(), cands.end(), cmp);
        }
        if (sp.top_p < 1.0f && cands.size() > 1u) {
            double sum = 0.0;
            for (const auto& c : cands) sum += static_cast<double>(c.w);
            const double target = static_cast<double>(sp.top_p) * sum;
            double cum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < cands.size(); ++i) {
                cum += static_cast<double>(cands[i].w);
                keep = i + 1u;
                if (cum >= target) break;
            }
            cands.resize(keep);
        }
        if (cands.size() == 1u) return cands[0].id;

        int32_t best_id = cands[0].id;
        float best_sc = -std::numeric_limits<float>::infinity();
        for (const auto& c : cands) {
            const float sc = (c.logit - mx) * inv_t + gumbel_noise(seed_key, abs_pos, static_cast<uint32_t>(c.id));
            if (sc > best_sc || (sc == best_sc && c.id < best_id)) {
                best_sc = sc;
                best_id = c.id;
            }
        }
        return best_id;
    }

    // Reference exact single-row Coupled Gumbel-Max / greedy sampler over pre-extracted Top-K slice.
    template <class ParamsT, class PenaltyT = TreePenaltyState>
    static int32_t sample_row_topk(const float* vals, const int32_t* idxs, int32_t K, const ParamsT& sp,
                                   uint64_t seed_key, uint64_t abs_pos, const PenaltyT* penalty) {
        if (!vals || !idxs || K <= 0) return 0;

        auto adj_logit = [&](int32_t i) noexcept -> float {
            const int32_t id = idxs[i];
            if (id == sp.suppressed_token_id) return -std::numeric_limits<float>::infinity();
            float v = (penalty != nullptr && sp.has_history_penalties())
                          ? penalty->penalized_logit(id, vals[i], sp)
                          : vals[i];
            return apply_single_logit_bias(id, v, sp);
        };

        int32_t best_id = idxs[0];
        float mx = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < K; ++i) {
            const float v = adj_logit(i);
            if (std::isfinite(v) && (v > mx || (v == mx && idxs[i] < best_id))) {
                mx = v;
                best_id = idxs[i];
            }
        }
        if (!std::isfinite(mx) || sp.temperature <= 0.0f) return best_id;

        const float inv_t = 1.0f / sp.temperature;
        if (!std::isfinite(inv_t)) return best_id;

        const float cutoff = mx - 30.0f * sp.temperature;
        const bool min_p_on = sp.min_p > 0.0f;
        const float thresh = min_p_on ? std::max(cutoff, mx + sp.temperature * std::log(sp.min_p)) : cutoff;

        struct Cand {
            int32_t id;
            float w;
            float logit;
        };
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(K));
        for (int32_t i = 0; i < K; ++i) {
            const float v = adj_logit(i);
            if (std::isfinite(v) && (min_p_on ? (v >= thresh) : (v > thresh))) {
                cands.push_back(Cand{idxs[i], std::exp((v - mx) * inv_t), v});
            }
        }
        if (cands.empty()) return best_id;
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) noexcept {
            return (a.w != b.w) ? (a.w > b.w) : (a.id < b.id);
        });
        if (sp.top_k > 0 && sp.top_k < static_cast<int32_t>(cands.size())) {
            cands.resize(static_cast<size_t>(sp.top_k));
        }
        if (sp.top_p < 1.0f && cands.size() > 1u) {
            double sum = 0.0;
            for (const auto& c : cands) sum += static_cast<double>(c.w);
            const double target = static_cast<double>(sp.top_p) * sum;
            double cum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < cands.size(); ++i) {
                cum += static_cast<double>(cands[i].w);
                keep = i + 1u;
                if (cum >= target) break;
            }
            cands.resize(keep);
        }
        if (cands.size() == 1u) return cands[0].id;

        int32_t pick_id = cands[0].id;
        float best_sc = -std::numeric_limits<float>::infinity();
        for (const auto& c : cands) {
            const float sc = (c.logit - mx) * inv_t + gumbel_noise(seed_key, abs_pos, static_cast<uint32_t>(c.id));
            if (sc > best_sc || (sc == best_sc && c.id < pick_id)) {
                best_sc = sc;
                pick_id = c.id;
            }
        }
        return pick_id;
    }

    // Generic deterministic tree walk with immediate EOS break, max_tokens clamp, and KvRemapPlan.
    // `sample_node(int32_t node_idx, int32_t abs_pos) -> int32_t` returns the target token at `node_idx`.
    // `on_accept(int32_t tok)` is invoked ONLY when a token is accepted and will be descended into
    // (never invoked on EOS, max_tokens boundary, or rejection), keeping history state 100% aligned with serial.
    template <class SampleNodeFn, class IsEosFn, class OnAcceptFn>
    static TreeVerifyResult verify_walk(const XeTreePlan& plan, int32_t anchor_pos,
                                        SampleNodeFn&& sample_node,
                                        int32_t emitted_so_far, int32_t max_tokens,
                                        bool stop_on_eos, IsEosFn&& is_eos,
                                        OnAcceptFn&& on_accept) {
        TreeVerifyResult res{};
        if (plan.num_nodes <= 0) return res;
        if (max_tokens > 0 && emitted_so_far >= max_tokens) {
            res.clamped = true;
            res.kv_remap_plan = build_kv_remap_plan(anchor_pos, res.accepted_node_indices.data(), 0);
            return res;
        }

        int32_t cur = 0;
        res.accepted_node_indices[0] = 0;
        for (;;) {
            const int32_t abs_pos = anchor_pos + plan.depth[static_cast<size_t>(cur)];
            const int32_t y_star = sample_node(cur, abs_pos);
            const bool eos_hit = stop_on_eos && is_eos(y_star);
            const bool len_hit = (max_tokens > 0) && (emitted_so_far + res.accepted + 1 >= max_tokens);
            const int32_t matched_child = plan.find_child(cur, y_star);

            if (matched_child >= 0) {
                ++res.raw_accepted;
            }
            // Immediate EOS / max_tokens break BEFORE descending into any child!
            if (eos_hit || len_hit || matched_child < 0) {
                res.bonus_token = y_star;
                res.clamped = (matched_child >= 0) && (eos_hit || len_hit);
                res.hit_eos = eos_hit;
                break;
            }

            res.accepted_tokens[static_cast<size_t>(res.accepted)] = y_star;
            ++res.accepted;
            res.accepted_node_indices[static_cast<size_t>(res.accepted)] = matched_child;
            on_accept(y_star);
            cur = matched_child;
        }

        clamp_tree_result(res, anchor_pos, emitted_so_far, max_tokens, stop_on_eos, is_eos);
        return res;
    }

    // Fast greedy verification over pre-computed target argmax array `next_tokens[0 .. M - 1]`.
    template <class IsEosFn>
    static TreeVerifyResult verify_greedy(const XeTreePlan& plan, int32_t anchor_pos,
                                          const int32_t* next_tokens,
                                          int32_t emitted_so_far, int32_t max_tokens,
                                          bool stop_on_eos, IsEosFn&& is_eos) {
        if (!next_tokens) return TreeVerifyResult{};
        return verify_walk(
            plan, anchor_pos,
            [&](int32_t node, int32_t) noexcept -> int32_t { return next_tokens[node]; },
            emitted_so_far, max_tokens, stop_on_eos, is_eos, [](int32_t) noexcept {});
    }

    // Full-vocabulary Coupled Gumbel-Max / greedy tree verification over logits [M, vocab].
    // Supports presence_penalty / frequency_penalty / repetition_penalty / logit_bias / suppressed_token_id
    // with mathematical ndiff = 0 equivalence against serial decode!
    // If `commit_penalty` is true and `penalty != nullptr`, `*penalty` is updated with all emitted tokens
    // (accepted_tokens + bonus_token); if false, `*penalty` is left unmodified.
    template <class ParamsT, class IsEosFn, class PenaltyT = TreePenaltyState>
    static TreeVerifyResult verify_full_logits(const XeTreePlan& plan, int32_t anchor_pos,
                                               const float* logits, int32_t vocab,
                                               const ParamsT& sp, uint64_t seed_key,
                                               PenaltyT* penalty, bool commit_penalty,
                                               int32_t emitted_so_far, int32_t max_tokens,
                                               bool stop_on_eos, IsEosFn&& is_eos) {
        if (!logits || vocab <= 0) return TreeVerifyResult{};
        const bool track_pen = (penalty != nullptr && sp.has_history_penalties());
        PenaltyT local_pen;
        PenaltyT* active_pen = nullptr;
        if (track_pen) {
            if (commit_penalty) {
                active_pen = penalty;
            } else {
                local_pen = *penalty;
                active_pen = &local_pen;
            }
        }
        std::vector<float> scratch;
        TreeVerifyResult res = verify_walk(
            plan, anchor_pos,
            [&](int32_t node, int32_t abs_pos) -> int32_t {
                const float* row = logits + static_cast<size_t>(node) * static_cast<size_t>(vocab);
                return sample_row_full(row, vocab, sp, seed_key, static_cast<uint64_t>(abs_pos),
                                       active_pen, scratch);
            },
            emitted_so_far, max_tokens, stop_on_eos, is_eos,
            [&](int32_t accepted_tok) {
                if (active_pen != nullptr) active_pen->push_generated(accepted_tok, sp);
            });
        if (commit_penalty && active_pen != nullptr && res.n_commit > 0) {
            active_pen->push_generated(res.bonus_token, sp);
        }
        return res;
    }

    // Pre-extracted Top-K Coupled Gumbel-Max / greedy tree verification over [M, stride_k].
    template <class ParamsT, class IsEosFn, class PenaltyT = TreePenaltyState>
    static TreeVerifyResult verify_topk_rows(const XeTreePlan& plan, int32_t anchor_pos,
                                             const float* tk_vals, const int32_t* tk_idxs,
                                             int32_t stride_k, const int32_t* row_counts,
                                             const ParamsT& sp, uint64_t seed_key,
                                             PenaltyT* penalty, bool commit_penalty,
                                             int32_t emitted_so_far, int32_t max_tokens,
                                             bool stop_on_eos, IsEosFn&& is_eos) {
        if (!tk_vals || !tk_idxs || stride_k <= 0) return TreeVerifyResult{};
        const bool track_pen = (penalty != nullptr && sp.has_history_penalties());
        PenaltyT local_pen;
        PenaltyT* active_pen = nullptr;
        if (track_pen) {
            if (commit_penalty) {
                active_pen = penalty;
            } else {
                local_pen = *penalty;
                active_pen = &local_pen;
            }
        }
        TreeVerifyResult res = verify_walk(
            plan, anchor_pos,
            [&](int32_t node, int32_t abs_pos) -> int32_t {
                const size_t off = static_cast<size_t>(node) * static_cast<size_t>(stride_k);
                const int32_t cnt = (row_counts != nullptr) ? row_counts[node] : stride_k;
                return sample_row_topk(tk_vals + off, tk_idxs + off, cnt, sp, seed_key,
                                       static_cast<uint64_t>(abs_pos), active_pen);
            },
            emitted_so_far, max_tokens, stop_on_eos, is_eos,
            [&](int32_t accepted_tok) {
                if (active_pen != nullptr) active_pen->push_generated(accepted_tok, sp);
            });
        if (commit_penalty && active_pen != nullptr && res.n_commit > 0) {
            active_pen->push_generated(res.bonus_token, sp);
        }
        return res;
    }

private:
    // Helper intentionally avoided; direct indexing used cleanly below.
};

}  // namespace xe2::core
