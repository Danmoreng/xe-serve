// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Qwen4 SoloSpec self-drafting helper (#160): zero-extra-weight, zero-hot-path-allocation
// multi-order {1, 2, 3, 4, 6, 8} prompt+output suffix/echo n-gram table + Jacobi carry +
// SpecAdaptiveBackoff + clamp_spec_accepted_tokens (#189).
//
// Guarantees:
//   - Zero heap allocations on every hot-path call (ingest_prompt, observe_token, propose,
//     record_verify, verify_and_clamp_greedy, verify_and_clamp_sampled, reset).
//   - ndiff = 0 under target greedy verification (and exact marginal / RNG-aligned target-sample
//     matching under sampled verification when target verify logits are M-invariant).
//   - Ready for src/main.cpp --solospec / --solospec-k integration on Qwen4 & Qwen3.8-Flash-Next.

#include "env_flag.hpp"
#include "sampler.hpp"
#include "spec_adaptive_backoff.hpp"
#include "xe_core/sam_tree_drafter.hpp"
#include "xe_core/spec_cost_model.hpp"
#include "xe_core/tree_verify_driver.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int kQ4SoloSpecMaxDraft = 15;     // max verify batch = 16 (1 anchor + 15 drafts)
inline constexpr int kQ4SoloSpecDefaultDraft = 7;  // default verify batch = 8 (1 anchor + 7 drafts)
inline constexpr int kQ4SoloSpecNumOrders = 6;
inline constexpr std::array<int, kQ4SoloSpecNumOrders> kQ4SoloSpecOrders = {8, 6, 4, 3, 2, 1};

struct Q4SoloSpecConfig {
    int max_draft = kQ4SoloSpecDefaultDraft;   // clamped to [1 .. kQ4SoloSpecMaxDraft]
    int table_bits = 16;                       // 2^table_bits flat slots (default 65,536 -> ~1 MiB)
    int hist_bits = 17;                        // 2^hist_bits token ring buffer (default 131,072 -> 512 KiB)
    bool sampled_mode = false;                 // sampled decode requires stricter order/confirmation gate
    int min_order_greedy = 1;                  // minimum n-gram order accepted for greedy drafting
    int min_order_sampled = 2;                 // minimum n-gram order accepted for sampled drafting
    SpecBackoffConfig backoff = SpecAdaptiveBackoff::default_config();
};

struct Q4SoloDraft {
    std::array<int32_t, kQ4SoloSpecMaxDraft> tokens{};
    int count = 0;
    int first_order = 0;     // n-gram order that seeded token[0] (0 = Jacobi carry)
    bool from_carry = false; // true when seeded from Jacobi carry buffer
};

struct Q4SoloSpecStats {
    long long rounds = 0;
    long long serial_steps = 0;
    long long drafted = 0;
    long long accepted = 0;
    long long carry_hits = 0;
    long long carry_accepted = 0;
    long long backoff_skips = 0;
    long long eos_clamps = 0;
    std::array<long long, kQ4SoloSpecNumOrders> order_hits{};

    double acceptance_rate() const noexcept {
        return drafted > 0 ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0;
    }
    double mean_accepted_per_round() const noexcept {
        return rounds > 0 ? static_cast<double>(accepted) / static_cast<double>(rounds) : 0.0;
    }
};

struct Q4SoloVerifyResult {
    int raw_accepted = 0; // accepted before EOS / max_tokens clamping
    int accepted = 0;     // clamped accepted draft count
    int bonus = 0;        // final emitted token when n_commit > 0
    int n_commit = 0;     // input rows [anchor, drafts[0..accepted-1]] to commit (1 + accepted, or 0)
    bool clamped = false;
};

class Qwen4SoloSpecDrafter {
public:
    static constexpr int kProbeWindow = 8;
    static constexpr uint8_t kFlagPrompt = 1u << 0;
    static constexpr uint8_t kFlagOutput = 1u << 1;

    struct Entry {
        uint64_t key = 0;       // 0 = empty slot
        int32_t next_tok = -1;
        uint32_t stamp = 0;
        uint16_t hits = 0;
        uint8_t order = 0;
        uint8_t flags = 0;
    };

    explicit Qwen4SoloSpecDrafter(Q4SoloSpecConfig cfg = {})
        : cfg_(sanitize_config(cfg)),
          table_mask_((size_t{1} << cfg_.table_bits) - 1u),
          hist_mask_((size_t{1} << cfg_.hist_bits) - 1u),
          table_(size_t{1} << cfg_.table_bits),
          hist_(size_t{1} << cfg_.hist_bits, -1),
          backoff_(cfg_.backoff) {}

    // Reset sequence state without freeing or reallocating any backing storage (0 heap allocations).
    void reset(bool sampled_mode) noexcept {
        cfg_.sampled_mode = sampled_mode;
        std::fill(table_.begin(), table_.end(), Entry{});
        hist_len_ = 0;
        stamp_ = 0;
        carry_len_ = 0;
        carry_anchor_ = -1;
        stats_ = Q4SoloSpecStats{};
        backoff_ = SpecAdaptiveBackoff(cfg_.backoff);
    }

    void reset() noexcept { reset(cfg_.sampled_mode); }

    // Seed the multi-order {1,2,3,4,6,8} suffix table from the prompt tokens (0 heap allocations).
    void ingest_prompt(const int32_t* tokens, int n) noexcept {
        if (!tokens || n <= 0) return;
        for (int i = 0; i < n; ++i) {
            append_and_learn(tokens[i], kFlagPrompt);
        }
    }

    // Observe a committed generated token into the echo table and token history ring (0 heap allocations).
    void observe_token(int32_t tok) noexcept {
        append_and_learn(tok, kFlagOutput);
    }

    // Observe a batch of committed tokens (e.g. anchor + accepted drafts, 0 heap allocations).
    void observe_tokens(const int32_t* toks, int n) noexcept {
        if (!toks || n <= 0) return;
        for (int i = 0; i < n; ++i) {
            append_and_learn(toks[i], kFlagOutput);
        }
    }

    // Record a Jacobi carry sequence anchored at `anchor_tok` (typically the unverified tail predictions
    // following a rejection or bonus token). Zero heap allocations.
    void set_jacobi_carry(int32_t anchor_tok, const int32_t* tail, int tail_len) noexcept {
        carry_anchor_ = anchor_tok;
        carry_len_ = 0;
        if (!tail || tail_len <= 0) return;
        const int lim = std::min(tail_len, kQ4SoloSpecMaxDraft);
        for (int i = 0; i < lim; ++i) {
            if (tail[i] < 0) break;
            carry_[static_cast<size_t>(carry_len_++)] = tail[i];
        }
    }

    void clear_jacobi_carry() noexcept {
        carry_len_ = 0;
        carry_anchor_ = -1;
    }

    // Propose up to `k_cap` draft tokens following `anchor_tok` (which is the pending token about to
    // be fed at row 0 of the target verify step, NOT yet pushed into hist_). Zero heap allocations.
    Q4SoloDraft propose(int32_t anchor_tok, int k_cap = kQ4SoloSpecMaxDraft) noexcept {
        Q4SoloDraft out{};
        const int cap = std::min({k_cap, cfg_.max_draft, kQ4SoloSpecMaxDraft});
        if (cap <= 0) return out;
        const int allowed_k = backoff_.choose_k(cap);
        if (allowed_k <= 0) {
            return out;
        }

        // Virtual context tail: last 8 committed tokens + anchor_tok + drafted tokens.
        // Stored entirely on the stack (max 8 + 1 + 15 = 24 ints -> 0 heap allocations).
        int32_t ctx[8 + 1 + kQ4SoloSpecMaxDraft];
        int ctx_len = 0;
        const size_t keep_hist = std::min<size_t>(hist_len_, 8u);
        for (size_t i = 0; i < keep_hist; ++i) {
            ctx[ctx_len++] = hist_at(hist_len_ - keep_hist + i);
        }
        ctx[ctx_len++] = anchor_tok;

        const int min_order = cfg_.sampled_mode ? cfg_.min_order_sampled : cfg_.min_order_greedy;

        for (int step = 0; step < allowed_k; ++step) {
            int32_t pred = -1;
            int matched_order = 0;
            bool used_carry = false;

            if (lookup_longest(ctx, ctx_len, min_order, pred, matched_order)) {
                if (step == 0) {
                    out.first_order = matched_order;
                    record_order_hit(matched_order);
                }
            } else if (step == 0 && carry_len_ > 0 && carry_anchor_ == anchor_tok) {
                // Jacobi carry fallback when suffix table has no match for anchor_tok.
                const int take = std::min(carry_len_, allowed_k);
                for (int j = 0; j < take; ++j) {
                    out.tokens[static_cast<size_t>(j)] = carry_[static_cast<size_t>(j)];
                }
                out.count = take;
                out.first_order = 0;
                out.from_carry = true;
                ++stats_.carry_hits;
                return out;
            } else if (out.from_carry && step < carry_len_) {
                pred = carry_[static_cast<size_t>(step)];
                used_carry = true;
            } else {
                break;
            }

            if (pred < 0) break;
            // Guard against trivial 1-token or 2-token infinite echo loops inside one draft block.
            if (step >= 2 && pred == out.tokens[static_cast<size_t>(step - 1)] &&
                pred == out.tokens[static_cast<size_t>(step - 2)]) {
                break;
            }
            out.tokens[static_cast<size_t>(out.count++)] = pred;
            ctx[ctx_len++] = pred;
            (void)used_carry;
        }
        return out;
    }

    // Advance backoff/stats after a serial step (when propose returned 0 tokens). Zero heap allocations.
    void record_serial_step(int32_t anchor_tok) noexcept {
        ++stats_.serial_steps;
        if (backoff_.blocked()) {
            backoff_.tick();
            ++stats_.backoff_skips;
        }
        observe_token(anchor_tok);
    }

    // Record the outcome of a speculative round and update backoff, stats, and committed token table.
    // `anchor_tok` is the verified row-0 input; `draft` is the proposal; `clamped` is the post-clamp result.
    void record_verify(int32_t anchor_tok, const Q4SoloDraft& draft, const Q4SoloVerifyResult& res,
                       const int32_t* next_carry_tail = nullptr, int next_carry_len = 0) noexcept {
        ++stats_.rounds;
        stats_.drafted += draft.count;
        stats_.accepted += res.accepted;
        if (draft.from_carry) stats_.carry_accepted += res.accepted;
        if (res.clamped) ++stats_.eos_clamps;
        if (draft.count > 0) backoff_.on_round(draft.count, res.raw_accepted);

        // Learn committed tokens in exact sequential order: anchor_tok, then drafts[0 .. res.accepted - 1].
        if (res.n_commit > 0) {
            observe_token(anchor_tok);
            for (int d = 0; d < res.accepted; ++d) {
                observe_token(draft.tokens[static_cast<size_t>(d)]);
            }
        }
        if (next_carry_tail != nullptr && next_carry_len > 0) {
            set_jacobi_carry(res.bonus, next_carry_tail, next_carry_len);
        } else {
            clear_jacobi_carry();
        }
    }

    // Greedy target verification + EOS/max_tokens clamping + Jacobi carry update + table learning.
    // `target_argmax` has length `draft.count + 1` (row 0 predicts after anchor_tok, row d+1 after draft[d]).
    // Guarantees ndiff = 0 against serial greedy decoding and performs zero heap allocations.
    Q4SoloVerifyResult verify_and_clamp_greedy(int32_t anchor_tok, const Q4SoloDraft& draft,
                                               const int32_t* target_argmax, int emitted_so_far,
                                               int max_tokens, bool stop_on_eos,
                                               const std::set<int>& eos_ids) noexcept {
        Q4SoloVerifyResult res{};
        int n_acc = 0;
        while (n_acc < draft.count && target_argmax[n_acc] == draft.tokens[static_cast<size_t>(n_acc)]) {
            ++n_acc;
        }
        int bonus = static_cast<int>(target_argmax[n_acc]);
        res.raw_accepted = n_acc;

        // Clamp against EOS and max_tokens BEFORE committing state (#189).
        int draft_ints[kQ4SoloSpecMaxDraft];
        for (int i = 0; i < draft.count; ++i) draft_ints[i] = static_cast<int>(draft.tokens[static_cast<size_t>(i)]);
        const SpecClampResult cl = clamp_spec_accepted(
            draft_ints, n_acc, bonus, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
        res.accepted = cl.accepted;
        res.bonus = cl.bonus;
        res.n_commit = cl.n_commit;
        res.clamped = cl.clamped;

        // Extract Jacobi carry from unaccepted verified tail predictions when not clamped.
        int32_t carry_tail[kQ4SoloSpecMaxDraft];
        int carry_n = 0;
        if (!res.clamped && n_acc < draft.count) {
            // If target_argmax[n_acc] == bonus and draft had further rows, capture any matching continuation.
            for (int j = n_acc + 1; j <= draft.count && carry_n < kQ4SoloSpecMaxDraft; ++j) {
                carry_tail[carry_n++] = target_argmax[j];
            }
        }
        record_verify(anchor_tok, draft, res, carry_n > 0 ? carry_tail : nullptr, carry_n);
        return res;
    }

    // Sampled target verification using exact target-sample matching (1 RNG draw per output position):
    // `sample_row_fn(row_idx)` draws one token from target row `row_idx` (`0 .. draft.count`) using the
    // request's Sampler (GPU top-64 or full row). When target verify logits are M-invariant, consumes the
    // exact same RNG draws and produces bit-identical output to serial sampled decode (ndiff = 0).
    // Performs zero heap allocations.
    template <class SampleRowFn>
    Q4SoloVerifyResult verify_and_clamp_sampled(int32_t anchor_tok, const Q4SoloDraft& draft,
                                                SampleRowFn&& sample_row_fn, int emitted_so_far,
                                                int max_tokens, bool stop_on_eos,
                                                const std::set<int>& eos_ids) {
        Q4SoloVerifyResult res{};
        int n_acc = 0;
        int bonus = 0;
        bool rejected = false;
        for (int d = 0; d < draft.count; ++d) {
            const int sampled = sample_row_fn(d);
            if (sampled == static_cast<int>(draft.tokens[static_cast<size_t>(d)])) {
                ++n_acc;
                // Stop drawing early if this accepted draft already hits EOS or max_tokens so RNG state
                // matches serial decode (which stops immediately upon emitting the stopping token).
                const bool hit_eos = stop_on_eos && (eos_ids.count(sampled) > 0);
                const bool hit_len = (max_tokens > 0) && (emitted_so_far + n_acc >= max_tokens);
                if (hit_eos || hit_len) {
                    bonus = sampled;
                    rejected = true;
                    break;
                }
            } else {
                bonus = sampled;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            bonus = sample_row_fn(draft.count);
        }
        res.raw_accepted = n_acc;

        int draft_ints[kQ4SoloSpecMaxDraft];
        for (int i = 0; i < draft.count; ++i) draft_ints[i] = static_cast<int>(draft.tokens[static_cast<size_t>(i)]);
        const SpecClampResult cl = clamp_spec_accepted(
            draft_ints, n_acc, bonus, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
        res.accepted = cl.accepted;
        res.bonus = cl.bonus;
        res.n_commit = cl.n_commit;
        res.clamped = cl.clamped;

        record_verify(anchor_tok, draft, res, nullptr, 0);
        return res;
    }

    const Q4SoloSpecConfig& config() const noexcept { return cfg_; }
    const Q4SoloSpecStats& stats() const noexcept { return stats_; }
    const SpecAdaptiveBackoff& backoff() const noexcept { return backoff_; }
    size_t history_len() const noexcept { return hist_len_; }
    int carry_len() const noexcept { return carry_len_; }
    int32_t carry_anchor() const noexcept { return carry_anchor_; }

    std::string summary() const {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "solospec(qwen4) k=%d rounds=%lld serial=%lld drafted=%lld accepted=%lld (%.1f%%) "
                      "carry_hits=%lld backoff_skips=%lld",
                      cfg_.max_draft, stats_.rounds, stats_.serial_steps, stats_.drafted, stats_.accepted,
                      stats_.acceptance_rate() * 100.0, stats_.carry_hits, stats_.backoff_skips);
        return std::string(buf);
    }

private:
    static Q4SoloSpecConfig sanitize_config(Q4SoloSpecConfig c) noexcept {
        c.max_draft = std::clamp(c.max_draft, 1, kQ4SoloSpecMaxDraft);
        c.table_bits = std::clamp(c.table_bits, 10, 20);
        c.hist_bits = std::clamp(c.hist_bits, 8, 20);
        c.min_order_greedy = std::clamp(c.min_order_greedy, 1, 8);
        c.min_order_sampled = std::clamp(c.min_order_sampled, 1, 8);
        return c;
    }

    static uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static uint64_t hash_ngram(const int32_t* ctx, int ctx_len, int order) noexcept {
        uint64_t h = splitmix64(static_cast<uint64_t>(order) ^ 0x517cc1b727220a95ULL);
        const int base = ctx_len - order;
        for (int i = 0; i < order; ++i) {
            const uint64_t t = static_cast<uint64_t>(static_cast<uint32_t>(ctx[base + i]));
            h = splitmix64(h ^ (t + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
        }
        return h == 0 ? 1ULL : h; // 0 is reserved as empty-slot sentinel
    }

    int32_t hist_at(size_t idx) const noexcept {
        return hist_[idx & hist_mask_];
    }

    void insert_ngram(uint64_t key, int order, int32_t next_tok, uint8_t flag) noexcept {
        const size_t base = static_cast<size_t>(key) & table_mask_;
        size_t victim = base;
        uint32_t oldest = UINT32_MAX;
        for (int p = 0; p < kProbeWindow; ++p) {
            const size_t idx = (base + static_cast<size_t>(p)) & table_mask_;
            Entry& e = table_[idx];
            if (e.key == key && e.order == static_cast<uint8_t>(order)) {
                if (e.next_tok == next_tok) {
                    if (e.hits < 65535u) ++e.hits;
                } else {
                    e.next_tok = next_tok;
                    e.hits = 1;
                }
                e.stamp = stamp_;
                e.flags = static_cast<uint8_t>(e.flags | flag);
                return;
            }
            if (e.key == 0) {
                e.key = key;
                e.next_tok = next_tok;
                e.stamp = stamp_;
                e.hits = 1;
                e.order = static_cast<uint8_t>(order);
                e.flags = flag;
                return;
            }
            if (e.stamp < oldest) {
                oldest = e.stamp;
                victim = idx;
            }
        }
        Entry& v = table_[victim];
        v.key = key;
        v.next_tok = next_tok;
        v.stamp = stamp_;
        v.hits = 1;
        v.order = static_cast<uint8_t>(order);
        v.flags = flag;
    }

    bool lookup_order(uint64_t key, int order, int32_t& out_tok, uint16_t& out_hits, uint8_t& out_flags) const noexcept {
        const size_t base = static_cast<size_t>(key) & table_mask_;
        for (int p = 0; p < kProbeWindow; ++p) {
            const Entry& e = table_[(base + static_cast<size_t>(p)) & table_mask_];
            if (e.key == 0) return false;
            if (e.key == key && e.order == static_cast<uint8_t>(order)) {
                out_tok = e.next_tok;
                out_hits = e.hits;
                out_flags = e.flags;
                return true;
            }
        }
        return false;
    }

    bool lookup_longest(const int32_t* ctx, int ctx_len, int min_order,
                        int32_t& out_tok, int& out_order) const noexcept {
        for (int ord : kQ4SoloSpecOrders) {
            if (ord < min_order || ord > ctx_len) continue;
            const uint64_t key = hash_ngram(ctx, ctx_len, ord);
            int32_t tok = -1;
            uint16_t hits = 0;
            uint8_t flags = 0;
            if (lookup_order(key, ord, tok, hits, flags)) {
                // In sampled mode, order-2 requires either >= 2 observations or an output echo to avoid noisy drafts.
                if (cfg_.sampled_mode && ord <= 2 && hits < 2 && (flags & kFlagOutput) == 0) {
                    continue;
                }
                out_tok = tok;
                out_order = ord;
                return true;
            }
        }
        return false;
    }

    void append_and_learn(int32_t tok, uint8_t flag) noexcept {
        ++stamp_;
        if (hist_len_ > 0) {
            // Pull the trailing up to 8 tokens from the ring buffer onto the stack and index all 6 orders.
            int32_t tail[8];
            const int avail = static_cast<int>(std::min<size_t>(hist_len_, 8u));
            for (int i = 0; i < avail; ++i) {
                tail[i] = hist_at(hist_len_ - static_cast<size_t>(avail) + static_cast<size_t>(i));
            }
            for (int ord : kQ4SoloSpecOrders) {
                if (ord <= avail) {
                    insert_ngram(hash_ngram(tail, avail, ord), ord, tok, flag);
                }
            }
        }
        hist_[hist_len_ & hist_mask_] = tok;
        ++hist_len_;
    }

    void record_order_hit(int ord) noexcept {
        for (size_t i = 0; i < kQ4SoloSpecOrders.size(); ++i) {
            if (kQ4SoloSpecOrders[i] == ord) {
                ++stats_.order_hits[i];
                return;
            }
        }
    }

    Q4SoloSpecConfig cfg_;
    size_t table_mask_ = 0;
    size_t hist_mask_ = 0;
    std::vector<Entry> table_;
    std::vector<int32_t> hist_;
    size_t hist_len_ = 0;
    uint32_t stamp_ = 0;
    std::array<int32_t, kQ4SoloSpecMaxDraft> carry_{};
    int carry_len_ = 0;
    int32_t carry_anchor_ = -1;
    Q4SoloSpecStats stats_{};
    SpecAdaptiveBackoff backoff_;
};

// Zero-sidecar SAM multi-branch tree + SpecCostModel + TreeVerifyDriver session for Qwen4.
// Supports both linear/arbitrary M<=16 verification trees and Qwen4's native 1-fork dense-QSA
// tree layout (M = 4..8, pos_max < first_sparse_pos) with lossless greedy & Coupled Gumbel-Max.
class Qwen4SamTreeSession {
public:
    struct OneForkProposal {
        bool has_fork = false;
        int32_t m_ver = 1;       // total nodes (4..8 when has_fork == true)
        int32_t fork_idx = -1;   // m_ver - 2 when has_fork == true
        int32_t d0_r2 = -1;      // alternative rank-2 token at depth 1
        int32_t d1_cond = -1;    // continuation after d0_r2 at depth 2
        xe2::core::XeTreePlan plan{};
    };

    explicit Qwen4SamTreeSession(xe2::core::SamTreeConfig sam_cfg = {},
                                 xe2::core::SpecCostConfig cost_cfg = default_qwen4_cost_config())
        : sam_(sam_cfg), cost_(cost_cfg) {}

    static xe2::core::SpecCostConfig default_qwen4_cost_config() noexcept {
        xe2::core::SpecCostConfig cfg{};
        cfg.is_moe = true;
        cfg.num_experts = 256;
        cfg.moe_top_k = 8;
        cfg.moe_ref_ms = 14.1;
        cfg.base_decode_ms = 8.3;
        cfg.draft_fixed_ms = 0.02;  // < 20 us zero-sidecar SAM proposal
        cfg.per_row_compute_ms = 0.22;  // non-MoE residual (~33% of 0.85 ms/row; MoE share is in moe_ref_ms)
        cfg.init_alpha = 0.68;      // matched-suffix SAM prior (adapts online via observe_acceptance)
        return cfg;
    }

    void reset() noexcept { sam_.reset(); }
    void ingest_prompt(const int32_t* tokens, int n) noexcept { sam_.ingest_prompt(tokens, n); }
    void observe_token(int32_t tok) noexcept { sam_.append(tok); }
    void observe_tokens(const int32_t* toks, int n) noexcept { sam_.observe_tokens(toks, n); }

    int32_t propose_tree(int32_t anchor_tok, int32_t max_nodes, xe2::core::XeTreePlan& out_plan,
                         int32_t min_match_override = -1) const noexcept {
        out_plan = sam_.propose_tree(anchor_tok, max_nodes, min_match_override);
        return out_plan.num_nodes;
    }

    // Build a Qwen4 1-fork dense-QSA tree (M in [4..8]) directly from SAM top-2 branches at root.
    // Falls back to a linear SAM chain if fewer than 2 root branches exist.
    OneForkProposal propose_one_fork(int32_t anchor_tok, int32_t max_m = 8) const noexcept {
        OneForkProposal out{};
        const int32_t cap_m = std::clamp(max_m, 2, 8);
        // Query up to 16 nodes so both root children AND c1's continuation are visible even when cap_m == 4..5,
        // then trim the emitted 1-fork tree strictly to <= cap_m nodes.
        const xe2::core::XeTreePlan raw = sam_.propose_tree(anchor_tok, xe2::core::kMaxTreeNodes);
        if (raw.num_nodes <= 1) {
            out.plan.init_root(anchor_tok);
            out.m_ver = 1;
            return out;
        }
        // Identify primary spine child (first child of root) and secondary fork child (second child of root).
        int32_t c0 = -1, c1 = -1;
        for (int32_t i = 1; i < raw.num_nodes; ++i) {
            if (raw.parent_idx[static_cast<size_t>(i)] == 0) {
                if (c0 < 0) c0 = i;
                else if (c1 < 0) { c1 = i; break; }
            }
        }
        if (cap_m >= 4 && c0 >= 0 && c1 >= 0) {
            // Find continuation of c1 (if none in raw, still emit linear fallback).
            int32_t c1_next = -1;
            for (int32_t i = c1 + 1; i < raw.num_nodes; ++i) {
                if (raw.parent_idx[static_cast<size_t>(i)] == c1) { c1_next = i; break; }
            }
            // Collect primary spine tokens starting at c0 (up to cap_m - 3 tokens).
            int32_t spine[6];
            int32_t spine_len = 0;
            int32_t cur = c0;
            while (cur >= 0 && spine_len < cap_m - 3) {
                spine[spine_len++] = raw.tokens[static_cast<size_t>(cur)];
                int32_t nxt = -1;
                for (int32_t i = cur + 1; i < raw.num_nodes; ++i) {
                    if (raw.parent_idx[static_cast<size_t>(i)] == cur) { nxt = i; break; }
                }
                cur = nxt;
            }
            if (spine_len >= 1 && c1_next >= 0) {
                out.plan.init_root(anchor_tok, raw.root_match_len);
                int32_t p = 0;
                for (int32_t d = 0; d < spine_len; ++d) {
                    p = out.plan.add_child(p, spine[d], 1.0f, xe2::core::XeTreeNodeSource::SamStandalone);
                }
                out.fork_idx = out.plan.num_nodes;
                out.d0_r2 = raw.tokens[static_cast<size_t>(c1)];
                out.d1_cond = raw.tokens[static_cast<size_t>(c1_next)];
                const int32_t f0 = out.plan.add_child(0, out.d0_r2, 0.5f, xe2::core::XeTreeNodeSource::SamDonor);
                out.plan.add_child(f0, out.d1_cond, 0.25f, xe2::core::XeTreeNodeSource::SamDonor);
                out.m_ver = out.plan.num_nodes;
                out.has_fork = (out.m_ver >= 4 && out.m_ver <= 8);
                return out;
            }
        }
        out.plan = (raw.num_nodes <= cap_m) ? raw : sam_.propose_tree(anchor_tok, cap_m);
        out.m_ver = out.plan.num_nodes;
        out.has_fork = false;
        return out;
    }

    struct VerifyStepResult {
        bool handled = false;
        bool used_fork = false;
        int32_t drafted = 0;
        int32_t accepted = 0;
        int32_t bonus = 0;
        int32_t n_commit = 0;
        std::array<int32_t, kQ4SoloSpecMaxDraft> accepted_tokens{};
        std::array<int32_t, kQ4SoloSpecMaxDraft + 1> committed_input_tokens{};
    };

    // Default ON lossless zero-VRAM SAM tree; rollback via XE_DISABLE_SAM_TREE=1.
    static bool env_enabled() {
        return !env_flag_on("XE_DISABLE_SAM_TREE");
    }

    int32_t optimal_k(int32_t concurrency, int32_t max_k_cap = kQ4SoloSpecMaxDraft) noexcept {
        return static_cast<int32_t>(cost_.optimal_k(concurrency, max_k_cap));
    }
    int32_t optimal_k_stateless(int32_t concurrency, int32_t max_k_cap = kQ4SoloSpecMaxDraft) const noexcept {
        return static_cast<int32_t>(cost_.optimal_k_stateless(concurrency, max_k_cap));
    }

    void observe_serial(int32_t cur_tok, double step_ms, int32_t concurrency = 1) noexcept {
        sam_.append(cur_tok);
        if (step_ms > 0.0) cost_.observe_decode(concurrency, step_ms);
    }

    // Execute one complete zero-sidecar SAM verify step with the strict pending-anchor contract:
    //   1. Proposes BEFORE observing `cur_tok` (1-fork dense-QSA tree when `can_1fork_tree && !do_sample`,
    //      else linear SAM chain up to SpecCostModel::optimal_k(concurrency, k_cap)).
    //   2. Verifies via `TreeVerifyDriver::verify_greedy` (or `verify_walk` for sampled mode) with
    //      immediate EOS / max_tokens clamping (`clamp_spec_accepted_tokens` semantics).
    //   3. Promotes winning fork if the 1-fork branch won, commits accepted KV/GDN/PLE rows,
    //      records timing & acceptance into `SpecCostModel`, and appends `cur_tok` + accepted tokens
    //      (NEVER `bonus`, which becomes next round's pending anchor).
    template <class ForwardFn, class PromoteForkFn, class CommitFn, class SampleRowFn>
    VerifyStepResult execute_verify_step(int32_t cur_tok, int32_t pos, int32_t k_cap,
                                         int32_t emitted_so_far, int32_t max_tokens,
                                         bool stop_on_eos, const std::set<int>& eos_ids,
                                         bool do_sample, bool can_1fork_tree, int32_t concurrency,
                                         ForwardFn&& forward_fn, PromoteForkFn&& promote_fork_fn,
                                         CommitFn&& commit_fn, SampleRowFn&& sample_row_fn) {
        VerifyStepResult out{};
        if (k_cap <= 0 || !env_enabled()) return out;

        const int32_t k_opt = std::min(k_cap, optimal_k(concurrency, k_cap));
        if (k_opt <= 0) return out;

        const auto t_draft0 = std::chrono::steady_clock::now();
        xe2::core::XeTreePlan plan{};
        bool use_fork = false;
        int32_t fork_idx = -1;
        int32_t m_ver = 1;
        int v_toks[kQ4SoloSpecMaxDraft + 1]{};
        int v_pos[kQ4SoloSpecMaxDraft + 1]{};

        if (can_1fork_tree && !do_sample && k_opt >= 3) {
            const OneForkProposal fp = propose_one_fork(cur_tok, std::min<int32_t>(8, k_opt + 1));
            if (fp.has_fork && fp.m_ver >= 4 && fp.m_ver <= 8) {
                plan = fp.plan;
                use_fork = true;
                fork_idx = fp.fork_idx;
                m_ver = fp.m_ver;
                v_toks[0] = static_cast<int>(cur_tok);
                v_pos[0] = static_cast<int>(pos);
                for (int32_t d = 1; d < fork_idx; ++d) {
                    v_toks[d] = static_cast<int>(plan.tokens[static_cast<size_t>(d)]);
                    v_pos[d] = static_cast<int>(pos + d);
                }
                v_toks[fork_idx] = static_cast<int>(fp.d0_r2);
                v_pos[fork_idx] = static_cast<int>(pos + 1);
                v_toks[fork_idx + 1] = static_cast<int>(fp.d1_cond);
                v_pos[fork_idx + 1] = static_cast<int>(pos + 2);
            }
        }
        if (!use_fork) {
            int32_t chain[kQ4SoloSpecMaxDraft]{};
            const int32_t chain_n = sam_.propose_chain(cur_tok, chain, std::min(k_opt, kQ4SoloSpecMaxDraft));
            if (chain_n <= 0) return out;
            plan.init_root(cur_tok);
            int32_t p_node = 0;
            v_toks[0] = static_cast<int>(cur_tok);
            v_pos[0] = static_cast<int>(pos);
            for (int32_t d = 0; d < chain_n; ++d) {
                p_node = plan.add_child(p_node, chain[d], 1.0f, xe2::core::XeTreeNodeSource::SamStandalone);
                v_toks[1 + d] = static_cast<int>(chain[d]);
                v_pos[1 + d] = static_cast<int>(pos + 1 + d);
            }
            m_ver = plan.num_nodes;
        }
        if (m_ver <= 1) return out;

        const auto t_ver0 = std::chrono::steady_clock::now();
        int next_toks_i[kQ4SoloSpecMaxDraft + 1]{};
        forward_fn(v_toks, v_pos, m_ver, use_fork, next_toks_i);

        const auto is_eos_fn = [&](int32_t tid) -> bool { return eos_ids.count(static_cast<int>(tid)) > 0; };
        xe2::core::TreeVerifyResult tvr{};
        if (!do_sample) {
            std::array<int32_t, kQ4SoloSpecMaxDraft + 1> next_toks32{};
            for (int32_t i = 0; i < m_ver; ++i) next_toks32[static_cast<size_t>(i)] = static_cast<int32_t>(next_toks_i[i]);
            tvr = xe2::core::TreeVerifyDriver::verify_greedy(
                plan, pos, next_toks32.data(), emitted_so_far, max_tokens, stop_on_eos, is_eos_fn);
        } else {
            tvr = xe2::core::TreeVerifyDriver::verify_walk(
                plan, pos,
                [&](int32_t node, int32_t) -> int32_t { return static_cast<int32_t>(sample_row_fn(node, m_ver)); },
                emitted_so_far, max_tokens, stop_on_eos, is_eos_fn, [](int32_t) noexcept {});
        }

        if (use_fork && tvr.accepted > 0 && tvr.accepted_node_indices[1] == fork_idx) {
            for (int32_t d = 0; d < tvr.accepted; ++d) {
                v_toks[1 + d] = static_cast<int>(tvr.accepted_tokens[static_cast<size_t>(d)]);
            }
            promote_fork_fn(static_cast<int>(pos), static_cast<int>(fork_idx), static_cast<int>(tvr.accepted));
        }

        const int32_t n_commit = tvr.n_commit;
        if (n_commit > 0) {
            commit_fn(v_toks, static_cast<int>(pos), static_cast<int>(n_commit));
        }
        const auto t_end = std::chrono::steady_clock::now();
        const double draft_ms = std::chrono::duration<double, std::milli>(t_ver0 - t_draft0).count();
        const double ver_ms = std::chrono::duration<double, std::milli>(t_end - t_ver0).count();
        const int32_t drafted = m_ver - 1;
        cost_.observe_verify(concurrency, drafted, ver_ms, draft_ms);
        cost_.observe_acceptance(drafted, tvr.accepted);

        // Strict pending-anchor contract: ingest anchor + accepted drafts ONLY (never bonus!).
        sam_.append(cur_tok);
        for (int32_t d = 0; d < tvr.accepted; ++d) {
            sam_.append(tvr.accepted_tokens[static_cast<size_t>(d)]);
        }

        out.handled = true;
        out.used_fork = use_fork;
        out.drafted = drafted;
        out.accepted = tvr.accepted;
        out.bonus = tvr.bonus_token;
        out.n_commit = n_commit;
        for (int32_t d = 0; d < tvr.accepted; ++d) {
            out.accepted_tokens[static_cast<size_t>(d)] = tvr.accepted_tokens[static_cast<size_t>(d)];
        }
        for (int32_t c = 0; c < n_commit; ++c) {
            out.committed_input_tokens[static_cast<size_t>(c)] = static_cast<int32_t>(v_toks[c]);
        }
        return out;
    }

    const xe2::core::SAMTreeDrafter& sam() const noexcept { return sam_; }
    xe2::core::SAMTreeDrafter& sam() noexcept { return sam_; }
    const xe2::core::SpecCostModel& cost_model() const noexcept { return cost_; }
    xe2::core::SpecCostModel& cost_model() noexcept { return cost_; }

private:
    xe2::core::SAMTreeDrafter sam_;
    xe2::core::SpecCostModel cost_;
};

} // namespace xe2
