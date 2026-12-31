// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Per-request draft policy of the Muse Glimmer single-slot speculative loop. Host only, no VRAM.
//
// 1. Context copy. Text the model repeats from its context (an edited file, a quoted log, JSON keys) is drafted by
//    copying the continuation of the longest earlier match. Such a round skips the DFlash-2 pass and verifies up to
//    15 drafts, more than the drafter's --dflash-k.
// 2. Draft length. Of the drafts DFlash-2 proposes, the target verifies a prefix: a draft joins while the chance that
//    the round reaches and accepts it pays for its verify row.
//
// Exactness. Greedy output depends on the draft only where verify rows are not M-invariant. For sampled
// output a draft may depend on history, and whether draft d is verified may depend on history and on what is fixed
// before draft d is drawn. A context copy is a function of the committed tokens (a point-mass draft: accepted with
// p(x), else redrawn without x). conf[d] is the top probability of the row draft d is drawn from, so verify_len() may
// read conf[0..d] to decide on draft d, and does not read further. No decision reads a clock: a seed gives one output.
//
// XE_MUSE_SPEC_POLICY=0 turns both parts off.
#include "env_flag.hpp"
#include "xe_core/sam_tree_drafter.hpp"
#include "xe_core/spec_cost_model.hpp"
#include "xe_ram_ngram.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace xe2 {

// Longest-match lookup over the committed tokens: a hash chain over 3-grams.
class MuseContextCopy {
public:
    static constexpr int kGram = 3;
    static constexpr int kMaxMatch = 32;  // a longer match is not told apart from this one
    static constexpr int kMaxProbe = 64;  // chain entries one lookup may visit

    MuseContextCopy() : head_((size_t)1 << kBits, -1) {}

    void append(int token) {
        toks_.push_back(token);
        prev_.push_back(-1);
        const int n = (int)toks_.size();
        if (n < kGram) return;
        int32_t& h = head_[slot(n)];
        prev_[(size_t)n - 1] = h;
        h = n;
    }
    void append(const int* t, size_t n) {
        toks_.reserve(toks_.size() + n);
        prev_.reserve(prev_.size() + n);
        for (size_t i = 0; i < n; ++i) append(t[i]);
    }
    int size() const { return (int)toks_.size(); }
    const std::vector<int32_t>& tokens() const { return toks_; }

    // Copies up to `cap` tokens that followed the longest earlier match of the tail (the latest one among equals)
    // into out. Returns the match length, 0 when there is none. A match that runs into the tail repeats its period.
    int find(int cap, std::vector<int32_t>& out) const {
        out.clear();
        const int n = (int)toks_.size();
        if (cap <= 0 || n <= kGram) return 0;
        int best = 0, src = -1;
        int p = prev_[(size_t)n - 1];
        for (int i = 0; i < kMaxProbe && p > 0 && best < kMaxMatch; ++i, p = prev_[(size_t)p - 1]) {
            int len = 0;
            while (len < kMaxMatch && len < p && toks_[(size_t)(p - 1 - len)] == toks_[(size_t)(n - 1 - len)]) ++len;
            if (len >= kGram && len > best) { best = len; src = p; }
        }
        if (src < 0) return 0;
        for (int j = 0; j < cap; ++j) out.push_back(src + j < n ? toks_[(size_t)(src + j)] : out[(size_t)(src + j - n)]);
        return best;
    }

private:
    static constexpr int kBits = 16;
    size_t slot(int end) const {
        uint32_t h = 2166136261u;
        for (int i = 0; i < kGram; ++i) h = (h ^ (uint32_t)toks_[(size_t)(end - 1 - i)]) * 16777619u;
        h ^= h >> 15;
        h *= 2654435761u;
        return (size_t)(h >> (32 - kBits));
    }
    std::vector<int32_t> toks_, prev_, head_;  // positions are ends of a 3-gram, 1-based; -1 ends a chain
};

class MuseSpecPolicy {
public:
    static constexpr int kMaxDraft = 15;  // MuseGlimmerModel::kMaxVerify - 1
    // Time of one round relative to a verify pass of one row. 1x Arc Pro B50, EXL3 4.0 bpw: 68 ms, then 1.7 ms per
    // row; 14 ms for the DFlash-2 pass. The same ratios hold within 20 % for 3.5 bpw.
    static constexpr double kRow = 0.025;
    static constexpr double kDraftPass = 0.20;

    static bool env_enabled() {
        const char* v = std::getenv("XE_MUSE_SPEC_POLICY");
        return v == nullptr || v[0] == '\0' || env_flag_on("XE_MUSE_SPEC_POLICY");
    }

    // Default ON lossless zero-VRAM SAM tree (standalone + DFlash-2 donor); rollback via XE_DISABLE_SAM_TREE=1.
    static bool sam_tree_enabled() {
        return env_enabled() && !env_flag_on("XE_DISABLE_SAM_TREE");
    }

    static xe2::core::SamTreeConfig default_sam_config() noexcept {
        xe2::core::SamTreeConfig cfg{};
        // Compact ~1.8 MiB per-request arena (well within <= 8 MiB budget) with fast reset & O(1) append.
        cfg.max_states = 16384;
        cfg.max_edges = 32768;
        cfg.hash_bits = 16;
        cfg.ring_cap = 16384;
        cfg.retain_on_compact = 4096;
        cfg.max_branch = 3;
        cfg.min_match_len = 2;
        cfg.max_depth = kMaxDraft;
        return cfg;
    }

    static xe2::core::SpecCostConfig default_cost_config() noexcept {
        xe2::core::SpecCostConfig cfg{};
        cfg.is_moe = false;
        cfg.base_decode_ms = 27.7;
        cfg.draft_fixed_ms = 5.5;
        cfg.per_row_compute_ms = 0.55;
        cfg.per_row_kv_ms = 0.15;
        return cfg;
    }

    // k_draft: drafts the DFlash-2 pass may propose (--dflash-k).
    explicit MuseSpecPolicy(int k_draft)
        : k_draft_(std::clamp(k_draft, 1, kMaxDraft)),
          sam_(default_sam_config()),
          cost_model_(default_cost_config()) {
        for (int b = 0; b < kConfBins; ++b) {
            const double mid = ((double)b + 0.5) / kConfBins;
            conf_ok_[(size_t)b] = kPrior * (0.10 + 0.85 * mid);
            conf_n_[(size_t)b] = kPrior;
        }
        copy_len_ = kCopyPrior;
        ram_copy_len_ = kRamCopyPrior;
    }

    void set_ram_pool(const XeRamNgramPool* pool) noexcept { pool_ = pool; }
    const XeRamNgramPool* ram_pool() const noexcept { return pool_; }
    const std::vector<int32_t>& history_tokens() const noexcept { return ctx_.tokens(); }

    // Observe tokens up through the current verify anchor (as required by MuseContextCopy::find()).
    // Internally lags `sam_` by 1 token (`sam_pending_tok_`) so `sam_` always holds observed[0..N-2],
    // the exact suffix state immediately preceding the current verify anchor (`observed[N-1]`).
    void observe(const int* t, size_t n) {
        ctx_.append(t, n);
        if (t != nullptr && n > 0) {
            for (size_t i = 0; i < n; ++i) observe_sam_delayed(t[i]);
        }
    }
    void observe(int t) {
        ctx_.append(t);
        observe_sam_delayed(t);
    }
    int32_t sam_pending_token() const noexcept { return sam_pending_tok_; }

    // Context copy for this round, or an empty `out` when a DFlash-2 round is expected to emit tokens faster.
    void propose_copy(int cap, std::vector<int32_t>& out) {
        propose_copy_with_pool(cap, pool_, out);
    }

    // Hybrid in-context + shared Host-RAM n-gram pool copy proposal.
    // Selects the higher expected token rate between local context and host-RAM pool,
    // only skipping DFlash-2 when the copy rate strictly beats the calibrated DFlash-2 rate.
    void propose_copy_with_pool(int cap, const XeRamNgramPool* pool, std::vector<int32_t>& out) {
        cap = std::min(cap, kMaxDraft);
        out.clear();
        copy_bin_ = -1;
        copy_from_pool_ = false;
        if (cap <= 0) return;

        const double draft_rate = (1.0 + draft_len_) / (1.0 + kDraftPass + kRow * draft_k_);

        std::vector<int32_t> local_out;
        const int m_local = ctx_.find(cap, local_out);
        double local_rate = 0.0;
        int local_k = 0, local_b = -1;
        if (m_local > 0 && !local_out.empty()) {
            local_b = bin_of(m_local);
            const double want = copy_len_[(size_t)local_b];
            local_k = std::min({cap, (int)local_out.size(), want >= 4.0 ? kMaxDraft : 7});
            local_rate = (1.0 + std::min(want, (double)local_k)) / (1.0 + kRow * local_k);
        }

        std::vector<int32_t> pool_out;
        double pool_rate = 0.0;
        int pool_k = 0, pool_b = -1;
        // Skip probing the shared host-RAM pool when local context already has a strong >= 8-token match.
        // Require >= 8 matched tokens from the shared pool to bypass DFlash-2 so common 5-gram boilerplate
        // across multi-million-token repositories never triggers false-positive bypasses.
        if (m_local < 8 && pool && pool->enabled() && ctx_.size() >= 8) {
            const auto& toks = ctx_.tokens();
            const int tail_len = std::min((int)toks.size(), XeRamNgramPool::kMaxMatch);
            const int m_pool = pool->lookup(toks.data() + toks.size() - tail_len, tail_len, cap, pool_out, 8);
            if (m_pool >= 8 && m_pool > m_local && !pool_out.empty()) {
                pool_b = bin_of(m_pool);
                const double want = ram_copy_len_[(size_t)pool_b];
                pool_k = std::min({cap, (int)pool_out.size(), want >= 4.0 ? kMaxDraft : 7});
                pool_rate = (1.0 + std::min(want, (double)pool_k)) / (1.0 + kRow * pool_k);
            }
        }

        if (local_rate <= draft_rate && pool_rate <= draft_rate) return;
        if (local_rate >= pool_rate) {
            local_out.resize((size_t)local_k);
            out = std::move(local_out);
            copy_bin_ = local_b;
            copy_from_pool_ = false;
        } else {
            pool_out.resize((size_t)pool_k);
            out = std::move(pool_out);
            copy_bin_ = pool_b;
            copy_from_pool_ = true;
        }
    }

    // Suggest a zero-extra-GPU-row suffix branch to graft into DFlash-2's MuseTreePlan
    // when a strong match (>= 8 tokens) exists but did not skip DFlash-2.
    // Short 3..7 token matches are NOT grafted into full M=16 trees because DFlash-2 Tree-15
    // branches outperform heuristic n-grams on Code/Tool workloads.
    int suggest_tree_graft(int cap, const XeRamNgramPool* pool,
                           std::vector<int32_t>& out, float& out_step_prob) const {
        out.clear();
        out_step_prob = 0.0f;
        cap = std::min(cap, kMaxDraft);
        if (cap <= 0) return 0;

        std::vector<int32_t> local_out;
        const int m_local = ctx_.find(cap, local_out);
        double local_want = 0.0;
        if (m_local >= 8 && !local_out.empty()) {
            local_want = copy_len_[(size_t)bin_of(m_local)];
        }

        std::vector<int32_t> pool_out;
        int m_pool = 0;
        double pool_want = 0.0;
        if (m_local < 8 && pool && pool->enabled() && ctx_.size() >= 8) {
            const auto& toks = ctx_.tokens();
            const int tail_len = std::min((int)toks.size(), XeRamNgramPool::kMaxMatch);
            m_pool = pool->lookup(toks.data() + toks.size() - tail_len, tail_len, cap, pool_out, 8);
            if (m_pool >= 8 && m_pool > m_local && !pool_out.empty()) {
                pool_want = ram_copy_len_[(size_t)bin_of(m_pool)];
            }
        }

        if (local_want <= 0.0 && pool_want <= 0.0) return 0;
        if (local_want >= pool_want && m_local >= 8) {
            out = std::move(local_out);
            out_step_prob = (float)std::clamp(local_want / (local_want + 1.0), 0.35, 0.90);
            return m_local;
        }
        out = std::move(pool_out);
        out_step_prob = (float)std::clamp(pool_want / (pool_want + 1.0), 0.35, 0.90);
        return m_pool;
    }

    // Zero-sidecar multi-branch Suffix-Automaton tree proposal (0 B VRAM, < 20 us).
    int propose_sam_tree(int anchor_tok, int max_nodes, xe2::core::XeTreePlan& out_plan,
                         int min_match_override = -1) const noexcept {
        out_plan = sam_.propose_tree(static_cast<int32_t>(anchor_tok), max_nodes, min_match_override);
        return out_plan.num_nodes;
    }

    // Free SAM suffix-automaton donor branches merged into any remaining slots of a DFlash-2 tree.
    int donate_sam_branches(xe2::core::XeTreePlan& plan, int max_nodes,
                            int min_match_len = 3, int max_donate_nodes = 6) noexcept {
        return sam_.donate_branches_into(plan, max_nodes, plan.tokens[0], min_match_len, max_donate_nodes);
    }

    // Observe step wall time into the shared Xe2 SpecCostModel for concurrency-aware K*(C) & prefill chunking.
    void observe_step_timing(int concurrency, int k, double verify_ms, int accepted, double draft_ms = -1.0) noexcept {
        if (k <= 0) {
            cost_model_.observe_decode(concurrency, verify_ms);
        } else {
            cost_model_.observe_verify(concurrency, k, verify_ms, draft_ms);
            if (accepted >= 0) cost_model_.observe_acceptance(k, accepted);
        }
    }

    // How many of the k proposed drafts the target verifies, 1..k. conf[d]: see the exactness note above.
    int verify_len(const float* conf, int k) const {
        double reach = 1.0, tokens = 1.0;
        for (int d = 0; d < k; ++d) {
            reach *= accept_rate(conf[d]);
            const double round = 1.0 + kDraftPass + kRow * d;
            // One more row costs kRow of time and adds `reach` tokens.
            if (d > 0 && reach * round <= kRow * tokens) return d;
            tokens += reach;
        }
        return k;
    }

    void on_copy_round(int drafted, int accepted) {
        if (copy_bin_ < 0) return;
        // A fully accepted copy would have gone on: count it as the longest one.
        const double got = accepted >= drafted ? (double)kMaxDraft : (double)accepted;
        auto& tbl = copy_from_pool_ ? ram_copy_len_ : copy_len_;
        double& e = tbl[(size_t)copy_bin_];
        e += kCopyAlpha * (got - e);
    }
    void on_draft_round(const float* conf, int verified, int accepted) {
        for (int d = 0; d < verified && d <= accepted; ++d) {
            const size_t b = (size_t)conf_bin(conf[d]);
            conf_ok_[b] = conf_ok_[b] * kConfDecay + (d < accepted ? 1.0 : 0.0);
            conf_n_[b] = conf_n_[b] * kConfDecay + 1.0;
        }
        on_tree_draft_round(verified, accepted);
    }
    void on_tree_draft_round(int verified, int accepted) {
        draft_len_ += kDraftAlpha * ((double)accepted - draft_len_);
        draft_k_ += kDraftAlpha * ((double)verified - draft_k_);
        // Classes a request stopped using drift back to their prior and are tried again.
        for (size_t b = 0; b < copy_len_.size(); ++b) {
            copy_len_[b] += kCopyDrift * (kCopyPrior[b] - copy_len_[b]);
            ram_copy_len_[b] += kCopyDrift * (kRamCopyPrior[b] - ram_copy_len_[b]);
        }
    }

    int k_draft() const { return k_draft_; }
    double accept_rate(float c) const {
        const size_t b = (size_t)conf_bin(c);
        return std::clamp(conf_ok_[b] / conf_n_[b], 0.02, 0.99);
    }
    const xe2::core::SAMTreeDrafter& sam() const noexcept { return sam_; }
    xe2::core::SAMTreeDrafter& sam() noexcept { return sam_; }
    const xe2::core::SpecCostModel& cost_model() const noexcept { return cost_model_; }
    xe2::core::SpecCostModel& cost_model() noexcept { return cost_model_; }

private:
    static constexpr int kConfBins = 10;
    static constexpr double kPrior = 8.0, kConfDecay = 0.98;
    static constexpr double kCopyAlpha = 0.3, kCopyDrift = 0.01, kDraftAlpha = 0.1;
    // Expected accepted drafts by match length 3-4, 5-7, 8-15, 16-31, 32+.
    // Conservative priors on short 3-7 token matches prevent JSON/code boilerplate from
    // hijacking DFlash-2 Tree-15, while genuine >= 8-token spans still bypass immediately.
    static constexpr std::array<double, 5> kCopyPrior{1.0, 2.5, 5.5, 9.0, 12.0};
    // Conservative priors for cross-session / repo-seeded host-RAM pool matches.
    static constexpr std::array<double, 5> kRamCopyPrior{0.8, 1.8, 5.0, 8.5, 11.5};

    static int bin_of(int m) { return m >= 32 ? 4 : m >= 16 ? 3 : m >= 8 ? 2 : m >= 5 ? 1 : 0; }
    static int conf_bin(float c) { return std::clamp((int)(c * (float)kConfBins), 0, kConfBins - 1); }

    void observe_sam_delayed(int t) noexcept {
        if (t < 0) return;
        if (sam_pending_tok_ >= 0) sam_.append(sam_pending_tok_);
        sam_pending_tok_ = static_cast<int32_t>(t);
    }

    int k_draft_;
    MuseContextCopy ctx_;
    xe2::core::SAMTreeDrafter sam_;
    int32_t sam_pending_tok_ = -1;
    xe2::core::SpecCostModel cost_model_;
    std::array<double, kConfBins> conf_ok_{}, conf_n_{};
    std::array<double, 5> copy_len_{};
    std::array<double, 5> ram_copy_len_{};
    double draft_len_ = 3.5, draft_k_ = 15.0;
    int copy_bin_ = -1;
    bool copy_from_pool_ = false;
    const XeRamNgramPool* pool_ = nullptr;
};

} // namespace xe2
