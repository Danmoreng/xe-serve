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

    // k_draft: drafts the DFlash-2 pass may propose (--dflash-k).
    explicit MuseSpecPolicy(int k_draft) : k_draft_(std::clamp(k_draft, 1, kMaxDraft)) {
        for (int b = 0; b < kConfBins; ++b) {
            const double mid = ((double)b + 0.5) / kConfBins;
            conf_ok_[(size_t)b] = kPrior * (0.10 + 0.85 * mid);
            conf_n_[(size_t)b] = kPrior;
        }
        copy_len_ = kCopyPrior;
    }

    void observe(const int* t, size_t n) { ctx_.append(t, n); }
    void observe(int t) { ctx_.append(t); }

    // Context copy for this round, or an empty `out` when a DFlash-2 round is expected to emit tokens faster.
    void propose_copy(int cap, std::vector<int32_t>& out) {
        cap = std::min(cap, kMaxDraft);
        const int m = ctx_.find(cap, out);
        copy_bin_ = -1;
        if (m == 0) return;
        const int b = bin_of(m);
        const double want = copy_len_[(size_t)b];
        const int k = std::min(cap, want >= 4.0 ? kMaxDraft : 7);
        const double copy_rate = (1.0 + std::min(want, (double)k)) / (1.0 + kRow * k);
        const double draft_rate = (1.0 + draft_len_) / (1.0 + kDraftPass + kRow * draft_k_);
        if (copy_rate <= draft_rate) {
            out.clear();
            return;
        }
        out.resize((size_t)k);
        copy_bin_ = b;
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
        double& e = copy_len_[(size_t)copy_bin_];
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
        for (size_t b = 0; b < copy_len_.size(); ++b) copy_len_[b] += kCopyDrift * (kCopyPrior[b] - copy_len_[b]);
    }

    int k_draft() const { return k_draft_; }
    double accept_rate(float c) const {
        const size_t b = (size_t)conf_bin(c);
        return std::clamp(conf_ok_[b] / conf_n_[b], 0.02, 0.99);
    }

private:
    static constexpr int kConfBins = 10;
    static constexpr double kPrior = 8.0, kConfDecay = 0.98;
    static constexpr double kCopyAlpha = 0.3, kCopyDrift = 0.01, kDraftAlpha = 0.1;
    // Expected accepted drafts by match length 3-4, 5-7, 8-15, 16-31, 32+.
    static constexpr std::array<double, 5> kCopyPrior{1.5, 3.0, 6.0, 9.0, 12.0};

    static int bin_of(int m) { return m >= 32 ? 4 : m >= 16 ? 3 : m >= 8 ? 2 : m >= 5 ? 1 : 0; }
    static int conf_bin(float c) { return std::clamp((int)(c * (float)kConfBins), 0, kConfBins - 1); }

    int k_draft_;
    MuseContextCopy ctx_;
    std::array<double, kConfBins> conf_ok_{}, conf_n_{};
    std::array<double, 5> copy_len_{};
    double draft_len_ = 2.0, draft_k_ = 5.0;
    int copy_bin_ = -1;
};

} // namespace xe2
