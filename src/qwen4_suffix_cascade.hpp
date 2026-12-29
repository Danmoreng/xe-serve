// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Suffix-seeded DFlash-2 cascade (--suffix-draft together with --dflash, Qwen4 single-slot session).
//
// Before a step drafts on the GPU, the CPU suffix matcher looks the committed stream up (< 0.02 ms, 0 bytes of VRAM
// traffic). When it finds an n-gram match of at least min_match_n tokens that continues for at least min_draft
// tokens, those tokens go straight to the target verify and the GPU drafter pass of that step is skipped.
//
// Exactness. A suffix draft is a deterministic function of the committed tokens. Greedy verify accepts the prefix
// that equals the target argmax, so the output is the serial greedy output (ndiff = 0). Sampled verify treats a
// suffix token as a point-mass draft (Sampler::verify_draft_token: accept with p(x), else resample from the target
// law with x removed), which keeps the target distribution. Whether a step bypasses depends on history only.
//
// Backoff (cascade mode): an EMA of the accepted fraction of bypass steps. Under kMinAccept the cascade stands down
// for kCooldownSteps GPU-drafted steps, then tries again, so prose that keeps matching short n-grams falls back to
// the GPU drafter instead of verifying rejected suffix drafts.
#include "drafter.hpp"
#include "env_num.hpp"

#include <algorithm>

namespace xe2 {

struct SuffixCascadeConfig {
    bool enabled = false;
    int min_match_n = 6; // shortest n-gram match that may replace the GPU draft
    int min_draft = 8;   // fewest continuation tokens that may replace it
    bool backoff = false;
};

// Range of XE_DFLASH_SUFFIX_SKIP: the session's SuffixDrafter indexes n-grams of 3..8 tokens
// (2..8 tokens when XE_DFLASH_SUFFIX_LOOKUP is enabled and XE_DFLASH_SUFFIX_SKIP=2 is requested).
inline constexpr int kSuffixSkipMin = 3, kSuffixSkipMax = 8, kSuffixSkipDefault = 4;
inline constexpr int kSuffixLookupMinMatch = 2, kSuffixLookupDefaultSkip = 3, kSuffixLookupMinDraft = 2;
inline constexpr int kSuffixLookupShortMatchMaxDraft = 4;
inline constexpr int kSuffixLookupPromptCap = 65536;
inline constexpr int kSuffixExtDefault = 8;

// Opt-in suffix-first bypass cascade (XE_DFLASH_SUFFIX_LOOKUP=1; default OFF because Glimpse AR32 already fuses
// a 16K hash suffix matcher with target-aware neural logits, so blind short-gram bypass hurts code-edit accuracy).
// Fails closed on unrecognized values via env_bool().
inline bool suffix_lookup_enabled() {
    return env_bool("XE_DFLASH_SUFFIX_LOOKUP");
}

// Default-ON zero-GPU suffix extension beyond the drafter block (K=7 -> up to K=15 when Block-1 reaches k_df_cap).
// Disabled by XE_DFLASH_SUFFIX=0.
inline bool suffix_ext_enabled() {
    const char* v = std::getenv("XE_DFLASH_SUFFIX");
    if (v == nullptr || v[0] == '\0') return true;
    return env_bool("XE_DFLASH_SUFFIX");
}

// Cap weak 3-gram (or shorter) suffix matches to <= 4 draft tokens so speculative verify stays in the
// cheap M <= 5 regime, while >= 4-gram exact code/context copies draft up to the full k_cap.
inline int cap_suffix_draft_len(const SuffixMatch& m, int k_cap) {
    if (m.num_draft <= 0 || k_cap <= 0) return 0;
    const int raw = std::min(m.num_draft, k_cap);
    if (m.match_len <= kSuffixLookupDefaultSkip) {
        return std::min(raw, kSuffixLookupShortMatchMaxDraft);
    }
    return raw;
}

// suffix_k: --suffix-draft (0 = not given). legacy_first: the session already runs the suffix-first fast path
// (explicit k_max above the drafter block and XE_DFLASH_NO_SUFFIX_FIRST unset); it keeps its 6-gram / 8-token gate.
// --suffix-draft turns the cascade on with K_skip = XE_DFLASH_SUFFIX_SKIP (default 4) for both thresholds and the
// backoff. suffix_lookup (opt-in XE_DFLASH_SUFFIX_LOOKUP=1) enables the cascade even without
// --suffix-draft using K_skip = XE_DFLASH_SUFFIX_SKIP (default 3, range [2, 8]) and >=2 continuation tokens
// (with EMA backoff). XE_DFLASH_NO_SUFFIX_FIRST=1 turns all suffix-first bypasses off.
inline SuffixCascadeConfig suffix_cascade_config(int suffix_k, bool legacy_first, bool no_suffix_first,
                                                 bool suffix_lookup = false) {
    SuffixCascadeConfig c;
    if (no_suffix_first) return c;
    if (suffix_lookup) {
        const int skip = (int)env_int("XE_DFLASH_SUFFIX_SKIP", kSuffixLookupDefaultSkip,
                                      kSuffixLookupMinMatch, kSuffixSkipMax);
        c.enabled = true;
        c.min_match_n = skip;
        c.min_draft = suffix_k > 0 ? std::min(kSuffixLookupMinDraft, suffix_k) : kSuffixLookupMinDraft;
        c.backoff = true;
        return c;
    }
    if (suffix_k > 0) {
        const int skip = (int)env_int("XE_DFLASH_SUFFIX_SKIP", kSuffixSkipDefault, kSuffixSkipMin, kSuffixSkipMax);
        c.enabled = true;
        c.min_match_n = skip;
        c.min_draft = std::min(skip, suffix_k);
        c.backoff = true;
        return c;
    }
    c.enabled = legacy_first;
    return c;
}

class SuffixCascade {
public:
    static constexpr double kMinAccept = 0.45; // EMA of accepted / drafted over bypass steps
    static constexpr double kAlpha = 0.25;
    static constexpr int kCooldownSteps = 16;

    explicit SuffixCascade(SuffixCascadeConfig c) : c_(c) {}

    const SuffixCascadeConfig& config() const { return c_; }
    // Budget to ask the matcher for: 0 means skip the lookup this step.
    int budget(int k_cap, int suffix_cap) const {
        if (!c_.enabled || cooldown_ > 0) return 0;
        const int b = std::min(k_cap, suffix_cap);
        return b >= c_.min_draft ? b : 0;
    }
    // The match from SuffixDrafter::match_tail(nullptr, 0, budget(...), config().min_match_n) bypasses the GPU draft.
    bool take(const SuffixMatch& m) const {
        return c_.enabled && cooldown_ == 0 && m.match_len >= c_.min_match_n && m.num_draft >= c_.min_draft;
    }
    // A bypass step verified `drafted` suffix tokens and accepted `accepted` of them.
    void observe_bypass(int drafted, int accepted) {
        if (!c_.backoff || drafted <= 0) return;
        const double f = (double)std::clamp(accepted, 0, drafted) / (double)drafted;
        ema_ = n_++ == 0 ? f : ema_ + kAlpha * (f - ema_);
        if (ema_ < kMinAccept) {
            cooldown_ = kCooldownSteps;
            n_ = 0; // after the cooldown the next bypass starts a fresh estimate
            ++standdowns_;
        }
    }
    // A step the GPU drafter served.
    void observe_gpu_step() {
        if (cooldown_ > 0) --cooldown_;
    }
    int cooldown() const { return cooldown_; }
    int standdowns() const { return standdowns_; }

private:
    SuffixCascadeConfig c_;
    double ema_ = 1.0;
    int n_ = 0;
    int cooldown_ = 0;
    int standdowns_ = 0;
};

} // namespace xe2
