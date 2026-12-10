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

// Range of XE_DFLASH_SUFFIX_SKIP: the session's SuffixDrafter indexes n-grams of 3..8 tokens.
inline constexpr int kSuffixSkipMin = 3, kSuffixSkipMax = 8, kSuffixSkipDefault = 4;

// suffix_k: --suffix-draft (0 = not given). legacy_first: the session already runs the suffix-first fast path
// (k_max above the drafter block and XE_DFLASH_NO_SUFFIX_FIRST unset); it keeps its 6-gram / 8-token gate.
// --suffix-draft turns the cascade on with K_skip = XE_DFLASH_SUFFIX_SKIP (default 4) for both thresholds and the
// backoff. XE_DFLASH_NO_SUFFIX_FIRST=1 turns both off.
inline SuffixCascadeConfig suffix_cascade_config(int suffix_k, bool legacy_first, bool no_suffix_first) {
    SuffixCascadeConfig c;
    if (no_suffix_first) return c;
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
