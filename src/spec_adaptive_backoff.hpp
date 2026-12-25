// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

// History-only speculative decoding guards:
//   1. Post-EOS / max_tokens over-commit clamping (#189): caps accepted draft spans before KV, recurrent
//      (GDN / Mamba / MLA), drafter-tap, and prefix-cache state commits so phantom tokens past an EOS or
//      max_tokens stop boundary never enter live state.
//   2. Universal history-only adaptive speculative backoff (Glm5SpecBackoff stopping-rule generalization):
//      cools draft depth K cleanly to 0 when acceptance collapses on high-entropy text, probes periodically
//      with exponential cooldown (4 -> 8 -> 16 -> 32), and restores full K immediately when acceptance returns.
//      Because K_t depends strictly on committed step-(< t) history, greedy output is bit-identical to serial
//      decode (ndiff = 0) and sampled rejection / target-draw distributions have zero bias.
//      Opt-out for A/B benchmarking: XE_SPEC_NO_BACKOFF=1.

#include "env_flag.hpp"

#include <algorithm>
#include <cstdint>
#include <set>

namespace xe2 {

struct SpecClampResult {
    int accepted = 0;   // draft tokens emitted before `bonus` (0 <= accepted <= raw_accepted)
    int bonus = 0;      // final token emitted by this step when n_commit > 0
    int n_commit = 0;   // input rows [anchor, drafts[0 .. accepted - 1]] to commit (1 + accepted, or 0 if already full)
    bool clamped = false;
};

// Pure host helper for speculative post-verify state commits (#189).
// In xe-serve, a speculative step verifies `v_toks = [anchor, draft_toks[0 .. k - 1]]`, emits
// `draft_toks[0 .. accepted - 1]` followed by `bonus`, and commits `1 + accepted` input rows (`v_toks[0 .. accepted]`).
// If `draft_toks[d]` (0 <= d < accepted) is an active EOS token or reaches `max_tokens`, generation stops at
// `draft_toks[d]`: that stopping token becomes `bonus`, `accepted` clamps to `d`, and `n_commit` clamps to `1 + d`
// so neither the stopping token nor any trailing verified draft tokens are committed into live KV/recurrent/drafter state.
inline SpecClampResult clamp_spec_accepted(const int* draft_toks,
                                           int n_acc,
                                           int bonus,
                                           int emitted_so_far,
                                           int max_tokens,
                                           bool stop_on_eos,
                                           const std::set<int>& eos_ids) {
    if (n_acc < 0) n_acc = 0;
    if (max_tokens > 0 && emitted_so_far >= max_tokens) {
        return {0, bonus, 0, true};
    }
    for (int d = 0; d < n_acc; ++d) {
        const int tok = draft_toks[d];
        const bool hit_eos = stop_on_eos && (eos_ids.count(tok) > 0);
        const bool hit_len = (max_tokens > 0) && (emitted_so_far + d + 1 >= max_tokens);
        if (hit_eos || hit_len) {
            return {d, tok, 1 + d, true};
        }
    }
    return {n_acc, bonus, 1 + n_acc, false};
}

// In-place convenience wrapper updating `(n_acc, bonus)` and returning `n_commit` (`1 + clamped_n_acc`).
inline int clamp_spec_accepted_tokens(const int* draft_toks,
                                      int& n_acc,
                                      int& bonus,
                                      int emitted_so_far,
                                      int max_tokens,
                                      bool stop_on_eos,
                                      const std::set<int>& eos_ids) {
    const SpecClampResult res = clamp_spec_accepted(
        draft_toks, n_acc, bonus, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
    n_acc = res.accepted;
    bonus = res.bonus;
    return res.n_commit;
}

inline bool spec_backoff_env_enabled() {
    return !env_flag_on("XE_SPEC_NO_BACKOFF");
}

struct SpecBackoffConfig {
    bool enabled = true;
    int zero_streak_limit = 5;   // consecutive 0-accept rounds before cooling down (matches Glm5 mtp_bo)
    int first_cool = 4;          // initial serial cooldown steps before probing
    int max_cool = 32;           // cap on exponential cooldown doubling (4 -> 8 -> 16 -> 32)
    int min_window_rounds = 8;   // warmup rounds before low-EMA collapse can trigger
    double collapse_rate = 0.12; // sustained per-draft acceptance rate below which drafting cools down
    double recover_rate = 0.25;  // probe acceptance rate required to exit cooldown back to full K
    double ema_alpha = 0.20;     // EMA weight per speculative round
};

// Settings for a drafter whose whole round costs little more than one serial step, so that a round pays off from
// `break_even` accepted drafts on average (round time / serial step time - 1). Cools down only when the mean accepted
// count falls below that; zero-accept rounds are common in ordinary text and count through the mean, not as a streak.
inline SpecBackoffConfig break_even_backoff_config(int k, double break_even) {
    SpecBackoffConfig cfg;
    cfg.enabled = spec_backoff_env_enabled();
    cfg.zero_streak_limit = 12;
    cfg.ema_alpha = 0.10;
    cfg.collapse_rate = break_even / std::max(1, k);
    cfg.recover_rate = 1.0 / std::max(1, k);
    return cfg;
}

class SpecAdaptiveBackoff {
public:
    SpecAdaptiveBackoff() : SpecAdaptiveBackoff(default_config()) {}

    explicit SpecAdaptiveBackoff(SpecBackoffConfig cfg)
        : cfg_(cfg), next_cool_(std::max(1, cfg.first_cool)) {
        cfg_.zero_streak_limit = std::max(1, cfg_.zero_streak_limit);
        cfg_.first_cool = std::max(1, cfg_.first_cool);
        cfg_.max_cool = std::max(cfg_.first_cool, cfg_.max_cool);
        cfg_.min_window_rounds = std::max(1, cfg_.min_window_rounds);
    }

    static SpecBackoffConfig default_config() {
        SpecBackoffConfig cfg;
        cfg.enabled = spec_backoff_env_enabled();
        return cfg;
    }

    bool enabled() const { return cfg_.enabled; }
    bool blocked() const { return cfg_.enabled && cool_ > 0; }
    bool probing() const { return cfg_.enabled && cool_ == 0 && probing_; }
    int cool() const { return cool_; }
    int zero_streak() const { return zero_fails_; }
    double ema_rate() const { return ema_rate_; }
    long long rounds() const { return rounds_; }
    long long skipped_steps() const { return skipped_steps_; }
    long long cooldowns() const { return cooldowns_; }
    long long recoveries() const { return recoveries_; }

    // History-only draft depth selector: returns 0 while cooling down, else full `k_cap`.
    int choose_k(int k_cap) const {
        if (k_cap <= 0) return 0;
        if (!cfg_.enabled) return k_cap;
        return cool_ > 0 ? 0 : k_cap;
    }

    // Advance one serial step taken while `blocked()` was true.
    void tick() {
        if (!cfg_.enabled) return;
        if (cool_ > 0) {
            --cool_;
            ++skipped_steps_;
        }
    }

    // Record the outcome of a completed speculative round (`drafted >= 1`).
    void on_round(int drafted, int accepted) {
        if (!cfg_.enabled || drafted <= 0) return;
        const int acc = std::clamp(accepted, 0, drafted);
        const double rate = static_cast<double>(acc) / static_cast<double>(drafted);
        ++rounds_;
        ema_rate_ = (1.0 - cfg_.ema_alpha) * ema_rate_ + cfg_.ema_alpha * rate;

        if (probing_) {
            if (acc > 0 && rate >= cfg_.recover_rate) {
                probing_ = false;
                zero_fails_ = 0;
                cool_ = 0;
                next_cool_ = cfg_.first_cool;
                ema_rate_ = std::max(ema_rate_, std::max(cfg_.recover_rate, rate));
                ++recoveries_;
                return;
            }
            if (acc == 0) ++zero_fails_;
            enter_cooldown();
            return;
        }

        if (acc > 0) {
            zero_fails_ = 0;
        } else {
            ++zero_fails_;
        }

        const bool zero_trip = (zero_fails_ >= cfg_.zero_streak_limit);
        const bool low_trip = (rounds_ >= cfg_.min_window_rounds && ema_rate_ < cfg_.collapse_rate);
        if (zero_trip || low_trip) {
            enter_cooldown();
        }
    }

    void reset() {
        zero_fails_ = 0;
        cool_ = 0;
        next_cool_ = cfg_.first_cool;
        rounds_ = 0;
        ema_rate_ = 0.50;
        probing_ = false;
        skipped_steps_ = 0;
        cooldowns_ = 0;
        recoveries_ = 0;
    }

private:
    void enter_cooldown() {
        cool_ = next_cool_;
        next_cool_ = std::min(cfg_.max_cool, next_cool_ * 2);
        probing_ = true;
        ++cooldowns_;
    }

    SpecBackoffConfig cfg_{};
    int zero_fails_ = 0;
    int cool_ = 0;
    int next_cool_ = 4;
    long long rounds_ = 0;
    double ema_rate_ = 0.50;
    bool probing_ = false;
    long long skipped_steps_ = 0;
    long long cooldowns_ = 0;
    long long recoveries_ = 0;
};

// DFlash-2 drafters often run at 10-20% per-draft acceptance yet still beat serial decode because a
// 15-row verify reads the same weights as one decode step. The fixed 12%/25% acceptance policy cooled
// them down permanently (e.g. LFM3 at 14.6% acceptance skipped ~90% of rounds). Cap the break-even
// policy to the measured round/step ratio instead; rollback XE_SPEC_BACKOFF_LEGACY=1 restores default.
inline SpecAdaptiveBackoff speculative_dflash_backoff(int k, double break_even = 0.35) {
    if (k >= 4 && !env_flag_on("XE_SPEC_BACKOFF_LEGACY")) {
        return SpecAdaptiveBackoff(break_even_backoff_config(k, break_even));
    }
    return SpecAdaptiveBackoff();
}

} // namespace xe2
