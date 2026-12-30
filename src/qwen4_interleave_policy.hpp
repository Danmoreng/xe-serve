// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Prefill/decode interleaving of Qwen4BatchScheduler (header-only, no Level Zero, CPU-testable:
// tests/test_interleave_policy_cpu.cpp).
//
// Each scheduler iteration may advance one prefill chunk and then runs one batched decode step for every
// decoding slot. A prefill chunk next to decoding slots is capped at 512 tokens, but at 100k+ tokens of
// context it still costs ~140 ms on a B70 against ~8-13 ms for a decode step. With strict alternation a
// short request that is already answering advances about one token per prefill chunk (~6 tok/s) for as
// long as another slot's long prompt is being read.
//
// `decode_steps_per_prefill` (--decode-steps-per-prefill, default 1) lets that many decode steps run
// between two prefill chunks while some slot is decoding:
//   - 1 is the historical behaviour: one prefill chunk per decode step.
//   - N > 1 gives in-flight answers N tokens per prefill chunk. The prefill still advances at least once
//     every N decode steps, so a long prompt is slowed, never starved.
//   - With no slot decoding, a prefill chunk runs every iteration, and the first chunk after a phase of
//     decode-only iterations is never delayed (a newly admitted request starts its prefill at once).
#include <algorithm>
#include <cmath>

namespace xe2 {

struct Qwen4InterleavePolicy {
    int decode_steps_per_prefill = 1;
    long long decode_steps_since_prefill = 1LL << 40;  // "long ago": the first prefill chunk is never held back
    // Adaptive step-time budget (opt-in via XE_ENABLE_ADAPTIVE_INTERLEAVE=1; default OFF on Pro B70):
    // Caps prefill-induced decode stalls around T* = budget_overhead_ms + max(8 ms, 1.0 * decode_step_ema_ms)
    // by (a) shrinking interleaved text prefill chunks down to 64-token tiles when prefill_ms_per_tok_ema
    // indicates a long-context stall, and (b) deferring subsequent prefill chunks while paying down any
    // overshoot debt (bounded by max_adaptive_defer_steps so prefill is never starved).
    bool adaptive_budget_enabled = false;
    double decode_step_ema_ms = 0.0;
    double prefill_ms_per_tok_ema = 0.0;
    double budget_overhead_ms = 4.0;
    double prefill_debt_ms = 0.0;
    int max_adaptive_defer_steps = 8;

    double prefill_budget_ms() const noexcept {
        const double dec = decode_step_ema_ms > 0.0 ? decode_step_ema_ms : 8.0;
        return budget_overhead_ms + std::max(8.0, dec);
    }

    void observe_decode_ms(double ms) noexcept {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        decode_step_ema_ms = (decode_step_ema_ms <= 0.0) ? ms : (0.80 * decode_step_ema_ms + 0.20 * ms);
    }

    void observe_prefill_ms(int tokens, double ms, bool had_decoding) noexcept {
        if (tokens <= 0 || !(ms > 0.0) || !std::isfinite(ms)) return;
        const double mpt = ms / static_cast<double>(tokens);
        prefill_ms_per_tok_ema = (prefill_ms_per_tok_ema <= 0.0)
                                     ? mpt
                                     : (0.70 * prefill_ms_per_tok_ema + 0.30 * mpt);
        if (adaptive_budget_enabled && had_decoding) {
            const double budget = prefill_budget_ms();
            if (ms > budget) {
                prefill_debt_ms = std::min(prefill_debt_ms + (ms - budget),
                                           budget * static_cast<double>(std::max(1, max_adaptive_defer_steps)));
            }
        }
    }

    int effective_prefill_chunk(int base_chunk, bool has_decoding, bool preserve_fixed_chunk,
                                bool is_vision = false) const noexcept {
        if (!has_decoding || preserve_fixed_chunk) return base_chunk;
        const int cap = std::min(base_chunk, 512);
        // Vision jobs keep main's stable 512-token interleaved cap (never adaptively shrunk below 512
        // and never bypassing the 512 cap when adaptive_budget_enabled is false).
        if (is_vision || !adaptive_budget_enabled || prefill_ms_per_tok_ema <= 0.0 || cap <= 64) return cap;
        const double raw = prefill_budget_ms() / prefill_ms_per_tok_ema;
        if (raw >= static_cast<double>(cap)) return cap;
        const int q = (static_cast<int>(raw) / 64) * 64;
        return std::clamp(q, std::min(64, cap), cap);
    }

    // Before the prefill phase of an iteration: run a prefill chunk now?
    bool prefill_now(bool has_prefilling, bool has_decoding) const {
        if (!has_prefilling) return false;
        if (!has_decoding) return true;
        if (decode_steps_since_prefill < decode_steps_per_prefill) return false;
        if (adaptive_budget_enabled && prefill_debt_ms > 0.0 &&
            decode_steps_since_prefill < std::max(decode_steps_per_prefill, max_adaptive_defer_steps)) {
            return false;
        }
        return true;
    }
    // A prefill chunk was run (or attempted) in this iteration. Only a chunk taken while slots were decoding
    // starts a new hold-back window: with nobody answering there is nothing to give priority to, so the next
    // iteration may prefill again (this keeps N = 1 identical to the historical one-chunk-per-iteration loop).
    void on_prefill(bool had_decoding) {
        decode_steps_since_prefill = had_decoding ? 0 : (1LL << 40);
        if (!had_decoding) prefill_debt_ms = 0.0;
    }
    // A batched decode step ran.
    void on_decode() {
        ++decode_steps_since_prefill;
        if (prefill_debt_ms > 0.0) {
            const double paydown = std::max(8.0, decode_step_ema_ms > 0.0 ? decode_step_ema_ms : 8.0);
            prefill_debt_ms = std::max(0.0, prefill_debt_ms - paydown);
        }
    }
};

} // namespace xe2
