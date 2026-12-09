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
namespace xe2 {

struct Qwen4InterleavePolicy {
    int decode_steps_per_prefill = 1;
    long long decode_steps_since_prefill = 1LL << 40;  // "long ago": the first prefill chunk is never held back

    // Before the prefill phase of an iteration: run a prefill chunk now?
    bool prefill_now(bool has_prefilling, bool has_decoding) const {
        if (!has_prefilling) return false;
        if (!has_decoding) return true;
        return decode_steps_since_prefill >= decode_steps_per_prefill;
    }
    // A prefill chunk was run (or attempted) in this iteration. Only a chunk taken while slots were decoding
    // starts a new hold-back window: with nobody answering there is nothing to give priority to, so the next
    // iteration may prefill again (this keeps N = 1 identical to the historical one-chunk-per-iteration loop).
    void on_prefill(bool had_decoding) { decode_steps_since_prefill = had_decoding ? 0 : (1LL << 40); }
    // A batched decode step ran.
    void on_decode() { ++decode_steps_since_prefill; }
};

} // namespace xe2
