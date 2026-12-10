// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Speculative decoding under response_format grammar constraints.
//
// A drafter only proposes. Verify row i is masked with the grammar state advanced by the i tokens before it, and
// the target token is selected by the same call serial decode makes (sample_structured_target). The draft is
// accepted only when it equals that token, so a grammar-invalid draft cannot be accepted. Sampled requests are
// the Leviathan/Chen rule for a point-mass draft (accept with probability p_target(draft)), with one RNG draw per
// emitted token as in serial decode. Same logits and seed therefore give the same token stream.

#include "env_flag.hpp"
#include "sampler.hpp"
#include "structured_output.hpp"
#include "thinking_budget.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// Strict 0/1 parser for XE_STRUCTURED_SPEC (unset, "" or "0" -> false; "1" -> true; anything else fails closed).
inline bool parse_structured_spec_flag(const char* value) {
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") == 0) return true;
    throw std::invalid_argument("XE_STRUCTURED_SPEC must be 0 or 1 (got '" + std::string(value) + "')");
}

// Structured speculative decode & Agentic Turbo jump-forward are opt-in via XE_STRUCTURED_SPEC=1.
// XE_NO_STRUCTURED_SPEC=1 always forces serial decode for structured requests.
inline bool structured_spec_env_enabled() {
    const bool on = parse_structured_spec_flag(std::getenv("XE_STRUCTURED_SPEC"));
    return on && !env_flag_on("XE_NO_STRUCTURED_SPEC");
}

inline bool structured_spec_allowed(const StructuredOutput* structured) {
    return structured == nullptr || structured_spec_env_enabled();
}

inline bool agentic_turbo_enabled(const StructuredOutput* structured) {
    return structured != nullptr && structured_spec_env_enabled();
}

// Neural drafters of a structured request run greedy: a sampled draft would consume the request's RNG.
inline SamplingParams structured_draft_sampling(SamplingParams sp, const StructuredOutput* structured) {
    if (structured) sp.temperature = 0.0f;
    return sp;
}

// The step emits drafts[0 .. accepted) followed by bonus.
struct StructuredVerdict {
    int accepted = 0;
    int bonus = 0;
};

// rows: (k + 1) x vocab target logits, row i predicting the token after drafts[0 .. i). Masked in place.
// k == 0 is one serial structured step. The grammar state, sampler and budget advance by exactly the emitted
// tokens, so the caller must not call ThinkingBudget::apply_verify for this step. EOS and a forced reasoning
// close always end the span as the bonus.
inline StructuredVerdict verify_structured_draft_tokens(Sampler& sampler, float* rows, int vocab, const int* drafts,
                                                        int k, const SamplingParams& sp, StructuredOutput& structured,
                                                        const std::set<int>& eos, ThinkingBudget* budget = nullptr) {
    for (int i = 0;; ++i) {
        if (budget && budget->must_force_close()) {
            const int close = budget->apply_step(-1);
            structured.accept(close);
            return {i, close};
        }
        const int token = sample_structured_target(sampler, rows + (size_t)i * (size_t)vocab, vocab, sp,
                                                   &structured, eos);
        if (budget) budget->on_token(token);
        if (i == k || token != drafts[i] || eos.contains(token)) return {i, token};
    }
}

// Agentic Turbo jump-forward: takes the next tokens serial structured decode would emit with probability 1
// (exactly one grammar-legal token, not EOS), derived from the committed grammar state only, never from a draft.
// The grammar, the sampler (RNG draws, penalty counts) and the budget advance exactly as serial decode advances
// them over those rows, so the next sampled token equals the serial one for the same seed. Empty when
// jump-forward is off: logprobs requested (forced rows still need target logits), or reasoning open.
inline std::vector<int> take_forced_run(Sampler& sampler, const SamplingParams& sp, StructuredOutput& structured,
                                        const std::set<int>& eos, int max_run, ThinkingBudget* budget = nullptr) {
    if (!structured.can_jump_forward(sp.reports_logprobs()) ||
        (budget && budget->phase() == ThinkingBudget::Phase::InThink)) return {};
    std::vector<int> run = structured.probe_forced_run(max_run, eos);
    structured.commit_forced_run(run, eos);
    sampler.advance_forced_draws(run, sp);
    if (budget) for (const int token : run) budget->on_token(token);
    return run;
}

// Maximum exact M-invariant verify/forward batch size for Agentic Turbo forced-run feeding.
inline constexpr int kAgenticTurboMaxBatch = 8;

// Result of one Agentic Turbo forced-run decode step (up to kAgenticTurboMaxBatch = 8 rows).
struct ForcedRunStep {
    // Tokens fed into the target model at [pos .. pos + batch_size()): [cur_tok, forced[0], ...].
    std::vector<int> input_tokens;
    // Positions matching input_tokens.
    std::vector<int> input_positions;
    // Emitted tokens in order: forced[0..forced_count-1], plus sampled bonus when has_bonus is true.
    // Always emitted_tokens.size() == input_tokens.size() when active().
    std::vector<int> emitted_tokens;
    int forced_count = 0;
    bool has_bonus = false;

    bool active() const { return !input_tokens.empty(); }
    int batch_size() const { return (int)input_tokens.size(); }
    int next_token() const { return emitted_tokens.back(); }
};

// Agentic Turbo loop controller: when XE_STRUCTURED_SPEC=1 and the committed grammar state forces k >= 1
// tokens (p = 1.0, not EOS, outside reasoning, no logprobs), batch-feeds up to max_batch <= 8 tokens through
// forward_fn(toks, positions, M, out_last_logits). When the forced run ends strictly before min(max_batch,
// remaining, max_seq - pos), the same M = k + 1 <= 8 forward pass also fetches row (M - 1) logits to sample
// the first non-forced bonus token in one GPU call. Preserves exact parity (greedy & sampled RNG) with serial.
template <class ForwardFn>
inline ForcedRunStep step_forced_run(int cur_tok, int pos, int remaining, int max_seq,
                                     Sampler& sampler, const SamplingParams& sp,
                                     StructuredOutput* structured, const std::set<int>& eos,
                                     ThinkingBudget* budget, float* last_logits_buf, int vocab_size,
                                     ForwardFn&& forward_fn, int max_batch = kAgenticTurboMaxBatch) {
    ForcedRunStep step;
    if (!agentic_turbo_enabled(structured)) return step;
    if (remaining <= 0 || pos >= max_seq) return step;
    if (budget && budget->must_force_close()) return step;
    const int batch_cap = std::clamp(max_batch, 1, kAgenticTurboMaxBatch);
    const int seq_space = max_seq - pos;
    const int max_take = std::min({batch_cap, remaining, seq_space});
    if (max_take <= 0) return step;

    std::vector<int> forced = take_forced_run(sampler, sp, *structured, eos, max_take, budget);
    const int k = (int)forced.size();
    if (k == 0) return step;

    // If probe_forced_run stopped before max_take, we have room in the same M = k + 1 <= batch_cap forward pass
    // (and within remaining & max_seq) to also sample the first non-forced bonus token from row (M - 1).
    const bool want_bonus = (k < max_take);
    const int M = want_bonus ? (k + 1) : k;
    step.input_tokens.resize((size_t)M);
    step.input_positions.resize((size_t)M);
    step.input_tokens[0] = cur_tok;
    step.input_positions[0] = pos;
    for (int i = 1; i < M; ++i) {
        step.input_tokens[(size_t)i] = forced[(size_t)(i - 1)];
        step.input_positions[(size_t)i] = pos + i;
    }

    forward_fn(step.input_tokens.data(), step.input_positions.data(), M,
               want_bonus ? last_logits_buf : nullptr);

    step.forced_count = k;
    step.emitted_tokens = std::move(forced);
    if (want_bonus) {
        const int bonus = verify_structured_draft_tokens(
            sampler, last_logits_buf, vocab_size, nullptr, 0, sp, *structured, eos, budget).bonus;
        step.emitted_tokens.push_back(bonus);
        step.has_bonus = true;
    }
    return step;
}

} // namespace xe2
