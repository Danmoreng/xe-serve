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

#include <cstddef>
#include <set>

namespace xe2 {

// Structured speculative decode is opt-in via XE_STRUCTURED_SPEC=1 until live GPU A/B is completed.
// XE_NO_STRUCTURED_SPEC=1 always forces serial decode for structured requests.
inline bool structured_spec_allowed(const StructuredOutput* structured) {
    return structured == nullptr || (env_flag_on("XE_STRUCTURED_SPEC") && !env_flag_on("XE_NO_STRUCTURED_SPEC"));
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

} // namespace xe2
