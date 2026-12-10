// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Opt-in hard token budget for model reasoning blocks (RFC #24: --thinking-token-budget).
//
// Zero-overhead when disabled (budget < 0 or no single-token close tag).
// When active and the model has emitted `budget` tokens inside a reasoning block without closing it
// naturally, forces the model-family closing token (e.g. `</think>`, `<channel|>`, `<|content_text|>`)
// at most once and transitions to Closed so visible answer / tool-call / JSON generation continues.
// Speculative paths (MTP & DFlash-2) call apply_verify() before commit_verify() to guarantee
// token-for-token and KV-state parity (ndiff = 0) with serial decoding.

#include "json_mini.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace xe2 {

class ThinkingBudget {
public:
    enum class Phase { Disabled, BeforeThink, InThink, Closed };

    ThinkingBudget() = default;

    // tool_call_id (optional, tool requests): a tool-call start token inside the block ends it too, so
    // the budget never forces close_id_ into the middle of a tool call.
    ThinkingBudget(int budget_tokens, bool starts_in_thinking, int open_id, int close_id, int tool_call_id = -1)
        : budget_(budget_tokens), open_id_(open_id), close_id_(close_id), tool_call_id_(tool_call_id) {
        if (budget_ < 0 || close_id_ < 0) {
            phase_ = Phase::Disabled;
        } else if (starts_in_thinking) {
            phase_ = Phase::InThink;
        } else if (open_id_ >= 0) {
            phase_ = Phase::BeforeThink;
        } else {
            phase_ = Phase::Disabled;
        }
    }

    bool enabled() const { return phase_ != Phase::Disabled; }
    Phase phase() const { return phase_; }
    int budget() const { return budget_; }
    int thinking_tokens() const { return thinking_tokens_; }
    bool forced() const { return forced_; }

    bool must_force_close() const {
        return phase_ == Phase::InThink && thinking_tokens_ >= budget_;
    }

    int forced_close_token() const { return close_id_; }

    void on_token(int tok) {
        if (phase_ == Phase::Disabled || phase_ == Phase::Closed) return;
        if (phase_ == Phase::BeforeThink) {
            if (tok == open_id_) {
                phase_ = Phase::InThink;
                thinking_tokens_ = 0;
            }
            return;
        }
        // Phase::InThink
        if (tok == close_id_ || (tool_call_id_ >= 0 && tok == tool_call_id_)) {
            phase_ = Phase::Closed;
        } else {
            ++thinking_tokens_;
        }
    }

    // Serial / prefill first-token step: forces close_id_ if the budget is already reached.
    int apply_step(int tok) {
        if (phase_ == Phase::Disabled) return tok;
        if (must_force_close()) {
            tok = close_id_;
            forced_ = true;
        }
        on_token(tok);
        return tok;
    }

    // Speculative verify step (MTP & DFlash-2): call BEFORE commit_verify(v_toks, pos, 1 + n_acc).
    // Truncates n_acc at the exact draft index where the budget fires and replaces bonus with close_id_,
    // matching serial decode token-for-token and KV-for-KV.
    void apply_verify(const int* draft_toks, int& n_acc, int& bonus) {
        if (phase_ == Phase::Disabled) return;
        for (int d = 0; d < n_acc; ++d) {
            if (must_force_close()) {
                n_acc = d;
                bonus = close_id_;
                forced_ = true;
                on_token(bonus);
                return;
            }
            on_token(draft_toks[d]);
        }
        if (must_force_close()) {
            bonus = close_id_;
            forced_ = true;
        }
        on_token(bonus);
    }

private:
    Phase phase_ = Phase::Disabled;
    int budget_ = -1;
    int open_id_ = -1;
    int close_id_ = -1;
    int tool_call_id_ = -1;
    int thinking_tokens_ = 0;
    bool forced_ = false;
};

// Parses thinking_token_budget (or aliases reasoning_budget / reasoning.budget_tokens / reasoning.max_tokens)
// from an OpenAI-shaped request body. Rejects non-integers or values < -1 with a field-specific error.
inline bool parse_thinking_token_budget(const JsonVal& body, int default_budget,
                                        int& out_budget, std::string& err) {
    out_budget = default_budget;
    const JsonVal* ctk = (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").type == JsonVal::Object)
                             ? &body.at("chat_template_kwargs") : nullptr;
    const JsonVal* r = (body.has("reasoning") && body.at("reasoning").type == JsonVal::Object)
                           ? &body.at("reasoning") : nullptr;

    const JsonVal* val = nullptr;
    const char* field = nullptr;
    if (body.has("thinking_token_budget") && body.at("thinking_token_budget").type != JsonVal::Null) {
        val = &body.at("thinking_token_budget"); field = "thinking_token_budget";
    } else if (body.has("reasoning_budget") && body.at("reasoning_budget").type != JsonVal::Null) {
        val = &body.at("reasoning_budget"); field = "reasoning_budget";
    } else if (r && r->has("budget_tokens") && r->at("budget_tokens").type != JsonVal::Null) {
        val = &r->at("budget_tokens"); field = "reasoning.budget_tokens";
    } else if (r && r->has("max_tokens") && r->at("max_tokens").type != JsonVal::Null) {
        val = &r->at("max_tokens"); field = "reasoning.max_tokens";
    } else if (ctk && ctk->has("thinking_token_budget") && ctk->at("thinking_token_budget").type != JsonVal::Null) {
        val = &ctk->at("thinking_token_budget"); field = "chat_template_kwargs.thinking_token_budget";
    } else if (ctk && ctk->has("reasoning_budget") && ctk->at("reasoning_budget").type != JsonVal::Null) {
        val = &ctk->at("reasoning_budget"); field = "chat_template_kwargs.reasoning_budget";
    }

    if (!val) return true;
    if (val->type != JsonVal::Number || !std::isfinite(val->num) || std::floor(val->num) != val->num) {
        err = std::string(field) + " must be an integer >= -1";
        return false;
    }
    const int64_t iv = static_cast<int64_t>(val->num);
    if (iv < -1 || iv > std::numeric_limits<int>::max()) {
        err = std::string(field) + " must be an integer >= -1";
        return false;
    }
    out_budget = static_cast<int>(iv);
    return true;
}

} // namespace xe2
