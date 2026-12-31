// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Opt-in hard token budget for model reasoning blocks (RFC #24: --thinking-token-budget).
//
// Zero-overhead when disabled (budget < 0 or no single-token close tag).
// When active and the model has emitted `budget` tokens inside a reasoning block without closing it
// naturally, forces the model-family closing token (e.g. `</think>`, `<channel|>`, `<|content_text|>`)
// and transitions to Closed so visible answer / tool-call / JSON generation continues. That happens once,
// except on families whose model may open a new block later (ReasoningBlock::reopens): there every block
// counts toward one budget, and a block opened after the budget is spent is closed right after its open tag.
// Speculative paths (MTP & DFlash-2) call apply_verify() before commit_verify() to guarantee
// token-for-token and KV-state parity (ndiff = 0) with serial decoding.

#include "json_mini.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace xe2 {

// Default wrap-up cue injected right before the closing reasoning tag when a positive thinking budget is hit.
// Pass --thinking-budget-message "" (or "none") / JSON "thinking_budget_message": "" to force-close immediately.
inline constexpr const char* kDefaultThinkingBudgetMessage =
    "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";

inline std::string normalize_thinking_budget_message(const std::string& raw) {
    std::string lower;
    lower.reserve(raw.size());
    for (unsigned char c : raw) lower.push_back(static_cast<char>(std::tolower(c)));
    if (lower == "none" || lower == "off") return "";
    if (lower == "default") return kDefaultThinkingBudgetMessage;
    return raw;
}

// The control tokens that delimit one model family's reasoning block (Tokenizer::reasoning_block).
struct ReasoningBlock {
    int open_id = -1;     // first token of the open tag; -1 = the tag is not led by a control token
    int open_tail = 0;    // tokens of the open tag after open_id ("thought\n" on Gemma-4): never replaced, never counted
    int close_id = -1;    // the single-token close tag; -1 = none, so no budget can close the block
    bool reopens = false; // a later open starts a new reasoning block (Gemma-4): the budget covers all blocks together
};

class ThinkingBudget {
public:
    enum class Phase { Disabled, BeforeThink, InThink, Closed };

    ThinkingBudget() = default;

    // tool_call_id (optional, tool requests): a tool-call start token inside the block ends it too, so
    // the budget never forces close_id_ into the middle of a tool call.
    // close_prefix_tokens (optional): tokenized wrap-up message emitted before close_id_ when budget_ > 0 is hit.
    ThinkingBudget(int budget_tokens, bool starts_in_thinking, int open_id, int close_id, int tool_call_id = -1,
                   std::vector<int> close_prefix_tokens = {})
        : ThinkingBudget(budget_tokens, starts_in_thinking, ReasoningBlock{open_id, 0, close_id, false}, tool_call_id,
                         std::move(close_prefix_tokens)) {}

    ThinkingBudget(int budget_tokens, bool starts_in_thinking, const ReasoningBlock& block, int tool_call_id = -1,
                   std::vector<int> close_prefix_tokens = {})
        : budget_(budget_tokens), open_id_(block.open_id), close_id_(block.close_id), tool_call_id_(tool_call_id),
          open_tail_(block.open_tail), reopens_(block.reopens) {
        if (budget_ < 0 || close_id_ < 0) {
            phase_ = Phase::Disabled;
        } else if (starts_in_thinking) {
            phase_ = Phase::InThink;
        } else if (open_id_ >= 0) {
            phase_ = Phase::BeforeThink;
        } else {
            phase_ = Phase::Disabled;
        }
        if (phase_ != Phase::Disabled) {
            if (budget_ > 0) {
                force_seq_.reserve(close_prefix_tokens.size() + 1);
                for (int tid : close_prefix_tokens) {
                    if (tid >= 0 && tid != close_id_ && tid != open_id_ &&
                        (tool_call_id_ < 0 || tid != tool_call_id_)) {
                        force_seq_.push_back(tid);
                    }
                }
            }
            force_seq_.push_back(close_id_);
        }
    }

    bool enabled() const { return phase_ != Phase::Disabled; }
    Phase phase() const { return phase_; }
    int budget() const { return budget_; }
    int thinking_tokens() const { return thinking_tokens_; }
    bool forced() const { return forced_; }
    bool has_close_prefix() const { return force_seq_.size() > 1; }
    size_t force_seq_len() const { return force_seq_.size(); }

    // No later token can change what the budget does, so drafted tokens may pass without it.
    bool settled() const { return phase_ == Phase::Disabled || (phase_ == Phase::Closed && !reopens_); }

    bool must_force_close() const {
        return phase_ == Phase::InThink && tail_left_ == 0 && (thinking_tokens_ >= budget_ || force_idx_ > 0);
    }

    // Early-close an active reasoning block when an external SpiralMonitor trips.
    // Preserves the configured wrap-up cue and close_id_ sequence.
    void trigger_spiral() noexcept {
        if (phase_ == Phase::InThink && budget_ > 0 && thinking_tokens_ < budget_) {
            thinking_tokens_ = budget_;
        }
    }

    int forced_close_token() const { return close_id_; }

    int next_forced_token() const {
        if (force_seq_.empty()) return close_id_;
        if (injected_once_ && force_idx_ == 0) return close_id_;
        return force_idx_ < force_seq_.size() ? force_seq_[force_idx_] : close_id_;
    }

    void on_token(int tok) {
        if (phase_ == Phase::Disabled) return;
        if (phase_ == Phase::Closed && !reopens_) return;
        if (phase_ != Phase::InThink) {
            if (tok == open_id_) {
                // A reopened block keeps the count of the blocks before it.
                if (phase_ == Phase::BeforeThink) thinking_tokens_ = 0;
                phase_ = Phase::InThink;
                tail_left_ = open_tail_;
                force_idx_ = 0;
            }
            return;
        }
        // Phase::InThink
        if (tok == close_id_ || (tool_call_id_ >= 0 && tok == tool_call_id_)) {
            phase_ = Phase::Closed;
            tail_left_ = 0;
            force_idx_ = 0;
        } else if (tail_left_ > 0) {
            --tail_left_;
        } else {
            ++thinking_tokens_;
        }
    }

    // How many verify rows in [0 .. k] may be sampled from target logits before a forced token occupies a row.
    // Probing does not mutate state, so callers can stop sampling before forced rows and keep penalty/RNG history exact.
    int sampleable_rows(const int* draft_toks, int k) const {
        if (phase_ == Phase::Disabled) return k + 1;
        ThinkingBudget probe = *this;
        for (int d = 0; d < k; ++d) {
            if (probe.must_force_close()) return d;
            probe.on_token(draft_toks[d]);
        }
        return probe.must_force_close() ? k : (k + 1);
    }

    // One serial decode step: once the budget is spent, emits the next forced token (wrap-up message then close_id_)
    // without calling pick() (forced = true); otherwise pick() selects the token and the budget counts it.
    template <class PickFn>
    int step(PickFn&& pick, bool& forced) {
        forced = must_force_close();
        if (forced) return consume_forced();
        const int tok = pick();
        on_token(tok);
        return tok;
    }

    // Serial / prefill first-token step: forces next wrap-up/close token if the budget is already reached.
    int apply_step(int tok) {
        if (phase_ == Phase::Disabled) return tok;
        if (must_force_close()) return consume_forced();
        on_token(tok);
        return tok;
    }

    // Speculative verify step (MTP & DFlash-2): call BEFORE commit_verify(v_toks, pos, 1 + n_acc).
    // Truncates n_acc at the exact draft index where the budget fires and replaces bonus with the next forced token,
    // matching serial decode token-for-token and KV-for-KV.
    void apply_verify(const int* draft_toks, int& n_acc, int& bonus) {
        if (phase_ == Phase::Disabled) return;
        for (int d = 0; d < n_acc; ++d) {
            if (must_force_close()) {
                n_acc = d;
                bonus = consume_forced();
                return;
            }
            on_token(draft_toks[d]);
        }
        if (must_force_close()) {
            bonus = consume_forced();
            return;
        }
        on_token(bonus);
    }

private:
    int consume_forced() {
        forced_ = true;
        // Reopened blocks after the wrap-up message already fired close immediately with close_id_.
        if (force_seq_.empty() || (injected_once_ && force_idx_ == 0)) {
            phase_ = Phase::Closed;
            tail_left_ = 0;
            force_idx_ = 0;
            return close_id_;
        }
        const int tok = force_seq_[force_idx_++];
        if (force_idx_ >= force_seq_.size()) {
            phase_ = Phase::Closed;
            tail_left_ = 0;
            force_idx_ = 0;
            injected_once_ = true;
        }
        return tok;
    }

    Phase phase_ = Phase::Disabled;
    int budget_ = -1;
    int open_id_ = -1;
    int close_id_ = -1;
    int tool_call_id_ = -1;
    int open_tail_ = 0;
    bool reopens_ = false;
    int tail_left_ = 0;
    int thinking_tokens_ = 0;
    bool forced_ = false;
    std::vector<int> force_seq_;
    size_t force_idx_ = 0;
    bool injected_once_ = false;
};

// The serve-path half of the rule for whether a request's budget can be honoured (request_thinking_budget in
// src/http_server.hpp runs it after refusing every budget >= 0, 0 included, on a prompt that stops inside the open
// tag). false sets err, which the server sends as HTTP 400 before any response header. Here -1 asks for nothing and 0
// turns thinking off in the prompt, so both pass. A positive budget needs a serve path that applies budgets
// (HttpServerConfig::thinking_budget_enforced) and a reasoning block the engine can close with one token (`budget` is
// enabled); otherwise it would be ignored.
inline bool thinking_budget_supported(const ThinkingBudget& budget, bool path_enforces, const std::string& family,
                                      std::string& err) {
    if (budget.budget() <= 0 || (path_enforces && budget.enabled())) return true;
    err = path_enforces
        ? "thinking budget " + std::to_string(budget.budget()) + " cannot be enforced: model family '" + family +
              "' has no reasoning block this server can close; omit the budget, or send 0 or -1"
        : "thinking budget " + std::to_string(budget.budget()) + " is not supported by the '" + family +
              "' serve path; omit the budget, or send 0 or -1";
    return false;
}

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
    if (val->type != JsonVal::Number || !val->is_integral_number()) {
        err = std::string(field) + " must be an integer >= -1";
        return false;
    }
    const int64_t iv = val->i64;
    if (iv < -1 || iv > std::numeric_limits<int>::max()) {
        err = std::string(field) + " must be an integer >= -1";
        return false;
    }
    out_budget = static_cast<int>(iv);
    return true;
}

// Parses optional thinking_budget_message (or reasoning.budget_message / chat_template_kwargs.thinking_budget_message).
// Empty string, "none", or "off" disables message injection (raw single-token force close); null inherits default_msg.
inline bool parse_thinking_budget_message(const JsonVal& body, const std::string& default_msg,
                                          std::string& out_msg, std::string& err) {
    out_msg = normalize_thinking_budget_message(default_msg);
    const JsonVal* ctk = (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").type == JsonVal::Object)
                             ? &body.at("chat_template_kwargs") : nullptr;
    const JsonVal* r = (body.has("reasoning") && body.at("reasoning").type == JsonVal::Object)
                           ? &body.at("reasoning") : nullptr;

    const JsonVal* val = nullptr;
    const char* field = nullptr;
    if (body.has("thinking_budget_message") && body.at("thinking_budget_message").type != JsonVal::Null) {
        val = &body.at("thinking_budget_message"); field = "thinking_budget_message";
    } else if (r && r->has("budget_message") && r->at("budget_message").type != JsonVal::Null) {
        val = &r->at("budget_message"); field = "reasoning.budget_message";
    } else if (ctk && ctk->has("thinking_budget_message") && ctk->at("thinking_budget_message").type != JsonVal::Null) {
        val = &ctk->at("thinking_budget_message"); field = "chat_template_kwargs.thinking_budget_message";
    }

    if (!val) return true;
    if (val->type != JsonVal::String) {
        err = std::string(field) + " must be a string";
        return false;
    }
    out_msg = normalize_thinking_budget_message(val->str);
    return true;
}

// Zero-allocation monitor that detects repetitive reasoning spirals inside <think>
// blocks while ignoring ordinary English prose and pivot words ("wait", "actually",
// "however", "hmm", "alternatively", etc.).
//
// Only code-like anchor entities are tracked across fixed-size character windows:
//   - file paths (containing '/' or '\\' with alnum sides, or known source/config extensions)
//   - qualified symbols ('::', '->', or identifier '.' identifier with non-trivial segments)
//   - underscore identifiers (snake_case, SCREAMING_SNAKE, __dunder__)
//   - camelCase / PascalCase identifiers (internal lowercase->uppercase transition)
//   - numeric/hex/version constants (0x..., >=3 digits, or dotted version numbers)
//
// When `stall_windows` consecutive windows each contain at least `min_entities_per_window`
// distinct code-like entities, at most `max_new_entities` novel entities, and at least
// `min_repeat_ratio` already-seen entities, the monitor trips so the caller can close
// reasoning early via ThinkingBudget::trigger_spiral().
class SpiralMonitor {
public:
    struct Config {
        size_t window_chars = 256;          // chars per evaluation window
        int stall_windows = 3;              // consecutive stalled windows before tripping
        size_t min_entities_per_window = 2; // minimum distinct entities needed to judge a window
        size_t max_new_entities = 0;        // novel entities allowed in a stalled window
        double min_repeat_ratio = 0.75;     // minimum fraction of already-seen entities
        bool track_numeric_constants = true;
    };

    struct Stats {
        uint64_t total_chars = 0;
        uint64_t windows_evaluated = 0;
        uint64_t entities_seen = 0;
        uint64_t novel_entities = 0;
        int stall_streak = 0;
        bool tripped = false;
    };

    static constexpr size_t kSeenSlots = 256;   // per generation (cur + prev = 512 total slots)
    static constexpr size_t kSeenRotate = 192;  // rotate at 75% load factor
    static constexpr size_t kWindowSlots = 128; // up to ~96 distinct entities per window
    static constexpr size_t kMaxTokenLen = 128;

    static_assert((kSeenSlots & (kSeenSlots - 1)) == 0, "kSeenSlots must be power of 2");
    static_assert((kWindowSlots & (kWindowSlots - 1)) == 0, "kWindowSlots must be power of 2");

    SpiralMonitor() noexcept : SpiralMonitor(Config{}) {}

    explicit SpiralMonitor(Config cfg) noexcept : cfg_(cfg) {
        if (cfg_.window_chars < 16) cfg_.window_chars = 16;
        if (cfg_.stall_windows < 1) cfg_.stall_windows = 1;
        if (cfg_.min_entities_per_window < 1) cfg_.min_entities_per_window = 1;
        if (!(cfg_.min_repeat_ratio >= 0.0)) cfg_.min_repeat_ratio = 0.0;
        if (cfg_.min_repeat_ratio > 1.0) cfg_.min_repeat_ratio = 1.0;
    }

    void reset() noexcept {
        seen_cur_.fill(0);
        seen_prev_.fill(0);
        win_seen_.fill(0);
        seen_cur_count_ = 0;
        win_count_ = 0;
        win_new_count_ = 0;
        win_chars_ = 0;
        tok_len_ = 0;
        tok_overflow_ = false;
        stats_ = {};
    }

    // Feed streamed <think> text (chunk-boundary invariant). Returns true once tripped.
    bool observe_text(std::string_view text) noexcept {
        if (stats_.tripped) return true;
        for (char raw : text) {
            const unsigned char c = static_cast<unsigned char>(raw);
            ++stats_.total_chars;
            ++win_chars_;
            if (is_scan_char(c)) {
                if (!tok_overflow_) {
                    if (tok_len_ < kMaxTokenLen) {
                        tok_buf_[tok_len_++] = static_cast<char>(c);
                    } else {
                        tok_overflow_ = true;
                        tok_len_ = 0;
                    }
                }
            } else {
                flush_token();
            }
            if (win_chars_ >= cfg_.window_chars) {
                if (evaluate_window()) return true;
            }
        }
        return stats_.tripped;
    }

    // Flush any trailing partial token and evaluate the current window immediately.
    bool finish_window() noexcept {
        if (stats_.tripped) return true;
        flush_token();
        if (win_chars_ > 0 || win_count_ > 0) {
            return evaluate_window();
        }
        return false;
    }

    bool tripped() const noexcept { return stats_.tripped; }
    int stall_streak() const noexcept { return stats_.stall_streak; }
    Stats stats() const noexcept { return stats_; }

    // True if `raw` represents a code-like entity (path, qualified symbol, underscore
    // identifier, camelCase/PascalCase identifier, or numeric/hex/version constant).
    static bool is_code_entity(std::string_view raw, bool track_numeric_constants = true) noexcept {
        const std::string_view s = trim_edges(raw);
        if (s.size() < 3 || s.size() > kMaxTokenLen) return false;

        bool has_alpha = false;
        bool has_digit = false;
        bool has_lower = false;
        bool has_upper = false;
        bool has_underscore = false;
        bool has_camel_transition = false;
        bool has_prev_lower = false;
        size_t digit_count = 0;

        for (unsigned char c : s) {
            if (is_ascii_lower(c)) {
                has_alpha = true;
                has_lower = true;
                has_prev_lower = true;
            } else if (is_ascii_upper(c)) {
                has_alpha = true;
                has_upper = true;
                if (has_prev_lower) has_camel_transition = true;
                has_prev_lower = false;
            } else if (is_ascii_digit(c)) {
                has_digit = true;
                ++digit_count;
                has_prev_lower = false;
            } else if (c == '_') {
                has_underscore = true;
                has_prev_lower = false;
            } else {
                has_prev_lower = false;
            }
        }

        // 1. Underscore identifier (snake_case, SCREAMING_SNAKE, __dunder__).
        if (has_underscore && (has_alpha || has_digit)) return true;

        // 2. camelCase / PascalCase (requires lowercase followed by uppercase; ignores "Wait", "However").
        if (has_camel_transition && has_lower && has_upper) return true;

        // 3. File path: '/' or '\' with alnum on both sides.
        for (size_t i = 1; i + 1 < s.size(); ++i) {
            if ((s[i] == '/' || s[i] == '\\') &&
                is_ascii_alnum(static_cast<unsigned char>(s[i - 1])) &&
                is_ascii_alnum(static_cast<unsigned char>(s[i + 1]))) {
                return true;
            }
        }

        // 4. Scoped / pointer-member symbol: '::' or '->' with alnum on both sides.
        for (size_t i = 1; i + 2 < s.size(); ++i) {
            const bool scoped = (s[i] == ':' && s[i + 1] == ':');
            const bool arrow = (s[i] == '-' && s[i + 1] == '>');
            if ((scoped || arrow) &&
                is_ascii_alnum(static_cast<unsigned char>(s[i - 1])) &&
                is_ascii_alnum(static_cast<unsigned char>(s[i + 2]))) {
                return true;
            }
        }

        // 5. Dotted identifier or filename (rejects short abbreviations like "e.g" / "i.e").
        if (s.find('.') != std::string_view::npos) {
            size_t dot_parts = 0;
            size_t max_part_len = 0;
            size_t cur = 0;
            bool all_valid = true;
            while (cur <= s.size()) {
                const size_t dot = s.find('.', cur);
                const size_t len = (dot == std::string_view::npos ? s.size() : dot) - cur;
                if (len == 0) { all_valid = false; break; }
                max_part_len = std::max(max_part_len, len);
                ++dot_parts;
                if (dot == std::string_view::npos) break;
                cur = dot + 1;
            }
            if (all_valid && dot_parts >= 2) {
                if (has_alpha && !has_digit && max_part_len >= 2) return true;
                if (track_numeric_constants && has_digit && s.size() >= 4) return true;
                if (has_known_extension(s)) return true;
            }
        }

        // 6. Numeric / hex constants (opt-in; skips ordinals like "1st"/"2nd"/"3rd" and short unit strings).
        if (track_numeric_constants && has_digit) {
            if (s.size() >= 3 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
                bool all_hex = true;
                for (size_t i = 2; i < s.size(); ++i) {
                    if (!is_ascii_hex(static_cast<unsigned char>(s[i]))) { all_hex = false; break; }
                }
                if (all_hex) return true;
            }
            if (digit_count >= 3 && !has_alpha) return true;
            if (digit_count >= 2 && has_alpha && !is_ordinal_or_unit(s)) return true;
        }

        return false;
    }

private:
    static bool is_ascii_lower(unsigned char c) noexcept { return c >= 'a' && c <= 'z'; }
    static bool is_ascii_upper(unsigned char c) noexcept { return c >= 'A' && c <= 'Z'; }
    static bool is_ascii_digit(unsigned char c) noexcept { return c >= '0' && c <= '9'; }
    static bool is_ascii_alpha(unsigned char c) noexcept { return is_ascii_lower(c) || is_ascii_upper(c); }
    static bool is_ascii_alnum(unsigned char c) noexcept { return is_ascii_alpha(c) || is_ascii_digit(c); }
    static bool is_ascii_hex(unsigned char c) noexcept {
        return is_ascii_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }
    static bool is_scan_char(unsigned char c) noexcept {
        return is_ascii_alnum(c) || c == '_' || c == '.' || c == '/' || c == '\\' ||
               c == ':' || c == '-' || c == '>';
    }

    static std::string_view trim_edges(std::string_view s) noexcept {
        while (!s.empty()) {
            const unsigned char c = static_cast<unsigned char>(s.front());
            if (is_ascii_alnum(c) || c == '_') break;
            s.remove_prefix(1);
        }
        while (!s.empty()) {
            const unsigned char c = static_cast<unsigned char>(s.back());
            if (is_ascii_alnum(c) || c == '_') break;
            s.remove_suffix(1);
        }
        return s;
    }

    static bool is_ordinal_or_unit(std::string_view s) noexcept {
        size_t i = 0;
        while (i < s.size() && is_ascii_digit(static_cast<unsigned char>(s[i]))) ++i;
        if (i == 0 || i == s.size()) return false;
        const std::string_view suf = s.substr(i);
        return suf == "st" || suf == "nd" || suf == "rd" || suf == "th" ||
               suf == "ms" || suf == "us" || suf == "ns" || suf == "px" ||
               suf == "kb" || suf == "mb" || suf == "gb" || suf == "KB" ||
               suf == "MB" || suf == "GB";
    }

    static bool has_known_extension(std::string_view s) noexcept {
        const size_t dot = s.rfind('.');
        if (dot == std::string_view::npos || dot == 0 || dot + 1 >= s.size()) return false;
        const std::string_view ext = s.substr(dot);
        static constexpr std::string_view kExts[] = {
            ".c", ".h", ".cc", ".cpp", ".hpp", ".cl", ".py", ".rs", ".ts", ".js",
            ".go", ".md", ".sh", ".json", ".yaml", ".yml", ".toml", ".bin", ".spv", ".sql"
        };
        for (std::string_view k : kExts) {
            if (ext == k) return true;
        }
        return false;
    }

    static uint64_t hash_entity(std::string_view s) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return h == 0 ? 1ULL : h;
    }

    static bool set_contains(const std::array<uint64_t, kSeenSlots>& tbl, uint64_t h) noexcept {
        size_t idx = static_cast<size_t>(h) & (kSeenSlots - 1);
        for (size_t probe = 0; probe < kSeenSlots; ++probe) {
            const uint64_t v = tbl[idx];
            if (v == 0) return false;
            if (v == h) return true;
            idx = (idx + 1) & (kSeenSlots - 1);
        }
        return false;
    }

    void insert_seen(uint64_t h) noexcept {
        if (seen_cur_count_ >= kSeenRotate) {
            seen_prev_ = seen_cur_;
            seen_cur_.fill(0);
            seen_cur_count_ = 0;
        }
        size_t idx = static_cast<size_t>(h) & (kSeenSlots - 1);
        for (size_t probe = 0; probe < kSeenSlots; ++probe) {
            uint64_t& slot = seen_cur_[idx];
            if (slot == h) return;
            if (slot == 0) {
                slot = h;
                ++seen_cur_count_;
                return;
            }
            idx = (idx + 1) & (kSeenSlots - 1);
        }
    }

    // Returns true if `h` was newly inserted into this window's distinct set.
    bool insert_window(uint64_t h) noexcept {
        size_t idx = static_cast<size_t>(h) & (kWindowSlots - 1);
        for (size_t probe = 0; probe < kWindowSlots; ++probe) {
            uint64_t& slot = win_seen_[idx];
            if (slot == h) return false;
            if (slot == 0) {
                slot = h;
                ++win_count_;
                return true;
            }
            idx = (idx + 1) & (kWindowSlots - 1);
        }
        return false;
    }

    void record_subtoken(std::string_view raw) noexcept {
        const std::string_view ent = trim_edges(raw);
        if (!is_code_entity(ent, cfg_.track_numeric_constants)) return;
        const uint64_t h = hash_entity(ent);
        if (!insert_window(h)) return;
        ++stats_.entities_seen;
        const bool known = set_contains(seen_cur_, h) || set_contains(seen_prev_, h);
        if (!known) {
            ++win_new_count_;
            ++stats_.novel_entities;
        }
        insert_seen(h);
    }

    // Splits candidate buffer on '-' (unless "->") and '>' (unless "->") so
    // hyphenated prose ("re-check") never masquerades as a code identifier.
    void flush_token() noexcept {
        if (tok_overflow_) {
            tok_overflow_ = false;
            tok_len_ = 0;
            return;
        }
        if (tok_len_ == 0) return;
        const std::string_view full(tok_buf_.data(), tok_len_);
        tok_len_ = 0;

        size_t start = 0;
        for (size_t i = 0; i < full.size(); ++i) {
            const bool is_dash = (full[i] == '-') && !(i + 1 < full.size() && full[i + 1] == '>');
            const bool is_gt = (full[i] == '>') && !(i > 0 && full[i - 1] == '-');
            if (is_dash || is_gt) {
                if (i > start) record_subtoken(full.substr(start, i - start));
                start = i + 1;
            }
        }
        if (start < full.size()) record_subtoken(full.substr(start));
    }

    bool evaluate_window() noexcept {
        ++stats_.windows_evaluated;
        if (win_count_ >= cfg_.min_entities_per_window) {
            const size_t repeated = win_count_ - win_new_count_;
            const double repeat_ratio = static_cast<double>(repeated) / static_cast<double>(win_count_);
            if (win_new_count_ <= cfg_.max_new_entities && repeat_ratio >= cfg_.min_repeat_ratio) {
                ++stats_.stall_streak;
                if (stats_.stall_streak >= cfg_.stall_windows) {
                    stats_.tripped = true;
                }
            } else {
                stats_.stall_streak = 0;
            }
        } else {
            // Pure English prose / pivot words carry insufficient code anchors; never abort on them.
            stats_.stall_streak = 0;
        }
        win_seen_.fill(0);
        win_count_ = 0;
        win_new_count_ = 0;
        win_chars_ = 0;
        return stats_.tripped;
    }

    Config cfg_;
    std::array<uint64_t, kSeenSlots> seen_cur_{};
    std::array<uint64_t, kSeenSlots> seen_prev_{};
    std::array<uint64_t, kWindowSlots> win_seen_{};
    std::array<char, kMaxTokenLen> tok_buf_{};
    size_t seen_cur_count_ = 0;
    size_t win_count_ = 0;
    size_t win_new_count_ = 0;
    size_t win_chars_ = 0;
    size_t tok_len_ = 0;
    bool tok_overflow_ = false;
    Stats stats_{};
};

} // namespace xe2
