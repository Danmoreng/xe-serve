// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Opt-in hesitation-spiral dampener & early-close trigger for <think> reasoning blocks.
//
// Zero overhead and bit-exact ndiff == 0 when disabled (all thresholds == 0 and spiral_monitor == false).
// Design (v4.0):
//   - Causal, streaming, zero-allocation word-boundary matcher over decoded token text inside <think>,
//     so detection works identically whether a word is 1 token (Qwen4 "Hmm") or 2 tokens (Muse "H"+"mm").
//     Legacy single ASCII words match case-sensitively against the configured list (default: {"Hmm", "hmm", "Actually"}).
//   - Dynamic single-token ID resolution for soft logit bias: only single-token encodings of the
//     configured hesitation entries are biased (never a subword prefix like "H").
//   - Strictly scoped to ThinkingBudget::Phase::InThink: never counts or biases tokens outside <think>.
//   - Integrates with ThinkingBudget::trigger_spiral() on Qwen4 batched/MTP paths (DFlash fails closed).
// v4.1 (multilingual EN + ES, preset "multilingual"):
//   - Entries may be phrases of 1..4 words. An entry ending in `,` `.` `;` `:` `!` or `?` is an anchored
//     interjection: it counts only when immediately followed by sentence punctuation or a line break, so the
//     verb "espera a que se libere" never matches the interjection "Espera," and "En realidad el coste" never
//     matches "En realidad,".
//   - Anchored, multi-word or accented entries match case-insensitively with Latin-1 accents folded
//     (Déjame == Dejame == DÉJAME). Legacy single ASCII words keep the exact case-sensitive v4.0 semantics,
//     so the English triggers are regression-free inside the multilingual preset.
//   - Whenever such an entry is configured, word segmentation becomes UTF-8 aware (streaming decoder, invariant
//     to token splits): Latin-script letters are word characters and every other non-ASCII codepoint delimits,
//     so "Hmm’s" still counts "Hmm" while "Déjame" stays one word.

#include "json_mini.hpp"
#include "thinking_budget.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xe2 {

// Sentinel thinking budget used when only hesitation early-close or SpiralMonitor is active
// (so ThinkingBudget tracks BeforeThink -> InThink -> Closed and trigger_spiral() fires).
inline constexpr int kHesitationSentinelBudget = 1 << 20;

// Maximum single-token hesitation IDs stored inline for zero-alloc hot-path bias application.
inline constexpr size_t kMaxHesitationBiasIds = 16;
inline constexpr size_t kMaxHesitationWords = 16;       // entries per preset / CSV (v4.0: 8)
inline constexpr size_t kMaxHesitationWordLen = 24;     // bytes per entry, incl. spaces and anchor marker
inline constexpr size_t kMaxHesitationPhraseWords = 4;  // words per entry

inline std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

inline std::string lower_trimmed(std::string_view raw) {
    raw = trim_ascii(raw);
    std::string low;
    low.reserve(raw.size());
    for (unsigned char c : raw) low.push_back(static_cast<char>(std::tolower(c)));
    return low;
}

// Trailing byte that marks an entry as an anchored interjection (counts only before sentence punctuation / line break).
inline bool hesitation_anchor_marker(char c) noexcept {
    return c == ',' || c == '.' || c == ';' || c == ':' || c == '!' || c == '?';
}

// Latin-1 Supplement letter (U+00C0..U+00FF minus the two signs) -> ASCII fold; 0 = not a foldable letter.
// Covers á é í ó ú ü ñ ç and their capitals, so "Déjame" == "Dejame" == "DÉJAME".
inline char fold_latin1_letter(uint32_t cp) noexcept {
    if (cp >= 0xC0 && cp <= 0xFF && cp != 0xD7 && cp != 0xF7) {
        constexpr char kFold[64] = {
            'a', 'a', 'a', 'a', 'a', 'a', 0,   'c', 'e', 'e', 'e', 'e', 'i', 'i', 'i', 'i',
            0,   'n', 'o', 'o', 'o', 'o', 'o', 0,   'o', 'u', 'u', 'u', 'u', 'y', 0,   0,
            'a', 'a', 'a', 'a', 'a', 'a', 0,   'c', 'e', 'e', 'e', 'e', 'i', 'i', 'i', 'i',
            0,   'n', 'o', 'o', 'o', 'o', 'o', 0,   'o', 'u', 'u', 'u', 'u', 'y', 0,   0,
        };
        return kFold[cp - 0xC0];
    }
    return 0;
}

// Non-ASCII codepoints that belong to a word: Latin-script letters (EN/ES scope). Everything else delimits.
inline bool is_latin_letter_cp(uint32_t cp) noexcept {
    if (cp < 0x80) return false;
    if (cp == 0xAA || cp == 0xB5 || cp == 0xBA) return true;
    if (cp >= 0xC0 && cp <= 0xD6) return true;
    if (cp >= 0xD8 && cp <= 0x17F) return true;    // Latin-1 letters + Latin Extended-A
    if (cp >= 0x1E00 && cp <= 0x1EFF) return true; // Latin Extended Additional
    return false;
}

// One configured hesitation entry, parsed into fixed-size storage (zero allocation on the hot path).
struct HesitationEntry {
    std::array<char, kMaxHesitationWordLen> bytes{};  // words joined by single spaces; lowercased when fold
    uint8_t len = 0;
    uint8_t n_words = 0;
    bool fold = false;    // case-insensitive + Latin-1 accent-folded matching
    bool anchor = false;  // counts only when followed by sentence punctuation / line break
};

enum class HesitationEntryError { None, Empty, TooLong, TooManyWords, BadSpace, BadChar };

// Parses one entry: 1..4 words of ASCII or Latin-1 letters separated by single spaces, optionally ending in an
// anchor marker. A legacy entry (one ASCII word, no anchor) keeps the exact case-sensitive v4.0 semantics.
inline HesitationEntryError parse_hesitation_entry(std::string_view raw, HesitationEntry& out) noexcept {
    out = HesitationEntry{};
    raw = trim_ascii(raw);
    if (raw.empty()) return HesitationEntryError::Empty;
    if (raw.size() > kMaxHesitationWordLen) return HesitationEntryError::TooLong;
    if (hesitation_anchor_marker(raw.back())) {
        out.anchor = true;
        raw.remove_suffix(1);
        if (raw.empty()) return HesitationEntryError::Empty;
    }
    bool fold = out.anchor;
    size_t i = 0;
    while (i < raw.size()) {
        const size_t start = i;
        while (i < raw.size() && raw[i] != ' ') {
            const unsigned char c = static_cast<unsigned char>(raw[i]);
            if (c < 0x80) {
                if (!std::isalpha(c)) return HesitationEntryError::BadChar;
                out.bytes[out.len++] = static_cast<char>(std::tolower(c));
                ++i;
            } else if (c == 0xC3 && i + 1 < raw.size() &&
                       (static_cast<unsigned char>(raw[i + 1]) & 0xC0u) == 0x80u) {
                const char f = fold_latin1_letter(0xC0 | (static_cast<unsigned char>(raw[i + 1]) & 0x3F));
                if (!f) return HesitationEntryError::BadChar;
                out.bytes[out.len++] = f;
                fold = true;
                i += 2;
            } else {
                return HesitationEntryError::BadChar;
            }
        }
        if (i == start) return HesitationEntryError::BadSpace; // empty word (double space)
        if (++out.n_words > kMaxHesitationPhraseWords) return HesitationEntryError::TooManyWords;
        if (i < raw.size()) {
            out.bytes[out.len++] = ' ';
            if (++i == raw.size()) return HesitationEntryError::BadSpace; // trailing space
        }
    }
    out.fold = fold || out.n_words > 1; // multi-word phrases always use the folded history matcher
    if (!out.fold) { // legacy exact entry: restore the raw (case-sensitive) bytes
        out.len = 0;
        for (char ch : raw) out.bytes[out.len++] = ch;
    }
    return HesitationEntryError::None;
}

// Default word preset validated on 19 Qwen4 runs (same 364 prompts; 100% recall at >=8, 98.4% at >=10, 0.70% FPR).
// "multilingual" = the same three English triggers (exact v4.0 semantics) plus Spanish hesitation interjections.
// The Spanish entries are anchored wherever the word is also an ordinary verb/noun phrase, so
// "espera a que se libere", "esperado", "momento angular" and "realidad física" never count.
inline std::vector<std::string> hesitation_preset_words(std::string_view preset) {
    const std::string low = lower_trimmed(preset);
    if (low.empty() || low == "default" || low == "qwen4" || low == "hmm_act") {
        return {"Hmm", "hmm", "Actually"};
    }
    if (low == "extended" || low == "wait" || low == "hmm_act_wait") {
        return {"Hmm", "hmm", "Actually", "Wait"};
    }
    if (low == "all" || low == "cross_family") {
        return {"Hmm", "hmm", "Actually", "Wait", "Alternatively"};
    }
    if (low == "multilingual" || low == "en_es") {
        return {"Hmm", "hmm", "Actually",
                "Espera,", "Un momento,", "Déjame revisar", "Déjame verificar", "En realidad,",
                "Veamos de nuevo", "A ver,"};
    }
    if (low == "none" || low == "off") {
        return {};
    }
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= preset.size()) {
        const size_t comma = preset.find(',', start);
        const std::string_view part = trim_ascii(
            preset.substr(start, comma == std::string_view::npos ? preset.size() - start : comma - start));
        if (!part.empty() && part.size() <= kMaxHesitationWordLen && out.size() < kMaxHesitationWords) {
            out.emplace_back(part);
        }
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return out;
}

inline bool valid_hesitation_preset_or_csv(std::string_view raw, std::string& err) {
    const std::string low = lower_trimmed(raw);
    if (low.empty() || low == "default" || low == "qwen4" || low == "hmm_act" ||
        low == "extended" || low == "wait" || low == "hmm_act_wait" ||
        low == "all" || low == "cross_family" || low == "multilingual" || low == "en_es" ||
        low == "none" || low == "off") {
        return true;
    }
    size_t count = 0;
    size_t start = 0;
    while (start <= raw.size()) {
        const size_t comma = raw.find(',', start);
        const std::string_view part = trim_ascii(
            raw.substr(start, comma == std::string_view::npos ? raw.size() - start : comma - start));
        HesitationEntry ent;
        switch (parse_hesitation_entry(part, ent)) {
            case HesitationEntryError::None:
                break;
            case HesitationEntryError::Empty:
                err = "hesitation_phrases entries must be non-empty";
                return false;
            case HesitationEntryError::TooLong:
                err = "hesitation_phrases entries must fit in 1.." + std::to_string(kMaxHesitationWordLen) +
                      " bytes (words, spaces and anchor marker)";
                return false;
            case HesitationEntryError::TooManyWords:
                err = "hesitation_phrases entries support at most " + std::to_string(kMaxHesitationPhraseWords) +
                      " words";
                return false;
            case HesitationEntryError::BadSpace:
                err = "hesitation_phrases entries must separate words with single spaces";
                return false;
            case HesitationEntryError::BadChar:
                err = "hesitation_phrases entries may contain only ASCII or Latin-1 letters (accented Spanish "
                      "vowels, cedilla, n with tilde), single spaces between words, and one trailing anchor "
                      "marker (, . ; : ! ?)";
                return false;
        }
        if (++count > kMaxHesitationWords) {
            err = "hesitation_phrases supports at most " + std::to_string(kMaxHesitationWords) + " entries";
            return false;
        }
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return count > 0;
}

// Resolves single-token IDs for each configured entry (bare and leading-space forms) via any Tokenizer
// exposing `std::vector<int32_t> encode(const std::string&, bool) const`.
template <class TokenizerT>
inline std::vector<int32_t> resolve_hesitation_bias_ids(const TokenizerT& tok,
                                                        const std::vector<std::string>& words) {
    std::vector<int32_t> ids;
    const auto try_add = [&](const std::string& form) {
        const auto enc = tok.encode(form, false);
        if (enc.size() == 1 && enc[0] >= 0) {
            if (std::find(ids.begin(), ids.end(), enc[0]) == ids.end() && ids.size() < kMaxHesitationBiasIds) {
                ids.push_back(enc[0]);
            }
        }
    };
    for (const auto& w : words) {
        if (w.empty()) continue;
        try_add(w);
        try_add(" " + w);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

struct HesitationConfig {
    int dampen_at = 0;            // 0 = disabled; >= 1 enables soft negative logit bias once count >= dampen_at
    float dampen_bias = -4.0f;    // additive logit bias applied to resolved single-token IDs (<= 0, >= -50)
    int close_at = 0;             // 0 = disabled; >= 1 calls ThinkingBudget::trigger_spiral() once count >= close_at
    bool spiral_monitor = false;  // opt-in generic SpiralMonitor (entity-repeat detector) wired to trigger_spiral()
    bool word_match = true;       // true = causal word-boundary text match (cross-family); false = token-ID count only
    std::string phrases = "default";
    std::vector<int32_t> bias_ids;
    std::vector<std::string> words;

    bool enabled() const noexcept {
        return dampen_at > 0 || close_at > 0 || spiral_monitor;
    }
    bool needs_think_tracking() const noexcept {
        return enabled();
    }
    bool needs_close_trigger() const noexcept {
        return close_at > 0 || spiral_monitor;
    }
    bool has_soft_bias() const noexcept {
        return dampen_at > 0 && dampen_bias < 0.0f && !bias_ids.empty();
    }

    bool validate(std::string& err) const {
        if (dampen_at < 0 || dampen_at > 10000) {
            err = "hesitation_dampen_at must be an integer in [0, 10000]";
            return false;
        }
        if (close_at < 0 || close_at > 10000) {
            err = "hesitation_close_at must be an integer in [0, 10000]";
            return false;
        }
        if (dampen_at > 0 && close_at > 0 && close_at < dampen_at) {
            err = "hesitation_close_at must be >= hesitation_dampen_at when both are enabled";
            return false;
        }
        if (!std::isfinite(dampen_bias) || dampen_bias > 0.0f || dampen_bias < -50.0f) {
            err = "hesitation_dampen_bias must be a finite number in [-50, 0]";
            return false;
        }
        if (dampen_at > 0 && !(dampen_bias < 0.0f)) {
            err = "hesitation_dampen_bias must be strictly negative when hesitation_dampen_at > 0";
            return false;
        }
        if (!valid_hesitation_preset_or_csv(phrases, err)) return false;
        const std::string low = lower_trimmed(phrases);
        if ((dampen_at > 0 || close_at > 0) && (low == "none" || low == "off")) {
            err = "hesitation_phrases cannot be 'none' or 'off' when hesitation_dampen_at or hesitation_close_at > 0";
            return false;
        }
        return true;
    }
};

// Parses optional hesitation dampener / spiral monitor overrides from an OpenAI-shaped request body.
// Fail-closed: rejects invalid types, negative/out-of-range thresholds, positive or non-finite biases.
inline bool parse_hesitation_config(const JsonVal& body, const HesitationConfig& defaults,
                                    HesitationConfig& out, std::string& err) {
    out = defaults;
    const auto read_opt_int = [&](const char* key, int& dst) -> bool {
        if (!body.has(key) || body.at(key).type == JsonVal::Null) return true;
        const auto& v = body.at(key);
        if (v.type != JsonVal::Number || !std::isfinite(v.num) || std::floor(v.num) != v.num ||
            v.num < 0.0 || v.num > 10000.0) {
            err = std::string(key) + " must be an integer in [0, 10000]";
            return false;
        }
        dst = static_cast<int>(v.num);
        return true;
    };
    const auto read_opt_bool = [&](const char* key, bool& dst) -> bool {
        if (!body.has(key) || body.at(key).type == JsonVal::Null) return true;
        const auto& v = body.at(key);
        if (v.type != JsonVal::Bool) {
            err = std::string(key) + " must be a boolean";
            return false;
        }
        dst = v.b;
        return true;
    };
    if (!read_opt_int("hesitation_dampen_at", out.dampen_at)) return false;
    if (!read_opt_int("hesitation_close_at", out.close_at)) return false;
    if (!read_opt_bool("spiral_monitor", out.spiral_monitor)) return false;
    if (!read_opt_bool("hesitation_word_match", out.word_match)) return false;
    if (body.has("hesitation_dampen_bias") && body.at("hesitation_dampen_bias").type != JsonVal::Null) {
        const auto& v = body.at("hesitation_dampen_bias");
        if (v.type != JsonVal::Number || !std::isfinite(v.num) || v.num > 0.0 || v.num < -50.0) {
            err = "hesitation_dampen_bias must be a finite number in [-50, 0]";
            return false;
        }
        out.dampen_bias = static_cast<float>(v.num);
    }
    if (body.has("hesitation_phrases") && body.at("hesitation_phrases").type != JsonVal::Null) {
        const auto& v = body.at("hesitation_phrases");
        if (v.type != JsonVal::String) {
            err = "hesitation_phrases must be a string";
            return false;
        }
        out.phrases = v.str;
        // Force re-resolution by the caller using the server's tokenizer.
        out.bias_ids.clear();
        out.words.clear();
    }
    if (out.enabled() && out.words.empty()) {
        out.words = hesitation_preset_words(out.phrases);
    }
    return out.validate(err);
}

// Per-request zero-allocation runtime state for hesitation counting, soft logit bias,
// and optional SpiralMonitor integration.
class HesitationDampener {
public:
    HesitationDampener() noexcept = default;

    explicit HesitationDampener(const HesitationConfig& cfg) noexcept {
        configure(cfg);
    }

    void configure(const HesitationConfig& cfg) noexcept {
        dampen_at_ = cfg.dampen_at;
        dampen_bias_ = std::isfinite(cfg.dampen_bias) ? std::clamp(cfg.dampen_bias, -50.0f, 0.0f) : 0.0f;
        close_at_ = cfg.close_at;
        spiral_enabled_ = cfg.spiral_monitor;
        word_match_ = cfg.word_match;
        n_bias_ids_ = 0;
        for (int32_t id : cfg.bias_ids) {
            if (id >= 0 && n_bias_ids_ < kMaxHesitationBiasIds) bias_ids_[n_bias_ids_++] = id;
        }
        n_entries_ = 0;
        utf8_mode_ = false;
        for (const auto& w : cfg.words) {
            if (w.empty() || w.size() > kMaxHesitationWordLen || n_entries_ >= kMaxHesitationWords) continue;
            HesitationEntry ent;
            if (parse_hesitation_entry(w, ent) != HesitationEntryError::None) continue;
            utf8_mode_ = utf8_mode_ || ent.fold;
            ent_buf_[n_entries_] = ent.bytes;
            ent_len_[n_entries_] = ent.len;
            ent_nwords_[n_entries_] = ent.n_words;
            ent_fold_[n_entries_] = ent.fold;
            ent_anchor_[n_entries_] = ent.anchor;
            ++n_entries_;
        }
        reset();
    }

    void reset() noexcept {
        count_ = 0;
        cur_len_ = 0;
        cur_overflow_ = false;
        prev_was_word_ = false;
        close_tripped_ = false;
        spiral_tripped_ = false;
        bias_steps_ = 0;
        hist_pos_ = 0;
        hist_count_ = 0;
        utf8_need_ = 0;
        utf8_cp_ = 0;
        utf8_raw_len_ = 0;
        if (spiral_enabled_) spiral_.reset();
    }

    bool enabled() const noexcept {
        return dampen_at_ > 0 || close_at_ > 0 || spiral_enabled_;
    }
    bool spiral_enabled() const noexcept { return spiral_enabled_; }
    bool word_match() const noexcept { return word_match_; }
    // True when a multilingual (anchored / multi-word / accented) entry is configured, i.e. UTF-8 aware segmentation.
    bool phrase_match_enabled() const noexcept { return utf8_mode_; }
    size_t num_entries() const noexcept { return n_entries_; }
    bool needs_token_text() const noexcept {
        return (word_match_ && (dampen_at_ > 0 || close_at_ > 0)) || spiral_enabled_;
    }
    int count() const noexcept { return count_; }
    bool close_tripped() const noexcept { return close_tripped_; }
    bool spiral_tripped() const noexcept { return spiral_tripped_; }
    uint64_t bias_steps() const noexcept { return bias_steps_; }
    float dampen_bias() const noexcept { return dampen_bias_; }
    size_t num_bias_ids() const noexcept { return n_bias_ids_; }

    // True when soft logit bias must be applied on the next decode step (strictly while in <think>).
    bool dampening_active(bool in_think) const noexcept {
        return in_think && dampen_at_ > 0 && dampen_bias_ < 0.0f && n_bias_ids_ > 0 && count_ >= dampen_at_;
    }

    // Apply negative additive logit bias in place to resolved single-token hesitation IDs.
    // Preserves -inf/+inf/NaN semantics without touching any other vocabulary entry.
    void apply_bias_to_logits(float* logits, int vocab) noexcept {
        if (!logits || vocab <= 0 || n_bias_ids_ == 0 || dampen_bias_ >= 0.0f) return;
        ++bias_steps_;
        for (size_t i = 0; i < n_bias_ids_; ++i) {
            const int32_t id = bias_ids_[i];
            if (id >= 0 && id < vocab && std::isfinite(logits[id])) {
                logits[id] += dampen_bias_;
            }
        }
    }

    // Observe one committed generated token and its raw decoded text piece.
    // Returns true if this token tripped an early-close rule (caller should invoke tb.trigger_spiral()).
    // Zero-overhead immediate return when disabled or outside <think>.
    bool observe_token(int32_t tok, std::string_view piece, bool in_think) noexcept {
        if (!enabled() || !in_think) return false;
        bool trip = false;

        if (!word_match_) {
            // Fast exact token-ID counting path.
            for (size_t i = 0; i < n_bias_ids_; ++i) {
                if (bias_ids_[i] == tok) {
                    ++count_;
                    break;
                }
            }
        } else if (dampen_at_ > 0 || close_at_ > 0) {
            // Causal streaming word-boundary matcher (chunk-boundary invariant).
            for (char raw : piece) {
                const unsigned char c = static_cast<unsigned char>(raw);
                if (utf8_mode_) {
                    feed_utf8(c, raw);
                } else {
                    classify_byte(c, raw);
                }
            }
        }

        if (close_at_ > 0 && !close_tripped_ && count_ >= close_at_) {
            close_tripped_ = true;
            trip = true;
        }
        if (spiral_enabled_ && !spiral_tripped_) {
            if (spiral_.observe_text(piece)) {
                spiral_tripped_ = true;
                trip = true;
            }
        }
        return trip;
    }

    // Convenience helper that integrates directly with ThinkingBudget.
    void observe_and_apply(int32_t tok, std::string_view piece, ThinkingBudget& tb) noexcept {
        if (!enabled()) return;
        const bool in_think = (tb.phase() == ThinkingBudget::Phase::InThink);
        if (observe_token(tok, piece, in_think)) {
            tb.trigger_spiral();
        }
    }

    struct SpecStepOutcome {
        bool stop_here = false;   // true: caller must stop verify BEFORE advancing to d+1
        bool trip_spiral = false; // true: caller must invoke tb.trigger_spiral() after apply_verify
    };

    // Per-token inline speculative verify step (exact serial parity).
    // Checks close_id/tool_id BEFORE calling observe_token() so behavior matches serial
    // observe_job_hesitation() identically, and updates `phase` in place.
    SpecStepOutcome observe_spec_token(int32_t tok, std::string_view piece,
                                       ThinkingBudget::Phase& phase,
                                       int open_id, int close_id, int tool_id,
                                       bool reopens, bool dampen_was_active) noexcept {
        if (!enabled()) return {};
        if (phase == ThinkingBudget::Phase::InThink) {
            if ((close_id >= 0 && tok == close_id) || (tool_id >= 0 && tok == tool_id)) {
                phase = ThinkingBudget::Phase::Closed;
                return {};
            }
            const bool tripped = observe_token(tok, piece, true);
            if (tripped) return {true, true};
            if (!dampen_was_active && dampening_active(true)) return {true, false};
            return {};
        }
        if (open_id >= 0 && tok == open_id &&
            (phase == ThinkingBudget::Phase::BeforeThink ||
             (phase == ThinkingBudget::Phase::Closed && reopens))) {
            phase = ThinkingBudget::Phase::InThink;
        }
        return {};
    }

private:
    // Legacy v4.0 byte classification: alnum/'_' are word characters; every other byte (incl. all high-bit
    // bytes) delimits. Bit-exact with v4.0 for legacy presets.
    void classify_byte(unsigned char c, char raw) noexcept {
        if (std::isalnum(c) || c == '_') {
            append_word_byte(raw);
            prev_was_word_ = true;
        } else if (utf8_mode_) {
            on_delim(static_cast<uint32_t>(c));
        } else if (prev_was_word_) {
            flush_word(static_cast<uint32_t>(c));
            prev_was_word_ = false;
        }
    }

    static constexpr uint32_t kInvalidUtf8Delim = 0xFFFFFFFFu;

    // Streaming UTF-8 decoder (state survives token-piece boundaries). Emits one classification event per
    // complete codepoint; Latin letters extend the current word, anything else delimits it.
    void feed_utf8(unsigned char c, char raw) noexcept {
        if (c < 0x80) {
            if (utf8_need_ != 0) { // sequence aborted by an ASCII byte: invalid UTF-8 delimits (never anchors)
                utf8_need_ = 0;
                on_delim(kInvalidUtf8Delim);
            }
            classify_byte(c, raw);
            return;
        }
        if (c < 0xC0) { // continuation byte
            if (utf8_need_ == 0) { // stray continuation byte delimits (never anchors)
                on_delim(kInvalidUtf8Delim);
                return;
            }
            utf8_raw_[utf8_raw_len_++] = raw;
            utf8_cp_ = (utf8_cp_ << 6) | (c & 0x3Fu);
            if (--utf8_need_ != 0) return;
            on_codepoint(utf8_cp_);
            return;
        }
        if (utf8_need_ != 0) { // sequence aborted by a new lead byte
            utf8_need_ = 0;
            on_delim(kInvalidUtf8Delim);
        }
        utf8_raw_[0] = raw;
        utf8_raw_len_ = 1;
        utf8_need_ = (c < 0xE0) ? 1u : (c < 0xF0) ? 2u : 3u;
        utf8_cp_ = (c < 0xE0) ? (c & 0x1Fu) : (c < 0xF0) ? (c & 0x0Fu) : (c & 0x07u);
    }

    void on_codepoint(uint32_t cp) noexcept {
        utf8_need_ = 0;
        if (is_latin_letter_cp(cp)) {
            for (size_t i = 0; i < utf8_raw_len_; ++i) append_word_byte(utf8_raw_[i]);
            prev_was_word_ = true;
        } else {
            on_delim(cp);
        }
    }

    // Horizontal spaces separate words inside a multi-word phrase; any other delimiter (punctuation,
    // newline, operator, bracket, invalid UTF-8) breaks multi-word adjacency via a history barrier.
    static bool is_phrase_space(uint32_t cp) noexcept {
        return cp == ' ' || cp == '\t' || cp == 0x00A0u;
    }

    void on_delim(uint32_t delim_cp) noexcept {
        if (prev_was_word_) {
            flush_word(delim_cp);
            prev_was_word_ = false;
        }
        if (utf8_mode_ && !is_phrase_space(delim_cp)) {
            push_history(nullptr, 0);
        }
    }

    void append_word_byte(char raw) noexcept {
        if (cur_overflow_) return;
        if (cur_len_ < kMaxHesitationWordLen) {
            cur_buf_[cur_len_++] = raw;
        } else {
            cur_overflow_ = true;
            cur_len_ = 0;
        }
    }

    // Sentence/clause punctuation or a line break after the phrase; explicit Unicode punctuation
    // codepoints (ellipsis, dashes, smart quotes, CJK/fullwidth punctuation) qualify. Plain spaces,
    // UTF-8 NBSP (U+00A0), ASCII `)` `]` `"`, and invalid/aborted UTF-8 bytes do NOT anchor.
    static bool anchor_delim(uint32_t cp) noexcept {
        if (cp == ',' || cp == '.' || cp == ';' || cp == ':' || cp == '!' || cp == '?' ||
            cp == '\n' || cp == '\r') {
            return true;
        }
        return cp == 0x2026u || cp == 0x2013u || cp == 0x2014u || cp == 0x2015u ||
               cp == 0x00A1u || cp == 0x00BFu ||
               cp == 0x2018u || cp == 0x2019u || cp == 0x201Cu || cp == 0x201Du ||
               cp == 0x00ABu || cp == 0x00BBu ||
               cp == 0x3001u || cp == 0x3002u || cp == 0xFF0Cu || cp == 0xFF0Eu ||
               cp == 0xFF1Au || cp == 0xFF1Bu || cp == 0xFF01u || cp == 0xFF1Fu;
    }

    void push_history(const char* data, size_t len) noexcept {
        const size_t idx = hist_pos_;
        if (len != 0) {
            std::memcpy(hist_buf_[idx].data(), data, len);
            hist_len_[idx] = static_cast<uint8_t>(len);
        } else {
            hist_len_[idx] = 0; // barrier: word that can never be part of a phrase match
        }
        hist_pos_ = (hist_pos_ + 1) % kMaxHesitationPhraseWords;
        if (hist_count_ < kMaxHesitationPhraseWords) ++hist_count_;
    }

    void flush_word(uint32_t delim) noexcept {
        if (cur_overflow_) {
            cur_overflow_ = false;
            cur_len_ = 0;
            push_history(nullptr, 0);
            return;
        }
        if (cur_len_ == 0) return;
        const std::string_view w(cur_buf_.data(), cur_len_);
        cur_len_ = 0;

        if (utf8_mode_) {
            // Fold the word: ASCII lowercased, Latin-1 letters mapped to ASCII, anything else -> barrier.
            size_t fl = 0;
            bool ok = true;
            for (size_t i = 0; i < w.size() && ok;) {
                const unsigned char c = static_cast<unsigned char>(w[i]);
                if (c < 0x80) {
                    fold_buf_[fl++] = static_cast<char>(std::tolower(c));
                    ++i;
                } else if (c == 0xC3 && i + 1 < w.size()) {
                    const char f = fold_latin1_letter(0xC0u | (static_cast<unsigned char>(w[i + 1]) & 0x3Fu));
                    if (!f) {
                        ok = false;
                    } else {
                        fold_buf_[fl++] = f;
                        i += 2;
                    }
                } else {
                    ok = false;
                }
            }
            push_history(ok ? fold_buf_.data() : nullptr, ok ? fl : 0);
        }

        for (size_t i = 0; i < n_entries_; ++i) {
            if (!ent_fold_[i]) {
                // Legacy exact single-word entry: byte-exact, case-sensitive (v4.0).
                if (w.size() == ent_len_[i] && std::memcmp(w.data(), ent_buf_[i].data(), w.size()) == 0) {
                    ++count_;
                    return;
                }
                continue;
            }
            if (ent_anchor_[i] && !anchor_delim(delim)) continue;
            const size_t k = ent_nwords_[i];
            if (k > hist_count_) continue;
            size_t jl = 0;
            bool ok = true;
            for (size_t j = 0; j < k; ++j) {
                const size_t idx = (hist_pos_ + kMaxHesitationPhraseWords - k + j) % kMaxHesitationPhraseWords;
                if (hist_len_[idx] == 0) { // barrier word in the window
                    ok = false;
                    break;
                }
                if (j != 0) join_buf_[jl++] = ' ';
                std::memcpy(join_buf_.data() + jl, hist_buf_[idx].data(), hist_len_[idx]);
                jl += hist_len_[idx];
            }
            if (ok && jl == ent_len_[i] && std::memcmp(join_buf_.data(), ent_buf_[i].data(), jl) == 0) {
                ++count_;
                return;
            }
        }
    }

    int dampen_at_ = 0;
    float dampen_bias_ = -4.0f;
    int close_at_ = 0;
    bool spiral_enabled_ = false;
    bool word_match_ = true;
    bool utf8_mode_ = false; // any configured entry needs folded phrase matching
    int count_ = 0;
    bool close_tripped_ = false;
    bool spiral_tripped_ = false;
    uint64_t bias_steps_ = 0;

    std::array<int32_t, kMaxHesitationBiasIds> bias_ids_{};
    size_t n_bias_ids_ = 0;

    std::array<std::array<char, kMaxHesitationWordLen>, kMaxHesitationWords> ent_buf_{};
    std::array<uint8_t, kMaxHesitationWords> ent_len_{};
    std::array<uint8_t, kMaxHesitationWords> ent_nwords_{};
    std::array<bool, kMaxHesitationWords> ent_fold_{};
    std::array<bool, kMaxHesitationWords> ent_anchor_{};
    size_t n_entries_ = 0;

    // Current (raw) word being accumulated.
    std::array<char, kMaxHesitationWordLen> cur_buf_{};
    size_t cur_len_ = 0;
    bool cur_overflow_ = false;
    bool prev_was_word_ = false;

    // Streaming UTF-8 decoder state.
    std::array<char, 4> utf8_raw_{};
    size_t utf8_raw_len_ = 0;
    uint32_t utf8_cp_ = 0;
    unsigned utf8_need_ = 0;

    // Folded word history (last kMaxHesitationPhraseWords words) + scratch.
    std::array<std::array<char, kMaxHesitationWordLen>, kMaxHesitationPhraseWords> hist_buf_{};
    std::array<uint8_t, kMaxHesitationPhraseWords> hist_len_{};
    size_t hist_pos_ = 0;
    size_t hist_count_ = 0;
    std::array<char, kMaxHesitationWordLen> fold_buf_{};
    std::array<char, kMaxHesitationWordLen * kMaxHesitationPhraseWords + kMaxHesitationPhraseWords> join_buf_{};

    SpiralMonitor spiral_;
};

} // namespace xe2
