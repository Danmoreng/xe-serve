// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "json_mini.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace xe2 {

class ToolLoopGuard {
public:
    enum class Action { Finish, Refuse };
    enum class Reason { RepeatedCalls, IdenticalResults, ErrorResults, SameTurn, Oscillation };

    struct Trigger {
        Reason reason;
        size_t repeats;
        size_t calls_per_turn;
        std::string_view finish_reason; // "tool_loop" when finishing
        int http_status;                // 0 or 400
        std::string_view diagnostic;    // fixed "tool_loop: repeated tool calls"; no arguments, names, or outputs
    };

    using Result = std::optional<Trigger>;

    explicit ToolLoopGuard(int threshold = 0, Action action = Action::Finish)
        : threshold_(threshold), action_(action) {
        if (!valid_threshold(threshold)) {
            throw std::invalid_argument("tool loop guard threshold must be 0 or in [3,16]");
        }
        if (action != Action::Finish && action != Action::Refuse) {
            throw std::invalid_argument("tool loop guard action must be finish or refuse");
        }
    }

    // A recovered tool argument needs both a complete document and
    // lossless JSON text. A plain parse alone tolerates unknown escapes,
    // raw control characters and isolated UTF-16 surrogate escapes.
    static bool try_parse_tool_value(const std::string& text, JsonVal& value) {
        return strict_json_text(text) && JsonParser::try_parse_strict(text, value, /*unique_fields=*/true);
    }

    static bool valid_threshold(int n) noexcept { return n == 0 || (n >= 3 && n <= 16); }
    bool enabled() const noexcept { return threshold_ != 0; }

    Result check_history(std::span<const ChatMessage> messages) const {
        if (!enabled()) return {};

        size_t end = messages.size();
        size_t streak = 0;
        std::vector<Call> expected;
        std::vector<std::string_view> results0;
        bool identical = true;
        bool errors = true;

        while (end > 0 && streak < static_cast<size_t>(threshold_)) {
            const size_t stop = end;
            while (end && messages[end - 1].role == "tool") --end;
            if (!end) break;

            const auto& assistant = messages[--end];
            if (assistant.role != "assistant" || assistant.tool_calls.empty()) break;

            std::vector<Call> current;
            current.reserve(assistant.tool_calls.size());
            for (const auto& call : assistant.tool_calls) {
                auto key = canonical(call.name, call.arguments_json);
                if (!key) return {};
                current.push_back(std::move(*key));
            }
            std::sort(current.begin(), current.end());
            if (!streak) {
                expected = std::move(current);
            } else if (current != expected) {
                break;
            }

            // Results refine the reason; the exact repeated call multiset is sufficient by itself.
            if (identical || errors) {
                std::vector<std::string_view> results;
                for (size_t i = end + 1; i < stop; ++i) results.emplace_back(messages[i].content);
                if (results.size() != expected.size() ||
                    std::any_of(results.begin(), results.end(), [](auto result) { return result.empty(); })) {
                    identical = errors = false;
                } else {
                    errors = errors && all_error_results(results);
                    if (identical) {
                        std::sort(results.begin(), results.end());
                        if (!streak) {
                            results0 = std::move(results);
                        } else {
                            identical = results == results0;
                        }
                    }
                }
            }

            if (++streak == static_cast<size_t>(threshold_)) {
                const Reason reason = errors ? Reason::ErrorResults
                                             : (identical ? Reason::IdenticalResults : Reason::RepeatedCalls);
                return make_trigger(reason, streak, expected.size());
            }
        }
        return check_history_oscillation(messages);
    }

    // Consumes one complete tool call; never a partial streaming delta.
    Result observe(std::string_view name, const std::string& arguments_json) {
        if (!enabled()) return {};
        auto call = canonical(name, arguments_json);
        if (!call) {
            reset_turn();
            return {};
        }
        if (last_ && *last_ == *call) {
            ++repeats_;
            prev_.reset();
            osc_len_ = 1;
            if (repeats_ >= static_cast<size_t>(threshold_)) {
                return make_trigger(Reason::SameTurn, repeats_, repeats_);
            }
            return {};
        }
        if (prev_ && *prev_ == *call) {
            prev_ = std::move(last_);
            last_ = std::move(*call);
            repeats_ = 1;
            ++osc_len_;
            if (osc_len_ >= 2u * static_cast<size_t>(threshold_)) {
                return make_trigger(Reason::Oscillation, static_cast<size_t>(threshold_), osc_len_);
            }
            return {};
        }
        if (last_) {
            prev_ = std::move(last_);
            osc_len_ = 2;
        } else {
            prev_.reset();
            osc_len_ = 1;
        }
        last_ = std::move(*call);
        repeats_ = 1;
        return {};
    }

    // Whether a complete call named NAME could be the one that triggers: a streaming adapter holds such a call back
    // until it is whole, since observe() only judges whole calls.
    bool may_trigger(std::string_view name) const noexcept {
        if (!enabled()) return false;
        const size_t threshold = static_cast<size_t>(threshold_);
        if (last_ && last_->first == name && repeats_ + 1 >= threshold) return true;
        return prev_ && prev_->first == name && osc_len_ + 1 >= 2 * threshold;
    }

    void reset_turn() noexcept {
        prev_.reset();
        last_.reset();
        repeats_ = 0;
        osc_len_ = 0;
    }

    template <class Calls>
    Result check_turn(const Calls& calls) const {
        if (!enabled()) return {};
        ToolLoopGuard turn(threshold_, action_);
        for (const auto& call : calls) {
            if (auto triggered = turn.observe(call.name, call.arguments_json)) return triggered;
        }
        return {};
    }

private:
    using Call = std::pair<std::string, std::string>;

    static bool valid_utf8(std::string_view text) noexcept {
        for (size_t i = 0; i < text.size();) {
            const unsigned char c = static_cast<unsigned char>(text[i++]);
            if (c < 0x80) continue;
            if (c < 0xc2 || c > 0xf4) return false;
            const size_t continuation_count = c < 0xe0 ? 1 : (c < 0xf0 ? 2 : 3);
            if (continuation_count > text.size() - i) return false;
            const unsigned char next = static_cast<unsigned char>(text[i]);
            if ((c == 0xe0 && next < 0xa0) || (c == 0xed && next >= 0xa0) ||
                (c == 0xf0 && next < 0x90) || (c == 0xf4 && next >= 0x90)) {
                return false;
            }
            for (size_t j = 0; j < continuation_count; ++j) {
                if ((static_cast<unsigned char>(text[i++]) & 0xc0) != 0x80) return false;
            }
        }
        return true;
    }

    // Called with i at the 'u' of an escape. Do not let json_mini substitute U+FFFD for unpaired surrogates.
    static bool unicode_escape(std::string_view text, size_t& i) noexcept {
        auto unit = [&]() -> int {
            if (text.size() - i < 5) return -1;
            const char* begin = text.data() + i + 1;
            unsigned value = 0;
            const auto parsed = std::from_chars(begin, begin + 4, value, 16);
            i += 4;
            return parsed.ec == std::errc{} && parsed.ptr == begin + 4 ? static_cast<int>(value) : -1;
        };
        const int hi = unit();
        if (hi < 0 || (hi >= 0xdc00 && hi <= 0xdfff)) return false;
        if (hi < 0xd800 || hi > 0xdbff) return true;
        if (text.substr(i + 1, 2) != "\\u") return false;
        i += 2;
        const int lo = unit();
        return lo >= 0xdc00 && lo <= 0xdfff;
    }

    // parse_document owns JSON syntax. Reject anything it would decode lossily or accept leniently.
    static bool strict_json_text(std::string_view text) {
        if (!valid_utf8(text)) return false;
        bool in_string = false;
        for (size_t i = 0; i < text.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            if (c == '"') {
                in_string = !in_string;
                continue;
            }
            if (in_string) {
                if (c < 0x20) return false;
                if (c != '\\') continue;
                if (++i >= text.size()) return false;
                if (text[i] == 'u') {
                    if (!unicode_escape(text, i)) return false;
                } else if (std::string_view("\"\\/bfnrt").find(text[i]) == std::string_view::npos) {
                    return false;
                }
            } else if (c == '-' || (c >= '0' && c <= '9')) {
                const auto token = text.substr(i, text.find_first_not_of("0123456789+-.eE", i) - i);
                const char* first = token.data();
                const char* last = first + token.size();
                int64_t integer = 0;
                double decimal = 0.0;
                const auto parsed = token.find_first_of(".eE") == std::string_view::npos
                                        ? std::from_chars(first, last, integer)
                                        : std::from_chars(first, last, decimal);
                if (parsed.ec != std::errc{} || parsed.ptr != last) return false;
                i += token.size() - 1;
            }
        }
        return !in_string;
    }

    static bool valid_name(std::string_view name) noexcept {
        if (name.empty() || !valid_utf8(name)) return false;
        for (const unsigned char c : name) {
            if (c <= 0x20 || c == 0x7f) return false;
        }
        return true;
    }

    static std::optional<Call> canonical(std::string_view name, const std::string& json) {
        if (!valid_name(name) || !strict_json_text(json)) return {};
        JsonVal parsed;
        try {
            parsed = JsonParser::parse_document(json, /*unique_fields=*/true);
        } catch (const std::runtime_error&) {
            return {};
        }
        if (parsed.type != JsonVal::Object) return {};
        return Call{std::string(name), json_stringify(parsed)};
    }

    static std::string_view trim_ascii(std::string_view text) noexcept {
        while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' ||
                                 text.front() == '\n')) {
            text.remove_prefix(1);
        }
        while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' ||
                                 text.back() == '\n')) {
            text.remove_suffix(1);
        }
        return text;
    }

    static bool ascii_starts_with_ci(std::string_view text, std::string_view prefix) noexcept {
        if (text.size() < prefix.size()) return false;
        for (size_t i = 0; i < prefix.size(); ++i) {
            unsigned char a = static_cast<unsigned char>(text[i]);
            unsigned char b = static_cast<unsigned char>(prefix[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b - 'A' + 'a');
            if (a != b) return false;
        }
        return true;
    }

    static bool error_result_json(std::string_view text) {
        if (text.empty() || text.front() != '{') return false;
        JsonVal parsed;
        try {
            parsed = JsonParser::parse_document(std::string(text));
        } catch (const std::runtime_error&) {
            return false;
        }
        if (parsed.type != JsonVal::Object) return false;

        const auto error = parsed.obj.find("error");
        if (error != parsed.obj.end()) {
            const JsonVal& value = error->second;
            const bool empty_error = value.type == JsonVal::Null ||
                                     (value.type == JsonVal::Bool && !value.b) ||
                                     (value.type == JsonVal::String && value.str.empty());
            if (!empty_error) return true;
        }
        const auto is_error = parsed.obj.find("is_error");
        if (is_error != parsed.obj.end() && is_error->second.type == JsonVal::Bool && is_error->second.b) {
            return true;
        }
        const auto ok = parsed.obj.find("ok");
        return ok != parsed.obj.end() && ok->second.type == JsonVal::Bool && !ok->second.b;
    }

    static bool error_like(std::string_view result) {
        const std::string_view text = trim_ascii(result);
        static constexpr std::string_view prefixes[] = {"error", "failed", "failure",
                                                        "exception", "traceback", "timeout"};
        for (const auto prefix : prefixes) {
            if (ascii_starts_with_ci(text, prefix)) return true;
        }
        return error_result_json(text);
    }

    static bool all_error_results(const std::vector<std::string_view>& results) {
        if (results.empty()) return false;
        for (const auto result : results) {
            if (!error_like(result)) return false;
        }
        return true;
    }

    Result make_trigger(Reason reason, size_t repeats, size_t calls_per_turn) const {
        Trigger triggered{reason, repeats, calls_per_turn, {}, 0, {}};
        if (action_ == Action::Finish) {
            triggered.finish_reason = "tool_loop";
        } else {
            triggered.http_status = 400;
            triggered.diagnostic = "tool_loop: repeated tool calls";
        }
        return triggered;
    }

    // Detects strict A->B->A->B... alternating tool-call multisets (A != B)
    // across 2 * threshold_ consecutive tool-calling assistant turns.
    Result check_history_oscillation(std::span<const ChatMessage> messages) const {
        const size_t need = 2u * static_cast<size_t>(threshold_);
        size_t end = messages.size();
        size_t seen = 0;
        std::vector<Call> even_turn;
        std::vector<Call> odd_turn;

        while (end > 0 && seen < need) {
            while (end && messages[end - 1].role == "tool") --end;
            if (!end) break;

            const auto& assistant = messages[--end];
            if (assistant.role != "assistant" || assistant.tool_calls.empty()) break;

            std::vector<Call> current;
            current.reserve(assistant.tool_calls.size());
            for (const auto& call : assistant.tool_calls) {
                auto key = canonical(call.name, call.arguments_json);
                if (!key) return {};
                current.push_back(std::move(*key));
            }
            std::sort(current.begin(), current.end());

            if (seen == 0) {
                even_turn = std::move(current);
            } else if (seen == 1) {
                if (current == even_turn) return {};
                odd_turn = std::move(current);
            } else if ((seen & 1u) == 0u) {
                if (current != even_turn) break;
            } else {
                if (current != odd_turn) break;
            }

            if (++seen == need) {
                return make_trigger(Reason::Oscillation, static_cast<size_t>(threshold_), even_turn.size());
            }
        }
        return {};
    }

    int threshold_;
    Action action_;
    std::optional<Call> prev_;
    std::optional<Call> last_;
    size_t repeats_ = 0;
    size_t osc_len_ = 0;
};

} // namespace xe2
