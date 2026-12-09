// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"

#include <algorithm>
#include <string_view>
#include <unordered_map>

namespace xe2 {

struct GemmaToolTags {
    const char* call_open = "<|tool_call>";
    const char* call_close = "<tool_call|>";
    const char* response_open = "<|tool_response>";
    const char* response_close = "<tool_response|>";
};

inline bool gemma_bare_name(std::string_view s) {
    return !s.empty() && std::ranges::all_of(s, [](unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
               (c >= '0' && c <= '9') || c == '_' || c == '-';
    });
}

inline constexpr std::string_view gemma_quote = "<|\"|>";

template <class Control, class Data>
void gemma_value(const JsonVal& value, const Control& control, const Data& data, bool schema = false) {
    if (value.type == JsonVal::String) {
        control(std::string(gemma_quote));
        data(value.str);
        control(std::string(gemma_quote));
    } else if (value.type == JsonVal::Array) {
        control("[");
        bool comma = false;
        for (const auto& item : value.arr) {
            if (comma) control(",");
            gemma_value(item, control, data, schema);
            comma = true;
        }
        control("]");
    } else if (value.type == JsonVal::Object) {
        control("{");
        bool comma = false;
        for (const auto& [key, val] : value.obj) {
            if (comma) control(",");
            if (gemma_bare_name(key)) data(key);
            else {
                control(std::string(gemma_quote));
                data(key);
                control(std::string(gemma_quote));
            }
            control(":");
            if (schema && key == "type" && val.type == JsonVal::String) {
                JsonVal type = val;
                std::ranges::transform(type.str, type.str.begin(), [](unsigned char c) { return std::toupper(c); });
                gemma_value(type, control, data);
            } else {
                gemma_value(val, control, data, schema && key != "enum" && key != "default" && key != "const");
            }
            comma = true;
        }
        control("}");
    } else data(json_stringify(value));
}

template <class Messages, class Options, class Control, class Data>
void render_gemma_chat(const Messages& messages, const Options& opt, const GemmaToolTags& tags,
                       bool thinking, const Control& sp, const Data& dt, bool native_thinking = false) {
    sp("<bos>");
    const bool with_tools = !opt.tools_json.empty();
    const bool wants_tool = opt.tool_choice_mode == "required" || opt.tool_choice_mode == "function";
    size_t first = 0;
    const bool has_system = !messages.empty() && (messages.front().role == "system" || messages.front().role == "developer");
    if (with_tools || thinking || (native_thinking && has_system)) {
        sp("<|turn>system\n");
        if (thinking) sp("<|think|>\n");
        while (first < messages.size() && (messages[first].role == "system" || messages[first].role == "developer")) {
            dt(messages[first++].content);
            if (!native_thinking) sp("\n");
        }
        for (const auto& entry : opt.tools_json) {
            const auto spec = JsonParser::parse(entry);
            const auto& fn = spec.at("function");
            const std::string& name = fn.at("name").str;
            if (!xe2::gemma_bare_name(name)) throw std::invalid_argument("invalid Gemma tool name");
            JsonVal fields;
            fields.type = JsonVal::Object;
            if (fn.has("description")) fields.obj.emplace("description", fn.at("description"));
            if (fn.has("parameters")) fields.obj.emplace("parameters", fn.at("parameters"));
            sp("<|tool>declaration:");
            dt(name);
            xe2::gemma_value(fields, sp, dt, true);
            sp("<tool|>");
        }
        if (wants_tool && thinking) {
            sp("\n");
            dt(opt.tool_choice_mode == "function" ? "Call the function " + opt.tool_choice_name + "."
                                                  : "Call at least one of the declared functions.");
        }
        sp("<turn|>\n");
    }
    std::unordered_map<std::string, std::string> pending;
    bool model_open = false;
    for (size_t i = first; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "tool") {
            const auto found = pending.find(m.tool_call_id);
            if (!model_open || found == pending.end())
                throw std::invalid_argument("Gemma tool response has no matching preceding tool call");
            JsonVal val;
            if (!JsonParser::try_parse_strict(m.content, val)) {
                val.type = JsonVal::String;
                val.str = m.content;
            }
            if (val.type != JsonVal::Object) {
                JsonVal wrapper;
                wrapper.type = JsonVal::Object;
                wrapper.obj.emplace("value", std::move(val));
                val = std::move(wrapper);
            }
            sp(std::string(tags.response_open) + "response:");
            dt(found->second);
            xe2::gemma_value(val, sp, dt);
            sp(tags.response_close);
            pending.erase(found);
            continue;
        }
        if (model_open && m.role != "assistant") {
            sp("<turn|>\n");
            model_open = false;
        }
        const auto role = m.role == "assistant" ? "model" : m.role == "developer" ? "system" : m.role;
        if (!model_open) sp("<|turn>" + role + "\n");
        if (!m.tool_calls.empty() && !m.reasoning.empty() && opt.preserve_thinking) {
            sp("<|channel>thought\n");
            dt(m.reasoning);
            sp("\n<channel|>");
        }
        pending.clear();
        for (const auto& call : m.tool_calls) {
            JsonVal args;
            if (!xe2::gemma_bare_name(call.name) || !JsonParser::try_parse_strict(call.arguments_json, args) ||
                args.type != JsonVal::Object)
                throw std::invalid_argument("invalid Gemma tool call history");
            if (!call.id.empty() && !pending.emplace(call.id, call.name).second)
                throw std::invalid_argument("duplicate Gemma tool call id");
            sp(std::string(tags.call_open) + "call:");
            dt(call.name);
            xe2::gemma_value(args, sp, dt);
            sp(tags.call_close);
        }
        dt(m.content);
        model_open = !m.tool_calls.empty();
        if (!model_open) sp("<turn|>\n");
    }
    if (opt.add_generation_prompt) {
        if (!model_open) {
            sp("<|turn>model\n");
            if (!native_thinking) sp(thinking ? "<|channel>thought\n" : "<|channel>thought\n<channel|>");
        } else if (native_thinking && thinking && pending.empty()) {
            sp("<|channel>thought\n");
        }
        if (!thinking && wants_tool) {
            sp(std::string(tags.call_open) + "call:");
            if (opt.tool_choice_mode == "function") {
                dt(opt.tool_choice_name);
                sp("{");
            }
        }
    }
}

class GemmaArgsParser {
    std::string_view text_;
    size_t i_ = 0;

    static bool space(char c) { return c == ' ' || c == '\r' || c == '\n' || c == '\t'; }
    void skip() { while (i_ < text_.size() && space(text_[i_])) ++i_; }
    bool take(std::string_view token) {
        skip();
        if (!text_.substr(i_).starts_with(token)) return false;
        i_ += token.size();
        return true;
    }
    void expect(std::string_view token) {
        if (!take(token)) throw std::invalid_argument("malformed Gemma tool arguments");
    }
    std::string quoted() {
        const auto end = text_.find(gemma_quote, i_);
        if (end == std::string_view::npos) throw std::invalid_argument("unterminated Gemma tool string");
        std::string s(text_.substr(i_, end - i_));
        i_ = end + gemma_quote.size();
        return s;
    }
    static bool number(std::string_view v) {
        size_t i = 0;
        auto at = [&] { return i < v.size() ? v[i] : '\0'; };
        auto digits = [&] {
            size_t start = i;
            while (at() >= '0' && at() <= '9') ++i;
            return start != i;
        };
        if (at() == '-') ++i;
        if (at() == '0') ++i;
        else if (!digits()) return false;
        if (at() == '.') {
            ++i;
            if (!digits()) return false;
        }
        if (at() == 'e' || at() == 'E') {
            ++i;
            if (at() == '+' || at() == '-') ++i;
            if (!digits()) return false;
        }
        return i == v.size();
    }
    JsonVal value(int depth) {
        if (depth > 64) throw std::invalid_argument("Gemma tool arguments exceed nesting limit");
        JsonVal out;
        if (take("{")) {
            out.type = JsonVal::Object;
            if (take("}")) return out;
            do {
                std::string key;
                if (take(gemma_quote)) key = quoted();
                else {
                    size_t start = i_;
                    while (i_ < text_.size() && gemma_bare_name(text_.substr(i_, 1))) ++i_;
                    key = text_.substr(start, i_ - start);
                    if (key.empty()) throw std::invalid_argument("missing Gemma argument name");
                }
                expect(":");
                if (!out.obj.emplace(std::move(key), value(depth + 1)).second)
                    throw std::invalid_argument("duplicate Gemma argument name");
            } while (take(","));
            expect("}");
        } else if (take("[")) {
            out.type = JsonVal::Array;
            if (take("]")) return out;
            do { out.arr.push_back(value(depth + 1)); } while (take(","));
            expect("]");
        } else if (take(gemma_quote)) {
            out.type = JsonVal::String;
            out.str = quoted();
        } else {
            const size_t start = i_;
            while (i_ < text_.size() && !space(text_[i_]) && std::string_view(",}]").find(text_[i_]) == std::string_view::npos)
                ++i_;
            const auto part = text_.substr(start, i_ - start);
            if (part != "true" && part != "false" && part != "null" && !number(part))
                throw std::invalid_argument("invalid Gemma tool value");
            out = JsonParser::parse(part.data(), part.size());
            if (out.type == JsonVal::Number && !std::isfinite(out.num)) throw std::invalid_argument("nonfinite Gemma tool value");
        }
        return out;
    }

public:
    explicit GemmaArgsParser(std::string_view text) : text_(text) {}
    JsonVal parse() {
        JsonVal result = value(0);
        skip();
        if (result.type != JsonVal::Object || i_ != text_.size())
            throw std::invalid_argument("Gemma arguments must be a complete object");
        return result;
    }
};

inline bool parse_gemma_tool_call(std::string_view text, std::string& name, std::string& args) {
    while (!text.empty() && std::isspace((unsigned char)text.front())) text.remove_prefix(1);
    if (!text.starts_with("call:")) return false;
    text.remove_prefix(5);
    const auto start = text.find('{');
    if (start == std::string_view::npos || !gemma_bare_name(text.substr(0, start))) return false;
    try {
        args = json_stringify(GemmaArgsParser(text.substr(start)).parse());
        name = text.substr(0, start);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

inline size_t find_gemma_call_end(std::string_view text, std::string_view close) {
    bool quoted = false;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text.substr(i).starts_with(gemma_quote)) {
            quoted = !quoted;
            i += gemma_quote.size() - 1;
        } else if (!quoted && text.substr(i).starts_with(close)) return i;
    }
    return std::string_view::npos;
}

} // namespace xe2
