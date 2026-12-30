// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xe2 {

struct MiniCPMO55ToolParamSchema {
    std::string type = "string"; // "string", "integer", "number", "boolean", "array", "object", "null"
    bool nullable = false;
    size_t max_length = std::string::npos; // JSON Schema counts Unicode scalar values.
};

struct MiniCPMO55ToolDefinition {
    std::string name;
    std::unordered_map<std::string, MiniCPMO55ToolParamSchema> properties;
    std::vector<std::string> required;
};

// A token boundary can split a UTF-8 sequence. Check only assembled
// strings before dispatch, including text decoded from XML entities.
inline bool minicpmo55_xml_text(const std::string& value, size_t max_length) {
    size_t chars = 0;
    for (size_t i = 0; i < value.size(); ) {
        unsigned char c = value[i++];
        if (++chars > max_length) return false;
        if (c < 0x80) {
            if (c < 32 && c != '\t' && c != '\r' && c != '\n') return false;
            continue;
        }
        if (c < 0xc2 || c > 0xf4) return false;
        size_t rest = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        if (rest > value.size() - i) return false;
        unsigned char second = value[i];
        if ((c == 0xe0 && second < 0xa0) || (c == 0xed && second >= 0xa0) ||
            (c == 0xf0 && second < 0x90) || (c == 0xf4 && second >= 0x90) ||
            (c == 0xef && second == 0xbf && static_cast<unsigned char>(value[i+1]) >= 0xbe)) return false;
        while (rest--) if ((value[i++] & 0xc0) != 0x80) return false;
    }
    return true;
}

// Parse OpenBMB minicpm4_xml tool call (fc_protocol.py:939-1011):
//   <function name="fn"><param name="k">val</param></function>
// Supports double/single-quoted XML attributes, XML entities (&amp;, &lt;, &gt;, &quot;, &apos;,
// &#DEC;, &#xHEX;), <![CDATA[...]]>, self-closing <param name="k"/>, and optional schema-guided
// type casting + required/unknown parameter validation. Returns true on valid call; sets out_error on failure.
inline bool parse_minicpm4_xml_call_impl(
    const std::string& xml,
    std::string& out_name,
    std::string& out_args_json,
    std::string* out_error = nullptr,
    const std::unordered_map<std::string, MiniCPMO55ToolDefinition>* defs = nullptr) {
    out_name.clear();
    out_args_json = "{}";
    auto fail = [&](const std::string& msg) -> bool {
        out_name.clear();
        out_args_json = "{}";
        if (out_error) *out_error = msg;
        return false;
    };

    auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    auto skip_ws = [&](size_t& p) {
        while (p < xml.size() && is_ws(xml[p])) ++p;
    };
    auto append_utf8 = [](std::string& dst, uint32_t cp) -> bool {
        if (cp == 0 || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        if (cp < 0x80u) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return true;
    };
    auto unescape_xml = [&](const std::string& raw, std::string& out, std::string& err) -> bool {
        out.clear();
        out.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            if (raw[i] != '&') {
                out.push_back(raw[i]);
                continue;
            }
            const size_t semi = raw.find(';', i + 1);
            if (semi == std::string::npos) {
                err = "unterminated XML entity";
                return false;
            }
            const std::string ent = raw.substr(i + 1, semi - (i + 1));
            if (ent == "amp") out.push_back('&');
            else if (ent == "lt") out.push_back('<');
            else if (ent == "gt") out.push_back('>');
            else if (ent == "quot") out.push_back('"');
            else if (ent == "apos") out.push_back('\'');
            else if (ent.size() >= 2 && ent[0] == '#') {
                uint32_t cp = 0;
                const bool hex = (ent[1] == 'x' || ent[1] == 'X');
                const size_t start = hex ? 2u : 1u;
                if (start >= ent.size()) {
                    err = "empty numeric XML entity";
                    return false;
                }
                for (size_t j = start; j < ent.size(); ++j) {
                    const unsigned char ch = static_cast<unsigned char>(ent[j]);
                    uint32_t d = 0;
                    if (ch >= '0' && ch <= '9') d = ch - '0';
                    else if (hex && ch >= 'a' && ch <= 'f') d = 10u + (ch - 'a');
                    else if (hex && ch >= 'A' && ch <= 'F') d = 10u + (ch - 'A');
                    else {
                        err = "invalid numeric XML entity";
                        return false;
                    }
                    cp = cp * (hex ? 16u : 10u) + d;
                    if (cp > 0x10FFFFu) {
                        err = "XML codepoint out of range";
                        return false;
                    }
                }
                if (!append_utf8(out, cp)) {
                    err = "illegal XML character reference";
                    return false;
                }
            } else {
                err = "unknown XML entity &" + ent + ";";
                return false;
            }
            i = semi;
        }
        return true;
    };
    auto json_escape = [](const std::string& s) {
        std::string o = "\"";
        for (unsigned char c : s) {
            if (c == '"') o += "\\\"";
            else if (c == '\\') o += "\\\\";
            else if (c == '\b') o += "\\b";
            else if (c == '\f') o += "\\f";
            else if (c == '\n') o += "\\n";
            else if (c == '\r') o += "\\r";
            else if (c == '\t') o += "\\t";
            else if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                o += buf;
            } else {
                o.push_back(static_cast<char>(c));
            }
        }
        o.push_back('"');
        return o;
    };
    auto parse_open_tag = [&](size_t& p, const char* expected_tag, std::string& out_attr_name,
                              bool& self_closing, std::string& err) -> bool {
        const size_t tag_len = std::char_traits<char>::length(expected_tag);
        if (p >= xml.size() || xml[p] != '<') {
            err = std::string("expected <") + expected_tag + ">";
            return false;
        }
        ++p;
        if (xml.compare(p, tag_len, expected_tag) != 0) {
            err = std::string("expected <") + expected_tag + "> tag";
            return false;
        }
        p += tag_len;
        if (p >= xml.size() || (!is_ws(xml[p]) && xml[p] != '>' && xml[p] != '/')) {
            err = std::string("malformed <") + expected_tag + "> tag";
            return false;
        }
        bool got_name = false;
        self_closing = false;
        while (p < xml.size()) {
            skip_ws(p);
            if (p < xml.size() && xml[p] == '>') {
                ++p;
                break;
            }
            if (p + 1 < xml.size() && xml[p] == '/' && xml[p + 1] == '>') {
                self_closing = true;
                p += 2;
                break;
            }
            const size_t astart = p;
            while (p < xml.size() && !is_ws(xml[p]) && xml[p] != '=' && xml[p] != '>' && xml[p] != '/') ++p;
            const std::string aname = xml.substr(astart, p - astart);
            if (aname.empty()) {
                err = "empty attribute name";
                return false;
            }
            skip_ws(p);
            if (p >= xml.size() || xml[p] != '=') {
                err = "missing '=' in XML attribute";
                return false;
            }
            ++p;
            skip_ws(p);
            if (p >= xml.size() || (xml[p] != '"' && xml[p] != '\'')) {
                err = "XML attribute value must be quoted";
                return false;
            }
            const char q = xml[p++];
            const size_t vstart = p;
            while (p < xml.size() && xml[p] != q) ++p;
            if (p >= xml.size()) {
                err = "unterminated XML attribute quote";
                return false;
            }
            const std::string raw_val = xml.substr(vstart, p - vstart);
            ++p;
            std::string val;
            if (!unescape_xml(raw_val, val, err)) return false;
            if (aname == "name") {
                if (got_name) {
                    err = "duplicate name attribute";
                    return false;
                }
                out_attr_name = std::move(val);
                got_name = true;
            } else {
                err = "unexpected XML attribute '" + aname + "'";
                return false;
            }
        }
        if (!got_name || out_attr_name.empty()) {
            err = std::string("<") + expected_tag + "> is missing non-empty name attribute";
            return false;
        }
        return true;
    };
    auto cast_value_to_json = [&](const std::optional<std::string>& text_opt,
                                  const MiniCPMO55ToolParamSchema* schema,
                                  std::string& out_json,
                                  std::string& err) -> bool {
        if (!schema) {
            out_json = json_escape(text_opt.value_or(""));
            return true;
        }
        const std::string& t = schema->type;
        if (!text_opt.has_value()) {
            if (schema->nullable || t == "null") {
                out_json = "null";
                return true;
            }
            if (t == "string") {
                out_json = "\"\"";
                return true;
            }
            err = "empty <param> cannot cast to non-nullable type '" + t + "'";
            return false;
        }
        const std::string& s = *text_opt;
        if (s == "null" && (schema->nullable || t == "null")) {
            out_json = "null";
            return true;
        }
        if (t == "null") {
            err = "expected null literal";
            return false;
        }
        if (t == "string") {
            if (!minicpmo55_xml_text(s, schema->max_length)) {
                err = "invalid or oversized string parameter";
                return false;
            }
            out_json = json_escape(s);
            return true;
        }
        if (t == "boolean") {
            if (s == "true" || s == "false") {
                out_json = s;
                return true;
            }
            err = "expected boolean 'true' or 'false'";
            return false;
        }
        if (t == "integer") {
            if (s.empty()) { err = "empty integer"; return false; }
            size_t idx = (s[0] == '-' || s[0] == '+') ? 1u : 0u;
            if (idx >= s.size()) { err = "invalid integer"; return false; }
            for (; idx < s.size(); ++idx) {
                if (!std::isdigit(static_cast<unsigned char>(s[idx]))) {
                    err = "invalid integer literal '" + s + "'";
                    return false;
                }
            }
            char* endp = nullptr;
            errno = 0;
            const long long iv = std::strtoll(s.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0') {
                err = "integer out of range";
                return false;
            }
            out_json = std::to_string(iv);
            return true;
        }
        if (t == "number") {
            if (s.empty() || is_ws(s.front()) || is_ws(s.back())) {
                err = "invalid number literal";
                return false;
            }
            // The original literal is embedded verbatim in the result. A C
            // conversion also accepts non-JSON forms and stops at NUL.
            JsonVal number;
            if (s.find('\0') != std::string::npos || !JsonParser::try_parse_strict(s, number) ||
                number.type != JsonVal::Number || !std::isfinite(number.num)) {
                err = "invalid finite number literal";
                return false;
            }
            out_json = s;
            return true;
        }
        if (t == "array" || t == "object") {
            try {
                JsonVal parsed;
                if (s.find('\0') != std::string::npos || !JsonParser::try_parse_strict(s, parsed, true)) {
                    err = "invalid JSON for " + t + " parameter";
                    return false;
                }
                if ((t == "array" && parsed.type != JsonVal::Array) ||
                    (t == "object" && parsed.type != JsonVal::Object)) {
                    err = "JSON literal did not match expected type '" + t + "'";
                    return false;
                }
                out_json = s;
                return true;
            } catch (...) {
                err = "invalid JSON for " + t + " parameter";
                return false;
            }
        }
        err = "unsupported parameter schema type '" + t + "'";
        return false;
    };

    size_t pos = 0;
    skip_ws(pos);
    std::string err;
    bool fn_self_closing = false;
    if (!parse_open_tag(pos, "function", out_name, fn_self_closing, err)) {
        return fail(err);
    }

    const MiniCPMO55ToolDefinition* def = nullptr;
    if (defs != nullptr && !defs->empty()) {
        auto it = defs->find(out_name);
        if (it == defs->end()) {
            return fail("unknown tool function '" + out_name + "'");
        }
        def = &it->second;
    }

    std::vector<std::pair<std::string, std::string>> entries;
    std::unordered_set<std::string> seen_params;
    if (!fn_self_closing) {
        while (true) {
            skip_ws(pos);
            if (pos >= xml.size()) {
                return fail("unterminated <function> element");
            }
            if (xml.compare(pos, 11, "</function>") == 0) {
                pos += 11;
                break;
            }
            std::string pname;
            bool p_self_closing = false;
            if (!parse_open_tag(pos, "param", pname, p_self_closing, err)) {
                return fail(err);
            }
            if (!seen_params.insert(pname).second) {
                return fail("duplicate <param name=\"" + pname + "\">");
            }
            const MiniCPMO55ToolParamSchema* pschema = nullptr;
            if (def != nullptr) {
                auto pit = def->properties.find(pname);
                if (pit == def->properties.end()) {
                    return fail("unknown parameter '" + pname + "' for tool '" + out_name + "'");
                }
                pschema = &pit->second;
            }
            std::optional<std::string> text_opt;
            if (!p_self_closing) {
                std::string body;
                bool had_any_content = false;
                while (true) {
                    if (pos >= xml.size()) {
                        return fail("unterminated <param name=\"" + pname + "\">");
                    }
                    if (xml.compare(pos, 8, "</param>") == 0) {
                        pos += 8;
                        break;
                    }
                    if (xml.compare(pos, 9, "<![CDATA[") == 0) {
                        had_any_content = true;
                        const size_t cend = xml.find("]]>", pos + 9);
                        if (cend == std::string::npos) {
                            return fail("unterminated CDATA section in <param>");
                        }
                        body.append(xml, pos + 9, cend - (pos + 9));
                        pos = cend + 3;
                        continue;
                    }
                    if (xml[pos] == '<') {
                        return fail("unexpected nested XML tag inside <param>");
                    }
                    had_any_content = true;
                    const size_t next_lt = xml.find('<', pos);
                    if (next_lt == std::string::npos) {
                        return fail("unterminated <param name=\"" + pname + "\">");
                    }
                    std::string seg;
                    if (!unescape_xml(xml.substr(pos, next_lt - pos), seg, err)) {
                        return fail(err);
                    }
                    body += seg;
                    pos = next_lt;
                }
                if (had_any_content) {
                    text_opt = std::move(body);
                }
            }
            std::string val_json;
            if (!cast_value_to_json(text_opt, pschema, val_json, err)) {
                return fail("param '" + pname + "': " + err);
            }
            entries.emplace_back(std::move(pname), std::move(val_json));
        }
    }
    skip_ws(pos);
    if (pos != xml.size()) {
        return fail("trailing content after </function>");
    }
    if (def != nullptr) {
        for (const auto& req : def->required) {
            if (!seen_params.count(req)) {
                return fail("missing required parameter '" + req + "' for tool '" + out_name + "'");
            }
        }
    }
    out_args_json = "{";
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) out_args_json += ",";
        out_args_json += json_escape(entries[i].first) + ":" + entries[i].second;
    }
    out_args_json += "}";
    if (out_error) out_error->clear();
    return true;
}

inline bool validate_minicpmo55_show_note_args(const std::string& args_json, std::string& out_text) {
    try {
        const JsonVal v = JsonParser::parse(args_json);
        if (v.type != JsonVal::Object || v.obj.size() != 1 || !v.has("text") ||
            v.at("text").type != JsonVal::String) {
            return false;
        }
        const std::string& t = v.at("text").as_str();
        if (!minicpmo55_xml_text(t, 2000)) return false;
        out_text = t;
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace xe2
