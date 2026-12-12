// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "tokenizer.hpp"
#include "gemma_tool_format.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace {

// UTF-8 decoding helper: advances idx, returns Unicode codepoint (or 0xFFFD on bad byte)
inline uint32_t utf8_next(const std::string& s, size_t& idx) {
    unsigned char b0 = (unsigned char)s[idx];
    if (b0 < 0x80) { ++idx; return b0; }
    if ((b0 & 0xE0) == 0xC0 && idx + 1 < s.size()) {
        uint32_t cp = ((b0 & 0x1F) << 6) | ((unsigned char)s[idx + 1] & 0x3F);
        idx += 2;
        return cp;
    }
    if ((b0 & 0xF0) == 0xE0 && idx + 2 < s.size()) {
        uint32_t cp = ((b0 & 0x0F) << 12)
                    | (((unsigned char)s[idx + 1] & 0x3F) << 6)
                    | ((unsigned char)s[idx + 2] & 0x3F);
        idx += 3;
        return cp;
    }
    if ((b0 & 0xF8) == 0xF0 && idx + 3 < s.size()) {
        uint32_t cp = ((b0 & 0x07) << 18)
                    | (((unsigned char)s[idx + 1] & 0x3F) << 12)
                    | (((unsigned char)s[idx + 2] & 0x3F) << 6)
                    | ((unsigned char)s[idx + 3] & 0x3F);
        idx += 4;
        return cp;
    }
    ++idx;
    return 0xFFFD;
}

inline size_t utf8_char_len(unsigned char b0) {
    if (b0 < 0x80) return 1;
    if ((b0 & 0xE0) == 0xC0) return 2;
    if ((b0 & 0xF0) == 0xE0) return 3;
    if ((b0 & 0xF8) == 0xF0) return 4;
    return 1;
}

inline bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f'
        || cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A)
        || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

inline bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true; // Arabic-Indic
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true; // Fullwidth digits
    return false;
}

inline bool is_unicode_mark(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F)
        || (cp >= 0x1AB0 && cp <= 0x1AFF)
        || (cp >= 0x1DC0 && cp <= 0x1DFF)
        || (cp >= 0x20D0 && cp <= 0x20FF)
        || (cp >= 0xFE20 && cp <= 0xFE2F);
}

inline bool is_unicode_upper(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) return true;
    if (cp >= 0x0391 && cp <= 0x03AB) return true; // Greek upper
    if (cp >= 0x0400 && cp <= 0x042F) return true; // Cyrillic upper
    return false;
}

inline bool is_unicode_lower(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return true;
    if (cp == 0x00DF || (cp >= 0x00E0 && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x00FF)) return true;
    if (cp >= 0x03B1 && cp <= 0x03CB) return true; // Greek lower
    if (cp >= 0x0430 && cp <= 0x045F) return true; // Cyrillic lower
    return false;
}

inline bool is_unicode_letter(uint32_t cp) {
    if (is_unicode_upper(cp) || is_unicode_lower(cp)) return true;
    if (cp >= 0x0100 && cp <= 0x024F) return true; // Latin Extended
    if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek/Cyrillic ext
    if (cp >= 0x0590 && cp <= 0x06FF) return true; // Hebrew/Arabic
    if (cp >= 0x0900 && cp <= 0x0D7F) return true; // Indic
    if (cp >= 0x1E00 && cp <= 0x1EFF) return true; // Latin Extended Additional
    if (cp >= 0x3040 && cp <= 0x30FF) return true; // Hiragana/Katakana
    if (cp >= 0x3400 && cp <= 0x9FFF) return true; // CJK Unified Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true; // CJK Ext
    return false;
}

// Fast streaming JSON reader specifically for tokenizer.json so we don't allocate
// a massive JsonVal tree for 262K vocab + 515K merges.
class FastJsonScanner {
public:
    FastJsonScanner(const char* s, size_t n) : s_(s), n_(n), p_(0) {}

    void skip_ws() {
        while (p_ < n_ && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
    }
    char peek() { skip_ws(); return p_ < n_ ? s_[p_] : '\0'; }
    void expect(char c) {
        if (peek() != c) throw std::runtime_error(std::string("tokenizer.json expected ") + c);
        ++p_;
    }

    static uint32_t hex4(const char* ptr) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = ptr[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else throw std::runtime_error("tokenizer.json bad hex");
        }
        return v;
    }

    std::string read_string() {
        expect('"');
        std::string out;
        while (p_ < n_ && s_[p_] != '"') {
            if (s_[p_] == '\\') {
                ++p_;
                if (p_ >= n_) throw std::runtime_error("tokenizer.json unterminated escape");
                char c = s_[p_++];
                switch (c) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > n_) throw std::runtime_error("tokenizer.json bad \\u");
                        uint32_t cp = hex4(s_ + p_);
                        p_ += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 6 <= n_ && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                            uint32_t lo = hex4(s_ + p_ + 2);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                p_ += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
                            cp = 0xFFFD;
                        }
                        json_append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(c); break;
                }
            } else {
                const char* start = s_ + p_;
                while (p_ < n_ && s_[p_] != '"' && s_[p_] != '\\') ++p_;
                out.append(start, (s_ + p_) - start);
            }
        }
        expect('"');
        return out;
    }

    int64_t read_int() {
        skip_ws();
        size_t start = p_;
        if (p_ < n_ && s_[p_] == '-') ++p_;
        while (p_ < n_ && std::isdigit((unsigned char)s_[p_])) ++p_;
        if (p_ == start) throw std::runtime_error("tokenizer.json expected int");
        return std::strtoll(std::string(s_ + start, p_ - start).c_str(), nullptr, 10);
    }

    bool read_bool() {
        skip_ws();
        if (p_ + 4 <= n_ && std::memcmp(s_ + p_, "true", 4) == 0) { p_ += 4; return true; }
        if (p_ + 5 <= n_ && std::memcmp(s_ + p_, "false", 5) == 0) { p_ += 5; return false; }
        throw std::runtime_error("tokenizer.json expected bool");
    }

    // Returns raw JSON slice [start, end) of next value (for small sections like pre_tokenizer/decoder)
    std::string read_raw_value() {
        skip_ws();
        size_t start = p_;
        skip_value();
        return std::string(s_ + start, p_ - start);
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            ++p_;
            while (p_ < n_ && s_[p_] != '"') {
                if (s_[p_] == '\\') p_ += 2;
                else ++p_;
            }
            if (p_ < n_) ++p_;
            return;
        }
        if (c == '{' || c == '[') {
            char open = c, close = (c == '{') ? '}' : ']';
            int depth = 1;
            ++p_;
            while (p_ < n_ && depth > 0) {
                char ch = s_[p_++];
                if (ch == '"') {
                    while (p_ < n_ && s_[p_] != '"') {
                        if (s_[p_] == '\\') p_ += 2;
                        else ++p_;
                    }
                    if (p_ < n_) ++p_;
                } else if (ch == open) ++depth;
                else if (ch == close) --depth;
            }
            return;
        }
        while (p_ < n_ && s_[p_] != ',' && s_[p_] != '}' && s_[p_] != ']' && !std::isspace((unsigned char)s_[p_])) ++p_;
    }

private:
    const char* s_;
    size_t n_, p_;
};

// Match English contractions (?i:'s|'t|'re|'ve|'m|'ll|'d) at s[pos]
size_t match_contraction(const std::string& s, size_t pos) {
    if (pos + 1 >= s.size() || s[pos] != '\'') return 0;
    char c1 = (char)std::tolower((unsigned char)s[pos + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < s.size()) {
        char c2 = (char)std::tolower((unsigned char)s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

// Qwen2 regex pre-tokenizer:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> pretokenize_qwen2(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        // 1. Contraction
        if (size_t clen = match_contraction(s, i)) {
            out.push_back(s.substr(i, clen));
            i += clen;
            continue;
        }
        size_t p = i;
        uint32_t cp = utf8_next(s, p);

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_unicode_letter(cp) || is_unicode_mark(cp)) {
            while (p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (is_unicode_letter(ncp) || is_unicode_mark(ncp)) p = np;
                else break;
            }
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }
        if (cp != '\r' && cp != '\n' && !is_unicode_number(cp) && p < n) {
            size_t np = p;
            uint32_t ncp = utf8_next(s, np);
            if (is_unicode_letter(ncp) || is_unicode_mark(ncp)) {
                p = np;
                while (p < n) {
                    size_t np2 = p;
                    uint32_t ncp2 = utf8_next(s, np2);
                    if (is_unicode_letter(ncp2) || is_unicode_mark(ncp2)) p = np2;
                    else break;
                }
                out.push_back(s.substr(i, p - i));
                i = p;
                continue;
            }
        }

        // 3. \p{N} (single digit)
        if (is_unicode_number(cp)) {
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        auto is_punct_other = [](uint32_t c) {
            return !is_unicode_space(c) && !is_unicode_letter(c) && !is_unicode_mark(c) && !is_unicode_number(c);
        };
        if (is_punct_other(cp) || (cp == ' ' && p < n && [&]() {
            size_t tmp = p;
            return is_punct_other(utf8_next(s, tmp));
        }())) {
            if (cp == ' ') utf8_next(s, p);
            while (p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (is_punct_other(ncp)) p = np;
                else break;
            }
            while (p < n && (s[p] == '\r' || s[p] == '\n')) ++p;
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // 5/6/7. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_space(cp)) {
            // Collect maximal whitespace run
            size_t ws_end = p;
            size_t last_nl_end = (cp == '\r' || cp == '\n') ? p : 0;
            while (ws_end < n) {
                size_t np = ws_end;
                uint32_t ncp = utf8_next(s, np);
                if (!is_unicode_space(ncp)) break;
                ws_end = np;
                if (ncp == '\r' || ncp == '\n') last_nl_end = ws_end;
            }
            if (last_nl_end > 0) {
                // \s*[\r\n]+
                out.push_back(s.substr(i, last_nl_end - i));
                i = last_nl_end;
                continue;
            }
            // No newline in whitespace run. If followed by non-space and >1 space char,
            // \s+(?!\S) leaves the LAST space char for the next token!
            if (ws_end < n && ws_end > p) {
                // Find start of last space char in [i, ws_end)
                size_t prev = i, cur = i;
                while (cur < ws_end) {
                    prev = cur;
                    utf8_next(s, cur);
                }
                if (prev > i) {
                    out.push_back(s.substr(i, prev - i));
                    i = prev;
                    continue;
                }
            }
            out.push_back(s.substr(i, ws_end - i));
            i = ws_end;
            continue;
        }

        // Fallback single codepoint
        out.push_back(s.substr(i, p - i));
        i = p;
    }
    return out;
}

// o200k_base regex pre-tokenizer (Inkling-2-Mini):
// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | \p{N}{1,3}
// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string> pretokenize_o200k(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0, n = s.size();
    auto is_word_char = [&](uint32_t c) { return is_unicode_letter(c) || is_unicode_mark(c); };

    auto try_match_word = [&](size_t start) -> size_t {
        size_t p = start;
        uint32_t c0 = utf8_next(s, p);
        size_t body_start = start;
        if (!is_unicode_letter(c0) && !is_unicode_number(c0) && c0 != '\r' && c0 != '\n') {
            if (p >= n) return 0;
            size_t tp = p;
            uint32_t c1 = utf8_next(s, tp);
            if (!is_word_char(c1)) return 0;
            body_start = p;
        } else if (!is_word_char(c0)) {
            return 0;
        }
        // Alt 1: [Lu|Lo|M]*[Ll|Lo|M]+
        // Alt 2: [Lu|Lo|M]+[Ll|Lo|M]*
        // Note: in both alternatives, once we enter lower-only letters, an uppercase letter stops the token!
        size_t cur = body_start;
        bool saw_upper_or_other = false;
        bool saw_lower = false;
        while (cur < n) {
            size_t np = cur;
            uint32_t c = utf8_next(s, np);
            if (!is_word_char(c)) break;
            if (is_unicode_upper(c)) {
                if (saw_lower) break; // camelCase split!
                saw_upper_or_other = true;
            } else if (is_unicode_lower(c)) {
                saw_lower = true;
            } else {
                // Lo / Lm / M — compatible with both
                if (!saw_lower) saw_upper_or_other = true;
            }
            cur = np;
        }
        if (cur == body_start && !saw_upper_or_other && !saw_lower) return 0;
        // Optional contraction suffix
        if (size_t clen = match_contraction(s, cur)) cur += clen;
        return cur - start;
    };

    while (i < n) {
        if (size_t wlen = try_match_word(i)) {
            out.push_back(s.substr(i, wlen));
            i += wlen;
            continue;
        }
        size_t p = i;
        uint32_t cp = utf8_next(s, p);

        // \p{N}{1,3}
        if (is_unicode_number(cp)) {
            int cnt = 1;
            while (cnt < 3 && p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (!is_unicode_number(ncp)) break;
                p = np;
                ++cnt;
            }
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n/]*
        auto is_punct_other = [](uint32_t c) {
            return !is_unicode_space(c) && !is_unicode_letter(c) && !is_unicode_number(c);
        };
        if (is_punct_other(cp) || (cp == ' ' && p < n && [&]() {
            size_t tmp = p;
            return is_punct_other(utf8_next(s, tmp));
        }())) {
            if (cp == ' ') utf8_next(s, p);
            while (p < n) {
                size_t np = p;
                uint32_t ncp = utf8_next(s, np);
                if (is_punct_other(ncp)) p = np;
                else break;
            }
            while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
            out.push_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // Whitespace
        if (is_unicode_space(cp)) {
            size_t ws_end = p;
            size_t last_nl_end = (cp == '\r' || cp == '\n') ? p : 0;
            while (ws_end < n) {
                size_t np = ws_end;
                uint32_t ncp = utf8_next(s, np);
                if (!is_unicode_space(ncp)) break;
                ws_end = np;
                if (ncp == '\r' || ncp == '\n') last_nl_end = ws_end;
            }
            if (last_nl_end > 0) {
                out.push_back(s.substr(i, last_nl_end - i));
                i = last_nl_end;
                continue;
            }
            if (ws_end < n && ws_end > p) {
                size_t prev = i, cur = i;
                while (cur < ws_end) {
                    prev = cur;
                    utf8_next(s, cur);
                }
                if (prev > i) {
                    out.push_back(s.substr(i, prev - i));
                    i = prev;
                    continue;
                }
            }
            out.push_back(s.substr(i, ws_end - i));
            i = ws_end;
            continue;
        }

        out.push_back(s.substr(i, p - i));
        i = p;
    }
    return out;
}

// Python str.strip() semantics (the reference templates trim with it): Unicode whitespace, not just ASCII.
inline bool is_py_space(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

inline std::string py_strip(const std::string& s) {
    size_t i = 0, end = 0, k = 0;
    while (k < s.size()) {
        size_t j = k;
        uint32_t cp = utf8_next(s, j);
        if (!is_py_space(cp)) end = j;
        k = j;
    }
    while (i < end) {
        size_t j = i;
        uint32_t cp = utf8_next(s, j);
        if (!is_py_space(cp)) break;
        i = j;
    }
    return s.substr(i, end - i);
}

} // namespace

void Tokenizer::init_byte_level_tables() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t extra = 256;
    cp_to_byte_.clear();
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? (uint32_t)b : extra++;
        std::string u;
        json_append_utf8(u, cp);
        byte_to_utf8_[b] = std::move(u);
        cp_to_byte_[cp] = (uint8_t)b;
    }
}

bool Tokenizer::load(const std::string& model_dir) {
    init_byte_level_tables();
    gemma4_native_thinking_ = false;
    std::ifstream config_file(model_dir + "/config.json");
    if (config_file) {
        JsonVal config;
        const std::string text{std::istreambuf_iterator<char>(config_file), std::istreambuf_iterator<char>()};
        if (JsonParser::try_parse_strict(text, config)) {
            const auto& text_config = config.has("text_config") ? config.at("text_config") : config;
            gemma4_native_thinking_ = text_config.has("model_type") && text_config.at("model_type").as_str() == "gemma4_text" &&
                                      text_config.has("hidden_size_per_layer_input") &&
                                      text_config.at("hidden_size_per_layer_input").as_int(0) > 0;
        }
    }
    std::string path = model_dir + "/tokenizer.json";
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        path = model_dir + "/tokenizer-compat/tokenizer.json";
        f.open(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
    }
    size_t fsz = (size_t)f.tellg();
    f.seekg(0);
    std::string buf(fsz, '\0');
    if (!f.read(buf.data(), (std::streamsize)fsz)) return false;

    std::string normalizer_raw, pretok_raw, decoder_raw;
    std::vector<std::pair<std::string, std::string>> raw_merges;
    int32_t max_id = -1;

    vocab_.clear();
    merges_.clear();
    special_ids_.clear();
    added_tokens_.clear();
    for (auto& v : added_by_first_byte_) v.clear();

    FastJsonScanner sc(buf.data(), buf.size());
    sc.expect('{');
    while (sc.peek() != '}') {
        std::string key = sc.read_string();
        sc.expect(':');
        if (key == "normalizer") {
            normalizer_raw = sc.read_raw_value();
        } else if (key == "pre_tokenizer") {
            pretok_raw = sc.read_raw_value();
        } else if (key == "decoder") {
            decoder_raw = sc.read_raw_value();
        } else if (key == "added_tokens") {
            sc.expect('[');
            while (sc.peek() != ']') {
                sc.expect('{');
                AddedToken at;
                while (sc.peek() != '}') {
                    std::string ak = sc.read_string();
                    sc.expect(':');
                    if (ak == "id") at.id = (int32_t)sc.read_int();
                    else if (ak == "content") at.content = sc.read_string();
                    else if (ak == "special") at.special = sc.read_bool();
                    else if (ak == "lstrip") at.lstrip = sc.read_bool();
                    else if (ak == "rstrip") at.rstrip = sc.read_bool();
                    else sc.skip_value();
                    if (sc.peek() == ',') sc.expect(',');
                }
                sc.expect('}');
                if (at.id >= 0 && !at.content.empty()) {
                    max_id = std::max(max_id, at.id);
                    if (at.special) special_ids_.insert(at.id);
                    added_tokens_.push_back(std::move(at));
                }
                if (sc.peek() == ',') sc.expect(',');
            }
            sc.expect(']');
        } else if (key == "model") {
            sc.expect('{');
            while (sc.peek() != '}') {
                std::string mk = sc.read_string();
                sc.expect(':');
                if (mk == "byte_fallback") {
                    if (sc.peek() == 't' || sc.peek() == 'f') byte_fallback_ = sc.read_bool();
                    else sc.skip_value();
                } else if (mk == "vocab") {
                    vocab_.reserve(262144);
                    sc.expect('{');
                    while (sc.peek() != '}') {
                        std::string tok = sc.read_string();
                        sc.expect(':');
                        int32_t id = (int32_t)sc.read_int();
                        max_id = std::max(max_id, id);
                        vocab_.emplace(std::move(tok), id);
                        if (sc.peek() == ',') sc.expect(',');
                    }
                    sc.expect('}');
                } else if (mk == "merges") {
                    raw_merges.reserve(524288);
                    sc.expect('[');
                    while (sc.peek() != ']') {
                        if (sc.peek() == '[') {
                            sc.expect('[');
                            std::string a = sc.read_string();
                            sc.expect(',');
                            std::string b = sc.read_string();
                            sc.expect(']');
                            raw_merges.emplace_back(std::move(a), std::move(b));
                        } else if (sc.peek() == '"') {
                            std::string pair = sc.read_string();
                            size_t sp = pair.find(' ');
                            if (sp != std::string::npos) {
                                raw_merges.emplace_back(pair.substr(0, sp), pair.substr(sp + 1));
                            }
                        } else {
                            sc.skip_value();
                        }
                        if (sc.peek() == ',') sc.expect(',');
                    }
                    sc.expect(']');
                } else {
                    sc.skip_value();
                }
                if (sc.peek() == ',') sc.expect(',');
            }
            sc.expect('}');
        } else {
            sc.skip_value();
        }
        if (sc.peek() == ',') sc.expect(',');
    }

    if (max_id < 0 || vocab_.empty()) return false;
    id_to_token_.assign((size_t)max_id + 1, "");
    for (const auto& kv : vocab_) {
        if (kv.second >= 0 && (size_t)kv.second < id_to_token_.size()) {
            id_to_token_[(size_t)kv.second] = kv.first;
        }
    }
    for (const auto& at : added_tokens_) {
        if (at.id >= 0 && (size_t)at.id < id_to_token_.size()) {
            id_to_token_[(size_t)at.id] = at.content;
        }
        vocab_[at.content] = at.id;
    }

    // Build merge rank table keyed by (id_a << 32) | id_b
    merges_.reserve(raw_merges.size() * 2);
    for (uint32_t rank = 0; rank < (uint32_t)raw_merges.size(); ++rank) {
        auto ita = vocab_.find(raw_merges[rank].first);
        auto itb = vocab_.find(raw_merges[rank].second);
        if (ita != vocab_.end() && itb != vocab_.end()) {
            uint64_t k = ((uint64_t)(uint32_t)ita->second << 32) | (uint32_t)itb->second;
            merges_.emplace(k, rank);
        }
    }

    // Sort added_tokens longest-first and index by first byte
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) { return a.content.size() > b.content.size(); });
    for (size_t i = 0; i < added_tokens_.size(); ++i) {
        unsigned char b0 = (unsigned char)added_tokens_[i].content[0];
        added_by_first_byte_[b0].push_back(i);
    }

    // Auto-detect tokenization mode from normalizer / pre_tokenizer / decoder
    if (pretok_raw.find("\"Metaspace\"") != std::string::npos) {
        mode_ = Mode::MetaspaceFirst;
    } else if (normalizer_raw.find("\\u2581") != std::string::npos || normalizer_raw.find("\xE2\x96\x81") != std::string::npos) {
        mode_ = Mode::ReplaceSpace;
    } else if (pretok_raw.find("\\p{N}{1,3}") != std::string::npos || pretok_raw.find("p{Lu}") != std::string::npos) {
        mode_ = Mode::ByteLevelO200k;
    } else {
        mode_ = Mode::ByteLevelQwen2;
    }
    strip_leading_space_ = (decoder_raw.find("\"Strip\"") != std::string::npos);

    // Optional bos_id lookup
    for (const char* cand : {"<bos>", "<s>", "<|begin_of_text|>"}) {
        auto it = vocab_.find(cand);
        if (it != vocab_.end()) { bos_id_ = it->second; break; }
    }

    loaded_ = true;
    return true;
}

bool Tokenizer::is_special_token(int32_t id) const {
    return special_ids_.count(id) > 0;
}

int32_t Tokenizer::token_to_id(const std::string& tok) const {
    auto it = vocab_.find(tok);
    return it != vocab_.end() ? it->second : -1;
}

void Tokenizer::bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    // Fast path: whole piece already in vocab (common for single tokens!)
    // Note: Only safe if no higher-priority sub-merge contradicts it? Actually in BPE,
    // we must run merges from characters/codepoints to be 100% exact!
    struct Node {
        int32_t id;
        int prev;
        int next;
        bool alive;
    };
    std::vector<Node> nodes;
    nodes.reserve(piece.size());

    size_t idx = 0;
    while (idx < piece.size()) {
        size_t start = idx;
        utf8_next(piece, idx);
        std::string ch = piece.substr(start, idx - start);
        auto it = vocab_.find(ch);
        if (it != vocab_.end()) {
            int pos = (int)nodes.size();
            nodes.push_back({it->second, pos - 1, pos + 1, true});
        } else if (byte_fallback_) {
            for (size_t b = start; b < idx; ++b) {
                char hex[8];
                std::snprintf(hex, sizeof(hex), "<0x%02X>", (unsigned char)piece[b]);
                auto bit = vocab_.find(hex);
                int32_t bid = (bit != vocab_.end()) ? bit->second : 0;
                int pos = (int)nodes.size();
                nodes.push_back({bid, pos - 1, pos + 1, true});
            }
        }
    }
    if (nodes.empty()) return;
    nodes.back().next = -1;
    if (nodes.size() == 1) {
        out.push_back(nodes[0].id);
        return;
    }

    struct Cand {
        uint32_t rank;
        int pos;
        int32_t id_a;
        int32_t id_b;
        bool operator>(const Cand& o) const {
            if (rank != o.rank) return rank > o.rank;
            return pos > o.pos;
        }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

    auto push_pair = [&](int a) {
        int b = nodes[a].next;
        if (b < 0) return;
        uint64_t k = ((uint64_t)(uint32_t)nodes[a].id << 32) | (uint32_t)nodes[b].id;
        auto it = merges_.find(k);
        if (it != merges_.end()) {
            pq.push({it->second, a, nodes[a].id, nodes[b].id});
        }
    };

    for (int i = 0; i < (int)nodes.size(); ++i) push_pair(i);

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        int a = c.pos;
        if (!nodes[a].alive || nodes[a].id != c.id_a) continue;
        int b = nodes[a].next;
        if (b < 0 || !nodes[b].alive || nodes[b].id != c.id_b) continue;

        std::string merged = id_to_token_[(size_t)nodes[a].id] + id_to_token_[(size_t)nodes[b].id];
        auto mit = vocab_.find(merged);
        if (mit == vocab_.end()) continue;

        nodes[a].id = mit->second;
        int nxt = nodes[b].next;
        nodes[a].next = nxt;
        if (nxt >= 0) nodes[nxt].prev = a;
        nodes[b].alive = false;

        if (nodes[a].prev >= 0) push_pair(nodes[a].prev);
        if (nodes[a].next >= 0) push_pair(a);
    }

    for (int i = 0; i >= 0; i = nodes[i].next) {
        if (nodes[i].alive) out.push_back(nodes[i].id);
    }
}

void Tokenizer::encode_segment_bytelevel(const std::string& seg, std::vector<int32_t>& out) const {
    auto pieces = (mode_ == Mode::ByteLevelO200k) ? pretokenize_o200k(seg) : pretokenize_qwen2(seg);
    for (const auto& pc : pieces) {
        std::string bl;
        bl.reserve(pc.size() * 2);
        for (unsigned char b : pc) bl += byte_to_utf8_[b];
        bpe_encode_piece(bl, out);
    }
}

void Tokenizer::encode_segment_metaspace(const std::string& seg, bool prepend_space, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    static const std::string kMeta = "\xE2\x96\x81"; // U+2581 '▁'
    std::string norm;
    norm.reserve(seg.size() + 16);
    if (prepend_space && !(seg.size() >= 3 && seg.compare(0, 3, kMeta) == 0) && seg[0] != ' ') {
        norm += kMeta;
    }
    for (char c : seg) {
        if (c == ' ') norm += kMeta;
        else norm.push_back(c);
    }
    bpe_encode_piece(norm, out);
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos, bool allow_special) const {
    std::vector<int32_t> out;
    if (!loaded_) return out;
    if (add_bos && bos_id_ >= 0) out.push_back(bos_id_);

    size_t pos = 0;
    size_t seg_start = 0;
    size_t n = text.size();

    auto flush_seg = [&](size_t from, size_t to) {
        if (from >= to) return;
        std::string seg = text.substr(from, to - from);
        if (mode_ == Mode::ByteLevelQwen2 || mode_ == Mode::ByteLevelO200k) {
            encode_segment_bytelevel(seg, out);
        } else if (mode_ == Mode::MetaspaceFirst) {
            encode_segment_metaspace(seg, /*prepend_space=*/(from == 0), out);
        } else {
            // ReplaceSpace (Gemma-4): replace ' ' -> '▁', no prepend
            encode_segment_metaspace(seg, /*prepend_space=*/false, out);
        }
    };

    if (!allow_special) {
        flush_seg(0, n);
        return out;
    }
    while (pos < n) {
        unsigned char b0 = (unsigned char)text[pos];
        const auto& cands = added_by_first_byte_[b0];
        int matched_idx = -1;
        for (size_t idx : cands) {
            const auto& at = added_tokens_[idx];
            if (pos + at.content.size() <= n &&
                std::memcmp(text.data() + pos, at.content.data(), at.content.size()) == 0) {
                matched_idx = (int)idx;
                break;
            }
        }
        if (matched_idx >= 0) {
            const auto& at = added_tokens_[(size_t)matched_idx];
            size_t seg_end = pos;
            if (at.lstrip) {
                while (seg_end > seg_start && std::isspace((unsigned char)text[seg_end - 1])) --seg_end;
            }
            flush_seg(seg_start, seg_end);
            out.push_back(at.id);
            pos += at.content.size();
            if (at.rstrip) {
                while (pos < n && std::isspace((unsigned char)text[pos])) ++pos;
            }
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    flush_seg(seg_start, n);
    return out;
}

std::string Tokenizer::decode_token_bytes(int32_t id, bool skip_special) const {
    if (id < 0 || (size_t)id >= id_to_token_.size()) return "";
    if (skip_special && special_ids_.count(id) > 0) return "";
    const std::string& tok = id_to_token_[(size_t)id];
    if (tok.empty()) return "";
    // Special tokens (when skip_special==false) emit verbatim
    if (special_ids_.count(id) > 0) return tok;

    if (mode_ == Mode::ByteLevelQwen2 || mode_ == Mode::ByteLevelO200k) {
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            size_t start = i;
            uint32_t cp = utf8_next(tok, i);
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) {
                out.push_back((char)it->second);
            } else {
                out.append(tok, start, i - start);
            }
        }
        return out;
    }

    // Metaspace / ReplaceSpace with optional <0xNN> byte_fallback
    if (byte_fallback_ && tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
        auto hex1 = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return -1;
        };
        int hi = hex1(tok[3]), lo = hex1(tok[4]);
        if (hi >= 0 && lo >= 0) {
            return std::string(1, (char)((hi << 4) | lo));
        }
    }
    static const std::string kMeta = "\xE2\x96\x81";
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        if (i + 3 <= tok.size() && std::memcmp(tok.data() + i, kMeta.data(), 3) == 0) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(tok[i++]);
        }
    }
    return out;
}

std::string Tokenizer::decode_token_raw(int32_t id, bool skip_special) const {
    return decode_token_bytes(id, skip_special);
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += decode_token_bytes(id, skip_special);
    if (strip_leading_space_ && !out.empty() && out[0] == ' ') out.erase(0, 1);
    return out;
}

std::string Tokenizer::StreamDecoder::push(int32_t id) {
    std::string chunk = tok_.decode_token_bytes(id, skip_special_);
    if (chunk.empty()) return "";
    pending_bytes_ += chunk;
    if (strip_initial_space_ && !first_emitted_ && tok_.strip_leading_space_ && !pending_bytes_.empty() && pending_bytes_[0] == ' ') {
        pending_bytes_.erase(0, 1);
    }
    if (pending_bytes_.empty()) return "";

    static const char kRepl[4] = "\xEF\xBF\xBD"; // U+FFFD
    std::string ready;
    size_t i = 0;
    size_t n = pending_bytes_.size();
    while (i < n) {
        unsigned char b0 = (unsigned char)pending_bytes_[i];
        if (b0 < 0x80) {
            ready.push_back((char)b0);
            ++i;
            continue;
        }
        size_t need = 0;
        if (b0 >= 0xC2 && b0 <= 0xDF) need = 2;
        else if (b0 >= 0xE0 && b0 <= 0xEF) need = 3;
        else if (b0 >= 0xF0 && b0 <= 0xF4) need = 4;
        else {
            // Invalid lead byte (0x80..0xC1, 0xF5..0xFF)
            ready.append(kRepl, 3);
            ++i;
            continue;
        }
        if (i + need > n) {
            // Check already-present continuation bytes before holding
            bool bad = false;
            for (size_t k = 1; i + k < n; ++k) {
                if (((unsigned char)pending_bytes_[i + k] & 0xC0) != 0x80) { bad = true; break; }
            }
            if (bad) {
                ready.append(kRepl, 3);
                ++i;
                continue;
            }
            break; // genuinely incomplete trailing multi-byte sequence — hold!
        }
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            if (((unsigned char)pending_bytes_[i + k] & 0xC0) != 0x80) { ok = false; break; }
        }
        if (ok) {
            unsigned char b1 = (unsigned char)pending_bytes_[i + 1];
            if (need == 3 && ((b0 == 0xE0 && b1 < 0xA0) || (b0 == 0xED && b1 >= 0xA0))) ok = false; // overlong / surrogate
            if (need == 4 && ((b0 == 0xF0 && b1 < 0x90) || (b0 == 0xF4 && b1 >= 0x90))) ok = false; // overlong / >U+10FFFF
        }
        if (ok) {
            ready.append(pending_bytes_, i, need);
            i += need;
        } else {
            ready.append(kRepl, 3);
            ++i;
        }
    }
    pending_bytes_.erase(0, i);
    if (!ready.empty()) first_emitted_ = true;
    return ready;
}

std::string Tokenizer::StreamDecoder::finish() {
    if (pending_bytes_.empty()) return "";
    // Any remaining bytes are a truncated multi-byte UTF-8 sequence -> emit single U+FFFD
    pending_bytes_.clear();
    return std::string("\xEF\xBF\xBD", 3);
}

// Fixed first system sentence of the Qwen3.5 / Qwen3-Next template while thinking is enabled.
static const char* kQwen35XHighSentence =
    "Reasoning effort is set to xhigh. Please think carefully through the task, "
    "validate key assumptions, consider plausible alternatives, and prioritize "
    "correctness, consistency, and clarity in the final answer.";

bool Tokenizer::is_supported_role(const std::string& role) {
    return role == "system" || role == "user" || role == "assistant" || role == "tool" || role == "developer";
}

bool Tokenizer::supports_tool_calling(const std::string& model_family) const {
    // nemotron_h: the template's tool block and <tool_call> XML are not rendered yet (refused, fail-closed).
    if (model_family == "inkling2_loop" || model_family == "inkling2" || model_family == "nemotron_h") return false;
    return model_family == "gemma4" || model_family == "qwen4_moe" || model_family == "qwen4_moe_text" || model_family == "qwen4_exp" || model_family == "qwen4_exp_text" ||
           model_family == "qwen4" || model_family == "qwen3_5" || model_family == "qwen3_5_text" ||
           model_family == "qwen3_next" || token_to_id("<|im_start|>") >= 0;
}

void Tokenizer::build_chat_spans(const std::string& model_family, const std::vector<ChatMessage>& messages,
                                 const ChatTemplateOptions& opt, std::vector<ChatSpan>& spans) const {
    std::vector<const ChatMessage*> image_msgs;
    render_chat_spans(model_family, messages, opt, spans, image_msgs);
    // The vision encoder pairs images with <|image_pad|> runs by count; an image the template dropped
    // would surface later as an M-RoPE alignment failure, after the image was already decoded.
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        const bool has_image = std::ranges::any_of(m.parts, [](const ChatContentPart& p) {
            return p.kind == ChatContentPart::Kind::Image;
        });
        if (has_image && std::ranges::find(image_msgs, &m) == image_msgs.end()) {
            throw std::invalid_argument("messages[" + std::to_string(i) + "]: image content is not supported in '" +
                                        m.role + "' messages for model family '" + model_family + "'");
        }
    }
}

void Tokenizer::render_chat_spans(const std::string& model_family, const std::vector<ChatMessage>& messages,
                                  const ChatTemplateOptions& opt, std::vector<ChatSpan>& spans,
                                  std::vector<const ChatMessage*>& image_msgs) const {
    const bool thinking = opt.enable_thinking && opt.effort != ThinkEffort::Off;
    const bool add_gen = opt.add_generation_prompt;
    spans.clear();
    // sp(): template-owned text, control tokens allowed. dt(): request text, control tokens disabled.
    auto sp = [&](std::string s) { if (!s.empty()) spans.push_back({std::move(s), true, -1, 0}); };
    auto dt = [&](const std::string& s) { if (!s.empty()) spans.push_back({s, false, -1, 0}); };
    auto emit_qwen4_content = [&](const ChatMessage& msg) {
        if (msg.parts.empty()) {
            dt(msg.content);
            return;
        }
        image_msgs.push_back(&msg);
        const int32_t vs_id = token_to_id("<|vision_start|>");
        const int32_t im_id = token_to_id("<|image_pad|>");
        const int32_t ve_id = token_to_id("<|vision_end|>");
        for (const auto& part : msg.parts) {
            if (part.kind == ChatContentPart::Kind::Text) {
                dt(part.text);
            } else if (part.kind == ChatContentPart::Kind::Image) {
                if (vs_id >= 0 && im_id >= 0 && ve_id >= 0) {
                    spans.push_back({"<|vision_start|>", true, vs_id, 1});
                    if (part.num_image_tokens > 0) {
                        spans.push_back({"<|image_pad|>", true, im_id, part.num_image_tokens});
                    }
                    spans.push_back({"<|vision_end|>", true, ve_id, 1});
                } else {
                    sp("<|vision_start|>");
                    for (int k = 0; k < part.num_image_tokens; ++k) sp("<|image_pad|>");
                    sp("<|vision_end|>");
                }
            }
        }
    };

    if (!supports_tool_calling(model_family) && (!opt.tools_json.empty() ||
        std::ranges::any_of(messages, [](const auto& m) { return m.role == "tool" || !m.tool_calls.empty(); }))) {
        throw std::invalid_argument("tool calling is unavailable for model family '" + model_family + "'");
    }
    if (model_family == "inkling2_loop" || model_family == "inkling2") {
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") {
                sp("<|message_system|><|content_text|>");
                dt(m.content);
                sp("<|end_message|>");
            }
        }
        const char* effort = !thinking ? "0.0" : opt.effort == ThinkEffort::Low ? "0.3" :
                             opt.effort == ThinkEffort::XHigh ? "1.0" : "0.9";
        sp(std::string("<|message_system|><|content_text|>Thinking effort level: ") + effort + "<|end_message|>");
        for (const auto& m : messages) {
            if (m.role == "user") {
                sp("<|message_user|><|content_text|>");
                dt(m.content);
                sp("<|end_message|>");
            } else if (m.role == "assistant") {
                sp("<|message_model|><|content_text|>");
                dt(m.content);
                sp("<|end_message|>");
            }
        }
        return;
    }

    if (model_family == "gemma4") {
        const auto tags = token_to_id("<|tool_call>") < 0 && token_to_id("<|call>") >= 0
            ? xe2::GemmaToolTags{"<|call>", "<call|>", "<|response>", "<response|>"}
            : xe2::GemmaToolTags{};
        xe2::render_gemma_chat(messages, opt, tags, thinking, sp, dt, gemma4_native_thinking_);
        return;
    }

    auto append_tool_choice_note = [&](std::string& dst) {
        if (opt.tool_choice_mode == "required") {
            dst += "\n\nYou MUST call at least one of the provided functions in your response.";
        } else if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
            dst += "\n\nYou MUST call the function named \"" + opt.tool_choice_name + "\" in your response.";
        }
    };

    if (model_family == "qwen4_moe" || model_family == "qwen4_moe_text" || model_family == "qwen4_exp" || model_family == "qwen4_exp_text" || model_family == "qwen4") {
        // Matches Qwen/Qwen4-35B-A3B chat_template.jinja & encoding_qwen4.py byte-for-byte
        const char* effort_word = !thinking ? "off"
                               : (opt.effort == ThinkEffort::Low)   ? "low"
                               : (opt.effort == ThinkEffort::XHigh) ? "xhigh"
                                                                    : "high";
        sp("<|im_start|>system\n");
        dt(std::string("Reasoning effort is set to ") + effort_word + ".");
        if (!opt.tools_json.empty()) {
            sp("\n\n");
            sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (const auto& tj : opt.tools_json) {
                dt(tj);
                sp("\n");
            }
            sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
            sp("<tool_call>\n");
            dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
            sp("</tool_call>");
            std::string choice_note;
            append_tool_choice_note(choice_note);
            dt(choice_note);
        }
        sp("<|im_end|>\n");

        // Reorder consecutive role=="tool" runs to match the preceding assistant.tool_calls[].id
        // order when every explicit tool_call_id resolves (matches chat_template.jinja lines 127-174).
        std::vector<const ChatMessage*> ordered;
        ordered.reserve(messages.size());
        std::vector<std::string> last_call_ids;
        struct PendingTool { int pos; const ChatMessage* msg; };
        std::vector<PendingTool> pending;
        bool unresolved = false;
        auto flush_pending = [&]() {
            if (pending.empty()) return;
            if (!unresolved) {
                std::stable_sort(pending.begin(), pending.end(),
                                 [](const PendingTool& a, const PendingTool& b) { return a.pos < b.pos; });
            }
            for (const auto& item : pending) ordered.push_back(item.msg);
            pending.clear();
            unresolved = false;
        };
        for (const auto& m : messages) {
            if (m.role != "tool") {
                flush_pending();
                if (m.role == "assistant") {
                    last_call_ids.clear();
                    for (const auto& tc : m.tool_calls) {
                        if (!tc.id.empty()) last_call_ids.push_back(tc.id);
                    }
                }
                ordered.push_back(&m);
            } else {
                int match_pos = -1;
                if (!m.tool_call_id.empty()) {
                    for (size_t ci = 0; ci < last_call_ids.size(); ++ci) {
                        if (last_call_ids[ci] == m.tool_call_id) {
                            match_pos = (int)ci;
                            break;
                        }
                    }
                }
                if (match_pos < 0) unresolved = true;
                pending.push_back({match_pos, &m});
            }
        }
        flush_pending();

        int last_user = -1;
        if (!opt.preserve_thinking) {
            for (size_t i = 0; i < ordered.size(); ++i) {
                if (ordered[i]->role == "user") last_user = (int)i;
            }
        }
        for (size_t i = 0; i < ordered.size(); ++i) {
            const auto& m = *ordered[i];
            if (m.role == "assistant") {
                // Assistant turn is "<think>{reasoning}</think>{content}{tool_calls}"; prior-turn
                // reasoning is dropped only with preserve_thinking=false (kept from last user turn on).
                sp("<|im_start|>assistant\n<think>");
                if (opt.preserve_thinking || (int)i >= last_user) dt(py_strip(m.reasoning));
                sp("</think>");
                dt(py_strip(m.content));
                for (const auto& tc : m.tool_calls) {
                    sp("<tool_call>\n");
                    std::string body = "<function=" + tc.name + ">\n";
                    JsonVal args;
                    if (!tc.arguments_json.empty() &&
                        JsonParser::try_parse_strict(tc.arguments_json, args) &&
                        args.type == JsonVal::Object) {
                        for (const auto& kv : args.obj) {
                            body += "<parameter=" + kv.first + ">\n";
                            body += (kv.second.type == JsonVal::String) ? kv.second.str : json_stringify_py(kv.second);
                            body += "\n</parameter>\n";
                        }
                    }
                    body += "</function>\n";
                    dt(body);
                    sp("</tool_call>");
                }
            } else if (m.role == "tool") {
                sp("<|im_start|>tool\n");
                emit_qwen4_content(m);
                sp("\n");
            } else {
                std::string role = (m.role == "developer") ? "system" : m.role;
                sp("<|im_start|>" + role + "\n");
                emit_qwen4_content(m);
            }
            sp("<|im_end|>\n");
        }
        if (add_gen) {
            sp("<|im_start|>assistant\n<think>");
            if (!thinking) {
                sp("</think>");
                if (!opt.tools_json.empty()) {
                    if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
                        sp("<tool_call>\n");
                        dt("<function=" + opt.tool_choice_name + ">\n");
                    } else if (opt.tool_choice_mode == "required") {
                        sp("<tool_call>\n");
                    }
                }
            }
        }
        return;
    }

    auto emit_chatml_tools_block = [&](bool need_leading_gap) {
        if (opt.tools_json.empty()) return;
        std::string block = need_leading_gap ? "\n\n" : "";
        block += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto& tj : opt.tools_json) {
            block += tj;
            block.push_back('\n');
        }
        block += "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n";
        dt(block);
        const bool has_tc_tok = (token_to_id("<tool_call>") >= 0 && token_to_id("</tool_call>") >= 0);
        if (has_tc_tok) {
            sp("<tool_call>");
            dt("\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n");
            sp("</tool_call>");
        } else {
            dt("<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        }
        std::string choice_note;
        append_tool_choice_note(choice_note);
        dt(choice_note);
    };

    auto emit_chatml_assistant_calls = [&](const ChatMessage& m) {
        const bool has_tc_tok = (token_to_id("<tool_call>") >= 0 && token_to_id("</tool_call>") >= 0);
        bool first_call = true;
        for (const auto& tc : m.tool_calls) {
            if (!m.content.empty() || !first_call) dt("\n");
            first_call = false;
            std::string json_call = "{\"name\":" + json_escape(tc.name) +
                                    ",\"arguments\":" + (tc.arguments_json.empty() ? "{}" : tc.arguments_json) + "}";
            if (has_tc_tok) {
                sp("<tool_call>");
                dt("\n" + json_call + "\n");
                sp("</tool_call>");
            } else {
                dt("<tool_call>\n" + json_call + "\n</tool_call>");
            }
        }
    };

    auto emit_chatml_tool_turn = [&](const ChatMessage& m) {
        const bool has_tr_tok = (token_to_id("<tool_response>") >= 0 && token_to_id("</tool_response>") >= 0);
        sp("<|im_start|>user\n");
        if (has_tr_tok) {
            sp("<tool_response>");
            dt("\n" + m.content + "\n");
            sp("</tool_response>");
        } else {
            dt("<tool_response>\n" + m.content + "\n</tool_response>");
        }
        sp("<|im_end|>\n");
    };

    if (model_family == "qwen3_5" || model_family == "qwen3_5_text" || model_family == "qwen3_next") {
        std::vector<const ChatMessage*> sys;
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") sys.push_back(&m);
        }
        bool any_sys_text = false;
        for (const auto* m : sys) any_sys_text = any_sys_text || !m->content.empty();
        const bool fixed = thinking;
        const bool has_tools = !opt.tools_json.empty();
        if (fixed || any_sys_text || has_tools) {
            sp("<|im_start|>system\n");
            if (fixed) sp(kQwen35XHighSentence);
            if (fixed && any_sys_text) sp("\n\n");
            bool joined_nonempty = false;
            for (const auto* m : sys) {
                if (joined_nonempty) sp("\n\n");
                dt(m->content);
                joined_nonempty = joined_nonempty || !m->content.empty();
            }
            if (has_tools) emit_chatml_tools_block(fixed || joined_nonempty);
            sp("<|im_end|>\n");
        }
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") continue;
            if (m.role == "tool") {
                emit_chatml_tool_turn(m);
                continue;
            }
            sp("<|im_start|>" + m.role + "\n");
            dt(m.content);
            if (m.role == "assistant" && !m.tool_calls.empty()) emit_chatml_assistant_calls(m);
            sp("<|im_end|>\n");
        }
        if (add_gen) {
            sp("<|im_start|>assistant\n");
            sp(thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
            if (!thinking && !opt.tools_json.empty()) {
                const bool has_tc_tok = (token_to_id("<tool_call>") >= 0 && token_to_id("</tool_call>") >= 0);
                if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
                    if (has_tc_tok) sp("<tool_call>\n"); else dt("<tool_call>\n");
                    dt("{\"name\": " + json_escape(opt.tool_choice_name) + ", \"arguments\": ");
                } else if (opt.tool_choice_mode == "required") {
                    if (has_tc_tok) sp("<tool_call>\n"); else dt("<tool_call>\n");
                }
            }
        }
        return;
    }

    if (model_family == "nemotron_h") {
        // NemotronH chat_template.jinja (SHA-256 checked by nemotron_h_check_chat_template), no tools:
        // the system turn is always emitted (empty without a leading system message); assistant turns before the
        // last user turn keep only the text after </think> behind an empty "<think></think>"; the generation prompt
        // opens "<think>\n" (thinking) or closes "<think></think>".
        auto trim = [](const std::string& x) {
            const char* ws = " \t\n\r\f\v";
            const size_t b0 = x.find_first_not_of(ws);
            if (b0 == std::string::npos) return std::string();
            return x.substr(b0, x.find_last_not_of(ws) - b0 + 1);
        };
        // Assistant text: the reasoning tags are tokenizer added tokens, matched in the text as the template's
        // tokenizer does; everything between them is request data.
        auto emit_assistant = [&](const std::string& x) {
            size_t i = 0;
            while (i < x.size()) {
                const size_t a0 = x.find("<think>", i), a1 = x.find("</think>", i);
                const size_t at = std::min(a0, a1);
                if (at == std::string::npos) { dt(x.substr(i)); break; }
                dt(x.substr(i, at - i));
                sp(at == a1 ? "</think>" : "<think>");
                i = at + (at == a1 ? 8 : 7);
            }
        };
        size_t first = 0;
        std::string system_message;
        if (!messages.empty() && messages[0].role == "system") {
            system_message = messages[0].content;
            first = 1;
        }
        sp("<|im_start|>system\n");
        dt(system_message);
        sp("<|im_end|>\n");
        size_t last_user = std::string::npos;
        for (size_t i = first; i < messages.size(); ++i) if (messages[i].role == "user") last_user = i;
        for (size_t i = first; i < messages.size(); ++i) {
            const ChatMessage& m = messages[i];
            if (m.role == "assistant") {
                std::string content;
                if (!trim(m.reasoning).empty()) {
                    content = "<think>\n" + m.reasoning + "</think>" + m.content;
                } else {
                    content = m.content;
                    if (content.find("<think>") == std::string::npos && content.find("</think>") == std::string::npos) {
                        content = "<think></think>" + content;
                    }
                }
                if (last_user != std::string::npos && i < last_user) {
                    const size_t open = content.find("<think>"), close = content.rfind("</think>");
                    if (open != std::string::npos && close != std::string::npos) {
                        content = "<think></think>" + content.substr(close + 8);
                    }
                }
                sp("<|im_start|>assistant\n");
                emit_assistant(trim(content));
                sp("<|im_end|>\n");
            } else {
                sp("<|im_start|>" + m.role + "\n");
                dt(m.content);
                sp("<|im_end|>\n");
            }
        }
        if (add_gen) sp(thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>");
        return;
    }

    // Generic Llama / Qwen2 / Qwen3 / Nanbeige / Mistral
    if (token_to_id("<|im_start|>") >= 0) {
        bool has_sys = false;
        for (const auto& m : messages) if (m.role == "system" || m.role == "developer") has_sys = true;
        if (!has_sys) {
            if (token_to_id("直聘") >= 0 || !opt.tools_json.empty()) {
                sp("<|im_start|>system\n");
                bool has_prefix = false;
                if (token_to_id("直聘") >= 0) {
                    dt("你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。");
                    has_prefix = true;
                }
                emit_chatml_tools_block(has_prefix);
                sp("<|im_end|>\n");
            }
        }
        bool tools_injected = !has_sys;
        for (const auto& m : messages) {
            if (m.role == "tool") {
                emit_chatml_tool_turn(m);
                continue;
            }
            std::string role = (m.role == "developer") ? "system" : m.role;
            sp("<|im_start|>" + role + "\n");
            dt(m.content);
            if (role == "system" && !tools_injected && !opt.tools_json.empty()) {
                emit_chatml_tools_block(!m.content.empty());
                tools_injected = true;
            }
            if (m.role == "assistant" && !m.tool_calls.empty()) emit_chatml_assistant_calls(m);
            sp("<|im_end|>\n");
        }
        if (add_gen) {
            sp("<|im_start|>assistant\n");
            const bool opens_think = (token_to_id("<think>") >= 0) && thinking;
            if (token_to_id("<think>") >= 0) {
                if (thinking) sp("<think>\n");
                else if (model_family == "qwen3") sp("<think>\n\n</think>\n\n");
            }
            if (!opens_think && !opt.tools_json.empty()) {
                const bool has_tc_tok = (token_to_id("<tool_call>") >= 0 && token_to_id("</tool_call>") >= 0);
                if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
                    if (has_tc_tok) sp("<tool_call>\n"); else dt("<tool_call>\n");
                    dt("{\"name\": " + json_escape(opt.tool_choice_name) + ", \"arguments\": ");
                } else if (opt.tool_choice_mode == "required") {
                    if (has_tc_tok) sp("<tool_call>\n"); else dt("<tool_call>\n");
                }
            }
        }
        return;
    }

    if (token_to_id("<|start_header_id|>") >= 0) {
        sp("<|begin_of_text|>");
        for (const auto& m : messages) {
            sp("<|start_header_id|>" + m.role + "<|end_header_id|>\n\n");
            dt(m.content);
            sp("<|eot_id|>");
        }
        if (add_gen) sp("<|start_header_id|>assistant<|end_header_id|>\n\n");
        return;
    }

    // Plain fallback: no control tokens in the template, so role and content share one data span
    // (identical tokenization to the old flat render, control tokens still disabled).
    for (const auto& m : messages) {
        dt(m.role + ": " + m.content);
        sp("\n");
    }
    if (add_gen) sp("assistant: ");
}

PromptReasoning Tokenizer::prompt_reasoning(const std::string& model_family, const std::vector<int32_t>& ids,
                                            const std::string& tool_choice_prefill) const {
    const xe2::ReasoningBlock b = reasoning_block(model_family);
    if (b.open_id < 0 || b.close_id < 0) return PromptReasoning::None;
    const auto last = [&](int id) {
        for (size_t i = ids.size(); i-- > 0;)
            if (ids[i] == id) return (ptrdiff_t)i;
        return (ptrdiff_t)-1;
    };
    const ptrdiff_t open = last(b.open_id), close = last(b.close_id);
    if (open < 0) return PromptReasoning::None;
    // Text after the open token, up to `to`. Gemma-4's open tag goes on with a "thought\n" header in plain tokens.
    const auto after_open = [&](ptrdiff_t to) {
        return decode(std::vector<int32_t>(ids.begin() + open + 1, ids.begin() + to), /*skip_special=*/false);
    };
    std::string header;
    if (b.open_tail > 0) {
        const ReasoningSplitter tags(model_family, PromptReasoning::None);
        header = tags.start_tag().substr(decode_token_raw(b.open_id, false).size());
    }
    if (open > close) {
        // Every header token holds at least one byte, so header.size() tokens cover the header.
        const ptrdiff_t to = std::min((ptrdiff_t)ids.size(), open + 1 + (ptrdiff_t)header.size());
        return after_open(to).compare(0, header.size(), header) == 0 ? PromptReasoning::Open : PromptReasoning::Unknown;
    }
    // The last block is closed. It is the prompt's own empty block (thinking off) only when nothing but the header and
    // whitespace sits inside it and nothing but whitespace and the template's tool-choice prefill follows it. Anything
    // else after it (an answer, a tool call, another turn) makes it an earlier turn's block.
    static constexpr const char* kWs = " \t\r\n";
    const std::string inside = after_open(close);
    if (inside.compare(0, header.size(), header) != 0 || inside.find_first_not_of(kWs, header.size()) != std::string::npos)
        return PromptReasoning::None;
    const std::string after = decode(std::vector<int32_t>(ids.begin() + close + 1, ids.end()), /*skip_special=*/false);
    const size_t start = std::min(after.size(), after.find_first_not_of(kWs));
    return after.compare(start, std::string::npos, tool_choice_prefill) == 0 ? PromptReasoning::Closed
                                                                            : PromptReasoning::None;
}

xe2::ReasoningBlock Tokenizer::reasoning_block(const std::string& model_family) const {
    const ReasoningSplitter tags(model_family, PromptReasoning::None);
    xe2::ReasoningBlock b;
    b.close_id = token_to_id(tags.end_tag());
    if (model_family == "gemma4") {
        // "<|channel>thought\n": the control token, then the channel name the model writes after it. The model
        // may open a new thought block after one closed (ReasoningSplitter::push_gemma4).
        static const std::string kOpen = "<|channel>";
        b.open_id = token_to_id(kOpen);
        b.open_tail = (int)encode(tags.start_tag().substr(kOpen.size()), /*add_bos=*/false, /*allow_special=*/false).size();
        b.reopens = true;
    } else {
        b.open_id = token_to_id(tags.start_tag());
    }
    return b;
}

std::string Tokenizer::chat_tool_choice_prefill(const std::string& model_family, const ChatTemplateOptions& opt) const {
    if (!opt.add_generation_prompt || opt.tools_json.empty()) return "";
    // With thinking on the template opens a reasoning block (render_chat_spans), which the model closes before any call.
    if (opt.enable_thinking && opt.effort != ThinkEffort::Off && (model_family == "gemma4" || token_to_id("<think>") >= 0))
        return "";
    if (model_family == "gemma4" && (opt.tool_choice_mode == "required" || opt.tool_choice_mode == "function")) {
        if (opt.enable_thinking && opt.effort != ThinkEffort::Off) return "";
        const bool legacy = token_to_id("<|tool_call>") < 0 && token_to_id("<|call>") >= 0;
        std::string prefix = legacy ? "<|call>call:" : "<|tool_call>call:";
        if (opt.tool_choice_mode == "function") prefix += opt.tool_choice_name + "{";
        return prefix;
    }
    if (model_family == "qwen4_moe" || model_family == "qwen4_moe_text" || model_family == "qwen4_exp" || model_family == "qwen4_exp_text" || model_family == "qwen4") {
        if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
            return "<tool_call>\n<function=" + opt.tool_choice_name + ">\n";
        }
        if (opt.tool_choice_mode == "required") {
            return "<tool_call>\n";
        }
        return "";
    }
    if (model_family == "qwen3_5" || model_family == "qwen3_5_text" || model_family == "qwen3_next" ||
        token_to_id("<|im_start|>") >= 0) {
        if (opt.tool_choice_mode == "function" && !opt.tool_choice_name.empty()) {
            return "<tool_call>\n{\"name\": " + json_escape(opt.tool_choice_name) + ", \"arguments\": ";
        }
        if (opt.tool_choice_mode == "required") {
            return "<tool_call>\n";
        }
    }
    return "";
}

std::vector<size_t> Tokenizer::chat_image_message_order(const std::string& model_family,
                                                        const std::vector<ChatMessage>& messages,
                                                        const ChatTemplateOptions& opt) const {
    std::vector<ChatSpan> spans;
    std::vector<const ChatMessage*> image_msgs;
    render_chat_spans(model_family, messages, opt, spans, image_msgs);
    std::vector<size_t> order;
    for (const ChatMessage* m : image_msgs) {
        if (std::ranges::any_of(m->parts, [](const ChatContentPart& p) { return p.kind == ChatContentPart::Kind::Image; })) {
            order.push_back((size_t)(m - messages.data()));
        }
    }
    return order;
}

std::string Tokenizer::apply_chat_template(
    const std::string& model_family,
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    bool enable_thinking) const {
    ChatTemplateOptions opt;
    opt.add_generation_prompt = add_generation_prompt;
    opt.enable_thinking = enable_thinking;
    opt.effort = enable_thinking ? ThinkEffort::High : ThinkEffort::Off;
    return apply_chat_template(model_family, messages, opt);
}

std::string Tokenizer::apply_chat_template(
    const std::string& model_family,
    const std::vector<ChatMessage>& messages,
    const ChatTemplateOptions& opt) const {
    std::vector<ChatSpan> spans;
    build_chat_spans(model_family, messages, opt, spans);
    std::string out;
    for (const auto& s : spans) {
        if (s.direct_count > 1) {
            for (int k = 0; k < s.direct_count; ++k) out += s.text;
        } else {
            out += s.text;
        }
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode_chat(
    const std::string& model_family,
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    bool enable_thinking) const {
    ChatTemplateOptions opt;
    opt.add_generation_prompt = add_generation_prompt;
    opt.enable_thinking = enable_thinking;
    opt.effort = enable_thinking ? ThinkEffort::High : ThinkEffort::Off;
    return encode_chat(model_family, messages, opt);
}

std::vector<int32_t> Tokenizer::encode_chat(
    const std::string& model_family,
    const std::vector<ChatMessage>& messages,
    const ChatTemplateOptions& opt, ChatReuse* reuse) const {
    // Span-wise anti-injection encoding for every family: template scaffolding may use control
    // tokens, request text (content and reasoning) is always encoded as plain text.
    std::vector<ChatSpan> spans;
    build_chat_spans(model_family, messages, opt, spans);
    std::vector<int32_t> out;
    std::vector<size_t> ends;
    const auto* previous = reuse ? reuse->previous : nullptr;
    auto* capture = reuse ? reuse->capture : nullptr;
    size_t i = 0;
    if (capture) ends.reserve(spans.size());
    if (previous && previous->owner_ == this) {
        // Each span is encoded independently. Never cross a changed boundary
        // or compare just the text: scaffold and plain input have different rules.
        while (i < spans.size() && i < previous->spans_.size() && spans[i] == previous->spans_[i]) ++i;
        if (i) {
            out.insert(out.end(), previous->ids_.begin(), previous->ids_.begin() + previous->ends_[i - 1]);
            if (capture) ends.insert(ends.end(), previous->ends_.begin(), previous->ends_.begin() + i);
        }
    }
    if (reuse) reuse->reused_tokens = out.size();
    for (; i < spans.size(); ++i) {
        const auto& s = spans[i];
        if (s.direct_count > 0 && s.direct_token >= 0) {
            out.insert(out.end(), (size_t)s.direct_count, s.direct_token);
        } else {
            auto v = encode(s.text, /*add_bos=*/false, /*allow_special=*/s.scaffold);
            out.insert(out.end(), v.begin(), v.end());
        }
        if (capture) ends.push_back(out.size());
    }
    if (capture && out.size() <= reuse->capture_limit / sizeof(int32_t)) {
        capture->ids_ = out;
        capture->spans_ = std::move(spans);
        capture->ends_ = std::move(ends);
        capture->owner_ = this;
    }
    return out;
}

Tokenizer::ReasoningSplitter::ReasoningSplitter(const std::string& model_family, PromptReasoning prompt)
    : family_(model_family), in_thinking_(prompt == PromptReasoning::Open), hold_block_(prompt == PromptReasoning::Closed) {
    if (family_ == "gemma4") {
        start_tag_ = "<|channel>thought\n";
        end_tag_ = "<channel|>";
    } else if (family_ == "inkling2_loop" || family_ == "inkling2") {
        start_tag_ = "<|content_thinking|>";
        end_tag_ = "<|content_text|>";
    } else {
        start_tag_ = "<think>";
        end_tag_ = "</think>";
    }
}

namespace {

// Longest suffix of `text` that is also a prefix of `tag`. Partial control tags must stay buffered
// until the next decoded piece so neither half can leak into user-visible content.
size_t partial_tag_suffix(const std::string& text, const std::string& tag) {
    for (size_t k = std::min(text.size(), tag.size() - 1); k > 0; --k) {
        if (text.compare(text.size() - k, k, tag, 0, k) == 0) return k;
    }
    return 0;
}

} // namespace

// Gemma-4 thought channels are structural control tokens, not literal text. Unlike the Qwen/DeepSeek
// <think> contract, a later <|channel>thought block is a new reasoning block even after one has closed,
// and orphaned <channel|> markers (including empty repeated blocks) must never reach content.
ReasoningDelta Tokenizer::ReasoningSplitter::push_gemma4(int32_t id, const std::string& piece) {
    ReasoningDelta d;
    if (piece.empty()) return d;

    if (in_thinking_ && tool_call_id_ >= 0 && id == tool_call_id_) {
        std::string reasoning = std::move(hold_);
        hold_.clear();
        if (!hold_block_ || reasoning.find_first_not_of(" \t\r\n") != std::string::npos)
            d.reasoning = std::move(reasoning);
        d.content = piece;
        in_thinking_ = false;
        ended_by_tool_call_ = true;
        trim_nl_after_end_ = false;
        return d;
    }

    hold_ += piece;
    if (trim_nl_after_end_) {
        const size_t nz = hold_.find_first_not_of("\r\n");
        if (nz == std::string::npos) {
            hold_.clear();
            return d;
        }
        hold_.erase(0, nz);
        trim_nl_after_end_ = false;
    }

    for (;;) {
        if (!in_thinking_) {
            const size_t start = hold_.find(start_tag_);
            const size_t end = hold_.find(end_tag_);
            const size_t tag = std::min(start, end);
            const bool is_start = (start == tag);
            if (tag == std::string::npos) {
                const size_t keep = std::max(partial_tag_suffix(hold_, start_tag_), partial_tag_suffix(hold_, end_tag_));
                if (hold_.size() > keep) {
                    d.content += hold_.substr(0, hold_.size() - keep);
                    hold_.erase(0, hold_.size() - keep);
                }
                break;
            }
            if (tag > 0) {
                d.content += hold_.substr(0, tag);
                hold_.erase(0, tag);
            }
            if (is_start) {
                hold_.erase(0, start_tag_.size());
                in_thinking_ = true;
                continue;
            }
            // An unmatched close marker is structural noise (commonly an empty repeated block), not text.
            hold_.erase(0, end_tag_.size());
            continue;
        }

        const size_t end = hold_.find(end_tag_);
        if (end == std::string::npos) {
            if (!hold_block_) {
                const size_t keep = partial_tag_suffix(hold_, end_tag_);
                if (hold_.size() > keep) {
                    d.reasoning += hold_.substr(0, hold_.size() - keep);
                    hold_.erase(0, hold_.size() - keep);
                }
            }
            break;
        }
        const std::string reasoning = hold_.substr(0, end);
        if (!hold_block_ || reasoning.find_first_not_of(" \t\r\n") != std::string::npos)
            d.reasoning += reasoning;
        hold_.erase(0, end + end_tag_.size());
        in_thinking_ = false;
        const size_t nz = hold_.find_first_not_of("\r\n");
        if (nz == std::string::npos) {
            hold_.clear();
            trim_nl_after_end_ = true;
        } else {
            hold_.erase(0, nz);
        }
    }
    return d;
}

ReasoningDelta Tokenizer::ReasoningSplitter::push(int32_t id, const std::string& piece) {
    if (family_ == "gemma4") return push_gemma4(id, piece);
    ReasoningDelta d;
    if (piece.empty()) return d;
    if (seen_end_) {
        // The block already ended at a tool call; a close tag the model still emits is not content.
        if (ended_by_tool_call_ && piece == end_tag_) return d;
        if (trim_nl_after_end_) {
            size_t nz = 0;
            while (nz < piece.size() && (piece[nz] == '\n' || piece[nz] == '\r')) ++nz;
            if (nz < piece.size()) {
                trim_nl_after_end_ = false;
                d.content = piece.substr(nz);
            }
        } else {
            d.content = piece;
        }
        return d;
    }
    if (in_thinking_ && tool_call_id_ >= 0 && id == tool_call_id_) {
        // A tool call that starts inside the reasoning block ends it (#48). The token itself is content,
        // so the tool-call parser downstream receives the call instead of it staying in reasoning_content.
        std::string reasoning = std::move(hold_);
        hold_.clear();
        // A held block that was blank ("<think>\n\n") carries no reasoning.
        if (!hold_block_ || reasoning.find_first_not_of(" \t\r\n") != std::string::npos)
            d.reasoning = std::move(reasoning);
        d.content = piece;
        in_thinking_ = false;
        seen_end_ = true;
        ended_by_tool_call_ = true;
        return d;
    }
    const bool was_thinking = in_thinking_;
    const size_t prev_size = hold_.size();
    hold_ += piece;

    if (!in_thinking_) {
        size_t pos = hold_.find(start_tag_);
        if (pos != std::string::npos) {
            d.content += hold_.substr(0, pos);
            hold_.erase(0, pos + start_tag_.size());
            in_thinking_ = true;
        } else {
            // Check if hold_ ends with a prefix of start_tag_
            size_t keep = 0;
            for (size_t k = std::min(hold_.size(), start_tag_.size() - 1); k > 0; --k) {
                if (hold_.compare(hold_.size() - k, k, start_tag_, 0, k) == 0) { keep = k; break; }
            }
            if (hold_.size() > keep) {
                d.content += hold_.substr(0, hold_.size() - keep);
                hold_.erase(0, hold_.size() - keep);
            }
            return d;
        }
    }

    if (in_thinking_) {
        // Only the new piece, plus a partial tag just before it, can complete the end tag.
        const size_t from = (was_thinking && prev_size >= end_tag_.size()) ? prev_size - end_tag_.size() + 1 : 0;
        size_t pos = hold_.find(end_tag_, from);
        if (pos != std::string::npos) {
            std::string reasoning = hold_.substr(0, pos);
            // A held block that closed empty ("<think>\n\n</think>") carries no reasoning.
            if (!hold_block_ || reasoning.find_first_not_of(" \t\r\n") != std::string::npos) d.reasoning += reasoning;
            std::string after = hold_.substr(pos + end_tag_.size());
            size_t nz = 0;
            while (nz < after.size() && (after[nz] == '\n' || after[nz] == '\r')) ++nz;
            std::string rem = after.substr(nz);
            d.content += rem;
            hold_.clear();
            in_thinking_ = false;
            seen_end_ = true;
            trim_nl_after_end_ = rem.empty();
        } else if (!hold_block_) {
            size_t keep = 0;
            for (size_t k = std::min(hold_.size(), end_tag_.size() - 1); k > 0; --k) {
                if (hold_.compare(hold_.size() - k, k, end_tag_, 0, k) == 0) { keep = k; break; }
            }
            if (hold_.size() > keep) {
                d.reasoning += hold_.substr(0, hold_.size() - keep);
                hold_.erase(0, hold_.size() - keep);
            }
        }
    }
    return d;
}

ReasoningDelta Tokenizer::ReasoningSplitter::finish() {
    ReasoningDelta d;
    if (!hold_.empty()) {
        if (in_thinking_ && !hold_block_) {
            d.reasoning = std::move(hold_);
        } else if (in_thinking_) {
            // The model opened a block after the prompt closed reasoning and never closed it: with
            // reasoning off, this text is the answer.
            const size_t nz = hold_.find_first_not_of("\r\n");
            if (nz != std::string::npos) d.content = hold_.substr(nz);
        } else {
            d.content = std::move(hold_);
        }
        hold_.clear();
    }
    return d;
}
