// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Shared helpers for the protocol adapters (anthropic_api.hpp, responses_api.hpp).
//
// The adapters translate foreign wire formats into the OpenAI chat-completions body that the HTTP
// server already validates and renders, and translate the server's generation events (reasoning
// text, visible text, parsed tool calls, final stats) back into the foreign wire format. They hold
// no sockets and no engine state, so every function here is testable without a GPU.
#include "json_mini.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2::proto {

// Text substituted for media parts: every served model is text-only, and a placeholder keeps the
// rest of the turn usable instead of failing the whole request.
inline const char* kImageOmitted = "[image omitted: model is text-only]";
inline const char* kDocumentOmitted = "[document omitted: model is text-only]";

// One tool call produced by the model, already parsed into a JSON-object argument string.
struct ToolCallOut {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Token accounting reported by the engine for one request.
struct UsageCounts {
    int prompt_tokens = 0;     // every prompt token, cached or not
    int cached_tokens = 0;     // prompt tokens restored from the prefix cache (subset of prompt_tokens)
    int cache_creation_tokens = 0; // prompt tokens written into the cache at explicit breakpoints
    int completion_tokens = 0; // generated tokens, reasoning included
    int reasoning_tokens = 0;  // generated tokens that belong to the reasoning block (0 when unknown)
};

// ---- JsonVal builders ------------------------------------------------------------------------

inline JsonVal jv_null() { return JsonVal{}; }

inline JsonVal jv_str(const std::string& s) {
    JsonVal v;
    v.type = JsonVal::String;
    v.str = s;
    return v;
}

inline JsonVal jv_bool(bool b) {
    JsonVal v;
    v.type = JsonVal::Bool;
    v.b = b;
    return v;
}

inline JsonVal jv_int(int64_t n) {
    JsonVal v;
    v.type = JsonVal::Number;
    v.is_int = true;
    v.i64 = n;
    v.num = (double)n;
    return v;
}

inline JsonVal jv_obj() {
    JsonVal v;
    v.type = JsonVal::Object;
    return v;
}

inline JsonVal jv_arr() {
    JsonVal v;
    v.type = JsonVal::Array;
    return v;
}

inline const JsonVal* jget(const JsonVal& o, const char* key) {
    if (o.type != JsonVal::Object) return nullptr;
    auto it = o.obj.find(key);
    return it == o.obj.end() ? nullptr : &it->second;
}

inline bool jis_str(const JsonVal* v) { return v && v->type == JsonVal::String; }

inline std::string jget_str(const JsonVal& o, const char* key, const std::string& def = "") {
    const JsonVal* v = jget(o, key);
    return jis_str(v) ? v->str : def;
}

// ---- misc ------------------------------------------------------------------------------------

// FNV-1a 64-bit: a stable, dependency-free digest for deterministic placeholder signatures.
inline uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::string hex64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)v);
    return std::string(buf);
}

// Unique-enough object ids ("msg_…", "resp_…"): wall clock, a process counter and the address of a
// stack variable, hashed. Ids only need to be unique within a client session, never secret.
inline std::string make_id(const char* prefix) {
    static std::atomic<uint64_t> counter{1};
    const uint64_t n = counter.fetch_add(1);
    const uint64_t t = (uint64_t)std::chrono::system_clock::now().time_since_epoch().count();
    int marker = 0;
    std::string seed = std::to_string(t) + ":" + std::to_string(n) + ":" +
                       std::to_string((unsigned long long)(uintptr_t)&marker);
    return std::string(prefix) + hex64(fnv1a64(seed)) + hex64(n);
}

// One server-sent event with an explicit event name (Anthropic and Responses streams both use it).
inline std::string sse_event(const std::string& event, const std::string& data_json) {
    std::string out;
    out.reserve(event.size() + data_json.size() + 20);
    out += "event: ";
    out += event;
    out += "\ndata: ";
    out += data_json;
    out += "\n\n";
    return out;
}

inline bool is_all_ws(const std::string& s) {
    for (char c : s) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    }
    return true;
}

inline std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

inline std::string lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = (char)std::tolower((unsigned char)c);
    return out;
}

// Optional request-priority contract used by experimental multi-slot schedulers.
// Names are the stable public wire contract; numeric values are positive finite
// weights clamped to a bounded ratio so one malformed huge/tiny value cannot
// underflow every other lane in the allocator.  Null means omitted.
inline constexpr double kMinRequestPriorityWeight = 0.0625;
inline constexpr double kMaxRequestPriorityWeight = 16.0;

inline bool parse_priority_weight(const JsonVal& body, double& out, std::string& err) {
    out = 1.0;
    const JsonVal* v = jget(body, "x_priority");
    if (!v || v->type == JsonVal::Null) return true;
    const char* expected = "x_priority must be \"interactive\", \"high\", \"normal\", \"background\", \"low\", or a positive finite number";
    if (v->type == JsonVal::String) {
        const std::string s = lower_ascii(trim_ascii(v->str));
        if (s == "interactive" || s == "high") {
            out = 4.0;
            return true;
        }
        if (s == "normal") {
            out = 1.0;
            return true;
        }
        if (s == "background" || s == "low") {
            out = 0.25;
            return true;
        }
        err = expected;
        return false;
    }
    if (v->type != JsonVal::Number || !std::isfinite(v->num) || v->num <= 0.0) {
        err = expected;
        return false;
    }
    out = v->num < kMinRequestPriorityWeight ? kMinRequestPriorityWeight
          : v->num > kMaxRequestPriorityWeight ? kMaxRequestPriorityWeight
          : v->num;
    return true;
}

// Constant-time string equality for API key verification.
inline bool constant_time_equal(const std::string& a, const std::string& b) {
    unsigned char diff = (unsigned char)(a.size() != b.size());
    const size_t n = std::max(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const unsigned char ca = i < a.size() ? (unsigned char)a[i] : 0;
        const unsigned char cb = i < b.size() ? (unsigned char)b[i] : 0;
        diff |= (unsigned char)(ca ^ cb);
    }
    return diff == 0;
}

// Checks `Authorization: Bearer <key>` or `x-api-key: <key>` against a lowercased header map.
// Empty `api_key` means authentication is disabled.
inline bool is_authorized_headers(const std::unordered_map<std::string, std::string>& headers,
                                  const std::string& api_key) {
    if (api_key.empty()) return true;
    auto it = headers.find("authorization");
    if (it != headers.end()) {
        const std::string v = trim_ascii(it->second);
        if (v.size() > 7 && lower_ascii(v.substr(0, 6)) == "bearer" && (v[6] == ' ' || v[6] == '	')) {
            const std::string tok = trim_ascii(v.substr(7));
            if (!tok.empty() && constant_time_equal(tok, api_key)) return true;
        }
    }
    it = headers.find("x-api-key");
    if (it != headers.end() && constant_time_equal(trim_ascii(it->second), api_key)) return true;
    return false;
}

// Parses a duration string into seconds: "900", "30s", "15m", "2h", "1h30m", "0", "off", "never".
inline bool parse_duration_seconds(const std::string& raw, double& out_seconds, std::string& err) {
    const std::string s = lower_ascii(trim_ascii(raw));
    if (s.empty()) { err = "duration must not be empty"; return false; }
    if (s == "0" || s == "off" || s == "never" || s == "none") {
        out_seconds = 0.0;
        return true;
    }
    // Largest duration whose millisecond representation still fits in int64_t (idle-exit timers compute
    // seconds * 1000 and cast to long long). Rejecting anything above this also rejects +inf from segment overflow.
    constexpr double kMaxDurationSeconds = 9.0e15;
    // Plain numeric seconds (integer or decimal)
    {
        char* endp = nullptr;
        double v = std::strtod(s.c_str(), &endp);
        if (endp == s.c_str() + s.size()) {
            if (!std::isfinite(v) || v < 0.0) { err = "duration must be >= 0"; return false; }
            if (v > kMaxDurationSeconds) { err = "duration is too large"; return false; }
            out_seconds = v;
            return true;
        }
    }
    // Suffixed segments like "15m", "1h30m", "45s"
    size_t pos = 0;
    double total = 0.0;
    while (pos < s.size()) {
        size_t num_start = pos;
        bool has_digit = false;
        bool has_dot = false;
        while (pos < s.size()) {
            char c = s[pos];
            if (std::isdigit((unsigned char)c)) { has_digit = true; ++pos; }
            else if (c == '.' && !has_dot) { has_dot = true; ++pos; }
            else break;
        }
        if (!has_digit || pos >= s.size()) {
            err = "invalid duration '" + raw + "' (expected e.g. 900, 30s, 15m, 1h30m)";
            return false;
        }
        double val = std::strtod(s.substr(num_start, pos - num_start).c_str(), nullptr);
        if (!std::isfinite(val) || val < 0.0) { err = "invalid duration '" + raw + "'"; return false; }
        char unit = s[pos++];
        if (unit == 's') total += val;
        else if (unit == 'm') total += val * 60.0;
        else if (unit == 'h') total += val * 3600.0;
        else if (unit == 'd') total += val * 86400.0;
        else {
            err = "unknown duration unit '" + std::string(1, unit) + "' in '" + raw + "' (use s, m, h, or d)";
            return false;
        }
        if (!std::isfinite(total) || total > kMaxDurationSeconds) {
            err = "duration is too large";
            return false;
        }
    }
    out_seconds = total;
    return true;
}

} // namespace xe2::proto
