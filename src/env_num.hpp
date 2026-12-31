// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Strict readers for tuning environment variables (XE_*).
//
// Every reader here fails closed: an unset variable returns the caller's default, and anything that is not
// an unambiguous value for that knob stops startup with the variable name and the offending text. This
// replaces the atoi()/atof()/strtol() pattern, which silently accepted "" (0), " 1" (1), "1abc" (1),
// "0x10" (0) and "nan" (0.0), and the atoi()+clamp() pattern, which silently changed an out-of-range value
// into a valid one.
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace xe2 {

// What a variable that is *set but empty* means. Default: same as unset (the knob keeps its default).
// Error: stop startup. Use Error when an empty value can only come from `${VAR}` in a launcher that did
// not resolve, where silently keeping the default hides the misconfiguration.
enum class EmptyIs { Default, Error };

namespace env_detail {

inline std::string quote(const char* v) { return std::string("'") + (v ? v : "") + "'"; }

inline std::string range_text(double lo, double hi) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "[%g, %g]", lo, hi);
    return buf;
}

// strtoll()/strtod() skip leading whitespace and strtod() also accepts a hex float ("0x1p3"), so a
// full-consume check alone still lets " 7" and "0x10" through. Reject any character outside the decimal
// grammar first.
inline bool only_decimal_chars(const char* v, bool allow_exponent) {
    const char* allowed = allow_exponent ? "0123456789+-.eE" : "0123456789+-";
    for (const char* p = v; *p != '\0'; ++p) {
        if (std::strchr(allowed, *p) == nullptr) return false;
    }
    return true;
}

} // namespace env_detail

// Unset -> dflt. Otherwise the whole value must be a decimal integer inside [lo, hi]: plain digits with an
// optional leading '+'/'-' only, no padding, no hex, no unit suffix.
inline long long env_int(const char* name, long long dflt, long long lo, long long hi,
                         EmptyIs empty = EmptyIs::Default) {
    const char* v = std::getenv(name);
    if (v == nullptr || (v[0] == '\0' && empty == EmptyIs::Default)) return dflt;
    if (v[0] == '\0') {
        throw std::runtime_error("Fail-closed: " + std::string(name) + " is set but empty (expected an integer in [" +
                                 std::to_string(lo) + ", " + std::to_string(hi) + "] or unset)");
    }
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || errno == ERANGE || !env_detail::only_decimal_chars(v, false) ||
        parsed < lo || parsed > hi) {
        throw std::runtime_error("Fail-closed: " + std::string(name) + " must be an integer in [" +
                                 std::to_string(lo) + ", " + std::to_string(hi) + "] (got " +
                                 env_detail::quote(v) + ")");
    }
    return parsed;
}

// Unset -> dflt. Otherwise the whole value must be a finite number inside [lo, hi]. "nan", "inf", "1e400"
// and "8x" are rejected instead of becoming 0.0, inf, inf and 8.0.
inline double env_double(const char* name, double dflt, double lo, double hi,
                         EmptyIs empty = EmptyIs::Default) {
    const char* v = std::getenv(name);
    if (v == nullptr || (v[0] == '\0' && empty == EmptyIs::Default)) return dflt;
    if (v[0] == '\0') {
        throw std::runtime_error("Fail-closed: " + std::string(name) + " is set but empty (expected a number in " +
                                 env_detail::range_text(lo, hi) + " or unset)");
    }
    errno = 0;
    char* end = nullptr;
    const double parsed = std::strtod(v, &end);
    if (end == v || *end != '\0' || errno == ERANGE || !std::isfinite(parsed) ||
        !env_detail::only_decimal_chars(v, true) || parsed < lo || parsed > hi) {
        throw std::runtime_error("Fail-closed: " + std::string(name) + " must be a finite number in " +
                                 env_detail::range_text(lo, hi) + " (got " + env_detail::quote(v) + ")");
    }
    return parsed;
}

// Boolean switch with explicit default. Unset/"" -> dflt. Accepted spellings are 0/1, true/false, yes/no,
// on/off in any case; anything else (including " 1", "01", "enabled", "2") stops startup so a typo cannot
// silently flip a feature flag.
inline bool env_bool_default(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    const auto eq = [v](const char* lit) { return std::strcmp(v, lit) == 0; };
    if (eq("1") || eq("true") || eq("TRUE") || eq("True") || eq("yes") || eq("YES") || eq("Yes") ||
        eq("on") || eq("ON") || eq("On")) {
        return true;
    }
    if (eq("0") || eq("false") || eq("FALSE") || eq("False") || eq("no") || eq("NO") || eq("No") ||
        eq("off") || eq("OFF") || eq("Off")) {
        return false;
    }
    throw std::runtime_error("Fail-closed: " + std::string(name) +
                             " must be 0/1, true/false, yes/no or on/off (got " + env_detail::quote(v) + ")");
}

// Boolean switch defaulting to off (false).
inline bool env_bool(const char* name) {
    return env_bool_default(name, false);
}

// Strict 0/1 switch on an already-fetched value pointer (for unit-testable parsers).
inline bool env_01_value(const char* name, const char* v, bool dflt,
                         EmptyIs empty = EmptyIs::Default) {
    if (v == nullptr || (v[0] == '\0' && empty == EmptyIs::Default)) return dflt;
    if (std::strcmp(v, "0") == 0) return false;
    if (std::strcmp(v, "1") == 0) return true;
    throw std::runtime_error("Fail-closed: " + std::string(name) + " must be 0 or 1 (got " +
                             env_detail::quote(v) + ")");
}

// Strict 0/1 environment switch (rejects true/false/yes/no/on/off).
inline bool env_01(const char* name, bool dflt = false,
                   EmptyIs empty = EmptyIs::Default) {
    return env_01_value(name, std::getenv(name), dflt, empty);
}

// Non-empty string env reader for enum/path parsers that perform their own strict validation.
// Unset always returns nullptr. Empty values can be rejected for required secrets.
inline const char* env_str(const char* name, EmptyIs empty = EmptyIs::Default) {
    const char* v = std::getenv(name);
    if (!v || *v) return v;
    if (empty == EmptyIs::Error)
        throw std::runtime_error(std::string(name) + " is set but empty");
    return nullptr;
}

// Optional path/string env reader. Unset or empty -> empty std::string.
// Never constructs std::string from a null pointer: libstdc++ throws
// std::logic_error("basic_string: construction from null is not valid").
inline std::string env_string(const char* name) {
    const char* v = env_str(name);
    return v != nullptr ? std::string(v) : std::string();
}

} // namespace xe2
