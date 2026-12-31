// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit test for the strict XE_* environment readers (src/env_num.hpp).
//
// Before this header, the tuning knobs were read with atoi()/atof()/strtol(), which accept "" (0), " 1" (1),
// "1abc" (1), "0x10" (0) and "nan"/"inf" (0.0), and with atoi()+std::clamp(), which silently replaced an
// out-of-range value with a valid one. This test pins the strict contract: unset means default, anything else
// must be a complete, in-range value or startup stops.
//
// Build & run (no GPU, no Level Zero):
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_env_num_cpu.cpp -o /tmp/test_env_num_cpu
//   /tmp/test_env_num_cpu
#include "env_flag.hpp"
#include "env_num.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const std::string& label) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", label.c_str());
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", label.c_str());
    }
}

std::string set_var(const char* name, const char* value) {
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
    try {
        // The knob under test is selected by the caller through `name`, so exercise every reader on it.
        (void)xe2::env_int(name, 42, 0, 100);
        return "";
    } catch (const std::exception& e) {
        return e.what();
    } catch (...) {
        return "non-std exception";
    }
}

void test_int_unset_and_empty() {
    unsetenv("XE_TEST_I");
    check(xe2::env_int("XE_TEST_I", 42, 0, 100) == 42, "env_int: unset returns the default");
    setenv("XE_TEST_I", "", 1);
    check(xe2::env_int("XE_TEST_I", 42, 0, 100) == 42, "env_int: empty returns the default (EmptyIs::Default)");
    const std::string err = [&] {
        try {
            (void)xe2::env_int("XE_TEST_I", 42, 0, 100, xe2::EmptyIs::Error);
            return std::string();
        } catch (const std::exception& e) { return std::string(e.what()); }
    }();
    check(!err.empty(), "env_int: empty raises under EmptyIs::Error");
    unsetenv("XE_TEST_I");
}

void test_int_rejects_padding_hex_and_suffix() {
    for (const char* bad : {" 7", "7 ", "7x", "0x10", "07x", "1.5", "abc", "--1", "+", "-", "7 7", "1e3"}) {
        set_var("XE_TEST_I", bad);
        const std::string err = set_var("XE_TEST_I", bad);
        check(!err.empty(), std::string("env_int rejects '") + bad + "'");
        if (!err.empty()) std::printf("       -> %s\n", err.c_str());
    }
    unsetenv("XE_TEST_I");
}

void test_int_accepts_plain_and_range_boundaries() {
    set_var("XE_TEST_I", "0");
    check(xe2::env_int("XE_TEST_I", 42, 0, 100) == 0, "env_int accepts 0");
    setenv("XE_TEST_I", "100", 1);
    check(xe2::env_int("XE_TEST_I", 42, 0, 100) == 100, "env_int accepts the upper bound");
    setenv("XE_TEST_I", "-5", 1);
    check(xe2::env_int("XE_TEST_I", 42, -10, 100) == -5, "env_int accepts a negative value in range");
    set_var("XE_TEST_I", "101");
    check(!set_var("XE_TEST_I", "101").empty(), "env_int rejects above the upper bound (no silent clamp)");
    set_var("XE_TEST_I", "-1");
    check(!set_var("XE_TEST_I", "-1").empty(), "env_int rejects below the lower bound (no silent clamp)");
    set_var("XE_TEST_I", "99999999999999999999");
    check(!set_var("XE_TEST_I", "99999999999999999999").empty(), "env_int rejects an out-of-long-long value");
    unsetenv("XE_TEST_I");
}

void test_double_rejects_nan_inf_and_suffix() {
    for (const char* bad : {"nan", "NaN", "inf", "-inf", "1e400", "8x", " 8", "0x1p3", ""}) {
        set_var("XE_TEST_D", bad);
        const std::string err = [&] {
            try {
                (void)xe2::env_double("XE_TEST_D", 1.0, 0.0, 1024.0);
                return std::string();
            } catch (const std::exception& e) { return std::string(e.what()); }
        }();
        if (std::string(bad).empty()) {
            check(err.empty(), "env_double treats empty as unset");
        } else {
            check(!err.empty(), std::string("env_double rejects '") + bad + "'");
            if (!err.empty()) std::printf("       -> %s\n", err.c_str());
        }
    }
    unsetenv("XE_TEST_D");
}

void test_double_vram_cap_case() {
    // The XE_VRAM_CAP_GIB knob: 0 means "no cap", the value must stay inside uint64_t after * 1 GiB.
    unsetenv("XE_TEST_CAP");
    check(xe2::env_double("XE_TEST_CAP", 0.0, 0.0, 1048576.0, xe2::EmptyIs::Error) == 0.0,
          "vram cap: unset means no cap");
    setenv("XE_TEST_CAP", "8.5", 1);
    check(xe2::env_double("XE_TEST_CAP", 0.0, 0.0, 1048576.0, xe2::EmptyIs::Error) == 8.5,
          "vram cap: 8.5 is accepted");
    for (const char* bad : {"nan", "inf", "8x", "", "1e30"}) {
        setenv("XE_TEST_CAP", bad, 1);
        const std::string err = [&] {
            try {
                (void)xe2::env_double("XE_TEST_CAP", 0.0, 0.0, 1048576.0, xe2::EmptyIs::Error);
                return std::string();
            } catch (const std::exception& e) { return std::string(e.what()); }
        }();
        check(!err.empty(), std::string("vram cap rejects '") + bad + "' (pre-fix: silently uncapped)");
        if (!err.empty()) std::printf("       -> %s\n", err.c_str());
    }
    unsetenv("XE_TEST_CAP");
}

void test_env_str_and_env_string() {
    unsetenv("XE_TEST_S");
    check(xe2::env_str("XE_TEST_S") == nullptr, "env_str: unset returns nullptr");
    check(xe2::env_string("XE_TEST_S").empty(), "env_string: unset returns empty string");

    // Muse Glimmer serve used to do `std::string path = env_str("XE_RAM_NGRAM_PERSIST")`.
    // libstdc++ throws std::logic_error("basic_string: construction from null is not valid").
#if defined(__GLIBCXX__)
    bool threw_null = false;
    std::string thrown;
    try {
        const std::string boom = xe2::env_str("XE_TEST_S");
        (void)boom;
    } catch (const std::exception& e) {
        threw_null = true;
        thrown = e.what();
    }
    check(threw_null, "std::string(env_str(unset)) throws instead of producing a path");
    check(thrown.find("null") != std::string::npos,
          "null env_str construction reports a basic_string null error");
#endif

    bool env_string_threw = false;
    std::string persist;
    try {
        persist = xe2::env_string("XE_TEST_S");
    } catch (const std::exception&) {
        env_string_threw = true;
    }
    check(!env_string_threw && persist.empty(),
          "env_string(unset) never throws a basic_string null error");

    setenv("XE_TEST_S", "", 1);
    check(xe2::env_str("XE_TEST_S") == nullptr, "env_str: empty returns nullptr");
    check(xe2::env_string("XE_TEST_S").empty(), "env_string: empty returns empty string");

    setenv("XE_TEST_S", "/tmp/xe-ngram.persist", 1);
    const char* raw = xe2::env_str("XE_TEST_S");
    check(raw != nullptr && std::string(raw) == "/tmp/xe-ngram.persist",
          "env_str: non-empty value is returned");
    check(xe2::env_string("XE_TEST_S") == "/tmp/xe-ngram.persist",
          "env_string: non-empty value is copied");
    unsetenv("XE_TEST_S");
}

void test_flags() {
    unsetenv("XE_TEST_B");
    check(!xe2::env_flag_on("XE_TEST_B"), "flag: unset is off");
    setenv("XE_TEST_B", "", 1);
    check(!xe2::env_flag_on("XE_TEST_B"), "flag: empty is off");
    for (const char* on : {"1", "true", "TRUE", "yes", "On"}) {
        setenv("XE_TEST_B", on, 1);
        check(xe2::env_flag_on("XE_TEST_B"), std::string("flag: '") + on + "' is on");
    }
    for (const char* off : {"0", "false", "FALSE", "no", "off", "OFF"}) {
        setenv("XE_TEST_B", off, 1);
        check(!xe2::env_flag_on("XE_TEST_B"), std::string("flag: '") + off + "' is off (pre-fix: on)");
    }
    for (const char* bad : {" ", " 1", "01", "2", "enabled", "y", "nope"}) {
        setenv("XE_TEST_B", bad, 1);
        const std::string err = [&] {
            try {
                (void)xe2::env_flag_on("XE_TEST_B");
                return std::string();
            } catch (const std::exception& e) { return std::string(e.what()); }
        }();
        check(!err.empty(), std::string("flag: '") + bad + "' stops startup");
        if (!err.empty()) std::printf("       -> %s\n", err.c_str());
    }
    unsetenv("XE_TEST_B");
}

} // namespace

int main() {
    test_int_unset_and_empty();
    test_int_rejects_padding_hex_and_suffix();
    test_int_accepts_plain_and_range_boundaries();
    test_double_rejects_nan_inf_and_suffix();
    test_double_vram_cap_case();
    test_env_str_and_env_string();
    test_flags();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
