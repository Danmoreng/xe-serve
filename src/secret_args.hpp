// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstring>
#include <string_view>

namespace xe2 {

// Credentials passed on the command line stay world-readable through /proc/<pid>/cmdline
// (and ps) for the whole process lifetime. The argv strings live in a writable region of
// the initial stack that the kernel serves live for /proc/<pid>/cmdline, so overwriting a
// secret value in place - same length, '*' fill so the buffer layout stays intact - hides
// it from every later reader. The argv pointers cannot be moved or shortened; only the
// bytes can be replaced. Call once argument parsing is complete (already-parsed copies
// keep working); anything forked afterwards inherits the masked view.
//
// This narrows exposure to the running process only: shell history and execve audit logs
// still hold the original command line. Passing the key via XE_API_KEY / XE_SERVE_API_KEY
// remains the least-leaky route: /proc/<pid>/environ is owner-only.

inline bool is_secret_cli_flag(std::string_view flag) {
    return flag == "api-key" || flag == "control-api-key" || flag == "hf-token";
}

// Masks the value of every secret-carrying flag in both `--flag value` and `--flag=value`
// forms. Non-secret arguments are left untouched. Safe to call more than once.
inline void mask_secret_argv(int argc, char** argv) {
    if (!argv) return;
    for (int i = 1; i < argc && argv[i]; ++i) {
        const std::string_view a(argv[i]);
        if (!a.starts_with("--")) continue;
        const std::string_view body = a.substr(2);
        if (const auto eq = body.find('='); eq != std::string_view::npos) {
            if (is_secret_cli_flag(body.substr(0, eq)) && body.size() > eq + 1)
                std::memset(argv[i] + 2 + eq + 1, '*', body.size() - eq - 1);
        } else if (is_secret_cli_flag(body) && i + 1 < argc && argv[i + 1]) {
            std::memset(argv[i + 1], '*', std::strlen(argv[i + 1]));
        }
    }
}

} // namespace xe2