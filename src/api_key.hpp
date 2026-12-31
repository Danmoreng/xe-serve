// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "env_num.hpp"

#include <stdexcept>
#include <string>

namespace xe2 {

inline constexpr char kApiKeyEnv[] = "XE_API_KEY";
inline constexpr char kLegacyApiKeyEnv[] = "XE_SERVE_API_KEY";
inline constexpr char kRouterControlKeyEnv[] = "XE_ROUTER_CONTROL_API_KEY";

enum class ApiKeyRole { Inference, RouterControl };

// Only inspect the selected source. An explicitly empty value must never
// fall through to a lower-priority source or disable authentication.
inline void resolve_api_key(std::string& key, bool cli_set, ApiKeyRole role) {
    const bool control = role == ApiKeyRole::RouterControl;
    const char* source = control ? "--control-api-key" : "--api-key";
    if (!cli_set) {
        source = control ? kRouterControlKeyEnv : kApiKeyEnv;
        const char* value = env_str(source, EmptyIs::Error);
        if (!value && !control) {
            source = kLegacyApiKeyEnv;
            value = env_str(source, EmptyIs::Error);
        }
        if (!value) return;
        key = value;
    }
    if (key.empty()) throw std::runtime_error(std::string(source) + " is set but empty");
    for (unsigned char c : key) {
        if (c <= 0x20 || c == 0x7f)
            throw std::runtime_error(std::string(source) + " must not contain whitespace or control characters");
    }
}

} // namespace xe2
