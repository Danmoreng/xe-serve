// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <cstdlib>
#include <cstring>

namespace xe2 {

// Boolean environment switch: unset, "" and "0" are off; any other value is on.
inline bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

} // namespace xe2
