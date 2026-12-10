// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace xe2 {

inline constexpr uint64_t kVramReserveMinMb = 128;
inline constexpr uint64_t kVramReserveDefaultMb = 1024;
inline constexpr uint64_t kVramReserveMaxMb = 16384;

inline uint64_t& vram_reserve_bytes_storage() {
    static uint64_t bytes = kVramReserveDefaultMb << 20;
    return bytes;
}

inline bool& vram_reserve_configured_storage() {
    static bool configured = false;
    return configured;
}

inline void set_vram_reserve_bytes(uint64_t bytes, bool configured = true) {
    vram_reserve_bytes_storage() = bytes;
    vram_reserve_configured_storage() = configured;
}

inline uint64_t vram_reserve_bytes() {
    return vram_reserve_bytes_storage();
}

inline bool vram_reserve_configured() {
    return vram_reserve_configured_storage();
}

inline uint64_t vram_reserve_kv_pool_bytes(uint64_t total_vram_bytes) {
    if (!vram_reserve_configured() && total_vram_bytes < (16ULL << 30)) {
        return std::min<uint64_t>(vram_reserve_bytes(), 512ULL << 20);
    }
    return vram_reserve_bytes();
}

inline uint64_t parse_vram_reserve_mb(const std::string& text, const std::string& source) {
    const std::string what = source + " must be an integer in 128..16384 MiB";
    if (text.empty()) throw std::runtime_error(what + " (got an empty value)");
    uint64_t value = 0;
    for (char c : text) {
        if (c < '0' || c > '9') throw std::runtime_error(what + " (got '" + text + "')");
        const uint64_t digit = (uint64_t)(c - '0');
        if (value > (kVramReserveMaxMb - digit) / 10) {
            value = kVramReserveMaxMb + 1;
            break;
        }
        value = value * 10 + digit;
    }
    if (value < kVramReserveMinMb || value > kVramReserveMaxMb) {
        throw std::runtime_error(what + " (got '" + text + "')");
    }
    return value;
}

} // namespace xe2
