// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "env_num.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>

namespace xe2 {

// Two columns share one load of the activation vector. Smaller matrices
// keep the single-column kernel to preserve enough active subgroups.
inline bool nc_dflash_pair8_shape(int rows, int n, int k, int stride, const void* a, const void* w) {
    return rows >= 5 && rows <= 8 && n >= 2048 && n % 2 == 0 && k >= 2048 && k % 256 == 0 &&
           stride >= k && stride % 8 == 0 && a && w &&
           (reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(w)) % 16 == 0;
}

// Boolean switch that defaults to ON when unset/empty, while preserving strict
// fail-closed parsing for explicit values (0/1, true/false, yes/no, on/off).
inline bool nc_dflash_default_on(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return env_bool(name);
}

// Preserve the original boolean switch. Mode 2 (default) chooses SK4 or SK8 per shape.
inline int nc_dflash_split_mode() {
    const char* value = std::getenv("XE_NC_DFLASH_Q4_SPLIT");
    if (value == nullptr) return 2;
    if (std::strcmp(value, "2") == 0) return 2;
    return env_bool("XE_NC_DFLASH_Q4_SPLIT") ? 1 : 0;
}

constexpr int nc_dflash_q4_splits(int mode, int m, int n, int k, bool sk4, bool sk8) {
    if (!mode || m > 16) return 1;
    if (mode == 2 && sk8 && k >= 12288 && n <= 3072) return 8;
    return sk4 && n <= (mode == 1 ? 8192 : 5120) ? 4 : 1;
}

// Each subgroup reads eight 16-lane words for 64 input columns. A tile
// contains all columns for 16 consecutive outputs, so the existing contiguous
// KV view into fused QKV remains valid. Safetensor input may be unaligned.
inline void nc_dflash_q4_t16(std::span<uint32_t> dst, std::span<const uint8_t> src, int n, int k) {
    if (n <= 0 || n % 16 || k <= 0 || k % 256 ||
        src.size() != static_cast<size_t>(n) * k / 2 || dst.size() != src.size() / sizeof(uint32_t))
        throw std::invalid_argument("NemoChonk DFlash2: invalid INT4 tile shape");
    const size_t words = static_cast<size_t>(k) / 8;
    for (int tile = 0; tile < n; tile += 16) {
        for (int lane = 0; lane < 16; ++lane) {
            const auto* row = src.data() + static_cast<size_t>(tile + lane) * words * sizeof(uint32_t);
            auto* out = dst.data() + static_cast<size_t>(tile) * words + lane;
            for (size_t w = 0; w < words; ++w)
                std::memcpy(out + w * 16, row + w * sizeof(uint32_t), sizeof(uint32_t));
        }
    }
}

} // namespace xe2
