// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Castagnoli CRC32C (reflected polynomial 0x82F63B78), table-driven, header-only.
// Check value: crc32c("123456789") == 0xE3069283. `init` chains a running CRC across buffers.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace xe2 {

inline constexpr std::array<uint32_t, 256> kCrc32cTable = []() {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
        tbl[i] = c;
    }
    return tbl;
}();

inline uint32_t xe_crc32c(const uint8_t* data, size_t len, uint32_t init = 0) {
    uint32_t c = ~init;
    for (size_t i = 0; i < len; ++i) c = kCrc32cTable[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

inline uint32_t xe_crc32c(std::span<const uint8_t> data, uint32_t init = 0) {
    return xe_crc32c(data.data(), data.size(), init);
}

} // namespace xe2
