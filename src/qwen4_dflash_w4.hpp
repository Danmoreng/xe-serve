// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace xe2::dflash {

// One subgroup reads 16 output channels. Each dword holds eight consecutive
// signed K nibbles, least significant first. Scales follow the same N tiling.
struct PackedW4 {
    std::vector<uint32_t> words;
    std::vector<float> scales;
};

inline PackedW4 pack_w4(const uint16_t* bf, int n, int k) {
    if (n <= 0 || n % 16 || k <= 0 || k % 128)
        throw std::invalid_argument("DFlash W4 requires N%16=0, K%128=0");
    const size_t count = static_cast<size_t>(n) * k;
    PackedW4 out{std::vector<uint32_t>(count / 8), std::vector<float>(count / 128)};
    for (int row = 0; row < n; ++row) {
        const size_t base = static_cast<size_t>(row / 16) * k;
        for (int g = 0; g < k / 128; ++g) {
            float values[128], amax = 0;
            for (int i = 0; i < 128; ++i) {
                values[i] = std::bit_cast<float>(uint32_t(bf[size_t(row)*k + g*128 + i]) << 16);
                if (!std::isfinite(values[i])) throw std::runtime_error("nonfinite DFlash W4 weight");
                amax = std::max(amax, std::abs(values[i]));
            }
            out.scales[base / 8 + g*16 + row%16] = amax / 7;
            for (int j = 0; j < 16; ++j) {
                uint32_t word = 0;
                for (int t = 0; t < 8; ++t) {
                    const int q = amax ? int(std::round((values[8*j+t] / amax) * 7)) : 0;
                    word |= (uint32_t(q) & 15) << (4*t);
                }
                out.words[base*2 + (g*16+j)*16 + row%16] = word;
            }
        }
    }
    return out;
}

} // namespace xe2::dflash
