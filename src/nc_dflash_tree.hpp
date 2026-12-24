// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <stdexcept>

namespace xe2 {

// Draw a proposal and retain its law for the target rejection sampler.
using NcDFlashDraw = std::function<int(const float*, const int*, int)>;

// Node indices are zero-based. Parent -1 refers to the pending token,
// which occupies row 0 of the target batch. Node i occupies row i+1.
// probs are cumulative draft confidences, never target probabilities.
struct NcDFlashTree {
    static constexpr int capacity = 15;
    int count = 0;
    std::array<int, capacity> tokens{}, parents{}, depths{};
    std::array<float, capacity> probs{};

    // Bits use *target rows*, including the anchor and the row itself.
    // Validate before encoding a batch so no row can see a sibling's state.
    std::array<uint32_t, capacity + 1> masks() const {
        if (count < 0 || count > capacity)
            throw std::invalid_argument("NemoChonk DFlash2: invalid tree size");
        std::array<uint32_t, capacity + 1> out{1u};
        for (int i = 0; i < count; ++i) {
            const int p = parents[i];
            if (p < -1 || p >= i || depths[i] != (p == -1 ? 1 : depths[p] + 1))
                throw std::invalid_argument("NemoChonk DFlash2: invalid tree parent or depth");
            for (int j = 0; j < i; ++j) {
                if (parents[j] == p && tokens[j] == tokens[i])
                    throw std::invalid_argument("NemoChonk DFlash2: duplicate child");
            }
            out[i + 1] = out[p + 1] | (1u << (i + 1));
        }
        return out;
    }

    int child(int row, int token) const {
        if (count < 0 || count > capacity)
            throw std::invalid_argument("NemoChonk DFlash2: invalid tree size");
        if (row < 0 || row >= count) return -1;
        for (int i = row; i < count; ++i) {
            if (parents[i] == row - 1 && tokens[i] == token) return i + 1;
        }
        return -1;
    }
};

} // namespace xe2
