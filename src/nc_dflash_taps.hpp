// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "l0_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace xe2 {

// Nano block_readout uses the next mixer's normalized input for intermediate
// blocks and the normalized LM head input for the last block. Copy the exact
// BF16 values already computed by the target into [row, tap, hidden].
inline void nc_dflash_capture(L0Runtime& rt, ze_kernel_handle_t k_readout, void* taps,
                              int tap_capacity, int block_index, const void* src, int row_offset, int M) {
    constexpr int width = 3072;
    constexpr int stride = 5 * width;
    int slot;
    switch (block_index) {
        case 0:  slot = 0; break;
        case 10: slot = 1; break;
        case 19: slot = 2; break;
        case 29: slot = 3; break;
        case 39: slot = 4; break;
        default: return;
    }
    if (!k_readout || !src || !taps)
        throw std::runtime_error("NemoChonk DFlash2: missing tap buffer or copy kernel");
    if (row_offset < 0 || M <= 0 || M > tap_capacity || row_offset > tap_capacity - M)
        throw std::runtime_error("NemoChonk DFlash2: tap rows exceed scratch capacity");
    auto* out = static_cast<uint16_t*>(taps) + static_cast<std::size_t>(row_offset) * stride;
    // dsv41_slice_copy_bf16 copies a strided rectangle without changing values.
    rt.launch(k_readout, width / 256, static_cast<uint32_t>(M), 1, 256, 1, 1,
              src, out, M, width, 0, stride, slot * width, width);
}

} // namespace xe2
