// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "muse_glimmer_config.hpp"

#include <cstddef>

namespace xe2 {

// Default XE_MUSE_TREE_WIDTH of the single-slot path (nodes after the anchor; 0 = linear chain).
// EXL3: 15, so that the 16 verify rows stay on the fused M <= 16 decode kernels.
// INT4 (fractional_q4): 15 as well. The M <= 16 kernel (mg_q4_t16s_xmx_m8x2_i8_bf16) is the cheaper one, and the extra
// nodes of a 24-row verify do not pay for the step to mg_q4_t16s_xmx_m16_i8_bf16.
inline constexpr int muse_default_tree_width(MuseQuantFormat fmt) noexcept {
    switch (fmt) {
        case MuseQuantFormat::EXL3_MUL1: return 15;
        case MuseQuantFormat::FRACTIONAL_Q4: return 15;
        case MuseQuantFormat::NVFP4:
        case MuseQuantFormat::BF16: break;
    }
    return 23;
}

// Prefill chunk that every 20 GB+ card used before 8192-row chunks; also the largest --prefill-chunk value.
inline constexpr int kMusePrefillChunkFallback = 4096;
// VRAM that must stay free next to the 8192-row scratch, for buffers allocated later (image requests, LoRA rows).
inline constexpr size_t kMusePrefillChunkHeadroomBytes = size_t(512) << 20;

// Settles the prefill chunk once: `try_reserve(rows)` allocates the scratch and reports whether it fits. A cap that does
// not fit next to the KV cache drops to the fallback for good, so every request sees the same chunk boundaries.
template <class TryReserve>
int muse_settle_prefill_chunk(int cap, TryReserve&& try_reserve) {
    if (cap <= kMusePrefillChunkFallback || try_reserve(cap)) return cap;
    return kMusePrefillChunkFallback;
}

} // namespace xe2
