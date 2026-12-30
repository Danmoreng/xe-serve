// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "lineage_prefix_cache.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace xe2 {

// Splitting a draft prefill inside a normal chunk can change the GEMM
// shapes and even the greedy output. Only checkpoint complete chunks.
// A partial prompt-end chunk must be replayed if a later request extends it.
inline void nc_align_draft_breakpoints(LineageBreakpoints& bp, int n, int step) {
    if (n < 1 || step < 1) throw std::invalid_argument("Nano DFlash2: invalid prefill geometry");
    auto align = [step](int pos) { return pos - pos % step; };
    bp.system_pos = align(bp.system_pos);
    bp.history_think_pos = align(bp.history_think_pos);
    bp.pre_think_pos = align(bp.pre_think_pos);
    if (bp.capture_prompt_end && n % step != 0) {
        bp.capture_prompt_end = false;
        bp.pre_think_pos = align(n);
    }
}

// A checkpoint belongs to a single lineage. Absolute KV rows before the
// checkpoint remain valid in VRAM. A sliding layer can overwrite even the
// oldest live row, so save its occupied physical slots, including INT8 scales.
struct NcDraftPrefixLayout {
    static constexpr int heads = 8, head_dim = 128;
    int pos = -1;
    int max_seq = 0;
    bool int8 = false;
    std::array<int, 5> caps{};

    bool operator==(const NcDraftPrefixLayout&) const = default;
    template<class F>
    size_t spans(F fn) const {
        if (pos < 0 || pos > max_seq || max_seq < 1)
            throw std::invalid_argument("Nano DFlash2: invalid prefix position");
        size_t used = 0;
        for (size_t i = 0; i < caps.size(); ++i) {
            const int cap = caps[i];
            if (cap <= 0 || cap > max_seq) throw std::invalid_argument("Nano DFlash2: invalid ring capacity");
            if (cap == max_seq || pos == 0) continue;
            const size_t n = size_t(std::min(pos, cap)) * heads;
            const auto part = [&](size_t plane, size_t bytes) {
                fn(i, plane, used, bytes);
                used += bytes;
            };
            for (size_t j = 0; j < 2; ++j)
                part(j, n * head_dim * (int8 ? 1 : sizeof(uint16_t)));
            if (int8) for (size_t j = 2; j < 4; ++j) part(j, n * sizeof(float));
        }
        return used;
    }
    size_t bytes() const { return spans([](size_t, size_t, size_t, size_t) {}); }
};

struct NcDraftPrefix {
    NcDraftPrefixLayout layout;
    std::vector<uint8_t> data;
    void validate(const NcDraftPrefixLayout& current) const {
        if (layout != current || data.size() != current.bytes())
            throw std::invalid_argument("Nano DFlash2: incompatible or incomplete prefix snapshot");
    }
};

} // namespace xe2
