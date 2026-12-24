// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xe2 {

// One block of a cached prefix on its way into a slot buffer. `head` marks the first block of its destination buffer.
struct Q4UploadCopy {
    uint8_t* dst;
    const uint8_t* src;
    size_t bytes;
    bool head;
};

// Walks the blocks of a prefix upload through a staging area of two halves of `half_bytes` each and groups them into copy commands.
//
// Blocks that continue each other inside one destination buffer go as one copy. A copy never spans two buffers, even when the driver
// placed them back to back: they are separate allocations, and zeCommandListAppendMemoryCopy refuses a range that starts in one
// allocation and ends in the next (ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY).
//
//   stage(copy, off, fill, n)  copy n source bytes of `copy`, from byte `off`, to byte `fill` of the current half
//   emit(dst, run0, n)         send bytes [run0, run0 + n) of the current half to `dst`
//   half_full()                the current half is full; called before its last emit
//   half_next()                switch to the other half; called after that emit
template <class Stage, class Emit, class HalfFull, class HalfNext>
void q4_walk_prefix_upload(const std::vector<Q4UploadCopy>& copies, size_t half_bytes, Stage&& stage, Emit&& emit, HalfFull&& half_full,
                           HalfNext&& half_next) {
    size_t fill = 0, run0 = 0;
    uint8_t* run_dst = nullptr;
    auto close_run = [&] {
        if (run_dst && fill > run0) emit(run_dst, run0, fill - run0);
        run_dst = nullptr;
        run0 = fill;
    };
    for (const auto& c : copies) {
        size_t off = 0;
        while (off < c.bytes) {
            if (fill == half_bytes) {
                half_full();
                close_run();
                half_next();
                fill = run0 = 0;
            }
            const size_t n = std::min(c.bytes - off, half_bytes - fill);
            if (!run_dst || (c.head && off == 0) || run_dst + (fill - run0) != c.dst + off) {
                close_run();
                run_dst = c.dst + off;
            }
            stage(c, off, fill, n);
            fill += n;
            off += n;
        }
    }
    close_run();
}

} // namespace xe2
