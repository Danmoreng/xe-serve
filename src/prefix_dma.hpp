// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <memory>

namespace xe2 {

// Never free a queued D2H destination before completion, even if a later append throws.
template<class Dev, class Entry, class Enqueue>
void read_prefix_blocks(Dev& dev, std::unique_ptr<Entry>& entry, Enqueue enqueue) {
    try {
        enqueue();
        dev.flush();
    } catch (...) {
        try { dev.flush(); }
        catch (...) {
            // Completion is unknown: the device may still write these blocks.
            if constexpr (requires { dev.poison(); }) dev.poison();
            (void)entry.release();
        }
        throw;
    }
}

} // namespace xe2
