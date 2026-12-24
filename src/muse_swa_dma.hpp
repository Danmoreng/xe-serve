// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace xe2 {

// Queue one sliding-window layer K/V ring read without moving its host buffers.
// The caller owns buffer lifetime and must keep `out` alive until the runtime has drained.
template <class Runtime, class Layer, class OutBuf>
inline void muse_swa_queue_ring_read(Runtime& rt, const Layer& layer, OutBuf& out,
                                     int slot, int start, int valid, size_t row_bytes,
                                     size_t kv_slot_elems) {
    int done = 0;
    while (done < valid) {
        const int rslot = (start + done) % layer.ring_cap;
        const int seg = std::min(valid - done, layer.ring_cap - rslot);
        const size_t seg_b = static_cast<size_t>(seg) * row_bytes;
        const size_t kv_off_b = (static_cast<size_t>(slot) * kv_slot_elems +
                                 static_cast<size_t>(rslot) * row_bytes / sizeof(uint16_t)) * sizeof(uint16_t);
        rt.d2h(out.k.data() + static_cast<size_t>(done) * row_bytes,
               static_cast<const uint8_t*>(layer.k_cache) + kv_off_b, seg_b);
        rt.d2h(out.v.data() + static_cast<size_t>(done) * row_bytes,
               static_cast<const uint8_t*>(layer.v_cache) + kv_off_b, seg_b);
        done += seg;
    }
}

// Capture every non-global sliding-window layer into preallocated host buffers. All buffers are
// sized before the runtime guard so a queueing failure unwinds with every destination alive;
// the guard drains the copy engine and the buffers never move.
template <class Runtime, class Layers, class Buffers>
inline void muse_capture_swa(Runtime& rt, const Layers& layers, Buffers& buffers,
                             int slot, int start, int valid, size_t row_bytes) {
    size_t count = 0;
    for (const auto& layer : layers) count += !layer.is_global;
    buffers.resize(count);
    for (auto& buf : buffers) {
        buf.k.resize(static_cast<size_t>(valid) * row_bytes);
        buf.v.resize(static_cast<size_t>(valid) * row_bytes);
    }
    typename Runtime::DmaUnwindGuard guard(rt);
    size_t si = 0;
    for (const auto& layer : layers) {
        if (layer.is_global) continue;
        muse_swa_queue_ring_read(rt, layer, buffers[si++], slot, start, valid, row_bytes,
                                 static_cast<size_t>(layer.kv_slot_elems));
    }
    rt.sync();
}

} // namespace xe2
