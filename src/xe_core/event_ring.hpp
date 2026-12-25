// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Fixed-depth GPU event ring for zero-wait CCS<->BCS chaining and pipelined host-visible completion.
//
// Two usage patterns:
//   1. Device-only self-resetting chain (zero host coherence traffic):
//      Producer signals slot event -> consumer waits on slot event and resets it on the GPU
//      via zeCommandListAppendEventReset (no zeEventHostReset, no host barrier).
//   2. Host-visible pipelined ring (depth >= 2):
//      acquire_slot(rt) waits only if the reused slot is still in flight, resets it, and advances
//      the retired generation counter so step N overlaps step N-1 without blocking immediately.

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>

struct _ze_event_handle_t;  // ze_api.h: typedef struct _ze_event_handle_t* ze_event_handle_t

namespace xe2::core {

using XeEventHandle = _ze_event_handle_t*;

template <class R>
concept XeEventHostRuntimeLike = requires(R& rt, XeEventHandle ev) {
    { rt.event_host_sync(ev) };
    { rt.event_host_reset(ev) };
};

template <class R>
concept XeEventGpuRuntimeLike = requires(R& rt, XeEventHandle ev) {
    { rt.ccs_wait(ev) };
    { rt.ccs_signal_event(ev) };
    { rt.ccs_reset_event(ev) };
    { rt.bcs_wait(ev) };
    { rt.bcs_reset_event(ev) };
};

template <size_t Depth = 2>
class GpuEventRing {
    static_assert(Depth >= 1, "GpuEventRing requires Depth >= 1");

    std::array<XeEventHandle, Depth> events_{};
    std::array<uint64_t, Depth> inflight_gen_{};
    size_t cursor_ = 0;
    uint64_t next_gen_ = 1;
    uint64_t retired_gen_ = 0;

public:
    static constexpr size_t kDepth = Depth;

    void bind(const std::array<XeEventHandle, Depth>& handles) noexcept {
        events_ = handles;
        reset_tracking();
    }

    void bind_slot(size_t slot, XeEventHandle ev) noexcept {
        if (slot < Depth) events_[slot] = ev;
    }

    bool bound() const noexcept {
        for (size_t i = 0; i < Depth; ++i) {
            if (events_[i] == nullptr) return false;
        }
        return true;
    }

    void reset_tracking() noexcept {
        inflight_gen_.fill(0);
        cursor_ = 0;
        next_gen_ = 1;
        retired_gen_ = 0;
    }

    XeEventHandle event(size_t slot) const noexcept { return events_[slot % Depth]; }
    size_t current_slot() const noexcept { return cursor_; }
    size_t prev_slot() const noexcept { return (cursor_ + Depth - 1) % Depth; }
    uint64_t retired_gen() const noexcept { return retired_gen_; }
    uint64_t slot_gen(size_t slot) const noexcept { return inflight_gen_[slot % Depth]; }

    // Advances the ring slot without touching the host (for GPU-only self-resetting chains).
    size_t advance_device_only() noexcept {
        const size_t slot = cursor_;
        cursor_ = (cursor_ + 1) % Depth;
        return slot;
    }

    // Device-only helper: CCS waits on `slot`'s event (e.g. signaled by BCS) and immediately resets it on GPU.
    template <XeEventGpuRuntimeLike Runtime>
    void ccs_wait_and_reset(Runtime& rt, size_t slot) const {
        const XeEventHandle ev = event(slot);
        rt.ccs_wait(ev);
        rt.ccs_reset_event(ev);
    }

    // Device-only helper: BCS waits on `slot`'s event (e.g. signaled by CCS) and immediately resets it on GPU.
    template <XeEventGpuRuntimeLike Runtime>
    void bcs_wait_and_reset(Runtime& rt, size_t slot) const {
        const XeEventHandle ev = event(slot);
        rt.bcs_wait(ev);
        rt.bcs_reset_event(ev);
    }

    // Host-visible ring helper: waits on the oldest slot only if still in flight, resets it, and returns its index.
    template <XeEventHostRuntimeLike Runtime>
    size_t acquire_host_slot(Runtime& rt) {
        const size_t slot = cursor_;
        if (inflight_gen_[slot] > retired_gen_) {
            const XeEventHandle ev = events_[slot];
            rt.event_host_sync(ev);
            rt.event_host_reset(ev);
            retired_gen_ = inflight_gen_[slot];
        }
        cursor_ = (cursor_ + 1) % Depth;
        return slot;
    }

    // Records that `slot` was queued to signal on the device; returns its generation ticket.
    uint64_t mark_signaled(size_t slot) noexcept {
        const uint64_t g = next_gen_++;
        inflight_gen_[slot % Depth] = g;
        return g;
    }

    // Drains all outstanding host-visible slots in chronological order and resets their events.
    template <XeEventHostRuntimeLike Runtime>
    void drain_host_all(Runtime& rt) {
        for (size_t step = 0; step < Depth; ++step) {
            const size_t slot = (cursor_ + step) % Depth;
            if (inflight_gen_[slot] > retired_gen_) {
                const XeEventHandle ev = events_[slot];
                rt.event_host_sync(ev);
                rt.event_host_reset(ev);
                if (inflight_gen_[slot] > retired_gen_) retired_gen_ = inflight_gen_[slot];
            }
        }
    }
};

}  // namespace xe2::core
