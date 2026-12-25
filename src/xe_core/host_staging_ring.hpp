// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Fixed-depth pinned host staging ring for back-to-back asynchronous graph replays.
//
// Each slot owns a distinct T slice inside a single caller-allocated pinned host buffer
// (and optional mirrored device buffer). Before overwriting slot S, acquire() checks whether
// the submission sequence that last read slot S has already retired; if not, it waits only
// for that submission instead of draining before every step.

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace xe2::core {

template <class R>
concept XeSeqRuntimeLike = requires(R& rt, uint64_t seq) {
    { rt.wait_submission(seq) };
    { rt.synced_seq_ } -> std::convertible_to<uint64_t>;
};

template <typename T, size_t Depth = 2>
class HostStagingRing {
    static_assert(Depth >= 1, "HostStagingRing requires Depth >= 1");
    static_assert(std::is_trivially_copyable_v<T>, "HostStagingRing payload must be trivially copyable");

    T* host_base_ = nullptr;
    T* dev_base_ = nullptr;
    std::array<uint64_t, Depth> inflight_seq_{};
    size_t cursor_ = 0;

public:
    static constexpr size_t kDepth = Depth;
    static constexpr size_t kSlotBytes = sizeof(T);
    static constexpr size_t kTotalBytes = Depth * sizeof(T);

    void bind(T* host_base, T* dev_base = nullptr) noexcept {
        host_base_ = host_base;
        dev_base_ = dev_base;
        reset_tracking();
    }

    bool bound() const noexcept { return host_base_ != nullptr; }

    void reset_tracking() noexcept {
        inflight_seq_.fill(0);
        cursor_ = 0;
    }

    size_t current_slot() const noexcept { return cursor_; }
    uint64_t slot_seq(size_t slot) const noexcept { return inflight_seq_[slot % Depth]; }

    bool wait_needed(size_t slot, uint64_t retired_seq) const noexcept {
        return inflight_seq_[slot % Depth] > retired_seq;
    }

    template <XeSeqRuntimeLike Runtime>
    size_t acquire(Runtime& rt) {
        const size_t slot = cursor_;
        const uint64_t need = inflight_seq_[slot];
        if (need > static_cast<uint64_t>(rt.synced_seq_)) {
            rt.wait_submission(need);
        }
        cursor_ = (cursor_ + 1) % Depth;
        return slot;
    }

    void mark_submitted(size_t slot, uint64_t seq) noexcept {
        inflight_seq_[slot % Depth] = seq;
    }

    T& host(size_t slot) noexcept { return host_base_[slot % Depth]; }
    const T& host(size_t slot) const noexcept { return host_base_[slot % Depth]; }
    T* host_ptr(size_t slot) noexcept { return host_base_ + (slot % Depth); }
    const T* host_ptr(size_t slot) const noexcept { return host_base_ + (slot % Depth); }

    T* dev_ptr(size_t slot) noexcept { return dev_base_ ? (dev_base_ + (slot % Depth)) : nullptr; }
    const T* dev_ptr(size_t slot) const noexcept { return dev_base_ ? (dev_base_ + (slot % Depth)) : nullptr; }

    static constexpr size_t byte_offset(size_t slot) noexcept { return (slot % Depth) * sizeof(T); }
};

}  // namespace xe2::core
