// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: zero-overhead typed view over L0Runtime's command-list, launch and sync helpers.
//
// Strangler seam for the engine moves. A view holds one Runtime reference and forwards every call
// inline: no state of its own, no virtual dispatch, no allocation. What it adds over the raw
// runtime is types:
//   * XeGrid / XeLocal replace six positional uint32_t launch dimensions, so a group-count/local-size
//     swap no longer compiles.
//   * submit() returns an XeSubmission carrying the queue sequence number, which is what
//     StepGraphCache::note_submission() and retire_through() consume.
//
// Runtime is a template parameter so the view compiles against a CPU fake in tests. The real
// runtime is xe2::L0Runtime; tests/test_xe_core_cpu.cpp asserts it satisfies XeRuntimeLike.

#include <concepts>
#include <cstdint>

struct _ze_kernel_handle_t;        // ze_api.h: typedef struct _ze_kernel_handle_t* ze_kernel_handle_t
struct _ze_command_list_handle_t;  // ze_api.h: typedef struct _ze_command_list_handle_t* ze_command_list_handle_t

namespace xe2::core {

using XeKernelHandle = _ze_kernel_handle_t*;
using XeListHandle = _ze_command_list_handle_t*;

struct XeGrid {
    uint32_t x = 1, y = 1, z = 1;
};
struct XeLocal {
    uint32_t x = 1, y = 1, z = 1;
};
struct XeSubmission {
    uint64_t seq = 0;  // 0 = nothing submitted
};

template <class R>
concept XeRuntimeLike = requires(R& rt, XeListHandle cl, uint64_t seq) {
    { rt.begin_record() } -> std::same_as<XeListHandle>;
    { rt.end_record(cl) };
    { rt.submit_recorded(cl) };
    { rt.execute_recorded(cl) };
    { rt.destroy_recorded(cl) };
    { rt.sync() };
    { rt.sync_queue() };
    { rt.wait_submission(seq) };
    { rt.submit_seq_ } -> std::convertible_to<uint64_t>;
    { rt.synced_seq_ } -> std::convertible_to<uint64_t>;
};

template <class R>
concept XeCopyRuntimeLike = XeRuntimeLike<R> && requires(R& rt) {
    { rt.has_copy_engine() } -> std::convertible_to<bool>;
    { rt.has_dual_copy_engine() } -> std::convertible_to<bool>;
    { rt.sync_bcs() };
};

template <XeRuntimeLike Runtime>
class CommandPipeline {
    Runtime* rt_;

public:
    explicit CommandPipeline(Runtime& rt) noexcept : rt_(&rt) {}

    Runtime& runtime() const noexcept { return *rt_; }

    template <class... Args>
    void launch(XeKernelHandle k, XeGrid g, XeLocal l, const Args&... args) const {
        rt_->launch(k, g.x, g.y, g.z, l.x, l.y, l.z, args...);
    }

    XeListHandle begin_record() const { return rt_->begin_record(); }
    void end_record(XeListHandle cl) const { rt_->end_record(cl); }
    void abort_record(XeListHandle cl) const noexcept {
        if constexpr (requires(Runtime& r, XeListHandle c) { r.abort_record(c); }) {
            rt_->abort_record(cl);
        } else {
            rt_->destroy_recorded(cl);
        }
    }
    void destroy(XeListHandle cl) const { rt_->destroy_recorded(cl); }

    // Synchronous replay: returns after the device finished the list.
    void execute(XeListHandle cl) const { rt_->execute_recorded(cl); }

    // Asynchronous replay on the replay queue. The returned sequence number is valid for wait().
    XeSubmission submit(XeListHandle cl) const {
        rt_->submit_recorded(cl);
        return XeSubmission{static_cast<uint64_t>(rt_->submit_seq_)};
    }

    // Submits multiple closed recorded command lists in one zeCommandQueueExecuteCommandLists call.
    XeSubmission submit_batch(const XeListHandle* cls, uint32_t count) const {
        if (!cls || count == 0u) return XeSubmission{static_cast<uint64_t>(rt_->submit_seq_)};
        if constexpr (requires(Runtime& r, const XeListHandle* p, uint32_t n) { r.submit_recorded_batch(p, n); }) {
            return XeSubmission{static_cast<uint64_t>(rt_->submit_recorded_batch(cls, count))};
        } else {
            for (uint32_t i = 0; i < count; ++i) rt_->submit_recorded(cls[i]);
            return XeSubmission{static_cast<uint64_t>(rt_->submit_seq_)};
        }
    }

    // Submits `cl` and immediately records its sequence ticket inside a StepGraphCache-compatible cache.
    template <class Cache, class Key>
    XeSubmission submit_and_note(XeListHandle cl, Cache& cache, const Key& key) const {
        const XeSubmission sub = submit(cl);
        (void)cache.note_submission(key, sub.seq);
        return sub;
    }

    // Blocks until `s` (and every earlier submission) completed. No-op if already covered.
    void wait(XeSubmission s) const { rt_->wait_submission(s.seq); }

    // Highest submission the device is known to have finished.
    uint64_t retired_seq() const noexcept { return static_cast<uint64_t>(rt_->synced_seq_); }

    void sync() const { rt_->sync(); }
    void sync_queue() const { rt_->sync_queue(); }
};

// RAII release for one in-progress recorded command list. An armed guard destroyed by an exception calls
// abort_record(cl) (L0Runtime destroys the list and erases it from recorded_cls_) or falls back to
// destroy_recorded(cl), so a failed record can never strand a handle in the runtime's ownership vector.
template <class Runtime>
class RecordedListGuard {
    Runtime* rt_ = nullptr;
    XeListHandle cl_ = nullptr;
    bool armed_ = false;

public:
    RecordedListGuard() noexcept = default;
    RecordedListGuard(Runtime& rt, XeListHandle cl) noexcept : rt_(&rt), cl_(cl), armed_(true) {}
    RecordedListGuard(const RecordedListGuard&) = delete;
    RecordedListGuard& operator=(const RecordedListGuard&) = delete;

    void arm(Runtime& rt, XeListHandle cl) noexcept {
        rt_ = &rt;
        cl_ = cl;
        armed_ = true;
    }
    void disarm() noexcept { armed_ = false; }
    XeListHandle get() const noexcept { return cl_; }
    explicit operator bool() const noexcept { return armed_; }

    ~RecordedListGuard() {
        if (!armed_ || !rt_) return;
        if constexpr (requires(Runtime& r, XeListHandle c) { r.abort_record(c); }) {
            rt_->abort_record(cl_);
        } else {
            rt_->destroy_recorded(cl_);
        }
    }
};

}  // namespace xe2::core
