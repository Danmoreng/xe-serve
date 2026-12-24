// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace xe2 {

// The 16-row noise block is fixed. K controls the selector projection and
// readback. Each local or full attention layer freezes its own split count.
struct NcDFlashShape {
    int k;
    std::array<int, 5> splits;
    bool operator==(const NcDFlashShape&) const = default;
    static constexpr int partitions(int pos, int window) {
        return std::min(128, (std::min(pos, window) + 16 + 127) / 128);
    }
};

// One cache per single-slot sidecar. All captured addresses, including the
// pinned staging buffers, are private and fixed for the sidecar's lifetime.
// As in other engines, L0Runtime owns all still-live lists at teardown.
template<class Runtime>
class NcDFlashReplay {
    using List = decltype(std::declval<Runtime&>().begin_record());
    struct Entry {
        NcDFlashShape shape{};
        List list{};
    };
    std::array<Entry, 8> entries{};
    std::size_t next = 0;

    bool appended = false;

public:
    static void require_healthy(const Runtime& rt) {
        if (rt.dma_fault_poisoned_)
            throw std::runtime_error("NemoChonk DFlash2: GPU drain failed, restart the server");
    }

    // A failed wait can leave even a non-deferred submission in flight.
    // Drain it before the CPU overwrites any captured host addresses.
    static void before_staging(Runtime& rt) {
        require_healthy(rt);
        if (rt.synced_seq_ != rt.submit_seq_) rt.sync_queue();
    }

    template<class Emit, class Append>
    bool run(Runtime& rt, const NcDFlashShape& shape, Emit emit, Append append) {
        if (!rt.queue_ || rt.ts_enabled_ || rt.active_cl_ != rt.cmdlist_) {
            emit();
            return false;
        }
        List list{};
        for (const auto& entry : entries)
            if (entry.list && entry.shape == shape) {
                list = entry.list;
                break;
            }
        if (!list) {
            auto& slot = entries[next];
            if (slot.list) {
                // Normally already retired by execute_recorded. Never destroy
                // a list still being executed after an earlier failed wait.
                if (appended) rt.sync();
                if (rt.synced_seq_ != rt.submit_seq_) rt.sync_queue();
                rt.destroy_recorded(slot.list);
                slot.list = {};
            }
            try {
                list = rt.begin_record();
                emit();
                rt.end_record(list);
            } catch (...) {
                rt.abort_record();
                if (list) rt.destroy_recorded(list);
                throw;
            }
            slot = {shape, list};
            next = (next + 1) % entries.size();
        }
        // With immediate append, committed context, predict and the head
        // stay on one in-order list up to the head's mandatory readback.
        if (append(list)) {
            appended = true;
            return true;
        }
        // Committed context KV may still be on the immediate list. The
        // subsequent target head uses that list again and consumes norm.
        rt.sync();
        try {
            rt.execute_recorded(list);
        } catch (...) {
            // DmaUnwindGuard covers the immediate list only. A successful
            // regular submission may have failed its wait. Retire it before
            // returning control to a caller that can start a new prefill.
            if (rt.synced_seq_ != rt.submit_seq_) {
                try { rt.sync_queue(); }
                catch (...) { rt.dma_fault_poisoned_ = true; }
            }
            throw;
        }
        return true;
    }

    // Also retire cached lists on sidecar reload with a shared L0Runtime.
    void release(Runtime& rt) {
        if (rt.dma_fault_poisoned_) return;  // leave outstanding lists to the owning runtime
        if (std::none_of(entries.begin(), entries.end(), [](const Entry& e) { return e.list != List{}; })) return;
        if (appended) rt.sync();
        if (rt.synced_seq_ != rt.submit_seq_) rt.sync_queue();
        for (auto& entry : entries) {
            if (entry.list) rt.destroy_recorded(entry.list);
            entry.list = {};
        }
    }
};
} // namespace xe2
