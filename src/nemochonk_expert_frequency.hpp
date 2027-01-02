// SPDX-License-Identifier: Apache-2.0
// Copyright 2027 xe-serve contributors

#pragma once

#include "env_num.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace xe2 {

// One clock per tier pool. Only the LFU score ages. A profile stores the
// unscaled lifetime count, even for experts never used after loading.
class NcExpertFrequency {
public:
    static constexpr uint32_t default_interval = 65536;

    static uint32_t interval_from_env() {
        return static_cast<uint32_t>(env_int("XE_NC_FREQ_DECAY", default_interval, 0, UINT32_MAX, EmptyIs::Error));
    }

    NcExpertFrequency(uint32_t interval = default_interval, bool profile = false)
        : interval_(interval), profile_(profile) {}

    bool empty() const { return entries_.empty(); }

    uint32_t score(uint64_t key) const {
        auto it = entries_.find(key);
        return it == entries_.end() ? 0u : it->second.score;
    }

    void seed(uint64_t key, uint32_t score, uint32_t total) {
        entries_[key] = {score, profile_ ? total : 0u};
    }

    // MTP's preload priority and the capped start score are local policy,
    // never multipliers on the count written back to the profile.
    uint64_t seed_mxfp4(uint64_t key, uint32_t total, bool mtp) {
        const uint64_t priority = uint64_t(total) * (mtp ? 8u : 1u);
        seed(key, static_cast<uint32_t>(std::clamp<uint64_t>(priority, 1, mtp ? 48 : 12)), total);
        return priority;
    }

    void note_use(uint64_t key, uint32_t uses) {
        if (!uses) return;
        auto& entry = entries_[key];
        if (profile_) entry.total = add(entry.total, uses);
        // Split a weighted MTP hit at the boundary, just like individual hits.
        while (interval_ && uses >= interval_ - elapsed_) {
            const uint32_t part = interval_ - elapsed_;
            entry.score = add(entry.score, part);
            uses -= part;
            elapsed_ = 0;
            for (auto& item : entries_) item.second.score >>= 1;
        }
        entry.score = add(entry.score, uses);
        if (interval_) elapsed_ += uses;
    }

    void append_hot_counts(std::unordered_map<uint64_t, uint32_t>& out) const {
        for (const auto& [key, entry] : entries_) {
            if (!entry.total) continue;
            auto& count = out[key];
            count = std::max(count, entry.total);
        }
    }

private:
    struct Entry {
        uint32_t score = 0;
        uint32_t total = 0;
    };

    static uint32_t add(uint32_t a, uint32_t b) {
        return a + std::min(b, UINT32_MAX - a);
    }

    std::unordered_map<uint64_t, Entry> entries_;
    uint32_t interval_;
    uint32_t elapsed_ = 0;
    bool profile_;
};

} // namespace xe2
