// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "sha256.hpp"

#include <algorithm>
#include <list>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace xe2 {

// Vision embeddings depend on the image bytes and the encoder, not their position in a prompt.
class Qwen4ImageCache {
public:
    using Embeddings = std::shared_ptr<const std::vector<uint16_t>>;

    static constexpr size_t default_capacity_bytes = 512ULL << 20;
    struct Stats {
        size_t bytes = 0, entries = 0, hits = 0, misses = 0, evictions = 0;
    };

    explicit Qwen4ImageCache(size_t capacity_bytes = default_capacity_bytes)
        : capacity_bytes_(capacity_bytes) {}

    Embeddings find(const Sha256Digest& digest) {
        if (!capacity_bytes_) return {};
        std::lock_guard lock(mutex_);
        const auto it = locate(digest);
        if (it == entries_.end()) {
            ++stats_.misses;
            return {};
        }
        ++stats_.hits;
        entries_.splice(entries_.begin(), entries_, it);
        return entries_.front().second;
    }

    void remember(const Sha256Digest& digest, Embeddings embeds) {
        if (!capacity_bytes_ || !embeds) return;
        const size_t bytes = embeds->capacity() * sizeof(uint16_t);
        if (bytes == 0 || bytes > capacity_bytes_) return;
        std::lock_guard lock(mutex_);
        const auto it = locate(digest);
        if (it != entries_.end()) {
            entries_.splice(entries_.begin(), entries_, it);
            return;
        }
        entries_.emplace_front(digest, std::move(embeds));
        while (stats_.bytes > capacity_bytes_ - bytes) {
            stats_.bytes -= entries_.back().second->capacity() * sizeof(uint16_t);
            entries_.pop_back();
            ++stats_.evictions;
        }
        stats_.bytes += bytes;
    }

    Stats stats() const {
        std::lock_guard lock(mutex_);
        auto out = stats_;
        out.entries = entries_.size();
        return out;
    }

private:
    using Entries = std::list<std::pair<Sha256Digest, Embeddings>>;
    Entries::iterator locate(const Sha256Digest& digest) {
        return std::find_if(entries_.begin(), entries_.end(), [&](const auto& entry) {
            return entry.first == digest;
        });
    }

    const size_t capacity_bytes_;
    Stats stats_;
    mutable std::mutex mutex_;
    Entries entries_;
};

} // namespace xe2
