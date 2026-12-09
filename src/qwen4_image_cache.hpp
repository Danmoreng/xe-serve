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

    explicit Qwen4ImageCache(size_t capacity_bytes = 512ULL * 1024 * 1024)
        : capacity_bytes_(capacity_bytes) {}

    Embeddings find(const Sha256Digest& digest) {
        std::lock_guard lock(mutex_);
        const auto it = locate(digest);
        if (it == entries_.end()) return {};
        entries_.splice(entries_.begin(), entries_, it);
        return entries_.front().second;
    }

    void remember(const Sha256Digest& digest, Embeddings embeds) {
        const size_t bytes = embeds->capacity() * sizeof(uint16_t);
        if (bytes == 0 || bytes > capacity_bytes_) return;
        std::lock_guard lock(mutex_);
        const auto it = locate(digest);
        if (it != entries_.end()) {
            entries_.splice(entries_.begin(), entries_, it);
            return;
        }
        while (used_bytes_ > capacity_bytes_ - bytes) {
            used_bytes_ -= entries_.back().second->capacity() * sizeof(uint16_t);
            entries_.pop_back();
        }
        entries_.emplace_front(digest, std::move(embeds));
        used_bytes_ += bytes;
    }

private:
    using Entries = std::list<std::pair<Sha256Digest, Embeddings>>;
    Entries::iterator locate(const Sha256Digest& digest) {
        return std::find_if(entries_.begin(), entries_.end(), [&](const auto& entry) {
            return entry.first == digest;
        });
    }

    const size_t capacity_bytes_;
    size_t used_bytes_ = 0;
    std::mutex mutex_;
    Entries entries_;
};

} // namespace xe2
