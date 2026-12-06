#pragma once

#include "qwen4_prefix_cache.hpp"

namespace xe2 {

// At least one token must be forwarded after restoring a strict prefix to produce fresh
// logits. Save before that token while the target and the optional drafter agree on a position.
class Q4PrefillCheckpoint {
    Q4PrefixCache* cache_;
    const std::vector<int>& prompt_;
    std::span<const Qwen4ImageKey> images_;
    int position_ = 0;

    template <class Capture>
    void maybe_save(int pos, bool use_mtp, Capture capture) const {
        if (position_ == 0 || pos != position_ || !q4_image_prefix_boundary(images_, pos, use_mtp)) return;
        try {
            const std::vector<int> prefix(prompt_.begin(), prompt_.begin() + position_);
            auto entry = capture(prefix);
            const auto prefix_images = q4_prefix_images(images_, pos);
            entry->images.assign(prefix_images.begin(), prefix_images.end());
            cache_->put(std::move(entry));
        } catch (...) {
            // Snapshotting is opportunistic; the live request can still finish.
        }
    }

public:
    Q4PrefillCheckpoint(Q4PrefixCache* cache, const std::vector<int>& prompt, int cached_tokens,
                        std::span<const Qwen4ImageKey> images = {})
        : cache_(cache), prompt_(prompt), images_(images) {
        const int length = static_cast<int>(prompt.size());
        const int pos = length >= 33 ? length - 1 : length;
        if (cache_ && cache_->should_save(length, cached_tokens) && q4_image_prefix_boundary(images_, pos, false))
            position_ = pos;
    }

    int chunk_size(int pos, int limit) const {
        const int end = position_ > pos ? position_ : static_cast<int>(prompt_.size());
        return std::min(limit, end - pos);
    }

    template <class Engine>
    void save(int pos, Engine& engine, bool use_mtp) const {
        if (position_ == 0 || pos != position_) return;
        if constexpr (requires { engine.prefix_snapshot_bytes(position_, use_mtp); }) {
            if (engine.prefix_snapshot_bytes(position_, use_mtp) > cache_->max_bytes()) return;
        }
        maybe_save(pos, use_mtp, [&](const auto& prefix) { return engine.capture_prefix_entry(prefix, use_mtp); });
    }

    template <class Engine, class Drafter>
    void save_dflash(int pos, Engine& engine, Drafter& drafter) const {
        if (position_ == 0 || pos != position_) return;
        if constexpr (requires { engine.prefix_snapshot_bytes(position_, false); drafter.kv_snapshot_bytes(position_); }) {
            if (engine.prefix_snapshot_bytes(position_, false) + drafter.kv_snapshot_bytes(position_) > cache_->max_bytes()) return;
        }
        maybe_save(pos, false, [&](const auto& prefix) {
            auto entry = engine.capture_prefix_entry(prefix, false);
            entry->has_dflash = true;
            if constexpr (requires { drafter.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size()); }) {
                drafter.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size());
            } else {
                drafter.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache);
            }
            return entry;
        });
    }
};

} // namespace xe2
