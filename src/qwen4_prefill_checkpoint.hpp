#pragma once

#include "qwen4_prefix_cache.hpp"

namespace xe2 {

// End-of-prompt snapshot of a request without a Tier-2 system boundary. The target and the optional
// drafter must agree on the snapshot position when it is taken.
class Q4PrefillCheckpoint {
    Q4PrefixCache* cache_;
    const std::vector<int>& prompt_;
    std::span<const Qwen4ImageKey> images_;
    int position_ = 0;          // snapshot length (0: none)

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
    // Where the snapshot goes, and whether the chunking has to bend to reach it:
    //   - a prompt that ends on a natural 64-row boundary: the whole prompt. The end of the last chunk is
    //     already a natural boundary, nothing is forced, and a later prompt that extends this one restores
    //     it. (A strict prefix is required, so an identical repeat of such a prompt cannot use it.)
    //   - any other prompt: no end snapshot here. There is no positive 64-row boundary at which a short
    //     prompt can be captured, and forcing n_prompt - 1 for a longer one restarts the suffix mid-WY-block
    //     (the v0.5.0 exact-repeat parity bug). The Tier-2 tail checkpoint provides exact-repeat reuse at a
    //     natural 64-row chunk boundary instead.
    Q4PrefillCheckpoint(Q4PrefixCache* cache, const std::vector<int>& prompt, int cached_tokens,
                        std::span<const Qwen4ImageKey> images = {})
        : cache_(cache), prompt_(prompt), images_(images) {
        const int length = static_cast<int>(prompt.size());
        if (!cache_ || !cache_->should_save(length, cached_tokens)) return;
        int pos = 0;
        if (q4_natural_boundary(length, 0)) pos = length;
        if (pos > 0 && q4_image_prefix_boundary(images_, pos, false)) position_ = pos;
    }

    // Chunk size for the chunk starting at `pos`: always natural (the caller's cap, bounded by the
    // prompt end). Snapshot capture never perturbs the cold-run chunk partition.
    int chunk_size(int pos, int limit) const {
        return std::min(limit, static_cast<int>(prompt_.size()) - pos);
    }

    template <class Engine>
    void save(int pos, Engine& engine, bool use_mtp) const {
        if (position_ == 0 || pos != position_ || !q4_image_prefix_boundary(images_, pos, use_mtp)) return;
        if constexpr (requires { engine.prefix_snapshot_bytes(position_, use_mtp); }) {
            if (engine.prefix_snapshot_bytes(position_, use_mtp) > cache_->max_bytes()) return;
        }
        if constexpr (requires {
            engine.enqueue_async_prefix_entry(*cache_, std::vector<int32_t>{}, use_mtp, 0, std::vector<Qwen4ImageKey>{});
        }) {
            try {
                std::vector<int32_t> prefix(prompt_.begin(), prompt_.begin() + position_);
                const auto prefix_images = q4_prefix_images(images_, pos);
                std::vector<Qwen4ImageKey> imgs(prefix_images.begin(), prefix_images.end());
                engine.enqueue_async_prefix_entry(*cache_, std::move(prefix), use_mtp, 0, std::move(imgs));
            } catch (...) {
                // Snapshotting is opportunistic; the live request can still finish.
            }
        } else {
            maybe_save(pos, use_mtp, [&](const auto& prefix) { return engine.capture_prefix_entry(prefix, use_mtp); });
        }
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
