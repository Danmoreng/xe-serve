// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "nemochonk_vision.hpp"

#include <functional>
#include <limits>
#include <list>
#include <map>
#include <mutex>

namespace xe2::ncv {

// Keep the usual text-only slot memory budget unless the operator opts in.
// PP=0 selects stages automatically. With a single selected GPU it can only select one.
inline bool enable_vision_for_slots(int slots, bool requested, bool available,
                                    int tp, int ep, int pp, size_t devices) {
    if (slots == 1) return available;
    if (!requested) return false;
    // Both ranks of --tp 2 receive the same per-segment embedding overrides and clear them before
    // an engine hand-off; the encoder and its VRAM reserve stay on the primary GPU. TP2 keeps the
    // full 16-slot shared-step capacity; one GPU stays at its validated four slots.
    const bool single_gpu = tp == 1 && devices == 1;
    const bool two_gpu_tp = tp == 2 && devices == 2;
    if (ep != 1 || pp > 1 || (!single_gpu && !two_gpu_tp))
        throw std::runtime_error("NemoChonk multi-slot vision requires one GPU or --tp 2 across two GPUs "
                                 "(no EP or multi-stage PP)");
    const int max_slots = two_gpu_tp ? 16 : 4;
    if (slots > max_slots)
        throw std::runtime_error("NemoChonk vision supports at most " + std::to_string(max_slots) +
                                 (two_gpu_tp ? " concurrent slots on --tp 2" : " concurrent slots"));
    if (!available)
        throw std::runtime_error("NemoChonk multi-slot vision requires a Pixtral encoder and the nemochonk_vision kernel module");
    return true;
}

// A prefix key has just one int per token. Intern the whole image digest instead of
// truncating it, even for one-token images. Forgetting a digest can cost a hit but IDs
// are never recycled while any slot could have the corresponding KV or checkpoints.
class ImagePrefixIds {
public:
    int get(const Sha256Digest& digest) {
        std::lock_guard lock(mutex_);
        if (auto it = ids_.find(digest); it != ids_.end()) {
            recent_.splice(recent_.begin(), recent_, it->second);
            return recent_.front().second;
        }
        if (next_ == std::numeric_limits<int>::min()) throw std::runtime_error("NemoChonk vision: image IDs exhausted");
        // Publish only after both allocations succeed. Evict one cold digest at a time.
        Entries entry;
        entry.emplace_front(digest, next_);
        ids_.emplace(digest, entry.begin());
        recent_.splice(recent_.begin(), entry);
        if (ids_.size() > 4096) {
            ids_.erase(recent_.back().first);
            recent_.pop_back();
        }
        return next_--;
    }

private:
    std::mutex mutex_;
    using Entries = std::list<std::pair<Sha256Digest, int>>;
    Entries recent_;
    std::map<Sha256Digest, Entries::iterator> ids_;
    int next_ = -2;
};

// Owned by one request, including while its slot yields. No pipeline state is touched
// during planning. The encoder and original request images outlive this object.
template<class Span>
class VisionRequest {
public:
    template<class Images, class Encoder>
    VisionRequest(const std::vector<int>& prompt, Images& images, Encoder* encoder, ImagePrefixIds& ids) {
        if (images.empty()) return;
        if (!encoder) throw std::runtime_error("NemoChonk vision: encoder not loaded");
        const auto& cfg = encoder->config();
        text_dim_ = cfg.text_dim;
        const int merge = cfg.spatial_merge_size;
        std::vector<int> image_ids;
        for (const auto& img : images) {
            if (merge <= 0 || img.grid_w <= 0 || img.grid_h <= 0 || img.grid_w % merge || img.grid_h % merge ||
                (int64_t)(img.grid_w / merge) * (img.grid_h / merge) != img.num_tokens) {
                throw std::runtime_error("NemoChonk vision: invalid image grid");
            }
            grids_.emplace_back(img.grid_w / merge, img.grid_h / merge);
            image_ids.push_back(ids.get(sha256_bytes(img.bytes)));
        }
        rows_ = align_image_rows(prompt, grids_, cfg);
        key_ = cache_key_prompt(prompt, rows_, image_ids);
        embeddings_.resize(images.size());
        encode_ = [encoder, &images](size_t i) {
            const auto& bytes = images[i].bytes;
            return encoder->encode_image(bytes.data(), bytes.size());
        };
    }

    const std::vector<int>& key(const std::vector<int>& prompt) const { return key_.empty() ? prompt : key_; }

    // Only called while the scheduler holds the engine. A restored prefix may already
    // cover some/all images. Rebind exactly the rows needed by this segment, then clear
    // them before a checkpoint, yield or shared decode, including on failure/abort.
    template<class Pipeline, class Abort, class Run>
    int prefill(Pipeline& pipe, int begin, int end, Abort abort, Run run) {
        if (rows_.empty() || begin >= end) return run();
        std::vector<Span> spans;
        for (const auto& r : rows_) {
            if (r.pos >= end) break;
            if (r.pos + r.count <= begin) continue;
            const size_t i = (size_t)r.image;
            auto& data = embeddings_[i];
            if (!data) {
                if (abort()) return -1;
                auto e = encode_(i);
                const auto [cols, rows] = grids_[i];
                if (e.cols != cols || e.rows != rows || !e.embeds_bf16 ||
                    e.embeds_bf16->size() != (size_t)rows * cols * text_dim_) {
                    throw std::runtime_error("NemoChonk vision: encoded image does not match the probed grid");
                }
                data = std::move(e.embeds_bf16);
            }
            spans.push_back({r.pos, r.count, data->data() + (size_t)r.row * r.count * text_dim_});
        }
        if (spans.empty()) return run();
        if (abort()) return -1;
        int result;
        {
            struct Clear {
                Pipeline& pipe;
                ~Clear() { pipe.clear_embed_overrides(); }
            } clear{pipe};
            pipe.set_embed_overrides(spans);
            result = run();
        }
        // Only a split image must stay pinned across the next scheduler handoff.
        for (const auto& r : rows_) {
            if (r.pos + r.count > end) break;
            if (r.row + 1 == grids_[(size_t)r.image].second) embeddings_[(size_t)r.image].reset();
        }
        return result;
    }

private:
    int text_dim_ = 0;
    std::vector<std::pair<int, int>> grids_;
    std::vector<NcImageRowSpan> rows_;
    std::vector<int> key_;
    std::vector<Qwen4ImageCache::Embeddings> embeddings_;
    std::function<NcImageEmbeds(size_t)> encode_;
};

} // namespace xe2::ncv
