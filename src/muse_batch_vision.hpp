// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "http_server.hpp"
#include "muse_glimmer_vision.hpp"
#include "muse_ram_cache.hpp"
#include <algorithm>
#include <functional>
#include <mutex>
#include <semaphore>

namespace xe2::muse_batch {

// Bounds include HTTP preparation, queued work and active prefill. Serialize the
// transient full-resolution RGB + resize scratch independently of the GPU.
struct VisionBudget {
    std::counting_semaphore<16> permits;
    std::mutex resize;
    explicit VisionBudget(int n = 4) : permits(std::clamp(n, 1, 16)) {}
};

struct Vision {
    std::shared_ptr<VisionBudget> budget;
    MuseGlimmerVisionContext context;
    std::vector<MuseImageTag> image_tags;
    std::vector<MusePreparedImage> inputs;
    std::vector<Qwen4ImageCache::Embeddings> owners;
    std::vector<int> cache_key; // SHA-256 keyed prompt_ids for multimodal prefix caching
    std::function<Qwen4ImageCache::Embeddings(const MusePreparedImage&)> encode;
    int hidden = 0;

    Vision() = default;
    Vision(const Vision&) = delete;
    ~Vision() { release(); }

    void release() {
        context.spans.clear();
        inputs.clear();
        owners.clear();
        cache_key.clear();
        if (budget) {
            budget->permits.release();
            budget.reset();
        }
    }

    bool pending() const { return owners.size() < inputs.size(); }

    // Build SHA-256 keyed prompt token IDs so multi-turn image conversations hit the prefix cache
    // without risking cross-image collisions when two requests share identical <|patch|> spans.
    void build_cache_key(const std::vector<int>& prompt_ids) {
        cache_key.clear();
        if (context.spans.empty() || context.spans.size() != inputs.size()) return;
        std::vector<std::pair<int, int>> key_spans;
        std::vector<uint64_t> key_digests;
        key_spans.reserve(context.spans.size());
        key_digests.reserve(context.spans.size());
        for (size_t i = 0; i < context.spans.size(); ++i) {
            uint64_t h = 0;
            std::memcpy(&h, inputs[i].digest.data(), sizeof(h));
            key_spans.emplace_back(context.spans[i].prompt_pos, context.spans[i].num_tokens);
            key_digests.push_back(h);
        }
        cache_key = muse_vision::cache_key_prompt(prompt_ids, key_spans, key_digests);
    }

    // Returns true if any image span extends past `cached_pos` and would still need ViT encoding.
    bool needs_encode_after(int cached_pos) const {
        for (size_t i = owners.size(); i < context.spans.size(); ++i) {
            const auto& sp = context.spans[i];
            if (sp.prompt_pos + sp.num_tokens > cached_pos && !inputs[i].cached) return true;
        }
        return false;
    }

    // Skip ViT passes for leading images completely covered by a prefix-cache hit up to `cached_pos`.
    // Returns false if `cached_pos` splits an image span (caller must fail closed and invalidate).
    bool skip_cached_prefix(int cached_pos) {
        for (const auto& sp : context.spans) {
            if (sp.prompt_pos < cached_pos && cached_pos < sp.prompt_pos + sp.num_tokens) return false;
        }
        while (pending()) {
            const size_t i = owners.size();
            const auto& sp = context.spans.at(i);
            if (sp.prompt_pos + sp.num_tokens > cached_pos) break;
            inputs[i] = {};
            owners.emplace_back();
            // span.embeds_bf16 stays nullptr; prefill starts at >= cached_pos and never reads this span.
        }
        attach_cached();
        return true;
    }

    // Already resident images need no device turn, including a cached suffix
    // after a miss. Keep spans in rendered order.
    void attach_cached() {
        while (pending() && inputs[owners.size()].cached) advance();
    }

    // Images fully covered by a prefix-cache hit (< pos) are already baked into KV.
    void skip_before(int pos) {
        while (pending()) {
            const size_t i = owners.size();
            auto& span = context.spans.at(i);
            if (span.prompt_pos + span.num_tokens > pos) break;
            owners.push_back(nullptr);
            span.embeds_bf16 = nullptr;
            inputs[i] = {};
        }
        attach_cached();
    }

    // One ViT pass per scheduler turn. Eviction cannot invalidate a live span.
    void advance() {
        const size_t i = owners.size();
        auto& span = context.spans.at(i);
        const auto& image = inputs.at(i);
        auto output = image.cached ? image.cached : encode(image);
        if (!output || output->size() != size_t(span.num_tokens) * hidden)
            throw std::runtime_error("Invalid Muse vision output shape");
        owners.push_back(std::move(output));
        span.embeds_bf16 = owners.back()->data();
        inputs[i] = {};
    }

    void align(const GenerateRequest& r, int patch) {
        size_t tokens = 0;
        for (size_t pos = 0; pos < r.prompt_ids.size();) {
            if (r.prompt_ids[pos] != patch) { ++pos; continue; }
            const auto start = pos;
            while (pos < r.prompt_ids.size() && r.prompt_ids[pos] == patch) ++pos;
            const size_t i = context.spans.size();
            if (i >= r.images.size() || pos - start != size_t(r.images[i].num_tokens))
                throw std::invalid_argument("Muse image patch run mismatch");
            tokens += pos - start;
            context.spans.push_back({int(start), int(pos - start), nullptr});
        }
        if (context.spans.size() != r.images.size())
            throw std::invalid_argument("Muse image count mismatch");
        if (tokens > 8192)
            throw std::invalid_argument("Muse batching supports up to 8192 image tokens per request");
    }
};

inline bool prepare_vision(GenerateRequest& r, MuseGlimmerVisionEncoder& encoder,
                           const std::shared_ptr<VisionBudget>& budget) {
    auto state = std::make_shared<Vision>();
    state->align(r, encoder.image_token_id());
    if (!budget->permits.try_acquire()) return false;
    state->budget = budget;
    state->hidden = encoder.out_hidden_size();
    state->encode = [&encoder](const MusePreparedImage& image) { return encoder.encode_prepared(image); };
    for (size_t idx = 0; idx < r.images.size(); ++idx) {
        auto& im = r.images[idx];
        std::lock_guard lock(budget->resize);
        auto image = encoder.prepare_image(im.bytes.data(), im.bytes.size());
        if (image.num_tokens != im.num_tokens || image.grid_h != im.grid_h || image.grid_w != im.grid_w)
            throw std::invalid_argument("Muse image geometry mismatch");
        const auto& span = state->context.spans.at(idx);
        state->image_tags.push_back(MuseImageTag{span.prompt_pos, span.num_tokens, image.digest});
        state->inputs.push_back(std::move(image));
        std::vector<uint8_t>().swap(im.bytes);
    }
    state->build_cache_key(r.prompt_ids);
    state->attach_cached();
    r.muse_vision = std::move(state);
    return true;
}

} // namespace xe2::muse_batch
