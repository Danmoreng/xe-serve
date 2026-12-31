// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "qwen4_vision.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {

struct SpatialPatchPolicy {
    // Per-tile (32x32 = 1024 px x 3 ch = 3072 channels) L1 sum threshold.
    // Default 3072 corresponds to mean L1 delta of 1.0/channel/pixel (filters subpixel shimmer).
    int l1_threshold_per_tile = 3072;
    // Maximum fraction of tiles (dirty + halo) allowed on the Sparse ViT path before triggering a full refresh.
    // With Global Anchor-Context Sparse ViT (8x6 read-only anchors), localized edits & small panels up to 15%
    // preserve sub-3px coordinate grounding while major tab/page switches (> 15%) trigger full global ViT.
    double sparse_vit_max_ratio = 0.15;
    // Periodic full-frame refresh cadence to guard against global ViT self-attention drift.
    int max_turns_before_refresh = 16;
    // 8-neighbor spatial halo radius around dirty tiles included in Sparse ViT for local context.
    // Only the actually dirty tiles are emitted as LLM delta tokens when emit_sparse_llm_tokens == true.
    int halo_radius = 1;
    // Uniformly strided global anchor grid (e.g. 8x6 <= 48 read-only context tiles) appended to Sparse ViT
    // so global self-attention preserves attention sinks and screen-frame coordinates without bleeding dirty
    // foreground features into erased background tiles. Set 0 to disable.
    int global_anchor_cols = 8;
    int global_anchor_rows = 6;
    // When true, emit only changed tiles (with exact 2D M-RoPE tile IDs); when false, return full cached frame.
    bool emit_sparse_llm_tokens = true;
};

enum class SpatialRefreshMode : uint8_t {
    StaticAnchor = 0, // 0 dirty tiles: reuse cached embeddings, 0 ms ViT
    SparseVit    = 1, // Run ViT only on dirty (+ halo) tiles, update cache, emit dirty delta
    FullRefresh  = 2, // Run full-frame ViT and reset drift counter
};

struct SpatialIngestResult {
    int grid_h = 0;
    int grid_w = 0;
    int full_tokens = 0;
    int num_tokens = 0; // emitted token count (<= full_tokens when sparse)
    bool sparse = false;
    SpatialRefreshMode mode = SpatialRefreshMode::FullRefresh;
    std::vector<int32_t> sparse_tile_ids; // empty when dense full frame is emitted
    Qwen4ImageCache::Embeddings embeds_bf16;
    Sha256Digest digest{};
    Qwen4VisionTiming timing{};
};

namespace spatial {

inline std::vector<int32_t> extract_dirty_tile_ids(const std::vector<uint8_t>& tile_dirty) {
    std::vector<int32_t> ids;
    for (size_t i = 0; i < tile_dirty.size(); ++i) {
        if (tile_dirty[i] != 0) ids.push_back(static_cast<int32_t>(i));
    }
    return ids;
}

inline std::vector<int32_t> expand_tile_halo(const std::vector<int32_t>& dirty_ids,
                                             int blocks_h, int blocks_w, int radius) {
    if (dirty_ids.empty() || blocks_h <= 0 || blocks_w <= 0) return {};
    if (radius <= 0) return dirty_ids;
    const int total = blocks_h * blocks_w;
    std::vector<uint8_t> mark(static_cast<size_t>(total), 0);
    for (int32_t tid : dirty_ids) {
        if (tid < 0 || tid >= total) continue;
        const int bh = tid / blocks_w;
        const int bw = tid % blocks_w;
        const int r0 = std::max(0, bh - radius);
        const int r1 = std::min(blocks_h - 1, bh + radius);
        const int c0 = std::max(0, bw - radius);
        const int c1 = std::min(blocks_w - 1, bw + radius);
        for (int r = r0; r <= r1; ++r) {
            for (int c = c0; c <= c1; ++c) {
                mark[static_cast<size_t>(r * blocks_w + c)] = 1;
            }
        }
    }
    std::vector<int32_t> out;
    out.reserve(dirty_ids.size() * 2u);
    for (int i = 0; i < total; ++i) {
        if (mark[static_cast<size_t>(i)] != 0) out.push_back(i);
    }
    return out;
}

inline std::vector<int32_t> merge_global_anchors(const std::vector<int32_t>& update_ids,
                                                 int blocks_h, int blocks_w,
                                                 int anchor_rows, int anchor_cols) {
    if (update_ids.empty() || blocks_h <= 0 || blocks_w <= 0) return update_ids;
    if (anchor_rows <= 0 || anchor_cols <= 0) return update_ids;
    const int total = blocks_h * blocks_w;
    std::vector<uint8_t> mark(static_cast<size_t>(total), 0);
    for (int32_t tid : update_ids) {
        if (tid >= 0 && tid < total) mark[static_cast<size_t>(tid)] = 1;
    }
    const int nr = std::min(anchor_rows, blocks_h);
    const int nc = std::min(anchor_cols, blocks_w);
    for (int ir = 0; ir < nr; ++ir) {
        const int r = (nr == 1) ? (blocks_h / 2) : (ir * (blocks_h - 1)) / (nr - 1);
        for (int ic = 0; ic < nc; ++ic) {
            const int c = (nc == 1) ? (blocks_w / 2) : (ic * (blocks_w - 1)) / (nc - 1);
            mark[static_cast<size_t>(r * blocks_w + c)] = 1;
        }
    }
    std::vector<int32_t> out;
    out.reserve(update_ids.size() + static_cast<size_t>(nr * nc));
    for (int i = 0; i < total; ++i) {
        if (mark[static_cast<size_t>(i)] != 0) out.push_back(i);
    }
    return out;
}

inline SpatialRefreshMode decide_refresh_mode(int total_tiles, int dirty_count, int vit_tile_count,
                                              int turns_since_refresh, bool has_prior_frame,
                                              bool force_full_refresh,
                                              const SpatialPatchPolicy& policy) noexcept {
    if (!has_prior_frame || force_full_refresh || total_tiles <= 0) {
        return SpatialRefreshMode::FullRefresh;
    }
    if (policy.max_turns_before_refresh > 0 && turns_since_refresh >= policy.max_turns_before_refresh) {
        return SpatialRefreshMode::FullRefresh;
    }
    if (dirty_count <= 0) {
        return SpatialRefreshMode::StaticAnchor;
    }
    const double ratio = static_cast<double>(vit_tile_count) / static_cast<double>(total_tiles);
    if (ratio <= policy.sparse_vit_max_ratio) {
        return SpatialRefreshMode::SparseVit;
    }
    return SpatialRefreshMode::FullRefresh;
}

inline uint64_t hash_tile_bf16(const uint16_t* data, size_t count) noexcept {
    // 64-bit FNV-1a over 64-bit words of a single tile's BF16 embedding (~7 KiB, ~1 us).
    uint64_t h = 14695981039346656037ull;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    size_t bytes = count * sizeof(uint16_t);
    while (bytes >= 8) {
        uint64_t w = 0;
        std::memcpy(&w, p, 8);
        h ^= w;
        h *= 1099511628211ull;
        p += 8;
        bytes -= 8;
    }
    while (bytes-- > 0) {
        h ^= *p++;
        h *= 1099511628211ull;
    }
    return h;
}

inline Sha256Digest hash_visual_tile_hashes(int grid_h, int grid_w,
                                            const std::vector<int32_t>& sparse_tile_ids,
                                            const std::vector<uint64_t>& tile_hashes) {
    // Fast deterministic content identity over geometry + tile coordinates + per-tile 64-bit hashes.
    // Hashing 16 KiB of tile hashes instead of 14.6 MiB of raw BF16 saves ~30-35 ms CPU per 1080p frame.
    const size_t n_tiles = sparse_tile_ids.empty() ? tile_hashes.size() : sparse_tile_ids.size();
    const size_t meta_bytes = 2 * sizeof(int32_t) + sparse_tile_ids.size() * sizeof(int32_t);
    std::vector<uint8_t> buf(meta_bytes + n_tiles * sizeof(uint64_t));
    int32_t dims[2] = {grid_h, grid_w};
    std::memcpy(buf.data(), dims, sizeof(dims));
    size_t off = sizeof(dims);
    if (!sparse_tile_ids.empty()) {
        std::memcpy(buf.data() + off, sparse_tile_ids.data(), sparse_tile_ids.size() * sizeof(int32_t));
        off += sparse_tile_ids.size() * sizeof(int32_t);
        for (int32_t tid : sparse_tile_ids) {
            const uint64_t th = (tid >= 0 && (size_t)tid < tile_hashes.size()) ? tile_hashes[(size_t)tid] : 0ull;
            std::memcpy(buf.data() + off, &th, sizeof(th));
            off += sizeof(th);
        }
    } else if (!tile_hashes.empty()) {
        std::memcpy(buf.data() + off, tile_hashes.data(), tile_hashes.size() * sizeof(uint64_t));
    }
    return sha256_bytes(buf);
}

inline Sha256Digest hash_visual_result(int grid_h, int grid_w,
                                       const std::vector<int32_t>& sparse_tile_ids,
                                       const std::vector<uint16_t>& embeds_bf16) {
    // Fallback digest helper for unaligned/non-cached frames.
    const size_t meta_bytes = 2 * sizeof(int32_t) + sparse_tile_ids.size() * sizeof(int32_t);
    const size_t emb_bytes = embeds_bf16.size() * sizeof(uint16_t);
    std::vector<uint8_t> buf(meta_bytes + emb_bytes);
    int32_t dims[2] = {grid_h, grid_w};
    std::memcpy(buf.data(), dims, sizeof(dims));
    size_t off = sizeof(dims);
    if (!sparse_tile_ids.empty()) {
        std::memcpy(buf.data() + off, sparse_tile_ids.data(), sparse_tile_ids.size() * sizeof(int32_t));
        off += sparse_tile_ids.size() * sizeof(int32_t);
    }
    if (emb_bytes > 0) {
        std::memcpy(buf.data() + off, embeds_bf16.data(), emb_bytes);
    }
    return sha256_bytes(buf);
}

// Validates raw-frame dimensions/stride against the bytes actually supplied by the caller before any
// encoder or cache copies height * stride bytes. A zero or negative stride means tightly packed rows;
// positive strides too large for the payload fail closed without overflowing size_t.
inline bool validate_raw_frame_payload(int width, int height, int stride_bytes, RawPixelFormat fmt,
                                       size_t payload_bytes, int& effective_stride, std::string& err) {
    constexpr int kMaxRawDimension = 16384;
    if (width <= 0 || height <= 0 || width > kMaxRawDimension || height > kMaxRawDimension) {
        err = "SpatialPatchCache: invalid raw frame dimensions";
        return false;
    }
    const size_t ch = static_cast<size_t>(raw_pixel_bytes(fmt));
    const size_t min_stride = static_cast<size_t>(width) * ch;
    const size_t stride = stride_bytes > 0 ? static_cast<size_t>(stride_bytes) : min_stride;
    if (stride < min_stride) {
        err = "SpatialPatchCache: stride_bytes smaller than row width";
        return false;
    }
    if (stride > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        stride > payload_bytes / static_cast<size_t>(height)) {
        err = "SpatialPatchCache: pixel buffer smaller than height * stride";
        return false;
    }
    effective_stride = static_cast<int>(stride);
    return true;
}

} // namespace spatial

// Session-scoped 32x32 super-patch spatial vision cache for real-time CUA loops.
// Keeps per-session reference pixels + cached BF16 visual embeddings in host RAM (0 idle VRAM),
// runs GPU 32x32 dirty-tile diffing and Sparse ViT when motion is localized, and enforces a
// periodic full-frame refresh drift guard.
class SpatialPatchCache {
public:
    explicit SpatialPatchCache(SpatialPatchPolicy policy = {}, size_t max_sessions = 16)
        : policy_(policy), max_sessions_(std::max<size_t>(1, max_sessions)) {}

    const SpatialPatchPolicy& policy() const noexcept { return policy_; }

    void drop_session(const std::string& session_id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(session_id);
        if (it == index_.end()) return;
        lru_.erase(it->second);
        index_.erase(it);
    }

    size_t session_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return lru_.size();
    }

    bool ingest_raw_frame(Qwen4VisionEncoder& enc,
                          const std::string& session_id,
                          const uint8_t* pixels, size_t pixels_bytes, int width, int height, int stride_bytes,
                          RawPixelFormat fmt,
                          bool force_full_refresh,
                          bool emit_sparse_delta,
                          SpatialIngestResult& out,
                          std::string& err) {
        using Clock = std::chrono::steady_clock;
        auto ms_since = [](Clock::time_point a, Clock::time_point b) -> double {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t0 = Clock::now();
        const int factor = enc.cfg_.patch_size * enc.cfg_.spatial_merge_size; // 32
        if (!pixels) {
            err = "SpatialPatchCache: invalid raw frame dimensions";
            return false;
        }
        int effective_stride = 0;
        if (!spatial::validate_raw_frame_payload(width, height, stride_bytes, fmt, pixels_bytes,
                                                 effective_stride, err)) {
            return false;
        }
        stride_bytes = effective_stride;

        const bool aligned = (width % factor == 0) && (height % factor == 0) &&
                             (int64_t)width * height >= enc.cfg_.min_pixels &&
                             (int64_t)width * height <= enc.cfg_.max_pixels;
        const size_t frame_bytes = (size_t)height * (size_t)stride_bytes;
        const int out_dim = enc.cfg_.out_hidden_size;

        // If unaligned, empty session_id, or sparse kernels unavailable -> full encode fallback.
        if (!aligned || session_id.empty() || !enc.has_sparse_kernels()) {
            auto embeds = std::make_shared<std::vector<uint16_t>>();
            int gh = 0, gw = 0;
            Qwen4VisionTiming tm{};
            if (!enc.encode_raw_frame(pixels, width, height, stride_bytes, fmt, gh, gw, *embeds, err, &tm)) {
                return false;
            }
            out = SpatialIngestResult{};
            out.grid_h = gh;
            out.grid_w = gw;
            out.full_tokens = (gh / 2) * (gw / 2);
            out.num_tokens = out.full_tokens;
            out.sparse = false;
            out.mode = SpatialRefreshMode::FullRefresh;
            out.digest = spatial::hash_visual_result(gh, gw, {}, *embeds);
            out.embeds_bf16 = std::move(embeds);
            out.timing = tm;
            return true;
        }

        const int grid_h = height / enc.cfg_.patch_size;
        const int grid_w = width / enc.cfg_.patch_size;
        const int blocks_h = grid_h / 2;
        const int blocks_w = grid_w / 2;
        const int total_tiles = blocks_h * blocks_w;

        std::lock_guard<std::mutex> lk(mu_);
        Session& sess = touch_session_locked(session_id);
        const bool same_geom = sess.valid && sess.width == width && sess.height == height &&
                               sess.stride_bytes == stride_bytes && sess.fmt == fmt &&
                               sess.prev_pixels.size() == frame_bytes &&
                               sess.cached_embeds &&
                               sess.cached_embeds->size() == (size_t)total_tiles * (size_t)out_dim &&
                               sess.tile_hashes.size() == (size_t)total_tiles;

        double diff_ms = 0.0;
        std::vector<int32_t> dirty_ids;
        std::vector<int32_t> update_ids;
        std::vector<int32_t> vit_ids;
        SpatialRefreshMode mode = SpatialRefreshMode::FullRefresh;
        if (same_geom && !force_full_refresh) {
            const auto td0 = Clock::now();
            std::vector<uint8_t> dirty_mask;
            enc.diff_raw_frames_32x32(pixels, sess.prev_pixels.data(), width, height, stride_bytes, fmt,
                                      policy_.l1_threshold_per_tile, dirty_mask);
            dirty_ids = spatial::extract_dirty_tile_ids(dirty_mask);
            update_ids = spatial::expand_tile_halo(dirty_ids, blocks_h, blocks_w, policy_.halo_radius);
            diff_ms = ms_since(td0, Clock::now());
            mode = spatial::decide_refresh_mode(total_tiles, (int)dirty_ids.size(), (int)update_ids.size(),
                                                sess.turns_since_refresh, true, false, policy_);
            if (mode == SpatialRefreshMode::SparseVit) {
                vit_ids = spatial::merge_global_anchors(update_ids, blocks_h, blocks_w,
                                                        policy_.global_anchor_rows, policy_.global_anchor_cols);
            }
        }

        out = SpatialIngestResult{};
        out.grid_h = grid_h;
        out.grid_w = grid_w;
        out.full_tokens = total_tiles;
        out.mode = mode;

        if (mode == SpatialRefreshMode::StaticAnchor) {
            ++sess.turns_since_refresh;
            out.timing.diff_ms = diff_ms;
            out.timing.grid_h = grid_h;
            out.timing.grid_w = grid_w;
            out.timing.num_tokens = total_tiles;
            out.timing.dirty_tokens = 0;
            out.timing.cache_hit = true;
            if (emit_sparse_delta && policy_.emit_sparse_llm_tokens) {
                // Emit 1 anchor tile (tile 0) so the prompt carries a valid minimal visual marker (0 ms ViT).
                out.sparse = true;
                out.sparse_tile_ids = {0};
                out.num_tokens = 1;
                auto emb = std::make_shared<std::vector<uint16_t>>((size_t)out_dim);
                std::memcpy(emb->data(), sess.cached_embeds->data(), (size_t)out_dim * sizeof(uint16_t));
                out.digest = spatial::hash_visual_tile_hashes(grid_h, grid_w, out.sparse_tile_ids, sess.tile_hashes);
                out.embeds_bf16 = std::move(emb);
            } else {
                out.sparse = false;
                out.num_tokens = total_tiles;
                // Zero-copy shared snapshot of immutable cached_embeds (COW on next mutation).
                out.digest = sess.full_digest;
                out.embeds_bf16 = sess.cached_embeds;
            }
            out.timing.total_ms = ms_since(t0, Clock::now());
            return true;
        }

        if (mode == SpatialRefreshMode::SparseVit) {
            std::vector<uint16_t> vit_embeds;
            Qwen4VisionTiming tm{};
            if (!enc.encode_raw_frame_sparse_tiles(pixels, width, height, stride_bytes, fmt,
                                                   vit_ids, vit_embeds, err, &tm)) {
                return false;
            }
            // Copy-on-write if a previous FrameIngestStore entry still holds a reference to cached_embeds.
            if (sess.cached_embeds.use_count() > 1) {
                sess.cached_embeds = std::make_shared<std::vector<uint16_t>>(*sess.cached_embeds);
            }
            // Refresh cached full-frame embeddings and per-tile hashes ONLY for update_ids (dirty + halo),
            // leaving read-only global anchor context tiles untouched in the cache.
            size_t ui = 0;
            for (size_t i = 0; i < vit_ids.size() && ui < update_ids.size(); ++i) {
                const int32_t tid = vit_ids[i];
                if (tid != update_ids[ui]) continue;
                ++ui;
                uint16_t* dst = sess.cached_embeds->data() + (size_t)tid * (size_t)out_dim;
                std::memcpy(dst, vit_embeds.data() + i * (size_t)out_dim, (size_t)out_dim * sizeof(uint16_t));
                sess.tile_hashes[(size_t)tid] = spatial::hash_tile_bf16(dst, (size_t)out_dim);
            }
            std::memcpy(sess.prev_pixels.data(), pixels, frame_bytes);
            ++sess.turns_since_refresh;
            sess.full_digest = spatial::hash_visual_tile_hashes(grid_h, grid_w, {}, sess.tile_hashes);

            tm.diff_ms = diff_ms;
            tm.dirty_tokens = static_cast<int>(dirty_ids.size());
            if (emit_sparse_delta && policy_.emit_sparse_llm_tokens) {
                out.sparse = true;
                out.sparse_tile_ids = dirty_ids;
                out.num_tokens = static_cast<int>(dirty_ids.size());
                auto emb = std::make_shared<std::vector<uint16_t>>((size_t)dirty_ids.size() * (size_t)out_dim);
                for (size_t i = 0; i < dirty_ids.size(); ++i) {
                    const int32_t tid = dirty_ids[i];
                    std::memcpy(emb->data() + i * (size_t)out_dim,
                                sess.cached_embeds->data() + (size_t)tid * (size_t)out_dim,
                                (size_t)out_dim * sizeof(uint16_t));
                }
                out.digest = spatial::hash_visual_tile_hashes(grid_h, grid_w, out.sparse_tile_ids, sess.tile_hashes);
                out.embeds_bf16 = std::move(emb);
            } else {
                out.sparse = false;
                out.num_tokens = total_tiles;
                out.digest = sess.full_digest;
                out.embeds_bf16 = sess.cached_embeds;
            }
            tm.total_ms = ms_since(t0, Clock::now());
            out.timing = tm;
            return true;
        }

        // FullRefresh path
        auto full_emb = std::make_shared<std::vector<uint16_t>>();
        int gh = 0, gw = 0;
        Qwen4VisionTiming tm{};
        if (!enc.encode_raw_frame(pixels, width, height, stride_bytes, fmt, gh, gw, *full_emb, err, &tm)) {
            return false;
        }
        sess.width = width;
        sess.height = height;
        sess.stride_bytes = stride_bytes;
        sess.fmt = fmt;
        sess.prev_pixels.assign(pixels, pixels + frame_bytes);
        sess.cached_embeds = full_emb;
        sess.tile_hashes.resize((size_t)total_tiles);
        for (int t = 0; t < total_tiles; ++t) {
            sess.tile_hashes[(size_t)t] =
                spatial::hash_tile_bf16(full_emb->data() + (size_t)t * (size_t)out_dim, (size_t)out_dim);
        }
        sess.full_digest = spatial::hash_visual_tile_hashes(grid_h, grid_w, {}, sess.tile_hashes);
        sess.turns_since_refresh = 0;
        sess.valid = true;

        tm.diff_ms = diff_ms;
        tm.total_ms = ms_since(t0, Clock::now());
        out.sparse = false;
        out.num_tokens = total_tiles;
        out.digest = sess.full_digest;
        out.embeds_bf16 = std::move(full_emb);
        out.timing = tm;
        return true;
    }

private:
    struct Session {
        std::string id;
        int width = 0;
        int height = 0;
        int stride_bytes = 0;
        RawPixelFormat fmt = RawPixelFormat::Rgb24;
        int turns_since_refresh = 0;
        bool valid = false;
        std::vector<uint8_t> prev_pixels;
        std::shared_ptr<std::vector<uint16_t>> cached_embeds;
        std::vector<uint64_t> tile_hashes;
        Sha256Digest full_digest{};
    };

    Session& touch_session_locked(const std::string& id) {
        auto it = index_.find(id);
        if (it != index_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            return lru_.front();
        }
        if (lru_.size() >= max_sessions_) {
            index_.erase(lru_.back().id);
            lru_.pop_back();
        }
        lru_.push_front(Session{id, 0, 0, 0, RawPixelFormat::Rgb24, 0, false, {}, nullptr, {}, {}});
        index_[id] = lru_.begin();
        return lru_.front();
    }

    SpatialPatchPolicy policy_;
    size_t max_sessions_ = 16;
    mutable std::mutex mu_;
    std::list<Session> lru_;
    std::unordered_map<std::string, std::list<Session>::iterator> index_;
};

} // namespace xe2
