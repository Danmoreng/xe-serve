// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

// Multi-slot host-RAM prefix cache and active-session snapshot storage for Muse-Glimmer-1.5.
//
// Design:
//   - Global attention KV layers (linear positions [0..len)) are stored per rank in immutable
//     4096-token blocks (MuseGlobalBlock) backed by Q4PageBytes (mmap/munmap -> immediate RSS
//     return on eviction). Complete 4096-token blocks shared along a matching token+image prefix
//     are copy-on-write shared across entries via std::shared_ptr (zero redundant D2H DMA and
//     zero duplicate host RAM).
//   - Bounded SWA-2048 rings (44 layers) and optional DFlash-2 SWA-2048 rings (5 layers) are
//     stored de-rotated in position order [lo, len) inside one Q4PageBytes buffer per rank.
//   - Every block and ring tail carries a 4-lane 64-bit integrity checksum verified before any
//     H2D device write (fail-closed restore).
//   - Vision prompts tag each image span with (prompt_pos, num_tokens, Sha256Digest) so two
//     prompts with identical <|patch|> token IDs but different images never falsely collide.

#include "host_page_alloc.hpp"
#include "host_util.hpp"
#include "qwen4_image_cache.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xe2 {

inline constexpr int kMuseRamBlockTokens = 4096;
inline constexpr uint64_t kMuseRamSafetyFloorBytes = 4ULL << 30; // Keep >= 4 GiB OS MemAvailable

struct MuseImageTag {
    int prompt_pos = 0;
    int num_tokens = 0;
    Sha256Digest digest{};

    bool operator==(const MuseImageTag&) const = default;
};

// Longest common prefix length (<= limit) of two token sequences where every image span
// overlapping [0, L) matches identically in position, length, and SHA-256 digest, and L never
// cuts inside an image span.
inline int muse_prefix_lcp(const std::vector<int32_t>& a_tok,
                           const std::vector<MuseImageTag>& a_img,
                           const std::vector<int32_t>& b_tok,
                           const std::vector<MuseImageTag>& b_img,
                           int limit) {
    int lim = std::min({(int)a_tok.size(), (int)b_tok.size(), limit});
    if (lim <= 0) return 0;
    int lcp = 0;
    while (lcp < lim && a_tok[(size_t)lcp] == b_tok[(size_t)lcp]) ++lcp;
    if (lcp == 0) return 0;

    // Validate image tags starting before lcp (tags are sorted by prompt_pos).
    size_t ia = 0, ib = 0;
    while (ia < a_img.size() || ib < b_img.size()) {
        const bool has_a = ia < a_img.size() && a_img[ia].prompt_pos < lcp;
        const bool has_b = ib < b_img.size() && b_img[ib].prompt_pos < lcp;
        if (!has_a && !has_b) break;
        if (has_a && !has_b) {
            lcp = std::min(lcp, a_img[ia].prompt_pos);
            break;
        }
        if (!has_a && has_b) {
            lcp = std::min(lcp, b_img[ib].prompt_pos);
            break;
        }
        if (!(a_img[ia] == b_img[ib])) {
            lcp = std::min(lcp, std::min(a_img[ia].prompt_pos, b_img[ib].prompt_pos));
            break;
        }
        const int span_end = a_img[ia].prompt_pos + a_img[ia].num_tokens;
        if (span_end > lcp) {
            // Never slice inside an image patch run.
            lcp = std::min(lcp, a_img[ia].prompt_pos);
            break;
        }
        ++ia;
        ++ib;
    }
    return lcp;
}

inline std::vector<MuseImageTag> muse_slice_image_tags(const std::vector<MuseImageTag>& tags, int len) {
    std::vector<MuseImageTag> out;
    for (const auto& t : tags) {
        if (t.prompt_pos + t.num_tokens <= len) out.push_back(t);
        else break;
    }
    return out;
}

inline uint64_t muse_ram_checksum(const uint8_t* p, size_t n) {
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
    uint64_t h[4] = {
        0x243F6A8885A308D3ull, 0x13198A2E03707344ull,
        0xA4093822299F31D0ull, 0x082EFA98EC4E6C89ull,
    };
    auto mix = [](uint64_t a, uint64_t w) {
        a ^= w;
        a = (a << 31) | (a >> 33);
        return a * kMul;
    };
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        for (int j = 0; j < 4; ++j) {
            uint64_t w;
            std::memcpy(&w, p + i + 8 * j, 8);
            h[j] = mix(h[j], w);
        }
    }
    uint64_t tail = 0;
    for (size_t k = 0; i < n; ++i, ++k) {
        if (k == 8) {
            h[0] = mix(h[0], tail);
            tail = 0;
            k = 0;
        }
        tail |= (uint64_t)p[i] << (8 * k);
    }
    uint64_t r = mix(h[0], tail) ^ mix(h[1], (uint64_t)n);
    r = mix(r, h[2]) ^ mix(h[3], r);
    return r ^ (r >> 29);
}

struct MuseGlobalBlock {
    int row0 = 0;
    int rows = 0;
    Q4PageBytes data;
    uint64_t checksum = 0;
};
using MuseGlobalBlockRef = std::shared_ptr<const MuseGlobalBlock>;

struct MuseRankRingTail {
    int cur_pos = 0;
    int swa_lo = 0;
    int swa_valid = 0;
    int df_lo = 0;
    int df_valid = 0;
    Q4PageBytes data;
    uint64_t checksum = 0;
};

struct MuseRankSlotSnap {
    int lb = 0;
    int le = 0;
    int tp_rank = 0;
    int tp_size = 1;
    bool has_dflash = false;
    std::vector<MuseGlobalBlockRef> blocks; // ascending, contiguous [0..len)
    MuseRankRingTail rings;
};

struct MuseSlotSnapshot {
    std::vector<int32_t> tokens;
    std::vector<MuseImageTag> image_tags;
    bool has_dflash = false;
    int swa_window = 2048;
    int df_window = 2048;
    std::vector<MuseRankSlotSnap> ranks;
    uint64_t lru_tick = 0;

    int len() const { return (int)tokens.size(); }

    size_t unshared_bytes() const {
        size_t tot = 0;
        for (const auto& rk : ranks) {
            tot += rk.rings.data.size();
            for (const auto& b : rk.blocks) {
                if (b) tot += b->data.size();
            }
        }
        return tot;
    }

    bool covers_restore(int target_len) const {
        if (target_len <= 0 || target_len > len() || ranks.empty()) return false;
        const int need_swa_lo = std::max(0, target_len - swa_window);
        const int need_df_lo = std::max(0, target_len - df_window);
        for (const auto& rk : ranks) {
            if (rk.rings.cur_pos < target_len) return false;
            if (rk.rings.swa_lo > need_swa_lo) return false;
            if (has_dflash && rk.rings.df_lo > need_df_lo) return false;
        }
        return true;
    }
};

struct MuseRamCacheStats {
    uint64_t hits_live = 0;
    uint64_t hits_ram = 0;
    uint64_t misses = 0;
    uint64_t captures = 0;
    uint64_t evictions = 0;
    uint64_t parks = 0;
    uint64_t unparks = 0;
    uint64_t saved_tokens = 0;
    uint64_t d2h_bytes = 0;
    uint64_t h2d_bytes = 0;
};

class MuseRamPrefixCache {
public:
    explicit MuseRamPrefixCache(size_t budget_bytes, size_t safety_floor_bytes = kMuseRamSafetyFloorBytes)
        : budget_bytes_(budget_bytes), safety_floor_bytes_(safety_floor_bytes) {}

    bool enabled() const { return budget_bytes_ > 0; }
    size_t budget_bytes() const { return budget_bytes_; }
    size_t safety_floor_bytes() const { return safety_floor_bytes_; }
    size_t num_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }
    MuseRamCacheStats& stats() { return stats_; }
    const MuseRamCacheStats& stats() const { return stats_; }

    void set_nvme_promote(std::function<void(const std::vector<int32_t>&)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        nvme_promote_ = std::move(fn);
    }

    std::vector<std::shared_ptr<const MuseSlotSnapshot>> ram_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::shared_ptr<const MuseSlotSnapshot>> out;
        out.reserve(entries_.size());
        for (const auto& e : entries_) out.push_back(e);
        return out;
    }

    // Deduplicated host bytes currently held across all entries (shared COW blocks counted once).
    size_t resident_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return resident_bytes_locked();
    }

    // Best donor for COW block sharing during capture (may match up to full len).
    std::pair<std::shared_ptr<const MuseSlotSnapshot>, int> find_donor(
        const std::vector<int32_t>& tokens, const std::vector<MuseImageTag>& image_tags) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::shared_ptr<const MuseSlotSnapshot> best;
        int best_common = 0;
        const int lim = (int)tokens.size();
        for (const auto& e : entries_) {
            const int c = muse_prefix_lcp(e->tokens, e->image_tags, tokens, image_tags, lim);
            if (c > best_common) {
                best_common = c;
                best = e;
            }
        }
        return {std::move(best), best_common};
    }

    // Longest strictly-shorter restorable prefix of (prompt, image_tags) leaving >= 1 token to prefill.
    std::pair<std::shared_ptr<const MuseSlotSnapshot>, int> find_best(
        const std::vector<int32_t>& prompt, const std::vector<MuseImageTag>& image_tags,
        bool require_dflash) {
        const int lim = (int)prompt.size() - 1;
        if (!enabled() || lim <= 0) return {nullptr, 0};

        auto scan_locked = [&]() -> std::pair<std::shared_ptr<MuseSlotSnapshot>, int> {
            std::shared_ptr<MuseSlotSnapshot> best;
            int best_len = 0;
            for (const auto& e : entries_) {
                if (require_dflash && !e->has_dflash) continue;
                const int c = muse_prefix_lcp(e->tokens, e->image_tags, prompt, image_tags, lim);
                if (c > best_len && e->covers_restore(c)) {
                    best_len = c;
                    best = e;
                }
            }
            if (best) best->lru_tick = ++tick_;
            return {best, best_len};
        };

        std::function<void(const std::vector<int32_t>&)> promote_fn;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto hit = scan_locked();
            if (hit.first) return hit;
            promote_fn = nvme_promote_;
        }
        if (promote_fn) {
            promote_fn(prompt);
            std::lock_guard<std::mutex> lk(mu_);
            return scan_locked();
        }
        return {nullptr, 0};
    }

    bool contains_exact(const std::vector<int32_t>& tokens, const std::vector<MuseImageTag>& image_tags) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : entries_) {
            if (e->tokens == tokens && e->image_tags == image_tags) return true;
        }
        return false;
    }

    bool insert(std::shared_ptr<MuseSlotSnapshot> snap) {
        return insert_impl(std::move(snap), true);
    }

    // Insert a snapshot promoted from Tier-3 NVMe into Tier-2 RAM (without counting as a new D2H capture).
    bool insert_loaded(std::shared_ptr<MuseSlotSnapshot> snap) {
        return insert_impl(std::move(snap), false);
    }

    void drop(const MuseSlotSnapshot* target) {
        std::lock_guard<std::mutex> lk(mu_);
        std::erase_if(entries_, [target](const auto& e) { return e.get() == target; });
    }

    // Evict LRU cache entries if needed so at least `need_bytes` (+ safety floor) is free for parking.
    void evict_for_headroom(size_t need_bytes, uint64_t (*avail_fn)() = &mem_available_bytes) {
        if (!avail_fn) return;
        std::lock_guard<std::mutex> lk(mu_);
        while (!entries_.empty()) {
            const uint64_t avail = avail_fn();
            if (avail == 0) break; // unavailable /proc/meminfo
            if (avail >= need_bytes + safety_floor_bytes_) break;
            evict_one_lru_locked(nullptr);
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
    }

private:
    size_t budget_bytes_ = 0;
    size_t safety_floor_bytes_ = kMuseRamSafetyFloorBytes;
    uint64_t tick_ = 0;
    MuseRamCacheStats stats_;
    mutable std::mutex mu_;
    std::vector<std::shared_ptr<MuseSlotSnapshot>> entries_;
    std::function<void(const std::vector<int32_t>&)> nvme_promote_;

    size_t resident_bytes_locked() const {
        std::unordered_set<const MuseGlobalBlock*> seen;
        size_t total = 0;
        for (const auto& e : entries_) {
            for (const auto& rk : e->ranks) {
                total += rk.rings.data.size();
                for (const auto& b : rk.blocks) {
                    if (b && seen.insert(b.get()).second) total += b->data.size();
                }
            }
        }
        return total;
    }

    bool insert_impl(std::shared_ptr<MuseSlotSnapshot> snap, bool count_capture) {
        if (!enabled() || !snap || snap->len() <= 0) return false;
        if (snap->unshared_bytes() > budget_bytes_) return false;
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : entries_) {
            if (e->tokens == snap->tokens && e->image_tags == snap->image_tags) {
                e->lru_tick = ++tick_;
                return true;
            }
        }
        snap->lru_tick = ++tick_;
        entries_.push_back(std::move(snap));
        if (count_capture) ++stats_.captures;
        evict_to_budget_locked(entries_.back().get());
        return true;
    }

    void evict_one_lru_locked(const MuseSlotSnapshot* keep) {
        size_t victim = entries_.size();
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].get() == keep) continue;
            if (victim == entries_.size() || entries_[i]->lru_tick < entries_[victim]->lru_tick) {
                victim = i;
            }
        }
        if (victim < entries_.size()) {
            entries_.erase(entries_.begin() + (ptrdiff_t)victim);
            ++stats_.evictions;
        }
    }

    void evict_to_budget_locked(const MuseSlotSnapshot* keep) {
        while (resident_bytes_locked() > budget_bytes_ && entries_.size() > 1) {
            evict_one_lru_locked(keep);
        }
        // Also respect live OS MemAvailable floor so host RAM never runs dry.
        while (entries_.size() > 1) {
            const uint64_t avail = mem_available_bytes();
            if (avail == 0 || avail >= safety_floor_bytes_) break;
            evict_one_lru_locked(keep);
        }
    }
};

} // namespace xe2
