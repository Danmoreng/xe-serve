#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "qwen4_vision.hpp"

namespace xe2 {

// Complete per-rank hybrid state snapshot for Qwen4-35B-A3B at exact prefix length `len` (tokens [0..len-1]).
// Covers every mutable GPU buffer read by subsequent forward_batch / mtp_forward calls:
//   - Layer 1 PLE conv1d ring
//   - 30 GDN linear layers: recurrent S_state + conv_ring
//   - 10 QSA sparse-attention layers: k_cache[0..len-1], v_cache[0..len-1], idx_raw_k_ring, idx_k_pool[0..ceil(len/4)-1]
//   - Optional rank-0 MTP layer: k_cache, v_cache, idx_raw_k_ring, idx_k_pool
struct Q4RankSnapshot {
    int len = 0;
    bool has_mtp = false;
    std::vector<uint8_t> ple_conv_ring;
    std::vector<std::vector<uint8_t>> S_state;        // [num_layers] (non-empty for linear layers)
    std::vector<std::vector<uint8_t>> conv_ring;      // [num_layers]
    std::vector<std::vector<uint8_t>> k_cache;        // [num_layers] (non-empty for QSA layers)
    std::vector<std::vector<uint8_t>> v_cache;        // [num_layers]
    std::vector<std::vector<uint8_t>> idx_raw_k_ring; // [num_layers]
    std::vector<std::vector<uint8_t>> idx_k_pool;     // [num_layers]
    std::vector<uint8_t> mtp_k_cache;
    std::vector<uint8_t> mtp_v_cache;
    std::vector<uint8_t> mtp_idx_raw_k_ring;
    std::vector<uint8_t> mtp_idx_k_pool;

    size_t bytes() const {
        size_t tot = ple_conv_ring.size() + mtp_k_cache.size() + mtp_v_cache.size() +
                     mtp_idx_raw_k_ring.size() + mtp_idx_k_pool.size();
        for (const auto& v : S_state) tot += v.size();
        for (const auto& v : conv_ring) tot += v.size();
        for (const auto& v : k_cache) tot += v.size();
        for (const auto& v : v_cache) tot += v.size();
        for (const auto& v : idx_raw_k_ring) tot += v.size();
        for (const auto& v : idx_k_pool) tot += v.size();
        return tot;
    }
};

struct Q4PrefixEntry {
    std::vector<int32_t> tokens;
    std::vector<Qwen4ImageKey> images;
    bool has_mtp = false;
    bool has_dflash = false;
    std::vector<Q4RankSnapshot> ranks;
    std::vector<std::vector<uint8_t>> df_k_cache; // [num_df_layers] when has_dflash
    std::vector<std::vector<uint8_t>> df_v_cache;
    uint64_t lru_tick = 0;
    size_t total_bytes = 0;

    void recompute_bytes() {
        size_t tot = tokens.size() * sizeof(int32_t) + images.size() * sizeof(Qwen4ImageKey);
        for (const auto& r : ranks) tot += r.bytes();
        for (const auto& v : df_k_cache) tot += v.size();
        for (const auto& v : df_v_cache) tot += v.size();
        total_bytes = tot;
    }
};

inline bool match_image_prefix(const std::vector<Qwen4ImageKey>& cached,
                               const std::vector<Qwen4ImageKey>& requested, size_t n) {
    const auto end = std::lower_bound(requested.begin(), requested.end(), (int)n,
                                      [](const Qwen4ImageKey& image, int pos) { return image.start < pos; });
    return std::equal(cached.begin(), cached.end(), requested.begin(), end);
}

// Tracks the exact committed token sequence currently resident in a live GPU slot (Tier-1 zero-copy reuse).
struct Q4LiveSlotState {
    std::vector<int32_t> tokens;
    std::vector<Qwen4ImageKey> images;
    bool has_mtp = false;
    bool has_dflash = false;
    bool valid = false;
    uint64_t last_used_tick = 0;

    void invalidate() {
        tokens.clear();
        images.clear();
        has_mtp = false;
        has_dflash = false;
        valid = false;
    }

    // Returns exact strict-prefix match length (always < prompt.size() so >= 1 fresh token runs for logits), or 0.
    int match_strict_prefix(const std::vector<int>& prompt, bool need_mtp, bool need_dflash,
                            const std::vector<Qwen4ImageKey>& requested_images = {}) const {
        if (!valid || tokens.empty()) return 0;
        if (need_mtp && !has_mtp) return 0;
        if (need_dflash && !has_dflash) return 0;
        const size_t n = tokens.size();
        if (n >= prompt.size()) return 0;
        if (!match_image_prefix(images, requested_images, n)) return 0;
        if (std::memcmp(tokens.data(), prompt.data(), n * sizeof(int32_t)) != 0) return 0;
        return (int)n;
    }
};

class Q4PrefixCache {
    mutable std::mutex mu_;
    bool enabled_ = true;
    size_t max_bytes_ = 0;
    size_t cur_bytes_ = 0;
    uint64_t tick_ = 0;
    std::vector<std::shared_ptr<Q4PrefixEntry>> entries_;

public:
    uint64_t hits_live = 0;
    uint64_t hits_snap = 0;
    uint64_t misses = 0;
    uint64_t saved_tokens = 0;

    // Auto-select host-RAM LRU budget from /proc/meminfo MemAvailable:
    //   - < 8 GiB available -> 0 MiB (safe on 8-16 GB RAM hosts; Tier-1 live GPU slot reuse still stays ON!)
    //   - >= 8 GiB available -> min(4096 MiB, 25% of MemAvailable)
    static size_t auto_budget_bytes() {
        std::ifstream f("/proc/meminfo");
        std::string line;
        size_t avail_kb = 0;
        while (std::getline(f, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                unsigned long long kb = 0;
                if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1) avail_kb = (size_t)kb;
                break;
            }
        }
        size_t avail_bytes = avail_kb * 1024ULL;
        if (avail_bytes < (8ULL << 30)) return 0;
        size_t quarter = avail_bytes / 4;
        size_t cap = 4096ULL << 20;
        return std::min(quarter, cap);
    }

    Q4PrefixCache(bool enabled = true, int64_t budget_mb = -1) : enabled_(enabled) {
        if (!enabled_) {
            max_bytes_ = 0;
        } else if (budget_mb < 0) {
            max_bytes_ = auto_budget_bytes();
        } else {
            max_bytes_ = (size_t)budget_mb << 20;
        }
    }

    bool enabled() const { return enabled_; }
    size_t max_bytes() const { return max_bytes_; }
    size_t cur_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cur_bytes_;
    }
    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    bool should_save(int n_prompt, int matched_len) const {
        if (!enabled_ || max_bytes_ == 0) return false;
        if (n_prompt < 32) return false;
        return (n_prompt - matched_len) >= 16;
    }

    std::shared_ptr<const Q4PrefixEntry> find_best(const std::vector<int>& prompt,
                                                   bool need_mtp, bool need_dflash,
                                                   const std::vector<Qwen4ImageKey>& requested_images = {}) {
        if (!enabled_ || max_bytes_ == 0 || prompt.size() < 2) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        std::shared_ptr<Q4PrefixEntry> best;
        size_t best_len = 0;
        for (auto& e : entries_) {
            if (need_mtp && !e->has_mtp) continue;
            if (need_dflash && !e->has_dflash) continue;
            const size_t n = e->tokens.size();
            if (n == 0 || n >= prompt.size() || n <= best_len) continue;
            if (!match_image_prefix(e->images, requested_images, n)) continue;
            if (std::memcmp(e->tokens.data(), prompt.data(), n * sizeof(int32_t)) == 0) {
                best_len = n;
                best = e;
            }
        }
        if (best) best->lru_tick = ++tick_;
        return best;
    }

    bool put(std::shared_ptr<Q4PrefixEntry> entry) {
        if (!enabled_ || max_bytes_ == 0 || !entry || entry->tokens.empty()) return false;
        entry->recompute_bytes();
        if (entry->total_bytes > max_bytes_) return false;
        std::lock_guard<std::mutex> lk(mu_);
        // Replace existing entry with identical key (tokens, has_mtp, has_dflash)
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e->has_mtp == entry->has_mtp && e->has_dflash == entry->has_dflash &&
                e->images == entry->images &&
                e->tokens.size() == entry->tokens.size() &&
                std::memcmp(e->tokens.data(), entry->tokens.data(), e->tokens.size() * sizeof(int32_t)) == 0) {
                cur_bytes_ -= e->total_bytes;
                entries_.erase(entries_.begin() + (ptrdiff_t)i);
                break;
            }
        }
        // Evict LRU entries until entry fits within max_bytes_
        while (!entries_.empty() && cur_bytes_ + entry->total_bytes > max_bytes_) {
            size_t victim = 0;
            for (size_t i = 1; i < entries_.size(); ++i) {
                if (entries_[i]->lru_tick < entries_[victim]->lru_tick) victim = i;
            }
            cur_bytes_ -= entries_[victim]->total_bytes;
            entries_.erase(entries_.begin() + (ptrdiff_t)victim);
        }
        if (cur_bytes_ + entry->total_bytes > max_bytes_) return false;
        entry->lru_tick = ++tick_;
        cur_bytes_ += entry->total_bytes;
        entries_.push_back(std::move(entry));
        return true;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        cur_bytes_ = 0;
    }
};

} // namespace xe2
