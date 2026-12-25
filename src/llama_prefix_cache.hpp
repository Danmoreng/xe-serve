// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Llama / Qwen dense Tier-2 host prefix cache, format llama_t2_v1.
//
// The dense Llama engine keeps no recurrent state between steps: its only cross-step state is
// the per-layer KV cache (K/V rows plus the per-(token, kv head) INT8 scales when --kv-quant
// int8). A snapshot of prefix length `len` is exactly rows [0, len) of every layer in one slot,
// stored in 1024-position copy-on-write blocks in host RAM. A full block whose token prefix
// matches an existing entry is shared (copy-on-write: blocks are immutable). Restoring copies the
// stored rows back into any slot's KV cache, bit-identical to having prefilled that prefix, so a
// restored request only prefills the remaining suffix.
//
// The device is reached through a compile-time seam (no vtable). `Dev` provides:
//   void read_rows(int layer, int plane, int slot, int pos0, int rows, uint8_t* dst);
//   void write_rows(int layer, int plane, int slot, int pos0, int rows, const uint8_t* src);
//   void flush();
// planes: 0 = K, 1 = V, 2 = K scale (INT8 only), 3 = V scale (INT8 only).
// Rows [pos0, pos0 + rows) never wrap (the cache has no sliding window).
#include "host_page_alloc.hpp"
#include "host_util.hpp"
#include "prefix_dma.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

inline constexpr uint32_t kLlamaT2FormatVersion = 1;
inline constexpr int kLlamaT2BlockTokens = 1024;
inline constexpr int kLlamaT2Planes = 4;

struct LlamaT2Identity {
    uint32_t format_version = kLlamaT2FormatVersion;
    uint32_t kv_int8 = 0;
    uint32_t num_layers = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t max_seq = 0;
    uint64_t model_fingerprint = 0;

    bool operator==(const LlamaT2Identity&) const = default;
};

inline void llama_t2_validate_identity(const LlamaT2Identity& id) {
    auto fail = [](const char* why) {
        throw std::runtime_error(std::string("llama_t2: invalid identity: ") + why);
    };
    if (id.format_version != kLlamaT2FormatVersion) fail("unknown format_version");
    if (id.kv_int8 > 1) fail("unknown kv_int8");
    if (id.num_layers == 0 || id.num_kv_heads == 0 || id.head_dim == 0 || id.max_seq == 0) fail("zero geometry");
}

// Fast 4-lane 64-bit checksum (integrity, not security).
inline uint64_t llama_t2_checksum(const uint8_t* p, size_t n) {
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
    uint64_t h[4] = {0x243F6A8885A308D3ull, 0x13198A2E03707344ull, 0xA4093822299F31D0ull, 0x082EFA98EC4E6C89ull};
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
        if (k == 8) { h[0] = mix(h[0], tail); tail = 0; k = 0; }
        tail |= (uint64_t)p[i] << (8 * k);
    }
    uint64_t r = mix(h[0], tail) ^ mix(h[1], (uint64_t)n);
    r = mix(r, h[2]) ^ mix(h[3], r);
    return r ^ (r >> 29);
}

// Host budget rule shared with the other Tier-2 caches: default min(4096 MiB, 25% of MemAvailable),
// require >= 8 GiB free, 0 disables. Explicit N clamps to 25% of MemAvailable.
inline size_t llama_t2_select_budget_bytes(size_t avail_bytes, int64_t budget_mb) {
    if (budget_mb == 0 || avail_bytes < (8ULL << 30)) return 0;
    const size_t quarter = avail_bytes / 4;
    const uint64_t requested_mb = budget_mb < 0 ? 4096 : (uint64_t)budget_mb;
    return requested_mb > (quarter >> 20) ? quarter : (size_t)(requested_mb << 20);
}

inline size_t llama_t2_mem_available_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? static_cast<size_t>(m.ullAvailPhys) : 0;
#else
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1) return (size_t)kb * 1024ULL;
            break;
        }
    }
    return 0;
#endif
}

struct LlamaT2Block {
    int row0 = 0;
    int rows = 0;
    Q4PageBytes bytes; // mmap-backed: an evicted block goes back to the kernel at once
    uint64_t checksum = 0;
};
using LlamaT2BlockRef = std::shared_ptr<const LlamaT2Block>;

struct LlamaT2Entry {
    std::vector<int> tokens; // the KV covers exactly these positions [0, len)
    LlamaT2Identity id;
    std::vector<LlamaT2BlockRef> blocks; // ascending, contiguous, covering [0, len)
    uint64_t lru_tick = 0;

    int len() const { return (int)tokens.size(); }
};

struct LlamaT2Stats {
    uint64_t hits = 0, misses = 0;
    uint64_t captures = 0, capture_refusals = 0, restore_refusals = 0, evictions = 0;
    uint64_t shared_blocks = 0, d2h_bytes = 0, h2d_bytes = 0;
};

struct LlamaT2Hit {
    int len = 0;
};

class LlamaPrefixCache {
public:
    LlamaPrefixCache(LlamaT2Identity id, size_t budget_bytes, int min_capture_tokens = kLlamaT2BlockTokens)
        : id_(std::move(id)), budget_(budget_bytes), min_capture_(std::max(1, min_capture_tokens)) {
        llama_t2_validate_identity(id_);
    }

    const LlamaT2Identity& identity() const { return id_; }
    const LlamaT2Stats& stats() const { return stats_; }
    size_t budget_bytes() const { return budget_; }
    size_t num_entries() const { return entries_.size(); }
    const std::vector<std::shared_ptr<LlamaT2Entry>>& entries() const { return entries_; }

    std::vector<std::shared_ptr<const LlamaT2Entry>> ram_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        return {entries_.begin(), entries_.end()};
    }

    bool insert_loaded(std::shared_ptr<LlamaT2Entry> entry) {
        if (!entry) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (!(entry->id == id_)) return false;
        if (!why_not_restorable(*entry, id_, entry->len()).empty()) return false;
        if (!verify_blocks(*entry, entry->len()).empty()) return false;
        for (const auto& e : entries_) {
            if (e->tokens == entry->tokens) {
                e->lru_tick = ++tick_;
                return true;
            }
        }
        if ((size_t)entry->len() * bytes_per_position() > budget_) return false;
        entry->lru_tick = ++tick_;
        entries_.push_back(std::move(entry));
        evict_to_budget(entries_.back().get());
        return true;
    }

    static size_t plane_row_bytes(const LlamaT2Identity& id, int plane) {
        const size_t dim = (size_t)id.num_kv_heads * (size_t)id.head_dim;
        switch (plane) {
            case 0:
            case 1: return dim * (id.kv_int8 ? 1u : 2u);
            case 2:
            case 3: return id.kv_int8 ? (size_t)id.num_kv_heads * sizeof(float) : 0u;
            default: return 0;
        }
    }
    static size_t layer_bytes_per_position(const LlamaT2Identity& id) {
        size_t t = 0;
        for (int p = 0; p < kLlamaT2Planes; ++p) t += plane_row_bytes(id, p);
        return t;
    }
    size_t bytes_per_position() const { return (size_t)id_.num_layers * layer_bytes_per_position(id_); }

    size_t resident_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return resident_bytes_unlocked();
    }

    static std::string why_not_restorable(const LlamaT2Entry& e, const LlamaT2Identity& target, int len) {
        if (e.id.format_version != kLlamaT2FormatVersion || target.format_version != kLlamaT2FormatVersion)
            return "format_version";
        if (!(e.id == target)) return "identity_mismatch";
        if (len <= 0 || len > e.len()) return "length";
        if ((uint32_t)len > target.max_seq) return "capacity";
        return {};
    }

    // Longest restorable prefix of `prompt`, always leaving >= 1 token to prefill. Touches the entry's LRU tick.
    std::pair<std::shared_ptr<const LlamaT2Entry>, int> find_best(const std::vector<int>& prompt) {
        std::lock_guard<std::mutex> lk(mu_);
        std::shared_ptr<LlamaT2Entry> best;
        int best_len = 0;
        const int lim_prompt = (int)prompt.size() - 1;
        for (const auto& e : entries_) {
            const int lim = std::min(e->len(), lim_prompt);
            int common = 0;
            while (common < lim && e->tokens[(size_t)common] == prompt[(size_t)common]) ++common;
            if (common > best_len && why_not_restorable(*e, id_, common).empty()) {
                best = e;
                best_len = common;
            }
        }
        if (best) {
            best->lru_tick = ++tick_;
            ++stats_.hits;
        } else {
            ++stats_.misses;
        }
        return {best, best_len};
    }

    // Snapshots the KV of positions [0, tokens.size()) from `slot`. Returns false when not stored
    // (too short, over budget). Full blocks already held by an entry sharing the longest token prefix
    // are reused (copy-on-write), not read from the device.
    template <class Dev>
    bool capture(Dev& dev, const std::vector<int>& tokens, int slot = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        const int len = (int)tokens.size();
        if (len < min_capture_) return false;
        if ((uint32_t)len > id_.max_seq) return refuse_capture();
        for (const auto& e : entries_) {
            if (e->tokens == tokens) {
                e->lru_tick = ++tick_;
                return true;
            }
        }
        std::shared_ptr<LlamaT2Entry> donor;
        int common = 0;
        for (const auto& e : entries_) {
            const int lim = std::min(e->len(), len);
            int c = 0;
            while (c < lim && e->tokens[(size_t)c] == tokens[(size_t)c]) ++c;
            if (c > common) {
                common = c;
                donor = e;
            }
        }
        if ((size_t)len * bytes_per_position() > budget_) return refuse_capture();

        auto entry = std::make_unique<LlamaT2Entry>();
        entry->tokens = tokens;
        entry->id = id_;
        std::vector<LlamaT2Block*> fresh;
        uint64_t shared = 0;
        for (int row0 = 0; row0 < len; row0 += kLlamaT2BlockTokens) {
            const int rows = std::min(kLlamaT2BlockTokens, len - row0);
            if (rows == kLlamaT2BlockTokens && row0 + rows <= common) {
                if (LlamaT2BlockRef s = shareable(donor.get(), row0)) {
                    entry->blocks.push_back(std::move(s));
                    ++shared;
                    continue;
                }
            }
            auto blk = std::make_shared<LlamaT2Block>();
            blk->row0 = row0;
            blk->rows = rows;
            blk->bytes.resize((size_t)rows * bytes_per_position());
            fresh.push_back(blk.get());
            entry->blocks.push_back(std::move(blk));
        }
        read_prefix_blocks(dev, entry, [&] {
            for (LlamaT2Block* blk : fresh) {
                size_t off = 0;
                for (uint32_t l = 0; l < id_.num_layers; ++l) {
                    for (int p = 0; p < kLlamaT2Planes; ++p) {
                        const size_t row_bytes = plane_row_bytes(id_, p);
                        if (row_bytes == 0) continue;
                        const size_t bytes = (size_t)blk->rows * row_bytes;
                        dev.read_rows((int)l, p, slot, blk->row0, blk->rows, blk->bytes.data() + off);
                        off += bytes;
                    }
                }
            }
        });
        for (LlamaT2Block* blk : fresh) {
            blk->checksum = llama_t2_checksum(blk->bytes.data(), blk->bytes.size());
            stats_.d2h_bytes += blk->bytes.size();
        }
        stats_.shared_blocks += shared;
        ++stats_.captures;
        entry->lru_tick = ++tick_;
        entries_.push_back(std::move(entry));
        evict_to_budget(entries_.back().get());
        return true;
    }

    // Restores positions [0, len) of `e` into `slot`. Every precondition and checksum is verified
    // before the first device write; on any failure nothing is written, the entry is dropped and
    // {0} is returned with `why` set.
    template <class Dev>
    LlamaT2Hit restore(Dev& dev, const LlamaT2Entry& e, int len, int slot, std::string& why) {
        std::lock_guard<std::mutex> lk(mu_);
        why = why_not_restorable(e, id_, len);
        if (why.empty()) why = verify_blocks(e, len);
        if (!why.empty()) {
            ++stats_.restore_refusals;
            drop(&e);
            return {};
        }
        LlamaT2Hit hit{len};
        for (const auto& blk : e.blocks) {
            if (blk->row0 >= len) break;
            const int rows = std::min(blk->rows, len - blk->row0);
            size_t off = 0;
            for (uint32_t l = 0; l < id_.num_layers; ++l) {
                for (int p = 0; p < kLlamaT2Planes; ++p) {
                    const size_t row_bytes = plane_row_bytes(id_, p);
                    if (row_bytes == 0) continue;
                    const size_t bytes = (size_t)blk->rows * row_bytes;
                    dev.write_rows((int)l, p, slot, blk->row0, rows, blk->bytes.data() + off);
                    off += bytes;
                }
            }
            stats_.h2d_bytes += (size_t)rows * bytes_per_position();
        }
        dev.flush();
        return hit;
    }

private:
    LlamaT2Identity id_;
    size_t budget_ = 0;
    int min_capture_ = kLlamaT2BlockTokens;
    uint64_t tick_ = 0;
    LlamaT2Stats stats_;
    std::vector<std::shared_ptr<LlamaT2Entry>> entries_;
    mutable std::mutex mu_;

    bool refuse_capture() {
        ++stats_.capture_refusals;
        return false;
    }

    static LlamaT2BlockRef shareable(const LlamaT2Entry* donor, int row0) {
        if (!donor) return nullptr;
        for (const auto& b : donor->blocks)
            if (b->row0 == row0 && b->rows == kLlamaT2BlockTokens) return b;
        return nullptr;
    }

    static std::string verify_blocks(const LlamaT2Entry& e, int len) {
        int next = 0;
        for (const auto& blk : e.blocks) {
            if (!blk || blk->row0 != next || blk->rows <= 0) return "block_layout";
            if (blk->bytes.size() != (size_t)blk->rows * e.id.num_layers *
                                         (plane_row_bytes(e.id, 0) + plane_row_bytes(e.id, 1) +
                                          plane_row_bytes(e.id, 2) + plane_row_bytes(e.id, 3)))
                return "block_size";
            if (blk->row0 < len && llama_t2_checksum(blk->bytes.data(), blk->bytes.size()) != blk->checksum)
                return "checksum";
            next += blk->rows;
        }
        if (next < len) return "block_coverage";
        return {};
    }

    void drop(const LlamaT2Entry* e) {
        std::erase_if(entries_, [e](const auto& p) { return p.get() == e; });
    }

    size_t resident_bytes_unlocked() const {
        size_t total = 0;
        std::vector<const LlamaT2Block*> seen;
        for (const auto& e : entries_)
            for (const auto& b : e->blocks)
                if (std::find(seen.begin(), seen.end(), b.get()) == seen.end()) {
                    seen.push_back(b.get());
                    total += b->bytes.size();
                }
        return total;
    }

    void evict_to_budget(const LlamaT2Entry* keep) {
        while (resident_bytes_unlocked() > budget_ && entries_.size() > 1) {
            size_t victim = entries_.size();
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (entries_[i].get() == keep) continue;
                if (victim == entries_.size() || entries_[i]->lru_tick < entries_[victim]->lru_tick) victim = i;
            }
            entries_.erase(entries_.begin() + (ptrdiff_t)victim);
            ++stats_.evictions;
        }
    }
};

} // namespace xe2
