// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Gemma-4 Tier-2 host prefix cache, format gemma4_t2_v2.
//
// Gemma-4 carries no recurrent state between steps: the only cross-step state is the KV cache (plus the
// per-row shared-u scales in INT8_SHARED mode, and DFlash K/V/scale planes when attached). PLE inputs and
// every other buffer are recomputed per step.
// A snapshot of prefix length `len` is therefore exactly the KV rows of positions [lo, len) of every
// KV-owning layer, where:
//   - linear (full-attention) layers store slot == pos, lo = 0;
//   - sliding layers store a ring with slot == pos % ring_cap, and only positions
//     [len - min(ring_cap, window + 192), len) are snapshotted, keeping T2 DMA flat as prefill max_batch grows.
// Rows are stored de-rotated, in position order, in 1024-position blocks. A block whose positions are all
// present and whose token prefix matches an existing entry is shared (copy-on-write: blocks are immutable).
// Layers that alias another layer's buffers (kv_source[l] != l, including k_eq_v sharing) own no bytes.
//
// Restore re-rotates rows into the live ring. It needs the device layout to be identical (same ring_cap,
// dtype, owners), so the identity is checked first and every block checksum is verified before the first
// device write: a refused restore leaves the device untouched.
//
// The device is reached through a compile-time seam (no vtable). `Dev` provides:
//   void read_rows(size_t owner, int plane, int slot0, int rows, uint8_t* dst);
//   void write_rows(size_t owner, int plane, int slot0, int rows, const uint8_t* src);
//   void flush();  // every queued read/write is complete; host buffers may be released after it
// with slot ranges that never wrap (the cache splits ring ranges at the wrap point).
#include "host_page_alloc.hpp"
#include "prefix_dma.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xe2 {

inline constexpr uint32_t kGemma4T2FormatVersion = 2;
inline constexpr int kGemma4T2BlockTokens = 1024;
inline constexpr int kGemma4T2Planes = 4; // 0 = K, 1 = V, 2 = K/shared-u scale, 3 = V scale

// Policy for enabling the Gemma-4 Tier-2 host prefix cache (gemma4_t2_v2).
// Default ON when XE_GEMMA4_PREFIX_CACHE is unset/empty and --no-prefix-cache is not set,
// both with and without drafters:
//   - MTP shares target KV directly (zero extra planes).
//   - DFlash attaches its context K/V (and INT8 scale) planes as extra owners in the same COW snapshot.
// Explicit XE_GEMMA4_PREFIX_CACHE=0 disables; explicit XE_GEMMA4_PREFIX_CACHE=1 enables;
// any other non-empty value fails closed.
inline bool gemma4_t2_should_enable(const char* env_value, bool /*has_drafter*/, bool prefix_cache_cli_enabled = true) {
    if (env_value && *env_value) {
        if (std::strcmp(env_value, "0") == 0) return false;
        if (std::strcmp(env_value, "1") == 0) return true;
        throw std::runtime_error("Fail-closed: XE_GEMMA4_PREFIX_CACHE must be 0 or 1");
    }
    return prefix_cache_cli_enabled;
}

// One KV-owning layer (kv_source[l] == l). Positions are rows of `row_bytes[plane]` bytes in each plane.
struct Gemma4T2OwnerLayout {
    uint32_t layer = 0;
    uint32_t ring_cap = 0;                          // > 0: sliding ring (slot = pos % ring_cap); 0: slot = pos
    uint32_t window = 0;                            // sliding window of a ring layer; 0 for linear layers
    uint32_t cap = 0;                               // rows in each device plane
    std::array<uint32_t, kGemma4T2Planes> row_bytes{}; // 0 => plane absent (e.g. V under k_eq_v shared-u)

    size_t position_bytes() const {
        size_t total = 0;
        for (int p = 0; p < kGemma4T2Planes; ++p) total += (size_t)row_bytes[(size_t)p];
        return total;
    }
    bool operator==(const Gemma4T2OwnerLayout&) const = default;
};

// Every field is a restore precondition.
struct Gemma4T2Identity {
    uint32_t format_version = kGemma4T2FormatVersion;
    uint32_t kv_dtype = 0;          // KvDtype as u32
    uint32_t max_batch = 0;         // ring_cap depends on it
    uint64_t model_fingerprint = 0; // hash of config.json + quantization_config.json
    uint64_t drafter_fingerprint = 0; // hash of drafter config.json + KV dtype; 0 when no separate drafter KV planes are attached
    std::vector<Gemma4T2OwnerLayout> owners;

    bool operator==(const Gemma4T2Identity&) const = default;
};

// Per-layer KV geometry as allocated by Gemma4Engine::alloc_scratch_and_kv().
struct Gemma4T2LayerGeom {
    bool sliding = true;
    bool k_eq_v = false;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
};

// Owner layouts for the engine's KV allocation rules. kv_dtype: 0 BF16, 1 BF16_SHARED, 2 INT8_SHARED
// (the KvDtype values). Shared layers (kv_source[l] != l) are skipped: they alias their owner's bytes.
inline std::vector<Gemma4T2OwnerLayout> gemma4_t2_owner_layouts(const std::vector<int>& kv_source,
                                                                const std::vector<Gemma4T2LayerGeom>& geom,
                                                                uint32_t kv_dtype, uint32_t ring_cap,
                                                                uint32_t window, uint32_t max_seq) {
    if (kv_source.size() != geom.size()) throw std::runtime_error("gemma4_t2: kv_source/geometry size mismatch");
    if (kv_dtype > 2) throw std::runtime_error("gemma4_t2: unknown kv_dtype");
    std::vector<Gemma4T2OwnerLayout> out;
    for (size_t l = 0; l < geom.size(); ++l) {
        if (kv_source[l] != (int)l) continue;
        const auto& g = geom[l];
        const uint32_t bf16_row = g.num_kv_heads * g.head_dim * 2u;
        Gemma4T2OwnerLayout o;
        o.layer = (uint32_t)l;
        if (g.sliding) {
            // Sliding layers are always lossless BF16 K + V rings, whatever --kv-dtype says.
            o.ring_cap = ring_cap;
            o.window = window;
            o.cap = ring_cap;
            o.row_bytes = {bf16_row, bf16_row, 0};
        } else {
            o.cap = max_seq;
            if (g.k_eq_v && kv_dtype == 1) o.row_bytes = {bf16_row, 0, 0};
            else if (g.k_eq_v && kv_dtype == 2) o.row_bytes = {g.num_kv_heads * g.head_dim, 0, g.num_kv_heads * 4u};
            else o.row_bytes = {bf16_row, bf16_row, 0};
        }
        out.push_back(o);
    }
    return out;
}

// Throws on a structurally invalid identity (unknown version, duplicate owners, impossible ring).
inline void gemma4_t2_validate_identity(const Gemma4T2Identity& id) {
    auto fail = [](const char* why) { throw std::runtime_error(std::string("gemma4_t2: invalid identity: ") + why); };
    if (id.format_version != kGemma4T2FormatVersion) fail("unknown format_version");
    if (id.kv_dtype > 2) fail("unknown kv_dtype");
    if (id.owners.empty()) fail("no KV-owning layers");
    for (size_t i = 0; i < id.owners.size(); ++i) {
        const auto& o = id.owners[i];
        if (i > 0 && o.layer <= id.owners[i - 1].layer) fail("owner layers must be unique and ascending");
        if (o.row_bytes[0] == 0) fail("owner without a K plane");
        if (o.cap == 0) fail("owner with zero capacity");
        if (o.ring_cap > 0 && (o.window == 0 || o.window >= o.ring_cap || o.cap != o.ring_cap)) fail("bad ring");
        if (o.ring_cap == 0 && o.window != 0) fail("linear owner with a window");
    }
}

// Fast 4-lane 64-bit checksum (integrity, not security).
inline uint64_t gemma4_t2_checksum(const uint8_t* p, size_t n) {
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

// Rows [row0, row0 + rows) of one owner: all K rows, then all V rows, then all scale rows (absent planes skipped).
struct Gemma4T2Block {
    int row0 = 0;
    int rows = 0;
    Q4PageBytes bytes; // mmap-backed: an evicted block goes back to the kernel at once
    uint64_t checksum = 0;
};
using Gemma4T2BlockRef = std::shared_ptr<const Gemma4T2Block>;

struct Gemma4T2OwnerSnapshot {
    int lo = 0;                           // first stored position
    std::vector<Gemma4T2BlockRef> blocks; // ascending, contiguous, covering [lo, len)
};

struct Gemma4T2Entry {
    std::vector<int> tokens;                   // the KV covers exactly these positions
    Gemma4T2Identity id;
    std::vector<Gemma4T2OwnerSnapshot> owners; // parallel to id.owners
    uint64_t lru_tick = 0;

    int len() const { return (int)tokens.size(); }
};

struct Gemma4T2Stats {
    uint64_t hits = 0, misses = 0;
    uint64_t captures = 0, capture_refusals = 0, restore_refusals = 0, evictions = 0;
    uint64_t shared_blocks = 0, d2h_bytes = 0, h2d_bytes = 0;
};

struct Gemma4T2Hit {
    int len = 0;        // tokens restored (0: nothing restored)
    int kv_written = 0; // exclusive end of positions whose ring slots may hold rows (>= len); feeds rewind checks
};

class Gemma4PrefixCache {
public:
    Gemma4PrefixCache(Gemma4T2Identity id, size_t budget_bytes, int min_capture_tokens = kGemma4T2BlockTokens)
        : id_(std::move(id)), budget_(budget_bytes), min_capture_(std::max(1, min_capture_tokens)) {
        gemma4_t2_validate_identity(id_);
    }

    const Gemma4T2Identity& identity() const { return id_; }
    const Gemma4T2Stats& stats() const { return stats_; }
    size_t budget_bytes() const { return budget_; }
    size_t num_entries() const { return entries_.size(); }
    const std::vector<std::shared_ptr<Gemma4T2Entry>>& entries() const { return entries_; }

    std::vector<std::shared_ptr<const Gemma4T2Entry>> ram_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        return {entries_.begin(), entries_.end()};
    }

    // Insert a snapshot loaded from NVMe. Fails closed on identity, layout, or checksum errors.
    bool insert_loaded(std::shared_ptr<Gemma4T2Entry> entry) {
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
        size_t bytes = 0;
        for (const auto& o : entry->owners)
            for (const auto& b : o.blocks) bytes += b ? b->bytes.size() : 0;
        if (bytes > budget_) return false;
        entry->lru_tick = ++tick_;
        entries_.push_back(std::move(entry));
        evict_to_budget(entries_.back().get());
        return true;
    }

    size_t resident_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return resident_bytes_unlocked();
    }

    // Host bytes one position of every owner occupies (K + V + scale over all owners).
    size_t bytes_per_position() const {
        size_t t = 0;
        for (const auto& o : id_.owners) t += o.position_bytes();
        return t;
    }

    // Empty string when `e` can restore positions [0, len) into a device with identity `target`.
    static std::string why_not_restorable(const Gemma4T2Entry& e, const Gemma4T2Identity& target, int len) {
        if (e.id.format_version != kGemma4T2FormatVersion || target.format_version != kGemma4T2FormatVersion)
            return "format_version";
        if (!(e.id == target)) return "identity_mismatch";
        if (e.owners.size() != e.id.owners.size()) return "owner_count";
        if (len <= 0 || len > e.len()) return "length";
        for (size_t i = 0; i < e.owners.size(); ++i) {
            const auto& o = e.id.owners[i];
            if (!o.ring_cap && (uint32_t)len > o.cap) return "capacity";
            // A step at position p >= len reads positions [p - window + 1, p]: rows [len - window, len) must exist.
            const int need_lo = o.ring_cap ? std::max(0, len - (int)o.window) : 0;
            if (e.owners[i].lo > need_lo) return "ring_window";
        }
        return {};
    }

    // Longest restorable prefix of `prompt`, always leaving >= 1 token to prefill. Touches the entry's LRU tick.
    std::pair<std::shared_ptr<const Gemma4T2Entry>, int> find_best(const std::vector<int>& prompt) {
        std::lock_guard<std::mutex> lk(mu_);
        std::shared_ptr<Gemma4T2Entry> best;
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

    // Snapshots the device KV of positions [0, tokens.size()). Returns false when not stored (too short,
    // over budget). Blocks already held by the entry sharing the longest token prefix are reused, not read.
    template <class Dev>
    bool capture(Dev& dev, const std::vector<int>& tokens, bool dflash_ready = false) {
        std::lock_guard<std::mutex> lk(mu_);
        if (id_.drafter_fingerprint != 0 && !dflash_ready) return refuse_capture();
        const int len = (int)tokens.size();
        if (len < min_capture_) return false;
        for (const auto& e : entries_) {
            if (e->tokens == tokens) {
                e->lru_tick = ++tick_;
                return true;
            }
        }
        std::shared_ptr<Gemma4T2Entry> donor;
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

        auto entry = std::make_unique<Gemma4T2Entry>();
        entry->tokens = tokens;
        entry->id = id_;
        entry->owners.resize(id_.owners.size());
        std::vector<std::pair<size_t, std::shared_ptr<Gemma4T2Block>>> fresh; // (owner, block) to read
        size_t entry_bytes = 0;
        uint64_t shared = 0;
        for (size_t oi = 0; oi < id_.owners.size(); ++oi) {
            const auto& o = id_.owners[oi];
            if (!o.ring_cap && (uint32_t)len > o.cap) return refuse_capture(); // rings wrap; linear caches end
            auto& snap = entry->owners[oi];
            // Cap sliding-ring snapshots to window + 192 slack rows (matching the baseline max_batch=128 ring)
            // instead of the full ring_cap, so raising prefill max_batch (128 -> 1024..2048) never bloats T2 DMA.
            const uint32_t keep = o.ring_cap ? std::min<uint32_t>(o.ring_cap, o.window + 192u) : 0u;
            snap.lo = keep ? std::max(0, len - (int)keep) : 0;
            for (int b = snap.lo / kGemma4T2BlockTokens; b * kGemma4T2BlockTokens < len; ++b) {
                const int r0 = std::max(b * kGemma4T2BlockTokens, snap.lo);
                const int r1 = std::min((b + 1) * kGemma4T2BlockTokens, len);
                entry_bytes += (size_t)(r1 - r0) * o.position_bytes();
                if (Gemma4T2BlockRef s = shareable(donor.get(), oi, r0, r1, common)) {
                    snap.blocks.push_back(std::move(s));
                    ++shared;
                    continue;
                }
                auto blk = std::make_shared<Gemma4T2Block>();
                blk->row0 = r0;
                blk->rows = r1 - r0;
                fresh.emplace_back(oi, blk);
                snap.blocks.push_back(blk);
            }
        }
        // An entry larger than the whole budget would evict everything and still not fit.
        if (entry_bytes > budget_) return refuse_capture();

        for (auto& [oi, blk] : fresh) {
            const auto& o = id_.owners[oi];
            blk->bytes.resize((size_t)blk->rows * o.position_bytes());
        }
        read_prefix_blocks(dev, entry, [&] {
            for (auto& [oi, blk] : fresh) {
                const auto& o = id_.owners[oi];
                size_t off = 0;
                for (int p = 0; p < kGemma4T2Planes; ++p) {
                    if (!o.row_bytes[p]) continue;
                    for_each_segment(o, blk->row0, blk->rows, [&](int slot0, int rows, int row_off) {
                        dev.read_rows(oi, p, slot0, rows, blk->bytes.data() + off + (size_t)row_off * o.row_bytes[p]);
                    });
                    off += (size_t)blk->rows * o.row_bytes[p];
                }
            }
        });
        for (auto& [oi, blk] : fresh) {
            blk->checksum = gemma4_t2_checksum(blk->bytes.data(), blk->bytes.size());
            stats_.d2h_bytes += blk->bytes.size();
        }
        stats_.shared_blocks += shared;
        ++stats_.captures;
        entry->lru_tick = ++tick_;
        entries_.push_back(std::move(entry));
        evict_to_budget(entries_.back().get());
        return true;
    }

    // Restores positions [0, len) of `e`. Every precondition and checksum is verified before the first device
    // write; on any failure nothing is written, the entry is dropped and {0, 0} is returned with `why` set.
    template <class Dev>
    Gemma4T2Hit restore(Dev& dev, const Gemma4T2Entry& e, int len, std::string& why) {
        std::lock_guard<std::mutex> lk(mu_);
        why = why_not_restorable(e, id_, len);
        if (why.empty()) why = verify_blocks(e, len);
        if (!why.empty()) {
            ++stats_.restore_refusals;
            drop(&e);
            return {};
        }
        Gemma4T2Hit hit{len, len};
        for (size_t oi = 0; oi < e.owners.size(); ++oi) {
            const auto& o = id_.owners[oi];
            const auto& snap = e.owners[oi];
            for (const auto& blk : snap.blocks) {
                if (blk->row0 >= len) break;
                const int rows = std::min(blk->rows, len - blk->row0);
                size_t off = 0;
                for (int p = 0; p < kGemma4T2Planes; ++p) {
                    if (!o.row_bytes[p]) continue;
                    for_each_segment(o, blk->row0, rows, [&](int slot0, int n, int row_off) {
                        dev.write_rows(oi, p, slot0, n, blk->bytes.data() + off + (size_t)row_off * o.row_bytes[p]);
                    });
                    off += (size_t)blk->rows * o.row_bytes[p];
                }
                stats_.h2d_bytes += (size_t)rows * o.position_bytes();
            }
            // Ring slots outside [lo, len) hold another prefix's rows: a later rewind below lo + window is unsafe.
            if (o.ring_cap) hit.kv_written = std::max(hit.kv_written, snap.lo + (int)o.ring_cap);
        }
        dev.flush();
        return hit;
    }

private:
    Gemma4T2Identity id_;
    size_t budget_ = 0;
    int min_capture_ = kGemma4T2BlockTokens;
    uint64_t tick_ = 0;
    Gemma4T2Stats stats_;
    std::vector<std::shared_ptr<Gemma4T2Entry>> entries_;
    mutable std::mutex mu_;

    bool refuse_capture() {
        ++stats_.capture_refusals;
        return false;
    }

    // A donor block is shared only when it is a complete 1024-position block whose positions' tokens match.
    static Gemma4T2BlockRef shareable(const Gemma4T2Entry* donor, size_t oi, int r0, int r1, int common) {
        if (!donor || r1 > common || r1 - r0 != kGemma4T2BlockTokens || r0 % kGemma4T2BlockTokens) return nullptr;
        for (const auto& b : donor->owners[oi].blocks)
            if (b->row0 == r0 && b->rows == kGemma4T2BlockTokens) return b;
        return nullptr;
    }

    // Calls f(slot0, rows, row_offset) for the non-wrapping slot segments of positions [row0, row0 + rows).
    template <class F>
    static void for_each_segment(const Gemma4T2OwnerLayout& o, int row0, int rows, F&& f) {
        int done = 0;
        while (done < rows) {
            const int pos = row0 + done;
            const int slot = o.ring_cap ? pos % (int)o.ring_cap : pos;
            const int run = o.ring_cap ? std::min(rows - done, (int)o.ring_cap - slot) : rows - done;
            f(slot, run, done);
            done += run;
        }
    }

    static std::string verify_blocks(const Gemma4T2Entry& e, int len) {
        for (size_t oi = 0; oi < e.owners.size(); ++oi) {
            const auto& snap = e.owners[oi];
            int next = snap.lo;
            for (const auto& blk : snap.blocks) {
                if (!blk || blk->row0 != next || blk->rows <= 0) return "block_layout";
                if (blk->bytes.size() != (size_t)blk->rows * e.id.owners[oi].position_bytes()) return "block_size";
                if (blk->row0 < len && gemma4_t2_checksum(blk->bytes.data(), blk->bytes.size()) != blk->checksum)
                    return "checksum";
                next += blk->rows;
            }
            if (next < len) return "block_coverage";
        }
        return {};
    }

    void drop(const Gemma4T2Entry* e) {
        std::erase_if(entries_, [e](const auto& p) { return p.get() == e; });
    }

    size_t resident_bytes_unlocked() const {
        std::unordered_set<const Gemma4T2Block*> seen;
        size_t total = 0;
        for (const auto& e : entries_)
            for (const auto& o : e->owners)
                for (const auto& b : o.blocks)
                    if (seen.insert(b.get()).second) total += b->bytes.size();
        return total;
    }

    void evict_to_budget(const Gemma4T2Entry* keep) {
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
