// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "crc32c.hpp"
#include "host_page_alloc.hpp"
#include "host_util.hpp"
#include "qwen4_gdn_state.hpp"
#include "qwen4_prefix_types.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xe2 {

// Tracks the exact committed token sequence currently resident in a live GPU slot (Tier-1 zero-copy reuse).
struct Q4LiveSlotState {
    std::vector<int32_t> tokens;
    std::vector<Qwen4ImageKey> images;
    bool has_mtp = false;
    int32_t mtp_next_token = -1;
    bool has_dflash = false;
    GdnStateDtype gdn_state_dtype = GdnStateDtype::F32;
    bool valid = false;
    uint64_t last_used_tick = 0;

    void invalidate() {
        tokens.clear();
        images.clear();
        has_mtp = false;
        mtp_next_token = -1;
        has_dflash = false;
        gdn_state_dtype = GdnStateDtype::F32;
        valid = false;
    }

    // Returns exact strict-prefix match length (always < prompt.size() so >= 1 fresh token runs for logits), or 0.
    int match_strict_prefix(const std::vector<int>& prompt, bool need_mtp, bool need_dflash,
                            std::span<const Qwen4ImageKey> requested = {},
                            GdnStateDtype need_gdn_dtype = GdnStateDtype::F32) const {
        if (!valid || tokens.empty()) return 0;
        if (gdn_state_dtype != need_gdn_dtype) return 0;
        if (need_mtp && !has_mtp) return 0;
        if (need_dflash && !has_dflash) return 0;
        const size_t n = tokens.size();
        if (n >= prompt.size()) return 0;
        if (need_mtp && (mtp_next_token < 0 || prompt[n] != mtp_next_token)) return 0;
        if (std::memcmp(tokens.data(), prompt.data(), n * sizeof(int32_t)) != 0) return 0;
        if (!q4_match_prefix_images(images, requested, static_cast<int>(n), need_mtp)) return 0;
        return (int)n;
    }

    // Only on a miss, before the live slot is invalidated. Prefer an actual
    // prefix boundary over an equally long partial match in a snapshot.
    void diagnose_mtp_miss(const std::vector<int>& prompt, std::span<const Qwen4ImageKey> requested,
                           GdnStateDtype dtype, int& pos, std::string& reason) const {
        const int n = (int)tokens.size();
        if (!valid || !has_mtp || gdn_state_dtype != dtype || n == 0 || n < pos ||
            tokens.size() >= prompt.size() || mtp_next_token == prompt[n]) return;
        if (!std::equal(tokens.begin(), tokens.end(), prompt.begin()) ||
            !q4_match_prefix_images(images, requested, n, true)) return;
        pos = n;
        reason = mtp_next_token < 0 ? "live_mtp_lookahead_missing" : "live_mtp_lookahead_mismatch";
    }
};

// ---------------------------------------------------------------------------
// Tier-2 mid-prompt checkpointing.
//
// A snapshot is restored as the START of a fresh prefill chunk, so it reproduces the run that produced
// it bit for bit only if it was also taken at the END of a chunk there, with the GDN linear-attention
// rows grouped the same way: the WY recurrence (M >= 64) works in 64-row chunks relative to the launch
// start. Every chunk cap in xe-serve is a multiple of 64, so chunk boundaries are invisible to a
// snapshot; a raw system boundary that is not 64-aligned is rounded down and the aligned boundary is forced.
//
//   system checkpoint  S = the 64-row boundary at or below the request's system prompt + tool definitions
//                      (http_server.cpp), when Tier-2 is active and S >= 256: every prefill of that prompt ends a chunk exactly at S,
//                      cached or not, and the request that passes S first snapshots there. Two requests
//                      sharing the system prompt but diverging in the user turn then reuse the state at
//                      S, and the continuation is chunked like a cold run.
//   ladder checkpoint  prompts reaching 8192 tokens: at the first natural boundary at or past each
//                      8192 * 2^j rung (no forced split).
//   tail checkpoint    a request whose prompt does not end on a natural boundary: the last natural
//                      boundary >= 64 tokens before the end, so the next turn resumes from a boundary
//                      a cold run also has. Applies with and without a system boundary. A boundary that
//                      falls inside an image is not usable (q4_image_prefix_boundary); the prefill then
//                      stops at the latest image-safe natural boundary in that same window
//                      (q4_vision_chunk_tokens). A prompt whose image covers every such boundary stores
//                      no tail: cutting the image, or stopping off the 64-row grid, is not bit-exact.
//   end checkpoint     a prompt that ends on a natural boundary is served by its own end-of-prompt
//                      snapshot (taken by the system path, or by Q4PrefillCheckpoint without a system
//                      boundary), so it needs no tail.
//
// "Natural" means 64-row aligned: a multiple of 64 before the system split, S + 64k after it
// (q4_natural_boundary). A run that itself started from a non-natural length (a live slot or a legacy
// end-of-prompt snapshot at an arbitrary n_prompt) groups its rows relative to that point, so nothing
// it captures is reproducible elsewhere: it takes no mid-prompt snapshot, and a request with a system
// boundary only restores natural-boundary entries. Requests without a system boundary keep the
// historical behaviour: any stored strict prefix may be restored.
// ---------------------------------------------------------------------------
class Q4PrefixCache;
class Q4VramRadixCache;

// Snapshot of the capture-refusal counters held by Q4PrefixCache, for /metrics reporting.
struct Q4CaptureRefusalStats {
    uint64_t count = 0;            // put() calls declined for exceeding the budget
    uint64_t max_bytes = 0;        // largest refused snapshot, in bytes
    uint64_t max_tokens = 0;       // prefix length of that largest refusal
};

// Telemetry snapshot for the opt-in Tier-3 NVMe prefix spillover store (qwen4_nvme_prefix_cache.hpp).
struct Q4Tier3Stats {
    uint64_t tier3_hits = 0;
    uint64_t tier3_spills = 0;
    uint64_t tier3_bytes_read = 0;
    uint64_t tier3_bytes_written = 0;
    uint64_t tier3_corrupt_rejects = 0;
    uint64_t tier3_evictions = 0;
    uint64_t tier3_oversized_refusals = 0;
    uint64_t cur_disk_bytes = 0;
    uint64_t max_disk_bytes = 0;
    uint64_t entry_count = 0;
};

// Optional Tier-3 NVMe spillover backend plugged into Q4PrefixCache. Implemented by NvmePrefixStore
// in src/qwen4_nvme_prefix_cache.hpp so callers that only need Tier-1/Tier-2 incur zero POSIX/disk
// headers, zero filesystem I/O, and zero background threads.
class Q4PrefixTier3 {
public:
    virtual ~Q4PrefixTier3() = default;
    virtual bool spill(std::shared_ptr<const Q4PrefixEntry> entry) = 0;
    virtual std::shared_ptr<Q4PrefixEntry> find_and_load(
        const std::vector<int>& prompt, bool need_mtp, bool need_dflash, int req_split,
        std::span<const Qwen4ImageKey> requested, GdnStateDtype need_gdn_dtype,
        size_t min_len_exclusive) = 0;
    virtual bool diagnose_miss(
        const std::vector<int>& prompt, bool need_mtp, bool need_dflash, int req_split,
        std::span<const Qwen4ImageKey> requested, GdnStateDtype need_gdn_dtype,
        int best_ram_pos, int& out_miss_pos, std::string& out_reason) const = 0;
    virtual Q4Tier3Stats stats() const = 0;
    virtual void flush() = 0;
    virtual void clear() = 0;
};

inline bool q4_natural_boundary(int len, int split) {
    return (split > 0 && len >= split) ? ((len - split) % 64) == 0 : (len % 64) == 0;
}

struct Tier2CheckpointPlan;

// Tracks which token positions have been ingested into the DFlash-2 sliding KV ring during prefill
// so Tier-2 system, ladder, and tail checkpoints at any prompt length (including > sliding_window)
// capture a complete, bit-exact `sliding_window` KV ring without ingesting unused middle tokens.
struct Q4DFlashIngestTracker {
    int ring_lo = 0; // earliest contiguous position currently valid in the ring
    int ring_hi = 0; // exclusive end of the contiguous valid range

    static Q4DFlashIngestTracker from_cached(int cached_tokens, int sliding_window) {
        Q4DFlashIngestTracker t;
        if (cached_tokens > 0 && sliding_window > 0) {
            t.ring_lo = std::max(0, cached_tokens - sliding_window);
            t.ring_hi = cached_tokens;
        }
        return t;
    }

    // Defined below Tier2CheckpointPlan.
    static bool chunk_span(int pos, int end, const Tier2CheckpointPlan& plan, int n_prompt,
                           int sliding_window, int chunk_cap, bool cache_on,
                           int& first_out, int& last_out);

    void record_ingest(int first, int last) {
        if (last <= first) return;
        if (ring_hi > ring_lo && first <= ring_hi) {
            ring_lo = std::min(ring_lo, first);
            ring_hi = std::max(ring_hi, last);
        } else {
            ring_lo = first;
            ring_hi = last;
        }
    }

    bool ring_complete(int take, int sliding_window) const {
        if (take <= 0 || sliding_window <= 0) return false;
        return ring_hi == take && ring_lo <= std::max(0, take - sliding_window);
    }
};

struct Tier2CheckpointPlan {
    static constexpr int kMinSystemPrefix = 256;   // shorter system prefixes: no system checkpoint
    static constexpr int kTailMargin      = 64;    // the tail stays at least this far from the end
    static constexpr int64_t kLadderBase  = 8192;  // first ladder rung, doubling afterwards

    int n_prompt = 0;
    int system_len = 0;     // effective aligned system boundary this request uses and its entries carry (0: none)
    int split_at = 0;       // boundary clamp_chunk_end forces (0: none)
    bool can_save = false;  // Tier-2 active and this run started on a natural boundary: snapshots are reproducible
    bool tail_on = false;
    int64_t next_ladder = 0;

    // `snapshot_fits` answers whether a capture of `len` tokens would actually be stored. Forcing a
    // chunk boundary regroups the GDN recurrence, so it is only worth doing when a snapshot will really
    // be taken there; a request whose snapshot cannot fit the budget runs unperturbed instead of paying
    // for a boundary nothing will reuse. Unset: the boundary is always forced (historical behaviour).
    static Tier2CheckpointPlan make(const Q4PrefixCache* cache, int n_prompt, int cached_tokens,
                                    int system_prefix_tokens,
                                    const std::function<bool(int)>& snapshot_fits = {}); // defined below Q4PrefixCache

    // End of the chunk that starts at `pos` when the caller's cap allows `max_end`.
    int clamp_chunk_end(int pos, int max_len) const {
        return (split_at > pos && pos + max_len > split_at) ? (split_at - pos) : max_len;
    }

    // The system split an entry captured at `len` must carry (0: its rows saw plain 64-row blocks).
    int split_len_for(int len) const { return (system_len > 0 && len >= system_len) ? system_len : 0; }

    // Whether the caller's end-of-prompt snapshot is worth storing: always for a request without a
    // system boundary (historical behaviour), otherwise only from a reproducible run onto a boundary.
    bool keep_end_entry(int len) const {
        return system_len == 0 || (can_save && q4_natural_boundary(len, system_len));
    }

    // True when a non-last chunk ending at `len` is a snapshot point. Does not advance the ladder.
    bool would_checkpoint(int len, int chunk_cap) const {
        if (!can_save || len <= 0 || len >= n_prompt) return false;
        if (split_at > 0 && len == split_at) return true;
        if (next_ladder > 0 && len >= next_ladder) return true;
        return tail_on && len < n_prompt - kTailMargin && (n_prompt - kTailMargin - len) < chunk_cap;
    }

    // Snapshot length to take now that the non-last chunk ending at `len` has run (MTP / drafter
    // feed included), or 0. `chunk_cap` is the cap the next chunk would run under.
    int checkpoint_len(int len, int chunk_cap) {
        if (!would_checkpoint(len, chunk_cap)) return 0;
        // The system split returns before the ladder advances; a rung at the same length still does.
        if (next_ladder > 0 && len >= next_ladder && !(split_at > 0 && len == split_at)) {
            while (next_ladder <= len) next_ladder *= 2;
        }
        return len;
    }
};

inline bool Q4DFlashIngestTracker::chunk_span(int pos, int end, const Tier2CheckpointPlan& plan, int n_prompt,
                                              int sliding_window, int chunk_cap, bool cache_on,
                                              int& first_out, int& last_out) {
    if (end <= pos || sliding_window <= 0) return false;
    int lo = end;
    int hi = pos;
    auto include = [&](int w_lo, int w_hi) {
        const int a = std::max(pos, std::max(0, w_lo));
        const int b = std::min(end, std::min(n_prompt, w_hi));
        if (a < b) {
            lo = std::min(lo, a);
            hi = std::max(hi, b);
        }
    };
    const int tail_slack = (cache_on && plan.can_save && plan.tail_on)
        ? (std::max(0, chunk_cap) + Tier2CheckpointPlan::kTailMargin) : 0;
    include(n_prompt - sliding_window - tail_slack, n_prompt);
    if (cache_on && plan.can_save) {
        if (plan.split_at > 0 && plan.split_at < n_prompt) {
            include(plan.split_at - sliding_window, plan.split_at);
        }
        if (plan.next_ladder > 0 && plan.next_ladder < n_prompt) {
            const int rung = (int)std::min<int64_t>(plan.next_ladder, n_prompt);
            include(rung - sliding_window, rung + std::max(0, chunk_cap));
        }
    }
    if (lo >= hi) return false;
    first_out = lo;
    last_out = hi;
    return true;
}

// Shorten a prefill chunk so its end is an image-safe snapshot boundary.
//
// Text prompts (no image keys) are unchanged. A 64-row-aligned stop matches an unsplit cold run: the
// GDN grid is relative to the launch, and every launch still starts on that grid. The chunk is pulled
// back only when its natural end cannot be snapshotted (it cuts an image, or it is the prompt end, so
// the tail window would be swallowed) and an earlier boundary in this chunk is one the plan would keep.
// `snapshot_fits` empty means "a capture of any of these lengths would be stored".
inline int q4_vision_chunk_tokens(int pos, int max_len, int chunk_cap,
                                  std::span<const Qwen4ImageKey> images, bool with_mtp,
                                  const Tier2CheckpointPlan& plan,
                                  const std::function<bool(int)>& snapshot_fits = {}) {
    if (images.empty() || max_len <= 0 || !plan.can_save) return max_len;
    const int natural_end = pos + max_len;
    const bool end_safe = natural_end > 0 && natural_end <= plan.n_prompt &&
                          q4_image_prefix_boundary(images, natural_end, with_mtp);
    // A non-final chunk that already ends outside every image keeps the caller's size.
    if (end_safe && natural_end < plan.n_prompt) return max_len;
    // The final chunk, and every image is already fully behind `pos`: the previous chunk stored
    // that prefix. Stopping again would only split trailing text, which a text prompt does not do.
    const bool images_complete = q4_image_prefix_boundary(images, pos, with_mtp) &&
                                 q4_prefix_images(images, pos).size() == images.size();
    if (natural_end == plan.n_prompt && pos > 0 && images_complete) return max_len;

    int best = 0;
    int L = natural_end & ~63; // largest multiple of 64 that is <= natural_end
    if (L >= natural_end) L -= 64;
    for (; L > pos; L -= 64) {
        if (!q4_natural_boundary(L, plan.system_len)) continue;
        if (!q4_image_prefix_boundary(images, L, with_mtp)) continue;
        if (snapshot_fits && !snapshot_fits(L)) continue;
        if (!plan.would_checkpoint(L, chunk_cap)) continue;
        best = L;
        break;
    }
    return best > pos ? (best - pos) : max_len;
}

// May a request whose prefill runs with system split `req_split` (0: none) restore a state of
// `entry_len` tokens captured under `entry_split` and still be bit-exact against its own cold run?
//   same split, none:         yes, any length (historical end-of-prompt snapshots).
//   same system split:        only at a natural boundary of that split.
//   otherwise:                only a 64-row boundary inside the region both processed as plain blocks.
inline bool q4_split_compatible(int entry_len, int entry_split, int req_split) {
    if (entry_split == req_split) return req_split == 0 || q4_natural_boundary(entry_len, req_split);
    const auto plain_limit = [](int s) { return s > 0 ? (s & ~63) : std::numeric_limits<int>::max(); };
    return (entry_len % 64) == 0 && entry_len <= plain_limit(entry_split) && entry_len <= plain_limit(req_split);
}

// The system-boundary split a request's own prefill runs with (0: none), i.e. what find_best must
// hold stored snapshots to for a bit-exact restore. Raw system boundaries are checkpointed and served
// at the numerically neutral 64-row boundary at or below the declared boundary.
inline int q4_request_split(const std::vector<int>& prompt, int system_prefix_tokens) {
    const int n_prompt = (int)prompt.size();
    const int aligned = system_prefix_tokens & ~63;
    return (aligned >= Tier2CheckpointPlan::kMinSystemPrefix && system_prefix_tokens < n_prompt) ? aligned : 0;
}

// Strict CLI/env parsing for --prefix-cache-system-map / XE_PREFIX_CACHE_SYSTEM_MAP.
// 0 disables the map (default); 1..256 caps the number of distinct system-prompt base snapshots
// pinned in Tier-2 RAM (and immediately spilled to Tier-3 when attached).
inline constexpr size_t kQ4SystemMapDefault = 0;
inline constexpr size_t kQ4SystemMapMax = 256;

inline size_t parse_prefix_cache_system_map_str(const std::string& raw, const char* source_name) {
    if (raw.empty()) {
        throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                 " must be an integer in [0, 256] (got '')");
    }
    for (char ch : raw) {
        if (ch < '0' || ch > '9') {
            throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                     " must be an integer in [0, 256] (got '" + raw + "')");
        }
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(raw.c_str(), &end, 10);
    if (end != raw.c_str() + raw.size() || errno == ERANGE || val > kQ4SystemMapMax) {
        throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                 " must be an integer in [0, 256] (got '" + raw + "')");
    }
    return static_cast<size_t>(val);
}

inline size_t resolve_prefix_cache_system_map_cli(
    bool prefix_cache_enabled,
    bool flag_set, const std::string& flag_val,
    const char* env_val = std::getenv("XE_PREFIX_CACHE_SYSTEM_MAP")) {
    size_t n = kQ4SystemMapDefault;
    if (flag_set) {
        n = parse_prefix_cache_system_map_str(flag_val, "--prefix-cache-system-map");
    } else if (env_val != nullptr && env_val[0] != '\0') {
        n = parse_prefix_cache_system_map_str(env_val, "XE_PREFIX_CACHE_SYSTEM_MAP");
    }
    if (n > 0 && !prefix_cache_enabled) {
        throw std::runtime_error(
            "Fail-closed: --prefix-cache-system-map / XE_PREFIX_CACHE_SYSTEM_MAP cannot be combined with --no-prefix-cache");
    }
    return n;
}

inline uint64_t q4_extend_prefix_hash(uint64_t h, std::span<const int32_t> tokens) {
    for (const int32_t token : tokens) {
        h = (h ^ static_cast<uint32_t>(token)) * 1099511628211ULL;
    }
    return h;
}

class Q4PrefixCache {
    mutable std::mutex mu_;
    bool enabled_ = true;
    size_t max_bytes_ = 0;
    size_t cur_bytes_ = 0;
    uint64_t tick_ = 0;
    std::vector<std::shared_ptr<Q4PrefixEntry>> entries_;
    std::map<size_t, size_t> len_counts_;
    std::unordered_map<uint64_t, std::vector<std::shared_ptr<Q4PrefixEntry>>> by_len_crc_;
    std::unordered_map<const void*, size_t> block_refs_;
    std::shared_ptr<Q4PrefixTier3> tier3_owned_;
    Q4PrefixTier3* tier3_ = nullptr;

    static uint64_t len_crc_key(size_t len, uint32_t crc) noexcept {
        return (static_cast<uint64_t>(len) << 32) | static_cast<uint64_t>(crc);
    }
    void index_add_locked(const std::shared_ptr<Q4PrefixEntry>& e) {
        if (!e || e->tokens.empty()) return;
        ++len_counts_[e->tokens.size()];
        by_len_crc_[len_crc_key(e->tokens.size(), e->token_crc32c)].push_back(e);
    }
    void index_remove_locked(const Q4PrefixEntry* e) {
        if (!e || e->tokens.empty()) return;
        if (auto lit = len_counts_.find(e->tokens.size()); lit != len_counts_.end()) {
            if (lit->second <= 1) len_counts_.erase(lit);
            else --lit->second;
        }
        if (auto bit = by_len_crc_.find(len_crc_key(e->tokens.size(), e->token_crc32c)); bit != by_len_crc_.end()) {
            auto& vec = bit->second;
            std::erase_if(vec, [&](const std::shared_ptr<Q4PrefixEntry>& p) { return p.get() == e; });
            if (vec.empty()) by_len_crc_.erase(bit);
        }
    }

    // System-prompt base map: entries with split_len > 0 && tokens.size() == split_len.
    struct SystemMapKey {
        uint64_t token_hash = 0;
        uint64_t images_hash = 0;
        uint32_t len = 0;
        uint32_t image_count = 0;
        uint8_t flags = 0; // bit0 has_mtp, bit1 has_dflash
        uint8_t dtype = 0;
        int32_t mtp_next_token = -1;

        bool operator==(const SystemMapKey&) const = default;
    };
    struct SystemMapKeyHash {
        size_t operator()(const SystemMapKey& k) const noexcept {
            uint64_t h = k.token_hash;
            auto mix = [&](uint64_t v) {
                h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            };
            mix(k.images_hash);
            mix(k.len);
            mix(k.image_count);
            mix(k.flags);
            mix(k.dtype);
            mix(static_cast<uint32_t>(k.mtp_next_token));
            return static_cast<size_t>(h);
        }
    };
    size_t system_map_limit_ = 0;
    size_t pinned_count_ = 0;
    uint64_t pin_tick_counter_ = 0;
    uint64_t system_map_hits_ = 0;
    std::unordered_map<SystemMapKey, std::weak_ptr<Q4PrefixEntry>, SystemMapKeyHash> system_map_;

    // Snapshots the cache declined or evicted, kept as (length, token hash) only. The Cache-Miss Inspector
    // uses them to say a chat's own snapshot is gone. Without them a chat whose snapshot was dropped is
    // reported against whatever stored entry shares its template header, e.g. token_mismatch at position 19.
    struct DroppedPrefix {
        uint64_t hash = 0;
        size_t len = 0;
        bool has_mtp = false;
        bool has_dflash = false;
        const char* reason = "";
    };
    static constexpr size_t kMaxDropped = 32;
    std::vector<DroppedPrefix> dropped_;

    static uint64_t hash_tokens(const int32_t* tokens, size_t n) {
        return q4_extend_prefix_hash(1469598103934665603ULL, std::span<const int32_t>(tokens, n));
    }
    static uint64_t hash_prefix_images(std::span<const Qwen4ImageKey> images) {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
        };
        const uint64_t cnt = images.size();
        mix(&cnt, sizeof(cnt));
        for (const auto& img : images) {
            mix(img.digest.data(), img.digest.size());
            mix(&img.prompt_pos, sizeof(img.prompt_pos));
            mix(&img.num_tokens, sizeof(img.num_tokens));
            mix(&img.grid_h, sizeof(img.grid_h));
            mix(&img.grid_w, sizeof(img.grid_w));
        }
        return h;
    }
    static bool is_system_base_entry(const Q4PrefixEntry& e) {
        return e.split_len > 0 && e.tokens.size() == static_cast<size_t>(e.split_len);
    }
    SystemMapKey system_map_key_for_entry(const Q4PrefixEntry& e) const {
        SystemMapKey k;
        k.token_hash = hash_tokens(e.tokens.data(), e.tokens.size());
        k.images_hash = hash_prefix_images(e.images);
        k.len = static_cast<uint32_t>(e.tokens.size());
        k.image_count = static_cast<uint32_t>(e.images.size());
        k.flags = static_cast<uint8_t>((e.has_mtp ? 1u : 0u) | (e.has_dflash ? 2u : 0u));
        k.dtype = e.gdn_state_dtype == GdnStateDtype::BF16 ? 1u : 0u;
        k.mtp_next_token = e.has_mtp ? e.mtp_next_token : -1;
        return k;
    }
    SystemMapKey system_map_key_for_query(const std::vector<int>& prompt, int split_len, bool need_mtp,
                                          bool need_dflash, GdnStateDtype need_gdn_dtype,
                                          std::span<const Qwen4ImageKey> requested) const {
        SystemMapKey k;
        k.token_hash = hash_tokens(reinterpret_cast<const int32_t*>(prompt.data()), static_cast<size_t>(split_len));
        const auto req_imgs = q4_prefix_images(requested, split_len);
        k.images_hash = hash_prefix_images(req_imgs);
        k.len = static_cast<uint32_t>(split_len);
        k.image_count = static_cast<uint32_t>(req_imgs.size());
        k.flags = static_cast<uint8_t>((need_mtp ? 1u : 0u) | (need_dflash ? 2u : 0u));
        k.dtype = need_gdn_dtype == GdnStateDtype::BF16 ? 1u : 0u;
        k.mtp_next_token = need_mtp ? prompt[static_cast<size_t>(split_len)] : -1;
        return k;
    }
    static bool verify_system_base_candidate(const Q4PrefixEntry& e, const std::vector<int>& prompt,
                                             bool need_mtp, bool need_dflash, int req_split,
                                             std::span<const Qwen4ImageKey> requested,
                                             GdnStateDtype need_gdn_dtype) {
        if (!is_system_base_entry(e) || e.split_len != req_split) return false;
        if (e.tokens.size() >= prompt.size()) return false;
        if (e.gdn_state_dtype != need_gdn_dtype) return false;
        if (need_mtp && !e.matches_mtp(prompt)) return false;
        if (need_dflash && !e.has_dflash) return false;
        if (!q4_split_compatible(static_cast<int>(e.tokens.size()), e.split_len, req_split)) return false;
        if (std::memcmp(e.tokens.data(), prompt.data(), e.tokens.size() * sizeof(int32_t)) != 0) return false;
        return q4_match_prefix_images(e.images, requested, static_cast<int>(e.tokens.size()), need_mtp);
    }
    void purge_system_map_locked(const Q4PrefixEntry* removed = nullptr) {
        for (auto it = system_map_.begin(); it != system_map_.end();) {
            auto sp = it->second.lock();
            if (!sp || (removed && sp.get() == removed)) {
                it = system_map_.erase(it);
            } else {
                ++it;
            }
        }
    }
    void unlink_entry_state_locked(Q4PrefixEntry& e) {
        if (e.pinned) {
            e.pinned = false;
            e.pinned_tick = 0;
            if (pinned_count_ > 0) --pinned_count_;
        }
        purge_system_map_locked(&e);
    }
    Q4PrefixEntry* find_oldest_pinned_locked() {
        Q4PrefixEntry* oldest = nullptr;
        for (const auto& e : entries_) {
            if (!e || !e->pinned) continue;
            if (!oldest || e->pinned_tick < oldest->pinned_tick) oldest = e.get();
        }
        return oldest;
    }
    void unpin_entry_locked(Q4PrefixEntry& e) {
        if (!e.pinned) return;
        e.pinned = false;
        e.pinned_tick = 0;
        if (pinned_count_ > 0) --pinned_count_;
    }
    void pin_entry_locked(Q4PrefixEntry& e) {
        if (!e.pinned) {
            e.pinned = true;
            e.pinned_tick = ++pin_tick_counter_;
            ++pinned_count_;
        }
    }
    static bool same_drop(const DroppedPrefix& a, const DroppedPrefix& b) {
        return a.len == b.len && a.hash == b.hash && a.has_mtp == b.has_mtp && a.has_dflash == b.has_dflash;
    }
    DroppedPrefix drop_key(const Q4PrefixEntry& e, const char* reason) const {
        return DroppedPrefix{hash_tokens(e.tokens.data(), e.tokens.size()), e.tokens.size(), e.has_mtp, e.has_dflash, reason};
    }
    void remember_dropped_locked(const DroppedPrefix& d) {
        std::erase_if(dropped_, [&](const DroppedPrefix& x) { return same_drop(x, d); });
        if (dropped_.size() >= kMaxDropped) dropped_.erase(dropped_.begin());
        dropped_.push_back(d);
    }
    void forget_dropped_locked(const DroppedPrefix& d) {
        std::erase_if(dropped_, [&](const DroppedPrefix& x) { return same_drop(x, d); });
    }
    template <typename Fn>
    static void for_each_cow_block(const Q4PrefixEntry& e, Fn&& fn) {
        auto visit_buf = [&](const Q4CowBuf& cb) {
            for (const auto& b : cb.blocks) {
                if (b && !b->empty()) fn(b.get(), b->size());
            }
        };
        for (const auto& r : e.ranks) {
            for (const auto& cb : r.k_cache) visit_buf(cb);
            for (const auto& cb : r.v_cache) visit_buf(cb);
            for (const auto& cb : r.k_scale) visit_buf(cb);
            for (const auto& cb : r.v_scale) visit_buf(cb);
            for (const auto& cb : r.idx_k_pool) visit_buf(cb);
            visit_buf(r.mtp_k_cache);
            visit_buf(r.mtp_v_cache);
            visit_buf(r.mtp_k_scale);
            visit_buf(r.mtp_v_scale);
            visit_buf(r.mtp_idx_k_pool);
        }
    }

    size_t entry_new_bytes_locked(const Q4PrefixEntry& e) const {
        size_t tot = e.non_cow_bytes();
        std::unordered_set<const void*> seen;
        for_each_cow_block(e, [&](const void* ptr, size_t sz) {
            if (block_refs_.find(ptr) == block_refs_.end() && seen.insert(ptr).second) tot += sz;
        });
        return tot;
    }

    void account_add_locked(const Q4PrefixEntry& e) {
        cur_bytes_ += e.non_cow_bytes();
        for_each_cow_block(e, [&](const void* ptr, size_t sz) {
            size_t& rc = block_refs_[ptr];
            if (rc == 0) cur_bytes_ += sz;
            ++rc;
        });
    }

    void account_remove_locked(const Q4PrefixEntry& e) {
        const size_t nc = e.non_cow_bytes();
        cur_bytes_ = (cur_bytes_ >= nc) ? (cur_bytes_ - nc) : 0;
        for_each_cow_block(e, [&](const void* ptr, size_t sz) {
            auto it = block_refs_.find(ptr);
            if (it == block_refs_.end()) return;
            if (it->second <= 1) {
                cur_bytes_ = (cur_bytes_ >= sz) ? (cur_bytes_ - sz) : 0;
                block_refs_.erase(it);
            } else {
                --it->second;
            }
        });
    }

    void deduplicate_cow_locked(Q4PrefixEntry& entry) {
        const int n_tok = (int)entry.tokens.size();
        const int max_full_blks = n_tok / Q4CowBuf::kBlockTokens;
        if (max_full_blks <= 0) return;

        auto share_buf = [](Q4CowBuf& dst, const Q4CowBuf& src, int from_blk, int n_blks, bool& complete) {
            if (dst.empty()) return;
            if (dst.block_bytes == 0 || dst.block_bytes != src.block_bytes) {
                complete = false;
                return;
            }
            const int lim = std::min({n_blks, (int)dst.blocks.size(), (int)src.blocks.size()});
            if (lim < n_blks && lim < (int)dst.blocks.size()) complete = false;
            for (int b = from_blk; b < lim; ++b) {
                if (src.blocks[b] && dst.blocks[b] && src.blocks[b]->size() == dst.blocks[b]->size()) {
                    dst.blocks[b] = src.blocks[b];
                } else {
                    complete = false;
                }
            }
        };

        const bool want_mtp = entry.has_mtp && entry.mtp_next_token >= 0;
        int best_shared = 0;
        int best_mtp_shared = 0;

        for (const auto& ex : entries_) {
            if (ex->split_len != entry.split_len || ex->gdn_state_dtype != entry.gdn_state_dtype ||
                ex->ranks.size() != entry.ranks.size()) continue;
            const int ex_blks = static_cast<int>(ex->block_crcs.size());
            const bool bound_mtp = want_mtp && ex->has_mtp && ex->mtp_next_token >= 0;
            const bool can_help_main = ex_blks > best_shared;
            const bool can_help_mtp = bound_mtp && ex_blks > best_mtp_shared;
            if (!can_help_main && !can_help_mtp) continue;

            const int lim_blks = std::min(max_full_blks, ex_blks);
            const int need_blk = std::min(can_help_main ? best_shared : lim_blks,
                                          can_help_mtp ? best_mtp_shared : lim_blks);
            if (need_blk >= lim_blks || ex->block_crcs[need_blk] != entry.block_crcs[need_blk]) continue;

            int shared_blks = need_blk + 1;
            while (shared_blks < lim_blks && ex->block_crcs[shared_blks] == entry.block_crcs[shared_blks]) {
                ++shared_blks;
            }
            const size_t check_bytes = static_cast<size_t>(shared_blks) * Q4CowBuf::kBlockTokens * sizeof(int32_t);
            if (std::memcmp(ex->tokens.data(), entry.tokens.data(), check_bytes) != 0) {
                const int lim_tok = std::min(n_tok, (int)ex->tokens.size());
                const auto mis = std::mismatch(ex->tokens.begin(), ex->tokens.begin() + lim_tok, entry.tokens.begin());
                shared_blks = static_cast<int>(mis.first - ex->tokens.begin()) / Q4CowBuf::kBlockTokens;
            }
            while (shared_blks > 0) {
                const int boundary = shared_blks * Q4CowBuf::kBlockTokens;
                if (q4_match_prefix_images(q4_prefix_images(ex->images, boundary), entry.images, boundary, false) &&
                    q4_image_prefix_boundary(ex->images, boundary, false)) {
                    break;
                }
                --shared_blks;
            }
            if (shared_blks <= 0) continue;
            // Only the last common block can depend on an embedding outside that
            // prefix. The target blocks never need the extra token.
            // Legacy snapshots can already contain blocks shared without checking
            // the next token. Never import their draft state into a new snapshot.
            int mtp_blks = bound_mtp ? shared_blks : 0;
            if (mtp_blks) {
                const int end = mtp_blks * Q4CowBuf::kBlockTokens;
                const int next = entry.mtp_lookahead(end);
                if (next < 0 || next != ex->mtp_lookahead(end) ||
                    !q4_image_prefix_boundary(ex->images, end, true) ||
                    !q4_image_prefix_boundary(entry.images, end, true)) --mtp_blks;
            }
            const bool do_main = shared_blks > best_shared;
            const bool do_mtp = mtp_blks > best_mtp_shared;
            if (!do_main && !do_mtp) continue;

            bool main_complete = do_main;
            bool mtp_complete = do_mtp;
            for (size_t r = 0; r < entry.ranks.size(); ++r) {
                auto& dr = entry.ranks[r];
                const auto& sr = ex->ranks[r];
                if (dr.k_cache.size() != sr.k_cache.size()) {
                    main_complete = false;
                    mtp_complete = false;
                    continue;
                }
                if (do_main) {
                    for (size_t l = 0; l < dr.k_cache.size(); ++l) {
                        share_buf(dr.k_cache[l], sr.k_cache[l], best_shared, shared_blks, main_complete);
                        share_buf(dr.v_cache[l], sr.v_cache[l], best_shared, shared_blks, main_complete);
                        if (l < dr.k_scale.size() && l < sr.k_scale.size()) {
                            share_buf(dr.k_scale[l], sr.k_scale[l], best_shared, shared_blks, main_complete);
                            share_buf(dr.v_scale[l], sr.v_scale[l], best_shared, shared_blks, main_complete);
                        }
                        if (l < dr.idx_k_pool.size() && l < sr.idx_k_pool.size()) {
                            share_buf(dr.idx_k_pool[l], sr.idx_k_pool[l], best_shared, shared_blks, main_complete);
                        }
                    }
                }
                if (do_mtp) {
                    share_buf(dr.mtp_k_cache, sr.mtp_k_cache, best_mtp_shared, mtp_blks, mtp_complete);
                    share_buf(dr.mtp_v_cache, sr.mtp_v_cache, best_mtp_shared, mtp_blks, mtp_complete);
                    share_buf(dr.mtp_k_scale, sr.mtp_k_scale, best_mtp_shared, mtp_blks, mtp_complete);
                    share_buf(dr.mtp_v_scale, sr.mtp_v_scale, best_mtp_shared, mtp_blks, mtp_complete);
                    share_buf(dr.mtp_idx_k_pool, sr.mtp_idx_k_pool, best_mtp_shared, mtp_blks, mtp_complete);
                }
            }
            if (main_complete) best_shared = shared_blks;
            if (mtp_complete) best_mtp_shared = mtp_blks;
            if (best_shared >= max_full_blks && (!want_mtp || best_mtp_shared >= max_full_blks)) break;
        }
    }

public:
    // Optional device tier, bound once before serving and read only on the slot-owning thread.
    struct VramTier {
        std::shared_ptr<Q4VramRadixCache> blocks;
        uint64_t model_identity_hash = 0;
    } vram;

    uint64_t hits_live = 0;
    uint64_t hits_snap = 0;
    uint64_t misses = 0;
    uint64_t saved_tokens = 0;
    // Capture refusals: put() declined an entry because its snapshot exceeded max_bytes().
    // Distinct from a lookup miss. A refusal used to also set a permanent length floor that
    // suppressed every longer capture, so these two numbers together are what tell an operator
    // whether the budget is actually binding on this workload. `capture_refused_max_bytes` is the
    // largest refused snapshot seen, which is the figure a --prefix-cache-mb increase would have
    // to clear.
    uint64_t capture_refused = 0;
    uint64_t capture_refused_max_bytes = 0;
    uint64_t capture_refused_max_tokens = 0;

    // Host-RAM LRU budget from MemAvailable (bytes):
    //   - < 8 GiB available -> 0 (safe on 8-16 GB RAM hosts; Tier-1 live GPU slot reuse still stays ON!)
    //   - auto (budget_mb < 0) -> min(4096 MiB, 25% of MemAvailable)
    //   - explicit budget_mb   -> min(budget_mb MiB, 25% of MemAvailable); may exceed the 4096 MiB auto cap
    static size_t select_budget_bytes(size_t avail_bytes, int64_t budget_mb) {
        if (avail_bytes < (8ULL << 30)) return 0;
        const size_t quarter = avail_bytes / 4;
        const uint64_t requested_mb = budget_mb < 0 ? 4096 : (uint64_t)budget_mb;
        // Compare in MiB before shifting so an oversized request cannot overflow.
        return requested_mb > (quarter >> 20) ? quarter : (size_t)(requested_mb << 20);
    }

    static size_t mem_available_bytes() { return static_cast<size_t>(xe2::mem_available_bytes()); }

    // avail_bytes: host RAM the budget is sized against (tests pass a fixed value).
    explicit Q4PrefixCache(bool enabled = true, int64_t budget_mb = -1, size_t avail_bytes = mem_available_bytes())
        : enabled_(enabled) {
        if (!enabled_ || budget_mb == 0) return;
        max_bytes_ = select_budget_bytes(avail_bytes, budget_mb);
        if (budget_mb > 0 && (uint64_t)budget_mb > (max_bytes_ >> 20)) {
            const char* reason = (avail_bytes < (8ULL << 30)) ? "< 8 GiB Tier-2 floor; live-slot reuse stays ON; MemAvailable=" : "25% of MemAvailable=";
            std::fprintf(stderr,
                "[WARNING] [prefix-cache] --prefix-cache-mb %lld clamped to %zu MiB (%s%.2f GiB; use --kv-quant int8 to halve snapshot RAM)\n",
                (long long)budget_mb, max_bytes_ >> 20, reason, avail_bytes / 1073741824.0);
        }
    }

    bool enabled() const { return enabled_; }
    bool is_pinned(const Q4PrefixEntry& e) const { std::lock_guard lk(mu_); return e.pinned; }
    size_t max_bytes() const { return max_bytes_; }
    size_t cur_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cur_bytes_;
    }
    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }
    std::vector<std::shared_ptr<const Q4PrefixEntry>> ram_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        return {entries_.begin(), entries_.end()};
    }
    size_t system_map_limit() const {
        std::lock_guard<std::mutex> lk(mu_);
        return system_map_limit_;
    }
    size_t pinned_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pinned_count_;
    }
    size_t system_map_size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return system_map_.size();
    }
    uint64_t system_map_hits() const {
        std::lock_guard<std::mutex> lk(mu_);
        return system_map_hits_;
    }
    Q4CaptureRefusalStats capture_refusal_stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return Q4CaptureRefusalStats{capture_refused, capture_refused_max_bytes, capture_refused_max_tokens};
    }

    bool should_save(int n_prompt, int matched_len) const {
        if (!enabled_ || max_bytes_ == 0) return false;
        if (n_prompt < 32) return false;
        return (n_prompt - matched_len) >= 16;
    }

    // Exact-key lookup: an entry whose first `len` tokens are `tokens` and whose flags match is stored.
    bool contains(const std::vector<int32_t>& tokens, int len, bool with_mtp, bool with_dflash,
                  std::span<const Qwen4ImageKey> requested = {},
                  GdnStateDtype gdn_dtype = GdnStateDtype::F32) const {
        if (len <= 0 || (size_t)len > tokens.size()) return false;
        const uint32_t crc = xe_crc32c(reinterpret_cast<const uint8_t*>(tokens.data()),
                                       static_cast<size_t>(len) * sizeof(int32_t));
        std::lock_guard<std::mutex> lk(mu_);
        const auto bit = by_len_crc_.find(len_crc_key(static_cast<size_t>(len), crc));
        if (bit == by_len_crc_.end()) return false;
        for (const auto& e : bit->second) {
            if (e->gdn_state_dtype == gdn_dtype && e->has_mtp == with_mtp && e->has_dflash == with_dflash &&
                (int)e->tokens.size() == len &&
                (!with_mtp || (size_t)len == tokens.size() || e->matches_mtp(tokens)) &&
                std::memcmp(e->tokens.data(), tokens.data(), (size_t)len * sizeof(int32_t)) == 0 &&
                q4_match_prefix_images(e->images, requested, len, with_mtp)) {
                return true;
            }
        }
        return false;
    }

    // Cap the number of distinct system-prompt base snapshots that stay pinned in Tier-2 RAM.
    // 0 disables the map/pinning (default). Existing entries are indexed and adjusted immediately.
    void set_system_map_limit(size_t n) {
        if (n > kQ4SystemMapMax) {
            throw std::invalid_argument("prefix-cache system map limit must be in [0, 256]");
        }
        std::lock_guard<std::mutex> lk(mu_);
        system_map_limit_ = n;
        if (n == 0) {
            for (auto& e : entries_) {
                if (e) unpin_entry_locked(*e);
            }
            pinned_count_ = 0;
            system_map_.clear();
            return;
        }
        system_map_.clear();
        for (const auto& e : entries_) {
            if (e && is_system_base_entry(*e)) system_map_[system_map_key_for_entry(*e)] = e;
        }
        while (pinned_count_ > n) {
            Q4PrefixEntry* oldest = find_oldest_pinned_locked();
            if (!oldest) { pinned_count_ = 0; break; }
            unpin_entry_locked(*oldest);
        }
        while (pinned_count_ < n) {
            Q4PrefixEntry* best = nullptr;
            for (const auto& e : entries_) {
                if (!e || e->pinned || !is_system_base_entry(*e)) continue;
                if (!best || e->lru_tick > best->lru_tick) best = e.get();
            }
            if (!best) break;
            pin_entry_locked(*best);
        }
    }
    void attach_tier3(std::shared_ptr<Q4PrefixTier3> store) {
        std::vector<std::shared_ptr<Q4PrefixEntry>> pinned;
        {
            std::lock_guard<std::mutex> lk(mu_);
            tier3_owned_ = store;
            tier3_ = tier3_owned_.get();
            if (store && system_map_limit_ > 0) {
                for (const auto& e : entries_) {
                    if (e && e->pinned) pinned.push_back(e);
                }
            }
        }
        if (store) {
            for (const auto& e : pinned) (void)store->spill(e);
        }
    }
    void set_tier3(Q4PrefixTier3* store) {
        std::lock_guard<std::mutex> lk(mu_);
        tier3_owned_.reset();
        tier3_ = store;
    }
    bool has_tier3() const {
        std::lock_guard<std::mutex> lk(mu_);
        return tier3_ != nullptr;
    }
    Q4Tier3Stats tier3_stats() const {
        std::shared_ptr<Q4PrefixTier3> owned;
        Q4PrefixTier3* ptr = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            owned = tier3_owned_;
            ptr = tier3_;
        }
        return ptr ? ptr->stats() : Q4Tier3Stats{};
    }
    void flush_tier3() {
        std::shared_ptr<Q4PrefixTier3> owned;
        Q4PrefixTier3* ptr = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            owned = tier3_owned_;
            ptr = tier3_;
        }
        if (ptr) ptr->flush();
    }
    static uint64_t hash_prefix_tokens(const int32_t* tokens, size_t n) {
        return hash_tokens(tokens, n);
    }

    // Longest stored entry whose tokens are a strict prefix of `prompt` and that `req_split` (the
    // request's Tier2CheckpointPlan::system_len, 0 when none) may restore bit-exactly.
    // When Tier-3 NVMe spillover is attached and holds a strictly longer verified match than Tier-2 RAM,
    // promote it from NVMe into Tier-2 RAM and return it.
    std::shared_ptr<const Q4PrefixEntry> find_best(const std::vector<int>& prompt,
                                                   bool need_mtp, bool need_dflash, int req_split = 0,
                                                   std::span<const Qwen4ImageKey> requested = {},
                                                   GdnStateDtype need_gdn_dtype = GdnStateDtype::F32) {
        if (!enabled_ || max_bytes_ == 0 || prompt.size() < 2) return nullptr;
        std::shared_ptr<Q4PrefixEntry> best;
        size_t best_len = 0;
        std::shared_ptr<Q4PrefixTier3> t3_owned;
        Q4PrefixTier3* t3 = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            // System-map fast path: exact system base snapshot at req_split, verified against the
            // full token prefix and image layout before use. The regular scan below still runs so
            // an even longer matching RAM entry (or a Tier-3 entry) wins as before.
            if (req_split > 0 && system_map_limit_ > 0 && prompt.size() > static_cast<size_t>(req_split)) {
                const SystemMapKey qk = system_map_key_for_query(prompt, req_split, need_mtp, need_dflash,
                                                                 need_gdn_dtype, requested);
                auto mit = system_map_.find(qk);
                if (mit != system_map_.end()) {
                    auto cand = mit->second.lock();
                    const bool active = cand &&
                        std::find(entries_.begin(), entries_.end(), cand) != entries_.end();
                    if (!active) {
                        system_map_.erase(mit);
                    } else if (verify_system_base_candidate(*cand, prompt, need_mtp, need_dflash, req_split,
                                                            requested, need_gdn_dtype)) {
                        best_len = cand->tokens.size();
                        best = cand;
                        ++system_map_hits_;
                    }
                }
            }
            if (!len_counts_.empty()) {
                std::vector<size_t> cand_lens;
                cand_lens.reserve(len_counts_.size());
                for (auto it = len_counts_.upper_bound(best_len);
                     it != len_counts_.end() && it->first < prompt.size(); ++it) {
                    cand_lens.push_back(it->first);
                }
                if (!cand_lens.empty()) {
                    static_assert(sizeof(int) == sizeof(int32_t));
                    const auto* raw = reinterpret_cast<const uint8_t*>(prompt.data());
                    std::vector<std::pair<size_t, uint32_t>> probes;
                    probes.reserve(cand_lens.size());
                    size_t pos = 0;
                    uint32_t crc = 0;
                    for (size_t L : cand_lens) {
                        crc = xe_crc32c(raw + pos * sizeof(int32_t), (L - pos) * sizeof(int32_t), crc);
                        pos = L;
                        probes.emplace_back(L, crc);
                    }
                    for (size_t idx = probes.size(); idx-- > 0;) {
                        const auto [n, h] = probes[idx];
                        const auto bit = by_len_crc_.find(len_crc_key(n, h));
                        if (bit == by_len_crc_.end()) continue;
                        bool matched = false;
                        for (auto& e : bit->second) {
                            if (e->gdn_state_dtype != need_gdn_dtype) continue;
                            if (need_mtp && !e->matches_mtp(prompt)) continue;
                            if (need_dflash && !e->has_dflash) continue;
                            if (!q4_split_compatible((int)n, e->split_len, req_split)) continue;
                            if (std::memcmp(e->tokens.data(), prompt.data(), n * sizeof(int32_t)) == 0 &&
                                q4_match_prefix_images(e->images, requested, static_cast<int>(n), need_mtp)) {
                                best_len = n;
                                best = e;
                                matched = true;
                                break;
                            }
                        }
                        if (matched) break;
                    }
                }
            }
            t3_owned = tier3_owned_;
            t3 = tier3_;
            if (best && !t3) best->lru_tick = ++tick_;
        }
        if (t3) {
            auto promoted = t3->find_and_load(prompt, need_mtp, need_dflash, req_split, requested,
                                              need_gdn_dtype, best_len);
            if (promoted) {
                put_impl(promoted, /*count_refusal=*/false);
                return promoted;
            }
            if (best) {
                std::lock_guard<std::mutex> lk(mu_);
                best->lru_tick = ++tick_;
            }
        }
        return best;
    }

    // Alias for find_best() matching the Tier-2/Tier-3 longest-prefix terminology.
    std::shared_ptr<const Q4PrefixEntry> find_longest_prefix(const std::vector<int>& prompt,
                                                             bool need_mtp, bool need_dflash, int req_split = 0,
                                                             std::span<const Qwen4ImageKey> requested = {},
                                                             GdnStateDtype need_gdn_dtype = GdnStateDtype::F32) {
        return find_best(prompt, need_mtp, need_dflash, req_split, requested, need_gdn_dtype);
    }

    // Cache-Miss Inspector: finds the closest stored prefix and explains why a miss occurred.
    void diagnose_miss(const std::vector<int>& prompt, bool need_mtp, bool need_dflash, int req_split,
                       std::span<const Qwen4ImageKey> requested,
                       int& out_miss_pos, std::string& out_reason,
                       GdnStateDtype need_gdn_dtype = GdnStateDtype::F32) const {
        out_miss_pos = 0;
        if (!enabled_) { out_reason = "disabled"; return; }
        if (max_bytes_ == 0) { out_reason = "budget_zero"; return; }
        std::shared_ptr<Q4PrefixTier3> t3_owned;
        Q4PrefixTier3* t3 = nullptr;
        bool ram_empty = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            t3_owned = tier3_owned_;
            t3 = tier3_;
            ram_empty = entries_.empty();
            if (ram_empty) {
                out_reason = "empty";
            } else {
                int best_common = -1;
                std::string best_reason = "token_mismatch";
                for (const auto& e : entries_) {
                    const int lim = (int)std::min(e->tokens.size(), prompt.size());
                    int c = 0;
                    while (c < lim && e->tokens[c] == prompt[c]) ++c;
                    std::string r = "token_mismatch";
                    if (c == (int)e->tokens.size() && e->tokens.size() < prompt.size()) {
                        if (e->gdn_state_dtype != need_gdn_dtype) r = "mode_mismatch_gdn_sstate";
                        else if (need_mtp && !e->has_mtp) r = "mode_mismatch_mtp";
                        else if (need_mtp && !e->matches_mtp(prompt))
                            r = e->mtp_next_token < 0 ? "mtp_lookahead_missing" : "mtp_lookahead_mismatch";
                        else if (need_dflash && !e->has_dflash) r = "mode_mismatch_dflash";
                        else if (!q4_split_compatible((int)e->tokens.size(), e->split_len, req_split)) r = "split_mismatch";
                        else if (!q4_match_prefix_images(e->images, requested, (int)e->tokens.size(), need_mtp)) r = "image_mismatch";
                    } else if (c == (int)prompt.size()) {
                        r = "prompt_shorter_than_cached";
                    }
                    if (c > best_common || (c == best_common && best_reason == "token_mismatch")) {
                        best_common = c;
                        best_reason = std::move(r);
                    }
                }
                out_miss_pos = std::max(0, best_common);
                out_reason = best_reason;

                // A snapshot of this very prompt prefix that was refused or evicted explains the miss better than
                // the stored entry that merely shares a header with it, as long as it reaches further.
                const DroppedPrefix* dropped = nullptr;
                for (const auto& d : dropped_) {
                    if (d.len >= prompt.size() || (int)d.len <= std::max(0, best_common)) continue;
                    if ((need_mtp && !d.has_mtp) || (need_dflash && !d.has_dflash)) continue;
                    if (dropped && d.len <= dropped->len) continue;
                    if (hash_tokens(prompt.data(), d.len) == d.hash) dropped = &d;
                }
                if (dropped) {
                    out_miss_pos = (int)dropped->len;
                    out_reason = dropped->reason;
                }
            }
        }
        if (t3) {
            int t3_pos = 0;
            std::string t3_reason;
            if (t3->diagnose_miss(prompt, need_mtp, need_dflash, req_split, requested, need_gdn_dtype,
                                  ram_empty ? -1 : out_miss_pos, t3_pos, t3_reason)) {
                out_miss_pos = t3_pos;
                out_reason = std::move(t3_reason);
            }
        }
    }

private:
    bool put_impl(std::shared_ptr<Q4PrefixEntry> entry, bool count_refusal) {
        if (!enabled_ || max_bytes_ == 0 || !entry || entry->tokens.empty()) return false;
        entry->recompute_bytes();
        entry->recompute_token_hashes();
        // Declared first so it runs last: after the lock is released and after every snapshot this call
        // drops (below) has been freed, hand the remaining malloc'd state buffers back to the kernel.
        // The mmap-backed KV blocks are unmapped as soon as their last owner goes.
        struct ReleaseFreeHeap {
            bool on = false;
            ~ReleaseFreeHeap() { if (on) q4_release_free_heap(); }
        } release_after;
        std::vector<std::shared_ptr<Q4PrefixEntry>> dropped_entries; // destroyed outside mu_
        std::shared_ptr<Q4PrefixTier3> t3_owned;
        Q4PrefixTier3* t3 = nullptr;
        std::vector<std::shared_ptr<Q4PrefixEntry>> evicted_to_spill;
        std::shared_ptr<Q4PrefixEntry> system_base_to_spill;
        bool stored = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (entry->total_bytes > max_bytes_) {
                if (count_refusal) {
                    // Refuse this capture. Deliberately NOT recorded as a length floor: snapshot bytes are
                    // not monotonic in the prefix length. Qwen4DFlash2Drafter::kv_ring_bytes clamps at
                    // ring_cap_, so the DFlash K/V contribution is flat beyond the window, and the rank
                    // KV is COW-shared with whatever is already resident. A capture refused at length N
                    // therefore says nothing about length N+k, and an earlier floor permanently suppressed
                    // every longer capture for that (has_mtp, has_dflash) pair. Callers compute the exact
                    // estimate themselves (prefix_snapshot_bytes plus the drafter's kv_snapshot_bytes) and
                    // compare it against max_bytes() before attempting a capture; that estimate is pure
                    // arithmetic with no device sync, so no length hint is needed to avoid the work.
                    ++capture_refused;
                    if (entry->total_bytes > capture_refused_max_bytes) {
                        capture_refused_max_bytes = entry->total_bytes;
                        capture_refused_max_tokens = (uint64_t)entry->tokens.size();
                    }
                    remember_dropped_locked(drop_key(*entry, "capture_refused"));
                }
                dropped_entries.push_back(std::move(entry));
                release_after.on = true;
                return false;
            }
            // Distinct image bytes can share all token IDs, including the image placeholders.
            if (const auto bit = by_len_crc_.find(len_crc_key(entry->tokens.size(), entry->token_crc32c));
                bit != by_len_crc_.end()) {
                Q4PrefixEntry* dup = nullptr;
                for (const auto& e : bit->second) {
                    if (e->gdn_state_dtype == entry->gdn_state_dtype &&
                        e->has_mtp == entry->has_mtp && e->has_dflash == entry->has_dflash &&
                        (!entry->has_mtp || e->mtp_next_token == entry->mtp_next_token) &&
                        e->tokens.size() == entry->tokens.size() && e->images == entry->images &&
                        std::memcmp(e->tokens.data(), entry->tokens.data(), e->tokens.size() * sizeof(int32_t)) == 0) {
                        dup = e.get();
                        break;
                    }
                }
                if (dup) {
                    for (size_t i = 0; i < entries_.size(); ++i) {
                        if (entries_[i].get() == dup) {
                            index_remove_locked(dup);
                            unlink_entry_state_locked(*dup);
                            account_remove_locked(*dup);
                            dropped_entries.push_back(std::move(entries_[i]));
                            entries_.erase(entries_.begin() + (ptrdiff_t)i);
                            release_after.on = true;
                            break;
                        }
                    }
                }
            }
            const bool new_is_system_base = system_map_limit_ > 0 && is_system_base_entry(*entry);
            if (new_is_system_base) {
                // Adding a new system base when N pins are already held releases the oldest one.
                while (pinned_count_ >= system_map_limit_) {
                    Q4PrefixEntry* oldest = find_oldest_pinned_locked();
                    if (!oldest) { pinned_count_ = 0; break; }
                    unpin_entry_locked(*oldest);
                }
            }
            // Deduplicate immutable 1024-token QSA KV & indexer prefix blocks against stored siblings (#50).
            deduplicate_cow_locked(*entry);
            t3_owned = tier3_owned_;
            t3 = tier3_;
            // Evict LRU entries until the entry's deduplicated new bytes fit within max_bytes_.
            // Pinned system bases are protected: prefer any unpinned victim, and only evict the oldest
            // pinned entry when nothing else remains to make room.
            while (!entries_.empty() && cur_bytes_ + entry_new_bytes_locked(*entry) > max_bytes_) {
                size_t victim = entries_.size();
                for (size_t i = 0; i < entries_.size(); ++i) {
                    if (entries_[i]->pinned) continue;
                    if (victim == entries_.size() || entries_[i]->lru_tick < entries_[victim]->lru_tick) victim = i;
                }
                if (victim == entries_.size()) {
                    for (size_t i = 0; i < entries_.size(); ++i) {
                        if (!entries_[i]->pinned) continue;
                        if (victim == entries_.size() || entries_[i]->pinned_tick < entries_[victim]->pinned_tick) victim = i;
                    }
                }
                if (victim == entries_.size()) break;
                std::shared_ptr<Q4PrefixEntry> victim_entry = std::move(entries_[victim]);
                index_remove_locked(victim_entry.get());
                unlink_entry_state_locked(*victim_entry);
                account_remove_locked(*victim_entry);
                entries_.erase(entries_.begin() + (ptrdiff_t)victim);
                if (t3) {
                    evicted_to_spill.push_back(std::move(victim_entry));
                } else {
                    remember_dropped_locked(drop_key(*victim_entry, "evicted_by_budget"));
                    dropped_entries.push_back(std::move(victim_entry));
                }
                release_after.on = true;
            }
            if (cur_bytes_ + entry_new_bytes_locked(*entry) <= max_bytes_) {
                entry->lru_tick = ++tick_;
                account_add_locked(*entry);
                forget_dropped_locked(drop_key(*entry, ""));
                std::shared_ptr<Q4PrefixEntry> stored_ptr = entry;
                entries_.push_back(std::move(entry));
                index_add_locked(stored_ptr);
                if (new_is_system_base) {
                    while (pinned_count_ >= system_map_limit_) {
                        Q4PrefixEntry* oldest = find_oldest_pinned_locked();
                        if (!oldest) { pinned_count_ = 0; break; }
                        unpin_entry_locked(*oldest);
                    }
                    system_map_[system_map_key_for_entry(*stored_ptr)] = stored_ptr;
                    pin_entry_locked(*stored_ptr);
                    system_base_to_spill = stored_ptr;
                }
                stored = true;
            } else {
                dropped_entries.push_back(std::move(entry));
                release_after.on = true;
            }
        }
        // A pinned/system-map base is persisted on NVMe immediately, while it remains resident in RAM.
        if (t3 && system_base_to_spill) (void)t3->spill(system_base_to_spill);
        // Hand evicted cold entries off to Tier-3 outside mu_ so NVMe spillover never blocks RAM lookups.
        if (t3 && !evicted_to_spill.empty()) {
            for (auto& ev : evicted_to_spill) {
                if (!t3->spill(ev)) {
                    std::lock_guard<std::mutex> lk(mu_);
                    remember_dropped_locked(drop_key(*ev, "evicted_by_budget"));
                }
            }
        }
        return stored;
    }

public:
    // The K/V and indexer blocks a stored entry already holds for a prefix of `tokens`: fills out's CoW buffers (one a layer, as a
    // captured rank) with the longest run of full blocks one entry has and returns its length in blocks (0: none). This is
    // deduplicate_cow_locked's rule applied before the copy: put() would replace the fresh copies of exactly these blocks by the
    // sibling's. Text only, one rank; the blocks are immutable.
    int share_prefix_blocks(const std::vector<int32_t>& tokens, int split_len, GdnStateDtype gdn_state_dtype, size_t n_layers,
                            Q4RankSnapshot& out) {
        std::lock_guard<std::mutex> lk(mu_);
        const Q4PrefixEntry* best = nullptr;
        int best_n = 0;
        for (const auto& ex : entries_) {
            if (ex->split_len != split_len || ex->gdn_state_dtype != gdn_state_dtype || ex->ranks.size() != 1 ||
                !ex->images.empty() || ex->ranks[0].k_cache.size() != n_layers) continue;
            const size_t lim = std::min(tokens.size(), ex->tokens.size());
            const auto end = std::mismatch(tokens.begin(), tokens.begin() + (ptrdiff_t)lim, ex->tokens.begin()).first;
            const int n = (int)(end - tokens.begin()) / Q4CowBuf::kBlockTokens;
            if (n > best_n) { best_n = n; best = ex.get(); }
        }
        if (!best) return 0;
        const auto& sr = best->ranks[0];
        auto each = [&](auto&& f) {
            f(out.k_cache, sr.k_cache);
            f(out.v_cache, sr.v_cache);
            f(out.k_scale, sr.k_scale);
            f(out.v_scale, sr.v_scale);
            f(out.idx_k_pool, sr.idx_k_pool);
        };
        each([&](std::vector<Q4CowBuf>&, const std::vector<Q4CowBuf>& s) {
            for (const auto& b : s) {
                if (b.empty()) continue; // a recurrent layer holds no K/V
                int n = 0;
                while (b.block_bytes > 0 && n < best_n && n < (int)b.blocks.size() && b.blocks[(size_t)n] &&
                       b.blocks[(size_t)n]->size() == b.block_bytes) ++n;
                best_n = n;
            }
        });
        if (best_n <= 0) return 0;
        each([&](std::vector<Q4CowBuf>& d, const std::vector<Q4CowBuf>& s) {
            d.assign(s.size(), {});
            for (size_t l = 0; l < s.size(); ++l) {
                if (s[l].empty()) continue;
                d[l].block_bytes = s[l].block_bytes;
                d[l].blocks.assign(s[l].blocks.begin(), s[l].blocks.begin() + best_n);
                d[l].total_bytes = s[l].block_bytes * (size_t)best_n;
            }
        });
        return best_n;
    }

    bool put(std::shared_ptr<Q4PrefixEntry> entry) {
        return put_impl(std::move(entry), /*count_refusal=*/true);
    }

    void clear_ram_only() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : entries_) {
            if (e) unlink_entry_state_locked(*e);
        }
        entries_.clear();
        len_counts_.clear();
        by_len_crc_.clear();
        system_map_.clear();
        pinned_count_ = 0;
        block_refs_.clear();
        dropped_.clear();
        cur_bytes_ = 0;
    }

    void clear() {
        std::shared_ptr<Q4PrefixTier3> t3_owned;
        Q4PrefixTier3* t3 = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& e : entries_) {
                if (e) unlink_entry_state_locked(*e);
            }
            entries_.clear();
            len_counts_.clear();
            by_len_crc_.clear();
            system_map_.clear();
            pinned_count_ = 0;
            block_refs_.clear();
            dropped_.clear();
            cur_bytes_ = 0;
            t3_owned = tier3_owned_;
            t3 = tier3_;
        }
        if (t3) t3->clear();
    }
};

inline Tier2CheckpointPlan Tier2CheckpointPlan::make(const Q4PrefixCache* cache, int n_prompt,
                                                     int cached_tokens, int system_prefix_tokens,
                                                     const std::function<bool(int)>& snapshot_fits) {
    Tier2CheckpointPlan p;
    p.n_prompt = n_prompt;
    // XE_NO_TIER2_MID keeps the pre-split numerics and the end-of-prompt-only snapshots of earlier
    // builds (parity A/B switch).
    static const bool disabled = (std::getenv("XE_NO_TIER2_MID") != nullptr);
    if (disabled || !cache || !cache->enabled() || cache->max_bytes() == 0 || n_prompt <= 0) return p;
    if (system_prefix_tokens >= kMinSystemPrefix && system_prefix_tokens < n_prompt) {
        // The GDN WY recurrence quantises the linear-attention state to BF16 once per 64-row block,
        // and the block grid runs from the launch start. Rounding the split down keeps that grid aligned
        // with an unsplit run; the remainder of the system prompt is simply re-prefilled on a restore.
        const int aligned = system_prefix_tokens & ~63;
        if (aligned >= kMinSystemPrefix) {
            p.system_len = aligned;
            // An unset predicate never silently disables the system checkpoint.
            const bool will_store = !snapshot_fits || snapshot_fits(aligned);
            if (cached_tokens < aligned && will_store) p.split_at = aligned;
        }
    }
    p.can_save = q4_natural_boundary(cached_tokens, p.system_len);
    // A prompt that ends on a natural boundary is served by its own end-of-prompt snapshot. Any other
    // prompt gets the tail checkpoint, with or without a system boundary: Q4PrefillCheckpoint no longer
    // forces the final chunk to end at n_prompt - 1 (that regrouped the GDN recurrence on every request
    // with a cache budget and changed cold-run outputs), so the tail provides the reuse at a natural
    // 64-row boundary and the chunking stays whatever the caller's cap produces.
    p.tail_on = p.can_save && (n_prompt > p.system_len + kTailMargin) && !q4_natural_boundary(n_prompt, p.system_len);
    p.next_ladder = p.can_save ? kLadderBase : 0;
    return p;
}

} // namespace xe2
