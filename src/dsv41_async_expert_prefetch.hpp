// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1 cross-layer async NVMe expert prefetcher (CPU-only, header-only).
//
// During a prefill sweep every layer activates nearly all of its routed experts, so layer l+1's cold experts are known
// before layer l finishes computing. This prefetcher takes a layer's cold expert descriptors in the order the caller
// will consume them, merges adjacent file extents into multi-MB sequential runs (gap <= max_merge_gap, aligned span
// <= max_span_bytes), and reads them on a pool of pread workers into one staging arena.
//
// Staging is a rolling credit pool, not a per-layer reservation. Each read unit (one merged run, or one multi-extent
// expert) takes its bytes from the arena when it is admitted and returns them when its last expert is released, so
// the reader never waits for a whole layer to fit: it keeps reading as fast as the consumer releases. Units are
// admitted strictly in plan order (consumption windows first, ascending file offset inside a window), and a layer is
// admitted before the next one.
//
// The consumer never waits on a read that has not been admitted, so a full arena cannot deadlock it:
//   claim(layer, expert)                 true when the read is admitted (in flight or done); false drops the expert
//                                        from the plan and the caller reads it itself.
//   acquire_pinned_lease(layer, expert)  blocks only while that read is in flight; the lease points straight into the
//                                        arena (pinned Level Zero host memory when the caller supplies the arena), so
//                                        an upload needs no host copy.
//   release_lease(lease)                 returns the credits; call it once the upload has completed.
//   release_layer(layer)                 frees whatever the layer still holds (experts the router never touched).
// Descriptors mirror Exl3ExpertMeta/StageEntry:
//   contiguous expert: 1 extent { file_idx, file_off = ext_file_off, bytes = ext_bytes, dst_off = 0 }, raw_bytes =
//                       ext_bytes; the lease pointer's part offsets equal Exl3ExpertMeta::raw_off.
//   split expert:      one extent per part { file_idx, file_off = tensor file_off, bytes = tensor nbytes,
//                       dst_off = packed part offset }, raw_bytes = packed total; the lease is the packed buffer, with
//                       zeros between the parts.

#include "dsv41_engram_coalesce.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {

struct Dsv41ExpertExtent {
    uint32_t file_idx = 0;
    uint64_t file_off = 0;   // exact byte offset in the shard file
    size_t bytes = 0;        // exact byte length
    size_t dst_off = 0;      // offset inside the expert's raw buffer (0 for a contiguous expert)
};

struct Dsv41ColdExpert {
    int expert_id = 0;
    size_t raw_bytes = 0;    // bytes exposed by the expert's lease
    std::vector<Dsv41ExpertExtent> extents;
};

struct Dsv41PrefetchConfig {
    int io_threads = 12;
    size_t max_staging_bytes = 1536ull << 20;  // the credit pool: hard cap on all live staging bytes
    uint32_t align_bytes = 4096;
    uint64_t max_merge_gap = 64ull << 10;
    uint64_t max_span_bytes = 16ull << 20;     // merged sequential read cap (0 = unlimited)
    size_t max_single_read_bytes = 4ull << 20; // stripe cap per read task (0 = one read per run)
    int max_layers = 2;                        // current + one lookahead layer
    bool drop_cache = true;                    // buffered fallback: posix_fadvise(DONTNEED)
    // Consumption window: the caller hands experts in the order it will consume them, and reads are ordered by file
    // offset only inside each window of this many experts. 0 = one window (the whole layer in file order).
    size_t wave_experts = 0;
    // Optional caller-owned arena of max_staging_bytes bytes, aligned to align_bytes, that outlives the prefetcher.
    // Pinned Level Zero host memory makes every lease a zero-copy upload source. nullptr: the prefetcher allocates.
    uint8_t* arena = nullptr;
    // Raw io_uring background reader (opt-in XE_DSV41_COLD_URING, default 0); false keeps the pread worker pool.
    bool use_io_uring = false;
    // Bounded staging credit slice for selective decode/verify lookahead layers inside the same rolling pool. It never
    // reserves VRAM or host RAM slots; a lookahead layer can only admit units while its bytes fit this slice.
    size_t lookahead_staging_bytes = 192ull << 20;
    // Keep one unit per expert (selective lookahead: cancelling one prediction must not touch another's staging block).
    bool no_merge = false;
};

inline void dsv41_validate_prefetch_config(const Dsv41PrefetchConfig& c) {
    if (c.io_threads < 1) throw std::invalid_argument("Dsv41PrefetchConfig: io_threads must be >= 1");
    if (!dsv41_is_pow2(c.align_bytes) || c.align_bytes < 512)
        throw std::invalid_argument("Dsv41PrefetchConfig: align_bytes must be a power of two >= 512");
    if (c.max_staging_bytes == 0 || (c.max_staging_bytes % c.align_bytes) != 0)
        throw std::invalid_argument("Dsv41PrefetchConfig: max_staging_bytes must be a multiple of align_bytes > 0");
    if (c.max_layers < 1) throw std::invalid_argument("Dsv41PrefetchConfig: max_layers must be >= 1");
    if (c.max_single_read_bytes != 0 &&
        (c.max_single_read_bytes < c.align_bytes || (c.max_single_read_bytes % c.align_bytes) != 0))
        throw std::invalid_argument("Dsv41PrefetchConfig: max_single_read_bytes must be 0 or a multiple of align_bytes");
    if (c.max_span_bytes != 0 && c.max_span_bytes < c.align_bytes)
        throw std::invalid_argument("Dsv41PrefetchConfig: max_span_bytes must be 0 or >= align_bytes");
    if (c.arena != nullptr && (reinterpret_cast<uintptr_t>(c.arena) % c.align_bytes) != 0)
        throw std::invalid_argument("Dsv41PrefetchConfig: arena must be aligned to align_bytes");
    if (c.lookahead_staging_bytes == 0 || (c.lookahead_staging_bytes % c.align_bytes) != 0)
        throw std::invalid_argument("Dsv41PrefetchConfig: lookahead_staging_bytes must be a multiple of align_bytes > 0");
}

struct Dsv41PrefetchStats {
    uint64_t layers_queued = 0;
    uint64_t experts_requested = 0;
    uint64_t experts_ready = 0;      // experts whose read finished
    uint64_t experts_leased = 0;     // experts handed out through acquire_pinned_lease
    uint64_t experts_skipped = 0;    // experts dropped before admission (failed claim, or a unit larger than the pool)
    uint64_t raw_extent_reads = 0;   // extents before merging
    uint64_t merged_reads = 0;       // planned merged runs + multi-extent experts
    uint64_t read_tasks = 0;         // read tasks issued (admitted units only)
    uint64_t raw_bytes = 0;          // sum of raw_bytes of queued experts
    uint64_t actual_read_bytes = 0;  // aligned bytes issued (admitted units only)
    uint64_t staging_bytes_peak = 0;
    double io_ms = 0.0;              // read time summed over the workers
    double wait_ms = 0.0;            // time the consumer spent blocked in acquire_pinned_lease
    uint64_t experts_discarded = 0;  // selective lookahead predictions cancelled/released as mispredictions
    bool io_uring = false;           // background reader backend: raw io_uring, else the pread worker pool
    uint64_t io_batches = 0;         // io_uring submission batches
    uint64_t io_fallbacks = 0;       // io_uring batches that fell back to pread
};

// Selective decode / verify lookahead policy (CPU-only, header-only). Predictions come from layer l+1's previously
// accepted routed expert ids (zero GPU sync, zero extra matmul, zero CPU cost), are filtered to experts cold in both
// tiers and capped at max_experts. The rolling window of the last 64 predictions auto-throttles: below a 25% useful
// hit rate the predictor pauses for 64 layers so mispredictions do not waste Gen4 NVMe bandwidth.
template <class ColdPred>
inline std::vector<int> dsv41_filter_decode_lookahead(const std::vector<int>& prev_routed, size_t max_experts,
                                                      ColdPred&& is_cold) {
    std::vector<int> out;
    if (max_experts == 0) return out;
    out.reserve(std::min(prev_routed.size(), max_experts));
    for (int e : prev_routed) {
        if ((size_t)out.size() >= max_experts) break;
        if (e < 0) continue;
        if (std::find(out.begin(), out.end(), e) != out.end()) continue;
        if (!is_cold(e)) continue;
        out.push_back(e);
    }
    return out;
}

class Dsv41DecodeLookahead {
public:
    static constexpr size_t kWindow = 64;
    static constexpr int kCooldownLayers = 64;

    Dsv41DecodeLookahead() { configure(4); }
    explicit Dsv41DecodeLookahead(int max_experts) { configure(max_experts); }

    void configure(int max_experts) {
        if (max_experts < 1 || max_experts > 8)
            throw std::invalid_argument("Dsv41DecodeLookahead: max_experts must be in [1, 8]");
        max_experts_ = max_experts;
        clear_adaptive();
    }
    int max_experts() const noexcept { return max_experts_; }

    // Call once per layer before issuing layer l+1's prediction. false: cooling down after a low hit-rate window.
    bool begin_layer() {
        if (pause_left_ > 0) {
            --pause_left_;
            ++paused_layers_;
            paused_ = true;
            return false;
        }
        paused_ = false;
        return true;
    }

    // Record one layer's issued predictions (each prediction is a distinct candidate expert).
    void record(size_t issued, size_t hits, uint64_t wasted_bytes) {
        if (hits > issued) hits = issued;
        issued_ += issued;
        hits_ += hits;
        wasted_bytes_ += wasted_bytes;
        for (size_t i = 0; i < issued; ++i) {
            const uint8_t hit = i < hits ? 1u : 0u;
            push_window(hit);
        }
        if (window_len_ == kWindow && window_hits_ * 4u < kWindow) {
            pause_left_ = kCooldownLayers;
            paused_ = true;
            ++pause_events_;
            window_head_ = 0;
            window_len_ = 0;
            window_hits_ = 0;
        }
    }

    bool paused() const noexcept { return paused_; }
    int pause_layers_left() const noexcept { return pause_left_; }
    uint64_t issued() const noexcept { return issued_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t wasted_bytes() const noexcept { return wasted_bytes_; }
    uint64_t paused_layers() const noexcept { return paused_layers_; }
    uint64_t pause_events() const noexcept { return pause_events_; }
    size_t window_samples() const noexcept { return window_len_; }
    size_t window_hits() const noexcept { return window_hits_; }
    double useful_pct() const noexcept {
        return issued_ ? 100.0 * (double)hits_ / (double)issued_ : 0.0;
    }
    void clear_adaptive() {
        pause_left_ = 0;
        paused_ = false;
        window_head_ = 0;
        window_len_ = 0;
        window_hits_ = 0;
    }
    void reset() {
        max_experts_ = 4;
        issued_ = hits_ = wasted_bytes_ = paused_layers_ = pause_events_ = 0;
        clear_adaptive();
    }

private:
    void push_window(uint8_t hit) {
        if (window_len_ < kWindow) {
            window_[(window_head_ + window_len_) % kWindow] = hit;
            ++window_len_;
            window_hits_ += hit;
            return;
        }
        window_hits_ -= window_[window_head_];
        window_[window_head_] = hit;
        window_hits_ += hit;
        window_head_ = (window_head_ + 1) % kWindow;
    }

    int max_experts_ = 4;
    std::array<uint8_t, kWindow> window_{};
    size_t window_head_ = 0, window_len_ = 0, window_hits_ = 0;
    int pause_left_ = 0;
    bool paused_ = false;
    uint64_t issued_ = 0, hits_ = 0, wasted_bytes_ = 0, paused_layers_ = 0, pause_events_ = 0;
};

// A read-only view of one prefetched expert inside the staging arena. Valid until release_lease / release_layer.
struct Dsv41PinnedLease {
    const uint8_t* ptr = nullptr;
    size_t bytes = 0;
    int layer = -1;
    int expert_id = -1;
    explicit operator bool() const noexcept { return ptr != nullptr; }
};

// First-fit byte credits over [0, capacity) with coalescing frees. Blocks are released out of order (the consumer's
// order is not the read order), so a ring would stall behind one unreleased block.
class Dsv41StagingCredits {
public:
    explicit Dsv41StagingCredits(size_t capacity = 0) { reset(capacity); }
    void reset(size_t capacity) {
        free_.clear();
        capacity_ = capacity;
        used_ = 0;
        if (capacity > 0) free_.emplace(size_t{0}, capacity);
    }
    size_t capacity() const noexcept { return capacity_; }
    size_t used() const noexcept { return used_; }
    // Takes `bytes` contiguous credits; false when no free block is large enough.
    bool take(size_t bytes, size_t& off) {
        if (bytes == 0) return false;
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second < bytes) continue;
            off = it->first;
            const size_t rest = it->second - bytes;
            free_.erase(it);
            if (rest > 0) free_.emplace(off + bytes, rest);
            used_ += bytes;
            return true;
        }
        return false;
    }
    void give(size_t off, size_t bytes) {
        if (bytes == 0) return;
        if (off > capacity_ || bytes > capacity_ - off || bytes > used_)
            throw std::logic_error("Dsv41StagingCredits: block outside the pool");
        const size_t given = bytes;
        auto next = free_.lower_bound(off);
        if (next != free_.end() && next->first < off + bytes)
            throw std::logic_error("Dsv41StagingCredits: block is already free");
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second > off) throw std::logic_error("Dsv41StagingCredits: block is already free");
            if (prev->first + prev->second == off) {
                off = prev->first;
                bytes += prev->second;
                free_.erase(prev);
            }
        }
        if (next != free_.end() && next->first == off + bytes) {
            bytes += next->second;
            free_.erase(next);
        }
        free_.emplace(off, bytes);
        used_ -= given;
    }

private:
    std::map<size_t, size_t> free_;   // offset -> length
    size_t capacity_ = 0;
    size_t used_ = 0;
};

// One layer's reads. `units` is the admission order; each unit owns one staging block and the tasks
// [task_begin, task_end) (ascending file offset), and delivers `experts` (indices into the input list).
struct Dsv41PrefetchPlan {
    struct Task {
        int fd = -1;
        int fd_buf = -1;
        bool direct = false;
        uint32_t align = 4096;
        uint64_t off = 0;
        size_t len = 0;
        size_t need = 0;
        uint32_t file_idx = 0;
        size_t unit_off = 0;      // read destination inside the unit's staging block
        // Multi-extent expert only (copy_bytes > 0): after the read, copy [unit_off + copy_src_off, + copy_bytes) to
        // unit offset copy_dst_off and zero pad_lo bytes before / pad_hi bytes after the copied part.
        size_t copy_src_off = 0;
        size_t copy_dst_off = 0;
        size_t copy_bytes = 0;
        size_t pad_lo = 0;
        size_t pad_hi = 0;
    };
    struct Unit {
        size_t bytes = 0;         // staging credits (multiple of align_bytes)
        uint32_t task_begin = 0;
        uint32_t task_end = 0;
        uint32_t window = 0;
        bool run = false;         // merged single-extent run (false: one multi-extent expert)
        std::vector<uint32_t> experts;
    };
    struct Expert {
        uint32_t unit = 0;
        size_t ptr_off = 0;       // offset of the raw pointer inside the unit's staging block
    };
    std::vector<Unit> units;
    std::vector<Task> tasks;
    std::vector<Expert> experts;
    size_t total_buffer_bytes = 0;
    size_t max_unit_bytes = 0;
    uint64_t n_runs = 0;
    uint64_t raw_extent_reads = 0;
    uint64_t merged_reads = 0;
    uint64_t raw_bytes = 0;
    uint64_t actual_read_bytes = 0;
};

inline Dsv41PrefetchPlan dsv41_plan_expert_prefetch(const Dsv41PrefetchConfig& cfg,
                                                    const std::vector<int>& fds_direct,
                                                    const std::vector<int>& fds_buffered,
                                                    const std::vector<Dsv41ColdExpert>& experts) {
    dsv41_validate_prefetch_config(cfg);
    Dsv41PrefetchPlan plan;
    plan.experts.resize(experts.size());
    const uint64_t align = cfg.align_bytes;
    auto fdd_of = [&](uint32_t fi) -> int {
        return fi < fds_direct.size() ? fds_direct[fi] : -1;
    };
    auto fdb_of = [&](uint32_t fi) -> int {
        return fi < fds_buffered.size() ? fds_buffered[fi] : -1;
    };
    auto first_extent = [&](uint32_t ei) {
        std::pair<uint32_t, uint64_t> k{UINT32_MAX, UINT64_MAX};
        for (const Dsv41ExpertExtent& x : experts[ei].extents)
            k = std::min(k, std::pair<uint32_t, uint64_t>{x.file_idx, x.file_off});
        return k;
    };

    std::unordered_map<int, uint32_t> seen_ids;
    seen_ids.reserve(experts.size() * 2);
    std::vector<uint8_t> is_single(experts.size(), 0);
    for (size_t ei = 0; ei < experts.size(); ++ei) {
        const Dsv41ColdExpert& e = experts[ei];
        if (!seen_ids.emplace(e.expert_id, (uint32_t)ei).second)
            throw std::invalid_argument("Dsv41PrefetchPlan: duplicate expert_id " + std::to_string(e.expert_id));
        if (e.raw_bytes == 0)
            throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                        " has raw_bytes = 0");
        if (e.extents.empty())
            throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                        " has no extents");
        plan.raw_bytes += (uint64_t)e.raw_bytes;
        std::vector<std::pair<size_t, size_t>> dst_ranges;
        dst_ranges.reserve(e.extents.size());
        for (const Dsv41ExpertExtent& x : e.extents) {
            if (x.bytes == 0)
                throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                            " has a zero-length extent");
            if (x.dst_off > e.raw_bytes || x.bytes > e.raw_bytes - x.dst_off)
                throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                            " extent exceeds raw_bytes");
            if (fdd_of(x.file_idx) < 0 && fdb_of(x.file_idx) < 0)
                throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                            " references file_idx " + std::to_string(x.file_idx) +
                                            " with no open descriptor");
            dst_ranges.emplace_back(x.dst_off, x.dst_off + x.bytes);
            ++plan.raw_extent_reads;
        }
        std::sort(dst_ranges.begin(), dst_ranges.end());
        for (size_t i = 1; i < dst_ranges.size(); ++i) {
            if (dst_ranges[i].first < dst_ranges[i - 1].second)
                throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                            " has overlapping destination extents");
        }
        // A run exposes the file bytes in place, so only an expert that is exactly one extent can ride in one. An
        // expert with padding after its extent takes the multi-extent path, which zeroes the padding.
        is_single[ei] = e.extents.size() == 1 && e.extents[0].dst_off == 0 && e.raw_bytes == e.extents[0].bytes;
    }

    struct RunAcc {
        uint32_t file_idx = 0;
        uint64_t start = 0, end = 0;
        std::vector<uint32_t> experts;
    };
    auto add_run = [&](const RunAcc& a, uint32_t window) {
        const uint64_t read_start = dsv41_align_down_u64(a.start, align);
        const uint64_t read_end = dsv41_align_up_u64(a.end, align);
        const size_t read_len = (size_t)(read_end - read_start);
        Dsv41PrefetchPlan::Unit u;
        u.bytes = read_len;
        u.window = window;
        u.run = true;
        u.experts = a.experts;
        u.task_begin = (uint32_t)plan.tasks.size();
        const uint32_t ui = (uint32_t)plan.units.size();
        for (uint32_t ei : a.experts) {
            plan.experts[ei].unit = ui;
            plan.experts[ei].ptr_off = (size_t)(experts[ei].extents[0].file_off - read_start);
        }
        const int fdd = fdd_of(a.file_idx);
        const int fdb = fdb_of(a.file_idx);
        const size_t stripe = cfg.max_single_read_bytes != 0 ? cfg.max_single_read_bytes : read_len;
        for (size_t soff = 0; soff < read_len; soff += stripe) {
            const uint64_t off = read_start + soff;
            if (off >= a.end) break;
            const size_t chunk_len = std::min(stripe, read_len - soff);
            const size_t need = (size_t)std::min<uint64_t>(chunk_len, a.end - off);
            Dsv41PrefetchPlan::Task t;
            t.direct = fdd >= 0;
            t.fd = fdd >= 0 ? fdd : fdb;
            t.fd_buf = fdd >= 0 ? fdb : -1;
            t.align = (uint32_t)align;
            t.off = off;
            t.len = fdd >= 0 ? chunk_len : need;
            t.need = need;
            t.file_idx = a.file_idx;
            t.unit_off = soff;
            plan.tasks.push_back(t);
        }
        u.task_end = (uint32_t)plan.tasks.size();
        plan.units.push_back(std::move(u));
        ++plan.n_runs;
    };
    // Multi-extent expert: block = [packed raw buffer | one aligned bounce per extent].
    auto add_multi = [&](uint32_t ei, uint32_t window) {
        const Dsv41ColdExpert& e = experts[ei];
        std::vector<uint32_t> order(e.extents.size());
        for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(),
                  [&](uint32_t a, uint32_t b) { return e.extents[a].dst_off < e.extents[b].dst_off; });
        Dsv41PrefetchPlan::Unit u;
        u.window = window;
        u.experts.push_back(ei);
        u.task_begin = (uint32_t)plan.tasks.size();
        plan.experts[ei].unit = (uint32_t)plan.units.size();
        plan.experts[ei].ptr_off = 0;
        size_t pos = (size_t)dsv41_align_up_u64(e.raw_bytes, align);
        for (size_t oi = 0; oi < order.size(); ++oi) {
            const Dsv41ExpertExtent& x = e.extents[order[oi]];
            const int fdd = fdd_of(x.file_idx);
            const int fdb = fdb_of(x.file_idx);
            const size_t skew = fdd >= 0 ? (size_t)(x.file_off % align) : 0;
            const size_t io_len = fdd >= 0 ? (size_t)dsv41_align_up_u64(skew + x.bytes, align) : x.bytes;
            const size_t next_dst = oi + 1 < order.size() ? e.extents[order[oi + 1]].dst_off : e.raw_bytes;
            Dsv41PrefetchPlan::Task t;
            t.direct = fdd >= 0;
            t.fd = fdd >= 0 ? fdd : fdb;
            t.fd_buf = fdd >= 0 ? fdb : -1;
            t.align = (uint32_t)align;
            t.off = x.file_off - skew;
            t.len = io_len;
            t.need = skew + x.bytes;
            t.file_idx = x.file_idx;
            t.unit_off = pos;
            t.copy_src_off = skew;
            t.copy_dst_off = x.dst_off;
            t.copy_bytes = x.bytes;
            t.pad_lo = oi == 0 ? x.dst_off : 0;
            t.pad_hi = next_dst - (x.dst_off + x.bytes);
            plan.tasks.push_back(t);
            pos += (size_t)dsv41_align_up_u64(io_len, align);
        }
        u.bytes = pos;
        u.task_end = (uint32_t)plan.tasks.size();
        std::sort(plan.tasks.begin() + u.task_begin, plan.tasks.end(),
                  [](const Dsv41PrefetchPlan::Task& a, const Dsv41PrefetchPlan::Task& b) {
                      return a.file_idx != b.file_idx ? a.file_idx < b.file_idx : a.off < b.off;
                  });
        plan.units.push_back(std::move(u));
    };

    const size_t window_len = cfg.wave_experts != 0 ? cfg.wave_experts : std::max<size_t>(experts.size(), 1);
    std::vector<uint32_t> ids;
    std::vector<RunAcc> runs;
    struct UnitRef {
        std::pair<uint32_t, uint64_t> key;   // lowest (file_idx, file_off) of the unit
        bool multi = false;
        uint32_t idx = 0;                    // runs[] index, or the expert index of a multi-extent expert
    };
    std::vector<UnitRef> refs;
    for (size_t w0 = 0, window = 0; w0 < experts.size(); w0 += window_len, ++window) {
        const size_t w1 = std::min(experts.size(), w0 + window_len);
        ids.clear();
        runs.clear();
        refs.clear();
        for (size_t ei = w0; ei < w1; ++ei) {
            if (is_single[ei]) ids.push_back((uint32_t)ei);
            else refs.push_back({first_extent((uint32_t)ei), true, (uint32_t)ei});
        }
        std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
            const auto ka = first_extent(a), kb = first_extent(b);
            return ka != kb ? ka < kb : a < b;
        });
        for (uint32_t ei : ids) {
            const Dsv41ExpertExtent& x = experts[ei].extents[0];
            const uint64_t new_end = x.file_off + x.bytes;
            if (!runs.empty() && runs.back().file_idx == x.file_idx) {
                RunAcc& cur = runs.back();
                if (x.file_off < cur.end)
                    throw std::invalid_argument("Dsv41PrefetchPlan: overlapping expert extents in file_idx " +
                                                std::to_string(x.file_idx));
                const uint64_t span = dsv41_align_up_u64(new_end, align) - dsv41_align_down_u64(cur.start, align);
                if (!cfg.no_merge && x.file_off - cur.end <= cfg.max_merge_gap &&
                    (cfg.max_span_bytes == 0 || span <= cfg.max_span_bytes)) {
                    cur.end = new_end;
                    cur.experts.push_back(ei);
                    continue;
                }
            }
            RunAcc a;
            a.file_idx = x.file_idx;
            a.start = x.file_off;
            a.end = new_end;
            a.experts.push_back(ei);
            runs.push_back(std::move(a));
        }
        for (size_t ri = 0; ri < runs.size(); ++ri) refs.push_back({{runs[ri].file_idx, runs[ri].start}, false, (uint32_t)ri});
        // The window's units in file order, runs and multi-extent experts alike.
        std::sort(refs.begin(), refs.end(), [](const UnitRef& a, const UnitRef& b) {
            return a.key != b.key ? a.key < b.key : a.idx < b.idx;
        });
        for (const UnitRef& r : refs) {
            if (r.multi) add_multi(r.idx, (uint32_t)window);
            else add_run(runs[r.idx], (uint32_t)window);
        }
    }

    for (const auto& u : plan.units) {
        plan.total_buffer_bytes += u.bytes;
        plan.max_unit_bytes = std::max(plan.max_unit_bytes, u.bytes);
    }
    plan.merged_reads = (uint64_t)plan.units.size();
    for (const auto& t : plan.tasks) plan.actual_read_bytes += (uint64_t)t.len;
    return plan;
}

class Dsv41AsyncExpertPrefetcher {
public:
    Dsv41AsyncExpertPrefetcher(std::vector<int> fds_direct, std::vector<int> fds_buffered,
                               Dsv41PrefetchConfig cfg = {})
        : cfg_(cfg), fds_direct_(std::move(fds_direct)), fds_buffered_(std::move(fds_buffered)) {
        dsv41_validate_prefetch_config(cfg_);
        if (cfg_.arena != nullptr) {
            arena_ = cfg_.arena;
        } else {
            own_arena_.reset(cfg_.max_staging_bytes, cfg_.align_bytes);   // untouched pages cost no RAM
            arena_ = own_arena_.data();
        }
        credits_.reset(cfg_.max_staging_bytes);
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (cfg_.use_io_uring) {
            auto ring = std::make_unique<Dsv41IoUring>(64);
            if (ring->valid()) {
                uring_ = std::move(ring);
                stats_.io_uring = true;
            }
        }
        if (uring_) {
            uring_thread_ = std::thread([this] { uring_loop(); });
        } else {
            workers_.reserve((size_t)cfg_.io_threads);
            for (int i = 0; i < cfg_.io_threads; ++i) workers_.emplace_back([this] { worker_loop(); });
        }
#else
        workers_.reserve((size_t)cfg_.io_threads);
        for (int i = 0; i < cfg_.io_threads; ++i) workers_.emplace_back([this] { worker_loop(); });
#endif
    }
    ~Dsv41AsyncExpertPrefetcher() {
        cancel();
        {
            std::lock_guard<std::mutex> g(m_);
            stop_ = true;
        }
        work_cv_.notify_all();
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (uring_thread_.joinable()) uring_thread_.join();
#endif
        for (auto& t : workers_)
            if (t.joinable()) t.join();
    }
    Dsv41AsyncExpertPrefetcher(const Dsv41AsyncExpertPrefetcher&) = delete;
    Dsv41AsyncExpertPrefetcher& operator=(const Dsv41AsyncExpertPrefetcher&) = delete;

    // Queues a layer's cold experts (in the order they will be consumed) and returns immediately. Reads start as
    // staging credits allow. An expert whose read unit is larger than the whole pool is dropped (claim returns false).
    // lookahead: selective decode/verify prediction, bounded by the tiny lookahead slice of the same rolling pool.
    void prefetch_layer(int layer, const std::vector<Dsv41ColdExpert>& experts, bool lookahead = false) {
        Dsv41PrefetchConfig plan_cfg = cfg_;
        // Lookahead predictions are independent (one expert per unit) so a misprediction can be cancelled without
        // touching any other predicted expert's staging block.
        if (lookahead) {
            plan_cfg.no_merge = true;
            plan_cfg.wave_experts = 0;
        }
        Dsv41PrefetchPlan plan = dsv41_plan_expert_prefetch(plan_cfg, fds_direct_, fds_buffered_, experts);
        std::lock_guard<std::mutex> g(m_);
        if (cancelled_) throw std::runtime_error("Dsv41AsyncExpertPrefetcher: cancelled");
        if (layers_.find(layer) != layers_.end())
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: layer " + std::to_string(layer) +
                                     " is already active");
        if ((int)layers_.size() >= cfg_.max_layers)
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: max_layers (" + std::to_string(cfg_.max_layers) +
                                     ") exceeded");
        auto ls = std::make_shared<LayerState>();
        ls->layer = layer;
        ls->lookahead = lookahead;
        ls->plan = std::move(plan);
        ls->state.assign(experts.size(), ExpertState::Pending);
        ls->raw_bytes.resize(experts.size());
        ls->id_to_index.reserve(experts.size() * 2);
        for (size_t i = 0; i < experts.size(); ++i) {
            ls->raw_bytes[i] = experts[i].raw_bytes;
            ls->id_to_index.emplace(experts[i].expert_id, (uint32_t)i);
        }
        ls->units.resize(ls->plan.units.size());
        for (size_t ui = 0; ui < ls->plan.units.size(); ++ui) {
            const auto& pu = ls->plan.units[ui];
            ls->units[ui].live = (uint32_t)pu.experts.size();
            const size_t cap = lookahead ? std::min(cfg_.max_staging_bytes, cfg_.lookahead_staging_bytes)
                                         : cfg_.max_staging_bytes;
            if (pu.bytes > cap) {
                for (uint32_t ei : pu.experts) ls->state[ei] = ExpertState::Skipped;
                ls->units[ui].live = 0;
                stats_.experts_skipped += pu.experts.size();
            }
        }
        layers_.emplace(layer, ls);
        queue_.push_back(ls);
        ++stats_.layers_queued;
        stats_.experts_requested += experts.size();
        stats_.raw_extent_reads += ls->plan.raw_extent_reads;
        stats_.merged_reads += ls->plan.merged_reads;
        stats_.raw_bytes += ls->plan.raw_bytes;
        admit_locked();
    }

    // Non-blocking. true: the expert's read is admitted and acquire_pinned_lease will deliver it. false: the expert
    // is unknown, or its read has not started; it is dropped from the plan and the caller reads it itself.
    bool claim(int layer, int expert_id) {
        std::lock_guard<std::mutex> g(m_);
        LayerState* L = nullptr;
        uint32_t ei = 0;
        if (!find_locked(layer, expert_id, L, ei) || L->cancelled || L->failed) return false;
        return claim_locked(*L, ei);
    }

    // Blocks only while the expert's read is in flight. An empty lease means the expert is not prefetched (see claim).
    // Throws when the read failed or the prefetcher was cancelled.
    Dsv41PinnedLease acquire_pinned_lease(int layer, int expert_id) {
        std::unique_lock<std::mutex> lk(m_);
        auto it = layers_.find(layer);
        if (it == layers_.end()) return {};
        std::shared_ptr<LayerState> L = it->second;
        auto eit = L->id_to_index.find(expert_id);
        if (eit == L->id_to_index.end()) return {};
        const uint32_t ei = eit->second;
        if (!L->cancelled && !L->failed && !cancelled_ && !claim_locked(*L, ei)) return {};
        if (L->state[ei] == ExpertState::Reading && !L->failed && !L->cancelled && !cancelled_) {
            const auto t0 = std::chrono::steady_clock::now();
            cv_.wait(lk, [&] { return L->state[ei] != ExpertState::Reading || L->failed || L->cancelled || cancelled_; });
            stats_.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if (cancelled_ || L->cancelled) throw std::runtime_error("Dsv41AsyncExpertPrefetcher: cancelled");
        if (L->failed)
            throw std::runtime_error(L->error.empty() ? "Dsv41AsyncExpertPrefetcher: I/O failed" : L->error);
        if (L->state[ei] != ExpertState::Ready && L->state[ei] != ExpertState::Leased) return {};
        if (L->state[ei] == ExpertState::Ready) {
            L->state[ei] = ExpertState::Leased;
            ++stats_.experts_leased;
        }
        const auto& pe = L->plan.experts[ei];
        Dsv41PinnedLease lease;
        lease.ptr = arena_ + L->units[pe.unit].arena_off + pe.ptr_off;
        lease.bytes = L->raw_bytes[ei];
        lease.layer = layer;
        lease.expert_id = expert_id;
        return lease;
    }

    // Returns the lease's staging credits. A lease of a layer that was already released is a no-op.
    void release_lease(const Dsv41PinnedLease& lease) {
        if (!lease) return;
        std::lock_guard<std::mutex> g(m_);
        LayerState* L = nullptr;
        uint32_t ei = 0;
        if (!find_locked(lease.layer, lease.expert_id, L, ei) || L->state[ei] != ExpertState::Leased) return;
        L->state[ei] = ExpertState::Released;
        UnitState& us = L->units[L->plan.experts[ei].unit];
        if (us.live > 0) --us.live;
        if (us.live == 0 && us.tasks_left == 0) free_unit_locked(*L, L->plan.experts[ei].unit);
        admit_locked();
    }

    // Cancels a predicted expert that layer l+1's router did not need: releases its staging credits without ever
    // waiting for a lease consumer. A read still in flight finishes and frees its block on completion.
    bool discard(int layer, int expert_id) {
        std::lock_guard<std::mutex> g(m_);
        LayerState* L = nullptr;
        uint32_t ei = 0;
        if (!find_locked(layer, expert_id, L, ei) || L->cancelled || L->failed) return false;
        const ExpertState st = L->state[ei];
        if (st == ExpertState::Released || st == ExpertState::Skipped) return false;
        L->state[ei] = ExpertState::Released;
        UnitState& us = L->units[L->plan.experts[ei].unit];
        if (us.live > 0) --us.live;
        ++stats_.experts_discarded;
        if (us.live == 0 && us.tasks_left == 0) free_unit_locked(*L, L->plan.experts[ei].unit);
        admit_locked();
        return true;
    }

    // Frees everything a layer still holds and removes it (idempotent). Waits for that layer's in-flight reads.
    void release_layer(int layer) {
        std::unique_lock<std::mutex> lk(m_);
        auto it = layers_.find(layer);
        if (it == layers_.end()) return;
        std::shared_ptr<LayerState> L = it->second;
        kill_layer_locked(*L);
        cv_.notify_all();
        cv_.wait(lk, [&] { return L->inflight == 0; });
        free_layer_locked(*L);
        layers_.erase(layer);
        queue_.erase(std::remove(queue_.begin(), queue_.end(), L), queue_.end());
        admit_locked();
        cv_.notify_all();
    }

    // Aborts all queued and in-flight work, unblocks waiters and frees all staging. Idempotent; the prefetcher takes
    // no further layers afterwards.
    void cancel() {
        std::unique_lock<std::mutex> lk(m_);
        cancelled_ = true;
        for (auto& kv : layers_) kill_layer_locked(*kv.second);
        cv_.notify_all();
        cv_.wait(lk, [&] { return inflight_ == 0; });
        for (auto& kv : layers_) free_layer_locked(*kv.second);
        queue_.clear();
        cv_.notify_all();
    }

    // Waits until every admitted read has finished. Units still waiting for staging credits stay queued.
    void drain() {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return tasks_.empty() && inflight_ == 0; });
    }

    bool has_layer(int layer) const {
        std::lock_guard<std::mutex> g(m_);
        return layers_.find(layer) != layers_.end();
    }

    Dsv41PrefetchStats stats() const {
        std::lock_guard<std::mutex> g(m_);
        return stats_;
    }
    bool io_uring_active() const noexcept {
#ifdef DSV41_HAVE_LINUX_IO_URING
        return uring_ != nullptr && stats_.io_uring;
#else
        return false;
#endif
    }

private:
    enum class ExpertState : uint8_t { Pending, Reading, Ready, Leased, Released, Skipped };
    static constexpr size_t kNoBlock = SIZE_MAX;
    struct UnitState {
        size_t arena_off = kNoBlock;   // staging block while admitted
        uint32_t tasks_left = 0;
        uint32_t live = 0;             // experts not yet released or skipped
        bool lookahead_credit = false;
    };
    struct LayerState {
        int layer = -1;
        bool lookahead = false;
        Dsv41PrefetchPlan plan;
        std::unordered_map<int, uint32_t> id_to_index;
        std::vector<ExpertState> state;
        std::vector<size_t> raw_bytes;
        std::vector<UnitState> units;
        size_t next_unit = 0;          // first unit not yet considered for admission
        uint32_t inflight = 0;         // tasks a worker is reading
        bool failed = false;
        bool cancelled = false;
        std::string error;
    };
    struct QueuedTask {
        std::shared_ptr<LayerState> layer;
        uint32_t task = 0;
        uint32_t unit = 0;
    };

    bool find_locked(int layer, int expert_id, LayerState*& L, uint32_t& ei) {
        auto it = layers_.find(layer);
        if (it == layers_.end()) return false;
        auto eit = it->second->id_to_index.find(expert_id);
        if (eit == it->second->id_to_index.end()) return false;
        L = it->second.get();
        ei = eit->second;
        return true;
    }

    bool claim_locked(LayerState& L, uint32_t ei) {
        switch (L.state[ei]) {
            case ExpertState::Reading:
            case ExpertState::Ready:
            case ExpertState::Leased:
                return true;
            case ExpertState::Pending: {
                L.state[ei] = ExpertState::Skipped;
                UnitState& us = L.units[L.plan.experts[ei].unit];
                if (us.live > 0) --us.live;
                ++stats_.experts_skipped;
                admit_locked();   // a unit with no expert left no longer holds the head of the queue
                return false;
            }
            default:
                return false;
        }
    }

    // Admits units in plan order, oldest layer first, while the head unit fits the free staging credits.
    void admit_locked() {
        if (cancelled_) return;
        bool pushed = false;
        for (const std::shared_ptr<LayerState>& L : queue_) {
            if (L->cancelled || L->failed) continue;
            while (L->next_unit < L->units.size()) {
                const uint32_t ui = (uint32_t)L->next_unit;
                const auto& pu = L->plan.units[ui];
                UnitState& us = L->units[ui];
                if (us.live == 0) {
                    ++L->next_unit;
                    continue;
                }
                const size_t slice = std::min(cfg_.max_staging_bytes, cfg_.lookahead_staging_bytes);
                if (L->lookahead && (pu.bytes > slice || lookahead_used_ > slice - pu.bytes)) {
                    break;   // wait for this lookahead layer's credits; a normal layer behind may still proceed
                }
                size_t off = 0;
                if (!credits_.take(pu.bytes, off)) {
                    if (pushed) work_cv_.notify_all();
                    return;
                }
                if (L->lookahead) {
                    lookahead_used_ += pu.bytes;
                    us.lookahead_credit = true;
                }
                us.arena_off = off;
                us.tasks_left = pu.task_end - pu.task_begin;
                for (uint32_t ei : pu.experts)
                    if (L->state[ei] == ExpertState::Pending) L->state[ei] = ExpertState::Reading;
                for (uint32_t ti = pu.task_begin; ti < pu.task_end; ++ti) {
                    tasks_.push_back({L, ti, ui});
                    stats_.actual_read_bytes += (uint64_t)L->plan.tasks[ti].len;
                }
                stats_.read_tasks += us.tasks_left;
                stats_.staging_bytes_peak = std::max<uint64_t>(stats_.staging_bytes_peak, credits_.used());
                pushed = true;
                ++L->next_unit;
            }
        }
        if (pushed) work_cv_.notify_all();
    }

    void free_unit_locked(LayerState& L, uint32_t ui) {
        UnitState& us = L.units[ui];
        if (us.arena_off == kNoBlock) return;
        const size_t bytes = L.plan.units[ui].bytes;
        if (us.lookahead_credit) {
            lookahead_used_ = lookahead_used_ > bytes ? lookahead_used_ - bytes : 0;
            us.lookahead_credit = false;
        }
        credits_.give(us.arena_off, bytes);
        us.arena_off = kNoBlock;
    }

    // Stops a layer: no further admission, its queued tasks are dropped. In-flight reads finish on their own.
    void kill_layer_locked(LayerState& L) {
        L.cancelled = true;
        tasks_.erase(std::remove_if(tasks_.begin(), tasks_.end(),
                                    [&](const QueuedTask& q) { return q.layer.get() == &L; }),
                     tasks_.end());
    }

    // Only once the layer has no read in flight: a freed block is handed to the next unit at once.
    void free_layer_locked(LayerState& L) {
        for (uint32_t ui = 0; ui < (uint32_t)L.units.size(); ++ui) free_unit_locked(L, ui);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            work_cv_.wait(lk, [&] { return stop_ || !tasks_.empty(); });
            if (stop_) return;
            QueuedTask q = std::move(tasks_.front());
            tasks_.pop_front();
            LayerState& L = *q.layer;
            if (L.failed) continue;   // its consumer gets the error; the remaining reads are not needed
            const Dsv41PrefetchPlan::Task& pt = L.plan.tasks[q.task];
            uint8_t* const block = arena_ + L.units[q.unit].arena_off;
            ++L.inflight;
            ++inflight_;
            lk.unlock();
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            try {
                Dsv41ReadTask t;
                t.fd = pt.fd;
                t.fd_buf = pt.fd_buf;
                t.direct = pt.direct;
                t.align = pt.align;
                t.off = pt.off;
                t.len = pt.len;
                t.need = pt.need;
                t.dst = block + pt.unit_off;
                t.drop_cache = cfg_.drop_cache;
                dsv41_read_task(t);
                if (pt.copy_bytes != 0) {
                    uint8_t* dst = block + pt.copy_dst_off;
                    std::memcpy(dst, block + pt.unit_off + pt.copy_src_off, pt.copy_bytes);
                    if (pt.pad_lo != 0) std::memset(dst - pt.pad_lo, 0, pt.pad_lo);
                    if (pt.pad_hi != 0) std::memset(dst + pt.copy_bytes, 0, pt.pad_hi);
                }
            } catch (const std::exception& ex) {
                err = ex.what();
                if (err.empty()) err = "Dsv41AsyncExpertPrefetcher: I/O failed";
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            lk.lock();
            --L.inflight;
            --inflight_;
            stats_.io_ms += ms;
            bool unit_ready = false;
            if (!err.empty()) {
                if (!L.failed) {
                    L.failed = true;
                    L.error = err;
                }
            } else if (!L.cancelled && !L.failed) {
                UnitState& us = L.units[q.unit];
                if (us.tasks_left > 0 && --us.tasks_left == 0) {
                    for (uint32_t ei : L.plan.units[q.unit].experts) {
                        if (L.state[ei] != ExpertState::Reading) continue;
                        L.state[ei] = ExpertState::Ready;
                        ++stats_.experts_ready;
                        unit_ready = true;
                    }
                    if (us.live == 0) {
                        free_unit_locked(L, q.unit);
                        admit_locked();
                    }
                }
            }
            const bool should_notify =
                unit_ready || !err.empty() || L.failed || L.cancelled || cancelled_ || L.inflight == 0 || inflight_ == 0;
            if (should_notify) {
                lk.unlock();
                cv_.notify_all();
                lk.lock();
            }
        }
    }

#ifdef DSV41_HAVE_LINUX_IO_URING
    // Raw io_uring background reader: drains the admitted task queue into one rolling QD=64 batch per wake-up and
    // harvests completions as they arrive (progressive Ready publication, same lease protocol).
    struct UringItem {
        std::shared_ptr<LayerState> layer;
        uint32_t task = 0;
        uint32_t unit = 0;
        uint8_t* block = nullptr;
        std::chrono::steady_clock::time_point t0;
        bool done = false;
    };

    void finish_uring_item(UringItem& it, bool ok, const std::string& err_msg) {
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> g(m_);
            LayerState& L = *it.layer;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - it.t0).count();
            stats_.io_ms += ms;
            if (L.inflight > 0) --L.inflight;
            if (inflight_ > 0) --inflight_;
            bool unit_ready = false;
            if (!ok && !err_msg.empty()) {
                if (!L.failed) {
                    L.failed = true;
                    L.error = err_msg;
                }
            } else if (ok && !L.cancelled && !L.failed) {
                UnitState& us = L.units[it.unit];
                if (us.tasks_left > 0 && --us.tasks_left == 0) {
                    for (uint32_t ei : L.plan.units[it.unit].experts) {
                        if (L.state[ei] != ExpertState::Reading) continue;
                        L.state[ei] = ExpertState::Ready;
                        ++stats_.experts_ready;
                        unit_ready = true;
                    }
                    if (us.live == 0) {
                        free_unit_locked(L, it.unit);
                        admit_locked();
                    }
                }
            }
            should_notify = unit_ready || !ok || L.failed || L.cancelled || cancelled_ || L.inflight == 0 || inflight_ == 0;
        }
        if (should_notify) cv_.notify_all();
    }

    void uring_loop() {
        for (;;) {
            std::vector<UringItem> items;
            std::vector<Dsv41ReadTask> rtasks;
            {
                std::unique_lock<std::mutex> lk(m_);
                work_cv_.wait(lk, [&] { return stop_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) return;
                // Drain all currently admitted tasks; Dsv41IoUring keeps up to 64 reads in flight and rolls.
                while (!tasks_.empty()) {
                    QueuedTask q = std::move(tasks_.front());
                    tasks_.pop_front();
                    LayerState& L = *q.layer;
                    if (L.failed || L.cancelled || cancelled_) continue;
                    const Dsv41PrefetchPlan::Task& pt = L.plan.tasks[q.task];
                    UringItem it;
                    it.layer = q.layer;
                    it.task = q.task;
                    it.unit = q.unit;
                    it.block = arena_ + L.units[q.unit].arena_off;
                    it.t0 = std::chrono::steady_clock::now();
                    Dsv41ReadTask rt;
                    rt.fd = pt.fd;
                    rt.fd_buf = pt.fd_buf;
                    rt.direct = pt.direct;
                    rt.align = pt.align;
                    rt.off = pt.off;
                    rt.len = pt.len;
                    rt.need = pt.need;
                    rt.dst = it.block + pt.unit_off;
                    rt.drop_cache = cfg_.drop_cache;
                    ++L.inflight;
                    ++inflight_;
                    rtasks.push_back(rt);
                    items.push_back(std::move(it));
                }
                if (items.empty()) continue;
            }
            auto complete = [&](size_t ri, bool ok, const std::string& emsg) {
                UringItem& it = items[ri];
                if (it.done) return;
                it.done = true;
                if (ok) {
                    try {
                        const auto& pt = it.layer->plan.tasks[it.task];
                        if (pt.copy_bytes != 0) {
                            uint8_t* dst = it.block + pt.copy_dst_off;
                            std::memcpy(dst, it.block + pt.unit_off + pt.copy_src_off, pt.copy_bytes);
                            if (pt.pad_lo != 0) std::memset(dst - pt.pad_lo, 0, pt.pad_lo);
                            if (pt.pad_hi != 0) std::memset(dst + pt.copy_bytes, 0, pt.pad_hi);
                        }
                    } catch (const std::exception& ex) {
                        finish_uring_item(it, false, ex.what());
                        return;
                    }
                }
                finish_uring_item(it, ok, emsg);
            };
            std::string uerr;
            const size_t n = rtasks.size();
            const bool ran = uring_ && uring_->run(
                rtasks,
                [&](size_t ti) {
                    if (ti < n) complete(ti, true, {});
                },
                nullptr, uerr);
            {
                std::lock_guard<std::mutex> g(m_);
                ++stats_.io_batches;
            }
            if (!ran) {
                // Ring unusable before any task ran: fall back to plain pread for this batch and all later ones.
                {
                    std::lock_guard<std::mutex> g(m_);
                    ++stats_.io_fallbacks;
                    stats_.io_uring = false;
                }
                for (size_t i = 0; i < n; ++i) {
                    std::string emsg;
                    try {
                        dsv41_read_task(rtasks[i]);
                    } catch (const std::exception& ex) {
                        emsg = ex.what();
                        if (emsg.empty()) emsg = "Dsv41AsyncExpertPrefetcher: I/O failed";
                    }
                    complete(i, emsg.empty(), emsg);
                }
                uring_.reset();
                continue;
            }
            for (size_t i = 0; i < n; ++i) {
                if (!items[i].done) {
                    const std::string emsg = uerr.empty() ? std::string("Dsv41AsyncExpertPrefetcher: I/O failed") : uerr;
                    complete(i, false, emsg);
                }
            }
        }
    }
#endif

    Dsv41PrefetchConfig cfg_;
    std::vector<int> fds_direct_;
    std::vector<int> fds_buffered_;
    Dsv41AlignedBuffer own_arena_;
    uint8_t* arena_ = nullptr;
    mutable std::mutex m_;
    std::condition_variable cv_;        // consumers: expert state, in-flight counts
    std::condition_variable work_cv_;   // workers: tasks_, stop_
    Dsv41StagingCredits credits_;
    std::deque<QueuedTask> tasks_;
    std::deque<std::shared_ptr<LayerState>> queue_;
    std::unordered_map<int, std::shared_ptr<LayerState>> layers_;
    uint32_t inflight_ = 0;
    size_t lookahead_used_ = 0;
    bool cancelled_ = false;
    bool stop_ = false;
    Dsv41PrefetchStats stats_;
    std::vector<std::thread> workers_;
#ifdef DSV41_HAVE_LINUX_IO_URING
    std::unique_ptr<Dsv41IoUring> uring_;
    std::thread uring_thread_;
#endif
};

}  // namespace xe2
