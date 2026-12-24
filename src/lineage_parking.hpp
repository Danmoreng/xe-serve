// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "lineage_prefix_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace xe2 {

// Keeps other conversations of a single-slot engine alive while one of them owns the KV cache.
//
// LineagePrefixCache knows one conversation, and its KV rows live only in VRAM. Any other prompt (a health check, a
// chat title, a second client) starts writing at row 0, so the next turn of a long agent session used to re-read its
// whole context. The lot parks the displaced conversation instead. Parking itself copies nothing but the compact ring
// state: rows go to host RAM only when the active conversation is about to overwrite them, so a 60-token request costs
// a 60-row copy, however long the parked conversation is.
//
// Invariant: VRAM row r of a parked lineage (r < len) still holds its data unless r is in [lo, hi), and then `rows`
// holds it. before_write() must therefore run before every write to rows the active conversation does not own yet.
// Host memory (rows + checkpoints, active cache included) stays inside the cache's max_bytes(), least recently parked first.
template <typename SnapshotT, typename RowsT>
class LineageParkingLot {
public:
    using Cache = LineagePrefixCache<SnapshotT>;
    using Lineage = typename Cache::Lineage;

    struct Backend {
        std::function<RowsT(int, int)> read_rows;                                // VRAM rows [a, b) -> host, complete on return
        std::function<void(const RowsT&, int)> write_rows;                       // host -> VRAM, only rows below the limit
        std::function<std::optional<std::pair<SnapshotT, uint64_t>>(int)> capture; // ring state at the live length
        uint64_t row_bytes = 0;
    };

    // Conversations that would lose fewer tokens than this are cheaper to re-read than to park.
    static constexpr int kMinTokens = 1024;

    LineageParkingLot(bool enabled, Backend backend) : enabled_(enabled && backend.row_bytes > 0), be_(std::move(backend)) {}

    bool enabled() const { return enabled_; }
    size_t size() const { return parked_.size(); }
    uint64_t bytes() const { return bytes_.load(std::memory_order_relaxed); }
    uint64_t resumed = 0, evicted = 0;

    // Run before Cache::match_and_prepare(): makes the conversation that shares the longest prefix with `prompt` the
    // active one, and parks the current one when the prompt would discard a large part of it.
    void select(Cache& cache, const std::vector<int>& prompt, bool need_spec) {
        if (!enabled_ || !cache.enabled()) return;
        guarded([&] {
            const int held = cache.held_tokens();
            const int reuse = cache.reusable_len(prompt, need_spec);
            size_t best = parked_.size();
            int best_len = std::max(reuse, kMinTokens - 1);
            for (size_t i = 0; i < parked_.size(); ++i) {
                const int len = parked_[i].lineage.reusable_len(prompt, need_spec);
                if (len > best_len) { best_len = len; best = i; }
            }
            if (best < parked_.size()) {
                Parked p = std::move(parked_[best]);
                parked_.erase(parked_.begin() + (ptrdiff_t)best);
                if (held >= kMinTokens) park(cache);
                resume(cache, std::move(p), best_len);
            } else if (held - reuse >= std::max(kMinTokens, reuse / 4)) {
                Lineage shared = cache.shared_prefix(reuse);
                park(cache);
                cache.put_lineage(std::move(shared));
            }
            trim(cache);
        });
    }

    // Saves the parked rows in [a, b) that are still only in VRAM.
    void before_write(const Cache& cache, int a, int b) {
        if (parked_.empty() || b <= a) return;
        guarded([&] {
            save(a, b);
            trim(cache);
        });
    }

    // Run after recording checkpoints of the active conversation: they share the budget with the parked ones.
    void settle(const Cache& cache) {
        if (!parked_.empty()) guarded([&] { trim(cache); });
    }

    void clear() {
        parked_.clear();
        bytes_.store(0, std::memory_order_relaxed);
    }

private:
    struct Parked {
        Lineage lineage;
        int len = 0;
        int lo = 0, hi = 0; // rows [lo, hi) are in `rows`; lo == hi: all still in VRAM
        std::vector<RowsT> rows;
    };

    // A failed copy leaves unknown rows behind: forget every parked conversation.
    template <typename F> void guarded(F&& f) {
        try { f(); } catch (...) { clear(); throw; }
        uint64_t b = 0;
        for (const auto& p : parked_) b += cost(p);
        bytes_.store(b, std::memory_order_relaxed);
    }

    uint64_t cost(const Parked& p) const { return p.lineage.bytes() + (uint64_t)(p.hi - p.lo) * be_.row_bytes; }

    void park(Cache& cache) {
        if (cache.live_valid() && cache.live_len() > 0) {
            // The rings keep moving with the next conversation: turn the live state into a checkpoint.
            if (auto snap = be_.capture(cache.live_len())) {
                const std::vector<int> live = cache.live_tokens();
                cache.record_checkpoint(live, cache.live_has_spec(), snap->second, std::move(snap->first));
            }
        }
        Parked p;
        p.lineage = cache.take_lineage();
        p.lineage.live_tokens.clear();
        p.lineage.live_valid = false;
        if (p.lineage.checkpoints.empty()) return;
        p.len = (int)p.lineage.checkpoints.back().tokens.size();
        parked_.push_back(std::move(p));
    }

    void resume(Cache& cache, Parked p, int match_len) {
        const int hi = std::min(p.hi, match_len); // deeper rows are overwritten by this prompt anyway
        if (p.lo < hi) {
            save(p.lo, hi);
            for (const auto& r : p.rows) be_.write_rows(r, hi);
        }
        cache.put_lineage(std::move(p.lineage));
        ++resumed;
    }

    void save(int a, int b) {
        for (auto& p : parked_) {
            const int e = std::min(b, p.len);
            if (a >= e) continue;
            if (p.lo == p.hi) {
                p.rows.push_back(be_.read_rows(a, e));
                p.lo = a;
                p.hi = e;
                continue;
            }
            if (a < p.lo) { p.rows.push_back(be_.read_rows(a, p.lo)); p.lo = a; }
            if (e > p.hi) { p.rows.push_back(be_.read_rows(p.hi, e)); p.hi = e; }
        }
    }

    void trim(const Cache& cache) {
        uint64_t total = cache.cur_bytes();
        for (const auto& p : parked_) total += cost(p);
        while (!parked_.empty() && total > cache.max_bytes()) {
            total -= cost(parked_.front());
            parked_.erase(parked_.begin());
            ++evicted;
        }
    }

    bool enabled_ = false;
    Backend be_;
    std::vector<Parked> parked_; // least recently parked first
    std::atomic<uint64_t> bytes_{0};
};

} // namespace xe2
