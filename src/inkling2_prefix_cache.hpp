// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Tier-2 Inkling-2 prefix cache: host-RAM snapshots of a slot's restoreable state, so a multi-turn
// conversation whose engine slot was handed to another request resumes without re-prefilling.
//
// Live tier (the scheduler's per-slot history): the slot keeps its exact window state for the
// tokens written since its last reset, and admission skips the reset on a history match.
// Tier-2 (this class): when every slot is cold, the longest cached strict prefix is restored
// into a fresh slot from host RAM (engine.restore_slot_prefix) and prefill resumes from there.
//
// Snapshot content per Ink2SlotPrefix: global visits keep rows [0, n); local visits keep only
// their last sliding-window rows, packed in position order and scattered back by pos % kv_cap;
// every visit adds its four short-conv rings. All of it is captured/restored in one device sync
// by the engine, on the scheduler worker thread.

#include "dense_batch_scheduler.hpp"
#include "host_util.hpp"
#include "inkling2_model.hpp"
#include "nvme_host_blob_store.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <vector>

namespace xe2 {

inline uint64_t ink2_prefix_hash(const std::vector<int32_t>& tokens, size_t n) noexcept {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)(uint32_t)tokens[(size_t)i];
        h *= 1099511628211ull;
    }
    return h;
}

class Inkling2PrefixCache final : public DensePrefixTier2 {
public:
    Inkling2PrefixCache(Inkling2Engine& engine, bool enabled, int64_t budget_mb, size_t avail_bytes = 0)
        : engine_(engine), enabled_(enabled) {
        if (budget_mb < 0) budget_mb = 4096;
        if (avail_bytes == 0) avail_bytes = mem_available_bytes();
        budget_bytes_ = (size_t)std::max<int64_t>(0, budget_mb) * 1024ull * 1024ull;
        const size_t cap = avail_bytes / 4;   // snapshots never claim more than 25% of MemAvailable
        if (budget_bytes_ > cap) budget_bytes_ = cap;
        if (enabled_ && budget_bytes_ == 0) enabled_ = false;
    }

    bool enabled() const { return enabled_; }
    size_t budget_bytes() const { return budget_bytes_; }
    void set_nvme_promote(std::function<void(const std::vector<int32_t>&)> fn) { nvme_promote_ = std::move(fn); }

    int restore(int slot, const std::vector<int32_t>& prompt, double* restore_ms = nullptr) override {
        if (!enabled_ || prompt.empty()) return 0;
        const Clock::time_point t0 = Clock::now();
        const size_t limit = prompt.size() - 1;   // the last prompt token is always computed this turn

        auto find_best = [&]() -> std::pair<std::shared_ptr<const Ink2SlotPrefix>, size_t> {
            std::lock_guard<std::mutex> lk(mu_);
            auto best = lru_.end();
            size_t best_len = 0;
            for (auto it = lru_.begin(); it != lru_.end(); ++it) {
                // A snapshot is a point-in-time state at its full token count, not a truncateable KV
                // block chain: it is valid only when the complete captured conversation is a strict
                // prefix of this prompt. Restoring a longer/divergent snapshot would leak future tokens.
                if (it->tokens.size() != (size_t)it->n_tokens || it->tokens.size() > limit) continue;
                size_t i = 0;
                while (i < it->tokens.size() && it->tokens[(size_t)i] == prompt[(size_t)i]) ++i;
                if (i != it->tokens.size()) continue;
                if (i > best_len) {
                    best_len = i;
                    best = it;
                }
            }
            if (best == lru_.end() || best_len == 0) return {{}, 0};
            lru_.splice(lru_.begin(), lru_, best);   // most-recently restored entries evict last
            return {best->snap, best_len};
        };

        auto [snap, best_len] = find_best();
        if (!snap && nvme_promote_) {
            nvme_promote_(prompt);
            std::tie(snap, best_len) = find_best();
        }
        if (!snap || best_len == 0) return 0;
        try {
            engine_.restore_slot_prefix(slot, *snap);
        } catch (...) {
            // A corrupt snapshot must never fail the request: drop it and fall back to a miss.
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = lru_.begin(); it != lru_.end(); ++it) {
                if (it->snap == snap) {
                    cur_bytes_ -= it->bytes;
                    lru_.erase(it);
                    break;
                }
            }
            return 0;
        }
        if (restore_ms != nullptr) {
            *restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
        return (int)best_len;
    }

    int64_t capture(int slot, int n_tokens, const std::vector<int32_t>& tokens, double* capture_ms = nullptr) override {
        if (!enabled_ || n_tokens != (int)tokens.size() || tokens.size() < 2) return -1;
        const Clock::time_point t0 = Clock::now();
        Ink2SlotPrefix snap;
        engine_.capture_slot_prefix(slot, n_tokens, snap);
        const size_t entry_bytes = snap.bytes() + tokens.size() * sizeof(int32_t) + 64;
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t hash = ink2_prefix_hash(tokens, tokens.size());
        // Drop entries this snapshot subsumes (an ancestor prefix is fully covered by its descendant).
        for (auto it = lru_.begin(); it != lru_.end();) {
            const auto& t = it->tokens;
            if (t.size() <= tokens.size() && std::equal(t.begin(), t.end(), tokens.begin())) {
                cur_bytes_ -= it->bytes;
                it = lru_.erase(it);
            } else {
                ++it;
            }
        }
        if (entry_bytes > budget_bytes_) {
            if (capture_ms != nullptr) {
                *capture_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            }
            return -1;   // one conversation's snapshot alone exceeds the whole budget
        }
        while (cur_bytes_ + entry_bytes > budget_bytes_ && !lru_.empty()) {
            cur_bytes_ -= lru_.back().bytes;
            lru_.pop_back();
        }
        Entry e;
        e.tokens = tokens;
        e.hash = hash;
        e.n_tokens = n_tokens;
        e.snap = std::make_shared<Ink2SlotPrefix>(std::move(snap));
        e.bytes = entry_bytes;
        e.lru = ++lru_tick_;
        cur_bytes_ += e.bytes;
        lru_.push_front(std::move(e));
        if (capture_ms != nullptr) {
            *capture_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
        return (int64_t)entry_bytes;
    }

    size_t entries() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return lru_.size();
    }
    size_t bytes() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return cur_bytes_;
    }

    struct RamSnap {
        std::vector<int32_t> tokens;
        std::shared_ptr<const Ink2SlotPrefix> snap;
        size_t bytes = 0;
    };

    std::vector<RamSnap> ram_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<RamSnap> out;
        out.reserve(lru_.size());
        for (const auto& e : lru_) out.push_back(RamSnap{e.tokens, e.snap, e.bytes});
        return out;
    }

    bool insert_loaded(std::vector<int32_t> tokens, Ink2SlotPrefix snap) {
        if (!enabled_ || tokens.size() < 2 || snap.n_tokens != (int)tokens.size()) return false;
        const size_t entry_bytes = snap.bytes() + tokens.size() * sizeof(int32_t) + 64;
        std::lock_guard<std::mutex> lk(mu_);
        if (entry_bytes > budget_bytes_) return false;
        for (const auto& e : lru_) {
            if (e.tokens == tokens) return true;
        }
        while (cur_bytes_ + entry_bytes > budget_bytes_ && !lru_.empty()) {
            cur_bytes_ -= lru_.back().bytes;
            lru_.pop_back();
        }
        Entry e;
        e.tokens = std::move(tokens);
        e.hash = ink2_prefix_hash(e.tokens, e.tokens.size());
        e.n_tokens = e.tokens.size();
        e.snap = std::make_shared<Ink2SlotPrefix>(std::move(snap));
        e.bytes = entry_bytes;
        e.lru = ++lru_tick_;
        cur_bytes_ += e.bytes;
        lru_.push_front(std::move(e));
        return true;
    }

private:
    using Clock = std::chrono::steady_clock;

    static size_t mem_available_bytes() { return static_cast<size_t>(xe2::mem_available_bytes()); }

    struct Entry {
        std::vector<int32_t> tokens;
        uint64_t hash = 0;
        int n_tokens = 0;
        std::shared_ptr<const Ink2SlotPrefix> snap;
        size_t bytes = 0;
        uint64_t lru = 0;
    };

    Inkling2Engine& engine_;
    bool enabled_ = false;
    size_t budget_bytes_ = 0;
    size_t cur_bytes_ = 0;
    uint64_t lru_tick_ = 0;
    std::list<Entry> lru_;      // front = most recent
    mutable std::mutex mu_;
    std::function<void(const std::vector<int32_t>&)> nvme_promote_;
};

} // namespace xe2
