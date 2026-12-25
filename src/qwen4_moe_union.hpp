// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Union residency of the Qwen4 routed-expert tiers (XE_MOE_UNION, default ON). GPU-free: policy + tier-3 worker threads.
//
// Every expert that is neither in VRAM nor in pinned RAM is a hole: the next token that routes to it stalls on NVMe.
// Without this policy both tiers start empty and fill with the same experts (tier 2 keeps a copy of what it sends to
// VRAM), so RAM serves almost no decode miss. Union residency makes the tiers complements:
//   startup   VRAM slots take the hottest experts (hot profile first, then an even share of every layer), tier 2 the rest.
//             Never-routed VRAM residents are speculative: any miss may take their slot as if it were free.
//   decode    an expert promoted from RAM to VRAM leaves a duplicate. Its RAM slot is given to a hole (normally the
//             expert that VRAM evicted), read by background threads. No forward call waits for that read.
// When VRAM + RAM slots cover the checkpoint, no decode step reads NVMe. When they do not, the holes are the coldest
// experts. Only placement changes: the kernels read the same bytes, so outputs are bit-identical.
#include "qwen4_moe_pread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <climits>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xe2 {

inline bool moe_union_parse_switch(const char* value) { return q4_moe_route_parse_switch("XE_MOE_UNION", value, true); }

// Startup fill order of one residency class or of tier 2: the ranked keys, then expert 0 of every layer, expert 1, ...
inline std::vector<int32_t> moe_union_order(std::span<const int32_t> ranked, int n_layers, int E) {
    std::vector<int32_t> out(ranked.begin(), ranked.end());
    std::vector<uint8_t> seen((size_t)n_layers * E, 0);
    for (int32_t k : ranked) seen.at((size_t)k) = 1;
    out.reserve(seen.size());
    for (int e = 0; e < E; ++e)
        for (int l = 0; l < n_layers; ++l)
            if (!seen[(size_t)l * E + e]) out.push_back(l * E + e);
    return out;
}

struct MoeUnionMove {
    int fill = -1;    // hole to read into tier 2
    int drop = -1;    // tier-2 key that gives up its slot (-1 = an unmapped slot exists)
};

// Picks up to `max_moves` (hole, victim) pairs from L x E experts; the predicates take (layer, expert). A tier-2 copy of a VRAM resident goes first, hottest first: VRAM keeps
// that expert longest. Without duplicates, a hole only displaces a strictly colder expert.
template <class InVram, class InRam, class Pending, class Freq>
std::vector<MoeUnionMove> moe_union_plan(int L, int E, int free_slots, int max_moves, InVram&& in_vram, InRam&& in_ram,
                                         Pending&& pending, Freq&& freq) {
    std::vector<std::pair<int, int>> holes, dups, solo;   // (freq, key)
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e) {
            const bool v = in_vram(l, e), r = in_ram(l, e);
            if (v != r && v) continue;
            if (r) (v ? dups : solo).push_back({freq(l, e), l * E + e});
            else if (!pending(l * E + e)) holes.push_back({freq(l, e), l * E + e});
        }
    const auto hot = [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
    const auto cold = [](const auto& a, const auto& b) { return a.first != b.first ? a.first < b.first : a.second < b.second; };
    const auto keep = [&](auto& v, auto cmp) {
        const size_t n = std::min(v.size(), (size_t)max_moves);
        std::partial_sort(v.begin(), v.begin() + (ptrdiff_t)n, v.end(), cmp);
        v.resize(n);
    };
    keep(holes, hot);
    if (holes.empty()) return {};
    keep(dups, hot);
    keep(solo, cold);
    std::vector<MoeUnionMove> out;
    size_t d = 0, c = 0;
    for (const auto& h : holes) {
        if (free_slots > 0) { --free_slots; out.push_back({h.second, -1}); }
        else if (d < dups.size()) out.push_back({h.second, dups[d++].second});
        else if (c < solo.size() && solo[c].first < h.first) out.push_back({h.second, solo[c++].second});
        else break;
    }
    return out;
}

// Background tier-3 reads into held tier-2 slots. The engine thread submits, reaps and cancels; workers only pread.
class MoeBackfill {
public:
    static constexpr int kThreads = 4;
    explicit MoeBackfill(int threads) {
        try {
            for (int i = 0; i < threads; ++i) workers_.emplace_back([this] { loop(); });
        } catch (...) { stop(); throw; }
    }
    ~MoeBackfill() { stop(); }
    MoeBackfill(const MoeBackfill&) = delete;
    MoeBackfill& operator=(const MoeBackfill&) = delete;

    void submit(int key, int slot, std::vector<MoeReadJobDesc> jobs) {
        auto it = std::make_shared<Item>();
        it->key = key; it->slot = slot; it->jobs = std::move(jobs);
        { std::lock_guard<std::mutex> g(m_); items_.push_back(it); queued_.push_back(std::move(it)); }
        if ((size_t)key >= pending_.size()) pending_.resize((size_t)key + 1, 0);
        pending_[(size_t)key] = 1;
        ++submitted_;
        cv_.notify_one();
    }
    bool empty() const { return items_.empty(); }   // items_ is only resized by the engine thread
    size_t in_flight() const { return items_.size(); }
    bool pending(int key) const { return (size_t)key < pending_.size() && pending_[(size_t)key] != 0; }
    uint64_t submitted() const { return submitted_; }
    uint64_t landed() const { return landed_; }
    uint64_t waits() const { return waits_; }

    // The startup fill uses every worker. Once tokens are being produced one read at a time is enough, and it is all a
    // demand read can end up waiting behind.
    void set_max_running(int n) { std::lock_guard<std::mutex> g(m_); max_running_ = n; }

    // Demand reads own the device: workers finish their current read and start no other.
    void set_demand(bool on) {
        if (demand_.exchange(on) && !on) { { std::lock_guard<std::mutex> g(m_); } cv_.notify_all(); }
    }

    template <class Fn, class FailFn>
    void reap(Fn&& commit, FailFn&& on_fail) {
        if (items_.empty() || n_done_.load(std::memory_order_acquire) == 0) return;
        std::vector<std::shared_ptr<Item>> fin;
        std::string err;
        {
            std::lock_guard<std::mutex> g(m_);
            std::erase_if(items_, [&](const auto& it) { if (it->state != State::Done) return false; fin.push_back(it); return true; });
            n_done_.store(0, std::memory_order_release);
            err = error_;
            error_.clear();
        }
        for (const auto& it : fin) pending_[(size_t)it->key] = 0;
        // Commit or release every finished item before reporting a sibling I/O error, so holds never leak.
        for (const auto& it : fin) {
            if (it->ok) { commit(it->key, it->slot); ++landed_; }
            else on_fail(it->key, it->slot);
        }
        if (!err.empty()) throw std::runtime_error("MoE union backfill: " + err);
    }
    template <class Fn>
    void reap(Fn&& commit) {
        reap(std::forward<Fn>(commit), [](int, int) {});
    }
    // Key not started: forget it and return its slot. Key being read: wait until it lands (reap() commits it). Else -1.
    int cancel_or_wait(int key) {
        if (!pending(key)) return -1;
        std::unique_lock<std::mutex> lk(m_);
        const auto f = std::find_if(items_.begin(), items_.end(), [&](const auto& it) { return it->key == key; });
        if (f == items_.end()) return -1;
        const auto it = *f;
        if (it->state == State::Queued) { std::erase(queued_, it); items_.erase(f); pending_[(size_t)key] = 0; return it->slot; }
        if (it->state == State::Running) { ++waits_; done_cv_.wait(lk, [&] { return it->state == State::Done; }); }
        return -1;
    }
    // Takes back the slot of the last queued read (the coldest one), or -1.
    int cancel_newest() {
        std::lock_guard<std::mutex> g(m_);
        if (queued_.empty()) return -1;
        const auto it = queued_.back();
        queued_.pop_back();
        std::erase(items_, it);
        pending_[(size_t)it->key] = 0;
        return it->slot;
    }
    void wait_all() {
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [&] { return queued_.empty() && running_ == 0; });
    }
    void clear_noexcept() noexcept {
        std::unique_lock<std::mutex> lk(m_);
        queued_.clear();
        done_cv_.wait(lk, [&] { return running_ == 0; });
        items_.clear();
        std::fill(pending_.begin(), pending_.end(), 0);
        error_.clear();
        n_done_.store(0);
    }

private:
    enum class State : uint8_t { Queued, Running, Done };
    struct Item { int key = -1, slot = -1; std::vector<MoeReadJobDesc> jobs; State state = State::Queued; bool ok = false; };
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    std::vector<std::shared_ptr<Item>> items_;    // queued, running and unreaped
    std::deque<std::shared_ptr<Item>> queued_;
    std::vector<uint8_t> pending_;                // by key; engine thread only
    std::atomic<int> n_done_{0};
    std::atomic<bool> demand_{false};
    int running_ = 0, max_running_ = INT_MAX;
    bool stop_ = false;
    std::string error_;
    uint64_t submitted_ = 0, landed_ = 0, waits_ = 0;

    void stop() {
        clear_noexcept();
        { std::lock_guard<std::mutex> g(m_); stop_ = true; }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }
    void loop() {
        MoePreadPool::Bounce bounce;
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || (!queued_.empty() && !demand_.load() && running_ < max_running_); });
            if (stop_) return;
            const auto it = queued_.front();
            queued_.pop_front();
            it->state = State::Running;
            ++running_;
            lk.unlock();
            std::string err;
            try { for (const auto& j : it->jobs) MoePreadPool::do_job(j, bounce); } catch (const std::exception& ex) { err = ex.what(); }
            lk.lock();
            if (!err.empty() && error_.empty()) error_ = err;
            it->ok = err.empty();
            it->state = State::Done;
            --running_;
            n_done_.fetch_add(1, std::memory_order_release);
            done_cv_.notify_all();
            if (!queued_.empty()) cv_.notify_one();   // a worker held back by max_running_
        }
    }
};

}  // namespace xe2
