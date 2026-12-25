// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Opt-in host phase timing (XE_SERVE_HOST_PROFILE=1). Phase times are exclusive: entering a nested phase stops the
// outer phase's clock, so the phases plus `other` add up to the wall time of the window. Each thread has its own
// accumulators; the thread that drives the engine reports them.
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace xe2 {

enum class HostPhase : int { Other, Gather, Record, Submit, Sync, TopkMerge, Accept, Commit, Idle, Count };

struct HostRuntimeCounters {
    uint64_t sync_ccs = 0;
    uint64_t sync_queue = 0;
    uint64_t sync_bcs0 = 0;
    uint64_t sync_bcs1 = 0;
    uint64_t sync_event = 0;
    uint64_t wait_spin_hits = 0;
    uint64_t wait_os_blocks = 0;
    uint64_t implicit_drain_stalls = 0;
    uint64_t launches = 0;
    uint64_t barriers = 0;
    uint64_t records = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    uint64_t d2d_bytes = 0;
    uint64_t arg_hits = 0;
    uint64_t arg_misses = 0;
    uint64_t fast_cache_hits = 0;

    bool any() const noexcept {
        return (sync_ccs | sync_queue | sync_bcs0 | sync_bcs1 | sync_event |
                wait_spin_hits | wait_os_blocks | implicit_drain_stalls |
                launches | barriers | records | h2d_bytes | d2h_bytes | d2d_bytes |
                arg_hits | arg_misses | fast_cache_hits) != 0;
    }
    uint64_t total_syncs() const noexcept {
        return sync_ccs + sync_queue + sync_bcs0 + sync_bcs1 + sync_event;
    }
};

class HostProfile {
public:
    using Clock = std::chrono::steady_clock;

    static bool enabled() {
        static const bool on = [] {
            const char* v = std::getenv("XE_SERVE_HOST_PROFILE");
            return v != nullptr && v[0] == '1';
        }();
        return on;
    }
    static HostProfile& local() {
        thread_local HostProfile p;
        return p;
    }

    HostPhase enter(HostPhase p, Clock::time_point now = Clock::now()) {
        charge(now);
        const HostPhase prev = cur_;
        cur_ = p;
        ++count_[(size_t)p];
        return prev;
    }
    void leave(HostPhase prev, Clock::time_point now = Clock::now()) {
        charge(now);
        cur_ = prev;
    }
    void reset(Clock::time_point now = Clock::now()) {
        ns_.fill(0);
        count_.fill(0);
        rt_ = {};
        last_ = now;
    }
    double ms(HostPhase p) const { return (double)ns_[(size_t)p] * 1e-6; }
    uint64_t count(HostPhase p) const { return count_[(size_t)p]; }
    HostRuntimeCounters& counters() noexcept { return rt_; }
    const HostRuntimeCounters& counters() const noexcept { return rt_; }

    static void note_sync_ccs() noexcept { if (enabled()) [[unlikely]] ++local().rt_.sync_ccs; }
    static void note_sync_queue() noexcept { if (enabled()) [[unlikely]] ++local().rt_.sync_queue; }
    static void note_sync_bcs0() noexcept { if (enabled()) [[unlikely]] ++local().rt_.sync_bcs0; }
    static void note_sync_bcs1() noexcept { if (enabled()) [[unlikely]] ++local().rt_.sync_bcs1; }
    static void note_sync_event() noexcept { if (enabled()) [[unlikely]] ++local().rt_.sync_event; }
    static void note_wait_outcome(bool blocked) noexcept {
        if (enabled()) [[unlikely]] {
            if (blocked) ++local().rt_.wait_os_blocks;
            else ++local().rt_.wait_spin_hits;
        }
    }
    static void note_implicit_drain() noexcept { if (enabled()) [[unlikely]] ++local().rt_.implicit_drain_stalls; }
    static void note_launch(bool fast_hit) noexcept {
        if (enabled()) [[unlikely]] {
            auto& c = local().rt_;
            ++c.launches;
            if (fast_hit) ++c.fast_cache_hits;
        }
    }
    static void note_barrier() noexcept { if (enabled()) [[unlikely]] ++local().rt_.barriers; }
    static void note_record() noexcept { if (enabled()) [[unlikely]] ++local().rt_.records; }
    static void note_h2d(uint64_t bytes) noexcept { if (enabled()) [[unlikely]] local().rt_.h2d_bytes += bytes; }
    static void note_d2h(uint64_t bytes) noexcept { if (enabled()) [[unlikely]] local().rt_.d2h_bytes += bytes; }
    static void note_d2d(uint64_t bytes) noexcept { if (enabled()) [[unlikely]] local().rt_.d2d_bytes += bytes; }
    static void note_arg_cache(uint64_t hits, uint64_t misses) noexcept {
        if (enabled()) [[unlikely]] {
            auto& c = local().rt_;
            c.arg_hits += hits;
            c.arg_misses += misses;
        }
    }

    // "wall=812.40ms | gather=1.20ms/340 record=0.00ms/0 ... other=3.10ms" for the window since the last reset().
    std::string summary(Clock::time_point now = Clock::now()) {
        static constexpr const char* names[] = {"other", "gather", "record", "submit", "sync",
                                                "topk_merge", "accept", "commit", "idle"};
        static_assert(sizeof(names) / sizeof(names[0]) == (size_t)HostPhase::Count);
        charge(now);
        double wall = 0.0;
        for (int64_t v : ns_) wall += (double)v * 1e-6;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "wall=%.2fms |", wall);
        std::string out = buf;
        for (size_t p = 1; p < (size_t)HostPhase::Count; ++p) {
            std::snprintf(buf, sizeof(buf), " %s=%.2fms/%llu", names[p], (double)ns_[p] * 1e-6,
                          (unsigned long long)count_[p]);
            out += buf;
        }
        std::snprintf(buf, sizeof(buf), " other=%.2fms", (double)ns_[0] * 1e-6);
        out += buf;
        if (rt_.any()) {
            const uint64_t waits = rt_.wait_spin_hits + rt_.wait_os_blocks;
            const double spin_pct = waits ? (100.0 * (double)rt_.wait_spin_hits / (double)waits) : 0.0;
            const uint64_t args = rt_.arg_hits + rt_.arg_misses;
            const double arg_pct = args ? (100.0 * (double)rt_.arg_hits / (double)args) : 0.0;
            std::snprintf(buf, sizeof(buf),
                          " | sync(ccs/q/b0/b1/ev)=%llu/%llu/%llu/%llu/%llu spin=%.0f%% block=%llu drain=%llu"
                          " launch=%llu bar=%llu rec=%llu arg_hit=%.0f%% h2d=%lluB d2h=%lluB",
                          (unsigned long long)rt_.sync_ccs, (unsigned long long)rt_.sync_queue,
                          (unsigned long long)rt_.sync_bcs0, (unsigned long long)rt_.sync_bcs1,
                          (unsigned long long)rt_.sync_event, spin_pct,
                          (unsigned long long)rt_.wait_os_blocks,
                          (unsigned long long)rt_.implicit_drain_stalls,
                          (unsigned long long)rt_.launches, (unsigned long long)rt_.barriers,
                          (unsigned long long)rt_.records, arg_pct,
                          (unsigned long long)rt_.h2d_bytes, (unsigned long long)rt_.d2h_bytes);
            out += buf;
        }
        return out;
    }

private:
    void charge(Clock::time_point now) {
        ns_[(size_t)cur_] += std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_).count();
        last_ = now;
    }

    std::array<int64_t, (size_t)HostPhase::Count> ns_{};
    std::array<uint64_t, (size_t)HostPhase::Count> count_{};
    HostRuntimeCounters rt_{};
    HostPhase cur_ = HostPhase::Other;
    Clock::time_point last_ = Clock::now();
};

class HostScope {
public:
    explicit HostScope(HostPhase p) : on_(HostProfile::enabled()) {
        if (on_) prev_ = HostProfile::local().enter(p);
    }
    ~HostScope() {
        if (on_) HostProfile::local().leave(prev_);
    }
    HostScope(const HostScope&) = delete;
    HostScope& operator=(const HostScope&) = delete;

private:
    bool on_;
    HostPhase prev_ = HostPhase::Other;
};

inline void host_profile_reset() {
    if (HostProfile::enabled()) HostProfile::local().reset();
}
// Prints the window since the last reset or report, then starts the next one.
inline void host_profile_report(const char* tag) {
    if (!HostProfile::enabled()) return;
    std::fprintf(stderr, "[HOST-PROFILE %s] %s\n", tag, HostProfile::local().summary().c_str());
    HostProfile::local().reset();
}

} // namespace xe2
