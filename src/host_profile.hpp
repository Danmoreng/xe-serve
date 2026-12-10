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
        last_ = now;
    }
    double ms(HostPhase p) const { return (double)ns_[(size_t)p] * 1e-6; }
    uint64_t count(HostPhase p) const { return count_[(size_t)p]; }

    // "wall=812.40ms | gather=1.20ms/340 record=0.00ms/0 ... other=3.10ms" for the window since the last reset().
    std::string summary(Clock::time_point now = Clock::now()) {
        static constexpr const char* names[] = {"other", "gather", "record", "submit", "sync",
                                                "topk_merge", "accept", "commit", "idle"};
        static_assert(sizeof(names) / sizeof(names[0]) == (size_t)HostPhase::Count);
        charge(now);
        double wall = 0.0;
        for (int64_t v : ns_) wall += (double)v * 1e-6;
        char buf[96];
        std::snprintf(buf, sizeof(buf), "wall=%.2fms |", wall);
        std::string out = buf;
        for (size_t p = 1; p < (size_t)HostPhase::Count; ++p) {
            std::snprintf(buf, sizeof(buf), " %s=%.2fms/%llu", names[p], (double)ns_[p] * 1e-6,
                          (unsigned long long)count_[p]);
            out += buf;
        }
        std::snprintf(buf, sizeof(buf), " other=%.2fms", (double)ns_[0] * 1e-6);
        return out + buf;
    }

private:
    void charge(Clock::time_point now) {
        ns_[(size_t)cur_] += std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_).count();
        last_ = now;
    }

    std::array<int64_t, (size_t)HostPhase::Count> ns_{};
    std::array<uint64_t, (size_t)HostPhase::Count> count_{};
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
