// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// xe-core v2: zero-alloc per-session repetition and wall-clock guards shared by all engines.
//
// Matches xe2::RepetitionGuard (kMinPeriod=2, kMaxPeriod=8, kRepeats=8) bit-for-bit using a
// fixed 64-int stack ring (since p * kRepeats <= 8 * 8 = 64 for every window >= 64).
// Zero virtual dispatch, zero heap allocations per token, zero <string>/<mutex>/<functional>.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace xe2::core {

enum class XeGuardStop : uint8_t {
    None = 0,
    Repetition = 1,
    Timeout = 2,
};

constexpr const char* xe_guard_stop_reason(XeGuardStop stop) noexcept {
    switch (stop) {
        case XeGuardStop::Repetition: return "repetition";
        case XeGuardStop::Timeout:    return "timeout";
        case XeGuardStop::None:       return "";
    }
    return "";
}

constexpr const char* xe_finish_reason(bool hit_eos, XeGuardStop stop) noexcept {
    if (stop != XeGuardStop::None) return xe_guard_stop_reason(stop);
    return hit_eos ? "stop" : "length";
}

struct XeSessionGuardConfig {
    bool repetition_guard = false;
    int repetition_window = 64;
    float max_generation_seconds = 0.0f;
};

// Fixed-capacity ring buffer detecting degenerate primitive n-gram cycles (period 2..8 repeated 8x).
class XeRepetitionRing {
public:
    static constexpr int kMinPeriod = 2;
    static constexpr int kMaxPeriod = 8;
    static constexpr int kRepeats = 8;
    static constexpr int kMaxWindow = kMaxPeriod * kRepeats; // 64

    explicit XeRepetitionRing(int window = kMaxWindow) noexcept
        : window_(std::clamp(window, kMinPeriod * kRepeats, kMaxWindow)) {}

    void set_window(int window) noexcept {
        window_ = std::clamp(window, kMinPeriod * kRepeats, kMaxWindow);
        reset();
    }

    void reset() noexcept {
        head_ = 0;
        size_ = 0;
    }

    bool observe(int token) noexcept {
        ring_[head_] = token;
        head_ = (head_ + 1) % kMaxWindow;
        if (size_ < window_) ++size_;
        const int n = size_;
        for (int p = kMinPeriod; p <= kMaxPeriod; ++p) {
            const int need = p * kRepeats;
            if (n < need) continue;
            const int base = n - need;
            if (!block_primitive(p)) continue;
            bool same = true;
            for (int b = 1; b < kRepeats && same; ++b) {
                for (int j = 0; j < p; ++j) {
                    if (at(base + j) != at(base + b * p + j)) {
                        same = false;
                        break;
                    }
                }
            }
            if (same) return true;
        }
        return false;
    }

    size_t size() const noexcept { return static_cast<size_t>(size_); }
    int window() const noexcept { return window_; }

private:
    int at(int idx) const noexcept {
        const int start = (head_ - size_ + kMaxWindow) % kMaxWindow;
        return ring_[static_cast<size_t>((start + idx) % kMaxWindow)];
    }

    bool block_primitive(int p) const noexcept {
        const int base = size_ - p;
        for (int d = 1; d < p; ++d) {
            if (p % d != 0) continue;
            bool rep = true;
            for (int j = 0; j < p && rep; ++j) {
                if (at(base + j) != at(base + j % d)) rep = false;
            }
            if (rep) return false;
        }
        return true;
    }

    std::array<int, kMaxWindow> ring_{};
    int window_ = kMaxWindow;
    int head_ = 0;
    int size_ = 0;
};

// Combines repetition-loop detection and wall-clock timeout enforcement for any session.
class XeSessionGuard {
public:
    using Clock = std::chrono::steady_clock;

    XeSessionGuard() = default;

    explicit XeSessionGuard(const XeSessionGuardConfig& cfg, Clock::time_point start = {}) noexcept
        : cfg_(cfg), ring_(cfg.repetition_window), start_(start), started_(start != Clock::time_point{}) {}

    void configure(const XeSessionGuardConfig& cfg, Clock::time_point start = {}) noexcept {
        cfg_ = cfg;
        ring_.set_window(cfg.repetition_window);
        start_ = start;
        started_ = (start != Clock::time_point{});
        stop_ = XeGuardStop::None;
    }

    void start(Clock::time_point now) noexcept {
        start_ = now;
        started_ = true;
    }

    void reset() noexcept {
        ring_.reset();
        stop_ = XeGuardStop::None;
        started_ = false;
    }

    bool enabled() const noexcept {
        return cfg_.repetition_guard || cfg_.max_generation_seconds > 0.0f;
    }

    const XeSessionGuardConfig& config() const noexcept { return cfg_; }
    XeGuardStop stop() const noexcept { return stop_; }
    bool tripped() const noexcept { return stop_ != XeGuardStop::None; }
    const char* stop_reason() const noexcept { return xe_guard_stop_reason(stop_); }
    Clock::time_point start_time() const noexcept { return start_; }

    // Checks repetition first, then wall-clock timeout (matches scheduler enqueue_token order).
    // Once tripped, subsequent calls keep returning the original stop reason.
    XeGuardStop observe_token(int tid, Clock::time_point now) noexcept {
        if (stop_ != XeGuardStop::None) return stop_;
        if (!enabled()) return XeGuardStop::None;
        if (cfg_.repetition_guard && ring_.observe(tid)) {
            stop_ = XeGuardStop::Repetition;
            return stop_;
        }
        if (cfg_.max_generation_seconds > 0.0f && started_) {
            const double elapsed_s = std::chrono::duration<double>(now - start_).count();
            if (elapsed_s > static_cast<double>(cfg_.max_generation_seconds)) {
                stop_ = XeGuardStop::Timeout;
                return stop_;
            }
        }
        return XeGuardStop::None;
    }

    XeGuardStop observe_token(int tid) noexcept {
        if (!enabled() || stop_ != XeGuardStop::None) return stop_;
        return observe_token(tid, cfg_.max_generation_seconds > 0.0f ? Clock::now() : Clock::time_point{});
    }


private:
    XeSessionGuardConfig cfg_{};
    XeRepetitionRing ring_{};
    Clock::time_point start_{};
    bool started_ = false;
    XeGuardStop stop_ = XeGuardStop::None;
};

} // namespace xe2::core
