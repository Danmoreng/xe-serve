// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cerrno>
#include <cstdlib>
#include "host_util.hpp"
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace xe2 {

inline uint64_t parse_host_pin_headroom_bytes(const char* raw) {
    constexpr uint64_t kDefaultHeadroomMb = 4096ULL;
    constexpr uint64_t kMaxHeadroomMb = 65536ULL;
    constexpr uint64_t kDefaultBytes = kDefaultHeadroomMb << 20;
    if (raw == nullptr || raw[0] == '\0') return kDefaultBytes;

    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            std::fprintf(stderr,
                         "[L0] warning: invalid XE_HOST_PIN_HEADROOM_MB='%s' "
                         "(expected integer MiB in 0..%llu); falling back to %llu MiB\n",
                         raw, static_cast<unsigned long long>(kMaxHeadroomMb),
                         static_cast<unsigned long long>(kDefaultHeadroomMb));
            return kDefaultBytes;
        }
    }

    errno = 0;
    char* end = nullptr;
    const unsigned long long mb = std::strtoull(raw, &end, 10);
    if (end == raw || *end != '\0' || errno == ERANGE || mb > kMaxHeadroomMb) {
        std::fprintf(stderr,
                     "[L0] warning: out-of-range XE_HOST_PIN_HEADROOM_MB='%s' "
                     "(expected integer MiB in 0..%llu); falling back to %llu MiB\n",
                     raw, static_cast<unsigned long long>(kMaxHeadroomMb),
                     static_cast<unsigned long long>(kDefaultHeadroomMb));
        return kDefaultBytes;
    }
    return static_cast<uint64_t>(mb) << 20;
}

inline bool is_host_pin_headroom_env_set(const char* raw) {
    return raw != nullptr && raw[0] != '\0';
}

inline uint64_t parse_host_pin_headroom_bytes() {
    return parse_host_pin_headroom_bytes(std::getenv("XE_HOST_PIN_HEADROOM_MB"));
}

// Process-wide budget for page-locked host memory. The initial MemAvailable reading caps lifetime pinned
// bytes, and large allocations also check the current reading. On UMA integrated GPUs (LNL/PTL), GPU
// allocations also draw from system MemAvailable, so L0Runtime lowers the unconfigured default headroom
// from 4 GiB to 1 GiB via apply_uma_default().
class HostPinBudget {
public:
    static constexpr uint64_t headroom = 4ULL << 30;
    static constexpr uint64_t uma_headroom = 1ULL << 30;

    explicit HostPinBudget(uint64_t available, uint64_t headroom_bytes = headroom,
                           bool explicit_headroom = true)
        : initial_available_(available),
          headroom_(headroom_bytes),
          explicit_headroom_(explicit_headroom) {}

    static HostPinBudget& process() {
        static const char* const raw = std::getenv("XE_HOST_PIN_HEADROOM_MB");
        static const bool has_override = is_host_pin_headroom_env_set(raw);
        static const uint64_t hr = [] {
            const uint64_t parsed = parse_host_pin_headroom_bytes(raw);
            if (parsed < headroom) {
                std::fprintf(stderr,
                             "[L0] warning: XE_HOST_PIN_HEADROOM_MB lowered pinned-host headroom to %.0f MiB "
                             "(%.2f GiB; default 4096 MiB): zeMemAllocHost pinned DMA memory cannot be swapped "
                             "by Linux, so lowering headroom risks host OOM or system freeze\n",
                             parsed / 1048576.0, parsed / 1073741824.0);
            }
            return parsed;
        }();
        static HostPinBudget budget(mem_available_bytes(), hr, has_override);
        return budget;
    }

    // Lower the default pinned-host headroom on UMA integrated GPUs unless XE_HOST_PIN_HEADROOM_MB
    // was explicitly set. Idempotent and safe to call after process() has already been initialized.
    bool apply_uma_default(uint64_t uma_bytes = uma_headroom) {
        std::lock_guard<std::mutex> lk(mu_);
        if (explicit_headroom_ || uma_applied_) return false;
        uma_applied_ = true;
        if (headroom_ <= uma_bytes) return false;
        const uint64_t prev = headroom_;
        headroom_ = uma_bytes;
        std::fprintf(stderr,
                     "[L0] UMA integrated GPU: lowering default pinned-host headroom %.0f -> %.0f MiB "
                     "(override with XE_HOST_PIN_HEADROOM_MB=<MiB>)\n",
                     prev / 1048576.0, uma_bytes / 1048576.0);
        return true;
    }

    uint64_t headroom_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return headroom_;
    }

    bool try_acquire(uint64_t bytes, uint64_t available = 0) {
        if (bytes == 0) return true;
        std::lock_guard<std::mutex> lk(mu_);
        bool allowed = true;
        if (initial_available_ != 0) {
            const uint64_t total_limit = initial_available_ > headroom_ ? initial_available_ - headroom_ : 0;
            allowed = used_ <= total_limit && bytes <= total_limit - used_;
        }
        if (allowed && available != 0) {
            const uint64_t current_limit = available > headroom_ ? available - headroom_ : 0;
            allowed = bytes <= current_limit;
        }
        if (!allowed) {
            std::fprintf(stderr,
                         "[L0] warning: pinned host allocation of %.2f MiB refused by the %.0f MiB (%.2f GiB)-headroom budget "
                         "(used=%.2f MiB, initial-available=%.2f MiB, current-available=%.2f MiB; "
                         "override with XE_HOST_PIN_HEADROOM_MB=<MiB>)\n",
                         bytes / 1048576.0, headroom_ / 1048576.0, headroom_ / 1073741824.0,
                         used_ / 1048576.0, initial_available_ / 1048576.0, available / 1048576.0);
            return false;
        }
        used_ += bytes;
        return true;
    }

    void release(uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        used_ = bytes <= used_ ? used_ - bytes : 0;
    }

    uint64_t used() const {
        std::lock_guard<std::mutex> lk(mu_);
        return used_;
    }

    uint64_t remaining() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (initial_available_ == 0 || initial_available_ <= headroom_) return 0;
        const uint64_t total_limit = initial_available_ - headroom_;
        return used_ < total_limit ? total_limit - used_ : 0;
    }

private:
    const uint64_t initial_available_;
    uint64_t headroom_;
    const bool explicit_headroom_;
    bool uma_applied_ = false;
    uint64_t used_ = 0;
    mutable std::mutex mu_;
};

} // namespace xe2
