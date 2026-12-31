// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Idle write-behind persistence for Tier-2 RAM prefix snapshots.
//
// When Tier-3 NVMe prefix cache is active, completed RAM-resident snapshots are copied to the
// existing XEP3 store after a short idle window. Snapshots stay hot in Tier-2 RAM. Eviction later
// skips a second disk write when the identical key is already committed. Background writes pause
// while a request is in flight and resume after the idle window. Rollback: XE_KV_NVME_IDLE_PERSIST_MS=0
// or --no-kv-cache-idle-persist.
#include "qwen4_nvme_prefix_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace xe2 {

inline constexpr int kNvmeIdlePersistDefaultMs = 3000;
inline constexpr int kNvmeIdlePersistMaxMs     = 600000;

struct NvmeIdlePersistOptions {
    bool enabled = true;
    int idle_ms = kNvmeIdlePersistDefaultMs;
};

struct NvmeIdlePersistStats {
    uint64_t idle_persisted = 0;
    uint64_t idle_skipped_dedup = 0;
    uint64_t idle_write_bytes = 0;
};

inline int parse_nvme_idle_persist_ms_str(const std::string& raw, const char* source_name) {
    if (raw.empty()) {
        throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                 " must be an integer in [0, 600000] ms (got '')");
    }
    for (size_t i = 0; i < raw.size(); ++i) {
        const char ch = raw[i];
        if (ch < '0' || ch > '9') {
            throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                     " must be an integer in [0, 600000] ms (got '" + raw + "')");
        }
    }
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(raw.c_str(), &end, 10);
    if (end != raw.c_str() + raw.size() || errno == ERANGE ||
        val < 0 || val > kNvmeIdlePersistMaxMs) {
        throw std::runtime_error(std::string("Fail-closed: ") + source_name +
                                 " must be an integer in [0, 600000] ms (got '" + raw + "')");
    }
    return static_cast<int>(val);
}

inline NvmeIdlePersistOptions resolve_nvme_idle_persist_cli(
    bool nvme_prefix_enabled,
    bool disable_flag_set,
    bool ms_flag_set, const std::string& ms_flag_val,
    const char* env_ms = std::getenv("XE_KV_NVME_IDLE_PERSIST_MS")) {
    NvmeIdlePersistOptions out;
    if (disable_flag_set && ms_flag_set) {
        throw std::runtime_error(
            "Fail-closed: --no-kv-cache-idle-persist cannot be combined with --kv-cache-idle-persist-ms");
    }
    if ((disable_flag_set || ms_flag_set) && !nvme_prefix_enabled) {
        throw std::runtime_error(
            "Fail-closed: --kv-cache-idle-persist-ms / --no-kv-cache-idle-persist require --prefix-cache-nvme-dir");
    }
    if (!nvme_prefix_enabled) {
        out.enabled = false;
        out.idle_ms = 0;
        return out;
    }
    if (disable_flag_set) {
        out.enabled = false;
        out.idle_ms = 0;
        return out;
    }
    if (ms_flag_set) {
        out.idle_ms = parse_nvme_idle_persist_ms_str(ms_flag_val, "--kv-cache-idle-persist-ms");
    } else if (env_ms != nullptr && env_ms[0] != '\0') {
        out.idle_ms = parse_nvme_idle_persist_ms_str(env_ms, "XE_KV_NVME_IDLE_PERSIST_MS");
    }
    out.enabled = out.idle_ms > 0;
    return out;
}

// Shared request-activity signal. HTTP non-probe requests and generate() both take a lease so
// idle writes never overlap decode/prefill I/O.
class NvmeIdleActivity {
    std::atomic<int> inflight_{0};
    std::atomic<int64_t> last_busy_ns_{now_ns()};
    std::atomic<uint64_t> seq_{0};
    mutable std::mutex mu_;
    std::condition_variable cv_;

    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

public:
    class Lease {
        NvmeIdleActivity* owner_ = nullptr;
    public:
        Lease() = default;
        explicit Lease(NvmeIdleActivity* owner) : owner_(owner) {
            if (owner_) owner_->begin();
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& o) noexcept : owner_(o.owner_) { o.owner_ = nullptr; }
        Lease& operator=(Lease&& o) noexcept {
            if (this != &o) {
                if (owner_) owner_->end();
                owner_ = o.owner_;
                o.owner_ = nullptr;
            }
            return *this;
        }
        ~Lease() {
            if (owner_) owner_->end();
        }
    };

    void begin() {
        const int prev = inflight_.fetch_add(1, std::memory_order_acq_rel);
        last_busy_ns_.store(now_ns(), std::memory_order_release);
        seq_.fetch_add(1, std::memory_order_acq_rel);
        if (prev == 0) {
            { std::lock_guard<std::mutex> lk(mu_); }
            cv_.notify_all();
        }
    }

    void end() {
        last_busy_ns_.store(now_ns(), std::memory_order_release);
        const int prev = inflight_.fetch_sub(1, std::memory_order_acq_rel);
        seq_.fetch_add(1, std::memory_order_acq_rel);
        if (prev == 1) {
            { std::lock_guard<std::mutex> lk(mu_); }
            cv_.notify_all();
        }
    }

    int inflight() const { return inflight_.load(std::memory_order_acquire); }

    uint64_t seq() const { return seq_.load(std::memory_order_acquire); }

    bool busy() const { return inflight() > 0; }

    int64_t remaining_idle_ms(int idle_ms) const {
        if (busy()) return -1;
        if (idle_ms <= 0) return 0;
        const int64_t elapsed_ms = (now_ns() - last_busy_ns_.load(std::memory_order_acquire)) / 1000000LL;
        return elapsed_ms >= idle_ms ? 0 : (idle_ms - elapsed_ms);
    }

    bool idle_for_ms(int idle_ms) const {
        if (busy() || idle_ms <= 0) return false;
        const int64_t elapsed_ms = (now_ns() - last_busy_ns_.load(std::memory_order_acquire)) / 1000000LL;
        return elapsed_ms >= idle_ms;
    }

    void notify() {
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
    }

    template <class Pred>
    void wait_for(Pred pred, int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, std::chrono::milliseconds(std::max(timeout_ms, 1)), pred);
    }

    // Event-driven idle wait: sleeps at 0 Hz while busy() and sleeps once for the exact remaining
    // idle countdown window instead of polling at 20 Hz.
    template <class Pred>
    void wait_until_idle(Pred pred, int idle_ms) {
        std::unique_lock<std::mutex> lk(mu_);
        if (pred()) return;
        if (idle_ms <= 0) {
            cv_.wait(lk, pred);
            return;
        }
        const int64_t rem = remaining_idle_ms(idle_ms);
        if (rem < 0) {
            cv_.wait(lk, [&] { return pred() || !busy(); });
        } else if (rem > 0) {
            cv_.wait_for(lk, std::chrono::milliseconds(rem), [&] { return pred() || busy(); });
        }
    }
};

class NvmeIdlePersister {
    Q4PrefixCache& cache_;
    NvmePrefixStore& store_;
    NvmeIdlePersistOptions opt_;
    std::shared_ptr<NvmeIdleActivity> activity_;

    std::atomic<uint64_t> idle_persisted_{0};
    std::atomic<uint64_t> idle_skipped_dedup_{0};
    std::atomic<uint64_t> idle_write_bytes_{0};
    std::atomic<uint64_t> pass_count_{0};

    mutable std::mutex mu_;
    std::thread worker_;
    bool started_ = false;
    std::atomic<bool> stopping_{false};
    std::unordered_set<std::string> persisted_keys_;
    std::unordered_set<std::string> last_clean_keys_;
    std::vector<std::string> pending_keys_;
    bool pending_flush_ = false;
    uint64_t pending_bytes_before_ = ~uint64_t{0};
    uint64_t pending_spills_before_ = ~uint64_t{0};

    std::vector<std::shared_ptr<const Q4PrefixEntry>> collect_completed() const {
        auto entries = cache_.ram_entries();
        // Longest leaves first so a crash mid-idle still saved the conversation tails.
        std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            if (a->tokens.size() != b->tokens.size()) return a->tokens.size() > b->tokens.size();
            const double sa = static_cast<double>(a->tokens.size()) /
                              static_cast<double>(std::max(a->total_bytes, size_t{1}));
            const double sb = static_cast<double>(b->tokens.size()) /
                              static_cast<double>(std::max(b->total_bytes, size_t{1}));
            return sa > sb;
        });
        return entries;
    }

    bool persist_one(const std::shared_ptr<const Q4PrefixEntry>& entry, bool require_idle) {
        if (!entry) return true;
        if (require_idle && (stopping_.load(std::memory_order_acquire) || activity_->busy())) return false;
        const std::string key = store_.make_entry_key(*entry);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (persisted_keys_.count(key) || store_.has_persisted_key(key)) {
                persisted_keys_.insert(key);
                idle_skipped_dedup_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        const uint64_t bytes_before = store_.stats().tier3_bytes_written;
        const uint64_t spills_before = store_.stats().tier3_spills;
        if (!store_.spill(entry)) return true;
        pending_flush_ = true;
        pending_keys_.push_back(key);
        pending_bytes_before_ = std::min(pending_bytes_before_, bytes_before);
        pending_spills_before_ = std::min(pending_spills_before_, spills_before);
        return true;
    }

    void finish_batch() {
        if (!pending_flush_) return;
        store_.flush();
        const auto after = store_.stats();
        const uint64_t spills_after = after.tier3_spills;
        const uint64_t bytes_after = after.tier3_bytes_written;
        for (const auto& key : pending_keys_) {
            if (store_.has_persisted_key(key)) {
                std::lock_guard<std::mutex> lk(mu_);
                persisted_keys_.insert(key);
            }
        }
        if (spills_after > pending_spills_before_) {
            idle_persisted_.fetch_add(spills_after - pending_spills_before_, std::memory_order_relaxed);
            idle_write_bytes_.fetch_add(bytes_after - pending_bytes_before_, std::memory_order_relaxed);
        }
        pending_keys_.clear();
        pending_flush_ = false;
        pending_bytes_before_ = ~uint64_t{0};
        pending_spills_before_ = ~uint64_t{0};
    }

    bool persist_pass(bool require_idle, bool skip_if_unchanged = false) {
        // Idle debounce is the write-amplification guard: rapidly extending turns wait until the
        // idle window, then every completed RAM snapshot still resident is persisted by
        // prefill-seconds saved per GB. Ancestors that remain in RAM stay eligible so a later
        // chat sharing only that prefix can restore after restart.
        auto entries = collect_completed();
        if (skip_if_unchanged) {
            bool all_known = true;
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& entry : entries) {
                if (!entry || entry->tokens.empty() || entry->ranks.empty()) continue;
                if (last_clean_keys_.find(store_.make_entry_key(*entry)) == last_clean_keys_.end()) {
                    all_known = false;
                    break;
                }
            }
            if (all_known) return true;
        }
        pass_count_.fetch_add(1, std::memory_order_relaxed);
        pending_flush_ = false;
        pending_keys_.clear();
        pending_bytes_before_ = ~uint64_t{0};
        pending_spills_before_ = ~uint64_t{0};
        std::unordered_set<std::string> seen_keys;
        for (const auto& entry : entries) {
            if (stopping_.load(std::memory_order_acquire) && require_idle) {
                finish_batch();
                return false;
            }
            if (require_idle && activity_->busy()) {
                finish_batch();
                return false;
            }
            if (!entry || entry->tokens.empty() || entry->ranks.empty()) continue;
            seen_keys.insert(store_.make_entry_key(*entry));
            if (!persist_one(entry, require_idle)) {
                finish_batch();
                return false;
            }
            if (pending_keys_.size() >= 8) finish_batch();
        }
        finish_batch();
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_clean_keys_ = std::move(seen_keys);
        }
        return true;
    }

    void worker_loop() {
        bool clean_idle_done = false;
        uint64_t last_clean_seq = 0;
        const int recheck_ms = std::clamp(opt_.idle_ms, 50, 5000);
        while (!stopping_.load(std::memory_order_acquire)) {
            if (clean_idle_done && activity_->seq() == last_clean_seq) {
                activity_->wait_for([&] {
                    return stopping_.load(std::memory_order_acquire) ||
                           activity_->seq() != last_clean_seq;
                }, recheck_ms);
                if (stopping_.load(std::memory_order_acquire)) break;
                if (activity_->seq() != last_clean_seq) {
                    clean_idle_done = false;
                    continue;
                }
                if (activity_->busy()) {
                    clean_idle_done = false;
                    continue;
                }
                const uint64_t seq_before = activity_->seq();
                const bool done = persist_pass(/*require_idle=*/true, /*skip_if_unchanged=*/true);
                if (!done || activity_->busy() || activity_->seq() != seq_before) {
                    clean_idle_done = false;
                }
                continue;
            }
            clean_idle_done = false;
            activity_->wait_until_idle([&] {
                return stopping_.load(std::memory_order_acquire);
            }, opt_.idle_ms);
            if (stopping_.load(std::memory_order_acquire)) break;
            if (!activity_->idle_for_ms(opt_.idle_ms)) continue;
            const uint64_t seq_before = activity_->seq();
            const bool done = persist_pass(/*require_idle=*/true, /*skip_if_unchanged=*/false);
            if (done && !activity_->busy() && activity_->seq() == seq_before) {
                clean_idle_done = true;
                last_clean_seq = seq_before;
            }
        }
        persist_pass(/*require_idle=*/false, /*skip_if_unchanged=*/false);
    }

public:
    NvmeIdlePersister(Q4PrefixCache& cache, NvmePrefixStore& store, NvmeIdlePersistOptions opt,
                      std::shared_ptr<NvmeIdleActivity> activity = {})
        : cache_(cache), store_(store), opt_(opt),
          activity_(activity ? std::move(activity) : std::make_shared<NvmeIdleActivity>()) {}

    ~NvmeIdlePersister() { stop(); }

    NvmeIdlePersister(const NvmeIdlePersister&) = delete;
    NvmeIdlePersister& operator=(const NvmeIdlePersister&) = delete;

    std::shared_ptr<NvmeIdleActivity> activity() const { return activity_; }
    const NvmeIdlePersistOptions& options() const { return opt_; }

    NvmeIdlePersistStats stats() const {
        NvmeIdlePersistStats s;
        s.idle_persisted = idle_persisted_.load(std::memory_order_relaxed);
        s.idle_skipped_dedup = idle_skipped_dedup_.load(std::memory_order_relaxed);
        s.idle_write_bytes = idle_write_bytes_.load(std::memory_order_relaxed);
        return s;
    }

    void start() {
        if (!opt_.enabled || started_) return;
        started_ = true;
        worker_ = std::thread([this] { worker_loop(); });
        std::fprintf(stderr,
                     "[prefix-cache-nvme] idle persist ON (delay=%d ms; rollback XE_KV_NVME_IDLE_PERSIST_MS=0)\n",
                     opt_.idle_ms);
    }

    void stop() {
        stopping_.store(true, std::memory_order_release);
        activity_->notify();
        if (worker_.joinable()) worker_.join();
        started_ = false;
    }

    // Test helpers.
    uint64_t pass_count() const { return pass_count_.load(std::memory_order_relaxed); }
    void persist_now_for_test(bool require_idle) { (void)persist_pass(require_idle, false); }
};

} // namespace xe2
