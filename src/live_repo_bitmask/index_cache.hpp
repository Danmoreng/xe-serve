// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "sam_index.hpp"
#include "secure_repo.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2::m5 {

// ============================================================================
// Thread-Safe 256 MiB LRU `LiveFileSamIndex` Cache + Async Background Builder
// ============================================================================

struct RepoIndexKey {
    std::string canonical_path;
    RepoFileMetadata meta;
    XeLineWindow window;
    bool operator==(const RepoIndexKey&) const = default;
};

inline std::string repo_index_scope_key(const std::string& canonical_path, XeLineWindow window) {
    return canonical_path + "\x1fL" + std::to_string(window.start_line) + ":" + std::to_string(window.end_line);
}

enum class RepoIndexEntryState : uint8_t {
    Building = 0,
    Ready = 1,
};

struct RepoIndexCacheStats {
    size_t entries = 0;
    size_t bytes = 0;
    size_t budget_bytes = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t invalidations = 0;
    uint64_t async_completed = 0;
    uint64_t async_failed = 0;
};

class RepoIndexCache {
public:
    RepoIndexCache(RepoGroundingRoot grounding,
                   std::shared_ptr<const TargetVocabIndex> vocab,
                   LiveFileSamConfig cfg = {},
                   size_t budget_bytes = 256ull * 1024ull * 1024ull,
                   uint64_t max_file_bytes = 4ull * 1024ull * 1024ull,
                   unsigned worker_count = 2)
        : gate_(std::move(grounding)),
          vocab_(std::move(vocab)),
          cfg_(cfg),
          budget_bytes_(budget_bytes),
          max_file_bytes_(max_file_bytes) {
        const unsigned n = std::max(1u, worker_count);
        workers_.reserve(n);
        for (unsigned i = 0; i < n; ++i) workers_.emplace_back([this] { worker_loop(); });
    }

    RepoIndexCache(const RepoIndexCache&) = delete;
    RepoIndexCache& operator=(const RepoIndexCache&) = delete;

    ~RepoIndexCache() {
        {
            std::lock_guard<std::shared_mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }

    const RepoGroundingRoot& grounding() const noexcept { return gate_; }

    static RepoIndexKey make_key(const SecurePathResolution& res, XeLineWindow window = {}) {
        return {res.canonical_path, res.meta, window};
    }
    static RepoIndexKey make_key(const SecureFileRead& read, XeLineWindow window = {}) {
        return {read.canonical_path, read.meta, window};
    }

    // Fast exact LRU hit path. The first lookup is a shared-lock read; the LRU
    // promotion is then revalidated under a short unique lock. All hot objects are
    // immutable shared_ptrs, so readers never wait for a SAM build or file I/O.
    std::shared_ptr<const LiveFileSamIndex> lookup_hit_fast(const RepoIndexKey& key) {
        std::shared_ptr<const LiveFileSamIndex> found;
        const std::string scope = repo_index_scope_key(key.canonical_path, key.window);
        {
            std::shared_lock<std::shared_mutex> lk(mu_);
            auto it = entries_.find(scope);
            if (it == entries_.end() || it->second->state != RepoIndexEntryState::Ready ||
                !(it->second->key == key)) {
                ++misses_;
                return nullptr;
            }
            found = it->second->index;
        }
        {
            std::unique_lock<std::shared_mutex> lk(mu_);
            auto it = entries_.find(scope);
            if (it != entries_.end() && it->second->state == RepoIndexEntryState::Ready &&
                it->second->key == key) {
                touch_locked(scope, it->second);
            }
        }
        ++hits_;
        return found;
    }

    std::shared_ptr<const LiveFileSamIndex> get_or_build(std::string_view user_path,
                                                         XeLineWindow window = {}) {
        auto read = gate_.read_file(user_path, max_file_bytes_);
        if (!read.ok) {
            throw std::runtime_error("secure repo read failed: " + std::string(repo_reject_reason_name(read.reason)) +
                                     " (" + read.detail + ")");
        }
        const RepoIndexKey key = make_key(read, window);
        if (auto hit = lookup_hit_fast(key)) return hit;
        auto idx = build_scoped_live_file_sam(read.canonical_path, std::move(read.bytes), window, vocab_, cfg_);
        std::unique_lock<std::shared_mutex> lk(mu_);
        const std::string scope = repo_index_scope_key(key.canonical_path, key.window);
        auto existing = entries_.find(scope);
        if (existing != entries_.end() && existing->second->state == RepoIndexEntryState::Ready &&
            existing->second->key == key) {
            touch_locked(scope, existing->second);
            return existing->second->index;
        }
        erase_scope_locked(scope);
        auto entry = std::make_shared<Entry>();
        entry->key = key;
        entry->index = idx;
        entry->memory_bytes = idx->stats.total_memory_bytes;
        entry->state = RepoIndexEntryState::Ready;
        insert_entry_locked(scope, entry);
        evict_locked();
        return idx;
    }

    // SpecToolExec-style warming hook: call immediately when the `Path` JSON string closes.
    // Resolution/stat happens synchronously (fail-closed); file reading and the heavy SAM
    // construction run on the background worker pool.
    RepoIndexKey prefetch_async(std::string_view user_path, XeLineWindow window = {}) {
        auto res = gate_.resolve_file(user_path);
        if (!res.ok) {
            throw std::runtime_error("secure repo resolve failed: " + std::string(repo_reject_reason_name(res.reason)) +
                                     " (" + res.detail + ")");
        }
        if (res.meta.size > max_file_bytes_) {
            throw std::runtime_error("secure repo resolve failed: file_too_large");
        }
        const RepoIndexKey key = make_key(res, window);
        const std::string scope = repo_index_scope_key(key.canonical_path, key.window);
        bool notify = false;
        {
            std::unique_lock<std::shared_mutex> lk(mu_);
            auto it = entries_.find(scope);
            if (it != entries_.end() && it->second->key == key) {
                if (it->second->state == RepoIndexEntryState::Ready) touch_locked(scope, it->second);
                return key; // Ready or already building: deduplicated.
            }
            erase_scope_locked(scope);
            auto entry = std::make_shared<Entry>();
            entry->key = key;
            entry->state = RepoIndexEntryState::Building;
            entry->reserved_bytes = estimate_reserved_bytes(res.meta.size);
            entry->build_token = ++next_build_token_;
            insert_entry_locked(scope, entry);
            evict_locked();
            jobs_.push_back({key, scope, entry->build_token, entry->reserved_bytes});
            notify = true;
        }
        if (notify) cv_.notify_one();
        return key;
    }

    std::shared_ptr<const LiveFileSamIndex> wait_ready(const RepoIndexKey& key,
                                                       std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        const std::string scope = repo_index_scope_key(key.canonical_path, key.window);
        std::unique_lock<std::shared_mutex> lk(mu_);
        auto done_or_ready = [&]() -> bool {
            auto it = entries_.find(scope);
            return it == entries_.end() || !(it->second->key == key) ||
                   it->second->state == RepoIndexEntryState::Ready;
        };
        (void)cv_done_.wait_until(lk, deadline, done_or_ready);
        auto it = entries_.find(scope);
        if (it == entries_.end() || !(it->second->key == key) ||
            it->second->state != RepoIndexEntryState::Ready) {
            return nullptr;
        }
        touch_locked(scope, it->second);
        return it->second->index;
    }

    void invalidate(const RepoIndexKey& key) {
        {
            std::unique_lock<std::shared_mutex> lk(mu_);
            erase_scope_locked(repo_index_scope_key(key.canonical_path, key.window));
            ++invalidations_;
        }
        cv_done_.notify_all();
    }

    RepoIndexCacheStats stats() const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        RepoIndexCacheStats s;
        s.entries = entries_.size();
        s.bytes = bytes_;
        s.budget_bytes = budget_bytes_;
        s.hits = hits_.load(std::memory_order_relaxed);
        s.misses = misses_.load(std::memory_order_relaxed);
        s.evictions = evictions_.load(std::memory_order_relaxed);
        s.invalidations = invalidations_.load(std::memory_order_relaxed);
        s.async_completed = async_completed_.load(std::memory_order_relaxed);
        s.async_failed = async_failed_.load(std::memory_order_relaxed);
        return s;
    }

private:
    struct Entry {
        RepoIndexKey key;
        std::shared_ptr<const LiveFileSamIndex> index;
        size_t memory_bytes = 0;
        size_t reserved_bytes = 0;
        RepoIndexEntryState state = RepoIndexEntryState::Building;
        uint64_t build_token = 0;
        bool in_lru = false;
        std::list<std::string>::iterator lru_it;
    };

    struct BuildJob {
        RepoIndexKey key;
        std::string scope;
        uint64_t build_token = 0;
        size_t reserved_bytes = 0;
    };

    static size_t accounted_bytes(const Entry& e) noexcept {
        return e.state == RepoIndexEntryState::Ready ? e.memory_bytes : e.reserved_bytes;
    }

    size_t estimate_reserved_bytes(uint64_t file_bytes) const noexcept {
        // Conservative in-progress reservation, capped at the configured budget.
        // Ready entries are re-accounted exactly and the exact LRU eviction pass runs again.
        const uint64_t scaled = file_bytes * 80ull + 1024ull * 1024ull;
        return static_cast<size_t>(std::min<uint64_t>(budget_bytes_, std::max<uint64_t>(1024ull * 1024ull, scaled)));
    }

    void touch_locked(const std::string& scope, const std::shared_ptr<Entry>& entry) {
        (void)scope;
        if (!entry->in_lru) return;
        lru_.splice(lru_.begin(), lru_, entry->lru_it);
    }

    void insert_entry_locked(const std::string& scope, const std::shared_ptr<Entry>& entry) {
        entries_[scope] = entry;
        lru_.push_front(scope);
        entry->lru_it = lru_.begin();
        entry->in_lru = true;
        bytes_ += accounted_bytes(*entry);
    }

    void erase_scope_locked(const std::string& scope) {
        auto it = entries_.find(scope);
        if (it == entries_.end()) return;
        const auto& entry = it->second;
        bytes_ -= accounted_bytes(*entry);
        if (entry->in_lru) lru_.erase(entry->lru_it);
        entries_.erase(it);
    }

    void evict_locked() {
        while (bytes_ > budget_bytes_) {
            std::string victim;
            for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
                auto it = entries_.find(*rit);
                if (it != entries_.end() && it->second->state == RepoIndexEntryState::Ready) {
                    victim = *rit;
                    break;
                }
            }
            if (victim.empty()) break;
            erase_scope_locked(victim);
            ++evictions_;
        }
    }

    void complete_job(const BuildJob& job,
                      const std::shared_ptr<const LiveFileSamIndex>& idx,
                      bool success) {
        {
            std::unique_lock<std::shared_mutex> lk(mu_);
            auto it = entries_.find(job.scope);
            if (it != entries_.end() && it->second->build_token == job.build_token &&
                it->second->state == RepoIndexEntryState::Building) {
                if (success && idx) {
                    const auto entry = it->second;
                    bytes_ -= entry->reserved_bytes;
                    entry->reserved_bytes = 0;
                    entry->memory_bytes = idx->stats.total_memory_bytes;
                    entry->index = idx;
                    entry->state = RepoIndexEntryState::Ready;
                    bytes_ += entry->memory_bytes;
                    touch_locked(job.scope, entry);
                    ++async_completed_;
                    evict_locked();
                } else {
                    erase_scope_locked(job.scope);
                    ++async_failed_;
                }
            }
        }
        cv_done_.notify_all();
    }

    void worker_loop() {
        for (;;) {
            BuildJob job;
            {
                std::unique_lock<std::shared_mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
                if (stop_ && jobs_.empty()) return;
                job = jobs_.front();
                jobs_.pop_front();
            }

            bool success = false;
            std::shared_ptr<const LiveFileSamIndex> idx;
            auto read = gate_.read_file(job.key.canonical_path, max_file_bytes_);
            if (read.ok && read.meta == job.key.meta && read.canonical_path == job.key.canonical_path) {
                try {
                    idx = build_scoped_live_file_sam(read.canonical_path, std::move(read.bytes),
                                                     job.key.window, vocab_, cfg_);
                    success = true;
                } catch (...) {
                    success = false;
                    idx.reset();
                }
            }
            complete_job(job, idx, success);
        }
    }

    RepoGroundingRoot gate_;
    std::shared_ptr<const TargetVocabIndex> vocab_;
    LiveFileSamConfig cfg_;
    size_t budget_bytes_;
    uint64_t max_file_bytes_;

    mutable std::shared_mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<Entry>> entries_;
    std::list<std::string> lru_;
    size_t bytes_ = 0;

    std::condition_variable_any cv_;
    std::deque<BuildJob> jobs_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
    std::condition_variable_any cv_done_;
    uint64_t next_build_token_ = 0;

    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<uint64_t> invalidations_{0};
    std::atomic<uint64_t> async_completed_{0};
    std::atomic<uint64_t> async_failed_{0};
};



} // namespace xe2::m5
