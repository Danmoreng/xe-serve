// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "http_server.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <thread>

// The device owner keeps the model, scheduler and their callbacks on its stack.
// A request pins that stack until its last callback (including streaming) returns.
// The mutex protects publication and admission, never inference or device teardown.
class ModelResidency {
    enum class State { Loading, Loaded, Unloading, Sleeping, Failed };
    struct Session {
        HttpServerConfig config;
        GenerateFn generate;
    };
    std::mutex mu_;
    std::condition_variable cv_;
    State state_ = State::Sleeping;
    unsigned users_ = 0;
    Session* active_ = nullptr;
    std::thread owner_;
    std::function<int(ModelResidency*)> run_;
    bool finished_ = false;
    bool released_ = true; // worker writes, controller reads only after join
    uint64_t exhausted_ = 0, refused_ = 0;
    xe2::Qwen4ImageCache::Stats images_{};

    void retire_counters() {
        const auto& c = active_->config;
        if (c.kv_pool_exhausted) exhausted_ += c.kv_pool_exhausted();
        if (c.prefix_cache_refusals) refused_ += c.prefix_cache_refusals().count;
        if (c.vision_image_cache_stats) {
            const auto stats = c.vision_image_cache_stats();
            images_.hits += stats.hits;
            images_.misses += stats.misses;
            images_.evictions += stats.evictions;
        }
    }

public:
    const std::string key;
    const std::shared_ptr<xe2::QueueWaitStats> queue = std::make_shared<xe2::QueueWaitStats>();

    static void validate(const std::string& secret, const std::string& host, bool supported) {
        if (secret.size() < 32 || secret.size() > 256 ||
            !std::all_of(secret.begin(), secret.end(), [](unsigned char ch) { return ch > 32 && ch < 127; }))
            throw std::invalid_argument("XE_SERVE_RESIDENCY_KEY requires 32-256 printable non-space ASCII bytes");
        if (host != "127.0.0.1" || !supported)
            throw std::invalid_argument("Model residency requires Qwen4 serve on 127.0.0.1, one device and --max-concurrent > 1");
    }

    ModelResidency(std::string secret, std::function<int(ModelResidency*)> fn)
        : run_(std::move(fn)), key(std::move(secret)) {}
    ~ModelResidency() { if (owner_.joinable()) change(false); }

    class Lease {
        ModelResidency* owner_;
        Session* session_ = nullptr;
    public:
        explicit Lease(ModelResidency* owner) : owner_(owner) {
            if (!owner_) return;
            std::lock_guard lock(owner_->mu_);
            if (owner_->state_ == State::Loaded) {
                ++owner_->users_;
                session_ = owner_->active_;
            }
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() {
            if (!session_) return;
            std::lock_guard lock(owner_->mu_);
            --owner_->users_;
        }
        explicit operator bool() const { return session_ != nullptr; }
        const HttpServerConfig& config() const { return session_->config; }
        const GenerateFn& generate() const { return session_->generate; }
    };

    const char* status() {
        std::lock_guard lock(mu_);
        switch (state_) {
        case State::Loaded: return "loaded";
        case State::Loading: return "loading";
        case State::Sleeping: return "sleeping";
        case State::Unloading: return "unloading";
        case State::Failed: return "failed";
        }
        return "failed";
    }

    // Set before constructing L0Runtime, so a partially constructed runtime
    // cannot be mistaken for a clean rollback. Only the owner calls this.
    bool* track_release() { released_ = false; return &released_; }

    int publish(HttpServerConfig config, GenerateFn generate) {
        Session session{std::move(config), std::move(generate)};
        std::unique_lock lock(mu_);
        active_ = &session;
        cv_.notify_all();
        cv_.wait(lock, [&]{ return state_ == State::Unloading; });
        return 0;
    }

    // Only one caller can enter a transition; status probes remain available.
    int change(bool load) {
        std::unique_lock lock(mu_);
        if (state_ == State::Failed) return 503;
        if (state_ == State::Loading || state_ == State::Unloading) return 409;
        if (load == (state_ == State::Loaded)) return 200;
        if (users_) return 409;
        if (load) {
            finished_ = false;
            state_ = State::Loading;
            try {
                owner_ = std::thread([this] {
                    try { run_(this); }
                    catch (const std::exception& e) { std::fprintf(stderr, "[residency] %s\n", e.what()); }
                    catch (...) { std::fprintf(stderr, "[residency] backend failed\n"); }
                    std::lock_guard done(mu_);
                    finished_ = true;
                    cv_.notify_all();
                });
            } catch (...) {
                state_ = State::Sleeping;
                return 503;
            }
            cv_.wait(lock, [&]{ return active_ || finished_; });
            if (active_) {
                state_ = State::Loaded;
                return 200;
            }
        } else {
            retire_counters();
            active_ = nullptr;
            state_ = State::Unloading;
            cv_.notify_all();
        }
        lock.unlock();
        owner_.join();
        queue->set_gauges(0, 0);
        lock.lock();
        state_ = released_ ? State::Sleeping : State::Failed;
        return !load && released_ ? 200 : 503;
    }

    // Never retain hooks into a previous model in the long-lived listener.
    HttpServerConfig listener() {
        std::lock_guard lock(mu_);
        auto cfg = active_->config;
        cfg.vram_bytes = {};
        cfg.realtime = {};
        cfg.realtime_capabilities.clear();
        cfg.kv_pool_vram_bytes = {};
        cfg.kv_pool_capacity_tokens = {};
        cfg.kv_pool_free_tokens = {};
        cfg.kv_pool_explain = {};
        cfg.vision_probe = {};
        cfg.queue_wait = queue;
        cfg.prefix_cache_bytes = [this] {
            Lease lease(this);
            return lease && lease.config().prefix_cache_bytes ? lease.config().prefix_cache_bytes() : 0;
        };
        cfg.kv_pool_exhausted = [this] {
            std::lock_guard guard(mu_);
            return exhausted_ + (active_ && active_->config.kv_pool_exhausted ? active_->config.kv_pool_exhausted() : 0);
        };
        cfg.prefix_cache_refusals = [this] {
            std::lock_guard guard(mu_);
            xe2::Q4CaptureRefusalStats stats{};
            if (active_ && active_->config.prefix_cache_refusals) stats = active_->config.prefix_cache_refusals();
            stats.count += refused_;
            return stats;
        };
        // Idle-persist hooks live on the owner stack. Never keep the first load's copies.
        cfg.prefix_idle_request_begin = {};
        cfg.prefix_idle_request_end = {};
        cfg.prefix_cache_idle_persist = [this] {
            Lease lease(this);
            if (lease && lease.config().prefix_cache_idle_persist)
                return lease.config().prefix_cache_idle_persist();
            return HttpServerConfig::PrefixIdlePersistStats{};
        };
        if (cfg.vision_image_cache_stats) cfg.vision_image_cache_stats = [this] {
            std::lock_guard guard(mu_);
            xe2::Qwen4ImageCache::Stats stats{};
            if (active_ && active_->config.vision_image_cache_stats) stats = active_->config.vision_image_cache_stats();
            stats.hits += images_.hits;
            stats.misses += images_.misses;
            stats.evictions += images_.evictions;
            return stats;
        };
        return cfg;
    }
};
