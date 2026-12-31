// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// FIFO dense multi-slot scheduler shared by the Llama/Qwen dense, Qwen3.5/3.8 hybrid, Inkling-2 and NemotronH engines.
// A single worker thread owns all engine access. HTTP worker threads only queue requests and
// drain per-job token queues, so request callbacks never run under scheduler or engine locks.
//
// Engine contract: num_slots_, max_seq_, cfg_.vocab_size, use_graph_replay_, prefill_slot(), decode_slots(n, slot_ids,
// tok_ids, positions, out, logits) and read_topk_logits(n, K, ...) for the rows of the last decode step. Optional:
// read_top64_and_mass_rows(n, temperatures, out) with read_last_logits_row(row, dst) let a row without top_k draw its
// top-p nucleus from the GPU top-64 + softmax mass (Sampler::sample_nucleus_from_topk, the serial engines' path),
// so its logits never cross to the host unless that draw asks for the full row.
#include "dense_scheduler_prefix_glue.hpp"
#include "env_flag.hpp"
#include "http_server.hpp"
#include "http_worker_pool.hpp"
#include "llama_model.hpp"
#include "xe_core/step_graph_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace xe2 {

template <class Engine>
class DenseBatchScheduler {
    using Clock = std::chrono::steady_clock;
    static constexpr bool ring = requires(Engine& e) { e.reset_slot(0); };

    struct Token {
        int id = 0;
        std::optional<TokenLogprobInfo> report;
        bool deliver = true;
    };

    struct Job {
        GenerateRequest req;
        Sampler sampler;
        GenerateStats stats;
        int slot = -1;
        int pos = 0;          // prefill cursor until admission completes, then current decode position
        int token = 0;        // latest generated token fed to decode_slots
        int prefill_pos = 0;
        uint64_t id = 0;
        Clock::time_point enqueued, start, first;
        QueueWaitReason wait_reason = QueueWaitReason::NotBlocked;
        std::atomic<bool> probe_due{false};
        std::atomic<unsigned> in_flight{0};
        bool admitted = false;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<Token> tokens;
        PromptProgressSlot progress;
        std::atomic<bool> cancelled{false};
        bool done = false;
        std::exception_ptr error;

        void publish_progress(int processed, int64_t elapsed_ms) {
            if (!req.on_prompt_progress) return;
            bool notify = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                notify = progress.publish_locked({stats.prompt_tokens, stats.cached_tokens, processed, elapsed_ms});
            }
            if (notify) cv.notify_one();
        }

        explicit Job(const GenerateRequest& r) : req(r), sampler(r.sampling, r.prompt_ids) {
            stats.prompt_tokens = (int)r.prompt_ids.size();
        }
    };

    Engine& engine_;
    int chunk_ = 0;
    int vocab_ = 0;
    int interval_ = 1;
    std::set<int> eos_;
    const bool prefix_cache_enabled_ = false;
    const bool log_requests_ = false;
    const std::function<void(const std::string&)> log_sink_;
    std::shared_ptr<QueueWaitStats> queue_stats_ = std::make_shared<QueueWaitStats>();
    core::StepGraphCache<uint32_t> graphs_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> pending_;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> worker_sleeping_{false};
    std::atomic<size_t> cancel_marks_{0};
    std::thread worker_;

    std::vector<std::shared_ptr<Job>> active_;
    std::vector<int> prefill_pos_buf_;
    std::vector<int> prefill_out_buf_;
    std::vector<int> dec_slots_, dec_toks_, dec_pos_, dec_out_;
    std::vector<std::shared_ptr<Job>> decode_jobs_;
    std::vector<std::pair<std::shared_ptr<Job>, std::exception_ptr>> decode_finish_;
    std::vector<float> full_logits_;
    std::vector<float> topk_vals_;
    std::vector<int> topk_idxs_;
    std::vector<char> nucleus_rows_;  // per decode row: sample from the GPU top-64 + mass (has_top64_ engines)
    std::vector<float> top64_temps_;  // per decode row: its temperature for the softmax mass
    std::vector<GpuTop64Mass> top64_mass_;
    std::vector<float> nucleus_row_;  // one full logit row, only when a nucleus draw falls back to it
    size_t prefill_cursor_ = 0;
    uint64_t decode_ticks_ = 0;
    struct Prefix { std::vector<int32_t> tokens; uint64_t last_use = 0; };
    std::vector<Prefix> prefixes_;
    DensePrefixTier2* tier2_ = nullptr;   // optional host-snapshot store (not owned)
    // Skip Tier-2 snapshots of tiny contexts: re-prefilling them is cheaper than snapshot + restore.
    static constexpr int kTier2MinTokens = 2048;
    size_t free_slots_ = 0;
    uint64_t tick_ = 0;
    uint64_t next_id_ = 0;
    // Multi-slot decode batches tolerate brief HTTP consumer jitter without dropping a slot
    // from the batched decode step (which otherwise shatters recorded step graphs). Solo C=1
    // decode keeps the tight in_flight < 2 cap so disconnected single streams stop promptly.
    // Rollback: XE_DISABLE_DENSE_BATCH_INFLIGHT=1 restores in_flight < 2 for all batches.
    static constexpr unsigned kMultiSlotDecodeInFlightCap = 64u;
    const bool legacy_decode_inflight_cap_ = xe2::env_flag_on("XE_DISABLE_DENSE_BATCH_INFLIGHT");

    // The engine samples top-k-free nucleus rows from the GPU top-64 + softmax mass of the last decode step.
    static constexpr bool has_top64_ =
        requires(Engine& e, const float* t, GpuTop64Mass* g) { e.read_top64_and_mass_rows(0, t, g); } &&
        requires(Engine& e, float* d) { e.read_last_logits_row(0, d); };


    static int engine_slots(Engine& e) {
        if constexpr (requires { e.num_slots_; }) return e.num_slots_;
        return 1;
    }
    static int engine_vocab(Engine& e) {
        if constexpr (requires { e.cfg_.unpadded_vocab_size; }) return e.cfg_.unpadded_vocab_size;
        else return e.cfg_.vocab_size;
    }

    static double ms_since(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    void enqueue_token(const std::shared_ptr<Job>& j, int id, const TokenLogprobInfo* report, bool deliver) {
        {
            std::lock_guard<std::mutex> lk(j->mu);
            Token t{id, report ? std::optional<TokenLogprobInfo>(*report) : std::nullopt, deliver};
            j->tokens.push_back(std::move(t));
            j->in_flight.fetch_add(1u, std::memory_order_release);
        }
        j->cv.notify_one();
    }

    void mark_done_locked_job(const std::shared_ptr<Job>& j, std::exception_ptr error = {}) {
        { std::lock_guard<std::mutex> lk(j->mu); if (error) j->error = std::move(error); j->done = true; }
        j->cv.notify_all();
    }

    void release_slot_locked(std::shared_ptr<Job> j, bool erase_history = false) {
        const int slot = j->slot;
        if (slot >= 0 && (size_t)slot < active_.size() && active_[(size_t)slot] == j) {
            active_[(size_t)slot].reset();
            if (prefix_cache_enabled_) {
                prefixes_[(size_t)slot].last_use = ++tick_;
                if (erase_history || j->cancelled.load(std::memory_order_relaxed)) prefixes_[(size_t)slot].tokens.clear();
            }
            ++free_slots_;
            queue_stats_->set_free_slots(free_slots_);
        }
        j->slot = -1;
    }

    // Worker-thread completion. No callback runs here.
    void finish_job(std::shared_ptr<Job> j, std::exception_ptr error = {}) {
        if (!j || j->slot < 0 || (size_t)j->slot >= active_.size() || active_[(size_t)j->slot] != j) return;
        if (!error && !j->cancelled.load(std::memory_order_relaxed)) {
            try {
                dense_scheduler_t2_capture(engine_, prefix_cache_enabled_, prefixes_[(size_t)j->slot].tokens, j->slot);
                // Tier-2: snapshot long conversations as they finish so the next turn can skip re-prefill
                // even after the slot is handed to a different conversation (worker thread owns the engine).
                if (tier2_ != nullptr && prefix_cache_enabled_ &&
                    j->pos >= kTier2MinTokens && j->pos <= engine_.max_seq_) {
                    double capture_ms = 0.0;
                    const int64_t stored = tier2_->capture(j->slot, j->pos, prefixes_[(size_t)j->slot].tokens, &capture_ms);
                    if (stored > 0) j->stats.tier2_capture_ms = capture_ms;
                }
            } catch (const std::exception& e) {
                // The worker thread must never finish a job twice or die because a caller-provided
                // logger threw; report on stderr, which cannot throw back into the scheduler.
                std::fprintf(stderr, "[dense-sched] tier2 capture failed: %s\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "[dense-sched] tier2 capture failed\n");
            }
        }
        release_slot_locked(j, error != nullptr);
        const Clock::time_point now = Clock::now();
        if (j->stats.completion_tokens > 0) {
            j->stats.decode_ms = ms_since(j->first, now);
        }
        mark_done_locked_job(j, std::move(error));
        cv_.notify_all();
    }

    void discard_cancelled_active() {
        for (auto& j : active_) {
            if (j && j->cancelled.load(std::memory_order_relaxed)) finish_job(j);
        }
    }

    std::pair<int, size_t> choose_slot(const std::vector<int32_t>& prompt) const {
        int best = -1;
        size_t longest = 0;
        for (size_t s = 0; s < active_.size(); ++s) {
            if (active_[s]) continue;
            if (!prefix_cache_enabled_) return {static_cast<int>(s), 0};
            const auto& p = prefixes_[s];
            const size_t limit = std::min(p.tokens.size(), prompt.size() - 1);
            const size_t n =
                std::mismatch(prompt.begin(), prompt.begin() + limit, p.tokens.begin()).first - prompt.begin();
            const bool tie = best >= 0 && n == longest;
            const bool better_positive = tie && n != 0 && p.last_use > prefixes_[best].last_use;
            const bool older_zero = tie && n == 0 && p.last_use < prefixes_[best].last_use;
            if (best < 0 || n > longest || better_positive || older_zero) {
                best = static_cast<int>(s);
                longest = n;
            }
        }
        return {best, longest};
    }

    void admit_pending(std::unique_lock<std::mutex>& lk) {
        while (!pending_.empty()) {
            if (free_slots_ == 0) {
                for (auto& j : pending_) j->wait_reason = QueueWaitReason::NoSlot;
                queue_stats_->note_blocked_iteration(QueueWaitReason::NoSlot);
                break;
            }
            auto j = pending_.front();
            pending_.pop_front();
            --free_slots_;
            queue_stats_->set_gauges(pending_.size(), free_slots_);
            j->admitted = true;
            j->start = Clock::now();
            queue_stats_->record_admitted(j->wait_reason, ms_since(j->enqueued, j->start) / 1000.0);
            lk.unlock();
            // active_ and prefixes_ are worker-owned: scan prefixes outside mu_.
            const auto [slot, matched_init] = choose_slot(j->req.prompt_ids);
            size_t matched = matched_init;
            j->slot = slot;
            active_[(size_t)slot] = j;
            queue_stats_->start_begin();
            const auto setup_begin = Clock::now();
            std::exception_ptr admission_error;
            bool had_history = false;
            size_t effective_match = matched;
            bool t2_restored = false;
            try {
                // Ring-slot engines (Inkling-2's conv rings are not truncateable): reuse a slot
                // only when the prompt strictly extends the slot's complete history. A partial
                // match still has later-token state in its rings, so it must be wiped before reuse.
                bool ring_live_hit = false;
                if constexpr (ring) {
                    if (prefix_cache_enabled_) ring_live_hit = matched != 0 && matched == prefixes_[(size_t)slot].tokens.size();
                    if (!ring_live_hit) { engine_.reset_slot(slot); matched = 0; }
                }
                effective_match = matched;
                if (prefix_cache_enabled_) {
                    const auto t2 = dense_scheduler_t2_restore(engine_, true, j->req.prompt_ids, effective_match, slot);
                    effective_match = t2.first;
                    t2_restored = t2.second;
                    auto& hist = prefixes_[(size_t)slot].tokens;
                    had_history = !hist.empty();
                    if (t2_restored) {
                        hist.assign(j->req.prompt_ids.begin(), j->req.prompt_ids.begin() + (ptrdiff_t)effective_match);
                    } else {
                        hist.resize(effective_match);
                    }
                    hist.reserve(std::min((size_t)engine_.max_seq_, j->req.prompt_ids.size() + (size_t)j->req.max_tokens));
                    if (effective_match == 0 && tier2_ != nullptr) {
                        // Tier-2: bring an earlier conversation's snapshot back into this fresh slot.
                        double restore_ms = 0.0;
                        const int restored = tier2_->restore(slot, j->req.prompt_ids, &restore_ms);
                        if (restored > 0) {
                            effective_match = (size_t)restored;
                            t2_restored = true;
                            hist.assign(j->req.prompt_ids.begin(), j->req.prompt_ids.begin() + restored);
                            j->stats.tier2_restore_ms = restore_ms;
                        }
                    }
                }
            } catch (...) {
                admission_error = std::current_exception();
            }
            queue_stats_->start_end(ms_since(setup_begin, Clock::now()) / 1000.0);
            j->prefill_pos = j->stats.cached_tokens = (int)effective_match;
            report_cache_read_tokens(j->req, (int)effective_match);
            j->publish_progress(j->prefill_pos, 0);
            if (prefix_cache_enabled_) {
                j->stats.prefix_result = effective_match
                    ? (t2_restored ? PrefixCacheResult::Snapshot : PrefixCacheResult::Live)
                    : PrefixCacheResult::Miss;
                if (!effective_match) {
                    j->stats.cache_miss_pos = 0;
                    j->stats.cache_miss_reason = had_history ? "token_mismatch" : "empty";
                } else if (t2_restored) {
                    j->stats.cache_miss_pos = -1;
                    j->stats.cache_miss_reason.clear();
                }
            } else {
                j->stats.prefix_result = PrefixCacheResult::Disabled;
            }
            if (!admission_error && !j->cancelled.load(std::memory_order_acquire) && j->req.on_start) {
                try {
                    j->req.on_start();
                } catch (...) {
                    admission_error = std::current_exception();
                }
            }
            lk.lock();
            if (admission_error) finish_job(j, std::move(admission_error));
        }
    }

    int select_token(const std::shared_ptr<Job>& j, float* row, int engine_token) {
        bool forced = false;
        const int pick = j->req.thinking_budget.step([&] {
            const bool cpu = j->req.sampling.needs_cpu_selection() || j->req.structured != nullptr;
            if (!cpu) return engine_token;
            if (!row) throw std::logic_error("dense scheduler missing logits row for sampled/structured request");
            return sample_structured_target(j->sampler, row, vocab_, j->req.sampling, j->req.structured.get(), eos_);
        }, forced);
        if (forced && j->req.structured) j->req.structured->accept(pick);
        return pick;
    }

    void account_generated(const std::shared_ptr<Job>& j, int pick, bool first_token) {
        ++j->stats.completion_tokens;
        if (first_token) {
            j->first = Clock::now();
            j->stats.prefill_ms = ms_since(j->start, j->first);
        }
        if (j->req.stop_on_eos && eos_.count(pick)) {
            enqueue_token(j, pick, j->sampler.logprobs(j->req.sampling), false);
            return;
        }
        enqueue_token(j, pick, j->sampler.logprobs(j->req.sampling), true);
    }

    bool generation_finished(const std::shared_ptr<Job>& j, int pick) {
        if (j->req.stop_on_eos && eos_.count(pick)) {
            j->stats.finish_reason = "stop";
            return true;
        }
        if (j->stats.completion_tokens >= j->req.max_tokens || j->pos >= engine_.max_seq_) {
            j->stats.finish_reason = "length";
            return true;
        }
        return false;
    }

    unsigned decode_in_flight_cap() const {
        if (legacy_decode_inflight_cap_) return 2u;
        size_t n = 0;
        for (const auto& j : active_) {
            if (j && j->prefill_pos >= (int)j->req.prompt_ids.size() &&
                !j->cancelled.load(std::memory_order_acquire) &&
                j->stats.completion_tokens < j->req.max_tokens && j->pos < engine_.max_seq_ && ++n >= 2)
                return kMultiSlotDecodeInFlightCap;
        }
        return 2u;
    }

    bool prefill_runnable(const Job& j, std::memory_order mo = std::memory_order_acquire) const {
        return !j.probe_due.load(mo) &&
               j.in_flight.load(mo) < 2u && !j.cancelled.load(mo);
    }

    bool decode_runnable(const Job& j, unsigned cap, std::memory_order mo = std::memory_order_acquire) const {
        // Active decoders must not be evicted by prefill `probe_due`; cancellation is checked directly.
        return j.in_flight.load(mo) < cap && !j.cancelled.load(mo);
    }

    bool prefill_one() {
        std::shared_ptr<Job> chosen;
        size_t scans = 0;
        const size_t nslots = active_.size();
        for (; scans < nslots; ++scans) {
            const size_t idx = (prefill_cursor_ + scans) % nslots;
            auto& j = active_[idx];
            if (j && j->prefill_pos < (int)j->req.prompt_ids.size() && prefill_runnable(*j)) {
                chosen = j;
                prefill_cursor_ = (idx + 1) % nslots;
                break;
            }
        }
        if (!chosen) return false;

        auto j = chosen;
        try {
            const int total = (int)j->req.prompt_ids.size();
            const int begin = j->prefill_pos;
            const int m = std::min(chunk_, total - begin);
            const bool last = begin + m == total;
            if ((int)prefill_pos_buf_.size() < m) prefill_pos_buf_.resize((size_t)m);
            if ((int)prefill_out_buf_.size() < m) prefill_out_buf_.resize((size_t)m);
            for (int k = 0; k < m; ++k) prefill_pos_buf_[(size_t)k] = begin + k;

            const bool need_logits = last && (j->req.sampling.needs_cpu_selection() || j->req.structured != nullptr);
            if (need_logits && full_logits_.size() < (size_t)vocab_) full_logits_.resize((size_t)vocab_);
            float* row = need_logits ? full_logits_.data() : nullptr;
            engine_.prefill_slot(j->slot, j->req.prompt_ids.data() + begin, prefill_pos_buf_.data(), m,
                                 last ? prefill_out_buf_.data() : nullptr, ring ? false : last, row);
            if (prefix_cache_enabled_) {
                auto& hist = prefixes_[(size_t)j->slot].tokens;
                hist.insert(hist.end(), j->req.prompt_ids.begin() + begin, j->req.prompt_ids.begin() + begin + m);
            }
            j->prefill_pos = begin + m;
            j->stats.prefill_tokens += m;
            j->publish_progress(j->prefill_pos, (int64_t)std::llround(ms_since(j->start, Clock::now())));
            if (j->cancelled.load(std::memory_order_relaxed) || xe2::serve_stop_requested()) {
                finish_job(j);
                return true;
            }
            if (!last) {
                if (j->req.abort_probe) {
                    {
                        std::lock_guard<std::mutex> lk(j->mu);
                        j->probe_due.store(true, std::memory_order_release);
                    }
                    j->cv.notify_one();
                }
                return true;
            }

            j->probe_due.store(false, std::memory_order_release);
            int engine_token;
            if constexpr (ring) engine_token = prefill_out_buf_[0];
            else engine_token = prefill_out_buf_[(size_t)m - 1];
            const int pick = select_token(j, row, engine_token);
            j->token = pick;
            j->pos = total;
            account_generated(j, pick, true);
            if (generation_finished(j, pick)) finish_job(j);
        } catch (...) {
            finish_job(j, std::current_exception());
        }
        return true;
    }

    bool decode_ready() {
        dec_slots_.clear(); dec_toks_.clear(); dec_pos_.clear();
        decode_jobs_.clear();
        const unsigned in_flight_cap = decode_in_flight_cap();
        for (auto& j : active_) {
            if (!j || j->prefill_pos < (int)j->req.prompt_ids.size()) continue;
            if (!decode_runnable(*j, in_flight_cap)) continue;
            if (j->stats.completion_tokens >= j->req.max_tokens || j->pos >= engine_.max_seq_) continue;
            decode_jobs_.push_back(j);
            dec_slots_.push_back(j->slot);
            dec_toks_.push_back(j->token);
            dec_pos_.push_back(j->pos);
        }
        const int n = (int)decode_jobs_.size();
        if (!n) return false;
        ++decode_ticks_;
        if ((int)dec_out_.size() < n) dec_out_.resize((size_t)n);

        bool need_full = false;
        bool any_sampled = false;
        bool all_gpu_topk = true;
        bool any_nucleus = false;
        constexpr bool has_topk = requires(Engine& e) { e.read_topk_logits(0, 0, (float*)nullptr, (int*)nullptr); };
        bool topk_rows_ok = true;
        if constexpr (has_topk && requires { engine_.max_logits_rows_; }) topk_rows_ok = n <= engine_.max_logits_rows_;
        for (int r = 0; r < n; ++r) {
            const auto& j = decode_jobs_[(size_t)r];
            const bool cpu = j->req.sampling.needs_cpu_selection() || j->req.structured != nullptr;
            any_sampled = any_sampled || cpu;
            const bool gpu_row = has_topk && topk_rows_ok && !j->req.structured && j->req.sampling.uses_gpu_topk();
            // A top-k-free top-p row (the NemotronH model card) draws from the GPU top-64 + mass of its logits.
            const bool nucleus_row = has_top64_ && cpu && !gpu_row && !j->req.structured &&
                                     Sampler::nucleus_from_topk_ok(j->req.sampling);
            if constexpr (has_top64_) nucleus_rows_[(size_t)r] = nucleus_row ? 1 : 0;
            any_nucleus = any_nucleus || nucleus_row;
            if (cpu && !gpu_row && !nucleus_row) need_full = true;
            if (j->req.structured) all_gpu_topk = false;
            if (j->req.sampling.temperature > 0.0f && !j->req.sampling.uses_gpu_topk()) all_gpu_topk = false;
        }
        const bool use_gpu_topk = has_topk && topk_rows_ok && any_sampled && !need_full && all_gpu_topk;

        try {
            float* logits = nullptr;
            if (need_full) {
                if (full_logits_.size() < (size_t)n * (size_t)vocab_) full_logits_.resize((size_t)n * (size_t)vocab_);
                logits = full_logits_.data();
            }
            bool executed = false;
            if (!need_full) {
                if constexpr (dense_has_planned_v<Engine>) {
                    int planned_mode = 0;
                    float planned_temp = 0.0f;
                    if (use_gpu_topk || any_nucleus) {
                        if (any_nucleus) {
                            bool same = true;
                            bool first = true;
                            float t0 = 0.0f;
                            for (int r = 0; r < n; ++r) {
                                if (!nucleus_rows_[(size_t)r]) continue;
                                const float t = decode_jobs_[(size_t)r]->req.sampling.temperature;
                                if (first) { t0 = t; first = false; }
                                else if (t != t0) same = false;
                            }
                            if (same && t0 > 0.0f) { planned_mode = 2; planned_temp = t0; }
                            else planned_mode = 1;
                        } else {
                            planned_mode = 1;
                        }
                    }
                    executed = engine_.decode_slots_planned(n, dec_slots_.data(), dec_toks_.data(),
                                                            dec_pos_.data(), dec_out_.data(), planned_mode, planned_temp);
                }
                if (!executed) executed = dense_decode_slots_step_graph(engine_, graphs_, n, dec_slots_.data(), dec_toks_.data(),
                                                                       dec_pos_.data(), dec_out_.data(), false);
            }
            if (!executed) {
                engine_.decode_slots(n, dec_slots_.data(), dec_toks_.data(), dec_pos_.data(), dec_out_.data(), logits);
            }

            if constexpr (has_topk) {
                if (use_gpu_topk) {
                    if (topk_vals_.size() < (size_t)n * 64) topk_vals_.resize((size_t)n * 64);
                    if (topk_idxs_.size() < (size_t)n * 64) topk_idxs_.resize((size_t)n * 64);
                    engine_.read_topk_logits(n, 64, topk_vals_.data(), topk_idxs_.data());
                }
            }
            if constexpr (has_top64_) {
                if (any_nucleus) {  // top-64 serves both nucleus and top-k rows; mass is only for nucleus rows
                    for (int r = 0; r < n; ++r) {
                        top64_temps_[(size_t)r] = nucleus_rows_[(size_t)r]
                            ? decode_jobs_[(size_t)r]->req.sampling.temperature
                            : 0.0f;
                    }
                    engine_.read_top64_and_mass_rows(n, top64_temps_.data(), top64_mass_.data());
                }
            }

            decode_finish_.clear();
            for (int r = 0; r < n; ++r) {
                auto& j = decode_jobs_[(size_t)r];
                if (j->cancelled.load(std::memory_order_relaxed)) {
                    decode_finish_.emplace_back(j, std::exception_ptr{});
                    continue;
                }
                try {
                    if (prefix_cache_enabled_) prefixes_[(size_t)j->slot].tokens.push_back((int32_t)dec_toks_[(size_t)r]);
                    int pick;
                    // Greedy token, or the CPU's choice on the row's full logits that decode_slots copied.
                    auto from_full_row = [&] {
                        float* row = need_full ? full_logits_.data() + (size_t)r * (size_t)vocab_ : nullptr;
                        return select_token(j, row, dec_out_[(size_t)r]);
                    };
                    if constexpr (has_topk) {
                        if (use_gpu_topk && j->req.sampling.uses_gpu_topk() && !j->req.structured) {
                            bool forced = false;
                            pick = j->req.thinking_budget.step([&] {
                                return j->sampler.sample_from_topk(topk_vals_.data() + (size_t)r * 64,
                                                                   topk_idxs_.data() + (size_t)r * 64, 64,
                                                                   j->req.sampling);
                            }, forced);
                            if (forced && j->req.structured) j->req.structured->accept(pick);
                        } else if constexpr (has_top64_) {
                            if (any_nucleus && !need_full && !j->req.structured && j->req.sampling.uses_gpu_topk()) {
                                // A top-k row sharing a batch with nucleus rows reuses the top-64 already read back.
                                bool forced = false;
                                pick = j->req.thinking_budget.step([&] {
                                    return j->sampler.sample_from_topk(top64_mass_[(size_t)r].val,
                                                                       top64_mass_[(size_t)r].idx, 64,
                                                                       j->req.sampling);
                                }, forced);
                                if (forced && j->req.structured) j->req.structured->accept(pick);
                            } else if (nucleus_rows_[(size_t)r]) {
                                // The serial engines' top-p path: one draw from the GPU top-64 + mass when that is
                                // proven equal to the full-row draw, else the full row of these logits.
                                bool forced = false;
                                pick = j->req.thinking_budget.step([&] {
                                    int tok = 0;
                                    if (j->sampler.sample_nucleus_from_topk(top64_mass_[(size_t)r], vocab_, j->req.sampling, tok)) return tok;
                                    engine_.read_last_logits_row(r, nucleus_row_.data());
                                    return j->sampler.sample_one(nucleus_row_.data(), vocab_, j->req.sampling);
                                }, forced);
                                if (forced && j->req.structured) j->req.structured->accept(pick);
                            } else {
                                pick = from_full_row();
                            }
                        } else {
                            pick = from_full_row();
                        }
                    } else {
                        pick = from_full_row();
                    }
                    j->token = pick;
                    ++j->pos;
                    account_generated(j, pick, false);
                    if (generation_finished(j, pick)) decode_finish_.emplace_back(j, std::exception_ptr{});
                } catch (...) {
                    decode_finish_.emplace_back(j, std::current_exception());
                }
            }
            for (auto& [j, err] : decode_finish_) finish_job(j, std::move(err));
        } catch (...) {
            const std::exception_ptr shared = std::current_exception();
            for (auto& j : decode_jobs_) finish_job(j, shared);
        }
        // Drop this step's job references now: a finished job held here until the next step kept its request (and
        // the HTTP metrics handle in its on_start closure) alive, so xe_serve_num_requests_running stayed above 0.
        decode_finish_.clear();
        decode_jobs_.clear();
        return true;
    }

    void worker_loop() {
        while (!stopping_.load(std::memory_order_relaxed)) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                discard_cancelled_active();
                admit_pending(lk);
            }

            bool decoding_present = false;
            const unsigned dec_cap = decode_in_flight_cap();
            for (auto& j : active_) {
                if (j && j->prefill_pos >= (int)j->req.prompt_ids.size() && decode_runnable(*j, dec_cap)) {
                    decoding_present = true;
                    break;
                }
            }
            const bool prefill_due = !decoding_present || interval_ <= 1 || (decode_ticks_ % (uint64_t)interval_) == 0;
            const bool prefilled = prefill_due && prefill_one();
            if (prefilled && !decoding_present && free_slots_ > 0) {
                std::lock_guard lk(mu_);
                if (!pending_.empty()) continue; // batch the first decode with an arrival that can use another slot
            }
            const bool progressed = decode_ready() || prefilled;

            if (!progressed) {
                std::unique_lock lk(mu_);
                worker_sleeping_.store(true, std::memory_order_seq_cst);
                cv_.wait(lk, [&] {
                    if (stopping_.load(std::memory_order_seq_cst) || (free_slots_ && !pending_.empty())) return true;
                    const unsigned cap = decode_in_flight_cap();
                    for (const auto& j : active_) {
                        if (j && (j->cancelled.load(std::memory_order_seq_cst) ||
                                  (j->prefill_pos < (int)j->req.prompt_ids.size()
                                       ? prefill_runnable(*j, std::memory_order_seq_cst)
                                       : decode_runnable(*j, cap, std::memory_order_seq_cst))))
                            return true;
                    }
                    return false;
                });
                worker_sleeping_.store(false, std::memory_order_relaxed);
            }
        }

        std::lock_guard<std::mutex> lk(mu_);
        while (!pending_.empty()) {
            mark_done_locked_job(pending_.front(), std::make_exception_ptr(std::runtime_error("dense scheduler stopped")));
            pending_.pop_front();
        }
        for (auto& j : active_) {
            if (j) finish_job(j, std::make_exception_ptr(std::runtime_error("dense scheduler stopped")));
        }
        queue_stats_->set_gauges(pending_.size(), free_slots_);
    }

    void log_request(const std::shared_ptr<Job>& j, std::string_view outcome, Clock::time_point end) {
        if (!log_requests_) return;
        RequestLogFields f;
        f.id = j->id;
        f.prompt_tokens = j->stats.prompt_tokens;
        f.cached_tokens = j->stats.cached_tokens;
        f.recomputed_tokens = j->stats.prefill_tokens;
        if (!j->admitted) f.tier = "none";
        else if (!prefix_cache_enabled_) f.tier = "off";
        else if (j->stats.prefix_result == PrefixCacheResult::Live) f.tier = "live";
        else f.tier = "miss";
        f.miss_reason = j->stats.cache_miss_reason;
        f.max_tokens = j->req.max_tokens;
        f.max_tokens_defaulted = j->req.max_tokens_defaulted;
        f.queue_ms = ms_since(j->enqueued, j->admitted ? j->start : end);
        f.wait_reason = j->wait_reason;
        f.outcome = outcome;
        if (!j->admitted || outcome == "error") f.finish = "none";
        else f.finish = j->stats.finish_reason;
        const auto line = format_request_log(f);
        if (log_sink_) log_sink_(line);
        else std::fprintf(stderr, "%s\n", line.c_str());
    }

public:
    DenseBatchScheduler(Engine& engine, int chunk, const std::set<int>& eos, int interval = 1,
                        bool enable_prefix_cache = false, bool log_requests = false,
                        std::function<void(const std::string&)> log_sink = {},
                        DensePrefixTier2* tier2 = nullptr)
        : engine_(engine), chunk_(chunk), vocab_(engine_vocab(engine)), interval_(std::max(1, interval)), eos_(eos),
          prefix_cache_enabled_(enable_prefix_cache), log_requests_(log_requests), log_sink_(std::move(log_sink)),
          tier2_(tier2) {
        if (chunk_ <= 0) throw std::invalid_argument("dense scheduler prefill chunk must be positive");
        if (vocab_ <= 0) throw std::invalid_argument("dense scheduler engine vocab must be positive");
        // Ring-slot engines (e.g. Inkling-2) support Live/Tier-2 prefixes: a slot's window state stays
        // intact for its exact history since the last reset, and admit_pending only skips the reset
        // when the matched history guarantees that.
        const int nslots = engine_slots(engine);
        if (nslots <= 0) throw std::invalid_argument("dense scheduler engine slot count must be positive");
        free_slots_ = (size_t)nslots;
        queue_stats_->set_gauges(0, free_slots_);
        active_.resize((size_t)nslots);
        prefixes_.resize((size_t)nslots);
        dec_slots_.reserve(active_.size());
        dec_toks_.reserve(active_.size());
        dec_pos_.reserve(active_.size());
        dec_out_.reserve(active_.size());
        decode_jobs_.reserve(active_.size());
        decode_finish_.reserve(active_.size());
        if constexpr (has_top64_) {
            nucleus_rows_.resize(active_.size());
            top64_temps_.resize(active_.size());
            top64_mass_.resize(active_.size());
            nucleus_row_.resize((size_t)vocab_);
        }
        worker_ = std::thread([this] { worker_loop(); });
    }

    DenseBatchScheduler(const DenseBatchScheduler&) = delete;
    DenseBatchScheduler& operator=(const DenseBatchScheduler&) = delete;

    ~DenseBatchScheduler() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_.store(true, std::memory_order_relaxed);
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    std::shared_ptr<const QueueWaitStats> queue_wait_stats() const { return queue_stats_; }
    size_t running_count() const { return active_.size() - queue_stats_->free_slots(); }

    size_t pending_count() {
        std::lock_guard<std::mutex> lock(mu_);
        return pending_.size();
    }

    size_t cancel_marks() const {
        return cancel_marks_.load(std::memory_order_acquire);
    }

    GenerateStats submit(const GenerateRequest& req, TokenCallback cb) {
        if (stopping_.load(std::memory_order_relaxed)) throw std::runtime_error("dense scheduler is stopping");
        if (req.prompt_ids.empty()) throw std::invalid_argument("dense scheduler requires a nonempty prompt");
        if (req.max_tokens <= 0) throw std::invalid_argument("dense scheduler requires max_tokens > 0");
        if ((int)req.prompt_ids.size() >= engine_.max_seq_) {
            throw std::invalid_argument("dense scheduler prompt must leave room for one generated token");
        }
        if (!req.images.empty()) throw std::invalid_argument("dense scheduler does not accept images");

        auto j = std::make_shared<Job>(req);
        std::exception_ptr callback_error;
        bool callback_stopped = false;
        bool callback_refused = false;
        auto cancel_local = [&](std::exception_ptr error = {}) {
            if (error && !callback_error) callback_error = error;
            if (callback_stopped) return;
            callback_stopped = true;
            {
                std::lock_guard lock(mu_);
                j->cancelled.store(true, std::memory_order_release);
                ++cancel_marks_;
                if (!j->admitted) {
                    auto it = std::find(pending_.begin(), pending_.end(), j);
                    if (it != pending_.end()) pending_.erase(it);
                    queue_stats_->set_pending(pending_.size());
                    mark_done_locked_job(j);
                }
            }
            cv_.notify_one();
        };
        auto probe_abort = [&] {
            if (callback_stopped || !req.abort_probe) return;
            try {
                if (req.abort_probe()) cancel_local();
            } catch (...) {
                cancel_local(std::current_exception());
            }
        };

        probe_abort(); // pre-probe before queued work becomes eligible
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_.load(std::memory_order_relaxed)) throw std::runtime_error("dense scheduler is stopping");
            j->id = ++next_id_;
            j->enqueued = Clock::now();
            if (!callback_stopped) {
                if (queue_stats_->free_slots() == 0) j->wait_reason = QueueWaitReason::NoSlot;
                pending_.push_back(j);
                queue_stats_->set_pending(pending_.size());
            }
        }
        cv_.notify_one();

        for (;;) {
            Token t;
            PromptProgress prog;
            bool have_prog = false, have_token = false, done = false, empty = false, probe = false;
            {
                std::unique_lock<std::mutex> lk(j->mu);
                auto ready = [&] {
                    return j->progress.pending || !j->tokens.empty() || j->done ||
                           j->probe_due.load(std::memory_order_acquire);
                };
                if (req.abort_probe) {
                    (void)j->cv.wait_for(lk, std::chrono::milliseconds(50), ready);
                } else {
                    j->cv.wait(lk, ready);
                }
                have_prog = j->progress.take_locked(prog);
                if (!have_prog && !j->tokens.empty()) {
                    t = std::move(j->tokens.front());
                    j->tokens.pop_front();
                    have_token = true;
                }
                probe = j->probe_due.load(std::memory_order_acquire);
                done = j->done;
                empty = j->tokens.empty() && !j->progress.pending;
            }

            probe_abort();

            if (have_prog && !callback_stopped && req.on_prompt_progress) {
                try {
                    if (!req.on_prompt_progress(prog)) { callback_refused = true; cancel_local(); }
                } catch (...) { cancel_local(std::current_exception()); }
            }
            if (have_token) {
                if (!callback_stopped) {
                    try {
                        if (req.on_generated_token) req.on_generated_token();
                        if (t.deliver && cb) {
                            const TokenLogprobInfo* lp = t.report ? &*t.report : nullptr;
                            if (!cb((int32_t)t.id, lp)) {
                                callback_refused = true;
                                cancel_local();
                            }
                        }
                    } catch (...) {
                        cancel_local(std::current_exception());
                    }
                }
            }
            if (probe || have_token) {
                if (probe) j->probe_due.store(false, std::memory_order_seq_cst);
                if (have_token) j->in_flight.fetch_sub(1u, std::memory_order_seq_cst);
                if (worker_sleeping_.load(std::memory_order_seq_cst)) {
                    { std::lock_guard lock(mu_); }
                    cv_.notify_one();
                }
            }
            if (done && empty) break;
        }

        const auto end = Clock::now();
        if (callback_refused || (j->cancelled.load(std::memory_order_relaxed) && !j->error)) j->stats.finish_reason = "stop";
        std::string_view outcome = "ok";
        if (callback_error || j->error) outcome = "error";
        else if (j->cancelled.load(std::memory_order_relaxed)) outcome = "cancelled";
        log_request(j, outcome, end);

        if (callback_error) std::rethrow_exception(callback_error);
        if (j->error) std::rethrow_exception(j->error);
        return j->stats;
    }

};

} // namespace xe2
