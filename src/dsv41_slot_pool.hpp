// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "deepseek_v41_slots.hpp"
#include "lineage_prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace xe2 {

// Multi-slot coordinator for DeepSeek-V4.1-Flash (--max-concurrent 2..8): gives each active request its own
// KV/state slot and lineage prefix cache, runs prefills exclusively (with prompt priority over starting a new
// decode step so simultaneously arriving requests batch from token 1), and coalesces all active writers into
// one batched forward_slots() call per decode step so dense weights, shared experts, lm_head, and cold
// NVMe/RAM routed experts are read once across all C users.
template<class Pipeline, class Logits = std::vector<float>>
class Dsv41SlotPool {
public:
    using DsLineageCache = LineagePrefixCache<typename Pipeline::PrefixSnap>;

    Dsv41SlotPool(Pipeline& pipe, int slots, bool cache_on, uint64_t cache_bytes_per_slot,
                  std::chrono::microseconds coalesce = std::chrono::microseconds(250))
        : pipe_(pipe), max_slots_(slots), coalesce_(coalesce) {
        if (slots < 1 || slots > kDsMaxSlots) {
            throw std::runtime_error("Fail-closed: Dsv41SlotPool slots out of range");
        }
        pending_.reserve((size_t)slots);
        steps_.reserve((size_t)slots);
        for (int i = 0; i < slots; ++i) slots_.push_back(std::make_unique<Slot>(cache_on, cache_bytes_per_slot));
    }
    struct Slot {
        Slot(bool on, uint64_t bytes) : cache(on, bytes) {}
        DsLineageCache cache;
        bool busy = false;
        uint64_t last_used = 0;
    };
    class Turn {
    public:
        Turn(Dsv41SlotPool& p, const std::vector<int>& prompt, const std::function<bool()>& aborted) : p_(p) {
            std::unique_lock<std::mutex> lk(p_.mu_);
            const uint64_t ticket = p_.wait_next_++;
            while (!(ticket == p_.wait_serving_ && p_.free_slot_locked())) {
                p_.cv_.wait_for(lk, std::chrono::milliseconds(20));
                if (!cancelled_ && aborted()) cancelled_ = true;
            }
            slot_ = p_.pick_locked(prompt);
            p_.slots_[(size_t)slot_]->busy = true;
            ++p_.wait_serving_;
            p_.cv_.notify_all();
        }
        ~Turn() {
            std::lock_guard<std::mutex> lk(p_.mu_);
            auto& s = *p_.slots_[(size_t)slot_];
            s.busy = false;
            s.last_used = ++p_.clock_;
            if (writer_) {
                writer_ = false;
                --p_.writers_;
            }
            if (held_) {
                held_ = false;
                p_.engine_busy_ = false;
            }
            p_.cv_.notify_all();
        }
        Turn(const Turn&) = delete;
        Turn& operator=(const Turn&) = delete;
        void hold_for_prefill() {
            std::unique_lock<std::mutex> lk(p_.mu_);
            if (held_) {
                p_.pipe_.bind_slot(slot_);
                return;
            }
            ++p_.prefill_waiting_;
            p_.cv_.notify_all();
            p_.cv_.wait(lk, [&] { return !p_.engine_busy_ && !p_.stepping_; });
            --p_.prefill_waiting_;
            p_.engine_busy_ = true;
            held_ = true;
            p_.pipe_.bind_slot(slot_);
            p_.cv_.notify_all();
        }
        void release_prefill() {
            std::lock_guard<std::mutex> lk(p_.mu_);
            if (!held_) return;
            held_ = false;
            p_.engine_busy_ = false;
            p_.cv_.notify_all();
        }
        void start_writing() {
            std::lock_guard<std::mutex> lk(p_.mu_);
            if (writer_) return;
            writer_ = true;
            ++p_.writers_;
            p_.cv_.notify_all();
        }
        void stop_writing() {
            std::lock_guard<std::mutex> lk(p_.mu_);
            if (!writer_) return;
            writer_ = false;
            --p_.writers_;
            p_.cv_.notify_all();
        }
        int32_t step(int32_t tok, int pos, bool want_logits, Logits* logits_out) {
            std::unique_lock<std::mutex> lk(p_.mu_);
            if (held_) {
                held_ = false;
                p_.engine_busy_ = false;
                p_.cv_.notify_all();
            }
            StepReq rq;
            rq.slot = slot_;
            rq.token = tok;
            rq.pos = pos;
            rq.want_logits = want_logits;
            rq.logits_out = logits_out;
            p_.pending_.push_back(&rq);
            p_.cv_.notify_all();
            const auto latest = std::chrono::steady_clock::now() + p_.coalesce_;
            while (!rq.done) {
                const bool can_lead = !p_.stepping_ && !p_.engine_busy_ && p_.prefill_waiting_ == 0 &&
                                      !p_.pending_.empty() && p_.pending_.front() == &rq;
                if (!can_lead) {
                    p_.cv_.wait(lk);
                } else if ((int)p_.pending_.size() < p_.writers_ && std::chrono::steady_clock::now() < latest) {
                    p_.cv_.wait_until(lk, latest);
                } else {
                    p_.run_step_locked(lk);
                    break;
                }
            }
            if (rq.error) std::rethrow_exception(rq.error);
            return rq.out_tok;
        }
        int slot() const { return slot_; }
        bool cancelled() const { return cancelled_; }
        DsLineageCache* cache() { return &p_.slots_[(size_t)slot_]->cache; }

    private:
        Dsv41SlotPool& p_;
        int slot_ = -1;
        bool cancelled_ = false, held_ = false, writer_ = false;
    };
    void save_hot_profile() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !engine_busy_ && !stepping_; });
        engine_busy_ = true;
        lk.unlock();
        struct Unlock {
            Dsv41SlotPool* p;
            ~Unlock() {
                {
                    std::lock_guard<std::mutex> g(p->mu_);
                    p->engine_busy_ = false;
                }
                p->cv_.notify_all();
            }
        } un{this};
        pipe_.save_hot_profile();
    }
    uint64_t cache_bytes() {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t b = 0;
        for (const auto& s : slots_) if (!s->busy) b += s->cache.cur_bytes();
        return b;
    }

private:
    struct StepReq {
        int slot = 0;
        int32_t token = 0;
        int pos = 0;
        bool want_logits = false;
        Logits* logits_out = nullptr;
        int32_t out_tok = 0;
        std::exception_ptr error;
        bool done = false;
    };
    void run_step_locked(std::unique_lock<std::mutex>& lk) {
        std::array<StepReq*, kDsMaxSlots> reqs{};
        const size_t take = std::min(pending_.size(), (size_t)max_slots_);
        std::copy_n(pending_.begin(), take, reqs.begin());
        pending_.erase(pending_.begin(), pending_.begin() + take);
        stepping_ = engine_busy_ = true;
        lk.unlock();
        std::exception_ptr error;
        try {
            steps_.clear();
            bool need_logits = false;
            for (size_t i = 0; i < take; ++i) {
                const auto* r = reqs[i];
                steps_.push_back({r->slot, r->token, r->pos});
                need_logits |= r->want_logits;
            }
            if (need_logits) batch_logits_.clear();
            const auto out_toks = pipe_.forward_slots(steps_, need_logits ? &batch_logits_ : nullptr);
            const int vocab = pipe_.config().vocab;
            if (out_toks.size() != take || (need_logits && (vocab <= 0 || batch_logits_.size() != take * (size_t)vocab)))
                throw std::logic_error("deepseek_v41: forward_slots returned wrong output shape");
            for (size_t i = 0; i < take; ++i) {
                auto* r = reqs[i];
                r->out_tok = out_toks[i];
                if (r->want_logits && r->logits_out) {
                    const float* src = batch_logits_.data() + i * (size_t)vocab;
                    r->logits_out->assign(src, src + vocab);
                }
            }
        } catch (...) {
            error = std::current_exception();
        }
        lk.lock();
        for (size_t i = 0; i < take; ++i) {
            reqs[i]->error = error;
            reqs[i]->done = true;
        }
        stepping_ = engine_busy_ = false;
        lk.unlock();
        cv_.notify_all();
    }
    bool free_slot_locked() const {
        for (const auto& s : slots_) if (!s->busy) return true;
        return false;
    }
    int pick_locked(const std::vector<int>& prompt) {
        int best = -1, oldest = -1;
        int best_match = 0;
        for (int i = 0; i < (int)slots_.size(); ++i) {
            const Slot& s = *slots_[(size_t)i];
            if (s.busy) continue;
            if (oldest < 0 || s.last_used < slots_[(size_t)oldest]->last_used) oldest = i;
            if (!s.cache.enabled()) continue;
            const int m = s.cache.reusable_len(prompt);
            if (m > best_match) { best_match = m; best = i; }
        }
        return (best >= 0 && best_match >= 16) ? best : oldest;
    }
    Pipeline& pipe_;
    int max_slots_ = 1;
    const std::chrono::microseconds coalesce_;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t wait_next_ = 0, wait_serving_ = 0, clock_ = 0;
    int writers_ = 0, prefill_waiting_ = 0;
    bool engine_busy_ = false, stepping_ = false;
    std::vector<StepReq*> pending_;
    std::vector<DsSlotStep> steps_;
    std::vector<float> batch_logits_;
};
} // namespace xe2
