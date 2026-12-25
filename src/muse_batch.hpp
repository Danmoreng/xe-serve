// SPDX-License-Identifier: Apache-2.0

#pragma once

// One GPU worker owns the model. HTTP threads own their callbacks and drain bounded queues.
#include "spec_adaptive_backoff.hpp"
#include "exl3_dense_prefill_plan.hpp"
#include "http_server.hpp"
#include "lineage_prefix_cache.hpp"
#include "muse_batch_vision.hpp"
#include "muse_glimmer_model.hpp"
#include "muse_spec_policy.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <deque>
#include <cstdio>
#include <optional>
#include <utility>
#include <mutex>
#include <thread>
namespace xe2::muse_batch {
using namespace std;
using Clock = chrono::steady_clock;
using Model = MuseGlimmerModel;
static double since(Clock::time_point t) { return chrono::duration<double, milli>(Clock::now() - t).count(); }
// Yield to active decoders halfway through a large prefill. Keep the
// original chunk boundaries even if the other client leaves mid-chunk.
// Both halves must stay above the FP16 strip dispatch threshold.
inline int prefill_rows(int limit, int pos, int remaining, bool decoding) {
    const int rows = min(limit - pos % limit, remaining);
    if (decoding && limit == 4096 && rows >= 2048 + kExl3DpMinRowsFp16)
        return 2048;
    return rows;
}
struct Job {
    const GenerateRequest &req;
    mutex output_mu;
    condition_variable output_ready;
    deque<int> tokens;
    atomic<bool> cancelled{false};
    bool finished = false;
    // Give each consumer its own diagnostic. Do not rethrow a single
    // worker exception concurrently on all client threads.
    array<char, 512> error{};
    // A slow client can buffer at most 64 tokens before the scheduler skips it.
    bool writable() {
        lock_guard lock(output_mu);
        return tokens.size() <= 56;
    }
    void finish(const char* message = nullptr) {
        // Cancellation and worker failures may terminate before the last chunk.
        if (req.muse_vision) req.muse_vision->release();
        {
            lock_guard lock(output_mu);
            finished = true;
            if (message)
                snprintf(error.data(), error.size(), "%s", *message ? message : "Muse worker failed");
        }
        output_ready.notify_one();
    }
    // No type erasure or heap allocation for the callback after queue admission.
    // The GPU worker borrows req until finish() and consume must wait for it.
    template<class QueueEvent>
    GenerateStats consume(TokenCallback emit, QueueEvent&& queue_event) {
        exception_ptr failure;
        int observed = 0;
        bool stopped = false;
        bool notified = false;
        unique_lock lock(output_mu);
        while (true) {
            if (tokens.empty() && finished)
                break;
            if (tokens.empty()) {
                auto ready = [&] { return !tokens.empty() || finished; };
                if (req.abort_probe) {
                    output_ready.wait_for(lock, chrono::milliseconds(100), ready);
                } else {
                    output_ready.wait(lock, ready);
                }
            }
            if (tokens.empty() && finished)
                break;
            const bool has = !tokens.empty();
            int t = has ? tokens.front() : 0;
            if (has)
                tokens.pop_front();
            const bool resumed = has && tokens.size() == 56;
            lock.unlock();
            if (resumed) queue_event(false);
            try {
                if (!cancelled && !stopped) {
                    if (has) {
                        ++observed;
                        if (req.on_generated_token) req.on_generated_token();
                        if (t < 0)
                            stopped = true;
                        else if (!emit(t, nullptr))
                            cancelled = true;
                    } else if (req.abort_probe && req.abort_probe())
                        cancelled = true;
                }
            } catch (...) {
                failure = current_exception();
                cancelled = true;
            }
            // The queue and the worker own mutually exclusive completion rights.
            // Never take the queue lock while holding output_mu.
            if (cancelled && !notified) {
                notified = true;
                queue_event(true);
            }
            lock.lock();
        }
        if (failure)
            rethrow_exception(failure);
        if (error[0])
            throw runtime_error(error.data());
        // EOS counts as a generated token under the server contract.
        if (stopped || (cancelled && observed < req.max_tokens)) stats.finish_reason = "stop";
        stats.completion_tokens = observed;
        return stats;
    }
    GenerateStats stats;
    Sampler sampler;
    vector<int32_t> drafts;
    vector<vector<int>> ids;
    vector<vector<float>> probs;
    static SpecBackoffConfig config(int depth) {
        auto c = SpecAdaptiveBackoff::default_config();
        if (depth >= 4) {
            c.collapse_rate = .04;
            c.recover_rate = .065;
        }
        return c;
    }
    SpecAdaptiveBackoff backoff;
    optional<MuseSpecPolicy> policy;
    int pressure = 0;
    bool reduced = false;
    bool started = false;
    bool pc_checked = false;
    bool pc_active = false;
    bool prefill_done = false;
    LineageBreakpoints bp{};
    vector<int> committed_tokens;
    bool encoding() const { return req.muse_vision && req.muse_vision->pending(); }
    // Hint for scheduling only. The prefix cache still validates the actual restore.
    int admission_reuse = 0;
    int next = 0, pos = 0;
    Clock::time_point start, decode;
    Job(const GenerateRequest &r, int k) : req(r), sampler(r.sampling, r.prompt_ids), backoff(config(k)) {
        if (k > 0 && MuseSpecPolicy::env_enabled()) policy.emplace(k);
    }
    int depth(int active, int K, bool adaptive) const {
        if (K <= 0) return 0;
        int cap = K;
        if (adaptive) {
            if (active > 6) return 0;
            if (active <= 4)
                cap = reduced ? min(K, 3) : active == 1 ? min(K, 7) : active == 3 ? min(K, 4) : min(K, 3);
            else
                cap = min(K, (16 / active) - 1);
        } else if (active * (cap + 1) > 64) {
            cap = max(0, (64 / active) - 1);
        }
        return backoff.choose_k(min(cap, req.max_tokens - stats.completion_tokens - 1));
    }
    void observe(int k, int accepted) {
        if (k <= 0)
            return;
        backoff.on_round(k, accepted);
        pressure = clamp(pressure + (accepted == 0 ? 2 : accepted >= 2 ? -2 : -1), 0, 8);
        if (pressure >= 6)
            reduced = true;
        if (pressure == 0)
            reduced = false;
    }
};
// Give a long-context decoder a head start when the queued prefill work
// dwarfs its remaining output budget. At roughly 1k prefill vs 30-45 decode
// tokens/s on B70, 128 input tokens cost several times one decode token.
// The threshold preserves joint decode opportunities for longer answers.
// A bypassing short prompt never extends a window.
struct DecodeWindow {
    Clock::time_point until{};
    // Grant one bounded window per large turn, never refresh it on arrivals.
    bool granted = false;
    static constexpr int heavy_backlog = 32768;
    void short_ready(int64_t backlog, int remaining, Clock::time_point now) {
        if (!granted && backlog >= heavy_backlog && under_pressure(backlog, remaining)) {
            granted = true;
            // Upgrade a 100/400 ms gap once, even if it is still active.
            until = now + chrono::seconds(4);
        }
    }
    static bool under_pressure(int64_t pending_rows, int remaining) {
        return remaining > 0 && pending_rows >= int64_t(remaining) * 128;
    }
    void after_chunk(bool large, bool last, bool pressure, Clock::time_point now) {
        if (!large) return;
        granted = pressure && last;
        until = now + (pressure ? (last ? chrono::seconds(4) : chrono::milliseconds(400))
                                : chrono::milliseconds(100));
    }
    bool defer(bool large, bool has_decoder, Clock::time_point now) {
        if (!has_decoder) {
            until = {};
            granted = false;
        }
        return large && now < until;
    }
};
// A separate clock for decode windows keeps scheduling tests deterministic.
// Cancellation and stall callbacks run under the queue lock and must not
// block, throw or re-enter.
struct NoEvents {
    Clock::time_point window_now() const noexcept { return Clock::now(); }
    void cancelled() const noexcept {}
    void stalled() const noexcept {}
    void pending_pushed() const noexcept {}
};
struct PrefixCacheOptions {
    bool enabled = false;
    uint64_t total_budget_bytes = 0; // total host-RAM checkpoint budget across all slots
    int think_open_id = -1;
};
// The caller owns the server lifetime. All HTTP workers finish before serve returns.
template<class Device, class Serve, class Events = NoEvents>
int run(Device& model, const HttpServerConfig& cfg, const std::set<int>& eos,
        int K, bool adaptive, Serve&& serve, const Events& events = {},
        const PrefixCacheOptions& pc_opt = {}) {
    if (cfg.max_concurrent < 2 || cfg.max_concurrent > 32 || K < 0 || K > 15 ||
        (adaptive && K == 0) || (!adaptive && K > 0 && (1 + K) * cfg.max_concurrent > 64))
        throw invalid_argument("invalid Muse slot or draft budget");
    const int n_slots = cfg.max_concurrent;
    const bool zc_pc = pc_opt.enabled && model.kv_zc_enabled();
    const bool lineage_pc = pc_opt.enabled && !model.kv_zc_enabled();
    const size_t max_pending = size_t(max(16, n_slots * 2));
    const uint64_t per_slot_budget = lineage_pc ? (pc_opt.total_budget_bytes / uint64_t(n_slots)) : 0;
    vector<LineagePrefixCache<Model::StagePrefixSnap>> slot_pc;
    slot_pc.reserve((size_t)n_slots);
    for (int s = 0; s < n_slots; ++s) {
        slot_pc.emplace_back(lineage_pc, per_slot_budget);
    }
    mutex mu;
    condition_variable wake;
    deque<shared_ptr<Job>> pending;
    bool done = false;
    thread gpu([&] {
        vector<shared_ptr<Job>> slots(n_slots);

        auto complete = [&](int i, const char* err = nullptr) {
            auto j = slots[i];
            if (!j) return;
            if (model.kv_zc_enabled()) model.zc_release_slot(i);
            if (lineage_pc) {
                if (err == nullptr && !j->cancelled && j->prefill_done && j->pc_active &&
                    j->committed_tokens.size() == (size_t)model.slot_pos(i)) {
                    slot_pc[(size_t)i].set_live(move(j->committed_tokens), K > 0);
                } else {
                    slot_pc[(size_t)i].invalidate_all();
                }
            }
            if (j->stats.completion_tokens > 0)
                j->stats.decode_ms = since(j->decode);
            slots[i].reset();
            j->finish(err);
        };
        auto fail_all = [&](const char* message) {
            // Caller holds mu. Failure reporting must not allocate on the worker or touch the device.
            done = true;
            for (auto& job : slots)
                if (job) job->finish(message);
            for (auto& j : pending) j->finish(message);
            pending.clear();
        };
        auto send = [&](int i, int token) {
            Job &j = *slots[i];
            auto &r = j.req;
            if (!j.stats.completion_tokens) {
                j.stats.prefill_ms = since(j.start);
                j.decode = Clock::now();
            }
            j.next = token;
            ++j.stats.completion_tokens;
            const bool stop = r.stop_on_eos && eos.count(j.next);
            {
                lock_guard lock(j.output_mu);
                j.tokens.push_back(stop ? -1 : token);
            }
            j.output_ready.notify_one();
            if (stop || j.cancelled) {
                complete(i);
                return;
            }
            if (j.stats.completion_tokens >= r.max_tokens || j.pos >= cfg.max_seq) {
                j.stats.finish_reason = "length";
                complete(i);
            }
        };
        int cursor = 0;
        bool gave_priority = false;
        DecodeWindow window;
        for (;;) {
            {
                unique_lock lock(mu);
                if (none_of(begin(slots), end(slots), [](const auto &j) { return bool(j); }))
                    wake.wait(lock, [&] { return done || !pending.empty(); });
                if (done) {
                    fail_all("scheduler stopped");
                    break;
                }
                while (!pending.empty()) {
                    const auto& next_req = pending.front()->req;
                    int best = -1;
                    int best_hit = -1;
                    int best_held = INT_MAX;
                    const bool has_vis = !next_req.images.empty();
                    for (int l = 0; l < cfg.max_concurrent; l++) {
                        if (slots[l]) continue;
                        if (!lineage_pc) {
                            best = l;
                            break;
                        }
                        const int hit = has_vis ? 0 : slot_pc[(size_t)l].reusable_len(next_req.prompt_ids);
                        const int held = slot_pc[(size_t)l].held_tokens();
                        if (best < 0 || hit > best_hit || (hit == best_hit && held < best_held)) {
                            best = l;
                            best_hit = hit;
                            best_held = held;
                        }
                    }
                    if (best < 0) break;
                    slots[best] = pending.front();
                    slots[best]->admission_reuse = max(0, best_hit);
                    pending.pop_front();
                }
            }
            try {
                vector<Model::Span> spans;
                vector<int> input;
                vector<MuseGlimmerTopKRow> rows;
                vector<int> decoding;
                int pre = -1, short_job = -1;
                bool long_decoder = false;
                int short_remaining = cfg.max_seq;
                int64_t backlog = 0;
                int remaining = cfg.max_seq;
                for (int a = 0; a < n_slots; a++) {
                    int i = (cursor + a) % n_slots;
                    if (!slots[i])
                        continue;
                    auto &j = *slots[i];
                    if (j.cancelled) {
                        complete(i);
                        continue;
                    }
                    if (j.pos < (int)j.req.prompt_ids.size()) {
                        const int size = int(j.req.prompt_ids.size());
                        const int reused = j.pc_checked ? 0 : j.admission_reuse;
                        backlog += size - max(j.pos, reused);
                        if (pre < 0)
                            pre = i;
                        if (short_job < 0 && size - reused <= model.chunk_limit() &&
                            (!j.encoding() || (j.req.images.size() == 1 && j.req.images[0].num_tokens <= 512)))
                            short_job = i;
                    } else if (j.writable()) {
                        decoding.push_back(i);
                        if (int(j.req.prompt_ids.size()) > model.chunk_limit()) {
                            long_decoder = true;
                            remaining = min(remaining, j.req.max_tokens - j.stats.completion_tokens);
                        } else {
                            short_remaining = min(short_remaining, j.req.max_tokens - j.stats.completion_tokens);
                        }
                    }
                }
                // A long prompt stays long even on its last chunk. While it
                // cannot run, use available turns for single-chunk arrivals.
                // Keep its cursor and its right to run when the window expires.
                const bool protect = !decoding.empty() && backlog >= DecodeWindow::heavy_backlog;
                if (protect) remaining = min(remaining, short_remaining);
                const bool deferred = window.defer(pre >= 0 && pre != short_job,
                                                   long_decoder || protect, events.window_now());
                const bool bypass = short_job >= 0 && short_job != pre && (deferred || !gave_priority);
                if (bypass) pre = short_job;
                else if (deferred) pre = -1;
                if (pre >= 0) {
                    auto &j = *slots[pre];
                    auto &r = j.req;
                    if (!j.started) {
                        j.started = true;
                        if (r.on_start)
                            r.on_start();
                        j.start = Clock::now();
                        j.stats.prompt_tokens = r.prompt_ids.size();
                        if constexpr (requires { model.zc_try_attach_prefix(0, r.prompt_ids, 0); }) {
                            if (zc_pc && r.images.empty()) {
                                const size_t hit = model.zc_try_attach_prefix(pre, r.prompt_ids, r.system_prefix_tokens);
                                if (hit > 0) {
                                    j.pos = static_cast<int>(hit);
                                    j.stats.cached_tokens = static_cast<int>(hit);
                                    j.stats.prefix_result = PrefixCacheResult::Snapshot;
                                } else {
                                    j.stats.prefix_result = PrefixCacheResult::Miss;
                                }
                                report_cache_read_tokens(r, j.pos);
                            }
                        }
                    }
                    int n = 0;
                    const int prev_pos = j.pos;
                    if (j.encoding()) {
                        r.muse_vision->advance();
                        r.muse_vision->attach_cached();
                    } else {
                        if (!j.pc_checked) {
                            j.pc_checked = true;
                            if (!r.images.empty()) {
                                slot_pc[(size_t)pre].invalidate_all();
                                if (lineage_pc) model.reset_slot_kv(pre);
                                j.pc_active = false;
                            } else if (lineage_pc) {
                                Model::StagePrefixSnap snap;
                                auto m = slot_pc[(size_t)pre].match_and_prepare(r.prompt_ids, K > 0, &snap);
                                if (m.kind == LineagePrefixCache<Model::StagePrefixSnap>::MatchKind::Live &&
                                    m.matched_len == model.slot_pos(pre)) {
                                    j.pos = m.matched_len;
                                    j.stats.prefix_result = PrefixCacheResult::Live;
                                } else if (m.kind == LineagePrefixCache<Model::StagePrefixSnap>::MatchKind::Snapshot) {
                                    model.restore_slot_prefix_snapshot(pre, snap);
                                    j.pos = m.matched_len;
                                    j.stats.prefix_result = PrefixCacheResult::Snapshot;
                                } else {
                                    if (m.kind == LineagePrefixCache<Model::StagePrefixSnap>::MatchKind::Live)
                                        slot_pc[(size_t)pre].invalidate_all();
                                    model.reset_slot_kv(pre);
                                    j.pos = 0;
                                    j.stats.prefix_result = PrefixCacheResult::Miss;
                                }
                                j.pc_active = true;
                                j.stats.cached_tokens = j.pos;
                                report_cache_read_tokens(r, j.pos);
                                j.bp = plan_lineage_breakpoints(
                                    r.prompt_ids, j.pos, r.system_prefix_tokens, pc_opt.think_open_id,
                                    slot_pc[(size_t)pre].max_bytes() > 0);
                            }
                        }
                        const int limit = model.chunk_limit();
                        n = prefill_rows(limit, j.pos, int(r.prompt_ids.size()) - j.pos, !decoding.empty());
                        int next_bp = 0;
                        if (j.pc_active) {
                            if (j.bp.system_pos > j.pos && j.bp.system_pos <= j.pos + n)
                                next_bp = j.bp.system_pos;
                            else if (j.bp.history_think_pos > j.pos && j.bp.history_think_pos <= j.pos + n)
                                next_bp = j.bp.history_think_pos;
                            else if (j.bp.pre_think_pos > j.pos && j.bp.pre_think_pos <= j.pos + n)
                                next_bp = j.bp.pre_think_pos;
                            if (next_bp > 0) n = next_bp - j.pos;
                        }
                        const int upcoming_bp = (j.bp.system_pos > j.pos) ? j.bp.system_pos
                                              : (j.bp.history_think_pos > j.pos) ? j.bp.history_think_pos
                                              : (j.bp.pre_think_pos > j.pos) ? j.bp.pre_think_pos : 0;
                        const bool need_df_full = (upcoming_bp > 0) && (j.pos + n > upcoming_bp - 4096);
                        vector<int> ids(r.prompt_ids.begin() + j.pos, r.prompt_ids.begin() + j.pos + n);
                        if (need_df_full) {
                            model.prefill_batch({pre, j.pos, n}, ids, r.prompt_ids.size(), rows,
                                                r.muse_vision ? &r.muse_vision->context : nullptr, true);
                        } else {
                            model.prefill_batch({pre, j.pos, n}, ids, r.prompt_ids.size(), rows,
                                                r.muse_vision ? &r.muse_vision->context : nullptr);
                        }
                        j.pos += n;
                        j.stats.prefill_tokens += n;
                        if (next_bp > 0 && j.pc_active) {
                            auto snap = model.capture_slot_prefix_snapshot(pre);
                            const uint64_t sb = snap.bytes();
                            slot_pc[(size_t)pre].record_checkpoint(
                                vector<int>(r.prompt_ids.begin(), r.prompt_ids.begin() + j.pos),
                                K > 0, sb, move(snap));
                        }
                    }
                    bool last = j.pos == (int)r.prompt_ids.size();
                    if constexpr (requires { model.zc_publish_prefix(0, r.prompt_ids, 0); }) {
                        if (zc_pc && r.images.empty() && n > 0) {
                            const int sys_full = (r.system_prefix_tokens >= 1024)
                                                     ? (r.system_prefix_tokens / 1024) * 1024
                                                     : 0;
                            if (sys_full >= 1024 && prev_pos < sys_full && j.pos >= sys_full) {
                                model.zc_publish_prefix(pre, r.prompt_ids, sys_full);
                            }
                            if (last && j.pos >= 1024) {
                                const int full_end = (j.pos / 1024) * 1024;
                                if (full_end != sys_full) model.zc_publish_prefix(pre, r.prompt_ids, full_end);
                            }
                        }
                    }
                    gave_priority = bypass;
                    if (last && r.max_tokens > 1)
                        remaining = min(remaining, r.max_tokens - 1);
                    const bool pressure = DecodeWindow::under_pressure(backlog - n, remaining);
                    const auto now = events.window_now();
                    window.after_chunk(pre != short_job, last, pressure, now);
                    if (!gave_priority)
                        cursor = last || (!pressure && !decoding.empty()) ? (pre + 1) % n_slots : pre;
                    if (last) {
                        if (j.pc_active) {
                            j.committed_tokens = r.prompt_ids;
                            j.prefill_done = true;
                            if (j.bp.capture_prompt_end) {
                                auto snap = model.capture_slot_prefix_snapshot(pre);
                                const uint64_t sb = snap.bytes();
                                slot_pc[(size_t)pre].record_checkpoint(j.committed_tokens, K > 0, sb, move(snap));
                            }
                        }
                        if (r.muse_vision) r.muse_vision->release();
                        const auto &row = rows.at(0);
                        const int first_tok = j.sampler.sample_from_topk(row.val, row.idx, row.count, r.sampling);
                        if (j.policy) {
                            j.policy->observe(r.prompt_ids.data(), r.prompt_ids.size());
                            j.policy->observe(first_tok);
                        }
                        send(pre, first_tok);
                        // send may have completed the job and released the borrowed request.
                        if (pre == short_job && slots[pre])
                            window.short_ready(backlog - n, slots[pre]->req.max_tokens - 1, now);
                    }
                } else if (decoding.empty()) {
                    // Consumers release output_mu before taking mu. Recheck under
                    // the queue lock to avoid missing a drain or cancellation.
                    unique_lock lock(mu);
                    wake.wait(lock, [&] {
                        if (done) return true;
                        for (int l = 0; l < cfg.max_concurrent; ++l) {
                            if (!slots[l]) {
                                if (!pending.empty()) return true;
                            } else if (slots[l]->cancelled || slots[l]->writable()) {
                                return true;
                            }
                        }
                        events.stalled();
                        return false;
                    });
                    continue;
                }
                // Single-active-slot turbo fast path: when only one slot is decoding, run the exact
                // 1-slot DFlash-2 Tree-15 + Coupled Gumbel-Max + Context-Copy + L0 Graph Replay +
                // async post-verify pipeline on that slot, switching seamlessly to batched verify as
                // soon as a second slot becomes ready to decode.
                bool handled_single_tree = false;
                if constexpr (requires(Device& m, MuseTreePlan& plan, vector<int>& argmax,
                                       vector<MuseGlimmerTopKRow>& tk) {
                    { m.can_spec_tree() } -> same_as<bool>;
                    { m.dflash_max_k() } -> same_as<int>;
                    { m.config().quant_format };
                    m.dflash_propose_tree_slot(0, 0, 0, 0, 0, SamplingParams{}, 1.0f, true, 0ULL, plan, 0.0f);
                    m.forward_argmax_tree_slot(0, plan, 0, argmax);
                    m.forward_topk_tree_slot(0, plan, 0, tk);
                    m.forward_topk_slot(0, vector<int32_t>{}, 0, true, tk);
                    m.post_verify_commit_slot(0, 0, (const int32_t*)nullptr, 0, false);
                }) {
                    if (decoding.size() == 1 && K > 0 && model.can_spec_tree()) {
                        const int i = decoding[0];
                        auto& j = *slots[i];
                        const auto& r = j.req;
                        const auto& sp = r.sampling;
                        const bool greedy = (sp.temperature <= 0.0f);
                        const bool force_serial = env_flag_on("XE_MUSE_DFLASH_SERIAL");
                        const int default_tw = (model.config().quant_format == MuseQuantFormat::EXL3_MUL1) ? 15 : 23;
                        const int tw_cfg = (int)env_int("XE_MUSE_TREE_WIDTH", default_tw, 0,
                                                        MuseGlimmerModel::kMaxVerify - 1);
                        const bool coupled_gumbel_req =
                            !greedy && (env_int("XE_MUSE_COUPLED_GUMBEL", 1, 0, 1) != 0);
                        const bool coupled_gumbel = coupled_gumbel_req && (tw_cfg > 0 || force_serial);
                        if ((tw_cfg > 0 || force_serial) && (greedy || coupled_gumbel)) {
                            const int anchor_tok = j.next;
                            const int anchor_pos = j.pos;
                            const int rem_toks = min(r.max_tokens - j.stats.completion_tokens - 1,
                                                     cfg.max_seq - anchor_pos - 2);
                            const int single_k_cap = adaptive ? min(model.dflash_max_k(), 15)
                                                              : min(K, model.dflash_max_k());
                            const uint64_t seed_key =
                                coupled_gumbel ? muse_splitmix64(sp.seed ^ 0x4d75736547756d62ULL) : 0ULL;

                            // 0. Context copy (skips DFlash-2 pass on repeated context spans).
                            vector<int32_t> copy_drafts;
                            if (!force_serial && j.policy && rem_toks > 0) {
                                j.policy->propose_copy(min(MuseGlimmerModel::kMaxVerify - 1, rem_toks), copy_drafts);
                            }

                            vector<int> emitted;
                            array<int32_t, MuseGlimmerModel::kMaxVerify> path{};
                            int n_commit = 0;
                            int drafted = 0;
                            int accepted = 0;
                            bool needs_compact = false;

                            if (!copy_drafts.empty()) {
                                const int ck = (int)copy_drafts.size();
                                vector<int32_t> v_toks;
                                v_toks.reserve((size_t)ck + 1);
                                v_toks.push_back(anchor_tok);
                                v_toks.insert(v_toks.end(), copy_drafts.begin(), copy_drafts.end());
                                model.forward_topk_slot(i, v_toks, anchor_pos, true, rows);
                                int bonus = -1;
                                bool rejected = false;
                                for (int d = 0; d < ck; ++d) {
                                    const auto& row = rows.at((size_t)d);
                                    const int y = greedy
                                        ? row.idx[0]
                                        : muse_sample_coupled_gumbel_topk(row.val, row.idx, row.count, sp,
                                                                          seed_key, anchor_pos + d);
                                    if (y == copy_drafts[(size_t)d]) {
                                        ++accepted;
                                    } else {
                                        bonus = y;
                                        rejected = true;
                                        break;
                                    }
                                }
                                if (!rejected) {
                                    const auto& row = rows.at((size_t)ck);
                                    bonus = greedy
                                        ? row.idx[0]
                                        : muse_sample_coupled_gumbel_topk(row.val, row.idx, row.count, sp,
                                                                          seed_key, anchor_pos + ck);
                                }
                                if (j.policy) j.policy->on_copy_round(ck, accepted);
                                n_commit = clamp_spec_accepted_tokens(copy_drafts.data(), accepted, bonus,
                                                                      j.stats.completion_tokens, r.max_tokens,
                                                                      r.stop_on_eos, eos);
                                for (int d = 0; d < n_commit; ++d) {
                                    path[(size_t)d] = d;
                                    emitted.push_back(d < accepted ? copy_drafts[(size_t)d] : bonus);
                                }
                                drafted = ck;
                            } else {
                                const int k_eff = (force_serial || rem_toks <= 0)
                                    ? 0
                                    : j.backoff.choose_k(min(single_k_cap, rem_toks));
                                const int tw = min({tw_cfg, MuseGlimmerModel::kMaxVerify - 1, max(0, rem_toks)});
                                MuseTreePlan plan;
                                int n_nodes = 0;
                                if (k_eff > 0 && tw > 0) {
                                    const float tree_temp = (float)env_double("XE_MUSE_TREE_TEMP", 1.0, 0.05, 10.0);
                                    const float tree_slope = (float)env_double("XE_MUSE_TREE_SLOPE", 0.0, -1.0, 1.0);
                                    const bool use_tree_noise = (env_int("XE_MUSE_TREE_NOISE", 1, 0, 1) != 0);
                                    n_nodes = model.dflash_propose_tree_slot(
                                        i, anchor_tok, anchor_pos, k_eff, tw, sp,
                                        tree_temp, use_tree_noise, seed_key, plan, tree_slope);
                                }
                                if (n_nodes > 1) {
                                    MuseTreeVerifyResult vr;
                                    if (greedy) {
                                        vector<int> t_argmax;
                                        model.forward_argmax_tree_slot(i, plan, anchor_pos, t_argmax);
                                        vr = muse_verify_tree_walk(plan, anchor_pos, [&](int node, int) {
                                            return t_argmax[(size_t)node];
                                        });
                                    } else {
                                        model.forward_topk_tree_slot(i, plan, anchor_pos, rows);
                                        vr = muse_verify_tree_walk(plan, anchor_pos, [&](int node, int abs_pos) {
                                            const auto& row = rows[(size_t)node];
                                            return muse_sample_coupled_gumbel_topk(row.val, row.idx, row.count,
                                                                                   sp, seed_key, abs_pos);
                                        });
                                    }
                                    j.backoff.on_round(k_eff, vr.n_acc);
                                    n_commit = clamp_spec_accepted_tokens(vr.accepted_tokens.data(), vr.n_acc, vr.bonus,
                                                                          j.stats.completion_tokens, r.max_tokens,
                                                                          r.stop_on_eos, eos);
                                    for (int d = 0; d < n_commit; ++d) {
                                        path[(size_t)d] = vr.path[(size_t)d];
                                        emitted.push_back(d < vr.n_acc ? vr.accepted_tokens[(size_t)d] : vr.bonus);
                                    }
                                    needs_compact = vr.needs_compact(n_commit);
                                    drafted = n_nodes - 1;
                                    accepted = vr.n_acc;
                                } else {
                                    if (!force_serial && j.backoff.blocked()) j.backoff.tick();
                                    model.forward_topk_slot(i, {anchor_tok}, anchor_pos, false, rows);
                                    const auto& row = rows.at(0);
                                    const int tok = greedy
                                        ? row.idx[0]
                                        : muse_sample_coupled_gumbel_topk(row.val, row.idx, row.count,
                                                                          sp, seed_key, anchor_pos);
                                    path[0] = 0;
                                    n_commit = 1;
                                    emitted.push_back(tok);
                                }
                            }

                            if (n_commit < 1 || n_commit > MuseGlimmerModel::kMaxVerify)
                                throw runtime_error("invalid single-slot tree commit");
                            j.stats.spec_drafted += drafted;
                            j.stats.spec_accepted += accepted;
                            j.stats.spec_rounds += (drafted > 0);
                            j.pos += n_commit;
                            for (int t = 0; t < n_commit && slots[i]; ++t) {
                                send(i, emitted[(size_t)t]);
                            }
                            if (slots[i]) {
                                model.post_verify_commit_slot(i, anchor_pos, path.data(), n_commit, needs_compact);
                                if (j.policy) j.policy->observe(emitted.data(), (size_t)n_commit);
                                if (j.pc_active) {
                                    j.committed_tokens.push_back(anchor_tok);
                                    for (int t = 0; t + 1 < n_commit; ++t)
                                        j.committed_tokens.push_back(emitted[(size_t)t]);
                                }
                            }
                            handled_single_tree = true;
                        }
                    }
                }
                if (handled_single_tree) continue;

                vector<Model::Proposal> proposals;
                for (int i : decoding) {
                    auto &j = *slots[i];
                    auto &r = j.req;
                    int k = j.depth(decoding.size(), K, adaptive);
                    j.drafts.clear();
                    j.ids.clear();
                    j.probs.clear();
                    spans.push_back({i, j.pos, k + 1});
                    if (k) {
                        bool sample = r.sampling.temperature > 0;
                        proposals.push_back({spans.back(), j.next, sample ? &r.sampling : nullptr,
                                             sample ? &j.sampler : nullptr, &j.drafts,
                                             sample ? &j.ids : nullptr, sample ? &j.probs : nullptr});
                    } else if (j.backoff.blocked())
                        j.backoff.tick();
                }

                model.propose_batch(proposals);
                for (int i : decoding) {
                    auto &j = *slots[i];
                    input.push_back(j.next);
                    input.insert(input.end(), j.drafts.begin(), j.drafts.end());
                }
                if (!input.empty()) {
                    if constexpr (requires { model.zc_prepare_slot_write(0, 0, 0); }) {
                        if (model.kv_zc_enabled()) {
                            for (const auto& span : spans)
                                model.zc_prepare_slot_write(span.slot, span.position, span.position + span.rows);
                        }
                    }
                    model.layout(spans);
                    model.forward_topk(input, 0, nullptr, true, rows);
                    vector<int> counts;
                    int off = 0;
                    for (auto span : spans) {
                        const int i = span.slot;
                        auto &j = *slots[i];
                        const auto &r = j.req;
                        const auto &sp = r.sampling;
                        int k = span.rows - 1, accepted = 0, bonus = -1;
                        for (; accepted < k; accepted++) {
                            const auto &row = rows.at(off + accepted);
                            if (sp.temperature <= 0) {
                                if (row.idx[0] != j.drafts[accepted]) {
                                    bonus = row.idx[0];
                                    break;
                                }
                            } else if (!j.sampler.verify_draft_token_dist_topk(
                                           row.val, row.idx, row.count, j.drafts.at(accepted),
                                           j.ids.at(accepted).data(), j.probs.at(accepted).data(),
                                           (int)j.ids.at(accepted).size(), sp, bonus))
                                break;
                        }
                        if (accepted == k) {
                            const auto &row = rows.at(off + k);
                            bonus = j.sampler.sample_from_topk(row.val, row.idx, row.count, sp);
                        }
                        j.observe(k, accepted);
                        int count = clamp_spec_accepted_tokens(j.drafts.data(), accepted, bonus,
                                                               j.stats.completion_tokens, r.max_tokens,
                                                               r.stop_on_eos, eos);
                        if (count < 1 || count > span.rows)
                            throw runtime_error("invalid commit");
                        counts.push_back(count);
                        j.stats.spec_drafted += k;
                        j.stats.spec_accepted += accepted;
                        j.stats.spec_rounds += k > 0;
                        j.stats.spec_batched_steps += k > 0 && proposals.size() > 1;
                        j.pos += count;
                        off += span.rows;
                        for (int t = 0; t < count && slots[i]; t++) {
                            int token = t < accepted ? j.drafts[t] : bonus;
                            if (j.policy) j.policy->observe(token);
                            send(i, token);
                        }
                        // Never retain an ended or disconnected request's assistant history.
                        if (!slots[i]) counts.back() = 0;
                    }
                    model.commit_batch(counts);
                    size_t start = 0;
                    for (size_t n = 0; n < spans.size(); ++n) {
                        auto& job = slots[spans[n].slot];
                        if (job && job->pc_active)
                            job->committed_tokens.insert(job->committed_tokens.end(),
                                                         input.begin() + start,
                                                         input.begin() + start + counts[n]);
                        start += spans[n].rows;
                    }
                }
            } catch (...) {
                // A failed shared GPU operation invalidates the device state. Fail closed.
                lock_guard lock(mu);
                try {
                    throw;
                } catch (const std::exception& e) {
                    fail_all(e.what());
                } catch (...) {
                    fail_all("unknown Muse worker failure");
                }
                break;
            }
        }
    });
    auto shutdown = [&] {
        {
            lock_guard lock(mu);
            done = true;
        }
        wake.notify_one();
        gpu.join();
    };
    auto submit = [&](const GenerateRequest &r, TokenCallback cb) {
        const auto &s = r.sampling;
        if (s.repetition_guard || s.max_generation_seconds > 0)
            throw invalid_argument("Muse batching does not support repetition_guard or max_generation_seconds");
        if (r.structured || s.has_penalties() || s.reports_logprobs() || s.suppressed_token_id >= 0 ||
            (s.temperature > 0 && (s.top_k <= 0 || s.top_k > 64)) || r.prompt_ids.empty() ||
            r.thinking_budget.enabled() || (r.images.empty() != (r.muse_vision == nullptr)) || r.max_tokens < 1 ||
            r.prompt_ids.size() + r.max_tokens > size_t(cfg.max_seq))
            throw runtime_error("Muse batching: greedy or top_k 1..64 required");
        auto j = make_shared<Job>(r, K);
        auto queue_event = [&](bool cancel) {
            lock_guard lock(mu);
            if (cancel) {
                events.cancelled();
                auto it = find(pending.begin(), pending.end(), j);
                if (it != pending.end()) {
                    pending.erase(it);
                    j->finish();
                }
            }
            wake.notify_one();
        };
        {
            lock_guard lock(mu);
            if (done || pending.size() >= max_pending)
                throw runtime_error("scheduler unavailable");
            pending.push_back(j);
            events.pending_pushed();
        }
        wake.notify_one();
        return j->consume(move(cb), queue_event);
    };
    int rc;
    try {
        rc = serve(submit);
    } catch (...) {
        shutdown();
        throw;
    }
    shutdown();
    return rc;
}
} // namespace xe2::muse_batch
