// SPDX-License-Identifier: Apache-2.0

#pragma once

// One GPU worker owns the model. HTTP threads own their callbacks and drain bounded queues.
#include "muse_batch_single_turbo.hpp"
#include "muse_batch_state.hpp"
#include "qwen4_adaptive_k.hpp" // Qwen4AdaptiveK + Qwen4VerifyCost (XE_MUSE_ADAPTIVE_K)
#include "muse_verify_cost.hpp" // MuseVerifyCost: runtime-sized cost model (XE_MUSE_JOINT_ADMIT)

namespace xe2::muse_batch {
// The caller owns the server lifetime. All HTTP workers finish before serve returns.
template<class Device, class Serve, class Events = NoEvents>
int run(Device& model, const HttpServerConfig& cfg, const std::set<int>& eos,
        int K, bool adaptive, Serve&& serve, const Events& events = {},
        const PrefixCacheOptions& pc_opt = {},
        const RamBatchConfig& ram_cfg = {}) {
    if (cfg.max_concurrent < 2 || cfg.max_concurrent > 32 || K < 0 || K > 15 ||
        (adaptive && K == 0) || (!adaptive && K > 0 && (1 + K) * cfg.max_concurrent > 64))
        throw invalid_argument("invalid Muse slot or draft budget");
    const int n_slots = cfg.max_concurrent;
    const bool zc_pc = (pc_opt.enabled || (ram_cfg.ram_cache && ram_cfg.ram_cache->enabled())) && model.kv_zc_enabled();
    const bool ram_cache_on = HasMuseRamOps<Device> && !zc_pc && ram_cfg.ram_cache != nullptr && ram_cfg.ram_cache->enabled();
    const bool parking_on = HasMuseRamOps<Device> && !zc_pc && ram_cfg.enable_parking;
    const bool lineage_pc = !zc_pc && !ram_cache_on && !parking_on && pc_opt.enabled;
    const bool track_ram_tokens = ram_cache_on || parking_on;
    const size_t max_pending = parking_on ? max<size_t>(16, ram_cfg.max_queue) : size_t(max(16, n_slots * 2));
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
    // XE_MUSE_ADAPTIVE_K: machine-level verify-cost model + per-step adaptive-K policy.
    // Owned by the single GPU worker thread; read by depth() on that same thread.
    const bool adaptive_k = muse_adaptive_k_enabled();
    // XE_MUSE_JOINT_ADMIT=1 (requires adaptive_k): one batched ratio-optimal depth decision
    // across all slots per step (choose_joint) instead of the per-slot choose() (which is
    // bypassed at C>1). The cost model is runtime-sized to the deployment's max M so its
    // observe() keeps the C=4 samples (m_ver up to n_slots*(K+1)) the shared model drops.
    const bool joint_admit = adaptive_k && muse_joint_admit_enabled();
    const int cost_max_m = max(16, n_slots * (K + 1));
    MuseVerifyCost verify_cost(2, cost_max_m); // TP2 prior; sized to the deployment's max M
    Qwen4AdaptiveK adaptive_policy;
    // Confidence-handling levers (Muse-only; both default to the validated behaviour):
    //   XE_MUSE_ADAPTIVE_K_CONF_W=<0..1>  down-weight self-confidence in the blend (default 0.45)
    //   XE_MUSE_ADAPTIVE_K_CALIB=1        conservative logistic recalibration of conf (default off)
    // Applied once at construction; the policy is owned by this worker thread.
    if (const char* w = getenv("XE_MUSE_ADAPTIVE_K_CONF_W")) {
        try { adaptive_policy.set_conf_weight(std::stod(w)); } catch (...) {}
    }
    if (const char* c = getenv("XE_MUSE_ADAPTIVE_K_CALIB")) {
        adaptive_policy.set_calibrate(c[0] == '1');
    }
    // XE_MUSE_ADAPTIVE_K_TELEMETRY: opt-in per-step diagnostic. Owned by the GPU worker
    // thread (the only writer). nullptr when telemetry is off, so the hot path pays one
    // null check per step and nothing else.
    const char* const telemetry_path = muse_adaptive_k_telemetry_path();
    FILE* telemetry = nullptr;
    uint64_t telemetry_step = 0;
    if (telemetry_path != nullptr) {
        telemetry = fopen(telemetry_path, "a");
        if (telemetry != nullptr) {
            fprintf(telemetry, "# step,slot,k,accepted,m_ver,conf_accepted_pairs\n");
            fflush(telemetry); // line-buffered visibility: analysis reads this live
        }
    }
    thread gpu([&] {
        vector<shared_ptr<Job>> slots(n_slots);
        vector<SlotMeta> meta((size_t)n_slots);
        deque<shared_ptr<Job>> parked;
        uint64_t slot_tick = 0;
        bool prefer_parked = true;
        RamSlotManager<Device, Events> ram_mgr{
            model, ram_cfg, events, slots, meta, parked, pending,
            n_slots, K, ram_cache_on, parking_on
        };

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
            for (auto& pj : parked) {
                pj->parked_snap.reset();
                pj->cache_donor.reset();
                pj->finish(message);
            }
            parked.clear();
            for (auto& j : pending) j->finish(message);
            pending.clear();
        };
        auto capture_to_cache = [&](int slot_idx, Job& j, int len) { ram_mgr.capture_to_cache(slot_idx, j, len); };
        auto park_slot = [&](int slot_idx) -> bool { return ram_mgr.park_slot(slot_idx); };
        auto unpark_into = [&](int slot_idx, shared_ptr<Job> j) { ram_mgr.unpark_into(slot_idx, std::move(j)); };
        auto pick_lru_free_slot = [&]() -> int { return ram_mgr.pick_lru_free_slot(); };
        auto admit_ram_job = [&](shared_ptr<Job> j) { ram_mgr.admit_ram_job(std::move(j)); };
        auto send = [&](int i, int token, shared_ptr<Job>* completed_clean = nullptr) {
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
                if (stop && !j.cancelled && completed_clean) *completed_clean = slots[i];
                complete(i);
                return;
            }
            if (j.stats.completion_tokens >= r.max_tokens || j.pos >= cfg.max_seq) {
                j.stats.finish_reason = "length";
                if (completed_clean) *completed_clean = slots[i];
                complete(i);
            }
        };
        int cursor = 0;
        bool gave_priority = false;
        DecodeWindow window;
        for (;;) {
            if (parking_on) {
                for (auto it = parked.begin(); it != parked.end();) {
                    if ((*it)->cancelled) {
                        auto pj = std::move(*it);
                        it = parked.erase(it);
                        pj->parked_snap.reset();
                        pj->cache_donor.reset();
                        pj->finish();
                    } else {
                        ++it;
                    }
                }
            }
            auto next_writable_parked = [&]() -> deque<shared_ptr<Job>>::iterator {
                for (auto it = parked.begin(); it != parked.end(); ++it) {
                    if ((*it)->writable()) return it;
                }
                return parked.end();
            };
            vector<shared_ptr<Job>> ram_to_admit;
            {
                unique_lock lock(mu);
                if (none_of(begin(slots), end(slots), [](const auto &j) { return bool(j); }) &&
                    (!parking_on || next_writable_parked() == parked.end())) {
                    wake.wait(lock, [&] {
                        if (done || !pending.empty()) return true;
                        for (const auto& pj : parked) {
                            if (pj->cancelled || pj->writable()) return true;
                        }
                        return false;
                    });
                }
                if (done) {
                    fail_all("scheduler stopped");
                    break;
                }
                if (ram_cache_on || parking_on) {
                    int free_cnt = 0;
                    for (int l = 0; l < n_slots; ++l) if (!slots[l]) ++free_cnt;
                    int want_pending = 0;
                    int wp_cnt = 0;
                    for (const auto& pj : parked) if (!pj->cancelled && pj->writable()) ++wp_cnt;
                    if (wp_cnt == 0) {
                        want_pending = min(free_cnt, (int)pending.size());
                    } else if (!pending.empty() && free_cnt > 0) {
                        int rem = free_cnt, p_avail = (int)pending.size(), w_avail = wp_cnt;
                        bool turn_parked = prefer_parked;
                        while (rem > 0 && (p_avail > 0 || w_avail > 0)) {
                            if (turn_parked && w_avail > 0) { --w_avail; --rem; }
                            else if (p_avail > 0) { ++want_pending; --p_avail; --rem; }
                            else { --w_avail; --rem; }
                            turn_parked = !turn_parked;
                        }
                    }
                    for (int k = 0; k < want_pending; ++k) {
                        ram_to_admit.push_back(std::move(pending.front()));
                        pending.pop_front();
                    }
                } else {
                    while (!pending.empty()) {
                        const auto& next_req = pending.front()->req;
                        int best = -1;
                        int best_hit = -1;
                        int best_held = INT_MAX;
                        const bool has_vis = !next_req.images.empty();
                        const vector<int>* next_key = !has_vis ? &next_req.prompt_ids
                            : (next_req.muse_vision &&
                               next_req.muse_vision->cache_key.size() == next_req.prompt_ids.size())
                                  ? &next_req.muse_vision->cache_key
                                  : nullptr;
                        for (int l = 0; l < n_slots; l++) {
                            if (slots[l]) continue;
                            if (!lineage_pc) {
                                best = l;
                                break;
                            }
                            const int hit = next_key ? slot_pc[(size_t)l].reusable_len(*next_key, K > 0) : 0;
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
            }
            try {
                if (ram_cache_on || parking_on) {
                    size_t admit_idx = 0;
                    while (true) {
                        int free_s = pick_lru_free_slot();
                        if (free_s < 0) break;
                        auto pit = next_writable_parked();
                        const bool has_p = (pit != parked.end());
                        const bool has_n = (admit_idx < ram_to_admit.size());
                        if (!has_p && !has_n) break;
                        if (has_p && (!has_n || prefer_parked)) {
                            auto pj = std::move(*pit);
                            parked.erase(pit);
                            unpark_into(free_s, std::move(pj));
                            prefer_parked = false;
                        } else {
                            admit_ram_job(std::move(ram_to_admit[admit_idx++]));
                            prefer_parked = true;
                        }
                    }
                    if (admit_idx < ram_to_admit.size()) {
                        lock_guard lock(mu);
                        for (size_t k = ram_to_admit.size(); k-- > admit_idx;) pending.push_front(std::move(ram_to_admit[k]));
                    }
                    if (parking_on) {
                        bool has_waiter = (next_writable_parked() != parked.end());
                        if (!has_waiter) {
                            lock_guard lock(mu);
                            has_waiter = !pending.empty();
                        }
                        if (has_waiter && pick_lru_free_slot() < 0) {
                            int stalled_victim = -1, slice_victim = -1;
                            double best_age_ms = -1.0;
                            const auto now = events.window_now();
                            for (int s = 0; s < n_slots; ++s) {
                                if (!slots[s] || !slots[s]->prefill_done) continue;
                                auto& j = *slots[s];
                                if (!j.writable()) { stalled_victim = s; break; }
                                const double age_ms = chrono::duration<double, milli>(now - j.slice_start).count();
                                const bool slice_due = (j.slice_tokens >= ram_cfg.park_slice_tokens) ||
                                                       (j.slice_tokens > 0 && age_ms >= ram_cfg.park_slice_ms);
                                if (slice_due && age_ms > best_age_ms) {
                                    best_age_ms = age_ms;
                                    slice_victim = s;
                                }
                            }
                            const int victim = (stalled_victim >= 0) ? stalled_victim : slice_victim;
                            if (victim >= 0 && park_slot(victim)) continue;
                        }
                    }
                }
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
                        meta[(size_t)i].valid = false;
                        complete(i);
                        continue;
                    }
                    if (j.pos < (int)j.req.prompt_ids.size()) {
                        const int size = int(j.req.prompt_ids.size());
                        const int reused = j.pc_checked ? 0 : max(j.admission_reuse, j.stats.cached_tokens);
                        backlog += size - max(j.pos, reused);
                        if (pre < 0)
                            pre = i;
                        const bool needs_vis_encode =
                            j.encoding() && (!j.req.muse_vision || j.req.muse_vision->needs_encode_after(reused));
                        if (short_job < 0 && size - reused <= model.chunk_limit() &&
                            (!needs_vis_encode || (j.req.images.size() == 1 && j.req.images[0].num_tokens <= 512)))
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
                                j.publish_progress(j.pos, 0);
                            }
                        }
                    }
                    int n = 0;
                    const int prev_pos = j.pos;
                    const bool has_vis = !r.images.empty();
                    const vector<int>* cache_key = !has_vis ? &r.prompt_ids
                        : (r.muse_vision && r.muse_vision->cache_key.size() == r.prompt_ids.size())
                              ? &r.muse_vision->cache_key
                              : nullptr;
                    if (!j.pc_checked) {
                        j.pc_checked = true;
                        j.plan = plan_prefill(r.prompt_ids, r.system_prefix_tokens,
                                              pc_opt.think_open_id, pc_opt.assistant_id,
                                              strict_prefix_replay_enabled());
                        auto cuts_image = [&](int p) {
                            if (muse_pos_cuts_image(j.image_tags, p)) return true;
                            if (r.muse_vision) {
                                for (const auto& sp : r.muse_vision->context.spans) {
                                    if (sp.prompt_pos < p && p < sp.prompt_pos + sp.num_tokens) return true;
                                }
                            }
                            return false;
                        };
                        if (!j.image_tags.empty() || (r.muse_vision && !r.muse_vision->context.spans.empty())) {
                            erase_if(j.plan.ends, cuts_image);
                            if (cuts_image(j.plan.bp.system_pos)) j.plan.bp.system_pos = 0;
                            if (cuts_image(j.plan.bp.history_think_pos)) j.plan.bp.history_think_pos = 0;
                            if (cuts_image(j.plan.bp.pre_think_pos)) j.plan.bp.pre_think_pos = 0;
                        }
                        if (!cache_key) {
                            slot_pc[(size_t)pre].invalidate_all();
                            if (lineage_pc) model.reset_slot_kv(pre);
                            j.pc_active = false;
                        } else if (lineage_pc) {
                            Model::StagePrefixSnap snap;
                            auto m = slot_pc[(size_t)pre].match_and_prepare(*cache_key, K > 0, &snap,
                                [&](int len) { return j.plan.can_resume(len); });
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
                            if (has_vis && j.pos > 0 && !r.muse_vision->skip_cached_prefix(j.pos)) {
                                // Fail closed if a cached prefix boundary ever landed inside an image span.
                                slot_pc[(size_t)pre].invalidate_all();
                                model.reset_slot_kv(pre);
                                j.pos = 0;
                                j.stats.prefix_result = PrefixCacheResult::Miss;
                            }
                            j.pc_active = true;
                            j.stats.cached_tokens = j.pos;
                            report_cache_read_tokens(r, j.pos);
                        }
                        j.publish_progress(j.pos, 0);
                        j.save_checkpoints = j.pc_active && slot_pc[(size_t)pre].max_bytes() > 0;
                        j.segment_start = j.pos;
                    }
                    // A vision turn consumes no prompt rows. Recompute the same plan on
                    // the next turn, since other decoders may start or finish meanwhile.
                    const int limit = model.chunk_limit();
                    int segment_end = int(r.prompt_ids.size());
                    int next_bp = 0;
                    int upcoming_bp = 0;
                    bool need_df_full = false;
                    if (ram_cache_on) {
                        n = prefill_rows(limit, j.pos, int(r.prompt_ids.size()) - j.pos, !decoding.empty());
                        next_bp = muse_next_breakpoint(j.bp, j.pos, (int)r.prompt_ids.size());
                        if (next_bp > 0 && j.pos + n > next_bp) n = next_bp - j.pos;
                        upcoming_bp = (j.bp.system_pos > j.pos) ? j.bp.system_pos
                                    : (j.bp.history_think_pos > j.pos) ? j.bp.history_think_pos
                                    : (j.bp.pre_think_pos > j.pos) ? j.bp.pre_think_pos : 0;
                        need_df_full = (upcoming_bp > 0) && (j.pos + n > upcoming_bp - 4096);
                    } else {
                        const auto& ends = j.plan.ends;
                        const auto next = upper_bound(ends.begin(), ends.end(), j.pos);
                        segment_end = next == ends.end() ? int(r.prompt_ids.size()) : *next;
                        next_bp = j.plan.next_checkpoint(j.pos);
                        upcoming_bp = next_bp;
                        n = prefill_rows(limit, j.pos - j.segment_start,
                                         segment_end - j.pos, !decoding.empty());
                        need_df_full = j.save_checkpoints && next_bp > 0 && j.pos + n > next_bp - 4096;
                    }
                    if (r.muse_vision && r.muse_vision->needs_image(j.pos + n)) {
                        n = 0;
                        if (!r.muse_vision->deferred.empty()) {
                            try {
                                r.muse_vision->prepare_next();
                            } catch (const std::exception& e) {
                                complete(pre, e.what());
                                continue;
                            }
                        }
                        r.muse_vision->advance();
                        if (r.muse_vision->deferred.empty()) r.muse_vision->attach_cached();
                    } else {
                        bool did_multi_prefill = false;
                        if constexpr (HasMultiPrefill<Device>) {
                            if (!zc_pc && !lineage_pc && r.images.empty() && n < limit) {
                                struct PackedItem {
                                    int slot;
                                    int pos;
                                    int n;
                                    int segment_end;
                                    int next_bp;
                                    int upcoming_bp;
                                    bool need_df_full;
                                };
                                vector<PackedItem> packed;
                                packed.push_back({pre, j.pos, n, segment_end, next_bp, upcoming_bp, need_df_full});
                                vector<Model::PrefillSpanReq> reqs;
                                reqs.push_back({{pre, j.pos, n}, (int)r.prompt_ids.size(), false, ram_cache_on ? upcoming_bp : -1});
                                vector<int> all_ids(r.prompt_ids.begin() + j.pos, r.prompt_ids.begin() + j.pos + n);
                                int packed_rows = n;
                                const int pack_cap = (!decoding.empty() && limit >= 4096) ? 2048 : limit;
                                for (int a = 1; a < n_slots && packed_rows < pack_cap; ++a) {
                                    const int cs = (pre + a) % n_slots;
                                    if (!slots[cs]) continue;
                                    auto& cj = *slots[cs];
                                    auto& cr = cj.req;
                                    if (cj.cancelled || cj.pos >= (int)cr.prompt_ids.size() || !cr.images.empty() || cj.encoding()) continue;
                                    if (!cj.pc_checked) {
                                        cj.pc_checked = true;
                                        if (!ram_cache_on) {
                                            cj.plan = plan_prefill(cr.prompt_ids, cr.system_prefix_tokens,
                                                                   pc_opt.think_open_id, pc_opt.assistant_id,
                                                                   strict_prefix_replay_enabled());
                                            cj.segment_start = cj.pos;
                                        }
                                    }
                                    int c_seg_end = (int)cr.prompt_ids.size();
                                    int cn = min(pack_cap - packed_rows, (int)cr.prompt_ids.size() - cj.pos);
                                    int c_next_bp = 0;
                                    if (ram_cache_on) {
                                        c_next_bp = muse_next_breakpoint(cj.bp, cj.pos, (int)cr.prompt_ids.size());
                                        if (c_next_bp > 0 && cj.pos + cn > c_next_bp) cn = c_next_bp - cj.pos;
                                    } else {
                                        const auto& c_ends = cj.plan.ends;
                                        const auto c_next = upper_bound(c_ends.begin(), c_ends.end(), cj.pos);
                                        c_seg_end = c_next == c_ends.end() ? (int)cr.prompt_ids.size() : *c_next;
                                        cn = min(cn, c_seg_end - cj.pos);
                                    }
                                    if (cn <= 0) continue;
                                    if (model.config().quant_format == MuseQuantFormat::EXL3_MUL1) {
                                        // Keep this slot's own chunk boundary. Taking only the free rows
                                        // can change the projection path of both this chunk and its tail.
                                        int solo = prefill_rows(limit, ram_cache_on ? cj.pos : cj.pos - cj.segment_start,
                                                                c_seg_end - cj.pos, !decoding.empty());
                                        if (ram_cache_on && c_next_bp > 0) solo = min(solo, c_next_bp - cj.pos);
                                        if (cn != solo || !muse_exl3_prefill_compatible(n, cn, packed_rows + cn, model.tp2()))
                                            continue;
                                    }
                                    if (!cj.started) {
                                        cj.started = true;
                                        if (cr.on_start) cr.on_start();
                                        cj.start = Clock::now();
                                        cj.stats.prompt_tokens = cr.prompt_ids.size();
                                        cj.publish_progress(cj.pos, 0);
                                    }
                                    const int c_up_bp = (cj.bp.system_pos > cj.pos) ? cj.bp.system_pos
                                                      : (cj.bp.history_think_pos > cj.pos) ? cj.bp.history_think_pos
                                                      : (cj.bp.pre_think_pos > cj.pos) ? cj.bp.pre_think_pos : 0;
                                    const bool c_df_full = (c_up_bp > 0) && (cj.pos + cn > c_up_bp - 4096);
                                    packed.push_back({cs, cj.pos, cn, c_seg_end, c_next_bp, c_up_bp, c_df_full});
                                    reqs.push_back({{cs, cj.pos, cn}, (int)cr.prompt_ids.size(), false, ram_cache_on ? c_up_bp : -1});
                                    all_ids.insert(all_ids.end(), cr.prompt_ids.begin() + cj.pos, cr.prompt_ids.begin() + cj.pos + cn);
                                    packed_rows += cn;
                                }
                                if (packed.size() >= 2) {
                                    vector<MuseGlimmerTopKRow> fin_rows;
                                    vector<int> fin_indices;
                                    model.prefill_batch_multi(reqs, all_ids, fin_rows, fin_indices);
                                    const auto now = events.window_now();
                                    bool any_last = false;
                                    int total_packed_n = 0;
                                    for (size_t pk_i = 0; pk_i < packed.size(); ++pk_i) {
                                        const auto& pk = packed[pk_i];
                                        auto& pj = *slots[pk.slot];
                                        auto& pr = pj.req;
                                        if (track_ram_tokens) {
                                            pj.committed_tokens.insert(pj.committed_tokens.end(),
                                                                       pr.prompt_ids.begin() + pk.pos,
                                                                       pr.prompt_ids.begin() + pk.pos + pk.n);
                                        }
                                        pj.pos += pk.n;
                                        pj.stats.prefill_tokens += pk.n;
                                        pj.publish_progress(pj.pos, (int64_t)std::llround(since(pj.start)));
                                        total_packed_n += pk.n;
                                        if (!ram_cache_on && pj.pos == pk.segment_end) pj.segment_start = pj.pos;
                                        if (pk.next_bp > 0 && ram_cache_on && pj.pos == pk.next_bp) capture_to_cache(pk.slot, pj, pj.pos);
                                        if (pj.pos == (int)pr.prompt_ids.size()) {
                                            any_last = true;
                                            pj.prefill_done = true;
                                            pj.slice_tokens = 0;
                                            pj.slice_start = now;
                                            if (ram_cache_on && pj.bp.capture_prompt_end) capture_to_cache(pk.slot, pj, pj.pos);
                                        }
                                    }
                                    for (size_t fi = 0; fi < fin_indices.size(); ++fi) {
                                        const int pk_idx = fin_indices[fi];
                                        const int s_idx = packed[(size_t)pk_idx].slot;
                                        auto& pj = *slots[s_idx];
                                        const auto& row = fin_rows.at(fi);
                                        shared_ptr<Job> done_job;
                                        const int first_tok = pj.sampler.sample_from_topk(row.val, row.idx, row.count, pj.req.sampling);
                                        if (pj.spec_policy_on) pj.spec_policy.observe(first_tok);
                                        send(s_idx, first_tok, &done_job);
                                        if (ram_cache_on && done_job) {
                                            meta[(size_t)s_idx].tokens = done_job->committed_tokens;
                                            meta[(size_t)s_idx].image_tags = muse_slice_image_tags(done_job->image_tags, done_job->pos);
                                            meta[(size_t)s_idx].valid = true;
                                            meta[(size_t)s_idx].lru_tick = ++slot_tick;
                                            capture_to_cache(s_idx, *done_job, done_job->pos);
                                        }
                                    }
                                    const bool pressure = DecodeWindow::under_pressure(backlog - total_packed_n, remaining);
                                    window.after_chunk(pre != short_job, any_last, pressure, now);
                                    gave_priority = false;
                                    cursor = (packed.back().slot + 1) % n_slots;
                                    did_multi_prefill = true;
                                }
                            }
                        }
                        if (did_multi_prefill) continue;
                        vector<int> ids(r.prompt_ids.begin() + j.pos, r.prompt_ids.begin() + j.pos + n);
                        if constexpr (HasDFlashTargetPrefill<Device>) {
                            model.prefill_batch({pre, j.pos, n}, ids, r.prompt_ids.size(), rows,
                                                r.muse_vision ? &r.muse_vision->context : nullptr,
                                                need_df_full && j.pc_active, ram_cache_on ? upcoming_bp : -1);
                        } else if (need_df_full) {
                            model.prefill_batch({pre, j.pos, n}, ids, r.prompt_ids.size(), rows,
                                                r.muse_vision ? &r.muse_vision->context : nullptr, true);
                        } else {
                            model.prefill_batch({pre, j.pos, n}, ids, r.prompt_ids.size(), rows,
                                                r.muse_vision ? &r.muse_vision->context : nullptr);
                        }
                        j.pos += n;
                        if (r.muse_vision) r.muse_vision->retire_through(j.pos);
                        j.stats.prefill_tokens += n;
                        j.publish_progress(j.pos, (int64_t)std::llround(since(j.start)));
                        if (track_ram_tokens) {
                            j.committed_tokens.insert(j.committed_tokens.end(), ids.begin(), ids.end());
                        }
                        if (!ram_cache_on && j.pos == segment_end) j.segment_start = j.pos;
                        if (j.save_checkpoints && j.pos == next_bp) {
                            auto snap = model.capture_slot_prefix_snapshot(pre);
                            const uint64_t sb = snap.bytes();
                            slot_pc[(size_t)pre].record_checkpoint(
                                vector<int>(cache_key->begin(), cache_key->begin() + j.pos),
                                K > 0, sb, move(snap));
                        } else if (ram_cache_on && next_bp > 0 && j.pos == next_bp) {
                            capture_to_cache(pre, j, j.pos);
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
                        j.prefill_done = true;
                        j.slice_tokens = 0;
                        j.slice_start = now;
                        if (j.pc_active) {
                            j.committed_tokens = *cache_key;
                            if (j.save_checkpoints && j.plan.bp.capture_prompt_end) {
                                auto snap = model.capture_slot_prefix_snapshot(pre);
                                const uint64_t sb = snap.bytes();
                                slot_pc[(size_t)pre].record_checkpoint(j.committed_tokens, K > 0, sb, move(snap));
                            }
                        } else if (ram_cache_on && j.bp.capture_prompt_end) {
                            capture_to_cache(pre, j, j.pos);
                        }
                        if (r.muse_vision) r.muse_vision->release();
                        const auto &row = rows.at(0);
                        shared_ptr<Job> done_job;
                        const int first_tok = j.sampler.sample_from_topk(row.val, row.idx, row.count, r.sampling);
                        if (j.spec_policy_on) j.spec_policy.observe(first_tok);
                        send(pre, first_tok, &done_job);
                        if (ram_cache_on && done_job) {
                            meta[(size_t)pre].tokens = done_job->committed_tokens;
                            meta[(size_t)pre].image_tags = muse_slice_image_tags(done_job->image_tags, done_job->pos);
                            meta[(size_t)pre].valid = true;
                            meta[(size_t)pre].lru_tick = ++slot_tick;
                            capture_to_cache(pre, *done_job, done_job->pos);
                        }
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
                        for (const auto& pj : parked) {
                            if (pj->cancelled || pj->writable()) return true;
                        }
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
                if (try_single_active_slot_turbo(model, cfg, eos, K, adaptive, decoding, slots, meta, slot_tick,
                                                 ram_cache_on, track_ram_tokens, rows, send, capture_to_cache)) {
                    continue;
                }

                vector<Model::Proposal> proposals;
                // XE_MUSE_JOINT_ADMIT: one batched depth decision across all decoding slots.
                // Collected before the per-slot loop; each slot's k then comes from the joint
                // allocation instead of the per-slot choose() (bypassed at C>1). Empty when
                // joint admission is off, so the per-slot path below is unchanged.
                vector<int> joint_k;
                if (joint_admit && !decoding.empty()) {
                    std::vector<std::span<const float>> confs;
                    confs.reserve(decoding.size());
                    for (int i : decoding) confs.emplace_back(slots[size_t(i)]->conf);
                    verify_cost.note_submit(); // one round = the whole batched step
                    joint_k = adaptive_policy.choose_joint(confs, K, verify_cost);
                }
                for (size_t di = 0; di < decoding.size(); ++di) {
                    const int i = decoding[di];
                    auto &j = *slots[i];
                    auto &r = j.req;
                    int k = j.depth(decoding.size(), K, adaptive);
                    // XE_MUSE_ADAPTIVE_K: override the static cap with the exact stopping
                    // rule. conf[] is the PREVIOUS step's per-step confidence (history-only,
                    // so the stopping rule stays exact); the selector walk refills j.conf
                    // with this step's confidence via Proposal::conf for the next step.
                    // k_cap = the configured K (the --dflash-k ceiling): the policy adapts
                    // the effective depth WITHIN [1, K], it never exceeds the ceiling.
                    if (adaptive_k && k > 0) {
                        if (!joint_k.empty()) {
                            k = joint_k[di]; // batched ratio-optimal allocation (Option C)
                        } else {
                            verify_cost.note_submit();
                            k = adaptive_policy.choose(j.conf, K, verify_cost);
                        }
                    }
                    j.drafts.clear();
                    j.ids.clear();
                    j.probs.clear();
                    spans.push_back({i, j.pos, k + 1});
                    if (k) {
                        bool sample = r.sampling.temperature > 0;
                        proposals.push_back({spans.back(), j.next, sample ? &r.sampling : nullptr,
                                             sample ? &j.sampler : nullptr, &j.drafts,
                                             sample ? &j.ids : nullptr, sample ? &j.probs : nullptr,
                                             adaptive_k ? &j.conf : nullptr});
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
                    // XE_MUSE_ADAPTIVE_K: time the verify forward so the cost model can
                    // learn the real verify-vs-rows curve on this machine (the TP4 "lower
                    // n is faster" effect is exactly what this measures).
                    const bool cost_step = adaptive_k && !input.empty();
                    const auto cost_t0 = cost_step ? Clock::now() : Clock::time_point{};
                    model.forward_topk(input, 0, nullptr, true, rows);
                    if (cost_step) {
                        const double step_ms = since(cost_t0);
                        const int m_ver = (int)input.size();
                        // The fixed part (draft + commit + ingest) is the step minus verify;
                        // the cost model separates them so the policy prices marginal rows.
                        verify_cost.observe(m_ver, step_ms * 0.8, step_ms * 0.2);
                        // Close the round: the next note_submit() resets slots_ to 1.
                        // Without this, slots_ grows every step and choose() bails to
                        // k_cap forever (drafting_slots() > 1). The Muse verify is a
                        // single batched forward with no per-M command-list recording,
                        // so recorded() stays all-ones (~0u).
                        verify_cost.note_finish(~0u);
                    }
                    vector<int> counts;
                    vector<pair<int, shared_ptr<Job>>> clean_finished;
                    int off = 0;
                    for (auto span : spans) {
                        const int i = span.slot;
                        auto &j = *slots[i];
                        const auto &r = j.req;
                        const auto &sp = r.sampling;
                        const int anchor_tok = j.next;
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

                        if (j.spec_copy_active) {
                            j.spec_policy.on_copy_round(k, accepted);
                            j.spec_copy_active = false;
                        } else {
                            j.observe(k, accepted);
                            if (j.spec_policy_on && k > 0) j.spec_policy.on_tree_draft_round(k, accepted);

                        // XE_MUSE_ADAPTIVE_K: recalibrate the policy's per-position acceptance
                        // EMA from the ACTUAL verify result (vLLM's online acceptance estimator).
                        // Without this, ema_acc_ stays pinned at its prior and the policy runs on
                        // uncalibrated self-confidence — which does not predict acceptance on the
                        // Muse lattice selector. This is the feedback loop that makes it faithful.
                        // XE_MUSE_JOINT_ADMIT: observe_full — every VERIFIED depth takes a sample
                        // (outcome d < n_acc), so rejections at deep positions collapse their EMA
                        // instead of leaving it frozen at the 0.78 prior (which made the joint
                        // policy draft everyone to k_cap). Gated: base observe() unchanged elsewhere.
                        if (adaptive_k) {
                            if (joint_admit) adaptive_policy.observe_full(k, accepted);
                            else adaptive_policy.observe(k, accepted);
                        }
                        // XE_MUSE_ADAPTIVE_K_TELEMETRY: one CSV line per (step, slot). conf[]
                        // holds this step's per-position selector confidence (refilled by the
                        // selector walk during propose_batch); accepted is the verify result.
                        // Positions 0..accepted-1 were accepted, accepted..k-1 rejected.
                        // conf is only populated when adaptive_k is on (Proposal::conf is
                        // passed only then), so telemetry alone reports 0.0000 per position.
                        if (telemetry != nullptr && k > 0) {
                            fprintf(telemetry, "%llu,%d,%d,%d,%d,",
                                    (unsigned long long)telemetry_step, i, k, accepted,
                                    (int)input.size());
                            for (int d = 0; d < k; ++d)
                                fprintf(telemetry, "%s%.4f:%d", d ? ";" : "",
                                        adaptive_k && (size_t)d < j.conf.size()
                                            ? (double)j.conf[(size_t)d] : 0.0,
                                        d < accepted ? 1 : 0);
                            fputc('\n', telemetry);
                            fflush(telemetry); // line-buffered visibility: analysis reads this live
                        }
                        int count = clamp_spec_accepted_tokens(j.drafts.data(), accepted, bonus,
                                                               j.stats.completion_tokens, r.max_tokens,
                                                               r.stop_on_eos, eos);
                        if (count < 1 || count > span.rows)
                            throw runtime_error("invalid commit");
                        counts.push_back(count);
                        if (j.spec_policy_on) {
                            for (int t = 0; t < count; ++t) {
                                j.spec_policy.observe(t < accepted ? j.drafts[(size_t)t] : bonus);
                            }
                        }
                        if constexpr (requires { model.dflash_observe_tokens((const int32_t*)nullptr, 0); }) {
                            const int32_t a32 = (int32_t)anchor_tok;
                            model.dflash_observe_tokens(&a32, 1);
                            if (count > 1) model.dflash_observe_tokens(j.drafts.data(), count - 1);
                        }
                        if (track_ram_tokens) {
                            j.committed_tokens.push_back(anchor_tok);
                            for (int t = 1; t < count; ++t) j.committed_tokens.push_back(j.drafts[(size_t)(t - 1)]);
                        }
                        j.stats.spec_drafted += k;
                        j.stats.spec_accepted += accepted;
                        j.stats.spec_rounds += k > 0;
                        j.stats.spec_batched_steps += k > 0 && proposals.size() > 1;
                        j.pos += count;
                        j.slice_tokens += count;
                        off += span.rows;
                        shared_ptr<Job> done_job;
                        for (int t = 0; t < count && slots[i]; t++) {
                            int token = t < accepted ? j.drafts[t] : bonus;
                            send(i, token, &done_job);
                        }
                        // Never retain an ended or disconnected request's assistant history unless RAM cache is enabled.
                        if (!slots[i]) {
                            if (ram_cache_on && done_job) {
                                clean_finished.emplace_back(i, std::move(done_job));
                            } else {
                                counts.back() = 0;
                                meta[(size_t)i].valid = false;
                            }
                        }
                    }
                    model.commit_batch(counts);
                    for (auto& [slot_idx, fj] : clean_finished) {
                        meta[(size_t)slot_idx].tokens = fj->committed_tokens;
                        meta[(size_t)slot_idx].image_tags = muse_slice_image_tags(fj->image_tags, fj->pos);
                        meta[(size_t)slot_idx].valid = true;
                        meta[(size_t)slot_idx].lru_tick = ++slot_tick;
                        capture_to_cache(slot_idx, *fj, fj->pos);
                    }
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
                    if (telemetry != nullptr) ++telemetry_step;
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
        if (telemetry != nullptr) fclose(telemetry);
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
