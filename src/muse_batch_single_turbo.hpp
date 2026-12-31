// SPDX-License-Identifier: Apache-2.0

#pragma once

// Single-active-slot turbo fast path for Muse unified batching.
// When only one slot is decoding on a non-ZC device that supports per-slot tree verify
// and L0 graph replay, run the exact 1-slot DFlash-2 Tree-15 + Coupled Gumbel-Max +
// Context-Copy + async post-verify pipeline on that slot, switching seamlessly to batched
// verify as soon as a second slot becomes ready to decode.
#include "muse_batch_state.hpp"
#include "muse_int4_defaults.hpp"

namespace xe2::muse_batch {

template<class Device>
concept HasSingleSlotTreeTurbo = requires(Device& m, MuseTreePlan& plan, vector<int>& argmax,
                                          vector<MuseGlimmerTopKRow>& tk) {
    { m.can_spec_tree() } -> same_as<bool>;
    { m.dflash_max_k() } -> same_as<int>;
    { m.config().quant_format };
    m.dflash_propose_tree_slot(0, 0, 0, 0, 0, SamplingParams{}, 1.0f, true, 0ULL, plan, 0.0f);
    m.forward_argmax_tree_slot(0, plan, 0, argmax);
    m.forward_topk_tree_slot(0, plan, 0, tk);
    m.forward_topk_slot(0, vector<int32_t>{}, 0, true, tk);
    m.post_verify_commit_slot(0, 0, (const int32_t*)nullptr, 0, false);
};

struct SingleTurboEnv {
    bool active = false;
    bool force_serial = false;
    int tw_cfg = 0;
    bool coupled_gumbel_on = true;
    float tree_temp = 1.0f;
    float tree_slope = 0.0f;
    bool use_tree_noise = true;

    static SingleTurboEnv read(MuseQuantFormat quant_format) {
        SingleTurboEnv e;
        e.active = true;
        e.force_serial = env_flag_on("XE_MUSE_DFLASH_SERIAL");
        const int default_tw = muse_default_tree_width(quant_format);
        e.tw_cfg = (int)env_int("XE_MUSE_TREE_WIDTH", default_tw, 0, MuseGlimmerModel::kMaxVerify - 1);
        e.coupled_gumbel_on = (env_int("XE_MUSE_COUPLED_GUMBEL", 1, 0, 1) != 0);
        e.tree_temp = (float)env_double("XE_MUSE_TREE_TEMP", 1.0, 0.05, 10.0);
        e.tree_slope = (float)env_double("XE_MUSE_TREE_SLOPE", 0.0, -1.0, 1.0);
        e.use_tree_noise = (env_int("XE_MUSE_TREE_NOISE", 1, 0, 1) != 0);
        return e;
    }

    template<class Device>
    static SingleTurboEnv for_device(Device& model) {
        if constexpr (HasSingleSlotTreeTurbo<Device>) return read(model.config().quant_format);
        else { (void)model; return {}; }
    }
};

template<class Device, class SendFn, class CaptureFn>
bool try_single_active_slot_turbo(Device& model, const HttpServerConfig& cfg,
                                  const std::set<int>& eos, int K, bool adaptive,
                                  const vector<int>& decoding,
                                  vector<shared_ptr<Job>>& slots,
                                  vector<SlotMeta>& meta, uint64_t& slot_tick,
                                  bool ram_cache_on, bool track_ram_tokens,
                                  vector<MuseGlimmerTopKRow>& rows,
                                  SendFn&& send, CaptureFn&& capture_to_cache,
                                  XeRamNgramPool* ngram_pool = nullptr,
                                  const SingleTurboEnv* turbo_env = nullptr) {
    if constexpr (!HasSingleSlotTreeTurbo<Device>) {
        (void)model; (void)cfg; (void)eos; (void)K; (void)adaptive; (void)decoding;
        (void)slots; (void)meta; (void)slot_tick; (void)ram_cache_on; (void)track_ram_tokens;
        (void)rows; (void)send; (void)capture_to_cache; (void)ngram_pool; (void)turbo_env;
        return false;
    } else {
        if (decoding.size() != 1 || K <= 0 || !model.can_spec_tree()) return false;
        const int i = decoding[0];
        auto& j = *slots[i];
        const auto& r = j.req;
        const auto& sp = r.sampling;
        const bool greedy = !sp.needs_cpu_selection() && sp.suppressed_token_id < 0;
        const SingleTurboEnv local_env = turbo_env ? *turbo_env : SingleTurboEnv::read(model.config().quant_format);
        const bool force_serial = local_env.force_serial;
        const int tw_cfg = local_env.tw_cfg;
        const bool coupled_gumbel_req =
            !greedy && !sp.has_penalties() && !sp.reports_logprobs() &&
            sp.suppressed_token_id < 0 && sp.temperature > 0.0f &&
            local_env.coupled_gumbel_on;
        const bool coupled_gumbel = coupled_gumbel_req && (tw_cfg > 0 || force_serial);
        if (!((tw_cfg > 0 || force_serial) && (greedy || coupled_gumbel))) return false;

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
        if (!force_serial && j.spec_policy_on && rem_toks > 0) {
            j.spec_policy.propose_copy(min(MuseGlimmerModel::kMaxVerify - 1, rem_toks), copy_drafts);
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
            if (j.spec_policy_on) j.spec_policy.on_copy_round(ck, accepted);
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
                n_nodes = model.dflash_propose_tree_slot(
                    i, anchor_tok, anchor_pos, k_eff, tw, sp,
                    local_env.tree_temp, local_env.use_tree_noise, seed_key, plan, local_env.tree_slope);
            }
            if (n_nodes > 1) {
                if (!force_serial && j.spec_policy_on && rem_toks > 0) {
                    vector<int32_t> graft_toks;
                    float graft_p = 0.0f;
                    if (j.spec_policy.suggest_tree_graft(min(8, rem_toks), ngram_pool, graft_toks, graft_p) > 0) {
                        muse_graft_suffix_into_tree(plan, tw + 1, graft_toks.data(),
                                                    (int)graft_toks.size(), graft_p, 6);
                        n_nodes = plan.num_nodes;
                    }
                }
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
                if (j.spec_policy_on) j.spec_policy.on_tree_draft_round(n_nodes - 1, vr.n_acc);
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
        if (j.spec_policy_on) {
            j.spec_policy.observe(emitted.data(), emitted.size());
        }
        if constexpr (requires { model.dflash_observe_tokens((const int32_t*)nullptr, 0); }) {
            const int32_t a32 = (int32_t)anchor_tok;
            model.dflash_observe_tokens(&a32, 1);
            if (n_commit > 1) {
                vector<int32_t> obs((size_t)(n_commit - 1));
                for (int t = 0; t + 1 < n_commit; ++t) obs[(size_t)t] = (int32_t)emitted[(size_t)t];
                model.dflash_observe_tokens(obs.data(), n_commit - 1);
            }
        }
        if (track_ram_tokens) {
            j.committed_tokens.push_back(anchor_tok);
            for (int t = 0; t + 1 < n_commit; ++t) j.committed_tokens.push_back(emitted[(size_t)t]);
        }
        j.stats.spec_drafted += drafted;
        j.stats.spec_accepted += accepted;
        j.stats.spec_rounds += (drafted > 0);
        j.pos += n_commit;
        j.slice_tokens += n_commit;
        shared_ptr<Job> done_job;
        for (int t = 0; t < n_commit && slots[i]; ++t) {
            send(i, emitted[(size_t)t], &done_job);
        }
        if (slots[i]) {
            model.post_verify_commit_slot(i, anchor_pos, path.data(), n_commit, needs_compact);
            if (j.pc_active) {
                j.committed_tokens.push_back(anchor_tok);
                for (int t = 0; t + 1 < n_commit; ++t)
                    j.committed_tokens.push_back(emitted[(size_t)t]);
            }
        } else if (ram_cache_on && done_job) {
            model.post_verify_commit_slot(i, anchor_pos, path.data(), n_commit, needs_compact);
            meta[(size_t)i].tokens = done_job->committed_tokens;
            meta[(size_t)i].image_tags = muse_slice_image_tags(done_job->image_tags, done_job->pos);
            meta[(size_t)i].valid = true;
            meta[(size_t)i].lru_tick = ++slot_tick;
            capture_to_cache(i, *done_job, done_job->pos);
        } else {
            meta[(size_t)i].valid = false;
        }
        return true;
    }
}

} // namespace xe2::muse_batch
