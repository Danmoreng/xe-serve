// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free residency planner for the Qwen4 routed-expert cache (--moe-cache-slots).
//
// Every residency decision lives here; the engine only applies the plans (copies, slot ids, tiles). That keeps the
// race proofs testable on the CPU with real routing traces (tests/test_moe_residency_cpu.cpp).
//
// Vocabulary
//   key    = layer * E + expert                       (int32: a 1T-class MoE has 23k+ keys; int16 would overflow)
//   slot   = one expert-sized region of a class slab  (id in [0, S))
//   clock  = engine counter that advances by M after every forward call (NOT the sequence position)
//   stamp  = token time (clock + token_in_call) * L + layer. Stamps compare fairly across layers, so the global
//            victim is the least stamp among the L list heads.
//
// Policies
//   global     decode misses evict the globally least recently used slot (argmin over the L layer-list heads).
//   per-layer  layer l never owns more than quota = (S - F) / L slots while decoding (identical hit behaviour to a
//              dedicated K-slot buffer per layer with K = quota).
//   elastic    --moe-kv-lend: slots [active, S) are out of the pool. set_active_slots grows or shrinks the window between
//              forward calls; shrinking evicts the keys of the retired slots (qwen4_moe_kv_lend.hpp sizes the window).
//   warm start warm_start fills an empty cache hottest-first from a hot-expert profile (qwen4_moe_hot_profile.hpp).
//   Prefill (M > 8) is per-layer in BOTH policies: a 1024-token chunk touches nearly every expert of a layer, so a
//   global LRU would see a cyclic scan of L*E keys, evict the next layer's residents, and hit ~0.
//
// Prefill waves (see plan_prefill): wave 0 = resident hits (no copy). Waves 1.. load <= W missing experts each, in
// (last token asc) order so the tail of the chunk stays resident for decode. A wave's loads may overwrite a slot that
// an earlier wave of the same plan still reads; `fence` names the newest such wave (always < the wave's index). The
// engine makes the copy engine wait for that wave's completion event before it copies.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct MoeLoad {
    int32_t key = -1;   // layer * E + expert
    int32_t slot = -1;
};

struct MoeWave {
    std::vector<int32_t> experts;  // experts the wave's tiles read (expert id within the layer), in tile order
    std::vector<int32_t> slots;    // slots[i] holds experts[i] when the wave runs
    std::vector<MoeLoad> loads;    // empty for wave 0 (hits)
    int fence = -1;                // the copy engine waits for wave `fence` to finish before these loads; always < wave index
};

struct MoeDecodePlan {
    static constexpr int kMaxPairs = 64;
    int32_t slot_ids[kMaxPairs];   // slot per routed pair, in router order
    int n_pairs = 0;
    int n_distinct = 0;            // distinct experts of this step
    std::vector<MoeLoad> loads;    // misses, in the order they were assigned (ascending last-use token)
};

struct MoePrefillPlan {
    std::vector<MoeWave> waves;    // waves[0] = hits (may be empty), waves[1..] = loads
    int n_hits = 0, n_misses = 0;  // distinct experts of the chunk: resident vs loaded
};

struct MoeResidencyStats {
    uint64_t dec_hits = 0, dec_misses = 0;       // distinct (layer, step, expert) lookups
    uint64_t pre_hits = 0, pre_misses = 0;       // distinct (layer, chunk, expert) lookups
    uint64_t pre_calls = 0, pre_waves = 0;
    uint64_t cross_layer_evictions_prefill = 0;  // slots taken from another layer to refill the float / grow a layer to quota
    uint64_t float_refills = 0;                  // prefill plans that had to refill the float
    int min_float_at_plan = INT32_MAX;           // smallest free-slot count right after the float refill of any prefill plan
};

class MoeResidency {
public:
    static constexpr int kMaxWaves = 64;

    // L layers x E experts share S slots. W = prefill wave size, F = float (free slots a prefill plan starts with;
    // -1 = 2W, 0 = none: the engine's one-buffer-per-layer layout, where loads queue on the in-order compute list).
    MoeResidency(int L, int E, int S, int W, bool global, int float_slots = -1, bool rrip = false)
        : L_(L), E_(E), S_(S), W_(W), global_(global), rrip_(rrip) {
        if (rrip && !global) throw std::invalid_argument("MoeResidency: rrip replacement needs the global pool");
        if (L < 1 || E < 1 || S < 1 || W < 1) throw std::invalid_argument("MoeResidency: L, E, S, W must be >= 1");
        F_ = float_slots < 0 ? 2 * W : float_slots;
        if ((int64_t)L * E > INT32_MAX) throw std::invalid_argument("MoeResidency: L*E exceeds int32");
        if ((E + W - 1) / W + 1 > kMaxWaves) {
            throw std::invalid_argument("MoeResidency: " + std::to_string(E) + " experts at wave size " + std::to_string(W) +
                                        " need more than " + std::to_string(kMaxWaves) + " waves");
        }
        check_active(S);
        active_ = S;
        quota_ = (S - F_) / L;
        slot_of_.assign((size_t)L * E, -1);
        key_of_.assign(S, -1);
        prev_.assign(S, -1);
        next_.assign(S, -1);
        stamp_.assign(S, 0);
        pin_.assign(S, 0);
        ref_wave_.assign(S, -1);
        ref_epoch_.assign(S, 0);
        ltok_.assign(S, -1);
        ltok_epoch_.assign(S, 0);
        linked_.assign(S, 0);
        rprev_.assign(S, -1);
        rnext_.assign(S, -1);
        rring_.assign(S, -1);
        std::fill(rhead_, rhead_ + kRripR, -1);
        std::fill(rtail_, rtail_ + kRripR, -1);
        head_.assign(L, -1);
        tail_.assign(L, -1);
        owned_.assign(L, 0);
        free_.reserve(S);
        for (int s = S - 1; s >= 0; --s) free_.push_back(s);   // pop order: slot 0, 1, 2, ...
        seen_.assign(E, 0);
        last_.assign(E, -1);
        cnt_.assign(E, 0);
        uniq_.reserve(E);
        hits_.reserve(E);
        miss_.reserve(E);
        touched_.reserve(2 * E);
        order_out_.reserve(E);
        plan_order_.reserve(S);
    }

    int layers() const { return L_; }
    int experts() const { return E_; }
    int slots() const { return S_; }
    int wave_size() const { return W_; }
    int float_slots() const { return F_; }
    int quota() const { return quota_; }
    bool global() const { return global_; }
    bool rrip() const { return rrip_; }
    int free_count() const { return (int)free_.size(); }
    int active_slots() const { return active_; }

    // Elastic window (--moe-kv-lend): only slots [0, n) take keys. Growing frees slots [active, n); shrinking evicts the
    // keys held in [n, active) and returns them. Precondition: no plan of this planner is in flight on the device (the
    // engine drains the compute and copy engines before a shrink). n must satisfy the same minimum as the constructor.
    std::vector<int32_t> set_active_slots(int n) {
        if (n > S_) throw std::invalid_argument("MoeResidency: active slots " + std::to_string(n) + " > capacity " + std::to_string(S_));
        check_active(n);
        std::vector<int32_t> evicted;
        if (n < active_) {
            for (int s = n; s < active_; ++s) {
                if (key_of_[s] < 0) continue;
                evicted.push_back(key_of_[s]);
                unlink(s);
                disown(s);
            }
            free_.erase(std::remove_if(free_.begin(), free_.end(), [n](int32_t s) { return s >= n; }), free_.end());
        } else {
            for (int s = n - 1; s >= active_; --s) free_.push_back(s);   // pop order: lowest new slot first
        }
        active_ = n;
        quota_ = (n - F_) / L_;
        return evicted;
    }

    // Fills an empty cache from a ranking (class-local key = layer * E + expert, hottest first). Keeps the float free and,
    // under the per-layer policy, every layer within its quota. Lists run coldest (head, evicted first) to hottest. All
    // warm stamps are below `min_clock * L`: the engine starts its clock at >= min_clock so every real use is newer.
    std::vector<MoeLoad> warm_start(std::span<const int32_t> keys_hot_first, uint64_t& min_clock) {
        if ((int)free_.size() != active_) throw std::logic_error("MoeResidency::warm_start: the cache is not empty");
        const size_t cap = (size_t)(active_ - F_);
        std::vector<int32_t> take;
        std::vector<int32_t> per_layer(L_, 0);
        std::vector<uint8_t> seen((size_t)L_ * E_, 0);
        for (int32_t key : keys_hot_first) {
            if (take.size() == cap) break;
            if (key < 0 || (int64_t)key >= (int64_t)L_ * E_) throw std::invalid_argument("MoeResidency::warm_start: key " + std::to_string(key) + " out of range");
            if (seen[(size_t)key]) throw std::invalid_argument("MoeResidency::warm_start: duplicate key " + std::to_string(key));
            seen[(size_t)key] = 1;
            const int layer = key / E_;
            if (!global_ && per_layer[layer] >= quota_) continue;
            ++per_layer[layer];
            take.push_back(key);
        }
        std::vector<MoeLoad> loads;
        loads.reserve(take.size());
        const size_t n = take.size();
        for (size_t i = n; i-- > 0;) {
            const int32_t key = take[i];
            const int layer = key / E_;
            const int s = free_.back();
            free_.pop_back();
            assign(layer, key, s);
            if (rrip_) r_link(s, kRripIns);
            stamp_[s] = (uint64_t)(n - 1 - i);
            push_tail(layer, s);
            loads.push_back({key, s});
        }
        min_clock = ((uint64_t)n + (uint64_t)L_ - 1) / (uint64_t)L_;
        return loads;
    }

    // Restore the pristine post-construction state after a device or host-I/O error. Statistics are cumulative and intentionally retained.
    void reset() {
        std::fill(slot_of_.begin(), slot_of_.end(), -1);
        std::fill(key_of_.begin(), key_of_.end(), -1);
        std::fill(prev_.begin(), prev_.end(), -1);
        std::fill(next_.begin(), next_.end(), -1);
        std::fill(stamp_.begin(), stamp_.end(), 0);
        std::fill(pin_.begin(), pin_.end(), 0);
        std::fill(ref_epoch_.begin(), ref_epoch_.end(), 0);
        std::fill(ltok_epoch_.begin(), ltok_epoch_.end(), 0);
        std::fill(ref_wave_.begin(), ref_wave_.end(), -1);
        std::fill(ltok_.begin(), ltok_.end(), -1);
        std::fill(linked_.begin(), linked_.end(), 0);
        std::fill(rprev_.begin(), rprev_.end(), -1);
        std::fill(rnext_.begin(), rnext_.end(), -1);
        std::fill(rring_.begin(), rring_.end(), -1);
        std::fill(rhead_, rhead_ + kRripR, -1);
        std::fill(rtail_, rtail_ + kRripR, -1);
        rbase_ = 0;
        std::fill(head_.begin(), head_.end(), -1);
        std::fill(tail_.begin(), tail_.end(), -1);
        std::fill(owned_.begin(), owned_.end(), 0);
        free_.clear();
        for (int s = active_ - 1; s >= 0; --s) free_.push_back(s);
        epoch_ = 0;
        std::fill(seen_.begin(), seen_.end(), 0);
        std::fill(last_.begin(), last_.end(), -1);
        std::fill(cnt_.begin(), cnt_.end(), 0);
        uniq_.clear(); hits_.clear(); miss_.clear(); touched_.clear();
        order_cnt_.clear(); order_out_.clear();
        plan_order_.clear();
    }
    int owned(int layer) const { return owned_[layer]; }
    int slot_of(int layer, int expert) const { return slot_of_[(size_t)layer * E_ + expert]; }
    bool resident(int layer, int expert) const { return slot_of(layer, expert) >= 0; }
    const MoeResidencyStats& stats() const { return stats_; }

    // Decode / verify step: P = M * top_k routed pairs (P <= 64). Hits are pinned first, then every miss takes a victim
    // that is not pinned. The caller issues plan.loads, uploads plan.slot_ids and runs the routed kernels on slot ids.
    MoeDecodePlan route_decode(int layer, const int32_t* ids, int P, int top_k, uint64_t clock) {
        return route_decode_partial(layer, ids, nullptr, P, top_k, clock);
    }

    // Decode / verify step with optional per-pair skip mask (e.g. CPU-offloaded cold experts).
    // Pairs with skip_pair[p] != 0 receive slot_ids[p] = -1 and cause zero VRAM evictions and zero BCS loads.
    MoeDecodePlan route_decode_partial(int layer, const int32_t* ids, const uint8_t* skip_pair, int P, int top_k, uint64_t clock) {
        check_call(layer, ids, P, top_k);
        if (P > MoeDecodePlan::kMaxPairs) throw std::invalid_argument("MoeResidency::route_decode: more than 64 routed pairs");
        ++epoch_;
        uniq_.clear();
        for (int p = 0; p < P; ++p) {
            if (skip_pair != nullptr && skip_pair[p] != 0) continue;
            const int e = ids[p];
            if (seen_[e] != epoch_) { seen_[e] = epoch_; uniq_.push_back(e); }
            last_[e] = p / top_k;
        }
        if (skip_pair != nullptr) {
            for (int p = 0; p < P; ++p) {
                if (skip_pair[p] != 0 && seen_[ids[p]] == epoch_) {
                    throw std::logic_error("MoeResidency::route_decode_partial: inconsistent skip mask for expert " +
                                           std::to_string(ids[p]));
                }
            }
        }
        std::stable_sort(uniq_.begin(), uniq_.end(), [&](int a, int b) { return last_[a] < last_[b]; });
        MoeDecodePlan plan;
        plan.n_pairs = P;
        plan.n_distinct = (int)uniq_.size();
        // Pass 1: pin every resident expert of this step and take it off the list, so no miss can evict it.
        for (int e : uniq_) {
            const int s = slot_of_[(size_t)layer * E_ + e];
            if (s >= 0) { pin_[s] = epoch_; unlink(s); ++stats_.dec_hits; if (rrip_) r_hit(s); }
        }
        // Pass 2: re-append in ascending last-use token, so every list stays ordered by stamp.
        for (int e : uniq_) {
            const int32_t key = layer * E_ + e;
            int s = slot_of_[key];
            if (s < 0) {
                s = rrip_ ? rrip_victim() : decode_victim(layer);
                assign(layer, key, s);
                if (rrip_) r_link(s, kRripIns);
                pin_[s] = epoch_;
                plan.loads.push_back({key, s});
                ++stats_.dec_misses;
            }
            stamp_[s] = stamp_of(clock, last_[e], layer);
            push_tail(layer, s);
        }
        for (int p = 0; p < P; ++p) {
            plan.slot_ids[p] = (skip_pair != nullptr && skip_pair[p] != 0) ? -1 : slot_of_[(size_t)layer * E_ + ids[p]];
        }
        return plan;
    }

    // Prefill chunk of one layer: P = M * top_k pairs, M > 8. Every slot read or written by the plan is idle when
    // this is called (the router-ready barrier implies every earlier expert wave and expert-weight copy has retired;
    // the trailing shared-expert work still in flight does not touch routed-expert slots).
    MoePrefillPlan plan_prefill(int layer, const int32_t* ids, int P, int top_k, uint64_t clock) {
        check_shape(layer, P, top_k);
        ++epoch_;
        std::fill(cnt_.begin(), cnt_.end(), 0);
        for (int p = 0; p < P; ++p) {
            const int e = ids[p];
            if (e < 0 || e >= E_) {
                throw std::runtime_error("Fail-closed: router produced expert id " + std::to_string(e) + " outside [0, " + std::to_string(E_) + ")");
            }
            ++cnt_[e];
            last_[e] = p / top_k;
        }
        ++stats_.pre_calls;

        // 0. Float: every plan starts with F free slots (plus whatever lifts this layer to its quota). They come from
        //    other layers' heads, over-quota layers first. Those slots are idle: nothing is queued on either engine.
        const int need_free = F_ + std::max(0, quota_ - owned_[layer]);
        bool refilled = false;
        while ((int)free_.size() < need_free) {
            if (!evict_for_float(layer)) break;
            ++stats_.cross_layer_evictions_prefill;
            refilled = true;
        }
        if (refilled) ++stats_.float_refills;
        stats_.min_float_at_plan = std::min(stats_.min_float_at_plan, (int)free_.size());
        const int owned_start = owned_[layer];

        // 1. Hits form wave 0; they go to the list tail (ref 0) behind the untouched entries.
        hits_.clear();
        miss_.clear();
        for (int e = 0; e < E_; ++e) {
            if (cnt_[e] == 0) continue;
            const int s = slot_of_[(size_t)layer * E_ + e];
            if (s >= 0) hits_.push_back(e); else miss_.push_back(e);
        }
        const int n_tokens = P / top_k;
        stable_sort_by_last(miss_, n_tokens);
        stable_sort_by_last(hits_, n_tokens);
        MoePrefillPlan plan;
        plan.n_hits = (int)hits_.size();
        plan.n_misses = (int)miss_.size();
        stats_.pre_hits += hits_.size();
        stats_.pre_misses += miss_.size();
        const int n_waves = 1 + ((int)miss_.size() + W_ - 1) / W_;
        plan.waves.assign(n_waves, MoeWave{});
        stats_.pre_waves += (uint64_t)n_waves;
        plan.waves[0].experts.reserve(hits_.size());
        plan.waves[0].slots.reserve(hits_.size());
        touched_.clear();
        for (int e : hits_) {
            const int s = slot_of_[(size_t)layer * E_ + e];
            unlink(s);
            ref_wave_[s] = 0;
            ref_epoch_[s] = epoch_;
            ltok_[s] = last_[e];
            ltok_epoch_[s] = epoch_;
            push_tail(layer, s);
            touched_.push_back(s);
            plan.waves[0].experts.push_back(e);
            plan.waves[0].slots.push_back(s);
        }

        // Keep a compact mirror of the layer list. Victim scans then read consecutive integers instead of chasing
        // linked-list pointers; every mirror insertion/removal is applied to the intrusive list in O(1).
        plan_order_.clear();
        for (int s = head_[layer]; s >= 0; s = next_[s]) plan_order_.push_back(s);

        // 2. Misses in blocks of W. The layer's list is ordered [untouched][touched entries by last token]: the victim is
        //    the least recently needed entry whose last reader finished at least one wave ago, so the chunk ends with the
        //    experts of its tail resident, hits included (a hit with a late last token is not evicted for an early miss).
        for (int j = 1; j < n_waves; ++j) {
            MoeWave& wv = plan.waves[j];
            const size_t b0 = (size_t)(j - 1) * W_, b1 = std::min(miss_.size(), b0 + W_);
            wv.experts.reserve(b1 - b0);
            wv.slots.reserve(b1 - b0);
            wv.loads.reserve(b1 - b0);
            for (size_t i = b0; i < b1; ++i) {
                const int e = miss_[i];
                int fence = -1;
                int s = -1;
                if (!free_.empty()) {
                    s = free_.back();
                    free_.pop_back();
                } else {
                    int pick = -1, pick_ref = INT32_MAX;
                    size_t pick_idx = 0;
                    for (size_t oi = 0; oi < plan_order_.size(); ++oi) {
                        const int cand = plan_order_[oi];
                        const int ref = ref_epoch_[cand] == epoch_ ? ref_wave_[cand] : -1;
                        if (ref <= j - 2) { pick = cand; pick_ref = ref; pick_idx = oi; break; }
                        if (ref <= j - 1 && pick < 0) { pick = cand; pick_ref = ref; pick_idx = oi; }
                    }
                    if (pick < 0) throw std::runtime_error("Fail-closed: MoE cache prefill has no slot for wave " + std::to_string(j));
                    plan_order_.erase(plan_order_.begin() + (ptrdiff_t)pick_idx);
                    unlink(pick);
                    disown(pick);
                    s = pick;
                    fence = pick_ref;
                }
                wv.fence = std::max(wv.fence, fence);
                const int32_t key = layer * E_ + e;
                assign(layer, key, s);
                if (rrip_) r_link(s, kRripIns);
                ref_wave_[s] = j;
                ref_epoch_[s] = epoch_;
                ltok_[s] = last_[e];
                ltok_epoch_[s] = epoch_;

                size_t lo = 0, hi = plan_order_.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) / 2;
                    const int o = plan_order_[mid];
                    const bool before_new = ltok_epoch_[o] != epoch_ ||
                        ltok_[o] < last_[e] || (ltok_[o] == last_[e] && key_of_[o] % E_ < e);
                    if (before_new) lo = mid + 1; else hi = mid;
                }
                const int before = lo == 0 ? -1 : plan_order_[lo - 1];
                const int after = lo == plan_order_.size() ? -1 : plan_order_[lo];
                plan_order_.insert(plan_order_.begin() + (ptrdiff_t)lo, s);
                link_between(layer, s, before, after);

                touched_.push_back(s);
                wv.experts.push_back(e);
                wv.slots.push_back(s);
                wv.loads.push_back({key, s});
            }
        }

        // 3. Stamp the touched residents: the tail of the chunk is the most recent.
        for (int s : touched_) stamp_[s] = stamp_of(clock, ltok_[s], layer);
        const int target = global_ ? std::max(owned_start, quota_) : quota_;
        while (owned_[layer] > target || (int)free_.size() < F_) {
            const int s = head_[layer];
            if (s < 0) break;
            unlink(s);
            disown(s);
            free_.push_back(s);
        }
        return plan;
    }

    // Debug: throws std::logic_error when any structural invariant is broken. O(S + L*E).
    void check_invariants() const {
        auto fail = [](const std::string& m) { throw std::logic_error("MoeResidency invariant: " + m); };
        for (size_t k = 0; k < slot_of_.size(); ++k) {
            const int s = slot_of_[k];
            if (s < -1 || s >= S_) fail("slot_of out of range");
            if (s >= 0 && key_of_[s] != (int32_t)k) fail("slot_of / key_of disagree (key " + std::to_string(k) + ")");
        }
        int n_keyed = 0;
        for (int s = 0; s < S_; ++s) {
            const int k = key_of_[s];
            if (k < 0) continue;
            ++n_keyed;
            if (slot_of_[k] != s) fail("key_of / slot_of disagree (slot " + std::to_string(s) + ")");
        }
        int sum_owned = 0, n_listed = 0;
        for (int m = 0; m < L_; ++m) {
            int count = 0, prev = -1;
            uint64_t last_stamp = 0;
            for (int s = head_[m]; s >= 0; s = next_[s]) {
                if (!linked_[s]) fail("listed slot not marked linked");
                if (key_of_[s] < 0 || key_of_[s] / E_ != m) fail("slot " + std::to_string(s) + " listed under the wrong layer");
                if (prev_[s] != prev) fail("prev link broken");
                if (stamp_[s] < last_stamp) fail("layer " + std::to_string(m) + " list is not ordered by stamp");
                last_stamp = stamp_[s];
                prev = s;
                if (++count > S_) fail("list cycle");
            }
            if (tail_[m] != prev) fail("tail does not match the last node");
            if (count != owned_[m]) fail("layer " + std::to_string(m) + " owns " + std::to_string(owned_[m]) + " but lists " + std::to_string(count));
            sum_owned += owned_[m];
            n_listed += count;
        }
        if (sum_owned != n_keyed || n_listed != n_keyed) fail("owned / keyed / listed counts differ");
        std::vector<uint8_t> seen(S_, 0);
        for (int s : free_) {
            if (s < 0 || s >= S_ || seen[s]) fail("free list corrupt");
            seen[s] = 1;
            if (key_of_[s] >= 0 || linked_[s]) fail("free slot still keyed or linked");
            if (s >= active_) fail("free slot " + std::to_string(s) + " outside the active window");
        }
        for (int s = active_; s < S_; ++s) if (key_of_[s] >= 0 || linked_[s]) fail("retired slot " + std::to_string(s) + " still keyed or linked");
        if ((int)free_.size() + n_keyed != active_) fail("free + keyed != active slots");
        if (rrip_) {
            int n_ring = 0;
            for (int r = 0; r < kRripR; ++r) {
                int prev = -1;
                for (int s = rhead_[r]; s >= 0; s = rnext_[s]) {
                    if (key_of_[s] < 0 || rring_[s] != r || rprev_[s] != prev) fail("rrip ring list broken");
                    prev = s;
                    if (++n_ring > S_) fail("rrip ring cycle");
                }
                if (rtail_[r] != prev) fail("rrip ring tail does not match the last node");
            }
            if (n_ring != n_keyed) fail("rrip ring holds " + std::to_string(n_ring) + " slots, keyed " + std::to_string(n_keyed));
        }
    }

    static constexpr int kMaxDecodePairs = 64;

private:
    // Minimum slot count for the policy: 64 decode pins + the float (+ 64 slots of slack for the global pool, so every
    // decode step and every prefill plan finds a victim; per-layer: a quota of >= 64 slots per layer).
    void check_active(int S) const {
        if (S < F_ + kMaxDecodePairs) {
            throw std::invalid_argument("MoeResidency: S=" + std::to_string(S) + " < float " + std::to_string(F_) + " + 64 decode pins");
        }
        if (global_) {
            if (S < 64 + F_ + 64) {
                throw std::invalid_argument("MoeResidency: global pool needs S >= 64 + float + 64 = " + std::to_string(64 + F_ + 64) +
                                            " (got " + std::to_string(S) + ")");
            }
        } else if ((S - F_) / L_ < kMaxDecodePairs) {
            throw std::invalid_argument("MoeResidency: per-layer policy needs quota >= 64 slots per layer (S=" + std::to_string(S) +
                                        ", float " + std::to_string(F_) + ", L=" + std::to_string(L_) + " gives " + std::to_string((S - F_) / L_) + ")");
        }
    }

    uint64_t stamp_of(uint64_t clock, int tok, int layer) const { return (clock + (uint64_t)tok) * (uint64_t)L_ + (uint64_t)layer; }

    void check_shape(int layer, int P, int top_k) const {
        if (layer < 0 || layer >= L_) throw std::invalid_argument("MoeResidency: layer " + std::to_string(layer) + " out of range");
        if (top_k < 1 || P < 1 || P % top_k != 0) throw std::invalid_argument("MoeResidency: P must be a positive multiple of top_k");
    }

    void check_call(int layer, const int32_t* ids, int P, int top_k) const {
        check_shape(layer, P, top_k);
        for (int p = 0; p < P; ++p) {
            if (ids[p] < 0 || ids[p] >= E_) {
                throw std::runtime_error("Fail-closed: router produced expert id " + std::to_string(ids[p]) + " outside [0, " + std::to_string(E_) + ")");
            }
        }
    }

    // Stable counting sort by last-use token. Inputs are produced in ascending expert-id order, so ties keep the
    // exact (last token, expert id) ordering of the original comparator without an O(E log E) comparison sort.
    void stable_sort_by_last(std::vector<int32_t>& es, int n_tokens) {
        if (es.size() < 2) return;
        order_cnt_.assign((size_t)n_tokens + 1, 0);
        for (int e : es) ++order_cnt_[(size_t)last_[e] + 1];
        for (int t = 1; t <= n_tokens; ++t) order_cnt_[(size_t)t] += order_cnt_[(size_t)t - 1];
        order_out_.resize(es.size());
        for (int e : es) order_out_[(size_t)order_cnt_[(size_t)last_[e]]++] = e;
        es.swap(order_out_);
    }

    void unlink(int s) {
        if (!linked_[s]) throw std::logic_error("MoeResidency: unlink of an unlinked slot");
        const int m = key_of_[s] / E_;
        const int p = prev_[s], n = next_[s];
        if (p >= 0) next_[p] = n; else head_[m] = n;
        if (n >= 0) prev_[n] = p; else tail_[m] = p;
        prev_[s] = next_[s] = -1;
        linked_[s] = 0;
    }
    void push_tail(int m, int s) {
        if (linked_[s]) throw std::logic_error("MoeResidency: push of a linked slot");
        prev_[s] = tail_[m];
        next_[s] = -1;
        if (tail_[m] >= 0) next_[tail_[m]] = s; else head_[m] = s;
        tail_[m] = s;
        linked_[s] = 1;
    }
    // A slot leaves its key: it must already be unlinked. Ownership of the layer drops by one.
    void disown(int s) {
        if (rrip_) r_unlink(s);
        const int k = key_of_[s];
        slot_of_[k] = -1;
        key_of_[s] = -1;
        --owned_[k / E_];
    }
    void assign(int layer, int32_t key, int s) {
        key_of_[s] = key;
        slot_of_[key] = s;
        ++owned_[layer];
    }

    // RRIP-FP (frequency-priority RRIP). Each keyed slot has a re-reference level 0..M (M = evict next), held as one
    // FIFO list per level. Lists sit in a ring so that aging every slot by d levels is one rotation of rbase_.
    int ring_of(int lv) const { return (lv + rbase_) % kRripR; }
    int level_of(int s) const { return ((rring_[s] - rbase_) % kRripR + kRripR) % kRripR; }
    void r_link(int s, int lv) {
        const int r = ring_of(lv);
        rring_[s] = (int8_t)r;
        rnext_[s] = -1;
        rprev_[s] = rtail_[r];
        if (rtail_[r] >= 0) rnext_[rtail_[r]] = s; else rhead_[r] = s;
        rtail_[r] = s;
    }
    void r_unlink(int s) {
        const int r = rring_[s];
        if (r < 0) return;
        if (rprev_[s] >= 0) rnext_[rprev_[s]] = rnext_[s]; else rhead_[r] = rnext_[s];
        if (rnext_[s] >= 0) rprev_[rnext_[s]] = rprev_[s]; else rtail_[r] = rprev_[s];
        rring_[s] = -1;
        rprev_[s] = rnext_[s] = -1;
    }
    void r_hit(int s) {
        if (rring_[s] < 0) throw std::logic_error("MoeResidency: rrip hit on a slot that is on no ring list");
        const int lv = level_of(s);
        if (lv > 0) { r_unlink(s); r_link(s, lv - 1); }
    }
    // Oldest unpinned slot of level M. None: age every slot so the highest level that holds an unpinned slot becomes M.
    int rrip_victim() {
        if (!free_.empty()) { const int s = free_.back(); free_.pop_back(); return s; }
        for (int round = 0; round < 2; ++round) {
            for (int s = rhead_[ring_of(kRripM)]; s >= 0; s = rnext_[s]) {
                if (pin_[s] != epoch_) { unlink(s); disown(s); return s; }
            }
            int mx = -1;
            for (int lv = kRripM - 1; lv >= 0 && mx < 0; --lv) {
                for (int s = rhead_[ring_of(lv)]; s >= 0; s = rnext_[s]) if (pin_[s] != epoch_) { mx = lv; break; }
            }
            if (mx < 0) break;
            rbase_ = ((rbase_ - (kRripM - mx)) % kRripR + kRripR) % kRripR;
        }
        throw std::runtime_error("Fail-closed: MoE cache (rrip) has no evictable slot for a decode step (S=" + std::to_string(S_) + ")");
    }

    // Decode victim: a slot that carries no key and is on no list.
    int decode_victim(int layer) {
        if (global_) {
            if (!free_.empty()) { const int s = free_.back(); free_.pop_back(); return s; }
            int best = -1;
            for (int m = 0; m < L_; ++m) {
                const int h = head_[m];
                if (h < 0 || pin_[h] == epoch_) continue;   // only this layer's head can be pinned: skip it
                if (best < 0 || stamp_[h] < stamp_[head_[best]]) best = m;
            }
            if (best < 0) throw std::runtime_error("Fail-closed: MoE cache has no evictable slot for a decode step (S=" + std::to_string(S_) + ")");
            const int s = head_[best];
            unlink(s);
            disown(s);
            return s;
        }
        if (owned_[layer] < quota_ && !free_.empty()) { const int s = free_.back(); free_.pop_back(); return s; }
        const int h = head_[layer];
        if (h < 0 || pin_[h] == epoch_) {
            throw std::runtime_error("Fail-closed: MoE cache layer " + std::to_string(layer) + " has no evictable slot for a decode step (quota " +
                                     std::to_string(quota_) + ")");
        }
        unlink(h);
        disown(h);
        return h;
    }

    // Prefill step 0: move one idle slot from another layer to the free list. Over-quota layers first, global LRU order.
    bool evict_for_float(int layer) {
        int best = -1;
        bool best_over = false;
        for (int m = 0; m < L_; ++m) {
            if (m == layer || head_[m] < 0) continue;
            const bool over = owned_[m] > quota_;
            if (best < 0 || (over && !best_over) || (over == best_over && stamp_[head_[m]] < stamp_[head_[best]])) { best = m; best_over = over; }
        }
        if (best < 0) return false;
        const int s = head_[best];
        unlink(s);
        disown(s);
        free_.push_back(s);
        return true;
    }

    // Link an unlinked slot between two neighbors already known from the compact plan-order mirror.
    void link_between(int layer, int s, int before, int after) {
        if (linked_[s]) throw std::logic_error("MoeResidency: link of an already linked slot");
        prev_[s] = before;
        next_[s] = after;
        if (before >= 0) next_[before] = s; else head_[layer] = s;
        if (after >= 0) prev_[after] = s; else tail_[layer] = s;
        linked_[s] = 1;
    }

    int L_, E_, S_, W_, F_ = 0, quota_ = 0;
    int active_ = 0;                   // slots [0, active_) take keys (== S_ unless --moe-kv-lend shrank the window)
    bool global_;
#ifndef XE2_RRIP_M
#define XE2_RRIP_M 5
#endif
    static constexpr int kRripM = XE2_RRIP_M, kRripIns = XE2_RRIP_M - 1, kRripR = XE2_RRIP_M + 1;
    bool rrip_ = false;
    std::vector<int32_t> rprev_, rnext_;   // per slot [S]: ring-list links (head = oldest)
    std::vector<int8_t>  rring_;           // per slot [S]: ring index of the slot's list, -1 = on no list
    int32_t rhead_[kRripR], rtail_[kRripR];
    int rbase_ = 0;
    // per slot [S]
    std::vector<int32_t>  key_of_, prev_, next_;
    std::vector<uint64_t> stamp_;      // token-time stamp of the last use
    std::vector<uint64_t> pin_;        // epoch of the decode call that pinned the slot
    std::vector<int32_t>  ref_wave_;   // last wave of the current plan that reads the slot (valid when ref_epoch_ == epoch_)
    std::vector<uint64_t> ref_epoch_;
    std::vector<int32_t>  ltok_;       // last token of the current plan that routes to the slot's expert (valid when ltok_epoch_ == epoch_)
    std::vector<uint64_t> ltok_epoch_;
    std::vector<uint8_t>  linked_;
    // per key [L*E]
    std::vector<int32_t> slot_of_;
    // per layer [L]: intrusive list, head = least recently used
    std::vector<int32_t> head_, tail_, owned_;
    std::vector<int32_t> free_;        // stack of slots with no key
    uint64_t epoch_ = 0;
    // per-call scratch [E]
    std::vector<uint64_t> seen_;
    std::vector<int32_t>  last_, cnt_;
    std::vector<int32_t>  uniq_, hits_, miss_, touched_;
    std::vector<int32_t>  order_cnt_, order_out_;
    std::vector<int32_t>  plan_order_;   // compact mirror of one layer's intrusive list during plan_prefill
    MoeResidencyStats stats_;
};

// Routed-expert bit widths --moe-cache-slots has been verified on (gate_up bits, down bits): XeBit3 (3,3), XeBit4.3 (3,4),
// XeBit4.9 (4,4). The cache moves per-expert byte ranges without looking at the layout, so the limit is the set of kernel
// pairs checked against the resident path, not a copy-code constraint. (4,3) has no checkpoint and no parity run.
inline bool moe_cache_bits_supported(int gate_up_bits, int down_bits) {
    return (gate_up_bits == 3 && (down_bits == 3 || down_bits == 4)) || (gate_up_bits == 4 && down_bits == 4);
}

} // namespace xe2
