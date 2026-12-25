// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace xe2 {

// XE_NC_SHARED_PREFIX: anything but "0" lets slots copy prefixes from each other.
inline bool nc_share_prefix_enabled(const char* env) { return !env || env[0] != '0' || env[1] != '\0'; }

// The caller holds the slot-pool mutex; workers also take it to change the lineage cache of their slot.
//
// Prefix sharing: a checkpoint of any slot, busy or idle, can serve another slot when the KV rows below it are copied
// along. Those rows stay untouched for as long as the cache lists the checkpoint: its slot only writes behind it, and a
// slot that starts over or loses its memory drops the checkpoint first. The copy runs with mutex and engine held, so
// the source can neither be released nor written meanwhile.
template<class Cache>
struct NemoChonkSlot {
    using List = std::vector<std::unique_ptr<NemoChonkSlot>>;
    NemoChonkSlot(bool on, uint64_t bytes) : cache(on, bytes) {}
    Cache cache;
    bool busy = false;
    bool awaiting_admission = false; // reserved, no KV or live prefix in use
    bool may_hold_pages = false; // failed prefill and cache-off requests still map KV pages
    uint64_t last_used = 0;
    std::vector<int> computing; // prefix this slot is prefilling now and will checkpoint; empty = none
    bool computing_spec = false;
    int followers = 0;          // requests waiting to copy it

    // Reserve the slot before waiting for the engine. A writer may need the
    // old KV before this slot gets even its first admission attempt.
    void reserve() { busy = awaiting_admission = true; }

    template<class Pipeline>
    bool try_map(Pipeline& pipe, int slot, int tokens) {
        // TP can grow one rank before the other refuses or throws. Even a
        // cancelled waiter must leave those pages eligible for reclamation.
        if (pipe.tp2()) may_hold_pages = true;
        return pipe.slot_memory_fits(slot, tokens);
    }

    void finish(uint64_t& clock, bool admitted) {
        busy = awaiting_admission = false;
        computing.clear();
        // Admission can end before any pages are mapped. Preserve the previous
        // occupant's recency and page ownership when the waiter leaves early.
        if (!admitted) return;
        may_hold_pages = true;
        last_used = ++clock;
    }

    // Prefer a continuation; a short shared beginning does not justify losing a
    // longer conversation. Otherwise take the slot unused for longest.
    // A match of exactly `copyable` tokens (this request's system prefix, 0 without sharing) is no continuation: another
    // slot can copy them, and the conversation that holds them stays. A shorter match can still be one: clients that
    // place their own cache breakpoint move that prefix forward with every turn.
    static int pick(const List& slots, const std::vector<int>& key, int copyable = 0) {
        int best = -1, oldest = -1;
        long long best_gain = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& s = *slots[i];
            if (s.busy) continue;
            const int reusable = s.cache.reusable_len(key);
            const long long gain = reusable != copyable ? 2LL * reusable - s.cache.held_tokens() : 0;
            if (gain > best_gain) {
                best = (int)i;
                best_gain = gain;
            }
            if (oldest < 0 || s.last_used < slots[(std::size_t)oldest]->last_used) oldest = (int)i;
        }
        return best >= 0 ? best : oldest;
    }

    struct Source {
        int slot = -1;     // slot to copy from; -1 = none
        int len = 0;
        int wait = -1;     // slot of a request that is computing a longer shared prefix
    };
    // Where slot `self` gets more of `key` than its own cache holds.
    static Source find_source(const List& slots, int self, const std::vector<int>& key, bool need_spec) {
        Source best;
        const auto& me = *slots[(std::size_t)self];
        if (!me.cache.enabled()) return best;
        const int own = me.cache.reusable_len(key, need_spec);
        best.len = own;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if ((int)i == self) continue;
            const auto c = slots[i]->cache.shareable(key, need_spec);
            if (c.len > best.len && c.bytes <= me.cache.max_bytes()) {
                best.slot = (int)i;
                best.len = c.len;
            }
        }
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& c = slots[i]->computing;
            if ((int)i == self || (int)c.size() <= best.len || c.size() >= key.size()) continue;
            if (need_spec && !slots[i]->computing_spec) continue;
            if (std::equal(c.begin(), c.end(), key.begin())) best.wait = (int)i;
        }
        if (best.slot < 0) best.len = 0;
        return best;
    }

    // Caller also holds the engine. Copies the KV rows of `src` and takes its checkpoint over, so that the request's own
    // cache lookup finds it. False: nothing usable was copied and the slot starts empty.
    template<class Pipeline>
    static bool take_prefix(const List& slots, Pipeline& pipe, int self, const Source& src, const std::vector<int>& key,
                            bool need_spec) {
        auto& me = *slots[(std::size_t)self];
        const auto c = slots[(std::size_t)src.slot]->cache.shareable(key, need_spec);
        if (!c.snap || c.len != src.len) return false;
        // Asked first: a refusal must leave the slot's own prefix alone.
        if (!pipe.slot_prefix_mapped(src.slot, src.len) || !pipe.slot_prefix_mapped(self, src.len)) return false;
        me.cache.clear();
        pipe.copy_slot_prefix(src.slot, self, src.len);
        return me.cache.record_checkpoint(std::vector<int>(key.begin(), key.begin() + src.len), c.has_spec, c.bytes, *c.snap);
    }

    // Caller also holds the engine. Reclaim cancelled and cache-off requests first,
    // then evict the oldest unused conversation. A blocked admission can still hold old pages.
    // `spare`: slot the caller wants to copy a prefix from; it goes last.
    template<class Pipeline>
    static bool reclaim(const List& slots, Pipeline& pipe, int spare = -1) {
        int oldest = -1;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& s = *slots[i];
            if ((s.busy && !s.awaiting_admission) || !s.may_hold_pages) continue;
            if (s.cache.held_tokens() == 0) {
                oldest = (int)i;
                break;
            }
            if (oldest < 0 || oldest == spare ||
                ((int)i != spare && s.last_used < slots[(std::size_t)oldest]->last_used)) oldest = (int)i;
        }
        if (oldest < 0) return false;
        auto& victim = *slots[(std::size_t)oldest];
        victim.cache.invalidate_all();
        pipe.release_slot_memory(oldest);
        victim.may_hold_pages = false;
        return true;
    }
};

} // namespace xe2
