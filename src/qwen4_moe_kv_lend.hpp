// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Elastic KV <-> MoE page lending (--moe-kv-lend). Pure host code: no Level Zero, so CPU tests drive it.
//
// The unified KV pool (--kv-unified) maps 2 MiB physical chunks on demand up to a fixed cap. While contexts are
// short most of that cap is unmapped. With lending, the routed-expert slab of one residency class is a virtual
// range: slots [0, s_base) sit on fixed pages mapped at init, slots [s_base, s_max) are mapped from the KV pool's
// free chunks. The engine grows the lent slots while the pool has headroom and takes them back, after a full
// device drain, before the KV pool maps pages for a growing prompt.
//
// Budget rule (all counts in pool chunks; free = chunks the pool can still hand out):
//   grow     only while free stays >= reserve after the growth, in whole quanta of slots;
//   reclaim  before KV maps `need` chunks, release lent slots until free >= need + reserve (or nothing is lent).
// Lent chunks come out of the pool's own cap, so lending never adds device memory beyond the cap the KV pool was
// sized to, and KV never fails because of a loan: the reclaim runs first. KV admission (kv_pool_admission.hpp)
// counts against the full cap and does not see the loan at all.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// --moe-kv-lend / XE_MOE_KV_LEND: exactly "0" or "1". Null (unset) is off; anything else fails closed.
inline bool parse_moe_kv_lend(const char* value, const char* what = "XE_MOE_KV_LEND") {
    if (value == nullptr) return false;
    const std::string v(value);
    if (v == "0") return false;
    if (v == "1") return true;
    throw std::runtime_error(std::string("Fail-closed: ") + what + " must be 0 or 1 (got '" + v + "')");
}

// Lending moves whole quanta of slots (hysteresis: a grow or a reclaim moves at least this many unless at a bound).
inline constexpr int kMoeKvLendQuantum = 64;

// Pool pages never lent: 1/16 of the pool, at least 32 pages (64 MiB at 2 MiB pages).
inline uint64_t moe_kv_lend_reserve_chunks(uint64_t pool_chunks) { return std::max<uint64_t>(32, pool_chunks / 16); }

// Largest slot count S with S * per_expert[t] <= limit_bytes for every tensor t (one slab per tensor).
inline int moe_lend_slot_cap(const std::vector<uint64_t>& per_expert, uint64_t limit_bytes) {
    uint64_t cap = INT32_MAX;
    for (uint64_t pe : per_expert) {
        if (pe == 0) throw std::invalid_argument("moe_lend_slot_cap: zero-byte expert tensor");
        cap = std::min(cap, limit_bytes / pe);
    }
    return (int)cap;
}

// Class that borrows KV pages. Mixed-bitrate checkpoints have one residency class per expert shape; the class with the
// most layers benefits most from extra slots. The first one wins a tie.
inline size_t moe_lend_class_index(const std::vector<size_t>& layers_per_class) {
    if (layers_per_class.empty()) throw std::invalid_argument("moe_lend_class_index: no residency class");
    return (size_t)(std::max_element(layers_per_class.begin(), layers_per_class.end()) - layers_per_class.begin());
}

// Slab geometry of one elastic residency class. Tensor t's slot s lives at [s * pe_t, (s + 1) * pe_t) of its range.
struct MoeLendGeometry {
    int s_base = 0;                    // slots on fixed pages (always mapped)
    int s_max = 0;                     // slots the virtual range can hold
    uint64_t chunk_bytes = 0;          // pool page size
    std::vector<uint64_t> per_expert;  // bytes per slot of each tensor slab

    void validate() const {
        if (s_base < 1 || s_max < s_base) throw std::invalid_argument("MoeLendGeometry: need 1 <= s_base <= s_max");
        if (chunk_bytes == 0 || per_expert.empty()) throw std::invalid_argument("MoeLendGeometry: empty geometry");
        for (uint64_t pe : per_expert) if (pe == 0) throw std::invalid_argument("MoeLendGeometry: zero-byte expert tensor");
    }
    int max_extra() const { return s_max - s_base; }
    // Pages tensor t has mapped when `n_extra` slots are lent (fixed pages included).
    uint64_t tensor_chunks(size_t t, int n_extra) const {
        return ((uint64_t)(s_base + n_extra) * per_expert[t] + chunk_bytes - 1) / chunk_bytes;
    }
    uint64_t fixed_chunks(size_t t) const { return tensor_chunks(t, 0); }
    // Pool chunks that `n_extra` lent slots occupy, over every tensor.
    uint64_t lend_chunks(int n_extra) const {
        uint64_t total = 0;
        for (size_t t = 0; t < per_expert.size(); ++t) total += tensor_chunks(t, n_extra) - fixed_chunks(t);
        return total;
    }
    // Largest n in [0, max_extra] with lend_chunks(n) <= budget. lend_chunks is monotone in n.
    int extra_within(uint64_t budget) const {
        int lo = 0, hi = max_extra();
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            if (lend_chunks(mid) <= budget) lo = mid; else hi = mid - 1;
        }
        return lo;
    }
};

struct MoeKvLendStats {
    uint64_t grows = 0, reclaims = 0;            // committed changes
    uint64_t slots_grown = 0, slots_reclaimed = 0;
    int max_lent = 0;
};

// Decides how many slots are lent. The engine applies a target (map or drain + evict + unmap) and then commits it.
class MoeKvLender {
public:
    MoeKvLender(MoeLendGeometry g, uint64_t reserve_chunks, int quantum)
        : g_(std::move(g)), reserve_(reserve_chunks), quantum_(quantum) {
        g_.validate();
        if (quantum_ < 1) throw std::invalid_argument("MoeKvLender: quantum must be >= 1");
    }

    const MoeLendGeometry& geometry() const { return g_; }
    uint64_t reserve_chunks() const { return reserve_; }
    int quantum() const { return quantum_; }
    int lent() const { return lent_; }
    int active_slots() const { return g_.s_base + lent_; }
    uint64_t lent_chunks() const { return g_.lend_chunks(lent_); }
    const MoeKvLendStats& stats() const { return stats_; }

    // Target after growth, given `free_chunks` the pool can hand out now. Returns lent() when growth is under one
    // quantum (hysteresis) or would leave less than the reserve free.
    int grow_target(uint64_t free_chunks) const {
        if (free_chunks <= reserve_ || lent_ >= g_.max_extra()) return lent_;
        int n = g_.extra_within(lent_chunks() + (free_chunks - reserve_));
        if (n < g_.max_extra()) n -= n % quantum_;
        return n >= lent_ + quantum_ || (n == g_.max_extra() && n > lent_) ? n : lent_;
    }

    // Target before KV maps `need_chunks`: the most slots that can stay lent with free + released >= need + reserve.
    // Rounded down to a quantum so the next KV growth finds headroom without another drain. 0 when even a full
    // reclaim leaves the pool short (the KV path then fails exactly as it would without lending).
    int reclaim_target(uint64_t free_chunks, uint64_t need_chunks) const {
        const uint64_t want = need_chunks + reserve_;
        if (lent_ == 0 || free_chunks >= want) return lent_;
        const uint64_t deficit = want - free_chunks;
        const uint64_t have = lent_chunks();
        if (deficit >= have) return 0;
        int n = std::min(lent_, g_.extra_within(have - deficit));
        n -= n % quantum_;
        return n;
    }

    void commit(int n) {
        if (n < 0 || n > g_.max_extra()) throw std::logic_error("MoeKvLender::commit: " + std::to_string(n) + " outside [0, " +
                                                                std::to_string(g_.max_extra()) + "]");
        if (n > lent_) { ++stats_.grows; stats_.slots_grown += (uint64_t)(n - lent_); }
        if (n < lent_) { ++stats_.reclaims; stats_.slots_reclaimed += (uint64_t)(lent_ - n); }
        lent_ = n;
        stats_.max_lent = std::max(stats_.max_lent, n);
    }

private:
    MoeLendGeometry g_;
    uint64_t reserve_ = 0;
    int quantum_ = 1;
    int lent_ = 0;
    MoeKvLendStats stats_;
};

} // namespace xe2
