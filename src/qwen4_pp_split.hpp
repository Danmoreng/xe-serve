// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pipeline-parallel stage split (--pp N) and the zero-config topology planner (--pp auto, --devices all).
// Pure host logic, so a CPU test covers it (tests/test_qwen4_pp_split_cpu.cpp).
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// Split of `layer_bytes` over stages whose usable VRAM is `usable[s]` (relative weights are enough), minimising the fullest stage
// (stage bytes / usable[s]). Every stage then fills the same fraction of its own card, so a 30.3 GiB and a 22.5 GiB card split
// the model 57 : 43. `front_extra` / `back_extra` are the VRAM bytes only the first / last stage hold (lm_head, final mixer).
// Returns usable.size() + 1 layer boundaries: stage s owns [b[s], b[s + 1]). Ties take the earliest cut, so it is deterministic.
inline std::vector<int> pp_capacity_bounds(const std::vector<uint64_t>& layer_bytes, uint64_t front_extra, uint64_t back_extra,
                                           const std::vector<uint64_t>& usable) {
    const int L = (int)layer_bytes.size();
    const int pp = (int)usable.size();
    if (pp < 1 || pp > L) throw std::runtime_error("Fail-closed: --pp " + std::to_string(pp) + " needs 1.." + std::to_string(L) + " stages");
    for (uint64_t u : usable) if (u == 0) throw std::runtime_error("Fail-closed: a pipeline stage has no usable VRAM");
    std::vector<uint64_t> pre((size_t)L + 1, 0);
    for (int l = 0; l < L; ++l) pre[(size_t)l + 1] = pre[(size_t)l] + layer_bytes[(size_t)l];
    auto cost = [&](int a, int b, int stage) -> double {   // fill fraction of layers [a, b) as stage `stage`
        const uint64_t bytes = pre[(size_t)b] - pre[(size_t)a] + (stage == 0 ? front_extra : 0) + (stage == pp - 1 ? back_extra : 0);
        return (double)bytes / (double)usable[(size_t)stage];
    };
    // best[k][i]: smallest possible fullest stage when the first i layers fill k stages.
    const double INF = 1e300;
    std::vector<std::vector<double>> best((size_t)pp + 1, std::vector<double>((size_t)L + 1, INF));
    std::vector<std::vector<int>> cut((size_t)pp + 1, std::vector<int>((size_t)L + 1, 0));
    for (int i = 1; i <= L; ++i) best[1][(size_t)i] = cost(0, i, 0);
    for (int k = 2; k <= pp; ++k) {
        for (int i = k; i <= L; ++i) {
            for (int j = k - 1; j < i; ++j) {
                if (best[(size_t)k - 1][(size_t)j] >= INF) continue;
                const double c = std::max(best[(size_t)k - 1][(size_t)j], cost(j, i, k - 1));
                if (c < best[(size_t)k][(size_t)i]) { best[(size_t)k][(size_t)i] = c; cut[(size_t)k][(size_t)i] = j; }
            }
        }
    }
    std::vector<int> b((size_t)pp + 1, 0);
    b[(size_t)pp] = L;
    for (int k = pp, i = L; k >= 2; --k) { b[(size_t)k - 1] = cut[(size_t)k][(size_t)i]; i = b[(size_t)k - 1]; }
    return b;
}

// Equal-capacity split: the byte-balanced split that explicit `--pp N` uses.
inline std::vector<int> pp_balanced_bounds(const std::vector<uint64_t>& layer_bytes, uint64_t front_extra, uint64_t back_extra, int pp) {
    if (pp < 1) throw std::runtime_error("Fail-closed: --pp " + std::to_string(pp) + " needs 1.." + std::to_string(layer_bytes.size()) + " stages");
    return pp_capacity_bounds(layer_bytes, front_extra, back_extra, std::vector<uint64_t>((size_t)pp, 1));
}

// ---- Zero-config topology (--pp auto, --devices all) ------------------------------------------------------------------------
// Device bytes the planner needs from the checkpoint headers. Embeddings and the n-gram PLE table live in host RAM, so they
// add nothing to `front_extra`; `back_extra` is the lm_head.
struct PPCensus {
    std::vector<uint64_t> layer_bytes;    // resident bytes per decoder layer (all tensors)
    std::vector<uint64_t> expert_bytes;   // routed-expert part of layer_bytes
    uint64_t front_extra = 0;
    uint64_t back_extra = 0;
    uint64_t resident_total() const {
        return std::accumulate(layer_bytes.begin(), layer_bytes.end(), uint64_t{0}) + front_extra + back_extra;
    }
    std::vector<uint64_t> without_experts() const {
        std::vector<uint64_t> w = layer_bytes;
        for (size_t l = 0; l < w.size() && l < expert_bytes.size(); ++l) w[l] -= expert_bytes[l];
        return w;
    }
};

struct PPDevice {
    int index = 0;            // Level Zero device index
    uint64_t vram_bytes = 0;  // total device memory (after any --vram-cap simulation)
};

enum class PPCacheMode { Auto, Off, On };   // --moe-cache-slots absent, off, N|auto

struct PPPlan {
    std::vector<int> devices;             // pipeline order (ascending device index)
    std::vector<int> bounds;              // devices.size() + 1 layer boundaries
    std::vector<uint64_t> stage_bytes;    // resident bytes each stage will hold (experts excluded when the cache is on)
    std::vector<uint64_t> stage_usable;   // VRAM each stage may use
    bool moe_cache = false;               // routed experts stream from host RAM through a VRAM slot cache
    bool resident = false;                // the whole model sits in VRAM, nothing streams
    int pp() const { return (int)devices.size(); }
};

// VRAM a stage keeps out of the weight budget: 1 GiB driver residency reserve (L0Runtime::check_vram_budget) plus the prefill
// arena and KV at the default --max-seq. Measured on Qwen3.8-Flash-Next-XeBit3: allocated minus census weights was 0.93 GiB per
// stage at --max-seq 8192 / chunk 2048; KV grows with --max-seq, so the planner takes 2 GiB for those.
constexpr uint64_t kPPStageReserveBytes = 3ULL << 30;
// With the expert cache on, a stage also needs room for slots: refuse when less than this remains after the non-expert weights.
constexpr uint64_t kPPMinSlotRoomBytes = 1ULL << 30;

inline uint64_t pp_usable_bytes(uint64_t vram_bytes) { return vram_bytes > kPPStageReserveBytes ? vram_bytes - kPPStageReserveBytes : 0; }

inline PPPlan pp_make_plan(const PPCensus& c, const std::vector<PPDevice>& devs, bool cache) {
    PPPlan p;
    p.devices.reserve(devs.size());
    for (const auto& d : devs) { p.devices.push_back(d.index); p.stage_usable.push_back(pp_usable_bytes(d.vram_bytes)); }
    const std::vector<uint64_t> w = cache ? c.without_experts() : c.layer_bytes;
    p.bounds = pp_capacity_bounds(w, c.front_extra, c.back_extra, p.stage_usable);
    const int n = p.pp();
    for (int k = 0; k < n; ++k) {
        uint64_t b = (k == 0 ? c.front_extra : 0) + (k == n - 1 ? c.back_extra : 0);
        for (int l = p.bounds[(size_t)k]; l < p.bounds[(size_t)k + 1]; ++l) b += w[(size_t)l];
        p.stage_bytes.push_back(b);
    }
    p.moe_cache = cache;
    return p;
}

inline bool pp_plan_fits(const PPPlan& p, uint64_t room) {
    for (size_t k = 0; k < p.stage_bytes.size(); ++k)
        if (p.stage_bytes[k] + room > p.stage_usable[k]) return false;
    return true;
}

// Picks the topology for `--pp auto` over the candidate GPUs `pool`:
//   1. The whole model fits on one GPU (the one with the most VRAM): pp = 1.
//   2. Otherwise the fewest GPUs that hold it resident: the k largest cards, in device order, split by usable VRAM.
//   3. Otherwise every candidate GPU runs a stage and the routed experts stream through the VRAM slot cache, unless the user
//      set `--moe-cache-slots off` (then it fails closed). An explicit cache request skips step 2 and uses every candidate.
// `cache == On` keeps the user's cache setting on every path. Resident and fully-resident-on-one-card choices never turn it on.
inline PPPlan pp_auto_plan(const PPCensus& c, std::vector<PPDevice> pool, PPCacheMode mode) {
    if (pool.empty()) throw std::runtime_error("Fail-closed: --pp auto found no Level Zero GPU");
    const int L = (int)c.layer_bytes.size();
    if (L < 1) throw std::runtime_error("Fail-closed: --pp auto found no decoder layers in the checkpoint");
    std::sort(pool.begin(), pool.end(), [](const PPDevice& a, const PPDevice& b) { return a.index < b.index; });
    for (size_t i = 1; i < pool.size(); ++i)
        if (pool[i].index == pool[i - 1].index) throw std::runtime_error("Fail-closed: --devices lists a GPU twice");
    pool.erase(std::remove_if(pool.begin(), pool.end(), [](const PPDevice& d) { return pp_usable_bytes(d.vram_bytes) == 0; }), pool.end());
    if (pool.empty()) throw std::runtime_error("Fail-closed: no selected GPU has VRAM beyond the per-stage reserve");
    // Candidates by capacity: largest first, lower index on ties.
    std::vector<PPDevice> by_size = pool;
    std::stable_sort(by_size.begin(), by_size.end(), [](const PPDevice& a, const PPDevice& b) { return a.vram_bytes > b.vram_bytes; });
    const uint64_t total = c.resident_total();
    if (total <= pp_usable_bytes(by_size[0].vram_bytes)) {
        PPPlan p;
        p.devices = {by_size[0].index};
        p.moe_cache = (mode == PPCacheMode::On);
        p.bounds = {0, L};
        p.stage_bytes = {p.moe_cache ? total - std::accumulate(c.expert_bytes.begin(), c.expert_bytes.end(), uint64_t{0}) : total};
        p.stage_usable = {pp_usable_bytes(by_size[0].vram_bytes)};
        p.resident = !p.moe_cache;
        return p;
    }
    const int max_k = std::min<int>((int)pool.size(), L);
    if (mode != PPCacheMode::On) {
        for (int k = 2; k <= max_k; ++k) {
            std::vector<PPDevice> pick(by_size.begin(), by_size.begin() + k);
            std::sort(pick.begin(), pick.end(), [](const PPDevice& a, const PPDevice& b) { return a.index < b.index; });
            PPPlan p = pp_make_plan(c, pick, false);
            if (pp_plan_fits(p, 0)) { p.resident = true; return p; }
        }
    }
    uint64_t sum = 0;
    for (const auto& d : pool) sum += pp_usable_bytes(d.vram_bytes);
    auto gib = [](uint64_t b) { return std::to_string((double)b / 1073741824.0).substr(0, 5); };
    if (mode == PPCacheMode::Off)
        throw std::runtime_error("Fail-closed: the model needs " + gib(total) + " GiB resident but the selected GPUs offer " + gib(sum) +
                                 " GiB usable, and --moe-cache-slots off forbids streaming experts from host RAM");
    std::vector<PPDevice> all(pool.begin(), pool.begin() + std::min<size_t>(pool.size(), (size_t)L));
    PPPlan p = pp_make_plan(c, all, true);
    if (!pp_plan_fits(p, kPPMinSlotRoomBytes))
        throw std::runtime_error("Fail-closed: even with the expert cache the non-expert weights need " +
                                 gib(std::accumulate(p.stage_bytes.begin(), p.stage_bytes.end(), uint64_t{0})) + " GiB but the selected GPUs offer " +
                                 gib(sum) + " GiB usable");
    return p;
}

} // namespace xe2
