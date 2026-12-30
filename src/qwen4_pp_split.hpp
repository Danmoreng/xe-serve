// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pipeline-parallel stage split (--pp N) and the zero-config topology planner (--pp auto, --devices all).
// Pure host logic, so a CPU test covers it (tests/test_qwen4_pp_split_cpu.cpp).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace xe2 {

// Split of `layer_bytes` over stages whose usable VRAM is `usable[s]` (relative weights are enough), minimising the fullest stage
// (stage bytes / usable[s]). Every stage then fills the same fraction of its own card, so a 30.3 GiB and a 22.5 GiB card split
// the model 57 : 43. `front_extra` / `back_extra` are the VRAM bytes only the first / last stage hold (lm_head, final mixer).
// Returns usable.size() + 1 layer boundaries: stage s owns [b[s], b[s + 1]). Ties take the earliest cut, so it is deterministic.
// A complete positive `bandwidth` vector switches the DP to the fit-dominant latency/capacity cost used by topology-aware
// `--pp auto`; empty or unknown bandwidth preserves the original fill-only objective.
inline std::vector<int> pp_capacity_bounds(const std::vector<uint64_t>& layer_bytes, uint64_t front_extra, uint64_t back_extra,
                                           const std::vector<uint64_t>& usable, const std::vector<int>& bandwidth = {}) {
    const int L = (int)layer_bytes.size();
    const int pp = (int)usable.size();
    if (pp < 1 || pp > L) throw std::runtime_error("Fail-closed: --pp " + std::to_string(pp) + " needs 1.." + std::to_string(L) + " stages");
    if (!bandwidth.empty() && (int)bandwidth.size() != pp)
        throw std::runtime_error("Fail-closed: pipeline bandwidth vector size must match the stage count");
    for (uint64_t u : usable) if (u == 0) throw std::runtime_error("Fail-closed: a pipeline stage has no usable VRAM");
    std::vector<uint64_t> pre((size_t)L + 1, 0);
    for (int l = 0; l < L; ++l) pre[(size_t)l + 1] = pre[(size_t)l] + layer_bytes[(size_t)l];
    const uint64_t total_bytes = pre[(size_t)L] + front_extra + back_extra;
    bool bandwidth_known = !bandwidth.empty() && total_bytes > 0;
    uint64_t sum_bandwidth = 0;
    if (bandwidth_known) {
        for (int bw : bandwidth) {
            if (bw <= 0) bandwidth_known = false;
            else sum_bandwidth += (uint64_t)bw;
        }
    }
    auto cost = [&](int a, int b, int stage) -> double {   // layers [a, b) as stage `stage`
        const uint64_t bytes = pre[(size_t)b] - pre[(size_t)a] + (stage == 0 ? front_extra : 0) + (stage == pp - 1 ? back_extra : 0);
        const double fill = (double)bytes / (double)usable[(size_t)stage];
        if (!bandwidth_known) return fill;
        if (fill > 1.0) return 2.0 + fill;   // fitting dominates latency/capacity balance
        const double time = ((double)bytes / (double)bandwidth[(size_t)stage]) *
                            ((double)sum_bandwidth / (double)total_bytes);
        return 0.5 * (fill + time / (1.0 + time));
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
    // TP-sharded linear/state projections inside layer_bytes (Q/K/V/O, GDN in/out projections).
    // Norms, HC, router, shared expert, indexer and PLE stay replicated under SP-MoE (#535 H1).
    std::vector<uint64_t> layer_tp_shardable_bytes;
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

struct PPCensusTensor {
    std::string name;
    uint64_t nbytes = 0;
    std::vector<uint64_t> shape;
};

inline bool pp_census_ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

inline std::string pp_census_strip_suffix(const std::string& s, const char* suffix) {
    return s.substr(0, s.size() - std::strlen(suffix));
}

inline bool pp_census_direct_bf16_proj(const std::string& prefix) {
    return pp_census_ends_with(prefix, ".ple.key_proj") || pp_census_ends_with(prefix, ".ple.value_proj") ||
           pp_census_ends_with(prefix, ".self_attn.indexer.index_qk_proj");
}

inline uint64_t pp_census_align64(uint64_t n) { return (n + 63) & ~uint64_t{63}; }

inline bool pp_census_is_kroq_header(const std::string& name) {
    return pp_census_ends_with(name, ".kroq_v1.header") || pp_census_ends_with(name, ".kroq.header") ||
           pp_census_ends_with(name, ".xefitq_v4p1.header") || pp_census_ends_with(name, ".xefitq_v4.header") ||
           pp_census_ends_with(name, ".xefitq.header");
}

inline bool pp_census_is_kroq_zipf_header(const std::string& name) {
    return pp_census_ends_with(name, ".kroq_v1_zipf.header") || pp_census_ends_with(name, ".kroq_zipf.header") ||
           pp_census_ends_with(name, ".kroq.zipf.header") || pp_census_ends_with(name, ".krz1.header") ||
           pp_census_ends_with(name, ".xefitq_v4p1_zipf.header") || pp_census_ends_with(name, ".xefitq_zipf.header") ||
           pp_census_ends_with(name, ".xez4.header");
}

inline bool pp_census_is_kroq_meta_only(const std::string& name) {
    return pp_census_is_kroq_header(name) || pp_census_is_kroq_zipf_header(name) ||
           pp_census_ends_with(name, ".s_row") || pp_census_ends_with(name, ".g_scale") ||
           pp_census_ends_with(name, ".warped_lut_s8") ||
           pp_census_ends_with(name, ".tier_bpw_n16") || pp_census_ends_with(name, ".tier_offsets");
}

// Tensor names whose device weights are sliced across TP ranks in Qwen4Engine::load_weights (#535 H1).
// Shared experts are replicated when SP-MoE is active, so they intentionally stay out of this list.
inline bool pp_census_is_tp_sharded_tensor(const std::string& name) {
    static constexpr const char* kMarkers[] = {
        ".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.o_proj",
        ".linear_attn.in_proj_qkv", ".linear_attn.in_proj_z", ".linear_attn.in_proj_a",
        ".linear_attn.in_proj_b", ".linear_attn.out_proj", ".linear_attn.conv1d",
        ".linear_attn.A_log", ".linear_attn.dt_bias",
    };
    for (const char* marker : kMarkers) {
        if (name.find(marker) != std::string::npos) return true;
    }
    return false;
}

// Device-resident byte census used by explicit --pp and --pp auto. EXL3 needs its loader contract rather
// than raw-file bytes: .mul1 is host-only metadata, scales are always uploaded as uint16, dense spine
// projections with bits2 >= 12 can become int8_had128 under the default XE_EXL3_DENSE_I8 path, and the
// small PLE/QSA-indexer side projections are unpacked to BF16. Routed experts repack bit-for-bit.
// KroQ (KRQ1/KRZ1 + legacy XEV4/XEZ4) folds .s_row/.g_scale into FP16 .svh, drops host-only headers/
// Zipf tables, expands linear .suh_bit1 to BF16 on device (16x), and counts tied Zipf lm_head + inv_perm.
inline PPCensus pp_census_from_tensor_infos(const std::vector<PPCensusTensor>& infos, bool is_exl3,
                                            bool exl3_dense_i8, bool bf16_lm_head) {
    PPCensus c;
    bool is_kroq = false;
    if (!is_exl3) {
        for (const auto& t : infos) {
            if (pp_census_is_kroq_header(t.name) || pp_census_is_kroq_zipf_header(t.name)) {
                is_kroq = true;
                break;
            }
        }
    }
    auto parse_layer_idx = [&](const std::string& name, const std::string& prefix, int& out_layer) -> bool {
        if (name.compare(0, prefix.size(), prefix) != 0) return false;
        const char* p = name.c_str() + prefix.size();
        int layer = 0;
        bool digits = false;
        while (*p >= '0' && *p <= '9') { layer = layer * 10 + (*p - '0'); digits = true; ++p; }
        if (!digits || *p != '.') return false;
        out_layer = layer;
        return true;
    };
    std::string lp = "model.language_model.layers.";
    int L = 0;
    for (const auto& t : infos) {
        int layer = 0;
        if (parse_layer_idx(t.name, lp, layer)) L = std::max(L, layer + 1);
    }
    if (L == 0 && is_kroq) {
        for (const char* alt : {"model.layers.", "backbone.layers.", "layers."}) {
            int alt_l = 0;
            for (const auto& t : infos) {
                int layer = 0;
                if (parse_layer_idx(t.name, alt, layer)) alt_l = std::max(alt_l, layer + 1);
            }
            if (alt_l > 0) { lp = alt; L = alt_l; break; }
        }
    }
    c.layer_bytes.assign((size_t)L, 0);
    c.expert_bytes.assign((size_t)L, 0);
    c.layer_tp_shardable_bytes.assign((size_t)L, 0);

    std::unordered_set<std::string> exl3_i8_dense;
    std::unordered_set<std::string> exl3_bf16_direct;
    if (is_exl3) {
        for (const auto& t : infos) {
            if (!pp_census_ends_with(t.name, ".trellis") || t.shape.size() != 3) continue;
            const std::string prefix = pp_census_strip_suffix(t.name, ".trellis");
            const uint64_t K = t.shape[0] * 16;
            const uint64_t N = t.shape[1] * 16;
            const uint64_t bits2 = t.shape[2] / 8;
            if (pp_census_direct_bf16_proj(prefix)) {
                exl3_bf16_direct.insert(prefix);
            } else if (prefix != "lm_head" && prefix.find(".mlp.experts.") == std::string::npos &&
                       exl3_dense_i8 && bits2 >= 12 && (K % 128) == 0 && (N % 128) == 0) {
                exl3_i8_dense.insert(prefix);
            }
        }
    }

    auto census_bytes = [&](const PPCensusTensor& t) -> uint64_t {
        if (is_kroq) {
            if (pp_census_is_kroq_meta_only(t.name)) return 0;
            const bool is_zipf = (t.name.find("zipf") != std::string::npos ||
                                  t.name.find(".krz1.") != std::string::npos ||
                                  t.name.find(".xez4.") != std::string::npos);
            if (!is_zipf && pp_census_ends_with(t.name, ".suh_bit1")) {
                return pp_census_align64(t.nbytes * 16ULL); // bit-1 suh expands to BF16 (2 B/elem) on device
            }
            return pp_census_align64(t.nbytes);
        }
        if (!is_exl3) return pp_census_align64(t.nbytes);
        if (pp_census_ends_with(t.name, ".mul1")) return 0;
        if (pp_census_ends_with(t.name, ".suh") || pp_census_ends_with(t.name, ".svh")) {
            const std::string prefix = pp_census_strip_suffix(t.name, pp_census_ends_with(t.name, ".suh") ? ".suh" : ".svh");
            if (exl3_i8_dense.count(prefix) || exl3_bf16_direct.count(prefix)) return 0;
            uint64_t elems = 1;
            for (uint64_t d : t.shape) elems *= d;
            return pp_census_align64(elems * 2);   // every EXL3 scale copy is resident as uint16
        }
        if (pp_census_ends_with(t.name, ".trellis") && t.shape.size() == 3) {
            const std::string prefix = pp_census_strip_suffix(t.name, ".trellis");
            const uint64_t K = t.shape[0] * 16;
            const uint64_t N = t.shape[1] * 16;
            if (exl3_i8_dense.count(prefix)) return pp_census_align64(K * N + N * 4);
            if (exl3_bf16_direct.count(prefix)) return pp_census_align64(K * N * 2);
        }
        return pp_census_align64(t.nbytes);
    };

    bool saw_zipf_inv_perm = false;
    bool has_explicit_lm_head = false;
    if (is_kroq) {
        for (const auto& t : infos) {
            if (t.name.compare(0, 8, "lm_head.") == 0 || t.name.compare(0, 7, "output.") == 0 ||
                t.name.compare(0, 5, "head.") == 0) {
                has_explicit_lm_head = true;
            }
            if (pp_census_ends_with(t.name, ".inv_perm")) saw_zipf_inv_perm = true;
        }
    }

    for (const auto& t : infos) {
        const uint64_t bytes = census_bytes(t);
        if (bytes == 0) continue;
        int layer = 0;
        if (parse_layer_idx(t.name, lp, layer)) {
            if (layer >= 0 && layer < L) {
                c.layer_bytes[(size_t)layer] += bytes;
                if (t.name.find(".mlp.experts.") != std::string::npos || t.name.find(".experts.") != std::string::npos) {
                    c.expert_bytes[(size_t)layer] += bytes;
                } else if (pp_census_is_tp_sharded_tensor(t.name)) {
                    c.layer_tp_shardable_bytes[(size_t)layer] += bytes;
                }
            }
            continue;
        }
        // lm_head runs as per-row INT8 by default for dense checkpoints; EXL3/KroQ keep compressed layout.
        if (!is_exl3 && !is_kroq && t.name == "lm_head.weight") {
            c.back_extra += t.nbytes / (bf16_lm_head ? 1 : 2);
        } else if (t.name.compare(0, 8, "lm_head.") == 0 ||
                   (is_kroq && (t.name.compare(0, 7, "output.") == 0 || t.name.compare(0, 5, "head.") == 0))) {
            c.back_extra += bytes;
            if (is_kroq && !saw_zipf_inv_perm && pp_census_ends_with(t.name, ".row_scale")) {
                c.back_extra += pp_census_align64(t.nbytes * 2ULL); // host-built uint32 inv_perm [V]
            }
        } else if (is_kroq && !has_explicit_lm_head &&
                   (t.name.find("embed_tokens.") != std::string::npos ||
                    t.name.find("tok_embeddings.") != std::string::npos) &&
                   (t.name.find("zipf") != std::string::npos || t.name.find(".krz1.") != std::string::npos ||
                    t.name.find(".xez4.") != std::string::npos)) {
            c.back_extra += bytes;
            if (!saw_zipf_inv_perm && pp_census_ends_with(t.name, ".row_scale")) {
                c.back_extra += pp_census_align64(t.nbytes * 2ULL); // host-built uint32 inv_perm [V]
            }
        }
    }
    return c;
}

struct PPDevice {
    int index = 0;            // Level Zero device index
    uint64_t vram_bytes = 0;  // total device memory (after any --vram-cap simulation)
    int bandwidth_gbps = 0;   // nominal memory bandwidth, zero means unknown
};

enum class PPCacheMode { Auto, Off, On };   // --moe-cache-slots absent, off, N|auto

struct PPPlan {
    std::vector<int> devices;             // pipeline order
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
    std::vector<int> bandwidth;
    bandwidth.reserve(devs.size());
    for (const auto& d : devs) {
        p.devices.push_back(d.index);
        p.stage_usable.push_back(pp_usable_bytes(d.vram_bytes));
        bandwidth.push_back(d.bandwidth_gbps);
    }
    const std::vector<uint64_t> w = cache ? c.without_experts() : c.layer_bytes;
    std::vector<uint64_t> dp_usable = p.stage_usable;
    if (cache) {
        for (uint64_t& u : dp_usable) {
            if (u > kPPMinSlotRoomBytes) u -= kPPMinSlotRoomBytes;   // keep slot room out of the DP weight budget when possible
        }
    }
    p.bounds = pp_capacity_bounds(w, c.front_extra, c.back_extra, dp_usable, bandwidth);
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

inline bool pp_device_stronger(const PPDevice& a, const PPDevice& b) {
    if (a.vram_bytes != b.vram_bytes) return a.vram_bytes > b.vram_bytes;
    if (a.bandwidth_gbps != b.bandwidth_gbps) return a.bandwidth_gbps > b.bandwidth_gbps;
    return a.index < b.index;
}

// Pipeline order for a selected set. Unknown bandwidth keeps the legacy ordinal order.
// When every card reports bandwidth, the two strongest cards close the pipeline ends and
// the strongest sits at the heavier end extra (normally the lm_head end); homogeneous
// rigs retain ascending ordinals so their plans stay stable across reboots.
inline std::vector<PPDevice> pp_pipeline_order(std::vector<PPDevice> pick, const PPCensus& c) {
    std::sort(pick.begin(), pick.end(), [](const PPDevice& a, const PPDevice& b) { return a.index < b.index; });
    if (pick.size() < 2) return pick;
    bool bandwidth_known = true;
    for (const auto& d : pick) bandwidth_known = bandwidth_known && d.bandwidth_gbps > 0;
    if (!bandwidth_known) return pick;
    bool homogeneous = true;
    for (size_t i = 1; i < pick.size(); ++i) {
        homogeneous = homogeneous && pick[i].vram_bytes == pick[0].vram_bytes &&
                      pick[i].bandwidth_gbps == pick[0].bandwidth_gbps;
    }
    if (homogeneous) return pick;
    std::stable_sort(pick.begin(), pick.end(), pp_device_stronger);
    std::vector<PPDevice> out;
    out.reserve(pick.size());
    const bool strongest_at_back = c.back_extra >= c.front_extra;
    if (pick.size() == 2) {
        out.push_back(pick[strongest_at_back ? 1 : 0]);
        out.push_back(pick[strongest_at_back ? 0 : 1]);
        return out;
    }
    out.push_back(pick[strongest_at_back ? 1 : 0]);
    for (size_t i = 2; i < pick.size(); ++i) out.push_back(pick[i]);
    out.push_back(pick[strongest_at_back ? 0 : 1]);
    return out;
}

// Picks the topology for `--pp auto` over the candidate GPUs `pool`:
//   1. The whole model fits on one GPU (the one with the most VRAM): pp = 1.
//   2. Otherwise the fewest GPUs that hold it resident: the k largest cards, split by usable VRAM.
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
    // Candidates by capacity, then bandwidth, lower index on ties.
    std::vector<PPDevice> by_size = pool;
    std::stable_sort(by_size.begin(), by_size.end(), pp_device_stronger);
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
            pick = pp_pipeline_order(pick, c);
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
    std::vector<PPDevice> all(by_size.begin(), by_size.begin() + std::min<size_t>(by_size.size(), (size_t)L));
    all = pp_pipeline_order(all, c);
    PPPlan p = pp_make_plan(c, all, true);
    if (!pp_plan_fits(p, kPPMinSlotRoomBytes))
        throw std::runtime_error("Fail-closed: even with the expert cache the non-expert weights need " +
                                 gib(std::accumulate(p.stage_bytes.begin(), p.stage_bytes.end(), uint64_t{0})) + " GiB but the selected GPUs offer " +
                                 gib(sum) + " GiB usable");
    return p;
}

} // namespace xe2
