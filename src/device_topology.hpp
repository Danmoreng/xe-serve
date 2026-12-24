// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// CPU-only multi-GPU topology selection. The Level Zero discovery in main.cpp fills this
// value type; every ordering, fit and validation decision is testable without a GPU.

#include <algorithm>
#include <charconv>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace xe2 {

struct TopologyGpu {
    int index = 0;                    // Level Zero device ordinal
    uint64_t vram_bytes = 0;          // zero means unknown
    int bandwidth_gbps = 0;           // nominal memory bandwidth, zero means unknown
    bool has_display = false;
    std::vector<int> peers{};         // ordinals reachable in both directions
};

inline std::string battlemage_arch(uint32_t device) {
    //   0xE20x / 0xE21x -> bmg_g21 (Arc B570 / B580 / Pro B50 / Pro B60)
    //   0xE22x          -> bmg_g31 (Arc Pro B65 / B65 Super / Pro B70, incl. 0xE223)
    const uint32_t masked = device & 0xFFF0u;
    if (masked == 0xE200u || masked == 0xE210u) return "bmg_g21";
    if (masked == 0xE220u) return "bmg_g31";
    return {};
}

inline std::string integrated_xe_arch(uint32_t device) {
    //   0x64A0..0x64BF -> lnl_m (Lunar Lake Xe2-LPG, Arc 130V / 140V)
    //   0xB080..0xB0BF -> ptl   (Panther Lake Xe3-LPG, Arc B390)
    if ((device & 0xFFE0u) == 0x64A0u) return "lnl_m";
    if ((device & 0xFFC0u) == 0xB080u) return "ptl";
    return {};
}

inline int gpu_bandwidth_gbps(uint32_t pci) {
    if ((pci & 0xFFF0u) == 0xE220u) return 608;   // Arc Pro B65 / B65 Super / B70
    if (pci == 0xE20Cu) return 380;               // Arc B570
    if (pci == 0xE20Bu || pci == 0xE211u) return 456; // Arc B580 / Arc Pro B60
    if (pci == 0xE212u) return 224;               // Arc Pro B50
    if ((pci & 0xFFE0u) == 0x64A0u) return 136;   // Lunar Lake Xe2-LPG iGPU (LPDDR5X UMA)
    if ((pci & 0xFFC0u) == 0xB080u) return 136;   // Panther Lake Xe3-LPG iGPU (LPDDR5X UMA)
    return 0;
}

inline std::string topology_ids(const std::vector<int>& ids) {
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) out += (i ? "," : "") + std::to_string(ids[i]);
    return out;
}

// Strict parser for an actual --devices CSV. `auto`, `all` and an omitted flag are mode
// selectors handled by main; this function deliberately accepts numeric tokens only.
inline std::vector<int> parse_device_ids(const std::string& csv) {
    std::vector<int> out;
    auto invalid = [&](const std::string& why) {
        throw std::runtime_error("--devices expects comma-separated nonnegative GPU ordinals (" + why + " in '" + csv + "')");
    };
    if (csv.empty()) invalid("empty CSV");
    size_t p = 0;
    while (true) {
        const size_t c = csv.find(',', p);
        const std::string tok = (c == std::string::npos) ? csv.substr(p) : csv.substr(p, c - p);
        if (tok.empty()) invalid("empty token");
        bool digits = true;
        for (char ch : tok) digits = digits && ch >= '0' && ch <= '9';
        if (!digits) invalid("negative or non-digit token");
        int value = 0;
        const char* first = tok.data();
        const char* last = tok.data() + tok.size();
        const auto parsed = std::from_chars(first, last, value);
        if (parsed.ec != std::errc() || parsed.ptr != last) invalid("out-of-range ordinal");
        if (std::find(out.begin(), out.end(), value) != out.end()) invalid("duplicate ordinal " + std::to_string(value));
        out.push_back(value);
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return out;
}

inline const char* tp_matched_devices_hint() {
    return "use --devices <matched_ids> for --tp, or use --pp auto --devices all for a heterogeneous pipeline";
}

inline void validate_tp_memory_match(const std::vector<TopologyGpu>& gpus, const std::vector<int>& ids) {
    uint64_t lo = UINT64_MAX, hi = 0;
    for (int id : ids) {
        const auto it = std::find_if(gpus.begin(), gpus.end(), [&](const TopologyGpu& g) { return g.index == id; });
        if (it == gpus.end()) continue;
        if (it->vram_bytes == 0) {
            throw std::runtime_error("Fail-closed: --tp needs known VRAM sizes, but GPU " + std::to_string(id) +
                                     " reports unknown memory; " + tp_matched_devices_hint());
        }
        lo = std::min(lo, it->vram_bytes);
        hi = std::max(hi, it->vram_bytes);
    }
    if (lo != UINT64_MAX && lo * 100ULL < hi * 85ULL) {
        throw std::runtime_error("Fail-closed: --tp GPUs must have VRAM sizes matched within 15% (selected range is " +
                                 std::to_string(lo >> 20) + ".." + std::to_string(hi >> 20) +
                                 " MiB); " + tp_matched_devices_hint());
    }
}

inline bool topology_full_p2p_clique(const std::vector<TopologyGpu>& pool, const std::vector<int>& ids) {
    for (int a : ids) {
        const auto ga = std::find_if(pool.begin(), pool.end(), [&](const TopologyGpu& g) { return g.index == a; });
        if (ga == pool.end()) return false;
        for (int b : ids) {
            if (a == b) continue;
            if (std::find(ga->peers.begin(), ga->peers.end(), b) == ga->peers.end()) return false;
        }
    }
    return true;
}

inline bool topology_stronger(const TopologyGpu& a, const TopologyGpu& b) {
    if (a.vram_bytes != b.vram_bytes) return a.vram_bytes > b.vram_bytes;
    if (a.bandwidth_gbps != b.bandwidth_gbps) return a.bandwidth_gbps > b.bandwidth_gbps;
    if (a.has_display != b.has_display) return !a.has_display;
    return a.index < b.index;
}

inline std::vector<TopologyGpu> topology_ranked(std::vector<TopologyGpu> pool) {
    std::stable_sort(pool.begin(), pool.end(), topology_stronger);
    return pool;
}

// Select GPU ordinals from `pool`. `count == 0` means the whole pool. Explicit ids keep
// the user's order; automatic non-TP selection ranks capacity, bandwidth, display-free
// operation, then lower ordinal. Automatic TP enumerates K-subsets recursively, requires
// known VRAM matched within 15%, and ranks the subset lexicographically by
// (min VRAM, min bandwidth, full mutual P2P clique, -display count, total VRAM, total bandwidth),
// then orders the chosen ranks strongest-first. A subset without a full clique remains eligible as
// the host-USM fallback, but loses to a clique.
inline std::vector<int> select_devices(const std::vector<TopologyGpu>& pool, const std::vector<int>& explicit_ids,
                                       int count, bool tp) {
    if (pool.empty()) throw std::runtime_error("Fail-closed: GPU topology selection found an empty device pool");
    if (count < 0) throw std::runtime_error("Fail-closed: topology device count must not be negative");
    if (tp && count <= 0) throw std::runtime_error("Fail-closed: --tp count must be positive");
    if (tp && count != 1 && count != 2 && count != 4)
        throw std::runtime_error("Fail-closed: --tp topology supports exactly 1, 2 or 4 GPUs (got " + std::to_string(count) + ")");

    if (!explicit_ids.empty()) {
        for (size_t i = 0; i < explicit_ids.size(); ++i) {
            for (size_t j = i + 1; j < explicit_ids.size(); ++j) {
                if (explicit_ids[i] == explicit_ids[j])
                    throw std::runtime_error("Fail-closed: --devices lists GPU " + std::to_string(explicit_ids[i]) + " twice");
            }
            const bool present = std::any_of(pool.begin(), pool.end(), [&](const TopologyGpu& g) { return g.index == explicit_ids[i]; });
            if (!present)
                throw std::runtime_error("Fail-closed: --devices lists GPU " + std::to_string(explicit_ids[i]) +
                                         ", but no such Level Zero GPU is visible");
        }
        if (count > 0 && (int)explicit_ids.size() != count) {
            throw std::runtime_error("Fail-closed: --devices count (" + std::to_string(explicit_ids.size()) +
                                     ") does not match requested topology size " + std::to_string(count));
        }
        if (tp) validate_tp_memory_match(pool, explicit_ids);
        return explicit_ids;
    }

    if (count == 0) count = (int)pool.size();
    if ((size_t)count > pool.size()) {
        throw std::runtime_error("Fail-closed: topology needs " + std::to_string(count) + " GPU" + (count == 1 ? "" : "s") +
                                 " but only " + std::to_string(pool.size()) + " are available");
    }

    if (!tp) {
        const auto ranked = topology_ranked(pool);
        std::vector<int> out;
        out.reserve((size_t)count);
        for (int i = 0; i < count; ++i) out.push_back(ranked[(size_t)i].index);
        return out;
    }

    std::vector<int> ord;
    ord.reserve(pool.size());
    for (const auto& g : pool) ord.push_back(g.index);
    std::sort(ord.begin(), ord.end());

    using Score = std::tuple<uint64_t, int, int, int, uint64_t, uint64_t>;
    bool have_best = false;
    Score best_score{};
    std::vector<int> best;
    std::vector<int> chosen;
    auto valid_memory_subset = [&]() {
        uint64_t lo = UINT64_MAX, hi = 0;
        for (int id : chosen) {
            const auto& g = *std::find_if(pool.begin(), pool.end(), [&](const TopologyGpu& x) { return x.index == id; });
            if (g.vram_bytes == 0) return false;
            lo = std::min(lo, g.vram_bytes);
            hi = std::max(hi, g.vram_bytes);
        }
        return lo * 100ULL >= hi * 85ULL;
    };
    auto score_subset = [&]() -> Score {
        uint64_t min_vram = UINT64_MAX, total_vram = 0;
        int min_bw = INT_MAX, total_bw = 0, displays = 0;
        for (int id : chosen) {
            const auto& g = *std::find_if(pool.begin(), pool.end(), [&](const TopologyGpu& x) { return x.index == id; });
            min_vram = std::min(min_vram, g.vram_bytes);
            total_vram += g.vram_bytes;
            min_bw = std::min(min_bw, g.bandwidth_gbps);
            total_bw += g.bandwidth_gbps;
            displays += g.has_display ? 1 : 0;
        }
        return Score{min_vram, min_bw, topology_full_p2p_clique(pool, chosen) ? 1 : 0,
                     -displays, total_vram, (uint64_t)total_bw};
    };
    auto enumerate = [&](auto&& self, size_t pos) -> void {
        const size_t need = (size_t)count - chosen.size();
        if (need == 0) {
            if (!valid_memory_subset()) return;
            const Score s = score_subset();
            const bool better = !have_best || s > best_score ||
                                (!(best_score < s) && !(s < best_score) && chosen < best);
            if (better) {
                have_best = true;
                best_score = s;
                best = chosen;
            }
            return;
        }
        if (ord.size() - pos < need) return;
        for (size_t i = pos; i + need <= ord.size(); ++i) {
            chosen.push_back(ord[i]);
            self(self, i + 1);
            chosen.pop_back();
        }
    };
    enumerate(enumerate, 0);
    if (!have_best) {
        throw std::runtime_error("Fail-closed: no " + std::to_string(count) +
                                 "-GPU --tp subset has known VRAM sizes matched within 15%; " + tp_matched_devices_hint());
    }
    std::stable_sort(best.begin(), best.end(), [&](int a, int b) {
        const auto& ga = *std::find_if(pool.begin(), pool.end(), [&](const TopologyGpu& x) { return x.index == a; });
        const auto& gb = *std::find_if(pool.begin(), pool.end(), [&](const TopologyGpu& x) { return x.index == b; });
        return topology_stronger(ga, gb);
    });
    return best;
}

} // namespace xe2
