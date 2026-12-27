// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Multi-GPU Tensor-Parallelism (--tp-probe) diagnostic helpers for `xe-serve doctor`.
// Pure CPU logic with an injectable link probe so every P2P, NUMA, queue-group, and
// VRAM-matching branch is unit-tested without requiring a live GPU.

#include "device_topology.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace xe2::doctor {

struct TpLinkMetrics {
    int gpu_a = 0;
    int gpu_b = 1;
    bool probed = false;
    bool p2p_ok = false;
    uint32_t compute_queues = 0;
    uint32_t copy_queues = 0;
    double p2p_64k_us = 0.0;
    double p2p_4m_gbps = 0.0;
    std::string error;
};

using TpLinkProbe = std::function<TpLinkMetrics(int, int)>;

template <class GpuVec>
inline std::vector<int> read_gpu_numa_nodes(const GpuVec& gpus) {
    std::vector<int> out;
    for (const auto& g : gpus) {
        if (!g.battlemage && !g.xe_igpu) continue;
        int nn = -1;
        std::ifstream nf(g.device_path / "numa_node");
        if (nf) nf >> nn;
        out.push_back(nn);
    }
    return out;
}

inline int tp_nominal_gpu_gb(uint64_t vram_bytes) {
    if (vram_bytes == 0) return 0;
    static constexpr int sizes[] = {10, 12, 16, 24, 32, 48, 64};
    const double gib = (double)vram_bytes / 1073741824.0;
    int best = 0;
    double best_dist = 1e100;
    for (int s : sizes) {
        const double d = std::abs((double)s - gib);
        if (d < best_dist) { best_dist = d; best = s; }
    }
    return best;
}

template <class ReportT, class AddCheckFn, class StatusEnum>
inline void add_mixed_topology_check_impl(ReportT& r, const std::vector<TopologyGpu>& cards,
                                          AddCheckFn&& add_check, StatusEnum st_pass) {
    if (cards.size() < 3) return;
    std::vector<TopologyGpu> ranked = topology_ranked(cards);
    const int strongest = tp_nominal_gpu_gb(ranked[0].vram_bytes);
    const int weakest = tp_nominal_gpu_gb(ranked.back().vram_bytes);
    if (strongest == 0 || weakest == 0 || strongest == weakest) return;
    size_t pair_end = 1;
    while (pair_end < ranked.size() && tp_nominal_gpu_gb(ranked[pair_end].vram_bytes) == strongest) ++pair_end;
    if (pair_end < 2 || pair_end >= ranked.size()) return;
    std::vector<int> pair;
    try { pair = select_devices(cards, {}, 2, true); } catch (...) { return; }
    if (pair.size() != 2) return;
    const TopologyGpu& aux = ranked.back();
    uint64_t nominal = 0;
    for (const auto& g : cards) if (g.vram_bytes > 0) nominal += (uint64_t)tp_nominal_gpu_gb(g.vram_bytes);
    const std::string pair_ids = topology_ids(pair);
    std::ostringstream detail;
    detail << "Nominal pooled capacity: " << nominal << " GB across " << cards.size() << " GPUs. "
           << "Keep the matched pair on the tensor-parallel endpoint and the auxiliary card free for a second serving lane.\n"
           << "A. Unified heterogeneous pipeline\n"
           << "  xe-serve serve --model \"$POOLED_MODEL\" --pp auto --devices all\n"
           << "B. Dual-server split fleet (run separately)\n"
           << "  xe-serve serve --model \"$FLAGSHIP_MODEL\" --tp 2 --devices " << pair_ids << " --port 8000\n"
           << "  xe-serve serve --model \"$CODING_MODEL\" --devices " << aux.index << " --port 8001";
    add_check(r, "gpu.mixed_topology", "gpu", st_pass,
              "Mixed GPU host: matched pair " + pair_ids + " plus auxiliary GPU " + std::to_string(aux.index),
              detail.str(), "");
}

template <class ReportT, class AddCheckFn, class StatusEnum>
inline void add_tp_probe_checks(ReportT& r,
                                const std::vector<TopologyGpu>& cards,
                                const std::vector<int>& numa_nodes,
                                const TpLinkProbe& link_probe,
                                AddCheckFn&& add_check,
                                StatusEnum st_pass,
                                StatusEnum st_warn) {
    if (cards.size() < 2) {
        add_check(r, "gpu.tp_probe", "multi_gpu", st_pass,
                  "Single GPU visible; --tp-probe requires at least 2 GPUs",
                  "Multi-GPU TP/P2P checks were skipped because fewer than 2 Level Zero GPUs are visible.",
                  "");
        return;
    }

    std::vector<int> pair;
    try {
        pair = select_devices(cards, {}, 2, true);
    } catch (const std::exception& e) {
        add_check(r, "gpu.tp_probe.match", "multi_gpu", st_warn,
                  "No VRAM-matched GPU pair available for --tp 2",
                  e.what(),
                  "Use --pp auto --devices all for heterogeneous GPUs, or match VRAM sizes within 15% for --tp 2.");
        return;
    }

    const int ga = pair[0];
    const int gb = pair[1];
    const bool clique = topology_full_p2p_clique(cards, pair);
    if (clique) {
        add_check(r, "gpu.tp_probe.clique", "multi_gpu", st_pass,
                  "GPUs " + std::to_string(ga) + "," + std::to_string(gb) + " form a mutual Level Zero P2P clique",
                  "Bidirectional zeDeviceCanAccessPeer succeeded on the VRAM-matched TP=2 pair.",
                  "");
    } else {
        add_check(r, "gpu.tp_probe.clique", "multi_gpu", st_warn,
                  "GPUs " + std::to_string(ga) + "," + std::to_string(gb) + " do not expose mutual P2P",
                  "TP=2 will fall back to pinned host-USM staging, adding AllReduce latency vs direct P2P.",
                  "Verify Resizable BAR / Above 4G Decoding and ACS/IOMMU settings in BIOS or kernel cmdline.");
    }

    if (ga >= 0 && gb >= 0 &&
        static_cast<size_t>(ga) < numa_nodes.size() &&
        static_cast<size_t>(gb) < numa_nodes.size()) {
        const int na = numa_nodes[static_cast<size_t>(ga)];
        const int nb = numa_nodes[static_cast<size_t>(gb)];
        if (na >= 0 && nb >= 0 && na != nb) {
            add_check(r, "gpu.tp_probe.numa", "multi_gpu", st_warn,
                      "TP=2 GPUs span different NUMA nodes (" + std::to_string(na) + " vs " + std::to_string(nb) + ")",
                      "Cross-die / cross-socket PCIe traffic adds P2P AllReduce latency on small decode batches.",
                      "Place both Arc GPUs on PCIe slots attached to the same CPU die/NUMA node if your board allows it.");
        } else if (na >= 0 && nb >= 0) {
            add_check(r, "gpu.tp_probe.numa", "multi_gpu", st_pass,
                      "TP=2 GPUs share NUMA node " + std::to_string(na),
                      "Peer-to-peer PCIe transfers stay local to one CPU socket/NUMA domain.",
                      "");
        }
    }

    if (!link_probe) return;
    const TpLinkMetrics m = link_probe(ga, gb);
    if (!m.probed) {
        add_check(r, "gpu.tp_probe.link", "multi_gpu", st_warn,
                  "Live P2P micro-benchmark unavailable",
                  m.error.empty() ? "Level Zero P2P probe did not run." : m.error,
                  "Run `xe-serve doctor --tp-probe` when both GPUs are idle.");
        return;
    }

    {
        std::ostringstream qd;
        qd << "Compute queue group numQueues=" << m.compute_queues
           << ", copy-engine (BCS) queues=" << m.copy_queues
           << (m.compute_queues == 1 && m.copy_queues >= 1
                   ? " (single compute queue + dedicated BCS enables overlapped CCS/BCS TP=2 AllReduce)."
                   : ".");
        add_check(r, "gpu.tp_probe.queues", "multi_gpu",
                  (m.copy_queues >= 1) ? st_pass : st_warn,
                  "GPU " + std::to_string(ga) + " exposes " + std::to_string(m.compute_queues) +
                      " compute queue(s) and " + std::to_string(m.copy_queues) + " BCS copy queue(s)",
                  qd.str(),
                  m.copy_queues >= 1 ? "" : "Verify xe kernel driver and Compute Runtime expose a copy-only queue group.");
    }

    if (!m.p2p_ok) {
        add_check(r, "gpu.tp_probe.link", "multi_gpu", st_warn,
                  "Live P2P transfer between GPUs " + std::to_string(ga) + " and " + std::to_string(gb) + " failed",
                  m.error.empty() ? "Direct peer copy was rejected; TP=2 will use host-USM relay." : m.error,
                  "Check `dmesg` for IOMMU/ACS P2P blocks and confirm both cards have ReBAR enabled.");
        return;
    }

    std::ostringstream ld;
    ld << std::fixed << std::setprecision(1)
       << "64 KiB P2P copy latency=" << m.p2p_64k_us << " us, "
       << "4 MiB P2P bandwidth=" << m.p2p_4m_gbps << " GB/s "
       << "(GPUs " << ga << " -> " << gb << "; >= 6 GB/s sustains fast TP=2 INT8 prefill & decode).";
    const bool fast_p2p = (m.p2p_4m_gbps >= 6.0);
    add_check(r, "gpu.tp_probe.link", "multi_gpu",
              fast_p2p ? st_pass : st_warn,
              "Measured P2P link: " + ([&] {
                  std::ostringstream s;
                  s << std::fixed << std::setprecision(1) << m.p2p_4m_gbps << " GB/s (64 KiB: " << m.p2p_64k_us << " us)";
                  return s.str();
              })(),
              ld.str(),
              fast_p2p ? "" : "Check PCIe link width/gen and ACS settings; consider --pp 2 if P2P bandwidth stays below 6 GB/s.");
}

} // namespace xe2::doctor
