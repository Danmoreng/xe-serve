// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Portable hardware detector and deterministic policy advisor.
//
// Two jobs, no Level Zero and no vendor SDK:
//   1. Describe the host (CPU ISA, cores, L3, RAM and cgroup budget, storage link) from injectable
//      /proc and /sys roots, so every topology is CPU-testable with synthetic fixtures.
//   2. Resolve `--moe-cpu-cold auto|on|off` and the copy-paste launch command from those facts.
//      Nothing here names a CPU model: the decision follows ISA, physical cores, measured memory
//      bandwidth and the GPU's PCIe link only.
//
// The core rule (measured on real silicon, 2026-12):
//   Running RAM-resident cold experts on the CPU wins only when the CPU can decode packed expert
//   bytes faster than the PCIe copy engine (BCS) can move them. An AVX2 desktop at ~5 GB/s loses
//   to a ~15 GB/s BCS link; a many-core host at 20-60 GB/s wins by cutting PCIe weight traffic
//   by two to three orders of magnitude. `auto` therefore keeps PCIe BCS primary unless the CPU
//   estimate beats it by a margin, and never claims CPU-cold for a format the engine cannot run.
//
// GPU facts (arch, VRAM, PCIe link) come from the caller: hardware_doctor.hpp already scans DRM
// sysfs and fills `GpuTopology`.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "format_isa_policy.hpp"

namespace xe2::hwpolicy {

namespace fs = std::filesystem;

// ---- CPU -------------------------------------------------------------------------------------------


inline std::string trim_copy(std::string s) {
    auto ws = [](unsigned char c) { return std::isspace(c) != 0; };
    s.erase(s.begin(), std::find_if_not(s.begin(), s.end(), ws));
    s.erase(std::find_if_not(s.rbegin(), s.rend(), ws).base(), s.end());
    return s;
}

inline std::string read_first_line(const fs::path& p) {
    std::ifstream f(p);
    if (!f) return {};
    std::string line;
    std::getline(f, line);
    return trim_copy(line);
}

// "32768K", "96M", "1G", "512" (bytes).
inline uint64_t parse_cache_size(const std::string& raw) {
    const std::string s = trim_copy(raw);
    if (s.empty()) return 0;
    size_t idx = 0;
    unsigned long long v = 0;
    try { v = std::stoull(s, &idx); } catch (...) { return 0; }
    uint64_t mult = 1;
    if (idx < s.size()) {
        const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(s[idx])));
        if (u == 'K') mult = 1ULL << 10;
        else if (u == 'M') mult = 1ULL << 20;
        else if (u == 'G') mult = 1ULL << 30;
        else return 0;
    }
    return static_cast<uint64_t>(v) * mult;
}

inline CpuInfo detect_cpu(const std::string& proc_root = "/proc", const std::string& sys_root = "/sys") {
    CpuInfo cpu;
    std::set<std::string> flags;
    bool flags_seen = false;
    std::set<std::string> physical_ids;
    int cpu_cores_field = 0;
    {
        std::ifstream f(fs::path(proc_root) / "cpuinfo");
        std::string line;
        std::string cur_physical = "0";
        while (std::getline(f, line)) {
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            const std::string key = trim_copy(line.substr(0, colon));
            const std::string val = trim_copy(line.substr(colon + 1));
            if (key == "processor") ++cpu.logical_cores;
            else if (key == "physical id") { cur_physical = val; physical_ids.insert(val); }
            else if (key == "cpu cores" && cpu_cores_field == 0) {
                try { cpu_cores_field = std::stoi(val); } catch (...) { cpu_cores_field = 0; }
            } else if ((key == "flags" || key == "Features") && !flags_seen) {
                std::istringstream is(val);
                std::string tok;
                while (is >> tok) flags.insert(tok);
                flags_seen = true;
            }
        }
    }
    cpu.isa = classify_cpu_flags(flags);

    // Physical cores: distinct (package, core_id) pairs from sysfs topology.
    std::set<std::string> cores;
    std::error_code ec;
    const fs::path cpu_dir = fs::path(sys_root) / "devices" / "system" / "cpu";
    std::set<std::string> l3_lists;
    uint64_t l3_total = 0;
    if (fs::is_directory(cpu_dir, ec)) {
        for (const auto& ent : fs::directory_iterator(cpu_dir, ec)) {
            const std::string name = ent.path().filename().string();
            if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
                !std::all_of(name.begin() + 3, name.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) continue;
            const std::string core = read_first_line(ent.path() / "topology" / "core_id");
            const std::string pkg = read_first_line(ent.path() / "topology" / "physical_package_id");
            if (!core.empty()) cores.insert(pkg + ":" + core);
            for (int idx = 0; idx < 8; ++idx) {
                const fs::path c = ent.path() / "cache" / ("index" + std::to_string(idx));
                if (!fs::is_directory(c, ec)) continue;
                if (read_first_line(c / "level") != "3") continue;
                const std::string type = read_first_line(c / "type");
                if (type == "Instruction") continue;
                std::string shared = read_first_line(c / "shared_cpu_list");
                if (shared.empty()) shared = name;   // no sharing info: count each CPU's L3 once
                if (l3_lists.insert(shared).second) l3_total += parse_cache_size(read_first_line(c / "size"));
            }
        }
    }
    if (!cores.empty()) cpu.physical_cores = static_cast<int>(cores.size());
    else if (cpu_cores_field > 0) cpu.physical_cores = cpu_cores_field * std::max<int>(1, static_cast<int>(physical_ids.size()));
    cpu.l3_bytes = l3_total;
    return cpu;
}

// ---- host memory -----------------------------------------------------------------------------------

struct HostMemory {
    uint64_t total = 0;
    uint64_t available = 0;
    uint64_t cgroup_limit = 0;   // 0 = no cgroup limit below MemTotal
    uint64_t cgroup_free = 0;    // limit - current usage when a limit applies
    uint64_t budget = 0;         // what xe-serve may plan against
};

inline uint64_t parse_u64_or_zero(const std::string& s) {
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) return 0;
    try { return std::stoull(s); } catch (...) { return 0; }
}

inline HostMemory detect_host_memory(const std::string& proc_root = "/proc", const std::string& sys_root = "/sys") {
    HostMemory m;
    std::ifstream f(fs::path(proc_root) / "meminfo");
    std::string key, unit;
    uint64_t kb = 0, gpu_pool = 0;
    while (f >> key >> kb) {
        std::getline(f, unit);
        if (key == "MemTotal:") m.total = kb * 1024ULL;
        else if (key == "MemAvailable:") m.available = kb * 1024ULL;
        else if (key == "GPUReclaim:") gpu_pool = kb * 1024ULL;
    }
    if (m.available > 0) m.available += gpu_pool; // reclaimable, see mem_available_from_meminfo (host_util.hpp)
    const fs::path cg = fs::path(sys_root) / "fs" / "cgroup";
    uint64_t limit = parse_u64_or_zero(read_first_line(cg / "memory.max"));                 // cgroup v2 ("max" parses to 0)
    uint64_t used = parse_u64_or_zero(read_first_line(cg / "memory.current"));
    if (limit == 0) {                                                                       // cgroup v1
        limit = parse_u64_or_zero(read_first_line(cg / "memory" / "memory.limit_in_bytes"));
        used = parse_u64_or_zero(read_first_line(cg / "memory" / "memory.usage_in_bytes"));
    }
    m.budget = m.available;
    if (limit > 0 && (m.total == 0 || limit < m.total)) {
        m.cgroup_limit = limit;
        m.cgroup_free = limit > used ? limit - used : 0;
        m.budget = m.available == 0 ? m.cgroup_free : std::min(m.available, m.cgroup_free);
    }
    return m;
}

// ---- GPU, storage, topology ------------------------------------------------------------------------

struct GpuTopology {
    int count = 0;                // Battlemage GPUs visible
    std::string arch;             // "bmg_g21" | "bmg_g31" | "" (unknown / none)
    uint64_t vram_bytes = 0;      // per card (smallest card when mixed)
    double pcie_gt_s = 0.0;       // current link speed per lane, 0 = unknown
    int pcie_width = 0;           // current link width, 0 = unknown
    // The copy engine (BCS) exists on every Xe2 part; peer-to-peer needs a runtime handshake that
    // sysfs cannot answer, so it is reported as unverified rather than guessed.
    bool bcs_copy_engine = false;
    bool p2p_verified = false;
};

enum class StorageKind { Unknown, Hdd, Ssd, Nvme };

inline const char* storage_kind_name(StorageKind k) noexcept {
    switch (k) {
        case StorageKind::Hdd:  return "hdd";
        case StorageKind::Ssd:  return "ssd";
        case StorageKind::Nvme: return "nvme";
        default:                return "unknown";
    }
}

struct StorageInfo {
    StorageKind kind = StorageKind::Unknown;
    int nvme_gen = 0;             // PCIe generation of the NVMe link (3, 4, 5), 0 = unknown
    int nvme_width = 0;
    double used_fraction = 0.0;   // 0..1, 0 when unknown
    double free_gib = 0.0;
};

struct Topology {
    CpuInfo cpu;
    HostMemory mem;
    GpuTopology gpu;
    StorageInfo storage;
    double measured_host_read_gbps = 0.0;   // 0 = not measured
};

// PCIe generation from the per-lane transfer rate (GT/s).
inline int pcie_gen_from_gt_s(double gt_s) noexcept {
    if (gt_s >= 31.0) return 5;
    if (gt_s >= 15.0) return 4;
    if (gt_s >= 7.5) return 3;
    if (gt_s >= 4.5) return 2;
    return gt_s > 0.0 ? 1 : 0;
}

// A link that reads 2.5 GT/s x1 is the internal virtual bridge inside a Battlemage card, not a slot.
inline bool is_virtual_bridge_link(double gt_s, int width) noexcept {
    return gt_s > 0.0 && gt_s <= 2.6 && width == 1;
}

// Raw one-direction link bandwidth in GB/s after line coding (8b/10b below Gen3, 128b/130b above).
inline double pcie_link_raw_gbps(double gt_s, int width) noexcept {
    if (gt_s <= 0.0 || width <= 0) return 0.0;
    const double coding = gt_s <= 5.5 ? 0.8 : 128.0 / 130.0;
    return gt_s * coding / 8.0 * static_cast<double>(width);
}

// Sequential-read roofline of one NVMe drive by link, GB/s. Gen3 and Gen4 x4 are measured
// (2.4 and 6.5 GB/s model-streaming reads); Gen5 is inferred as twice Gen4.
inline double nvme_read_roof_gbps(int gen, int width) noexcept {
    const double x4 = gen <= 0 ? 0.0 : gen == 3 ? 2.4 : gen == 4 ? 6.5 : gen >= 5 ? 13.0 : 0.5;
    if (x4 <= 0.0) return 0.0;
    return width > 0 ? x4 * std::min(width, 4) / 4.0 : x4;
}

// ---- bandwidth model -------------------------------------------------------------------------------

// Copy-engine ceiling measured for host->device expert uploads on a Gen5 x16 Pro B70 (~15 GB/s).
// pcie_link_raw_gbps accounts for line coding only; TLP/DLLP/DMA framing still costs real
// throughput, so keep the measured 0.8 link-efficiency factor. Narrower or slower links are
// limited by min(link * efficiency, ceiling).
inline constexpr double kMeasuredBcsCeilingGbps = 15.0;
inline constexpr double kBcsLinkEfficiency = 0.8;
inline constexpr uint64_t kHostHeadroomBytes = 4ULL << 30;

inline double pcie_bcs_gbps(const GpuTopology& gpu) noexcept {
    // A virtual-bridge reading means the slot link was not found: treat it as unknown, never as 0.2 GB/s.
    const double raw = is_virtual_bridge_link(gpu.pcie_gt_s, gpu.pcie_width) ? 0.0 : pcie_link_raw_gbps(gpu.pcie_gt_s, gpu.pcie_width);
    return raw > 0.0 ? std::min(raw * kBcsLinkEfficiency, kMeasuredBcsCeilingGbps) : kMeasuredBcsCeilingGbps;
}

inline const char* host_memory_tier_name(double measured_read_gbps) noexcept {
    if (measured_read_gbps <= 0.0) return "unknown (not measured)";
    if (measured_read_gbps < 40.0) return "desktop-class (<40 GB/s)";
    if (measured_read_gbps < 100.0) return "workstation-class (40-100 GB/s)";
    return "server-class (>=100 GB/s)";
}

// Short streaming read over a buffer split across `threads`; best of two passes. About 150 ms.
// Returns 0 when the buffer cannot be allocated. Non-deterministic: callers inject it, tests skip it.
inline double measure_host_read_gbps(int threads, size_t total_bytes = 512ULL << 20) {
    threads = std::max(1, std::min(threads, kCpuColdMaxWorkers));
    const size_t per = (total_bytes / static_cast<size_t>(threads)) & ~size_t{63};
    if (per == 0) return 0.0;
    std::vector<std::vector<uint64_t>> bufs;
    try {
        bufs.resize(static_cast<size_t>(threads));
        for (auto& b : bufs) b.assign(per / sizeof(uint64_t), 0x9E3779B97F4A7C15ULL);
    } catch (...) { return 0.0; }
    std::atomic<uint64_t> sink{0};
    double best = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ts;
        ts.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            ts.emplace_back([&, t] {
                const uint64_t* p = bufs[static_cast<size_t>(t)].data();
                const size_t n = bufs[static_cast<size_t>(t)].size();
                uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (size_t i = 0; i + 4 <= n; i += 4) { a0 += p[i]; a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3]; }
                sink.fetch_add(a0 + a1 + a2 + a3, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) best = std::max(best, static_cast<double>(per) * threads / sec / 1e9);
    }
    return sink.load() == 1 ? best + 1e-12 : best;   // keeps the reads observable
}

// ---- model profile and CPU-cold support ------------------------------------------------------------

enum class Engine {
    Other,
    Qwen4Moe,
    Qwen4Dense,
    Qwen3Hybrid,
    DeepSeekV41,
    GlmFlash,
    NemoChonk,
    MuseGlimmer,
    Gemma4,
    NemotronH,
    Lfm3,
    Hy41,
    LlamaDense,
    Inkling2,
};

inline Engine engine_from_model_type(const std::string& t) noexcept {
    if (t == "qwen4_moe" || t == "qwen4_moe_text" || t == "qwen4_exp" || t == "qwen4_exp_text") return Engine::Qwen4Moe;
    if (t == "qwen4" || t == "qwen4_text") return Engine::Qwen4Dense;
    if (t == "qwen3_5" || t == "qwen3_5_text" || t == "qwen3_next" || t == "qwen3_next_text") return Engine::Qwen3Hybrid;
    if (t == "deepseek_v41" || t == "deepseek_v41_text") return Engine::DeepSeekV41;
    if (t.rfind("glm", 0) == 0) return Engine::GlmFlash;
    if (t == "nemochonk" || t == "nemochonk_text" || t == "mistral5" || t == "mistral_large5") return Engine::NemoChonk;
    if (t == "muse_glimmer" || t == "muse_glimmer_text") return Engine::MuseGlimmer;
    if (t == "gemma4" || t == "gemma4_text" || t == "gemma4_unified" || t == "gemma4_unified_text") return Engine::Gemma4;
    if (t == "nemotron_h" || t == "nemotron_h_cascade3") return Engine::NemotronH;
    if (t == "lfm3") return Engine::Lfm3;
    if (t == "hy_v4_flash" || t == "hy_v4_flash_text") return Engine::Hy41;
    if (t == "llama" || t == "qwen3") return Engine::LlamaDense;
    if (t == "inkling2" || t == "inkling2_loop") return Engine::Inkling2;
    return Engine::Other;
}

// The standalone EXL3 CPU-cold module (src/exl3_cpu_cold_moe.hpp) evaluates mul1 experts with
// bits2 = 4, 5, 6, 7, 8, 10, 12. The DeepSeek-V4.1 and GLM engines must call it before this flips.
inline constexpr bool kDeepSeekGlmCpuColdWired = false;
inline constexpr bool kExl3CpuColdModuleBits2[13] = {false, false, false, false, true, true, true, true, true,
                                                    false, true, false, true};
// The Qwen4 engine checks each layer: EXL3 bits2 in {4, 6, 8}; XeBit3/XeBit4 experts, not INT8 tiers.
inline constexpr bool qwen4_cpu_cold_bits2(int b) noexcept { return b == 4 || b == 6 || b == 8; }

struct ModelProfile {
    std::string model_type;
    ModelFormat format = ModelFormat::Unknown;
    bool moe = false;
    bool expert_offload = false;     // some routed experts live outside VRAM (cache, host tier, NVMe)
    uint64_t weights_bytes = 0;      // total checkpoint bytes, 0 = unknown
    uint64_t cold_expert_bytes = 0;  // expert bytes that do not fit in VRAM, 0 = unknown
    uint64_t routed_expert_bytes = 0; // exact raw routed-expert checkpoint bytes, 0 = unknown
    uint64_t ngram_sidecar_bytes = 0; // auto-discovered PLE table sidecar bytes, 0 = none/unknown
    bool embedded_mtp = false;       // checkpoint config carries an embedded MTP block
    int max_position_embeddings = 0; // checkpoint context ceiling when known, 0 = unknown
    int exl3_expert_bits2 = 0;       // uniform expert bits2 when known, 0 = unknown / per layer
    int cpu_cold_rows_per_expert = 1;  // rows sharing one cold expert stream; multi-row rates start at 4
};

enum class Support { No, PerLayer, Yes };

inline const char* support_name(Support s) noexcept {
    return s == Support::Yes ? "yes" : s == Support::PerLayer ? "per-layer" : "no";
}

struct FormatSupport {
    Support support = Support::No;
    std::string reason;
};

inline FormatSupport cpu_cold_format_support(const ModelProfile& m) {
    auto mk = [](Support s, std::string r) { return FormatSupport{s, std::move(r)}; };
    if (!m.moe) return mk(Support::No, "dense checkpoint: there are no routed experts to run on the CPU");
    const Engine eng = engine_from_model_type(m.model_type);
    const std::string fmt = model_format_name(m.format);
    switch (eng) {
        case Engine::Qwen4Moe:
            if (m.format == ModelFormat::XeBit) {
                return mk(Support::PerLayer, "XeBit3/4.3/4 experts run exactly on the CPU; INT8-tier layers (XeBit6.1/8.6) stay on PCIe");
            }
            if (m.format == ModelFormat::Exl3Mul1) {
                if (m.exl3_expert_bits2 == 0) return mk(Support::PerLayer, "EXL3 mul1 experts with bits2 4, 6 or 8 run on the CPU; other layers stay on PCIe");
                return qwen4_cpu_cold_bits2(m.exl3_expert_bits2)
                           ? mk(Support::Yes, "EXL3 mul1 bits2=" + std::to_string(m.exl3_expert_bits2) + " is supported by the Qwen4 CPU-cold path")
                           : mk(Support::No, "EXL3 bits2=" + std::to_string(m.exl3_expert_bits2) + " is not supported by the Qwen4 CPU-cold path (4, 6, 8 only)");
            }
            return mk(Support::No, "format '" + fmt + "' has no CPU-cold path in the Qwen4 engine");
        case Engine::DeepSeekV41:
        case Engine::GlmFlash: {
            if (m.format != ModelFormat::Exl3Mul1) {
                return mk(Support::No, "the CPU-cold module evaluates EXL3 mul1 experts only; format '" + fmt + "' stays on PCIe");
            }
            if (m.exl3_expert_bits2 != 0) {
                const bool ok = m.exl3_expert_bits2 > 0 && m.exl3_expert_bits2 <= 12 && kExl3CpuColdModuleBits2[m.exl3_expert_bits2];
                if (!ok) return mk(Support::No, "EXL3 bits2=" + std::to_string(m.exl3_expert_bits2) + " is outside the CPU-cold module (4-8, 10, 12)");
            }
            if (!kDeepSeekGlmCpuColdWired) {
                return mk(Support::No, "the EXL3 CPU-cold module exists but this engine does not call it yet; PCIe BCS stays primary");
            }
            return mk(m.exl3_expert_bits2 == 0 ? Support::PerLayer : Support::Yes, "EXL3 mul1 experts run through the CPU-cold module");
        }
        case Engine::NemoChonk:
            if (m.format == ModelFormat::Mxfp4 || m.format == ModelFormat::Unknown) {
                return mk(Support::Yes, "NemoChonk MXFP4 experts support opt-in AVX2+FMA/scalar CPU-cold (off by default)");
            }
            return mk(Support::No, "format '" + fmt + "' has no CPU-cold path in the NemoChonk engine");
        case Engine::MuseGlimmer:
            return mk(Support::No, "Muse Glimmer 1.5 is a dense model: there are no routed experts to run on the CPU");
        case Engine::Other:
        default:
            return mk(Support::No, "engine '" + (m.model_type.empty() ? std::string("unknown") : m.model_type) + "' has no CPU-cold path");
    }
}

// ---- --moe-cpu-cold resolution ---------------------------------------------------------------------

enum class CpuColdRequest { Auto, On, Off };

inline const char* cpu_cold_request_name(CpuColdRequest r) noexcept {
    return r == CpuColdRequest::On ? "on" : r == CpuColdRequest::Off ? "off" : "auto";
}

// Strict parser for the CLI/config value. Returns false for anything but auto|on|off.
inline bool parse_cpu_cold_request(const std::string& s, CpuColdRequest& out) noexcept {
    if (s == "auto") { out = CpuColdRequest::Auto; return true; }
    if (s == "on")   { out = CpuColdRequest::On;   return true; }
    if (s == "off")  { out = CpuColdRequest::Off;  return true; }
    return false;
}

struct Alternative {
    std::string policy;
    std::string rejected_because;
};

struct Decision {
    CpuColdRequest requested = CpuColdRequest::Auto;
    bool error = false;               // a forced `on` that cannot run: callers fail closed with `reason`
    bool enabled = false;             // CPU-cold executes cold RAM experts
    std::string policy;               // "pcie-bcs" | "cpu-cold"
    std::string reason;
    std::vector<Alternative> rejected;
    FormatSupport format;
    double cpu_gbps = 0.0;
    double pcie_bcs_gbps = 0.0;
    std::string bandwidth_source;
    std::string env_value;            // value for XE_MOE_CPU_COLD: "1" (exact) or "0"
};

inline std::string fmt1(double v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.1f", v);
    return b;
}

inline Decision resolve_cpu_cold(CpuColdRequest req, const Topology& t, const ModelProfile& m) {
    Decision d;
    d.requested = req;
    d.format = cpu_cold_format_support(m);
    const CpuDecodeEstimate est = estimate_cpu_cold_gbps(t.cpu, t.measured_host_read_gbps, m.format, m.cpu_cold_rows_per_expert);
    d.cpu_gbps = est.gbps;
    d.bandwidth_source = est.source;
    d.pcie_bcs_gbps = pcie_bcs_gbps(t.gpu);

    auto choose_pcie = [&](const std::string& why) {
        d.enabled = false;
        d.policy = "pcie-bcs";
        d.reason = why;
        d.env_value = "0";
    };
    auto reject_cpu = [&](const std::string& why) { d.rejected.push_back({"cpu-cold", why}); };

    if (req == CpuColdRequest::Off) {
        choose_pcie("--moe-cpu-cold off: PCIe BCS moves every cold expert");
        reject_cpu("disabled by request");
        return d;
    }
    auto refuse = [&](const std::string& why) {
        if (req == CpuColdRequest::On) {
            d.error = true;
            d.enabled = false;
            d.policy = "pcie-bcs";
            d.reason = "--moe-cpu-cold on cannot run: " + why;
            d.env_value = "0";
        } else {
            choose_pcie("auto keeps PCIe BCS: " + why);
        }
        reject_cpu(why);
    };

    if (d.format.support == Support::No) { refuse(d.format.reason); return d; }
    if (!m.expert_offload) { refuse("no routed experts live outside VRAM, so nothing is cold (Qwen4 MoE: add --moe-cache-slots auto)"); return d; }
    if (m.cold_expert_bytes > 0) {
        const uint64_t room = t.mem.budget > kHostHeadroomBytes ? t.mem.budget - kHostHeadroomBytes : 0;
        if (room == 0) { refuse("host RAM budget leaves no room for RAM-resident cold experts"); return d; }
    }

    const std::string cmp = "CPU est " + fmt1(d.cpu_gbps) + " GB/s vs PCIe BCS " + fmt1(d.pcie_bcs_gbps) + " GB/s (" + d.bandwidth_source + ")";
    if (req == CpuColdRequest::On) {
        d.enabled = true;
        d.policy = "cpu-cold";
        d.env_value = "1";
        d.reason = "--moe-cpu-cold on: " + cmp + (d.cpu_gbps < d.pcie_bcs_gbps ? "; forced although the CPU is slower than PCIe" : "");
        d.rejected.push_back({"pcie-bcs", "overridden by --moe-cpu-cold on"});
        return d;
    }
    if (d.cpu_gbps >= kCpuAdvantageMargin * d.pcie_bcs_gbps) {
        d.enabled = true;
        d.policy = "cpu-cold";
        d.env_value = "1";
        d.reason = "CPU decodes cold experts faster than PCIe moves them: " + cmp;
        d.rejected.push_back({"pcie-bcs", "CPU is at least 1.25x faster, so PCIe weight traffic is skipped"});
    } else {
        choose_pcie("PCIe BCS is not slower than the CPU by the 1.25x margin: " + cmp);
        reject_cpu("CPU is not 1.25x faster than PCIe BCS");
    }
    return d;
}

// True when `auto` is decided by the core model alone and a bandwidth probe would change nothing.
// The probe only matters when the core model says "on": memory bandwidth can then cap it below PCIe.
inline bool cpu_cold_wants_bandwidth_probe(const Topology& t, const ModelProfile& m) {
    Topology probe_free = t;
    probe_free.measured_host_read_gbps = 0.0;
    return resolve_cpu_cold(CpuColdRequest::Auto, probe_free, m).enabled;
}


}  // namespace xe2::hwpolicy

#include "hardware_recommend.hpp"
