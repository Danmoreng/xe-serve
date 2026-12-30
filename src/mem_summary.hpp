// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Startup VRAM & host RAM resource allocation breakdown tree (`[mem-summary]`).
// Pure formatting & accounting header with zero GPU/Level-Zero dependencies so
// every branch is directly unit-tested on CPU.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace xe2 {

struct VramBreakdown {
    int device_idx = 0;
    std::string device_label;         // Optional override; defaults to "device <device_idx>"
    uint64_t usable_bytes = 0;
    uint64_t weights_bytes = 0;
    uint64_t moe_cache_bytes = 0;
    std::string moe_cache_note;       // Empty + 0 bytes -> "resident"
    uint64_t kv_pool_bytes = 0;
    std::string kv_note;              // e.g. "k8v4, max_seq=1048576"
    uint64_t scratch_bytes = 0;
    uint64_t vision_vram_bytes = 0;   // Omitted when 0
    uint64_t drafter_vram_bytes = 0;  // Omitted when 0
    uint64_t reserve_bytes = 0;

    uint64_t total_bytes() const {
        return weights_bytes + moe_cache_bytes + kv_pool_bytes + scratch_bytes +
               vision_vram_bytes + drafter_vram_bytes + reserve_bytes;
    }
};

struct RamBreakdown {
    uint64_t available_bytes = 0;
    uint64_t ple_table_bytes = 0;
    std::string ple_mode;             // "mmap-fast", "mmap-demand", "ram-pinned", "ram-prefault", "nvme", "none"
    uint64_t ple_nvme_cache_bytes = 0;
    uint64_t moe_host_bytes = 0;
    uint64_t vision_ram_bytes = 0;
    uint64_t prefix_cache_bytes = 0;
    uint64_t prefix_nvme_quota_bytes = 0;

    bool ple_is_committed_ram() const {
        return ple_table_bytes > 0 && (ple_mode == "ram-pinned" || ple_mode == "ram-prefault");
    }

    uint64_t total_budget_bytes() const {
        uint64_t total = moe_host_bytes + vision_ram_bytes + prefix_cache_bytes;
        if (ple_is_committed_ram()) {
            total += ple_table_bytes;
        } else if (ple_table_bytes > 0 && ple_mode == "nvme") {
            total += ple_nvme_cache_bytes;
        }
        return total;
    }
};

struct MemSummary {
    std::vector<VramBreakdown> devices;
    RamBreakdown ram;
};

struct HostMemInfo {
    uint64_t total_bytes = 0;
    uint64_t available_bytes = 0;
};

inline HostMemInfo read_host_meminfo_from_text(const std::string& meminfo_text) {
    HostMemInfo info;
    std::istringstream iss(meminfo_text);
    std::string key;
    uint64_t val_kb = 0, gpu_pool = 0;
    std::string unit;
    while (iss >> key >> val_kb) {
        std::getline(iss, unit);
        if (key == "MemTotal:") {
            info.total_bytes = val_kb * 1024ULL;
        } else if (key == "MemAvailable:") {
            info.available_bytes = val_kb * 1024ULL;
        } else if (key == "GPUReclaim:") {
            gpu_pool = val_kb * 1024ULL;
        }
    }
    if (info.available_bytes > 0) info.available_bytes += gpu_pool; // reclaimable, see mem_available_from_meminfo (host_util.hpp)
    return info;
}

inline HostMemInfo read_host_meminfo(const char* path = "/proc/meminfo") {
#if defined(_WIN32)
    if (path && std::strcmp(path, "/proc/meminfo") == 0) {
        HostMemInfo info{};
        MEMORYSTATUSEX m{};
        m.dwLength = sizeof(m);
        if (GlobalMemoryStatusEx(&m)) {
            info.total_bytes = static_cast<uint64_t>(m.ullTotalPhys);
            info.available_bytes = static_cast<uint64_t>(m.ullAvailPhys);
        }
        return info;
    }
#endif
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return read_host_meminfo_from_text(text);
}

inline uint64_t read_host_mem_available_bytes() {
    return read_host_meminfo().available_bytes;
}

inline std::string format_mem_summary(const MemSummary& s) {
    constexpr double kGiB = 1073741824.0;
    auto fmt_gib = [&](uint64_t bytes) -> double {
        return static_cast<double>(bytes) / kGiB;
    };
    auto append_row = [&](std::string& out, const char* prefix, uint64_t bytes, const std::string& suffix = "") {
        char line[256];
        std::snprintf(line, sizeof(line), "%-20s%6.2f GiB", prefix, fmt_gib(bytes));
        out += line;
        if (!suffix.empty()) out += suffix;
        out.push_back('\n');
    };

    std::string out;
    out.reserve(768);
    out += "[mem-summary] Resource allocation breakdown:\n";

    for (const auto& d : s.devices) {
        const std::string label = d.device_label.empty()
                                      ? ("device " + std::to_string(d.device_idx))
                                      : d.device_label;
        char hdr[160];
        if (d.usable_bytes > 0) {
            std::snprintf(hdr, sizeof(hdr), "  VRAM (%s, %.2f GiB usable):\n", label.c_str(), fmt_gib(d.usable_bytes));
        } else {
            std::snprintf(hdr, sizeof(hdr), "  VRAM (%s):\n", label.c_str());
        }
        out += hdr;

        append_row(out, "    |- weights:", d.weights_bytes);

        std::string moe_suffix;
        if (!d.moe_cache_note.empty()) {
            moe_suffix = " (" + d.moe_cache_note + ")";
        } else if (d.moe_cache_bytes == 0) {
            moe_suffix = " (resident)";
        }
        append_row(out, "    |- moe-cache:", d.moe_cache_bytes, moe_suffix);

        const std::string kv_suffix = d.kv_note.empty() ? "" : (" (" + d.kv_note + ")");
        append_row(out, "    |- kv-pool:", d.kv_pool_bytes, kv_suffix);

        append_row(out, "    |- scratch:", d.scratch_bytes);
        if (d.vision_vram_bytes > 0) {
            append_row(out, "    |- vision-vram:", d.vision_vram_bytes);
        }
        if (d.drafter_vram_bytes > 0) {
            append_row(out, "    |- drafter:", d.drafter_vram_bytes);
        }
        append_row(out, "    |- reserve:", d.reserve_bytes);

        char tot_suffix[64];
        if (d.usable_bytes > 0) {
            std::snprintf(tot_suffix, sizeof(tot_suffix), " / %.2f GiB", fmt_gib(d.usable_bytes));
            append_row(out, "    = total:", d.total_bytes(), tot_suffix);
        } else {
            append_row(out, "    = total:", d.total_bytes());
        }
    }

    char ram_hdr[128];
    if (s.ram.available_bytes > 0) {
        std::snprintf(ram_hdr, sizeof(ram_hdr), "  RAM (host, %.1f GiB available):\n", fmt_gib(s.ram.available_bytes));
    } else {
        std::snprintf(ram_hdr, sizeof(ram_hdr), "  RAM (host):\n");
    }
    out += ram_hdr;

    std::string ple_suffix;
    if (s.ram.ple_table_bytes > 0) {
        if (s.ram.ple_mode == "nvme" && s.ram.ple_nvme_cache_bytes > 0) {
            char nb[64];
            std::snprintf(nb, sizeof(nb), " (nvme, %.2f GiB cache)", fmt_gib(s.ram.ple_nvme_cache_bytes));
            ple_suffix = nb;
        } else if (!s.ram.ple_mode.empty()) {
            ple_suffix = " (" + s.ram.ple_mode + ")";
        }
    } else {
        ple_suffix = " (none)";
    }
    append_row(out, "    |- ple-table:", s.ram.ple_table_bytes, ple_suffix);
    append_row(out, "    |- moe-host:", s.ram.moe_host_bytes);
    append_row(out, "    |- vision-ram:", s.ram.vision_ram_bytes);

    std::string pc_suffix;
    if (s.ram.prefix_cache_bytes > 0) {
        pc_suffix = " budget";
        if (s.ram.prefix_nvme_quota_bytes > 0) {
            char qb[64];
            std::snprintf(qb, sizeof(qb), " (+ %.0f GiB NVMe)", fmt_gib(s.ram.prefix_nvme_quota_bytes));
            pc_suffix += qb;
        }
    } else {
        pc_suffix = " (disabled)";
    }
    append_row(out, "    |- prefix-cache:", s.ram.prefix_cache_bytes, pc_suffix);

    std::string ram_tot_suffix;
    if (s.ram.ple_table_bytes > 0 && !s.ram.ple_is_committed_ram()) {
        const std::string mode = s.ram.ple_mode.empty() ? "mmap" : s.ram.ple_mode;
        ram_tot_suffix = " (+ " + mode + " PLE)";
    }
    append_row(out, "    = total budget:", s.ram.total_budget_bytes(), ram_tot_suffix);

    return out;
}

inline void print_mem_summary_stderr(const MemSummary& s) {
    const std::string text = format_mem_summary(s);
    std::fputs(text.c_str(), stderr);
    std::fflush(stderr);
}

} // namespace xe2
