// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace xe2 {

inline std::string ts_projection_name(int layer, const char* name) {
    return layer < 0 ? std::string(name) : "L" + std::to_string(layer) + "." + name;
}

// Logical weight payload per projection, not hardware memory transactions.
struct TsMbuRange {
    size_t begin, end;
    std::string projection;
    size_t bytes;

    void print(FILE* stream, std::span<const double> launch_us, double ceiling) const {
        double us = 0;
        for (size_t i = begin; i < end; ++i) {
            if (i >= launch_us.size() || !(launch_us[i] > 0)) {
                std::fprintf(stream, "[TS-MBU] %s incomplete timestamps\n", projection.c_str());
                return;
            }
            us += launch_us[i];
        }
        if (!us) return;
        const double gbps = bytes / (1000.0 * us);
        const double pct = 100.0 * gbps / ceiling;
        std::fprintf(stream, "[TS-MBU] %s launches=%zu weight_B=%zu us=%.3f GB/s=%.2f MBU=%.2f%% ref=%.2f%s\n",
                     projection.c_str(), end - begin, bytes, us, gbps, pct, ceiling, pct < 85 ? " <85%" : "");
    }
};

// Runtime dispatch & synchronization summary printed alongside [TS-PROFILE]/[TS-MBU] when active.
struct TsStepRuntimeSummary {
    uint64_t syncs = 0;
    uint64_t implicit_drains = 0;
    uint64_t launches = 0;
    uint64_t barriers = 0;
    uint64_t arg_hits = 0;
    uint64_t arg_misses = 0;
    uint64_t fast_cache_hits = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;

    void print(FILE* stream, const char* tag) const {
        const uint64_t args = arg_hits + arg_misses;
        const double arg_pct = args ? (100.0 * static_cast<double>(arg_hits) / static_cast<double>(args)) : 0.0;
        const double fast_pct = launches ? (100.0 * static_cast<double>(fast_cache_hits) / static_cast<double>(launches)) : 0.0;
        std::fprintf(stream,
                     "[TS-RUNTIME %s] syncs=%llu implicit_drains=%llu launches=%llu barriers=%llu"
                     " arg_hit=%.1f%% fast_hit=%.1f%% h2d_B=%llu d2h_B=%llu\n",
                     tag ? tag : "",
                     static_cast<unsigned long long>(syncs),
                     static_cast<unsigned long long>(implicit_drains),
                     static_cast<unsigned long long>(launches),
                     static_cast<unsigned long long>(barriers),
                     arg_pct, fast_pct,
                     static_cast<unsigned long long>(h2d_bytes),
                     static_cast<unsigned long long>(d2h_bytes));
    }
};

} // namespace xe2
