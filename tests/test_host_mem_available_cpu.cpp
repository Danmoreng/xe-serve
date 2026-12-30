// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only validation of the available host RAM reading (host_util.hpp) and the readers that must agree with it.
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_host_mem_available_cpu.cpp -o /tmp/test_host_mem_available_cpu
//   /tmp/test_host_mem_available_cpu
#include "host_util.hpp"
#include "mem_summary.hpp"
#include "qwen4_prefix_cache.hpp"

#include <cstdio>
#include <sstream>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

uint64_t parse(const std::string& text) {
    std::istringstream in(text);
    return xe2::mem_available_from_meminfo(in);
}

} // namespace

int main() {
    constexpr uint64_t KiB = 1024;
    // Arc B390, 32 GB, after a model was unloaded: MemAvailable alone reports 8.50 GiB.
    const std::string pool = "MemTotal:       32375708 kB\nMemFree:         4760000 kB\nMemAvailable:    8911532 kB\n"
                             "GPUActive:       1039528 kB\nGPUReclaim:     16067644 kB\nHugePages_Total:       0\n";
    const std::string old_kernel = "MemTotal:       32375708 kB\nMemFree:         4760000 kB\nMemAvailable:    8911532 kB\n";

    check(parse(pool) == (8911532 + 16067644) * KiB, "GPUReclaim is added to MemAvailable");
    check(parse(old_kernel) == 8911532 * KiB, "without GPUReclaim (before Linux 7.1) the result is MemAvailable");
    check(parse("GPUReclaim: 16067644 kB\nMemAvailable: 8911532 kB\n") == (8911532 + 16067644) * KiB, "line order does not matter");
    check(parse("MemAvailable: 8911532 kB\nGPUReclaim: 0 kB\n") == 8911532 * KiB, "an empty pool adds nothing");
    check(parse("MemAvailable: 8911532 kB\nGPUActive: 1039528 kB\n") == 8911532 * KiB, "GPUActive is in use and is not counted");
    check(parse("GPUReclaim: 16067644 kB\n") == 0, "a missing MemAvailable stays unknown (0)");
    check(parse("") == 0, "empty input is unknown (0)");
    check(xe2::read_host_meminfo_from_text(pool).available_bytes == parse(pool), "the memory summary reports the same value");

    // Host RAM budgets follow the corrected value.
    const std::string low = "MemAvailable: 7340032 kB\nGPUReclaim: 15728640 kB\n";
    check(xe2::Q4PrefixCache::select_budget_bytes(7340032 * KiB, 512) == 0, "7 GiB of MemAvailable alone disables the prefix cache");
    check(xe2::Q4PrefixCache::select_budget_bytes(parse(low), 512) == (512ULL << 20), "7 GiB plus a 15 GiB pool keeps the requested 512 MiB");

    if (failures) { std::printf("test_host_mem_available_cpu: %d FAILED\n", failures); return 1; }
    std::printf("test_host_mem_available_cpu: PASS\n");
    return 0;
}
