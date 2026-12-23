// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Small host-side utilities shared by the model loaders.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

namespace xe2 {

// Round to nearest even, as torch / numpy do when casting float32 to bfloat16.
inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

// MemAvailable from /proc/meminfo (Linux) or GlobalMemoryStatusEx (Windows), in bytes. 0 when unavailable.
inline uint64_t mem_available_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? static_cast<uint64_t>(m.ullAvailPhys) : 0;
#else
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) return std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL;
    }
    return 0;
#endif
}

// MemTotal from /proc/meminfo (Linux) or GlobalMemoryStatusEx (Windows), in bytes. 0 when unavailable.
inline uint64_t mem_total_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? static_cast<uint64_t>(m.ullTotalPhys) : 0;
#else
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemTotal:", 0) == 0) return std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
    }
    return 0;
#endif
}

} // namespace xe2
