// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Small host-side utilities shared by the model loaders.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <istream>
#include <string>

namespace xe2 {

// Round to nearest even, as torch / numpy do when casting float32 to bfloat16.
inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

// Available host RAM in bytes from /proc/meminfo text: MemAvailable plus GPUReclaim. 0 when MemAvailable is missing.
// GPUReclaim (Linux 7.1+) is freed GPU memory that the driver keeps in a page pool for reuse. The kernel gives it back
// under memory pressure, but MemAvailable leaves it out, so an integrated GPU looks short of RAM after a model unloads.
inline uint64_t mem_available_from_meminfo(std::istream& in) {
    uint64_t avail_kb = 0, pool_kb = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) avail_kb = std::strtoull(line.c_str() + 13, nullptr, 10);
        else if (line.rfind("GPUReclaim:", 0) == 0) pool_kb = std::strtoull(line.c_str() + 11, nullptr, 10);
    }
    return avail_kb == 0 ? 0 : (avail_kb + pool_kb) * 1024ULL;
}

// Available host RAM (Linux: see above; Windows: GlobalMemoryStatusEx), in bytes. 0 when unavailable.
inline uint64_t mem_available_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? static_cast<uint64_t>(m.ullAvailPhys) : 0;
#else
    std::ifstream f("/proc/meminfo");
    return mem_available_from_meminfo(f);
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

// FNV-1a 64-bit hash (supports incremental chaining via `seed`).
inline constexpr uint64_t kFnv1a64Basis = 14695981039346656037ULL;
inline uint64_t fnv1a64(const void* data, size_t nbytes, uint64_t seed = kFnv1a64Basis) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Fast 4-lane 64-bit checksum (integrity, not security).
inline uint64_t fast_checksum64(const uint8_t* p, size_t n) noexcept {
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
    uint64_t h[4] = {0x243F6A8885A308D3ull, 0x13198A2E03707344ull, 0xA4093822299F31D0ull, 0x082EFA98EC4E6C89ull};
    auto mix = [](uint64_t a, uint64_t w) {
        a ^= w;
        a = (a << 31) | (a >> 33);
        return a * kMul;
    };
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        for (int j = 0; j < 4; ++j) {
            uint64_t w;
            std::memcpy(&w, p + i + 8 * j, 8);
            h[j] = mix(h[j], w);
        }
    }
    uint64_t tail = 0;
    for (size_t k = 0; i < n; ++i, ++k) {
        if (k == 8) { h[0] = mix(h[0], tail); tail = 0; k = 0; }
        tail |= static_cast<uint64_t>(p[i]) << (8 * k);
    }
    uint64_t r = mix(h[0], tail) ^ mix(h[1], static_cast<uint64_t>(n));
    r = mix(r, h[2]) ^ mix(h[3], r);
    return r ^ (r >> 29);
}

// IEEE-754 binary16 <-> float32 conversion (round-to-nearest-even).
inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            const float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 255u) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int sh = 14 - e;
        uint32_t hm = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u);
        const uint32_t mid = 1u << (sh - 1);
        if (rem > mid || (rem == mid && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0;
            ++e;
            if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | hm);
}

} // namespace xe2
