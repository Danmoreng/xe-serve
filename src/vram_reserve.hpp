// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace xe2 {

inline constexpr uint64_t kVramReserveMinMb = 128;
inline constexpr uint64_t kVramReserveDefaultMb = 1024;
inline constexpr uint64_t kUmaVramReserveDefaultMb = 256;
inline constexpr uint64_t kUmaOsHeadroomBytes = 2ULL << 30;
inline constexpr int kUmaQwen4DefaultPrefillChunk = 1024;
inline constexpr uint64_t kVramReserveMaxMb = 16384;

// Base Qwen4 prefill chunk when --prefill-chunk is omitted (0).
// Integrated UMA iGPUs (Lunar Lake lnl_m / Panther Lake ptl) cap auto prefill at 1024 tokens
// (~0.42 GiB scratch vs 2.40 GiB at M=8192) so 32 GB laptops keep >= 8 GiB host MemAvailable
// for Tier-2 prefix caching and OS headroom; explicit --prefill-chunk overrides always win.
inline int qwen4_auto_prefill_chunk_base(int explicit_prefill_chunk, bool is_integrated,
                                         bool moe_cache_enabled, int max_seq,
                                         double vram_cap_gib = 0.0) {
    if (explicit_prefill_chunk > 0) return explicit_prefill_chunk;
    if (moe_cache_enabled) return (vram_cap_gib > 0.0 && vram_cap_gib <= 10.0) ? 512 : 1024;
    if (is_integrated) return kUmaQwen4DefaultPrefillChunk;
    return (max_seq >= 2048) ? 2048 : 1024;
}

// Whether resident Qwen4 may auto-upgrade prefill chunks to 4096/8192 (discrete 20+ GiB GPUs only).
inline bool qwen4_allow_large_prefill_upgrade(int explicit_prefill_chunk, bool is_integrated,
                                              bool moe_cache_enabled, int max_seq,
                                              uint64_t total_vram_bytes) {
    return explicit_prefill_chunk == 0 && !is_integrated && !moe_cache_enabled &&
           max_seq >= 4096 && total_vram_bytes >= (20ULL << 30);
}

inline uint64_t& vram_reserve_bytes_storage() {
    static uint64_t bytes = kVramReserveDefaultMb << 20;
    return bytes;
}

inline bool& vram_reserve_configured_storage() {
    static bool configured = false;
    return configured;
}

inline bool& vram_reserve_uma_storage() {
    static bool is_uma = false;
    return is_uma;
}

inline void set_vram_reserve_bytes(uint64_t bytes, bool configured = true) {
    vram_reserve_bytes_storage() = bytes;
    vram_reserve_configured_storage() = configured;
}

inline uint64_t vram_reserve_bytes() {
    return vram_reserve_bytes_storage();
}

inline bool vram_reserve_configured() {
    return vram_reserve_configured_storage();
}

inline bool vram_reserve_uma() {
    return vram_reserve_uma_storage();
}

inline void set_vram_reserve_uma(bool is_uma) {
    vram_reserve_uma_storage() = is_uma;
    if (!vram_reserve_configured_storage()) {
        vram_reserve_bytes_storage() = (is_uma ? kUmaVramReserveDefaultMb : kVramReserveDefaultMb) << 20;
    }
}

inline uint64_t vram_reserve_kv_pool_bytes(uint64_t total_vram_bytes) {
    if (!vram_reserve_configured() && !vram_reserve_uma() && total_vram_bytes < (16ULL << 30)) {
        return std::min<uint64_t>(vram_reserve_bytes(), 512ULL << 20);
    }
    return vram_reserve_bytes();
}

inline uint64_t vram_allocatable_bytes(uint64_t total_vram_bytes, uint64_t reserve_bytes) {
    return (total_vram_bytes > reserve_bytes) ? (total_vram_bytes - reserve_bytes) : 0ULL;
}

// Compute L0Runtime::total_vram_bytes_ on a UMA iGPU so subtracting `reserve_bytes` downstream
// yields an effective allocatable limit of `mem_available - os_headroom` (or `mem_available / 2`
// when `mem_available <= os_headroom`) without stacking the discrete VRAM reserve on top of OS
// headroom. Explicit reserves larger than `os_headroom` remain effective because the cap never
// exceeds `mem_available` or `l0_reported`.
inline uint64_t uma_safe_total_vram_bytes(uint64_t l0_reported_bytes,
                                          uint64_t mem_available_bytes,
                                          uint64_t reserve_bytes,
                                          uint64_t os_headroom_bytes = kUmaOsHeadroomBytes) {
    if (mem_available_bytes == 0) return l0_reported_bytes;
    const uint64_t target_allocatable = (mem_available_bytes > os_headroom_bytes)
        ? (mem_available_bytes - os_headroom_bytes)
        : (mem_available_bytes / 2);
    const uint64_t with_reserve = (target_allocatable <= UINT64_MAX - reserve_bytes)
        ? (target_allocatable + reserve_bytes)
        : UINT64_MAX;
    const uint64_t uma_cap = std::min(mem_available_bytes, with_reserve);
    if (l0_reported_bytes == 0) return uma_cap;
    return std::min(l0_reported_bytes, uma_cap);
}

// Detect Intel compute-runtime < 26.44 on Linux xe, which scales Level Zero totalSize to 95%
// of KMD usable VRAM instead of 98% (commit a9797c6e3cc8).
inline bool is_legacy_95pct_neo_runtime(uint64_t l0_total_bytes, uint64_t kmd_usable_bytes,
                                        uint32_t pci_device_id = 0) {
    if (l0_total_bytes == 0) return false;
    if (kmd_usable_bytes > l0_total_bytes) {
        return (static_cast<double>(l0_total_bytes) / static_cast<double>(kmd_usable_bytes)) < 0.965;
    }
    // Older NEO (< 26.44) leaves ze_device_memory_ext_properties_t.physicalSize == 0.
    // Match known Battlemage SKUs in their non-ECC 95% band (below the 98% midpoint).
    const uint32_t fam = pci_device_id & 0xFFF0u;
    if (fam == 0xE220u) {
        // 32 GiB Arc Pro B65 / B70: 95% ~= 30.30 GiB, 98% ~= 31.25 GiB (ECC is ~28 GiB).
        return l0_total_bytes >= (29ULL << 30) && l0_total_bytes < (31500ULL << 20);
    }
    if (pci_device_id == 0xE211u) {
        // 24 GiB Arc Pro B60: 95% ~= 22.71 GiB, 98% ~= 23.43 GiB.
        return l0_total_bytes >= (22ULL << 30) && l0_total_bytes < (23600ULL << 20);
    }
    if (pci_device_id == 0xE212u) {
        // 16 GiB Arc Pro B50: 95% ~= 15.14 GiB, 98% ~= 15.62 GiB.
        return l0_total_bytes >= (14800ULL << 20) && l0_total_bytes < (15750ULL << 20);
    }
    if (pci_device_id == 0xE20Bu) {
        // 12 GiB Arc B580: 95% ~= 11.33 GiB, 98% ~= 11.69 GiB.
        return l0_total_bytes >= (11ULL << 30) && l0_total_bytes < (11780ULL << 20);
    }
    return false;
}

inline uint64_t estimated_98pct_recovery_bytes(uint64_t l0_total_bytes, uint64_t kmd_usable_bytes) {
    if (l0_total_bytes == 0) return 0ULL;
    const uint64_t target = (kmd_usable_bytes > l0_total_bytes)
        ? static_cast<uint64_t>(static_cast<double>(kmd_usable_bytes) * 0.98)
        : static_cast<uint64_t>(static_cast<double>(l0_total_bytes) * (0.98 / 0.95));
    return (target > l0_total_bytes) ? (target - l0_total_bytes) : 0ULL;
}

inline uint64_t nemochonk_effective_reserve_bytes(uint64_t scratch_only_bytes,
                                                  uint64_t runtime_reserve_bytes,
                                                  uint64_t extra_reserve_bytes) {
    return scratch_only_bytes + runtime_reserve_bytes + extra_reserve_bytes;
}

inline uint64_t parse_vram_reserve_mb(const std::string& text, const std::string& source) {
    const std::string what = source + " must be an integer in 128..16384 MiB";
    if (text.empty()) throw std::runtime_error(what + " (got an empty value)");
    uint64_t value = 0;
    for (char c : text) {
        if (c < '0' || c > '9') throw std::runtime_error(what + " (got '" + text + "')");
        const uint64_t digit = (uint64_t)(c - '0');
        if (value > (kVramReserveMaxMb - digit) / 10) {
            value = kVramReserveMaxMb + 1;
            break;
        }
        value = value * 10 + digit;
    }
    if (value < kVramReserveMinMb || value > kVramReserveMaxMb) {
        throw std::runtime_error(what + " (got '" + text + "')");
    }
    return value;
}

} // namespace xe2
