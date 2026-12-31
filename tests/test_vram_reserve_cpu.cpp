// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only validation for the configurable VRAM reserve parser.
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_vram_reserve_cpu.cpp -o /tmp/test_vram_reserve_cpu
//   /tmp/test_vram_reserve_cpu
#include "vram_reserve.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const std::string& name) {
    if (ok) std::printf("[PASS] %s\n", name.c_str());
    else {
        std::printf("[FAIL] %s\n", name.c_str());
        ++failures;
    }
}

bool throws_invalid(const std::string& text) {
    try {
        (void)xe2::parse_vram_reserve_mb(text, "--vram-reserve-mb");
        return false;
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find("128..16384") != std::string::npos;
    }
}

} // namespace

int main() {
    check(xe2::parse_vram_reserve_mb("128", "--vram-reserve-mb") == 128, "minimum reserve 128 MiB is accepted");
    check(xe2::parse_vram_reserve_mb("1024", "--vram-reserve-mb") == 1024, "default reserve 1024 MiB is accepted");
    check(xe2::parse_vram_reserve_mb("16384", "XE_VRAM_RESERVE_MB") == 16384, "maximum reserve 16384 MiB is accepted");
    check(throws_invalid("127"), "reserve below 128 MiB is rejected");
    check(throws_invalid("16385"), "reserve above 16384 MiB is rejected");
    check(throws_invalid(""), "empty reserve is rejected");
    check(throws_invalid("abc"), "non-numeric reserve is rejected");
    check(throws_invalid("12x"), "trailing junk is rejected");
    check(throws_invalid("-1"), "negative reserve is rejected");
    check(throws_invalid("9999999999999999999999999999991024"), "huge reserve cannot overflow into a valid value");
    xe2::set_vram_reserve_bytes(256ULL << 20);
    check(xe2::vram_reserve_bytes() == (256ULL << 20), "runtime reserve setter is observed by consumers");
    check(xe2::vram_reserve_kv_pool_bytes(12ULL << 30) == (256ULL << 20), "explicit reserve is exact on a small card");
    xe2::set_vram_reserve_bytes(1024ULL << 20, false);
    check(xe2::vram_reserve_kv_pool_bytes(12ULL << 30) == (512ULL << 20), "default small-card KV pool keeps the legacy 512 MiB allowance");
    check(xe2::vram_reserve_kv_pool_bytes(24ULL << 30) == (1024ULL << 20), "default large-card KV pool keeps 1024 MiB");

    // Allocatable budget helper
    check(xe2::vram_allocatable_bytes(32ULL << 30, 1ULL << 30) == (31ULL << 30), "allocatable subtracts reserve from total");
    check(xe2::vram_allocatable_bytes(512ULL << 20, 1ULL << 30) == 0ULL, "allocatable clamps to zero when reserve exceeds total");

    // Intel compute-runtime 95% vs 98% detection (exact KMD usable bytes + fallback on old NEO where physicalSize==0)
    constexpr uint64_t kB70KmdUsable = 34242297856ULL; // 31.890625 GiB (32 GiB - 112 MiB KMD)
    constexpr uint64_t kB70Neo2605   = 32530182144ULL; // 30.296093 GiB (95%)
    constexpr uint64_t kB70Neo2644   = 33557450752ULL; // 31.252811 GiB (98%)
    check(xe2::is_legacy_95pct_neo_runtime(kB70Neo2605, kB70KmdUsable, 0xE223u), "exact ratio flags NEO 26.05 (95%) on B70");
    check(!xe2::is_legacy_95pct_neo_runtime(kB70Neo2644, kB70KmdUsable, 0xE223u), "exact ratio accepts NEO 26.44 (98%) on B70");
    check(xe2::is_legacy_95pct_neo_runtime(kB70Neo2605, 0ULL, 0xE223u), "fallback flags NEO 26.05 (physicalSize=0) on B70");
    check(!xe2::is_legacy_95pct_neo_runtime(kB70Neo2644, 0ULL, 0xE223u), "fallback accepts NEO 26.44 on B70");
    check(!xe2::is_legacy_95pct_neo_runtime(28ULL << 30, 0ULL, 0xE223u), "fallback does not misclassify ECC-enabled B70 (~28 GiB)");
    check(xe2::is_legacy_95pct_neo_runtime(12160965017ULL, 0ULL, 0xE20Bu), "fallback flags NEO 26.05 (11.33 GiB) on B580");
    check(!xe2::is_legacy_95pct_neo_runtime(12544995491ULL, 0ULL, 0xE20Bu), "fallback accepts NEO 26.44 (11.68 GiB) on B580");
    const uint64_t rec_exact = xe2::estimated_98pct_recovery_bytes(kB70Neo2605, kB70KmdUsable);
    check(rec_exact > (970ULL << 20) && rec_exact < (990ULL << 20), "B70 95%->98% recovery estimate is ~980 MiB");

    // NemoChonk non-doubling reserve helper
    constexpr uint64_t kNcScratch = 1344ULL << 20;
    check(xe2::nemochonk_effective_reserve_bytes(kNcScratch, 1024ULL << 20, 0ULL) == (2368ULL << 20),
          "NemoChonk default reserve matches legacy 2368 MiB");
    check(xe2::nemochonk_effective_reserve_bytes(kNcScratch, 512ULL << 20, 0ULL) == (1856ULL << 20),
          "NemoChonk explicit 512 MiB reserve reduces headroom instead of adding on top of 1024 MiB");
    check(xe2::nemochonk_effective_reserve_bytes(kNcScratch, 512ULL << 20, 1000ULL << 20) == (2856ULL << 20),
          "NemoChonk combines runtime reserve + extra vision reserve cleanly");

    // UMA reserve defaults and non-double-counted OS headroom cap
    constexpr uint64_t mib = 1ULL << 20;
    constexpr uint64_t gib = 1ULL << 30;
    check(xe2::kUmaVramReserveDefaultMb == 256 && xe2::kUmaOsHeadroomBytes == 2 * gib,
          "UMA defaults use 256 MiB runtime reserve and 2 GiB OS headroom");
    xe2::set_vram_reserve_bytes(1024 * mib, false);
    xe2::set_vram_reserve_uma(true);
    check(xe2::vram_reserve_uma(), "UMA mode flag is enabled");
    check(xe2::vram_reserve_bytes() == 256 * mib, "unconfigured UMA runtime reserve lowers to 256 MiB");
    check(xe2::vram_reserve_kv_pool_bytes(12 * gib) == 256 * mib,
          "unconfigured UMA KV pool reserve matches runtime reserve");
    xe2::set_vram_reserve_bytes(768 * mib, true);
    xe2::set_vram_reserve_uma(true);
    check(xe2::vram_reserve_bytes() == 768 * mib, "explicit reserve is preserved in UMA mode");
    xe2::set_vram_reserve_bytes(1024 * mib, false);
    xe2::set_vram_reserve_uma(false);
    check(xe2::vram_reserve_bytes() == 1024 * mib, "disabling UMA restores 1024 MiB default reserve");
    check(xe2::vram_reserve_kv_pool_bytes(12 * gib) == 512 * mib,
          "disabling UMA restores small-card 512 MiB KV pool allowance");

    const uint64_t cap_uma_def = xe2::uma_safe_total_vram_bytes(32 * gib, 26 * gib, 256 * mib);
    check(cap_uma_def == 24 * gib + 256 * mib, "UMA cap includes 256 MiB reserve without double-reserving");
    check(xe2::vram_allocatable_bytes(cap_uma_def, 256 * mib) == 24 * gib,
          "UMA allocatable equals MemAvailable - 2 GiB with 256 MiB reserve");

    const uint64_t cap_uma_1g = xe2::uma_safe_total_vram_bytes(32 * gib, 26 * gib, 1024 * mib);
    check(cap_uma_1g == 25 * gib, "UMA cap includes 1 GiB reserve without stacking on 2 GiB OS headroom");
    check(xe2::vram_allocatable_bytes(cap_uma_1g, 1024 * mib) == 24 * gib,
          "UMA allocatable equals MemAvailable - 2 GiB with 1 GiB reserve");

    const uint64_t cap_uma_4g = xe2::uma_safe_total_vram_bytes(32 * gib, 26 * gib, 4 * gib);
    check(cap_uma_4g == 26 * gib, "UMA cap never exceeds MemAvailable when explicit reserve > OS headroom");
    check(xe2::vram_allocatable_bytes(cap_uma_4g, 4 * gib) == 22 * gib,
          "explicit 4 GiB reserve on UMA is honored in full");

    check(xe2::uma_safe_total_vram_bytes(16 * gib, 26 * gib, 256 * mib) == 16 * gib,
          "UMA cap never exceeds L0 reported device limit");
    check(xe2::uma_safe_total_vram_bytes(0ULL, 20 * gib, 256 * mib) == 18 * gib + 256 * mib,
          "UMA cap works when L0 reports zero total VRAM");
    check(xe2::uma_safe_total_vram_bytes(16 * gib, 0ULL, 256 * mib) == 16 * gib,
          "UMA cap leaves L0 reported limit untouched when MemAvailable is unknown");
    const uint64_t cap_low = xe2::uma_safe_total_vram_bytes(16 * gib, 1536 * mib, 256 * mib);
    check(cap_low == 1024 * mib && xe2::vram_allocatable_bytes(cap_low, 256 * mib) == 768 * mib,
          "low-memory UMA caps allocatable to MemAvailable / 2 without double-reserving");
    check(xe2::uma_safe_total_vram_bytes(32 * gib, 20 * gib, UINT64_MAX - 1024ULL) == 20 * gib,
          "UMA cap saturates without integer overflow on huge reserve");

    // Qwen4 UMA auto prefill chunk policy (prevents discrete M=4096/8192 scratch over-allocation on iGPUs)
    check(xe2::qwen4_auto_prefill_chunk_base(0, true, false, 131072) == 1024,
          "integrated UMA defaults Qwen4 prefill chunk to 1024");
    check(xe2::qwen4_auto_prefill_chunk_base(2048, true, false, 131072) == 2048,
          "explicit --prefill-chunk overrides integrated UMA default");
    check(xe2::qwen4_auto_prefill_chunk_base(0, false, false, 131072) == 2048,
          "discrete GPU keeps 2048 base prefill chunk for max_seq >= 2048");
    check(xe2::qwen4_auto_prefill_chunk_base(0, false, false, 1024) == 1024,
          "discrete GPU keeps 1024 base prefill chunk for max_seq < 2048");
    check(xe2::qwen4_auto_prefill_chunk_base(0, false, true, 65536, 9.2) == 512,
          "MoE offload under <= 10 GiB cap keeps 512 prefill chunk");
    check(xe2::qwen4_auto_prefill_chunk_base(0, false, true, 65536, 12.0) == 1024,
          "MoE offload above 10 GiB keeps 1024 prefill chunk");
    check(!xe2::qwen4_allow_large_prefill_upgrade(0, true, false, 131072, 28 * gib),
          "integrated UMA never auto-upgrades Qwen4 prefill chunk to 4096/8192");
    check(xe2::qwen4_allow_large_prefill_upgrade(0, false, false, 131072, 28 * gib),
          "discrete 28+ GiB GPU still auto-upgrades Qwen4 prefill chunk");
    check(!xe2::qwen4_allow_large_prefill_upgrade(2048, false, false, 131072, 28 * gib),
          "explicit --prefill-chunk disables discrete large-chunk auto-upgrade");

    if (failures == 0) std::printf("51 passed, 0 failed\n");
    return failures == 0 ? 0 : 1;
}
