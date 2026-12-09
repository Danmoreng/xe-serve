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
    if (failures == 0) std::printf("14 passed, 0 failed\n");
    return failures == 0 ? 0 : 1;
}
