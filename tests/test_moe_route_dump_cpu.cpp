// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of the XE_MOE_ROUTE_DUMP writer (src/qwen4_moe_route_dump.hpp).
//
//   g++ -std=c++20 -O2 -Isrc -o test_moe_route_dump_cpu tests/test_moe_route_dump_cpu.cpp && ./test_moe_route_dump_cpu
//
// What a failure means: a dump an offline cache simulator would misread (wrong ids, wrong layer or token), a writer that
// accepts an unwritable path or an out-of-range router id, or a disabled dump that does work.
#include "../src/qwen4_moe_route_dump.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <unistd.h>

using namespace xe2;

static int g_fail = 0, g_n = 0;
#define CHECK(c) do { ++g_n; if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); } } while (0)

template <class F> static bool throws(F f) { try { f(); } catch (const std::exception&) { return true; } return false; }

static std::string slurp(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

int main() {
    const std::string path = "/tmp/xe_route_dump_test_" + std::to_string((long)getpid()) + ".bin";
    {
        MoeRouteDump d;
        CHECK(!d.on());
        const int32_t ids[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        d.record(0, 0, 1, ids);   // closed: no-op, no throw
        CHECK(throws([&] { d.open("", 4, 256, 8); }));
        CHECK(throws([&] { d.open("/nonexistent-dir-xe/x.bin", 4, 256, 8); }));
        CHECK(throws([&] { d.open(path, 0, 256, 8); }));
        CHECK(throws([&] { d.open(path, 4, 40000, 8); }));
        CHECK(throws([&] { d.open(path, 4, 256, 17); }));
        CHECK(!d.on());
        d.open(path, 4, 256, 2);
        CHECK(d.on());
        CHECK(throws([&] { d.open(path, 4, 256, 2); }));   // double open
        const int32_t r0[2] = {255, 0}, r1[4] = {10, 11, 12, 13}, r2[2] = {7, 9};
        d.record(5, 0, 1, r0);
        d.record(5, 3, 2, r1);   // verify step: 2 rows
        d.record(7, 1, 1, r2);
        const int32_t bad_hi[2] = {256, 0}, bad_lo[2] = {0, -1};
        CHECK(throws([&] { d.record(8, 0, 1, bad_hi); }));
        CHECK(throws([&] { d.record(8, 0, 1, bad_lo); }));
        CHECK(throws([&] { d.record(8, 4, 1, r0); }));    // layer out of range
        CHECK(throws([&] { d.record(8, 0, 0, r0); }));    // zero rows
    }
    const std::string b = slurp(path);
    // header 24 B; records: (8 + 4) + (8 + 8) + (8 + 4) = 40 B (the rejected records wrote nothing)
    CHECK(b.size() == 24 + 12 + 16 + 12);
    CHECK(b.compare(0, 8, "XEMRD001") == 0);
    auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, b.data() + o, 4); return v; };
    auto i16 = [&](size_t o) { int16_t v; std::memcpy(&v, b.data() + o, 2); return (int)v; };
    CHECK(u32(8) == 4 && u32(12) == 256 && u32(16) == 2 && u32(20) == 0);
    size_t o = 24;
    CHECK(u32(o) == 5 && (uint8_t)b[o + 4] == 0 && (uint8_t)b[o + 5] == 1);
    CHECK(i16(o + 8) == 255 && i16(o + 10) == 0);
    o += 12;
    CHECK(u32(o) == 5 && (uint8_t)b[o + 4] == 3 && (uint8_t)b[o + 5] == 2);
    CHECK(i16(o + 8) == 10 && i16(o + 10) == 11 && i16(o + 12) == 12 && i16(o + 14) == 13);
    o += 16;
    CHECK(u32(o) == 7 && (uint8_t)b[o + 4] == 1 && (uint8_t)b[o + 5] == 1);
    CHECK(i16(o + 8) == 7 && i16(o + 10) == 9);
    std::remove(path.c_str());
    std::printf("test_moe_route_dump_cpu: %d/%d checks passed\n", g_n - g_fail, g_n);
    return g_fail ? 1 : 0;
}
