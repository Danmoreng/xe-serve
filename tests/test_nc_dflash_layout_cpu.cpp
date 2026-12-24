// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/nc_dflash_layout.hpp"

#include <array>
#include <cstdio>
#include <random>
#include <vector>

using namespace xe2;

static int failures;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); ++failures; } } while (0)

template<class F> static bool rejects(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return true; }
    catch (const std::runtime_error&) { return true; }
    return false;
}

// Reconstruct the W4 values consumed by each subgroup lane. This follows the
// kernel's block_read8 addresses rather than the host-side transpose loop.
static bool matches(std::span<const uint32_t> packed, std::span<const uint8_t> src, int n, int k) {
    for (int row = 0; row < n; ++row) {
        const size_t tile = static_cast<size_t>(row / 16) * (k / 32) * 64;
        for (int c = 0; c < k; c += 64) {
            const size_t base = tile + (c / 32) * 64 + row % 16;
            for (int j = 0; j < 64; ++j) {
                const uint32_t word = packed[base + (j / 8) * 16];
                const int got = (word >> (4 * (j % 8))) & 15;
                const int expected = (src[(row * k + c + j) / 2] >> (4 * (j % 2))) & 15;
                if (got != expected) return false;
            }
        }
    }
    return true;
}

static void test_layout(int n, int k, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> bytes(1 + n * k / 2);
    for (auto& b : bytes) b = static_cast<uint8_t>(rng());
    const auto src = std::span(bytes).subspan(1); // unaligned safetensors payload
    std::vector<uint32_t> dst(n * k / 8);
    nc_dflash_q4_t16(dst, src, n, k);
    CHECK(matches(dst, src, n, k));

    // Separate Q, K and V uploads, then ingest using only the KV suffix.
    if (n == 5120) {
        std::vector<uint32_t> fused(dst.size());
        size_t offset = 0;
        for (int rows : {3072, 1024, 1024}) {
            const size_t size = rows * k / 8;
            nc_dflash_q4_t16(std::span(fused).subspan(offset, size), src.subspan(4 * offset, 4 * size), rows, k);
            offset += size;
        }
        CHECK(fused == dst);
        CHECK(matches(std::span(fused).subspan(3072 * k / 8), src.subspan(3072 * k / 2), 2048, k));
    }

    CHECK(rejects([&] { nc_dflash_q4_t16(dst, src.subspan(1), n, k); }));
    CHECK(rejects([&] { nc_dflash_q4_t16(std::span(dst).subspan(1), src, n, k); }));
}

static void test_modes() {
    constexpr auto name = "XE_NC_DFLASH_Q4_SPLIT";
    unsetenv(name);
    CHECK(nc_dflash_split_mode() == 2);
    for (const char* off : {"", "0", "off", "False", "no"}) {
        setenv(name, off, 1);
        CHECK(nc_dflash_split_mode() == 0);
    }
    for (const char* on : {"1", "on", "TRUE", "yes"}) {
        setenv(name, on, 1);
        CHECK(nc_dflash_split_mode() == 1);
    }
    setenv(name, "2", 1);
    CHECK(nc_dflash_split_mode() == 2);
    for (const char* bad : {"-1", "3", "2x", " 2", "02"}) {
        setenv(name, bad, 1);
        CHECK(rejects([] { nc_dflash_split_mode(); }));
    }
    unsetenv(name);

    CHECK(nc_dflash_q4_splits(0, 1, 3072, 12288, true, true) == 1);
    CHECK(nc_dflash_q4_splits(1, 16, 8192, 3072, true, true) == 4);
    CHECK(nc_dflash_q4_splits(1, 16, 3072, 12288, true, true) == 4);
    CHECK(nc_dflash_q4_splits(2, 16, 3072, 12288, true, true) == 8);
    CHECK(nc_dflash_q4_splits(2, 16, 5120, 3072, true, true) == 4);
    CHECK(nc_dflash_q4_splits(2, 16, 24576, 3072, true, true) == 1);
    CHECK(nc_dflash_q4_splits(2, 17, 2048, 3072, true, true) == 1);
    CHECK(nc_dflash_q4_splits(2, 16, 3072, 12288, true, false) == 4);
    CHECK(nc_dflash_q4_splits(2, 16, 3072, 12288, false, false) == 1);
}

static void test_pair8_shapes() {
    alignas(16) uint8_t mem[32]{};
    for (int rows = 1; rows <= 16; ++rows)
        CHECK(nc_dflash_pair8_shape(rows, 2050, 3072, 3080, mem, mem) == (rows >= 5 && rows <= 8));
    CHECK(nc_dflash_pair8_shape(5, 2048, 2048, 2048, mem, mem));
    CHECK(!nc_dflash_pair8_shape(5, 2051, 3072, 3072, mem, mem));
    CHECK(!nc_dflash_pair8_shape(5, 1536, 3072, 3072, mem, mem));
    CHECK(!nc_dflash_pair8_shape(5, 3072, 1536, 1536, mem, mem));
    CHECK(!nc_dflash_pair8_shape(5, 3072, 2176, 2176, mem, mem));
    CHECK(!nc_dflash_pair8_shape(5, 3072, 3072, 3073, mem, mem));
    CHECK(!nc_dflash_pair8_shape(5, 3072, 3072, 3064, mem, mem));
    CHECK(!nc_dflash_pair8_shape(5, 3072, 3072, 3072, mem + 2, mem));
    CHECK(!nc_dflash_pair8_shape(5, 3072, 3072, 3072, mem, mem + 2));
    CHECK(!nc_dflash_pair8_shape(5, 3072, 3072, 3072, nullptr, mem));
}

int main() {
    test_pair8_shapes();
    test_modes();
    test_layout(16, 256, 1);
    test_layout(5120, 3072, 42);
    test_layout(64, 12288, 1234);
    std::array<uint32_t, 512> dst{};
    std::array<uint8_t, 2048> src{};
    CHECK(rejects([&] { nc_dflash_q4_t16(dst, src, 8, 512); }));
    CHECK(rejects([&] { nc_dflash_q4_t16(dst, src, 32, 128); }));
    CHECK(rejects([] { nc_dflash_q4_t16({}, {}, 0, 256); }));
    CHECK(rejects([] { nc_dflash_q4_t16({}, {}, 16, 0); }));
    if (!failures) std::puts("PASS: Nano DFlash2 INT4 tiles, fused KV view and split dispatch");
    return failures != 0;
}
