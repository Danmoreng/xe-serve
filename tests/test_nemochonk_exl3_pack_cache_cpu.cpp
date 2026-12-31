// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU check for the NemoChonk EXL3 pack cache: padded record size, tmpfs refusal,
// legacy leak cleanup, disk round-trip, and budget eviction. No GPU required.

#include "../src/nemochonk_exl3_pack_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace xe2;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

static std::filesystem::path make_temp_dir(const char* prefix) {
    const auto base = std::filesystem::temp_directory_path();
    for (int i = 0; i < 64; ++i) {
        auto p = base / (std::string(prefix) + std::to_string(i) + "_" + std::to_string(
#if defined(_WIN32)
            0
#else
            (long long)::getpid()
#endif
        ));
        std::error_code ec;
        if (std::filesystem::create_directory(p, ec)) return p;
    }
    throw std::runtime_error("cannot create temp dir");
}

int main() {
    // Nano 95B EXL3 b4/4: L=768, I=4096. Padded slot is 1630208 bytes.
    // 29 layers * 512 experts = 14848 records = 23084 MiB, matching the reported leftover `shared`.
    const size_t w1 = (768 / 128) * (2 * 4) * 4096 * 4;
    const size_t w2 = (4096 / 128) * (2 * 4) * 768 * 4;
    const size_t sc = (size_t)(768 + 4096) * 2;
    const Exl3PackCacheGeom g = exl3_pack_cache_geom(w1, sc, w2, sc);
    CHECK(g.slot_bytes == 1630208u);
    CHECK(14848ull * (uint64_t)g.slot_bytes == 23084ull * 1024ull * 1024ull);

    CHECK(exl3_pack_cache_legacy_name("42945377992818_4_4.bin"));
    CHECK(!exl3_pack_cache_legacy_name("notes.txt"));
    CHECK(!exl3_pack_cache_legacy_name("1_2.bin"));

    const auto disk = make_temp_dir("xe_nc_pack_");
    CHECK(!exl3_pack_cache_path_is_ram_backed(disk.string()));

    std::vector<uint8_t> slot(g.slot_bytes, 0);
    slot[0] = 0x5a;
    slot[g.slot_bytes - 1] = 0xa5;
    exl3_pack_cache_save(disk.string(), 42, 4, 4, slot.data(), slot.size());
    std::vector<uint8_t> back(g.slot_bytes, 0);
    CHECK(exl3_pack_cache_load(disk.string(), 42, 4, 4, back.data(), back.size()));
    CHECK(back[0] == 0x5a && back[g.slot_bytes - 1] == 0xa5);
    CHECK(!std::filesystem::exists(exl3_pack_cache_path(disk.string(), 42, 4, 4) + ".tmp"));

#if !defined(_WIN32)
    if (std::filesystem::exists("/dev/shm")) {
        CHECK(exl3_pack_cache_path_is_ram_backed("/dev/shm"));
        const auto shm_home = std::filesystem::path("/dev/shm") / ("xe-nc-pack-home-" + std::to_string((long long)::getpid()));
        std::error_code ec;
        std::filesystem::create_directories(shm_home / ".cache/xe-serve/exl3-packed", ec);
        CHECK(!ec);
        const auto leak = shm_home / ".cache/xe-serve/exl3-packed" / "7_4_4.bin";
        {
            std::ofstream f(leak, std::ios::binary);
            f << "leak";
        }
        CHECK(std::filesystem::exists(leak));

        const char* old_home = std::getenv("HOME");
        const std::string saved_home = old_home ? old_home : "";
        ::setenv("HOME", shm_home.c_str(), 1);
        ::unsetenv("XE_NC_EXL3_PACK_CACHE_DIR");
        ::setenv("XE_NC_EXL3_PACK_CACHE_GB", "64", 1);

        const uint64_t purged = exl3_pack_cache_purge_legacy_flat(exl3_pack_cache_legacy_dir());
        CHECK(purged > 0);
        CHECK(!std::filesystem::exists(leak));

        // Recreate a leftover and resolve: the cache must not stay on tmpfs, and the leftover must go.
        {
            std::ofstream f(leak, std::ios::binary);
            f << "leak2";
        }
        const Exl3PackCacheLoc loc = exl3_pack_cache_resolve(disk.string());
        CHECK(!std::filesystem::exists(leak));
        if (loc.persist) {
            CHECK(!exl3_pack_cache_path_is_ram_backed(loc.dir));
            CHECK(loc.dir.find("/dev/shm") == std::string::npos);
        }

        bool threw = false;
        ::setenv("XE_NC_EXL3_PACK_CACHE_DIR", "/dev/shm/xe-nc-pack-override", 1);
        try {
            (void)exl3_pack_cache_resolve(disk.string());
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        ::unsetenv("XE_NC_EXL3_PACK_CACHE_DIR");

        if (!saved_home.empty()) ::setenv("HOME", saved_home.c_str(), 1);
        else ::unsetenv("HOME");
        std::filesystem::remove_all(shm_home, ec);

        // After this process exits, /dev/shm must not retain the test files.
        CHECK(!std::filesystem::exists(shm_home));
    }
#endif

    // Budget: two files, cap below their combined size, oldest evicted.
    const auto budget = make_temp_dir("xe_nc_pack_budget_");
    {
        std::ofstream a(budget / "a.bin", std::ios::binary);
        a << std::string(100, 'a');
        std::ofstream b(budget / "b.bin", std::ios::binary);
        b << std::string(100, 'b');
    }
    CHECK(exl3_pack_cache_dir_bytes(budget.string()) >= 200);
    exl3_pack_cache_enforce_budget(budget.string(), 150);
    CHECK(exl3_pack_cache_dir_bytes(budget.string()) <= 150);

    std::error_code ec;
    std::filesystem::remove_all(disk, ec);
    std::filesystem::remove_all(budget, ec);

    if (g_fail) {
        std::fprintf(stderr, "%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_exl3_pack_cache_cpu: PASS\n");
    return 0;
}
