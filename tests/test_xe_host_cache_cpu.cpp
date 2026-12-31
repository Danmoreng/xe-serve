// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU check for the shared host-cache helper: tmpfs rejection, size cap,
// unlink-after-create scratch files, and no leftover /dev/shm objects.

#include "../src/xe_host_cache.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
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

int main() {
    const auto disk = std::filesystem::temp_directory_path() /
                      ("xe-host-cache-" + std::to_string(
#if defined(_WIN32)
                                                 0
#else
                                                 (long long)::getpid()
#endif
                                                 ));
    std::filesystem::create_directories(disk);
    CHECK(!xe_path_is_ram_backed(disk.string()));
    CHECK(xe_ensure_disk_dir((disk / "ok").string()));

    {
        std::ofstream a(disk / "a.bin", std::ios::binary);
        a << std::string(80, 'a');
        std::ofstream b(disk / "b.bin", std::ios::binary);
        b << std::string(80, 'b');
    }
    CHECK(xe_dir_bytes(disk.string()) >= 160);
    xe_enforce_dir_cap(disk.string(), 100);
    CHECK(xe_dir_bytes(disk.string()) <= 100);

    bool threw = false;
    try {
        xe_require_disk_dir(disk.string(), "disk");
    } catch (...) {
        threw = true;
    }
    CHECK(!threw);

#if !defined(_WIN32)
    if (std::filesystem::exists("/dev/shm")) {
        CHECK(xe_path_is_ram_backed("/dev/shm"));
        threw = false;
        try {
            xe_require_disk_dir("/dev/shm", "shm");
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(xe_warn_disable_ram_cache("/dev/shm", "optional-cache"));
        CHECK(!xe_warn_disable_ram_cache(disk.string(), "optional-cache"));
        CHECK(!xe_ensure_disk_dir("/dev/shm/xe-host-cache-should-not-exist"));

        std::string err;
        const int fd = xe_scratch_fd(disk.string(), err);
        CHECK(fd >= 0);
        if (fd >= 0) {
            CHECK(::write(fd, "xyz", 3) == 3);
            ::close(fd);
        }
        bool leftover = false;
        for (const auto& ent : std::filesystem::directory_iterator(disk)) {
            if (ent.path().filename().string().rfind("xe-scratch-", 0) == 0) leftover = true;
        }
        CHECK(!leftover);

        const std::string shm_name = "/xe-hc-" + std::to_string((long long)::getpid()) + "-t";
        XeShmMapping mapped;
        CHECK(xe_shm_create_map(shm_name, 4096, mapped, err));
        xe_shm_unlink(shm_name);
        const std::string shm_file = "/dev/shm" + shm_name;
        CHECK(!std::filesystem::exists(shm_file));
        mapped.reset();
        CHECK(!std::filesystem::exists(shm_file));
    }
#endif

    std::error_code ec;
    std::filesystem::remove_all(disk, ec);
    if (g_fail) {
        std::fprintf(stderr, "%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("test_xe_host_cache_cpu: PASS\n");
    return 0;
}
