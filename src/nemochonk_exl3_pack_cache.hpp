// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Disk cache for repacked NemoChonk EXL3 expert records.
//
// Each file is the padded host-slot layout (4 KiB-aligned pieces with +8 KiB headroom), which the
// 3-tier O_DIRECT / BCS path reads directly. The resident loader converts to tightly packed slabs.
//
// The cache is a cross-run disk artifact, not process shared memory. It must never land on tmpfs,
// ramfs, or another RAM-backed filesystem: those pages stay allocated after the process exits and
// show up as `shared` in `free`. Nano 95B EXL3 b4/4 writes 14848 records of 1630208 bytes
// (23084 MiB) when both --tp 2 ranks pack their owned experts.

#include "env_num.hpp"
#include "host_util.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#if !defined(_WIN32)
#include <sys/vfs.h>
#endif

namespace xe2 {

struct Exl3PackCacheGeom {
    size_t off[4] = {0, 0, 0, 0};
    size_t bytes[4] = {0, 0, 0, 0};
    size_t slot_bytes = 0;
};

inline Exl3PackCacheGeom exl3_pack_cache_geom(size_t w1, size_t w1s, size_t w2, size_t w2s) {
    auto pad4k = [](size_t n) -> size_t { return (n + 4095ULL) & ~4095ULL; };
    Exl3PackCacheGeom g;
    g.bytes[0] = w1;
    g.bytes[1] = w1s;
    g.bytes[2] = w2;
    g.bytes[3] = w2s;
    const size_t c0 = pad4k(w1 + 8192ULL), c1 = pad4k(w1s + 8192ULL);
    const size_t c2 = pad4k(w2 + 8192ULL), c3 = pad4k(w2s + 8192ULL);
    g.off[0] = 0;
    g.off[1] = g.off[0] + c0;
    g.off[2] = g.off[1] + c1;
    g.off[3] = g.off[2] + c2;
    g.slot_bytes = g.off[3] + c3;
    return g;
}

inline bool exl3_pack_cache_path_is_ram_backed(const std::string& path) {
#if defined(_WIN32)
    (void)path;
    return false;
#else
    if (path.empty()) return false;
    std::error_code ec;
    std::filesystem::path probe = path;
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        const auto parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
    }
    if (probe.empty()) probe = ".";
    struct statfs st {};
    if (::statfs(probe.c_str(), &st) != 0) return false;
    // linux/magic.h: TMPFS_MAGIC, RAMFS_MAGIC. Also treat a path under /dev/shm or /run as RAM-backed
    // even when the mount is a bind of tmpfs with a different reported type.
    constexpr unsigned long kTmpfsMagic = 0x01021994UL;
    constexpr unsigned long kRamfsMagic = 0x858458f6UL;
    if (static_cast<unsigned long>(st.f_type) == kTmpfsMagic ||
        static_cast<unsigned long>(st.f_type) == kRamfsMagic) {
        return true;
    }
    const std::string canon = std::filesystem::weakly_canonical(probe, ec).string();
    const std::string& p = ec ? probe.string() : canon;
    return p == "/dev/shm" || p.rfind("/dev/shm/", 0) == 0 || p == "/run" || p.rfind("/run/", 0) == 0;
#endif
}

inline std::string exl3_pack_cache_legacy_dir() {
    const char* home = env_str("HOME");
#if defined(_WIN32)
    if (home == nullptr) home = env_str("USERPROFILE");
#endif
    if (home != nullptr) return std::string(home) + "/.cache/xe-serve/exl3-packed";
    return ".cache/xe-serve/exl3-packed";
}

inline bool exl3_pack_cache_legacy_name(const std::string& name) {
    // {key}_{bits1}_{bits2}.bin
    int underscores = 0;
    if (name.size() < 8 || name.compare(name.size() - 4, 4, ".bin") != 0) return false;
    for (size_t i = 0; i + 4 < name.size(); ++i) {
        const char c = name[i];
        if (c == '_') {
            ++underscores;
            continue;
        }
        if (c < '0' || c > '9') return false;
    }
    return underscores == 2;
}

// Drop the pre-fix flat cache. Those files have no model identity and, when ~/.cache is tmpfs,
// they are the host shared-memory leak that survives process exit.
inline uint64_t exl3_pack_cache_purge_legacy_flat(const std::string& dir) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return 0;
    uint64_t freed = 0;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!ent.is_regular_file(ec)) continue;
        const std::string name = ent.path().filename().string();
        if (!exl3_pack_cache_legacy_name(name)) continue;
        const uint64_t sz = static_cast<uint64_t>(ent.file_size(ec));
        if (std::filesystem::remove(ent.path(), ec)) freed += sz;
    }
    return freed;
}

inline std::string exl3_pack_cache_model_key(const std::string& model_dir) {
    std::error_code ec;
    std::filesystem::path canon = std::filesystem::weakly_canonical(model_dir, ec);
    const std::string key = ec ? model_dir : canon.string();
    const uint64_t h = fnv1a64(key.data(), key.size());
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

inline uint64_t exl3_pack_cache_dir_bytes(const std::string& dir) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::exists(dir, ec)) return 0;
    uint64_t total = 0;
    for (const auto& ent : std::filesystem::recursive_directory_iterator(dir, ec)) {
        if (ec) break;
        if (ent.is_regular_file(ec)) total += static_cast<uint64_t>(ent.file_size(ec));
    }
    return total;
}

inline void exl3_pack_cache_enforce_budget(const std::string& root, uint64_t cap_bytes) {
    if (root.empty() || cap_bytes == 0) return;
    std::error_code ec;
    if (!std::filesystem::is_directory(root, ec)) return;
    struct File {
        std::filesystem::path path;
        uint64_t bytes = 0;
        std::filesystem::file_time_type mtime{};
    };
    std::vector<File> files;
    uint64_t total = 0;
    for (const auto& ent : std::filesystem::recursive_directory_iterator(root, ec)) {
        if (ec) break;
        if (!ent.is_regular_file(ec)) continue;
        File f;
        f.path = ent.path();
        f.bytes = static_cast<uint64_t>(ent.file_size(ec));
        f.mtime = ent.last_write_time(ec);
        total += f.bytes;
        files.push_back(std::move(f));
    }
    if (total <= cap_bytes) return;
    std::sort(files.begin(), files.end(), [](const File& a, const File& b) { return a.mtime < b.mtime; });
    for (const File& f : files) {
        if (total <= cap_bytes) break;
        if (std::filesystem::remove(f.path, ec)) total -= f.bytes;
    }
}

struct Exl3PackCacheLoc {
    std::string dir;     // empty => persistence disabled
    bool persist = false;
    uint64_t purged_legacy_bytes = 0;
};

inline Exl3PackCacheLoc exl3_pack_cache_resolve(const std::string& model_dir) {
    Exl3PackCacheLoc loc;
    const std::string legacy = exl3_pack_cache_legacy_dir();
    loc.purged_legacy_bytes = exl3_pack_cache_purge_legacy_flat(legacy);

    const long long cap_gb = env_int("XE_NC_EXL3_PACK_CACHE_GB", 64, 0, 4096);
    if (cap_gb == 0) return loc;

    const std::string model_key = exl3_pack_cache_model_key(model_dir);
    auto try_root = [&](const std::string& root) -> bool {
        if (root.empty() || exl3_pack_cache_path_is_ram_backed(root)) return false;
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec) return false;
        if (exl3_pack_cache_path_is_ram_backed(root)) return false;
        loc.dir = (std::filesystem::path(root) / model_key).string();
        std::filesystem::create_directories(loc.dir, ec);
        if (ec) {
            loc.dir.clear();
            return false;
        }
        loc.persist = true;
        return true;
    };

    const std::string override_dir = env_string("XE_NC_EXL3_PACK_CACHE_DIR");
    if (!override_dir.empty()) {
        if (exl3_pack_cache_path_is_ram_backed(override_dir)) {
            throw std::runtime_error(
                "Fail-closed: XE_NC_EXL3_PACK_CACHE_DIR '" + override_dir +
                "' is on tmpfs/ramfs; the NemoChonk EXL3 pack cache must live on disk");
        }
        if (!try_root(override_dir)) {
            throw std::runtime_error("Fail-closed: cannot use XE_NC_EXL3_PACK_CACHE_DIR '" + override_dir + "'");
        }
    } else if (!try_root(legacy)) {
        const std::string beside_model =
            model_dir.empty() ? std::string() : (std::filesystem::path(model_dir) / ".xe-serve-exl3-packed").string();
        if (!try_root(beside_model)) {
            loc.dir.clear();
            loc.persist = false;
            return loc;
        }
    }

    const uint64_t cap_bytes = static_cast<uint64_t>(cap_gb) << 30;
    const std::filesystem::path root = std::filesystem::path(loc.dir).parent_path();
    exl3_pack_cache_enforce_budget(root.string(), cap_bytes);
    return loc;
}

inline std::string exl3_pack_cache_path(const std::string& dir, uint64_t key, int bits1, int bits2) {
    return dir + "/" + std::to_string(key) + "_" + std::to_string(bits1) + "_" + std::to_string(bits2) + ".bin";
}

inline bool exl3_pack_cache_load(const std::string& dir, uint64_t key, int bits1, int bits2, uint8_t* slot,
                                 size_t slot_bytes) {
    if (dir.empty() || slot == nullptr || slot_bytes == 0) return false;
    std::ifstream f(exl3_pack_cache_path(dir, key, bits1, bits2), std::ios::binary | std::ios::ate);
    if (!f) return false;
    if (f.tellg() != static_cast<std::streamoff>(slot_bytes)) return false;
    f.seekg(0);
    f.read(reinterpret_cast<char*>(slot), static_cast<std::streamsize>(slot_bytes));
    return f.gcount() == static_cast<std::streamsize>(slot_bytes);
}

inline void exl3_pack_cache_save(const std::string& dir, uint64_t key, int bits1, int bits2, const uint8_t* slot,
                                 size_t slot_bytes) {
    if (dir.empty() || slot == nullptr || slot_bytes == 0) return;
    const std::string path = exl3_pack_cache_path(dir, key, bits1, bits2);
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("NemoChonk EXL3: cannot write pack cache " + tmp);
        f.write(reinterpret_cast<const char*>(slot), static_cast<std::streamsize>(slot_bytes));
        if (!f) throw std::runtime_error("NemoChonk EXL3: pack cache write failed " + tmp);
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("NemoChonk EXL3: pack cache rename failed " + path);
    }
}

}  // namespace xe2
