// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host-snapshot NVMe store (XEB1 v1) for families whose Tier-2 cache keeps restorable KV
// (or slot state) in host RAM: Gemma-4, Llama/Qwen dense, Inkling-2.
//
// Same crash model as XEP3: 4096-aligned files, O_DIRECT with buffered fallback, dual CRC32C,
// atomic temp+rename, isolated locked subdirectory, shared GiB quota. Lineage/SSM caches keep
// KV in VRAM, so a host-only snapshot cannot restore a conversation after process restart.

#include "crc32c.hpp"
#include "nvme_parallel_io.hpp"
#include "xe_host_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xe2 {

inline constexpr uint32_t kXeb1Magic = 0x31424558u; // 'X','E','B','1'
inline constexpr uint16_t kXeb1Version = 1;
inline constexpr uint32_t kXeb1FamilyGemma4 = 1;
inline constexpr uint32_t kXeb1FamilyLlama = 2;
inline constexpr uint32_t kXeb1FamilyInkling2 = 3;
inline constexpr uint32_t kXeb1FamilyMuse = 4;

struct Xeb1FileHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t header_bytes;
    uint64_t payload_bytes;
    uint64_t disk_bytes;
    uint32_t family;
    uint32_t token_count;
    uint64_t identity_hash;
    uint64_t token_hash_64;
    uint64_t entry_key_hash;
    uint32_t payload_crc32c;
    uint32_t header_crc32c;
    uint64_t created_ns;
    uint8_t reserved[4024];
};
static_assert(sizeof(Xeb1FileHeader) == 4096);

struct NvmeHostBlobConfig {
    std::string dir;
    uint64_t max_bytes = 32ULL << 30;
    uint64_t identity_hash = 0;
    uint32_t family = 0;
    bool fsync_writes = false;
};

struct NvmeHostBlobStats {
    uint64_t spills = 0;
    uint64_t hits = 0;
    uint64_t bytes_written = 0;
    uint64_t bytes_read = 0;
    uint64_t evictions = 0;
    uint64_t skipped_dedup = 0;
    uint64_t cur_disk_bytes = 0;
    uint64_t entry_count = 0;
    uint64_t startup_scan_ns = 0;
    uint64_t pruned_ancestors = 0;
};

struct NvmeHostBlob {
    std::vector<int32_t> tokens;
    std::vector<uint8_t> payload;
    uint32_t family = 0;
    uint64_t identity_hash = 0;
};

inline uint64_t xeb1_hash_tokens(const int32_t* t, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint32_t>(t[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t xeb1_key_hash(uint32_t family, uint64_t identity, uint32_t ntok, uint64_t th) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(family);
    mix(identity);
    mix(ntok);
    mix(th);
    return h;
}

inline std::string xeb1_hex_key(uint64_t key_hash, uint32_t ntok) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx_%u", static_cast<unsigned long long>(key_hash), ntok);
    return buf;
}

inline uint32_t xeb1_header_crc(const Xeb1FileHeader& hdr) {
    Xeb1FileHeader copy = hdr;
    copy.header_crc32c = 0;
    return xe_crc32c(reinterpret_cast<const uint8_t*>(&copy), sizeof(copy));
}

class NvmeHostBlobStore {
public:
    explicit NvmeHostBlobStore(NvmeHostBlobConfig cfg) : cfg_(std::move(cfg)) {
        if (cfg_.dir.empty() || cfg_.family == 0 || cfg_.identity_hash == 0) {
            throw std::runtime_error("Fail-closed: host NVMe blob store needs dir, family, identity");
        }
        probe_and_lock();
        const auto t0 = std::chrono::steady_clock::now();
        startup_scan();
        stats_scan_ns_ = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
                .count());
    }

    ~NvmeHostBlobStore() {
        if (lock_fd_ >= 0) ::close(lock_fd_);
    }

    NvmeHostBlobStore(const NvmeHostBlobStore&) = delete;
    NvmeHostBlobStore& operator=(const NvmeHostBlobStore&) = delete;

    const NvmeHostBlobConfig& config() const { return cfg_; }

    NvmeHostBlobStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        NvmeHostBlobStats s;
        s.spills = spills_.load(std::memory_order_relaxed);
        s.hits = hits_.load(std::memory_order_relaxed);
        s.bytes_written = bytes_written_.load(std::memory_order_relaxed);
        s.bytes_read = bytes_read_.load(std::memory_order_relaxed);
        s.evictions = evictions_.load(std::memory_order_relaxed);
        s.skipped_dedup = skipped_dedup_.load(std::memory_order_relaxed);
        s.cur_disk_bytes = cur_disk_bytes_;
        s.entry_count = index_.size();
        s.startup_scan_ns = stats_scan_ns_;
        s.pruned_ancestors = pruned_ancestors_.load(std::memory_order_relaxed);
        return s;
    }

    std::string make_key(const std::vector<int32_t>& tokens) const {
        const uint64_t th = xeb1_hash_tokens(tokens.data(), tokens.size());
        const uint64_t kh = xeb1_key_hash(cfg_.family, cfg_.identity_hash,
                                          static_cast<uint32_t>(tokens.size()), th);
        return xeb1_hex_key(kh, static_cast<uint32_t>(tokens.size()));
    }

    bool has_persisted_key(const std::string& key) const {
        std::lock_guard<std::mutex> lk(mu_);
        return index_.find(key) != index_.end();
    }

    bool persist(const std::vector<int32_t>& tokens, const std::vector<uint8_t>& payload) {
        return persist_stream(tokens, payload.size(), [&](uint8_t* dst, size_t cap) {
            if (cap != payload.size()) return false;
            if (!payload.empty()) std::memcpy(dst, payload.data(), payload.size());
            return true;
        });
    }

    // Direct-write persist: checks dedup, max_bytes, and quota BEFORE invoking `write_payload`,
    // then serializes straight into one page-aligned I/O buffer (zero intermediate copy).
    bool persist_stream(const std::vector<int32_t>& tokens, uint64_t raw_payload_bytes,
                        const std::function<bool(uint8_t* dst, size_t cap)>& write_payload) {
        if (tokens.empty() || !write_payload) return false;
        const std::string key = make_key(tokens);
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = index_.find(key);
            if (it != index_.end()) {
                it->second.lru_tick = ++lru_tick_;
                skipped_dedup_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        return write_blob_stream(key, tokens, raw_payload_bytes, write_payload);
    }

    std::shared_ptr<NvmeHostBlob> load_key(const std::string& key) {
        IndexEntry ie;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = index_.find(key);
            if (it == index_.end()) return nullptr;
            ie = it->second;
            it->second.lru_tick = ++lru_tick_;
        }
        auto blob = read_blob(ie.path);
        if (blob) {
            hits_.fetch_add(1, std::memory_order_relaxed);
            bytes_read_.fetch_add(ie.disk_bytes, std::memory_order_relaxed);
        }
        return blob;
    }

    // Longest stored strict prefix of `prompt`.
    std::shared_ptr<NvmeHostBlob> find_best(const std::vector<int32_t>& prompt) {
        if (prompt.size() < 2) return nullptr;
        std::vector<IndexEntry> cands;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& [_, ie] : index_) {
                if (ie.token_count == 0 || ie.token_count >= prompt.size()) continue;
                cands.push_back(ie);
            }
        }
        std::sort(cands.begin(), cands.end(),
                  [](const IndexEntry& a, const IndexEntry& b) { return a.token_count > b.token_count; });
        for (const auto& ie : cands) {
            const uint64_t th = xeb1_hash_tokens(prompt.data(), ie.token_count);
            if (th != ie.token_hash_64) continue;
            auto blob = load_key(ie.key);
            if (!blob || blob->tokens.size() != ie.token_count) continue;
            if (std::memcmp(blob->tokens.data(), prompt.data(), ie.token_count * sizeof(int32_t)) != 0)
                continue;
            return blob;
        }
        return nullptr;
    }

    std::vector<std::shared_ptr<NvmeHostBlob>> load_all_parallel() {
        std::vector<IndexEntry> all;
        {
            std::lock_guard<std::mutex> lk(mu_);
            all.reserve(index_.size());
            for (const auto& [_, ie] : index_) all.push_back(ie);
        }
        std::vector<std::shared_ptr<NvmeHostBlob>> out(all.size());
        std::atomic<size_t> next{0};
        const int nthreads = std::min(nvme_io::kMaxIoThreads, std::max(1, static_cast<int>(all.size())));
        std::vector<std::thread> workers;
        for (int t = 0; t < nthreads; ++t) {
            workers.emplace_back([&] {
                while (true) {
                    const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= all.size()) break;
                    out[i] = read_blob(all[i].path);
                    if (out[i]) {
                        hits_.fetch_add(1, std::memory_order_relaxed);
                        bytes_read_.fetch_add(all[i].disk_bytes, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        out.erase(std::remove(out.begin(), out.end(), nullptr), out.end());
        return out;
    }

    uint64_t startup_tmp_cleaned() const { return tmp_cleaned_.load(std::memory_order_relaxed); }

private:
    struct IndexEntry {
        std::string key;
        std::string path;
        uint64_t disk_bytes = 0;
        uint64_t token_hash_64 = 0;
        uint32_t token_count = 0;
        uint64_t lru_tick = 0;
    };

    NvmeHostBlobConfig cfg_;
    int lock_fd_ = -1;
    mutable std::mutex mu_;
    std::unordered_map<std::string, IndexEntry> index_;
    uint64_t cur_disk_bytes_ = 0;
    uint64_t lru_tick_ = 0;
    uint64_t stats_scan_ns_ = 0;
    std::atomic<uint64_t> spills_{0};
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> bytes_written_{0};
    std::atomic<uint64_t> bytes_read_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<uint64_t> pruned_ancestors_{0};
    std::atomic<uint64_t> skipped_dedup_{0};
    std::atomic<uint64_t> tmp_cleaned_{0};
    std::atomic<uint64_t> tmp_seq_{0};

    void probe_and_lock() {
        namespace fs = std::filesystem;
        std::error_code ec;
        xe_require_disk_dir(cfg_.dir, "NVMe host blob directory");
        fs::create_directories(cfg_.dir, ec);
        cfg_.dir += "/xe-serve-xeb1-v1";
        if (::mkdir(cfg_.dir.c_str(), 0700) != 0 && errno != EEXIST) {
            throw std::runtime_error("Cannot create XEB1 directory: " + cfg_.dir);
        }
        lock_fd_ = ::open(cfg_.dir.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW);
        if (lock_fd_ < 0 || ::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
            throw std::runtime_error("Cannot lock XEB1 directory '" + cfg_.dir + "'");
        }
        constexpr const char* marker = ".xe-serve-owned";
        struct stat st{};
        if (::fstatat(lock_fd_, marker, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            if (errno != ENOENT || !fs::is_empty(cfg_.dir)) {
                throw std::runtime_error("Refusing unmarked XEB1 directory: " + cfg_.dir);
            }
            const int fd = ::openat(lock_fd_, marker, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (fd < 0) throw std::runtime_error("Cannot mark XEB1 directory");
            ::close(fd);
        }
    }

    static bool is_tmp_name(const std::string& name) {
        return name.rfind(".tmp.", 0) == 0;
    }
    static bool is_blob_name(const std::string& name) {
        return name.size() > 5 && name.compare(name.size() - 5, 5, ".xeb1") == 0;
    }

    void evict_locked(uint64_t bytes_needed, uint32_t incoming_tokens) {
        if (bytes_needed > cfg_.max_bytes) return;
        if (incoming_tokens > 0 && cur_disk_bytes_ > cfg_.max_bytes - bytes_needed) {
            uint64_t evictable = 0;
            for (const auto& [_, ie] : index_) {
                if (ie.token_count <= incoming_tokens) evictable += ie.disk_bytes;
            }
            const uint64_t pinned = (cur_disk_bytes_ >= evictable) ? (cur_disk_bytes_ - evictable) : 0;
            if (pinned > cfg_.max_bytes - bytes_needed) return;
        }
        while (cur_disk_bytes_ > cfg_.max_bytes - bytes_needed) {
            std::vector<nvme_io::QuotaCandidate> cands;
            std::vector<std::string> keys;
            cands.reserve(index_.size());
            keys.reserve(index_.size());
            size_t i = 0;
            for (const auto& [k, ie] : index_) {
                cands.push_back({i, ie.token_count, ie.lru_tick, ie.disk_bytes});
                keys.push_back(k);
                ++i;
            }
            const int victim = nvme_io::pick_quota_victim(cands, incoming_tokens);
            if (victim < 0) break;
            auto it = index_.find(keys[static_cast<size_t>(victim)]);
            if (it == index_.end()) break;
            if (::unlink(it->second.path.c_str()) != 0 && errno != ENOENT) break;
            cur_disk_bytes_ = (cur_disk_bytes_ >= it->second.disk_bytes)
                                  ? cur_disk_bytes_ - it->second.disk_bytes
                                  : 0;
            index_.erase(it);
            evictions_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void startup_scan() {
        namespace fs = std::filesystem;
        std::vector<std::pair<int64_t, IndexEntry>> discovered;
        for (const auto& dir_ent : fs::directory_iterator(cfg_.dir)) {
            const std::string name = dir_ent.path().filename().string();
            const std::string full = dir_ent.path().string();
            if (!fs::is_regular_file(dir_ent.symlink_status())) continue;
            if (is_tmp_name(name)) {
                if (::unlink(full.c_str()) == 0) tmp_cleaned_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (!is_blob_name(name)) continue;
            Xeb1FileHeader hdr{};
            if (!read_header(full, hdr)) continue;
            if (name != xeb1_hex_key(hdr.entry_key_hash, hdr.token_count) + ".xeb1") continue;
            if (hdr.family != cfg_.family || hdr.identity_hash != cfg_.identity_hash) continue;
            struct stat fst{};
            int64_t mtime_ns = 0;
            if (::stat(full.c_str(), &fst) == 0) {
#if defined(_WIN32)
                mtime_ns = static_cast<int64_t>(fst.st_mtime) * 1000000000LL;
#else
                mtime_ns = static_cast<int64_t>(fst.st_mtim.tv_sec) * 1000000000LL +
                           static_cast<int64_t>(fst.st_mtim.tv_nsec);
#endif
            }
            IndexEntry ie;
            ie.key = name.substr(0, name.size() - 5);
            ie.path = full;
            ie.disk_bytes = hdr.disk_bytes;
            ie.token_hash_64 = hdr.token_hash_64;
            ie.token_count = hdr.token_count;
            discovered.emplace_back(mtime_ns, std::move(ie));
        }
        std::sort(discovered.begin(), discovered.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& [_, ie] : discovered) {
            cur_disk_bytes_ += ie.disk_bytes;
            ie.lru_tick = ++lru_tick_;
            index_[ie.key] = std::move(ie);
        }
        evict_locked(0, 0);
        if (cur_disk_bytes_ > cfg_.max_bytes) {
            throw std::runtime_error("Cannot enforce XEB1 directory quota: " + cfg_.dir);
        }
    }

    bool read_header(const std::string& path, Xeb1FileHeader& hdr) const {
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) return false;
        if (!S_ISREG(st.st_mode)) return false;
        const uint64_t file_size = static_cast<uint64_t>(st.st_size);
        if (file_size < 4096 || (file_size % 4096) != 0) return false;
        bool used_direct = false;
        const int fd = nvme_io::open_read(path, used_direct);
        if (fd < 0) return false;
        nvme_io::AlignedBuf page(4096);
        int err = 0;
        const bool ok = nvme_io::pread_all(fd, page.ptr, 4096, 0, err);
        ::close(fd);
        if (!ok) return false;
        std::memcpy(&hdr, page.ptr, sizeof(hdr));
        if (hdr.magic != kXeb1Magic || hdr.version != kXeb1Version || hdr.header_bytes != 4096)
            return false;
        if (xeb1_header_crc(hdr) != hdr.header_crc32c) return false;
        if (hdr.disk_bytes != file_size || hdr.disk_bytes != nvme_io::align_up(4096 + hdr.payload_bytes))
            return false;
        return true;
    }

    bool write_blob_stream(const std::string& key, const std::vector<int32_t>& tokens,
                           uint64_t raw_payload_bytes,
                           const std::function<bool(uint8_t* dst, size_t cap)>& write_payload) {
        const uint64_t tokens_bytes = tokens.size() * sizeof(int32_t);
        const uint64_t payload_bytes = 8 + tokens_bytes + raw_payload_bytes;
        const uint64_t disk_bytes = nvme_io::align_up(4096 + payload_bytes);
        if (disk_bytes > cfg_.max_bytes) return false;

        const uint64_t tok_hash = xeb1_hash_tokens(tokens.data(), tokens.size());
        const uint64_t key_hash = xeb1_key_hash(cfg_.family, cfg_.identity_hash,
                                                static_cast<uint32_t>(tokens.size()), tok_hash);

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (index_.find(key) != index_.end()) {
                skipped_dedup_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            evict_locked(disk_bytes, static_cast<uint32_t>(tokens.size()));
            if (cur_disk_bytes_ > cfg_.max_bytes - disk_bytes) return false;
            cur_disk_bytes_ += disk_bytes; // reserve so concurrent persists cannot overshoot the quota
        }

        const uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
        const std::string tmp_path = cfg_.dir + "/.tmp." + key + "." + std::to_string(::getpid()) +
                                     "." + std::to_string(seq);
        const std::string final_path = cfg_.dir + "/" + key + ".xeb1";

        struct WriteGuard {
            NvmeHostBlobStore* self;
            uint64_t reserved;
            const std::string* tmp;
            int fd = -1;
            bool created = false;
            bool committed = false;
            ~WriteGuard() {
                if (fd >= 0) ::close(fd);
                if (!committed) {
                    if (created && tmp) ::unlink(tmp->c_str());
                    std::lock_guard<std::mutex> lk(self->mu_);
                    self->cur_disk_bytes_ = (self->cur_disk_bytes_ >= reserved)
                                                ? self->cur_disk_bytes_ - reserved
                                                : 0;
                }
            }
        } guard{this, disk_bytes, &tmp_path};

        bool used_direct = false;
        guard.fd = nvme_io::open_write_excl(tmp_path, used_direct);
        if (guard.fd < 0) return false;
        guard.created = true;

        // Assemble the aligned payload directly into one page-aligned buffer; CRC walks those bytes once.
        const uint64_t disk_payload = disk_bytes - 4096;
        nvme_io::AlignedBuf body(static_cast<size_t>(disk_payload));
        uint8_t* dst = body.ptr;
        const uint64_t tok_n = tokens_bytes;
        std::memcpy(dst, &tok_n, 8);
        dst += 8;
        if (tokens_bytes) std::memcpy(dst, tokens.data(), static_cast<size_t>(tokens_bytes));
        dst += tokens_bytes;
        if (!write_payload(dst, static_cast<size_t>(raw_payload_bytes))) return false;
        if (disk_payload > payload_bytes) {
            std::memset(body.ptr + payload_bytes, 0, static_cast<size_t>(disk_payload - payload_bytes));
        }
        uint32_t payload_crc = 0;
        for (uint64_t off = 0; off < payload_bytes;) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(nvme_io::kChunk, payload_bytes - off));
            payload_crc = xe_crc32c(body.ptr + off, n, payload_crc);
            off += n;
        }

        Xeb1FileHeader hdr{};
        std::memset(&hdr, 0, sizeof(hdr));
        hdr.magic = kXeb1Magic;
        hdr.version = kXeb1Version;
        hdr.header_bytes = 4096;
        hdr.payload_bytes = payload_bytes;
        hdr.disk_bytes = disk_bytes;
        hdr.family = cfg_.family;
        hdr.token_count = static_cast<uint32_t>(tokens.size());
        hdr.identity_hash = cfg_.identity_hash;
        hdr.token_hash_64 = tok_hash;
        hdr.entry_key_hash = key_hash;
        hdr.payload_crc32c = payload_crc;
        hdr.created_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count());
        hdr.header_crc32c = xeb1_header_crc(hdr);

        nvme_io::AlignedBuf hdr_page(4096);
        std::memcpy(hdr_page.ptr, &hdr, sizeof(hdr));
        int werr = 0;
        bool ok = nvme_io::write_all(guard.fd, hdr_page.ptr, 4096, werr) &&
                  nvme_io::parallel_pwrite_fd(guard.fd, body.ptr, disk_payload, 4096, werr);
        if (ok && cfg_.fsync_writes) ok = ::fsync(guard.fd) == 0;
        if (ok && !used_direct) (void)::posix_fadvise(guard.fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(guard.fd);
        guard.fd = -1;
        if (!ok) return false;
        if (::renameat2(AT_FDCWD, tmp_path.c_str(), AT_FDCWD, final_path.c_str(), RENAME_NOREPLACE) != 0) {
            return false;
        }
        guard.committed = true;

        {
            std::lock_guard<std::mutex> lk(mu_);
            IndexEntry ie;
            ie.key = key;
            ie.path = final_path;
            ie.disk_bytes = disk_bytes;
            ie.token_hash_64 = tok_hash;
            ie.token_count = static_cast<uint32_t>(tokens.size());
            ie.lru_tick = ++lru_tick_;
            index_[key] = std::move(ie);
            spills_.fetch_add(1, std::memory_order_relaxed);
            bytes_written_.fetch_add(disk_bytes, std::memory_order_relaxed);
            evict_locked(0, 0);
        }
        prune_superseded_ancestors(key, tokens);
        return true;
    }

    static bool verify_blob_tokens_prefix(const std::string& path,
                                          const std::vector<int32_t>& tokens,
                                          uint32_t prefix_len) {
        if (prefix_len == 0 || prefix_len >= tokens.size()) return false;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        const size_t tok_bytes = static_cast<size_t>(prefix_len) * sizeof(int32_t);
        std::vector<uint8_t> buf(8 + tok_bytes);
        int err = 0;
        const bool ok = nvme_io::pread_all(fd, buf.data(), buf.size(), 4096, err);
        ::close(fd);
        if (!ok) return false;
        uint64_t stored_n = 0;
        std::memcpy(&stored_n, buf.data(), 8);
        if (stored_n != tok_bytes) return false;
        return std::memcmp(buf.data() + 8, tokens.data(), tok_bytes) == 0;
    }

    // Unlink older on-disk strict-prefix turns superseded by `tokens` (geometric >= len/2 rule).
    // Short shared prefixes (< len/2) and divergent branches are untouched.
    void prune_superseded_ancestors(const std::string& new_key, const std::vector<int32_t>& tokens) {
        const size_t new_len = tokens.size();
        if (new_len < 2) return;
        std::vector<IndexEntry> cands;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& [k, ie] : index_) {
                if (k == new_key) continue;
                if (ie.token_count == 0 || ie.token_count >= new_len) continue;
                if (static_cast<size_t>(ie.token_count) * 2 < new_len) continue;
                cands.push_back(ie);
            }
        }
        if (cands.empty()) return;
        std::sort(cands.begin(), cands.end(),
                  [](const IndexEntry& a, const IndexEntry& b) { return a.token_count < b.token_count; });
        std::vector<IndexEntry> hash_hits;
        uint64_t h = 1469598103934665603ull;
        size_t pos = 0;
        for (const auto& ie : cands) {
            while (pos < ie.token_count) {
                h ^= static_cast<uint32_t>(tokens[pos]);
                h *= 1099511628211ull;
                ++pos;
            }
            if (h == ie.token_hash_64) hash_hits.push_back(ie);
        }
        for (const auto& ie : hash_hits) {
            if (!verify_blob_tokens_prefix(ie.path, tokens, ie.token_count)) continue;
            std::lock_guard<std::mutex> lk(mu_);
            auto it = index_.find(ie.key);
            if (it == index_.end()) continue;
            if (::unlink(it->second.path.c_str()) != 0 && errno != ENOENT) continue;
            cur_disk_bytes_ = (cur_disk_bytes_ >= it->second.disk_bytes)
                                  ? cur_disk_bytes_ - it->second.disk_bytes
                                  : 0;
            index_.erase(it);
            pruned_ancestors_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    std::shared_ptr<NvmeHostBlob> read_blob(const std::string& path) const {
        Xeb1FileHeader hdr{};
        if (!read_header(path, hdr)) return nullptr;
        const uint64_t disk_payload = hdr.disk_bytes - 4096;
        nvme_io::AlignedBuf body(static_cast<size_t>(disk_payload));
        int err = 0;
        if (!nvme_io::parallel_pread_file(path, 4096, disk_payload, body.ptr, true, err)) return nullptr;
        if (xe_crc32c(body.ptr, static_cast<size_t>(hdr.payload_bytes), 0) != hdr.payload_crc32c)
            return nullptr;
        if (hdr.payload_bytes < 8) return nullptr;
        uint64_t tok_n = 0;
        std::memcpy(&tok_n, body.ptr, 8);
        if (tok_n != static_cast<uint64_t>(hdr.token_count) * sizeof(int32_t)) return nullptr;
        if (8 + tok_n > hdr.payload_bytes) return nullptr;
        auto blob = std::make_shared<NvmeHostBlob>();
        blob->family = hdr.family;
        blob->identity_hash = hdr.identity_hash;
        blob->tokens.resize(hdr.token_count);
        if (tok_n) std::memcpy(blob->tokens.data(), body.ptr + 8, static_cast<size_t>(tok_n));
        const size_t pay_off = static_cast<size_t>(8 + tok_n);
        blob->payload.assign(body.ptr + pay_off, body.ptr + hdr.payload_bytes);
        if (xeb1_hash_tokens(blob->tokens.data(), blob->tokens.size()) != hdr.token_hash_64) return nullptr;
        return blob;
    }
};

} // namespace xe2
