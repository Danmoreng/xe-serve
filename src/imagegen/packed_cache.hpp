// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include "sha256.hpp"
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <thread>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef XE_IMAGEGEN_OPENSSL
#include <openssl/evp.h>
#endif

namespace xe2::imagegen {

// Optional local cache of model weights. Only use after full checkpoint
// validation. One private file per matrix, one live mapping per loader.
// The payload is exactly id46_qkv_pack's [N/16,K/4,16,4] byte permutation.
// Two trailing SHA-256 digests bind it to its identity and cover every byte.
class PackedCache {
    struct Fd {
        int fd;
        explicit Fd(int file = -1) : fd(file) {}
        Fd(const Fd&) = delete;
        Fd& operator=(const Fd&) = delete;
        ~Fd() { if (fd >= 0) ::close(fd); }
    } dir_;

    std::string checkpoint_;
    uint8_t* data_ = nullptr;
    size_t mapped_ = 0, hits_ = 0, misses_ = 0, bytes_ = 0;
    static constexpr size_t footer = 2 * sizeof(Sha256Digest);

    static void require(bool ok, const char* message) {
        if (!ok) throw std::runtime_error(std::string("packed cache: ") + message);
    }
    void reset() noexcept {
        if (mapped_) ::munmap(data_, mapped_);
        mapped_ = 0;
    }
    void map(int fd, size_t size, bool writing) {
        reset();
        auto* p = ::mmap(nullptr, size, writing ? PROT_READ | PROT_WRITE : PROT_READ,
                         writing ? MAP_SHARED : MAP_PRIVATE, fd, 0);
        require(p != MAP_FAILED, "mmap failed");
        data_ = static_cast<uint8_t*>(p);
        mapped_ = size;
    }
    static void check_file(int fd, size_t size) {
        struct stat st{};
        require(fd >= 0 && !::fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == ::geteuid() &&
                st.st_nlink == 1 && (st.st_mode & 0777) == 0400 && st.st_size == static_cast<off_t>(size),
                "expected a private, read-only regular entry of the exact matrix size");
    }

    // v1 integrity tree: split complete 16-row panels evenly into up to
    // eight ordered stripes. Hash key || SHA256(stripe 0) || ... in order.
    // On misses each worker also packs its stripe directly into the mmap.
    Sha256Digest digest(const Sha256Digest& key, size_t n, size_t k, const uint8_t* input) {
        constexpr size_t max_stripes = 8;
        const size_t panels = n / 16, stripes = std::min(panels, max_stripes);
        std::array<Sha256Digest, max_stripes> hashes;
        std::array<bool, max_stripes> ok{};
        auto stripe = [&](size_t i) {
            const size_t first = (panels*i/stripes)*16;
            const size_t end = (panels*(i+1)/stripes)*16;
            if (input) {
                for (size_t row = first; row < end; row += 16)
                    for (size_t c = 0; c < k; c += 4)
                        for (size_t r = 0; r < 16; ++r)
                            std::memcpy(data_ + row*k + c*16 + r*4, input + (row+r)*k + c, 4);
            }
            const auto part = std::span<const uint8_t>(data_ + first*k, (end-first)*k);
#ifdef XE_IMAGEGEN_OPENSSL
            ok[i] = EVP_Digest(part.data(), part.size(), hashes[i].data(), nullptr, EVP_sha256(), nullptr) == 1;
#else
            hashes[i] = sha256_bytes(part);
            ok[i] = true;
#endif
        };
        {
            std::array<std::jthread, max_stripes-1> workers;
            for (size_t i = 1; i < stripes; ++i) workers[i-1] = std::jthread(stripe, i);
            stripe(0);
        }
        Sha256 root;
        root.update(key);
        for (size_t i = 0; i < stripes; ++i) {
            require(ok[i], "SHA-256 failure");
            root.update(hashes[i]);
        }
        return root.finish();
    }

    // Publish only the complete, flushed file. A concurrent winner is
    // checked like any other hit. Never repair or overwrite corrupt data.
    bool create(const std::string& file, const Sha256Digest& key, size_t n, size_t k,
                std::span<const uint8_t> source) {
        static std::atomic<uint64_t> seq{};
        const auto tmp = file + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq++);
        Fd out(::openat(dir_.fd, tmp.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600));
        require(out.fd >= 0, "cannot create temporary entry");
        struct Cleanup {
            int dir;
            const char* name;
            ~Cleanup() { if (name) ::unlinkat(dir, name, 0); }
        } cleanup{dir_.fd, tmp.c_str()};
        const auto size = source.size() + footer;
        require(!::posix_fallocate(out.fd, 0, static_cast<off_t>(size)), "cannot reserve cache space");
        map(out.fd, size, true);
        const auto hash = digest(key, n, k, source.data());
        std::memcpy(data_ + source.size(), key.data(), key.size());
        std::memcpy(data_ + source.size() + key.size(), hash.data(), hash.size());
        require(!::mprotect(data_, size, PROT_READ) && !::fchmod(out.fd, 0400) && !::fsync(out.fd),
                "failed to seal cache entry");
        if (::renameat2(dir_.fd, tmp.c_str(), dir_.fd, file.c_str(), RENAME_NOREPLACE)) {
            if (errno == EEXIST) return false;
            throw std::runtime_error("packed cache: atomic publish failed");
        }
        cleanup.name = nullptr;
        require(!::fsync(dir_.fd), "cannot sync cache directory");
        return true;
    }

public:
    PackedCache(std::filesystem::path dir, std::string_view checkpoint_sha256) : checkpoint_(checkpoint_sha256) {
        require(checkpoint_.size() == 64 && checkpoint_.find_first_not_of("0123456789abcdef") == std::string::npos,
                "invalid checkpoint SHA-256");
        require(!dir.empty(), "missing directory");
        if (!dir.has_filename()) dir = dir.parent_path();
        require(!::mkdir(dir.c_str(), 0700) || errno == EEXIST, "cannot create directory");
        dir_.fd = ::open(dir.c_str(), O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        struct stat st{};
        require(dir_.fd >= 0 && !::fstat(dir_.fd, &st) && st.st_uid == ::geteuid() && (st.st_mode & 0777) == 0700,
                "expected an owner-only directory (0700)");
    }
    ~PackedCache() { reset(); }
    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }
    size_t bytes() const { return bytes_; }

    // The returned view expires on the next get() or destruction. Drain all
    // outstanding DMA before then, including during exception unwinding.
    std::span<const uint8_t> get(std::string_view name, size_t n, size_t k, std::span<const uint8_t> source) {
        require(!name.empty() && name.size() <= 256, "invalid tensor name");
        // The largest supported DiT projection is QKV (13,824 x 4,608).
        require(n && n%16 == 0 && k && k%256 == 0 && n <= (13824u * 4608u)/k &&
                source.data() && n*k == source.size(),
                "invalid H256 matrix shape");
        const auto id = "ideogram46-vnni16x4-v1:" + checkpoint_ + ":" + std::to_string(n) + "x" +
                        std::to_string(k) + ":" + std::string(name);
        const auto key = sha256_bytes({reinterpret_cast<const uint8_t*>(id.data()), id.size()});
        const auto file = sha256_hex(key) + ".vnni";
        constexpr int flags = O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK;
        Fd in(::openat(dir_.fd, file.c_str(), flags));
        if (in.fd < 0 && errno == ENOENT) {
            if (create(file, key, n, k, source)) {
                ++misses_;
                bytes_ += source.size();
                return {data_, source.size()};
            }
            in.fd = ::openat(dir_.fd, file.c_str(), flags);
        }
        check_file(in.fd, source.size() + footer);
        map(in.fd, source.size() + footer, false);
        require(!std::memcmp(data_ + source.size(), key.data(), key.size()), "matrix identity mismatch");
        const auto hash = digest(key, n, k, nullptr);
        require(!std::memcmp(data_ + source.size() + key.size(), hash.data(), hash.size()),
                "matrix checksum mismatch");
        ++hits_;
        bytes_ += source.size();
        return {data_, source.size()};
    }
};
} // namespace xe2::imagegen
