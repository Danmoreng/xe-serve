// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Persistent hot-expert profile (--moe-hot-profile <path>). Pure host code, CPU-tested.
//
// Counts how often the router picks each (layer, expert) pair and saves the counts, so the next start fills the
// VRAM expert cache hottest-first and pre-stages the next ranks into pinned host RAM, instead of starting cold.
//
// File format XEH1 v1, little-endian, exact size 36 + 4 * L * E bytes:
//   0  u32 magic  'X','E','H','1'
//   4  u32 version (1)
//   8  u64 model identity hash (model path + config + pipeline stage)
//  16  u32 num_layers L (this engine's layers)
//  20  u32 num_experts E
//  24  u64 routed pairs counted
//  32  u32 counts[L * E]           (key = layer * E + expert)
//  32 + 4LE  u32 CRC32C of bytes [0, 32 + 4LE)
// A missing file is a first run. Any other mismatch (magic, version, model, shape, size, checksum) fails closed.
// save_atomic writes <path>.tmp, fsyncs it, renames it over <path> and fsyncs the directory.

#include "crc32c.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xe2 {

static_assert(std::endian::native == std::endian::little, "XEH1 on-disk format assumes a little-endian host");

inline constexpr uint32_t kXeh1Magic = 0x31484558u;   // LE bytes 'X','E','H','1'
inline constexpr uint32_t kXeh1Version = 1u;
inline constexpr size_t kXeh1HeaderBytes = 32;

// Identity a profile is bound to: canonical checkpoint path, this engine's layer range (a --pp stage has its own file),
// expert count, top_k and the per-layer routed-expert byte signatures (bits, group size, shapes).
inline uint64_t moe_hot_profile_identity(const std::string& model_dir, int layer_begin, int layer_end, int experts, int top_k,
                                         const std::vector<std::string>& layer_sigs) {
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001B3ULL;
    };
    auto mix_u64 = [&](uint64_t v) { mix(&v, sizeof(v)); };
    auto mix_str = [&](const std::string& s) { mix_u64(s.size()); mix(s.data(), s.size()); };
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(model_dir, ec);
    mix_str(!ec && !canon.empty() ? canon.string() : model_dir);
    mix_u64((uint64_t)layer_begin);
    mix_u64((uint64_t)layer_end);
    mix_u64((uint64_t)experts);
    mix_u64((uint64_t)top_k);
    mix_u64(layer_sigs.size());
    for (const auto& s : layer_sigs) mix_str(s);
    return h;
}

class MoeHotProfile {
public:
    MoeHotProfile(uint64_t model_hash, int layers, int experts) : hash_(model_hash), L_(layers), E_(experts) {
        if (layers < 1 || experts < 1 || (int64_t)layers * experts > INT32_MAX) {
            throw std::invalid_argument("MoeHotProfile: bad shape " + std::to_string(layers) + " x " + std::to_string(experts));
        }
        counts_.assign((size_t)layers * experts, 0);
    }

    uint64_t model_hash() const { return hash_; }
    int layers() const { return L_; }
    int experts() const { return E_; }
    uint64_t pairs() const { return pairs_; }
    uint32_t count(int layer, int expert) const { return counts_.at((size_t)layer * E_ + expert); }
    size_t file_bytes() const { return kXeh1HeaderBytes + counts_.size() * 4 + 4; }

    // One router call of `layer`: P routed expert ids. Out-of-range ids fail closed, like the residency planner.
    void record(int layer, const int32_t* ids, int P) {
        if (layer < 0 || layer >= L_) throw std::invalid_argument("MoeHotProfile: layer " + std::to_string(layer) + " out of range");
        for (int p = 0; p < P; ++p) {
            if (ids[p] < 0 || ids[p] >= E_) {
                throw std::runtime_error("Fail-closed: router produced expert id " + std::to_string(ids[p]) + " outside [0, " + std::to_string(E_) + ")");
            }
        }
        uint32_t* row = counts_.data() + (size_t)layer * E_;
        for (int p = 0; p < P; ++p) {
            uint32_t& c = row[ids[p]];
            if (c == UINT32_MAX) halve();   // decay keeps the ranking and frees headroom
            ++c;
        }
        pairs_ += (uint64_t)P;
    }

    // Every key with a nonzero count, hottest first; ties by ascending key. Counts of different layers compare
    // fairly: every layer routes top_k experts per token.
    std::vector<int32_t> ranked_keys() const {
        std::vector<int32_t> keys;
        for (size_t k = 0; k < counts_.size(); ++k) if (counts_[k] > 0) keys.push_back((int32_t)k);
        std::stable_sort(keys.begin(), keys.end(), [&](int32_t a, int32_t b) { return counts_[(size_t)a] > counts_[(size_t)b]; });
        return keys;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out(file_bytes());
        uint8_t* p = out.data();
        const uint32_t L = (uint32_t)L_, E = (uint32_t)E_;
        std::memcpy(p + 0, &kXeh1Magic, 4);
        std::memcpy(p + 4, &kXeh1Version, 4);
        std::memcpy(p + 8, &hash_, 8);
        std::memcpy(p + 16, &L, 4);
        std::memcpy(p + 20, &E, 4);
        std::memcpy(p + 24, &pairs_, 8);
        std::memcpy(p + kXeh1HeaderBytes, counts_.data(), counts_.size() * 4);
        const size_t body = kXeh1HeaderBytes + counts_.size() * 4;
        const uint32_t crc = xe_crc32c(p, body);
        std::memcpy(p + body, &crc, 4);
        return out;
    }

    // Parses a file image for an engine of shape (layers, experts) and identity `model_hash`. Throws on any mismatch.
    static MoeHotProfile parse(std::span<const uint8_t> b, uint64_t model_hash, int layers, int experts, const std::string& what) {
        MoeHotProfile prof(model_hash, layers, experts);
        auto fail = [&](const std::string& why) {
            throw std::runtime_error("Fail-closed: hot-expert profile " + what + ": " + why +
                                     " (delete the file to start a new profile)");
        };
        if (b.size() < kXeh1HeaderBytes + 4) fail("truncated (" + std::to_string(b.size()) + " bytes)");
        uint32_t magic = 0, version = 0, L = 0, E = 0;
        uint64_t hash = 0, pairs = 0;
        std::memcpy(&magic, b.data() + 0, 4);
        std::memcpy(&version, b.data() + 4, 4);
        std::memcpy(&hash, b.data() + 8, 8);
        std::memcpy(&L, b.data() + 16, 4);
        std::memcpy(&E, b.data() + 20, 4);
        std::memcpy(&pairs, b.data() + 24, 8);
        if (magic != kXeh1Magic) fail("not an XEH1 file");
        if (version != kXeh1Version) fail("version " + std::to_string(version) + ", this build reads version 1");
        if (b.size() != prof.file_bytes()) fail("size " + std::to_string(b.size()) + " bytes, expected " + std::to_string(prof.file_bytes()));
        uint32_t crc = 0;
        std::memcpy(&crc, b.data() + b.size() - 4, 4);
        if (xe_crc32c(b.data(), b.size() - 4) != crc) fail("CRC32C mismatch (corrupt file)");
        if (hash != model_hash) fail("recorded for a different model or pipeline stage");
        if (L != (uint32_t)layers || E != (uint32_t)experts) {
            fail("shape " + std::to_string(L) + " layers x " + std::to_string(E) + " experts, engine has " +
                 std::to_string(layers) + " x " + std::to_string(experts));
        }
        std::memcpy(prof.counts_.data(), b.data() + kXeh1HeaderBytes, prof.counts_.size() * 4);
        prof.pairs_ = pairs;
        return prof;
    }

    // Missing file: nullopt (first run). Present but unreadable or invalid: throws.
    static std::optional<MoeHotProfile> load(const std::string& path, uint64_t model_hash, int layers, int experts) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (errno == ENOENT) return std::nullopt;
            throw std::runtime_error("Fail-closed: cannot open hot-expert profile " + path + ": " + std::strerror(errno));
        }
        std::vector<uint8_t> buf;
        try {
            uint8_t tmp[65536];
            for (;;) {
                const ssize_t n = ::read(fd, tmp, sizeof(tmp));
                if (n < 0 && errno == EINTR) continue;
                if (n < 0) throw std::runtime_error("Fail-closed: cannot read hot-expert profile " + path + ": " + std::strerror(errno));
                if (n == 0) break;
                buf.insert(buf.end(), tmp, tmp + n);
                if (buf.size() > ((size_t)1 << 30)) throw std::runtime_error("Fail-closed: hot-expert profile " + path + " is larger than 1 GiB");
            }
        } catch (...) {
            ::close(fd);
            throw;
        }
        ::close(fd);
        return parse(buf, model_hash, layers, experts, path);
    }

    void save_atomic(const std::string& path) const {
        const std::vector<uint8_t> img = serialize();
        const std::string tmp = path + ".tmp";
        auto fail = [&](const std::string& step) {
            throw std::runtime_error("hot-expert profile: " + step + " " + tmp + ": " + std::strerror(errno));
        };
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) fail("cannot create");
        size_t off = 0;
        while (off < img.size()) {
            const ssize_t n = ::write(fd, img.data() + off, img.size() - off);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { const int e = errno; ::close(fd); ::unlink(tmp.c_str()); errno = e; fail("cannot write"); }
            off += (size_t)n;
        }
        if (::fsync(fd) != 0) { const int e = errno; ::close(fd); ::unlink(tmp.c_str()); errno = e; fail("cannot fsync"); }
        if (::close(fd) != 0) { const int e = errno; ::unlink(tmp.c_str()); errno = e; fail("cannot close"); }
        if (::rename(tmp.c_str(), path.c_str()) != 0) { const int e = errno; ::unlink(tmp.c_str()); errno = e; fail("cannot rename"); }
        std::string dir = std::filesystem::path(path).parent_path().string();
        if (dir.empty()) dir = ".";
        const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dfd >= 0) { (void)::fsync(dfd); ::close(dfd); }   // best effort: the rename itself is already atomic
    }

private:
    void halve() { for (uint32_t& c : counts_) c >>= 1; }

    uint64_t hash_ = 0;
    int L_ = 0, E_ = 0;
    uint64_t pairs_ = 0;
    std::vector<uint32_t> counts_;
};

} // namespace xe2
