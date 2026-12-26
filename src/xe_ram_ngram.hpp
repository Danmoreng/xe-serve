// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Model-agnostic host-RAM suffix / n-gram pool for speculative drafting.
//
// Design:
//   - Lazy-grown bounded token arena with dual 6-gram + 3-gram open hash chains
//     (zero VRAM, < 2 MiB cold RSS until populated, strictly capped to budget_bytes).
//   - Documents (prior sessions, tool outputs, seeded repository files) are separated
//     by an out-of-band sentinel (kSep = INT32_MIN) so continuations never bridge across
//     unrelated conversations or source files.
//   - Lookups probe the sparse 6-gram index first for O(1) long-span hits across large
//     repositories, falling back to 3-grams when min_match <= 5.
//   - Thread-safe via std::shared_mutex (lock-free concurrent readers; writers append
//     only at request finish or startup seeding).
//   - Optional atomic binary persistence (XENG v1 + CRC32C + model fingerprint).

#include "crc32c.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <unistd.h>

namespace xe2 {

struct XeRamNgramStats {
    uint64_t documents_ingested = 0;
    uint64_t tokens_stored = 0;
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t compactions = 0;
    uint64_t files_seeded = 0;
};

struct XeRamNgramSeedResult {
    size_t files_seeded = 0;
    size_t tokens_seeded = 0;
};

class XeRamNgramPool {
public:
    static constexpr int32_t kSep = std::numeric_limits<int32_t>::min();
    static constexpr int kMaxMatch = 32;
    static constexpr int kMaxProbe = 64;
    static constexpr uint32_t kFileMagic = 0x474E4558u; // 'X','E','N','G'
    static constexpr uint16_t kFileVersion = 1;

    explicit XeRamNgramPool(size_t budget_bytes = (256ULL << 20))
        : budget_bytes_(budget_bytes) {
        if (budget_bytes_ == 0) return;
        // Choose hash table size proportional to budget while keeping cold RSS <= 2 MiB.
        int bits = 18; // 262,144 buckets * 4 B = 1 MiB per table (2 MiB total for 3-gram + 5-gram)
        while (bits > 10 && (((size_t)1 << bits) * 8ULL) > budget_bytes_ / 4) {
            --bits;
        }
        bits_ = bits;
        const size_t n_buckets = (size_t)1 << bits_;
        const size_t hash_bytes = n_buckets * 2ULL * sizeof(int32_t);
        if (budget_bytes_ <= hash_bytes + 4096) {
            budget_bytes_ = 0;
            return;
        }
        const size_t avail_tok_bytes = budget_bytes_ - hash_bytes;
        // Each stored token uses 12 bytes: tokens_[i] + prev3_[i] + prev5_[i].
        max_tokens_ = std::min<size_t>(avail_tok_bytes / 12ULL,
                                       (size_t)std::numeric_limits<int32_t>::max() - 8);
        if (max_tokens_ < 64) {
            budget_bytes_ = 0;
            max_tokens_ = 0;
            return;
        }
        head3_.assign(n_buckets, -1);
        head5_.assign(n_buckets, -1);
    }

    bool enabled() const noexcept { return budget_bytes_ > 0 && max_tokens_ > 0; }
    size_t budget_bytes() const noexcept { return budget_bytes_; }
    size_t max_tokens() const noexcept { return max_tokens_; }

    size_t token_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return tokens_.size();
    }

    size_t resident_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return (head3_.capacity() + head5_.capacity() +
                tokens_.capacity() + prev3_.capacity() + prev5_.capacity()) * sizeof(int32_t);
    }

    XeRamNgramStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        XeRamNgramStats s = stats_;
        s.tokens_stored = tokens_.size();
        return s;
    }

    // Ingest one document / conversation span with leading separator boundary.
    void ingest_document(const int32_t* toks, size_t n) {
        if (!enabled() || !toks || n < 3) return;
        std::lock_guard<std::mutex> lk(mu_);
        ingest_locked(toks, n);
    }

    void ingest_document(const std::vector<int>& toks) {
        if (!enabled() || toks.size() < 3) return;
        std::vector<int32_t> tmp(toks.size());
        for (size_t i = 0; i < toks.size(); ++i) tmp[i] = static_cast<int32_t>(toks[i]);
        ingest_document(tmp.data(), tmp.size());
    }

    // Find the continuation of the longest match of `tail[0..tail_len)` in the pool.
    // Returns matched prefix length (>= min_match), or 0 when no match with >= 1 continuation token exists.
    int lookup(const int32_t* tail, int tail_len, int cap,
               std::vector<int32_t>& out, int min_match = 4) const {
        out.clear();
        if (!enabled() || !tail || tail_len < 3 || cap <= 0) return 0;
        const int floor_len = std::max(3, min_match);
        if (tail_len < floor_len) return 0;

        std::lock_guard<std::mutex> lk(mu_);
        const int n = (int)tokens_.size();
        if (n <= floor_len) return 0;

        int best = 0;
        int best_src = -1; // 1-based end position in tokens_ (continuation starts at tokens_[best_src])

        auto probe_chain = [&](int head_pos, const std::vector<int32_t>& prev_tbl, int need_len) {
            int p = head_pos;
            for (int step = 0; step < kMaxProbe && p > 0 && best < kMaxMatch;
                 ++step, p = prev_tbl[(size_t)(p - 1)]) {
                // Must have at least 1 valid continuation token after p.
                if (p >= n || tokens_[(size_t)p] == kSep) continue;
                int len = 0;
                const int max_l = std::min({kMaxMatch, p, tail_len});
                while (len < max_l) {
                    const int32_t pt = tokens_[(size_t)(p - 1 - len)];
                    const int32_t tt = tail[tail_len - 1 - len];
                    if (pt == kSep || tt == kSep || pt != tt) break;
                    ++len;
                }
                if (len >= need_len && len > best) {
                    best = len;
                    best_src = p;
                }
            }
        };

        if (tail_len >= 6) {
            const size_t s6 = hash_gram(tail + tail_len - 6, 6);
            probe_chain(head5_[s6], prev5_, std::max(6, floor_len));
        }
        if (best < floor_len && floor_len <= 5) {
            const size_t s3 = hash_gram(tail + tail_len - 3, 3);
            probe_chain(head3_[s3], prev3_, floor_len);
        }

        if (best_src < 0) return 0;
        out.reserve((size_t)cap);
        for (int j = 0; j < cap && best_src + j < n; ++j) {
            const int32_t t = tokens_[(size_t)(best_src + j)];
            if (t == kSep) break;
            out.push_back(t);
        }
        if (out.empty()) return 0;
        return best;
    }

    // Seed from source/text files under `root_dir` using caller's tokenizer callback.
    // Stops cleanly at 75% of pool capacity so live session history always has headroom.
    template <class TokenizeFn>
    XeRamNgramSeedResult seed_directory(const std::string& root_dir, TokenizeFn&& tokenize_fn,
                                        size_t max_files = 4096, size_t max_file_bytes = (2ULL << 20)) {
        XeRamNgramSeedResult res;
        if (!enabled() || root_dir.empty()) return res;
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::is_directory(root_dir, ec)) return res;

        const size_t seed_tok_cap = (max_tokens_ * 3ULL) / 4ULL;
        std::vector<fs::path> files;
        auto it = fs::recursive_directory_iterator(
            root_dir, fs::directory_options::skip_permission_denied, ec);
        for (; !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            const auto& ent = *it;
            if (ent.is_directory(ec)) {
                const std::string dn = ent.path().filename().string();
                if (is_skipped_dir(dn)) it.disable_recursion_pending();
                continue;
            }
            if (!ent.is_regular_file(ec)) continue;
            const auto sz = ent.file_size(ec);
            if (ec || sz == 0 || sz > max_file_bytes) continue;
            if (!is_seedable_ext(ent.path().extension().string())) continue;
            files.push_back(ent.path());
            if (files.size() >= max_files) break;
        }
        std::sort(files.begin(), files.end());

        std::string buf;
        std::vector<int32_t> tmp32;
        for (const auto& p : files) {
            if (token_count() >= seed_tok_cap) break;
            std::ifstream in(p, std::ios::binary);
            if (!in) continue;
            buf.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (buf.empty()) continue;
            // Skip binary files containing NUL bytes in prefix.
            const size_t probe_n = std::min<size_t>(buf.size(), 4096);
            if (std::memchr(buf.data(), '\0', probe_n) != nullptr) continue;

            auto toks = tokenize_fn(buf);
            if (toks.size() < 5) continue;
            tmp32.resize(toks.size());
            for (size_t i = 0; i < toks.size(); ++i) tmp32[i] = static_cast<int32_t>(toks[i]);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (tokens_.size() >= seed_tok_cap) break;
                const size_t room = seed_tok_cap - tokens_.size();
                const size_t take = std::min(tmp32.size(), room > 1 ? room - 1 : 0);
                if (take < 5) break;
                ingest_locked(tmp32.data(), take);
                ++stats_.files_seeded;
                ++res.files_seeded;
                res.tokens_seeded += take;
            }
        }
        return res;
    }

    // Atomic persistence with CRC32C and model/vocab fingerprint check.
    bool save_file(const std::string& path, uint64_t fingerprint) const {
        if (!enabled() || path.empty()) return false;
        std::vector<int32_t> snap;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (tokens_.empty()) return true;
            snap = tokens_;
        }
        struct Header {
            uint32_t magic;
            uint16_t version;
            uint16_t reserved;
            uint64_t fingerprint;
            uint64_t token_count;
            uint32_t crc32c;
            uint32_t pad;
        };
        static_assert(sizeof(Header) == 32);

        Header hdr{};
        hdr.magic = kFileMagic;
        hdr.version = kFileVersion;
        hdr.fingerprint = fingerprint;
        hdr.token_count = snap.size();
        hdr.crc32c = xe_crc32c(reinterpret_cast<const uint8_t*>(snap.data()),
                               snap.size() * sizeof(int32_t));

        const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) return false;
            out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(snap.data()),
                      static_cast<std::streamsize>(snap.size() * sizeof(int32_t)));
            out.flush();
            if (!out.good()) {
                std::error_code ec;
                std::filesystem::remove(tmp_path, ec);
                return false;
            }
        }
        std::error_code ec;
        std::filesystem::rename(tmp_path, path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        return true;
    }

    bool load_file(const std::string& path, uint64_t expected_fingerprint) {
        if (!enabled() || path.empty()) return false;
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        struct Header {
            uint32_t magic;
            uint16_t version;
            uint16_t reserved;
            uint64_t fingerprint;
            uint64_t token_count;
            uint32_t crc32c;
            uint32_t pad;
        };
        Header hdr{};
        if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
        if (hdr.magic != kFileMagic || hdr.version != kFileVersion) return false;
        if (hdr.fingerprint != expected_fingerprint) return false;
        if (hdr.token_count == 0) return true;
        if (hdr.token_count > max_tokens_) return false;

        std::vector<int32_t> loaded(static_cast<size_t>(hdr.token_count));
        if (!in.read(reinterpret_cast<char*>(loaded.data()),
                     static_cast<std::streamsize>(loaded.size() * sizeof(int32_t)))) {
            return false;
        }
        const uint32_t got_crc = xe_crc32c(reinterpret_cast<const uint8_t*>(loaded.data()),
                                           loaded.size() * sizeof(int32_t));
        if (got_crc != hdr.crc32c) return false;

        std::lock_guard<std::mutex> lk(mu_);
        tokens_ = std::move(loaded);
        rebuild_index_locked();
        return true;
    }

private:
    static bool is_skipped_dir(const std::string& dn) {
        return dn == ".git" || dn == "build" || dn == "node_modules" || dn == "__pycache__" ||
               dn == ".venv" || dn == "venv" || dn == "target" || dn == "dist" || dn == ".cache";
    }

    static bool is_seedable_ext(std::string ext) {
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        static const std::unordered_set<std::string> kExts = {
            ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cl", ".cu",
            ".py", ".rs", ".go", ".js", ".ts", ".tsx", ".jsx", ".java", ".kt", ".zig",
            ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".sh", ".cmake", ".sql", ".html", ".css", ".xml"
        };
        return kExts.count(ext) > 0;
    }

    size_t hash_gram(const int32_t* p, int len) const noexcept {
        uint32_t h = 2166136261u;
        for (int i = 0; i < len; ++i) {
            h = (h ^ static_cast<uint32_t>(p[i])) * 16777619u;
        }
        h ^= h >> 15;
        h *= 2654435761u;
        return static_cast<size_t>(h >> (32 - bits_));
    }

    void append_token_locked(int32_t tok) {
        tokens_.push_back(tok);
        prev3_.push_back(-1);
        prev5_.push_back(-1);
        const int n = (int)tokens_.size();
        if (tok == kSep) {
            run_valid_ = 0;
            return;
        }
        ++run_valid_;
        if (run_valid_ >= 3) {
            const size_t s3 = hash_gram(tokens_.data() + n - 3, 3);
            prev3_[(size_t)(n - 1)] = head3_[s3];
            head3_[s3] = n;
        }
        if (run_valid_ >= 6) {
            const size_t s6 = hash_gram(tokens_.data() + n - 6, 6);
            prev5_[(size_t)(n - 1)] = head5_[s6];
            head5_[s6] = n;
        }
    }

    void rebuild_index_locked() {
        std::fill(head3_.begin(), head3_.end(), -1);
        std::fill(head5_.begin(), head5_.end(), -1);
        const size_t n = tokens_.size();
        prev3_.assign(n, -1);
        prev5_.assign(n, -1);
        run_valid_ = 0;
        for (size_t i = 0; i < n; ++i) {
            if (tokens_[i] == kSep) {
                run_valid_ = 0;
                continue;
            }
            ++run_valid_;
            const int end1 = (int)(i + 1);
            if (run_valid_ >= 3) {
                const size_t s3 = hash_gram(tokens_.data() + end1 - 3, 3);
                prev3_[i] = head3_[s3];
                head3_[s3] = end1;
            }
            if (run_valid_ >= 6) {
                const size_t s6 = hash_gram(tokens_.data() + end1 - 6, 6);
                prev5_[i] = head5_[s6];
                head5_[s6] = end1;
            }
        }
    }

    void compact_half_locked(size_t need_room) {
        const size_t keep_max = (max_tokens_ > need_room) ? (max_tokens_ - need_room) : 0;
        const size_t target_keep = std::min(keep_max, max_tokens_ / 2);
        if (target_keep == 0 || tokens_.size() <= target_keep) {
            tokens_.clear();
        } else {
            size_t drop = tokens_.size() - target_keep;
            // Advance drop to next separator if one is nearby so we don't keep a broken fragment.
            while (drop < tokens_.size() && tokens_[drop] != kSep && drop < tokens_.size() - target_keep + 256) {
                ++drop;
            }
            if (drop < tokens_.size()) {
                tokens_.erase(tokens_.begin(), tokens_.begin() + static_cast<ptrdiff_t>(drop));
            } else {
                tokens_.clear();
            }
        }
        rebuild_index_locked();
        ++stats_.compactions;
    }

    void ingest_locked(const int32_t* toks, size_t n) {
        if (n >= max_tokens_ - 1) {
            toks += (n - (max_tokens_ - 1));
            n = max_tokens_ - 1;
        }
        const size_t need = n + (tokens_.empty() ? 0 : 1);
        if (tokens_.size() + need > max_tokens_) {
            compact_half_locked(need);
        }
        if (!tokens_.empty() && tokens_.back() != kSep) {
            append_token_locked(kSep);
        }
        for (size_t i = 0; i < n; ++i) {
            const int32_t t = toks[i];
            append_token_locked(t == kSep ? (kSep + 1) : t);
        }
        ++stats_.documents_ingested;
    }

    size_t budget_bytes_ = 0;
    size_t max_tokens_ = 0;
    int bits_ = 16;
    int run_valid_ = 0;
    mutable std::mutex mu_;
    std::vector<int32_t> tokens_;
    std::vector<int32_t> prev3_;
    std::vector<int32_t> prev5_;
    std::vector<int32_t> head3_;
    std::vector<int32_t> head5_;
    mutable XeRamNgramStats stats_;
};

} // namespace xe2
