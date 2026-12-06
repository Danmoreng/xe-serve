#pragma once
// Host-resident & Low-RAM NVMe-backed Qwen4 Per-Layer N-gram Embedding (PLE) table & O(1) exact hasher.
// Supports:
//   Format 0: BF16               (256 B/row -> 38.15 GiB for 160,003,584 rows)
//   Format 1: INT8_ROW128        (130 B/row: 128 int8 + 1 bf16 scale -> 19.37 GiB)
//   Format 2: INT4_HAD128_ROW128 ( 66 B/row:  64 packed nibbles + 1 bf16 scale -> 9.83 GiB)
//   Format 3: LM4_GLOBAL_ROW128  ( 64 B/row:  64 packed nibbles, 16-entry FP32 Lloyd-Max codebook
//                                 in header reserved[0..7] -> 9.54 GiB, 20.12 dB SQNR, 0 weight folding!)
//
// Residency modes (--ngram-residency auto|ram|nvme|mmap, or XE_NGRAM_RESIDENCY):
//   - ram:  mmap + MADV_HUGEPAGE + prefault + mlock (requires MemAvailable >= table + 4 GiB)
//   - nvme: O_DIRECT aligned pread() + bounded sharded row cache (default 256 MiB -> runs on 8-16 GB RAM!)
//   - mmap: demand-paged mmap + MADV_RANDOM (NO prefault, NO mlock, NO MADV_HUGEPAGE) + high-QD gather
//   - auto: ram when MemAvailable >= table + 4 GiB (+ the routed-expert mirror when --moe-cache-slots is on), otherwise nvme (fallback mmap if O_DIRECT unavailable)

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace xe2 {

enum class Qwen4NgramFormat : uint32_t {
    BF16               = 0,
    INT8_ROW128        = 1,
    INT4_HAD128_ROW128 = 2,
    LM4_GLOBAL_ROW128  = 3,
};

enum class Qwen4NgramResidency : uint32_t {
    AUTO = 0,
    RAM  = 1,
    NVME = 2,
    MMAP = 3,
};

struct Qwen4NgramHeader {
    char     magic[8];          // "XE4NGR1\0"
    uint32_t version;           // 1
    uint32_t format;            // Qwen4NgramFormat
    uint64_t num_rows;          // 160,003,584
    uint32_t head_dim;          // 128
    uint32_t row_bytes;         // 256, 130, 66, or 64
    int64_t  eos_token_id;      // 248044
    int64_t  multipliers[3];    // layer_multipliers[0..2]
    uint64_t vocab_sizes[16];   // ngram_heads_vocab_sizes[0..15]
    uint64_t offsets[16];       // ngram_heads_offsets[0..15]
    uint64_t reserved[8];       // Format 3 (LM4): 16x FP32 centroids (64 bytes); else zero
};


class NgramWorkerPool {
public:
    explicit NgramWorkerPool(int n_threads = 8) {
        n_threads = std::max(1, n_threads);
        threads_.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            threads_.emplace_back([this, t]() { worker_loop(t); });
        }
    }
    ~NgramWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& th : threads_) if (th.joinable()) th.join();
    }
    int size() const { return (int)threads_.size(); }
    void parallel_for(int n_items, const std::function<void(int)>& fn) {
        if (n_items <= 1) {
            if (n_items == 1) fn(0);
            return;
        }
        std::unique_lock<std::mutex> lk(call_mu_);
        {
            std::lock_guard<std::mutex> wlk(mu_);
            fn_ = &fn;
            n_items_ = n_items;
            next_idx_.store(0, std::memory_order_relaxed);
            first_err_ = nullptr;
            active_ = std::min((int)threads_.size(), n_items);
            remaining_ = active_;
            ++gen_;
        }
        cv_work_.notify_all();
        std::unique_lock<std::mutex> wlk(mu_);
        cv_done_.wait(wlk, [this]() { return remaining_ == 0; });
        std::exception_ptr err = first_err_;
        fn_ = nullptr;
        wlk.unlock();
        if (err) std::rethrow_exception(err);
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [this, my_gen]() { return gen_ != my_gen; });
            if (stop_) return;
            my_gen = gen_;
            if (tid >= active_) continue;
            const auto* fn = fn_;
            const int n = n_items_;
            lk.unlock();

            std::exception_ptr local_err = nullptr;
            for (;;) {
                int i = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                try {
                    (*fn)(i);
                } catch (...) {
                    if (!local_err) local_err = std::current_exception();
                }
            }

            lk.lock();
            if (local_err && !first_err_) first_err_ = local_err;
            if (--remaining_ == 0) cv_done_.notify_one();
        }
    }

    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> threads_;
    const std::function<void(int)>* fn_ = nullptr;
    int n_items_ = 0;
    std::atomic<int> next_idx_{0};
    int active_ = 0;
    int remaining_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::exception_ptr first_err_ = nullptr;
};

class Qwen4NgramTable {
public:
    static constexpr size_t kDataOffset = 4096;
    static constexpr size_t kNumCacheShards = 64;

    Qwen4NgramFormat format = Qwen4NgramFormat::BF16;
    Qwen4NgramResidency active_residency = Qwen4NgramResidency::RAM;
    uint64_t num_rows = 0;
    uint32_t head_dim = 128;
    uint32_t row_bytes = 256;
    int64_t  eos_token_id = 248044;
    int64_t  multipliers[3]{};
    uint64_t vocab_sizes[16]{};
    uint64_t offsets[16]{};
    uint16_t lm4_lut_bf16[16]{};

    ~Qwen4NgramTable() { close(); }

    void close() {
        if (mapped_ && mapped_ != MAP_FAILED) {
            if (mlocked_ && mlocked_bytes_ > 0) munlock(mapped_, mlocked_bytes_);
            mlocked_bytes_ = 0;
            munmap(mapped_, mapped_size_);
        }
        mapped_ = nullptr;
        data_ = nullptr;
        mapped_size_ = 0;
        mlocked_ = false;
        cache_keys_.clear();
        cache_keys_.shrink_to_fit();
        cache_vals_.clear();
        cache_vals_.shrink_to_fit();
        cache_slots_ = 0;
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    }

    static size_t read_mem_available_bytes() {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t val_kb = 0;
        std::string unit;
        while (f >> key >> val_kb >> unit) {
            if (key == "MemAvailable:") return val_kb * 1024ULL;
        }
        return 0;
    }

    static Qwen4NgramResidency parse_residency(const std::string& s) {
        if (s.empty() || s == "auto") return Qwen4NgramResidency::AUTO;
        if (s == "ram")  return Qwen4NgramResidency::RAM;
        if (s == "nvme") return Qwen4NgramResidency::NVME;
        if (s == "mmap") return Qwen4NgramResidency::MMAP;
        throw std::runtime_error("Qwen4NgramTable: unknown --ngram-residency '" + s +
                                 "' (expected auto|ram|nvme|mmap)");
    }

    static inline uint16_t f32_to_bf16_rn(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        uint32_t lsb = (u >> 16) & 1u;
        return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
    }

    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = ((uint32_t)b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    // Lightweight header-only format probe for non-zero TP ranks (avoids mapping the 10-20 GiB table).
    static Qwen4NgramFormat peek_format(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Qwen4NgramTable: failed to open " + path);
        Qwen4NgramHeader hdr{};
        ssize_t n = ::pread(fd, &hdr, sizeof(hdr), 0);
        ::close(fd);
        if (n != (ssize_t)sizeof(hdr)) {
            throw std::runtime_error("Qwen4NgramTable: failed to read header: " + path);
        }
        if (std::memcmp(hdr.magic, "XE4NGR1\0", 8) != 0 || hdr.version != 1) {
            throw std::runtime_error("Qwen4NgramTable: invalid magic/version in " + path);
        }
        if (hdr.format > 3 || hdr.head_dim != 128) {
            throw std::runtime_error("Qwen4NgramTable: unsupported format or head_dim in " + path);
        }
        static constexpr uint32_t kExpectedRowBytes[4] = {256u, 130u, 66u, 64u};
        if (hdr.row_bytes != kExpectedRowBytes[hdr.format]) {
            throw std::runtime_error("Fail-closed: Qwen4NgramTable row_bytes mismatch in " + path);
        }
        return static_cast<Qwen4NgramFormat>(hdr.format);
    }

    // ram_reserve_bytes: host RAM another consumer needs (the MoE expert mirror). `auto` keeps the table in RAM only when
    // MemAvailable covers table + 4 GiB + that reserve; an explicit --ngram-residency ram ignores it.
    void load(const std::string& path, bool require_mlock = true,
              const std::string& residency_opt = "", size_t cache_mb = 256, size_t ram_reserve_bytes = 0) {
        close();
        std::string rmode = residency_opt;
        if (rmode.empty()) {
            if (const char* env_r = std::getenv("XE_NGRAM_RESIDENCY")) rmode = env_r;
        }
        if (const char* env_c = std::getenv("XE_NGRAM_CACHE_MB")) {
            long v = std::strtol(env_c, nullptr, 10);
            if (v >= 16 && v <= 16384) cache_mb = (size_t)v;
        }
        Qwen4NgramResidency req_mode = parse_residency(rmode);

        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Qwen4NgramTable: failed to open " + path);
        }
        struct stat st{};
        if (fstat(fd_, &st) != 0 || (size_t)st.st_size < kDataOffset) {
            close();
            throw std::runtime_error("Qwen4NgramTable: file too small: " + path);
        }
        Qwen4NgramHeader hdr{};
        if (::pread(fd_, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
            close();
            throw std::runtime_error("Qwen4NgramTable: failed to read header: " + path);
        }
        if (std::memcmp(hdr.magic, "XE4NGR1\0", 8) != 0 || hdr.version != 1) {
            close();
            throw std::runtime_error("Qwen4NgramTable: invalid magic/version in " + path);
        }
        if (hdr.format > 3 || hdr.head_dim != 128) {
            close();
            throw std::runtime_error("Qwen4NgramTable: unsupported format or head_dim in " + path);
        }
        static constexpr uint32_t kExpectedRowBytes[4] = {256u, 130u, 66u, 64u};
        if (hdr.row_bytes != kExpectedRowBytes[hdr.format]) {
            close();
            throw std::runtime_error("Fail-closed: Qwen4NgramTable row_bytes mismatch (format=" +
                                     std::to_string(hdr.format) + ", got=" + std::to_string(hdr.row_bytes) +
                                     ", expected=" + std::to_string(kExpectedRowBytes[hdr.format]) + ")");
        }
        format = static_cast<Qwen4NgramFormat>(hdr.format);
        num_rows = hdr.num_rows;
        head_dim = hdr.head_dim;
        row_bytes = hdr.row_bytes;
        eos_token_id = hdr.eos_token_id;
        for (int i = 0; i < 3; ++i) multipliers[i] = hdr.multipliers[i];
        uint64_t max_end = 0;
        for (int h = 0; h < 16; ++h) {
            vocab_sizes[h] = hdr.vocab_sizes[h];
            offsets[h] = hdr.offsets[h];
            if (vocab_sizes[h] == 0) {
                close();
                throw std::runtime_error("Qwen4NgramTable: zero head vocab size");
            }
            max_end = std::max(max_end, offsets[h] + vocab_sizes[h]);
        }
        if (max_end > num_rows) {
            close();
            throw std::runtime_error("Qwen4NgramTable: head offset+vocab exceeds num_rows");
        }
        if (format == Qwen4NgramFormat::LM4_GLOBAL_ROW128) {
            if (row_bytes != 64) {
                close();
                throw std::runtime_error("Qwen4NgramTable: LM4 format requires row_bytes==64");
            }
            float centroids[16];
            std::memcpy(centroids, hdr.reserved, sizeof(centroids));
            for (int i = 0; i < 16; ++i) lm4_lut_bf16[i] = f32_to_bf16_rn(centroids[i]);
        }
        uint64_t expected_bytes = kDataOffset + num_rows * (uint64_t)row_bytes;
        if ((uint64_t)st.st_size < expected_bytes) {
            close();
            throw std::runtime_error("Qwen4NgramTable: truncated file " + path);
        }

        size_t avail = read_mem_available_bytes();
        size_t table_bytes = (size_t)(num_rows * (uint64_t)row_bytes);
        bool fits_ram = (avail == 0) || (avail >= table_bytes + (4ULL << 30));

        if (req_mode == Qwen4NgramResidency::RAM) {
            if (require_mlock && !fits_ram) {
                close();
                throw std::runtime_error(
                    "Qwen4NgramTable: --ngram-residency ram requires MemAvailable >= table + 4 GiB "
                    "(available=" + std::to_string(avail >> 20) + " MiB, table=" +
                    std::to_string(table_bytes >> 20) + " MiB). Use --ngram-residency auto or nvme.");
            }
            active_residency = Qwen4NgramResidency::RAM;
        } else if (req_mode == Qwen4NgramResidency::AUTO) {
            const bool fits_with_reserve = fits_ram && (avail == 0 || avail >= table_bytes + (4ULL << 30) + ram_reserve_bytes);
            active_residency = fits_with_reserve ? Qwen4NgramResidency::RAM : Qwen4NgramResidency::NVME;
        } else {
            active_residency = req_mode;
        }

        const char* fname = (format == Qwen4NgramFormat::BF16) ? "BF16"
                          : (format == Qwen4NgramFormat::INT8_ROW128) ? "INT8_ROW128"
                          : (format == Qwen4NgramFormat::INT4_HAD128_ROW128) ? "INT4_HAD128_ROW128"
                          : "LM4_GLOBAL_ROW128";

        if (active_residency == Qwen4NgramResidency::NVME) {
            // Re-open with O_DIRECT so NVMe reads bypass OS page cache completely (hard-capped RAM!)
            int dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (dfd >= 0) {
                ::close(fd_);
                fd_ = dfd;
                use_o_direct_ = true;
            } else {
                use_o_direct_ = false;
            }
            // Power-of-two direct-mapped sharded row cache sized to cache_mb MiB
            size_t slot_stride = row_bytes + sizeof(uint64_t);
            size_t raw_slots = (cache_mb << 20) / std::max<size_t>(slot_stride, 64);
            size_t p2 = 65536;
            while ((p2 << 1) <= raw_slots && p2 < (1ULL << 24)) p2 <<= 1;
            cache_slots_ = p2;
            cache_mask_ = p2 - 1;
            cache_keys_.assign(cache_slots_, UINT64_MAX);
            cache_vals_.assign(cache_slots_ * (size_t)row_bytes, 0);
            double cache_actual_mb = (double)(cache_keys_.size() * 8 + cache_vals_.size()) / (1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, residency=nvme, o_direct=%s, cache=%.0f MiB / %zu slots)\n",
                         path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long)num_rows, use_o_direct_ ? "yes" : "fallback-pread",
                         cache_actual_mb, cache_slots_);
            return;
        }

        mapped_size_ = (size_t)expected_bytes;
        mapped_ = mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped_ == MAP_FAILED) {
            mapped_ = nullptr;
            close();
            throw std::runtime_error("Qwen4NgramTable: mmap failed for " + path);
        }
        data_ = static_cast<const uint8_t*>(mapped_) + kDataOffset;

        if (active_residency == Qwen4NgramResidency::MMAP) {
            // Demand-paged low-RAM mmap: MADV_RANDOM only, NO MADV_HUGEPAGE (avoids 2 MiB fault amp!), NO prefault, NO mlock!
            madvise(mapped_, mapped_size_, MADV_RANDOM);
            std::fprintf(stderr,
                         "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, residency=mmap-demand, mlock=no)\n",
                         path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long)num_rows);
            return;
        }

        // Full RAM residency: check RLIMIT_MEMLOCK BEFORE applying MADV_HUGEPAGE!
        // Linux >= 6.3 strips recency bits on MADV_RANDOM VMAs (vma_has_recency() == false), and
        // unpinned MADV_HUGEPAGE file mappings suffer synchronous 2 MiB THP fault amplification (+48 ms/step).
        // Therefore:
        //   - If RLIMIT_MEMLOCK allows full mlock: pin entire table in RAM + MADV_HUGEPAGE (NO MADV_RANDOM!).
        //   - Otherwise (default 8 MiB RLIMIT_MEMLOCK): skip MADV_HUGEPAGE & 31s prefault; run demand mmap
        //     with MADV_RANDOM + persistent worker pool (3x faster decode, 6x faster startup!).
        struct rlimit rl{};
        bool have_rl = (getrlimit(RLIMIT_MEMLOCK, &rl) == 0);
        if (have_rl && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < mapped_size_ &&
            (rl.rlim_max == RLIM_INFINITY || rl.rlim_max > rl.rlim_cur)) {
            struct rlimit up{rl.rlim_max, rl.rlim_max};
            if (setrlimit(RLIMIT_MEMLOCK, &up) == 0) rl.rlim_cur = rl.rlim_max;
        }
        const bool can_full_mlock = !have_rl || rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur >= mapped_size_;
        const bool force_prefault = (std::getenv("XE_FORCE_RAM_PREFAULT") != nullptr);

        if (can_full_mlock && mlock(mapped_, mapped_size_) == 0) {
            mlocked_ = true;
            mlocked_bytes_ = mapped_size_;
            madvise(mapped_, mapped_size_, MADV_HUGEPAGE);
            std::fprintf(stderr, "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, residency=ram-pinned, mlock=yes)\n",
                         path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long)num_rows);
            return;
        }

        if (!force_prefault) {
            active_residency = Qwen4NgramResidency::MMAP;
            madvise(mapped_, mapped_size_, MADV_RANDOM);
            double cur_gib = (have_rl && rl.rlim_cur != RLIM_INFINITY) ? ((double)rl.rlim_cur / 1073741824.0) : -1.0;
            std::fprintf(stderr,
                         "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, residency=mmap-fast, mlock=no-rlimit[%.2f GiB]; "
                         "set `ulimit -l unlimited` for mlock=yes)\n",
                         path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long)num_rows, cur_gib);
            return;
        }

        // Explicit XE_FORCE_RAM_PREFAULT=1 fallback (no MADV_HUGEPAGE when unpinned)
        madvise(mapped_, mapped_size_, MADV_WILLNEED);
        const int n_thr = 8;
        std::vector<std::thread> workers;
        size_t chunk = (mapped_size_ + n_thr - 1) / n_thr;
        volatile uint64_t sink = 0;
        std::array<uint64_t, 8> accs{};
        for (int t = 0; t < n_thr; ++t) {
            size_t b0 = (size_t)t * chunk;
            size_t b1 = std::min(mapped_size_, b0 + chunk);
            workers.emplace_back([this, b0, b1, t, &accs]() {
                const uint8_t* p = static_cast<const uint8_t*>(mapped_);
                uint64_t s = 0;
                for (size_t off = b0; off < b1; off += 4096) s += p[off];
                accs[t] = s;
            });
        }
        for (auto& w : workers) w.join();
        for (uint64_t a : accs) sink ^= a;
        (void)sink;
        std::fprintf(stderr, "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, residency=ram-prefault, mlock=no-rlimit)\n",
                     path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                     (unsigned long long)num_rows);
    }

    inline void hash_at(const int32_t* tok_hist, int pos, uint64_t out_rows[16]) const {
        int64_t t0 = (int64_t)tok_hist[pos];
        int64_t t1 = (pos >= 1) ? (int64_t)tok_hist[pos - 1] : eos_token_id;
        int64_t t2 = (pos >= 2) ? (int64_t)tok_hist[pos - 2] : eos_token_id;
        if (t1 == eos_token_id) {
            t2 = eos_token_id;
        }
        uint64_t b2 = (uint64_t)((t0 * multipliers[0]) ^ (t1 * multipliers[1]));
        uint64_t b3 = (uint64_t)((int64_t)b2 ^ (t2 * multipliers[2]));
        for (int h = 0; h < 8; ++h) out_rows[h] = (b2 % vocab_sizes[h]) + offsets[h];
        for (int h = 8; h < 16; ++h) out_rows[h] = (b3 % vocab_sizes[h]) + offsets[h];
    }

    inline void decode_raw_to_bf16(const uint8_t* src, uint16_t* dst128) const {
        if (format == Qwen4NgramFormat::BF16) {
            std::memcpy(dst128, src, 256);
        } else if (format == Qwen4NgramFormat::INT8_ROW128) {
            uint16_t sb;
            std::memcpy(&sb, src + 128, 2);
            float sc = bf16_to_f32(sb);
            const int8_t* q = reinterpret_cast<const int8_t*>(src);
            for (int i = 0; i < 128; ++i) {
                dst128[i] = f32_to_bf16_rn((float)q[i] * sc);
            }
        } else if (format == Qwen4NgramFormat::INT4_HAD128_ROW128) {
            uint16_t sb;
            std::memcpy(&sb, src + 64, 2);
            float sc = bf16_to_f32(sb);
            for (int i = 0; i < 64; ++i) {
                uint8_t pk = src[i];
                int q0 = (int)(pk & 0x0Fu) - 8;
                int q1 = (int)(pk >> 4) - 8;
                dst128[2 * i + 0] = f32_to_bf16_rn((float)q0 * sc);
                dst128[2 * i + 1] = f32_to_bf16_rn((float)q1 * sc);
            }
        } else {
            // Format 3: LM4_GLOBAL_ROW128 (64 B/row -> L1 BF16 LUT decode, 0 float ops!)
            for (int i = 0; i < 64; ++i) {
                uint8_t pk = src[i];
                dst128[2 * i + 0] = lm4_lut_bf16[pk & 0x0Fu];
                dst128[2 * i + 1] = lm4_lut_bf16[pk >> 4];
            }
        }
    }

    inline void decode_row_to_bf16(uint64_t row_id, uint16_t* dst128) const {
        if (active_residency != Qwen4NgramResidency::NVME) {
            decode_raw_to_bf16(data_ + row_id * (uint64_t)row_bytes, dst128);
            return;
        }
        // Sharded direct-mapped row cache + O_DIRECT aligned 4K/8K NVMe read on miss
        uint64_t h = (row_id * 0x9E3779B97F4A7C15ULL) >> 16;
        size_t slot = (size_t)(h & cache_mask_);
        size_t shard = slot & (kNumCacheShards - 1);
        alignas(4096) uint8_t local_row[256];
        {
            std::lock_guard<std::mutex> lk(cache_mu_[shard]);
            if (cache_keys_[slot] == row_id) {
                std::memcpy(local_row, cache_vals_.data() + slot * (size_t)row_bytes, row_bytes);
                decode_raw_to_bf16(local_row, dst128);
                return;
            }
        }
        // Cache miss: aligned O_DIRECT pread outside lock
        off_t file_off = (off_t)(kDataOffset + row_id * (uint64_t)row_bytes);
        if (use_o_direct_) {
            off_t aligned_off = file_off & ~(off_t)4095;
            size_t delta = (size_t)(file_off - aligned_off);
            size_t read_len = ((delta + row_bytes + 4095) & ~(size_t)4095);
            alignas(4096) uint8_t io_buf[8192];
            ssize_t got;
            do { got = ::pread(fd_, io_buf, read_len, aligned_off); } while (got < 0 && errno == EINTR);
            if (got < (ssize_t)(delta + row_bytes)) {
                throw std::runtime_error("Qwen4NgramTable: O_DIRECT pread failed (errno=" + std::to_string(errno) + ")");
            }
            std::memcpy(local_row, io_buf + delta, row_bytes);
        } else {
            ssize_t got;
            do { got = ::pread(fd_, local_row, row_bytes, file_off); } while (got < 0 && errno == EINTR);
            if (got != (ssize_t)row_bytes) {
                throw std::runtime_error("Qwen4NgramTable: pread failed (errno=" + std::to_string(errno) + ")");
            }
        }
        {
            std::lock_guard<std::mutex> lk(cache_mu_[shard]);
            cache_keys_[slot] = row_id;
            std::memcpy(cache_vals_.data() + slot * (size_t)row_bytes, local_row, row_bytes);
        }
        decode_raw_to_bf16(local_row, dst128);
    }

    // Gather M consecutive tokens starting at `pos0` inside `tok_hist` -> `dst_bf16 [M, 2048]`.
    void gather_batch(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_bf16) const {
        if (M <= 0) return;
        // RAM-pinned (mlock=yes): 100% resident in RAM, ~10-30 us inline without thread wakeups.
        if (M <= 16 && active_residency == Qwen4NgramResidency::RAM) {
            uint64_t rows[16];
            for (int m = 0; m < M; ++m) {
                hash_at(tok_hist, pos0 + m, rows);
                uint16_t* out_row = dst_bf16 + (size_t)m * 2048;
                for (int h = 0; h < 16; ++h) {
                    decode_row_to_bf16(rows[h], out_row + h * 128);
                }
            }
            return;
        }
        // Persistent worker pool (zero per-token std::thread creation!):
        // Parallelizes all M*16 lookups concurrently across persistent workers so even cold
        // demand-mmap or O_DIRECT NVMe reads run at full queue depth (~0.1-0.4 ms instead of ~1-50 ms).
        auto& pool = worker_pool();
        if (M <= 16) {
            std::array<uint64_t, 16 * 16> rows_buf{};
            for (int m = 0; m < M; ++m) {
                hash_at(tok_hist, pos0 + m, rows_buf.data() + m * 16);
            }
            const int total_h = M * 16;
            const int n_chunks = std::min(pool.size(), total_h);
            const int per = (total_h + n_chunks - 1) / n_chunks;
            pool.parallel_for(n_chunks, [this, &rows_buf, dst_bf16, total_h, per](int c) {
                const int i0 = c * per;
                const int i1 = std::min(total_h, i0 + per);
                for (int idx = i0; idx < i1; ++idx) {
                    decode_row_to_bf16(rows_buf[(size_t)idx], dst_bf16 + (size_t)idx * 128);
                }
            });
            return;
        }
        const int n_chunks = std::min(pool.size(), M);
        const int per = (M + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [this, tok_hist, pos0, M, dst_bf16, per](int c) {
            const int m0 = c * per;
            const int m1 = std::min(M, m0 + per);
            uint64_t rows[16];
            for (int m = m0; m < m1; ++m) {
                hash_at(tok_hist, pos0 + m, rows);
                uint16_t* out_row = dst_bf16 + (size_t)m * 2048;
                for (int h = 0; h < 16; ++h) {
                    decode_row_to_bf16(rows[h], out_row + h * 128);
                }
            }
        });
    }

private:
    static NgramWorkerPool& worker_pool() {
        static NgramWorkerPool pool(8);
        return pool;
    }
    int fd_ = -1;
    void* mapped_ = nullptr;
    size_t mapped_size_ = 0;
    const uint8_t* data_ = nullptr;
    bool mlocked_ = false;
    size_t mlocked_bytes_ = 0;
    bool use_o_direct_ = false;
    size_t cache_slots_ = 0;
    size_t cache_mask_ = 0;
    mutable std::vector<uint64_t> cache_keys_;
    mutable std::vector<uint8_t> cache_vals_;
    mutable std::array<std::mutex, kNumCacheShards> cache_mu_;
};

} // namespace xe2
