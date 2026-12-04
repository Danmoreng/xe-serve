#pragma once
// Host-resident Qwen4 Per-Layer N-gram Embedding (PLE) table & O(1) exact hasher (ADR-008 §3).
// Supports:
//   Format 0: BF16              (256 B/row -> 38.15 GiB for 160,003,584 rows)
//   Format 1: INT8_ROW128       (130 B/row: 128 int8 + 1 bf16 scale -> 19.37 GiB)
//   Format 2: INT4_HAD128_ROW128(66 B/row:  64 packed nibbles + 1 bf16 scale -> 9.83 GiB,
//                                Had128 folded into key_proj/value_proj input columns -> 0 runtime FWHT)
//
// Zero VRAM footprint. Startup checks /proc/meminfo MemAvailable >= table + 4 GiB,
// faults in on THP hugepages, and mlocks to prevent decode page-fault stalls.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace xe2 {

enum class Qwen4NgramFormat : uint32_t {
    BF16              = 0,
    INT8_ROW128       = 1,
    INT4_HAD128_ROW128 = 2,
};

struct Qwen4NgramHeader {
    char     magic[8];          // "XE4NGR1\0"
    uint32_t version;           // 1
    uint32_t format;            // Qwen4NgramFormat
    uint64_t num_rows;          // 160,003,584
    uint32_t head_dim;          // 128
    uint32_t row_bytes;         // 256, 130, or 66
    int64_t  eos_token_id;      // 248044
    int64_t  multipliers[3];    // layer_multipliers[0..2]
    uint64_t vocab_sizes[16];   // ngram_heads_vocab_sizes[0..15]
    uint64_t offsets[16];       // ngram_heads_offsets[0..15]
    uint64_t reserved[8];       // zero padding to 4096-byte data alignment? Data starts at offset 4096!
};

class Qwen4NgramTable {
public:
    static constexpr size_t kDataOffset = 4096;

    Qwen4NgramFormat format = Qwen4NgramFormat::BF16;
    uint64_t num_rows = 0;
    uint32_t head_dim = 128;
    uint32_t row_bytes = 256;
    int64_t  eos_token_id = 248044;
    int64_t  multipliers[3]{};
    uint64_t vocab_sizes[16]{};
    uint64_t offsets[16]{};

    ~Qwen4NgramTable() { close(); }

    void close() {
        if (mapped_ && mapped_ != MAP_FAILED) {
            if (mlocked_) munlock(mapped_, mapped_size_);
            munmap(mapped_, mapped_size_);
        }
        mapped_ = nullptr;
        data_ = nullptr;
        mapped_size_ = 0;
        mlocked_ = false;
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

    void load(const std::string& path, bool require_mlock = true) {
        close();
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
        if (hdr.format > 2 || hdr.head_dim != 128) {
            close();
            throw std::runtime_error("Qwen4NgramTable: unsupported format or head_dim in " + path);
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
        uint64_t expected_bytes = kDataOffset + num_rows * (uint64_t)row_bytes;
        if ((uint64_t)st.st_size < expected_bytes) {
            close();
            throw std::runtime_error("Qwen4NgramTable: truncated file " + path);
        }

        // ADR-008 §3.3 fail-closed RAM residency check
        size_t avail = read_mem_available_bytes();
        size_t table_bytes = (size_t)(num_rows * (uint64_t)row_bytes);
        if (require_mlock && avail > 0 && avail < table_bytes + (4ULL << 30)) {
            std::string hint = (format == Qwen4NgramFormat::BF16)
                ? " Use ngram_int8_row128.bin (~19.4 GiB) or ngram_int4_had128.bin (~9.8 GiB)."
                : (format == Qwen4NgramFormat::INT8_ROW128)
                    ? " Use ngram_int4_had128.bin (~9.8 GiB)."
                    : " Host has insufficient RAM.";
            close();
            throw std::runtime_error(
                "Qwen4NgramTable: MemAvailable (" + std::to_string(avail >> 20) + " MiB) < table (" +
                std::to_string(table_bytes >> 20) + " MiB) + 4096 MiB reserve." + hint);
        }

        mapped_size_ = (size_t)expected_bytes;
        mapped_ = mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped_ == MAP_FAILED) {
            mapped_ = nullptr;
            close();
            throw std::runtime_error("Qwen4NgramTable: mmap failed for " + path);
        }
        madvise(mapped_, mapped_size_, MADV_HUGEPAGE);
        madvise(mapped_, mapped_size_, MADV_RANDOM);
        data_ = static_cast<const uint8_t*>(mapped_) + kDataOffset;

        // Fault in pages in parallel across 8 threads to avoid decode page-fault stalls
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

        if (mlock(mapped_, mapped_size_) == 0) {
            mlocked_ = true;
        }
        const char* fname = (format == Qwen4NgramFormat::BF16) ? "BF16"
                          : (format == Qwen4NgramFormat::INT8_ROW128) ? "INT8_ROW128"
                          : "INT4_HAD128_ROW128";
        std::fprintf(stderr, "[Qwen4-PLE] Loaded %s (%s, %.2f GiB, %llu rows, mlock=%s)\n",
                     path.c_str(), fname, (double)table_bytes / (1024.0 * 1024.0 * 1024.0),
                     (unsigned long long)num_rows, mlocked_ ? "yes" : "no-rlimit");
    }

    // Exact ADR-008 §3.2 O(1) hash for token at index `pos` inside full history `tok_hist`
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

    inline void decode_row_to_bf16(uint64_t row_id, uint16_t* dst128) const {
        const uint8_t* src = data_ + row_id * (uint64_t)row_bytes;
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
        } else {
            // INT4_HAD128_ROW128: 64 bytes of packed signed 4-bit nibbles (lo=even, hi=odd, stored +8) + 2B bf16 scale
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
        }
    }

    // Gather M consecutive tokens starting at `pos0` inside `tok_hist` -> `dst_bf16 [M, 2048]`.
    void gather_batch(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_bf16) const {
        if (M <= 16) {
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
        // Multi-threaded gather for prefill chunks (M=128..1024)
        const int n_thr = std::min(8, (M + 15) / 16);
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        int per = (M + n_thr - 1) / n_thr;
        for (int t = 0; t < n_thr; ++t) {
            int m0 = t * per;
            int m1 = std::min(M, m0 + per);
            if (m0 >= m1) break;
            workers.emplace_back([this, tok_hist, pos0, m0, m1, dst_bf16]() {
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
        for (auto& w : workers) w.join();
    }

private:
    int fd_ = -1;
    void* mapped_ = nullptr;
    size_t mapped_size_ = 0;
    const uint8_t* data_ = nullptr;
    bool mlocked_ = false;
};

} // namespace xe2
