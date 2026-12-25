// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Streaming reader for exl3_ngram_trellis sidecars (Qwen3.8-Flash-Next PLE).
// Each row is one tail-biting mul1 trellis ring: word 0 is the fp16 row scale and the
// following row_dim*K bits are the ring stream. Element i uses the 16 ring bits ending
// at stream bit (i+1)*K-1 modulo row_dim*K, then row[i] = mul1(state)*scale + head_bias.
//
// Residency modes (--ngram-residency auto|ram|nvme|mmap, or XE_NGRAM_RESIDENCY):
//   - nvme: coalesced O_DIRECT io_uring 128-QD reads (fallback to parallel pread on
//           ENOSYS/EOPNOTSUPP/EPERM and buffered fd on EINVAL/EFAULT) + bounded sharded
//           8-way set-associative exact LRU cache of raw rows (default 256 MiB via
//           XE_PLE_LRU_MB, =0 disables). The safetensors mmap is closed after header load
//           so the full 18+ GiB table occupies zero RAM or page cache.
//   - ram/mmap: safetensors mmap (demand-paged for mmap).
//   - auto: ram when MemAvailable covers table + 4 GiB + ram_reserve_bytes, else nvme.

#include "dsv41_engram_coalesce.hpp"
#include "env_num.hpp"
#include "qwen4_exl3.hpp"
#include "qwen4_ngram.hpp"
#include "qwen4_ngram_exl3_lru.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace xe2 {

class Qwen4Exl3NgramTable {
public:
    static constexpr size_t kMaxRawRowBytes = 2 + 256; // row_dim <= 256, K <= 8
    static constexpr size_t kDefaultLruMb = 256;
    static constexpr size_t kIoPage = 4096;
    static constexpr size_t kMaxSpanBytes = 1024ULL << 10;
    static constexpr size_t kMaxBatchExtents = 1024;
    static constexpr size_t kMaxBatchBytes = 16ULL << 20;
    static constexpr size_t kDecodePreallocBytes = 2ULL << 20;

    uint32_t num_heads = 0;
    uint32_t heads_per_ngram = 0;
    uint32_t head_dim = 0;
    uint64_t num_rows = 0;
    int64_t eos_token_id = 248044;
    int64_t multipliers[3]{};

    ~Qwen4Exl3NgramTable() { close(); }

    void load(const std::string& path, const std::string& residency_opt = "",
              size_t ram_reserve_bytes = 0, int64_t lru_mb_opt = -1,
              bool defer_prefault = false) {
        close();
        path_ = path;

        std::string rmode = residency_opt;
        if (rmode.empty()) {
            if (const char* env_r = std::getenv("XE_NGRAM_RESIDENCY")) rmode = env_r;
        }
        const Qwen4NgramResidency req_mode = Qwen4NgramTable::parse_residency(rmode);

        size_t lru_mb = kDefaultLruMb;
        if (lru_mb_opt >= 0) {
            lru_mb = (size_t)lru_mb_opt;
        } else if (std::getenv("XE_PLE_LRU_MB") != nullptr) {
            lru_mb = (size_t)env_int("XE_PLE_LRU_MB", (long long)kDefaultLruMb, 0, 16384);
        }
        bool want_io_uring = true;
        if (const char* eu = std::getenv("XE_PLE_IO_URING")) want_io_uring = (std::atoi(eu) != 0);
        if (const char* et = std::getenv("XE_PLE_TRACE")) trace_ = (std::atoi(et) != 0);

        st_.open_file(path);
        const auto& md = st_.metadata();
        auto meta = [&](const char* k) -> std::string {
            auto it = md.find(k);
            if (it == md.end()) {
                throw std::runtime_error("Fail-closed: exl3_ngram_trellis missing metadata key '" + std::string(k) + "'");
            }
            return it->second;
        };
        if (meta("format") != "exl3_ngram_trellis" || meta("codebook") != "mul1" || meta("version") != "1") {
            throw std::runtime_error("Fail-closed: unsupported ngram sidecar format/version/codebook in " + path);
        }
        K_ = std::stoi(meta("K"));
        row_dim_ = std::stoi(meta("row_dim"));
        num_rows = std::stoull(meta("rows"));
        if (K_ < 1 || K_ > 8 || row_dim_ <= 0 || row_dim_ > 256 || (row_dim_ * K_) % 16 != 0) {
            throw std::runtime_error("Fail-closed: exl3_ngram_trellis unsupported K/row_dim");
        }
        row_bytes_ = 2 + (size_t)row_dim_ * (size_t)K_ / 8;
        row_words_ = row_bytes_ / 2;
        head_dim = (uint32_t)row_dim_;
        num_heads = 16;
        heads_per_ngram = 8;

        const std::string p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        read_i64(p + ".layer_multipliers", multipliers, 3);
        read_i64(p + ".head_vocab_sizes", (int64_t*)vocab_sizes_, 16);
        read_i64(p + ".head_offsets", (int64_t*)offsets_, 16);
        const auto& hb = st_.get(p + ".head_bias");
        if (hb.dtype != "F16" || hb.shape.size() != 2 || hb.shape[0] != 16 || hb.shape[1] != row_dim_) {
            throw std::runtime_error("Fail-closed: exl3_ngram_trellis head_bias shape/dtype mismatch");
        }
        head_bias_owned_.resize((size_t)16 * (size_t)row_dim_);
        std::memcpy(head_bias_owned_.data(), hb.data, head_bias_owned_.size() * sizeof(uint16_t));
        head_bias_f32_.resize(head_bias_owned_.size());
        for (size_t i = 0; i < head_bias_owned_.size(); ++i) {
            head_bias_f32_[i] = exl3_f16_to_f32(head_bias_owned_[i]);
        }

        rows_.clear();
        if (st_.has(p + ".trellis")) {
            add_rows(st_.get(p + ".trellis"));
        } else {
            for (const auto& kv : st_.tensors()) {
                const std::string& n = kv.first;
                if (n.rfind(p + ".shard_", 0) == 0 && n.size() > 8 && n.compare(n.size() - 8, 8, ".trellis") == 0) {
                    add_rows(kv.second);
                }
            }
        }
        if (rows_.empty()) throw std::runtime_error("Fail-closed: no ngram trellis rows found in " + path);
        std::sort(rows_.begin(), rows_.end(), [](const RowSpan& a, const RowSpan& b) { return a.file_off < b.file_off; });
        uint64_t expect = 0, total = 0;
        contiguous_rows_ = true;
        for (size_t i = 0; i < rows_.size(); ++i) {
            auto& r = rows_[i];
            r.first_row = expect;
            if (i > 0) {
                const auto& prev = rows_[i - 1];
                if (r.file_off != prev.file_off + prev.rows * (uint64_t)row_bytes_) contiguous_rows_ = false;
            }
            expect += r.rows;
            total += r.rows;
        }
        if (total != num_rows) throw std::runtime_error("Fail-closed: exl3_ngram_trellis row count mismatch");
        base_file_off_ = rows_[0].file_off;
        eos_token_id = 248044;

        const uint64_t tbytes = table_bytes();
        const size_t avail = Qwen4NgramTable::read_mem_available_bytes();
        const bool fits_ram = (avail == 0) || (avail >= tbytes + (4ULL << 30));

        if (req_mode == Qwen4NgramResidency::RAM) {
            if (!fits_ram) {
                close();
                throw std::runtime_error(
                    "Qwen4Exl3NgramTable: --ngram-residency ram requires MemAvailable >= table + 4 GiB "
                    "(available=" + std::to_string(avail >> 20) + " MiB, table=" +
                    std::to_string(tbytes >> 20) + " MiB). Use --ngram-residency auto or nvme.");
            }
            active_residency_ = Qwen4NgramResidency::RAM;
        } else if (req_mode == Qwen4NgramResidency::AUTO) {
            const bool fits_with_reserve =
                fits_ram && (avail == 0 || avail >= tbytes + (4ULL << 30) + ram_reserve_bytes);
            active_residency_ = fits_with_reserve ? Qwen4NgramResidency::RAM : Qwen4NgramResidency::NVME;
        } else {
            active_residency_ = req_mode;
        }

        if (active_residency_ == Qwen4NgramResidency::NVME) {
            // Drop the full safetensors mmap immediately so zero table pages remain resident.
            for (auto& r : rows_) r.data = nullptr;
            st_.close_all();
            open_nvme_fds(path, want_io_uring);
            lru_.init_bytes(lru_mb << 20, row_bytes_);
            io_.prealloc();
            residency_mode_label_ = "nvme";
            std::fprintf(stderr,
                         "[Qwen4-EXL3-PLE] Loaded %s (K=%d, row_dim=%d, %zu B/row, %.2f GiB, %llu rows, "
                         "residency=nvme, io=%s, o_direct=%s, lru=%.1f MiB / %zu slots, isa=%s)\n",
                         path.c_str(), K_, row_dim_, row_bytes_,
                         (double)tbytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long)num_rows,
                         io_uring_active() ? "io_uring-128qd" : "pread-pool",
                         use_o_direct_ ? "yes" : "fallback-buf",
                         (double)lru_.memory_bytes() / (1024.0 * 1024.0),
                         lru_.num_slots(),
                         active_isa_name());
        } else {
            const char* no_pf = std::getenv("XE_NO_RAM_PREFAULT");
            const bool do_prefault = (active_residency_ == Qwen4NgramResidency::RAM) &&
                                     !(no_pf && no_pf[0] != '\0' && std::strcmp(no_pf, "0") != 0);
            if (do_prefault && !defer_prefault) {
                prefault_ram();
            } else if (do_prefault && defer_prefault) {
                residency_mode_label_ = "ram-prefault-deferred";
            } else {
                residency_mode_label_ = "exl3-mmap";
            }
            std::fprintf(stderr,
                         "[Qwen4-EXL3-PLE] Loaded %s (K=%d, row_dim=%d, %zu B/row, %.2f GiB, %llu rows, "
                         "residency=%s, isa=%s)\n",
                         path.c_str(), K_, row_dim_, row_bytes_,
                         (double)tbytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long)num_rows,
                         residency_mode_label_.c_str(),
                         active_isa_name());
        }
    }

    // Touch every 4 KiB page of the RAM-resident trellis mmap across 8 parallel threads
    // so Linux page cache holds the full table hot before prefill/decode begins.
    void prefault_ram() {
        if (active_residency_ != Qwen4NgramResidency::RAM) return;
        if (residency_mode_label_ == "ram-prefault") return;
        const char* no_pf = std::getenv("XE_NO_RAM_PREFAULT");
        if (no_pf && no_pf[0] != '\0' && std::strcmp(no_pf, "0") != 0) return;
        const auto t0 = std::chrono::steady_clock::now();
        volatile uint64_t sink = 0;
        for (const auto& sp : rows_) {
            const size_t span_bytes = (size_t)(sp.rows * (uint64_t)row_bytes_);
            if (!sp.data || span_bytes == 0) continue;
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(sp.data);
            const uintptr_t aligned_addr = raw_addr & ~uintptr_t(4095);
            const size_t aligned_len = (size_t)((raw_addr - aligned_addr) + span_bytes);
            ::madvise(reinterpret_cast<void*>(aligned_addr), aligned_len, MADV_WILLNEED);
            const int n_thr = 8;
            const size_t chunk = (span_bytes + (size_t)n_thr - 1) / (size_t)n_thr;
            std::vector<std::thread> workers;
            workers.reserve((size_t)n_thr);
            std::array<uint64_t, 8> accs{};
            for (int t = 0; t < n_thr; ++t) {
                const size_t b0 = (size_t)t * chunk;
                const size_t b1 = std::min(span_bytes, b0 + chunk);
                if (b0 >= b1) continue;
                workers.emplace_back([data = sp.data, b0, b1, t, &accs]() {
                    uint64_t s = 0;
                    for (size_t off = b0; off < b1; off += 4096) s += data[off];
                    accs[(size_t)t] = s;
                });
            }
            for (auto& w : workers) w.join();
            for (uint64_t a : accs) sink ^= a;
        }
        (void)sink;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const bool was_deferred = (residency_mode_label_ == "ram-prefault-deferred");
        residency_mode_label_ = "ram-prefault";
        if (was_deferred) {
            std::fprintf(stderr, "[Qwen4-EXL3-PLE] Post-load RAM prefault complete (%.2f GiB in %.2fs)\n",
                         (double)table_bytes() / (1024.0 * 1024.0 * 1024.0), ms / 1000.0);
        }
    }

    void close() {
        if (trace_ && total_ple_calls_.load(std::memory_order_relaxed) > 0) {
            std::fprintf(stderr,
                         "[Qwen4-EXL3-PLE] summary: calls=%llu ple_ms=%.3f lru_hits=%llu lru_misses=%llu "
                         "io_reads=%llu io_bytes=%llu uring_batches=%llu pread_batches=%llu\n",
                         (unsigned long long)total_ple_calls_.load(std::memory_order_relaxed),
                         total_ple_ms(),
                         (unsigned long long)lru_.hits(),
                         (unsigned long long)lru_.misses(),
                         (unsigned long long)nvme_reads_.load(std::memory_order_relaxed),
                         (unsigned long long)nvme_bytes_read_.load(std::memory_order_relaxed),
                         (unsigned long long)io_uring_batches_.load(std::memory_order_relaxed),
                         (unsigned long long)pread_batches_.load(std::memory_order_relaxed));
        }
        io_.reset();
        if (fd_dir_ >= 0) { ::close(fd_dir_); fd_dir_ = -1; }
        if (fd_buf_ >= 0) { ::close(fd_buf_); fd_buf_ = -1; }
        use_o_direct_ = false;
        lru_.reset();
        rows_.clear();
        head_bias_owned_.clear();
        head_bias_f32_.clear();
        contiguous_rows_ = false;
        base_file_off_ = 0;
        active_residency_ = Qwen4NgramResidency::RAM;
        residency_mode_label_ = "exl3-mmap";
        nvme_reads_.store(0, std::memory_order_relaxed);
        nvme_bytes_read_.store(0, std::memory_order_relaxed);
        io_uring_batches_.store(0, std::memory_order_relaxed);
        pread_batches_.store(0, std::memory_order_relaxed);
        total_ple_ns_.store(0, std::memory_order_relaxed);
        total_ple_calls_.store(0, std::memory_order_relaxed);
        st_.close_all();
    }

    inline void hash_at(const int32_t* tok_hist, int pos, uint64_t out_rows[Qwen4NgramTable::kMaxHeads]) const {
        const int64_t t0 = (int64_t)tok_hist[pos];
        const int64_t t1 = (pos >= 1) ? (int64_t)tok_hist[pos - 1] : eos_token_id;
        int64_t t2 = (pos >= 2) ? (int64_t)tok_hist[pos - 2] : eos_token_id;
        if (t1 == eos_token_id) t2 = eos_token_id;
        const uint64_t b2 = (uint64_t)((t0 * multipliers[0]) ^ (t1 * multipliers[1]));
        const uint64_t b3 = (uint64_t)((int64_t)b2 ^ (t2 * multipliers[2]));
        for (int h = 0; h < 8; ++h) out_rows[h] = (b2 % vocab_sizes_[h]) + offsets_[h];
        for (int h = 8; h < 16; ++h) out_rows[h] = (b3 % vocab_sizes_[h]) + offsets_[h];
    }

    static inline void decode_raw_scalar(const uint8_t* row, int row_dim, int K,
                                         const float* bias_f32, uint16_t* dst) noexcept {
        exl3_ngram_decode_raw_scalar(row, row_dim, K, bias_f32, dst);
    }
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static inline void decode_raw_avx2(const uint8_t* row, int row_dim, int K,
                                       const float* bias_f32, uint16_t* dst) noexcept {
        exl3_ngram_decode_raw_avx2(row, row_dim, K, bias_f32, dst);
    }
    static inline void decode_raw_avx512(const uint8_t* row, int row_dim, int K,
                                         const float* bias_f32, uint16_t* dst) noexcept {
        exl3_ngram_decode_raw_avx512(row, row_dim, K, bias_f32, dst);
    }
#endif
    static inline const char* active_isa_name() noexcept { return exl3_ngram_active_isa_name(); }

    inline void decode_raw_to_bf16(const uint8_t* raw, int head, uint16_t* dst) const noexcept {
        const float* bf32 = head_bias_f32_.data() + (size_t)head * (size_t)row_dim_;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        static const Exl3NgramDecodeRawFn fn = exl3_ngram_select_decode_fn();
        fn(raw, row_dim_, K_, bf32, dst);
#else
        exl3_ngram_decode_raw_scalar(raw, row_dim_, K_, bf32, dst);
#endif
    }

    inline void decode_row_to_bf16(uint64_t row_id, int head, uint16_t* dst) const {
        if (row_id >= num_rows || head < 0 || head >= 16) {
            throw std::runtime_error("Fail-closed: exl3_ngram_trellis row/head out of range");
        }
        if (active_residency_ != Qwen4NgramResidency::NVME) {
            decode_raw_to_bf16(mmap_row_ptr(row_id), head, dst);
            return;
        }
        alignas(16) uint8_t raw[kMaxRawRowBytes];
        if (lru_.get(head, row_id, raw)) {
            decode_raw_to_bf16(raw, head, dst);
            return;
        }
        const uint64_t off = row_file_off(row_id);
        const uint64_t base = page_down(off);
        const uint64_t end = off + (uint64_t)row_bytes_;
        const size_t need = (size_t)(end - base);
        const size_t io_len = (size_t)(page_up(end) - base);
        std::lock_guard<std::mutex> lk(io_.mu);
        if (io_.slab.size() < io_len) io_.slab.reset(io_len, kIoPage);
        Dsv41ReadTask task{};
        task.fd = use_o_direct_ ? fd_dir_ : fd_buf_;
        task.fd_buf = fd_buf_;
        task.direct = use_o_direct_;
        task.align = (uint32_t)kIoPage;
        task.off = base;
        task.len = io_len;
        task.need = need;
        task.dst = io_.slab.data();
        task.drop_cache = !use_o_direct_;
        dsv41_read_task(task);
        nvme_reads_.fetch_add(1, std::memory_order_relaxed);
        nvme_bytes_read_.fetch_add(io_len, std::memory_order_relaxed);
        pread_batches_.fetch_add(1, std::memory_order_relaxed);
        const uint8_t* src = io_.slab.data() + (off - base);
        std::memcpy(raw, src, row_bytes_);
        lru_.put(head, row_id, raw);
        decode_raw_to_bf16(raw, head, dst);
    }

    inline void decode_for_heads(uint64_t row, int head, uint16_t* dst) const { decode_row_to_bf16(row, head, dst); }

    void gather_batch(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_bf16, NgramWorkerPool& pool) const {
        if (M <= 0) return;
        const auto t0 = trace_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto hfn = [&](int m, uint64_t out[Qwen4NgramTable::kMaxHeads]) { hash_at(tok_hist, pos0 + m, out); };
        if (active_residency_ != Qwen4NgramResidency::NVME) gather_mmap_impl(M, hfn, dst_bf16, pool, "mmap", t0);
        else gather_nvme_impl(M, hfn, dst_bf16, pool, t0);
    }

    void gather_multi_positions(const int32_t* const* tok_hists, const int* positions,
                                int M, uint16_t* dst_bf16, NgramWorkerPool& pool) const {
        if (M <= 0) return;
        const auto t0 = trace_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto hfn = [&](int m, uint64_t out[Qwen4NgramTable::kMaxHeads]) { hash_at(tok_hists[m], positions[m], out); };
        if (active_residency_ != Qwen4NgramResidency::NVME) gather_mmap_impl(M, hfn, dst_bf16, pool, "mmap-multi", t0);
        else gather_nvme_impl(M, hfn, dst_bf16, pool, t0);
    }

    void gather_batch_with_embeds(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_ple,
                                  const uint16_t* embed_table, int hidden_size,
                                  uint16_t* dst_emb, int* dst_pos, NgramWorkerPool& pool) const {
        if (M <= 0) return;
        const size_t H = (size_t)hidden_size;
        const int n_chunks = std::min(pool.size(), M);
        const int per = (M + n_chunks - 1) / n_chunks;
        if (active_residency_ != Qwen4NgramResidency::NVME) {
            const int nh = (int)num_heads;
            const int hd = row_dim_;
            const size_t row_w = (size_t)nh * (size_t)hd;
            pool.parallel_for(n_chunks, [&](int c) {
                const int m0 = c * per;
                const int m1 = std::min(M, m0 + per);
                uint64_t rows[Qwen4NgramTable::kMaxHeads];
                for (int m = m0; m < m1; ++m) {
                    const int pos = pos0 + m;
                    std::memcpy(dst_emb + (size_t)m * H, embed_table + (size_t)tok_hist[pos] * H, H * 2);
                    if (dst_pos) dst_pos[m] = pos;
                    hash_at(tok_hist, pos, rows);
                    uint16_t* out_row = dst_ple + (size_t)m * row_w;
                    for (int h = 0; h < nh; ++h) {
                        decode_raw_to_bf16(mmap_row_ptr(rows[h]), h, out_row + (size_t)h * (size_t)hd);
                    }
                }
            });
            return;
        }
        pool.parallel_for(n_chunks, [&](int c) {
            const int m0 = c * per;
            const int m1 = std::min(M, m0 + per);
            for (int m = m0; m < m1; ++m) {
                const int pos = pos0 + m;
                std::memcpy(dst_emb + (size_t)m * H, embed_table + (size_t)tok_hist[pos] * H, H * 2);
                if (dst_pos) dst_pos[m] = pos;
            }
        });
        gather_batch(tok_hist, pos0, M, dst_ple, pool);
    }

    int row_dim() const noexcept { return row_dim_; }
    int k_bits() const noexcept { return K_; }
    size_t row_bytes() const noexcept { return row_bytes_; }
    uint64_t table_bytes() const noexcept { return num_rows * (uint64_t)row_bytes_; }
    const std::string& residency_mode_label() const noexcept { return residency_mode_label_; }
    Qwen4NgramResidency active_residency() const noexcept { return active_residency_; }
    size_t cache_bytes() const noexcept { return lru_.memory_bytes(); }
    uint64_t lru_hits() const noexcept { return lru_.hits(); }
    uint64_t lru_misses() const noexcept { return lru_.misses(); }
    uint64_t nvme_reads() const noexcept { return nvme_reads_.load(std::memory_order_relaxed); }
    uint64_t nvme_bytes_read() const noexcept { return nvme_bytes_read_.load(std::memory_order_relaxed); }
    uint64_t io_uring_batches() const noexcept { return io_uring_batches_.load(std::memory_order_relaxed); }
    uint64_t pread_batches() const noexcept { return pread_batches_.load(std::memory_order_relaxed); }
    bool o_direct_active() const noexcept { return use_o_direct_; }
    bool io_uring_active() const noexcept {
#ifdef DSV41_HAVE_LINUX_IO_URING
        return io_.uring != nullptr && io_.uring->valid();
#else
        return false;
#endif
    }
    uint64_t total_ple_calls() const noexcept { return total_ple_calls_.load(std::memory_order_relaxed); }
    double total_ple_ms() const noexcept { return (double)total_ple_ns_.load(std::memory_order_relaxed) * 1e-6; }

    uint64_t row_file_off(uint64_t row_id) const {
        if (row_id >= num_rows) throw std::runtime_error("Fail-closed: exl3_ngram_trellis row_id out of range");
        if (contiguous_rows_) return base_file_off_ + row_id * (uint64_t)row_bytes_;
        const RowSpan& sp = find_span(row_id);
        return sp.file_off + (row_id - sp.first_row) * (uint64_t)row_bytes_;
    }

private:
    struct RowSpan {
        const uint8_t* data = nullptr;
        uint64_t rows = 0;
        uint64_t first_row = 0;
        uint64_t file_off = 0;
    };
    struct MissRef {
        uint64_t file_off = 0;
        uint64_t row_id = 0;
        uint32_t out_idx = 0;
        uint16_t head = 0;
    };
    struct Extent {
        uint64_t io_start = 0;
        uint64_t end = 0;
        size_t io_len = 0;
        size_t begin = 0;
        size_t count = 0;
    };
    struct IoScratch {
        std::mutex mu;
        Dsv41AlignedBuffer slab;
        std::vector<Dsv41ReadTask> tasks;
        std::vector<Extent> extents;
        std::vector<MissRef> misses;
#ifdef DSV41_HAVE_LINUX_IO_URING
        std::unique_ptr<Dsv41IoUring> uring;
#endif
        void prealloc() {
            if (slab.size() < kDecodePreallocBytes) slab.reset(kDecodePreallocBytes, kIoPage);
            tasks.reserve(kMaxBatchExtents);
            extents.reserve(kMaxBatchExtents);
            misses.reserve(kMaxBatchExtents);
        }
        void reset() {
#ifdef DSV41_HAVE_LINUX_IO_URING
            uring.reset();
#endif
            slab.reset();
            tasks.clear(); tasks.shrink_to_fit();
            extents.clear(); extents.shrink_to_fit();
            misses.clear(); misses.shrink_to_fit();
        }
    };

    static uint64_t page_down(uint64_t v) noexcept { return v & ~(uint64_t)(kIoPage - 1); }
    static uint64_t page_up(uint64_t v) noexcept { return page_down(v + kIoPage - 1); }

    const RowSpan& find_span(uint64_t row_id) const {
        auto it = std::upper_bound(rows_.begin(), rows_.end(), row_id,
                                   [](uint64_t rid, const RowSpan& s) { return rid < s.first_row; });
        if (it == rows_.begin()) throw std::runtime_error("Fail-closed: exl3_ngram_trellis row out of range");
        --it;
        if (row_id >= it->first_row + it->rows) throw std::runtime_error("Fail-closed: exl3_ngram_trellis row out of range");
        return *it;
    }

    const uint8_t* mmap_row_ptr(uint64_t row_id) const {
        const RowSpan& sp = (rows_.size() == 1) ? rows_[0] : find_span(row_id);
        return sp.data + (row_id - sp.first_row) * row_bytes_;
    }

    void open_nvme_fds(const std::string& path, bool want_io_uring) {
        fd_buf_ = ::open(path.c_str(), O_RDONLY);
        if (fd_buf_ < 0) {
            throw std::runtime_error("Fail-closed: cannot open exl3_ngram_trellis sidecar " + path + ": " + std::strerror(errno));
        }
        fd_dir_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        use_o_direct_ = (fd_dir_ >= 0);
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (want_io_uring) {
            io_.uring = std::make_unique<Dsv41IoUring>(128);
            if (!io_.uring->valid()) io_.uring.reset();
        }
#else
        (void)want_io_uring;
#endif
    }

    template <typename HashFn>
    void gather_mmap_impl(int M, HashFn&& hash_fn, uint16_t* dst_bf16, NgramWorkerPool& pool,
                          const char* tag, std::chrono::steady_clock::time_point t0) const {
        const int nh = (int)num_heads;
        const int hd = row_dim_;
        if (M <= 16) {
            uint64_t rows[Qwen4NgramTable::kMaxHeads];
            for (int m = 0; m < M; ++m) {
                hash_fn(m, rows);
                uint16_t* out = dst_bf16 + (size_t)m * (size_t)nh * (size_t)hd;
                for (int h = 0; h < nh; ++h) decode_raw_to_bf16(mmap_row_ptr(rows[h]), h, out + (size_t)h * (size_t)hd);
            }
        } else {
            const int n_chunks = std::min(pool.size(), M);
            const int per = (M + n_chunks - 1) / n_chunks;
            pool.parallel_for(n_chunks, [&](int c) {
                const int m0 = c * per;
                const int m1 = std::min(M, m0 + per);
                uint64_t rows[Qwen4NgramTable::kMaxHeads];
                for (int m = m0; m < m1; ++m) {
                    hash_fn(m, rows);
                    uint16_t* out = dst_bf16 + (size_t)m * (size_t)nh * (size_t)hd;
                    for (int h = 0; h < nh; ++h) decode_raw_to_bf16(mmap_row_ptr(rows[h]), h, out + (size_t)h * (size_t)hd);
                }
            });
        }
        record_trace(tag, M, 0, 0, 0, t0);
    }

    template <typename HashFn>
    void gather_nvme_impl(int M, HashFn&& hash_fn, uint16_t* dst_bf16, NgramWorkerPool& pool,
                          std::chrono::steady_clock::time_point t0) const {
        const int nh = (int)num_heads;
        const size_t hd = (size_t)row_dim_;
        const uint64_t max_merge_gap = (M <= 16) ? 0ULL : 4096ULL;

        std::lock_guard<std::mutex> io_lk(io_.mu);
        io_.misses.clear();

        size_t hits = 0;
        if (M <= 16) {
            uint64_t rows[Qwen4NgramTable::kMaxHeads];
            alignas(16) uint8_t raw[kMaxRawRowBytes];
            for (int m = 0; m < M; ++m) {
                hash_fn(m, rows);
                const size_t first = (size_t)m * (size_t)nh;
                for (int h = 0; h < nh; ++h) {
                    const uint64_t rid = rows[h];
                    const size_t out_idx = first + (size_t)h;
                    if (rid >= num_rows) throw std::runtime_error("Fail-closed: exl3_ngram_trellis row out of range");
                    if (lru_.get(h, rid, raw)) {
                        decode_raw_to_bf16(raw, h, dst_bf16 + out_idx * hd);
                        ++hits;
                    } else {
                        io_.misses.push_back({row_file_off(rid), rid, (uint32_t)out_idx, (uint16_t)h});
                    }
                }
            }
        } else {
            const size_t total = (size_t)M * (size_t)nh;
            std::vector<uint64_t> all_rows(total);
            std::vector<uint8_t> is_hit(total, 0);
            std::atomic<size_t> hit_acc{0};
            const int n_chunks = std::min(pool.size(), M);
            const int per = (M + n_chunks - 1) / n_chunks;
            pool.parallel_for(n_chunks, [&](int c) {
                const int m0 = c * per;
                const int m1 = std::min(M, m0 + per);
                uint64_t rows[Qwen4NgramTable::kMaxHeads];
                alignas(16) uint8_t raw[kMaxRawRowBytes];
                size_t local_hits = 0;
                for (int m = m0; m < m1; ++m) {
                    hash_fn(m, rows);
                    const size_t first = (size_t)m * (size_t)nh;
                    for (int h = 0; h < nh; ++h) {
                        const uint64_t rid = rows[h];
                        const size_t out_idx = first + (size_t)h;
                        all_rows[out_idx] = rid;
                        if (rid < num_rows && lru_.get(h, rid, raw)) {
                            decode_raw_to_bf16(raw, h, dst_bf16 + out_idx * hd);
                            is_hit[out_idx] = 1;
                            ++local_hits;
                        }
                    }
                }
                hit_acc.fetch_add(local_hits, std::memory_order_relaxed);
            });
            hits = hit_acc.load(std::memory_order_relaxed);
            io_.misses.reserve(total - hits);
            for (size_t i = 0; i < total; ++i) {
                if (is_hit[i]) continue;
                const uint64_t rid = all_rows[i];
                if (rid >= num_rows) throw std::runtime_error("Fail-closed: exl3_ngram_trellis row out of range");
                io_.misses.push_back({row_file_off(rid), rid, (uint32_t)i, (uint16_t)(i % (size_t)nh)});
            }
        }

        const size_t n_miss = io_.misses.size();
        if (n_miss == 0) {
            record_trace("nvme-hit", M, hits, 0, 0, t0);
            return;
        }
        std::sort(io_.misses.begin(), io_.misses.end(), [](const MissRef& a, const MissRef& b) {
            if (a.file_off != b.file_off) return a.file_off < b.file_off;
            if (a.head != b.head) return a.head < b.head;
            return a.out_idx < b.out_idx;
        });

        io_.extents.clear();
        for (size_t i = 0; i < n_miss; ++i) {
            const uint64_t off = io_.misses[i].file_off;
            const uint64_t end = off + (uint64_t)row_bytes_;
            if (!io_.extents.empty()) {
                Extent& e = io_.extents.back();
                const bool share_page = off < e.io_start + e.io_len;
                const bool close_gap = (off >= e.end) && ((off - e.end) <= max_merge_gap);
                if ((share_page || close_gap) && (page_up(end) - e.io_start) <= kMaxSpanBytes) {
                    e.end = std::max(e.end, end);
                    e.io_len = (size_t)(page_up(e.end) - e.io_start);
                    ++e.count;
                    continue;
                }
            }
            const uint64_t base = page_down(off);
            io_.extents.push_back({base, end, (size_t)(page_up(end) - base), i, 1});
        }

        const size_t n_ext = io_.extents.size();
        uint64_t bytes_this_call = 0;
        const int read_fd = use_o_direct_ ? fd_dir_ : fd_buf_;
        const bool drop_cache = !use_o_direct_;

        for (size_t e0 = 0; e0 < n_ext;) {
            size_t e1 = e0, batch_bytes = 0;
            while (e1 < n_ext) {
                const size_t len = io_.extents[e1].io_len;
                if (e1 > e0 && (e1 - e0 >= kMaxBatchExtents || batch_bytes + len > kMaxBatchBytes)) break;
                batch_bytes += len;
                ++e1;
            }
            const size_t nb = e1 - e0;
            if (io_.slab.size() < batch_bytes) io_.slab.reset(batch_bytes, kIoPage);
            io_.tasks.resize(nb);
            size_t slab_off = 0;
            for (size_t j = 0; j < nb; ++j) {
                const Extent& e = io_.extents[e0 + j];
                Dsv41ReadTask& t = io_.tasks[j];
                t = {read_fd, fd_buf_, use_o_direct_, (uint32_t)kIoPage, e.io_start, e.io_len,
                     (size_t)(e.end - e.io_start), io_.slab.data() + slab_off, drop_cache};
                slab_off += e.io_len;
            }
            bytes_this_call += batch_bytes;

            bool ran_uring = false;
#ifdef DSV41_HAVE_LINUX_IO_URING
            if (io_.uring != nullptr && io_.uring->valid()) {
                std::string uerr;
                const bool ok = io_.uring->run(io_.tasks, {}, nullptr, uerr);
                if (ok) {
                    if (!uerr.empty()) { io_.uring.reset(); throw std::runtime_error(uerr); }
                    ran_uring = true;
                    io_uring_batches_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    io_.uring.reset();
                }
            }
#endif
            if (!ran_uring) {
                pread_batches_.fetch_add(1, std::memory_order_relaxed);
                if (nb == 1) dsv41_read_task(io_.tasks[0]);
                else pool.parallel_for((int)nb, [&](int j) { dsv41_read_task(io_.tasks[(size_t)j]); });
            }

            auto decode_extent = [&](size_t j) {
                const Extent& e = io_.extents[e0 + j];
                const uint8_t* buf = io_.tasks[j].dst;
                uint64_t prev_rid = UINT64_MAX;
                int prev_head = -1;
                for (size_t k = e.begin; k < e.begin + e.count; ++k) {
                    const MissRef& mr = io_.misses[k];
                    const uint8_t* raw = buf + (mr.file_off - e.io_start);
                    decode_raw_to_bf16(raw, (int)mr.head, dst_bf16 + (size_t)mr.out_idx * hd);
                    if (mr.row_id != prev_rid || (int)mr.head != prev_head) {
                        lru_.put((int)mr.head, mr.row_id, raw);
                        prev_rid = mr.row_id;
                        prev_head = (int)mr.head;
                    }
                }
            };
            if (nb <= 4) {
                for (size_t j = 0; j < nb; ++j) decode_extent(j);
            } else {
                pool.parallel_for((int)nb, [&](int j) { decode_extent((size_t)j); });
            }
            e0 = e1;
        }
        nvme_reads_.fetch_add(n_ext, std::memory_order_relaxed);
        nvme_bytes_read_.fetch_add(bytes_this_call, std::memory_order_relaxed);
        record_trace(io_uring_active() ? "io_uring" : "pread", M, hits, n_miss, n_ext, t0);
    }

    void record_trace(const char* mode, int M, size_t hits, size_t misses, size_t exts,
                      std::chrono::steady_clock::time_point t0) const noexcept {
        if (!trace_) return;
        const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - t0).count();
        total_ple_ns_.fetch_add(ns, std::memory_order_relaxed);
        const uint64_t c = total_ple_calls_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (M >= 32 || c <= 8 || (c % 32) == 0) {
            std::fprintf(stderr, "[Qwen4-EXL3-PLE] mode=%s M=%d hits=%zu misses=%zu exts=%zu ms=%.3f\n",
                         mode, M, hits, misses, exts, (double)ns * 1e-6);
        }
    }

    void add_rows(const TensorView& tv) {
        if (tv.dtype != "I16" || tv.shape.size() != 2 || tv.shape[1] != (int64_t)row_words_) {
            throw std::runtime_error("Fail-closed: exl3_ngram_trellis tensor shape/dtype mismatch");
        }
        rows_.push_back({tv.data, (uint64_t)tv.shape[0], 0, tv.file_off});
    }

    void read_i64(const std::string& name, int64_t* dst, size_t n) {
        const auto& tv = st_.get(name);
        if (tv.dtype != "I64") throw std::runtime_error("Fail-closed: exl3_ngram_trellis metadata tensor dtype mismatch: " + name);
        size_t elems = 1;
        for (int64_t d : tv.shape) elems *= (size_t)d;
        if (elems != n) throw std::runtime_error("Fail-closed: exl3_ngram_trellis metadata tensor shape mismatch: " + name);
        std::memcpy(dst, tv.data, n * 8);
    }

    std::string path_;
    SafetensorsStore st_;
    std::vector<RowSpan> rows_;
    std::vector<uint16_t> head_bias_owned_;
    std::vector<float> head_bias_f32_;
    uint64_t vocab_sizes_[Qwen4NgramTable::kMaxHeads]{};
    uint64_t offsets_[Qwen4NgramTable::kMaxHeads]{};
    uint64_t base_file_off_ = 0;
    bool contiguous_rows_ = false;
    int K_ = 0;
    int row_dim_ = 0;
    size_t row_bytes_ = 0;
    size_t row_words_ = 0;
    Qwen4NgramResidency active_residency_ = Qwen4NgramResidency::RAM;
    std::string residency_mode_label_ = "exl3-mmap";
    int fd_dir_ = -1;
    int fd_buf_ = -1;
    bool use_o_direct_ = false;
    bool trace_ = false;
    Exl3PleLruCache lru_;
    mutable IoScratch io_;
    mutable std::atomic<uint64_t> nvme_reads_{0};
    mutable std::atomic<uint64_t> nvme_bytes_read_{0};
    mutable std::atomic<uint64_t> io_uring_batches_{0};
    mutable std::atomic<uint64_t> pread_batches_{0};
    mutable std::atomic<uint64_t> total_ple_ns_{0};
    mutable std::atomic<uint64_t> total_ple_calls_{0};
};

} // namespace xe2
