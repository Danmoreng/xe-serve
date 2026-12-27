// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "platform_compat.hpp"
// Host tiers of the routed-expert cache (--moe-host-gb). Pure host code: no L0, no kernels, so a CPU test covers it.
//
//   tier 1  VRAM slots            (MoeResidency plans them)
//   tier 2  pinned host slots     (MoeHostTier: an LRU of whole experts, filled by decode misses only)
//   tier 3  the checkpoint shards (preads: O_DIRECT where the file system and the pinned memory allow it)
//
// A host slot holds one expert of one layer: every tensor of the layer in its own region of per_expert + 4 KiB bytes.
// The region start is 4 KiB aligned. O_DIRECT reads the aligned superset
// [off - skew, off - skew + align_up(skew + per_expert)) with skew = file offset % 4 KiB, then the store slides the
// expert bytes to the region start so every H2D / CPU-cold source is 4 KiB aligned regardless of per-expert size.
// Raw EXL3 slots keep the skew layout: GPU repack strips it on the copy engine.
#include "qwen4_moe_iouring_policy.hpp"
#include "qwen4_moe_tiers_raw.hpp"
#include "qwen4_moe_union.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace xe2 {

// Exact 4 KiB-aligned capacity of one tensor row region: tight over every file-offset skew in [0, 4 KiB).
inline size_t moe_row_region_bytes(size_t per_expert) {
    return per_expert == 0 ? 0 : moe_align_up(per_expert + kMoeIoAlign - 1);
}

// --moe-host-gb capped below the routed size although RAM could hold the whole mirror: names the value that removes every
// tier-3 read. host_share is the fraction of --moe-host-gb this engine receives (--pp splits it by routed bytes), so the
// value printed is the one to type on the command line. Empty = nothing to suggest.
inline std::string moe_mirror_hint(uint64_t routed_bytes, double host_share, double host_gb, uint64_t mem_avail) {
    constexpr double GiB = 1073741824.0;
    const double total = (double)routed_bytes / host_share;
    if (host_gb < 0 || (double)mem_avail < total + 4 * GiB) return "";
    char buf[256];
    std::snprintf(buf, sizeof(buf),
        "[moe-cache] hint: --moe-host-gb %.1f pins the full routed mirror (%.2f GiB) and removes all tier-3 NVMe reads "
        "(MemAvailable %.2f GiB covers it plus 4 GiB headroom)",
        std::ceil(total / GiB * 10.0) / 10.0, total / GiB, (double)mem_avail / GiB);
    return buf;
}

inline bool moe_host_lru_rollback() {
    const char* v = std::getenv("XE_MOE_HOST_LRU");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

enum class MoeIoMode { Direct, Bounce, Buffered };
inline const char* moe_io_mode_name(MoeIoMode m) {
    return m == MoeIoMode::Direct ? "direct" : m == MoeIoMode::Bounce ? "bounce" : "buffered";
}

// Where one (layer, tensor) lives in the checkpoint. Expert e starts at base_off + e * per_expert in shard file_idx.
struct MoeColdRow {
    uint32_t file_idx = 0;
    uint64_t base_off = 0;
    size_t per_expert = 0;
};

// Tier-2 index: key (layer * E + expert) -> host slot, with an intrusive LRU list used for recency ties.
// Victim selection is frequency-aware (LFU with periodic decay) unless XE_MOE_HOST_LRU=1. Slots start free (oldest first).
// A decode step pins the slots it sources from with its epoch, so a victim is never a slot a queued copy still reads.
class MoeHostTier {
public:
    MoeHostTier(int n_keys, int n_slots)
        : slot_of_key_(n_keys, -1), key_of_slot_(n_slots, -1), prev_(n_slots, -1), next_(n_slots, -1),
          pin_(n_slots, 0), hold_(n_slots, 0), freq_(n_keys, 0) {
        if (n_keys <= 0 || n_slots <= 0) throw std::invalid_argument("MoeHostTier: needs keys and slots");
        for (int s = 0; s < n_slots; ++s) push_tail(s);
    }
    void reset() {
        std::fill(slot_of_key_.begin(), slot_of_key_.end(), -1);
        std::fill(key_of_slot_.begin(), key_of_slot_.end(), -1);
        std::fill(prev_.begin(), prev_.end(), -1);
        std::fill(next_.begin(), next_.end(), -1);
        std::fill(pin_.begin(), pin_.end(), 0);
        std::fill(hold_.begin(), hold_.end(), 0);
        std::fill(freq_.begin(), freq_.end(), 0);
        freq_ops_ = 0;
        resident_ = 0;
        head_ = tail_ = -1;
        for (int s = 0; s < slots(); ++s) push_tail(s);
    }
    void note_hit(int key, uint64_t decay_interval = 65536) {
        uint16_t& f = freq_.at((size_t)key);
        if (f < 65000u) ++f;
        if (++freq_ops_ >= decay_interval) {
            freq_ops_ = 0;
            for (uint16_t& x : freq_) x >>= 1;
        }
    }
    uint16_t hit_freq(int key) const { return freq_.at((size_t)key); }
    void seed_freq(int key, uint16_t f) { freq_.at((size_t)key) = f > 65000u ? 65000u : f; }
    const std::vector<uint16_t>& freq_table() const { return freq_; }
    // Frequency-aware victim selection:
    //  1) Always prefers ANY unpinned/unheld free (unmapped) slot first (O(1) when evict_key pushes to head_).
    //  2) Else inspects the oldest `scan_k` unpinned/unheld mapped LRU slots using `ext_freq` (or own `freq_`)
    //     and evicts the lowest-frequency key (ties broken by oldest), provided its freq <= max_victim_freq.
    int take_victim_lfu(uint64_t epoch, int scan_k = 8, int* out_evicted_key = nullptr,
                        const std::vector<uint16_t>* ext_freq = nullptr, uint16_t max_victim_freq = 65535u) {
        if (out_evicted_key) *out_evicted_key = -1;
        if (resident_ < slots()) {
            for (int s = head_; s >= 0; s = next_[s]) {
                if (pin_[s] == epoch || hold_[s] > 0) continue;
                if (key_of_slot_[s] < 0) return s;
            }
        }
        const auto& ftab = ext_freq ? *ext_freq : freq_;
        int best_s = -1;
        uint16_t best_f = 65535u;
        int seen = 0;
        for (int s = head_; s >= 0; s = next_[s]) {
            if (pin_[s] == epoch || hold_[s] > 0) continue;
            const int k = key_of_slot_[s];
            if (k < 0) return s;
            const uint16_t f = ftab[(size_t)k];
            if (best_s < 0 || f < best_f) {
                best_s = s;
                best_f = f;
                if (best_f == 0u) break;
            }
            if (++seen >= scan_k) break;
        }
        if (best_s < 0 || best_f > max_victim_freq) return -1;
        const int ek = key_of_slot_[best_s];
        if (out_evicted_key) *out_evicted_key = ek;
        slot_of_key_[ek] = -1;
        key_of_slot_[best_s] = -1;
        --resident_;
        return best_s;
    }
    // Unmap a specific key currently resident in this tier (used for strict exclusive L1<->L2 swaps).
    // Moves the newly free slot to head_ so future victim selection reuses holes in O(1) once unpinned.
    int evict_key(int key) {
        const int s = slot_of_key_.at(key);
        if (s < 0) return -1;
        slot_of_key_[key] = -1;
        key_of_slot_[s] = -1;
        --resident_;
        unlink(s);
        push_head(s);
        return s;
    }
    int slots() const { return (int)key_of_slot_.size(); }
    int lookup(int key) const { return slot_of_key_.at(key); }
    int key_of(int slot) const { return key_of_slot_.at(slot); }
    void touch(int slot) { unlink(slot); push_tail(slot); }
    void pin(int slot, uint64_t epoch) { pin_.at(slot) = epoch; }
    void acquire_hold(int slot) { ++hold_.at(slot); }
    void release_hold(int slot) {
        uint32_t& h = hold_.at(slot);
        if (h == 0) throw std::logic_error("MoeHostTier::release_hold: hold underflow");
        --h;
    }
    bool busy(int slot, uint64_t epoch) const { return pin_.at(slot) == epoch || hold_.at(slot) > 0; }
    uint32_t hold_count(int slot) const { return hold_.at(slot); }
    // Oldest slot not pinned by `epoch` and not externally held; its previous key is unmapped. -1 when every slot is pinned/held.
    int take_victim(uint64_t epoch) {
        for (int s = head_; s >= 0; s = next_[s]) {
            if (pin_[s] == epoch || hold_[s] > 0) continue;
            if (key_of_slot_[s] >= 0) { slot_of_key_[key_of_slot_[s]] = -1; key_of_slot_[s] = -1; --resident_; }
            return s;
        }
        return -1;
    }
    // Exclusive-aware victim selection for an L2 host tier smaller than the L1 VRAM tier:
    // 1. Free slot (unmapped) first.
    // 2. If more than `keep_dup` host slots are redundant copies already resident in L1 (`in_l1(key)`),
    //    evict the NEWEST redundant copy (tail -> head) so older L1 entries survive in L2 until L1 evicts them.
    // 3. Otherwise evict the lowest-frequency exclusive L2 entry (LFU, ties broken by oldest) so a
    //    returning hot expert is not flushed by a one-hit scan. Union residency uses this path.
    template <class InL1Pred>
    int take_victim_exclusive(uint64_t epoch, int keep_dup, InL1Pred&& in_l1) {
        for (int s = head_; s >= 0; s = next_[s]) {
            if (pin_[s] == epoch || hold_[s] > 0) continue;
            if (key_of_slot_[s] < 0) return s;
        }
        int dup_count = 0;
        int newest_dup = -1;
        for (int s = tail_; s >= 0; s = prev_[s]) {
            const int k = key_of_slot_[s];
            if (k >= 0 && in_l1(k)) {
                ++dup_count;
                if (newest_dup < 0 && pin_[s] != epoch && hold_[s] == 0) newest_dup = s;
            }
        }
        if (dup_count > keep_dup && newest_dup >= 0) {
            const int k = key_of_slot_[newest_dup];
            slot_of_key_[k] = -1;
            key_of_slot_[newest_dup] = -1;
            --resident_;
            return newest_dup;
        }
        if (moe_host_lru_rollback()) return take_victim(epoch);
        return take_victim_lfu(epoch, slots());
    }
    void assign(int slot, int key) {
        if (key_of_slot_.at(slot) >= 0 || slot_of_key_.at(key) >= 0) throw std::logic_error("MoeHostTier::assign: slot or key already mapped");
        key_of_slot_[slot] = key;
        slot_of_key_[key] = slot;
        ++resident_;
        touch(slot);
    }
    int resident() const { return resident_; }
    int free_count() const { return slots() - resident_; }
    int unheld_free() const {
        int n = 0;
        for (int s = 0; s < slots(); ++s) n += key_of_slot_[s] < 0 && hold_[s] == 0;
        return n;
    }
    int take_free() {
        if (resident_ >= slots()) return -1;
        for (int s = head_; s >= 0; s = next_[s]) {
            if (key_of_slot_[s] < 0 && hold_[s] == 0) return s;
        }
        return -1;
    }
    int take_free_unpinned(uint64_t epoch) const {
        if (resident_ >= slots()) return -1;
        for (int s = head_; s >= 0; s = next_[s]) {
            if (pin_[s] == epoch || hold_[s] > 0) continue;
            if (key_of_slot_[s] < 0) return s;
        }
        return -1;
    }
    // bijection + list covers every slot exactly once
    void check_invariants() const {
        int n = 0, last = -1;
        for (int s = head_; s >= 0; s = next_[s]) { if (prev_[s] != last) throw std::logic_error("MoeHostTier: broken prev link"); last = s; ++n; }
        if (n != slots() || last != tail_) throw std::logic_error("MoeHostTier: list does not cover every slot");
        for (int s = 0; s < slots(); ++s) {
            const int k = key_of_slot_[s];
            if (k >= 0 && slot_of_key_[k] != s) throw std::logic_error("MoeHostTier: key/slot maps disagree");
        }
        for (int k = 0; k < (int)slot_of_key_.size(); ++k) {
            const int s = slot_of_key_[k];
            if (s >= 0 && key_of_slot_[s] != k) throw std::logic_error("MoeHostTier: slot/key maps disagree");
        }
        int resident = 0;
        for (int k : key_of_slot_) resident += k >= 0;
        if (resident != resident_) throw std::logic_error("MoeHostTier: resident count disagrees with the key map");
    }

private:
    std::vector<int> slot_of_key_, key_of_slot_, prev_, next_;
    std::vector<uint64_t> pin_;
    std::vector<uint32_t> hold_;
    std::vector<uint16_t> freq_;
    uint64_t freq_ops_ = 0;
    int resident_ = 0;
    int head_ = -1, tail_ = -1;
    void unlink(int s) {
        if (prev_[s] >= 0) next_[prev_[s]] = next_[s]; else head_ = next_[s];
        if (next_[s] >= 0) prev_[next_[s]] = prev_[s]; else tail_ = prev_[s];
        prev_[s] = next_[s] = -1;
    }
    void push_head(int s) {
        prev_[s] = -1; next_[s] = head_;
        if (head_ >= 0) prev_[head_] = s; else tail_ = s;
        head_ = s;
    }
    void push_tail(int s) {
        prev_[s] = tail_; next_[s] = -1;
        if (tail_ >= 0) next_[tail_] = s; else head_ = s;
        tail_ = s;
    }
};

// Reads exact `nbytes` starting at `file_off` into 4 KiB-aligned `aligned_buf` (capacity
// `aligned_buf_cap >= moe_row_region_bytes(nbytes)`). O_DIRECT reads use the aligned superset, so the requested bytes
// normally live at aligned_buf + (file_off % 4 KiB); a buffered fallback reads them at aligned_buf + 0.
inline void moe_pread_range_exact(int fd_dir, int fd_buf, uint64_t file_off, size_t nbytes,
                                  uint8_t* aligned_buf, size_t aligned_buf_cap,
                                  size_t& out_skew, bool& direct_ok) {
    out_skew = 0;
    if (nbytes == 0) return;
    if (aligned_buf == nullptr || aligned_buf_cap < moe_row_region_bytes(nbytes)) {
        throw std::invalid_argument("moe_pread_range_exact: aligned buffer is too small");
    }
    const size_t skew0 = (size_t)(file_off % kMoeIoAlign);
    const size_t min_bytes = skew0 + nbytes;
    const size_t len = moe_align_up(min_bytes);
    const uint64_t base = file_off - skew0;

    auto buffered_exact = [&](uint64_t off, uint8_t* dst, size_t bytes) {
        const int fd = fd_buf >= 0 ? fd_buf : fd_dir;
        if (fd < 0) throw std::runtime_error("moe_pread_range_exact: no buffered file descriptor");
        size_t pos = 0;
        while (pos < bytes) {
            const ssize_t n = ::pread(fd, dst + pos, bytes - pos, (off_t)(off + pos));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
            }
            if (n == 0) break;
            pos += (size_t)n;
        }
        if (pos < bytes) throw std::runtime_error("short pread: got " + std::to_string(pos) + " of " + std::to_string(bytes) + " bytes");
        if (bytes != 0) ::posix_fadvise(fd, (off_t)off, (off_t)bytes, POSIX_FADV_DONTNEED);
    };

    if (!direct_ok || fd_dir < 0) {
        if (fd_buf < 0) throw std::runtime_error("moe_pread_range_exact: no buffered file descriptor");
        buffered_exact(file_off, aligned_buf, nbytes);
        return;
    }

    out_skew = skew0;
    size_t got = 0;
    bool fallback_buf = false;
    while (got < min_bytes) {
        if (got > 0 && ((got % kMoeIoAlign) != 0 || ((len - got) % kMoeIoAlign) != 0)) {
            if (fd_buf < 0) break;
            fallback_buf = true;
            break;
        }
        const ssize_t n = ::pread(fd_dir, aligned_buf + got, len - got, (off_t)(base + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EFAULT && fd_buf >= 0) {
                direct_ok = false;   // e.g. host memory the driver did not import: use the buffered fd permanently
                buffered_exact(file_off, aligned_buf, nbytes);
                out_skew = 0;
                return;
            }
            if (errno == EINVAL && fd_buf >= 0) {   // final partial block at EOF (or a driver alignment refusal)
                fallback_buf = true;
                break;
            }
            throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    if (fallback_buf) {
        const size_t start_pos = std::max(got, skew0);
        size_t pos = start_pos;
        while (pos < min_bytes) {
            const ssize_t n = ::pread(fd_buf, aligned_buf + pos, min_bytes - pos, (off_t)(base + pos));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
            }
            if (n == 0) break;
            pos += (size_t)n;
        }
        if (pos > start_pos) ::posix_fadvise(fd_buf, (off_t)(base + start_pos), (off_t)(pos - start_pos), POSIX_FADV_DONTNEED);
        got = pos;
    }
    if (got < min_bytes) throw std::runtime_error("short pread: got " + std::to_string(got) + " of " + std::to_string(min_bytes) + " bytes");
}

struct MoeTierStats {
    uint64_t t2_hits = 0, t2_admits = 0, t3_reads = 0, t3_bytes = 0;   // tier-2 hits/admissions; experts read from tier 3
    double   t3_ms = 0.0;                                              // host wall time inside tier-3 reads
};

// Prepared tier-3 I/O of one decode step or prefill wave. `jobs` is flat; [job_begin[i], job_end[i]) is expert i's
// slice (empty for a tier-2 hit). The plan must outlive every start_*_io until finish_io()/drain_io_noexcept().
struct MoeIoPlan {
    std::vector<MoePreadPool::Job> jobs;
    std::vector<size_t> job_begin, job_end;
    std::vector<uint8_t> ready;   // 1 = bytes already valid (tier-2 hit), 0 = tier-3 read required
    size_t n_t3 = 0;
    size_t n_admitted = 0;        // prefill: tier-3 misses admitted into free tier-2 slots
    bool uses_ring = false;       // prefill: true if at least one tier-3 job writes into the bounce ring
    bool host_mutated = false;    // true if host_ tier-2 mappings were modified
    void clear() {
        jobs.clear();
        job_begin.clear();
        job_end.clear();
        ready.clear();
        n_t3 = 0;
        n_admitted = 0;
        uses_ring = false;
        host_mutated = false;
    }
};

// Tier 2 + tier 3 for every model layer. Not thread safe: one engine thread calls it.
class MoeTierStore {
public:
    using AllocHost = std::function<uint8_t*(size_t bytes)>;   // pinned host allocation, 4 KiB aligned, lives for the process
    using FreeHost = std::function<void(uint8_t* ptr, size_t bytes)>;

    // cold[l][t]: checkpoint rows of model layer l. probe_expect: the mapped bytes of expert 0 of cold[0][0] (content check
    // for the I/O probe). force_mode: "direct"|"bounce"|"buffered" skips the probe (tests, debugging); null/empty = probe.
    MoeTierStore(int E, std::vector<std::vector<MoeColdRow>> cold, const std::vector<std::string>& shard_paths,
                 int host_slots, int ring_slots, const AllocHost& alloc, const uint8_t* probe_expect,
                 int threads = 8, const char* force_mode = nullptr,
                 const AllocHost& alloc_imported = nullptr, const FreeHost& free_imported = nullptr,
                 std::vector<std::vector<size_t>> packed_sub_off = {},
                 bool use_io_uring = true, bool avoid_direct_to_gpu_host = false,
                 std::vector<std::vector<MoeRawExpert>> raw_experts = {})
        : E_(E), cold_(std::move(cold)), packed_sub_off_(std::move(packed_sub_off)),
          raw_experts_(std::move(raw_experts)),
          host_(E * (int)cold_.size(), host_slots), ring_slots_(ring_slots), pool_(threads),
          uring_(MoeIoUringBackend::kDefaultQd, use_io_uring),
          free_imported_(free_imported), avoid_direct_to_gpu_host_(avoid_direct_to_gpu_host) {
        try {
        if (E_ <= 0 || cold_.empty() || ring_slots_ < 2 || ring_slots_ % 2 != 0) throw std::invalid_argument("MoeTierStore: bad geometry");
        size_t max_slot = 0;
        roff_.resize(cold_.size());
        if (!raw_experts_.empty()) {
            max_slot = moe_raw_validate_and_max_slot(raw_experts_, cold_.size(), E_, !packed_sub_off_.empty(), kMoeIoAlign);
            for (size_t l = 0; l < cold_.size(); ++l) roff_[l].push_back(0);
        } else if (!packed_sub_off_.empty()) {
            if (packed_sub_off_.size() != cold_.size()) throw std::invalid_argument("MoeTierStore: packed_sub_off layer count mismatch");
            for (size_t l = 0; l < cold_.size(); ++l) {
                if (cold_[l].size() != 1 || cold_[l][0].per_expert == 0) {
                    throw std::invalid_argument("MoeTierStore: packed mode needs 1 non-empty cold record per layer");
                }
                if ((cold_[l][0].base_off % kMoeIoAlign) != 0 || (cold_[l][0].per_expert % kMoeIoAlign) != 0) {
                    throw std::invalid_argument("MoeTierStore: packed record must be 4 KiB aligned");
                }
                if (packed_sub_off_[l].empty()) {
                    throw std::invalid_argument("MoeTierStore: empty packed_sub_off for layer");
                }
                for (size_t so : packed_sub_off_[l]) {
                    if (so >= cold_[l][0].per_expert) throw std::invalid_argument("MoeTierStore: packed sub-offset out of bounds");
                }
                roff_[l].push_back(0);
                max_slot = std::max(max_slot, cold_[l][0].per_expert);
            }
        } else {
            for (size_t l = 0; l < cold_.size(); ++l) {
                size_t off = 0;
                for (const auto& row : cold_[l]) {
                    if (row.per_expert == 0) throw std::invalid_argument("MoeTierStore: zero-byte cold row");
                    roff_[l].push_back(off);
                    off += moe_row_region_bytes(row.per_expert);
                }
                max_slot = std::max(max_slot, off);
            }
        }
        slot_bytes_ = moe_align_up(max_slot);
        chunk_slots_ = moe_host_chunk_slots(slot_bytes_, kChunk, kMoeMaxHostChunkBytes);
        for (const auto& path : shard_paths) {
            const int fb = ::open(path.c_str(), O_RDONLY);
            if (fb < 0) throw std::runtime_error("MoeTierStore: cannot open " + path + ": " + std::strerror(errno));
            try { fd_buf_.push_back(fb); } catch (...) { ::close(fb); throw; }
            const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);   // -1 on tmpfs and some FUSE mounts
            try { fd_dir_.push_back(fd); } catch (...) { if (fd >= 0) ::close(fd); throw; }
        }
        for (const auto& l : cold_) for (const auto& row : l) if (row.file_idx >= fd_buf_.size()) throw std::invalid_argument("MoeTierStore: row names an unknown shard");
        if (!raw_experts_.empty()) moe_raw_check_shards(raw_experts_, fd_buf_.size());
        // Host slots in <= 2 GiB chunks (at most chunk_slots_ slots each), then the bounce ring.
        const std::vector<int> chunk_plan = moe_plan_host_chunks(host_slots, slot_bytes_, chunk_slots_, kMoeMaxHostChunkBytes);
        if (alloc_imported) {
            bool imported_failed = false;
            for (int n : chunk_plan) {
                const size_t sz = (size_t)n * slot_bytes_;
                uint8_t* p = alloc_imported(sz);
                if (p == nullptr) { imported_failed = true; break; }
                try { imported_bufs_.push_back({p, sz}); } catch (...) {
                    if (free_imported_) free_imported_(p, sz);
                    throw;
                }
                chunks_.push_back(p);
            }
            if (!imported_failed) {
                const size_t sz = (size_t)ring_slots_ * slot_bytes_;
                uint8_t* p = alloc_imported(sz);
                if (p == nullptr) {
                    imported_failed = true;
                } else {
                    try { imported_bufs_.push_back({p, sz}); } catch (...) {
                        if (free_imported_) free_imported_(p, sz);
                        throw;
                    }
                    ring_ = p;
                }
            }
            if (imported_failed) {
                for (const auto& b : imported_bufs_) if (free_imported_) free_imported_(b.first, b.second);
                imported_bufs_.clear();
                chunks_.clear();
                ring_ = nullptr;
            } else {
                using_imported_host_ = true;
            }
        }
        if (!using_imported_host_) {
            for (int n : chunk_plan) chunks_.push_back(alloc((size_t)n * slot_bytes_));
            ring_ = alloc((size_t)ring_slots_ * slot_bytes_);
        }
        {
            std::vector<std::pair<uint8_t*, size_t>> bufs;
            for (size_t idx = 0; idx < chunk_plan.size(); ++idx) bufs.push_back({chunks_[idx], (size_t)chunk_plan[idx] * slot_bytes_});
            bufs.push_back({ring_, (size_t)ring_slots_ * slot_bytes_});
            const int nw = std::max(1, std::min(threads, (int)bufs.size()));
            std::atomic<size_t> next_buf{0};
            std::vector<std::jthread> prefault_threads;
            prefault_threads.reserve((size_t)nw);
            for (int w = 0; w < nw; ++w) {
                prefault_threads.emplace_back([&] {
                    for (;;) {
                        const size_t i = next_buf.fetch_add(1);
                        if (i >= bufs.size()) return;
                        uint8_t* p = bufs[i].first;
                        const size_t len = bufs[i].second;
                        for (size_t off = 0; off < len; off += kMoeIoAlign) p[off] = 0;
                    }
                });
            }
            for (auto& t : prefault_threads) t.join();
        }
        choose_mode(probe_expect, force_mode);
        } catch (...) {
            for (const auto& b : imported_bufs_) {
                try { if (free_imported_) free_imported_(b.first, b.second); } catch (...) {}
            }
            imported_bufs_.clear();
            for (int fd : fd_buf_) ::close(fd);
            for (int fd : fd_dir_) if (fd >= 0) ::close(fd);
            throw;
        }
    }
    ~MoeTierStore() {
        drain_io_noexcept();
        backfill_.reset();   // its workers write into the host slots
        for (const auto& b : imported_bufs_) {
            try { if (free_imported_) free_imported_(b.first, b.second); } catch (...) {}
        }
        imported_bufs_.clear();
        for (int fd : fd_buf_) ::close(fd);
        for (int fd : fd_dir_) if (fd >= 0) ::close(fd);
    }
    MoeTierStore(const MoeTierStore&) = delete;
    MoeTierStore& operator=(const MoeTierStore&) = delete;

    MoeIoMode mode() const { return mode_; }
    const std::string& mode_note() const { return note_; }
    size_t slot_bytes() const { return slot_bytes_; }
    int chunk_slots() const { return chunk_slots_; }
    size_t chunk_count() const { return chunks_.size(); }
    bool using_imported_host() const { return using_imported_host_; }
    bool io_uring_active() const noexcept { return uring_.active(); }
    uint64_t io_uring_batches() const noexcept { return uring_.batches(); }
    uint64_t io_uring_fallbacks() const noexcept { return uring_.fallbacks(); }
    size_t io_uring_peak_inflight() const noexcept { return uring_.peak_inflight(); }
    void force_disable_io_uring() noexcept { uring_.force_disable(); }
    int host_slots() const { return host_.slots(); }
    int evict_host_key(int key) { return (key >= 0 && key < E_ * (int)cold_.size()) ? host_.evict_key(key) : -1; }
    void fill_read_jobs(int layer, int e, uint8_t* base, std::vector<MoeReadJobDesc>& jobs) const { add_jobs(jobs, layer, e, base); }
    template <class InL1Pred>
    bool prepare_demote(int layer, int key, InL1Pred&& in_l1, const uint8_t** out, int& out_slot) {
        out_slot = -1;
        if (key < 0 || key >= E_ * (int)cold_.size() || host_.lookup(key) >= 0) return false;
        const int s = host_.take_victim_exclusive(epoch_, 0, in_l1);
        if (s < 0) return false;
        host_.assign(s, key); host_.acquire_hold(s);
        fill_out(layer, key % E_, slot_base(s), out);
        out_slot = s; return true;
    }
    void finish_demote_hold(int slot) { if (slot >= 0) host_.release_hold(slot); }
    template <class InL1Pred>
    size_t ingest_pre_cold_batch(int layer, const int* experts, int n, const MoePreColdStage& stg, InL1Pred&& in_l1) {
        if (stg.target_layer != layer || stg.experts.empty()) return 0;
        ++epoch_;
        for (int i = 0; i < n; ++i) { const int s = host_.lookup(layer * E_ + experts[i]); if (s >= 0) host_.pin(s, epoch_); }
        size_t hits = 0;
        for (size_t pi = 0; pi < stg.experts.size(); ++pi) {
            const int e = stg.experts[pi];
            const int key = layer * E_ + e;
            if (std::find(experts, experts + n, e) == experts + n || host_.lookup(key) >= 0 ||
                (backfill_ && backfill_->pending(key))) continue;
            const int s = host_.take_victim_exclusive(epoch_, 0, in_l1);
            if (s < 0) break;
            compact_slot_tensors(layer, e, stg.slot_ptrs[pi]);
            std::memcpy(slot_base(s), stg.slot_ptrs[pi], slot_bytes_);
            host_.assign(s, key); host_.pin(s, epoch_); ++hits;
        }
        return hits;
    }
    int tensors(int layer) const {
        if (!raw_experts_.empty()) return 1; // caller receives the 4 KiB-aligned raw slot base pointer
        return !packed_sub_off_.empty() ? (int)packed_sub_off_.at(layer).size() : (int)cold_.at(layer).size();
    }
    bool is_raw_mode() const noexcept { return !raw_experts_.empty(); }
    const MoeRawExpert& raw_expert(int layer, int e) const { return raw_experts_.at(layer).at((size_t)e); }
    const MoeHostTier& host() const { return host_; }
    const MoeTierStats& stats_decode() const { return dec_; }
    const MoeTierStats& stats_prefill() const { return pre_; }
    int free_slots() const { return host_.free_count(); }
    uint16_t host_hit_freq(int key) const { return (key >= 0 && key < E_ * (int)cold_.size()) ? host_.hit_freq(key) : 0; }
    void host_note_hit(int key) { if (key >= 0 && key < E_ * (int)cold_.size()) host_.note_hit(key, 65536); }
    int layer_resident(int layer) const {
        int n = 0;
        const int base = layer * E_;
        for (int e = 0; e < E_; ++e) n += host_.lookup(base + e) >= 0;
        return n;
    }
    void reset() {
        drain_io_noexcept();
        if (backfill_) backfill_->clear_noexcept();
        host_.reset();
        epoch_ = 0;
    }

    // Pins a resident Tier-2 host slot for asynchronous CPU cold-expert reads so concurrent
    // prepare_decode() calls cannot evict it until release_tier2_hold(out_slot) is called.
    // Returns false (without mutating Tier-2) when (layer, expert) is not resident in Tier-2.
    bool try_acquire_tier2(int layer, int expert, const uint8_t** out, int& out_slot) {
        const int s = host_.lookup(layer * E_ + expert);
        if (s < 0) {
            out_slot = -1;
            return false;
        }
        host_.touch(s);
        host_.acquire_hold(s);
        fill_out(layer, expert, slot_base(s), out);
        out_slot = s;
        return true;
    }

    void release_tier2_hold(int slot) {
        if (slot >= 0) host_.release_hold(slot);
    }

    // Decode prepare: tier-2 hits are valid immediately (`ready[i] = 1`); misses take unpinned victims and their jobs
    // are ready to run as one slice or expert-by-expert. Pinned slots are never victims, so copies queued next stay valid.
    // count_hits: decode passes true (durable host LFU hits); verify / draft passes false so rejected rows never inflate
    // the host frequency table. Reject-proof speculative admission: a verify/draft miss only takes a genuinely free
    // unpinned host slot (0 accepted hits) or displaces a strictly colder accepted entry; when neither exists it
    // streams through the bounce ring (io.uses_ring) and never evicts a mapped RAM resident.
    void prepare_decode(int layer, const int* experts, int n, const uint8_t** out, MoeIoPlan& io, bool count_hits = true) {
        prepare_decode_ex(layer, experts, n, out, io, count_hits, false, [](int) { return false; });
    }
    template <class InL1Pred>
    void prepare_decode_ex(int layer, const int* experts, int n, const uint8_t** out, MoeIoPlan& io, bool count_hits,
                           bool exclusive, InL1Pred&& in_l1) {
        const int T = tensors(layer);
        io.clear();
        io.job_begin.assign((size_t)n, 0);
        io.job_end.assign((size_t)n, 0);
        io.ready.assign((size_t)n, 0);
        ++epoch_;
        std::vector<int> miss;
        std::vector<int> hs((size_t)n, -1);
        std::vector<uint8_t*> ring_bases((size_t)n, nullptr);
        for (int i = 0; i < n; ++i) {
            const int key = layer * E_ + experts[i];
            const int s = host_.lookup(key);
            if (s >= 0) {
                host_.touch(s);
                host_.pin(s, epoch_);
                if (count_hits) host_.note_hit(key, 65536);
                hs[(size_t)i] = s;
                io.ready[(size_t)i] = 1;
                ++dec_.t2_hits;
            } else {
                miss.push_back(i);
            }
        }
        size_t ring_used = 0;
        try {
            for (int i : miss) {
                const int key = layer * E_ + experts[i];
                int s = -1;
                if (count_hits) {
                    s = exclusive ? host_.take_victim_exclusive(epoch_, 0, in_l1)
                                  : host_.take_victim_lfu(epoch_, host_.slots());
                    if (s < 0 && backfill_ && (s = backfill_->cancel_newest()) >= 0) host_.release_hold(s);
                    if (s < 0) throw std::runtime_error("Fail-closed: every tier-2 host slot is pinned by this decode step");
                } else {
                    const uint16_t f = host_.hit_freq(key);
                    if (f == 0) {
                        s = host_.take_free_unpinned(epoch_);   // reject-proof: never evict a mapped resident
                    } else {
                        s = host_.take_victim_lfu(epoch_, host_.slots(), nullptr, nullptr, (uint16_t)(f - 1));
                    }
                    if (s < 0) {
                        // Reject-proof overflow: stream this speculative expert through the bounce ring. Tier 2 is
                        // untouched (no hot resident evicted, no mapping for a possibly rejected draft row).
                        if (ring_ == nullptr || ring_used >= (size_t)ring_slots_) {
                            throw std::runtime_error("Fail-closed: reject-proof tier-2 admission has no free host slot, "
                                                     "colder victim, or ring slot (ring=" + std::to_string(ring_slots_) + ")");
                        }
                        uint8_t* rb = ring_ + ring_used++ * slot_bytes_;
                        io.job_begin[(size_t)i] = io.jobs.size();
                        add_jobs(io.jobs, layer, experts[i], rb);
                        io.job_end[(size_t)i] = io.jobs.size();
                        io.uses_ring = true;
                        ring_bases[(size_t)i] = rb;
                        ++io.n_t3;
                        continue;
                    }
                }
                io.host_mutated = true;   // take_victim may already have evicted a mapping
                io.job_begin[(size_t)i] = io.jobs.size();
                add_jobs(io.jobs, layer, experts[i], slot_base(s));
                io.job_end[(size_t)i] = io.jobs.size();
                host_.assign(s, key);
                host_.pin(s, epoch_);
                if (count_hits) host_.note_hit(key, 65536);
                hs[(size_t)i] = s;
                ++io.n_t3;
            }
            for (int i = 0; i < n; ++i) {
                uint8_t* base = ring_bases[(size_t)i] ? ring_bases[(size_t)i] : slot_base(hs[(size_t)i]);
                fill_out(layer, experts[i], base, out + (size_t)i * T);
            }
        } catch (...) {
            if (io.host_mutated) { host_.reset(); epoch_ = 0; }
            io.clear();
            throw;
        }
    }

    // Prefill prepare: tier-2 hits are sources as they are. Admitted misses with a free tier-2 slot read directly into
    // that slot; other misses use ring half `half` and never enter tier 2.
    void prepare_prefill(int layer, const int* experts, int n, int half, const uint8_t** out, MoeIoPlan& io,
                         const uint8_t* admit_to_t2 = nullptr) {
        const int T = tensors(layer);
        const int half_slots = ring_slots_ / 2;
        io.clear();
        io.job_begin.assign((size_t)n, 0);
        io.job_end.assign((size_t)n, 0);
        io.ready.assign((size_t)n, 0);
        int used = 0;
        std::vector<uint8_t*> base((size_t)n, nullptr);
        try {
            for (int i = 0; i < n; ++i) {
                const int key = layer * E_ + experts[i];
                const int s = host_.lookup(key);
                if (s >= 0) {
                    base[(size_t)i] = slot_base(s);
                    io.ready[(size_t)i] = 1;
                    ++pre_.t2_hits;
                    continue;
                }
                if (admit_to_t2 != nullptr && admit_to_t2[i] != 0) {
                    const int fs = host_.take_free();
                    if (fs >= 0) {
                        io.job_begin[(size_t)i] = io.jobs.size();
                        add_jobs(io.jobs, layer, experts[i], slot_base(fs));   // before assign: bad_alloc leaves tier 2 untouched
                        io.job_end[(size_t)i] = io.jobs.size();
                        host_.assign(fs, key);
                        io.host_mutated = true;
                        base[(size_t)i] = slot_base(fs);
                        ++io.n_admitted;
                        ++pre_.t2_admits;
                        ++io.n_t3;
                        continue;
                    }
                }
                if (used >= half_slots) throw std::runtime_error("Fail-closed: prefill wave has more tier-3 misses than a bounce-ring half holds");
                base[(size_t)i] = ring_ + (size_t)(half * half_slots + used++) * slot_bytes_;
                io.job_begin[(size_t)i] = io.jobs.size();
                add_jobs(io.jobs, layer, experts[i], base[(size_t)i]);
                io.job_end[(size_t)i] = io.jobs.size();
                io.uses_ring = true;
                ++io.n_t3;
            }
            for (int i = 0; i < n; ++i) fill_out(layer, experts[i], base[(size_t)i], out + (size_t)i * T);
        } catch (...) {
            if (io.host_mutated) { host_.reset(); epoch_ = 0; }
            io.clear();
            throw;
        }
    }

    // Async pre-staging from a hot-expert ranking: queues tier-3 reads of `keys` (layer * E + expert, hottest first) into
    // free tier-2 slots, skipping keys already in tier 2, until no slot is free. The hottest key lands at the LRU tail.
    // Tier 2 maps the slots at once, so the caller must finish_io() before anything reads tier 2 (the engine finishes
    // before its first forward call). `io` must outlive the reads. Returns the experts queued.
    size_t start_prestage(std::span<const int32_t> keys, MoeIoPlan& io) {
        if (io_pending_) throw std::logic_error("MoeTierStore::start_prestage: tier-3 I/O already pending");
        io.clear();
        std::vector<int32_t> pick;
        const int64_t n_keys = (int64_t)E_ * (int64_t)cold_.size();
        for (int32_t key : keys) {
            if ((int)pick.size() >= host_.free_count()) break;
            if (key < 0 || key >= n_keys) throw std::invalid_argument("MoeTierStore::start_prestage: key " + std::to_string(key) + " out of range");
            if (host_.lookup(key) < 0) pick.push_back(key);
        }
        try {
            for (size_t i = pick.size(); i-- > 0;) {
                const int s = host_.take_free();
                if (s < 0) throw std::logic_error("MoeTierStore::start_prestage: free slot count disagrees with the free list");
                io.host_mutated = true;
                io.job_begin.push_back(io.jobs.size());
                add_jobs(io.jobs, pick[i] / E_, pick[i] % E_, slot_base(s));
                io.job_end.push_back(io.jobs.size());
                io.ready.push_back(0);
                host_.assign(s, pick[i]);
                ++io.n_t3;
            }
            start_io_slice(io, 0, (int)io.ready.size(), pst_);
        } catch (...) {
            if (io.host_mutated) { host_.reset(); epoch_ = 0; }
            io.clear();
            throw;
        }
        return pick.size();
    }
    const MoeTierStats& stats_prestage() const { return pst_; }

    bool start_decode_io(const MoeIoPlan& io, int first, int last) { return start_io_slice(io, first, last, dec_); }
    bool start_prefill_io(const MoeIoPlan& io, int first, int last) { return start_io_slice(io, first, last, pre_); }
    void finish_io() {
        if (!io_pending_) return;
        MoeTierStats* st = pending_st_;
        const size_t experts = pending_experts_;
        const size_t bytes = pending_bytes_;
        const auto t0 = pending_t0_;
        if (backfill_) backfill_->set_demand(false);
        try {
            if (io_using_uring_) uring_.wait(); else pool_.wait();
            compact_completed_jobs(pending_jobs_, pending_njobs_);
        } catch (...) {
            io_pending_ = false; io_using_uring_ = false; pending_st_ = nullptr; pending_experts_ = 0; pending_bytes_ = 0;
            pending_jobs_ = nullptr; pending_njobs_ = 0;
            throw;
        }
        if (st != nullptr) {
            st->t3_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            st->t3_reads += experts; st->t3_bytes += bytes;
        }
        io_pending_ = false; io_using_uring_ = false; pending_st_ = nullptr; pending_experts_ = 0; pending_bytes_ = 0;
        pending_jobs_ = nullptr; pending_njobs_ = 0;
    }
    // Union residency (qwen4_moe_union.hpp): asynchronous tier-3 reads that keep tier 2 the complement of VRAM.
    void enable_backfill(int threads) { if (!backfill_) backfill_ = std::make_unique<MoeBackfill>(threads); }
    MoeBackfill* backfill() const { return backfill_.get(); }
    uint64_t epoch() const { return epoch_; }
    void reset_stats() { dec_ = pre_ = pst_ = MoeTierStats{}; }
    // Maps every finished read. Rethrows a worker's I/O error; the caller rolls the cache back.
    void backfill_commit() {
        if (backfill_) backfill_->reap(
            [&](int key, int slot) {
                compact_slot_tensors(key / E_, key % E_, slot_base(slot));
                host_.release_hold(slot);
                host_.assign(slot, key);
            },
            [&](int, int slot) { host_.release_hold(slot); });
    }
    // Before a planner looks up `experts`: a read that is running lands first, one still queued is dropped (the demand
    // path reads it at once).
    void backfill_settle(int layer, const int* experts, int n) {
        if (!backfill_ || backfill_->empty()) return;
        for (int i = 0; i < n; ++i) {
            const int slot = backfill_->cancel_or_wait(layer * E_ + experts[i]);
            if (slot >= 0) host_.release_hold(slot);
        }
        backfill_commit();
    }
    // Queues the read of `key` into `slot` (unmapped, not read by any queued copy).
    void backfill_queue(int key, int slot) {
        std::vector<MoeReadJobDesc> jobs;
        add_jobs(jobs, key / E_, key % E_, slot_base(slot));
        host_.acquire_hold(slot);
        backfill_->submit(key, slot, std::move(jobs));
    }
    // Unmaps `key` so its slot can take a hole. Fails for a slot this step reads.
    int backfill_release_slot(int key) {
        const int s = host_.lookup(key);
        return s < 0 || host_.busy(s, epoch_) ? -1 : host_.evict_key(key);
    }
    void drain_io_noexcept() noexcept {
        if (io_using_uring_) uring_.drain_noexcept(); else pool_.drain_noexcept();
        if (backfill_) backfill_->set_demand(false);
        io_pending_ = false; io_using_uring_ = false; pending_st_ = nullptr; pending_experts_ = 0; pending_bytes_ = 0;
        pending_jobs_ = nullptr; pending_njobs_ = 0;
    }
    void run_decode_io(const MoeIoPlan& io, int first, int last) { if (start_decode_io(io, first, last)) finish_io(); }
    void run_prefill_io(const MoeIoPlan& io, int first, int last) { if (start_prefill_io(io, first, last)) finish_io(); }

    // Synchronous compatibility wrappers: prepare, run the whole tier-3 range, and roll back tier-2 admissions on failure.
    void resolve_decode(int layer, const int* experts, int n, const uint8_t** out, bool count_hits = true) {
        MoeIoPlan io;
        prepare_decode(layer, experts, n, out, io, count_hits);
        try {
            run_decode_io(io, 0, n);
        } catch (...) {
            if (io.host_mutated) { host_.reset(); epoch_ = 0; }
            io.clear();
            throw;
        }
    }
    void resolve_prefill(int layer, const int* experts, int n, int half, const uint8_t** out, const uint8_t* admit_to_t2 = nullptr) {
        MoeIoPlan io;
        prepare_prefill(layer, experts, n, half, out, io, admit_to_t2);
        try {
            run_prefill_io(io, 0, n);
        } catch (...) {
            if (io.host_mutated) { host_.reset(); epoch_ = 0; }
            io.clear();
            throw;
        }
    }

private:
    static constexpr int kChunk = 256;
    int E_;
    std::vector<std::vector<MoeColdRow>> cold_;
    std::vector<std::vector<size_t>> packed_sub_off_;
    std::vector<std::vector<MoeRawExpert>> raw_experts_;
    std::vector<std::vector<size_t>> roff_;
    MoeHostTier host_;
    int ring_slots_;
    MoePreadPool pool_;
    MoeIoUringBackend uring_;
    std::unique_ptr<MoeBackfill> backfill_;
    size_t slot_bytes_ = 0;
    int chunk_slots_ = kChunk;
    std::vector<int> fd_buf_, fd_dir_;
    FreeHost free_imported_;
    std::vector<std::pair<uint8_t*, size_t>> imported_bufs_;
    bool using_imported_host_ = false;
    bool avoid_direct_to_gpu_host_ = false;
    std::vector<uint8_t*> chunks_;
    uint8_t* ring_ = nullptr;
    MoeIoMode mode_ = MoeIoMode::Buffered;
    std::string note_;
    uint64_t epoch_ = 0;
    MoeTierStats dec_, pre_, pst_;   // decode, prefill, hot-profile pre-staging
    bool io_pending_ = false;
    bool io_using_uring_ = false;
    MoeTierStats* pending_st_ = nullptr;
    size_t pending_experts_ = 0, pending_bytes_ = 0;
    const MoeReadJobDesc* pending_jobs_ = nullptr;
    size_t pending_njobs_ = 0;
    std::chrono::steady_clock::time_point pending_t0_{};

    uint8_t* slot_base(int s) const { return chunks_[(size_t)s / chunk_slots_] + (size_t)(s % chunk_slots_) * slot_bytes_; }
    uint64_t offset_of(int layer, int e, int t) const { return cold_[layer][t].base_off + (uint64_t)e * cold_[layer][t].per_expert; }
    size_t skew_of(int layer, int e, int t) const { return (size_t)(offset_of(layer, e, t) % kMoeIoAlign); }
    bool unpacked_aligned_slots() const noexcept { return raw_experts_.empty() && packed_sub_off_.empty(); }
    void compact_slot_tensors(int layer, int e, uint8_t* base) const {
        // Buffered and bounce unpacked reads already land at the aligned region start.
        if (!unpacked_aligned_slots() || base == nullptr || mode_ != MoeIoMode::Direct) return;
        for (size_t t = 0; t < cold_[layer].size(); ++t) {
            uint8_t* region = base + roff_[layer][t];
            if ((reinterpret_cast<uintptr_t>(region) % kMoeIoAlign) != 0) continue;  // unaligned dest bounced land_aligned
            const size_t skew = skew_of(layer, e, (int)t);
            if (skew == 0) continue;
            std::memmove(region, region + skew, cold_[layer][t].per_expert);
        }
    }
    void compact_completed_jobs(const MoeReadJobDesc* jobs, size_t n) const {
        if (!unpacked_aligned_slots() || jobs == nullptr) return;
        for (size_t i = 0; i < n; ++i) {
            const MoeReadJobDesc& j = jobs[i];
            if (j.land_aligned) continue;   // bounce/buffered unpacked already copied to the region start
            uint8_t* region = j.dst ? j.dst : j.copy_to;
            if (region == nullptr || j.need == 0 || j.skew == 0) continue;
            std::memmove(region, region + j.skew, j.need);
        }
    }
    void fill_out(int layer, int e, uint8_t* base, const uint8_t** out) const {
        (void)e;   // unpacked tensors now sit at the aligned region start; raw/packed never used per-expert skew here
        if (!raw_experts_.empty()) {
            out[0] = base;
            return;
        }
        if (!packed_sub_off_.empty()) {
            const auto& subs = packed_sub_off_[layer];
            for (size_t t = 0; t < subs.size(); ++t) out[t] = base + subs[t];
            return;
        }
        for (size_t t = 0; t < cold_[layer].size(); ++t) out[t] = base + roff_[layer][t];
    }
    void add_job(std::vector<MoePreadPool::Job>& jobs, MoeIoMode mode, const MoeColdRow& row, uint64_t off, size_t skew, uint8_t* region) const {
        MoePreadPool::Job j;
        j.fd_buf = fd_buf_[row.file_idx]; j.direct = (mode != MoeIoMode::Buffered); j.skew = skew; j.need = row.per_expert;
        if (mode == MoeIoMode::Buffered) {   // exact range, no alignment rules
            // Unpacked slots land the expert at the aligned region start. Raw EXL3 keeps region + skew for GPU repack.
            j.fd = fd_buf_[row.file_idx]; j.off = off; j.len = row.per_expert;
            j.dst = raw_experts_.empty() ? region : region + skew;
            j.skew = 0; j.direct = false; j.drop_cache = true;
        } else {
            j.fd = fd_dir_[row.file_idx]; j.off = off - skew; j.len = moe_align_up(skew + row.per_expert);
            const bool dest_aligned = (reinterpret_cast<uintptr_t>(region) % kMoeIoAlign) == 0;
            // Direct stays the fast path whenever the destination is 4 KiB aligned. Bounce only
            // when the store is in bounce mode or this tensor region is genuinely unaligned.
            if (mode == MoeIoMode::Direct && dest_aligned) j.dst = region;
            else {
                j.copy_to = region;
                j.land_aligned = unpacked_aligned_slots();
            }
        }
        jobs.push_back(j);
    }
    void add_jobs(std::vector<MoePreadPool::Job>& jobs, int layer, int e, uint8_t* base) const {
        if (!raw_experts_.empty()) {
            const auto& rx = raw_experts_[layer][(size_t)e];
            if (rx.contiguous) add_job(jobs, mode_, {rx.file_idx, rx.span_off, rx.span_bytes}, rx.span_off, (size_t)(rx.span_off % kMoeIoAlign), base);
            else for (const auto& p : rx.parts) add_job(jobs, mode_, {p.file, p.off, p.bytes}, p.off, (size_t)(p.off % kMoeIoAlign), base + p.region_off);
            return;
        }
        for (size_t t = 0; t < cold_[layer].size(); ++t)
            add_job(jobs, mode_, cold_[layer][t], offset_of(layer, e, (int)t), skew_of(layer, e, (int)t), base + roff_[layer][t]);
    }
    bool start_io_slice(const MoeIoPlan& io, int first, int last, MoeTierStats& st) {
        const int n = (int)io.ready.size();
        if (first < 0 || last < 0 || first > n) throw std::out_of_range("MoeTierStore::start_io_slice: bad range");
        last = std::min(last, n);
        if (first >= last) return false;
        bool any = false;
        size_t jb = io.jobs.size(), je = 0, experts = 0;
        for (int i = first; i < last; ++i) {
            const size_t b = io.job_begin[(size_t)i], e = io.job_end[(size_t)i];
            if (b > e || e > io.jobs.size()) throw std::logic_error("MoeTierStore::start_io_slice: corrupt job range");
            if (b == e) continue;   // interleaved tier-2 hit: no tier-3 job
            if (!any) jb = b;
            je = e;
            any = true;
            ++experts;
        }
        if (!any) return false;
        if (io_pending_) throw std::logic_error("MoeTierStore::start_io_slice: previous batch still active");
        size_t bytes = 0;
        for (size_t k = jb; k < je; ++k) bytes += io.jobs[k].need;
        pending_st_ = &st;
        pending_experts_ = experts;
        pending_bytes_ = bytes;
        pending_jobs_ = io.jobs.data() + jb;
        pending_njobs_ = je - jb;
        pending_t0_ = std::chrono::steady_clock::now();
        io_pending_ = true;
        io_using_uring_ = false;
        if (backfill_) backfill_->set_demand(true);
        try {
            if (uring_.start(io.jobs.data() + jb, je - jb)) io_using_uring_ = true;
            else pool_.start(io.jobs.data() + jb, je - jb);
        } catch (...) {
            io_pending_ = false; io_using_uring_ = false;
            pending_st_ = nullptr;
            pending_experts_ = 0;
            pending_bytes_ = 0;
            pending_jobs_ = nullptr;
            pending_njobs_ = 0;
            throw;
        }
        return true;
    }

    // Probe order (spec): direct into the pinned slot, else bounce through an aligned heap buffer, else buffered preads.
    void choose_mode(const uint8_t* expect, const char* force) {
        if (force && *force) {
            const std::string f = force;
            if (f == "direct") mode_ = MoeIoMode::Direct;
            else if (f == "bounce") mode_ = MoeIoMode::Bounce;
            else if (f == "buffered") mode_ = MoeIoMode::Buffered;
            else throw std::invalid_argument("XE_MOE_IO_MODE must be direct, bounce or buffered (got '" + f + "')");
            bool all_dir = !fd_dir_.empty();
            for (int fd : fd_dir_) if (fd < 0) all_dir = false;
            if (mode_ != MoeIoMode::Buffered && !all_dir) throw std::runtime_error("Fail-closed: XE_MOE_IO_MODE=" + f + " needs O_DIRECT");
            note_ = "forced";
            return;
        }
        for (int fd : fd_dir_) if (fd < 0) { mode_ = MoeIoMode::Buffered; note_ = "O_DIRECT open failed (tmpfs or FUSE?)"; return; }
        const MoeColdRow& row = cold_[0][0];
        const uint64_t off = row.base_off;
        const size_t skew = (size_t)(off % kMoeIoAlign), len = moe_align_up(skew + row.per_expert);
        auto probe_heap = [&]() -> bool {
            void* raw = nullptr;
            if (posix_memalign(&raw, kMoeIoAlign, len) != 0 || !raw) throw std::runtime_error("posix_memalign failed");
            std::unique_ptr<void, decltype(&xe_aligned_free)> heap(raw, &xe_aligned_free);
            ssize_t m = -1;
            do { m = ::pread(fd_dir_[row.file_idx], heap.get(), len, (off_t)(off - skew)); } while (m < 0 && errno == EINTR);
            if (m >= (ssize_t)(skew + row.per_expert)) {
                if (expect && std::memcmp(static_cast<uint8_t*>(heap.get()) + skew, expect, row.per_expert) != 0)
                    throw std::runtime_error("Fail-closed: O_DIRECT probe read different bytes than the mapped file");
                return true;
            }
            if (m < 0 && errno != EFAULT && errno != EINVAL)
                throw std::runtime_error(std::string("Fail-closed: O_DIRECT probe read failed: ") + std::strerror(errno));
            return false;
        };
        // Direct aligned-slot reads are the fast primary path. Bounce only when the caller asked
        // to avoid GPU-host Direct, or a later job destination is unaligned (add_job).
        // zeMemAllocHost can refuse O_DIRECT with EFAULT even when the filesystem supports it;
        // io_uring / pread then fall back to a buffered read into the aligned slot (no memcpy).
        // Slot #9 forced Direct recovered 61.46 tok/s / 2,071 prefill vs bounce 55.36 / 1,397.
        // Rollback: XE_MOE_IO_MODE=bounce.
        const bool heap_direct = probe_heap();
        if (avoid_direct_to_gpu_host_) {
            if (heap_direct) {
                mode_ = MoeIoMode::Bounce;
                note_ = "O_DIRECT via aligned anonymous host staging";
            } else {
                mode_ = MoeIoMode::Buffered;
                note_ = "O_DIRECT reads failed; buffered preads with posix_fadvise(DONTNEED)";
            }
            return;
        }
        uint8_t* scratch = ring_;   // 4 KiB aligned, unused until the first prefill; len <= slot_bytes_
        ssize_t n = -1;
        do { n = ::pread(fd_dir_[row.file_idx], scratch, len, (off_t)(off - skew)); } while (n < 0 && errno == EINTR);
        if (n >= (ssize_t)(skew + row.per_expert)) {
            if (expect && std::memcmp(scratch + skew, expect, row.per_expert) != 0) throw std::runtime_error("Fail-closed: O_DIRECT probe read different bytes than the mapped file");
            mode_ = MoeIoMode::Direct;
            note_ = using_imported_host_ ? "O_DIRECT into imported host memory (zero-bounce)" : "O_DIRECT into pinned memory";
            return;
        }
        const int err = n < 0 ? errno : 0;
        if (n < 0 && err != EFAULT && err != EINVAL) throw std::runtime_error(std::string("Fail-closed: O_DIRECT probe read failed: ") + std::strerror(err));
        if (heap_direct) {
            mode_ = MoeIoMode::Direct;
            note_ = std::string("aligned slot reads; pinned O_DIRECT refused (") + (n < 0 ? std::strerror(err) : "short read") + "), buffered fallback into slot";
            return;
        }
        mode_ = MoeIoMode::Buffered; note_ = "O_DIRECT reads failed; buffered preads with posix_fadvise(DONTNEED)";
    }
};

} // namespace xe2
