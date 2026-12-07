#pragma once
// Host tiers of the routed-expert cache (--moe-host-gb). Pure host code: no L0, no kernels, so a CPU test covers it.
//
//   tier 1  VRAM slots            (MoeResidency plans them)
//   tier 2  pinned host slots     (MoeHostTier: an LRU of whole experts, filled by decode misses only)
//   tier 3  the checkpoint shards (preads: O_DIRECT where the file system and the pinned memory allow it)
//
// A host slot holds one expert of one layer: every tensor of the layer in its own region of per_expert + 4 KiB bytes.
// The region start is 4 KiB aligned. The expert's bytes sit at region + skew, where skew = file offset % 4 KiB, so a
// read of the aligned superset [off - skew, off - skew + align_up(skew + per_expert)) lands the expert at region + skew
// in every I/O mode and the H2D copy needs no alignment.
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
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace xe2 {

constexpr size_t kMoeIoAlign = 4096;
inline size_t moe_align_up(size_t v, size_t a = kMoeIoAlign) { return (v + a - 1) / a * a; }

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

// Tier-2 index: key (layer * E + expert) -> host slot, with an intrusive LRU list. Slots start free (oldest first).
// A decode step pins the slots it sources from with its epoch, so a victim is never a slot a queued copy still reads.
class MoeHostTier {
public:
    MoeHostTier(int n_keys, int n_slots)
        : slot_of_key_(n_keys, -1), key_of_slot_(n_slots, -1), prev_(n_slots, -1), next_(n_slots, -1), pin_(n_slots, 0) {
        if (n_keys <= 0 || n_slots <= 0) throw std::invalid_argument("MoeHostTier: needs keys and slots");
        for (int s = 0; s < n_slots; ++s) push_tail(s);
    }
    void reset() {
        std::fill(slot_of_key_.begin(), slot_of_key_.end(), -1);
        std::fill(key_of_slot_.begin(), key_of_slot_.end(), -1);
        std::fill(prev_.begin(), prev_.end(), -1);
        std::fill(next_.begin(), next_.end(), -1);
        std::fill(pin_.begin(), pin_.end(), 0);
        resident_ = 0;
        head_ = tail_ = -1;
        for (int s = 0; s < slots(); ++s) push_tail(s);
    }
    int slots() const { return (int)key_of_slot_.size(); }
    int lookup(int key) const { return slot_of_key_.at(key); }
    int key_of(int slot) const { return key_of_slot_.at(slot); }
    void touch(int slot) { unlink(slot); push_tail(slot); }
    void pin(int slot, uint64_t epoch) { pin_.at(slot) = epoch; }
    // Oldest slot not pinned by `epoch`; its previous key is unmapped. -1 when every slot is pinned.
    int take_victim(uint64_t epoch) {
        for (int s = head_; s >= 0; s = next_[s]) {
            if (pin_[s] == epoch) continue;
            if (key_of_slot_[s] >= 0) { slot_of_key_[key_of_slot_[s]] = -1; key_of_slot_[s] = -1; --resident_; }
            return s;
        }
        return -1;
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
    int take_free() {
        if (resident_ >= slots()) return -1;
        for (int s = head_; s >= 0; s = next_[s]) {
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
    int resident_ = 0;
    int head_ = -1, tail_ = -1;
    void unlink(int s) {
        if (prev_[s] >= 0) next_[prev_[s]] = next_[s]; else head_ = next_[s];
        if (next_[s] >= 0) prev_[next_[s]] = prev_[s]; else tail_ = prev_[s];
        prev_[s] = next_[s] = -1;
    }
    void push_tail(int s) {
        prev_[s] = tail_; next_[s] = -1;
        if (tail_ >= 0) next_[tail_] = s; else head_ = s;
        tail_ = s;
    }
};

// A fixed set of worker threads that run preads (and the bounce memcpy). Workers never touch Level Zero.
class MoePreadPool {
public:
    struct Job {
        int fd = -1;
        uint64_t off = 0;           // file offset (4 KiB aligned unless the job is a buffered read)
        size_t len = 0;             // bytes requested
        uint8_t* dst = nullptr;     // pread target; null = read into the worker's aligned bounce buffer, then copy
        uint8_t* copy_to = nullptr; // bounce only: the region start; bytes [skew, skew + need) are copied there
        size_t skew = 0;
        size_t need = 0;            // bytes the caller needs from dst/bounce at [skew, skew + need)
        bool drop_cache = false;    // buffered mode: posix_fadvise(DONTNEED) after the read
    };
    explicit MoePreadPool(int threads) {
        for (int i = 0; i < threads; ++i) {
            try { workers_.emplace_back([this] { loop(); }); } catch (...) {
                { std::lock_guard<std::mutex> g(m_); stop_ = true; }
                cv_.notify_all();
                for (auto& t : workers_) if (t.joinable()) t.join();
                throw;
            }
        }
    }
    ~MoePreadPool() {
        { std::lock_guard<std::mutex> g(m_); stop_ = true; }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    MoePreadPool(const MoePreadPool&) = delete;
    MoePreadPool& operator=(const MoePreadPool&) = delete;

    // Runs every job and returns when all finished; throws the first error.
    void run(const std::vector<Job>& jobs) {
        if (jobs.empty()) return;
        std::unique_lock<std::mutex> lk(m_);
        jobs_ = &jobs; next_ = 0; pending_ = jobs.size(); error_.clear();
        cv_.notify_all();
        done_cv_.wait(lk, [this] { return pending_ == 0; });
        jobs_ = nullptr;
        if (!error_.empty()) throw std::runtime_error(error_);
    }

private:
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    const std::vector<Job>* jobs_ = nullptr;
    size_t next_ = 0, pending_ = 0;
    bool stop_ = false;
    std::string error_;

    struct Bounce {
        void* p = nullptr; size_t cap = 0;
        ~Bounce() { std::free(p); }
        uint8_t* get(size_t n) {
            if (n > cap) { std::free(p); p = nullptr; if (posix_memalign(&p, kMoeIoAlign, n) != 0) throw std::runtime_error("posix_memalign failed"); cap = n; }
            return static_cast<uint8_t*>(p);
        }
    };
    static void do_job(const Job& j, Bounce& b) {
        uint8_t* target = j.dst ? j.dst : b.get(j.len);
        size_t got = 0;
        while (got < j.len) {
            const ssize_t n = ::pread(j.fd, target + got, j.len - got, (off_t)(j.off + got));
            if (n < 0) { if (errno == EINTR) continue; throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno)); }
            if (n == 0) break;   // EOF: the aligned superset may run past the end of the last tensor
            got += (size_t)n;
        }
        if (got < j.skew + j.need) throw std::runtime_error("short pread: got " + std::to_string(got) + " of " + std::to_string(j.skew + j.need) + " bytes");
        if (!j.dst) std::memcpy(j.copy_to + j.skew, target + j.skew, j.need);
        if (j.drop_cache) ::posix_fadvise(j.fd, (off_t)j.off, (off_t)j.len, POSIX_FADV_DONTNEED);
    }
    void loop() {
        Bounce bounce;
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [this] { return stop_ || (jobs_ && next_ < jobs_->size()); });
            if (stop_) return;
            const Job& j = (*jobs_)[next_++];
            lk.unlock();
            std::string err;
            try { do_job(j, bounce); } catch (const std::exception& ex) { err = ex.what(); }
            lk.lock();
            if (!err.empty() && error_.empty()) error_ = err;
            if (--pending_ == 0) done_cv_.notify_all();
        }
    }
};

struct MoeTierStats {
    uint64_t t2_hits = 0, t3_reads = 0, t3_bytes = 0;   // experts served from tier 2 / read from the checkpoint
    double   t3_ms = 0.0;                                // host wall time inside tier-3 reads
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
                 const AllocHost& alloc_imported = nullptr, const FreeHost& free_imported = nullptr)
        : E_(E), cold_(std::move(cold)), host_(E * (int)cold_.size(), host_slots), ring_slots_(ring_slots), pool_(threads),
          free_imported_(free_imported) {
        try {
        if (E_ <= 0 || cold_.empty() || ring_slots_ < 2 || ring_slots_ % 2 != 0) throw std::invalid_argument("MoeTierStore: bad geometry");
        size_t max_slot = 0;
        bool aligned_rows = true;
        roff_.resize(cold_.size());
        for (size_t l = 0; l < cold_.size(); ++l) {
            size_t off = 0;
            for (const auto& row : cold_[l]) {
                roff_[l].push_back(off);
                off += row.per_expert + kMoeIoAlign;
                aligned_rows = aligned_rows && row.per_expert % kMoeIoAlign == 0;
            }
            max_slot = std::max(max_slot, off);
        }
        slot_bytes_ = moe_align_up(max_slot);
        for (const auto& path : shard_paths) {
            const int fb = ::open(path.c_str(), O_RDONLY);
            if (fb < 0) throw std::runtime_error("MoeTierStore: cannot open " + path + ": " + std::strerror(errno));
            try { fd_buf_.push_back(fb); } catch (...) { ::close(fb); throw; }
            const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);   // -1 on tmpfs and some FUSE mounts
            try { fd_dir_.push_back(fd); } catch (...) { if (fd >= 0) ::close(fd); throw; }
        }
        for (const auto& l : cold_) for (const auto& row : l) if (row.file_idx >= fd_buf_.size()) throw std::invalid_argument("MoeTierStore: row names an unknown shard");
        // Host slots in chunks of 256 slots, then the bounce ring (two halves of ring_slots / 2).
        // Imported host memory is all-or-nothing: a partial import falls back to the stock pinned-host path.
        if (alloc_imported) {
            bool imported_failed = false;
            for (int done = 0; done < host_slots; done += kChunk) {
                const int n = std::min(kChunk, host_slots - done);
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
            for (int done = 0; done < host_slots; done += kChunk) {
                const int n = std::min(kChunk, host_slots - done);
                chunks_.push_back(alloc((size_t)n * slot_bytes_));
            }
            ring_ = alloc((size_t)ring_slots_ * slot_bytes_);
        }
        // Pre-fault pinned host buffers once at load time so first-touch page pinning never stalls prefill or decode.
        {
            std::vector<std::pair<uint8_t*, size_t>> bufs;
            for (int done = 0, idx = 0; done < host_slots; done += kChunk, ++idx) {
                const int n = std::min(kChunk, host_slots - done);
                bufs.push_back({chunks_[(size_t)idx], (size_t)n * slot_bytes_});
            }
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
        choose_mode(aligned_rows, probe_expect, force_mode);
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
    bool using_imported_host() const { return using_imported_host_; }
    int host_slots() const { return host_.slots(); }
    int tensors(int layer) const { return (int)cold_.at(layer).size(); }
    const MoeHostTier& host() const { return host_; }
    const MoeTierStats& stats_decode() const { return dec_; }
    const MoeTierStats& stats_prefill() const { return pre_; }
    int free_slots() const { return host_.free_count(); }
    int layer_resident(int layer) const {
        int n = 0;
        const int base = layer * E_;
        for (int e = 0; e < E_; ++e) n += host_.lookup(base + e) >= 0;
        return n;
    }
    void reset() { host_.reset(); epoch_ = 0; }

    // Decode: sources for `n` distinct experts of one layer (out[i * T + t]). Tier-2 hits are touched and pinned for this
    // epoch; misses take unpinned victims and are read in parallel before returning. Pinned slots are never victims, so
    // the copies the caller queues next stay valid until the step is drained.
    void resolve_decode(int layer, const int* experts, int n, const uint8_t** out) {
        const int T = tensors(layer);
        ++epoch_;
        std::vector<int> miss;
        std::vector<int> hs(n, -1);
        for (int i = 0; i < n; ++i) {
            const int key = layer * E_ + experts[i];
            const int s = host_.lookup(key);
            if (s >= 0) { host_.touch(s); host_.pin(s, epoch_); hs[i] = s; ++dec_.t2_hits; } else miss.push_back(i);
        }
        try {
            std::vector<MoePreadPool::Job> jobs;
            for (int i : miss) {
                const int s = host_.take_victim(epoch_);
                if (s < 0) throw std::runtime_error("Fail-closed: every tier-2 host slot is pinned by this decode step");
                host_.assign(s, layer * E_ + experts[i]);
                host_.pin(s, epoch_);
                hs[i] = s;
                add_jobs(jobs, layer, experts[i], slot_base(s));
            }
            timed_run(jobs, dec_, miss.size());
        } catch (...) {
            host_.reset();
            epoch_ = 0;
            throw;
        }
        for (int i = 0; i < n; ++i) fill_out(layer, experts[i], slot_base(hs[i]), out + (size_t)i * T);
    }

    // Prefill: tier-2 hits are sources as they are (no LRU touch). Admitted misses with a free tier-2 slot are read
    // directly into that slot; other misses use ring half `half` and never enter tier 2. The caller guarantees no
    // queued copy still reads that half.
    void resolve_prefill(int layer, const int* experts, int n, int half, const uint8_t** out, const uint8_t* admit_to_t2 = nullptr) {
        const int T = tensors(layer);
        const int half_slots = ring_slots_ / 2;
        std::vector<MoePreadPool::Job> jobs;
        int used = 0, admitted = 0;
        bool host_mutated = false;
        std::vector<uint8_t*> base(n, nullptr);
        try {
            for (int i = 0; i < n; ++i) {
                const int key = layer * E_ + experts[i];
                const int s = host_.lookup(key);
                if (s >= 0) { base[i] = slot_base(s); ++pre_.t2_hits; continue; }
                if (admit_to_t2 != nullptr && admit_to_t2[i] != 0) {
                    const int fs = host_.take_free();
                    if (fs >= 0) {
                        add_jobs(jobs, layer, experts[i], slot_base(fs));
                        host_.assign(fs, key);
                        host_mutated = true;
                        base[i] = slot_base(fs);
                        ++admitted;
                        continue;
                    }
                }
                if (used >= half_slots) throw std::runtime_error("Fail-closed: prefill wave has more tier-3 misses than a bounce-ring half holds");
                base[i] = ring_ + (size_t)(half * half_slots + used++) * slot_bytes_;
                add_jobs(jobs, layer, experts[i], base[i]);
            }
            timed_run(jobs, pre_, (size_t)(used + admitted));
        } catch (...) {
            if (host_mutated) { host_.reset(); epoch_ = 0; }
            throw;
        }
        for (int i = 0; i < n; ++i) fill_out(layer, experts[i], base[i], out + (size_t)i * T);
    }

private:
    static constexpr int kChunk = 256;
    int E_;
    std::vector<std::vector<MoeColdRow>> cold_;
    std::vector<std::vector<size_t>> roff_;
    MoeHostTier host_;
    int ring_slots_;
    MoePreadPool pool_;
    size_t slot_bytes_ = 0;
    std::vector<int> fd_buf_, fd_dir_;
    FreeHost free_imported_;
    std::vector<std::pair<uint8_t*, size_t>> imported_bufs_;
    bool using_imported_host_ = false;
    std::vector<uint8_t*> chunks_;
    uint8_t* ring_ = nullptr;
    MoeIoMode mode_ = MoeIoMode::Buffered;
    std::string note_;
    uint64_t epoch_ = 0;
    MoeTierStats dec_, pre_;

    uint8_t* slot_base(int s) const { return chunks_[(size_t)s / kChunk] + (size_t)(s % kChunk) * slot_bytes_; }
    uint64_t offset_of(int layer, int e, int t) const { return cold_[layer][t].base_off + (uint64_t)e * cold_[layer][t].per_expert; }
    size_t skew_of(int layer, int e, int t) const { return (size_t)(offset_of(layer, e, t) % kMoeIoAlign); }
    void fill_out(int layer, int e, uint8_t* base, const uint8_t** out) const {
        for (int t = 0; t < tensors(layer); ++t) out[t] = base + roff_[layer][t] + skew_of(layer, e, t);
    }
    void add_job(std::vector<MoePreadPool::Job>& jobs, MoeIoMode mode, const MoeColdRow& row, uint64_t off, size_t skew, uint8_t* region) const {
        MoePreadPool::Job j;
        j.skew = skew; j.need = row.per_expert;
        if (mode == MoeIoMode::Buffered) {   // exact range, no alignment rules
            j.fd = fd_buf_[row.file_idx]; j.off = off; j.len = row.per_expert; j.dst = region + skew; j.skew = 0; j.drop_cache = true;
        } else {
            j.fd = fd_dir_[row.file_idx]; j.off = off - skew; j.len = moe_align_up(skew + row.per_expert);
            if (mode == MoeIoMode::Direct) j.dst = region; else j.copy_to = region;
        }
        jobs.push_back(j);
    }
    void add_jobs(std::vector<MoePreadPool::Job>& jobs, int layer, int e, uint8_t* base) const {
        for (int t = 0; t < tensors(layer); ++t)
            add_job(jobs, mode_, cold_[layer][t], offset_of(layer, e, t), skew_of(layer, e, t), base + roff_[layer][t]);
    }
    void timed_run(const std::vector<MoePreadPool::Job>& jobs, MoeTierStats& st, size_t experts) {
        if (jobs.empty()) return;
        const auto t0 = std::chrono::steady_clock::now();
        pool_.run(jobs);
        st.t3_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.t3_reads += experts;
        for (const auto& j : jobs) st.t3_bytes += j.need;
    }

    // Probe order (spec): direct into the pinned slot, else bounce through an aligned heap buffer, else buffered preads.
    void choose_mode(bool aligned_rows, const uint8_t* expect, const char* force) {
        if (force && *force) {
            const std::string f = force;
            if (f == "direct") mode_ = MoeIoMode::Direct;
            else if (f == "bounce") mode_ = MoeIoMode::Bounce;
            else if (f == "buffered") mode_ = MoeIoMode::Buffered;
            else throw std::invalid_argument("XE_MOE_IO_MODE must be direct, bounce or buffered (got '" + f + "')");
            if (mode_ != MoeIoMode::Buffered && (!aligned_rows || fd_dir_[0] < 0)) throw std::runtime_error("Fail-closed: XE_MOE_IO_MODE=" + f + " needs O_DIRECT and 4 KiB-multiple per-expert bytes");
            note_ = "forced";
            return;
        }
        if (!aligned_rows) { mode_ = MoeIoMode::Buffered; note_ = "per-expert bytes are not 4 KiB multiples"; return; }
        for (int fd : fd_dir_) if (fd < 0) { mode_ = MoeIoMode::Buffered; note_ = "O_DIRECT open failed (tmpfs or FUSE?)"; return; }
        const MoeColdRow& row = cold_[0][0];
        const uint64_t off = row.base_off;
        const size_t skew = (size_t)(off % kMoeIoAlign), len = moe_align_up(skew + row.per_expert);
        uint8_t* scratch = ring_;   // pinned, 4 KiB aligned, unused until the first prefill; len <= slot_bytes_
        const ssize_t n = ::pread(fd_dir_[row.file_idx], scratch, len, (off_t)(off - skew));
        if (n >= (ssize_t)(skew + row.per_expert)) {
            if (expect && std::memcmp(scratch + skew, expect, row.per_expert) != 0) throw std::runtime_error("Fail-closed: O_DIRECT probe read different bytes than the mapped file");
            mode_ = MoeIoMode::Direct;
            note_ = using_imported_host_ ? "O_DIRECT into imported host memory (zero-bounce)" : "O_DIRECT into pinned memory";
            return;
        }
        const int err = n < 0 ? errno : 0;
        if (n < 0 && err != EFAULT && err != EINVAL) throw std::runtime_error(std::string("Fail-closed: O_DIRECT probe read failed: ") + std::strerror(err));
        void* heap = nullptr;
        if (posix_memalign(&heap, kMoeIoAlign, len) != 0) throw std::runtime_error("posix_memalign failed");
        const ssize_t m = ::pread(fd_dir_[row.file_idx], heap, len, (off_t)(off - skew));
        const bool ok = m >= (ssize_t)(skew + row.per_expert) &&
                        (!expect || std::memcmp(static_cast<uint8_t*>(heap) + skew, expect, row.per_expert) == 0);
        std::free(heap);
        if (ok) { mode_ = MoeIoMode::Bounce; note_ = std::string("O_DIRECT into pinned memory failed (") + (n < 0 ? std::strerror(err) : "short read") + "); aligned heap buffer + memcpy"; return; }
        mode_ = MoeIoMode::Buffered; note_ = "O_DIRECT reads failed; buffered preads with posix_fadvise(DONTNEED)";
    }
};

} // namespace xe2
