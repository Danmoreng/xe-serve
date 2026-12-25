// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure-host (zero L0 / kernel dependency) policy and raw-syscall io_uring backend for Qwen4 routed-expert tiers:
//   1. Strict 0/1 env toggles (default ON, =0 rollback):
//        XE_MOE_IO_URING, XE_MOE_EXCLUSIVE_SLAB, XE_MOE_BCS1, XE_MOE_PRE_COLD
//   2. Safe <= 2 GiB pinned host chunk planning (replaces > 4 GiB alloc_imported_host() which triggers DEVICE_LOST)
//   3. Full-duplex BCS1 (copy_cl2_) copy-engine routing policy
//   4. 128-QD raw-syscall io_uring backend (reuses Dsv41IoUring; zero liburing dep) with graceful pread fallback
//   5. Selective decode PRE_COLD lookahead predictor + bounded staging helper (reuses Dsv41DecodeLookahead)
#include "dsv41_async_expert_prefetch.hpp"
#include "dsv41_engram_coalesce.hpp"
#include "qwen4_moe_route_order.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace xe2 {

// ---- 1. Strict 0/1 env switches (default ON, =0 rollback) -----------------------------------------------------------

inline bool moe_io_uring_parse_switch(const char* value) {
    return q4_moe_route_parse_switch("XE_MOE_IO_URING", value, true);
}
inline bool moe_exclusive_slab_parse_switch(const char* value) {
    return q4_moe_route_parse_switch("XE_MOE_EXCLUSIVE_SLAB", value, true);
}
inline bool moe_bcs1_parse_switch(const char* value) {
    return q4_moe_route_parse_switch("XE_MOE_BCS1", value, true);
}
inline bool moe_pre_cold_parse_switch(const char* value) {
    return q4_moe_route_parse_switch("XE_MOE_PRE_COLD", value, true);
}

// ---- 2. Safe <= 2 GiB host chunk planning (under HostPinBudget) -----------------------------------------------------

inline constexpr uint64_t kMoeMaxHostChunkBytes = 2ULL << 30;  // hard cap per zeMemAllocHost chunk
inline constexpr int kMoeDefaultHostChunkSlots = 256;
inline constexpr uint64_t kMoeMaxImportedStageBytes = 128ULL << 20;  // alloc_imported_host() strictly <= 128 MiB

inline int moe_host_chunk_slots(size_t slot_bytes, int max_slots = kMoeDefaultHostChunkSlots,
                                uint64_t max_chunk_bytes = kMoeMaxHostChunkBytes) {
    if (slot_bytes == 0) throw std::invalid_argument("moe_host_chunk_slots: slot_bytes must be > 0");
    if (max_slots < 1) throw std::invalid_argument("moe_host_chunk_slots: max_slots must be >= 1");
    if (max_chunk_bytes == 0) throw std::invalid_argument("moe_host_chunk_slots: max_chunk_bytes must be > 0");
    if ((uint64_t)slot_bytes > max_chunk_bytes) {
        throw std::invalid_argument("moe_host_chunk_slots: single slot (" + std::to_string(slot_bytes) +
                                    " B) exceeds max chunk cap (" + std::to_string(max_chunk_bytes) + " B)");
    }
    const uint64_t cap = max_chunk_bytes / (uint64_t)slot_bytes;
    return (int)std::min<uint64_t>((uint64_t)max_slots, std::max<uint64_t>(1, cap));
}

inline std::vector<int> moe_plan_host_chunks(int host_slots, size_t slot_bytes,
                                             int max_slots = kMoeDefaultHostChunkSlots,
                                             uint64_t max_chunk_bytes = kMoeMaxHostChunkBytes) {
    if (host_slots < 0) throw std::invalid_argument("moe_plan_host_chunks: host_slots must be >= 0");
    if (host_slots == 0) return {};
    const int per_chunk = moe_host_chunk_slots(slot_bytes, max_slots, max_chunk_bytes);
    std::vector<int> out;
    out.reserve((size_t)((host_slots + per_chunk - 1) / per_chunk));
    for (int done = 0; done < host_slots; done += per_chunk) {
        out.push_back(std::min(per_chunk, host_slots - done));
    }
    return out;
}

// ---- 3. Full-duplex BCS1 (copy_cl2_) copy-engine routing policy -----------------------------------------------------

enum class MoeCopyEngine : uint8_t { ComputeList, Bcs0, Bcs1 };

inline const char* moe_copy_engine_name(MoeCopyEngine e) noexcept {
    switch (e) {
        case MoeCopyEngine::ComputeList: return "compute-list";
        case MoeCopyEngine::Bcs0:        return "BCS0";
        case MoeCopyEngine::Bcs1:        return "BCS1";
    }
    return "unknown";
}

struct MoeBcsRouteIn {
    bool request_bcs1 = false;
    bool has_copy_engine = false;
    bool has_dual_copy_engine = false;
};

inline MoeCopyEngine moe_select_copy_engine(const MoeBcsRouteIn& in) noexcept {
    if (!in.has_copy_engine) return MoeCopyEngine::ComputeList;
    if (in.request_bcs1 && in.has_dual_copy_engine) return MoeCopyEngine::Bcs1;
    return MoeCopyEngine::Bcs0;
}

inline bool moe_use_bcs1(const MoeBcsRouteIn& in) noexcept {
    return moe_select_copy_engine(in) == MoeCopyEngine::Bcs1;
}

inline bool moe_bcs_wait_uses_cl2(const MoeBcsRouteIn& in) noexcept {
    return moe_use_bcs1(in);
}

// ---- 4. Raw-syscall 128-QD io_uring backend (zero liburing dep; reuses Dsv41IoUring) --------------------------------

struct MoeReadJobDesc {
    int fd = -1;
    int fd_buf = -1;
    bool direct = false;
    uint64_t off = 0;
    size_t len = 0;
    uint8_t* dst = nullptr;     // null = bounce through aligned buffer, then copy the expert into copy_to
    uint8_t* copy_to = nullptr;
    size_t skew = 0;
    size_t need = 0;
    bool drop_cache = false;
    bool land_aligned = false;  // bounce copy lands at copy_to (unpacked); false keeps copy_to + skew (raw EXL3)
};

class MoeIoUringBackend {
public:
    static constexpr unsigned kDefaultQd = 128;
    static constexpr size_t kMaxBounceBytes = 128ULL << 20;  // keep anonymous O_DIRECT bounce <= 128 MiB

    explicit MoeIoUringBackend(unsigned qd = kDefaultQd, bool enabled = true)
        : qd_(std::max<unsigned>(1u, std::min<unsigned>(qd, 128u))) {
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (enabled) {
            auto r = std::make_unique<Dsv41IoUring>(qd_);
            if (r->valid()) ring_ = std::move(r);
        }
#else
        (void)enabled;
#endif
    }
    ~MoeIoUringBackend() { drain_noexcept(); }
    MoeIoUringBackend(const MoeIoUringBackend&) = delete;
    MoeIoUringBackend& operator=(const MoeIoUringBackend&) = delete;

    bool active() const noexcept {
#ifdef DSV41_HAVE_LINUX_IO_URING
        return !disabled_ && ring_ != nullptr && ring_->valid();
#else
        return false;
#endif
    }
    unsigned queue_depth() const noexcept { return qd_; }
    uint64_t batches() const noexcept { return batches_; }
    uint64_t fallbacks() const noexcept { return fallbacks_; }
    size_t peak_inflight() const noexcept { return peak_inflight_; }
    void force_disable() noexcept {
        drain_noexcept();
        disabled_ = true;
    }

    // Submits the first slice asynchronously. Returns true if io_uring owns the batch (caller must call wait() or
    // drain_noexcept()). Returns false if io_uring is unavailable or refused before any SQE ran (caller falls back
    // cleanly to MoePreadPool).
    bool start(const MoeReadJobDesc* jobs, size_t n_jobs) {
        if (active_batch_) throw std::logic_error("MoeIoUringBackend::start: previous batch still active");
        if (n_jobs == 0) return true;
        if (jobs == nullptr) throw std::invalid_argument("MoeIoUringBackend::start: null jobs");
        if (!active()) return false;
#ifdef DSV41_HAVE_LINUX_IO_URING
        jobs_ = jobs;
        n_jobs_ = n_jobs;
        slice_begin_ = 0;
        slice_end_ = 0;
        all_direct_dst_ = true;
        size_t max_len = 0;
        for (size_t i = 0; i < n_jobs; ++i) {
            if (jobs[i].need == 0) continue;
            if (jobs[i].dst == nullptr) all_direct_dst_ = false;
            max_len = std::max(max_len, jobs[i].len);
        }
        if (all_direct_dst_) {
            slice_cap_ = n_jobs;
        } else {
            const size_t per = std::max<size_t>(4096, max_len);
            const size_t cap_by_mem = std::max<size_t>(1, kMaxBounceBytes / per);
            slice_cap_ = std::min<size_t>({n_jobs, (size_t)qd_, cap_by_mem});
        }
        if (!submit_next_slice(/*allow_fallback=*/true)) {
            jobs_ = nullptr;
            n_jobs_ = 0;
            slice_begin_ = slice_end_ = 0;
            return false;
        }
        active_batch_ = true;
        ++batches_;
        return true;
#else
        return false;
#endif
    }

    void wait() {
        if (!active_batch_) return;
#ifdef DSV41_HAVE_LINUX_IO_URING
        std::string err;
        try {
            for (;;) {
                const size_t s0 = slice_begin_;
                std::string slice_err;
                ring_->wait_async(
                    batch_,
                    [this, s0, &slice_err](size_t ti) {
                        const size_t gi = s0 + ti;
                        if (gi >= n_jobs_) return;
                        const MoeReadJobDesc& j = jobs_[gi];
                        if (j.need == 0) return;
                        const Dsv41ReadTask& t = batch_.tasks[ti];
                        if (j.dst == nullptr) {
                            if (j.copy_to == nullptr) {
                                if (slice_err.empty()) slice_err = "MoeIoUringBackend: null copy_to in bounce job";
                                return;
                            }
                            std::memcpy(j.land_aligned ? j.copy_to : j.copy_to + j.skew, t.dst + j.skew, j.need);
                        }
                        if (j.drop_cache && !t.direct && t.len != 0) {
                            ::posix_fadvise(t.fd, (off_t)t.off, (off_t)t.len, POSIX_FADV_DONTNEED);
                        }
                    },
                    nullptr, slice_err);
                peak_inflight_ = std::max(peak_inflight_, ring_->peak_inflight());
                if (!slice_err.empty() && err.empty()) err = std::move(slice_err);
                if (slice_end_ >= n_jobs_ || !err.empty()) break;
                if (!submit_next_slice(/*allow_fallback=*/false)) {
                    if (err.empty()) err = "MoeIoUringBackend: failed to submit continuation slice";
                    break;
                }
            }
        } catch (...) {
            drain_noexcept();
            throw;
        }
        batch_.reset();
        jobs_ = nullptr;
        n_jobs_ = 0;
        slice_begin_ = slice_end_ = 0;
        active_batch_ = false;
        if (!err.empty()) {
            if (err.find("short") != std::string::npos && err.find("short pread") == std::string::npos) {
                throw std::runtime_error("short pread: " + err);
            }
            throw std::runtime_error(err);
        }
#endif
    }

    void drain_noexcept() noexcept {
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (ring_ && batch_.active) ring_->drain_async_noexcept(batch_);
        batch_.reset();
#endif
        jobs_ = nullptr;
        n_jobs_ = 0;
        slice_begin_ = slice_end_ = 0;
        active_batch_ = false;
    }

    // Synchronous convenience wrapper for tests / one-shot batches.
    bool run(const MoeReadJobDesc* jobs, size_t n_jobs) {
        if (!start(jobs, n_jobs)) return false;
        wait();
        return true;
    }

private:
#ifdef DSV41_HAVE_LINUX_IO_URING
    bool submit_next_slice(bool allow_fallback) {
        slice_begin_ = slice_end_;
        slice_end_ = std::min(n_jobs_, slice_begin_ + slice_cap_);
        const size_t cnt = slice_end_ - slice_begin_;
        batch_.reset();
        batch_.tasks.reserve(cnt);
        if (!all_direct_dst_ && bounce_bufs_.size() < cnt) {
            bounce_bufs_.resize(cnt);
        }
        for (size_t i = 0; i < cnt; ++i) {
            const MoeReadJobDesc& j = jobs_[slice_begin_ + i];
            Dsv41ReadTask t;
            t.fd = j.fd;
            t.fd_buf = j.fd_buf;
            t.direct = j.direct;
            t.align = 4096;
            t.off = j.off;
            t.len = j.len;
            t.need = j.skew + j.need;
            t.drop_cache = j.drop_cache;
            if (j.need == 0) {
                t.need = 0;
                t.len = 0;
                t.dst = nullptr;
            } else if (j.dst != nullptr) {
                t.dst = j.dst;
            } else {
                const size_t need_cap = std::max<size_t>(4096, (j.len + 4095u) & ~size_t(4095u));
                if (bounce_bufs_[i].size() < need_cap) bounce_bufs_[i].reset(need_cap, 4096);
                t.dst = bounce_bufs_[i].data();
            }
            if (t.direct && t.fd_buf >= 0 && t.need > 0 &&
                ((t.off % 4096u) != 0 || (t.len % 4096u) != 0 || (reinterpret_cast<uintptr_t>(t.dst) % 4096u) != 0)) {
                t.fd = t.fd_buf;
                t.direct = false;
                t.len = t.need;
            }
            batch_.tasks.push_back(t);
        }
        if (!ring_->submit_async(batch_)) {
            batch_.reset();
            if (allow_fallback) {
                disabled_ = true;
                ++fallbacks_;
            }
            return false;
        }
        return true;
    }

    std::unique_ptr<Dsv41IoUring> ring_;
    Dsv41IoUring::AsyncBatch batch_;
    std::vector<Dsv41AlignedBuffer> bounce_bufs_;
#endif
    unsigned qd_ = kDefaultQd;
    bool disabled_ = false;
    bool active_batch_ = false;
    bool all_direct_dst_ = true;
    const MoeReadJobDesc* jobs_ = nullptr;
    size_t n_jobs_ = 0;
    size_t slice_begin_ = 0;
    size_t slice_end_ = 0;
    size_t slice_cap_ = 0;
    uint64_t batches_ = 0;
    uint64_t fallbacks_ = 0;
    size_t peak_inflight_ = 0;
};

// ---- 5. Selective decode PRE_COLD lookahead predictor + bounded staging --------------------------------------------

class MoePreColdPredictor {
public:
    static constexpr int kDefaultMaxExperts = 4;

    void init(int num_layers, int max_experts = kDefaultMaxExperts) {
        if (num_layers < 0) throw std::invalid_argument("MoePreColdPredictor: negative num_layers");
        prev_routed_.assign((size_t)num_layers, {});
        lookahead_.configure(std::clamp(max_experts, 1, 8));
    }

    void reset() {
        for (auto& v : prev_routed_) v.clear();
        lookahead_.reset();
        issued_layers_ = 0;
    }

    void record_route(int layer, const int* experts, int n) {
        if (layer < 0 || layer >= (int)prev_routed_.size() || !experts || n <= 0) return;
        auto& dst = prev_routed_[(size_t)layer];
        dst.clear();
        dst.reserve((size_t)n);
        for (int i = 0; i < n; ++i) {
            const int e = experts[i];
            if (e >= 0 && std::find(dst.begin(), dst.end(), e) == dst.end()) dst.push_back(e);
        }
    }

    template <class ColdPred>
    std::vector<int> predict_cold(int next_layer, ColdPred&& is_cold) {
        if (next_layer < 0 || next_layer >= (int)prev_routed_.size()) return {};
        if (!lookahead_.begin_layer()) return {};
        std::vector<int> preds =
            dsv41_filter_decode_lookahead(prev_routed_[(size_t)next_layer], (size_t)lookahead_.max_experts(), is_cold);
        if (!preds.empty()) ++issued_layers_;
        return preds;
    }

    void note_outcome(size_t issued, size_t hits, uint64_t wasted_bytes) {
        if (issued == 0) return;
        lookahead_.record(issued, hits, wasted_bytes);
    }

    int max_experts() const noexcept { return lookahead_.max_experts(); }
    uint64_t issued() const noexcept { return lookahead_.issued(); }
    uint64_t hits() const noexcept { return lookahead_.hits(); }
    uint64_t wasted_bytes() const noexcept { return lookahead_.wasted_bytes(); }
    uint64_t paused_events() const noexcept { return lookahead_.pause_events(); }
    bool paused() const noexcept { return lookahead_.paused(); }
    double useful_pct() const noexcept { return lookahead_.useful_pct(); }
    uint64_t issued_layers() const noexcept { return issued_layers_; }

private:
    std::vector<std::vector<int>> prev_routed_;
    Dsv41DecodeLookahead lookahead_;
    uint64_t issued_layers_ = 0;
};

// Bounded host staging for decode PRE_COLD lookahead (max_experts * slot_bytes, 4 KiB aligned).
// Keeps predicted cold experts out of Tier-2 RAM until the next layer's router confirms a hit, so mispredictions
// never evict a warm Tier-2 resident.
struct MoePreColdStage {
    int max_experts = 0;
    size_t slot_bytes = 0;
    int target_layer = -1;
    std::vector<int> experts;
    std::vector<uint8_t*> slot_ptrs;
    std::vector<MoeReadJobDesc> jobs;
    std::vector<size_t> job_begin, job_end;
    std::vector<Dsv41AlignedBuffer> bufs;
    bool pending = false;

    void init(int cap, size_t sb) {
        max_experts = std::max(0, cap);
        slot_bytes = sb;
        bufs.resize((size_t)max_experts);
        slot_ptrs.resize((size_t)max_experts, nullptr);
        for (int i = 0; i < max_experts; ++i) {
            bufs[(size_t)i].reset(slot_bytes, 4096);
            slot_ptrs[(size_t)i] = bufs[(size_t)i].data();
        }
        clear();
    }
    void clear() {
        target_layer = -1;
        experts.clear();
        jobs.clear();
        job_begin.clear();
        job_end.clear();
        pending = false;
    }
};

// Compact runtime extension state kept out of qwen4_model.hpp to respect G6 header budget.
struct Q4MoeTierExt {
    bool io_uring_req = true;
    bool exclusive_slab = true;
    bool bcs1_req = true;
    bool bcs1 = false;
    bool pre_cold_on = false;
    bool demote_pending = false;
    bool union_on = false;              // union residency (qwen4_moe_union.hpp)
    bool union_covers = false;          // VRAM + tier-2 slots hold every expert
    uint64_t union_evictions_seen = UINT64_MAX;
    void* d_demote_stage = nullptr;
    size_t demote_slot_bytes = 0;
    int demote_stage_cap = 0;
    std::vector<int> demote_holds;
    std::vector<int> promoted_evict_keys;
    std::vector<std::vector<size_t>> demote_stage_off;
    uint64_t demotes_issued = 0;
    uint64_t demotes_skipped_resident = 0;
    uint64_t demotes_skipped_cap = 0;
    uint64_t promoted_evicts = 0;
    uint64_t bcs1_h2d_waves = 0;
    uint64_t bcs1_d2h_demotes = 0;
    MoePreColdPredictor pre_cold_pred;
    MoePreColdStage pre_cold_stage;
    MoeIoUringBackend pre_cold_ring{16, true};
};

}  // namespace xe2
