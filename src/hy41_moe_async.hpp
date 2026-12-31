// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Hy4.1-flash async 3-tier MoE & zero-sync runtime helpers (pure host, header-only):
//   1. Hy41ColdExpertPool   — 128-QD io_uring + 8-16T parallel O_DIRECT cold expert loader
//   2. prewarm_experts()    — startup parallel O_DIRECT pre-warmer for VRAM + pinned host RAM slabs
//   3. Hy41BcsExpertMover   — batched BCS1 (h2d_bcs2 / h2d_bcs + ccs_wait) async H2D helper
//   4. Hy41EngramPrefetch   — condition_variable background worker prefetching Engram layers {1,11,21,31}

#include "dsv41_engram_coalesce.hpp"
#include "qwen4_moe_iouring_policy.hpp"
#include "qwen4_moe_tiers.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xe2 {

struct Hy41ColdReadReq {
    int moe_layer = 0;           // stage-local MoE layer index [0, cold_layers.size())
    int expert_id = 0;           // routed expert id [0, E)
    uint8_t* dst_base = nullptr; // destination buffer (>= expert_slot_bytes)
};

struct Hy41PrewarmResult {
    int vram_loaded = 0;
    int host_loaded = 0;
    double elapsed_ms = 0.0;
};

// Parallel O_DIRECT / io_uring cold-expert loader for Hy4.1's 4-tensor INT4 g128 routed experts.
// Borrows shard FDs owned by Hy41Engine (never closes them).
class Hy41ColdExpertPool {
public:
    static constexpr size_t kMaxUringWaveBytes = 64ULL << 20;
    static constexpr size_t kMaxUringWaveTasks = 128;

    Hy41ColdExpertPool(std::vector<std::array<MoeColdRow, 4>> cold_layers,
                       std::array<size_t, 4> expert_off,
                       std::array<size_t, 4> expert_bytes,
                       std::vector<int> shard_fds_buf,
                       std::vector<int> shard_fds_dir,
                       std::vector<size_t> shard_align,
                       int num_threads = 12,
                       bool use_io_uring = true)
        : cold_layers_(std::move(cold_layers)), expert_off_(expert_off), expert_bytes_(expert_bytes),
          fds_buf_(std::move(shard_fds_buf)), fds_dir_(std::move(shard_fds_dir)),
          shard_align_(std::move(shard_align)), num_threads_(std::max(1, std::min(num_threads, 16))) {
        max_aligned_tensor_bytes_ = 4096;
        for (int t = 0; t < 4; ++t) {
            max_aligned_tensor_bytes_ =
                std::max(max_aligned_tensor_bytes_, (size_t)dsv41_align_up_u64(4096 + expert_bytes_[t], 4096));
        }
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (use_io_uring) {
            auto r = std::make_unique<Dsv41IoUring>((unsigned)kMaxUringWaveTasks);
            if (r->valid()) uring_ = std::move(r);
        }
#else
        (void)use_io_uring;
#endif
    }

    ~Hy41ColdExpertPool() {
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            stop_ = true;
        }
        work_cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    Hy41ColdExpertPool(const Hy41ColdExpertPool&) = delete;
    Hy41ColdExpertPool& operator=(const Hy41ColdExpertPool&) = delete;

    bool io_uring_active() const noexcept {
#ifdef DSV41_HAVE_LINUX_IO_URING
        return uring_ != nullptr && uring_->valid();
#else
        return false;
#endif
    }
    void force_disable_io_uring() noexcept {
#ifdef DSV41_HAVE_LINUX_IO_URING
        std::lock_guard<std::mutex> lk(batch_mu_);
        uring_.reset();
#endif
    }
    int num_threads() const noexcept { return num_threads_; }
    int num_moe_layers() const noexcept { return (int)cold_layers_.size(); }
    uint64_t total_experts_read() const noexcept { return total_experts_read_.load(std::memory_order_relaxed); }
    uint64_t total_bytes_read() const noexcept { return total_bytes_read_.load(std::memory_order_relaxed); }

    // Reads all requested experts in parallel (128-QD io_uring, or persistent worker pool fallback).
    void read_batch(const Hy41ColdReadReq* reqs, size_t n_reqs) {
        if (n_reqs == 0) return;
        if (!reqs) throw std::invalid_argument("Hy41ColdExpertPool::read_batch: null reqs");
        std::lock_guard<std::mutex> batch_lk(batch_mu_);

        std::vector<TensorTask> tasks;
        tasks.reserve(n_reqs * 4);
        uint64_t payload_bytes = 0;

        for (size_t i = 0; i < n_reqs; ++i) {
            const auto& req = reqs[i];
            if (req.moe_layer < 0 || (size_t)req.moe_layer >= cold_layers_.size())
                throw std::out_of_range("Hy41ColdExpertPool: moe_layer out of range");
            if (!req.dst_base) throw std::invalid_argument("Hy41ColdExpertPool: null dst_base");
            const auto& rows = cold_layers_[(size_t)req.moe_layer];
            for (int t = 0; t < 4; ++t) {
                const auto& cr = rows[(size_t)t];
                if (cr.file_idx >= fds_buf_.size())
                    throw std::out_of_range("Hy41ColdExpertPool: shard file_idx out of range");
                const int fd_buf = fds_buf_[cr.file_idx];
                const int fd_dir = (cr.file_idx < fds_dir_.size()) ? fds_dir_[cr.file_idx] : -1;
                if (fd_buf < 0 && fd_dir < 0) throw std::runtime_error("Hy41ColdExpertPool: shard has no open fd");
                const size_t align = (cr.file_idx < shard_align_.size() && shard_align_[cr.file_idx] >= 512)
                                         ? shard_align_[cr.file_idx] : 4096;
                const uint64_t exact_off = cr.base_off + (uint64_t)req.expert_id * (uint64_t)cr.per_expert;
                TensorTask tt;
                tt.file_idx = cr.file_idx;
                tt.fd_buf = fd_buf;
                tt.direct = (fd_dir >= 0);
                tt.fd = tt.direct ? fd_dir : fd_buf;
                tt.align = (uint32_t)align;
                tt.per_expert = cr.per_expert;
                tt.dst = req.dst_base + expert_off_[(size_t)t];
                if (tt.direct) {
                    tt.off = exact_off & ~(uint64_t)(align - 1);
                    tt.skew = (size_t)(exact_off - tt.off);
                    tt.len = (size_t)dsv41_align_up_u64(tt.skew + cr.per_expert, align);
                    tt.need = tt.skew + cr.per_expert;
                } else {
                    tt.off = exact_off;
                    tt.skew = 0;
                    tt.len = cr.per_expert;
                    tt.need = cr.per_expert;
                }
                tasks.push_back(tt);
                payload_bytes += (uint64_t)cr.per_expert;
            }
        }

        std::sort(tasks.begin(), tasks.end(), [](const TensorTask& a, const TensorTask& b) {
            return a.file_idx != b.file_idx ? a.file_idx < b.file_idx : a.off < b.off;
        });

        size_t pos = 0;
#ifdef DSV41_HAVE_LINUX_IO_URING
        if (uring_ && uring_->valid()) pos = run_uring_waves(tasks);
#endif
        if (pos < tasks.size()) run_worker_pool(tasks.data() + pos, tasks.size() - pos);
        total_experts_read_.fetch_add(n_reqs, std::memory_order_relaxed);
        total_bytes_read_.fetch_add(payload_bytes, std::memory_order_relaxed);
    }

    // Startup parallel pre-warmer: fills VRAM slab (exclusively first) then pinned Host RAM slab
    // round-robin across all MoE layers (or priority_keys first) using parallel O_DIRECT waves.
    template <class UploadFn, class SyncFn>
    Hy41PrewarmResult prewarm_experts(int n_experts_per_layer, MoeHostTier* vram_lru, MoeHostTier* host_lru,
                                      const std::vector<void*>& host_chunks, int slots_per_host_chunk,
                                      size_t expert_slot_bytes, UploadFn&& upload_to_vram, SyncFn&& sync_vram,
                                      std::span<const int32_t> priority_keys = {}, int wave_size = 32) {
        const auto t0 = std::chrono::steady_clock::now();
        Hy41PrewarmResult res;
        const int L = (int)cold_layers_.size(), E = n_experts_per_layer;
        if (L <= 0 || E <= 0 || expert_slot_bytes == 0) return res;

        const int total_keys = L * E;
        const int want_vram = vram_lru ? vram_lru->free_count() : 0;
        const int want_host = (host_lru && !host_chunks.empty() && slots_per_host_chunk > 0) ? host_lru->free_count() : 0;
        const int want_total = std::min(total_keys, want_vram + want_host);
        if (want_total <= 0) return res;

        std::vector<int32_t> plan;
        plan.reserve((size_t)want_total);
        std::vector<uint8_t> seen((size_t)total_keys, 0);
        auto try_add = [&](int32_t key) {
            if ((int)plan.size() >= want_total || key < 0 || key >= total_keys || seen[(size_t)key]) return;
            if ((vram_lru && vram_lru->lookup(key) >= 0) || (host_lru && host_lru->lookup(key) >= 0)) return;
            seen[(size_t)key] = 1;
            plan.push_back(key);
        };
        for (int32_t k : priority_keys) try_add(k);
        for (int e = 0; e < E && (int)plan.size() < want_total; ++e)
            for (int l = 0; l < L && (int)plan.size() < want_total; ++l) try_add(l * E + e);

        const int wcap = std::max(1, wave_size);
        size_t idx = 0;

        auto release_holds = [](MoeHostTier& tier, const std::vector<int>& slots) {
            for (int s : slots) tier.release_hold(s);
        };

        if (want_vram > 0 && idx < plan.size()) {
            const int take_vram = std::min(want_vram, (int)(plan.size() - idx));
            const int buf_slots = std::min(wcap, take_vram);
            Dsv41AlignedBuffer wave_buf;
            wave_buf.reset((size_t)buf_slots * expert_slot_bytes, 4096);
            std::vector<Hy41ColdReadReq> reqs;
            std::vector<int> vslots;
            int done_v = 0;
            while (done_v < take_vram) {
                const int batch = std::min(buf_slots, take_vram - done_v);
                reqs.clear();
                vslots.clear();
                for (int b = 0; b < batch; ++b) {
                    const int vs = vram_lru->take_free();
                    if (vs < 0) break;
                    vram_lru->acquire_hold(vs);
                    const int32_t key = plan[idx + (size_t)done_v + (size_t)b];
                    reqs.push_back({key / E, key % E, wave_buf.data() + (size_t)b * expert_slot_bytes});
                    vslots.push_back(vs);
                }
                if (reqs.empty()) break;
                try {
                    read_batch(reqs.data(), reqs.size());
                    for (size_t b = 0; b < reqs.size(); ++b) {
                        upload_to_vram(vslots[b], reqs[b].dst_base, expert_slot_bytes);
                        vram_lru->assign(vslots[b], plan[idx + (size_t)done_v + b]);
                    }
                    sync_vram();
                } catch (...) {
                    release_holds(*vram_lru, vslots);
                    throw;
                }
                release_holds(*vram_lru, vslots);
                done_v += (int)reqs.size();
                res.vram_loaded += (int)reqs.size();
            }
            idx += (size_t)done_v;
        }

        if (want_host > 0 && idx < plan.size()) {
            const int take_host = std::min(want_host, (int)(plan.size() - idx));
            std::vector<Hy41ColdReadReq> reqs;
            std::vector<int> hslots;
            int done_h = 0;
            while (done_h < take_host) {
                const int batch = std::min(wcap, take_host - done_h);
                reqs.clear();
                hslots.clear();
                for (int b = 0; b < batch; ++b) {
                    const int hs = host_lru->take_free();
                    if (hs < 0) break;
                    host_lru->acquire_hold(hs);
                    uint8_t* ptr = static_cast<uint8_t*>(host_chunks[(size_t)(hs / slots_per_host_chunk)]) +
                                   (size_t)(hs % slots_per_host_chunk) * expert_slot_bytes;
                    const int32_t key = plan[idx + (size_t)done_h + (size_t)b];
                    reqs.push_back({key / E, key % E, ptr});
                    hslots.push_back(hs);
                }
                if (reqs.empty()) break;
                try {
                    read_batch(reqs.data(), reqs.size());
                    for (size_t b = 0; b < reqs.size(); ++b)
                        host_lru->assign(hslots[b], plan[idx + (size_t)done_h + b]);
                } catch (...) {
                    release_holds(*host_lru, hslots);
                    throw;
                }
                release_holds(*host_lru, hslots);
                done_h += (int)reqs.size();
                res.host_loaded += (int)reqs.size();
            }
        }

        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

private:
    struct TensorTask {
        uint32_t file_idx = 0;
        int fd = -1, fd_buf = -1;
        bool direct = false;
        uint32_t align = 4096;
        uint64_t off = 0;
        size_t len = 0, need = 0, skew = 0, per_expert = 0;
        uint8_t* dst = nullptr;
    };

#ifdef DSV41_HAVE_LINUX_IO_URING
    size_t run_uring_waves(const std::vector<TensorTask>& tasks) {
        size_t pos = 0;
        std::vector<Dsv41ReadTask> utasks;
        utasks.reserve(kMaxUringWaveTasks);
        while (pos < tasks.size()) {
            utasks.clear();
            size_t wave_bytes = 0, end = pos;
            while (end < tasks.size() && (end - pos) < kMaxUringWaveTasks) {
                const size_t t_bytes = (size_t)dsv41_align_up_u64(tasks[end].len, 4096);
                if (end > pos && wave_bytes + t_bytes > kMaxUringWaveBytes) break;
                wave_bytes += t_bytes;
                ++end;
            }
            if (uring_bounce_.size() < wave_bytes) uring_bounce_.reset(wave_bytes, 4096);
            size_t boff = 0;
            for (size_t i = pos; i < end; ++i) {
                const auto& tt = tasks[i];
                utasks.push_back({tt.fd, tt.fd_buf, tt.direct, tt.align, tt.off, tt.len, tt.need,
                                  uring_bounce_.data() + boff, true});
                boff += (size_t)dsv41_align_up_u64(tt.len, 4096);
            }
            std::string err;
            const bool ran = uring_->run(
                utasks,
                [&](size_t li) {
                    const auto& tt = tasks[pos + li];
                    std::memcpy(tt.dst, utasks[li].dst + tt.skew, tt.per_expert);
                },
                nullptr, err);
            if (!ran) { uring_.reset(); return pos; }
            if (!err.empty()) throw std::runtime_error("Hy41ColdExpertPool: " + err);
            pos = end;
        }
        return pos;
    }
#endif

    void run_worker_pool(const TensorTask* tasks, size_t n_tasks) {
        std::unique_lock<std::mutex> lk(pool_mu_);
        if (workers_.empty()) {
            workers_.reserve((size_t)num_threads_);
            for (int i = 0; i < num_threads_; ++i) workers_.emplace_back([this] { worker_loop(); });
        }
        cur_tasks_ = tasks;
        cur_n_ = n_tasks;
        next_task_.store(0, std::memory_order_relaxed);
        remaining_.store((size_t)workers_.size(), std::memory_order_release);
        batch_err_ = nullptr;
        ++batch_gen_;
        work_cv_.notify_all();
        done_cv_.wait(lk, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
        std::exception_ptr err = batch_err_;
        cur_tasks_ = nullptr;
        cur_n_ = 0;
        lk.unlock();
        if (err) std::rethrow_exception(err);
    }

    void worker_loop() {
        Dsv41AlignedBuffer bounce;
        uint64_t my_gen = 0;
        for (;;) {
            const TensorTask* tasks = nullptr;
            size_t n_tasks = 0;
            {
                std::unique_lock<std::mutex> lk(pool_mu_);
                work_cv_.wait(lk, [this, my_gen] { return stop_ || batch_gen_ != my_gen; });
                if (stop_) return;
                my_gen = batch_gen_;
                tasks = cur_tasks_;
                n_tasks = cur_n_;
            }
            if (bounce.size() < max_aligned_tensor_bytes_) bounce.reset(max_aligned_tensor_bytes_, 4096);
            for (;;) {
                const size_t ti = next_task_.fetch_add(1, std::memory_order_relaxed);
                if (ti >= n_tasks) break;
                const auto& tt = tasks[ti];
                try {
                    if (bounce.size() < tt.len) bounce.reset((size_t)dsv41_align_up_u64(tt.len, 4096), 4096);
                    Dsv41ReadTask rt{tt.fd, tt.fd_buf, tt.direct, tt.align, tt.off, tt.len, tt.need, bounce.data(), true};
                    dsv41_read_task(rt);
                    std::memcpy(tt.dst, bounce.data() + tt.skew, tt.per_expert);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(pool_mu_);
                    if (!batch_err_) batch_err_ = std::current_exception();
                }
            }
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(pool_mu_);
                done_cv_.notify_one();
            }
        }
    }

    std::vector<std::array<MoeColdRow, 4>> cold_layers_;
    std::array<size_t, 4> expert_off_{}, expert_bytes_{};
    std::vector<int> fds_buf_, fds_dir_;
    std::vector<size_t> shard_align_;
    size_t max_aligned_tensor_bytes_ = 4096;
    int num_threads_ = 12;
    std::mutex batch_mu_;
#ifdef DSV41_HAVE_LINUX_IO_URING
    std::unique_ptr<Dsv41IoUring> uring_;
    Dsv41AlignedBuffer uring_bounce_;
#endif
    std::mutex pool_mu_;
    std::condition_variable work_cv_, done_cv_;
    std::vector<std::thread> workers_;
    const TensorTask* cur_tasks_ = nullptr;
    size_t cur_n_ = 0;
    std::atomic<size_t> next_task_{0}, remaining_{0};
    uint64_t batch_gen_ = 0;
    bool stop_ = false;
    std::exception_ptr batch_err_;
    std::atomic<uint64_t> total_experts_read_{0}, total_bytes_read_{0};
};

// ---- Batched BCS1 / BCS0 async H2D mover (overlaps missed-expert PCIe H2D with CCS compute) -------------------------

struct Hy41BcsTransfer {
    void* dst_dev = nullptr;
    const void* src_host = nullptr;
    size_t bytes = 0;
};

template <class Rt>
class Hy41BcsExpertMover {
    static constexpr bool kHasGpuHandoff = requires(Rt& r, uint32_t n) {
        r.init_copy_gpu_events(n);
        r.copy_handoff_event(n);
        r.ccs_reset_event(r.copy_handoff_event(n));
        r.bcs_reset_event(r.copy_handoff_event(n), Rt::BcsLane::Bcs0);
    };

public:
    bool init(Rt& rt, bool request_bcs1 = true, uint32_t ev_base = 0) {
        ev_base_ = ev_base;
        if (!rt.has_copy_engine()) (void)rt.init_copy_engine(ev_base_ + 2u);
        engine_ = moe_select_copy_engine({request_bcs1, rt.has_copy_engine(), rt.has_dual_copy_engine()});
        use_gpu_events_ = false;
        if constexpr (kHasGpuHandoff) {
            if (engine_ != MoeCopyEngine::ComputeList) {
                use_gpu_events_ = rt.init_copy_gpu_events(ev_base_ + 2u);
            }
        }
        pending_ = false;
        return engine_ != MoeCopyEngine::ComputeList;
    }

    MoeCopyEngine engine() const noexcept { return engine_; }
    bool active() const noexcept { return engine_ != MoeCopyEngine::ComputeList; }
    bool using_bcs1() const noexcept { return engine_ == MoeCopyEngine::Bcs1; }
    bool using_gpu_events() const noexcept { return use_gpu_events_; }
    bool pending() const noexcept { return pending_; }
    uint64_t batches_submitted() const noexcept { return batches_; }
    uint64_t bytes_transferred() const noexcept { return bytes_; }

    void submit_batch(Rt& rt, const Hy41BcsTransfer* xfers, size_t n_xfers, bool wait_ccs_first = true) {
        if (n_xfers == 0) { pending_ = false; return; }
        if (engine_ == MoeCopyEngine::ComputeList) {
            for (size_t i = 0; i < n_xfers; ++i) {
                rt.h2d(xfers[i].dst_dev, xfers[i].src_host, xfers[i].bytes);
                bytes_ += xfers[i].bytes;
            }
            ++batches_;
            pending_ = false;
            return;
        }
        if constexpr (kHasGpuHandoff) {
            if (use_gpu_events_) {
                auto ev_ccs = rt.copy_handoff_event(ev_base_);
                auto ev_bcs = rt.copy_handoff_event(ev_base_ + 1u);
                if (wait_ccs_first) {
                    rt.ccs_barrier_signal(ev_ccs);
                    if (engine_ == MoeCopyEngine::Bcs1) {
                        rt.bcs2_wait(ev_ccs);
                        rt.bcs_reset_event(ev_ccs, Rt::BcsLane::Bcs1);
                    } else {
                        rt.bcs_wait(ev_ccs);
                        rt.bcs_reset_event(ev_ccs, Rt::BcsLane::Bcs0);
                    }
                }
                for (size_t i = 0; i < n_xfers; ++i) {
                    auto sig = (i + 1 == n_xfers) ? ev_bcs : decltype(ev_bcs){nullptr};
                    if (engine_ == MoeCopyEngine::Bcs1) rt.h2d_bcs2(xfers[i].dst_dev, xfers[i].src_host, xfers[i].bytes, sig);
                    else rt.h2d_bcs(xfers[i].dst_dev, xfers[i].src_host, xfers[i].bytes, sig);
                    bytes_ += xfers[i].bytes;
                }
                ++batches_;
                pending_ = true;
                return;
            }
        }
        auto ev_ccs = rt.copy_event(ev_base_);
        auto ev_bcs = rt.copy_event(ev_base_ + 1u);
        rt.event_host_reset(ev_ccs);
        rt.event_host_reset(ev_bcs);
        if (wait_ccs_first) {
            rt.ccs_barrier_signal(ev_ccs);
            if (engine_ == MoeCopyEngine::Bcs1) rt.bcs2_wait(ev_ccs);
            else rt.bcs_wait(ev_ccs);
        }
        for (size_t i = 0; i < n_xfers; ++i) {
            auto sig = (i + 1 == n_xfers) ? ev_bcs : decltype(ev_bcs){nullptr};
            if (engine_ == MoeCopyEngine::Bcs1) rt.h2d_bcs2(xfers[i].dst_dev, xfers[i].src_host, xfers[i].bytes, sig);
            else rt.h2d_bcs(xfers[i].dst_dev, xfers[i].src_host, xfers[i].bytes, sig);
            bytes_ += xfers[i].bytes;
        }
        ++batches_;
        pending_ = true;
    }

    // Pure GPU-side wait on CCS (zero host sync!) before launching newly-transferred experts.
    void wait_ccs(Rt& rt) {
        if (!pending_) return;
        if constexpr (kHasGpuHandoff) {
            if (use_gpu_events_) {
                auto ev_bcs = rt.copy_handoff_event(ev_base_ + 1u);
                rt.ccs_wait(ev_bcs);
                rt.ccs_reset_event(ev_bcs);
                pending_ = false;
                return;
            }
        }
        rt.ccs_wait(rt.copy_event(ev_base_ + 1u));
        pending_ = false;
    }

private:
    MoeCopyEngine engine_ = MoeCopyEngine::ComputeList;
    uint32_t ev_base_ = 0;
    bool use_gpu_events_ = false;
    bool pending_ = false;
    uint64_t batches_ = 0, bytes_ = 0;
};

// ---- Background Engram prefetch worker (std::condition_variable, zero host sleep) -----------------------------------

class Hy41EngramPrefetch {
public:
    using FetchFn = std::function<void(int el, const int64_t* row_ids, int count, uint16_t* dst)>;
    using BatchFetchFn = std::function<void(int M, int n_heads, const int64_t* rows,
                                            uint16_t* const* dsts, int first_el, int last_el)>;

    Hy41EngramPrefetch(FetchFn fetch_fn, int n_engram_layers, int n_heads, int head_dim)
        : fetch_fn_(std::move(fetch_fn)), n_layers_(n_engram_layers), n_heads_(n_heads), head_dim_(head_dim),
          bufs_((size_t)std::max(0, n_engram_layers)), dst_ptrs_((size_t)std::max(0, n_engram_layers), nullptr),
          state_((size_t)std::max(0, n_engram_layers), LayerState::Idle) {
        if (!fetch_fn_ || n_layers_ <= 0 || n_heads_ <= 0 || head_dim_ <= 0)
            throw std::invalid_argument("Hy41EngramPrefetch: invalid geometry or null fetch_fn");
        worker_ = std::thread([this] { worker_loop(); });
    }

    Hy41EngramPrefetch(BatchFetchFn batch_fetch_fn, int n_engram_layers, int n_heads, int head_dim)
        : batch_fetch_fn_(std::move(batch_fetch_fn)), n_layers_(n_engram_layers), n_heads_(n_heads), head_dim_(head_dim),
          bufs_((size_t)std::max(0, n_engram_layers)), dst_ptrs_((size_t)std::max(0, n_engram_layers), nullptr),
          state_((size_t)std::max(0, n_engram_layers), LayerState::Idle) {
        if (!batch_fetch_fn_ || n_layers_ <= 0 || n_heads_ <= 0 || head_dim_ <= 0)
            throw std::invalid_argument("Hy41EngramPrefetch: invalid geometry or null batch_fetch_fn");
        worker_ = std::thread([this] { worker_loop(); });
    }

    template <class Store>
    static std::unique_ptr<Hy41EngramPrefetch> from_store(Store& store, int n_heads) {
        if constexpr (requires(Store& s, int M, int nh, const int64_t* r, uint16_t* const* d, int lo, int hi) {
                          s.fetch_all_layers(M, nh, r, d, lo, hi);
                      }) {
            return std::make_unique<Hy41EngramPrefetch>(
                BatchFetchFn([&store](int M, int nh, const int64_t* r, uint16_t* const* d, int lo, int hi) {
                    store.fetch_all_layers(M, nh, r, d, lo, hi);
                }),
                store.num_layers(), n_heads, store.head_dim());
        } else {
            return std::make_unique<Hy41EngramPrefetch>(
                FetchFn([&store](int el, const int64_t* r, int c, uint16_t* d) { store.fetch_rows(el, r, c, d); }),
                store.num_layers(), n_heads, store.head_dim());
        }
    }

    // Shared factory for multi-rank TP consumption: retains shared_ptr<Store> for worker lifetime and uses
    // single-batch fetch_all_layers() when Store provides it.
    template <class Store>
    static std::shared_ptr<Hy41EngramPrefetch> from_store_shared(std::shared_ptr<Store> store, int n_heads) {
        if (!store) throw std::invalid_argument("Hy41EngramPrefetch::from_store_shared: null store");
        const int nl = store->num_layers();
        const int hd = store->head_dim();
        if constexpr (requires(Store& s, int M, int nh, const int64_t* r, uint16_t* const* d, int lo, int hi) {
                          s.fetch_all_layers(M, nh, r, d, lo, hi);
                      }) {
            return std::make_shared<Hy41EngramPrefetch>(
                BatchFetchFn([st = std::move(store)](int M, int nh, const int64_t* r, uint16_t* const* d, int lo, int hi) {
                    st->fetch_all_layers(M, nh, r, d, lo, hi);
                }),
                nl, n_heads, hd);
        } else {
            return std::make_shared<Hy41EngramPrefetch>(
                FetchFn([st = std::move(store)](int el, const int64_t* r, int c, uint16_t* d) {
                    st->fetch_rows(el, r, c, d);
                }),
                nl, n_heads, hd);
        }
    }

    ~Hy41EngramPrefetch() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            cancel_gen_ = work_gen_;
        }
        work_cv_.notify_all();
        done_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    Hy41EngramPrefetch(const Hy41EngramPrefetch&) = delete;
    Hy41EngramPrefetch& operator=(const Hy41EngramPrefetch&) = delete;

    // Starts prefetching Engram layers [first_el, last_el) for M tokens (layout: [(t * n_layers + el) * n_heads + h]).
    // When pinned_dsts != nullptr and pinned_dsts[el] != nullptr, writes directly into pinned_dsts[el] (zero memcpy)
    // and wait_layer(el) returns pinned_dsts[el]. Returns the new chunk_id (0 if [first_el, last_el) is empty).
    uint64_t start_chunk_into(int M, const int64_t* engram_rows, uint16_t* const* pinned_dsts,
                              int first_el = 0, int last_el = -1) {
        if (M <= 0 || !engram_rows) throw std::invalid_argument("Hy41EngramPrefetch::start_chunk_into: invalid args");
        const int lo = std::max(0, first_el);
        const int hi = (last_el < 0) ? n_layers_ : std::min(last_el, n_layers_);
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return !active_; });
        cur_M_ = M;
        first_el_ = lo;
        last_el_ = hi;
        rows_copy_.assign(engram_rows, engram_rows + (size_t)M * (size_t)n_layers_ * (size_t)n_heads_);
        layer_elems_ = (size_t)M * (size_t)n_heads_ * (size_t)head_dim_;
        for (int el = 0; el < n_layers_; ++el) {
            if (el >= lo && el < hi) {
                if (pinned_dsts != nullptr && pinned_dsts[el] != nullptr) {
                    dst_ptrs_[(size_t)el] = pinned_dsts[el];
                } else {
                    bufs_[(size_t)el].resize(layer_elems_);
                    dst_ptrs_[(size_t)el] = bufs_[(size_t)el].data();
                }
                state_[(size_t)el] = LayerState::Pending;
            } else {
                dst_ptrs_[(size_t)el] = nullptr;
                state_[(size_t)el] = LayerState::Idle;
            }
        }
        err_ = nullptr;
        active_ = (lo < hi);
        uint64_t cid = 0;
        if (active_) {
            cid = ++work_gen_;
            published_gen_.store(cid, std::memory_order_release);
            lk.unlock();
            work_cv_.notify_one();
        }
        return cid;
    }

    // Backward-compatible chunk starter using internal host buffers.
    uint64_t start_chunk(int M, const int64_t* engram_rows, int first_el = 0, int last_el = -1) {
        return start_chunk_into(M, engram_rows, nullptr, first_el, last_el);
    }

    // Thread-safe for concurrent multi-rank callers (e.g. TP=2 Rank 0 and Rank 1 reading the same chunk).
    // If expected_chunk_id > 0, waits until chunk_id >= expected_chunk_id before checking layer readiness.
    const uint16_t* wait_layer(int el, size_t* out_elems = nullptr, uint64_t expected_chunk_id = 0) {
        if (el < 0 || el >= n_layers_) throw std::out_of_range("Hy41EngramPrefetch::wait_layer: el out of range");
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this, el, expected_chunk_id] {
            if (stop_) return true;
            if (expected_chunk_id > 0 && work_gen_ < expected_chunk_id) return false;
            return state_[(size_t)el] != LayerState::Pending;
        });
        if (expected_chunk_id > 0 && work_gen_ > expected_chunk_id)
            throw std::logic_error("Hy41EngramPrefetch::wait_layer: chunk superseded");
        if (state_[(size_t)el] == LayerState::Failed) {
            std::exception_ptr e = err_;
            lk.unlock();
            if (e) std::rethrow_exception(e);
            throw std::runtime_error("Hy41EngramPrefetch: worker failed");
        }
        if (state_[(size_t)el] != LayerState::Ready)
            throw std::logic_error("Hy41EngramPrefetch::wait_layer: layer was not scheduled");
        if (out_elems) *out_elems = layer_elems_;
        return dst_ptrs_[(size_t)el];
    }

    // Waits until all scheduled layers in the current (or expected_chunk_id) chunk finish; rethrows worker errors.
    void wait_all(uint64_t expected_chunk_id = 0) {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this, expected_chunk_id] {
            if (stop_) return true;
            if (expected_chunk_id > 0 && work_gen_ < expected_chunk_id) return false;
            return !active_;
        });
        if (expected_chunk_id > 0 && work_gen_ > expected_chunk_id)
            throw std::logic_error("Hy41EngramPrefetch::wait_all: chunk superseded");
        if (err_) {
            std::exception_ptr e = err_;
            lk.unlock();
            std::rethrow_exception(e);
        }
    }

    void cancel() {
        std::unique_lock<std::mutex> lk(mu_);
        cancel_gen_ = work_gen_;
        done_cv_.wait(lk, [this] { return !active_; });
    }
    void drain() {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return !active_; });
    }
    uint64_t current_chunk_id() const noexcept { return published_gen_.load(std::memory_order_acquire); }
    bool is_batched() const noexcept { return static_cast<bool>(batch_fetch_fn_); }
    uint64_t layers_prefetched() const noexcept { return layers_prefetched_.load(std::memory_order_relaxed); }

private:
    enum class LayerState : uint8_t { Idle, Pending, Ready, Failed };

    void worker_loop() {
        uint64_t seen_gen = 0;
        for (;;) {
            int M = 0, lo = 0, hi = 0;
            uint64_t gen = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                work_cv_.wait(lk, [this, seen_gen] { return stop_ || work_gen_ != seen_gen; });
                if (stop_) return;
                gen = seen_gen = work_gen_;
                M = cur_M_;
                lo = first_el_;
                hi = last_el_;
            }
            if (batch_fetch_fn_) {
                bool cancelled = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (stop_ || cancel_gen_ == gen) {
                        for (int j = lo; j < hi; ++j) state_[(size_t)j] = LayerState::Idle;
                        cancelled = true;
                    }
                }
                if (!cancelled) {
                    std::exception_ptr ex;
                    try {
                        batch_fetch_fn_(M, n_heads_, rows_copy_.data(), dst_ptrs_.data(), lo, hi);
                    } catch (...) {
                        ex = std::current_exception();
                    }
                    std::lock_guard<std::mutex> lk(mu_);
                    if (ex) {
                        err_ = ex;
                        for (int j = lo; j < hi; ++j) state_[(size_t)j] = LayerState::Failed;
                    } else if (stop_ || cancel_gen_ == gen) {
                        for (int j = lo; j < hi; ++j) state_[(size_t)j] = LayerState::Idle;
                    } else {
                        for (int j = lo; j < hi; ++j) state_[(size_t)j] = LayerState::Ready;
                        layers_prefetched_.fetch_add((uint64_t)(hi - lo), std::memory_order_relaxed);
                    }
                    active_ = false;
                    done_cv_.notify_all();
                } else {
                    std::lock_guard<std::mutex> lk(mu_);
                    active_ = false;
                    done_cv_.notify_all();
                }
                continue;
            }

            for (int el = lo; el < hi; ++el) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (stop_ || cancel_gen_ == gen) {
                        for (int j = el; j < hi; ++j) state_[(size_t)j] = LayerState::Idle;
                        break;
                    }
                }
                uint16_t* dst_layer = dst_ptrs_[(size_t)el];
                std::exception_ptr ex;
                try {
                    if (M == 1) {
                        const int64_t* rptr = rows_copy_.data() + (size_t)el * (size_t)n_heads_;
                        fetch_fn_(el, rptr, n_heads_, dst_layer);
                    } else {
                        flat_rows_.resize((size_t)M * (size_t)n_heads_);
                        for (int t = 0; t < M; ++t) {
                            const int64_t* rptr =
                                rows_copy_.data() + ((size_t)t * (size_t)n_layers_ + (size_t)el) * (size_t)n_heads_;
                            std::memcpy(flat_rows_.data() + (size_t)t * (size_t)n_heads_, rptr,
                                        (size_t)n_heads_ * sizeof(int64_t));
                        }
                        fetch_fn_(el, flat_rows_.data(), M * n_heads_, dst_layer);
                    }
                } catch (...) {
                    ex = std::current_exception();
                }
                std::lock_guard<std::mutex> lk(mu_);
                if (ex) {
                    err_ = ex;
                    for (int j = el; j < hi; ++j) state_[(size_t)j] = LayerState::Failed;
                    done_cv_.notify_all();
                    break;
                }
                state_[(size_t)el] = LayerState::Ready;
                layers_prefetched_.fetch_add(1, std::memory_order_relaxed);
                done_cv_.notify_all();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                active_ = false;
            }
            done_cv_.notify_all();
        }
    }

    FetchFn fetch_fn_;
    BatchFetchFn batch_fetch_fn_;
    int n_layers_ = 0, n_heads_ = 0, head_dim_ = 0;
    std::mutex mu_;
    std::condition_variable work_cv_, done_cv_;
    std::thread worker_;
    std::vector<int64_t> rows_copy_;
    std::vector<int64_t> flat_rows_;
    std::vector<std::vector<uint16_t>> bufs_;
    std::vector<uint16_t*> dst_ptrs_;
    std::vector<LayerState> state_;
    size_t layer_elems_ = 0;
    int cur_M_ = 0, first_el_ = 0, last_el_ = 0;
    uint64_t work_gen_ = 0, cancel_gen_ = 0;
    std::atomic<uint64_t> published_gen_{0};
    bool active_ = false, stop_ = false;
    std::exception_ptr err_;
    std::atomic<uint64_t> layers_prefetched_{0};
};

}  // namespace xe2
