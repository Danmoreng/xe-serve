// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1-Flash pure Expert Parallelism (--ep 2, XE_DSV41_EP): CPU-side contract and shared peer coordinator.
//
// Owned (sharded) routed experts are partitioned by `expert_id % ep_size == ep_rank` (interleaved hot-expert balance).
// Attention, mHC, dense MLPs, shared MLPs, Engram and lm_head stay replicated on both ranks; each rank computes only
// its local routed-MoE partial, then the pair all-reduces that partial (FP32) before adding the shared expert once.
//
// This header is device-free so the ownership/filter/parse contracts run in the GPU-free CPU suites.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace xe2 {

struct Dsv41EpConfig {
    int rank = 0;
    int size = 1;
};

// Row-parallel peer-store AllReduce handles at most this many rows as one work-group per row (co-resident on Xe2).
// Larger MoE calls run the tiled d2d + barrier + reduce path in kDsv41EpArTileRows-row chunks.
inline constexpr int kDsv41EpSmallMaxRows = 32;
inline constexpr int kDsv41EpArTileRows = 1024;

// True when `expert_id` belongs to `rank` of an `size`-way shard, interleaved by expert id.
inline bool dsv41_ep_owns(int expert_id, int rank, int size) {
    if (expert_id < 0 || size <= 0 || rank < 0 || rank >= size) return false;
    return (expert_id % size) == rank;
}

// Number of owned experts in [0, E) for `rank`. Since ownership is interleaved, the local index of an owned expert e
// is e / size: the local key range of a layer is dense [0, local_count).
inline int dsv41_ep_local_count(int E, int rank, int size) {
    if (E <= 0 || size <= 0 || rank < 0 || rank >= size || E <= rank) return 0;
    return (E - 1 - rank) / size + 1;
}

// Parses one --ep value or XE_DSV41_EP value. Only "1" and "2" are accepted; anything else fails closed.
inline int dsv41_ep_parse_value(const std::string& text, const char* what) {
    if (text == "1") return 1;
    if (text == "2") return 2;
    throw std::runtime_error(std::string("Fail-closed: ") + what + " must be 1 or 2 (got '" + text + "')");
}

// --ep flag (non-empty) wins over XE_DSV41_EP (unset/empty means 1). Fails closed on any other value.
inline int dsv41_ep_parse_flag(const std::string& flag, const char* env_value) {
    if (!flag.empty()) return dsv41_ep_parse_value(flag, "--ep");
    if (env_value && *env_value) return dsv41_ep_parse_value(std::string(env_value), "XE_DSV41_EP");
    return 1;
}

// Validates the DeepSeek-V4.1 EP topology. Fails closed on an unknown ep, combining --ep 2 with --pp > 1 / --tp > 1,
// or when fewer than two devices exist (an explicit --devices list must name exactly two).
inline Dsv41EpConfig dsv41_ep_validate(int ep, int pp, int tp, int num_devices, bool explicit_devices = false) {
    if (ep != 1 && ep != 2) {
        throw std::runtime_error("Fail-closed: --ep must be 1 or 2 (got " + std::to_string(ep) + ")");
    }
    if (ep == 1) return Dsv41EpConfig{0, 1};
    if (pp > 1) {
        throw std::runtime_error("Fail-closed: --ep 2 cannot combine with --pp " + std::to_string(pp) +
                                 " (expert parallelism runs every layer on both GPUs)");
    }
    if (tp > 1) {
        throw std::runtime_error("Fail-closed: --ep 2 cannot combine with --tp " + std::to_string(tp));
    }
    if (num_devices < 2) {
        throw std::runtime_error("Fail-closed: --ep 2 requires 2 devices (found " + std::to_string(num_devices) + ")");
    }
    if (explicit_devices && num_devices != 2) {
        throw std::runtime_error("Fail-closed: --ep 2 requires an explicit --devices list of exactly 2 devices (got " +
                                 std::to_string(num_devices) + ")");
    }
    return Dsv41EpConfig{0, 2};
}

// One routed (token, expert, weight) pair. Input to the filter is expected in the MoE's ascending (expert, token) order.
struct Dsv41EpPair {
    int tok = 0;
    int expert = 0;
    float weight = 0.0f;
};

struct Dsv41EpFiltered {
    std::vector<Dsv41EpPair> pairs;   // owned pairs, in ascending expert order (local pair id = index)
    std::vector<int> order;           // [S * top_k] local pair index per token position, or local_pairs sentinel
    std::vector<int> counts;          // [S] owned pairs per token (0..top_k)
    int local_pairs = 0;
};

// Filters routed pairs to this rank's owned experts, keeping ascending expert order. Per token the owned pair ids fill
// the first `counts[t]` slots of order; the remaining slots take `local_pairs` (a zero-row sentinel the combine kernels
// skip / read as an all-zero row), so a token with zero owned experts contributes an exact zero vector.
inline Dsv41EpFiltered dsv41_ep_filter_pairs(const std::vector<Dsv41EpPair>& in, int S, int top_k, int rank, int size) {
    if (S < 0 || top_k < 0 || size <= 0 || rank < 0 || rank >= size) {
        throw std::runtime_error("Fail-closed: dsv41_ep_filter_pairs bad shape");
    }
    Dsv41EpFiltered out;
    out.counts.assign((size_t)S, 0);
    out.order.assign((size_t)S * (size_t)top_k, 0);
    out.pairs.reserve(in.size());
    for (const auto& p : in) {
        if (p.tok < 0 || p.tok >= S) throw std::runtime_error("Fail-closed: dsv41_ep_filter_pairs token out of range");
        if (p.expert < 0) throw std::runtime_error("Fail-closed: dsv41_ep_filter_pairs negative expert id");
        if (!dsv41_ep_owns(p.expert, rank, size)) continue;
        int& c = out.counts[(size_t)p.tok];
        if (c >= top_k) throw std::runtime_error("Fail-closed: dsv41_ep_filter_pairs token has more than top_k owned pairs");
        const int id = (int)out.pairs.size();
        out.pairs.push_back(p);
        out.order[(size_t)p.tok * (size_t)top_k + (size_t)c] = id;
        ++c;
    }
    out.local_pairs = (int)out.pairs.size();
    for (int t = 0; t < S; ++t) {
        const int c = out.counts[(size_t)t];
        for (int j = c; j < top_k; ++j)
            out.order[(size_t)t * (size_t)top_k + (size_t)j] = out.local_pairs;
    }
    return out;
}

enum class Dsv41EpBarrierMode : uint8_t {
    Futex = 0,    // XE_EP_BARRIER_SPIN=0: legacy mutex + condition_variable wait
    Adaptive = 1, // default / auto: pause-spin 50 us -> yield 200 us -> Dekker futex cv.wait
    Spin = 2,     // XE_EP_BARRIER_SPIN=1: pause-spin 200 us -> yield 2000 us -> Dekker futex cv.wait
};

inline Dsv41EpBarrierMode dsv41_ep_parse_barrier_mode(const char* val) {
    if (!val || !*val) return Dsv41EpBarrierMode::Adaptive;
    const std::string s(val);
    if (s == "auto") return Dsv41EpBarrierMode::Adaptive;
    if (s == "0" || s == "off" || s == "false") return Dsv41EpBarrierMode::Futex;
    if (s == "1" || s == "on" || s == "true") return Dsv41EpBarrierMode::Spin;
    throw std::runtime_error("Fail-closed: XE_EP_BARRIER_SPIN must be 0, 1, or auto (got '" + s + "')");
}

inline bool dsv41_ep_parse_barrier_spin(const char* val) {
    return dsv41_ep_parse_barrier_mode(val) != Dsv41EpBarrierMode::Futex;
}

inline void dsv41_ep_check_sync_error(uint32_t err_word, int rank) {
    if (err_word != 0u) {
        throw std::runtime_error("Fail-closed: EP rank " + std::to_string(rank) +
                                 " P2P spin-barrier reported timeout/error bit " + std::to_string(err_word));
    }
}

// Shared coordinator between the two DeepSeek-V4.1 EP ranks (owned by DeepseekV41Pipeline, handed to both models via
// DeepseekV41Options::ep_peer). Each model publishes its unmanaged peer-written device buffers here during init;
// link_ep_peers() then resolves the remote pointer and uploads the device pointer tables.
struct Dsv41EpPeer {
    int size = 0;
    bool p2p = false;                 // direct peer VRAM path (else host-USM staging fallback)
    size_t recv_bytes = 0;            // 2 slots of recv buffer per rank
    int slot_rows = 0;                // rows per slot (max(kDsv41EpSmallMaxRows, kDsv41EpArTileRows))
    size_t slot_elems = 0;            // floats per slot (slot_rows * H)
    void* rank_recv[2] = {nullptr, nullptr};   // each rank's peer-written recv buffer
    void* rank_flags[2] = {nullptr, nullptr};  // each rank's published-epoch flag array
    void* rank_host[2] = {nullptr, nullptr};   // each rank's host-fallback staging buffer (!p2p only)
    bool linked[2] = {false, false};
    bool experts_resident[2] = {false, false}; // NemoChonk: the rank holds every routed expert in VRAM (set at load)
    // Host-fallback / pre-P2P barrier between the two worker threads (abort wakes a peer on failure).
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int generation = 0;
    bool abort = false;
    Dsv41EpBarrierMode barrier_mode = dsv41_ep_parse_barrier_mode(std::getenv("XE_EP_BARRIER_SPIN"));
    bool spin_barrier = (barrier_mode != Dsv41EpBarrierMode::Futex);
    std::atomic<int> spin_arrived{0};
    std::atomic<int> spin_gen{0};
    std::atomic<int> spin_waiters{0};
    std::atomic<bool> spin_abort{false};
    std::atomic<uint64_t> barrier_calls{0};
    std::atomic<uint64_t> barrier_wait_ns{0};

    void publish_rank(int rank, void* recv, void* flags, void* host, size_t bytes, int rows, size_t elems, int ep_size) {
        std::lock_guard<std::mutex> lk(mu);
        if (rank < 0 || rank >= 2) throw std::runtime_error("Fail-closed: bad Dsv41EpPeer rank");
        if (recv_bytes == 0) {
            if (size != 0 && size != ep_size) {
                throw std::runtime_error("Fail-closed: Dsv41EpPeer rank configurations disagree");
            }
            size = ep_size;
            recv_bytes = bytes;
            slot_rows = rows;
            slot_elems = elems;
        } else if (size != ep_size || recv_bytes != bytes || slot_rows != rows || slot_elems != elems) {
            throw std::runtime_error("Fail-closed: Dsv41EpPeer rank configurations disagree");
        }
        rank_recv[rank] = recv;
        rank_flags[rank] = flags;
        rank_host[rank] = host;
    }
    void mark_linked(int rank) {
        std::lock_guard<std::mutex> lk(mu);
        linked[rank] = true;
    }
    // Waits until all `n` ranks reach the barrier. Throws if the peer thread failed and called notify_failure().
    // Default Adaptive mode avoids OS futex wakeup overhead (~10-30 us) in the common fast case while falling back
    // to a Dekker-synchronized condition_variable wait when a peer stalls (e.g. cold NVMe read), avoiding CPU burn.
    void host_barrier(int n) {
        if (spin_barrier && barrier_mode != Dsv41EpBarrierMode::Futex) {
            if (spin_abort.load(std::memory_order_acquire)) {
                throw std::runtime_error("Fail-closed: EP peer rank aborted");
            }
            const int gen = spin_gen.load(std::memory_order_acquire);
            if (spin_arrived.fetch_add(1, std::memory_order_acq_rel) + 1 >= n) {
                spin_arrived.store(0, std::memory_order_relaxed);
                // seq_cst pairs with waiter's seq_cst fetch_add(spin_waiters) + seq_cst load(spin_gen) (Dekker).
                spin_gen.store(gen + 1, std::memory_order_seq_cst);
                if (spin_waiters.load(std::memory_order_seq_cst) > 0) {
                    std::lock_guard<std::mutex> lk(mu);
                    cv.notify_all();
                }
                barrier_calls.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (spin_gen.load(std::memory_order_acquire) != gen) {
                return;
            }
            const bool aggressive = (barrier_mode == Dsv41EpBarrierMode::Spin);
            const auto spin_lim = std::chrono::microseconds(aggressive ? 200 : 50);
            const auto yield_lim = std::chrono::microseconds(aggressive ? 2000 : 200);
            const auto t0 = std::chrono::steady_clock::now();
            bool woke = false;
            bool yielding = false;
            for (;;) {
                const int iters = yielding ? 1 : 32;
                for (int i = 0; i < iters; ++i) {
                    if (spin_abort.load(std::memory_order_acquire)) {
                        throw std::runtime_error("Fail-closed: EP peer rank aborted");
                    }
                    if (spin_gen.load(std::memory_order_acquire) != gen) {
                        woke = true;
                        break;
                    }
                    if (!yielding && i + 1 < iters) {
#if defined(__x86_64__) || defined(_M_X64)
                        __builtin_ia32_pause();
#endif
                    }
                }
                if (woke) break;
                const auto waited = std::chrono::steady_clock::now() - t0;
                if (waited >= yield_lim) break;
                if (waited >= spin_lim) {
                    yielding = true;
                    std::this_thread::yield();
                } else {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
            }
            if (!woke) {
                std::unique_lock<std::mutex> lk(mu);
                spin_waiters.fetch_add(1, std::memory_order_seq_cst);
                cv.wait(lk, [&] {
                    return spin_gen.load(std::memory_order_seq_cst) != gen ||
                           spin_abort.load(std::memory_order_seq_cst);
                });
                spin_waiters.fetch_sub(1, std::memory_order_relaxed);
                if (spin_abort.load(std::memory_order_acquire)) {
                    throw std::runtime_error("Fail-closed: EP peer rank aborted");
                }
            }
            const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            barrier_wait_ns.fetch_add((uint64_t)(dt > 0 ? dt : 0), std::memory_order_relaxed);
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mu);
        if (abort) throw std::runtime_error("Fail-closed: EP peer rank aborted");
        const int gen = generation;
        if (++arrived >= n) {
            arrived = 0;
            ++generation;
            barrier_calls.fetch_add(1, std::memory_order_relaxed);
            cv.notify_all();
            return;
        }
        cv.wait(lk, [&] { return generation != gen || abort; });
        if (abort) throw std::runtime_error("Fail-closed: EP peer rank aborted");
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        barrier_wait_ns.fetch_add((uint64_t)(dt > 0 ? dt : 0), std::memory_order_relaxed);
    }
    void notify_failure() {
        spin_abort.store(true, std::memory_order_seq_cst);
        std::lock_guard<std::mutex> lk(mu);
        abort = true;
        cv.notify_all();
    }
    void reset_barrier_stats() {
        barrier_calls.store(0, std::memory_order_relaxed);
        barrier_wait_ns.store(0, std::memory_order_relaxed);
    }
    double barrier_mean_skew_us() const {
        const uint64_t c = barrier_calls.load(std::memory_order_relaxed);
        if (c == 0) return 0.0;
        return (double)barrier_wait_ns.load(std::memory_order_relaxed) / ((double)c * 1000.0);
    }
};

// Persistent N-worker thread pool shared by EP/TP pairs and PP stage pipelines.
// All workers complete before any exception is rethrown so no peer runs while the caller unwinds.
// When `peer` is non-null, a worker failure calls `peer->notify_failure()` immediately to wake siblings.
class StageWorkerPool {
public:
    explicit StageWorkerPool(int n_workers, Dsv41EpPeer* peer = nullptr)
        : n_(std::max(1, n_workers)), peer_(peer), w_(std::make_unique<Worker[]>(static_cast<size_t>(n_))) {
        for (int i = 0; i < n_; ++i) {
            w_[static_cast<size_t>(i)].th = std::thread([this, i] { run_worker(i); });
        }
    }
    ~StageWorkerPool() { stop(); }
    StageWorkerPool(const StageWorkerPool&) = delete;
    StageWorkerPool& operator=(const StageWorkerPool&) = delete;

    void run(std::function<void()> rank0_job, std::function<void()> rank1_job) {
        if (n_ != 2) throw std::logic_error("Fail-closed: StageWorkerPool 2-rank run requires 2 workers");
        submit(0, std::move(rank0_job));
        submit(1, std::move(rank1_job));
        std::exception_ptr e0 = wait(0);
        std::exception_ptr e1 = wait(1);
        if (e0) std::rethrow_exception(e0);
        if (e1) std::rethrow_exception(e1);
    }

    void run(std::vector<std::function<void()>>& stage_jobs) {
        for (int i = 0; i < n_; ++i) {
            submit(i, (i < static_cast<int>(stage_jobs.size())) ? std::move(stage_jobs[static_cast<size_t>(i)]) : std::function<void()>{});
        }
        std::exception_ptr first_err;
        for (int i = 0; i < n_; ++i) {
            std::exception_ptr e = wait(i);
            if (!first_err && e) first_err = e;
        }
        if (first_err) std::rethrow_exception(first_err);
    }

private:
    struct Worker {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::function<void()> job;
        uint64_t req = 0, done = 0;
        std::exception_ptr err;
        bool stop = false;
    };

    int n_ = 1;
    Dsv41EpPeer* peer_ = nullptr;
    std::unique_ptr<Worker[]> w_;

    void submit(int i, std::function<void()> fn) {
        Worker& w = w_[static_cast<size_t>(i)];
        {
            std::lock_guard<std::mutex> lk(w.mu);
            if (w.stop) throw std::runtime_error("Fail-closed: StageWorkerPool worker stopped");
            w.job = std::move(fn);
            w.err = nullptr;
            ++w.req;
        }
        w.cv.notify_one();
    }

    std::exception_ptr wait(int i) {
        Worker& w = w_[static_cast<size_t>(i)];
        std::unique_lock<std::mutex> lk(w.mu);
        w.cv.wait(lk, [&] { return w.done >= w.req || w.stop; });
        return w.err;
    }

    void run_worker(int i) {
        Worker& w = w_[static_cast<size_t>(i)];
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(w.mu);
                w.cv.wait(lk, [&] { return w.stop || w.req > w.done; });
                if (w.stop && w.req <= w.done) return;
                job = std::move(w.job);
            }
            std::exception_ptr err;
            try {
                if (job) job();
            } catch (...) {
                err = std::current_exception();
                if (peer_) peer_->notify_failure();
            }
            {
                std::lock_guard<std::mutex> lk(w.mu);
                w.job = nullptr;
                w.err = err;
                ++w.done;
            }
            w.cv.notify_all();
        }
    }

    void stop() noexcept {
        for (int i = 0; i < n_; ++i) {
            {
                std::lock_guard<std::mutex> lk(w_[static_cast<size_t>(i)].mu);
                w_[static_cast<size_t>(i)].stop = true;
            }
            w_[static_cast<size_t>(i)].cv.notify_all();
        }
        for (int i = 0; i < n_; ++i) {
            if (w_[static_cast<size_t>(i)].th.joinable()) {
                try { w_[static_cast<size_t>(i)].th.join(); } catch (...) {}
            }
        }
    }
};

} // namespace xe2
