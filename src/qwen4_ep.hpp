// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Qwen4 pure Expert Parallelism (--ep 2) and PP final-stage MTP contracts.
// Device-free header so ownership, routing, geometry, and eligibility invariants run in CPU suites.

#include "dsv41_ep.hpp"
#include "qwen4_mlp_geometry.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace xe2 {

// Decode/verify (M <= 16) exchanges owned BF16 routed rows directly so both ranks run the
// exact same ordered qwen4_moe_reduce_add_shared_bf16 kernel as 1-GPU (0-ULP ndiff=0).
// Larger prefill steps (M > 16) reduce FP32 [M, H] routed partials across ranks first.
inline constexpr int kQ4EpRowExchMaxM = 16;

// True when global expert_id belongs to rank of a size-way interleaved EP shard.
inline bool q4_ep_owns(int expert_id, int rank, int size) {
    return dsv41_ep_owns(expert_id, rank, size);
}

// Number of owned routed experts in [0, E) for rank.
inline int q4_ep_local_count(int E, int rank, int size) {
    return dsv41_ep_local_count(E, rank, size);
}

// Maps global expert_id to dense local expert index [0, local_count), or -1 if unowned/invalid.
inline int q4_ep_map_expert_id(int global_e, int rank, int size) {
    if (!q4_ep_owns(global_e, rank, size)) return -1;
    return global_e / size;
}

// True when exact BF16 row-exchange path applies (decode / verify M <= 16).
inline bool q4_ep_use_row_exch(int M, int top_k) {
    return M >= 1 && M <= kQ4EpRowExchMaxM && top_k >= 1 && top_k <= 16;
}

// Fail-closed parser for XE_EP_NO_P2P / XE_PP_NO_P2P: unset/""/"0" => false, "1" => true.
inline bool q4_ep_no_p2p(const char* ep_no_p2p, const char* pp_no_p2p) {
    auto parse_one = [](const char* val, const char* name) -> bool {
        if (!val || !*val) return false;
        const std::string s(val);
        if (s == "0") return false;
        if (s == "1") return true;
        throw std::runtime_error(std::string("Fail-closed: ") + name + " must be 0 or 1 (got '" + s + "')");
    };
    return parse_one(ep_no_p2p, "XE_EP_NO_P2P") || parse_one(pp_no_p2p, "XE_PP_NO_P2P");
}

// Fail-closed parser for the parallel EP rank-loading rollback switch.
// unset/""/"0" => parallel loading allowed, "1" => serial rank-loading rollback.
inline bool q4_ep_no_parallel_load(const char* val) {
    if (!val || !*val) return false;
    const std::string s(val);
    if (s == "0") return false;
    if (s == "1") return true;
    throw std::runtime_error("Fail-closed: XE_NO_EP_PAR_LOAD must be 0 or 1 (got '" + s + "')");
}

inline bool q4_ep_no_shared_store(const char* val) {
    if (!val || !*val) return false;
    const std::string s(val);
    if (s == "0") return false;
    if (s == "1") return true;
    throw std::runtime_error("Fail-closed: XE_NO_EP_SHARED_STORE must be 0 or 1 (got '" + s + "')");
}

inline constexpr bool q4_ep_size_supported(int ep_size) noexcept {
    return ep_size == 1 || ep_size == 2 || ep_size == 4;
}

inline bool q4_ep_use_shared_store(int ep_size, const char* xe_no_ep_shared_store) {
    if (ep_size == 1) return false;
    if (!q4_ep_size_supported(ep_size)) {
        throw std::runtime_error("Fail-closed: --ep must be 1, 2, or 4 for Qwen4 (got " + std::to_string(ep_size) + ")");
    }
    return !q4_ep_no_shared_store(xe_no_ep_shared_store);
}

struct Q4EpRankLoadPlan {
    bool parallel = false;
    bool shared_metadata = false;
    bool rank0_first = false;
};

// CPU-load coordination contract for --ep 2/4. The shared Level-Zero context itself remains
// serialized by the owner; this plan covers only host-side metadata/page-cache/weight reads.
inline Q4EpRankLoadPlan q4_ep_rank_load_plan(int ep_size, const char* xe_no_ep_par_load) {
    if (ep_size == 1) return {};
    if (!q4_ep_size_supported(ep_size)) {
        throw std::runtime_error("Fail-closed: --ep must be 1, 2, or 4 for Qwen4 (got " + std::to_string(ep_size) + ")");
    }
    const bool serial = q4_ep_no_parallel_load(xe_no_ep_par_load);
    return Q4EpRankLoadPlan{!serial, true, true};
}

// Runs rank-local host load callbacks either serially or with rank 0 on the caller and ranks
// 1..ep_size-1 on joined helper threads. Each rank gets a distinct exception slot, all helpers are
// always joined before rethrowing, and joining synchronizes publication of exceptions (TSan-clean).
inline void q4_ep_run_rank_loads(int ep_size, bool parallel, const std::function<void(int)>& load_rank) {
    if (!load_rank) throw std::runtime_error("Fail-closed: Qwen4 EP rank load callback is empty");
    if (ep_size == 1) {
        load_rank(0);
        return;
    }
    if (!q4_ep_size_supported(ep_size)) {
        throw std::runtime_error("Fail-closed: Qwen4 EP parallel load supports rank count 2 or 4 (got " +
                                 std::to_string(ep_size) + ")");
    }
    if (!parallel) {
        for (int r = 0; r < ep_size; ++r) load_rank(r);
        return;
    }

    std::vector<std::exception_ptr> errs(static_cast<size_t>(ep_size));
    std::mutex start_mu;
    std::condition_variable start_cv;
    bool rank0_entered = false;
    std::vector<std::thread> helpers;
    helpers.reserve(static_cast<size_t>(ep_size - 1));
    struct JoinGuard {
        std::mutex& mu;
        std::condition_variable& cv;
        bool& entered;
        std::vector<std::thread>& threads;
        ~JoinGuard() noexcept {
            {
                std::lock_guard<std::mutex> lk(mu);
                entered = true;
            }
            cv.notify_all();
            for (auto& th : threads) {
                if (th.joinable()) th.join();
            }
        }
    } guard{start_mu, start_cv, rank0_entered, helpers};

    for (int r = 1; r < ep_size; ++r) {
        helpers.emplace_back([&, r]() {
            try {
                {
                    std::unique_lock<std::mutex> lk(start_mu);
                    start_cv.wait(lk, [&] { return rank0_entered; });
                }
                load_rank(r);
            } catch (...) {
                errs[static_cast<size_t>(r)] = std::current_exception();
            }
        });
    }
    try {
        {
            std::lock_guard<std::mutex> lk(start_mu);
            rank0_entered = true;
        }
        start_cv.notify_all();
        load_rank(0);
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(start_mu);
            rank0_entered = true;
        }
        start_cv.notify_all();
        errs[0] = std::current_exception();
    }
    for (auto& th : helpers) {
        if (th.joinable()) th.join();
    }
    for (auto& err : errs) {
        if (err) std::rethrow_exception(err);
    }
}

// Validates Qwen4 pure EP geometry. Returns one line per violation; empty means valid.
inline std::vector<std::string> q4_ep_geometry_errors(const Q4MlpGeometry& g, int ep_size,
                                                      int hidden_size, int hc_lowrank) {
    std::vector<std::string> bad;
    if (ep_size == 1) return bad;
    if (!q4_ep_size_supported(ep_size)) {
        bad.push_back("--ep must be 1, 2, or 4 for Qwen4 (got " + std::to_string(ep_size) + ")");
        return bad;
    }
    const std::string ep_s = std::to_string(ep_size);
    if (g.dense() || g.num_experts < ep_size) {
        bad.push_back("--ep " + ep_s + " requires routed experts (num_experts >= " + ep_s +
                      ", got " + std::to_string(g.num_experts) + ")");
    }
    if (g.num_experts % ep_size != 0) {
        bad.push_back("--ep " + ep_s + " requires num_experts divisible by " + ep_s +
                      " for exact equal split (got " + std::to_string(g.num_experts) + ")");
    }
    if ((hidden_size & 127) != 0 || hidden_size <= 0 || hidden_size > 4096) {
        bad.push_back("--ep " + ep_s + " requires hidden_size % 128 == 0 and <= 4096 (got " +
                      std::to_string(hidden_size) + ")");
    }
    if (hc_lowrank != 256 && hc_lowrank != 320) {
        bad.push_back("--ep " + ep_s + " requires hc_lowrank in {256, 320} (got " +
                      std::to_string(hc_lowrank) + ")");
    }
    return bad;
}

// Validates speculative/batching feature combinations for Qwen4 pure EP. MTP K=1..7 is
// rank-symmetric and legal; DFlash and multi-slot batching remain fail-closed on --ep 2/4.
inline std::vector<std::string> q4_ep_speculative_errors(int ep_size, int mtp_k, bool want_dflash,
                                                         int max_concurrent) {
    std::vector<std::string> bad;
    if (ep_size == 1) return bad;
    if (!q4_ep_size_supported(ep_size)) {
        bad.push_back("--ep must be 1, 2, or 4 for Qwen4 (got " + std::to_string(ep_size) + ")");
        return bad;
    }
    const std::string ep_s = std::to_string(ep_size);
    if (mtp_k < 0 || mtp_k > 7) {
        bad.push_back("--mtp-k must be in 0..7 with Qwen4 --ep " + ep_s + " (got " + std::to_string(mtp_k) + ")");
    }
    if (want_dflash) bad.push_back("Qwen4 --ep " + ep_s + " cannot combine with --dflash");
    if (max_concurrent != 1) {
        bad.push_back("Qwen4 --ep " + ep_s + " supports --max-concurrent 1 only (got " +
                      std::to_string(max_concurrent) + ")");
    }
    return bad;
}

// Returns true if this engine stage should load the shadow draft head / MTP module / override.
// Under pipeline parallelism (--pp), only the final stage (pp_back == true) hosts MTP.
// Under pure EP (--ep 2), both ranks replicate dense MTP weights and shard routed MTP experts 50/50.
inline bool q4_pp_mtp_stage_ok(bool pp_back, bool /*ep_active*/, bool no_mtp) {
    return !no_mtp && pp_back;
}

// Returns true if this engine stage needs host embed_tokens loaded in RAM.
// Stage 0 always needs it for token embeddings; the final PP stage also needs it when MTP is active.
inline bool q4_pp_embed_load_needed(bool pp_front, bool pp_back, bool ep_active, bool no_mtp,
                                    bool has_mtp, int tp_rank) {
    if (tp_rank != 0) return false;
    if (pp_front) return true;
    return q4_pp_mtp_stage_ok(pp_back, ep_active, no_mtp) && has_mtp;
}

// Returns the required per-slot EP peer capacity. Geometry is checked here as well so an invalid
// caller can never wrap a signed negative dimension into a huge/wrong size_t allocation.
inline size_t q4_ep_slot_bytes(int slot_rows, int hidden_size, int top_k) {
    if (slot_rows <= 0 || hidden_size <= 0 || top_k < 1 || top_k > 16) {
        throw std::runtime_error("Fail-closed: invalid Qwen4 EP slot geometry (rows=" + std::to_string(slot_rows) +
                                 ", hidden=" + std::to_string(hidden_size) + ", top_k=" + std::to_string(top_k) + ")");
    }
    const size_t f32_bytes = (size_t)slot_rows * (size_t)hidden_size * sizeof(float);
    const size_t row_bytes = (size_t)kQ4EpRowExchMaxM * (size_t)top_k * (size_t)hidden_size * sizeof(uint16_t);
    return f32_bytes >= row_bytes ? f32_bytes : row_bytes;
}

} // namespace xe2
