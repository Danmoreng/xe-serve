// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Receipt-grade apples-to-apples N-GPU (default 2x B70) AllReduce benchmark comparing:
//   (A)        In-graph 64B-coalesced posted-P2P / Host-USM mailbox (`kernels/xe_p2p_mailbox.cl`:
//              `xe_p2p_push_bf16_64b` + `xe_p2p_poll_reduce_bf16_n`, 48-layer closed graph, zero host sync)
//   (B_graph)  In-graph `zeCommandListAppendMemoryCopy` + cross-device event + `xe_p2p_reduce_bf16_n`
//              inside the same 48-layer closed command-list replay (zero per-layer host sync; isolates
//              pure kernel/sync delta vs Arm A under identical launch-model conditions)
//   (B_legacy) Host-barrier BCS / D2D peer copy + full ascending-rank deterministic BF16 reduction
//              (`xe_p2p_reduce_bf16_n`, single sync_bcs() per rank + host barrier + reduce + sync)
//   (C)        Experimental INT32 Ring Reduce-Scatter + All-Gather (`xe_p2p_ring_rs_i32` +
//              `xe_p2p_ring_ag_i32`, integer/fixed-point-only; NOT BF16 AllReduce)
//
// Methodology:
//   - Arm A, Arm B_graph, and Arm B_legacy perform the EXACT same full AllReduce work (peer transfer +
//     synchronization + ascending-rank FP32->BF16 RNE reduction) into separate output buffers.
//   - Discarded warmup on ALL THREE arms before timed counterbalanced AB/BA rounds.
//   - Default shape sweep: H in {2048, 4096, 5120, 8192} x M in {1, 4, 16}
//     (override single shape with --M <m> and/or --H <h>).
//   - Strict parity verification on EVERY shape and ALL THREE arms:
//       ndiff == 0 AND max_abs_err == 0.0 against CPU golden oracle AND A == B_graph == B_legacy,
//       plus d_err == 0 checked on EVERY mailbox round and EVERY ring iteration.
//
// Usage (DO NOT RUN while peer GPU jobs occupy /dev/dri/renderD*):
//   ./bench_p2p_mailbox_vs_bcs_gpu <kernel_dir> [--rounds 6] [--graph-layers 48]
//                                  [--bcs-ops 24] [--M <m>] [--H <h>]
//                                  [--devs 0,1] [--host-usm]

#include "l0_runtime.hpp"
#include "tp_collective.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using xe2::L0Runtime;
using xe2::ze_check;

namespace {

inline float bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

std::vector<int> parse_devs(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx =
        std::min(v.size() - 1, static_cast<size_t>(std::floor(p * static_cast<double>(v.size() - 1))));
    return v[idx];
}

class HostBarrier {
public:
    explicit HostBarrier(int count) : threshold_(count), waiting_(0), generation_(0) {}

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(mu_);
        const int gen = generation_;
        if (++waiting_ == threshold_) {
            waiting_ = 0;
            ++generation_;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&] { return generation_ != gen; });
        }
    }

private:
    int threshold_;
    int waiting_;
    int generation_;
    std::mutex mu_;
    std::condition_variable cv_;
};

struct ParityStats {
    int ndiff = 0;
    double max_abs_err = 0.0;
};

ParityStats compare_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    ParityStats st;
    const size_t n = std::min(got.size(), ref.size());
    st.ndiff = static_cast<int>(got.size() > ref.size() ? got.size() - ref.size() : ref.size() - got.size());
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != ref[i]) {
            ++st.ndiff;
        }
        const double err = std::fabs(static_cast<double>(bf16_to_f32(got[i])) -
                                     static_cast<double>(bf16_to_f32(ref[i])));
        if (err > st.max_abs_err) st.max_abs_err = err;
    }
    return st;
}

struct RankBuffers {
    L0Runtime* l0 = nullptr;
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t k_push = nullptr;
    ze_kernel_handle_t k_poll = nullptr;
    ze_kernel_handle_t k_reduce = nullptr;
    ze_kernel_handle_t k_rs = nullptr;
    ze_kernel_handle_t k_ag = nullptr;

    void* d_src = nullptr;
    void* d_dst = nullptr;
    void* d_bcs_dst = nullptr;
    void* d_bcs_graph_dst = nullptr;
    void* d_mbox = nullptr;
    void* d_flags = nullptr;
    void* d_push_ep = nullptr;
    void* d_poll_ep = nullptr;
    void* d_err = nullptr;
    void* d_peer_mboxes = nullptr;
    void* d_peer_flags = nullptr;

    // Double-buffered peer copy staging buffer (`2 * tp * max_bf16_bytes`, slot 0 for B_legacy, slots 0/1 for B_graph).
    void* d_bcs_peer = nullptr;

    // Experimental INT32 ring buffers.
    void* d_i32_in = nullptr;
    void* d_i32_acc = nullptr;
    void* d_i32_mbox = nullptr;
    void* d_i32_flag = nullptr;
    void* d_i32_ep = nullptr;

    ~RankBuffers() {
        if (!l0) return;
        auto df = [&](void*& p) {
            if (p) {
                l0->free_device(p);
                p = nullptr;
            }
        };
        df(d_src);
        df(d_dst);
        df(d_bcs_dst);
        df(d_bcs_graph_dst);
        df(d_mbox);
        df(d_flags);
        df(d_push_ep);
        df(d_poll_ep);
        df(d_err);
        df(d_peer_mboxes);
        df(d_peer_flags);
        df(d_bcs_peer);
        df(d_i32_in);
        df(d_i32_acc);
        df(d_i32_mbox);
        df(d_i32_flag);
        df(d_i32_ep);
    }
};

struct Shape {
    int M = 1;
    int H = 2048;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage: %s <kernel_dir> [--rounds 6] [--graph-layers 48] [--bcs-ops 24] "
                     "[--M <m>] [--H <h>] [--devs 0,1] [--host-usm]\n",
                     argv[0]);
        return 2;
    }

    const std::string kernel_dir = argv[1];
    int rounds = 6;
    int graph_layers = 48;
    int bcs_ops = 24;
    int cli_M = -1;
    int cli_H = -1;
    bool force_host_usm = false;
    bool include_mailbox = false;
    std::vector<int> devs = {0, 1};

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rounds" && i + 1 < argc) rounds = std::max(2, std::atoi(argv[++i]));
        else if (a == "--iters" && i + 1 < argc) rounds = std::max(2, std::atoi(argv[++i]) / std::max(1, graph_layers));
        else if (a == "--graph-layers" && i + 1 < argc) graph_layers = std::max(1, std::atoi(argv[++i]));
        else if (a == "--bcs-ops" && i + 1 < argc) bcs_ops = std::max(1, std::atoi(argv[++i]));
        else if (a == "--M" && i + 1 < argc) cli_M = std::atoi(argv[++i]);
        else if (a == "--H" && i + 1 < argc) cli_H = std::atoi(argv[++i]);
        else if (a == "--devs" && i + 1 < argc) devs = parse_devs(argv[++i]);
        else if (a == "--host-usm") force_host_usm = true;
        else if (a == "--include-mailbox") include_mailbox = true;
    }

    const int tp = static_cast<int>(devs.size());
    if (!xe2::tp_plan_world_size_supported(tp) || tp < 2) {
        std::fprintf(stderr, "Fail-closed: benchmark requires 2..8 devices (got %d)\n", tp);
        return 1;
    }

    std::vector<Shape> shapes;
    if (cli_M > 0 || cli_H > 0) {
        const std::vector<int> ms = (cli_M > 0) ? std::vector<int>{cli_M} : std::vector<int>{1, 4, 16};
        const std::vector<int> hs = (cli_H > 0) ? std::vector<int>{cli_H} : std::vector<int>{2048, 4096, 5120, 8192};
        for (int H : hs) {
            for (int M : ms) shapes.push_back({M, H});
        }
    } else {
        for (int H : {2048, 4096, 5120, 8192}) {
            for (int M : {1, 4, 16}) shapes.push_back({M, H});
        }
    }

    int max_M = 1;
    int max_H = 1;
    for (const auto& s : shapes) {
        if (s.M <= 0 || s.H <= 0) {
            std::fprintf(stderr, "Fail-closed: invalid shape M=%d H=%d\n", s.M, s.H);
            return 1;
        }
        max_M = std::max(max_M, s.M);
        max_H = std::max(max_H, s.H);
    }

    const auto max_lay = xe2::tp_mailbox_layout(tp, max_M, max_H, max_M * max_H);
    const size_t max_bf16_bytes = static_cast<size_t>(max_M) * static_cast<size_t>(max_H) * sizeof(uint16_t);
    const size_t max_i32_bytes = static_cast<size_t>(max_M) * static_cast<size_t>(max_H) * sizeof(int32_t);

    std::vector<std::unique_ptr<L0Runtime>> l0s(static_cast<size_t>(tp));
    for (int r = 0; r < tp; ++r) {
        ze_context_handle_t shared_ctx = (r == 0) ? nullptr : l0s[0]->context_;
        l0s[static_cast<size_t>(r)] = std::make_unique<L0Runtime>(devs[static_cast<size_t>(r)], shared_ctx);
        l0s[static_cast<size_t>(r)]->init_copy_engine(4u, true);
    }

    bool p2p_ok = !force_host_usm;
    for (int i = 0; i < tp && p2p_ok; ++i) {
        for (int j = 0; j < tp && p2p_ok; ++j) {
            if (i != j &&
                !L0Runtime::can_access_peer(*l0s[static_cast<size_t>(i)], *l0s[static_cast<size_t>(j)])) {
                p2p_ok = false;
            }
        }
    }

    std::printf("[bench-p2p-mailbox] tp=%d path=%s rounds=%d(AB/BA) graph_layers=%d bcs_ops=%d shapes=%zu\n",
                tp, p2p_ok ? "posted-P2P-VRAM" : "Host-USM-WC", rounds, graph_layers, bcs_ops, shapes.size());

    // Double-buffered cross-device event pool for Arm B_graph (2 slots x tp ranks, shared context).
    L0Runtime::EventPoolHandle bgraph_events =
        l0s[0]->create_event_pool(static_cast<uint32_t>(2 * tp), L0Runtime::EventScope::CrossDevice);

    void* shared_host_mbox = nullptr;
    void* shared_host_flags = nullptr;
    void* shared_host_bcs = nullptr;
    if (!p2p_ok) {
        shared_host_mbox = l0s[0]->alloc_host_wc(static_cast<size_t>(max_lay.mailbox_bytes), 64);
        shared_host_flags = l0s[0]->alloc_host_uncached(static_cast<size_t>(max_lay.flag_bytes), 64);
        shared_host_bcs = l0s[0]->alloc_host_wc(static_cast<size_t>(2 * tp) * max_bf16_bytes, 64);
        std::memset(shared_host_mbox, 0, static_cast<size_t>(max_lay.mailbox_bytes));
        std::memset(shared_host_flags, 0, static_cast<size_t>(max_lay.flag_bytes));
        std::memset(shared_host_bcs, 0, static_cast<size_t>(2 * tp) * max_bf16_bytes);
    }

    std::vector<RankBuffers> rb(static_cast<size_t>(tp));
    for (int r = 0; r < tp; ++r) {
        L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
        auto& b = rb[static_cast<size_t>(r)];
        b.l0 = &l0;
        b.mod = l0.load_module(kernel_dir, "xe_p2p_mailbox", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        b.k_push = l0.get_kernel(b.mod, "xe_p2p_push_bf16_64b");
        b.k_poll = l0.get_kernel(b.mod, "xe_p2p_poll_reduce_bf16_n");
        b.k_reduce = l0.get_kernel(b.mod, "xe_p2p_reduce_bf16_n");
        b.k_rs = l0.get_kernel(b.mod, "xe_p2p_ring_rs_i32");
        b.k_ag = l0.get_kernel(b.mod, "xe_p2p_ring_ag_i32");
        const ze_kernel_indirect_access_flags_t ind =
            ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
            ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
        ze_check(zeKernelSetIndirectAccess(b.k_push, ind), "zeKernelSetIndirectAccess(xe_p2p_push_bf16_64b)");
        ze_check(zeKernelSetIndirectAccess(b.k_poll, ind), "zeKernelSetIndirectAccess(xe_p2p_poll_reduce_bf16_n)");
        ze_check(zeKernelSetIndirectAccess(b.k_reduce, ind), "zeKernelSetIndirectAccess(xe_p2p_reduce_bf16_n)");

        b.d_src = l0.alloc_device(max_bf16_bytes, 64);
        b.d_dst = l0.alloc_device(max_bf16_bytes, 64);
        b.d_bcs_dst = l0.alloc_device(max_bf16_bytes, 64);
        b.d_bcs_graph_dst = l0.alloc_device(max_bf16_bytes, 64);
        b.d_mbox = l0.alloc_device_peer(static_cast<size_t>(max_lay.mailbox_bytes), 64);
        b.d_flags = l0.alloc_device_peer(static_cast<size_t>(max_lay.flag_bytes), 64);
        b.d_push_ep = l0.alloc_device(static_cast<size_t>(max_lay.epoch_bytes), 64);
        b.d_poll_ep = l0.alloc_device(static_cast<size_t>(max_lay.epoch_bytes), 64);
        b.d_err = l0.alloc_device(64, 64);
        b.d_peer_mboxes = l0.alloc_device(static_cast<size_t>(tp) * sizeof(uint64_t), 64);
        b.d_peer_flags = l0.alloc_device(static_cast<size_t>(tp) * sizeof(uint64_t), 64);
        b.d_bcs_peer = l0.alloc_device_peer(static_cast<size_t>(2 * tp) * max_bf16_bytes, 64);

        b.d_i32_in = l0.alloc_device(max_i32_bytes, 64);
        b.d_i32_acc = l0.alloc_device(max_i32_bytes, 64);
        b.d_i32_mbox = l0.alloc_device_peer(static_cast<size_t>(max_lay.ring_mailbox_bytes), 64);
        b.d_i32_flag = l0.alloc_device_peer(128, 64);
        b.d_i32_ep = l0.alloc_device(static_cast<size_t>(max_lay.epoch_bytes), 64);
        l0.sync();
    }

    // Populate peer pointer tables and resident peer mailbox/ring slabs & flags (matching production setup_tp_mailbox).
    std::vector<uint64_t> mbox_ptrs(static_cast<size_t>(tp), 0u);
    std::vector<uint64_t> flag_ptrs(static_cast<size_t>(tp), 0u);
    for (int r = 0; r < tp; ++r) {
        mbox_ptrs[static_cast<size_t>(r)] =
            reinterpret_cast<uint64_t>(p2p_ok ? rb[static_cast<size_t>(r)].d_mbox : shared_host_mbox);
        flag_ptrs[static_cast<size_t>(r)] =
            reinterpret_cast<uint64_t>(p2p_ok ? rb[static_cast<size_t>(r)].d_flags : shared_host_flags);
    }
    for (int r = 0; r < tp; ++r) {
        L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
        if (p2p_ok) {
            for (int p = 0; p < tp; ++p) {
                ze_check(zeContextMakeMemoryResident(l0.context_, l0.device_, rb[static_cast<size_t>(p)].d_mbox,
                                                     static_cast<size_t>(max_lay.mailbox_bytes)),
                         "zeContextMakeMemoryResident(tp_mbox)");
                ze_check(zeContextMakeMemoryResident(l0.context_, l0.device_, rb[static_cast<size_t>(p)].d_flags,
                                                     static_cast<size_t>(max_lay.flag_bytes)),
                         "zeContextMakeMemoryResident(tp_mbox_flags)");
                ze_check(zeContextMakeMemoryResident(l0.context_, l0.device_, rb[static_cast<size_t>(p)].d_bcs_peer,
                                                     static_cast<size_t>(2 * tp) * max_bf16_bytes),
                         "zeContextMakeMemoryResident(tp_bcs_peer)");
            }
            const int next_r = (r + 1) % tp;
            ze_check(zeContextMakeMemoryResident(l0.context_, l0.device_, rb[static_cast<size_t>(next_r)].d_i32_mbox,
                                                 static_cast<size_t>(max_lay.ring_mailbox_bytes)),
                     "zeContextMakeMemoryResident(tp_i32_ring_mbox)");
            ze_check(zeContextMakeMemoryResident(l0.context_, l0.device_, rb[static_cast<size_t>(next_r)].d_i32_flag,
                                                 128u),
                     "zeContextMakeMemoryResident(tp_i32_ring_flags)");
        }
        l0.h2d(rb[static_cast<size_t>(r)].d_peer_mboxes, mbox_ptrs.data(),
               mbox_ptrs.size() * sizeof(uint64_t));
        l0.h2d(rb[static_cast<size_t>(r)].d_peer_flags, flag_ptrs.data(),
               flag_ptrs.size() * sizeof(uint64_t));
        l0.sync();
    }

    auto read_all_errs = [&]() -> uint32_t {
        uint32_t mask = 0u;
        for (int r = 0; r < tp; ++r) {
            uint32_t err = 0u;
            l0s[static_cast<size_t>(r)]->d2h(&err, rb[static_cast<size_t>(r)].d_err, sizeof(err));
            mask |= err;
        }
        return mask;
    };

    auto reset_bgraph_events = [&]() {
        for (ze_event_handle_t ev : bgraph_events.events) {
            l0s[0]->event_host_reset(ev);
        }
    };

    auto reset_sync_state = [&]() {
        reset_bgraph_events();
        if (!p2p_ok) {
            std::memset(shared_host_flags, 0, static_cast<size_t>(max_lay.flag_bytes));
        }
        for (int r = 0; r < tp; ++r) {
            L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
            auto& b = rb[static_cast<size_t>(r)];
            l0.memset_zero(b.d_flags, static_cast<size_t>(max_lay.flag_bytes));
            l0.memset_zero(b.d_push_ep, static_cast<size_t>(max_lay.epoch_bytes));
            l0.memset_zero(b.d_poll_ep, static_cast<size_t>(max_lay.epoch_bytes));
            l0.memset_zero(b.d_err, 64);
            l0.memset_zero(b.d_i32_flag, 128);
            l0.memset_zero(b.d_i32_ep, static_cast<size_t>(max_lay.epoch_bytes));
            l0.sync();
        }
    };

    const uint32_t lsz = 128u;
    const int posted_flag = p2p_ok ? 1 : 0;
    const int push_self = p2p_ok ? 0 : 1;
    const int read_self = p2p_ok ? 0 : 1;
    const int poll_mode = p2p_ok ? 0 : 1;

    std::mt19937 rng(0xB70C0DEu);
    std::uniform_real_distribution<float> fdist(-2.5f, 2.5f);

    int total_failures = 0;

    std::printf("\n%-5s %-5s %-8s | %-17s | %-17s | %-17s | %-8s | %-8s | %-12s\n",
                "M", "H", "Bytes", "A:Mbox p50/p95", "Bg:Graph p50/p95", "Bl:Legacy p50/p95",
                "A vs Bg", "A vs Bl", "Parity/Err");
    std::printf("---------------------------------------------------------------------------------------------------------------------------\n");

    for (const auto& sh : shapes) {
        const int M = sh.M;
        const int H = sh.H;
        const int elems = M * H;
        const size_t bf16_bytes = static_cast<size_t>(elems) * sizeof(uint16_t);
        const auto lay = xe2::tp_mailbox_layout(tp, M, H, elems);

        reset_sync_state();

        // Populate deterministic BF16 partials and ascending-rank golden reference.
        std::vector<std::vector<uint16_t>> h_partials(static_cast<size_t>(tp),
                                                      std::vector<uint16_t>(static_cast<size_t>(elems)));
        std::vector<uint16_t> h_golden(static_cast<size_t>(elems), 0u);
        for (int r = 0; r < tp; ++r) {
            for (int i = 0; i < elems; ++i) {
                h_partials[static_cast<size_t>(r)][static_cast<size_t>(i)] = f32_to_bf16_rne(fdist(rng));
            }
            l0s[static_cast<size_t>(r)]->h2d(rb[static_cast<size_t>(r)].d_src,
                                             h_partials[static_cast<size_t>(r)].data(), bf16_bytes);
            l0s[static_cast<size_t>(r)]->memset_zero(rb[static_cast<size_t>(r)].d_dst, bf16_bytes);
            l0s[static_cast<size_t>(r)]->memset_zero(rb[static_cast<size_t>(r)].d_bcs_dst, bf16_bytes);
            l0s[static_cast<size_t>(r)]->memset_zero(rb[static_cast<size_t>(r)].d_bcs_graph_dst, bf16_bytes);
            l0s[static_cast<size_t>(r)]->sync();
        }
        for (int i = 0; i < elems; ++i) {
            float acc = 0.0f;
            for (int r = 0; r < tp; ++r) acc += bf16_to_f32(h_partials[static_cast<size_t>(r)][static_cast<size_t>(i)]);
            h_golden[static_cast<size_t>(i)] = f32_to_bf16_rne(acc);
        }

        // Record Arm A (in-graph 64B-coalesced mailbox full AllReduce).
        std::vector<ze_command_list_handle_t> graphs(static_cast<size_t>(tp), nullptr);
        for (int r = 0; r < tp; ++r) {
            L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
            auto& b = rb[static_cast<size_t>(r)];
            void* my_mbox = p2p_ok ? b.d_mbox : shared_host_mbox;
            void* my_flags = p2p_ok ? b.d_flags : shared_host_flags;
            graphs[static_cast<size_t>(r)] = l0.begin_record();
            for (int layer = 0; layer < graph_layers; ++layer) {
                l0.launch(b.k_push, static_cast<uint32_t>(M), 1u, 1u, lsz, 1u, 1u,
                          b.d_src, b.d_peer_mboxes, b.d_peer_flags, b.d_push_ep,
                          r, tp, H, lay.slot_stride_u4, lay.row_stride_u4, lay.flag_stride_u32,
                          posted_flag, push_self);
                l0.launch(b.k_poll, static_cast<uint32_t>(M), 1u, 1u, lsz, 1u, 1u,
                          b.d_dst, b.d_src, my_mbox, my_flags, b.d_poll_ep, b.d_err,
                          r, tp, H, lay.slot_stride_u4, lay.row_stride_u4, lay.flag_stride_u32,
                          read_self, poll_mode);
            }
            l0.end_record(graphs[static_cast<size_t>(r)]);
        }

        // Record Arm B_graph (48-layer in-graph zeCommandListAppendMemoryCopy + cross-device event +
        // xe_p2p_reduce_bf16_n inside the same closed command-list replay, zero per-layer host sync).
        std::vector<ze_command_list_handle_t> b_graphs(static_cast<size_t>(tp), nullptr);
        for (int r = 0; r < tp; ++r) {
            L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
            auto& b = rb[static_cast<size_t>(r)];
            b_graphs[static_cast<size_t>(r)] = l0.begin_record();
            ze_command_list_handle_t cl = b_graphs[static_cast<size_t>(r)];
            std::vector<ze_event_handle_t> peer_evs;
            peer_evs.reserve(static_cast<size_t>(tp - 1));
            for (int layer = 0; layer < graph_layers; ++layer) {
                const int cur = layer & 1;
                const int prev = cur ^ 1;
                const size_t slot_off = static_cast<size_t>(cur) * static_cast<size_t>(tp) * bf16_bytes;
                ze_event_handle_t my_ev = bgraph_events.at(static_cast<size_t>(cur * tp + r));
                if (p2p_ok) {
                    int copied = 0;
                    const int n_peers = tp - 1;
                    for (int dst = 0; dst < tp; ++dst) {
                        if (dst == r) continue;
                        ++copied;
                        void* dst_ptr = static_cast<uint8_t*>(rb[static_cast<size_t>(dst)].d_bcs_peer) +
                                        slot_off + static_cast<size_t>(r) * bf16_bytes;
                        ze_event_handle_t sig = (copied == n_peers) ? my_ev : nullptr;
                        ze_check(zeCommandListAppendMemoryCopy(cl, dst_ptr, b.d_src, bf16_bytes, sig, 0, nullptr),
                                 "zeCommandListAppendMemoryCopy(arm_b_graph_p2p)");
                    }
                } else {
                    void* dst_ptr = static_cast<uint8_t*>(shared_host_bcs) +
                                    slot_off + static_cast<size_t>(r) * bf16_bytes;
                    ze_check(zeCommandListAppendMemoryCopy(cl, dst_ptr, b.d_src, bf16_bytes, my_ev, 0, nullptr),
                             "zeCommandListAppendMemoryCopy(arm_b_graph_host)");
                }
                peer_evs.clear();
                for (int p = 0; p < tp; ++p) {
                    if (p != r) peer_evs.push_back(bgraph_events.at(static_cast<size_t>(cur * tp + p)));
                }
                l0.ccs_wait_many(peer_evs.data(), static_cast<uint32_t>(peer_evs.size()));
                if (layer > 0) {
                    // In-order command lists guarantee all peers have passed layer-1's wait on prev slot before
                    // signaling cur slot, so GPU-side event reset on prev slot is race-free.
                    l0.event_reset_on(cl, bgraph_events.at(static_cast<size_t>(prev * tp + r)));
                }
                void* peer_slab = static_cast<uint8_t*>(p2p_ok ? b.d_bcs_peer : shared_host_bcs) + slot_off;
                const int bcs_read_self = p2p_ok ? 0 : 1;
                l0.launch(b.k_reduce, static_cast<uint32_t>(M), 1u, 1u, lsz, 1u, 1u,
                          b.d_bcs_graph_dst, b.d_src, peer_slab, r, tp, H, elems, bcs_read_self);
            }
            l0.end_record(cl);
        }

        auto run_arm_a_once = [&]() -> double {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> th;
            th.reserve(static_cast<size_t>(tp));
            for (int r = 0; r < tp; ++r) {
                th.emplace_back([&, r]() {
                    l0s[static_cast<size_t>(r)]->submit_recorded_async(graphs[static_cast<size_t>(r)]);
                    l0s[static_cast<size_t>(r)]->sync_queue();
                });
            }
            for (auto& t : th) t.join();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            return us / static_cast<double>(graph_layers);
        };

        auto run_arm_b_graph_once = [&]() -> double {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> th;
            th.reserve(static_cast<size_t>(tp));
            for (int r = 0; r < tp; ++r) {
                th.emplace_back([&, r]() {
                    l0s[static_cast<size_t>(r)]->submit_recorded_async(b_graphs[static_cast<size_t>(r)]);
                    l0s[static_cast<size_t>(r)]->sync_queue();
                });
            }
            for (auto& t : th) t.join();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            // Reset the final active event slot outside the timed replay region before the next round.
            reset_bgraph_events();
            return us / static_cast<double>(graph_layers);
        };

        // Arm B_legacy: host-synced BCS/D2D peer copy (1 sync per rank) + host barrier +
        // ascending-rank deterministic BF16 reduction (`xe_p2p_reduce_bf16_n`) + sync.
        auto run_arm_b_legacy_op = [&]() -> double {
            const auto t0 = std::chrono::steady_clock::now();
            // Issue immediate CCS peer copies from the host thread across the shared ze_context_handle_t
            // with cross-device completion events, host-sync every rank, then launch reductions.
            for (int r = 0; r < tp; ++r) {
                L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
                auto& b = rb[static_cast<size_t>(r)];
                ze_event_handle_t my_ev = bgraph_events.at(static_cast<size_t>(r));
                if (p2p_ok) {
                    for (int dst = 0; dst < tp; ++dst) {
                        if (dst == r) continue;
                        void* dst_ptr = static_cast<uint8_t*>(rb[static_cast<size_t>(dst)].d_bcs_peer) +
                                        static_cast<size_t>(r) * bf16_bytes;
                        l0.d2d(dst_ptr, b.d_src, bf16_bytes);
                    }
                } else {
                    void* dst_ptr = static_cast<uint8_t*>(shared_host_bcs) + static_cast<size_t>(r) * bf16_bytes;
                    l0.d2d(dst_ptr, b.d_src, bf16_bytes);
                }
                l0.ccs_barrier_signal(my_ev);
            }
            for (int r = 0; r < tp; ++r) l0s[static_cast<size_t>(r)]->sync();
            std::vector<ze_event_handle_t> peer_evs;
            peer_evs.reserve(static_cast<size_t>(tp - 1));
            for (int r = 0; r < tp; ++r) {
                L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
                auto& b = rb[static_cast<size_t>(r)];
                peer_evs.clear();
                for (int p = 0; p < tp; ++p) {
                    if (p != r) peer_evs.push_back(bgraph_events.at(static_cast<size_t>(p)));
                }
                l0.ccs_wait_many(peer_evs.data(), static_cast<uint32_t>(peer_evs.size()));
                void* peer_slab = p2p_ok ? b.d_bcs_peer : shared_host_bcs;
                const int bcs_read_self = p2p_ok ? 0 : 1;
                l0.launch(b.k_reduce, static_cast<uint32_t>(M), 1u, 1u, lsz, 1u, 1u,
                          b.d_bcs_dst, b.d_src, peer_slab, r, tp, H, elems, bcs_read_self);
            }
            for (int r = 0; r < tp; ++r) l0s[static_cast<size_t>(r)]->sync();
            reset_bgraph_events();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        };

        // Discarded warmups before timed interleaved AB/BA rounds.
        uint32_t warm_err = 0u;
        if (include_mailbox) {
            (void)run_arm_a_once();
            warm_err = read_all_errs();
        }
        (void)run_arm_b_graph_once();
        for (int w = 0; w < 3; ++w) (void)run_arm_b_legacy_op();

        // Verify numerical parity (ndiff == 0 AND max_abs_err == 0.0) on active arms and cross-arm equality.
        int shape_diffs = 0;
        double shape_max_err = 0.0;
        for (int r = 0; r < tp; ++r) {
            std::vector<uint16_t> out_bg(static_cast<size_t>(elems));
            std::vector<uint16_t> out_bl(static_cast<size_t>(elems));
            l0s[static_cast<size_t>(r)]->d2h(out_bg.data(), rb[static_cast<size_t>(r)].d_bcs_graph_dst, bf16_bytes);
            l0s[static_cast<size_t>(r)]->d2h(out_bl.data(), rb[static_cast<size_t>(r)].d_bcs_dst, bf16_bytes);
            const auto pbg = compare_bf16(out_bg, h_golden);
            const auto pbl = compare_bf16(out_bl, h_golden);
            const auto pbgl = compare_bf16(out_bg, out_bl);
            shape_diffs += pbg.ndiff + pbl.ndiff + pbgl.ndiff;
            shape_max_err = std::max({shape_max_err, pbg.max_abs_err, pbl.max_abs_err, pbgl.max_abs_err});
            if (include_mailbox) {
                std::vector<uint16_t> out_a(static_cast<size_t>(elems));
                l0s[static_cast<size_t>(r)]->d2h(out_a.data(), rb[static_cast<size_t>(r)].d_dst, bf16_bytes);
                const auto pa = compare_bf16(out_a, h_golden);
                const auto pabg = compare_bf16(out_a, out_bg);
                shape_diffs += pa.ndiff + pabg.ndiff;
                shape_max_err = std::max({shape_max_err, pa.max_abs_err, pabg.max_abs_err});
            }
        }

        // Timed counterbalanced interleaved AB/BA rounds with per-round d_err == 0 verification.
        std::vector<double> mbox_us;
        std::vector<double> bgraph_us;
        std::vector<double> blegacy_us;
        mbox_us.reserve(static_cast<size_t>(rounds));
        bgraph_us.reserve(static_cast<size_t>(rounds));
        blegacy_us.reserve(static_cast<size_t>(rounds * bcs_ops));
        uint32_t any_err = warm_err;

        for (int rd = 0; rd < rounds; ++rd) {
            const bool a_first = ((rd & 1) == 0);
            if (a_first) {
                if (include_mailbox) { mbox_us.push_back(run_arm_a_once()); any_err |= read_all_errs(); }
                bgraph_us.push_back(run_arm_b_graph_once());
                for (int k = 0; k < bcs_ops; ++k) blegacy_us.push_back(run_arm_b_legacy_op());
            } else {
                for (int k = 0; k < bcs_ops; ++k) blegacy_us.push_back(run_arm_b_legacy_op());
                bgraph_us.push_back(run_arm_b_graph_once());
                if (include_mailbox) { mbox_us.push_back(run_arm_a_once()); any_err |= read_all_errs(); }
            }
        }

        for (int r = 0; r < tp; ++r) {
            if (graphs[static_cast<size_t>(r)]) {
                l0s[static_cast<size_t>(r)]->destroy_recorded(graphs[static_cast<size_t>(r)]);
            }
            if (b_graphs[static_cast<size_t>(r)]) {
                l0s[static_cast<size_t>(r)]->destroy_recorded(b_graphs[static_cast<size_t>(r)]);
            }
        }

        const double mbox_p50 = percentile(mbox_us, 0.50);
        const double mbox_p95 = percentile(mbox_us, 0.95);
        const double bgraph_p50 = percentile(bgraph_us, 0.50);
        const double bgraph_p95 = percentile(bgraph_us, 0.95);
        const double blegacy_p50 = percentile(blegacy_us, 0.50);
        const double blegacy_p95 = percentile(blegacy_us, 0.95);
        const double speedup_vs_graph = include_mailbox && mbox_p50 > 0.0 ? (bgraph_p50 / mbox_p50) : 1.0;
        const double speedup_vs_legacy = include_mailbox && mbox_p50 > 0.0 ? (blegacy_p50 / mbox_p50)
                                                                           : (bgraph_p50 > 0.0 ? (blegacy_p50 / bgraph_p50) : 0.0);
        const bool ok = (shape_diffs == 0 && shape_max_err == 0.0 && any_err == 0u);
        if (!ok) ++total_failures;

        std::printf("%-5d %-5d %-8zu | %6.2f / %6.2f | %6.2f / %6.2f | %6.2f / %6.2f | %6.2fx  | %6.2fx  | %s (nd=%d err=%u max=%.1e)\n",
                    M, H, bf16_bytes, mbox_p50, mbox_p95, bgraph_p50, bgraph_p95, blegacy_p50, blegacy_p95,
                    speedup_vs_graph, speedup_vs_legacy,
                    ok ? "PASS" : "FAIL", shape_diffs, any_err, shape_max_err);
    }

    // -------------------------------------------------------------------------
    // (C) Experimental INT32 Ring Reduce-Scatter + All-Gather exactness check
    //     (integer/fixed-point-only; NOT BF16 AllReduce)
    // -------------------------------------------------------------------------
    int total_i32_diffs = 0;
    uint32_t ring_err_mask = 0u;
    if (p2p_ok) {
        const Shape ring_sh = shapes.front();
        const int total_i32 = ring_sh.M * ring_sh.H;
        const size_t i32_bytes = static_cast<size_t>(total_i32) * sizeof(int32_t);
        const auto lay = xe2::tp_mailbox_layout(tp, ring_sh.M, ring_sh.H, total_i32);
        const uint32_t ring_nwg = 4u;
        bool ring_valid = true;
        try {
            xe2::tp_ring_validate_launch(tp, static_cast<int>(ring_nwg), static_cast<int>(lsz));
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "%s\n", ex.what());
            ring_valid = false;
            ++total_failures;
        }
        if (ring_valid) {
            reset_sync_state();
            std::uniform_int_distribution<int32_t> idist(-100000, 100000);
            std::vector<std::vector<int32_t>> h_i32(static_cast<size_t>(tp),
                                                    std::vector<int32_t>(static_cast<size_t>(total_i32)));
            std::vector<int32_t> h_i32_golden(static_cast<size_t>(total_i32), 0);
            for (int r = 0; r < tp; ++r) {
                for (int i = 0; i < total_i32; ++i) {
                    h_i32[static_cast<size_t>(r)][static_cast<size_t>(i)] = idist(rng);
                    h_i32_golden[static_cast<size_t>(i)] += h_i32[static_cast<size_t>(r)][static_cast<size_t>(i)];
                }
                l0s[static_cast<size_t>(r)]->h2d(rb[static_cast<size_t>(r)].d_i32_in,
                                                 h_i32[static_cast<size_t>(r)].data(), i32_bytes);
                l0s[static_cast<size_t>(r)]->memset_zero(rb[static_cast<size_t>(r)].d_i32_acc, i32_bytes);
                l0s[static_cast<size_t>(r)]->sync();
            }

            constexpr int kRingIters = 3;
            for (int it = 0; it < kRingIters; ++it) {
                std::vector<std::thread> th;
                th.reserve(static_cast<size_t>(tp));
                for (int r = 0; r < tp; ++r) {
                    th.emplace_back([&, r]() {
                        L0Runtime& l0 = *l0s[static_cast<size_t>(r)];
                        auto& b = rb[static_cast<size_t>(r)];
                        const int next_r = (r + 1) % tp;
                        auto& nb = rb[static_cast<size_t>(next_r)];
                        for (int s = 0; s < tp - 1; ++s) {
                            const auto sr = xe2::tp_ring_chunk_range(total_i32, tp, (r - s + tp) % tp);
                            const auto rr = xe2::tp_ring_chunk_range(total_i32, tp, (r - s - 1 + tp) % tp);
                            l0.launch(b.k_rs, ring_nwg, 1u, 1u, lsz, 1u, 1u,
                                      b.d_i32_in, b.d_i32_acc, nb.d_i32_mbox, nb.d_i32_flag, b.d_i32_mbox,
                                      b.d_i32_flag, b.d_i32_ep, b.d_err, sr.start, sr.count, rr.start, rr.count, s,
                                      lay.ring_max_chunk_u4, 1, 0);
                        }
                        for (int s = 0; s < tp - 1; ++s) {
                            const auto sr = xe2::tp_ring_chunk_range(total_i32, tp, (r + 1 - s + tp) % tp);
                            const auto rr = xe2::tp_ring_chunk_range(total_i32, tp, (r - s + tp) % tp);
                            l0.launch(b.k_ag, ring_nwg, 1u, 1u, lsz, 1u, 1u,
                                      b.d_i32_acc, nb.d_i32_mbox, nb.d_i32_flag, b.d_i32_mbox, b.d_i32_flag,
                                      b.d_i32_ep, b.d_err, sr.start, sr.count, rr.start, rr.count,
                                      lay.ring_max_chunk_u4, 1, 0);
                        }
                        l0.sync();
                    });
                }
                for (auto& t : th) t.join();
                ring_err_mask |= read_all_errs();
                for (int r = 0; r < tp; ++r) {
                    std::vector<int32_t> out(static_cast<size_t>(total_i32));
                    l0s[static_cast<size_t>(r)]->d2h(out.data(), rb[static_cast<size_t>(r)].d_i32_acc, i32_bytes);
                    for (int i = 0; i < total_i32; ++i) {
                        if (out[static_cast<size_t>(i)] != h_i32_golden[static_cast<size_t>(i)]) ++total_i32_diffs;
                    }
                }
            }
            if (total_i32_diffs != 0 || ring_err_mask != 0u) ++total_failures;
            std::printf("\n[experimental-i32-ring] iters=%d elems=%d ndiff=%d err_mask=%u (%s)\n",
                        kRingIters, total_i32, total_i32_diffs, ring_err_mask,
                        (total_i32_diffs == 0 && ring_err_mask == 0u) ? "PASS" : "FAIL");
        }
    }

    l0s[0]->destroy_event_pool(bgraph_events);
    if (shared_host_mbox) l0s[0]->free_host(shared_host_mbox);
    if (shared_host_flags) l0s[0]->free_host(shared_host_flags);
    if (shared_host_bcs) l0s[0]->free_host(shared_host_bcs);
    // Destroy per-rank allocations and borrowing L0Runtime instances BEFORE l0s[0] destroys the shared ze_context_handle_t.
    rb.clear();
    for (int r = tp - 1; r >= 0; --r) l0s[static_cast<size_t>(r)].reset();

    return (total_failures == 0) ? 0 : 1;
}
