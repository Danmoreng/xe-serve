// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Bit-exact GPU regression for non-P2P GPU-direct Host-USM TP collectives (zero CPU sync, zero PCIe AtomicOp).
// Exercises the Host-USM TP kernels (ar_host_small, hc_ar_host_fused [i8 + W8A16], tp_sum2,
// rs_host_pipe, ag_host_pipe, copy+barrier_host+ar_host_reduce, and 80x-AR L0 command-list replay)
// with a concurrent host peer thread on a single Xe2 GPU.
//
// Build from repository root:
//   g++ -std=c++20 -O3 -Wall -Wextra -pthread -Isrc tests/test_non_p2p_tp_host.cpp src/l0_runtime.cpp -lze_loader -o /tmp/test_non_p2p_tp_host
// Run:
//   /tmp/test_non_p2p_tp_host kernels [device_idx]
//   /tmp/test_non_p2p_tp_host --cpu   # HC and full-layer two-rank queue simulators
#include "l0_runtime.hpp"
#include "qwen4_model.hpp"
#include "qwen4_tp_pipeline_sim.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace xe2;

namespace {

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t bf16_sum2(uint16_t a, uint16_t b) {
    return f32_to_bf16_rne(bf16_to_f32(a) + bf16_to_f32(b));
}

inline uint16_t pattern_bf16(int iter, int rank, int idx) {
    uint32_t h = static_cast<uint32_t>(iter) * 2654435761u ^
                 static_cast<uint32_t>(rank) * 2246822519u ^
                 static_cast<uint32_t>(idx)  * 3266489917u;
    h ^= h >> 15;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    float v = static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 16384.0f;
    return f32_to_bf16_rne(v);
}

inline void host_signal_flag(volatile uint32_t* h_flags, int rank, int slot_id, uint32_t ep) {
    _mm_sfence();
    std::atomic_thread_fence(std::memory_order_release);
    h_flags[(static_cast<size_t>(rank) * 64u + static_cast<size_t>(slot_id)) * 32u] = ep;
    _mm_sfence();
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline void host_wait_flag(volatile uint32_t* h_flags, int peer_rank, int slot_id, uint32_t ep) {
    const volatile uint32_t* pf = h_flags + (static_cast<size_t>(peer_rank) * 64u + static_cast<size_t>(slot_id)) * 32u;
    auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        std::atomic_thread_fence(std::memory_order_acquire);
        if (static_cast<int32_t>(pf[0] - ep) >= 0) break;
        _mm_pause();
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 5.0) {
            throw std::runtime_error("Host peer wait timeout on slot " + std::to_string(slot_id) +
                                     " ep=" + std::to_string(ep) + " got=" + std::to_string(pf[0]));
        }
    }
}

} // namespace

struct CpuTpOp {
    Q4TPWork work;
    int tile = 0;
    Q4TPEvent signal, wait0, wait1;
};

int run_cpu_overlap_tests() {
    constexpr int TP = 2;
    auto row_copy = [](std::vector<uint16_t>& dst, const std::vector<uint16_t>& src, int row, int rows, int H) {
        const size_t off = (size_t)row * (size_t)H;
        std::memcpy(dst.data() + off, src.data() + off, (size_t)rows * (size_t)H * sizeof(uint16_t));
    };

    for (int M : {4096, 8192}) {
        for (int H : {8, 16}) {
            const size_t n = (size_t)M * (size_t)H;
            const int rows = M / 4;
            for (int direct_i = 0; direct_i < 2; ++direct_i) {
                for (int serial_i = 0; serial_i < 2; ++serial_i) {
                    const bool direct = direct_i != 0;
                    const bool serial = serial_i != 0;
                    std::vector<CpuTpOp> q[TP][2]; // [rank][0=CCS,1=BCS], in production emission order
                    for (int r = 0; r < TP; ++r) {
                        q4_tp_hc_schedule(r, direct, serial,
                            [&](Q4TPWork work, int tile, Q4TPEvent sig, Q4TPEvent w0, Q4TPEvent w1) {
                                CpuTpOp op{work, tile, sig, w0, w1};
                                const int which = (work == Q4TPWork::Start || work == Q4TPWork::HC || work == Q4TPWork::Join) ? 0 : 1;
                                q[r][which].push_back(op);
                            });
                    }

                    const CpuTpOp& hc0 = q[0][0][1]; // Start, HC0, ...
                    const CpuTpOp* send_ag0 = nullptr;
                    for (const CpuTpOp& op : q[0][1]) if (op.work == Q4TPWork::SendAG && op.tile == 0) send_ag0 = &op;
                    if (!send_ag0) {
                        std::printf("FAIL: cpu DAG missing SendAG0\n");
                        return 1;
                    }
                    if (serial) {
                        const int rs1 = direct ? 2 : 4;
                        if (hc0.wait0.slot != rs1 || hc0.wait1.slot != rs1 ||
                            send_ag0->wait0.slot != 6 || send_ag0->wait1.slot != 6) {
                            std::printf("FAIL: serialized cpu DAG dependencies are not both-phase barriers\n");
                            return 1;
                        }
                    } else {
                        const int rs0 = direct ? 1 : 3;
                        if (hc0.wait0.slot != rs0 || hc0.wait1.rank != -1 ||
                            send_ag0->wait0.slot != 5 || send_ag0->wait1.rank != -1) {
                            std::printf("FAIL: overlapped cpu DAG unnecessarily serializes adjacent phases\n");
                            return 1;
                        }
                    }

                    std::vector<uint16_t> part[TP], recv[TP], mixed[TP], host_stage(n), expect(n);
                    for (int r = 0; r < TP; ++r) {
                        part[r].resize(n);
                        recv[r].resize(n);
                        mixed[r].resize(n);
                    }

                    for (uint32_t seed = 1; seed <= 5; ++seed) {
                        for (int call = 0; call < 2; ++call) { // same memory, freshly reset events
                            for (size_t i = 0; i < n; ++i) {
                                part[0][i] = pattern_bf16(3000 + M + H + call, 0, (int)i);
                                part[1][i] = pattern_bf16(3000 + M + H + call, 1, (int)i);
                                expect[i] = bf16_sum2(part[0][i], part[1][i]);
                            }
                            for (int r = 0; r < TP; ++r) {
                                std::fill(recv[r].begin(), recv[r].end(), 0u);
                                std::fill(mixed[r].begin(), mixed[r].end(), 0u);
                            }
                            std::fill(host_stage.begin(), host_stage.end(), 0u);
                            bool signaled[TP][11] = {};
                            size_t pos[TP][2] = {};
                            size_t remaining = 0;
                            for (int r = 0; r < TP; ++r) remaining += q[r][0].size() + q[r][1].size();
                            uint32_t rng = seed * 747796405u + 2891336453u + (uint32_t)call;

                            while (remaining != 0) {
                                rng = rng * 1664525u + 1013904223u;
                                const int start = (int)(rng % 4u);
                                int chosen = -1, chosen_r = -1, chosen_q = -1;
                                for (int scan = 0; scan < 4 && chosen < 0; ++scan) {
                                    const int flat = (start + scan) & 3;
                                    const int r = flat >> 1;
                                    const int which = flat & 1;
                                    if (pos[r][which] >= q[r][which].size()) continue;
                                    const CpuTpOp& op = q[r][which][pos[r][which]];
                                    auto ready = [&](Q4TPEvent ev) {
                                        return ev.rank < 0 || signaled[ev.rank][ev.slot];
                                    };
                                    if (ready(op.wait0) && ready(op.wait1)) {
                                        chosen = flat;
                                        chosen_r = r;
                                        chosen_q = which;
                                    }
                                }
                                if (chosen < 0) {
                                    std::printf("FAIL: cpu DAG deadlock M=%d H=%d direct=%d serial=%d seed=%u call=%d\n",
                                                M, H, direct ? 1 : 0, serial ? 1 : 0, seed, call);
                                    return 1;
                                }
                                const int r = chosen_r;
                                CpuTpOp op = q[r][chosen_q][pos[r][chosen_q]++];
                                --remaining;
                                const int p = r ^ 1;
                                const int own_row = q4_tp_tile_row(M, r, op.tile);
                                const int peer_row = q4_tp_tile_row(M, p, op.tile);
                                switch (op.work) {
                                case Q4TPWork::Start:
                                    break;
                                case Q4TPWork::SendRS:
                                    row_copy(direct ? recv[p] : host_stage, part[r], peer_row, rows, H);
                                    break;
                                case Q4TPWork::PullRS:
                                    row_copy(recv[r], host_stage, own_row, rows, H);
                                    break;
                                case Q4TPWork::HC: {
                                    const size_t off = (size_t)own_row * (size_t)H;
                                    const size_t elems = (size_t)rows * (size_t)H;
                                    for (size_t i = 0; i < elems; ++i) {
                                        mixed[r][off + i] = bf16_sum2(part[r][off + i], recv[r][off + i]);
                                    }
                                    break;
                                }
                                case Q4TPWork::SendAG:
                                    row_copy(direct ? mixed[p] : host_stage, mixed[r], own_row, rows, H);
                                    break;
                                case Q4TPWork::PullAG:
                                    row_copy(mixed[r], host_stage, peer_row, rows, H);
                                    break;
                                case Q4TPWork::Join: {
                                    size_t diffs = 0;
                                    for (int rr = 0; rr < TP; ++rr) {
                                        for (size_t i = 0; i < n; ++i) if (mixed[rr][i] != expect[i]) ++diffs;
                                    }
                                    if (diffs != 0) {
                                        std::printf("FAIL: cpu DAG join mismatch M=%d H=%d direct=%d serial=%d seed=%u call=%d diffs=%zu\n",
                                                    M, H, direct ? 1 : 0, serial ? 1 : 0, seed, call, diffs);
                                        return 1;
                                    }
                                    break;
                                }
                                }
                                if (op.signal.rank >= 0) signaled[op.signal.rank][op.signal.slot] = true;
                            }
                        }
                    }
                    std::printf("[PASS=1] cpu DAG M=%d H=%d mode=%s/%s\n", M, H,
                                direct ? "direct" : "host-stage", serial ? "serial" : "overlap");
                }
            }
        }
    }
    std::printf("PASS: CPU TP DAG ordering and dataflow tests passed.\n");
    return tp_pipeline_sim::test();
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--cpu") return run_cpu_overlap_tests();
    const std::string kdir = (argc >= 2) ? std::string(argv[1]) : std::string("kernels");
    const int dev_idx      = (argc >= 3) ? std::atoi(argv[2]) : 0;

    L0Runtime l0(dev_idx);
    ze_module_handle_t mod = l0.load_module(kdir, "qwen4_ops_decode128", "-cl-std=CL3.0");

    auto k_hc_ar_host = l0.get_kernel(mod, "qwen4_hc_comb_norm_actq8_inj_ar_host_bf16");
    auto k_hc_ref     = l0.get_kernel(mod, "qwen4_hc_comb_norm_actq8_inj_bf16");
    auto k_ar_small   = l0.get_kernel(mod, "qwen4_tp_ar_host_small_bf16");
    auto k_bar_host   = l0.get_kernel(mod, "qwen4_tp_barrier_host");
    auto k_ar_reduce  = l0.get_kernel(mod, "qwen4_tp_ar_host_reduce_bf16");
    auto k_sum2       = l0.get_kernel(mod, "qwen4_tp_sum2_bf16");
    auto k_rs_pipe    = l0.get_kernel(mod, "qwen4_tp_rs_host_pipe_bf16");
    auto k_ag_pipe    = l0.get_kernel(mod, "qwen4_tp_ag_host_pipe_bf16");

    ze_kernel_indirect_access_flags_t ind =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST | ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    for (auto k : {k_hc_ar_host, k_ar_small, k_bar_host, k_ar_reduce, k_rs_pipe, k_ag_pipe}) {
        ze_check(zeKernelSetIndirectAccess(k, ind), "SetIndirectAccess");
    }

    constexpr int TP = 2;
    constexpr int H  = 2048;
    constexpr int MAX_M = 1024;
    constexpr int SLOT_STRIDE = MAX_M * H;
    constexpr int AG_STRIDE   = MAX_M * 4 * H;
    constexpr size_t FLAGS_BYTES = static_cast<size_t>(TP) * 64u * 32u * sizeof(uint32_t);
    constexpr size_t EPOCH_BYTES = 65u * 64u;

    uint16_t* h_recv  = static_cast<uint16_t*>(l0.alloc_host_wc(static_cast<size_t>(2) * TP * SLOT_STRIDE * 2u, 64));
    uint32_t* h_flags = static_cast<uint32_t*>(l0.alloc_host_wc(FLAGS_BYTES, 64));
    uint16_t* h_ag    = static_cast<uint16_t*>(l0.alloc_host_wc(static_cast<size_t>(2) * AG_STRIDE * 2u, 64));
    uint32_t* h_err   = static_cast<uint32_t*>(l0.alloc_host(64, 64));
    void* d_epoch     = l0.alloc_device(EPOCH_BYTES, 64);
    void* d_buf       = l0.alloc_device(static_cast<size_t>(MAX_M) * 4 * H * 2u, 64);

    auto reset_sync = [&]() {
        std::memset(h_flags, 0, FLAGS_BYTES);
        std::memset(h_err, 0, 64);
        l0.memset_zero(d_epoch, EPOCH_BYTES);
        l0.sync();
    };

    // 1. qwen4_tp_ar_host_small_bf16 (M = 1..32)
    for (int M : {1, 2, 4, 8, 12, 16, 31, 32}) {
        reset_sync();
        const int iters = 12;
        std::vector<uint16_t> gpu_in(M * H), peer_in(M * H), gpu_out(M * H);
        int total_diffs = 0;
        for (int it = 0; it < iters; ++it) {
            for (int i = 0; i < M * H; ++i) {
                gpu_in[i]  = pattern_bf16(it + 100 * M, 0, i);
                peer_in[i] = pattern_bf16(it + 100 * M, 1, i);
            }
            l0.h2d(d_buf, gpu_in.data(), static_cast<size_t>(M) * H * 2u);
            l0.sync();

            uint32_t ep = static_cast<uint32_t>(it + 1);
            uint32_t buf_slot = ep & 1u;
            std::thread peer([&]() {
                uint16_t* dst1 = h_recv + (static_cast<size_t>(buf_slot * TP + 1) * SLOT_STRIDE);
                for (int m = 0; m < M; ++m) {
                    std::memcpy(dst1 + static_cast<size_t>(m) * H, peer_in.data() + static_cast<size_t>(m) * H, static_cast<size_t>(H) * 2u);
                    host_signal_flag(h_flags, 1, 1 + m, ep);
                }
                for (int m = 0; m < M; ++m) host_wait_flag(h_flags, 0, 1 + m, ep);
            });

            l0.launch(k_ar_small, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                      d_buf, h_recv, h_flags, d_epoch, h_err, 0, TP, H, SLOT_STRIDE);
            l0.sync();
            peer.join();

            l0.d2h(gpu_out.data(), d_buf, static_cast<size_t>(M) * H * 2u);
            l0.sync();
            for (int i = 0; i < M * H; ++i) {
                if (gpu_out[i] != bf16_sum2(gpu_in[i], peer_in[i])) ++total_diffs;
            }
            const uint16_t* src0 = h_recv + (static_cast<size_t>(buf_slot * TP + 0) * SLOT_STRIDE);
            for (int i = 0; i < M * H; ++i) {
                if (src0[i] != gpu_in[i]) ++total_diffs;
            }
        }
        std::printf("[PASS=%d] ar_host_small    M=%4d | err=%u | diffs=%d\n",
                    (total_diffs == 0 && h_err[0] == 0) ? 1 : 0, M, h_err[0], total_diffs);
        if (total_diffs != 0 || h_err[0] != 0) return 1;
    }

    // 2. qwen4_hc_comb_norm_actq8_inj_ar_host_bf16 (both INT8 & W8A16 null-norm_i8 paths)
    {
        void* d_hc_state_a = l0.alloc_device(8 * 4 * H * 2u, 64);
        void* d_hc_state_b = l0.alloc_device(8 * 4 * H * 2u, 64);
        void* d_prev_r0    = l0.alloc_device(8 * H * 2u, 64);
        void* d_prev_sum   = l0.alloc_device(8 * H * 2u, 64);
        void* d_prev_inj   = l0.alloc_device(8 * 4 * 4u, 64);
        void* d_norm_w     = l0.alloc_device(4 * H * 2u, 64);
        void* d_inj_w      = l0.alloc_device(4 * 4 * H * 2u, 64);
        void* d_no_a       = l0.alloc_device(8 * 4 * H * 2u, 64);
        void* d_no_b       = l0.alloc_device(8 * 4 * H * 2u, 64);
        void* d_ni_a       = l0.alloc_device(8 * 4 * H, 64);
        void* d_ni_b       = l0.alloc_device(8 * 4 * H, 64);
        void* d_sx_a       = l0.alloc_device(8 * 4 * 4u, 64);
        void* d_sx_b       = l0.alloc_device(8 * 4 * 4u, 64);
        void* d_pi_a       = l0.alloc_device(8 * 16 * 4u, 64);
        void* d_pi_b       = l0.alloc_device(8 * 16 * 4u, 64);

        std::vector<uint16_t> norm_w(4 * H), inj_w(4 * 4 * H);
        for (int i = 0; i < 4 * H; ++i) norm_w[i] = pattern_bf16(7, 0, i);
        for (int i = 0; i < 4 * 4 * H; ++i) inj_w[i] = pattern_bf16(9, 1, i);
        l0.h2d(d_norm_w, norm_w.data(), norm_w.size() * 2u);
        l0.h2d(d_inj_w, inj_w.data(), inj_w.size() * 2u);
        l0.sync();

        for (int M : {1, 2, 4, 8}) {
            reset_sync();
            int diffs_hc = 0, diffs_no = 0, diffs_ni = 0, diffs_sx = 0, diffs_pi = 0;
            for (int it = 0; it < 6; ++it) {
                std::vector<uint16_t> hc0(M * 4 * H), r0(M * H), r1(M * H), rsum(M * H);
                std::vector<float> pinj(M * 4);
                for (int i = 0; i < M * 4 * H; ++i) hc0[i] = pattern_bf16(it + 50, 2, i);
                for (int i = 0; i < M * H; ++i) {
                    r0[i]   = pattern_bf16(it + 60, 0, i);
                    r1[i]   = pattern_bf16(it + 60, 1, i);
                    rsum[i] = bf16_sum2(r0[i], r1[i]);
                }
                for (int i = 0; i < M * 4; ++i) pinj[i] = 0.25f + 0.1f * static_cast<float>(i % 5);

                l0.h2d(d_hc_state_a, hc0.data(), hc0.size() * 2u);
                l0.h2d(d_hc_state_b, hc0.data(), hc0.size() * 2u);
                l0.h2d(d_prev_r0,    r0.data(),  r0.size() * 2u);
                l0.h2d(d_prev_sum,   rsum.data(), rsum.size() * 2u);
                l0.h2d(d_prev_inj,   pinj.data(), pinj.size() * 4u);
                l0.sync();

                l0.launch(k_hc_ref, 4u, static_cast<uint32_t>(M), 1u, 256u, 1u, 1u,
                          d_hc_state_b, d_prev_sum, d_prev_inj, d_norm_w, d_inj_w,
                          d_no_b, d_ni_b, d_sx_b, d_pi_b, H, 1, 1, 1e-6f);
                l0.sync();

                uint32_t ep = static_cast<uint32_t>(it + 1);
                uint32_t buf_slot = ep & 1u;
                std::thread peer([&]() {
                    uint16_t* dst1 = h_recv + (static_cast<size_t>(buf_slot * TP + 1) * SLOT_STRIDE);
                    for (int m = 0; m < M; ++m) {
                        std::memcpy(dst1 + static_cast<size_t>(m) * H, r1.data() + static_cast<size_t>(m) * H, static_cast<size_t>(H) * 2u);
                        host_signal_flag(h_flags, 1, 1 + m, ep);
                    }
                    for (int m = 0; m < M; ++m) host_wait_flag(h_flags, 0, 1 + m, ep);
                });

                void* ni_arg = (it & 1) ? nullptr : d_ni_a;
                void* sx_arg = (it & 1) ? nullptr : d_sx_a;
                l0.launch(k_hc_ar_host, 1u, static_cast<uint32_t>(M), 1u, 256u, 1u, 1u,
                          d_hc_state_a, d_prev_r0, d_prev_inj, d_norm_w, d_inj_w,
                          d_no_a, ni_arg, sx_arg, d_pi_a, H, 1, 1, 1e-6f,
                          h_recv, h_flags, d_epoch, h_err, 0, TP, SLOT_STRIDE);
                l0.sync();
                peer.join();

                std::vector<uint16_t> hc_a(M * 4 * H), hc_b(M * 4 * H), no_a(M * 4 * H), no_b(M * 4 * H);
                std::vector<int8_t> ni_a(M * 4 * H), ni_b(M * 4 * H);
                std::vector<float> sx_a(M * 4), sx_b(M * 4), pi_a(M * 16), pi_b(M * 16);
                l0.d2h(hc_a.data(), d_hc_state_a, hc_a.size() * 2u);
                l0.d2h(hc_b.data(), d_hc_state_b, hc_b.size() * 2u);
                l0.d2h(no_a.data(), d_no_a, no_a.size() * 2u);
                l0.d2h(no_b.data(), d_no_b, no_b.size() * 2u);
                l0.d2h(ni_a.data(), d_ni_a, ni_a.size());
                l0.d2h(ni_b.data(), d_ni_b, ni_b.size());
                l0.d2h(sx_a.data(), d_sx_a, sx_a.size() * 4u);
                l0.d2h(sx_b.data(), d_sx_b, sx_b.size() * 4u);
                l0.d2h(pi_a.data(), d_pi_a, pi_a.size() * 4u);
                l0.d2h(pi_b.data(), d_pi_b, pi_b.size() * 4u);
                l0.sync();

                for (size_t i = 0; i < hc_a.size(); ++i) if (hc_a[i] != hc_b[i]) ++diffs_hc;
                for (size_t i = 0; i < no_a.size(); ++i) if (no_a[i] != no_b[i]) ++diffs_no;
                if ((it & 1) == 0) {
                    for (size_t i = 0; i < ni_a.size(); ++i) if (ni_a[i] != ni_b[i]) ++diffs_ni;
                    for (size_t i = 0; i < sx_a.size(); ++i) if (sx_a[i] != sx_b[i]) ++diffs_sx;
                }
                for (size_t i = 0; i < pi_a.size(); ++i) if (pi_a[i] != pi_b[i]) ++diffs_pi;
            }
            int tot = diffs_hc + diffs_no + diffs_ni + diffs_sx + diffs_pi;
            std::printf("[PASS=%d] hc_ar_host_fused M=%4d | err=%u | diffs=(hc=%d no=%d ni=%d sx=%d pi=%d)\n",
                        (tot == 0 && h_err[0] == 0) ? 1 : 0, M, h_err[0],
                        diffs_hc, diffs_no, diffs_ni, diffs_sx, diffs_pi);
            if (tot != 0 || h_err[0] != 0) return 1;
        }
    }

    // 3. qwen4_tp_sum2_bf16: deterministic ascending-rank sum on isolated device allocations.
    for (int M : {12, 17, 1024, 8192}) {
        const int n_elems = M * H;
        std::vector<uint16_t> rank0_in(n_elems), rank1_in(n_elems), got(n_elems);
        for (int i = 0; i < n_elems; ++i) {
            rank0_in[i] = pattern_bf16(1100 + M, 0, i);
            rank1_in[i] = pattern_bf16(1100 + M, 1, i);
        }
        for (int rank : {0, 1}) {
            void* d_self = l0.alloc_device(static_cast<size_t>(n_elems) * 2u, 64);
            void* d_peer = l0.alloc_device(static_cast<size_t>(n_elems) * 2u, 64);
            const auto& self_in = rank == 0 ? rank0_in : rank1_in;
            const auto& peer_in = rank == 0 ? rank1_in : rank0_in;
            l0.h2d(d_self, self_in.data(), static_cast<size_t>(n_elems) * 2u);
            l0.h2d(d_peer, peer_in.data(), static_cast<size_t>(n_elems) * 2u);
            const uint32_t gx = (static_cast<uint32_t>(n_elems >> 3) + 255u) / 256u;
            l0.launch(k_sum2, gx, 1u, 1u, 256u, 1u, 1u, d_self, d_peer, rank, n_elems);
            l0.sync();
            l0.d2h(got.data(), d_self, static_cast<size_t>(n_elems) * 2u);
            l0.sync();
            int diffs = 0;
            for (int i = 0; i < n_elems; ++i) {
                if (got[i] != bf16_sum2(rank0_in[i], rank1_in[i])) ++diffs;
            }
            std::printf("[PASS=%d] tp_sum2          M=%4d rank=%d | diffs=%d\n", diffs == 0 ? 1 : 0, M, rank, diffs);
            if (diffs != 0) return 1;
        }
    }

    // Tail guard: n_elems aligned to 8 but not to the 256-thread work-group vector span.
    {
        constexpr int M = 17;
        const int n_elems = M * H - 8;
        std::vector<uint16_t> rank0_in(M * H), rank1_in(M * H), got(M * H);
        for (int i = 0; i < M * H; ++i) {
            rank0_in[i] = pattern_bf16(1300, 0, i);
            rank1_in[i] = pattern_bf16(1300, 1, i);
        }
        void* d_self = l0.alloc_device(static_cast<size_t>(M) * H * 2u, 64);
        void* d_peer = l0.alloc_device(static_cast<size_t>(M) * H * 2u, 64);
        l0.h2d(d_self, rank0_in.data(), rank0_in.size() * 2u);
        l0.h2d(d_peer, rank1_in.data(), rank1_in.size() * 2u);
        const uint32_t gx = (static_cast<uint32_t>(n_elems >> 3) + 255u) / 256u;
        l0.launch(k_sum2, gx, 1u, 1u, 256u, 1u, 1u, d_self, d_peer, 0, n_elems);
        l0.sync();
        l0.d2h(got.data(), d_self, static_cast<size_t>(M) * H * 2u);
        l0.sync();
        int diffs = 0;
        for (int i = 0; i < n_elems; ++i) if (got[i] != bf16_sum2(rank0_in[i], rank1_in[i])) ++diffs;
        for (int i = n_elems; i < M * H; ++i) if (got[i] != rank0_in[i]) ++diffs;
        std::printf("[PASS=%d] tp_sum2 tail    n=%d | diffs=%d\n", diffs == 0 ? 1 : 0, n_elems, diffs);
        if (diffs != 0) return 1;
    }

    // 4. qwen4_tp_rs_host_pipe_bf16 + qwen4_tp_ag_host_pipe_bf16 (odd & even M, 4*H AG)
    for (int M : {17, 101, 512, 1024}) {
        reset_sync();
        const int W = 16, TILE_V = 512;
        const int r0_0 = (M * 0) / TP, r0_1 = (M * 1) / TP;
        const int r1_0 = (M * 1) / TP, r1_1 = (M * 2) / TP;
        std::vector<uint16_t> gpu_in(M * H), peer_in(M * H), gpu_out(M * H);
        for (int i = 0; i < M * H; ++i) {
            gpu_in[i]  = pattern_bf16(400 + M, 0, i);
            peer_in[i] = pattern_bf16(400 + M, 1, i);
        }
        l0.h2d(d_buf, gpu_in.data(), static_cast<size_t>(M) * H * 2u);
        l0.sync();

        uint32_t wg_ep[16] = {};
        const int max_rows = (M + TP - 1) / TP;
        const int max_nv = (max_rows * H) >> 3;

        std::thread peer_rs([&]() {
            uint16_t* dst1 = h_recv + (static_cast<size_t>(1 * TP + 1) * SLOT_STRIDE);
            int dv0 = (r0_0 * H) >> 3, dnv = ((r0_1 - r0_0) * H) >> 3;
            int max_tiles = 0;
            for (int w = 0; w < W; ++w) {
                int v_beg = static_cast<int>((static_cast<long long>(max_nv) * w) / W);
                int v_end = static_cast<int>((static_cast<long long>(max_nv) * (w + 1)) / W);
                max_tiles = std::max(max_tiles, std::max(1, (v_end - v_beg + TILE_V - 1) / TILE_V));
            }
            for (int t = 0; t < max_tiles; ++t) {
                for (int w = 0; w < W; ++w) {
                    int v_beg = static_cast<int>((static_cast<long long>(max_nv) * w) / W);
                    int v_end = static_cast<int>((static_cast<long long>(max_nv) * (w + 1)) / W);
                    int nt = std::max(1, (v_end - v_beg + TILE_V - 1) / TILE_V);
                    if (t < nt) {
                        int t0 = v_beg + t * TILE_V;
                        int lim = std::min(std::min(t0 + TILE_V, v_end), dnv);
                        if (t0 < lim) {
                            std::memcpy(dst1 + static_cast<size_t>(dv0 + t0) * 8u,
                                        peer_in.data() + static_cast<size_t>(dv0 + t0) * 8u,
                                        static_cast<size_t>(lim - t0) * 16u);
                        }
                        host_signal_flag(h_flags, 1, 33 + w, wg_ep[w] + static_cast<uint32_t>(t + 1));
                    }
                }
            }
            for (int w = 0; w < W; ++w) {
                int v_beg = static_cast<int>((static_cast<long long>(max_nv) * w) / W);
                int v_end = static_cast<int>((static_cast<long long>(max_nv) * (w + 1)) / W);
                int nt = std::max(1, (v_end - v_beg + TILE_V - 1) / TILE_V);
                host_wait_flag(h_flags, 0, 33 + w, wg_ep[w] + static_cast<uint32_t>(nt));
                wg_ep[w] += static_cast<uint32_t>(nt);
            }
        });
        l0.launch(k_rs_pipe, 16u, 1u, 1u, 256u, 1u, 1u,
                  d_buf, h_recv, h_flags, d_epoch, h_err, 0, TP, M, H, SLOT_STRIDE);
        l0.sync();
        peer_rs.join();

        l0.d2h(gpu_out.data(), d_buf, static_cast<size_t>(M) * H * 2u);
        l0.sync();
        int rs_diffs = 0;
        for (int i = r0_0 * H; i < r0_1 * H; ++i) {
            if (gpu_out[i] != bf16_sum2(gpu_in[i], peer_in[i])) ++rs_diffs;
        }
        const uint16_t* pushed0 = h_recv + (static_cast<size_t>(1 * TP + 0) * SLOT_STRIDE);
        for (int i = r1_0 * H; i < r1_1 * H; ++i) {
            if (pushed0[i] != gpu_in[i]) ++rs_diffs;
        }

        const int RE = 4 * H;
        std::vector<uint16_t> ag_r0(M * RE), ag_r1(M * RE), ag_out(M * RE);
        for (int i = 0; i < M * RE; ++i) {
            ag_r0[i] = pattern_bf16(700 + M, 0, i);
            ag_r1[i] = pattern_bf16(700 + M, 1, i);
        }
        l0.h2d(d_buf, ag_r0.data(), static_cast<size_t>(M) * RE * 2u);
        l0.sync();
        const int ag_max_nv = (max_rows * RE) >> 3;
        std::thread peer_ag([&]() {
            uint16_t* ag_slot = h_ag + static_cast<size_t>(0) * AG_STRIDE;
            int rv0 = (r1_0 * RE) >> 3, rnv = ((r1_1 - r1_0) * RE) >> 3;
            int max_tiles = 0;
            for (int w = 0; w < W; ++w) {
                int v_beg = static_cast<int>((static_cast<long long>(ag_max_nv) * w) / W);
                int v_end = static_cast<int>((static_cast<long long>(ag_max_nv) * (w + 1)) / W);
                max_tiles = std::max(max_tiles, std::max(1, (v_end - v_beg + TILE_V - 1) / TILE_V));
            }
            for (int t = 0; t < max_tiles; ++t) {
                for (int w = 0; w < W; ++w) {
                    int v_beg = static_cast<int>((static_cast<long long>(ag_max_nv) * w) / W);
                    int v_end = static_cast<int>((static_cast<long long>(ag_max_nv) * (w + 1)) / W);
                    int nt = std::max(1, (v_end - v_beg + TILE_V - 1) / TILE_V);
                    if (t < nt) {
                        int t0 = v_beg + t * TILE_V;
                        int lim = std::min(std::min(t0 + TILE_V, v_end), rnv);
                        if (t0 < lim) {
                            std::memcpy(ag_slot + static_cast<size_t>(rv0 + t0) * 8u,
                                        ag_r1.data() + static_cast<size_t>(rv0 + t0) * 8u,
                                        static_cast<size_t>(lim - t0) * 16u);
                        }
                        host_signal_flag(h_flags, 1, 33 + w, wg_ep[w] + static_cast<uint32_t>(t + 1));
                    }
                }
            }
            for (int w = 0; w < W; ++w) {
                int v_beg = static_cast<int>((static_cast<long long>(ag_max_nv) * w) / W);
                int v_end = static_cast<int>((static_cast<long long>(ag_max_nv) * (w + 1)) / W);
                int nt = std::max(1, (v_end - v_beg + TILE_V - 1) / TILE_V);
                host_wait_flag(h_flags, 0, 33 + w, wg_ep[w] + static_cast<uint32_t>(nt));
                wg_ep[w] += static_cast<uint32_t>(nt);
            }
        });
        l0.launch(k_ag_pipe, 16u, 1u, 1u, 256u, 1u, 1u,
                  d_buf, h_ag, h_flags, d_epoch, h_err, 0, TP, M, RE, AG_STRIDE);
        l0.sync();
        peer_ag.join();

        l0.d2h(ag_out.data(), d_buf, static_cast<size_t>(M) * RE * 2u);
        l0.sync();
        int ag_diffs = 0;
        for (int i = r0_0 * RE; i < r0_1 * RE; ++i) if (ag_out[i] != ag_r0[i]) ++ag_diffs;
        for (int i = r1_0 * RE; i < r1_1 * RE; ++i) if (ag_out[i] != ag_r1[i]) ++ag_diffs;
        const uint16_t* ag_pushed0 = h_ag + static_cast<size_t>(0) * AG_STRIDE;
        for (int i = r0_0 * RE; i < r0_1 * RE; ++i) if (ag_pushed0[i] != ag_r0[i]) ++ag_diffs;

        std::printf("[PASS=%d] rs+ag_host_pipe  M=%4d | err=%u | rs_diffs=%d | ag_diffs=%d\n",
                    (rs_diffs == 0 && ag_diffs == 0 && h_err[0] == 0) ? 1 : 0, M, h_err[0], rs_diffs, ag_diffs);
        if (rs_diffs != 0 || ag_diffs != 0 || h_err[0] != 0) return 1;
    }

    // 5. Copy-engine D2H + qwen4_tp_barrier_host + qwen4_tp_ar_host_reduce_bf16
    for (int M : {33, 64, 512, 1024}) {
        reset_sync();
        const int n_elems = M * H;
        std::vector<uint16_t> gpu_in(n_elems), peer_in(n_elems), gpu_out(n_elems);
        int diffs = 0;
        for (int it = 0; it < 4; ++it) {
            for (int i = 0; i < n_elems; ++i) {
                gpu_in[i]  = pattern_bf16(900 + it + M, 0, i);
                peer_in[i] = pattern_bf16(900 + it + M, 1, i);
            }
            l0.h2d(d_buf, gpu_in.data(), static_cast<size_t>(n_elems) * 2u);
            l0.sync();
            uint32_t ep = static_cast<uint32_t>(it + 1);
            int slot = static_cast<int>(ep & 1u);
            std::thread peer([&]() {
                uint16_t* dst1 = h_recv + (static_cast<size_t>(slot * TP + 1) * SLOT_STRIDE);
                std::memcpy(dst1, peer_in.data(), static_cast<size_t>(n_elems) * 2u);
                host_signal_flag(h_flags, 1, 0, ep);
                host_wait_flag(h_flags, 0, 0, ep);
            });
            uint16_t* dst0 = h_recv + (static_cast<size_t>(slot * TP + 0) * SLOT_STRIDE);
            l0.d2h(dst0, d_buf, static_cast<size_t>(n_elems) * 2u);
            l0.launch(k_bar_host, 1u, 1u, 1u, 1u, 1u, 1u, h_flags, d_epoch, h_err, 0, TP);
            uint32_t gx = (static_cast<uint32_t>(n_elems >> 3) + 255u) / 256u;
            l0.launch(k_ar_reduce, gx, 1u, 1u, 256u, 1u, 1u,
                      d_buf, h_recv, d_epoch, slot, 0, TP, n_elems, SLOT_STRIDE);
            l0.sync();
            peer.join();
            l0.d2h(gpu_out.data(), d_buf, static_cast<size_t>(n_elems) * 2u);
            l0.sync();
            for (int i = 0; i < n_elems; ++i) {
                if (gpu_out[i] != bf16_sum2(gpu_in[i], peer_in[i])) ++diffs;
            }
        }
        std::printf("[PASS=%d] copy+bar+reduce  M=%4d | err=%u | diffs=%d\n",
                    (diffs == 0 && h_err[0] == 0) ? 1 : 0, M, h_err[0], diffs);
        if (diffs != 0 || h_err[0] != 0) return 1;
    }

    // 6. 80-call L0 Recorded Command-List Replay Stress (10x = 800 calls)
    {
        reset_sync();
        constexpr int M = 1;
        constexpr int N_LAYERS_AR = 80;
        constexpr int N_REPLAYS   = 10;
        std::vector<uint16_t> init_v(M * H, f32_to_bf16_rne(1.0f));
        l0.h2d(d_buf, init_v.data(), static_cast<size_t>(M) * H * 2u);
        l0.sync();

        ze_command_list_handle_t cl = l0.begin_record();
        for (int c = 0; c < N_LAYERS_AR; ++c) {
            l0.launch(k_ar_small, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                      d_buf, h_recv, h_flags, d_epoch, h_err, 0, TP, H, SLOT_STRIDE);
        }
        l0.end_record(cl);

        std::thread peer([&]() {
            std::vector<uint16_t> add_v(M * H, f32_to_bf16_rne(0.0f));
            for (int c = 0; c < N_LAYERS_AR * N_REPLAYS; ++c) {
                uint32_t ep = static_cast<uint32_t>(c + 1);
                uint32_t buf_slot = ep & 1u;
                uint16_t* dst1 = h_recv + (static_cast<size_t>(buf_slot * TP + 1) * SLOT_STRIDE);
                std::memcpy(dst1, add_v.data(), static_cast<size_t>(M) * H * 2u);
                host_signal_flag(h_flags, 1, 1, ep);
                host_wait_flag(h_flags, 0, 1, ep);
            }
        });

        auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < N_REPLAYS; ++rep) {
            l0.submit_recorded(cl);
            l0.sync_queue();
        }
        auto t1 = std::chrono::steady_clock::now();
        peer.join();
        l0.destroy_recorded(cl);

        std::vector<uint16_t> out_v(M * H);
        l0.d2h(out_v.data(), d_buf, static_cast<size_t>(M) * H * 2u);
        l0.sync();
        int diffs = 0;
        for (int i = 0; i < M * H; ++i) if (out_v[i] != init_v[i]) ++diffs;
        double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("[PASS=%d] 80x-AR L0-Graph Replay x%d (800 calls) | err=%u | diffs=%d | %.3f ms/step (%.2f us/AR)\n",
                    (diffs == 0 && h_err[0] == 0) ? 1 : 0, N_REPLAYS, h_err[0], diffs,
                    total_ms / N_REPLAYS, (total_ms * 1000.0) / (N_LAYERS_AR * N_REPLAYS));
        if (diffs != 0 || h_err[0] != 0) return 1;
    }

    std::printf("PASS: all non-P2P Host-USM TP collective tests passed bit-exact (0 diffs, 0 timeouts).\n");
    return 0;
}
