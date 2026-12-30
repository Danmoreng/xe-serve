// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Standalone Wave-4 receipt-grade GPU microbenchmark for Moonshot M1/M2:
//   1. M1a (Immediate-Append): interleaved AB/BA rounds (with discarded warmups) comparing legacy
//      replay-queue ordering (XE_L0_IMM_APPEND=0) vs unified immediate-append (XE_L0_IMM_APPEND=1)
//      across production sync_before_recorded_replay() + submit_recorded_async() + defer_last_submission(),
//      reporting median wall time, host syncs, and implicit drains.
//   2. M1b (Device-Only Copy Events): verifies fail-closed event_host_sync() / event_host_reset() /
//      OOB copy_handoff_event(), proves multi-round GPU-side reset & payload reuse, and runs
//      interleaved AB/BA CCS->BCS->CCS copy hand-off latency (host-visible vs device-only events).
//   3. M2  (Zero-Wait 64 B Gumbel Sampler): auto-resolves the default kernel directory when --kernels
//      is omitted, runs interleaved AB/BA rounds over a 16-row varying logit bank for both M=1 serial
//      and M=1+7 speculative verify batches, asserting bit-for-bit ndiff == 0 against the CPU oracle.
//
// Usage:
//   ./bench_zero_wait_l0_gpu [--device 0] [--iters 128] [--warmup 16] [--rounds 5]
//                            [--vocab 151936] [--rows 8] [--kernels <dir>]

#include "gpu_zero_wait_sampling.hpp"
#include "l0_runtime.hpp"
#include "xe_core/spec_verify.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double median_of(std::vector<double> xs) {
    if (xs.empty()) return 0.0;
    std::sort(xs.begin(), xs.end());
    const size_t n = xs.size();
    return (n % 2 == 1) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
}

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (had_old) setenv(key.c_str(), old_val.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

bool has_xe2_ops_kernel(const std::filesystem::path& dir) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return false;
    return std::filesystem::is_regular_file(dir / "xe2_ops.spv", ec) ||
           std::filesystem::is_regular_file(dir / "xe2_ops.cl", ec);
}

std::string resolve_default_kernel_dir(const std::string& explicit_dir) {
    if (!explicit_dir.empty()) return explicit_dir;
    std::vector<std::filesystem::path> candidates;
    if (const char* env_dir = std::getenv("XE_KERNEL_DIR")) {
        if (*env_dir) candidates.emplace_back(env_dir);
    }
    candidates.emplace_back("kernels");
    candidates.emplace_back("../kernels");
    candidates.emplace_back("../../kernels");
#if defined(__linux__)
    std::array<char, 4096> exe_buf{};
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf.data(), exe_buf.size() - 1);
    if (n > 0) {
        exe_buf[static_cast<size_t>(n)] = '\0';
        std::filesystem::path exe_dir = std::filesystem::path(exe_buf.data()).parent_path();
        candidates.push_back(exe_dir / "kernels");
        candidates.push_back(exe_dir.parent_path() / "kernels");
        candidates.push_back(exe_dir.parent_path().parent_path() / "kernels");
    }
#endif
    candidates.emplace_back("/usr/local/share/xe-serve/kernels");
    for (const auto& c : candidates) {
        if (has_xe2_ops_kernel(c)) {
            std::error_code ec;
            auto canon = std::filesystem::weakly_canonical(c, ec);
            return ec ? c.string() : canon.string();
        }
    }
    return {};
}

} // namespace

int main(int argc, char** argv) {
    int device_idx = 0;
    int iters = 128;
    int warmup = 16;
    int rounds = 5;
    int vocab = 151936;
    int verify_rows = 8;
    std::string explicit_kernel_dir;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device_idx = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::max(8, std::atoi(argv[++i]));
        else if (a == "--warmup" && i + 1 < argc) warmup = std::max(1, std::atoi(argv[++i]));
        else if (a == "--rounds" && i + 1 < argc) rounds = std::max(3, std::atoi(argv[++i]));
        else if (a == "--vocab" && i + 1 < argc) vocab = std::max(256, std::atoi(argv[++i]));
        else if (a == "--rows" && i + 1 < argc) verify_rows = std::clamp(std::atoi(argv[++i]), 2, 16);
        else if (a == "--kernels" && i + 1 < argc) explicit_kernel_dir = argv[++i];
    }

    const std::string kernel_dir = resolve_default_kernel_dir(explicit_kernel_dir);

    // -------------------------------------------------------------------------
    // M1a: Interleaved AB/BA — Legacy replay queue (XE_L0_IMM_APPEND=0) vs
    //      Unified Immediate-Append (XE_L0_IMM_APPEND=1)
    // -------------------------------------------------------------------------
    {
        auto make_rt = [&](const char* imm_flag) {
            ScopedEnv env("XE_L0_IMM_APPEND", imm_flag);
            return std::make_unique<xe2::L0Runtime>(device_idx);
        };
        auto rt_a = make_rt("0");
        auto rt_b = make_rt("1");

        std::printf("[bench_zero_wait_l0_gpu] device=%d iters=%d warmup=%d rounds=%d vocab=%d rows=%d "
                    "imm_append_avail=%d recorded_on_imm(A/B)=%d/%d kernels=%s\n",
                    device_idx, iters, warmup, rounds, vocab, verify_rows,
                    rt_b->imm_append_available() ? 1 : 0,
                    rt_a->recorded_ordered_with_imm() ? 1 : 0,
                    rt_b->recorded_ordered_with_imm() ? 1 : 0,
                    kernel_dir.empty() ? "<not-found>" : kernel_dir.c_str());

        constexpr size_t kCopyBytes = 4096;
        struct M1aCtx {
            xe2::L0Runtime& rt;
            void* d_src = nullptr;
            void* d_dst = nullptr;
            void* h_tag = nullptr;
            ze_command_list_handle_t rec = nullptr;

            explicit M1aCtx(xe2::L0Runtime& r) : rt(r) {
                d_src = rt.alloc_device(kCopyBytes, 64);
                d_dst = rt.alloc_device(kCopyBytes, 64);
                h_tag = rt.alloc_host(64, 64);
                rt.memset_zero(d_src, kCopyBytes);
                rt.memset_zero(d_dst, kCopyBytes);
                rt.sync();
                rec = rt.begin_record();
                rt.d2d(d_dst, d_src, kCopyBytes);
                rt.d2h(h_tag, d_dst, 64);
                rt.end_record(rec);
            }
            ~M1aCtx() {
                if (rec) rt.destroy_recorded(rec);
                if (h_tag) rt.free_host(h_tag);
                if (d_dst) rt.free_device(d_dst, kCopyBytes);
                if (d_src) rt.free_device(d_src, kCopyBytes);
            }

            void run_steps(int n) {
                for (int i = 0; i < n; ++i) {
                    rt.d2d(d_src, d_dst, 64); // immediate-list work before graph replay
                    bool imm_dirty = true;
                    rt.sync_before_recorded_replay(imm_dirty);
                    rt.submit_recorded_async(rec);
                    rt.defer_last_submission();
                    rt.d2d(d_dst, d_src, 64); // triggers implicit drain on legacy replay queue; 0 drains on imm-append
                    rt.sync();
                }
            }
        };

        M1aCtx ctx_a(*rt_a);
        M1aCtx ctx_b(*rt_b);

        // Discarded warmups on both variants.
        ctx_a.run_steps(warmup);
        ctx_b.run_steps(warmup);

        std::vector<double> ms_a_rounds, ms_b_rounds;
        uint64_t syncs_a_tot = 0, drains_a_tot = 0;
        uint64_t syncs_b_tot = 0, drains_b_tot = 0;

        auto measure_a = [&]() {
            const uint64_t s0 = rt_a->rt_syncs_;
            const uint64_t d0 = rt_a->rt_implicit_drains_;
            auto t0 = std::chrono::steady_clock::now();
            ctx_a.run_steps(iters);
            ms_a_rounds.push_back(ms_since(t0));
            syncs_a_tot += (rt_a->rt_syncs_ - s0);
            drains_a_tot += (rt_a->rt_implicit_drains_ - d0);
        };
        auto measure_b = [&]() {
            const uint64_t s0 = rt_b->rt_syncs_;
            const uint64_t d0 = rt_b->rt_implicit_drains_;
            auto t0 = std::chrono::steady_clock::now();
            ctx_b.run_steps(iters);
            ms_b_rounds.push_back(ms_since(t0));
            syncs_b_tot += (rt_b->rt_syncs_ - s0);
            drains_b_tot += (rt_b->rt_implicit_drains_ - d0);
        };

        for (int r = 0; r < rounds; ++r) {
            if ((r & 1) == 0) { measure_a(); measure_b(); }
            else              { measure_b(); measure_a(); }
        }

        const double med_a = median_of(ms_a_rounds);
        const double med_b = median_of(ms_b_rounds);
        std::printf("[M1a imm-append AB/BA] rounds=%d | legacy_med=%.3f ms (%.1f us/iter, syncs/r=%llu, drains/r=%llu) | "
                    "imm_append_med=%.3f ms (%.1f us/iter, syncs/r=%llu, drains/r=%llu) | speedup=%.2fx\n",
                    rounds,
                    med_a, med_a * 1e3 / iters,
                    (unsigned long long)(syncs_a_tot / uint64_t(rounds)),
                    (unsigned long long)(drains_a_tot / uint64_t(rounds)),
                    med_b, med_b * 1e3 / iters,
                    (unsigned long long)(syncs_b_tot / uint64_t(rounds)),
                    (unsigned long long)(drains_b_tot / uint64_t(rounds)),
                    med_a / std::max(med_b, 1e-9));
    }

    // Primary runtime for M1b and M2.
    xe2::L0Runtime rt(device_idx);

    // -------------------------------------------------------------------------
    // M1b: Device-only copy hand-off events — fail-closed guards, GPU-reset
    //      reuse verification, and interleaved AB/BA CCS->BCS->CCS latency
    // -------------------------------------------------------------------------
    if (rt.init_copy_engine(8)) {
        rt.init_copy_gpu_events(8);
        ze_event_handle_t gpu_ev0 = rt.copy_handoff_event(0);
        ze_event_handle_t gpu_ev1 = rt.copy_handoff_event(1);

        // Fail-closed guard 1: event_host_sync must reject device-only handle.
        bool host_sync_rejected = false;
        try { rt.event_host_sync(gpu_ev0); }
        catch (const std::logic_error&) { host_sync_rejected = true; }
        if (!host_sync_rejected) {
            std::fprintf(stderr, "[M1b] FAIL: event_host_sync accepted device-only copy event\n");
            return 2;
        }
        // Fail-closed guard 2: event_host_reset must reject device-only handle.
        bool host_reset_rejected = false;
        try { rt.event_host_reset(gpu_ev0); }
        catch (const std::logic_error&) { host_reset_rejected = true; }
        if (!host_reset_rejected) {
            std::fprintf(stderr, "[M1b] FAIL: event_host_reset accepted device-only copy event\n");
            return 2;
        }
        // Fail-closed guard 3: out-of-bounds copy_handoff_event must throw std::out_of_range.
        bool oob_rejected = false;
        try { (void)rt.copy_handoff_event(static_cast<uint32_t>(rt.copy_gpu_event_count())); }
        catch (const std::out_of_range&) { oob_rejected = true; }
        if (!oob_rejected) {
            std::fprintf(stderr, "[M1b] FAIL: out-of-bounds copy_handoff_event did not throw\n");
            return 2;
        }

        // Functional multi-round GPU-side reset & payload reuse verification.
        constexpr size_t kHandoffBytes = 64 * 1024;
        void* d_a = rt.alloc_device(kHandoffBytes, 64);
        void* d_b = rt.alloc_device(kHandoffBytes, 64);
        auto* h_src = static_cast<uint32_t*>(rt.alloc_host(kHandoffBytes, 64));
        auto* h_dst = static_cast<uint32_t*>(rt.alloc_host(kHandoffBytes, 64));

        for (uint32_t step = 1; step <= 4; ++step) {
            const uint32_t tag = 0xA5000000u | step;
            h_src[0] = tag;
            h_src[kHandoffBytes / sizeof(uint32_t) - 1] = tag ^ 0x5555u;
            h_dst[0] = 0u;
            rt.h2d(d_a, h_src, kHandoffBytes);
            rt.ccs_barrier_signal(gpu_ev0);
            rt.copy_bcs(d_b, d_a, kHandoffBytes, gpu_ev1, 1u, &gpu_ev0);
            rt.ccs_wait(gpu_ev1);
            rt.d2h(h_dst, d_b, kHandoffBytes);
            rt.ccs_reset_event(gpu_ev0);
            rt.ccs_reset_event(gpu_ev1);
            rt.sync();
            if (h_dst[0] != tag || h_dst[kHandoffBytes / sizeof(uint32_t) - 1] != (tag ^ 0x5555u)) {
                std::fprintf(stderr, "[M1b] FAIL: GPU-reset reuse mismatch at step %u (got 0x%08x expected 0x%08x)\n",
                             step, h_dst[0], tag);
                return 2;
            }
        }

        // Interleaved AB/BA CCS->BCS->CCS hand-off benchmark:
        //   A = host-visible copy_event(0..3) vs B = device-only copy_handoff_event(0..3).
        // Double-buffered ping-pong (e0[i&1], e1[i&1]) prevents BCS i+1 from consuming a stale
        // e0 before CCS i resets it across asynchronous CCS/BCS immediate lists.
        ze_event_handle_t hv_e0[2]  = {rt.copy_event(0), rt.copy_event(2)};
        ze_event_handle_t hv_e1[2]  = {rt.copy_event(1), rt.copy_event(3)};
        ze_event_handle_t gpu_e0[2] = {rt.copy_handoff_event(0), rt.copy_handoff_event(2)};
        ze_event_handle_t gpu_e1[2] = {rt.copy_handoff_event(1), rt.copy_handoff_event(3)};
        auto run_handoff = [&](ze_event_handle_t e0[2], ze_event_handle_t e1[2], int n) {
            for (int i = 0; i < n; ++i) {
                ze_event_handle_t a = e0[i & 1];
                ze_event_handle_t b = e1[i & 1];
                rt.d2d(d_a, d_b, 4096);
                rt.ccs_barrier_signal(a);
                rt.copy_bcs(d_b, d_a, kHandoffBytes, b, 1u, &a);
                rt.ccs_wait(b);
                rt.ccs_reset_event(a);
                rt.ccs_reset_event(b);
            }
            rt.sync();
        };

        run_handoff(hv_e0, hv_e1, warmup);
        run_handoff(gpu_e0, gpu_e1, warmup);

        std::vector<double> ms_hv_rounds, ms_dev_rounds;
        for (int r = 0; r < rounds; ++r) {
            if ((r & 1) == 0) {
                auto t0 = std::chrono::steady_clock::now();
                run_handoff(hv_e0, hv_e1, iters);
                ms_hv_rounds.push_back(ms_since(t0));
                auto t1 = std::chrono::steady_clock::now();
                run_handoff(gpu_e0, gpu_e1, iters);
                ms_dev_rounds.push_back(ms_since(t1));
            } else {
                auto t1 = std::chrono::steady_clock::now();
                run_handoff(gpu_e0, gpu_e1, iters);
                ms_dev_rounds.push_back(ms_since(t1));
                auto t0 = std::chrono::steady_clock::now();
                run_handoff(hv_e0, hv_e1, iters);
                ms_hv_rounds.push_back(ms_since(t0));
            }
        }
        const double med_hv = median_of(ms_hv_rounds);
        const double med_dev = median_of(ms_dev_rounds);
        std::printf("[M1b device-only events AB/BA] copy_gpu_events=%zu fail_closed=PASS reuse_4x=PASS | "
                    "host_vis_med=%.3f ms (%.1f us/handoff) | dev_only_med=%.3f ms (%.1f us/handoff) | speedup=%.2fx\n",
                    rt.copy_gpu_event_count(),
                    med_hv, med_hv * 1e3 / iters,
                    med_dev, med_dev * 1e3 / iters,
                    med_hv / std::max(med_dev, 1e-9));

        rt.free_host(h_dst);
        rt.free_host(h_src);
        rt.free_device(d_b, kHandoffBytes);
        rt.free_device(d_a, kHandoffBytes);
    } else {
        std::printf("[M1b device-only events] SKIP (no BCS copy engine)\n");
    }

    // -------------------------------------------------------------------------
    // M2: Zero-Wait 64 B Gumbel Sampler — Interleaved AB/BA over a 16-row
    //     varying logit bank for M=1 serial and M=verify_rows speculative verify
    // -------------------------------------------------------------------------
    if (kernel_dir.empty()) {
        std::fprintf(stderr, "[M2] FAIL: could not locate kernels/xe2_ops.{spv,cl}; pass --kernels <dir>\n");
        return 3;
    }

    ze_module_handle_t mod_256 = rt.load_module(kernel_dir, "xe2_ops");
    ze_module_handle_t mod_128 = nullptr;
    try {
        mod_128 = rt.load_module(kernel_dir, "xe2_ops_decode128");
    } catch (...) {
        mod_128 = nullptr;
    }
    xe2::GpuZeroWaitSamplerDevice<xe2::L0Runtime, ze_module_handle_t> dev(rt, mod_256, mod_128, verify_rows);
    if (!dev.available()) {
        std::fprintf(stderr, "[M2] FAIL: GpuZeroWaitSamplerDevice unavailable\n");
        return 3;
    }

    constexpr int kBank = 16;
    const size_t row_bytes = static_cast<size_t>(vocab) * sizeof(float);
    const size_t batch_bytes = static_cast<size_t>(verify_rows) * row_bytes;
    std::array<void*, kBank> d_bank{};
    std::mt19937 rng(42u);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<float> h_init(static_cast<size_t>(verify_rows) * static_cast<size_t>(vocab));
    for (int b = 0; b < kBank; ++b) {
        d_bank[static_cast<size_t>(b)] = rt.alloc_device(batch_bytes, 64);
        for (float& v : h_init) v = dist(rng);
        // Inject distinct peaked modes + ties per bank slot so argmax winners vary across iterations.
        for (int r = 0; r < verify_rows; ++r) {
            float* row = h_init.data() + static_cast<size_t>(r) * static_cast<size_t>(vocab);
            const int peak = (b * 997 + r * 131 + 17) % vocab;
            const int tie = (peak + 1024) % vocab;
            row[peak] = 11.5f;
            row[tie] = 11.5f;
        }
        rt.h2d(d_bank[static_cast<size_t>(b)], h_init.data(), batch_bytes);
    }
    rt.sync();

    const uint64_t key = xe2::zero_wait_gumbel_key(12345u);
    const float temperature = 0.8f;
    std::vector<float> d2h_buf(static_cast<size_t>(verify_rows) * static_cast<size_t>(vocab));

    // --- M2a: Single-row (M=1) serial decode AB/BA ---
    {
        std::vector<int> cpu_toks(static_cast<size_t>(iters));
        std::vector<int> gpu_toks(static_cast<size_t>(iters));
        xe2::ZeroWaitSamplerStats stats{};

        auto run_legacy_m1 = [&](int n, std::vector<int>* out) {
            for (int i = 0; i < n; ++i) {
                void* d_row = d_bank[static_cast<size_t>(i % kBank)];
                rt.d2h(d2h_buf.data(), d_row, row_bytes);
                rt.sync();
                const int tok = xe2::zero_wait_gumbel_host(
                    d2h_buf.data(), vocab, temperature, key, xe2::zero_wait_gen_pos_from_input(i));
                if (out) (*out)[static_cast<size_t>(i)] = tok;
            }
        };
        auto run_zw_m1 = [&](int n, std::vector<int>* out, xe2::ZeroWaitSamplerStats* st) {
            for (int i = 0; i < n; ++i) {
                void* d_row = d_bank[static_cast<size_t>(i % kBank)];
                auto read_row = [&](std::vector<float>& dst) {
                    rt.d2h(dst.data(), d_row, row_bytes);
                    rt.sync();
                };
                const int tok = xe2::zero_wait_sample_unfiltered_row(
                    &dev, d_row, vocab, vocab, temperature, key,
                    xe2::zero_wait_gen_pos_from_input(i), [&] { rt.sync(); }, read_row, d2h_buf, st);
                if (out) (*out)[static_cast<size_t>(i)] = tok;
            }
        };

        run_legacy_m1(warmup, nullptr);
        run_zw_m1(warmup, nullptr, nullptr);

        std::vector<double> ms_cpu_rounds, ms_gpu_rounds;
        int ndiff_m1 = 0;
        for (int r = 0; r < rounds; ++r) {
            if ((r & 1) == 0) {
                auto t0 = std::chrono::steady_clock::now();
                run_legacy_m1(iters, &cpu_toks);
                ms_cpu_rounds.push_back(ms_since(t0));
                auto t1 = std::chrono::steady_clock::now();
                run_zw_m1(iters, &gpu_toks, &stats);
                ms_gpu_rounds.push_back(ms_since(t1));
            } else {
                auto t1 = std::chrono::steady_clock::now();
                run_zw_m1(iters, &gpu_toks, &stats);
                ms_gpu_rounds.push_back(ms_since(t1));
                auto t0 = std::chrono::steady_clock::now();
                run_legacy_m1(iters, &cpu_toks);
                ms_cpu_rounds.push_back(ms_since(t0));
            }
            for (int i = 0; i < iters; ++i) {
                if (cpu_toks[static_cast<size_t>(i)] != gpu_toks[static_cast<size_t>(i)]) ++ndiff_m1;
            }
        }
        const double med_cpu = median_of(ms_cpu_rounds);
        const double med_gpu = median_of(ms_gpu_rounds);
        std::printf("[M2 serial M=1 AB/BA] V=%d rounds=%d | legacy_d2h_med=%.3f ms (%.1f us/tok, %zu B/tok) | "
                    "gpu_64b_med=%.3f ms (%.1f us/tok, %llu B/tok, fb=%llu) | speedup=%.2fx | ndiff=%d\n",
                    vocab, rounds,
                    med_cpu, med_cpu * 1e3 / iters, row_bytes,
                    med_gpu, med_gpu * 1e3 / iters,
                    (unsigned long long)(stats.d2h_bytes / std::max<uint64_t>(1u, stats.device_rows)),
                    (unsigned long long)stats.host_fallbacks,
                    med_cpu / std::max(med_gpu, 1e-9), ndiff_m1);
        if (ndiff_m1 != 0 || stats.host_fallbacks != 0) {
            std::fprintf(stderr, "[M2 M=1] FAIL: ndiff=%d host_fallbacks=%llu\n",
                         ndiff_m1, (unsigned long long)stats.host_fallbacks);
            return 4;
        }
    }

    // --- M2b: Multi-row speculative verify (M = verify_rows) AB/BA ---
    {
        const int k_draft = verify_rows - 1;
        std::vector<int> cpu_rows(static_cast<size_t>(iters) * static_cast<size_t>(verify_rows));
        std::vector<int> gpu_rows(static_cast<size_t>(iters) * static_cast<size_t>(verify_rows));
        xe2::ZeroWaitSamplerStats stats{};

        auto run_legacy_ver = [&](int n, std::vector<int>* out) {
            for (int i = 0; i < n; ++i) {
                void* d_batch = d_bank[static_cast<size_t>(i % kBank)];
                rt.d2h(d2h_buf.data(), d_batch, batch_bytes);
                rt.sync();
                const uint64_t base_pos = xe2::zero_wait_gen_pos_from_input(i * verify_rows);
                for (int row = 0; row < verify_rows; ++row) {
                    const int tok = xe2::zero_wait_gumbel_host(
                        d2h_buf.data() + static_cast<size_t>(row) * static_cast<size_t>(vocab),
                        vocab, temperature, key, base_pos + static_cast<uint64_t>(row));
                    if (out) (*out)[static_cast<size_t>(i) * static_cast<size_t>(verify_rows) + static_cast<size_t>(row)] = tok;
                }
            }
        };
        auto run_zw_ver = [&](int n, std::vector<int>* out, xe2::ZeroWaitSamplerStats* st) {
            std::vector<int> tmp_toks(static_cast<size_t>(verify_rows));
            for (int i = 0; i < n; ++i) {
                void* d_batch = d_bank[static_cast<size_t>(i % kBank)];
                auto read_rows = [&](std::vector<float>& dst, int rcnt) {
                    rt.d2h(dst.data(), d_batch, static_cast<size_t>(rcnt) * row_bytes);
                    rt.sync();
                };
                int* dst_ptr = out
                    ? (out->data() + static_cast<size_t>(i) * static_cast<size_t>(verify_rows))
                    : tmp_toks.data();
                xe2::zero_wait_sample_unfiltered_rows(
                    &dev, d_batch, verify_rows, vocab, vocab, temperature, key,
                    xe2::zero_wait_gen_pos_from_input(i * verify_rows),
                    [&] { rt.sync(); }, read_rows, d2h_buf, dst_ptr, st);
            }
        };

        run_legacy_ver(warmup, nullptr);
        run_zw_ver(warmup, nullptr, nullptr);

        std::vector<double> ms_cpu_rounds, ms_gpu_rounds;
        int ndiff_ver = 0;
        std::vector<int> fake_drafts(static_cast<size_t>(k_draft));
        for (int r = 0; r < rounds; ++r) {
            if ((r & 1) == 0) {
                auto t0 = std::chrono::steady_clock::now();
                run_legacy_ver(iters, &cpu_rows);
                ms_cpu_rounds.push_back(ms_since(t0));
                auto t1 = std::chrono::steady_clock::now();
                run_zw_ver(iters, &gpu_rows, &stats);
                ms_gpu_rounds.push_back(ms_since(t1));
            } else {
                auto t1 = std::chrono::steady_clock::now();
                run_zw_ver(iters, &gpu_rows, &stats);
                ms_gpu_rounds.push_back(ms_since(t1));
                auto t0 = std::chrono::steady_clock::now();
                run_legacy_ver(iters, &cpu_rows);
                ms_cpu_rounds.push_back(ms_since(t0));
            }
            for (int i = 0; i < iters; ++i) {
                const int* c = cpu_rows.data() + static_cast<size_t>(i) * static_cast<size_t>(verify_rows);
                const int* g = gpu_rows.data() + static_cast<size_t>(i) * static_cast<size_t>(verify_rows);
                for (int row = 0; row < verify_rows; ++row) {
                    if (c[row] != g[row]) ++ndiff_ver;
                }
                // Also verify speculative Coupled Gumbel accept/bonus verdict parity.
                for (int d = 0; d < k_draft; ++d) fake_drafts[static_cast<size_t>(d)] = (d < (i % verify_rows)) ? c[d] : ((c[d] + 1) % vocab);
                const auto vc = xe2::core::xe_verify_coupled_gumbel_rows(c, fake_drafts.data(), k_draft);
                const auto vg = xe2::core::xe_verify_coupled_gumbel_rows(g, fake_drafts.data(), k_draft);
                if (vc.accepted != vg.accepted || vc.bonus != vg.bonus) ++ndiff_ver;
            }
        }
        const double med_cpu = median_of(ms_cpu_rounds);
        const double med_gpu = median_of(ms_gpu_rounds);
        std::printf("[M2 verify M=%d AB/BA] V=%d rounds=%d | legacy_d2h_med=%.3f ms (%.1f us/batch, %zu B/batch) | "
                    "gpu_64b_med=%.3f ms (%.1f us/batch, %llu B/batch, fb=%llu) | speedup=%.2fx | ndiff=%d\n",
                    verify_rows, vocab, rounds,
                    med_cpu, med_cpu * 1e3 / iters, batch_bytes,
                    med_gpu, med_gpu * 1e3 / iters,
                    (unsigned long long)(stats.d2h_bytes / std::max<uint64_t>(1u, stats.device_rows / uint64_t(verify_rows))),
                    (unsigned long long)stats.host_fallbacks,
                    med_cpu / std::max(med_gpu, 1e-9), ndiff_ver);
        if (ndiff_ver != 0 || stats.host_fallbacks != 0) {
            std::fprintf(stderr, "[M2 M=%d] FAIL: ndiff=%d host_fallbacks=%llu\n",
                         verify_rows, ndiff_ver, (unsigned long long)stats.host_fallbacks);
            return 5;
        }
    }

    for (void* p : d_bank) rt.free_device(p, batch_bytes);
    return 0;
}
