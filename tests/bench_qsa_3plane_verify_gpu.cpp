// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Receipt-grade Level Zero verifier & microbenchmark for Moonshot M4:
//   - XQ-I8 3-plane fixed-point s8 x s8 XMX shared-KV attention (qwen4_qsa_xq_i8_{q_digits,max,attn,finalize})
//   - Legacy per-row INT8 sparse attention (qwen4_qsa_sparse_attn_stage1_i8_fast[_g12] + attn_gqa_bf16_stage2)
//   - Shared-KV split-K verify smoke & OOB checks for INT4, Manifold (m2/s4d2/m3/m4/m5), k8v4, and BF16 (gqa=8,12)
//
// Verification checks (non-zero exit on any failure):
//   1. Direct GPU kernel vs CPU xe2::core::xq_attend_row oracle across all M=16 rows & all Hq heads,
//      with K/V code -128 included, unsorted positions, and gqa in {8, 12}.
//   2. Raw BF16 bit-invariance (ndiff == 0) of XQ-I8 across M in {1, 2, 3, 4, 5, 7, 8, 13, 16}.
//   3. Dual-sentinel OOB guards (0xdead / 0xbabe) around every output buffer + separate typed d_mid_o buffers
//      (int64 for XQ-I8 vs float for baseline / INT4 / Manifold / k8v4 / BF16).
//   4. zeKernelCreate + single-step launch smoke & OOB sanity checks for INT4, Manifold (m2/s4d2/m3/m4/m5),
//      k8v4, and BF16-g12 shared-KV verify kernels.
//   5. Warmup + interleaved AB/BA timing with hardware GPU kernel timestamps (zeEventQueryKernelTimestamp)
//      alongside host wall time.
//
// Usage:
//   ./bench_qsa_3plane_verify_gpu [--kernels DIR] [--device IDX] [--iters N] [--warmup N] [--no-bf16]

#include "l0_runtime.hpp"
#include "xe_core/xq_int8_attn.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using xe2::L0Runtime;

namespace {

using xe2::core::XqKv;
using xe2::core::XqQPlanes;
using xe2::core::XqRowCfg;
using xe2::core::xq_attend_row;
using xe2::core::xq_bf16_to_f32;
using xe2::core::xq_f32_to_bf16;
using xe2::core::xq_q_digits;

constexpr int kHeadDim = 256;
constexpr int kHkv = 2;
constexpr int kSelGroups = 512;
constexpr int kMaxM = 16;
constexpr int kSplits = 16;
constexpr size_t kGuardElems = 256;  // 512 B = 8x 64-B cachelines, keeps payload 64-B aligned
constexpr uint16_t kSentinelLo = 0xdeadU;
constexpr uint16_t kSentinelHi = 0xbabeU;
constexpr uint16_t kPayloadPoison = 0x5a5aU;

struct BenchOpts {
    std::string kernel_dir = "build/k";
    int device_idx = 0;
    int warmup = 5;
    int iters = 40;
    bool run_bf16 = true;
};

BenchOpts parse_args(int argc, char** argv) {
    BenchOpts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_str = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--kernels") o.kernel_dir = next_str();
        else if (a == "--device") o.device_idx = std::atoi(next_str().c_str());
        else if (a == "--iters") o.iters = std::max(1, std::atoi(next_str().c_str()));
        else if (a == "--warmup") o.warmup = std::max(0, std::atoi(next_str().c_str()));
        else if (a == "--no-bf16") o.run_bf16 = false;
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--kernels DIR] [--device IDX] [--iters N] [--warmup N] [--no-bf16]\n", argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            std::exit(2);
        }
    }
    return o;
}

struct DeviceBuf {
    L0Runtime* l0 = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;

    DeviceBuf() = default;
    DeviceBuf(L0Runtime& rt, size_t nbytes) : l0(&rt), ptr(rt.alloc_device(nbytes)), bytes(nbytes) {}
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : l0(o.l0), ptr(o.ptr), bytes(o.bytes) {
        o.l0 = nullptr;
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            l0 = o.l0;
            ptr = o.ptr;
            bytes = o.bytes;
            o.l0 = nullptr;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (l0 && ptr) l0->free_device(ptr, bytes);
        l0 = nullptr;
        ptr = nullptr;
        bytes = 0;
    }
    ~DeviceBuf() { reset(); }
};

// Dual-sentinel OOB-guarded BF16 output buffer: [kGuardElems (0xdead)] [payload (max_elems)] [kGuardElems (0xbabe)].
// For launches with active_elems < max_elems, everything from active_elems onward is also filled with 0xbabe so
// any over-write past M rows is caught alongside leading/trailing out-of-bounds stores.
struct GuardedBf16Buf {
    size_t max_elems = 0;
    DeviceBuf dev;

    GuardedBf16Buf() = default;
    GuardedBf16Buf(L0Runtime& rt, size_t elems)
        : max_elems(elems), dev(rt, (elems + 2 * kGuardElems) * sizeof(uint16_t)) {}

    void* payload() const noexcept { return static_cast<uint16_t*>(dev.ptr) + kGuardElems; }

    void arm(L0Runtime& rt, size_t active_elems) const {
        std::vector<uint16_t> host(max_elems + 2 * kGuardElems, kSentinelHi);
        std::fill(host.begin(), host.begin() + (ptrdiff_t)kGuardElems, kSentinelLo);
        const size_t n = std::min(active_elems, max_elems);
        std::fill(host.begin() + (ptrdiff_t)kGuardElems,
                  host.begin() + (ptrdiff_t)(kGuardElems + n), kPayloadPoison);
        rt.h2d(dev.ptr, host.data(), dev.bytes);
        rt.sync();
    }

    // Reads back full guarded buffer, checks prefix (0xdead) and suffix (>= active_elems, 0xbabe),
    // copies active payload into `out`, and returns true iff zero OOB corruptions occurred.
    bool verify_and_read(L0Runtime& rt, size_t active_elems, std::vector<uint16_t>& out, const char* tag) const {
        const size_t total = max_elems + 2 * kGuardElems;
        std::vector<uint16_t> host(total);
        rt.d2h(host.data(), dev.ptr, dev.bytes);
        rt.sync();
        size_t bad_lo = 0, bad_hi = 0;
        for (size_t i = 0; i < kGuardElems; ++i) {
            if (host[i] != kSentinelLo) ++bad_lo;
        }
        const size_t n = std::min(active_elems, max_elems);
        for (size_t i = kGuardElems + n; i < total; ++i) {
            if (host[i] != kSentinelHi) ++bad_hi;
        }
        out.assign(host.begin() + (ptrdiff_t)kGuardElems, host.begin() + (ptrdiff_t)(kGuardElems + n));
        if (bad_lo != 0 || bad_hi != 0) {
            std::fprintf(stderr, "FAIL [%s]: dual-sentinel OOB corruption (bad_0xdead=%zu bad_0xbabe=%zu)\n",
                         tag, bad_lo, bad_hi);
            return false;
        }
        return true;
    }
};

struct TimingSample {
    double gpu_active_us = 0.0;
    double gpu_span_us = 0.0;
    double host_us = 0.0;
};

struct TimingSummary {
    double gpu_med = 0.0, gpu_min = 0.0, gpu_max = 0.0;
    double host_med = 0.0, host_min = 0.0, host_max = 0.0;
};

TimingSummary summarize(const std::vector<TimingSample>& v) {
    std::vector<double> g(v.size()), h(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        g[i] = v[i].gpu_active_us;
        h[i] = v[i].host_us;
    }
    std::sort(g.begin(), g.end());
    std::sort(h.begin(), h.end());
    return TimingSummary{g[g.size() / 2], g.front(), g.back(), h[h.size() / 2], h.front(), h.back()};
}

template <class Fn>
TimingSample measure_once_gpu_ts(L0Runtime& l0, Fn&& fn) {
    l0.ts_begin();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    l0.sync();
    const auto t1 = std::chrono::steady_clock::now();
    l0.ts_recording_ = false;

    double gpu_active_us = 0.0;
    uint64_t min_start = UINT64_MAX, max_end = 0;
    for (size_t i = 0; i < l0.ts_cursor_; ++i) {
        ze_kernel_timestamp_result_t tr{};
        if (zeEventQueryKernelTimestamp(l0.ts_events_[i], &tr) == ZE_RESULT_SUCCESS) {
            const uint64_t dt = (tr.global.kernelEnd - tr.global.kernelStart) & l0.ts_mask_;
            gpu_active_us += static_cast<double>(dt) * l0.ts_ns_per_tick_ * 1e-3;
            if (tr.global.kernelStart < min_start) min_start = tr.global.kernelStart;
            if (tr.global.kernelEnd > max_end) max_end = tr.global.kernelEnd;
        }
    }
    const double gpu_span_us =
        (max_end > min_start) ? static_cast<double>((max_end - min_start) & l0.ts_mask_) * l0.ts_ns_per_tick_ * 1e-3
                              : gpu_active_us;
    const double host_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return TimingSample{gpu_active_us, gpu_span_us, host_us};
}

// Interleaved AB / BA timing with warmup and hardware GPU kernel timestamps alongside host wall time.
template <class FnA, class FnB>
std::pair<TimingSummary, TimingSummary> bench_interleaved_ab_ba(L0Runtime& l0, int warmup, int iters,
                                                                FnA&& fn_a, FnB&& fn_b) {
    for (int i = 0; i < warmup; ++i) {
        fn_a();
        fn_b();
    }
    l0.sync();
    std::vector<TimingSample> sa((size_t)iters), sb((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        if ((i & 1) == 0) {
            sa[(size_t)i] = measure_once_gpu_ts(l0, fn_a);
            sb[(size_t)i] = measure_once_gpu_ts(l0, fn_b);
        } else {
            sb[(size_t)i] = measure_once_gpu_ts(l0, fn_b);
            sa[(size_t)i] = measure_once_gpu_ts(l0, fn_a);
        }
    }
    return {summarize(sa), summarize(sb)};
}

template <class Fn>
TimingSummary bench_single_gpu_ts(L0Runtime& l0, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    l0.sync();
    std::vector<TimingSample> s((size_t)iters);
    for (int i = 0; i < iters; ++i) s[(size_t)i] = measure_once_gpu_ts(l0, fn);
    return summarize(s);
}

struct Kernels {
    ze_kernel_handle_t tile8_union = nullptr;
    ze_kernel_handle_t xq_q_digits = nullptr;
    ze_kernel_handle_t xq_max = nullptr;
    ze_kernel_handle_t xq_attn = nullptr;
    ze_kernel_handle_t xq_finalize = nullptr;
    ze_kernel_handle_t i8_fast = nullptr;
    ze_kernel_handle_t i8_fast_g12 = nullptr;
    ze_kernel_handle_t bf16_verify = nullptr;
    ze_kernel_handle_t dec_s2 = nullptr;
    // Shared-KV verify kernels for INT4, Manifold (m2/s4d2/m3/m4/m5), and k8v4 + MF stage 2.
    ze_kernel_handle_t i4_verify = nullptr;
    ze_kernel_handle_t mf_m2_verify = nullptr;
    ze_kernel_handle_t mf_s4d2_verify = nullptr;
    ze_kernel_handle_t mf_m3_verify = nullptr;
    ze_kernel_handle_t mf_m4_verify = nullptr;
    ze_kernel_handle_t mf_m5_verify = nullptr;
    ze_kernel_handle_t k8v4_verify = nullptr;
    ze_kernel_handle_t dec_s2_mf = nullptr;
};

// Direct GPU vs CPU xq_attend_row oracle check across all rows [0..m-1] and all Hq heads.
bool check_gpu_vs_cpu_oracle(const std::vector<uint16_t>& gpu_out,
                             const std::vector<uint16_t>& h_q,
                             const std::vector<int8_t>& h_k,
                             const std::vector<int8_t>& h_v,
                             const std::vector<float>& h_ks,
                             const std::vector<float>& h_vs,
                             const std::vector<int>& h_sel,
                             const std::vector<int>& h_pos,
                             int m, int Hq, int Hkv, float scale,
                             double& out_max_rel_l2, double& out_max_rel_inf) {
    const int D = kHeadDim;
    const int gqa = Hq / Hkv;
    auto exp2f_det = [](float x) { return std::exp2(x); };
    auto log2f_det = [](float x) { return std::log2(x); };

    out_max_rel_l2 = 0.0;
    out_max_rel_inf = 0.0;
    size_t non_finite = 0;

    for (int r = 0; r < m; ++r) {
        const int pos = h_pos[(size_t)r];
        const int comp_g = (pos + 1) >> 2;
        std::set<int> uniq_g;
        for (int j = 0; j < kSelGroups; ++j) {
            const int g = h_sel[(size_t)r * kSelGroups + (size_t)j];
            if (g >= 0 && g < comp_g) uniq_g.insert(g);
        }
        std::vector<int> attended;
        attended.reserve(uniq_g.size() * 4 + 4);
        for (int g : uniq_g) {
            for (int off = 0; off < 4; ++off) attended.push_back(4 * g + off);
        }
        const int tail_start = comp_g * 4;
        for (int tl = tail_start; tl <= pos; ++tl) attended.push_back(tl);

        const size_t L = attended.size();
        std::vector<int> sub_stream(L);
        std::iota(sub_stream.begin(), sub_stream.end(), 0);
        std::vector<uint8_t> sub_mine(L, 1);

        for (int hk = 0; hk < Hkv; ++hk) {
            XqKv sub_kv;
            sub_kv.D = D;
            sub_kv.k.resize(L * (size_t)D);
            sub_kv.v.resize(L * (size_t)D);
            sub_kv.ks.resize(L);
            sub_kv.vs.resize(L);
            for (size_t idx = 0; idx < L; ++idx) {
                const int tok = attended[idx];
                const size_t src = ((size_t)tok * (size_t)Hkv + (size_t)hk) * (size_t)D;
                std::memcpy(&sub_kv.k[idx * (size_t)D], &h_k[src], (size_t)D);
                std::memcpy(&sub_kv.v[idx * (size_t)D], &h_v[src], (size_t)D);
                sub_kv.ks[idx] = h_ks[(size_t)tok * (size_t)Hkv + (size_t)hk];
                sub_kv.vs[idx] = h_vs[(size_t)tok * (size_t)Hkv + (size_t)hk];
            }

            for (int gh = 0; gh < gqa; ++gh) {
                const int hq = hk * gqa + gh;
                const size_t qoff = ((size_t)r * (size_t)Hq + (size_t)hq) * (size_t)D;
                const XqQPlanes qp = xq_q_digits(&h_q[qoff], D, 3);
                std::vector<float> cpu_f32;
                const auto cpu_bf16 = xq_attend_row(qp, sub_kv, sub_stream, sub_mine,
                                                    XqRowCfg{kSplits, 3, scale}, exp2f_det, log2f_det, &cpu_f32);
                double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_abs = 0.0, max_ref = 0.0;
                for (int d = 0; d < D; ++d) {
                    const float gf = xq_bf16_to_f32(gpu_out[qoff + (size_t)d]);
                    const float cf = xq_bf16_to_f32(cpu_bf16[(size_t)d]);
                    if (!std::isfinite(gf)) ++non_finite;
                    const double diff = std::fabs((double)gf - (double)cf);
                    sum_sq_err += diff * diff;
                    sum_sq_ref += (double)cf * (double)cf;
                    max_abs = std::max(max_abs, diff);
                    max_ref = std::max(max_ref, std::fabs((double)cf));
                }
                const double rel_l2 = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : std::sqrt(sum_sq_err);
                const double rel_inf = (max_ref > 0.0) ? (max_abs / max_ref) : max_abs;
                out_max_rel_l2 = std::max(out_max_rel_l2, rel_l2);
                out_max_rel_inf = std::max(out_max_rel_inf, rel_inf);
            }
        }
    }

    // Tight tolerance: native_exp2/native_log2 vs std::exp2/std::log2 differs by <= 1 BF16 ULP (~0.78%).
    // Any DPAS/VNNI/SLM layout bug yields rel_l2 >> 0.1 and trips immediately.
    if (non_finite != 0 || out_max_rel_l2 > 5e-3 || out_max_rel_inf > 2e-2) {
        std::fprintf(stderr,
                     "FAIL: GPU XQ-I8 vs CPU xq_attend_row oracle mismatch "
                     "(non_finite=%zu max_rel_l2=%.4e max_rel_inf=%.4e)\n",
                     non_finite, out_max_rel_l2, out_max_rel_inf);
        return false;
    }
    return true;
}

// Single-step zeKernelCreate + launch smoke & dual-sentinel OOB sanity checks for INT4, Manifold
// (m2/s4d2/m3/m4/m5), k8v4, and BF16-g12 shared-KV verify kernels.
int run_format_smoke_checks(L0Runtime& l0, const Kernels& k) {
    const int ctx = 8192;
    const int M = 4;
    const int D = kHeadDim;
    const int Hkv = kHkv;
    const float scale = 1.0f / std::sqrt((float)D);
    const size_t ntok = (size_t)ctx + (size_t)M + 16;
    const int ngroups = ctx / 4;

    // Unsorted positions for M=4 rows.
    const std::array<int, 4> pos_arr = {ctx + 3, ctx + 0, ctx + 2, ctx + 1};
    std::vector<int> h_pos(pos_arr.begin(), pos_arr.end());
    std::vector<int> h_sel((size_t)M * (size_t)kSelGroups);
    for (int r = 0; r < M; ++r) {
        for (int j = 0; j < kSelGroups; ++j) {
            h_sel[(size_t)r * kSelGroups + (size_t)j] = ((j * 3 + r) % ngroups);
        }
        std::sort(h_sel.begin() + (ptrdiff_t)((size_t)r * kSelGroups),
                  h_sel.begin() + (ptrdiff_t)((size_t)(r + 1) * kSelGroups));
    }

    DeviceBuf d_sel(l0, h_sel.size() * sizeof(int));
    DeviceBuf d_pos(l0, h_pos.size() * sizeof(int));
    DeviceBuf d_ug(l0, 4096u * sizeof(int));
    DeviceBuf d_um(l0, 4096u * sizeof(uint8_t));
    DeviceBuf d_uc(l0, sizeof(int));
    l0.h2d(d_sel.ptr, h_sel.data(), d_sel.bytes);
    l0.h2d(d_pos.ptr, h_pos.data(), d_pos.bytes);

    // Shared KV payload buffers (max sizes cover all formats: K up to 256 B/tok BF16=512 B, V up to 512 B).
    std::vector<uint8_t> h_kv_bytes(ntok * (size_t)Hkv * 512u, 0x3cu);
    // For INT8 K in k8v4, also include -128 (0x80) bytes explicitly.
    for (size_t i = 0; i < h_kv_bytes.size(); i += 17) h_kv_bytes[i] = 0x80u;
    std::vector<uint16_t> h_fp16_scales(ntok * (size_t)Hkv * 8u, 0x2c00u);  // 0.0625 in FP16
    std::vector<float> h_f32_scales(ntok * (size_t)Hkv, 0.02f);
    std::vector<uint16_t> h_sinks(4u * (size_t)Hkv * (size_t)D, xq_f32_to_bf16(0.125f));

    DeviceBuf d_k_raw(l0, h_kv_bytes.size());
    DeviceBuf d_v_raw(l0, h_kv_bytes.size());
    DeviceBuf d_ks_f16(l0, h_fp16_scales.size() * sizeof(uint16_t));
    DeviceBuf d_vs_f16(l0, h_fp16_scales.size() * sizeof(uint16_t));
    DeviceBuf d_ks_f32(l0, h_f32_scales.size() * sizeof(float));
    DeviceBuf d_vs_f32(l0, h_f32_scales.size() * sizeof(float));
    DeviceBuf d_k_sink(l0, h_sinks.size() * sizeof(uint16_t));
    DeviceBuf d_v_sink(l0, h_sinks.size() * sizeof(uint16_t));
    l0.h2d(d_k_raw.ptr, h_kv_bytes.data(), d_k_raw.bytes);
    l0.h2d(d_v_raw.ptr, h_kv_bytes.data(), d_v_raw.bytes);
    l0.h2d(d_ks_f16.ptr, h_fp16_scales.data(), d_ks_f16.bytes);
    l0.h2d(d_vs_f16.ptr, h_fp16_scales.data(), d_vs_f16.bytes);
    l0.h2d(d_ks_f32.ptr, h_f32_scales.data(), d_ks_f32.bytes);
    l0.h2d(d_vs_f32.ptr, h_f32_scales.data(), d_vs_f32.bytes);
    l0.h2d(d_k_sink.ptr, h_sinks.data(), d_k_sink.bytes);
    l0.h2d(d_v_sink.ptr, h_sinks.data(), d_v_sink.bytes);
    l0.sync();

    int rc = 0;
    for (int gqa : {8, 12}) {
        const int Hq = Hkv * gqa;
        const size_t out_elems = (size_t)M * (size_t)Hq * (size_t)D;
        std::vector<uint16_t> h_q(out_elems, xq_f32_to_bf16(0.25f));
        DeviceBuf d_q(l0, out_elems * sizeof(uint16_t));
        l0.h2d(d_q.ptr, h_q.data(), d_q.bytes);
        DeviceBuf d_mid_o_f32(l0, (size_t)M * (size_t)Hq * (size_t)kSplits * (size_t)D * sizeof(float));
        DeviceBuf d_mid_ml(l0, (size_t)M * (size_t)Hq * (size_t)kSplits * 2u * sizeof(float));
        GuardedBf16Buf g_out(l0, out_elems);
        l0.sync();

        auto verify_smoke = [&](const char* name, auto&& launch_fn) {
            g_out.arm(l0, out_elems);
            l0.launch(k.tile8_union, 1u, 1u, 1u, 256u, 1u, 1u,
                      d_sel.ptr, d_pos.ptr, d_ug.ptr, d_um.ptr, d_uc.ptr, M);
            launch_fn(g_out.payload());
            l0.sync();
            std::vector<uint16_t> got;
            if (!g_out.verify_and_read(l0, out_elems, got, name)) {
                rc = 1;
                return;
            }
            size_t non_fin = 0, untouched = 0;
            for (uint16_t b : got) {
                if (!std::isfinite(xq_bf16_to_f32(b))) ++non_fin;
                if (b == kPayloadPoison) ++untouched;
            }
            if (non_fin != 0 || untouched == out_elems) {
                std::fprintf(stderr, "FAIL [%s gqa=%d]: smoke output invalid (non_finite=%zu untouched=%zu/%zu)\n",
                             name, gqa, non_fin, untouched, out_elems);
                rc = 1;
                return;
            }
            std::printf("  [smoke] %-38s gqa=%2d M=%d OOB=OK finite=OK\n", name, gqa, M);
        };

        verify_smoke("qwen4_qsa_sparse_verify_xmx_s1 (bf16)", [&](void* out_p) {
            for (int hb = 0; hb < gqa; hb += 8) {
                l0.launch(k.bf16_verify, 1u, (uint32_t)Hkv, (uint32_t)kSplits, 256u, 1u, 1u,
                          d_q.ptr, d_k_raw.ptr, d_v_raw.ptr,
                          d_ug.ptr, d_um.ptr, d_uc.ptr, d_pos.ptr,
                          d_mid_o_f32.ptr, d_mid_ml.ptr, M, Hq, Hkv, kSplits, scale, hb);
            }
            l0.launch(k.dec_s2, (uint32_t)Hq, (uint32_t)M, 1u, 256u, 1u, 1u,
                      d_mid_o_f32.ptr, d_mid_ml.ptr, out_p, Hq, D, kSplits);
        });

        verify_smoke("qwen4_qsa_sparse_verify_xmx_s1_i4", [&](void* out_p) {
            for (int hb = 0; hb < gqa; hb += 8) {
                l0.launch(k.i4_verify, 1u, (uint32_t)Hkv, (uint32_t)kSplits, 256u, 1u, 1u,
                          d_q.ptr, d_k_raw.ptr, d_v_raw.ptr, d_ks_f16.ptr, d_vs_f16.ptr,
                          d_ug.ptr, d_um.ptr, d_uc.ptr, d_pos.ptr,
                          d_mid_o_f32.ptr, d_mid_ml.ptr, M, Hq, Hkv, kSplits, scale, hb);
            }
            l0.launch(k.dec_s2, (uint32_t)Hq, (uint32_t)M, 1u, 256u, 1u, 1u,
                      d_mid_o_f32.ptr, d_mid_ml.ptr, out_p, Hq, D, kSplits);
        });

        const std::pair<const char*, ze_kernel_handle_t> mf_list[] = {
            {"qwen4_qsa_sparse_verify_xmx_s1_m2", k.mf_m2_verify},
            {"qwen4_qsa_sparse_verify_xmx_s1_ms4d2", k.mf_s4d2_verify},
            {"qwen4_qsa_sparse_verify_xmx_s1_m3", k.mf_m3_verify},
            {"qwen4_qsa_sparse_verify_xmx_s1_m4", k.mf_m4_verify},
            {"qwen4_qsa_sparse_verify_xmx_s1_m5", k.mf_m5_verify},
        };
        for (const auto& [mf_name, mf_k] : mf_list) {
            verify_smoke(mf_name, [&](void* out_p) {
                for (int hb = 0; hb < gqa; hb += 8) {
                    l0.launch(mf_k, 1u, (uint32_t)Hkv, (uint32_t)kSplits, 256u, 1u, 1u,
                              d_q.ptr, d_k_raw.ptr, d_v_raw.ptr, d_ks_f32.ptr, d_vs_f32.ptr,
                              d_k_sink.ptr, d_v_sink.ptr,
                              d_ug.ptr, d_um.ptr, d_uc.ptr, d_pos.ptr,
                              d_mid_o_f32.ptr, d_mid_ml.ptr, M, Hq, Hkv, kSplits, scale, hb);
                }
                l0.launch(k.dec_s2_mf, (uint32_t)Hq, (uint32_t)M, 1u, 256u, 1u, 1u,
                          d_mid_o_f32.ptr, d_mid_ml.ptr, out_p, Hq, D, kSplits);
            });
        }

        verify_smoke("qwen4_qsa_sparse_verify_xmx_s1_ki8_vmf4", [&](void* out_p) {
            for (int hb = 0; hb < gqa; hb += 8) {
                l0.launch(k.k8v4_verify, 1u, (uint32_t)Hkv, (uint32_t)kSplits, 256u, 1u, 1u,
                          d_q.ptr, d_k_raw.ptr, d_v_raw.ptr, d_ks_f32.ptr, d_vs_f32.ptr,
                          d_v_sink.ptr,
                          d_ug.ptr, d_um.ptr, d_uc.ptr, d_pos.ptr,
                          d_mid_o_f32.ptr, d_mid_ml.ptr, M, Hq, Hkv, kSplits, scale, hb);
            }
            l0.launch(k.dec_s2_mf, (uint32_t)Hq, (uint32_t)M, 1u, 256u, 1u, 1u,
                      d_mid_o_f32.ptr, d_mid_ml.ptr, out_p, Hq, D, kSplits);
        });
    }
    return rc;
}

int run_case(L0Runtime& l0, const Kernels& k, const BenchOpts& opts, int gqa, int ctx) {
    const int Hkv = kHkv;
    const int Hq = Hkv * gqa;
    const int D = kHeadDim;
    const float scale = 1.0f / std::sqrt((float)D);
    const size_t ntok = (size_t)ctx + (size_t)kMaxM;

    // Deterministic synthetic INT8 KV (full [-128, 127] range incl. -128) + unsorted positions + ~88% overlap groups.
    std::mt19937 rng((uint32_t)(10007 * gqa + ctx));
    std::vector<int8_t> h_k(ntok * (size_t)Hkv * (size_t)D, 0);
    std::vector<int8_t> h_v(ntok * (size_t)Hkv * (size_t)D, 0);
    std::vector<float> h_ks(ntok * (size_t)Hkv, 0.02f);
    std::vector<float> h_vs(ntok * (size_t)Hkv, 0.02f);

    const int ngroups = ctx / 4;
    std::uniform_int_distribution<int> gdist(0, ngroups - 1);
    std::vector<int> base_g(kSelGroups);
    for (int i = 0; i < kSelGroups; ++i) base_g[(size_t)i] = (i * (ngroups / kSelGroups)) % ngroups;

    // Deliberately unsorted row positions across both 8-row query tiles (0..7 and 8..15).
    static constexpr std::array<int, kMaxM> kUnsortedOffsets = {
        11, 2, 15, 0, 7, 13, 4, 9, 14, 1, 6, 12, 3, 10, 5, 8
    };

    std::vector<int> h_sel((size_t)kMaxM * (size_t)kSelGroups);
    std::vector<int> h_pos(kMaxM);
    std::vector<uint8_t> touched(ntok, 0);
    for (int r = 0; r < kMaxM; ++r) {
        h_pos[(size_t)r] = ctx + kUnsortedOffsets[(size_t)r];
        std::set<int> gset(base_g.begin(), base_g.end());
        for (int j = 0; j < 60; ++j) gset.insert(gdist(rng));
        std::vector<int> g(gset.begin(), gset.end());
        while ((int)g.size() > kSelGroups) g.pop_back();
        for (int cand = 0; (int)g.size() < kSelGroups && cand < ngroups; ++cand) {
            if (!gset.count(cand)) {
                gset.insert(cand);
                g.push_back(cand);
            }
        }
        std::sort(g.begin(), g.end());
        for (int j = 0; j < kSelGroups; ++j) {
            h_sel[(size_t)r * kSelGroups + (size_t)j] = g[(size_t)j];
            for (int t = 0; t < 4; ++t) touched[(size_t)(4 * g[(size_t)j] + t)] = 1;
        }
        touched[(size_t)h_pos[(size_t)r]] = 1;
    }
    for (int t = (ctx & ~3); t < ctx + kMaxM; ++t) touched[(size_t)t] = 1;

    // Fill touched tokens with full int8 [-128, 127] range and explicit -128 codes in both K and V.
    uint64_t xs = 0x9e3779b97f4a7c15ULL ^ (uint64_t)ctx ^ ((uint64_t)gqa << 32);
    auto next_u64 = [&]() {
        xs ^= xs >> 12;
        xs ^= xs << 25;
        xs ^= xs >> 27;
        return xs * 2685821657736338717ULL;
    };
    size_t count_neg128_k = 0, count_neg128_v = 0;
    for (size_t t = 0; t < ntok; ++t) {
        if (!touched[t]) continue;
        for (int h = 0; h < Hkv; ++h) {
            const size_t base = (t * (size_t)Hkv + (size_t)h) * (size_t)D;
            for (int d = 0; d < D; ++d) {
                const uint64_t v = next_u64();
                int8_t kv_k = (int8_t)((int)(v & 0xFFu) - 128);
                int8_t kv_v = (int8_t)((int)((v >> 16) & 0xFFu) - 128);
                if (((t + (size_t)d) & 63u) == 0u) kv_k = -128;
                if (((t + (size_t)d) & 63u) == 31u) kv_v = -128;
                if (kv_k == -128) ++count_neg128_k;
                if (kv_v == -128) ++count_neg128_v;
                h_k[base + (size_t)d] = kv_k;
                h_v[base + (size_t)d] = kv_v;
            }
            h_ks[t * (size_t)Hkv + (size_t)h] = 0.004f + 0.04f * (float)(next_u64() & 0xffffu) / 65535.f;
            h_vs[t * (size_t)Hkv + (size_t)h] = 0.004f + 0.04f * (float)(next_u64() & 0xffffu) / 65535.f;
        }
    }
    if (count_neg128_k == 0 || count_neg128_v == 0) {
        std::fprintf(stderr, "FAIL: synthetic KV missing -128 codes\n");
        return 1;
    }

    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<uint16_t> h_q((size_t)kMaxM * (size_t)Hq * (size_t)D);
    for (auto& b : h_q) b = xq_f32_to_bf16(nd(rng));

    // Device allocations: separate typed d_mid_o buffers for XQ (int64) vs baseline/BF16 (float).
    DeviceBuf d_q(l0, h_q.size() * sizeof(uint16_t));
    DeviceBuf d_k(l0, h_k.size());
    DeviceBuf d_v(l0, h_v.size());
    DeviceBuf d_ks(l0, h_ks.size() * sizeof(float));
    DeviceBuf d_vs(l0, h_vs.size() * sizeof(float));
    DeviceBuf d_sel(l0, h_sel.size() * sizeof(int));
    DeviceBuf d_pos(l0, h_pos.size() * sizeof(int));
    const size_t max_tiles = (size_t)((kMaxM + 7) / 8);
    DeviceBuf d_ug(l0, max_tiles * 4096u * sizeof(int));
    DeviceBuf d_um(l0, max_tiles * 4096u * sizeof(uint8_t));
    DeviceBuf d_uc(l0, max_tiles * sizeof(int));
    DeviceBuf d_xq_dig(l0, (size_t)kMaxM * (size_t)Hq * 3u * (size_t)D);
    DeviceBuf d_xq_exp(l0, (size_t)kMaxM * (size_t)Hq * sizeof(int));
    DeviceBuf d_xq_stats(l0, (size_t)kMaxM * (size_t)Hq * (size_t)kSplits * 4u * sizeof(float));
    DeviceBuf d_xq_lsum(l0, (size_t)kMaxM * (size_t)Hq * (size_t)kSplits * 2u * sizeof(int64_t));
    DeviceBuf d_mid_o_xq(l0, (size_t)kMaxM * (size_t)Hq * (size_t)kSplits * (size_t)D * sizeof(int64_t));
    DeviceBuf d_mid_o_f32(l0, (size_t)kMaxM * (size_t)Hq * (size_t)kSplits * (size_t)D * sizeof(float));
    DeviceBuf d_mid_ml(l0, (size_t)kMaxM * (size_t)Hq * (size_t)kSplits * 2u * sizeof(float));
    const size_t max_out_elems = (size_t)kMaxM * (size_t)Hq * (size_t)D;
    GuardedBf16Buf g_out_xq(l0, max_out_elems);
    GuardedBf16Buf g_out_i8(l0, max_out_elems);
    GuardedBf16Buf g_out_bf(l0, max_out_elems);

    l0.h2d(d_q.ptr, h_q.data(), d_q.bytes);
    l0.h2d(d_k.ptr, h_k.data(), d_k.bytes);
    l0.h2d(d_v.ptr, h_v.data(), d_v.bytes);
    l0.h2d(d_ks.ptr, h_ks.data(), d_ks.bytes);
    l0.h2d(d_vs.ptr, h_vs.data(), d_vs.bytes);
    l0.h2d(d_sel.ptr, h_sel.data(), d_sel.bytes);
    l0.h2d(d_pos.ptr, h_pos.data(), d_pos.bytes);

    DeviceBuf d_k_bf16, d_v_bf16;
    if (opts.run_bf16) {
        std::vector<uint16_t> h_kbf(h_k.size(), 0), h_vbf(h_v.size(), 0);
        for (size_t t = 0; t < ntok; ++t) {
            if (!touched[t]) continue;
            for (int h = 0; h < Hkv; ++h) {
                const float ks = h_ks[t * (size_t)Hkv + (size_t)h];
                const float vs = h_vs[t * (size_t)Hkv + (size_t)h];
                const size_t base = (t * (size_t)Hkv + (size_t)h) * (size_t)D;
                for (int d = 0; d < D; ++d) {
                    h_kbf[base + (size_t)d] = xq_f32_to_bf16((float)h_k[base + (size_t)d] * ks);
                    h_vbf[base + (size_t)d] = xq_f32_to_bf16((float)h_v[base + (size_t)d] * vs);
                }
            }
        }
        d_k_bf16 = DeviceBuf(l0, h_kbf.size() * sizeof(uint16_t));
        d_v_bf16 = DeviceBuf(l0, h_vbf.size() * sizeof(uint16_t));
        l0.h2d(d_k_bf16.ptr, h_kbf.data(), d_k_bf16.bytes);
        l0.h2d(d_v_bf16.ptr, h_vbf.data(), d_v_bf16.bytes);
    }
    l0.sync();

    auto launch_xq = [&](int m, void* out_ptr) {
        const uint32_t nt = (uint32_t)((m + 7) / 8);
        l0.launch(k.tile8_union, nt, 1u, 1u, 256u, 1u, 1u,
                  d_sel.ptr, d_pos.ptr, d_ug.ptr, d_um.ptr, d_uc.ptr, m);
        l0.launch(k.xq_q_digits, (uint32_t)Hq, (uint32_t)m, 1u, 16u, 1u, 1u,
                  d_q.ptr, d_xq_dig.ptr, d_xq_exp.ptr, Hq);
        for (int hb = 0; hb < gqa; hb += 8) {
            l0.launch(k.xq_max, nt, (uint32_t)Hkv, (uint32_t)kSplits, 512u, 1u, 1u,
                      d_xq_dig.ptr, d_xq_exp.ptr, d_k.ptr, d_ks.ptr, d_vs.ptr,
                      d_ug.ptr, d_um.ptr, d_uc.ptr, d_pos.ptr, d_xq_stats.ptr,
                      m, Hq, Hkv, kSplits, scale, hb);
        }
        for (int hb = 0; hb < gqa; hb += 8) {
            l0.launch(k.xq_attn, nt, (uint32_t)Hkv, (uint32_t)kSplits, 512u, 1u, 1u,
                      d_xq_dig.ptr, d_xq_exp.ptr, d_k.ptr, d_v.ptr, d_ks.ptr, d_vs.ptr,
                      d_ug.ptr, d_um.ptr, d_uc.ptr, d_pos.ptr, d_xq_stats.ptr,
                      d_mid_o_xq.ptr, d_xq_lsum.ptr, m, Hq, Hkv, kSplits, scale, hb);
        }
        l0.launch(k.xq_finalize, (uint32_t)Hq, (uint32_t)m, 1u, 256u, 1u, 1u,
                  d_mid_o_xq.ptr, d_xq_lsum.ptr, d_xq_stats.ptr, out_ptr, Hq, kSplits);
    };

    auto launch_i8_perrow = [&](int m, void* out_ptr) {
        if (gqa == 12) {
            l0.launch(k.i8_fast_g12, (uint32_t)Hkv, (uint32_t)kSplits, (uint32_t)m, 192u, 1u, 1u,
                      d_q.ptr, d_k.ptr, d_v.ptr, d_ks.ptr, d_vs.ptr, d_sel.ptr, d_pos.ptr,
                      d_mid_o_f32.ptr, d_mid_ml.ptr, Hq, Hkv, kSplits, scale);
        } else {
            l0.launch(k.i8_fast, (uint32_t)Hkv, (uint32_t)kSplits, (uint32_t)m, (uint32_t)(gqa * 16), 1u, 1u,
                      d_q.ptr, d_k.ptr, d_v.ptr, d_ks.ptr, d_vs.ptr, d_sel.ptr, d_pos.ptr,
                      d_mid_o_f32.ptr, d_mid_ml.ptr, Hq, Hkv, kSplits, scale);
        }
        l0.launch(k.dec_s2, (uint32_t)Hq, (uint32_t)m, 1u, 256u, 1u, 1u,
                  d_mid_o_f32.ptr, d_mid_ml.ptr, out_ptr, Hq, D, kSplits);
    };

    auto launch_bf16_xmx = [&](int m, void* out_ptr) {
        const uint32_t nt = (uint32_t)((m + 7) / 8);
        l0.launch(k.tile8_union, nt, 1u, 1u, 256u, 1u, 1u,
                  d_sel.ptr, d_pos.ptr, d_ug.ptr, d_um.ptr, d_uc.ptr, m);
        for (int hb = 0; hb < gqa; hb += 8) {
            l0.launch(k.bf16_verify, nt, (uint32_t)Hkv, (uint32_t)kSplits, 256u, 1u, 1u,
                      d_q.ptr, d_k_bf16.ptr, d_v_bf16.ptr,
                      d_ug.ptr, d_um.ptr, d_uc.ptr, d_pos.ptr,
                      d_mid_o_f32.ptr, d_mid_ml.ptr, m, Hq, Hkv, kSplits, scale, hb);
        }
        l0.launch(k.dec_s2, (uint32_t)Hq, (uint32_t)m, 1u, 256u, 1u, 1u,
                  d_mid_o_f32.ptr, d_mid_ml.ptr, out_ptr, Hq, D, kSplits);
    };

    const size_t row_elems = (size_t)Hq * (size_t)D;

    // 1. Run M=16 XQ-I8 with dual-sentinel OOB guards and compare ALL 16 rows against CPU xq_attend_row oracle.
    g_out_xq.arm(l0, max_out_elems);
    launch_xq(kMaxM, g_out_xq.payload());
    l0.sync();
    std::vector<uint16_t> out_m16;
    if (!g_out_xq.verify_and_read(l0, max_out_elems, out_m16, "xq_i8_M16")) return 1;

    double oracle_rel_l2 = 0.0, oracle_rel_inf = 0.0;
    if (!check_gpu_vs_cpu_oracle(out_m16, h_q, h_k, h_v, h_ks, h_vs, h_sel, h_pos,
                                 kMaxM, Hq, Hkv, scale, oracle_rel_l2, oracle_rel_inf)) {
        return 1;
    }

    // 2. Full M-invariance + dual-sentinel OOB check across M in {1, 2, 3, 4, 5, 7, 8, 13, 16}.
    size_t total_ndiff = 0;
    for (int m : {1, 2, 3, 4, 5, 7, 8, 13, 16}) {
        const size_t active = (size_t)m * row_elems;
        g_out_xq.arm(l0, active);
        launch_xq(m, g_out_xq.payload());
        l0.sync();
        std::vector<uint16_t> out_m;
        char tag[64];
        std::snprintf(tag, sizeof(tag), "xq_i8_gqa%d_ctx%d_M%d", gqa, ctx, m);
        if (!g_out_xq.verify_and_read(l0, active, out_m, tag)) return 1;
        size_t ndiff_m = 0;
        for (size_t i = 0; i < active; ++i) {
            if (out_m[i] != out_m16[i]) ++ndiff_m;
        }
        if (ndiff_m != 0) {
            std::fprintf(stderr, "FAIL [%s]: XQ-I8 M-invariance broken vs M=16 (ndiff=%zu / %zu)\n",
                         tag, ndiff_m, active);
            return 1;
        }
        total_ndiff += ndiff_m;
    }

    // 3. Diagnostic check against legacy per-row FP32 INT8 path (also OOB-guarded).
    g_out_i8.arm(l0, row_elems);
    launch_i8_perrow(1, g_out_i8.payload());
    l0.sync();
    std::vector<uint16_t> out_ref;
    if (!g_out_i8.verify_and_read(l0, row_elems, out_ref, "i8_perrow_M1")) return 1;
    double max_abs_vs_i8 = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < row_elems; ++i) {
        const double a = xq_bf16_to_f32(out_m16[i]);
        const double b = xq_bf16_to_f32(out_ref[i]);
        max_abs_vs_i8 = std::max(max_abs_vs_i8, std::fabs(a - b));
        max_ref = std::max(max_ref, std::fabs(b));
    }
    const double rel_vs_i8 = (max_ref > 0.0) ? (max_abs_vs_i8 / max_ref) : max_abs_vs_i8;
    std::printf("\n=== gqa=%d (Hq=%d, Hkv=%d) ctx=%d | -128(K=%zu,V=%zu) | oracle(16 rows): rel_l2=%.3e rel_inf=%.3e | "
                "M-inv{1,2,3,4,5,7,8,13,16}: ndiff=%zu | vs I8-perrow rel=%.3e ===\n",
                gqa, Hq, Hkv, ctx, count_neg128_k, count_neg128_v,
                oracle_rel_l2, oracle_rel_inf, total_ndiff, rel_vs_i8);

    // 4. Warmup + interleaved AB/BA latency sweep with GPU kernel timestamps + host wall time.
    std::printf("%-4s | %12s | %12s | %12s | %12s | %12s | %9s\n",
                "M", "XQ gpu(us)", "I8 gpu(us)", "XQ host(us)", "I8 host(us)", "BF16 gpu(us)", "GPU Spdup");
    for (int m : {1, 4, 8, 16}) {
        const auto [xq_ts, i8_ts] = bench_interleaved_ab_ba(
            l0, opts.warmup, opts.iters,
            [&]() { launch_xq(m, g_out_xq.payload()); },
            [&]() { launch_i8_perrow(m, g_out_i8.payload()); });
        const TimingSummary bf_ts =
            opts.run_bf16
                ? bench_single_gpu_ts(l0, opts.warmup, opts.iters, [&]() { launch_bf16_xmx(m, g_out_bf.payload()); })
                : TimingSummary{};
        std::printf("%-4d | %12.2f | %12.2f | %12.2f | %12.2f | %12.2f | %8.2fx\n",
                    m, xq_ts.gpu_med, i8_ts.gpu_med, xq_ts.host_med, i8_ts.host_med,
                    bf_ts.gpu_med, (xq_ts.gpu_med > 0.0) ? (i8_ts.gpu_med / xq_ts.gpu_med) : 0.0);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const BenchOpts opts = parse_args(argc, argv);
    L0Runtime l0(opts.device_idx);
    l0.ts_init(64);

    ze_module_handle_t mod_q4 = l0.load_module(opts.kernel_dir, "qwen4_ops");
    ze_module_handle_t mod_xe = l0.load_module(opts.kernel_dir, "xe2_ops");
    ze_module_handle_t mod_i4 = l0.load_module(opts.kernel_dir, "qwen4_kv_int4");
    ze_module_handle_t mod_mf = l0.load_module(opts.kernel_dir, "qwen4_kv_manifold");

    Kernels k;
    k.tile8_union    = l0.get_kernel(mod_q4, "qwen4_qsa_tile8_union");
    k.xq_q_digits    = l0.get_kernel(mod_q4, "qwen4_qsa_xq_i8_q_digits");
    k.xq_max         = l0.get_kernel(mod_q4, "qwen4_qsa_xq_i8_max");
    k.xq_attn        = l0.get_kernel(mod_q4, "qwen4_qsa_xq_i8_attn");
    k.xq_finalize    = l0.get_kernel(mod_q4, "qwen4_qsa_xq_i8_finalize");
    k.i8_fast        = l0.get_kernel(mod_q4, "qwen4_qsa_sparse_attn_stage1_i8_fast");
    k.i8_fast_g12    = l0.get_kernel(mod_q4, "qwen4_qsa_sparse_attn_stage1_i8_fast_g12");
    k.bf16_verify    = l0.get_kernel(mod_q4, "qwen4_qsa_sparse_verify_xmx_s1");
    k.dec_s2         = l0.get_kernel(mod_xe, "attn_gqa_bf16_stage2");
    k.i4_verify      = l0.get_kernel(mod_i4, "qwen4_qsa_sparse_verify_xmx_s1_i4");
    k.mf_m2_verify   = l0.get_kernel(mod_mf, "qwen4_qsa_sparse_verify_xmx_s1_m2");
    k.mf_s4d2_verify = l0.get_kernel(mod_mf, "qwen4_qsa_sparse_verify_xmx_s1_ms4d2");
    k.mf_m3_verify   = l0.get_kernel(mod_mf, "qwen4_qsa_sparse_verify_xmx_s1_m3");
    k.mf_m4_verify   = l0.get_kernel(mod_mf, "qwen4_qsa_sparse_verify_xmx_s1_m4");
    k.mf_m5_verify   = l0.get_kernel(mod_mf, "qwen4_qsa_sparse_verify_xmx_s1_m5");
    k.k8v4_verify    = l0.get_kernel(mod_mf, "qwen4_qsa_sparse_verify_xmx_s1_ki8_vmf4");
    k.dec_s2_mf      = l0.get_kernel(mod_mf, "qwen4_attn_gqa_stage2_mf");

    std::printf("=== Format smoke & OOB sanity checks (INT4, Manifold m2/s4d2/m3/m4/m5, k8v4, BF16 gqa=8/12) ===\n");
    int rc = run_format_smoke_checks(l0, k);
    for (int gqa : {8, 12}) {
        for (int ctx : {8192, 65536, 262144}) {
            rc |= run_case(l0, k, opts, gqa, ctx);
        }
    }
    return rc;
}
