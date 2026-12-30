// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Receipt-grade GPU correctness + timing bench for the provably lossless two-stage certified lm_head.
// Compares the full BF16 lm_head pipeline (lm_head_bf16_gemv_softcap + argmax + top-64) against the
// certified INT6-g128 bounds + compaction + sparse BF16 rescore pipeline on the real Qwen4 head
// geometry (default 248320 x 2048):
//   - full-vocab row ndiff == 0 on every surviving/rescored logit vs full BF16 lm_head
//   - every pruned (non-survivor) slot is strictly -INFINITY (stale logits cannot survive)
//   - dual-sentinel OOB guards (0xDEAD prefix / 0xBABE suffix) around survivor ids, count, logits
//   - K=1 and K=64 thresholds plus an explicit >12% overflow full-head fallback case
//   - warmup + interleaved AB/BA timing with GPU kernel timestamps (zeEventQueryKernelTimestamp)
//   - any mismatch or sentinel corruption exits non-zero
//
// Build (CMake, out-of-tree):
//   cmake --build <build-dir> --target bench_certified_lm_head_gpu -j4
// Run (only from Wave 4 with the GPU lock):
//   flock /tmp/xe-gpu1.lock <build-dir>/bench_certified_lm_head_gpu <kernel_dir> [device=1]
//       [V=248320] [H=2048] [iters=20]
#include "l0_runtime.hpp"
#include "xe_core/certified_lm_head.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace xe2;
using namespace xe2::core;

static int g_fail = 0;
#define CHECK(cond, ...)                                                                                \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            ++g_fail;                                                                                   \
            std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond);                             \
            std::printf(__VA_ARGS__);                                                                   \
            std::printf("\n");                                                                          \
        }                                                                                               \
    } while (0)

namespace {

constexpr size_t kGuardBytes = 64; // 16 sentinel words per side

struct GuardedDevice {
    L0Runtime& rt;
    void* raw = nullptr;
    void* ptr = nullptr;
    size_t payload = 0;
    size_t total = 0;

    GuardedDevice(L0Runtime& r, size_t bytes) : rt(r), payload(bytes) {
        total = payload + 2u * kGuardBytes;
        raw = rt.alloc_device(total, 64);
        std::vector<uint32_t> init(total / 4u, 0u);
        const size_t words = total / 4u;
        for (size_t i = 0; i < kGuardBytes / 4u; ++i) {
            init[i] = 0xDEADDEADu;
            init[words - 1u - i] = 0xBABEBABEu;
        }
        rt.h2d(raw, init.data(), total);
        rt.sync();
        ptr = static_cast<uint8_t*>(raw) + kGuardBytes;
    }
    ~GuardedDevice() {
        if (raw) {
            try {
                rt.free_device(raw, total);
            } catch (...) {
            }
        }
    }
    GuardedDevice(const GuardedDevice&) = delete;
    GuardedDevice& operator=(const GuardedDevice&) = delete;

    bool check(const char* name) {
        rt.sync();
        std::vector<uint32_t> host(total / 4u);
        rt.d2h(host.data(), raw, total);
        rt.sync();
        const size_t words = total / 4u;
        bool ok = true;
        for (size_t i = 0; i < kGuardBytes / 4u; ++i) {
            if (host[i] != 0xDEADDEADu || host[words - 1u - i] != 0xBABEBABEu) ok = false;
        }
        CHECK(ok, "dual-sentinel OOB guard corrupted around %s (0xDEAD/0xBABE)", name);
        return ok;
    }
};

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=1] [V=248320] [H=2048] [iters=20]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 1;
    const int V = argc > 3 ? std::atoi(argv[3]) : 248320;
    const int H = argc > 4 ? std::atoi(argv[4]) : 2048;
    const int iters = argc > 5 ? std::atoi(argv[5]) : 20;
    if (V < 64 || V > 262144 || (H % 128) != 0 || H < 128 || iters <= 0) {
        std::fprintf(stderr, "invalid geometry V=%d H=%d iters=%d\n", V, H, iters);
        return 2;
    }
    if ((H / 8) < 16) {
        std::fprintf(stderr, "invalid H=%d for 16-lane dot\n", H);
        return 2;
    }

    L0Runtime rt(dev);
    const std::string opts256 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    const std::string opts128 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
    auto mod_cert = rt.load_module(kdir, "xe_certified_lm_head", opts256);
    auto mod_xe2 = rt.load_module(kdir, "xe2_ops", opts256);
    auto mod_q4 = rt.load_module(kdir, "qwen4_ops_decode128", opts128);
    auto k_bounds = rt.get_kernel(mod_cert, "xe_lmhead_int6_bounds_bf16");
    auto k_compact = rt.get_kernel(mod_cert, "xe_lmhead_compact_survivors_bf16");
    auto k_rescore = rt.get_kernel(mod_cert, "xe_lmhead_rescore_bf16_sparse");
    auto k_full = rt.get_kernel(mod_xe2, "lm_head_bf16_gemv_softcap");
    auto k_argmax2 = rt.get_kernel(mod_xe2, "argmax_reduce_stage2");
    auto k_topk_s1 = rt.get_kernel(mod_q4, "qwen4_topk64_s1");
    auto k_topk_s2 = rt.get_kernel(mod_q4, "qwen4_topk64_s2");

    // Hidden state after final RMSNorm: ||x||_2 = sqrt(H).
    std::printf("[init] V=%d H=%d bf16=%.3f GiB iters=%d\n", V, H,
                (double)V * (double)H * 2.0 / (1024.0 * 1024.0 * 1024.0), iters);
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<uint16_t> x((size_t)H);
    {
        std::vector<float> xf((size_t)H);
        double n2 = 0.0;
        for (int i = 0; i < H; ++i) { xf[(size_t)i] = g(rng); n2 += (double)xf[(size_t)i] * xf[(size_t)i]; }
        const float sc = (n2 > 0.0) ? (float)std::sqrt((double)H / n2) : 1.0f;
        for (int i = 0; i < H; ++i) x[(size_t)i] = cert_f32_to_bf16_rn(xf[(size_t)i] * sc);
    }

    // Deterministic synthetic head built from exact INT6-representable rows (q/32, |q| <= 31):
    //   row 0     = sign(x) * 31/32 (dominant top-1)
    //   rows 1..63= sign(x) * random q/32 (distinct high logits, exact zero quantization residual)
    //   rows >=64 = zero
    // Every group contains a forced +/-31 so amax = 31/32 and the packed scale is exactly 1/32.
    // This gives small survivor sets at both K=1 and K=64 so the sparse rescore path is exercised.
    std::vector<uint16_t> W((size_t)V * (size_t)H);
    uint64_t st = 0x9e3779b97f4a7c15ULL;
    auto next_u32 = [&]() -> uint32_t {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return static_cast<uint32_t>(st >> 16);
    };
    {
        std::vector<float> xf((size_t)H);
        for (int i = 0; i < H; ++i) xf[(size_t)i] = cert_bf16_to_f32(x[(size_t)i]);
        const float scale = 1.0f / 32.0f;
        for (int v = 0; v < V; ++v) {
            uint16_t* row = W.data() + (size_t)v * (size_t)H;
            if (v >= 64) {
                std::memset(row, 0, (size_t)H * sizeof(uint16_t));
                continue;
            }
            for (int i = 0; i < H; ++i) {
                const float sgn = xf[(size_t)i] >= 0.0f ? 1.0f : -1.0f;
                int q = 31;
                if (v > 0) {
                    q = 1 + (int)(next_u32() % 31u);
                    if ((i % 128) == 0) q = 31;
                }
                row[i] = cert_f32_to_bf16_rn(sgn * (float)q * scale);
            }
        }
    }
    const CertifiedLmHeadPack pack = pack_certified_lm_head(W.data(), V, H);
    if (pack.vocab != V || pack.packed_w.empty()) {
        std::fprintf(stderr, "pack failed\n");
        return 1;
    }

    const int max_surv = std::max(64, (int)((float)V * kCertLmHeadMaxSurvivorFraction));
    const int n_chunks = (V + 2047) / 2048;
    if (n_chunks > 128) {
        std::fprintf(stderr, "V=%d needs %d chunks > 128\n", V, n_chunks);
        return 1;
    }

    void* dW = rt.alloc_device(W.size() * sizeof(uint16_t), 64);
    void* dx = rt.alloc_device(x.size() * sizeof(uint16_t), 64);
    void* d_packed = rt.alloc_device(pack.packed_w.size() * sizeof(uint16_t), 64);
    void* d_scales = rt.alloc_device(pack.scales.size() * sizeof(uint16_t), 64);
    void* d_eps = rt.alloc_device(pack.eps_row.size() * sizeof(float), 64);
    void* d_lb = rt.alloc_device((size_t)V * sizeof(float), 64);
    void* d_ub = rt.alloc_device((size_t)V * sizeof(float), 64);
    GuardedDevice gd_ids(rt, (size_t)max_surv * sizeof(int));
    GuardedDevice gd_count(rt, sizeof(int));
    void* d_logits_full = rt.alloc_device((size_t)V * sizeof(float), 64);
    GuardedDevice gd_logits_cert(rt, (size_t)V * sizeof(float));
    void* d_part_val = rt.alloc_device((size_t)n_chunks * 64 * sizeof(float), 64);
    void* d_part_idx = rt.alloc_device((size_t)n_chunks * 64 * sizeof(int), 64);
    void* d_topk_val = rt.alloc_device(64 * sizeof(float), 64);
    void* d_topk_idx = rt.alloc_device(64 * sizeof(int), 64);
    const uint32_t nwg_full = (uint32_t)((V + 7) / 8);
    const uint32_t nwg_bounds = (uint32_t)((V + 7) / 8);
    const uint32_t nwg_rescore = 256u;
    const size_t nwg_max = (size_t)std::max(nwg_full, nwg_rescore);
    void* d_wg_val = rt.alloc_device(nwg_max * sizeof(float), 64);
    void* d_wg_idx = rt.alloc_device(nwg_max * sizeof(int), 64);
    void* d_tok = rt.alloc_device(sizeof(int), 64);

    rt.h2d(dW, W.data(), W.size() * sizeof(uint16_t));
    rt.h2d(dx, x.data(), x.size() * sizeof(uint16_t));
    rt.h2d(d_packed, pack.packed_w.data(), pack.packed_w.size() * sizeof(uint16_t));
    rt.h2d(d_scales, pack.scales.data(), pack.scales.size() * sizeof(uint16_t));
    rt.h2d(d_eps, pack.eps_row.data(), pack.eps_row.size() * sizeof(float));
    rt.sync();

    const uint32_t n_chunk_groups = (uint32_t)((n_chunks + 3) / 4);

    auto launch_topk = [&](void* d_logits) {
        rt.launch(k_topk_s1, n_chunk_groups, 1, 1, 64, 1, 1, d_logits, d_part_val, d_part_idx, V, n_chunks);
        rt.launch(k_topk_s2, 1, 1, 1, 256, 1, 1, d_part_val, d_part_idx, d_topk_val, d_topk_idx, n_chunks, 64);
    };
    auto launch_full = [&]() {
        rt.launch(k_full, nwg_full, 1, 1, 128, 1, 1, dx, dW, d_logits_full, d_wg_val, d_wg_idx,
                  1, V, H, 0.0f);
        rt.launch(k_argmax2, 1, 1, 1, 256, 1, 1, d_wg_val, d_wg_idx, d_tok, (int)nwg_full);
        launch_topk(d_logits_full);
    };
    auto launch_cert = [&](int tau_k) {
        rt.launch(k_bounds, nwg_bounds, 1, 1, 128, 1, 1, dx, d_packed, d_scales, d_eps,
                  d_lb, d_ub, gd_logits_cert.ptr, V, H);
        launch_topk(d_lb); // writes d_topk_val[0..63] = sorted top-64 lower bounds
        rt.memset_zero(gd_count.ptr, sizeof(int));
        rt.launch(k_compact, 128, 1, 1, 256, 1, 1, d_ub,
                  static_cast<float*>(d_topk_val) + (tau_k - 1), gd_ids.ptr, gd_count.ptr, V, max_surv);
        rt.launch(k_rescore, nwg_rescore, 1, 1, 128, 1, 1, dx, dW, gd_ids.ptr, gd_count.ptr,
                  gd_logits_cert.ptr, d_wg_val, d_wg_idx, V, H, max_surv, 0.0f, 1);
        rt.launch(k_argmax2, 1, 1, 1, 256, 1, 1, d_wg_val, d_wg_idx, d_tok, (int)nwg_rescore);
        launch_topk(gd_logits_cert.ptr);
    };

    // Warmup all pipelines once (discarded).
    launch_full();
    launch_cert(64);
    launch_cert(1);
    rt.sync();

    // Full correctness verification on the current dx.
    struct VerifyResult {
        int n_surv = 0;
        bool fell_back = false;
    };
    auto verify_cert = [&](int tau_k, bool expect_fallback, const char* label) -> VerifyResult {
        VerifyResult res;
        // Dirty the certified logits/survivor/id buffers with stale values so pruned-slot writes are observable.
        rt.sync();
        std::vector<float> stale((size_t)V, 12345.0f);
        rt.h2d(gd_logits_cert.ptr, stale.data(), (size_t)V * sizeof(float));
        rt.sync();
        launch_full();
        rt.sync();
        std::vector<float> full_logits((size_t)V);
        std::vector<float> full_top_v(64);
        std::vector<int> full_top_i(64);
        int full_tok = -1;
        rt.d2h(full_logits.data(), d_logits_full, (size_t)V * sizeof(float));
        rt.d2h(full_top_v.data(), d_topk_val, 64 * sizeof(float));
        rt.d2h(full_top_i.data(), d_topk_idx, 64 * sizeof(int));
        rt.d2h(&full_tok, d_tok, sizeof(int));
        rt.sync();

        // Re-dirty stale logits before the certified pass (the full pass above only touches its own buffer).
        rt.h2d(gd_logits_cert.ptr, stale.data(), (size_t)V * sizeof(float));
        rt.sync();
        launch_cert(tau_k);
        rt.sync();
        std::vector<float> cert_logits((size_t)V);
        std::vector<float> cert_top_v(64);
        std::vector<int> cert_top_i(64), cert_ids((size_t)max_surv);
        int cert_tok = -1;
        rt.d2h(cert_logits.data(), gd_logits_cert.ptr, (size_t)V * sizeof(float));
        rt.d2h(cert_top_v.data(), d_topk_val, 64 * sizeof(float));
        rt.d2h(cert_top_i.data(), d_topk_idx, 64 * sizeof(int));
        rt.d2h(cert_ids.data(), gd_ids.ptr, (size_t)max_surv * sizeof(int));
        rt.d2h(&cert_tok, d_tok, sizeof(int));
        rt.d2h(&res.n_surv, gd_count.ptr, sizeof(int));
        rt.sync();
        gd_ids.check("survivor_ids");
        gd_count.check("survivor_count");
        gd_logits_cert.check("certified_logits");

        const bool fallback = (res.n_surv <= 0 || res.n_surv > max_surv);
        res.fell_back = fallback;
        CHECK(fallback == expect_fallback, "%s: fallback=%d expected=%d (n_surv=%d max=%d)", label,
              (int)fallback, (int)expect_fallback, res.n_surv, max_surv);
        std::printf("[verify] %s: survivor_count=%d (%.3f%% of V), fallback=%d, argmax full=%d cert=%d\n",
                    label, res.n_surv, 100.0 * (double)res.n_surv / (double)V, (int)fallback,
                    full_tok, cert_tok);
        if (expect_fallback) {
            CHECK(res.n_surv > max_surv || res.n_surv <= 0, "%s: expected >12%% overflow or n_surv<=0", label);
        } else {
            CHECK(res.n_surv >= tau_k && res.n_surv <= max_surv, "%s: n_surv %d outside [%d, %d]", label,
                  res.n_surv, tau_k, max_surv);
        }

        // Full-vocab ndiff = 0 + pruned slots strictly -INFINITY.
        std::vector<uint8_t> is_surv((size_t)V, 0u);
        if (!fallback) {
            for (int slot = 0; slot < res.n_surv; ++slot) {
                const int id = cert_ids[(size_t)slot];
                CHECK(id >= 0 && id < V, "%s: survivor id %d out of range at slot %d", label, id, slot);
                if (id >= 0 && id < V) {
                    CHECK(!is_surv[(size_t)id], "%s: duplicate survivor id %d", label, id);
                    is_surv[(size_t)id] = 1u;
                }
            }
            CHECK(std::count(is_surv.begin(), is_surv.end(), (uint8_t)1) == res.n_surv,
                  "%s: valid unique survivor count mismatch", label);
        }
        const float neg_inf = -std::numeric_limits<float>::infinity();
        int full_row_ndiff = 0;
        int pruned_bad = 0;
        for (int v = 0; v < V; ++v) {
            const uint32_t full_bits = [&]() { uint32_t b; std::memcpy(&b, &full_logits[(size_t)v], 4); return b; }();
            const uint32_t cert_bits = [&]() { uint32_t b; std::memcpy(&b, &cert_logits[(size_t)v], 4); return b; }();
            if (fallback || is_surv[(size_t)v]) {
                if (full_bits != cert_bits) ++full_row_ndiff;
            } else {
                uint32_t inf_bits;
                std::memcpy(&inf_bits, &neg_inf, 4);
                if (cert_bits != inf_bits) ++pruned_bad;
            }
        }
        CHECK(full_row_ndiff == 0, "%s: %d surviving/rescored logits differ bitwise from full BF16 row", label,
              full_row_ndiff);
        CHECK(pruned_bad == 0, "%s: %d pruned slots are not strictly -INFINITY (stale logits)", label, pruned_bad);

        // Top-1 and top-64 parity.
        CHECK(full_tok == cert_tok, "%s: top-1 greedy argmax mismatch: full=%d cert=%d", label, full_tok, cert_tok);
        const int check_k = expect_fallback ? 64 : tau_k;
        for (int i = 0; i < check_k; ++i) {
            CHECK(full_top_i[(size_t)i] == cert_top_i[(size_t)i], "%s: top-k idx mismatch at %d: full=%d cert=%d",
                  label, i, full_top_i[(size_t)i], cert_top_i[(size_t)i]);
            CHECK(std::memcmp(&full_top_v[(size_t)i], &cert_top_v[(size_t)i], sizeof(float)) == 0,
                  "%s: top-k value mismatch at %d", label, i);
        }
        return res;
    };

    // Structured head: K=1 keeps row 0 only; K=64 keeps the 64 high rows; both stay under the 12% cap.
    const VerifyResult vr_k1 = verify_cert(1, false, "structured K=1");
    const VerifyResult vr_k64 = verify_cert(64, false, "structured K=64");
    CHECK(vr_k1.n_surv == 1, "structured K=1 should prune to exactly 1 survivor (got %d)", vr_k1.n_surv);
    CHECK(vr_k64.n_surv >= 64 && vr_k64.n_surv < max_surv + 1, "structured K=64 survivor count %d unexpected",
          vr_k64.n_surv);

    // Explicit >12% overflow fallback: zero x fails closed (all rows survive => compact cap overflow)
    // and stage 2 must rescore the full BF16 head with ndiff = 0 and zero sentinel corruption.
    {
        std::vector<uint16_t> xz((size_t)H, 0u);
        rt.h2d(dx, xz.data(), xz.size() * sizeof(uint16_t));
        rt.sync();
        VerifyResult vo = verify_cert(64, true, "zero-x overflow fallback");
        CHECK(vo.n_surv == V, "overflow fallback compact count should be V=%d (got %d)", V, vo.n_surv);
        rt.h2d(dx, x.data(), x.size() * sizeof(uint16_t));
        rt.sync();
    }

    // Interleaved AB/BA GPU-kernel-timestamp timing.
    constexpr size_t kTsEvents = 4096;
    rt.ts_init(kTsEvents);
    auto measure_gpu_ms = [&](const auto& fn, int kernels_per_iter) -> double {
        for (int i = 0; i < 2; ++i) fn(); // warmup
        rt.sync();
        rt.ts_begin();
        for (int i = 0; i < iters; ++i) fn();
        rt.sync();
        const size_t cursor = rt.ts_cursor_;
        std::vector<double> samples;
        samples.reserve((size_t)iters);
        bool ok = cursor == (size_t)iters * (size_t)kernels_per_iter;
        for (int it = 0; it < iters && ok; ++it) {
            double sum_ms = 0.0;
            for (int k = 0; k < kernels_per_iter; ++k) {
                const size_t idx = (size_t)it * (size_t)kernels_per_iter + (size_t)k;
                ze_kernel_timestamp_result_t tr{};
                if (idx >= cursor || zeEventQueryKernelTimestamp(rt.ts_events_[idx], &tr) != ZE_RESULT_SUCCESS) {
                    ok = false;
                    break;
                }
                const uint64_t dt = (tr.global.kernelEnd - tr.global.kernelStart) & rt.ts_mask_;
                sum_ms += static_cast<double>(dt) * rt.ts_ns_per_tick_ * 1e-6;
            }
            samples.push_back(sum_ms);
        }
        rt.ts_recording_ = false;
        CHECK(ok, "GPU timestamp events missing/mismatched (cursor=%zu expected=%zu)", cursor,
              (size_t)iters * (size_t)kernels_per_iter);
        return median_of(std::move(samples));
    };
    std::vector<double> full_samples, cert64_samples, cert1_samples;
    const int rounds = 6;
    for (int round = 0; round < rounds; ++round) {
        const bool abba = (round & 1) == 0;
        // ABBA on even rounds, BAAB on odd rounds.
        const int order[3] = {0, 1, 2}; // 0=full, 1=K64, 2=K1
        for (int oi = 0; oi < 3; ++oi) {
            const int mode = abba ? order[oi] : order[2 - oi];
            double ms = 0.0;
            if (mode == 0) {
                ms = measure_gpu_ms(launch_full, 4);
                full_samples.push_back(ms);
            } else if (mode == 1) {
                ms = measure_gpu_ms([&]() { launch_cert(64); }, 8);
                cert64_samples.push_back(ms);
            } else {
                ms = measure_gpu_ms([&]() { launch_cert(1); }, 8);
                cert1_samples.push_back(ms);
            }
        }
    }
    const double full_ms = median_of(full_samples);
    const double cert_k64_ms = median_of(cert64_samples);
    const double cert_k1_ms = median_of(cert1_samples);
    const double coarse_bytes = (double)cert_packed_bytes(pack);
    const double full_bytes = (double)V * (double)H * 2.0;
    std::printf("[bench] full BF16 pipeline: %.3f ms GPU-timestamp median (head %.3f GB at 593 GB/s ideal %.3f ms)\n",
                full_ms, full_bytes / 1e9, full_bytes / 593e9 * 1e3);
    std::printf("[bench] certified K=64: %.3f ms (%.2fx vs full), coarse bundle %.3f GB, survivors=%d\n",
                cert_k64_ms, full_ms / std::max(1e-9, cert_k64_ms), coarse_bytes / 1e9, vr_k64.n_surv);
    std::printf("[bench] certified K=1: %.3f ms (%.2fx vs full), survivors=%d\n",
                cert_k1_ms, full_ms / std::max(1e-9, cert_k1_ms), vr_k1.n_surv);

    rt.free_device(dW, W.size() * sizeof(uint16_t));
    rt.free_device(dx, x.size() * sizeof(uint16_t));
    rt.free_device(d_packed, pack.packed_w.size() * sizeof(uint16_t));
    rt.free_device(d_scales, pack.scales.size() * sizeof(uint16_t));
    rt.free_device(d_eps, pack.eps_row.size() * sizeof(float));
    rt.free_device(d_lb, (size_t)V * sizeof(float));
    rt.free_device(d_ub, (size_t)V * sizeof(float));
    rt.free_device(d_logits_full, (size_t)V * sizeof(float));
    rt.free_device(d_part_val, (size_t)n_chunks * 64 * sizeof(float));
    rt.free_device(d_part_idx, (size_t)n_chunks * 64 * sizeof(int));
    rt.free_device(d_topk_val, 64 * sizeof(float));
    rt.free_device(d_topk_idx, 64 * sizeof(int));
    rt.free_device(d_wg_val, nwg_max * sizeof(float));
    rt.free_device(d_wg_idx, nwg_max * sizeof(int));
    rt.free_device(d_tok, sizeof(int));

    std::printf("bench_certified_lm_head_gpu: %s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
