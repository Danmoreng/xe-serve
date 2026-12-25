// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// High-throughput multi-threaded CPU cold-expert executor for Hy4.1-flash INT4 g128 routed experts
// residing in Host RAM (eliminates PCIe Gen4 H2D copies on 1x/2x B70 for VRAM-missed experts).
//
// Exact kernel math matched to kernels/hy41_ops.cl:
//   - gate_up_packed: uint32 [2*inter, latent/8] (rows 0..inter-1 = gate, inter..2*inter-1 = up;
//     8 symmetric 4-bit nibbles per uint32: ((w >> (4*b)) & 0xF) - 8)
//   - gate_up_scale:  uint16 BF16 [2*inter, latent/128]
//   - down_packed:    uint32 [latent, inter/8]
//   - down_scale:     uint16 BF16 [latent, inter/128]
//   - Clamped SwiGLU: g = min(gate, swiglu_limit), u = clamp(up, -swiglu_limit, swiglu_limit),
//     h = bf2f(f2bf((g / (1 + expf(-g))) * u)) (when swiglu_limit > 0)
//   - Output: acc[row, j] += weight * dot(h, down_row[j]) into float acc[M, latent]

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define XE_HY41_CPU_X86_64 1
#else
#define XE_HY41_CPU_X86_64 0
#endif

namespace xe2 {

static constexpr int kHy41CpuMaxBatchToks = 16;

struct Hy41CpuExpertTask {
    const uint32_t* gate_up_packed = nullptr; // [2 * inter, latent / 8]
    const uint16_t* gate_up_scale = nullptr;  // [2 * inter, latent / 128] (BF16)
    const uint32_t* down_packed = nullptr;    // [latent, inter / 8]
    const uint16_t* down_scale = nullptr;     // [latent, inter / 128] (BF16)
    float weight = 0.0f;

    static Hy41CpuExpertTask from_slot(const uint8_t* slot_base,
                                       const std::array<size_t, 4>& expert_off,
                                       float w) noexcept {
        return Hy41CpuExpertTask{
            reinterpret_cast<const uint32_t*>(slot_base + expert_off[0]),
            reinterpret_cast<const uint16_t*>(slot_base + expert_off[1]),
            reinterpret_cast<const uint32_t*>(slot_base + expert_off[2]),
            reinterpret_cast<const uint16_t*>(slot_base + expert_off[3]),
            w,
        };
    }
};

struct Hy41CpuBatchTask {
    const uint32_t* gate_up_packed = nullptr; // [2 * inter, latent / 8]
    const uint16_t* gate_up_scale = nullptr;  // [2 * inter, latent / 128] (BF16)
    const uint32_t* down_packed = nullptr;    // [latent, inter / 8]
    const uint16_t* down_scale = nullptr;     // [latent, inter / 128] (BF16)
    int count = 0;                            // active token hits [0, kHy41CpuMaxBatchToks]
    std::array<int, kHy41CpuMaxBatchToks> tok_idx{};
    std::array<float, kHy41CpuMaxBatchToks> weights{};

    static Hy41CpuBatchTask from_slot(const uint8_t* slot_base,
                                      const std::array<size_t, 4>& expert_off) noexcept {
        Hy41CpuBatchTask t;
        t.gate_up_packed = reinterpret_cast<const uint32_t*>(slot_base + expert_off[0]);
        t.gate_up_scale = reinterpret_cast<const uint16_t*>(slot_base + expert_off[1]);
        t.down_packed = reinterpret_cast<const uint32_t*>(slot_base + expert_off[2]);
        t.down_scale = reinterpret_cast<const uint16_t*>(slot_base + expert_off[3]);
        return t;
    }
};

class Hy41CpuColdMoePool {
public:
    explicit Hy41CpuColdMoePool(int n_threads = 0, bool force_scalar = false)
        : force_scalar_(force_scalar) {
        if (n_threads <= 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            n_threads = (hw > 0u) ? static_cast<int>(std::min(12u, hw)) : 8;
        }
        n_workers_ = std::max(1, std::min(32, n_threads));
        detect_isa();
        workers_.reserve(static_cast<size_t>(n_workers_ - 1));
        for (int i = 1; i < n_workers_; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    ~Hy41CpuColdMoePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_go_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    Hy41CpuColdMoePool(const Hy41CpuColdMoePool&) = delete;
    Hy41CpuColdMoePool& operator=(const Hy41CpuColdMoePool&) = delete;

    int num_threads() const noexcept { return n_workers_; }
    bool avx2_enabled() const noexcept { return has_avx2_ && !force_scalar_; }
    const char* isa_name() const noexcept { return avx2_enabled() ? "AVX2+FMA" : "scalar"; }
    void set_force_scalar(bool v) noexcept { force_scalar_ = v; }

    // Executes all n_tasks Host-RAM experts for M=1 and accumulates weighted outputs into acc_out_f32[latent].
    void execute_m1(const uint16_t* x_latent_bf16,
                    const Hy41CpuExpertTask* tasks,
                    int n_tasks,
                    float* acc_out_f32,
                    int latent,
                    int inter,
                    float swiglu_limit) {
        if (n_tasks == 0) return;
        validate_common(x_latent_bf16, tasks, n_tasks, acc_out_f32, latent, inter);
        for (int i = 0; i < n_tasks; ++i) {
            if (!tasks[i].gate_up_packed || !tasks[i].gate_up_scale ||
                !tasks[i].down_packed || !tasks[i].down_scale) {
                throw std::invalid_argument("Hy41CpuColdMoePool::execute_m1: null expert buffer pointer");
            }
        }

        std::lock_guard<std::mutex> call_lk(call_mu_);
        is_batch_ = false;
        m1_tasks_ = tasks;
        batch_tasks_ = nullptr;
        n_tasks_ = n_tasks;
        M_ = 1;
        latent_ = latent;
        inter_ = inter;
        swiglu_limit_ = swiglu_limit;
        acc_out_ = acc_out_f32;

        convert_bf16_to_f32(x_latent_bf16, latent);
        h_f32_.resize(static_cast<size_t>(n_tasks) * static_cast<size_t>(inter));
        dispatch_and_wait();
    }

    // Executes all n_tasks Host-RAM experts for M = 1..16 (e.g., DFly2.1 M=8 verify) and accumulates into acc_out_f32[M, latent].
    void execute_batch(const uint16_t* x_latent_bf16,
                       int M,
                       const Hy41CpuBatchTask* tasks,
                       int n_tasks,
                       float* acc_out_f32,
                       int latent,
                       int inter,
                       float swiglu_limit) {
        if (n_tasks == 0) return;
        if (M < 1 || M > kHy41CpuMaxBatchToks) {
            throw std::invalid_argument("Hy41CpuColdMoePool::execute_batch: M must be in [1, 16]");
        }
        validate_common(x_latent_bf16, tasks, n_tasks, acc_out_f32, latent, inter);

        std::lock_guard<std::mutex> call_lk(call_mu_);
        hit_offsets_.resize(static_cast<size_t>(n_tasks));
        int total_hits = 0;
        for (int i = 0; i < n_tasks; ++i) {
            const auto& t = tasks[i];
            if (t.count < 0 || t.count > kHy41CpuMaxBatchToks) {
                throw std::invalid_argument("Hy41CpuColdMoePool::execute_batch: task count out of range");
            }
            if (t.count > 0 && (!t.gate_up_packed || !t.gate_up_scale || !t.down_packed || !t.down_scale)) {
                throw std::invalid_argument("Hy41CpuColdMoePool::execute_batch: null expert buffer pointer");
            }
            for (int c = 0; c < t.count; ++c) {
                if (t.tok_idx[static_cast<size_t>(c)] < 0 || t.tok_idx[static_cast<size_t>(c)] >= M) {
                    throw std::invalid_argument("Hy41CpuColdMoePool::execute_batch: tok_idx out of range");
                }
            }
            hit_offsets_[static_cast<size_t>(i)] = total_hits;
            total_hits += t.count;
        }
        if (total_hits == 0) return;

        is_batch_ = true;
        m1_tasks_ = nullptr;
        batch_tasks_ = tasks;
        n_tasks_ = n_tasks;
        M_ = M;
        latent_ = latent;
        inter_ = inter;
        swiglu_limit_ = swiglu_limit;
        acc_out_ = acc_out_f32;

        convert_bf16_to_f32(x_latent_bf16, M * latent);
        h_f32_.resize(static_cast<size_t>(total_hits) * static_cast<size_t>(inter));
        dispatch_and_wait();
    }

private:
    static constexpr int kGuBlk = 64;
    static constexpr int kDnBlk = 32;

    template <typename TaskPtr>
    static void validate_common(const uint16_t* x_latent_bf16,
                                const TaskPtr* tasks,
                                int n_tasks,
                                const float* acc_out_f32,
                                int latent,
                                int inter) {
        if (n_tasks < 0 || latent <= 0 || inter <= 0 || (latent & 127) != 0 || (inter & 127) != 0) {
            throw std::invalid_argument("Hy41CpuColdMoePool: latent and inter must be positive multiples of 128");
        }
        if (!x_latent_bf16 || !tasks || !acc_out_f32) {
            throw std::invalid_argument("Hy41CpuColdMoePool: null input/task/output pointer");
        }
    }

    static inline float bf2f(uint16_t b) noexcept {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    static inline uint16_t f2bf(float f) noexcept {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    }

    static inline float clamped_swiglu_bf16(float g, float u, float limit) noexcept {
        if (limit > 0.0f) {
            g = std::min(g, limit);
            u = std::clamp(u, -limit, limit);
        }
        const float h = (g / (1.0f + std::exp(-g))) * u;
        return bf2f(f2bf(h));
    }

    void detect_isa() noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        has_avx2_ = true;
#elif XE_HY41_CPU_X86_64 && (defined(__GNUC__) || defined(__clang__))
        has_avx2_ = (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
#else
        has_avx2_ = false;
#endif
    }

    void convert_bf16_to_f32(const uint16_t* src, int count) {
        x_f32_.resize(static_cast<size_t>(count));
        int i = 0;
#if defined(__AVX2__)
        for (; i + 8 <= count; i += 8) {
            const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
            _mm256_storeu_ps(x_f32_.data() + i, _mm256_castsi256_ps(v32));
        }
#endif
        for (; i < count; ++i) {
            x_f32_[static_cast<size_t>(i)] = bf2f(src[i]);
        }
    }

#if defined(__AVX2__) || (XE_HY41_CPU_X86_64 && (defined(__GNUC__) || defined(__clang__)))
#if !defined(__AVX2__) || !defined(__FMA__)
    __attribute__((target("avx2,fma")))
#endif
    static inline float hsum256_ps(__m256 v) noexcept {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
        return _mm_cvtss_f32(s);
    }

#if !defined(__AVX2__) || !defined(__FMA__)
    __attribute__((target("avx2,fma")))
#endif
    static inline void unpack32_nibbles_to_f32(const uint8_t* p,
                                               __m128i mask_0f,
                                               __m128i v8,
                                               __m256& wf0,
                                               __m256& wf1,
                                               __m256& wf2,
                                               __m256& wf3) noexcept {
        const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(pk, mask_0f), v8);
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(pk, 4), mask_0f), v8);
        const __m128i w0_15 = _mm_unpacklo_epi8(lo, hi);
        const __m128i w16_31 = _mm_unpackhi_epi8(lo, hi);
        wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_15));
        wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0_15, 8)));
        wf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16_31));
        wf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w16_31, 8)));
    }

    // 2-row fused INT4 g128 dot product for M=1 (14 YMM registers, zero stack spills, single hsum per row).
    template <bool PrefetchNextRow = false>
#if !defined(__AVX2__) || !defined(__FMA__)
    __attribute__((target("avx2,fma")))
#endif
    static void dot_2rows_m1_avx2(const uint32_t* wrow0,
                                  const uint16_t* srow0,
                                  const uint32_t* wrow1,
                                  const uint16_t* srow1,
                                  const float* x,
                                  int K,
                                  float& out0,
                                  float& out1) noexcept {
        const int k_groups = K >> 7;
        const int k_bytes_row = K >> 1;
        const uint8_t* bp0 = reinterpret_cast<const uint8_t*>(wrow0);
        const uint8_t* bp1 = reinterpret_cast<const uint8_t*>(wrow1);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i v8 = _mm_set1_epi8(8);

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int g = 0; g < k_groups; ++g) {
            const int boff = g << 6;
            if constexpr (PrefetchNextRow) {
                _mm_prefetch(reinterpret_cast<const char*>(bp0 + boff + 512), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(bp1 + boff + 512), _MM_HINT_T0);
            } else if (boff + 512 < k_bytes_row) {
                _mm_prefetch(reinterpret_cast<const char*>(bp0 + boff + 512), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(bp1 + boff + 512), _MM_HINT_T0);
            }
            const int kbase = g << 7;
            __m256 b0 = _mm256_setzero_ps();
            __m256 b1 = _mm256_setzero_ps();
            for (int q = 0; q < 4; ++q) {
                const int k = kbase + (q << 5);
                const int qo = boff + (q << 4);
                const __m256 xv0 = _mm256_loadu_ps(x + k + 0);
                const __m256 xv1 = _mm256_loadu_ps(x + k + 8);
                const __m256 xv2 = _mm256_loadu_ps(x + k + 16);
                const __m256 xv3 = _mm256_loadu_ps(x + k + 24);

                __m256 wf0, wf1, wf2, wf3;
                unpack32_nibbles_to_f32(bp0 + qo, mask_0f, v8, wf0, wf1, wf2, wf3);
                b0 = _mm256_fmadd_ps(xv0, wf0, b0);
                b0 = _mm256_fmadd_ps(xv1, wf1, b0);
                b0 = _mm256_fmadd_ps(xv2, wf2, b0);
                b0 = _mm256_fmadd_ps(xv3, wf3, b0);

                unpack32_nibbles_to_f32(bp1 + qo, mask_0f, v8, wf0, wf1, wf2, wf3);
                b1 = _mm256_fmadd_ps(xv0, wf0, b1);
                b1 = _mm256_fmadd_ps(xv1, wf1, b1);
                b1 = _mm256_fmadd_ps(xv2, wf2, b1);
                b1 = _mm256_fmadd_ps(xv3, wf3, b1);
            }
            acc0 = _mm256_fmadd_ps(b0, _mm256_set1_ps(bf2f(srow0[g])), acc0);
            acc1 = _mm256_fmadd_ps(b1, _mm256_set1_ps(bf2f(srow1[g])), acc1);
        }
        out0 = hsum256_ps(acc0);
        out1 = hsum256_ps(acc1);
    }

    // 1 weight row dotted against NC <= 8 input vectors simultaneously (single weight read, zero stack spill).
    template <int NC>
#if !defined(__AVX2__) || !defined(__FMA__)
    __attribute__((target("avx2,fma")))
#endif
    static void dot_1row_multi_fixed_avx2(const uint32_t* wrow,
                                          const uint16_t* srow,
                                          const float* const* x_ptrs,
                                          int K,
                                          float* out_vals) noexcept {
        static_assert(NC >= 1 && NC <= 8, "NC must be in [1, 8]");
        const int k_groups = K >> 7;
        const int k_bytes_row = K >> 1;
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(wrow);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i v8 = _mm_set1_epi8(8);

        const float* x0 = x_ptrs[0];
        const float* x1 = (NC > 1) ? x_ptrs[1] : x0;
        const float* x2 = (NC > 2) ? x_ptrs[2] : x0;
        const float* x3 = (NC > 3) ? x_ptrs[3] : x0;
        const float* x4 = (NC > 4) ? x_ptrs[4] : x0;
        const float* x5 = (NC > 5) ? x_ptrs[5] : x0;
        const float* x6 = (NC > 6) ? x_ptrs[6] : x0;
        const float* x7 = (NC > 7) ? x_ptrs[7] : x0;

        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        for (int g = 0; g < k_groups; ++g) {
            const int boff = g << 6;
            if (boff + 512 < k_bytes_row) {
                _mm_prefetch(reinterpret_cast<const char*>(bp + boff + 512), _MM_HINT_T0);
            }
            const int kbase = g << 7;
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
            __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
            __m256 b4 = _mm256_setzero_ps(), b5 = _mm256_setzero_ps();
            __m256 b6 = _mm256_setzero_ps(), b7 = _mm256_setzero_ps();

            for (int q = 0; q < 4; ++q) {
                const int k = kbase + (q << 5);
                __m256 wf0, wf1, wf2, wf3;
                unpack32_nibbles_to_f32(bp + boff + (q << 4), mask_0f, v8, wf0, wf1, wf2, wf3);
#define HY41_FMA_TOK(IDX, XP, ACC) do { \
                    if constexpr (NC > (IDX)) { \
                        (ACC) = _mm256_fmadd_ps(_mm256_loadu_ps((XP) + k + 0), wf0, (ACC)); \
                        (ACC) = _mm256_fmadd_ps(_mm256_loadu_ps((XP) + k + 8), wf1, (ACC)); \
                        (ACC) = _mm256_fmadd_ps(_mm256_loadu_ps((XP) + k + 16), wf2, (ACC)); \
                        (ACC) = _mm256_fmadd_ps(_mm256_loadu_ps((XP) + k + 24), wf3, (ACC)); \
                    } \
                } while (0)
                HY41_FMA_TOK(0, x0, b0); HY41_FMA_TOK(1, x1, b1);
                HY41_FMA_TOK(2, x2, b2); HY41_FMA_TOK(3, x3, b3);
                HY41_FMA_TOK(4, x4, b4); HY41_FMA_TOK(5, x5, b5);
                HY41_FMA_TOK(6, x6, b6); HY41_FMA_TOK(7, x7, b7);
#undef HY41_FMA_TOK
            }
            const float sc = bf2f(srow[g]);
            if constexpr (NC <= 4) {
                const __m256 vsc = _mm256_set1_ps(sc);
                a0 = _mm256_fmadd_ps(b0, vsc, a0);
                if constexpr (NC > 1) a1 = _mm256_fmadd_ps(b1, vsc, a1);
                if constexpr (NC > 2) a2 = _mm256_fmadd_ps(b2, vsc, a2);
                if constexpr (NC > 3) a3 = _mm256_fmadd_ps(b3, vsc, a3);
            } else {
                acc0 = std::fma(hsum256_ps(b0), sc, acc0);
                acc1 = std::fma(hsum256_ps(b1), sc, acc1);
                acc2 = std::fma(hsum256_ps(b2), sc, acc2);
                acc3 = std::fma(hsum256_ps(b3), sc, acc3);
                acc4 = std::fma(hsum256_ps(b4), sc, acc4);
                if constexpr (NC > 5) acc5 = std::fma(hsum256_ps(b5), sc, acc5);
                if constexpr (NC > 6) acc6 = std::fma(hsum256_ps(b6), sc, acc6);
                if constexpr (NC > 7) acc7 = std::fma(hsum256_ps(b7), sc, acc7);
            }
        }
        if constexpr (NC <= 4) {
            out_vals[0] = hsum256_ps(a0);
            if constexpr (NC > 1) out_vals[1] = hsum256_ps(a1);
            if constexpr (NC > 2) out_vals[2] = hsum256_ps(a2);
            if constexpr (NC > 3) out_vals[3] = hsum256_ps(a3);
        } else {
            out_vals[0] = acc0; out_vals[1] = acc1; out_vals[2] = acc2; out_vals[3] = acc3;
            out_vals[4] = acc4;
            if constexpr (NC > 5) out_vals[5] = acc5;
            if constexpr (NC > 6) out_vals[6] = acc6;
            if constexpr (NC > 7) out_vals[7] = acc7;
        }
    }

#if !defined(__AVX2__) || !defined(__FMA__)
    __attribute__((target("avx2,fma")))
#endif
    static void dot_1row_multi8_avx2(const uint32_t* wrow,
                                     const uint16_t* srow,
                                     const float* const* x_ptrs,
                                     int count,
                                     int K,
                                     float* out_vals) noexcept {
        for (int c0 = 0; c0 < count; c0 += 8) {
            const int nc = std::min(8, count - c0);
            const float* const* xp = x_ptrs + c0;
            float* op = out_vals + c0;
            switch (nc) {
                case 1: dot_1row_multi_fixed_avx2<1>(wrow, srow, xp, K, op); break;
                case 2: dot_1row_multi_fixed_avx2<2>(wrow, srow, xp, K, op); break;
                case 3: dot_1row_multi_fixed_avx2<3>(wrow, srow, xp, K, op); break;
                case 4: dot_1row_multi_fixed_avx2<4>(wrow, srow, xp, K, op); break;
                case 5: dot_1row_multi_fixed_avx2<5>(wrow, srow, xp, K, op); break;
                case 6: dot_1row_multi_fixed_avx2<6>(wrow, srow, xp, K, op); break;
                case 7: dot_1row_multi_fixed_avx2<7>(wrow, srow, xp, K, op); break;
                default: dot_1row_multi_fixed_avx2<8>(wrow, srow, xp, K, op); break;
            }
        }
    }
#endif

    static void dot_1row_multi_scalar(const uint32_t* wrow,
                                      const uint16_t* srow,
                                      const float* const* x_ptrs,
                                      int count,
                                      int K,
                                      float* out_vals) noexcept {
        const int k_groups = K >> 7;
        for (int c = 0; c < count; ++c) out_vals[c] = 0.0f;
        for (int g = 0; g < k_groups; ++g) {
            const float sc = bf2f(srow[g]);
            const uint32_t* wp = wrow + (static_cast<size_t>(g) << 4);
            const int kbase = g << 7;
            float blk[kHy41CpuMaxBatchToks] = {};
            for (int w = 0; w < 16; ++w) {
                const uint32_t pk = wp[w];
                const int kw = kbase + (w << 3);
                for (int b = 0; b < 8; ++b) {
                    const float wf = static_cast<float>(static_cast<int>((pk >> (4 * b)) & 0xFu) - 8);
                    const int idx = kw + b;
                    for (int c = 0; c < count; ++c) {
                        blk[c] += x_ptrs[c][idx] * wf;
                    }
                }
            }
            for (int c = 0; c < count; ++c) {
                out_vals[c] = std::fma(blk[c], sc, out_vals[c]);
            }
        }
    }

    void eval_gate_up_m1(const Hy41CpuExpertTask& task, int ti, int r0, int r1, bool use_avx2) noexcept {
        const int K = latent_;
        const int inter = inter_;
        const int k_words = K >> 3;
        const int k_groups = K >> 7;
        const float* x = x_f32_.data();
        float* h_dst = h_f32_.data() + static_cast<size_t>(ti) * static_cast<size_t>(inter);

        int r = r0;
#if defined(__AVX2__) || (XE_HY41_CPU_X86_64 && (defined(__GNUC__) || defined(__clang__)))
        if (use_avx2) {
            for (; r + 1 < r1; r += 2) {
                float g0, g1, u0, u1;
                if (r + 3 < r1) {
                    dot_2rows_m1_avx2<true>(
                        task.gate_up_packed + static_cast<size_t>(r) * static_cast<size_t>(k_words),
                        task.gate_up_scale + static_cast<size_t>(r) * static_cast<size_t>(k_groups),
                        task.gate_up_packed + static_cast<size_t>(r + 1) * static_cast<size_t>(k_words),
                        task.gate_up_scale + static_cast<size_t>(r + 1) * static_cast<size_t>(k_groups),
                        x, K, g0, g1);
                    dot_2rows_m1_avx2<true>(
                        task.gate_up_packed + static_cast<size_t>(inter + r) * static_cast<size_t>(k_words),
                        task.gate_up_scale + static_cast<size_t>(inter + r) * static_cast<size_t>(k_groups),
                        task.gate_up_packed + static_cast<size_t>(inter + r + 1) * static_cast<size_t>(k_words),
                        task.gate_up_scale + static_cast<size_t>(inter + r + 1) * static_cast<size_t>(k_groups),
                        x, K, u0, u1);
                } else {
                    dot_2rows_m1_avx2<false>(
                        task.gate_up_packed + static_cast<size_t>(r) * static_cast<size_t>(k_words),
                        task.gate_up_scale + static_cast<size_t>(r) * static_cast<size_t>(k_groups),
                        task.gate_up_packed + static_cast<size_t>(r + 1) * static_cast<size_t>(k_words),
                        task.gate_up_scale + static_cast<size_t>(r + 1) * static_cast<size_t>(k_groups),
                        x, K, g0, g1);
                    dot_2rows_m1_avx2<false>(
                        task.gate_up_packed + static_cast<size_t>(inter + r) * static_cast<size_t>(k_words),
                        task.gate_up_scale + static_cast<size_t>(inter + r) * static_cast<size_t>(k_groups),
                        task.gate_up_packed + static_cast<size_t>(inter + r + 1) * static_cast<size_t>(k_words),
                        task.gate_up_scale + static_cast<size_t>(inter + r + 1) * static_cast<size_t>(k_groups),
                        x, K, u0, u1);
                }
                h_dst[r + 0] = clamped_swiglu_bf16(g0, u0, swiglu_limit_);
                h_dst[r + 1] = clamped_swiglu_bf16(g1, u1, swiglu_limit_);
            }
        }
#endif
        for (; r < r1; ++r) {
            const uint32_t* gp = task.gate_up_packed + static_cast<size_t>(r) * static_cast<size_t>(k_words);
            const uint32_t* up = task.gate_up_packed + static_cast<size_t>(inter + r) * static_cast<size_t>(k_words);
            const uint16_t* gs = task.gate_up_scale + static_cast<size_t>(r) * static_cast<size_t>(k_groups);
            const uint16_t* us = task.gate_up_scale + static_cast<size_t>(inter + r) * static_cast<size_t>(k_groups);
            float g_val = 0.0f;
            float u_val = 0.0f;
#if defined(__AVX2__) || (XE_HY41_CPU_X86_64 && (defined(__GNUC__) || defined(__clang__)))
            if (use_avx2) {
                dot_2rows_m1_avx2(gp, gs, up, us, x, K, g_val, u_val);
            } else
#else
            (void)use_avx2;
#endif
            {
                const float* xp[1] = {x};
                dot_1row_multi_scalar(gp, gs, xp, 1, K, &g_val);
                dot_1row_multi_scalar(up, us, xp, 1, K, &u_val);
            }
            h_dst[r] = clamped_swiglu_bf16(g_val, u_val, swiglu_limit_);
        }
    }

    void eval_gate_up_batch(const Hy41CpuBatchTask& task, int ti, int r0, int r1, bool use_avx2) noexcept {
        if (task.count == 0) return;
        const int K = latent_;
        const int inter = inter_;
        const int k_words = K >> 3;
        const int k_groups = K >> 7;
        const int count = task.count;
        const float* x_ptrs[kHy41CpuMaxBatchToks];
        for (int c = 0; c < count; ++c) {
            x_ptrs[c] = x_f32_.data() + static_cast<size_t>(task.tok_idx[static_cast<size_t>(c)]) * static_cast<size_t>(K);
        }
        const int hit_base = hit_offsets_[static_cast<size_t>(ti)];

        for (int r = r0; r < r1; ++r) {
            const uint32_t* gp = task.gate_up_packed + static_cast<size_t>(r) * static_cast<size_t>(k_words);
            const uint32_t* up = task.gate_up_packed + static_cast<size_t>(inter + r) * static_cast<size_t>(k_words);
            const uint16_t* gs = task.gate_up_scale + static_cast<size_t>(r) * static_cast<size_t>(k_groups);
            const uint16_t* us = task.gate_up_scale + static_cast<size_t>(inter + r) * static_cast<size_t>(k_groups);
            float g_vals[kHy41CpuMaxBatchToks];
            float u_vals[kHy41CpuMaxBatchToks];
#if defined(__AVX2__) || (XE_HY41_CPU_X86_64 && (defined(__GNUC__) || defined(__clang__)))
            if (use_avx2) {
                if (count == 1) {
                    dot_2rows_m1_avx2(gp, gs, up, us, x_ptrs[0], K, g_vals[0], u_vals[0]);
                } else {
                    dot_1row_multi8_avx2(gp, gs, x_ptrs, count, K, g_vals);
                    dot_1row_multi8_avx2(up, us, x_ptrs, count, K, u_vals);
                }
            } else
#else
            (void)use_avx2;
#endif
            {
                dot_1row_multi_scalar(gp, gs, x_ptrs, count, K, g_vals);
                dot_1row_multi_scalar(up, us, x_ptrs, count, K, u_vals);
            }
            for (int c = 0; c < count; ++c) {
                h_f32_[static_cast<size_t>(hit_base + c) * static_cast<size_t>(inter) + static_cast<size_t>(r)] =
                    clamped_swiglu_bf16(g_vals[c], u_vals[c], swiglu_limit_);
            }
        }
    }

    void eval_down_block_m1(int j0, int j1, bool use_avx2) noexcept {
        const int inter = inter_;
        const int k_words = inter >> 3;
        const int k_groups = inter >> 7;
        const int nj = j1 - j0;
        alignas(64) float local_acc[kDnBlk] = {};

        for (int ti = 0; ti < n_tasks_; ++ti) {
            const auto& task = m1_tasks_[ti];
            const float w = task.weight;
            const float* h = h_f32_.data() + static_cast<size_t>(ti) * static_cast<size_t>(inter);
            int j = j0;
#if defined(__AVX2__) || (XE_HY41_CPU_X86_64 && (defined(__GNUC__) || defined(__clang__)))
            if (use_avx2) {
                for (; j + 1 < j1; j += 2) {
                    float d0, d1;
                    if (j + 3 < j1) {
                        dot_2rows_m1_avx2<true>(
                            task.down_packed + static_cast<size_t>(j) * static_cast<size_t>(k_words),
                            task.down_scale + static_cast<size_t>(j) * static_cast<size_t>(k_groups),
                            task.down_packed + static_cast<size_t>(j + 1) * static_cast<size_t>(k_words),
                            task.down_scale + static_cast<size_t>(j + 1) * static_cast<size_t>(k_groups),
                            h, inter, d0, d1);
                    } else {
                        dot_2rows_m1_avx2<false>(
                            task.down_packed + static_cast<size_t>(j) * static_cast<size_t>(k_words),
                            task.down_scale + static_cast<size_t>(j) * static_cast<size_t>(k_groups),
                            task.down_packed + static_cast<size_t>(j + 1) * static_cast<size_t>(k_words),
                            task.down_scale + static_cast<size_t>(j + 1) * static_cast<size_t>(k_groups),
                            h, inter, d0, d1);
                    }
                    const int o = j - j0;
                    local_acc[o + 0] = std::fma(w, d0, local_acc[o + 0]);
                    local_acc[o + 1] = std::fma(w, d1, local_acc[o + 1]);
                }
            }
#endif
            const float* hp[1] = {h};
            for (; j < j1; ++j) {
                float dv = 0.0f;
                const uint32_t* dp = task.down_packed + static_cast<size_t>(j) * static_cast<size_t>(k_words);
                const uint16_t* ds = task.down_scale + static_cast<size_t>(j) * static_cast<size_t>(k_groups);
#if defined(__AVX2__) || (XE_HY41_CPU_X86_64 && (defined(__GNUC__) || defined(__clang__)))
                if (use_avx2) {
                    dot_1row_multi8_avx2(dp, ds, hp, 1, inter, &dv);
                } else
#endif
                {
                    dot_1row_multi_scalar(dp, ds, hp, 1, inter, &dv);
                }
                local_acc[j - j0] = std::fma(w, dv, local_acc[j - j0]);
            }
        }
        for (int k = 0; k < nj; ++k) {
            acc_out_[j0 + k] += local_acc[k];
        }
    }

    void eval_down_block_batch(int j0, int j1, bool use_avx2) noexcept {
        const int inter = inter_;
        const int latent = latent_;
        const int M = M_;
        const int k_words = inter >> 3;
        const int k_groups = inter >> 7;
        const int nj = j1 - j0;
        alignas(64) float local_acc[kHy41CpuMaxBatchToks * kDnBlk] = {};

        for (int ti = 0; ti < n_tasks_; ++ti) {
            const auto& task = batch_tasks_[ti];
            const int count = task.count;
            if (count == 0) continue;
            const int hit_base = hit_offsets_[static_cast<size_t>(ti)];
            const float* h_ptrs[kHy41CpuMaxBatchToks];
            for (int c = 0; c < count; ++c) {
                h_ptrs[c] = h_f32_.data() + static_cast<size_t>(hit_base + c) * static_cast<size_t>(inter);
            }
            for (int j = j0; j < j1; ++j) {
                const uint32_t* dp = task.down_packed + static_cast<size_t>(j) * static_cast<size_t>(k_words);
                const uint16_t* ds = task.down_scale + static_cast<size_t>(j) * static_cast<size_t>(k_groups);
                float dvals[kHy41CpuMaxBatchToks];
#if defined(__AVX2__) || (XE_HY41_CPU_X86_64 && (defined(__GNUC__) || defined(__clang__)))
                if (use_avx2) {
                    dot_1row_multi8_avx2(dp, ds, h_ptrs, count, inter, dvals);
                } else
#endif
                {
                    dot_1row_multi_scalar(dp, ds, h_ptrs, count, inter, dvals);
                }
                const int col = j - j0;
                for (int c = 0; c < count; ++c) {
                    const int m = task.tok_idx[static_cast<size_t>(c)];
                    const float w = task.weights[static_cast<size_t>(c)];
                    local_acc[m * kDnBlk + col] = std::fma(w, dvals[c], local_acc[m * kDnBlk + col]);
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            float* dst = acc_out_ + static_cast<size_t>(m) * static_cast<size_t>(latent) + static_cast<size_t>(j0);
            for (int k = 0; k < nj; ++k) {
                dst[k] += local_acc[m * kDnBlk + k];
            }
        }
    }

    static inline void pause_hint() noexcept {
#if XE_HY41_CPU_X86_64
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    void run_phases() noexcept {
        const bool use_avx2 = avx2_enabled();
        const int p1_bpt = p1_blocks_per_task_;
        const int p1_tot = total_p1_tasks_;
        const int p2_tot = total_p2_tasks_;

        while (true) {
            const int tid = p1_cursor_.fetch_add(1, std::memory_order_relaxed);
            if (tid >= p1_tot) break;
            const int ti = tid / p1_bpt;
            const int bi = tid - ti * p1_bpt;
            const int r0 = bi * kGuBlk;
            const int r1 = std::min(inter_, r0 + kGuBlk);
            if (is_batch_) {
                eval_gate_up_batch(batch_tasks_[ti], ti, r0, r1, use_avx2);
            } else {
                eval_gate_up_m1(m1_tasks_[ti], ti, r0, r1, use_avx2);
            }
        }

        if (n_workers_ > 1) {
            if (p1_done_.fetch_add(1, std::memory_order_acq_rel) + 1 < n_workers_) {
                for (int spin = 0; spin < 8192; ++spin) {
                    if (p1_done_.load(std::memory_order_acquire) >= n_workers_) break;
                    pause_hint();
                }
                while (p1_done_.load(std::memory_order_acquire) < n_workers_) {
                    std::this_thread::yield();
                }
            }
        }

        while (true) {
            const int bi = p2_cursor_.fetch_add(1, std::memory_order_relaxed);
            if (bi >= p2_tot) break;
            const int j0 = bi * kDnBlk;
            const int j1 = std::min(latent_, j0 + kDnBlk);
            if (is_batch_) {
                eval_down_block_batch(j0, j1, use_avx2);
            } else {
                eval_down_block_m1(j0, j1, use_avx2);
            }
        }
    }

    void dispatch_and_wait() {
        p1_blocks_per_task_ = (inter_ + kGuBlk - 1) / kGuBlk;
        total_p1_tasks_ = n_tasks_ * p1_blocks_per_task_;
        total_p2_tasks_ = (latent_ + kDnBlk - 1) / kDnBlk;

        if (n_workers_ == 1) {
            run_phases();
            return;
        }

        p1_cursor_.store(0, std::memory_order_relaxed);
        p2_cursor_.store(0, std::memory_order_relaxed);
        p1_done_.store(0, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++epoch_;
        }
        cv_go_.notify_all();

        run_phases();

        if (done_workers_.fetch_add(1, std::memory_order_acq_rel) + 1 < n_workers_) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this] { return done_workers_.load(std::memory_order_acquire) >= n_workers_; });
        }
    }

    void worker_loop() {
        uint64_t my_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [this, &my_epoch] { return epoch_ != my_epoch; });
                my_epoch = epoch_;
                if (stop_) return;
            }
            run_phases();
            if (done_workers_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_workers_) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    int n_workers_ = 1;
    bool has_avx2_ = false;
    bool force_scalar_ = false;

    std::vector<std::thread> workers_;
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    bool stop_ = false;

    bool is_batch_ = false;
    const Hy41CpuExpertTask* m1_tasks_ = nullptr;
    const Hy41CpuBatchTask* batch_tasks_ = nullptr;
    int n_tasks_ = 0;
    int M_ = 1;
    int latent_ = 0;
    int inter_ = 0;
    float swiglu_limit_ = 10.0f;
    float* acc_out_ = nullptr;

    std::vector<float> x_f32_;
    std::vector<float> h_f32_;
    std::vector<int> hit_offsets_;

    int p1_blocks_per_task_ = 0;
    int total_p1_tasks_ = 0;
    int total_p2_tasks_ = 0;
    std::atomic<int> p1_cursor_{0};
    std::atomic<int> p2_cursor_{0};
    std::atomic<int> p1_done_{0};
    std::atomic<int> done_workers_{0};
};

} // namespace xe2
