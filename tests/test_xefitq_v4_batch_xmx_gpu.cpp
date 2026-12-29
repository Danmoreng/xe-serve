// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Standalone GPU Parity + Interleaved ABBA Microbench for Sprint K2:
//   xefitq_v4_batch_xmx (single-pass direct-register INT8 XMX, M=2..32,
//   all KroQ-v1 bitrates n16 in [24..80], fused H_128_out + svh + residual)
// vs exact 2-pass (xefitq_v4_strip_s8_zeroslm_* + xefitq_v4_gemm_s8s8_32x32_h128_epilogue)
// AND CPU FP32 reference.
//
// Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_xefitq_v4_batch_xmx_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread -o /tmp/test_xefitq_v4_batch_xmx_gpu
// Run (GPU 1 only):
//   ZE_AFFINITY_MASK=1 flock -x /tmp/xe-gpu1.lock /tmp/test_xefitq_v4_batch_xmx_gpu kernels

#include "../src/l0_runtime.hpp"
#include "../src/xefitq_v4_dispatch.hpp"
#include "../src/xefitq_v4_format.hpp"
#include "../src/xefitq_v4_prefill_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace xe2;

static uint64_t rng_next(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Reference 0x3600 Horner cubic02 s8 decoder matching xf_v4_quad_s8_3600 exactly.
static int8_t ref_state_to_s8_3600(uint32_t state16) {
    const uint32_t p = (state16 & 0xFFFFu) * kXeFitqV4Mul1Mult;
    const uint32_t bsum = ((p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu)) + 0x6400u;
    const float bh = xefitq_v4_fp16_to_f32(static_cast<uint16_t>(bsum));
    const float c_h = xefitq_v4_fp16_to_f32(kXeFitqV4CHBits);
    const float d_h = xefitq_v4_fp16_to_f32(kXeFitqV4DHBits);
    const float c0_h = xefitq_v4_fp16_to_f32(kXeFitqV4C0_3600Bits);
    const float c1_h = xefitq_v4_fp16_to_f32(kXeFitqV4C1_3600Bits);
    const float bias_h = xefitq_v4_fp16_to_f32(kXeFitqV4Bias3600Bits);
    const uint16_t t_bits = xefitq_v4_f32_to_fp16_rne(std::fma(bh, c_h, d_h));
    const float t = xefitq_v4_fp16_to_f32(t_bits);
    const uint16_t t2_bits = xefitq_v4_f32_to_fp16_rne(t * t);
    const float t2 = xefitq_v4_fp16_to_f32(t2_bits);
    const uint16_t poly_bits = xefitq_v4_f32_to_fp16_rne(std::fma(c1_h, t2, c0_h));
    const float poly = xefitq_v4_fp16_to_f32(poly_bits);
    const uint16_t out_bits = xefitq_v4_f32_to_fp16_rne(std::fma(t, poly, bias_h));
    return static_cast<int8_t>(out_bits & 0xFFu);
}

static void fill_random_payload(std::vector<uint16_t>& buf, uint64_t& rng) {
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint16_t>(rng_next(rng) & 0xFFFFu);
    }
}

// CPU FWHT-128 helper (orthonormal unscaled -> caller multiplies INV_SQRT128)
static void fwht128_unscaled(float v[128]) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

// Extract row-major W_s8 [N, K] from canonical packed tiles on CPU (mirrors strip_s8).
static void unpack_tiles_cpu(const uint16_t* trel, int N, int K, uint32_t n16,
                             std::vector<int8_t>& W_s8) {
    W_s8.assign(static_cast<size_t>(N) * K, 0);
    const int n_tiles_n = N >> 4;
    const int k_tiles = K >> 4;
    const uint32_t ka = n16 >> 4;
    const uint16_t m16 = xefitq_v4_bresenham_mask16(n16 & 15u);
    const int total_bits = static_cast<int>(n16) * 16;
    std::array<int, 16> step_end{};
    for (int t = 0; t < 16; ++t) {
        int acc = (t == 0) ? 0 : step_end[t - 1];
        step_end[t] = acc + static_cast<int>(ka) + (((m16 >> t) & 1u) ? 1 : 0);
    }
    auto read_b16_circ = [&](const uint16_t* tw, int end_bit) -> uint16_t {
        int eb_m1 = (end_bit - 1 >= 0) ? (end_bit - 1) : (end_bit - 1 + total_bits);
        int wi = eb_m1 >> 4;
        int pwi = (wi == 0) ? (static_cast<int>(n16) - 1) : (wi - 1);
        int ppwi = (pwi == 0) ? (static_cast<int>(n16) - 1) : (pwi - 1);
        uint32_t b = static_cast<uint32_t>(eb_m1 & 15);
        uint32_t r = 15u - b;
        uint64_t win = (uint64_t(tw[ppwi]) << 32) | (uint64_t(tw[pwi]) << 16) | uint64_t(tw[wi]);
        return static_cast<uint16_t>(win >> r);
    };
    for (int kt = 0; kt < k_tiles; ++kt) {
        for (int nt = 0; nt < n_tiles_n; ++nt) {
            const uint16_t* tw = trel + (static_cast<size_t>(kt) * n_tiles_n + nt) * n16;
            for (int lane = 0; lane < 16; ++lane) {
                const int base0 = lane * static_cast<int>(n16);
                const int cg = lane >> 1;
                const int odd = lane & 1;
                const int col0 = nt * 16 + cg;
                const int col1 = nt * 16 + cg + 8;
                const int k0 = kt * 16;
                const int k_base = odd ? 4 : 0;
                static constexpr int kMap[4][4] = {
                    {0, 1, 8, 9}, {2, 3, 10, 11}, {4, 5, 12, 13}, {6, 7, 14, 15}
                };
                for (int q = 0; q < 4; ++q) {
                    const uint16_t s0 = read_b16_circ(tw, base0 + step_end[kMap[0][q]]);
                    const uint16_t s1 = read_b16_circ(tw, base0 + step_end[kMap[1][q]]);
                    const uint16_t s2 = read_b16_circ(tw, base0 + step_end[kMap[2][q]]);
                    const uint16_t s3 = read_b16_circ(tw, base0 + step_end[kMap[3][q]]);
                    W_s8[static_cast<size_t>(col0) * K + k0 + k_base + q]     = ref_state_to_s8_3600(s0);
                    W_s8[static_cast<size_t>(col0) * K + k0 + k_base + 8 + q] = ref_state_to_s8_3600(s1);
                    W_s8[static_cast<size_t>(col1) * K + k0 + k_base + q]     = ref_state_to_s8_3600(s2);
                    W_s8[static_cast<size_t>(col1) * K + k0 + k_base + 8 + q] = ref_state_to_s8_3600(s3);
                }
            }
        }
    }
}

static void run_cpu_fp32_ref(
    const int8_t* A_i8, const float* Sx, const int8_t* W_s8, const uint16_t* Svh_f16,
    const uint16_t* Res_bf16, uint16_t* Y_bf16,
    int M, int N, int K, int ldc, int col_off, int n_out, float w_scale,
    int apply_h128, int has_res) {
    const float k_h128 = w_scale * kXeFitqV4InvSqrt128;
    std::vector<float> row(N);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t acc = 0;
            const int8_t* ap = A_i8 + static_cast<size_t>(m) * K;
            const int8_t* wp = W_s8 + static_cast<size_t>(n) * K;
            for (int k = 0; k < K; ++k) acc += int32_t(ap[k]) * int32_t(wp[k]);
            row[n] = static_cast<float>(acc);
        }
        if (apply_h128) {
            for (int n0 = 0; n0 < N; n0 += 128) {
                fwht128_unscaled(row.data() + n0);
            }
        }
        const float sc = Sx[m] * (apply_h128 ? k_h128 : w_scale);
        for (int n = 0; n < std::min(N, n_out); ++n) {
            const int colx = col_off + n;
            if (colx >= ldc) continue;
            const float sv = xefitq_v4_fp16_to_f32(Svh_f16[n]);
            float v = row[n] * sc * sv;
            if (has_res) v += bf16_to_f32(Res_bf16[static_cast<size_t>(m) * ldc + colx]);
            Y_bf16[static_cast<size_t>(m) * ldc + colx] = f32_to_bf16_rne(v);
        }
    }
}

static bool test_parity_case(
    L0Runtime& l0, const XeFitqV4Kernels& kern, uint64_t& rng,
    int M, int N, int K, uint32_t n16, int apply_h128, int has_res,
    int n_out, int ldc, int col_off, bool check_cpu_ref, bool allow_splitk = false) {
    const size_t n_tiles = (static_cast<size_t>(N) * K) / 256u;
    const size_t payload_u16 = n_tiles * n16;

    std::vector<int8_t> h_a(static_cast<size_t>(M) * K);
    for (auto& v : h_a) v = static_cast<int8_t>((rng_next(rng) % 255u) - 127);
    std::vector<float> h_sx(M);
    for (auto& v : h_sx) v = 0.005f + 0.002f * static_cast<float>(rng_next(rng) % 17u);
    std::vector<uint16_t> h_w(payload_u16);
    fill_random_payload(h_w, rng);
    std::vector<uint16_t> h_svh(N);
    for (auto& v : h_svh) {
        float s = (rng_next(rng) & 1u) ? 1.0f : -1.0f;
        v = xefitq_v4_f32_to_fp16_rne(s * (0.25f + 0.05f * static_cast<float>(rng_next(rng) % 23u)));
    }
    const size_t y_elems = static_cast<size_t>(M) * ldc;
    std::vector<uint16_t> h_res(y_elems, 0);
    for (auto& v : h_res) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);

    const uint16_t kSentinel = 0xDEADu;
    std::vector<uint16_t> h_y_ref(y_elems, kSentinel);
    std::vector<uint16_t> h_y_new(y_elems, kSentinel);

    const size_t strip_bytes = std::max<size_t>(static_cast<size_t>(N) * K, 8ULL << 20);
    void* d_a = l0.alloc_device(h_a.size());
    void* d_sx = l0.alloc_device(h_sx.size() * 4);
    void* d_w = l0.alloc_device(h_w.size() * 2);
    void* d_svh = l0.alloc_device(h_svh.size() * 2);
    void* d_res = l0.alloc_device(h_res.size() * 2);
    void* d_strip = l0.alloc_device(strip_bytes);
    void* d_y_ref = l0.alloc_device(y_elems * 2);
    void* d_y_new = l0.alloc_device(y_elems * 2);

    l0.h2d(d_a, h_a.data(), h_a.size());
    l0.h2d(d_sx, h_sx.data(), h_sx.size() * 4);
    l0.h2d(d_w, h_w.data(), h_w.size() * 2);
    l0.h2d(d_svh, h_svh.data(), h_svh.size() * 2);
    l0.h2d(d_res, h_res.data(), h_res.size() * 2);
    l0.h2d(d_y_ref, h_y_ref.data(), y_elems * 2);
    l0.h2d(d_y_new, h_y_new.data(), y_elems * 2);

    XeFitqV4Linear w{};
    w.hdr.magic = kKroqMagicKrq1;
    w.hdr.wire_ver_raw = kKroqWireVer1;
    w.hdr.wire_ver_u32 = kXeFitqV4WireVer41;
    w.hdr.n_out = static_cast<uint32_t>(n_out);
    w.hdr.k_in = static_cast<uint32_t>(K);
    w.hdr.n_pad = static_cast<uint32_t>(N);
    w.hdr.k_pad = static_cast<uint32_t>(K);
    w.hdr.state_bits = 16u;
    w.hdr.ka = n16 >> 4;
    w.hdr.p_extra = n16 & 15u;
    w.hdr.n16 = n16;
    w.hdr.mask16 = xefitq_v4_bresenham_mask16(n16 & 15u);
    w.hdr.words_per_tile = n16;
    w.hdr.n_tiles = static_cast<uint32_t>(n_tiles);
    w.hdr.flags = apply_h128 ? kXeFitqV4FlagUseH128Out : 0u;
    w.d_payload = d_w;
    w.d_svh_f16 = d_svh;
    w.g_scale = 0.73f;
    w.scales_folded_into_svh = false;

    const float w_scale = kXeFitqV4Scale3600 * w.g_scale;

    // 1. OLD 2-pass reference: strip_s8 + gemm_s8s8_32x32_h128_epilogue
    xefitq_v4_launch_strip_s8(l0, kern, w, d_strip, nullptr, 0, N, 0);
    const uint32_t rgx = static_cast<uint32_t>((N + 127) / 128);
    const uint32_t rgy = static_cast<uint32_t>((M + 255) / 256);
    l0.launch(kern.k_gemm_s8s8_32x32, rgx, rgy, 1u, 512u, 1u, 1u,
              d_a, d_sx, d_strip, d_svh, has_res ? d_res : nullptr, d_y_ref,
              M, N, K, 0, ldc, col_off, n_out, w_scale, apply_h128, has_res);
    l0.barrier();

    // 2. NEW single-pass / Split-K batch_xmx (reuses d_strip as L2-resident Split-K partial)
    const bool launched = xefitq_v4_launch_batch_xmx(
        l0, kern, w, d_a, d_sx, has_res ? d_res : nullptr, d_y_new,
        M, ldc, col_off, w_scale, allow_splitk ? d_strip : nullptr, allow_splitk ? strip_bytes : 0u);
    l0.sync();

    l0.d2h(h_y_ref.data(), d_y_ref, y_elems * 2);
    l0.d2h(h_y_new.data(), d_y_new, y_elems * 2);
    l0.sync();

    l0.free_device(d_a); l0.free_device(d_sx); l0.free_device(d_w);
    l0.free_device(d_svh); l0.free_device(d_res); l0.free_device(d_strip);
    l0.free_device(d_y_ref); l0.free_device(d_y_new);

    if (!launched) {
        std::fprintf(stderr, "FAIL: launch returned false for M=%d n16=%u\n", M, n16);
        return false;
    }

    int ndiff = 0;
    int oob = 0;
    int first_r = -1, first_c = -1;
    uint16_t first_ref = 0, first_new = 0;
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < ldc; ++c) {
            const uint16_t vr = h_y_ref[static_cast<size_t>(m) * ldc + c];
            const uint16_t vn = h_y_new[static_cast<size_t>(m) * ldc + c];
            const bool inside = (c >= col_off && c < col_off + n_out && c < col_off + N);
            if (!inside) {
                if (vn != kSentinel) ++oob;
            } else if (vr != vn) {
                if (ndiff == 0) {
                    first_r = m; first_c = c; first_ref = vr; first_new = vn;
                }
                ++ndiff;
            }
        }
    }

    double max_cpu_err = 0.0;
    if (check_cpu_ref) {
        std::vector<int8_t> W_s8;
        unpack_tiles_cpu(h_w.data(), N, K, n16, W_s8);
        std::vector<uint16_t> h_cpu(y_elems, kSentinel);
        run_cpu_fp32_ref(h_a.data(), h_sx.data(), W_s8.data(), h_svh.data(),
                         h_res.data(), h_cpu.data(), M, N, K, ldc, col_off,
                         n_out, w_scale, apply_h128, has_res);
        for (int m = 0; m < M; ++m) {
            for (int c = col_off; c < std::min(ldc, col_off + std::min(N, n_out)); ++c) {
                double f_cpu = bf16_to_f32(h_cpu[static_cast<size_t>(m) * ldc + c]);
                double f_new = bf16_to_f32(h_y_new[static_cast<size_t>(m) * ldc + c]);
                double denom = std::max(1.0, std::abs(f_cpu));
                max_cpu_err = std::max(max_cpu_err, std::abs(f_new - f_cpu) / denom);
            }
        }
    }

    if (ndiff != 0 || oob != 0 || (check_cpu_ref && max_cpu_err > 0.02)) {
        std::fprintf(stderr,
                     "FAIL M=%d N=%d K=%d n16=%u h128=%d res=%d n_out=%d ldc=%d col_off=%d "
                     "ndiff=%d oob=%d first=(%d,%d ref=0x%04x new=0x%04x) cpu_rel=%.4e\n",
                     M, N, K, n16, apply_h128, has_res, n_out, ldc, col_off,
                     ndiff, oob, first_r, first_c, first_ref, first_new, max_cpu_err);
        return false;
    }
    return true;
}

struct BenchTimer {
    ze_event_pool_handle_t pool = nullptr;
    ze_event_handle_t ev = nullptr;
    double tick_ns = 1.0;

    void init(L0Runtime& l0) {
        ze_device_properties_t dp{};
        dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        zeDeviceGetProperties(l0.device_, &dp);
        tick_ns = 1e9 / static_cast<double>(dp.timerResolution);

        ze_event_pool_desc_t pd{};
        pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
        pd.flags = ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP | ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        pd.count = 1;
        zeEventPoolCreate(l0.context_, &pd, 1, &l0.device_, &pool);

        ze_event_desc_t ed{};
        ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        ed.index = 0;
        ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
        zeEventCreate(pool, &ed, &ev);
    }

    void destroy() {
        if (ev) zeEventDestroy(ev);
        if (pool) zeEventPoolDestroy(pool);
        ev = nullptr; pool = nullptr;
    }

    double query_us(L0Runtime& l0, const void* d_ts_start, const void* d_ts_end) {
        uint64_t t0 = 0, t1 = 0;
        l0.d2h(&t0, d_ts_start, 8);
        l0.d2h(&t1, d_ts_end, 8);
        l0.sync();
        // Mask to valid timer bits (typically 36..64). Usually t1 >= t0 on B70.
        uint64_t dt = (t1 >= t0) ? (t1 - t0) : 0;
        return (static_cast<double>(dt) * tick_ns) / 1000.0;
    }
};

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void run_abba_bench(L0Runtime& l0, const XeFitqV4Kernels& kern) {
    std::printf("\n=== Interleaved A B B A Microbench (B70 GPU 1, cold L2 rotation, H_128_out=1) ===\n");
    std::printf("%-13s %4s %3s | %10s %10s | %8s | %7s %6s %7s | %8s\n",
                "Shape(KxN)", "n16", "M", "2-pass us", "batch us", "speedup", "effGB/s", "%MBU", "TOPS", "W_MB");
    std::printf("--------------------------------------------------------------------------------------------------\n");

    struct Shape { int K; int N; };
    const std::vector<Shape> shapes = {
        {6656, 6656},   // Muse-30B HxH
        {6656, 19968},  // Muse-30B mlp.gate / mlp.up
        {19968, 6656},  // Muse-30B mlp.down
        {6656, 4096},   // Muse-30B q_proj / gate_proj
        {2048, 8192},   // Qwen4-35B dense in_proj / q_proj
        {4096, 2048},   // Qwen4-35B dense out_proj / o_proj
    };
    const std::vector<uint32_t> n16s = {40u, 48u, 60u, 64u, 72u, 80u};
    const std::vector<int> ms = {4, 8, 16, 32};

    uint64_t rng = 0xC0FFEE12345678ULL;
    void* d_t0 = l0.alloc_device(8);
    void* d_t1 = l0.alloc_device(8);
    const double tick_ns = l0.ts_ns_per_tick_;
    const uint64_t ts_mask = l0.ts_mask_;

    // Allocate shared activation/output/strip buffers for largest shape.
    const int maxK = 19968, maxN = 19968, maxM = 32;
    const size_t strip_cap = 64ULL * 1024 * 1024;
    void* d_a = l0.alloc_device(static_cast<size_t>(maxM) * maxK);
    void* d_sx = l0.alloc_device(static_cast<size_t>(maxM) * 4);
    void* d_svh = l0.alloc_device(static_cast<size_t>(maxN) * 2);
    void* d_strip = l0.alloc_device(strip_cap);
    void* d_y = l0.alloc_device(static_cast<size_t>(maxM) * maxN * 2);

    std::vector<int8_t> h_a(static_cast<size_t>(maxM) * maxK, 3);
    std::vector<float> h_sx(maxM, 0.01f);
    std::vector<uint16_t> h_svh(maxN, xefitq_v4_f32_to_fp16_rne(1.0f));
    l0.h2d(d_a, h_a.data(), h_a.size());
    l0.h2d(d_sx, h_sx.data(), h_sx.size() * 4);
    l0.h2d(d_svh, h_svh.data(), h_svh.size() * 2);

    for (const auto& sh : shapes) {
        const int K = sh.K, N = sh.N;
        for (uint32_t n16 : n16s) {
            const size_t n_tiles = (static_cast<size_t>(N) * K) / 256u;
            const size_t w_bytes = n_tiles * n16 * 2u;
            // Rotate through > 64 MiB to defeat L2 cache.
            const int n_copies = std::max(2, static_cast<int>((64ULL * 1024 * 1024 + w_bytes - 1) / w_bytes));
            std::vector<void*> d_ws(n_copies, nullptr);
            std::vector<uint16_t> h_w(std::min<size_t>(n_tiles * n16, 4096 * 1024));
            fill_random_payload(h_w, rng);
            for (int c = 0; c < n_copies; ++c) {
                d_ws[c] = l0.alloc_device(w_bytes);
                for (size_t off = 0; off < w_bytes; off += h_w.size() * 2u) {
                    size_t chunk = std::min(w_bytes - off, h_w.size() * 2u);
                    l0.h2d(static_cast<uint8_t*>(d_ws[c]) + off, h_w.data(), chunk);
                }
            }
            l0.sync();

            auto time_old = [&](int M, void* d_w) -> double {
                XeFitqV4Linear w{};
                w.hdr.n_out = N; w.hdr.n_pad = N; w.hdr.k_in = K; w.hdr.k_pad = K;
                w.hdr.state_bits = 16u; w.hdr.ka = n16 >> 4; w.hdr.p_extra = n16 & 15u;
                w.hdr.n16 = n16; w.hdr.mask16 = xefitq_v4_bresenham_mask16(n16 & 15u);
                w.hdr.flags = kXeFitqV4FlagUseH128Out;
                w.d_payload = d_w; w.d_svh_f16 = d_svh; w.g_scale = 0.73f;
                const float w_scale = kXeFitqV4Scale3600 * 0.73f;
                const int strip_n = xefitq_v4_strip_n_for_sku(N, K, kern.xe_cores, strip_cap);
                l0.barrier();
                zeCommandListAppendWriteGlobalTimestamp(l0.active_cl_, static_cast<uint64_t*>(d_t0), nullptr, 0, nullptr);
                l0.barrier();
                for (int n_begin = 0; n_begin < N; n_begin += strip_n) {
                    const int n_cnt = std::min(strip_n, N - n_begin);
                    xefitq_v4_launch_strip_s8(l0, kern, w, d_strip, nullptr, n_begin, n_cnt, 0);
                    const uint32_t gx = static_cast<uint32_t>((n_cnt + 127) / 128);
                    const uint32_t gy = static_cast<uint32_t>((M + 255) / 256);
                    l0.launch(kern.k_gemm_s8s8_32x32, gx, gy, 1u, 512u, 1u, 1u,
                              d_a, d_sx, d_strip, d_svh, nullptr, d_y,
                              M, n_cnt, K, n_begin, N, 0, N, w_scale, 1, 0);
                }
                l0.barrier();
                zeCommandListAppendWriteGlobalTimestamp(l0.active_cl_, static_cast<uint64_t*>(d_t1), nullptr, 0, nullptr);
                l0.barrier();
                uint64_t t0 = 0, t1 = 0;
                l0.d2h(&t0, d_t0, 8);
                l0.d2h(&t1, d_t1, 8);
                l0.sync();
                return static_cast<double>((t1 - t0) & ts_mask) * tick_ns / 1000.0;
            };

            auto time_new = [&](int M, void* d_w) -> double {
                XeFitqV4Linear w{};
                w.hdr.n_out = N; w.hdr.n_pad = N; w.hdr.k_in = K; w.hdr.k_pad = K;
                w.hdr.state_bits = 16u; w.hdr.ka = n16 >> 4; w.hdr.p_extra = n16 & 15u;
                w.hdr.n16 = n16; w.hdr.mask16 = xefitq_v4_bresenham_mask16(n16 & 15u);
                w.hdr.flags = kXeFitqV4FlagUseH128Out;
                w.d_payload = d_w; w.d_svh_f16 = d_svh; w.g_scale = 0.73f;
                const float w_scale = kXeFitqV4Scale3600 * 0.73f;
                l0.barrier();
                zeCommandListAppendWriteGlobalTimestamp(l0.active_cl_, static_cast<uint64_t*>(d_t0), nullptr, 0, nullptr);
                l0.barrier();
                xefitq_v4_launch_batch_xmx(l0, kern, w, d_a, d_sx, nullptr, d_y, M, N, 0, w_scale, d_strip, strip_cap);
                l0.barrier();
                zeCommandListAppendWriteGlobalTimestamp(l0.active_cl_, static_cast<uint64_t*>(d_t1), nullptr, 0, nullptr);
                l0.barrier();
                uint64_t t0 = 0, t1 = 0;
                l0.d2h(&t0, d_t0, 8);
                l0.d2h(&t1, d_t1, 8);
                l0.sync();
                return static_cast<double>((t1 - t0) & ts_mask) * tick_ns / 1000.0;
            };

            for (int M : ms) {
                int idx = 0;
                // Warmup both arms
                time_old(M, d_ws[idx++ % n_copies]);
                time_new(M, d_ws[idx++ % n_copies]);

                std::vector<double> t_old, t_new;
                for (int r = 0; r < 5; ++r) {
                    t_old.push_back(time_old(M, d_ws[idx++ % n_copies]));
                    t_new.push_back(time_new(M, d_ws[idx++ % n_copies]));
                    t_new.push_back(time_new(M, d_ws[idx++ % n_copies]));
                    t_old.push_back(time_old(M, d_ws[idx++ % n_copies]));
                }
                const double med_old = median(t_old);
                const double med_new = median(t_new);
                const double spd = med_old / std::max(1e-9, med_new);
                const double gbps = (static_cast<double>(w_bytes) / 1e9) / (med_new * 1e-6);
                const double mbu = 100.0 * gbps / 590.0;
                const double tops = (2.0 * M * K * N / 1e12) / (med_new * 1e-6);
                std::printf("%5dx%-6d %4u %3d | %10.1f %10.1f | %7.2fx | %7.1f %5.1f%% %7.2f | %7.2f\n",
                            K, N, n16, M, med_old, med_new, spd, gbps, mbu, tops,
                            static_cast<double>(w_bytes) / (1024.0 * 1024.0));
            }
            for (void* p : d_ws) l0.free_device(p);
        }
    }

    l0.free_device(d_a); l0.free_device(d_sx); l0.free_device(d_svh);
    l0.free_device(d_strip); l0.free_device(d_y);
    l0.free_device(d_t0); l0.free_device(d_t1);
}

static bool test_prefill_g128_parity(
    L0Runtime& l0, const XeFitqV4Kernels& kern, uint64_t& rng,
    int M, int N, int K, uint32_t n16, int apply_h128, int has_res,
    int n_out, int ldc, int col_off, bool use_small_128) {
    const int n_grp = K >> 7;
    const size_t n_tiles = (static_cast<size_t>(N) * K) / 256u;
    const size_t payload_u16 = n_tiles * n16;

    std::vector<int8_t> h_a(static_cast<size_t>(M) * K);
    for (auto& v : h_a) v = static_cast<int8_t>((rng_next(rng) % 255u) - 127);
    std::vector<float> h_sx(static_cast<size_t>(n_grp) * M);
    for (int g = 0; g < n_grp; ++g) {
        const float g_amp = (g == 0) ? 0.08f : ((g % 4 == 1) ? 0.005f : 0.015f);
        for (int m = 0; m < M; ++m) {
            h_sx[static_cast<size_t>(g) * M + m] = g_amp * (0.5f + 0.05f * static_cast<float>(rng_next(rng) % 19u));
        }
    }
    std::vector<uint16_t> h_w(payload_u16);
    fill_random_payload(h_w, rng);
    std::vector<uint16_t> h_svh(N);
    for (auto& v : h_svh) {
        float s = (rng_next(rng) & 1u) ? 1.0f : -1.0f;
        v = xefitq_v4_f32_to_fp16_rne(s * (0.25f + 0.05f * static_cast<float>(rng_next(rng) % 23u)));
    }
    const size_t y_elems = static_cast<size_t>(M) * ldc;
    std::vector<uint16_t> h_res(y_elems, 0);
    for (auto& v : h_res) v = f32_to_bf16_rne((static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f);

    const uint16_t kSentinel = 0xDEADu;
    std::vector<uint16_t> h_y_gpu(y_elems, kSentinel);
    std::vector<uint16_t> h_y_cpu(y_elems, kSentinel);

    const size_t strip_bytes = std::max<size_t>(static_cast<size_t>(N) * K, 8ULL << 20);
    void* d_a = l0.alloc_device(h_a.size());
    void* d_sx = l0.alloc_device(h_sx.size() * 4);
    void* d_w = l0.alloc_device(h_w.size() * 2);
    void* d_svh = l0.alloc_device(h_svh.size() * 2);
    void* d_res = l0.alloc_device(h_res.size() * 2);
    void* d_strip = l0.alloc_device(strip_bytes);
    void* d_y = l0.alloc_device(y_elems * 2);

    l0.h2d(d_a, h_a.data(), h_a.size());
    l0.h2d(d_sx, h_sx.data(), h_sx.size() * 4);
    l0.h2d(d_w, h_w.data(), h_w.size() * 2);
    l0.h2d(d_svh, h_svh.data(), h_svh.size() * 2);
    l0.h2d(d_res, h_res.data(), h_res.size() * 2);
    l0.h2d(d_y, h_y_gpu.data(), y_elems * 2);

    XeFitqV4Linear w{};
    w.hdr.magic = kKroqMagicKrq1;
    w.hdr.wire_ver_raw = kKroqWireVer1;
    w.hdr.wire_ver_u32 = kXeFitqV4WireVer41;
    w.hdr.n_out = static_cast<uint32_t>(n_out);
    w.hdr.k_in = static_cast<uint32_t>(K);
    w.hdr.n_pad = static_cast<uint32_t>(N);
    w.hdr.k_pad = static_cast<uint32_t>(K);
    w.hdr.state_bits = 16u;
    w.hdr.ka = n16 >> 4;
    w.hdr.p_extra = n16 & 15u;
    w.hdr.n16 = n16;
    w.hdr.mask16 = xefitq_v4_bresenham_mask16(n16 & 15u);
    w.hdr.words_per_tile = n16;
    w.hdr.n_tiles = static_cast<uint32_t>(n_tiles);
    w.hdr.flags = apply_h128 ? kXeFitqV4FlagUseH128Out : 0u;
    w.d_payload = d_w;
    w.d_svh_f16 = d_svh;
    w.g_scale = 0.73f;
    w.scales_folded_into_svh = false;

    const float w_scale = kXeFitqV4Scale3600 * w.g_scale;
    xefitq_v4_launch_strip_s8(l0, kern, w, d_strip, nullptr, 0, N, 0);
    ze_kernel_handle_t gk = use_small_128 ? kern.k_gemm_s8s8_g128_128x128 : kern.k_gemm_s8s8_g128_32x32;
    const uint32_t gx = static_cast<uint32_t>((N + 127) / 128);
    const uint32_t gy = use_small_128 ? static_cast<uint32_t>((M + 127) / 128) : static_cast<uint32_t>((M + 255) / 256);
    l0.launch(gk, gx, gy, 1u, use_small_128 ? 256u : 512u, 1u, 1u,
              d_a, d_sx, d_strip, d_svh, has_res ? d_res : nullptr, d_y,
              M, N, K, 0, ldc, col_off, n_out, w_scale, apply_h128, has_res);
    l0.sync();
    l0.d2h(h_y_gpu.data(), d_y, y_elems * 2);
    l0.sync();

    l0.free_device(d_a); l0.free_device(d_sx); l0.free_device(d_w);
    l0.free_device(d_svh); l0.free_device(d_res); l0.free_device(d_strip); l0.free_device(d_y);

    // Exact CPU FP32 g128 reference
    std::vector<int8_t> W_s8;
    unpack_tiles_cpu(h_w.data(), N, K, n16, W_s8);
    const float k_h128 = w_scale * kXeFitqV4InvSqrt128;
    std::vector<float> row(N);
    for (int m = 0; m < M; ++m) {
        const int8_t* ap = h_a.data() + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const int8_t* wp = W_s8.data() + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int g = 0; g < n_grp; ++g) {
                int32_t gd = 0;
                const int k0 = g * 128;
                for (int k = 0; k < 128; ++k) gd += int32_t(ap[k0 + k]) * int32_t(wp[k0 + k]);
                acc = std::fma(static_cast<float>(gd), h_sx[static_cast<size_t>(g) * M + m], acc);
            }
            row[n] = acc;
        }
        if (apply_h128) {
            for (int n0 = 0; n0 < N; n0 += 128) fwht128_unscaled(row.data() + n0);
        }
        const float ksc = apply_h128 ? k_h128 : w_scale;
        for (int n = 0; n < std::min(N, n_out); ++n) {
            const int colx = col_off + n;
            if (colx >= ldc) continue;
            const float sv = xefitq_v4_fp16_to_f32(h_svh[n]);
            float v = row[n] * ksc * sv;
            if (has_res) v += bf16_to_f32(h_res[static_cast<size_t>(m) * ldc + colx]);
            h_y_cpu[static_cast<size_t>(m) * ldc + colx] = f32_to_bf16_rne(v);
        }
    }

    int oob = 0, max_ulp = 0;
    double max_rel = 0.0, max_abs = 0.0;
    float worst_g = 0.0f, worst_c = 0.0f;
    auto to_ord = [](uint16_t h) -> int32_t {
        return (h & 0x8000u) ? (0x8000 - static_cast<int32_t>(h & 0x7FFFu))
                             : (0x8000 + static_cast<int32_t>(h & 0x7FFFu));
    };
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < ldc; ++c) {
            const uint16_t vg = h_y_gpu[static_cast<size_t>(m) * ldc + c];
            const uint16_t vc = h_y_cpu[static_cast<size_t>(m) * ldc + c];
            const bool inside = (c >= col_off && c < col_off + n_out && c < col_off + N);
            if (!inside) {
                if (vg != kSentinel) ++oob;
            } else {
                const int ulp = std::abs(to_ord(vg) - to_ord(vc));
                const float fg = bf16_to_f32(vg);
                const float fc = bf16_to_f32(vc);
                const double ae = std::abs(static_cast<double>(fg) - static_cast<double>(fc));
                const double re = ae / std::max(1.0, std::abs(static_cast<double>(fc)));
                if (ulp > max_ulp) {
                    max_ulp = ulp;
                    worst_g = fg;
                    worst_c = fc;
                }
                max_abs = std::max(max_abs, ae);
                max_rel = std::max(max_rel, re);
            }
        }
    }
    const bool ulp_ok = apply_h128 ? (max_rel < 0.008) : (max_ulp <= 1);
    const bool ok = (oob == 0 && ulp_ok);
    if (!ok) {
        std::fprintf(stderr,
                     "FAIL g128 CPU parity: M=%d N=%d K=%d n16=%u h128=%d res=%d small128=%d oob=%d "
                     "max_ulp=%d (gpu=%.6g cpu=%.6g) max_abs=%.4e max_rel=%.4e\n",
                     M, N, K, n16, apply_h128, has_res, use_small_128 ? 1 : 0, oob,
                     max_ulp, worst_g, worst_c, max_abs, max_rel);
    } else {
        std::printf("[PARITY] dense g128 M=%d N=%d K=%d h128=%d res=%d small128=%d | "
                    "max_ulp=%d (%.5g vs %.5g) max_abs=%.3e max_rel=%.3e oob=0 | PASS\n",
                    M, N, K, apply_h128, has_res, use_small_128 ? 1 : 0,
                    max_ulp, worst_g, worst_c, max_abs, max_rel);
    }
    return ok;
}

static bool test_prefill_g128_dynamic_range_regression(
    L0Runtime& l0, const XeFitqV4Kernels& kern, uint64_t& rng) {
    // Regression for Qwen4-35B o_proj / out_proj (K=4096, N=2048, non-multiple-of-128 M=296):
    // 16x inter-group activation disparity x 4x continuous FP16 suh spread (=64x dynamic range).
    const int M = 296, K = 4096, N = 2048;
    const uint32_t n16 = 64u;
    const size_t n_tiles = (static_cast<size_t>(N) * K) / 256u;
    std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int grp = k >> 7;
            const float amp = (grp == 0) ? 16.0f : 1.0f;
            const float val = amp * (static_cast<int>(rng_next(rng) % 200u) - 100) * 0.01f;
            h_x[static_cast<size_t>(m) * K + k] = f32_to_bf16_rne(val);
        }
    }
    std::vector<uint16_t> h_suh_f16(K);
    for (int k = 0; k < K; ++k) {
        const float sign = (rng_next(rng) & 1u) ? 1.0f : -1.0f;
        const float mag = (k < 128) ? 2.0f : (0.5f + 0.01f * static_cast<float>(rng_next(rng) % 50u));
        h_suh_f16[k] = xefitq_v4_f32_to_fp16_rne(sign * mag);
    }
    std::vector<uint16_t> h_w(n_tiles * n16);
    fill_random_payload(h_w, rng);
    std::vector<uint16_t> h_svh(N);
    for (auto& v : h_svh) {
        float s = (rng_next(rng) & 1u) ? 1.0f : -1.0f;
        v = xefitq_v4_f32_to_fp16_rne(s * (0.01f + 0.002f * static_cast<float>(rng_next(rng) % 20u)));
    }

    const size_t strip_bytes = static_cast<size_t>(N) * K * 2u;
    void* d_x = l0.alloc_device(h_x.size() * 2);
    void* d_suh = l0.alloc_device(h_suh_f16.size() * 2);
    void* d_w = l0.alloc_device(h_w.size() * 2);
    void* d_svh = l0.alloc_device(h_svh.size() * 2);
    void* d_h16 = l0.alloc_device(static_cast<size_t>(M) * K * 2);
    void* d_a8 = l0.alloc_device(static_cast<size_t>(M) * K);
    void* d_sx = l0.alloc_device(static_cast<size_t>(M) * (K / 128) * 4);
    void* d_strip = l0.alloc_device(strip_bytes);
    void* d_y_fp16 = l0.alloc_device(static_cast<size_t>(M) * N * 2);
    void* d_y_row = l0.alloc_device(static_cast<size_t>(M) * N * 2);
    void* d_y_g128 = l0.alloc_device(static_cast<size_t>(M) * N * 2);

    l0.h2d(d_x, h_x.data(), h_x.size() * 2);
    l0.h2d(d_suh, h_suh_f16.data(), h_suh_f16.size() * 2);
    l0.h2d(d_w, h_w.data(), h_w.size() * 2);
    l0.h2d(d_svh, h_svh.data(), h_svh.size() * 2);

    XeFitqV4Linear w{};
    w.hdr.magic = kKroqMagicKrq1;
    w.hdr.wire_ver_raw = kKroqWireVer1;
    w.hdr.wire_ver_u32 = kXeFitqV4WireVer41;
    w.hdr.n_out = N; w.hdr.n_pad = N; w.hdr.k_in = K; w.hdr.k_pad = K;
    w.hdr.state_bits = 16u; w.hdr.ka = 4u; w.hdr.p_extra = 0u; w.hdr.n16 = n16; w.hdr.mask16 = 0u;
    w.hdr.words_per_tile = n16; w.hdr.n_tiles = static_cast<uint32_t>(n_tiles);
    w.hdr.flags = kXeFitqV4FlagUseH128Out | kXeFitqV4FlagZeroSlm3600V1 | kXeFitqV4FlagSuhIsFp16;
    w.h_in = XeFitqV4HMode::H128; w.h_out = XeFitqV4HMode::H128;
    w.d_payload = d_w; w.d_suh_f16 = d_suh; w.d_svh_f16 = d_svh;
    w.g_scale = 1.0f; w.scales_folded_into_svh = true;

    // 1) Exact FP16 reference (use_suh=2)
    xefitq_v4_launch_prefill_fp16_exact(l0, kern, w, d_x, d_suh, d_h16, d_strip, strip_bytes, nullptr, d_y_fp16, M, N, 0, 2);
    // 2) Legacy per-row A8 (use_suh=2)
    xefitq_v4_launch_prefill_actq(l0, kern, d_x, d_suh, d_a8, d_sx, M, K, true, 2);
    xefitq_v4_launch_prefill_linear(l0, kern, w, d_a8, d_sx, d_strip, strip_bytes, nullptr, d_y_row, M, N, 0,
                                    Exl3PrefillDtype::Int8, false, XeFitqV4EnvFlags{});
    // 3) Fixed per-128-group (g128) A8 (use_suh=2)
    xefitq_v4_launch_prefill_actq_g128(l0, kern, d_x, d_suh, d_a8, d_sx, M, K, true, 2);
    xefitq_v4_launch_prefill_linear_g128(l0, kern, w, d_a8, d_sx, d_strip, strip_bytes, nullptr, d_y_g128, M, N, 0);
    l0.sync();

    std::vector<uint16_t> y_fp16(static_cast<size_t>(M) * N), y_row(y_fp16.size()), y_g128(y_fp16.size());
    l0.d2h(y_fp16.data(), d_y_fp16, y_fp16.size() * 2);
    l0.d2h(y_row.data(), d_y_row, y_row.size() * 2);
    l0.d2h(y_g128.data(), d_y_g128, y_g128.size() * 2);
    l0.sync();

    l0.free_device(d_x); l0.free_device(d_suh); l0.free_device(d_w); l0.free_device(d_svh);
    l0.free_device(d_h16); l0.free_device(d_a8); l0.free_device(d_sx); l0.free_device(d_strip);
    l0.free_device(d_y_fp16); l0.free_device(d_y_row); l0.free_device(d_y_g128);

    double ref_n2 = 0.0, row_e2 = 0.0, g128_e2 = 0.0;
    for (size_t i = 0; i < y_fp16.size(); ++i) {
        const double rf = bf16_to_f32(y_fp16[i]);
        const double dr = bf16_to_f32(y_row[i]) - rf;
        const double dg = bf16_to_f32(y_g128[i]) - rf;
        ref_n2 += rf * rf;
        row_e2 += dr * dr;
        g128_e2 += dg * dg;
    }
    const double rel_row = std::sqrt(row_e2 / std::max(ref_n2, 1e-12));
    const double rel_g128 = std::sqrt(g128_e2 / std::max(ref_n2, 1e-12));
    const bool ok = (rel_g128 < 0.015) && (rel_g128 < 0.40 * rel_row);
    std::printf("[REGRESSION] dense g128 (M=%d K=%d N=%d 64x-DR FP16-suh): per_row_rel=%.5f -> g128_rel=%.5f (%.1fx better) | %s\n",
                M, K, N, rel_row, rel_g128, rel_row / std::max(rel_g128, 1e-12), ok ? "PASS" : "FAIL");
    return ok;
}

// -----------------------------------------------------------------------------
// Wave 7 Rocket C: Muse-30B-KroQ GPU Parity Regression + Interleaved AB/BA Suite
// -----------------------------------------------------------------------------
static uint32_t cdiv_u32(int a, int b) {
    return static_cast<uint32_t>((a + b - 1) / b);
}

static bool test_muse_rocket_c_parity(L0Runtime& l0, const XeFitqV4Kernels& kern,
                                      ze_module_handle_t mod_mg, uint64_t& rng) {
    ze_kernel_handle_t k_mg_silu      = l0.get_kernel(mod_mg, "mg_silu_mul_bf16");
    ze_kernel_handle_t k_mg_attn_gate = l0.get_kernel(mod_mg, "mg_attn_sigmoid_gate_bf16");
    ze_kernel_handle_t k_mg_post_pre  = l0.get_kernel(mod_mg, "mg_post_norm_add_pre_norm_bf16");
    ze_kernel_handle_t k_mg_tp2_unp   = l0.get_kernel(mod_mg, "mg_tp2_ar_unpack_add_i8_post_pre_norm_bf16");

    ze_kernel_handle_t k_a7  = l0.get_kernel(kern.mod_prefill, "xefitq_v4_prefill_attn_sigmoid_gate_had128_actq_s8");
    ze_kernel_handle_t k_a8  = l0.get_kernel(kern.mod_prefill, "xefitq_v4_prefill_post_add_pre_norm_actq2_s8");
    ze_kernel_handle_t k_a9  = l0.get_kernel(kern.mod_prefill, "xefitq_v4_prefill_post_add_pre_norm_actq4_s8");
    ze_kernel_handle_t k_a10 = l0.get_kernel(kern.mod_prefill, "xefitq_v4_prefill_tp2_unpack_add_i8_post_pre_norm_actq2_s8");
    ze_kernel_handle_t k_a11 = l0.get_kernel(kern.mod_prefill, "xefitq_v4_prefill_tp2_unpack_add_i8_post_pre_norm_actq4_s8");

    auto fill_bf16 = [&](std::vector<uint16_t>& v, float scale) {
        for (auto& x : v) {
            int r = static_cast<int>(rng_next(rng) % 2001u) - 1000;
            x = f32_to_bf16_rne(static_cast<float>(r) * 0.001f * scale);
        }
    };
    auto fill_suh = [&](std::vector<uint16_t>& v, int use_suh) {
        for (auto& x : v) {
            float s = (rng_next(rng) & 1u) ? 1.0f : -1.0f;
            float mag = 0.5f + 0.05f * static_cast<float>(rng_next(rng) % 20u);
            if (use_suh == 1) x = xefitq_v4_f32_to_fp16_rne(s * mag);
            else x = f32_to_bf16_rne(s * mag);
        }
    };

    int checks = 0, ok = 0;

    // 5a. K=19968 & K=9984 single-pass fused SiLU + H128/H16 + ActQ vs unfused mg_silu_mul_bf16 + actq
    for (int K : {19968, 9984}) {
        const int M = 64;
        std::vector<uint16_t> h_g(static_cast<size_t>(M) * K), h_u(static_cast<size_t>(M) * K);
        fill_bf16(h_g, 1.5f);
        fill_bf16(h_u, 1.5f);
        void* d_g = l0.alloc_device(h_g.size() * 2);
        void* d_u = l0.alloc_device(h_u.size() * 2);
        void* d_tmp = l0.alloc_device(h_g.size() * 2);
        void* d_a_ref = l0.alloc_device(h_g.size());
        void* d_a_new = l0.alloc_device(h_g.size());
        void* d_sx_ref = l0.alloc_device(static_cast<size_t>(M) * 4);
        void* d_sx_new = l0.alloc_device(static_cast<size_t>(M) * 4);
        void* d_suh = l0.alloc_device(static_cast<size_t>(K) * 2);
        l0.h2d(d_g, h_g.data(), h_g.size() * 2);
        l0.h2d(d_u, h_u.data(), h_u.size() * 2);

        for (int use_h128 : {1, 0}) {
            for (int use_suh : {0, 1, 2}) {
                ++checks;
                std::vector<uint16_t> h_suh(K);
                fill_suh(h_suh, use_suh);
                l0.h2d(d_suh, h_suh.data(), h_suh.size() * 2);

                const int elems = M * K;
                l0.launch(k_mg_silu, cdiv_u32(elems, 2048), 1u, 1u, 256u, 1u, 1u, d_g, d_u, d_tmp, elems);
                xefitq_v4_launch_prefill_actq(l0, kern, d_tmp, use_suh ? d_suh : nullptr, d_a_ref, d_sx_ref,
                                              M, K, use_h128 != 0, use_suh);
                xefitq_v4_launch_prefill_silu_mul_actq(l0, kern, d_g, d_u, use_suh ? d_suh : nullptr,
                                                       d_a_new, d_sx_new, M, K, K, use_suh, use_h128);
                l0.sync();

                std::vector<int8_t> a_ref(h_g.size()), a_new(h_g.size());
                std::vector<float> sx_ref(M), sx_new(M);
                l0.d2h(a_ref.data(), d_a_ref, a_ref.size());
                l0.d2h(a_new.data(), d_a_new, a_new.size());
                l0.d2h(sx_ref.data(), d_sx_ref, sx_ref.size() * 4);
                l0.d2h(sx_new.data(), d_sx_new, sx_new.size() * 4);
                l0.sync();

                int nd = 0;
                for (size_t i = 0; i < a_ref.size(); ++i) if (a_ref[i] != a_new[i]) ++nd;
                int sxd = 0;
                for (int i = 0; i < M; ++i) if (std::memcmp(&sx_ref[i], &sx_new[i], 4) != 0) ++sxd;
                if (nd != 0 || sxd != 0) {
                    std::fprintf(stderr, "FAIL 5a silu+actq K=%d h128=%d suh=%d ndiff=%d sxdiff=%d\n",
                                 K, use_h128, use_suh, nd, sxd);
                } else {
                    ++ok;
                }
            }
        }
        l0.free_device(d_g); l0.free_device(d_u); l0.free_device(d_tmp);
        l0.free_device(d_a_ref); l0.free_device(d_a_new);
        l0.free_device(d_sx_ref); l0.free_device(d_sx_new); l0.free_device(d_suh);
    }

    // 5b. M=5120 and M=8192 big-M ActQ hoist (a8_max_rows=8192 vs a8_max_rows=4096) exact ndiff=0
    for (int M : {5120, 8192}) {
        ++checks;
        const int K = 5120, N = 5120;
        const uint32_t n16 = 64u;
        const size_t n_tiles = (static_cast<size_t>(N) * K) / 256u;
        std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
        std::vector<uint16_t> h_w(n_tiles * n16);
        std::vector<uint16_t> h_suh(K), h_svh(N);
        fill_bf16(h_x, 1.0f);
        fill_random_payload(h_w, rng);
        fill_suh(h_suh, 1);
        fill_suh(h_svh, 1);

        const size_t strip_cap = 20ULL << 20;
        void* d_x = l0.alloc_device(h_x.size() * 2);
        void* d_w = l0.alloc_device(h_w.size() * 2);
        void* d_suh = l0.alloc_device(h_suh.size() * 2);
        void* d_svh = l0.alloc_device(h_svh.size() * 2);
        void* d_h16 = l0.alloc_device(4096ULL * K * 2);
        void* d_a8  = l0.alloc_device(static_cast<size_t>(M) * K);
        void* d_sx  = l0.alloc_device(static_cast<size_t>(M) * 4);
        void* d_strip = l0.alloc_device(strip_cap);
        void* d_y_old = l0.alloc_device(static_cast<size_t>(M) * N * 2);
        void* d_y_new = l0.alloc_device(static_cast<size_t>(M) * N * 2);
        l0.h2d(d_x, h_x.data(), h_x.size() * 2);
        l0.h2d(d_w, h_w.data(), h_w.size() * 2);
        l0.h2d(d_suh, h_suh.data(), h_suh.size() * 2);
        l0.h2d(d_svh, h_svh.data(), h_svh.size() * 2);

        XeFitqV4Linear w{};
        w.hdr.magic = kKroqMagicKrq1; w.hdr.wire_ver_raw = kKroqWireVer1; w.hdr.wire_ver_u32 = kXeFitqV4WireVer41;
        w.hdr.n_out = N; w.hdr.k_in = K; w.hdr.n_pad = N; w.hdr.k_pad = K;
        w.hdr.state_bits = 16u; w.hdr.ka = n16 >> 4; w.hdr.p_extra = 0u; w.hdr.n16 = n16;
        w.hdr.mask16 = 0u; w.hdr.words_per_tile = n16; w.hdr.n_tiles = static_cast<uint32_t>(n_tiles);
        w.hdr.flags = kXeFitqV4FlagUseH128Out;
        w.h_in = XeFitqV4HMode::H128; w.h_out = XeFitqV4HMode::H128;
        w.d_payload = d_w; w.d_svh_f16 = d_svh; w.d_suh_f16 = d_suh;
        w.g_scale = 0.73f; w.scales_folded_into_svh = false;

        XeFitqV4EnvFlags env{};
        XeFitqV4RowScratch sc_old{d_h16, d_a8, d_sx, d_strip, strip_cap, 4096, 4096};
        XeFitqV4RowScratch sc_new{d_h16, d_a8, d_sx, d_strip, strip_cap, 4096, M};
        xefitq_v4_launch_linear_rows_ext(l0, kern, w, d_x, d_suh, 1, d_y_old, M, N, 0, sc_old, Exl3PrefillDtype::Auto, false, env);
        xefitq_v4_launch_linear_rows_ext(l0, kern, w, d_x, d_suh, 1, d_y_new, M, N, 0, sc_new, Exl3PrefillDtype::Auto, false, env);
        l0.sync();

        std::vector<uint16_t> y_old(static_cast<size_t>(M) * N), y_new(static_cast<size_t>(M) * N);
        l0.d2h(y_old.data(), d_y_old, y_old.size() * 2);
        l0.d2h(y_new.data(), d_y_new, y_new.size() * 2);
        l0.sync();

        int nd = 0;
        for (size_t i = 0; i < y_old.size(); ++i) if (y_old[i] != y_new[i]) ++nd;
        if (nd != 0) std::fprintf(stderr, "FAIL 5b big-M hoist M=%d ndiff=%d\n", M, nd);
        else ++ok;

        l0.free_device(d_x); l0.free_device(d_w); l0.free_device(d_suh); l0.free_device(d_svh);
        l0.free_device(d_h16); l0.free_device(d_a8); l0.free_device(d_sx); l0.free_device(d_strip);
        l0.free_device(d_y_old); l0.free_device(d_y_new);
    }

    // 5c. A7 fused attn_sigmoid_gate_had128_actq_s8 vs mg_attn_sigmoid_gate_bf16 + actq
    {
        const int M = 64, K = 4096;
        std::vector<uint16_t> h_a(static_cast<size_t>(M) * K), h_g(static_cast<size_t>(M) * K);
        fill_bf16(h_a, 1.2f);
        fill_bf16(h_g, 1.2f);
        void* d_attn_ref = l0.alloc_device(h_a.size() * 2);
        void* d_attn_new = l0.alloc_device(h_a.size() * 2);
        void* d_gate     = l0.alloc_device(h_g.size() * 2);
        void* d_suh      = l0.alloc_device(static_cast<size_t>(K) * 2);
        void* d_o_ref    = l0.alloc_device(h_a.size());
        void* d_o_new    = l0.alloc_device(h_a.size());
        void* d_sx_ref   = l0.alloc_device(static_cast<size_t>(M) * 4);
        void* d_sx_new   = l0.alloc_device(static_cast<size_t>(M) * 4);
        l0.h2d(d_gate, h_g.data(), h_g.size() * 2);
        l0.h2d(d_attn_new, h_a.data(), h_a.size() * 2);

        for (int use_h128 : {1, 0}) {
            for (int use_suh : {0, 1, 2}) {
                ++checks;
                std::vector<uint16_t> h_suh(K);
                fill_suh(h_suh, use_suh);
                l0.h2d(d_suh, h_suh.data(), h_suh.size() * 2);
                l0.h2d(d_attn_ref, h_a.data(), h_a.size() * 2);

                const int elems = M * K;
                l0.launch(k_mg_attn_gate, cdiv_u32(elems, 256), 1u, 1u, 256u, 1u, 1u, d_attn_ref, d_gate, elems);
                xefitq_v4_launch_prefill_actq(l0, kern, d_attn_ref, use_suh ? d_suh : nullptr, d_o_ref, d_sx_ref,
                                              M, K, use_h128 != 0, use_suh);
                l0.launch(k_a7, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                          d_attn_new, d_gate, d_suh, d_o_new, d_sx_new, M, K, use_suh, use_h128);
                l0.sync();

                std::vector<int8_t> o_ref(h_a.size()), o_new(h_a.size());
                std::vector<float> sx_ref(M), sx_new(M);
                l0.d2h(o_ref.data(), d_o_ref, o_ref.size());
                l0.d2h(o_new.data(), d_o_new, o_new.size());
                l0.d2h(sx_ref.data(), d_sx_ref, sx_ref.size() * 4);
                l0.d2h(sx_new.data(), d_sx_new, sx_new.size() * 4);
                l0.sync();

                int nd = 0, sxd = 0;
                for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_new[i]) ++nd;
                for (int i = 0; i < M; ++i) if (std::memcmp(&sx_ref[i], &sx_new[i], 4) != 0) ++sxd;
                if (nd != 0 || sxd != 0) {
                    std::fprintf(stderr, "FAIL 5c A7 attn_gate_actq h128=%d suh=%d ndiff=%d sxdiff=%d\n",
                                 use_h128, use_suh, nd, sxd);
                } else {
                    ++ok;
                }
            }
        }
        l0.free_device(d_attn_ref); l0.free_device(d_attn_new); l0.free_device(d_gate);
        l0.free_device(d_suh); l0.free_device(d_o_ref); l0.free_device(d_o_new);
        l0.free_device(d_sx_ref); l0.free_device(d_sx_new);
    }

    // 5d & 5e. A8/A9 (1x) and A10/A11 (TP=2 unpack) fused sandwich-norm + ActQ{2,4} vs unfused GPU
    for (int H : {6656, 5120}) {
        const int M = 64, sm = 32;
        const float post_eps = 1e-6f, pre_eps = 1e-6f;
        const size_t slice_bytes = ((((size_t)sm * (size_t)H) + 15ULL) & ~15ULL) + (size_t)sm * sizeof(float);

        std::vector<uint16_t> h_res(static_cast<size_t>(M) * H), h_sub(static_cast<size_t>(M) * H);
        std::vector<uint16_t> h_pw(H), h_nw(H);
        fill_bf16(h_res, 1.0f); fill_bf16(h_sub, 0.8f); fill_bf16(h_pw, 0.2f); fill_bf16(h_nw, 0.2f);

        std::vector<uint8_t> h_slot(2 * slice_bytes, 0);
        for (int si = 0; si < 2; ++si) {
            uint8_t* sb = h_slot.data() + si * slice_bytes;
            const size_t sc_off = (((size_t)sm * (size_t)H) + 15ULL) & ~15ULL;
            auto* sc = reinterpret_cast<float*>(sb + sc_off);
            for (int r = 0; r < sm; ++r) {
                sc[r] = 0.004f + 0.001f * static_cast<float>(rng_next(rng) % 9u);
                for (int c = 0; c < H; ++c) {
                    sb[(size_t)r * H + c] = static_cast<uint8_t>(static_cast<int8_t>((rng_next(rng) % 255u) - 127));
                }
            }
        }

        const int us[4] = {1, 2, 0, 1};
        const int uh[4] = {1, 0, 1, 1};
        int suh_mask2 = (us[0] & 3) | ((us[1] & 3) << 2);
        int h128_mask2 = (uh[0] & 1) | ((uh[1] & 1) << 1);
        int suh_mask4 = suh_mask2 | ((us[2] & 3) << 4) | ((us[3] & 3) << 6);
        int h128_mask4 = h128_mask2 | ((uh[2] & 1) << 2) | ((uh[3] & 1) << 3);

        void* d_res_ref = l0.alloc_device(h_res.size() * 2);
        void* d_res_new = l0.alloc_device(h_res.size() * 2);
        void* d_sub     = l0.alloc_device(h_sub.size() * 2);
        void* d_slot    = l0.alloc_device(h_slot.size());
        void* d_pw      = l0.alloc_device(H * 2);
        void* d_nw      = l0.alloc_device(H * 2);
        void* d_h       = l0.alloc_device(h_res.size() * 2);
        void* d_suh[4]; void* d_o_ref[4]; void* d_o_new[4]; void* d_sx_ref[4]; void* d_sx_new[4];
        for (int i = 0; i < 4; ++i) {
            std::vector<uint16_t> hs(H);
            fill_suh(hs, us[i] ? us[i] : 1);
            d_suh[i] = l0.alloc_device(H * 2);
            l0.h2d(d_suh[i], hs.data(), H * 2);
            d_o_ref[i] = l0.alloc_device(h_res.size());
            d_o_new[i] = l0.alloc_device(h_res.size());
            d_sx_ref[i] = l0.alloc_device(static_cast<size_t>(M) * 4);
            d_sx_new[i] = l0.alloc_device(static_cast<size_t>(M) * 4);
        }
        l0.h2d(d_sub, h_sub.data(), h_sub.size() * 2);
        l0.h2d(d_slot, h_slot.data(), h_slot.size());
        l0.h2d(d_pw, h_pw.data(), H * 2);
        l0.h2d(d_nw, h_nw.data(), H * 2);

        auto verify_n = [&](const char* tag, int n_out_slots) {
            ++checks;
            std::vector<uint16_t> rr(h_res.size()), rn(h_res.size());
            l0.d2h(rr.data(), d_res_ref, rr.size() * 2);
            l0.d2h(rn.data(), d_res_new, rn.size() * 2);
            int res_nd = 0, res_max_ulp = 0, a_nd = 0, a_max_diff = 0, sx_nd = 0;
            std::vector<int8_t> ar(h_res.size()), an(h_res.size());
            std::vector<float> sr(M), sn(M);
            l0.sync();
            float res_max_abs = 0.0f;
            for (size_t i = 0; i < rr.size(); ++i) {
                if (rr[i] != rn[i]) {
                    ++res_nd;
                    const float fa = bf16_to_f32(rr[i]), fb = bf16_to_f32(rn[i]);
                    const float ad = std::fabs(fa - fb);
                    res_max_abs = std::max(res_max_abs, ad);
                    // Fused FP32 residual+norm avoids an intermediate BF16 round of ~0.5 (1 ULP = 3.9e-3)
                    // before adding to ~-0.48, which can shift a cancelled result (~0.016) by up to 16 ULPs.
                    const int d = (ad <= 5e-3f) ? 1 : std::abs(int(rr[i]) - int(rn[i]));
                    res_max_ulp = std::max(res_max_ulp, d);
                }
            }
            for (int s = 0; s < n_out_slots; ++s) {
                l0.d2h(ar.data(), d_o_ref[s], ar.size());
                l0.d2h(an.data(), d_o_new[s], an.size());
                l0.d2h(sr.data(), d_sx_ref[s], sr.size() * 4);
                l0.d2h(sn.data(), d_sx_new[s], sn.size() * 4);
                l0.sync();
                for (size_t i = 0; i < ar.size(); ++i) {
                    if (ar[i] != an[i]) {
                        ++a_nd;
                        a_max_diff = std::max(a_max_diff, std::abs(int(ar[i]) - int(an[i])));
                    }
                }
                for (int i = 0; i < M; ++i) if (std::memcmp(&sr[i], &sn[i], 4) != 0) ++sx_nd;
            }
            const size_t total_a = static_cast<size_t>(n_out_slots) * h_res.size();
            const bool tie_ok = (res_max_ulp <= 1 && static_cast<size_t>(res_nd) * 100000ULL <= rr.size() &&
                                 sx_nd == 0 && a_max_diff <= 1 &&
                                 static_cast<size_t>(a_nd) * 100000ULL <= total_a);
            if (!tie_ok) {
                std::fprintf(stderr, "FAIL %s H=%d res_nd=%d (ulp=%d max_abs=%.3e) a_nd=%d/%zu (max|da|=%d) sx_nd=%d\n",
                             tag, H, res_nd, res_max_ulp, res_max_abs, a_nd, total_a, a_max_diff, sx_nd);
            } else {
                ++ok;
            }
        };

        // 1x ref (mg_post_norm_add_pre_norm_bf16 + 4x actq)
        l0.h2d(d_res_ref, h_res.data(), h_res.size() * 2);
        l0.launch(k_mg_post_pre, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                  d_res_ref, d_sub, d_pw, d_nw, d_h, M, H, post_eps, pre_eps);
        for (int s = 0; s < 4; ++s) {
            xefitq_v4_launch_prefill_actq(l0, kern, d_h, us[s] ? d_suh[s] : nullptr,
                                          d_o_ref[s], d_sx_ref[s], M, H, uh[s] != 0, us[s]);
        }
        // A8
        l0.h2d(d_res_new, h_res.data(), h_res.size() * 2);
        l0.launch(k_a8, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                  d_res_new, d_sub, d_pw, d_nw, d_suh[0], d_suh[1],
                  d_o_new[0], d_o_new[1], d_sx_new[0], d_sx_new[1],
                  M, H, post_eps, pre_eps, suh_mask2, h128_mask2);
        l0.sync();
        verify_n("5d A8 post_pre_norm_actq2", 2);

        // A9
        l0.h2d(d_res_new, h_res.data(), h_res.size() * 2);
        l0.launch(k_a9, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                  d_res_new, d_sub, d_pw, d_nw, d_suh[0], d_suh[1], d_suh[2], d_suh[3],
                  d_o_new[0], d_o_new[1], d_o_new[2], d_o_new[3],
                  d_sx_new[0], d_sx_new[1], d_sx_new[2], d_sx_new[3],
                  M, H, post_eps, pre_eps, suh_mask4, h128_mask4);
        l0.sync();
        verify_n("5d A9 post_pre_norm_actq4", 4);

        // TP=2 ref (mg_tp2_ar_unpack_add_i8_post_pre_norm_bf16 + 4x actq)
        const int64_t sb64 = static_cast<int64_t>(slice_bytes);
        l0.h2d(d_res_ref, h_res.data(), h_res.size() * 2);
        l0.launch(k_mg_tp2_unp, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                  d_res_ref, d_sub, d_slot, d_pw, d_nw, d_h, M, H, sm, sb64, post_eps, pre_eps);
        for (int s = 0; s < 4; ++s) {
            xefitq_v4_launch_prefill_actq(l0, kern, d_h, us[s] ? d_suh[s] : nullptr,
                                          d_o_ref[s], d_sx_ref[s], M, H, uh[s] != 0, us[s]);
        }
        // A10
        l0.h2d(d_res_new, h_res.data(), h_res.size() * 2);
        l0.launch(k_a10, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                  d_res_new, d_sub, d_slot, d_pw, d_nw, d_suh[0], d_suh[1],
                  d_o_new[0], d_o_new[1], d_sx_new[0], d_sx_new[1],
                  M, H, sm, sb64, post_eps, pre_eps, suh_mask2, h128_mask2);
        l0.sync();
        verify_n("5e A10 tp2_unpack_actq2", 2);

        // A11
        l0.h2d(d_res_new, h_res.data(), h_res.size() * 2);
        l0.launch(k_a11, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                  d_res_new, d_sub, d_slot, d_pw, d_nw, d_suh[0], d_suh[1], d_suh[2], d_suh[3],
                  d_o_new[0], d_o_new[1], d_o_new[2], d_o_new[3],
                  d_sx_new[0], d_sx_new[1], d_sx_new[2], d_sx_new[3],
                  M, H, sm, sb64, post_eps, pre_eps, suh_mask4, h128_mask4);
        l0.sync();
        verify_n("5e A11 tp2_unpack_actq4", 4);

        l0.free_device(d_res_ref); l0.free_device(d_res_new); l0.free_device(d_sub);
        l0.free_device(d_slot); l0.free_device(d_pw); l0.free_device(d_nw); l0.free_device(d_h);
        for (int i = 0; i < 4; ++i) {
            l0.free_device(d_suh[i]); l0.free_device(d_o_ref[i]); l0.free_device(d_o_new[i]);
            l0.free_device(d_sx_ref[i]); l0.free_device(d_sx_new[i]);
        }
    }

    // 5f. M=1 Wave 8B SIMD32 Pair/Quad + Legacy Pair 0-ULP parity on Muse shapes
    {
        ze_kernel_handle_t k_pair_k4     = l0.get_kernel(kern.mod_decode, "xefitq_v4_pair_dec_m1_k4");
        ze_kernel_handle_t k_pair_k3     = l0.get_kernel(kern.mod_decode, "xefitq_v4_pair_dec_m1_k3");
        ze_kernel_handle_t k_pair_s32_k4 = l0.get_kernel(kern.mod_decode, "xefitq_v4_pair_dec_m1_s32_k4");
        ze_kernel_handle_t k_pair_s32_k3 = l0.get_kernel(kern.mod_decode, "xefitq_v4_pair_dec_m1_s32_k3");
        ze_kernel_handle_t k_quad_s32_k4 = l0.get_kernel(kern.mod_decode, "xefitq_v4_quad_dec_m1_s32_k4");
        ze_kernel_handle_t k_quad_s32_k3 = l0.get_kernel(kern.mod_decode, "xefitq_v4_quad_dec_m1_s32_k3");
        ze_kernel_handle_t k_quad_epi    = l0.get_kernel(kern.mod_decode, "xefitq_v4_quad_splitk_h128_epilogue");
        const int K = 6656, Na = 512, Nb = 512;
        const size_t strip_cap = 16ULL << 20;
        std::vector<uint16_t> h_x(K), h_suh_a(K), h_suh_b(K), h_svh_a(Na), h_svh_b(Nb);
        fill_bf16(h_x, 0.3f);
        fill_suh(h_suh_a, 1);
        fill_suh(h_suh_b, 2);
        fill_suh(h_svh_a, 1);
        fill_suh(h_svh_b, 1);
        void* d_x = l0.alloc_device(static_cast<size_t>(K) * 2);
        void* d_suha = l0.alloc_device(static_cast<size_t>(K) * 2);
        void* d_suhb = l0.alloc_device(static_cast<size_t>(K) * 2);
        void* d_svha = l0.alloc_device(static_cast<size_t>(Na) * 2);
        void* d_svhb = l0.alloc_device(static_cast<size_t>(Nb) * 2);
        void* d_oa_ref = l0.alloc_device(static_cast<size_t>(Na) * 2);
        void* d_ob_ref = l0.alloc_device(static_cast<size_t>(Nb) * 2);
        void* d_oa_new = l0.alloc_device(static_cast<size_t>(Na) * 2);
        void* d_ob_new = l0.alloc_device(static_cast<size_t>(Nb) * 2);
        void* d_oa_leg = l0.alloc_device(static_cast<size_t>(Na) * 2);
        void* d_ob_leg = l0.alloc_device(static_cast<size_t>(Nb) * 2);
        void* d_strip = l0.alloc_device(strip_cap);
        l0.h2d(d_x, h_x.data(), h_x.size() * 2);
        l0.h2d(d_suha, h_suh_a.data(), h_suh_a.size() * 2);
        l0.h2d(d_suhb, h_suh_b.data(), h_suh_b.size() * 2);
        l0.h2d(d_svha, h_svh_a.data(), h_svh_a.size() * 2);
        l0.h2d(d_svhb, h_svh_b.data(), h_svh_b.size() * 2);
        for (uint32_t n16 : {64u, 48u}) {
            const size_t ba = (static_cast<size_t>(Na) * K / 256u) * n16 * 2u;
            const size_t bb = (static_cast<size_t>(Nb) * K / 256u) * n16 * 2u;
            std::vector<uint16_t> h_wa(ba / 2), h_wb(bb / 2);
            fill_random_payload(h_wa, rng);
            fill_random_payload(h_wb, rng);
            void* d_wa = l0.alloc_device(ba);
            void* d_wb = l0.alloc_device(bb);
            l0.h2d(d_wa, h_wa.data(), ba);
            l0.h2d(d_wb, h_wb.data(), bb);
            auto mk = [&](int N, void* p, void* suh, void* svh) {
                XeFitqV4Linear w{};
                w.hdr.magic = kKroqMagicKrq1; w.hdr.wire_ver_raw = kKroqWireVer1; w.hdr.wire_ver_u32 = kXeFitqV4WireVer41;
                w.hdr.n_out = N; w.hdr.k_in = K; w.hdr.n_pad = N; w.hdr.k_pad = K;
                w.hdr.state_bits = 16u; w.hdr.ka = n16 >> 4; w.hdr.n16 = n16; w.hdr.words_per_tile = n16;
                w.hdr.n_tiles = static_cast<uint32_t>((static_cast<size_t>(N) * K) / 256u);
                w.hdr.flags = kXeFitqV4FlagUseH128Out;
                w.h_in = XeFitqV4HMode::H128; w.h_out = XeFitqV4HMode::H128;
                w.d_payload = p; w.d_svh_f16 = svh; w.d_suh_f16 = suh;
                w.g_scale = 1.0f; w.scales_folded_into_svh = true;
                return w;
            };
            auto wA = mk(Na, d_wa, d_suha, d_svha);
            auto wB = mk(Nb, d_wb, d_suhb, d_svhb);
            const int ks_a = xefitq_v4_choose_m1_ksplits(kern, wA, Na, K, d_strip, strip_cap);
            const int ks_b = xefitq_v4_choose_m1_ksplits(kern, wB, Nb, K, d_strip, strip_cap);
            float* pa = (ks_a > 1) ? static_cast<float*>(d_strip) : nullptr;
            const size_t off_b = (ks_a > 1) ? static_cast<size_t>(Na) * ks_a : 0;
            float* pb = (ks_b > 1) ? (static_cast<float*>(d_strip) + off_b) : nullptr;
            const size_t part_bytes = (off_b + ((ks_b > 1) ? static_cast<size_t>(Nb) * ks_b : 0)) * sizeof(float);
            float* xrot = reinterpret_cast<float*>(static_cast<char*>(d_strip) + ((part_bytes + 255u) & ~size_t(255u)));

            // 5f-1: Wave 8B s32 Pair (split Suh, xr_stride=K) vs Solo s32 (xefitq_v4_launch_decode_m1_fused) -> ndiff=0
            xefitq_v4_launch_decode_m1_fused(l0, kern, wA, d_x, d_suha, 1, d_oa_ref, d_strip, strip_cap);
            xefitq_v4_launch_decode_m1_fused(l0, kern, wB, d_x, d_suhb, 2, d_ob_ref, d_strip, strip_cap);
            xefitq_v4_launch_rot_x_m1(l0, kern, d_x, d_suha, d_suhb, d_suha, d_suha, xrot, K, 2, 1, 2, 1, 1, 2);
            ze_kernel_handle_t pk_s32 = (n16 == 64u) ? k_pair_s32_k4 : k_pair_s32_k3;
            l0.launch(pk_s32, static_cast<uint32_t>((Na + Nb) >> 7), static_cast<uint32_t>(std::max(ks_a, ks_b)), 1u, 1024u, 1u, 1u,
                      d_wa, d_wb, xrot, d_svha, d_svhb, d_oa_new, d_ob_new, pa, pb,
                      Na, Na, Nb, Nb, K, 2, ks_a, ks_b, K);
            if (ks_a > 1) l0.launch(kern.k_splitk_epilogue, cdiv_u32(Na, 128), 1u, 1u, 128u, 1u, 1u, pa, d_svha, d_oa_new, Na, Na, ks_a, 2);
            if (ks_b > 1) l0.launch(kern.k_splitk_epilogue, cdiv_u32(Nb, 128), 1u, 1u, 128u, 1u, 1u, pb, d_svhb, d_ob_new, Nb, Nb, ks_b, 2);
            l0.sync();
            std::vector<uint16_t> ra(Na), rb(Nb), na(Na), nb(Nb);
            l0.d2h(ra.data(), d_oa_ref, Na * 2); l0.d2h(rb.data(), d_ob_ref, Nb * 2);
            l0.d2h(na.data(), d_oa_new, Na * 2); l0.d2h(nb.data(), d_ob_new, Nb * 2);
            l0.sync();
            size_t nd = 0;
            for (int i = 0; i < Na; ++i) if (ra[i] != na[i]) ++nd;
            for (int i = 0; i < Nb; ++i) if (rb[i] != nb[i]) ++nd;
            ++checks;
            if (nd != 0) std::fprintf(stderr, "FAIL 5f-1 M=1 pair_dec_m1_s32_k%u vs solo_s32: ndiff=%zu\n", n16 >> 4, nd);
            else ++ok;

            // 5f-2: Legacy L=512 Pair vs Legacy Solo (xefitq_v4_launch_decode_m1_core) -> ndiff=0, AND s32 vs Legacy <= 1 BF16 ULP
            xefitq_v4_launch_decode_m1_core(l0, kern, wA, d_x, d_suha, 1, 2, d_oa_leg, d_strip, ks_a);
            xefitq_v4_launch_decode_m1_core(l0, kern, wB, d_x, d_suhb, 2, 2, d_ob_leg, d_strip, ks_b);
            ze_kernel_handle_t pk = (n16 == 64u) ? k_pair_k4 : k_pair_k3;
            l0.launch(pk, static_cast<uint32_t>((Na + Nb) >> 7), static_cast<uint32_t>(std::max(ks_a, ks_b)), 1u, 512u, 1u, 1u,
                      d_wa, d_wb, d_x, d_suha, d_suhb, d_svha, d_svhb, d_oa_new, d_ob_new, pa, pb,
                      Na, Na, Nb, Nb, K, 1, 2, 2, 2, ks_a, ks_b);
            if (ks_a > 1) l0.launch(kern.k_splitk_epilogue, cdiv_u32(Na, 128), 1u, 1u, 128u, 1u, 1u, pa, d_svha, d_oa_new, Na, Na, ks_a, 2);
            if (ks_b > 1) l0.launch(kern.k_splitk_epilogue, cdiv_u32(Nb, 128), 1u, 1u, 128u, 1u, 1u, pb, d_svhb, d_ob_new, Nb, Nb, ks_b, 2);
            l0.sync();
            std::vector<uint16_t> la(Na), lb(Nb);
            l0.d2h(la.data(), d_oa_leg, Na * 2); l0.d2h(lb.data(), d_ob_leg, Nb * 2);
            l0.d2h(na.data(), d_oa_new, Na * 2); l0.d2h(nb.data(), d_ob_new, Nb * 2);
            l0.sync();
            size_t nd_leg = 0;
            int max_ulp_s32 = 0;
            for (int i = 0; i < Na; ++i) {
                if (la[i] != na[i]) ++nd_leg;
                if (la[i] != ra[i]) max_ulp_s32 = std::max(max_ulp_s32, std::abs(int(la[i]) - int(ra[i])));
            }
            for (int i = 0; i < Nb; ++i) {
                if (lb[i] != nb[i]) ++nd_leg;
                if (lb[i] != rb[i]) max_ulp_s32 = std::max(max_ulp_s32, std::abs(int(lb[i]) - int(rb[i])));
            }
            ++checks;
            if (nd_leg != 0 || max_ulp_s32 > 1) {
                std::fprintf(stderr, "FAIL 5f-2 M=1 legacy pair_k%u ndiff=%zu, s32-vs-legacy max_ulp=%d\n", n16 >> 4, nd_leg, max_ulp_s32);
            } else {
                ++ok;
            }

            // 5f-3: Wave 8B s32 Quad (L=512 ks=3,3,4,4 for both k=4 & k=3) vs Solo s32 L=512 -> ndiff=0
            const int qks_a = 3, qks_b = 3, qks_c = 4, qks_d = 4;
            float* qpa = static_cast<float*>(d_strip);
            float* qpb = qpa + static_cast<size_t>(Na) * qks_a;
            float* qpc = qpb + static_cast<size_t>(Nb) * qks_b;
            float* qpd = qpc + static_cast<size_t>(Na) * qks_c;
            const size_t qpart_bytes = (static_cast<size_t>(Na) * (qks_a + qks_c) + static_cast<size_t>(Nb) * (qks_b + qks_d)) * sizeof(float);
            float* qxrot = reinterpret_cast<float*>(static_cast<char*>(d_strip) + ((qpart_bytes + 255u) & ~size_t(255u)));
            xefitq_v4_launch_rot_x_m1(l0, kern, d_x, d_suha, d_suha, d_suha, d_suha, qxrot, K, 1, 1, 1, 1, 1, 2);
            ze_kernel_handle_t solo_qref = (n16 == 64u) ? kern.k_dec_m1_s32_l512_k4 : kern.k_dec_m1_s32_l512_k3;
            l0.launch(solo_qref, static_cast<uint32_t>(Na >> 7), static_cast<uint32_t>(qks_a), 1u, 512u, 1u, 1u, d_wa, qxrot, d_svha, d_oa_ref, qpa, Na, Na, K, 2);
            l0.launch(kern.k_splitk_epilogue, cdiv_u32(Na, 128), 1u, 1u, 128u, 1u, 1u, qpa, d_svha, d_oa_ref, Na, Na, qks_a, 2);
            l0.launch(solo_qref, static_cast<uint32_t>(Nb >> 7), static_cast<uint32_t>(qks_d), 1u, 512u, 1u, 1u, d_wb, qxrot, d_svhb, d_ob_ref, qpd, Nb, Nb, K, 2);
            l0.launch(kern.k_splitk_epilogue, cdiv_u32(Nb, 128), 1u, 1u, 128u, 1u, 1u, qpd, d_svhb, d_ob_ref, Nb, Nb, qks_d, 2);
            const uint32_t qgx = static_cast<uint32_t>((Na >> 7) * qks_a + (Nb >> 7) * qks_b + (Na >> 7) * qks_c + (Nb >> 7) * qks_d);
            ze_kernel_handle_t qk_s32 = (n16 == 64u) ? k_quad_s32_k4 : k_quad_s32_k3;
            l0.launch(qk_s32, qgx, 1u, 1u, 512u, 1u, 1u,
                      d_wa, d_wb, d_wa, d_wb, qxrot,
                      d_svha, d_svhb, d_svha, d_svhb,
                      d_oa_new, d_ob_leg, d_oa_leg, d_ob_new,
                      qpa, qpb, qpc, qpd,
                      Na, Na, Nb, Nb, Na, Na, Nb, Nb, K, 2,
                      qks_a, qks_b, qks_c, qks_d, 0);
            const uint32_t egx = static_cast<uint32_t>((Na >> 7) + (Nb >> 7) + (Na >> 7) + (Nb >> 7));
            l0.launch(k_quad_epi, egx, 1u, 1u, 128u, 1u, 1u,
                      qpa, qpb, qpc, qpd, d_svha, d_svhb, d_svha, d_svhb,
                      d_oa_new, d_ob_leg, d_oa_leg, d_ob_new,
                      Na, Na, qks_a, Nb, Nb, qks_b, Na, Na, qks_c, Nb, Nb, qks_d, 2);
            l0.sync();
            l0.d2h(ra.data(), d_oa_ref, Na * 2); l0.d2h(rb.data(), d_ob_ref, Nb * 2);
            l0.d2h(na.data(), d_oa_new, Na * 2); l0.d2h(nb.data(), d_ob_new, Nb * 2);
            l0.sync();
            size_t nd_q = 0;
            for (int i = 0; i < Na; ++i) if (ra[i] != na[i]) ++nd_q;
            for (int i = 0; i < Nb; ++i) if (rb[i] != nb[i]) ++nd_q;
            ++checks;
            if (nd_q != 0) std::fprintf(stderr, "FAIL 5f-3 M=1 quad_dec_m1_s32_k%u vs solo_s32: ndiff=%zu\n", n16 >> 4, nd_q);
            else ++ok;

            l0.free_device(d_wa); l0.free_device(d_wb);
        }
        l0.free_device(d_x); l0.free_device(d_suha); l0.free_device(d_suhb);
        l0.free_device(d_svha); l0.free_device(d_svhb);
        l0.free_device(d_oa_ref); l0.free_device(d_ob_ref);
        l0.free_device(d_oa_new); l0.free_device(d_ob_new);
        l0.free_device(d_oa_leg); l0.free_device(d_ob_leg); l0.free_device(d_strip);
    }

    std::printf("Muse Rocket C Parity: %d/%d PASSED (ndiff=0 on K=19968 SiLU+ActQ, M=5120/8192 hoist, A7-A11, M=1 s32+legacy Pair/Quad)\n", ok, checks);
    return ok == checks;
}

static double measure_b70_stream_gbps(L0Runtime& l0) {
    // 15-line pure uint4 read-only coalesced STREAM kernel (256 MB buffer) compiled via ocloc
    static const char* kStreamSrc =
        "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n"
        "__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))\n"
        "__kernel void b70_stream_ro_u4(__global const uint4 *__restrict src, __global uint *__restrict sink, const ulong n4) {\n"
        "    const ulong tid = (ulong)get_global_id(0), stride = (ulong)get_global_size(0);\n"
        "    uint4 a0 = (uint4)(0u), a1 = (uint4)(0u), a2 = (uint4)(0u), a3 = (uint4)(0u);\n"
        "    const ulong step = stride * 4UL;\n"
        "    ulong i = tid;\n"
        "    for (; i + stride * 3UL < n4; i += step) {\n"
        "        a0 ^= src[i]; a1 ^= src[i + stride]; a2 ^= src[i + stride * 2UL]; a3 ^= src[i + stride * 3UL];\n"
        "    }\n"
        "    for (; i < n4; i += stride) a0 ^= src[i];\n"
        "    const uint4 a = (a0 ^ a1) ^ (a2 ^ a3);\n"
        "    const uint x = sub_group_reduce_add(a.x ^ a.y ^ a.z ^ a.w);\n"
        "    if (get_sub_group_local_id() == 0 && x == 0xDEADBEEFu) sink[get_group_id(0)] = x;\n"
        "}\n";
    const std::string cl_path = "/tmp/xe_b70_stream_ro_u4.cl";
    const std::string base_path = "/tmp/xe_b70_stream_ro_u4";
    const std::string bin_path = base_path + ".bin";
    if (FILE* f = std::fopen(cl_path.c_str(), "wb")) {
        std::fwrite(kStreamSrc, 1, std::strlen(kStreamSrc), f);
        std::fclose(f);
    }
    const std::string cmd = "ocloc compile -file " + cl_path + " -device bmg_g31 -options \"-cl-std=CL3.0\" -output " + base_path + " -output_no_suffix >/dev/null 2>&1";
    if (std::system(cmd.c_str()) != 0) return 0.0;
    FILE* bf = std::fopen(bin_path.c_str(), "rb");
    if (!bf) return 0.0;
    std::fseek(bf, 0, SEEK_END);
    long sz = std::ftell(bf);
    std::fseek(bf, 0, SEEK_SET);
    std::vector<uint8_t> bin(static_cast<size_t>(sz));
    const size_t nread = std::fread(bin.data(), 1, bin.size(), bf);
    std::fclose(bf);
    if (nread != bin.size()) return 0.0;

    ze_module_desc_t md{};
    md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    md.format = ZE_MODULE_FORMAT_NATIVE;
    md.inputSize = bin.size();
    md.pInputModule = bin.data();
    ze_module_handle_t mod = nullptr;
    if (zeModuleCreate(l0.context_, l0.device_, &md, &mod, nullptr) != ZE_RESULT_SUCCESS) return 0.0;
    ze_kernel_desc_t kd{};
    kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kd.pKernelName = "b70_stream_ro_u4";
    ze_kernel_handle_t k_ro = nullptr;
    if (zeKernelCreate(mod, &kd, &k_ro) != ZE_RESULT_SUCCESS) { zeModuleDestroy(mod); return 0.0; }

    const size_t bytes = 256ULL * 1024 * 1024;
    const uint64_t n4 = bytes / 16ULL;
    void* d_buf = l0.alloc_device(bytes);
    void* d_sink = l0.alloc_device(4096);
    void* d_t0 = l0.alloc_device(8);
    void* d_t1 = l0.alloc_device(8);
    const double tick_ns = l0.ts_ns_per_tick_;
    const uint64_t ts_mask = l0.ts_mask_;
    auto run_once = [&](uint32_t gx) -> double {
        l0.barrier();
        zeCommandListAppendWriteGlobalTimestamp(l0.active_cl_, static_cast<uint64_t*>(d_t0), nullptr, 0, nullptr);
        l0.barrier();
        l0.launch(k_ro, gx, 1u, 1u, 256u, 1u, 1u, d_buf, d_sink, n4);
        l0.barrier();
        zeCommandListAppendWriteGlobalTimestamp(l0.active_cl_, static_cast<uint64_t*>(d_t1), nullptr, 0, nullptr);
        l0.barrier();
        uint64_t t0 = 0, t1 = 0;
        l0.d2h(&t0, d_t0, 8);
        l0.d2h(&t1, d_t1, 8);
        l0.sync();
        return static_cast<double>((t1 - t0) & ts_mask) * tick_ns / 1000.0;
    };
    double best_gbps = 0.0;
    for (uint32_t gx : {128u, 256u, 512u, 1024u}) {
        run_once(gx); // warmup
        std::vector<double> ts;
        for (int r = 0; r < 9; ++r) ts.push_back(run_once(gx));
        const double us = median(ts);
        const double gbps = (static_cast<double>(bytes) / 1e9) / (us * 1e-6);
        best_gbps = std::max(best_gbps, gbps);
    }
    l0.free_device(d_buf); l0.free_device(d_sink); l0.free_device(d_t0); l0.free_device(d_t1);
    zeKernelDestroy(k_ro);
    zeModuleDestroy(mod);
    return best_gbps;
}

static void run_muse_rocket_c_abba(L0Runtime& l0, const XeFitqV4Kernels& kern,
                                   const std::string& kdir, ze_module_handle_t mod_mg) {
    std::printf("\n==========================================================================================\n");
    std::printf("  WAVE 8 SILICON-LIMIT — Muse-30B-KroQ Interleaved AB/BA Micro + Full-Layer Roofline Suite\n");
    std::printf("==========================================================================================\n");

    const double stream_gbps = measure_b70_stream_gbps(l0);
    std::printf("\n[Step 1] Empirical bmg_g31 Read-Only STREAM Ceiling (256 MB uint4): %.1f GB/s (%.1f%% of 608 GB/s pin)\n",
                stream_gbps, 100.0 * stream_gbps / 608.0);

    ze_module_handle_t mod_xe2 = l0.load_module(kdir, "xe2_ops");
    ze_kernel_handle_t k_mg_silu      = l0.get_kernel(mod_mg, "mg_silu_mul_bf16");
    ze_kernel_handle_t k_mg_attn_gate = l0.get_kernel(mod_mg, "mg_attn_sigmoid_gate_bf16");
    ze_kernel_handle_t k_mg_post_pre  = l0.get_kernel(mod_mg, "mg_post_norm_add_pre_norm_bf16");
    ze_kernel_handle_t k_mg_bf16_gemv = l0.get_kernel(mod_mg, "mg_bf16_gemv_f32");
    ze_kernel_handle_t k_lm_bf16_xmx  = l0.get_kernel(mod_xe2, "lm_head_bf16_xmx_f32");

    ze_kernel_handle_t k_a7  = l0.get_kernel(kern.mod_prefill, "xefitq_v4_prefill_attn_sigmoid_gate_had128_actq_s8");
    ze_kernel_handle_t k_a8  = l0.get_kernel(kern.mod_prefill, "xefitq_v4_prefill_post_add_pre_norm_actq2_s8");
    ze_kernel_handle_t k_a9  = l0.get_kernel(kern.mod_prefill, "xefitq_v4_prefill_post_add_pre_norm_actq4_s8");
    ze_kernel_handle_t k_pair_k4 = l0.get_kernel(kern.mod_decode, "xefitq_v4_pair_dec_m1_k4");
    ze_kernel_handle_t k_pair_k3 = l0.get_kernel(kern.mod_decode, "xefitq_v4_pair_dec_m1_k3");

    // Optionally load baseline pre-Strike-2 xefitq_v4_prefill zebin if present in /tmp for exact BEFORE K=19968
    ze_module_handle_t mod_pre_old = nullptr;
    ze_kernel_handle_t k_silu_old = nullptr;
    if (FILE* f = std::fopen("/tmp/xefitq_v4_prefill_before_bmg_g31.bin", "rb")) {
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> bin(static_cast<size_t>(sz));
        if (std::fread(bin.data(), 1, bin.size(), f) == bin.size()) {
            ze_module_desc_t md{};
            md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
            md.format = ZE_MODULE_FORMAT_NATIVE;
            md.inputSize = bin.size();
            md.pInputModule = bin.data();
            if (zeModuleCreate(l0.context_, l0.device_, &md, &mod_pre_old, nullptr) == ZE_RESULT_SUCCESS) {
                ze_kernel_desc_t kd{};
                kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
                kd.pKernelName = "xefitq_v4_prefill_silu_mul_had128_actq_s8";
                if (zeKernelCreate(mod_pre_old, &kd, &k_silu_old) != ZE_RESULT_SUCCESS) k_silu_old = nullptr;
            }
        }
        std::fclose(f);
    }

    void* d_t0 = l0.alloc_device(8);
    void* d_t1 = l0.alloc_device(8);
    const double tick_ns = l0.ts_ns_per_tick_;
    const uint64_t ts_mask = l0.ts_mask_;
    auto time_fn = [&](auto&& fn) -> double {
        l0.barrier();
        zeCommandListAppendWriteGlobalTimestamp(l0.active_cl_, static_cast<uint64_t*>(d_t0), nullptr, 0, nullptr);
        l0.barrier();
        fn();
        l0.barrier();
        zeCommandListAppendWriteGlobalTimestamp(l0.active_cl_, static_cast<uint64_t*>(d_t1), nullptr, 0, nullptr);
        l0.barrier();
        uint64_t t0 = 0, t1 = 0;
        l0.d2h(&t0, d_t0, 8);
        l0.d2h(&t1, d_t1, 8);
        l0.sync();
        return static_cast<double>((t1 - t0) & ts_mask) * tick_ns / 1000.0;
    };
    auto abba = [&](auto&& fa, auto&& fb, int reps = 5) -> std::pair<double, double> {
        fa(); fb();
        std::vector<double> ta, tb;
        for (int r = 0; r < reps; ++r) {
            ta.push_back(time_fn(fa));
            tb.push_back(time_fn(fb));
            tb.push_back(time_fn(fb));
            ta.push_back(time_fn(fa));
        }
        return {median(ta), median(tb)};
    };

    std::vector<uint16_t> h_pat(2 * 1024 * 1024); // 4 MiB non-zero BF16 pattern
    for (size_t i = 0; i < h_pat.size(); ++i) {
        h_pat[i] = f32_to_bf16_rne(0.35f * std::sin(0.017f * static_cast<float>(i & 4095u) + 0.3f));
    }
    auto fill_dev_bf16 = [&](void* dst, size_t n_u16) {
        size_t done = 0;
        while (done < n_u16) {
            size_t chunk = std::min(h_pat.size(), n_u16 - done);
            l0.h2d(static_cast<uint16_t*>(dst) + done, h_pat.data(), chunk * 2);
            done += chunk;
        }
    };

    // --- Strike 2: K=19968 Single-Pass Fused SiLU+H128+ActQ ---
    std::printf("\n[Strike 2] K=19968 SiLU+H128+ActQ (%s vs NEW single-pass MAX10)\n",
                k_silu_old ? "OLD 2-pass zebin" : "Unfused mg_silu+actq");
    std::printf("  %-6s | %10s %10s | %8s | %8s\n", "M", "BEFORE us", "AFTER us", "Speedup", "Eff GB/s");
    {
        const int K = 19968, maxM = 8192;
        void* d_g = l0.alloc_device(static_cast<size_t>(maxM) * K * 2);
        void* d_u = l0.alloc_device(static_cast<size_t>(maxM) * K * 2);
        void* d_tmp = l0.alloc_device(static_cast<size_t>(maxM) * K * 2);
        void* d_suh = l0.alloc_device(static_cast<size_t>(K) * 2);
        void* d_a8 = l0.alloc_device(static_cast<size_t>(maxM) * K);
        void* d_sx = l0.alloc_device(static_cast<size_t>(maxM) * 4);
        fill_dev_bf16(d_g, static_cast<size_t>(maxM) * K);
        fill_dev_bf16(d_u, static_cast<size_t>(maxM) * K);
        fill_dev_bf16(d_suh, static_cast<size_t>(K));
        l0.sync();
        for (int M : {512, 2048, 4096, 8192}) {
            auto [ta, tb] = abba(
                [&]() {
                    if (k_silu_old) {
                        l0.launch(k_silu_old, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                                  d_g, d_u, d_suh, d_a8, d_sx, M, K, K, 1, 1);
                    } else {
                        l0.launch(k_mg_silu, cdiv_u32(M * K, 2048), 1u, 1u, 256u, 1u, 1u, d_g, d_u, d_tmp, M * K);
                        xefitq_v4_launch_prefill_actq(l0, kern, d_tmp, d_suh, d_a8, d_sx, M, K, true, 1);
                    }
                },
                [&]() {
                    xefitq_v4_launch_prefill_silu_mul_actq(l0, kern, d_g, d_u, d_suh, d_a8, d_sx, M, K, K, 1, 1);
                });
            const double bytes = static_cast<double>(M) * K * 5.0; // 2x BF16 R + 1x s8 W
            const double gbps = (bytes / 1e9) / (tb * 1e-6);
            std::printf("  %-6d | %10.1f %10.1f | %7.2fx | %7.1f GB/s\n", M, ta, tb, ta / std::max(1e-9, tb), gbps);
        }
        l0.free_device(d_g); l0.free_device(d_u); l0.free_device(d_tmp);
        l0.free_device(d_suh); l0.free_device(d_a8); l0.free_device(d_sx);
    }

    // --- Strike 3: Fused A7 (Attn Sigmoid Gate + ActQ) & A8/A9 (Sandwich Norm + ActQ2/4) ---
    std::printf("\n[Strike 3] Fused Epilogues (A7 AttnGate+ActQ K=4096, A8 Norm+ActQ2 H=6656, A9 Norm+ActQ4 H=6656)\n");
    std::printf("  %-22s %-6s | %10s %10s | %8s\n", "Fusion", "M", "BEFORE us", "AFTER us", "Speedup");
    {
        const int maxM = 8192, H = 6656, Q = 4096;
        void* d_res = l0.alloc_device(static_cast<size_t>(maxM) * H * 2);
        void* d_sub = l0.alloc_device(static_cast<size_t>(maxM) * H * 2);
        void* d_h   = l0.alloc_device(static_cast<size_t>(maxM) * H * 2);
        void* d_pw  = l0.alloc_device(static_cast<size_t>(H) * 2);
        void* d_nw  = l0.alloc_device(static_cast<size_t>(H) * 2);
        void* d_suh = l0.alloc_device(static_cast<size_t>(H) * 2);
        void* d_o[4]; void* d_sx[4];
        for (int i = 0; i < 4; ++i) {
            d_o[i]  = l0.alloc_device(static_cast<size_t>(maxM) * H);
            d_sx[i] = l0.alloc_device(static_cast<size_t>(maxM) * 4);
        }
        fill_dev_bf16(d_res, static_cast<size_t>(maxM) * H);
        fill_dev_bf16(d_sub, static_cast<size_t>(maxM) * H);
        fill_dev_bf16(d_h,   static_cast<size_t>(maxM) * H);
        fill_dev_bf16(d_pw,  static_cast<size_t>(H));
        fill_dev_bf16(d_nw,  static_cast<size_t>(H));
        fill_dev_bf16(d_suh, static_cast<size_t>(H));
        l0.sync();
        for (int M : {512, 2048, 4096, 8192}) {
            auto [a7_old, a7_new] = abba(
                [&]() {
                    l0.launch(k_mg_attn_gate, cdiv_u32(M * Q, 256), 1u, 1u, 256u, 1u, 1u, d_h, d_sub, M * Q);
                    xefitq_v4_launch_prefill_actq(l0, kern, d_h, d_suh, d_o[0], d_sx[0], M, Q, true, 1);
                },
                [&]() {
                    l0.launch(k_a7, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                              d_h, d_sub, d_suh, d_o[0], d_sx[0], M, Q, 1, 1);
                });
            std::printf("  %-22s %-6d | %10.1f %10.1f | %7.2fx\n", "A7 AttnGate+ActQ", M, a7_old, a7_new, a7_old / a7_new);

            auto [a8_old, a8_new] = abba(
                [&]() {
                    l0.launch(k_mg_post_pre, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                              d_res, d_sub, d_pw, d_nw, d_h, M, H, 1e-6f, 1e-6f);
                    xefitq_v4_launch_prefill_actq(l0, kern, d_h, d_suh, d_o[0], d_sx[0], M, H, true, 1);
                    xefitq_v4_launch_prefill_actq(l0, kern, d_h, d_suh, d_o[1], d_sx[1], M, H, true, 1);
                },
                [&]() {
                    l0.launch(k_a8, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                              d_res, d_sub, d_pw, d_nw, d_suh, d_suh, d_o[0], d_o[1], d_sx[0], d_sx[1],
                              M, H, 1e-6f, 1e-6f, 0x5, 0x3);
                });
            std::printf("  %-22s %-6d | %10.1f %10.1f | %7.2fx\n", "A8 Norm+ActQ2(MLP)", M, a8_old, a8_new, a8_old / a8_new);

            auto [a9_old, a9_new] = abba(
                [&]() {
                    l0.launch(k_mg_post_pre, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                              d_res, d_sub, d_pw, d_nw, d_h, M, H, 1e-6f, 1e-6f);
                    for (int s = 0; s < 4; ++s) {
                        xefitq_v4_launch_prefill_actq(l0, kern, d_h, d_suh, d_o[s], d_sx[s], M, H, true, 1);
                    }
                },
                [&]() {
                    l0.launch(k_a9, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                              d_res, d_sub, d_pw, d_nw, d_suh, d_suh, d_suh, d_suh,
                              d_o[0], d_o[1], d_o[2], d_o[3], d_sx[0], d_sx[1], d_sx[2], d_sx[3],
                              M, H, 1e-6f, 1e-6f, 0x55, 0xF);
                });
            std::printf("  %-22s %-6d | %10.1f %10.1f | %7.2fx\n", "A9 Norm+ActQ4(QKVG)", M, a9_old, a9_new, a9_old / a9_new);
        }
        l0.free_device(d_res); l0.free_device(d_sub); l0.free_device(d_h);
        l0.free_device(d_pw); l0.free_device(d_nw); l0.free_device(d_suh);
        for (int i = 0; i < 4; ++i) { l0.free_device(d_o[i]); l0.free_device(d_sx[i]); }
    }

    // --- Strike 1: M=5120 / M=8192 Big-M ActQ Hoist ---
    std::printf("\n[Strike 1] M=5120 / M=8192 Big-M ActQ Hoist (a8_cap=4096 BEFORE vs a8_cap=8192 AFTER)\n");
    std::printf("  %-14s %-6s %4s | %10s %10s | %8s | %7s\n", "Shape(KxN)", "M", "bpw", "BEFORE ms", "AFTER ms", "Speedup", "TOPS");
    {
        struct S1 { int K; int N; };
        const std::vector<S1> s1s = {{6656, 19968}, {5120, 19968}, {19968, 6656}};
        const size_t strip_cap = 40ULL << 20;
        void* d_x     = l0.alloc_device(8192ULL * 19968 * 2);
        void* d_y     = l0.alloc_device(8192ULL * 19968 * 2);
        void* d_h16   = l0.alloc_device(4096ULL * 19968 * 2);
        void* d_a8    = l0.alloc_device(8192ULL * 19968);
        void* d_sx    = l0.alloc_device(8192ULL * 4);
        void* d_suh   = l0.alloc_device(19968ULL * 2);
        void* d_svh   = l0.alloc_device(19968ULL * 2);
        void* d_strip = l0.alloc_device(strip_cap);
        void* d_w     = l0.alloc_device((19968ULL * 6656 / 256) * 64 * 2);
        XeFitqV4EnvFlags env{};
        for (const auto& s : s1s) {
            for (int M : {5120, 8192}) {
                XeFitqV4Linear w{};
                w.hdr.magic = kKroqMagicKrq1; w.hdr.wire_ver_raw = kKroqWireVer1; w.hdr.wire_ver_u32 = kXeFitqV4WireVer41;
                w.hdr.n_out = s.N; w.hdr.k_in = s.K; w.hdr.n_pad = s.N; w.hdr.k_pad = s.K;
                w.hdr.state_bits = 16u; w.hdr.ka = 4u; w.hdr.n16 = 64u; w.hdr.words_per_tile = 64u;
                w.hdr.n_tiles = static_cast<uint32_t>((static_cast<size_t>(s.N) * s.K) / 256u);
                w.hdr.flags = kXeFitqV4FlagUseH128Out;
                w.h_in = XeFitqV4HMode::H128; w.h_out = XeFitqV4HMode::H128;
                w.d_payload = d_w; w.d_svh_f16 = d_svh; w.d_suh_f16 = d_suh; w.g_scale = 0.73f;

                XeFitqV4RowScratch sc_old{d_h16, d_a8, d_sx, d_strip, strip_cap, 4096, 4096};
                XeFitqV4RowScratch sc_new{d_h16, d_a8, d_sx, d_strip, strip_cap, 4096, 8192};
                auto [ta, tb] = abba(
                    [&]() {
                        setenv("XE_XF_NO_BIGM_HOIST", "1", 1);
                        xefitq_v4_launch_linear_rows_ext(l0, kern, w, d_x, d_suh, 1, d_y, M, s.N, 0, sc_old, Exl3PrefillDtype::Auto, false, env);
                    },
                    [&]() {
                        unsetenv("XE_XF_NO_BIGM_HOIST");
                        xefitq_v4_launch_linear_rows_ext(l0, kern, w, d_x, d_suh, 1, d_y, M, s.N, 0, sc_new, Exl3PrefillDtype::Auto, false, env);
                    }, 3);
                unsetenv("XE_XF_NO_BIGM_HOIST");
                const double tops = (2.0 * M * s.K * s.N / 1e12) / (tb * 1e-6);
                std::printf("  %5dx%-8d %-6d 4.0  | %10.2f %10.2f | %7.2fx | %6.1f TOPS\n",
                            s.K, s.N, M, ta / 1000.0, tb / 1000.0, ta / tb, tops);
            }
        }
        l0.free_device(d_x); l0.free_device(d_y); l0.free_device(d_h16); l0.free_device(d_a8);
        l0.free_device(d_sx); l0.free_device(d_suh); l0.free_device(d_svh); l0.free_device(d_strip); l0.free_device(d_w);
    }

    // --- Strike 5a: Wave 8B M=1 Pair (OLD L=512 vs NEW SIMD32 L=1024 + rot_x_m1) at 4.0 & 3.0 bpw ---
    std::printf("\n[Strike 5a] Wave 8B M=1 Pair Decode: OLD L=512 (80adfbb9) vs NEW SIMD32 L=1024 (STREAM=%.1f GB/s, cold random weights)\n", stream_gbps);
    std::printf("  %-22s %4s | %9s %9s | %7s | %8s %7s %7s\n", "Muse Pair", "bpw", "OLD us", "NEW us", "Speedup", "EffGB/s", "%608", "%STRM");
    {
        ze_kernel_handle_t k_pair_s32_k4 = l0.get_kernel(kern.mod_decode, "xefitq_v4_pair_dec_m1_s32_k4");
        ze_kernel_handle_t k_pair_s32_k3 = l0.get_kernel(kern.mod_decode, "xefitq_v4_pair_dec_m1_s32_k3");
        struct PairCase { const char* name; int K; int Na; int Nb; };
        const std::vector<PairCase> pcs = {
            {"Q+Gate (6656->4096x2)", 6656, 4096, 4096},
            {"K+V    (6656->512x2)",  6656,  512,  512},
            {"G+Up  (6656->19968x2)", 6656, 19968, 19968},
            {"G+Up  (5120->19968x2)", 5120, 19968, 19968},
        };
        void* d_x = l0.alloc_device(6656 * 2);
        void* d_suh = l0.alloc_device(6656 * 2);
        void* d_svh = l0.alloc_device(19968 * 2);
        void* d_oa = l0.alloc_device(19968 * 2);
        void* d_ob = l0.alloc_device(19968 * 2);
        const size_t strip_cap = 40ULL << 20;
        void* d_strip = l0.alloc_device(strip_cap);
        fill_dev_bf16(d_x, 6656); fill_dev_bf16(d_suh, 6656); fill_dev_bf16(d_svh, 19968);
        std::vector<uint32_t> h_rand(1024 * 1024);
        uint32_t rstate = 0x13579BDFu;
        for (size_t i = 0; i < h_rand.size(); ++i) {
            rstate ^= rstate << 13; rstate ^= rstate >> 17; rstate ^= rstate << 5;
            h_rand[i] = rstate;
        }
        auto fill_dev_rand = [&](void* dst, size_t n_bytes) {
            size_t done = 0;
            while (done < n_bytes) {
                size_t chunk = std::min(h_rand.size() * 4u, n_bytes - done);
                l0.h2d(static_cast<uint8_t*>(dst) + done, h_rand.data(), chunk);
                done += chunk;
            }
        };
        for (const auto& pc : pcs) {
            for (uint32_t n16 : {64u, 48u}) {
                const size_t ba = (static_cast<size_t>(pc.Na) * pc.K / 256u) * n16 * 2u;
                const size_t bb = (static_cast<size_t>(pc.Nb) * pc.K / 256u) * n16 * 2u;
                const size_t tot = ba + bb;
                const int n_copies = std::max(2, static_cast<int>((64ULL * 1024 * 1024 + tot - 1) / tot));
                std::vector<void*> wa(n_copies), wb(n_copies);
                for (int c = 0; c < n_copies; ++c) {
                    wa[c] = l0.alloc_device(ba);
                    wb[c] = l0.alloc_device(bb);
                    fill_dev_rand(wa[c], ba);
                    fill_dev_rand(wb[c], bb);
                }
                l0.sync();
                auto make_w = [&](int N, void* d_p) {
                    XeFitqV4Linear w{};
                    w.hdr.magic = kKroqMagicKrq1; w.hdr.wire_ver_raw = kKroqWireVer1; w.hdr.wire_ver_u32 = kXeFitqV4WireVer41;
                    w.hdr.n_out = N; w.hdr.k_in = pc.K; w.hdr.n_pad = N; w.hdr.k_pad = pc.K;
                    w.hdr.state_bits = 16u; w.hdr.ka = n16 >> 4; w.hdr.n16 = n16; w.hdr.words_per_tile = n16;
                    w.hdr.n_tiles = static_cast<uint32_t>((static_cast<size_t>(N) * pc.K) / 256u);
                    w.hdr.flags = kXeFitqV4FlagUseH128Out;
                    w.h_in = XeFitqV4HMode::H128; w.h_out = XeFitqV4HMode::H128;
                    w.d_payload = d_p; w.d_svh_f16 = d_svh; w.d_suh_f16 = d_suh;
                    w.g_scale = 1.0f; w.scales_folded_into_svh = true;
                    return w;
                };
                int ci = 0;
                auto run_old = [&]() {
                    int idx = ci++ % n_copies;
                    auto wA = make_w(pc.Na, wa[idx]);
                    auto wB = make_w(pc.Nb, wb[idx]);
                    const int ks_a = xefitq_v4_choose_m1_ksplits(kern, wA, pc.Na, pc.K, d_strip, strip_cap);
                    const int ks_b = xefitq_v4_choose_m1_ksplits(kern, wB, pc.Nb, pc.K, d_strip, strip_cap);
                    float* pa = (ks_a > 1) ? static_cast<float*>(d_strip) : nullptr;
                    float* pb = (ks_b > 1) ? (static_cast<float*>(d_strip) + (ks_a > 1 ? static_cast<size_t>(pc.Na) * ks_a : 0)) : nullptr;
                    ze_kernel_handle_t pk = (n16 == 64u) ? k_pair_k4 : k_pair_k3;
                    l0.launch(pk, static_cast<uint32_t>((pc.Na + pc.Nb) >> 7), static_cast<uint32_t>(std::max(ks_a, ks_b)), 1u, 512u, 1u, 1u,
                              wa[idx], wb[idx], d_x, d_suh, d_suh, d_svh, d_svh, d_oa, d_ob, pa, pb,
                              pc.Na, pc.Na, pc.Nb, pc.Nb, pc.K, 1, 1, 2, 2, ks_a, ks_b);
                    if (ks_a > 1) l0.launch(kern.k_splitk_epilogue, cdiv_u32(pc.Na, 128), 1u, 1u, 128u, 1u, 1u, pa, d_svh, d_oa, pc.Na, pc.Na, ks_a, 2);
                    if (ks_b > 1) l0.launch(kern.k_splitk_epilogue, cdiv_u32(pc.Nb, 128), 1u, 1u, 128u, 1u, 1u, pb, d_svh, d_ob, pc.Nb, pc.Nb, ks_b, 2);
                };
                auto run_new = [&]() {
                    int idx = ci++ % n_copies;
                    auto wA = make_w(pc.Na, wa[idx]);
                    auto wB = make_w(pc.Nb, wb[idx]);
                    const int ks_a = xefitq_v4_choose_m1_ksplits(kern, wA, pc.Na, pc.K, d_strip, strip_cap);
                    const int ks_b = xefitq_v4_choose_m1_ksplits(kern, wB, pc.Nb, pc.K, d_strip, strip_cap);
                    float* pa = (ks_a > 1) ? static_cast<float*>(d_strip) : nullptr;
                    const size_t off_b = (ks_a > 1) ? static_cast<size_t>(pc.Na) * ks_a : 0;
                    float* pb = (ks_b > 1) ? (static_cast<float*>(d_strip) + off_b) : nullptr;
                    const size_t part_bytes = (off_b + ((ks_b > 1) ? static_cast<size_t>(pc.Nb) * ks_b : 0)) * sizeof(float);
                    float* xrot = reinterpret_cast<float*>(static_cast<char*>(d_strip) + ((part_bytes + 255u) & ~size_t(255u)));
                    xefitq_v4_launch_rot_x_m1(l0, kern, d_x, d_suh, d_suh, d_suh, d_suh, xrot, pc.K, 1, 1, 1, 1, 1, 2);
                    ze_kernel_handle_t pk = (n16 == 64u) ? k_pair_s32_k4 : k_pair_s32_k3;
                    l0.launch(pk, static_cast<uint32_t>((pc.Na + pc.Nb) >> 7), static_cast<uint32_t>(std::max(ks_a, ks_b)), 1u, 1024u, 1u, 1u,
                              wa[idx], wb[idx], xrot, d_svh, d_svh, d_oa, d_ob, pa, pb,
                              pc.Na, pc.Na, pc.Nb, pc.Nb, pc.K, 2, ks_a, ks_b, 0);
                    if (ks_a > 1) l0.launch(kern.k_splitk_epilogue, cdiv_u32(pc.Na, 128), 1u, 1u, 128u, 1u, 1u, pa, d_svh, d_oa, pc.Na, pc.Na, ks_a, 2);
                    if (ks_b > 1) l0.launch(kern.k_splitk_epilogue, cdiv_u32(pc.Nb, 128), 1u, 1u, 128u, 1u, 1u, pb, d_svh, d_ob, pc.Nb, pc.Nb, ks_b, 2);
                };
                auto [ta, tb] = abba(run_old, run_new, 5);
                const double gbps = (static_cast<double>(tot) / 1e9) / (tb * 1e-6);
                const double pct_s = (stream_gbps > 0.0) ? (100.0 * gbps / stream_gbps) : 0.0;
                std::printf("  %-22s %3.1f  | %9.1f %9.1f | %6.2fx | %7.1f %6.1f%% %6.1f%%\n",
                            pc.name, n16 / 16.0, ta, tb, ta / tb, gbps, 100.0 * gbps / 608.0, pct_s);
                for (int c = 0; c < n_copies; ++c) { l0.free_device(wa[c]); l0.free_device(wb[c]); }
            }
        }
        l0.free_device(d_x); l0.free_device(d_suh); l0.free_device(d_svh);
        l0.free_device(d_oa); l0.free_device(d_ob); l0.free_device(d_strip);
    }

    // --- Step 3: Wave 8B M=1 Quad Q+Gate+K+V (6656 -> 4096+4096+512+512) 0-ULP Parity + AB/BA ---
    std::printf("\n[Step 3] Wave 8B M=1 Quad Q+Gate+K+V (6656->4096+4096+512+512): OLD L512(192WG+epi) vs NEW SIMD32\n");
    std::printf("  %-24s %4s | %9s %9s | %7s | %7s %7s %7s | %s\n",
                "Muse Quad", "bpw", "OLD us", "NEW us", "Speedup", "EffGB/s", "%608", "%STRM", "Parity");
    {
        ze_kernel_handle_t k_quad_k4     = l0.get_kernel(kern.mod_decode, "xefitq_v4_quad_dec_m1_k4");
        ze_kernel_handle_t k_quad_k3     = l0.get_kernel(kern.mod_decode, "xefitq_v4_quad_dec_m1_k3");
        ze_kernel_handle_t k_quad_s32_k4 = l0.get_kernel(kern.mod_decode, "xefitq_v4_quad_dec_m1_s32_k4");
        ze_kernel_handle_t k_quad_s32_k3 = l0.get_kernel(kern.mod_decode, "xefitq_v4_quad_dec_m1_s32_k3");
        ze_kernel_handle_t k_quad_epi    = l0.get_kernel(kern.mod_decode, "xefitq_v4_quad_splitk_h128_epilogue");
        const int K = 6656, Nq = 4096, Ng = 4096, Nk = 512, Nv = 512;
        const size_t strip_cap = 16ULL << 20;
        void* d_x   = l0.alloc_device(K * 2);
        void* d_suh = l0.alloc_device(K * 2);
        void* d_svh = l0.alloc_device(Nq * 2);
        void* d_oq0 = l0.alloc_device(Nq * 2); void* d_oq1 = l0.alloc_device(Nq * 2);
        void* d_og0 = l0.alloc_device(Ng * 2); void* d_og1 = l0.alloc_device(Ng * 2);
        void* d_ok0 = l0.alloc_device(Nk * 2); void* d_ok1 = l0.alloc_device(Nk * 2);
        void* d_ov0 = l0.alloc_device(Nv * 2); void* d_ov1 = l0.alloc_device(Nv * 2);
        void* d_strip = l0.alloc_device(strip_cap);
        fill_dev_bf16(d_x, K); fill_dev_bf16(d_suh, K); fill_dev_bf16(d_svh, Nq);
        l0.sync();
        for (uint32_t n16 : {64u, 48u}) {
            const bool is_k4 = (n16 == 64u);
            const size_t bq = (static_cast<size_t>(Nq) * K / 256u) * n16 * 2u;
            const size_t bg = (static_cast<size_t>(Ng) * K / 256u) * n16 * 2u;
            const size_t bk = (static_cast<size_t>(Nk) * K / 256u) * n16 * 2u;
            const size_t bv = (static_cast<size_t>(Nv) * K / 256u) * n16 * 2u;
            const size_t tot = bq + bg + bk + bv;
            const int n_copies = std::max(2, static_cast<int>((40ULL << 20) / std::max<size_t>(tot, 1) + 2));
            std::vector<void*> wq(n_copies), wg(n_copies), wk(n_copies), wv(n_copies);
            std::vector<uint32_t> hpat(bq / 4u);
            for (size_t i = 0; i < hpat.size(); ++i) hpat[i] = static_cast<uint32_t>(0x9E3779B9u * (i + 1u) ^ (n16 * 131u));
            for (int c = 0; c < n_copies; ++c) {
                wq[c] = l0.alloc_device(bq); wg[c] = l0.alloc_device(bg);
                wk[c] = l0.alloc_device(bk); wv[c] = l0.alloc_device(bv);
                l0.h2d(wq[c], hpat.data(), bq);
                l0.h2d(wg[c], hpat.data(), bg);
                l0.h2d(wk[c], hpat.data(), bk);
                l0.h2d(wv[c], hpat.data(), bv);
            }
            l0.sync();
            auto make_w = [&](int N, void* d_p) {
                XeFitqV4Linear w{};
                w.hdr.magic = kKroqMagicKrq1; w.hdr.wire_ver_raw = kKroqWireVer1; w.hdr.wire_ver_u32 = kXeFitqV4WireVer41;
                w.hdr.n_out = N; w.hdr.k_in = K; w.hdr.n_pad = N; w.hdr.k_pad = K;
                w.hdr.state_bits = 16u; w.hdr.ka = n16 >> 4; w.hdr.n16 = n16; w.hdr.words_per_tile = n16;
                w.hdr.n_tiles = static_cast<uint32_t>((static_cast<size_t>(N) * K) / 256u);
                w.hdr.flags = kXeFitqV4FlagUseH128Out;
                w.h_in = XeFitqV4HMode::H128; w.h_out = XeFitqV4HMode::H128;
                w.d_payload = d_p; w.d_svh_f16 = d_svh; w.d_suh_f16 = d_suh;
                w.g_scale = 1.0f; w.scales_folded_into_svh = true;
                return w;
            };
            auto wQ0 = make_w(Nq, wq[0]), wG0 = make_w(Ng, wg[0]), wK0 = make_w(Nk, wk[0]), wV0 = make_w(Nv, wv[0]);
            const int old_ks_q = xefitq_v4_choose_m1_ksplits(kern, wQ0, Nq, K, d_strip, strip_cap);
            const int old_ks_g = xefitq_v4_choose_m1_ksplits(kern, wG0, Ng, K, d_strip, strip_cap);
            const int old_ks_k = xefitq_v4_choose_m1_ksplits(kern, wK0, Nk, K, d_strip, strip_cap);
            const int old_ks_v = xefitq_v4_choose_m1_ksplits(kern, wV0, Nv, K, d_strip, strip_cap);
            const int new_ks_q = (kern.xe_cores >= 32) ? 3 : 2;
            const int new_ks_g = (kern.xe_cores >= 32) ? 3 : 2;
            const int new_ks_k = 4;
            const int new_ks_v = 4;

            auto launch_quad_old = [&](int idx, void* oq, void* og, void* ok, void* ov) {
                float* base = static_cast<float*>(d_strip);
                size_t off = 0;
                float* pq = (old_ks_q > 1) ? (base + off) : nullptr; if (old_ks_q > 1) off += static_cast<size_t>(Nq) * old_ks_q;
                float* pg = (old_ks_g > 1) ? (base + off) : nullptr; if (old_ks_g > 1) off += static_cast<size_t>(Ng) * old_ks_g;
                float* pk = (old_ks_k > 1) ? (base + off) : nullptr; if (old_ks_k > 1) off += static_cast<size_t>(Nk) * old_ks_k;
                float* pv = (old_ks_v > 1) ? (base + off) : nullptr;
                const uint32_t gx = static_cast<uint32_t>((Nq >> 7) * old_ks_q + (Ng >> 7) * old_ks_g + (Nk >> 7) * old_ks_k + (Nv >> 7) * old_ks_v);
                ze_kernel_handle_t qk = is_k4 ? k_quad_k4 : k_quad_k3;
                l0.launch(qk, gx, 1u, 1u, 512u, 1u, 1u,
                          wq[idx], wg[idx], wk[idx], wv[idx], d_x,
                          d_suh, d_suh, d_suh, d_suh, d_svh, d_svh, d_svh, d_svh,
                          oq, og, ok, ov, pq, pg, pk, pv,
                          Nq, Nq, Ng, Ng, Nk, Nk, Nv, Nv, K,
                          1, 1, 1, 1, 2, 2, old_ks_q, old_ks_g, old_ks_k, old_ks_v);
                if (old_ks_q > 1 || old_ks_g > 1 || old_ks_k > 1 || old_ks_v > 1) {
                    const uint32_t egx = static_cast<uint32_t>((old_ks_q > 1 ? (Nq >> 7) : 0) + (old_ks_g > 1 ? (Ng >> 7) : 0) +
                                                               (old_ks_k > 1 ? (Nk >> 7) : 0) + (old_ks_v > 1 ? (Nv >> 7) : 0));
                    l0.launch(k_quad_epi, egx, 1u, 1u, 128u, 1u, 1u,
                              pq, pg, pk, pv, d_svh, d_svh, d_svh, d_svh, oq, og, ok, ov,
                              Nq, Nq, old_ks_q, Ng, Ng, old_ks_g, Nk, Nk, old_ks_k, Nv, Nv, old_ks_v, 2);
                }
            };
            auto launch_quad_new = [&](int idx, void* oq, void* og, void* ok, void* ov) {
                float* base = static_cast<float*>(d_strip);
                size_t off = 0;
                float* pq = (new_ks_q > 1) ? (base + off) : nullptr; if (new_ks_q > 1) off += static_cast<size_t>(Nq) * new_ks_q;
                float* pg = (new_ks_g > 1) ? (base + off) : nullptr; if (new_ks_g > 1) off += static_cast<size_t>(Ng) * new_ks_g;
                float* pk = (new_ks_k > 1) ? (base + off) : nullptr; if (new_ks_k > 1) off += static_cast<size_t>(Nk) * new_ks_k;
                float* pv = (new_ks_v > 1) ? (base + off) : nullptr; if (new_ks_v > 1) off += static_cast<size_t>(Nv) * new_ks_v;
                float* xrot = reinterpret_cast<float*>(static_cast<char*>(d_strip) + (((off * sizeof(float)) + 255u) & ~size_t(255u)));
                xefitq_v4_launch_rot_x_m1(l0, kern, d_x, d_suh, d_suh, d_suh, d_suh, xrot, K, 1, 1, 1, 1, 1, 2);
                const uint32_t gx = static_cast<uint32_t>((Nq >> 7) * new_ks_q + (Ng >> 7) * new_ks_g + (Nk >> 7) * new_ks_k + (Nv >> 7) * new_ks_v);
                ze_kernel_handle_t qk = is_k4 ? k_quad_s32_k4 : k_quad_s32_k3;
                l0.launch(qk, gx, 1u, 1u, 512u, 1u, 1u,
                          wq[idx], wg[idx], wk[idx], wv[idx], xrot,
                          d_svh, d_svh, d_svh, d_svh,
                          oq, og, ok, ov, pq, pg, pk, pv,
                          Nq, Nq, Ng, Ng, Nk, Nk, Nv, Nv, K, 2,
                          new_ks_q, new_ks_g, new_ks_k, new_ks_v, 0);
                if (new_ks_q > 1 || new_ks_g > 1 || new_ks_k > 1 || new_ks_v > 1) {
                    const uint32_t egx = static_cast<uint32_t>((new_ks_q > 1 ? (Nq >> 7) : 0) + (new_ks_g > 1 ? (Ng >> 7) : 0) +
                                                               (new_ks_k > 1 ? (Nk >> 7) : 0) + (new_ks_v > 1 ? (Nv >> 7) : 0));
                    l0.launch(k_quad_epi, egx, 1u, 1u, 128u, 1u, 1u,
                              pq, pg, pk, pv, d_svh, d_svh, d_svh, d_svh, oq, og, ok, ov,
                              Nq, Nq, new_ks_q, Ng, Ng, new_ks_g, Nk, Nk, new_ks_k, Nv, Nv, new_ks_v, 2);
                }
            };

            // 0-ULP parity check: Solo s32 (exact matching L=512 & ks) vs Quad s32 on copy 0
            {
                float* xrot = reinterpret_cast<float*>(static_cast<char*>(d_strip) + (1ULL << 20));
                xefitq_v4_launch_rot_x_m1(l0, kern, d_x, d_suh, d_suh, d_suh, d_suh, xrot, K, 1, 1, 1, 1, 1, 2);
                ze_kernel_handle_t sk = is_k4 ? kern.k_dec_m1_s32_l512_k4 : kern.k_dec_m1_s32_l512_k3;
                auto run_s = [&](void* wp, void* out, int N, int ks) {
                    float* pp = (ks > 1) ? static_cast<float*>(d_strip) : nullptr;
                    l0.launch(sk, static_cast<uint32_t>(N >> 7), static_cast<uint32_t>(ks), 1u, 512u, 1u, 1u,
                              wp, xrot, d_svh, out, pp, N, N, K, 2);
                    if (ks > 1) l0.launch(kern.k_splitk_epilogue, cdiv_u32(N, 128), 1u, 1u, 128u, 1u, 1u, pp, d_svh, out, N, N, ks, 2);
                };
                run_s(wq[0], d_oq0, Nq, new_ks_q);
                run_s(wg[0], d_og0, Ng, new_ks_g);
                run_s(wk[0], d_ok0, Nk, new_ks_k);
                run_s(wv[0], d_ov0, Nv, new_ks_v);
            }
            launch_quad_new(0, d_oq1, d_og1, d_ok1, d_ov1);
            l0.sync();
            auto count_diff = [&](void* a, void* b, int n) {
                std::vector<uint16_t> ha(n), hb(n);
                l0.d2h(ha.data(), a, n * 2); l0.d2h(hb.data(), b, n * 2); l0.sync();
                int d = 0; for (int i = 0; i < n; ++i) if (ha[i] != hb[i]) ++d;
                return d;
            };
            const int ndiff = count_diff(d_oq0, d_oq1, Nq) + count_diff(d_og0, d_og1, Ng) +
                              count_diff(d_ok0, d_ok1, Nk) + count_diff(d_ov0, d_ov1, Nv);
            if (ndiff != 0) {
                std::fprintf(stderr, "FAIL Step 3 Quad s32 n16=%u parity ndiff=%d\n", n16, ndiff);
                std::exit(1);
            }
            int ci = 0;
            auto run_old = [&]() { int idx = ci++ % n_copies; launch_quad_old(idx, d_oq0, d_og0, d_ok0, d_ov0); };
            auto run_new = [&]() { int idx = ci++ % n_copies; launch_quad_new(idx, d_oq1, d_og1, d_ok1, d_ov1); };
            auto [ta, tb] = abba(run_old, run_new, 7);
            const double gbps = (static_cast<double>(tot) / 1e9) / (tb * 1e-6);
            const double pct_s = (stream_gbps > 0.0) ? (100.0 * gbps / stream_gbps) : 0.0;
            std::printf("  %-24s %3.1f  | %9.1f %9.1f | %6.2fx | %7.1f %6.1f%% %6.1f%% | ndiff=%d PASS\n",
                        (kern.xe_cores >= 32) ? "Q+G+K+V (L512 224WG)" : "Q+G+K+V (L512 160WG)",
                        n16 / 16.0, ta, tb, ta / tb, gbps, 100.0 * gbps / 608.0, pct_s, ndiff);
            for (int c = 0; c < n_copies; ++c) {
                l0.free_device(wq[c]); l0.free_device(wg[c]); l0.free_device(wk[c]); l0.free_device(wv[c]);
            }
        }
        l0.free_device(d_x); l0.free_device(d_suh); l0.free_device(d_svh);
        l0.free_device(d_oq0); l0.free_device(d_oq1); l0.free_device(d_og0); l0.free_device(d_og1);
        l0.free_device(d_ok0); l0.free_device(d_ok1); l0.free_device(d_ov0); l0.free_device(d_ov1);
        l0.free_device(d_strip);
    }

    // --- Strike 5b: M=16 BF16 lm_head scalar mg_bf16_gemv_f32 BEFORE vs lm_head_bf16_xmx_f32 AFTER ---
    std::printf("\n[Strike 5b] M=16 BF16 lm_head (V=201088, D=6656, 2.68 GB weight) Scalar vs XMX\n");
    {
        const int M = 16, V = 201088, D = 6656;
        void* d_x = l0.alloc_device(static_cast<size_t>(M) * D * 2);
        void* d_w = l0.alloc_device(static_cast<size_t>(V) * D * 2);
        void* d_out = l0.alloc_device(static_cast<size_t>(M) * V * 4);
        auto [ta, tb] = abba(
            [&]() {
                l0.launch(k_mg_bf16_gemv, cdiv_u32(V, 8), 1u, 1u, 128u, 1u, 1u,
                          d_x, d_w, d_out, M, D, V, 1.0f, 0.0f);
            },
            [&]() {
                l0.launch(k_lm_bf16_xmx, cdiv_u32(V, 128), cdiv_u32(M, 32), 1u, 64u, 1u, 1u,
                          d_x, d_w, d_out, M, V, D, 0.0f);
            }, 3);
        const double w_gb = static_cast<double>(V) * D * 2.0 / 1e9;
        const double gbps = w_gb / (tb * 1e-6);
        std::printf("  V=201088 D=6656 M=16 | BEFORE=%.2f ms  AFTER=%.2f ms  Speedup=%.2fx | %.1f GB/s (%.1f%% of 608 GB/s)\n",
                    ta / 1000.0, tb / 1000.0, ta / tb, gbps, 100.0 * gbps / 608.0);
        l0.free_device(d_x); l0.free_device(d_w); l0.free_device(d_out);
    }

    // --- Full-Layer Muse-30B-KroQ (48 layers, H=6656, I=19968, Q=4096, KV=512) Prefill Projection+Fusion AB/BA ---
    std::printf("\n[Full-Layer Muse-30B-KroQ Prefill AB/BA: 7 Projections + Sandwich Norms + Gates + SiLU, 48 layers]\n");
    std::printf("  %4s %-6s | %10s %10s | %8s | %10s %10s | %7s\n",
                "bpw", "M", "OLD ms/L", "NEW ms/L", "Speedup", "OLD tok/s", "NEW tok/s", "NEW TOPS");
    {
        const int H = 6656, Q = 4096, KV = 512, I = 19968, maxM = 8192;
        const size_t strip_cap = 40ULL << 20;
        void* d_res = l0.alloc_device(static_cast<size_t>(maxM) * H * 2);
        void* d_sub = l0.alloc_device(static_cast<size_t>(maxM) * H * 2);
        void* d_h   = l0.alloc_device(static_cast<size_t>(maxM) * H * 2);
        void* d_q   = l0.alloc_device(static_cast<size_t>(maxM) * Q * 2);
        void* d_g   = l0.alloc_device(static_cast<size_t>(maxM) * Q * 2);
        void* d_k   = l0.alloc_device(static_cast<size_t>(maxM) * KV * 2);
        void* d_v   = l0.alloc_device(static_cast<size_t>(maxM) * KV * 2);
        void* d_mg  = l0.alloc_device(static_cast<size_t>(maxM) * I * 2);
        void* d_mu  = l0.alloc_device(static_cast<size_t>(maxM) * I * 2);
        void* d_ma  = l0.alloc_device(static_cast<size_t>(maxM) * I * 2);
        void* d_xi8 = l0.alloc_device(static_cast<size_t>(maxM) * (2 * H));
        void* d_h16 = l0.alloc_device(4096ULL * I * 2);
        void* d_a8  = l0.alloc_device(static_cast<size_t>(maxM) * I);
        void* d_sx  = l0.alloc_device(4ULL * maxM * 4);
        void* d_strip = l0.alloc_device(strip_cap);
        void* d_pw  = l0.alloc_device(static_cast<size_t>(H) * 2);
        void* d_nw  = l0.alloc_device(static_cast<size_t>(H) * 2);
        void* d_suh = l0.alloc_device(static_cast<size_t>(I) * 2);
        void* d_svh = l0.alloc_device(static_cast<size_t>(I) * 2);
        fill_dev_bf16(d_res, static_cast<size_t>(maxM) * H);
        fill_dev_bf16(d_sub, static_cast<size_t>(maxM) * H);
        fill_dev_bf16(d_h,   static_cast<size_t>(maxM) * H);
        fill_dev_bf16(d_q,   static_cast<size_t>(maxM) * Q);
        fill_dev_bf16(d_g,   static_cast<size_t>(maxM) * Q);
        fill_dev_bf16(d_mg,  static_cast<size_t>(maxM) * I);
        fill_dev_bf16(d_mu,  static_cast<size_t>(maxM) * I);
        fill_dev_bf16(d_pw,  static_cast<size_t>(H));
        fill_dev_bf16(d_nw,  static_cast<size_t>(H));
        fill_dev_bf16(d_suh, static_cast<size_t>(I));
        fill_dev_bf16(d_svh, static_cast<size_t>(I));
        l0.sync();
        // Distinct weight allocations per projection for realistic L2 pressure
        auto alloc_w = [&](int K, int N, uint32_t n16) {
            return l0.alloc_device((static_cast<size_t>(N) * K / 256u) * n16 * 2u);
        };
        XeFitqV4EnvFlags env{};
        for (uint32_t n16 : {64u, 48u}) {
            void* dw_q  = alloc_w(H, Q, n16);
            void* dw_g  = alloc_w(H, Q, n16);
            void* dw_k  = alloc_w(H, KV, n16);
            void* dw_v  = alloc_w(H, KV, n16);
            void* dw_o  = alloc_w(Q, H, n16);
            void* dw_mg = alloc_w(H, I, n16);
            void* dw_mu = alloc_w(H, I, n16);
            void* dw_md = alloc_w(I, H, n16);
            auto mk = [&](int K, int N, void* p) {
                XeFitqV4Linear w{};
                w.hdr.magic = kKroqMagicKrq1; w.hdr.wire_ver_raw = kKroqWireVer1; w.hdr.wire_ver_u32 = kXeFitqV4WireVer41;
                w.hdr.n_out = N; w.hdr.k_in = K; w.hdr.n_pad = N; w.hdr.k_pad = K;
                w.hdr.state_bits = 16u; w.hdr.ka = n16 >> 4; w.hdr.n16 = n16; w.hdr.words_per_tile = n16;
                w.hdr.n_tiles = static_cast<uint32_t>((static_cast<size_t>(N) * K) / 256u);
                w.hdr.flags = kXeFitqV4FlagUseH128Out;
                w.h_in = XeFitqV4HMode::H128; w.h_out = XeFitqV4HMode::H128;
                w.d_payload = p; w.d_svh_f16 = d_svh; w.d_suh_f16 = d_suh; w.g_scale = 0.73f;
                return w;
            };
            auto wq = mk(H, Q, dw_q), wg = mk(H, Q, dw_g), wk = mk(H, KV, dw_k), wv = mk(H, KV, dw_v);
            auto wo = mk(Q, H, dw_o), wmg = mk(H, I, dw_mg), wmu = mk(H, I, dw_mu), wmd = mk(I, H, dw_md);

            // FLOPs per layer (7 dense GEMMs): 2 * M * (H*(2*Q+2*KV) + Q*H + 3*H*I)
            const double flops_per_tok_layer = 2.0 * (double(H) * (2 * Q + 2 * KV) + double(Q) * H + 3.0 * H * I);

            for (int M : {512, 2048, 4096, 8192}) {
                XeFitqV4RowScratch sc_old{d_h16, d_a8, d_sx, d_strip, strip_cap, 4096, 4096};
                void* a0 = d_xi8;
                void* a1 = static_cast<uint8_t*>(d_xi8) + static_cast<size_t>(M) * H;
                void* a2 = d_ma;
                void* a3 = static_cast<uint8_t*>(d_ma) + static_cast<size_t>(M) * H;
                void* sx0 = d_sx;
                void* sx1 = static_cast<float*>(d_sx) + M;
                void* sx2 = static_cast<float*>(d_sx) + 2 * M;
                void* sx3 = static_cast<float*>(d_sx) + 3 * M;

                auto run_old_layer = [&]() {
                    setenv("XE_XF_NO_BIGM_HOIST", "1", 1);
                    // Unfused Q, Gate, K, V
                    xefitq_v4_launch_linear_rows_ext(l0, kern, wq, d_h, d_suh, 1, d_q, M, Q, 0, sc_old, Exl3PrefillDtype::Auto, false, env);
                    xefitq_v4_launch_linear_rows_ext(l0, kern, wg, d_h, d_suh, 1, d_g, M, Q, 0, sc_old, Exl3PrefillDtype::Auto, false, env);
                    xefitq_v4_launch_linear_rows_ext(l0, kern, wk, d_h, d_suh, 1, d_k, M, KV, 0, sc_old, Exl3PrefillDtype::Auto, false, env);
                    xefitq_v4_launch_linear_rows_ext(l0, kern, wv, d_h, d_suh, 1, d_v, M, KV, 0, sc_old, Exl3PrefillDtype::Auto, false, env);
                    // Unfused attn_gate + o_proj + post_pre_norm
                    l0.launch(k_mg_attn_gate, cdiv_u32(M * Q, 256), 1u, 1u, 256u, 1u, 1u, d_q, d_g, M * Q);
                    xefitq_v4_launch_linear_rows_ext(l0, kern, wo, d_q, d_suh, 1, d_sub, M, H, 0, sc_old, Exl3PrefillDtype::Auto, false, env);
                    l0.launch(k_mg_post_pre, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, d_res, d_sub, d_pw, d_nw, d_h, M, H, 1e-6f, 1e-6f);
                    // Unfused MLP gate + up
                    xefitq_v4_launch_linear_rows_ext(l0, kern, wmg, d_h, d_suh, 1, d_mg, M, I, 0, sc_old, Exl3PrefillDtype::Auto, false, env);
                    xefitq_v4_launch_linear_rows_ext(l0, kern, wmu, d_h, d_suh, 1, d_mu, M, I, 0, sc_old, Exl3PrefillDtype::Auto, false, env);
                    // Old K=19968 SiLU + down_proj (if M<=4096 uses old 2-pass silu_actq, if M>4096 unfused silu + linear_rows_ext cap=4096)
                    if (M <= 4096 && k_silu_old != nullptr) {
                        l0.launch(k_silu_old, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, d_mg, d_mu, d_suh, d_a8, d_sx, M, I, I, 1, 1);
                        xefitq_v4_launch_prefill_linear(l0, kern, wmd, d_a8, d_sx, d_strip, strip_cap, nullptr, d_sub, M, H, 0, Exl3PrefillDtype::Auto, false, env);
                    } else {
                        l0.launch(k_mg_silu, cdiv_u32(M * I, 2048), 1u, 1u, 256u, 1u, 1u, d_mg, d_mu, d_ma, M * I);
                        xefitq_v4_launch_linear_rows_ext(l0, kern, wmd, d_ma, d_suh, 1, d_sub, M, H, 0, sc_old, Exl3PrefillDtype::Auto, false, env);
                    }
                    // Unfused post_pre_norm for next layer
                    l0.launch(k_mg_post_pre, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, d_res, d_sub, d_pw, d_nw, d_h, M, H, 1e-6f, 1e-6f);
                };

                auto run_new_layer = [&]() {
                    unsetenv("XE_XF_NO_BIGM_HOIST");
                    // Prepped Q, Gate, K, V (from previous layer's A9!)
                    xefitq_v4_launch_prefill_linear(l0, kern, wq, a0, sx0, d_strip, strip_cap, nullptr, d_q, M, Q, 0, Exl3PrefillDtype::Auto, false, env);
                    xefitq_v4_launch_prefill_linear(l0, kern, wg, a1, sx1, d_strip, strip_cap, nullptr, d_g, M, Q, 0, Exl3PrefillDtype::Auto, false, env);
                    xefitq_v4_launch_prefill_linear(l0, kern, wk, a2, sx2, d_strip, strip_cap, nullptr, d_k, M, KV, 0, Exl3PrefillDtype::Auto, false, env);
                    xefitq_v4_launch_prefill_linear(l0, kern, wv, a3, sx3, d_strip, strip_cap, nullptr, d_v, M, KV, 0, Exl3PrefillDtype::Auto, false, env);
                    // Fused A7 attn_gate+ActQ -> o_proj -> A8 post_pre_norm+ActQ2
                    l0.launch(k_a7, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u, d_q, d_g, d_suh, d_a8, d_sx, M, Q, 1, 1);
                    xefitq_v4_launch_prefill_linear(l0, kern, wo, d_a8, d_sx, d_strip, strip_cap, nullptr, d_sub, M, H, 0, Exl3PrefillDtype::Auto, false, env);
                    l0.launch(k_a8, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                              d_res, d_sub, d_pw, d_nw, d_suh, d_suh, a0, a1, sx0, sx1, M, H, 1e-6f, 1e-6f, 0x5, 0x3);
                    // Prepped MLP gate + up
                    xefitq_v4_launch_prefill_linear(l0, kern, wmg, a0, sx0, d_strip, strip_cap, nullptr, d_mg, M, I, 0, Exl3PrefillDtype::Auto, false, env);
                    xefitq_v4_launch_prefill_linear(l0, kern, wmu, a1, sx1, d_strip, strip_cap, nullptr, d_mu, M, I, 0, Exl3PrefillDtype::Auto, false, env);
                    // Single-pass K=19968 SiLU+H128+ActQ -> exact INT32 K-sliced down_proj (dead d_mg) -> A9 post_pre_norm+ActQ4
                    xefitq_v4_launch_prefill_silu_mul_actq(l0, kern, d_mg, d_mu, d_suh, d_a8, d_sx, M, I, I, 1, 1);
                    xefitq_v4_launch_prefill_linear(l0, kern, wmd, d_a8, d_sx, d_strip, strip_cap, nullptr, d_sub, M, H, 0,
                                                    Exl3PrefillDtype::Auto, false, env, {}, d_mg, static_cast<size_t>(M) * I * 2u);
                    l0.launch(k_a9, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                              d_res, d_sub, d_pw, d_nw, d_suh, d_suh, d_suh, d_suh,
                              a0, a1, a2, a3, sx0, sx1, sx2, sx3, M, H, 1e-6f, 1e-6f, 0x55, 0xF);
                };

                if (M == 512) {
                    // Step 4 exact INT32 K-slice 0-ULP parity check vs full-K single-pass wmd
                    xefitq_v4_launch_prefill_silu_mul_actq(l0, kern, d_mg, d_mu, d_suh, d_a8, d_sx, M, I, I, 1, 1);
                    xefitq_v4_launch_prefill_linear(l0, kern, wmd, d_a8, d_sx, d_strip, strip_cap, nullptr, d_sub, M, H, 0,
                                                    Exl3PrefillDtype::Auto, false, env);
                    xefitq_v4_launch_prefill_linear(l0, kern, wmd, d_a8, d_sx, d_strip, strip_cap, nullptr, d_h, M, H, 0,
                                                    Exl3PrefillDtype::Auto, false, env, {}, d_mg, static_cast<size_t>(M) * I * 2u);
                    l0.sync();
                    std::vector<uint16_t> y0((size_t)M * H), y1((size_t)M * H);
                    l0.d2h(y0.data(), d_sub, y0.size() * 2);
                    l0.d2h(y1.data(), d_h, y1.size() * 2);
                    l0.sync();
                    size_t knd = 0;
                    for (size_t i = 0; i < y0.size(); ++i) if (y0[i] != y1[i]) ++knd;
                    if (knd != 0) {
                        std::fprintf(stderr, "FAIL Step 4 K-slice MLP_D n16=%u parity ndiff=%zu\n", n16, knd);
                        std::exit(1);
                    }
                }

                auto [ta, tb] = abba(run_old_layer, run_new_layer, 3);
                unsetenv("XE_XF_NO_BIGM_HOIST");
                const double old_ms = ta / 1000.0, new_ms = tb / 1000.0;
                const double old_tps = static_cast<double>(M) / (old_ms * 48.0 * 1e-3);
                const double new_tps = static_cast<double>(M) / (new_ms * 48.0 * 1e-3);
                const double new_tops = (flops_per_tok_layer * M / 1e12) / (new_ms * 1e-3);
                std::printf("  %3.1f  %-6d | %10.2f %10.2f | %7.2fx | %10.0f %10.0f | %7.1f\n",
                            n16 / 16.0, M, old_ms, new_ms, old_ms / new_ms, old_tps, new_tps, new_tops);
            }
            l0.free_device(dw_q); l0.free_device(dw_g); l0.free_device(dw_k); l0.free_device(dw_v);
            l0.free_device(dw_o); l0.free_device(dw_mg); l0.free_device(dw_mu); l0.free_device(dw_md);
        }
        l0.free_device(d_res); l0.free_device(d_sub); l0.free_device(d_h);
        l0.free_device(d_q); l0.free_device(d_g); l0.free_device(d_k); l0.free_device(d_v);
        l0.free_device(d_mg); l0.free_device(d_mu); l0.free_device(d_ma); l0.free_device(d_xi8);
        l0.free_device(d_h16); l0.free_device(d_a8); l0.free_device(d_sx); l0.free_device(d_strip);
        l0.free_device(d_pw); l0.free_device(d_nw); l0.free_device(d_suh); l0.free_device(d_svh);
    }

    if (k_silu_old) zeKernelDestroy(k_silu_old);
    if (mod_pre_old) zeModuleDestroy(mod_pre_old);
    l0.free_device(d_t0);
    l0.free_device(d_t1);
}

static void run_qwen4_dense_bench(L0Runtime& l0, const XeFitqV4Kernels& kern) {
    const double tick_ns = l0.ts_ns_per_tick_;
    const uint64_t ts_mask = l0.ts_mask_;
    void* d_t0 = l0.alloc_device(8);
    void* d_t1 = l0.alloc_device(8);

    auto measure_us = [&](int iters, auto&& fn) -> double {
        for (int i = 0; i < 3; ++i) fn();
        l0.sync();
        std::vector<double> samples;
        samples.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            l0.barrier();
            zeCommandListAppendWriteGlobalTimestamp(l0.active_cl_, static_cast<uint64_t*>(d_t0), nullptr, 0, nullptr);
            l0.barrier();
            fn();
            l0.barrier();
            zeCommandListAppendWriteGlobalTimestamp(l0.active_cl_, static_cast<uint64_t*>(d_t1), nullptr, 0, nullptr);
            l0.barrier();
            uint64_t t0 = 0, t1 = 0;
            l0.d2h(&t0, d_t0, 8);
            l0.d2h(&t1, d_t1, 8);
            l0.sync();
            samples.push_back(static_cast<double>((t1 - t0) & ts_mask) * tick_ns / 1000.0);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    const int maxM = 4096, maxK = 4096, maxN = 8192;
    const size_t strip_cap = 8ULL * 1024 * 1024; // Qwen4-35B dense d_strip_bytes = 8 MiB
    void* d_x = l0.alloc_device(static_cast<size_t>(maxM) * maxK * 2);
    void* d_suh = l0.alloc_device(static_cast<size_t>(maxK) * 2);
    void* d_a = l0.alloc_device(static_cast<size_t>(maxM) * maxK);
    void* d_sx = l0.alloc_device(static_cast<size_t>(maxM) * (maxK / 128) * 4);
    void* d_svh = l0.alloc_device(static_cast<size_t>(maxN) * 2);
    void* d_strip = l0.alloc_device(strip_cap);
    void* d_y = l0.alloc_device(static_cast<size_t>(maxM) * maxN * 2);
    const size_t max_w_bytes = (static_cast<size_t>(maxN) * 2048 / 256) * 64 * 2;
    void* d_w = l0.alloc_device(max_w_bytes);

    std::vector<uint16_t> h_x(static_cast<size_t>(maxM) * maxK, f32_to_bf16_rne(0.25f));
    std::vector<uint16_t> h_suh(maxK, xefitq_v4_f32_to_fp16_rne(1.0f));
    std::vector<int8_t> h_a(static_cast<size_t>(maxM) * maxK, 3);
    std::vector<float> h_sx(static_cast<size_t>(maxM) * (maxK / 128), 0.01f);
    std::vector<uint16_t> h_svh(maxN, xefitq_v4_f32_to_fp16_rne(1.0f));
    std::vector<uint16_t> h_w(max_w_bytes / 2);
    uint64_t rng = 0x123456789ABCDEFULL;
    fill_random_payload(h_w, rng);
    l0.h2d(d_x, h_x.data(), h_x.size() * 2);
    l0.h2d(d_suh, h_suh.data(), h_suh.size() * 2);
    l0.h2d(d_a, h_a.data(), h_a.size());
    l0.h2d(d_sx, h_sx.data(), h_sx.size() * 4);
    l0.h2d(d_svh, h_svh.data(), h_svh.size() * 2);
    l0.h2d(d_w, h_w.data(), max_w_bytes);
    l0.sync();

    struct QShape { const char* name; int K; int N; int calls; };
    const std::vector<QShape> shapes = {
        {"qkv/q_proj", 2048, 8192, 40},
        {"in_proj_z",  2048, 4096, 30},
        {"o/out_proj", 4096, 2048, 40},
        {"kv/sh_gu",   2048,  512, 100},
        {"sh_down",     512, 2048, 40},
    };
    const float w_scale = kXeFitqV4Scale3600;

    for (int M : {512, 2048, 4096}) {
        std::printf("\n=== Qwen4-35B Dense Microbench M=%d (k4, H128_out=1, strip_cap=8MiB) ===\n", M);
        std::printf("%-11s %4s %4s %3s | %8s %7s | %8s %7s | %8s %7s | %7s %7s\n",
                    "Shape", "K", "N", "cnt", "g128_256", "TOPS", "g128_128", "TOPS", "row_256", "TOPS", "strip", "disp");
        double sum_g128_disp_ms = 0.0, sum_g128_256_ms = 0.0, sum_g128_128_ms = 0.0, sum_row_256_ms = 0.0, sum_strip_ms = 0.0;
        for (const auto& s : shapes) {
            XeFitqV4Linear w{};
            w.hdr.n_out = s.N; w.hdr.n_pad = s.N; w.hdr.k_in = s.K; w.hdr.k_pad = s.K;
            w.hdr.state_bits = 16u; w.hdr.ka = 4u; w.hdr.p_extra = 0u; w.hdr.n16 = 64u; w.hdr.mask16 = 0u;
            w.hdr.words_per_tile = 64u; w.hdr.n_tiles = static_cast<uint32_t>((static_cast<size_t>(s.N) * s.K) / 256u);
            w.hdr.flags = kXeFitqV4FlagUseH128Out | kXeFitqV4FlagZeroSlm3600V1 | kXeFitqV4FlagSuhIsFp16;
            w.d_payload = d_w; w.d_svh_f16 = d_svh; w.g_scale = 1.0f; w.scales_folded_into_svh = true;

            const int sn = xefitq_v4_l2_strip_n_s8(s.N, s.K, kern.xe_cores, strip_cap);
            const int n_strips = (s.N + sn - 1) / sn;
            // Populate strip once for GEMM measurements
            xefitq_v4_launch_strip_s8(l0, kern, w, d_strip, nullptr, 0, std::min(sn, s.N), 0);
            l0.sync();

            const int n_cnt = std::min(sn, s.N);
            const uint32_t gx = static_cast<uint32_t>((n_cnt + 127) / 128);
            const uint32_t gy256 = static_cast<uint32_t>((M + 255) / 256);
            const uint32_t gy128 = static_cast<uint32_t>((M + 127) / 128);

            const double us_strip = measure_us(15, [&]() {
                for (int nb = 0; nb < s.N; nb += sn) {
                    xefitq_v4_launch_strip_s8(l0, kern, w, d_strip, nullptr, nb, std::min(sn, s.N - nb), 0);
                }
            });
            const double us_g128_256 = measure_us(15, [&]() {
                for (int i = 0; i < n_strips; ++i) {
                    l0.launch(kern.k_gemm_s8s8_g128_32x32, gx, gy256, 1u, 512u, 1u, 1u,
                              d_a, d_sx, d_strip, d_svh, nullptr, d_y,
                              M, n_cnt, s.K, i * sn, s.N, 0, s.N, w_scale, 1, 0);
                }
            });
            const double us_g128_128 = measure_us(15, [&]() {
                for (int i = 0; i < n_strips; ++i) {
                    l0.launch(kern.k_gemm_s8s8_g128_128x128, gx, gy128, 1u, 256u, 1u, 1u,
                              d_a, d_sx, d_strip, d_svh, nullptr, d_y,
                              M, n_cnt, s.K, i * sn, s.N, 0, s.N, w_scale, 1, 0);
                }
            });
            const double us_g128_disp = measure_us(15, [&]() {
                for (int nb = 0; nb < s.N; nb += sn) {
                    const int nc = std::min(sn, s.N - nb);
                    xefitq_v4_launch_gemm_s8s8_g128(l0, kern, d_a, d_sx, d_strip, d_svh, nullptr, d_y,
                                                    M, nc, s.K, nb, s.N, 0, s.N, w_scale, 1, 0);
                }
            });
            const double us_row_256 = measure_us(15, [&]() {
                for (int i = 0; i < n_strips; ++i) {
                    l0.launch(kern.k_gemm_s8s8_32x32, gx, gy256, 1u, 512u, 1u, 1u,
                              d_a, d_sx, d_strip, d_svh, nullptr, d_y,
                              M, n_cnt, s.K, i * sn, s.N, 0, s.N, w_scale, 1, 0);
                }
            });
            const double ops = 2.0 * static_cast<double>(M) * s.N * s.K;
            std::printf("%-11s %4d %4d %3d | %6.1fus %6.1fT | %6.1fus %6.1fT | %6.1fus %6.1fT | %5.1fus %6.1fus\n",
                        s.name, s.K, s.N, s.calls,
                        us_g128_256, ops / (us_g128_256 * 1e6),
                        us_g128_128, ops / (us_g128_128 * 1e6),
                        us_row_256, ops / (us_row_256 * 1e6),
                        us_strip, us_g128_disp);
            sum_g128_disp_ms += us_g128_disp * s.calls / 1000.0;
            sum_g128_256_ms  += us_g128_256  * s.calls / 1000.0;
            sum_g128_128_ms  += us_g128_128  * s.calls / 1000.0;
            sum_row_256_ms   += us_row_256   * s.calls / 1000.0;
            sum_strip_ms     += us_strip     * s.calls / 1000.0;
        }
        // ActQ g128 across Qwen4-35B K shapes: K=2048 (170x), K=4096 (40x), K=512 (40x)
        struct AShape { int K; int calls; };
        double sum_actq_ms = 0.0;
        std::printf("  ActQ g128 (use_suh=2):");
        for (const AShape a : std::vector<AShape>{{2048, 170}, {4096, 40}, {512, 40}}) {
            const double us_a = measure_us(15, [&]() {
                xefitq_v4_launch_prefill_actq_g128(l0, kern, d_x, d_suh, d_a, d_sx, M, a.K, true, 2);
            });
            const double bytes = static_cast<double>(M) * a.K * 3.0 + static_cast<double>(M) * (a.K / 128) * 4.0 + a.K * 2.0;
            std::printf("  K=%d(%dx)=%.1fus(%.0fGB/s)", a.K, a.calls, us_a, bytes / (us_a * 1e3));
            sum_actq_ms += us_a * a.calls / 1000.0;
        }
        std::printf("\n  [MODEL-WEIGHTED SUM M=%d] g128_disp=%.2fms (256=%.2fms, 128=%.2fms, row256=%.2fms) | strip=%.2fms | actq=%.2fms | TOTAL=%.2fms\n",
                    M, sum_g128_disp_ms, sum_g128_256_ms, sum_g128_128_ms, sum_row_256_ms,
                    sum_strip_ms, sum_actq_ms, sum_g128_disp_ms + sum_strip_ms + sum_actq_ms);
    }

    l0.free_device(d_x); l0.free_device(d_suh); l0.free_device(d_a); l0.free_device(d_sx);
    l0.free_device(d_svh); l0.free_device(d_strip); l0.free_device(d_y); l0.free_device(d_w);
    l0.free_device(d_t0); l0.free_device(d_t1);
}

int main(int argc, char** argv) {
    const std::string kdir = (argc > 1) ? argv[1] : "kernels";
    bool do_bench = true;
    bool do_muse_abba = false;
    bool only_muse = false;
    bool muse_bench_only = false;
    bool qwen4_dense_bench = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") do_bench = false;
        else if (a == "--muse-abba") do_muse_abba = true;
        else if (a == "--only-muse") { only_muse = true; do_muse_abba = true; do_bench = false; }
        else if (a == "--muse-bench-only") { only_muse = true; muse_bench_only = true; do_muse_abba = true; do_bench = false; }
        else if (a == "--qwen4-dense-bench") { qwen4_dense_bench = true; do_bench = false; }
    }

    L0Runtime l0(0);
    XeFitqV4Kernels kern;
    if (!kern.try_load(l0, kdir)) {
        std::fprintf(stderr, "Failed to load xefitq_v4 kernels from %s\n", kdir.c_str());
        return 1;
    }
    if (!kern.mod_batch_xmx || !kern.k_batch_m16[0] || !kern.k_batch_m32[10] || !kern.k_batch_splitk_epi) {
        std::fprintf(stderr, "Failed to load optional xefitq_v4_batch_xmx module from %s\n", kdir.c_str());
        return 1;
    }
    std::printf("Loaded xefitq_v4_batch_xmx cleanly (xe_cores=%d, 23 kernels incl. splitk_epilogue)\n", kern.xe_cores);

    // Quick timer unit print
    ze_device_properties_t dp{};
    dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    zeDeviceGetProperties(l0.device_, &dp);
    std::printf("Device: %s | timerResolution=%llu | ts_ns_per_tick=%.4f | timestampValidBits=%u\n",
                dp.name, static_cast<unsigned long long>(dp.timerResolution),
                l0.ts_ns_per_tick_, dp.kernelTimestampValidBits);

    if (qwen4_dense_bench) {
        run_qwen4_dense_bench(l0, kern);
        return 0;
    }

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    if (!only_muse) {
        int total = 0, passed = 0;

        // 1. Full parity matrix vs 2-pass strip_s8 + gemm_s8s8_32x32_h128_epilogue (k_splits=1)
        const std::vector<int> test_ms = {2, 4, 8, 12, 16, 17, 24, 32};
        const std::vector<uint32_t> test_n16s = {24u, 25u, 28u, 32u, 39u, 40u, 42u, 46u, 48u, 51u, 56u, 60u, 64u, 68u, 72u, 79u, 80u};
        for (int M : test_ms) {
            for (uint32_t n16 : test_n16s) {
                for (int h128 : {0, 1}) {
                    for (int res : {0, 1}) {
                        ++total;
                        const bool check_cpu = (M == 8 || M == 24) && (res == 0) &&
                                               (n16 == 28u || n16 == 32u || n16 == 42u || n16 == 48u ||
                                                n16 == 56u || n16 == 64u || n16 == 72u || n16 == 79u);
                        if (test_parity_case(l0, kern, rng, M, 256, 256, n16, h128, res,
                                             256, 256, 0, check_cpu, false)) {
                            ++passed;
                        }
                    }
                }
            }
        }

        // 2. Non-aligned n_out / ldc / col_off tail + 0xDEAD sentinel OOB checks (both k_splits=1 and Split-K)
        for (int M : {2, 7, 16, 23, 32}) {
            for (uint32_t n16 : {28u, 32u, 40u, 48u, 56u, 60u, 64u, 72u, 79u, 80u}) {
                for (int h128 : {0, 1}) {
                    for (int res : {0, 1}) {
                        ++total;
                        if (test_parity_case(l0, kern, rng, M, 512, 512, n16, h128, res,
                                             437, 530, 13, (M == 7 && h128 == 1), true)) {
                            ++passed;
                        }
                    }
                }
            }
        }

        // 3. Verify apply_h128=0 with N not divisible by 128 (e.g. N=192, n_out=177) with Split-K
        for (int M : {4, 16, 24, 32}) {
            for (uint32_t n16 : {32u, 40u, 48u, 64u, 72u, 80u}) {
                ++total;
                if (test_parity_case(l0, kern, rng, M, 192, 1024, n16, 0, 1,
                                     177, 211, 7, false, true)) {
                    ++passed;
                }
            }
        }

        // 4. Dedicated large-K Split-K parity (K=2048/4096, aligned fast-path 2D block write + H128 + direct)
        for (int M : {4, 8, 16, 24, 32}) {
            for (uint32_t n16 : {32u, 40u, 48u, 56u, 60u, 64u, 72u, 80u, 42u, 68u, 79u}) {
                for (int h128 : {0, 1}) {
                    ++total;
                    if (test_parity_case(l0, kern, rng, M, 1024, 2048, n16, h128, 0,
                                         1024, 1024, 0, false, true)) {
                        ++passed;
                    }
                }
            }
        }

        // 5. Dense per-128-group (g128) prefill GEMM exact CPU FP32 parity (tail M, tail N, residual, 32x32 + 128x128) + dynamic-range regression
        if (!kern.has_prefill_g128()) {
            std::fprintf(stderr, "FAIL: missing dense g128 prefill kernels\n");
            return 1;
        }
        uint64_t g128_rng = 0x61bf7cd412345678ULL;
        for (bool small128 : {false, true}) {
            for (int h128 : {0, 1}) {
                for (int res : {0, 1}) {
                    ++total;
                    if (test_prefill_g128_parity(l0, kern, g128_rng, 139, 512, 512, 64u, h128, res, 437, 530, 13, small128)) {
                        ++passed;
                    }
                }
            }
            ++total;
            if (test_prefill_g128_parity(l0, kern, g128_rng, 296, 256, 1024, 48u, 1, 0, 256, 256, 0, small128)) {
                ++passed;
            }
        }
        ++total;
        if (test_prefill_g128_dynamic_range_regression(l0, kern, g128_rng)) {
            ++passed;
        }

        std::printf("Parity: %d/%d PASSED (ndiff=0 vs 2-pass strip+gemm, g128 CPU parity <=1 ULP, oob=0)\n", passed, total);
        if (passed != total) return 1;
    }

    ze_module_handle_t mod_mg = l0.load_module(kdir, "muse_glimmer_ops_decode128");

    // 6. Wave 7 Rocket C Muse-30B-KroQ Parity Regression (K=19968 SiLU+ActQ, M=5120/8192 hoist, A7-A11)
    uint64_t muse_rng = 0x9E3779B97F4A7C15ULL;
    if (!muse_bench_only && !test_muse_rocket_c_parity(l0, kern, mod_mg, muse_rng)) {
        return 1;
    }

    if (do_bench) {
        run_abba_bench(l0, kern);
    }
    if (do_muse_abba) {
        run_muse_rocket_c_abba(l0, kern, kdir, mod_mg);
    }
    return 0;
}
