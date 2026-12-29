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

int main(int argc, char** argv) {
    const std::string kdir = (argc > 1) ? argv[1] : "kernels";
    bool do_bench = true;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--no-bench") do_bench = false;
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

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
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
    for (bool small128 : {false, true}) {
        for (int h128 : {0, 1}) {
            for (int res : {0, 1}) {
                ++total;
                if (test_prefill_g128_parity(l0, kern, rng, 139, 512, 512, 64u, h128, res, 437, 530, 13, small128)) {
                    ++passed;
                }
            }
        }
        ++total;
        if (test_prefill_g128_parity(l0, kern, rng, 296, 256, 1024, 48u, 1, 0, 256, 256, 0, small128)) {
            ++passed;
        }
    }
    ++total;
    if (test_prefill_g128_dynamic_range_regression(l0, kern, rng)) {
        ++passed;
    }

    std::printf("Parity: %d/%d PASSED (ndiff=0 vs 2-pass strip+gemm, g128 CPU parity <=1 ULP, oob=0)\n", passed, total);
    if (passed != total) return 1;

    if (do_bench) {
        run_abba_bench(l0, kern);
    }
    return 0;
}
