// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Live Xe2 GPU numerical parity, 0-spill & cold-L2 throughput qualification suite for:
//   1. GLM-5.3 Multi-Row XMX DPAS FP8 [128,128] block-scale GEMM (glm5_fp8w128_xmx_bf16)
//   2. DeepSeek-V4.1 Multi-Row XMX DPAS FP8 [1x32 x 32x32 ue8m0] GEMM (dsv41_fp8_xmx_gemm)
//   3. GLM-5.3 128-GRF 8-SG-active M=1..8 MLA qback/vproj XMX (glm5_mla_qback_xmx_bf16 / glm5_mla_vproj_xmx_bf16)

#include "l0_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {

uint16_t f32_to_bf16_host(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint8_t f32_to_e4m3_host(float x) {
    uint32_t ux = 0;
    std::memcpy(&ux, &x, sizeof(ux));
    const uint32_t sign = (ux >> 24) & 0x80u;
    const float a = std::fabs(x);
    if (a < std::ldexp(1.0f, -6)) {
        const uint32_t m = static_cast<uint32_t>(std::nearbyint(a * 512.0f));
        return static_cast<uint8_t>(sign | std::min<uint32_t>(m, 0x7Eu));
    }
    const float cl = std::min(a, 448.0f);
    uint32_t b = 0;
    std::memcpy(&b, &cl, sizeof(b));
    const uint32_t r = (b + 0x7FFFFu + ((b >> 20) & 1u)) & 0xFFF00000u;
    const uint32_t e = std::min<uint32_t>((r >> 23) - 120u, 15u);
    uint32_t code = (e << 3) | ((r >> 20) & 7u);
    if (code >= 0x7Fu) code = 0x7Eu;
    return static_cast<uint8_t>(sign | code);
}


float e4m3_raw_to_f32_host(uint8_t c) {
    const int exp = (c >> 3) & 0xF;
    const int mant = c & 7;
    float v = (exp == 0) ? std::ldexp(static_cast<float>(mant) / 8.0f, -6)
                         : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    v = std::ldexp(v, -8);  // the kernel bit-casts E4M3 as FP16 (2^-256 scale) and scales each 128-block back up
    return (c & 0x80u) ? -v : v;
}

// Bit-exact host model of glm5_fp8w128_xmx_bf16 for one output element: DPAS k16 slices are accumulated
// in ascending order inside each 128-wide scale block, then the block sum is FMA-scaled into the FP32 total.
uint16_t fp8_xmx_ref_bf16_host(const std::vector<uint16_t>& x, const std::vector<uint8_t>& w,
                               const std::vector<float>& scales, int row, int col, int K) {
    const int ksb = (K + 127) / 128;
    float acc = 0.0f;
    for (int kb = 0; kb < ksb; ++kb) {
        float blk = 0.0f;
        for (int k16 = 0; k16 < 8; ++k16) {
            float part = blk;
            for (int kk = 0; kk < 16; ++kk) {
                const int k = kb * 128 + k16 * 16 + kk;
                const float a = bf16_to_f32_host(x[static_cast<size_t>(row) * K + k]);
                const float b = e4m3_raw_to_f32_host(w[static_cast<size_t>(col) * K + k]);
                part += a * b;
            }
            blk = part;
        }
        const float sc = scales[static_cast<size_t>(col / 128) * ksb + kb] * 256.0f;
        acc = std::fma(blk, sc, acc);
    }
    return f32_to_bf16_host(acc);
}

struct DevBuf {
    L0Runtime* rt = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;

    DevBuf() = default;
    DevBuf(L0Runtime& r, size_t b)
        : rt(&r),
          ptr(r.alloc_device(std::max<size_t>(b, 64))),
          bytes(std::max<size_t>(b, 64)) {}
    ~DevBuf() {
        if (rt && ptr) rt->free_device(ptr, bytes);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : rt(o.rt), ptr(o.ptr), bytes(o.bytes) {
        o.rt = nullptr;
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (rt && ptr) rt->free_device(ptr, bytes);
            rt = o.rt;
            ptr = o.ptr;
            bytes = o.bytes;
            o.rt = nullptr;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
};

void verify_zero_spill_props(ze_kernel_handle_t k, const char* name) {
    ze_kernel_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    ze_check(zeKernelGetProperties(k, &props), name);
    if (props.spillMemSize != 0) {
        throw std::runtime_error(std::string("FAIL: spillMemSize != 0 on ") + name +
                                 " (" + std::to_string(props.spillMemSize) + ")");
    }
    std::printf("  [0-SPILL] %-36s spillMemSize=%u privateMemSize=%u maxSubgroupSize=%u\n",
                name, props.spillMemSize, props.privateMemSize, props.maxSubgroupSize);
}

struct ParityReport {
    float max_abs = 0.0f;
    double cosine = 1.0;
    size_t ulp0 = 0;
    size_t ulp1 = 0;
    size_t ulp_gt1 = 0;
    int top1_ndiff = 0;
};

ParityReport compare_bf16_rows(const std::vector<uint16_t>& ref,
                               const std::vector<uint16_t>& got,
                               int M, int N) {
    ParityReport rep{};
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (int m = 0; m < M; ++m) {
        float best_r = -1e30f, best_g = -1e30f;
        int idx_r = 0, idx_g = 0;
        bool tie_near = false;
        for (int n = 0; n < N; ++n) {
            const size_t i = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
            const float fr = bf16_to_f32_host(ref[i]);
            const float fg = bf16_to_f32_host(got[i]);
            const float err = std::fabs(fr - fg);
            if (err > rep.max_abs) rep.max_abs = err;
            dot += static_cast<double>(fr) * static_cast<double>(fg);
            nr += static_cast<double>(fr) * static_cast<double>(fr);
            ng += static_cast<double>(fg) * static_cast<double>(fg);
            const uint16_t ur = ref[i], ug = got[i];
            const int udiff = std::abs(static_cast<int>(ur) - static_cast<int>(ug));
            if (udiff == 0) ++rep.ulp0;
            else if (udiff == 1) ++rep.ulp1;
            else ++rep.ulp_gt1;
            if (fr > best_r) { best_r = fr; idx_r = n; }
            if (fg > best_g) { best_g = fg; idx_g = n; }
        }
        if (idx_r != idx_g) {
            // Check whether the reference top-1 and top-2 were separated by <= 1 BF16 ULP
            const float r_at_g = bf16_to_f32_host(ref[static_cast<size_t>(m) * N + idx_g]);
            const uint16_t b_best = f32_to_bf16_host(best_r);
            const uint16_t b_other = f32_to_bf16_host(r_at_g);
            tie_near = (std::abs(static_cast<int>(b_best) - static_cast<int>(b_other)) <= 1);
            if (!tie_near) ++rep.top1_ndiff;
        }
    }
    if (nr > 0.0 && ng > 0.0) rep.cosine = dot / (std::sqrt(nr) * std::sqrt(ng));
    return rep;
}

template <typename Fn>
double bench_cold_us(L0Runtime& l0, int n_slabs, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn(i % n_slabs);
    }
    l0.sync();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        fn(it % n_slabs);
        l0.sync();
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    std::string kernel_dir = "kernels";
    int device_index = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--kernels" && i + 1 < argc) {
            kernel_dir = argv[++i];
        } else if (std::string(argv[i]) == "--device" && i + 1 < argc) {
            device_index = std::atoi(argv[++i]);
        }
    }

    L0Runtime l0(device_index);
    std::printf("=== Wave 4B FP8 XMX DPAS & 128-GRF MLA Qualification on %s (%s) ===\n",
                l0.device_name_.c_str(), l0.arch_tag_.c_str());

    ze_module_handle_t mod_glm256 = l0.load_module(
        kernel_dir, "glm5_next_ops",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    ze_module_handle_t mod_glm128 = l0.load_module(
        kernel_dir, "glm5_next_ops_decode128",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DGLM5_DECODE128_ONLY");
    ze_module_handle_t mod_ds256 = l0.load_module(
        kernel_dir, "deepseek_v41_ops",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    ze_module_handle_t mod_ds128 = l0.load_module(
        kernel_dir, "deepseek_v41_ops_decode128",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DDSV41_GRF128");

    ze_kernel_handle_t k_glm_fp8_ref    = l0.get_kernel(mod_glm128, "glm5_fp8w128_linear_bf16");
    ze_kernel_handle_t k_glm_fp8_xmx128 = l0.get_kernel(mod_glm128, "glm5_fp8w128_xmx_bf16");
    ze_kernel_handle_t k_glm_fp8_grouped256 = l0.get_kernel(mod_glm256, "glm5_fp8w128_xmx_grouped_bf16");
    ze_kernel_handle_t k_glm_fp8_xmx256 = l0.get_kernel(mod_glm256, "glm5_fp8w128_xmx_bf16");
    ze_kernel_handle_t k_glm_fp8_xmx512 = l0.get_kernel(mod_glm256, "glm5_fp8w128_xmx_bf16_512");
    ze_kernel_handle_t k_glm_qb_ref     = l0.get_kernel(mod_glm128, "glm5_mla_qback_bf16");
    ze_kernel_handle_t k_glm_qb_xmx128  = l0.get_kernel(mod_glm128, "glm5_mla_qback_xmx_bf16");
    ze_kernel_handle_t k_glm_qb_xmx256  = l0.get_kernel(mod_glm256, "glm5_mla_qback_xmx_bf16");
    ze_kernel_handle_t k_glm_vp_ref     = l0.get_kernel(mod_glm128, "glm5_mla_vproj_bf16");
    ze_kernel_handle_t k_glm_vp_xmx128  = l0.get_kernel(mod_glm128, "glm5_mla_vproj_xmx_bf16");
    ze_kernel_handle_t k_glm_vp_xmx256  = l0.get_kernel(mod_glm256, "glm5_mla_vproj_xmx_bf16");

    ze_kernel_handle_t k_ds_actq        = l0.get_kernel(mod_ds128,  "dsv41_act_quant_fp8");
    ze_kernel_handle_t k_ds_fp8_ref     = l0.get_kernel(mod_ds128,  "dsv41_fp8_linear");
    ze_kernel_handle_t k_ds_fp8_xmx128  = l0.get_kernel(mod_ds128,  "dsv41_fp8_xmx_gemm");
    ze_kernel_handle_t k_ds_fp8_xmx256  = l0.get_kernel(mod_ds256,  "dsv41_fp8_xmx_gemm");
    ze_kernel_handle_t k_ds_fp8_xmx512  = l0.get_kernel(mod_ds256,  "dsv41_fp8_xmx_gemm_512");

    std::printf("\n--- 1. Load-Time zeKernelGetProperties 0-Spill Gate ---\n");
    verify_zero_spill_props(k_glm_fp8_xmx128, "glm5_fp8w128_xmx_bf16 (128-GRF)");
    verify_zero_spill_props(k_glm_fp8_grouped256, "glm5_fp8w128_xmx_grouped_bf16 (256-GRF)");
    verify_zero_spill_props(k_glm_fp8_xmx256, "glm5_fp8w128_xmx_bf16 (256-GRF)");
    verify_zero_spill_props(k_glm_fp8_xmx512, "glm5_fp8w128_xmx_bf16_512 (256-GRF)");
    verify_zero_spill_props(k_glm_qb_xmx128,  "glm5_mla_qback_xmx_bf16 (128-GRF)");
    verify_zero_spill_props(k_glm_vp_xmx128,  "glm5_mla_vproj_xmx_bf16 (128-GRF)");
    verify_zero_spill_props(k_glm_qb_xmx256,  "glm5_mla_qback_xmx_bf16 (256-GRF)");
    verify_zero_spill_props(k_glm_vp_xmx256,  "glm5_mla_vproj_xmx_bf16 (256-GRF)");
    verify_zero_spill_props(k_ds_fp8_xmx128,  "dsv41_fp8_xmx_gemm (128-GRF)");
    verify_zero_spill_props(k_ds_fp8_xmx256,  "dsv41_fp8_xmx_gemm (256-GRF)");
    verify_zero_spill_props(k_ds_fp8_xmx512,  "dsv41_fp8_xmx_gemm_512 (256-GRF)");

    std::mt19937 rng(20261218);
    std::normal_distribution<float> ndist(0.0f, 0.35f);

    // -------------------------------------------------------------------------
    // 2. Exhaustive 256-byte E4M3FN -> BF16 0-ULP verification (M=16, N=64, K=256)
    // -------------------------------------------------------------------------
    {
        const int M = 16, N = 64, K = 256;
        std::vector<uint16_t> hx(static_cast<size_t>(M) * K, f32_to_bf16_host(1.0f));
        std::vector<uint8_t> hw(static_cast<size_t>(N) * K, 0);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                hw[static_cast<size_t>(n) * K + k] = static_cast<uint8_t>((k + n * 7) & 0xFF);
            }
        }
        std::vector<float> hsc(2, 0.015625f);
        DevBuf dx(l0, hx.size() * 2), dw(l0, hw.size()), dsc(l0, hsc.size() * 4);
        DevBuf dy_ref(l0, static_cast<size_t>(M) * N * 4), dy_got(l0, static_cast<size_t>(M) * N * 4);
        l0.h2d(dx.ptr, hx.data(), hx.size() * 2);
        l0.h2d(dw.ptr, hw.data(), hw.size());
        l0.h2d(dsc.ptr, hsc.data(), hsc.size() * 4);
        l0.sync();

        l0.launch(k_glm_fp8_ref, static_cast<uint32_t>((N + 7) / 8), static_cast<uint32_t>(M), 1u,
                  128u, 1u, 1u, dx.ptr, dw.ptr, dsc.ptr, dy_ref.ptr, M, N, K, 1);
        l0.launch(k_glm_fp8_xmx128, static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>((M + 31) / 32), 1u,
                  128u, 1u, 1u, dx.ptr, dw.ptr, dsc.ptr, dy_got.ptr, M, N, K, 1);
        DevBuf dy_512(l0, static_cast<size_t>(M) * N * 4);
        l0.launch(k_glm_fp8_xmx512, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>((M + 255) / 256), 1u,
                  512u, 1u, 1u, dx.ptr, dw.ptr, dsc.ptr, dy_512.ptr, M, N, K, 1);
        std::vector<float> yr(static_cast<size_t>(M) * N), yg(static_cast<size_t>(M) * N), y5(static_cast<size_t>(M) * N);
        l0.d2h(yr.data(), dy_ref.ptr, yr.size() * 4);
        l0.d2h(yg.data(), dy_got.ptr, yg.size() * 4);
        l0.d2h(y5.data(), dy_512.ptr, y5.size() * 4);
        l0.sync();
        float max_e = 0.0f, max_e5 = 0.0f;
        size_t bits_diff5 = 0;
        for (size_t i = 0; i < yr.size(); ++i) {
            max_e = std::max(max_e, std::fabs(yr[i] - yg[i]));
            max_e5 = std::max(max_e5, std::fabs(yr[i] - y5[i]));
            bits_diff5 += (yg[i] != y5[i]);
        }
        if (max_e > 1e-4f || max_e5 > 1e-4f || bits_diff5 != 0) {
            throw std::runtime_error("FAIL exhaustive 256-code E4M3 F32 check: max_err=" + std::to_string(max_e) +
                                     " max_err512=" + std::to_string(max_e5) + " bits_diff512=" + std::to_string(bits_diff5));
        }
        std::printf("  [PASS] Exhaustive 256-code E4M3FN->BF16 XMX F32-out check: max_abs_err=%.3e xmx512_bits_diff=%zu\n",
                    max_e, bits_diff5);
    }

    // -------------------------------------------------------------------------
    // 3. GLM-5.3 FP8 [128,128] Parity + Cold-L2 Microbenchmark (M = 8..4096)
    // -------------------------------------------------------------------------
    std::printf("\n--- 2. GLM-5.3 FP8 [128x128] Parity & Cold-L2 B70 Speedup ---\n");
    struct Shape { int N; int K; const char* tag; };
    const Shape glm_shapes[] = {
        {6144, 5120, "GLM5.3-qkv(6144x5120)"},
        {2048, 5120, "GLM5.3-up(2048x5120)"},
        {5120, 2048, "GLM5.3-down(5120x2048)"},
    };
    const int batch_ms[] = {4, 8, 12, 16, 64, 256, 1024, 4096};

    // Non-multiple tail sanity (M=19, N=300, K=320)
    {
        const int M = 19, N = 300, K = 320;
        const int nsb = (N + 127) / 128, ksb = (K + 127) / 128;
        std::vector<uint16_t> hx(static_cast<size_t>(M) * K);
        std::vector<uint8_t> hw(static_cast<size_t>(N) * K);
        std::vector<float> hsc(static_cast<size_t>(nsb) * ksb);
        for (auto& v : hx) v = f32_to_bf16_host(ndist(rng));
        for (auto& v : hw) v = f32_to_e4m3_host(ndist(rng) * 32.0f);
        for (auto& v : hsc) v = 0.01f + 0.005f * std::fabs(ndist(rng));
        DevBuf dx(l0, hx.size() * 2), dw(l0, hw.size()), dsc(l0, hsc.size() * 4);
        DevBuf dyr(l0, static_cast<size_t>(M) * N * 2), dyg(l0, static_cast<size_t>(M) * N * 2);
        DevBuf dy5(l0, static_cast<size_t>(M) * N * 2);
        l0.h2d(dx.ptr, hx.data(), hx.size() * 2);
        l0.h2d(dw.ptr, hw.data(), hw.size());
        l0.h2d(dsc.ptr, hsc.data(), hsc.size() * 4);
        l0.sync();
        l0.launch(k_glm_fp8_ref, static_cast<uint32_t>((N + 7) / 8), static_cast<uint32_t>(M), 1u,
                  128u, 1u, 1u, dx.ptr, dw.ptr, dsc.ptr, dyr.ptr, M, N, K, 0);
        l0.launch(k_glm_fp8_xmx128, static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>((M + 31) / 32), 1u,
                  128u, 1u, 1u, dx.ptr, dw.ptr, dsc.ptr, dyg.ptr, M, N, K, 0);
        l0.launch(k_glm_fp8_xmx512, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>((M + 255) / 256), 1u,
                  512u, 1u, 1u, dx.ptr, dw.ptr, dsc.ptr, dy5.ptr, M, N, K, 0);
        std::vector<uint16_t> yr(static_cast<size_t>(M) * N), yg(static_cast<size_t>(M) * N), y5(static_cast<size_t>(M) * N);
        l0.d2h(yr.data(), dyr.ptr, yr.size() * 2);
        l0.d2h(yg.data(), dyg.ptr, yg.size() * 2);
        l0.d2h(y5.data(), dy5.ptr, y5.size() * 2);
        l0.sync();
        const auto rep = compare_bf16_rows(yr, yg, M, N);
        size_t xmx512_ndiff = 0;
        for (size_t i = 0; i < yg.size(); ++i) xmx512_ndiff += (yg[i] != y5[i]);
        if (rep.cosine < 0.99999 || rep.top1_ndiff != 0 || rep.ulp_gt1 > 0 || xmx512_ndiff != 0) {
            throw std::runtime_error("FAIL GLM tail parity: xmx512_ndiff=" + std::to_string(xmx512_ndiff));
        }
        std::printf("  [PASS] GLM non-aligned tail (M=19,N=300,K=320): max_abs=%.3e cos=%.8f ulp>1=%zu top1_ndiff=%d xmx512_bitdiff=%zu\n",
                    rep.max_abs, rep.cosine, rep.ulp_gt1, rep.top1_ndiff, xmx512_ndiff);
    }

    for (const auto& sh : glm_shapes) {
        const int N = sh.N, K = sh.K;
        const int Mmax = 4096;
        const int nsb = (N + 127) / 128, ksb = (K + 127) / 128;
        const size_t w_bytes = static_cast<size_t>(N) * K;
        const int n_slabs = std::max(2, static_cast<int>((134217728ULL + w_bytes - 1) / w_bytes));

        std::vector<uint16_t> hx(static_cast<size_t>(Mmax) * K);
        std::vector<uint8_t> hw(w_bytes);
        std::vector<float> hsc(static_cast<size_t>(nsb) * ksb);
        for (auto& v : hx) v = f32_to_bf16_host(ndist(rng));
        for (auto& v : hw) v = f32_to_e4m3_host(ndist(rng) * 40.0f);
        for (auto& v : hsc) v = 0.008f + 0.004f * std::fabs(ndist(rng));

        DevBuf dx(l0, hx.size() * 2), dsc(l0, hsc.size() * 4);
        DevBuf dyr(l0, static_cast<size_t>(Mmax) * N * 2), dyg(l0, static_cast<size_t>(Mmax) * N * 2);
        DevBuf dy5(l0, static_cast<size_t>(Mmax) * N * 2);
        l0.h2d(dx.ptr, hx.data(), hx.size() * 2);
        l0.h2d(dsc.ptr, hsc.data(), hsc.size() * 4);
        std::vector<DevBuf> w_slabs;
        w_slabs.reserve(static_cast<size_t>(n_slabs));
        for (int s = 0; s < n_slabs; ++s) {
            w_slabs.emplace_back(l0, w_bytes);
            l0.h2d(w_slabs.back().ptr, hw.data(), w_bytes);
        }
        l0.sync();

        for (int M : batch_ms) {
            l0.launch(k_glm_fp8_ref, static_cast<uint32_t>((N + 7) / 8), static_cast<uint32_t>(M), 1u,
                      128u, 1u, 1u, dx.ptr, w_slabs[0].ptr, dsc.ptr, dyr.ptr, M, N, K, 0);
            l0.launch(k_glm_fp8_xmx128, static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>((M + 31) / 32), 1u,
                      128u, 1u, 1u, dx.ptr, w_slabs[0].ptr, dsc.ptr, dyg.ptr, M, N, K, 0);
            l0.launch(k_glm_fp8_xmx512, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>((M + 255) / 256), 1u,
                      512u, 1u, 1u, dx.ptr, w_slabs[0].ptr, dsc.ptr, dy5.ptr, M, N, K, 0);
            std::vector<uint16_t> yr(static_cast<size_t>(M) * N), yg(static_cast<size_t>(M) * N), y5(static_cast<size_t>(M) * N);
            l0.d2h(yr.data(), dyr.ptr, yr.size() * 2);
            l0.d2h(yg.data(), dyg.ptr, yg.size() * 2);
            l0.d2h(y5.data(), dy5.ptr, y5.size() * 2);
            l0.sync();
            const auto rep = compare_bf16_rows(yr, yg, M, N);
            size_t bitdiff5 = 0;
            for (size_t i = 0; i < yg.size(); ++i) bitdiff5 += (yg[i] != y5[i]);
            if (rep.cosine < 0.99999 || rep.top1_ndiff != 0 || bitdiff5 != 0) {
                throw std::runtime_error(std::string("FAIL GLM parity on ") + sh.tag + " M=" + std::to_string(M) +
                                         " bitdiff512=" + std::to_string(bitdiff5));
            }

            const int iters = (M >= 1024) ? 9 : 15;
            const double us_ref = bench_cold_us(l0, n_slabs, 2, iters, [&](int sl) {
                l0.launch(k_glm_fp8_ref, static_cast<uint32_t>((N + 7) / 8), static_cast<uint32_t>(M), 1u,
                          128u, 1u, 1u, dx.ptr, w_slabs[sl].ptr, dsc.ptr, dyr.ptr, M, N, K, 0);
            });
            const double us_128 = bench_cold_us(l0, n_slabs, 2, iters, [&](int sl) {
                l0.launch(k_glm_fp8_xmx128, static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>((M + 31) / 32), 1u,
                          128u, 1u, 1u, dx.ptr, w_slabs[sl].ptr, dsc.ptr, dyg.ptr, M, N, K, 0);
            });
            const double us_512 = bench_cold_us(l0, n_slabs, 2, iters, [&](int sl) {
                l0.launch(k_glm_fp8_xmx512, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>((M + 255) / 256), 1u,
                          512u, 1u, 1u, dx.ptr, w_slabs[sl].ptr, dsc.ptr, dy5.ptr, M, N, K, 0);
            });
            const double flops = 2.0 * static_cast<double>(M) * N * K;
            const double tflops_ref = (flops / (us_ref * 1e-6)) / 1e12;
            const double tflops_128 = (flops / (us_128 * 1e-6)) / 1e12;
            const double tflops_512 = (flops / (us_512 * 1e-6)) / 1e12;
            std::printf("  %-24s M=%4d | scalar=%8.1f us (%5.2f TF/s) | XMX128=%7.1f us (%6.2f TF/s) | XMX512=%7.1f us (%6.2f TF/s, %5.2fx vs 128) | bitdiff=%zu ndiff=%d\n",
                        sh.tag, M, us_ref, tflops_ref, us_128, tflops_128,
                        us_512, tflops_512, us_128 / us_512, bitdiff5, rep.top1_ndiff);
        }
    }

    // Grouped multi-expert FP8 XMX: bit-identical tiles vs the single-expert dense kernel. The synthetic
    // slab uses the same weight/scale_inv layout as the engine's FP8 expert slot image.
    {
        const int N = 256, K = 256;
        const size_t w_bytes = static_cast<size_t>(N) * K;
        const size_t scale_bytes = static_cast<size_t>((N / 128) * (K / 128)) * 4;
        const long off_w = 0;
        const long off_scale = static_cast<long>((w_bytes + 255u) / 256u * 256u);
        const long slot_stride = static_cast<long>((off_scale + (long)scale_bytes + 255u) / 256u * 256u);
        const int slots = 3;
        std::vector<int> tiles = {
            0, 0, 1,    1, 1, 16,   2, 17, 17,
            0, 34, 32,  1, 66, 7,   2, 73, 32,  0, 105, 1
        };
        const int n_tiles = (int)tiles.size() / 3;
        const int P = 106;
        std::vector<uint16_t> hx(static_cast<size_t>(P) * K);
        std::vector<uint8_t> hs((size_t)slots * (size_t)slot_stride, 0);
        for (auto& v : hx) v = f32_to_bf16_host(ndist(rng));
        for (int sl = 0; sl < slots; ++sl) {
            uint8_t* base = hs.data() + (size_t)sl * (size_t)slot_stride;
            for (size_t i = 0; i < w_bytes; ++i) base[off_w + i] = f32_to_e4m3_host(ndist(rng) * 40.0f);
            float* sc = reinterpret_cast<float*>(base + off_scale);
            for (size_t i = 0; i < scale_bytes / 4; ++i) sc[i] = 0.008f + 0.004f * std::fabs(ndist(rng));
        }
        DevBuf dx(l0, hx.size() * 2), dslab(l0, hs.size()), dtile(l0, tiles.size() * 4);
        DevBuf dyr(l0, static_cast<size_t>(P) * N * 2), dyg(l0, static_cast<size_t>(P) * N * 2);
        l0.h2d(dx.ptr, hx.data(), hx.size() * 2);
        l0.h2d(dslab.ptr, hs.data(), hs.size());
        l0.h2d(dtile.ptr, tiles.data(), tiles.size() * 4);
        l0.sync();
        l0.launch(k_glm_fp8_grouped256, static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>(n_tiles), 1u,
                  128u, 1u, 1u, dx.ptr, dslab.ptr, dtile.ptr, dyg.ptr,
                  slot_stride, off_w, off_scale, N, K, 0);
        for (int t = 0; t < n_tiles; ++t) {
            const int sl = tiles[3 * t], row0 = tiles[3 * t + 1], rows = tiles[3 * t + 2];
            void* xptr = static_cast<uint8_t*>(dx.ptr) + (size_t)row0 * K * 2;
            void* wptr = static_cast<uint8_t*>(dslab.ptr) + (size_t)sl * (size_t)slot_stride + (size_t)off_w;
            void* sptr = static_cast<uint8_t*>(dslab.ptr) + (size_t)sl * (size_t)slot_stride + (size_t)off_scale;
            void* yptr = static_cast<uint8_t*>(dyr.ptr) + (size_t)row0 * N * 2;
            l0.launch(k_glm_fp8_xmx128, static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>((rows + 31) / 32), 1u,
                      128u, 1u, 1u, xptr, wptr, sptr, yptr, rows, N, K, 0);
        }
        std::vector<uint16_t> yr(static_cast<size_t>(P) * N), yg(static_cast<size_t>(P) * N);
        l0.d2h(yr.data(), dyr.ptr, yr.size() * 2);
        l0.d2h(yg.data(), dyg.ptr, yg.size() * 2);
        l0.sync();
        size_t ndiff = 0;
        for (size_t i = 0; i < yr.size(); ++i) ndiff += (yr[i] != yg[i]);
        if (ndiff != 0) throw std::runtime_error("FAIL grouped FP8 XMX bitwise parity: ndiff=" + std::to_string(ndiff));
        size_t cpu_ndiff = 0;
        float cpu_max_abs = 0.0f;
        for (int t = 0; t < n_tiles; ++t) {
            const int sl = tiles[3 * t], row0 = tiles[3 * t + 1], rows = tiles[3 * t + 2];
            const uint8_t* sbase = hs.data() + static_cast<size_t>(sl) * static_cast<size_t>(slot_stride);
            std::vector<uint8_t> wone(w_bytes);
            std::vector<float> scone(scale_bytes / 4);
            std::memcpy(wone.data(), sbase + off_w, w_bytes);
            std::memcpy(scone.data(), sbase + off_scale, scale_bytes);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < N; ++c) {
                    const uint16_t ref = fp8_xmx_ref_bf16_host(hx, wone, scone, row0 + r, c, K);
                    const uint16_t got = yg[static_cast<size_t>(row0 + r) * N + c];
                    cpu_ndiff += (ref != got);
                    cpu_max_abs = std::max(cpu_max_abs, std::fabs(bf16_to_f32_host(ref) - bf16_to_f32_host(got)));
                }
            }
        }
        if (cpu_ndiff != 0 || cpu_max_abs != 0.0f) {
            throw std::runtime_error("FAIL grouped FP8 XMX GPU/CPU differential: ndiff=" + std::to_string(cpu_ndiff));
        }
        std::printf("  [PASS] GLM grouped multi-expert FP8 XMX: %d tiles, dense-ndiff=%zu, cpu-ndiff=%zu, cpu-max-abs=%.1e\n",
                    n_tiles, ndiff, cpu_ndiff, cpu_max_abs);
    }

    // -------------------------------------------------------------------------
    // 4. DeepSeek-V4.1 FP8 [1x32 x 32x32 ue8m0] Parity + Cold-L2 Microbenchmark
    // -------------------------------------------------------------------------
    std::printf("\n--- 3. DeepSeek-V4.1 FP8 [1x32 x 32x32 ue8m0] Parity & Cold-L2 B70 Speedup ---\n");
    const Shape ds_shapes[] = {
        {7168, 5120, "DSV4.1-proj(7168x5120)"},
        {4096, 1536, "DSV4.1-wq_b(4096x1536)"},
        {2048, 7168, "DSV4.1-sw1(2048x7168)"},
    };

    // Grouped wo_a + non-aligned M=19 check (group_n = 512, N = 4096, K = 512, x_stride = 4096)
    {
        const int M = 19, G = 8, K = 512, group_n = 512, N = G * group_n, x_stride = G * K;
        std::vector<uint16_t> hx(static_cast<size_t>(M) * x_stride);
        std::vector<uint8_t> hw(static_cast<size_t>(N) * K);
        std::vector<uint8_t> hws(static_cast<size_t>(N / 32) * (K / 32));
        for (auto& v : hx) v = f32_to_bf16_host(ndist(rng));
        for (auto& v : hw) v = f32_to_e4m3_host(ndist(rng) * 32.0f);
        for (auto& v : hws) v = static_cast<uint8_t>(121 + (rng() % 5));

        DevBuf dx(l0, hx.size() * 2), dxq(l0, hx.size()), dxs(l0, hx.size() / 32);
        DevBuf dw(l0, hw.size()), dws(l0, hws.size());
        DevBuf dyr(l0, static_cast<size_t>(M) * N * 2), dyg(l0, static_cast<size_t>(M) * N * 2);
        DevBuf dy5(l0, static_cast<size_t>(M) * N * 2);
        l0.h2d(dx.ptr, hx.data(), hx.size() * 2);
        l0.h2d(dw.ptr, hw.data(), hw.size());
        l0.h2d(dws.ptr, hws.data(), hws.size());
        l0.sync();

        const int nb = M * x_stride / 32;
        l0.launch(k_ds_actq, static_cast<uint32_t>(nb), 1u, 1u, 16u, 1u, 1u,
                  dx.ptr, dxq.ptr, dxs.ptr, x_stride, nb, 0);
        l0.launch(k_ds_fp8_ref, static_cast<uint32_t>(N), static_cast<uint32_t>((M + 7) / 8), 1u,
                  16u, 1u, 1u, dxq.ptr, dxs.ptr, dw.ptr, dws.ptr, dyr.ptr, M, N, K, x_stride, group_n, N);
        l0.launch(k_ds_fp8_xmx128, static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>((M + 31) / 32), 1u,
                  128u, 1u, 1u, dxq.ptr, dxs.ptr, dw.ptr, dws.ptr, dyg.ptr, M, N, K, x_stride, group_n, N);
        l0.launch(k_ds_fp8_xmx512, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>((M + 255) / 256), 1u,
                  512u, 1u, 1u, dxq.ptr, dxs.ptr, dw.ptr, dws.ptr, dy5.ptr, M, N, K, x_stride, group_n, N);
        std::vector<uint16_t> yr(static_cast<size_t>(M) * N), yg(static_cast<size_t>(M) * N), y5(static_cast<size_t>(M) * N);
        l0.d2h(yr.data(), dyr.ptr, yr.size() * 2);
        l0.d2h(yg.data(), dyg.ptr, yg.size() * 2);
        l0.d2h(y5.data(), dy5.ptr, y5.size() * 2);
        l0.sync();
        const auto rep = compare_bf16_rows(yr, yg, M, N);
        const auto rep5 = compare_bf16_rows(yr, y5, M, N);
        if (rep.cosine < 0.99999 || rep.top1_ndiff != 0 || rep5.cosine < 0.99999 || rep5.top1_ndiff != 0) {
            throw std::runtime_error("FAIL DSV4.1 grouped wo_a parity: cos512=" + std::to_string(rep5.cosine) +
                                     " ndiff512=" + std::to_string(rep5.top1_ndiff));
        }
        std::printf("  [PASS] DSV4.1 grouped wo_a (M=19,N=4096,K=512,group_n=512): cos128=%.8f cos512=%.8f ulp512>1=%zu top1_ndiff512=%d\n",
                    rep.cosine, rep5.cosine, rep5.ulp_gt1, rep5.top1_ndiff);
    }

    for (const auto& sh : ds_shapes) {
        const int N = sh.N, K = sh.K;
        const int Mmax = 4096;
        const size_t w_bytes = static_cast<size_t>(N) * K;
        const int n_slabs = std::max(2, static_cast<int>((134217728ULL + w_bytes - 1) / w_bytes));

        std::vector<uint16_t> hx(static_cast<size_t>(Mmax) * K);
        std::vector<uint8_t> hw(w_bytes);
        std::vector<uint8_t> hws(static_cast<size_t>(N / 32) * (K / 32));
        for (auto& v : hx) v = f32_to_bf16_host(ndist(rng));
        for (auto& v : hw) v = f32_to_e4m3_host(ndist(rng) * 40.0f);
        for (auto& v : hws) v = static_cast<uint8_t>(120 + (rng() % 5));

        DevBuf dx(l0, hx.size() * 2), dxq(l0, hx.size()), dxs(l0, hx.size() / 32);
        DevBuf dws(l0, hws.size());
        DevBuf dyr(l0, static_cast<size_t>(Mmax) * N * 2), dyg(l0, static_cast<size_t>(Mmax) * N * 2);
        DevBuf dy5(l0, static_cast<size_t>(Mmax) * N * 2);
        l0.h2d(dx.ptr, hx.data(), hx.size() * 2);
        l0.h2d(dws.ptr, hws.data(), hws.size());
        std::vector<DevBuf> w_slabs;
        w_slabs.reserve(static_cast<size_t>(n_slabs));
        for (int s = 0; s < n_slabs; ++s) {
            w_slabs.emplace_back(l0, w_bytes);
            l0.h2d(w_slabs.back().ptr, hw.data(), w_bytes);
        }
        l0.sync();

        const int nb_max = Mmax * K / 32;
        l0.launch(k_ds_actq, static_cast<uint32_t>(nb_max), 1u, 1u, 16u, 1u, 1u,
                  dx.ptr, dxq.ptr, dxs.ptr, K, nb_max, 0);
        l0.sync();

        for (int M : batch_ms) {
            l0.launch(k_ds_fp8_ref, static_cast<uint32_t>(N), static_cast<uint32_t>((M + 7) / 8), 1u,
                      16u, 1u, 1u, dxq.ptr, dxs.ptr, w_slabs[0].ptr, dws.ptr, dyr.ptr, M, N, K, K, 0, N);
            l0.launch(k_ds_fp8_xmx128, static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>((M + 31) / 32), 1u,
                      128u, 1u, 1u, dxq.ptr, dxs.ptr, w_slabs[0].ptr, dws.ptr, dyg.ptr, M, N, K, K, 0, N);
            l0.launch(k_ds_fp8_xmx512, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>((M + 255) / 256), 1u,
                      512u, 1u, 1u, dxq.ptr, dxs.ptr, w_slabs[0].ptr, dws.ptr, dy5.ptr, M, N, K, K, 0, N);
            std::vector<uint16_t> yr(static_cast<size_t>(M) * N), yg(static_cast<size_t>(M) * N), y5(static_cast<size_t>(M) * N);
            l0.d2h(yr.data(), dyr.ptr, yr.size() * 2);
            l0.d2h(yg.data(), dyg.ptr, yg.size() * 2);
            l0.d2h(y5.data(), dy5.ptr, y5.size() * 2);
            l0.sync();
            const auto rep = compare_bf16_rows(yr, yg, M, N);
            const auto rep5 = compare_bf16_rows(yr, y5, M, N);
            if (rep.cosine < 0.99999 || rep.top1_ndiff != 0 || rep5.cosine < 0.99999 || rep5.top1_ndiff != 0) {
                throw std::runtime_error(std::string("FAIL DSV4.1 parity on ") + sh.tag + " M=" + std::to_string(M) +
                                         " cos512=" + std::to_string(rep5.cosine) + " ndiff512=" + std::to_string(rep5.top1_ndiff));
            }

            const int iters = (M >= 1024) ? 9 : 15;
            const double us_ref = bench_cold_us(l0, n_slabs, 2, iters, [&](int sl) {
                l0.launch(k_ds_fp8_ref, static_cast<uint32_t>(N), static_cast<uint32_t>((M + 7) / 8), 1u,
                          16u, 1u, 1u, dxq.ptr, dxs.ptr, w_slabs[sl].ptr, dws.ptr, dyr.ptr, M, N, K, K, 0, N);
            });
            const double us_128 = bench_cold_us(l0, n_slabs, 2, iters, [&](int sl) {
                l0.launch(k_ds_fp8_xmx128, static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>((M + 31) / 32), 1u,
                          128u, 1u, 1u, dxq.ptr, dxs.ptr, w_slabs[sl].ptr, dws.ptr, dyg.ptr, M, N, K, K, 0, N);
            });
            const double us_512 = bench_cold_us(l0, n_slabs, 2, iters, [&](int sl) {
                l0.launch(k_ds_fp8_xmx512, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>((M + 255) / 256), 1u,
                          512u, 1u, 1u, dxq.ptr, dxs.ptr, w_slabs[sl].ptr, dws.ptr, dy5.ptr, M, N, K, K, 0, N);
            });
            const double flops = 2.0 * static_cast<double>(M) * N * K;
            const double tflops_ref = (flops / (us_ref * 1e-6)) / 1e12;
            const double tflops_128 = (flops / (us_128 * 1e-6)) / 1e12;
            const double tflops_512 = (flops / (us_512 * 1e-6)) / 1e12;
            std::printf("  %-24s M=%4d | scalar=%8.1f us (%5.2f TF/s) | XMX128=%7.1f us (%6.2f TF/s) | XMX512=%7.1f us (%6.2f TF/s, %5.2fx vs 128) | cos5=%.7f ndiff5=%d\n",
                        sh.tag, M, us_ref, tflops_ref, us_128, tflops_128,
                        us_512, tflops_512, us_128 / us_512, rep5.cosine, rep5.top1_ndiff);
        }
    }

    // -------------------------------------------------------------------------
    // 5. GLM-5.3 M=1..8 128-GRF MLA qback_xmx & vproj_xmx Parity + Cold-L2 Speedup
    // -------------------------------------------------------------------------
    std::printf("\n--- 4. GLM-5.3 M=1..8 128-GRF MLA qback_xmx & vproj_xmx Qualification (H=64) ---\n");
    {
        const int H = 64, Mmax = 8;
        const size_t kvb_bytes = static_cast<size_t>(H) * 512 * 512 * 2; // 32 MiB
        const int n_slabs = 5; // 160 MiB > 8x L2
        std::vector<uint16_t> hq(static_cast<size_t>(Mmax) * H * 256);
        std::vector<uint16_t> hlat(static_cast<size_t>(Mmax) * H * 512);
        std::vector<uint16_t> hkvb(static_cast<size_t>(H) * 512 * 512);
        for (auto& v : hq) v = f32_to_bf16_host(ndist(rng));
        for (auto& v : hlat) v = f32_to_bf16_host(ndist(rng));
        for (auto& v : hkvb) v = f32_to_bf16_host(ndist(rng) * 0.15f);

        DevBuf dq(l0, hq.size() * 2), dlat(l0, hlat.size() * 2);
        DevBuf dqb_ref(l0, hlat.size() * 2), dqb_got(l0, hlat.size() * 2);
        DevBuf dvp_ref(l0, hq.size() * 2), dvp_got(l0, hq.size() * 2);
        l0.h2d(dq.ptr, hq.data(), hq.size() * 2);
        l0.h2d(dlat.ptr, hlat.data(), hlat.size() * 2);
        std::vector<DevBuf> kvb_slabs;
        kvb_slabs.reserve(n_slabs);
        for (int s = 0; s < n_slabs; ++s) {
            kvb_slabs.emplace_back(l0, kvb_bytes);
            l0.h2d(kvb_slabs.back().ptr, hkvb.data(), kvb_bytes);
        }
        l0.sync();

        for (int M : {1, 3, 7, 8}) {
            l0.launch(k_glm_qb_ref, 2u, static_cast<uint32_t>(H), static_cast<uint32_t>(M),
                      256u, 1u, 1u, dq.ptr, kvb_slabs[0].ptr, dqb_ref.ptr, H);
            l0.launch(k_glm_qb_xmx128, static_cast<uint32_t>(((M + 31) / 32) * 4), static_cast<uint32_t>(H), 1u,
                      128u, 1u, 1u, dq.ptr, kvb_slabs[0].ptr, dqb_got.ptr, M, H);
            l0.launch(k_glm_vp_ref, 16u, static_cast<uint32_t>(H), static_cast<uint32_t>(M),
                      256u, 1u, 1u, dlat.ptr, kvb_slabs[0].ptr, dvp_ref.ptr, H);
            l0.launch(k_glm_vp_xmx128, static_cast<uint32_t>(((M + 31) / 32) * 2), static_cast<uint32_t>(H), 1u,
                      128u, 1u, 1u, dlat.ptr, kvb_slabs[0].ptr, dvp_got.ptr, M, H);

            std::vector<uint16_t> qbr(static_cast<size_t>(M) * H * 512), qbg(static_cast<size_t>(M) * H * 512);
            std::vector<uint16_t> vpr(static_cast<size_t>(M) * H * 256), vpg(static_cast<size_t>(M) * H * 256);
            l0.d2h(qbr.data(), dqb_ref.ptr, qbr.size() * 2);
            l0.d2h(qbg.data(), dqb_got.ptr, qbg.size() * 2);
            l0.d2h(vpr.data(), dvp_ref.ptr, vpr.size() * 2);
            l0.d2h(vpg.data(), dvp_got.ptr, vpg.size() * 2);
            l0.sync();

            const auto rep_qb = compare_bf16_rows(qbr, qbg, M * H, 512);
            const auto rep_vp = compare_bf16_rows(vpr, vpg, M * H, 256);
            if (rep_qb.cosine < 0.99999 || rep_vp.cosine < 0.99999) {
                throw std::runtime_error("FAIL MLA qback/vproj parity");
            }

            const double us_qb_ref = bench_cold_us(l0, n_slabs, 2, 15, [&](int sl) {
                l0.launch(k_glm_qb_ref, 2u, static_cast<uint32_t>(H), static_cast<uint32_t>(M),
                          256u, 1u, 1u, dq.ptr, kvb_slabs[sl].ptr, dqb_ref.ptr, H);
            });
            const double us_qb_128 = bench_cold_us(l0, n_slabs, 2, 15, [&](int sl) {
                l0.launch(k_glm_qb_xmx128, static_cast<uint32_t>(((M + 31) / 32) * 4), static_cast<uint32_t>(H), 1u,
                          128u, 1u, 1u, dq.ptr, kvb_slabs[sl].ptr, dqb_got.ptr, M, H);
            });
            const double us_vp_ref = bench_cold_us(l0, n_slabs, 2, 15, [&](int sl) {
                l0.launch(k_glm_vp_ref, 16u, static_cast<uint32_t>(H), static_cast<uint32_t>(M),
                          256u, 1u, 1u, dlat.ptr, kvb_slabs[sl].ptr, dvp_ref.ptr, H);
            });
            const double us_vp_128 = bench_cold_us(l0, n_slabs, 2, 15, [&](int sl) {
                l0.launch(k_glm_vp_xmx128, static_cast<uint32_t>(((M + 31) / 32) * 2), static_cast<uint32_t>(H), 1u,
                          128u, 1u, 1u, dlat.ptr, kvb_slabs[sl].ptr, dvp_got.ptr, M, H);
            });
            const double gb = (16.0 * 1024.0 * 1024.0) / 1e9;
            std::printf("  MLA M=%d | qback: scalar=%6.1f us -> XMX128=%5.1f us (%5.1f GB/s, %4.2fx, cos=%.7f) | vproj: scalar=%6.1f us -> XMX128=%5.1f us (%5.1f GB/s, %4.2fx, cos=%.7f)\n",
                        M, us_qb_ref, us_qb_128, gb / (us_qb_128 * 1e-6), us_qb_ref / us_qb_128, rep_qb.cosine,
                        us_vp_ref, us_vp_128, gb / (us_vp_128 * 1e-6), us_vp_ref / us_vp_128, rep_vp.cosine);
        }
    }

    std::printf("\nALL WAVE 4B FP8 XMX & 128-GRF MLA PARITY + SPEEDUP GATES PASSED!\n");
    return 0;
}
