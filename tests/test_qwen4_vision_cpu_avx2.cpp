// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU parity for the AVX2+FMA Qwen4 vision kernels against the scalar path.
// GPU-free. On hosts without AVX2+FMA the AVX2 checks are skipped.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace xe2 {
void qwen4_cpu_vision_gemm_scalar(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
                                  uint16_t* Y, int M, int N, int K, int epilogue);
bool qwen4_cpu_vision_avx2_available();
void qwen4_cpu_vision_gemm_avx2(const uint16_t* A, const uint16_t* W, const uint16_t* bias,
                                uint16_t* Y, int M, int N, int K, int epilogue);
void qwen4_cpu_vision_attn_scalar(const uint16_t* qh, const uint16_t* kh, const float* vh,
                                  uint16_t* norm_out, int h, int N, int D, int hd, int hd_bf16,
                                  int hd_f32, int q0, int q1, float attn_scale, float* scores);
void qwen4_cpu_vision_attn_avx2(const uint16_t* qh, const uint16_t* kh, const float* vh,
                                uint16_t* norm_out, int h, int N, int D, int hd, int hd_bf16,
                                int hd_f32, int q0, int q1, float attn_scale, float* scores);
}

namespace {

int g_fail = 0;

void check(bool ok, const char* label) {
    if (ok) {
        std::printf("[PASS] %s\n", label);
    } else {
        std::fprintf(stderr, "[FAIL] %s\n", label);
        ++g_fail;
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint32_t lcg(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

float rand_f(uint32_t& state) {
    return (static_cast<int>(lcg(state) >> 8) / 8388608.0f) - 1.0f;
}

double cosine(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = bf16_to_f32(a[i]);
        const double y = bf16_to_f32(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

int max_ulp_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    int worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const int d = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        if (d > worst) worst = d;
    }
    return worst;
}

void fill_bf16(std::vector<uint16_t>& v, uint32_t& state) {
    for (uint16_t& x : v) x = f32_to_bf16(rand_f(state));
}

}  // namespace

int main() {
    uint32_t rng = 0xC0FFEEu;
    const int M = 7, N = 11, K = 19;
    std::vector<uint16_t> A((size_t)M * K), W((size_t)N * K), bias((size_t)N);
    fill_bf16(A, rng);
    fill_bf16(W, rng);
    fill_bf16(bias, rng);

    std::vector<uint16_t> y_scalar((size_t)M * N), y_avx2((size_t)M * N);
    xe2::qwen4_cpu_vision_gemm_scalar(A.data(), W.data(), bias.data(), y_scalar.data(), M, N, K, 0);

    if (!xe2::qwen4_cpu_vision_avx2_available()) {
        std::printf("[SKIP] AVX2+FMA is not available on this host\n");
        return g_fail == 0 ? 0 : 1;
    }

    xe2::qwen4_cpu_vision_gemm_avx2(A.data(), W.data(), bias.data(), y_avx2.data(), M, N, K, 0);
    const double gemm_cos = cosine(y_scalar, y_avx2);
    std::printf("gemm cosine %.8f max_bf16_ulp %d\n", gemm_cos, max_ulp_bf16(y_scalar, y_avx2));
    check(gemm_cos > 0.9998, "AVX2 GEMM matches scalar GEMM");

    const int heads_n = 5, hd = 8, D = 16, hd_bf16 = 32, hd_f32 = 16;
    std::vector<uint16_t> qh((size_t)heads_n * hd_bf16, 0), kh((size_t)heads_n * hd_bf16, 0);
    std::vector<float> vh((size_t)heads_n * hd_f32, 0.0f);
    for (int i = 0; i < heads_n; ++i) {
        for (int d = 0; d < hd; ++d) {
            qh[(size_t)i * hd_bf16 + d] = f32_to_bf16(rand_f(rng));
            kh[(size_t)i * hd_bf16 + d] = f32_to_bf16(rand_f(rng));
            vh[(size_t)i * hd_f32 + d] = rand_f(rng);
        }
    }
    std::vector<uint16_t> out_s((size_t)D, 0), out_a((size_t)D, 0);
    std::vector<float> scores_s((size_t)heads_n), scores_a((size_t)heads_n);
    xe2::qwen4_cpu_vision_attn_scalar(qh.data(), kh.data(), vh.data(), out_s.data(), 0, heads_n, D, hd,
                                      hd_bf16, hd_f32, 0, 1, 0.35f, scores_s.data());
    xe2::qwen4_cpu_vision_attn_avx2(qh.data(), kh.data(), vh.data(), out_a.data(), 0, heads_n, D, hd,
                                    hd_bf16, hd_f32, 0, 1, 0.35f, scores_a.data());
    const double attn_cos = cosine(out_s, out_a);
    std::printf("attn cosine %.8f max_bf16_ulp %d\n", attn_cos, max_ulp_bf16(out_s, out_a));
    check(attn_cos > 0.9998, "AVX2 attention matches scalar attention");

    return g_fail == 0 ? 0 : 1;
}
