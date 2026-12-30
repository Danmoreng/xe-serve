// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "xefitq_v4_format.hpp"

#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef XE_SAFETENSORS_CPU_ONLY
#include "l0_runtime.hpp"
#endif

namespace xe2 {

// Guard for SiLU * down_proj fusion: must be disabled whenever down_proj carries an active LoRA
// adapter (otherwise the adapter input would miss the fused intermediate) or XE_XEFITQ_NO_FUSE=1.
inline constexpr bool xefitq_can_fuse_silu_down(bool has_down_lora, const XeFitqV4EnvFlags& env) {
    return !has_down_lora && !env.no_fuse;
}

// Effective LoRA fusion mode for a rotated XeFITQ v4 linear layer.
enum class XeFitqLoraMode : uint8_t {
    Disabled = 0,     // lora_scale == 0.0f or rank == 0: bit-exact ndiff=0 short-circuit
    InputOnly = 1,    // A_rot @ x_rot, unrotated B added post-H_out (XE_XEFITQ_LORA_NO_DOUBLE=1)
    DoubleFused = 2,  // A_rot @ x_rot + B_rot merged pre-H_out (single output FWHT)
};

inline XeFitqLoraMode select_xefitq_lora_mode(
    uint32_t rank,
    float lora_scale,
    uint8_t out_hadamard_dim,
    bool svh_has_zero,
    const XeFitqV4EnvFlags& env = read_xefitq_v4_env_flags()) {
    if (rank == 0 || lora_scale == 0.0f) return XeFitqLoraMode::Disabled;
    if (env.lora_no_double || out_hadamard_dim == 0 || svh_has_zero) {
        return XeFitqLoraMode::InputOnly;
    }
    return XeFitqLoraMode::DoubleFused;
}

inline int xefitq_lora_h_mode(XeFitqLoraMode mode, uint8_t out_hadamard_dim) {
    if (mode != XeFitqLoraMode::DoubleFused) return 0;
    if (out_hadamard_dim == 16u) return 1;
    if (out_hadamard_dim == 128u) return 2;
    return 0;
}

// Load-time input involution fusion:
//   A_rot[r, :] = alpha * H_in(A[r, :] * suh_inv[:]), where A is row-major [R, K].
// Since x_rot = H_in(suh * x) and H_in is symmetric orthogonal (H_in^2 = I):
//   A_rot @ x_rot == alpha * A @ x.
inline std::vector<float> precompute_xefitq_lora_a_rot(
    std::span<const float> a_row_major,  // [R * K]
    uint32_t R,
    uint32_t K,
    float alpha,
    uint32_t in_hadamard_dim,            // 0 (identity), 16, or 128
    std::span<const float> suh_f32 = {}) {
    if (a_row_major.size() != size_t(R) * size_t(K)) {
        throw std::invalid_argument("precompute_xefitq_lora_a_rot: A size mismatch");
    }
    if (in_hadamard_dim != 0u && in_hadamard_dim != 16u && in_hadamard_dim != 128u) {
        throw std::invalid_argument("precompute_xefitq_lora_a_rot: in_hadamard_dim must be 0, 16, or 128");
    }
    if (in_hadamard_dim != 0u && (K % in_hadamard_dim) != 0u) {
        throw std::invalid_argument("precompute_xefitq_lora_a_rot: K not divisible by in_hadamard_dim");
    }
    if (!suh_f32.empty() && suh_f32.size() != K) {
        throw std::invalid_argument("precompute_xefitq_lora_a_rot: suh size mismatch");
    }

    std::vector<float> out(size_t(R) * size_t(K), 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        float* dst = out.data() + size_t(r) * K;
        const float* src = a_row_major.data() + size_t(r) * K;
        for (uint32_t k = 0; k < K; ++k) {
            float inv_s = 1.0f;
            if (!suh_f32.empty()) {
                if (suh_f32[k] == 0.0f) {
                    throw std::invalid_argument("precompute_xefitq_lora_a_rot: zero entry in suh");
                }
                inv_s = 1.0f / suh_f32[k];
            }
            dst[k] = alpha * src[k] * inv_s;
        }
        if (in_hadamard_dim != 0u) {
            xefitq_v4_fwht_inplace_f32(std::span<float>{dst, K}, static_cast<int>(in_hadamard_dim));
        }
    }
    return out;
}

// Overload accepting bit-1 Rademacher suh directly (suh_inv == suh in {-1, +1}).
inline std::vector<float> precompute_xefitq_lora_a_rot_bit1(
    std::span<const float> a_row_major,
    uint32_t R,
    uint32_t K,
    float alpha,
    uint32_t in_hadamard_dim,
    std::span<const uint8_t> suh_bit1) {
    if (suh_bit1.size() != (K + 7u) / 8u) {
        throw std::invalid_argument("precompute_xefitq_lora_a_rot_bit1: suh_bit1 size mismatch");
    }
    std::vector<float> suh(K, 1.0f);
    for (uint32_t k = 0; k < K; ++k) {
        suh[k] = (((suh_bit1[k >> 3] >> (k & 7u)) & 1u) != 0u) ? -1.0f : 1.0f;
    }
    return precompute_xefitq_lora_a_rot(a_row_major, R, K, alpha, in_hadamard_dim, suh);
}

// Load-time output involution fusion:
//   B_rot[:, r] = H_out(B[:, r] / svh[:]), where B is row-major [N, R].
// Then S_v * H_out(y_rot + lora_scale * B_rot @ h) == S_v * H_out(y_rot) + lora_scale * B @ h.
inline std::vector<float> precompute_xefitq_lora_b_rot(
    std::span<const float> b_row_major,  // [N * R]
    uint32_t N,
    uint32_t R,
    uint32_t out_hadamard_dim,           // 0, 16, or 128
    std::span<const float> svh_f32 = {}) {
    if (b_row_major.size() != size_t(N) * size_t(R)) {
        throw std::invalid_argument("precompute_xefitq_lora_b_rot: B size mismatch");
    }
    if (out_hadamard_dim != 0u && out_hadamard_dim != 16u && out_hadamard_dim != 128u) {
        throw std::invalid_argument("precompute_xefitq_lora_b_rot: out_hadamard_dim must be 0, 16, or 128");
    }
    if (out_hadamard_dim != 0u && (N % out_hadamard_dim) != 0u) {
        throw std::invalid_argument("precompute_xefitq_lora_b_rot: N not divisible by out_hadamard_dim");
    }
    if (!svh_f32.empty() && svh_f32.size() != N) {
        throw std::invalid_argument("precompute_xefitq_lora_b_rot: svh size mismatch");
    }

    std::vector<float> out(size_t(N) * size_t(R), 0.0f);
    std::vector<float> col(N, 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t n = 0; n < N; ++n) {
            float inv_v = 1.0f;
            if (!svh_f32.empty()) {
                if (svh_f32[n] == 0.0f) {
                    throw std::invalid_argument("precompute_xefitq_lora_b_rot: zero entry in svh");
                }
                inv_v = 1.0f / svh_f32[n];
            }
            col[n] = b_row_major[size_t(n) * R + r] * inv_v;
        }
        if (out_hadamard_dim != 0u) {
            xefitq_v4_fwht_inplace_f32(std::span<float>{col}, static_cast<int>(out_hadamard_dim));
        }
        for (uint32_t n = 0; n < N; ++n) out[size_t(n) * R + r] = col[n];
    }
    return out;
}

// Pure-CPU reference merge matching xefitq_v4_lora_merge_rot_bf16 semantics:
//   - lora_scale == 0 && h_mode == 0: bit-exact copy of base_in (ndiff = 0).
//   - h_mode == 0: base_in + lora_scale * B @ (A_rot @ x_rot)
//   - h_mode in {1,2}: svh * H_{16,128}(base_rot + lora_scale * B_rot @ (A_rot @ x_rot))
inline std::vector<float> eval_xefitq_lora_merge_f32(
    std::span<const float> base_in,   // [N] (final base if h_mode==0, pre-H_out base_rot if h_mode!=0)
    std::span<const float> x_rot,     // [K]
    std::span<const float> a_rot,     // [R * K]
    std::span<const float> b_mat,     // [N * R] (B if h_mode==0, B_rot if h_mode!=0)
    std::span<const float> svh_f32,   // [N] or empty
    uint32_t N,
    uint32_t K,
    uint32_t R,
    float lora_scale,
    int h_mode) {
    if (base_in.size() != N) throw std::invalid_argument("eval_xefitq_lora_merge_f32: base size mismatch");
    std::vector<float> out(base_in.begin(), base_in.end());
    if (lora_scale == 0.0f && h_mode == 0) return out;  // Bit-exact ndiff = 0 short-circuit

    std::vector<float> h(R, 0.0f);
    if (lora_scale != 0.0f && R > 0) {
        for (uint32_t r = 0; r < R; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += double(a_rot[size_t(r) * K + k]) * double(x_rot[k]);
            }
            h[r] = static_cast<float>(acc);
        }
        for (uint32_t n = 0; n < N; ++n) {
            double delta = 0.0;
            for (uint32_t r = 0; r < R; ++r) {
                delta += double(b_mat[size_t(n) * R + r]) * double(h[r]);
            }
            out[n] = static_cast<float>(double(out[n]) + double(lora_scale) * delta);
        }
    }
    if (h_mode == 1 || h_mode == 2) {
        const int hdim = (h_mode == 1) ? 16 : 128;
        xefitq_v4_fwht_inplace_f32(std::span<float>{out}, hdim);
        if (!svh_f32.empty()) {
            for (uint32_t n = 0; n < N; ++n) out[n] *= svh_f32[n];
        }
    }
    return out;
}

#ifndef XE_SAFETENSORS_CPU_ONLY

// RAII device storage for one pre-rotated XeFITQ v4 LoRA adapter (A_rot [R,K], B_mat [N,R] in FP16).
class XeFitqV4LoraGpu {
public:
    XeFitqV4LoraGpu() = default;
    XeFitqV4LoraGpu(const XeFitqV4LoraGpu&) = delete;
    XeFitqV4LoraGpu& operator=(const XeFitqV4LoraGpu&) = delete;
    XeFitqV4LoraGpu(XeFitqV4LoraGpu&& o) noexcept { move_from(std::move(o)); }
    XeFitqV4LoraGpu& operator=(XeFitqV4LoraGpu&& o) noexcept {
        if (this != &o) { reset(); move_from(std::move(o)); }
        return *this;
    }
    ~XeFitqV4LoraGpu() { reset(); }

    void upload(L0Runtime& l0, uint32_t N, uint32_t K, uint32_t R, int h_mode,
                std::span<const float> a_rot_f32, std::span<const float> b_mat_f32) {
        reset();
        if (R == 0 || a_rot_f32.size() != size_t(R) * K || b_mat_f32.size() != size_t(N) * R) {
            throw std::invalid_argument("XeFitqV4LoraGpu::upload: invalid adapter shapes");
        }
        std::vector<uint16_t> a16(a_rot_f32.size()), b16(b_mat_f32.size());
        for (size_t i = 0; i < a16.size(); ++i) a16[i] = xefitq_v4_f32_to_fp16_rne(a_rot_f32[i]);
        for (size_t i = 0; i < b16.size(); ++i) b16[i] = xefitq_v4_f32_to_fp16_rne(b_mat_f32[i]);

        l0_ = &l0;
        N_ = N; K_ = K; R_ = R; h_mode_ = h_mode;
        a_bytes_ = a16.size() * 2u;
        b_bytes_ = b16.size() * 2u;
        try {
            d_a_rot_ = l0_->alloc_device(a_bytes_);
            d_b_mat_ = l0_->alloc_device(b_bytes_);
            l0_->h2d(d_a_rot_, a16.data(), a_bytes_);
            l0_->h2d(d_b_mat_, b16.data(), b_bytes_);
            l0_->sync();
        } catch (...) {
            reset();
            throw;
        }
    }

    void reset() noexcept {
        if (l0_) {
            if (d_b_mat_) l0_->free_device(d_b_mat_, b_bytes_);
            if (d_a_rot_) l0_->free_device(d_a_rot_, a_bytes_);
        }
        l0_ = nullptr; d_a_rot_ = d_b_mat_ = nullptr;
        a_bytes_ = b_bytes_ = 0; N_ = K_ = R_ = 0; h_mode_ = 0;
    }

    void* d_a_rot() const noexcept { return d_a_rot_; }
    void* d_b_mat() const noexcept { return d_b_mat_; }
    uint32_t N() const noexcept { return N_; }
    uint32_t K() const noexcept { return K_; }
    uint32_t R() const noexcept { return R_; }
    int h_mode() const noexcept { return h_mode_; }

private:
    void move_from(XeFitqV4LoraGpu&& o) noexcept {
        l0_ = std::exchange(o.l0_, nullptr);
        d_a_rot_ = std::exchange(o.d_a_rot_, nullptr); d_b_mat_ = std::exchange(o.d_b_mat_, nullptr);
        a_bytes_ = std::exchange(o.a_bytes_, 0);       b_bytes_ = std::exchange(o.b_bytes_, 0);
        N_ = std::exchange(o.N_, 0); K_ = std::exchange(o.K_, 0);
        R_ = std::exchange(o.R_, 0); h_mode_ = std::exchange(o.h_mode_, 0);
    }

    L0Runtime* l0_ = nullptr;
    void *d_a_rot_ = nullptr, *d_b_mat_ = nullptr;
    size_t a_bytes_ = 0, b_bytes_ = 0;
    uint32_t N_ = 0, K_ = 0, R_ = 0;
    int h_mode_ = 0;
};

#endif // XE_SAFETENSORS_CPU_ONLY
} // namespace xe2
