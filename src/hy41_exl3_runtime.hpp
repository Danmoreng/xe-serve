// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Header-only C++20 GPU runtime and dispatch helpers for Hy4.1-flash (hy_v4_flash) EXL3 (mul1).
// Wraps shared qwen4_exl3 (256-GRF prefill), qwen4_exl3_decode128 (128-GRF decode/verify),
// and hy41_exl3_ops (128-GRF planner, input/SwiGLU Hadamard-128 rotation, FP32 accumulation).

#include "dsv41_moe_prefill.hpp"
#include "exl3_dense_dec_sk.hpp"
#include "exl3_dense_prefill.hpp"
#include "hy41_exl3.hpp"
#include "l0_runtime.hpp"
#include "qwen4_exl3.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace xe2 {

inline constexpr int kHy41Exl3MaxSmallM = 8;
inline constexpr int kHy41Exl3MaxTopK = 16;
inline constexpr int kHy41Exl3MaxSmallPairs = kHy41Exl3MaxSmallM * kHy41Exl3MaxTopK;

inline constexpr const char* kHy41Exl3OpsBuildFlags = "-cl-std=CL3.0";
inline constexpr const char* kHy41Exl3Dec128BuildFlags = "-cl-std=CL3.0 -cl-mad-enable";
inline constexpr const char* kHy41Exl3PrefillBuildFlags =
    "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread";

// Dense EXL3 (mul1) linear projection descriptors (super-tile weights + Hadamard F16 scales).
struct Hy41Exl3DenseLinear {
    void* w_pack = nullptr;   // [(K/128) * (2*bits2), N] uint32 canonical 128-K super-tiles
    void* suh = nullptr;      // [K] F16
    void* svh = nullptr;      // [N] F16
    int N = 0;
    int K = 0;
    int bits2 = 0;
    int apply_h128 = 1;

    bool valid() const noexcept {
        return w_pack != nullptr && suh != nullptr && svh != nullptr &&
               N > 0 && (N % 128) == 0 && K > 0 && (K % 128) == 0 &&
               exl3_valid_bits2(bits2);
    }
};

// Resident EXL3 (mul1) routed-expert buffers for one Hy4.1 MoE layer.
// Weight packs and svh buffers are contiguous per projection ([local_E, ...]) to match
// qwen4_exl3's exl3_mul1_moe_dec_b* and exl3_mul1_moe_pre_f16_b* indexing.
struct Hy41Exl3MoeWeights {
    bool fused_gate_up = false;
    int local_E = 0;
    int latent_dim = 1536;
    int moe_inter_dim = 1536;
    int gate_bits2 = 0;
    int up_bits2 = 0;
    int down_bits2 = 0;

    void* slot_map_dev = nullptr;  // [num_experts] int32, -1 if not owned by this rank

    // When fused_gate_up == true: gate_* hold [L -> 2*I] fused gate_up_proj; up_* are nullptr.
    // When fused_gate_up == false: gate_* and up_* each hold [L -> I].
    void* gate_w = nullptr;        // [local_E, ...] uint32 super-tiles
    void* gate_suh = nullptr;      // [local_E, suh_stride] F16 (or slab + suh_off)
    void* gate_svh = nullptr;      // [local_E, fused ? 2*I : I] F16

    void* up_w = nullptr;          // [local_E, ...] uint32 super-tiles (unfused only)
    void* up_suh = nullptr;        // [local_E, suh_stride] F16 (unfused only)
    void* up_svh = nullptr;        // [local_E, I] F16 (unfused only)

    void* down_w = nullptr;        // [local_E, ...] uint32 super-tiles [I -> L]
    void* down_suh = nullptr;      // [local_E, suh_stride] F16
    void* down_svh = nullptr;      // [local_E, L] F16

    // Stride between consecutive slots in suh (in F16 elements); 0 defaults to K (L for gate/up, I for down).
    uint64_t gate_suh_stride = 0;
    uint64_t up_suh_stride = 0;
    uint64_t down_suh_stride = 0;

    bool valid() const noexcept {
        if (local_E <= 0 || slot_map_dev == nullptr) return false;
        if (latent_dim <= 0 || (latent_dim % 128) != 0) return false;
        if (moe_inter_dim <= 0 || (moe_inter_dim % 128) != 0) return false;
        if (!exl3_moe_valid_bits2(gate_bits2) || !exl3_moe_valid_bits2(down_bits2)) return false;
        if (gate_w == nullptr || gate_suh == nullptr || gate_svh == nullptr) return false;
        if (down_w == nullptr || down_suh == nullptr || down_svh == nullptr) return false;
        if (!fused_gate_up) {
            if (!exl3_moe_valid_bits2(up_bits2)) return false;
            if (up_w == nullptr || up_suh == nullptr || up_svh == nullptr) return false;
        }
        return true;
    }
};

// Loaded kernel handles for Hy4.1 EXL3 dense + MoE execution.
class Hy41Exl3Kernels {
public:
    Hy41Exl3Kernels() = default;
    ~Hy41Exl3Kernels() { reset(); }

    Hy41Exl3Kernels(const Hy41Exl3Kernels&) = delete;
    Hy41Exl3Kernels& operator=(const Hy41Exl3Kernels&) = delete;

    ze_module_handle_t mod_exl3 = nullptr;
    ze_module_handle_t mod_exl3_128 = nullptr;
    ze_module_handle_t mod_ops = nullptr;
    ze_module_handle_t mod_dsv41 = nullptr;

    // Shared dense EXL3 kernels (qwen4_exl3 + qwen4_exl3_decode128)
    ze_kernel_handle_t dense_in_f16 = nullptr;   // exl3_input_had128_bf16
    ze_kernel_handle_t dense_in_i8 = nullptr;    // exl3_input_had128_actq_g128
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> dense_dec{};
    std::array<ze_kernel_handle_t, kExl3NumLmHeadBitrates> lmhead_dec{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates> dense_pre_i8{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> dense_pre_f16{};
    Exl3DecSk sk{};

    // Shared routed-MoE EXL3 kernels (qwen4_exl3 + qwen4_exl3_decode128)
    std::array<ze_kernel_handle_t, kExl3NumMoeBitrates> moe_dec{};
    std::array<ze_kernel_handle_t, kExl3NumMoeBitrates> moe_pre_f16{};
    std::array<ze_kernel_handle_t, kExl3NumMoeBitrates> moe_pre32_f16{};

    // Slab-indexed EXL3 MoE decode & 367-TOPS INT8 XMX prefill kernels
    ze_kernel_handle_t moe_rot_slab = nullptr;
    ze_kernel_handle_t moe_actq_slab = nullptr;
    ze_kernel_handle_t moe_dec_slab_b3 = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> moe_dec_slab{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates> moe_pre_i8_slab{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates> moe_strip_i8_slab{};
    ze_kernel_handle_t moe_gemm_i8_grp = nullptr;
    ze_kernel_handle_t dsv41_swiglu = nullptr;
    ze_kernel_handle_t dsv41_swiglu_rot_slab = nullptr;
    ze_kernel_handle_t dsv41_swiglu_rot_actq_slab = nullptr;
    ze_kernel_handle_t dsv41_accum_block = nullptr;

    // Hy4.1 EXL3 MoE glue kernels (hy41_exl3_ops)
    ze_kernel_handle_t plan_small = nullptr;
    ze_kernel_handle_t expert_rot = nullptr;
    ze_kernel_handle_t clamped_swiglu_rot = nullptr;
    ze_kernel_handle_t accum_lat_f32 = nullptr;
    ze_kernel_handle_t moe_rot_asum_gu_slab = nullptr;
    ze_kernel_handle_t moe_swiglu_rot_asum_slab = nullptr;
    ze_kernel_handle_t moe_accum_rot_asum = nullptr;
    ze_kernel_handle_t moe_dec_slab_ha256_b6 = nullptr;
    ze_kernel_handle_t moe_dec_slab_ha256_b6_fast = nullptr;
    ze_kernel_handle_t moe_dec_slab_ha256_b7 = nullptr;

    ze_kernel_handle_t moe_dec_slab_ha256(int bits2) const noexcept {
        if (bits2 == 6) {
            static const bool no_b6_fast = []() {
                const char* e = std::getenv("XE_HY41_NO_EXL3_MOE_B6_FAST");
                return e != nullptr && e[0] != '\0' && e[0] != '0';
            }();
            if (!no_b6_fast && moe_dec_slab_ha256_b6_fast != nullptr) return moe_dec_slab_ha256_b6_fast;
            return moe_dec_slab_ha256_b6;
        }
        if (bits2 == 7) return moe_dec_slab_ha256_b7;
        return nullptr;
    }

    bool slab_ready() const noexcept {
        return moe_rot_slab != nullptr && moe_actq_slab != nullptr &&
               dsv41_swiglu != nullptr && dsv41_swiglu_rot_slab != nullptr &&
               dsv41_accum_block != nullptr;
    }

    Dsv41MoePrefillKernels make_prefill_kernels() const noexcept {
        Dsv41MoePrefillKernels kp;
        kp.actq = moe_actq_slab;
        kp.rot = moe_rot_slab;
        kp.dec_b3 = moe_dec_slab_b3;
        kp.dec = moe_dec_slab;
        kp.pre_i8 = moe_pre_i8_slab;
        kp.strip = moe_strip_i8_slab;
        kp.gemm = moe_gemm_i8_grp;
        kp.swiglu = dsv41_swiglu;
        kp.swiglu_rot_actq = dsv41_swiglu_rot_actq_slab;
        kp.accum = dsv41_accum_block;
        return kp;
    }

    bool ready() const noexcept {
        return mod_exl3 != nullptr && mod_exl3_128 != nullptr && mod_ops != nullptr &&
               plan_small != nullptr && expert_rot != nullptr &&
               clamped_swiglu_rot != nullptr && accum_lat_f32 != nullptr;
    }

    void reset() noexcept {
        if (rt_ != nullptr) {
            if (sk.part != nullptr) rt_->free_device(sk.part);
            if (sk.pair_asum != nullptr) rt_->free_device(sk.pair_asum);
            if (sk.strip != nullptr) rt_->free_device(sk.strip);
        }
        rt_ = nullptr;
        mod_exl3 = mod_exl3_128 = mod_ops = mod_dsv41 = nullptr;
        dense_in_f16 = dense_in_i8 = nullptr;
        dense_dec.fill(nullptr); lmhead_dec.fill(nullptr);
        dense_pre_i8.fill(nullptr); dense_pre_f16.fill(nullptr);
        sk = Exl3DecSk{};
        moe_dec.fill(nullptr); moe_pre_f16.fill(nullptr); moe_pre32_f16.fill(nullptr);
        moe_rot_slab = moe_actq_slab = moe_dec_slab_b3 = moe_gemm_i8_grp = nullptr;
        moe_dec_slab.fill(nullptr); moe_pre_i8_slab.fill(nullptr); moe_strip_i8_slab.fill(nullptr);
        dsv41_swiglu = dsv41_swiglu_rot_slab = dsv41_swiglu_rot_actq_slab = dsv41_accum_block = nullptr;
        plan_small = expert_rot = clamped_swiglu_rot = accum_lat_f32 = nullptr;
        moe_rot_asum_gu_slab = moe_swiglu_rot_asum_slab = moe_accum_rot_asum = nullptr;
        moe_dec_slab_ha256_b6 = moe_dec_slab_ha256_b6_fast = moe_dec_slab_ha256_b7 = nullptr;
    }

    void load(L0Runtime& rt, const std::string& kernel_dir, bool load_dp_strip = true) {
        reset();
        rt_ = &rt;
        try {
            mod_exl3 = rt.load_module(kernel_dir, "qwen4_exl3", kHy41Exl3PrefillBuildFlags);
            mod_exl3_128 = rt.load_module(kernel_dir, "qwen4_exl3_decode128", kHy41Exl3Dec128BuildFlags);
            mod_ops = rt.load_module(kernel_dir, "hy41_exl3_ops", kHy41Exl3OpsBuildFlags);

            dense_in_f16 = require_zero_spill(rt, mod_exl3_128, "exl3_input_had128_bf16");
            dense_in_i8 = require_zero_spill(rt, mod_exl3_128, "exl3_input_had128_actq_g128");

            for (size_t i = 0; i < kExl3AllBits2.size(); ++i) {
                const std::string suf = "b" + std::to_string(kExl3AllBits2[i]);
                dense_dec[i] = require_zero_spill(rt, mod_exl3_128, "exl3_mul1_dense_dec_" + suf);
                dense_pre_f16[i] = require_zero_spill(rt, mod_exl3, "exl3_mul1_dense_pre_f16_" + suf);
            }
            for (size_t i = 0; i < kExl3LmHeadBits2.size(); ++i) {
                const std::string suf = "b" + std::to_string(kExl3LmHeadBits2[i]);
                lmhead_dec[i] = require_zero_spill(rt, mod_exl3_128, "exl3_mul1_lmhead_dec_" + suf);
            }
            for (int i = 0; i < kExl3NumI8Bitrates; ++i) {
                const std::string suf = "b" + std::to_string(kExl3AllBits2[static_cast<size_t>(i)]);
                dense_pre_i8[static_cast<size_t>(i)] =
                    require_zero_spill(rt, mod_exl3, "exl3_mul1_dense_pre_i8_" + suf);
            }

            sk = exl3_dec_sk_load(rt, mod_exl3_128);
            if (load_dp_strip && exl3_dp_parse_enable_env(std::getenv("XE_EXL3_DENSE_STRIP"))) {
                const bool dense_auto_i8 = !env_flag_on("XE_NO_EXL3_DENSE_AUTO_I8");
                sk.prefill = exl3_dp_load_kernels(rt, kernel_dir, dense_auto_i8, dense_in_f16, dense_in_i8, false);
                exl3_dp_attach_decode128_prep(rt, sk.prefill, mod_exl3_128);
                sk.strip = rt.alloc_device(exl3_dp_scratch_bytes(), 64);
            }

            for (int i = 0; i < kExl3NumMoeBitrates; ++i) {
                const std::string suf = "b" + std::to_string(kExl3AllBits2[static_cast<size_t>(i)]);
                moe_dec[static_cast<size_t>(i)] =
                    require_zero_spill(rt, mod_exl3_128, "exl3_mul1_moe_dec_" + suf);
                moe_pre_f16[static_cast<size_t>(i)] =
                    require_zero_spill(rt, mod_exl3, "exl3_mul1_moe_pre_f16_" + suf);
                if (ze_kernel_handle_t k32 = rt.try_get_kernel(mod_exl3_128, "exl3_mul1_moe_pre32_f16_" + suf)) {
                    assert_kernel_zero_spill(k32, "exl3_mul1_moe_pre32_f16_" + suf);
                    moe_pre32_f16[static_cast<size_t>(i)] = k32;
                }
            }

            plan_small = require_zero_spill(rt, mod_ops, "hy41_exl3_plan_small");
            expert_rot = require_zero_spill(rt, mod_ops, "hy41_exl3_expert_rot_f16");
            clamped_swiglu_rot = require_zero_spill(rt, mod_ops, "hy41_exl3_clamped_swiglu_rot_f16");
            accum_lat_f32 = require_zero_spill(rt, mod_ops, "hy41_exl3_accum_lat_f32");
            if (ze_kernel_handle_t k = rt.try_get_kernel(mod_ops, "hy41_moe_rot_asum_gu_slab_bf16")) {
                assert_kernel_zero_spill(k, "hy41_moe_rot_asum_gu_slab_bf16");
                moe_rot_asum_gu_slab = k;
            }
            if (ze_kernel_handle_t k = rt.try_get_kernel(mod_ops, "hy41_moe_swiglu_rot_asum_slab")) {
                assert_kernel_zero_spill(k, "hy41_moe_swiglu_rot_asum_slab");
                moe_swiglu_rot_asum_slab = k;
            }
            if (ze_kernel_handle_t k = rt.try_get_kernel(mod_ops, "hy41_moe_accum_rot_asum_f16")) {
                assert_kernel_zero_spill(k, "hy41_moe_accum_rot_asum_f16");
                moe_accum_rot_asum = k;
            }

            // Load slab-indexed EXL3 MoE decode & 367-TOPS INT8 XMX prefill kernels
            if (ze_kernel_handle_t kr = rt.try_get_kernel(mod_exl3_128, "exl3_moe_input_had128_slab_bf16")) {
                assert_kernel_zero_spill(kr, "exl3_moe_input_had128_slab_bf16");
                moe_rot_slab = kr;
                moe_actq_slab = require_zero_spill(rt, mod_exl3_128, "exl3_moe_input_had128_actq_slab_g128");
                if (ze_kernel_handle_t kb3 = rt.try_get_kernel(mod_exl3_128, "exl3_mul1_moe_dec_slab_b3")) {
                    assert_kernel_zero_spill(kb3, "exl3_mul1_moe_dec_slab_b3");
                    moe_dec_slab_b3 = kb3;
                }
                for (size_t i = 0; i < kExl3AllBits2.size(); ++i) {
                    const std::string nm = "exl3_mul1_moe_dec_slab_b" + std::to_string(kExl3AllBits2[i]);
                    moe_dec_slab[i] = require_zero_spill(rt, mod_exl3_128, nm);
                }
                if (ze_kernel_handle_t k6 = rt.try_get_kernel(mod_exl3_128, "exl3_mul1_moe_dec_slab_b6_ha256")) {
                    assert_kernel_zero_spill(k6, "exl3_mul1_moe_dec_slab_b6_ha256");
                    moe_dec_slab_ha256_b6 = k6;
                }
                if (ze_kernel_handle_t k6f = rt.try_get_kernel(mod_exl3_128, "exl3_mul1_moe_dec_slab_b6_ha256_fast")) {
                    assert_kernel_zero_spill(k6f, "exl3_mul1_moe_dec_slab_b6_ha256_fast");
                    moe_dec_slab_ha256_b6_fast = k6f;
                }
                if (ze_kernel_handle_t k7 = rt.try_get_kernel(mod_exl3_128, "exl3_mul1_moe_dec_slab_b7_ha256")) {
                    assert_kernel_zero_spill(k7, "exl3_mul1_moe_dec_slab_b7_ha256");
                    moe_dec_slab_ha256_b7 = k7;
                }
                for (size_t i = 0; i < moe_pre_i8_slab.size(); ++i) {
                    const std::string nm = "exl3_mul1_moe_pre_i8_slab_b" + std::to_string(kExl3AllBits2[i]);
                    moe_pre_i8_slab[i] = require_zero_spill(rt, mod_exl3, nm);
                }
                if (sk.prefill.ready() && sk.prefill.module != nullptr) {
                    for (size_t i = 0; i < moe_strip_i8_slab.size(); ++i) {
                        const std::string nm = "exl3_dp_strip_i8_slab_b" + std::to_string(kExl3AllBits2[i]);
                        if (ze_kernel_handle_t ks = rt.try_get_kernel(sk.prefill.module, nm)) {
                            assert_kernel_zero_spill(ks, nm);
                            moe_strip_i8_slab[i] = ks;
                        }
                    }
                    if (ze_kernel_handle_t kg = rt.try_get_kernel(sk.prefill.module, "exl3_dp_gemm_i8_grp")) {
                        assert_kernel_zero_spill(kg, "exl3_dp_gemm_i8_grp");
                        moe_gemm_i8_grp = kg;
                    }
                }
                mod_dsv41 = rt.load_module(kernel_dir, "deepseek_v41_ops", kHy41Exl3OpsBuildFlags);
                dsv41_swiglu = require_zero_spill(rt, mod_dsv41, "dsv41_swiglu");
                dsv41_swiglu_rot_slab = require_zero_spill(rt, mod_dsv41, "dsv41_moe_swiglu_rot_slab");
                if (ze_kernel_handle_t kfs = rt.try_get_kernel(mod_dsv41, "dsv41_moe_swiglu_rot_actq_slab")) {
                    assert_kernel_zero_spill(kfs, "dsv41_moe_swiglu_rot_actq_slab");
                    dsv41_swiglu_rot_actq_slab = kfs;
                }
                dsv41_accum_block = require_zero_spill(rt, mod_dsv41, "dsv41_moe_accum_block_bf16");
            }
        } catch (...) {
            reset();
            throw;
        }
    }

private:
    L0Runtime* rt_ = nullptr;

    static void assert_kernel_zero_spill(ze_kernel_handle_t k, const std::string& name) {
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(zeKernelGetProperties(k, &kp), name.c_str());
        if (kp.spillMemSize != 0) {
            hy41_exl3_fail("kernel '" + name + "' spilled " + std::to_string(kp.spillMemSize) + " B");
        }
    }

    static ze_kernel_handle_t require_zero_spill(L0Runtime& rt, ze_module_handle_t mod, const std::string& name) {
        ze_kernel_handle_t k = rt.get_kernel(mod, name);
        assert_kernel_zero_spill(k, name);
        return k;
    }
};

// Reusable GPU scratch buffers for Hy4.1 EXL3 dense and MoE steps.
class Hy41Exl3Scratch {
public:
    Hy41Exl3Scratch() = default;
    ~Hy41Exl3Scratch() { reset(); }

    Hy41Exl3Scratch(const Hy41Exl3Scratch&) = delete;
    Hy41Exl3Scratch& operator=(const Hy41Exl3Scratch&) = delete;

    void init(L0Runtime& rt,
              int max_rows,
              int max_dense_k,
              int max_moe_pairs = kHy41Exl3MaxSmallPairs,
              int latent_dim = 1536,
              int moe_inter_dim = 1536,
              bool alloc_unfused_up = true) {
        if (max_rows <= 0 || max_dense_k <= 0 || (max_dense_k % 128) != 0 ||
            max_moe_pairs <= 0 || latent_dim <= 0 || (latent_dim % 128) != 0 ||
            moe_inter_dim <= 0 || (moe_inter_dim % 128) != 0) {
            throw std::invalid_argument("Hy41Exl3Scratch: invalid dimensions");
        }
        reset();
        rt_ = &rt;
        max_rows_ = max_rows;
        max_dense_k_ = max_dense_k;
        max_moe_pairs_ = max_moe_pairs;
        latent_dim_ = latent_dim;
        moe_inter_dim_ = moe_inter_dim;

        try {
            const size_t dense_elems = static_cast<size_t>(max_rows_) * static_cast<size_t>(max_dense_k_);
            d_dense_a_f16_ = rt_->alloc_device(dense_elems * sizeof(uint16_t), 64);
            d_dense_a_i8_ = rt_->alloc_device(dense_elems, 64);
            d_dense_sx_ = rt_->alloc_device(
                static_cast<size_t>(max_dense_k_ / 128) * static_cast<size_t>(max_rows_) * sizeof(float), 64);
            d_dense_xhat_ = rt_->alloc_device(static_cast<size_t>(max_rows_) * sizeof(float), 64);

            d_moe_ids_ = rt_->alloc_device(static_cast<size_t>(max_moe_pairs_) * sizeof(int32_t), 64);
            d_moe_grp_ = rt_->alloc_device(3ULL * static_cast<size_t>(kHy41Exl3MaxSmallPairs) * sizeof(int32_t), 64);
            d_moe_a_gate_ =
                rt_->alloc_device(static_cast<size_t>(max_moe_pairs_) * static_cast<size_t>(latent_dim_) * sizeof(uint16_t), 64);
            if (alloc_unfused_up) {
                d_moe_a_up_ = rt_->alloc_device(
                    static_cast<size_t>(max_moe_pairs_) * static_cast<size_t>(latent_dim_) * sizeof(uint16_t), 64);
            }
            d_moe_gu_out_ = rt_->alloc_device(
                2ULL * static_cast<size_t>(max_moe_pairs_) * static_cast<size_t>(moe_inter_dim_) * sizeof(uint16_t), 64);
            d_moe_h_rot_ = rt_->alloc_device(
                static_cast<size_t>(max_moe_pairs_) * static_cast<size_t>(moe_inter_dim_) * sizeof(uint16_t), 64);
            d_moe_y_ = rt_->alloc_device(
                static_cast<size_t>(max_moe_pairs_) * static_cast<size_t>(latent_dim_) * sizeof(uint16_t), 64);
        } catch (...) {
            reset();
            throw;
        }
    }

    void reset() noexcept {
        if (rt_ != nullptr) {
            if (d_dense_a_f16_ != nullptr) rt_->free_device(d_dense_a_f16_);
            if (d_dense_a_i8_ != nullptr) rt_->free_device(d_dense_a_i8_);
            if (d_dense_sx_ != nullptr) rt_->free_device(d_dense_sx_);
            if (d_dense_xhat_ != nullptr) rt_->free_device(d_dense_xhat_);
            if (d_moe_ids_ != nullptr) rt_->free_device(d_moe_ids_);
            if (d_moe_grp_ != nullptr) rt_->free_device(d_moe_grp_);
            if (d_moe_a_gate_ != nullptr) rt_->free_device(d_moe_a_gate_);
            if (d_moe_a_up_ != nullptr) rt_->free_device(d_moe_a_up_);
            if (d_moe_gu_out_ != nullptr) rt_->free_device(d_moe_gu_out_);
            if (d_moe_h_rot_ != nullptr) rt_->free_device(d_moe_h_rot_);
            if (d_moe_y_ != nullptr) rt_->free_device(d_moe_y_);
        }
        rt_ = nullptr;
        max_rows_ = 0;
        max_dense_k_ = 0;
        max_moe_pairs_ = 0;
        latent_dim_ = 0;
        moe_inter_dim_ = 0;
        d_dense_a_f16_ = nullptr;
        d_dense_a_i8_ = nullptr;
        d_dense_sx_ = nullptr;
        d_dense_xhat_ = nullptr;
        d_moe_ids_ = nullptr;
        d_moe_grp_ = nullptr;
        d_moe_a_gate_ = nullptr;
        d_moe_a_up_ = nullptr;
        d_moe_gu_out_ = nullptr;
        d_moe_h_rot_ = nullptr;
        d_moe_y_ = nullptr;
    }

    bool ready() const noexcept {
        return rt_ != nullptr && d_dense_a_f16_ != nullptr && d_moe_ids_ != nullptr &&
               d_moe_grp_ != nullptr && d_moe_a_gate_ != nullptr && d_moe_gu_out_ != nullptr &&
               d_moe_h_rot_ != nullptr && d_moe_y_ != nullptr;
    }

    int max_rows() const noexcept { return max_rows_; }
    int max_dense_k() const noexcept { return max_dense_k_; }
    int max_moe_pairs() const noexcept { return max_moe_pairs_; }
    int latent_dim() const noexcept { return latent_dim_; }
    int moe_inter_dim() const noexcept { return moe_inter_dim_; }

    void* dense_a_f16() const noexcept { return d_dense_a_f16_; }
    void* dense_a_i8() const noexcept { return d_dense_a_i8_; }
    void* dense_sx() const noexcept { return d_dense_sx_; }
    void* dense_xhat() const noexcept { return d_dense_xhat_; }

    void* moe_ids() const noexcept { return d_moe_ids_; }
    void* moe_grp() const noexcept { return d_moe_grp_; }
    void* moe_a_gate() const noexcept { return d_moe_a_gate_; }
    void* moe_a_up() const noexcept { return d_moe_a_up_; }
    void* moe_gu_out() const noexcept { return d_moe_gu_out_; }
    void* moe_h_rot() const noexcept { return d_moe_h_rot_; }
    void* moe_y() const noexcept { return d_moe_y_; }

private:
    L0Runtime* rt_ = nullptr;
    int max_rows_ = 0;
    int max_dense_k_ = 0;
    int max_moe_pairs_ = 0;
    int latent_dim_ = 0;
    int moe_inter_dim_ = 0;

    void* d_dense_a_f16_ = nullptr;
    void* d_dense_a_i8_ = nullptr;
    void* d_dense_sx_ = nullptr;
    void* d_dense_xhat_ = nullptr;

    void* d_moe_ids_ = nullptr;
    void* d_moe_grp_ = nullptr;
    void* d_moe_a_gate_ = nullptr;
    void* d_moe_a_up_ = nullptr;
    void* d_moe_gu_out_ = nullptr;
    void* d_moe_h_rot_ = nullptr;
    void* d_moe_y_ = nullptr;
};

inline Q4Exl3Part hy41_exl3_to_q4_part(const Hy41Exl3DenseLinear& lin) noexcept {
    Q4Exl3Part p{};
    p.w_pack = lin.w_pack; p.suh = lin.suh; p.svh = lin.svh;
    p.N = lin.N; p.K = lin.K; p.bits2 = lin.bits2; p.col_offset = 0;
    return p;
}

inline int hy41_exl3_b12_sk_override(const Exl3DecSk& sk, int N, int K) noexcept {
    static const bool no_b12_exact_sk = env_flag_on("XE_HY41_NO_B12_EXACT_SK");
    if (no_b12_exact_sk || !sk.enabled || sk.target_wgs < 48) return 0;
    const int def_sk = exl3_dec_sk_split(N, K, sk.target_wgs);
    const int n_wg = (N + 127) / 128, n_blk = K / 128;
    if (N >= 3072 && n_blk <= 16) return 1;
    if (def_sk > 1 && (n_blk % (4 * def_sk)) != 0 && (n_blk % 4) == 0) {
        const int exact_sk = n_blk / 4;
        if (exact_sk >= 2 && exact_sk <= 8 && n_wg * exact_sk <= sk.target_wgs &&
            exl3_dec_sk_part_bytes(exact_sk, 16, N) <= exl3_dec_sk_max_part_bytes(sk.target_wgs)) {
            return exact_sk;
        }
    }
    return 0;
}

// Fused SwiGLU (silu(g) * u) + EXL3 b12/b8 down_proj for M <= 16 (eliminates separate hy41_swiglu_bf16 launch).
inline bool hy41_exl3_silu_down_linear(L0Runtime& rt, const Hy41Exl3Kernels& k, const Hy41Exl3Scratch& s,
                                       const Hy41Exl3DenseLinear& down, const void* g_bf16, const void* u_bf16,
                                       void* out_bf16, int M) {
    if (!k.ready() || !s.ready() || !down.valid() || M < 1 || M > 16 || M > s.max_rows() || down.K > s.max_dense_k()) {
        return false;
    }
    const size_t a_f16_bytes = (size_t)s.max_rows() * (size_t)s.max_dense_k() * sizeof(uint16_t);
    const Q4Exl3Part pd = hy41_exl3_to_q4_part(down);
    if (down.bits2 == 12) {
        return exl3_silu_down_b12_launch(rt, k.sk, pd, g_bf16, u_bf16, s.dense_a_f16(), a_f16_bytes, out_bf16,
                                         M, down.apply_h128, hy41_exl3_b12_sk_override(k.sk, down.N, down.K));
    }
    if (down.bits2 == 8) {
        return exl3_silu_down_b8_launch(rt, k.sk, pd, g_bf16, u_bf16, s.dense_a_f16(), a_f16_bytes, out_bf16,
                                        M, down.apply_h128);
    }
    return false;
}

// Launches EXL3 b12 dense projection when `s.dense_a_f16()` and `k.sk.pair_asum` were already populated
// by a fused producer (e.g. hy41_moe_accum_rot_asum_f16) with `n_part` slices.
inline bool hy41_exl3_dense_linear_prerot(L0Runtime& rt, const Hy41Exl3Kernels& k, const Hy41Exl3Scratch& s,
                                          const Hy41Exl3DenseLinear& lin, void* out_bf16, int M, int n_part) {
    if (!k.ready() || !s.ready() || !lin.valid() || lin.bits2 != 12 ||
        M < 1 || M > 16 || M > s.max_rows() || lin.K > s.max_dense_k()) {
        return false;
    }
    return exl3_b12_ha_launch_prerot(rt, k.sk, hy41_exl3_to_q4_part(lin), s.dense_a_f16(), out_bf16, M, n_part,
                                     lin.apply_h128, hy41_exl3_b12_sk_override(k.sk, lin.N, lin.K));
}

// Launches one EXL3 dense linear projection (x_bf16 [M, K] -> out_bf16 [M, N]).
// Automatically routes M <= 16 through 128-GRF hoisted-Asum / Split-K decode (M-invariant ndiff=0) and
// M > 16 through L2-strip DPAS (when loaded & eligible) or 256-GRF prefill.
inline void hy41_exl3_dense_linear(L0Runtime& rt, const Hy41Exl3Kernels& k, const Hy41Exl3Scratch& s,
                                   const Hy41Exl3DenseLinear& lin, const void* x_bf16, void* out_bf16,
                                   int M, bool use_i8_prefill = true) {
    if (!k.ready() || !s.ready() || !lin.valid()) {
        hy41_exl3_fail("hy41_exl3_dense_linear called with uninitialized kernels, scratch, or weights");
    }
    if (M <= 0 || M > s.max_rows() || lin.K > s.max_dense_k()) {
        hy41_exl3_fail("hy41_exl3_dense_linear shape M=" + std::to_string(M) +
                       " K=" + std::to_string(lin.K) + " exceeds scratch capacity");
    }
    const int slot = exl3_bits2_index(lin.bits2);
    if (slot < 0) {
        hy41_exl3_fail("unsupported dense EXL3 bits2=" + std::to_string(lin.bits2));
    }

    if (M <= 16) {
        const size_t a_f16_bytes =
            static_cast<size_t>(s.max_rows()) * static_cast<size_t>(s.max_dense_k()) * sizeof(uint16_t);
        const Q4Exl3Part pa = hy41_exl3_to_q4_part(lin);
        if (lin.bits2 == 10) {
            static const int b10_sk_n3072 = []() {
                const char* e = std::getenv("XE_HY41_B10_SK_N3072");
                return (e && e[0]) ? std::atoi(e) : 0;
            }();
            const int sk_ovr = (b10_sk_n3072 > 0 && lin.N == 3072 && lin.K >= 4096) ? b10_sk_n3072 : 0;
            if (exl3_b10_ha_launch(rt, k.sk, pa, nullptr, x_bf16, s.dense_a_f16(), a_f16_bytes, out_bf16, nullptr,
                                   M, lin.apply_h128, nullptr, nullptr, sk_ovr)) {
                return;
            }
        }
        if (lin.bits2 == 12) {
            const int sk_ovr = hy41_exl3_b12_sk_override(k.sk, lin.N, lin.K);
            if (exl3_b12_ha_launch(rt, k.sk, pa, nullptr, x_bf16, s.dense_a_f16(), a_f16_bytes, out_bf16, nullptr,
                                   M, lin.apply_h128, nullptr, nullptr, sk_ovr)) {
                return;
            }
        }
        if (lin.bits2 == 8 &&
            exl3_pair_b8_launch(rt, k.sk, pa, nullptr, x_bf16, s.dense_a_f16(), a_f16_bytes, out_bf16, nullptr,
                                M, lin.apply_h128)) {
            return;
        }
        rt.launch(k.dense_in_f16, static_cast<uint32_t>(lin.K / 128), static_cast<uint32_t>(M), 1u,
                  16u, 1u, 1u, x_bf16, lin.suh, s.dense_a_f16(), M, lin.K);
        exl3_dense_dec_launch(rt, k.sk, k.dense_dec[static_cast<size_t>(slot)], lin.bits2,
                              s.dense_a_f16(), lin.w_pack, lin.svh, out_bf16,
                              M, lin.N, lin.K, lin.apply_h128, false);
        return;
    }

    if (k.sk.prefill.ready() && k.sk.strip != nullptr && exl3_dp_shape_ok(lin.N, lin.K)) {
        const Exl3PrefillDtype pol = use_i8_prefill ? Exl3PrefillDtype::Int8 : Exl3PrefillDtype::Fp16;
        const Exl3DpPath dp_path = exl3_dp_choose(pol, true, lin.bits2, M, lin.N, lin.K, false);
        if (dp_path != Exl3DpPath::Legacy) {
            Exl3DpScratch dp_s{k.sk.strip, s.dense_a_f16(), s.dense_a_i8(), s.dense_sx(), s.dense_xhat()};
            Exl3DpPart part{};
            part.x = x_bf16;
            part.suh = lin.suh;
            part.w_pack = lin.w_pack;
            part.svh = lin.svh;
            part.out = out_bf16;
            part.M = M;
            part.N = lin.N;
            part.K = lin.K;
            part.bits2 = lin.bits2;
            part.ldc = lin.N;
            part.col_off = 0;
            part.apply_h128 = lin.apply_h128;
            exl3_dp_launch_part(rt, k.sk.prefill, dp_s, dp_path, part);
            return;
        }
    }

    const int i8_slot = exl3_i8_bits2_index(lin.bits2);
    if (use_i8_prefill && i8_slot >= 0) {
        rt.launch(k.dense_in_i8, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                  x_bf16, lin.suh, s.dense_a_i8(), s.dense_sx(), s.dense_xhat(), M, lin.K);
        rt.launch(k.dense_pre_i8[static_cast<size_t>(i8_slot)],
                  static_cast<uint32_t>((lin.N + 127) / 128), static_cast<uint32_t>((M + 127) / 128), 1u,
                  128u, 1u, 1u, s.dense_a_i8(), s.dense_sx(), s.dense_xhat(),
                  lin.w_pack, lin.svh, out_bf16, M, lin.N, lin.K, lin.apply_h128);
        return;
    }

    rt.launch(k.dense_in_f16, static_cast<uint32_t>(lin.K / 128), static_cast<uint32_t>(M), 1u,
              16u, 1u, 1u, x_bf16, lin.suh, s.dense_a_f16(), M, lin.K);
    rt.launch(k.dense_pre_f16[static_cast<size_t>(slot)],
              static_cast<uint32_t>((lin.N + 127) / 128), static_cast<uint32_t>((M + 127) / 128), 1u,
              128u, 1u, 1u, s.dense_a_f16(), lin.w_pack, lin.svh, out_bf16,
              M, lin.N, lin.K, lin.apply_h128);
}

// Paired/tripled EXL3 dense linear projections sharing the same input X[M, K] (M <= 16 hoisted-Asum fusion).
// Returns true if launched as a single fused pass; false if caller should fall back to individual launches.
inline bool hy41_exl3_dense_linear_multi(L0Runtime& rt,
                                         const Hy41Exl3Kernels& k,
                                         const Hy41Exl3Scratch& s,
                                         const Hy41Exl3DenseLinear& a,
                                         const Hy41Exl3DenseLinear& b,
                                         const Hy41Exl3DenseLinear* c,
                                         const void* x_bf16,
                                         void* out_a,
                                         void* out_b,
                                         void* out_c,
                                         int M) {
    if (M < 1 || M > 16 || !k.ready() || !s.ready() || !a.valid() || !b.valid()) return false;
    if (b.bits2 != a.bits2 || b.K != a.K || b.apply_h128 != a.apply_h128) return false;
    if (c != nullptr) {
        if (!c->valid() || c->bits2 != a.bits2 || c->K != a.K || c->apply_h128 != a.apply_h128 || out_c == nullptr) {
            return false;
        }
    }
    const size_t a_f16_bytes =
        static_cast<size_t>(s.max_rows()) * static_cast<size_t>(s.max_dense_k()) * sizeof(uint16_t);
    const Q4Exl3Part pa = hy41_exl3_to_q4_part(a);
    const Q4Exl3Part pb = hy41_exl3_to_q4_part(b);
    Q4Exl3Part pc{};
    if (c != nullptr) pc = hy41_exl3_to_q4_part(*c);
    if (a.bits2 == 12) {
        return exl3_b12_ha_launch(rt, k.sk, pa, &pb, x_bf16, s.dense_a_f16(), a_f16_bytes,
                                  out_a, out_b, M, a.apply_h128, c != nullptr ? &pc : nullptr, out_c);
    }
    if (a.bits2 == 10) {
        return exl3_b10_ha_launch(rt, k.sk, pa, &pb, x_bf16, s.dense_a_f16(), a_f16_bytes,
                                  out_a, out_b, M, a.apply_h128, c != nullptr ? &pc : nullptr, out_c);
    }
    if (a.bits2 == 8) {
        return exl3_pair_b8_launch(rt, k.sk, pa, &pb, x_bf16, s.dense_a_f16(), a_f16_bytes,
                                   out_a, out_b, M, a.apply_h128, false, c != nullptr ? &pc : nullptr, out_c);
    }
    return false;
}

// Launches EXL3 lm_head (x_bf16 [M, K] -> logits_f32 [M, N]) for M = 1..16 (M-invariant).
inline void hy41_exl3_lm_head(L0Runtime& rt,
                              const Hy41Exl3Kernels& k,
                              const Hy41Exl3Scratch& s,
                              const Hy41Exl3DenseLinear& head,
                              const void* x_bf16,
                              void* logits_f32,
                              int M) {
    if (!k.ready() || !s.ready() || !head.valid()) {
        hy41_exl3_fail("hy41_exl3_lm_head called with uninitialized kernels, scratch, or weights");
    }
    const int lm_slot = exl3_lmhead_bits2_index(head.bits2);
    if (lm_slot < 0) {
        hy41_exl3_fail("unsupported lm_head EXL3 bits2=" + std::to_string(head.bits2));
    }
    if (M <= 0 || M > 16 || M > s.max_rows() || head.K > s.max_dense_k()) {
        hy41_exl3_fail("hy41_exl3_lm_head supports M in 1..16 within scratch bounds (got M=" +
                       std::to_string(M) + ")");
    }
    const size_t a_f16_bytes =
        static_cast<size_t>(s.max_rows()) * static_cast<size_t>(s.max_dense_k()) * sizeof(uint16_t);
    if (head.bits2 == 12 && k.sk.pair_b8_enabled && k.sk.pair_rot_asum != nullptr &&
        k.sk.lmhead_b12_ha != nullptr && k.sk.pair_asum != nullptr &&
        static_cast<size_t>(M) * static_cast<size_t>(head.K) * sizeof(uint16_t) <= a_f16_bytes) {
        rt.launch(k.sk.pair_rot_asum, static_cast<uint32_t>(M), 1u, 1u, 512u, 1u, 1u,
                  x_bf16, head.suh, head.suh, s.dense_a_f16(), k.sk.pair_asum, M, head.K);
        rt.launch(k.sk.lmhead_b12_ha, static_cast<uint32_t>((head.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                  s.dense_a_f16(), k.sk.pair_asum, head.w_pack, head.svh, logits_f32, M, head.N, head.K,
                  head.apply_h128);
        return;
    }
    rt.launch(k.dense_in_f16, static_cast<uint32_t>(head.K / 128), static_cast<uint32_t>(M), 1u,
              16u, 1u, 1u, x_bf16, head.suh, s.dense_a_f16(), M, head.K);
    exl3_dense_dec_launch(rt, k.sk, k.lmhead_dec[static_cast<size_t>(lm_slot)], head.bits2,
                          s.dense_a_f16(), head.w_pack, head.svh, logits_f32,
                          M, head.N, head.K, head.apply_h128, true);
}

// Zero-host-sync GPU routed EXL3 MoE decode / DFly verify for M in 1..8, top_k <= 16 (P = M * top_k <= 128).
// Accumulates weighted expert outputs into `d_lat_acc` [M, L] F32 (`Lat[tok] += W[pair] * Y[pair]`).
// Caller must zero `d_lat_acc` before calling when starting a fresh layer accumulation.
inline void hy41_exl3_moe_decode_small(L0Runtime& rt,
                                       const Hy41Exl3Kernels& k,
                                       const Hy41Exl3Scratch& s,
                                       const Hy41Exl3MoeWeights& moe,
                                       const void* d_topk_ids,
                                       const void* d_topk_w,
                                       const void* d_x_latent,
                                       void* d_lat_acc,
                                       int M,
                                       int top_k,
                                       int num_experts,
                                       float swiglu_limit) {
    if (!k.ready() || !s.ready() || !moe.valid()) {
        hy41_exl3_fail("hy41_exl3_moe_decode_small called with uninitialized kernels, scratch, or weights");
    }
    const int P = M * top_k;
    if (M <= 0 || M > kHy41Exl3MaxSmallM || top_k <= 0 || top_k > kHy41Exl3MaxTopK ||
        P > kHy41Exl3MaxSmallPairs || P > s.max_moe_pairs()) {
        hy41_exl3_fail("hy41_exl3_moe_decode_small out of range (M=" + std::to_string(M) +
                       ", top_k=" + std::to_string(top_k) + ")");
    }
    const int L = moe.latent_dim;
    const int I = moe.moe_inter_dim;
    if (L > s.latent_dim() || I > s.moe_inter_dim()) {
        hy41_exl3_fail("hy41_exl3_moe_decode_small dims exceed scratch capacity");
    }
    const int g_slot = exl3_moe_bits2_index(moe.gate_bits2);
    const int d_slot = exl3_moe_bits2_index(moe.down_bits2);
    if (g_slot < 0 || d_slot < 0) {
        hy41_exl3_fail("unsupported MoE EXL3 bitrate");
    }
    ze_kernel_handle_t k_gate = k.moe_dec[static_cast<size_t>(g_slot)];
    ze_kernel_handle_t k_down = k.moe_dec[static_cast<size_t>(d_slot)];
    if (!moe.fused_gate_up && s.moe_a_up() == nullptr) {
        hy41_exl3_fail("unfused gate/up requires Hy41Exl3Scratch::alloc_unfused_up=true");
    }

    const uint64_t g_suh_stride = moe.gate_suh_stride ? moe.gate_suh_stride : static_cast<uint64_t>(L);
    const uint64_t u_suh_stride = moe.up_suh_stride ? moe.up_suh_stride : static_cast<uint64_t>(L);
    const uint64_t d_suh_stride = moe.down_suh_stride ? moe.down_suh_stride : static_cast<uint64_t>(I);
    const void* null_ptr = nullptr;

    // 1. GPU-side expert-slot + group descriptor planner (no host sync)
    rt.launch(k.plan_small, 1u, 1u, 1u, 128u, 1u, 1u,
              d_topk_ids, moe.slot_map_dev, s.moe_ids(), s.moe_grp(), M, top_k, num_experts);

    // 2. Gather x_latent + Suh + FWHT-128 -> F16
    rt.launch(k.expert_rot, static_cast<uint32_t>(L / 128), static_cast<uint32_t>(P), 1u, 16u, 1u, 1u,
              d_x_latent, null_ptr, moe.gate_suh, s.moe_ids(), s.moe_a_gate(), P, L, top_k, g_suh_stride);
    if (!moe.fused_gate_up) {
        rt.launch(k.expert_rot, static_cast<uint32_t>(L / 128), static_cast<uint32_t>(P), 1u, 16u, 1u, 1u,
                  d_x_latent, null_ptr, moe.up_suh, s.moe_ids(), s.moe_a_up(), P, L, top_k, u_suh_stride);
    }

    // 3. Grouped EXL3 gate_up (or paired gy=2 gate+up) -> BF16
    void* up_out = nullptr;
    if (moe.fused_gate_up) {
        rt.launch(k_gate, static_cast<uint32_t>((2 * I) / 128), 1u, static_cast<uint32_t>(P), 512u, 1u, 1u,
                  s.moe_a_gate(), moe.gate_w, moe.gate_svh, s.moe_gu_out(),
                  s.moe_a_gate(), moe.gate_w, moe.gate_svh, s.moe_gu_out(),
                  s.moe_ids(), s.moe_grp(), P, 2 * I, L, moe.local_E, top_k, P, 0, 1);
    } else {
        up_out = static_cast<uint8_t*>(s.moe_gu_out()) +
                 static_cast<size_t>(P) * static_cast<size_t>(I) * sizeof(uint16_t);
        if (moe.gate_bits2 == moe.up_bits2) {
            rt.launch(k_gate, static_cast<uint32_t>(I / 128), 2u, static_cast<uint32_t>(P), 512u, 1u, 1u,
                      s.moe_a_gate(), moe.gate_w, moe.gate_svh, s.moe_gu_out(),
                      s.moe_a_up(), moe.up_w, moe.up_svh, up_out,
                      s.moe_ids(), s.moe_grp(), P, I, L, moe.local_E, top_k, P, 0, 1);
        } else {
            const int u_slot = exl3_moe_bits2_index(moe.up_bits2);
            if (u_slot < 0) hy41_exl3_fail("unsupported MoE up_proj EXL3 bitrate");
            ze_kernel_handle_t k_up = k.moe_dec[static_cast<size_t>(u_slot)];
            rt.launch(k_gate, static_cast<uint32_t>(I / 128), 1u, static_cast<uint32_t>(P), 512u, 1u, 1u,
                      s.moe_a_gate(), moe.gate_w, moe.gate_svh, s.moe_gu_out(),
                      s.moe_a_gate(), moe.gate_w, moe.gate_svh, s.moe_gu_out(),
                      s.moe_ids(), s.moe_grp(), P, I, L, moe.local_E, top_k, P, 0, 1);
            rt.launch(k_up, static_cast<uint32_t>(I / 128), 1u, static_cast<uint32_t>(P), 512u, 1u, 1u,
                      s.moe_a_up(), moe.up_w, moe.up_svh, up_out,
                      s.moe_a_up(), moe.up_w, moe.up_svh, up_out,
                      s.moe_ids(), s.moe_grp(), P, I, L, moe.local_E, top_k, P, 0, 1);
        }
    }

    // 4. Clamped SwiGLU + down_suh + FWHT-128 -> F16
    rt.launch(k.clamped_swiglu_rot, static_cast<uint32_t>(I / 128), static_cast<uint32_t>(P), 1u, 16u, 1u, 1u,
              s.moe_gu_out(), up_out, moe.down_suh, s.moe_ids(), s.moe_h_rot(), P, I, swiglu_limit, d_suh_stride);

    // 5. Grouped EXL3 down_proj -> BF16
    rt.launch(k_down, static_cast<uint32_t>(L / 128), 1u, static_cast<uint32_t>(P), 512u, 1u, 1u,
              s.moe_h_rot(), moe.down_w, moe.down_svh, s.moe_y(),
              s.moe_h_rot(), moe.down_w, moe.down_svh, s.moe_y(),
              s.moe_ids(), s.moe_grp(), P, L, I, moe.local_E, top_k, P, 0, 1);

    // 6. Deterministic zero-atomic weighted FP32 accumulation into d_lat_acc [M, L] (M-invariant for ndiff=0)
    rt.launch(k.accum_lat_f32, static_cast<uint32_t>((L + 15) / 16), static_cast<uint32_t>(M), 1u, 16u, 1u, 1u,
              s.moe_y(), s.moe_ids(), null_ptr, null_ptr, d_topk_w, d_lat_acc, P, L, top_k);
}

// Grouped EXL3 MoE prefill using pre-planned sorted pairs and 128-pair tiles (from GPU prefill planner).
// Accumulates weighted expert outputs into `d_lat_acc` [M, L] F32; caller must zero `d_lat_acc` first.
inline void hy41_exl3_moe_prefill_grouped(L0Runtime& rt, const Hy41Exl3Kernels& k, const Hy41Exl3Scratch& s,
                                          const Hy41Exl3MoeWeights& moe, const void* d_pair_slots,
                                          const void* d_pair_tok, const void* d_pair_mk, const void* d_tiles,
                                          const void* d_ntiles, const void* d_topk_w, const void* d_x_latent,
                                          void* d_lat_acc, int P, int max_tiles, float swiglu_limit) {
    if (!k.ready() || !s.ready() || !moe.valid()) {
        hy41_exl3_fail("hy41_exl3_moe_prefill_grouped called with uninitialized kernels, scratch, or weights");
    }
    if (P <= 0 || P > s.max_moe_pairs() || max_tiles <= 0) {
        hy41_exl3_fail("hy41_exl3_moe_prefill_grouped invalid P=" + std::to_string(P));
    }
    const int L = moe.latent_dim;
    const int I = moe.moe_inter_dim;
    if (L > s.latent_dim() || I > s.moe_inter_dim()) {
        hy41_exl3_fail("hy41_exl3_moe_prefill_grouped dims exceed scratch capacity");
    }
    const int g_slot = exl3_moe_bits2_index(moe.gate_bits2);
    const int d_slot = exl3_moe_bits2_index(moe.down_bits2);
    if (g_slot < 0 || d_slot < 0) {
        hy41_exl3_fail("unsupported MoE EXL3 bitrate");
    }
    if (!moe.fused_gate_up && s.moe_a_up() == nullptr) {
        hy41_exl3_fail("unfused gate/up requires Hy41Exl3Scratch::alloc_unfused_up=true");
    }

    ze_kernel_handle_t k_gate = k.moe_pre_f16[static_cast<size_t>(g_slot)];
    ze_kernel_handle_t k_down = k.moe_pre_f16[static_cast<size_t>(d_slot)];
    const uint64_t g_suh_stride = moe.gate_suh_stride ? moe.gate_suh_stride : static_cast<uint64_t>(L);
    const uint64_t u_suh_stride = moe.up_suh_stride ? moe.up_suh_stride : static_cast<uint64_t>(L);
    const uint64_t d_suh_stride = moe.down_suh_stride ? moe.down_suh_stride : static_cast<uint64_t>(I);
    const void* null_ptr = nullptr;

    // 1. Gather + Suh + FWHT-128 in sorted pair order
    rt.launch(k.expert_rot, static_cast<uint32_t>(L / 128), static_cast<uint32_t>(P), 1u, 16u, 1u, 1u,
              d_x_latent, d_pair_tok, moe.gate_suh, d_pair_slots, s.moe_a_gate(), P, L, 1, g_suh_stride);
    if (!moe.fused_gate_up) {
        rt.launch(k.expert_rot, static_cast<uint32_t>(L / 128), static_cast<uint32_t>(P), 1u, 16u, 1u, 1u,
                  d_x_latent, d_pair_tok, moe.up_suh, d_pair_slots, s.moe_a_up(), P, L, 1, u_suh_stride);
    }

    // 2. Grouped EXL3 gate_up prefill (output kept in sorted pair order with Perm == nullptr)
    void* up_out = nullptr;
    if (moe.fused_gate_up) {
        rt.launch(k_gate, static_cast<uint32_t>(max_tiles) * static_cast<uint32_t>((2 * I) / 128), 1u, 1u,
                  128u, 1u, 1u, s.moe_a_gate(), moe.gate_w, moe.gate_svh, null_ptr,
                  d_tiles, d_ntiles, s.moe_gu_out(), P, 2 * I, L, moe.local_E, 1);
    } else {
        const int u_slot = exl3_moe_bits2_index(moe.up_bits2);
        if (u_slot < 0) hy41_exl3_fail("unsupported MoE up_proj EXL3 bitrate");
        ze_kernel_handle_t k_up = k.moe_pre_f16[static_cast<size_t>(u_slot)];
        up_out = static_cast<uint8_t*>(s.moe_gu_out()) +
                 static_cast<size_t>(P) * static_cast<size_t>(I) * sizeof(uint16_t);
        rt.launch(k_gate, static_cast<uint32_t>(max_tiles) * static_cast<uint32_t>(I / 128), 1u, 1u,
                  128u, 1u, 1u, s.moe_a_gate(), moe.gate_w, moe.gate_svh, null_ptr,
                  d_tiles, d_ntiles, s.moe_gu_out(), P, I, L, moe.local_E, 1);
        rt.launch(k_up, static_cast<uint32_t>(max_tiles) * static_cast<uint32_t>(I / 128), 1u, 1u,
                  128u, 1u, 1u, s.moe_a_up(), moe.up_w, moe.up_svh, null_ptr,
                  d_tiles, d_ntiles, up_out, P, I, L, moe.local_E, 1);
    }

    // 3. Clamped SwiGLU + down_suh + FWHT-128 -> F16
    rt.launch(k.clamped_swiglu_rot, static_cast<uint32_t>(I / 128), static_cast<uint32_t>(P), 1u, 16u, 1u, 1u,
              s.moe_gu_out(), up_out, moe.down_suh, d_pair_slots, s.moe_h_rot(), P, I, swiglu_limit, d_suh_stride);

    // 4. Grouped EXL3 down_proj prefill -> sorted s.moe_y [P, L] BF16
    rt.launch(k_down, static_cast<uint32_t>(max_tiles) * static_cast<uint32_t>(L / 128), 1u, 1u,
              128u, 1u, 1u, s.moe_h_rot(), moe.down_w, moe.down_svh, null_ptr,
              d_tiles, d_ntiles, s.moe_y(), P, L, I, moe.local_E, 1);

    // 5. Weighted FP32 accumulation into d_lat_acc [M, L]
    rt.launch(k.accum_lat_f32, static_cast<uint32_t>((L + 15) / 16), static_cast<uint32_t>(P), 1u, 16u, 1u, 1u,
              s.moe_y(), d_pair_slots, d_pair_tok, d_pair_mk, d_topk_w, d_lat_acc, P, L, 1);
}

}  // namespace xe2
