// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "l0_runtime.hpp"
#include "minicpmo55_canvas.hpp"
#include "minicpmo55_config.hpp"
#include "minicpmo55_manifest.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <atomic>
#include <string>
#include <vector>

namespace xe2 {

struct MiniCPMO55EncodedImage {
    int grid_h = 0;
    int grid_w = 0;
    int num_tokens = 0;
    std::vector<uint16_t> embeds_bf16; // [num_tokens, llm_hidden_size] BF16
};

// Native GPU MiniCPM-V 4.7 Vision Encoder (27L SigLIP2 + layer-6 2x2 window-attention
// vit_merger + 2x2 resampler.mlp.0 -> 16x spatial downsample into 2048-D LLM hidden space).
class MiniCPMO55VisionEncoder {
public:
    MiniCPMO55VisionEncoder(L0Runtime& l0,
                            const MiniCPMO55Config& cfg,
                            const SafetensorsStore& st,
                            const MiniCPMO55Manifest& manifest,
                            ze_module_handle_t mod_vis,
                            ze_module_handle_t mod_mcpo,
                            ze_module_handle_t mod_ops);
    ~MiniCPMO55VisionEncoder();

    MiniCPMO55VisionEncoder(const MiniCPMO55VisionEncoder&) = delete;
    MiniCPMO55VisionEncoder& operator=(const MiniCPMO55VisionEncoder&) = delete;

    // Encode an RGB888 image (width x height x 3) into [grid_h * grid_w, 2048] BF16 embeddings.
    MiniCPMO55EncodedImage encode_rgb(const uint8_t* rgb, int width, int height,
                                      int max_pixels = 448 * 448);

    // Decode compressed image bytes (PNG/JPEG/BMP/etc.) and encode.
    MiniCPMO55EncodedImage encode_image_bytes(const uint8_t* bytes, size_t len,
                                              int max_pixels = 448 * 448);

    size_t vram_bytes() const noexcept { return vram_bytes_.load(std::memory_order_relaxed); }

private:
    struct SigLipLayer {
        void* ln1_w = nullptr;
        void* ln1_b = nullptr;
        void* qkv_w = nullptr; // [3*1152, 1152] BF16
        void* qkv_b = nullptr; // [3*1152] BF16
        void* out_w = nullptr; // [1152, 1152] BF16
        void* out_b = nullptr; // [1152] BF16
        void* ln2_w = nullptr;
        void* ln2_b = nullptr;
        void* fc1_w = nullptr; // [4304, 1152] BF16
        void* fc1_b = nullptr; // [4304] BF16
        void* fc2_w = nullptr; // [1152, 4304] BF16
        void* fc2_b = nullptr; // [1152] BF16
    };

    struct VitMergerWeights {
        void* ln1_w = nullptr;
        void* ln1_b = nullptr;
        void* qkv_w = nullptr;
        void* qkv_b = nullptr;
        void* out_w = nullptr;
        void* out_b = nullptr;
        void* pre_norm_w = nullptr; // [4608]
        void* pre_norm_b = nullptr; // [4608]
        void* linear1_w = nullptr;  // [17216, 4608]
        void* linear1_b = nullptr;  // [17216]
        void* linear2_w = nullptr;  // [1152, 17216]
        void* linear2_b = nullptr;  // [1152]
    };

    struct ResamplerWeights {
        void* pre_norm_w = nullptr; // [4608]
        void* pre_norm_b = nullptr; // [4608]
        void* linear1_w = nullptr;  // [4608, 4608]
        void* linear1_b = nullptr;  // [4608]
        void* linear2_w = nullptr;  // [2048, 4608]
        void* linear2_b = nullptr;  // [2048]
    };

    void* alloc_dev(size_t bytes);
    void* upload_bf16_canonical(const SafetensorsStore& st, const MiniCPMO55Manifest& manifest,
                                const std::string& canonical_name);
    void* upload_qkv_stacked(const SafetensorsStore& st, const MiniCPMO55Manifest& manifest,
                             const std::string& q_name, const std::string& k_name, const std::string& v_name);
    void ensure_scratch(int max_n0);
    void launch_gemm(void* A, void* W, void* bias, void* Y, int M, int N, int K, int epilogue);
    void run_siglip_layer(const SigLipLayer& lw, int N, int padded_n);

    L0Runtime& l0_;
    MiniCPMO55Config cfg_;
    // The health listener reads this while the live encoder grows scratch.
    std::atomic<size_t> vram_bytes_{0};
    std::vector<std::pair<void*, size_t>> dev_allocs_;

    // Kernels
    ze_kernel_handle_t k_gemm_        = nullptr; // vis_gemm_bf16_bias
    ze_kernel_handle_t k_gemm_2d_     = nullptr; // vis_gemm_bf16_bias_2d
    ze_kernel_handle_t k_sdpa_        = nullptr; // vis_sdpa_xmx_bf16
    ze_kernel_handle_t k_layernorm_   = nullptr; // mcpo_layernorm_bf16
    ze_kernel_handle_t k_concat_2x2_  = nullptr; // mcpo_vit_concat_2x2_bf16
    ze_kernel_handle_t k_qkv_pack_    = nullptr; // mcpo_qkv_pack_d72_pad96_bf16
    ze_kernel_handle_t k_win2x2_attn_ = nullptr; // mcpo_vit_window2x2_attn_bf16
    ze_kernel_handle_t k_res_add_     = nullptr; // residual_add_bf16

    // Weights
    static constexpr int kPatchInRaw = 3 * 14 * 14; // 588
    static constexpr int kPatchInPad = 592;         // 16-aligned for XMX GEMM
    void* d_patch_w_ = nullptr; // [1152, 592] BF16
    void* d_patch_b_ = nullptr; // [1152] BF16
    void* d_post_ln_w_ = nullptr;
    void* d_post_ln_b_ = nullptr;
    std::vector<float> pos_table_f32_; // [4900, 1152] host FP32 (70x70 base grid)
    int pos_side_ = 70;
    std::vector<SigLipLayer> layers_;
    VitMergerWeights merger_;
    ResamplerWeights resampler_;

    // Reusable GPU scratch + host staging
    int scratch_cap_n0_ = 0;
    void* d_patches_      = nullptr; // [N0, 592]
    void* d_pos_          = nullptr; // [N0, 1152]
    void* d_hidden_       = nullptr; // [N0, 1152]
    void* d_norm_         = nullptr; // [N0, 1152]
    void* d_qkv_          = nullptr; // [N0, 3456]
    void* d_q_            = nullptr; // [16, padded_n0, 96]
    void* d_k_            = nullptr; // [16, padded_n0, 96]
    void* d_v_            = nullptr; // [16, padded_n0, 96]
    void* d_attn_out_     = nullptr; // [N0, 1152]
    void* d_mlp_          = nullptr; // [N0, 4304]
    void* d_merged4_      = nullptr; // [N1, 4608]
    void* d_merged4_norm_ = nullptr; // [N1, 4608]
    void* d_vm_mid_       = nullptr; // [N1, 17216]
    void* d_res_mid_      = nullptr; // [N_tok, 4608]
    void* d_out_embeds_   = nullptr; // [N_tok, 2048]
    std::vector<std::pair<void*, size_t>> scratch_allocs_;
};

} // namespace xe2
