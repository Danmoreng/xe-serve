// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "l0_runtime.hpp"
#include "minicpmo55_canvas.hpp"
#include "minicpmo55_config.hpp"
#include "minicpmo55_manifest.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <vector>

namespace xe2 {

struct MiniCPMO55EncodedAudio {
    int num_tokens = 0;                 // pooled audio tokens (valid_cnn_frames / audio_pool_step, floor AvgPool1d)
    int whisper_frames = 0;             // post-trim valid Conv2 frames fed into Whisper KV for this chunk
    bool whisper_cache_reset = false;   // true if 1500-pos reset occurred before this chunk
    std::vector<uint16_t> embeds_bf16;  // [num_tokens, llm_hidden_size] BF16
};

// Native GPU Whisper-medium 24L streaming audio encoder (apm.* + audio_projection_layer.* + AvgPool1d(5)).
class MiniCPMO55AudioEncoder {
public:
    MiniCPMO55AudioEncoder(L0Runtime& l0,
                           const MiniCPMO55Config& cfg,
                           const SafetensorsStore& st,
                           const MiniCPMO55Manifest& manifest,
                           ze_module_handle_t mod_vis,
                           ze_module_handle_t mod_mcpo,
                           ze_module_handle_t mod_ops);
    ~MiniCPMO55AudioEncoder();

    MiniCPMO55AudioEncoder(const MiniCPMO55AudioEncoder&) = delete;
    MiniCPMO55AudioEncoder& operator=(const MiniCPMO55AudioEncoder&) = delete;

    void reset_stream();

    // Feed 16 kHz mono PCM through MiniCPMO55RollingMel -> conv1/conv2 -> post-Conv2 trim -> 24L Whisper -> projection -> AvgPool1d(5).
    MiniCPMO55EncodedAudio encode_pcm_chunk(const float* pcm_16k, size_t count);

    // Directly encode a precomputed [80, mel_frames] log-mel tensor with optional post-Conv2 trim and reset.
    MiniCPMO55EncodedAudio encode_mel_frames(const float* mel_80xT,
                                             int mel_frames,
                                             bool reset_before = false,
                                             int left_trim_cnn = 0,
                                             int right_trim_cnn = 0);

    const MiniCPMO55RollingMel& rolling_mel() const noexcept { return mel_; }
    int cached_whisper_positions() const noexcept { return cached_pos_; }
    size_t vram_bytes() const noexcept { return vram_bytes_; }

private:
    struct WhisperLayer {
        void* ln1_w = nullptr;
        void* ln1_b = nullptr;
        void* qkv_w = nullptr; // [3*1024, 1024] BF16
        void* qkv_b = nullptr; // [3*1024] BF16 (k_proj bias zeroed)
        void* out_w = nullptr; // [1024, 1024]
        void* out_b = nullptr; // [1024]
        void* ln2_w = nullptr;
        void* ln2_b = nullptr;
        void* fc1_w = nullptr; // [4096, 1024]
        void* fc1_b = nullptr; // [4096]
        void* fc2_w = nullptr; // [1024, 4096]
        void* fc2_b = nullptr; // [1024]
        void* k_cache = nullptr; // [1500, 16, 64] BF16
        void* v_cache = nullptr; // [1500, 16, 64] BF16
    };

    void* alloc_dev(size_t bytes);
    void* upload_bf16(const SafetensorsStore& st, const std::string& name);
    void launch_gemm(void* A, void* W, void* bias, void* Y, int M, int N, int K, int epilogue);

    L0Runtime& l0_;
    MiniCPMO55Config cfg_;
    MiniCPMO55RollingMel mel_;
    int cached_pos_ = 0;
    size_t vram_bytes_ = 0;
    std::vector<std::pair<void*, size_t>> dev_allocs_;

    // Kernels
    ze_kernel_handle_t k_gemm_      = nullptr;
    ze_kernel_handle_t k_gemm_2d_   = nullptr;
    ze_kernel_handle_t k_layernorm_ = nullptr;
    ze_kernel_handle_t k_kv_store_  = nullptr;
    ze_kernel_handle_t k_sdpa_d64_  = nullptr;
    ze_kernel_handle_t k_res_add_   = nullptr;

    // Conv1/Conv2 weights kept on host in FP32 (tiny: < 4 MiB total, runs once per 1s chunk in <0.5ms)
    std::vector<float> conv1_w_, conv1_b_; // [1024, 80, 3], [1024]
    std::vector<float> conv2_w_, conv2_b_; // [1024, 1024, 3], [1024]
    std::vector<uint16_t> embed_pos_bf16_; // [1500, 1024]

    // GPU weights
    std::vector<WhisperLayer> layers_;
    void* d_final_ln_w_ = nullptr;
    void* d_final_ln_b_ = nullptr;
    void* d_proj1_w_ = nullptr; // [2048, 1024]
    void* d_proj1_b_ = nullptr; // [2048]
    void* d_proj2_w_ = nullptr; // [2048, 2048]
    void* d_proj2_b_ = nullptr; // [2048]

    // Fixed scratch for up to max_source_positions (1500 frames)
    void* d_hidden_   = nullptr; // [1500, 1024]
    void* d_norm_     = nullptr; // [1500, 1024]
    void* d_qkv_      = nullptr; // [1500, 3072]
    void* d_q_        = nullptr; // [1500, 16, 64]
    void* d_attn_out_ = nullptr; // [1500, 1024]
    void* d_ffn_      = nullptr; // [1500, 4096]
    void* d_proj_mid_ = nullptr; // [1500, 2048]
    void* d_proj_out_ = nullptr; // [1500, 2048]
};

} // namespace xe2
