// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "l0_runtime.hpp"
#include "minicpmo55_config.hpp"
#include "minicpmo55_duplex.hpp"
#include "minicpmo55_manifest.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <vector>

namespace xe2 {

struct MiniCPMO55TalkerChunkResult {
    std::vector<int> audio_codes; // up to 25 codes (0..6560); stops early if EOS (6561) drawn
    bool reached_eos = false;
    int draws_performed = 0;
};

// Native GPU 20L Llama Talker (tts.*) for MiniCPM-o-5.5.
// Uses materialized weight-norm head_code[6562, 768], projector_semantic + L2-norm conditioning,
// and exact 25-code / 26-draw chunk sampling via sample_talker_step (temp=0.8, 1.05**count).
class MiniCPMO55Talker {
public:
    MiniCPMO55Talker(L0Runtime& l0,
                     const MiniCPMO55Config& cfg,
                     const SafetensorsStore& st,
                     const MiniCPMO55Manifest& manifest,
                     ze_module_handle_t mod_vis,
                     ze_module_handle_t mod_q4,
                     ze_module_handle_t mod_q4_128,
                     ze_module_handle_t mod_mcpo,
                     ze_module_handle_t mod_ops,
                     int max_seq = 4096);
    ~MiniCPMO55Talker();

    MiniCPMO55Talker(const MiniCPMO55Talker&) = delete;
    MiniCPMO55Talker& operator=(const MiniCPMO55Talker&) = delete;

    void reset_session();

    // Condition the Talker on eligible speech text tokens (< 248144) and their
    // corresponding post-final-norm LLM hidden states [N, 2048] BF16, then optionally append
    // plain emb_text rows for text_eos (248101) and audio_bos (248100), matching OpenBMB
    // build_tts_condition(). Works even when text_ids is empty (e.g. audio_bos-only turn).
    // Fails closed if any token_id >= cfg.tts.num_text_tokens (248144).
    void feed_text_condition(const std::vector<int>& text_ids,
                             const uint16_t* llm_hidden_bf16,
                             bool is_spk_prompt = false,
                             bool append_text_eos = false,
                             bool append_audio_bos = true);

    // Feed plain emb_text rows without hidden-state projection (e.g. text_eos / audio_bos).
    void feed_plain_text_tokens(const std::vector<int>& token_ids);

    // Run up to (max_codes + 1) autoregressive Talker draws (26 draws -> max 25 emitted codes)
    // using MiniCPM-o-5.5 full-vocab temperature=0.8 + per-chunk 16-code 1.05**count repeat penalty.
    // Matches OpenBMB generate_chunk: the final (26th) draw is discarded and never fed into KV,
    // so KV advances by exactly L + emitted_codes. Pass min_new_tokens = max_codes + 1 on
    // continuing non-final chunks to mask acoustic EOS across all 26 draws.
    MiniCPMO55TalkerChunkResult generate_chunk(uint64_t& rng_state,
                                               float temperature = 0.8f,
                                               int max_codes = 25,
                                               int min_new_tokens = 0,
                                               bool force_no_stop = false);

    int cursor() const noexcept { return cursor_; }
    int capacity() const noexcept { return max_seq_; }
    size_t vram_bytes() const noexcept { return vram_bytes_; }

private:
    struct TalkerLayer {
        void* ln1_w = nullptr;     // [768] BF16 (plain RMSNorm)
        void* qkv_w = nullptr;     // [3*768, 768] BF16
        void* o_w = nullptr;       // [768, 768] BF16
        void* ln2_w = nullptr;     // [768] BF16
        void* gu_w = nullptr;      // [2*3072, 768] BF16 (gate_proj + up_proj)
        void* down_w = nullptr;    // [768, 3072] BF16
        void* k_cache = nullptr;   // [max_seq, 12, 64] BF16
        void* v_cache = nullptr;   // [max_seq, 12, 64] BF16
    };

    void* alloc_dev(size_t bytes);
    void* upload_bf16(const SafetensorsStore& st, const std::string& name);
    void launch_bf16_linear(void* x, void* w, void* out, int M, int N, int K);
    void launch_bias_linear(void* x, void* w, void* b, void* out, int M, int N, int K, int epilogue);
    void run_backbone_rows(const uint16_t* row_embeds_bf16, int M, std::vector<float>* out_last_logits);

    L0Runtime& l0_;
    MiniCPMO55Config cfg_;
    const SafetensorsStore& st_;
    int max_seq_ = 4096;
    int cursor_ = 0;
    bool have_last_logits_ = false;
    std::vector<float> last_logits_; // [6562] FP32
    size_t vram_bytes_ = 0;
    std::vector<std::pair<void*, size_t>> dev_allocs_;

    // Kernels
    ze_kernel_handle_t k_vis_gemm_     = nullptr;
    ze_kernel_handle_t k_bf16_gemv_s8_ = nullptr; // qwen4_bf16_gemv_s8_m1
    ze_kernel_handle_t k_bf16_gemv_m_  = nullptr; // qwen4_bf16_gemv_m
    ze_kernel_handle_t k_bf16_gemm_    = nullptr; // qwen4_bf16_gemm_xmx_fast
    ze_kernel_handle_t k_bf16_lin_     = nullptr; // qwen4_bf16_linear
    ze_kernel_handle_t k_rmsnorm_      = nullptr; // mcpo_rmsnorm_plain_bf16
    ze_kernel_handle_t k_layernorm_    = nullptr; // mcpo_layernorm_bf16
    ze_kernel_handle_t k_rope_store_   = nullptr; // mcpo_talker_rope_store_bf16
    ze_kernel_handle_t k_sdpa_d64_     = nullptr; // mcpo_sdpa_bf16_d64
    ze_kernel_handle_t k_cond_merge_   = nullptr; // mcpo_talker_cond_merge_bf16
    ze_kernel_handle_t k_silu_mul_     = nullptr; // silu_mul_bf16
    ze_kernel_handle_t k_res_add_      = nullptr; // residual_add_bf16
    ze_kernel_handle_t k_lm_head_gemv_ = nullptr; // lm_head_bf16_gemv_softcap

    // Weights
    std::vector<TalkerLayer> layers_;
    void* d_final_norm_w_ = nullptr; // [768]
    void* d_head_code_w_  = nullptr; // [6562, 768] BF16 (materialized from weight-norm original0/original1)
    void* d_inv_freq_     = nullptr; // [32] FP32
    std::vector<uint16_t> emb_code_host_; // [6562, 768] BF16 (10 MiB host copy for O(1) audio token lookup)

    // Semantic & speaker projectors
    void* d_sem_ln_w_ = nullptr;
    void* d_sem_ln_b_ = nullptr;
    void* d_sem_l1_w_ = nullptr; // [768, 2048]
    void* d_sem_l1_b_ = nullptr; // [768]
    void* d_sem_l2_w_ = nullptr; // [768, 768]
    void* d_sem_l2_b_ = nullptr; // [768]

    void* d_spk_ln_w_ = nullptr;
    void* d_spk_ln_b_ = nullptr;
    void* d_spk_l1_w_ = nullptr;
    void* d_spk_l1_b_ = nullptr;
    void* d_spk_l2_w_ = nullptr;
    void* d_spk_l2_b_ = nullptr;

    // Fixed scratch for up to kMaxBatch rows
    static constexpr int kMaxBatch = 256;
    void* d_hidden_    = nullptr; // [kMaxBatch, 768]
    void* d_norm_      = nullptr; // [kMaxBatch, 768]
    void* d_qkv_       = nullptr; // [kMaxBatch, 2304]
    void* d_q_         = nullptr; // [kMaxBatch, 768]
    void* d_attn_out_  = nullptr; // [kMaxBatch, 768]
    void* d_o_out_     = nullptr; // [kMaxBatch, 768]
    void* d_gu_        = nullptr; // [kMaxBatch, 6144]
    void* d_silu_      = nullptr; // [kMaxBatch, 3072]
    void* d_down_      = nullptr; // [kMaxBatch, 768]
    void* d_pos_       = nullptr; // [kMaxBatch] int32
    void* d_cond_llm_  = nullptr; // [kMaxBatch, 2048]
    void* d_cond_txt_  = nullptr; // [kMaxBatch, 768]
    void* d_cond_p1_   = nullptr; // [kMaxBatch, 768]
    void* d_cond_p2_   = nullptr; // [kMaxBatch, 768]
    void* d_logits_    = nullptr; // [6562] FP32
    void* d_wg_val_    = nullptr; // [1024] FP32 (scratch for lm_head_bf16_gemv_softcap)
    void* d_wg_idx_    = nullptr; // [1024] int32
};

} // namespace xe2
