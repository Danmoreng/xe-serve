// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "l0_runtime.hpp"
#include "minicpmo55_audio.hpp"
#include "minicpmo55_canvas.hpp"
#include "minicpmo55_config.hpp"
#include "minicpmo55_duplex.hpp"
#include "minicpmo55_fc.hpp"
#include "minicpmo55_manifest.hpp"
#include "minicpmo55_talker.hpp"
#include "minicpmo55_vision.hpp"
#include "minicpmo55_voice.hpp"
#include "cohere_asr.hpp"
#include "silero_vad.hpp"
#include "safetensors.hpp"
#include "sampler_topk.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

struct MiniCPMO55KvSnapshot {
    int kv_cursor = 0;
    int canvas_cursor = 0;
    std::vector<std::vector<uint16_t>> k_caches;    // 10 full-attention layers: [kv_cursor * Hkv * D]
    std::vector<std::vector<uint16_t>> v_caches;    // 10 full-attention layers: [kv_cursor * Hkv * D]
    std::vector<std::vector<uint16_t>> conv_rings;  // 30 GDN layers: [3 * 8192]
    std::vector<std::vector<float>>    s_states;    // 30 GDN layers: [Hv * Dk * Dv]
};

struct MiniCPMO55MediaRowSpan {
    int start_index = 0;                    // offset inside the current prefill token batch [0, M)
    const uint16_t* embeds_bf16 = nullptr;  // [num_tokens, 2048] BF16
    int num_tokens = 0;
    int grid_h = 0;                         // > 0 for 2D vision span; 0 for 1D audio span
    int grid_w = 0;
};

struct MiniCPMO55LoadOptions {
    std::string model_dir;
    std::string base_metadata_dir; // optional --base-metadata dir for W4 bundles
    std::string kernel_dir;
    int device_idx = 0;
    int max_seq = 8192;
    int prefill_chunk = 512;
    bool load_vision = true;
    bool load_audio = false;
    bool load_talker = false;
    std::string voice_file; // Optional, prepared by xe_prepare_minicpmo55_voice.py
    std::string asr_dir, vad_file; // Optional microphone captions, loaded together
    bool allow_spills = false;
    bool verbose = true;
};

// Native Intel Xe2/XMX engine for openbmb/MiniCPM-o-5_5 (40L Qwen3.5-MoE backbone:
// 30 GDN + 10 Full GQA with 3D M-RoPE + 256E top-8 W4 INT4 g128 or BF16 MoE + shared expert)
// with native GPU MiniCPM-V 4.7 vision, Whisper-medium audio, and 20L Llama Talker.
class MiniCPMO55Engine {
public:
    explicit MiniCPMO55Engine(const MiniCPMO55LoadOptions& opts);
    ~MiniCPMO55Engine();

    MiniCPMO55Engine(const MiniCPMO55Engine&) = delete;
    MiniCPMO55Engine& operator=(const MiniCPMO55Engine&) = delete;

    const MiniCPMO55Config& config() const noexcept { return cfg_; }
    const MiniCPMO55Manifest& manifest() const noexcept { return manifest_; }
    L0Runtime& runtime() noexcept { return l0_; }
    int max_seq() const noexcept { return max_seq_; }
    int kv_pos() const noexcept { return canvas_.kv_cursor(); }
    int canvas_pos() const noexcept { return canvas_.canvas_cursor(); }
    const CanvasStreamPositions& canvas_positions() const noexcept { return canvas_; }
    size_t vram_bytes() const noexcept {
        return vram_bytes_ +
               (vision_ ? vision_->vram_bytes() : 0u) +
               (audio_ ? audio_->vram_bytes() : 0u) +
               (talker_ ? talker_->vram_bytes() : 0u) +
               (voice_ ? voice_->vram_bytes() : 0u) +
               (asr_ ? asr_->vram_bytes() : 0u) +
               (vad_ ? vad_->vram_bytes() : 0u);
    }
    bool has_vision() const noexcept { return vision_ != nullptr; }
    bool has_audio() const noexcept { return audio_ != nullptr; }
    bool has_talker() const noexcept { return talker_ != nullptr; }

    MiniCPMO55VisionEncoder* vision() noexcept { return vision_.get(); }
    MiniCPMO55AudioEncoder* audio() noexcept { return audio_.get(); }
    MiniCPMO55Talker* talker() noexcept { return talker_.get(); }
    MiniCPMO55Voice* voice() noexcept { return voice_.get(); }
    CohereAsrNano* asr() noexcept { return asr_.get(); }
    SileroVad* vad() noexcept { return vad_.get(); }

    void reset_state();
    // Discard the language context and output turn while the microphone
    // encoder continues its independent 30-second rolling timeline.
    void rollover_conversation();

    using PrefillChunkCallback = std::function<bool(int done_tokens, int total_tokens)>;

    // Pure text prefill (1D causal positions [kv, kv, kv]) -> returns argmax next token ID (or -1 if cancelled).
    int prefill_tokens(const std::vector<int>& token_ids,
                       const PrefillChunkCallback& on_chunk_done = {});

    // Multimodal prefill: reserves full unit capacity before mutating state, scatters media spans
    // into embeddings, and computes exact 3D M-RoPE coordinates via CanvasStreamPositions.
    // Returns argmax next token ID, or -1 if cancelled by on_chunk_done.
    int prefill_multimodal(const std::vector<int>& token_ids,
                           const std::vector<MiniCPMO55MediaRowSpan>& media_spans,
                           const std::vector<std::array<int, 3>>* explicit_mrope = nullptr,
                           const PrefillChunkCallback& on_chunk_done = {});

    // Single-token autoregressive decode step -> returns argmax next token ID.
    int step_token(int token_id);

    // Read full FP32 logits row [vocab_size] from the last prefill/step call.
    void read_logits(std::vector<float>& out_logits);
    void read_logits_row(int row, float* dst);

    // GPU top-64 + softmax mass for fast GPU-accelerated sampling.
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);

    // Read post-final-norm hidden state [hidden_size] BF16 from the last prefill/step call
    // (feeds directly into MiniCPMO55Talker::feed_text_condition).
    void read_final_hidden_bf16(std::vector<uint16_t>& out_bf16);

    // Read raw FP32 {listen_logit, speak_logit} from the last logits row for duplex controllers.
    std::pair<float, float> read_last_listen_speak_logits();

    // Binary listen/speak decision over the last logits row (exact FP32 softmax, p_speak > threshold).
    MiniCPMO55LsDecision eval_last_listen_speak_decision(double threshold = 0.3,
                                                         bool open_turn = false,
                                                         bool turn_interrupted = false,
                                                         int remaining_force_listen = 0,
                                                         bool revised_open_turn_priority = false);

    // Exact host byte size of capture_kv_snapshot() at the current kv_cursor (checked before D2H).
    size_t estimated_kv_snapshot_bytes() const noexcept;

    // Lossless snapshot/restore of all 10 full-attention KV caches, 30 GDN states, and CanvasStreamPositions.
    MiniCPMO55KvSnapshot capture_kv_snapshot();
    void restore_kv_snapshot(const MiniCPMO55KvSnapshot& snap);

private:
    struct LayerWeights {
        bool is_full_attn = false;
        void* in_norm = nullptr;   // [2048] BF16 (1+w)
        void* post_norm = nullptr; // [2048] BF16 (1+w)

        // GDN (30 layers)
        void* w_qkvz = nullptr;    // [12288, 2048] BF16 (in_proj_qkv + in_proj_z)
        void* w_ab = nullptr;      // [64, 2048] BF16 (in_proj_a + in_proj_b)
        void* conv1d_w = nullptr;  // [8192, 4] BF16
        void* a_log = nullptr;     // [32] FP32
        void* dt_bias = nullptr;   // [32] FP32
        void* gdn_norm = nullptr;  // [128] BF16 (plain w)
        void* gdn_out = nullptr;   // [2048, 4096] BF16
        void* conv_ring = nullptr; // [16, 8192] BF16
        void* s_state = nullptr;   // [32, 128, 128] FP32

        // Full GQA (10 layers)
        void* w_qkv_gate = nullptr; // [9216, 2048] BF16 (q_proj[8192] + k_proj[512] + v_proj[512])
        void* q_norm = nullptr;     // [256] BF16 (1+w)
        void* k_norm = nullptr;     // [256] BF16 (1+w)
        void* o_proj = nullptr;     // [2048, 4096] BF16
        void* k_cache = nullptr;    // [max_seq, 2, 256] BF16
        void* v_cache = nullptr;    // [max_seq, 2, 256] BF16

        // MoE MLP (all 40 layers)
        void* router_w = nullptr;      // [256, 2048] BF16
        void* shared_gate_w = nullptr; // [1, 2048] BF16
        void* shared_gu_w = nullptr;   // [1024, 2048] BF16
        void* shared_down_w = nullptr; // [2048, 512] BF16

        // Routed experts (either W4 INT4 g128 or BF16)
        bool is_w4 = true;
        void* gu_packed = nullptr;     // [256, 1024, 256] uint32 (W4) or [256, 1024, 2048] BF16
        void* gu_scale = nullptr;      // [256, 1024, 16] BF16 (W4 only)
        void* down_packed = nullptr;   // [256, 2048, 64] uint32 (W4) or [256, 2048, 512] BF16
        void* down_scale = nullptr;    // [256, 2048, 4] BF16 (W4 only)
    };

    void* alloc_dev(size_t bytes);
    void* upload_bf16(const std::string& name);
    void* upload_f32_from_any(const std::string& name);
    void* upload_concat_bf16(const std::vector<std::string>& names);
    void load_layer_w4_experts(int layer_idx, LayerWeights& lw, std::vector<uint8_t>& stage);
    void launch_bf16_linear(void* x, void* w, void* out, int M, int N, int K);
    void run_gdn_layer(const LayerWeights& lw, int M);
    void run_full_attn_layer(const LayerWeights& lw, int M, int max_kv_pos);
    void run_moe_layer(const LayerWeights& lw, int M);
    int run_forward_chunk(const int* tok_ids,
                          const int* kv_pos,
                          const int* mrope_pos,
                          int M,
                          const std::vector<MiniCPMO55MediaRowSpan>* media_spans,
                          int batch_offset,
                          bool compute_logits);

    L0Runtime l0_;
    SafetensorsStore st_;
    MiniCPMO55Config cfg_;
    MiniCPMO55Manifest manifest_;
    CanvasStreamPositions canvas_;
    int max_seq_ = 8192;
    static constexpr int kDefaultPrefillChunk = 512;
    static constexpr int kMaxPrefillChunk = 2048;
    static constexpr int kWySub = 256;
    static constexpr int kMaxSplits = 32;
    static constexpr int kSplitAttnMaxM = 64;
    int prefill_chunk_ = kDefaultPrefillChunk;
    size_t vram_bytes_ = 0;
    std::vector<std::pair<void*, size_t>> dev_allocs_;

    // Modules
    ze_module_handle_t mod_ops_      = nullptr;
    ze_module_handle_t mod_ops_128_  = nullptr;
    ze_module_handle_t mod_gdn_      = nullptr;
    ze_module_handle_t mod_q4_       = nullptr;
    ze_module_handle_t mod_q4_128_   = nullptr;
    ze_module_handle_t mod_vis_      = nullptr;
    ze_module_handle_t mod_mcpo_     = nullptr;
    ze_module_handle_t mod_mcpo_128_ = nullptr;

    // Kernels
    ze_kernel_handle_t k_embed_            = nullptr;
    ze_kernel_handle_t k_scatter_media_    = nullptr;
    ze_kernel_handle_t k_rmsnorm_1pw_      = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_1pw_  = nullptr;
    ze_kernel_handle_t k_res_add_          = nullptr;
    ze_kernel_handle_t k_silu_mul_         = nullptr;
    ze_kernel_handle_t k_bf16_gemv_s8_m1_  = nullptr;
    ze_kernel_handle_t k_bf16_gemv_s16_m1_ = nullptr;
    ze_kernel_handle_t k_bf16_gemv_m_      = nullptr;
    ze_kernel_handle_t k_bf16_gemm_fast_   = nullptr;
    ze_kernel_handle_t k_bf16_gemm_v2_     = nullptr;
    ze_kernel_handle_t k_bf16_lin_         = nullptr;
    ze_kernel_handle_t k_bf16_actq_i8_     = nullptr;
    ze_kernel_handle_t k_bf16_w_strip_i8_  = nullptr;
    ze_kernel_handle_t k_i8_gemm_s8s8_     = nullptr;
    bool use_int8_dense_prefill_           = false;
    bool use_w4a8_moe_prefill_             = true;

    // GDN kernels
    ze_kernel_handle_t k_gdn_conv_         = nullptr;
    ze_kernel_handle_t k_gdn_conv_pre_     = nullptr;
    ze_kernel_handle_t k_gdn_conv_ring_    = nullptr;
    ze_kernel_handle_t k_gdn_prep_qkab_    = nullptr;
    ze_kernel_handle_t k_gdn_wy_prep_      = nullptr;
    ze_kernel_handle_t k_gdn_wy_recur_     = nullptr;
    ze_kernel_handle_t k_gdn_step_         = nullptr;
    ze_kernel_handle_t k_gdn_step_m8_      = nullptr;
    ze_kernel_handle_t k_gdn_norm_gate_    = nullptr;

    // Full GQA kernels
    ze_kernel_handle_t k_qkv_gate_mrope_   = nullptr;
    ze_kernel_handle_t k_attn_pre_xmx_     = nullptr;
    ze_kernel_handle_t k_attn_dec_slm_     = nullptr;
    ze_kernel_handle_t k_attn_dec_s2_      = nullptr;
    ze_kernel_handle_t k_attn_gate_mul_    = nullptr;

    // MoE kernels (128-GRF decode + 256-GRF XMX worklist prefill)
    ze_kernel_handle_t k_router_topk8_     = nullptr;
    ze_kernel_handle_t k_moe_w4_gu_idx_    = nullptr;
    ze_kernel_handle_t k_moe_w4_dn_idx_    = nullptr;
    ze_kernel_handle_t k_moe_bf16_gu_idx_  = nullptr;
    ze_kernel_handle_t k_moe_bf16_dn_idx_  = nullptr;
    ze_kernel_handle_t k_moe_build_wl_     = nullptr;
    ze_kernel_handle_t k_moe_w4_gu_wl_     = nullptr;
    ze_kernel_handle_t k_moe_w4_dn_wl_     = nullptr;
    ze_kernel_handle_t k_moe_actq_g128_    = nullptr;
    ze_kernel_handle_t k_moe_build_wl64_   = nullptr;
    ze_kernel_handle_t k_moe_w4a8_gu_wl_   = nullptr;
    ze_kernel_handle_t k_moe_w4a8_dn_wl_   = nullptr;
    ze_kernel_handle_t k_moe_reduce_       = nullptr;
    ze_kernel_handle_t k_moe_reduce_v8_    = nullptr;

    // LM head + sampling kernels
    ze_kernel_handle_t k_lm_head_gemv_     = nullptr;
    ze_kernel_handle_t k_argmax_s2_        = nullptr;
    ze_kernel_handle_t k_topk_s1_          = nullptr;
    ze_kernel_handle_t k_topk_s2_          = nullptr;
    ze_kernel_handle_t k_mass_s1_          = nullptr;
    ze_kernel_handle_t k_mass_s2_          = nullptr;

    // Backbone weights
    void* d_embed_tokens_ = nullptr; // [248168, 2048] BF16
    void* d_lm_head_      = nullptr; // [248168, 2048] BF16
    void* d_final_norm_   = nullptr; // [2048] BF16 (1+w)
    void* d_inv_freq_     = nullptr; // [32] FP32 (rotary_dim=64 -> 32 pairs)
    std::vector<LayerWeights> layers_;

    // Scratch buffers (sized for kPrefillChunk = 512)
    void* d_tok_ids_         = nullptr;
    void* d_positions_       = nullptr;
    void* d_mrope_pos_       = nullptr;
    void* d_media_rows_      = nullptr; // [kPrefillChunk, 2048] BF16
    void* d_media_idx_       = nullptr; // [kPrefillChunk] int32
    void* d_hidden_          = nullptr; // [kPrefillChunk, 2048] BF16
    void* d_norm_            = nullptr; // [kPrefillChunk, 2048] BF16
    void* d_qkvz_            = nullptr; // [kPrefillChunk, 12288] BF16
    void* d_ab_              = nullptr; // [kPrefillChunk, 64] BF16
    void* d_qkv_conv_        = nullptr; // [kPrefillChunk, 8192] BF16
    void* d_gdn_o_           = nullptr; // [kPrefillChunk, 4096] BF16
    void* d_gdn_y_           = nullptr; // [kPrefillChunk, 4096] BF16
    void* d_wy_qn_           = nullptr; // [kWySub, 16*128] FP32
    void* d_wy_kn_           = nullptr; // [kWySub, 16*128] FP32
    void* d_wy_dec_          = nullptr; // [kWySub, 32] FP32
    void* d_wy_bet_          = nullptr; // [kWySub, 32] FP32
    void* d_wy_w_            = nullptr; // [32, kWySub/64, 64, 128] BF16
    void* d_wy_u_            = nullptr; // [32, kWySub/64, 64, 128] BF16
    void* d_wy_kd_           = nullptr; // [32, kWySub/64, 128, 64] BF16
    void* d_wy_qd_           = nullptr; // [32, kWySub/64, 64, 128] BF16
    void* d_wy_qk_           = nullptr; // [32, kWySub/64, 64, 64] BF16
    void* d_wy_gend_         = nullptr; // [32, kWySub/64] FP32
    void* d_qkv_gate_        = nullptr; // [kPrefillChunk, 9216] BF16
    void* d_q_               = nullptr; // [kPrefillChunk, 4096] BF16
    void* d_gate_            = nullptr; // [kPrefillChunk, 4096] BF16
    void* d_attn_out_        = nullptr; // [kPrefillChunk, 4096] BF16
    void* d_o_out_           = nullptr; // [kPrefillChunk, 2048] BF16
    void* d_mid_o_           = nullptr; // [kPrefillChunk, 16, kMaxSplits, 256] FP32
    void* d_mid_ml_          = nullptr; // [kPrefillChunk, 16, kMaxSplits, 2] FP32
    void* d_router_logits_   = nullptr; // [kPrefillChunk, 256] BF16
    void* d_shared_gate_raw_ = nullptr; // [kPrefillChunk, 1] BF16
    void* d_topk_ids_        = nullptr; // [kPrefillChunk, 8] int32
    void* d_topk_w_          = nullptr; // [kPrefillChunk, 8] FP32
    void* d_shared_sig_      = nullptr; // [kPrefillChunk] FP32
    void* d_shared_gu_       = nullptr; // [kPrefillChunk, 1024] BF16
    void* d_shared_silu_     = nullptr; // [kPrefillChunk, 512] BF16
    void* d_shared_out_      = nullptr; // [kPrefillChunk, 2048] BF16
    void* d_moe_h_           = nullptr; // [kPrefillChunk * 8, 512] BF16
    void* d_moe_x_i8_        = nullptr; // [kPrefillChunk, 2048] INT8
    void* d_moe_x_sc_        = nullptr; // [kPrefillChunk, 16] FP32
    void* d_moe_h_i8_        = nullptr; // [kPrefillChunk * 8, 512] INT8
    void* d_moe_h_sc_        = nullptr; // [kPrefillChunk * 8, 4] FP32
    void* d_pre_ai8_         = nullptr; // [kPrefillChunk, 4096] INT8
    void* d_pre_sx_          = nullptr; // [kPrefillChunk] FP32
    void* d_pre_wi8_         = nullptr; // 16 MiB L2-resident weight strip INT8
    void* d_pre_wsc_         = nullptr; // [16384] FP32
    size_t pre_wi8_bytes_    = 0;
    void* d_moe_partials_    = nullptr; // [kPrefillChunk * 8, 2048] BF16
    void* d_mlp_out_         = nullptr; // [kPrefillChunk, 2048] BF16
    void* d_wl_slots_        = nullptr; // [kPrefillChunk * 8] int32
    void* d_wl_expert_       = nullptr; // [kPrefillChunk * 8] int32
    void* d_wl_start_        = nullptr; // [kPrefillChunk * 8] int32
    void* d_wl_len_          = nullptr; // [kPrefillChunk * 8] int32
    void* d_wl_count_        = nullptr; // [1] int32
    void* d_final_h_         = nullptr; // [2048] BF16
    void* d_logits_          = nullptr; // [248168] FP32
    void* d_wg_max_val_      = nullptr; // [32768] FP32
    void* d_wg_max_idx_      = nullptr; // [32768] int32
    void* d_out_tok_         = nullptr; // [1] int32
    void* d_topk_part_val_   = nullptr; // [128 * 64] FP32
    void* d_topk_part_idx_   = nullptr; // [128 * 64] int32
    void* d_topk_val_        = nullptr; // [64] FP32
    void* d_topk_idx_        = nullptr; // [64] int32
    void* d_mass_part_       = nullptr; // [2 * 128] FP32
    void* d_mass_            = nullptr; // [2] FP32
    void* d_dummy_           = nullptr; // [64] bytes

    // Attached optional modality engines
    std::unique_ptr<MiniCPMO55VisionEncoder> vision_;
    std::unique_ptr<MiniCPMO55AudioEncoder> audio_;
    std::unique_ptr<MiniCPMO55Talker> talker_;
    std::unique_ptr<MiniCPMO55Voice> voice_;
    std::unique_ptr<CohereAsrNano> asr_;
    std::unique_ptr<SileroVad> vad_;
};

} // namespace xe2
