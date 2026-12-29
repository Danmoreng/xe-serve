// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "exl3_dense_dec_sk.hpp"
#include "exl3_dense_prefill.hpp"
#include "l0_runtime.hpp"
#include "llama_prefix_cache.hpp"
#include "nvme_host_blob_store.hpp"
#include "qwen4_exl3.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct LlamaConfig {
    std::string model_type = "llama";
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 128;
    int vocab_size = 0;
    float rms_norm_eps = 1e-5f;
    double rope_theta = 10000.0;
    bool has_llama3_rope = false;
    double rope_factor = 1.0;
    double rope_low_freq_factor = 1.0;
    double rope_high_freq_factor = 4.0;
    int rope_orig_max_pos = 8192;
    bool tie_word_embeddings = false;
    bool has_qk_norm = false;
    bool is_exl3 = false;
    Exl3PrefillDtype exl3_prefill_dtype = Exl3PrefillDtype::Auto;
    int default_had_block = 128;
    uint64_t had_seed = 101;
};

struct LlamaExl3Part {
    Q4Exl3Part base;
    bool reuse_prev_suh = false;
};

struct LlamaPackedLinear {
    void* q_pack = nullptr;    // [K/8, N] int32 (XeBit4)
    void* u_pack = nullptr;    // [K/64, N] int16 (XeBit4)
    void* d_row  = nullptr;    // [N] float32 (XeBit4)
    void* bias_corr = nullptr; // optional [N] float32 (XeBit4)
    int K = 0;
    int N = 0;
    int had_block = 128;
    int bits = 4;

    bool is_exl3 = false;
    std::vector<LlamaExl3Part> exl3_parts;
};

struct LlamaLayerWeights {
    void* input_layernorm = nullptr;
    void* post_attention_layernorm = nullptr;
    void* q_norm = nullptr; // optional (Qwen3)
    void* k_norm = nullptr; // optional (Qwen3)
    LlamaPackedLinear qkv_proj;
    LlamaPackedLinear o_proj;
    LlamaPackedLinear mlp_gate_up;
    LlamaPackedLinear mlp_down;

    void* k_cache = nullptr; // [num_slots, max_seq, Hkv, D] BF16 or INT8
    void* v_cache = nullptr; // [num_slots, max_seq, Hkv, D] BF16 or INT8
    void* k_scale = nullptr; // [num_slots, max_seq, Hkv] FP32 when kv_int8_
    void* v_scale = nullptr; // [num_slots, max_seq, Hkv] FP32 when kv_int8_
};

struct LlamaKvSlots {
    size_t data_bytes = 0, scale_bytes = 0;
    struct View { void *k, *v, *ks, *vs; };
    static LlamaKvSlots for_config(const LlamaConfig& cfg, int max_seq, bool int8) {
        const size_t rows = static_cast<size_t>(max_seq) * cfg.num_kv_heads;
        return {rows * cfg.head_dim * (int8 ? sizeof(int8_t) : sizeof(uint16_t)), int8 ? rows * sizeof(float) : 0};
    }
    View at(const LlamaLayerWeights& w, int slot) const noexcept {
        const size_t data = static_cast<size_t>(slot) * data_bytes;
        const size_t scale = static_cast<size_t>(slot) * scale_bytes;
        return {static_cast<uint8_t*>(w.k_cache) + data, static_cast<uint8_t*>(w.v_cache) + data,
                scale_bytes ? static_cast<uint8_t*>(w.k_scale) + scale : nullptr,
                scale_bytes ? static_cast<uint8_t*>(w.v_scale) + scale : nullptr};
    }
};

// Default prefill chunk for scratch sized to max_batch (XeBit4 uses the 256-row XMX tiles via
// k_dpas_m256_; EXL3 already defaults to the full max_batch).
inline int llama_default_prefill_chunk(bool is_exl3, int max_batch) noexcept {
    if (max_batch <= 0) return 1;
    return is_exl3 ? max_batch : std::min(2048, max_batch);
}

// Split-KV decode geometry shared by the launcher and the CPU tests (same bucket boundaries as the kernels).
inline int llama_split_bucket_for_pos(int p) noexcept {
    return (p < 128) ? 0 : ((p < 1024) ? 1 : ((p < 4096) ? 2 : ((p < 16384) ? 3 : ((p < 65536) ? 4 : 5))));
}
inline int llama_num_splits_for_bucket(int b) noexcept {
    static constexpr int ns[6] = {1, 16, 32, 64, 128, 128};
    return ns[std::max(0, std::min(5, b))];
}
// D=256 split-KV ladder matching attn_gqa_bf16_d256 & attn_gqa_slm_bf16_d256 (zero idle WGs).
inline int llama_d256_split_bucket_for_pos(int p) noexcept {
    return (p < 128) ? 0 : ((p < 2048) ? 1 : ((p < 8192) ? 2 : ((p < 32768) ? 3 : ((p < 65536) ? 4 : 5))));
}
inline int llama_d256_num_splits_for_bucket(int b) noexcept {
    static constexpr int ns[6] = {1, 8, 16, 32, 64, 128};
    return ns[std::max(0, std::min(5, b))];
}
inline int llama_split_bucket_for_pos_d(int p, int head_dim) noexcept {
    return (head_dim == 256) ? llama_d256_split_bucket_for_pos(p) : llama_split_bucket_for_pos(p);
}
inline int llama_num_splits_for_bucket_d(int b, int head_dim) noexcept {
    return (head_dim == 256) ? llama_d256_num_splits_for_bucket(b) : llama_num_splits_for_bucket(b);
}
// Split-K partial scratch only needs the split count of the deepest bucket reachable up to max_seq.
inline int llama_decode_alloc_splits(int max_seq) {
    return llama_num_splits_for_bucket(llama_split_bucket_for_pos(std::max(0, max_seq - 1)));
}

// Generic dense Llama / Qwen2 / Qwen3 / Nanbeige / Mistral engine:
// supports both XeBit4 (hf_int4_g16) and native zero-conversion EXL3 (mul1).
class LlamaDenseEngine {
public:
    L0Runtime& l0_;
    LlamaConfig cfg_;
    int max_seq_ = 32768;
    int max_batch_ = 2048;
    int max_decode_batch_ = 16;
    int max_splits_ = 128;
    int num_slots_ = 1;
    int max_logits_rows_ = 16;
    bool kv_int8_ = false;
    bool use_graph_replay_ = true;
    bool imm_dirty_ = false;
    LlamaKvSlots kv_slots_;

    ze_module_handle_t mod_xe2_ = nullptr;
    ze_module_handle_t mod_xe2_128_ = nullptr;
    ze_module_handle_t mod_dec_ = nullptr;
    ze_module_handle_t mod_xmx_ = nullptr;
    ze_module_handle_t mod_exl3_ = nullptr;
    ze_module_handle_t mod_exl3_128_ = nullptr;

    ze_kernel_handle_t k_embed_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_res_add_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_i8_ = nullptr;
    ze_kernel_handle_t k_attn_dec_ = nullptr;
    ze_kernel_handle_t k_attn_pre_ = nullptr;
    ze_kernel_handle_t k_attn_pre_xmx_ = nullptr;
    ze_kernel_handle_t k_attn_dec_i8_ = nullptr;
    ze_kernel_handle_t k_attn_pre_i8_ = nullptr;
    ze_kernel_handle_t k_attn_s2_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_lm_head_xmx_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;
    ze_kernel_handle_t k_mass_s1_ = nullptr;
    ze_kernel_handle_t k_mass_s2_ = nullptr;

    // XeBit4 kernels
    ze_kernel_handle_t k_dec128_[9]{};
    ze_kernel_handle_t k_dec64_[9]{};
    ze_kernel_handle_t k_fwht128_actq_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq_ = nullptr;
    ze_kernel_handle_t k_fwht128_actq16_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq16_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m32_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_ = nullptr;
    ze_kernel_handle_t k_dpas_m256_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_slots_bf16_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_slots_i8_ = nullptr;
    ze_kernel_handle_t k_attn_dec_slots_bf16_ = nullptr;
    ze_kernel_handle_t k_attn_dec_slots_i8_ = nullptr;
    ze_kernel_handle_t k_attn_dec_slots_d256_ = nullptr;

    // Native EXL3 (mul1) kernels (reused from qwen4_exl3 & qwen4_exl3_decode128, 0 B spill)
    bool exl3_dp_enabled_ = false;
    bool exl3_dp_int8_ = false;
    Exl3DpKernels exl3_dp_{};
    Exl3DpScratch exl3_dp_scratch_{};
    ze_kernel_handle_t k_exl3_in_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_in_i8_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_gu_f16_ = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_dec_{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_dec32_{};
    Exl3DecSk exl3_sk_;   // Split-K dense decode for narrow-N projections (src/exl3_dense_dec_sk.hpp)
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_lmhead_dec_{};
    std::array<ze_kernel_handle_t, kExl3NumLmHeadBitrates> k_exl3_lmhead_dec32_{};
    std::array<ze_kernel_handle_t, kExl3NumMoeBitrates> k_exl3_moe_dec_{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates>  k_exl3_dense_pre_i8_{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_pre_f16_{};

    std::unordered_map<int, void*> signs_by_k_;
    void* embed_tokens_ = nullptr;
    void* lm_head_ = nullptr;
    LlamaPackedLinear lm_head_exl3_;
    void* final_norm_ = nullptr;
    void* d_inv_freq_ = nullptr;
    void* d_dummy_ = nullptr;
    std::vector<LlamaLayerWeights> layers_;

    // Reusable activation scratch
    void* d_tok_ids_ = nullptr;
    void* d_positions_ = nullptr;
    void* d_hidden_ = nullptr;
    void* d_norm_ = nullptr;
    void* d_qkv_ = nullptr;
    void* d_q_ = nullptr;
    void* d_attn_out_ = nullptr;
    void* d_mid_o_ = nullptr;
    void* d_mid_ml_ = nullptr;
    void* d_o_out_ = nullptr;
    void* d_mlp_gu_ = nullptr;
    void* d_mlp_act_ = nullptr;
    void* d_mlp_out_ = nullptr;
    void* d_wg_max_val_ = nullptr;
    void* d_wg_max_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    void* d_logits_ = nullptr;

    void* d_xi8_ = nullptr;
    void* d_sx_ = nullptr;
    void* d_ci32_dummy_ = nullptr;

    // EXL3 activation scratch
    void* d_exl3_strip_ = nullptr;
    void* d_exl3_a_f16_ = nullptr;
    void* d_exl3_part_out_ = nullptr;
    void* d_exl3_sx_ = nullptr;
    void* d_exl3_xhat_ = nullptr;
    void* d_exl3_zero_i32_ = nullptr;

    int* h_tok_ids_ = nullptr;
    int* h_positions_ = nullptr;
    int* h_out_tok_ = nullptr;
    int host_ring_idx_ = 0;

    ze_command_list_handle_t graph_m1_[6]{};
    ze_command_list_handle_t graph_m1_topk_[6]{};
    ze_command_list_handle_t graph_m1_mass_[6]{};
    float graph_m1_mass_temp_ = 0.0f;
    int   m1_sample_hint_ = 0;       // 0 = argmax, 1 = topk64, 2 = topk64+mass
    float m1_mass_hint_temp_ = 0.0f;
    bool  m1_topk_ready_ = false;
    bool  m1_mass_ready_ = false;
    float m1_mass_ready_temp_ = 0.0f;
    bool  m1_topk_consumed_ = false;
    ze_command_list_handle_t graph_verify_[17][6]{};
    std::unordered_map<int, ze_command_list_handle_t> graph_slots_;
    std::unordered_map<int, ze_command_list_handle_t> graph_slots_topk_;
    std::unordered_map<int, ze_command_list_handle_t> graph_slots_mass_;
    float graph_slots_mass_temp_ = 0.0f;
    int slots_out_rows_ = 0;
    bool slots_topk_ready_ = false;
    bool slots_mass_ready_ = false;
    float slots_mass_temp_ = 0.0f;
    int decode_rows_ = 0;
    void* d_slot_ids_ = nullptr;
    int* h_slot_ids_ = nullptr;
    std::unique_ptr<LlamaPrefixCache> t2_cache_;
    std::shared_ptr<NvmeHostBlobStore> t2_nvme_;
    bool verify_w4a8_ = false;
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;
    void* d_mass_part_ = nullptr;
    void* d_mass_ = nullptr;
    int* h_graph_tok_ = nullptr;
    int* h_graph_pos_ = nullptr;
    int* h_graph_out_ = nullptr;
    float* h_topk_val_ = nullptr;
    int*   h_topk_idx_ = nullptr;
    float* h_mass_ = nullptr;
    int num_lm_wg_ = 0;

    struct XeFitqState;
    std::unique_ptr<XeFitqState> xefitq_;

    LlamaDenseEngine(L0Runtime& l0, const std::string& kernel_dir,
                     const std::string& model_dir, int max_seq = 32768,
                     bool kv_int8 = false, int num_slots = 1);
    ~LlamaDenseEngine();

    bool is_xefitq() const noexcept { return xefitq_ != nullptr; }

    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr, bool compute_topk = false);

    // Multi-slot concurrent inference API (slots 0 .. num_slots-1, bit-exact ndiff=0 vs C=1).
    void prefill_slot(int slot, const int* tok_ids, const int* positions, int M,
                      int* out_next_tokens, bool compute_lm_head = true,
                      float* dump_last_logits = nullptr, bool compute_topk = false);
    void copy_kv_prefix(int src_slot, int dst_slot, int n_tokens);
    void decode_slots(int num_active, const int* slot_ids, const int* tok_ids,
                      const int* positions, int* out_next_tokens,
                      float* dump_all_logits = nullptr);

    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);
    void read_top64_and_mass_row(int row, float temperature, GpuTop64Mass& out);
    void read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out);
    void read_all_logits(float* dst, int rows) {
        l0_.d2h(dst, d_logits_, (size_t)rows * cfg_.vocab_size * sizeof(float));
        l0_.sync();
    }
    // Scores rows [row0, row0 + rows) of the latest compute_lm_head=false prefill forward.
    void read_prefill_logits_rows(int row0, int rows, float* dst);
    // Batched GPU top-64 + softmax mass of the last decode_slots call's rows; one sync when the
    // graph already read them back, else one top-k pass plus per-row mass kernels.
    void read_top64_and_mass_rows(int n, const float* temperatures, GpuTop64Mass* out);
    void read_last_logits_row(int row, float* dst);
    // Executes a multi-slot decode step with an explicit graph output mode (0 argmax, 1 top-64,
    // 2 top-64 + mass at mass_temp). Uses pointer-table slot graphs for any slot assignment.
    bool decode_slots_planned(int num_active, const int* slot_ids, const int* tok_ids,
                              const int* positions, int* out_next_tokens, int out_mode, float mass_temp);

    // Tier-2 copy-on-write host prefix cache (src/llama_prefix_cache.hpp), format llama_t2_v1.
    void init_t2_prefix_cache(const std::string& model_dir, int64_t budget_mb = -1);
    LlamaT2Hit restore_t2_prefix(const std::vector<int>& prompt, int min_len, int slot = 0);
    bool capture_t2_prefix(const std::vector<int>& tokens, int slot = 0);
    bool t2_prefix_cache_enabled() const noexcept { return t2_cache_ != nullptr; }
    LlamaPrefixCache* t2_cache() { return t2_cache_.get(); }
    void attach_t2_nvme(std::shared_ptr<NvmeHostBlobStore> store) { t2_nvme_ = std::move(store); }
    size_t t2_prefix_cache_bytes() const noexcept { return t2_cache_ ? t2_cache_->resident_bytes() : 0; }
    const LlamaT2Stats* t2_prefix_cache_stats() const noexcept { return t2_cache_ ? &t2_cache_->stats() : nullptr; }

private:
    int eval_prefill_rows_ = 0;
    void load_kernels(const std::string& kernel_dir);
    void load_exl3_kernels(const std::string& kernel_dir);
    void load_config_and_weights(const std::string& model_dir, const std::string& kernel_dir);
    void alloc_scratch_and_kv();
    void record_m1_graphs();
    ze_command_list_handle_t get_or_record_m1_topk_graph(int bucket);
    ze_command_list_handle_t get_or_record_m1_mass_graph(int bucket, float temperature);
    ze_command_list_handle_t get_or_record_verify_graph(int M, int bucket);
    ze_command_list_handle_t get_or_record_slots_graph(int C, int bucket, int out_mode = 0, float mass_temp = 0.0f);
    void launch_dense_linear(const LlamaPackedLinear& lin, void* x, void* out, int M, bool exact_dec = false);
    void launch_exl3_linear(const LlamaPackedLinear& lin, void* x, void* out, int M, bool exact_dec = false);
    void launch_lm_head(void* norm_in, void* logits_out, int lm_M);
    void enqueue_step_body(int M, int num_splits, bool compute_lm_head, void* logits_ptr, int slot = 0,
                           int out_mode = 0, float mass_temp = 0.0f);
    void enqueue_slots(int C, int num_splits, int out_mode = 0, float mass_temp = 0.0f);
    int split_bucket_for_pos(int p) const noexcept { return llama_split_bucket_for_pos_d(p, cfg_.head_dim); }
    int num_splits_for_bucket(int b) const noexcept { return llama_num_splits_for_bucket_d(b, cfg_.head_dim); }
    void invalidate_m1_sample_cache() noexcept {
        if (m1_topk_ready_ && !m1_topk_consumed_) m1_sample_hint_ = 0;
        m1_topk_ready_ = false;
        m1_mass_ready_ = false;
        m1_topk_consumed_ = false;
    }
    void invalidate_slots_sample_cache() noexcept {
        slots_topk_ready_ = false;
        slots_mass_ready_ = false;
        slots_out_rows_ = 0;
    }
};

} // namespace xe2
