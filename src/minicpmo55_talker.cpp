// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_talker.hpp"
#include "host_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace xe2 {

namespace {

inline float mcpo_tts_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

} // namespace

void* MiniCPMO55Talker::alloc_dev(size_t bytes) {
    void* p = l0_.alloc_device(bytes);
    dev_allocs_.push_back({p, bytes});
    vram_bytes_ += bytes;
    return p;
}

void* MiniCPMO55Talker::upload_bf16(const SafetensorsStore& st, const std::string& name) {
    const TensorView& tv = st.get(name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("MiniCPMO55Talker: expected BF16 for " + name);
    }
    void* d = alloc_dev(tv.nbytes);
    st.h2d_from_tensor(l0_, tv, d);
    return d;
}

MiniCPMO55Talker::MiniCPMO55Talker(L0Runtime& l0,
                                   const MiniCPMO55Config& cfg,
                                   const SafetensorsStore& st,
                                   const MiniCPMO55Manifest& /*manifest*/,
                                   ze_module_handle_t mod_vis,
                                   ze_module_handle_t mod_q4,
                                   ze_module_handle_t mod_q4_128,
                                   ze_module_handle_t mod_mcpo,
                                   ze_module_handle_t mod_ops,
                                   int max_seq)
    : l0_(l0), cfg_(cfg), st_(st), max_seq_(std::clamp(max_seq, 64, cfg.tts.max_position_embeddings)) {
    k_vis_gemm_     = l0_.get_kernel(mod_vis,    "vis_gemm_bf16_bias");
    k_bf16_gemv_s8_ = l0_.get_kernel(mod_q4_128, "qwen4_bf16_gemv_s8_m1");
    k_bf16_gemv_m_  = l0_.get_kernel(mod_q4,     "qwen4_bf16_gemv_m");
    k_bf16_gemm_    = l0_.get_kernel(mod_q4,     "qwen4_bf16_gemm_xmx_fast");
    k_bf16_lin_     = l0_.get_kernel(mod_q4,     "qwen4_bf16_linear");
    k_rmsnorm_      = l0_.get_kernel(mod_mcpo,   "mcpo_rmsnorm_plain_bf16");
    k_layernorm_    = l0_.get_kernel(mod_mcpo,   "mcpo_layernorm_bf16");
    k_rope_store_   = l0_.get_kernel(mod_mcpo,   "mcpo_talker_rope_store_bf16");
    k_sdpa_d64_     = l0_.get_kernel(mod_mcpo,   "mcpo_sdpa_bf16_d64");
    k_cond_merge_   = l0_.get_kernel(mod_mcpo,   "mcpo_talker_cond_merge_bf16");
    k_silu_mul_     = l0_.get_kernel(mod_ops,    "silu_mul_bf16");
    k_res_add_      = l0_.get_kernel(mod_ops,    "residual_add_bf16");
    k_lm_head_gemv_ = l0_.get_kernel(mod_ops,    "lm_head_bf16_gemv_softcap");

    const int D = cfg_.tts.hidden_size;        // 768
    const int I = cfg_.tts.intermediate_size;  // 3072
    const int V = cfg_.tts.num_audio_tokens;   // 6562
    const int L = cfg_.tts.num_hidden_layers;  // 20
    const int H_llm = cfg_.hidden_size;        // 2048

    // Audio code embeddings [6562, 768] cached on host (10 MiB)
    {
        const TensorView& ec = st.get("tts.emb_code.0.weight");
        emb_code_host_.resize(ec.nbytes / sizeof(uint16_t));
        st.read_tensor(ec, emb_code_host_.data());
    }

    // Materialize weight-norm head_code: W[i] = g[i] * v[i] / ||v[i]||_2
    {
        const TensorView& g_tv = st.get("tts.head_code.0.parametrizations.weight.original0");
        const TensorView& v_tv = st.get("tts.head_code.0.parametrizations.weight.original1");
        std::vector<uint16_t> g_bf16(g_tv.nbytes / sizeof(uint16_t));
        std::vector<uint16_t> v_bf16(v_tv.nbytes / sizeof(uint16_t));
        st.read_tensor(g_tv, g_bf16.data());
        st.read_tensor(v_tv, v_bf16.data());
        std::vector<uint16_t> w_bf16(static_cast<size_t>(V) * static_cast<size_t>(D));
        materialize_weight_norm_bf16(g_bf16.data(), v_bf16.data(), V, D, w_bf16.data());
        d_head_code_w_ = alloc_dev(w_bf16.size() * sizeof(uint16_t));
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(d_head_code_w_, w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
        l0_.sync();
    }

    // RoPE inv_freq for D_head=64 (theta=10000.0 Llama default)
    {
        std::vector<float> inv_freq(32);
        for (int i = 0; i < 32; ++i) {
            inv_freq[static_cast<size_t>(i)] =
                1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / 64.0f);
        }
        d_inv_freq_ = alloc_dev(inv_freq.size() * sizeof(float));
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(d_inv_freq_, inv_freq.data(), inv_freq.size() * sizeof(float));
        l0_.sync();
    }

    layers_.resize(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) {
        const std::string p = "tts.model.layers." + std::to_string(i) + ".";
        auto& lw = layers_[static_cast<size_t>(i)];
        lw.ln1_w = upload_bf16(st, p + "input_layernorm.weight");

        const TensorView& qw = st.get(p + "self_attn.q_proj.weight");
        const TensorView& kw = st.get(p + "self_attn.k_proj.weight");
        const TensorView& vw = st.get(p + "self_attn.v_proj.weight");
        lw.qkv_w = alloc_dev(qw.nbytes + kw.nbytes + vw.nbytes);
        auto* qkv_b = static_cast<uint8_t*>(lw.qkv_w);
        st.h2d_from_tensor(l0_, qw, qkv_b);
        st.h2d_from_tensor(l0_, kw, qkv_b + qw.nbytes);
        st.h2d_from_tensor(l0_, vw, qkv_b + qw.nbytes + kw.nbytes);

        lw.o_w   = upload_bf16(st, p + "self_attn.o_proj.weight");
        lw.ln2_w = upload_bf16(st, p + "post_attention_layernorm.weight");

        const TensorView& gw = st.get(p + "mlp.gate_proj.weight");
        const TensorView& uw = st.get(p + "mlp.up_proj.weight");
        lw.gu_w = alloc_dev(gw.nbytes + uw.nbytes);
        auto* gu_b = static_cast<uint8_t*>(lw.gu_w);
        st.h2d_from_tensor(l0_, gw, gu_b);
        st.h2d_from_tensor(l0_, uw, gu_b + gw.nbytes);

        lw.down_w = upload_bf16(st, p + "mlp.down_proj.weight");

        const size_t kv_bytes = static_cast<size_t>(max_seq_) * static_cast<size_t>(D) * sizeof(uint16_t);
        lw.k_cache = alloc_dev(kv_bytes);
        lw.v_cache = alloc_dev(kv_bytes);
    }

    d_final_norm_w_ = upload_bf16(st, "tts.model.norm.weight");

    const bool need_proj_ln =
        cfg_.tts.normalize_projected_hidden && cfg_.tts.normalize_projected_hidden_type == "layer_norm";
    if (need_proj_ln || (st.has("tts.projector_semantic_norm.weight") && st.has("tts.projector_semantic_norm.bias"))) {
        d_sem_ln_w_ = upload_bf16(st, "tts.projector_semantic_norm.weight");
        d_sem_ln_b_ = upload_bf16(st, "tts.projector_semantic_norm.bias");
    }
    d_sem_l1_w_ = upload_bf16(st, "tts.projector_semantic.linear1.weight");
    d_sem_l1_b_ = upload_bf16(st, "tts.projector_semantic.linear1.bias");
    d_sem_l2_w_ = upload_bf16(st, "tts.projector_semantic.linear2.weight");
    d_sem_l2_b_ = upload_bf16(st, "tts.projector_semantic.linear2.bias");

    if (need_proj_ln || (st.has("tts.projector_spk_norm.weight") && st.has("tts.projector_spk_norm.bias"))) {
        d_spk_ln_w_ = upload_bf16(st, "tts.projector_spk_norm.weight");
        d_spk_ln_b_ = upload_bf16(st, "tts.projector_spk_norm.bias");
    }
    d_spk_l1_w_ = upload_bf16(st, "tts.projector_spk.linear1.weight");
    d_spk_l1_b_ = upload_bf16(st, "tts.projector_spk.linear1.bias");
    d_spk_l2_w_ = upload_bf16(st, "tts.projector_spk.linear2.weight");
    d_spk_l2_b_ = upload_bf16(st, "tts.projector_spk.linear2.bias");

    // Scratch buffers
    d_hidden_   = alloc_dev(static_cast<size_t>(kMaxBatch) * D * sizeof(uint16_t));
    d_norm_     = alloc_dev(static_cast<size_t>(kMaxBatch) * D * sizeof(uint16_t));
    d_qkv_      = alloc_dev(static_cast<size_t>(kMaxBatch) * 3u * D * sizeof(uint16_t));
    d_q_        = alloc_dev(static_cast<size_t>(kMaxBatch) * D * sizeof(uint16_t));
    d_attn_out_ = alloc_dev(static_cast<size_t>(kMaxBatch) * D * sizeof(uint16_t));
    d_o_out_    = alloc_dev(static_cast<size_t>(kMaxBatch) * D * sizeof(uint16_t));
    d_gu_       = alloc_dev(static_cast<size_t>(kMaxBatch) * 2u * I * sizeof(uint16_t));
    d_silu_     = alloc_dev(static_cast<size_t>(kMaxBatch) * I * sizeof(uint16_t));
    d_down_     = alloc_dev(static_cast<size_t>(kMaxBatch) * D * sizeof(uint16_t));
    d_pos_      = alloc_dev(static_cast<size_t>(kMaxBatch) * sizeof(int32_t));
    d_cond_llm_ = alloc_dev(static_cast<size_t>(kMaxBatch) * H_llm * sizeof(uint16_t));
    d_cond_txt_ = alloc_dev(static_cast<size_t>(kMaxBatch) * D * sizeof(uint16_t));
    d_cond_p1_  = alloc_dev(static_cast<size_t>(kMaxBatch) * D * sizeof(uint16_t));
    d_cond_p2_  = alloc_dev(static_cast<size_t>(kMaxBatch) * D * sizeof(uint16_t));
    d_logits_   = alloc_dev(static_cast<size_t>(V) * sizeof(float));
    d_wg_val_   = alloc_dev(1024u * sizeof(float));
    d_wg_idx_   = alloc_dev(1024u * sizeof(int32_t));
    last_logits_.resize(static_cast<size_t>(V), 0.0f);
}

MiniCPMO55Talker::~MiniCPMO55Talker() {
    for (auto it = dev_allocs_.rbegin(); it != dev_allocs_.rend(); ++it) {
        l0_.free_device(it->first, it->second);
    }
}

void MiniCPMO55Talker::reset_session() {
    cursor_ = 0;
    have_last_logits_ = false;
}

void MiniCPMO55Talker::launch_bf16_linear(void* x, void* w, void* out, int M, int N, int K) {
    if (M == 1 && (K & 127) == 0) {
        l0_.launch(k_bf16_gemv_s8_, static_cast<uint32_t>(N), 1u, 1u, 128u, 1u, 1u,
                   x, w, out, N, K);
    } else if (M <= 8 && (K & 127) == 0) {
        l0_.launch(k_bf16_gemv_m_, static_cast<uint32_t>(N), 1u, 1u, 64u, 1u, 1u,
                   x, w, out, M, N, K);
    } else if (M > 8 && (K % 32) == 0) {
        l0_.launch(k_bf16_gemm_, static_cast<uint32_t>((N + 63) / 64),
                   static_cast<uint32_t>((M + 63) / 64), 1u, 128u, 1u, 1u,
                   x, w, out, M, N, K);
    } else {
        l0_.launch(k_bf16_lin_, static_cast<uint32_t>((N + 15) / 16),
                   static_cast<uint32_t>(M), 1u, 128u, 1u, 1u,
                   x, w, out, N, K);
    }
}

void MiniCPMO55Talker::launch_bias_linear(void* x, void* w, void* b, void* out,
                                          int M, int N, int K, int epilogue) {
    l0_.launch(k_vis_gemm_, static_cast<uint32_t>((N + 63) / 64),
               static_cast<uint32_t>((M + 63) / 64), 1u, 128u, 1u, 1u,
               x, w, b, out, M, N, K, epilogue);
}

void MiniCPMO55Talker::run_backbone_rows(const uint16_t* row_embeds_bf16, int M,
                                         std::vector<float>* out_last_logits) {
    if (M <= 0) return;
    if (M > kMaxBatch) {
        throw std::runtime_error("MiniCPMO55Talker: batch exceeds kMaxBatch");
    }
    if (cursor_ + M > max_seq_) {
        throw std::runtime_error("MiniCPMO55Talker: KV cache exceeded max_seq=" + std::to_string(max_seq_));
    }

    const int D = cfg_.tts.hidden_size;       // 768
    const int I = cfg_.tts.intermediate_size; // 3072
    const int heads = cfg_.tts.num_attention_heads; // 12
    const int V = cfg_.tts.num_audio_tokens;  // 6562
    constexpr float kRmsEps = 1e-6f;

    std::vector<int32_t> pos(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) pos[static_cast<size_t>(m)] = cursor_ + m;

    L0Runtime::DmaUnwindGuard guard(l0_);
    if (row_embeds_bf16 != nullptr) {
        l0_.h2d(d_hidden_, row_embeds_bf16, static_cast<size_t>(M) * D * sizeof(uint16_t));
    }
    l0_.h2d(d_pos_, pos.data(), pos.size() * sizeof(int32_t));
    l0_.sync();

    const int kv_start = cursor_;
    const int kv_total = cursor_ + M;

    for (int i = 0; i < cfg_.tts.num_hidden_layers; ++i) {
        const auto& lw = layers_[static_cast<size_t>(i)];
        l0_.launch(k_rmsnorm_, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                   d_hidden_, lw.ln1_w, d_norm_, M, D, kRmsEps);
        launch_bf16_linear(d_norm_, lw.qkv_w, d_qkv_, M, 3 * D, D);
        l0_.launch(k_rope_store_, static_cast<uint32_t>(2 * heads), static_cast<uint32_t>(M), 1u,
                   32u, 1u, 1u,
                   d_qkv_, d_pos_, d_inv_freq_, d_q_, lw.k_cache, lw.v_cache, heads, 64);
        l0_.launch(k_sdpa_d64_, static_cast<uint32_t>(heads), static_cast<uint32_t>(M), 1u,
                   16u, 1u, 1u,
                   d_q_, lw.k_cache, lw.v_cache, d_attn_out_, M, kv_start, kv_total, heads, 1);
        launch_bf16_linear(d_attn_out_, lw.o_w, d_o_out_, M, D, D);
        l0_.launch(k_res_add_, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1u,
                   256u, 1u, 1u, d_hidden_, d_o_out_, D);

        l0_.launch(k_rmsnorm_, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                   d_hidden_, lw.ln2_w, d_norm_, M, D, kRmsEps);
        launch_bf16_linear(d_norm_, lw.gu_w, d_gu_, M, 2 * I, D);
        l0_.launch(k_silu_mul_, static_cast<uint32_t>((I + 255) / 256), static_cast<uint32_t>(M), 1u,
                   256u, 1u, 1u, d_gu_, d_silu_, I);
        launch_bf16_linear(d_silu_, lw.down_w, d_down_, M, D, I);
        l0_.launch(k_res_add_, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(M), 1u,
                   256u, 1u, 1u, d_hidden_, d_down_, D);
    }

    cursor_ = kv_total;

    if (out_last_logits != nullptr) {
        void* last_h = static_cast<uint16_t*>(d_hidden_) + static_cast<size_t>(M - 1) * D;
        l0_.launch(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u,
                   last_h, d_final_norm_w_, d_norm_, 1, D, kRmsEps);
        const uint32_t nwg = static_cast<uint32_t>((V + 7) / 8);
        const float softcap = 0.0f;
        l0_.launch(k_lm_head_gemv_, nwg, 1u, 1u, 128u, 1u, 1u,
                   d_norm_, d_head_code_w_, d_logits_, d_wg_val_, d_wg_idx_,
                   1, V, D, softcap);
        out_last_logits->resize(static_cast<size_t>(V));
        l0_.d2h(out_last_logits->data(), d_logits_, static_cast<size_t>(V) * sizeof(float));
        l0_.sync();
    } else {
        l0_.sync();
    }
}

void MiniCPMO55Talker::feed_plain_text_tokens(const std::vector<int>& token_ids) {
    const int N = static_cast<int>(token_ids.size());
    if (N <= 0) return;
    if (N > kMaxBatch) {
        throw std::runtime_error("MiniCPMO55Talker::feed_plain_text_tokens: N exceeds kMaxBatch");
    }
    const int D = cfg_.tts.hidden_size; // 768
    const TensorView& emb_tv = st_.get("tts.emb_text.weight");
    if (emb_tv.data == nullptr) {
        throw std::runtime_error("MiniCPMO55Talker: tts.emb_text.weight is not memory-mapped");
    }
    const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
    std::vector<uint16_t> rows(static_cast<size_t>(N) * D, 0);
    for (int i = 0; i < N; ++i) {
        const int tid = token_ids[static_cast<size_t>(i)];
        if (tid < 0 || tid >= cfg_.tts.num_text_tokens) {
            throw std::runtime_error("MiniCPMO55Talker: token id " + std::to_string(tid) +
                                     " out of tts.emb_text range [0, " +
                                     std::to_string(cfg_.tts.num_text_tokens) + ")");
        }
        std::memcpy(rows.data() + static_cast<size_t>(i) * D,
                    emb_tv.data + static_cast<size_t>(tid) * row_bytes, row_bytes);
    }
    run_backbone_rows(rows.data(), N, &last_logits_);
    have_last_logits_ = true;
}

void MiniCPMO55Talker::feed_text_condition(const std::vector<int>& text_ids,
                                           const uint16_t* llm_hidden_bf16,
                                           bool is_spk_prompt,
                                           bool append_text_eos,
                                           bool append_audio_bos) {
    const int N = static_cast<int>(text_ids.size());
    std::vector<int> tail_ids;
    if (append_text_eos) tail_ids.push_back(cfg_.tts.text_eos_token_id);
    if (append_audio_bos) tail_ids.push_back(cfg_.tts.audio_bos_token_id);
    const int M_tail = static_cast<int>(tail_ids.size());
    const int total_rows = N + M_tail;
    if (total_rows <= 0) return;
    if (total_rows > kMaxBatch) {
        throw std::runtime_error("MiniCPMO55Talker::feed_text_condition: rows exceed kMaxBatch");
    }
    if (N > 0 && llm_hidden_bf16 == nullptr) {
        throw std::runtime_error("MiniCPMO55Talker::feed_text_condition: null llm_hidden_bf16 for non-empty text_ids");
    }

    const int D = cfg_.tts.hidden_size; // 768
    const int H_llm = cfg_.hidden_size; // 2048

    // Fail-closed guard: tts.emb_text has exactly 248,144 rows (IDs 248144..248167 must never enter)
    const TensorView& emb_tv = st_.get("tts.emb_text.weight");
    if (emb_tv.data == nullptr) {
        throw std::runtime_error("MiniCPMO55Talker: tts.emb_text.weight is not memory-mapped");
    }
    const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
    auto gather_emb_rows = [&](const std::vector<int>& ids, std::vector<uint16_t>& out) {
        out.assign(ids.size() * static_cast<size_t>(D), 0);
        for (size_t i = 0; i < ids.size(); ++i) {
            const int tid = ids[i];
            if (tid < 0 || tid >= cfg_.tts.num_text_tokens) {
                throw std::runtime_error("MiniCPMO55Talker: token id " + std::to_string(tid) +
                                         " out of tts.emb_text range [0, " +
                                         std::to_string(cfg_.tts.num_text_tokens) + ")");
            }
            std::memcpy(out.data() + i * static_cast<size_t>(D),
                        emb_tv.data + static_cast<size_t>(tid) * row_bytes, row_bytes);
        }
    };

    std::vector<uint16_t> txt_rows;
    if (N > 0) gather_emb_rows(text_ids, txt_rows);
    std::vector<uint16_t> tail_rows;
    if (M_tail > 0) gather_emb_rows(tail_ids, tail_rows);

    {
        L0Runtime::DmaUnwindGuard guard(l0_);
        if (N > 0) {
            l0_.h2d(d_cond_txt_, txt_rows.data(), txt_rows.size() * sizeof(uint16_t));
            l0_.h2d(d_cond_llm_, llm_hidden_bf16, static_cast<size_t>(N) * H_llm * sizeof(uint16_t));
            l0_.sync();

            void* l1_w = is_spk_prompt ? d_spk_l1_w_ : d_sem_l1_w_;
            void* l1_b = is_spk_prompt ? d_spk_l1_b_ : d_sem_l1_b_;
            void* l2_w = is_spk_prompt ? d_spk_l2_w_ : d_sem_l2_w_;
            void* l2_b = is_spk_prompt ? d_spk_l2_b_ : d_sem_l2_b_;
            void* ln_w = is_spk_prompt ? d_spk_ln_w_ : d_sem_ln_w_;
            void* ln_b = is_spk_prompt ? d_spk_ln_b_ : d_sem_ln_b_;

            // OpenBMB MultiModalProjector: linear1 -> ReLU -> linear2.
            launch_bias_linear(d_cond_llm_, l1_w, l1_b, d_cond_p1_, N, D, H_llm, 0);
            std::vector<uint16_t> p1_h(static_cast<size_t>(N) * D);
            l0_.d2h(p1_h.data(), d_cond_p1_, p1_h.size() * sizeof(uint16_t));
            l0_.sync();
            for (uint16_t& v : p1_h) {
                if (v & 0x8000u) v = 0; // BF16 exact ReLU
            }
            l0_.h2d(d_cond_p1_, p1_h.data(), p1_h.size() * sizeof(uint16_t));
            l0_.sync();
            launch_bias_linear(d_cond_p1_, l2_w, l2_b, d_cond_p2_, N, D, D, 0);

            // Mirror OpenBMB _normalize_projected: L2 norm alone when type=="l2_norm" (default on 5.5),
            // or learned LayerNorm alone when type=="layer_norm".
            const bool use_ln =
                cfg_.tts.normalize_projected_hidden && cfg_.tts.normalize_projected_hidden_type == "layer_norm";
            if (use_ln) {
                if (!ln_w || !ln_b) {
                    throw std::runtime_error("MiniCPMO55Talker: projector LayerNorm weights missing for layer_norm mode");
                }
                l0_.launch(k_layernorm_, static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u,
                           d_cond_p2_, ln_w, ln_b, d_cond_p1_, N, D, 1e-5f);
                l0_.launch(k_cond_merge_, static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u,
                           d_cond_txt_, d_cond_p1_, d_hidden_, N, D, 0);
            } else {
                const int do_l2 = cfg_.tts.normalize_projected_hidden ? 1 : 0;
                l0_.launch(k_cond_merge_, static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u,
                           d_cond_txt_, d_cond_p2_, d_hidden_, N, D, do_l2);
            }
            l0_.sync();
        }
        if (M_tail > 0) {
            uint16_t* d_tail = static_cast<uint16_t*>(d_hidden_) + static_cast<size_t>(N) * D;
            l0_.h2d(d_tail, tail_rows.data(), tail_rows.size() * sizeof(uint16_t));
            l0_.sync();
        }
    }

    run_backbone_rows(nullptr, total_rows, &last_logits_);
    have_last_logits_ = true;
}

MiniCPMO55TalkerChunkResult MiniCPMO55Talker::generate_chunk(uint64_t& rng_state,
                                                             float temperature,
                                                             int max_codes,
                                                             int min_new_tokens,
                                                             bool force_no_stop) {
    MiniCPMO55TalkerChunkResult res;
    if (!have_last_logits_) {
        throw std::runtime_error("MiniCPMO55Talker::generate_chunk called before conditioning");
    }
    if (max_codes < 0) {
        throw std::invalid_argument("MiniCPMO55Talker::generate_chunk: max_codes must be >= 0");
    }
    const int D = cfg_.tts.hidden_size; // 768
    const int eos_id = cfg_.tts.num_audio_tokens - 1; // 6561
    const int max_draws = max_codes + 1;              // 26 draws for up to 25 codes
    const int effective_min_new = force_no_stop ? max_draws : std::max(0, min_new_tokens);

    std::vector<int32_t> chunk_history;
    chunk_history.reserve(static_cast<size_t>(max_codes));
    MiniCPMO55TalkerSampleParams sp;
    sp.temperature = temperature;
    sp.acoustic_vocab_size = cfg_.tts.num_audio_tokens;
    sp.acoustic_eos_id = eos_id;
    std::mt19937_64 rng(rng_state);

    // Match OpenBMB generate_chunk (modeling_minicpmo.py:2352-2379, 2440-2453):
    //   draw == 0 samples directly from the conditioning last_logits_ (no extra KV step);
    //   draw > 0 feeds prev_code into the backbone first (advancing KV by 1), then samples.
    //   The final (26th) draw is either EOS or discarded and is NEVER fed into KV, so
    //   KV advances by exactly L_cond + emitted_codes.
    int prev_code = -1;
    for (int draw = 0; draw < max_draws; ++draw) {
        if (draw > 0) {
            const uint16_t* emb_row = emb_code_host_.data() + static_cast<size_t>(prev_code) * D;
            run_backbone_rows(emb_row, 1, &last_logits_);
        }
        res.draws_performed = draw + 1;
        const int code = sample_talker_step(last_logits_.data(), chunk_history, draw, effective_min_new, sp, rng);
        if (code == eos_id) {
            res.reached_eos = true;
            break;
        }
        if (draw < max_codes) {
            res.audio_codes.push_back(code);
            chunk_history.push_back(code);
            prev_code = code;
        }
        // When draw == max_codes (26th draw, non-EOS), intentionally discard without feeding KV.
    }
    rng_state = rng();
    return res;
}

} // namespace xe2