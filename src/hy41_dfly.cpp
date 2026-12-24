// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "hy41_dfly.hpp"

#include "ts_mbu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace xe2 {

namespace {

static int argmax_f32_finite(const float* logits, int V) {
    int best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && v > best_v) {
            best_v = v;
            best = i;
        }
    }
    return best;
}

}  // namespace

Hy41DflyVerifyResult verify_hy41_dfly_block(const int* drafts,
                                            int n_drafts,
                                            const float* target_logits,
                                            int vocab_size,
                                            const SamplingParams& sp,
                                            Sampler& sampler,
                                            bool greedy,
                                            int emitted_so_far,
                                            int max_tokens,
                                            bool stop_on_eos,
                                            const std::set<int>& eos_ids) {
    Hy41DflyVerifyResult out;
    if (n_drafts < 0) n_drafts = 0;
    const bool is_greedy = greedy || (sp.temperature <= 0.0f);

    int n_acc = 0;
    int bonus = 0;
    bool rejected = false;
    for (int i = 0; i < n_drafts; ++i) {
        const float* row = target_logits + (size_t)i * (size_t)vocab_size;
        if (is_greedy && !sp.has_penalties() && sp.suppressed_token_id < 0) {
            const int tok = argmax_f32_finite(row, vocab_size);
            if (tok == drafts[i]) {
                ++n_acc;
            } else {
                bonus = tok;
                rejected = true;
                break;
            }
        } else {
            SamplingParams eff = sp;
            if (is_greedy) eff.temperature = 0.0f;
            int repl = 0;
            if (sampler.verify_draft_token(row, vocab_size, drafts[i], eff, repl)) {
                ++n_acc;
            } else {
                bonus = repl;
                rejected = true;
                break;
            }
        }
    }
    if (!rejected) {
        const float* bonus_row = target_logits + (size_t)n_drafts * (size_t)vocab_size;
        if (is_greedy && !sp.has_penalties() && sp.suppressed_token_id < 0) {
            bonus = argmax_f32_finite(bonus_row, vocab_size);
        } else {
            SamplingParams eff = sp;
            if (is_greedy) eff.temperature = 0.0f;
            bonus = sampler.sample_one(bonus_row, vocab_size, eff);
        }
    }

    const int raw_acc = n_acc;
    const int n_commit = clamp_spec_accepted_tokens(
        drafts, n_acc, bonus, emitted_so_far, max_tokens, stop_on_eos, eos_ids);

    out.accepted = n_acc;
    out.bonus = bonus;
    out.n_commit = n_commit;
    out.clamped = (n_acc != raw_acc) || (n_commit == 0);
    if (n_commit > 0) {
        out.emitted.reserve((size_t)n_acc + 1);
        for (int i = 0; i < n_acc; ++i) out.emitted.push_back(drafts[i]);
        out.emitted.push_back(bonus);
    }
    return out;
}

Hy41DflyDrafter::Hy41DflyDrafter(L0Runtime& l0,
                                 const Hy41Config& cfg,
                                 const SafetensorsStore& store,
                                 const std::string& kernel_dir,
                                 void* shared_embed_tokens,
                                 void* shared_lm_head_bf16,
                                 void* d_inv_freq_dsa,
                                 int max_seq)
    : l0_(l0),
      cfg_(cfg),
      max_seq_(max_seq),
      embed_tokens_(shared_embed_tokens),
      shared_lm_head_bf16_(shared_lm_head_bf16),
      d_inv_freq_dsa_(d_inv_freq_dsa) {
    if (!cfg_.dfly.enabled || cfg_.dfly.num_hidden_layers <= 0) {
        throw std::runtime_error("hy41_dfly: config does not enable DFly2.1 drafter");
    }
    if (cfg_.dfly.block_size < 2) {
        throw std::runtime_error("hy41_dfly: dfly_block_size must be >= 2");
    }
    if ((int)cfg_.dfly.target_kv_layers.size() != cfg_.dfly.num_hidden_layers) {
        throw std::runtime_error("hy41_dfly: target_kv_layers length mismatch (fail-closed)");
    }
    for (int tl : cfg_.dfly.target_kv_layers) {
        if (tl < 0 || tl >= cfg_.num_hidden_layers || cfg_.is_swa_layer[(size_t)tl]) {
            throw std::runtime_error("hy41_dfly: target_kv_layer " + std::to_string(tl) +
                                     " must be a valid target DSA layer (fail-closed)");
        }
    }
    if (!embed_tokens_ || !d_inv_freq_dsa_) {
        throw std::runtime_error("hy41_dfly: requires non-null embed_tokens and d_inv_freq_dsa");
    }

    load_kernels(kernel_dir);
    load_weights(store);
    alloc_scratch();
    ready_ = true;

    std::fprintf(stderr,
                 "[Hy4.1-DFly2.1] Ready: %d layers, K=%d (propose %d), fuse012=%d, logit_corr=%d (rank=%d, slots=%d), "
                 "own_fp8_lm_head=%d\n",
                 cfg_.dfly.num_hidden_layers, cfg_.dfly.block_size, num_draft_tokens(),
                 use_fuse012_ ? 1 : 0, cfg_.dfly.enable_logit_correction ? 1 : 0,
                 cfg_.dfly.logit_correction_rank, cfg_.dfly.logit_correction_num_slots,
                 dfly_lm_head_.w ? 1 : 0);
}

Hy41DflyDrafter::~Hy41DflyDrafter() {
    free_all();
}

void Hy41DflyDrafter::free_all() {
    l0_.sync();
    for (void* p : owned_dev_ptrs_) {
        if (p) l0_.free_device(p);
    }
    owned_dev_ptrs_.clear();
    ready_ = false;
}

void Hy41DflyDrafter::load_kernels(const std::string& kernel_dir) {
    mod_dfly_ = l0_.load_module(kernel_dir, "hy41_dfly_ops");
    mod_hy41_128_ = l0_.load_module(kernel_dir, "hy41_ops_decode128");
    mod_glm5_ = l0_.load_module(kernel_dir, "glm5_next_ops");
    mod_mg_ = l0_.load_module(kernel_dir, "muse_glimmer_ops");
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops");

    k_embed_block_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_embed_block_bf16");
    k_fuse012_prep_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_fuse012_prep_bf16");
    k_fuse012_apply_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_fuse012_apply_bf16");
    k_lc_prep_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_lc_prep_bf16");
    k_lc_gate_up_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_lc_gate_up_swiglu_bf16");
    k_lc_down_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_lc_down_bf16");
    k_lc_out_add_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_lc_out_add_f32");
    k_dfly_fp8_lm_head_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_fp8_lm_head_f32");

    k_rmsnorm_ = l0_.get_kernel(mod_hy41_128_, "hy41_rmsnorm_bf16");
    k_rope_ = l0_.get_kernel(mod_hy41_128_, "hy41_interleaved_rope_bf16");
    k_kv_store_ = l0_.get_kernel(mod_hy41_128_, "hy41_kv_rope_store_bf16");
    k_mla_absorb_q_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_absorb_q_bf16");
    k_mla_attn_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_attn_bf16");
    k_mla_out_gate_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_out_gate_bf16");
    k_fp8_linear_ = l0_.get_kernel(mod_hy41_128_, "hy41_fp8_b128_linear_bf16");
    k_fp8_xmx_ = l0_.get_kernel(mod_glm5_, "glm5_fp8w128_xmx_bf16");
    k_bf16_linear_ = l0_.get_kernel(mod_hy41_128_, "hy41_bf16_linear_bf16");
    k_bf16_xmx_ = l0_.get_kernel(mod_mg_, "mg_bf16_gemm_xmx_bf16");
    k_bf16_lm_head_ = l0_.get_kernel(mod_hy41_128_, "hy41_bf16_lm_head_f32");
    k_swiglu_ = l0_.get_kernel(mod_hy41_128_, "hy41_swiglu_bf16");
    k_add_bf16_ = l0_.get_kernel(mod_hy41_128_, "hy41_add_bf16");

    k_argmax_s1_ = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_ = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
}

void Hy41DflyDrafter::load_weights(const SafetensorsStore& store) {
    SafetensorsStore::H2DStream stream(l0_);

    auto alloc_dev = [&](size_t bytes) -> void* {
        void* p = l0_.alloc_device(std::max<size_t>(bytes, 64));
        owned_dev_ptrs_.push_back(p);
        return p;
    };
    auto upload_tensor = [&](const std::string& name, const char* want_dtype = nullptr) -> void* {
        const auto& tv = store.get(name);
        if (want_dtype && tv.dtype != want_dtype) {
            throw std::runtime_error("hy41_dfly: tensor " + name + " expected dtype " + want_dtype +
                                     " got " + tv.dtype);
        }
        void* p = alloc_dev(tv.nbytes);
        stream.upload(store, tv, p);
        return p;
    };
    auto load_linear = [&](const std::string& prefix, bool allow_fp8) -> Hy41DflyLinear {
        Hy41DflyLinear lin;
        const auto& wtv = store.get(prefix + ".weight");
        if (wtv.shape.size() != 2) {
            throw std::runtime_error("hy41_dfly: linear " + prefix + " must be 2D");
        }
        lin.N = (int)wtv.shape[0];
        lin.K = (int)wtv.shape[1];
        if (wtv.dtype == "F8_E4M3") {
            if (!allow_fp8) {
                throw std::runtime_error("hy41_dfly: unexpected FP8 weight at " + prefix);
            }
            lin.is_fp8 = true;
            lin.w = alloc_dev(wtv.nbytes);
            stream.upload(store, wtv, lin.w);
            const auto& stv = store.get(prefix + ".weight_scale");
            if (stv.dtype != "BF16") {
                throw std::runtime_error("hy41_dfly: expected BF16 weight_scale at " + prefix);
            }
            lin.scale = alloc_dev(stv.nbytes);
            stream.upload(store, stv, lin.scale);
            const size_t n_sc = stv.nbytes / sizeof(uint16_t);
            std::vector<uint16_t> bf_sc(n_sc);
            store.read_tensor(stv, bf_sc.data());
            std::vector<float> f32_sc(n_sc);
            for (size_t i = 0; i < n_sc; ++i) {
                uint32_t u = (uint32_t)bf_sc[i] << 16;
                std::memcpy(&f32_sc[i], &u, sizeof(float));
            }
            lin.scale_f32 = alloc_dev(n_sc * sizeof(float));
            l0_.h2d(lin.scale_f32, f32_sc.data(), n_sc * sizeof(float));
            l0_.sync();
        } else if (wtv.dtype == "BF16") {
            lin.is_fp8 = false;
            lin.w = alloc_dev(wtv.nbytes);
            stream.upload(store, wtv, lin.w);
        } else {
            throw std::runtime_error("hy41_dfly: unsupported dtype " + wtv.dtype + " at " + prefix);
        }
        return lin;
    };
    auto load_int4_g128 = [&](const std::string& prefix, int expect_n, int expect_k) -> Hy41DflyInt4Linear {
        Hy41DflyInt4Linear lin;
        const auto& ptv = store.get(prefix + ".weight_packed");
        const auto& stv = store.get(prefix + ".weight_scale");
        if (ptv.dtype != "I32" || stv.dtype != "BF16") {
            throw std::runtime_error("hy41_dfly: INT4 g128 linear " + prefix + " must be I32 packed + BF16 scale");
        }
        if (ptv.shape.size() != 2 || stv.shape.size() != 2) {
            throw std::runtime_error("hy41_dfly: INT4 g128 linear " + prefix + " must be 2D");
        }
        lin.N = (int)ptv.shape[0];
        lin.K = (int)ptv.shape[1] * 8;
        if (lin.N != expect_n || lin.K != expect_k || (lin.K & 127) != 0) {
            throw std::runtime_error("hy41_dfly: INT4 g128 shape mismatch at " + prefix);
        }
        if ((int)stv.shape[0] != lin.N || (int)stv.shape[1] != (lin.K / 128)) {
            throw std::runtime_error("hy41_dfly: INT4 g128 scale shape mismatch at " + prefix);
        }
        lin.w_packed = alloc_dev(ptv.nbytes);
        lin.w_scale = alloc_dev(stv.nbytes);
        stream.upload(store, ptv, lin.w_packed);
        stream.upload(store, stv, lin.w_scale);
        return lin;
    };

    const std::string root = "model.dfly_layers.";
    d_dummy_ = alloc_dev(256);

    // 1. mtp_fusion (fuse012)
    fuse_enorm_ = upload_tensor(root + "mtp_fusion.enorm.weight", "BF16");
    fuse_hnorm_ = upload_tensor(root + "mtp_fusion.hnorm.weight", "BF16");
    fuse_eh_proj_ = load_linear(root + "mtp_fusion.eh_proj", false);
    fuse_gate0_ = upload_tensor(root + "mtp_fusion.gate", "BF16");
    const bool has_g1 = store.has(root + "mtp_fusion.gate1");
    const bool has_g2 = store.has(root + "mtp_fusion.gate2");
    if (has_g1 != has_g2) {
        throw std::runtime_error("hy41_dfly: inconsistent fuse012 gate1/gate2 tensors (fail-closed)");
    }
    if (has_g1) {
        use_fuse012_ = true;
        fuse_gate1_ = upload_tensor(root + "mtp_fusion.gate1", "BF16");
        fuse_gate2_ = upload_tensor(root + "mtp_fusion.gate2", "BF16");
    }

    // 2. 5 DFly decoder layers
    const int n_layers = cfg_.dfly.num_hidden_layers;
    layers_.resize((size_t)n_layers);
    has_post_proj_norm_ = store.has(root + "0.self_attn.post_proj_norm.weight");
    for (int i = 0; i < n_layers; ++i) {
        auto& lw = layers_[(size_t)i];
        lw.layer_idx = i;
        lw.target_kv_layer = cfg_.dfly.target_kv_layers[(size_t)i];
        const std::string p = root + std::to_string(i);

        lw.input_layernorm = upload_tensor(p + ".input_layernorm.weight", "BF16");
        lw.post_attention_layernorm = upload_tensor(p + ".post_attention_layernorm.weight", "BF16");
        const bool lp_norm = store.has(p + ".self_attn.post_proj_norm.weight");
        if (lp_norm != has_post_proj_norm_) {
            throw std::runtime_error("hy41_dfly: inconsistent post_proj_norm across DFly layers");
        }
        if (has_post_proj_norm_) {
            lw.post_proj_norm = upload_tensor(p + ".self_attn.post_proj_norm.weight", "BF16");
        }

        lw.q_a_proj = load_linear(p + ".self_attn.q_a_proj", false);
        lw.q_a_layernorm = upload_tensor(p + ".self_attn.q_a_layernorm.weight", "BF16");
        lw.q_b_proj = load_linear(p + ".self_attn.q_b_proj", true);
        lw.kv_a_proj_with_mqa = load_linear(p + ".self_attn.kv_a_proj_with_mqa", false);
        lw.kv_a_layernorm = upload_tensor(p + ".self_attn.kv_a_layernorm.weight", "BF16");
        lw.kv_b_weight = upload_tensor(p + ".self_attn.kv_b_proj.weight", "BF16");
        lw.linear_gate = load_linear(p + ".self_attn.linear_gate", true);
        lw.o_proj = load_linear(p + ".self_attn.o_proj", true);

        // DFly learnable_sink_param is stored as BF16 [32] in Hy4.1-flash-INT4 (target uses F32);
        // promote to F32 on load so hy41_mla_attn_bf16 consumes it identically.
        const auto& sink_tv = store.get(p + ".self_attn.learnable_sink_param");
        if (sink_tv.dtype == "F32") {
            lw.learnable_sink = alloc_dev(sink_tv.nbytes);
            stream.upload(store, sink_tv, lw.learnable_sink);
        } else if (sink_tv.dtype == "BF16") {
            const size_t n_h = sink_tv.nbytes / sizeof(uint16_t);
            std::vector<uint16_t> bf(n_h);
            store.read_tensor(sink_tv, bf.data());
            std::vector<float> f32(n_h);
            for (size_t k = 0; k < n_h; ++k) {
                uint32_t u = (uint32_t)bf[k] << 16;
                std::memcpy(&f32[k], &u, sizeof(float));
            }
            lw.learnable_sink = alloc_dev(n_h * sizeof(float));
            l0_.h2d(lw.learnable_sink, f32.data(), n_h * sizeof(float));
            l0_.sync();
        } else {
            throw std::runtime_error("hy41_dfly: unsupported learnable_sink_param dtype " + sink_tv.dtype);
        }

        lw.mlp_gate = load_linear(p + ".mlp.gate_proj", true);
        lw.mlp_up = load_linear(p + ".mlp.up_proj", true);
        lw.mlp_down = load_linear(p + ".mlp.down_proj", true);
    }

    // 3. Final norm + optional private FP8 lm_head
    final_norm_ = upload_tensor(root + "final_norm.weight", "BF16");
    if (cfg_.dfly.has_own_lm_head && store.has(root + "lm_head.weight")) {
        dfly_lm_head_ = load_linear(root + "lm_head", true);
    } else if (!shared_lm_head_bf16_) {
        throw std::runtime_error("hy41_dfly: neither own lm_head nor shared target lm_head available");
    }

    // 4. Optional INT4 g128 logit_correction
    if (cfg_.dfly.enable_logit_correction) {
        const std::string lc = root + "logit_correction.";
        const int H = cfg_.hidden_size;
        const int lc_inter = cfg_.dfly.logit_correction_intermediate_size;
        const int lc_rank = cfg_.dfly.logit_correction_rank;
        const int V = cfg_.vocab_size;

        lc_hidden_norm_ = upload_tensor(lc + "hidden_norm.weight", "BF16");
        lc_embed_norm_ = upload_tensor(lc + "embed_norm.weight", "BF16");
        lc_gate_proj_ = load_int4_g128(lc + "gate_proj", lc_inter, 2 * H);
        lc_up_proj_ = load_int4_g128(lc + "up_proj", lc_inter, 2 * H);
        lc_down_proj_ = load_int4_g128(lc + "down_proj", lc_rank, lc_inter);
        lc_out_proj_ = load_int4_g128(lc + "out_proj", V, lc_rank);
        lc_slot_scale_ = upload_tensor(lc + "slot_scale", "BF16");
    }
    l0_.sync();
}

void Hy41DflyDrafter::alloc_scratch() {
    auto alloc_dev = [&](size_t bytes) -> void* {
        void* p = l0_.alloc_device(std::max<size_t>(bytes, 64));
        owned_dev_ptrs_.push_back(p);
        return p;
    };
    const int B = cfg_.dfly.block_size;
    const int H = cfg_.hidden_size;
    const int n_heads = cfg_.num_attention_heads;
    const int dfly_inter = cfg_.dfly.intermediate_size;

    d_block_ids_ = alloc_dev((size_t)B * sizeof(int32_t));
    d_draft_ids_ = alloc_dev((size_t)B * sizeof(int32_t));
    d_hidden_ = alloc_dev((size_t)B * (size_t)H * sizeof(uint16_t));
    d_norm_ = alloc_dev((size_t)B * (size_t)H * sizeof(uint16_t));
    d_fuse_cat_ = alloc_dev((size_t)(2 * H) * sizeof(uint16_t));
    d_fuse_out_ = alloc_dev((size_t)H * sizeof(uint16_t));

    d_q_a_ = alloc_dev((size_t)B * (size_t)cfg_.q_lora_rank * sizeof(uint16_t));
    d_q_a_norm_ = alloc_dev((size_t)B * (size_t)cfg_.q_lora_rank * sizeof(uint16_t));
    d_q_b_ = alloc_dev((size_t)B * (size_t)n_heads * (size_t)cfg_.qk_head_dim() * sizeof(uint16_t));
    d_q_full_ = alloc_dev((size_t)B * (size_t)n_heads * (size_t)cfg_.kv_latent_dim() * sizeof(uint16_t));
    d_kv_a_ = alloc_dev((size_t)B * (size_t)cfg_.kv_latent_dim() * sizeof(uint16_t));
    d_kv_norm_ = alloc_dev((size_t)B * (size_t)cfg_.kv_lora_rank * sizeof(uint16_t));
    d_attn_gate_ = alloc_dev((size_t)B * (size_t)n_heads * (size_t)cfg_.v_head_dim * sizeof(uint16_t));
    d_attn_latent_ = alloc_dev((size_t)B * (size_t)n_heads * (size_t)cfg_.kv_lora_rank * sizeof(uint16_t));
    d_attn_out_ = alloc_dev((size_t)B * (size_t)n_heads * (size_t)cfg_.v_head_dim * sizeof(uint16_t));
    d_sub_out_ = alloc_dev((size_t)B * (size_t)H * sizeof(uint16_t));
    d_sub_norm_ = alloc_dev((size_t)B * (size_t)H * sizeof(uint16_t));

    d_mlp_g_ = alloc_dev((size_t)B * (size_t)dfly_inter * sizeof(uint16_t));
    d_mlp_u_ = alloc_dev((size_t)B * (size_t)dfly_inter * sizeof(uint16_t));
    d_mlp_act_ = alloc_dev((size_t)B * (size_t)dfly_inter * sizeof(uint16_t));

    d_idx_table_ = alloc_dev((size_t)B * (size_t)cfg_.dfly.target_index_topk * sizeof(int32_t));
    d_idx_lens_ = alloc_dev((size_t)B * sizeof(int32_t));

    const int n_slots = std::max(1, B - 1);
    d_base_logits_ = alloc_dev((size_t)n_slots * (size_t)cfg_.vocab_size * sizeof(float));
    d_step_logits_ = alloc_dev((size_t)cfg_.vocab_size * sizeof(float));

    d_lc_cat_ = alloc_dev((size_t)(2 * H) * sizeof(uint16_t));
    d_lc_act_ = alloc_dev((size_t)cfg_.dfly.logit_correction_intermediate_size * sizeof(uint16_t));
    d_lc_low_ = alloc_dev((size_t)cfg_.dfly.logit_correction_rank * sizeof(uint16_t));

    d_wg_max_val_ = alloc_dev(4096 * sizeof(float));
    d_wg_max_idx_ = alloc_dev(4096 * sizeof(int32_t));

    h_block_ids_.resize((size_t)B);
    h_idx_table_.resize((size_t)B * (size_t)cfg_.dfly.target_index_topk);
    h_idx_lens_.resize((size_t)B);
}

void Hy41DflyDrafter::launch_linear(const Hy41DflyLinear& lin, void* x, void* y, int M) {
    if (lin.is_fp8) {
        if (M >= 4 && lin.scale_f32) {
            const uint32_t gx = (uint32_t)((lin.N + 63) / 64);
            const uint32_t gy = (uint32_t)((M + 31) / 32);
            const int out_f32 = 0;
            l0_.launch(k_fp8_xmx_, gx, gy, 1, 128, 1, 1,
                       x, lin.w, lin.scale_f32, y, M, lin.N, lin.K, out_f32);
        } else {
            const uint32_t gx = (uint32_t)((lin.N + 7) / 8);
            l0_.launch(k_fp8_linear_, gx, (uint32_t)M, 1, 128, 1, 1,
                       x, lin.w, lin.scale, y, M, lin.N, lin.K);
        }
    } else {
        if (M >= 4) {
            const uint32_t gx = (uint32_t)((lin.N + 63) / 64);
            const uint32_t gy = (uint32_t)((M + 31) / 32);
            l0_.launch(k_bf16_xmx_, gx, gy, 1, 64, 1, 1,
                       x, lin.w, y, M, lin.K, lin.N);
        } else {
            const uint32_t gx = (uint32_t)((lin.N + 7) / 8);
            const int has_b = 0;
            l0_.launch(k_bf16_linear_, gx, (uint32_t)M, 1, 128, 1, 1,
                       x, lin.w, d_dummy_, y, M, lin.N, lin.K, has_b);
        }
    }
    static const bool ts_on = env_flag_on("XE_SERVE_TS_PROFILE");
    if (ts_on) {
        (void)ts_projection_name(0, lin.is_fp8 ? "hy41_dfly_fp8" : "hy41_dfly_bf16");
    }
}

void Hy41DflyDrafter::run_layer(int layer_idx, int B, int pos, void* target_kv_cache, int use_indices) {
    const auto& lw = layers_[(size_t)layer_idx];
    const int H = cfg_.hidden_size;
    const int n_heads = cfg_.num_attention_heads;
    const int qk_dim = cfg_.qk_head_dim();
    const int kv_dim = cfg_.kv_latent_dim();
    const float eps = cfg_.dfly.rms_norm_eps;

    // 1. Attention sub-layer: input_layernorm -> Gated Absorbed MLA (reusing target DSA KV cache)
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
               d_hidden_, lw.input_layernorm, d_norm_, H, H, H, eps);

    launch_linear(lw.q_a_proj, d_norm_, d_q_a_, B);
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
               d_q_a_, lw.q_a_layernorm, d_q_a_norm_, cfg_.q_lora_rank, cfg_.q_lora_rank, cfg_.q_lora_rank, eps);
    launch_linear(lw.q_b_proj, d_q_a_norm_, d_q_b_, B);
    {
        const int half_r = cfg_.qk_rope_head_dim / 2;
        const int total = B * n_heads * half_r;
        l0_.launch(k_rope_, (uint32_t)((total + 127) / 128), 1, 1, 128, 1, 1,
                   d_q_b_, d_inv_freq_dsa_, pos, B, n_heads, qk_dim, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim);
    }

    // Write draft block's KV latent into target DSA layer's KV cache at [pos .. pos + B - 1]
    // (subsequent target verification overwrites these exact slots cleanly).
    launch_linear(lw.kv_a_proj_with_mqa, d_norm_, d_kv_a_, B);
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
               d_kv_a_, lw.kv_a_layernorm, d_kv_norm_, cfg_.kv_lora_rank, kv_dim, cfg_.kv_lora_rank, eps);
    {
        const int ring_cap = 0;  // target DSA KV cache is linear [0 .. max_seq)
        const int total = B * kv_dim;
        l0_.launch(k_kv_store_, (uint32_t)((total + 127) / 128), 1, 1, 128, 1, 1,
                   d_kv_norm_, d_kv_a_, d_inv_freq_dsa_, target_kv_cache, pos, B,
                   cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, ring_cap);
    }

    launch_linear(lw.linear_gate, d_norm_, d_attn_gate_, B);
    l0_.launch(k_mla_absorb_q_, (uint32_t)((kv_dim + 127) / 128), (uint32_t)(B * n_heads), 1, 128, 1, 1,
               d_q_b_, lw.kv_b_weight, d_q_full_, B, n_heads,
               cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);

    const float attn_scale = 1.0f / std::sqrt((float)qk_dim);
    l0_.launch(k_mla_attn_, (uint32_t)(B * n_heads), 1, 1, 128, 1, 1,
               d_q_full_, target_kv_cache, lw.learnable_sink, d_idx_table_, d_idx_lens_, d_attn_latent_,
               pos, B, n_heads, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
               0, cfg_.sliding_window, use_indices, cfg_.dfly.target_index_topk, attn_scale);

    l0_.launch(k_mla_out_gate_, (uint32_t)((cfg_.v_head_dim + 7) / 8), (uint32_t)(B * n_heads), 1, 128, 1, 1,
               d_attn_latent_, lw.kv_b_weight, d_attn_gate_, d_attn_out_,
               B, n_heads, cfg_.qk_nope_head_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);
    launch_linear(lw.o_proj, d_attn_out_, d_sub_out_, B);

    void* attn_res = d_sub_out_;
    if (lw.post_proj_norm) {
        l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
                   d_sub_out_, lw.post_proj_norm, d_sub_norm_, H, H, H, eps);
        attn_res = d_sub_norm_;
    }
    const int bh = B * H;
    l0_.launch(k_add_bf16_, (uint32_t)((bh + 127) / 128), 1, 1, 128, 1, 1,
               d_hidden_, attn_res, d_hidden_, bh);

    // 2. Dense FP8 SwiGLU MLP sub-layer (inter = 9216, plain unclamped SwiGLU)
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
               d_hidden_, lw.post_attention_layernorm, d_norm_, H, H, H, eps);
    launch_linear(lw.mlp_gate, d_norm_, d_mlp_g_, B);
    launch_linear(lw.mlp_up, d_norm_, d_mlp_u_, B);
    const int bi = B * cfg_.dfly.intermediate_size;
    l0_.launch(k_swiglu_, (uint32_t)((bi + 127) / 128), 1, 1, 128, 1, 1,
               d_mlp_g_, d_mlp_u_, d_mlp_act_, bi);
    launch_linear(lw.mlp_down, d_mlp_act_, d_sub_out_, B);
    l0_.launch(k_add_bf16_, (uint32_t)((bh + 127) / 128), 1, 1, 128, 1, 1,
               d_hidden_, d_sub_out_, d_hidden_, bh);
}

std::vector<int32_t> Hy41DflyDrafter::propose(int32_t anchor_tok,
                                              void* target_hidden_dev,
                                              const std::vector<void*>& target_kv_caches,
                                              int pos,
                                              const std::vector<const int32_t*>& target_idx_tables,
                                              const std::vector<int>& target_idx_lens) {
    if (!ready_) throw std::runtime_error("hy41_dfly: drafter not initialized");
    if ((int)target_kv_caches.size() != cfg_.dfly.num_hidden_layers) {
        throw std::runtime_error("hy41_dfly: target_kv_caches count must match dfly_num_hidden_layers");
    }
    const int avail = max_seq_ - pos;
    const int B = std::min(cfg_.dfly.block_size, avail);
    if (B < 2) return {};
    const int n_drafts = B - 1;
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    const float eps = cfg_.dfly.rms_norm_eps;

    // 1. Build block_ids = [anchor_tok, mask_tok, ..., mask_tok] and embed into d_hidden_ [B, H]
    h_block_ids_[0] = anchor_tok;
    for (int i = 1; i < B; ++i) h_block_ids_[(size_t)i] = cfg_.dfly.mask_token_id;
    l0_.h2d(d_block_ids_, h_block_ids_.data(), (size_t)B * sizeof(int32_t));
    l0_.sync();  // DMA safety before kernel read

    const int bh = B * H;
    l0_.launch(k_embed_block_, (uint32_t)((bh + 127) / 128), 1, 1, 128, 1, 1,
               d_block_ids_, embed_tokens_, d_hidden_, H, B);

    // 2. mtp_fusion (fuse012): fuse anchor embedding + target_hidden into slots 0, 1, 2
    l0_.launch(k_fuse012_prep_, 2, 1, 1, 128, 1, 1,
               d_hidden_, target_hidden_dev, fuse_enorm_, fuse_hnorm_, d_fuse_cat_, H, eps);
    launch_linear(fuse_eh_proj_, d_fuse_cat_, d_fuse_out_, 1);
    l0_.launch(k_fuse012_apply_, (uint32_t)((H + 127) / 128), 1, 1, 128, 1, 1,
               d_hidden_, d_fuse_out_, fuse_gate0_,
               use_fuse012_ ? fuse_gate1_ : d_dummy_,
               use_fuse012_ ? fuse_gate2_ : d_dummy_,
               H, B, use_fuse012_ ? 1 : 0);

    // 3. Run the 5 DFly layers reusing target DSA KV caches of layers [25, 29, 33, 37, 41] (causal: dfly_attn_causal=true).
    const bool have_sparse = (pos + B > cfg_.dfly.target_index_topk) &&
                             ((int)target_idx_tables.size() == cfg_.dfly.num_hidden_layers) &&
                             ((int)target_idx_lens.size() == cfg_.dfly.num_hidden_layers);
    const int topk_w = cfg_.dfly.target_index_topk;
    for (int i = 0; i < cfg_.dfly.num_hidden_layers; ++i) {
        int use_idx = 0;
        if (have_sparse && target_idx_tables[(size_t)i] && target_idx_lens[(size_t)i] > 0) {
            use_idx = 1;
            const int base_len = std::min(target_idx_lens[(size_t)i], std::max(0, topk_w - B));
            const int32_t* src = target_idx_tables[(size_t)i];
            for (int r = 0; r < B; ++r) {
                int32_t* dst = h_idx_table_.data() + (size_t)r * (size_t)topk_w;
                std::memcpy(dst, src, (size_t)base_len * sizeof(int32_t));
                int out_n = base_len;
                for (int k = 0; k <= r && out_n < topk_w; ++k) dst[out_n++] = pos + k;
                h_idx_lens_[(size_t)r] = out_n;
            }
            l0_.h2d(d_idx_table_, h_idx_table_.data(), (size_t)(B * topk_w) * sizeof(int32_t));
            l0_.h2d(d_idx_lens_, h_idx_lens_.data(), (size_t)B * sizeof(int32_t));
            l0_.sync();
        }
        run_layer(i, B, pos, target_kv_caches[(size_t)i], use_idx);
    }

    // 4. Final RMSNorm over all B rows -> d_norm_ [B, H]
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
               d_hidden_, final_norm_, d_norm_, H, H, H, eps);

    // 5. Batched lm_head over draft slots (dfly_sample_from_anchor=true -> rows 0 .. n_drafts-1;
    //    false -> rows 1 .. B-1) -> d_base_logits_ [n_drafts, V] FP32.
    const int row_base = cfg_.dfly.sample_from_anchor ? 0 : 1;
    void* draft_hidden_base = (uint16_t*)d_norm_ + (size_t)row_base * (size_t)H;
    if (dfly_lm_head_.w) {
        if (dfly_lm_head_.is_fp8 && n_drafts >= 4 && dfly_lm_head_.scale_f32) {
            const uint32_t gx = (uint32_t)((V + 63) / 64);
            const uint32_t gy = (uint32_t)((n_drafts + 31) / 32);
            const int out_f32 = 1;
            l0_.launch(k_fp8_xmx_, gx, gy, 1, 128, 1, 1,
                       draft_hidden_base, dfly_lm_head_.w, dfly_lm_head_.scale_f32, d_base_logits_,
                       n_drafts, V, H, out_f32);
        } else if (dfly_lm_head_.is_fp8) {
            const uint32_t gx = (uint32_t)((V + 7) / 8);
            l0_.launch(k_dfly_fp8_lm_head_, gx, (uint32_t)n_drafts, 1, 128, 1, 1,
                       draft_hidden_base, dfly_lm_head_.w, dfly_lm_head_.scale, d_base_logits_,
                       n_drafts, V, H);
        } else {
            const uint32_t gx = (uint32_t)((V + 7) / 8);
            l0_.launch(k_bf16_lm_head_, gx, (uint32_t)n_drafts, 1, 128, 1, 1,
                       draft_hidden_base, dfly_lm_head_.w, d_base_logits_, n_drafts, V, H);
        }
    } else {
        const uint32_t gx = (uint32_t)((V + 7) / 8);
        l0_.launch(k_bf16_lm_head_, gx, (uint32_t)n_drafts, 1, 128, 1, 1,
                   draft_hidden_base, shared_lm_head_bf16_, d_base_logits_, n_drafts, V, H);
    }

    // 6. Sequential 7-step INT4 g128 logit_correction + GPU argmax chain (ZERO host syncs between steps!)
    const int n_wg = (V + 1023) / 1024;
    const int lc_inter = cfg_.dfly.logit_correction_intermediate_size;
    const int lc_rank = cfg_.dfly.logit_correction_rank;
    const bool use_lc = cfg_.dfly.enable_logit_correction && (lc_out_proj_.w_packed != nullptr);

    for (int s = 0; s < n_drafts; ++s) {
        void* base_row = (float*)d_base_logits_ + (size_t)s * (size_t)V;
        void* logits_for_argmax = base_row;
        // When sample_from_anchor=true, row 0 (anchor) already embeds anchor_tok + mtp_fusion and
        // predicts draft[0] directly from base_logits[0]; logit_correction slot (s - 1) refines
        // mask rows s >= 1 using the embedding of draft[s - 1].
        const int lc_slot = cfg_.dfly.sample_from_anchor ? (s - 1) : s;
        if (use_lc && lc_slot >= 0 && lc_slot < cfg_.dfly.logit_correction_num_slots) {
            void* h_row = (uint16_t*)d_norm_ + (size_t)(s + row_base) * (size_t)H;
            void* prev_ptr = (s == 0) ? d_block_ids_ : ((int32_t*)d_draft_ids_ + (s - 1));
            l0_.launch(k_lc_prep_, 2, 1, 1, 128, 1, 1,
                       h_row, prev_ptr, embed_tokens_, lc_hidden_norm_, lc_embed_norm_, d_lc_cat_, H, eps);
            l0_.launch(k_lc_gate_up_, (uint32_t)((lc_inter + 7) / 8), 1, 1, 128, 1, 1,
                       d_lc_cat_, lc_gate_proj_.w_packed, lc_gate_proj_.w_scale,
                       lc_up_proj_.w_packed, lc_up_proj_.w_scale, d_lc_act_, lc_inter, 2 * H);
            l0_.launch(k_lc_down_, (uint32_t)((lc_rank + 7) / 8), 1, 1, 128, 1, 1,
                       d_lc_act_, lc_down_proj_.w_packed, lc_down_proj_.w_scale, d_lc_low_, lc_rank, lc_inter);
            l0_.launch(k_lc_out_add_, (uint32_t)((V + 7) / 8), 1, 1, 128, 1, 1,
                       d_lc_low_, lc_out_proj_.w_packed, lc_out_proj_.w_scale, lc_slot_scale_,
                       base_row, d_step_logits_, lc_slot, V, lc_rank);
            logits_for_argmax = d_step_logits_;
        }
        void* dst_tok = (int32_t*)d_draft_ids_ + s;
        l0_.launch(k_argmax_s1_, (uint32_t)n_wg, 1, 1, 256, 1, 1,
                   logits_for_argmax, d_wg_max_val_, d_wg_max_idx_, V, n_wg);
        l0_.launch(k_argmax_s2_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, dst_tok, n_wg);
    }

    // 7. Single 28-byte D2H readback of all proposed draft token IDs
    std::vector<int32_t> drafts((size_t)n_drafts);
    l0_.d2h(drafts.data(), d_draft_ids_, (size_t)n_drafts * sizeof(int32_t));
    l0_.sync();
    return drafts;
}

}  // namespace xe2
