// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "hy41_model.hpp"

#include "host_pin_budget.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unistd.h>

namespace xe2 {

namespace {

static std::vector<float> make_inv_freq(int rope_dim, double theta) {
    const int half = rope_dim / 2;
    std::vector<float> inv((size_t)half);
    for (int i = 0; i < half; ++i) {
        inv[(size_t)i] = (float)(1.0 / std::pow(theta, (double)(2 * i) / (double)rope_dim));
    }
    return inv;
}

static size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

}  // namespace

Hy41Engine::Hy41Engine(L0Runtime& l0, const std::string& model_dir, const std::string& kernel_dir,
                       const Hy41Options& opt)
    : l0_(l0), opt_(opt) {
    cfg_ = Hy41Config::from_file(model_dir + "/config.json");
    max_seq_ = std::min(opt_.max_seq > 0 ? opt_.max_seq : 32768, cfg_.max_position_embeddings);
    max_chunk_ = std::max(1, std::min(opt_.prefill_chunk > 0 ? opt_.prefill_chunk : 128, max_seq_));
    layer_start_ = std::max(0, opt_.layer_start);
    layer_end_ = (opt_.layer_end > 0) ? std::min(opt_.layer_end, cfg_.num_hidden_layers) : cfg_.num_hidden_layers;
    if (layer_start_ >= layer_end_) {
        throw std::runtime_error("hy_v4_flash: empty pipeline stage range");
    }

    load_kernels(kernel_dir);

    SafetensorsStore store;
    store.open_dir(model_dir);

    load_weights(store);
    init_moe_tiers(store);
    alloc_scratch();

    std::fprintf(stderr,
                 "[Hy4.1] Stage [%d..%d) ready: max_seq=%d vram_expert_slots=%d host_expert_slots=%d\n",
                 layer_start_, layer_end_, max_seq_, vram_slots_,
                 host_lru_ ? host_lru_->slots() : 0);
}

Hy41Engine::~Hy41Engine() {
    free_all();
}

void Hy41Engine::free_all() {
    l0_.sync();
    for (void* p : owned_dev_ptrs_) {
        if (p) l0_.free_device(p);
    }
    owned_dev_ptrs_.clear();
    if (d_expert_slab_) {
        l0_.free_device(d_expert_slab_);
        d_expert_slab_ = nullptr;
    }
    for (void* hc : host_chunks_) {
        if (hc) l0_.free_host(hc);
    }
    host_chunks_.clear();
    if (h_staging_expert_) {
        l0_.free_host(h_staging_expert_);
        h_staging_expert_ = nullptr;
    }
    if (h_tok_ids_) {
        l0_.free_host(h_tok_ids_);
        h_tok_ids_ = nullptr;
    }
    for (int fd : shard_fds_buf_) if (fd >= 0) ::close(fd);
    for (int fd : shard_fds_dir_) if (fd >= 0) ::close(fd);
    shard_fds_buf_.clear();
    shard_fds_dir_.clear();
}

void Hy41Engine::load_kernels(const std::string& kernel_dir) {
    mod_hy41_ = l0_.load_module(kernel_dir, "hy41_ops");
    mod_hy41_128_ = l0_.load_module(kernel_dir, "hy41_ops_decode128");
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops");
    mod_glm5_ = l0_.load_module(kernel_dir, "glm5_next_ops");
    mod_mg_ = l0_.load_module(kernel_dir, "muse_glimmer_ops");

    // 128-GRF lean module for decode-hot kernels
    k_embed_ = l0_.get_kernel(mod_hy41_128_, "hy41_embed_replicate_bf16");
    k_rmsnorm_ = l0_.get_kernel(mod_hy41_128_, "hy41_rmsnorm_bf16");
    k_ihc_collapse_ = l0_.get_kernel(mod_hy41_128_, "hy41_ihc_collapse_bf16");
    k_ihc_expand_ = l0_.get_kernel(mod_hy41_128_, "hy41_ihc_expand_bf16");
    k_ihc_head_ = l0_.get_kernel(mod_hy41_128_, "hy41_ihc_head_bf16");
    k_rope_ = l0_.get_kernel(mod_hy41_128_, "hy41_interleaved_rope_bf16");
    k_kv_store_ = l0_.get_kernel(mod_hy41_128_, "hy41_kv_rope_store_bf16");
    k_mla_absorb_q_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_absorb_q_bf16");
    k_mla_attn_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_attn_bf16");
    k_mla_out_gate_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_out_gate_bf16");
    k_idx_pool_ = l0_.get_kernel(mod_hy41_, "hy41_idx_pool_groups_bf16");
    k_idx_score_ = l0_.get_kernel(mod_hy41_128_, "hy41_idx_score_groups_f32");
    k_fp8_linear_ = l0_.get_kernel(mod_hy41_128_, "hy41_fp8_b128_linear_bf16");
    k_fp8_xmx_ = l0_.get_kernel(mod_glm5_, "glm5_fp8w128_xmx_bf16");
    k_bf16_linear_ = l0_.get_kernel(mod_hy41_128_, "hy41_bf16_linear_bf16");
    k_bf16_xmx_ = l0_.get_kernel(mod_mg_, "mg_bf16_gemm_xmx_bf16");
    k_lm_head_ = l0_.get_kernel(mod_hy41_128_, "hy41_bf16_lm_head_f32");
    k_swiglu_ = l0_.get_kernel(mod_hy41_128_, "hy41_swiglu_bf16");
    k_router_topk_ = l0_.get_kernel(mod_hy41_128_, "hy41_router_sigmoid_topk_f32");
    k_moe_gate_up_ = l0_.get_kernel(mod_hy41_128_, "hy41_int4_g128_moe_gate_up_swiglu_bf16");
    k_moe_down_ = l0_.get_kernel(mod_hy41_128_, "hy41_int4_g128_moe_down_accum_f32");
    k_moe_xmx_gate_up_ = l0_.get_kernel(mod_hy41_, "hy41_int4_g128_xmx_gate_up_swiglu_bf16");
    k_moe_xmx_down_ = l0_.get_kernel(mod_hy41_, "hy41_int4_g128_xmx_down_scatter_f32");
    k_zero_f32_ = l0_.get_kernel(mod_hy41_128_, "hy41_zero_f32");
    k_engram_hnorm_ = l0_.get_kernel(mod_hy41_128_, "hy41_engram_head_rmsnorm_bf16");
    k_engram_gate_add_ = l0_.get_kernel(mod_hy41_128_, "hy41_engram_gate_add_bf16");
    k_add_bf16_ = l0_.get_kernel(mod_hy41_128_, "hy41_add_bf16");
    k_f32_to_bf16_ = l0_.get_kernel(mod_hy41_128_, "hy41_f32_to_bf16");

    k_argmax_s1_ = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_ = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_ = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_ = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");
}

void Hy41Engine::load_weights(const SafetensorsStore& store) {
    SafetensorsStore::H2DStream stream(l0_);

    auto alloc_dev = [&](size_t bytes) -> void* {
        void* p = l0_.alloc_device(std::max<size_t>(bytes, 64));
        owned_dev_ptrs_.push_back(p);
        return p;
    };
    auto upload_tensor = [&](const std::string& name, const char* want_dtype = nullptr) -> void* {
        const auto& tv = store.get(name);
        if (want_dtype && tv.dtype != want_dtype) {
            throw std::runtime_error("hy_v4_flash: tensor " + name + " expected dtype " + want_dtype +
                                     " got " + tv.dtype);
        }
        void* p = alloc_dev(tv.nbytes);
        stream.upload(store, tv, p);
        return p;
    };
    auto load_linear = [&](const std::string& prefix, bool allow_fp8, bool load_bias = false) -> Hy41Linear {
        Hy41Linear lin;
        const auto& wtv = store.get(prefix + ".weight");
        if (wtv.shape.size() != 2) throw std::runtime_error("hy_v4_flash: linear " + prefix + " must be 2D");
        lin.N = (int)wtv.shape[0];
        lin.K = (int)wtv.shape[1];
        if (wtv.dtype == "F8_E4M3") {
            if (!allow_fp8) throw std::runtime_error("hy_v4_flash: unexpected FP8 weight at " + prefix);
            lin.is_fp8 = true;
            lin.w = alloc_dev(wtv.nbytes);
            stream.upload(store, wtv, lin.w);
            const auto& stv = store.get(prefix + ".weight_scale");
            if (stv.dtype != "BF16") throw std::runtime_error("hy_v4_flash: expected BF16 scale at " + prefix);
            lin.scale = alloc_dev(stv.nbytes);
            stream.upload(store, stv, lin.scale);
            // Convert tiny BF16 [ceil(N/128), ceil(K/128)] block scales to FP32 for Xe2 XMX DPAS prefill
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
            throw std::runtime_error("hy_v4_flash: unsupported weight dtype " + wtv.dtype + " at " + prefix);
        }
        if (load_bias && store.has(prefix + ".bias")) {
            lin.bias = upload_tensor(prefix + ".bias", "BF16");
        }
        return lin;
    };

    if (is_first_stage()) {
        embed_tokens_ = upload_tensor("model.embed_tokens.weight", "BF16");
    }
    if (is_last_stage()) {
        hc_head_.fn = upload_tensor("model.hc_head.hc_head_fn", "F32");
        hc_head_.base = upload_tensor("model.hc_head.hc_head_base", "F32");
        hc_head_.scale = upload_tensor("model.hc_head.hc_head_scale", "F32");
        final_norm_ = upload_tensor("model.norm.weight", "BF16");
        lm_head_ = upload_tensor("lm_head.weight", "BF16");
    }
    d_dummy_ = alloc_dev(256);

    auto inv_dsa = make_inv_freq(cfg_.qk_rope_head_dim, cfg_.rope_theta_dsa);
    auto inv_swa = make_inv_freq(cfg_.qk_rope_head_dim, cfg_.rope_theta_swa);
    d_inv_freq_dsa_ = alloc_dev(inv_dsa.size() * sizeof(float));
    d_inv_freq_swa_ = alloc_dev(inv_swa.size() * sizeof(float));
    l0_.h2d(d_inv_freq_dsa_, inv_dsa.data(), inv_dsa.size() * sizeof(float));
    l0_.h2d(d_inv_freq_swa_, inv_swa.data(), inv_swa.size() * sizeof(float));
    l0_.sync();

    std::vector<std::vector<int32_t>> engram_luts(cfg_.engram_layer_indices.size());
    layers_.resize((size_t)cfg_.num_hidden_layers);

    for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
        Hy41LayerWeights& lw = layers_[(size_t)L];
        lw.layer_idx = L;
        lw.is_swa = cfg_.is_swa_layer[(size_t)L];
        lw.is_moe = cfg_.is_moe_layer[(size_t)L];
        lw.engram_idx = cfg_.engram_index(L);

        const std::string p = "model.layers." + std::to_string(L);
        if (lw.engram_idx >= 0 && !opt_.disable_engram) {
            // Read lookup_table for every Engram layer so Hy41EngramHash indices align across stages
            const auto& lut_tv = store.get(p + ".engram_layer.lookup_table");
            std::vector<int32_t> lut(lut_tv.nbytes / sizeof(int32_t));
            store.read_tensor(lut_tv, lut.data());
            engram_luts[(size_t)lw.engram_idx] = std::move(lut);
        }
        if (L < layer_start_ || L >= layer_end_) continue;
        lw.hc_attn.fn = upload_tensor(p + ".hc_attn_layer.hc_pre.hc_fn", "F32");
        lw.hc_attn.base = upload_tensor(p + ".hc_attn_layer.hc_pre.hc_base", "F32");
        lw.hc_attn.scale = upload_tensor(p + ".hc_attn_layer.hc_pre.hc_scale", "F32");
        lw.hc_mlp.fn = upload_tensor(p + ".hc_mlp_layer.hc_pre.hc_fn", "F32");
        lw.hc_mlp.base = upload_tensor(p + ".hc_mlp_layer.hc_pre.hc_base", "F32");
        lw.hc_mlp.scale = upload_tensor(p + ".hc_mlp_layer.hc_pre.hc_scale", "F32");

        lw.input_layernorm = upload_tensor(p + ".input_layernorm.weight", "BF16");
        lw.post_proj_norm = upload_tensor(p + ".self_attn.post_proj_norm.weight", "BF16");
        lw.post_attention_layernorm = upload_tensor(p + ".post_attention_layernorm.weight", "BF16");
        lw.post_mlp_norm = upload_tensor(
            lw.is_moe ? (p + ".mlp.combine_output_norm.weight") : (p + ".mlp.post_fc2_norm.weight"), "BF16");

        const bool fp8_ok = cfg_.attn_linear_is_fp8(L);
        lw.q_a_proj = load_linear(p + ".self_attn.q_a_proj", false);
        lw.q_a_layernorm = upload_tensor(p + ".self_attn.q_a_layernorm.weight", "BF16");
        lw.q_b_proj = load_linear(p + ".self_attn.q_b_proj", fp8_ok);
        lw.kv_a_proj_with_mqa = load_linear(p + ".self_attn.kv_a_proj_with_mqa", false);
        lw.kv_a_layernorm = upload_tensor(p + ".self_attn.kv_a_layernorm.weight", "BF16");
        lw.kv_b_weight = upload_tensor(p + ".self_attn.kv_b_proj.weight", "BF16");
        lw.linear_gate = load_linear(p + ".self_attn.linear_gate", fp8_ok);
        lw.o_proj = load_linear(p + ".self_attn.o_proj", fp8_ok);
        lw.learnable_sink = upload_tensor(p + ".self_attn.learnable_sink_param", "F32");

        const int kv_cap = lw.is_swa ? cfg_.sliding_window : max_seq_;
        lw.kv_cache = alloc_dev((size_t)kv_cap * (size_t)cfg_.kv_latent_dim() * sizeof(uint16_t));

        if (!lw.is_swa) {
            const std::string ip = p + ".self_attn.compressed_indexer";
            lw.indexer.query_proj = load_linear(ip + ".query_projection", false);
            lw.indexer.head_w_proj = load_linear(ip + ".head_weight_projection", false);
            lw.indexer.token_key_proj = load_linear(ip + ".token_key_projection", false);
            lw.indexer.token_key_norm = upload_tensor(ip + ".token_key_norm.weight", "BF16");
            lw.indexer.key_val_proj = upload_tensor(ip + ".key_value_projection.weight", "F32");
            lw.indexer.key_gate_proj = upload_tensor(ip + ".key_gate_projection.weight", "F32");
            lw.indexer.key_norm = upload_tensor(ip + ".key_norm.weight", "F32");
            lw.indexer.intra_group_ape = upload_tensor(ip + ".intra_group_ape", "F32");
            lw.indexer.token_keys_cache = alloc_dev((size_t)max_seq_ * (size_t)cfg_.index_head_dim * sizeof(uint16_t));
            lw.indexer.group_keys_cache =
                alloc_dev((size_t)(max_seq_ / cfg_.index_kpool + 1) * (size_t)cfg_.index_head_dim * sizeof(uint16_t));
        }

        if (lw.engram_idx >= 0 && !opt_.disable_engram) {
            const std::string ep = p + ".engram_layer";
            const int n_heads = (cfg_.engram_max_ngram_size - 1) * cfg_.engram_n_head_per_ngram;
            const int hdim = cfg_.engram_n_embed_per_ngram / cfg_.engram_n_head_per_ngram;

            // Stack per-head lookup_per_head_norms [16, 96] BF16
            std::vector<uint16_t> stacked_hn((size_t)n_heads * (size_t)hdim);
            for (int h = 0; h < n_heads; ++h) {
                store.read_tensor(store.get(ep + ".lookup_per_head_norms." + std::to_string(h) + ".weight"),
                                  stacked_hn.data() + (size_t)h * (size_t)hdim);
            }
            lw.engram.lookup_per_head_norms = alloc_dev(stacked_hn.size() * sizeof(uint16_t));
            l0_.h2d(lw.engram.lookup_per_head_norms, stacked_hn.data(), stacked_hn.size() * sizeof(uint16_t));
            l0_.sync();

            lw.engram.value_proj = load_linear(ep + ".value_proj", false, true);
            std::vector<uint16_t> st_nk((size_t)cfg_.hc_mult * (size_t)cfg_.hidden_size);
            std::vector<uint16_t> st_nq((size_t)cfg_.hc_mult * (size_t)cfg_.hidden_size);
            std::vector<uint16_t> st_hs((size_t)cfg_.hc_mult * (size_t)cfg_.hidden_size);
            for (int s = 0; s < cfg_.hc_mult; ++s) {
                lw.engram.key_projs[(size_t)s] = load_linear(ep + ".key_projs." + std::to_string(s), false, true);
                store.read_tensor(store.get(ep + ".norm_key." + std::to_string(s) + ".weight"),
                                  st_nk.data() + (size_t)s * (size_t)cfg_.hidden_size);
                store.read_tensor(store.get(ep + ".norm_query." + std::to_string(s) + ".weight"),
                                  st_nq.data() + (size_t)s * (size_t)cfg_.hidden_size);
                store.read_tensor(store.get(ep + ".unified_per_hc_scales." + std::to_string(s)),
                                  st_hs.data() + (size_t)s * (size_t)cfg_.hidden_size);
            }
            lw.engram.norm_key = alloc_dev(st_nk.size() * sizeof(uint16_t));
            lw.engram.norm_query = alloc_dev(st_nq.size() * sizeof(uint16_t));
            lw.engram.hc_scales = alloc_dev(st_hs.size() * sizeof(uint16_t));
            l0_.h2d(lw.engram.norm_key, st_nk.data(), st_nk.size() * sizeof(uint16_t));
            l0_.h2d(lw.engram.norm_query, st_nq.data(), st_nq.size() * sizeof(uint16_t));
            l0_.h2d(lw.engram.hc_scales, st_hs.data(), st_hs.size() * sizeof(uint16_t));
            lw.engram.pre_gamma = upload_tensor(ep + ".unified_pre_gamma", "BF16");
            l0_.sync();
        }

        if (!lw.is_moe) {
            lw.dense_gate = load_linear(p + ".mlp.gate_proj", false);
            lw.dense_up = load_linear(p + ".mlp.up_proj", false);
            lw.dense_down = load_linear(p + ".mlp.down_proj", false);
        } else {
            lw.router_w = upload_tensor(p + ".mlp.gate.weight", "BF16");
            lw.router_bias = upload_tensor(p + ".mlp.gate.e_score_correction_bias", "F32");
            lw.routed_down_proj = load_linear(p + ".mlp.routed_expert_down_proj", false);
            lw.routed_up_proj = load_linear(p + ".mlp.routed_expert_up_proj", false);
            lw.shared_gate = load_linear(p + ".mlp.shared_experts.gate_proj", false);
            lw.shared_up = load_linear(p + ".mlp.shared_experts.up_proj", false);
            lw.shared_down = load_linear(p + ".mlp.shared_experts.down_proj", false);
        }
    }

    if (!cfg_.engram_layer_indices.empty() && !opt_.disable_engram) {
        engram_hash_.init_from_config(cfg_, engram_luts);
        engram_store_ = std::make_unique<Hy41EngramStore>(store, cfg_, opt_.engram_cache_rows);
    }
}

void Hy41Engine::init_moe_tiers(const SafetensorsStore& store) {
    int n_moe_stage = 0;
    for (int L = layer_start_; L < layer_end_; ++L) {
        if (layers_[(size_t)L].is_moe) ++n_moe_stage;
    }
    if (n_moe_stage == 0) return;

    const int E = cfg_.n_routed_experts;
    const int inter = cfg_.moe_intermediate_size;
    const int latent = cfg_.routed_expert_hidden_size;

    // 4 tensors per INT4 g128 expert
    expert_bytes_[0] = (size_t)(2 * inter) * (size_t)(latent / 8) * sizeof(uint32_t);
    expert_bytes_[1] = (size_t)(2 * inter) * (size_t)(latent / 128) * sizeof(uint16_t);
    expert_bytes_[2] = (size_t)latent * (size_t)(inter / 8) * sizeof(uint32_t);
    expert_bytes_[3] = (size_t)latent * (size_t)(inter / 128) * sizeof(uint16_t);

    size_t cur = 0;
    for (int t = 0; t < 4; ++t) {
        expert_off_[t] = cur;
        cur = align_up_sz(cur + expert_bytes_[t], 256);
    }
    expert_slot_bytes_ = align_up_sz(cur, 4096);

    // Record cold file coordinates for every MoE layer
    static const char* kSuffix[4] = {
        ".mlp.experts.gate_up_proj_packed",
        ".mlp.experts.gate_up_proj_scale",
        ".mlp.experts.down_proj_packed",
        ".mlp.experts.down_proj_scale",
    };
    const size_t n_files = store.num_files();
    shard_fds_buf_.assign(n_files, -1);
    shard_fds_dir_.assign(n_files, -1);
    shard_align_.assign(n_files, 4096);

    disk_bounce_raw_.resize(expert_bytes_[0] + 8192);
    uintptr_t bp = (uintptr_t)disk_bounce_raw_.data();
    disk_bounce_ = (uint8_t*)((bp + 4095) & ~(uintptr_t)4095);

    auto open_shard = [&](uint32_t fidx) {
        if (shard_fds_buf_[fidx] >= 0) return;
        const std::string& path = store.file_path(fidx);
        shard_fds_buf_[fidx] = ::open(path.c_str(), O_RDONLY);
        if (shard_fds_buf_[fidx] < 0) throw std::runtime_error("hy_v4_flash: cannot open shard " + path);
        int fd_d = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd_d >= 0) {
            if (::pread(fd_d, disk_bounce_, 4096, 0) >= 0) {
                shard_fds_dir_[fidx] = fd_d;
                shard_align_[fidx] = 4096;
            } else {
                ::close(fd_d);
            }
        }
    };

    for (int L = layer_start_; L < layer_end_; ++L) {
        auto& lw = layers_[(size_t)L];
        if (!lw.is_moe) continue;
        const std::string p = "model.layers." + std::to_string(L);
        for (int t = 0; t < 4; ++t) {
            const auto& tv = store.get(p + kSuffix[t]);
            if (tv.nbytes != (size_t)E * expert_bytes_[t]) {
                throw std::runtime_error("hy_v4_flash: expert tensor size mismatch on " + p + kSuffix[t]);
            }
            lw.cold_rows[t] = MoeColdRow{tv.file_idx, tv.file_off, expert_bytes_[t]};
            open_shard(tv.file_idx);
        }
    }

    const int total_experts = n_moe_stage * E;
    // Plan VRAM expert pool (leave >= 1.5 GiB headroom for scratch + runtime)
    if (opt_.expert_vram_slots > 0) {
        vram_slots_ = std::min(opt_.expert_vram_slots, total_experts);
    } else {
        const uint64_t total_vram = l0_.total_vram_bytes_;
        const uint64_t used_vram = l0_.alloc_device_bytes_.load();
        const uint64_t headroom = 1536ull << 20;
        const uint64_t avail = (total_vram > used_vram + headroom) ? (total_vram - used_vram - headroom) : (256ull << 20);
        vram_slots_ = (int)std::min<uint64_t>((uint64_t)total_experts, std::max<uint64_t>(64, avail / expert_slot_bytes_));
    }
    d_expert_slab_ = l0_.alloc_device((size_t)vram_slots_ * expert_slot_bytes_, 4096);
    vram_lru_ = std::make_unique<MoeHostTier>(total_experts, vram_slots_);

    h_staging_expert_ = l0_.alloc_host(expert_slot_bytes_, 4096);

    // Tier-2 pinned host RAM cache (chunked <= 2 GiB per alloc_host call!)
    const int missing_experts = std::max(0, total_experts - vram_slots_);
    if (missing_experts > 0 && opt_.moe_host_gb != 0.0) {
        double host_gb = opt_.moe_host_gb;
        if (host_gb < 0.0) {
            const double miss_gb = (double)missing_experts * (double)expert_slot_bytes_ / (1024.0 * 1024.0 * 1024.0);
            host_gb = std::min(miss_gb, 32.0);
        }
        const uint64_t req_bytes = (uint64_t)(host_gb * 1024.0 * 1024.0 * 1024.0);
        const int want_slots = (int)std::min<uint64_t>((uint64_t)missing_experts, req_bytes / expert_slot_bytes_);
        if (want_slots > 0) {
            constexpr size_t kMaxChunkBytes = 2000ull << 20;  // <= 2 GiB per alloc_host (L0 driver law)
            slots_per_host_chunk_ = std::max(1, (int)(kMaxChunkBytes / expert_slot_bytes_));
            int rem = want_slots;
            int allocated = 0;
            while (rem > 0) {
                const int take = std::min(rem, slots_per_host_chunk_);
                try {
                    void* ch = l0_.alloc_host((size_t)take * expert_slot_bytes_, 4096);
                    host_chunks_.push_back(ch);
                    allocated += take;
                    rem -= take;
                } catch (...) {
                    break;
                }
            }
            if (allocated > 0) {
                host_lru_ = std::make_unique<MoeHostTier>(total_experts, allocated);
            }
        }
    }
}

void Hy41Engine::alloc_scratch() {
    auto alloc_dev = [&](size_t bytes) -> void* {
        void* p = l0_.alloc_device(std::max<size_t>(bytes, 64));
        owned_dev_ptrs_.push_back(p);
        return p;
    };
    const int M = max_chunk_;
    const int H = cfg_.hidden_size;
    const int max_heads = std::max(cfg_.num_attention_heads, cfg_.swa_num_attention_heads);

    h_tok_ids_ = l0_.alloc_host((size_t)std::max(max_seq_, M) * sizeof(int32_t), 64);
    d_tok_ids_ = alloc_dev((size_t)std::max(max_seq_, M) * sizeof(int32_t));

    d_streams_ = alloc_dev((size_t)M * (size_t)cfg_.hc_mult * (size_t)H * sizeof(uint16_t));
    d_post_ = alloc_dev((size_t)M * (size_t)cfg_.hc_mult * sizeof(float));
    d_collapsed_ = alloc_dev((size_t)M * (size_t)H * sizeof(uint16_t));
    d_norm_ = alloc_dev((size_t)M * (size_t)H * sizeof(uint16_t));
    d_q_a_ = alloc_dev((size_t)M * (size_t)cfg_.q_lora_rank * sizeof(uint16_t));
    d_q_a_norm_ = alloc_dev((size_t)M * (size_t)cfg_.q_lora_rank * sizeof(uint16_t));
    d_q_b_ = alloc_dev((size_t)M * (size_t)max_heads * (size_t)cfg_.qk_head_dim() * sizeof(uint16_t));
    d_q_full_ = alloc_dev((size_t)M * (size_t)max_heads * (size_t)cfg_.kv_latent_dim() * sizeof(uint16_t));
    d_kv_a_ = alloc_dev((size_t)M * (size_t)cfg_.kv_latent_dim() * sizeof(uint16_t));
    d_kv_norm_ = alloc_dev((size_t)M * (size_t)cfg_.kv_lora_rank * sizeof(uint16_t));
    d_attn_gate_ = alloc_dev((size_t)M * (size_t)max_heads * (size_t)cfg_.v_head_dim * sizeof(uint16_t));
    d_attn_latent_ = alloc_dev((size_t)M * (size_t)max_heads * (size_t)cfg_.kv_lora_rank * sizeof(uint16_t));
    d_attn_out_ = alloc_dev((size_t)M * (size_t)max_heads * (size_t)cfg_.v_head_dim * sizeof(uint16_t));
    d_sub_out_ = alloc_dev((size_t)M * (size_t)H * sizeof(uint16_t));
    d_sub_norm_ = alloc_dev((size_t)M * (size_t)H * sizeof(uint16_t));

    d_idx_q_ = alloc_dev((size_t)M * (size_t)cfg_.index_n_heads * (size_t)cfg_.index_head_dim * sizeof(uint16_t));
    d_idx_hw_ = alloc_dev((size_t)M * (size_t)cfg_.index_n_heads * sizeof(uint16_t));
    d_idx_tk_ = alloc_dev((size_t)M * (size_t)cfg_.index_head_dim * sizeof(uint16_t));
    d_idx_scores_ = alloc_dev((size_t)M * (size_t)(max_seq_ / cfg_.index_kpool + 1) * sizeof(float));
    d_idx_table_ = alloc_dev((size_t)M * (size_t)cfg_.index_topk * sizeof(int32_t));
    d_idx_lens_ = alloc_dev((size_t)M * sizeof(int32_t));

    d_dense_g_ = alloc_dev((size_t)M * (size_t)cfg_.intermediate_size * sizeof(uint16_t));
    d_dense_u_ = alloc_dev((size_t)M * (size_t)cfg_.intermediate_size * sizeof(uint16_t));
    d_dense_act_ = alloc_dev((size_t)M * (size_t)cfg_.intermediate_size * sizeof(uint16_t));

    d_moe_latent_in_ = alloc_dev((size_t)M * (size_t)cfg_.routed_expert_hidden_size * sizeof(uint16_t));
    d_moe_expert_h_ = alloc_dev((size_t)M * (size_t)cfg_.moe_intermediate_size * sizeof(uint16_t));
    d_moe_latent_acc_ = alloc_dev((size_t)M * (size_t)cfg_.routed_expert_hidden_size * sizeof(float));
    d_moe_latent_out_ = alloc_dev((size_t)M * (size_t)cfg_.routed_expert_hidden_size * sizeof(uint16_t));
    d_moe_routed_ = alloc_dev((size_t)M * (size_t)H * sizeof(uint16_t));
    d_moe_topk_ids_ = alloc_dev((size_t)M * (size_t)cfg_.num_experts_per_tok * sizeof(int32_t));
    d_moe_topk_w_ = alloc_dev((size_t)M * (size_t)cfg_.num_experts_per_tok * sizeof(float));
    d_moe_grp_tids_ = alloc_dev((size_t)M * (size_t)cfg_.num_experts_per_tok * sizeof(int32_t));
    d_moe_grp_tw_ = alloc_dev((size_t)M * (size_t)cfg_.num_experts_per_tok * sizeof(float));

    const int engram_dim = (cfg_.engram_max_ngram_size - 1) * cfg_.engram_n_embed_per_ngram;
    d_engram_raw_ = alloc_dev((size_t)M * (size_t)engram_dim * sizeof(uint16_t));
    d_engram_norm_ = alloc_dev((size_t)M * (size_t)engram_dim * sizeof(uint16_t));
    d_engram_k_ = alloc_dev((size_t)M * (size_t)cfg_.hc_mult * (size_t)H * sizeof(uint16_t));
    d_engram_v_ = alloc_dev((size_t)M * (size_t)H * sizeof(uint16_t));
    d_engram_mask_ = alloc_dev((size_t)M * sizeof(int32_t));

    d_logits_ = alloc_dev((size_t)cfg_.vocab_size * sizeof(float));
    d_wg_max_val_ = alloc_dev(4096 * sizeof(float));
    d_wg_max_idx_ = alloc_dev(4096 * sizeof(int32_t));
    d_out_tok_ = alloc_dev(sizeof(int32_t));
    d_topk_val_ = alloc_dev(4096 * 64 * sizeof(float));
    d_topk_idx_ = alloc_dev(4096 * 64 * sizeof(int32_t));

    h_topk_ids_.resize((size_t)M * (size_t)cfg_.num_experts_per_tok);
    h_topk_w_.resize((size_t)M * (size_t)cfg_.num_experts_per_tok);
    h_engram_buf_.resize((size_t)M * (size_t)engram_dim);
    h_engram_mask_.resize((size_t)M);
}

void Hy41Engine::reset() {
    pos_ = 0;
    engram_hash_.reset_history();
    for (auto& lw : layers_) {
        lw.indexer.pooled_groups = 0;
    }
}

void Hy41Engine::launch_linear(const Hy41Linear& lin, void* x, void* y, int M) {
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
        if (M >= 4 && !lin.bias) {
            const uint32_t gx = (uint32_t)((lin.N + 63) / 64);
            const uint32_t gy = (uint32_t)((M + 31) / 32);
            l0_.launch(k_bf16_xmx_, gx, gy, 1, 64, 1, 1,
                       x, lin.w, y, M, lin.K, lin.N);
        } else {
            const uint32_t gx = (uint32_t)((lin.N + 7) / 8);
            void* bptr = lin.bias ? lin.bias : d_dummy_;
            const int has_b = lin.bias ? 1 : 0;
            l0_.launch(k_bf16_linear_, gx, (uint32_t)M, 1, 128, 1, 1,
                       x, lin.w, bptr, y, M, lin.N, lin.K, has_b);
        }
    }
    static const bool ts_on = env_flag_on("XE_SERVE_TS_PROFILE");
    if (ts_on) {
        (void)ts_projection_name(0, lin.is_fp8 ? "hy41_fp8" : "hy41_bf16");
    }
}

void Hy41Engine::read_expert_from_disk(int moe_layer_idx, int expert_id, uint8_t* dst_base) {
    // Map stage-local moe_layer_idx -> actual layer_idx in [layer_start_, layer_end_)
    int L = -1;
    int seen = 0;
    for (int i = layer_start_; i < layer_end_; ++i) {
        if (layers_[(size_t)i].is_moe) {
            if (seen == moe_layer_idx) { L = i; break; }
            ++seen;
        }
    }
    const auto& lw = layers_.at((size_t)L);
    for (int t = 0; t < 4; ++t) {
        const auto& cr = lw.cold_rows[t];
        const uint64_t off = cr.base_off + (uint64_t)expert_id * (uint64_t)cr.per_expert;
        uint8_t* dst = dst_base + expert_off_[t];
        const int fd_dir = shard_fds_dir_[cr.file_idx];
        if (fd_dir >= 0) {
            const size_t align = shard_align_[cr.file_idx];
            const uint64_t a = off & ~(uint64_t)(align - 1);
            const size_t skew = (size_t)(off - a);
            const size_t len = align_up_sz(skew + cr.per_expert, align);
            if (len <= expert_bytes_[0] + 4096) {
                const ssize_t r = ::pread(fd_dir, disk_bounce_, len, (off_t)a);
                if (r >= (ssize_t)(skew + cr.per_expert)) {
                    std::memcpy(dst, disk_bounce_ + skew, cr.per_expert);
                    continue;
                }
            }
        }
        const ssize_t r = ::pread(shard_fds_buf_[cr.file_idx], dst, cr.per_expert, (off_t)off);
        if (r != (ssize_t)cr.per_expert) {
            throw std::runtime_error("hy_v4_flash: short pread on routed expert");
        }
    }
    ++moe_nvme_reads_;
}

int Hy41Engine::ensure_expert_in_vram(int moe_layer_idx, int expert_id, uint64_t epoch) {
    const int key = moe_layer_idx * cfg_.n_routed_experts + expert_id;
    int vslot = vram_lru_->lookup(key);
    if (vslot >= 0) {
        vram_lru_->touch(vslot);
        vram_lru_->pin(vslot, epoch);
        ++moe_vram_hits_;
        return vslot;
    }

    // Evict a victim from VRAM
    int evicted_key = -1;
    vslot = vram_lru_->take_victim_lfu(epoch, 8, &evicted_key);
    uint8_t* dst_dev = (uint8_t*)d_expert_slab_ + (size_t)vslot * expert_slot_bytes_;

    // Check Tier-2 pinned Host RAM
    if (host_lru_) {
        int hslot = host_lru_->lookup(key);
        if (hslot >= 0) {
            host_lru_->touch(hslot);
            host_lru_->pin(hslot, epoch);
            const int ch = hslot / slots_per_host_chunk_;
            const int local = hslot % slots_per_host_chunk_;
            const uint8_t* src_host = (const uint8_t*)host_chunks_[(size_t)ch] + (size_t)local * expert_slot_bytes_;
            l0_.h2d(dst_dev, src_host, expert_slot_bytes_);
            vram_lru_->assign(vslot, key);
            vram_lru_->pin(vslot, epoch);
            ++moe_ram_hits_;
            return vslot;
        }
        // Read from NVMe directly into a Tier-2 pinned host slot, then H2D to VRAM
        int hev = -1;
        hslot = host_lru_->take_victim_lfu(epoch, 8, &hev);
        const int ch = hslot / slots_per_host_chunk_;
        const int local = hslot % slots_per_host_chunk_;
        uint8_t* host_ptr = (uint8_t*)host_chunks_[(size_t)ch] + (size_t)local * expert_slot_bytes_;
        read_expert_from_disk(moe_layer_idx, expert_id, host_ptr);
        host_lru_->assign(hslot, key);
        host_lru_->pin(hslot, epoch);
        l0_.h2d(dst_dev, host_ptr, expert_slot_bytes_);
        vram_lru_->assign(vslot, key);
        vram_lru_->pin(vslot, epoch);
        return vslot;
    }

    // No host tier: read into staging pinned buffer, H2D, and sync so staging can be reused safely
    read_expert_from_disk(moe_layer_idx, expert_id, (uint8_t*)h_staging_expert_);
    l0_.h2d(dst_dev, h_staging_expert_, expert_slot_bytes_);
    l0_.sync();
    vram_lru_->assign(vslot, key);
    vram_lru_->pin(vslot, epoch);
    return vslot;
}

void Hy41Engine::run_engram(int layer_idx, int M, const int32_t* tok_ids, const int64_t* engram_rows) {
    const auto& lw = layers_[(size_t)layer_idx];
    if (lw.engram_idx < 0 || !engram_store_) return;

    const int n_heads = (cfg_.engram_max_ngram_size - 1) * cfg_.engram_n_head_per_ngram;
    const int hdim = cfg_.engram_n_embed_per_ngram / cfg_.engram_n_head_per_ngram;
    const int n_el = engram_hash_.n_layers;
    const int el = lw.engram_idx;

    for (int t = 0; t < M; ++t) {
        const int64_t* rptr = engram_rows + ((size_t)t * (size_t)n_el + (size_t)el) * (size_t)n_heads;
        engram_store_->fetch_rows(el, rptr, n_heads, h_engram_buf_.data() + (size_t)t * (size_t)(n_heads * hdim));
        h_engram_mask_[(size_t)t] = (tok_ids[t] != cfg_.engram_pad_id && tok_ids[t] != cfg_.image_token_id) ? 1 : 0;
    }

    l0_.h2d(d_engram_raw_, h_engram_buf_.data(), (size_t)M * (size_t)(n_heads * hdim) * sizeof(uint16_t));
    l0_.h2d(d_engram_mask_, h_engram_mask_.data(), (size_t)M * sizeof(int32_t));
    l0_.sync();  // host vectors outlive DMA

    const int total_mh = M * n_heads;
    l0_.launch(k_engram_hnorm_, (uint32_t)((total_mh + 7) / 8), 1, 1, 128, 1, 1,
               d_engram_raw_, lw.engram.lookup_per_head_norms, d_engram_norm_, M, n_heads, hdim);

    launch_linear(lw.engram.value_proj, d_engram_norm_, d_engram_v_, M);
    for (int s = 0; s < cfg_.hc_mult; ++s) {
        // Compute key_projs[s] into d_engram_k_ (interleaved per-stream if M == 1; for M > 1 write into d_sub_out_ and copy)
        if (M == 1) {
            void* k_dst = (uint16_t*)d_engram_k_ + (size_t)s * (size_t)cfg_.hidden_size;
            launch_linear(lw.engram.key_projs[(size_t)s], d_engram_norm_, k_dst, 1);
        } else {
            launch_linear(lw.engram.key_projs[(size_t)s], d_engram_norm_, d_sub_out_, M);
            for (int t = 0; t < M; ++t) {
                void* src = (uint16_t*)d_sub_out_ + (size_t)t * (size_t)cfg_.hidden_size;
                void* dst = (uint16_t*)d_engram_k_ + ((size_t)t * (size_t)cfg_.hc_mult + (size_t)s) * (size_t)cfg_.hidden_size;
                l0_.d2d(dst, src, (size_t)cfg_.hidden_size * sizeof(uint16_t));
            }
        }
    }

    l0_.launch(k_engram_gate_add_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_engram_k_, d_engram_v_, lw.engram.norm_key, lw.engram.norm_query,
               lw.engram.pre_gamma, lw.engram.hc_scales, d_engram_mask_, d_streams_,
               cfg_.hidden_size, cfg_.hc_mult);
}

void Hy41Engine::run_attention(int layer_idx, int M, int start_pos) {
    auto& lw = layers_[(size_t)layer_idx];
    const int n_heads = cfg_.attention_heads(layer_idx);
    const int qk_dim = cfg_.qk_head_dim();
    const int kv_dim = cfg_.kv_latent_dim();
    void* inv_freq = lw.is_swa ? d_inv_freq_swa_ : d_inv_freq_dsa_;

    // 1. Q low-rank -> norm -> Q up-proj -> interleaved RoPE
    launch_linear(lw.q_a_proj, d_norm_, d_q_a_, M);
    l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_q_a_, lw.q_a_layernorm, d_q_a_norm_, cfg_.q_lora_rank, cfg_.q_lora_rank, cfg_.q_lora_rank,
               cfg_.rms_norm_eps);
    launch_linear(lw.q_b_proj, d_q_a_norm_, d_q_b_, M);
    {
        const int half_r = cfg_.qk_rope_head_dim / 2;
        const int total = M * n_heads * half_r;
        l0_.launch(k_rope_, (uint32_t)((total + 127) / 128), 1, 1, 128, 1, 1,
                   d_q_b_, inv_freq, start_pos, M, n_heads, qk_dim, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim);
    }

    // 2. KV latent + k_rot -> norm latent -> rotate k_rot & store in KV cache
    launch_linear(lw.kv_a_proj_with_mqa, d_norm_, d_kv_a_, M);
    l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_kv_a_, lw.kv_a_layernorm, d_kv_norm_, cfg_.kv_lora_rank, kv_dim, cfg_.kv_lora_rank,
               cfg_.rms_norm_eps);
    {
        const int ring_cap = lw.is_swa ? cfg_.sliding_window : 0;
        const int total = M * kv_dim;
        l0_.launch(k_kv_store_, (uint32_t)((total + 127) / 128), 1, 1, 128, 1, 1,
                   d_kv_norm_, d_kv_a_, inv_freq, lw.kv_cache, start_pos, M,
                   cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, ring_cap);
    }

    // 3. Output gate = linear_gate(x)
    launch_linear(lw.linear_gate, d_norm_, d_attn_gate_, M);

    // 4. Absorb W_k into Q -> q_full [M, n_heads, 576]
    l0_.launch(k_mla_absorb_q_, (uint32_t)((kv_dim + 15) / 16), (uint32_t)(M * n_heads), 1, 16, 1, 1,
               d_q_b_, lw.kv_b_weight, d_q_full_, M, n_heads,
               cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);

    // 5. Compressed Indexer for DSA layers (always maintain token_keys & group_keys; select when end_pos > index_topk)
    int use_indices = 0;
    if (!lw.is_swa) {
        auto& ix = lw.indexer;
        launch_linear(ix.token_key_proj, d_norm_, d_idx_tk_, M);
        void* tk_dst = (uint16_t*)ix.token_keys_cache + (size_t)start_pos * (size_t)cfg_.index_head_dim;
        l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
                   d_idx_tk_, ix.token_key_norm, tk_dst, cfg_.index_head_dim, cfg_.index_head_dim,
                   cfg_.index_head_dim, cfg_.rms_norm_eps);

        const int total_complete_groups = (start_pos + M) / cfg_.index_kpool;
        if (total_complete_groups > ix.pooled_groups) {
            const int new_g = total_complete_groups - ix.pooled_groups;
            l0_.launch(k_idx_pool_, (uint32_t)new_g, 1, 1, 128, 1, 1,
                       ix.token_keys_cache, ix.key_val_proj, ix.key_gate_proj, ix.intra_group_ape,
                       ix.key_norm, d_inv_freq_dsa_, ix.group_keys_cache,
                       ix.pooled_groups, cfg_.index_kpool, cfg_.index_head_dim, cfg_.qk_rope_head_dim,
                       cfg_.rms_norm_eps);
            ix.pooled_groups = total_complete_groups;
        }

        if (start_pos + M > cfg_.index_topk) {
            use_indices = 1;
            launch_linear(ix.query_proj, d_q_a_norm_, d_idx_q_, M);
            const int nope_i = cfg_.index_head_dim - cfg_.qk_rope_head_dim;
            const int half_r = cfg_.qk_rope_head_dim / 2;
            const int tot_r = M * cfg_.index_n_heads * half_r;
            l0_.launch(k_rope_, (uint32_t)((tot_r + 127) / 128), 1, 1, 128, 1, 1,
                       d_idx_q_, d_inv_freq_dsa_, start_pos, M, cfg_.index_n_heads,
                       cfg_.index_head_dim, nope_i, cfg_.qk_rope_head_dim);
            launch_linear(ix.head_w_proj, d_norm_, d_idx_hw_, M);

            const int visible_groups = std::max(1, (start_pos + M - 1) / cfg_.index_kpool);
            l0_.launch(k_idx_score_, (uint32_t)((visible_groups + 15) / 16), (uint32_t)M, 1, 16, 1, 1,
                       d_idx_q_, d_idx_hw_, ix.group_keys_cache, d_idx_scores_,
                       start_pos, M, visible_groups, cfg_.index_kpool, cfg_.index_n_heads, cfg_.index_head_dim);

            // Deterministic tie-broken top-(group_topk - 1) groups + own group on host (exact reference order)
            h_idx_scores_.resize((size_t)M * (size_t)visible_groups);
            h_idx_table_.assign((size_t)M * (size_t)cfg_.index_topk, -1);
            h_idx_lens_.resize((size_t)M);
            l0_.d2h(h_idx_scores_.data(), d_idx_scores_, h_idx_scores_.size() * sizeof(float));
            l0_.sync();

            const int recall = cfg_.index_group_topk - 1;
            std::vector<int> order;
            for (int r = 0; r < M; ++r) {
                const int pos = start_pos + r;
                const int own_g = pos / cfg_.index_kpool;
                const float* sc = h_idx_scores_.data() + (size_t)r * (size_t)visible_groups;
                int* dst = h_idx_table_.data() + (size_t)r * (size_t)cfg_.index_topk;
                const int avail_g = std::min(own_g, visible_groups);
                const int take = std::min(recall, avail_g);
                order.resize((size_t)avail_g);
                std::iota(order.begin(), order.end(), 0);
                if (take < avail_g) {
                    std::nth_element(order.begin(), order.begin() + take, order.end(), [&](int a, int b) {
                        if (sc[a] != sc[b]) return sc[a] > sc[b];
                        return a < b;
                    });
                    order.resize((size_t)take);
                }
                std::sort(order.begin(), order.end());
                int out_n = 0;
                for (int g : order) {
                    for (int o = 0; o < cfg_.index_kpool; ++o) dst[out_n++] = g * cfg_.index_kpool + o;
                }
                for (int tok = own_g * cfg_.index_kpool; tok <= pos; ++tok) dst[out_n++] = tok;
                h_idx_lens_[(size_t)r] = out_n;
            }
            l0_.h2d(d_idx_table_, h_idx_table_.data(), h_idx_table_.size() * sizeof(int32_t));
            l0_.h2d(d_idx_lens_, h_idx_lens_.data(), h_idx_lens_.size() * sizeof(int32_t));
            l0_.sync();
        }
    }

    // 6. Absorbed MLA Attention with Learnable Sink
    const float attn_scale = 1.0f / std::sqrt((float)qk_dim);
    const int ring_cap = lw.is_swa ? cfg_.sliding_window : 0;
    l0_.launch(k_mla_attn_, (uint32_t)(M * n_heads), 1, 1, 128, 1, 1,
               d_q_full_, lw.kv_cache, lw.learnable_sink, d_idx_table_, d_idx_lens_, d_attn_latent_,
               start_pos, M, n_heads, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
               ring_cap, cfg_.sliding_window, use_indices, cfg_.index_topk, attn_scale);

    // 7. V up-projection * sigmoid(gate) -> o_proj
    l0_.launch(k_mla_out_gate_, (uint32_t)((cfg_.v_head_dim + 15) / 16), (uint32_t)(M * n_heads), 1, 16, 1, 1,
               d_attn_latent_, lw.kv_b_weight, d_attn_gate_, d_attn_out_,
               M, n_heads, cfg_.qk_nope_head_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);
    launch_linear(lw.o_proj, d_attn_out_, d_sub_out_, M);
}

void Hy41Engine::run_moe(int layer_idx, int M) {
    const auto& lw = layers_[(size_t)layer_idx];
    const int H = cfg_.hidden_size;
    const int inter = cfg_.moe_intermediate_size;
    const int latent = cfg_.routed_expert_hidden_size;
    const int top_k = cfg_.num_experts_per_tok;

    // 1. Router top-16 selection
    l0_.launch(k_router_topk_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_norm_, lw.router_w, lw.router_bias, d_moe_topk_ids_, d_moe_topk_w_,
               H, cfg_.n_routed_experts, top_k, cfg_.routed_scaling_factor, cfg_.norm_topk_prob ? 1 : 0);

    // 2. Latent down-projection: d_norm_ [M, 3072] -> d_moe_latent_in_ [M, 1536]
    launch_linear(lw.routed_down_proj, d_norm_, d_moe_latent_in_, M);

    // 3. Shared expert (plain unclamped SwiGLU) -> d_sub_out_
    launch_linear(lw.shared_gate, d_norm_, d_dense_g_, M);
    launch_linear(lw.shared_up, d_norm_, d_dense_u_, M);
    const int sh_tot = M * inter;
    l0_.launch(k_swiglu_, (uint32_t)((sh_tot + 127) / 128), 1, 1, 128, 1, 1,
               d_dense_g_, d_dense_u_, d_dense_act_, sh_tot);
    launch_linear(lw.shared_down, d_dense_act_, d_sub_out_, M);

    // 4. Read routing ids/weights to host and run 3-tier VRAM->RAM->NVMe routed experts
    l0_.d2h(h_topk_ids_.data(), d_moe_topk_ids_, (size_t)(M * top_k) * sizeof(int32_t));
    l0_.d2h(h_topk_w_.data(), d_moe_topk_w_, (size_t)(M * top_k) * sizeof(float));
    l0_.sync();

    int moe_layer_idx = 0;
    for (int i = layer_start_; i < layer_idx; ++i) if (layers_[(size_t)i].is_moe) ++moe_layer_idx;

    const uint64_t epoch = ++step_epoch_;
    if (M == 1) {
        void* x_lat = d_moe_latent_in_;
        void* acc_lat = d_moe_latent_acc_;
        for (int k = 0; k < top_k; ++k) {
            const int eid = h_topk_ids_[(size_t)k];
            const float ew = h_topk_w_[(size_t)k];
            const int vslot = ensure_expert_in_vram(moe_layer_idx, eid, epoch);
            uint8_t* ebase = (uint8_t*)d_expert_slab_ + (size_t)vslot * expert_slot_bytes_;
            void* gu_p = ebase + expert_off_[0];
            void* gu_s = ebase + expert_off_[1];
            void* dn_p = ebase + expert_off_[2];
            void* dn_s = ebase + expert_off_[3];

            l0_.launch(k_moe_gate_up_, (uint32_t)((inter + 7) / 8), 1, 1, 128, 1, 1,
                       x_lat, gu_p, gu_s, d_moe_expert_h_, inter, latent, cfg_.swiglu_limit);
            l0_.launch(k_moe_down_, (uint32_t)((latent + 7) / 8), 1, 1, 128, 1, 1,
                       d_moe_expert_h_, dn_p, dn_s, acc_lat, ew, latent, inter, k == 0 ? 1 : 0);
        }
    } else {
        // Expert-grouped 1-sweep XMX DPAS prefill: each active expert is loaded ONCE for all routed tokens!
        const int lat_tot_z = M * latent;
        l0_.launch(k_zero_f32_, (uint32_t)((lat_tot_z + 127) / 128), 1, 1, 128, 1, 1,
                   d_moe_latent_acc_, lat_tot_z);

        const int E = cfg_.n_routed_experts;
        std::vector<int> counts((size_t)E, 0);
        for (int i = 0; i < M * top_k; ++i) counts[(size_t)h_topk_ids_[(size_t)i]]++;
        std::vector<int> offs((size_t)(E + 1), 0);
        for (int e = 0; e < E; ++e) offs[(size_t)(e + 1)] = offs[(size_t)e] + counts[(size_t)e];

        std::vector<int32_t> grp_tids((size_t)(M * top_k));
        std::vector<float> grp_tw((size_t)(M * top_k));
        std::vector<int> cur = offs;
        for (int r = 0; r < M; ++r) {
            for (int k = 0; k < top_k; ++k) {
                const int eid = h_topk_ids_[(size_t)(r * top_k + k)];
                const int p = cur[(size_t)eid]++;
                grp_tids[(size_t)p] = r;
                grp_tw[(size_t)p] = h_topk_w_[(size_t)(r * top_k + k)];
            }
        }
        l0_.h2d(d_moe_grp_tids_, grp_tids.data(), grp_tids.size() * sizeof(int32_t));
        l0_.h2d(d_moe_grp_tw_, grp_tw.data(), grp_tw.size() * sizeof(float));
        l0_.sync();

        for (int eid = 0; eid < E; ++eid) {
            const int m_tok = counts[(size_t)eid];
            if (m_tok == 0) continue;
            const int base = offs[(size_t)eid];
            const int vslot = ensure_expert_in_vram(moe_layer_idx, eid, epoch);
            uint8_t* ebase = (uint8_t*)d_expert_slab_ + (size_t)vslot * expert_slot_bytes_;
            void* gu_p = ebase + expert_off_[0];
            void* gu_s = ebase + expert_off_[1];
            void* dn_p = ebase + expert_off_[2];
            void* dn_s = ebase + expert_off_[3];
            void* tids_ptr = (int32_t*)d_moe_grp_tids_ + base;
            void* tw_ptr = (float*)d_moe_grp_tw_ + base;

            const uint32_t gy = (uint32_t)((m_tok + 7) / 8);
            l0_.launch(k_moe_xmx_gate_up_, (uint32_t)((inter + 15) / 16), gy, 1, 16, 1, 1,
                       d_moe_latent_in_, tids_ptr, gu_p, gu_s, d_moe_expert_h_,
                       m_tok, inter, latent, cfg_.swiglu_limit);
            l0_.launch(k_moe_xmx_down_, (uint32_t)((latent + 15) / 16), gy, 1, 16, 1, 1,
                       d_moe_expert_h_, tids_ptr, tw_ptr, dn_p, dn_s, d_moe_latent_acc_,
                       m_tok, latent, inter);
        }
    }

    // 5. Convert FP32 latent accumulator -> BF16 -> routed_up_proj -> add shared expert
    const int lat_tot = M * latent;
    l0_.launch(k_f32_to_bf16_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
               d_moe_latent_acc_, d_moe_latent_out_, lat_tot);
    launch_linear(lw.routed_up_proj, d_moe_latent_out_, d_moe_routed_, M);
    const int h_tot = M * H;
    l0_.launch(k_add_bf16_, (uint32_t)((h_tot + 127) / 128), 1, 1, 128, 1, 1,
               d_sub_out_, d_moe_routed_, d_sub_out_, h_tot);
}

void Hy41Engine::run_layer(int layer_idx, int M, int start_pos, const int32_t* tok_ids, const int64_t* engram_rows) {
    const auto& lw = layers_[(size_t)layer_idx];
    const int H = cfg_.hidden_size;

    // 1. Optional Engram injection into the 4 residual streams
    if (lw.engram_idx >= 0 && !opt_.disable_engram) {
        run_engram(layer_idx, M, tok_ids, engram_rows);
    }

    // 2. Attention sub-layer: iHC collapse -> input_layernorm -> Gated MLA -> post_proj_norm -> iHC expand
    l0_.launch(k_ihc_collapse_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_streams_, lw.hc_attn.fn, lw.hc_attn.base, lw.hc_attn.scale, d_post_, d_collapsed_,
               H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
    l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_collapsed_, lw.input_layernorm, d_norm_, H, H, H, cfg_.rms_norm_eps);

    run_attention(layer_idx, M, start_pos);

    l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_sub_out_, lw.post_proj_norm, d_sub_norm_, H, H, H, cfg_.rms_norm_eps);
    {
        const int tot = M * H;
        l0_.launch(k_ihc_expand_, (uint32_t)((tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_post_, d_sub_norm_, d_streams_, H, cfg_.hc_mult, M);
    }

    // 3. MLP sub-layer: iHC collapse -> post_attention_layernorm -> Dense/LatentMoE -> post_mlp_norm -> iHC expand
    l0_.launch(k_ihc_collapse_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_streams_, lw.hc_mlp.fn, lw.hc_mlp.base, lw.hc_mlp.scale, d_post_, d_collapsed_,
               H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
    l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_collapsed_, lw.post_attention_layernorm, d_norm_, H, H, H, cfg_.rms_norm_eps);

    if (!lw.is_moe) {
        launch_linear(lw.dense_gate, d_norm_, d_dense_g_, M);
        launch_linear(lw.dense_up, d_norm_, d_dense_u_, M);
        const int tot = M * cfg_.intermediate_size;
        l0_.launch(k_swiglu_, (uint32_t)((tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_dense_g_, d_dense_u_, d_dense_act_, tot);
        launch_linear(lw.dense_down, d_dense_act_, d_sub_out_, M);
    } else {
        run_moe(layer_idx, M);
    }

    l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_sub_out_, lw.post_mlp_norm, d_sub_norm_, H, H, H, cfg_.rms_norm_eps);
    {
        const int tot = M * H;
        l0_.launch(k_ihc_expand_, (uint32_t)((tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_post_, d_sub_norm_, d_streams_, H, cfg_.hc_mult, M);
    }
}

int Hy41Engine::sample_from_logits(const SamplingParams& sp, std::mt19937& rng, std::vector<float>* out_logits) {
    const int V = cfg_.vocab_size;
    if (out_logits) {
        out_logits->resize((size_t)V);
        l0_.d2h(out_logits->data(), d_logits_, (size_t)V * sizeof(float));
        l0_.sync();
        if (sp.temperature <= 0.0f || opt_.greedy) {
            return (int)(std::max_element(out_logits->begin(), out_logits->end()) - out_logits->begin());
        }
        Sampler sampler(rng());
        return sampler.sample_one(out_logits->data(), V, sp);
    }

    // Fast GPU argmax / top-64 (zero full-vocab D2H!)
    if (sp.temperature <= 0.0f || opt_.greedy) {
        const int n_wg = (V + 1023) / 1024;
        l0_.launch(k_argmax_s1_, (uint32_t)n_wg, 1, 1, 256, 1, 1,
                   d_logits_, d_wg_max_val_, d_wg_max_idx_, V, n_wg);
        l0_.launch(k_argmax_s2_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, n_wg);
        int32_t tok = 0;
        l0_.d2h(&tok, d_out_tok_, sizeof(int32_t));
        l0_.sync();
        return tok;
    }

    // Fallback host sampling when full sampling knobs are requested
    std::vector<float> logits((size_t)V);
    l0_.d2h(logits.data(), d_logits_, (size_t)V * sizeof(float));
    l0_.sync();
    Sampler sampler(rng());
    return sampler.sample_one(logits.data(), V, sp);
}

int Hy41Engine::run_stage_chunk(const int32_t* cur_toks, const uint16_t* in_streams_host,
                                uint16_t* out_streams_host, int chunk, int cur_pos, bool sample_last,
                                const SamplingParams& sp, std::mt19937& rng, std::vector<float>* out_logits) {
    const int H = cfg_.hidden_size;
    const size_t stream_bytes = (size_t)chunk * (size_t)cfg_.hc_mult * (size_t)H * sizeof(uint16_t);

    if (!opt_.disable_engram && engram_store_) {
        engram_hash_.hash(cur_toks, chunk, cur_pos, h_engram_rows_);
    }

    if (is_first_stage()) {
        int32_t* h_ptr = (int32_t*)h_tok_ids_ + cur_pos;
        int32_t* d_ptr = (int32_t*)d_tok_ids_ + cur_pos;
        std::memcpy(h_ptr, cur_toks, (size_t)chunk * sizeof(int32_t));
        l0_.h2d(d_ptr, h_ptr, (size_t)chunk * sizeof(int32_t));
        const int emb_tot = chunk * H;
        l0_.launch(k_embed_, (uint32_t)((emb_tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_ptr, embed_tokens_, d_streams_, H, cfg_.hc_mult, chunk);
    } else {
        l0_.h2d(d_streams_, in_streams_host, stream_bytes);
        l0_.sync();
    }

    for (int L = layer_start_; L < layer_end_; ++L) {
        run_layer(L, chunk, cur_pos, cur_toks, h_engram_rows_.data());
    }

    pos_ = cur_pos + chunk;

    if (!is_last_stage()) {
        l0_.d2h(out_streams_host, d_streams_, stream_bytes);
        l0_.sync();
        return -1;
    }

    if (sample_last) {
        void* last_streams = (uint16_t*)d_streams_ + (size_t)(chunk - 1) * (size_t)cfg_.hc_mult * (size_t)H;
        l0_.launch(k_ihc_head_, 1, 1, 1, 128, 1, 1,
                   last_streams, hc_head_.fn, hc_head_.base, hc_head_.scale, d_collapsed_,
                   H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps);
        l0_.launch(k_rmsnorm_, 1, 1, 1, 128, 1, 1,
                   d_collapsed_, final_norm_, d_norm_, H, H, H, cfg_.rms_norm_eps);
        l0_.launch(k_lm_head_, (uint32_t)((cfg_.vocab_size + 7) / 8), 1, 1, 128, 1, 1,
                   d_norm_, lm_head_, d_logits_, 1, cfg_.vocab_size, H);
        return sample_from_logits(sp, rng, out_logits);
    }
    return -1;
}

int Hy41Engine::prefill(const int32_t* tokens, int n, const SamplingParams& sp, std::mt19937& rng,
                        bool sample_last, std::vector<float>* out_logits) {
    if (n <= 0 || pos_ + n > max_seq_) {
        throw std::runtime_error("hy_v4_flash: prefill exceeds max_seq");
    }
    int offset = 0;
    while (offset < n) {
        const int chunk = std::min(max_chunk_, n - offset);
        const bool is_last = (offset + chunk == n);
        const int tok = run_stage_chunk(tokens + offset, nullptr, nullptr, chunk, pos_,
                                        is_last && sample_last, sp, rng, is_last ? out_logits : nullptr);
        offset += chunk;
        if (is_last && sample_last) return tok;
    }
    return -1;
}

int Hy41Engine::decode_step(int32_t token_id, const SamplingParams& sp, std::mt19937& rng,
                            std::vector<float>* out_logits) {
    return prefill(&token_id, 1, sp, rng, true, out_logits);
}

Hy41Pipeline::Hy41Pipeline(std::vector<L0Runtime*> runtimes, const std::string& model_dir,
                           const std::string& kernel_dir, const Hy41Options& opt) {
    if (runtimes.empty()) throw std::runtime_error("Hy41Pipeline: requires >= 1 GPU");
    const Hy41Config cfg = Hy41Config::from_file(model_dir + "/config.json");
    const int n_dev = (int)runtimes.size();
    const int n_layers = cfg.num_hidden_layers;
    max_chunk_ = std::max(1, opt.prefill_chunk > 0 ? opt.prefill_chunk : 128);
    stage_buf_.resize((size_t)max_chunk_ * (size_t)cfg.hc_mult * (size_t)cfg.hidden_size);

    for (int s = 0; s < n_dev; ++s) {
        Hy41Options sopt = opt;
        sopt.layer_start = (s * n_layers) / n_dev;
        sopt.layer_end = ((s + 1) * n_layers) / n_dev;
        if (sopt.moe_host_gb > 0.0) sopt.moe_host_gb = opt.moe_host_gb / (double)n_dev;
        stages_.push_back(std::make_unique<Hy41Engine>(*runtimes[(size_t)s], model_dir, kernel_dir, sopt));
    }
}

void Hy41Pipeline::reset() {
    pos_ = 0;
    for (auto& st : stages_) st->reset();
}

int Hy41Pipeline::prefill(const int32_t* tokens, int n, const SamplingParams& sp, std::mt19937& rng,
                          bool sample_last, std::vector<float>* out_logits) {
    if (n <= 0 || pos_ + n > max_seq()) {
        throw std::runtime_error("hy_v4_flash: prefill exceeds max_seq");
    }
    if (stages_.size() == 1) {
        const int tok = stages_[0]->prefill(tokens, n, sp, rng, sample_last, out_logits);
        pos_ = stages_[0]->pos();
        return tok;
    }
    int offset = 0;
    while (offset < n) {
        const int chunk = std::min(max_chunk_, n - offset);
        const bool is_last = (offset + chunk == n);
        int tok = -1;
        for (size_t s = 0; s < stages_.size(); ++s) {
            const uint16_t* in_p = (s == 0) ? nullptr : stage_buf_.data();
            uint16_t* out_p = (s + 1 < stages_.size()) ? stage_buf_.data() : nullptr;
            tok = stages_[s]->run_stage_chunk(tokens + offset, in_p, out_p, chunk, pos_,
                                              is_last && sample_last, sp, rng, is_last ? out_logits : nullptr);
        }
        pos_ += chunk;
        offset += chunk;
        if (is_last && sample_last) return tok;
    }
    return -1;
}

int Hy41Pipeline::decode_step(int32_t token_id, const SamplingParams& sp, std::mt19937& rng,
                              std::vector<float>* out_logits) {
    return prefill(&token_id, 1, sp, rng, true, out_logits);
}

uint64_t Hy41Pipeline::moe_vram_hits() const {
    uint64_t t = 0;
    for (const auto& s : stages_) t += s->moe_vram_hits();
    return t;
}
uint64_t Hy41Pipeline::moe_ram_hits() const {
    uint64_t t = 0;
    for (const auto& s : stages_) t += s->moe_ram_hits();
    return t;
}
uint64_t Hy41Pipeline::moe_nvme_reads() const {
    uint64_t t = 0;
    for (const auto& s : stages_) t += s->moe_nvme_reads();
    return t;
}

}  // namespace xe2
