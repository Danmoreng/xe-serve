// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "hy41_model.hpp"

#include "host_pin_budget.hpp"
#include "vram_reserve.hpp"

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

static constexpr int kHy41MaxVerifyK = 16;

}  // namespace

Hy41Engine::Hy41Engine(L0Runtime& l0, const std::string& model_dir, const std::string& kernel_dir,
                       const Hy41Options& opt)
    : l0_(l0), model_dir_(model_dir), opt_(opt), tp_comm_(opt.tp_comm), tp_graph_coord_(opt.tp_graph_coord) {
    cfg_ = Hy41Config::from_file(model_dir + "/config.json");
    tp_plan_ = Hy41TpPlan::build(cfg_, opt_.tp_rank, opt_.tp_size);
    max_seq_ = std::min(opt_.max_seq > 0 ? opt_.max_seq : 32768, cfg_.max_position_embeddings);
    max_chunk_ = std::max(1, std::min(opt_.prefill_chunk > 0 ? opt_.prefill_chunk : 256, max_seq_));
    // SWA KV ring must hold (sliding_window - 1) prior tokens + max(max_chunk_, kHy41MaxVerifyK)
    // newly written tokens simultaneously without aliasing during M>1 prefill or K-token speculative
    // verify+rollback. Must remain > 0 so attention kernels always take the SWA window branch.
    swa_ring_cap_ = std::min(max_seq_, cfg_.sliding_window + std::max(max_chunk_, kHy41MaxVerifyK));
    layer_start_ = std::max(0, opt_.layer_start);
    layer_end_ = (opt_.layer_end > 0) ? std::min(opt_.layer_end, cfg_.num_hidden_layers) : cfg_.num_hidden_layers;
    if (layer_start_ >= layer_end_) {
        throw std::runtime_error("hy_v4_flash: empty pipeline stage range");
    }

    load_kernels(kernel_dir);
    target_graph_.init(l0_, !opt_.no_graph);

    SafetensorsStore store;
    store.open_dir(model_dir);

    const XeFitqDetectResult xf_det = detect_xefitq_format_or_throw(store);
    xefitq_active_ = (xf_det.tag == QuantFormatTag::XeFitqV4 || xf_det.tag == QuantFormatTag::XeFitqV4p1);
    if (xefitq_active_) {
        xefitq_state_ = std::make_unique<XeFitqV4EngineState>();
        xefitq_state_->info.detect = xf_det;
        xefitq_state_->info.num_layers = cfg_.num_hidden_layers;
        xefitq_state_->info.layer_start = layer_start_;
        xefitq_state_->info.layer_end = layer_end_;
        xefitq_state_->info.tp_rank = tp_plan_.tp_rank;
        xefitq_state_->info.tp_world = tp_plan_.tp_size;
        xefitq_state_->env = read_xefitq_v4_env_flags();
        xefitq_kernels_.try_load(l0_, kernel_dir);
        xefitq_kernels_.require_loaded("hy41");
        const size_t max_k = static_cast<size_t>(std::max({cfg_.hidden_size, cfg_.intermediate_size,
                                                           cfg_.moe_intermediate_size, cfg_.routed_expert_hidden_size,
                                                           cfg_.q_lora_rank, cfg_.num_attention_heads * cfg_.v_head_dim}));
        constexpr size_t kXfStripRows = 256u;
        xf_h16_bytes_ = kXfStripRows * max_k * sizeof(uint16_t);
        xf_a8_bytes_ = kXfStripRows * max_k;
        xf_sx_bytes_ = kXfStripRows * std::max<size_t>(1u, max_k / 128u) * sizeof(float);
        xf_strip_bytes_ = (12u << 20);
        xf_h16_ = l0_.alloc_device(xf_h16_bytes_, 64);
        xf_a8_ = l0_.alloc_device(xf_a8_bytes_, 64);
        xf_sx_ = l0_.alloc_device(xf_sx_bytes_, 64);
        xf_strip_ = l0_.alloc_device(xf_strip_bytes_, 64);
    }

    load_weights(store);

    // Load DFly2.1 built-in drafter before MoE tier auto-sizing so VRAM accounting includes DFly2.1 (~0.65-1.0 GiB).
    // Supports bundled drafter tensors or an external sidecar directory via XE_HY41_DFLY_DIR (for community EXL3 repos).
    // On TP=2 with P2P, shards DFly2.1 across both GPUs (~650 MiB/GPU, 2x BW) unless XE_HY41_NO_DFLY_TP2=1.
    const char* dfly_dir_env = std::getenv("XE_HY41_DFLY_DIR");
    const bool has_dfly_sidecar = (dfly_dir_env != nullptr && dfly_dir_env[0] != '\0');
    const bool dfly_tp2 = (tp_plan_.tp_size == 2 && tp_comm_ != nullptr && tp_comm_->p2p_enabled() &&
                           !env_flag_on("XE_HY41_NO_DFLY_TP2"));
    if (opt_.enable_dfly && (cfg_.dfly.enabled || has_dfly_sidecar) &&
        is_first_stage() && is_last_stage() && (tp_plan_.tp_rank == 0 || dfly_tp2)) {
        try {
            Hy41DflyOptions dopt;
            dopt.use_graph = !opt_.no_graph;
            dopt.offload_lm_head_host = env_flag_on("XE_HY41_DFLY_HOST_LMHEAD");
            if (dfly_tp2) {
                dopt.tp_rank = tp_plan_.tp_rank;
                dopt.tp_size = 2;
                dopt.tp_comm = tp_comm_;
                dopt.tp_state = &tp_state_;
                dopt.tp_graph_coord = tp_graph_coord_;
            }
            if (has_dfly_sidecar && !store.has("draft_model.fc.weight")) {
                const Hy41Config dcfg = Hy41Config::from_file(std::string(dfly_dir_env) + "/config.json");
                SafetensorsStore dstore;
                dstore.open_dir(dfly_dir_env);
                dfly_ = std::make_unique<Hy41DflyDrafter>(
                    l0_, dcfg, dstore, kernel_dir, embed_tokens_, lm_head_, d_inv_freq_dsa_, max_seq_, dopt);
            } else {
                dfly_ = std::make_unique<Hy41DflyDrafter>(
                    l0_, cfg_, store, kernel_dir, embed_tokens_, lm_head_, d_inv_freq_dsa_, max_seq_, dopt);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Hy4.1] DFly2.1 drafter disabled (%s)\n", e.what());
            dfly_.reset();
        }
    }

    alloc_scratch();
    if (tp_plan_.tp_size > 1 && tp_comm_) {
        tp_comm_->init_rank_l0(l0_, tp_plan_.tp_rank, max_chunk_, cfg_.hidden_size, tp_state_);
    }

    if (xefitq_active_) {
        init_xefitq_moe(store, kernel_dir);
    } else if (exl3_det_.is_exl3) {
        init_exl3_moe(store, kernel_dir);
    } else {
        init_moe_tiers(store);
    }
    if (l0_.ts_enabled_) {
        l0_.ts_init(16384);
    }

    std::fprintf(stderr,
                 "[Hy4.1] rank=%d/%d stage=[%d..%d) ready: max_seq=%d int8_dense=%d dfly=%d(tp=%d) exl3=%.1f xefitq=%d "
                 "vram_slots=%d host_slots=%d bcs=%d graph=%d\n",
                 tp_plan_.tp_rank, tp_plan_.tp_size, layer_start_, layer_end_, max_seq_,
                 opt_.int8_dense ? 1 : 0, has_dfly() ? 1 : 0, has_dfly() ? dfly_->tp_size() : 0,
                 exl3_moe_active_ ? exl3_det_.expert_bpw : 0.0, xefitq_active_ ? 1 : 0,
                 vram_slots_, host_lru_ ? host_lru_->slots() : 0, bcs_mover_.active() ? 1 : 0,
                 target_graph_.enabled() ? 1 : 0);
}

Hy41Engine::~Hy41Engine() {
    free_all();
}

void Hy41Engine::link_tp() {
    if (tp_plan_.tp_size > 1 && tp_comm_) {
        tp_comm_->link_rank_l0(l0_, tp_plan_.tp_rank, tp_state_);
    }
}

void Hy41Engine::attach_shared_engram(std::shared_ptr<Hy41EngramStore> store,
                                      std::shared_ptr<Hy41EngramPrefetch> prefetch) {
    engram_store_ = std::move(store);
    engram_prefetch_ = std::move(prefetch);
}

uint64_t Hy41Engine::start_shared_engram_chunk(const int32_t* cur_toks, int chunk, int cur_pos) {
    if (opt_.disable_engram || !engram_store_ || !engram_prefetch_) return 0;
    engram_hash_.hash(cur_toks, chunk, cur_pos, h_engram_rows_);
    int first_el = -1, last_el = -1;
    for (int L = layer_start_; L < layer_end_; ++L) {
        const int el = layers_[(size_t)L].engram_idx;
        if (el >= 0) {
            if (first_el < 0) first_el = el;
            last_el = el + 1;
        }
    }
    if (first_el < 0) return 0;
    std::array<uint16_t*, 4> pinned_ptrs{};
    for (int el = 0; el < 4; ++el) {
        pinned_ptrs[(size_t)el] = static_cast<uint16_t*>(h_engram_pinned_layers_[(size_t)el]);
    }
    return engram_prefetch_->start_chunk_into(chunk, h_engram_rows_.data(), pinned_ptrs.data(), first_el, last_el);
}

void Hy41Engine::drain_shared_engram_chunk() {
    if (engram_prefetch_) {
        engram_prefetch_->drain();
    }
    external_engram_chunk_id_ = 0;
    engram_chunk_id_ = 0;
    engram_prefetch_active_ = false;
}

void Hy41Engine::free_all() {
    l0_.sync();
    if (l0_.has_copy_engine()) {
        if (exl3_bcs1_live_) { l0_.event_host_sync(l0_.copy_event(2)); exl3_bcs1_live_ = false; }
        if (exl3_bcs_bank1_live_) { l0_.event_host_sync(l0_.copy_event(3)); exl3_bcs_bank1_live_ = false; }
        if (exl3_demote_live_) { l0_.event_host_sync(l0_.copy_event(1)); exl3_demote_live_ = false; }
    }
    target_graph_.destroy();
    dfly_.reset();
    exl3_scratch_.reset();
    exl3_k_.reset();
    if (xf_h16_) { l0_.free_device(xf_h16_, xf_h16_bytes_); xf_h16_ = nullptr; }
    if (xf_a8_) { l0_.free_device(xf_a8_, xf_a8_bytes_); xf_a8_ = nullptr; }
    if (xf_sx_) { l0_.free_device(xf_sx_, xf_sx_bytes_); xf_sx_ = nullptr; }
    if (xf_strip_) { l0_.free_device(xf_strip_, xf_strip_bytes_); xf_strip_ = nullptr; }
    xefitq_state_.reset();
    if (engram_prefetch_) engram_prefetch_->drain();
    engram_prefetch_.reset();
    engram_store_.reset();
    cold_pool_.reset();
    cpu_cold_pool_.reset();
    exl3_cpu_cold_pool_.reset();
    gpu_route_scratch_.reset();
    if (h_latent_in_) { l0_.free_host(h_latent_in_); h_latent_in_ = nullptr; }
    if (h_latent_acc_) { l0_.free_host(h_latent_acc_); h_latent_acc_ = nullptr; }
    if (h_embed_tokens_pinned_) {
        if (embed_tokens_ == h_embed_tokens_pinned_) embed_tokens_ = nullptr;
        l0_.free_host(h_embed_tokens_pinned_);
        h_embed_tokens_pinned_ = nullptr;
    }

    Hy41TpComm::free_rank_l0(l0_, tp_state_);

    for (void* p : owned_dev_ptrs_) {
        if (p) l0_.free_device(p);
    }
    owned_dev_ptrs_.clear();
    if (d_expert_slab_) {
        l0_.free_device(d_expert_slab_);
        d_expert_slab_ = nullptr;
    }
    if (d_expert_slab_hi_) {
        l0_.free_device(d_expert_slab_hi_);
        d_expert_slab_hi_ = nullptr;
    }
    if (d_stream_ring_) {
        l0_.free_device(d_stream_ring_);
        d_stream_ring_ = nullptr;
    }
    for (void* hc : host_chunks_) {
        if (hc) l0_.free_host(hc);
    }
    host_chunks_.clear();
    for (void* hp : exl3_host_ptrs_) {
        if (hp) l0_.free_host(hp);
    }
    exl3_host_ptrs_.clear();
    if (h_exl3_topk_ids_) { l0_.free_host(h_exl3_topk_ids_); h_exl3_topk_ids_ = nullptr; }
    if (h_exl3_topk_w_) { l0_.free_host(h_exl3_topk_w_); h_exl3_topk_w_ = nullptr; }
    if (h_exl3_tok_) { l0_.free_host(h_exl3_tok_); h_exl3_tok_ = nullptr; }
    if (h_exl3_pw_) { l0_.free_host(h_exl3_pw_); h_exl3_pw_ = nullptr; }
    if (h_exl3_ord_) { l0_.free_host(h_exl3_ord_); h_exl3_ord_ = nullptr; }
    if (h_exl3_slot_) { l0_.free_host(h_exl3_slot_); h_exl3_slot_ = nullptr; }
    if (h_exl3_grp_) { l0_.free_host(h_exl3_grp_); h_exl3_grp_ = nullptr; }
    if (h_exl3_vslot_map_) { l0_.free_host(h_exl3_vslot_map_); h_exl3_vslot_map_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (h_exl3_ptab_[i]) { l0_.free_host(h_exl3_ptab_[i]); h_exl3_ptab_[i] = nullptr; }
        if (d_exl3_ptab_[i]) { l0_.free_device(d_exl3_ptab_[i]); d_exl3_ptab_[i] = nullptr; }
        h_exl3_ptab_cap_[i] = 0;
        exl3_ptab_live_[i] = false;
    }
    if (h_staging_slab_) {
        l0_.free_host(h_staging_slab_);
        h_staging_slab_ = nullptr;
    }
    if (h_tok_ids_) {
        l0_.free_host(h_tok_ids_);
        h_tok_ids_ = nullptr;
    }
    if (h_embed_stage_) {
        l0_.free_host(h_embed_stage_);
        h_embed_stage_ = nullptr;
    }
    for (void*& ep : h_engram_pinned_layers_) {
        if (ep) {
            l0_.free_host(ep);
            ep = nullptr;
        }
    }
    if (h_engram_mask_pinned_) {
        l0_.free_host(h_engram_mask_pinned_);
        h_engram_mask_pinned_ = nullptr;
    }
    if (h_last_dsa_idx_row_) {
        l0_.free_host(h_last_dsa_idx_row_);
        h_last_dsa_idx_row_ = nullptr;
    }
    if (h_last_dsa_idx_len_) {
        l0_.free_host(h_last_dsa_idx_len_);
        h_last_dsa_idx_len_ = nullptr;
    }
    for (int fd : shard_fds_buf_) if (fd >= 0) ::close(fd);
    for (int fd : shard_fds_dir_) if (fd >= 0) ::close(fd);
    shard_fds_buf_.clear();
    shard_fds_dir_.clear();
}

void Hy41Engine::load_kernels(const std::string& kernel_dir) {
    mod_hy41_ = l0_.load_module(kernel_dir, "hy41_ops");
    mod_hy41_128_ = l0_.load_module(kernel_dir, "hy41_ops_decode128");
    mod_hy41_xmx_ = l0_.load_module(kernel_dir, "hy41_xmx_ops");
    mod_hy41_xmx_128_ = l0_.load_module(kernel_dir, "hy41_xmx_ops_decode128");
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops");
    mod_glm5_ = l0_.load_module(kernel_dir, "glm5_next_ops");
    mod_mg_ = l0_.load_module(kernel_dir, "muse_glimmer_ops");
    if (tp_plan_.tp_size > 1) {
        try {
            mod_mg_128_ = l0_.load_module(kernel_dir, "muse_glimmer_ops_decode128");
            k_tp2_ar_p2p_ = l0_.get_kernel(mod_mg_128_, "mg_tp2_ar_p2p_bf16");
            k_tp2_barrier_ = l0_.get_kernel(mod_mg_128_, "mg_tp2_barrier_peer");
        } catch (...) {
            k_tp2_ar_p2p_ = l0_.get_kernel(mod_mg_, "mg_tp2_ar_p2p_bf16");
            k_tp2_barrier_ = l0_.get_kernel(mod_mg_, "mg_tp2_barrier_peer");
        }
        tp_state_.k_pack_i8_g128_ = l0_.get_kernel(mod_hy41_, "hy41_tp_ar_pack_i8_g128_p2p");
        tp_state_.k_unpack_add_i8_g128_ = l0_.get_kernel(mod_hy41_, "hy41_tp_ar_unpack_add_i8_g128");
    }

    // 128-GRF lean module for decode-hot kernels
    k_embed_ = l0_.get_kernel(mod_hy41_128_, "hy41_embed_replicate_bf16");
    k_rmsnorm_ = l0_.get_kernel(mod_hy41_128_, "hy41_rmsnorm_bf16");
    k_ihc_collapse_ = l0_.get_kernel(mod_hy41_128_, "hy41_ihc_collapse_bf16");
    k_ihc_expand_ = l0_.get_kernel(mod_hy41_128_, "hy41_ihc_expand_bf16");
    k_ihc_head_ = l0_.get_kernel(mod_hy41_128_, "hy41_ihc_head_bf16");
    k_rope_ = l0_.get_kernel(mod_hy41_128_, "hy41_interleaved_rope_bf16");
    k_kv_store_ = l0_.get_kernel(mod_hy41_128_, "hy41_kv_rope_store_bf16");
    k_mla_attn_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_attn_bf16");
    k_mla_attn_g8_split_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_attn_g8_split_bf16");
    k_mla_attn_g8_reduce_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_attn_g8_reduce_bf16");
    k_mla_out_gate_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_out_gate_bf16");
    k_idx_pool_ = l0_.get_kernel(mod_hy41_, "hy41_idx_pool_groups_bf16");
    k_idx_score_ = l0_.get_kernel(mod_hy41_128_, "hy41_idx_score_groups_f32");
    k_idx_topk_ = l0_.get_kernel(mod_hy41_128_, "hy41_idx_topk_expand_i32");
    k_exl3_plan_slab_small_ = l0_.get_kernel(mod_hy41_128_, "hy41_exl3_plan_slab_small");
    k_fp8_linear_ = l0_.get_kernel(mod_hy41_128_, "hy41_fp8_b128_linear_bf16");
    k_fp8_xmx_ = l0_.get_kernel(mod_glm5_, "glm5_fp8w128_xmx_bf16");
    k_fp8_xmx_512_ = l0_.get_kernel(mod_glm5_, "glm5_fp8w128_xmx_bf16_512");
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

    // Wave-2/3 128-GRF fused & split multi-WG bridges, coalesced W_k^T MLA+RoPE, KV norm+RoPE+store, fast top-K & dynpos kernels
    k_post_norm_ihc_bridge_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_post_norm_ihc_bridge_bf16");
    k_tp2_ar_post_ihc_pre_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_tp2_ar_post_ihc_pre_bf16");
    k_post_norm_ihc_expand_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_post_norm_ihc_expand_bf16");
    k_tp2_ar_post_expand_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_tp2_ar_post_expand_bf16");
    k_ihc_dot_multiwg_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_ihc_dot_multiwg_f32");
    k_ihc_reduce_collapse_rmsnorm_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_ihc_reduce_collapse_rmsnorm_bf16");
    k_rmsnorm_at_pos_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_rmsnorm_at_pos_bf16");
    k_kv_norm_rope_store_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_kv_norm_rope_store_bf16");
    k_kv_norm_rope_store_dynpos_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_kv_norm_rope_store_dynpos_bf16");
    k_mla_absorb_q_rope_t_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_mla_absorb_q_rope_t_bf16");
    k_mla_absorb_q_rope_t_dynpos_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_mla_absorb_q_rope_t_dynpos_bf16");
    k_mla_absorb_q_rope_t_mr_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_mla_absorb_q_rope_t_mr_bf16");
    k_mla_absorb_q_rope_t_mr_dynpos_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_mla_absorb_q_rope_t_mr_dynpos_bf16");
    k_mla_attn_g8_split_dynpos_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_mla_attn_g8_split_dynpos_bf16");
    k_mla_attn_g8_single_dynpos_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_mla_attn_g8_single_dynpos_bf16");
    k_mla_attn_h1_single_dynpos_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_mla_attn_h1_single_dynpos_bf16");
    k_router_topk_fast_sg16_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_router_topk_fast_f32");

    // XMX prefill + runtime INT8/BF16 dense & router kernels
    k_i8_gemv_ = l0_.get_kernel(mod_hy41_xmx_128_, "hy41_i8_gemv_bf16");
    k_i8_lm_head_ = l0_.get_kernel(mod_hy41_xmx_128_, "hy41_i8_lm_head_f32");
    k_i8_xmx_m8_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_i8_xmx_m8_bf16");
    k_i8_xmx_m8_k4_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_i8_xmx_m8_k4_bf16");
    k_i8_xmx_m8_k8_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_i8_xmx_m8_k8_bf16");
    k_bf16_xmx_m8_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_bf16_xmx_m8_bf16");
    k_bf16_xmx_m8_k16_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_bf16_xmx_m8_k16_bf16");
    k_router_logits_xmx_m8_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_router_logits_xmx_m8_f32");
    k_router_logits_xmx_m8_k16_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_router_logits_xmx_m8_k16_f32");
    k_mla_out_gate_xmx_m8_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_mla_out_gate_xmx_m8_bf16");
    k_mla_absorb_q_rope_t_xmx_m8_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_mla_absorb_q_rope_t_xmx_m8_bf16");
    k_mla_absorb_q_rope_t_xmx_m8_dynpos_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_mla_absorb_q_rope_t_xmx_m8_dynpos_bf16");
    k_i8_xmx_ = l0_.get_kernel(mod_hy41_xmx_, "hy41_i8_xmx_gemm_bf16");
    k_moe_xmx32_gu_ = l0_.get_kernel(mod_hy41_xmx_, "hy41_xmx32x64_int4_g128_gu_swiglu");
    k_moe_xmx32_down_ = l0_.get_kernel(mod_hy41_xmx_, "hy41_xmx32x64_int4_g128_down_scatter");
    k_mla_absorb_q_xmx_ = l0_.get_kernel(mod_hy41_xmx_, "hy41_mla_absorb_q_xmx_bf16");
    k_mla_attn_prefill_ = l0_.get_kernel(mod_hy41_xmx_, "hy41_mla_attn_prefill_bf16");
    k_mla_attn_prefill_swa_m4_ = l0_.try_get_kernel(mod_hy41_xmx_, "hy41_mla_attn_prefill_swa_m4_bf16");
    k_mla_attn_prefill_dsa_h32_ = l0_.try_get_kernel(mod_hy41_xmx_, "hy41_mla_attn_prefill_dsa_h32_bf16");
    k_mla_out_gate_xmx_ = l0_.get_kernel(mod_hy41_xmx_, "hy41_mla_out_gate_xmx_bf16");
    k_router_logits_xmx_prefill_ = l0_.try_get_kernel(mod_hy41_xmx_, "hy41_router_logits_xmx_prefill_f32");
    k_idx_score_xmx_ = l0_.try_get_kernel(mod_hy41_xmx_, "hy41_idx_score_groups_xmx_f32");

    k_argmax_s1_ = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_ = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_ = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_ = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");
    k_mass_s1_ = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage1");
    k_mass_s2_ = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage2");

    if (auto gk = Hy41GpuRouteKernels::try_load(l0_, kernel_dir)) {
        gpu_route_k_ = *gk;
        k_router_logits_ = gpu_route_k_.router_logits;
        k_router_topk_fast_ = gpu_route_k_.router_topk;
        k_ihc_dot_ = gpu_route_k_.ihc_dot;
        k_ihc_apply_ = gpu_route_k_.ihc_apply;
    }
}

void Hy41Engine::load_weights(const SafetensorsStore& store) {
    // Fail-closed EXL3 (mul1) detection: rejects unsupported codebooks (e.g. mcg) or bitrates immediately.
    if (!xefitq_active_) {
        exl3_det_ = hy41_detect_exl3_checkpoint(store, cfg_);
    }
    if (exl3_det_.is_exl3) {
        std::fprintf(stderr,
                     "[Hy4.1-EXL3] Detected mul1 EXL3 checkpoint (avg=%.2f bpw, g=%d/u=%d/d=%d bits2, fused=%d)\n",
                     exl3_det_.expert_bpw, exl3_det_.gate_bits2, exl3_det_.up_bits2, exl3_det_.down_bits2,
                     exl3_det_.scheme == Hy41Exl3ExpertScheme::FusedGateUpDown ? 1 : 0);
    }
    SafetensorsStore::H2DStream stream(l0_);

    auto alloc_dev = [&](size_t bytes) -> void* {
        void* p = l0_.alloc_device(std::max<size_t>(bytes, 64));
        owned_dev_ptrs_.push_back(p);
        return p;
    };
    auto upload_tensor = [&](const std::string& name, const char* want_dtype = nullptr) -> void* {
        const auto& tv = store.get(name);
        if (want_dtype && std::strcmp(want_dtype, "BF16") == 0 && tv.dtype == "F16") {
            const size_t n = tv.nbytes / sizeof(uint16_t);
            std::vector<uint16_t> buf(n);
            store.read_tensor(tv, buf.data());
            for (size_t i = 0; i < n; ++i) buf[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(buf[i]));
            void* p = alloc_dev(tv.nbytes);
            l0_.h2d(p, buf.data(), tv.nbytes);
            l0_.sync();
            return p;
        }
        if (want_dtype && tv.dtype != want_dtype) {
            throw std::runtime_error("hy_v4_flash: tensor " + name + " expected dtype " + want_dtype +
                                     " got " + tv.dtype);
        }
        void* p = alloc_dev(tv.nbytes);
        stream.upload(store, tv, p);
        return p;
    };
    auto upload_row_slice_bf16 = [&](const std::string& name, int row_off, int row_cnt) -> void* {
        const auto& tv = store.get(name);
        if ((tv.dtype != "BF16" && tv.dtype != "F16") || tv.shape.size() != 2) {
            throw std::runtime_error("hy_v4_flash: expected 2D BF16/F16 at " + name);
        }
        const int full_N = (int)tv.shape[0];
        const int K = (int)tv.shape[1];
        if (tv.dtype == "BF16" && row_off == 0 && row_cnt == full_N) {
            void* p = alloc_dev(tv.nbytes);
            stream.upload(store, tv, p);
            return p;
        }
        std::vector<uint16_t> full((size_t)full_N * (size_t)K);
        store.read_tensor(tv, full.data());
        if (tv.dtype == "F16") {
            for (uint16_t& v : full) v = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(v));
        }
        const size_t bytes = (size_t)row_cnt * (size_t)K * sizeof(uint16_t);
        void* p = alloc_dev(bytes);
        l0_.h2d(p, full.data() + (size_t)row_off * (size_t)K, bytes);
        l0_.sync();
        return p;
    };
    auto unpack_exl3_to_bf16 = [&](const std::string& prefix, int crop_N, int crop_K,
                                   int& out_N, int& out_K) -> std::vector<uint16_t> {
        if (store.has(prefix + ".mul1")) {
            const auto& mk = store.get(prefix + ".mul1");
            std::vector<uint8_t> mk_b(mk.nbytes);
            store.read_tensor(mk, mk_b.data());
            hy41_exl3_check_mul1_marker(mk_b.data(), mk_b.size(), prefix);
        }
        const auto& tr = store.get(prefix + ".trellis");
        const auto& su_tv = store.get(prefix + ".suh");
        const auto& sv_tv = store.get(prefix + ".svh");
        const int full_K = (int)tr.shape[0] * 16;
        const int full_N = (int)tr.shape[1] * 16;
        const int bits2 = (int)tr.shape[2] / 8;
        out_K = (crop_K > 0) ? crop_K : full_K;
        out_N = (crop_N > 0) ? crop_N : full_N;

        std::vector<uint16_t> raw_tr(tr.nbytes / sizeof(uint16_t));
        std::vector<uint16_t> su_u16((size_t)full_K);
        std::vector<uint16_t> sv_u16((size_t)full_N);
        store.read_tensor(tr, raw_tr.data());
        store.read_tensor(su_tv, su_u16.data());
        store.read_tensor(sv_tv, sv_u16.data());
        std::vector<float> su_f32((size_t)full_K);
        std::vector<float> sv_f32((size_t)full_N);
        for (int i = 0; i < full_K; ++i) su_f32[(size_t)i] = exl3_f16_to_f32(su_u16[(size_t)i]);
        for (int i = 0; i < full_N; ++i) sv_f32[(size_t)i] = exl3_f16_to_f32(sv_u16[(size_t)i]);

        std::vector<uint16_t> out((size_t)out_N * (size_t)out_K);
        const int n_thr = std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / std::max(1, tp_plan_.tp_size)));
        exl3_unpack_matrix_bf16_crop(raw_tr.data(), su_f32.data(), sv_f32.data(),
                                     full_K, full_N, out_K, out_N, bits2, out.data(), n_thr);
        return out;
    };
    auto upload_slice_f32 = [&](const std::string& name, int off, int cnt) -> void* {
        const auto& tv = store.get(name);
        if (tv.dtype != "F32") throw std::runtime_error("hy_v4_flash: expected F32 at " + name);
        const int full = (int)(tv.nbytes / sizeof(float));
        if (off == 0 && cnt == full) {
            void* p = alloc_dev(tv.nbytes);
            stream.upload(store, tv, p);
            return p;
        }
        std::vector<float> buf((size_t)full);
        store.read_tensor(tv, buf.data());
        void* p = alloc_dev((size_t)cnt * sizeof(float));
        l0_.h2d(p, buf.data() + off, (size_t)cnt * sizeof(float));
        l0_.sync();
        return p;
    };

    auto load_exl3_dense_linear = [&](const std::string& prefix, int row_off, int row_cnt,
                                      int col_off, int col_cnt) -> Hy41Exl3DenseLinear {
        if (store.has(prefix + ".mul1")) {
            const auto& mk = store.get(prefix + ".mul1");
            std::vector<uint8_t> mk_b(mk.nbytes);
            store.read_tensor(mk, mk_b.data());
            hy41_exl3_check_mul1_marker(mk_b.data(), mk_b.size(), prefix);
        }
        const auto& tr = store.get(prefix + ".trellis");
        const auto& su_tv = store.get(prefix + ".suh");
        const auto& sv_tv = store.get(prefix + ".svh");
        const int full_K = (int)tr.shape[0] * 16;
        const int full_N = (int)tr.shape[1] * 16;
        const int bits2 = (int)tr.shape[2] / 8;
        const int nw16 = 8 * bits2;
        const int N = (row_cnt > 0) ? row_cnt : full_N;
        const int K = (col_cnt > 0) ? col_cnt : full_K;
        const bool is_sliced = (row_off != 0 || N != full_N || col_off != 0 || K != full_K);

        std::vector<uint16_t> raw_full(tr.nbytes / sizeof(uint16_t));
        store.read_tensor(tr, raw_full.data());
        std::vector<uint16_t> raw_sub;
        const uint16_t* tr_ptr = raw_full.data();
        if (is_sliced) {
            const int full_tn = full_N / 16;
            const int sub_tk = K / 16;
            const int sub_tn = N / 16;
            const int kt0 = col_off / 16;
            const int nt0 = row_off / 16;
            raw_sub.resize((size_t)sub_tk * (size_t)sub_tn * (size_t)nw16);
            for (int kt = 0; kt < sub_tk; ++kt) {
                const size_t src_off = ((size_t)(kt0 + kt) * (size_t)full_tn + (size_t)nt0) * (size_t)nw16;
                const size_t dst_off = (size_t)kt * (size_t)sub_tn * (size_t)nw16;
                std::memcpy(raw_sub.data() + dst_off, raw_full.data() + src_off,
                            (size_t)sub_tn * (size_t)nw16 * sizeof(uint16_t));
            }
            tr_ptr = raw_sub.data();
        }

        const size_t words = exl3_supertile_words(K, N, bits2);
        std::vector<uint32_t> packed(words);
        const int n_thr = std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / std::max(1, tp_plan_.tp_size)));
        exl3_pack_supertile_into(tr_ptr, K, N, bits2, packed.data(), n_thr);

        std::vector<uint16_t> su_full((size_t)full_K);
        std::vector<uint16_t> sv_full((size_t)full_N);
        store.read_tensor(su_tv, su_full.data());
        store.read_tensor(sv_tv, sv_full.data());

        Hy41Exl3DenseLinear dl;
        dl.N = N;
        dl.K = K;
        dl.bits2 = bits2;
        dl.apply_h128 = 1;
        dl.w_pack = alloc_dev(words * sizeof(uint32_t));
        dl.suh = alloc_dev((size_t)K * sizeof(uint16_t));
        dl.svh = alloc_dev((size_t)N * sizeof(uint16_t));
        l0_.h2d(dl.w_pack, packed.data(), words * sizeof(uint32_t));
        l0_.h2d(dl.suh, su_full.data() + col_off, (size_t)K * sizeof(uint16_t));
        l0_.h2d(dl.svh, sv_full.data() + row_off, (size_t)N * sizeof(uint16_t));
        l0_.sync();
        return dl;
    };

    auto load_linear = [&](const std::string& prefix, bool allow_fp8, bool load_bias = false,
                           bool allow_int8 = false, int row_off = 0, int row_cnt = -1,
                           int col_off = 0, int col_cnt = -1, int expected_full_N = -1) -> Hy41Linear {
        Hy41Linear lin;
        if (xefitq_active_ && !load_bias && XeFitqV4Linear::has_layer(store, prefix)) {
            XeFitqV4ShardSpec shard{};
            if (tp_plan_.tp_size > 1) {
                if (row_cnt > 0 && row_off >= 0 && (col_cnt <= 0)) {
                    shard = XeFitqV4ShardSpec{XeFitqV4ShardAxis::RowN, tp_plan_.tp_rank, tp_plan_.tp_size};
                } else if (col_cnt > 0 && col_off >= 0 && (row_cnt <= 0)) {
                    shard = XeFitqV4ShardSpec{XeFitqV4ShardAxis::ColK, tp_plan_.tp_rank, tp_plan_.tp_size};
                }
            }
            auto xfl = std::make_shared<XeFitqV4Linear>();
            xfl->load(l0_, store, &stream, prefix, shard);
            lin.N = static_cast<int>(xfl->slice.row_count);
            lin.K = static_cast<int>(xfl->slice.col_count);
            lin.xefitq = std::move(xfl);
            return lin;
        }
        if (store.has(prefix + ".trellis")) {
            const auto& tr = store.get(prefix + ".trellis");
            const int full_K = (int)tr.shape[0] * 16;
            const int full_N = (int)tr.shape[1] * 16;
            const int N = (row_cnt > 0) ? row_cnt : ((expected_full_N > 0) ? expected_full_N : full_N);
            const int K = (col_cnt > 0) ? col_cnt : full_K;
            if (expected_full_N < 0 && !load_bias && (N % 128 == 0) && (K % 128 == 0) &&
                (row_off % 128 == 0) && (col_off % 128 == 0)) {
                lin.N = N;
                lin.K = K;
                lin.exl3 = load_exl3_dense_linear(prefix, row_off, row_cnt, col_off, col_cnt);
                return lin;
            }
            int uN = 0, uK = 0;
            std::vector<uint16_t> full_w = unpack_exl3_to_bf16(prefix, expected_full_N, -1, uN, uK);
            const bool is_sliced = (row_off != 0 || N != uN || col_off != 0 || K != uK);
            lin.N = N;
            lin.K = K;
            std::vector<uint16_t> sub_w;
            const uint16_t* src_ptr = full_w.data();
            if (is_sliced) {
                sub_w.resize((size_t)N * (size_t)K);
                for (int r = 0; r < N; ++r) {
                    std::memcpy(sub_w.data() + (size_t)r * (size_t)K,
                                full_w.data() + (size_t)(row_off + r) * (size_t)uK + (size_t)col_off,
                                (size_t)K * sizeof(uint16_t));
                }
                src_ptr = sub_w.data();
            }
            const bool do_i8 = allow_int8 && opt_.int8_dense && (K % 128 == 0);
            if (do_i8) {
                lin.is_int8 = true;
                lin.i8_group_size = 128;
                const Hy41Int8Weight q = quantize_bf16_to_int8(src_ptr, N, K, 128);
                lin.w = alloc_dev(q.weight_bytes());
                lin.scale_f32 = alloc_dev(q.scale_bytes());
                const int ksb = (K + 127) / 128;
                std::vector<float> scales_t((size_t)ksb * (size_t)N);
                for (int r = 0; r < N; ++r) {
                    for (int kb = 0; kb < ksb; ++kb) {
                        scales_t[(size_t)kb * (size_t)N + (size_t)r] = q.scales[(size_t)r * (size_t)ksb + (size_t)kb];
                    }
                }
                lin.scale_f32_t = alloc_dev(scales_t.size() * sizeof(float));
                l0_.h2d(lin.w, q.data.data(), q.weight_bytes());
                l0_.h2d(lin.scale_f32, q.scales.data(), q.scale_bytes());
                l0_.h2d(lin.scale_f32_t, scales_t.data(), scales_t.size() * sizeof(float));
                l0_.sync();
            } else {
                lin.w = alloc_dev((size_t)N * (size_t)K * sizeof(uint16_t));
                l0_.h2d(lin.w, src_ptr, (size_t)N * (size_t)K * sizeof(uint16_t));
                l0_.sync();
            }
            if (load_bias && store.has(prefix + ".bias")) {
                lin.bias = upload_tensor(prefix + ".bias", "BF16");
            }
            return lin;
        }
        const auto& wtv = store.get(prefix + ".weight");
        if (wtv.shape.size() != 2) throw std::runtime_error("hy_v4_flash: linear " + prefix + " must be 2D");
        const int full_N = (int)wtv.shape[0];
        const int full_K = (int)wtv.shape[1];
        const int N = (row_cnt > 0) ? row_cnt : full_N;
        const int K = (col_cnt > 0) ? col_cnt : full_K;
        const bool is_sliced = (row_off != 0 || N != full_N || col_off != 0 || K != full_K);
        lin.N = N;
        lin.K = K;

        if (wtv.dtype == "F8_E4M3") {
            if (!allow_fp8) throw std::runtime_error("hy_v4_flash: unexpected FP8 weight at " + prefix);
            lin.is_fp8 = true;
            const auto& stv = store.get(prefix + ".weight_scale");
            if (stv.dtype != "BF16") throw std::runtime_error("hy_v4_flash: expected BF16 scale at " + prefix);
            const int full_sn = (full_N + 127) / 128;
            const int full_sk = (full_K + 127) / 128;
            const int sn = (N + 127) / 128;
            const int sk = (K + 127) / 128;

            if (!is_sliced) {
                lin.w = alloc_dev(wtv.nbytes);
                stream.upload(store, wtv, lin.w);
                lin.scale = alloc_dev(stv.nbytes);
                stream.upload(store, stv, lin.scale);
                const size_t n_sc = stv.nbytes / sizeof(uint16_t);
                std::vector<uint16_t> bf_sc(n_sc);
                store.read_tensor(stv, bf_sc.data());
                std::vector<float> f32_sc(n_sc);
                for (size_t i = 0; i < n_sc; ++i) f32_sc[i] = hy41_bf16_to_f32(bf_sc[i]);
                lin.scale_f32 = alloc_dev(n_sc * sizeof(float));
                l0_.h2d(lin.scale_f32, f32_sc.data(), n_sc * sizeof(float));
                l0_.sync();
            } else {
                std::vector<uint8_t> full_w(wtv.nbytes);
                store.read_tensor(wtv, full_w.data());
                std::vector<uint8_t> sub_w((size_t)N * (size_t)K);
                for (int r = 0; r < N; ++r) {
                    std::memcpy(sub_w.data() + (size_t)r * (size_t)K,
                                full_w.data() + (size_t)(row_off + r) * (size_t)full_K + (size_t)col_off,
                                (size_t)K);
                }
                lin.w = alloc_dev(sub_w.size());
                l0_.h2d(lin.w, sub_w.data(), sub_w.size());
                l0_.sync();

                std::vector<uint16_t> full_sc((size_t)full_sn * (size_t)full_sk);
                store.read_tensor(stv, full_sc.data());
                std::vector<uint16_t> sub_sc((size_t)sn * (size_t)sk);
                std::vector<float> sub_sc_f32((size_t)sn * (size_t)sk);
                const int sr0 = row_off / 128;
                const int sc0 = col_off / 128;
                for (int r = 0; r < sn; ++r) {
                    for (int c = 0; c < sk; ++c) {
                        const uint16_t v = full_sc[(size_t)(sr0 + r) * (size_t)full_sk + (size_t)(sc0 + c)];
                        sub_sc[(size_t)r * (size_t)sk + (size_t)c] = v;
                        sub_sc_f32[(size_t)r * (size_t)sk + (size_t)c] = hy41_bf16_to_f32(v);
                    }
                }
                lin.scale = alloc_dev(sub_sc.size() * sizeof(uint16_t));
                lin.scale_f32 = alloc_dev(sub_sc_f32.size() * sizeof(float));
                l0_.h2d(lin.scale, sub_sc.data(), sub_sc.size() * sizeof(uint16_t));
                l0_.h2d(lin.scale_f32, sub_sc_f32.data(), sub_sc_f32.size() * sizeof(float));
                l0_.sync();
            }
        } else if (wtv.dtype == "BF16" || wtv.dtype == "F16") {
            const bool do_i8 = allow_int8 && opt_.int8_dense && (K % 128 == 0);
            if (wtv.dtype == "BF16" && !is_sliced && !do_i8) {
                lin.w = alloc_dev(wtv.nbytes);
                stream.upload(store, wtv, lin.w);
            } else {
                std::vector<uint16_t> full_w((size_t)full_N * (size_t)full_K);
                store.read_tensor(wtv, full_w.data());
                if (wtv.dtype == "F16") {
                    for (uint16_t& v : full_w) v = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(v));
                }
                std::vector<uint16_t> sub_w;
                const uint16_t* src_ptr = full_w.data();
                if (is_sliced) {
                    sub_w.resize((size_t)N * (size_t)K);
                    for (int r = 0; r < N; ++r) {
                        std::memcpy(sub_w.data() + (size_t)r * (size_t)K,
                                    full_w.data() + (size_t)(row_off + r) * (size_t)full_K + (size_t)col_off,
                                    (size_t)K * sizeof(uint16_t));
                    }
                    src_ptr = sub_w.data();
                }
                if (do_i8) {
                    lin.is_int8 = true;
                    lin.i8_group_size = 128;
                    const Hy41Int8Weight q = quantize_bf16_to_int8(src_ptr, N, K, 128);
                    lin.w = alloc_dev(q.weight_bytes());
                    lin.scale_f32 = alloc_dev(q.scale_bytes());
                    const int ksb = (K + 127) / 128;
                    std::vector<float> scales_t((size_t)ksb * (size_t)N);
                    for (int r = 0; r < N; ++r) {
                        for (int kb = 0; kb < ksb; ++kb) {
                            scales_t[(size_t)kb * (size_t)N + (size_t)r] = q.scales[(size_t)r * (size_t)ksb + (size_t)kb];
                        }
                    }
                    lin.scale_f32_t = alloc_dev(scales_t.size() * sizeof(float));
                    l0_.h2d(lin.w, q.data.data(), q.weight_bytes());
                    l0_.h2d(lin.scale_f32, q.scales.data(), q.scale_bytes());
                    l0_.h2d(lin.scale_f32_t, scales_t.data(), scales_t.size() * sizeof(float));
                    l0_.sync();
                } else {
                    lin.w = alloc_dev((size_t)N * (size_t)K * sizeof(uint16_t));
                    l0_.h2d(lin.w, src_ptr, (size_t)N * (size_t)K * sizeof(uint16_t));
                    l0_.sync();
                }
            }
        } else {
            throw std::runtime_error("hy_v4_flash: unsupported weight dtype " + wtv.dtype + " at " + prefix);
        }
        if (load_bias && store.has(prefix + ".bias")) {
            lin.bias = upload_tensor(prefix + ".bias", "BF16");
        }
        return lin;
    };

    if (is_first_stage()) {
        const char* dfly_env = std::getenv("XE_HY41_DFLY_DIR");
        const bool dfly_tp2 = (tp_plan_.tp_size == 2 && tp_comm_ != nullptr && tp_comm_->p2p_enabled() &&
                               !env_flag_on("XE_HY41_NO_DFLY_TP2"));
        const bool need_gpu_embed =
            (opt_.enable_dfly && (cfg_.dfly.enabled || (dfly_env && dfly_env[0] != '\0')) &&
             is_last_stage() && (tp_plan_.tp_rank == 0 || dfly_tp2)) ||
            (is_last_stage() && target_graph_.enabled());
        const bool use_host_embed = (exl3_det_.is_exl3 || env_flag_on("XE_HY41_HOST_EMBED"));
        if (use_host_embed && need_gpu_embed) {
            // GPU-readable pinned Host USM embed_tokens: zero VRAM (saves 708 MiB/GPU for EXL3 experts!)
            // while remaining directly readable by k_embed_ (inside L0 graphs) and Hy41DflyDrafter (~1.8 us).
            const auto& etv = store.get("model.embed_tokens.weight");
            h_embed_tokens_pinned_ = l0_.alloc_host(etv.nbytes, 4096);
            store.read_tensor(etv, h_embed_tokens_pinned_);
            if (etv.dtype == "F16") {
                auto* ptr = static_cast<uint16_t*>(h_embed_tokens_pinned_);
                const size_t n = etv.nbytes / sizeof(uint16_t);
                for (size_t i = 0; i < n; ++i) ptr[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(ptr[i]));
            }
            embed_tokens_ = h_embed_tokens_pinned_;
            std::fprintf(stderr, "[Hy4.1] rank=%d using pinned Host-USM embed_tokens (saved %.2f GiB VRAM)\n",
                         tp_plan_.tp_rank, (double)etv.nbytes / (1024.0 * 1024.0 * 1024.0));
        } else if (use_host_embed) {
            const auto& etv = store.get("model.embed_tokens.weight");
            h_embed_tokens_.resize(etv.nbytes / sizeof(uint16_t));
            store.read_tensor(etv, h_embed_tokens_.data());
            if (etv.dtype == "F16") {
                for (uint16_t& v : h_embed_tokens_) v = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(v));
            }
            std::fprintf(stderr, "[Hy4.1] rank=%d using host-RAM embed_tokens (saved %.2f GiB VRAM)\n",
                         tp_plan_.tp_rank, (double)etv.nbytes / (1024.0 * 1024.0 * 1024.0));
        } else {
            embed_tokens_ = upload_tensor("model.embed_tokens.weight", "BF16");
        }
    }
    if (is_last_stage()) {
        hc_head_.fn = upload_tensor("model.hc_head.hc_head_fn", "F32");
        hc_head_.base = upload_tensor("model.hc_head.hc_head_base", "F32");
        hc_head_.scale = upload_tensor("model.hc_head.hc_head_scale", "F32");
        final_norm_ = upload_tensor("model.norm.weight", "BF16");

        if (store.has("lm_head.trellis")) {
            if ((tp_plan_.vocab_offset % 128 == 0) && (tp_plan_.local_vocab % 128 == 0) && (cfg_.hidden_size % 128 == 0)) {
                lm_head_exl3_ = load_exl3_dense_linear("lm_head", tp_plan_.vocab_offset, tp_plan_.local_vocab, 0, cfg_.hidden_size);
            } else {
                int lm_N = 0, lm_K = 0;
                std::vector<uint16_t> full_lm = unpack_exl3_to_bf16("lm_head", cfg_.vocab_size, cfg_.hidden_size, lm_N, lm_K);
                const uint16_t* slice = full_lm.data() + (size_t)tp_plan_.vocab_offset * (size_t)cfg_.hidden_size;
                if (opt_.int8_dense && (cfg_.hidden_size % 128 == 0)) {
                    const Hy41Int8Weight q = quantize_bf16_to_int8(slice, tp_plan_.local_vocab, cfg_.hidden_size, 128);
                    lm_head_i8_ = alloc_dev(q.weight_bytes());
                    lm_head_i8_scale_ = alloc_dev(q.scale_bytes());
                    l0_.h2d(lm_head_i8_, q.data.data(), q.weight_bytes());
                    l0_.h2d(lm_head_i8_scale_, q.scales.data(), q.scale_bytes());
                    l0_.sync();
                } else {
                    const size_t bytes = (size_t)tp_plan_.local_vocab * (size_t)cfg_.hidden_size * sizeof(uint16_t);
                    lm_head_ = alloc_dev(bytes);
                    l0_.h2d(lm_head_, slice, bytes);
                    l0_.sync();
                }
            }
        } else {
            const auto& ltv = store.get("lm_head.weight");
            if (opt_.int8_dense && (cfg_.hidden_size % 128 == 0)) {
                std::vector<uint16_t> full_lm((size_t)cfg_.vocab_size * (size_t)cfg_.hidden_size);
                store.read_tensor(ltv, full_lm.data());
                if (ltv.dtype == "F16") {
                    for (uint16_t& v : full_lm) v = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(v));
                }
                const uint16_t* slice = full_lm.data() + (size_t)tp_plan_.vocab_offset * (size_t)cfg_.hidden_size;
                const Hy41Int8Weight q = quantize_bf16_to_int8(slice, tp_plan_.local_vocab, cfg_.hidden_size, 128);
                lm_head_i8_ = alloc_dev(q.weight_bytes());
                lm_head_i8_scale_ = alloc_dev(q.scale_bytes());
                l0_.h2d(lm_head_i8_, q.data.data(), q.weight_bytes());
                l0_.h2d(lm_head_i8_scale_, q.scales.data(), q.scale_bytes());
                l0_.sync();
            } else {
                lm_head_ = upload_row_slice_bf16("lm_head.weight", tp_plan_.vocab_offset, tp_plan_.local_vocab);
            }
        }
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
    SafetensorsStore engram_sidecar_store;
    bool use_engram_sidecar = false;
    if (!opt_.disable_engram && !cfg_.engram_layer_indices.empty()) {
        const std::string base_probe = "model.layers." + std::to_string(cfg_.engram_layer_indices.front()) +
                                       ".engram_layer.multi_head_embedding.embedding";
        const std::string probe = base_probe + ".weight";
        const std::string trellis_probe = base_probe + ".trellis";
        if (!store.has(probe) && !store.has(trellis_probe)) {
            const char* edir = std::getenv("XE_HY41_ENGRAM_DIR");
            if (edir && edir[0] != '\0') {
                engram_sidecar_store.open_dir(edir);
                if (engram_sidecar_store.has(probe) || engram_sidecar_store.has(trellis_probe)) {
                    use_engram_sidecar = true;
                    std::fprintf(stderr, "[Hy4.1] rank=%d using Engram sidecar from %s\n",
                                 tp_plan_.tp_rank, edir);
                }
            }
            if (!use_engram_sidecar) {
                const std::string ngram_file = model_dir_ + "/ngram_embedding.safetensors";
                if (std::filesystem::exists(ngram_file)) {
                    engram_sidecar_store.open_file(ngram_file);
                    if (engram_sidecar_store.has(trellis_probe) || engram_sidecar_store.has(probe)) {
                        use_engram_sidecar = true;
                        if (tp_plan_.tp_rank == 0) {
                            std::fprintf(stderr, "[Hy4.1] using EXL3 exl3_ngram_trellis Engram sidecar %s\n",
                                         ngram_file.c_str());
                        }
                    }
                }
            }
            if (!use_engram_sidecar) {
                std::fprintf(stderr, "[Hy4.1] ngram_embedding not found; disabling Engram\n");
                opt_.disable_engram = true;
            }
        }
    }
    const SafetensorsStore& estore = use_engram_sidecar ? engram_sidecar_store : store;
    layers_.resize((size_t)cfg_.num_hidden_layers);

    for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
        Hy41LayerWeights& lw = layers_[(size_t)L];
        const auto& tsp = tp_plan_.layers[(size_t)L];
        lw.layer_idx = L;
        lw.is_swa = cfg_.is_swa_layer[(size_t)L];
        lw.is_moe = cfg_.is_moe_layer[(size_t)L];
        lw.engram_idx = cfg_.engram_index(L);

        const std::string p = "model.layers." + std::to_string(L);
        if (lw.engram_idx >= 0 && !opt_.disable_engram) {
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
        lw.q_a_proj = load_linear(p + ".self_attn.q_a_proj", false, false, true);
        lw.q_a_layernorm = upload_tensor(p + ".self_attn.q_a_layernorm.weight", "BF16");
        lw.q_b_proj = load_linear(p + ".self_attn.q_b_proj", fp8_ok, false, true,
                                  tsp.qb_row_off, tsp.qb_rows, 0, -1);
        lw.kv_a_proj_with_mqa = load_linear(p + ".self_attn.kv_a_proj_with_mqa", false, false, true,
                                            0, -1, 0, -1, cfg_.kv_latent_dim());
        lw.kv_a_layernorm = upload_tensor(p + ".self_attn.kv_a_layernorm.weight", "BF16");
        {
            const auto& ktv = store.get(p + ".self_attn.kv_b_proj.weight");
            if ((ktv.dtype != "BF16" && ktv.dtype != "F16") || ktv.shape.size() != 2) {
                throw std::runtime_error("hy_v4_flash: expected 2D BF16/F16 kv_b_proj.weight");
            }
            const int full_N = (int)ktv.shape[0];
            const int kv_lora = (int)ktv.shape[1];
            const int nope_d = cfg_.qk_nope_head_dim;
            const int v_d = cfg_.v_head_dim;
            const int head_stride = nope_d + v_d;
            const int n_lh = tsp.local_heads;
            std::vector<uint16_t> full((size_t)full_N * (size_t)kv_lora);
            store.read_tensor(ktv, full.data());
            if (ktv.dtype == "F16") {
                for (uint16_t& v : full) v = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(v));
            }
            const uint16_t* slice = full.data() + (size_t)tsp.kvb_row_off * (size_t)kv_lora;
            std::vector<uint16_t> wk_t((size_t)n_lh * (size_t)kv_lora * (size_t)nope_d);
            std::vector<uint16_t> wv((size_t)n_lh * (size_t)v_d * (size_t)kv_lora);
            for (int h = 0; h < n_lh; ++h) {
                const uint16_t* hsrc = slice + (size_t)h * (size_t)head_stride * (size_t)kv_lora;
                uint16_t* wkt_h = wk_t.data() + (size_t)h * (size_t)kv_lora * (size_t)nope_d;
                for (int d = 0; d < nope_d; ++d) {
                    const uint16_t* row_d = hsrc + (size_t)d * (size_t)kv_lora;
                    for (int c = 0; c < kv_lora; ++c) {
                        wkt_h[(size_t)c * (size_t)nope_d + (size_t)d] = row_d[c];
                    }
                }
                std::memcpy(wv.data() + (size_t)h * (size_t)v_d * (size_t)kv_lora,
                            hsrc + (size_t)nope_d * (size_t)kv_lora,
                            (size_t)v_d * (size_t)kv_lora * sizeof(uint16_t));
            }
            lw.kv_b_wk_t = alloc_dev(wk_t.size() * sizeof(uint16_t));
            lw.kv_b_wv = alloc_dev(wv.size() * sizeof(uint16_t));
            l0_.h2d(lw.kv_b_wk_t, wk_t.data(), wk_t.size() * sizeof(uint16_t));
            l0_.h2d(lw.kv_b_wv, wv.data(), wv.size() * sizeof(uint16_t));
            l0_.sync();
        }
        lw.linear_gate = load_linear(p + ".self_attn.linear_gate", fp8_ok, false, true,
                                     tsp.gate_row_off, tsp.gate_rows, 0, -1);
        lw.o_proj = load_linear(p + ".self_attn.o_proj", fp8_ok, false, true,
                                0, -1, tsp.o_col_off, tsp.o_cols);
        lw.learnable_sink = upload_slice_f32(p + ".self_attn.learnable_sink_param", tsp.head_offset, tsp.local_heads);

        const int kv_cap = lw.is_swa ? swa_ring_cap_ : max_seq_;
        lw.kv_cache = alloc_dev((size_t)kv_cap * (size_t)cfg_.kv_latent_dim() * sizeof(uint16_t));

        if (!lw.is_swa) {
            const std::string ip = p + ".self_attn.compressed_indexer";
            lw.indexer.query_proj = load_linear(ip + ".query_projection", false, false, false);
            lw.indexer.head_w_proj = load_linear(ip + ".head_weight_projection", false, false, false);
            lw.indexer.token_key_proj = load_linear(ip + ".token_key_projection", false, false, false);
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

            auto pick_e_store = [&](const std::string& name) -> const SafetensorsStore& {
                return store.has(name) ? store : estore;
            };
            auto has_e = [&](const std::string& name) -> bool {
                return store.has(name) || estore.has(name);
            };
            auto read_bf16_from_e = [&](const std::string& name, uint16_t* dst, size_t count) {
                const SafetensorsStore& src = pick_e_store(name);
                const auto& tv = src.get(name);
                if (tv.nbytes != count * sizeof(uint16_t)) {
                    throw std::runtime_error("hy_v4_flash: Engram tensor byte size mismatch for " + name);
                }
                src.read_tensor(tv, dst);
                if (tv.dtype == "F16") {
                    for (size_t i = 0; i < count; ++i) dst[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(dst[i]));
                }
            };
            auto upload_bf16_from_e = [&](const std::string& name) -> void* {
                const SafetensorsStore& src = pick_e_store(name);
                const auto& tv = src.get(name);
                const size_t count = tv.nbytes / sizeof(uint16_t);
                std::vector<uint16_t> buf(count);
                read_bf16_from_e(name, buf.data(), count);
                void* ptr = alloc_dev(tv.nbytes);
                l0_.h2d(ptr, buf.data(), tv.nbytes);
                l0_.sync();
                return ptr;
            };
            auto load_e_linear = [&](const std::string& pfx) -> Hy41Linear {
                Hy41Linear lin;
                const SafetensorsStore& src = pick_e_store(pfx + ".weight");
                const auto& wtv = src.get(pfx + ".weight");
                lin.N = (int)wtv.shape[0];
                lin.K = (int)wtv.shape[1];
                lin.w = upload_bf16_from_e(pfx + ".weight");
                if (has_e(pfx + ".bias")) lin.bias = upload_bf16_from_e(pfx + ".bias");
                return lin;
            };

            if (has_e(ep + ".head_norm.weight")) {
                lw.engram.lookup_per_head_norms = upload_bf16_from_e(ep + ".head_norm.weight");
            } else {
                std::vector<uint16_t> stacked_hn((size_t)n_heads * (size_t)hdim);
                for (int h = 0; h < n_heads; ++h) {
                    read_bf16_from_e(ep + ".lookup_per_head_norms." + std::to_string(h) + ".weight",
                                     stacked_hn.data() + (size_t)h * (size_t)hdim, (size_t)hdim);
                }
                lw.engram.lookup_per_head_norms = alloc_dev(stacked_hn.size() * sizeof(uint16_t));
                l0_.h2d(lw.engram.lookup_per_head_norms, stacked_hn.data(), stacked_hn.size() * sizeof(uint16_t));
                l0_.sync();
            }

            lw.engram.value_proj = load_e_linear(ep + ".value_proj");
            if (has_e(ep + ".key_proj.weight")) {
                // Compact EXL3 checkpoint layout: stacked [hc_mult * H, K] key_proj, [hc_mult, H] norms & branch_scales.
                lw.engram.key_projs_stacked = load_e_linear(ep + ".key_proj");
                lw.engram.norm_key = upload_bf16_from_e(ep + ".norm_key.weight");
                lw.engram.norm_query = upload_bf16_from_e(ep + ".norm_query.weight");
                lw.engram.hc_scales = upload_bf16_from_e(ep + ".branch_scales");
                lw.engram.pre_gamma = upload_bf16_from_e(ep + ".unified_pre_gamma");
            } else {
                std::vector<uint16_t> st_nk((size_t)cfg_.hc_mult * (size_t)cfg_.hidden_size);
                std::vector<uint16_t> st_nq((size_t)cfg_.hc_mult * (size_t)cfg_.hidden_size);
                std::vector<uint16_t> st_hs((size_t)cfg_.hc_mult * (size_t)cfg_.hidden_size);
                const SafetensorsStore& k0s = pick_e_store(ep + ".key_projs.0.weight");
                const auto& k0tv = k0s.get(ep + ".key_projs.0.weight");
                const int kp_N = (int)k0tv.shape[0];
                const int kp_K = (int)k0tv.shape[1];
                const bool kp_has_bias = has_e(ep + ".key_projs.0.bias");
                std::vector<uint16_t> st_kw((size_t)cfg_.hc_mult * (size_t)kp_N * (size_t)kp_K);
                std::vector<uint16_t> st_kb(kp_has_bias ? (size_t)cfg_.hc_mult * (size_t)kp_N : 0);
                for (int s = 0; s < cfg_.hc_mult; ++s) {
                    const std::string kp_pfx = ep + ".key_projs." + std::to_string(s);
                    read_bf16_from_e(kp_pfx + ".weight",
                                     st_kw.data() + (size_t)s * (size_t)kp_N * (size_t)kp_K,
                                     (size_t)kp_N * (size_t)kp_K);
                    if (kp_has_bias) {
                        read_bf16_from_e(kp_pfx + ".bias",
                                         st_kb.data() + (size_t)s * (size_t)kp_N,
                                         (size_t)kp_N);
                    }
                    read_bf16_from_e(ep + ".norm_key." + std::to_string(s) + ".weight",
                                     st_nk.data() + (size_t)s * (size_t)cfg_.hidden_size, (size_t)cfg_.hidden_size);
                    read_bf16_from_e(ep + ".norm_query." + std::to_string(s) + ".weight",
                                     st_nq.data() + (size_t)s * (size_t)cfg_.hidden_size, (size_t)cfg_.hidden_size);
                    read_bf16_from_e(ep + ".unified_per_hc_scales." + std::to_string(s),
                                     st_hs.data() + (size_t)s * (size_t)cfg_.hidden_size, (size_t)cfg_.hidden_size);
                }
                lw.engram.key_projs_stacked.N = cfg_.hc_mult * kp_N;
                lw.engram.key_projs_stacked.K = kp_K;
                lw.engram.key_projs_stacked.w = alloc_dev(st_kw.size() * sizeof(uint16_t));
                if (kp_has_bias) {
                    lw.engram.key_projs_stacked.bias = alloc_dev(st_kb.size() * sizeof(uint16_t));
                }
                lw.engram.norm_key = alloc_dev(st_nk.size() * sizeof(uint16_t));
                lw.engram.norm_query = alloc_dev(st_nq.size() * sizeof(uint16_t));
                lw.engram.hc_scales = alloc_dev(st_hs.size() * sizeof(uint16_t));
                lw.engram.pre_gamma = upload_bf16_from_e(ep + ".unified_pre_gamma");
                {
                    L0Runtime::DmaUnwindGuard dma_guard(l0_);
                    l0_.h2d(lw.engram.key_projs_stacked.w, st_kw.data(), st_kw.size() * sizeof(uint16_t));
                    l0_.sync();
                    if (kp_has_bias) {
                        l0_.h2d(lw.engram.key_projs_stacked.bias, st_kb.data(), st_kb.size() * sizeof(uint16_t));
                        l0_.sync();
                    }
                    l0_.h2d(lw.engram.norm_key, st_nk.data(), st_nk.size() * sizeof(uint16_t));
                    l0_.h2d(lw.engram.norm_query, st_nq.data(), st_nq.size() * sizeof(uint16_t));
                    l0_.h2d(lw.engram.hc_scales, st_hs.data(), st_hs.size() * sizeof(uint16_t));
                    l0_.sync();
                }
            }
        }

        if (!lw.is_moe) {
            lw.dense_gate = load_linear(p + ".mlp.gate_proj", false, false, true,
                                        tsp.dense_inter_off, tsp.dense_inter_local, 0, -1);
            lw.dense_up = load_linear(p + ".mlp.up_proj", false, false, true,
                                      tsp.dense_inter_off, tsp.dense_inter_local, 0, -1);
            lw.dense_down = load_linear(p + ".mlp.down_proj", false, false, true,
                                        0, -1, tsp.dense_inter_off, tsp.dense_inter_local);
        } else {
            lw.router_w = upload_tensor(p + ".mlp.gate.weight", "BF16");
            lw.router_bias = upload_tensor(p + ".mlp.gate.e_score_correction_bias", "F32");
            lw.routed_down_proj = load_linear(p + ".mlp.routed_expert_down_proj", false, false, true);
            lw.routed_up_proj = load_linear(p + ".mlp.routed_expert_up_proj", false, false, true);
            lw.shared_gate = load_linear(p + ".mlp.shared_experts.gate_proj", false, false, true,
                                         tsp.shared_inter_off, tsp.shared_inter_local, 0, -1);
            lw.shared_up = load_linear(p + ".mlp.shared_experts.up_proj", false, false, true,
                                       tsp.shared_inter_off, tsp.shared_inter_local, 0, -1);
            lw.shared_down = load_linear(p + ".mlp.shared_experts.down_proj", false, false, true,
                                         0, -1, tsp.shared_inter_off, tsp.shared_inter_local);
        }
    }

    if (!cfg_.engram_layer_indices.empty() && !opt_.disable_engram) {
        engram_hash_.init_from_config(cfg_, engram_luts);
        if (tp_plan_.tp_size <= 1 || tp_plan_.tp_rank == 0) {
            const bool allow_engram_prefault = (tp_plan_.tp_size > 1);
            engram_store_ = std::make_shared<Hy41EngramStore>(estore, cfg_, opt_.engram_cache_rows, allow_engram_prefault);
            const int n_heads = (cfg_.engram_max_ngram_size - 1) * cfg_.engram_n_head_per_ngram;
            engram_prefetch_ = Hy41EngramPrefetch::from_store_shared(engram_store_, n_heads);
        }
    }
    engram_sidecar_store.close_all();
}

void Hy41Engine::init_moe_tiers(const SafetensorsStore& store) {
    int n_moe_stage = 0;
    for (int L = layer_start_; L < layer_end_; ++L) {
        if (layers_[(size_t)L].is_moe) ++n_moe_stage;
    }
    if (n_moe_stage == 0) return;

    const int E = cfg_.n_routed_experts;
    const int owned_E = E / tp_plan_.tp_size;
    const int inter = cfg_.moe_intermediate_size;
    const int latent = cfg_.routed_expert_hidden_size;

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

    Dsv41AlignedBuffer probe_buf;
    probe_buf.reset(4096, 4096);
    auto open_shard = [&](uint32_t fidx) {
        if (shard_fds_buf_[fidx] >= 0) return;
        const std::string& path = store.file_path(fidx);
        shard_fds_buf_[fidx] = ::open(path.c_str(), O_RDONLY);
        if (shard_fds_buf_[fidx] < 0) throw std::runtime_error("hy_v4_flash: cannot open shard " + path);
        int fd_d = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd_d >= 0) {
            if (::pread(fd_d, probe_buf.data(), 4096, 0) >= 0) {
                shard_fds_dir_[fidx] = fd_d;
                shard_align_[fidx] = 4096;
            } else {
                ::close(fd_d);
            }
        }
    };

    std::vector<std::array<MoeColdRow, 4>> cold_layers;
    cold_layers.reserve((size_t)n_moe_stage);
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
        cold_layers.push_back(lw.cold_rows);
    }

    cold_pool_ = std::make_unique<Hy41ColdExpertPool>(
        std::move(cold_layers), expert_off_, expert_bytes_,
        shard_fds_buf_, shard_fds_dir_, shard_align_, 12, true);
    use_cpu_cold_ = !env_flag_on("XE_HY41_NO_CPU_COLD");
    if (use_cpu_cold_) {
        const int hw = std::max(2, (int)std::thread::hardware_concurrency());
        const int n_thr = std::max(2, std::min(12, hw / std::max(1, tp_plan_.tp_size)));
        cpu_cold_pool_ = std::make_unique<Hy41CpuColdMoePool>(n_thr);
    }
    if (!l0_.has_copy_engine()) (void)l0_.init_copy_engine(8);
    (void)bcs_mover_.init(l0_, true, 0);
    (void)bcs_ring_[0].init(l0_, true, 2);
    (void)bcs_ring_[1].init(l0_, true, 4);

    // Reserve 32-slot double-buffered streaming ring for zero-thrash prefill (~111 MiB)
    d_stream_ring_ = l0_.alloc_device((size_t)(2 * kStreamRingHalf) * expert_slot_bytes_, 4096);

    const int key_space = n_moe_stage * E;
    const int owned_total = n_moe_stage * owned_E;
    if (opt_.expert_vram_slots > 0) {
        vram_slots_ = std::min(opt_.expert_vram_slots, owned_total);
    } else {
        const uint64_t total_vram = l0_.total_vram_bytes_;
        const uint64_t used_vram = l0_.alloc_device_bytes_.load();
        const uint64_t headroom = (1600ull << 20) + (uint64_t)max_chunk_ * (1024ull << 10);
        const uint64_t avail = (total_vram > used_vram + headroom) ? (total_vram - used_vram - headroom) : (256ull << 20);
        vram_slots_ = (int)std::min<uint64_t>((uint64_t)owned_total, std::max<uint64_t>(64, avail / expert_slot_bytes_));
    }
    d_expert_slab_ = l0_.alloc_device((size_t)vram_slots_ * expert_slot_bytes_, 4096);
    vram_lru_ = std::make_unique<MoeHostTier>(key_space, vram_slots_);

    const int missing_experts = std::max(0, owned_total - vram_slots_);
    if (missing_experts > 0 && opt_.moe_host_gb != 0.0) {
        double host_gb = opt_.moe_host_gb;
        if (host_gb < 0.0) {
            const double miss_gb = (double)missing_experts * (double)expert_slot_bytes_ / (1024.0 * 1024.0 * 1024.0);
            host_gb = std::min(miss_gb, 32.0);
        }
        const uint64_t req_bytes = (uint64_t)(host_gb * 1024.0 * 1024.0 * 1024.0);
        const int want_slots = (int)std::min<uint64_t>((uint64_t)missing_experts, req_bytes / expert_slot_bytes_);
        if (want_slots > 0) {
            constexpr size_t kMaxChunkBytes = 2000ull << 20;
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
                host_lru_ = std::make_unique<MoeHostTier>(key_space, allocated);
            }
        }
    }

    if (!host_lru_) {
        staging_slots_ = 32;
        h_staging_slab_ = l0_.alloc_host((size_t)staging_slots_ * expert_slot_bytes_, 4096);
    }

    if (opt_.prewarm_experts && !env_flag_on("XE_HY41_NO_PREWARM")) {
        std::vector<int32_t> owned_keys;
        owned_keys.reserve((size_t)owned_total);
        for (int e = 0; e < E; ++e) {
            if (!tp_plan_.owns_expert(e)) continue;
            for (int l = 0; l < n_moe_stage; ++l) {
                owned_keys.push_back(l * E + e);
            }
        }
        auto res = cold_pool_->prewarm_experts(
            E, vram_lru_.get(), host_lru_.get(), host_chunks_, slots_per_host_chunk_, expert_slot_bytes_,
            [&](int vslot, const void* src_host, size_t nbytes) {
                void* dst_dev = (uint8_t*)d_expert_slab_ + (size_t)vslot * expert_slot_bytes_;
                l0_.h2d(dst_dev, src_host, nbytes);
            },
            [&]() { l0_.sync(); },
            owned_keys, 32);
        std::fprintf(stderr, "[Hy4.1] rank=%d prewarmed vram=%d host=%d experts in %.1f ms\n",
                     tp_plan_.tp_rank, res.vram_loaded, res.host_loaded, res.elapsed_ms);
    }
}

void Hy41Engine::init_xefitq_moe(const SafetensorsStore& store, const std::string& /*kernel_dir*/) {
    xf_moe_slabs_.assign(static_cast<size_t>(cfg_.num_hidden_layers), XeFitqMoeSlabLayout{});
    xf_moe_meta_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    const uint32_t Ldim = static_cast<uint32_t>(cfg_.routed_expert_hidden_size);
    const uint32_t Idim = static_cast<uint32_t>(cfg_.moe_intermediate_size);
    const uint32_t E = static_cast<uint32_t>(cfg_.n_routed_experts);
    for (int L = layer_start_; L < layer_end_; ++L) {
        if (!layers_[(size_t)L].is_moe) continue;
        const std::string ep = "model.layers." + std::to_string(L) + ".mlp.experts.0.";
        std::string hk = XeFitqV4Linear::find_header_key(store, ep + "gate_proj");
        if (hk.empty()) hk = XeFitqV4Linear::find_header_key(store, ep + "gate_up_proj");
        if (hk.empty()) continue;
        std::array<uint32_t, kXeFitqV4HeaderWords> raw_hdr{};
        store.read_tensor(store.get(hk), raw_hdr.data());
        XeFitqV4Header hdr{};
        std::string err;
        if (!parse_xefitq_v4_header(raw_hdr, hdr, &err)) {
            throw std::runtime_error("hy_v4_flash XeFITQ v4.1: invalid expert header '" + hk + "': " + err);
        }
        XeFitqMoeExpertShape shape{};
        shape.hidden_size = Ldim;
        shape.moe_inter = Idim;
        shape.bpw_n16 = hdr.n16;
        shape.bit1_suh = !hdr.suh_is_fp16();
        shape.share_gu_suh = true;
        const bool zero_pad = (shape.raw_payload_bytes() % kMoeIoAlign) == 0;
        xf_moe_slabs_[(size_t)L] = validate_odirect_slab(shape, E, 0, 0, zero_pad);
        xf_moe_meta_[(size_t)L].init(shape, E);
    }
    // Preserve native phase_arena + zero-sync bcs_ring_ waves for tier orchestration.
    init_moe_tiers(store);
}

void Hy41Engine::init_exl3_moe(const SafetensorsStore& store, const std::string& kernel_dir) {
    int n_moe_stage = 0;
    for (int L = layer_start_; L < layer_end_; ++L) {
        if (layers_[(size_t)L].is_moe) ++n_moe_stage;
    }
    if (n_moe_stage == 0) return;

    const auto t0 = std::chrono::steady_clock::now();
    exl3_k_.load(l0_, kernel_dir, true);

    const int E = cfg_.n_routed_experts;
    const int Ldim = cfg_.routed_expert_hidden_size;
    const int Idim = cfg_.moe_intermediate_size;
    const bool is_fused = (exl3_det_.scheme == Hy41Exl3ExpertScheme::FusedGateUpDown);

    std::vector<int32_t> slot_map((size_t)E, -1);
    std::vector<int> owned_eids;
    owned_eids.reserve((size_t)(E / tp_plan_.tp_size + 1));
    for (int e = 0; e < E; ++e) {
        if (tp_plan_.owns_expert(e)) {
            slot_map[(size_t)e] = (int)owned_eids.size();
            owned_eids.push_back(e);
        }
    }
    const int local_E = (int)owned_eids.size();

    auto alloc_dev = [&](size_t bytes) -> void* {
        void* p = l0_.alloc_device(std::max<size_t>(bytes, 64), 256);
        owned_dev_ptrs_.push_back(p);
        return p;
    };

    d_exl3_slot_map_ = alloc_dev((size_t)E * sizeof(int32_t));
    l0_.h2d(d_exl3_slot_map_, slot_map.data(), (size_t)E * sizeof(int32_t));
    l0_.sync();

    exl3_e2local_.assign((size_t)E, -1);
    for (int i = 0; i < local_E; ++i) exl3_e2local_[(size_t)owned_eids[(size_t)i]] = i;
    exl3_local2eid_ = owned_eids;
    exl3_local_E_ = local_E;
    exl3_layer_bits2_.assign((size_t)cfg_.num_hidden_layers, {0, 0, 0});
    exl3_hi_layer_base_.assign((size_t)cfg_.num_hidden_layers, -1);
    exl3_lo_moe_idx_.assign((size_t)cfg_.num_hidden_layers, -1);
    exl3_n_lo_layers_ = 0;

    // High-performance Exclusive Global-LRU VRAM Slab + Full-Duplex BCS0/BCS1 + 367-TOPS INT8 XMX Prefill path
    if (!is_fused && exl3_k_.slab_ready()) {
        int max_g_b2 = 0, max_u_b2 = 0, max_d_b2 = 0;
        std::vector<size_t> layer_sb((size_t)cfg_.num_hidden_layers, 0);
        size_t min_sb = std::numeric_limits<size_t>::max();
        size_t max_sb = 0;
        for (int L = layer_start_; L < layer_end_; ++L) {
            if (!layers_[(size_t)L].is_moe) continue;
            const std::string e0 = "model.layers." + std::to_string(L) + ".mlp.experts.0.";
            const int lg_b2 = (int)store.get(e0 + "gate_proj.trellis").shape[2] / 8;
            const int lu_b2 = (int)store.get(e0 + "up_proj.trellis").shape[2] / 8;
            const int ld_b2 = (int)store.get(e0 + "down_proj.trellis").shape[2] / 8;
            hy41_exl3_check_bits2(lg_b2, e0 + "gate");
            hy41_exl3_check_bits2(lu_b2, e0 + "up");
            hy41_exl3_check_bits2(ld_b2, e0 + "down");
            exl3_layer_bits2_[(size_t)L] = {lg_b2, lu_b2, ld_b2};
            max_g_b2 = std::max(max_g_b2, lg_b2);
            max_u_b2 = std::max(max_u_b2, lu_b2);
            max_d_b2 = std::max(max_d_b2, ld_b2);
            const size_t sb_l = Hy41Exl3ExpertLayout::from_bits2(lg_b2, lu_b2, ld_b2, false, Ldim, Idim).slot_bytes_4k;
            layer_sb[(size_t)L] = sb_l;
            min_sb = std::min(min_sb, sb_l);
            max_sb = std::max(max_sb, sb_l);
        }

        const int max_rows = std::max(max_chunk_, kHy41MaxVerifyK);
        const int max_pairs = std::max(kHy41Exl3MaxSmallPairs, max_rows * cfg_.num_experts_per_tok);
        const int max_local_heads = std::max(cfg_.num_attention_heads, cfg_.swa_num_attention_heads) / tp_plan_.tp_size;
        const int max_dense_k = std::max({cfg_.hidden_size, cfg_.intermediate_size / tp_plan_.tp_size,
                                          max_local_heads * cfg_.v_head_dim, Ldim, Idim, 4096});
        exl3_scratch_.init(l0_, max_rows, max_dense_k, kHy41Exl3MaxSmallPairs, Ldim, Idim, true);

        // Fixed-bound 367-TOPS INT8 XMX + L2-Strip prefill scratch (~56 MiB total, independent of max_chunk_)
        Dsv41MoePlan bound;
        bound.max_np = bound.max_q = 4096;
        bound.max_dec = 512;
        const int strip_fit = std::max(1, (int)(kDsv41MoeStripMaxBytes / std::max<size_t>(1u, (size_t)Ldim * (size_t)Idim)));
        bound.max_items = std::min(4, strip_fit);
        const Dsv41MoeScratchSizes cap = dsv41_moe_scratch_sizes(bound, Ldim, Idim);
        exl3_pre_bufs_.sz = cap;
        exl3_pre_bufs_.q8 = static_cast<uint8_t*>(alloc_dev(cap.q8));
        exl3_pre_bufs_.sx = static_cast<uint8_t*>(alloc_dev(cap.sx));
        exl3_pre_bufs_.xh = static_cast<uint8_t*>(alloc_dev(cap.xh));
        exl3_pre_bufs_.gp = alloc_dev(cap.gp);
        exl3_pre_bufs_.up = alloc_dev(cap.up);
        exl3_pre_bufs_.a8d = alloc_dev(cap.a8d);
        exl3_pre_bufs_.sxd = alloc_dev(cap.sxd);
        exl3_pre_bufs_.xhd = alloc_dev(cap.xhd);
        exl3_pre_bufs_.a_g = alloc_dev(cap.a_g);
        exl3_pre_bufs_.a_u = alloc_dev(cap.a_u);
        exl3_pre_bufs_.a_d = alloc_dev(cap.a_d);
        exl3_pre_bufs_.wq = alloc_dev(cap.wq);

        h_exl3_topk_ids_ = static_cast<int32_t*>(l0_.alloc_host((size_t)max_pairs * sizeof(int32_t), 64));
        h_exl3_topk_w_ = static_cast<float*>(l0_.alloc_host((size_t)max_pairs * sizeof(float), 64));
        h_exl3_tok_ = static_cast<int32_t*>(l0_.alloc_host((size_t)max_pairs * sizeof(int32_t), 64));
        h_exl3_pw_ = static_cast<float*>(l0_.alloc_host((size_t)max_pairs * sizeof(float), 64));
        h_exl3_ord_ = static_cast<int32_t*>(l0_.alloc_host((size_t)max_pairs * sizeof(int32_t), 64));
        h_exl3_slot_ = static_cast<int32_t*>(l0_.alloc_host((size_t)max_pairs * sizeof(int32_t), 64));
        h_exl3_grp_ = static_cast<int32_t*>(l0_.alloc_host((size_t)max_pairs * 3ULL * sizeof(int32_t), 64));
        d_exl3_tok_ = alloc_dev((size_t)max_pairs * sizeof(int32_t));
        d_exl3_pw_ = alloc_dev((size_t)max_pairs * sizeof(float));
        d_exl3_ord_ = alloc_dev((size_t)max_pairs * sizeof(int32_t));
        d_exl3_slot_ = alloc_dev((size_t)max_pairs * sizeof(int32_t));
        d_exl3_grp_ = alloc_dev((size_t)max_pairs * 3ULL * sizeof(int32_t));
        d_exl3_asum_g_ = alloc_dev((size_t)max_pairs * sizeof(float));
        d_exl3_asum_u_ = alloc_dev((size_t)max_pairs * sizeof(float));
        d_exl3_asum_d_ = alloc_dev((size_t)max_pairs * sizeof(float));
        d_exl3_all_toks_ = alloc_dev((size_t)max_rows * sizeof(int32_t));
        {
            std::vector<int32_t> seq((size_t)max_rows);
            std::iota(seq.begin(), seq.end(), 0);
            l0_.h2d(d_exl3_all_toks_, seq.data(), seq.size() * sizeof(int32_t));
            l0_.sync();
        }

        // Compact 2-slab mixed-bitrate packing: when rare high-bpw layers (e.g. 3/41 layers at 6/6/7) would pad
        // the majority (38/41 layers at 6/6/6), place the high-bpw layers in a dedicated static VRAM slab so
        // the main global-LRU slab packs tightly at the majority slot size (reclaims ~1.34 GiB/GPU on 2x B70!).
        // Activated only when >= 75% of total exact expert bytes fit in VRAM (e.g. 2x B70; keeps 1x B70 100% LRU).
        int n_hi_layers = 0, n_lo_layers = 0;
        int lo_g_b2 = 0, lo_u_b2 = 0, lo_d_b2 = 0;
        int hi_g_b2 = 0, hi_u_b2 = 0, hi_d_b2 = 0;
        if (max_sb > min_sb && !env_flag_on("XE_HY41_NO_2SLAB") && opt_.expert_vram_slots <= 0) {
            for (int L = layer_start_; L < layer_end_; ++L) {
                if (!layers_[(size_t)L].is_moe) continue;
                const auto& b2 = exl3_layer_bits2_[(size_t)L];
                if (layer_sb[(size_t)L] > min_sb) {
                    ++n_hi_layers;
                    hi_g_b2 = std::max(hi_g_b2, b2[0]);
                    hi_u_b2 = std::max(hi_u_b2, b2[1]);
                    hi_d_b2 = std::max(hi_d_b2, b2[2]);
                } else {
                    ++n_lo_layers;
                    lo_g_b2 = std::max(lo_g_b2, b2[0]);
                    lo_u_b2 = std::max(lo_u_b2, b2[1]);
                    lo_d_b2 = std::max(lo_d_b2, b2[2]);
                }
            }
        }

        const uint64_t total_vram = l0_.total_vram_bytes_;
        const uint64_t used_vram = l0_.alloc_device_bytes_.load();
        // alloc_scratch(), KV caches, DFly2.1, TP comm, and EXL3 prefill buffers are already accounted for in used_vram;
        // match L0Runtime's exact driver reserve (+64 MiB alignment cushion) so every spare MiB becomes an expert slot!
        const uint64_t vram_headroom = vram_reserve_bytes() + (64ull << 20);
        const uint64_t avail_vram = (total_vram > used_vram + vram_headroom) ? (total_vram - used_vram - vram_headroom) : 0;

        bool use_2slab = false;
        Hy41Exl3ExpertLayout hi_layout{};
        Hy41Exl3ExpertLayout lo_layout{};
        uint64_t hi_vram_bytes = 0;
        if (n_hi_layers > 0 && n_lo_layers > 0) {
            hi_layout = Hy41Exl3ExpertLayout::from_bits2(hi_g_b2, hi_u_b2, hi_d_b2, false, Ldim, Idim);
            lo_layout = Hy41Exl3ExpertLayout::from_bits2(lo_g_b2, lo_u_b2, lo_d_b2, false, Ldim, Idim);
            hi_vram_bytes = (uint64_t)n_hi_layers * (uint64_t)local_E * (uint64_t)hi_layout.slot_bytes_4k;
            const uint64_t lo_full_bytes = (uint64_t)n_lo_layers * (uint64_t)local_E * (uint64_t)lo_layout.slot_bytes_4k;
            if (lo_layout.slot_bytes_4k < hi_layout.slot_bytes_4k &&
                avail_vram > hi_vram_bytes &&
                avail_vram * 4ull >= (hi_vram_bytes + lo_full_bytes) * 3ull) {
                use_2slab = true;
            }
        }

        int hi_slots = 0;
        if (use_2slab) {
            exl3_slab_layout_ = lo_layout;
            expert_slot_bytes_ = lo_layout.slot_bytes_4k;
            exl3_hi_slot_bytes_ = hi_layout.slot_bytes_4k;
            exl3_hi_slab_off_ = {
                hi_layout.gate.trellis_off, hi_layout.gate.suh_off, hi_layout.gate.svh_off,
                hi_layout.up.trellis_off,   hi_layout.up.suh_off,   hi_layout.up.svh_off,
                hi_layout.down.trellis_off, hi_layout.down.suh_off, hi_layout.down.svh_off,
            };
            int hi_idx = 0, lo_idx = 0;
            for (int L = layer_start_; L < layer_end_; ++L) {
                if (!layers_[(size_t)L].is_moe) continue;
                if (layer_sb[(size_t)L] > min_sb) {
                    exl3_hi_layer_base_[(size_t)L] = hi_idx++ * local_E;
                } else {
                    exl3_lo_moe_idx_[(size_t)L] = lo_idx++;
                }
            }
            exl3_n_lo_layers_ = lo_idx;
            hi_slots = hi_idx * local_E;
            d_expert_slab_hi_ = l0_.alloc_device((size_t)hi_slots * exl3_hi_slot_bytes_, 4096);
        } else {
            exl3_slab_layout_ = Hy41Exl3ExpertLayout::from_bits2(max_g_b2, max_u_b2, max_d_b2, false, Ldim, Idim);
            expert_slot_bytes_ = exl3_slab_layout_.slot_bytes_4k;
            int lo_idx = 0;
            for (int L = layer_start_; L < layer_end_; ++L) {
                if (!layers_[(size_t)L].is_moe) continue;
                exl3_lo_moe_idx_[(size_t)L] = lo_idx++;
            }
            exl3_n_lo_layers_ = lo_idx;
        }
        exl3_slab_off_ = {
            exl3_slab_layout_.gate.trellis_off, exl3_slab_layout_.gate.suh_off, exl3_slab_layout_.gate.svh_off,
            exl3_slab_layout_.up.trellis_off,   exl3_slab_layout_.up.suh_off,   exl3_slab_layout_.up.svh_off,
            exl3_slab_layout_.down.trellis_off, exl3_slab_layout_.down.suh_off, exl3_slab_layout_.down.svh_off,
        };

        const uint64_t avail_lo_vram = use_2slab
            ? ((avail_vram > hi_vram_bytes) ? (avail_vram - hi_vram_bytes) : 0)
            : avail_vram;
        const int total_keys = exl3_n_lo_layers_ * local_E;
        int raw_slots = (int)(avail_lo_vram / expert_slot_bytes_);
        if (opt_.expert_vram_slots > 0) raw_slots = std::min(raw_slots, opt_.expert_vram_slots);

        int total_slab_slots = 0;
        int host_slots = 0;
        if (raw_slots >= total_keys) {
            vram_slots_ = total_keys;
            exl3_ring_base_ = 0;
            exl3_demote_base_ = 0;
            total_slab_slots = total_keys;
        } else {
            constexpr int kRingSlots = 32;
            constexpr int kDemoteSlots = 16;
            vram_slots_ = std::max(64, raw_slots - kRingSlots - kDemoteSlots);
            if (vram_slots_ > total_keys) vram_slots_ = total_keys;
            exl3_ring_base_ = vram_slots_;
            exl3_demote_base_ = vram_slots_ + kRingSlots;
            total_slab_slots = vram_slots_ + kRingSlots + kDemoteSlots;
            host_slots = (total_keys - vram_slots_) + 32;
        }

        d_expert_slab_ = l0_.alloc_device((size_t)total_slab_slots * expert_slot_bytes_, 4096);
        vram_lru_ = std::make_unique<MoeHostTier>(total_keys, vram_slots_);

        // Dynamic per-layer VRAM slot map [exl3_n_lo_layers_, E] (enables zero-H2D GPU planner on n_miss==0!)
        const size_t vmap_elems = (size_t)exl3_n_lo_layers_ * (size_t)E;
        h_exl3_vslot_map_ = static_cast<int32_t*>(l0_.alloc_host(vmap_elems * sizeof(int32_t), 64));
        std::fill(h_exl3_vslot_map_, h_exl3_vslot_map_ + vmap_elems, -1);
        d_exl3_vslot_map_ = alloc_dev(vmap_elems * sizeof(int32_t));

        if (host_slots > 0) {
            slots_per_host_chunk_ = std::max(1, (int)((2ULL << 30) / expert_slot_bytes_));
            int rem_hs = host_slots;
            while (rem_hs > 0) {
                const int n_c = std::min(rem_hs, slots_per_host_chunk_);
                host_chunks_.push_back(l0_.alloc_host((size_t)n_c * expert_slot_bytes_, 4096));
                rem_hs -= n_c;
            }
            host_lru_ = std::make_unique<MoeHostTier>(total_keys, host_slots);
            (void)l0_.init_copy_engine(96);
            bcs_mover_.init(l0_, true, 0);
            bcs_ring_[0].init(l0_, true, 4);
            bcs_ring_[1].init(l0_, true, 8);
            // GPU BCS1 full-duplex streaming beats CPU AVX2 cold-expert execution on B70 (29.91 vs 27.89 tok/s on 1x)
            // and guarantees 100% deterministic BF16 hidden states (eliminating EMA-driven k_cpu drift in DFly2.1).
            // Keep CPU-cold opt-in via XE_HY41_EXL3_CPU_COLD=N (or legacy XE_DSV41_CPU_COLD=N) for low-PCIe hosts.
            const int default_cpu_cold = 0;
            const char* hy41_cold_env = std::getenv("XE_HY41_EXL3_CPU_COLD");
            const int parsed_cold = env_flag_on("XE_HY41_NO_CPU_COLD")
                ? 0
                : (hy41_cold_env != nullptr
                       ? exl3_cpu_cold_parse_max("XE_HY41_EXL3_CPU_COLD", hy41_cold_env, default_cpu_cold)
                       : exl3_cpu_cold_parse_max("XE_DSV41_CPU_COLD", std::getenv("XE_DSV41_CPU_COLD"), default_cpu_cold));
            if (parsed_cold > 0 && (Ldim % 128 == 0) && (Idim % 128 == 0)) {
                const int n_thr = (tp_plan_.tp_size > 1)
                    ? std::max(2, exl3_cpu_cold_default_threads() / tp_plan_.tp_size)
                    : exl3_cpu_cold_default_threads();
                exl3_cpu_cold_pool_ = std::make_unique<Exl3CpuColdMoePool>(Ldim, Idim, n_thr);
                exl3_cpu_cold_max_ = parsed_cold;
                std::fprintf(stderr, "[Hy4.1-EXL3-CPU] rank=%d hybrid AVX2 cold-expert pool enabled (max_cpu=%d, threads=%d, isa=%s)\n",
                             tp_plan_.tp_rank, exl3_cpu_cold_max_, exl3_cpu_cold_pool_->num_threads(),
                             exl3_cpu_cold_isa_name(exl3_cpu_cold_pool_->isa()));
            }
        }

        auto host_slot_ptr = [&](int hs) -> uint8_t* {
            return static_cast<uint8_t*>(host_chunks_[(size_t)(hs / slots_per_host_chunk_)]) +
                   (size_t)(hs % slots_per_host_chunk_) * expert_slot_bytes_;
        };

        // Map full moe_idx -> lo_idx (-1 if static-hi layer) for hot-profile seeding compatibility across 1x & 2x
        std::vector<int> moe_to_lo((size_t)n_moe_stage, -1);
        {
            int full_ml = 0;
            for (int L = layer_start_; L < layer_end_; ++L) {
                if (!layers_[(size_t)L].is_moe) continue;
                moe_to_lo[(size_t)full_ml++] = exl3_lo_moe_idx_[(size_t)L];
            }
        }

        // Optional persistent hot-expert profile (--moe-hot-profile <path>): shared across 1x and 2x (--tp 2).
        std::vector<uint8_t> want_vram;
        bool use_hot_layout = false;
        if (!opt_.moe_hot_profile.empty()) {
            std::vector<std::string> layer_sigs;
            layer_sigs.reserve((size_t)n_moe_stage);
            for (int L = layer_start_; L < layer_end_; ++L) {
                if (!layers_[(size_t)L].is_moe) continue;
                const auto& lb = exl3_layer_bits2_[(size_t)L];
                layer_sigs.push_back(std::to_string(L) + ":" + std::to_string(lb[0]) + "," +
                                     std::to_string(lb[1]) + "," + std::to_string(lb[2]));
            }
            const uint64_t prof_hash = moe_hot_profile_identity(
                model_dir_, layer_start_, layer_end_, E, cfg_.num_experts_per_tok, layer_sigs);
            auto loaded = MoeHotProfile::load(opt_.moe_hot_profile, prof_hash, n_moe_stage, E);
            if (loaded.has_value()) {
                hot_profile_ = std::make_unique<MoeHotProfile>(std::move(*loaded));
            } else {
                hot_profile_ = std::make_unique<MoeHotProfile>(prof_hash, n_moe_stage, E);
            }
            if (host_lru_ && hot_profile_->pairs() > 0) {
                const auto ranked = hot_profile_->ranked_keys();
                uint32_t max_cnt = 1;
                for (int32_t gk : ranked) {
                    const int ml = gk / E;
                    const int e = gk % E;
                    if (exl3_e2local_[(size_t)e] >= 0 && moe_to_lo[(size_t)ml] >= 0) {
                        max_cnt = std::max<uint32_t>(1u, hot_profile_->count(ml, e));
                        break;
                    }
                }
                want_vram.assign((size_t)total_keys, 0);
                int vram_planned = 0;
                int seeded_hot = 0;
                for (int32_t gk : ranked) {
                    const int ml = gk / E;
                    const int e = gk % E;
                    const int lo_ml = moe_to_lo[(size_t)ml];
                    const int lsl = exl3_e2local_[(size_t)e];
                    if (lo_ml < 0 || lsl < 0) continue;
                    const int pkey = lo_ml * local_E + lsl;
                    if (vram_planned < vram_slots_) {
                        const uint32_t cnt = hot_profile_->count(ml, e);
                        const uint16_t sf = std::max<uint16_t>(
                            1u, (uint16_t)std::min<uint64_t>(8u, ((uint64_t)cnt * 8u + max_cnt - 1u) / max_cnt));
                        vram_lru_->seed_freq(pkey, sf);
                        want_vram[(size_t)pkey] = 1;
                        ++vram_planned;
                        ++seeded_hot;
                    }
                }
                // Fill any remaining VRAM slots evenly across lo layers so all vram_slots_ are utilized.
                std::vector<int> layer_cursor((size_t)exl3_n_lo_layers_, 0);
                while (vram_planned < vram_slots_) {
                    bool progressed = false;
                    for (int ml = 0; ml < exl3_n_lo_layers_ && vram_planned < vram_slots_; ++ml) {
                        while (layer_cursor[(size_t)ml] < local_E) {
                            const int lsl = layer_cursor[(size_t)ml]++;
                            const int pkey = ml * local_E + lsl;
                            if (!want_vram[(size_t)pkey]) {
                                want_vram[(size_t)pkey] = 1;
                                ++vram_planned;
                                progressed = true;
                                break;
                            }
                        }
                    }
                    if (!progressed) break;
                }
                use_hot_layout = true;
                std::fprintf(stderr,
                             "[Hy4.1-EXL3-SLAB] rank=%d hot-profile loaded (%llu pairs, %d/%d VRAM slots seeded hottest-first from %s)\n",
                             tp_plan_.tp_rank, (unsigned long long)hot_profile_->pairs(), seeded_hot, vram_slots_,
                             opt_.moe_hot_profile.c_str());
            } else if (tp_plan_.tp_rank == 0) {
                std::fprintf(stderr, "[Hy4.1-EXL3-SLAB] hot-profile recording new counts to %s\n",
                             opt_.moe_hot_profile.c_str());
            }
        }

        const int n_thr = std::max(1, std::min(16, (int)std::thread::hardware_concurrency() / std::max(1, tp_plan_.tp_size)));
        const size_t max_pack_sb = std::max(expert_slot_bytes_, exl3_hi_slot_bytes_);
        std::vector<uint8_t> h_layer_buf((size_t)local_E * max_pack_sb, 0);
        int vram_cur = 0;
        int host_cur = 0;
        std::vector<int> vram_keys_l;
        vram_keys_l.reserve((size_t)local_E);

        for (int L = layer_start_; L < layer_end_; ++L) {
            if (!layers_[(size_t)L].is_moe) continue;
            const bool is_hi = (exl3_hi_layer_base_[(size_t)L] >= 0);
            const size_t sb_l = is_hi ? exl3_hi_slot_bytes_ : expert_slot_bytes_;
            const auto& off_l = is_hi ? exl3_hi_slab_off_ : exl3_slab_off_;
            const std::string ep = "model.layers." + std::to_string(L) + ".mlp.experts.";
            const auto b2 = exl3_layer_bits2_[(size_t)L];
            const size_t g_w_words = exl3_supertile_words(Ldim, Idim, b2[0]);
            const size_t u_w_words = exl3_supertile_words(Ldim, Idim, b2[1]);
            const size_t d_w_words = exl3_supertile_words(Idim, Ldim, b2[2]);

            std::atomic<int> next_idx{0};
            std::mutex err_mu;
            std::exception_ptr err_ptr;
            auto worker = [&]() {
                std::vector<uint16_t> raw_g(g_w_words * 2);
                std::vector<uint16_t> raw_u(u_w_words * 2);
                std::vector<uint16_t> raw_d(d_w_words * 2);
                try {
                    while (true) {
                        const int sl = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (sl >= local_E) break;
                        const int eid = owned_eids[(size_t)sl];
                        const std::string p = ep + std::to_string(eid) + ".";
                        uint8_t* dst = h_layer_buf.data() + (size_t)sl * sb_l;

                        store.read_tensor(store.get(p + "gate_proj.trellis"), raw_g.data());
                        exl3_pack_supertile_into(raw_g.data(), Ldim, Idim, b2[0],
                                                 reinterpret_cast<uint32_t*>(dst + off_l[0]), 1);
                        store.read_tensor(store.get(p + "gate_proj.suh"), dst + off_l[1]);
                        store.read_tensor(store.get(p + "gate_proj.svh"), dst + off_l[2]);

                        store.read_tensor(store.get(p + "up_proj.trellis"), raw_u.data());
                        exl3_pack_supertile_into(raw_u.data(), Ldim, Idim, b2[1],
                                                 reinterpret_cast<uint32_t*>(dst + off_l[3]), 1);
                        store.read_tensor(store.get(p + "up_proj.suh"), dst + off_l[4]);
                        store.read_tensor(store.get(p + "up_proj.svh"), dst + off_l[5]);

                        store.read_tensor(store.get(p + "down_proj.trellis"), raw_d.data());
                        exl3_pack_supertile_into(raw_d.data(), Idim, Ldim, b2[2],
                                                 reinterpret_cast<uint32_t*>(dst + off_l[6]), 1);
                        store.read_tensor(store.get(p + "down_proj.suh"), dst + off_l[7]);
                        store.read_tensor(store.get(p + "down_proj.svh"), dst + off_l[8]);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!err_ptr) err_ptr = std::current_exception();
                }
            };
            std::vector<std::thread> pool;
            pool.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) pool.emplace_back(worker);
            for (auto& th : pool) th.join();
            if (err_ptr) std::rethrow_exception(err_ptr);

            if (is_hi) {
                const int hi_base = exl3_hi_layer_base_[(size_t)L];
                l0_.h2d(static_cast<uint8_t*>(d_expert_slab_hi_) + (size_t)hi_base * exl3_hi_slot_bytes_,
                        h_layer_buf.data(), (size_t)local_E * exl3_hi_slot_bytes_);
                l0_.sync();
                continue;
            }

            const int lo_idx = exl3_lo_moe_idx_[(size_t)L];
            if (use_hot_layout) {
                vram_keys_l.clear();
                int pack_v = 0;
                for (int i = 0; i < local_E; ++i) {
                    const int key = lo_idx * local_E + i;
                    uint8_t* src_p = h_layer_buf.data() + (size_t)i * expert_slot_bytes_;
                    if (want_vram[(size_t)key]) {
                        if (pack_v != i) {
                            std::memcpy(h_layer_buf.data() + (size_t)pack_v * expert_slot_bytes_,
                                        src_p, expert_slot_bytes_);
                        }
                        vram_keys_l.push_back(key);
                        ++pack_v;
                    } else {
                        std::memcpy(host_slot_ptr(host_cur), src_p, expert_slot_bytes_);
                        host_lru_->assign(host_cur++, key);
                    }
                }
                if (pack_v > 0) {
                    l0_.h2d(static_cast<uint8_t*>(d_expert_slab_) + (size_t)vram_cur * expert_slot_bytes_,
                            h_layer_buf.data(), (size_t)pack_v * expert_slot_bytes_);
                    l0_.sync();
                    for (int key : vram_keys_l) {
                        const int vs = vram_cur++;
                        vram_lru_->assign(vs, key);
                        h_exl3_vslot_map_[(size_t)lo_idx * (size_t)E + (size_t)owned_eids[(size_t)(key % local_E)]] = vs;
                    }
                }
            } else {
                // Distribute VRAM slots evenly round-robin across all lo MoE layers (linear when 100% VRAM!)
                const int n_vram_l = ((lo_idx + 1) * vram_slots_) / exl3_n_lo_layers_ - (lo_idx * vram_slots_) / exl3_n_lo_layers_;
                if (n_vram_l > 0) {
                    l0_.h2d(static_cast<uint8_t*>(d_expert_slab_) + (size_t)vram_cur * expert_slot_bytes_,
                            h_layer_buf.data(), (size_t)n_vram_l * expert_slot_bytes_);
                    l0_.sync();
                    for (int i = 0; i < n_vram_l; ++i) {
                        const int key = lo_idx * local_E + i;
                        const int vs = vram_cur++;
                        vram_lru_->assign(vs, key);
                        h_exl3_vslot_map_[(size_t)lo_idx * (size_t)E + (size_t)owned_eids[(size_t)i]] = vs;
                    }
                }
                for (int i = n_vram_l; i < local_E; ++i) {
                    const int key = lo_idx * local_E + i;
                    std::memcpy(host_slot_ptr(host_cur), h_layer_buf.data() + (size_t)i * expert_slot_bytes_,
                                expert_slot_bytes_);
                    host_lru_->assign(host_cur++, key);
                }
            }
        }
        l0_.h2d(d_exl3_vslot_map_, h_exl3_vslot_map_, vmap_elems * sizeof(int32_t));
        l0_.sync();

        exl3_e_count_.assign((size_t)local_E, 0);
        exl3_lsl_to_idx_.assign((size_t)local_E, -1);
        exl3_hit_lsl_.reserve((size_t)local_E);
        exl3_miss_lsl_.reserve((size_t)local_E);
        exl3_experts_.reserve((size_t)local_E);
        exl3_first_.reserve((size_t)(local_E + 1));
        exl3_cur_.reserve((size_t)(local_E + 1));
        exl3_hit_vslots_.reserve((size_t)local_E);
        exl3_miss_vslots_.reserve(32);
        exl3_tok_pairs_.reserve((size_t)cfg_.num_experts_per_tok);

        exl3_slab_active_ = true;
        exl3_moe_active_ = true;
        const int total_all_keys = n_moe_stage * local_E;
        const int total_vram_experts = vram_slots_ + hi_slots;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "[Hy4.1-EXL3-SLAB] rank=%d global-LRU %d/%d VRAM slots (%.1f%%%s) + %d exclusive Host-RAM slots "
                     "(slot=%.2f MiB, bcs1=%d, avg=%.2f bpw) in %.1f ms (VRAM %.2f GiB)\n",
                     tp_plan_.tp_rank, total_vram_experts, total_all_keys,
                     100.0 * (double)total_vram_experts / (double)total_all_keys,
                     use_2slab ? (", 2-slab hi=" + std::to_string(hi_slots)).c_str() : "",
                     host_cur, (double)expert_slot_bytes_ / (1024.0 * 1024.0), bcs_mover_.using_bcs1() ? 1 : 0,
                     exl3_det_.expert_bpw, ms,
                     (double)l0_.alloc_device_bytes_.load() / (1024.0 * 1024.0 * 1024.0));
        return;
    }

    const int g_out_n = is_fused ? (2 * Idim) : Idim;
    const std::string e0_pfx = "model.layers." + std::to_string(exl3_det_.first_moe_layer) + ".mlp.experts.0.";
    const std::string fused_name = store.has(e0_pfx + "gate_up_proj.trellis") ? "gate_up_proj" : "gate_up";
    const std::string down_name = store.has(e0_pfx + "down_proj.trellis") ? "down_proj" : "down";

    // Reusable per-layer host staging buffers (resized per layer to support mixed per-layer EXL3 bitrates).
    std::vector<uint32_t> h_gw;
    std::vector<uint16_t> h_gsuh((size_t)local_E * (size_t)Ldim);
    std::vector<uint16_t> h_gsvh((size_t)local_E * (size_t)g_out_n);
    std::vector<uint32_t> h_uw;
    std::vector<uint16_t> h_usuh(is_fused ? 0 : (size_t)local_E * (size_t)Ldim);
    std::vector<uint16_t> h_usvh(is_fused ? 0 : (size_t)local_E * (size_t)Idim);
    std::vector<uint32_t> h_dw;
    std::vector<uint16_t> h_dsuh((size_t)local_E * (size_t)Idim);
    std::vector<uint16_t> h_dsvh((size_t)local_E * (size_t)Ldim);

    auto alloc_host_exl3 = [&](size_t bytes) -> void* {
        void* p = l0_.alloc_host(std::max<size_t>(bytes, 64), 256);
        exl3_host_ptrs_.push_back(p);
        return p;
    };

    const int n_thr = std::max(1, std::min(16, (int)std::thread::hardware_concurrency() / std::max(1, tp_plan_.tp_size)));
    const uint64_t total_vram = l0_.total_vram_bytes_;
    const uint64_t vram_headroom = ((tp_plan_.tp_size > 1 ? 1500ull : 2200ull) << 20) + (uint64_t)max_chunk_ * (1024ull << 10);
    int vram_layers = 0;
    int host_layers = 0;
    int max_host_g_b2 = 0, max_host_u_b2 = 0, max_host_d_b2 = 0;

    for (int L = layer_start_; L < layer_end_; ++L) {
        auto& lw = layers_[(size_t)L];
        if (!lw.is_moe) continue;
        const std::string ep = "model.layers." + std::to_string(L) + ".mlp.experts.";
        const std::string e0 = ep + "0.";
        const int lg_b2 = (int)store.get(e0 + (is_fused ? fused_name : "gate_proj") + ".trellis").shape[2] / 8;
        const int lu_b2 = is_fused ? lg_b2 : ((int)store.get(e0 + "up_proj.trellis").shape[2] / 8);
        const int ld_b2 = (int)store.get(e0 + down_name + ".trellis").shape[2] / 8;
        hy41_exl3_check_bits2(lg_b2, ep + "gate");
        hy41_exl3_check_bits2(lu_b2, ep + "up");
        hy41_exl3_check_bits2(ld_b2, ep + "down");

        const size_t g_w_words = exl3_supertile_words(Ldim, g_out_n, lg_b2);
        const size_t u_w_words = is_fused ? 0 : exl3_supertile_words(Ldim, Idim, lu_b2);
        const size_t d_w_words = exl3_supertile_words(Idim, Ldim, ld_b2);
        const size_t g_w_bytes_e = g_w_words * sizeof(uint32_t);
        const size_t u_w_bytes_e = u_w_words * sizeof(uint32_t);
        const size_t d_w_bytes_e = d_w_words * sizeof(uint32_t);
        h_gw.resize((size_t)local_E * g_w_words);
        if (!is_fused) h_uw.resize((size_t)local_E * u_w_words);
        h_dw.resize((size_t)local_E * d_w_words);

        std::atomic<int> next_idx{0};
        std::mutex err_mu;
        std::exception_ptr err_ptr;
        auto worker = [&]() {
            std::vector<uint16_t> raw_g(g_w_bytes_e / sizeof(uint16_t));
            std::vector<uint16_t> raw_u(is_fused ? 0 : (u_w_bytes_e / sizeof(uint16_t)));
            std::vector<uint16_t> raw_d(d_w_bytes_e / sizeof(uint16_t));
            try {
                while (true) {
                    const int slot = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (slot >= local_E) break;
                    const int eid = owned_eids[(size_t)slot];
                    const std::string p = ep + std::to_string(eid) + ".";
                    const std::string gp = is_fused ? (p + fused_name) : (p + "gate_proj");

                    store.read_tensor(store.get(gp + ".trellis"), raw_g.data());
                    exl3_pack_supertile_into(raw_g.data(), Ldim, g_out_n, lg_b2,
                                             h_gw.data() + (size_t)slot * g_w_words, 1);
                    store.read_tensor(store.get(gp + ".suh"), h_gsuh.data() + (size_t)slot * (size_t)Ldim);
                    store.read_tensor(store.get(gp + ".svh"), h_gsvh.data() + (size_t)slot * (size_t)g_out_n);

                    if (!is_fused) {
                        const std::string up = p + "up_proj";
                        store.read_tensor(store.get(up + ".trellis"), raw_u.data());
                        exl3_pack_supertile_into(raw_u.data(), Ldim, Idim, lu_b2,
                                                 h_uw.data() + (size_t)slot * u_w_words, 1);
                        store.read_tensor(store.get(up + ".suh"), h_usuh.data() + (size_t)slot * (size_t)Ldim);
                        store.read_tensor(store.get(up + ".svh"), h_usvh.data() + (size_t)slot * (size_t)Idim);
                    }

                    const std::string dp = p + down_name;
                    store.read_tensor(store.get(dp + ".trellis"), raw_d.data());
                    exl3_pack_supertile_into(raw_d.data(), Idim, Ldim, ld_b2,
                                             h_dw.data() + (size_t)slot * d_w_words, 1);
                    store.read_tensor(store.get(dp + ".suh"), h_dsuh.data() + (size_t)slot * (size_t)Idim);
                    store.read_tensor(store.get(dp + ".svh"), h_dsvh.data() + (size_t)slot * (size_t)Ldim);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err_ptr) err_ptr = std::current_exception();
            }
        };

        std::vector<std::thread> pool;
        pool.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
        if (err_ptr) std::rethrow_exception(err_ptr);

        const uint64_t layer_bytes =
            (uint64_t)(h_gw.size() + h_uw.size() + h_dw.size()) * sizeof(uint32_t) +
            (uint64_t)(h_gsuh.size() + h_gsvh.size() + h_usuh.size() + h_usvh.size() + h_dsuh.size() + h_dsvh.size()) * sizeof(uint16_t);
        const uint64_t used_vram = l0_.alloc_device_bytes_.load();
        const bool fits_vram = (used_vram + layer_bytes + vram_headroom <= total_vram);

        if (fits_vram) {
            auto& xm = lw.exl3_moe;
            xm.fused_gate_up = is_fused;
            xm.local_E = local_E;
            xm.latent_dim = Ldim;
            xm.moe_inter_dim = Idim;
            xm.gate_bits2 = lg_b2;
            xm.up_bits2 = lu_b2;
            xm.down_bits2 = ld_b2;
            xm.slot_map_dev = d_exl3_slot_map_;

            xm.gate_w = alloc_dev(h_gw.size() * sizeof(uint32_t));
            xm.gate_suh = alloc_dev(h_gsuh.size() * sizeof(uint16_t));
            xm.gate_svh = alloc_dev(h_gsvh.size() * sizeof(uint16_t));
            l0_.h2d(xm.gate_w, h_gw.data(), h_gw.size() * sizeof(uint32_t));
            l0_.h2d(xm.gate_suh, h_gsuh.data(), h_gsuh.size() * sizeof(uint16_t));
            l0_.h2d(xm.gate_svh, h_gsvh.data(), h_gsvh.size() * sizeof(uint16_t));
            l0_.sync();

            if (!is_fused) {
                xm.up_w = alloc_dev(h_uw.size() * sizeof(uint32_t));
                xm.up_suh = alloc_dev(h_usuh.size() * sizeof(uint16_t));
                xm.up_svh = alloc_dev(h_usvh.size() * sizeof(uint16_t));
                l0_.h2d(xm.up_w, h_uw.data(), h_uw.size() * sizeof(uint32_t));
                l0_.h2d(xm.up_suh, h_usuh.data(), h_usuh.size() * sizeof(uint16_t));
                l0_.h2d(xm.up_svh, h_usvh.data(), h_usvh.size() * sizeof(uint16_t));
                l0_.sync();
            }

            xm.down_w = alloc_dev(h_dw.size() * sizeof(uint32_t));
            xm.down_suh = alloc_dev(h_dsuh.size() * sizeof(uint16_t));
            xm.down_svh = alloc_dev(h_dsvh.size() * sizeof(uint16_t));
            l0_.h2d(xm.down_w, h_dw.data(), h_dw.size() * sizeof(uint32_t));
            l0_.h2d(xm.down_suh, h_dsuh.data(), h_dsuh.size() * sizeof(uint16_t));
            l0_.h2d(xm.down_svh, h_dsvh.data(), h_dsvh.size() * sizeof(uint16_t));
            l0_.sync();
            ++vram_layers;
        } else {
            auto& hm = lw.exl3_host_moe;
            hm.fused_gate_up = is_fused;
            hm.local_E = local_E;
            hm.gate_bits2 = lg_b2;
            hm.up_bits2 = lu_b2;
            hm.down_bits2 = ld_b2;
            hm.g_w_bytes_e = g_w_bytes_e;
            hm.u_w_bytes_e = u_w_bytes_e;
            hm.d_w_bytes_e = d_w_bytes_e;

            hm.gate_w = alloc_host_exl3(h_gw.size() * sizeof(uint32_t));
            hm.gate_suh = alloc_host_exl3(h_gsuh.size() * sizeof(uint16_t));
            hm.gate_svh = alloc_host_exl3(h_gsvh.size() * sizeof(uint16_t));
            std::memcpy(hm.gate_w, h_gw.data(), h_gw.size() * sizeof(uint32_t));
            std::memcpy(hm.gate_suh, h_gsuh.data(), h_gsuh.size() * sizeof(uint16_t));
            std::memcpy(hm.gate_svh, h_gsvh.data(), h_gsvh.size() * sizeof(uint16_t));
            if (!is_fused) {
                hm.up_w = alloc_host_exl3(h_uw.size() * sizeof(uint32_t));
                hm.up_suh = alloc_host_exl3(h_usuh.size() * sizeof(uint16_t));
                hm.up_svh = alloc_host_exl3(h_usvh.size() * sizeof(uint16_t));
                std::memcpy(hm.up_w, h_uw.data(), h_uw.size() * sizeof(uint32_t));
                std::memcpy(hm.up_suh, h_usuh.data(), h_usuh.size() * sizeof(uint16_t));
                std::memcpy(hm.up_svh, h_usvh.data(), h_usvh.size() * sizeof(uint16_t));
            }
            hm.down_w = alloc_host_exl3(h_dw.size() * sizeof(uint32_t));
            hm.down_suh = alloc_host_exl3(h_dsuh.size() * sizeof(uint16_t));
            hm.down_svh = alloc_host_exl3(h_dsvh.size() * sizeof(uint16_t));
            std::memcpy(hm.down_w, h_dw.data(), h_dw.size() * sizeof(uint32_t));
            std::memcpy(hm.down_suh, h_dsuh.data(), h_dsuh.size() * sizeof(uint16_t));
            std::memcpy(hm.down_svh, h_dsvh.data(), h_dsvh.size() * sizeof(uint16_t));
            max_host_g_b2 = std::max(max_host_g_b2, lg_b2);
            max_host_u_b2 = std::max(max_host_u_b2, lu_b2);
            max_host_d_b2 = std::max(max_host_d_b2, ld_b2);
            ++host_layers;
        }
    }

    if (host_layers > 0) {
        exl3_stream_cap_ = std::min(128, local_E);
        d_exl3_stream_slot_map_ = alloc_dev((size_t)E * sizeof(int32_t));
        exl3_stream_buf_.fused_gate_up = is_fused;
        exl3_stream_buf_.local_E = exl3_stream_cap_;
        exl3_stream_buf_.latent_dim = Ldim;
        exl3_stream_buf_.moe_inter_dim = Idim;
        exl3_stream_buf_.slot_map_dev = d_exl3_stream_slot_map_;
        exl3_stream_buf_.gate_w = alloc_dev((size_t)exl3_stream_cap_ * exl3_supertile_words(Ldim, g_out_n, max_host_g_b2) * sizeof(uint32_t));
        exl3_stream_buf_.gate_suh = alloc_dev((size_t)exl3_stream_cap_ * (size_t)Ldim * sizeof(uint16_t));
        exl3_stream_buf_.gate_svh = alloc_dev((size_t)exl3_stream_cap_ * (size_t)g_out_n * sizeof(uint16_t));
        if (!is_fused) {
            exl3_stream_buf_.up_w = alloc_dev((size_t)exl3_stream_cap_ * exl3_supertile_words(Ldim, Idim, max_host_u_b2) * sizeof(uint32_t));
            exl3_stream_buf_.up_suh = alloc_dev((size_t)exl3_stream_cap_ * (size_t)Ldim * sizeof(uint16_t));
            exl3_stream_buf_.up_svh = alloc_dev((size_t)exl3_stream_cap_ * (size_t)Idim * sizeof(uint16_t));
        }
        exl3_stream_buf_.down_w = alloc_dev((size_t)exl3_stream_cap_ * exl3_supertile_words(Idim, Ldim, max_host_d_b2) * sizeof(uint32_t));
        exl3_stream_buf_.down_suh = alloc_dev((size_t)exl3_stream_cap_ * (size_t)Idim * sizeof(uint16_t));
        exl3_stream_buf_.down_svh = alloc_dev((size_t)exl3_stream_cap_ * (size_t)Ldim * sizeof(uint16_t));
    }

    const int max_rows = std::max(max_chunk_, kHy41MaxVerifyK);
    const int max_pairs = std::max(kHy41Exl3MaxSmallPairs, max_rows * cfg_.num_experts_per_tok);
    const int max_local_heads = std::max(cfg_.num_attention_heads, cfg_.swa_num_attention_heads) / tp_plan_.tp_size;
    const int max_dense_k = std::max({cfg_.hidden_size, cfg_.intermediate_size / tp_plan_.tp_size,
                                      max_local_heads * cfg_.v_head_dim, Ldim, Idim, 4096});
    exl3_scratch_.init(l0_, max_rows, max_dense_k, max_pairs, Ldim, Idim, !is_fused);

    const int max_tiles = max_pairs + local_E;
    d_exl3_pair_slots_ = alloc_dev((size_t)max_pairs * sizeof(int32_t));
    d_exl3_pair_tok_ = alloc_dev((size_t)max_pairs * sizeof(int32_t));
    d_exl3_pair_mk_ = alloc_dev((size_t)max_pairs * sizeof(int32_t));
    d_exl3_tiles_ = alloc_dev((size_t)max_tiles * 3ULL * sizeof(int32_t));
    d_exl3_ntiles_ = alloc_dev(sizeof(int32_t));

    exl3_moe_active_ = true;
    vram_slots_ = vram_layers * local_E;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[Hy4.1-EXL3] rank=%d loaded %d VRAM layers + %d Host-RAM layers (%d/%d resident experts, avg=%.2f bpw, fused=%d) in %.1f ms (VRAM %.2f GiB)\n",
                 tp_plan_.tp_rank, vram_layers, host_layers, vram_slots_, n_moe_stage * E, exl3_det_.expert_bpw, is_fused ? 1 : 0, ms,
                 (double)l0_.alloc_device_bytes_.load() / (1024.0 * 1024.0 * 1024.0));
}

void Hy41Engine::alloc_scratch() {
    auto alloc_dev = [&](size_t bytes) -> void* {
        void* p = l0_.alloc_device(std::max<size_t>(bytes, 64));
        owned_dev_ptrs_.push_back(p);
        return p;
    };
    const int M = std::max(max_chunk_, kHy41MaxVerifyK);
    const int H = cfg_.hidden_size;
    const int max_local_heads = std::max(cfg_.num_attention_heads, cfg_.swa_num_attention_heads) / tp_plan_.tp_size;
    const int local_inter = cfg_.intermediate_size / tp_plan_.tp_size;

    h_tok_ids_ = l0_.alloc_host((size_t)std::max(max_seq_, M) * sizeof(int32_t), 64);
    if (!embed_tokens_ && !h_embed_tokens_.empty()) {
        h_embed_stage_ = l0_.alloc_host((size_t)M * (size_t)cfg_.hc_mult * (size_t)H * sizeof(uint16_t), 64);
    }
    d_tok_ids_ = alloc_dev((size_t)std::max(max_seq_, M) * sizeof(int32_t));

    d_streams_ = alloc_dev((size_t)M * (size_t)cfg_.hc_mult * (size_t)H * sizeof(uint16_t));
    d_post_ = alloc_dev((size_t)M * (size_t)cfg_.hc_mult * sizeof(float));
    d_post_alt_ = alloc_dev((size_t)M * (size_t)cfg_.hc_mult * sizeof(float));
    d_collapsed_ = alloc_dev((size_t)M * (size_t)H * sizeof(uint16_t));
    d_norm_ = alloc_dev((size_t)M * (size_t)H * sizeof(uint16_t));
    d_last_hidden_ = alloc_dev((size_t)H * sizeof(uint16_t));
    auto align256 = [](size_t n) -> size_t {
        return (std::max<size_t>(n, 64) + 255ULL) & ~255ULL;
    };
    struct ArenaPlan {
        size_t off = 0;
        size_t reserve(size_t bytes) {
            const size_t cur = off;
            off += (std::max<size_t>(bytes, 64) + 255ULL) & ~255ULL;
            return cur;
        }
    };

    // Tiled DSA indexer score buffer: capped to <= 32 MiB regardless of M or max_seq (saves 224-480 MiB at 128K-256K!).
    idx_score_max_groups_ = std::max(1, max_seq_ / cfg_.index_kpool + 1);
    const size_t idx_row_bytes = (size_t)idx_score_max_groups_ * sizeof(float);
    idx_score_tile_rows_ = std::max(1, std::min(M, (int)((32ULL << 20) / idx_row_bytes)));
    const size_t idx_scores_bytes = (size_t)idx_score_tile_rows_ * idx_row_bytes;

    // Phase B (Attention) — strictly disjoint from Phase A (Engram) and Phase C (MLP/MoE).
    // Within Phase B: d_attn_out_ aliases d_q_b_, and d_idx_scores_ aliases d_attn_latent_.
    ArenaPlan plan_attn;
    const size_t off_q_a        = plan_attn.reserve((size_t)M * (size_t)cfg_.q_lora_rank * sizeof(uint16_t));
    const size_t off_q_a_norm   = plan_attn.reserve((size_t)M * (size_t)cfg_.q_lora_rank * sizeof(uint16_t));
    const size_t qb_out_bytes   = (size_t)M * (size_t)max_local_heads *
                                  (size_t)std::max(cfg_.qk_head_dim(), cfg_.v_head_dim) * sizeof(uint16_t);
    const size_t off_q_b        = plan_attn.reserve(qb_out_bytes);
    const size_t off_q_full     = plan_attn.reserve((size_t)M * (size_t)max_local_heads * (size_t)cfg_.kv_latent_dim() * sizeof(uint16_t));
    const size_t off_kv_a       = plan_attn.reserve((size_t)M * (size_t)cfg_.kv_latent_dim() * sizeof(uint16_t));
    const size_t off_kv_norm    = plan_attn.reserve((size_t)M * (size_t)cfg_.kv_lora_rank * sizeof(uint16_t));
    const size_t off_attn_gate  = plan_attn.reserve((size_t)M * (size_t)max_local_heads * (size_t)cfg_.v_head_dim * sizeof(uint16_t));
    const size_t lat_idx_bytes  = std::max((size_t)M * (size_t)max_local_heads * (size_t)cfg_.kv_lora_rank * sizeof(uint16_t),
                                           idx_scores_bytes);
    const size_t off_attn_lat   = plan_attn.reserve(lat_idx_bytes);
    const size_t off_idx_q      = plan_attn.reserve((size_t)M * (size_t)cfg_.index_n_heads * (size_t)cfg_.index_head_dim * sizeof(uint16_t));
    const size_t off_idx_hw     = plan_attn.reserve((size_t)M * (size_t)cfg_.index_n_heads * sizeof(uint16_t));
    const size_t off_idx_tk     = plan_attn.reserve((size_t)M * (size_t)cfg_.index_head_dim * sizeof(uint16_t));
    const size_t off_idx_table  = plan_attn.reserve((size_t)M * (size_t)cfg_.index_topk * sizeof(int32_t));
    const size_t off_idx_lens   = plan_attn.reserve((size_t)M * sizeof(int32_t));

    // Phase C (Dense MLP / MoE) — strictly disjoint from Phase A & Phase B.
    ArenaPlan plan_mlp;
    const size_t off_dense_g     = plan_mlp.reserve((size_t)M * (size_t)local_inter * sizeof(uint16_t));
    const size_t off_dense_u     = plan_mlp.reserve((size_t)M * (size_t)local_inter * sizeof(uint16_t));
    const size_t off_dense_act   = plan_mlp.reserve((size_t)M * (size_t)local_inter * sizeof(uint16_t));
    const size_t off_moe_lat_in  = plan_mlp.reserve((size_t)M * (size_t)cfg_.routed_expert_hidden_size * sizeof(uint16_t));
    const size_t off_moe_exp_h   = plan_mlp.reserve((size_t)M * (size_t)cfg_.moe_intermediate_size * sizeof(uint16_t));
    const size_t off_moe_lat_acc = plan_mlp.reserve((size_t)M * (size_t)cfg_.routed_expert_hidden_size * sizeof(float));
    const size_t off_moe_lat_out = plan_mlp.reserve((size_t)M * (size_t)cfg_.routed_expert_hidden_size * sizeof(uint16_t));
    const size_t off_moe_routed  = plan_mlp.reserve((size_t)M * (size_t)H * sizeof(uint16_t));
    const size_t off_moe_tids    = plan_mlp.reserve((size_t)M * (size_t)cfg_.num_experts_per_tok * sizeof(int32_t));
    const size_t off_moe_tw      = plan_mlp.reserve((size_t)M * (size_t)cfg_.num_experts_per_tok * sizeof(float));
    const size_t off_r_probs     = plan_mlp.reserve((size_t)M * (size_t)cfg_.n_routed_experts * sizeof(float));
    const size_t off_r_scores    = plan_mlp.reserve((size_t)M * (size_t)cfg_.n_routed_experts * sizeof(float));
    const size_t off_grp_tids    = plan_mlp.reserve((size_t)M * (size_t)cfg_.num_experts_per_tok * sizeof(int32_t));
    const size_t off_grp_tw      = plan_mlp.reserve((size_t)M * (size_t)cfg_.num_experts_per_tok * sizeof(float));

    // Phase A (Engram) — strictly disjoint from Phase B & Phase C.
    const int engram_dim = (cfg_.engram_max_ngram_size - 1) * cfg_.engram_n_embed_per_ngram;
    ArenaPlan plan_engram;
    const size_t off_eng_raw  = plan_engram.reserve((size_t)M * (size_t)engram_dim * sizeof(uint16_t));
    const size_t off_eng_norm = plan_engram.reserve((size_t)M * (size_t)engram_dim * sizeof(uint16_t));
    const size_t off_eng_k    = plan_engram.reserve((size_t)M * (size_t)cfg_.hc_mult * (size_t)H * sizeof(uint16_t));
    const size_t off_eng_v    = plan_engram.reserve((size_t)M * (size_t)H * sizeof(uint16_t));
    const size_t off_eng_mask = plan_engram.reserve((size_t)M * sizeof(int32_t));

    const size_t arena_bytes = align256(std::max({plan_attn.off, plan_mlp.off, plan_engram.off}));
    uint8_t* phase_arena = static_cast<uint8_t*>(alloc_dev(arena_bytes));

    d_q_a_         = phase_arena + off_q_a;
    d_q_a_norm_    = phase_arena + off_q_a_norm;
    d_q_b_         = phase_arena + off_q_b;
    d_attn_out_    = phase_arena + off_q_b;       // disjoint with d_q_b_
    d_q_full_      = phase_arena + off_q_full;
    d_kv_a_        = phase_arena + off_kv_a;
    d_kv_norm_     = phase_arena + off_kv_norm;
    d_attn_gate_   = phase_arena + off_attn_gate;
    d_attn_latent_ = phase_arena + off_attn_lat;
    d_idx_scores_  = phase_arena + off_attn_lat;  // disjoint with d_attn_latent_
    d_idx_q_       = phase_arena + off_idx_q;
    d_idx_hw_      = phase_arena + off_idx_hw;
    d_idx_tk_      = phase_arena + off_idx_tk;
    d_idx_table_   = phase_arena + off_idx_table;
    d_idx_lens_    = phase_arena + off_idx_lens;

    d_dense_g_        = phase_arena + off_dense_g;
    d_dense_u_        = phase_arena + off_dense_u;
    d_dense_act_      = phase_arena + off_dense_act;
    d_moe_latent_in_  = phase_arena + off_moe_lat_in;
    d_moe_expert_h_   = phase_arena + off_moe_exp_h;
    d_moe_latent_acc_ = phase_arena + off_moe_lat_acc;
    d_moe_latent_out_ = phase_arena + off_moe_lat_out;
    d_moe_routed_     = phase_arena + off_moe_routed;
    d_moe_topk_ids_   = phase_arena + off_moe_tids;
    d_moe_topk_w_     = phase_arena + off_moe_tw;
    d_router_probs_   = phase_arena + off_r_probs;
    d_router_scores_  = phase_arena + off_r_scores;
    d_moe_grp_tids_   = phase_arena + off_grp_tids;
    d_moe_grp_tw_     = phase_arena + off_grp_tw;

    d_engram_raw_  = phase_arena + off_eng_raw;
    d_engram_norm_ = phase_arena + off_eng_norm;
    d_engram_k_    = phase_arena + off_eng_k;
    d_engram_v_    = phase_arena + off_eng_v;
    d_engram_mask_ = phase_arena + off_eng_mask;

    {
        const int swa_hs = (cfg_.swa_num_attention_heads / tp_plan_.tp_size) * 8;
        const int dsa_hs = (cfg_.num_attention_heads / tp_plan_.tp_size) * 16;
        const size_t max_hs = (size_t)std::max(1, std::max(swa_hs, dsa_hs));
        d_mla_split_meta_ = alloc_dev((size_t)kHy41MaxVerifyK * max_hs * 2ULL * sizeof(float));
        d_mla_split_acc_ = alloc_dev((size_t)kHy41MaxVerifyK * max_hs * (size_t)cfg_.kv_lora_rank * sizeof(float));
    }
    d_sub_out_ = alloc_dev((size_t)M * (size_t)H * sizeof(uint16_t));
    d_sub_norm_ = alloc_dev((size_t)M * (size_t)H * sizeof(uint16_t));
    d_moe_cpu_acc_ = alloc_dev((size_t)kHy41MaxVerifyK * (size_t)cfg_.routed_expert_hidden_size * sizeof(float));
    h_latent_in_ = l0_.alloc_host((size_t)kHy41MaxVerifyK * (size_t)cfg_.routed_expert_hidden_size * sizeof(uint16_t), 64);
    h_latent_acc_ = l0_.alloc_host((size_t)kHy41MaxVerifyK * (size_t)cfg_.routed_expert_hidden_size * sizeof(float), 64);
    if (gpu_route_k_.ready()) {
        gpu_route_scratch_.init(l0_, kHy41GpuRouteMaxActive, 64);
    }
    d_ihc_dots_ = alloc_dev((size_t)M * (size_t)(2 * cfg_.hc_mult + 1) * sizeof(float));
    d_ihc_part_ = alloc_dev((size_t)M * 32ULL * 9ULL * sizeof(float));
    for (int el = 0; el < 4; ++el) {
        h_engram_pinned_layers_[(size_t)el] = l0_.alloc_host((size_t)M * (size_t)engram_dim * sizeof(uint16_t), 64);
    }
    h_engram_mask_pinned_ = l0_.alloc_host((size_t)M * sizeof(int32_t), 64);

    d_logits_ = alloc_dev((size_t)kHy41MaxVerifyK * (size_t)tp_plan_.local_vocab * sizeof(float));
    d_wg_max_val_ = alloc_dev(4096 * sizeof(float));
    d_wg_max_idx_ = alloc_dev(4096 * sizeof(int32_t));
    d_out_tok_ = alloc_dev(sizeof(int32_t));
    d_topk_val_ = alloc_dev(4096 * 64 * sizeof(float));
    d_topk_idx_ = alloc_dev(4096 * 64 * sizeof(int32_t));
    d_mass_part_ = alloc_dev((size_t)kHy41MaxVerifyK * (size_t)GpuTop64Mass::kMassWorkGroups * 2 * sizeof(float));
    d_mass_out_ = alloc_dev((size_t)kHy41MaxVerifyK * 2 * sizeof(float));

    h_topk_ids_.resize((size_t)M * (size_t)cfg_.num_experts_per_tok);
    h_topk_w_.resize((size_t)M * (size_t)cfg_.num_experts_per_tok);
    if (dfly_) {
        h_last_dsa_idx_row_ = static_cast<int32_t*>(
            l0_.alloc_host((size_t)cfg_.num_hidden_layers * (size_t)cfg_.index_topk * sizeof(int32_t), 64));
        h_last_dsa_idx_len_ = static_cast<int32_t*>(
            l0_.alloc_host((size_t)cfg_.num_hidden_layers * sizeof(int32_t), 64));
        std::memset(h_last_dsa_idx_len_, 0, (size_t)cfg_.num_hidden_layers * sizeof(int32_t));
    }
}

void Hy41Engine::reset() {
    pos_ = 0;
    engram_hash_.reset_history();
    for (auto& lw : layers_) {
        lw.indexer.pooled_groups = 0;
    }
    if (h_last_dsa_idx_len_) {
        std::memset(h_last_dsa_idx_len_, 0, (size_t)cfg_.num_hidden_layers * sizeof(int32_t));
    }
}

void Hy41Engine::save_hot_profile() {
    if (!hot_profile_ || opt_.moe_hot_profile.empty() || tp_plan_.tp_rank != 0) return;
    if (hot_profile_->pairs() == 0) return;
    hot_profile_->save_atomic(opt_.moe_hot_profile);
    std::fprintf(stderr, "[Hy4.1-EXL3-SLAB] hot-profile saved (%llu pairs -> %s)\n",
                 (unsigned long long)hot_profile_->pairs(), opt_.moe_hot_profile.c_str());
}

void Hy41Engine::launch_linear(const Hy41Linear& lin, void* x, void* y, int M) {
    if (lin.xefitq) {
        const XeFitqV4Linear& xfl = *lin.xefitq;
        const XeFitqV4EnvFlags env = xefitq_state_ ? xefitq_state_->env : XeFitqV4EnvFlags{};
        const int k_pad = static_cast<int>(xfl.hdr.k_pad);
        const bool use_h128 = (xfl.h_in == XeFitqV4HMode::H128);
        int use_suh = 0;
        const void* d_suh = xefitq_v4_suh_ptr(xfl, use_suh);
        static const bool no_dense_g128 = env_bool("XE_KROQ_NO_DENSE_G128");
        constexpr int kXfStripRows = 256;
        for (int r0 = 0; r0 < M; r0 += kXfStripRows) {
            const int rows = std::min(kXfStripRows, M - r0);
            const void* xr = static_cast<const uint8_t*>(x) + static_cast<size_t>(r0) * static_cast<size_t>(lin.K) * 2u;
            void* yr = static_cast<uint8_t*>(y) + static_cast<size_t>(r0) * static_cast<size_t>(lin.N) * 2u;
            const XeFitqV4Route route = select_xefitq_v4_route(rows, xfl.hdr, xefitq_prefill_policy_,
                                                               /*is_gemma4_12b=*/false, env);
            if (route == XeFitqV4Route::DecodeM1) {
                xefitq_v4_launch_decode_m1_fused(l0_, xefitq_kernels_, xfl, xr, d_suh, use_suh,
                                                 yr, xf_strip_, xf_strip_bytes_);
            } else if (xefitq_v4_route_is_fp16(route)) {
                xefitq_v4_launch_prefill_fp16_exact(
                    l0_, xefitq_kernels_, xfl, xr, d_suh, xf_h16_, xf_strip_,
                    xf_strip_bytes_, nullptr, yr, rows, lin.N, 0, use_suh,
                    route == XeFitqV4Route::DirectRegBatchXmxF16);
            } else if (route == XeFitqV4Route::VerifyXmxM2_16) {
                xefitq_v4_launch_prefill_actq(l0_, xefitq_kernels_, xr, d_suh,
                                              xf_a8_, xf_sx_, rows, k_pad, use_h128, use_suh);
                xefitq_v4_launch_verify_m2_16(l0_, xefitq_kernels_, xfl, xf_a8_, xf_sx_, yr, rows);
            } else if (route == XeFitqV4Route::L2StripS8S8 && !no_dense_g128 &&
                       xefitq_kernels_.has_prefill_g128() && (k_pad & 127) == 0 &&
                       xf_sx_bytes_ >= static_cast<size_t>(rows) * static_cast<size_t>(k_pad >> 7) * sizeof(float)) {
                xefitq_v4_launch_prefill_actq_g128(l0_, xefitq_kernels_, xr, d_suh,
                                                   xf_a8_, xf_sx_, rows, k_pad, use_h128, use_suh);
                xefitq_v4_launch_prefill_linear_g128(
                    l0_, xefitq_kernels_, xfl, xf_a8_, xf_sx_, xf_strip_, xf_strip_bytes_,
                    nullptr, yr, rows, lin.N, 0);
            } else {
                xefitq_v4_launch_prefill_actq(l0_, xefitq_kernels_, xr, d_suh,
                                              xf_a8_, xf_sx_, rows, k_pad, use_h128, use_suh);
                xefitq_v4_launch_prefill_linear(
                    l0_, xefitq_kernels_, xfl, xf_a8_, xf_sx_, xf_strip_, xf_strip_bytes_,
                    nullptr, yr, rows, lin.N, 0, xefitq_prefill_policy_,
                    /*is_gemma4_12b=*/false, env,
                    [&]() {
                        xefitq_v4_launch_prefill_fp16_exact(
                            l0_, xefitq_kernels_, xfl, xr, d_suh, xf_h16_, xf_strip_,
                            xf_strip_bytes_, nullptr, yr, rows, lin.N, 0, use_suh);
                    });
            }
        }
        return;
    }
    if (lin.exl3.valid()) {
        hy41_exl3_dense_linear(l0_, exl3_k_, exl3_scratch_, lin.exl3, x, y, M, true);
        return;
    }
    if (lin.is_fp8) {
        if (M >= 128 && lin.scale_f32 && k_fp8_xmx_512_ != nullptr &&
            (lin.K % 64) == 0 && (((uintptr_t)x & 63u) == 0) && (((uintptr_t)lin.w & 63u) == 0)) {
            const uint32_t gx = (uint32_t)((lin.N + 127) / 128);
            const uint32_t gy = (uint32_t)((M + 255) / 256);
            const int out_f32 = 0;
            l0_.launch(k_fp8_xmx_512_, gx, gy, 1, 512, 1, 1,
                       x, lin.w, lin.scale_f32, y, M, lin.N, lin.K, out_f32);
        } else if (M > 16 && lin.scale_f32) {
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
    } else if (lin.is_int8) {
        void* bptr = lin.bias ? lin.bias : d_dummy_;
        const int is_g128 = (lin.i8_group_size == 128) ? 1 : 0;
        const int has_b = lin.bias ? 1 : 0;
        static const bool no_i8_xmx_m8 = env_flag_on("XE_HY41_NO_I8_XMX_M8");
        static const bool no_i8_xmx_m8_k4 = env_flag_on("XE_HY41_NO_I8_XMX_M8_K4");
        static const bool no_i8_xmx_m8_k8 = env_flag_on("XE_HY41_NO_I8_XMX_M8_K8");
        if (M > 16) {
            const uint32_t gx = (uint32_t)((lin.N + 63) / 64);
            const uint32_t gy = (uint32_t)((M + 31) / 32);
            const int out_f32 = 0;
            l0_.launch(k_i8_xmx_, gx, gy, 1, 128, 1, 1,
                       x, lin.w, lin.scale_f32, bptr, y, M, lin.N, lin.K, is_g128, has_b, out_f32);
        } else if (M >= 1 && lin.N <= 1024 && lin.K >= 1024 && (lin.K & 127) == 0 &&
                   k_i8_xmx_m8_k8_ != nullptr && !no_i8_xmx_m8_k8 && !no_i8_xmx_m8) {
            const uint32_t gx = (uint32_t)((lin.N + 15) / 16);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            const int out_f32 = 0;
            const int scale_t = (is_g128 && lin.scale_f32_t != nullptr) ? 1 : 0;
            void* sptr = scale_t ? lin.scale_f32_t : lin.scale_f32;
            l0_.launch(k_i8_xmx_m8_k8_, gx, gy, 1, 128, 1, 1,
                       x, lin.w, sptr, bptr, y, M, lin.N, lin.K, is_g128, has_b, out_f32, scale_t);
        } else if (M >= 1 && lin.N <= 1024 && k_i8_xmx_m8_k4_ != nullptr && !no_i8_xmx_m8_k4 && !no_i8_xmx_m8) {
            const uint32_t gx = (uint32_t)((lin.N + 15) / 16);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            const int out_f32 = 0;
            l0_.launch(k_i8_xmx_m8_k4_, gx, gy, 1, 64, 1, 1,
                       x, lin.w, lin.scale_f32, bptr, y, M, lin.N, lin.K, is_g128, has_b, out_f32);
        } else if (M >= 1 && k_i8_xmx_m8_ != nullptr && !no_i8_xmx_m8) {
            const uint32_t gx = (uint32_t)((lin.N + 63) / 64);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            const int out_f32 = 0;
            l0_.launch(k_i8_xmx_m8_, gx, gy, 1, 64, 1, 1,
                       x, lin.w, lin.scale_f32, bptr, y, M, lin.N, lin.K, is_g128, has_b, out_f32);
        } else {
            const uint32_t gx = (uint32_t)((lin.N + 7) / 8);
            l0_.launch(k_i8_gemv_, gx, (uint32_t)M, 1, 128, 1, 1,
                       x, lin.w, lin.scale_f32, bptr, y, M, lin.N, lin.K, is_g128, has_b);
        }
    } else {
        static const bool no_bf16_xmx_m8 = env_flag_on("XE_HY41_NO_BF16_XMX_M8");
        static const bool no_bf16_k16 = env_flag_on("XE_HY41_NO_BF16_K16");
        if (M >= 1 && M <= 16 && lin.K >= 512 && k_bf16_xmx_m8_k16_ != nullptr && !no_bf16_k16 && !no_bf16_xmx_m8) {
            const uint32_t gx = (uint32_t)((lin.N + 15) / 16);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            void* bptr = lin.bias ? lin.bias : d_dummy_;
            const int has_b = lin.bias ? 1 : 0;
            const int out_f32 = 0;
            l0_.launch(k_bf16_xmx_m8_k16_, gx, gy, 1, 256, 1, 1,
                       x, lin.w, bptr, y, M, lin.N, lin.K, has_b, out_f32);
        } else if (M >= 1 && M <= 16 && k_bf16_xmx_m8_ != nullptr && !no_bf16_xmx_m8) {
            const uint32_t gx = (uint32_t)((lin.N + 15) / 16);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            void* bptr = lin.bias ? lin.bias : d_dummy_;
            const int has_b = lin.bias ? 1 : 0;
            const int out_f32 = 0;
            l0_.launch(k_bf16_xmx_m8_, gx, gy, 1, 64, 1, 1,
                       x, lin.w, bptr, y, M, lin.N, lin.K, has_b, out_f32);
        } else if (M > 1 && !lin.bias && (lin.K & 31) == 0) {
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
        (void)ts_projection_name(0, lin.is_fp8 ? "hy41_fp8" : (lin.is_int8 ? "hy41_i8" : "hy41_bf16"));
    }
}

void Hy41Engine::launch_linear_pair(const Hy41Linear& a, const Hy41Linear& b,
                                    void* x, void* ya, void* yb, int M) {
    if (M <= 16 && a.exl3.valid() && b.exl3.valid() &&
        hy41_exl3_dense_linear_multi(l0_, exl3_k_, exl3_scratch_, a.exl3, b.exl3, nullptr,
                                     x, ya, yb, nullptr, M)) {
        return;
    }
    launch_linear(a, x, ya, M);
    launch_linear(b, x, yb, M);
}

void Hy41Engine::launch_linear_triple(const Hy41Linear& a, const Hy41Linear& b, const Hy41Linear& c,
                                      void* x, void* ya, void* yb, void* yc, int M) {
    if (M <= 16 && a.exl3.valid() && b.exl3.valid() && c.exl3.valid() &&
        hy41_exl3_dense_linear_multi(l0_, exl3_k_, exl3_scratch_, a.exl3, b.exl3, &c.exl3,
                                     x, ya, yb, yc, M)) {
        return;
    }
    launch_linear(a, x, ya, M);
    launch_linear_pair(b, c, x, yb, yc, M);
}

void Hy41Engine::launch_lm_head(void* x, void* logits_out, int M) {
    const int V = tp_plan_.local_vocab;
    const int H = cfg_.hidden_size;
    if (lm_head_exl3_.valid()) {
        hy41_exl3_lm_head(l0_, exl3_k_, exl3_scratch_, lm_head_exl3_, x, logits_out, M);
        return;
    }
    if (lm_head_i8_) {
        const int is_g128 = 1;
        static const bool no_i8_xmx_m8 = env_flag_on("XE_HY41_NO_I8_XMX_M8");
        if (M > 16) {
            const uint32_t gx = (uint32_t)((V + 63) / 64);
            const uint32_t gy = (uint32_t)((M + 31) / 32);
            const int has_b = 0;
            const int out_f32 = 1;
            l0_.launch(k_i8_xmx_, gx, gy, 1, 128, 1, 1,
                       x, lm_head_i8_, lm_head_i8_scale_, d_dummy_, logits_out,
                       M, V, H, is_g128, has_b, out_f32);
        } else if (M >= 1 && k_i8_xmx_m8_ != nullptr && !no_i8_xmx_m8) {
            const uint32_t gx = (uint32_t)((V + 63) / 64);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            const int has_b = 0;
            const int out_f32 = 1;
            l0_.launch(k_i8_xmx_m8_, gx, gy, 1, 64, 1, 1,
                       x, lm_head_i8_, lm_head_i8_scale_, d_dummy_, logits_out,
                       M, V, H, is_g128, has_b, out_f32);
        } else {
            l0_.launch(k_i8_lm_head_, (uint32_t)((V + 7) / 8), (uint32_t)M, 1, 128, 1, 1,
                       x, lm_head_i8_, lm_head_i8_scale_, logits_out, M, V, H, is_g128);
        }
    } else {
        l0_.launch(k_lm_head_, (uint32_t)((V + 7) / 8), (uint32_t)M, 1, 128, 1, 1,
                   x, lm_head_, logits_out, M, V, H);
    }
}

void Hy41Engine::prepare_layer_experts(int moe_layer_idx, const std::vector<int>& unique_eids, uint64_t epoch,
                                       std::vector<int>& out_vslots, bool wait_ccs_first) {
    const int E = cfg_.n_routed_experts;
    out_vslots.assign(unique_eids.size(), -1);

    std::vector<size_t> miss_indices;
    miss_indices.reserve(unique_eids.size());
    for (size_t i = 0; i < unique_eids.size(); ++i) {
        const int key = moe_layer_idx * E + unique_eids[i];
        const int vslot = vram_lru_->lookup(key);
        if (vslot >= 0) {
            vram_lru_->touch(vslot);
            vram_lru_->pin(vslot, epoch);
            out_vslots[i] = vslot;
            ++moe_vram_hits_;
        } else {
            miss_indices.push_back(i);
        }
    }
    if (miss_indices.empty()) return;

    std::vector<Hy41ColdReadReq> cold_reqs;
    std::vector<Hy41BcsTransfer> bcs_xfers;
    cold_reqs.reserve(miss_indices.size());
    bcs_xfers.reserve(miss_indices.size());

    if (host_lru_) {
        for (size_t idx : miss_indices) {
            const int eid = unique_eids[idx];
            const int key = moe_layer_idx * E + eid;
            int evicted_key = -1;
            const int vslot = vram_lru_->take_victim_lfu(epoch, 8, &evicted_key);
            uint8_t* dst_dev = (uint8_t*)d_expert_slab_ + (size_t)vslot * expert_slot_bytes_;
            out_vslots[idx] = vslot;

            int hslot = host_lru_->lookup(key);
            if (hslot >= 0) {
                host_lru_->touch(hslot);
                host_lru_->pin(hslot, epoch);
                const uint8_t* src_host = (const uint8_t*)host_chunks_[(size_t)(hslot / slots_per_host_chunk_)] +
                                          (size_t)(hslot % slots_per_host_chunk_) * expert_slot_bytes_;
                bcs_xfers.push_back({dst_dev, src_host, expert_slot_bytes_});
                ++moe_ram_hits_;
            } else {
                int hev = -1;
                hslot = host_lru_->take_victim_lfu(epoch, 8, &hev);
                uint8_t* host_ptr = (uint8_t*)host_chunks_[(size_t)(hslot / slots_per_host_chunk_)] +
                                    (size_t)(hslot % slots_per_host_chunk_) * expert_slot_bytes_;
                cold_reqs.push_back({moe_layer_idx, eid, host_ptr});
                host_lru_->assign(hslot, key);
                host_lru_->pin(hslot, epoch);
                bcs_xfers.push_back({dst_dev, host_ptr, expert_slot_bytes_});
            }
            vram_lru_->assign(vslot, key);
            vram_lru_->pin(vslot, epoch);
        }

        if (!cold_reqs.empty()) {
            cold_pool_->read_batch(cold_reqs.data(), cold_reqs.size());
            moe_nvme_reads_ += cold_reqs.size();
        }
        if (!bcs_xfers.empty()) {
            bcs_mover_.submit_batch(l0_, bcs_xfers.data(), bcs_xfers.size(), wait_ccs_first);
        }
        return;
    }

    // No host tier: read in waves of staging_slots_ -> H2D -> sync
    size_t pos = 0;
    while (pos < miss_indices.size()) {
        const size_t wave = std::min<size_t>((size_t)staging_slots_, miss_indices.size() - pos);
        cold_reqs.clear();
        for (size_t w = 0; w < wave; ++w) {
            const size_t idx = miss_indices[pos + w];
            const int eid = unique_eids[idx];
            const int key = moe_layer_idx * E + eid;
            int evicted_key = -1;
            const int vslot = vram_lru_->take_victim_lfu(epoch, 8, &evicted_key);
            out_vslots[idx] = vslot;
            vram_lru_->assign(vslot, key);
            vram_lru_->pin(vslot, epoch);
            uint8_t* st_ptr = (uint8_t*)h_staging_slab_ + w * expert_slot_bytes_;
            cold_reqs.push_back({moe_layer_idx, eid, st_ptr});
        }
        cold_pool_->read_batch(cold_reqs.data(), cold_reqs.size());
        moe_nvme_reads_ += cold_reqs.size();
        for (size_t w = 0; w < wave; ++w) {
            const int vslot = out_vslots[miss_indices[pos + w]];
            void* dst_dev = (uint8_t*)d_expert_slab_ + (size_t)vslot * expert_slot_bytes_;
            const void* st_ptr = (const uint8_t*)h_staging_slab_ + w * expert_slot_bytes_;
            l0_.h2d(dst_dev, st_ptr, expert_slot_bytes_);
        }
        l0_.sync();
        pos += wave;
    }
}

void Hy41Engine::prepare_engram_for_graph(const int32_t* tok_ids, int M, int cur_pos) {
    if (opt_.disable_engram || !engram_store_ || M <= 0) return;
    const int n_el = (int)cfg_.engram_layer_indices.size();
    if (n_el <= 0) return;
    const int n_heads = (cfg_.engram_max_ngram_size - 1) * cfg_.engram_n_head_per_ngram;
    const int hdim = cfg_.engram_n_embed_per_ngram / cfg_.engram_n_head_per_ngram;
    const size_t engram_bytes = (size_t)M * (size_t)(n_heads * hdim) * sizeof(uint16_t);

    if (external_engram_chunk_id_ > 0 && engram_prefetch_) {
        for (int el = 0; el < n_el; ++el) {
            void* pinned_dst = h_engram_pinned_layers_[(size_t)(el & 3)];
            const uint16_t* prefetched = engram_prefetch_->wait_layer(el, nullptr, external_engram_chunk_id_);
            if (prefetched != static_cast<const uint16_t*>(pinned_dst)) {
                std::memcpy(pinned_dst, prefetched, engram_bytes);
            }
        }
    } else {
        engram_hash_.hash(tok_ids, M, cur_pos, h_engram_rows_);
        std::array<uint16_t*, 4> pinned_ptrs{};
        for (int el = 0; el < n_el && el < 4; ++el) {
            pinned_ptrs[(size_t)el] = static_cast<uint16_t*>(h_engram_pinned_layers_[(size_t)el]);
        }
        engram_store_->fetch_all_layers(M, n_heads, h_engram_rows_.data(), pinned_ptrs.data(), 0, n_el);
    }

    auto* mask_dst = static_cast<int32_t*>(h_engram_mask_pinned_);
    for (int t = 0; t < M; ++t) {
        mask_dst[t] = (tok_ids[t] != cfg_.engram_pad_id && tok_ids[t] != cfg_.image_token_id) ? 1 : 0;
    }
}

void Hy41Engine::run_engram(int layer_idx, int M, const int32_t* tok_ids, const int64_t* engram_rows) {
    const auto& lw = layers_[(size_t)layer_idx];
    if (lw.engram_idx < 0 || !engram_store_) return;

    const int n_heads = (cfg_.engram_max_ngram_size - 1) * cfg_.engram_n_head_per_ngram;
    const int hdim = cfg_.engram_n_embed_per_ngram / cfg_.engram_n_head_per_ngram;
    const int el = lw.engram_idx;
    const size_t engram_bytes = (size_t)M * (size_t)(n_heads * hdim) * sizeof(uint16_t);
    void* pinned_dst = h_engram_pinned_layers_[(size_t)(el & 3)];

    if (!graph_recording_) {
        if (engram_prefetch_active_ && engram_prefetch_) {
            const uint16_t* prefetched = engram_prefetch_->wait_layer(el, nullptr, engram_chunk_id_);
            if (prefetched != static_cast<const uint16_t*>(pinned_dst)) {
                std::memcpy(pinned_dst, prefetched, engram_bytes);
            }
        } else {
            const int n_el = engram_hash_.n_layers;
            auto* dst = static_cast<uint16_t*>(pinned_dst);
            for (int t = 0; t < M; ++t) {
                const int64_t* rptr = engram_rows + ((size_t)t * (size_t)n_el + (size_t)el) * (size_t)n_heads;
                engram_store_->fetch_rows(el, rptr, n_heads, dst + (size_t)t * (size_t)(n_heads * hdim));
            }
        }
        auto* mask_dst = static_cast<int32_t*>(h_engram_mask_pinned_);
        for (int t = 0; t < M; ++t) {
            mask_dst[t] = (tok_ids[t] != cfg_.engram_pad_id && tok_ids[t] != cfg_.image_token_id) ? 1 : 0;
        }
    }

    l0_.h2d(d_engram_raw_, pinned_dst, engram_bytes);
    l0_.h2d(d_engram_mask_, h_engram_mask_pinned_, (size_t)M * sizeof(int32_t));

    const int total_mh = M * n_heads;
    l0_.launch(k_engram_hnorm_, (uint32_t)((total_mh + 7) / 8), 1, 1, 128, 1, 1,
               d_engram_raw_, lw.engram.lookup_per_head_norms, d_engram_norm_, M, n_heads, hdim);

    launch_linear(lw.engram.value_proj, d_engram_norm_, d_engram_v_, M);
    if (lw.engram.key_projs_stacked.w != nullptr) {
        launch_linear(lw.engram.key_projs_stacked, d_engram_norm_, d_engram_k_, M);
    } else {
        const size_t eng_row_bytes = (size_t)cfg_.hidden_size * sizeof(uint16_t);
        for (int s = 0; s < cfg_.hc_mult; ++s) {
            if (M == 1) {
                void* k_dst = (uint16_t*)d_engram_k_ + (size_t)s * (size_t)cfg_.hidden_size;
                launch_linear(lw.engram.key_projs[(size_t)s], d_engram_norm_, k_dst, 1);
            } else {
                launch_linear(lw.engram.key_projs[(size_t)s], d_engram_norm_, d_sub_out_, M);
                l0_.d2d_2d(d_engram_k_, (size_t)cfg_.hc_mult * eng_row_bytes, (size_t)s * eng_row_bytes,
                           d_sub_out_, eng_row_bytes, eng_row_bytes, (size_t)M);
            }
        }
    }

    l0_.launch(k_engram_gate_add_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_engram_k_, d_engram_v_, lw.engram.norm_key, lw.engram.norm_query,
               lw.engram.pre_gamma, lw.engram.hc_scales, d_engram_mask_, d_streams_,
               cfg_.hidden_size, cfg_.hc_mult);
}

void Hy41Engine::run_attention(int layer_idx, int M, int start_pos, bool skip_allreduce, bool capture_dfly_idx) {
    auto& lw = layers_[(size_t)layer_idx];
    const int n_heads = tp_plan_.layers[(size_t)layer_idx].local_heads;
    const int qk_dim = cfg_.qk_head_dim();
    const int kv_dim = cfg_.kv_latent_dim();
    void* inv_freq = lw.is_swa ? d_inv_freq_swa_ : d_inv_freq_dsa_;
    const bool use_fused_q_absorb = (M <= 16 && k_mla_absorb_q_rope_t_ != nullptr);
    void* pos_buf = static_cast<void*>(target_graph_.meta());
    if (!graph_recording_ && target_graph_.meta()) {
        target_graph_.meta()->pos = start_pos;
    }

    // 1. Q low-rank + Output gate (paired EXL3 sharing input d_norm_) -> norm -> Q up-proj (-> RoPE for prefill)
    launch_linear_pair(lw.q_a_proj, lw.linear_gate, d_norm_, d_q_a_, d_attn_gate_, M);
    l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
               d_q_a_, lw.q_a_layernorm, d_q_a_norm_, cfg_.q_lora_rank, cfg_.q_lora_rank, cfg_.q_lora_rank,
               cfg_.rms_norm_eps);
    launch_linear(lw.q_b_proj, d_q_a_norm_, d_q_b_, M);
    if (!use_fused_q_absorb) {
        const int half_r = cfg_.qk_rope_head_dim / 2;
        const int total = M * n_heads * half_r;
        l0_.launch(k_rope_, (uint32_t)((total + 127) / 128), 1, 1, 128, 1, 1,
                   d_q_b_, inv_freq, start_pos, M, n_heads, qk_dim, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim);
    }

    // 2. KV latent + k_rot -> fused norm + interleaved RoPE + KV cache store (1 launch instead of 2!)
    launch_linear(lw.kv_a_proj_with_mqa, d_norm_, d_kv_a_, M);
    {
        const int ring_cap = lw.is_swa ? swa_ring_cap_ : 0;
        if (graph_recording_ && k_kv_norm_rope_store_dynpos_ != nullptr && pos_buf != nullptr) {
            l0_.launch(k_kv_norm_rope_store_dynpos_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_kv_a_, lw.kv_a_layernorm, inv_freq, lw.kv_cache, pos_buf,
                       cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, ring_cap, cfg_.rms_norm_eps);
        } else if (k_kv_norm_rope_store_ != nullptr) {
            l0_.launch(k_kv_norm_rope_store_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_kv_a_, lw.kv_a_layernorm, inv_freq, lw.kv_cache, start_pos,
                       cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, ring_cap, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_kv_a_, lw.kv_a_layernorm, d_kv_norm_, cfg_.kv_lora_rank, kv_dim, cfg_.kv_lora_rank,
                       cfg_.rms_norm_eps);
            const int total = M * kv_dim;
            l0_.launch(k_kv_store_, (uint32_t)((total + 127) / 128), 1, 1, 128, 1, 1,
                       d_kv_norm_, d_kv_a_, inv_freq, lw.kv_cache, start_pos, M,
                       cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, ring_cap);
        }
    }

    // 3. Absorb coalesced W_k^T into Q (+ fused Q RoPE when M <= 16!) -> q_full [M, n_heads, 576]
    static const bool no_mla_absorb_xmx_m8 = env_flag_on("XE_HY41_NO_MLA_ABSORB_XMX_M8");
    if (use_fused_q_absorb) {
        if (M >= 1 && !no_mla_absorb_xmx_m8 && k_mla_absorb_q_rope_t_xmx_m8_ != nullptr) {
            const uint32_t gx = (uint32_t)((cfg_.kv_lora_rank + 31) / 32);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            if (graph_recording_ && k_mla_absorb_q_rope_t_xmx_m8_dynpos_ != nullptr && pos_buf != nullptr) {
                l0_.launch(k_mla_absorb_q_rope_t_xmx_m8_dynpos_, gx, gy, (uint32_t)n_heads, 32, 1, 1,
                           d_q_b_, lw.kv_b_wk_t, inv_freq, d_q_full_, pos_buf, M, n_heads,
                           cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.kv_lora_rank);
            } else {
                l0_.launch(k_mla_absorb_q_rope_t_xmx_m8_, gx, gy, (uint32_t)n_heads, 32, 1, 1,
                           d_q_b_, lw.kv_b_wk_t, inv_freq, d_q_full_, start_pos, M, n_heads,
                           cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.kv_lora_rank);
            }
        } else if (M >= 1 && k_mla_absorb_q_rope_t_mr_ != nullptr) {
            const uint32_t gx = (uint32_t)((cfg_.kv_lora_rank + 31) / 32);
            const uint32_t gz = (uint32_t)((M + 7) / 8);
            if (graph_recording_ && k_mla_absorb_q_rope_t_mr_dynpos_ != nullptr && pos_buf != nullptr) {
                l0_.launch(k_mla_absorb_q_rope_t_mr_dynpos_, gx, (uint32_t)n_heads, gz, 128, 1, 1,
                           d_q_b_, lw.kv_b_wk_t, inv_freq, d_q_full_, pos_buf, M, n_heads,
                           cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.kv_lora_rank);
            } else {
                l0_.launch(k_mla_absorb_q_rope_t_mr_, gx, (uint32_t)n_heads, gz, 128, 1, 1,
                           d_q_b_, lw.kv_b_wk_t, inv_freq, d_q_full_, start_pos, M, n_heads,
                           cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.kv_lora_rank);
            }
        } else if (graph_recording_ && k_mla_absorb_q_rope_t_dynpos_ != nullptr && pos_buf != nullptr) {
            l0_.launch(k_mla_absorb_q_rope_t_dynpos_,
                       (uint32_t)((cfg_.kv_lora_rank + 31) / 32), (uint32_t)(M * n_heads), 1, 128, 1, 1,
                       d_q_b_, lw.kv_b_wk_t, inv_freq, d_q_full_, pos_buf, M, n_heads,
                       cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.kv_lora_rank);
        } else {
            l0_.launch(k_mla_absorb_q_rope_t_,
                       (uint32_t)((cfg_.kv_lora_rank + 31) / 32), (uint32_t)(M * n_heads), 1, 128, 1, 1,
                       d_q_b_, lw.kv_b_wk_t, inv_freq, d_q_full_, start_pos, M, n_heads,
                       cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.kv_lora_rank);
        }
    } else {
        const int zero_v_dim = 0;
        l0_.launch(k_mla_absorb_q_xmx_,
                   (uint32_t)((cfg_.kv_lora_rank + 63) / 64), (uint32_t)((M + 31) / 32), (uint32_t)n_heads,
                   128, 1, 1,
                   d_q_b_, lw.kv_b_wk_t, d_q_full_, M, n_heads,
                   cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, zero_v_dim, cfg_.kv_lora_rank);
    }

    // 5. Compressed Indexer for DSA layers
    //    `group_keys_cache` is only read once `start_pos + M > cfg_.index_topk`, so pooling is deferred lazily
    //    until sparse attention actually engages (bit-exact ndiff=0, saves 11 launches/4 tok, 100% L0 graph hit rate!).
    int use_indices = 0;
    if (!lw.is_swa) {
        auto& ix = lw.indexer;
        launch_linear(ix.token_key_proj, d_norm_, d_idx_tk_, M);
        if (graph_recording_ && k_rmsnorm_at_pos_ != nullptr && pos_buf != nullptr) {
            l0_.launch(k_rmsnorm_at_pos_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_idx_tk_, ix.token_key_norm, ix.token_keys_cache, pos_buf,
                       cfg_.index_head_dim, cfg_.index_head_dim, cfg_.index_head_dim, cfg_.rms_norm_eps);
        } else {
            void* tk_dst = (uint16_t*)ix.token_keys_cache + (size_t)start_pos * (size_t)cfg_.index_head_dim;
            l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_idx_tk_, ix.token_key_norm, tk_dst, cfg_.index_head_dim, cfg_.index_head_dim,
                       cfg_.index_head_dim, cfg_.rms_norm_eps);
        }

        if (start_pos + M > cfg_.index_topk) {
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
            use_indices = 1;
            launch_linear(ix.query_proj, d_q_a_norm_, d_idx_q_, M);
            const int nope_i = cfg_.index_head_dim - cfg_.qk_rope_head_dim;
            const int half_r = cfg_.qk_rope_head_dim / 2;
            const int tot_r = M * cfg_.index_n_heads * half_r;
            l0_.launch(k_rope_, (uint32_t)((tot_r + 127) / 128), 1, 1, 128, 1, 1,
                       d_idx_q_, d_inv_freq_dsa_, start_pos, M, cfg_.index_n_heads,
                       cfg_.index_head_dim, nope_i, cfg_.qk_rope_head_dim);
            launch_linear(ix.head_w_proj, d_norm_, d_idx_hw_, M);

            // Tiled DSA indexer scoring (<=32 MiB d_idx_scores_ aliased onto d_attn_latent_) + GPU radix top-K.
            static const bool no_idx_xmx = env_flag_on("XE_HY41_NO_IDX_XMX");
            const int recall = cfg_.index_group_topk - 1;
            const int tile_rows = std::max(1, idx_score_tile_rows_);
            for (int r0 = 0; r0 < M; r0 += tile_rows) {
                const int rm = std::min(tile_rows, M - r0);
                const int sub_start = start_pos + r0;
                const int sub_vis = std::max(1, (sub_start + rm - 1) / cfg_.index_kpool);
                void* q_sub = static_cast<uint16_t*>(d_idx_q_) +
                              (size_t)r0 * (size_t)cfg_.index_n_heads * (size_t)cfg_.index_head_dim;
                void* hw_sub = static_cast<uint16_t*>(d_idx_hw_) + (size_t)r0 * (size_t)cfg_.index_n_heads;
                void* tbl_sub = static_cast<int32_t*>(d_idx_table_) + (size_t)r0 * (size_t)cfg_.index_topk;
                void* len_sub = static_cast<int32_t*>(d_idx_lens_) + (size_t)r0;
                if (rm >= 1 && cfg_.index_head_dim == 128 && k_idx_score_xmx_ != nullptr && !no_idx_xmx) {
                    l0_.launch(k_idx_score_xmx_, (uint32_t)((sub_vis + 127) / 128), (uint32_t)((rm + 15) / 16), 1,
                               128, 1, 1,
                               q_sub, hw_sub, ix.group_keys_cache, d_idx_scores_,
                               sub_start, rm, sub_vis, cfg_.index_kpool, cfg_.index_n_heads, cfg_.index_head_dim);
                } else {
                    l0_.launch(k_idx_score_, (uint32_t)((sub_vis + 7) / 8), (uint32_t)rm, 1, 128, 1, 1,
                               q_sub, hw_sub, ix.group_keys_cache, d_idx_scores_,
                               sub_start, rm, sub_vis, cfg_.index_kpool, cfg_.index_n_heads, cfg_.index_head_dim);
                }
                l0_.launch(k_idx_topk_, (uint32_t)rm, 1, 1, 128, 1, 1,
                           d_idx_scores_, tbl_sub, len_sub,
                           sub_start, rm, sub_vis, cfg_.index_kpool, recall, cfg_.index_topk);
            }

            if (capture_dfly_idx && dfly_ && h_last_dsa_idx_row_ && h_last_dsa_idx_len_) {
                const int last_r = M - 1;
                l0_.d2h(h_last_dsa_idx_row_ + (size_t)layer_idx * (size_t)cfg_.index_topk,
                        static_cast<int32_t*>(d_idx_table_) + (size_t)last_r * (size_t)cfg_.index_topk,
                        (size_t)cfg_.index_topk * sizeof(int32_t));
                l0_.d2h(h_last_dsa_idx_len_ + layer_idx,
                        static_cast<int32_t*>(d_idx_lens_) + (size_t)last_r,
                        sizeof(int32_t));
            }
        }
    }

    // 6. Absorbed MLA Attention with Learnable Sink
    const float attn_scale = 1.0f / std::sqrt((float)qk_dim);
    const int ring_cap = lw.is_swa ? swa_ring_cap_ : 0;
    const int kv_len = start_pos + M;
    if (M > 16) {
        static const bool no_mla_swa_m4 = env_flag_on("XE_HY41_NO_MLA_SWA_M4");
        static const bool no_mla_dsa_h32 = env_flag_on("XE_HY41_NO_MLA_DSA_H32");
        const bool mla_xmx_dims_ok = (cfg_.kv_lora_rank <= 512 && kv_dim <= 576 &&
                                      (cfg_.kv_lora_rank % 16) == 0 && (kv_dim % 16) == 0);
        if (!use_indices && mla_xmx_dims_ok && k_mla_attn_prefill_swa_m4_ != nullptr && !no_mla_swa_m4) {
            l0_.launch(k_mla_attn_prefill_swa_m4_, (uint32_t)((n_heads + 7) / 8), (uint32_t)((M + 3) / 4), 1,
                       256, 1, 1,
                       d_q_full_, lw.kv_cache, lw.learnable_sink, d_idx_table_, d_idx_lens_, d_attn_latent_,
                       start_pos, M, n_heads, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                       ring_cap, cfg_.sliding_window, use_indices, cfg_.index_topk, attn_scale);
        } else if (use_indices && mla_xmx_dims_ok && k_mla_attn_prefill_dsa_h32_ != nullptr && !no_mla_dsa_h32) {
            l0_.launch(k_mla_attn_prefill_dsa_h32_, (uint32_t)((n_heads + 31) / 32), (uint32_t)M, 1,
                       256, 1, 1,
                       d_q_full_, lw.kv_cache, lw.learnable_sink, d_idx_table_, d_idx_lens_, d_attn_latent_,
                       start_pos, M, n_heads, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                       ring_cap, cfg_.sliding_window, use_indices, cfg_.index_topk, attn_scale);
        } else {
            l0_.launch(k_mla_attn_prefill_, (uint32_t)((n_heads + 7) / 8), (uint32_t)M, 1, 128, 1, 1,
                       d_q_full_, lw.kv_cache, lw.learnable_sink, d_idx_table_, d_idx_lens_, d_attn_latent_,
                       start_pos, M, n_heads, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                       ring_cap, cfg_.sliding_window, use_indices, cfg_.index_topk, attn_scale);
        }
    } else if (cfg_.kv_lora_rank == 512 && cfg_.qk_rope_head_dim == 64 && (n_heads % 8) == 0) {
        // Constant 8-split MLA across all kv_len so row r of M=2..16 verify is bit-identical to M=1 decode
        // even when crossing kv_len=128/512/index_topk (no split-count change -> 0-ULP drift).
        const int n_splits = hy41_mla_splits(kv_len, cfg_.index_topk, lw.is_swa);
        if (graph_recording_ && k_mla_attn_g8_split_dynpos_ != nullptr && pos_buf != nullptr) {
            l0_.launch(k_mla_attn_g8_split_dynpos_, (uint32_t)(n_heads / 8), (uint32_t)n_splits, (uint32_t)M, 128, 1, 1,
                       d_q_full_, lw.kv_cache, d_idx_table_, d_idx_lens_, d_mla_split_meta_, d_mla_split_acc_,
                       pos_buf, M, n_heads, ring_cap, cfg_.sliding_window, use_indices, cfg_.index_topk,
                       n_splits, attn_scale);
        } else {
            l0_.launch(k_mla_attn_g8_split_, (uint32_t)(n_heads / 8), (uint32_t)n_splits, (uint32_t)M, 128, 1, 1,
                       d_q_full_, lw.kv_cache, d_idx_table_, d_idx_lens_, d_mla_split_meta_, d_mla_split_acc_,
                       start_pos, M, n_heads, ring_cap, cfg_.sliding_window, use_indices, cfg_.index_topk,
                       n_splits, attn_scale);
        }
        l0_.launch(k_mla_attn_g8_reduce_, (uint32_t)(M * n_heads), 1, 1, 128, 1, 1,
                   d_mla_split_meta_, d_mla_split_acc_, lw.learnable_sink, d_attn_latent_,
                   n_heads, n_splits);
    } else {
        l0_.launch(k_mla_attn_, (uint32_t)(M * n_heads), 1, 1, 128, 1, 1,
                   d_q_full_, lw.kv_cache, lw.learnable_sink, d_idx_table_, d_idx_lens_, d_attn_latent_,
                   start_pos, M, n_heads, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                   ring_cap, cfg_.sliding_window, use_indices, cfg_.index_topk, attn_scale);
    }

    // 7. V up-projection (pure W_v with nope_dim=0) * sigmoid(gate) -> o_proj (+ optional TP=2 P2P AllReduce)
    const int zero_nope_dim = 0;
    static const bool no_mla_out_xmx = env_flag_on("XE_HY41_NO_MLA_OUT_XMX");
    static const bool no_mla_out_xmx_m8 = env_flag_on("XE_HY41_NO_MLA_OUT_XMX_M8");
    if (M > 16) {
        l0_.launch(k_mla_out_gate_xmx_,
                   (uint32_t)((cfg_.v_head_dim + 63) / 64), (uint32_t)((M + 31) / 32), (uint32_t)n_heads,
                   128, 1, 1,
                   d_attn_latent_, lw.kv_b_wv, d_attn_gate_, d_attn_out_,
                   M, n_heads, zero_nope_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);
    } else if (!no_mla_out_xmx && !no_mla_out_xmx_m8 && M >= 1 && k_mla_out_gate_xmx_m8_ != nullptr) {
        l0_.launch(k_mla_out_gate_xmx_m8_,
                   (uint32_t)((cfg_.v_head_dim + 31) / 32), (uint32_t)((M + 7) / 8), (uint32_t)n_heads,
                   32, 1, 1,
                   d_attn_latent_, lw.kv_b_wv, d_attn_gate_, d_attn_out_,
                   M, n_heads, zero_nope_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);
    } else if (!no_mla_out_xmx && M >= 1 && k_mla_out_gate_xmx_ != nullptr) {
        l0_.launch(k_mla_out_gate_xmx_,
                   (uint32_t)((cfg_.v_head_dim + 63) / 64), (uint32_t)((M + 31) / 32), (uint32_t)n_heads,
                   128, 1, 1,
                   d_attn_latent_, lw.kv_b_wv, d_attn_gate_, d_attn_out_,
                   M, n_heads, zero_nope_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);
    } else {
        l0_.launch(k_mla_out_gate_, (uint32_t)((cfg_.v_head_dim + 7) / 8), (uint32_t)(M * n_heads), 1, 128, 1, 1,
                   d_attn_latent_, lw.kv_b_wv, d_attn_gate_, d_attn_out_,
                   M, n_heads, zero_nope_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);
    }
    const auto tp_cfg = hy41_tp_prefill_config();
    const auto k_pack_i8 = static_cast<ze_kernel_handle_t>(tp_state_.k_pack_i8_g128_);
    const auto k_unpack_i8 = static_cast<ze_kernel_handle_t>(tp_state_.k_unpack_add_i8_g128_);
    bool overlapped = false;
    if (!skip_allreduce && tp_plan_.tp_size > 1 && tp_comm_ && M >= tp_cfg.min_overlap_rows) {
        const size_t o_k_bytes = static_cast<size_t>(lw.o_proj.K) * sizeof(uint16_t);
        const size_t h_bytes = static_cast<size_t>(cfg_.hidden_size) * sizeof(uint16_t);
        overlapped = tp_comm_->allreduce_prefill_overlap_l0(
            l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, cfg_.hidden_size, tp_cfg,
            k_tp2_barrier_, k_add_bf16_, k_pack_i8, k_unpack_i8,
            [&](int r0, int nr) {
                launch_linear(lw.o_proj,
                              static_cast<uint8_t*>(d_attn_out_) + static_cast<size_t>(r0) * o_k_bytes,
                              static_cast<uint8_t*>(d_sub_out_) + static_cast<size_t>(r0) * h_bytes, nr);
            },
            []() {});
    }
    if (!overlapped) {
        launch_linear(lw.o_proj, d_attn_out_, d_sub_out_, M);
        if (!skip_allreduce && tp_plan_.tp_size > 1 && tp_comm_) {
            tp_comm_->allreduce_prefill_l0(l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, cfg_.hidden_size, tp_cfg,
                                           k_tp2_ar_p2p_, k_tp2_barrier_, k_add_bf16_, k_pack_i8, k_unpack_i8);
        }
    }
}

void Hy41Engine::run_moe_exl3_slab(int layer_idx, int M, bool skip_allreduce) {
    const auto& lw = layers_[(size_t)layer_idx];
    const auto& tsp = tp_plan_.layers[(size_t)layer_idx];
    const int H = cfg_.hidden_size;
    const int Ldim = cfg_.routed_expert_hidden_size;
    const int Idim = cfg_.moe_intermediate_size;
    const int E = cfg_.n_routed_experts;
    const int top_k = cfg_.num_experts_per_tok;
    const int lat_tot = M * Ldim;

    int moe_idx = 0;
    for (int l = layer_start_; l < layer_idx; ++l) {
        if (layers_[(size_t)l].is_moe) ++moe_idx;
    }
    const int hi_base = exl3_hi_layer_base_[(size_t)layer_idx];
    const bool is_hi = (hi_base >= 0);
    const int lo_idx = exl3_lo_moe_idx_[(size_t)layer_idx];
    void* active_slab = is_hi ? d_expert_slab_hi_ : d_expert_slab_;
    const uint64_t sb = is_hi ? exl3_hi_slot_bytes_ : expert_slot_bytes_;
    const auto& off = is_hi ? exl3_hi_slab_off_ : exl3_slab_off_;

    // 1. Router top-16 (128-WI 8-SG 4-reg parallel top-K) + fused latent down_proj + shared expert
    static const bool no_router_xmx_m8 = env_flag_on("XE_HY41_NO_ROUTER_XMX_M8");
    static const bool no_router_k16 = env_flag_on("XE_HY41_NO_ROUTER_K16");
    static const bool no_router_xmx_prefill = env_flag_on("XE_HY41_NO_ROUTER_XMX_PREFILL");
    if (k_router_logits_ && (k_router_topk_fast_sg16_ || k_router_topk_fast_)) {
        if (M > 16 && k_router_logits_xmx_prefill_ != nullptr && !no_router_xmx_prefill) {
            l0_.launch(k_router_logits_xmx_prefill_, (uint32_t)((E + 63) / 64), (uint32_t)((M + 31) / 32), 1, 128, 1, 1,
                       d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                       M, H, E);
        } else if (M >= 1 && M <= 16 && H >= 512 && k_router_logits_xmx_m8_k16_ != nullptr && !no_router_k16 && !no_router_xmx_m8) {
            l0_.launch(k_router_logits_xmx_m8_k16_, (uint32_t)((E + 15) / 16), (uint32_t)((M + 7) / 8), 1, 256, 1, 1,
                       d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                       M, H, E);
        } else if (M >= 1 && M <= 16 && k_router_logits_xmx_m8_ != nullptr && !no_router_xmx_m8) {
            l0_.launch(k_router_logits_xmx_m8_, (uint32_t)((E + 15) / 16), (uint32_t)((M + 7) / 8), 1, 64, 1, 1,
                       d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                       M, H, E);
        } else {
            l0_.launch(k_router_logits_, (uint32_t)((E + 7) / 8), (uint32_t)M, 1, 128, 1, 1,
                       d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                       M, H, E);
        }
        if (k_router_topk_fast_sg16_ && E <= 512 && top_k <= 16) {
            l0_.launch(k_router_topk_fast_sg16_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_router_probs_, d_router_scores_, d_moe_topk_ids_, d_moe_topk_w_,
                       E, top_k, cfg_.routed_scaling_factor, cfg_.norm_topk_prob ? 1 : 0);
        } else {
            l0_.launch(k_router_topk_fast_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_router_probs_, d_router_scores_, d_moe_topk_ids_, d_moe_topk_w_,
                       E, top_k, cfg_.routed_scaling_factor, cfg_.norm_topk_prob ? 1 : 0);
        }
    } else {
        l0_.launch(k_router_topk_, (uint32_t)M, 1, 1, 128, 1, 1,
                   d_norm_, lw.router_w, lw.router_bias, d_moe_topk_ids_, d_moe_topk_w_,
                   H, E, top_k, cfg_.routed_scaling_factor, cfg_.norm_topk_prob ? 1 : 0);
    }
    bool dense_gu_launched = false;
    bool dense_tail_launched = false;
    bool acc_zeroed = false;
    static const bool no_silu_down_fuse = env_flag_on("XE_HY41_NO_SILU_DOWN_FUSE");
    auto launch_routed_down_and_sh_gu = [&]() {
        if (dense_gu_launched) return;
        dense_gu_launched = true;
        launch_linear_triple(lw.routed_down_proj, lw.shared_gate, lw.shared_up,
                             d_norm_, d_moe_latent_in_, d_dense_g_, d_dense_u_, M);
    };
    auto launch_shared_tail = [&](bool zero_acc) {
        if (!dense_tail_launched) {
            dense_tail_launched = true;
            if (no_silu_down_fuse || !lw.shared_down.exl3.valid() ||
                !hy41_exl3_silu_down_linear(l0_, exl3_k_, exl3_scratch_, lw.shared_down.exl3,
                                            d_dense_g_, d_dense_u_, d_sub_out_, M)) {
                const int sh_tot = M * tsp.shared_inter_local;
                l0_.launch(k_swiglu_, (uint32_t)((sh_tot + 127) / 128), 1, 1, 128, 1, 1,
                           d_dense_g_, d_dense_u_, d_dense_act_, sh_tot);
                launch_linear(lw.shared_down, d_dense_act_, d_sub_out_, M);
            }
        }
        if (zero_acc && !acc_zeroed) {
            acc_zeroed = true;
            l0_.launch(k_zero_f32_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_moe_latent_acc_, lat_tot);
        }
    };
    auto launch_dense_and_shared = [&](bool zero_acc = true) {
        launch_routed_down_and_sh_gu();
        launch_shared_tail(zero_acc);
    };

    const auto b2_check = exl3_layer_bits2_[(size_t)layer_idx];
    const bool use_ha256 = (exl3_k_.moe_rot_asum_gu_slab != nullptr &&
                            exl3_k_.moe_swiglu_rot_asum_slab != nullptr &&
                            d_exl3_asum_g_ != nullptr && d_exl3_asum_u_ != nullptr && d_exl3_asum_d_ != nullptr &&
                            exl3_k_.moe_dec_slab_ha256(b2_check[0]) != nullptr &&
                            exl3_k_.moe_dec_slab_ha256(b2_check[1]) != nullptr &&
                            exl3_k_.moe_dec_slab_ha256(b2_check[2]) != nullptr &&
                            !env_flag_on("XE_HY41_NO_HA256"));

    // 100% static VRAM-resident fast path (all layers when !host_lru_, OR static-hi 2-slab layers 1/2/41):
    // ZERO host syncs / ZERO d2h / ZERO h2d!
    const bool static_vram_layer = is_hi || !host_lru_;
    if (static_vram_layer && (!hot_profile_ || tp_plan_.tp_rank != 0) &&
        M <= 16 && M * top_k <= 256 && k_exl3_plan_slab_small_) {
        static const bool no_moe_accum_rot = env_flag_on("XE_HY41_NO_MOE_ACCUM_ROT");
        const bool use_accum_rot = (!no_moe_accum_rot &&
                                    exl3_k_.moe_accum_rot_asum != nullptr &&
                                    exl3_k_.sk.pair_b8_enabled && exl3_k_.sk.pair_asum != nullptr &&
                                    lw.routed_up_proj.exl3.valid() && lw.routed_up_proj.exl3.bits2 == 12 &&
                                    (Ldim % 128) == 0 && (Ldim / 128) <= kExl3AsumPartStride);
        launch_dense_and_shared(!use_accum_rot);
        const int P = M * top_k;
        const int moe_base_slot = is_hi ? hi_base : (lo_idx * exl3_local_E_);
        const auto b2 = exl3_layer_bits2_[(size_t)layer_idx];
        const Dsv41MoePrefillKernels kp = exl3_k_.make_prefill_kernels();
        void* yp = exl3_pre_bufs_.q8;

        l0_.launch(k_exl3_plan_slab_small_, 1u, 1u, 1u, 128u, 1u, 1u,
                   d_moe_topk_ids_, d_moe_topk_w_, d_exl3_slot_map_,
                   d_exl3_tok_, d_exl3_pw_, d_exl3_ord_, d_exl3_slot_, d_exl3_grp_,
                   moe_base_slot, M, top_k, E);
        if (use_ha256) {
            l0_.launch(exl3_k_.moe_rot_asum_gu_slab, (uint32_t)P, 1u, 1u, 128u, 1u, 1u,
                       d_moe_latent_in_, d_exl3_tok_, d_exl3_slot_, active_slab,
                       exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_u, d_exl3_asum_g_, d_exl3_asum_u_,
                       sb, off[1], off[4], P, Ldim);
            if (b2[0] == b2[1]) {
                l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)P, 2u, 256u, 1u, 1u,
                           exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_u, d_exl3_asum_g_, d_exl3_asum_u_, active_slab, d_exl3_grp_,
                           exl3_pre_bufs_.gp, exl3_pre_bufs_.up, sb, off[0], off[2], off[3], off[5], Idim, Ldim, 1);
            } else {
                l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)P, 1u, 256u, 1u, 1u,
                           exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_g, d_exl3_asum_g_, d_exl3_asum_g_, active_slab, d_exl3_grp_,
                           exl3_pre_bufs_.gp, exl3_pre_bufs_.gp, sb, off[0], off[2], off[0], off[2], Idim, Ldim, 1);
                l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[1]), (uint32_t)((Idim + 127) / 128), (uint32_t)P, 1u, 256u, 1u, 1u,
                           exl3_pre_bufs_.a_u, exl3_pre_bufs_.a_u, d_exl3_asum_u_, d_exl3_asum_u_, active_slab, d_exl3_grp_,
                           exl3_pre_bufs_.up, exl3_pre_bufs_.up, sb, off[3], off[5], off[3], off[5], Idim, Ldim, 1);
            }
            l0_.launch(exl3_k_.moe_swiglu_rot_asum_slab, (uint32_t)P, 1u, 1u, 128u, 1u, 1u,
                       exl3_pre_bufs_.gp, exl3_pre_bufs_.up, d_exl3_pw_, d_exl3_slot_, active_slab,
                       exl3_pre_bufs_.a_d, d_exl3_asum_d_, sb, off[7], P, Idim, cfg_.swiglu_limit, 1);
            l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[2]), (uint32_t)((Ldim + 127) / 128), (uint32_t)P, 1u, 256u, 1u, 1u,
                       exl3_pre_bufs_.a_d, exl3_pre_bufs_.a_d, d_exl3_asum_d_, d_exl3_asum_d_, active_slab, d_exl3_grp_,
                       yp, yp, sb, off[6], off[8], off[6], off[8], Ldim, Idim, 1);
        } else {
            l0_.launch(kp.rot, (uint32_t)(Ldim / 128), (uint32_t)P, 2u, 16u, 1u, 1u,
                       d_moe_latent_in_, d_exl3_tok_, d_exl3_slot_, active_slab,
                       exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_u, sb, off[1], off[4], P, Ldim);
            if (b2[0] == b2[1]) {
                l0_.launch(kp.dec_kernel(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)P, 2u, 512u, 1u, 1u,
                           exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_u, active_slab, d_exl3_grp_,
                           exl3_pre_bufs_.gp, exl3_pre_bufs_.up, sb, off[0], off[2], off[3], off[5], Idim, Ldim, 1);
            } else {
                l0_.launch(kp.dec_kernel(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)P, 1u, 512u, 1u, 1u,
                           exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_g, active_slab, d_exl3_grp_,
                           exl3_pre_bufs_.gp, exl3_pre_bufs_.gp, sb, off[0], off[2], off[0], off[2], Idim, Ldim, 1);
                l0_.launch(kp.dec_kernel(b2[1]), (uint32_t)((Idim + 127) / 128), (uint32_t)P, 1u, 512u, 1u, 1u,
                           exl3_pre_bufs_.a_u, exl3_pre_bufs_.a_u, active_slab, d_exl3_grp_,
                           exl3_pre_bufs_.up, exl3_pre_bufs_.up, sb, off[3], off[5], off[3], off[5], Idim, Ldim, 1);
            }
            l0_.launch(exl3_k_.dsv41_swiglu_rot_slab, (uint32_t)(Idim / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                       exl3_pre_bufs_.gp, exl3_pre_bufs_.up, d_exl3_pw_, d_exl3_slot_, active_slab,
                       exl3_pre_bufs_.a_d, sb, off[7], P, Idim, cfg_.swiglu_limit, 1);
            l0_.launch(kp.dec_kernel(b2[2]), (uint32_t)((Ldim + 127) / 128), (uint32_t)P, 1u, 512u, 1u, 1u,
                       exl3_pre_bufs_.a_d, exl3_pre_bufs_.a_d, active_slab, d_exl3_grp_,
                       yp, yp, sb, off[6], off[8], off[6], off[8], Ldim, Idim, 1);
        }
        moe_vram_hits_ += (uint64_t)std::max(1, P / tp_plan_.tp_size);

        if (use_accum_rot) {
            const int n_blk = Ldim / 128;
            l0_.launch(exl3_k_.moe_accum_rot_asum, (uint32_t)n_blk, (uint32_t)M, 1u, 16u, 1u, 1u,
                       yp, d_exl3_ord_, lw.routed_up_proj.exl3.suh,
                       exl3_scratch_.dense_a_f16(), exl3_k_.sk.pair_asum,
                       M, Ldim, top_k, P);
            if (!hy41_exl3_dense_linear_prerot(l0_, exl3_k_, exl3_scratch_, lw.routed_up_proj.exl3,
                                               d_moe_routed_, M, n_blk)) {
                l0_.launch(k_zero_f32_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                           d_moe_latent_acc_, lat_tot);
                l0_.launch(kp.accum, (uint32_t)((Ldim + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                           yp, d_exl3_ord_, d_exl3_all_toks_, d_moe_latent_acc_, Ldim, top_k, 0, P);
                l0_.launch(k_f32_to_bf16_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                           d_moe_latent_acc_, d_moe_latent_out_, lat_tot);
                launch_linear(lw.routed_up_proj, d_moe_latent_out_, d_moe_routed_, M);
            }
        } else {
            l0_.launch(kp.accum, (uint32_t)((Ldim + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                       yp, d_exl3_ord_, d_exl3_all_toks_, d_moe_latent_acc_, Ldim, top_k, 0, P);
            l0_.launch(k_f32_to_bf16_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_moe_latent_acc_, d_moe_latent_out_, lat_tot);
            launch_linear(lw.routed_up_proj, d_moe_latent_out_, d_moe_routed_, M);
        }
        const int h_tot = M * H;
        l0_.launch(k_add_bf16_, (uint32_t)((h_tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_sub_out_, d_moe_routed_, d_sub_out_, h_tot);
        if (!skip_allreduce && tp_plan_.tp_size > 1 && tp_comm_) {
            tp_comm_->allreduce_bf16_l0(l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, H,
                                        k_tp2_ar_p2p_, k_tp2_barrier_, k_add_bf16_);
        }
        return;
    }

    const auto b2_layer = exl3_layer_bits2_[(size_t)layer_idx];
    const bool can_exl3_cpu_cold = (exl3_cpu_cold_max_ > 0 && exl3_cpu_cold_pool_ && host_lru_ && !is_hi &&
                                    M <= kHy41MaxVerifyK && h_latent_in_ && h_latent_acc_ &&
                                    exl3_cpu_cold_bits2_supported(b2_layer[0]) &&
                                    exl3_cpu_cold_bits2_supported(b2_layer[1]) &&
                                    exl3_cpu_cold_bits2_supported(b2_layer[2]));

    // Read top-k routing ids & weights (plus tiny 3 KiB latent input when CPU-cold hybrid is active) into pinned host USM.
    // Signal non-draining ev_topk and IMMEDIATELY launch remaining shared MLP on CCS so GPU stays 100% busy!
    int32_t* topk_ids_ptr = h_exl3_topk_ids_ ? h_exl3_topk_ids_ : h_topk_ids_.data();
    float* topk_w_ptr = h_exl3_topk_w_ ? h_exl3_topk_w_ : h_topk_w_.data();
    if (can_exl3_cpu_cold) {
        launch_routed_down_and_sh_gu();
    }
    l0_.d2h(topk_ids_ptr, d_moe_topk_ids_, (size_t)(M * top_k) * sizeof(int32_t));
    l0_.d2h(topk_w_ptr, d_moe_topk_w_, (size_t)(M * top_k) * sizeof(float));
    if (can_exl3_cpu_cold) {
        l0_.d2h(h_latent_in_, d_moe_latent_in_, (size_t)lat_tot * sizeof(uint16_t));
    }
    if (l0_.has_copy_engine()) {
        ze_event_handle_t ev_topk = l0_.copy_event(14);
        l0_.event_host_reset(ev_topk);
        l0_.ccs_barrier_signal(ev_topk);
        launch_dense_and_shared(!can_exl3_cpu_cold);
        l0_.event_host_sync_spin(ev_topk, 50u);
    } else {
        l0_.sync();
    }
    // Prior layer's prefill table uploads and ring reads have completed (CCS is strictly in-order).
    exl3_ptab_live_[0] = false;
    exl3_ptab_live_[1] = false;

    if (hot_profile_ && tp_plan_.tp_rank == 0) {
        hot_profile_->record(moe_idx, topk_ids_ptr, M * top_k);
    }

    // Retire any prior layer's async BCS0/BCS1 transfers (already finished during CCS/attention overlap)
    auto retire_all_bcs = [&]() {
        if (exl3_bcs1_live_) {
            if (l0_.has_copy_engine()) {
                ze_event_handle_t ev = l0_.copy_event(2);
                l0_.event_host_sync(ev);
                l0_.event_host_reset(ev);
            }
            exl3_bcs1_live_ = false;
        }
        if (exl3_bcs_bank1_live_) {
            if (l0_.has_copy_engine()) {
                ze_event_handle_t ev = l0_.copy_event(3);
                l0_.event_host_sync(ev);
                l0_.event_host_reset(ev);
            }
            exl3_bcs_bank1_live_ = false;
        }
        if (host_lru_ && !exl3_pending_evict_host_keys_.empty()) {
            for (int k : exl3_pending_evict_host_keys_) host_lru_->evict_key(k);
            exl3_pending_evict_host_keys_.clear();
        }
        if (exl3_demote_live_) {
            if (l0_.has_copy_engine()) {
                ze_event_handle_t ev = l0_.copy_event(1);
                l0_.event_host_sync(ev);
                l0_.event_host_reset(ev);
            }
            exl3_demote_live_ = false;
        }
    };
    retire_all_bcs();

    auto host_slot_ptr = [&](int hs) -> uint8_t* {
        return static_cast<uint8_t*>(host_chunks_[(size_t)(hs / slots_per_host_chunk_)]) +
               (size_t)(hs % slots_per_host_chunk_) * expert_slot_bytes_;
    };

    // Collect owned experts touched in this layer and split into VRAM hits vs Host-RAM misses (zero heap churn)
    auto& e_count = exl3_e_count_;
    std::fill(e_count.begin(), e_count.end(), 0);
    for (int i = 0; i < M * top_k; ++i) {
        const int e = topk_ids_ptr[i];
        if (e >= 0 && e < E) {
            const int lsl = exl3_e2local_[(size_t)e];
            if (lsl >= 0) ++e_count[(size_t)lsl];
        }
    }

    auto& hit_lsl = exl3_hit_lsl_;
    auto& miss_lsl = exl3_miss_lsl_;
    hit_lsl.clear();
    miss_lsl.clear();
    for (int lsl = 0; lsl < exl3_local_E_; ++lsl) {
        if (e_count[(size_t)lsl] == 0) continue;
        if (is_hi) {
            hit_lsl.push_back(lsl);
        } else {
            const int key = lo_idx * exl3_local_E_ + lsl;
            if (vram_lru_->lookup(key) >= 0) hit_lsl.push_back(lsl);
            else miss_lsl.push_back(lsl);
        }
    }

    const int n_hit = (int)hit_lsl.size();
    int n_miss = (int)miss_lsl.size();
    int k_cpu = 0;
    uint64_t cpu_host_epoch = 0;
    if (can_exl3_cpu_cold && n_miss > 0) {
        // Peel the coldest k_cpu RAM misses directly onto our AVX2+FMA CPU pool in parallel with GPU!
        // Zero PCIe weight transfers, zero VRAM evictions, zero extra host syncs!
        k_cpu = exl3_cpu_cold_pick_count(n_miss, exl3_cpu_cold_max_, exl3_cpu_ema_ms_, exl3_bcs_ema_ms_, 0.16);
        if (k_cpu > 0) {
            // Sort misses by ascending hit_freq so the coldest misses run on CPU while hotter ones promote on GPU.
            std::sort(miss_lsl.begin(), miss_lsl.end(), [&](int a, int b) {
                const uint16_t fa = vram_lru_->hit_freq(lo_idx * exl3_local_E_ + a);
                const uint16_t fb = vram_lru_->hit_freq(lo_idx * exl3_local_E_ + b);
                return fa < fb;
            });
            exl3_cpu_miss_lsl_.assign(miss_lsl.begin(), miss_lsl.begin() + k_cpu);
            exl3_gpu_miss_lsl_.assign(miss_lsl.begin() + k_cpu, miss_lsl.end());
            miss_lsl.swap(exl3_gpu_miss_lsl_);
            n_miss = (int)miss_lsl.size();

            // Build CPU tasks reading host_slot_ptr(src_hs) in place
            cpu_host_epoch = ++step_epoch_;
            std::array<size_t, 9> off_sz{};
            for (size_t oi = 0; oi < 9; ++oi) off_sz[oi] = (size_t)off[oi];
            exl3_cpu_tasks_.resize((size_t)k_cpu);
            for (int ci = 0; ci < k_cpu; ++ci) {
                const int cur_lsl = exl3_cpu_miss_lsl_[(size_t)ci];
                const int key = lo_idx * exl3_local_E_ + cur_lsl;
                const int src_hs = host_lru_->lookup(key);
                if (src_hs < 0) throw std::runtime_error("Hy41 EXL3 CPU-cold invariant violated: key missing from host_lru");
                host_lru_->pin(src_hs, cpu_host_epoch);
                vram_lru_->note_hit(key);
                Exl3CpuColdTask& t = exl3_cpu_tasks_[(size_t)ci];
                t.slot = host_slot_ptr(src_hs);
                t.off = off_sz;
                t.bits2 = b2_layer;
                t.n_rows = 0;
            }
            // Populate (row, weight) pairs for each CPU expert
            for (int r = 0; r < M; ++r) {
                for (int j = 0; j < top_k; ++j) {
                    const int mk = r * top_k + j;
                    const int e = topk_ids_ptr[mk];
                    if (e < 0 || e >= E) continue;
                    const int lsl = exl3_e2local_[(size_t)e];
                    if (lsl < 0) continue;
                    for (int ci = 0; ci < k_cpu; ++ci) {
                        if (exl3_cpu_miss_lsl_[(size_t)ci] == lsl) {
                            Exl3CpuColdTask& t = exl3_cpu_tasks_[(size_t)ci];
                            if (t.n_rows < kExl3CpuColdMaxRowsPerExpert) {
                                t.rows[t.n_rows] = r;
                                t.weights[t.n_rows] = topk_w_ptr[mk];
                                ++t.n_rows;
                            }
                            break;
                        }
                    }
                }
            }
            std::memset(h_latent_acc_, 0, (size_t)lat_tot * sizeof(float));
            exl3_cpu_cold_pool_->submit_async(static_cast<const uint16_t*>(h_latent_in_), M,
                                              exl3_cpu_tasks_.data(), k_cpu, cfg_.swiglu_limit,
                                              static_cast<float*>(h_latent_acc_));
        }
    }

    const int n_exp = n_hit + n_miss;
    if (n_exp == 0) {
        launch_dense_and_shared(k_cpu == 0);
        if (k_cpu > 0) {
            Exl3CpuColdStats cpu_st{};
            exl3_cpu_cold_pool_->wait(&cpu_st);
            const double per_exp = cpu_st.last_cpu_ms / std::max(1, k_cpu);
            if (per_exp > 0.01 && per_exp < 5.0) exl3_cpu_ema_ms_ = 0.8 * exl3_cpu_ema_ms_ + 0.2 * per_exp;
            l0_.h2d(d_moe_latent_acc_, h_latent_acc_, (size_t)lat_tot * sizeof(float));
            moe_ram_hits_ += (uint64_t)k_cpu;
        }
    } else {
        auto& experts = exl3_experts_;
        experts.clear();
        experts.insert(experts.end(), hit_lsl.begin(), hit_lsl.end());
        experts.insert(experts.end(), miss_lsl.begin(), miss_lsl.end());

        auto& lsl_to_idx = exl3_lsl_to_idx_;
        std::fill(lsl_to_idx.begin(), lsl_to_idx.end(), -1);
        auto& first = exl3_first_;
        first.resize((size_t)(n_exp + 1));
        first[0] = 0;
        for (int i = 0; i < n_exp; ++i) {
            lsl_to_idx[(size_t)experts[(size_t)i]] = i;
            first[(size_t)(i + 1)] = first[(size_t)i] + e_count[(size_t)experts[(size_t)i]];
        }
        const int P = first[(size_t)n_exp];

        const auto b2 = b2_layer;
        const Dsv41MoePrefillKernels kp = exl3_k_.make_prefill_kernels();

        if (M <= 16) {
            // 5-launch 128-GRF slab decode / DFly2.1 verify with zero-drain overlap & zero-H2D hit fast path!
            auto build_and_upload_meta = [&]() {
                auto& cur = exl3_cur_;
                cur.assign(first.begin(), first.end());
                auto& tok_pairs = exl3_tok_pairs_;
                for (int t = 0; t < M; ++t) {
                    tok_pairs.clear();
                    for (int j = 0; j < top_k; ++j) {
                        const int mk = t * top_k + j;
                        const int e = topk_ids_ptr[mk];
                        if (e < 0 || e >= E) continue;
                        const int lsl = exl3_e2local_[(size_t)e];
                        if (lsl < 0) continue;
                        const int ei = lsl_to_idx[(size_t)lsl];
                        if (ei < 0) continue; // handled by CPU cold-expert pool
                        const int p = cur[(size_t)ei]++;
                        h_exl3_tok_[p] = t;
                        h_exl3_pw_[p] = topk_w_ptr[mk];
                        tok_pairs.emplace_back(e, p);
                    }
                    // Ascending expert id order -> 100% cache-state-independent bit-exact ndiff=0!
                    std::sort(tok_pairs.begin(), tok_pairs.end());
                    for (int j = 0; j < top_k; ++j) {
                        h_exl3_ord_[t * top_k + j] = (j < (int)tok_pairs.size()) ? tok_pairs[(size_t)j].second : -1;
                    }
                }
                l0_.h2d(d_exl3_tok_, h_exl3_tok_, (size_t)P * sizeof(int32_t));
                l0_.h2d(d_exl3_pw_, h_exl3_pw_, (size_t)P * sizeof(float));
                l0_.h2d(d_exl3_ord_, h_exl3_ord_, (size_t)(M * top_k) * sizeof(int32_t));
            };

            void* yp = exl3_pre_bufs_.q8;
            auto launch_dec_wave = [&](int w0, int w1, const std::vector<int>& slots) {
                const int ng = w1 - w0;
                const int pa = first[(size_t)w0];
                const int np = first[(size_t)w1] - pa;
                if (ng <= 0 || np <= 0) return;
                for (int i = 0; i < ng; ++i) {
                    const int a = first[(size_t)(w0 + i)];
                    const int b = first[(size_t)(w0 + i + 1)];
                    int32_t* g = h_exl3_grp_ + 3 * (w0 + i);
                    g[0] = slots[(size_t)i];
                    g[1] = a;
                    g[2] = b - a;
                    for (int p = a; p < b; ++p) h_exl3_slot_[p] = slots[(size_t)i];
                }
                void* d_slot_w = static_cast<uint8_t*>(d_exl3_slot_) + (size_t)pa * 4;
                void* d_grp_w = static_cast<uint8_t*>(d_exl3_grp_) + (size_t)(3 * w0) * 4;
                l0_.h2d(d_slot_w, h_exl3_slot_ + pa, (size_t)np * 4);
                l0_.h2d(d_grp_w, h_exl3_grp_ + 3 * w0, (size_t)(ng * 3) * 4);

                void* a_g_w = static_cast<uint8_t*>(exl3_pre_bufs_.a_g) + (size_t)pa * (size_t)Ldim * 2;
                void* a_u_w = static_cast<uint8_t*>(exl3_pre_bufs_.a_u) + (size_t)pa * (size_t)Ldim * 2;
                void* a_d_w = static_cast<uint8_t*>(exl3_pre_bufs_.a_d) + (size_t)pa * (size_t)Idim * 2;

                if (use_ha256) {
                    void* ag_asum_w = static_cast<float*>(d_exl3_asum_g_) + pa;
                    void* au_asum_w = static_cast<float*>(d_exl3_asum_u_) + pa;
                    void* ad_asum_w = static_cast<float*>(d_exl3_asum_d_) + pa;
                    l0_.launch(exl3_k_.moe_rot_asum_gu_slab, (uint32_t)np, 1u, 1u, 128u, 1u, 1u,
                               d_moe_latent_in_, static_cast<uint8_t*>(d_exl3_tok_) + (size_t)pa * 4,
                               d_slot_w, active_slab, a_g_w, a_u_w, ag_asum_w, au_asum_w,
                               sb, off[1], off[4], np, Ldim);
                    if (b2[0] == b2[1]) {
                        l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)ng, 2u, 256u, 1u, 1u,
                                   exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_u, d_exl3_asum_g_, d_exl3_asum_u_, active_slab, d_grp_w,
                                   exl3_pre_bufs_.gp, exl3_pre_bufs_.up, sb, off[0], off[2], off[3], off[5], Idim, Ldim, 1);
                    } else {
                        l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)ng, 1u, 256u, 1u, 1u,
                                   exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_g, d_exl3_asum_g_, d_exl3_asum_g_, active_slab, d_grp_w,
                                   exl3_pre_bufs_.gp, exl3_pre_bufs_.gp, sb, off[0], off[2], off[0], off[2], Idim, Ldim, 1);
                        l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[1]), (uint32_t)((Idim + 127) / 128), (uint32_t)ng, 1u, 256u, 1u, 1u,
                                   exl3_pre_bufs_.a_u, exl3_pre_bufs_.a_u, d_exl3_asum_u_, d_exl3_asum_u_, active_slab, d_grp_w,
                                   exl3_pre_bufs_.up, exl3_pre_bufs_.up, sb, off[3], off[5], off[3], off[5], Idim, Ldim, 1);
                    }
                    l0_.launch(exl3_k_.moe_swiglu_rot_asum_slab, (uint32_t)np, 1u, 1u, 128u, 1u, 1u,
                               static_cast<uint8_t*>(exl3_pre_bufs_.gp) + (size_t)pa * (size_t)Idim * 2,
                               static_cast<uint8_t*>(exl3_pre_bufs_.up) + (size_t)pa * (size_t)Idim * 2,
                               static_cast<uint8_t*>(d_exl3_pw_) + (size_t)pa * 4,
                               d_slot_w, active_slab, a_d_w, ad_asum_w, sb, off[7], np, Idim, cfg_.swiglu_limit, 1);
                    l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[2]), (uint32_t)((Ldim + 127) / 128), (uint32_t)ng, 1u, 256u, 1u, 1u,
                               exl3_pre_bufs_.a_d, exl3_pre_bufs_.a_d, d_exl3_asum_d_, d_exl3_asum_d_, active_slab, d_grp_w,
                               yp, yp, sb, off[6], off[8], off[6], off[8], Ldim, Idim, 1);
                } else {
                    l0_.launch(kp.rot, (uint32_t)(Ldim / 128), (uint32_t)np, 2u, 16u, 1u, 1u,
                               d_moe_latent_in_, static_cast<uint8_t*>(d_exl3_tok_) + (size_t)pa * 4,
                               d_slot_w, active_slab, a_g_w, a_u_w, sb, off[1], off[4], np, Ldim);
                    if (b2[0] == b2[1]) {
                        l0_.launch(kp.dec_kernel(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)ng, 2u, 512u, 1u, 1u,
                                   exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_u, active_slab, d_grp_w,
                                   exl3_pre_bufs_.gp, exl3_pre_bufs_.up, sb, off[0], off[2], off[3], off[5], Idim, Ldim, 1);
                    } else {
                        l0_.launch(kp.dec_kernel(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                                   exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_g, active_slab, d_grp_w,
                                   exl3_pre_bufs_.gp, exl3_pre_bufs_.gp, sb, off[0], off[2], off[0], off[2], Idim, Ldim, 1);
                        l0_.launch(kp.dec_kernel(b2[1]), (uint32_t)((Idim + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                                   exl3_pre_bufs_.a_u, exl3_pre_bufs_.a_u, active_slab, d_grp_w,
                                   exl3_pre_bufs_.up, exl3_pre_bufs_.up, sb, off[3], off[5], off[3], off[5], Idim, Ldim, 1);
                    }
                    l0_.launch(exl3_k_.dsv41_swiglu_rot_slab, (uint32_t)(Idim / 128), (uint32_t)np, 1u, 16u, 1u, 1u,
                               static_cast<uint8_t*>(exl3_pre_bufs_.gp) + (size_t)pa * (size_t)Idim * 2,
                               static_cast<uint8_t*>(exl3_pre_bufs_.up) + (size_t)pa * (size_t)Idim * 2,
                               static_cast<uint8_t*>(d_exl3_pw_) + (size_t)pa * 4,
                               d_slot_w, active_slab, a_d_w, sb, off[7], np, Idim, cfg_.swiglu_limit, 1);
                    l0_.launch(kp.dec_kernel(b2[2]), (uint32_t)((Ldim + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                               exl3_pre_bufs_.a_d, exl3_pre_bufs_.a_d, active_slab, d_grp_w,
                               yp, yp, sb, off[6], off[8], off[6], off[8], Ldim, Idim, 1);
                }
            };

            const uint64_t epoch = ++step_epoch_;
            auto& hit_vslots = exl3_hit_vslots_;
            hit_vslots.resize((size_t)n_hit);
            for (int i = 0; i < n_hit; ++i) {
                if (is_hi) {
                    hit_vslots[(size_t)i] = hi_base + hit_lsl[(size_t)i];
                } else {
                    const int key = lo_idx * exl3_local_E_ + hit_lsl[(size_t)i];
                    const int vs = vram_lru_->lookup(key);
                    vram_lru_->note_hit(key);
                    vram_lru_->touch(vs);
                    vram_lru_->pin(vs, epoch);
                    hit_vslots[(size_t)i] = vs;
                }
            }

            if (n_miss == 0) {
                launch_dense_and_shared(k_cpu == 0);
                if (k_cpu == 0 && M * top_k <= 256 && k_exl3_plan_slab_small_ && (is_hi || d_exl3_vslot_map_ != nullptr)) {
                    // Zero-H2D GPU-side planning using live d_exl3_vslot_map_ (exact gy = P / n_hit, ndiff=0!)
                    void* vmap_ptr = is_hi
                        ? d_exl3_slot_map_
                        : (void*)(static_cast<int32_t*>(d_exl3_vslot_map_) + (size_t)lo_idx * (size_t)E);
                    const int base_sl = is_hi ? hi_base : 0;
                    l0_.launch(k_exl3_plan_slab_small_, 1u, 1u, 1u, 128u, 1u, 1u,
                               d_moe_topk_ids_, d_moe_topk_w_, vmap_ptr,
                               d_exl3_tok_, d_exl3_pw_, d_exl3_ord_, d_exl3_slot_, d_exl3_grp_,
                               base_sl, M, top_k, E);
                    if (use_ha256) {
                        l0_.launch(exl3_k_.moe_rot_asum_gu_slab, (uint32_t)P, 1u, 1u, 128u, 1u, 1u,
                                   d_moe_latent_in_, d_exl3_tok_, d_exl3_slot_, active_slab,
                                   exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_u, d_exl3_asum_g_, d_exl3_asum_u_,
                                   sb, off[1], off[4], P, Ldim);
                        if (b2[0] == b2[1]) {
                            l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)n_hit, 2u, 256u, 1u, 1u,
                                       exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_u, d_exl3_asum_g_, d_exl3_asum_u_, active_slab, d_exl3_grp_,
                                       exl3_pre_bufs_.gp, exl3_pre_bufs_.up, sb, off[0], off[2], off[3], off[5], Idim, Ldim, 1);
                        } else {
                            l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)n_hit, 1u, 256u, 1u, 1u,
                                       exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_g, d_exl3_asum_g_, d_exl3_asum_g_, active_slab, d_exl3_grp_,
                                       exl3_pre_bufs_.gp, exl3_pre_bufs_.gp, sb, off[0], off[2], off[0], off[2], Idim, Ldim, 1);
                            l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[1]), (uint32_t)((Idim + 127) / 128), (uint32_t)n_hit, 1u, 256u, 1u, 1u,
                                       exl3_pre_bufs_.a_u, exl3_pre_bufs_.a_u, d_exl3_asum_u_, d_exl3_asum_u_, active_slab, d_exl3_grp_,
                                       exl3_pre_bufs_.up, exl3_pre_bufs_.up, sb, off[3], off[5], off[3], off[5], Idim, Ldim, 1);
                        }
                        l0_.launch(exl3_k_.moe_swiglu_rot_asum_slab, (uint32_t)P, 1u, 1u, 128u, 1u, 1u,
                                   exl3_pre_bufs_.gp, exl3_pre_bufs_.up, d_exl3_pw_, d_exl3_slot_, active_slab,
                                   exl3_pre_bufs_.a_d, d_exl3_asum_d_, sb, off[7], P, Idim, cfg_.swiglu_limit, 1);
                        l0_.launch(exl3_k_.moe_dec_slab_ha256(b2[2]), (uint32_t)((Ldim + 127) / 128), (uint32_t)n_hit, 1u, 256u, 1u, 1u,
                                   exl3_pre_bufs_.a_d, exl3_pre_bufs_.a_d, d_exl3_asum_d_, d_exl3_asum_d_, active_slab, d_exl3_grp_,
                                   yp, yp, sb, off[6], off[8], off[6], off[8], Ldim, Idim, 1);
                    } else {
                        l0_.launch(kp.rot, (uint32_t)(Ldim / 128), (uint32_t)P, 2u, 16u, 1u, 1u,
                                   d_moe_latent_in_, d_exl3_tok_, d_exl3_slot_, active_slab,
                                   exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_u, sb, off[1], off[4], P, Ldim);
                        if (b2[0] == b2[1]) {
                            l0_.launch(kp.dec_kernel(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)n_hit, 2u, 512u, 1u, 1u,
                                       exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_u, active_slab, d_exl3_grp_,
                                       exl3_pre_bufs_.gp, exl3_pre_bufs_.up, sb, off[0], off[2], off[3], off[5], Idim, Ldim, 1);
                        } else {
                            l0_.launch(kp.dec_kernel(b2[0]), (uint32_t)((Idim + 127) / 128), (uint32_t)n_hit, 1u, 512u, 1u, 1u,
                                       exl3_pre_bufs_.a_g, exl3_pre_bufs_.a_g, active_slab, d_exl3_grp_,
                                       exl3_pre_bufs_.gp, exl3_pre_bufs_.gp, sb, off[0], off[2], off[0], off[2], Idim, Ldim, 1);
                            l0_.launch(kp.dec_kernel(b2[1]), (uint32_t)((Idim + 127) / 128), (uint32_t)n_hit, 1u, 512u, 1u, 1u,
                                       exl3_pre_bufs_.a_u, exl3_pre_bufs_.a_u, active_slab, d_exl3_grp_,
                                       exl3_pre_bufs_.up, exl3_pre_bufs_.up, sb, off[3], off[5], off[3], off[5], Idim, Ldim, 1);
                        }
                        l0_.launch(exl3_k_.dsv41_swiglu_rot_slab, (uint32_t)(Idim / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                                   exl3_pre_bufs_.gp, exl3_pre_bufs_.up, d_exl3_pw_, d_exl3_slot_, active_slab,
                                   exl3_pre_bufs_.a_d, sb, off[7], P, Idim, cfg_.swiglu_limit, 1);
                        l0_.launch(kp.dec_kernel(b2[2]), (uint32_t)((Ldim + 127) / 128), (uint32_t)n_hit, 1u, 512u, 1u, 1u,
                                   exl3_pre_bufs_.a_d, exl3_pre_bufs_.a_d, active_slab, d_exl3_grp_,
                                   yp, yp, sb, off[6], off[8], off[6], off[8], Ldim, Idim, 1);
                    }
                } else {
                    build_and_upload_meta();
                    launch_dec_wave(0, n_hit, hit_vslots);
                }
                moe_vram_hits_ += (uint64_t)n_hit;
            } else {
                // Opt-in pure ring stream (XE_HY41_EXL3_FAST_MISS=1): skips VRAM LRU promotion.
                // Default stays on LRU-promoting wave path (Slot #16B AB/BA: 87.0% vs 76.4% VRAM hit rate,
                // 23.69 vs 19.72 tok/s plain 1x B70 and 22.75 vs 11.94 tok/s DFly 1x B70).
                static const bool enable_fast_miss = env_flag_on("XE_HY41_EXL3_FAST_MISS");
                constexpr int kDemoteCap = 16;
                uint8_t* slab_u8 = static_cast<uint8_t*>(d_expert_slab_);
                const int n_miss_waves = (n_miss + kDemoteCap - 1) / kDemoteCap;
                bool pure_ring_stream = false;
                if (enable_fast_miss && exl3_ring_base_ > 0 && l0_.has_copy_engine() && n_miss_waves <= 40) {
                    if (M > 1) {
                        pure_ring_stream = true;
                    } else {
                        pure_ring_stream = true;
                        for (int i = 0; i < n_miss; ++i) {
                            const int key = lo_idx * exl3_local_E_ + miss_lsl[(size_t)i];
                            if (vram_lru_->hit_freq(key) >= 3u) {
                                pure_ring_stream = false;
                                break;
                            }
                        }
                    }
                }

                if (pure_ring_stream) {
                    // Zero-demote, zero-CCS-barrier, zero-host-wait GPU-chained 2-bank ring streaming.
                    // Wave 0 (Bank 0) & Wave 1 (Bank 1) start on BCS IMMEDIATELY while CCS runs shared MLP + hits;
                    // Waves >= 2 wait strictly on GPU for CCS completion of (mw - 2) via copy_event(16 + mw*2).
                    const uint64_t host_epoch = (k_cpu > 0) ? cpu_host_epoch : (++step_epoch_);
                    const bool use_bcs1 = l0_.has_dual_copy_engine();
                    auto& miss_vslots = exl3_miss_vslots_;

                    auto submit_miss_ring_wave = [&](int mw) {
                        const int mw0 = mw * kDemoteCap;
                        const int mw1 = std::min(n_miss, mw0 + kDemoteCap);
                        const int mwn = mw1 - mw0;
                        const int bank = mw & 1;
                        ze_event_handle_t ev_done = l0_.copy_event((uint32_t)(16 + mw * 2));
                        ze_event_handle_t ev_h2d  = l0_.copy_event((uint32_t)(16 + mw * 2 + 1));
                        l0_.event_host_reset(ev_done);
                        l0_.event_host_reset(ev_h2d);
                        if (mw >= 2) {
                            ze_event_handle_t ev_prev_done = l0_.copy_event((uint32_t)(16 + (mw - 2) * 2));
                            if (use_bcs1) l0_.bcs2_wait(ev_prev_done);
                            else l0_.bcs_wait(ev_prev_done);
                        }
                        for (int i = 0; i < mwn; ++i) {
                            const int cur_lsl = miss_lsl[(size_t)(mw0 + i)];
                            const int key = lo_idx * exl3_local_E_ + cur_lsl;
                            const int src_hs = host_lru_->lookup(key);
                            if (src_hs < 0) throw std::runtime_error("Hy41 EXL3 exclusive invariant violated: key missing from host_lru");
                            vram_lru_->note_hit(key);
                            host_lru_->pin(src_hs, host_epoch);
                            const int rslot = exl3_ring_base_ + bank * kDemoteCap + i;
                            ze_event_handle_t sig = (i + 1 == mwn) ? ev_h2d : nullptr;
                            if (use_bcs1) l0_.h2d_bcs2(slab_u8 + (size_t)rslot * sb, host_slot_ptr(src_hs), sb, sig);
                            else l0_.h2d_bcs(slab_u8 + (size_t)rslot * sb, host_slot_ptr(src_hs), sb, sig);
                        }
                    };

                    submit_miss_ring_wave(0);
                    if (n_miss_waves >= 2) submit_miss_ring_wave(1);

                    launch_dense_and_shared(k_cpu == 0);
                    build_and_upload_meta();
                    if (n_hit > 0) launch_dec_wave(0, n_hit, hit_vslots);

                    for (int mw = 0; mw < n_miss_waves; ++mw) {
                        const int mw0 = mw * kDemoteCap;
                        const int mw1 = std::min(n_miss, mw0 + kDemoteCap);
                        const int mwn = mw1 - mw0;
                        const int bank = mw & 1;
                        if (mw >= 2) submit_miss_ring_wave(mw);
                        l0_.ccs_wait(l0_.copy_event((uint32_t)(16 + mw * 2 + 1)));
                        miss_vslots.resize((size_t)mwn);
                        for (int i = 0; i < mwn; ++i) {
                            miss_vslots[(size_t)i] = exl3_ring_base_ + bank * kDemoteCap + i;
                        }
                        launch_dec_wave(n_hit + mw0, n_hit + mw1, miss_vslots);
                        if (mw + 2 < n_miss_waves) {
                            l0_.ccs_barrier_signal(l0_.copy_event((uint32_t)(16 + mw * 2)));
                        }
                    }
                } else {
                for (int mw0 = 0; mw0 < n_miss; mw0 += kDemoteCap) {
                    const int mw1 = std::min(n_miss, mw0 + kDemoteCap);
                    const int mwn = mw1 - mw0;
                    const int ring_bank = (mw0 / kDemoteCap) & 1;

                    if (mw0 >= 2 * kDemoteCap) {
                        l0_.sync();
                        retire_all_bcs();
                    } else if (mw0 > 0) {
                        if (exl3_bcs1_live_ && l0_.has_copy_engine()) {
                            l0_.event_host_sync(l0_.copy_event(2));
                            for (int k : exl3_pending_evict_host_keys_) host_lru_->evict_key(k);
                            exl3_pending_evict_host_keys_.clear();
                        }
                        if (exl3_demote_live_ && l0_.has_copy_engine()) {
                            ze_event_handle_t ev = l0_.copy_event(1);
                            l0_.event_host_sync(ev);
                            l0_.event_host_reset(ev);
                            exl3_demote_live_ = false;
                        }
                    }

                    // Keep cpu_host_epoch pinned while CPU-cold pool is reading host slots!
                    const uint64_t host_epoch = (k_cpu > 0 && mw0 == 0) ? cpu_host_epoch : (++step_epoch_);
                    int ring_used = 0;
                    int demote_used = 0;

                    struct Xfer { void* dst; const void* src; size_t bytes; };
                    std::array<Xfer, kDemoteCap> d2h_xfers{}, h2d_xfers{};
                    int n_d2h = 0, n_h2d = 0;
                    std::array<size_t, 2 * kDemoteCap> vmap_patches{};
                    int n_vmap = 0;
                    auto& miss_vslots = exl3_miss_vslots_;
                    miss_vslots.resize((size_t)mwn);

                    for (int i = 0; i < mwn; ++i) {
                        const int cur_lsl = miss_lsl[(size_t)(mw0 + i)];
                        const int key = lo_idx * exl3_local_E_ + cur_lsl;
                        const int src_hs = host_lru_->lookup(key);
                        if (src_hs < 0) throw std::runtime_error("Hy41 EXL3 exclusive invariant violated: key missing from host_lru");

                        const uint32_t f = std::min<uint32_t>(65000u, (uint32_t)vram_lru_->hit_freq(key) + 1u);
                        int evicted_k = -1;
                        const bool allow_promote = !enable_fast_miss || (M == 1 && f >= 4u);
                        const int vs = (!allow_promote && exl3_ring_base_ > 0)
                            ? -1
                            : ((exl3_ring_base_ > 0)
                                ? vram_lru_->take_victim_lfu(epoch, 8, &evicted_k, nullptr, (uint16_t)(f - 1u))
                                : vram_lru_->take_victim_lfu(epoch, 8, &evicted_k));
                        if (vs < 0) {
                            vram_lru_->note_hit(key);
                            const int rslot = exl3_ring_base_ + ring_bank * kDemoteCap + ring_used++;
                            h2d_xfers[(size_t)n_h2d++] = {slab_u8 + (size_t)rslot * sb, host_slot_ptr(src_hs), sb};
                            host_lru_->pin(src_hs, host_epoch);
                            miss_vslots[(size_t)i] = rslot;
                            continue;
                        }
                        if (evicted_k >= 0) {
                            const int dst_hs = host_lru_->take_free_unpinned(host_epoch);
                            if (dst_hs < 0) throw std::runtime_error("Hy41 EXL3 host_lru has no free unpinned slot");
                            void* stage_ptr = slab_u8 + (size_t)(exl3_demote_base_ + demote_used++) * sb;
                            l0_.d2d(stage_ptr, slab_u8 + (size_t)vs * sb, sb);
                            d2h_xfers[(size_t)n_d2h++] = {host_slot_ptr(dst_hs), stage_ptr, sb};
                            host_lru_->assign(dst_hs, evicted_k);
                            host_lru_->pin(dst_hs, host_epoch);
                            if (h_exl3_vslot_map_) {
                                const int ev_lo = evicted_k / exl3_local_E_;
                                const int ev_e = exl3_local2eid_[(size_t)(evicted_k % exl3_local_E_)];
                                const size_t idx_ev = (size_t)ev_lo * (size_t)E + (size_t)ev_e;
                                h_exl3_vslot_map_[idx_ev] = -1;
                                vmap_patches[(size_t)n_vmap++] = idx_ev;
                            }
                        }
                        h2d_xfers[(size_t)n_h2d++] = {slab_u8 + (size_t)vs * sb, host_slot_ptr(src_hs), sb};
                        vram_lru_->assign(vs, key);
                        vram_lru_->note_hit(key);
                        vram_lru_->pin(vs, epoch);
                        host_lru_->pin(src_hs, host_epoch);
                        exl3_pending_evict_host_keys_.push_back(key);
                        miss_vslots[(size_t)i] = vs;
                        if (h_exl3_vslot_map_) {
                            const int cur_e = exl3_local2eid_[(size_t)cur_lsl];
                            const size_t idx_cur = (size_t)lo_idx * (size_t)E + (size_t)cur_e;
                            h_exl3_vslot_map_[idx_cur] = vs;
                            vmap_patches[(size_t)n_vmap++] = idx_cur;
                        }
                    }

                    auto apply_vmap_patches = [&]() {
                        if (!d_exl3_vslot_map_ || !h_exl3_vslot_map_ || n_vmap == 0) return;
                        auto* d_vm = static_cast<int32_t*>(d_exl3_vslot_map_);
                        for (int vi = 0; vi < n_vmap; ++vi) {
                            const size_t idx = vmap_patches[(size_t)vi];
                            l0_.h2d(d_vm + idx, h_exl3_vslot_map_ + idx, sizeof(int32_t));
                        }
                    };

                    if (l0_.has_copy_engine()) {
                        ze_event_handle_t ev_ccs = l0_.copy_event(0);
                        ze_event_handle_t ev_bcs0 = l0_.copy_event(1);
                        ze_event_handle_t ev_h2d = l0_.copy_event((size_t)(2 + ring_bank));
                        const bool need_ccs_before_bcs = (n_d2h > 0);
                        if (need_ccs_before_bcs) {
                            l0_.event_host_reset(ev_ccs);
                            l0_.ccs_barrier_signal(ev_ccs);
                        }
                        l0_.event_host_reset(ev_h2d);

                        if (l0_.has_dual_copy_engine()) {
                            if (n_d2h > 0) {
                                l0_.event_host_reset(ev_bcs0);
                                l0_.bcs_wait(ev_ccs);
                                for (int i = 0; i < n_d2h; ++i) {
                                    ze_event_handle_t sig = (i + 1 == n_d2h) ? ev_bcs0 : nullptr;
                                    l0_.d2h_bcs(d2h_xfers[(size_t)i].dst, d2h_xfers[(size_t)i].src, d2h_xfers[(size_t)i].bytes, sig);
                                }
                                exl3_demote_live_ = true;
                            }
                            if (need_ccs_before_bcs) l0_.bcs2_wait(ev_ccs);
                            for (int i = 0; i < n_h2d; ++i) {
                                ze_event_handle_t sig = (i + 1 == n_h2d) ? ev_h2d : nullptr;
                                l0_.h2d_bcs2(h2d_xfers[(size_t)i].dst, h2d_xfers[(size_t)i].src, h2d_xfers[(size_t)i].bytes, sig);
                            }
                            if (ring_bank == 0) exl3_bcs1_live_ = true;
                            else exl3_bcs_bank1_live_ = true;

                            apply_vmap_patches();
                            if (mw0 == 0) {
                                launch_dense_and_shared(k_cpu == 0);
                                build_and_upload_meta();
                                if (n_hit > 0) launch_dec_wave(0, n_hit, hit_vslots);
                            }
                            l0_.ccs_wait(ev_h2d);
                            launch_dec_wave(n_hit + mw0, n_hit + mw1, miss_vslots);
                        } else {
                            if (need_ccs_before_bcs) l0_.bcs_wait(ev_ccs);
                            for (int i = 0; i < n_h2d; ++i) {
                                ze_event_handle_t sig = (i + 1 == n_h2d) ? ev_h2d : nullptr;
                                l0_.h2d_bcs(h2d_xfers[(size_t)i].dst, h2d_xfers[(size_t)i].src, h2d_xfers[(size_t)i].bytes, sig);
                            }
                            if (ring_bank == 0) exl3_bcs1_live_ = true;
                            else exl3_bcs_bank1_live_ = true;

                            apply_vmap_patches();
                            if (mw0 == 0) {
                                launch_dense_and_shared(k_cpu == 0);
                                build_and_upload_meta();
                                if (n_hit > 0) launch_dec_wave(0, n_hit, hit_vslots);
                            }
                            l0_.ccs_wait(ev_h2d);
                            launch_dec_wave(n_hit + mw0, n_hit + mw1, miss_vslots);
                            if (n_d2h > 0) {
                                l0_.event_host_reset(ev_bcs0);
                                for (int i = 0; i < n_d2h; ++i) {
                                    ze_event_handle_t sig = (i + 1 == n_d2h) ? ev_bcs0 : nullptr;
                                    l0_.d2h_bcs(d2h_xfers[(size_t)i].dst, d2h_xfers[(size_t)i].src, d2h_xfers[(size_t)i].bytes, sig);
                                }
                                exl3_demote_live_ = true;
                            }
                        }
                    } else {
                        apply_vmap_patches();
                        if (mw0 == 0) {
                            launch_dense_and_shared(k_cpu == 0);
                            build_and_upload_meta();
                            if (n_hit > 0) launch_dec_wave(0, n_hit, hit_vslots);
                        }
                        for (int i = 0; i < n_d2h; ++i) l0_.d2h(d2h_xfers[(size_t)i].dst, d2h_xfers[(size_t)i].src, d2h_xfers[(size_t)i].bytes);
                        for (int i = 0; i < n_h2d; ++i) l0_.h2d(h2d_xfers[(size_t)i].dst, h2d_xfers[(size_t)i].src, h2d_xfers[(size_t)i].bytes);
                        l0_.sync();
                        for (int k : exl3_pending_evict_host_keys_) host_lru_->evict_key(k);
                        exl3_pending_evict_host_keys_.clear();
                        launch_dec_wave(n_hit + mw0, n_hit + mw1, miss_vslots);
                    }
                }
                }
                moe_vram_hits_ += (uint64_t)n_hit;
                moe_ram_hits_ += (uint64_t)n_miss;
            }

            if (k_cpu > 0) {
                Exl3CpuColdStats cpu_st{};
                exl3_cpu_cold_pool_->wait(&cpu_st);
                const double per_exp = cpu_st.last_cpu_ms / std::max(1, k_cpu);
                if (per_exp > 0.01 && per_exp < 5.0) exl3_cpu_ema_ms_ = 0.8 * exl3_cpu_ema_ms_ + 0.2 * per_exp;
                l0_.h2d(d_moe_latent_acc_, h_latent_acc_, (size_t)lat_tot * sizeof(float));
                moe_ram_hits_ += (uint64_t)k_cpu;
            } else if (!acc_zeroed) {
                acc_zeroed = true;
                l0_.launch(k_zero_f32_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                           d_moe_latent_acc_, lat_tot);
            }

            // Single deterministic ascending-expert-id FP32 accumulation across all GPU waves onto FP32 CPU partials!
            l0_.launch(kp.accum, (uint32_t)((Ldim + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                       yp, d_exl3_ord_, d_exl3_all_toks_, d_moe_latent_acc_, Ldim, top_k, 0, P);
        } else {
            // M > 16: 367-TOPS INT8 XMX + L2-Strip Prefill via dsv41_moe_prefill_block()!
            // Zero-host-wait wave pipeline:
            //   1. Pre-populate slot_of for hit wave + all miss waves (ping-pong ring banks 0 & 1).
            //   2. Immediately prime BOTH miss wave 0 (Bank 0) & miss wave 1 (Bank 1) on BCS while CPU plans & GPU runs shared/hit wave.
            //   3. Build ONE merged block-table buffer for the entire layer (1 H2D/layer instead of 28 H2Ds + 28 host syncs!).
            //   4. Chain every miss wave mw >= 2 strictly on GPU via bcs2_wait(ev_done[mw-2]) -> h2d_bcs2(ev_h2d[mw]) -> ccs_wait(ev_h2d[mw]) -> ccs_barrier_signal(ev_done[mw]).
            //      Result: ZERO event_host_sync calls inside the entire wave loop!
            std::vector<int> slot_of((size_t)n_exp, -1);
            const int n_miss_waves = (n_miss + 15) / 16;
            const bool gpu_chain_waves = (l0_.has_copy_engine() && n_miss_waves <= 40);
            const bool use_bcs1 = bcs_ring_[0].using_bcs1();
            uint8_t* slab_u8 = static_cast<uint8_t*>(d_expert_slab_);

            for (int i = 0; i < n_hit; ++i) {
                if (is_hi) {
                    slot_of[(size_t)i] = hi_base + experts[(size_t)i];
                } else {
                    const int key = lo_idx * exl3_local_E_ + experts[(size_t)i];
                    slot_of[(size_t)i] = vram_lru_->lookup(key);
                }
            }
            for (int mw = 0; mw < n_miss_waves; ++mw) {
                const int mw0 = n_hit + mw * 16;
                const int mw1 = std::min(n_exp, mw0 + 16);
                const int bank = mw & 1;
                for (int i = 0; i < mw1 - mw0; ++i) {
                    slot_of[(size_t)(mw0 + i)] = exl3_ring_base_ + bank * 16 + i;
                }
            }

            auto submit_miss_wave_gpu = [&](int mw) {
                const int mw0 = n_hit + mw * 16;
                const int mw1 = std::min(n_exp, mw0 + 16);
                const int mwn = mw1 - mw0;
                if (mwn <= 0) return;
                const int bank = mw & 1;
                ze_event_handle_t ev_done = l0_.copy_event((uint32_t)(16 + mw * 2));
                ze_event_handle_t ev_h2d  = l0_.copy_event((uint32_t)(16 + mw * 2 + 1));
                l0_.event_host_reset(ev_done);
                l0_.event_host_reset(ev_h2d);
                if (mw >= 2) {
                    ze_event_handle_t ev_prev_done = l0_.copy_event((uint32_t)(16 + (mw - 2) * 2));
                    if (use_bcs1) l0_.bcs2_wait(ev_prev_done);
                    else l0_.bcs_wait(ev_prev_done);
                }
                for (int i = 0; i < mwn; ++i) {
                    const int rslot = exl3_ring_base_ + bank * 16 + i;
                    const int key = lo_idx * exl3_local_E_ + experts[(size_t)(mw0 + i)];
                    const int hs = host_lru_->lookup(key);
                    if (hs < 0) throw std::runtime_error("Hy41 EXL3 prefill miss key missing from host_lru");
                    ze_event_handle_t sig = (i + 1 == mwn) ? ev_h2d : nullptr;
                    if (use_bcs1) l0_.h2d_bcs2(slab_u8 + (size_t)rslot * sb, host_slot_ptr(hs), sb, sig);
                    else l0_.h2d_bcs(slab_u8 + (size_t)rslot * sb, host_slot_ptr(hs), sb, sig);
                }
            };

            if (gpu_chain_waves) {
                if (n_miss_waves >= 1) submit_miss_wave_gpu(0);
                if (n_miss_waves >= 2) submit_miss_wave_gpu(1);
            }
            launch_dense_and_shared();

            std::vector<int32_t> old_tok((size_t)P);
            std::vector<float> old_pw((size_t)P);
            std::vector<int32_t> old_ord((size_t)(M * top_k), -1);
            std::vector<int> cur = first;
            std::vector<std::pair<int, int>> tok_pairs;
            tok_pairs.reserve((size_t)top_k);
            for (int t = 0; t < M; ++t) {
                tok_pairs.clear();
                for (int j = 0; j < top_k; ++j) {
                    const int mk = t * top_k + j;
                    const int e = topk_ids_ptr[mk];
                    if (e < 0 || e >= E) continue;
                    const int lsl = exl3_e2local_[(size_t)e];
                    if (lsl < 0) continue;
                    const int ei = lsl_to_idx[(size_t)lsl];
                    const int p = cur[(size_t)ei]++;
                    old_tok[(size_t)p] = t;
                    old_pw[(size_t)p] = topk_w_ptr[mk];
                    tok_pairs.emplace_back(e, p);
                }
                std::sort(tok_pairs.begin(), tok_pairs.end());
                for (int j = 0; j < (int)tok_pairs.size(); ++j) {
                    old_ord[(size_t)(t * top_k + j)] = tok_pairs[(size_t)j].second;
                }
            }

            const int b2_arr[3] = {b2[0], b2[1], b2[2]};
            Dsv41Exl3PathCfg pcfg;
            pcfg.strip_on = (kp.gemm != nullptr && kp.strip[0] != nullptr);
            pcfg.prefill_i8 = true;
            const Dsv41MoeLimits lim{4096, 512, 4};
            bool planned = dsv41_moe_plan(first, /*wave_max=*/16, Ldim, Idim, b2_arr, pcfg, lim, exl3_pre_plan_, n_hit);
            if (!planned && pcfg.strip_on) {
                pcfg.strip_on = false;
                planned = dsv41_moe_plan(first, /*wave_max=*/16, Ldim, Idim, b2_arr, pcfg, lim, exl3_pre_plan_, n_hit);
            }
            if (!planned) throw std::runtime_error("Hy41 EXL3 dsv41_moe_plan failed");

            for (int p = 0; p < P; ++p) {
                const int np_idx = exl3_pre_plan_.perm[(size_t)p];
                h_exl3_tok_[np_idx] = old_tok[(size_t)p];
                h_exl3_pw_[np_idx] = old_pw[(size_t)p];
            }
            for (int i = 0; i < M * top_k; ++i) {
                const int op = old_ord[(size_t)i];
                h_exl3_ord_[i] = (op >= 0) ? exl3_pre_plan_.perm[(size_t)op] : -1;
            }
            l0_.h2d(d_exl3_tok_, h_exl3_tok_, (size_t)P * sizeof(int32_t));
            l0_.h2d(d_exl3_pw_, h_exl3_pw_, (size_t)P * sizeof(float));
            l0_.h2d(d_exl3_ord_, h_exl3_ord_, (size_t)(M * top_k) * sizeof(int32_t));

            // Build ONE merged block-table buffer for ALL blocks of this layer and upload ONCE!
            std::vector<int> mark((size_t)M, -1);
            std::vector<int32_t> tab;
            std::vector<Dsv41MoeBlockTables> tbs;
            tbs.reserve(exl3_pre_plan_.blocks.size());
            tab.reserve(exl3_pre_plan_.blocks.size() * 256ULL);
            for (size_t j = 0; j < exl3_pre_plan_.blocks.size(); ++j) {
                tbs.push_back(dsv41_moe_block_tables(exl3_pre_plan_, (int)j, slot_of, h_exl3_tok_, mark, tab));
            }
            if (!tab.empty()) {
                if (h_exl3_ptab_cap_[0] < tab.size()) {
                    const size_t cap_ints = std::max<size_t>(tab.size() + tab.size() / 2, (size_t)1 << 16);
                    if (h_exl3_ptab_[0]) l0_.free_host(h_exl3_ptab_[0]);
                    if (d_exl3_ptab_[0]) l0_.free_device(d_exl3_ptab_[0]);
                    h_exl3_ptab_[0] = static_cast<int32_t*>(l0_.alloc_host(cap_ints * sizeof(int32_t), 64));
                    d_exl3_ptab_[0] = l0_.alloc_device(cap_ints * sizeof(int32_t), 64);
                    h_exl3_ptab_cap_[0] = cap_ints;
                }
                std::memcpy(h_exl3_ptab_[0], tab.data(), tab.size() * sizeof(int32_t));
                l0_.h2d(d_exl3_ptab_[0], h_exl3_ptab_[0], tab.size() * sizeof(int32_t));
            }

            Dsv41ExpertSlab es;
            es.slab = active_slab;
            es.slot_bytes = sb;
            es.off = off;
            es.bits2 = b2;

            Dsv41MoeBlockIo io;
            io.x = d_moe_latent_in_;
            io.d_tok = d_exl3_tok_;
            io.d_pw = d_exl3_pw_;
            io.d_ord = d_exl3_ord_;
            io.d_tab = d_exl3_ptab_[0];
            io.acc = d_moe_latent_acc_;
            io.H = Ldim;
            io.I = Idim;
            io.top_k = top_k;
            io.swiglu_limit = cfg_.swiglu_limit;

            size_t bi = 0;
            int wave_idx = 0;
            int miss_wave_idx = 0;
            for (int w0 = 0; w0 < n_exp; ++wave_idx) {
                const bool is_hit_wave = (n_hit > 0 && w0 == 0);
                const int w1 = is_hit_wave ? n_hit : std::min(n_exp, w0 + 16);
                const int wn = w1 - w0;
                const size_t b0 = bi;
                while (bi < exl3_pre_plan_.blocks.size() && exl3_pre_plan_.blocks[bi].wave == wave_idx) {
                    ++bi;
                }

                if (is_hit_wave) {
                    for (size_t k = b0; k < bi; ++k) {
                        dsv41_moe_prefill_block(l0_, kp, es, exl3_pre_bufs_, exl3_pre_plan_.blocks[k], tbs[k], io);
                    }
                    moe_vram_hits_ += (uint64_t)wn;
                } else {
                    const int mw = miss_wave_idx++;
                    const int bank = mw & 1;
                    if (gpu_chain_waves) {
                        // Pure GPU-side wait for this miss wave's H2D before CCS reads its ring bank.
                        l0_.ccs_wait(l0_.copy_event((uint32_t)(16 + mw * 2 + 1)));
                        for (size_t k = b0; k < bi; ++k) {
                            dsv41_moe_prefill_block(l0_, kp, es, exl3_pre_bufs_, exl3_pre_plan_.blocks[k], tbs[k], io);
                        }
                        // Signal CCS completion on this ring bank and immediately chain miss wave mw+2 onto the same bank!
                        l0_.ccs_barrier_signal(l0_.copy_event((uint32_t)(16 + mw * 2)));
                        if (mw + 2 < n_miss_waves) {
                            submit_miss_wave_gpu(mw + 2);
                        }
                    } else {
                        // Fallback when copy engine is unavailable or n_miss_waves > 40.
                        if (mw >= 2) l0_.sync();
                        for (int i = 0; i < wn; ++i) {
                            const int rslot = exl3_ring_base_ + bank * 16 + i;
                            const int key = lo_idx * exl3_local_E_ + experts[(size_t)(w0 + i)];
                            const int hs = host_lru_->lookup(key);
                            if (hs < 0) throw std::runtime_error("Hy41 EXL3 prefill miss key missing from host_lru");
                            l0_.h2d(slab_u8 + (size_t)rslot * sb, host_slot_ptr(hs), sb);
                        }
                        for (size_t k = b0; k < bi; ++k) {
                            dsv41_moe_prefill_block(l0_, kp, es, exl3_pre_bufs_, exl3_pre_plan_.blocks[k], tbs[k], io);
                        }
                    }
                    moe_ram_hits_ += (uint64_t)wn;
                }
                w0 = w1;
            }
            // No end-of-layer host sync needed: next layer's top-of-MoE ev_topk guarantees all prior ring & ptab reads completed!
        }
    }

    // 4. FP32 latent -> BF16 -> routed_up_proj -> add shared -> TP/EP AllReduce (BCS/CCS overlapped for prefill)
    const auto tp_cfg = hy41_tp_prefill_config();
    const auto k_pack_i8 = static_cast<ze_kernel_handle_t>(tp_state_.k_pack_i8_g128_);
    const auto k_unpack_i8 = static_cast<ze_kernel_handle_t>(tp_state_.k_unpack_add_i8_g128_);
    bool overlapped = false;
    if (!skip_allreduce && tp_plan_.tp_size > 1 && tp_comm_ && M >= tp_cfg.min_overlap_rows) {
        const size_t lat_f32_row_b = static_cast<size_t>(Ldim) * sizeof(float);
        const size_t lat_bf16_row_b = static_cast<size_t>(Ldim) * sizeof(uint16_t);
        const size_t h_row_b = static_cast<size_t>(H) * sizeof(uint16_t);
        overlapped = tp_comm_->allreduce_prefill_overlap_l0(
            l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, H, tp_cfg,
            k_tp2_barrier_, k_add_bf16_, k_pack_i8, k_unpack_i8,
            [&](int r0, int nr) {
                const int nr_lat = nr * Ldim;
                const int nr_h = nr * H;
                void* acc_s = static_cast<uint8_t*>(d_moe_latent_acc_) + static_cast<size_t>(r0) * lat_f32_row_b;
                void* out_s = static_cast<uint8_t*>(d_moe_latent_out_) + static_cast<size_t>(r0) * lat_bf16_row_b;
                void* routed_s = static_cast<uint8_t*>(d_moe_routed_) + static_cast<size_t>(r0) * h_row_b;
                void* sub_s = static_cast<uint8_t*>(d_sub_out_) + static_cast<size_t>(r0) * h_row_b;
                l0_.launch(k_f32_to_bf16_, (uint32_t)((nr_lat + 127) / 128), 1, 1, 128, 1, 1,
                           acc_s, out_s, nr_lat);
                launch_linear(lw.routed_up_proj, out_s, routed_s, nr);
                l0_.launch(k_add_bf16_, (uint32_t)((nr_h + 127) / 128), 1, 1, 128, 1, 1,
                           sub_s, routed_s, sub_s, nr_h);
            },
            []() {});
    }
    if (!overlapped) {
        l0_.launch(k_f32_to_bf16_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_moe_latent_acc_, d_moe_latent_out_, lat_tot);
        launch_linear(lw.routed_up_proj, d_moe_latent_out_, d_moe_routed_, M);
        const int h_tot = M * H;
        l0_.launch(k_add_bf16_, (uint32_t)((h_tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_sub_out_, d_moe_routed_, d_sub_out_, h_tot);
        if (!skip_allreduce && tp_plan_.tp_size > 1 && tp_comm_) {
            tp_comm_->allreduce_prefill_l0(l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, H, tp_cfg,
                                           k_tp2_ar_p2p_, k_tp2_barrier_, k_add_bf16_, k_pack_i8, k_unpack_i8);
        }
    }
}

void Hy41Engine::run_moe(int layer_idx, int M, bool skip_allreduce) {
    const auto& lw = layers_[(size_t)layer_idx];
    const auto& tsp = tp_plan_.layers[(size_t)layer_idx];
    const int H = cfg_.hidden_size;
    const int inter = cfg_.moe_intermediate_size;
    const int latent = cfg_.routed_expert_hidden_size;
    const int top_k = cfg_.num_experts_per_tok;
    const int lat_tot = M * latent;

    if (exl3_slab_active_) {
        run_moe_exl3_slab(layer_idx, M, skip_allreduce);
        return;
    }
    if (exl3_moe_active_ && (lw.exl3_moe.valid() || lw.exl3_host_moe.valid())) {
        // 1. Router top-16 (zero host sync when VRAM-resident and M <= 8!)
        static const bool no_router_xmx_m8 = env_flag_on("XE_HY41_NO_ROUTER_XMX_M8");
        static const bool no_router_k16 = env_flag_on("XE_HY41_NO_ROUTER_K16");
        static const bool no_router_xmx_prefill = env_flag_on("XE_HY41_NO_ROUTER_XMX_PREFILL");
        if (k_router_logits_ && (k_router_topk_fast_sg16_ || k_router_topk_fast_)) {
            if (M > 16 && k_router_logits_xmx_prefill_ != nullptr && !no_router_xmx_prefill) {
                l0_.launch(k_router_logits_xmx_prefill_, (uint32_t)((cfg_.n_routed_experts + 63) / 64), (uint32_t)((M + 31) / 32), 1, 128, 1, 1,
                           d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                           M, H, cfg_.n_routed_experts);
            } else if (M >= 1 && M <= 16 && H >= 512 && k_router_logits_xmx_m8_k16_ != nullptr && !no_router_k16 && !no_router_xmx_m8) {
                l0_.launch(k_router_logits_xmx_m8_k16_, (uint32_t)((cfg_.n_routed_experts + 15) / 16), (uint32_t)((M + 7) / 8), 1, 256, 1, 1,
                           d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                           M, H, cfg_.n_routed_experts);
            } else if (M >= 1 && M <= 16 && k_router_logits_xmx_m8_ != nullptr && !no_router_xmx_m8) {
                l0_.launch(k_router_logits_xmx_m8_, (uint32_t)((cfg_.n_routed_experts + 15) / 16), (uint32_t)((M + 7) / 8), 1, 64, 1, 1,
                           d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                           M, H, cfg_.n_routed_experts);
            } else {
                l0_.launch(k_router_logits_, (uint32_t)((cfg_.n_routed_experts + 7) / 8), (uint32_t)M, 1, 128, 1, 1,
                           d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                           M, H, cfg_.n_routed_experts);
            }
            if (k_router_topk_fast_sg16_ && cfg_.n_routed_experts <= 512 && top_k <= 16) {
                l0_.launch(k_router_topk_fast_sg16_, (uint32_t)M, 1, 1, 128, 1, 1,
                           d_router_probs_, d_router_scores_, d_moe_topk_ids_, d_moe_topk_w_,
                           cfg_.n_routed_experts, top_k, cfg_.routed_scaling_factor, cfg_.norm_topk_prob ? 1 : 0);
            } else {
                l0_.launch(k_router_topk_fast_, (uint32_t)M, 1, 1, 128, 1, 1,
                           d_router_probs_, d_router_scores_, d_moe_topk_ids_, d_moe_topk_w_,
                           cfg_.n_routed_experts, top_k, cfg_.routed_scaling_factor, cfg_.norm_topk_prob ? 1 : 0);
            }
        } else {
            l0_.launch(k_router_topk_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_norm_, lw.router_w, lw.router_bias, d_moe_topk_ids_, d_moe_topk_w_,
                       H, cfg_.n_routed_experts, top_k, cfg_.routed_scaling_factor, cfg_.norm_topk_prob ? 1 : 0);
        }
        // 2. Latent down_proj + shared expert
        launch_linear(lw.routed_down_proj, d_norm_, d_moe_latent_in_, M);
        launch_linear(lw.shared_gate, d_norm_, d_dense_g_, M);
        launch_linear(lw.shared_up, d_norm_, d_dense_u_, M);
        const int sh_tot = M * tsp.shared_inter_local;
        l0_.launch(k_swiglu_, (uint32_t)((sh_tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_dense_g_, d_dense_u_, d_dense_act_, sh_tot);
        launch_linear(lw.shared_down, d_dense_act_, d_sub_out_, M);
        l0_.launch(k_zero_f32_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_moe_latent_acc_, lat_tot);

        // 3. VRAM-resident or 2-tier Host-RAM streamed EXL3 (mul1) routed experts
        if (lw.exl3_moe.valid()) {
            if (M <= kHy41Exl3MaxSmallM) {
                hy41_exl3_moe_decode_small(l0_, exl3_k_, exl3_scratch_, lw.exl3_moe,
                                           d_moe_topk_ids_, d_moe_topk_w_, d_moe_latent_in_,
                                           d_moe_latent_acc_, M, top_k, cfg_.n_routed_experts,
                                           cfg_.swiglu_limit);
                moe_vram_hits_ += (uint64_t)(M * top_k / tp_plan_.tp_size);
            } else {
                l0_.d2h(h_topk_ids_.data(), d_moe_topk_ids_, (size_t)(M * top_k) * sizeof(int32_t));
                l0_.sync();
                const int E = cfg_.n_routed_experts;
                const int local_E = lw.exl3_moe.local_E;
                std::vector<int> counts((size_t)local_E, 0);
                std::vector<int> e2slot((size_t)E, -1);
                int cur_sl = 0;
                for (int e = 0; e < E; ++e) {
                    if (tp_plan_.owns_expert(e)) e2slot[(size_t)e] = cur_sl++;
                }
                for (int i = 0; i < M * top_k; ++i) {
                    const int sl = e2slot[(size_t)h_topk_ids_[(size_t)i]];
                    if (sl >= 0) counts[(size_t)sl]++;
                }
                std::vector<int> offs((size_t)(local_E + 1), 0);
                for (int sl = 0; sl < local_E; ++sl) offs[(size_t)(sl + 1)] = offs[(size_t)sl] + counts[(size_t)sl];
                const int P = offs[(size_t)local_E];
                if (P > 0) {
                    std::vector<int32_t> p_slots((size_t)P);
                    std::vector<int32_t> p_tok((size_t)P);
                    std::vector<int32_t> p_mk((size_t)P);
                    std::vector<int> cur = offs;
                    for (int r = 0; r < M; ++r) {
                        for (int k = 0; k < top_k; ++k) {
                            const int mk = r * top_k + k;
                            const int sl = e2slot[(size_t)h_topk_ids_[(size_t)mk]];
                            if (sl < 0) continue;
                            const int p = cur[(size_t)sl]++;
                            p_slots[(size_t)p] = sl;
                            p_tok[(size_t)p] = r;
                            p_mk[(size_t)p] = mk;
                        }
                    }
                    std::vector<int32_t> tiles;
                    tiles.reserve((size_t)(local_E + P / 64) * 3ULL);
                    int ntiles = 0;
                    for (int sl = 0; sl < local_E; ++sl) {
                        int rem = counts[(size_t)sl];
                        int st = offs[(size_t)sl];
                        while (rem > 0) {
                            const int len = std::min(rem, 128);
                            tiles.push_back(sl);
                            tiles.push_back(st);
                            tiles.push_back(len);
                            st += len;
                            rem -= len;
                            ++ntiles;
                        }
                    }
                    l0_.h2d(d_exl3_pair_slots_, p_slots.data(), p_slots.size() * sizeof(int32_t));
                    l0_.h2d(d_exl3_pair_tok_, p_tok.data(), p_tok.size() * sizeof(int32_t));
                    l0_.h2d(d_exl3_pair_mk_, p_mk.data(), p_mk.size() * sizeof(int32_t));
                    l0_.h2d(d_exl3_tiles_, tiles.data(), tiles.size() * sizeof(int32_t));
                    l0_.h2d(d_exl3_ntiles_, &ntiles, sizeof(int32_t));
                    l0_.sync();
                    hy41_exl3_moe_prefill_grouped(l0_, exl3_k_, exl3_scratch_, lw.exl3_moe,
                                                  d_exl3_pair_slots_, d_exl3_pair_tok_, d_exl3_pair_mk_,
                                                  d_exl3_tiles_, d_exl3_ntiles_, d_moe_topk_w_,
                                                  d_moe_latent_in_, d_moe_latent_acc_, P, ntiles,
                                                  cfg_.swiglu_limit);
                    moe_vram_hits_ += (uint64_t)P;
                }
            }
        } else {
            // 2-tier Host-RAM EXL3 layer: stream active owned experts in waves of <= exl3_stream_cap_ into VRAM!
            const auto& hm = lw.exl3_host_moe;
            l0_.d2h(h_topk_ids_.data(), d_moe_topk_ids_, (size_t)(M * top_k) * sizeof(int32_t));
            l0_.sync();
            const int E = cfg_.n_routed_experts;
            std::vector<int> e2hslot((size_t)E, -1);
            int cur_hs = 0;
            for (int e = 0; e < E; ++e) {
                if (tp_plan_.owns_expert(e)) e2hslot[(size_t)e] = cur_hs++;
            }
            std::vector<int> active_eids;
            std::vector<uint8_t> seen((size_t)E, 0);
            for (int i = 0; i < M * top_k; ++i) {
                const int e = h_topk_ids_[(size_t)i];
                if (e >= 0 && e < E && e2hslot[(size_t)e] >= 0 && !seen[(size_t)e]) {
                    seen[(size_t)e] = 1;
                    active_eids.push_back(e);
                }
            }
            const int Ldim = cfg_.routed_expert_hidden_size;
            const int Idim = cfg_.moe_intermediate_size;
            const int g_out_n = hm.fused_gate_up ? (2 * Idim) : Idim;
            const size_t n_act_total = active_eids.size();
            for (size_t w0 = 0; w0 < n_act_total; w0 += (size_t)exl3_stream_cap_) {
                const int wn = (int)std::min<size_t>((size_t)exl3_stream_cap_, n_act_total - w0);
                std::vector<int32_t> smap((size_t)E, -1);
                for (int i = 0; i < wn; ++i) {
                    const int e = active_eids[w0 + (size_t)i];
                    const int hs = e2hslot[(size_t)e];
                    smap[(size_t)e] = i;
                    l0_.h2d((uint8_t*)exl3_stream_buf_.gate_w + (size_t)i * hm.g_w_bytes_e,
                            (const uint8_t*)hm.gate_w + (size_t)hs * hm.g_w_bytes_e, hm.g_w_bytes_e);
                    l0_.h2d((uint16_t*)exl3_stream_buf_.gate_suh + (size_t)i * (size_t)Ldim,
                            (const uint16_t*)hm.gate_suh + (size_t)hs * (size_t)Ldim, (size_t)Ldim * sizeof(uint16_t));
                    l0_.h2d((uint16_t*)exl3_stream_buf_.gate_svh + (size_t)i * (size_t)g_out_n,
                            (const uint16_t*)hm.gate_svh + (size_t)hs * (size_t)g_out_n, (size_t)g_out_n * sizeof(uint16_t));
                    if (!hm.fused_gate_up) {
                        l0_.h2d((uint8_t*)exl3_stream_buf_.up_w + (size_t)i * hm.u_w_bytes_e,
                                (const uint8_t*)hm.up_w + (size_t)hs * hm.u_w_bytes_e, hm.u_w_bytes_e);
                        l0_.h2d((uint16_t*)exl3_stream_buf_.up_suh + (size_t)i * (size_t)Ldim,
                                (const uint16_t*)hm.up_suh + (size_t)hs * (size_t)Ldim, (size_t)Ldim * sizeof(uint16_t));
                        l0_.h2d((uint16_t*)exl3_stream_buf_.up_svh + (size_t)i * (size_t)Idim,
                                (const uint16_t*)hm.up_svh + (size_t)hs * (size_t)Idim, (size_t)Idim * sizeof(uint16_t));
                    }
                    l0_.h2d((uint8_t*)exl3_stream_buf_.down_w + (size_t)i * hm.d_w_bytes_e,
                            (const uint8_t*)hm.down_w + (size_t)hs * hm.d_w_bytes_e, hm.d_w_bytes_e);
                    l0_.h2d((uint16_t*)exl3_stream_buf_.down_suh + (size_t)i * (size_t)Idim,
                            (const uint16_t*)hm.down_suh + (size_t)hs * (size_t)Idim, (size_t)Idim * sizeof(uint16_t));
                    l0_.h2d((uint16_t*)exl3_stream_buf_.down_svh + (size_t)i * (size_t)Ldim,
                            (const uint16_t*)hm.down_svh + (size_t)hs * (size_t)Ldim, (size_t)Ldim * sizeof(uint16_t));
                }
                exl3_stream_buf_.local_E = wn;
                exl3_stream_buf_.gate_bits2 = hm.gate_bits2;
                exl3_stream_buf_.up_bits2 = hm.up_bits2;
                exl3_stream_buf_.down_bits2 = hm.down_bits2;
                if (M <= kHy41Exl3MaxSmallM) {
                    l0_.h2d(d_exl3_stream_slot_map_, smap.data(), smap.size() * sizeof(int32_t));
                    l0_.sync();
                    hy41_exl3_moe_decode_small(l0_, exl3_k_, exl3_scratch_, exl3_stream_buf_,
                                               d_moe_topk_ids_, d_moe_topk_w_, d_moe_latent_in_,
                                               d_moe_latent_acc_, M, top_k, E, cfg_.swiglu_limit);
                } else {
                    std::vector<int> counts((size_t)wn, 0);
                    for (int i = 0; i < M * top_k; ++i) {
                        const int sl = smap[(size_t)h_topk_ids_[(size_t)i]];
                        if (sl >= 0) counts[(size_t)sl]++;
                    }
                    std::vector<int> offs((size_t)(wn + 1), 0);
                    for (int sl = 0; sl < wn; ++sl) offs[(size_t)(sl + 1)] = offs[(size_t)sl] + counts[(size_t)sl];
                    const int P = offs[(size_t)wn];
                    if (P > 0) {
                        std::vector<int32_t> p_slots((size_t)P), p_tok((size_t)P), p_mk((size_t)P);
                        std::vector<int> cur = offs;
                        for (int r = 0; r < M; ++r) {
                            for (int k = 0; k < top_k; ++k) {
                                const int mk = r * top_k + k;
                                const int sl = smap[(size_t)h_topk_ids_[(size_t)mk]];
                                if (sl < 0) continue;
                                const int p = cur[(size_t)sl]++;
                                p_slots[(size_t)p] = sl;
                                p_tok[(size_t)p] = r;
                                p_mk[(size_t)p] = mk;
                            }
                        }
                        std::vector<int32_t> tiles;
                        int ntiles = 0;
                        for (int sl = 0; sl < wn; ++sl) {
                            int rem = counts[(size_t)sl], st = offs[(size_t)sl];
                            while (rem > 0) {
                                const int len = std::min(rem, 128);
                                tiles.push_back(sl); tiles.push_back(st); tiles.push_back(len);
                                st += len; rem -= len; ++ntiles;
                            }
                        }
                        l0_.h2d(d_exl3_pair_slots_, p_slots.data(), p_slots.size() * sizeof(int32_t));
                        l0_.h2d(d_exl3_pair_tok_, p_tok.data(), p_tok.size() * sizeof(int32_t));
                        l0_.h2d(d_exl3_pair_mk_, p_mk.data(), p_mk.size() * sizeof(int32_t));
                        l0_.h2d(d_exl3_tiles_, tiles.data(), tiles.size() * sizeof(int32_t));
                        l0_.h2d(d_exl3_ntiles_, &ntiles, sizeof(int32_t));
                        l0_.sync();
                        hy41_exl3_moe_prefill_grouped(l0_, exl3_k_, exl3_scratch_, exl3_stream_buf_,
                                                      d_exl3_pair_slots_, d_exl3_pair_tok_, d_exl3_pair_mk_,
                                                      d_exl3_tiles_, d_exl3_ntiles_, d_moe_topk_w_,
                                                      d_moe_latent_in_, d_moe_latent_acc_, P, ntiles,
                                                      cfg_.swiglu_limit);
                    }
                }
                moe_ram_hits_ += (uint64_t)wn;
            }
        }

        // 4. FP32 latent -> BF16 -> routed_up_proj -> add shared -> TP/EP AllReduce (BCS/CCS overlapped for prefill)
        const auto tp_cfg = hy41_tp_prefill_config();
        const auto k_pack_i8 = static_cast<ze_kernel_handle_t>(tp_state_.k_pack_i8_g128_);
        const auto k_unpack_i8 = static_cast<ze_kernel_handle_t>(tp_state_.k_unpack_add_i8_g128_);
        bool overlapped = false;
        if (!skip_allreduce && tp_plan_.tp_size > 1 && tp_comm_ && M >= tp_cfg.min_overlap_rows) {
            const size_t lat_f32_row_b = static_cast<size_t>(latent) * sizeof(float);
            const size_t lat_bf16_row_b = static_cast<size_t>(latent) * sizeof(uint16_t);
            const size_t h_row_b = static_cast<size_t>(H) * sizeof(uint16_t);
            overlapped = tp_comm_->allreduce_prefill_overlap_l0(
                l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, H, tp_cfg,
                k_tp2_barrier_, k_add_bf16_, k_pack_i8, k_unpack_i8,
                [&](int r0, int nr) {
                    const int nr_lat = nr * latent;
                    const int nr_h = nr * H;
                    void* acc_s = static_cast<uint8_t*>(d_moe_latent_acc_) + static_cast<size_t>(r0) * lat_f32_row_b;
                    void* out_s = static_cast<uint8_t*>(d_moe_latent_out_) + static_cast<size_t>(r0) * lat_bf16_row_b;
                    void* routed_s = static_cast<uint8_t*>(d_moe_routed_) + static_cast<size_t>(r0) * h_row_b;
                    void* sub_s = static_cast<uint8_t*>(d_sub_out_) + static_cast<size_t>(r0) * h_row_b;
                    l0_.launch(k_f32_to_bf16_, (uint32_t)((nr_lat + 127) / 128), 1, 1, 128, 1, 1,
                               acc_s, out_s, nr_lat);
                    launch_linear(lw.routed_up_proj, out_s, routed_s, nr);
                    l0_.launch(k_add_bf16_, (uint32_t)((nr_h + 127) / 128), 1, 1, 128, 1, 1,
                               sub_s, routed_s, sub_s, nr_h);
                },
                []() {});
        }
        if (!overlapped) {
            l0_.launch(k_f32_to_bf16_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_moe_latent_acc_, d_moe_latent_out_, lat_tot);
            launch_linear(lw.routed_up_proj, d_moe_latent_out_, d_moe_routed_, M);
            const int h_tot = M * H;
            l0_.launch(k_add_bf16_, (uint32_t)((h_tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_sub_out_, d_moe_routed_, d_sub_out_, h_tot);
            if (!skip_allreduce && tp_plan_.tp_size > 1 && tp_comm_) {
                tp_comm_->allreduce_prefill_l0(l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, H, tp_cfg,
                                               k_tp2_ar_p2p_, k_tp2_barrier_, k_add_bf16_, k_pack_i8, k_unpack_i8);
            }
        }
        return;
    }

    const bool can_cpu_cold = use_cpu_cold_ && cpu_cold_pool_ && host_lru_ && M <= kHy41MaxVerifyK;

    // 1. Router top-16 (+ routed_down_proj when CPU cold-expert execution is active so x_latent is ready in 1 sync!)
    static const bool no_router_xmx_m8 = env_flag_on("XE_HY41_NO_ROUTER_XMX_M8");
    static const bool no_router_k16 = env_flag_on("XE_HY41_NO_ROUTER_K16");
    static const bool no_router_xmx_prefill = env_flag_on("XE_HY41_NO_ROUTER_XMX_PREFILL");
    if (k_router_logits_ && (k_router_topk_fast_sg16_ || k_router_topk_fast_)) {
        if (M > 16 && k_router_logits_xmx_prefill_ != nullptr && !no_router_xmx_prefill) {
            l0_.launch(k_router_logits_xmx_prefill_, (uint32_t)((cfg_.n_routed_experts + 63) / 64), (uint32_t)((M + 31) / 32), 1, 128, 1, 1,
                       d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                       M, H, cfg_.n_routed_experts);
        } else if (M >= 1 && M <= 16 && H >= 512 && k_router_logits_xmx_m8_k16_ != nullptr && !no_router_k16 && !no_router_xmx_m8) {
            l0_.launch(k_router_logits_xmx_m8_k16_, (uint32_t)((cfg_.n_routed_experts + 15) / 16), (uint32_t)((M + 7) / 8), 1, 256, 1, 1,
                       d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                       M, H, cfg_.n_routed_experts);
        } else if (M >= 1 && M <= 16 && k_router_logits_xmx_m8_ != nullptr && !no_router_xmx_m8) {
            l0_.launch(k_router_logits_xmx_m8_, (uint32_t)((cfg_.n_routed_experts + 15) / 16), (uint32_t)((M + 7) / 8), 1, 64, 1, 1,
                       d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                       M, H, cfg_.n_routed_experts);
        } else {
            l0_.launch(k_router_logits_, (uint32_t)((cfg_.n_routed_experts + 7) / 8), (uint32_t)M, 1, 128, 1, 1,
                       d_norm_, lw.router_w, lw.router_bias, d_router_probs_, d_router_scores_,
                       M, H, cfg_.n_routed_experts);
        }
        if (k_router_topk_fast_sg16_ && cfg_.n_routed_experts <= 512 && top_k <= 16) {
            l0_.launch(k_router_topk_fast_sg16_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_router_probs_, d_router_scores_, d_moe_topk_ids_, d_moe_topk_w_,
                       cfg_.n_routed_experts, top_k, cfg_.routed_scaling_factor, cfg_.norm_topk_prob ? 1 : 0);
        } else {
            l0_.launch(k_router_topk_fast_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_router_probs_, d_router_scores_, d_moe_topk_ids_, d_moe_topk_w_,
                       cfg_.n_routed_experts, top_k, cfg_.routed_scaling_factor, cfg_.norm_topk_prob ? 1 : 0);
        }
    } else {
        l0_.launch(k_router_topk_, (uint32_t)M, 1, 1, 128, 1, 1,
                   d_norm_, lw.router_w, lw.router_bias, d_moe_topk_ids_, d_moe_topk_w_,
                   H, cfg_.n_routed_experts, top_k, cfg_.routed_scaling_factor, cfg_.norm_topk_prob ? 1 : 0);
    }
    if (can_cpu_cold) {
        launch_linear(lw.routed_down_proj, d_norm_, d_moe_latent_in_, M);
        l0_.d2h(h_latent_in_, d_moe_latent_in_, (size_t)lat_tot * sizeof(uint16_t));
    }
    l0_.d2h(h_topk_ids_.data(), d_moe_topk_ids_, (size_t)(M * top_k) * sizeof(int32_t));
    l0_.d2h(h_topk_w_.data(), d_moe_topk_w_, (size_t)(M * top_k) * sizeof(float));
    l0_.sync();

    int moe_layer_idx = 0;
    for (int i = layer_start_; i < layer_idx; ++i) if (layers_[(size_t)i].is_moe) ++moe_layer_idx;
    const uint64_t epoch = ++step_epoch_;

    // 2. Shared expert (+ routed_down_proj if not already run) queued on CCS so GPU stays busy while CPU works!
    if (!can_cpu_cold) {
        launch_linear(lw.routed_down_proj, d_norm_, d_moe_latent_in_, M);
    }
    launch_linear(lw.shared_gate, d_norm_, d_dense_g_, M);
    launch_linear(lw.shared_up, d_norm_, d_dense_u_, M);
    const int sh_tot = M * tsp.shared_inter_local;
    l0_.launch(k_swiglu_, (uint32_t)((sh_tot + 127) / 128), 1, 1, 128, 1, 1,
               d_dense_g_, d_dense_u_, d_dense_act_, sh_tot);
    launch_linear(lw.shared_down, d_dense_act_, d_sub_out_, M);

    // 3. Routed experts (EP=2 when tp_size==2: each GPU executes only owned experts!)
    bool have_cpu_acc = false;
    const int E = cfg_.n_routed_experts;
    const bool all_in_vram_plus_ram = host_lru_ && (vram_slots_ + host_lru_->slots() >= (int)cold_pool_->num_moe_layers() * (E / tp_plan_.tp_size));

    if (M == 1 && can_cpu_cold) {
        // Hybrid GPU (2-launch fused VRAM hits) + CPU AVX2 (Host-RAM cold experts in DDR5, 0 PCIe expert copies!)
        std::array<int32_t, kHy41GpuRouteMaxActive> v_ids{};
        std::array<float, kHy41GpuRouteMaxActive> v_ws{};
        int n_vram = 0;
        std::vector<Hy41CpuExpertTask> cpu_tasks;
        std::vector<Hy41ColdReadReq> cold_reqs;
        cpu_tasks.reserve((size_t)top_k);
        for (int k = 0; k < top_k; ++k) {
            const int eid = h_topk_ids_[(size_t)k];
            if (!tp_plan_.owns_expert(eid)) continue;
            const float ew = h_topk_w_[(size_t)k];
            const int key = moe_layer_idx * E + eid;
            const int vslot = vram_lru_->lookup(key);
            if (vslot >= 0) {
                ++moe_vram_hits_;
                v_ids[(size_t)n_vram] = vslot;
                v_ws[(size_t)n_vram] = ew;
                ++n_vram;
            } else {
                int hslot = host_lru_->lookup(key);
                if (hslot >= 0) {
                    host_lru_->touch(hslot);
                    ++moe_ram_hits_;
                    const uint8_t* hptr = (const uint8_t*)host_chunks_[(size_t)(hslot / slots_per_host_chunk_)] +
                                          (size_t)(hslot % slots_per_host_chunk_) * expert_slot_bytes_;
                    cpu_tasks.push_back(Hy41CpuExpertTask::from_slot(hptr, expert_off_, ew));
                } else {
                    int hev = -1;
                    hslot = host_lru_->take_victim_lfu(epoch, 8, &hev);
                    uint8_t* hptr = (uint8_t*)host_chunks_[(size_t)(hslot / slots_per_host_chunk_)] +
                                    (size_t)(hslot % slots_per_host_chunk_) * expert_slot_bytes_;
                    host_lru_->assign(hslot, key);
                    host_lru_->pin(hslot, epoch);
                    cold_reqs.push_back({moe_layer_idx, eid, hptr});
                    cpu_tasks.push_back(Hy41CpuExpertTask::from_slot(hptr, expert_off_, ew));
                }
            }
        }
        // Launch all VRAM hits on GPU FIRST (2 launches total!) so GPU executes while CPU runs DDR5 AVX2!
        if (n_vram > 0) {
            if (gpu_route_k_.ready() && gpu_route_scratch_.ready()) {
                const auto slab = Hy41ExpertSlabLayout::from_offsets(d_expert_slab_, expert_slot_bytes_, expert_off_);
                run_hy41_moe_m1_batched(l0_, gpu_route_k_, gpu_route_scratch_, slab,
                                        std::span<const int32_t>(v_ids.data(), (size_t)n_vram),
                                        std::span<const float>(v_ws.data(), (size_t)n_vram),
                                        d_moe_latent_in_, d_moe_expert_h_, d_moe_latent_acc_,
                                        inter, latent, cfg_.swiglu_limit);
            } else {
                for (int i = 0; i < n_vram; ++i) {
                    uint8_t* ebase = (uint8_t*)d_expert_slab_ + (size_t)v_ids[(size_t)i] * expert_slot_bytes_;
                    l0_.launch(k_moe_gate_up_, (uint32_t)((inter + 7) / 8), 1, 1, 128, 1, 1,
                               d_moe_latent_in_, ebase + expert_off_[0], ebase + expert_off_[1],
                               d_moe_expert_h_, inter, latent, cfg_.swiglu_limit);
                    l0_.launch(k_moe_down_, (uint32_t)((latent + 7) / 8), 1, 1, 128, 1, 1,
                               d_moe_expert_h_, ebase + expert_off_[2], ebase + expert_off_[3],
                               d_moe_latent_acc_, v_ws[(size_t)i], latent, inter, i == 0 ? 1 : 0);
                }
            }
        } else {
            l0_.launch(k_zero_f32_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_moe_latent_acc_, lat_tot);
        }
        if (!cold_reqs.empty()) {
            cold_pool_->read_batch(cold_reqs.data(), cold_reqs.size());
            moe_nvme_reads_ += cold_reqs.size();
        }
        if (!cpu_tasks.empty()) {
            std::memset(h_latent_acc_, 0, (size_t)lat_tot * sizeof(float));
            cpu_cold_pool_->execute_m1(static_cast<const uint16_t*>(h_latent_in_),
                                       cpu_tasks.data(), (int)cpu_tasks.size(),
                                       static_cast<float*>(h_latent_acc_), latent, inter, cfg_.swiglu_limit);
            l0_.h2d(d_moe_cpu_acc_, h_latent_acc_, (size_t)lat_tot * sizeof(float));
            have_cpu_acc = true;
        }
    } else if (M == 1) {
        std::vector<int> unique_eids;
        std::vector<int> vslots;
        unique_eids.reserve((size_t)top_k);
        for (int k = 0; k < top_k; ++k) {
            const int eid = h_topk_ids_[(size_t)k];
            if (tp_plan_.owns_expert(eid)) unique_eids.push_back(eid);
        }
        prepare_layer_experts(moe_layer_idx, unique_eids, epoch, vslots, false);
        bcs_mover_.wait_ccs(l0_);
        std::array<int32_t, kHy41GpuRouteMaxActive> v_ids{};
        std::array<float, kHy41GpuRouteMaxActive> v_ws{};
        int n_vram = 0;
        for (int k = 0; k < top_k; ++k) {
            const int eid = h_topk_ids_[(size_t)k];
            if (!tp_plan_.owns_expert(eid)) continue;
            v_ids[(size_t)n_vram] = vslots[(size_t)n_vram];
            v_ws[(size_t)n_vram] = h_topk_w_[(size_t)k];
            ++n_vram;
        }
        if (n_vram > 0 && gpu_route_k_.ready() && gpu_route_scratch_.ready()) {
            const auto slab = Hy41ExpertSlabLayout::from_offsets(d_expert_slab_, expert_slot_bytes_, expert_off_);
            run_hy41_moe_m1_batched(l0_, gpu_route_k_, gpu_route_scratch_, slab,
                                    std::span<const int32_t>(v_ids.data(), (size_t)n_vram),
                                    std::span<const float>(v_ws.data(), (size_t)n_vram),
                                    d_moe_latent_in_, d_moe_expert_h_, d_moe_latent_acc_,
                                    inter, latent, cfg_.swiglu_limit);
        } else if (n_vram > 0) {
            for (int i = 0; i < n_vram; ++i) {
                uint8_t* ebase = (uint8_t*)d_expert_slab_ + (size_t)v_ids[(size_t)i] * expert_slot_bytes_;
                l0_.launch(k_moe_gate_up_, (uint32_t)((inter + 7) / 8), 1, 1, 128, 1, 1,
                           d_moe_latent_in_, ebase + expert_off_[0], ebase + expert_off_[1],
                           d_moe_expert_h_, inter, latent, cfg_.swiglu_limit);
                l0_.launch(k_moe_down_, (uint32_t)((latent + 7) / 8), 1, 1, 128, 1, 1,
                           d_moe_expert_h_, ebase + expert_off_[2], ebase + expert_off_[3],
                           d_moe_latent_acc_, v_ws[(size_t)i], latent, inter, i == 0 ? 1 : 0);
            }
        } else {
            l0_.launch(k_zero_f32_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_moe_latent_acc_, lat_tot);
        }
    } else {
        l0_.launch(k_zero_f32_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_moe_latent_acc_, lat_tot);

        std::vector<int> counts((size_t)E, 0);
        for (int i = 0; i < M * top_k; ++i) {
            const int eid = h_topk_ids_[(size_t)i];
            if (tp_plan_.owns_expert(eid)) counts[(size_t)eid]++;
        }
        std::vector<int> offs((size_t)(E + 1), 0);
        for (int e = 0; e < E; ++e) offs[(size_t)(e + 1)] = offs[(size_t)e] + counts[(size_t)e];
        const int total_owned_pairs = offs[(size_t)E];

        if (total_owned_pairs > 0) {
            std::vector<int32_t> grp_tids((size_t)total_owned_pairs);
            std::vector<float> grp_tw((size_t)total_owned_pairs);
            std::vector<int> cur = offs;
            for (int r = 0; r < M; ++r) {
                for (int k = 0; k < top_k; ++k) {
                    const int eid = h_topk_ids_[(size_t)(r * top_k + k)];
                    if (!tp_plan_.owns_expert(eid)) continue;
                    const int p = cur[(size_t)eid]++;
                    grp_tids[(size_t)p] = r;
                    grp_tw[(size_t)p] = h_topk_w_[(size_t)(r * top_k + k)];
                }
            }
            l0_.h2d(d_moe_grp_tids_, grp_tids.data(), grp_tids.size() * sizeof(int32_t));
            l0_.h2d(d_moe_grp_tw_, grp_tw.data(), grp_tw.size() * sizeof(float));
            l0_.sync();

            auto launch_expert_prefill = [&](uint8_t* ebase, int eid) {
                const int m_tok = counts[(size_t)eid];
                const int base = offs[(size_t)eid];
                void* gu_p = ebase + expert_off_[0];
                void* gu_s = ebase + expert_off_[1];
                void* dn_p = ebase + expert_off_[2];
                void* dn_s = ebase + expert_off_[3];
                void* tids_ptr = (int32_t*)d_moe_grp_tids_ + base;
                void* tw_ptr = (float*)d_moe_grp_tw_ + base;
                if (m_tok >= 4) {
                    const uint32_t gy = (uint32_t)((m_tok + 31) / 32);
                    l0_.launch(k_moe_xmx32_gu_, (uint32_t)((inter + 63) / 64), gy, 1, 128, 1, 1,
                               d_moe_latent_in_, tids_ptr, gu_p, gu_s, d_moe_expert_h_,
                               m_tok, inter, latent, cfg_.swiglu_limit);
                    l0_.launch(k_moe_xmx32_down_, (uint32_t)((latent + 63) / 64), gy, 1, 128, 1, 1,
                               d_moe_expert_h_, tids_ptr, tw_ptr, dn_p, dn_s, d_moe_latent_acc_,
                               m_tok, latent, inter);
                } else {
                    const uint32_t gy = (uint32_t)((m_tok + 7) / 8);
                    l0_.launch(k_moe_xmx_gate_up_, (uint32_t)((inter + 15) / 16), gy, 1, 16, 1, 1,
                               d_moe_latent_in_, tids_ptr, gu_p, gu_s, d_moe_expert_h_,
                               m_tok, inter, latent, cfg_.swiglu_limit);
                    l0_.launch(k_moe_xmx_down_, (uint32_t)((latent + 15) / 16), gy, 1, 16, 1, 1,
                               d_moe_expert_h_, tids_ptr, tw_ptr, dn_p, dn_s, d_moe_latent_acc_,
                               m_tok, latent, inter);
                }
            };

            std::vector<int> unique_eids;
            unique_eids.reserve(256);
            for (int e = 0; e < E; ++e) if (counts[(size_t)e] > 0) unique_eids.push_back(e);

            if (can_cpu_cold) {
                // M = 2..16 (DFly2.1 verify): VRAM hits run on GPU while Host-RAM misses run on CPU AVX2 in DDR5!
                std::vector<Hy41CpuBatchTask> cpu_tasks;
                std::vector<Hy41ColdReadReq> cold_reqs;
                cpu_tasks.reserve(unique_eids.size());
                for (int eid : unique_eids) {
                    const int key = moe_layer_idx * E + eid;
                    const int vslot = vram_lru_->lookup(key);
                    if (vslot >= 0) {
                        ++moe_vram_hits_;
                        launch_expert_prefill((uint8_t*)d_expert_slab_ + (size_t)vslot * expert_slot_bytes_, eid);
                    } else {
                        int hslot = host_lru_->lookup(key);
                        const uint8_t* hptr = nullptr;
                        if (hslot >= 0) {
                            host_lru_->touch(hslot);
                            ++moe_ram_hits_;
                            hptr = (const uint8_t*)host_chunks_[(size_t)(hslot / slots_per_host_chunk_)] +
                                   (size_t)(hslot % slots_per_host_chunk_) * expert_slot_bytes_;
                        } else {
                            int hev = -1;
                            hslot = host_lru_->take_victim_lfu(epoch, 8, &hev);
                            uint8_t* wptr = (uint8_t*)host_chunks_[(size_t)(hslot / slots_per_host_chunk_)] +
                                            (size_t)(hslot % slots_per_host_chunk_) * expert_slot_bytes_;
                            host_lru_->assign(hslot, key);
                            host_lru_->pin(hslot, epoch);
                            cold_reqs.push_back({moe_layer_idx, eid, wptr});
                            hptr = wptr;
                        }
                        Hy41CpuBatchTask bt = Hy41CpuBatchTask::from_slot(hptr, expert_off_);
                        const int base = offs[(size_t)eid];
                        const int m_tok = counts[(size_t)eid];
                        bt.count = std::min(m_tok, kHy41CpuMaxBatchToks);
                        for (int j = 0; j < bt.count; ++j) {
                            bt.tok_idx[j] = grp_tids[(size_t)(base + j)];
                            bt.weights[j] = grp_tw[(size_t)(base + j)];
                        }
                        cpu_tasks.push_back(bt);
                    }
                }
                if (!cold_reqs.empty()) {
                    cold_pool_->read_batch(cold_reqs.data(), cold_reqs.size());
                    moe_nvme_reads_ += cold_reqs.size();
                }
                if (!cpu_tasks.empty()) {
                    std::memset(h_latent_acc_, 0, (size_t)lat_tot * sizeof(float));
                    cpu_cold_pool_->execute_batch(static_cast<const uint16_t*>(h_latent_in_), M,
                                                  cpu_tasks.data(), (int)cpu_tasks.size(),
                                                  static_cast<float*>(h_latent_acc_), latent, inter, cfg_.swiglu_limit);
                    l0_.h2d(d_moe_cpu_acc_, h_latent_acc_, (size_t)lat_tot * sizeof(float));
                    have_cpu_acc = true;
                }
            } else if ((M > 16 || all_in_vram_plus_ram) && host_lru_ && d_stream_ring_) {
                struct MissItem { int eid; const uint8_t* host_ptr; };
                std::vector<MissItem> misses;
                std::vector<Hy41ColdReadReq> cold_reqs;
                misses.reserve(unique_eids.size());
                for (int eid : unique_eids) {
                    const int key = moe_layer_idx * E + eid;
                    const int vslot = vram_lru_->lookup(key);
                    if (vslot >= 0) {
                        vram_lru_->touch(vslot);
                        ++moe_vram_hits_;
                        launch_expert_prefill((uint8_t*)d_expert_slab_ + (size_t)vslot * expert_slot_bytes_, eid);
                    } else {
                        int hslot = host_lru_->lookup(key);
                        if (hslot >= 0) {
                            host_lru_->touch(hslot);
                            host_lru_->pin(hslot, epoch);
                            const uint8_t* hptr = (const uint8_t*)host_chunks_[(size_t)(hslot / slots_per_host_chunk_)] +
                                                  (size_t)(hslot % slots_per_host_chunk_) * expert_slot_bytes_;
                            misses.push_back({eid, hptr});
                            ++moe_ram_hits_;
                        } else {
                            int hev = -1;
                            hslot = host_lru_->take_victim_lfu(epoch, 8, &hev);
                            uint8_t* hptr = (uint8_t*)host_chunks_[(size_t)(hslot / slots_per_host_chunk_)] +
                                            (size_t)(hslot % slots_per_host_chunk_) * expert_slot_bytes_;
                            host_lru_->assign(hslot, key);
                            host_lru_->pin(hslot, epoch);
                            cold_reqs.push_back({moe_layer_idx, eid, hptr});
                            misses.push_back({eid, hptr});
                        }
                    }
                }
                if (!cold_reqs.empty()) {
                    cold_pool_->read_batch(cold_reqs.data(), cold_reqs.size());
                    moe_nvme_reads_ += cold_reqs.size();
                }
                const size_t n_miss = misses.size();
                std::vector<Hy41BcsTransfer> xfers;
                xfers.reserve(kStreamRingHalf);
                auto submit_wave = [&](int half, size_t start, size_t cnt, bool wait_ccs) {
                    xfers.clear();
                    uint8_t* rbase = (uint8_t*)d_stream_ring_ + (size_t)(half * kStreamRingHalf) * expert_slot_bytes_;
                    for (size_t i = 0; i < cnt; ++i) {
                        xfers.push_back({rbase + i * expert_slot_bytes_, misses[start + i].host_ptr, expert_slot_bytes_});
                    }
                    bcs_ring_[half].submit_batch(l0_, xfers.data(), xfers.size(), wait_ccs);
                };
                if (n_miss > 0) {
                    const size_t w0 = std::min<size_t>(kStreamRingHalf, n_miss);
                    submit_wave(0, 0, w0, false);
                    size_t pos_m = 0;
                    int cur_half = 0;
                    while (pos_m < n_miss) {
                        const size_t cnt = std::min<size_t>(kStreamRingHalf, n_miss - pos_m);
                        const size_t next_pos = pos_m + cnt;
                        const int next_half = 1 - cur_half;
                        if (next_pos < n_miss) {
                            const size_t next_cnt = std::min<size_t>(kStreamRingHalf, n_miss - next_pos);
                            submit_wave(next_half, next_pos, next_cnt, pos_m > 0);
                        }
                        bcs_ring_[cur_half].wait_ccs(l0_);
                        uint8_t* rbase = (uint8_t*)d_stream_ring_ + (size_t)(cur_half * kStreamRingHalf) * expert_slot_bytes_;
                        for (size_t i = 0; i < cnt; ++i) {
                            launch_expert_prefill(rbase + i * expert_slot_bytes_, misses[pos_m + i].eid);
                        }
                        pos_m = next_pos;
                        cur_half = next_half;
                    }
                }
            } else {
                std::vector<int> vslots;
                prepare_layer_experts(moe_layer_idx, unique_eids, epoch, vslots, true);
                bcs_mover_.wait_ccs(l0_);
                for (size_t ui = 0; ui < unique_eids.size(); ++ui) {
                    launch_expert_prefill((uint8_t*)d_expert_slab_ + (size_t)vslots[ui] * expert_slot_bytes_, unique_eids[ui]);
                }
            }
        }
    }

    // 4. FP32 latent -> BF16 (+ CPU cold-expert sum if any) -> routed_up_proj -> add shared -> TP/EP AllReduce
    const auto tp_cfg = hy41_tp_prefill_config();
    const auto k_pack_i8 = static_cast<ze_kernel_handle_t>(tp_state_.k_pack_i8_g128_);
    const auto k_unpack_i8 = static_cast<ze_kernel_handle_t>(tp_state_.k_unpack_add_i8_g128_);
    bool overlapped = false;
    if (!have_cpu_acc && !skip_allreduce && tp_plan_.tp_size > 1 && tp_comm_ && M >= tp_cfg.min_overlap_rows) {
        const size_t lat_f32_row_b = static_cast<size_t>(latent) * sizeof(float);
        const size_t lat_bf16_row_b = static_cast<size_t>(latent) * sizeof(uint16_t);
        const size_t h_row_b = static_cast<size_t>(H) * sizeof(uint16_t);
        overlapped = tp_comm_->allreduce_prefill_overlap_l0(
            l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, H, tp_cfg,
            k_tp2_barrier_, k_add_bf16_, k_pack_i8, k_unpack_i8,
            [&](int r0, int nr) {
                const int nr_lat = nr * latent;
                const int nr_h = nr * H;
                void* acc_s = static_cast<uint8_t*>(d_moe_latent_acc_) + static_cast<size_t>(r0) * lat_f32_row_b;
                void* out_s = static_cast<uint8_t*>(d_moe_latent_out_) + static_cast<size_t>(r0) * lat_bf16_row_b;
                void* routed_s = static_cast<uint8_t*>(d_moe_routed_) + static_cast<size_t>(r0) * h_row_b;
                void* sub_s = static_cast<uint8_t*>(d_sub_out_) + static_cast<size_t>(r0) * h_row_b;
                l0_.launch(k_f32_to_bf16_, (uint32_t)((nr_lat + 127) / 128), 1, 1, 128, 1, 1,
                           acc_s, out_s, nr_lat);
                launch_linear(lw.routed_up_proj, out_s, routed_s, nr);
                l0_.launch(k_add_bf16_, (uint32_t)((nr_h + 127) / 128), 1, 1, 128, 1, 1,
                           sub_s, routed_s, sub_s, nr_h);
            },
            []() {});
    }
    if (!overlapped) {
        l0_.launch(k_f32_to_bf16_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_moe_latent_acc_, d_moe_latent_out_, lat_tot);
        if (have_cpu_acc) {
            l0_.launch(k_f32_to_bf16_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_moe_cpu_acc_, d_moe_expert_h_, lat_tot);
            l0_.launch(k_add_bf16_, (uint32_t)((lat_tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_moe_latent_out_, d_moe_expert_h_, d_moe_latent_out_, lat_tot);
        }
        launch_linear(lw.routed_up_proj, d_moe_latent_out_, d_moe_routed_, M);
        const int h_tot = M * H;
        l0_.launch(k_add_bf16_, (uint32_t)((h_tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_sub_out_, d_moe_routed_, d_sub_out_, h_tot);
        if (!skip_allreduce && tp_plan_.tp_size > 1 && tp_comm_) {
            tp_comm_->allreduce_prefill_l0(l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, H, tp_cfg,
                                           k_tp2_ar_p2p_, k_tp2_barrier_, k_add_bf16_, k_pack_i8, k_unpack_i8);
        }
    }
}

void Hy41Engine::run_layer(int layer_idx, int M, int start_pos, const int32_t* tok_ids, const int64_t* engram_rows,
                           bool pre_norm_ready, bool* out_next_pre_norm_ready, bool capture_dfly_idx) {
    if (out_next_pre_norm_ready) *out_next_pre_norm_ready = false;
    const auto& lw = layers_[(size_t)layer_idx];
    const auto& tsp = tp_plan_.layers[(size_t)layer_idx];
    const int H = cfg_.hidden_size;
    const bool engram_active = (!opt_.disable_engram && engram_store_ != nullptr);

    if (lw.engram_idx >= 0 && engram_active) {
        run_engram(layer_idx, M, tok_ids, engram_rows);
        pre_norm_ready = false;
    }

    static const bool no_bridge = env_flag_on("XE_HY41_NO_BRIDGE");
    static const bool force_fused_bridge = []() {
        const char* v = std::getenv("XE_HY41_BRIDGE_MODE");
        return v != nullptr && std::strcmp(v, "fused") == 0;
    }();
    const bool ihc_dims_ok = (H > 0 && H <= 4096 && (H & 7) == 0 && cfg_.hc_mult > 0 && cfg_.hc_mult <= 4);
    const int n_ihc_parts = std::min(32, std::max(1, ((cfg_.hc_mult * H) / 8 + 63) / 64));
    const bool can_split_bridge = !no_bridge && !force_fused_bridge && ihc_dims_ok &&
                                  k_post_norm_ihc_expand_ != nullptr &&
                                  k_ihc_dot_multiwg_ != nullptr &&
                                  k_ihc_reduce_collapse_rmsnorm_ != nullptr &&
                                  d_ihc_part_ != nullptr;
    const bool can_tp2_split = can_split_bridge && tp_plan_.tp_size > 1 && tp_comm_ &&
                               tp_comm_->p2p_enabled() && M <= kHy41TpSmallMaxRows &&
                               k_tp2_ar_post_expand_ != nullptr;
    const bool can_fused_bridge = !no_bridge && !can_split_bridge && ihc_dims_ok &&
                                  k_post_norm_ihc_bridge_ != nullptr && d_post_alt_ != nullptr;
    const bool can_tp2_fused = can_fused_bridge && tp_plan_.tp_size > 1 && tp_comm_ &&
                               tp_comm_->p2p_enabled() && M <= kHy41TpSmallMaxRows &&
                               k_tp2_ar_post_ihc_pre_ != nullptr;
    const bool skip_ar = can_tp2_split || can_tp2_fused;
    const int slot_stride = skip_ar ? static_cast<int>(tp_state_.slot_bytes / sizeof(uint16_t)) : 0;
    void* const null_ptr = nullptr;

    auto launch_ihc_collapse_norm = [&](const Hy41HcWeights& hc, void* pre_norm_w, void* norm_out) {
        if (can_split_bridge) {
            l0_.launch(k_ihc_dot_multiwg_, (uint32_t)n_ihc_parts, (uint32_t)M, 1, 64, 1, 1,
                       d_streams_, hc.fn, d_ihc_part_, H, cfg_.hc_mult, n_ihc_parts);
            l0_.launch(k_ihc_reduce_collapse_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_streams_, d_ihc_part_, hc.base, hc.scale, d_post_, null_ptr,
                       pre_norm_w, norm_out, H, cfg_.hc_mult, n_ihc_parts,
                       cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
            return;
        }
        if (k_ihc_dot_ && k_ihc_apply_) {
            l0_.launch(k_ihc_dot_, (uint32_t)(2 * cfg_.hc_mult), (uint32_t)M, 1, 128, 1, 1,
                       d_streams_, hc.fn, d_ihc_dots_, H, cfg_.hc_mult);
            l0_.launch(k_ihc_apply_, (uint32_t)((H + 127) / 128), (uint32_t)M, 1, 128, 1, 1,
                       d_streams_, d_ihc_dots_, hc.base, hc.scale, d_post_, d_collapsed_,
                       H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
        } else {
            l0_.launch(k_ihc_collapse_, (uint32_t)M, 1, 1, 128, 1, 1,
                       d_streams_, hc.fn, hc.base, hc.scale, d_post_, d_collapsed_,
                       H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
        }
        l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
                   d_collapsed_, pre_norm_w, norm_out, H, H, H, cfg_.rms_norm_eps);
    };

    // Attention sub-layer
    if (!pre_norm_ready) {
        launch_ihc_collapse_norm(lw.hc_attn, lw.input_layernorm, d_norm_);
    }

    run_attention(layer_idx, M, start_pos, /*skip_allreduce=*/skip_ar, capture_dfly_idx);

    // Bridge 1: (TP2 P2P AllReduce +) post_proj_norm + iHC expand + MLP iHC collapse + post_attention_layernorm
    if (can_tp2_split) {
        ++tp_state_.seq;
        l0_.launch(k_tp2_ar_post_expand_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_sub_out_, tp_state_.peer_bufs_dev, tp_state_.peer_flags_dev, tp_state_.sync_dev,
                   tp_plan_.tp_rank, slot_stride,
                   lw.post_proj_norm, d_post_, d_streams_,
                   H, cfg_.hc_mult, cfg_.rms_norm_eps);
        launch_ihc_collapse_norm(lw.hc_mlp, lw.post_attention_layernorm, d_norm_);
    } else if (can_split_bridge) {
        l0_.launch(k_post_norm_ihc_expand_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_sub_out_, lw.post_proj_norm, d_post_, d_streams_,
                   H, cfg_.hc_mult, cfg_.rms_norm_eps);
        launch_ihc_collapse_norm(lw.hc_mlp, lw.post_attention_layernorm, d_norm_);
    } else if (can_tp2_fused) {
        ++tp_state_.seq;
        l0_.launch(k_tp2_ar_post_ihc_pre_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_sub_out_, tp_state_.peer_bufs_dev, tp_state_.peer_flags_dev, tp_state_.sync_dev,
                   tp_plan_.tp_rank, slot_stride,
                   lw.post_proj_norm, d_post_, d_streams_,
                   lw.hc_mlp.fn, lw.hc_mlp.base, lw.hc_mlp.scale, d_post_alt_,
                   null_ptr, lw.post_attention_layernorm, d_norm_,
                   H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
        std::swap(d_post_, d_post_alt_);
    } else if (can_fused_bridge) {
        l0_.launch(k_post_norm_ihc_bridge_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_sub_out_, lw.post_proj_norm, d_post_, d_streams_,
                   lw.hc_mlp.fn, lw.hc_mlp.base, lw.hc_mlp.scale, d_post_alt_,
                   null_ptr, lw.post_attention_layernorm, d_norm_,
                   H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
        std::swap(d_post_, d_post_alt_);
    } else {
        l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
                   d_sub_out_, lw.post_proj_norm, d_sub_norm_, H, H, H, cfg_.rms_norm_eps);
        {
            const int tot = M * H;
            l0_.launch(k_ihc_expand_, (uint32_t)((tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_post_, d_sub_norm_, d_streams_, H, cfg_.hc_mult, M);
        }
        launch_ihc_collapse_norm(lw.hc_mlp, lw.post_attention_layernorm, d_norm_);
    }

    // MLP sub-layer
    static const bool no_silu_down_fuse = env_flag_on("XE_HY41_NO_SILU_DOWN_FUSE");
    if (!lw.is_moe) {
        launch_linear_pair(lw.dense_gate, lw.dense_up, d_norm_, d_dense_g_, d_dense_u_, M);
        const auto tp_cfg = hy41_tp_prefill_config();
        const auto k_pack_i8 = static_cast<ze_kernel_handle_t>(tp_state_.k_pack_i8_g128_);
        const auto k_unpack_i8 = static_cast<ze_kernel_handle_t>(tp_state_.k_unpack_add_i8_g128_);
        bool overlapped = false;
        if (!skip_ar && tp_plan_.tp_size > 1 && tp_comm_ && M >= tp_cfg.min_overlap_rows) {
            const size_t inter_bytes = static_cast<size_t>(tsp.dense_inter_local) * sizeof(uint16_t);
            const size_t h_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
            overlapped = tp_comm_->allreduce_prefill_overlap_l0(
                l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, H, tp_cfg,
                k_tp2_barrier_, k_add_bf16_, k_pack_i8, k_unpack_i8,
                [&](int r0, int nr) {
                    void* g_s = static_cast<uint8_t*>(d_dense_g_) + static_cast<size_t>(r0) * inter_bytes;
                    void* u_s = static_cast<uint8_t*>(d_dense_u_) + static_cast<size_t>(r0) * inter_bytes;
                    void* a_s = static_cast<uint8_t*>(d_dense_act_) + static_cast<size_t>(r0) * inter_bytes;
                    void* o_s = static_cast<uint8_t*>(d_sub_out_) + static_cast<size_t>(r0) * h_bytes;
                    if (no_silu_down_fuse || !lw.dense_down.exl3.valid() ||
                        !hy41_exl3_silu_down_linear(l0_, exl3_k_, exl3_scratch_, lw.dense_down.exl3,
                                                    g_s, u_s, o_s, nr)) {
                        const int tot = nr * tsp.dense_inter_local;
                        l0_.launch(k_swiglu_, (uint32_t)((tot + 127) / 128), 1, 1, 128, 1, 1,
                                   g_s, u_s, a_s, tot);
                        launch_linear(lw.dense_down, a_s, o_s, nr);
                    }
                },
                []() {});
        }
        if (!overlapped) {
            if (no_silu_down_fuse || !lw.dense_down.exl3.valid() ||
                !hy41_exl3_silu_down_linear(l0_, exl3_k_, exl3_scratch_, lw.dense_down.exl3,
                                            d_dense_g_, d_dense_u_, d_sub_out_, M)) {
                const int tot = M * tsp.dense_inter_local;
                l0_.launch(k_swiglu_, (uint32_t)((tot + 127) / 128), 1, 1, 128, 1, 1,
                           d_dense_g_, d_dense_u_, d_dense_act_, tot);
                launch_linear(lw.dense_down, d_dense_act_, d_sub_out_, M);
            }
            if (!skip_ar && tp_plan_.tp_size > 1 && tp_comm_) {
                tp_comm_->allreduce_prefill_l0(l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, M, H, tp_cfg,
                                               k_tp2_ar_p2p_, k_tp2_barrier_, k_add_bf16_, k_pack_i8, k_unpack_i8);
            }
        }
    } else {
        run_moe(layer_idx, M, /*skip_allreduce=*/skip_ar);
    }

    // Bridge 2: (TP2 P2P AllReduce +) post_mlp_norm + iHC expand (+ next layer Attn iHC collapse + input_layernorm!)
    const bool fuse_next = (out_next_pre_norm_ready != nullptr) &&
                           (layer_idx + 1 < layer_end_) &&
                           (layers_[(size_t)(layer_idx + 1)].engram_idx < 0 || !engram_active);

    if (can_tp2_split) {
        ++tp_state_.seq;
        l0_.launch(k_tp2_ar_post_expand_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_sub_out_, tp_state_.peer_bufs_dev, tp_state_.peer_flags_dev, tp_state_.sync_dev,
                   tp_plan_.tp_rank, slot_stride,
                   lw.post_mlp_norm, d_post_, d_streams_,
                   H, cfg_.hc_mult, cfg_.rms_norm_eps);
        if (fuse_next) {
            const auto& nlw = layers_[(size_t)(layer_idx + 1)];
            launch_ihc_collapse_norm(nlw.hc_attn, nlw.input_layernorm, d_norm_);
            *out_next_pre_norm_ready = true;
        }
    } else if (can_split_bridge) {
        l0_.launch(k_post_norm_ihc_expand_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_sub_out_, lw.post_mlp_norm, d_post_, d_streams_,
                   H, cfg_.hc_mult, cfg_.rms_norm_eps);
        if (fuse_next) {
            const auto& nlw = layers_[(size_t)(layer_idx + 1)];
            launch_ihc_collapse_norm(nlw.hc_attn, nlw.input_layernorm, d_norm_);
            *out_next_pre_norm_ready = true;
        }
    } else if (can_tp2_fused || can_fused_bridge) {
        void* next_fn = fuse_next ? layers_[(size_t)(layer_idx + 1)].hc_attn.fn : null_ptr;
        void* next_base = fuse_next ? layers_[(size_t)(layer_idx + 1)].hc_attn.base : null_ptr;
        void* next_scale = fuse_next ? layers_[(size_t)(layer_idx + 1)].hc_attn.scale : null_ptr;
        void* next_pre_w = fuse_next ? layers_[(size_t)(layer_idx + 1)].input_layernorm : null_ptr;
        void* next_post_out = fuse_next ? d_post_alt_ : null_ptr;
        void* next_x_out = fuse_next ? d_norm_ : null_ptr;
        if (can_tp2_fused) {
            ++tp_state_.seq;
            l0_.launch(k_tp2_ar_post_ihc_pre_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_sub_out_, tp_state_.peer_bufs_dev, tp_state_.peer_flags_dev, tp_state_.sync_dev,
                       tp_plan_.tp_rank, slot_stride,
                       lw.post_mlp_norm, d_post_, d_streams_,
                       next_fn, next_base, next_scale, next_post_out,
                       null_ptr, next_pre_w, next_x_out,
                       H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
        } else {
            l0_.launch(k_post_norm_ihc_bridge_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_sub_out_, lw.post_mlp_norm, d_post_, d_streams_,
                       next_fn, next_base, next_scale, next_post_out,
                       null_ptr, next_pre_w, next_x_out,
                       H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
        }
        if (fuse_next) {
            std::swap(d_post_, d_post_alt_);
            *out_next_pre_norm_ready = true;
        }
    } else {
        l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 128, 1, 1,
                   d_sub_out_, lw.post_mlp_norm, d_sub_norm_, H, H, H, cfg_.rms_norm_eps);
        {
            const int tot = M * H;
            l0_.launch(k_ihc_expand_, (uint32_t)((tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_post_, d_sub_norm_, d_streams_, H, cfg_.hc_mult, M);
        }
    }
}

int Hy41Engine::sample_from_logits(const SamplingParams& sp, Sampler& sampler, std::vector<float>* out_logits) {
    const int V = tp_plan_.local_vocab;
    if (out_logits) {
        out_logits->resize((size_t)V);
        l0_.d2h(out_logits->data(), d_logits_, (size_t)V * sizeof(float));
        l0_.sync();
        if (tp_plan_.tp_size > 1) return -1;
        return sampler.sample_one(out_logits->data(), V, sp);
    }

    const bool is_greedy = (sp.temperature <= 0.0f);
    if (is_greedy && !sp.has_penalties() && sp.suppressed_token_id < 0) {
        if (tp_plan_.tp_size > 1) {
            const int n_wg = (V + 255) / 256;
            l0_.launch(k_topk_s1_, (uint32_t)n_wg, 1, 1, 256, 1, 1,
                       d_logits_, d_topk_val_, d_topk_idx_, V, 1, n_wg);
            l0_.launch(k_topk_s2_, 1, 1, 1, 256, 1, 1,
                       d_topk_val_, d_topk_idx_, d_wg_max_val_, d_wg_max_idx_, n_wg, 1, V);
            float local_val = -std::numeric_limits<float>::infinity();
            int32_t local_tok = 0;
            l0_.d2h(&local_val, d_wg_max_val_, sizeof(float));
            l0_.d2h(&local_tok, d_wg_max_idx_, sizeof(int32_t));
            l0_.sync();
            return tp_comm_->gather_argmax(tp_plan_.tp_rank, local_val, tp_plan_.vocab_offset + local_tok);
        }
        const int n_wg = (V + 1023) / 1024;
        l0_.launch(k_argmax_s1_, (uint32_t)n_wg, 1, 1, 256, 1, 1,
                   d_logits_, d_wg_max_val_, d_wg_max_idx_, V, n_wg);
        l0_.launch(k_argmax_s2_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, n_wg);
        int32_t local_tok = 0;
        l0_.d2h(&local_tok, d_out_tok_, sizeof(int32_t));
        l0_.sync();
        return local_tok;
    }

    // Exact GPU top-64 + logit-mass path matching verify_hy41_dfly_from_top64_mass bit-for-bit on 1x and TP=2.
    const bool use_topk = !is_greedy && sp.uses_gpu_topk() && sp.suppressed_token_id < 0;
    const bool use_nucleus = !is_greedy && !use_topk && Sampler::nucleus_from_topk_ok(sp);
    if (use_topk || use_nucleus) {
        GpuTop64Mass gm{};
        compute_top64_mass_rows(1, sp.temperature, &gm);
        if (tp_plan_.tp_size == 1) {
            if (use_topk) {
                if (!gm.row_has_nan) {
                    return sampler.sample_from_topk(gm.val, gm.idx, GpuTop64Mass::K, sp);
                }
            } else {
                int tok = 0;
                if (sampler.sample_nucleus_from_topk(gm, V, sp, tok)) return tok;
            }
        } else {
            GpuTop64Mass s0{}, s1{};
            int v0 = 0, v1 = 0;
            tp_comm_->gather_top64_mass(tp_plan_.tp_rank, gm, V, s0, v0, s1, v1);
            if (use_topk) {
                if (!s0.row_has_nan && !s1.row_has_nan) {
                    constexpr int K = GpuTop64Mass::K;
                    struct Cand { float v; int id; };
                    std::array<Cand, 2 * K> merged{};
                    int n = 0;
                    for (int i = 0; i < K; ++i) {
                        if (std::isfinite(s0.val[i])) merged[(size_t)n++] = {s0.val[i], s0.idx[i]};
                    }
                    for (int i = 0; i < K; ++i) {
                        if (std::isfinite(s1.val[i])) merged[(size_t)n++] = {s1.val[i], s1.idx[i]};
                    }
                    std::sort(merged.begin(), merged.begin() + n, [](const Cand& a, const Cand& b) {
                        return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
                    });
                    const int m = std::min(K, n);
                    std::array<float, K> mv{};
                    std::array<int, K> mi{};
                    for (int i = 0; i < m; ++i) {
                        mv[(size_t)i] = merged[(size_t)i].v;
                        mi[(size_t)i] = merged[(size_t)i].id;
                    }
                    if (m > 0) {
                        return sampler.sample_from_topk(mv.data(), mi.data(), m, sp);
                    }
                }
            } else {
                int tok = 0;
                if (sampler.sample_nucleus_from_tp2_topk(s0, v0, s1, v1, sp, tok)) return tok;
            }
        }
    }

    // Exact full-vocab fallback (identical to verify_hy41_dfly_from_top64_mass uncertified fallback).
    std::vector<float> logits((size_t)V);
    l0_.d2h(logits.data(), d_logits_, (size_t)V * sizeof(float));
    l0_.sync();
    if (tp_plan_.tp_size > 1) {
        std::vector<float> full_logits;
        tp_comm_->gather_full_logits(tp_plan_.tp_rank, logits.data(), V, full_logits);
        return sampler.sample_one(full_logits.data(), (int)full_logits.size(), sp);
    }
    return sampler.sample_one(logits.data(), V, sp);
}

bool Hy41Engine::can_use_target_graph(int M, int cur_pos, bool sample_last) const noexcept {
    (void)sample_last;
    if (!target_graph_.enabled()) return false;
    if (!is_first_stage() || !is_last_stage()) return false;
    if (M <= 0 || M > 16 || M > kHy41MaxVerifyK) return false;
    if (M * cfg_.num_experts_per_tok > 256) return false;
    if (embed_tokens_ == nullptr) return false;
    if (!opt_.disable_engram && engram_store_ != nullptr) {
        if (h_engram_mask_pinned_ == nullptr) return false;
        for (size_t el = 0; el < cfg_.engram_layer_indices.size() && el < 4; ++el) {
            if (h_engram_pinned_layers_[el] == nullptr) return false;
        }
    }
    if (cur_pos + M > cfg_.index_topk) return false;
    if (tp_plan_.tp_size > 1 && (!tp_comm_ || !tp_comm_->p2p_enabled())) return false;
    if (env_flag_on("XE_HY41_PROFILE")) return false;
    // Require Wave-3A split bridge (zero d_post_ swap) or no bridge; Wave-2 fused bridge swaps d_post_ 83x (odd).
    const char* bmode = std::getenv("XE_HY41_BRIDGE_MODE");
    const bool forced_fused = (bmode != nullptr && std::strcmp(bmode, "fused") == 0);
    if (forced_fused && !env_flag_on("XE_HY41_NO_BRIDGE")) return false;
    if (!k_kv_norm_rope_store_dynpos_ || !k_mla_absorb_q_rope_t_dynpos_ ||
        !k_rmsnorm_at_pos_ || !k_mla_attn_g8_single_dynpos_ || !k_mla_attn_g8_split_dynpos_) {
        return false;
    }
    if (!(cfg_.kv_lora_rank == 512 && cfg_.qk_rope_head_dim == 64)) return false;
    // Require 100% VRAM-resident EXL3 MoE with zero host syncs (symmetric across TP ranks).
    if (!opt_.moe_hot_profile.empty()) return false;
    if (exl3_slab_active_) {
        if (host_lru_ != nullptr || k_exl3_plan_slab_small_ == nullptr) return false;
    } else if (exl3_moe_active_) {
        if (M > kHy41Exl3MaxSmallM) return false;
        for (int L = layer_start_; L < layer_end_; ++L) {
            if (layers_[(size_t)L].is_moe && !layers_[(size_t)L].exl3_moe.valid()) return false;
        }
    } else {
        return false;
    }
    return true;
}

int Hy41Engine::run_stage_chunk(const int32_t* cur_toks, const uint16_t* in_streams_host,
                                uint16_t* out_streams_host, int chunk, int cur_pos, bool sample_last,
                                const SamplingParams& sp, Sampler& sampler, std::vector<float>* out_logits) {
    const int H = cfg_.hidden_size;
    const size_t stream_bytes = (size_t)chunk * (size_t)cfg_.hc_mult * (size_t)H * sizeof(uint16_t);

    if (can_use_target_graph(chunk, cur_pos, sample_last)) {
        prepare_engram_for_graph(cur_toks, chunk, cur_pos);
        Hy41StepMeta* meta = target_graph_.meta();
        const int kv_len = cur_pos + chunk;
        const int n_splits = hy41_mla_splits(kv_len, cfg_.index_topk, /*is_swa=*/false);
        meta->pos = cur_pos;
        meta->kv_len = kv_len;
        meta->n_splits = n_splits;
        meta->commit_row = chunk - 1;
        std::memcpy(meta->tok_ids, cur_toks, (size_t)chunk * sizeof(int32_t));

        Hy41StepGraphKey key;
        key.M = chunk;
        key.kv_bucket = hy41_kv_bucket(kv_len, cfg_.index_topk);
        key.n_splits = n_splits;
        key.lm_head = sample_last;
        key.verify = false;
        key.all_vram = true;
        key.layout_gen = target_graph_.layout_gen();

        Hy41TpGraphCoordinator local_coord(tp_comm_);
        Hy41TpGraphCoordinator& coord = tp_graph_coord_ ? *tp_graph_coord_ : local_coord;
        coord.record_and_replay(
            target_graph_, key, tp_plan_.tp_size,
            [&] {
                struct RecordGuard {
                    bool& flag;
                    explicit RecordGuard(bool& f) : flag(f) { flag = true; }
                    ~RecordGuard() { flag = false; }
                } rg(graph_recording_);
                const int emb_tot = chunk * H;
                l0_.launch(k_embed_, (uint32_t)((emb_tot + 127) / 128), 1, 1, 128, 1, 1,
                           static_cast<void*>(meta->tok_ids), embed_tokens_, d_streams_, H, cfg_.hc_mult, chunk);
                bool pre_norm_ready = false;
                for (int L = layer_start_; L < layer_end_; ++L) {
                    bool next_ready = false;
                    run_layer(L, chunk, cur_pos, cur_toks, h_engram_rows_.data(), pre_norm_ready, &next_ready);
                    pre_norm_ready = next_ready;
                }
                if (sample_last) {
                    void* last_streams = (uint16_t*)d_streams_ + (size_t)(chunk - 1) * (size_t)cfg_.hc_mult * (size_t)H;
                    l0_.launch(k_ihc_head_, 1, 1, 1, 128, 1, 1,
                               last_streams, hc_head_.fn, hc_head_.base, hc_head_.scale, d_collapsed_,
                               H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps);
                    l0_.launch(k_rmsnorm_, 1, 1, 1, 128, 1, 1,
                               d_collapsed_, final_norm_, d_norm_, H, H, H, cfg_.rms_norm_eps);
                    if (dfly_) {
                        l0_.d2d(d_last_hidden_, d_norm_, (size_t)H * sizeof(uint16_t));
                    }
                    launch_lm_head(d_norm_, d_logits_, 1);
                }
            },
            /*sync_imm_first=*/true, /*sync_after_submit=*/true);

        pos_ = cur_pos + chunk;
        if (sample_last) {
            return sample_from_logits(sp, sampler, out_logits);
        }
        return -1;
    }

    engram_prefetch_active_ = false;
    engram_chunk_id_ = 0;
    const bool external_engram = (external_engram_chunk_id_ > 0);
    if (!opt_.disable_engram && engram_store_) {
        if (external_engram) {
            engram_chunk_id_ = external_engram_chunk_id_;
            engram_prefetch_active_ = (engram_prefetch_ != nullptr);
        } else if (engram_prefetch_) {
            engram_chunk_id_ = start_shared_engram_chunk(cur_toks, chunk, cur_pos);
            engram_prefetch_active_ = (engram_chunk_id_ > 0);
        } else {
            engram_hash_.hash(cur_toks, chunk, cur_pos, h_engram_rows_);
        }
    }

    if (is_first_stage()) {
        int32_t* h_ptr = (int32_t*)h_tok_ids_ + cur_pos;
        int32_t* d_ptr = (int32_t*)d_tok_ids_ + cur_pos;
        std::memcpy(h_ptr, cur_toks, (size_t)chunk * sizeof(int32_t));
        l0_.h2d(d_ptr, h_ptr, (size_t)chunk * sizeof(int32_t));
        if (embed_tokens_) {
            const int emb_tot = chunk * H;
            l0_.launch(k_embed_, (uint32_t)((emb_tot + 127) / 128), 1, 1, 128, 1, 1,
                       d_ptr, embed_tokens_, d_streams_, H, cfg_.hc_mult, chunk);
        } else {
            uint16_t* dst = static_cast<uint16_t*>(h_embed_stage_);
            for (int r = 0; r < chunk; ++r) {
                const int tid = std::clamp(cur_toks[r], 0, cfg_.vocab_size - 1);
                const uint16_t* src = h_embed_tokens_.data() + (size_t)tid * (size_t)H;
                for (int s = 0; s < cfg_.hc_mult; ++s) {
                    std::memcpy(dst + ((size_t)r * (size_t)cfg_.hc_mult + (size_t)s) * (size_t)H,
                                src, (size_t)H * sizeof(uint16_t));
                }
            }
            l0_.h2d(d_streams_, dst, (size_t)chunk * (size_t)cfg_.hc_mult * (size_t)H * sizeof(uint16_t));
        }
    } else {
        l0_.h2d(d_streams_, in_streams_host, stream_bytes);
        l0_.sync();
    }

    static const bool prof_on = env_flag_on("XE_HY41_PROFILE");
    static const bool ts_prefill_on = env_flag_on("XE_HY41_TS_PREFILL");
    const bool ts_on = l0_.ts_enabled_ && tp_plan_.tp_rank == 0 && (chunk <= 16 || ts_prefill_on);
    if (ts_on) l0_.ts_begin();
    const auto ts_t0 = std::chrono::steady_clock::now();
    double t_attn_ms = 0.0, t_moe_ms = 0.0, t_other_ms = 0.0;
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const bool capture_dfly_idx = (sample_last || chunk <= 16);
    bool pre_norm_ready = false;
    for (int L = layer_start_; L < layer_end_; ++L) {
        if (!prof_on || chunk != 1) {
            bool next_ready = false;
            run_layer(L, chunk, cur_pos, cur_toks, h_engram_rows_.data(), pre_norm_ready, &next_ready, capture_dfly_idx);
            pre_norm_ready = next_ready;
        } else {
            pre_norm_ready = false;
            const auto& lw = layers_[(size_t)L];
            const auto& tsp = tp_plan_.layers[(size_t)L];
            const int H2 = cfg_.hidden_size;
            auto prof_ihc = [&](const Hy41HcWeights& hc) {
                if (k_ihc_dot_ && k_ihc_apply_) {
                    l0_.launch(k_ihc_dot_, (uint32_t)(2 * cfg_.hc_mult), (uint32_t)chunk, 1, 128, 1, 1,
                               d_streams_, hc.fn, d_ihc_dots_, H2, cfg_.hc_mult);
                    l0_.launch(k_ihc_apply_, (uint32_t)((H2 + 127) / 128), (uint32_t)chunk, 1, 128, 1, 1,
                               d_streams_, d_ihc_dots_, hc.base, hc.scale, d_post_, d_collapsed_,
                               H2, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
                } else {
                    l0_.launch(k_ihc_collapse_, (uint32_t)chunk, 1, 1, 128, 1, 1,
                               d_streams_, hc.fn, hc.base, hc.scale, d_post_, d_collapsed_,
                               H2, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps, cfg_.hc_magnitude);
                }
            };
            double t0 = now_ms();
            if (lw.engram_idx >= 0 && !opt_.disable_engram) run_engram(L, chunk, cur_toks, h_engram_rows_.data());
            prof_ihc(lw.hc_attn);
            l0_.launch(k_rmsnorm_, (uint32_t)chunk, 1, 1, 128, 1, 1,
                       d_collapsed_, lw.input_layernorm, d_norm_, H2, H2, H2, cfg_.rms_norm_eps);
            l0_.sync();
            double t1 = now_ms();
            run_attention(L, chunk, cur_pos);
            l0_.sync();
            double t2 = now_ms();
            l0_.launch(k_rmsnorm_, (uint32_t)chunk, 1, 1, 128, 1, 1,
                       d_sub_out_, lw.post_proj_norm, d_sub_norm_, H2, H2, H2, cfg_.rms_norm_eps);
            l0_.launch(k_ihc_expand_, (uint32_t)((chunk * H2 + 127) / 128), 1, 1, 128, 1, 1,
                       d_post_, d_sub_norm_, d_streams_, H2, cfg_.hc_mult, chunk);
            prof_ihc(lw.hc_mlp);
            l0_.launch(k_rmsnorm_, (uint32_t)chunk, 1, 1, 128, 1, 1,
                       d_collapsed_, lw.post_attention_layernorm, d_norm_, H2, H2, H2, cfg_.rms_norm_eps);
            l0_.sync();
            double t3 = now_ms();
            if (!lw.is_moe) {
                launch_linear_pair(lw.dense_gate, lw.dense_up, d_norm_, d_dense_g_, d_dense_u_, chunk);
                const int tot = chunk * tsp.dense_inter_local;
                l0_.launch(k_swiglu_, (uint32_t)((tot + 127) / 128), 1, 1, 128, 1, 1,
                           d_dense_g_, d_dense_u_, d_dense_act_, tot);
                launch_linear(lw.dense_down, d_dense_act_, d_sub_out_, chunk);
                if (tp_plan_.tp_size > 1 && tp_comm_) {
                    tp_comm_->allreduce_bf16_l0(l0_, tp_plan_.tp_rank, tp_state_, d_sub_out_, chunk, H2,
                                                k_tp2_ar_p2p_, k_tp2_barrier_, k_add_bf16_);
                }
            } else {
                run_moe(L, chunk);
            }
            l0_.sync();
            double t4 = now_ms();
            l0_.launch(k_rmsnorm_, (uint32_t)chunk, 1, 1, 128, 1, 1,
                       d_sub_out_, lw.post_mlp_norm, d_sub_norm_, H2, H2, H2, cfg_.rms_norm_eps);
            l0_.launch(k_ihc_expand_, (uint32_t)((chunk * H2 + 127) / 128), 1, 1, 128, 1, 1,
                       d_post_, d_sub_norm_, d_streams_, H2, cfg_.hc_mult, chunk);
            l0_.sync();
            double t5 = now_ms();
            t_other_ms += (t1 - t0) + (t3 - t2) + (t5 - t4);
            t_attn_ms += (t2 - t1);
            t_moe_ms += (t4 - t3);
        }
    }
    if (prof_on && tp_plan_.tp_rank == 0) {
        std::fprintf(stderr, "[Hy4.1-PROF] pos=%d M=%d attn=%.2fms moe=%.2fms ihc/norm/engram=%.2fms total=%.2fms\n",
                     cur_pos, chunk, t_attn_ms, t_moe_ms, t_other_ms, t_attn_ms + t_moe_ms + t_other_ms);
    }
    if (ts_on) {
        l0_.sync();
        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
        l0_.ts_dump(chunk > 1 ? "hy41_prefill" : "hy41_decode", wms);
    }
    if (!external_engram && engram_prefetch_active_ && engram_prefetch_) {
        engram_prefetch_->drain();
    }
    engram_prefetch_active_ = false;
    engram_chunk_id_ = 0;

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
        if (dfly_) {
            l0_.d2d(d_last_hidden_, d_norm_, (size_t)H * sizeof(uint16_t));
        }
        launch_lm_head(d_norm_, d_logits_, 1);
        return sample_from_logits(sp, sampler, out_logits);
    }
    return -1;
}

std::vector<int32_t> Hy41Engine::propose_dfly(int32_t anchor_tok) {
    if (!dfly_ || !dfly_->ready()) return {};
    const auto& kv_layers = dfly_->target_kv_layers();
    std::vector<void*> kv_ptrs;
    kv_ptrs.reserve(kv_layers.size());
    std::vector<const int32_t*> idx_ptrs;
    std::vector<int> idx_lens;
    bool have_idx = false;
    for (int L : kv_layers) {
        kv_ptrs.push_back(layers_.at((size_t)L).kv_cache);
        const int idx_len = (pos_ > cfg_.index_topk && h_last_dsa_idx_len_ && L >= 0 && L < cfg_.num_hidden_layers)
                                ? h_last_dsa_idx_len_[L]
                                : 0;
        if (idx_len > 0 && h_last_dsa_idx_row_) {
            idx_ptrs.push_back(h_last_dsa_idx_row_ + (size_t)L * (size_t)cfg_.index_topk);
            idx_lens.push_back(idx_len);
            have_idx = true;
        } else {
            idx_ptrs.push_back(nullptr);
            idx_lens.push_back(0);
        }
    }
    if (!have_idx) {
        idx_ptrs.clear();
        idx_lens.clear();
    }
    return dfly_->propose(anchor_tok, d_last_hidden_, kv_ptrs, pos_, idx_ptrs, idx_lens);
}

void Hy41Engine::verify_block_forward(const int32_t* block_tokens, int K) {
    if (K <= 0 || K > kHy41MaxVerifyK || pos_ + K > max_seq_) {
        throw std::runtime_error("hy_v4_flash: verify_block invalid K or exceeds max_seq");
    }
    const int H = cfg_.hidden_size;
    const int cur_pos = pos_;

    if (can_use_target_graph(K, cur_pos, /*sample_last=*/true)) {
        prepare_engram_for_graph(block_tokens, K, cur_pos);
        Hy41StepMeta* meta = target_graph_.meta();
        const int kv_len = cur_pos + K;
        const int n_splits = hy41_mla_splits(kv_len, cfg_.index_topk, /*is_swa=*/false);
        meta->pos = cur_pos;
        meta->kv_len = kv_len;
        meta->n_splits = n_splits;
        meta->commit_row = K - 1;
        std::memcpy(meta->tok_ids, block_tokens, (size_t)K * sizeof(int32_t));

        Hy41StepGraphKey key;
        key.M = K;
        key.kv_bucket = hy41_kv_bucket(kv_len, cfg_.index_topk);
        key.n_splits = n_splits;
        key.lm_head = true;
        key.verify = true;
        key.all_vram = true;
        key.layout_gen = target_graph_.layout_gen();

        Hy41TpGraphCoordinator local_coord(tp_comm_);
        Hy41TpGraphCoordinator& coord = tp_graph_coord_ ? *tp_graph_coord_ : local_coord;
        coord.record_and_replay(
            target_graph_, key, tp_plan_.tp_size,
            [&] {
                struct RecordGuard {
                    bool& flag;
                    explicit RecordGuard(bool& f) : flag(f) { flag = true; }
                    ~RecordGuard() { flag = false; }
                } rg(graph_recording_);
                const int emb_tot = K * H;
                l0_.launch(k_embed_, (uint32_t)((emb_tot + 127) / 128), 1, 1, 128, 1, 1,
                           static_cast<void*>(meta->tok_ids), embed_tokens_, d_streams_, H, cfg_.hc_mult, K);
                bool pre_norm_ready = false;
                for (int L = layer_start_; L < layer_end_; ++L) {
                    bool next_ready = false;
                    run_layer(L, K, cur_pos, block_tokens, h_engram_rows_.data(), pre_norm_ready, &next_ready);
                    pre_norm_ready = next_ready;
                }
                l0_.launch(k_ihc_head_, (uint32_t)K, 1, 1, 128, 1, 1,
                           d_streams_, hc_head_.fn, hc_head_.base, hc_head_.scale, d_collapsed_,
                           H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps);
                l0_.launch(k_rmsnorm_, (uint32_t)K, 1, 1, 128, 1, 1,
                           d_collapsed_, final_norm_, d_norm_, H, H, H, cfg_.rms_norm_eps);
                launch_lm_head(d_norm_, d_logits_, K);
            },
            /*sync_imm_first=*/true, /*sync_after_submit=*/true);

        pos_ = cur_pos + K;
        return;
    }

    const bool ts_on = l0_.ts_enabled_ && tp_plan_.tp_rank == 0;
    if (ts_on) l0_.ts_begin();
    const auto ts_t0 = std::chrono::steady_clock::now();

    engram_prefetch_active_ = false;
    engram_chunk_id_ = 0;
    const bool external_engram = (external_engram_chunk_id_ > 0);
    if (!opt_.disable_engram && engram_store_) {
        if (external_engram) {
            engram_chunk_id_ = external_engram_chunk_id_;
            engram_prefetch_active_ = (engram_prefetch_ != nullptr);
        } else if (engram_prefetch_) {
            engram_chunk_id_ = start_shared_engram_chunk(block_tokens, K, cur_pos);
            engram_prefetch_active_ = (engram_chunk_id_ > 0);
        } else {
            engram_hash_.hash(block_tokens, K, cur_pos, h_engram_rows_);
        }
    }

    int32_t* h_ptr = (int32_t*)h_tok_ids_ + cur_pos;
    int32_t* d_ptr = (int32_t*)d_tok_ids_ + cur_pos;
    std::memcpy(h_ptr, block_tokens, (size_t)K * sizeof(int32_t));
    l0_.h2d(d_ptr, h_ptr, (size_t)K * sizeof(int32_t));
    if (embed_tokens_) {
        const int emb_tot = K * H;
        l0_.launch(k_embed_, (uint32_t)((emb_tot + 127) / 128), 1, 1, 128, 1, 1,
                   d_ptr, embed_tokens_, d_streams_, H, cfg_.hc_mult, K);
    } else {
        uint16_t* dst = static_cast<uint16_t*>(h_embed_stage_);
        for (int r = 0; r < K; ++r) {
            const int tid = std::clamp(block_tokens[r], 0, cfg_.vocab_size - 1);
            const uint16_t* src = h_embed_tokens_.data() + (size_t)tid * (size_t)H;
            for (int s = 0; s < cfg_.hc_mult; ++s) {
                std::memcpy(dst + ((size_t)r * (size_t)cfg_.hc_mult + (size_t)s) * (size_t)H,
                            src, (size_t)H * sizeof(uint16_t));
            }
        }
        l0_.h2d(d_streams_, dst, (size_t)K * (size_t)cfg_.hc_mult * (size_t)H * sizeof(uint16_t));
    }

    bool pre_norm_ready = false;
    for (int L = layer_start_; L < layer_end_; ++L) {
        bool next_ready = false;
        run_layer(L, K, cur_pos, block_tokens, h_engram_rows_.data(), pre_norm_ready, &next_ready);
        pre_norm_ready = next_ready;
    }
    if (!external_engram && engram_prefetch_active_ && engram_prefetch_) {
        engram_prefetch_->drain();
    }
    engram_prefetch_active_ = false;
    engram_chunk_id_ = 0;

    l0_.launch(k_ihc_head_, (uint32_t)K, 1, 1, 128, 1, 1,
               d_streams_, hc_head_.fn, hc_head_.base, hc_head_.scale, d_collapsed_,
               H, cfg_.hc_mult, cfg_.rms_norm_eps, cfg_.hc_eps);
    l0_.launch(k_rmsnorm_, (uint32_t)K, 1, 1, 128, 1, 1,
               d_collapsed_, final_norm_, d_norm_, H, H, H, cfg_.rms_norm_eps);
    launch_lm_head(d_norm_, d_logits_, K);
    if (ts_on) {
        l0_.sync();
        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
        l0_.ts_dump("hy41_dfly_verify", wms);
    }
    pos_ = cur_pos + K;
}

void Hy41Engine::verify_block(const int32_t* block_tokens, int K, std::vector<float>& out_local_logits) {
    verify_block_forward(block_tokens, K);
    const size_t n_floats = (size_t)K * (size_t)tp_plan_.local_vocab;
    out_local_logits.resize(n_floats);
    l0_.d2h(out_local_logits.data(), d_logits_, n_floats * sizeof(float));
    l0_.sync();
}

void Hy41Engine::verify_block_argmax(const int32_t* block_tokens, int K, float* out_vals, int32_t* out_global_ids) {
    verify_block_forward(block_tokens, K);
    const int V = tp_plan_.local_vocab;
    if (dfly_ && dfly_->ready()) {
        dfly_->argmax_rows_gpu(d_logits_, K, V, tp_plan_.vocab_offset, out_vals, out_global_ids);
        return;
    }
    const int n_wg = (V + 255) / 256;
    for (int r = 0; r < K; ++r) {
        void* row_logits = (float*)d_logits_ + (size_t)r * (size_t)V;
        void* dst_val = (float*)d_wg_max_val_ + (size_t)r;
        void* dst_idx = (int32_t*)d_wg_max_idx_ + (size_t)r;
        l0_.launch(k_topk_s1_, (uint32_t)n_wg, 1, 1, 256, 1, 1,
                   row_logits, d_topk_val_, d_topk_idx_, V, 1, n_wg);
        l0_.launch(k_topk_s2_, 1, 1, 1, 256, 1, 1,
                   d_topk_val_, d_topk_idx_, dst_val, dst_idx, n_wg, 1, V);
    }
    l0_.d2h(out_vals, d_wg_max_val_, (size_t)K * sizeof(float));
    l0_.d2h(out_global_ids, d_wg_max_idx_, (size_t)K * sizeof(int32_t));
    l0_.sync();
    for (int r = 0; r < K; ++r) {
        out_global_ids[r] += tp_plan_.vocab_offset;
    }
}

Hy41DflyVerifyResult Hy41Engine::verify_block_greedy_gpu(const int32_t* block_tokens, int K,
                                                         int emitted_so_far, int max_tokens,
                                                         bool stop_on_eos, const std::set<int>& eos_ids) {
    if (dfly_ && dfly_->ready() && tp_plan_.tp_size == 1) {
        verify_block_forward(block_tokens, K);
        return dfly_->verify_greedy_gpu(d_logits_, block_tokens + 1, K - 1,
                                        emitted_so_far, max_tokens, stop_on_eos, eos_ids);
    }
    std::array<float, kHy41MaxVerifyK> vals{};
    std::array<int32_t, kHy41MaxVerifyK> ids{};
    verify_block_argmax(block_tokens, K, vals.data(), ids.data());
    return verify_hy41_dfly_from_preds(block_tokens + 1, K - 1, ids.data(),
                                       emitted_so_far, max_tokens, stop_on_eos, eos_ids);
}

void Hy41Engine::compute_top64_mass_rows(int n_rows, float temperature, GpuTop64Mass* out_rows) {
    if (n_rows <= 0 || n_rows > kHy41MaxVerifyK) {
        throw std::runtime_error("hy_v4_flash: compute_top64_mass_rows invalid n_rows");
    }
    constexpr int TK = GpuTop64Mass::K;
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    const int V = tp_plan_.local_vocab;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)n_rows, 1u, 256u, 1u, 1u,
               d_logits_, d_topk_val_, d_topk_idx_, V, TK, num_wg);
    l0_.launch(k_topk_s2_, 1u, (uint32_t)n_rows, 1u, 256u, 1u, 1u,
               d_topk_val_, d_topk_idx_, d_wg_max_val_, d_wg_max_idx_, num_wg * TK, TK, V);
    const bool want_mass = (temperature > 0.0f);
    if (want_mass) {
        for (int r = 0; r < n_rows; ++r) {
            void* logits_row = static_cast<float*>(d_logits_) + (size_t)r * (size_t)V;
            void* top_row = static_cast<float*>(d_wg_max_val_) + (size_t)r * TK;
            void* mpart_row = static_cast<float*>(d_mass_part_) + (size_t)r * (size_t)(2 * num_wg);
            void* mass_row = static_cast<float*>(d_mass_out_) + (size_t)r * 2;
            l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
                       logits_row, top_row, mpart_row, V, temperature);
            l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
                       mpart_row, mass_row, num_wg);
        }
    }
    std::array<float, kHy41MaxVerifyK * TK> vals{};
    std::array<int32_t, kHy41MaxVerifyK * TK> idxs{};
    std::array<float, kHy41MaxVerifyK * 2> mass{};
    l0_.d2h(vals.data(), d_wg_max_val_, (size_t)n_rows * TK * sizeof(float));
    l0_.d2h(idxs.data(), d_wg_max_idx_, (size_t)n_rows * TK * sizeof(int32_t));
    if (want_mass) {
        l0_.d2h(mass.data(), d_mass_out_, (size_t)n_rows * 2 * sizeof(float));
    }
    l0_.sync();
    for (int r = 0; r < n_rows; ++r) {
        GpuTop64Mass& dst = out_rows[r];
        for (int i = 0; i < TK; ++i) {
            dst.val[i] = vals[(size_t)r * TK + (size_t)i];
            dst.idx[i] = idxs[(size_t)r * TK + (size_t)i] + tp_plan_.vocab_offset;
        }
        dst.mass = want_mass ? mass[(size_t)r * 2] : 0.0f;
        dst.row_has_nan = want_mass ? (mass[(size_t)r * 2 + 1] != 0.0f) : false;
    }
}

void Hy41Engine::verify_block_top64_mass(const int32_t* block_tokens, int K, float temperature, GpuTop64Mass* out_rows) {
    verify_block_forward(block_tokens, K);
    compute_top64_mass_rows(K, temperature, out_rows);
}

void Hy41Engine::read_logits_row(int row, std::vector<float>& out_local_logits) {
    if (row < 0 || row >= kHy41MaxVerifyK) {
        throw std::runtime_error("hy_v4_flash: read_logits_row invalid row");
    }
    const int V = tp_plan_.local_vocab;
    out_local_logits.resize((size_t)V);
    void* src = static_cast<float*>(d_logits_) + (size_t)row * (size_t)V;
    l0_.d2h(out_local_logits.data(), src, (size_t)V * sizeof(float));
    l0_.sync();
}

Hy41DflyVerifyResult Hy41Engine::verify_block_sampled_gpu(const int32_t* block_tokens, int K,
                                                          const SamplingParams& sp, Sampler& sampler,
                                                          int emitted_so_far, int max_tokens,
                                                          bool stop_on_eos, const std::set<int>& eos_ids) {
    if (K <= 0 || K > kHy41MaxVerifyK) {
        throw std::runtime_error("hy_v4_flash: verify_block_sampled_gpu invalid K");
    }
    std::array<GpuTop64Mass, kHy41MaxVerifyK> rows{};
    verify_block_top64_mass(block_tokens, K, sp.temperature, rows.data());
    auto fetch_row = [&](int r, std::vector<float>& out_row) {
        read_logits_row(r, out_row);
    };
    return verify_hy41_dfly_from_top64_mass(
        block_tokens + 1, K - 1, rows.data(), tp_plan_.local_vocab, nullptr, 0,
        sp, sampler, fetch_row, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
}

void Hy41Engine::rollback_to(int new_pos, int commit_row_idx) {
    pos_ = new_pos;
    engram_hash_.truncate_history(new_pos);
    for (auto& lw : layers_) {
        if (!lw.is_swa) lw.indexer.pooled_groups = std::min(lw.indexer.pooled_groups, new_pos / cfg_.index_kpool);
    }
    if (dfly_ && commit_row_idx >= 0) {
        const int H = cfg_.hidden_size;
        void* src = (uint16_t*)d_norm_ + (size_t)commit_row_idx * (size_t)H;
        l0_.d2d(d_last_hidden_, src, (size_t)H * sizeof(uint16_t));
    }
}

int Hy41Engine::prefill(const int32_t* tokens, int n, const SamplingParams& sp, Sampler& sampler,
                        bool sample_last, std::vector<float>* out_logits,
                        const std::function<bool(int)>& on_progress) {
    if (n <= 0 || pos_ + n > max_seq_) {
        throw std::runtime_error("hy_v4_flash: prefill exceeds max_seq");
    }
    int offset = 0;
    while (offset < n) {
        const int chunk = std::min(max_chunk_, n - offset);
        const bool is_last = (offset + chunk == n);
        const int tok = run_stage_chunk(tokens + offset, nullptr, nullptr, chunk, pos_,
                                        is_last && sample_last, sp, sampler, is_last ? out_logits : nullptr);
        offset += chunk;
        if (on_progress && !on_progress(offset)) return -1;
        if (is_last && sample_last) return tok;
    }
    return -1;
}

int Hy41Engine::decode_step(int32_t token_id, const SamplingParams& sp, Sampler& sampler,
                            std::vector<float>* out_logits) {
    return prefill(&token_id, 1, sp, sampler, true, out_logits);
}

// ---- Hy41TpGroup (--tp 2 with EP=2 + P2P AllReduce + DFly2.1) ------------------------------------------------------

Hy41TpGroup::Hy41TpGroup(std::array<L0Runtime*, 2> runtimes, const std::string& model_dir,
                         const std::string& kernel_dir, const Hy41Options& opt) {
    const bool p2p = !env_flag_on("XE_HY41_NO_P2P") &&
                     L0Runtime::can_access_peer(*runtimes[0], *runtimes[1]) &&
                     L0Runtime::can_access_peer(*runtimes[1], *runtimes[0]);
    comm_ = std::make_unique<Hy41TpComm>(p2p);
    graph_coord_ = std::make_unique<Hy41TpGraphCoordinator>(comm_.get());
    const bool dfly_tp2 = p2p && !env_flag_on("XE_HY41_NO_DFLY_TP2");

    std::exception_ptr err0, err1;
    auto build_rank = [&](int r, std::exception_ptr& err_out) {
        try {
            Hy41Options ropt = opt;
            ropt.tp_rank = r;
            ropt.tp_size = 2;
            ropt.tp_comm = comm_.get();
            ropt.tp_graph_coord = graph_coord_.get();
            ropt.layer_start = 0;
            ropt.layer_end = -1;
            ropt.enable_dfly = opt.enable_dfly && (r == 0 || dfly_tp2);
            if (ropt.moe_host_gb > 0.0) ropt.moe_host_gb = opt.moe_host_gb * 0.5;
            ranks_[(size_t)r] = std::make_unique<Hy41Engine>(*runtimes[(size_t)r], model_dir, kernel_dir, ropt);
        } catch (...) {
            err_out = std::current_exception();
        }
    };
    std::thread t1(build_rank, 1, std::ref(err1));
    build_rank(0, err0);
    t1.join();
    if (err0) std::rethrow_exception(err0);
    if (err1) std::rethrow_exception(err1);

    ranks_[0]->link_tp();
    ranks_[1]->link_tp();
    ranks_[1]->attach_shared_engram(ranks_[0]->engram_store_shared(), ranks_[0]->engram_prefetch_shared());
    const auto tp_cfg = hy41_tp_prefill_config();
    const char* tp_ov_mode = !tp_cfg.overlap_enabled
        ? "off"
        : (tp_cfg.dtype == core::TpCollectiveDtype::Int8 ? "int8" : "bf16");
    std::fprintf(stderr, "[Hy4.1] TP=2 + EP=2 ready (p2p=%d, dfly=%d(tp=%d), shared_engram=%d, tp_prefill_overlap=%s)\n",
                 p2p ? 1 : 0, has_dfly() ? 1 : 0,
                 (has_dfly() && ranks_[1]->has_dfly()) ? 2 : (has_dfly() ? 1 : 0),
                 ranks_[0]->engram_store_shared() ? 1 : 0, tp_ov_mode);

    worker1_ = std::thread([this] { worker_loop(); });
}

Hy41TpGroup::~Hy41TpGroup() {
    if (worker1_.joinable()) {
        cur_cmd_ = Cmd::Stop;
        cmd_gen_.fetch_add(1, std::memory_order_seq_cst);
        if (cmd_waiters_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(cmd_mu_);
            cmd_cv_.notify_one();
        }
        worker1_.join();
    }
    if (ranks_[0]) ranks_[0]->drain_shared_engram_chunk();
    // Release Rank 1 before Rank 0 so shared Engram prefetch drops before Rank 0's pinned buffers free.
    ranks_[1].reset();
    ranks_[0].reset();
}

void Hy41TpGroup::worker_loop() {
    uint64_t seen = 0;
    for (;;) {
        (void)spin_then_block_batched<std::chrono::steady_clock, 32, bool>(
            false, std::chrono::microseconds(50), std::chrono::microseconds(200),
            [&] { return cmd_gen_.load(std::memory_order_acquire) != seen; },
            [&] {
                std::unique_lock<std::mutex> lk(cmd_mu_);
                cmd_waiters_.fetch_add(1, std::memory_order_seq_cst);
                cmd_cv_.wait(lk, [&] { return cmd_gen_.load(std::memory_order_seq_cst) != seen; });
                cmd_waiters_.fetch_sub(1, std::memory_order_relaxed);
                return true;
            });
        seen = cmd_gen_.load(std::memory_order_acquire);
        const Cmd cmd = cur_cmd_;
        if (cmd == Cmd::Stop) return;
        std::exception_ptr ex;
        try {
            if (cmd == Cmd::Prefill) {
                Sampler dummy_r1(0u);
                (void)ranks_[1]->run_stage_chunk(cmd_tokens_, nullptr, nullptr, cmd_n_, cmd_cur_pos_,
                                                 cmd_sample_last_, cmd_sp_, dummy_r1,
                                                 cmd_want_logits_ ? &rank1_logits_ : nullptr);
            } else if (cmd == Cmd::ProposeDfly) {
                (void)ranks_[1]->propose_dfly(cmd_anchor_tok_);
            } else if (cmd == Cmd::Verify) {
                ranks_[1]->verify_block(cmd_tokens_, cmd_n_, rank1_logits_);
            } else if (cmd == Cmd::VerifyArgmax) {
                ranks_[1]->verify_block_argmax(cmd_tokens_, cmd_n_, rank1_argmax_vals_.data(), rank1_argmax_ids_.data());
            } else if (cmd == Cmd::VerifyTop64Mass) {
                ranks_[1]->verify_block_top64_mass(cmd_tokens_, cmd_n_, cmd_temp_, rank1_top64_.data());
            } else if (cmd == Cmd::ReadLogitsRow) {
                ranks_[1]->read_logits_row(cmd_row_idx_, rank1_logits_);
            } else if (cmd == Cmd::Rollback) {
                ranks_[1]->rollback_to(cmd_new_pos_, cmd_commit_row_);
            } else if (cmd == Cmd::Reset) {
                ranks_[1]->reset();
            }
        } catch (...) {
            ex = std::current_exception();
            comm_->notify_failure();
        }
        worker_err_ = ex;
        worker_busy_.store(false, std::memory_order_seq_cst);
        if (done_waiters_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(cmd_mu_);
            done_cv_.notify_one();
        }
    }
}

void Hy41TpGroup::dispatch_rank1(Cmd cmd) {
    cur_cmd_ = cmd;
    worker_err_ = nullptr;
    worker_busy_.store(true, std::memory_order_relaxed);
    cmd_gen_.fetch_add(1, std::memory_order_seq_cst);
    if (cmd_waiters_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(cmd_mu_);
        cmd_cv_.notify_one();
    }
}

void Hy41TpGroup::wait_rank1() {
    (void)spin_then_block_batched<std::chrono::steady_clock, 32, bool>(
        false, std::chrono::microseconds(50), std::chrono::microseconds(200),
        [&] { return !worker_busy_.load(std::memory_order_acquire); },
        [&] {
            std::unique_lock<std::mutex> lk(cmd_mu_);
            done_waiters_.fetch_add(1, std::memory_order_seq_cst);
            done_cv_.wait(lk, [&] { return !worker_busy_.load(std::memory_order_seq_cst); });
            done_waiters_.fetch_sub(1, std::memory_order_relaxed);
            return true;
        });
}

void Hy41TpGroup::reset() {
    dispatch_rank1(Cmd::Reset);
    ranks_[0]->reset();
    wait_rank1();
    if (worker_err_) std::rethrow_exception(worker_err_);
}

void Hy41TpGroup::save_hot_profile() {
    if (ranks_[0]) ranks_[0]->save_hot_profile();
}

int Hy41TpGroup::prefill(const int32_t* tokens, int n, const SamplingParams& sp, Sampler& sampler,
                         bool sample_last, std::vector<float>* out_logits,
                         const std::function<bool(int)>& on_progress) {
    if (n <= 0 || ranks_[0]->pos() + n > ranks_[0]->max_seq()) {
        throw std::runtime_error("hy_v4_flash: prefill exceeds max_seq");
    }
    const int max_c = ranks_[0]->max_chunk();
    int offset = 0;
    while (offset < n) {
        const int chunk = std::min(max_c, n - offset);
        const bool is_last = (offset + chunk == n);
        const int cur_pos = ranks_[0]->pos();

        const uint64_t cid = ranks_[0]->start_shared_engram_chunk(tokens + offset, chunk, cur_pos);
        ranks_[0]->set_external_engram_chunk(cid);
        ranks_[1]->set_external_engram_chunk(cid);

        const bool want_logits = is_last && (out_logits != nullptr);
        cmd_tokens_ = tokens + offset;
        cmd_n_ = chunk;
        cmd_cur_pos_ = cur_pos;
        cmd_sample_last_ = is_last && sample_last;
        cmd_want_logits_ = want_logits;
        cmd_sp_ = sp;
        dispatch_rank1(Cmd::Prefill);

        std::vector<float> r0_logits;
        int tok = -1;
        std::exception_ptr err0;
        try {
            tok = ranks_[0]->run_stage_chunk(tokens + offset, nullptr, nullptr, chunk, cur_pos,
                                             is_last && sample_last, sp, sampler, want_logits ? &r0_logits : nullptr);
        } catch (...) {
            err0 = std::current_exception();
            comm_->notify_failure();
        }
        wait_rank1();
        ranks_[0]->drain_shared_engram_chunk();
        ranks_[1]->set_external_engram_chunk(0);
        if (err0) std::rethrow_exception(err0);
        if (worker_err_) std::rethrow_exception(worker_err_);
        if (want_logits) {
            const size_t n0 = r0_logits.size();
            const size_t n1 = rank1_logits_.size();
            out_logits->resize(n0 + n1);
            if (n0 > 0) std::memcpy(out_logits->data(), r0_logits.data(), n0 * sizeof(float));
            if (n1 > 0) std::memcpy(out_logits->data() + n0, rank1_logits_.data(), n1 * sizeof(float));
            if (sample_last) {
                const int V = (int)(n0 + n1);
                tok = sampler.sample_one(out_logits->data(), V, sp);
            }
        }
        offset += chunk;
        if (on_progress && !on_progress(offset)) return -1;
        if (is_last && sample_last) return tok;
    }
    return -1;
}

int Hy41TpGroup::decode_step(int32_t token_id, const SamplingParams& sp, Sampler& sampler,
                             std::vector<float>* out_logits) {
    return prefill(&token_id, 1, sp, sampler, true, out_logits);
}

std::vector<int32_t> Hy41TpGroup::propose_dfly(int32_t anchor_tok) {
    if (ranks_[0]->has_dfly() && ranks_[1]->has_dfly() && ranks_[0]->dfly()->tp_size() == 2) {
        cmd_anchor_tok_ = anchor_tok;
        dispatch_rank1(Cmd::ProposeDfly);
        std::vector<int32_t> drafts;
        std::exception_ptr err0;
        try {
            drafts = ranks_[0]->propose_dfly(anchor_tok);
        } catch (...) {
            err0 = std::current_exception();
            comm_->notify_failure();
        }
        wait_rank1();
        if (err0) std::rethrow_exception(err0);
        if (worker_err_) std::rethrow_exception(worker_err_);
        return drafts;
    }
    return ranks_[0]->propose_dfly(anchor_tok);
}

void Hy41TpGroup::verify_block(const int32_t* block_tokens, int K, std::vector<float>& out_full_logits) {
    const uint64_t cid = ranks_[0]->start_shared_engram_chunk(block_tokens, K, ranks_[0]->pos());
    ranks_[0]->set_external_engram_chunk(cid);
    ranks_[1]->set_external_engram_chunk(cid);

    cmd_tokens_ = block_tokens;
    cmd_n_ = K;
    dispatch_rank1(Cmd::Verify);

    std::vector<float> r0_logits;
    std::exception_ptr err0;
    try {
        ranks_[0]->verify_block(block_tokens, K, r0_logits);
    } catch (...) {
        err0 = std::current_exception();
        comm_->notify_failure();
    }
    wait_rank1();
    ranks_[0]->drain_shared_engram_chunk();
    ranks_[1]->set_external_engram_chunk(0);
    if (err0) std::rethrow_exception(err0);
    if (worker_err_) std::rethrow_exception(worker_err_);

    const int V = config().vocab_size;
    const int V_half = V / 2;
    out_full_logits.resize((size_t)K * (size_t)V);
    for (int r = 0; r < K; ++r) {
        std::memcpy(out_full_logits.data() + (size_t)r * (size_t)V,
                    r0_logits.data() + (size_t)r * (size_t)V_half,
                    (size_t)V_half * sizeof(float));
        std::memcpy(out_full_logits.data() + (size_t)r * (size_t)V + (size_t)V_half,
                    rank1_logits_.data() + (size_t)r * (size_t)V_half,
                    (size_t)V_half * sizeof(float));
    }
}

Hy41DflyVerifyResult Hy41TpGroup::verify_block_greedy_gpu(const int32_t* block_tokens, int K,
                                                          int emitted_so_far, int max_tokens,
                                                          bool stop_on_eos, const std::set<int>& eos_ids) {
    if (K <= 0 || K > kHy41MaxVerifyK) {
        throw std::runtime_error("hy_v4_flash: verify_block_greedy_gpu invalid K");
    }
    const uint64_t cid = ranks_[0]->start_shared_engram_chunk(block_tokens, K, ranks_[0]->pos());
    ranks_[0]->set_external_engram_chunk(cid);
    ranks_[1]->set_external_engram_chunk(cid);

    cmd_tokens_ = block_tokens;
    cmd_n_ = K;
    dispatch_rank1(Cmd::VerifyArgmax);

    std::array<float, kHy41MaxVerifyK> r0_vals{};
    std::array<int32_t, kHy41MaxVerifyK> r0_ids{};
    std::exception_ptr err0;
    try {
        ranks_[0]->verify_block_argmax(block_tokens, K, r0_vals.data(), r0_ids.data());
    } catch (...) {
        err0 = std::current_exception();
        comm_->notify_failure();
    }
    wait_rank1();
    ranks_[0]->drain_shared_engram_chunk();
    ranks_[1]->set_external_engram_chunk(0);
    if (err0) std::rethrow_exception(err0);
    if (worker_err_) std::rethrow_exception(worker_err_);

    return verify_hy41_dfly_tp2_preds(block_tokens + 1, K - 1,
                                      r0_vals.data(), r0_ids.data(),
                                      rank1_argmax_vals_.data(), rank1_argmax_ids_.data(),
                                      emitted_so_far, max_tokens, stop_on_eos, eos_ids);
}

Hy41DflyVerifyResult Hy41TpGroup::verify_block_sampled_gpu(const int32_t* block_tokens, int K,
                                                           const SamplingParams& sp, Sampler& sampler,
                                                           int emitted_so_far, int max_tokens,
                                                           bool stop_on_eos, const std::set<int>& eos_ids) {
    if (K <= 0 || K > kHy41MaxVerifyK) {
        throw std::runtime_error("hy_v4_flash: verify_block_sampled_gpu invalid K");
    }
    const uint64_t cid = ranks_[0]->start_shared_engram_chunk(block_tokens, K, ranks_[0]->pos());
    ranks_[0]->set_external_engram_chunk(cid);
    ranks_[1]->set_external_engram_chunk(cid);

    cmd_tokens_ = block_tokens;
    cmd_n_ = K;
    cmd_temp_ = sp.temperature;
    dispatch_rank1(Cmd::VerifyTop64Mass);

    std::array<GpuTop64Mass, kHy41MaxVerifyK> r0_top64{};
    std::exception_ptr err0;
    try {
        ranks_[0]->verify_block_top64_mass(block_tokens, K, sp.temperature, r0_top64.data());
    } catch (...) {
        err0 = std::current_exception();
        comm_->notify_failure();
    }
    wait_rank1();
    ranks_[0]->drain_shared_engram_chunk();
    ranks_[1]->set_external_engram_chunk(0);
    if (err0) std::rethrow_exception(err0);
    if (worker_err_) std::rethrow_exception(worker_err_);

    const int V0 = ranks_[0]->tp_plan().local_vocab;
    const int V1 = ranks_[1]->tp_plan().local_vocab;
    std::vector<float> r0_row;
    auto fetch_row = [&](int row, std::vector<float>& out_row) {
        cmd_row_idx_ = row;
        dispatch_rank1(Cmd::ReadLogitsRow);
        std::exception_ptr rerr0;
        try {
            ranks_[0]->read_logits_row(row, r0_row);
        } catch (...) {
            rerr0 = std::current_exception();
            comm_->notify_failure();
        }
        wait_rank1();
        if (rerr0) std::rethrow_exception(rerr0);
        if (worker_err_) std::rethrow_exception(worker_err_);
        out_row.resize((size_t)(V0 + V1));
        std::memcpy(out_row.data(), r0_row.data(), (size_t)V0 * sizeof(float));
        std::memcpy(out_row.data() + V0, rank1_logits_.data(), (size_t)V1 * sizeof(float));
    };

    return verify_hy41_dfly_from_top64_mass(
        block_tokens + 1, K - 1, r0_top64.data(), V0, rank1_top64_.data(), V1,
        sp, sampler, fetch_row, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
}

void Hy41TpGroup::rollback_to(int new_pos, int commit_row_idx) {
    cmd_new_pos_ = new_pos;
    cmd_commit_row_ = commit_row_idx;
    dispatch_rank1(Cmd::Rollback);
    ranks_[0]->rollback_to(new_pos, commit_row_idx);
    wait_rank1();
    if (worker_err_) std::rethrow_exception(worker_err_);
}

uint64_t Hy41TpGroup::moe_vram_hits() const { return ranks_[0]->moe_vram_hits() + ranks_[1]->moe_vram_hits(); }
uint64_t Hy41TpGroup::moe_ram_hits() const { return ranks_[0]->moe_ram_hits() + ranks_[1]->moe_ram_hits(); }
uint64_t Hy41TpGroup::moe_nvme_reads() const { return ranks_[0]->moe_nvme_reads() + ranks_[1]->moe_nvme_reads(); }

// ---- Hy41Pipeline (unified 1x / --pp N / --tp 2 wrapper) -----------------------------------------------------------

Hy41Pipeline::Hy41Pipeline(std::vector<L0Runtime*> runtimes, const std::string& model_dir,
                           const std::string& kernel_dir, const Hy41Options& opt, bool use_tp) {
    if (runtimes.empty()) throw std::runtime_error("Hy41Pipeline: requires >= 1 GPU");
    if (use_tp) {
        if (runtimes.size() != 2) throw std::runtime_error("Hy41Pipeline: --tp 2 requires exactly 2 GPUs");
        tp_group_ = std::make_unique<Hy41TpGroup>(std::array<L0Runtime*, 2>{runtimes[0], runtimes[1]},
                                                  model_dir, kernel_dir, opt);
        return;
    }

    const Hy41Config cfg = Hy41Config::from_file(model_dir + "/config.json");
    const int n_dev = (int)runtimes.size();
    const int n_layers = cfg.num_hidden_layers;
    max_chunk_ = std::max(1, opt.prefill_chunk > 0 ? opt.prefill_chunk : 256);
    stage_buf_.resize((size_t)max_chunk_ * (size_t)cfg.hc_mult * (size_t)cfg.hidden_size);

    for (int s = 0; s < n_dev; ++s) {
        Hy41Options sopt = opt;
        sopt.layer_start = (s * n_layers) / n_dev;
        sopt.layer_end = ((s + 1) * n_layers) / n_dev;
        if (n_dev > 1) {
            sopt.enable_dfly = false;
            if (!sopt.moe_hot_profile.empty()) {
                sopt.moe_hot_profile += ".stage" + std::to_string(s);
            }
        }
        if (sopt.moe_host_gb > 0.0) sopt.moe_host_gb = opt.moe_host_gb / (double)n_dev;
        stages_.push_back(std::make_unique<Hy41Engine>(*runtimes[(size_t)s], model_dir, kernel_dir, sopt));
    }
}

void Hy41Pipeline::reset() {
    if (tp_group_) { tp_group_->reset(); return; }
    pos_ = 0;
    for (auto& st : stages_) st->reset();
}

void Hy41Pipeline::save_hot_profile() {
    if (tp_group_) { tp_group_->save_hot_profile(); return; }
    for (auto& st : stages_) st->save_hot_profile();
}

int Hy41Pipeline::prefill(const int32_t* tokens, int n, const SamplingParams& sp, Sampler& sampler,
                          bool sample_last, std::vector<float>* out_logits,
                          const std::function<bool(int)>& on_progress) {
    if (tp_group_) return tp_group_->prefill(tokens, n, sp, sampler, sample_last, out_logits, on_progress);
    if (n <= 0 || pos_ + n > max_seq()) {
        throw std::runtime_error("hy_v4_flash: prefill exceeds max_seq");
    }
    if (stages_.size() == 1) {
        const int tok = stages_[0]->prefill(tokens, n, sp, sampler, sample_last, out_logits, on_progress);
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
                                              is_last && sample_last, sp, sampler, is_last ? out_logits : nullptr);
        }
        pos_ += chunk;
        offset += chunk;
        if (on_progress && !on_progress(offset)) return -1;
        if (is_last && sample_last) return tok;
    }
    return -1;
}

int Hy41Pipeline::decode_step(int32_t token_id, const SamplingParams& sp, Sampler& sampler,
                              std::vector<float>* out_logits) {
    if (tp_group_) return tp_group_->decode_step(token_id, sp, sampler, out_logits);
    return prefill(&token_id, 1, sp, sampler, true, out_logits);
}

std::vector<int32_t> Hy41Pipeline::propose_dfly(int32_t anchor_tok) {
    if (tp_group_) return tp_group_->propose_dfly(anchor_tok);
    if (stages_.size() == 1) return stages_[0]->propose_dfly(anchor_tok);
    return {};
}

void Hy41Pipeline::verify_block(const int32_t* block_tokens, int K, std::vector<float>& out_full_logits) {
    if (tp_group_) { tp_group_->verify_block(block_tokens, K, out_full_logits); return; }
    if (stages_.size() == 1) {
        stages_[0]->verify_block(block_tokens, K, out_full_logits);
        pos_ = stages_[0]->pos();
        return;
    }
    throw std::runtime_error("Hy41Pipeline: verify_block unsupported in --pp mode");
}

Hy41DflyVerifyResult Hy41Pipeline::verify_block_greedy_gpu(const int32_t* block_tokens, int K,
                                                           int emitted_so_far, int max_tokens,
                                                           bool stop_on_eos, const std::set<int>& eos_ids) {
    if (tp_group_) {
        return tp_group_->verify_block_greedy_gpu(block_tokens, K, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
    }
    if (stages_.size() == 1) {
        auto res = stages_[0]->verify_block_greedy_gpu(block_tokens, K, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
        pos_ = stages_[0]->pos();
        return res;
    }
    throw std::runtime_error("Hy41Pipeline: verify_block_greedy_gpu unsupported in --pp mode");
}

Hy41DflyVerifyResult Hy41Pipeline::verify_block_sampled_gpu(const int32_t* block_tokens, int K,
                                                            const SamplingParams& sp, Sampler& sampler,
                                                            int emitted_so_far, int max_tokens,
                                                            bool stop_on_eos, const std::set<int>& eos_ids) {
    if (tp_group_) {
        return tp_group_->verify_block_sampled_gpu(block_tokens, K, sp, sampler,
                                                   emitted_so_far, max_tokens, stop_on_eos, eos_ids);
    }
    if (stages_.size() == 1) {
        auto res = stages_[0]->verify_block_sampled_gpu(block_tokens, K, sp, sampler,
                                                        emitted_so_far, max_tokens, stop_on_eos, eos_ids);
        pos_ = stages_[0]->pos();
        return res;
    }
    throw std::runtime_error("Hy41Pipeline: verify_block_sampled_gpu unsupported in --pp mode");
}

void Hy41Pipeline::rollback_to(int new_pos, int commit_row_idx) {
    if (tp_group_) { tp_group_->rollback_to(new_pos, commit_row_idx); return; }
    if (stages_.size() == 1) {
        stages_[0]->rollback_to(new_pos, commit_row_idx);
        pos_ = new_pos;
    }
}

uint64_t Hy41Pipeline::moe_vram_hits() const {
    if (tp_group_) return tp_group_->moe_vram_hits();
    uint64_t t = 0;
    for (const auto& s : stages_) t += s->moe_vram_hits();
    return t;
}
uint64_t Hy41Pipeline::moe_ram_hits() const {
    if (tp_group_) return tp_group_->moe_ram_hits();
    uint64_t t = 0;
    for (const auto& s : stages_) t += s->moe_ram_hits();
    return t;
}
uint64_t Hy41Pipeline::moe_nvme_reads() const {
    if (tp_group_) return tp_group_->moe_nvme_reads();
    uint64_t t = 0;
    for (const auto& s : stages_) t += s->moe_nvme_reads();
    return t;
}

}  // namespace xe2
