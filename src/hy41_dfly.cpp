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

static Hy41DflyVerifyResult finalize_verify_result(const int* drafts,
                                                   int n_acc,
                                                   int bonus,
                                                   int emitted_so_far,
                                                   int max_tokens,
                                                   bool stop_on_eos,
                                                   const std::set<int>& eos_ids) {
    Hy41DflyVerifyResult out;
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

    return finalize_verify_result(drafts, n_acc, bonus, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
}

Hy41DflyVerifyResult verify_hy41_dfly_from_preds(const int* drafts,
                                                 int n_drafts,
                                                 const int* pred_tokens,
                                                 int emitted_so_far,
                                                 int max_tokens,
                                                 bool stop_on_eos,
                                                 const std::set<int>& eos_ids) {
    if (n_drafts < 0) n_drafts = 0;
    int n_acc = 0;
    int bonus = pred_tokens[0];
    bool rejected = false;
    for (int i = 0; i < n_drafts; ++i) {
        const int p = pred_tokens[i];
        if (p == drafts[i]) {
            ++n_acc;
        } else {
            bonus = p;
            rejected = true;
            break;
        }
    }
    if (!rejected) {
        bonus = pred_tokens[n_drafts];
    }
    return finalize_verify_result(drafts, n_acc, bonus, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
}

Hy41DflyVerifyResult verify_hy41_dfly_tp2_preds(const int* drafts,
                                                int n_drafts,
                                                const float* r0_vals,
                                                const int32_t* r0_ids,
                                                const float* r1_vals,
                                                const int32_t* r1_ids,
                                                int emitted_so_far,
                                                int max_tokens,
                                                bool stop_on_eos,
                                                const std::set<int>& eos_ids) {
    if (n_drafts < 0) n_drafts = 0;
    const int n_rows = n_drafts + 1;
    std::vector<int> preds((size_t)n_rows, 0);
    for (int r = 0; r < n_rows; ++r) {
        const float v0 = r0_vals[r];
        const float v1 = r1_vals[r];
        const bool f0 = std::isfinite(v0);
        const bool f1 = std::isfinite(v1);
        if (f0 && !f1) {
            preds[(size_t)r] = r0_ids[r];
        } else if (!f0 && f1) {
            preds[(size_t)r] = r1_ids[r];
        } else if (!f0 && !f1) {
            preds[(size_t)r] = 0;
        } else {
            const bool pick0 = (v0 > v1) || (v0 == v1 && r0_ids[r] <= r1_ids[r]);
            preds[(size_t)r] = pick0 ? r0_ids[r] : r1_ids[r];
        }
    }
    return verify_hy41_dfly_from_preds(drafts, n_drafts, preds.data(),
                                       emitted_so_far, max_tokens, stop_on_eos, eos_ids);
}

Hy41DflyVerifyResult verify_hy41_dfly_from_top64_mass(
    const int* drafts,
    int n_drafts,
    const GpuTop64Mass* s0,
    int V0,
    const GpuTop64Mass* s1,
    int V1,
    const SamplingParams& sp,
    Sampler& sampler,
    const std::function<void(int, std::vector<float>&)>& fetch_full_row,
    int emitted_so_far,
    int max_tokens,
    bool stop_on_eos,
    const std::set<int>& eos_ids,
    int* out_fallback_rows) {
    if (n_drafts < 0) n_drafts = 0;
    const bool use_topk = sp.uses_gpu_topk() && sp.suppressed_token_id < 0;
    const bool use_nucleus = !use_topk && Sampler::nucleus_from_topk_ok(sp);
    const int V_total = s1 ? (V0 + V1) : V0;

    std::vector<float> full_row;
    int fallback_rows = 0;

    auto sample_row = [&](int r) -> int {
        if (use_topk) {
            constexpr int K = GpuTop64Mass::K;
            if (!s1) {
                if (!s0[r].row_has_nan) {
                    return sampler.sample_from_topk(s0[r].val, s0[r].idx, K, sp);
                }
            } else if (!s0[r].row_has_nan && !s1[r].row_has_nan) {
                struct Cand { float v; int id; };
                std::array<Cand, 2 * K> merged{};
                int n = 0;
                for (int i = 0; i < K; ++i) {
                    if (std::isfinite(s0[r].val[i])) merged[(size_t)n++] = {s0[r].val[i], s0[r].idx[i]};
                }
                for (int i = 0; i < K; ++i) {
                    if (std::isfinite(s1[r].val[i])) merged[(size_t)n++] = {s1[r].val[i], s1[r].idx[i]};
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
        } else if (use_nucleus) {
            int sampled = 0;
            const bool ok = s1
                ? sampler.sample_nucleus_from_tp2_topk(s0[r], V0, s1[r], V1, sp, sampled)
                : sampler.sample_nucleus_from_topk(s0[r], V0, sp, sampled);
            if (ok) return sampled;
        }
        ++fallback_rows;
        fetch_full_row(r, full_row);
        return sampler.sample_one(full_row.data(), V_total, sp);
    };

    int n_acc = 0;
    int bonus = 0;
    bool rejected = false;
    for (int i = 0; i < n_drafts; ++i) {
        const int sampled = sample_row(i);
        if (sampled == drafts[i]) {
            ++n_acc;
        } else {
            bonus = sampled;
            rejected = true;
            break;
        }
    }
    if (!rejected) {
        bonus = sample_row(n_drafts);
    }
    if (out_fallback_rows) *out_fallback_rows = fallback_rows;
    return finalize_verify_result(drafts, n_acc, bonus, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
}

#ifndef XE_HY41_DFLY_VERIFY_ONLY

Hy41DflyDrafter::Hy41DflyDrafter(L0Runtime& l0,
                                 const Hy41Config& cfg,
                                 const SafetensorsStore& store,
                                 const std::string& kernel_dir,
                                 void* shared_embed_tokens,
                                 void* shared_lm_head_bf16,
                                 void* d_inv_freq_dsa,
                                 int max_seq,
                                 const Hy41DflyOptions& opt)
    : l0_(l0),
      cfg_(cfg),
      opt_(opt),
      max_seq_(max_seq),
      tp_rank_(opt.tp_rank),
      tp_size_(opt.tp_size),
      backoff_(hy41_dfly_backoff_config()),
      embed_tokens_(shared_embed_tokens),
      shared_lm_head_bf16_(shared_lm_head_bf16),
      d_inv_freq_dsa_(d_inv_freq_dsa) {
    if (!cfg_.dfly.enabled || cfg_.dfly.num_hidden_layers <= 0) {
        throw std::runtime_error("hy41_dfly: config does not enable DFly2.1 drafter");
    }
    if (cfg_.dfly.block_size < 2 || cfg_.dfly.block_size > kMaxVerifyRows) {
        throw std::runtime_error("hy41_dfly: dfly_block_size must be in [2, 16]");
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
    if (tp_size_ != 1 && tp_size_ != 2) {
        throw std::runtime_error("hy41_dfly: fail-closed tp_size must be 1 or 2");
    }
    if (tp_rank_ < 0 || tp_rank_ >= tp_size_) {
        throw std::runtime_error("hy41_dfly: fail-closed tp_rank out of range");
    }
    if (tp_size_ == 2) {
        if (!opt_.tp_comm || !opt_.tp_state) {
            throw std::runtime_error("hy41_dfly: TP=2 requires non-null tp_comm and tp_state (fail-closed)");
        }
        if ((cfg_.num_attention_heads % 2) != 0 ||
            (cfg_.dfly.intermediate_size % 2) != 0 ||
            (cfg_.vocab_size % 2) != 0) {
            throw std::runtime_error("hy41_dfly: TP=2 requires even heads, dfly intermediate_size, and vocab_size");
        }
        const int half_heads = cfg_.num_attention_heads / 2;
        if (((half_heads * cfg_.qk_head_dim()) % 128) != 0 ||
            ((half_heads * cfg_.v_head_dim) % 128) != 0 ||
            ((cfg_.dfly.intermediate_size / 2) % 128) != 0 ||
            ((cfg_.vocab_size / 2) % 128) != 0) {
            throw std::runtime_error("hy41_dfly: TP=2 sharded FP8 dimensions must be 128-aligned (fail-closed)");
        }
    }
    if (!d_inv_freq_dsa_) {
        throw std::runtime_error("hy41_dfly: requires non-null d_inv_freq_dsa");
    }

    local_heads_ = cfg_.num_attention_heads / tp_size_;
    head_offset_ = tp_rank_ * local_heads_;
    local_inter_ = cfg_.dfly.intermediate_size / tp_size_;
    inter_offset_ = tp_rank_ * local_inter_;
    local_vocab_ = cfg_.vocab_size / tp_size_;
    vocab_offset_ = tp_rank_ * local_vocab_;

    try {
        load_kernels(kernel_dir);
        load_weights(store);
        alloc_scratch();
        graph_cache_.init(l0_, opt_.use_graph);
        ready_ = true;
    } catch (...) {
        free_all();
        throw;
    }

    std::fprintf(stderr,
                 "[Hy4.1-DFly2.1] Ready (rank %d/%d): %d layers, K=%d (propose %d), fuse012=%d, "
                 "logit_corr=%d (rank=%d, slots=%d), own_fp8_lm_head=%d (host=%d), "
                 "embed_host_usm=%d, graph=%d, vram=%.1f MiB, host=%.1f MiB\n",
                 tp_rank_, tp_size_, cfg_.dfly.num_hidden_layers, cfg_.dfly.block_size, num_draft_tokens(),
                 use_fuse012_ ? 1 : 0, cfg_.dfly.enable_logit_correction ? 1 : 0,
                 cfg_.dfly.logit_correction_rank, cfg_.dfly.logit_correction_num_slots,
                 dfly_lm_head_.w ? 1 : 0, dfly_lm_head_.on_host ? 1 : 0,
                 embed_on_host_usm_ ? 1 : 0, graph_cache_.enabled() ? 1 : 0,
                 (double)vram_bytes_ / (1024.0 * 1024.0),
                 (double)host_bytes_ / (1024.0 * 1024.0));
}

Hy41DflyDrafter::~Hy41DflyDrafter() {
    free_all();
}

void Hy41DflyDrafter::free_all() noexcept {
    graph_cache_.destroy();
    try {
        l0_.sync();
    } catch (...) {
    }
    for (void* p : owned_dev_ptrs_) {
        if (p) {
            try {
                l0_.free_device(p);
            } catch (...) {
            }
        }
    }
    owned_dev_ptrs_.clear();
    for (void* p : owned_host_ptrs_) {
        if (p) {
            try {
                l0_.free_host(p);
            } catch (...) {
            }
        }
    }
    owned_host_ptrs_.clear();
    vram_bytes_ = 0;
    host_bytes_ = 0;
    ready_ = false;
}

void Hy41DflyDrafter::load_kernels(const std::string& kernel_dir) {
    mod_dfly_ = l0_.load_module(kernel_dir, "hy41_dfly_ops");
    mod_hy41_128_ = l0_.load_module(kernel_dir, "hy41_ops_decode128");
    mod_hy41_xmx_ = l0_.load_module(kernel_dir, "hy41_xmx_ops");
    try {
        mod_hy41_xmx_128_ = l0_.load_module(kernel_dir, "hy41_xmx_ops_decode128");
    } catch (...) {
        mod_hy41_xmx_128_ = mod_hy41_xmx_;
    }
    try {
        mod_glm5_ = l0_.load_module(kernel_dir, "glm5_next_ops_decode128");
    } catch (...) {
        mod_glm5_ = l0_.load_module(kernel_dir, "glm5_next_ops");
    }
    mod_mg_ = l0_.load_module(kernel_dir, "muse_glimmer_ops");
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops");

    if (tp_size_ > 1) {
        try {
            mod_mg_128_ = l0_.load_module(kernel_dir, "muse_glimmer_ops_decode128");
            k_tp2_ar_p2p_ = l0_.get_kernel(mod_mg_128_, "mg_tp2_ar_p2p_bf16");
            k_tp2_barrier_ = l0_.get_kernel(mod_mg_128_, "mg_tp2_barrier_peer");
        } catch (...) {
            k_tp2_ar_p2p_ = l0_.get_kernel(mod_mg_, "mg_tp2_ar_p2p_bf16");
            k_tp2_barrier_ = l0_.get_kernel(mod_mg_, "mg_tp2_barrier_peer");
        }
    }

    // All 21 DFly2.1 kernels in hy41_dfly_ops.cl
    k_embed_block_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_embed_block_bf16");
    k_fuse012_prep_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_fuse012_prep_bf16");
    k_fuse012_apply_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_fuse012_apply_bf16");
    k_lc_prep_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_lc_prep_bf16");
    k_lc_gate_up_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_lc_gate_up_swiglu_bf16");
    k_lc_down_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_lc_down_bf16");
    k_lc_out_add_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_lc_out_add_f32");
    k_lc_out_add_argmax_s1_ = l0_.try_get_kernel(mod_dfly_, "hy41_dfly_lc_out_add_argmax_s1_f32");
    k_dfly_fp8_lm_head_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_fp8_lm_head_f32");
    k_dfly_fp8_linear_mr_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_fp8_linear_mr_bf16");
    k_dfly_fp8_lm_head_mr_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_fp8_lm_head_mr_f32");
    k_dfly_fp8_xmx_m8_ = l0_.try_get_kernel(mod_dfly_, "hy41_dfly_fp8_xmx_m8_bf16");
    k_dfly_fp8_xmx_f16_m8_ = l0_.try_get_kernel(mod_dfly_, "hy41_dfly_fp8_xmx_f16_m8_bf16");
    k_dfly_fp8_gu_swiglu_xmx_f16_m8_ = l0_.try_get_kernel(mod_dfly_, "hy41_dfly_fp8_gu_swiglu_xmx_f16_m8_bf16");
    k_argmax_val_s2_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_argmax_val_s2_f32");
    k_verify_from_argmax_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_verify_from_argmax");
    k_build_idx_table_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_build_idx_table");
    k_rope_meta_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_rope_meta_bf16");
    k_kv_store_meta_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_kv_store_meta_bf16");
    k_mla_attn_g8_split_meta_ = l0_.get_kernel(mod_dfly_, "hy41_dfly_mla_attn_g8_split_meta_bf16");
    k_tp2_argmax_p2p_ = l0_.try_get_kernel(mod_dfly_, "hy41_dfly_tp2_argmax_p2p_f32");

    // Shared Hy4.1 / Xe2 kernels
    k_rmsnorm_ = l0_.get_kernel(mod_hy41_128_, "hy41_rmsnorm_bf16");
    k_kv_norm_rope_store_dynpos_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_kv_norm_rope_store_dynpos_bf16");
    k_mla_absorb_q_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_absorb_q_bf16");
    k_mla_absorb_q_rope_t_mr_dynpos_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_mla_absorb_q_rope_t_mr_dynpos_bf16");
    k_mla_absorb_q_rope_t_xmx_m8_dynpos_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_mla_absorb_q_rope_t_xmx_m8_dynpos_bf16");
    k_mla_attn_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_attn_bf16");
    k_mla_attn_h1_single_dynpos_ = l0_.try_get_kernel(mod_hy41_128_, "hy41_mla_attn_h1_single_dynpos_bf16");
    k_mla_attn_g8_reduce_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_attn_g8_reduce_bf16");
    k_mla_out_gate_ = l0_.get_kernel(mod_hy41_128_, "hy41_mla_out_gate_bf16");
    k_mla_out_gate_xmx_ = l0_.try_get_kernel(mod_hy41_xmx_, "hy41_mla_out_gate_xmx_bf16");
    k_mla_out_gate_xmx_m8_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_mla_out_gate_xmx_m8_bf16");
    k_fp8_linear_ = l0_.get_kernel(mod_hy41_128_, "hy41_fp8_b128_linear_bf16");
    k_fp8_xmx_ = l0_.get_kernel(mod_glm5_, "glm5_fp8w128_xmx_bf16");
    k_fp8_xmx_512_ = l0_.get_kernel(mod_glm5_, "glm5_fp8w128_xmx_bf16_512");
    k_bf16_linear_ = l0_.get_kernel(mod_hy41_128_, "hy41_bf16_linear_bf16");
    k_bf16_xmx_m8_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_bf16_xmx_m8_bf16");
    k_bf16_xmx_m8_k16_ = l0_.try_get_kernel(mod_hy41_xmx_128_, "hy41_bf16_xmx_m8_k16_bf16");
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
        const size_t sz = std::max<size_t>(bytes, 64);
        void* p = l0_.alloc_device(sz);
        owned_dev_ptrs_.push_back(p);
        vram_bytes_ += sz;
        return p;
    };
    auto alloc_host = [&](size_t bytes) -> void* {
        const size_t sz = std::max<size_t>(bytes, 64);
        void* p = l0_.alloc_host(sz, 64);
        owned_host_ptrs_.push_back(p);
        host_bytes_ += sz;
        return p;
    };

    // Pinned Host-USM embed_tokens fallback when caller did not supply VRAM/Host-USM shared_embed_tokens.
    if (!embed_tokens_) {
        const size_t embed_bytes = (size_t)cfg_.vocab_size * (size_t)cfg_.hidden_size * sizeof(uint16_t);
        if (opt_.host_embed_raw) {
            void* p = alloc_host(embed_bytes);
            std::memcpy(p, opt_.host_embed_raw, embed_bytes);
            embed_tokens_ = p;
            embed_on_host_usm_ = true;
        } else if (store.has("model.embed_tokens.weight")) {
            const auto& etv = store.get("model.embed_tokens.weight");
            if (etv.dtype != "BF16" || etv.nbytes != embed_bytes) {
                throw std::runtime_error("hy41_dfly: model.embed_tokens.weight dtype/size mismatch");
            }
            void* p = alloc_host(embed_bytes);
            store.read_tensor(etv, p);
            embed_tokens_ = p;
            embed_on_host_usm_ = true;
        } else {
            throw std::runtime_error(
                "hy41_dfly: requires non-null shared_embed_tokens, opt.host_embed_raw, or model.embed_tokens.weight");
        }
    }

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

    auto load_linear = [&](const std::string& prefix, bool allow_fp8,
                           int row_off = 0, int row_cnt = -1,
                           int col_off = 0, int col_cnt = -1,
                           bool on_host = false) -> Hy41DflyLinear {
        Hy41DflyLinear lin;
        const auto& wtv = store.get(prefix + ".weight");
        if (wtv.shape.size() != 2) {
            throw std::runtime_error("hy41_dfly: linear " + prefix + " must be 2D");
        }
        const int full_N = (int)wtv.shape[0];
        const int full_K = (int)wtv.shape[1];
        const int N = (row_cnt > 0) ? row_cnt : full_N;
        const int K = (col_cnt > 0) ? col_cnt : full_K;
        if (row_off < 0 || col_off < 0 || row_off + N > full_N || col_off + K > full_K) {
            throw std::runtime_error("hy41_dfly: linear slice out of bounds at " + prefix);
        }
        const bool is_sliced = (row_off != 0 || N != full_N || col_off != 0 || K != full_K);
        lin.N = N;
        lin.K = K;
        lin.on_host = on_host;

        if (wtv.dtype == "F8_E4M3") {
            if (!allow_fp8) {
                throw std::runtime_error("hy41_dfly: unexpected FP8 weight at " + prefix);
            }
            lin.is_fp8 = true;
            const auto& stv = store.get(prefix + ".weight_scale");
            if (stv.dtype != "BF16") {
                throw std::runtime_error("hy41_dfly: expected BF16 weight_scale at " + prefix);
            }
            const int full_sn = (full_N + 127) / 128;
            const int full_sk = (full_K + 127) / 128;
            const int sn = (N + 127) / 128;
            const int sk = (K + 127) / 128;

            if (!is_sliced) {
                if (on_host) {
                    lin.w = alloc_host(wtv.nbytes);
                    store.read_tensor(wtv, lin.w);
                    lin.scale = alloc_host(stv.nbytes);
                    store.read_tensor(stv, lin.scale);
                    const size_t n_sc = stv.nbytes / sizeof(uint16_t);
                    lin.scale_f32 = alloc_host(n_sc * sizeof(float));
                    const auto* bf_ptr = static_cast<const uint16_t*>(lin.scale);
                    auto* f32_ptr = static_cast<float*>(lin.scale_f32);
                    for (size_t i = 0; i < n_sc; ++i) f32_ptr[i] = hy41_bf16_to_f32(bf_ptr[i]);
                } else {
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
                }
            } else {
                if ((row_off & 127) != 0 || (col_off & 127) != 0) {
                    throw std::runtime_error("hy41_dfly: FP8 slice offsets must be 128-aligned at " + prefix);
                }
                std::vector<uint8_t> full_w(wtv.nbytes);
                store.read_tensor(wtv, full_w.data());
                std::vector<uint8_t> sub_w((size_t)N * (size_t)K);
                for (int r = 0; r < N; ++r) {
                    std::memcpy(sub_w.data() + (size_t)r * (size_t)K,
                                full_w.data() + (size_t)(row_off + r) * (size_t)full_K + (size_t)col_off,
                                (size_t)K);
                }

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

                if (on_host) {
                    lin.w = alloc_host(sub_w.size());
                    std::memcpy(lin.w, sub_w.data(), sub_w.size());
                    lin.scale = alloc_host(sub_sc.size() * sizeof(uint16_t));
                    std::memcpy(lin.scale, sub_sc.data(), sub_sc.size() * sizeof(uint16_t));
                    lin.scale_f32 = alloc_host(sub_sc_f32.size() * sizeof(float));
                    std::memcpy(lin.scale_f32, sub_sc_f32.data(), sub_sc_f32.size() * sizeof(float));
                } else {
                    lin.w = alloc_dev(sub_w.size());
                    lin.scale = alloc_dev(sub_sc.size() * sizeof(uint16_t));
                    lin.scale_f32 = alloc_dev(sub_sc_f32.size() * sizeof(float));
                    l0_.h2d(lin.w, sub_w.data(), sub_w.size());
                    l0_.h2d(lin.scale, sub_sc.data(), sub_sc.size() * sizeof(uint16_t));
                    l0_.h2d(lin.scale_f32, sub_sc_f32.data(), sub_sc_f32.size() * sizeof(float));
                    l0_.sync();
                }
            }
        } else if (wtv.dtype == "BF16") {
            lin.is_fp8 = false;
            if (!is_sliced) {
                if (on_host) {
                    lin.w = alloc_host(wtv.nbytes);
                    store.read_tensor(wtv, lin.w);
                } else {
                    lin.w = alloc_dev(wtv.nbytes);
                    stream.upload(store, wtv, lin.w);
                }
            } else {
                std::vector<uint16_t> full_w((size_t)full_N * (size_t)full_K);
                store.read_tensor(wtv, full_w.data());
                std::vector<uint16_t> sub_w((size_t)N * (size_t)K);
                for (int r = 0; r < N; ++r) {
                    std::memcpy(sub_w.data() + (size_t)r * (size_t)K,
                                full_w.data() + (size_t)(row_off + r) * (size_t)full_K + (size_t)col_off,
                                (size_t)K * sizeof(uint16_t));
                }
                const size_t bytes = sub_w.size() * sizeof(uint16_t);
                if (on_host) {
                    lin.w = alloc_host(bytes);
                    std::memcpy(lin.w, sub_w.data(), bytes);
                } else {
                    lin.w = alloc_dev(bytes);
                    l0_.h2d(lin.w, sub_w.data(), bytes);
                    l0_.sync();
                }
            }
        } else {
            throw std::runtime_error("hy41_dfly: unsupported dtype " + wtv.dtype + " at " + prefix);
        }
        return lin;
    };

    auto load_int4_g128 = [&](const std::string& prefix, int expect_full_n, int expect_k,
                              int row_off = 0, int row_cnt = -1) -> Hy41DflyInt4Linear {
        Hy41DflyInt4Linear lin;
        const auto& ptv = store.get(prefix + ".weight_packed");
        const auto& stv = store.get(prefix + ".weight_scale");
        if (ptv.dtype != "I32" || stv.dtype != "BF16") {
            throw std::runtime_error("hy41_dfly: INT4 g128 linear " + prefix + " must be I32 packed + BF16 scale");
        }
        if (ptv.shape.size() != 2 || stv.shape.size() != 2) {
            throw std::runtime_error("hy41_dfly: INT4 g128 linear " + prefix + " must be 2D");
        }
        const int full_N = (int)ptv.shape[0];
        const int K = (int)ptv.shape[1] * 8;
        if (full_N != expect_full_n || K != expect_k || (K & 127) != 0) {
            throw std::runtime_error("hy41_dfly: INT4 g128 shape mismatch at " + prefix);
        }
        if ((int)stv.shape[0] != full_N || (int)stv.shape[1] != (K / 128)) {
            throw std::runtime_error("hy41_dfly: INT4 g128 scale shape mismatch at " + prefix);
        }
        const int N = (row_cnt > 0) ? row_cnt : full_N;
        if (row_off < 0 || row_off + N > full_N) {
            throw std::runtime_error("hy41_dfly: INT4 g128 row slice out of bounds at " + prefix);
        }
        lin.N = N;
        lin.K = K;
        if (row_off == 0 && N == full_N) {
            lin.w_packed = alloc_dev(ptv.nbytes);
            lin.w_scale = alloc_dev(stv.nbytes);
            stream.upload(store, ptv, lin.w_packed);
            stream.upload(store, stv, lin.w_scale);
        } else {
            const size_t k_words = (size_t)(K / 8);
            const size_t k_groups = (size_t)(K / 128);
            std::vector<uint32_t> full_p((size_t)full_N * k_words);
            std::vector<uint16_t> full_s((size_t)full_N * k_groups);
            store.read_tensor(ptv, full_p.data());
            store.read_tensor(stv, full_s.data());
            const size_t p_bytes = (size_t)N * k_words * sizeof(uint32_t);
            const size_t s_bytes = (size_t)N * k_groups * sizeof(uint16_t);
            lin.w_packed = alloc_dev(p_bytes);
            lin.w_scale = alloc_dev(s_bytes);
            l0_.h2d(lin.w_packed, full_p.data() + (size_t)row_off * k_words, p_bytes);
            l0_.h2d(lin.w_scale, full_s.data() + (size_t)row_off * k_groups, s_bytes);
            l0_.sync();
        }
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

    // 2. 5 DFly decoder layers (head-sharded MLA & inter-sharded dense MLP when tp_size_ == 2)
    const int n_layers = cfg_.dfly.num_hidden_layers;
    const int qk_dim = cfg_.qk_head_dim();
    const int kvb_per_head = cfg_.qk_nope_head_dim + cfg_.v_head_dim;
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
        lw.q_b_proj = load_linear(p + ".self_attn.q_b_proj", true,
                                  head_offset_ * qk_dim, local_heads_ * qk_dim);
        lw.kv_a_proj_with_mqa = load_linear(p + ".self_attn.kv_a_proj_with_mqa", false);
        lw.kv_a_layernorm = upload_tensor(p + ".self_attn.kv_a_layernorm.weight", "BF16");
        {
            const auto& ktv = store.get(p + ".self_attn.kv_b_proj.weight");
            if (ktv.dtype != "BF16" || ktv.shape.size() != 2) {
                throw std::runtime_error("hy41_dfly: expected 2D BF16 kv_b_proj.weight");
            }
            const int full_N = (int)ktv.shape[0];
            const int kv_lora = (int)ktv.shape[1];
            const int nope_d = cfg_.qk_nope_head_dim;
            const int v_d = cfg_.v_head_dim;
            const int head_stride = nope_d + v_d;
            std::vector<uint16_t> full((size_t)full_N * (size_t)kv_lora);
            store.read_tensor(ktv, full.data());
            const uint16_t* slice = full.data() + (size_t)(head_offset_ * kvb_per_head) * (size_t)kv_lora;
            std::vector<uint16_t> wk_t((size_t)local_heads_ * (size_t)kv_lora * (size_t)nope_d);
            std::vector<uint16_t> wv((size_t)local_heads_ * (size_t)v_d * (size_t)kv_lora);
            for (int h = 0; h < local_heads_; ++h) {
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
        lw.linear_gate = load_linear(p + ".self_attn.linear_gate", true,
                                     head_offset_ * cfg_.v_head_dim, local_heads_ * cfg_.v_head_dim);
        lw.o_proj = load_linear(p + ".self_attn.o_proj", true,
                                0, -1,
                                head_offset_ * cfg_.v_head_dim, local_heads_ * cfg_.v_head_dim);

        // Promote BF16 learnable_sink_param -> F32 and head-slice for TP=2.
        const auto& sink_tv = store.get(p + ".self_attn.learnable_sink_param");
        std::vector<float> sink_full((size_t)cfg_.num_attention_heads);
        if (sink_tv.dtype == "F32") {
            if (sink_tv.nbytes != sink_full.size() * sizeof(float)) {
                throw std::runtime_error("hy41_dfly: learnable_sink_param size mismatch");
            }
            store.read_tensor(sink_tv, sink_full.data());
        } else if (sink_tv.dtype == "BF16") {
            const size_t n_h = sink_tv.nbytes / sizeof(uint16_t);
            if (n_h != sink_full.size()) {
                throw std::runtime_error("hy41_dfly: learnable_sink_param size mismatch");
            }
            std::vector<uint16_t> bf(n_h);
            store.read_tensor(sink_tv, bf.data());
            for (size_t k = 0; k < n_h; ++k) sink_full[k] = hy41_bf16_to_f32(bf[k]);
        } else {
            throw std::runtime_error("hy41_dfly: unsupported learnable_sink_param dtype " + sink_tv.dtype);
        }
        lw.learnable_sink = alloc_dev((size_t)local_heads_ * sizeof(float));
        l0_.h2d(lw.learnable_sink, sink_full.data() + head_offset_, (size_t)local_heads_ * sizeof(float));
        l0_.sync();

        lw.mlp_gate = load_linear(p + ".mlp.gate_proj", true, inter_offset_, local_inter_);
        lw.mlp_up = load_linear(p + ".mlp.up_proj", true, inter_offset_, local_inter_);
        lw.mlp_down = load_linear(p + ".mlp.down_proj", true, 0, -1, inter_offset_, local_inter_);
    }

    // 3. Final norm + optional private FP8 lm_head (vocab-sharded on TP=2, optionally pinned Host USM)
    final_norm_ = upload_tensor(root + "final_norm.weight", "BF16");
    if (cfg_.dfly.has_own_lm_head && store.has(root + "lm_head.weight")) {
        dfly_lm_head_ = load_linear(root + "lm_head", true,
                                    vocab_offset_, local_vocab_,
                                    0, -1,
                                    opt_.offload_lm_head_host);
    } else if (!shared_lm_head_bf16_) {
        throw std::runtime_error("hy41_dfly: neither own lm_head nor shared target lm_head available");
    }

    // 4. Optional INT4 g128 logit_correction (out_proj vocab-sharded on TP=2)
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
        lc_out_proj_ = load_int4_g128(lc + "out_proj", V, lc_rank, vocab_offset_, local_vocab_);
        lc_slot_scale_ = upload_tensor(lc + "slot_scale", "BF16");
    }
    l0_.sync();
}

void Hy41DflyDrafter::alloc_scratch() {
    auto alloc_dev = [&](size_t bytes) -> void* {
        const size_t sz = std::max<size_t>(bytes, 64);
        void* p = l0_.alloc_device(sz);
        owned_dev_ptrs_.push_back(p);
        vram_bytes_ += sz;
        return p;
    };
    auto alloc_host = [&](size_t bytes) -> void* {
        const size_t sz = std::max<size_t>(bytes, 64);
        void* p = l0_.alloc_host(sz, 64);
        owned_host_ptrs_.push_back(p);
        host_bytes_ += sz;
        return p;
    };

    const int B = cfg_.dfly.block_size;
    const int H = cfg_.hidden_size;
    const int n_layers = cfg_.dfly.num_hidden_layers;
    const int topk_w = cfg_.dfly.target_index_topk;

    d_draft_ids_ = alloc_dev((size_t)B * sizeof(int32_t));
    d_hidden_ = alloc_dev((size_t)B * (size_t)H * sizeof(uint16_t));
    d_norm_ = alloc_dev((size_t)B * (size_t)H * sizeof(uint16_t));
    d_fuse_cat_ = alloc_dev((size_t)(2 * H) * sizeof(uint16_t));
    d_fuse_out_ = alloc_dev((size_t)H * sizeof(uint16_t));

    d_q_a_ = alloc_dev((size_t)B * (size_t)cfg_.q_lora_rank * sizeof(uint16_t));
    d_q_a_norm_ = alloc_dev((size_t)B * (size_t)cfg_.q_lora_rank * sizeof(uint16_t));
    d_q_b_ = alloc_dev((size_t)B * (size_t)local_heads_ * (size_t)cfg_.qk_head_dim() * sizeof(uint16_t));
    d_q_full_ = alloc_dev((size_t)B * (size_t)local_heads_ * (size_t)cfg_.kv_latent_dim() * sizeof(uint16_t));
    d_kv_a_ = alloc_dev((size_t)B * (size_t)cfg_.kv_latent_dim() * sizeof(uint16_t));
    d_kv_norm_ = alloc_dev((size_t)B * (size_t)cfg_.kv_lora_rank * sizeof(uint16_t));
    d_attn_gate_ = alloc_dev((size_t)B * (size_t)local_heads_ * (size_t)cfg_.v_head_dim * sizeof(uint16_t));
    d_attn_latent_ = alloc_dev((size_t)B * (size_t)local_heads_ * (size_t)cfg_.kv_lora_rank * sizeof(uint16_t));
    d_mla_split_meta_ = alloc_dev((size_t)B * (size_t)local_heads_ * 16u * 2u * sizeof(float));
    d_mla_split_acc_ = alloc_dev((size_t)B * (size_t)local_heads_ * 16u * 512u * sizeof(float));
    d_attn_out_ = alloc_dev((size_t)B * (size_t)local_heads_ * (size_t)cfg_.v_head_dim * sizeof(uint16_t));
    d_sub_out_ = alloc_dev((size_t)B * (size_t)H * sizeof(uint16_t));
    d_sub_norm_ = alloc_dev((size_t)B * (size_t)H * sizeof(uint16_t));

    d_mlp_g_ = alloc_dev((size_t)B * (size_t)local_inter_ * sizeof(uint16_t));
    d_mlp_u_ = alloc_dev((size_t)B * (size_t)local_inter_ * sizeof(uint16_t));
    d_mlp_act_ = alloc_dev((size_t)B * (size_t)local_inter_ * sizeof(uint16_t));

    d_idx_table_ = alloc_dev((size_t)B * (size_t)topk_w * sizeof(int32_t));
    d_idx_lens_ = alloc_dev((size_t)B * sizeof(int32_t));

    const int n_slots = std::max(1, B - 1);
    d_base_logits_ = alloc_dev((size_t)n_slots * (size_t)local_vocab_ * sizeof(float));
    d_step_logits_ = alloc_dev((size_t)local_vocab_ * sizeof(float));

    d_lc_cat_ = alloc_dev((size_t)(2 * H) * sizeof(uint16_t));
    d_lc_act_ = alloc_dev((size_t)cfg_.dfly.logit_correction_intermediate_size * sizeof(uint16_t));
    d_lc_low_ = alloc_dev((size_t)cfg_.dfly.logit_correction_rank * sizeof(uint16_t));

    const size_t full_wg = (size_t)((cfg_.vocab_size + 255) / 256);
    const size_t wg_elems = std::max<size_t>(4096u, (size_t)kMaxVerifyRows * full_wg);
    d_wg_max_val_ = alloc_dev(wg_elems * sizeof(float));
    d_wg_max_idx_ = alloc_dev(wg_elems * sizeof(int32_t));
    d_verify_preds_ = alloc_dev((size_t)kMaxVerifyRows * sizeof(int32_t));
    d_verify_vals_ = alloc_dev((size_t)kMaxVerifyRows * sizeof(float));

    // Pinned Host USM scratch (zero-sync GPU-readable / GPU-writable)
    h_draft_ids_ = static_cast<int32_t*>(alloc_host((size_t)B * sizeof(int32_t)));
    h_src_idx_rows_ = static_cast<int32_t*>(alloc_host((size_t)n_layers * (size_t)topk_w * sizeof(int32_t)));
    h_src_idx_lens_ = static_cast<int32_t*>(alloc_host((size_t)n_layers * sizeof(int32_t)));
    h_verify_drafts_ = static_cast<int32_t*>(alloc_host((size_t)kMaxVerifyRows * sizeof(int32_t)));
    h_verify_meta_ = static_cast<int32_t*>(alloc_host((size_t)(kMaxVerifyRows + 4) * sizeof(int32_t)));
    h_argmax_vals_ = static_cast<float*>(alloc_host((size_t)kMaxVerifyRows * sizeof(float)));
    h_argmax_ids_ = static_cast<int32_t*>(alloc_host((size_t)kMaxVerifyRows * sizeof(int32_t)));
    h_tp2_prev_tok_ = static_cast<int32_t*>(alloc_host(sizeof(int32_t)));
}

void Hy41DflyDrafter::launch_linear(const Hy41DflyLinear& lin, void* x, void* y, int M) {
    static const bool no_dfly_xmx_m8 = env_flag_on("XE_HY41_NO_DFLY_XMX_M8");
    static const bool use_dfly_f16_dpas = !env_flag_on("XE_HY41_NO_DFLY_F16_DPAS");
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
        } else if (M >= 4 && lin.scale_f32 && use_dfly_f16_dpas && k_dfly_fp8_xmx_f16_m8_ != nullptr && !no_dfly_xmx_m8) {
            const uint32_t gx = (uint32_t)((lin.N + 63) / 64);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            const int out_f32 = 0;
            l0_.launch(k_dfly_fp8_xmx_f16_m8_, gx, gy, 1, 64, 1, 1,
                       x, lin.w, lin.scale_f32, y, M, lin.N, lin.K, out_f32);
        } else if (M >= 4 && lin.scale_f32 && k_dfly_fp8_xmx_m8_ != nullptr && !no_dfly_xmx_m8) {
            const uint32_t gx = (uint32_t)((lin.N + 63) / 64);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            const int out_f32 = 0;
            l0_.launch(k_dfly_fp8_xmx_m8_, gx, gy, 1, 64, 1, 1,
                       x, lin.w, lin.scale_f32, y, M, lin.N, lin.K, out_f32);
        } else if (M > 1) {
            const uint32_t gx = (uint32_t)((lin.N + 7) / 8);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            l0_.launch(k_dfly_fp8_linear_mr_, gx, gy, 1, 128, 1, 1,
                       x, lin.w, lin.scale, y, M, lin.N, lin.K);
        } else {
            const uint32_t gx = (uint32_t)((lin.N + 7) / 8);
            l0_.launch(k_fp8_linear_, gx, (uint32_t)M, 1, 128, 1, 1,
                       x, lin.w, lin.scale, y, M, lin.N, lin.K);
        }
    } else {
        static const bool no_bf16_xmx_m8 = env_flag_on("XE_HY41_NO_BF16_XMX_M8");
        static const bool no_bf16_k16 = env_flag_on("XE_HY41_NO_BF16_K16");
        if (M >= 2 && M <= 16 && lin.K >= 512 && k_bf16_xmx_m8_k16_ != nullptr && !no_bf16_k16 && !no_bf16_xmx_m8) {
            const uint32_t gx = (uint32_t)((lin.N + 15) / 16);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            const int has_b = 0;
            const int out_f32 = 0;
            l0_.launch(k_bf16_xmx_m8_k16_, gx, gy, 1, 256, 1, 1,
                       x, lin.w, d_dummy_, y, M, lin.N, lin.K, has_b, out_f32);
        } else if (M >= 2 && M <= 16 && k_bf16_xmx_m8_ != nullptr && !no_bf16_xmx_m8) {
            const uint32_t gx = (uint32_t)((lin.N + 15) / 16);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            const int has_b = 0;
            const int out_f32 = 0;
            l0_.launch(k_bf16_xmx_m8_, gx, gy, 1, 64, 1, 1,
                       x, lin.w, d_dummy_, y, M, lin.N, lin.K, has_b, out_f32);
        } else if (M > 1 && (lin.K & 31) == 0) {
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

void Hy41DflyDrafter::run_layer(int layer_idx,
                                int B,
                                int kv_len,
                                int n_splits,
                                void* target_kv_cache,
                                int use_indices,
                                void* src_idx_row,
                                void* src_idx_len) {
    const auto& lw = layers_[(size_t)layer_idx];
    const int H = cfg_.hidden_size;
    const int n_heads = local_heads_;
    const int qk_dim = cfg_.qk_head_dim();
    const int kv_dim = cfg_.kv_latent_dim();
    const float eps = cfg_.dfly.rms_norm_eps;
    void* step_meta = graph_cache_.meta();
    static const bool no_h1_mla = env_flag_on("XE_HY41_NO_H1_MLA");
    static const bool no_dfly_xmx = env_flag_on("XE_HY41_NO_DFLY_XMX");
    static const bool no_mla_absorb_xmx_m8 = env_flag_on("XE_HY41_NO_MLA_ABSORB_XMX_M8");

    // 1. Attention sub-layer: input_layernorm -> Gated Absorbed MLA (reusing target DSA KV cache)
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
               d_hidden_, lw.input_layernorm, d_norm_, H, H, H, eps);

    launch_linear(lw.q_a_proj, d_norm_, d_q_a_, B);
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
               d_q_a_, lw.q_a_layernorm, d_q_a_norm_, cfg_.q_lora_rank, cfg_.q_lora_rank, cfg_.q_lora_rank, eps);
    launch_linear(lw.q_b_proj, d_q_a_norm_, d_q_b_, B);

    // Write draft block's KV latent into target DSA layer's KV cache at [pos .. pos + B - 1]
    // (subsequent target verification overwrites these exact slots cleanly).
    launch_linear(lw.kv_a_proj_with_mqa, d_norm_, d_kv_a_, B);
    {
        const int ring_cap = 0;  // target DSA KV cache is linear [0 .. max_seq)
        if (k_kv_norm_rope_store_dynpos_ != nullptr) {
            l0_.launch(k_kv_norm_rope_store_dynpos_, (uint32_t)B, 1, 1, 128, 1, 1,
                       d_kv_a_, lw.kv_a_layernorm, d_inv_freq_dsa_, target_kv_cache, step_meta,
                       cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, ring_cap, eps);
        } else {
            l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
                       d_kv_a_, lw.kv_a_layernorm, d_kv_norm_, cfg_.kv_lora_rank, kv_dim, cfg_.kv_lora_rank, eps);
            const int total = B * kv_dim;
            l0_.launch(k_kv_store_meta_, (uint32_t)((total + 127) / 128), 1, 1, 128, 1, 1,
                       d_kv_norm_, d_kv_a_, d_inv_freq_dsa_, target_kv_cache, step_meta, B,
                       cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, ring_cap);
        }
    }

    launch_linear(lw.linear_gate, d_norm_, d_attn_gate_, B);
    // Fused multi-row coalesced W_k^T absorb + Q RoPE (Zero-SLM M<=8 XMX DPAS when B>=4, else scalar MR!)
    if (B >= 4 && B <= 16 && k_mla_absorb_q_rope_t_xmx_m8_dynpos_ != nullptr && !no_dfly_xmx && !no_mla_absorb_xmx_m8) {
        const uint32_t gx = (uint32_t)((cfg_.kv_lora_rank + 31) / 32);
        const uint32_t gy = (uint32_t)((B + 7) / 8);
        l0_.launch(k_mla_absorb_q_rope_t_xmx_m8_dynpos_, gx, gy, (uint32_t)n_heads, 32, 1, 1,
                   d_q_b_, lw.kv_b_wk_t, d_inv_freq_dsa_, d_q_full_, step_meta, B, n_heads,
                   cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.kv_lora_rank);
    } else if (k_mla_absorb_q_rope_t_mr_dynpos_ != nullptr) {
        const uint32_t gx = (uint32_t)((cfg_.kv_lora_rank + 31) / 32);
        const uint32_t gz = (uint32_t)((B + 7) / 8);
        l0_.launch(k_mla_absorb_q_rope_t_mr_dynpos_, gx, (uint32_t)n_heads, gz, 128, 1, 1,
                   d_q_b_, lw.kv_b_wk_t, d_inv_freq_dsa_, d_q_full_, step_meta, B, n_heads,
                   cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, cfg_.kv_lora_rank);
    } else {
        throw std::runtime_error("hy41_dfly: missing hy41_mla_absorb_q_rope_t_mr_dynpos_bf16 kernel");
    }

    const int layer_use_idx = (use_indices && src_idx_row && src_idx_len) ? 1 : 0;
    if (layer_use_idx) {
        l0_.launch(k_build_idx_table_, (uint32_t)B, 1, 1, 128, 1, 1,
                   src_idx_row, src_idx_len, step_meta, d_idx_table_, d_idx_lens_,
                   B, cfg_.dfly.target_index_topk);
    }

    const float attn_scale = 1.0f / std::sqrt((float)qk_dim);
    const int ring_cap = 0;
    if (cfg_.kv_lora_rank == 512 && cfg_.qk_rope_head_dim == 64 && (n_heads % 8) == 0) {
        if (!layer_use_idx && kv_len <= 128 && k_mla_attn_h1_single_dynpos_ != nullptr && !no_h1_mla) {
            l0_.launch(k_mla_attn_h1_single_dynpos_, (uint32_t)n_heads, (uint32_t)B, 1, 128, 1, 1,
                       d_q_full_, target_kv_cache, lw.learnable_sink, d_idx_table_, d_idx_lens_, d_attn_latent_,
                       step_meta, B, n_heads, ring_cap, cfg_.sliding_window,
                       layer_use_idx, cfg_.dfly.target_index_topk, attn_scale);
        } else {
            l0_.launch(k_mla_attn_g8_split_meta_, (uint32_t)(n_heads / 8), (uint32_t)n_splits, (uint32_t)B, 128, 1, 1,
                       d_q_full_, target_kv_cache, d_idx_table_, d_idx_lens_,
                       d_mla_split_meta_, d_mla_split_acc_, step_meta,
                       B, n_heads, ring_cap, cfg_.sliding_window,
                       layer_use_idx, cfg_.dfly.target_index_topk, n_splits, attn_scale);
            l0_.launch(k_mla_attn_g8_reduce_, (uint32_t)(B * n_heads), 1, 1, 128, 1, 1,
                       d_mla_split_meta_, d_mla_split_acc_, lw.learnable_sink, d_attn_latent_,
                       n_heads, n_splits);
        }
    } else {
        l0_.launch(k_mla_attn_, (uint32_t)(B * n_heads), 1, 1, 128, 1, 1,
                   d_q_full_, target_kv_cache, lw.learnable_sink, d_idx_table_, d_idx_lens_, d_attn_latent_,
                   graph_cache_.meta()->pos, B, n_heads, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                   ring_cap, cfg_.sliding_window, layer_use_idx, cfg_.dfly.target_index_topk, attn_scale);
    }

    const int zero_nope_dim = 0;
    static const bool no_mla_out_xmx_m8 = env_flag_on("XE_HY41_NO_MLA_OUT_XMX_M8");
    if (B > 16 && k_mla_out_gate_xmx_ != nullptr && !no_dfly_xmx) {
        l0_.launch(k_mla_out_gate_xmx_,
                   (uint32_t)((cfg_.v_head_dim + 63) / 64), (uint32_t)((B + 31) / 32), (uint32_t)n_heads,
                   128, 1, 1,
                   d_attn_latent_, lw.kv_b_wv, d_attn_gate_, d_attn_out_,
                   B, n_heads, zero_nope_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);
    } else if (B >= 4 && k_mla_out_gate_xmx_m8_ != nullptr && !no_dfly_xmx && !no_mla_out_xmx_m8) {
        l0_.launch(k_mla_out_gate_xmx_m8_,
                   (uint32_t)((cfg_.v_head_dim + 31) / 32), (uint32_t)((B + 7) / 8), (uint32_t)n_heads,
                   32, 1, 1,
                   d_attn_latent_, lw.kv_b_wv, d_attn_gate_, d_attn_out_,
                   B, n_heads, zero_nope_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);
    } else if (B >= 4 && k_mla_out_gate_xmx_ != nullptr && !no_dfly_xmx) {
        l0_.launch(k_mla_out_gate_xmx_,
                   (uint32_t)((cfg_.v_head_dim + 63) / 64), (uint32_t)((B + 31) / 32), (uint32_t)n_heads,
                   128, 1, 1,
                   d_attn_latent_, lw.kv_b_wv, d_attn_gate_, d_attn_out_,
                   B, n_heads, zero_nope_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);
    } else {
        l0_.launch(k_mla_out_gate_, (uint32_t)((cfg_.v_head_dim + 7) / 8), (uint32_t)(B * n_heads), 1, 128, 1, 1,
                   d_attn_latent_, lw.kv_b_wv, d_attn_gate_, d_attn_out_,
                   B, n_heads, zero_nope_dim, cfg_.v_head_dim, cfg_.kv_lora_rank);
    }
    launch_linear(lw.o_proj, d_attn_out_, d_sub_out_, B);

    if (tp_size_ > 1) {
        opt_.tp_comm->allreduce_bf16_l0(l0_, tp_rank_, *opt_.tp_state, d_sub_out_, B, H,
                                        k_tp2_ar_p2p_, k_tp2_barrier_, k_add_bf16_);
    }

    void* attn_res = d_sub_out_;
    if (lw.post_proj_norm) {
        l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
                   d_sub_out_, lw.post_proj_norm, d_sub_norm_, H, H, H, eps);
        attn_res = d_sub_norm_;
    }
    const int bh = B * H;
    l0_.launch(k_add_bf16_, (uint32_t)((bh + 127) / 128), 1, 1, 128, 1, 1,
               d_hidden_, attn_res, d_hidden_, bh);

    // 2. Dense FP8 SwiGLU MLP sub-layer (local_inter = 9216 / tp_size, plain unclamped SwiGLU)
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
               d_hidden_, lw.post_attention_layernorm, d_norm_, H, H, H, eps);
    static const bool use_dfly_f16_dpas = !env_flag_on("XE_HY41_NO_DFLY_F16_DPAS");
    static const bool no_dfly_xmx_m8_mlp = env_flag_on("XE_HY41_NO_DFLY_XMX_M8");
    if (use_dfly_f16_dpas && !no_dfly_xmx_m8_mlp && k_dfly_fp8_gu_swiglu_xmx_f16_m8_ != nullptr &&
        B >= 4 && B <= 16 && lw.mlp_gate.is_fp8 && lw.mlp_up.is_fp8 &&
        lw.mlp_gate.scale_f32 && lw.mlp_up.scale_f32 &&
        lw.mlp_gate.N == local_inter_ && lw.mlp_up.N == local_inter_ &&
        lw.mlp_gate.K == H && lw.mlp_up.K == H && (H & 127) == 0) {
        const uint32_t gx = (uint32_t)((local_inter_ + 63) / 64);
        const uint32_t gy = (uint32_t)((B + 7) / 8);
        l0_.launch(k_dfly_fp8_gu_swiglu_xmx_f16_m8_, gx, gy, 1, 64, 1, 1,
                   d_norm_, lw.mlp_gate.w, lw.mlp_gate.scale_f32,
                   lw.mlp_up.w, lw.mlp_up.scale_f32, d_mlp_act_, B, local_inter_, H);
    } else {
        launch_linear(lw.mlp_gate, d_norm_, d_mlp_g_, B);
        launch_linear(lw.mlp_up, d_norm_, d_mlp_u_, B);
        const int bi = B * local_inter_;
        l0_.launch(k_swiglu_, (uint32_t)((bi + 127) / 128), 1, 1, 128, 1, 1,
                   d_mlp_g_, d_mlp_u_, d_mlp_act_, bi);
    }
    launch_linear(lw.mlp_down, d_mlp_act_, d_sub_out_, B);
    if (tp_size_ > 1) {
        opt_.tp_comm->allreduce_bf16_l0(l0_, tp_rank_, *opt_.tp_state, d_sub_out_, B, H,
                                        k_tp2_ar_p2p_, k_tp2_barrier_, k_add_bf16_);
    }
    l0_.launch(k_add_bf16_, (uint32_t)((bh + 127) / 128), 1, 1, 128, 1, 1,
               d_hidden_, d_sub_out_, d_hidden_, bh);
}

void Hy41DflyDrafter::enqueue_backbone_and_lm_head(int B,
                                                   int kv_len,
                                                   int n_splits,
                                                   int n_drafts,
                                                   void* target_hidden_dev,
                                                   const std::vector<void*>& target_kv_caches,
                                                   int use_indices,
                                                   const std::vector<void*>& src_idx_rows,
                                                   const std::vector<void*>& src_idx_lens) {
    const int H = cfg_.hidden_size;
    const int V = local_vocab_;
    const float eps = cfg_.dfly.rms_norm_eps;
    void* block_ids_ptr = graph_cache_.meta()->tok_ids;

    // 1. Embed [anchor_tok, mask_tok, ..., mask_tok] from pinned Hy41StepMeta::tok_ids -> d_hidden_ [B, H]
    const int bh = B * H;
    l0_.launch(k_embed_block_, (uint32_t)((bh + 127) / 128), 1, 1, 128, 1, 1,
               block_ids_ptr, embed_tokens_, d_hidden_, H, B);

    // 2. mtp_fusion (fuse012): fuse anchor embedding + target_hidden into slots 0, 1, 2
    l0_.launch(k_fuse012_prep_, 2, 1, 1, 128, 1, 1,
               d_hidden_, target_hidden_dev, fuse_enorm_, fuse_hnorm_, d_fuse_cat_, H, eps);
    launch_linear(fuse_eh_proj_, d_fuse_cat_, d_fuse_out_, 1);
    l0_.launch(k_fuse012_apply_, (uint32_t)((H + 127) / 128), 1, 1, 128, 1, 1,
               d_hidden_, d_fuse_out_, fuse_gate0_,
               use_fuse012_ ? fuse_gate1_ : d_dummy_,
               use_fuse012_ ? fuse_gate2_ : d_dummy_,
               H, B, use_fuse012_ ? 1 : 0);

    // 3. Run the 5 DFly layers reusing target DSA KV caches [25, 29, 33, 37, 41]
    const int n_layers = cfg_.dfly.num_hidden_layers;
    for (int i = 0; i < n_layers; ++i) {
        void* row_ptr = (use_indices && i < (int)src_idx_rows.size()) ? src_idx_rows[(size_t)i] : nullptr;
        void* len_ptr = (use_indices && i < (int)src_idx_lens.size()) ? src_idx_lens[(size_t)i] : nullptr;
        run_layer(i, B, kv_len, n_splits, target_kv_caches[(size_t)i], use_indices, row_ptr, len_ptr);
    }

    // 4. Final RMSNorm over all B rows -> d_norm_ [B, H]
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 128, 1, 1,
               d_hidden_, final_norm_, d_norm_, H, H, H, eps);

    // 5. Batched lm_head over draft slots -> d_base_logits_ [n_drafts, local_vocab_] FP32.
    const int row_base = cfg_.dfly.sample_from_anchor ? 0 : 1;
    void* draft_hidden_base = static_cast<uint16_t*>(d_norm_) + (size_t)row_base * (size_t)H;
    static const bool no_dfly_xmx_m8 = env_flag_on("XE_HY41_NO_DFLY_XMX_M8");
    static const bool use_dfly_f16_dpas = !env_flag_on("XE_HY41_NO_DFLY_F16_DPAS");
    if (dfly_lm_head_.w) {
        if (dfly_lm_head_.is_fp8 && n_drafts >= 128 && dfly_lm_head_.scale_f32 && k_fp8_xmx_512_ != nullptr &&
            (H % 64) == 0 && (((uintptr_t)draft_hidden_base & 63u) == 0) && (((uintptr_t)dfly_lm_head_.w & 63u) == 0)) {
            const uint32_t gx = (uint32_t)((V + 127) / 128);
            const uint32_t gy = (uint32_t)((n_drafts + 255) / 256);
            const int out_f32 = 1;
            l0_.launch(k_fp8_xmx_512_, gx, gy, 1, 512, 1, 1,
                       draft_hidden_base, dfly_lm_head_.w, dfly_lm_head_.scale_f32, d_base_logits_,
                       n_drafts, V, H, out_f32);
        } else if (dfly_lm_head_.is_fp8 && n_drafts > 16 && dfly_lm_head_.scale_f32) {
            const uint32_t gx = (uint32_t)((V + 63) / 64);
            const uint32_t gy = (uint32_t)((n_drafts + 31) / 32);
            const int out_f32 = 1;
            l0_.launch(k_fp8_xmx_, gx, gy, 1, 128, 1, 1,
                       draft_hidden_base, dfly_lm_head_.w, dfly_lm_head_.scale_f32, d_base_logits_,
                       n_drafts, V, H, out_f32);
        } else if (dfly_lm_head_.is_fp8 && n_drafts >= 4 && dfly_lm_head_.scale_f32 &&
                   use_dfly_f16_dpas && k_dfly_fp8_xmx_f16_m8_ != nullptr && !no_dfly_xmx_m8) {
            const uint32_t gx = (uint32_t)((V + 63) / 64);
            const uint32_t gy = (uint32_t)((n_drafts + 7) / 8);
            const int out_f32 = 1;
            l0_.launch(k_dfly_fp8_xmx_f16_m8_, gx, gy, 1, 64, 1, 1,
                       draft_hidden_base, dfly_lm_head_.w, dfly_lm_head_.scale_f32, d_base_logits_,
                       n_drafts, V, H, out_f32);
        } else if (dfly_lm_head_.is_fp8 && n_drafts >= 4 && dfly_lm_head_.scale_f32 &&
                   k_dfly_fp8_xmx_m8_ != nullptr && !no_dfly_xmx_m8) {
            const uint32_t gx = (uint32_t)((V + 63) / 64);
            const uint32_t gy = (uint32_t)((n_drafts + 7) / 8);
            const int out_f32 = 1;
            l0_.launch(k_dfly_fp8_xmx_m8_, gx, gy, 1, 64, 1, 1,
                       draft_hidden_base, dfly_lm_head_.w, dfly_lm_head_.scale_f32, d_base_logits_,
                       n_drafts, V, H, out_f32);
        } else if (dfly_lm_head_.is_fp8 && n_drafts > 1) {
            const uint32_t gx = (uint32_t)((V + 7) / 8);
            const uint32_t gy = (uint32_t)((n_drafts + 7) / 8);
            l0_.launch(k_dfly_fp8_lm_head_mr_, gx, gy, 1, 128, 1, 1,
                       draft_hidden_base, dfly_lm_head_.w, dfly_lm_head_.scale, d_base_logits_,
                       n_drafts, V, H);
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
}

void Hy41DflyDrafter::enqueue_logit_correction_tp1(int B, int n_drafts) {
    (void)B;
    const int H = cfg_.hidden_size;
    const int V = local_vocab_;
    const float eps = cfg_.dfly.rms_norm_eps;
    const int row_base = cfg_.dfly.sample_from_anchor ? 0 : 1;
    const int n_wg = (V + 1023) / 1024;
    const int n_wg_lc = (V + 255) / 256;
    const int lc_inter = cfg_.dfly.logit_correction_intermediate_size;
    const int lc_rank = cfg_.dfly.logit_correction_rank;
    const bool use_lc = cfg_.dfly.enable_logit_correction && (lc_out_proj_.w_packed != nullptr);

    static const bool no_fused_lc = env_flag_on("XE_HY41_NO_FUSED_LC_ARGMAX");
    const bool use_fused_lc_argmax = (k_lc_out_add_argmax_s1_ != nullptr && !no_fused_lc);

    for (int s = 0; s < n_drafts; ++s) {
        void* base_row = static_cast<float*>(d_base_logits_) + (size_t)s * (size_t)V;
        void* logits_for_argmax = base_row;
        const int lc_slot = cfg_.dfly.sample_from_anchor ? (s - 1) : s;
        bool did_s1 = false;
        if (use_lc && lc_slot >= 0 && lc_slot < cfg_.dfly.logit_correction_num_slots) {
            void* h_row = static_cast<uint16_t*>(d_norm_) + (size_t)(s + row_base) * (size_t)H;
            void* prev_ptr = (s == 0)
                ? static_cast<void*>(graph_cache_.meta()->tok_ids)
                : static_cast<void*>(static_cast<int32_t*>(d_draft_ids_) + (s - 1));
            l0_.launch(k_lc_prep_, 2, 1, 1, 128, 1, 1,
                       h_row, prev_ptr, embed_tokens_, lc_hidden_norm_, lc_embed_norm_, d_lc_cat_, H, eps);
            l0_.launch(k_lc_gate_up_, (uint32_t)((lc_inter + 7) / 8), 1, 1, 64, 1, 1,
                       d_lc_cat_, lc_gate_proj_.w_packed, lc_gate_proj_.w_scale,
                       lc_up_proj_.w_packed, lc_up_proj_.w_scale, d_lc_act_, lc_inter, 2 * H);
            l0_.launch(k_lc_down_, (uint32_t)((lc_rank + 1) / 2), 1, 1, 32, 1, 1,
                       d_lc_act_, lc_down_proj_.w_packed, lc_down_proj_.w_scale, d_lc_low_, lc_rank, lc_inter);
            if (use_fused_lc_argmax) {
                l0_.launch(k_lc_out_add_argmax_s1_, (uint32_t)n_wg_lc, 1, 1, 128, 1, 1,
                           d_lc_low_, lc_out_proj_.w_packed, lc_out_proj_.w_scale, lc_slot_scale_,
                           base_row, d_wg_max_val_, d_wg_max_idx_, lc_slot, V, lc_rank);
                did_s1 = true;
            } else {
                l0_.launch(k_lc_out_add_, (uint32_t)((V + 7) / 8), 1, 1, 128, 1, 1,
                           d_lc_low_, lc_out_proj_.w_packed, lc_out_proj_.w_scale, lc_slot_scale_,
                           base_row, d_step_logits_, lc_slot, V, lc_rank);
                logits_for_argmax = d_step_logits_;
            }
        }
        void* dst_tok = static_cast<int32_t*>(d_draft_ids_) + s;
        if (!did_s1) {
            l0_.launch(k_argmax_s1_, (uint32_t)n_wg, 1, 1, 256, 1, 1,
                       logits_for_argmax, d_wg_max_val_, d_wg_max_idx_, V, n_wg);
        }
        const int s2_n_wg = did_s1 ? n_wg_lc : n_wg;
        l0_.launch(k_argmax_s2_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, dst_tok, s2_n_wg);
    }

    // Single 28-byte D2H into pinned Host USM (recordable inside L0 graph!)
    l0_.d2h(h_draft_ids_, d_draft_ids_, (size_t)n_drafts * sizeof(int32_t));
}

void Hy41DflyDrafter::enqueue_logit_correction_tp2_p2p(int B, int n_drafts) {
    (void)B;
    const int H = cfg_.hidden_size;
    const int V = local_vocab_;
    const float eps = cfg_.dfly.rms_norm_eps;
    const int row_base = cfg_.dfly.sample_from_anchor ? 0 : 1;
    const int n_wg = (V + 1023) / 1024;
    const int n_wg_lc = (V + 255) / 256;
    const int lc_inter = cfg_.dfly.logit_correction_intermediate_size;
    const int lc_rank = cfg_.dfly.logit_correction_rank;
    const bool use_lc = cfg_.dfly.enable_logit_correction && (lc_out_proj_.w_packed != nullptr);
    const auto& st = *opt_.tp_state;
    const int slot_stride_elems = static_cast<int>(st.slot_bytes / sizeof(uint16_t));
    static const bool no_fused_lc = env_flag_on("XE_HY41_NO_FUSED_LC_ARGMAX");
    const bool use_fused_lc_argmax = (k_lc_out_add_argmax_s1_ != nullptr && !no_fused_lc);

    for (int s = 0; s < n_drafts; ++s) {
        void* base_row = static_cast<float*>(d_base_logits_) + (size_t)s * (size_t)V;
        void* logits_for_argmax = base_row;
        const int lc_slot = cfg_.dfly.sample_from_anchor ? (s - 1) : s;
        bool did_s1 = false;
        if (use_lc && lc_slot >= 0 && lc_slot < cfg_.dfly.logit_correction_num_slots) {
            void* h_row = static_cast<uint16_t*>(d_norm_) + (size_t)(s + row_base) * (size_t)H;
            void* prev_ptr = (s == 0)
                ? static_cast<void*>(graph_cache_.meta()->tok_ids)
                : static_cast<void*>(static_cast<int32_t*>(d_draft_ids_) + (s - 1));
            l0_.launch(k_lc_prep_, 2, 1, 1, 128, 1, 1,
                       h_row, prev_ptr, embed_tokens_, lc_hidden_norm_, lc_embed_norm_, d_lc_cat_, H, eps);
            l0_.launch(k_lc_gate_up_, (uint32_t)((lc_inter + 7) / 8), 1, 1, 64, 1, 1,
                       d_lc_cat_, lc_gate_proj_.w_packed, lc_gate_proj_.w_scale,
                       lc_up_proj_.w_packed, lc_up_proj_.w_scale, d_lc_act_, lc_inter, 2 * H);
            l0_.launch(k_lc_down_, (uint32_t)((lc_rank + 1) / 2), 1, 1, 32, 1, 1,
                       d_lc_act_, lc_down_proj_.w_packed, lc_down_proj_.w_scale, d_lc_low_, lc_rank, lc_inter);
            if (use_fused_lc_argmax) {
                l0_.launch(k_lc_out_add_argmax_s1_, (uint32_t)n_wg_lc, 1, 1, 128, 1, 1,
                           d_lc_low_, lc_out_proj_.w_packed, lc_out_proj_.w_scale, lc_slot_scale_,
                           base_row, d_wg_max_val_, d_wg_max_idx_, lc_slot, V, lc_rank);
                did_s1 = true;
            } else {
                l0_.launch(k_lc_out_add_, (uint32_t)((V + 7) / 8), 1, 1, 128, 1, 1,
                           d_lc_low_, lc_out_proj_.w_packed, lc_out_proj_.w_scale, lc_slot_scale_,
                           base_row, d_step_logits_, lc_slot, V, lc_rank);
                logits_for_argmax = d_step_logits_;
            }
        }
        void* dst_tok = static_cast<int32_t*>(d_draft_ids_) + s;
        if (!did_s1) {
            l0_.launch(k_argmax_s1_, (uint32_t)n_wg, 1, 1, 256, 1, 1,
                       logits_for_argmax, d_wg_max_val_, d_wg_max_idx_, V, n_wg);
        }
        const int s2_n_wg = did_s1 ? n_wg_lc : n_wg;
        l0_.launch(k_tp2_argmax_p2p_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, st.peer_bufs_dev, st.peer_flags_dev, st.sync_dev,
                   dst_tok, s2_n_wg, vocab_offset_, tp_rank_, slot_stride_elems);
    }

    // Single 28-byte D2H into pinned Host USM (recordable inside L0 graph — zero host syncs!)
    l0_.d2h(h_draft_ids_, d_draft_ids_, (size_t)n_drafts * sizeof(int32_t));
}

std::vector<int32_t> Hy41DflyDrafter::run_logit_correction_tp2(int B, int n_drafts) {
    (void)B;
    const int H = cfg_.hidden_size;
    const int V = local_vocab_;
    const float eps = cfg_.dfly.rms_norm_eps;
    const int row_base = cfg_.dfly.sample_from_anchor ? 0 : 1;
    const int n_wg = (V + 1023) / 1024;
    const int n_wg_lc = (V + 255) / 256;
    const int lc_inter = cfg_.dfly.logit_correction_intermediate_size;
    const int lc_rank = cfg_.dfly.logit_correction_rank;
    const bool use_lc = cfg_.dfly.enable_logit_correction && (lc_out_proj_.w_packed != nullptr);

    std::vector<int32_t> drafts((size_t)n_drafts, 0);

    // Fast path when logit_correction is disabled: single batched local argmax across all n_drafts rows.
    if (!use_lc) {
        argmax_rows_gpu(d_base_logits_, n_drafts, V, vocab_offset_, h_argmax_vals_, h_argmax_ids_);
        for (int s = 0; s < n_drafts; ++s) {
            drafts[(size_t)s] = opt_.tp_comm->gather_argmax(tp_rank_, h_argmax_vals_[s], h_argmax_ids_[s]);
        }
        return drafts;
    }

    static const bool no_fused_lc = env_flag_on("XE_HY41_NO_FUSED_LC_ARGMAX");
    const bool use_fused_lc_argmax = (k_lc_out_add_argmax_s1_ != nullptr && !no_fused_lc);

    for (int s = 0; s < n_drafts; ++s) {
        void* base_row = static_cast<float*>(d_base_logits_) + (size_t)s * (size_t)V;
        void* logits_for_argmax = base_row;
        const int lc_slot = cfg_.dfly.sample_from_anchor ? (s - 1) : s;
        bool did_s1 = false;
        if (lc_slot >= 0 && lc_slot < cfg_.dfly.logit_correction_num_slots) {
            void* h_row = static_cast<uint16_t*>(d_norm_) + (size_t)(s + row_base) * (size_t)H;
            h_tp2_prev_tok_[0] = (s == 0) ? graph_cache_.meta()->tok_ids[0] : drafts[(size_t)(s - 1)];
            l0_.launch(k_lc_prep_, 2, 1, 1, 128, 1, 1,
                       h_row, h_tp2_prev_tok_, embed_tokens_, lc_hidden_norm_, lc_embed_norm_, d_lc_cat_, H, eps);
            l0_.launch(k_lc_gate_up_, (uint32_t)((lc_inter + 7) / 8), 1, 1, 64, 1, 1,
                       d_lc_cat_, lc_gate_proj_.w_packed, lc_gate_proj_.w_scale,
                       lc_up_proj_.w_packed, lc_up_proj_.w_scale, d_lc_act_, lc_inter, 2 * H);
            l0_.launch(k_lc_down_, (uint32_t)((lc_rank + 1) / 2), 1, 1, 32, 1, 1,
                       d_lc_act_, lc_down_proj_.w_packed, lc_down_proj_.w_scale, d_lc_low_, lc_rank, lc_inter);
            if (use_fused_lc_argmax) {
                l0_.launch(k_lc_out_add_argmax_s1_, (uint32_t)n_wg_lc, 1, 1, 128, 1, 1,
                           d_lc_low_, lc_out_proj_.w_packed, lc_out_proj_.w_scale, lc_slot_scale_,
                           base_row, d_wg_max_val_, d_wg_max_idx_, lc_slot, V, lc_rank);
                did_s1 = true;
            } else {
                l0_.launch(k_lc_out_add_, (uint32_t)((V + 7) / 8), 1, 1, 128, 1, 1,
                           d_lc_low_, lc_out_proj_.w_packed, lc_out_proj_.w_scale, lc_slot_scale_,
                           base_row, d_step_logits_, lc_slot, V, lc_rank);
                logits_for_argmax = d_step_logits_;
            }
        }
        if (!did_s1) {
            l0_.launch(k_argmax_s1_, (uint32_t)n_wg, 1, 1, 256, 1, 1,
                       logits_for_argmax, d_wg_max_val_, d_wg_max_idx_, V, n_wg);
        }
        const int s2_n_wg = did_s1 ? n_wg_lc : n_wg;
        l0_.launch(k_argmax_val_s2_, 1, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_verify_vals_, d_verify_preds_, s2_n_wg, vocab_offset_);
        l0_.d2h(h_argmax_vals_, d_verify_vals_, sizeof(float));
        l0_.d2h(h_argmax_ids_, d_verify_preds_, sizeof(int32_t));
        l0_.sync();
        drafts[(size_t)s] = opt_.tp_comm->gather_argmax(tp_rank_, h_argmax_vals_[0], h_argmax_ids_[0]);
    }
    return drafts;
}

void Hy41DflyDrafter::sync_layout_gen(void* target_hidden_dev,
                                      const std::vector<void*>& target_kv_caches,
                                      int use_indices,
                                      const std::vector<void*>& src_idx_rows,
                                      const std::vector<void*>& src_idx_lens) {
    bool invalidate_needed = false;
    if (last_target_hidden_ != nullptr) {
        if (target_hidden_dev != last_target_hidden_ || target_kv_caches != last_target_kv_caches_) {
            invalidate_needed = true;
        }
    }
    if (!invalidate_needed && use_indices) {
        if (!last_src_idx_rows_.empty() &&
            (src_idx_rows != last_src_idx_rows_ || src_idx_lens != last_src_idx_lens_)) {
            invalidate_needed = true;
        }
    }

    if (invalidate_needed) {
        graph_cache_.invalidate();
        last_src_idx_rows_.clear();
        last_src_idx_lens_.clear();
    }
    last_target_hidden_ = target_hidden_dev;
    last_target_kv_caches_ = target_kv_caches;
    last_use_indices_ = use_indices;
    if (use_indices) {
        last_src_idx_rows_ = src_idx_rows;
        last_src_idx_lens_ = src_idx_lens;
    }
}

std::vector<int32_t> Hy41DflyDrafter::propose(int32_t anchor_tok,
                                              void* target_hidden_dev,
                                              const std::vector<void*>& target_kv_caches,
                                              int pos,
                                              const std::vector<const int32_t*>& target_idx_tables,
                                              const std::vector<int>& target_idx_lens) {
    if (!ready_) throw std::runtime_error("hy41_dfly: drafter not initialized");
    const int avail = max_seq_ - pos;
    const int B = std::min(cfg_.dfly.block_size, avail);
    if (B < 2) return {};

    const int n_layers = cfg_.dfly.num_hidden_layers;
    const int topk_w = cfg_.dfly.target_index_topk;
    std::vector<void*> idx_rows_ptrs;
    std::vector<void*> idx_lens_ptrs;
    const bool have_sparse = (pos + B > topk_w) &&
                             ((int)target_idx_tables.size() == n_layers) &&
                             ((int)target_idx_lens.size() == n_layers);
    if (have_sparse) {
        idx_rows_ptrs.assign((size_t)n_layers, nullptr);
        idx_lens_ptrs.assign((size_t)n_layers, nullptr);
        bool any_valid = false;
        for (int i = 0; i < n_layers; ++i) {
            if (target_idx_tables[(size_t)i] && target_idx_lens[(size_t)i] > 0) {
                const int copy_n = std::min(target_idx_lens[(size_t)i], topk_w);
                int32_t* dst_row = h_src_idx_rows_ + (size_t)i * (size_t)topk_w;
                std::memcpy(dst_row, target_idx_tables[(size_t)i], (size_t)copy_n * sizeof(int32_t));
                h_src_idx_lens_[i] = copy_n;
                idx_rows_ptrs[(size_t)i] = dst_row;
                idx_lens_ptrs[(size_t)i] = h_src_idx_lens_ + i;
                any_valid = true;
            }
        }
        if (!any_valid) {
            idx_rows_ptrs.clear();
            idx_lens_ptrs.clear();
        }
    }
    return propose_with_dev_indices(anchor_tok, target_hidden_dev, target_kv_caches, pos,
                                    idx_rows_ptrs, idx_lens_ptrs);
}

std::vector<int32_t> Hy41DflyDrafter::propose_with_dev_indices(int32_t anchor_tok,
                                                               void* target_hidden_dev,
                                                               const std::vector<void*>& target_kv_caches,
                                                               int pos,
                                                               const std::vector<void*>& target_idx_rows_dev,
                                                               const std::vector<void*>& target_idx_lens_dev) {
    if (!ready_) throw std::runtime_error("hy41_dfly: drafter not initialized");
    const int n_layers = cfg_.dfly.num_hidden_layers;
    if ((int)target_kv_caches.size() != n_layers) {
        throw std::runtime_error("hy41_dfly: target_kv_caches count must match dfly_num_hidden_layers");
    }
    const int avail = max_seq_ - pos;
    const int B = std::min(cfg_.dfly.block_size, avail);
    if (B < 2) return {};
    const int n_drafts = B - 1;
    const int kv_len = pos + B;
    const int n_splits = hy41_mla_splits(kv_len, cfg_.dfly.target_index_topk, /*is_swa=*/false);

    int use_indices = 0;
    if (kv_len > cfg_.dfly.target_index_topk &&
        (int)target_idx_rows_dev.size() == n_layers &&
        (int)target_idx_lens_dev.size() == n_layers) {
        for (int i = 0; i < n_layers; ++i) {
            if (target_idx_rows_dev[(size_t)i] && target_idx_lens_dev[(size_t)i]) {
                use_indices = 1;
                break;
            }
        }
    }

    // Update pinned Host USM Hy41StepMeta (zero H2D copy, zero host sync)
    Hy41StepMeta* meta = graph_cache_.meta();
    meta->pos = pos;
    meta->kv_len = kv_len;
    meta->n_splits = n_splits;
    meta->commit_row = 0;
    meta->tok_ids[0] = anchor_tok;
    for (int i = 1; i < B; ++i) {
        meta->tok_ids[i] = cfg_.dfly.mask_token_id;
    }

    static const bool no_p2p_argmax = env_flag_on("XE_HY41_NO_DFLY_TP2_P2P_ARGMAX");
    const bool g8_ok = (cfg_.kv_lora_rank == 512 && cfg_.qk_rope_head_dim == 64 && (local_heads_ % 8) == 0);
    const bool tp_graph_ok = (tp_size_ == 1) || (opt_.tp_comm != nullptr && opt_.tp_comm->p2p_enabled());
    const bool use_p2p_argmax = (tp_size_ == 2) && (k_tp2_argmax_p2p_ != nullptr) &&
                                (opt_.tp_comm != nullptr && opt_.tp_comm->p2p_enabled()) &&
                                (opt_.tp_state != nullptr) && !no_p2p_argmax;
    const bool can_graph = graph_cache_.enabled() && g8_ok && tp_graph_ok;

    if (can_graph) {
        sync_layout_gen(target_hidden_dev, target_kv_caches, use_indices,
                        target_idx_rows_dev, target_idx_lens_dev);

        Hy41StepGraphKey key;
        key.M = B;
        key.kv_bucket = use_indices ? 2 : ((kv_len <= 128) ? 0 : 1);
        key.n_splits = n_splits;
        key.lm_head = true;
        key.verify = false;
        key.all_vram = !opt_.offload_lm_head_host && !embed_on_host_usm_;
        key.layout_gen = graph_cache_.layout_gen();

        if (tp_size_ == 1) {
            ze_command_list_handle_t g = graph_cache_.get_or_record(key, [&] {
                enqueue_backbone_and_lm_head(B, kv_len, n_splits, n_drafts, target_hidden_dev, target_kv_caches,
                                             use_indices, target_idx_rows_dev, target_idx_lens_dev);
                enqueue_logit_correction_tp1(B, n_drafts);
            });
            graph_cache_.replay(g, /*sync_imm_first=*/true);
            std::vector<int32_t> drafts((size_t)n_drafts);
            std::memcpy(drafts.data(), h_draft_ids_, (size_t)n_drafts * sizeof(int32_t));
            return drafts;
        }

        // TP=2: single barrier-coordinated graph covering backbone + lm_head + all 7 LC + P2P argmax + 28B D2H!
        Hy41TpGraphCoordinator local_coord(opt_.tp_comm);
        Hy41TpGraphCoordinator& coord = opt_.tp_graph_coord ? *opt_.tp_graph_coord : local_coord;
        if (use_p2p_argmax) {
            coord.record_and_replay(
                graph_cache_, key, tp_size_,
                [&] {
                    enqueue_backbone_and_lm_head(B, kv_len, n_splits, n_drafts, target_hidden_dev, target_kv_caches,
                                                 use_indices, target_idx_rows_dev, target_idx_lens_dev);
                    enqueue_logit_correction_tp2_p2p(B, n_drafts);
                },
                /*sync_imm_first=*/true, /*sync_after_submit=*/true);
            std::vector<int32_t> drafts((size_t)n_drafts);
            std::memcpy(drafts.data(), h_draft_ids_, (size_t)n_drafts * sizeof(int32_t));
            return drafts;
        }

        coord.record_and_replay(
            graph_cache_, key, tp_size_,
            [&] {
                enqueue_backbone_and_lm_head(B, kv_len, n_splits, n_drafts, target_hidden_dev, target_kv_caches,
                                             use_indices, target_idx_rows_dev, target_idx_lens_dev);
            },
            /*sync_imm_first=*/true, /*sync_after_submit=*/true);
        return run_logit_correction_tp2(B, n_drafts);
    }

    // Eager fallback (XE_NO_GRAPH=1 / XE_HY41_NO_GRAPH=1 / !use_graph / ts_enabled_ / !p2p)
    const bool ts_on = l0_.ts_enabled_ && tp_rank_ == 0;
    if (ts_on) l0_.ts_begin();
    const auto ts_t0 = std::chrono::steady_clock::now();
    enqueue_backbone_and_lm_head(B, kv_len, n_splits, n_drafts, target_hidden_dev, target_kv_caches,
                                 use_indices, target_idx_rows_dev, target_idx_lens_dev);
    std::vector<int32_t> drafts;
    if (tp_size_ == 1) {
        enqueue_logit_correction_tp1(B, n_drafts);
        l0_.sync();
        drafts.resize((size_t)n_drafts);
        std::memcpy(drafts.data(), h_draft_ids_, (size_t)n_drafts * sizeof(int32_t));
    } else if (use_p2p_argmax) {
        enqueue_logit_correction_tp2_p2p(B, n_drafts);
        l0_.sync();
        drafts.resize((size_t)n_drafts);
        std::memcpy(drafts.data(), h_draft_ids_, (size_t)n_drafts * sizeof(int32_t));
    } else {
        drafts = run_logit_correction_tp2(B, n_drafts);
    }
    if (ts_on) {
        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
        l0_.ts_dump("hy41_dfly_propose", wms);
    }
    return drafts;
}

Hy41DflyVerifyResult Hy41DflyDrafter::verify_greedy_gpu(void* d_target_logits,
                                                        const int* drafts,
                                                        int n_drafts,
                                                        int emitted_so_far,
                                                        int max_tokens,
                                                        bool stop_on_eos,
                                                        const std::set<int>& eos_ids) {
    if (!ready_) throw std::runtime_error("hy41_dfly: drafter not initialized");
    if (n_drafts < 0) n_drafts = 0;
    const int n_rows = n_drafts + 1;
    if (n_rows > kMaxVerifyRows) {
        throw std::runtime_error("hy41_dfly: verify_greedy_gpu n_drafts + 1 exceeds kMaxVerifyRows");
    }
    const int V = cfg_.vocab_size;
    const int n_wg = (V + 1023) / 1024;

    for (int i = 0; i < n_drafts; ++i) {
        h_verify_drafts_[i] = drafts[i];
    }

    // 1. Batched finite-safe GPU argmax across all (n_drafts + 1) rows
    l0_.launch(k_argmax_s1_, (uint32_t)n_wg, (uint32_t)n_rows, 1, 256, 1, 1,
               d_target_logits, d_wg_max_val_, d_wg_max_idx_, V, n_wg);
    const int vocab_off = 0;
    l0_.launch(k_argmax_val_s2_, (uint32_t)n_rows, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_verify_vals_, d_verify_preds_, n_wg, vocab_off);

    // 2. 1-WG GPU greedy verifier writing 64 B directly to pinned Host USM (instead of 4.35 MB logits D2H!)
    l0_.launch(k_verify_from_argmax_, 1, 1, 1, 16, 1, 1,
               d_verify_preds_, h_verify_drafts_, h_verify_meta_, n_drafts);
    l0_.sync();

    const int n_acc = h_verify_meta_[0];
    const int bonus = h_verify_meta_[1];
    return finalize_verify_result(drafts, n_acc, bonus, emitted_so_far, max_tokens, stop_on_eos, eos_ids);
}

void Hy41DflyDrafter::argmax_rows_gpu(void* d_local_logits,
                                      int n_rows,
                                      int local_vocab,
                                      int vocab_offset,
                                      float* out_vals,
                                      int32_t* out_global_ids) {
    if (!ready_) throw std::runtime_error("hy41_dfly: drafter not initialized");
    if (n_rows <= 0) return;
    if (n_rows > kMaxVerifyRows) {
        throw std::runtime_error("hy41_dfly: argmax_rows_gpu n_rows exceeds kMaxVerifyRows");
    }
    if (local_vocab <= 0 || local_vocab > cfg_.vocab_size) {
        throw std::runtime_error("hy41_dfly: argmax_rows_gpu local_vocab out of range");
    }
    const int n_wg = (local_vocab + 1023) / 1024;
    l0_.launch(k_argmax_s1_, (uint32_t)n_wg, (uint32_t)n_rows, 1, 256, 1, 1,
               d_local_logits, d_wg_max_val_, d_wg_max_idx_, local_vocab, n_wg);
    l0_.launch(k_argmax_val_s2_, (uint32_t)n_rows, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_verify_vals_, d_verify_preds_, n_wg, vocab_offset);
    l0_.d2h(h_argmax_vals_, d_verify_vals_, (size_t)n_rows * sizeof(float));
    l0_.d2h(h_argmax_ids_, d_verify_preds_, (size_t)n_rows * sizeof(int32_t));
    l0_.sync();
    if (out_vals && out_vals != h_argmax_vals_) {
        std::memcpy(out_vals, h_argmax_vals_, (size_t)n_rows * sizeof(float));
    }
    if (out_global_ids && out_global_ids != h_argmax_ids_) {
        std::memcpy(out_global_ids, h_argmax_ids_, (size_t)n_rows * sizeof(int32_t));
    }
}

#endif  // XE_HY41_DFLY_VERIFY_ONLY

}  // namespace xe2
