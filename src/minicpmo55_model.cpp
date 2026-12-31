// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_model.hpp"
#include "env_num.hpp"
#include "host_util.hpp"
#include "prefill_precision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace xe2 {

namespace {

inline int mcpo_choose_splits(int max_kv_pos, int max_splits) noexcept {
    const int seq = std::max(1, max_kv_pos + 1);
    if (seq <= 256) return 1;
    int s = (seq + 255) / 256;
    return std::clamp(s, 1, max_splits);
}

} // namespace

void* MiniCPMO55Engine::alloc_dev(size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 64u);
    void* p = l0_.alloc_device(sz);
    dev_allocs_.push_back({p, sz});
    vram_bytes_ += sz;
    return p;
}

void* MiniCPMO55Engine::upload_bf16(const std::string& name) {
    const auto it = manifest_.canonical_to_raw.find(name);
    const TensorView& tv = st_.get(it != manifest_.canonical_to_raw.end() ? it->second : name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("MiniCPMO55Engine: expected BF16 for " + name + ", got " + tv.dtype);
    }
    void* d = alloc_dev(tv.nbytes);
    st_.h2d_from_tensor(l0_, tv, d);
    return d;
}

void* MiniCPMO55Engine::upload_f32_from_any(const std::string& name) {
    const auto it = manifest_.canonical_to_raw.find(name);
    const TensorView& tv = st_.get(it != manifest_.canonical_to_raw.end() ? it->second : name);
    std::vector<float> vals;
    if (tv.dtype == "F32") {
        vals.resize(tv.nbytes / sizeof(float));
        st_.read_tensor(tv, vals.data());
    } else if (tv.dtype == "BF16") {
        std::vector<uint16_t> tmp(tv.nbytes / sizeof(uint16_t));
        st_.read_tensor(tv, tmp.data());
        vals.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) vals[i] = mcpo_bf16_to_f32(tmp[i]);
    } else {
        throw std::runtime_error("MiniCPMO55Engine: unsupported dtype " + tv.dtype + " for " + name);
    }
    void* d = alloc_dev(vals.size() * sizeof(float));
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.h2d(d, vals.data(), vals.size() * sizeof(float));
    l0_.sync();
    return d;
}

void* MiniCPMO55Engine::upload_concat_bf16(const std::vector<std::string>& names) {
    size_t total = 0;
    for (const auto& n : names) {
        const auto it = manifest_.canonical_to_raw.find(n);
        const TensorView& tv = st_.get(it != manifest_.canonical_to_raw.end() ? it->second : n);
        if (tv.dtype != "BF16") {
            throw std::runtime_error("MiniCPMO55Engine: expected BF16 for " + n);
        }
        total += tv.nbytes;
    }
    void* d = alloc_dev(total);
    auto* base = static_cast<uint8_t*>(d);
    size_t off = 0;
    for (const auto& n : names) {
        const auto it = manifest_.canonical_to_raw.find(n);
        const TensorView& tv = st_.get(it != manifest_.canonical_to_raw.end() ? it->second : n);
        st_.h2d_from_tensor(l0_, tv, base + off);
        off += tv.nbytes;
    }
    return d;
}

void MiniCPMO55Engine::load_layer_w4_experts(int layer_idx, LayerWeights& lw,
                                             std::vector<uint8_t>& stage) {
    const int E = cfg_.num_experts;            // 256
    const int H = cfg_.hidden_size;            // 2048
    const int I = cfg_.moe_intermediate_size;  // 512

    const size_t gate_p_bytes = static_cast<size_t>(I) * static_cast<size_t>(H / 8) * sizeof(uint32_t);
    const size_t gate_s_bytes = static_cast<size_t>(I) * static_cast<size_t>(H / 128) * sizeof(uint16_t);
    const size_t gu_p_exp     = 2u * gate_p_bytes; // [1024, 256] u32 = 1 MiB/expert
    const size_t gu_s_exp     = 2u * gate_s_bytes; // [1024, 16] u16 = 32 KiB/expert
    const size_t dn_p_exp     = static_cast<size_t>(H) * static_cast<size_t>(I / 8) * sizeof(uint32_t); // 512 KiB/expert
    const size_t dn_s_exp     = static_cast<size_t>(H) * static_cast<size_t>(I / 128) * sizeof(uint16_t); // 16 KiB/expert

    const size_t total_gu_p = static_cast<size_t>(E) * gu_p_exp;
    const size_t total_gu_s = static_cast<size_t>(E) * gu_s_exp;
    const size_t total_dn_p = static_cast<size_t>(E) * dn_p_exp;
    const size_t total_dn_s = static_cast<size_t>(E) * dn_s_exp;

    lw.is_w4 = true;
    lw.gu_packed   = alloc_dev(total_gu_p);
    lw.gu_scale    = alloc_dev(total_gu_s);
    lw.down_packed = alloc_dev(total_dn_p);
    lw.down_scale  = alloc_dev(total_dn_s);

    const std::string lprefix = "llm.model.layers." + std::to_string(layer_idx) + ".mlp.experts.";
    st_.advise_prefix_willneed(lprefix);

    // Pre-resolve and validate all expert TensorViews before launching I/O threads or DMA.
    struct ExpertViews {
        const TensorView* gp = nullptr;
        const TensorView* up = nullptr;
        const TensorView* gs = nullptr;
        const TensorView* us = nullptr;
        const TensorView* dp = nullptr;
        const TensorView* ds = nullptr;
    };
    std::vector<ExpertViews> evs(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) {
        const std::string ep = lprefix + std::to_string(e) + ".";
        auto& v = evs[static_cast<size_t>(e)];
        v.gp = &st_.get(ep + "gate_proj.weight_packed");
        v.up = &st_.get(ep + "up_proj.weight_packed");
        v.gs = &st_.get(ep + "gate_proj.weight_scale");
        v.us = &st_.get(ep + "up_proj.weight_scale");
        v.dp = &st_.get(ep + "down_proj.weight_packed");
        v.ds = &st_.get(ep + "down_proj.weight_scale");
        if (v.gp->nbytes != gate_p_bytes || v.up->nbytes != gate_p_bytes) {
            throw std::runtime_error("MiniCPMO55Engine: gate/up packed size mismatch at " + ep);
        }
        if (v.gs->nbytes != gate_s_bytes || v.us->nbytes != gate_s_bytes) {
            throw std::runtime_error("MiniCPMO55Engine: gate/up scale size mismatch at " + ep);
        }
        if (v.dp->nbytes != dn_p_exp) {
            throw std::runtime_error("MiniCPMO55Engine: down packed size mismatch at " + ep);
        }
        if (v.ds->nbytes != dn_s_exp) {
            throw std::runtime_error("MiniCPMO55Engine: down scale size mismatch at " + ep);
        }
    }

    // Double-buffered 32-expert staging (2 * 49.5 MiB): overlap parallel pread() of batch b+1
    // with batched 4-tensor H2D DMA of batch b (cuts GPU sync barriers 4x: 1280 -> 320).
    constexpr int kBatch = 32;
    const size_t off_gu_p = 0;
    const size_t off_gu_s = static_cast<size_t>(kBatch) * gu_p_exp;
    const size_t off_dn_p = off_gu_s + static_cast<size_t>(kBatch) * gu_s_exp;
    const size_t off_dn_s = off_dn_p + static_cast<size_t>(kBatch) * dn_p_exp;
    const size_t bank_bytes = off_dn_s + static_cast<size_t>(kBatch) * dn_s_exp;
    if (stage.size() < 2u * bank_bytes) stage.resize(2u * bank_bytes);

    auto read_range = [&](int e0, int i_begin, int i_end, uint8_t* bank) {
        for (int i = i_begin; i < i_end; ++i) {
            const auto& v = evs[static_cast<size_t>(e0 + i)];
            uint8_t* dst_gp = bank + off_gu_p + static_cast<size_t>(i) * gu_p_exp;
            uint8_t* dst_gs = bank + off_gu_s + static_cast<size_t>(i) * gu_s_exp;
            uint8_t* dst_dp = bank + off_dn_p + static_cast<size_t>(i) * dn_p_exp;
            uint8_t* dst_ds = bank + off_dn_s + static_cast<size_t>(i) * dn_s_exp;
            st_.read_tensor(*v.gp, dst_gp);
            st_.read_tensor(*v.up, dst_gp + gate_p_bytes);
            st_.read_tensor(*v.gs, dst_gs);
            st_.read_tensor(*v.us, dst_gs + gate_s_bytes);
            st_.read_tensor(*v.dp, dst_dp);
            st_.read_tensor(*v.ds, dst_ds);
        }
    };

    const int n_readers = std::clamp<int>(static_cast<int>(std::thread::hardware_concurrency()), 1, 4);
    auto read_batch_parallel = [&](int e0, int ec, uint8_t* bank) {
        const int workers = std::min(n_readers, ec);
        if (workers <= 1) {
            read_range(e0, 0, ec, bank);
            return;
        }
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(workers));
        std::mutex err_mu;
        std::exception_ptr first_err;
        for (int w = 0; w < workers; ++w) {
            const int b = (ec * w) / workers;
            const int e = (ec * (w + 1)) / workers;
            th.emplace_back([&, b, e]() {
                try {
                    read_range(e0, b, e, bank);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
        }
        for (auto& t : th) t.join();
        if (first_err) std::rethrow_exception(first_err);
    };

    const int n_batches = (E + kBatch - 1) / kBatch;
    if (n_batches > 0) {
        read_batch_parallel(0, std::min(kBatch, E), stage.data());
        L0Runtime::DmaUnwindGuard guard(l0_);
        for (int b = 0; b < n_batches; ++b) {
            const int e0 = b * kBatch;
            const int ec = std::min(kBatch, E - e0);
            uint8_t* cur_bank = stage.data() + static_cast<size_t>(b & 1) * bank_bytes;

            l0_.h2d(static_cast<uint8_t*>(lw.gu_packed) + static_cast<size_t>(e0) * gu_p_exp,
                    cur_bank + off_gu_p, static_cast<size_t>(ec) * gu_p_exp); // h2d-batch-synced
            l0_.h2d(static_cast<uint8_t*>(lw.gu_scale) + static_cast<size_t>(e0) * gu_s_exp,
                    cur_bank + off_gu_s, static_cast<size_t>(ec) * gu_s_exp); // h2d-batch-synced
            l0_.h2d(static_cast<uint8_t*>(lw.down_packed) + static_cast<size_t>(e0) * dn_p_exp,
                    cur_bank + off_dn_p, static_cast<size_t>(ec) * dn_p_exp); // h2d-batch-synced
            l0_.h2d(static_cast<uint8_t*>(lw.down_scale) + static_cast<size_t>(e0) * dn_s_exp,
                    cur_bank + off_dn_s, static_cast<size_t>(ec) * dn_s_exp); // h2d-batch-synced

            std::exception_ptr next_err;
            std::thread next_loader;
            struct ThreadJoinGuard {
                std::thread& t;
                ~ThreadJoinGuard() { if (t.joinable()) t.join(); }
            } join_guard{next_loader};
            if (b + 1 < n_batches) {
                const int next_e0 = (b + 1) * kBatch;
                const int next_ec = std::min(kBatch, E - next_e0);
                uint8_t* next_bank = stage.data() + static_cast<size_t>((b + 1) & 1) * bank_bytes;
                next_loader = std::thread([&, next_e0, next_ec, next_bank]() {
                    try {
                        read_batch_parallel(next_e0, next_ec, next_bank);
                    } catch (...) {
                        next_err = std::current_exception();
                    }
                });
            }
            l0_.sync();
            if (next_loader.joinable()) next_loader.join();
            if (next_err) std::rethrow_exception(next_err);
        }
    }
    st_.drop_pages_prefix(lprefix);
}

MiniCPMO55Engine::MiniCPMO55Engine(const MiniCPMO55LoadOptions& opts)
    : l0_(opts.device_idx), max_seq_(std::max(128, opts.max_seq)) {
    prefill_chunk_ = (opts.prefill_chunk > 0) ? opts.prefill_chunk : kDefaultPrefillChunk;
    if (prefill_chunk_ < 64 || prefill_chunk_ > kMaxPrefillChunk) {
        throw std::runtime_error("MiniCPMO55Engine: --prefill-chunk must be in 64.." +
                                 std::to_string(kMaxPrefillChunk) + " (got " +
                                 std::to_string(prefill_chunk_) + ")");
    }
    const std::string base_meta = resolve_minicpmo55_base_metadata_dir(opts.model_dir, opts.base_metadata_dir);
    cfg_ = load_minicpmo55_config(opts.model_dir, base_meta);
    if (max_seq_ > cfg_.max_position_embeddings) {
        max_seq_ = cfg_.max_position_embeddings;
    }

    st_.open_dir(opts.model_dir);

    std::unordered_map<std::string, MiniCPMO55TensorDesc> raw_map;
    raw_map.reserve(st_.tensors().size());
    for (const auto& [name, info] : st_.tensors()) {
        MiniCPMO55TensorDesc desc{info.dtype, info.shape, info.nbytes, std::nullopt};
        if (name.ends_with(".weight_shape") && info.dtype == "I64" && info.nbytes == 2 * sizeof(int64_t)) {
            std::array<int64_t, 2> ws{};
            st_.read_tensor(info, ws.data());
            desc.weight_shape_vals = ws;
        }
        raw_map.emplace(name, std::move(desc));
    }
    manifest_ = validate_minicpmo55_manifest(cfg_, raw_map, opts.model_dir, base_meta);
    if (!opts.voice_file.empty() && (!opts.load_talker || !manifest_.has_tts))
        throw std::invalid_argument("MiniCPM-o: native voice requires Talker weights");
    if (!opts.voice_file.empty()) MiniCPMO55Voice::check_header(opts.voice_file);
    if (opts.asr_dir.empty() != opts.vad_file.empty() ||
        (!opts.asr_dir.empty() && (!opts.load_audio || !manifest_.has_audio)))
        throw std::invalid_argument("MiniCPM-o: microphone captions require audio, ASR and VAD weights");

    l0_.allow_kernel_spills_ = opts.allow_spills;

    const std::string& kdir = opts.kernel_dir;
    const char* flags_256 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    const char* flags_128 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";

    mod_ops_      = l0_.load_module(kdir, "xe2_ops", flags_256);
    mod_ops_128_  = l0_.load_module(kdir, "xe2_ops_decode128", flags_128);
    mod_gdn_      = l0_.load_module(kdir, "qwen3_gdn", flags_256);
    mod_q4_       = l0_.load_module(kdir, "qwen4_ops", flags_256);
    mod_q4_128_   = l0_.load_module(kdir, "qwen4_ops_decode128", flags_128);
    mod_vis_      = l0_.load_module(kdir, "qwen4_vision", flags_256);
    mod_mcpo_     = l0_.load_module(kdir, "minicpmo55_ops", flags_256);
    mod_mcpo_128_ = l0_.load_module(kdir, "minicpmo55_ops_decode128", flags_128);

    // Core kernels
    k_embed_            = l0_.get_kernel(mod_ops_,      "embed_lookup_scale_bf16");
    k_scatter_media_    = l0_.get_kernel(mod_mcpo_128_, "mcpo_scatter_media_rows_bf16");
    k_rmsnorm_1pw_      = l0_.get_kernel(mod_gdn_,      "qwen3_rmsnorm_1pw_bf16");
    k_add_rmsnorm_1pw_  = l0_.get_kernel(mod_gdn_,      "qwen3_add_rmsnorm_1pw_bf16");
    k_res_add_          = l0_.get_kernel(mod_ops_,      "residual_add_bf16");
    k_silu_mul_         = l0_.get_kernel(mod_ops_,      "silu_mul_bf16");
    k_bf16_gemv_s8_m1_  = l0_.get_kernel(mod_q4_128_,   "qwen4_bf16_gemv_s8_m1");
    k_bf16_gemv_s16_m1_ = l0_.get_kernel(mod_q4_128_,   "qwen4_bf16_gemv_s16_m1");
    k_bf16_gemv_m_      = l0_.get_kernel(mod_q4_,       "qwen4_bf16_gemv_m");
    k_bf16_gemm_fast_   = l0_.get_kernel(mod_q4_,       "qwen4_bf16_gemm_xmx_fast");
    k_bf16_gemm_v2_     = l0_.get_kernel(mod_q4_,       "qwen4_bf16_gemm_xmx_v2");
    k_bf16_lin_         = l0_.get_kernel(mod_q4_,       "qwen4_bf16_linear");
    k_bf16_actq_i8_     = l0_.get_kernel(mod_q4_,       "qwen4_bf16_actq_i8_row");
    k_bf16_w_strip_i8_  = l0_.get_kernel(mod_q4_,       "qwen4_bf16_w_strip_to_i8");
    k_i8_gemm_s8s8_     = l0_.get_kernel(mod_q4_,       "qwen4_i8_gemm_s8s8_32x32");

    // GDN kernels
    k_gdn_conv_         = l0_.get_kernel(mod_gdn_,      "qwen3_gdn_conv_silu_bf16");
    k_gdn_conv_pre_     = l0_.get_kernel(mod_q4_128_,   "qwen4_gdn_conv_silu_prefill_bf16");
    k_gdn_conv_ring_    = l0_.get_kernel(mod_q4_128_,   "qwen4_gdn_conv_commit_ring_bf16");
    k_gdn_prep_qkab_    = l0_.get_kernel(mod_q4_128_,   "qwen4_gdn_prep_qkab_f32");
    k_gdn_wy_prep_      = l0_.get_kernel(mod_q4_,       "qwen4_gdn_wy_prep_c64");
    k_gdn_wy_recur_     = l0_.get_kernel(mod_q4_,       "qwen4_gdn_wy_recur_c64");
    k_gdn_step_         = l0_.get_kernel(mod_gdn_,      "qwen3_gdn_step_f32");
    k_gdn_step_m8_      = l0_.get_kernel(mod_q4_128_,   "qwen4_gdn_step_m8_f32");
    k_gdn_norm_gate_    = l0_.get_kernel(mod_gdn_,      "qwen3_gdn_norm_gate_bf16");

    // Full GQA kernels
    k_qkv_gate_mrope_   = l0_.get_kernel(mod_vis_,      "qwen4_qkv_gate_norm_mrope_store_bf16");
    k_attn_pre_xmx_     = l0_.get_kernel(mod_gdn_,      "qwen3_attn_prefill_xmx_d256_bf16_m64_g2");
    k_attn_dec_slm_     = l0_.get_kernel(mod_ops_128_,  "attn_gqa_slm_bf16_d256");
    k_attn_dec_s2_      = l0_.get_kernel(mod_ops_,      "attn_gqa_bf16_stage2");
    k_attn_gate_mul_    = l0_.get_kernel(mod_gdn_,      "qwen3_attn_gate_mul_bf16");

    // MoE kernels
    k_router_topk8_     = l0_.get_kernel(mod_mcpo_128_, "mcpo_router_topk8_bf16");
    k_moe_w4_gu_idx_    = l0_.get_kernel(mod_mcpo_128_, "mcpo_int4_g128_moe_gu_swiglu_idx");
    k_moe_w4_dn_idx_    = l0_.get_kernel(mod_mcpo_128_, "mcpo_int4_g128_moe_down_idx");
    k_moe_bf16_gu_idx_  = l0_.get_kernel(mod_mcpo_128_, "mcpo_bf16_moe_gu_swiglu_idx");
    k_moe_bf16_dn_idx_  = l0_.get_kernel(mod_mcpo_128_, "mcpo_bf16_moe_down_idx");
    k_moe_build_wl_     = l0_.get_kernel(mod_mcpo_,     "mcpo_moe_build_worklist");
    k_moe_w4_gu_wl_     = l0_.get_kernel(mod_mcpo_,     "mcpo_xmx32x64_int4_g128_gu_swiglu_wl");
    k_moe_w4_dn_wl_     = l0_.get_kernel(mod_mcpo_,     "mcpo_xmx32x64_int4_g128_down_wl");
    k_moe_actq_g128_    = l0_.get_kernel(mod_mcpo_,     "mcpo_actq_i8_g128");
    k_moe_build_wl64_   = l0_.get_kernel(mod_mcpo_,     "mcpo_moe_build_worklist_64");
    k_moe_w4a8_gu_wl_   = l0_.get_kernel(mod_mcpo_,     "mcpo_xmx64x128_w4a8_gu_swiglu_i8_wl");
    k_moe_w4a8_dn_wl_   = l0_.get_kernel(mod_mcpo_,     "mcpo_xmx64x256_w4a8_down_wl");
    k_moe_reduce_       = l0_.get_kernel(mod_mcpo_128_, "mcpo_moe_reduce_sorted_add_shared_bf16");
    k_moe_reduce_v8_    = l0_.get_kernel(mod_mcpo_,     "mcpo_moe_reduce_sorted_add_shared_bf16_v8");

    const PrefillPrecision pp = parse_prefill_precision(env_str("XE_PREFILL_PRECISION"));
    use_int8_dense_prefill_ = (pp == PrefillPrecision::Int8);
    use_w4a8_moe_prefill_   = (pp != PrefillPrecision::Bf16);

    // LM head + sampling
    k_lm_head_gemv_     = l0_.get_kernel(mod_ops_,      "lm_head_bf16_gemv_softcap");
    k_argmax_s2_        = l0_.get_kernel(mod_ops_,      "argmax_reduce_stage2");
    k_topk_s1_          = l0_.get_kernel(mod_ops_,      "topk_f32_stage1");
    k_topk_s2_          = l0_.get_kernel(mod_ops_,      "topk_f32_stage2");
    k_mass_s1_          = l0_.get_kernel(mod_ops_,      "logit_mass_f32_stage1");
    k_mass_s2_          = l0_.get_kernel(mod_ops_,      "logit_mass_f32_stage2");

    if (opts.verbose) {
        std::fprintf(stderr,
                     "[minicpmo55] loading %d layers (%s, vocab=%d, max_seq=%d, W4=%s, vision=%s, audio=%s, talker=%s)\n",
                     cfg_.num_layers,
                     manifest_.is_w4 ? "W4 compressed-tensors INT4 g128" : "BF16",
                     cfg_.vocab_size, max_seq_,
                     manifest_.is_w4 ? "yes" : "no",
                     opts.load_vision ? "yes" : "no",
                     opts.load_audio ? "yes" : "no",
                     opts.load_talker ? "yes" : "no");
    }

    // RoPE inv_freq for rotary_dim = 64 (partial_rotary_factor=0.25 * head_dim=256)
    {
        const int rot = cfg_.rotary_dim; // 64
        const int half_rot = rot / 2;    // 32
        std::vector<float> inv_freq(static_cast<size_t>(half_rot));
        for (int i = 0; i < half_rot; ++i) {
            inv_freq[static_cast<size_t>(i)] = static_cast<float>(
                1.0 / std::pow(static_cast<double>(cfg_.rope_theta),
                               static_cast<double>(2 * i) / static_cast<double>(rot)));
        }
        d_inv_freq_ = alloc_dev(inv_freq.size() * sizeof(float));
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(d_inv_freq_, inv_freq.data(), inv_freq.size() * sizeof(float));
        l0_.sync();
    }

    d_embed_tokens_ = upload_bf16("llm.model.embed_tokens.weight");
    d_lm_head_      = upload_bf16("llm.lm_head.weight");
    d_final_norm_   = upload_bf16("llm.model.norm.weight");

    // Load all 40 layers
    layers_.resize(static_cast<size_t>(cfg_.num_layers));
    std::vector<uint8_t> expert_stage;
    for (int i = 0; i < cfg_.num_layers; ++i) {
        auto& lw = layers_[static_cast<size_t>(i)];
        lw.is_full_attn = !cfg_.is_linear[static_cast<size_t>(i)];
        const std::string p = "llm.model.layers." + std::to_string(i) + ".";

        lw.in_norm   = upload_bf16(p + "input_layernorm.weight");
        lw.post_norm = upload_bf16(p + "post_attention_layernorm.weight");

        if (!lw.is_full_attn) {
            lw.w_qkvz   = upload_concat_bf16({p + "linear_attn.in_proj_qkv.weight",
                                              p + "linear_attn.in_proj_z.weight"});
            lw.w_ab     = upload_concat_bf16({p + "linear_attn.in_proj_a.weight",
                                              p + "linear_attn.in_proj_b.weight"});
            lw.conv1d_w = upload_bf16(p + "linear_attn.conv1d.weight");
            lw.a_log    = upload_f32_from_any(p + "linear_attn.A_log");
            lw.dt_bias  = upload_f32_from_any(p + "linear_attn.dt_bias");
            lw.gdn_norm = upload_bf16(p + "linear_attn.norm.weight");
            lw.gdn_out  = upload_bf16(p + "linear_attn.out_proj.weight");

            // 16-row ring buffer required by qwen3_gdn_conv_silu_bf16 & qwen4_gdn_conv_silu_prefill_bf16
            lw.conv_ring = alloc_dev(16u * static_cast<size_t>(cfg_.gdn_c_qkv()) * sizeof(uint16_t));
            lw.s_state   = alloc_dev(static_cast<size_t>(cfg_.gdn_num_v_heads) *
                                     static_cast<size_t>(cfg_.gdn_head_dim) *
                                     static_cast<size_t>(cfg_.gdn_head_dim) * sizeof(float));
        } else {
            lw.w_qkv_gate = upload_concat_bf16({p + "self_attn.q_proj.weight",
                                                p + "self_attn.k_proj.weight",
                                                p + "self_attn.v_proj.weight"});
            lw.q_norm = upload_bf16(p + "self_attn.q_norm.weight");
            lw.k_norm = upload_bf16(p + "self_attn.k_norm.weight");
            lw.o_proj = upload_bf16(p + "self_attn.o_proj.weight");

            const size_t kv_bytes = static_cast<size_t>(max_seq_) *
                                    static_cast<size_t>(cfg_.num_kv_heads) *
                                    static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t);
            lw.k_cache = alloc_dev(kv_bytes);
            lw.v_cache = alloc_dev(kv_bytes);
        }

        lw.router_w      = upload_bf16(p + "mlp.gate.weight");
        lw.shared_gate_w = upload_bf16(p + "mlp.shared_expert_gate.weight");
        lw.shared_gu_w   = upload_concat_bf16({p + "mlp.shared_expert.gate_proj.weight",
                                               p + "mlp.shared_expert.up_proj.weight"});
        lw.shared_down_w = upload_bf16(p + "mlp.shared_expert.down_proj.weight");

        if (manifest_.is_w4) {
            load_layer_w4_experts(i, lw, expert_stage);
        } else {
            lw.is_w4 = false;
            lw.gu_packed   = upload_bf16(p + "mlp.experts.gate_up_proj");
            lw.down_packed = upload_bf16(p + "mlp.experts.down_proj");
        }
    }

    // Allocate reusable forward scratch buffers sized to prefill_chunk_
    const size_t M = static_cast<size_t>(prefill_chunk_);
    const size_t H = static_cast<size_t>(cfg_.hidden_size);              // 2048
    const size_t I = static_cast<size_t>(cfg_.moe_intermediate_size);    // 512
    const size_t Hq = static_cast<size_t>(cfg_.num_heads);               // 16
    const size_t D = static_cast<size_t>(cfg_.head_dim);                 // 256
    const size_t Hk = static_cast<size_t>(cfg_.gdn_num_k_heads);         // 16
    const size_t Hv = static_cast<size_t>(cfg_.gdn_num_v_heads);         // 32
    const size_t Dk = static_cast<size_t>(cfg_.gdn_head_dim);            // 128
    const size_t Dv = static_cast<size_t>(cfg_.gdn_head_dim);            // 128
    const size_t wy_chunks = static_cast<size_t>(kWySub / 64);

    d_tok_ids_         = alloc_dev(M * sizeof(int32_t));
    d_positions_       = alloc_dev(M * sizeof(int32_t));
    d_mrope_pos_       = alloc_dev(M * 3u * sizeof(int32_t));
    d_media_rows_      = alloc_dev(M * H * sizeof(uint16_t));
    d_media_idx_       = alloc_dev(M * sizeof(int32_t));
    d_hidden_          = alloc_dev(M * H * sizeof(uint16_t));
    d_norm_            = alloc_dev(M * H * sizeof(uint16_t));
    d_qkvz_            = alloc_dev(M * (2u * Hk * Dk + 2u * Hv * Dv) * sizeof(uint16_t));
    d_ab_              = alloc_dev(M * 2u * Hv * sizeof(uint16_t));
    d_qkv_conv_        = alloc_dev(M * static_cast<size_t>(cfg_.gdn_c_qkv()) * sizeof(uint16_t));
    d_gdn_o_           = alloc_dev(M * Hv * Dv * sizeof(uint16_t));
    d_gdn_y_           = alloc_dev(M * Hv * Dv * sizeof(uint16_t));
    d_wy_qn_           = alloc_dev(static_cast<size_t>(kWySub) * Hk * Dk * sizeof(float));
    d_wy_kn_           = alloc_dev(static_cast<size_t>(kWySub) * Hk * Dk * sizeof(float));
    d_wy_dec_          = alloc_dev(static_cast<size_t>(kWySub) * Hv * sizeof(float));
    d_wy_bet_          = alloc_dev(static_cast<size_t>(kWySub) * Hv * sizeof(float));
    d_wy_w_            = alloc_dev(Hv * wy_chunks * 64u * Dk * sizeof(uint16_t));
    d_wy_u_            = alloc_dev(Hv * wy_chunks * 64u * Dv * sizeof(uint16_t));
    d_wy_kd_           = alloc_dev(Hv * wy_chunks * Dk * 64u * sizeof(uint16_t));
    d_wy_qd_           = alloc_dev(Hv * wy_chunks * 64u * Dk * sizeof(uint16_t));
    d_wy_qk_           = alloc_dev(Hv * wy_chunks * 64u * 64u * sizeof(uint16_t));
    d_wy_gend_         = alloc_dev(Hv * wy_chunks * sizeof(float));
    d_qkv_gate_        = alloc_dev(M * (Hq * 2u * D + 2u * static_cast<size_t>(cfg_.num_kv_heads) * D) * sizeof(uint16_t));
    d_q_               = alloc_dev(M * Hq * D * sizeof(uint16_t));
    d_gate_            = alloc_dev(M * Hq * D * sizeof(uint16_t));
    d_attn_out_        = alloc_dev(M * Hq * D * sizeof(uint16_t));
    d_o_out_           = alloc_dev(M * H * sizeof(uint16_t));
    d_mid_o_           = alloc_dev(static_cast<size_t>(kSplitAttnMaxM) * Hq * kMaxSplits * D * sizeof(float));
    d_mid_ml_          = alloc_dev(static_cast<size_t>(kSplitAttnMaxM) * Hq * kMaxSplits * 2u * sizeof(float));
    d_router_logits_   = alloc_dev(M * static_cast<size_t>(cfg_.num_experts) * sizeof(uint16_t));
    d_shared_gate_raw_ = alloc_dev(M * sizeof(uint16_t));
    d_topk_ids_        = alloc_dev(M * static_cast<size_t>(cfg_.num_experts_per_tok) * sizeof(int32_t));
    d_topk_w_          = alloc_dev(M * static_cast<size_t>(cfg_.num_experts_per_tok) * sizeof(float));
    d_shared_sig_      = alloc_dev(M * sizeof(float));
    d_shared_gu_       = alloc_dev(M * 2u * static_cast<size_t>(cfg_.shared_expert_intermediate_size) * sizeof(uint16_t));
    d_shared_silu_     = alloc_dev(M * static_cast<size_t>(cfg_.shared_expert_intermediate_size) * sizeof(uint16_t));
    d_shared_out_      = alloc_dev(M * H * sizeof(uint16_t));
    d_moe_h_           = alloc_dev(M * static_cast<size_t>(cfg_.num_experts_per_tok) * I * sizeof(uint16_t));
    if (use_w4a8_moe_prefill_ && manifest_.is_w4 && (H % 128u) == 0u && (I % 128u) == 0u) {
        const size_t k_top = static_cast<size_t>(cfg_.num_experts_per_tok);
        d_moe_x_i8_    = alloc_dev(M * H);
        d_moe_x_sc_    = alloc_dev(M * (H / 128u) * sizeof(float));
        d_moe_h_i8_    = alloc_dev(M * k_top * I);
        d_moe_h_sc_    = alloc_dev(M * k_top * (I / 128u) * sizeof(float));
    }
    if (use_int8_dense_prefill_) {
        const size_t max_k = std::max({H, static_cast<size_t>(cfg_.gdn_v_dim()),
                                       Hq * D, static_cast<size_t>(cfg_.shared_expert_intermediate_size)});
        pre_wi8_bytes_ = std::max<size_t>(8ULL << 20, 256ULL * max_k);
        d_pre_ai8_     = alloc_dev(M * max_k);
        d_pre_sx_      = alloc_dev(M * sizeof(float));
        d_pre_wi8_     = alloc_dev(pre_wi8_bytes_);
        d_pre_wsc_     = alloc_dev(16384u * sizeof(float));
    }
    d_moe_partials_    = alloc_dev(M * static_cast<size_t>(cfg_.num_experts_per_tok) * H * sizeof(uint16_t));
    d_mlp_out_         = alloc_dev(M * H * sizeof(uint16_t));
    d_wl_slots_        = alloc_dev(M * 8u * sizeof(int32_t));
    d_wl_expert_       = alloc_dev(M * 8u * sizeof(int32_t));
    d_wl_start_        = alloc_dev(M * 8u * sizeof(int32_t));
    d_wl_len_          = alloc_dev(M * 8u * sizeof(int32_t));
    d_wl_count_        = alloc_dev(sizeof(int32_t));
    d_final_h_         = alloc_dev(H * sizeof(uint16_t));
    d_logits_          = alloc_dev(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    const size_t max_lmh_wg = static_cast<size_t>((cfg_.vocab_size + 7) / 8);
    d_wg_max_val_      = alloc_dev(max_lmh_wg * sizeof(float));
    d_wg_max_idx_      = alloc_dev(max_lmh_wg * sizeof(int32_t));
    d_out_tok_         = alloc_dev(sizeof(int32_t));
    d_topk_part_val_   = alloc_dev(128u * 64u * sizeof(float));
    d_topk_part_idx_   = alloc_dev(128u * 64u * sizeof(int32_t));
    d_topk_val_        = alloc_dev(64u * sizeof(float));
    d_topk_idx_        = alloc_dev(64u * sizeof(int32_t));
    d_mass_part_       = alloc_dev(2u * static_cast<size_t>(GpuTop64Mass::kMassWorkGroups) * sizeof(float));
    d_mass_            = alloc_dev(2u * sizeof(float));
    d_dummy_           = alloc_dev(256u);

    // Optional native GPU modality encoders/decoders (their live vram_bytes() is summed dynamically by vram_bytes())
    if (opts.load_vision && manifest_.has_vision) {
        vision_ = std::make_unique<MiniCPMO55VisionEncoder>(
            l0_, cfg_, st_, manifest_, mod_vis_, mod_mcpo_, mod_ops_);
    }
    if (opts.load_audio && manifest_.has_audio) {
        audio_ = std::make_unique<MiniCPMO55AudioEncoder>(
            l0_, cfg_, st_, manifest_, mod_vis_, mod_mcpo_, mod_ops_);
    }
    if (opts.load_talker && manifest_.has_tts) {
        talker_ = std::make_unique<MiniCPMO55Talker>(
            l0_, cfg_, st_, manifest_, mod_vis_, mod_q4_, mod_q4_128_, mod_mcpo_, mod_ops_);
    }
    if (!opts.voice_file.empty())
        voice_ = std::make_unique<MiniCPMO55Voice>(l0_, mod_mcpo_, opts.voice_file);
    if (!opts.asr_dir.empty()) {
        auto muse = l0_.load_module(kdir, "muse_glimmer_ops", flags_256);
        CohereAsrNano::Modules modules{mod_ops_, mod_vis_, mod_q4_128_, mod_mcpo_, muse};
        vad_ = std::make_unique<SileroVad>(l0_, mod_mcpo_, opts.vad_file);
        asr_ = std::make_unique<CohereAsrNano>(l0_, modules, opts.asr_dir);
    }

    reset_state();

    if (opts.verbose) {
        std::fprintf(stderr,
                     "[minicpmo55] ready on %s (VRAM=%.2f GiB, prefill=%s/%s, 0-spill gated)\n",
                     l0_.device_name_.c_str(),
                     static_cast<double>(vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                     use_int8_dense_prefill_ ? "dense-s8s8" : "dense-bf16",
                     (d_moe_x_i8_ != nullptr) ? "moe-w4a8" : "moe-bf16");
    }
}

MiniCPMO55Engine::~MiniCPMO55Engine() {
    asr_.reset();
    vad_.reset();
    voice_.reset();
    talker_.reset();
    audio_.reset();
    vision_.reset();
    for (auto it = dev_allocs_.rbegin(); it != dev_allocs_.rend(); ++it) {
        l0_.free_device(it->first, it->second);
    }
}

void MiniCPMO55Engine::reset_state() {
    if (audio_) audio_->reset_stream();
    rollover_conversation();
}

void MiniCPMO55Engine::rollover_conversation() {
    canvas_.reset();
    for (auto& lw : layers_) {
        if (!lw.is_full_attn) {
            l0_.memset_zero(lw.conv_ring,
                            16u * static_cast<size_t>(cfg_.gdn_c_qkv()) * sizeof(uint16_t));
            l0_.memset_zero(lw.s_state,
                            static_cast<size_t>(cfg_.gdn_num_v_heads) *
                            static_cast<size_t>(cfg_.gdn_head_dim) *
                            static_cast<size_t>(cfg_.gdn_head_dim) * sizeof(float));
        }
    }
    if (talker_) talker_->reset_session();
    if (voice_) voice_->reset();
    l0_.sync();
}

void MiniCPMO55Engine::launch_bf16_linear(void* x, void* w, void* out, int M, int N, int K) {
    if (M == 1 && (K & 127) == 0) {
        if (N <= 128 && K >= 2048) {
            l0_.launch(k_bf16_gemv_s16_m1_, static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u,
                       x, w, out, N, K);
        } else {
            l0_.launch(k_bf16_gemv_s8_m1_, static_cast<uint32_t>(N), 1u, 1u, 128u, 1u, 1u,
                       x, w, out, N, K);
        }
    } else if (M <= 8 && (K & 127) == 0) {
        l0_.launch(k_bf16_gemv_m_, static_cast<uint32_t>(N), 1u, 1u, 64u, 1u, 1u,
                   x, w, out, M, N, K);
    } else if (use_int8_dense_prefill_ && M >= 128 && N > 512 && (K % 64) == 0 && d_pre_ai8_ != nullptr) {
        l0_.launch(k_bf16_actq_i8_, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u,
                   x, d_pre_ai8_, d_pre_sx_, M, K);
        int strip_n = std::min(16384, static_cast<int>(pre_wi8_bytes_ / static_cast<size_t>(K)) & ~255);
        if (strip_n < 256) strip_n = 256;
        const uint32_t gy = static_cast<uint32_t>((M + 255) / 256);
        for (int n_begin = 0; n_begin < N; n_begin += strip_n) {
            const int n_cnt = std::min(strip_n, N - n_begin);
            l0_.launch(k_bf16_w_strip_i8_, static_cast<uint32_t>(n_cnt), 1u, 1u, 128u, 1u, 1u,
                       w, d_pre_wi8_, d_pre_wsc_, n_begin, n_cnt, K);
            l0_.launch(k_i8_gemm_s8s8_, static_cast<uint32_t>((n_cnt + 127) / 128), gy, 1u, 512u, 1u, 1u,
                       d_pre_ai8_, d_pre_sx_, d_pre_wi8_, d_pre_wsc_, out, M, n_cnt, K, N, n_begin);
        }
    } else if (M >= 128 && N > 512 && (K % 32) == 0) {
        l0_.launch(k_bf16_gemm_v2_,
                   static_cast<uint32_t>((N + 255) / 256),
                   static_cast<uint32_t>((M + 255) / 256), 1u,
                   512u, 1u, 1u,
                   x, w, out, M, N, K, 8);
    } else if (M > 8 && (K % 32) == 0) {
        l0_.launch(k_bf16_gemm_fast_,
                   static_cast<uint32_t>((N + 63) / 64),
                   static_cast<uint32_t>((M + 63) / 64), 1u,
                   128u, 1u, 1u,
                   x, w, out, M, N, K);
    } else {
        l0_.launch(k_bf16_lin_,
                   static_cast<uint32_t>((N + 15) / 16),
                   static_cast<uint32_t>(M), 1u,
                   128u, 1u, 1u,
                   x, w, out, N, K);
    }
}

void MiniCPMO55Engine::run_gdn_layer(const LayerWeights& lw, int M) {
    const int H = cfg_.hidden_size;        // 2048
    const int Hk = cfg_.gdn_num_k_heads;   // 16
    const int Hv = cfg_.gdn_num_v_heads;   // 32
    const int c_qkv = cfg_.gdn_c_qkv();    // 8192
    const int z_dim = cfg_.gdn_v_dim();    // 4096
    const int qkvz_stride = c_qkv + z_dim; // 12288
    const int ab_stride = 2 * Hv;          // 64

    const size_t qkvz_begin = l0_.ts_cursor_;
    launch_bf16_linear(d_norm_, lw.w_qkvz, d_qkvz_, M, qkvz_stride, H);
    launch_bf16_linear(d_norm_, lw.w_ab, d_ab_, M, ab_stride, H);
    if (M == 1 && l0_.ts_mbu_active()) {
        l0_.ts_mbu_.push_back({qkvz_begin, l0_.ts_cursor_, "gdn.in_proj.bf16",
                               static_cast<size_t>(qkvz_stride + ab_stride) * H * sizeof(uint16_t)});
    }

    if (M > 8) {
        for (int t0 = 0; t0 < M; t0 += kWySub) {
            const int ms = std::min(kWySub, M - t0);
            const int n_chunks = (ms + 63) / 64;
            l0_.launch(k_gdn_conv_pre_,
                       static_cast<uint32_t>((c_qkv + 2047) / 2048),
                       static_cast<uint32_t>((ms + 15) / 16), 1u,
                       256u, 1u, 1u,
                       d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_positions_,
                       ms, c_qkv, qkvz_stride, t0);
            l0_.launch(k_gdn_prep_qkab_,
                       static_cast<uint32_t>((ms + 3) / 4),
                       static_cast<uint32_t>(Hk), 1u,
                       64u, 1u, 1u,
                       d_qkv_conv_,
                       static_cast<uint16_t*>(d_ab_) + static_cast<size_t>(t0) * ab_stride,
                       lw.a_log, lw.dt_bias,
                       d_wy_qn_, d_wy_kn_, d_wy_dec_, d_wy_bet_,
                       ms, Hk, Hv, ab_stride);
            l0_.launch(k_gdn_wy_prep_,
                       static_cast<uint32_t>(n_chunks),
                       static_cast<uint32_t>(Hv), 1u,
                       128u, 1u, 1u,
                       d_qkv_conv_, d_wy_qn_, d_wy_kn_, d_wy_dec_, d_wy_bet_,
                       d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                       ms, Hk, Hv, n_chunks);
            l0_.launch(k_gdn_wy_recur_, 4u, static_cast<uint32_t>(Hv), 1u, 128u, 1u, 1u,
                       d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                       lw.s_state, d_gdn_o_, ms, Hv, n_chunks, 1, 1);
            l0_.launch(k_gdn_norm_gate_, static_cast<uint32_t>(Hv), static_cast<uint32_t>(ms), 1u,
                       16u, 1u, 1u,
                       d_gdn_o_,
                       static_cast<uint16_t*>(d_qkvz_) + static_cast<size_t>(t0) * qkvz_stride,
                       lw.gdn_norm,
                       static_cast<uint16_t*>(d_gdn_y_) + static_cast<size_t>(t0) * z_dim,
                       c_qkv, qkvz_stride, Hv, cfg_.rms_norm_eps);
        }
        l0_.launch(k_gdn_conv_ring_,
                   static_cast<uint32_t>((c_qkv + 255) / 256), 3u, 1u,
                   256u, 1u, 1u,
                   d_qkvz_, lw.conv_ring, d_positions_, M, c_qkv, qkvz_stride);
    } else {
        const int commit_ring = 1, save_raw = 0, ab_off = 0, ab_dim = 0;
        l0_.launch(k_gdn_conv_,
                   static_cast<uint32_t>((c_qkv + 255) / 256), 1u, 1u,
                   256u, 1u, 1u,
                   d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_dummy_, d_dummy_,
                   d_positions_, M, c_qkv, qkvz_stride, ab_off, ab_dim, commit_ring, save_raw);
        if (M >= 2) {
            l0_.launch(k_gdn_step_m8_, static_cast<uint32_t>(Hv), 4u, 1u, 128u, 1u, 1u,
                       d_qkv_conv_, d_ab_, lw.a_log, lw.dt_bias, lw.s_state, d_gdn_o_,
                       M, Hk, Hv, ab_stride, 1, 1);
        } else {
            l0_.launch(k_gdn_step_,
                       static_cast<uint32_t>(Hv),
                       static_cast<uint32_t>(cfg_.gdn_head_dim / 8), 1u,
                       128u, 1u, 1u,
                       d_qkv_conv_, d_ab_, lw.a_log, lw.dt_bias, lw.s_state, d_gdn_o_,
                       M, Hk, Hv, ab_stride, 1, 1);
        }
        l0_.launch(k_gdn_norm_gate_, static_cast<uint32_t>(Hv), static_cast<uint32_t>(M), 1u,
                   16u, 1u, 1u,
                   d_gdn_o_, d_qkvz_, lw.gdn_norm, d_gdn_y_,
                   c_qkv, qkvz_stride, Hv, cfg_.rms_norm_eps);
    }

    const size_t out_begin = l0_.ts_cursor_;
    launch_bf16_linear(d_gdn_y_, lw.gdn_out, d_o_out_, M, H, z_dim);
    if (M == 1 && l0_.ts_mbu_active()) {
        l0_.ts_mbu_.push_back({out_begin, l0_.ts_cursor_, "gdn.out_proj.bf16",
                               static_cast<size_t>(H) * z_dim * sizeof(uint16_t)});
    }
}

void MiniCPMO55Engine::run_full_attn_layer(const LayerWeights& lw, int M, int max_kv_pos) {
    const int H = cfg_.hidden_size;      // 2048
    const int Hq = cfg_.num_heads;       // 16
    const int Hkv = cfg_.num_kv_heads;   // 2
    const int D = cfg_.head_dim;         // 256
    const int gqa = Hq / Hkv;            // 8
    const int qkv_gate_n = Hq * 2 * D + 2 * Hkv * D; // 9216
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    const size_t qkv_begin = l0_.ts_cursor_;
    launch_bf16_linear(d_norm_, lw.w_qkv_gate, d_qkv_gate_, M, qkv_gate_n, H);
    if (M == 1 && l0_.ts_mbu_active()) {
        l0_.ts_mbu_.push_back({qkv_begin, l0_.ts_cursor_, "attn.qkv.bf16",
                               static_cast<size_t>(qkv_gate_n) * H * sizeof(uint16_t)});
    }

    l0_.launch(k_qkv_gate_mrope_,
               static_cast<uint32_t>(Hq + Hkv), static_cast<uint32_t>(M), 1u,
               128u, 1u, 1u,
               d_qkv_gate_, d_positions_, d_mrope_pos_, d_inv_freq_, lw.q_norm, lw.k_norm,
               d_q_, d_gate_, lw.k_cache, lw.v_cache, Hq, Hkv, cfg_.rms_norm_eps);

    if (M >= 64) {
        const uint32_t gx_fa = static_cast<uint32_t>((M + 63) / 64);
        const uint32_t gz_fa = static_cast<uint32_t>((gqa + 1) / 2);
        l0_.launch(k_attn_pre_xmx_, gx_fa, static_cast<uint32_t>(Hkv), gz_fa, 256u, 1u, 1u,
                   d_q_, lw.k_cache, lw.v_cache, d_positions_, d_attn_out_,
                   M, Hq, Hkv, scale);
    } else {
        const int ns = mcpo_choose_splits(max_kv_pos, kMaxSplits);
        l0_.launch(k_attn_dec_slm_,
                   static_cast<uint32_t>(ns), static_cast<uint32_t>(Hkv), static_cast<uint32_t>(M),
                   static_cast<uint32_t>(std::max(8, gqa) * 16), 1u, 1u,
                   d_q_, lw.k_cache, lw.v_cache, d_positions_,
                   d_mid_o_, d_mid_ml_, d_attn_out_,
                   Hq, Hkv, D, ns, 0, 0, scale);
        if (ns > 1) {
            l0_.launch(k_attn_dec_s2_, static_cast<uint32_t>(Hq), static_cast<uint32_t>(M), 1u,
                       256u, 1u, 1u,
                       d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, ns);
        }
    }

    l0_.launch(k_attn_gate_mul_,
               static_cast<uint32_t>((Hq * D + 2047) / 2048), static_cast<uint32_t>(M), 1u,
               256u, 1u, 1u,
               d_attn_out_, d_gate_, Hq * D);

    const size_t o_begin = l0_.ts_cursor_;
    launch_bf16_linear(d_attn_out_, lw.o_proj, d_o_out_, M, H, Hq * D);
    if (M == 1 && l0_.ts_mbu_active()) {
        l0_.ts_mbu_.push_back({o_begin, l0_.ts_cursor_, "attn.o_proj.bf16",
                               static_cast<size_t>(H) * Hq * D * sizeof(uint16_t)});
    }
}

void MiniCPMO55Engine::run_moe_layer(const LayerWeights& lw, int M) {
    const int H = cfg_.hidden_size;           // 2048
    const int E = cfg_.num_experts;           // 256
    const int K_top = cfg_.num_experts_per_tok; // 8
    const int I = cfg_.moe_intermediate_size; // 512
    const int I_sh = cfg_.shared_expert_intermediate_size; // 512

    // 1. Router logits + shared expert gate + exact FP32 top-8 softmax
    launch_bf16_linear(d_norm_, lw.router_w, d_router_logits_, M, E, H);
    launch_bf16_linear(d_norm_, lw.shared_gate_w, d_shared_gate_raw_, M, 1, H);
    l0_.launch(k_router_topk8_, static_cast<uint32_t>(M), 1u, 1u, 16u, 1u, 1u,
               d_router_logits_, d_shared_gate_raw_, d_topk_ids_, d_topk_w_, d_shared_sig_, M, E);

    // 2. Shared expert (always active, BF16)
    const size_t sh_begin = l0_.ts_cursor_;
    launch_bf16_linear(d_norm_, lw.shared_gu_w, d_shared_gu_, M, 2 * I_sh, H);
    l0_.launch(k_silu_mul_, static_cast<uint32_t>((I_sh + 255) / 256), static_cast<uint32_t>(M), 1u,
               256u, 1u, 1u, d_shared_gu_, d_shared_silu_, I_sh);
    launch_bf16_linear(d_shared_silu_, lw.shared_down_w, d_shared_out_, M, H, I_sh);
    if (M == 1 && l0_.ts_mbu_active()) {
        l0_.ts_mbu_.push_back({sh_begin, l0_.ts_cursor_, "moe.shared.bf16",
                               static_cast<size_t>(3 * I_sh) * H * sizeof(uint16_t)});
    }

    // 3. Routed experts (8 active per token)
    const size_t moe_begin = l0_.ts_cursor_;
    if (lw.is_w4) {
        const int total_slots = M * K_top;
        if (M > 8) {
            const bool can_w4a8 = use_w4a8_moe_prefill_ &&
                                  d_moe_x_i8_ != nullptr && d_moe_h_i8_ != nullptr &&
                                  (H % 256) == 0 && (I % 128) == 0 &&
                                  ((reinterpret_cast<uintptr_t>(lw.gu_packed) & 63u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(lw.down_packed) & 63u) == 0u);
            if (can_w4a8) {
                const int x_groups = M * (H / 128);
                l0_.launch(k_moe_actq_g128_,
                           static_cast<uint32_t>((x_groups + 7) / 8), 1u, 1u,
                           128u, 1u, 1u,
                           d_norm_, d_moe_x_i8_, d_moe_x_sc_, x_groups);
                l0_.launch(k_moe_build_wl64_, 1u, 1u, 1u, 256u, 1u, 1u,
                           d_topk_ids_, d_wl_slots_, d_wl_expert_, d_wl_start_, d_wl_len_, d_wl_count_,
                           total_slots);
                const uint32_t max_tiles = static_cast<uint32_t>(
                    std::min(total_slots, E + (total_slots + 63) / 64));
                l0_.launch(k_moe_w4a8_gu_wl_,
                           static_cast<uint32_t>(I / 128), max_tiles, 1u,
                           256u, 1u, 1u,
                           d_moe_x_i8_, d_moe_x_sc_,
                           d_wl_slots_, d_wl_expert_, d_wl_start_, d_wl_len_, d_wl_count_,
                           lw.gu_packed, lw.gu_scale, d_moe_h_i8_, d_moe_h_sc_, I, H);
                l0_.launch(k_moe_w4a8_dn_wl_,
                           static_cast<uint32_t>(H / 256), max_tiles, 1u,
                           256u, 1u, 1u,
                           d_moe_h_i8_, d_moe_h_sc_,
                           d_wl_slots_, d_wl_expert_, d_wl_start_, d_wl_len_, d_wl_count_,
                           lw.down_packed, lw.down_scale, d_moe_partials_, H, I);
            } else {
                l0_.launch(k_moe_build_wl_, 1u, 1u, 1u, 256u, 1u, 1u,
                           d_topk_ids_, d_wl_slots_, d_wl_expert_, d_wl_start_, d_wl_len_, d_wl_count_,
                           total_slots);
                const uint32_t max_tiles = static_cast<uint32_t>(
                    std::min(total_slots, E + (total_slots + 31) / 32));
                l0_.launch(k_moe_w4_gu_wl_,
                           static_cast<uint32_t>((I + 63) / 64), max_tiles, 1u,
                           128u, 1u, 1u,
                           d_norm_, d_wl_slots_, d_wl_expert_, d_wl_start_, d_wl_len_, d_wl_count_,
                           lw.gu_packed, lw.gu_scale, d_moe_h_, I, H);
                l0_.launch(k_moe_w4_dn_wl_,
                           static_cast<uint32_t>((H + 63) / 64), max_tiles, 1u,
                           128u, 1u, 1u,
                           d_moe_h_, d_wl_slots_, d_wl_expert_, d_wl_start_, d_wl_len_, d_wl_count_,
                           lw.down_packed, lw.down_scale, d_moe_partials_, H, I);
            }
        } else {
            l0_.launch(k_moe_w4_gu_idx_,
                       static_cast<uint32_t>((I + 15) / 16), static_cast<uint32_t>(total_slots), 1u,
                       256u, 1u, 1u,
                       d_norm_, d_topk_ids_, lw.gu_packed, lw.gu_scale, d_moe_h_,
                       M, K_top, I, H);
            l0_.launch(k_moe_w4_dn_idx_,
                       static_cast<uint32_t>((H + 15) / 16), static_cast<uint32_t>(total_slots), 1u,
                       256u, 1u, 1u,
                       d_moe_h_, d_topk_ids_, lw.down_packed, lw.down_scale, d_moe_partials_,
                       M, K_top, H, I);
        }
        if (M == 1 && l0_.ts_mbu_active()) {
            const size_t active_w4_bytes =
                static_cast<size_t>(K_top) *
                (static_cast<size_t>(2 * I) * (H / 2 + (H / 128) * 2) +
                 static_cast<size_t>(H) * (I / 2 + (I / 128) * 2));
            l0_.ts_mbu_.push_back({moe_begin, l0_.ts_cursor_, "moe.routed.int4", active_w4_bytes});
        }
    } else {
        const int total_slots = M * K_top;
        l0_.launch(k_moe_bf16_gu_idx_,
                   static_cast<uint32_t>((I + 15) / 16), static_cast<uint32_t>(total_slots), 1u,
                   256u, 1u, 1u,
                   d_norm_, d_topk_ids_, lw.gu_packed, d_moe_h_, M, K_top, I, H);
        l0_.launch(k_moe_bf16_dn_idx_,
                   static_cast<uint32_t>((H + 15) / 16), static_cast<uint32_t>(total_slots), 1u,
                   256u, 1u, 1u,
                   d_moe_h_, d_topk_ids_, lw.down_packed, d_moe_partials_, M, K_top, H, I);
        if (M == 1 && l0_.ts_mbu_active()) {
            const size_t active_bf16_bytes =
                static_cast<size_t>(K_top) * static_cast<size_t>(3 * I) * H * sizeof(uint16_t);
            l0_.ts_mbu_.push_back({moe_begin, l0_.ts_cursor_, "moe.routed.bf16", active_bf16_bytes});
        }
    }

    // 4. Deterministic ascending-expert-ID reduction + sigmoid-gated shared expert
    if (M > 8 && (H % 8) == 0) {
        l0_.launch(k_moe_reduce_v8_,
                   static_cast<uint32_t>(((H / 8) + 255) / 256), static_cast<uint32_t>(M), 1u,
                   256u, 1u, 1u,
                   d_moe_partials_, d_topk_ids_, d_topk_w_, d_shared_out_, d_shared_sig_, d_mlp_out_,
                   M, H);
    } else {
        l0_.launch(k_moe_reduce_,
                   static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(M), 1u,
                   256u, 1u, 1u,
                   d_moe_partials_, d_topk_ids_, d_topk_w_, d_shared_out_, d_shared_sig_, d_mlp_out_,
                   M, H);
    }
}

int MiniCPMO55Engine::run_forward_chunk(const int* tok_ids,
                                        const int* kv_pos,
                                        const int* mrope_pos,
                                        int M,
                                        const std::vector<MiniCPMO55MediaRowSpan>* media_spans,
                                        int batch_offset,
                                        bool compute_logits) {
    if (M <= 0 || M > prefill_chunk_) {
        throw std::runtime_error("MiniCPMO55Engine::run_forward_chunk: invalid M=" + std::to_string(M));
    }
    const int H = cfg_.hidden_size; // 2048
    const int max_kv_pos = kv_pos[M - 1];
    if (max_kv_pos >= max_seq_) {
        throw std::runtime_error("MiniCPMO55Engine: context length exceeded max_seq=" +
                                 std::to_string(max_seq_));
    }

    // Prepare media rows overlapping [batch_offset, batch_offset + M)
    std::vector<uint16_t> media_buf;
    std::vector<int32_t> media_dst;
    if (media_spans != nullptr) {
        for (const auto& sp : *media_spans) {
            if (!sp.embeds_bf16 || sp.num_tokens <= 0) continue;
            const int s0 = std::max(sp.start_index, batch_offset);
            const int s1 = std::min(sp.start_index + sp.num_tokens, batch_offset + M);
            if (s0 >= s1) continue;
            const int cnt = s1 - s0;
            const size_t prev_rows = media_dst.size();
            media_dst.resize(prev_rows + static_cast<size_t>(cnt));
            media_buf.resize((prev_rows + static_cast<size_t>(cnt)) * H);
            for (int r = 0; r < cnt; ++r) {
                media_dst[prev_rows + static_cast<size_t>(r)] = (s0 - batch_offset) + r;
            }
            std::memcpy(media_buf.data() + prev_rows * H,
                        sp.embeds_bf16 + static_cast<size_t>(s0 - sp.start_index) * H,
                        static_cast<size_t>(cnt) * H * sizeof(uint16_t));
        }
    }

    int next_tok = 0;
    const auto t_ts0 = std::chrono::steady_clock::now();
    {
        L0Runtime::DmaUnwindGuard guard(l0_);
        if (l0_.ts_enabled_) l0_.ts_begin();
        l0_.h2d(d_tok_ids_, tok_ids, static_cast<size_t>(M) * sizeof(int32_t));
        l0_.h2d(d_positions_, kv_pos, static_cast<size_t>(M) * sizeof(int32_t));
        l0_.h2d(d_mrope_pos_, mrope_pos, static_cast<size_t>(M) * 3u * sizeof(int32_t));

        const float emb_scale = 1.0f;
        l0_.launch(k_embed_,
                   static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(M), 1u,
                   256u, 1u, 1u,
                   d_embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);

        if (!media_dst.empty()) {
            const int n_media = static_cast<int>(media_dst.size());
            l0_.h2d(d_media_rows_, media_buf.data(), media_buf.size() * sizeof(uint16_t));
            l0_.h2d(d_media_idx_, media_dst.data(), media_dst.size() * sizeof(int32_t));
            l0_.sync();
            l0_.launch(k_scatter_media_,
                       static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(n_media), 1u,
                       256u, 1u, 1u,
                       d_media_rows_, d_media_idx_, d_hidden_, n_media, H);
        }

        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& lw = layers_[static_cast<size_t>(l)];
            if (l == 0) {
                l0_.launch(k_rmsnorm_1pw_, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                           d_hidden_, lw.in_norm, d_norm_, H, cfg_.rms_norm_eps);
            } else {
                l0_.launch(k_add_rmsnorm_1pw_, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                           d_hidden_, d_mlp_out_, lw.in_norm, d_norm_, H, cfg_.rms_norm_eps);
            }

            if (!lw.is_full_attn) {
                run_gdn_layer(lw, M);
            } else {
                run_full_attn_layer(lw, M, max_kv_pos);
            }

            l0_.launch(k_add_rmsnorm_1pw_, static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u,
                       d_hidden_, d_o_out_, lw.post_norm, d_norm_, H, cfg_.rms_norm_eps);

            run_moe_layer(lw, M);
        }

        // Add final layer's MoE residual
        l0_.launch(k_res_add_,
                   static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(M), 1u,
                   256u, 1u, 1u,
                   d_hidden_, d_mlp_out_, H);

        if (compute_logits) {
            void* last_row = static_cast<uint16_t*>(d_hidden_) + static_cast<size_t>(M - 1) * H;
            l0_.launch(k_rmsnorm_1pw_, 1u, 1u, 1u, 256u, 1u, 1u,
                       last_row, d_final_norm_, d_final_h_, H, cfg_.rms_norm_eps);

            const size_t head_begin = l0_.ts_cursor_;
            const int V = cfg_.vocab_size;
            const uint32_t nwg = static_cast<uint32_t>((V + 7) / 8);
            const float softcap = 0.0f;
            l0_.launch(k_lm_head_gemv_, nwg, 1u, 1u, 128u, 1u, 1u,
                       d_final_h_, d_lm_head_, d_logits_, d_wg_max_val_, d_wg_max_idx_,
                       1, V, H, softcap);
            l0_.launch(k_argmax_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
                       d_wg_max_val_, d_wg_max_idx_, d_out_tok_, static_cast<int>(nwg));
            if (M == 1 && l0_.ts_mbu_active()) {
                l0_.ts_mbu_.push_back({head_begin, l0_.ts_cursor_, "lm_head.bf16",
                                       static_cast<size_t>(V) * H * sizeof(uint16_t)});
            }
            l0_.d2h(&next_tok, d_out_tok_, sizeof(int32_t));
        }
        l0_.sync();
        if (l0_.ts_enabled_) {
            const double wms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_ts0).count();
            char tag[64];
            std::snprintf(tag, sizeof(tag), "mcpo M=%d pos0=%d", M, kv_pos[0]);
            l0_.ts_dump(tag, wms);
        }
    }
    return next_tok;
}

int MiniCPMO55Engine::prefill_tokens(const std::vector<int>& token_ids,
                                     const PrefillChunkCallback& on_chunk_done) {
    return prefill_multimodal(token_ids, {}, nullptr, on_chunk_done);
}

int MiniCPMO55Engine::prefill_multimodal(const std::vector<int>& token_ids,
                                         const std::vector<MiniCPMO55MediaRowSpan>& media_spans,
                                         const std::vector<std::array<int, 3>>* explicit_mrope,
                                         const PrefillChunkCallback& on_chunk_done) {
    const int total = static_cast<int>(token_ids.size());
    if (total <= 0) {
        throw std::runtime_error("MiniCPMO55Engine::prefill_multimodal: empty token_ids");
    }
    // Reserve the whole unit before advancing canvas_ or GPU KV/GDN state.
    if (canvas_.kv_cursor() + total > max_seq_) {
        throw std::runtime_error("MiniCPMO55Engine::prefill_multimodal: unit requires " +
                                 std::to_string(total) + " positions from kv_cursor=" +
                                 std::to_string(canvas_.kv_cursor()) + ", exceeds max_seq=" +
                                 std::to_string(max_seq_));
    }

    // Build physical kv_pos and 3D M-RoPE coordinates against a staged copy of CanvasStreamPositions
    // so validation errors never mutate engine state.
    std::vector<int> kv_pos(static_cast<size_t>(total));
    std::vector<int> mrope_flat(static_cast<size_t>(total) * 3u);
    CanvasStreamPositions next_canvas = canvas_;

    if (explicit_mrope != nullptr) {
        if (static_cast<int>(explicit_mrope->size()) != total) {
            throw std::runtime_error("MiniCPMO55Engine::prefill_multimodal: explicit_mrope length mismatch");
        }
        int base_kv = next_canvas.kv_cursor();
        int max_c = next_canvas.canvas_cursor();
        for (int i = 0; i < total; ++i) {
            kv_pos[static_cast<size_t>(i)] = base_kv + i;
            const auto& tri = (*explicit_mrope)[static_cast<size_t>(i)];
            mrope_flat[static_cast<size_t>(i) * 3u + 0u] = tri[0];
            mrope_flat[static_cast<size_t>(i) * 3u + 1u] = tri[1];
            mrope_flat[static_cast<size_t>(i) * 3u + 2u] = tri[2];
            max_c = std::max(max_c, std::max({tri[0], tri[1], tri[2]}) + 1);
        }
        next_canvas.restore(CanvasStreamPositions::Snapshot{base_kv + total, max_c});
    } else {
        // Index media spans by start_index so vision grids & audio segments advance CanvasStreamPositions
        std::vector<int> span_at(static_cast<size_t>(total), -1);
        for (int s = 0; s < static_cast<int>(media_spans.size()); ++s) {
            const auto& sp = media_spans[static_cast<size_t>(s)];
            if (sp.num_tokens <= 0) continue;
            if (sp.start_index < 0 || sp.start_index + sp.num_tokens > total) {
                throw std::runtime_error("MiniCPMO55Engine::prefill_multimodal: media span out of bounds");
            }
            span_at[static_cast<size_t>(sp.start_index)] = s;
        }

        int i = 0;
        std::vector<MiniCPMO55RowPos> rows;
        while (i < total) {
            // Canonical unsliced image group: <image> + (grid_h*grid_w vision rows) + </image>
            if (i + 1 < total && token_ids[static_cast<size_t>(i)] == manifest_.tokens.image_start) {
                const int si_next = span_at[static_cast<size_t>(i + 1)];
                if (si_next >= 0) {
                    const auto& sp = media_spans[static_cast<size_t>(si_next)];
                    if (sp.grid_h > 0 && sp.grid_w > 0 &&
                        i + 1 + sp.num_tokens < total &&
                        token_ids[static_cast<size_t>(i + 1 + sp.num_tokens)] == manifest_.tokens.image_end) {
                        if (sp.grid_h * sp.grid_w != sp.num_tokens) {
                            throw std::runtime_error("MiniCPMO55Engine: vision grid_h*grid_w != num_tokens");
                        }
                        rows.clear();
                        next_canvas.append_unsliced_image_group(sp.grid_h, sp.grid_w, rows);
                        const int n_grp = static_cast<int>(rows.size()); // num_tokens + 2
                        for (int k = 0; k < n_grp; ++k) {
                            kv_pos[static_cast<size_t>(i + k)] = rows[static_cast<size_t>(k)].kv;
                            mrope_flat[static_cast<size_t>(i + k) * 3u + 0u] = rows[static_cast<size_t>(k)].t;
                            mrope_flat[static_cast<size_t>(i + k) * 3u + 1u] = rows[static_cast<size_t>(k)].h;
                            mrope_flat[static_cast<size_t>(i + k) * 3u + 2u] = rows[static_cast<size_t>(k)].w;
                        }
                        i += n_grp;
                        continue;
                    }
                }
            }

            const int si = span_at[static_cast<size_t>(i)];
            if (si >= 0) {
                const auto& sp = media_spans[static_cast<size_t>(si)];
                if (sp.grid_h > 0 && sp.grid_w > 0) {
                    if (sp.grid_h * sp.grid_w != sp.num_tokens) {
                        throw std::runtime_error("MiniCPMO55Engine: vision grid_h*grid_w != num_tokens");
                    }
                    // Unflanked vision span fallback: assign (p, p+r, p+c) and advance canvas cursor
                    const int p = next_canvas.canvas_cursor();
                    int kv0 = next_canvas.kv_cursor();
                    for (int r = 0; r < sp.grid_h; ++r) {
                        for (int c = 0; c < sp.grid_w; ++c) {
                            const int k = r * sp.grid_w + c;
                            kv_pos[static_cast<size_t>(i + k)] = kv0++;
                            mrope_flat[static_cast<size_t>(i + k) * 3u + 0u] = p;
                            mrope_flat[static_cast<size_t>(i + k) * 3u + 1u] = p + r;
                            mrope_flat[static_cast<size_t>(i + k) * 3u + 2u] = p + c;
                        }
                    }
                    next_canvas.restore(CanvasStreamPositions::Snapshot{kv0, p + std::max(sp.grid_h, sp.grid_w) + 1});
                } else {
                    for (int k = 0; k < sp.num_tokens; ++k) {
                        const auto pos = next_canvas.next_scalar();
                        kv_pos[static_cast<size_t>(i + k)] = pos.kv;
                        mrope_flat[static_cast<size_t>(i + k) * 3u + 0u] = pos.t;
                        mrope_flat[static_cast<size_t>(i + k) * 3u + 1u] = pos.h;
                        mrope_flat[static_cast<size_t>(i + k) * 3u + 2u] = pos.w;
                    }
                }
                i += sp.num_tokens;
            } else {
                const auto pos = next_canvas.next_scalar();
                kv_pos[static_cast<size_t>(i)] = pos.kv;
                mrope_flat[static_cast<size_t>(i) * 3u + 0u] = pos.t;
                mrope_flat[static_cast<size_t>(i) * 3u + 1u] = pos.h;
                mrope_flat[static_cast<size_t>(i) * 3u + 2u] = pos.w;
                ++i;
            }
        }
    }

    int next_tok = 0;
    int executed = 0;
    for (int off = 0; off < total; off += prefill_chunk_) {
        if (on_chunk_done && !on_chunk_done(off, total)) {
            if (executed > 0) {
                int max_c = canvas_.canvas_cursor();
                for (int k = 0; k < executed; ++k) {
                    max_c = std::max(max_c, std::max({mrope_flat[static_cast<size_t>(k) * 3u + 0u],
                                                      mrope_flat[static_cast<size_t>(k) * 3u + 1u],
                                                      mrope_flat[static_cast<size_t>(k) * 3u + 2u]}) + 1);
                }
                canvas_.restore(CanvasStreamPositions::Snapshot{kv_pos[static_cast<size_t>(executed - 1)] + 1, max_c});
            }
            return -1;
        }
        const int M = std::min(prefill_chunk_, total - off);
        const bool is_last = (off + M == total);
        next_tok = run_forward_chunk(token_ids.data() + off,
                                     kv_pos.data() + off,
                                     mrope_flat.data() + static_cast<size_t>(off) * 3u,
                                     M,
                                     media_spans.empty() ? nullptr : &media_spans,
                                     off,
                                     is_last);
        executed = off + M;
    }
    canvas_ = next_canvas;
    return next_tok;
}

int MiniCPMO55Engine::step_token(int token_id) {
    if (canvas_.kv_cursor() + 1 > max_seq_) {
        throw std::runtime_error("MiniCPMO55Engine::step_token: kv_cursor=" +
                                 std::to_string(canvas_.kv_cursor()) + " reached max_seq=" +
                                 std::to_string(max_seq_));
    }
    const auto pos = canvas_.next_scalar();
    const int mrope[3] = {pos.t, pos.h, pos.w};
    return run_forward_chunk(&token_id, &pos.kv, mrope, 1, nullptr, 0, true);
}

void MiniCPMO55Engine::read_logits(std::vector<float>& out_logits) {
    out_logits.resize(static_cast<size_t>(cfg_.vocab_size));
    read_logits_row(0, out_logits.data());
}

void MiniCPMO55Engine::read_logits_row(int row, float* dst) {
    if (row != 0) {
        throw std::runtime_error("MiniCPMO55Engine::read_logits_row: only row 0 is active");
    }
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.d2h(dst, d_logits_, static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    l0_.sync();
}

void MiniCPMO55Engine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    constexpr int K = GpuTop64Mass::K;
    constexpr int nwg = 128;
    constexpr int n_cand = nwg * K;
    constexpr int mass_wg = GpuTop64Mass::kMassWorkGroups;

    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.launch(k_topk_s1_, static_cast<uint32_t>(nwg), 1u, 1u, 256u, 1u, 1u,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, nwg);
    l0_.launch(k_topk_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_, n_cand, K, cfg_.vocab_size);
    l0_.d2h(out.val, d_topk_val_, static_cast<size_t>(K) * sizeof(float));
    l0_.d2h(out.idx, d_topk_idx_, static_cast<size_t>(K) * sizeof(int));

    l0_.launch(k_mass_s1_, static_cast<uint32_t>(mass_wg), 1u, 1u, 256u, 1u, 1u,
               d_logits_, d_topk_val_, d_mass_part_, cfg_.vocab_size, temperature);
    l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
               d_mass_part_, d_mass_, mass_wg);
    float mass_out[2] = {0.0f, 0.0f};
    l0_.d2h(mass_out, d_mass_, sizeof(mass_out));
    l0_.sync();

    out.mass = mass_out[0];
    out.row_has_nan = (mass_out[1] != 0.0f);
}

void MiniCPMO55Engine::read_final_hidden_bf16(std::vector<uint16_t>& out_bf16) {
    out_bf16.resize(static_cast<size_t>(cfg_.hidden_size));
    L0Runtime::DmaUnwindGuard guard(l0_);
    l0_.d2h(out_bf16.data(), d_final_h_, out_bf16.size() * sizeof(uint16_t));
    l0_.sync();
}

std::pair<float, float> MiniCPMO55Engine::read_last_listen_speak_logits() {
    float listen_logit = 0.0f;
    float speak_logit = 0.0f;
    const auto* logits_ptr = static_cast<const float*>(d_logits_);
    {
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.d2h(&listen_logit, logits_ptr + manifest_.tokens.listen, sizeof(float));
        l0_.d2h(&speak_logit,  logits_ptr + manifest_.tokens.speak,  sizeof(float));
        l0_.sync();
    }
    return {listen_logit, speak_logit};
}

MiniCPMO55LsDecision MiniCPMO55Engine::eval_last_listen_speak_decision(double threshold,
                                                                       bool open_turn,
                                                                       bool turn_interrupted,
                                                                       int remaining_force_listen,
                                                                       bool revised_open_turn_priority) {
    const auto [listen_logit, speak_logit] = read_last_listen_speak_logits();
    return evaluate_minicpmo55_ls_decision(listen_logit, speak_logit, threshold,
                                           open_turn, turn_interrupted,
                                           remaining_force_listen, revised_open_turn_priority,
                                           manifest_.tokens);
}

size_t MiniCPMO55Engine::estimated_kv_snapshot_bytes() const noexcept {
    const size_t kv_elems = static_cast<size_t>(canvas_.kv_cursor()) *
                            static_cast<size_t>(cfg_.num_kv_heads) *
                            static_cast<size_t>(cfg_.head_dim);
    const size_t conv_elems = 16u * static_cast<size_t>(cfg_.gdn_c_qkv());
    const size_t s_elems = static_cast<size_t>(cfg_.gdn_num_v_heads) *
                           static_cast<size_t>(cfg_.gdn_head_dim) *
                           static_cast<size_t>(cfg_.gdn_head_dim);
    size_t n_fa = 0, n_gdn = 0;
    for (const auto& lw : layers_) {
        if (lw.is_full_attn) ++n_fa;
        else ++n_gdn;
    }
    return n_fa * 2u * kv_elems * sizeof(uint16_t) +
           n_gdn * (conv_elems * sizeof(uint16_t) + s_elems * sizeof(float));
}

MiniCPMO55KvSnapshot MiniCPMO55Engine::capture_kv_snapshot() {
    MiniCPMO55KvSnapshot snap;
    snap.kv_cursor = canvas_.kv_cursor();
    snap.canvas_cursor = canvas_.canvas_cursor();

    const size_t kv_elems = static_cast<size_t>(snap.kv_cursor) *
                            static_cast<size_t>(cfg_.num_kv_heads) *
                            static_cast<size_t>(cfg_.head_dim);
    const size_t conv_elems = 16u * static_cast<size_t>(cfg_.gdn_c_qkv());
    const size_t s_elems = static_cast<size_t>(cfg_.gdn_num_v_heads) *
                           static_cast<size_t>(cfg_.gdn_head_dim) *
                           static_cast<size_t>(cfg_.gdn_head_dim);

    size_t n_fa = 0, n_gdn = 0;
    for (const auto& lw : layers_) {
        if (lw.is_full_attn) ++n_fa;
        else ++n_gdn;
    }
    // Pre-allocate destination vectors before async D2H so storage addresses remain stable
    snap.k_caches.resize(n_fa);
    snap.v_caches.resize(n_fa);
    snap.conv_rings.resize(n_gdn);
    snap.s_states.resize(n_gdn);

    size_t fa_idx = 0, gdn_idx = 0;
    L0Runtime::DmaUnwindGuard guard(l0_);
    for (const auto& lw : layers_) {
        if (lw.is_full_attn) {
            snap.k_caches[fa_idx].resize(kv_elems);
            snap.v_caches[fa_idx].resize(kv_elems);
            if (kv_elems > 0) {
                l0_.d2h(snap.k_caches[fa_idx].data(), lw.k_cache, kv_elems * sizeof(uint16_t));
                l0_.d2h(snap.v_caches[fa_idx].data(), lw.v_cache, kv_elems * sizeof(uint16_t));
            }
            ++fa_idx;
        } else {
            snap.conv_rings[gdn_idx].resize(conv_elems);
            snap.s_states[gdn_idx].resize(s_elems);
            l0_.d2h(snap.conv_rings[gdn_idx].data(), lw.conv_ring, conv_elems * sizeof(uint16_t));
            l0_.d2h(snap.s_states[gdn_idx].data(), lw.s_state, s_elems * sizeof(float));
            ++gdn_idx;
        }
    }
    l0_.sync();
    return snap;
}

void MiniCPMO55Engine::restore_kv_snapshot(const MiniCPMO55KvSnapshot& snap) {
    if (snap.kv_cursor < 0 || snap.kv_cursor > max_seq_) {
        throw std::runtime_error("MiniCPMO55Engine::restore_kv_snapshot: invalid kv_cursor");
    }
    size_t fa_idx = 0, gdn_idx = 0;
    L0Runtime::DmaUnwindGuard guard(l0_);
    for (auto& lw : layers_) {
        if (lw.is_full_attn) {
            if (fa_idx >= snap.k_caches.size() || fa_idx >= snap.v_caches.size()) {
                throw std::runtime_error("MiniCPMO55Engine::restore_kv_snapshot: missing full-attn KV layer");
            }
            const auto& k = snap.k_caches[fa_idx];
            const auto& v = snap.v_caches[fa_idx];
            if (!k.empty()) {
                l0_.h2d(lw.k_cache, k.data(), k.size() * sizeof(uint16_t)); // h2d-batch-synced
                l0_.h2d(lw.v_cache, v.data(), v.size() * sizeof(uint16_t)); // h2d-batch-synced
            }
            ++fa_idx;
        } else {
            if (gdn_idx >= snap.conv_rings.size() || gdn_idx >= snap.s_states.size()) {
                throw std::runtime_error("MiniCPMO55Engine::restore_kv_snapshot: missing GDN layer");
            }
            const auto& cr = snap.conv_rings[gdn_idx];
            const auto& ss = snap.s_states[gdn_idx];
            l0_.h2d(lw.conv_ring, cr.data(), cr.size() * sizeof(uint16_t)); // h2d-batch-synced
            l0_.h2d(lw.s_state, ss.data(), ss.size() * sizeof(float)); // h2d-batch-synced
            ++gdn_idx;
        }
    }
    l0_.sync();
    canvas_.restore(CanvasStreamPositions::Snapshot{snap.kv_cursor, snap.canvas_cursor});
}

} // namespace xe2
