// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "inkling2_model.hpp"
#include "json_mini.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace xe2 {

namespace {
constexpr int QSIDE_N = 3072 + 384 + 3072 + 24; // 6552
constexpr int QSIDE_R_OFF = 3072;
constexpr int QSIDE_G_OFF = 3072 + 384;
constexpr int QSIDE_S_OFF = 3072 + 384 + 3072;

void check_tensor(const TensorView& tv, const std::string& name,
                  const std::string& dtype, const std::vector<int64_t>& shape) {
    if (tv.dtype != dtype) {
        throw std::runtime_error("Inkling2 dtype mismatch for " + name +
                                 ": got " + tv.dtype + " expected " + dtype);
    }
    if (tv.shape != shape) {
        throw std::runtime_error("Inkling2 shape mismatch for " + name);
    }
}

void check_e4m3_no_nan(const TensorView& tv, const std::string& name) {
    for (size_t i = 0; i < tv.nbytes; ++i) {
        if ((tv.data[i] & 0x7Fu) == 0x7Fu) {
            throw std::runtime_error("Fail-closed E4M3 NaN code in " + name + " at byte " + std::to_string(i));
        }
    }
}

void check_e8m0_no_ff(const TensorView& tv, const std::string& name) {
    for (size_t i = 0; i < tv.nbytes; ++i) {
        // mxfp8_scale computes (s + 8) << 23; s >= 0xF7 overflows exponent >= 0xFF (Inf/NaN/neg)
        if (tv.data[i] >= 0xF7u) {
            throw std::runtime_error("Fail-closed E8M0 overflow/NaN scale (" + std::to_string((unsigned)tv.data[i]) +
                                     ") in " + name + " at byte " + std::to_string(i));
        }
    }
}

void* upload_raw(L0Runtime& l0, const TensorView& tv) {
    void* p = l0.alloc_device(tv.nbytes);
    l0.h2d(p, tv.data, tv.nbytes);
    return p;
}

void* upload_scaled_f32(L0Runtime& l0, const TensorView& tv, float scale) {
    size_t n = tv.nbytes / sizeof(float);
    std::vector<float> tmp(n);
    std::memcpy(tmp.data(), tv.data, tv.nbytes);
    for (float& v : tmp) v *= scale;
    void* p = l0.alloc_device(tv.nbytes);
    l0.h2d(p, tmp.data(), tv.nbytes);
    l0.sync();
    return p;
}
} // namespace

Inkling2Engine::Inkling2Engine(L0Runtime& l0,
                               const std::string& kernel_dir,
                               const std::string& model_dir,
                               int max_seq)
    : l0_(l0), max_seq_(max_seq) {
    load_config(model_dir);
    load_kernels(kernel_dir);
    // Pre-upload fail-closed VRAM budget check (weights + KV + scratch)
    {
        size_t est_weights = (size_t)(17.65 * 1073741824.0);
        size_t est_kv = (40ULL * (size_t)ring_cap_ + 8ULL * (size_t)max_seq_) * 8ULL * 128ULL * 2ULL * 2ULL;
        size_t est_scratch = 384ULL << 20;
        l0_.check_vram_budget(est_weights + est_kv + est_scratch, "Inkling-2-Mini (weights + KV + scratch)");
    }
    SafetensorsStore st;
    st.open_dir(model_dir);
    std::printf("[inkling2] Opened safetensors (%zu tensors)\n", st.num_tensors());
    upload_weights(st);
    st.close_all();
    alloc_state_and_scratch();
    reset_state();
    std::printf("[inkling2] Ready: %d layers (%zu visits), max_seq=%d, VRAM=%.2f GiB\n",
                cfg_.num_layers, visits_.size(), max_seq_,
                (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void Inkling2Engine::load_config(const std::string& model_dir) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);
    if (root.has("eos_token_id") && root.at("eos_token_id").type == JsonVal::Number) {
        cfg_.eos_token_id = (int)root.at("eos_token_id").as_int();
    }
    const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;
    cfg_.hidden_size = (int)tc.at("hidden_size").as_int();
    cfg_.num_layers = (int)tc.at("num_hidden_layers").as_int();
    cfg_.vocab_size = (int)tc.at("vocab_size").as_int();
    cfg_.unpadded_vocab_size = tc.has("unpadded_vocab_size")
                                   ? (int)tc.at("unpadded_vocab_size").as_int()
                                   : cfg_.vocab_size;
    cfg_.num_heads = (int)tc.at("num_attention_heads").as_int();
    cfg_.num_kv_heads = (int)tc.at("num_key_value_heads").as_int();
    cfg_.head_dim = (int)tc.at("head_dim").as_int();
    cfg_.d_rel = (int)tc.at("d_rel").as_int();
    cfg_.rel_extent = (int)tc.at("rel_extent").as_int();
    cfg_.sliding_window = (int)tc.at("sliding_window_size").as_int();
    cfg_.sconv_kernel = (int)tc.at("sconv_kernel_size").as_int();
    cfg_.n_layers_per_block = (int)tc.at("n_layers_per_attn_res_block").as_int();
    cfg_.attn_res_normalize_values = tc.at("attn_res_normalize_values").as_bool();
    cfg_.n_experts = (int)tc.at("n_routed_experts").as_int();
    cfg_.top_k = (int)tc.at("num_experts_per_tok").as_int();
    cfg_.intermediate_size = (int)tc.at("intermediate_size").as_int();
    cfg_.mlp_gate_softcap = (float)tc.at("mlp_gate_softcap").as_double();
    cfg_.mlp_up_softcap = (float)tc.at("mlp_up_softcap").as_double();
    cfg_.route_scale = (float)tc.at("route_scale").as_double();
    cfg_.final_logit_softcapping = (float)tc.at("final_logit_softcapping").as_double();
    cfg_.rms_norm_eps = (float)tc.at("rms_norm_eps").as_double();

    cfg_.is_local.assign(cfg_.num_layers, false);
    for (const auto& v : tc.at("local_layer_ids").arr) {
        int id = (int)v.as_int();
        if (id < 0 || id >= cfg_.num_layers || cfg_.is_local[id]) {
            throw std::runtime_error("Fail-closed invalid/duplicate local_layer_id " + std::to_string(id));
        }
        cfg_.is_local[id] = true;
    }
    const JsonVal& lc = tc.at("loop_config");
    cfg_.core_start = (int)lc.at("core_start").as_int();
    cfg_.core_end = (int)lc.at("core_end").as_int();
    cfg_.num_passes = (int)lc.at("num_passes").as_int();
    cfg_.gate_rank = (int)lc.at("gate_rank").as_int();

    // Fail-closed geometry check matching compiled Xe2 kernels (ADR-005 / DNR-014)
    if (cfg_.hidden_size != 2304 || cfg_.num_layers != 24 || cfg_.num_heads != 24 ||
        cfg_.num_kv_heads != 8 || cfg_.head_dim != 128 || cfg_.d_rel != 16 ||
        cfg_.rel_extent != 1024 || cfg_.sliding_window != 1024 || cfg_.sconv_kernel != 4 ||
        cfg_.n_layers_per_block != 6 || !cfg_.attn_res_normalize_values ||
        cfg_.n_experts != 128 || cfg_.top_k != 8 || cfg_.intermediate_size != 1152 ||
        cfg_.core_start != 6 || cfg_.core_end != 18 || cfg_.num_passes != 3 ||
        cfg_.gate_rank != 64) {
        throw std::runtime_error("Fail-closed Inkling2Config geometry mismatch with compiled Xe2 kernels");
    }
    for (int l = 0; l < 24; ++l) {
        bool expected_local = ((l + 1) % 6 != 0); // layers 5, 11, 17, 23 are global
        if (cfg_.is_local[l] != expected_local) {
            throw std::runtime_error("Fail-closed Inkling2Config local_layer_ids mismatch at layer " + std::to_string(l));
        }
    }
}

void Inkling2Engine::load_kernels(const std::string& kernel_dir) {
    mod_ = l0_.load_module(kernel_dir, "inkling2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    k_embed_norm_     = l0_.get_kernel(mod_, "ink2_embed_norm");
    k_rms_norm_       = l0_.get_kernel(mod_, "ink2_rms_norm");
    k_attn_res_       = l0_.get_kernel(mod_, "ink2_attn_res");
    k_pair_rms_norm_  = l0_.get_kernel(mod_, "ink2_pair_rms_norm");
    k_blend_rms_norm_ = l0_.get_kernel(mod_, "ink2_blend_rms_norm");
    k_bf16_gemv_f32_  = l0_.get_kernel(mod_, "ink2_bf16_gemv_f32");
    k_ctrl_down_bf16_ = l0_.get_kernel(mod_, "ink2_ctrl_down_bf16");
    k_ctrl_up_f32_    = l0_.get_kernel(mod_, "ink2_ctrl_up_f32");
    k_nvfp4_w2_expert_ = l0_.get_kernel(mod_, "ink2_nvfp4_moe_w2_expert");
    k_moe_reduce_sconv_ = l0_.get_kernel(mod_, "ink2_moe_reduce_sconv");
    k_prologue_all_     = l0_.get_kernel(mod_, "ink2_attn_prologue_all");
    k_attn_local_1pass_ = l0_.get_kernel(mod_, "ink2_rel_attn_local_1pass");
    k_sconv_attn_res_m1_= l0_.get_kernel(mod_, "ink2_sconv_attn_res_m1");
    k_moe_red_sconv_ar_m1_ = l0_.get_kernel(mod_, "ink2_moe_reduce_sconv_attnres_m1");
    k_msg_pair_rms_     = l0_.get_kernel(mod_, "ink2_msg_pair_rms");
    k_moe_group_routes_ = l0_.get_kernel(mod_, "ink2_moe_group_routes");
    k_nvfp4_w13_grp_    = l0_.get_kernel(mod_, "ink2_nvfp4_moe_w13_grouped");
    k_nvfp4_w2_grp_     = l0_.get_kernel(mod_, "ink2_nvfp4_moe_w2_grouped");
    k_mxfp8_w13_grp_    = l0_.get_kernel(mod_, "ink2_mxfp8_moe_w13_grouped");
    k_mxfp8_w2_grp_     = l0_.get_kernel(mod_, "ink2_mxfp8_moe_w2_grouped");
    k_bf16_xmx_bf16_    = l0_.get_kernel(mod_, "ink2_bf16_xmx_bf16");
    k_bf16_xmx_bf16_32_ = l0_.get_kernel(mod_, "ink2_bf16_xmx_bf16_32");
    k_bf16_xmx_f32_     = l0_.get_kernel(mod_, "ink2_bf16_xmx_f32");
    k_qkv_xmx_fused_    = l0_.get_kernel(mod_, "ink2_qkv_xmx_fused");
    k_copy_tap_         = l0_.get_kernel(mod_, "ink2_copy_tap");
    k_router_topk_    = l0_.get_kernel(mod_, "ink2_router_topk");
    k_nvfp4_w13_      = l0_.get_kernel(mod_, "ink2_nvfp4_moe_w13_swiglu");
    k_mxfp8_w13_      = l0_.get_kernel(mod_, "ink2_mxfp8_moe_w13_swiglu");
    k_mxfp8_w2_       = l0_.get_kernel(mod_, "ink2_mxfp8_moe_w2_combine");
    k_sconv_static_   = l0_.get_kernel(mod_, "ink2_sconv_static");
    k_attn_splitkv_   = l0_.get_kernel(mod_, "ink2_rel_attn_splitkv");
    k_attn_combine_   = l0_.get_kernel(mod_, "ink2_rel_attn_combine_gate_sink");
    k_argmax_         = l0_.get_kernel(mod_, "ink2_argmax");

    const char* dec128_env = std::getenv("XE_INK2_DEC128");
    const bool dec128_off = dec128_env != nullptr && dec128_env[0] != '\0' && std::strcmp(dec128_env, "0") == 0;
    if (!dec128_off) {
        const std::string stem = "inkling2_ops_decode128";
        const std::string aot = kernel_dir + "/" + stem + "_" + l0_.arch_tag_ + ".bin";
        const std::string spv = kernel_dir + "/" + stem + ".spv";
        const bool have_aot = !l0_.force_spirv_ && !l0_.arch_tag_.empty() && std::ifstream(aot, std::ios::binary).good();
        const bool have_spv = std::ifstream(spv, std::ios::binary).good();
        if (have_aot || have_spv) {
            mod_dec128_ = l0_.load_module(kernel_dir, "inkling2_ops_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
            k_embed_norm_128_     = l0_.get_kernel(mod_dec128_, "ink2_embed_norm");
            k_rms_norm_128_       = l0_.get_kernel(mod_dec128_, "ink2_rms_norm");
            k_attn_res_128_       = l0_.get_kernel(mod_dec128_, "ink2_attn_res");
            k_pair_rms_norm_128_  = l0_.get_kernel(mod_dec128_, "ink2_pair_rms_norm");
            k_blend_rms_norm_128_ = l0_.get_kernel(mod_dec128_, "ink2_blend_rms_norm");
            k_bf16_gemv_f32_128_ = l0_.get_kernel(mod_dec128_, "ink2_bf16_gemv_f32");
            k_ctrl_down_bf16_128_ = l0_.get_kernel(mod_dec128_, "ink2_ctrl_down_bf16");
            k_ctrl_up_f32_128_    = l0_.get_kernel(mod_dec128_, "ink2_ctrl_up_f32");
            k_nvfp4_w2_expert_128_ = l0_.get_kernel(mod_dec128_, "ink2_nvfp4_moe_w2_expert");
            k_moe_reduce_sconv_128_ = l0_.get_kernel(mod_dec128_, "ink2_moe_reduce_sconv");
            k_prologue_all_128_     = l0_.get_kernel(mod_dec128_, "ink2_attn_prologue_all");
            k_attn_local_1pass_128_ = l0_.get_kernel(mod_dec128_, "ink2_rel_attn_local_1pass");
            k_sconv_attn_res_m1_128_ = l0_.get_kernel(mod_dec128_, "ink2_sconv_attn_res_m1");
            k_moe_red_sconv_ar_m1_128_ = l0_.get_kernel(mod_dec128_, "ink2_moe_reduce_sconv_attnres_m1");
            k_msg_pair_rms_128_     = l0_.get_kernel(mod_dec128_, "ink2_msg_pair_rms");
            k_router_topk_128_      = l0_.get_kernel(mod_dec128_, "ink2_router_topk");
            k_nvfp4_w13_128_        = l0_.get_kernel(mod_dec128_, "ink2_nvfp4_moe_w13_swiglu");
            k_mxfp8_w13_128_        = l0_.get_kernel(mod_dec128_, "ink2_mxfp8_moe_w13_swiglu");
            k_mxfp8_w2_128_         = l0_.get_kernel(mod_dec128_, "ink2_mxfp8_moe_w2_combine");
            k_sconv_static_128_     = l0_.get_kernel(mod_dec128_, "ink2_sconv_static");
            k_attn_splitkv_128_     = l0_.get_kernel(mod_dec128_, "ink2_rel_attn_splitkv");
            k_attn_combine_128_     = l0_.get_kernel(mod_dec128_, "ink2_rel_attn_combine_gate_sink");
            k_argmax_128_           = l0_.get_kernel(mod_dec128_, "ink2_argmax");
            use_dec128_ = true;
        } else {
            std::fprintf(stderr, "[inkling2] inkling2_ops_decode128 not found; using 256-GRF decode kernels\n");
        }
    }
}

void Inkling2Engine::upload_weights(const SafetensorsStore& st) {
    const int D = cfg_.hidden_size;
    const float q_scale = 1.0f / std::sqrt((float)D);

    auto& emb = st.get("model.llm.embed.weight");
    check_tensor(emb, "model.llm.embed.weight", "BF16", {cfg_.vocab_size, D});
    w_embed_ = upload_raw(l0_, emb);

    auto& en = st.get("model.llm.embed_norm.weight");
    check_tensor(en, "model.llm.embed_norm.weight", "BF16", {D});
    w_embed_norm_ = upload_raw(l0_, en);

    auto& fn = st.get("model.llm.norm.weight");
    check_tensor(fn, "model.llm.norm.weight", "BF16", {D});
    w_final_norm_ = upload_raw(l0_, fn);

    auto& un = st.get("model.llm.unembed.weight");
    check_tensor(un, "model.llm.unembed.weight", "BF16", {cfg_.vocab_size, D});
    w_unembed_ = upload_raw(l0_, un);

    // AttnRes pseudo-queries (pre-scaled by D^-0.5)
    attn_queries_.resize(cfg_.num_layers - 1);
    for (int i = 1; i < cfg_.num_layers; ++i) {
        std::string name = "model.llm.attn_res.attn_queries." + std::to_string(i - 1);
        auto& t = st.get(name);
        if (cfg_.is_local[i]) check_tensor(t, name, "F32", {D});
        else                  check_tensor(t, name, "F32", {3, D});
        attn_queries_[i - 1] = upload_scaled_f32(l0_, t, q_scale);
    }
    mlp_queries_.resize(cfg_.num_layers);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        std::string name = "model.llm.attn_res.mlp_queries." + std::to_string(i);
        auto& t = st.get(name);
        check_tensor(t, name, "F32", {D});
        mlp_queries_[i] = upload_scaled_f32(l0_, t, q_scale);
    }
    {
        auto& t = st.get("model.llm.attn_res.output_query");
        check_tensor(t, "model.llm.attn_res.output_query", "F32", {D});
        output_query_ = upload_scaled_f32(l0_, t, q_scale);
    }

    // Cross-pass message queries: per core layer -> [4, D] = (attn, k, v, mlp) * D^-0.5
    int n_core = cfg_.core_end - cfg_.core_start;
    auto& mq_raw = st.get("model.llm.middle_cycle_cross_pass_queries");
    auto& mkv_raw = st.get("model.llm.middle_cycle_cross_pass_kv_queries");
    check_tensor(mq_raw, "middle_cycle_cross_pass_queries", "F32", {2 * n_core, D});
    check_tensor(mkv_raw, "middle_cycle_cross_pass_kv_queries", "F32", {2 * n_core, D});
    const float* mq_p = reinterpret_cast<const float*>(mq_raw.data);
    const float* mkv_p = reinterpret_cast<const float*>(mkv_raw.data);
    message_queries_.resize(n_core);
    for (int c = 0; c < n_core; ++c) {
        std::vector<float> buf(4 * D);
        for (int d = 0; d < D; ++d) {
            buf[0 * D + d] = mq_p[(2 * c + 0) * D + d] * q_scale;  // attn
            buf[1 * D + d] = mkv_p[(2 * c + 0) * D + d] * q_scale; // k
            buf[2 * D + d] = mkv_p[(2 * c + 1) * D + d] * q_scale; // v
            buf[3 * D + d] = mq_p[(2 * c + 1) * D + d] * q_scale;  // mlp
        }
        message_queries_[c] = l0_.alloc_device(buf.size() * sizeof(float));
        l0_.h2d(message_queries_[c], buf.data(), buf.size() * sizeof(float));
        l0_.sync();
    }

    // Per-layer weights
    layers_.resize(cfg_.num_layers);
    int n_nvfp4 = 0, n_mxfp8 = 0;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        lw.is_local = cfg_.is_local[l];
        lw.is_core = (l >= cfg_.core_start && l < cfg_.core_end);
        std::string p = "model.llm.layers." + std::to_string(l) + ".";

        // Input norms
        if (lw.is_local) {
            auto& t = st.get(p + "attn_norm.weight");
            check_tensor(t, p + "attn_norm.weight", "BF16", {D});
            lw.attn_norm_w = upload_raw(l0_, t);
        } else {
            auto& tq = st.get(p + "q_input_norm.weight");
            auto& tk = st.get(p + "k_input_norm.weight");
            auto& tv = st.get(p + "v_input_norm.weight");
            check_tensor(tq, p + "q_input_norm.weight", "BF16", {D});
            check_tensor(tk, p + "k_input_norm.weight", "BF16", {D});
            check_tensor(tv, p + "v_input_norm.weight", "BF16", {D});
            lw.attn_norm_w = l0_.alloc_device((size_t)3 * D * 2);
            uint8_t* dst = static_cast<uint8_t*>(lw.attn_norm_w);
            l0_.h2d(dst + 0 * D * 2, tq.data, D * 2);
            l0_.h2d(dst + 1 * D * 2, tk.data, D * 2);
            l0_.h2d(dst + 2 * D * 2, tv.data, D * 2);
        }
        {
            auto& t = st.get(p + "mlp_norm.weight");
            check_tensor(t, p + "mlp_norm.weight", "BF16", {D});
            lw.mlp_norm_w = upload_raw(l0_, t);
        }

        // Fused Attention Input Projections: [wq(3072), wr(384), gate(3072), sink(24), wk(1024), wv(1024), (opt)dk(32), (opt)dv(32)]
        {
            auto& wq = st.get(p + "attn.wq_du.weight");
            auto& wr = st.get(p + "attn.wr_du.weight");
            auto& wg = st.get(p + "attn.gate_attn.weight");
            auto& ws = st.get(p + "attn.attn_sink_proj.weight");
            auto& wk = st.get(p + "attn.wk_dv.weight");
            auto& wv = st.get(p + "attn.wv_dv.weight");
            auto& wo = st.get(p + "attn.wo_ud.weight");
            check_tensor(wq, p + "attn.wq_du.weight", "BF16", {3072, D});
            check_tensor(wr, p + "attn.wr_du.weight", "BF16", {384, D});
            check_tensor(wg, p + "attn.gate_attn.weight", "BF16", {3072, D});
            check_tensor(ws, p + "attn.attn_sink_proj.weight", "BF16", {24, D});
            check_tensor(wk, p + "attn.wk_dv.weight", "BF16", {1024, D});
            check_tensor(wv, p + "attn.wv_dv.weight", "BF16", {1024, D});
            check_tensor(wo, p + "attn.wo_ud.weight", "BF16", {D, 3072});
            lw.n_all_qkv = lw.is_local ? 8608 : 8672;
            lw.w_all_qkv = l0_.alloc_device((size_t)lw.n_all_qkv * D * 2);
            l0_.memset_zero(lw.w_all_qkv, (size_t)lw.n_all_qkv * D * 2);
            uint8_t* dst = static_cast<uint8_t*>(lw.w_all_qkv);
            l0_.h2d(dst + (size_t)0           * D * 2, wq.data, wq.nbytes);
            l0_.h2d(dst + (size_t)QSIDE_R_OFF * D * 2, wr.data, wr.nbytes);
            l0_.h2d(dst + (size_t)QSIDE_G_OFF * D * 2, wg.data, wg.nbytes);
            l0_.h2d(dst + (size_t)QSIDE_S_OFF * D * 2, ws.data, ws.nbytes);
            l0_.h2d(dst + (size_t)6560        * D * 2, wk.data, wk.nbytes);
            l0_.h2d(dst + (size_t)7584        * D * 2, wv.data, wv.nbytes);
            lw.wo_ud = upload_raw(l0_, wo);
            if (!lw.is_local) {
                auto& ksw = st.get(p + "attn.k_sconv.static_w");
                auto& vsw = st.get(p + "attn.v_sconv.static_w");
                auto& kwp = st.get(p + "attn.k_sconv.weight_proj");
                auto& vwp = st.get(p + "attn.v_sconv.weight_proj");
                check_tensor(ksw, p + "attn.k_sconv.static_w", "BF16", {4, 1024});
                check_tensor(vsw, p + "attn.v_sconv.static_w", "BF16", {4, 1024});
                check_tensor(kwp, p + "attn.k_sconv.weight_proj", "BF16", {32, D});
                check_tensor(vwp, p + "attn.v_sconv.weight_proj", "BF16", {32, D});
                lw.k_sconv_w = upload_raw(l0_, ksw);
                lw.v_sconv_w = upload_raw(l0_, vsw);
                l0_.h2d(dst + (size_t)8608 * D * 2, kwp.data, kwp.nbytes);
                l0_.h2d(dst + (size_t)8640 * D * 2, vwp.data, vwp.nbytes);
            } else {
                auto& kw = st.get(p + "attn.k_sconv.weight");
                auto& vw = st.get(p + "attn.v_sconv.weight");
                check_tensor(kw, p + "attn.k_sconv.weight", "BF16", {1024, 1, 4});
                check_tensor(vw, p + "attn.v_sconv.weight", "BF16", {1024, 1, 4});
                lw.k_sconv_w = upload_raw(l0_, kw);
                lw.v_sconv_w = upload_raw(l0_, vw);
            }
        }
        {
            auto& qs = st.get(p + "attn.q_l2_clip.scale");
            auto& rs = st.get(p + "attn.rel_l2_clip.scale");
            auto& rp = st.get(p + "attn.rel_logits_proj.proj");
            check_tensor(qs, p + "attn.q_l2_clip.scale", "BF16", {24, 128});
            check_tensor(rs, p + "attn.rel_l2_clip.scale", "BF16", {24, 16});
            check_tensor(rp, p + "attn.rel_logits_proj.proj", "BF16", {16, 1024});
            lw.q_scale = upload_raw(l0_, qs);
            lw.r_scale = upload_raw(l0_, rs);
            lw.rel_proj = upload_raw(l0_, rp);
        }
        {
            auto& asw = st.get(p + "attn_sconv.weight");
            auto& msw = st.get(p + "mlp_sconv.weight");
            check_tensor(asw, p + "attn_sconv.weight", "BF16", {D, 1, 4});
            check_tensor(msw, p + "mlp_sconv.weight", "BF16", {D, 1, 4});
            lw.attn_sconv_w = upload_raw(l0_, asw);
            lw.mlp_sconv_w = upload_raw(l0_, msw);
        }

        // Router & MoE Experts (fail-closed dtype detection per DNR-014)
        {
            auto& gw = st.get(p + "mlp.gate.weight");
            auto& gb = st.get(p + "mlp.gate.bias");
            check_tensor(gw, p + "mlp.gate.weight", "BF16", {128, D});
            check_tensor(gb, p + "mlp.gate.bias", "F32", {128});
            lw.gate_w = upload_raw(l0_, gw);
            lw.gate_bias = upload_raw(l0_, gb);
        }
        {
            auto& w13 = st.get(p + "mlp.experts.w13_weight");
            auto& s13 = st.get(p + "mlp.experts.w13_weight_scale");
            auto& w2  = st.get(p + "mlp.experts.w2_weight");
            auto& s2  = st.get(p + "mlp.experts.w2_weight_scale");
            if (w13.dtype == "U8") {
                lw.is_mxfp8 = false;
                ++n_nvfp4;
                check_tensor(w13, p + "w13_weight", "U8", {128, 2304, 1152});
                check_tensor(s13, p + "w13_weight_scale", "F8_E4M3", {128, 2304, 144});
                check_tensor(w2,  p + "w2_weight", "U8", {128, 2304, 576});
                check_tensor(s2,  p + "w2_weight_scale", "F8_E4M3", {128, 2304, 72});
                auto& a13 = st.get(p + "mlp.experts.w13_weight_amax");
                auto& d13 = st.get(p + "mlp.experts.w13_weight_outer_scale_denominator");
                auto& a2  = st.get(p + "mlp.experts.w2_weight_amax");
                auto& d2  = st.get(p + "mlp.experts.w2_weight_outer_scale_denominator");
                check_tensor(a13, p + "w13_amax", "F32", {128});
                check_tensor(d13, p + "w13_denom", "F32", {1});
                check_tensor(a2,  p + "w2_amax", "F32", {128});
                check_tensor(d2,  p + "w2_denom", "F32", {1});
                lw.w13_w = upload_raw(l0_, w13);
                check_e4m3_no_nan(s13, p + "w13_weight_scale");
                check_e4m3_no_nan(s2, p + "w2_weight_scale");
                lw.w13_s = upload_raw(l0_, s13);
                auto make_outer = [&](const TensorView& am, const TensorView& dn) -> void* {
                    float denom_v = 0.0f;
                    std::memcpy(&denom_v, dn.data, sizeof(float));
                    if (denom_v == 0.0f) throw std::runtime_error("Zero NVFP4 outer_scale_denominator");
                    std::vector<float> out(128);
                    const float* ap = reinterpret_cast<const float*>(am.data);
                    for (int e = 0; e < 128; ++e) out[e] = (float)(((double)ap[e] / (double)denom_v) * 4194304.0);
                    void* dev = l0_.alloc_device(128 * sizeof(float));
                    l0_.h2d(dev, out.data(), 128 * sizeof(float));
                    l0_.sync();
                    return dev;
                };
                lw.w13_outer = make_outer(a13, d13);
                lw.w2_w = upload_raw(l0_, w2);
                lw.w2_s = upload_raw(l0_, s2);
                lw.w2_outer = make_outer(a2, d2);
            } else if (w13.dtype == "F8_E4M3") {
                lw.is_mxfp8 = true;
                ++n_mxfp8;
                check_tensor(w13, p + "w13_weight", "F8_E4M3", {128, 2304, 2304});
                check_tensor(s13, p + "w13_weight_scale", "U8", {128, 2304, 72});
                check_tensor(w2,  p + "w2_weight", "F8_E4M3", {128, 2304, 1152});
                check_tensor(s2,  p + "w2_weight_scale", "U8", {128, 2304, 36});
                lw.w13_w = upload_raw(l0_, w13);
                check_e4m3_no_nan(w13, p + "w13_weight");
                check_e4m3_no_nan(w2, p + "w2_weight");
                check_e8m0_no_ff(s13, p + "w13_weight_scale");
                check_e8m0_no_ff(s2, p + "w2_weight_scale");
                lw.w13_s = upload_raw(l0_, s13);
                lw.w2_w = upload_raw(l0_, w2);
                lw.w2_s = upload_raw(l0_, s2);
            } else {
                throw std::runtime_error("Unknown MoE expert dtype at layer " + std::to_string(l) +
                                         ": " + w13.dtype + " (DNR-014 fail-closed)");
            }
        }

        // Core layer loop controllers
        if (lw.is_core) {
            const char* streams[4] = {"attn", "k", "v", "mlp"};
            size_t down_bytes = (size_t)cfg_.gate_rank * (2 * D) * 2;
            size_t half_gf_bytes = (size_t)D * cfg_.gate_rank * 2;
            lw.ctrl_down = l0_.alloc_device(4 * down_bytes);
            lw.ctrl_gf   = l0_.alloc_device(4 * 2 * half_gf_bytes);
            uint8_t* dd = static_cast<uint8_t*>(lw.ctrl_down);
            uint8_t* dg = static_cast<uint8_t*>(lw.ctrl_gf);
            for (int s = 0; s < 4; ++s) {
                std::string cp = p + "controllers." + streams[s] + ".";
                auto& dw = st.get(cp + "down_weight");
                auto& gw = st.get(cp + "gain_weight");
                auto& fw = st.get(cp + "forget_weight");
                check_tensor(dw, cp + "down_weight", "BF16", {cfg_.gate_rank, 2 * D});
                check_tensor(gw, cp + "gain_weight", "BF16", {D, cfg_.gate_rank});
                check_tensor(fw, cp + "forget_weight", "BF16", {D, cfg_.gate_rank});
                l0_.h2d(dd + s * down_bytes, dw.data, dw.nbytes);
                l0_.h2d(dg + s * (2 * half_gf_bytes), gw.data, gw.nbytes);
                l0_.h2d(dg + s * (2 * half_gf_bytes) + half_gf_bytes, fw.data, fw.nbytes);
            }
        }
    }
    l0_.sync();
    std::printf("[inkling2] Uploaded weights: %d NVFP4 layers, %d MXFP8 layers (%.2f GiB)\n",
                n_nvfp4, n_mxfp8,
                (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void Inkling2Engine::alloc_state_and_scratch() {
    const int D = cfg_.hidden_size;
    // Build 48-visit schedule: prelude [0..5] + core [6..17] x 3 + coda [18..23]
    visits_.clear();
    for (int i = 0; i < cfg_.core_start; ++i) visits_.push_back({i, 0, cfg_.is_local[i]});
    for (int p = 0; p < cfg_.num_passes; ++p) {
        for (int i = cfg_.core_start; i < cfg_.core_end; ++i) {
            visits_.push_back({i, p, cfg_.is_local[i]});
        }
    }
    for (int i = cfg_.core_end; i < cfg_.num_layers; ++i) visits_.push_back({i, 0, cfg_.is_local[i]});

    {
        size_t exact_kv = 0;
        for (const auto& v : visits_) {
            size_t cap = (size_t)(v.is_local ? ring_cap_ : max_seq_);
            exact_kv += 2ULL * cap * 8ULL * 128ULL * 2ULL;
            exact_kv += 2ULL * 16ULL * 1024ULL * 2ULL + 2ULL * 16ULL * (size_t)D * 2ULL;
        }
        l0_.check_vram_budget(exact_kv + (384ULL << 20), "Inkling-2-Mini (KV + scratch)");
    }
    for (auto& v : visits_) {
        v.kv_cap = v.is_local ? ring_cap_ : max_seq_;
        size_t kv_bytes = (size_t)v.kv_cap * 8 * 128 * 2;
        v.k_cache = l0_.alloc_device(kv_bytes);
        v.v_cache = l0_.alloc_device(kv_bytes);
        v.k_ring    = l0_.alloc_device((size_t)16 * 1024 * 2);
        v.v_ring    = l0_.alloc_device((size_t)16 * 1024 * 2);
        v.attn_ring = l0_.alloc_device((size_t)16 * D * 2);
        v.mlp_ring  = l0_.alloc_device((size_t)16 * D * 2);
    }

    tok_ids_dev_ = l0_.alloc_device((size_t)max_m_ * sizeof(int));
    pos_dev_     = l0_.alloc_device(sizeof(int));
    out_tok_dev_ = l0_.alloc_device((size_t)max_m_ * sizeof(int));
    dummy_dev_   = l0_.alloc_device(64);

    stack_buf_       = l0_.alloc_device((size_t)5 * max_m_ * D * 2);
    prelude_partial_ = l0_.alloc_device((size_t)max_m_ * D * 2);
    bank_buf_        = l0_.alloc_device((size_t)2 * max_m_ * D * 2);
    prelude_dests_   = l0_.alloc_device((size_t)1 * max_m_ * D * 4);
    inputs_bf16_     = l0_.alloc_device((size_t)3 * max_m_ * D * 2);
    inputs_fp32_     = l0_.alloc_device((size_t)3 * max_m_ * D * 4);
    messages_fp32_   = l0_.alloc_device((size_t)4 * max_m_ * D * 4);
    pair_bf16_       = l0_.alloc_device((size_t)3 * max_m_ * (2 * D) * 2);
    ctrl_hid_        = l0_.alloc_device((size_t)3 * max_m_ * 64 * 2);
    ctrl_gf_out_     = l0_.alloc_device((size_t)3 * max_m_ * (2 * D) * 4);

    qside_buf_        = l0_.alloc_device((size_t)max_m_ * QSIDE_N * 2);
    k_buf_            = l0_.alloc_device((size_t)max_m_ * 1024 * 2);
    v_buf_            = l0_.alloc_device((size_t)max_m_ * 1024 * 2);
    dk_buf_           = l0_.alloc_device((size_t)max_m_ * 32 * 2);
    dv_buf_           = l0_.alloc_device((size_t)max_m_ * 32 * 2);
    q_clip_buf_       = l0_.alloc_device((size_t)max_m_ * 3072 * 2);
    rel_bias_buf_     = l0_.alloc_device((size_t)max_m_ * 24 * 1024 * 2);
    o_part_buf_       = l0_.alloc_device((size_t)max_m_ * 32 * 24 * 128 * 4);
    lse_part_buf_     = l0_.alloc_device((size_t)max_m_ * 32 * 24 * 4);
    attn_gated_buf_   = l0_.alloc_device((size_t)max_m_ * 3072 * 2);
    attn_partial_buf_ = l0_.alloc_device((size_t)max_m_ * D * 2);
    attn_out_buf_     = l0_.alloc_device((size_t)max_m_ * D * 2);

    mlp_in_bf16_   = l0_.alloc_device((size_t)max_m_ * D * 2);
    mlp_in_fp32_   = l0_.alloc_device((size_t)max_m_ * D * 4);
    router_logits_ = l0_.alloc_device((size_t)max_m_ * 128 * 4);
    router_ids_    = l0_.alloc_device((size_t)max_m_ * 8 * sizeof(int));
    router_w_      = l0_.alloc_device((size_t)max_m_ * 8 * 4);
    moe_unique_exp_    = l0_.alloc_device(128 * sizeof(int));
    moe_exp_start_     = l0_.alloc_device(128 * sizeof(int));
    moe_exp_len_       = l0_.alloc_device(128 * sizeof(int));
    moe_sorted_routes_ = l0_.alloc_device(128 * sizeof(int));
    moe_num_unique_    = l0_.alloc_device(sizeof(int));
    moe_act_       = l0_.alloc_device((size_t)max_m_ * 8 * 1152 * 2);
    moe_w2_part_   = l0_.alloc_device((size_t)max_m_ * 8 * D * 2);
    moe_out_       = l0_.alloc_device((size_t)max_m_ * D * 2);
    logits_buf_      = l0_.alloc_device((size_t)16 * cfg_.unpadded_vocab_size * 4);
    target_taps_buf_ = l0_.alloc_device((size_t)max_m_ * 4 * D * 2);
}

void Inkling2Engine::reset_state() {
    const int D = cfg_.hidden_size;
    for (auto& v : visits_) {
        l0_.memset_zero(v.k_ring, (size_t)16 * 1024 * 2);
        l0_.memset_zero(v.v_ring, (size_t)16 * 1024 * 2);
        l0_.memset_zero(v.attn_ring, (size_t)16 * D * 2);
        l0_.memset_zero(v.mlp_ring, (size_t)16 * D * 2);
    }
    l0_.sync();
}

void Inkling2Engine::encode_forward(int M, bool compute_all_logits, bool capture_taps) {
    const int D = cfg_.hidden_size;
    const float eps = cfg_.rms_norm_eps;
    const int64_t stack_stride_elems = (int64_t)M * D;
    const size_t slot_bytes = (size_t)M * D * 2;
    const uint32_t m_tiles = (uint32_t)((M + 7) / 8);
    const uint32_t m_xmx   = (uint32_t)((M + 15) / 16);
    const auto kd = [&](ze_kernel_handle_t k256, ze_kernel_handle_t k128) -> ze_kernel_handle_t {
        return (M == 1 && use_dec128_ && k128 != nullptr) ? k128 : k256;
    };

    auto stack_ptr = [&](int b) -> void* {
        return static_cast<uint8_t*>(stack_buf_) + (size_t)b * slot_bytes;
    };
    auto fp32_slice = [&](void* base, int s) -> void* {
        return static_cast<uint8_t*>(base) + (size_t)s * M * D * 4;
    };

    // 1. Embed + embed_norm -> stack[0]
    l0_.launch(kd(k_embed_norm_, k_embed_norm_128_), (uint32_t)M, 1, 1, 256, 1, 1,
               tok_ids_dev_, w_embed_, w_embed_norm_, stack_ptr(0), D, eps);

    int num_blocks = 0;
    int prelude_blocks = 0;
    bool has_prelude_dests = false;
    bool inputs_is_fp32 = false;
    bool inputs_valid = false;
    void* cur_inputs_ptr = nullptr;

    for (size_t vi = 0; vi < visits_.size(); ++vi) {
        const auto& v = visits_[vi];
        const int i = v.layer_id;
        const int pass_idx = v.pass_idx;
        const bool looped = (pass_idx > 0);
        const auto& lw = layers_[i];

        if (i == cfg_.core_start && !looped) {
            prelude_blocks = num_blocks;
            l0_.d2d(prelude_partial_, stack_ptr(num_blocks), slot_bytes);
        } else if (i == cfg_.core_start && looped) {
            l0_.d2d(bank_buf_, stack_ptr(prelude_blocks + 1), 2 * slot_bytes);
            num_blocks = prelude_blocks;
            l0_.d2d(stack_ptr(num_blocks), prelude_partial_, slot_bytes);
            if (!has_prelude_dests) {
                l0_.launch(kd(k_attn_res_, k_attn_res_128_), 1, (uint32_t)M, 1, 256, 1, 1,
                           stack_buf_, prelude_partial_, dummy_dev_,
                           attn_queries_[i - 1], dummy_dev_,
                           dummy_dev_, prelude_dests_,
                           stack_stride_elems, M, D,
                           num_blocks, 0, 1, 0, eps);
                has_prelude_dests = true;
            }
            cur_inputs_ptr = prelude_dests_;
            inputs_is_fp32 = true;
            inputs_valid = true;
        }

        void* partial = stack_ptr(num_blocks);
        if (capture_taps) {
            if (vi == 5) {
                l0_.launch(k_copy_tap_, (uint32_t)M, 1, 1, 256, 1, 1, partial, target_taps_buf_, 0, D);
            } else if (vi == 23) {
                l0_.launch(k_copy_tap_, (uint32_t)M, 1, 1, 256, 1, 1, partial, target_taps_buf_, 1, D);
            } else if (vi == 41) {
                l0_.launch(k_copy_tap_, (uint32_t)M, 1, 1, 256, 1, 1, partial, target_taps_buf_, 2, D);
            }
        }

        // Prepare attention inputs in inputs_bf16_ (1 or 3 streams)
        int is_3in = (!lw.is_local || looped) ? 1 : 0;
        if (looped) {
            int64_t dest_stride_s = lw.is_local ? 0 : (int64_t)M * D;
            int64_t norm_stride_s = lw.is_local ? 0 : (int64_t)D;
            // FUSION #4: Messages AttnRes + Pair RMSNorm (streams 0..2) in 1 launch!
            l0_.launch(kd(k_msg_pair_rms_, k_msg_pair_rms_128_), 4, (uint32_t)M, 1, 256, 1, 1,
                       bank_buf_, message_queries_[i - cfg_.core_start],
                       cur_inputs_ptr, messages_fp32_, pair_bf16_,
                       dest_stride_s, M, D, eps);
            l0_.launch(kd(k_ctrl_down_bf16_, k_ctrl_down_bf16_128_), 64 / 4, m_tiles, 3, 64, 1, 1,
                       pair_bf16_, lw.ctrl_down, ctrl_hid_, M, 64, 2 * D);
            l0_.launch(kd(k_ctrl_up_f32_, k_ctrl_up_f32_128_), (2 * D) / 4, m_tiles, 3, 64, 1, 1,
                       ctrl_hid_, lw.ctrl_gf, ctrl_gf_out_, M, 2 * D, 64);
            l0_.launch(kd(k_blend_rms_norm_, k_blend_rms_norm_128_), 3, (uint32_t)M, 1, 256, 1, 1,
                       cur_inputs_ptr, messages_fp32_, ctrl_gf_out_,
                       lw.attn_norm_w, inputs_bf16_,
                       dest_stride_s, norm_stride_s, M, D, eps);
        } else if (!inputs_valid) {
            l0_.launch(kd(k_rms_norm_, k_rms_norm_128_), (uint32_t)M, 1, 1, 256, 1, 1,
                       partial, lw.attn_norm_w, inputs_bf16_, D, eps);
        }

        // FUSION #1 (XMX W*A^T 596 GB/s): Single launch for ALL attention projections!
        l0_.launch(k_qkv_xmx_fused_, (uint32_t)((lw.n_all_qkv + 127) / 128), m_xmx, 1, 64, 1, 1,
                   inputs_bf16_, lw.w_all_qkv,
                   qside_buf_, k_buf_, v_buf_,
                   lw.is_local ? dummy_dev_ : dk_buf_,
                   lw.is_local ? dummy_dev_ : dv_buf_,
                   M, lw.n_all_qkv, D, is_3in);

        // FUSION #2: Single launch for KV conv/clip/norm/cache + Q clip + R clip + rel_bias!
        int is_local_i = lw.is_local ? 1 : 0;
        l0_.launch(kd(k_prologue_all_, k_prologue_all_128_), (uint32_t)(16 + 48 * M), 1, 1, 128, 1, 1,
                   qside_buf_, k_buf_, v_buf_,
                   lw.k_sconv_w, lw.v_sconv_w,
                   lw.is_local ? dummy_dev_ : dk_buf_,
                   lw.is_local ? dummy_dev_ : dv_buf_,
                   lw.q_scale, lw.r_scale, lw.rel_proj,
                   v.k_ring, v.v_ring, v.k_cache, v.v_cache,
                   q_clip_buf_, rel_bias_buf_, pos_dev_,
                   M, v.kv_cap, is_local_i);

        // FUSION #5: Single-launch 1-pass local SWA attention + gate/sink; split-KV for global!
        if (lw.is_local) {
            l0_.launch(kd(k_attn_local_1pass_, k_attn_local_1pass_128_), 24, (uint32_t)M, 1, 128, 1, 1,
                       q_clip_buf_, v.k_cache, v.v_cache, rel_bias_buf_,
                       qside_buf_, attn_gated_buf_, pos_dev_, v.kv_cap);
        } else {
            const int n_splits = 32;
            l0_.launch(kd(k_attn_splitkv_, k_attn_splitkv_128_), 8, (uint32_t)n_splits, (uint32_t)M, 48, 1, 1,
                       q_clip_buf_, v.k_cache, v.v_cache, rel_bias_buf_,
                       o_part_buf_, lse_part_buf_, pos_dev_, n_splits, v.kv_cap, 0);
            l0_.launch(kd(k_attn_combine_, k_attn_combine_128_), 24, (uint32_t)M, 1, 128, 1, 1,
                       o_part_buf_, lse_part_buf_, qside_buf_, attn_gated_buf_,
                       n_splits, QSIDE_N, QSIDE_G_OFF, QSIDE_S_OFF);
        }

        // wo_ud (1-subgroup XMX W*A^T -> 72 WGs across 32 Xe2 cores!)
        l0_.launch(k_bf16_xmx_bf16_32_, (uint32_t)((D + 31) / 32), m_xmx, 1, 16, 1, 1,
                   attn_gated_buf_, lw.wo_ud, attn_partial_buf_, M, D, 3072);

        // FUSION #3A: attn_sconv + MLP AttnRes mix in 1 launch (M=1 fast path)
        bool first = (i % cfg_.n_layers_per_block == 0);
        int mlp_n_stack = num_blocks + (first ? 1 : 0);
        int mlp_apply_norm = looped ? 0 : 1;
        if (M == 1) {
            l0_.launch(kd(k_sconv_attn_res_m1_, k_sconv_attn_res_m1_128_), 1, 1, 1, 256, 1, 1,
                       attn_partial_buf_, lw.attn_sconv_w, v.attn_ring, attn_out_buf_,
                       stack_buf_, partial, mlp_queries_[i], lw.mlp_norm_w,
                       mlp_in_bf16_, mlp_in_fp32_, pos_dev_,
                       D, mlp_n_stack, first ? 1 : 0, mlp_apply_norm, eps);
        } else {
            l0_.launch(kd(k_sconv_static_, k_sconv_static_128_), (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                       attn_partial_buf_, lw.attn_sconv_w, v.attn_ring, attn_out_buf_,
                       dummy_dev_, dummy_dev_, pos_dev_, M, D, 0, 0);
            void* mlp_last = first ? attn_out_buf_ : partial;
            void* mlp_addend = first ? dummy_dev_ : attn_out_buf_;
            l0_.launch(kd(k_attn_res_, k_attn_res_128_), 1, (uint32_t)M, 1, 256, 1, 1,
                       stack_buf_, mlp_last, mlp_addend,
                       mlp_queries_[i], lw.mlp_norm_w,
                       mlp_in_bf16_, mlp_in_fp32_,
                       stack_stride_elems, M, D,
                       mlp_n_stack, first ? 0 : 1, 1, mlp_apply_norm, eps);
        }

        if (looped) {
            void* msg_mlp = fp32_slice(messages_fp32_, 3);
            void* down_mlp = static_cast<uint8_t*>(lw.ctrl_down) + (size_t)3 * 64 * (2 * D) * 2;
            void* gf_mlp   = static_cast<uint8_t*>(lw.ctrl_gf)   + (size_t)3 * (2 * D) * 64 * 2;
            int64_t zero_s = 0;
            l0_.launch(kd(k_pair_rms_norm_, k_pair_rms_norm_128_), 1, (uint32_t)M, 1, 256, 1, 1,
                       mlp_in_fp32_, msg_mlp, pair_bf16_, zero_s, M, D, eps);
            l0_.launch(kd(k_ctrl_down_bf16_, k_ctrl_down_bf16_128_), 64 / 4, m_tiles, 1, 64, 1, 1,
                       pair_bf16_, down_mlp, ctrl_hid_, M, 64, 2 * D);
            l0_.launch(kd(k_ctrl_up_f32_, k_ctrl_up_f32_128_), (2 * D) / 4, m_tiles, 1, 64, 1, 1,
                       ctrl_hid_, gf_mlp, ctrl_gf_out_, M, 2 * D, 64);
            l0_.launch(kd(k_blend_rms_norm_, k_blend_rms_norm_128_), 1, (uint32_t)M, 1, 256, 1, 1,
                       mlp_in_fp32_, msg_mlp, ctrl_gf_out_,
                       lw.mlp_norm_w, mlp_in_bf16_, zero_s, zero_s, M, D, eps);
        }

        // MoE Router (32 WGs of 64 threads -> 100% Xe2 core fill; 128-row XMX would be 1 WG!)
        l0_.launch(kd(k_bf16_gemv_f32_, k_bf16_gemv_f32_128_), 128 / 4, m_tiles, 1, 64, 1, 1,
                   mlp_in_bf16_, lw.gate_w, router_logits_, M, 128, D, 0.0f);
        l0_.launch(kd(k_router_topk_, k_router_topk_128_), (uint32_t)M, 1, 1, 128, 1, 1,
                   router_logits_, lw.gate_bias, router_ids_, router_w_, cfg_.route_scale);

        void* residual_ptr = first ? dummy_dev_ : partial;
        int has_res = first ? 0 : 1;
        if (first) num_blocks += 1;
        void* next_partial = stack_ptr(num_blocks);

        // Determine next visit AttnRes parameters
        bool is_last_visit = (vi + 1 == visits_.size());
        bool next_restarts = (!is_last_visit &&
                              visits_[vi + 1].layer_id == cfg_.core_start &&
                              visits_[vi + 1].pass_idx > 0);
        int next_q = 1;
        int next_apply_norm = 1;
        void* next_query_ptr = output_query_;
        void* next_norm_ptr = w_final_norm_;
        if (!is_last_visit && !next_restarts) {
            const auto& nv = visits_[vi + 1];
            next_q = layers_[nv.layer_id].is_local ? 1 : 3;
            next_apply_norm = (nv.pass_idx > 0) ? 0 : 1;
            next_query_ptr = attn_queries_[nv.layer_id - 1];
            next_norm_ptr = layers_[nv.layer_id].attn_norm_w;
        }

        bool use_grouped = (M >= 2 && M <= 16);
        uint32_t max_u = (uint32_t)std::min(128, M * 8);
        if (use_grouped) {
            l0_.launch(k_moe_group_routes_, 1, 1, 1, 128, 1, 1,
                       router_ids_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                       moe_sorted_routes_, moe_num_unique_, M * 8);
        }

        if (!lw.is_mxfp8) {
            if (use_grouped) {
                l0_.launch(k_nvfp4_w13_grp_, 1152 / 4, max_u, 1, 64, 1, 1,
                           mlp_in_bf16_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                           moe_sorted_routes_, moe_num_unique_,
                           lw.w13_w, lw.w13_s, lw.w13_outer, moe_act_,
                           1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
                l0_.launch(k_nvfp4_w2_grp_, (uint32_t)(D / 8), max_u, 1, 64, 1, 1,
                           moe_act_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                           moe_sorted_routes_, moe_num_unique_,
                           lw.w2_w, lw.w2_s, lw.w2_outer, moe_w2_part_, D, 1152);
            } else {
                l0_.launch(kd(k_nvfp4_w13_, k_nvfp4_w13_128_), 1152 / 4, (uint32_t)(M * 8), 1, 64, 1, 1,
                           mlp_in_bf16_, router_ids_, lw.w13_w, lw.w13_s,
                           lw.w13_outer, moe_act_,
                           1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
                l0_.launch(kd(k_nvfp4_w2_expert_, k_nvfp4_w2_expert_128_), (uint32_t)(D / 8), (uint32_t)(M * 8), 1, 64, 1, 1,
                           moe_act_, router_ids_, lw.w2_w, lw.w2_s,
                           lw.w2_outer, moe_w2_part_, D, 1152);
            }
            if (M == 1 && (next_restarts || next_q == 1)) {
                int do_ar = next_restarts ? 0 : 1;
                l0_.launch(kd(k_moe_red_sconv_ar_m1_, k_moe_red_sconv_ar_m1_128_), (uint32_t)(do_ar ? next_q : 1), 1, 1, 256, 1, 1,
                           moe_w2_part_, router_w_, lw.mlp_sconv_w, v.mlp_ring, stack_buf_,
                           attn_out_buf_, residual_ptr, next_query_ptr, next_norm_ptr,
                           inputs_bf16_, inputs_fp32_, pos_dev_,
                           D, num_blocks, has_res, do_ar, next_apply_norm, eps);
                if (!is_last_visit && !next_restarts) {
                    inputs_is_fp32 = (next_apply_norm == 0);
                    cur_inputs_ptr = inputs_is_fp32 ? inputs_fp32_ : inputs_bf16_;
                    inputs_valid = true;
                }
            } else {
                l0_.launch(kd(k_moe_reduce_sconv_, k_moe_reduce_sconv_128_), (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                           moe_w2_part_, router_w_, lw.mlp_sconv_w, v.mlp_ring, next_partial,
                           attn_out_buf_, residual_ptr, pos_dev_, M, D, has_res);
                if (!next_restarts) {
                    l0_.launch(kd(k_attn_res_, k_attn_res_128_), (uint32_t)next_q, (uint32_t)M, 1, 256, 1, 1,
                               stack_buf_, next_partial, dummy_dev_,
                               next_query_ptr, next_norm_ptr,
                               inputs_bf16_, inputs_fp32_,
                               stack_stride_elems, M, D,
                               num_blocks, 0, 1, next_apply_norm, eps);
                    if (!is_last_visit) {
                        inputs_is_fp32 = (next_apply_norm == 0);
                        cur_inputs_ptr = inputs_is_fp32 ? inputs_fp32_ : inputs_bf16_;
                        inputs_valid = true;
                    }
                }
            }
        } else {
            if (use_grouped) {
                l0_.launch(k_mxfp8_w13_grp_, 1152 / 4, max_u, 1, 64, 1, 1,
                           mlp_in_bf16_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                           moe_sorted_routes_, moe_num_unique_,
                           lw.w13_w, lw.w13_s, moe_act_,
                           1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
                l0_.launch(k_mxfp8_w2_grp_, (uint32_t)(D / 4), max_u, 1, 64, 1, 1,
                           moe_act_, moe_unique_exp_, moe_exp_start_, moe_exp_len_,
                           moe_sorted_routes_, moe_num_unique_,
                           lw.w2_w, lw.w2_s, moe_w2_part_, D, 1152);
                l0_.launch(kd(k_moe_reduce_sconv_, k_moe_reduce_sconv_128_), (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                           moe_w2_part_, router_w_, lw.mlp_sconv_w, v.mlp_ring, next_partial,
                           attn_out_buf_, residual_ptr, pos_dev_, M, D, has_res);
            } else {
                l0_.launch(kd(k_mxfp8_w13_, k_mxfp8_w13_128_), 1152 / 4, (uint32_t)(M * 8), 1, 64, 1, 1,
                           mlp_in_bf16_, router_ids_, lw.w13_w, lw.w13_s, moe_act_,
                           1152, D, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap);
                l0_.launch(kd(k_mxfp8_w2_, k_mxfp8_w2_128_), (uint32_t)(D / 4), (uint32_t)M, 1, 64, 1, 1,
                           moe_act_, router_ids_, router_w_, lw.w2_w, lw.w2_s,
                           moe_out_, D, 1152);
                l0_.launch(kd(k_sconv_static_, k_sconv_static_128_), (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1,
                           moe_out_, lw.mlp_sconv_w, v.mlp_ring, next_partial,
                           attn_out_buf_, residual_ptr, pos_dev_, M, D, 1, has_res);
            }
            if (!next_restarts) {
                l0_.launch(kd(k_attn_res_, k_attn_res_128_), (uint32_t)next_q, (uint32_t)M, 1, 256, 1, 1,
                           stack_buf_, next_partial, dummy_dev_,
                           next_query_ptr, next_norm_ptr,
                           inputs_bf16_, inputs_fp32_,
                           stack_stride_elems, M, D,
                           num_blocks, 0, 1, next_apply_norm, eps);
                if (!is_last_visit) {
                    inputs_is_fp32 = (next_apply_norm == 0);
                    cur_inputs_ptr = inputs_is_fp32 ? inputs_fp32_ : inputs_bf16_;
                    inputs_valid = true;
                }
            }
        }
    }

    if (capture_taps) {
        l0_.launch(k_copy_tap_, (uint32_t)M, 1, 1, 256, 1, 1, inputs_bf16_, target_taps_buf_, 3, D);
    }

    int lm_M = compute_all_logits ? M : 1;
    void* lm_in = compute_all_logits
                      ? inputs_bf16_
                      : static_cast<uint8_t*>(inputs_bf16_) + (size_t)(M - 1) * D * 2;
    uint32_t lm_xmx = (uint32_t)((lm_M + 15) / 16);
    l0_.launch(k_bf16_xmx_f32_,
               (uint32_t)((cfg_.unpadded_vocab_size + 127) / 128), lm_xmx, 1,
               64, 1, 1,
               lm_in, w_unembed_, logits_buf_,
               lm_M, cfg_.unpadded_vocab_size, D, cfg_.final_logit_softcapping);
    l0_.launch(kd(k_argmax_, k_argmax_128_), (uint32_t)lm_M, 1, 1, 256, 1, 1,
               logits_buf_, out_tok_dev_, cfg_.unpadded_vocab_size);
}

void Inkling2Engine::forward_batch(const int* tok_ids, const int* positions, int M,
                                   int* next_toks_out, bool all_logits,
                                   float* logits_out, bool is_verify,
                                   bool capture_taps) {
    if (M <= 0 || M > max_m_) {
        throw std::runtime_error("Inkling2Engine::forward_batch invalid M=" + std::to_string(M));
    }
    int pos = positions[0];
    if (pos < 0 || pos + M > max_seq_) {
        throw std::runtime_error("Inkling2Engine::forward_batch pos out of range");
    }
    for (int i = 0; i < M; ++i) {
        if (positions[i] != pos + i) {
            throw std::runtime_error("Inkling2Engine::forward_batch Phase I-0 requires contiguous positions");
        }
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Inkling2Engine::forward_batch invalid token id " + std::to_string(tok_ids[i]));
        }
    }
    if ((all_logits || is_verify) && M > 14) {
        throw std::runtime_error("Inkling2Engine::forward_batch verify/all_logits requires M <= 14 (16-slot sconv ring rollback bound)");
    }

    l0_.h2d(tok_ids_dev_, tok_ids, (size_t)M * sizeof(int));
    l0_.h2d(pos_dev_, &pos, sizeof(int));

    int graph_key = (M << 2) | (all_logits ? 2 : 0) | (capture_taps ? 1 : 0);
    if (use_graph_replay_ && M <= 16) {
        l0_.sync();
        auto it = replay_graphs_.find(graph_key);
        if (it == replay_graphs_.end()) {
            ze_command_list_handle_t cl = l0_.begin_record();
            encode_forward(M, all_logits, capture_taps);
            l0_.end_record(cl);
            it = replay_graphs_.emplace(graph_key, cl).first;
        }
        l0_.execute_recorded(it->second);
    } else {
        encode_forward(M, all_logits, capture_taps);
        l0_.sync();
    }

    int lm_M = all_logits ? M : 1;
    if (next_toks_out) {
        l0_.d2h(next_toks_out, out_tok_dev_, (size_t)lm_M * sizeof(int));
    }
    if (logits_out) {
        const float* src = static_cast<const float*>(logits_buf_) +
                           (size_t)(lm_M - 1) * cfg_.unpadded_vocab_size;
        l0_.d2h(logits_out, src, (size_t)cfg_.unpadded_vocab_size * sizeof(float));
    }
    l0_.sync();
}

} // namespace xe2
