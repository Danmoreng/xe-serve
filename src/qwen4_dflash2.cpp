#include "qwen4_dflash2.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace xe2 {

namespace {

[[noreturn]] void df_fail(const std::string& why) {
    throw std::runtime_error("DFlash2 (Qwen4): " + why + " (fail-closed)");
}

const TensorView& expect_bf16(const SafetensorsStore& st, const std::string& name, const std::vector<int64_t>& shape) {
    if (!st.has(name)) df_fail("missing tensor " + name);
    const auto& ti = st.get(name);
    if (ti.dtype != "BF16") df_fail(name + " is " + ti.dtype + ", expected BF16");
    if (ti.shape != shape) {
        std::string got, want;
        for (auto d : ti.shape) got += std::to_string(d) + ",";
        for (auto d : shape) want += std::to_string(d) + ",";
        df_fail(name + " has shape [" + got + "], expected [" + want + "]");
    }
    return ti;
}

// Row-wise INT8 VNNI of BF16 tensors [rows_i, K] concatenated along dim 0.
Q4Linear int8_rows(L0Runtime& l0, const std::vector<const TensorView*>& parts, int64_t K) {
    if (parts.size() == 1) {
        const auto* p = parts[0];
        return upload_bf16_rows_as_int8_vnni(l0, reinterpret_cast<const uint16_t*>(p->data), (int)(p->nbytes / 2 / K), (int)K);
    }
    std::vector<uint16_t> rows;
    for (const auto* p : parts) {
        const auto* src = reinterpret_cast<const uint16_t*>(p->data);
        rows.insert(rows.end(), src, src + p->nbytes / 2);
    }
    return upload_bf16_rows_as_int8_vnni(l0, rows.data(), (int)(rows.size() / K), (int)K);
}

// Uploads BF16 tensors concatenated along dim 0 (rows) into one device buffer.
void* upload_rows(L0Runtime& l0, const std::vector<const TensorView*>& parts) {
    size_t total = 0;
    for (const auto* p : parts) total += p->nbytes;
    void* d = l0.alloc_device(total, 64);
    size_t off = 0;
    for (const auto* p : parts) {
        l0.h2d(static_cast<uint8_t*>(d) + off, p->data, p->nbytes);
        off += p->nbytes;
    }
    l0.sync();
    return d;
}

} // namespace

Qwen4DFlash2Drafter::Qwen4DFlash2Drafter(Qwen4Engine& target, const std::string& kernel_dir,
                                         const std::string& draft_dir)
    : target_(target), l0_(target.l0_) {
    auto t0 = std::chrono::steady_clock::now();
    if (target_.tp_rank_ != 0) df_fail("the drafter runs on TP rank 0 only");
    if (target_.h_embed_tokens_.size() != (size_t)target_.cfg_.vocab_size * target_.cfg_.hidden_size) {
        df_fail("target token embeddings are not resident on the host");
    }
    load_config(draft_dir);
    load_kernels(kernel_dir);
    if (const char* v = std::getenv("XE_DFLASH_BF16")) {
        const std::string s(v);
        if (s != "0" && s != "1") df_fail("XE_DFLASH_BF16 must be 0 or 1 (got '" + s + "')");
        use_i8_ = (s == "0");
    }

    // Draft head: XeBit4 shadow head when the target ships one (no TP exchange), else rank 0's target head.
    const char* sh_env = std::getenv("XE_DFLASH_SHADOW_HEAD");
    if (target_.has_shadow_lm_head_ && sh_env && std::string(sh_env) == "1") {
        head_ = Head::Shadow;
        head_v_ = target_.lm_head_draft_.N;
    } else {
        head_ = target_.use_int8_lmh_ ? Head::TargetInt8 : Head::TargetBf16;
        head_v_ = target_.vocab_local_;
        lm_wg_ = (head_ == Head::TargetInt8) ? (head_v_ + 127) / 128 : (head_v_ + 7) / 8;
    }
    topk_chunks_ = (head_v_ + 2047) / 2048;

    load_weights(draft_dir);
    alloc_scratch();
    reset_state();
    target_.enable_dflash_taps(cfg_.target_layer_ids);

    std::string taps;
    for (int L : cfg_.target_layer_ids) taps += (taps.empty() ? "" : ",") + std::to_string(L);
    const char* head_name = (head_ == Head::Shadow) ? "shadow-xebit4" : (head_ == Head::TargetInt8 ? "target-int8" : "target-bf16");
    // Under TP the target head on rank 0 holds ids [0, V/2) only: drafts never propose ids above it.
    const char* head_cover = (head_ != Head::Shadow && target_.tp_size_ > 1) ? " (TP rank-0 shard: draft ids < V only)" : "";
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[dflash2-q4] %d layers (H=%d I=%d Hq=%d Hkv=%d block=%d window=%d causal=%d) taps=[%s] (+1 = HC-mixed "
                "input of layer L+1) head=%s V=%d%s proj=%s in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.num_layers, cfg_.hidden_size, cfg_.intermediate_size, cfg_.num_heads, cfg_.num_kv_heads,
                cfg_.block_size, cfg_.sliding_window, cfg_.is_causal ? 1 : 0, taps.c_str(), head_name, head_v_,
                head_cover, use_i8_ ? "int8-dpas" : "bf16", ms, l0_.alloc_device_bytes_ / 1073741824.0);
}

void Qwen4DFlash2Drafter::load_kernels(const std::string& kernel_dir) {
    const std::string flags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    mod_df2_  = l0_.load_module(kernel_dir, "qwen3_dflash2", flags);
    mod_q4df_ = l0_.load_module(kernel_dir, "qwen4_dflash2", flags);
    k_rmsnorm_     = l0_.get_kernel(mod_df2_, "dflash2_rmsnorm_plain_bf16");
    k_add_rmsnorm_ = l0_.get_kernel(mod_df2_, "dflash2_add_rmsnorm_plain_bf16");
    k_gconv_       = l0_.get_kernel(mod_df2_, "dflash2_grouped_conv_bf16");
    k_ctx_kv_      = l0_.get_kernel(mod_df2_, "dflash2_ctx_kv_norm_rope_store_bf16");
    k_qkv_rope_    = l0_.get_kernel(mod_df2_, "dflash2_qkv_norm_rope_bf16");
    k_score_edges_ = l0_.get_kernel(mod_df2_, "dflash2_score_all_edges_f32");
    k_bf16_to_f32_ = l0_.get_kernel(mod_df2_, "dflash2_bf16_to_f32");
    k_taps_gather_ = l0_.get_kernel(mod_q4df_, "q4df_taps_gather_bf16");
    k_attn_split_  = l0_.get_kernel(mod_q4df_, "q4df_block_attn_split_bf16");
    k_attn_merge_  = l0_.get_kernel(mod_q4df_, "q4df_attn_merge_bf16");
    k_silu_mul_    = l0_.get_kernel(target_.mod_ops_, "silu_mul_bf16");
    k_topk64_s1_   = l0_.get_kernel(target_.mod_q4_128_, "qwen4_topk64_s1");
    k_topk64_s2_   = l0_.get_kernel(target_.mod_q4_128_, "qwen4_topk64_s2");
    k_actq8_       = l0_.get_kernel(target_.mod_q4_128_, "qwen4_actq8_rows");
    k_i8_dpas_     = l0_.get_kernel(target_.mod_q4_128_, "qwen4_i8_vnni_dpas_m8");
    k_lmh_actq8_   = l0_.get_kernel(target_.mod_q4_128_, "qwen4_lm_head_actq8");
    k_lmh_i8_      = l0_.get_kernel(target_.mod_q4_128_, "qwen4_lm_head_i8_vnni_dpas");
    k_lmh_bf16_    = l0_.get_kernel(target_.mod_ops_, "lm_head_bf16_gemv_softcap");
}

void Qwen4DFlash2Drafter::load_config(const std::string& draft_dir) {
    std::ifstream ifs(draft_dir + "/config.json");
    if (!ifs) df_fail("cannot open " + draft_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);

    auto req_int = [](const JsonVal& o, const char* k) -> int {
        if (!o.has(k) || o.at(k).type != JsonVal::Number) df_fail(std::string("config needs integer ") + k);
        return (int)o.at(k).as_int();
    };
    auto req_num = [](const JsonVal& o, const char* k) -> double {
        if (!o.has(k) || o.at(k).type != JsonVal::Number) df_fail(std::string("config needs number ") + k);
        return o.at(k).as_double();
    };
    // Keys this port does not implement must be absent or carry their neutral value.
    auto neutral_null = [](const JsonVal& o, const char* k) {
        if (o.has(k) && o.at(k).type != JsonVal::Null) df_fail(std::string("unsupported non-null ") + k);
    };
    auto neutral_bool = [](const JsonVal& o, const char* k, bool want) {
        if (o.has(k) && (o.at(k).type != JsonVal::Bool || o.at(k).as_bool() != want)) {
            df_fail(std::string("unsupported ") + k + " (need " + (want ? "true" : "false") + ")");
        }
    };
    auto neutral_num = [](const JsonVal& o, const char* k, double want) {
        if (o.has(k) && o.at(k).type != JsonVal::Null &&
            (o.at(k).type != JsonVal::Number || o.at(k).as_double() != want)) {
            df_fail(std::string("unsupported ") + k + " (need " + std::to_string(want) + ")");
        }
    };
    auto neutral_str = [](const JsonVal& o, const char* k, const char* want) {
        if (o.has(k) && (o.at(k).type != JsonVal::String || o.at(k).as_str() != want)) {
            df_fail(std::string("unsupported ") + k + " (need " + want + ")");
        }
    };

    bool is_df2 = false;
    if (root.has("architectures") && root.at("architectures").type == JsonVal::Array) {
        for (const auto& a : root.at("architectures").arr) {
            if (a.type == JsonVal::String && a.as_str() == "DFlash2DraftModel") is_df2 = true;
        }
    }
    if (!is_df2) df_fail("architectures must contain DFlash2DraftModel");
    if (root.has("quantization_config")) df_fail("quantized drafter checkpoints are not supported (BF16 only)");

    cfg_.hidden_size       = req_int(root, "hidden_size");
    cfg_.intermediate_size = req_int(root, "intermediate_size");
    cfg_.num_layers        = req_int(root, "num_hidden_layers");
    cfg_.num_heads         = req_int(root, "num_attention_heads");
    cfg_.num_kv_heads      = req_int(root, "num_key_value_heads");
    cfg_.head_dim          = req_int(root, "head_dim");
    cfg_.vocab_size        = req_int(root, "vocab_size");
    cfg_.sliding_window    = req_int(root, "sliding_window");
    cfg_.rms_norm_eps      = (float)req_num(root, "rms_norm_eps");
    if (!root.has("is_causal") || root.at("is_causal").type != JsonVal::Bool) df_fail("config needs boolean is_causal");
    cfg_.is_causal = root.at("is_causal").as_bool();
    neutral_str(root, "hidden_act", "silu");
    neutral_bool(root, "use_gemma_norm", false);
    neutral_bool(root, "attention_bias", false);
    neutral_bool(root, "attention_sink_bias", false);
    neutral_bool(root, "rope_is_neox_style", true);
    if (!root.has("rope_parameters") || root.at("rope_parameters").type != JsonVal::Object) {
        df_fail("config needs rope_parameters");
    }
    const auto& rp = root.at("rope_parameters");
    cfg_.rope_theta = req_num(rp, "rope_theta");
    neutral_str(rp, "rope_type", "default");
    neutral_num(rp, "partial_rotary_factor", 1.0);
    neutral_bool(rp, "use_fope", false);
    if (root.has("layer_types")) {
        const auto& lt = root.at("layer_types");
        if (lt.type != JsonVal::Array || (int)lt.arr.size() != cfg_.num_layers) df_fail("layer_types size != num_hidden_layers");
        for (const auto& t : lt.arr) {
            if (t.type != JsonVal::String || t.as_str() != "sliding_attention") df_fail("only sliding_attention layers are supported");
        }
    }

    if (!root.has("dflash_config") || root.at("dflash_config").type != JsonVal::Object) df_fail("config needs dflash_config");
    const auto& dc = root.at("dflash_config");
    cfg_.block_size      = req_int(dc, "block_size");
    cfg_.mask_token_id   = req_int(dc, "mask_token_id");
    cfg_.conv_group_size = req_int(dc, "conv_group_size");
    cfg_.selector_rank   = req_int(dc, "selector_rank");
    cfg_.selector_top_k  = req_int(dc, "selector_top_k");
    if (req_int(dc, "conv_kernel_size") != 2) df_fail("only conv_kernel_size=2 is supported");
    if (dc.has("num_target_layers") && dc.at("num_target_layers").type != JsonVal::Null &&
        dc.at("num_target_layers").as_int(-1) != target_.cfg_.num_layers) {
        df_fail("dflash_config.num_target_layers != target num_layers");
    }
    if (root.has("num_target_layers") && root.at("num_target_layers").type != JsonVal::Null &&
        root.at("num_target_layers").as_int(-1) != target_.cfg_.num_layers) {
        df_fail("num_target_layers != target num_layers");
    }
    neutral_str(dc, "attention_mode", "gqa");
    neutral_null(dc, "projector_type");
    neutral_null(dc, "attention_value_scale");
    neutral_null(dc, "final_logit_softcapping");
    neutral_num(dc, "output_multiplier", 1.0);
    neutral_num(dc, "input_embedding_scale", 1.0);
    neutral_bool(dc, "attention_sink_bias", false);
    if (dc.has("block_size") && root.has("block_size") && root.at("block_size").as_int(-1) != cfg_.block_size) {
        df_fail("block_size disagrees between config and dflash_config");
    }
    if (!dc.has("target_layer_ids") || dc.at("target_layer_ids").type != JsonVal::Array) df_fail("dflash_config needs target_layer_ids");
    for (const auto& v : dc.at("target_layer_ids").arr) {
        if (v.type != JsonVal::Number) df_fail("target_layer_ids must be integers");
        cfg_.target_layer_ids.push_back((int)v.as_int());
    }

    const auto& tc = target_.cfg_;
    if (cfg_.hidden_size != tc.hidden_size) df_fail("hidden_size != target hidden_size");
    if (cfg_.vocab_size != tc.vocab_size) df_fail("vocab_size != target vocab_size");
    if (cfg_.head_dim != 128) df_fail("only head_dim=128 is supported");
    if (cfg_.num_heads <= 0 || cfg_.num_kv_heads <= 0 || cfg_.num_heads % cfg_.num_kv_heads != 0 ||
        cfg_.num_heads / cfg_.num_kv_heads > 16) {
        df_fail("need num_attention_heads % num_key_value_heads == 0 and a GQA group of at most 16");
    }
    if (cfg_.hidden_size % 128 != 0 || cfg_.intermediate_size % 128 != 0) df_fail("hidden/intermediate size must be multiples of 128");
    if (cfg_.conv_group_size <= 0 || cfg_.hidden_size % cfg_.conv_group_size != 0) df_fail("conv_group_size must divide hidden_size");
    if (cfg_.selector_rank != 256) df_fail("only selector_rank=256 is supported");
    if (cfg_.selector_top_k < 1 || cfg_.selector_top_k > 64) df_fail("selector_top_k out of [1..64]");
    if (cfg_.block_size < 2 || cfg_.block_size > target_.max_decode_batch_) df_fail("block_size out of [2..max verify batch]");
    if (cfg_.mask_token_id < 0 || cfg_.mask_token_id >= cfg_.vocab_size) df_fail("mask_token_id out of vocab range");
    if (cfg_.sliding_window < 1) df_fail("sliding_window must be >= 1");
    if (cfg_.target_layer_ids.empty()) df_fail("target_layer_ids is empty");
    for (size_t i = 0; i < cfg_.target_layer_ids.size(); ++i) {
        const int L = cfg_.target_layer_ids[i];
        // feat_tap=1 reads the HC-mixed attention input of layer L+1, so L+1 must exist.
        if (L < 0 || L + 1 >= tc.num_layers) df_fail("target layer " + std::to_string(L) + " has no layer L+1 to tap");
        for (size_t j = 0; j < i; ++j) {
            if (cfg_.target_layer_ids[j] == L) df_fail("duplicate target layer " + std::to_string(L));
        }
    }
    n_taps_ = (int)cfg_.target_layer_ids.size();
    ring_cap_ = std::max(2048, cfg_.sliding_window);
}

void Qwen4DFlash2Drafter::load_weights(const std::string& draft_dir) {
    SafetensorsStore st;
    st.open_dir(draft_dir);

    const int64_t H = cfg_.hidden_size, I = cfg_.intermediate_size, V = cfg_.vocab_size;
    const int64_t q_dim = (int64_t)cfg_.num_heads * 128, kv_dim = (int64_t)cfg_.num_kv_heads * 128;
    const int64_t conv_n = 2 * 2 * (H / cfg_.conv_group_size);
    const int64_t R = cfg_.selector_rank;

    // Tensor census: 6 global + 15 per layer, all BF16. Anything else (GPTQ qweight/scales, extra heads) fails closed.
    if (st.has("layers.0.self_attn.q_proj.qweight")) df_fail("GPTQ drafter checkpoints are not supported (use the BF16 checkpoint)");
    const size_t expect_tensors = 6 + 15 * (size_t)cfg_.num_layers;
    if (st.num_tensors() != expect_tensors) {
        df_fail("checkpoint has " + std::to_string(st.num_tensors()) + " tensors, expected " + std::to_string(expect_tensors));
    }

    // Weights + per-layer context K/V rings, checked before the first allocation. The INT8 path keeps
    // o_proj/gate_up/down as INT8 only (+ FP32 row scales) and adds an INT8 copy of q|k|v, whose BF16
    // rows ingest_context still reads.
    const int64_t qkv_e  = (q_dim + 2 * kv_dim) * H;
    const int64_t proj_e = H * q_dim + 3 * I * H;
    const int64_t bf16_e = 2 * H + 2 * 4 * H + 256 + 2 * conv_n * H + qkv_e + 2 * (int64_t)ring_cap_ * kv_dim;
    const int64_t i8_sc  = 4 * (q_dim + 2 * kv_dim + H + 2 * I + H);
    const int64_t per_layer_bytes = 2 * bf16_e + (use_i8_ ? proj_e + qkv_e + i8_sc : 2 * proj_e);
    const int64_t global_bytes = 2 * (H * n_taps_ * H + 2 * H + R * H + 2 * V * R);
    l0_.check_vram_budget((size_t)(global_bytes + cfg_.num_layers * per_layer_bytes), "DFlash2 (Qwen4) drafter weights");

    fc_w_            = upload_rows(l0_, {&expect_bf16(st, "fc.weight", {H, H * n_taps_})});
    hidden_norm_w_   = upload_rows(l0_, {&expect_bf16(st, "hidden_norm.weight", {H})});
    final_norm_w_    = upload_rows(l0_, {&expect_bf16(st, "norm.weight", {H})});
    sel_hidden_proj_ = upload_rows(l0_, {&expect_bf16(st, "candidate_selector.hidden_projection.weight", {R, H})});
    sel_pred_cb_     = upload_rows(l0_, {&expect_bf16(st, "candidate_selector.predecessor_codebook", {V, R})});
    sel_succ_cb_     = upload_rows(l0_, {&expect_bf16(st, "candidate_selector.successor_codebook", {V, R})});

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        const std::string lp = "layers." + std::to_string(l);
        lw.input_layernorm          = upload_rows(l0_, {&expect_bf16(st, lp + ".input_layernorm.weight", {H})});
        lw.post_attention_layernorm = upload_rows(l0_, {&expect_bf16(st, lp + ".post_attention_layernorm.weight", {H})});
        lw.q_norm                   = upload_rows(l0_, {&expect_bf16(st, lp + ".self_attn.q_norm.weight", {128})});
        lw.k_norm                   = upload_rows(l0_, {&expect_bf16(st, lp + ".self_attn.k_norm.weight", {128})});
        lw.attn_base_kernel         = upload_rows(l0_, {&expect_bf16(st, lp + ".attention_conv.base_kernel", {2, 2, H})});
        lw.mlp_base_kernel          = upload_rows(l0_, {&expect_bf16(st, lp + ".mlp_conv.base_kernel", {2, 2, H})});
        lw.attn_conv_proj = upload_rows(l0_, {&expect_bf16(st, lp + ".attention_conv.kernel_projection.weight", {conv_n, H})});
        lw.mlp_conv_proj  = upload_rows(l0_, {&expect_bf16(st, lp + ".mlp_conv.kernel_projection.weight", {conv_n, H})});
        const TensorView* tq = &expect_bf16(st, lp + ".self_attn.q_proj.weight", {q_dim, H});
        const TensorView* tk = &expect_bf16(st, lp + ".self_attn.k_proj.weight", {kv_dim, H});
        const TensorView* tv = &expect_bf16(st, lp + ".self_attn.v_proj.weight", {kv_dim, H});
        const TensorView* to = &expect_bf16(st, lp + ".self_attn.o_proj.weight", {H, q_dim});
        const TensorView* tg = &expect_bf16(st, lp + ".mlp.gate_proj.weight", {I, H});
        const TensorView* tu = &expect_bf16(st, lp + ".mlp.up_proj.weight", {I, H});
        const TensorView* td = &expect_bf16(st, lp + ".mlp.down_proj.weight", {H, I});
        lw.qkv_proj = upload_rows(l0_, {tq, tk, tv});
        if (use_i8_) {
            lw.qkv_i8     = int8_rows(l0_, {tq, tk, tv}, H);
            lw.o_i8       = int8_rows(l0_, {to}, q_dim);
            lw.gate_up_i8 = int8_rows(l0_, {tg, tu}, H);
            lw.down_i8    = int8_rows(l0_, {td}, I);
        } else {
            lw.o_proj  = upload_rows(l0_, {to});
            lw.gate_up = upload_rows(l0_, {tg, tu});
            lw.down    = upload_rows(l0_, {td});
        }
        const size_t kv_bytes = (size_t)ring_cap_ * kv_dim * 2;
        lw.k_cache = l0_.alloc_device(kv_bytes, 64);
        lw.v_cache = l0_.alloc_device(kv_bytes, 64);
    }

    std::vector<float> inv_f(64);
    for (int i = 0; i < 64; ++i) {
        inv_f[i] = 1.0f / std::pow((float)cfg_.rope_theta, (float)(2 * i) / 128.0f);
    }
    d_inv_freq_ = l0_.alloc_device(64 * sizeof(float), 64);
    l0_.h2d(d_inv_freq_, inv_f.data(), 64 * sizeof(float));
    l0_.sync();
}

void Qwen4DFlash2Drafter::alloc_scratch() {
    const size_t H = (size_t)cfg_.hidden_size, I = (size_t)cfg_.intermediate_size;
    const size_t Hq = (size_t)cfg_.num_heads;
    const size_t q_dim = Hq * 128, kv_dim = (size_t)cfg_.num_kv_heads * 128;
    const size_t conv_n = 4 * (H / (size_t)cfg_.conv_group_size);
    const size_t rows = (size_t)target_.max_batch_;
    const size_t tk = (size_t)cfg_.selector_top_k;
    const size_t B = 8;

    d_ctx_in_   = l0_.alloc_device(rows * n_taps_ * H * 2, 64);
    d_fc_out_   = l0_.alloc_device(rows * H * 2, 64);
    d_ctx_norm_ = l0_.alloc_device(rows * H * 2, 64);
    d_ctx_kv_   = l0_.alloc_device(rows * 2 * kv_dim * 2, 64);

    d_h_            = l0_.alloc_device(B * H * 2, 64);
    d_norm_         = l0_.alloc_device(B * H * 2, 64);
    d_conv_coeff_   = l0_.alloc_device(B * conv_n * 2, 64);
    d_conv_out_     = l0_.alloc_device(B * H * 2, 64);
    d_qkv_          = l0_.alloc_device(B * (q_dim + 2 * kv_dim) * 2, 64);
    d_q_            = l0_.alloc_device(B * q_dim * 2, 64);
    d_kb_           = l0_.alloc_device(B * kv_dim * 2, 64);
    d_vb_           = l0_.alloc_device(B * kv_dim * 2, 64);
    d_attn_part_o_  = l0_.alloc_device(B * Hq * (size_t)attn_splits_ * 128 * sizeof(float), 64);
    d_attn_part_ml_ = l0_.alloc_device(B * Hq * (size_t)attn_splits_ * 2 * sizeof(float), 64);
    d_attn_out_     = l0_.alloc_device(B * q_dim * 2, 64);
    d_o_out_        = l0_.alloc_device(B * H * 2, 64);
    d_mlp_gu_       = l0_.alloc_device(B * 2 * I * 2, 64);
    d_mlp_act_      = l0_.alloc_device(B * I * 2, 64);
    d_mlp_out_      = l0_.alloc_device(B * H * 2, 64);

    if (head_ == Head::Shadow) d_logits_bf16_ = l0_.alloc_device(B * (size_t)head_v_ * 2, 64);
    d_logits_ = l0_.alloc_device(B * (size_t)head_v_ * sizeof(float), 64);
    if (head_ != Head::Shadow) {
        d_lm_xi8_    = l0_.alloc_device(B * H, 64);
        d_lm_sx_     = l0_.alloc_device(B * sizeof(float), 64);
        d_lm_wg_val_ = l0_.alloc_device(B * (size_t)lm_wg_ * sizeof(float), 64);
        d_lm_wg_idx_ = l0_.alloc_device(B * (size_t)lm_wg_ * sizeof(int), 64);
    }
    d_topk_part_val_ = l0_.alloc_device(B * (size_t)topk_chunks_ * 64 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device(B * (size_t)topk_chunks_ * 64 * sizeof(int), 64);
    if (use_i8_) {
        d_xi8_ = l0_.alloc_device(B * std::max({H, I, q_dim}), 64);
        d_xsx_ = l0_.alloc_device(B * sizeof(float), 64);
    }
    d_cand_val_      = l0_.alloc_device(B * tk * sizeof(float), 64);
    d_cand_idx_      = l0_.alloc_device(B * tk * sizeof(int), 64);
    d_sel_hproj_     = l0_.alloc_device(B * (size_t)cfg_.selector_rank * 2, 64);
    d_edge_scores_   = l0_.alloc_device(B * tk * tk * sizeof(float), 64);

    h_blk_emb_     = static_cast<uint16_t*>(l0_.alloc_host(B * H * 2, 64));
    h_cand_idx_    = static_cast<int*>(l0_.alloc_host(B * tk * sizeof(int), 64));
    h_edge_scores_ = static_cast<float*>(l0_.alloc_host(B * tk * tk * sizeof(float), 64));
    const uint16_t* mask_row = target_.h_embed_tokens_.data() + (size_t)cfg_.mask_token_id * H;
    for (size_t r = 1; r < B; ++r) std::memcpy(h_blk_emb_ + r * H, mask_row, H * 2);
}

void Qwen4DFlash2Drafter::reset_state() {
    const size_t kv_bytes = (size_t)ring_cap_ * cfg_.num_kv_heads * 128 * 2;
    for (auto& lw : layers_) {
        l0_.memset_zero(lw.k_cache, kv_bytes);
        l0_.memset_zero(lw.v_cache, kv_bytes);
    }
    l0_.sync();
    target_.imm_dirty_ = false;
}

void Qwen4DFlash2Drafter::ingest_context(int pos0, int n, int r0) {
    if (n <= 0) return;
    if (r0 < 0 || pos0 < 0 || r0 + n > target_.max_batch_) df_fail("ingest_context rows out of range");
    if (n > ring_cap_) { // only the last ring_cap positions can ever be attended to
        r0 += n - ring_cap_;
        pos0 += n - ring_cap_;
        n = ring_cap_;
    }
    const int H = cfg_.hidden_size;
    const int Hkv = cfg_.num_kv_heads;
    const int fc_k = n_taps_ * H;
    l0_.launch(k_taps_gather_, (uint32_t)((fc_k / 8 + 63) / 64), (uint32_t)n, 1, 64, 1, 1,
               target_.dflash_taps_, d_ctx_in_, H, n_taps_, target_.max_batch_, r0);
    target_.launch_bf16_linear(d_ctx_in_, fc_w_, d_fc_out_, n, H, fc_k);
    l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1,
               d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, cfg_.rms_norm_eps);
    // Context K|V reuse the k_proj|v_proj rows of the fused q|k|v weight.
    const size_t kv_row0 = (size_t)cfg_.num_heads * 128 * (size_t)H;
    for (auto& lw : layers_) {
        target_.launch_bf16_linear(d_ctx_norm_, static_cast<uint16_t*>(lw.qkv_proj) + kv_row0, d_ctx_kv_,
                                   n, 2 * Hkv * 128, H);
        l0_.launch(k_ctx_kv_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
                   d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                   pos0, Hkv, ring_cap_, cfg_.rms_norm_eps);
    }
    target_.imm_dirty_ = true;
}

void Qwen4DFlash2Drafter::enqueue_draft_logits(void* h_rows, int K) {
    const int H = cfg_.hidden_size;
    if (head_ == Head::Shadow) {
        target_.launch_linear(target_.lm_head_draft_, h_rows, d_logits_bf16_, K);
        const int tot = K * head_v_;
        l0_.launch(k_bf16_to_f32_, (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1,
                   d_logits_bf16_, d_logits_, tot);
    } else if (head_ == Head::TargetInt8) {
        l0_.launch(k_lmh_actq8_, (uint32_t)K, 1, 1, 256, 1, 1, h_rows, d_lm_xi8_, d_lm_sx_, H);
        l0_.launch(k_lmh_i8_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                   d_lm_xi8_, d_lm_sx_, target_.lm_head_i8_w_, target_.lm_head_i8_sc_, d_logits_,
                   d_lm_wg_val_, d_lm_wg_idx_, K, head_v_, H);
    } else {
        const float softcap = 0.0f;
        l0_.launch(k_lmh_bf16_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                   h_rows, target_.lm_head_bf16_, d_logits_, d_lm_wg_val_, d_lm_wg_idx_,
                   K, head_v_, H, softcap);
    }
}

// y[B, N] = x[B, K] W^T. INT8 path: per-row INT8 activations, then XMX i8 DPAS with exact int32 sums;
// 16 sub-groups split K >= 4096 (down_proj), 8 split the rest.
void Qwen4DFlash2Drafter::launch_proj(void* x, void* w_bf16, const Q4Linear& w_i8, void* y, int B, int N, int K) {
    if (!use_i8_) {
        target_.launch_bf16_linear(x, w_bf16, y, B, N, K);
        return;
    }
    l0_.launch(k_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, x, d_xi8_, d_xsx_, K);
    l0_.launch(k_i8_dpas_, (uint32_t)(N / 16), 1, 1, (K >= 4096) ? 256u : 128u, 1, 1,
               d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
}

void Qwen4DFlash2Drafter::propose(int anchor_tok, int anchor_pos, int K, const SamplingParams& sp,
                                  Sampler& sampler, int* draft_out, int* q_ids_out, float* q_probs_out) {
    if (K < 1 || K > cfg_.block_size - 1) df_fail("propose K out of range [1 .. block_size-1]");
    if (anchor_tok < 0 || anchor_tok >= cfg_.vocab_size) df_fail("anchor token out of vocab range");
    if (anchor_pos < 0) df_fail("negative anchor position");
    const int B = 1 + K;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int G = Hq / Hkv;
    const int qkv_n = (Hq + 2 * Hkv) * 128;
    const int conv_n = 4 * (H / cfg_.conv_group_size);
    const int causal = cfg_.is_causal ? 1 : 0;
    const float attn_scale = 1.0f / std::sqrt(128.0f);
    const int pre_side = 0, post_side = 1;
    const int max_keys = std::min(anchor_pos, cfg_.sliding_window - 1) + B;
    const int splits = std::clamp((max_keys + 127) / 128, 1, attn_splits_);

    std::memcpy(h_blk_emb_, target_.h_embed_tokens_.data() + (size_t)anchor_tok * H, (size_t)H * 2);
    l0_.h2d(d_h_, h_blk_emb_, (size_t)B * H * 2);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }

        target_.launch_bf16_linear(d_norm_, lw.attn_conv_proj, d_conv_coeff_, B, conv_n, H);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_norm_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                   B, H, cfg_.conv_group_size, pre_side);

        launch_proj(d_conv_out_, lw.qkv_proj, lw.qkv_i8, d_qkv_, B, qkv_n, H);
        l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                   d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                   anchor_pos, Hq, Hkv, cfg_.rms_norm_eps);
        l0_.launch(k_attn_split_, (uint32_t)Hkv, (uint32_t)B, (uint32_t)splits, (uint32_t)(16 * G), 1, 1,
                   d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                   anchor_pos, B, Hq, Hkv, cfg_.sliding_window, ring_cap_, causal, attn_scale);
        l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                   d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits);
        launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, B, H, Hq * 128);

        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_o_out_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                   B, H, cfg_.conv_group_size, post_side);
        l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_h_, d_conv_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);

        target_.launch_bf16_linear(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, B, conv_n, H);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_norm_, d_conv_coeff_, lw.mlp_base_kernel, d_conv_out_,
                   B, H, cfg_.conv_group_size, pre_side);
        launch_proj(d_conv_out_, lw.gate_up, lw.gate_up_i8, d_mlp_gu_, B, 2 * I, H);
        l0_.launch(k_silu_mul_, (uint32_t)((I + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, I);
        launch_proj(d_mlp_act_, lw.down, lw.down_i8, d_o_out_, B, H, I);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, d_mlp_out_,
                   B, H, cfg_.conv_group_size, post_side);
    }

    l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
               d_h_, d_mlp_out_, final_norm_w_, d_norm_, H, cfg_.rms_norm_eps);
    void* h_mask = static_cast<uint16_t*>(d_norm_) + H; // rows 1..K predict positions anchor_pos+1 .. anchor_pos+K

    const int top_k = cfg_.selector_top_k;
    enqueue_draft_logits(h_mask, K);
    l0_.launch(k_topk64_s1_, (uint32_t)((topk_chunks_ + 3) / 4), (uint32_t)K, 1, 64, 1, 1,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, head_v_, topk_chunks_);
    l0_.launch(k_topk64_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk_chunks_, top_k);

    target_.launch_bf16_linear(h_mask, sel_hidden_proj_, d_sel_hproj_, K, cfg_.selector_rank, H);
    l0_.launch(k_score_edges_, (uint32_t)K, (uint32_t)top_k, 1, 16, 1, 1,
               sel_pred_cb_, sel_succ_cb_, d_sel_hproj_, d_cand_idx_, d_cand_val_,
               d_edge_scores_, anchor_tok, top_k);

    l0_.d2h(h_cand_idx_,    d_cand_idx_,    (size_t)K * top_k * sizeof(int));
    l0_.d2h(h_edge_scores_, d_edge_scores_, (size_t)K * top_k * top_k * sizeof(float));
    l0_.sync();
    target_.imm_dirty_ = false;

    // Greedy (T=0) or sampled chain over the selector's edge scores; q = the distribution each draft was drawn from.
    int prev_idx = 0;
    float local_probs[64];
    for (int step = 0; step < K; ++step) {
        const float* row = h_edge_scores_ + ((size_t)step * top_k + prev_idx) * top_k;
        float* p_dst = q_probs_out ? (q_probs_out + (size_t)step * top_k) : local_probs;
        const int chosen = sampler.sample_small_logits(row, top_k, sp.temperature, p_dst);
        draft_out[step] = h_cand_idx_[step * top_k + chosen];
        if (q_ids_out) {
            std::memcpy(q_ids_out + (size_t)step * top_k, h_cand_idx_ + (size_t)step * top_k, (size_t)top_k * sizeof(int));
        }
        prev_idx = chosen;
    }
}

} // namespace xe2
