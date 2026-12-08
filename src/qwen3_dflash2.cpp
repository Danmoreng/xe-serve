#include "qwen3_dflash2.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace xe2 {

namespace {

struct D2Stage {
    L0Runtime& l0;
    void* ptr = nullptr;
    size_t cap = 0;
    D2Stage(L0Runtime& r, size_t bytes) : l0(r), cap(bytes) {
        ptr = l0.alloc_host(bytes, 64);
    }
    void ensure(size_t bytes) {
        if (bytes > cap) {
            cap = bytes;
            ptr = l0.alloc_host(bytes, 64);
        }
    }
};

void* upload_bf16_d2(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expect_elems) {
    const auto& ti = st.get(name);
    if (ti.dtype != "BF16") {
        throw std::runtime_error("DFlash2 expected BF16 for " + name + ", got " + ti.dtype);
    }
    size_t elems = ti.nbytes / 2;
    if (expect_elems > 0 && elems != expect_elems) {
        throw std::runtime_error("DFlash2 elem mismatch for " + name + ": got " +
                                 std::to_string(elems) + ", expected " + std::to_string(expect_elems));
    }
    void* d = l0.alloc_device(ti.nbytes, 64);
    l0.h2d(d, ti.data, ti.nbytes);
    l0.sync();
    return d;
}

Q3PackedLinear load_fused_d2(L0Runtime& l0, const SafetensorsStore& st, D2Stage& stage,
                             const std::vector<std::string>& names, int had_block, int expect_K, int expect_N) {
    int total_n = 0;
    int K = -1;
    std::vector<const TensorView*> qis, uis, dis;
    for (const auto& name : names) {
        const auto& qi = st.get(name + ".q_pack");
        const auto& ui = st.get(name + ".u_pack");
        const auto& di = st.get(name + ".d_row");
        if (qi.dtype != "I32" || ui.dtype != "I16" || di.dtype != "F32") {
            throw std::runtime_error("DFlash2 bad XeBit4 dtypes on " + name);
        }
        int pk = (int)qi.shape[0] * 8;
        int pn = (int)qi.shape[1];
        if (K < 0) K = pk;
        else if (K != pk) throw std::runtime_error("DFlash2 K mismatch on " + name);
        if ((int)ui.shape[0] != K / 64 || (int)ui.shape[1] != pn || (int)di.shape[0] != pn) {
            throw std::runtime_error("DFlash2 shape mismatch on " + name);
        }
        total_n += pn;
        qis.push_back(&qi);
        uis.push_back(&ui);
        dis.push_back(&di);
    }
    if (K != expect_K || total_n != expect_N) {
        throw std::runtime_error("DFlash2 fused shape mismatch on " + names[0] +
                                 ": got (" + std::to_string(K) + "," + std::to_string(total_n) +
                                 "), expected (" + std::to_string(expect_K) + "," + std::to_string(expect_N) + ")");
    }
    Q3PackedLinear out;
    out.K = K;
    out.N = total_n;
    out.had_block = had_block;
    out.bits = 4;

    int q_rows = K / 8;
    int u_rows = K / 64;
    size_t q_bytes = (size_t)q_rows * total_n * sizeof(int32_t);
    size_t u_bytes = (size_t)u_rows * total_n * sizeof(int16_t);
    size_t d_bytes = (size_t)total_n * sizeof(float);

    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);
    out.bias_corr = nullptr;

    stage.ensure(q_bytes);
    auto* hq = static_cast<int32_t*>(stage.ptr);
    int n_off = 0;
    for (size_t m = 0; m < qis.size(); ++m) {
        int pn = (int)qis[m]->shape[1];
        const auto* src = reinterpret_cast<const int32_t*>(qis[m]->data);
        for (int r = 0; r < q_rows; ++r) {
            std::memcpy(hq + (size_t)r * total_n + n_off, src + (size_t)r * pn, (size_t)pn * 4);
        }
        n_off += pn;
    }
    l0.h2d(out.q_pack, hq, q_bytes);
    l0.sync();

    stage.ensure(u_bytes);
    auto* hu = static_cast<int16_t*>(stage.ptr);
    n_off = 0;
    for (size_t m = 0; m < uis.size(); ++m) {
        int pn = (int)uis[m]->shape[1];
        const auto* src = reinterpret_cast<const int16_t*>(uis[m]->data);
        for (int r = 0; r < u_rows; ++r) {
            std::memcpy(hu + (size_t)r * total_n + n_off, src + (size_t)r * pn, (size_t)pn * 2);
        }
        n_off += pn;
    }
    l0.h2d(out.u_pack, hu, u_bytes);
    l0.sync();

    stage.ensure(d_bytes);
    auto* hd = static_cast<float*>(stage.ptr);
    n_off = 0;
    for (size_t m = 0; m < dis.size(); ++m) {
        int pn = (int)dis[m]->shape[0];
        std::memcpy(hd + n_off, dis[m]->data, (size_t)pn * sizeof(float));
        n_off += pn;
    }
    l0.h2d(out.d_row, hd, d_bytes);
    l0.sync();

    return out;
}

} // namespace

Qwen3DFlash2Drafter::Qwen3DFlash2Drafter(Qwen3HybridEngine& target,
                                         const std::string& kernel_dir,
                                         const std::string& draft_dir,
                                         const std::string& c_lmhead_path)
    : target_(target), l0_(target.l0_) {
    auto t0 = std::chrono::steady_clock::now();
    load_kernels(kernel_dir);
    load_config_and_weights(draft_dir, c_lmhead_path);
    alloc_scratch();
    reset_state();
    // Enable target tap capture at the exact 0-based post-layer IDs (ADR-007ADR-007 B1!)
    target_.enable_aux_taps(cfg_.target_layer_ids);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[dflash2] Loaded %d draft layers (H=%d, I=%d, B=%d, top_k=%d, window=%d, c_lmhead=%s) in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.num_layers, cfg_.hidden_size, cfg_.intermediate_size,
                cfg_.block_size, cfg_.selector_top_k, cfg_.sliding_window,
                has_c_lmhead_ ? std::to_string(c_lmhead_.N).c_str() : "shared-target",
                ms, l0_.alloc_device_bytes_ / 1073741824.0);
}

void Qwen3DFlash2Drafter::load_kernels(const std::string& kernel_dir) {
    mod_df2_ = l0_.load_module(kernel_dir, "qwen3_dflash2",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    k_rmsnorm_     = l0_.get_kernel(mod_df2_, "dflash2_rmsnorm_plain_bf16");
    k_add_rmsnorm_ = l0_.get_kernel(mod_df2_, "dflash2_add_rmsnorm_plain_bf16");
    k_embed_blk_   = l0_.get_kernel(mod_df2_, "dflash2_embed_block_bf16");
    k_gconv_       = l0_.get_kernel(mod_df2_, "dflash2_grouped_conv_bf16");
    k_ctx_kv_      = l0_.get_kernel(mod_df2_, "dflash2_ctx_kv_norm_rope_store_bf16");
    k_qkv_rope_    = l0_.get_kernel(mod_df2_, "dflash2_qkv_norm_rope_bf16");
    k_blk_attn_    = l0_.get_kernel(mod_df2_, "dflash2_block_attn_bf16");
    k_bf16_m64_    = l0_.get_kernel(mod_df2_, "dflash2_bf16_xmx_m64_bf16");
    k_score_edges_ = l0_.get_kernel(mod_df2_, "dflash2_score_all_edges_f32");
    k_bf16_to_f32_ = l0_.get_kernel(mod_df2_, "dflash2_bf16_to_f32");
    k_remap_ids_   = l0_.get_kernel(mod_df2_, "dflash2_remap_ids");
}

void Qwen3DFlash2Drafter::load_config_and_weights(const std::string& draft_dir,
                                                  const std::string& c_lmhead_path) {
    std::ifstream ifs(draft_dir + "/config.json");
    if (!ifs) throw std::runtime_error("DFlash2: cannot open " + draft_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);

    bool is_df2 = false;
    if (root.has("architectures") && root.at("architectures").type == JsonVal::Array) {
        for (const auto& a : root.at("architectures").arr) {
            if (a.as_str() == "DFlash2DraftModel") is_df2 = true;
        }
    }
    if (!is_df2) {
        throw std::runtime_error("DFlash2: checkpoint architecture is not DFlash2DraftModel (refusing to guess)");
    }

    cfg_.hidden_size       = (int)root.at("hidden_size").as_int();
    cfg_.intermediate_size = (int)root.at("intermediate_size").as_int();
    cfg_.num_layers        = (int)root.at("num_hidden_layers").as_int();
    cfg_.num_heads         = (int)root.at("num_attention_heads").as_int();
    cfg_.num_kv_heads      = (int)root.at("num_key_value_heads").as_int();
    cfg_.head_dim          = (int)root.at("head_dim").as_int();
    cfg_.vocab_size        = (int)root.at("vocab_size").as_int();
    cfg_.num_target_layers = root.has("num_target_layers") ? (int)root.at("num_target_layers").as_int() : target_.cfg_.num_layers;
    cfg_.sliding_window    = root.has("sliding_window") ? (int)root.at("sliding_window").as_int() : 2048;
    cfg_.rms_norm_eps      = (float)root.at("rms_norm_eps").as_double(1e-6);
    if (root.has("rope_parameters") && root.at("rope_parameters").has("rope_theta")) {
        cfg_.rope_theta = root.at("rope_parameters").at("rope_theta").as_double();
    } else if (root.has("rope_theta")) {
        cfg_.rope_theta = root.at("rope_theta").as_double();
    } else {
        throw std::runtime_error("DFlash2: missing required rope_theta / rope_parameters.rope_theta in config.json (fail-closed DNR-014)");
    }

    const auto& dc = root.at("dflash_config");
    cfg_.block_size            = (int)dc.at("block_size").as_int();
    cfg_.mask_token_id         = (int)dc.at("mask_token_id").as_int();
    cfg_.conv_group_size       = (int)dc.at("conv_group_size").as_int();
    cfg_.conv_kernel_size      = (int)dc.at("conv_kernel_size").as_int();
    cfg_.selector_rank         = (int)dc.at("selector_rank").as_int();
    cfg_.selector_top_k        = (int)dc.at("selector_top_k").as_int();
    cfg_.input_embedding_scale = dc.has("input_embedding_scale") ? (float)dc.at("input_embedding_scale").as_double(1.0) : 1.0f;
    for (const auto& v : dc.at("target_layer_ids").arr) {
        cfg_.target_layer_ids.push_back((int)v.as_int());
    }

    if (cfg_.hidden_size != target_.cfg_.hidden_size)
        throw std::runtime_error("DFlash2 mismatch: hidden_size != target hidden_size");
    if (cfg_.vocab_size != target_.cfg_.vocab_size)
        throw std::runtime_error("DFlash2 mismatch: vocab_size != target vocab_size");
    if (cfg_.num_target_layers != target_.cfg_.num_layers)
        throw std::runtime_error("DFlash2 mismatch: num_target_layers != target num_layers");
    if (cfg_.head_dim != 128)
        throw std::runtime_error("DFlash2: only head_dim=128 is supported");
    if (cfg_.conv_kernel_size != 2)
        throw std::runtime_error("DFlash2: only conv_kernel_size=2 is supported");
    if (cfg_.conv_group_size <= 0 || (cfg_.hidden_size % cfg_.conv_group_size != 0))
        throw std::runtime_error("DFlash2: conv_group_size must be > 0 and divide hidden_size");
    if (cfg_.selector_rank != 256)
        throw std::runtime_error("DFlash2: only selector_rank=256 is supported");
    if (cfg_.selector_top_k < 1 || cfg_.selector_top_k > 64)
        throw std::runtime_error("DFlash2: selector_top_k out of [1..64]");
    if (cfg_.block_size < 2 || cfg_.block_size > 8)
        throw std::runtime_error("DFlash2: block_size out of [2..8]");
    if (cfg_.mask_token_id < 0 || cfg_.mask_token_id >= cfg_.vocab_size)
        throw std::runtime_error("DFlash2: mask_token_id out of vocab range");

    if (!root.has("quantization_config")) {
        throw std::runtime_error("DFlash2: missing quantization_config (expected XeBit4 hf_int4_g16)");
    }
    const auto& qc = root.at("quantization_config");
    if (!qc.has("layout") || qc.at("layout").as_str() != "xe2_dpas_native_v1" ||
        !qc.has("group_size") || qc.at("group_size").as_int() != 16) {
        throw std::runtime_error("DFlash2: unsupported quantization layout (expected xe2_dpas_native_v1, group_size=16)");
    }
    if (!qc.has("had_seed")) {
        throw std::runtime_error("DFlash2: missing required quantization_config.had_seed (fail-closed DNR-014)");
    }
    cfg_.had_seed = (uint64_t)qc.at("had_seed").as_int();
    if (cfg_.had_seed != target_.cfg_.had_seed) {
        throw std::runtime_error("DFlash2: had_seed != target had_seed");
    }

    for (int K : {cfg_.hidden_size, cfg_.num_heads * cfg_.head_dim, cfg_.intermediate_size}) {
        if (!target_.signs_by_k_.count(K)) {
            auto signs = make_hadamard_signs(K, cfg_.had_seed, "", false);
            void* d_s = l0_.alloc_device(signs.size(), 64);
            l0_.h2d(d_s, signs.data(), signs.size());
            l0_.sync();
            target_.signs_by_k_[K] = d_s;
        }
    }

    ring_cap_ = std::max(2048, cfg_.sliding_window);

    {
        std::vector<float> inv_f(64);
        for (int i = 0; i < 64; ++i) {
            inv_f[i] = 1.0f / std::pow((float)cfg_.rope_theta, (float)(2 * i) / 128.0f);
        }
        d_inv_freq_ = l0_.alloc_device(64 * sizeof(float), 64);
        l0_.h2d(d_inv_freq_, inv_f.data(), 64 * sizeof(float));
        l0_.sync();
    }

    SafetensorsStore st;
    st.open_dir(draft_dir);

    const size_t H = (size_t)cfg_.hidden_size;
    const size_t V = (size_t)cfg_.vocab_size;
    const size_t n_taps = cfg_.target_layer_ids.size();

    fc_weight_       = upload_bf16_d2(l0_, st, "fc.weight", H * n_taps * H);
    hidden_norm_w_   = upload_bf16_d2(l0_, st, "hidden_norm.weight", H);
    final_norm_w_    = upload_bf16_d2(l0_, st, "norm.weight", H);
    sel_hidden_proj_ = upload_bf16_d2(l0_, st, "candidate_selector.hidden_projection.weight", (size_t)cfg_.selector_rank * H);
    sel_pred_cb_     = upload_bf16_d2(l0_, st, "candidate_selector.predecessor_codebook", V * (size_t)cfg_.selector_rank);
    sel_succ_cb_     = upload_bf16_d2(l0_, st, "candidate_selector.successor_codebook", V * (size_t)cfg_.selector_rank);

    D2Stage stage(l0_, 64ULL * 1024 * 1024);
    int G = cfg_.hidden_size / cfg_.conv_group_size;
    int conv_proj_n = 2 * cfg_.conv_kernel_size * G;
    int q_dim = cfg_.num_heads * cfg_.head_dim;
    int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        std::string lp = "layers." + std::to_string(l);
        lw.input_layernorm          = upload_bf16_d2(l0_, st, lp + ".input_layernorm.weight", H);
        lw.post_attention_layernorm = upload_bf16_d2(l0_, st, lp + ".post_attention_layernorm.weight", H);
        lw.q_norm                   = upload_bf16_d2(l0_, st, lp + ".self_attn.q_norm.weight", 128);
        lw.k_norm                   = upload_bf16_d2(l0_, st, lp + ".self_attn.k_norm.weight", 128);
        lw.attn_base_kernel         = upload_bf16_d2(l0_, st, lp + ".attention_conv.base_kernel", 4 * H);
        lw.mlp_base_kernel          = upload_bf16_d2(l0_, st, lp + ".mlp_conv.base_kernel", 4 * H);

        lw.attn_conv_proj = load_fused_d2(l0_, st, stage, {lp + ".attention_conv.kernel_projection"}, 128, cfg_.hidden_size, conv_proj_n);
        lw.mlp_conv_proj  = load_fused_d2(l0_, st, stage, {lp + ".mlp_conv.kernel_projection"}, 128, cfg_.hidden_size, conv_proj_n);
        lw.qkv_proj       = load_fused_d2(l0_, st, stage, {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"}, 128, cfg_.hidden_size, q_dim + 2 * kv_dim);
        lw.kv_proj_ctx    = load_fused_d2(l0_, st, stage, {lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"}, 128, cfg_.hidden_size, 2 * kv_dim);
        lw.o_proj         = load_fused_d2(l0_, st, stage, {lp + ".self_attn.o_proj"}, 128, q_dim, cfg_.hidden_size);
        lw.mlp_gate_up    = load_fused_d2(l0_, st, stage, {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, 128, cfg_.hidden_size, 2 * cfg_.intermediate_size);
        lw.mlp_down       = load_fused_d2(l0_, st, stage, {lp + ".mlp.down_proj"}, 128, cfg_.intermediate_size, cfg_.hidden_size);

        size_t kv_bytes = (size_t)ring_cap_ * cfg_.num_kv_heads * 128 * 2;
        lw.k_cache = l0_.alloc_device(kv_bytes, 64);
        lw.v_cache = l0_.alloc_device(kv_bytes, 64);
    }

    if (!c_lmhead_path.empty()) {
        SafetensorsStore cst;
        cst.open_file(c_lmhead_path);
        const auto& id_ti = cst.get("lm_head.id_map");
        if (id_ti.dtype != "I64" || id_ti.shape.size() != 1) {
            throw std::runtime_error("DFlash2 C-INT4 lm_head: unexpected lm_head.id_map dtype/shape");
        }
        int vc = (int)id_ti.shape[0];
        const auto* id64 = reinterpret_cast<const int64_t*>(id_ti.data);
        std::vector<int32_t> id32(vc);
        std::vector<uint8_t> seen((size_t)cfg_.vocab_size, 0);
        for (int i = 0; i < vc; ++i) {
            if (id64[i] < 0 || id64[i] >= cfg_.vocab_size) {
                throw std::runtime_error("DFlash2 C-INT4 lm_head: id_map entry out of target vocab range");
            }
            if (seen[(size_t)id64[i]]) {
                throw std::runtime_error("DFlash2 C-INT4 lm_head: duplicate token ID in id_map (fail-closed DNR-014)");
            }
            seen[(size_t)id64[i]] = 1;
            id32[i] = (int32_t)id64[i];
        }
        d_c_id_map_ = l0_.alloc_device((size_t)vc * sizeof(int32_t), 64);
        l0_.h2d(d_c_id_map_, id32.data(), (size_t)vc * sizeof(int32_t));
        l0_.sync();
        c_lmhead_ = load_fused_d2(l0_, cst, stage, {"lm_head"}, 128, cfg_.hidden_size, vc);
        has_c_lmhead_ = true;
    } else if (target_.vocab_.count < target_.cfg_.vocab_size) {
        throw std::runtime_error(
            "Fail-closed: Qwen3DFlash2Drafter without --dflash2-lmhead requires an unsharded target lm_head "
            "(pass --dflash2-lmhead or --bf16-lmh under --tp > 1)");
    }
}

void Qwen3DFlash2Drafter::alloc_scratch() {
    // ingest_context() never processes more than ring_cap_ rows; the draft block itself needs up to 16 act-quant rows.
    size_t max_ctx = (size_t)std::clamp(target_.max_batch_, 16, ring_cap_);
    size_t H = (size_t)cfg_.hidden_size;
    size_t I = (size_t)cfg_.intermediate_size;
    size_t kv_dim = (size_t)cfg_.num_kv_heads * 128;
    size_t q_dim  = (size_t)cfg_.num_heads * 128;
    size_t conv_n = (size_t)(2 * cfg_.conv_kernel_size * (cfg_.hidden_size / cfg_.conv_group_size));
    size_t max_k  = std::max({H, I, q_dim});

    d_fc_out_      = l0_.alloc_device(max_ctx * H * 2, 64);
    d_ctx_norm_    = l0_.alloc_device(max_ctx * H * 2, 64);
    d_ctx_kv_      = l0_.alloc_device(max_ctx * 2 * kv_dim * 2, 64);
    d_h_           = l0_.alloc_device(8 * H * 2, 64);
    d_norm_        = l0_.alloc_device(8 * H * 2, 64);
    d_conv_coeff_  = l0_.alloc_device(8 * conv_n * 2, 64);
    d_conv_out_    = l0_.alloc_device(8 * H * 2, 64);
    d_qkv_         = l0_.alloc_device(8 * (q_dim + 2 * kv_dim) * 2, 64);
    d_q_           = l0_.alloc_device(8 * q_dim * 2, 64);
    d_kb_          = l0_.alloc_device(8 * kv_dim * 2, 64);
    d_vb_          = l0_.alloc_device(8 * kv_dim * 2, 64);
    d_attn_out_    = l0_.alloc_device(8 * q_dim * 2, 64);
    d_o_out_       = l0_.alloc_device(8 * H * 2, 64);
    d_mlp_gu_      = l0_.alloc_device(8 * 2 * I * 2, 64);
    d_mlp_act_     = l0_.alloc_device(8 * I * 2, 64);
    d_mlp_out_     = l0_.alloc_device(8 * H * 2, 64);

    size_t v_eff = has_c_lmhead_ ? (size_t)c_lmhead_.N : (size_t)target_.vocab_.count;
    if (has_c_lmhead_) {
        d_c_logits_bf16_ = l0_.alloc_device(8 * v_eff * 2, 64);
    }
    d_unary_logits_  = l0_.alloc_device(8 * v_eff * sizeof(float), 64);
    d_topk_part_val_ = l0_.alloc_device(8ULL * 128 * cfg_.selector_top_k * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device(8ULL * 128 * cfg_.selector_top_k * sizeof(int), 64);
    d_cand_val_      = l0_.alloc_device(8ULL * cfg_.selector_top_k * sizeof(float), 64);
    d_cand_idx_      = l0_.alloc_device(8ULL * cfg_.selector_top_k * sizeof(int), 64);
    d_sel_hproj_     = l0_.alloc_device(8ULL * cfg_.selector_rank * 2, 64);
    d_edge_scores_   = l0_.alloc_device(8ULL * cfg_.selector_top_k * cfg_.selector_top_k * sizeof(float), 64);
    d_xi8_           = l0_.alloc_device(max_ctx * max_k, 64);
    d_sx_            = l0_.alloc_device(max_ctx * sizeof(float), 64);

    h_cand_idx_    = static_cast<int*>(l0_.alloc_host(8ULL * cfg_.selector_top_k * sizeof(int), 64));
    h_edge_scores_ = static_cast<float*>(l0_.alloc_host(8ULL * cfg_.selector_top_k * cfg_.selector_top_k * sizeof(float), 64));
}

void Qwen3DFlash2Drafter::reset_state() {
    size_t kv_bytes = (size_t)ring_cap_ * cfg_.num_kv_heads * 128 * 2;
    for (auto& lw : layers_) {
        l0_.memset_zero(lw.k_cache, kv_bytes);
        l0_.memset_zero(lw.v_cache, kv_bytes);
    }
    l0_.sync();
}

void Qwen3DFlash2Drafter::launch_draft_linear(const Q3PackedLinear& lin, void* x, void* out, int M) {
    void* signs = target_.signs_by_k_.at(lin.K);
    l0_.launch(target_.k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1,
               x, signs, d_xi8_, d_sx_, lin.K);
    int dump0 = 0;
    if (M <= 8) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        l0_.launch(target_.k_dpas_m8_sk4_128_, gx, 1, 1, 128, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, target_.d_ci32_dummy_, M, lin.N, lin.K, dump0);
    } else if (M <= 16) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        l0_.launch(target_.k_dpas_m16_sk4_128_, gx, 1, 1, 128, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, target_.d_ci32_dummy_, M, lin.N, lin.K, dump0);
    } else if (M <= 32) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        l0_.launch(target_.k_dpas_m32_sk4_, gx, 1, 1, 128, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, target_.d_ci32_dummy_, M, lin.N, lin.K, dump0);
    } else if (M <= 64) {
        uint32_t gx = (uint32_t)((lin.N + 255) / 256);
        l0_.launch(target_.k_dpas_m64_, gx, 1, 1, 256, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, target_.d_ci32_dummy_, M, lin.N, lin.K, dump0);
    } else {
        int wg_n = (lin.N <= 5120) ? 8 : 16;
        ze_kernel_handle_t k = (lin.N <= 5120) ? target_.k_dpas_m128_wg8_ : target_.k_dpas_m128_;
        uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
        uint32_t gy = (uint32_t)((M + 127) / 128);
        l0_.launch(k, gx, gy, 1, (uint32_t)(wg_n * 16), 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, target_.d_ci32_dummy_, M, lin.N, lin.K, dump0);
    }
}

void Qwen3DFlash2Drafter::ingest_context(int pos0, int n_ctx) {
    if (n_ctx <= 0) return;
    const int H = cfg_.hidden_size;
    const int fc_K = (int)cfg_.target_layer_ids.size() * H;
    // The context KV is a ring of ring_cap_ positions. A longer chunk would write a slot twice in one launch (a race),
    // and only the last ring_cap_ rows can be attended to anyway.
    const int skip = std::max(0, n_ctx - ring_cap_);
    pos0 += skip;
    n_ctx -= skip;
    void* taps = static_cast<uint16_t*>(target_.d_aux_taps_) + (size_t)skip * fc_K;

    uint32_t gx = (uint32_t)((H + 63) / 64);
    uint32_t gy = (uint32_t)((n_ctx + 63) / 64);
    l0_.launch(k_bf16_m64_, gx, gy, 1, 64, 1, 1,
               taps, fc_weight_, d_fc_out_, n_ctx, H, fc_K);

    l0_.launch(k_rmsnorm_, (uint32_t)n_ctx, 1, 1, 256, 1, 1,
               d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, cfg_.rms_norm_eps);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        launch_draft_linear(lw.kv_proj_ctx, d_ctx_norm_, d_ctx_kv_, n_ctx);
        l0_.launch(k_ctx_kv_, (uint32_t)cfg_.num_kv_heads, (uint32_t)n_ctx, 1, 64, 1, 1,
                   d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                   pos0, cfg_.num_kv_heads, ring_cap_, cfg_.rms_norm_eps);
    }
    target_.imm_dirty_ = true;
}

void Qwen3DFlash2Drafter::propose(int anchor_tok, int anchor_pos, int K,
                                  const SamplingParams& sp, Sampler& sampler,
                                  int* draft_out, int* q_ids_out, float* q_probs_out) {
    if (K < 1 || K > cfg_.block_size - 1) {
        throw std::runtime_error("DFlash2::propose K out of range [1 .. block_size-1]");
    }
    const int B = 1 + K;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const float attn_scale = 1.0f / std::sqrt(128.0f);
    const int pre_side = 0, post_side = 1;

    l0_.launch(k_embed_blk_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
               target_.embed_tokens_, d_h_, anchor_tok, cfg_.mask_token_id, H, cfg_.input_embedding_scale);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }

        launch_draft_linear(lw.attn_conv_proj, d_norm_, d_conv_coeff_, B);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_norm_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                   B, H, cfg_.conv_group_size, pre_side);

        launch_draft_linear(lw.qkv_proj, d_conv_out_, d_qkv_, B);
        l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                   d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                   anchor_pos, Hq, Hkv, cfg_.rms_norm_eps);
        l0_.launch(k_blk_attn_, (uint32_t)Hkv, (uint32_t)B, 1, 64, 1, 1,
                   d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_out_,
                   anchor_pos, B, Hq, Hkv, cfg_.sliding_window, ring_cap_, attn_scale);
        launch_draft_linear(lw.o_proj, d_attn_out_, d_o_out_, B);

        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_o_out_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                   B, H, cfg_.conv_group_size, post_side);
        l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_h_, d_conv_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);

        launch_draft_linear(lw.mlp_conv_proj, d_norm_, d_conv_coeff_, B);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_norm_, d_conv_coeff_, lw.mlp_base_kernel, d_conv_out_,
                   B, H, cfg_.conv_group_size, pre_side);
        launch_draft_linear(lw.mlp_gate_up, d_conv_out_, d_mlp_gu_, B);
        l0_.launch(target_.k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)B, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, I);
        launch_draft_linear(lw.mlp_down, d_mlp_act_, d_o_out_, B);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, d_mlp_out_,
                   B, H, cfg_.conv_group_size, post_side);
    }

    l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
               d_h_, d_mlp_out_, final_norm_w_, d_norm_, H, cfg_.rms_norm_eps);
    void* h_mask = static_cast<uint16_t*>(d_norm_) + H;

    const int top_k = cfg_.selector_top_k;
    const int num_wg = 128;
    int v_eff = cfg_.vocab_size;
    if (has_c_lmhead_) {
        v_eff = c_lmhead_.N;
        launch_draft_linear(c_lmhead_, h_mask, d_c_logits_bf16_, K);
        int tot = K * v_eff;
        l0_.launch(k_bf16_to_f32_, (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1,
                   d_c_logits_bf16_, d_unary_logits_, tot);
    } else if (target_.shard_.size == 1) {
        target_.project_head(h_mask, d_unary_logits_, K);
    }
    if (!has_c_lmhead_ && target_.shard_.size > 1) {
        target_.draft_candidates(h_mask, d_unary_logits_, K, top_k, d_cand_val_, d_cand_idx_);
    } else {
        l0_.launch(target_.k_topk_s1_, (uint32_t)num_wg, (uint32_t)K, 1, 256, 1, 1,
                   d_unary_logits_, d_topk_part_val_, d_topk_part_idx_, v_eff, top_k, num_wg);
        int n_cand = num_wg * top_k;
        l0_.launch(target_.k_topk_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_,
                   n_cand, top_k, v_eff);
    }
    if (has_c_lmhead_) {
        int nk = K * top_k;
        l0_.launch(k_remap_ids_, (uint32_t)((nk + 255) / 256), 1, 1, 256, 1, 1,
                   d_cand_idx_, d_c_id_map_, nk);
    }

    l0_.launch(k_bf16_m64_, (uint32_t)((cfg_.selector_rank + 63) / 64), 1, 1, 64, 1, 1,
               h_mask, sel_hidden_proj_, d_sel_hproj_, K, cfg_.selector_rank, H);
    l0_.launch(k_score_edges_, (uint32_t)K, (uint32_t)top_k, 1, 16, 1, 1,
               sel_pred_cb_, sel_succ_cb_, d_sel_hproj_, d_cand_idx_, d_cand_val_,
               d_edge_scores_, anchor_tok, top_k);

    l0_.d2h(h_cand_idx_,    d_cand_idx_,    (size_t)K * top_k * sizeof(int));
    l0_.d2h(h_edge_scores_, d_edge_scores_, (size_t)K * top_k * top_k * sizeof(float));
    l0_.sync();
    target_.imm_dirty_ = false;

    int prev_idx = 0;
    float local_probs[64];
    for (int step = 0; step < K; ++step) {
        const float* row = h_edge_scores_ + ((size_t)step * top_k + prev_idx) * top_k;
        float* p_dst = q_probs_out ? (q_probs_out + step * top_k) : local_probs;
        int chosen = sampler.sample_small_logits(row, top_k, sp.temperature, p_dst);
        draft_out[step] = h_cand_idx_[step * top_k + chosen];
        if (q_ids_out) {
            std::memcpy(q_ids_out + step * top_k, h_cand_idx_ + step * top_k, (size_t)top_k * sizeof(int));
        }
        prev_idx = chosen;
    }
}

} // namespace xe2
