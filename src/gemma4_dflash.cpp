// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "gemma4_dflash.hpp"
#include "env_num.hpp"
#include "draft_head_blocks.hpp"
#include "env_num.hpp"
#include "int8_vnni_upload.hpp"
#include "json_mini.hpp"
#include "safetensors.hpp"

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

[[noreturn]] void g4df_fail(const std::string& why) {
    throw std::runtime_error("DFlash (Gemma-4): " + why + " (fail-closed)");
}

const TensorView& expect_bf16(const SafetensorsStore& st, const std::string& name, const std::vector<int64_t>& shape) {
    if (!st.has(name)) g4df_fail("missing tensor " + name);
    const auto& ti = st.get(name);
    if (ti.dtype != "BF16") g4df_fail(name + " is " + ti.dtype + ", expected BF16");
    if (ti.shape != shape) {
        std::string got, want;
        for (auto d : ti.shape) got += std::to_string(d) + ",";
        for (auto d : shape) want += std::to_string(d) + ",";
        g4df_fail(name + " has shape [" + got + "], expected [" + want + "]");
    }
    return ti;
}

void* upload_bf16(L0Runtime& l0, const TensorView& tv) {
    void* d = l0.alloc_device(tv.nbytes, 64);
    l0.h2d(d, tv.data, tv.nbytes);
    return d;
}

// Row-wise INT8 VNNI of BF16 tensors [rows_i, K] concatenated along dim 0.
core::XeLinear int8_rows(L0Runtime& l0, const std::vector<const TensorView*>& parts, int64_t K) {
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

float bf16_round(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&f, &u, 4);
    return f;
}

bool g4df_env_switch(const char* name) { return env_01(name, false); }

} // namespace

Gemma4DFlashDrafter::~Gemma4DFlashDrafter() {
    for (auto& cl : graph_ingest_) {
        if (cl) { l0_.destroy_recorded(cl); cl = nullptr; }
    }
    for (auto& kv : graph_propose_) {
        if (kv.second) { l0_.destroy_recorded(kv.second); kv.second = nullptr; }
    }
    graph_propose_.clear();
}

Gemma4DFlashDrafter::Gemma4DFlashDrafter(Gemma4Engine& target, const std::string& kernel_dir,
                                         const std::string& draft_dir)
    : target_(target), l0_(target.l0_) {
    auto t0 = std::chrono::steady_clock::now();
    if (target_.cfg_.enable_moe) {
        g4df_fail("the drafter needs a dense Gemma-4 target (got " + gemma4_model_label(target_.cfg_) + ")");
    }
    load_config(draft_dir);
    const DspineEnv ds_env = dspine_env();
    b16_ = ds_env.b16;
    kv_i8_ = ds_env.kv_i8;
    m16_proj_ = dspine_m16_proj_enabled();
    use_graph_ = !g4df_env_switch("XE_DFLASH_NO_GRAPH") && !g4df_env_switch("XE_NO_GRAPH");
    if (const char* e = std::getenv("XE_G4DF_NO_XMX_ATTN")) {
        const std::string v(e);
        if (v.empty() || v == "0") use_xmx_attn_ = true;
        else if (v == "1") use_xmx_attn_ = false;
        else g4df_fail("XE_G4DF_NO_XMX_ATTN must be 0 or 1 (got '" + v + "')");
    }
    if (kv_i8_ && !use_xmx_attn_) {
        g4df_fail("XE_DF_KV_INT8=1 requires XMX block attention (cannot combine with XE_G4DF_NO_XMX_ATTN=1)");
    }
    if (const char* e = std::getenv("XE_G4DF_BLOCK")) {
        const std::string v(e);
        const bool digits = !v.empty() && v.size() <= 2 && std::all_of(v.begin(), v.end(), [](char c) { return c >= '0' && c <= '9'; });
        draft_block_ = digits ? std::stoi(v) : -1;
        if (draft_block_ != 0 && (draft_block_ < 2 || draft_block_ > std::min(kMaxBlock, cfg_.block_size))) {
            g4df_fail("XE_G4DF_BLOCK must be 0 (anchor + K) or 2.." + std::to_string(std::min(kMaxBlock, cfg_.block_size)));
        }
    }
    if (b16_) {
        // The draft head reads rows 1..K <= 7 (8-row target verify); the rest of the block only shapes attention.
        const int full = std::min(kMaxBlock, cfg_.block_size);
        if (draft_block_ != 0 && draft_block_ != full) {
            g4df_fail("XE_DF_B16=1 drafts the full " + std::to_string(full) + "-row block, XE_G4DF_BLOCK=" +
                      std::to_string(draft_block_) + " asks for another");
        }
        draft_block_ = full;
    }
    compact_v_ = (int)env_int("XE_G4DF_COMPACT_V", 0, 0, cfg_.vocab_size);
    if (compact_v_ != 0 && (compact_v_ < kHeadBlockRows || compact_v_ % kHeadBlockRows != 0)) {
        g4df_fail("XE_G4DF_COMPACT_V must be 0 or a multiple of 16 in [16, " + std::to_string(cfg_.vocab_size) +
                  "] (got " + std::to_string(compact_v_) + ")");
    }
    if (compact_v_ != 0 && cfg_.hidden_size % 64 != 0) g4df_fail("XE_G4DF_COMPACT_V needs hidden_size % 64 == 0");
    load_kernels(kernel_dir);
    const size_t vram_before = l0_.alloc_device_bytes_;
    load_weights(draft_dir);
    alloc_scratch();
    if (compact_v_ != 0) build_compact_head();
    target_.enable_dflash_taps(cfg_.target_layer_ids);
    {
        // Attach DFlash context K/V (and INT8 scale) planes to the target's Tier-2 COW prefix cache so
        // multi-turn hits restore both target and drafter state atomically with checksum verification.
        std::vector<Gemma4T2OwnerLayout> d_owners;
        std::vector<std::array<void*, kGemma4T2Planes>> d_planes;
        d_owners.reserve(layers_.size());
        d_planes.reserve(layers_.size());
        for (int dl = 0; dl < cfg_.num_layers; ++dl) {
            const auto& lw = layers_[(size_t)dl];
            Gemma4T2OwnerLayout o;
            o.layer = (uint32_t)(target_.cfg_.num_layers + dl);
            if (cfg_.is_sliding[(size_t)dl] && lw.ring_cap > lw.window) {
                o.ring_cap = (uint32_t)lw.ring_cap;
                o.window = (uint32_t)lw.window;
                o.cap = (uint32_t)lw.ring_cap;
            } else {
                o.ring_cap = 0;
                o.window = 0;
                o.cap = (uint32_t)lw.ring_cap;
            }
            const uint32_t elem_bytes = kv_i8_ ? 1u : 2u;
            const uint32_t kv_row = (uint32_t)cfg_.num_kv_heads * (uint32_t)cfg_.head_dim * elem_bytes;
            const uint32_t sc_row = kv_i8_ ? (uint32_t)cfg_.num_kv_heads * 4u : 0u;
            o.row_bytes = {kv_row, kv_row, sc_row, sc_row};
            d_owners.push_back(o);
            d_planes.push_back({lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale});
        }
        std::ifstream dfs(draft_dir + "/config.json");
        std::string dcfg_txt((std::istreambuf_iterator<char>(dfs)), std::istreambuf_iterator<char>());
        dcfg_txt += kv_i8_ ? "|kv=i8" : "|kv=bf16";
        const uint64_t dfp = gemma4_t2_checksum(reinterpret_cast<const uint8_t*>(dcfg_txt.data()), dcfg_txt.size());
        target_.attach_t2_drafter_owners(d_owners, d_planes, dfp);
    }

    std::string taps, kinds;
    for (int L : cfg_.target_layer_ids) taps += (taps.empty() ? "" : ",") + std::to_string(L);
    for (const auto& lw : layers_) {
        kinds += (kinds.empty() ? "" : ",") + std::string(lw.causal ? "c" : "n") +
                 (lw.window > cfg_.sliding_window ? "full" : std::to_string(lw.window));
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[dflash-g4] %d layers (H=%d I=%d Hq=%d Hkv=%d block=%d mask=%d attn=[%s]) taps=[%s] (output of layer L) "
                "emb_scale=%.4f softcap=%.1f draft_block=%s proj=int8-vnni head=%s replay=%s in %.1f ms | drafter VRAM %.2f GiB\n",
                cfg_.num_layers, cfg_.hidden_size, cfg_.intermediate_size, cfg_.num_heads, cfg_.num_kv_heads,
                cfg_.block_size, cfg_.mask_token_id, kinds.c_str(), taps.c_str(), cfg_.input_embedding_scale,
                cfg_.final_logit_softcapping, draft_block_ ? std::to_string(draft_block_).c_str() : "1+K",
                compact_v_ ? ("compact-int8 ids [0, " + std::to_string(compact_v_) + ")").c_str() : "target-bf16",
                use_graph_ ? "graph" : "eager", ms,
                (l0_.alloc_device_bytes_ - vram_before) / 1073741824.0);
    if (b16_ || kv_i8_ || !use_xmx_attn_ || !cfg_.dspine_gate_tensor.empty() || draft_block_ > kDraftSliceRows) {
        const char* kv_mode = kv_i8_ ? "int8-xmx-m16"
                            : (use_xmx_attn_ && (k_attn_m16_bf16_ != nullptr || k_attn_xmx_bf16_ != nullptr)
                               ? "bf16-xmx" : "bf16-scalar");
        std::printf("[dflash-g4] opt-in: b16=%d kv=%s dspine=%s m16_proj=%d\n", b16_ ? 1 : 0,
                    kv_mode,
                    cfg_.dspine_gate_tensor.empty() ? "off" : cfg_.dspine_gate_tensor.c_str(),
                    m16_proj_ ? 1 : 0);
    }
}

void Gemma4DFlashDrafter::load_config(const std::string& draft_dir) {
    std::ifstream ifs(draft_dir + "/config.json");
    if (!ifs) g4df_fail("cannot open " + draft_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);
    auto req_int = [](const JsonVal& o, const char* k) -> int {
        if (!o.has(k) || o.at(k).type != JsonVal::Number) g4df_fail(std::string("config needs integer ") + k);
        return (int)o.at(k).as_int();
    };
    auto req_num = [](const JsonVal& o, const char* k) -> double {
        if (!o.has(k) || o.at(k).type != JsonVal::Number) g4df_fail(std::string("config needs number ") + k);
        return o.at(k).as_double();
    };
    if (!root.has("architectures") || root.at("architectures").type != JsonVal::Array ||
        root.at("architectures").arr.size() != 1 || root.at("architectures").arr[0].as_str() != "DFlashDraftModel") {
        g4df_fail("architectures must be [\"DFlashDraftModel\"] (DFlash2 drafters need the selector / conv path)");
    }
    if (!root.has("hidden_act") || root.at("hidden_act").as_str() != "silu") g4df_fail("hidden_act must be silu");
    if (root.has("attention_bias") && root.at("attention_bias").as_bool(true)) g4df_fail("attention_bias must be false");
    if (!root.has("dflash_config") || root.at("dflash_config").type != JsonVal::Object) g4df_fail("config needs dflash_config");
    const JsonVal& dc = root.at("dflash_config");

    cfg_.hidden_size       = req_int(root, "hidden_size");
    cfg_.intermediate_size = req_int(root, "intermediate_size");
    cfg_.num_layers        = req_int(root, "num_hidden_layers");
    cfg_.num_heads         = req_int(root, "num_attention_heads");
    cfg_.num_kv_heads      = req_int(root, "num_key_value_heads");
    cfg_.head_dim          = req_int(root, "head_dim");
    cfg_.vocab_size        = req_int(root, "vocab_size");
    cfg_.rms_norm_eps      = (float)req_num(root, "rms_norm_eps");
    cfg_.block_size        = dc.has("block_size") ? req_int(dc, "block_size") : req_int(root, "block_size");
    cfg_.mask_token_id     = req_int(dc, "mask_token_id");
    if (root.has("rope_parameters") && root.at("rope_parameters").type == JsonVal::Object) {
        const JsonVal& rp = root.at("rope_parameters");
        if (rp.has("rope_type") && rp.at("rope_type").as_str() != "default") g4df_fail("rope_type must be default");
        cfg_.rope_theta = req_num(rp, "rope_theta");
    } else {
        cfg_.rope_theta = req_num(root, "rope_theta");
    }
    if (root.has("rope_scaling") && root.at("rope_scaling").type != JsonVal::Null) g4df_fail("rope_scaling is not supported");
    // z-lab/dflash _draft_value: dflash_config first, then the top-level key.
    auto draft_num = [&](const char* k, double dflt) -> double {
        if (dc.has(k) && dc.at(k).type != JsonVal::Null) return req_num(dc, k);
        if (root.has(k) && root.at(k).type != JsonVal::Null) return req_num(root, k);
        return dflt;
    };
    cfg_.final_logit_softcapping = (float)draft_num("final_logit_softcapping", 0.0);
    if (draft_num("output_multiplier", 1.0) != 1.0) g4df_fail("output_multiplier != 1 is not supported");
    // Block embeddings: the target's scaled embedding (Gemma: bf16(sqrt(H))) times input_embedding_scale, as in
    // z-lab/dflash model_mlx.py (the backend that lists Gemma 4). The Transformers backend (Qwen3 / Llama only) reads
    // the raw rows; XE_G4DF_EMB_SCALE=1 selects that for A/B (measured: lower acceptance on Gemma-4-12B).
    const float target_scale = bf16_round(std::sqrt((float)target_.cfg_.hidden_size));
    cfg_.input_embedding_scale = target_scale * (float)draft_num("input_embedding_scale", 1.0);
    if (const char* e = std::getenv("XE_G4DF_EMB_SCALE")) {
        const std::string s(e);
        if (s == "1") cfg_.input_embedding_scale = (float)draft_num("input_embedding_scale", 1.0);
        else if (s != "sqrt") g4df_fail("XE_G4DF_EMB_SCALE must be 1 or sqrt (got '" + s + "')");
    }

    if (!dc.has("target_layer_ids") || dc.at("target_layer_ids").type != JsonVal::Array) {
        g4df_fail("dflash_config needs target_layer_ids");
    }
    for (const auto& v : dc.at("target_layer_ids").arr) {
        if (v.type != JsonVal::Number) g4df_fail("target_layer_ids must be integers");
        cfg_.target_layer_ids.push_back((int)v.as_int());
    }
    n_taps_ = (int)cfg_.target_layer_ids.size();

    const bool use_sw = root.has("use_sliding_window") ? root.at("use_sliding_window").as_bool(false) : true;
    cfg_.sliding_window = root.has("sliding_window") && root.at("sliding_window").type == JsonVal::Number
                          ? (int)root.at("sliding_window").as_int() : 0;
    const bool has_causal = root.has("is_causal") && root.at("is_causal").type == JsonVal::Bool;
    const bool causal_all = has_causal && root.at("is_causal").as_bool();
    std::vector<std::string> lt(cfg_.num_layers, "full_attention");
    if (root.has("layer_types") && root.at("layer_types").type == JsonVal::Array) {
        const auto& arr = root.at("layer_types").arr;
        if ((int)arr.size() != cfg_.num_layers) g4df_fail("layer_types size != num_hidden_layers");
        for (int i = 0; i < cfg_.num_layers; ++i) lt[i] = arr[i].as_str();
    }
    for (int i = 0; i < cfg_.num_layers; ++i) {
        if (lt[i] != "sliding_attention" && lt[i] != "full_attention") g4df_fail("unknown layer type " + lt[i]);
        const bool sl = (lt[i] == "sliding_attention") && use_sw;
        // The context ring of a sliding layer holds exactly sliding_window keys, and one ingest launch stores up to
        // 8 consecutive positions: a window below the block size would wrap inside one launch.
        if (sl && cfg_.sliding_window < kMaxBlock) {
            g4df_fail("sliding_attention layers need sliding_window >= " + std::to_string(kMaxBlock));
        }
        cfg_.is_sliding.push_back(sl);
        cfg_.is_causal.push_back(has_causal ? causal_all : (lt[i] == "sliding_attention"));
    }

    const auto& tc = target_.cfg_;
    if (cfg_.hidden_size != tc.hidden_size) g4df_fail("hidden_size differs from the target");
    if (cfg_.vocab_size != tc.vocab_size) g4df_fail("vocab_size differs from the target");
    if (cfg_.head_dim != 128) g4df_fail("head_dim must be 128");
    if (cfg_.num_heads % cfg_.num_kv_heads != 0 || cfg_.num_heads / cfg_.num_kv_heads > 16) g4df_fail("unsupported GQA ratio");
    if (cfg_.hidden_size % 128 != 0 || cfg_.intermediate_size % 128 != 0) g4df_fail("H and I must be multiples of 128");
    if (cfg_.mask_token_id < 0 || cfg_.mask_token_id >= cfg_.vocab_size) g4df_fail("mask_token_id outside the vocabulary");
    if (cfg_.block_size < 2) g4df_fail("block_size must be >= 2 (anchor + at least one mask)");
    if (n_taps_ < 1) g4df_fail("target_layer_ids is empty");
    cfg_.dspine_gate_tensor = parse_dspine_config(root, "DFlash (Gemma-4)").gate_tensor;
    for (int L : cfg_.target_layer_ids) {
        if (L < 0 || L >= tc.num_layers) g4df_fail("target layer id " + std::to_string(L) + " outside the target");
    }
}

void Gemma4DFlashDrafter::load_kernels(const std::string& kernel_dir) {
    const std::string flags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    const std::string flags128 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
    mod_df2_      = l0_.load_module(kernel_dir, "qwen3_dflash2", flags);
    mod_q4df_     = l0_.load_module(kernel_dir, "qwen4_dflash2", flags);
    mod_q4df_128_ = l0_.load_module(kernel_dir, "qwen4_dflash2_decode128", flags128);
    mod_q4_128_   = l0_.load_module(kernel_dir, "qwen4_ops_decode128", flags128);
    k_rmsnorm_         = l0_.get_kernel(mod_df2_, "dflash2_rmsnorm_plain_bf16");
    k_add_rmsnorm_     = l0_.get_kernel(mod_df2_, "dflash2_add_rmsnorm_plain_bf16");
    k_ctx_kv_          = l0_.get_kernel(mod_df2_, "dflash2_ctx_kv_norm_rope_store_bf16");
    k_taps_gather_     = l0_.get_kernel(mod_q4df_, "q4df_taps_gather_bf16");
    k_taps_gather_dev_ = l0_.get_kernel(mod_q4df_128_, "q4df_taps_gather_dev_bf16");
    k_ctx_kv_dev_      = l0_.get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_dev_bf16");
    k_qkv_rope_        = l0_.get_kernel(mod_q4df_, "q4df_qkv_norm_rope_bf16");
    k_attn_split_  = l0_.get_kernel(mod_q4df_, "q4df_block_attn_split_bf16");
    k_attn_merge_  = l0_.get_kernel(mod_q4df_, "q4df_attn_merge_bf16");
    k_i8_nosplit_  = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_nosplit");
    k_i8_ks8_      = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks8");
    k_i8_ks16_     = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks16");
    k_actq8_       = l0_.get_kernel(mod_q4_128_, "qwen4_actq8_rows");
    k_silu_mul_    = l0_.get_kernel(target_.mod_ops_, "silu_mul_bf16");
    // Opt-in kernels: looked up only when used, so packs built before them still serve the default path.
    const auto need = [](ze_kernel_handle_t k, const char* name) {
        if (k == nullptr) g4df_fail(std::string("kernel pack lacks ") + name + ": rebuild with kernels/build_all.sh");
    };
    if (kv_i8_) {
        k_attn_m16_i8_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_i8kv");
        need(k_attn_m16_i8_, "q4df_block_attn_xmx_m16_i8kv");
        k_ctx_kv_dev_i8_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_dev_i8");
        need(k_ctx_kv_dev_i8_, "q4df_ctx_kv_norm_rope_store_dev_i8");
    } else if (use_xmx_attn_) {
        // Fail-safe lookup: older kernel packs fall back to scalar k_attn_split_ cleanly.
        k_attn_xmx_bf16_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_bf16");
        k_attn_m16_bf16_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_bf16");
        if (k_attn_xmx_bf16_ == nullptr && k_attn_m16_bf16_ == nullptr) {
            use_xmx_attn_ = false;
        }
    }
    if (!cfg_.dspine_gate_tensor.empty()) {
        k_add_rmsnorm_inj_ = l0_.try_get_kernel(mod_df2_, "dflash2_add_rmsnorm_inj_bf16");
        need(k_add_rmsnorm_inj_, "dflash2_add_rmsnorm_inj_bf16");
    }
    if (compact_v_ != 0) {
        k_lmh_blk_m8_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_lm_head_inplace_m8");
        need(k_lmh_blk_m8_, "q4df_i8_lm_head_inplace_m8");
    }
    if (m16_proj_ && (b16_ || draft_block_ > kDraftSliceRows || dspine_m16_proj_explicit_on())) {
        k_i8_m16_nosplit_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_nosplit");
        need(k_i8_m16_nosplit_, "q4df_i8_dpas_m16_nosplit");
        k_i8_m16_ks8_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_ks8");
        need(k_i8_m16_ks8_, "q4df_i8_dpas_m16_ks8");
        k_i8_m16_ks16_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_ks16");
        need(k_i8_m16_ks16_, "q4df_i8_dpas_m16_ks16");
    }
}

void Gemma4DFlashDrafter::load_weights(const std::string& draft_dir) {
    const int64_t H = cfg_.hidden_size, I = cfg_.intermediate_size;
    const int64_t Hq = cfg_.num_heads, Hkv = cfg_.num_kv_heads, D = cfg_.head_dim;
    // INT8 weights + scales and the per-layer K/V caches.
    size_t want = (size_t)(H * n_taps_ * H) + (size_t)cfg_.num_layers * (size_t)((Hq + 2 * Hkv) * D * H + H * Hq * D + 3 * I * H);
    constexpr int kRingRewindSlack = 256; // +4 MiB: preserves sliding ring across multi-turn Tier-1 live prefix rewinds
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const int cap = cfg_.is_sliding[l] ? std::min(target_.max_seq_, cfg_.sliding_window + kRingRewindSlack) : target_.max_seq_;
        want += 2 * (size_t)(draft_kv_ring_bytes(cap, (int)Hkv, (int)D, kv_i8_) + draft_kv_scale_bytes(cap, (int)Hkv, kv_i8_));
    }
    l0_.check_vram_budget(want, "DFlash (Gemma-4) drafter");

    SafetensorsStore st;
    st.open_dir(draft_dir);
    fc_ = int8_rows(l0_, {&expect_bf16(st, "fc.weight", {H, n_taps_ * H})}, n_taps_ * H);
    hidden_norm_w_ = upload_bf16(l0_, expect_bf16(st, "hidden_norm.weight", {H}));
    final_norm_w_  = upload_bf16(l0_, expect_bf16(st, "norm.weight", {H}));

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.input_layernorm          = upload_bf16(l0_, expect_bf16(st, p + "input_layernorm.weight", {H}));
        lw.post_attention_layernorm = upload_bf16(l0_, expect_bf16(st, p + "post_attention_layernorm.weight", {H}));
        lw.q_norm = upload_bf16(l0_, expect_bf16(st, p + "self_attn.q_norm.weight", {D}));
        lw.k_norm = upload_bf16(l0_, expect_bf16(st, p + "self_attn.k_norm.weight", {D}));
        lw.qkv = int8_rows(l0_, {&expect_bf16(st, p + "self_attn.q_proj.weight", {Hq * D, H}),
                                 &expect_bf16(st, p + "self_attn.k_proj.weight", {Hkv * D, H}),
                                 &expect_bf16(st, p + "self_attn.v_proj.weight", {Hkv * D, H})}, H);
        // K|V rows of the fused projection: VNNI blocks are [N/16][K/32][8][16] uint32, so row block q_rows/16 starts
        // at uint32 offset (q_rows / 16) * (K / 32) * 128 (q_rows % 16 == 0).
        lw.kv = lw.qkv;
        lw.kv.N = (int)(2 * Hkv * D);
        lw.kv.q_pack = static_cast<uint32_t*>(lw.qkv.q_pack) + (size_t)(Hq * D / 16) * (size_t)(H / 32) * 128;
        lw.kv.d_row  = static_cast<float*>(lw.qkv.d_row) + (size_t)(Hq * D);
        lw.o = int8_rows(l0_, {&expect_bf16(st, p + "self_attn.o_proj.weight", {H, Hq * D})}, Hq * D);
        lw.gate_up = int8_rows(l0_, {&expect_bf16(st, p + "mlp.gate_proj.weight", {I, H}),
                                     &expect_bf16(st, p + "mlp.up_proj.weight", {I, H})}, H);
        lw.down = int8_rows(l0_, {&expect_bf16(st, p + "mlp.down_proj.weight", {H, I})}, I);
        if (!cfg_.dspine_gate_tensor.empty()) {
            lw.inj_gate = upload_bf16(l0_, expect_bf16(st, dspine_gate_name(cfg_.dspine_gate_tensor, l), {H}));
        }

        lw.causal = cfg_.is_causal[l] ? 1 : 0;
        if (cfg_.is_sliding[l]) {
            lw.window = cfg_.sliding_window;
            lw.ring_cap = std::min(target_.max_seq_, cfg_.sliding_window + kRingRewindSlack);
        } else {
            lw.window = target_.max_seq_ + 64; // every context key
            lw.ring_cap = target_.max_seq_;
        }
        const size_t kv_bytes = (size_t)draft_kv_ring_bytes(lw.ring_cap, (int)Hkv, (int)D, kv_i8_);
        lw.k_cache = l0_.alloc_device(kv_bytes, 64);
        lw.v_cache = l0_.alloc_device(kv_bytes, 64);
        l0_.memset_zero(lw.k_cache, kv_bytes);
        l0_.memset_zero(lw.v_cache, kv_bytes);
        if (kv_i8_) {
            const size_t sc_bytes = (size_t)draft_kv_scale_bytes(lw.ring_cap, (int)Hkv, true);
            lw.k_scale = l0_.alloc_device(sc_bytes, 64);
            lw.v_scale = l0_.alloc_device(sc_bytes, 64);
            l0_.memset_zero(lw.k_scale, sc_bytes);
            l0_.memset_zero(lw.v_scale, sc_bytes);
        }
    }
    l0_.sync();
    st.close_all();

    // Qwen3RotaryEmbedding default: inv_freq[i] = theta^(-2i / D)
    std::vector<float> inv_f(D / 2);
    for (int i = 0; i < D / 2; ++i) inv_f[i] = (float)(1.0 / std::pow(cfg_.rope_theta, (double)(2 * i) / (double)D));
    d_inv_freq_ = l0_.alloc_device(inv_f.size() * sizeof(float), 64);
    l0_.h2d(d_inv_freq_, inv_f.data(), inv_f.size() * sizeof(float));
    l0_.sync();
}

void Gemma4DFlashDrafter::alloc_scratch() {
    const size_t H = cfg_.hidden_size, I = cfg_.intermediate_size;
    const size_t Hq = cfg_.num_heads, Hkv = cfg_.num_kv_heads, D = cfg_.head_dim, V = cfg_.vocab_size;
    const size_t R = kMaxBlock;
    const size_t ING = kDraftSliceRows; // context ingest always runs in 8-row slices
    const size_t DRAFT = (size_t)max_draft(); // propose rows 1..K, K <= 7
    num_lm_wg_ = (int)((V + 1023) / 1024);
    d_ctx_in_   = l0_.alloc_device(ING * n_taps_ * H * 2, 64);
    d_fc_out_   = l0_.alloc_device(ING * H * 2, 64);
    d_ctx_norm_ = l0_.alloc_device(ING * H * 2, 64);
    d_ctx_kv_   = l0_.alloc_device(ING * 2 * Hkv * D * 2, 64);
    d_h_        = l0_.alloc_device(R * H * 2, 64);
    if (!cfg_.dspine_gate_tensor.empty()) d_h_alt_ = l0_.alloc_device(R * H * 2, 64);
    {
        const size_t slices = std::max<size_t>(1, ((size_t)target_.max_batch_ + kDraftSliceRows - 1) / kDraftSliceRows);
        d_ing_args_ = l0_.alloc_device(slices * 2 * sizeof(int), 64);
        h_ing_args_ = static_cast<int*>(l0_.alloc_host(slices * 2 * sizeof(int), 64));
    }
    d_norm_     = l0_.alloc_device(R * H * 2, 64);
    d_qkv_      = l0_.alloc_device(R * (Hq + 2 * Hkv) * D * 2, 64);
    d_q_        = l0_.alloc_device(R * Hq * D * 2, 64);
    d_kb_       = l0_.alloc_device(R * Hkv * D * 2, 64);
    d_vb_       = l0_.alloc_device(R * Hkv * D * 2, 64);
    d_part_o_   = l0_.alloc_device(R * Hq * kMaxSplits * D * 4, 64);
    d_part_ml_  = l0_.alloc_device(R * Hq * kMaxSplits * 2 * 4, 64);
    d_attn_out_ = l0_.alloc_device(R * Hq * D * 2, 64);
    d_o_out_    = l0_.alloc_device(R * H * 2, 64);
    d_mlp_gu_   = l0_.alloc_device(R * 2 * I * 2, 64);
    d_mlp_act_  = l0_.alloc_device(R * I * 2, 64);
    d_mlp_out_  = l0_.alloc_device(R * H * 2, 64);
    const size_t max_k = std::max<size_t>({n_taps_ * H, I, Hq * D, H});
    d_xi8_      = l0_.alloc_device(R * max_k, 64);
    d_xsx_      = l0_.alloc_device(R * sizeof(float), 64);
    d_anchor_   = l0_.alloc_device(64, 64);
    d_blk_toks_ = l0_.alloc_device(R * sizeof(int), 64);
    // The full-vocab BF16 draft head buffer is unused with the compact INT8 head: skip its 8 * V * 4 B.
    if (compact_v_ == 0) d_logits_ = l0_.alloc_device((size_t)kDraftSliceRows * V * sizeof(float), 64);
    d_wg_val_   = l0_.alloc_device(DRAFT * num_lm_wg_ * sizeof(float), 64);
    d_wg_idx_   = l0_.alloc_device(DRAFT * num_lm_wg_ * sizeof(int), 64);
    d_out_tok_  = l0_.alloc_device(kDraftSliceRows * sizeof(int), 64);
    d_tk_part_val_ = l0_.alloc_device(kDraftSliceRows * 128 * 64 * sizeof(float), 64);
    d_tk_part_idx_ = l0_.alloc_device(kDraftSliceRows * 128 * 64 * sizeof(int), 64);
    d_tk_val_   = l0_.alloc_device(kDraftSliceRows * 64 * sizeof(float), 64);
    d_tk_idx_   = l0_.alloc_device(kDraftSliceRows * 64 * sizeof(int), 64);
    h_anchor_   = static_cast<int*>(l0_.alloc_host(64, 64));
    h_blk_toks_ = static_cast<int*>(l0_.alloc_host(R * sizeof(int), 64));
    for (size_t i = 0; i < R; ++i) h_blk_toks_[i] = cfg_.mask_token_id;
    h_out_tok_  = static_cast<int*>(l0_.alloc_host(kDraftSliceRows * sizeof(int), 64));
    h_tk_val_   = static_cast<float*>(l0_.alloc_host(kDraftSliceRows * 64 * sizeof(float), 64));
    h_tk_idx_   = static_cast<int*>(l0_.alloc_host(kDraftSliceRows * 64 * sizeof(int), 64));
}

// XE_G4DF_COMPACT_V: row-wise INT8 VNNI of the first compact_v_ rows of the tied embedding head (same rounding as
// every other drafter INT8 weight). The BF16 rows are read back once at load time.
void Gemma4DFlashDrafter::build_compact_head() {
    const size_t H = (size_t)cfg_.hidden_size, N = (size_t)compact_v_;
    l0_.check_vram_budget(N * H + N * sizeof(float) + N / kHeadBlockRows * sizeof(int32_t) + kMaxBlock * N * sizeof(float),
                          "DFlash (Gemma-4) compact INT8 draft head");
    std::vector<uint16_t> rows(N * H);
    l0_.d2h(rows.data(), target_.embed_tokens_, rows.size() * sizeof(uint16_t));
    l0_.sync();
    head_i8_ = upload_bf16_rows_as_int8_vnni(l0_, rows.data(), compact_v_, cfg_.hidden_size);
    const std::vector<int32_t> table = head_block_table({}, compact_v_);
    d_head_blk_ = l0_.alloc_device(table.size() * sizeof(int32_t), 64);
    l0_.h2d(d_head_blk_, table.data(), table.size() * sizeof(int32_t));
    d_head_logits_ = l0_.alloc_device(kMaxBlock * N * sizeof(float), 64);
    head_lm_wg_ = (compact_v_ + 1023) / 1024;
    l0_.sync();
}

// y[B, N] = x[B, K] W^T: row-wise INT8 activations, then XMX i8 DPAS with exact int32 sums.
// Uses single-pass M=9..16 kernels when B in 9..16 and XE_DF_M16_PROJ != 0, else 8-row slices.
void Gemma4DFlashDrafter::launch_proj(void* x, const core::XeLinear& w, void* y, int B) {
    const int N = w.N, K = w.K;
    l0_.launch(k_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, x, d_xi8_, d_xsx_, K);
    if (B > 8 && B <= 16 && m16_proj_) {
        if (k_i8_m16_nosplit_ == nullptr || k_i8_m16_ks8_ == nullptr || k_i8_m16_ks16_ == nullptr) {
            g4df_fail("kernel pack lacks q4df_i8_dpas_m16_*: rebuild with kernels/build_all.sh");
        }
        if (N >= 4096) {
            l0_.launch(k_i8_m16_nosplit_, (uint32_t)((N + 127) / 128), 1, 1, 128, 1, 1,
                       d_xi8_, d_xsx_, w.q_pack, w.d_row, y, B, N, K);
        } else if (N >= 1024) {
            l0_.launch(k_i8_m16_ks8_, (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1,
                       d_xi8_, d_xsx_, w.q_pack, w.d_row, y, B, N, K);
        } else {
            l0_.launch(k_i8_m16_ks16_, (uint32_t)(N / 16), 1, 1, 256, 1, 1,
                       d_xi8_, d_xsx_, w.q_pack, w.d_row, y, B, N, K);
        }
        return;
    }
    for (int s = 0; s < B; s += 8) {
        const int m = std::min(8, B - s);
        void* xi = static_cast<int8_t*>(d_xi8_) + (size_t)s * K;
        void* sx = static_cast<float*>(d_xsx_) + s;
        void* ys = static_cast<uint16_t*>(y) + (size_t)s * N;
        if (N >= 4096) {
            l0_.launch(k_i8_nosplit_, (uint32_t)((N + 127) / 128), 1, 1, 128, 1, 1, xi, sx, w.q_pack, w.d_row, ys, m, N, K);
        } else if (N >= 1024) {
            l0_.launch(k_i8_ks8_, (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1, xi, sx, w.q_pack, w.d_row, ys, m, N, K);
        } else {
            l0_.launch(k_i8_ks16_, (uint32_t)(N / 16), 1, 1, 256, 1, 1, xi, sx, w.q_pack, w.d_row, ys, m, N, K);
        }
    }
}

void Gemma4DFlashDrafter::enqueue_ingest_dev(int n) {
    const int H = cfg_.hidden_size;
    const int Hkv = cfg_.num_kv_heads;
    const int tap_rows = target_.max_batch_;
    l0_.h2d(d_ing_args_, h_ing_args_, 2 * sizeof(int));
    l0_.launch(k_taps_gather_dev_, (uint32_t)((n_taps_ * H / 8 + 63) / 64), (uint32_t)n, 1, 64, 1, 1,
               target_.d_tap_buf_, d_ctx_in_, d_ing_args_, H, n_taps_, tap_rows);
    launch_proj(d_ctx_in_, fc_, d_fc_out_, n);
    l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1, d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, cfg_.rms_norm_eps);
    for (const auto& lw : layers_) {
        launch_proj(d_ctx_norm_, lw.kv, d_ctx_kv_, n);
        if (kv_i8_) {
            l0_.launch(k_ctx_kv_dev_i8_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
                       d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                       d_ing_args_, Hkv, lw.ring_cap, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_ctx_kv_dev_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
                       d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                       d_ing_args_, Hkv, lw.ring_cap, cfg_.rms_norm_eps);
        }
    }
}

ze_command_list_handle_t Gemma4DFlashDrafter::get_or_record_ingest_graph(int n) {
    ze_command_list_handle_t& cl = graph_ingest_[n];
    if (cl != nullptr) return cl;
    cl = l0_.begin_record();
    enqueue_ingest_dev(n);
    l0_.end_record(cl);
    return cl;
}

void Gemma4DFlashDrafter::ingest_context(int pos0, int n, int r0) {
    if (n < 1 || r0 < 0 || r0 + n > target_.max_batch_) g4df_fail("ingest_context rows out of range");
    if (pos0 < 0 || pos0 + n > target_.max_seq_) g4df_fail("ingest_context positions out of range");
    if (use_graph_ && !l0_.ts_enabled_ && n <= kDraftSliceRows) {
        if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
        h_ing_args_[0] = pos0;
        h_ing_args_[1] = r0;
        l0_.execute_recorded(get_or_record_ingest_graph(n));
        return;
    }
    const int H = cfg_.hidden_size;
    const int Hkv = cfg_.num_kv_heads;
    const int tap_rows = target_.max_batch_;
    if (kv_i8_) {
        // The INT8 store reads each slice's first position from the device. The pinned args may still feed the H2D
        // of an earlier ingest on the immediate list: finish it before refilling them.
        if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
        const int slices = (n + kDraftSliceRows - 1) / kDraftSliceRows;
        for (int j = 0; j < slices; ++j) {
            h_ing_args_[2 * j] = pos0 + j * kDraftSliceRows;
            h_ing_args_[2 * j + 1] = 0;
        }
        l0_.h2d(d_ing_args_, h_ing_args_, (size_t)slices * 2 * sizeof(int));
    }
    for (int s = 0; s < n; s += 8) {
        const int m = std::min(8, n - s);
        l0_.launch(k_taps_gather_, (uint32_t)((n_taps_ * H / 8 + 63) / 64), (uint32_t)m, 1, 64, 1, 1,
                   target_.d_tap_buf_, d_ctx_in_, H, n_taps_, tap_rows, r0 + s);
        launch_proj(d_ctx_in_, fc_, d_fc_out_, m);
        l0_.launch(k_rmsnorm_, (uint32_t)m, 1, 1, 256, 1, 1, d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, cfg_.rms_norm_eps);
        for (const auto& lw : layers_) {
            launch_proj(d_ctx_norm_, lw.kv, d_ctx_kv_, m);
            if (kv_i8_) {
                l0_.launch(k_ctx_kv_dev_i8_, (uint32_t)Hkv, (uint32_t)m, 1, 64, 1, 1,
                           d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                           static_cast<int*>(d_ing_args_) + 2 * (s / kDraftSliceRows), Hkv, lw.ring_cap, cfg_.rms_norm_eps);
                continue;
            }
            l0_.launch(k_ctx_kv_, (uint32_t)Hkv, (uint32_t)m, 1, 64, 1, 1,
                       d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                       pos0 + s, Hkv, lw.ring_cap, cfg_.rms_norm_eps);
        }
    }
    target_.imm_dirty_ = true;
}

void Gemma4DFlashDrafter::enqueue_propose_body(int K, int q_top_k, int splits_sl, int splits_fl) {
    const int B = std::max(1 + K, draft_block_);
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int G = Hq / Hkv;
    const int V = cfg_.vocab_size;
    const float attn_scale = 1.0f / std::sqrt((float)cfg_.head_dim);

    l0_.h2d(d_anchor_, h_anchor_, 2 * sizeof(int));
    l0_.h2d(d_blk_toks_, h_blk_toks_, (size_t)B * sizeof(int));
    l0_.launch(target_.k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
               target_.embed_tokens_, d_blk_toks_, d_h_, H, cfg_.input_embedding_scale);
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1, d_h_, layers_[0].input_layernorm, d_norm_, H, cfg_.rms_norm_eps);

    // DSpine (dspine_config): the residual ping-pongs between d_h_ (buffer 0, the block embeddings) and d_h_alt_.
    // Layer l reads hbuf[layer_in], writes hbuf[layer_out]; its MLP add reads the injection rows from
    // hbuf[layer_in], which no launch of the layer writes.
    const bool inject = !cfg_.dspine_gate_tensor.empty();
    void* const hbuf[2] = {d_h_, d_h_alt_};
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        const DspineLayerBufs hb = dspine_layer_bufs(l);
        launch_proj(d_norm_, lw.qkv, d_qkv_, B);
        l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                   d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_, d_anchor_, Hq, Hkv, cfg_.rms_norm_eps);
        const int splits = cfg_.is_sliding[l] ? splits_sl : splits_fl;
        const bool xmx_geom_ok = use_xmx_attn_ && cfg_.head_dim == 128 &&
                                 Hkv > 0 && Hq == Hkv * G && G >= 1 && G <= 16 && B >= 1 && B <= 16;
        if (kv_i8_) {
            l0_.launch(k_attn_m16_i8_, (uint32_t)(Hkv * ((G + 7) / 8)), (uint32_t)splits, 1, 256, 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_kb_, d_vb_, d_part_o_, d_part_ml_,
                       d_anchor_, B, Hq, Hkv, lw.window, lw.ring_cap, lw.causal, attn_scale);
        } else if (xmx_geom_ok && B > 8 && k_attn_m16_bf16_ != nullptr) {
            l0_.launch(k_attn_m16_bf16_, (uint32_t)(Hkv * ((G + 7) / 8)), (uint32_t)splits, 1, 256, 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_part_o_, d_part_ml_, d_anchor_,
                       B, Hq, Hkv, lw.window, lw.ring_cap, lw.causal, attn_scale);
        } else if (xmx_geom_ok && B <= 8 && k_attn_xmx_bf16_ != nullptr) {
            l0_.launch(k_attn_xmx_bf16_, (uint32_t)(Hkv * ((G + 7) / 8)), (uint32_t)splits, 1, 256, 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_part_o_, d_part_ml_, d_anchor_,
                       B, Hq, Hkv, lw.window, lw.ring_cap, lw.causal, attn_scale);
        } else if (xmx_geom_ok && k_attn_m16_bf16_ != nullptr) {
            l0_.launch(k_attn_m16_bf16_, (uint32_t)(Hkv * ((G + 7) / 8)), (uint32_t)splits, 1, 256, 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_part_o_, d_part_ml_, d_anchor_,
                       B, Hq, Hkv, lw.window, lw.ring_cap, lw.causal, attn_scale);
        } else {
            l0_.launch(k_attn_split_, (uint32_t)Hkv, (uint32_t)B, (uint32_t)splits, (uint32_t)(16 * G), 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_part_o_, d_part_ml_, d_anchor_,
                       B, Hq, Hkv, lw.window, lw.ring_cap, lw.causal, attn_scale);
        }
        l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1, d_part_o_, d_part_ml_, d_attn_out_, Hq, splits);
        launch_proj(d_attn_out_, lw.o, d_o_out_, B);
        if (inject) {
            l0_.launch(k_add_rmsnorm_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                       hbuf[hb.layer_in], d_o_out_, hbuf[hb.layer_out], hbuf[hb.layer_in], lw.inj_gate,
                       lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps, 0);
        } else {
            l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, d_o_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }
        launch_proj(d_norm_, lw.gate_up, d_mlp_gu_, B);
        l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)B, 1, 256, 1, 1, d_mlp_gu_, d_mlp_act_, I);
        launch_proj(d_mlp_act_, lw.down, d_mlp_out_, B);
        void* next_w = (l + 1 < cfg_.num_layers) ? layers_[l + 1].input_layernorm : final_norm_w_;
        if (inject) {
            l0_.launch(k_add_rmsnorm_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                       hbuf[hb.layer_out], d_mlp_out_, hbuf[hb.layer_out], hbuf[hb.layer_in], lw.inj_gate,
                       next_w, d_norm_, H, cfg_.rms_norm_eps, 1);
        } else {
            l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1, d_h_, d_mlp_out_, next_w, d_norm_, H, cfg_.rms_norm_eps);
        }
    }

    // Draft head over block rows 1..K: target tied embedding [V, H] + softcap, or the compact INT8 head over ids
    // [0, compact_v_) (raw logits; the softcap is monotone, so argmax and top-k need none, and the host applies it
    // to the sampled top-k values below).
    void* norm_rows = static_cast<uint16_t*>(d_norm_) + (size_t)H;
    const bool compact = compact_v_ != 0;
    const int head_v = compact ? compact_v_ : V;
    const int lm_wg = compact ? head_lm_wg_ : num_lm_wg_;
    void* logits = compact ? d_head_logits_ : d_logits_;
    if (compact) {
        if (K > kDraftSliceRows) g4df_fail("the compact INT8 draft head covers K <= 8");
        l0_.launch(k_actq8_, (uint32_t)K, 1, 1, 256, 1, 1, norm_rows, d_xi8_, d_xsx_, H);
        l0_.launch(k_lmh_blk_m8_, (uint32_t)((compact_v_ / kHeadBlockRows + 7) / 8), 1, 1, 128, 1, 1,
                   d_xi8_, d_xsx_, head_i8_.q_pack, head_i8_.d_row, head_i8_.q_pack, head_i8_.d_row,
                   d_head_blk_, d_head_logits_, K, compact_v_, H);
    } else {
        l0_.launch(target_.k_lm_head_xmx_, (uint32_t)((V + 127) / 128), (uint32_t)((K + 15) / 16), 1, 64, 1, 1,
                   norm_rows, target_.embed_tokens_, d_logits_, K, V, H, cfg_.final_logit_softcapping);
    }
    if (q_top_k == 0) {
        l0_.launch(target_.k_argmax_s1_, (uint32_t)lm_wg, (uint32_t)K, 1, 256, 1, 1,
                   logits, d_wg_val_, d_wg_idx_, head_v, lm_wg);
        l0_.launch(target_.k_argmax_s2_, (uint32_t)K, 1, 1, 256, 1, 1, d_wg_val_, d_wg_idx_, d_out_tok_, lm_wg);
        l0_.d2h(h_out_tok_, d_out_tok_, (size_t)K * sizeof(int));
        return;
    }
    const int num_wg = 128;
    l0_.launch(target_.k_topk_s1_, (uint32_t)num_wg, (uint32_t)K, 1, 256, 1, 1,
               logits, d_tk_part_val_, d_tk_part_idx_, head_v, q_top_k, num_wg);
    l0_.launch(target_.k_topk_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
               d_tk_part_val_, d_tk_part_idx_, d_tk_val_, d_tk_idx_, num_wg * q_top_k, q_top_k, head_v);
    l0_.d2h(h_tk_val_, d_tk_val_, (size_t)K * q_top_k * sizeof(float));
    l0_.d2h(h_tk_idx_, d_tk_idx_, (size_t)K * q_top_k * sizeof(int));
}

ze_command_list_handle_t Gemma4DFlashDrafter::get_or_record_propose_graph(int K, int q_top_k, int splits_sl, int splits_fl) {
    const ProposeGraphKey key{K, q_top_k, splits_sl, splits_fl};
    auto it = graph_propose_.find(key);
    if (it != graph_propose_.end()) return it->second;
    ze_command_list_handle_t cl = l0_.begin_record();
    enqueue_propose_body(K, q_top_k, splits_sl, splits_fl);
    l0_.end_record(cl);
    graph_propose_[key] = cl;
    return cl;
}

void Gemma4DFlashDrafter::propose(int anchor_tok, int anchor_pos, int K, int* draft_out,
                                  const SamplingParams* sp, Sampler* sampler, int q_top_k,
                                  std::vector<std::vector<int>>* q_ids, std::vector<std::vector<float>>* q_probs) {
    if (K < 1 || K > max_draft()) g4df_fail("propose K must be in 1.." + std::to_string(max_draft()));
    if (anchor_tok < 0 || anchor_tok >= cfg_.vocab_size) g4df_fail("anchor token outside the vocabulary");
    if (anchor_pos < 0 || anchor_pos + K >= target_.max_seq_) g4df_fail("propose positions out of range");
    if (q_top_k < 0 || q_top_k > 64 || (q_top_k > 0 && (!sp || !sampler || !q_ids || !q_probs))) {
        g4df_fail("propose sampled drafting needs top_k in 1..64 and a sampler");
    }
    const int B = std::max(1 + K, draft_block_);
    int splits_sl = 0, splits_fl = 0;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const int n_ctx = std::min(anchor_pos, layers_[l].window - 1);
        const int sp_l = std::max(1, std::min(kMaxSplits, (n_ctx + B + 127) / 128));
        if (cfg_.is_sliding[l]) splits_sl = sp_l;
        else splits_fl = sp_l;
    }

    if (use_graph_ && !l0_.ts_enabled_) {
        if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
        h_anchor_[0] = anchor_pos;
        h_anchor_[1] = anchor_tok;
        h_blk_toks_[0] = anchor_tok;
        l0_.execute_recorded(get_or_record_propose_graph(K, q_top_k, splits_sl, splits_fl));
    } else {
        if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
        h_anchor_[0] = anchor_pos;
        h_anchor_[1] = anchor_tok;
        h_blk_toks_[0] = anchor_tok;
        enqueue_propose_body(K, q_top_k, splits_sl, splits_fl);
        l0_.sync();
    }

    if (q_top_k == 0) {
        for (int i = 0; i < K; ++i) draft_out[i] = h_out_tok_[i];
        return;
    }
    if (compact_v_ != 0 && cfg_.final_logit_softcapping > 0.0f) {
        // The BF16 head's softcap (lm_head_bf16_xmx_f32), applied to the K x q_top_k values the sampler reads.
        const float cap = cfg_.final_logit_softcapping, inv = 1.0f / cap;
        for (int i = 0; i < K * q_top_k; ++i) h_tk_val_[i] = cap * std::tanh(h_tk_val_[i] * inv);
    }
    q_ids->resize(K);
    q_probs->resize(K);
    for (int i = 0; i < K; ++i) {
        draft_out[i] = sampler->sample_topk_with_probs(h_tk_val_ + (size_t)i * q_top_k, h_tk_idx_ + (size_t)i * q_top_k,
                                                       q_top_k, *sp, (*q_ids)[i], (*q_probs)[i]);
    }
}

} // namespace xe2
