// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "deepseek_v41_model.hpp"
#include "host_util.hpp"
#include "dsv41_moe_prefill.hpp"
#include "dsv41_repack.hpp"
#include "dsv41_woa_group.hpp"
#include "qwen4_pp_split.hpp"
#include "cpu_cache_info.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "vram_reserve.hpp"
#include "xefitq_v4_dispatch.hpp"
#include "xefitq_v4_loader.hpp"
#include "xefitq_v4_moe_slab.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <thread>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <regex>
#include <type_traits>
#include <stdexcept>
#include <unistd.h>

namespace xe2 {

struct DeepseekV41Model::XeFitqState {
    bool active = false;
    XeFitqV4EngineState engine{};
    XeFitqV4Kernels kernels{};
    Exl3PrefillDtype prefill_policy = Exl3PrefillDtype::Auto;
    void* d_h16 = nullptr;
    size_t h16_bytes = 0;
    void* d_a8 = nullptr;
    size_t a8_bytes = 0;
    void* d_sx = nullptr;
    size_t sx_bytes = 0;
    void* d_strip = nullptr;
    size_t strip_bytes = 0;
    std::vector<XeFitqMoeSlabLayout> moe_slabs;
    std::vector<XeFitqMoeMetaArena> moe_meta;

    void release(L0Runtime* rt) noexcept {
        if (!rt) return;
        auto drop = [&](void*& p, size_t& sz) noexcept {
            if (p) {
                try { rt->free_device(p, sz); } catch (...) {}
                p = nullptr;
                sz = 0;
            }
        };
        drop(d_h16, h16_bytes);
        drop(d_a8, a8_bytes);
        drop(d_sx, sx_bytes);
        drop(d_strip, strip_bytes);
    }
};

// Split-D mHC mixes (dsv41_hc_mix_split_p1/p2): G = 32 work-groups fills all 32 Xe2 cores even at 1 row.
constexpr uint32_t kDsHcSplitG = 32;
constexpr uint32_t kDsHcSplitMaxG = 64;
constexpr int kDsHcMixVals = 25;
constexpr int kDsHcSplitMaxRows = 16;
constexpr size_t kDsScratchGrowthBudgetBytes = 64ull << 20;

namespace fs = std::filesystem;

// Argument block of one expert's dsv41_exl3_repack_expert launch. raw_off: byte offset of each of the 9 parts inside the
// staged raw expert, dst_off: its slab offset (em.off). Fails closed when suh / svh are not K / N half-precision values.
static Dsv41Repack3 make_repack3(const std::array<size_t, 9>& raw_off, const std::array<size_t, 9>& dst_off,
                                 const std::array<int, 3>& bits2, const std::vector<const TensorView*>& parts, int H, int inter) {
    Dsv41Repack3 d{};
    for (int pj = 0; pj < 3; ++pj) {
        d.k[pj] = pj == 2 ? inter : H;
        d.n[pj] = pj == 2 ? H : inter;
        d.bits2[pj] = bits2[(size_t)pj];
        if (parts[(size_t)(pj * 3 + 1)]->nbytes != (size_t)d.k[pj] * 2 || parts[(size_t)(pj * 3 + 2)]->nbytes != (size_t)d.n[pj] * 2) {
            throw std::runtime_error("Fail-closed: EXL3 expert suh/svh size does not match its projection shape");
        }
        for (int q = 0; q < 3; ++q) {
            d.raw_off[(size_t)(pj * 3 + q)] = raw_off[(size_t)(pj * 3 + q)];
            d.dst_off[(size_t)(pj * 3 + q)] = dst_off[(size_t)(pj * 3 + q)];
        }
    }
    return d;
}

static bool ds_parse_env_flag(const char* name, bool def) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def;
    const std::string es(e);
    if (es == "0") return false;
    if (es == "1") return true;
    throw std::runtime_error(std::string("Fail-closed: ") + name + " must be 0 or 1 (got '" + es + "')");
}

// ------------------------------------------------------------------------------------------------------------
// config
// ------------------------------------------------------------------------------------------------------------
static std::vector<int> int_list(const JsonVal& v) {
    std::vector<int> o;
    for (const auto& e : v.arr) o.push_back((int)e.as_int());
    return o;
}

DeepseekV41Config DeepseekV41Config::from_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const JsonVal root = JsonParser::parse(txt);
    const std::string mt = root.has("model_type") ? root.at("model_type").as_str() : "";
    if (mt != "deepseek_v41" && mt != "deepseek_v41_text") throw std::runtime_error("Fail-closed: not a deepseek_v41 config (model_type=" + mt + ")");
    const JsonVal& t = root.has("text_config") ? root.at("text_config") : root;
    if (t.has("model_type") && t.at("model_type").as_str() != "deepseek_v41_text" && t.at("model_type").as_str() != "deepseek_v41")
        throw std::runtime_error("Fail-closed: text_config.model_type must be deepseek_v41_text");
    // quantization: native FP8 32x32 ue8m0 (+ FP4 or XeBit3 experts) OR native EXL3 (mul1 codebook only).
    if (!root.has("quantization_config")) throw std::runtime_error("Fail-closed: deepseek_v41 needs quantization_config (EXL3 mul1 or FP8 32x32 ue8m0)");
    const JsonVal& q = root.at("quantization_config");
    const std::string qm = q.has("quant_method") ? q.at("quant_method").as_str() : "";
    DeepseekV41Config c;
    if (qm == "xefitq" || qm == "xefitq_v4" || qm == "xefitq_v4p1") {
        c.is_xefitq = true;
        c.expert_dtype = "xefitq_v4p1";
    } else if (qm == "exl3") {
        const std::string cb = q.has("codebook") ? q.at("codebook").as_str() : "";
        if (!cb.empty() && cb != "mul1") {
            throw std::runtime_error("Fail-closed: unsupported deepseek_v41 EXL3 codebook '" + cb + "' (only 'mul1' 0x83DCD12D is supported)");
        }
        c.is_exl3 = true;
        c.expert_dtype = "exl3_mul1";
    } else {
        const auto& wbs = q.at("weight_block_size").arr;
        const std::string edt = q.has("expert_dtype") ? q.at("expert_dtype").as_str() : "";
        if (qm != "fp8" || wbs.size() != 2 || wbs[0].as_int() != 32 || wbs[1].as_int() != 32 ||
            q.at("scale_fmt").as_str() != "ue8m0" || (edt != "fp4" && edt != "xebit3_g16_v1") ||
            (q.has("activation_scheme") && q.at("activation_scheme").as_str() != "dynamic"))
            throw std::runtime_error("Fail-closed: unsupported deepseek_v41 quantization_config (need xefitq_v4p1, exl3 mul1, or fp8 [32,32] ue8m0 dynamic + fp4/xebit3_g16_v1)");
        c.expert_dtype = edt;
        if (edt == "xebit3_g16_v1") {
            if (!q.has("had_seed") || !q.has("hadamard_sign_sha256"))
                throw std::runtime_error("Fail-closed: expert_dtype xebit3_g16_v1 needs quantization_config.had_seed and hadamard_sign_sha256");
            c.had_seed = (uint64_t)q.at("had_seed").as_int();
            for (const auto& kv : q.at("hadamard_sign_sha256").obj) c.had_sign_sha.push_back({std::stoi(kv.first), kv.second.as_str()});
        }
    }
    c.vocab = (int)t.at("vocab_size").as_int();
    c.H = (int)t.at("hidden_size").as_int();
    c.inter = (int)t.at("moe_intermediate_size").as_int();
    c.n_layers = (int)t.at("num_hidden_layers").as_int();
    c.n_heads = (int)t.at("num_attention_heads").as_int();
    c.head_dim = (int)t.at("head_dim").as_int();
    c.rope_dim = (int)t.at("qk_rope_head_dim").as_int();
    c.q_lora = (int)t.at("q_lora_rank").as_int();
    c.o_lora = (int)t.at("o_lora_rank").as_int();
    c.o_groups = (int)t.at("o_groups").as_int();
    c.swiglu_limit = (float)t.at("swiglu_limit").as_double();
    c.norm_eps = (float)t.at("rms_norm_eps").as_double();
    c.rope_theta = t.at("rope_theta").as_double();
    c.compress_rope_theta = t.at("compress_rope_theta").as_double();
    const JsonVal& rs = t.at("rope_scaling");
    if (rs.at("rope_type").as_str() != "yarn") throw std::runtime_error("Fail-closed: rope_scaling.rope_type must be yarn");
    c.rope_factor = rs.at("factor").as_double();
    c.orig_seq = (int)rs.at("original_max_position_embeddings").as_int();
    c.beta_fast = (int)rs.at("beta_fast").as_int();
    c.beta_slow = (int)rs.at("beta_slow").as_int();
    c.E = (int)t.at("n_routed_experts").as_int();
    c.top_k = (int)t.at("num_experts_per_tok").as_int();
    c.norm_topk = t.at("norm_topk_prob").as_bool(true);
    c.route_scale = (float)t.at("routed_scaling_factor").as_double();
    c.window = (int)t.at("sliding_window").as_int();
    c.compress_ratios = int_list(t.at("compress_ratios"));
    c.kv_src = int_list(t.at("kv_source_layer_ids"));
    c.idx_src = int_list(t.at("index_source_layer_ids"));
    c.idx_heads = (int)t.at("index_n_heads").as_int();
    c.idx_dim = (int)t.at("index_head_dim").as_int();
    c.idx_topk = (int)t.at("index_topk").as_int();
    c.cand_src = t.has("candidate_source_layer_id") ? (int)t.at("candidate_source_layer_id").as_int() : -1;
    c.cand_blocks = t.has("candidate_topk_blocks") ? (int)t.at("candidate_topk_blocks").as_int() : 0;
    c.cand_bs = t.has("candidate_block_size") ? (int)t.at("candidate_block_size").as_int() : 0;
    c.hc = (int)t.at("hc_mult").as_int();
    c.sinkhorn = (int)t.at("hc_sinkhorn_iters").as_int();
    c.hc_eps = (float)t.at("hc_eps").as_double();
    if (t.has("engram_layer_ids")) {
        c.engram_layers = int_list(t.at("engram_layer_ids"));
        for (const auto& e : t.at("engram_num_embeddings").arr) c.engram_rows.push_back(e.as_int());
        c.engram_max_ngram = (int)t.at("engram_max_ngram_size").as_int();
        c.engram_heads = (int)t.at("engram_n_heads").as_int();
        c.engram_dim = (int)t.at("engram_head_dim").as_int();
    }
    if (t.has("eos_token_id")) c.eos = (int)t.at("eos_token_id").as_int();
    else if (root.has("eos_token_id")) c.eos = (int)root.at("eos_token_id").as_int();
    if (t.has("num_nextn_predict_layers")) c.dspark_n_layers = (int)t.at("num_nextn_predict_layers").as_int();
    if (t.has("dspark_block_size")) c.dspark_block_size = (int)t.at("dspark_block_size").as_int();
    if (t.has("dspark_noise_token_id")) c.dspark_noise_token_id = (int)t.at("dspark_noise_token_id").as_int();
    if (t.has("dspark_markov_rank")) c.dspark_markov_rank = (int)t.at("dspark_markov_rank").as_int();
    if (t.has("dspark_n_routed_experts")) c.dspark_E = (int)t.at("dspark_n_routed_experts").as_int();
    if (t.has("dspark_num_experts_per_tok")) c.dspark_top_k = (int)t.at("dspark_num_experts_per_tok").as_int();
    if (t.has("dspark_target_layer_ids")) c.dspark_target_layers = int_list(t.at("dspark_target_layer_ids"));
    const std::string sf = t.at("scoring_func").as_str();
    const std::string tm = t.has("topk_method") ? t.at("topk_method").as_str() : "noaux_tc";

    // geometry the kernels are written for: fail closed on anything else
    auto need = [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error("Fail-closed: deepseek_v41 " + what); };
    need(sf == "sqrtsoftplus" && tm == "noaux_tc", "router must be sqrtsoftplus / noaux_tc");
    need(t.at("n_shared_experts").as_int() == 1, "needs exactly one shared expert");
    need(c.head_dim == 512 && c.rope_dim == 64, "attention kernels need head_dim 512, qk_rope_head_dim 64");
    need(t.at("num_key_value_heads").as_int() == 1, "attention is MQA (num_key_value_heads 1)");
    need(c.vocab > 0 && c.H > 0 && c.inter > 0 && c.n_layers > 0 && c.n_heads > 0 && c.q_lora > 0 && c.o_lora > 0 && c.o_groups > 0,
         "positive model dimensions required");
    need(c.n_heads % 4 == 0 && (c.n_heads * c.head_dim) % (c.o_groups * 32) == 0, "n_heads / o_groups geometry");
    need(c.idx_heads == 32 && c.idx_dim == 128, "indexer kernels need 32 heads x 128");
    need(c.hc == 4 && c.sinkhorn >= 1, "mHC kernels need hc_mult 4");
    need(c.H % 256 == 0 && c.inter % 32 == 0 && c.q_lora % 32 == 0 && c.o_lora % 32 == 0, "hidden / lora sizes must be multiples of 32 (H of 256)");
    need(c.E >= c.top_k && c.E <= 512 && c.top_k >= 1 && c.top_k <= 16, "router supports E <= 512, top_k <= 16");
    need((int)c.compress_ratios.size() >= c.n_layers, "compress_ratios shorter than num_hidden_layers");
    need(c.window >= 1, "sliding_window");
    for (int l = 0; l < c.n_layers; ++l) need(c.compress_ratios[(size_t)l] >= 0 && c.compress_ratios[(size_t)l] <= 8, "compress ratio out of range");
    for (int s : c.idx_src) need(s >= 0 && s < c.n_layers && c.compress_ratios[(size_t)s] > 0, "index source out of range or without compression");
    for (int s : c.kv_src) need(s >= 0 && s < c.n_layers && c.compress_ratios[(size_t)s] > 0, "kv source out of range or without compression");
    if (c.cand_src >= 0) need(c.cand_src < c.n_layers && c.cand_blocks > 0 && c.cand_bs > 0 && std::count(c.idx_src.begin(), c.idx_src.end(), c.cand_src),
                              "candidate source must be a valid index source");
    // Validate exact active producer-consumer dependency chain across layers (not merely existence of an earlier source)
    {
        int active_kv_r = 0, active_idx_r = 0, active_idx_k_r = 0, active_cand_r = 0;
        for (int l = 0; l < c.n_layers; ++l) {
            const int r = c.compress_ratios[(size_t)l];
            const bool kvs = c.is_kv_src(l);
            const bool idxs = c.is_idx_src(l);
            if (kvs) active_kv_r = r;
            if (idxs && kvs) active_idx_k_r = r;
            if (idxs) {
                need(active_idx_k_r == r, "layer " + std::to_string(l) + " indexer active key-owner ratio mismatch");
                active_idx_r = r;
            }
            if (l == c.cand_src) active_cand_r = r;
            if (idxs && c.cand_src >= 0 && c.cand_src < l) {
                need(active_cand_r == r, "layer " + std::to_string(l) + " candidate mask ratio mismatch with cand_src");
            }
            if (r > 0) {
                need(active_kv_r == r, "layer " + std::to_string(l) + " active kv source ratio mismatch");
                need(active_idx_r == r, "layer " + std::to_string(l) + " active index source ratio mismatch");
            }
        }
    }
    if (c.is_exl3 || c.is_xefitq) {
        need(c.H % 128 == 0 && c.inter % 128 == 0 && c.q_lora % 128 == 0 && c.o_lora % 128 == 0 &&
             c.head_dim % 128 == 0 && (c.n_heads * c.head_dim / c.o_groups) % 128 == 0 && c.vocab % 128 == 0,
             "EXL3/XeFITQ requires 128-aligned projection dimensions");
    }
    if (c.expert_dtype == "xebit3_g16_v1") {
        need(c.H % 128 == 0 && c.inter % 128 == 0, "XeBit3 experts need hidden_size and moe_intermediate_size multiples of 128");
        for (int K : {c.H, c.inter}) {
            bool found = false;
            for (const auto& [k, sha] : c.had_sign_sha) found = found || (k == K && is_valid_sha256_hex(sha));
            need(found, "quantization_config.hadamard_sign_sha256 needs a SHA-256 for K=" + std::to_string(K));
        }
    }
    if (!c.engram_layers.empty()) {
        need(c.engram_layers.size() == c.engram_rows.size(), "engram_num_embeddings size");
        need(c.engram_dim == 256 && c.engram_heads * (c.engram_max_ngram - 1) * c.engram_dim % 32 == 0, "engram head_dim must be 256");
        need((size_t)c.engram_heads * (c.engram_max_ngram - 1) <= 64, "engram columns");
    }
    if (c.has_dspark_config()) {
        need(c.dspark_block_size >= 1 && c.dspark_block_size <= 8, "dspark_block_size must be 1..8");
        need(c.dspark_noise_token_id >= 0 && c.dspark_noise_token_id < c.vocab, "dspark_noise_token_id out of range");
        need(c.dspark_E >= c.dspark_top_k && c.dspark_E <= 512 && c.dspark_top_k >= 1 && c.dspark_top_k <= 16,
             "dspark expert geometry");
        need(c.dspark_markov_rank > 0 && c.dspark_markov_rank % 32 == 0, "dspark_markov_rank must be multiple of 32");
        for (int tl : c.dspark_target_layers) need(tl >= 0 && tl < c.n_layers, "dspark_target_layer_ids out of range");
    }
    return c;
}

bool DeepseekV41Config::is_kv_src(int l) const { return std::count(kv_src.begin(), kv_src.end(), l) > 0; }
bool DeepseekV41Config::is_idx_src(int l) const { return std::count(idx_src.begin(), idx_src.end(), l) > 0; }
int DeepseekV41Config::engram_index(int l) const {
    for (size_t i = 0; i < engram_layers.size(); ++i) if (engram_layers[i] == l) return (int)i;
    return -1;
}

// ------------------------------------------------------------------------------------------------------------
// construction
// ------------------------------------------------------------------------------------------------------------
DeepseekV41Model::DeepseekV41Model(const std::string& model_dir, const DeepseekV41Options& opt)
    : own_rt_(std::make_unique<L0Runtime>(opt.device)), rt_(own_rt_.get()), opt_(opt) { init(model_dir); }

DeepseekV41Model::DeepseekV41Model(L0Runtime& rt, const std::string& model_dir, const DeepseekV41Options& opt)
    : rt_(&rt), opt_(opt) { init(model_dir); }

DeepseekV41Model::DeepseekV41Model(DryRun, const std::string& model_dir, const DeepseekV41Options& opt)
    : dry_(true), opt_(opt) { init(model_dir); }

std::string DeepseekV41Model::validate(const std::string& model_dir, const DeepseekV41Options& opt) {
    DeepseekV41Model m(DryRun{}, model_dir, opt);
    return m.report_;
}

DeepseekV41Model::~DeepseekV41Model() {
    try { save_hot_profile(); } catch (...) {}
    if (cpu_cold_pool_) {
        cpu_cold_pool_->drain_noexcept();
        cpu_cold_pool_.reset();
    }
    prefetcher_.reset();
    pool_.reset();
    if (rt_) {
        try {
            if (use_bcs_) rt_->sync_bcs();
            rt_->sync();
            if (xefitq_) {
                xefitq_->release(rt_);
                xefitq_.reset();
            }
            if (h_x_cpu_) rt_->free_host(h_x_cpu_);
            if (h_cpu_acc_) rt_->free_host(h_cpu_acc_);
            if (d_cpu_acc_) rt_->free_device(d_cpu_acc_, d_cpu_acc_bytes_);
            if (h_embed_stage_) rt_->free_host(h_embed_stage_);
            if (d_embed_stage_) rt_->free_device(d_embed_stage_, (size_t)kEmbedHostStrip * (size_t)cfg_.H * 2u);
            if (d_embed_seq_ids_) rt_->free_device(d_embed_seq_ids_, (size_t)kEmbedHostStrip * 4u);
            for (auto& kv : scratch_) {
        if (!kv.second.lent && kv.second.p) {
            rt_->free_device(kv.second.p, kv.second.bytes);
            rt_->arg_cache_enabled_ = false;
            arg_rebind_mask_ = 0x7u;
        }
    }
            for (auto& d : dev_owned_) rt_->free_device(d.first, d.second);
            for (auto& ep : expert_pools_) {
                for (uint8_t* h : ep.host_chunks) rt_->free_host(h);
            }
            for (int l = 0; l < 2; ++l) {
                if (h_exl3_stage_[l]) {
                    if (h_exl3_stage_imported_[l]) rt_->free_imported_host(h_exl3_stage_[l], h_exl3_stage_cap_[l]);
                    else rt_->free_host(h_exl3_stage_[l]);
                }
            }
            free_prefetch_arena();
            if (h_moe_tok_) rt_->free_host(h_moe_tok_);
            if (h_moe_pid_) rt_->free_host(h_moe_pid_);
            if (h_moe_pw_) rt_->free_host(h_moe_pw_);
            if (h_moe_ord_) rt_->free_host(h_moe_ord_);
            if (h_moe_grp_) rt_->free_host(h_moe_grp_);
            for (int l = 0; l < 2; ++l) if (h_moe_ptab_[l]) rt_->free_host(h_moe_ptab_[l]);
            if (h_router_idx_) rt_->free_host(h_router_idx_);
            if (h_router_w_) rt_->free_host(h_router_w_);
            if (dspark_.h_stage) rt_->free_host(dspark_.h_stage);
            for (uint8_t* p : e_stage_codes_) if (p) rt_->free_host(p);
            for (uint8_t* p : e_stage_scales_) if (p) rt_->free_host(p);
            if (h_call_) rt_->free_host(h_call_);
            for (int l = 0; l < kWoaTabLanes; ++l)
                if (h_woa_tab_[l]) rt_->free_host(h_woa_tab_[l]);
            for (int l = 0; l < kExportPinLanes; ++l)
                if (h_export_pin_[l]) rt_->free_host(h_export_pin_[l]);
            if (inbox_.host) rt_->free_host(inbox_.host);
            if (d_ep_recv_) rt_->free_device(d_ep_recv_, ep_recv_bytes_);
            if (d_ep_flags_) rt_->free_device(d_ep_flags_, 64);
            if (d_ep_sync_) rt_->free_device(d_ep_sync_, 256);
            if (d_ep_peer_bufs_) rt_->free_device(d_ep_peer_bufs_, 2 * sizeof(uint64_t));
            if (d_ep_peer_flags_) rt_->free_device(d_ep_peer_flags_, 2 * sizeof(uint64_t));
            if (h_ep_host_) rt_->free_host(h_ep_host_);
            if (router_ev_) zeEventDestroy(router_ev_);
            if (router_ev_spare_) zeEventDestroy(router_ev_spare_);
            if (router_pool_) zeEventPoolDestroy(router_pool_);
            for (int l = 0; l < kWoaTabLanes; ++l)
                if (woa_ev_[l]) zeEventDestroy(woa_ev_[l]);
            if (woa_pool_) zeEventPoolDestroy(woa_pool_);
            if (link_ev_) zeEventDestroy(link_ev_);
            if (link_pool_) zeEventPoolDestroy(link_pool_);
        } catch (...) {}
    }
    for (int fd : shard_fd_buf_) ::close(fd);
    for (int fd : shard_fd_dir_) if (fd >= 0) ::close(fd);
    if (trace_fd_ >= 0) ::close(trace_fd_);
}

void DeepseekV41Model::ensure_exl3_host_stage(int lane, size_t bytes) {
    if (bytes <= h_exl3_stage_cap_[lane] && h_exl3_stage_[lane] != nullptr) return;
    if (h_exl3_stage_[lane]) {
        if (use_bcs_) rt_->sync_bcs();
        rt_->sync();
        if (h_exl3_stage_imported_[lane]) rt_->free_imported_host(h_exl3_stage_[lane], h_exl3_stage_cap_[lane]);
        else rt_->free_host(h_exl3_stage_[lane]);
        h_exl3_stage_[lane] = nullptr;
        h_exl3_stage_cap_[lane] = 0;
        h_exl3_stage_imported_[lane] = false;
    }
    const size_t new_cap = moe_align_up(std::max<size_t>(bytes, 16ULL << 20));
    uint8_t* p = static_cast<uint8_t*>(rt_->alloc_imported_host(new_cap));
    if (p != nullptr) {
        h_exl3_stage_[lane] = p;
        h_exl3_stage_cap_[lane] = new_cap;
        h_exl3_stage_imported_[lane] = true;
    } else {
        p = static_cast<uint8_t*>(rt_->alloc_host(new_cap, kMoeIoAlign));
        h_exl3_stage_[lane] = p;
        h_exl3_stage_cap_[lane] = new_cap;
        h_exl3_stage_imported_[lane] = false;
    }
}

void DeepseekV41Model::ensure_moe_host_bufs(size_t P_max) {
    if (P_max <= h_moe_cap_ && h_moe_tok_ != nullptr) return;
    const size_t new_cap = std::max<size_t>(P_max, 256);
    int32_t* n_tok = nullptr;
    int32_t* n_pid = nullptr;
    float*   n_pw  = nullptr;
    int32_t* n_ord = nullptr;
    int32_t* n_grp = nullptr;
    int32_t* n_ridx = nullptr;
    float*   n_rw   = nullptr;
    try {
        n_tok  = static_cast<int32_t*>(rt_->alloc_host(new_cap * sizeof(int32_t), 64));
        n_pid  = static_cast<int32_t*>(rt_->alloc_host(new_cap * sizeof(int32_t), 64));
        n_pw   = static_cast<float*>(rt_->alloc_host(new_cap * sizeof(float), 64));
        n_ord  = static_cast<int32_t*>(rt_->alloc_host(new_cap * sizeof(int32_t), 64));
        n_grp  = static_cast<int32_t*>(rt_->alloc_host(4 * new_cap * sizeof(int32_t), 64));
        n_ridx = static_cast<int32_t*>(rt_->alloc_host(new_cap * sizeof(int32_t), 64));
        n_rw   = static_cast<float*>(rt_->alloc_host(new_cap * sizeof(float), 64));
    } catch (...) {
        if (n_tok)  rt_->free_host(n_tok);
        if (n_pid)  rt_->free_host(n_pid);
        if (n_pw)   rt_->free_host(n_pw);
        if (n_ord)  rt_->free_host(n_ord);
        if (n_grp)  rt_->free_host(n_grp);
        if (n_ridx) rt_->free_host(n_ridx);
        if (n_rw)   rt_->free_host(n_rw);
        throw;
    }
    if (h_moe_cap_ > 0) {
        rt_->sync();
        if (h_moe_tok_)    rt_->free_host(h_moe_tok_);
        if (h_moe_pid_)    rt_->free_host(h_moe_pid_);
        if (h_moe_pw_)     rt_->free_host(h_moe_pw_);
        if (h_moe_ord_)    rt_->free_host(h_moe_ord_);
        if (h_moe_grp_)    rt_->free_host(h_moe_grp_);
        if (h_router_idx_) rt_->free_host(h_router_idx_);
        if (h_router_w_)   rt_->free_host(h_router_w_);
    }
    h_moe_tok_ = n_tok;
    h_moe_pid_ = n_pid;
    h_moe_pw_ = n_pw;
    h_moe_ord_ = n_ord;
    h_moe_grp_ = n_grp;
    h_router_idx_ = n_ridx;
    h_router_w_ = n_rw;
    h_moe_cap_ = new_cap;
}

namespace {
bool dsv41_prefers_256_grf(const char* name) {
    // Hardware [TS-PROFILE] Pareto filter on B70: wide-register BF16 XMX GEMMs and low-WG unrolled kernels
    // run faster at 256-GRF, while repack (1.13x), swiglu_rot_slab (1.24x), moe_combine (1.14x), hc_mix_split_p1 (1.08x),
    // rmsnorm (1.03x), rope (1.09x), engram_inject (1.26x), and fp8_xmx_gemm (1.31x) win at 128-GRF.
    return std::strcmp(name, "dsv41_bf16_linear_xmx") == 0 ||
           std::strcmp(name, "dsv41_bf16_linear_xmx_blk") == 0 ||
           std::strcmp(name, "dsv41_hc_pre") == 0 ||
           std::strcmp(name, "dsv41_router_mt_topk") == 0 ||
           std::strcmp(name, "dsv41_group_pairs") == 0;
}
} // namespace

ze_kernel_handle_t DeepseekV41Model::try_K(const char* name) {
    if (decode128_enable_ && mod_128_ != nullptr && !dsv41_prefers_256_grf(name)) {
        if (ze_kernel_handle_t k = rt_->try_get_kernel(mod_128_, name)) return k;
    }
    return mod_ ? rt_->try_get_kernel(mod_, name) : nullptr;
}

ze_kernel_handle_t DeepseekV41Model::K(const char* name) {
    auto f = k_fast_.find(name);
    if (f != k_fast_.end()) return f->second;
    auto it = k_.find(name);
    if (it != k_.end()) {
        k_fast_[name] = it->second;
        return it->second;
    }
    ze_kernel_handle_t k = nullptr;
    if (decode128_enable_ && mod_128_ != nullptr && !dsv41_prefers_256_grf(name)) {
        k = rt_->try_get_kernel(mod_128_, name);
    }
    if (k == nullptr) k = rt_->get_kernel(mod_, name);
    k_[name] = k;
    k_fast_[name] = k;
    return k;
}

void* DeepseekV41Model::buf(const char* name, size_t bytes, bool lendable) {
    bytes = std::max<size_t>(bytes, 64);
    auto f = buf_fast_.find(name);
    if (f != buf_fast_.end() && f->second->bytes >= bytes) return f->second->p;
    auto it = scratch_.find(name);
    if (it != scratch_.end() && it->second.bytes >= bytes) {
        buf_fast_[name] = &it->second;
        return it->second.p;
    }
    size_t old_bytes = 0;
    if (it != scratch_.end()) {
        old_bytes = it->second.bytes;
        const size_t old_needed = std::min(it->second.needed, it->second.bytes);
        scratch_growth_slop_ -= std::min(scratch_growth_slop_, it->second.bytes - old_needed);
        if (use_bcs_) rt_->sync_bcs();
        rt_->sync();
        exl3_prep_ = Exl3PrepState{};   // the rotated-input scratch may be the buffer replaced here
        const ScratchBuf old = it->second;
        if (old.lent && old.p) {
            // Keep the freed lent region reusable (first-fit), so a growing buffer never permanently leaks the loan.
            const size_t off = (size_t)((uint8_t*)old.p - loan_.base);
            loan_.holes.push_back({off, old.bytes});
            std::sort(loan_.holes.begin(), loan_.holes.end());
            std::vector<std::pair<size_t, size_t>> merged;
            for (const auto& h : loan_.holes) {
                if (!merged.empty() && merged.back().first + merged.back().second >= h.first) {
                    const size_t end = std::max(merged.back().first + merged.back().second, h.first + h.second);
                    merged.back().second = end - merged.back().first;
                } else {
                    merged.push_back(h);
                }
            }
            loan_.holes.swap(merged);
        } else if (!old.lent && old.p) {
            rt_->free_device(old.p, old.bytes);
            rt_->arg_cache_enabled_ = false;
            arg_rebind_mask_ = 0x7u;
        }
        it->second = ScratchBuf{};   // keep entry in place so buf_fast_ pointers stay valid
    }
    size_t alloc_bytes = bytes;
    if (!lendable && old_bytes > 0) {
        // Grow geometrically to avoid a sync+realloc on every one-row/token size bump, but keep the aggregate
        // over-allocation explicitly bounded so prefill_scratch_bytes() remains a real upper bound.
        const size_t want = std::max(bytes, std::min<size_t>(old_bytes * 2u, bytes + (size_t)(4u << 20)));
        const size_t spare = kDsScratchGrowthBudgetBytes - std::min(scratch_growth_slop_, kDsScratchGrowthBudgetBytes);
        alloc_bytes = bytes + std::min(want - bytes, spare);
    }
    scratch_growth_slop_ += alloc_bytes - bytes;
    ScratchBuf b{nullptr, alloc_bytes, false, bytes};
    if (lendable && loan_.base) {
        for (size_t hi = 0; hi < loan_.holes.size(); ++hi) {
            const size_t h_off = loan_.holes[hi].first, h_end = h_off + loan_.holes[hi].second;
            const size_t off = (h_off + 4095) & ~(size_t)4095;
            if (off + bytes > h_end) continue;
            b.p = loan_.base + off;
            b.lent = true;
            const size_t tail_off = off + bytes, tail_bytes = h_end - tail_off;
            std::vector<std::pair<size_t, size_t>> next;
            for (size_t hj = 0; hj < loan_.holes.size(); ++hj) {
                if (hj == hi) {
                    if (off > h_off) next.push_back({h_off, off - h_off});
                    if (tail_bytes > 0) next.push_back({tail_off, tail_bytes});
                } else {
                    next.push_back(loan_.holes[hj]);
                }
            }
            loan_.holes.swap(next);
            break;
        }
        if (!b.p) {
            const size_t off = (loan_.used + 4095) & ~(size_t)4095;
            if (off + bytes <= loan_.cap) {
                b.p = loan_.base + off;
                b.lent = true;
                loan_.used = off + bytes;
            }
        }
    }
    if (!b.p) b.p = rt_->alloc_device(b.bytes, 256);   // freed on regrow, by drop_scratch() and in the destructor
    vram_hwm_ = std::max<uint64_t>(vram_hwm_, rt_->alloc_device_bytes_);
    ScratchBuf& slot = scratch_[name];   // in place: front-cache pointers to this entry stay valid
    slot = b;
    buf_fast_[name] = &slot;
    return b.p;
}

void DeepseekV41Model::drop_scratch() {
    if (use_bcs_) rt_->sync_bcs();
    rt_->sync();
    drain_prob_banks();
    for (auto& kv : scratch_) {
        if (!kv.second.lent && kv.second.p) {
            rt_->free_device(kv.second.p, kv.second.bytes);
            rt_->arg_cache_enabled_ = false;
        }
    }
    scratch_.clear();
    buf_fast_.clear();
    scratch_growth_slop_ = 0;
    // per-call pointers into the scratch
    exl3_prep_ = Exl3PrepState{};
    sh_.topk = sh_.keep = nullptr;
    for (auto& sl : slots_) sl.sh.topk = sl.sh.keep = nullptr;
    dspark_.d_main_hidden = nullptr;
    dspark_.main_hidden_cap = 0;
    dspark_.main_hidden_rows = 0;
    wo_a_slot_scratch_ = nullptr;
    wo_a_slot_layer_ = -1;
    wo_a_tab_dev_ = nullptr;
}

uint64_t DeepseekV41Model::runtime_margin_bytes() const {
    // L0Runtime::check_vram_budget enforces the global margin; an explicit per-model reserve can only add to it.
    const uint64_t g = vram_reserve_bytes();
    return opt_.vram_reserve_bytes > g ? opt_.vram_reserve_bytes : g;
}

uint64_t DeepseekV41Model::expert_slab_bytes() const {
    uint64_t n = 0;
    for (const auto& ep : expert_pools_) n += (uint64_t)(ep.vram_slots + ep.prob_slots) * ep.slot_bytes;
    return n;
}

int DeepseekV41Model::total_vram_slots() const {
    int n = 0;
    for (const auto& ep : expert_pools_) n += ep.vram_slots;
    return n;
}

int DeepseekV41Model::probation_slots() const {
    int n = 0;
    for (const auto& ep : expert_pools_) n += ep.prob_slots;
    return n;
}

uint64_t DeepseekV41Model::vram_free_without_scratch() const {
    uint64_t scratch = 0;
    for (const auto& kv : scratch_) if (!kv.second.lent) scratch += kv.second.bytes;
    const uint64_t used = rt_->alloc_device_bytes_ - scratch;
    const uint64_t margin = runtime_margin_bytes();   // L0Runtime::check_vram_budget keeps this much free
    return rt_->total_vram_bytes_ > used + margin ? rt_->total_vram_bytes_ - used - margin : 0;
}

// ------------------------------------------------------------------------------------------------------------
// Scratch bounds and pool sizing (helpers shared by the model and the pipeline planner).
// ------------------------------------------------------------------------------------------------------------
namespace {

uint64_t align_up_ll(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// Split-KV attention partials (src/dsv41_sa_split.hpp) at their largest: kMaxVerify rows and the longest index list of
// a call of that class, the window plus the indexer top-k (decode, verify) or plus the draft block (DSpark).
Dsv41SaSplitPlan ds_sa_split_max_plan(const DeepseekV41Config& c) {
    const int keys = c.window + std::max(c.idx_topk, std::max(c.dspark_block_size, 1));
    return dsv41_sa_split_plan(kDsv41SaSplitMaxRows, c.n_heads, c.head_dim, keys);
}

}  // namespace

uint64_t ds_scratch_bound_bytes(const DsScratchParams& p) {
    const auto& c = *p.cfg;
    const uint64_t win = (uint64_t)c.window;
    const uint64_t B = (uint64_t)(c.dspark_block_size > 0 ? c.dspark_block_size : 1);
    const uint64_t s = std::max<uint64_t>({(uint64_t)std::max(p.rows, 1), (p.dspark_layers ? B : 1)});
    const uint64_t ctx = (uint64_t)std::max(p.ctx_end, p.rows);
    const uint64_t H = (uint64_t)c.H, I = (uint64_t)c.inter, hd = (uint64_t)c.head_dim, hc = (uint64_t)c.hc;
    const uint64_t D = (uint64_t)c.n_heads * hd, ql = (uint64_t)c.q_lora;
    const uint64_t og = (uint64_t)std::max(1, c.o_groups), ol = og * (uint64_t)c.o_lora;
    const uint64_t ih = (uint64_t)c.idx_heads, id = (uint64_t)c.idx_dim;
    const uint64_t cand_nb = c.cand_bs > 0 ? (ctx + (uint64_t)c.cand_bs - 1) / (uint64_t)c.cand_bs : 0;
    const uint64_t q = std::min<uint64_t>(s, 512);   // query, expert, shared-expert and engram tiles
    const uint64_t tap_rows = (p.dspark_taps || p.dspark_layers) ? std::min<uint64_t>(s, win) : 0;
    const uint64_t lin_rows = std::max<uint64_t>(q, p.dspark_layers ? tap_rows : 0);
    const uint64_t k = (uint64_t)std::max(p.max_top_k, 1);
    const uint64_t E = (uint64_t)std::max(p.max_experts, 1);
    uint64_t kmax = std::max({H, I, ql, ol, D / og});
    uint64_t engram = 0;
    if (p.has_engram) {
        const uint64_t cols = (uint64_t)c.engram_heads * (uint64_t)std::max(0, c.engram_max_ngram - 1);
        const uint64_t rows_e = q * (uint64_t)c.engram_heads * (uint64_t)std::max(0, c.engram_max_ngram - 1);
        const uint64_t e_N = H * (hc + 1), e_K = cols * (uint64_t)c.engram_dim;
        engram = rows_e * (256 + DsEngramStore::kScaleBytes + 256 * 2) + q * e_N * 2;
        kmax = std::max(kmax, e_K);
    }
    const uint64_t P = s * k;
    uint64_t b = 0;
    // stream state: ids, pm_a/pm_b, h (updated in place), window index, mHC mixes, x_a/x_n/x_sub
    b += s * (4 + hc * 8 + hc * H * 2 + win * 4 + 176 + 3 * H * 2);
    // Split-D mHC partials [16, 32, 25] FP32 (verify/backbone) + [8, 32, 25] FP32 (DSpark block).
    b += (uint64_t)kDsHcSplitMaxRows * kDsHcSplitMaxG * (uint64_t)kDsHcMixVals * 4 +
         (uint64_t)8 * kDsHcSplitMaxG * (uint64_t)kDsHcMixVals * 4;
    // A later prefill chunk may hold both window tables: layers that continue their ring, and decoder layers a YOCO row
    // plan starts inside it. Not at verify size: the non-loan headroom stays as it was, and two tables of at most
    // kMaxVerify rows fit the slack below.
    if (p.chunked && s > (uint64_t)DeepseekV41Model::kMaxVerify) b += s * win * 4 + 64;
    // dense linears over all rows (wkv, compressor): INT8 + FP16 activations, fp32 staging, FP8 codes and scales
    b += s * (H + 2 * (H / 128) * 4 + H * 2 + hd * 2 + H + H / 32);
    // attention over all rows: at_kvr/at_kv, at_kv_cat, cp_raw/cp_lat, cp_kvf/cp_scf (+ ratio carry), cp_vkv/cp_vsc,
    // index keys, top-k, candidate mask
    b += s * hd * 2 * 2 + (p.chunked ? (s + win) * hd * 2 : 0);
    b += s * hd * 2 * 2 + (s + 8) * hd * 4 * 2 + (p.chunked ? s * hd * 4 * 2 : 0);
    b += s * id * 2 * 2 + s * (uint64_t)std::max(1, c.idx_topk) * 4 + s * cand_nb;
    // query tiles: at_qa/at_qr, at_q/at_o, at_qrq/at_qrs, ix_q, ix_w, ix_bscore, at_wa, at_o_slice/at_wa_slice, at_oq/at_os,
    // wo_grp_a/wo_grp_ids/wo_grp_perm/tiles (+ wo_grp_tables: at most 4 tiles of 128 rows per group)
    b += q * (ql * 2 * 2 + D * 2 * 2 + ql + ql / 32 + ih * id * 2 + ih * 2 + cand_nb * 4 + ol * 2 + D / og * 2 +
              (uint64_t)c.o_lora * 2 + D + D / 32 + D * 2 + og * 4 * 2) + og * 4 * 3 * 4 + 4;
    // Grouped wo_a prefill (INT8/strip): per-pair INT8 activations [P, K], Sx/Xhat and the BF16 pair output [P, N].
    {
        const uint64_t woa_P = q * og, woa_K = D / og;
        if (woa_K > 0) b += woa_P * (woa_K + (woa_K / 128) * 4 + 4) + q * ol * 2;
    }
    b += (q + 7) / 8 * 8 * ih * id * 2;                     // ix_qt: indexer queries in DPAS A-tile order
    {
        const Dsv41SaSplitPlan sp = ds_sa_split_max_plan(c);   // at_sa_o / at_sa_ml, allocated at this size for any rows
        b += sp.o_bytes + sp.ml_bytes;
    }
    b += std::max<uint64_t>(32ull << 20, 16 * ctx * 4);   // ix_score: 32 MiB per tile, 16 rows at least
    // tile linears (q-tile, shared expert, engram, DSpark seed): INT8 + FP16 activations and the L2-strip scratch
    b += lin_rows * kmax * 3 + exl3_dp_scratch_bytes();
    if (p.exl3_moe) b += 1ull << 20;   // split-K dense partials / bf16->f32 staging
    // MoE: routes and pairs, shared-expert tiles, shared output, router-trace predictions, FP8 activations
    b += P * 4 * 6 + 3 * q * I * 2 + s * H * 2 + s * 16 * 4 * 2 + s * H + s * H / 32;
    b += s * E * 4;   // moe_router_score, including the small-batch path
    b += s * std::min<uint64_t>(E, 16) * 8;   // opt-in near-tie cache-route fetch tables (moe_idx/moe_w)
    if (p.exl3_moe) {
        // Grouped decode/verify/draft (S <= 16): per-pair activations, gates, output and grouping tables.
        b += std::min<uint64_t>(s, DeepseekV41Model::kMaxVerify) * k * (6 * H + 8 * I + 16);
    }
    if (p.exl3_moe && s > 16) {
        constexpr Dsv41MoeLimits kLimits{4096, 512, 8};   // DeepseekV41Model::kGroupedPrefillLimits
        Dsv41MoePlan bound;
        bound.max_np = bound.max_q = std::min<uint64_t>(P, kLimits.max_pairs);
        bound.max_dec = std::min(bound.max_np, kLimits.max_dec_rows);
        const int strip_fit = std::max(1, (int)(kDsv41MoeStripMaxBytes / std::max<size_t>(1u, (size_t)c.H * (size_t)c.inter)));
        bound.max_items = std::min(bound.max_np, std::min(kLimits.max_strip_items, strip_fit));
        // Slot and token per pair, at most one strip item and four tile fields per pair.
        b += dsv41_moe_scratch_sizes(bound, c.H, c.inter).total() + P * 7 * 4;
    }
    if (p.exl3_moe) {
        // ensure_resident cold path: up to kChunkExperts (12) raw experts per lane, 2 lanes when BCS overlaps reads.
        b += p.largest_exl3_slot * std::min<uint64_t>(P, p.use_bcs ? 2 * 12 : 12);
        b += s * H * 4 + q * (H * 2 * 2 + I * 2 * 3);   // fp32 accumulator + per-expert tiles
    }
    if (p.other_moe) b += P * (I * 2 * 3 + I + I / 32 + H * 2 + I * 4 + 12) + s * H * (2 + 4) + E * 12;
    b += engram;
    if (p.exl3_moe && s > 16) {
        // Grouped wo_a prefill (rows > 16 only): one slot-layout copy of the G wo_a slices (worst-case EXL3 bitrate)
        // and the constant table buffer; allocated lazily through buf() so they are never part of the decode headroom.
        const int G = c.o_groups, N = c.o_lora, Kd = (G > 0 && c.n_heads > 0 && c.head_dim > 0) ? c.n_heads * c.head_dim / G : 0;
        if (G >= 1 && G <= 16 && N > 0 && Kd > 0 && (Kd % 128 == 0) && (N % 128 == 0)) {
            const uint64_t wbytes = (uint64_t)exl3_supertile_words(Kd, N, 12) * 4u;
            const uint64_t slot = ((wbytes + 255) & ~(uint64_t)255) + (((uint64_t)Kd * 2 + 255) & ~(uint64_t)255) +
                                  (((uint64_t)N * 2 + 255) & ~(uint64_t)255);
            b += (uint64_t)G * slot + dsv41_woa_table_capacity(G);
        }
    }
    // Multi-slot batched decode per-slot top-k / candidate-mask slices (forward_slots). forward_slots is a
    // decode-only path capped at kMaxVerify rows; large prefill chunks never allocate these per-slot slices.
    if (s > 1 && s <= (uint64_t)DeepseekV41Model::kMaxVerify && c.idx_topk > 0)
        b += s * ((uint64_t)std::max(1, c.idx_topk) * 4 + cand_nb + 128);
    // Output head (one row; verify adds the extra rows in ds_scratch_headroom_bytes).
    b += (uint64_t)c.vocab * 4 + (uint64_t)c.vocab * 2;
    // DSpark taps and seed / draft / propose scratch.
    if (p.dspark_taps || p.dspark_layers) {
        const uint64_t n_targets = (uint64_t)c.dspark_target_layers.size();
        b += tap_rows * (hc * 4 + H * 2 * 2);               // ds_mean_pm, ds_mean_tmp
        if (p.dspark_layers) {
            b += tap_rows * n_targets * H * 2;              // ds_main_hidden (non-lendable)
            b += tap_rows * H * 2;                          // ds_tap_imp
            b += tap_rows * H * 2 * 2;                      // dspark_seed ds_mx_raw / ds_mx
            b += (uint64_t)c.vocab * 4 * (B + 1);           // ds_logits [B, V] + ds_mk_bias [V]
            b += B * H * 2 * 3;                             // ds_xcol/ds_xnrm + the second hcH copy of ds_h_a/b
            b += B * (uint64_t)c.vocab * 2;                 // out_f32 bf16 staging for M <= 16
            b += (uint64_t)c.dspark_markov_rank * 2;
            // chained DSpark blocks: ds_chain_kv (draft KV of every block) + ds_chain_bak (ring rows they replace)
            b += 2ull * (uint64_t)c.dspark_n_layers * (uint64_t)ds_dspark_chain_rows((int)B) * hd * 2;
        }
    }
    b += 1ull << 20;   // alignment slack across buf() names
    return b + b / 10 + kDsScratchGrowthBudgetBytes;   // bounded geometric-regrowth slack in buf()
}

uint64_t ds_scratch_headroom_bytes(const DsScratchParams& p, int max_verify_rows) {
    DsScratchParams q = p;
    q.rows = max_verify_rows;
    q.chunked = true;
    const auto& c = *p.cfg;
    uint64_t b = ds_scratch_bound_bytes(q);
    // all_logits verify (S <= max_verify_rows) adds the extra logits/last rows over the one-row bound.
    b += (uint64_t)(max_verify_rows - 1) * ((uint64_t)c.vocab * 4 + 2 * (uint64_t)c.H * 2);
    // The loan keep-free slack used to be added here as well as in prefill_loan_need_bytes(), which cancelled out
    // of the prefill slot count while permanently withholding 256 MiB from the expert slab.
    return align_up_ll(b, 1ull << 20);
}

std::vector<int> ds_pack_expert_slots(const std::vector<DsPoolDemand>& pools, uint64_t cap_bytes) {
    const int n = (int)pools.size();
    std::vector<int> slots((size_t)n, 0);
    if (n == 0) return slots;
    uint64_t total_need = 0, one_each = 0;
    for (const auto& d : pools) {
        total_need += d.slot_bytes * (uint64_t)d.total_experts;
        one_each += d.slot_bytes;
    }
    if (total_need <= cap_bytes) {
        for (int i = 0; i < n; ++i) slots[(size_t)i] = pools[(size_t)i].total_experts;
        return slots;
    }
    uint64_t used = 0;
    if (cap_bytes >= one_each && one_each > 0) {
        for (int i = 0; i < n; ++i) {
            slots[(size_t)i] = 1;
            used += pools[(size_t)i].slot_bytes;
        }
    }
    // Proportional share of the remaining capacity by remaining expert bytes (integer math, never over cap).
    uint64_t rem_need = 0;
    for (int i = 0; i < n; ++i) {
        const auto& d = pools[(size_t)i];
        if (d.slot_bytes == 0) continue;
        rem_need += d.slot_bytes * (uint64_t)std::max(0, d.total_experts - slots[(size_t)i]);
    }
    const uint64_t cap_left = cap_bytes > used ? cap_bytes - used : 0;
    if (rem_need > 0) {
        const uint64_t extra_cap = std::min(cap_left, rem_need);
        for (int i = 0; i < n; ++i) {
            const auto& d = pools[(size_t)i];
            if (d.slot_bytes == 0) continue;
            const int room = std::max(0, d.total_experts - slots[(size_t)i]);
            const uint64_t pneed = d.slot_bytes * (uint64_t)room;
#if defined(_MSC_VER) && !defined(__clang__)
            const uint64_t share = (uint64_t)((double)extra_cap * ((double)pneed / (double)rem_need));
#else
            const uint64_t share = (uint64_t)(((unsigned __int128)extra_cap * pneed) / rem_need);
#endif
            const int add = (int)std::min<uint64_t>((uint64_t)room, share / d.slot_bytes);
            slots[(size_t)i] += add;
            used += (uint64_t)add * d.slot_bytes;
        }
    }
    // Tight packing: fill every remaining whole slot, smallest slot first so the leftover buys the most experts.
    while (true) {
        int best = -1;
        for (int i = 0; i < n; ++i) {
            const auto& d = pools[(size_t)i];
            if (d.slot_bytes == 0 || slots[(size_t)i] >= d.total_experts) continue;
            if (d.slot_bytes > cap_bytes - used) continue;
            if (best < 0 || d.slot_bytes < pools[(size_t)best].slot_bytes) best = i;
        }
        if (best < 0) break;
        ++slots[(size_t)best];
        used += pools[(size_t)best].slot_bytes;
    }
    return slots;
}

// The pool that lends: the offloading pool that can lend the most bytes. It keeps at least one layer's experts
// (a MoE wave never needs more slots than that), and a loan takes at most kLoanSlabShare of the stage's slab.
DeepseekV41Model::LoanPool DeepseekV41Model::loan_pool() const {
    // Prefill streams every layer's experts through the slab once, so slots beyond one layer's worth are idle during
    // a chunk; lend up to 85% of the slab (by_wave still keeps one full layer's slots). begin_prefill_loan() still
    // loans only the exact slot count prefill_loan_need_bytes() asks for, and evicts the coldest contiguous window
    // with warm experts demoted to the host tier so the decode working set survives.
    constexpr double kLoanSlabShare = 0.85;
    uint64_t slab_bytes = 0;
    for (const auto& ep : expert_pools_) slab_bytes += (uint64_t)ep.vram_slots * ep.slot_bytes;
    LoanPool best;
    uint64_t best_bytes = 0;
    for (int pi = 0; pi < (int)expert_pools_.size(); ++pi) {
        const ExpertPool& ep = expert_pools_[(size_t)pi];
        if (!ep.vram_idx) continue;   // all resident: an evicted expert could not be fetched again
        int e_max = 0;
        for (int l = lb_; l < le_; ++l)
            if (L_[(size_t)l].pool_id == pi) e_max = std::max(e_max, ep_layer_local_experts(L_[(size_t)l]));
        for (const Layer& ml : dspark_.layers) if (ml.pool_id == pi) e_max = std::max(e_max, ep_layer_local_experts(ml));
        const int by_wave = ep.vram_slots - e_max;
        const int by_share = (int)((double)slab_bytes * kLoanSlabShare / (double)ep.slot_bytes);
        const int n = std::max(0, std::min(by_wave, by_share));
        if ((uint64_t)n * ep.slot_bytes > best_bytes) {
            best = {pi, n};
            best_bytes = (uint64_t)n * ep.slot_bytes;
        }
    }
    return best;
}

uint64_t DeepseekV41Model::prefill_loan_cap_bytes() const {
    const LoanPool lp = loan_pool();
    return lp.pool < 0 ? 0 : (uint64_t)lp.max_slots * expert_pools_[(size_t)lp.pool].slot_bytes;
}

uint64_t DeepseekV41Model::prefill_loan_need_bytes(int rows, bool chunked, int ctx_end) const {
    const uint64_t scratch = prefill_scratch_bytes(rows, chunked, ctx_end);
    const uint64_t free_b = vram_free_without_scratch();
    // The runtime margin is already excluded. Only a loan needs extra slack
    // for slab fragmentation; don't split a prefill that fits without one. The scratch bound itself carries 10%
    // plus 1 MiB of padding, so the loan needs no extra keep-free term (which would only duplicate the headroom
    // reserve subtracted from the expert slab).
    return scratch > free_b ? scratch - free_b : 0;
}

// Upper bound of the scratch one call allocates through buf(). The helper follows every buf() call site, including
// S > 16 grouped prefill, grouped decode/verify/draft, and the DSpark drafter and its target taps. Test G10 checks the
// bound against the real high-water mark; the [tiers] line reports both on the real model.
uint64_t DeepseekV41Model::prefill_scratch_bytes(int rows, bool chunked, int ctx_end) const {
    return ds_scratch_bound_bytes(scratch_params(rows, chunked, ctx_end, false));
}

DsScratchParams DeepseekV41Model::scratch_params(int rows, bool chunked, int ctx_end, bool assume_offload) const {
    const auto& c = cfg_;
    DsScratchParams p;
    p.cfg = &c;
    p.rows = rows;
    p.chunked = chunked;
    p.ctx_end = ctx_end;
    p.use_bcs = use_bcs_;
    p.max_top_k = 1;
    p.max_experts = 1;
    bool stage_has_engram = false;
    for (int l = lb_; l < le_; ++l) {
        const Layer& y = L_[(size_t)l];
        p.max_top_k = std::max(p.max_top_k, y.top_k);
        p.max_experts = std::max(p.max_experts, y.n_experts > 0 ? y.n_experts : c.E);
        (y.expert_fmt == Layer::ExpertFmt::Exl3 ? p.exl3_moe : p.other_moe) = true;
        if (y.engram >= 0) stage_has_engram = true;
    }
    for (const Layer& ml : dspark_.layers) {
        p.max_top_k = std::max(p.max_top_k, ml.top_k);
        p.max_experts = std::max(p.max_experts, ml.n_experts);
        (ml.expert_fmt == Layer::ExpertFmt::Exl3 ? p.exl3_moe : p.other_moe) = true;
    }
    for (const auto& ep : expert_pools_) {
        if ((ep.vram_idx || assume_offload) && ep.fmt == Layer::ExpertFmt::Exl3)
            p.largest_exl3_slot = std::max<uint64_t>(p.largest_exl3_slot, ep.slot_bytes);
    }
    p.has_engram = stage_has_engram;
    const bool last_stage = le_ == c.n_layers;
    p.dspark_layers = dspark_.loaded;
    p.dspark_taps = opt_.load_dspark && c.has_dspark_config() && !c.dspark_target_layers.empty() &&
                    (dspark_.loaded || !last_stage);
    return p;
}

void DeepseekV41Model::begin_prefill_loan(int rows, bool chunked, int ctx_end) {
    end_prefill_loan();
    drop_scratch();
    const LoanPool lp = loan_pool();
    if (lp.pool < 0 || lp.max_slots <= 0) return;
    ExpertPool& ep = expert_pools_[(size_t)lp.pool];
    const uint64_t need = prefill_loan_need_bytes(rows, chunked, ctx_end);
    const int want = opt_.prefill_loan_slots >= 0 ? opt_.prefill_loan_slots
                                                   : (int)((need + ep.slot_bytes - 1) / ep.slot_bytes);
    const int n = std::min(want, lp.max_slots);
    // Fail closed before evicting any cached expert: the loan + free headroom must hold the whole scratch bound.
    if ((uint64_t)std::max(0, n) * ep.slot_bytes < need) {
        char msg[512];
        std::snprintf(msg, sizeof(msg),
                      "Fail-closed: deepseek_v41 prefill scratch needs %.1f MiB over free VRAM, but %d loan slot(s) of "
                      "%.2f MiB cover %.1f MiB (pool cap %d slots; reduce --prefill-chunk or --max-seq)",
                      need / 1048576.0, n, ep.slot_bytes / 1048576.0,
                      (double)std::max(0, n) * (double)ep.slot_bytes / 1048576.0, lp.max_slots);
        throw std::runtime_error(msg);
    }
    if (n <= 0) return;
    ++epoch_;
    const auto& ftab = ep.vram_idx->freq_table();
    // Pick the contiguous window of n slots with the lowest total LFU weight, so the hottest decode slots stay in
    // VRAM (ties prefer the tail, where warm_start_hot_profile placed the lower-ranked experts).
    int slot0 = ep.vram_slots - n;
    if (n < ep.vram_slots) {
        uint64_t cost = 0;
        for (int s = 0; s < n; ++s) {
            const int k = ep.vram_idx->key_of(s);
            if (k >= 0) cost += ftab[(size_t)k];
        }
        uint64_t best = cost;
        int best_s0 = 0;
        for (int s0 = 1; s0 + n <= ep.vram_slots; ++s0) {
            const int kout = ep.vram_idx->key_of(s0 - 1);
            if (kout >= 0) cost -= ftab[(size_t)kout];
            const int kin = ep.vram_idx->key_of(s0 + n - 1);
            if (kin >= 0) cost += ftab[(size_t)kin];
            if (cost <= best) {
                best = cost;
                best_s0 = s0;
            }
        }
        slot0 = best_s0;
    }
    // Evict the chosen slots, demoting warm experts to a free or strictly colder host slot instead of discarding them
    // so the decode working set survives the prefill loan, and hold the slots out of the cache.
    for (int s = slot0; s < slot0 + n; ++s) {
        const int key = ep.vram_idx->key_of(s);
        if (key >= 0) {
            ep.vram_idx->evict_key(key);
            if (ep.host_idx && ep.host_idx->lookup(key) < 0) {
                int hs = ep.host_idx->take_free();
                if (hs < 0) {
                    const uint16_t ev_freq = ftab[(size_t)key];
                    if (ev_freq > 0) {
                        const uint16_t max_vf = (uint16_t)(ev_freq - 1);
                        hs = ep.host_idx->take_victim_lfu(epoch_, 4096, nullptr, &ftab, max_vf);
                    }
                }
                if (hs >= 0) {
                    ep.host_idx->assign(hs, key);
                    ep.host_idx->pin(hs, epoch_);
                    rt_->d2h(ep.host_chunks[(size_t)hs / 256] + (size_t)(hs % 256) * ep.slot_bytes,
                             (const uint8_t*)ep.slab + (size_t)s * ep.slot_bytes, ep.slot_bytes);
                    ++tc_.host_demotes;
                }
            }
        }
        ep.vram_idx->acquire_hold(s);
    }
    rt_->sync();
    loan_ = SlabLoan{};
    loan_.pool = lp.pool;
    loan_.slot0 = slot0;
    loan_.n_slots = n;
    loan_.base = (uint8_t*)ep.slab + (size_t)slot0 * ep.slot_bytes;
    loan_.cap = (size_t)n * ep.slot_bytes;
    loan_est_bytes_ = prefill_scratch_bytes(rows, chunked, ctx_end);
    ++tc_.loans;
    tc_.loan_slots_max = std::max<uint64_t>(tc_.loan_slots_max, (uint64_t)n);
}

void DeepseekV41Model::end_prefill_loan(bool rehydrate) {
    if (loan_.n_slots == 0) return;
    if (use_bcs_) rt_->sync_bcs();
    rt_->sync();
    drain_prob_banks();
    uint64_t own = 0;
    for (auto it = scratch_.begin(); it != scratch_.end();) {
        if (it->second.lent) { it = scratch_.erase(it); continue; }
        own += it->second.bytes;
        ++it;
    }
    exl3_prep_ = Exl3PrepState{};   // lent scratch is gone
    buf_fast_.clear();              // it pointed at erased entries too
    wo_a_slot_scratch_ = nullptr;   // may live in the loan
    wo_a_slot_layer_ = -1;
    wo_a_tab_dev_ = nullptr;
    tc_.loan_peak_bytes = std::max<uint64_t>(tc_.loan_peak_bytes, own + loan_.used);
    tc_.loan_est_bytes = std::max<uint64_t>(tc_.loan_est_bytes, loan_est_bytes_);
    sh_.topk = sh_.keep = nullptr;   // may point into the loan
    ExpertPool& ep = expert_pools_[(size_t)loan_.pool];
    for (int s = loan_.slot0; s < loan_.slot0 + loan_.n_slots; ++s) {
        // A cache reset after an I/O error clears the holds; a key mapped here since then lost its data to the scratch.
        if (ep.vram_idx->key_of(s) >= 0) ep.vram_idx->evict_key(ep.vram_idx->key_of(s));
        if (ep.vram_idx->hold_count(s) > 0) ep.vram_idx->release_hold(s);
    }
    loan_ = SlabLoan{};
    if (!rehydrate || !loan_rehydrate_ || ep.fmt != Layer::ExpertFmt::Exl3 || !ep.host_idx) return;
    // XE_DSV41_LOAN_REHYDRATE: the loan left its slots empty. Refill the free persistent slots with the hottest RAM-tier
    // experts now (RAM -> VRAM on the copy engine, no checkpoint read) instead of one NVMe miss at a time in decode.
    // Both queues are drained above, so nothing queued still reads a slot or host slot the plan reuses. The compute
    // list waits for the last copy before any later kernel can read a rehydrated slot.
    ++epoch_;
    const std::vector<DsRehydrateItem> plan = ds_plan_loan_rehydrate(*ep.vram_idx, *ep.host_idx, epoch_, ep.vram_slots);
    if (plan.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        if (use_bcs_) {
            ze_event_handle_t ev = rt_->copy_event(kEvRehydrate);
            rt_->event_host_reset(ev);
            for (size_t i = 0; i < plan.size(); ++i) {
                const auto& it = plan[i];
                const uint8_t* hsrc = ep.host_chunks[(size_t)it.hs / 256] + (size_t)(it.hs % 256) * ep.slot_bytes;
                rt_->h2d_bcs((uint8_t*)ep.slab + (size_t)it.vs * ep.slot_bytes, hsrc, ep.slot_bytes,
                             i + 1 == plan.size() ? ev : nullptr);
            }
            rt_->ccs_wait(ev);
        } else {
            for (const auto& it : plan) {
                const uint8_t* hsrc = ep.host_chunks[(size_t)it.hs / 256] + (size_t)(it.hs % 256) * ep.slot_bytes;
                rt_->h2d((uint8_t*)ep.slab + (size_t)it.vs * ep.slot_bytes, hsrc, ep.slot_bytes);
            }
        }
    } catch (...) {
        // A failed copy leaves the indexes pointing at slots without their bytes: drop both, as any failed load does.
        try { if (use_bcs_) rt_->sync_bcs(); rt_->sync(); } catch (...) {}
        ep.vram_idx->reset();
        ep.host_idx->reset();
        ep.dec.prob.reset();
        cold_save_live_ = false;
        throw;
    }
    tc_.rehydrated += plan.size();
    tc_.h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void h2d_chunked(L0Runtime& rt, void* dst_dev, const void* src_host, size_t nbytes) {
    constexpr size_t kChunk = 16ULL << 20;
    const auto* src = static_cast<const uint8_t*>(src_host);
    auto* dst = static_cast<uint8_t*>(dst_dev);
    size_t off = 0;
    while (off < nbytes) {
        const size_t n = std::min(kChunk, nbytes - off);
        rt.h2d(dst + off, src + off, n);
        off += n;
    }
    rt.sync();
}

void* DeepseekV41Model::upload(const TensorView& tv) {
    if (dry_) return nullptr;
    void* p = dev_alloc(std::max<size_t>(tv.nbytes, 64), 256);
    if (tv.nbytes >= SafetensorsStore::H2DStream::kMinStreamBytes) {
        st_.h2d_from_tensor(*rt_, tv, p);
    } else {
        rt_->h2d(p, tv.data, tv.nbytes);
    }
    return p;
}

void* DeepseekV41Model::upload_tensor(const std::string& name, const std::string& dtype, std::vector<int64_t> shape) {
    if (!st_.has(name)) throw std::runtime_error("Fail-closed: missing tensor " + name);
    const auto& tv = st_.get(name);
    if (tv.dtype != dtype || tv.shape != shape) {
        std::string s;
        for (auto d : tv.shape) s += std::to_string(d) + ",";
        throw std::runtime_error("Fail-closed: tensor " + name + " is " + tv.dtype + " [" + s + "], expected " + dtype);
    }
    return upload(tv);
}

void* DeepseekV41Model::upload_tensor_bf16_or_f16(const std::string& name, std::vector<int64_t> shape) {
    if (!st_.has(name)) throw std::runtime_error("Fail-closed: missing tensor " + name);
    const auto& tv = st_.get(name);
    if (tv.shape != shape) {
        throw std::runtime_error("Fail-closed: tensor " + name + " has wrong shape (got dtype " + tv.dtype + ")");
    }
    if (tv.dtype == "BF16") return upload(tv);
    if (tv.dtype != "F16") {
        throw std::runtime_error("Fail-closed: tensor " + name + " must be BF16 or F16 (got " + tv.dtype + ")");
    }
    if (dry_) return nullptr;
    const size_t n = tv.nbytes / 2;
    std::vector<uint16_t> bf16(n);
    const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < n; ++i) bf16[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(src[i]));
    void* p = dev_alloc(std::max<size_t>(n * 2, 64), 256);
    h2d_chunked(*rt_, p, bf16.data(), n * 2);
    return p;
}

void* DeepseekV41Model::upload_tensor_f32_or_f16(const std::string& name, std::vector<int64_t> shape) {
    if (!st_.has(name)) throw std::runtime_error("Fail-closed: missing tensor " + name);
    const auto& tv = st_.get(name);
    if (tv.shape != shape) {
        throw std::runtime_error("Fail-closed: tensor " + name + " has wrong shape (got dtype " + tv.dtype + ")");
    }
    if (tv.dtype == "F32") return upload(tv);
    if (tv.dtype != "F16") {
        throw std::runtime_error("Fail-closed: tensor " + name + " must be F32 or F16 (got " + tv.dtype + ")");
    }
    if (dry_) return nullptr;
    const size_t n = tv.nbytes / 2;
    std::vector<float> f32(n);
    const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < n; ++i) f32[i] = exl3_f16_to_f32(src[i]);
    void* p = dev_alloc(std::max<size_t>(n * 4, 64), 256);
    rt_->h2d(p, f32.data(), n * 4);
    rt_->sync();
    return p;
}

DeepseekV41Model::Fp8Lin DeepseekV41Model::fp8(const std::string& prefix, int N, int Kd) {
    Fp8Lin l;
    l.N = N;
    l.K = Kd;
    l.w = upload_tensor(prefix + ".weight", "F8_E4M3", {N, Kd});
    l.s = upload_tensor(prefix + ".scale", "F8_E8M0", {(N + 31) / 32, (Kd + 31) / 32});
    return l;
}

static int dsv41_check_exl3_trellis(const SafetensorsStore& st, const std::string& prefix, int N, int Kd,
                                    const TensorView** out_tr = nullptr, const TensorView** out_suh = nullptr,
                                    const TensorView** out_svh = nullptr) {
    if (st.has(prefix + ".mcg") || st.has(prefix + ".3inst")) {
        throw std::runtime_error("Fail-closed: unsupported EXL3 codebook at " + prefix + " (only mul1 0x83DCD12D is supported)");
    }
    if (!st.has(prefix + ".mul1")) {
        throw std::runtime_error("Fail-closed: EXL3 tensor " + prefix + " is missing .mul1 codebook marker");
    }
    if (!st.has(prefix + ".trellis") || !st.has(prefix + ".suh") || !st.has(prefix + ".svh")) {
        throw std::runtime_error("Fail-closed: incomplete EXL3 tensor set at " + prefix);
    }
    const auto& tr = st.get(prefix + ".trellis");
    const auto& suh = st.get(prefix + ".suh");
    const auto& svh = st.get(prefix + ".svh");
    if ((tr.dtype != "I16" && tr.dtype != "U16") || tr.shape.size() != 3 ||
        tr.shape[0] != Kd / 16 || tr.shape[1] != N / 16 || tr.shape[2] <= 0 || (tr.shape[2] % 8) != 0) {
        throw std::runtime_error("Fail-closed: EXL3 trellis " + prefix + ".trellis has invalid dtype/shape");
    }
    const int bits2 = (int)(tr.shape[2] / 8);
    if (!exl3_valid_bits2_low(bits2)) {
        throw std::runtime_error("Fail-closed: unsupported EXL3 bitrate bits2=" + std::to_string(bits2) + " at " + prefix);
    }
    if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{Kd}) {
        throw std::runtime_error("Fail-closed: EXL3 " + prefix + ".suh must be F16 [" + std::to_string(Kd) + "]");
    }
    if (svh.dtype != "F16" || svh.shape != std::vector<int64_t>{N}) {
        throw std::runtime_error("Fail-closed: EXL3 " + prefix + ".svh must be F16 [" + std::to_string(N) + "]");
    }
    if (out_tr) *out_tr = &tr;
    if (out_suh) *out_suh = &suh;
    if (out_svh) *out_svh = &svh;
    return bits2;
}

DeepseekV41Model::Exl3Lin DeepseekV41Model::load_exl3(const std::string& prefix, int N, int Kd) {
    const TensorView *tr = nullptr, *suh = nullptr, *svh = nullptr;
    const int bits2 = dsv41_check_exl3_trellis(st_, prefix, N, Kd, &tr, &suh, &svh);
    Exl3Lin l;
    l.N = N;
    l.K = Kd;
    l.bits2 = bits2;
    if (dry_) return l;
    std::vector<uint32_t> w_pack;
    exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tr->data), Kd, N, bits2, w_pack);
    l.w_pack = dev_alloc(std::max<size_t>(w_pack.size() * sizeof(uint32_t), 64), 256);
    h2d_chunked(*rt_, l.w_pack, w_pack.data(), w_pack.size() * sizeof(uint32_t));
    l.suh = upload(*suh);
    l.svh = upload(*svh);
    rt_->sync();
    return l;
}

// EXL3 attn.wo_a: o_groups slices [o_lora, n_heads * head_dim / o_groups]. When every slice has the same bitrate and
// that bitrate has grouped kernels, the slices are packed into one slab (slice g at offset g, the layout the routed-MoE
// kernels index) and wo_a_proj runs all groups in one launch; the per-slice views point into the slab, so this costs no
// extra VRAM.
void DeepseekV41Model::load_wo_a_slices(Layer& y, const std::string& p) {
    const auto& c = cfg_;
    const int G = c.o_groups, N = c.o_lora, Kd = c.n_heads * c.head_dim / c.o_groups;
    std::vector<const TensorView*> tr((size_t)G), suh((size_t)G), svh((size_t)G);
    std::vector<int> bits((size_t)G);
    for (int g = 0; g < G; ++g) {
        bits[(size_t)g] = dsv41_check_exl3_trellis(st_, p + "attn.wo_a.slice." + std::to_string(g), N, Kd, &tr[(size_t)g],
                                                   &suh[(size_t)g], &svh[(size_t)g]);
    }
    const int slot = exl3_bits2_index(bits[0]);
    const bool grouped = slot >= 0 && slot < kDsv41GroupBitrates && N % 128 == 0 && Kd % 128 == 0 &&
                         std::all_of(bits.begin(), bits.end(), [&](int b) { return b == bits[0]; });
    y.wo_a_slices.resize((size_t)G);
    if (!grouped || dry_) {
        for (int g = 0; g < G; ++g) y.wo_a_slices[(size_t)g] = load_exl3(p + "attn.wo_a.slice." + std::to_string(g), N, Kd);
        return;
    }
    const int bits2 = bits[0];
    const size_t w_words = exl3_supertile_words(Kd, N, bits2);
    Exl3Lin& slab = y.wo_a_grp;
    slab.N = N;
    slab.K = Kd;
    slab.bits2 = bits2;
    slab.w_pack = dev_alloc((size_t)G * w_words * 4, 256);
    slab.suh = dev_alloc((size_t)G * Kd * 2, 256);
    slab.svh = dev_alloc((size_t)G * N * 2, 256);
    std::vector<uint32_t> w_pack;
    for (int g = 0; g < G; ++g) {
        exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tr[(size_t)g]->data), Kd, N, bits2, w_pack);
        if (w_pack.size() != w_words) throw std::runtime_error("Fail-closed: unexpected EXL3 pack size for " + p + "attn.wo_a");
        Exl3Lin& sl = y.wo_a_slices[(size_t)g];
        sl.N = N;
        sl.K = Kd;
        sl.bits2 = bits2;
        sl.w_pack = (uint8_t*)slab.w_pack + (size_t)g * w_words * 4;
        sl.suh = (uint8_t*)slab.suh + (size_t)g * Kd * 2;
        sl.svh = (uint8_t*)slab.svh + (size_t)g * N * 2;
        h2d_chunked(*rt_, sl.w_pack, w_pack.data(), w_words * 4);
        rt_->h2d(sl.suh, suh[(size_t)g]->data, (size_t)Kd * 2);
        rt_->h2d(sl.svh, svh[(size_t)g]->data, (size_t)N * 2);
        rt_->sync();   // w_pack is refilled for the next slice
    }
}

// Byte equality of two EXL3 projections' suh vectors in the checkpoint (false unless both are EXL3).
bool DeepseekV41Model::exl3_same_suh(const std::string& a, const std::string& b) const {
    if (!cfg_.is_exl3 || !st_.has(a + ".suh") || !st_.has(b + ".suh")) return false;
    const TensorView& ta = st_.get(a + ".suh");
    const TensorView& tb = st_.get(b + ".suh");
    if (ta.dtype != tb.dtype || ta.shape != tb.shape || ta.nbytes != tb.nbytes) return false;
    std::vector<uint8_t> ha(ta.nbytes), hb(tb.nbytes);
    st_.read_tensor(ta, ha.data());
    st_.read_tensor(tb, hb.data());
    return ha == hb;
}

DeepseekV41Model::DsLin DeepseekV41Model::load_dense_lin(const std::string& prefix, int N, int Kd, bool allow_bf16_or_f16) {
    DsLin d;
    d.N = N;
    d.K = Kd;
    if (xefitq_ && xefitq_->active && XeFitqV4Linear::has_layer(st_, prefix)) {
        d.kind = DsLin::Kind::XeFitqV4;
        if (dry_) {
            const std::string hk = XeFitqV4Linear::find_header_key(st_, prefix);
            std::array<uint32_t, kXeFitqV4HeaderWords> raw_hdr{};
            st_.read_tensor(st_.get(hk), raw_hdr.data());
            XeFitqV4Header hdr{};
            std::string err;
            if (!parse_xefitq_v4_header(raw_hdr, hdr, &err)) {
                throw std::runtime_error("Fail-closed: invalid XeFITQ v4.1 header '" + hk + "': " + err);
            }
            d.xf_bytes = static_cast<size_t>(hdr.n_tiles) * static_cast<size_t>(hdr.words_per_tile) * 2u;
            return d;
        }
        auto xfl = std::make_shared<XeFitqV4Linear>();
        xfl->load(*rt_, st_, nullptr, prefix);
        d.xf_bytes = xfl->total_vram_bytes();
        d.xefitq = std::move(xfl);
        return d;
    }
    if (cfg_.is_exl3) {
        if (st_.has(prefix + ".trellis")) {
            d.kind = DsLin::Kind::Exl3;
            d.exl3 = load_exl3(prefix, N, Kd);
            return d;
        }
        if (allow_bf16_or_f16 && st_.has(prefix + ".weight")) {
            d.kind = DsLin::Kind::Bf16;
            d.bf16 = upload_tensor_bf16_or_f16(prefix + ".weight", {N, Kd});
            return d;
        }
        throw std::runtime_error("Fail-closed: missing EXL3 projection " + prefix);
    }
    if (allow_bf16_or_f16 && st_.has(prefix + ".weight") && !st_.has(prefix + ".scale")) {
        d.kind = DsLin::Kind::Bf16;
        d.bf16 = upload_tensor_bf16_or_f16(prefix + ".weight", {N, Kd});
        return d;
    }
    d.kind = DsLin::Kind::Fp8;
    d.fp8 = fp8(prefix, N, Kd);
    return d;
}

void DeepseekV41Model::init_xefitq() {
    const XeFitqDetectResult xf_det = detect_xefitq_format_or_throw(st_);
    const bool active = cfg_.is_xefitq ||
                        (xf_det.tag == QuantFormatTag::XeFitqV4 || xf_det.tag == QuantFormatTag::XeFitqV4p1);
    if (!active) return;
    xefitq_ = std::make_unique<XeFitqState>();
    xefitq_->active = true;
    xefitq_->engine.info.detect = xf_det;
    xefitq_->engine.info.num_layers = cfg_.n_layers;
    xefitq_->engine.info.layer_start = lb_;
    xefitq_->engine.info.layer_end = le_;
    xefitq_->engine.env = read_xefitq_v4_env_flags();
    xefitq_->moe_slabs.assign(static_cast<size_t>(cfg_.n_layers), XeFitqMoeSlabLayout{});
    xefitq_->moe_meta.resize(static_cast<size_t>(cfg_.n_layers));
    for (int l = lb_; l < le_; ++l) {
        const std::string ep = "layers." + std::to_string(l) + ".ffn.experts.0.";
        const std::string hk = XeFitqV4Linear::find_header_key(st_, ep + "w1");
        if (hk.empty()) continue;
        std::array<uint32_t, kXeFitqV4HeaderWords> raw_hdr{};
        st_.read_tensor(st_.get(hk), raw_hdr.data());
        XeFitqV4Header hdr{};
        std::string err;
        if (!parse_xefitq_v4_header(raw_hdr, hdr, &err)) {
            throw std::runtime_error("Fail-closed: deepseek_v41 XeFITQ expert header '" + hk + "': " + err);
        }
        XeFitqMoeExpertShape shape{};
        shape.hidden_size = static_cast<uint32_t>(cfg_.H);
        shape.moe_inter = static_cast<uint32_t>(cfg_.inter);
        shape.bpw_n16 = hdr.n16;
        shape.bit1_suh = !hdr.suh_is_fp16();
        shape.share_gu_suh = true;
        const bool zero_pad = (shape.raw_payload_bytes() % kMoeIoAlign) == 0;
        xefitq_->moe_slabs[(size_t)l] = validate_odirect_slab(
            shape, static_cast<uint32_t>(cfg_.E), 0, 0, zero_pad);
        xefitq_->moe_meta[(size_t)l].init(shape, static_cast<uint32_t>(cfg_.E));
    }
    if (!dry_ && rt_) {
        xefitq_->kernels.try_load(*rt_, opt_.kernel_dir);
        xefitq_->kernels.require_loaded("deepseek_v41");
        const size_t max_k = static_cast<size_t>(std::max({cfg_.H, cfg_.inter, cfg_.q_lora, cfg_.o_lora,
                                                           cfg_.n_heads * cfg_.head_dim}));
        constexpr size_t kXfStripRows = 256u;
        xefitq_->h16_bytes = kXfStripRows * max_k * sizeof(uint16_t);
        xefitq_->a8_bytes = kXfStripRows * max_k;
        xefitq_->sx_bytes = kXfStripRows * std::max<size_t>(1u, max_k / 128u) * sizeof(float);
        xefitq_->strip_bytes = (12u << 20);
        xefitq_->d_h16 = rt_->alloc_device(xefitq_->h16_bytes, 64);
        xefitq_->d_a8 = rt_->alloc_device(xefitq_->a8_bytes, 64);
        xefitq_->d_sx = rt_->alloc_device(xefitq_->sx_bytes, 64);
        xefitq_->d_strip = rt_->alloc_device(xefitq_->strip_bytes, 64);
    }
}

void DeepseekV41Model::xefitq_linear_raw(const void* x, const XeFitqV4Linear& w, void* y, int M, bool out_f32) {
    if (!xefitq_ || !xefitq_->active) {
        throw std::runtime_error("Fail-closed: xefitq_linear_raw called without initialized XeFitqState");
    }
    if (out_f32) {
        throw std::runtime_error("Fail-closed: deepseek_v41 XeFITQ v4.1 dense linear requires BF16 output");
    }
    const XeFitqV4EnvFlags env = xefitq_->engine.env;
    const int n_out = static_cast<int>(w.hdr.n_out);
    const int k_in = static_cast<int>(w.hdr.k_in);
    const int k_pad = static_cast<int>(w.hdr.k_pad);
    const bool use_h128 = (w.h_in == XeFitqV4HMode::H128);
    const int use_suh = (w.d_suh_bf16 != nullptr) ? 1 : 0;
    constexpr int kXfStripRows = 256;
    for (int r0 = 0; r0 < M; r0 += kXfStripRows) {
        const int rows = std::min(kXfStripRows, M - r0);
        const void* xr = static_cast<const uint8_t*>(x) + static_cast<size_t>(r0) * static_cast<size_t>(k_in) * 2u;
        void* yr = static_cast<uint8_t*>(y) + static_cast<size_t>(r0) * static_cast<size_t>(n_out) * 2u;
        const XeFitqV4Route route = select_xefitq_v4_route(rows, w.hdr, xefitq_->prefill_policy,
                                                           /*is_gemma4_12b=*/false, env);
        if (route == XeFitqV4Route::DecodeM1) {
            xefitq_v4_launch_decode_m1_fused(*rt_, xefitq_->kernels, w, xr, w.d_suh_bf16, use_suh,
                                             yr, xefitq_->d_strip, xefitq_->strip_bytes);
        } else if (route == XeFitqV4Route::ExactFp16) {
            xefitq_v4_launch_prefill_fp16_exact(
                *rt_, xefitq_->kernels, w, xr, w.d_suh_bf16, xefitq_->d_h16, xefitq_->d_strip,
                xefitq_->strip_bytes, nullptr, yr, rows, n_out, 0, use_suh);
        } else if (route == XeFitqV4Route::VerifyXmxM2_16) {
            xefitq_v4_launch_prefill_actq(*rt_, xefitq_->kernels, xr, w.d_suh_bf16,
                                          xefitq_->d_a8, xefitq_->d_sx, rows, k_pad, use_h128, use_suh);
            xefitq_v4_launch_verify_m2_16(*rt_, xefitq_->kernels, w, xefitq_->d_a8, xefitq_->d_sx, yr, rows);
        } else {
            xefitq_v4_launch_prefill_actq(*rt_, xefitq_->kernels, xr, w.d_suh_bf16,
                                          xefitq_->d_a8, xefitq_->d_sx, rows, k_pad, use_h128, use_suh);
            xefitq_v4_launch_prefill_linear(
                *rt_, xefitq_->kernels, w, xefitq_->d_a8, xefitq_->d_sx, xefitq_->d_strip, xefitq_->strip_bytes,
                nullptr, yr, rows, n_out, 0, xefitq_->prefill_policy,
                /*is_gemma4_12b=*/false, env,
                [&]() {
                    xefitq_v4_launch_prefill_fp16_exact(
                        *rt_, xefitq_->kernels, w, xr, w.d_suh_bf16, xefitq_->d_h16, xefitq_->d_strip,
                        xefitq_->strip_bytes, nullptr, yr, rows, n_out, 0, use_suh);
                });
        }
    }
}

void DeepseekV41Model::load_exl3_kernels() {
    mod_exl3_ = rt_->load_module(opt_.kernel_dir, "qwen4_exl3",
                                 "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_exl3_128_ = rt_->load_module(opt_.kernel_dir, "qwen4_exl3_decode128",
                                     "-cl-std=CL3.0 -cl-mad-enable");
    auto assert_zero_spill = [](ze_kernel_handle_t k, const char* name) -> ze_kernel_handle_t {
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        if (zeKernelGetProperties(k, &kp) == ZE_RESULT_SUCCESS && kp.spillMemSize > 0) {
            throw std::runtime_error("Fail-closed: EXL3 kernel '" + std::string(name) +
                                     "' spilled " + std::to_string(kp.spillMemSize) + " B");
        }
        return k;
    };
    k_exl3_in_f16_ = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_input_had128_bf16"), "exl3_input_had128_bf16");
    k_exl3_in_i8_  = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_input_had128_actq_g128"), "exl3_input_had128_actq_g128");
    k_exl3_dense_dec_b2_ = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b2"), "exl3_mul1_dense_dec_b2");
    k_exl3_dense_pre_f16_b2_ = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b2"), "exl3_mul1_dense_pre_f16_b2");
    k_exl3_dense_dec_b3_ = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b3"), "exl3_mul1_dense_dec_b3");
    k_exl3_dense_pre_f16_b3_ = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b3"), "exl3_mul1_dense_pre_f16_b3");
    k_exl3_dense_dec_[0] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b4"),  "exl3_mul1_dense_dec_b4");
    k_exl3_dense_dec_[1] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b5"),  "exl3_mul1_dense_dec_b5");
    k_exl3_dense_dec_[2] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b6"),  "exl3_mul1_dense_dec_b6");
    k_exl3_dense_dec_[3] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b7"),  "exl3_mul1_dense_dec_b7");
    k_exl3_dense_dec_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b8"),  "exl3_mul1_dense_dec_b8");
    k_exl3_dense_dec_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b10"), "exl3_mul1_dense_dec_b10");
    k_exl3_dense_dec_[6] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b12"), "exl3_mul1_dense_dec_b12");
    k_exl3_dense_dec_[7] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b14"), "exl3_mul1_dense_dec_b14");
    k_exl3_dense_dec_[8] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b16"), "exl3_mul1_dense_dec_b16");

    exl3_sk_ = exl3_dec_sk_load(*rt_, mod_exl3_128_);
    {
        const char* e = std::getenv("XE_DSV41_NO_PREP_REUSE");
        exl3_reuse_prep_ = !(e && std::string(e) == "1");
    }

    k_exl3_dense_pre_f16_[0] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b4"),  "exl3_mul1_dense_pre_f16_b4");
    k_exl3_dense_pre_f16_[1] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b5"),  "exl3_mul1_dense_pre_f16_b5");
    k_exl3_dense_pre_f16_[2] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b6"),  "exl3_mul1_dense_pre_f16_b6");
    k_exl3_dense_pre_f16_[3] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b7"),  "exl3_mul1_dense_pre_f16_b7");
    k_exl3_dense_pre_f16_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b8"),  "exl3_mul1_dense_pre_f16_b8");
    k_exl3_dense_pre_f16_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b10"), "exl3_mul1_dense_pre_f16_b10");
    k_exl3_dense_pre_f16_[6] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b12"), "exl3_mul1_dense_pre_f16_b12");
    k_exl3_dense_pre_f16_[7] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b14"), "exl3_mul1_dense_pre_f16_b14");
    k_exl3_dense_pre_f16_[8] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b16"), "exl3_mul1_dense_pre_f16_b16");

    k_exl3_dense_pre_i8_[0] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b4"),  "exl3_mul1_dense_pre_i8_b4");
    k_exl3_dense_pre_i8_[1] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b5"),  "exl3_mul1_dense_pre_i8_b5");
    k_exl3_dense_pre_i8_[2] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b6"),  "exl3_mul1_dense_pre_i8_b6");
    k_exl3_dense_pre_i8_[3] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b7"),  "exl3_mul1_dense_pre_i8_b7");
    k_exl3_dense_pre_i8_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b8"),  "exl3_mul1_dense_pre_i8_b8");
    k_exl3_dense_pre_i8_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b10"), "exl3_mul1_dense_pre_i8_b10");

    const char* pd_env = std::getenv("XE_EXL3_PREFILL_DTYPE");
    if (pd_env && pd_env[0] != '\0') {
        const std::string pd(pd_env);
        if (pd == "fp16") exl3_prefill_i8_ = false;
        else if (pd == "int8" || pd == "auto") exl3_prefill_i8_ = true;
        else throw std::runtime_error("Fail-closed: unsupported XE_EXL3_PREFILL_DTYPE='" + pd + "' (expected auto|fp16|int8)");
    } else {
        const char* i8_env = std::getenv("XE_EXL3_DENSE_I8");
        exl3_prefill_i8_ = !(i8_env && std::string(i8_env) == "0");
    }

    k_exl3_lmhead_dec_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b8"),  "exl3_mul1_lmhead_dec_b8");
    k_exl3_lmhead_dec_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b10"), "exl3_mul1_lmhead_dec_b10");
    k_exl3_lmhead_dec_[6] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b12"), "exl3_mul1_lmhead_dec_b12");
    k_exl3_lmhead_dec_[8] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b16"), "exl3_mul1_lmhead_dec_b16");

    if (const char* g = std::getenv("XE_DSV41_GROUPED_MOE"); g && g[0] != '\0') {
        const std::string gs(g);
        if (gs != "0" && gs != "1") throw std::runtime_error("Fail-closed: XE_DSV41_GROUPED_MOE must be 0 or 1 (got '" + gs + "')");
        grouped_moe_ = gs == "1";
    }
    if (grouped_moe_) {
        k_exl3_moe_rot_slab_ = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_moe_input_had128_slab_bf16"), "exl3_moe_input_had128_slab_bf16");
        k_exl3_moe_dec_slab_b2_ = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b2"), "exl3_mul1_moe_dec_slab_b2");
        k_exl3_moe_dec_slab_b3_ = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b3"), "exl3_mul1_moe_dec_slab_b3");
        k_exl3_moe_dec_slab_[0] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b4"),  "exl3_mul1_moe_dec_slab_b4");
        k_exl3_moe_dec_slab_[1] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b5"),  "exl3_mul1_moe_dec_slab_b5");
        k_exl3_moe_dec_slab_[2] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b6"),  "exl3_mul1_moe_dec_slab_b6");
        k_exl3_moe_dec_slab_[3] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b7"),  "exl3_mul1_moe_dec_slab_b7");
        k_exl3_moe_dec_slab_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b8"),  "exl3_mul1_moe_dec_slab_b8");
        k_exl3_moe_dec_slab_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b10"), "exl3_mul1_moe_dec_slab_b10");
        k_exl3_moe_dec_slab_[6] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b12"), "exl3_mul1_moe_dec_slab_b12");
        k_exl3_moe_dec_slab_[7] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b14"), "exl3_mul1_moe_dec_slab_b14");
        k_exl3_moe_dec_slab_[8] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_slab_b16"), "exl3_mul1_moe_dec_slab_b16");
    }

    exl3_dp_enable_ = exl3_dp_parse_enable_env(std::getenv("XE_EXL3_DENSE_STRIP"));
    if (exl3_dp_enable_) {
        exl3_dp_ = exl3_dp_load_kernels(*rt_, opt_.kernel_dir, exl3_prefill_i8_, k_exl3_in_f16_, k_exl3_in_i8_);
    }

    // Grouped prefill MoE: each kernel sits in the module of the per-expert kernel whose arithmetic it repeats
    // (INT8 input prep: decode128 module, INT8 prefill: 256-GRF module, strips: exl3_dense_prefill_l2).
    if (const char* g = std::getenv("XE_DSV41_GROUPED_PREFILL"); g && g[0] != '\0') {
        const std::string gs(g);
        if (gs != "0" && gs != "1") throw std::runtime_error("Fail-closed: XE_DSV41_GROUPED_PREFILL must be 0 or 1 (got '" + gs + "')");
        grouped_prefill_ = gs == "1";
    }
    grouped_prefill_ = grouped_prefill_ && grouped_moe_ && exl3_prefill_i8_;
    if (grouped_prefill_) {
        static constexpr const char* kI8Bits[kExl3NumI8Bitrates] = {"b4", "b5", "b6", "b7", "b8", "b10"};
        k_exl3_moe_actq_slab_ = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_moe_input_had128_actq_slab_g128"),
                                                  "exl3_moe_input_had128_actq_slab_g128");
        for (size_t i = 0; i < k_exl3_moe_pre_i8_slab_.size(); ++i) {
            const std::string nm = std::string("exl3_mul1_moe_pre_i8_slab_") + kI8Bits[i];
            k_exl3_moe_pre_i8_slab_[i] = assert_zero_spill(rt_->get_kernel(mod_exl3_, nm), nm.c_str());
        }
        if (exl3_dp_enable_ && exl3_dp_.ready()) {
            for (size_t i = 0; i < k_exl3_dp_strip_i8_slab_.size(); ++i) {
                const std::string nm = std::string("exl3_dp_strip_i8_slab_") + kI8Bits[i];
                k_exl3_dp_strip_i8_slab_[i] = assert_zero_spill(rt_->get_kernel(exl3_dp_.module, nm), nm.c_str());
            }
            k_exl3_dp_gemm_i8_grp_ = assert_zero_spill(rt_->get_kernel(exl3_dp_.module, "exl3_dp_gemm_i8_grp"), "exl3_dp_gemm_i8_grp");
        }
    }

    k_exl3_grp_ = dsv41_exl3_group_kernels(*rt_, mod_, mod_exl3_, mod_exl3_128_);
    if (cfg_.o_groups >= 1 && cfg_.o_groups <= 16) {
        const std::vector<int32_t> tab = dsv41_exl3_group_grp_table(cfg_.o_groups);
        wo_grp_tab_ = dev_alloc(tab.size() * 4, 64);
        rt_->h2d(wo_grp_tab_, tab.data(), tab.size() * 4);
        rt_->sync();   // tab is a local: the copy must finish before it goes away
    }
}

void DeepseekV41Model::init(const std::string& model_dir) {
    cfg_ = DeepseekV41Config::from_file(model_dir + "/config.json");
    ep_size_ = opt_.ep_size;
    ep_rank_ = opt_.ep_rank;
    ep_peer_ = opt_.ep_peer;
    if (ep_size_ != 1 && ep_size_ != 2 && ep_size_ != 4) {
        throw std::runtime_error("Fail-closed: deepseek_v41 --ep must be 1, 2, or 4 (got " + std::to_string(ep_size_) + ")");
    }
    if (ep_size_ > 1 && (ep_rank_ < 0 || ep_rank_ >= ep_size_)) {
        throw std::runtime_error("Fail-closed: deepseek_v41 --ep rank out of range (" + std::to_string(ep_rank_) + "/" +
                                 std::to_string(ep_size_) + ")");
    }
    if (ep_size_ > 1 && cfg_.E < ep_size_) {
        throw std::runtime_error("Fail-closed: deepseek_v41 --ep " + std::to_string(ep_size_) +
                                 " needs at least " + std::to_string(ep_size_) + " routed experts per layer");
    }
    async_prefetch_ = ds_parse_env_flag("XE_DSV41_ASYNC_PREFETCH", false);
    cold_uring_ = dsv41_parse_cold_uring(std::getenv("XE_DSV41_COLD_URING"));
    dec_lookahead_ = dsv41_parse_dec_lookahead(std::getenv("XE_DSV41_DEC_LOOKAHEAD"));
    dec_lookahead_max_ = dsv41_parse_dec_lookahead_max(std::getenv("XE_DSV41_DEC_LOOKAHEAD_MAX"));
    dec_look_.configure(dec_lookahead_max_);
    prev_routed_.assign((size_t)cfg_.n_layers, {});
    look_pred_.assign((size_t)cfg_.n_layers, {});
    dec_promote_ = dsv41_parse_dec_promote(std::getenv("XE_DSV41_DEC_PROMOTE"));
    dec_cold_promote_ = dsv41_parse_dec_cold_promote(std::getenv("XE_DSV41_DEC_COLD_PROMOTE"));
    dec_host_tie_ = ds_parse_env_flag("XE_DSV41_DEC_HOST_TIE", false);
    prefill_stream_ = dsv41_parse_prefill_stream(std::getenv("XE_DSV41_PREFILL_STREAM"));
    pre_cold_io_ = ds_parse_switch("XE_DSV41_PRE_COLD", std::getenv("XE_DSV41_PRE_COLD"), true);
    cpu_cold_max_ = exl3_cpu_cold_parse_max("XE_DSV41_CPU_COLD", std::getenv("XE_DSV41_CPU_COLD"), 0);
    dec_stripe_fixed_ = ds_parse_dec_stripe(std::getenv("XE_DSV41_DEC_STRIPE_KB"));
    dspark_pin_vram_ = ds_parse_switch("XE_DSPARK_PIN_VRAM", std::getenv("XE_DSPARK_PIN_VRAM"), false);
    xmx_small_ = ds_parse_switch("XE_DSV41_XMX_SMALL", std::getenv("XE_DSV41_XMX_SMALL"), false);
    loan_rehydrate_ = ds_parse_switch("XE_DSV41_LOAN_REHYDRATE", std::getenv("XE_DSV41_LOAN_REHYDRATE"), true);
    if (opt_.max_seq_len < 16) throw std::runtime_error("deepseek_v41: max_seq_len too small");
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const int r = cfg_.compress_ratios[(size_t)l];
        if (r > 0 && opt_.max_seq_len % r != 0) throw std::runtime_error("deepseek_v41: max_seq_len must be a multiple of every compress ratio");
    }
    lb_ = opt_.layer_begin;
    le_ = opt_.layer_end < 0 ? cfg_.n_layers : opt_.layer_end;
    if (lb_ < 0 || le_ > cfg_.n_layers || lb_ >= le_) throw std::runtime_error("deepseek_v41: bad stage layer range");
    if (ep_size_ > 1 && (lb_ != 0 || le_ != cfg_.n_layers)) {
        throw std::runtime_error("Fail-closed: deepseek_v41 --ep " + std::to_string(ep_size_) +
                                 " runs the full layer stack on every rank (got layers [" +
                                 std::to_string(lb_) + ", " + std::to_string(le_) + "))");
    }
    if (opt_.slots < 1 || opt_.slots > kMaxSlots) {
        throw std::runtime_error("Fail-closed: deepseek_v41 slots must be in 1.." + std::to_string(kMaxSlots) +
                                 " (got " + std::to_string(opt_.slots) + ")");
    }
    if (opt_.slots > 1 && (ep_size_ > 1 || lb_ != 0 || le_ != cfg_.n_layers)) {
        throw std::runtime_error("Fail-closed: deepseek_v41 multi-slot batching requires a single full-stack GPU (--pp 1, no --ep)");
    }
    num_slots_ = opt_.slots;
    active_slot_ = 0;
    slots_.assign((size_t)num_slots_, SlotState{});
    st_.open_dir(model_dir);
    // every tensor must belong to a known family (formats are checked when each one is loaded)
    static const std::regex known(R"(^(layers\.\d+\..+|embed\.(weight|xefitq_v4(p1)?\..+)|head\.(weight|suh|svh|mul1|trellis|xefitq_v4(p1)?\..+)|norm\.weight|engram\..+|mtp\..+|vision\..+|aligner\..+|image_(start|end|newline))$)");
    for (const auto& kv : st_.tensors())
        if (!std::regex_match(kv.first, known)) throw std::runtime_error("Fail-closed: unknown tensor in deepseek_v41 checkpoint: " + kv.first);
    init_xefitq();
    for (const auto& d : opt_.engram_dirs) {
        for (const auto& e : fs::directory_iterator(d)) {
            if (e.path().extension() != ".safetensors") continue;
            auto s = std::make_unique<SafetensorsStore>();
            s->open_file(e.path().string());
            extra_st_.push_back(std::move(s));
        }
    }
    if (fs::exists(model_dir + "/ngram_embedding.safetensors") && !st_.has("layers.1.engram.embed.weight")) {
        auto s = std::make_unique<SafetensorsStore>();
        s->open_file(model_dir + "/ngram_embedding.safetensors");
        extra_st_.insert(extra_st_.begin(), std::move(s));
    }
    if (fs::exists(model_dir + "/engram_meta.safetensors") && !st_.has("engram.token_map")) {
        auto s = std::make_unique<SafetensorsStore>();
        s->open_file(model_dir + "/engram_meta.safetensors");
        extra_st_.insert(extra_st_.begin(), std::move(s));
    }
    model_dir_ = model_dir;
    if (!dry_) {
        if (const char* e = std::getenv("XE_DSV41_DECODE128"); e && e[0] != '\0') {
            const std::string es(e);
            if (es != "0" && es != "1") throw std::runtime_error("Fail-closed: XE_DSV41_DECODE128 must be 0 or 1 (got '" + es + "')");
            decode128_enable_ = (es == "1");
        }
        if (const char* e = std::getenv("XE_DSV41_FP8_XMX"); e && e[0] != '\0') {
            const std::string es(e);
            if (es != "0" && es != "1") throw std::runtime_error("Fail-closed: XE_DSV41_FP8_XMX must be 0 or 1 (got '" + es + "')");
            fp8_xmx_enable_ = (es == "1");
        }
        fp8_xmx_min_m_ = dsv41_parse_env_int("XE_DSV41_FP8_XMX_MIN_M", std::getenv("XE_DSV41_FP8_XMX_MIN_M"), 4, 1, 4096);
        if (const char* e = std::getenv("XE_DSV41_TOPK32"); e && e[0] != '\0') {
            const std::string es(e);
            if (es != "0" && es != "1") throw std::runtime_error("Fail-closed: XE_DSV41_TOPK32 must be 0 or 1 (got '" + es + "')");
            topk32_enable_ = (es == "1");
        }
        topk32_min_tc_ = dsv41_parse_env_int("XE_DSV41_TOPK32_MIN_TC", std::getenv("XE_DSV41_TOPK32_MIN_TC"), 24576, 1024, 1 << 24);
        mod_ = rt_->load_module(opt_.kernel_dir, "deepseek_v41_ops",
                                "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
        mod_128_ = rt_->load_module(opt_.kernel_dir, "deepseek_v41_ops_decode128",
                                    "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
        k_sparse_attn16_ = rt_->get_kernel(mod_128_, "dsv41_sparse_attn");
        k_fp8_xmx_ = (decode128_enable_ && mod_128_) ? rt_->try_get_kernel(mod_128_, "dsv41_fp8_xmx_gemm") : nullptr;
        if (!k_fp8_xmx_) k_fp8_xmx_ = rt_->try_get_kernel(mod_, "dsv41_fp8_xmx_gemm");
        k_dsv41_fp8_xmx_512_ = try_K("dsv41_fp8_xmx_gemm_512");
        if (topk32_enable_) {
            topk32_hist_ = dev_alloc((size_t)DeepseekV41Model::kMaxVerify * 2048u * 4u, 256);
            topk32_meta_ = dev_alloc((size_t)DeepseekV41Model::kMaxVerify * 8u * 4u, 64);
            topk32_wg_cnt_ = dev_alloc((size_t)DeepseekV41Model::kMaxVerify * 32u * 2u * 4u, 64);
            rt_->memset_zero(topk32_hist_, (size_t)DeepseekV41Model::kMaxVerify * 2048u * 4u);
        }
        if (const char* e = std::getenv("XE_DSV41_SA_SPLIT"); e && e[0] != '\0') {
            const std::string es(e);
            if (es != "0" && es != "1") throw std::runtime_error("Fail-closed: XE_DSV41_SA_SPLIT must be 0 or 1 (got '" + es + "')");
            sa_split_ = es == "1";
        }
        if (sa_split_) {
            k_sa_split_ = rt_->get_kernel(mod_128_, "dsv41_sparse_attn_split");
            k_sa_split_s2_ = rt_->get_kernel(mod_128_, "dsv41_sparse_attn_split_s2");
        }
        if (const char* e = std::getenv("XE_DSV41_HC_SPLIT"); e && e[0] != '\0') {
            const std::string es(e);
            if (es != "0" && es != "1") throw std::runtime_error("Fail-closed: XE_DSV41_HC_SPLIT must be 0 or 1 (got '" + es + "')");
            hc_split_ = es == "1";
        }
        if (hc_split_) {
            const bool p1 = try_K("dsv41_hc_mix_split_p1") != nullptr;
            const bool p2 = try_K("dsv41_hc_mix_split_p2") != nullptr;
            hc_split_ = p1 && p2;
        }
        moe_host_meta_ = !(std::getenv("XE_MOE_HOST_META") && std::string(std::getenv("XE_MOE_HOST_META")) == "0");
        if (cfg_.is_exl3) load_exl3_kernels();
        use_bcs_ = rt_->init_copy_engine(kCopyEvents);
        {
            const size_t R = (size_t)kMaxVerify, hc4 = (size_t)cfg_.hc * 4;
            h_call_cap_ = std::max<size_t>(call_stage_layout(R * 4, R * hc4, R * (size_t)cfg_.window * 4, R * hc4).bytes, 64u << 10);
            h_call_ = (uint8_t*)rt_->alloc_host(h_call_cap_, 64);
        }
    }
    load_weights();
    if (dry_) { finish_report(); return; }
    if (ep_size_ > 1) {
        if (!opt_.ep_peer) {
            throw std::runtime_error("Fail-closed: deepseek_v41 --ep " + std::to_string(ep_size_) +
                                     " requires the pipeline peer coordinator");
        }
        setup_ep_alloc();
    }
    build_rope_tables();
    alloc_import_mirrors();
    if (lb_ > 0) alloc_inbox();   // before the expert pool is sized, like the mirrors
    setup_experts();
    if (cpu_cold_max_ > 0 && exl3_ && (cfg_.H % 256 == 0) && (cfg_.inter % 128 == 0) &&
        try_K("dsv41_moe_combine_f32") &&
        try_K("dsv41_ep2_reduce_f32")) {
        bool has_host = false;
        for (const auto& ep : expert_pools_) if (ep.host_idx) { has_host = true; break; }
        if (has_host) {
            const int nt = std::max(1, exl3_cpu_cold_default_threads() / std::max(1, ep_size_));
            cpu_cold_pool_ = std::make_unique<Exl3CpuColdMoePool>(
                cfg_.H, cfg_.inter, nt, kExl3CpuColdMaxTokens, kExl3CpuColdMaxPairs, Exl3CpuColdIsa::Auto);
            h_x_cpu_ = static_cast<uint16_t*>(
                rt_->alloc_host((size_t)kExl3CpuColdMaxTokens * (size_t)cfg_.H * 2u, 64));
            d_cpu_acc_bytes_ = (size_t)kExl3CpuColdMaxTokens * (size_t)cfg_.H * 4u;
            h_cpu_acc_ = static_cast<float*>(rt_->alloc_host(d_cpu_acc_bytes_, 64));
            d_cpu_acc_ = rt_->alloc_device(d_cpu_acc_bytes_, 64);
        }
    }
    taps_.assign((size_t)cfg_.n_layers, {});
    rt_->sync();
    vram_setup_bytes_ = vram_hwm_ = rt_->alloc_device_bytes_;
    if (const char* p = std::getenv("XE_DSV41_PROF")) prof_ = std::atoi(p) != 0;
    if (const char* p = std::getenv("XE_DSV41_TS_CALL")) ts_call_ = std::atoi(p) != 0;
    if (!rt_->create_host_event_pair(router_pool_, router_ev_, router_ev_spare_)) {
        router_pool_ = nullptr;
        router_ev_ = router_ev_spare_ = nullptr;
    }
    // Host-visible events for the grouped wo_a table lanes (a lane's pinned host buffer is only rewritten after
    // the H2D that read it has completed).
    {
        ze_event_pool_desc_t epd{};
        epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
        epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        epd.count = kWoaTabLanes;
        if (zeEventPoolCreate(rt_->context_, &epd, 1, &rt_->device_, &woa_pool_) == ZE_RESULT_SUCCESS) {
            for (int l = 0; l < kWoaTabLanes; ++l) {
                ze_event_desc_t ed{};
                ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
                ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
                ed.wait = ZE_EVENT_SCOPE_FLAG_DEVICE | ZE_EVENT_SCOPE_FLAG_HOST;
                ed.index = (uint32_t)l;
                if (zeEventCreate(woa_pool_, &ed, &woa_ev_[l]) != ZE_RESULT_SUCCESS) {
                    for (int j = 0; j < l; ++j) { zeEventDestroy(woa_ev_[j]); woa_ev_[j] = nullptr; }
                    zeEventPoolDestroy(woa_pool_);
                    woa_pool_ = nullptr;
                    break;
                }
            }
        }
    }
    if (const char* t = std::getenv("XE_DSV41_TRACE"); t && *t) {
        trace_fd_ = ::open(t, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (trace_fd_ < 0) throw std::runtime_error(std::string("deepseek_v41: cannot open XE_DSV41_TRACE file ") + t);
        // Sidecar: one JSON line per stage describing its expert pools (one append write is atomic per line).
        std::string js = "{\"layer_begin\":" + std::to_string(lb_) + ",\"layer_end\":" + std::to_string(le_) + ",\"pools\":[";
        for (size_t pi = 0; pi < expert_pools_.size(); ++pi) {
            const auto& ep = expert_pools_[pi];
            js += (pi ? ",{" : "{") + std::string("\"slot_bytes\":") + std::to_string(ep.slot_bytes) +
                  ",\"total_experts\":" + std::to_string(ep.total_experts) + ",\"vram_slots\":" + std::to_string(ep.vram_slots) +
                  ",\"host_slots\":" + std::to_string(ep.host_slots) + ",\"layers\":[";
            bool firstl = true;
            for (int l = lb_; l < le_; ++l) {
                if (L_[(size_t)l].pool_id != (int)pi) continue;
                js += (firstl ? "" : ",") + std::to_string(l);
                firstl = false;
            }
            for (size_t m = 0; m < dspark_.layers.size(); ++m) {
                if (dspark_.layers[m].pool_id != (int)pi) continue;
                js += (firstl ? "" : ",") + std::to_string(64 + (int)m);
                firstl = false;
            }
            js += "]}";
        }
        js += "]}\n";
        const int jfd = ::open((std::string(t) + ".json").c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (jfd >= 0) {
            if (::write(jfd, js.data(), js.size()) != (ssize_t)js.size()) std::fprintf(stderr, "[dsv41-trace] sidecar write failed\n");
            ::close(jfd);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// Pure Expert Parallelism (--ep 2): ownership, peer allocation and routed-MoE FP32 AllReduce.
// ------------------------------------------------------------------------------------------------------------
bool DeepseekV41Model::ep_layer_sharded(const Layer& y) const {
    if (ep_size_ <= 1 || L_.empty()) return false;
    const Layer* p = &y;
    return p >= L_.data() && p < L_.data() + L_.size();
}

bool DeepseekV41Model::ep_owns_expert(const Layer& y, int e) const {
    if (!ep_layer_sharded(y)) return true;
    return dsv41_ep_owns(e, ep_rank_, ep_size_);
}

int DeepseekV41Model::ep_layer_local_experts(const Layer& y) const {
    if (!ep_layer_sharded(y)) return y.n_experts;
    return dsv41_ep_local_count(y.n_experts, ep_rank_, ep_size_);
}

// Dense per-rank layer key: owned expert e maps to local index e / ep_size because ownership is e % ep_size == ep_rank.
int DeepseekV41Model::ep_layer_key(const Layer& y, int e) const {
    if (!ep_layer_sharded(y)) return y.pool_key_base + e;
    return y.pool_key_base + e / ep_size_;
}

void DeepseekV41Model::setup_ep_alloc() {
    if (ep_size_ != 2) {
        throw std::runtime_error("Fail-closed: deepseek_v41 runtime P2P EP alloc currently supports ep_size=2 only (got " +
                                 std::to_string(ep_size_) + "); 4-rank sharding/planning is CPU-validated");
    }
    const int slot_rows = std::max(kDsv41EpSmallMaxRows, kDsv41EpArTileRows);
    ep_slot_elems_ = (size_t)slot_rows * (size_t)cfg_.H;
    ep_recv_bytes_ = 2u * ep_slot_elems_ * sizeof(float);
    ep_host_bytes_ = ep_slot_elems_ * sizeof(float);
    if (ep_peer_->p2p) {
        d_ep_recv_ = rt_->alloc_device_peer(ep_recv_bytes_, 4096);
        d_ep_flags_ = rt_->alloc_device_peer(64, 64);
        d_ep_sync_ = rt_->alloc_device_peer(256, 64);
        d_ep_peer_bufs_ = rt_->alloc_device_peer(2 * sizeof(uint64_t), 64);
        d_ep_peer_flags_ = rt_->alloc_device_peer(2 * sizeof(uint64_t), 64);
        rt_->memset_zero(d_ep_sync_, 256);
        rt_->memset_zero(d_ep_flags_, 64);
        auto get_ep_kernel = [&](const char* name) -> ze_kernel_handle_t {
            const ze_kernel_handle_t k = try_K(name);
            if (k == nullptr) {
                throw std::runtime_error(std::string("Fail-closed: deepseek_v41 --ep 2 needs kernel '") + name +
                                         "' (rebuild the kernel pack with kernels/build_all.sh)");
            }
            return k;
        };
        k_ep_ar_small_ = get_ep_kernel("dsv41_ep2_ar_small_f32");
        k_ep_barrier_ = get_ep_kernel("dsv41_ep2_barrier_peer");
        k_ep_reduce_ = get_ep_kernel("dsv41_ep2_reduce_f32");
        ze_kernel_indirect_access_flags_t ind = ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE |
                                                ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
                                                ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
        for (ze_kernel_handle_t k : {k_ep_ar_small_, k_ep_barrier_}) {
            ze_check(zeKernelSetIndirectAccess(k, ind), "zeKernelSetIndirectAccess(ep)");
        }
        rt_->sync();
    } else {
        h_ep_host_ = static_cast<uint8_t*>(rt_->alloc_host(ep_host_bytes_, 4096));
    }
    ep_peer_->publish_rank(ep_rank_, ep_peer_->p2p ? d_ep_recv_ : nullptr, ep_peer_->p2p ? d_ep_flags_ : nullptr,
                          ep_peer_->p2p ? nullptr : static_cast<void*>(h_ep_host_), ep_recv_bytes_, slot_rows,
                          ep_slot_elems_, ep_size_);
}

void DeepseekV41Model::link_ep_peers() {
    if (ep_size_ <= 1) return;
    if (ep_size_ != 2) {
        throw std::runtime_error("Fail-closed: deepseek_v41 runtime P2P EP link currently supports ep_size=2 only (got " +
                                 std::to_string(ep_size_) + "); 4-rank sharding/planning is CPU-validated");
    }
    if (!ep_peer_) throw std::runtime_error("Fail-closed: deepseek_v41 --ep 2 link without peer coordinator");
    if (!ep_peer_->p2p) {
        if (!h_ep_host_ || !ep_peer_->rank_host[1 - ep_rank_]) {
            throw std::runtime_error("Fail-closed: deepseek_v41 --ep 2 host fallback buffer missing");
        }
        ep_peer_->mark_linked(ep_rank_);
        return;
    }
    if (!ep_peer_->rank_recv[0] || !ep_peer_->rank_recv[1] || !ep_peer_->rank_flags[0] || !ep_peer_->rank_flags[1]) {
        throw std::runtime_error("Fail-closed: deepseek_v41 --ep 2 peer buffers were not published by both ranks");
    }
    const uint64_t bufs[2] = {reinterpret_cast<uint64_t>(ep_peer_->rank_recv[0]),
                              reinterpret_cast<uint64_t>(ep_peer_->rank_recv[1])};
    const uint64_t flags[2] = {reinterpret_cast<uint64_t>(ep_peer_->rank_flags[0]),
                               reinterpret_cast<uint64_t>(ep_peer_->rank_flags[1])};
    rt_->h2d(d_ep_peer_bufs_, bufs, sizeof(bufs));
    rt_->h2d(d_ep_peer_flags_, flags, sizeof(flags));
    rt_->sync();
    ep_peer_recv_ = ep_peer_->rank_recv[1 - ep_rank_];
    const size_t rb = ep_peer_->recv_bytes ? ep_peer_->recv_bytes : ep_recv_bytes_;
    for (int r = 0; r < 2; ++r) {
        ze_check(zeContextMakeMemoryResident(rt_->context_, rt_->device_, ep_peer_->rank_recv[r], rb),
                 "zeContextMakeMemoryResident(ep_recv)");
        ze_check(zeContextMakeMemoryResident(rt_->context_, rt_->device_, ep_peer_->rank_flags[r], 64),
                 "zeContextMakeMemoryResident(ep_flags)");
    }
    ep_peer_->mark_linked(ep_rank_);
}

void DeepseekV41Model::ep_allreduce_routed(void* acc, int S) {
    if (ep_size_ <= 1 || S <= 0) return;
    if (ep_size_ != 2) {
        throw std::runtime_error("Fail-closed: deepseek_v41 runtime P2P EP AllReduce currently supports ep_size=2 only (got " +
                                 std::to_string(ep_size_) + "); 4-rank sharding/planning is CPU-validated");
    }
    if (!ep_peer_) throw std::runtime_error("Fail-closed: deepseek_v41 --ep 2 AllReduce without peer coordinator");
    const int H = cfg_.H;
    if (ep_peer_->p2p) {
        // Align both CPU workers after their independent NVMe/RAM residency work so neither GPU enters the P2P
        // spin-wait while the peer is still stalled on cold NVMe pread().
        const auto tb = std::chrono::steady_clock::now();
        ep_peer_->host_barrier(2);
        if (call_phase_ != DsExecPhase::Prefill)
            dec_.ep_skew_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
    }
    if (!ep_peer_->p2p) {
        // Host-USM staging fallback when the two devices cannot reach each other's memory. Both worker threads write
        // their own pinned host tile, synchronize, add the peer tile in rank order, and upload the sum.
        if (!h_ep_host_ || !ep_peer_->rank_host[1 - ep_rank_]) {
            throw std::runtime_error("Fail-closed: deepseek_v41 --ep 2 host fallback buffer missing");
        }
        void* peer_host = ep_peer_->rank_host[1 - ep_rank_];
        for (int r0 = 0; r0 < S; r0 += kDsv41EpArTileRows) {
            const int tr = std::min(kDsv41EpArTileRows, S - r0);
            const size_t bytes = (size_t)tr * (size_t)H * sizeof(float);
            const size_t n = (size_t)tr * (size_t)H;
            rt_->d2h(h_ep_host_, (uint8_t*)acc + (size_t)r0 * (size_t)H * 4, bytes);
            rt_->sync();
            auto tb = std::chrono::steady_clock::now();
            ep_peer_->host_barrier(2);
            if (call_phase_ != DsExecPhase::Prefill)
                dec_.ep_skew_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
            float* own = reinterpret_cast<float*>(h_ep_host_);
            const float* peer = reinterpret_cast<const float*>(peer_host);
            if (ep_rank_ == 0) for (size_t i = 0; i < n; ++i) own[i] = own[i] + peer[i];
            else for (size_t i = 0; i < n; ++i) own[i] = peer[i] + own[i];
            ep_peer_->host_barrier(2);
            rt_->h2d((uint8_t*)acc + (size_t)r0 * (size_t)H * 4, h_ep_host_, bytes);
        }
        return;
    }
    if (!d_ep_recv_ || !ep_peer_recv_ || !d_ep_sync_ || !d_ep_peer_bufs_ || !d_ep_peer_flags_) {
        throw std::runtime_error("Fail-closed: deepseek_v41 --ep 2 peer buffers are not linked");
    }
    if (S <= kDsv41EpSmallMaxRows) {
        ++ep_epoch_;
        rt_->launch(k_ep_ar_small_, (uint32_t)S, 1u, 1u, 256u, 1u, 1u,
                    reinterpret_cast<float*>(acc), d_ep_peer_bufs_, d_ep_peer_flags_, reinterpret_cast<uint32_t*>(d_ep_sync_),
                    ep_rank_, S, H, (int)ep_slot_elems_);
        return;
    }
    for (int r0 = 0; r0 < S; r0 += kDsv41EpArTileRows) {
        const int tr = std::min(kDsv41EpArTileRows, S - r0);
        const size_t bytes = (size_t)tr * (size_t)H * sizeof(float);
        const uint32_t slot = (++ep_epoch_) & 1u;
        const size_t off = (size_t)slot * ep_slot_elems_;
        rt_->d2d(reinterpret_cast<float*>(ep_peer_recv_) + off,
                 reinterpret_cast<const float*>(acc) + (size_t)r0 * (size_t)H, bytes);
        rt_->launch(k_ep_barrier_, 1u, 1u, 1u, 1u, 1u, 1u, d_ep_peer_flags_, reinterpret_cast<uint32_t*>(d_ep_sync_), ep_rank_);
        const int n_elems = tr * H;
        const uint32_t gx = (uint32_t)(((size_t)(n_elems >> 2) + 255u) / 256u);
        rt_->launch(k_ep_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
                    reinterpret_cast<float*>(acc) + (size_t)r0 * (size_t)H,
                    reinterpret_cast<const float*>(d_ep_recv_) + off, n_elems, ep_rank_);
    }
}

// One routing record per MoE call (format: tools/dsv41_trace_format.md). A single write() on an O_APPEND fd
// keeps records from the two pipeline stages whole.
void DeepseekV41Model::trace_moe(const Layer& y, int layer_id, int S, int k, DsExecPhase phase, const TierCounters& before,
                                 const int32_t* pred, int kp) {
    std::vector<uint8_t> rec;
    auto put = [&](const void* p, size_t n) { rec.insert(rec.end(), (const uint8_t*)p, (const uint8_t*)p + n); };
    const uint32_t magic = 0x5452444Du;
    const uint8_t ph = (uint8_t)(phase == DsExecPhase::Prefill ? 0 : phase == DsExecPhase::Decode ? 1 : phase == DsExecPhase::Verify ? 2 : 3);
    const uint8_t stage = (uint8_t)(lb_ == 0 ? 0 : 1);
    const uint16_t lid = (uint16_t)layer_id;
    const int32_t sp = pos_, s32 = S, k32 = k, e32 = y.n_experts, kp32 = pred ? kp : 0;
    const uint32_t d1 = (uint32_t)(tc_.vram_hit - before.vram_hit), d2 = (uint32_t)(tc_.host_hit - before.host_hit),
                   d3 = (uint32_t)(tc_.ckpt_read - before.ckpt_read);
    put(&magic, 4); put(&ph, 1); put(&stage, 1); put(&lid, 2);
    put(&sp, 4); put(&s32, 4); put(&k32, 4); put(&e32, 4);
    put(&d1, 4); put(&d2, 4); put(&d3, 4); put(&kp32, 4);
    put(h_router_idx_, (size_t)S * k * 4);
    put(h_router_w_, (size_t)S * k * 4);
    if (pred && kp > 0) put(pred, (size_t)S * kp * 4);
    if (::write(trace_fd_, rec.data(), rec.size()) != (ssize_t)rec.size()) std::fprintf(stderr, "[dsv41-trace] write failed\n");
}

// validate(): summary of what was checked, plus a CPU decode of the first and last row of every Engram table
void DeepseekV41Model::finish_report() {
    const auto& c = cfg_;
    char b[512];
    size_t n_tensors = st_.num_tensors();
    for (const auto& e : extra_st_) n_tensors += e->num_tensors();
    std::snprintf(b, sizeof(b), "deepseek_v41 checkpoint OK: %d layers, H=%d, %d experts x %d layers (%s%s), %zu tensors checked\n",
                  c.n_layers, c.H, c.E, c.n_layers,
                  exl3_ ? "exl3_mul1" : (x3_ ? "xebit3_g16_v1" : "MXFP4"),
                  x3_ ? (x3_bc_ ? " + bias_corr" : ", no bias_corr") : "",
                  n_tensors);
    report_ = b;
    for (const auto& n : part_names_) report_ += "  expert part: " + n + "\n";
    if (x3_) for (const auto& [k, sha] : c.had_sign_sha) report_ += "  hadamard signs K=" + std::to_string(k) + " sha256 " + sha + " (verified)\n";
    if (estore_) {
        for (size_t li = 0; li < c.engram_layers.size(); ++li) {
            const auto& t = estore_->table((int)li);
            const int64_t probe[2] = {0, t.rows - 1};
            std::vector<uint8_t> codes(2 * (size_t)t.payload), sc(2 * DsEngramStore::kScaleBytes);
            estore_->fetch((int)li, probe, 2, codes.data(), sc.data());
            double amax = 0;
            for (int r = 0; r < 2; ++r)
                for (int i = 0; i < 256; ++i) {
                    const uint8_t sb = sc[(size_t)r * 8 + i / 32];
                    const float scale = sb == 0 ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, (int)sb - 127);
                    float v;
                    if (t.fmt == DsEngramFormat::Lm4) {
                        const uint8_t byte = codes[(size_t)r * 128 + i / 2];
                        v = t.centroids[(i & 1) ? byte >> 4 : byte & 15] * scale;
                    } else {
                        const uint8_t q = codes[(size_t)r * 256 + i];
                        const int e = (q >> 3) & 15, m = q & 7;
                        v = (e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7)) * ((q & 0x80) ? -1.0f : 1.0f) * scale;
                        if ((q & 0x7F) == 0x7F) v = NAN;
                    }
                    if (!std::isfinite(v)) throw std::runtime_error("Fail-closed: Engram layer " + std::to_string(t.layer) + " row " + std::to_string(probe[r]) + " decodes to a non-finite value");
                    amax = std::max(amax, (double)std::fabs(v));
                }
            std::snprintf(b, sizeof(b), "  engram layer %d: %s, %lld rows, %s, rows 0 and %lld decode finite (max |v| %.4g)\n", t.layer,
                          t.fmt == DsEngramFormat::Lm4 ? "LM4" : "FP8", (long long)t.rows, t.where.c_str(), (long long)(t.rows - 1), amax);
            report_ += b;
        }
        report_ += "  engram hash metadata: token_map, multipliers, primes, offsets, pad_id (shapes and bucket ranges verified)\n";
    }
}

void* DeepseekV41Model::dalloc(size_t bytes) { return dry_ ? nullptr : dev_alloc(bytes, 64); }

// Every device / host allocation of the model is owned by it and returned in the destructor, so a runtime can host
// several models over its life (pipeline stages, tests).
void* DeepseekV41Model::dev_alloc(size_t bytes, size_t align) {
    void* p = rt_->alloc_device(bytes, align);
    dev_owned_.push_back({p, bytes});
    vram_hwm_ = std::max<uint64_t>(vram_hwm_, rt_->alloc_device_bytes_);
    return p;
}
void DeepseekV41Model::dzero(void* p, size_t bytes) { if (!dry_) rt_->memset_zero(p, bytes); }
void DeepseekV41Model::dh2d(void* d, const void* h, size_t bytes) { if (!dry_) rt_->h2d(d, h, bytes); }
void DeepseekV41Model::dsync() { if (!dry_) rt_->sync(); }

// One routed expert: every part checked against the declared expert_dtype; the other format's names must be absent.
void DeepseekV41Model::load_expert(Layer& y, const std::string& expert_prefix, int e) {
    const auto& c = cfg_;
    const std::string ep = expert_prefix + std::to_string(e) + ".";
    const char* proj[3] = {"w1", "w3", "w2"};
    auto need_absent = [&](const std::string& n) {
        if (st_.has(n)) throw std::runtime_error("Fail-closed: " + n + " present but expert_dtype is " + c.expert_dtype);
    };
    auto check = [&](const std::string& n, const char* dtype, std::vector<int64_t> shape, const char* alt = nullptr) -> const TensorView* {
        if (!st_.has(n)) throw std::runtime_error("Fail-closed: missing expert tensor " + n);
        const auto& tv = st_.get(n);
        if ((tv.dtype != dtype && !(alt && tv.dtype == alt)) || tv.shape != shape) {
            std::string sh;
            for (auto d : shape) sh += std::to_string(d) + ",";
            throw std::runtime_error("Fail-closed: expert tensor " + n + " must be " + dtype + " [" + sh + "] (got " + tv.dtype + ")");
        }
        return &tv;
    };
    const bool is_layer_exl3 = (y.expert_fmt == Layer::ExpertFmt::Exl3);
    const bool is_layer_x3 = (y.expert_fmt == Layer::ExpertFmt::XeBit3);
    std::vector<const TensorView*> parts;
    Exl3ExpertMeta em{};
    size_t em_off = 0;
    for (int pj = 0; pj < 3; ++pj) {
        const int64_t N = pj == 2 ? c.H : c.inter, Kd = pj == 2 ? c.inter : c.H;
        const std::string pp = ep + proj[pj];
        if (is_layer_exl3) {
            const TensorView *tr = nullptr, *suh = nullptr, *svh = nullptr;
            const int bits2 = dsv41_check_exl3_trellis(st_, pp, (int)N, (int)Kd, &tr, &suh, &svh);
            em.bits2[(size_t)pj] = bits2;
            const TensorView* tvs[3] = {tr, suh, svh};
            for (int q = 0; q < 3; ++q) {
                em.off[(size_t)(pj * 3 + q)] = em_off;
                em_off = (em_off + tvs[q]->nbytes + 255) / 256 * 256;
                parts.push_back(tvs[q]);
            }
        } else if (!is_layer_x3) {
            for (const char* sfx : {".q_pack", ".u_pack", ".d_row", ".bias_corr"}) need_absent(pp + sfx);
            parts.push_back(check(pp + ".weight", "I8", {N, Kd / 2}));
            parts.push_back(check(pp + ".scale", "F8_E8M0", {N, Kd / 32}));
        } else {
            for (const char* sfx : {".weight", ".scale"}) need_absent(pp + sfx);
            parts.push_back(check(pp + ".q_pack", "I32", {3 * Kd / 32, N}));
            parts.push_back(check(pp + ".u_pack", "I16", {Kd / 64, N}, "U16"));
            parts.push_back(check(pp + ".d_row", "F32", {N}));
            const bool bc = st_.has(pp + ".bias_corr");
            if (bc != x3_bc_) throw std::runtime_error("Fail-closed: bias_corr must be present for every XeBit3 expert projection or for none (" + pp + ")");
            parts.push_back(bc ? check(pp + ".bias_corr", "F32", {N}) : nullptr);
        }
    }
    em.total_bytes = em_off;
    if (is_layer_exl3 && parts.size() == 9) {
        const uint32_t f0 = parts[0]->file_idx;
        bool same_file = true;
        uint64_t lo = parts[0]->file_off, hi = parts[0]->file_off + parts[0]->nbytes;
        for (size_t q = 1; q < 9; ++q) {
            if (parts[q]->file_idx != f0) { same_file = false; break; }
            lo = std::min(lo, parts[q]->file_off);
            hi = std::max(hi, parts[q]->file_off + parts[q]->nbytes);
        }
        bool aligned_u16 = true;
        for (size_t q = 0; q < 9; ++q) {
            if (((parts[q]->file_off - lo) & 1ULL) != 0) aligned_u16 = false;
        }
        if (same_file && aligned_u16 && hi > lo && (hi - lo) <= em.total_bytes + 65536u) {
            em.contiguous = true;
            em.ext_file_idx = f0;
            em.ext_file_off = lo;
            em.ext_bytes = (size_t)(hi - lo);
            for (size_t q = 0; q < 9; ++q) em.raw_off[q] = (size_t)(parts[q]->file_off - lo);
        }
    }
    y.experts[(size_t)e] = std::move(parts);
    if (is_layer_exl3) y.exl3_meta[(size_t)e] = em;
}

void DeepseekV41Model::load_weights() {
    const auto& c = cfg_;
    const int H = c.H;
    exl3_ = c.is_exl3;
    x3_ = !exl3_ && c.expert_dtype == "xebit3_g16_v1";
    x3_bc_ = x3_ && st_.has("layers.0.ffn.experts.0.w1.bias_corr");
    part_names_.clear();
    for (const char* pj : {"w1", "w3", "w2"}) {
        if (exl3_) {
            for (const char* sfx : {".trellis", ".suh", ".svh"}) part_names_.push_back(std::string(pj) + sfx);
        } else if (!x3_) {
            part_names_.push_back(std::string(pj) + ".weight");
            part_names_.push_back(std::string(pj) + ".scale");
        } else {
            for (const char* sfx : {".q_pack", ".u_pack", ".d_row", ".bias_corr"}) part_names_.push_back(std::string(pj) + sfx);
        }
    }
    if (x3_) {
        for (int K : {c.H, c.inter}) {
            std::string sha;
            for (const auto& [k, h] : c.had_sign_sha) if (k == K) sha = h;
            const auto sg = make_hadamard_signs(K, c.had_seed, sha, true);   // throws on a hash mismatch
            void* d = dalloc(sg.size());
            dh2d(d, sg.data(), sg.size());
            dsync();
            (K == c.H ? signs_H_ : signs_I_) = d;
        }
    }
    // a pipeline stage loads only its own layers; embed on the first stage, final norm + head on the last
    const bool first = lb_ == 0, last_stage = le_ == c.n_layers;
    if (first || dry_) {
        bool embed_host = (first && !dry_ && c.E >= 64);
        if (const char* eh = std::getenv("XE_EMBED_HOST"); eh && *eh) {
            const std::string s(eh);
            if (s == "0" || s == "off" || s == "false") embed_host = false;
            else if (s == "1" || s == "on" || s == "true") embed_host = (first && !dry_);
            else throw std::runtime_error("Fail-closed: XE_EMBED_HOST must be 0 or 1 (got '" + s + "')");
        }
        if (embed_host) {
            const auto& tv = st_.get("embed.weight");
            if ((tv.dtype != "BF16" && tv.dtype != "F16") ||
                tv.shape.size() != 2 || tv.shape[0] != c.vocab || tv.shape[1] != H) {
                throw std::runtime_error("Fail-closed: embed.weight bad dtype/shape for host-gather");
            }
            embed_tv_ = &tv;
            h_embed_stage_ = static_cast<uint16_t*>(rt_->alloc_host((size_t)kEmbedHostStrip * (size_t)H * 2u, 64));
            d_embed_stage_ = rt_->alloc_device((size_t)kEmbedHostStrip * (size_t)H * 2u, 64);
            d_embed_seq_ids_ = rt_->alloc_device((size_t)kEmbedHostStrip * 4u, 64);
            std::vector<int32_t> seq((size_t)kEmbedHostStrip);
            for (int i = 0; i < kEmbedHostStrip; ++i) seq[(size_t)i] = i;
            rt_->h2d(d_embed_seq_ids_, seq.data(), seq.size() * 4u);
            rt_->sync();
            std::fprintf(stderr,
                         "[deepseek_v41] stage=[%d,%d) embed.weight: mmap host-gather (reclaimed %.1f MiB VRAM)\n",
                         lb_, le_, (double)tv.nbytes / (1024.0 * 1024.0));
        } else {
            embed_ = upload_tensor_bf16_or_f16("embed.weight", {c.vocab, H});
        }
    }
    if (last_stage || dry_) {
        if (exl3_ && st_.has("head.trellis")) head_exl3_ = load_exl3("head", c.vocab, H);
        else head_ = upload_tensor_bf16_or_f16("head.weight", {c.vocab, H});
        final_norm_ = upload_tensor_bf16_or_f16("norm.weight", {H});
    }
    L_.resize((size_t)c.n_layers);
    const int mix = (2 + c.hc) * c.hc;
    for (int l = lb_; l < le_; ++l) {
        Layer& y = L_[(size_t)l];
        const std::string p = "layers." + std::to_string(l) + ".";
        y.layer_id = l;
        y.ratio = c.compress_ratios[(size_t)l];
        y.kv_src = c.is_kv_src(l);
        y.idx_src = c.is_idx_src(l);
        y.owns_k = y.idx_src && y.kv_src;
        y.cand_src = l == c.cand_src;
        y.uses_cand = y.idx_src && c.cand_src >= 0 && c.cand_src < l;
        y.engram = c.engram_index(l);
        y.attn_norm = upload_tensor_bf16_or_f16(p + "attn_norm.weight", {H});
        y.ffn_norm = upload_tensor_bf16_or_f16(p + "ffn_norm.weight", {H});
        y.hc_attn_fn = upload_tensor_f32_or_f16(p + "hc_attn_fn", {mix, c.hc * H});
        y.hc_attn_scale = upload_tensor_f32_or_f16(p + "hc_attn_scale", {3});
        y.hc_attn_base = upload_tensor_f32_or_f16(p + "hc_attn_base", {mix});
        y.hc_ffn_fn = upload_tensor_f32_or_f16(p + "hc_ffn_fn", {mix, c.hc * H});
        y.hc_ffn_scale = upload_tensor_f32_or_f16(p + "hc_ffn_scale", {3});
        y.hc_ffn_base = upload_tensor_f32_or_f16(p + "hc_ffn_base", {mix});
        y.wq_a = load_dense_lin(p + "attn.wq_a", c.q_lora, H);
        y.q_norm = upload_tensor_bf16_or_f16(p + "attn.q_norm.weight", {c.q_lora});
        y.wq_b = load_dense_lin(p + "attn.wq_b", c.n_heads * c.head_dim, c.q_lora);
        y.wkv = load_dense_lin(p + "attn.wkv", c.head_dim, H);
        y.kv_norm = upload_tensor_bf16_or_f16(p + "attn.kv_norm.weight", {c.head_dim});
        if (exl3_ && st_.has(p + "attn.wo_a.slice.0.trellis")) {
            load_wo_a_slices(y, p);
        } else {
            y.wo_a = load_dense_lin(p + "attn.wo_a", c.o_groups * c.o_lora, c.n_heads * c.head_dim / c.o_groups);
            if (y.wo_a.kind != DsLin::Kind::Fp8) {
                throw std::runtime_error("Fail-closed: unsliced non-FP8 attn.wo_a is unsupported (" + p + "attn.wo_a)");
            }
        }
        y.wo_b = load_dense_lin(p + "attn.wo_b", H, c.o_groups * c.o_lora);
        y.sink = upload_tensor_f32_or_f16(p + "attn.attn_sink", {c.n_heads});
        if (y.kv_src) {
            y.c_wkv = load_dense_lin(p + "attn.compressor.wkv", c.head_dim, H, /*allow_bf16_or_f16=*/true);
            if (y.ratio > 1) {
                y.c_wgate = load_dense_lin(p + "attn.compressor.wgate", c.head_dim, H, /*allow_bf16_or_f16=*/true);
                y.c_wgate.suh_as_pair = exl3_same_suh(p + "attn.compressor.wkv", p + "attn.compressor.wgate");
            }
            y.c_norm = upload_tensor_bf16_or_f16(p + "attn.compressor.norm.weight", {c.head_dim});
            const size_t rows = (size_t)opt_.max_seq_len / (size_t)y.ratio;
            y.cmp_kv_stride = rows * c.head_dim * 2;
            y.cmp_kv_base = dalloc(y.cmp_kv_stride * (size_t)num_slots_);
            dzero(y.cmp_kv_base, y.cmp_kv_stride * (size_t)num_slots_);
            y.cmp_kv = y.cmp_kv_base;
            if (y.ratio > 1) {
                y.c_state_kv_stride = (size_t)y.ratio * c.head_dim * 4;
                y.c_state_sc_stride = (size_t)y.ratio * c.head_dim * 4;
                y.c_state_kv_base = dalloc(y.c_state_kv_stride * (size_t)num_slots_);
                y.c_state_sc_base = dalloc(y.c_state_sc_stride * (size_t)num_slots_);
                dzero(y.c_state_kv_base, y.c_state_kv_stride * (size_t)num_slots_);
                dzero(y.c_state_sc_base, y.c_state_sc_stride * (size_t)num_slots_);
                y.c_state_kv = y.c_state_kv_base;
                y.c_state_sc = y.c_state_sc_base;
                y.c_state_kv_bak = dalloc((size_t)y.ratio * c.head_dim * 4);
                y.c_state_sc_bak = dalloc((size_t)y.ratio * c.head_dim * 4);
                y.c_verify_kv = dalloc((size_t)kMaxVerify * c.head_dim * 4);
                y.c_verify_sc = dalloc((size_t)kMaxVerify * c.head_dim * 4);
            }
        }
        if (y.idx_src) {
            y.i_wq_b = load_dense_lin(p + "attn.indexer.wq_b", c.idx_heads * c.idx_dim, c.q_lora);
            y.i_wq_b.suh_as_pair = exl3_same_suh(p + "attn.wq_b", p + "attn.indexer.wq_b");
            y.i_wproj = upload_tensor_bf16_or_f16(p + "attn.indexer.weights_proj.weight", {c.idx_heads, H});
            if (y.owns_k) {
                y.i_wk = upload_tensor_bf16_or_f16(p + "attn.indexer.wk.weight", {c.idx_dim, c.head_dim});
                y.i_knorm = upload_tensor_bf16_or_f16(p + "attn.indexer.k_norm.weight", {c.idx_dim});
                const size_t rows = (size_t)opt_.max_seq_len / (size_t)y.ratio;
                y.idx_k_stride = rows * c.idx_dim * 2;
                y.idx_k_base = dalloc(y.idx_k_stride * (size_t)num_slots_);
                dzero(y.idx_k_base, y.idx_k_stride * (size_t)num_slots_);
                y.idx_k = y.idx_k_base;
            }
        } else if (st_.has(p + "attn.indexer.wq_b.weight") || st_.has(p + "attn.indexer.wq_b.trellis")) {
            throw std::runtime_error("Fail-closed: layer " + std::to_string(l) + " has indexer weights but is not an index source");
        }
        y.win_kv_stride = (size_t)c.window * c.head_dim * 2;
        y.win_kv_base = dalloc(y.win_kv_stride * (size_t)num_slots_);
        dzero(y.win_kv_base, y.win_kv_stride * (size_t)num_slots_);
        y.win_kv = y.win_kv_base;
        y.win_kv_bak = dalloc((size_t)kMaxVerify * c.head_dim * 2);
        y.gate_w = upload_tensor_bf16_or_f16(p + "ffn.gate.weight", {c.E, H});
        y.gate_b = upload_tensor_f32_or_f16(p + "ffn.gate.bias", {c.E});
        y.sw1 = load_dense_lin(p + "ffn.shared_experts.w1", c.inter, H);
        y.sw2 = load_dense_lin(p + "ffn.shared_experts.w2", H, c.inter);
        y.sw3 = load_dense_lin(p + "ffn.shared_experts.w3", c.inter, H);
        y.sw3.suh_as_pair = exl3_same_suh(p + "ffn.shared_experts.w1", p + "ffn.shared_experts.w3");
        y.expert_fmt = exl3_ ? Layer::ExpertFmt::Exl3 : (x3_ ? Layer::ExpertFmt::XeBit3 : Layer::ExpertFmt::Fp4);
        y.n_experts = c.E;
        y.top_k = c.top_k;
        y.experts.resize((size_t)c.E);
        if (y.expert_fmt == Layer::ExpertFmt::Exl3) y.exl3_meta.resize((size_t)c.E);
        const std::string ex_pref = p + "ffn.experts.";
        for (int e = 0; e < c.E; ++e) load_expert(y, ex_pref, e);
        if (y.engram >= 0) {
            const int ncol = c.engram_heads * (c.engram_max_ngram - 1);
            y.e_wkv = load_dense_lin(p + "engram.wkv", H * (c.hc + 1), ncol * c.engram_dim, /*allow_bf16_or_f16=*/true);
            // w = q_weight.float() * k_weight.float() (exact: a bf16 x bf16 product fits fp32)
            const auto& qw = st_.get(p + "engram.q_weight");
            const auto& kw = st_.get(p + "engram.k_weight");
            if (qw.dtype != "BF16" || kw.dtype != "BF16" || qw.shape != std::vector<int64_t>{c.hc, H} || kw.shape != qw.shape)
                throw std::runtime_error("Fail-closed: engram q_weight / k_weight must be BF16 [hc, H]");
            std::vector<float> wqk((size_t)c.hc * H);
            for (size_t i = 0; i < wqk.size(); ++i) {
                uint16_t a, b;
                std::memcpy(&a, qw.data + 2 * i, 2);
                std::memcpy(&b, kw.data + 2 * i, 2);
                const uint32_t ua = (uint32_t)a << 16, ub = (uint32_t)b << 16;
                float fa, fb;
                std::memcpy(&fa, &ua, 4);
                std::memcpy(&fb, &ub, 4);
                wqk[i] = fa * fb;
            }
            y.e_wqk = dalloc(wqk.size() * 4);
            dh2d(y.e_wqk, wqk.data(), wqk.size() * 4);
            dsync();
        }
    }
    bool own_engram = dry_;
    for (int L : c.engram_layers) own_engram |= L >= lb_ && L < le_;
    if (!c.engram_layers.empty() && own_engram) {
        std::vector<const SafetensorsStore*> stores{&st_};
        for (auto& s : extra_st_) stores.push_back(s.get());
        auto find = [&](const std::string& n) -> const TensorView& {
            for (const auto* s : stores) if (s->has(n)) return s->get(n);
            throw std::runtime_error("Fail-closed: Engram hash metadata " + n + " missing (generate it with tools/dsv41_engram_meta.py)");
        };
        const int nL = (int)c.engram_layers.size(), ng = c.engram_max_ngram, nh = c.engram_heads;
        auto take = [&](const std::string& n, const std::string& dt, const std::vector<int64_t>& shp, auto& out) {
            const auto& tv = find(n);
            if (tv.dtype != dt || tv.shape != shp) throw std::runtime_error("Fail-closed: " + n + " has the wrong dtype or shape");
            out.resize(tv.nbytes / sizeof(out[0]));
            std::memcpy(out.data(), tv.data, tv.nbytes);
        };
        ehash_.n_layers = nL;
        ehash_.max_ngram = ng;
        ehash_.n_heads = nh;
        take("engram.token_map", "I32", {c.vocab}, ehash_.token_map);
        take("engram.hash_multipliers", "I64", {nL, ng}, ehash_.multipliers);
        take("engram.hash_primes", "I64", {nL, ng - 1, nh}, ehash_.primes);
        take("engram.hash_offsets", "I64", {nL, (ng - 1) * nh}, ehash_.offsets);
        std::vector<int32_t> pad;
        take("engram.pad_id", "I32", {1}, pad);
        ehash_.pad_id = pad[0];
        for (int32_t v : ehash_.token_map)
            if (v < 0) throw std::runtime_error("Fail-closed: engram.token_map has a negative compressed id");
        if (ehash_.pad_id < 0) throw std::runtime_error("Fail-closed: engram.pad_id is negative");
        // every bucket range must fit the table (offsets + prime <= rows)
        for (int li = 0; li < nL; ++li)
            for (int col = 0; col < (ng - 1) * nh; ++col) {
                const int64_t off = ehash_.offsets[(size_t)li * (ng - 1) * nh + col], pr = ehash_.primes[(size_t)li * (ng - 1) * nh + col];
                if (pr <= 0 || off < 0) throw std::runtime_error("Fail-closed: Engram hash primes must be positive and offsets non-negative");
                const int64_t end = off + pr;
                if (end > c.engram_rows[(size_t)li]) throw std::runtime_error("Fail-closed: Engram hash range exceeds engram_num_embeddings");
            }
        std::vector<std::string> dirs{model_dir_};
        for (const auto& d : opt_.engram_dirs) dirs.push_back(d);
        estore_ = std::make_unique<DsEngramStore>(stores, dirs, c.engram_layers, c.engram_rows, opt_.engram_format,
                                                  opt_.engram_cache_rows, opt_.io_threads);
        e_cent_.assign(c.engram_layers.size(), nullptr);
        for (size_t li = 0; li < c.engram_layers.size(); ++li) {
            const auto& t = estore_->table((int)li);
            if (t.fmt != DsEngramFormat::Lm4) continue;
            e_cent_[li] = dalloc(16 * sizeof(float));
            dh2d(e_cent_[li], t.centroids, 16 * sizeof(float));
            dsync();
        }
    }
    if (last_stage && opt_.load_dspark && c.has_dspark_config() && st_.has("mtp.0.attn_norm.weight")) {
        load_dspark_weights();
    }
    if (exl3_ && !dry_) {
        const int G = c.o_groups;
        // The grouped wo_a slot copy and table buffer are prefill-only scratch: allocated lazily through buf() on the
        // first grouped wo_a call (so they are lent during the prefill loan and never shrink the expert slab).
        if (G >= 1 && G <= 16) {
            const size_t tcap = dsv41_woa_table_capacity(G);
            if (tcap > 0) {
                wo_a_tab_cap_ = tcap;
                for (int l = 0; l < kWoaTabLanes; ++l) {
                    h_woa_tab_[l] = static_cast<int32_t*>(rt_->alloc_host(tcap, 64));
                }
            }
        }
    }
    dsync();
}

void DeepseekV41Model::load_dspark_weights() {
    const auto& c = cfg_;
    const int H = c.H;
    const int mix = (2 + c.hc) * c.hc;
    dspark_.layers.resize((size_t)c.dspark_n_layers);
    dspark_.main_proj = load_dense_lin("mtp.0.main_proj", H, H * (int)c.dspark_target_layers.size(), /*allow_bf16_or_f16=*/true);
    dspark_.main_norm = upload_tensor_bf16_or_f16("mtp.0.main_norm.weight", {H});
    for (int m = 0; m < c.dspark_n_layers; ++m) {
        Layer& y = dspark_.layers[(size_t)m];
        const std::string p = "mtp." + std::to_string(m) + ".";
        y.layer_id = 64 + m;
        y.ratio = 0;
        y.attn_norm = upload_tensor_bf16_or_f16(p + "attn_norm.weight", {H});
        y.ffn_norm = upload_tensor_bf16_or_f16(p + "ffn_norm.weight", {H});
        y.hc_attn_fn = upload_tensor_f32_or_f16(p + "hc_attn_fn", {mix, c.hc * H});
        y.hc_attn_scale = upload_tensor_f32_or_f16(p + "hc_attn_scale", {3});
        y.hc_attn_base = upload_tensor_f32_or_f16(p + "hc_attn_base", {mix});
        y.hc_ffn_fn = upload_tensor_f32_or_f16(p + "hc_ffn_fn", {mix, c.hc * H});
        y.hc_ffn_scale = upload_tensor_f32_or_f16(p + "hc_ffn_scale", {3});
        y.hc_ffn_base = upload_tensor_f32_or_f16(p + "hc_ffn_base", {mix});
        y.wq_a = load_dense_lin(p + "attn.wq_a", c.q_lora, H);
        y.q_norm = upload_tensor_bf16_or_f16(p + "attn.q_norm.weight", {c.q_lora});
        y.wq_b = load_dense_lin(p + "attn.wq_b", c.n_heads * c.head_dim, c.q_lora);
        y.wkv = load_dense_lin(p + "attn.wkv", c.head_dim, H);
        y.kv_norm = upload_tensor_bf16_or_f16(p + "attn.kv_norm.weight", {c.head_dim});
        if (exl3_ && st_.has(p + "attn.wo_a.slice.0.trellis")) {
            load_wo_a_slices(y, p);
        } else {
            y.wo_a = load_dense_lin(p + "attn.wo_a", c.o_groups * c.o_lora, c.n_heads * c.head_dim / c.o_groups);
            if (y.wo_a.kind != DsLin::Kind::Fp8) {
                throw std::runtime_error("Fail-closed: unsliced non-FP8 attn.wo_a is unsupported (" + p + "attn.wo_a)");
            }
        }
        y.wo_b = load_dense_lin(p + "attn.wo_b", H, c.o_groups * c.o_lora);
        y.sink = upload_tensor_f32_or_f16(p + "attn.attn_sink", {c.n_heads});
        y.win_kv = dalloc((size_t)c.window * c.head_dim * 2);
        dzero(y.win_kv, (size_t)c.window * c.head_dim * 2);
        y.gate_w = upload_tensor_bf16_or_f16(p + "ffn.gate.weight", {c.dspark_E, H});
        y.gate_b = upload_tensor_f32_or_f16(p + "ffn.gate.bias", {c.dspark_E});
        y.sw1 = load_dense_lin(p + "ffn.shared_experts.w1", c.inter, H);
        y.sw2 = load_dense_lin(p + "ffn.shared_experts.w2", H, c.inter);
        y.sw3 = load_dense_lin(p + "ffn.shared_experts.w3", c.inter, H);
        y.sw3.suh_as_pair = exl3_same_suh(p + "ffn.shared_experts.w1", p + "ffn.shared_experts.w3");
        const std::string ex_pref = p + "ffn.experts.";
        if (exl3_ && st_.has(ex_pref + "0.w1.trellis")) {
            y.expert_fmt = Layer::ExpertFmt::Exl3;
        } else if (x3_ && st_.has(ex_pref + "0.w1.q_pack")) {
            y.expert_fmt = Layer::ExpertFmt::XeBit3;
        } else {
            y.expert_fmt = Layer::ExpertFmt::Fp4;
        }
        y.n_experts = c.dspark_E;
        y.top_k = c.dspark_top_k;
        y.experts.resize((size_t)c.dspark_E);
        if (y.expert_fmt == Layer::ExpertFmt::Exl3) y.exl3_meta.resize((size_t)c.dspark_E);
        for (int e = 0; e < c.dspark_E; ++e) load_expert(y, ex_pref, e);
    }
    const std::string plast = "mtp." + std::to_string(c.dspark_n_layers - 1) + ".";
    dspark_.out_norm = upload_tensor_bf16_or_f16(plast + "norm.weight", {H});
    // Markov head: support both EXL3 (markov_w1/markov_w2) and official (embed/head) naming
    const std::string w1_name = st_.has(plast + "markov_head.markov_w1.weight")
        ? (plast + "markov_head.markov_w1.weight") : (plast + "markov_head.embed.weight");
    const std::string w2_name = st_.has(plast + "markov_head.markov_w2.weight")
        ? (plast + "markov_head.markov_w2.weight") : (plast + "markov_head.head.weight");
    if (!st_.has(w1_name)) throw std::runtime_error("Fail-closed: missing DSpark markov_w1 tensor " + w1_name);
    const auto& tv_w1 = st_.get(w1_name);
    if ((tv_w1.dtype != "BF16" && tv_w1.dtype != "F16") ||
        tv_w1.shape != std::vector<int64_t>{c.vocab, c.dspark_markov_rank}) {
        throw std::runtime_error("Fail-closed: DSpark markov_w1 must be BF16/F16 [vocab, markov_rank]");
    }
    dspark_.markov_w1_tv = &tv_w1;
    dspark_.markov_w2 = upload_tensor_bf16_or_f16(w2_name, {c.vocab, c.dspark_markov_rank});
    // Confidence head: keep tiny [H + markov_rank] weights on host in FP32
    const std::string conf_name = plast + "confidence_head.proj.weight";
    if (st_.has(conf_name)) {
        const auto& tv_cf = st_.get(conf_name);
        if (tv_cf.shape != std::vector<int64_t>{1, H + c.dspark_markov_rank}) {
            throw std::runtime_error("Fail-closed: DSpark confidence_head.proj.weight bad shape");
        }
        dspark_.conf_w.resize((size_t)(H + c.dspark_markov_rank));
        if (tv_cf.dtype == "F32") {
            std::memcpy(dspark_.conf_w.data(), tv_cf.data, dspark_.conf_w.size() * sizeof(float));
        } else if (tv_cf.dtype == "F16") {
            const auto* src = reinterpret_cast<const uint16_t*>(tv_cf.data);
            for (size_t i = 0; i < dspark_.conf_w.size(); ++i) dspark_.conf_w[i] = exl3_f16_to_f32(src[i]);
        } else if (tv_cf.dtype == "BF16") {
            const auto* src = reinterpret_cast<const uint16_t*>(tv_cf.data);
            for (size_t i = 0; i < dspark_.conf_w.size(); ++i) {
                uint32_t u = (uint32_t)src[i] << 16;
                std::memcpy(&dspark_.conf_w[i], &u, 4);
            }
        } else {
            throw std::runtime_error("Fail-closed: DSpark confidence_head unsupported dtype " + tv_cf.dtype);
        }
    }
    if (!st_.has("embed.weight")) throw std::runtime_error("Fail-closed: missing embed.weight for DSpark");
    const auto& tv_emb = st_.get("embed.weight");
    if ((tv_emb.dtype != "BF16" && tv_emb.dtype != "F16") || tv_emb.shape != std::vector<int64_t>{c.vocab, H}) {
        throw std::runtime_error("Fail-closed: embed.weight bad dtype/shape for DSpark");
    }
    dspark_.embed_tv = &tv_emb;
    // Cache invariant noise_token_id BF16 row once so dspark_propose never re-reads/converts it
    dspark_.noise_row_bf16.resize((size_t)H);
    {
        const uint8_t* src = tv_emb.data + (size_t)c.dspark_noise_token_id * (size_t)H * 2;
        if (tv_emb.dtype == "BF16") {
            std::memcpy(dspark_.noise_row_bf16.data(), src, (size_t)H * 2);
        } else {
            const auto* f16 = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < H; ++i) dspark_.noise_row_bf16[(size_t)i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(f16[i]));
        }
    }
    if (!dry_) {
        dspark_.d_noise_row = dalloc((size_t)H * 2);
        rt_->h2d(dspark_.d_noise_row, dspark_.noise_row_bf16.data(), (size_t)H * 2);
        rt_->sync();
        if (!dspark_.conf_w.empty()) {
            dspark_.d_conf_w = dalloc(dspark_.conf_w.size() * sizeof(float));
            dh2d(dspark_.d_conf_w, dspark_.conf_w.data(), dspark_.conf_w.size() * sizeof(float));
            rt_->sync();
        }
        dspark_.h_stage = static_cast<uint16_t*>(rt_->alloc_host((size_t)(H + c.dspark_markov_rank) * 2, 64));
    }
    dspark_.loaded = true;
}

// Rotary tables, replicating precompute_freqs_cis in fp32 (powf, fp32 angle, cosf / sinf).
void DeepseekV41Model::build_rope_tables() {
    const int rd = cfg_.rope_dim, half = rd / 2, S = opt_.max_seq_len;
    auto build = [&](double base, int orig) {
        std::vector<float> freqs((size_t)half);
        for (int i = 0; i < half; ++i) freqs[(size_t)i] = 1.0f / std::pow((float)base, (float)(2 * i) / (float)rd);
        if (orig > 0) {
            auto corrected = [&](double rot) { return rd * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
            const int low = std::max((int)std::floor(corrected(cfg_.beta_fast)), 0);
            const int high = std::min((int)std::ceil(corrected(cfg_.beta_slow)), rd - 1);
            const float denom = (float)std::max((double)(high - low), 1e-3);
            for (int i = 0; i < half; ++i) {
                float ramp = ((float)i - (float)low) / denom;
                ramp = std::min(1.0f, std::max(0.0f, ramp));
                const float smooth = 1.0f - ramp;
                const float f = freqs[(size_t)i];
                freqs[(size_t)i] = f / (float)cfg_.rope_factor * (1.0f - smooth) + f * smooth;
            }
        }
        std::vector<float> t((size_t)S * half * 2);
        for (int p = 0; p < S; ++p)
            for (int i = 0; i < half; ++i) {
                const float a = (float)p * freqs[(size_t)i];
                // float cosf / sinf, as torch.polar computes them on the CPU (bit-identical to the reference
                // tables on glibc; a correctly rounded double cos differs in ~0.4% of entries by 1 ulp)
                t[((size_t)p * half + i) * 2] = std::cos(a);
                t[((size_t)p * half + i) * 2 + 1] = std::sin(a);
            }
        void* d = dev_alloc(t.size() * 4, 256);
        rt_->h2d(d, t.data(), t.size() * 4);
        rt_->sync();
        return d;
    };
    rope_main_ = build(cfg_.rope_theta, 0);
    rope_cmp_ = build(cfg_.compress_rope_theta, cfg_.orig_seq);
}

// ------------------------------------------------------------------------------------------------------------
// experts: slab layout, residency and tiers
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::setup_experts() {
    const auto& c = cfg_;
    part_off_.clear();
    expert_pools_.clear();
    std::vector<Layer*> stage_layers;
    stage_layers.reserve((size_t)(le_ - lb_) + dspark_.layers.size());
    for (int l = lb_; l < le_; ++l) stage_layers.push_back(&L_[(size_t)l]);
    if (dspark_.loaded) {
        for (auto& ml : dspark_.layers) stage_layers.push_back(&ml);
    }
    // Group stage layers (backbone + DSpark MTP) by (ExpertFmt, aligned max expert size) so mixed bitrates
    // (e.g. 2.0 bpw vs 2.5 bpw) or hybrid EXL3+FP4 checkpoints never waste VRAM/RAM or mix formats.
    std::unordered_map<uint64_t, int> key_to_pool;
    for (Layer* yp : stage_layers) {
        size_t sb = 0;
        std::vector<size_t> po;
        if (yp->expert_fmt == Layer::ExpertFmt::Exl3) {
            size_t lmax = 0;
            for (int e = 0; e < yp->n_experts; ++e)
                if (ep_owns_expert(*yp, e)) lmax = std::max(lmax, yp->exl3_meta[(size_t)e].total_bytes);
            sb = moe_align_up(lmax);
        } else {
            size_t off = 0;
            for (const TensorView* tv : yp->experts[0]) {
                po.push_back(off);
                if (tv) off = (off + tv->nbytes + 255) / 256 * 256;
            }
            sb = moe_align_up(off);
            if (part_off_.empty()) part_off_ = po;
        }
        const bool is_mtp = !dspark_.layers.empty() && yp >= dspark_.layers.data() &&
                            yp < dspark_.layers.data() + dspark_.layers.size();
        const uint64_t pkey = ((uint64_t)static_cast<int>(yp->expert_fmt) << 56) | (uint64_t)sb |
                              // XE_DSPARK_PIN_VRAM=1: the DSpark MTP experts form their own pool, sized fully resident
                              // below when the budget allows (bit 55 is far above any slot size).
                              ((dspark_pin_vram_ && is_mtp) ? (1ull << 55) : 0ull);
        auto it = key_to_pool.find(pkey);
        int pid = -1;
        if (it == key_to_pool.end()) {
            pid = (int)expert_pools_.size();
            key_to_pool[pkey] = pid;
            ExpertPool ep;
            ep.fmt = yp->expert_fmt;
            ep.part_off = std::move(po);
            ep.slot_bytes = sb;
            ep.dspark_pin = dspark_pin_vram_ && is_mtp;
            expert_pools_.push_back(std::move(ep));
        } else {
            pid = it->second;
        }
        yp->pool_id = pid;
        yp->pool_key_base = expert_pools_[(size_t)pid].total_experts;
        expert_pools_[(size_t)pid].total_experts += ep_layer_local_experts(*yp);
    }

    uint64_t total_need_bytes = 0;
    for (const auto& ep : expert_pools_) total_need_bytes += (uint64_t)ep.total_experts * ep.slot_bytes;
    // Elastic reserve: the runtime margin plus the computed scratch headroom for any non-loan call (S <= 16, DSpark
    // draft/propose, verify all_logits). Prefill scratch beyond it borrows tail slots through the loan.
    const auto params = scratch_params(kMaxVerify, true, std::max(opt_.max_seq_len, kMaxVerify), true);
    scratch_headroom_bytes_ = ds_scratch_headroom_bytes(params, kMaxVerify);
    const uint64_t reserve = runtime_margin_bytes() + scratch_headroom_bytes_;
    {
        // Demote staging comes out of the expert budget, before the slots are sized (EXL3 offload + BCS only).
        size_t sb_max = 0;
        for (const auto& ep : expert_pools_)
            if (ep.fmt == Layer::ExpertFmt::Exl3) sb_max = std::max(sb_max, (size_t)ep.slot_bytes);
        const uint64_t budget = rt_->total_vram_bytes_ > rt_->alloc_device_bytes_ + reserve
            ? rt_->total_vram_bytes_ - rt_->alloc_device_bytes_ - reserve : 0;
        // Keep at least one slot per pool even on tightly capped devices.
        const uint64_t stage_bytes = kDemoteStageSlots * sb_max;
        uint64_t minimum = 0;
        for (const auto& ep : expert_pools_) minimum += ep.slot_bytes;
        const bool fits = budget >= stage_bytes && budget - stage_bytes >= minimum;
        if (use_bcs_ && fits && sb_max > 0 && total_need_bytes > budget && opt_.expert_vram_slots < 0 &&
            !opt_.host_tier_disabled && opt_.expert_host_slots != 0) {
            demote_stage_slot_bytes_ = sb_max;
            d_demote_stage_ = dev_alloc((size_t)kDemoteStageSlots * sb_max, 4096);
        }
    }
    const uint64_t used = rt_->alloc_device_bytes_;
    const uint64_t cap = rt_->total_vram_bytes_ > used + reserve ? rt_->total_vram_bytes_ - used - reserve : 0;

    bool any_offload = false;
    std::vector<int> packed_slots(expert_pools_.size(), 0);
    uint64_t forced_left = 0;   // forced slot counts: budget left for the decode probation slots
    if (opt_.expert_vram_slots >= 0) {
        uint64_t left = cap;
        for (size_t pi = 0; pi < expert_pools_.size(); ++pi) {
            packed_slots[pi] = std::min(expert_pools_[pi].total_experts, opt_.expert_vram_slots);
            const uint64_t bytes = (uint64_t)packed_slots[pi] * expert_pools_[pi].slot_bytes;
            if (bytes > left) throw std::runtime_error("deepseek_v41: forced expert slots exceed VRAM after scratch reserve");
            left -= bytes;
        }
        forced_left = left;
    } else {
        std::vector<DsPoolDemand> demand;
        demand.reserve(expert_pools_.size());
        std::vector<bool> pinned;
        for (const auto& ep : expert_pools_) {
            demand.push_back({ep.slot_bytes, ep.total_experts});
            pinned.push_back(ep.dspark_pin);
        }
        bool pin_fit = false;
        packed_slots = ds_pack_expert_slots_pinned(demand, pinned, cap,
            [](const std::vector<DsPoolDemand>& d, uint64_t b) { return ds_pack_expert_slots(d, b); }, &pin_fit);
        dspark_pinned_ = pin_fit;
        if (dspark_pin_vram_ && !pin_fit && dspark_.loaded)
            std::fprintf(stderr, "[dsv41] XE_DSPARK_PIN_VRAM=1: the DSpark experts do not fit resident; packed proportionally\n");
    }
    // Host-tier slots of an offloading pool that keeps `vram_slots` persistent slots. The budget is split by the
    // missing expert bytes of each pool; a strict exclusive EXL3 pool never gets more host slots than missing experts.
    auto host_slots_for = [&](const ExpertPool& ep, int vram_slots, uint64_t missing_sum) {
        const bool exl3 = ep.fmt == Layer::ExpertFmt::Exl3;
        const int max_useful = exl3 ? std::max(0, ep.total_experts - vram_slots) : ep.total_experts;
        const int dense_min = std::min(vram_slots, std::min(ep.total_experts, std::max(c.top_k, 16)));
        int hs = opt_.expert_host_slots;
        if (opt_.host_tier_disabled && hs < 0) {
            hs = exl3 ? 0 : dense_min;
        } else if (hs < 0 && opt_.expert_host_bytes > 0) {
            const uint64_t pm = (uint64_t)(ep.total_experts - vram_slots) * ep.slot_bytes;
            const uint64_t hb = (uint64_t)((double)opt_.expert_host_bytes * ((double)pm / (double)std::max<uint64_t>(1, missing_sum)));
            hs = (int)std::min<uint64_t>((uint64_t)max_useful, hb / ep.slot_bytes);
        } else if (hs < 0) {
            hs = std::min(max_useful, std::max(2 * vram_slots, 64));
        }
        if (!exl3) hs = std::max(hs, dense_min);
        return std::min(std::max(0, hs), max_useful);
    };
    uint64_t missing_packed = 0;
    for (size_t pi = 0; pi < expert_pools_.size(); ++pi) {
        const auto& ep = expert_pools_[pi];
        if (packed_slots[pi] < ep.total_experts)
            missing_packed += (uint64_t)(ep.total_experts - packed_slots[pi]) * ep.slot_bytes;
    }
    for (size_t pi = 0; pi < expert_pools_.size(); ++pi) {
        auto& ep = expert_pools_[pi];
        int slots = packed_slots[pi];
        if (slots < 1) throw std::runtime_error("deepseek_v41: no VRAM left for routed experts");
        // Decode probation slots (src/dsv41_decode_residency.hpp): an offloading EXL3 pool with a host tier streams
        // RAM-tier hits and checkpoint misses into them. A pool sized from free VRAM gives up persistent slots for
        // them, so the slab keeps its size; a forced slot count keeps its persistent slots and adds them while the
        // budget lasts.
        int n_prob = 0;
        if (ep.fmt == Layer::ExpertFmt::Exl3 && slots < ep.total_experts && host_slots_for(ep, slots, missing_packed) > 0) {
            const bool carve = opt_.expert_vram_slots < 0;
            n_prob = dsv41_probation_slots(slots, carve, dec_promote_, dec_cold_promote_);
            if (carve) slots -= n_prob;
            else if ((uint64_t)n_prob * ep.slot_bytes > forced_left) n_prob = 0;
            else forced_left -= (uint64_t)n_prob * ep.slot_bytes;
        }
        ep.vram_slots = slots;
        ep.prob_slots = n_prob;
        ep.slab = dev_alloc((size_t)(slots + n_prob) * ep.slot_bytes, 4096);
        if (slots < ep.total_experts) any_offload = true;
    }

    // Upload any all-resident pools directly to VRAM
    for (size_t pi = 0; pi < expert_pools_.size(); ++pi) {
        auto& ep = expert_pools_[pi];
        if (ep.vram_slots != ep.total_experts) continue;
        std::vector<uint32_t> pack_tmp;
        for (Layer* yp : stage_layers) {
            if (yp->pool_id != (int)pi) continue;
            for (int e = 0; e < yp->n_experts; ++e) {
                if (!ep_owns_expert(*yp, e)) continue;
                uint8_t* base = (uint8_t*)ep.slab + (size_t)ep_layer_key(*yp, e) * ep.slot_bytes;
                const auto& parts = yp->experts[(size_t)e];
                if (ep.fmt == Layer::ExpertFmt::Exl3) {
                    const auto& em = yp->exl3_meta[(size_t)e];
                    for (int pj = 0; pj < 3; ++pj) {
                        const int N = pj == 2 ? c.H : c.inter, Kd = pj == 2 ? c.inter : c.H;
                        exl3_pack_supertile(reinterpret_cast<const uint16_t*>(parts[(size_t)(pj * 3)]->data),
                                            Kd, N, em.bits2[(size_t)pj], pack_tmp, 1);
                        rt_->h2d(base + em.off[(size_t)(pj * 3)], pack_tmp.data(), pack_tmp.size() * sizeof(uint32_t));
                        rt_->h2d(base + em.off[(size_t)(pj * 3 + 1)], parts[(size_t)(pj * 3 + 1)]->data, parts[(size_t)(pj * 3 + 1)]->nbytes);
                        rt_->h2d(base + em.off[(size_t)(pj * 3 + 2)], parts[(size_t)(pj * 3 + 2)]->data, parts[(size_t)(pj * 3 + 2)]->nbytes);
                        rt_->sync();
                    }
                } else {
                    for (size_t i = 0; i < parts.size(); ++i)
                        if (parts[i]) rt_->h2d(base + ep.part_off[i], parts[i]->data, parts[i]->nbytes);
                }
            }
            rt_->sync();
        }
    }
    if (!any_offload) return;

    uint64_t missing_sum = 0;
    for (const auto& ep : expert_pools_) {
        if (ep.vram_slots < ep.total_experts)
            missing_sum += (uint64_t)(ep.total_experts - ep.vram_slots) * ep.slot_bytes;
    }
    for (auto& ep : expert_pools_) {
        if (ep.vram_slots >= ep.total_experts) continue;
        ep.vram_idx = std::make_unique<MoeHostTier>(ep.total_experts, ep.vram_slots);
        ep.host_slots = host_slots_for(ep, ep.vram_slots, missing_sum);
        if (ep.host_slots > 0) {
            ep.host_idx = std::make_unique<MoeHostTier>(ep.total_experts, ep.host_slots);
            for (int done = 0; done < ep.host_slots; done += 256) {
                const int n = std::min(256, ep.host_slots - done);
                ep.host_chunks.push_back((uint8_t*)rt_->alloc_host((size_t)n * ep.slot_bytes, 4096));
            }
        }
        Dsv41DecodePolicy pol;
        pol.promote_min = dec_promote_;
        pol.cold_promote_min = dec_cold_promote_;
        pol.host_tie = dec_host_tie_;
        ep.dec.configure(ep.total_experts, ep.vram_slots, ep.host_idx ? ep.prob_slots : 0, pol);
    }
    for (size_t i = 0; i < st_.num_files(); ++i) {
        const int fb = ::open(st_.file_path((uint32_t)i).c_str(), O_RDONLY);
        if (fb < 0) throw std::runtime_error("deepseek_v41: cannot open shard " + st_.file_path((uint32_t)i));
        shard_fd_buf_.push_back(fb);
        shard_fd_dir_.push_back(::open(st_.file_path((uint32_t)i).c_str(), O_RDONLY | O_DIRECT));
    }
    pool_ = std::make_unique<MoePreadPool>(std::max(1, opt_.io_threads));
    if (!opt_.moe_hot_profile.empty() && le_ > lb_) {
        hot_backbone_layers_ = le_ - lb_;
        const int mtp_layers = dspark_.loaded ? (int)dspark_.layers.size() : 0;
        hot_layers_ = hot_backbone_layers_ + mtp_layers;
        hot_experts_ = std::max(c.E, dspark_.loaded ? c.dspark_E : 0);
        std::vector<std::string> sigs;
        sigs.reserve((size_t)hot_layers_);
        for (int l = lb_; l < le_; ++l) {
            const auto& y = L_[(size_t)l];
            const size_t sb = y.pool_id >= 0 ? expert_pools_[(size_t)y.pool_id].slot_bytes : 0;
            sigs.push_back("L" + std::to_string(l) + ":" + std::to_string((int)y.expert_fmt) + ":" + std::to_string(sb));
        }
        for (int m = 0; m < mtp_layers; ++m) {
            const Layer& y = dspark_.layers[(size_t)m];
            const size_t sb = y.pool_id >= 0 ? expert_pools_[(size_t)y.pool_id].slot_bytes : 0;
            sigs.push_back("M" + std::to_string(m) + ":" + std::to_string((int)y.expert_fmt) + ":" + std::to_string(sb));
        }
        const uint64_t mh = moe_hot_profile_identity(model_dir_, lb_, le_, hot_experts_, c.top_k, sigs);
        hot_profile_path_ = opt_.moe_hot_profile;
        auto loaded = MoeHotProfile::load(hot_profile_path_, mh, hot_layers_, hot_experts_);
        hot_profile_ = std::make_unique<MoeHotProfile>(loaded ? std::move(*loaded) : MoeHotProfile(mh, hot_layers_, hot_experts_));
        if (hot_profile_->pairs() > 0) warm_start_hot_profile();
    }
}

void DeepseekV41Model::save_hot_profile() {
    if (!hot_profile_ || hot_profile_path_.empty() || !hot_profile_dirty_) return;
    hot_profile_->save_atomic(hot_profile_path_);
    hot_profile_dirty_ = false;
}

void DeepseekV41Model::warm_start_hot_profile() {
    if (!hot_profile_ || !pool_) return;
    const auto& c = cfg_;
    const std::vector<int32_t> ranked = hot_profile_->ranked_keys();
    if (ranked.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();

    const int hot_E = hot_experts_ > 0 ? hot_experts_ : c.E;
    const uint32_t max_cnt = std::max<uint32_t>(1u, hot_profile_->count(ranked.front() / hot_E, ranked.front() % hot_E));
    struct WarmItem { const Layer* y; int expert; int pool_key; };
    std::vector<std::vector<WarmItem>> per_pool(expert_pools_.size());
    size_t seeded = 0;
    for (int32_t rk : ranked) {
        const int loc_l = rk / hot_E;
        const int e = rk % hot_E;
        const Layer* y = nullptr;
        if (loc_l < hot_backbone_layers_) {
            const int l = lb_ + loc_l;
            if (l < lb_ || l >= le_) continue;
            y = &L_[(size_t)l];
        } else {
            const int m = loc_l - hot_backbone_layers_;
            if (m < 0 || m >= (int)dspark_.layers.size()) continue;
            y = &dspark_.layers[(size_t)m];
        }
        if (e >= y->n_experts || y->pool_id < 0 || !ep_owns_expert(*y, e)) continue;
        ExpertPool& ep = expert_pools_[(size_t)y->pool_id];
        if (!ep.vram_idx) continue;
        const int pkey = ep_layer_key(*y, e);
        const uint32_t cnt = hot_profile_->count(loc_l, e);
        const uint16_t sf = std::max<uint16_t>(1u, (uint16_t)std::min<uint64_t>(64u, ((uint64_t)cnt * 64u + max_cnt - 1u) / max_cnt));
        ep.vram_idx->seed_freq(pkey, sf);
        ++seeded;
        if (ep.fmt == Layer::ExpertFmt::Exl3) per_pool[(size_t)y->pool_id].push_back({y, e, pkey});
    }

    size_t n_vram_loaded = 0, n_host_loaded = 0;
    ze_kernel_handle_t k_repack = exl3_ ? K("dsv41_exl3_repack_expert") : nullptr;
    for (size_t pi = 0; pi < expert_pools_.size(); ++pi) {
        ExpertPool& ep = expert_pools_[pi];
        if (!ep.vram_idx || ep.fmt != Layer::ExpertFmt::Exl3 || !k_repack) continue;
        const auto& items = per_pool[pi];
        if (items.empty()) continue;
        const size_t n_vram = std::min(items.size(), (size_t)ep.vram_slots);
        const size_t n_host = ep.host_idx ? std::min(items.size() - n_vram, (size_t)ep.host_slots) : 0;

        auto load_exl3_range = [&](size_t begin_idx, size_t count, bool to_host) {
            if (count == 0) return;
            const size_t batch_cap = std::min<size_t>((size_t)ep.vram_slots, 16u);
            for (size_t off = 0; off < count; off += batch_cap) {
                const size_t nb = std::min(batch_cap, count - off);
                struct Entry {
                    const Layer* y; int expert; int pkey; int vs; int hs;
                    size_t host_off; size_t dev_off; size_t raw_bytes;
                    std::array<size_t, 9> part_off;
                };
                std::vector<Entry> ents;
                ents.reserve(nb);
                size_t h_cur = 0, d_cur = 0;
                for (size_t bi = 0; bi < nb; ++bi) {
                    const WarmItem& wi = items[begin_idx + off + bi];
                    const Layer& y = *wi.y;
                    const auto& parts = y.experts[(size_t)wi.expert];
                    Entry en{};
                    en.y = &y; en.expert = wi.expert; en.pkey = wi.pool_key;
                    en.vs = to_host ? (int)bi : (int)(off + bi);
                    en.hs = to_host ? (int)(off + bi) : -1;
                    size_t pcur = 0;
                    for (int q = 0; q < 9; ++q) {
                        en.part_off[(size_t)q] = pcur;
                        pcur = moe_align_up(pcur + parts[(size_t)q]->nbytes, 256);
                    }
                    en.raw_bytes = moe_align_up(pcur, kMoeIoAlign);
                    h_cur = moe_align_up(h_cur, kMoeIoAlign);
                    en.host_off = h_cur + kMoeIoAlign;   // leading page for O_DIRECT skew
                    h_cur = moe_align_up(en.host_off + en.raw_bytes + kMoeIoAlign, kMoeIoAlign);
                    en.dev_off = d_cur;
                    d_cur = moe_align_up(d_cur + en.raw_bytes, 4096);
                    ents.push_back(en);
                }
                ensure_exl3_host_stage(0, h_cur);
                void* d_stage = buf("exl3_raw_0", d_cur);
                std::vector<MoePreadPool::Job> jobs;
                jobs.reserve(nb * 9);
                for (const auto& en : ents) {
                    const auto& parts = en.y->experts[(size_t)en.expert];
                    for (int q = 0; q < 9; ++q) {
                        const TensorView* tv = parts[(size_t)q];
                        const int fdd = shard_fd_dir_[tv->file_idx];
                        const uint64_t a = tv->file_off & ~(uint64_t)(kMoeIoAlign - 1);
                        const size_t skew = (fdd >= 0) ? (size_t)(tv->file_off - a) : 0;
                        uint8_t* dst = h_exl3_stage_[0] + en.host_off + en.part_off[(size_t)q];
                        MoePreadPool::Job j;
                        if (fdd >= 0) {
                            j.fd = fdd; j.fd_buf = shard_fd_buf_[tv->file_idx]; j.direct = true;
                            j.off = a; j.skew = skew; j.len = moe_align_up(skew + tv->nbytes);
                            j.dst = nullptr; j.copy_to = dst - skew; j.need = tv->nbytes;
                        } else {
                            j.fd = shard_fd_buf_[tv->file_idx]; j.off = tv->file_off;
                            j.len = tv->nbytes; j.dst = dst; j.need = tv->nbytes;
                        }
                        jobs.push_back(j);
                    }
                }
                pool_->start(jobs.data(), jobs.size());
                pool_->wait();
                for (const auto& en : ents) {
                    rt_->h2d((uint8_t*)d_stage + en.dev_off, h_exl3_stage_[0] + en.host_off, en.raw_bytes);
                }
                for (const auto& en : ents) {
                    const auto& em = en.y->exl3_meta[(size_t)en.expert];
                    const auto& parts = en.y->experts[(size_t)en.expert];
                    uint8_t* slab_dst = (uint8_t*)ep.slab + (size_t)en.vs * ep.slot_bytes;
                    const uint8_t* raw_dev = (const uint8_t*)d_stage + en.dev_off;
                    const Dsv41Repack3 rp = make_repack3(en.part_off, em.off, em.bits2, parts, c.H, c.inter);
                    rt_->launch(k_repack, dsv41_repack_groups(rp), 1u, 1u, 256u, 1u, 1u, raw_dev, slab_dst, rp);
                }
                if (to_host) {
                    for (const auto& en : ents) {
                        uint8_t* hdst = ep.host_chunks[(size_t)en.hs / 256] + (size_t)(en.hs % 256) * ep.slot_bytes;
                        rt_->d2h(hdst, (const uint8_t*)ep.slab + (size_t)en.vs * ep.slot_bytes, ep.slot_bytes);
                        ep.host_idx->assign(en.hs, en.pkey);
                    }
                } else {
                    for (const auto& en : ents) ep.vram_idx->assign(en.vs, en.pkey);
                }
                rt_->sync();
            }
        };

        // Load host-tier experts first (reusing the empty VRAM slab as repack scratch), then load VRAM residents.
        load_exl3_range(n_vram, n_host, /*to_host=*/true);
        load_exl3_range(0, n_vram, /*to_host=*/false);
        n_vram_loaded += n_vram;
        n_host_loaded += n_host;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[deepseek_v41] hot-profile warm-start [%d,%d): VRAM=%zu RAM=%zu freq_seeded=%zu (%.1fs)\n",
                 lb_, le_, n_vram_loaded, n_host_loaded, seeded, secs);
}

void DeepseekV41Model::ensure_prefetcher() {
    if (prefetcher_ || !prefetch_wanted() || dry_ || !exl3_ || shard_fd_buf_.empty()) return;
    bool any_offload = false;
    for (const auto& ep : expert_pools_) if (ep.vram_idx) { any_offload = true; break; }
    if (!any_offload) return;
    pf_cfg_ = Dsv41PrefetchConfig{};
    pf_cfg_.io_threads = std::max(1, opt_.io_threads);
    // Prefill needs room for a whole layer of sequential runs; a lookahead-only prefetcher keeps the same arena seam
    // with a small bounded slice (the lookahead layer never reserves VRAM or host RAM slots).
    pf_cfg_.max_staging_bytes = async_prefetch_ ? (1536ull << 20) : (256ull << 20);
    // Bounded tiny slice: enough for two consecutive lookahead layers at max=8 (~178 MiB), never all of staging.
    pf_cfg_.lookahead_staging_bytes = std::min<size_t>(192ull << 20, pf_cfg_.max_staging_bytes);
    pf_cfg_.use_io_uring = cold_uring_;
    // Gen4 high-QD stripes: 1 MiB tasks fill a 64-entry io_uring queue with far fewer syscalls than 4 MiB runs.
    if (cold_uring_) pf_cfg_.max_single_read_bytes = 1ull << 20;
    pf_cfg_.wave_experts = 2 * kChunkExperts;   // the cold path claims experts two upload chunks ahead
    if (!pf_arena_) {
        // The cold path uploads straight from this arena, and the workers read into it with O_DIRECT: both need
        // ordinary host memory the driver has imported. Without the import extension the cold path keeps its own reads.
        pf_arena_ = static_cast<uint8_t*>(rt_->alloc_imported_host(pf_cfg_.max_staging_bytes));
        if (!pf_arena_) {
            async_prefetch_ = false;
            dec_lookahead_ = false;
            std::fprintf(stderr, "[deepseek_v41] async expert prefetch off: the driver cannot import host memory\n");
            return;
        }
    } else {
        // A prefetcher was aborted over this arena: let any upload that still reads it finish before new reads land.
        if (use_bcs_) rt_->sync_bcs();
        rt_->sync();
    }
    pf_cfg_.arena = pf_arena_;
    prefetcher_ = std::make_unique<Dsv41AsyncExpertPrefetcher>(shard_fd_dir_, shard_fd_buf_, pf_cfg_);
}

// Queues every expert of `layer` that is in neither tier, in ascending expert order (the order its waves load them).
// The prefetcher reads as staging credits allow; the cold path claims what has been admitted chunk by chunk.
void DeepseekV41Model::prefetch_layer_for_prefill(int layer) {
    if (!prefetcher_ || layer < lb_ || layer >= le_) return;
    Layer& y = L_[(size_t)layer];
    if (y.pool_id < 0 || y.expert_fmt != Layer::ExpertFmt::Exl3 || y.n_experts <= 0) return;
    ExpertPool& ep = expert_pools_[(size_t)y.pool_id];
    if (!ep.vram_idx || prefetcher_->has_layer(layer)) return;
    std::vector<Dsv41ColdExpert> cold;
    cold.reserve((size_t)ep_layer_local_experts(y));
    for (int e = 0; e < y.n_experts; ++e) {
        if (!ep_owns_expert(y, e)) continue;
        const int key = ep_layer_key(y, e);
        if (ep.vram_idx->lookup(key) >= 0) continue;
        if (ep.host_idx && ep.host_idx->lookup(key) >= 0) continue;
        const auto& em = y.exl3_meta[(size_t)e];
        const auto& parts = y.experts[(size_t)e];
        Dsv41ColdExpert ce;
        ce.expert_id = e;
        if (em.contiguous) {
            ce.raw_bytes = em.ext_bytes;
            ce.extents.push_back({em.ext_file_idx, em.ext_file_off, em.ext_bytes, 0});
        } else {
            size_t cur = 0;
            for (int q = 0; q < 9; ++q) {
                const TensorView* tv = parts[(size_t)q];
                if (!tv) continue;
                ce.extents.push_back({tv->file_idx, tv->file_off, tv->nbytes, cur});
                cur = (cur + tv->nbytes + 255) / 256 * 256;
            }
            ce.raw_bytes = cur;
        }
        if (ce.raw_bytes == 0 || ce.extents.empty()) continue;
        cold.push_back(std::move(ce));
    }
    if (cold.empty()) return;
    prefetcher_->prefetch_layer(layer, cold);
    ++tc_.prefetch_layers;
    tc_.prefetch_experts += cold.size();
}

// Gives back every prefetch lease whose upload is known to be complete. A lane that still holds leases has its
// upload event queued; the wait returns at once unless that upload is what the copy engine is running now.
void DeepseekV41Model::retire_prefetch_leases() {
    for (int lane = 0; lane < Dsv41PrefillLeases::kLanes; ++lane) {
        if (!pf_leases_.pending(lane)) continue;
        if (use_bcs_) rt_->event_host_sync(rt_->copy_event((size_t)(1 + lane)));
        else rt_->sync();
        pf_leases_.retire(prefetcher_.get(), lane);
    }
}

void DeepseekV41Model::release_prefetch_layer(int layer) {
    if (!prefetcher_ || !prefetcher_->has_layer(layer)) return;
    retire_prefetch_leases();   // release_layer frees the layer's blocks: no upload may still read them
    prefetcher_->release_layer(layer);
}

void DeepseekV41Model::release_all_prefetches() {
    if (!prefetcher_) return;
    retire_prefetch_leases();
    for (int l = lb_; l < le_; ++l) prefetcher_->release_layer(l);
    for (int l = 0; l < (int)look_pred_.size(); ++l) {
        look_pred_[(size_t)l].prefetched = false;
        look_pred_[(size_t)l].outcome_recorded = false;
        look_pred_[(size_t)l].cold.clear();
    }
    prefetcher_->drain();
}

// Error path. The arena outlives the prefetcher, so an upload still in flight keeps reading valid memory; the next
// ensure_prefetcher() drains both engines before it reuses the arena.
void DeepseekV41Model::abort_prefetches() {
    if (!prefetcher_) return;
    prefetcher_->cancel();
    prefetcher_.reset();
    pf_leases_.forget();
    for (auto& lp : look_pred_) {
        lp.prefetched = false;
        lp.outcome_recorded = false;
        lp.cold.clear();
    }
}

void DeepseekV41Model::free_prefetch_arena() {
    if (!pf_arena_) return;
    rt_->free_imported_host(pf_arena_, pf_cfg_.max_staging_bytes);   // syncs both engines first
    pf_arena_ = nullptr;
}

void DeepseekV41Model::ensure_cold_ring() {
#ifdef DSV41_HAVE_LINUX_IO_URING
    if (!cold_uring_ || cold_uring_failed_ || cold_ring_) return;
    auto ring = std::make_unique<Dsv41IoUring>(64);
    if (ring->valid()) cold_ring_ = std::move(ring);
    else cold_uring_failed_ = true;   // ENOSYS/EPERM/unsupported: clean pread fallback
#endif
}

bool DeepseekV41Model::cold_uring_active() const {
#ifdef DSV41_HAVE_LINUX_IO_URING
    return cold_uring_ && !cold_uring_failed_ && cold_ring_ && cold_ring_->valid();
#else
    return false;
#endif
}

bool DeepseekV41Model::lookahead_layer_active(int layer) const {
    return layer >= 0 && layer < (int)look_pred_.size() && look_pred_[(size_t)layer].prefetched;
}

// Selective decode / verify lookahead: layer l+1's previously accepted routed experts, filtered strictly to experts
// cold in both tiers and capped at XE_DSV41_DEC_LOOKAHEAD_MAX (default 4, max 8). No GPU sync, no extra matmul.
void DeepseekV41Model::issue_decode_lookahead(int target_layer) {
    if (!dec_lookahead_ || dry_ || !exl3_ || target_layer < lb_ || target_layer >= le_ || target_layer < 0 ||
        target_layer >= cfg_.n_layers || target_layer >= (int)prev_routed_.size() ||
        target_layer >= (int)look_pred_.size())
        return;
    if (look_pred_[(size_t)target_layer].prefetched) return;
    if (!dec_look_.begin_layer()) {
        ++dec_.look_paused;
        return;
    }
    if (!prefetcher_) {
        ensure_prefetcher();
        if (!prefetcher_) return;
    }
    Layer& y = L_[(size_t)target_layer];
    if (y.pool_id < 0 || y.expert_fmt != Layer::ExpertFmt::Exl3 || y.n_experts <= 0) return;
    ExpertPool& ep = expert_pools_[(size_t)y.pool_id];
    if (!ep.vram_idx) return;
    const std::vector<int>& prev = prev_routed_[(size_t)target_layer];
    if (prev.empty()) return;
    auto is_cold = [&](int e) -> bool {
        if (e < 0 || e >= y.n_experts || !ep_owns_expert(y, e)) return false;
        const int key = ep_layer_key(y, e);
        if (ep.vram_idx->lookup(key) >= 0) return false;
        if (ep.host_idx && ep.host_idx->lookup(key) >= 0) return false;
        return true;
    };
    const std::vector<int> cand =
        dsv41_filter_decode_lookahead(prev, (size_t)dec_look_.max_experts(), is_cold);
    if (cand.empty()) return;
    std::vector<Dsv41ColdExpert> cold;
    cold.reserve(cand.size());
    for (int e : cand) {
        const auto& em = y.exl3_meta[(size_t)e];
        const auto& parts = y.experts[(size_t)e];
        Dsv41ColdExpert ce;
        ce.expert_id = e;
        if (em.contiguous) {
            ce.raw_bytes = em.ext_bytes;
            ce.extents.push_back({em.ext_file_idx, em.ext_file_off, em.ext_bytes, 0});
        } else {
            size_t cur = 0;
            for (int q = 0; q < 9; ++q) {
                const TensorView* tv = parts[(size_t)q];
                if (!tv) continue;
                ce.extents.push_back({tv->file_idx, tv->file_off, tv->nbytes, cur});
                cur = (cur + tv->nbytes + 255) / 256 * 256;
            }
            ce.raw_bytes = cur;
        }
        if (ce.raw_bytes == 0 || ce.extents.empty()) continue;
        cold.push_back(std::move(ce));
    }
    if (cold.empty()) return;
    if (prefetcher_->has_layer(target_layer)) return;
    prefetcher_->prefetch_layer(target_layer, cold, /*lookahead=*/true);
    LookaheadPrediction& lp = look_pred_[(size_t)target_layer];
    lp.cold = std::move(cold);
    lp.prefetched = true;
    lp.outcome_recorded = false;
    ++tc_.prefetch_layers;
    tc_.prefetch_experts += lp.cold.size();
}

void DeepseekV41Model::handle_decode_lookahead_outcome(const Layer& y, const std::vector<int>& experts) {
    const int layer = y.layer_id;
    if (layer < 0 || layer >= (int)look_pred_.size()) return;
    LookaheadPrediction& lp = look_pred_[(size_t)layer];
    if (!lp.prefetched || lp.outcome_recorded) return;
    size_t hits = 0;
    uint64_t wasted = 0;
    const size_t issued = lp.cold.size();
    for (const auto& ce : lp.cold) {
        const bool needed = std::binary_search(experts.begin(), experts.end(), ce.expert_id);
        if (needed) {
            ++hits;
        } else {
            wasted += ce.raw_bytes;
            if (prefetcher_) prefetcher_->discard(layer, ce.expert_id);
        }
    }
    dec_look_.record(issued, hits, wasted);
    dec_.look_issued += issued;
    dec_.look_hits += hits;
    dec_.look_wasted_bytes += wasted;
    lp.outcome_recorded = true;
}

void DeepseekV41Model::release_decode_lookahead(int layer) {
    if (layer < 0 || layer >= (int)look_pred_.size()) return;
    LookaheadPrediction& lp = look_pred_[(size_t)layer];
    if (!lp.prefetched) return;
    if (!lp.outcome_recorded) {
        uint64_t wasted = 0;
        for (const auto& ce : lp.cold) {
            wasted += ce.raw_bytes;
            if (prefetcher_) prefetcher_->discard(layer, ce.expert_id);
        }
        dec_look_.record(lp.cold.size(), 0, wasted);
        dec_.look_issued += lp.cold.size();
        dec_.look_wasted_bytes += wasted;
        lp.outcome_recorded = true;
    }
    if (prefetcher_) {
        retire_prefetch_leases();
        prefetcher_->release_layer(layer);
    }
    lp.prefetched = false;
    lp.outcome_recorded = false;
    lp.cold.clear();
}

void DeepseekV41Model::clear_decode_lookahead_state() {
    for (int l = 0; l < (int)look_pred_.size(); ++l)
        if (look_pred_[(size_t)l].prefetched) release_decode_lookahead(l);
    for (auto& v : prev_routed_) v.clear();
    dec_look_.clear_adaptive();
}

void DeepseekV41Model::drain_prob_banks() {
    for (int b = 0; b < 2; ++b) {
        if (!prob_bank_live_[b]) continue;
        if (use_bcs_) {
            ze_event_handle_t ev = rt_->copy_event((size_t)(kEvProbBank0 + b));
            rt_->event_host_sync(ev);
            rt_->event_host_reset(ev);
        }
        pf_leases_.retire(prefetcher_.get(), b);
        prob_bank_live_[b] = false;
    }
}

void DeepseekV41Model::ensure_resident(Layer& y, const std::vector<int>& experts, std::vector<int>& slots,
                                       DsExecPhase phase, bool sync_wave, const std::function<void(size_t)>& ready_prefix,
                                       bool new_epoch, int prob_bank, PreColdState* pre_cold) {
    const auto& c = cfg_;
    ExpertPool& ep = expert_pools_[(size_t)y.pool_id];
    const bool is_prefill = (phase == DsExecPhase::Prefill);
    // Decode, verify and draft calls feed DsDecodeStageStats from the tier counters: host arithmetic, no device sync.
    struct DecodeTally {
        DeepseekV41Model* m;
        TierCounters t0;
        std::chrono::steady_clock::time_point c0;
        ~DecodeTally() {
            if (!m) return;
            const TierCounters& t = m->tc_;
            DsDecodeStageStats& d = m->dec_;
            d.l1_hits += t.vram_hit - t0.vram_hit;
            d.l2_stream += t.host_stream - t0.host_stream;
            d.l2_prom += (t.host_hit - t0.host_hit) - (t.host_stream - t0.host_stream);
            d.nvme_cold += t.ckpt_read - t0.ckpt_read;
            d.nvme_stream += t.cold_stream - t0.cold_stream;
            d.nvme_to_ram += t.cold_saved - t0.cold_saved;
            d.demotes += t.host_demotes - t0.host_demotes;
            d.demote_d2h_count += t.host_demotes - t0.host_demotes;
            d.demote_skips += t.demote_skip - t0.demote_skip;
            d.prob_full += t.prob_full - t0.prob_full;
            d.cold_io_ms += t.nvme_ms - t0.nvme_ms;
            d.resid_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        }
    } tally{is_prefill ? nullptr : this, tc_, std::chrono::steady_clock::now()};
    slots.assign(experts.size(), -1);
    if (!ep.vram_idx) {
        for (size_t i = 0; i < experts.size(); ++i) slots[i] = ep_layer_key(y, experts[i]);
        tc_.vram_hit += experts.size();
        return;
    }
    const bool pf_prefill = is_prefill && prefetcher_ && y.layer_id >= 0 && y.layer_id < cfg_.n_layers &&
                            prefetcher_->has_layer(y.layer_id);
    const bool pf_lookahead = !is_prefill && dec_lookahead_ && prefetcher_ && lookahead_layer_active(y.layer_id) &&
                              prefetcher_->has_layer(y.layer_id);
    const int pf_layer = (pf_prefill || pf_lookahead) ? y.layer_id : -1;
    // Decode revisits a small working set across many layers. Keep that history through several sweeps
    // and sample more candidates on misses (Dsv41DecodePolicy). Prefill never ages that history.
    const uint64_t decode_decay = ep.dec.pol.decay;
    if (new_epoch) ++epoch_;
    std::vector<size_t> miss;
    for (size_t i = 0; i < experts.size(); ++i) {
        const int key = ep_layer_key(y, experts[i]);
        const int s = ep.vram_idx->lookup(key);
        if (s >= 0) {
            ep.vram_idx->touch(s);
            ep.vram_idx->pin(s, epoch_);
            // Only decode counts durable hits immediately; verify / draft hits are committed for accepted rows on
            // rollback through the route journal (Dsv41RouteJournal).
            if (phase == DsExecPhase::Decode) ep.vram_idx->note_hit(key, decode_decay);
            slots[i] = s;
            ++tc_.vram_hit;
        } else {
            miss.push_back(i);
        }
    }
    if (miss.empty()) return;

    auto rollback_on_error = [&]() {
        try {
            if (use_bcs_) rt_->sync_bcs();
            rt_->sync();
        } catch (...) {}
        if (ep.vram_idx) ep.vram_idx->reset();
        if (ep.host_idx) ep.host_idx->reset();
        ep.dec.prob.reset();
        cold_save_live_ = false;   // both lists are drained: the events may be reset
        for (int b = 0; b < 2; ++b) {
            if (prob_bank_live_[b] && use_bcs_) {
                try { rt_->event_host_reset(rt_->copy_event((size_t)(kEvProbBank0 + b))); } catch (...) {}
            }
            prob_bank_live_[b] = false;
        }
    };

    if (ep.fmt == Layer::ExpertFmt::Exl3) {
        if (prob_bank < 0 && (prob_bank_live_[0] || prob_bank_live_[1])) drain_prob_banks();
        // 3-way overlapped miss path:
        //  1) Two-pass strict exclusive L1 (VRAM) <-> L2 (pinned RAM) victim cache with shared LFU + pending-hit protection
        //     + O(1) free-hole reuse + scan-resistant prefill admission.
        //  2) BCS copy engine demotes evicted VRAM victims to RAM & promotes RAM hits while CCS runs shared_expert.
        //  3) Double-buffered 2-lane NVMe O_DIRECT -> BCS H2D -> fused GPU dsv41_exl3_repack_expert (overlaps chunk k+1 read with chunk k H2D+repack!).
        // The read batch must outlive the catch handler's drain, including on a failed kernel submission.
        std::vector<MoePreadPool::Job> jobs_active;
        try {
            struct DemoteItem { int vs; int hs; };
            struct PromoteItem { int vs; int hs; size_t bytes; };
            struct ColdExpert { int expert; int vs; size_t wave_index; bool pf = false; };
            struct SaveItem { int vs; int hs; size_t bytes; };   // streamed cold expert: probation slot -> host slot
            std::vector<SaveItem> saves;
            std::vector<DemoteItem> demotes;
            bool staged_demotes = false;
            std::vector<PromoteItem> promotes;
            std::vector<ColdExpert> cold;
            size_t staged_demote_begin = 0;
            demotes.reserve(miss.size());
            promotes.reserve(miss.size());
            cold.reserve(miss.size());

            // The router sync (or wave sync below) covers the CCS waits for host-lane H2D.
            // The split resident-only wave submits no transfers. Host slots and demote
            // staging are reused only by the in-order copy engine, so D2H can keep running.
            if (sync_wave || !use_bcs_) rt_->sync();
            if (pf_layer >= 0 && prob_bank < 0) retire_prefetch_leases();   // leases of earlier waves: their uploads are done by now

            if (!is_prefill) {
                // Decode, verify and draft: the planner of src/dsv41_decode_residency.hpp places every miss. A miss
                // that earns no persistent slot streams into a probation slot: no resident evicted, nothing demoted.
                // `promotes` and `cold` carry both kinds; they differ only in the slot. A streamed cold expert the
                // host tier admits is copied probation -> RAM after its repack (`saves`).
                std::vector<int>& keys = dec_keys_;
                keys.resize(miss.size());
                for (size_t mi = 0; mi < miss.size(); ++mi) keys[mi] = ep_layer_key(y, experts[miss[mi]]);
                const Dsv41DecodeCounters n0 = ep.dec.n;
                dsv41_plan_decode_misses(*ep.vram_idx, ep.host_idx.get(), ep.dec, keys.data(), keys.size(), epoch_, dec_plan_,
                                         /*count_hits=*/phase == DsExecPhase::Decode);
                tc_.host_stream += ep.dec.n.stream - n0.stream;
                tc_.cold_stream += ep.dec.n.cold_stream - n0.cold_stream;
                tc_.cold_saved += ep.dec.n.cold_saved - n0.cold_saved;
                tc_.demote_skip += ep.dec.n.demote_skip - n0.demote_skip;
                tc_.prob_full += ep.dec.n.prob_full - n0.prob_full;
                for (size_t mi = 0; mi < miss.size(); ++mi) {
                    const size_t i = miss[mi];
                    const Dsv41MissPlan& pl = dec_plan_[mi];
                    slots[i] = pl.slot;
                    if (pl.demote_to >= 0) {
                        demotes.push_back({pl.slot, pl.demote_to});
                        ++tc_.host_demotes;
                    }
                    const size_t copy_bytes = std::min(ep.slot_bytes, moe_align_up(y.exl3_meta[(size_t)experts[i]].total_bytes));
                    if (pl.cold()) {
                        cold.push_back({experts[i], pl.slot, i, false});
                        for (const TensorView* tv : y.experts[(size_t)experts[i]]) if (tv) tc_.ckpt_bytes += tv->nbytes;
                        ++tc_.ckpt_read;
                        if (pl.src == Dsv41MissPlan::Src::ColdStream) ++prof_acc_.n_cold_stream;
                        if (pl.save_to >= 0) saves.push_back({pl.slot, pl.save_to, copy_bytes});
                    } else {
                        promotes.push_back({pl.slot, pl.host_src, copy_bytes});
                        ++tc_.host_hit;
                        if (pl.src == Dsv41MissPlan::Src::HostStream) ++prof_acc_.n_stream;
                    }
                }
            } else {
                // Prefill.
                // PASS 1: Pin EVERY pending L2 host hit BEFORE any demotion runs so an earlier cold miss
                // in the same wave can NEVER evict a resident L2 host hit belonging to a later expert!
                std::vector<int> miss_hs(miss.size(), -1);
                if (ep.host_idx) {
                    for (size_t mi = 0; mi < miss.size(); ++mi) {
                        const int key = ep_layer_key(y, experts[miss[mi]]);
                        const int hs_hit = ep.host_idx->lookup(key);
                        if (hs_hit >= 0) {
                            ep.host_idx->pin(hs_hit, epoch_);
                            miss_hs[mi] = hs_hit;
                        }
                    }
                }
                // PASS 2: Zero-Belady prefill tail-streaming when probation slots are available (XE_DSV41_PREFILL_STREAM=1):
                // fill genuinely free persistent VRAM slots during cold warmup, and once persistent VRAM is full stream
                // misses through probation slots without evicting warm VRAM or RAM decode residents (zero D2H demotions;
                // cold misses still fill genuinely free host RAM slots via `saves`). Falls back to LFU victim replacement
                // only when streaming is disabled or probation slots are exhausted.
                const bool use_pstream = prefill_stream_ && ep.dec.prob.size() > 0;
                const bool sweep = !use_pstream && (moe_off_.back() >= 2 * ep_layer_local_experts(y));
                const int scan = sweep ? 4096 : 16;
                std::vector<uint16_t> sweep_freq;
                if (sweep) {
                    sweep_freq = ep.vram_idx->freq_table();
                    for (int key = y.pool_key_base + ep_layer_local_experts(y); key < ep.total_experts; ++key)
                        ++sweep_freq[(size_t)key];  // note_hit saturates at 65000
                }
                const auto& shared_freq = sweep ? sweep_freq : ep.vram_idx->freq_table();
                for (size_t mi = 0; mi < miss.size(); ++mi) {
                    const size_t i = miss[mi];
                    const int key = ep_layer_key(y, experts[i]);
                    const int hs_hit = miss_hs[mi];
                    const size_t copy_bytes = std::min(ep.slot_bytes, moe_align_up(y.exl3_meta[(size_t)experts[i]].total_bytes));
                    if (use_pstream) {
                        const int free_vs = ep.vram_idx->take_free_unpinned(epoch_);
                        if (free_vs >= 0) {
                            ep.vram_idx->assign(free_vs, key);
                            ep.vram_idx->pin(free_vs, epoch_);
                            slots[i] = free_vs;
                            if (hs_hit >= 0) {
                                ep.host_idx->evict_key(key);
                                ++tc_.host_hit;
                                promotes.push_back({free_vs, hs_hit, copy_bytes});
                            } else {
                                cold.push_back({experts[i], free_vs, i, false});
                                for (const TensorView* tv : y.experts[(size_t)experts[i]]) if (tv) tc_.ckpt_bytes += tv->nbytes;
                                ++tc_.ckpt_read;
                            }
                            continue;
                        }
                        const int ps = (prob_bank >= 0)
                            ? ep.dec.prob.take_bank(prob_bank, (int)kChunkExperts, epoch_)
                            : ep.dec.prob.take(epoch_);
                        if (ps >= 0) {
                            slots[i] = ps;
                            if (hs_hit >= 0) {
                                ep.host_idx->touch(hs_hit);
                                ++tc_.host_hit;
                                ++tc_.host_stream;
                                ++prof_acc_.n_stream;
                                promotes.push_back({ps, hs_hit, copy_bytes});
                            } else {
                                cold.push_back({experts[i], ps, i, false});
                                for (const TensorView* tv : y.experts[(size_t)experts[i]]) if (tv) tc_.ckpt_bytes += tv->nbytes;
                                ++tc_.ckpt_read;
                                ++tc_.cold_stream;
                                ++prof_acc_.n_cold_stream;
                                if (ep.host_idx && ep.host_idx->free_count() > 0) {
                                    const int hd = ep.host_idx->take_free_unpinned(epoch_);
                                    if (hd >= 0) {
                                        ep.host_idx->assign(hd, key);
                                        ep.host_idx->pin(hd, epoch_);
                                        saves.push_back({ps, hd, copy_bytes});
                                        ++tc_.cold_saved;
                                    }
                                }
                            }
                            continue;
                        }
                        ++tc_.prob_full;
                    }
                    int evicted_key = -1;
                    const int vs = ep.vram_idx->take_victim_lfu(epoch_, scan, &evicted_key, &shared_freq);
                    if (vs < 0) throw std::runtime_error("Fail-closed: every VRAM expert slot is pinned by this wave");
                    ep.vram_idx->assign(vs, key);
                    ep.vram_idx->pin(vs, epoch_);
                    slots[i] = vs;

                    if (hs_hit >= 0) {
                        // Already pinned by Pass 1; evict_key moves slot to head of free list (protected by pin until next epoch).
                        ep.host_idx->evict_key(key);
                        ++tc_.host_hit;
                    }
                    if (evicted_key >= 0 && ep.host_idx && ep.host_idx->lookup(evicted_key) < 0) {
                        // Prefill streams every layer's experts once: demoting a cold (freq==0) victim to RAM costs
                        // D2H bandwidth and evicts a host entry the sweep will not revisit before the next chunk. Skip
                        // every cold demote, and keep the host tier warm for the decode that follows. Hot victims
                        // (true frequency > 0) may still use a free or cold host slot. The sweep bonus in shared_freq
                        // only guides victim selection, so it is not the frequency this admission reads.
                        const uint16_t ev_freq = ep.vram_idx->freq_table()[(size_t)evicted_key];
                        const bool host_has_free = ep.host_idx->free_count() > 0;
                        if (!dsv41_prefill_demote_allowed(ev_freq, host_has_free)) {
                            ++tc_.prefill_bypass;
                        } else {
                            // Cold prefill victims (ev_freq == 0) may only fill genuinely empty host slots (never evict
                            // mapped RAM residents); warm decode victims may also replace cold mapped host slots.
                            const int hs_dem = ev_freq > 0u
                                ? ep.host_idx->take_victim_lfu(epoch_, 2 * scan, nullptr, &shared_freq, 0u)
                                : ep.host_idx->take_free_unpinned(epoch_);
                            if (hs_dem >= 0) {
                                ep.host_idx->assign(hs_dem, evicted_key);
                                ep.host_idx->pin(hs_dem, epoch_);
                                demotes.push_back({vs, hs_dem});
                                ++tc_.host_demotes;
                            } else {
                                ++tc_.prefill_bypass;
                            }
                        }
                    }
                    if (hs_hit >= 0) {
                        promotes.push_back({vs, hs_hit, copy_bytes});
                    } else {
                        // Claimed per chunk in build_jobs (the staged prefetcher API has no per-expert has_expert probe).
                        cold.push_back({experts[i], vs, i, false});
                        for (const TensorView* tv : y.experts[(size_t)experts[i]]) if (tv) tc_.ckpt_bytes += tv->nbytes;
                        ++tc_.ckpt_read;
                    }
                }
            }

            // Launch VRAM->RAM demotions FIRST (ordered BCS guarantees they finish before promotes or repack overwrite ep.slab[vs]!),
            // followed by RAM->VRAM promotions — overlapped with CCS shared_expert AND chunk-0 NVMe reads!
            const bool need_bcs_sync = !demotes.empty() || !promotes.empty();
            if (need_bcs_sync) {
                const auto t_h2d0 = std::chrono::steady_clock::now();
                if (use_bcs_) {
                    ze_event_handle_t ev = rt_->copy_event(
                        (prob_bank >= 0) ? (size_t)(kEvPromBank0 + prob_bank)
                                         : ((pre_cold != nullptr) ? (size_t)kEvPreColdDemote : 0u));
                    rt_->event_host_reset(ev);
                    size_t op_i = 0;
                    auto tq = std::chrono::steady_clock::now();
                    auto prof_lap = [&](double& acc) {
                        if (!prof_) return;
                        rt_->sync_bcs();
                        const auto now = std::chrono::steady_clock::now();
                        acc += std::chrono::duration<double, std::milli>(now - tq).count();
                        tq = now;
                    };
                    // Staged demotes: VRAM -> staging on the copy engine now, staging -> RAM after this call's loads.
                    // A wave with more than kDemoteStageSlots victims is chunked on the in-order copy engine: every
                    // earlier chunk copies stage -> RAM consecutively (the next chunk overwrites the same staging
                    // slots only after those copies in BCS order), while the last chunk stays staged and is written
                    // to RAM after the loads. No sync_bcs() drains the queue between chunks.
                    const size_t stage_cap = (size_t)kDemoteStageSlots;
                    const bool can_stage = d_demote_stage_ != nullptr && ep.slot_bytes <= demote_stage_slot_bytes_;
                    size_t imm_demote_ops = 0;
                    if (can_stage && !demotes.empty()) {
                        staged_demotes = true;
                        const size_t n_chunks = (demotes.size() + stage_cap - 1) / stage_cap;
                        staged_demote_begin = (n_chunks - 1) * stage_cap;
                        imm_demote_ops = staged_demote_begin * 2 + (demotes.size() - staged_demote_begin);
                    } else {
                        imm_demote_ops = demotes.size();
                    }
                    const size_t total_ops = imm_demote_ops + promotes.size();
                    auto next_sig = [&]() { return (++op_i == total_ops) ? ev : nullptr; };
                    if (staged_demotes) {
                        const size_t n_chunks = (demotes.size() + stage_cap - 1) / stage_cap;
                        for (size_t ch = 0; ch + 1 < n_chunks; ++ch) {
                            for (size_t k = 0; k < stage_cap; ++k) {
                                const auto& dm = demotes[ch * stage_cap + k];
                                const uint8_t* src = (const uint8_t*)ep.slab + (size_t)dm.vs * ep.slot_bytes;
                                rt_->copy_bcs((uint8_t*)d_demote_stage_ + k * demote_stage_slot_bytes_, src, ep.slot_bytes,
                                              next_sig());
                            }
                            for (size_t k = 0; k < stage_cap; ++k) {
                                const auto& dm = demotes[ch * stage_cap + k];
                                uint8_t* hdst = ep.host_chunks[(size_t)dm.hs / 256] + (size_t)(dm.hs % 256) * ep.slot_bytes;
                                rt_->d2h_bcs(hdst, (const uint8_t*)d_demote_stage_ + k * demote_stage_slot_bytes_,
                                             ep.slot_bytes, next_sig());
                            }
                        }
                        for (size_t di = staged_demote_begin; di < demotes.size(); ++di) {
                            const auto& dm = demotes[di];
                            const size_t k = di - staged_demote_begin;
                            const uint8_t* src = (const uint8_t*)ep.slab + (size_t)dm.vs * ep.slot_bytes;
                            rt_->copy_bcs((uint8_t*)d_demote_stage_ + k * demote_stage_slot_bytes_, src, ep.slot_bytes,
                                          next_sig());
                        }
                    } else {
                        for (size_t di = 0; di < demotes.size(); ++di) {
                            const auto& dm = demotes[di];
                            const uint8_t* src = (const uint8_t*)ep.slab + (size_t)dm.vs * ep.slot_bytes;
                            uint8_t* hdst = ep.host_chunks[(size_t)dm.hs / 256] + (size_t)(dm.hs % 256) * ep.slot_bytes;
                            rt_->d2h_bcs(hdst, src, ep.slot_bytes, next_sig());
                        }
                    }
                    prof_lap(prof_acc_.r_dem);
                    for (const auto& pr : promotes) {
                        const uint8_t* hsrc = ep.host_chunks[(size_t)pr.hs / 256] + (size_t)(pr.hs % 256) * ep.slot_bytes;
                        rt_->h2d_bcs((uint8_t*)ep.slab + (size_t)pr.vs * ep.slot_bytes, hsrc, pr.bytes, next_sig());
                    }
                    prof_lap(prof_acc_.r_prom);
                    prof_acc_.n_dem += demotes.size();
                    prof_acc_.n_prom += promotes.size();
                    rt_->ccs_wait(ev);
                } else {
                    for (const auto& dm : demotes) {
                        uint8_t* hdst = ep.host_chunks[(size_t)dm.hs / 256] + (size_t)(dm.hs % 256) * ep.slot_bytes;
                        rt_->d2h(hdst, (const uint8_t*)ep.slab + (size_t)dm.vs * ep.slot_bytes, ep.slot_bytes);
                    }
                    for (const auto& pr : promotes) {
                        const uint8_t* hsrc = ep.host_chunks[(size_t)pr.hs / 256] + (size_t)(pr.hs % 256) * ep.slot_bytes;
                        rt_->h2d((uint8_t*)ep.slab + (size_t)pr.vs * ep.slot_bytes, hsrc, pr.bytes);
                    }
                }
                tc_.h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();
            }

            // Double-buffered 2-lane cold path (<= 12 experts / ~105 MiB per chunk):
            // Overlaps zero-bounce O_DIRECT NVMe reads of chunk k+1 into imported host lane (k+1)&1
            // with BCS H2D + fused GPU repack of chunk k on lane k&1!
            if (!cold.empty()) {
                const auto t_cold0 = std::chrono::steady_clock::now();
                prof_acc_.n_cold += cold.size();
#ifdef DSV41_HAVE_LINUX_IO_URING
                // Bit-exact pre-submitted async io_uring decode path: cold O_DIRECT reads were kicked off BEFORE
                // Wave 0 (VRAM hits) and Wave 1 (RAM hits BCS+compute), so here we reap completions in arrival order
                // and immediately pipeline each expert's BCS H2D + GPU repack on its dedicated event!
                bool used_pre_cold = false;
                if (pre_cold && pre_cold->submitted && use_bcs_ && cold_ring_ && cold_ring_->valid() &&
                    pre_cold->entries.size() == cold.size() && cold.size() <= kChunkExperts) {
                    bool match = true;
                    for (size_t ei = 0; ei < cold.size(); ++ei) {
                        if (pre_cold->entries[ei].expert != cold[ei].expert) { match = false; break; }
                    }
                    if (match) {
                        used_pre_cold = true;
                        const size_t dev_lane = std::max(pre_cold->dev_bytes, kChunkExperts * moe_align_up(ep.slot_bytes, 256));
                        void* d_stage0 = buf("exl3_gpu_stage_0", dev_lane);
                        ze_kernel_handle_t k_repack = K("dsv41_exl3_repack_expert");
                        std::exception_ptr proc_err;
                        auto launch_one = [&](size_t ei) {
                            const auto& pe = pre_cold->entries[ei];
                            const auto& ce = cold[ei];
                            const auto& em = y.exl3_meta[(size_t)ce.expert];
                            const auto& parts = y.experts[(size_t)ce.expert];
                            ze_event_handle_t ev = rt_->copy_event(kEvPreColdBase + (uint32_t)ei);
                            rt_->event_host_reset(ev);
                            rt_->h2d_bcs((uint8_t*)d_stage0 + pe.dev_off, h_exl3_stage_[0] + pe.host_off, pe.raw_bytes, ev);
                            rt_->ccs_wait(ev);
                            uint8_t* slab_dst = (uint8_t*)ep.slab + (size_t)ce.vs * ep.slot_bytes;
                            const uint8_t* raw_dev = (const uint8_t*)d_stage0 + pe.dev_off;
                            const Dsv41Repack3 rp = make_repack3(pe.part_off, em.off, em.bits2, parts, c.H, c.inter);
                            rt_->launch(k_repack, dsv41_repack_groups(rp), 1u, 1u, 256u, 1u, 1u, raw_dev, slab_dst, rp);
                        };
                        std::string ring_err;
                        const auto t_wait0 = std::chrono::steady_clock::now();
                        cold_ring_->wait_async(
                            pre_cold->batch,
                            [&](size_t ti) {
                                if (proc_err || ti >= pre_cold->task_entry.size()) return;
                                const size_t ei = pre_cold->task_entry[ti];
                                auto& pe = pre_cold->entries[ei];
                                if (pe.rem_tasks > 0 && --pe.rem_tasks == 0 && !pe.done) {
                                    pe.done = true;
                                    try {
                                        launch_one(ei);
                                    } catch (...) {
                                        proc_err = std::current_exception();
                                    }
                                }
                            },
                            nullptr, ring_err);
                        pre_cold->submitted = false;
                        tc_.nvme_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wait0).count();
                        if (proc_err) std::rethrow_exception(proc_err);
                        if (!ring_err.empty()) throw std::runtime_error(ring_err);
                        for (size_t ei = 0; ei < pre_cold->entries.size(); ++ei) {
                            if (!pre_cold->entries[ei].done)
                                throw std::runtime_error("deepseek_v41: pre-submitted cold io_uring expert incomplete");
                        }
                    } else {
                        cold_ring_->drain_async_noexcept(pre_cold->batch);
                        pre_cold->submitted = false;
                    }
                }
                if (!used_pre_cold)
#endif
                {
                struct StageEntry {
                    int expert;
                    int vs;
                    size_t host_aligned_off;
                    size_t host_off;
                    size_t dev_off;
                    size_t raw_bytes;
                    std::array<size_t, 9> part_off;
                    bool pf = false;
                };
                struct ChunkPlan {
                    std::vector<StageEntry> entries;
                    size_t host_bytes = 0;
                    size_t dev_bytes = 0;
                };
                const size_t n_chunks = (cold.size() + kChunkExperts - 1) / kChunkExperts;
                std::vector<ChunkPlan> plans(n_chunks);
                size_t max_host_lane = 0, max_dev_lane = 0;
                for (size_t ch = 0; ch < n_chunks; ++ch) {
                    const size_t c0 = ch * kChunkExperts;
                    const size_t c1 = std::min(cold.size(), c0 + kChunkExperts);
                    auto& pl = plans[ch];
                    pl.entries.reserve(c1 - c0);
                    size_t host_pos = kMoeIoAlign;
                    size_t dev_pos = 0;
                    for (size_t ci = c0; ci < c1; ++ci) {
                        const auto& ce = cold[ci];
                        const auto& em = y.exl3_meta[(size_t)ce.expert];
                        StageEntry se{};
                        se.expert = ce.expert;
                        se.vs = ce.vs;
                        se.pf = ce.pf;
                        size_t skew = 0;
                        if (em.contiguous) {
                            se.raw_bytes = em.ext_bytes;
                            se.part_off = em.raw_off;
                            if (shard_fd_dir_[em.ext_file_idx] >= 0) {
                                skew = (size_t)(em.ext_file_off & (uint64_t)(kMoeIoAlign - 1));
                            }
                        } else {
                            size_t cur = 0;
                            const auto& parts = y.experts[(size_t)ce.expert];
                            for (int q = 0; q < 9; ++q) {
                                se.part_off[(size_t)q] = cur;
                                cur = (cur + parts[(size_t)q]->nbytes + 255) / 256 * 256;
                            }
                            se.raw_bytes = cur;
                        }
                        se.host_aligned_off = host_pos;
                        se.host_off = host_pos + skew;
                        se.dev_off = dev_pos;
                        host_pos = moe_align_up(host_pos + skew + se.raw_bytes + kMoeIoAlign);
                        dev_pos = moe_align_up(dev_pos + se.raw_bytes, 256);
                        pl.entries.push_back(se);
                    }
                    pl.host_bytes = host_pos;
                    pl.dev_bytes = dev_pos;
                    max_host_lane = std::max(max_host_lane, host_pos);
                    max_dev_lane = std::max(max_dev_lane, dev_pos);
                }

                // Allocate 1 lane when n_chunks == 1, 2 lanes when n_chunks > 1 (zero extra VRAM for single-chunk decode!).
                // In 2-bank ping-pong prefill mode (prob_bank in {0, 1}, n_chunks == 1), bank b exclusively owns
                // host/device lane b so the peer bank can run concurrently without touching lane b's buffers or events.
                const bool banked_cold = (prob_bank >= 0 && use_bcs_ && n_chunks == 1);
                const int fixed_lane = banked_cold ? prob_bank : 0;
                const int n_lanes = banked_cold ? 1 : ((n_chunks > 1 && use_bcs_) ? 2 : 1);
                void* d_stage[2] = {nullptr, nullptr};
                // Decode / banked prefill: size the lane for the largest chunk (kChunkExperts slots) on first use so
                // a later wave never regrows (and drains both queues) mid-sweep.
                size_t host_lane = max_host_lane, dev_lane = max_dev_lane;
                if (!is_prefill || banked_cold) {
                    const size_t n_max = banked_cold ? kChunkExperts : std::min<size_t>(kChunkExperts, experts.size());
                    host_lane = std::max(host_lane, kMoeIoAlign + n_max * moe_align_up(ep.slot_bytes + 2 * kMoeIoAlign));
                    dev_lane = std::max(dev_lane, n_max * moe_align_up(ep.slot_bytes, 256));
                }
                // XE_DSV41_COLD_URING demand path: one io_uring batch per window of cold chunks (all cold experts of
                // a decode/verify wave when they fit the 1 GiB host staging cap), harvesting completions as they arrive.
                bool ring_path = false;
#ifdef DSV41_HAVE_LINUX_IO_URING
                ring_path = cold_uring_ && !cold_uring_failed_;
                if (ring_path) ensure_cold_ring();
                if (ring_path && (!cold_ring_ || !cold_ring_->valid())) ring_path = false;
                if (ring_path) {
                    for (size_t ch = 0; ch < n_chunks && ring_path; ++ch)
                        for (const auto& se : plans[ch].entries)
                            if (!y.exl3_meta[(size_t)se.expert].contiguous) { ring_path = false; break; }
                }
#endif
                std::vector<std::pair<size_t, size_t>> ring_windows;
                if (ring_path) {
                    constexpr size_t kWaveRingHostCap = 1024ull << 20;
                    size_t ring_max_host = 0;
                    for (size_t w0 = 0; w0 < n_chunks;) {
                        size_t w1 = w0, total = 0;
                        while (w1 < n_chunks && (w1 == w0 || total + plans[w1].host_bytes <= kWaveRingHostCap)) {
                            total += plans[w1].host_bytes;
                            ++w1;
                        }
                        ring_windows.push_back({w0, w1});
                        ring_max_host = std::max(ring_max_host, total);
                        w0 = w1;
                    }
                    ensure_exl3_host_stage(fixed_lane, std::max(ring_max_host, host_lane));
                    if (!h_exl3_stage_imported_[fixed_lane]) ring_path = false;   // no imported host staging: pread fallback
                }
                if (banked_cold) {
                    if (!ring_path) ensure_exl3_host_stage(fixed_lane, host_lane);
                    d_stage[fixed_lane] = buf(fixed_lane == 0 ? "exl3_gpu_stage_0" : "exl3_gpu_stage_1", dev_lane);
                } else {
                    for (int l = 0; l < n_lanes; ++l) {
                        if (!ring_path || l != 0) ensure_exl3_host_stage(l, host_lane);
                        d_stage[l] = buf(l == 0 ? "exl3_gpu_stage_0" : "exl3_gpu_stage_1", dev_lane);
                    }
                }

                bool sample_read = false;
                auto build_jobs = [&](size_t ch, int lane, std::vector<MoePreadPool::Job>& jobs, size_t host_base = 0) {
                    jobs.clear();
                    // Prefetched experts are claimed per chunk: one the prefetcher has not started is read here.
                    if (pf_layer >= 0)
                        for (auto& se : plans[ch].entries) se.pf = prefetcher_->claim(pf_layer, se.expert);
                    const bool zero_bounce = h_exl3_stage_imported_[lane];
                    const auto& entries = plans[ch].entries;
                    sample_read = is_prefill && zero_bounce && opt_.io_threads >= 8 && entries.size() == kChunkExperts &&
                        std::all_of(entries.begin(), entries.end(), [&](const StageEntry& se) {
                            const auto& em = y.exl3_meta[(size_t)se.expert];
                            return !se.pf && em.contiguous && em.ext_bytes >= MoeReadPolicy::default_stripe &&
                                   shard_fd_dir_[em.ext_file_idx] >= 0;
                        });
                    // Decode reads 1..12 experts per wave: split the chunk into about one read per I/O thread so even a
                    // single cold expert keeps several reads in flight (XE_DSV41_DEC_STRIPE_KB, src/dsv41_residency_ext.hpp).
                    size_t stripe = sample_read ? ep.read_policy.stripe()
                        : is_prefill ? MoeReadPolicy::default_stripe
                                     : ds_decode_cold_stripe(plans[ch].dev_bytes, opt_.io_threads, dec_stripe_fixed_);
                    if (cold_uring_) {
                        if (is_prefill) {
                            stripe = dec_stripe_fixed_ != 0 ? dec_stripe_fixed_ : (1ull << 20);
                        } else {
                            // Gen4 QD=64: stripe the whole wave into 512 KiB..1 MiB O_DIRECT chunks so one io_uring
                            // batch fills the ring across all cold experts.
                            size_t total_b = 0;
                            for (const auto& pl : plans) total_b += pl.dev_bytes;
                            const size_t want = (total_b + 63) / 64;
                            const size_t min_b = kDsDecStripeMin;
                            const size_t max_b = 1ull << 20;
                            const size_t s = std::clamp<size_t>((want + kMoeIoAlign - 1) / kMoeIoAlign * kMoeIoAlign, min_b, max_b);
                            stripe = dec_stripe_fixed_ != 0 ? dec_stripe_fixed_ : s;
                        }
                    }
                    jobs.reserve(plans[ch].dev_bytes / stripe + 2 * entries.size());
                    for (const auto& se : plans[ch].entries) {
                        if (se.pf) continue;
                        const auto& em = y.exl3_meta[(size_t)se.expert];
                        if (em.contiguous) {
                            const int fdd = shard_fd_dir_[em.ext_file_idx];
                            ds_stripe_extent_jobs(fdd, shard_fd_buf_[em.ext_file_idx], em.ext_file_off, em.ext_bytes, stripe,
                                                  zero_bounce, h_exl3_stage_[lane] + host_base + se.host_aligned_off,
                                                  h_exl3_stage_[lane] + host_base + se.host_off, jobs);
                        } else {
                            const auto& parts = y.experts[(size_t)se.expert];
                            for (int q = 0; q < 9; ++q) {
                                const TensorView* tv = parts[(size_t)q];
                                const int fdd = shard_fd_dir_[tv->file_idx];
                                const uint64_t a = tv->file_off & ~(uint64_t)(kMoeIoAlign - 1);
                                const size_t skew = (fdd >= 0) ? (size_t)(tv->file_off - a) : 0;
                                uint8_t* dst = h_exl3_stage_[lane] + host_base + se.host_off + se.part_off[(size_t)q];
                                MoePreadPool::Job j;
                                if (fdd >= 0) {
                                    j.fd = fdd;
                                    j.fd_buf = shard_fd_buf_[tv->file_idx];
                                    j.direct = true;
                                    j.off = a;
                                    j.skew = skew;
                                    j.len = moe_align_up(skew + tv->nbytes);
                                    j.dst = nullptr;
                                    j.copy_to = dst - skew;
                                    j.need = tv->nbytes;
                                } else {
                                    j.fd = shard_fd_buf_[tv->file_idx];
                                    j.off = tv->file_off;
                                    j.len = tv->nbytes;
                                    j.dst = dst;
                                    j.need = tv->nbytes;
                                }
                                jobs.push_back(j);
                            }
                        }
                    }
                };

                bool lane_h2d_live[2] = {false, false};
                bool lane_pack_live[2] = {false, false};
                ze_kernel_handle_t k_repack = K("dsv41_exl3_repack_expert");
                auto process_ready_chunk = [&](size_t ch, int lane, int host_lane_idx, size_t host_base, bool lane_reused) {
                    if (use_bcs_) {
                        if (lane_pack_live[lane]) {
                            rt_->event_host_sync(rt_->copy_event((size_t)(3 + lane)));
                            lane_pack_live[lane] = false;
                            lane_h2d_live[lane] = false;
                            pf_leases_.retire(prefetcher_.get(), lane);
                        }
                    } else if (ch > 0) {
                        rt_->sync();
                        pf_leases_.retire(prefetcher_.get(), lane);
                    }
                    const auto& entries = plans[ch].entries;
                    // A prefetched expert uploads straight from the prefetcher's pinned arena (no host copy). Its
                    // lease is held under this lane until the lane's upload event has been waited for.
                    const auto t_pf0 = std::chrono::steady_clock::now();
                    std::vector<const uint8_t*> h2d_src(entries.size());
                    for (size_t ei = 0; ei < entries.size(); ++ei) {
                        const auto& se = entries[ei];
                        h2d_src[ei] = se.pf ? pf_leases_.acquire(*prefetcher_, pf_layer, se.expert, lane)
                                            : h_exl3_stage_[host_lane_idx] + host_base + se.host_off;
                        if (se.pf) ++tc_.prefetch_hits;
                    }
                    const auto t_h2d0 = std::chrono::steady_clock::now();
                    tc_.nvme_ms += std::chrono::duration<double, std::milli>(t_h2d0 - t_pf0).count();   // reads still in flight
                    if (use_bcs_) {
                        // BCS is in-order: prior demotes/promotes complete before ev_h2d is signalled.
                        ze_event_handle_t ev_h2d = rt_->copy_event((size_t)(1 + lane));
                        rt_->event_host_reset(ev_h2d);
                        for (size_t ei = 0; ei < entries.size(); ++ei) {
                            const auto& se = entries[ei];
                            rt_->h2d_bcs((uint8_t*)d_stage[lane] + se.dev_off, h2d_src[ei], se.raw_bytes,
                                         (ei + 1 == entries.size()) ? ev_h2d : nullptr);
                        }
                        lane_h2d_live[lane] = true;
                        rt_->ccs_wait(ev_h2d);
                    } else {
                        for (size_t ei = 0; ei < entries.size(); ++ei) {
                            const auto& se = entries[ei];
                            rt_->h2d((uint8_t*)d_stage[lane] + se.dev_off, h2d_src[ei], se.raw_bytes);
                        }
                    }
                    tc_.h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();

                    // Fused GPU repack: one launch per expert repacks w1/w3/w2 and copies suh & svh (was 3 launches, 9 commands before that)
                    const auto t_rp0 = std::chrono::steady_clock::now();
                    for (const auto& se : entries) {
                        const auto& em = y.exl3_meta[(size_t)se.expert];
                        const auto& parts = y.experts[(size_t)se.expert];
                        uint8_t* slab_dst = (uint8_t*)ep.slab + (size_t)se.vs * ep.slot_bytes;
                        const uint8_t* raw_dev = (const uint8_t*)d_stage[lane] + se.dev_off;
                        const Dsv41Repack3 rp = make_repack3(se.part_off, em.off, em.bits2, parts, c.H, c.inter);
                        rt_->launch(k_repack, dsv41_repack_groups(rp), 1u, 1u, 256u, 1u, 1u, raw_dev, slab_dst, rp);
                    }
                    if (use_bcs_ && lane_reused) {
                        ze_event_handle_t ev_pack = rt_->copy_event((size_t)(3 + lane));
                        rt_->event_host_reset(ev_pack);
                        rt_->ccs_barrier_signal(ev_pack);
                        lane_pack_live[lane] = true;
                    }
                    tc_.repack_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rp0).count();
                    // The CCS already waits for promotions, and repacks are in order. Submit complete blocks
                    // up to (but not including) the next cold expert while its O_DIRECT read is in flight.
                    if (ready_prefix && ch + 1 < n_chunks)
                        ready_prefix(cold[(ch + 1) * kChunkExperts].wave_index);
                    if (!use_bcs_ && ch + 1 < n_chunks) rt_->sync();
                };

                if (ring_path) {
                    // Demand cold wave: one io_uring submission batch per window, QD up to 64, completions harvested
                    // as they arrive so H2D + repack of an early chunk overlaps the remaining in-flight reads.
                    bool first_prefix = true;
                    for (const auto& w : ring_windows) {
                        const size_t w0 = w.first, w1 = w.second, wn = w1 - w0;
                        std::vector<size_t> chunk_base(wn, 0);
                        size_t hbase = 0;
                        for (size_t i = 0; i < wn; ++i) {
                            chunk_base[i] = hbase;
                            hbase += plans[w0 + i].host_bytes;
                        }
                        std::vector<Dsv41ReadTask> rtasks;
                        std::vector<size_t> task_chunk;
                        std::vector<MoePreadPool::Job> wjobs;
                        std::vector<size_t> remaining(wn, 0);
                        for (size_t i = 0; i < wn; ++i) {
                            build_jobs(w0 + i, fixed_lane, wjobs, chunk_base[i]);
                            for (const auto& j : wjobs) {
                                Dsv41ReadTask t;
                                t.fd = j.fd;
                                // Fail closed on direct skew fallback: Dsv41IoUring's buffered fallback starts at
                                // aligned t.off, which is only exact when skew == 0.
                                t.fd_buf = (j.direct && j.skew != 0) ? -1 : j.fd_buf;
                                t.direct = j.direct;
                                t.align = kMoeIoAlign;
                                t.off = j.off;
                                t.len = j.len;
                                t.need = j.need;
                                t.dst = j.dst;
                                t.drop_cache = false;
                                rtasks.push_back(t);
                                task_chunk.push_back(i);
                                ++remaining[i];
                            }
                        }
                        if (ready_prefix && first_prefix) {
                            ready_prefix(cold.front().wave_index);
                            first_prefix = false;
                        }
                        std::vector<uint8_t> ready(wn, 0);
                        for (size_t i = 0; i < wn; ++i) if (remaining[i] == 0) ready[i] = 1;
                        size_t next_ch = 0;
                        std::exception_ptr proc_err;
                        auto drain_ready = [&]() {
                            while (next_ch < wn && ready[next_ch] && !proc_err) {
                                const size_t gch = w0 + next_ch;
                                const int dev_lane = banked_cold ? prob_bank : ((n_lanes == 2) ? (int)(gch & 1u) : 0);
                                const bool lane_reused = use_bcs_ && gch + (size_t)n_lanes < n_chunks;
                                try {
                                    process_ready_chunk(gch, dev_lane, fixed_lane, chunk_base[next_ch], lane_reused);
                                } catch (...) {
                                    proc_err = std::current_exception();
                                    break;
                                }
                                ++next_ch;
                            }
                        };
                        std::string ring_err;
                        const auto t_run0 = std::chrono::steady_clock::now();
                        if (!rtasks.empty()) {
#ifdef DSV41_HAVE_LINUX_IO_URING
                            if (cold_uring_active()) {
                                const size_t n_tasks = rtasks.size();
                                const bool ran = cold_ring_->run(
                                    rtasks,
                                    [&](size_t ti) {
                                        if (proc_err || ti >= n_tasks) return;
                                        const size_t li = task_chunk[ti];
                                        if (remaining[li] > 0 && --remaining[li] == 0) {
                                            ready[li] = 1;
                                            drain_ready();
                                        }
                                    },
                                    nullptr, ring_err);
                                if (!ran) {
                                    cold_uring_failed_ = true;
                                    for (size_t ti = 0; ti < rtasks.size(); ++ti) {
                                        try {
                                            dsv41_read_task(rtasks[ti]);
                                        } catch (const std::exception& ex) {
                                            ring_err = ex.what();
                                            if (ring_err.empty()) ring_err = "deepseek_v41: cold io_uring fallback read failed";
                                            break;
                                        }
                                        const size_t li = task_chunk[ti];
                                        if (remaining[li] > 0 && --remaining[li] == 0) {
                                            ready[li] = 1;
                                            drain_ready();
                                        }
                                    }
                                }
                            } else
#endif
                            {
                                cold_uring_failed_ = true;
                                for (size_t ti = 0; ti < rtasks.size(); ++ti) {
                                    try {
                                        dsv41_read_task(rtasks[ti]);
                                    } catch (const std::exception& ex) {
                                        ring_err = ex.what();
                                        if (ring_err.empty()) ring_err = "deepseek_v41: cold pread fallback read failed";
                                        break;
                                    }
                                    const size_t li = task_chunk[ti];
                                    if (remaining[li] > 0 && --remaining[li] == 0) {
                                        ready[li] = 1;
                                        drain_ready();
                                    }
                                }
                            }
                        }
                        tc_.nvme_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run0).count();
                        if (proc_err) std::rethrow_exception(proc_err);
                        if (!ring_err.empty()) throw std::runtime_error(ring_err);
                        drain_ready();
                        if (proc_err) std::rethrow_exception(proc_err);
                        if (next_ch != wn)
                            throw std::runtime_error("deepseek_v41: cold io_uring wave did not complete every chunk");
                    }
                } else {
                // Kick off chunk 0 NVMe read immediately (overlaps with BCS demote/promote and CCS shared_expert!)
                build_jobs(0, fixed_lane, jobs_active);
                auto t_io0 = std::chrono::steady_clock::now();
                pool_->start(jobs_active.data(), jobs_active.size());
                if (ready_prefix) ready_prefix(cold.front().wave_index);

                for (size_t ch = 0; ch < n_chunks; ++ch) {
                    const int lane = banked_cold ? prob_bank : ((n_lanes == 2) ? (int)(ch & 1u) : 0);
                    pool_->wait();
                    const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_io0).count();
                    tc_.nvme_ms += elapsed;
                    if (sample_read) ep.read_policy.observe(plans[ch].dev_bytes, elapsed);

                    // Start chunk ch+1 NVMe read into the OTHER lane while we submit BCS H2D + GPU repack for chunk ch!
                    if (n_lanes == 2 && ch + 1 < n_chunks) {
                        const int next_lane = 1 - lane;
                        if (lane_h2d_live[next_lane]) {
                            rt_->event_host_sync(rt_->copy_event((size_t)(1 + next_lane)));
                            lane_h2d_live[next_lane] = false;
                            pf_leases_.retire(prefetcher_.get(), next_lane);
                        }
                        build_jobs(ch + 1, next_lane, jobs_active);
                        t_io0 = std::chrono::steady_clock::now();
                        pool_->start(jobs_active.data(), jobs_active.size());
                    }

                    process_ready_chunk(ch, lane, lane, 0, use_bcs_ && ch + (size_t)n_lanes < n_chunks);

                    // Non-BCS fallback: start next chunk synchronously after previous chunk finishes
                    if (n_lanes == 1 && ch + 1 < n_chunks) {
                        build_jobs(ch + 1, 0, jobs_active);
                        t_io0 = std::chrono::steady_clock::now();
                        pool_->start(jobs_active.data(), jobs_active.size());
                    }
                }
                }
                if (prof_) {
                    if (use_bcs_) rt_->sync_bcs();
                    rt_->sync();
                    prof_acc_.r_cold += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cold0).count();
                }
                }
            }
            if (!saves.empty()) {
                // Streamed cold experts the host tier admitted: probation slot -> host slot, once the repack has
                // written the slot. The copy engine waits for a barrier on the compute list (every repack of this
                // call is queued before it), then copies while the compute list runs the wave. The probation slot
                // is not rewritten before these copies end: the copy engine runs in order, so a later RAM -> VRAM
                // stream into it follows them, and a later repack into it waits for its own raw upload, which the
                // copy engine also runs after them.
                const auto t_save0 = std::chrono::steady_clock::now();
                prof_acc_.n_save += saves.size();
                if (use_bcs_) {
                    ze_event_handle_t ev_rp = rt_->copy_event(kEvColdRepack), ev_saved = rt_->copy_event(kEvColdSaved);
                    // The events of the previous batch may be reset only once both lists are past them. The compute
                    // list is (router wait, or the wave sync above). The copy engine is once its last copy has ended.
                    if (cold_save_live_) {
                        rt_->event_host_sync(ev_saved);
                        cold_save_live_ = false;
                    }
                    rt_->event_host_reset(ev_rp);
                    rt_->event_host_reset(ev_saved);
                    rt_->ccs_barrier_signal(ev_rp);
                    rt_->bcs_wait(ev_rp);
                    for (size_t si = 0; si < saves.size(); ++si) {
                        const auto& sv = saves[si];
                        uint8_t* hdst = ep.host_chunks[(size_t)sv.hs / 256] + (size_t)(sv.hs % 256) * ep.slot_bytes;
                        rt_->d2h_bcs(hdst, (const uint8_t*)ep.slab + (size_t)sv.vs * ep.slot_bytes, sv.bytes,
                                     si + 1 == saves.size() ? ev_saved : nullptr);
                    }
                    cold_save_live_ = true;
                    if (prof_) rt_->sync_bcs();
                } else {
                    for (const auto& sv : saves) {   // one in-order list: after the repacks
                        uint8_t* hdst = ep.host_chunks[(size_t)sv.hs / 256] + (size_t)(sv.hs % 256) * ep.slot_bytes;
                        rt_->d2h(hdst, (const uint8_t*)ep.slab + (size_t)sv.vs * ep.slot_bytes, sv.bytes);
                    }
                    if (prof_) rt_->sync();
                }
                if (prof_) prof_acc_.r_save += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_save0).count();
            }
            if (staged_demotes) {
                // In-order copy engine: these run after this call's promotes and cold loads, and before any later
                // copy that reuses a staging slot or reads the host slot. Only the last chunk stays staged.
                const auto t_d2h0 = std::chrono::steady_clock::now();
                for (size_t di = staged_demote_begin; di < demotes.size(); ++di) {
                    const auto& dm = demotes[di];
                    const size_t k = di - staged_demote_begin;
                    uint8_t* hdst = ep.host_chunks[(size_t)dm.hs / 256] + (size_t)(dm.hs % 256) * ep.slot_bytes;
                    rt_->d2h_bcs(hdst, (const uint8_t*)d_demote_stage_ + k * demote_stage_slot_bytes_, ep.slot_bytes, nullptr);
                }
                if (prof_ && !demotes.empty()) {
                    // XE_DSV41_PROF: charge the staging -> RAM copies to the demotes. Without this lap the caller's
                    // drain put them in resid with no line of their own.
                    rt_->sync_bcs();
                    prof_acc_.r_dem2 += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d2h0).count();
                }
            }
            return;
        } catch (...) {
            pool_->drain_noexcept();
            rollback_on_error();
            throw;
        }
    }

    // Non-EXL3 (FP4 / XeBit3): drain earlier GPU h2d reads before reading directly into host_chunks
    try {
        struct CopyItem { int vs; int hs; size_t bytes; };
        std::vector<CopyItem> copies;
        const int keep_dup = std::max(16, ep.host_slots / 4);
        rt_->sync();
        // Pass 1: pin all pending L2 host hits before any eviction
        std::vector<int> miss_hs(miss.size(), -1);
        for (size_t mi = 0; mi < miss.size(); ++mi) {
            const int key = ep_layer_key(y, experts[miss[mi]]);
            const int hs = ep.host_idx->lookup(key);
            if (hs >= 0) {
                ep.host_idx->pin(hs, epoch_);
                miss_hs[mi] = hs;
            }
        }
        std::vector<MoePreadPool::Job> jobs;
        for (size_t mi = 0; mi < miss.size(); ++mi) {
            const size_t i = miss[mi];
            const int key = ep_layer_key(y, experts[i]);
            const int vs = ep.vram_idx->take_victim(epoch_);
            if (vs < 0) throw std::runtime_error("Fail-closed: every VRAM expert slot is pinned by this wave");
            ep.vram_idx->assign(vs, key);
            ep.vram_idx->pin(vs, epoch_);
            slots[i] = vs;
            int hs = miss_hs[mi];
            if (hs >= 0) {
                ep.host_idx->touch(hs);
                ++tc_.host_hit;
            } else {
                hs = ep.host_idx->take_victim_exclusive(epoch_, keep_dup, [&](int k) { return ep.vram_idx->lookup(k) >= 0; });
                if (hs < 0) throw std::runtime_error("Fail-closed: every host expert slot is pinned by this wave");
                ep.host_idx->assign(hs, key);
                ep.host_idx->pin(hs, epoch_);
                uint8_t* hbase = ep.host_chunks[(size_t)hs / 256] + (size_t)(hs % 256) * ep.slot_bytes;
                const auto& parts = y.experts[(size_t)experts[i]];
                for (size_t t = 0; t < parts.size(); ++t) {
                    const TensorView* tv = parts[t];
                    if (!tv) continue;
                    const int fdd = shard_fd_dir_[tv->file_idx];
                    const uint64_t a = tv->file_off & ~(uint64_t)(kMoeIoAlign - 1);
                    const size_t skew = (fdd >= 0) ? (size_t)(tv->file_off - a) : 0;
                    uint8_t* dst = hbase + ep.part_off[t];
                    MoePreadPool::Job j;
                    if (fdd >= 0) {
                        j.fd = fdd;
                        j.fd_buf = shard_fd_buf_[tv->file_idx];
                        j.direct = true;
                        j.off = a;
                        j.skew = skew;
                        j.len = moe_align_up(skew + tv->nbytes);
                        j.dst = nullptr;
                        j.copy_to = dst - skew;
                        j.need = tv->nbytes;
                    } else {
                        j.fd = shard_fd_buf_[tv->file_idx];
                        j.off = tv->file_off;
                        j.len = tv->nbytes;
                        j.dst = dst;
                        j.need = tv->nbytes;
                    }
                    jobs.push_back(j);
                    tc_.ckpt_bytes += tv->nbytes;
                }
                ++tc_.ckpt_read;
            }
            copies.push_back({vs, hs, ep.slot_bytes});
        }
        if (!jobs.empty()) {
            const auto t_io0 = std::chrono::steady_clock::now();
            pool_->run(jobs);
            tc_.nvme_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_io0).count();
        }
        if (!copies.empty()) {
            const auto t_h2d0 = std::chrono::steady_clock::now();
            for (const auto& cp : copies) {
                const uint8_t* hbase = ep.host_chunks[(size_t)cp.hs / 256] + (size_t)(cp.hs % 256) * ep.slot_bytes;
                rt_->h2d((uint8_t*)ep.slab + (size_t)cp.vs * ep.slot_bytes, hbase, cp.bytes);
            }
            tc_.h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();
        }
    } catch (...) {
        rollback_on_error();
        throw;
    }
}

// ------------------------------------------------------------------------------------------------------------
// op wrappers
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::act_quant(void* x, void* q, void* s, int M, int Kd) {
    const int nb = M * Kd / 32;
    rt_->launch(K("dsv41_act_quant_fp8"), (uint32_t)nb, 1, 1, 16, 1, 1, x, q, s, Kd, nb, 0);
}
void DeepseekV41Model::act_qdq(void* x, int M, int Kd) {
    const int nb = M * Kd / 32;
    void* none = nullptr;
    rt_->launch(K("dsv41_act_quant_fp8"), (uint32_t)nb, 1, 1, 16, 1, 1, x, none, none, Kd, nb, 1);
}
void DeepseekV41Model::fp8_linear(const void* xq, const void* xs, const Fp8Lin& w, void* y, int M, int x_stride, int group_n, int y_stride) {
    if (dsv41_pick_fp8_linear(M, w.K, group_n, fp8_xmx_enable_, k_fp8_xmx_ != nullptr, fp8_xmx_min_m_) == Dsv41Fp8LinKind::Xmx) {
        if (k_dsv41_fp8_xmx_512_ != nullptr && M >= 64 && (w.K % 64) == 0 && (x_stride % 64) == 0 &&
            (group_n == 0 || (group_n % 128) == 0) &&
            (((uintptr_t)xq & 63u) == 0) && (((uintptr_t)w.w & 63u) == 0)) {
            rt_->launch(k_dsv41_fp8_xmx_512_, (uint32_t)((w.N + 127) / 128), (uint32_t)((M + 255) / 256), 1u,
                        512u, 1u, 1u, xq, xs, w.w, w.s, y, M, w.N, w.K, x_stride, group_n, y_stride);
            return;
        }
        rt_->launch(k_fp8_xmx_, (uint32_t)((w.N + 63) / 64), (uint32_t)((M + 31) / 32), 1u,
                    128u, 1u, 1u, xq, xs, w.w, w.s, y, M, w.N, w.K, x_stride, group_n, y_stride);
        return;
    }
    rt_->launch(K("dsv41_fp8_linear"), (uint32_t)w.N, (uint32_t)((M + 7) / 8), 1, 16, 1, 1, xq, xs, w.w, w.s, y, M, w.N, w.K, x_stride, group_n, y_stride);
}
void DeepseekV41Model::fp8_linear_bf16in(const void* x, const Fp8Lin& w, void* y, int M) {
    void* q = buf("lin_q", (size_t)M * w.K);
    void* s = buf("lin_s", (size_t)M * w.K / 32);
    act_quant(const_cast<void*>(x), q, s, M, w.K);
    fp8_linear(q, s, w, y, M, w.K, 0, w.N);
}
void DeepseekV41Model::exl3_linear_raw(const void* x, void* w_pack, void* suh, void* svh, void* y,
                                       int M, int N, int Kd, int bits2, bool out_f32, bool reuse_prep) {
    const bool is_b2 = (bits2 == 2);
    const bool is_b3 = (bits2 == 3);
    const bool is_low = is_b2 || is_b3;
    const int slot = is_low ? -1 : exl3_bits2_index(bits2);
    if (!is_low && slot < 0) throw std::runtime_error("Fail-closed: exl3_linear_raw invalid bits2=" + std::to_string(bits2));
    // The kernel family, shared with the grouped prefill MoE planner (src/dsv41_moe_prefill_plan.hpp).
    const Dsv41Exl3Path path = dsv41_exl3_path(exl3_path_cfg(), M, N, Kd, bits2, out_f32);
    // True when this call may skip its input rotation; records the rotation it is about to run otherwise.
    const auto prep_reused = [&](Exl3Prep kind) {
        const bool hit = reuse_prep && exl3_reuse_prep_ && exl3_prep_.kind == kind && exl3_prep_.x == x &&
                         exl3_prep_.M == M && exl3_prep_.K == Kd;
        if (!hit) exl3_prep_ = Exl3PrepState{kind, x, M, Kd};
        tc_.prep_reuse += hit;
        return hit;
    };
    if (path == Dsv41Exl3Path::StripI8 || path == Dsv41Exl3Path::StripF16) {
        const Exl3DpPath dp_path = path == Dsv41Exl3Path::StripI8 ? Exl3DpPath::StripInt8 : Exl3DpPath::StripFp16;
        Exl3DpScratch s{};
        s.strip = buf("exl3_dp_strip", exl3_dp_scratch_bytes());
        if (dp_path == Exl3DpPath::StripInt8) {
            const size_t n_blk = (size_t)(Kd / 128);
            s.a_i8 = buf("exl3_xi8", (size_t)M * (size_t)Kd);
            s.sx   = buf("exl3_sx", (size_t)M * n_blk * 4);
            s.xhat = buf("exl3_xhat", (size_t)M * n_blk * 4);
        } else {
            s.a_f16 = buf("exl3_a_f16", (size_t)M * (size_t)Kd * 2);
        }
        Exl3DpPart p{};
        p.x = x; p.suh = suh; p.w_pack = w_pack; p.svh = svh; p.out = y;
        p.M = M; p.N = N; p.K = Kd; p.bits2 = bits2;
        p.ldc = N; p.col_off = 0; p.apply_h128 = 1;
        p.prep_done = prep_reused(dp_path == Exl3DpPath::StripInt8 ? Exl3Prep::StripI8 : Exl3Prep::StripF16);
        exl3_dp_launch_part(*rt_, exl3_dp_, s, dp_path, p);
        return;
    }
    ze_kernel_handle_t k_dec = is_b2 ? k_exl3_dense_dec_b2_ : (is_b3 ? k_exl3_dense_dec_b3_ : k_exl3_dense_dec_[(size_t)slot]);
    ze_kernel_handle_t k_pre = is_b2 ? k_exl3_dense_pre_f16_b2_ : (is_b3 ? k_exl3_dense_pre_f16_b3_ : k_exl3_dense_pre_f16_[(size_t)slot]);
    ze_kernel_handle_t k_lmh = is_low ? nullptr : k_exl3_lmhead_dec_[(size_t)slot];
    const int apply_h128 = 1;
    if (path == Dsv41Exl3Path::PreI8) {
        const int n_blk = Kd / 128;
        void* d_xi8 = buf("exl3_xi8", (size_t)M * (size_t)Kd);
        void* d_sx = buf("exl3_sx", (size_t)M * (size_t)n_blk * 4);
        void* d_xhat = buf("exl3_xhat", (size_t)M * (size_t)n_blk * 4);
        if (!prep_reused(Exl3Prep::I8)) {
            rt_->launch(k_exl3_in_i8_, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                        const_cast<void*>(x), suh, d_xi8, d_sx, d_xhat, M, Kd);
        }
        void* dst = out_f32 ? buf("exl3_bf16_tmp", (size_t)M * (size_t)N * 2) : y;
        rt_->launch(k_exl3_dense_pre_i8_[(size_t)slot], (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1u,
                    128u, 1u, 1u, d_xi8, d_sx, d_xhat, w_pack, svh, dst, M, N, Kd, apply_h128);
        if (out_f32) {
            const int tot = M * N;
            rt_->launch(K("dsv41_bf16_to_f32"), (uint32_t)((tot + 255) / 256), 1u, 1u, 256u, 1u, 1u, dst, y, tot);
        }
        return;
    }
    void* a_f16 = buf("exl3_a_f16", (size_t)M * (size_t)Kd * 2);
    if (!prep_reused(Exl3Prep::F16)) {
        rt_->launch(k_exl3_in_f16_, (uint32_t)(Kd / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                    const_cast<void*>(x), suh, a_f16, M, Kd);
    }
    if (out_f32) {
        if (M <= 16 && k_lmh != nullptr) {
            exl3_dense_dec_launch(*rt_, exl3_sk_, k_lmh, bits2, a_f16, w_pack, svh, y, M, N, Kd, apply_h128, true);
            return;
        }
        void* tmp = buf("exl3_bf16_tmp", (size_t)M * (size_t)N * 2);
        if (M <= 16) {
            exl3_dense_dec_launch(*rt_, exl3_sk_, k_dec, bits2, a_f16, w_pack, svh, tmp, M, N, Kd, apply_h128);
        } else {
            rt_->launch(k_pre, (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                        a_f16, w_pack, svh, tmp, M, N, Kd, apply_h128);
        }
        const int tot = M * N;
        rt_->launch(K("dsv41_bf16_to_f32"), (uint32_t)((tot + 255) / 256), 1u, 1u, 256u, 1u, 1u, tmp, y, tot);
        return;
    }
    if (M <= 16) {
        exl3_dense_dec_launch(*rt_, exl3_sk_, k_dec, bits2, a_f16, w_pack, svh, y, M, N, Kd, apply_h128);
    } else {
        rt_->launch(k_pre, (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                    a_f16, w_pack, svh, y, M, N, Kd, apply_h128);
    }
}
void DeepseekV41Model::ds_linear_bf16in(const void* x, const DsLin& w, void* y, int M, bool out_f32, bool after_pair) {
    if (w.kind == DsLin::Kind::XeFitqV4 && w.xefitq) {
        xefitq_linear_raw(x, *w.xefitq, y, M, out_f32);
    } else if (w.kind == DsLin::Kind::Exl3) {
        exl3_linear_raw(x, w.exl3.w_pack, w.exl3.suh, w.exl3.svh, y, M, w.N, w.K, w.exl3.bits2, out_f32,
                        after_pair && w.suh_as_pair);
    } else if (w.kind == DsLin::Kind::Bf16) {
        bf16_linear(x, w.bf16, y, M, w.N, w.K, out_f32);
    } else if (w.kind == DsLin::Kind::Fp8) {
        if (out_f32) throw std::runtime_error("Fail-closed: FP8 linear does not support out_f32");
        fp8_linear_bf16in(x, w.fp8, y, M);
    } else {
        throw std::runtime_error("Fail-closed: uninitialized DsLin");
    }
}
void DeepseekV41Model::bf16_linear(const void* x, const void* w, void* y, int M, int N, int Kd, bool out_f32) {
    static const bool use_bf16_sm8 = ds_parse_switch("XE_BF16_SM8", std::getenv("XE_BF16_SM8"), false);
    // Experimental opt-in: dsv41_bf16_linear_sm8 uses a different FP32 reduction order, so it is not bit-identical
    // to the stock path even though each row is M-invariant. Keep it off by default; FP32 output always uses the
    // stock path. XE_BF16_SM8=1 is for performance study only, not a stock-output compatibility mode.
    if (use_bf16_sm8 && !out_f32 && M >= 1 && M <= kMaxVerify && N <= 512 && (Kd % 4 == 0)) {
        if (auto k = rt_->try_get_kernel(mod_, "dsv41_bf16_linear_sm8")) {
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int rm = std::min(8, M - r0);
                const void* xr = static_cast<const uint8_t*>(x) + (size_t)r0 * (size_t)Kd * 2u;
                void* yr = static_cast<uint8_t*>(y) + (size_t)r0 * (size_t)N * 2u;
                rt_->launch(k, (uint32_t)N, 1u, 1u, 256u, 1u, 1u, xr, w, yr, rm, N, Kd, Kd, 0);
            }
            return;
        }
    }
    // M = 1..kMaxVerify (16) stays on M-invariant dsv41_bf16_linear_r4 by default (ndiff = 0 for --dspark 0..15);
    // dsv41_bf16_linear_xmx is gated strictly at M > kMaxVerify (unless opt-in XE_DSV41_XMX_SMALL=1).
    if (dsv41_pick_bf16_linear(M, Kd, xmx_small_) == Dsv41Bf16LinKind::Xmx) {
        // dsv41_bf16_linear_xmx_blk is bit-identical to dsv41_bf16_linear_xmx (same ascending 16-wide DPAS K
        // steps in FP32, same output rounding; bitwise parity in tests/test_dsv41_gemm_gpu.cpp) but reads every
        // 128-column weight panel once instead of re-streaming both operands per 32x32 work-group: 1.1x-12x at
        // M = 1..512 on bmg_g31. Requires K % 32 == 0 (the 32x32 tile only needs K % 16 == 0).
        if ((Kd % 32) == 0) {
            const int mg = (M + 31) / 32, ng = (N + 127) / 128;
            rt_->launch(K("dsv41_bf16_linear_xmx_blk"), (uint32_t)(mg * ng), 1u, 1u, 128u, 1u, 1u,
                        x, w, y, M, N, Kd, Kd, out_f32 ? 1 : 0);
        } else {
            rt_->launch(K("dsv41_bf16_linear_xmx"), (uint32_t)((N + 31) / 32), (uint32_t)((M + 31) / 32), 1u,
                        128u, 1u, 1u, x, w, y, M, N, Kd, Kd, out_f32 ? 1 : 0);
        }
        return;
    }
    // 4 output rows per sub-group share the activation loads (M <= 8 per y-group); M-invariant per row.
    rt_->launch(K("dsv41_bf16_linear_r4"), (uint32_t)((N + 15) / 16), (uint32_t)((M + 7) / 8), 1, 64, 1, 1,
                x, w, y, M, N, Kd, Kd, out_f32 ? 1 : 0);
}
void DeepseekV41Model::rmsnorm(const void* x, const void* w, void* y, int rows, int N) {
    rt_->launch(K("dsv41_rmsnorm_bf16"), (uint32_t)rows, 1, 1, 128, 1, 1, x, w, y, N, N, N, cfg_.norm_eps);
}
void DeepseekV41Model::rope(void* x, const void* table, int n_rows, int row_stride, int rows_per_tok, int pos0, int pos_step, bool inverse) {
    const int rd = cfg_.rope_dim;
    rt_->launch(K("dsv41_rope"), (uint32_t)((rd / 2 + 15) / 16), (uint32_t)n_rows, 1, 16, 1, 1, x, table, n_rows, row_stride,
               row_stride - rd, rd, rows_per_tok, pos0, pos_step, inverse ? 1 : 0);
}

// ------------------------------------------------------------------------------------------------------------
// attention (Attention.forward + Compressor + Indexer)
// ------------------------------------------------------------------------------------------------------------

// Sparse MQA attention of `rows` query rows (q, o: [rows, n_heads, head_dim]). Every kernel computes a row from that
// row alone, so a row gets the same bits at any row count of its class. Row 0 of kv_a must hold a written KV row: the
// kernels read it, with probability 0, in place of an empty (-1) index.
// Two classes, chosen by the row count of the whole forward call:
//   <= kMaxVerify rows (decode, verify, DSpark blocks): split-KV (src/dsv41_sa_split.hpp). Every 128-index segment of
//     a row has its own work-groups and a second kernel merges the segment partials, so a 1-row call of 640 indices
//     runs on 320 sub-groups instead of 64. On B70, pools 4K-128K (tests/test_dsv41_attn_kernels_gpu.cpp,
//     split-KV table) the two launches are 4.4-4.7x faster than dsv41_sparse_attn at 1 row, 2.8-3.1x at 6 rows and
//     1.3-1.4x at 16 rows; with a fresh index list per launch 4.4-4.6x, 2.8-3.0x and 1.3-1.4x. XE_DSV41_SA_SPLIT=0 moves this class to dsv41_sparse_attn.
//   more rows (prefill): dsv41_sparse_attn, one work-group per (row, 16 heads). Its 128-GRF build matches the 256-GRF
//     build (32 heads) bit for bit. On B70, pools 4K-128K (tests/test_dsv41_attn_kernels_gpu.cpp, sparse_attn
//     crossover) it is 0.97-1.19x at 64 rows and 1.03x at 512 rows.
void DeepseekV41Model::sparse_attn(const void* q, const void* kv_a, const void* kv_b, const void* sink, const void* idx_w,
                                   const void* idx_c, void* o, int rows, int n_a, int nw, int nc, int call_rows) {
    const int nh = cfg_.n_heads;
    const float scale = (float)std::pow((double)cfg_.head_dim, -0.5);
    if (dsv41_pick_sparse_attn(call_rows, sa_split_) == Dsv41SparseAttnKind::SplitKv) {
        const Dsv41SaSplitPlan sp = dsv41_sa_split_plan(rows, nh, cfg_.head_dim, nw + nc);
        // Allocated once for the largest call of this class: a longer verify batch or index list never regrows them
        // (a regrow drains the queue in the middle of a step).
        const Dsv41SaSplitPlan mx = ds_sa_split_max_plan(cfg_);
        void* mid_o = buf("at_sa_o", std::max(sp.o_bytes, mx.o_bytes));
        void* mid_ml = buf("at_sa_ml", std::max(sp.ml_bytes, mx.ml_bytes));
        rt_->launch(k_sa_split_, sp.s1_gx, sp.s1_gy, sp.s1_gz, 256u, 1u, 1u,
                    q, kv_a, kv_b, idx_w, idx_c, mid_o, mid_ml, nh, n_a, nw, nc, sp.n_seg, scale);
        rt_->launch(k_sa_split_s2_, sp.s2_gx, sp.s2_gy, 1u, 128u, 1u, 1u, mid_o, mid_ml, sink, o, nh, sp.n_seg);
        return;
    }
    rt_->launch(k_sparse_attn16_, (uint32_t)((nh + 15) / 16), (uint32_t)rows, 1u, 256u, 1u, 1u,
                q, kv_a, kv_b, sink, idx_w, idx_c, o, nh, n_a, nw, nc, scale);
}

// Grouped output LoRA (wo_a): o [rows, n_heads * head_dim] -> wa [rows, o_groups * o_lora]; group g maps head block g of
// o (n_heads / o_groups heads) to columns [g * o_lora, (g + 1) * o_lora) of wa.
void DeepseekV41Model::wo_a_proj(const Layer& y, void* o, void* wa, int rows) {
    const auto& c = cfg_;
    const int G = c.o_groups, D = c.n_heads * c.head_dim, g_in = D / G;
    // Grouped INT8 / INT8-strip prefill: treat the G wo_a slices as G resident slab experts and route each
    // (row, group) pair 1:1 (no per-group input slice copies, one actq + one pre/i8 or strip+gemm launch per block,
    // then one scatter per group). Falls back to the per-slice path outside this row range or other families.
    const auto wo_path = dsv41_exl3_path(exl3_path_cfg(), rows, c.o_lora, g_in, y.wo_a_grp.bits2, false);
    const int w_i8_slot = exl3_i8_bits2_index(y.wo_a_grp.bits2);
    Dsv41WoaPlan wplan;
    const bool woa_grouped_prefill =
        grouped_prefill_ && exl3_dp_enable_ && y.wo_a_grp.w_pack && wo_a_tab_cap_ > 0 && h_woa_tab_[0] != nullptr &&
        rows > kGroupedMoeMaxRows && w_i8_slot >= 0 &&
        (wo_path == Dsv41Exl3Path::PreI8 || wo_path == Dsv41Exl3Path::StripI8) &&
        k_exl3_moe_actq_slab_ != nullptr &&
        (wo_path == Dsv41Exl3Path::PreI8 ? k_exl3_moe_pre_i8_slab_[(size_t)w_i8_slot] != nullptr
                                         : (k_exl3_dp_gemm_i8_grp_ != nullptr && k_exl3_dp_strip_i8_slab_[(size_t)w_i8_slot] != nullptr)) &&
        dsv41_woa_group_plan(rows, G, c.o_lora, g_in, y.wo_a_grp.bits2, exl3_path_cfg(), kGroupedPrefillLimits, wplan);
    if (woa_grouped_prefill) {
        const int bits2 = y.wo_a_grp.bits2;
        const size_t wbytes = exl3_supertile_words(g_in, c.o_lora, bits2) * 4;
        const size_t suh_off = moe_align_up(wbytes, 256);
        const size_t svh_off = suh_off + moe_align_up((size_t)g_in * 2, 256);
        const size_t slot_bytes = svh_off + moe_align_up((size_t)c.o_lora * 2, 256);
        const size_t need_slot = (size_t)G * slot_bytes;
        // Prefill-only scratch: lent during the prefill loan and dropped when the loan ends, so it never occupies the
        // permanent VRAM budget the expert slab is sized from.
        void* slot_scratch = buf("woa_slot", need_slot);
        if (slot_scratch != wo_a_slot_scratch_) {
            wo_a_slot_scratch_ = slot_scratch;
            wo_a_slot_scratch_bytes_ = 0;
            wo_a_slot_layer_ = -1;
        }
        wo_a_slot_scratch_bytes_ = std::max(wo_a_slot_scratch_bytes_, need_slot);
        // One shared slot-layout copy per layer (rebuilt only when the layer's wo_a changes): the strip/pre_i8/actq
        // kernels index Slab + slot * slot_bytes + {w, suh, svh}_off.
        if (wo_a_slot_layer_ != y.layer_id || wo_a_slot_bits2_ != bits2) {
            for (int g = 0; g < G; ++g) {
                const Exl3Lin& sl = y.wo_a_slices[(size_t)g];
                uint8_t* dst = static_cast<uint8_t*>(wo_a_slot_scratch_) + (size_t)g * slot_bytes;
                rt_->d2d(dst, sl.w_pack, wbytes);
                rt_->d2d(dst + suh_off, sl.suh, (size_t)g_in * 2);
                rt_->d2d(dst + svh_off, sl.svh, (size_t)c.o_lora * 2);
            }
            wo_a_slot_layer_ = y.layer_id;
            wo_a_slot_bits2_ = bits2;
        }
        // Build the actq gather tables and the per-block tile tables, then upload them to the constant table buffer
        // through a pinned host lane guarded by a reuse event.
        std::vector<int32_t> rows_map, pair_slot, tab;
        dsv41_woa_actq_tables(wplan, rows_map, pair_slot);
        tab.reserve(rows_map.size() + pair_slot.size() + 512);
        tab.insert(tab.end(), rows_map.begin(), rows_map.end());
        const int pair_slot_off = (int)tab.size();
        tab.insert(tab.end(), pair_slot.begin(), pair_slot.end());
        std::vector<Dsv41WoaBlockTables> tbs(wplan.blocks.size());
        for (size_t bi = 0; bi < wplan.blocks.size(); ++bi) tbs[bi] = dsv41_woa_block_tables(wplan, (int)bi, tab);
        const size_t tab_bytes = tab.size() * sizeof(int32_t);
        if (tab_bytes > wo_a_tab_cap_ || h_woa_tab_[0] == nullptr)
            throw std::runtime_error("Fail-closed: grouped wo_a device table buffer is too small");
        wo_a_tab_dev_ = buf("woa_tab", wo_a_tab_cap_);
        const int lane = woa_lane_ % kWoaTabLanes;
        ++woa_lane_;
        if (woa_ev_live_[lane]) {
            rt_->event_host_sync(woa_ev_[lane]);
            rt_->event_host_reset(woa_ev_[lane]);
            woa_ev_live_[lane] = false;
        }
        std::memcpy(h_woa_tab_[lane], tab.data(), tab_bytes);
        rt_->h2d(wo_a_tab_dev_, h_woa_tab_[lane], tab_bytes);
        if (woa_ev_[lane] != nullptr) {
            rt_->ccs_barrier_signal(woa_ev_[lane]);
            woa_ev_live_[lane] = true;
        } else {
            rt_->sync();   // no event ring: make sure the host lane copy finished before it can be reused
        }
        void* a8 = buf("woa_a8", (size_t)wplan.max_np * (size_t)g_in);
        void* sx = buf("woa_sx", (size_t)wplan.max_np * (size_t)(g_in / 128) * 4);
        void* xh = buf("woa_xh", (size_t)wplan.max_np * 4);
        void* yp = buf("woa_yp", (size_t)wplan.P * (size_t)c.o_lora * 2);
        void* wq = wplan.fam == Dsv41MoeFam::Strip ? buf("exl3_dp_strip", exl3_dp_scratch_bytes()) : nullptr;
        auto T = [&](int off) { return (void*)((const uint8_t*)wo_a_tab_dev_ + (size_t)off * 4); };
        for (size_t bi = 0; bi < wplan.blocks.size(); ++bi) {
            const Dsv41WoaBlock& blk = wplan.blocks[bi];
            const Dsv41WoaBlockTables& tb = tbs[bi];
            const int np = blk.np;
            uint8_t* yp_blk = static_cast<uint8_t*>(yp) + (size_t)blk.p0 * (size_t)c.o_lora * 2;
            rt_->launch(k_exl3_moe_actq_slab_, (uint32_t)np, 1u, 1u, 128u, 1u, 1u,
                        o, T(blk.p0), T(pair_slot_off + blk.p0), wo_a_slot_scratch_,
                        a8, sx, xh, nullptr, nullptr, nullptr, (uint64_t)slot_bytes, (uint64_t)suh_off, (uint64_t)0,
                        np, g_in);
            if (wplan.fam == Dsv41MoeFam::I8) {
                rt_->launch(k_exl3_moe_pre_i8_slab_[(size_t)w_i8_slot], (uint32_t)((c.o_lora + 127) / 128),
                            (uint32_t)tb.n_i8t, 1u, 128u, 1u, 1u, a8, sx, xh, nullptr, nullptr, nullptr,
                            wo_a_slot_scratch_, T(tb.i8t), yp_blk, nullptr, (uint64_t)slot_bytes, (uint64_t)0,
                            (uint64_t)svh_off, (uint64_t)0, (uint64_t)0, np, c.o_lora, g_in, 1);
            } else {
                rt_->launch(k_exl3_dp_strip_i8_slab_[(size_t)w_i8_slot], (uint32_t)((c.o_lora + 127) / 128),
                            (uint32_t)((g_in / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem),
                            (uint32_t)tb.n_sitem, 128u, 1u, 1u, wo_a_slot_scratch_, T(tb.sitem), wq,
                            (uint64_t)slot_bytes, (uint64_t)0, c.o_lora, g_in, kExl3DpBlocksPerItem);
                rt_->launch(k_exl3_dp_gemm_i8_grp_, (uint32_t)(c.o_lora / kExl3DpWgTileN), (uint32_t)tb.n_srt, 1u,
                            (uint32_t)kExl3DpWgThreads, 1u, 1u, a8, sx, xh, wq, wo_a_slot_scratch_, T(tb.srt),
                            yp_blk, (uint64_t)slot_bytes, (uint64_t)svh_off, np, c.o_lora, g_in, 1);
            }
        }
        const int wa_stride = G * c.o_lora;
        for (int g = 0; g < G; ++g) {
            const uint8_t* src = static_cast<const uint8_t*>(yp) + (size_t)g * (size_t)rows * (size_t)c.o_lora * 2;
            rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((c.o_lora + 255) / 256), (uint32_t)rows, 1u, 256u, 1u, 1u,
                        src, wa, rows, c.o_lora, 0, wa_stride, g * c.o_lora, c.o_lora);
        }
        return;
    }
    // Grouping must not replace INT8 or strip arithmetic with FP16.
    const auto can_group = [&] {
        if (!y.wo_a_grp.w_pack || !wo_grp_tab_) return false;
        const auto path = dsv41_exl3_path(exl3_path_cfg(), rows, c.o_lora, g_in, y.wo_a_grp.bits2, false);
        return path == Dsv41Exl3Path::Dec || path == Dsv41Exl3Path::PreF16;
    };
    if (can_group()) {
        const int P = rows * G;
        Dsv41Exl3GroupScratch s;
        s.ids = buf("wo_grp_ids", (size_t)P * 4);
        s.perm = buf("wo_grp_perm", (size_t)P * 4);
        s.tiles = buf("wo_grp_tiles", (size_t)G * (size_t)((rows + 127) / 128) * 3 * 4);
        s.n_tiles = buf("wo_grp_ntiles", 4);
        s.a = buf("wo_grp_a", (size_t)P * (size_t)g_in * 2);
        s.grp = wo_grp_tab_;
        dsv41_exl3_group_linear(*rt_, k_exl3_grp_, s, exl3_bits2_index(y.wo_a_grp.bits2), o, y.wo_a_grp.w_pack, y.wo_a_grp.suh,
                                y.wo_a_grp.svh, wa, rows, G, c.o_lora, g_in);
        return;
    }
    if (!y.wo_a_slices.empty()) {
        const int wa_stride = G * c.o_lora;
        void* slice_in = rows > 1 ? buf("at_o_slice", (size_t)rows * (size_t)g_in * 2) : nullptr;
        void* slice_out = rows > 1 ? buf("at_wa_slice", (size_t)rows * (size_t)c.o_lora * 2) : nullptr;
        for (int g = 0; g < G; ++g) {
            const auto& sl = y.wo_a_slices[(size_t)g];
            if (rows == 1) {
                exl3_linear_raw((const uint8_t*)o + (size_t)g * g_in * 2, sl.w_pack, sl.suh, sl.svh,
                                (uint8_t*)wa + (size_t)g * c.o_lora * 2, 1, c.o_lora, g_in, sl.bits2, false);
                continue;
            }
            rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((g_in + 255) / 256), (uint32_t)rows, 1u, 256u, 1u, 1u,
                        o, slice_in, rows, D, g * g_in, g_in, 0, g_in);
            exl3_linear_raw(slice_in, sl.w_pack, sl.suh, sl.svh, slice_out, rows, c.o_lora, g_in, sl.bits2, false);
            rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((c.o_lora + 255) / 256), (uint32_t)rows, 1u, 256u, 1u, 1u,
                        slice_out, wa, rows, c.o_lora, 0, wa_stride, g * c.o_lora, c.o_lora);
        }
        return;
    }
    void* oq = buf("at_oq", (size_t)rows * D);
    void* os = buf("at_os", (size_t)rows * D / 32);
    act_quant(o, oq, os, rows, D);
    fp8_linear(oq, os, y.wo_a.fp8, wa, rows, D, c.o_lora, G * c.o_lora);
}

void DeepseekV41Model::attention(int l, const void* x, void* out, int S, int start_pos, const AttnQuery& aq, bool for_verify) {
    const auto& c = cfg_;
    Layer& y = L_[(size_t)l];
    auto project = [&](const char* name, const DsLin& w, auto launch) {
        rt_->ts_project(S, l, name, [&] {
            if (&w != &y.wo_a || y.wo_a_slices.empty()) return w.weight_bytes();
            size_t bytes = 0;
            for (const auto& p : y.wo_a_slices) bytes += exl3_weight_bytes(p.K, p.N, p.bits2);
            return bytes;
        }, launch);
    };
    const int H = c.H, nh = c.n_heads, hd = c.head_dim;
    const void* table = y.ratio ? rope_cmp_ : rope_main_;
    // Query rows [aq.first, S) of x, Sq of them from position q_pos0. Only a fresh window may start after row 0: a
    // window that continues the ring needs the row before it.
    const int Sq = S - aq.first, q_pos0 = start_pos + aq.first;
    if (aq.first < 0 || Sq < 0 || (aq.first > 0 && (!aq.fresh || !y.kv_src)))
        throw std::runtime_error("Fail-closed: attention query rows do not match the rows of layer " + std::to_string(l));
    const void* x_q0 = (const uint8_t*)x + (size_t)aq.first * (size_t)H * 2;
    void* const idx_win = aq.idx_win;
    const int nw = aq.nw, n_a = aq.n_a;
    // XE_DSV41_PROF: synced per-op laps (no-op otherwise).
    auto tlap = std::chrono::steady_clock::now();
    auto lap = [&](double& acc) {
        if (!prof_) return;
        rt_->sync();
        const auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - tlap).count();
        tlap = now;
    };

    // Phase 1: Produce sliding-window KV of the query rows & compressed KV / indexer K for all S rows (small: O(S * hd)).
    const int win = c.window;
    const void* kv_a = nullptr;
    if (Sq > 0) {
        void* kvr = buf("at_kvr", (size_t)Sq * hd * 2);
        project("wkv", y.wkv, [&] {
            ds_linear_bf16in(x_q0, y.wkv, kvr, Sq);
        });
        void* kv = buf("at_kv", (size_t)Sq * hd * 2);
        rmsnorm(kvr, y.kv_norm, kv, Sq, hd);
        if (dbg_attn_) { dbg_row("dbg.attn.wkv.out_last", kvr, Sq - 1, hd); dbg_row("dbg.attn.kv_norm.out_last", kv, Sq - 1, hd); }
        rope(kv, table, Sq, hd, 1, q_pos0, 1, false);
        act_qdq(kv, Sq, hd);
        // The ring keeps the newest win rows, at slot position % win.
        auto ring_store = [&](int first_pos, void* bak) {
            for (int p = first_pos; p < q_pos0 + Sq; ++p) {
                const int slot = p % win;
                const int run = std::min(q_pos0 + Sq - p, win - slot);
                const int off_b = p - q_pos0;
                if (bak) rt_->d2d((uint8_t*)bak + (size_t)off_b * hd * 2, (uint8_t*)y.win_kv + (size_t)slot * hd * 2, (size_t)run * hd * 2);
                rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2, (uint8_t*)kv + (size_t)off_b * hd * 2, (size_t)run * hd * 2);
                p += run - 1;
            }
        };
        if (aq.fresh) {
            ring_store(std::max(q_pos0, q_pos0 + Sq - win), nullptr);
            kv_a = kv;
        } else if (Sq == 1) {
            rt_->d2d((uint8_t*)y.win_kv + (size_t)(q_pos0 % win) * hd * 2, kv, (size_t)hd * 2);
            kv_a = y.win_kv;
        } else {
            void* kv_cat = buf("at_kv_cat", (size_t)(win + Sq) * hd * 2);
            rt_->d2d(kv_cat, y.win_kv, (size_t)win * hd * 2);
            rt_->d2d((uint8_t*)kv_cat + (size_t)win * hd * 2, kv, (size_t)Sq * hd * 2);
            if (for_verify) ring_store(q_pos0, y.win_kv_bak);
            else ring_store(std::max(q_pos0, q_pos0 + Sq - win), nullptr);
            kv_a = kv_cat;
        }
    }
    lap(prof_acc_.a_kv);

    int clen = 0;
    int nc = 0;
    int cand_nb = 0;
    if (y.ratio) {
        const int r = y.ratio;
        const int end = start_pos + S;
        clen = end / r;
        void* latent = nullptr;
        int n_new = 0, lat_pos0 = 0;
        if (y.kv_src) {
            if (r == 1) {
                void* raw = buf("cp_raw", (size_t)S * hd * 2);
                project("c_wkv", y.c_wkv, [&] {
                    ds_linear_bf16in(x, y.c_wkv, raw, S, false);
                });
                latent = buf("cp_lat", (size_t)S * hd * 2);
                rmsnorm(raw, y.c_norm, latent, S, hd);
                n_new = S;
                lat_pos0 = start_pos;
            } else if (start_pos == 0) {
                void* kvf = buf("cp_kvf", (size_t)S * hd * 4);
                void* scf = buf("cp_scf", (size_t)S * hd * 4);
                project("c_wkv", y.c_wkv, [&] {
                    ds_linear_bf16in(x, y.c_wkv, kvf, S, true);
                });
                project("c_wgate", y.c_wgate, [&] {
                    ds_linear_bf16in(x, y.c_wgate, scf, S, true, /*after_pair=*/true);
                });
                const int G = S / r, rem = S % r;
                if (rem) {
                    rt_->d2d(y.c_state_kv, (uint8_t*)kvf + (size_t)G * r * hd * 4, (size_t)rem * hd * 4);
                    rt_->d2d(y.c_state_sc, (uint8_t*)scf + (size_t)G * r * hd * 4, (size_t)rem * hd * 4);
                }
                if (G) {
                    void* raw = buf("cp_raw", (size_t)G * hd * 2);
                    rt_->launch(K("dsv41_compress_pool"), (uint32_t)(hd / 16), (uint32_t)G, 1, 16, 1, 1, kvf, scf, raw, hd, r);
                    latent = buf("cp_lat", (size_t)G * hd * 2);
                    rmsnorm(raw, y.c_norm, latent, G, hd);
                    n_new = G;
                    lat_pos0 = 0;
                }
            } else if (S == 1) {
                const int slot = start_pos % r;
                project("c_wkv", y.c_wkv, [&] {
                    ds_linear_bf16in(x, y.c_wkv, (uint8_t*)y.c_state_kv + (size_t)slot * hd * 4, 1, true);
                });
                project("c_wgate", y.c_wgate, [&] {
                    ds_linear_bf16in(x, y.c_wgate, (uint8_t*)y.c_state_sc + (size_t)slot * hd * 4, 1, true, /*after_pair=*/true);
                });
                if ((start_pos + 1) % r == 0) {
                    void* raw = buf("cp_raw", (size_t)hd * 2);
                    rt_->launch(K("dsv41_compress_pool"), (uint32_t)(hd / 16), 1, 1, 16, 1, 1, y.c_state_kv, y.c_state_sc, raw, hd, r);
                    latent = buf("cp_lat", (size_t)hd * 2);
                    rmsnorm(raw, y.c_norm, latent, 1, hd);
                    n_new = 1;
                    lat_pos0 = start_pos + 1 - r;
                }
            } else {
                const int rem0 = start_pos % r;
                if (for_verify && rem0 > 0) {
                    rt_->d2d(y.c_state_kv_bak, y.c_state_kv, (size_t)rem0 * hd * 4);
                    rt_->d2d(y.c_state_sc_bak, y.c_state_sc, (size_t)rem0 * hd * 4);
                }
                void* vkv = for_verify ? y.c_verify_kv : buf("cp_vkv", (size_t)S * hd * 4);
                void* vsc = for_verify ? y.c_verify_sc : buf("cp_vsc", (size_t)S * hd * 4);
                project("c_wkv", y.c_wkv, [&] {
                    ds_linear_bf16in(x, y.c_wkv, vkv, S, true);
                });
                project("c_wgate", y.c_wgate, [&] {
                    ds_linear_bf16in(x, y.c_wgate, vsc, S, true, /*after_pair=*/true);
                });
                const int tot = rem0 + S;
                void* all_kv = buf("cp_kvf", (size_t)tot * hd * 4);
                void* all_sc = buf("cp_scf", (size_t)tot * hd * 4);
                if (rem0 > 0) {
                    rt_->d2d(all_kv, y.c_state_kv, (size_t)rem0 * hd * 4);
                    rt_->d2d(all_sc, y.c_state_sc, (size_t)rem0 * hd * 4);
                }
                rt_->d2d((uint8_t*)all_kv + (size_t)rem0 * hd * 4, vkv, (size_t)S * hd * 4);
                rt_->d2d((uint8_t*)all_sc + (size_t)rem0 * hd * 4, vsc, (size_t)S * hd * 4);
                const int G = tot / r, rem1 = tot % r;
                if (rem1 > 0) {
                    rt_->d2d(y.c_state_kv, (uint8_t*)all_kv + (size_t)G * r * hd * 4, (size_t)rem1 * hd * 4);
                    rt_->d2d(y.c_state_sc, (uint8_t*)all_sc + (size_t)G * r * hd * 4, (size_t)rem1 * hd * 4);
                }
                if (G > 0) {
                    void* raw = buf("cp_raw", (size_t)G * hd * 2);
                    rt_->launch(K("dsv41_compress_pool"), (uint32_t)(hd / 16), (uint32_t)G, 1, 16, 1, 1, all_kv, all_sc, raw, hd, r);
                    latent = buf("cp_lat", (size_t)G * hd * 2);
                    rmsnorm(raw, y.c_norm, latent, G, hd);
                    n_new = G;
                    lat_pos0 = (start_pos / r) * r;
                }
            }
            sh_.cmp_kv = y.cmp_kv;
            sh_.cmp_owner = l;
            sh_.cmp_ratio = r;
        }
        // Indexer K reads latent BEFORE RoPE, then latent gets RoPE + fp4_qdq -> y.cmp_kv.
        if (y.idx_src && y.owns_k && n_new) {
            const int id = c.idx_dim;
            void* kraw = buf("ix_kraw", (size_t)n_new * id * 2);
            bf16_linear(latent, y.i_wk, kraw, n_new, id, hd, false);
            void* kk = buf("ix_k", (size_t)n_new * id * 2);
            rmsnorm(kraw, y.i_knorm, kk, n_new, id);
            rope(kk, table, n_new, id, 1, lat_pos0, r, false);
            rt_->launch(K("dsv41_fp4_qdq"), (uint32_t)(n_new * id / 32), 1, 1, 16, 1, 1, kk, n_new * id / 32, 0);
            rt_->d2d((uint8_t*)y.idx_k + (size_t)(start_pos / r) * id * 2, kk, (size_t)n_new * id * 2);
        }
        if (y.idx_src && y.owns_k) { sh_.idx_k = y.idx_k; sh_.idx_owner = l; sh_.idx_ratio = r; }
        if (latent) {
            rope(latent, table, n_new, hd, 1, lat_pos0, r, false);
            rt_->launch(K("dsv41_fp4_qdq"), (uint32_t)(n_new * hd / 32), 1, 1, 16, 1, 1, latent, n_new * hd / 32, 1);
            rt_->d2d((uint8_t*)y.cmp_kv + (size_t)(start_pos / r) * hd * 2, latent, (size_t)n_new * hd * 2);
        }
        // Runtime fail-closed verification of shared-attention ownership & geometry
        if (!sh_.cmp_kv || sh_.cmp_ratio != r) {
            throw std::runtime_error("Fail-closed: active cmp_kv owner ratio mismatch at layer " + std::to_string(l));
        }
        if (y.idx_src) {
            if (clen == 0 || Sq == 0) {
                sh_.nc = 0;
            } else {
                if (!sh_.idx_k || sh_.idx_ratio != r) {
                    throw std::runtime_error("Fail-closed: active idx_k owner ratio mismatch at layer " + std::to_string(l));
                }
                const int k = std::min(c.idx_topk, clen);
                sh_.topk = aq.topk_out ? aq.topk_out : buf("ix_topk", (size_t)Sq * (size_t)std::max(k, 1) * 4);
                sh_.nc = k;
                sh_.topk_pos0 = q_pos0;
                if (y.cand_src) {
                    cand_nb = (clen + c.cand_bs - 1) / c.cand_bs;
                    sh_.keep = aq.keep_out ? aq.keep_out : buf("ix_keep", (size_t)Sq * (size_t)cand_nb);
                    sh_.keep_tc = clen;
                    sh_.keep_nb = cand_nb;
                    sh_.keep_pos0 = q_pos0;
                }
                if (y.uses_cand) {
                    const int exp_nb = (clen + c.cand_bs - 1) / c.cand_bs;
                    if (!sh_.keep || sh_.keep_tc != clen || sh_.keep_nb != exp_nb) {
                        throw std::runtime_error("Fail-closed: candidate mask stride mismatch at layer " + std::to_string(l));
                    }
                }
            }
        }
        nc = sh_.nc;
    }
    lap(prof_acc_.a_cmp);

    // Phase 2: Query-tiled Q projection, indexer scoring/top-k, sparse attention, and grouped output projection.
    // Bounds at_q + at_o <= 64 MiB and ix_score <= 32 MiB at ANY context length (4K..1M)!
    int kAttnQTile = 512;
    if (clen > 0 && y.idx_src) {
        // Only indexer-source layers allocate the ix_score [q_tile, clen] FP32 matrix; non-indexer layers read the
        // shared top-k from their source layer and can keep full 512-row tiles (staying on L2-strip INT8).
        const int score_cap_rows = (int)((32ULL << 20) / ((size_t)clen * 4ULL));
        kAttnQTile = std::max(16, std::min(512, score_cap_rows));
    }
    const int q_tile = dbg_attn_ ? std::max(Sq, 1) : std::min(std::max(Sq, 1), kAttnQTile);
    const void* kv_b = y.ratio ? sh_.cmp_kv : kv_a;
    const int ih = c.idx_heads, id = c.idx_dim;
    const float wscale = (float)(std::pow((double)id, -0.5) * std::pow((double)ih, -0.5));

    // Rows of the shared top-k / candidate mask before this layer's first query (their source ran more rows).
    const int topk_skip = q_pos0 - sh_.topk_pos0, keep_skip = q_pos0 - sh_.keep_pos0;
    if (Sq > 0 && ((nc > 0 && topk_skip < 0) || (y.ratio && y.idx_src && y.uses_cand && clen > 0 && keep_skip < 0)))
        throw std::runtime_error("Fail-closed: shared top-k / candidate mask starts after the rows of layer " + std::to_string(l));
    for (int q0 = 0; q0 < Sq; q0 += q_tile) {
        const int qs = std::min(q_tile, Sq - q0);
        const int q_pos = q_pos0 + q0;
        const void* x_q = (const uint8_t*)x_q0 + (size_t)q0 * (size_t)H * 2;
        void* out_q = (uint8_t*)out + (size_t)q0 * (size_t)H * 2;
        void* iw_q = (uint8_t*)idx_win + (size_t)q0 * (size_t)nw * 4;

        void* qa = buf("at_qa", (size_t)qs * c.q_lora * 2);
        project("wq_a", y.wq_a, [&] {
            ds_linear_bf16in(x_q, y.wq_a, qa, qs);
        });
        void* qr = buf("at_qr", (size_t)qs * c.q_lora * 2);
        rmsnorm(qa, y.q_norm, qr, qs, c.q_lora);
        if (dbg_attn_ && q0 + qs == Sq) { dbg_row("dbg.attn.wq_a.out_last", qa, qs - 1, c.q_lora); dbg_row("dbg.attn.q_norm.out_last", qr, qs - 1, c.q_lora); }

        void* qrq = nullptr;
        void* qrs = nullptr;
        void* q = buf("at_q", (size_t)qs * nh * hd * 2);
        const bool share_qr_fp8 = (y.wq_b.kind == DsLin::Kind::Fp8) && (!y.idx_src || y.i_wq_b.kind == DsLin::Kind::Fp8);
        if (share_qr_fp8) {
            qrq = buf("at_qrq", (size_t)qs * c.q_lora);
            qrs = buf("at_qrs", (size_t)qs * c.q_lora / 32);
            act_quant(qr, qrq, qrs, qs, c.q_lora);
            project("wq_b", y.wq_b, [&] {
                fp8_linear(qrq, qrs, y.wq_b.fp8, q, qs, c.q_lora, 0, nh * hd);
            });
        } else {
            project("wq_b", y.wq_b, [&] {
                ds_linear_bf16in(qr, y.wq_b, q, qs);
            });
        }
        if (dbg_attn_ && q0 + qs == Sq) dbg_row("dbg.attn.wq_b.out_last", q, qs - 1, nh * hd);
        rope(q, table, qs * nh, hd, nh, q_pos, 1, false);
        lap(prof_acc_.a_qp);

        if (y.ratio && y.idx_src && clen > 0) {
            void* qi = buf("ix_q", (size_t)qs * ih * id * 2);
            if (share_qr_fp8 && y.i_wq_b.kind == DsLin::Kind::Fp8) {
                project("i_wq_b", y.i_wq_b, [&] {
                    fp8_linear(qrq, qrs, y.i_wq_b.fp8, qi, qs, c.q_lora, 0, ih * id);
                });
            } else {
                project("i_wq_b", y.i_wq_b, [&] {
                    ds_linear_bf16in(qr, y.i_wq_b, qi, qs, false, /*after_pair=*/true);
                });
            }
            rope(qi, table, qs * ih, id, ih, q_pos, 1, false);
            rt_->launch(K("dsv41_fp4_qdq"), (uint32_t)(qs * ih * id / 32), 1, 1, 16, 1, 1, qi, qs * ih * id / 32, 0);
            void* wv = buf("ix_w", (size_t)qs * ih * 2);
            bf16_linear(x_q, y.i_wproj, wv, qs, ih, H, false);
            lap(prof_acc_.a_ixq);
            const int Tc = clen;
            void* score = buf("ix_score", (size_t)qs * (size_t)Tc * 4);
            // Uniform causal = q_pos + 1 for S=1 and S=2..16 (at S=1 row 0 has vis=(start_pos+1)/ratio == Tc)
            // so single-row decode and multi-row DSpark verify take identical indexer kernel branches (#174).
            const int causal = q_pos + 1;
            if (dsv41_pick_indexer_score(qs, xmx_small_, dbg_attn_) == Dsv41IndexerKind::Xmx) {
                const size_t qt_elems = (size_t)((qs + 7) / 8) * 8 * (size_t)ih * (size_t)id;
                void* qt = buf("ix_qt", qt_elems * 2);
                rt_->launch(K("dsv41_ix_q_tiles"), (uint32_t)((qt_elems + 255) / 256), 1u, 1u, 256u, 1u, 1u, qi, qt, qs);
                rt_->launch(K("dsv41_indexer_score_xmx"), (uint32_t)((Tc + 15) / 16), (uint32_t)((qs + 7) / 8), 1u, 16u, 1u, 1u,
                           qt, sh_.idx_k, wv, score, Tc, Tc, causal, y.ratio, Tc, wscale, qs);
            } else {
                rt_->launch(K("dsv41_indexer_score"), (uint32_t)((Tc + 15) / 16), (uint32_t)qs, 1, 32, 1, 1,
                           qi, sh_.idx_k, wv, score, Tc, Tc, causal, y.ratio, Tc, wscale);
            }
            lap(prof_acc_.a_ixs);
            if (y.cand_src) {
                void* bsc = buf("ix_bscore", (size_t)qs * (size_t)cand_nb * 4);
                void* keep_q = (uint8_t*)sh_.keep + (size_t)q0 * (size_t)cand_nb;
                rt_->launch(K("dsv41_candidate_blocks"), (uint32_t)qs, 1, 1, 256, 1, 1, score, keep_q, bsc, Tc, Tc,
                           c.cand_bs, c.cand_blocks, causal, y.ratio, Tc);
            }
            const int k = sh_.nc;
            void* topk_q = (uint8_t*)sh_.topk + (size_t)q0 * (size_t)k * 4;
            void* keep_q = y.uses_cand ? (void*)((uint8_t*)sh_.keep + (size_t)(keep_skip + q0) * (size_t)sh_.keep_nb) : score;
            const int keep_stride = y.uses_cand ? sh_.keep_nb : Tc;
            const int keep_block = y.uses_cand ? c.cand_bs : 1;
            const int use_keep = y.uses_cand ? 1 : 0;
            if (dsv41_pick_topk32(qs, Tc, topk32_enable_ && topk32_hist_ != nullptr, topk32_min_tc_)) {
                for (int pass = 0; pass < 3; ++pass) {
                    rt_->launch(K("dsv41_topk32_hist"), 32u, (uint32_t)qs, 1u, 256u, 1u, 1u,
                                score, keep_q, topk32_meta_, topk32_hist_, Tc, Tc, use_keep, keep_stride, keep_block, causal, y.ratio, pass);
                    rt_->launch(K("dsv41_topk32_pick"), (uint32_t)qs, 1u, 1u, 256u, 1u, 1u,
                                topk32_hist_, topk32_meta_, k, pass);
                }
                rt_->launch(K("dsv41_topk32_wg_count"), 32u, (uint32_t)qs, 1u, 256u, 1u, 1u,
                            score, keep_q, topk32_meta_, topk32_wg_cnt_, Tc, Tc, use_keep, keep_stride, keep_block, causal, y.ratio);
                rt_->launch(K("dsv41_topk32_wg_scatter"), 32u, (uint32_t)qs, 1u, 256u, 1u, 1u,
                            score, keep_q, topk32_meta_, topk32_wg_cnt_, topk_q, Tc, Tc, k,
                            use_keep, n_a, keep_stride, keep_block, causal, y.ratio);
            } else {
                rt_->launch(K("dsv41_topk_sorted"), (uint32_t)qs, 1, 1, 256, 1, 1, score, keep_q, topk_q, Tc, Tc, k, k,
                           use_keep, n_a, keep_stride, keep_block, causal, y.ratio);
            }
            lap(prof_acc_.a_ixt);
        }

        void* idx_c_q = (nc > 0) ? (void*)((uint8_t*)sh_.topk + (size_t)(topk_skip + q0) * (size_t)nc * 4) : iw_q;
        void* o = buf("at_o", (size_t)qs * nh * hd * 2);
        sparse_attn(q, kv_a, kv_b, y.sink, iw_q, idx_c_q, o, qs, n_a, nw, nc, S);
        rope(o, table, qs * nh, hd, nh, q_pos, 1, true);
        lap(prof_acc_.a_sa);

        void* wa = buf("at_wa", (size_t)qs * c.o_groups * c.o_lora * 2);
        project("wo_a", y.wo_a, [&] {
            wo_a_proj(y, o, wa, qs);
        });
        project("wo_b", y.wo_b, [&] {
            ds_linear_bf16in(wa, y.wo_b, out_q, qs);
        });
        lap(prof_acc_.a_wo);
        if (dbg_attn_ && q0 + qs == Sq) { dbg_row("dbg.attn.wo_b.in_last", wa, qs - 1, c.o_groups * c.o_lora); dbg_row("dbg.attn.wo_b.out_last", out_q, qs - 1, H); }
    }
}

// DSparkAttention (model.py): draft block of B tokens at pos_next attending over [win_kv (win), kv_block (B)].
void DeepseekV41Model::dspark_attention(Layer& y, const void* x, void* out, int B, int pos_next, void* idx_win, int nw,
                                        void* kv_out) {
    const auto& c = cfg_;
    const int nh = c.n_heads, hd = c.head_dim, win = c.window;
    void* qa = buf("at_qa", (size_t)B * c.q_lora * 2);
    ds_linear_bf16in(x, y.wq_a, qa, B);
    void* qr = buf("at_qr", (size_t)B * c.q_lora * 2);
    rmsnorm(qa, y.q_norm, qr, B, c.q_lora);
    void* q = buf("at_q", (size_t)B * nh * hd * 2);
    ds_linear_bf16in(qr, y.wq_b, q, B);
    rope(q, rope_main_, B * nh, hd, nh, pos_next, 1, false);

    void* kvr = buf("at_kvr", (size_t)B * hd * 2);
    ds_linear_bf16in(x, y.wkv, kvr, B);
    void* kv = buf("at_kv", (size_t)B * hd * 2);
    rmsnorm(kvr, y.kv_norm, kv, B, hd);
    rope(kv, rope_main_, B, hd, 1, pos_next, 1, false);
    act_qdq(kv, B, hd);
    if (kv_out) rt_->d2d(kv_out, kv, (size_t)B * hd * 2);

    void* kv_cat = buf("at_kv_cat", (size_t)(win + B) * hd * 2);
    rt_->d2d(kv_cat, y.win_kv, (size_t)win * hd * 2);
    rt_->d2d((uint8_t*)kv_cat + (size_t)win * hd * 2, kv, (size_t)B * hd * 2);

    void* o = buf("at_o", (size_t)B * nh * hd * 2);
    sparse_attn(q, kv_cat, kv_cat, y.sink, idx_win, idx_win, o, B, win + B, nw, 0, B);
    rope(o, rope_main_, B * nh, hd, nh, pos_next, 1, true);

    void* wa = buf("at_wa", (size_t)B * c.o_groups * c.o_lora * 2);
    wo_a_proj(y, o, wa, B);
    ds_linear_bf16in(wa, y.wo_b, out, B);
}

// ------------------------------------------------------------------------------------------------------------
// MoE (Gate + routed experts in slab slots + shared expert; works for both backbone and DSpark MTP layers)
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::moe(Layer& y, int l_dbg, const void* x, void* out, int S, DsExecPhase phase) {
    const auto& c = cfg_;
    auto project = [&](const char* name, const DsLin& w, auto launch) {
        rt_->ts_project(S, y.layer_id, name, [&] { return w.weight_bytes(); }, launch);
    };
    const int H = c.H, I = c.inter, E = y.n_experts, k = y.top_k;
    const bool is_layer_exl3 = (y.expert_fmt == Layer::ExpertFmt::Exl3);
    const bool is_layer_x3 = (y.expert_fmt == Layer::ExpertFmt::XeBit3);
    const ExpertPool& ep = expert_pools_[(size_t)y.pool_id];
    struct LookaheadGuard {
        DeepseekV41Model* m = nullptr;
        int layer = -1;
        ~LookaheadGuard() {
            if (!m || layer < 0) return;
            try {
                if (std::uncaught_exceptions() > 0) m->abort_prefetches();
                else m->release_decode_lookahead(layer);
            } catch (...) {}
        }
    } look_guard{this, y.layer_id};
    float cache_bias = opt_.moe_cache_bias;
    if (cache_bias <= 0.0f) {
        if (const char* cb = std::getenv("XE_MOE_CACHE_BIAS")) cache_bias = std::strtof(cb, nullptr);
    }
    const bool use_cache_route = (cache_bias > 0.0f) && (ep.vram_idx != nullptr) && (phase != DsExecPhase::Prefill);
    const int k_fetch = use_cache_route ? std::min(E, std::min(16, k + 10)) : k;
    const size_t n_fetch = (size_t)S * (size_t)k_fetch;
    const int P = S * k;
    const bool ep_layer = ep_layer_sharded(y);
    ensure_moe_host_bufs(std::max(n_fetch, (size_t)P));
    using pclock = std::chrono::steady_clock;
    auto pms = [](pclock::time_point a) { return std::chrono::duration<double, std::milli>(pclock::now() - a).count(); };
    const auto tm0 = pclock::now();
    const TierCounters tc0 = tc_;

    const bool host_meta = moe_host_meta_ && S <= 16 && phase != DsExecPhase::Prefill;
    void* d_idx = host_meta ? static_cast<void*>(h_router_idx_) : buf("moe_idx", n_fetch * 4);
    void* d_w = host_meta ? static_cast<void*>(h_router_w_) : buf("moe_w", n_fetch * 4);
    // Logits kernel + top-k kernel (RTR_TK = 8 tokens per work-group); both pairs are bit-identical to
    // dsv41_router. Prefill (S > 16): RTR_M = 8 tokens, 64 experts per work-group, x chunk staged in local memory.
    // Decode, verify and DSpark drafts (S <= 16): 1 subgroup per expert. The 4-way K-split
    // changed the FP32 reduction order, so this path stays on dsv41_router_sm_logits.
    void* d_score = buf("moe_router_score", (size_t)S * (size_t)E * 4);
    if (dsv41_pick_router(S) == Dsv41RouterKind::MtLogits) {
        rt_->launch(K("dsv41_router_mt_logits"), (uint32_t)((E + 63) / 64), (uint32_t)((S + 7) / 8), 1, 256, 1, 1,
                    x, y.gate_w, d_score, S, H, E);
    } else {
        rt_->launch(K("dsv41_router_sm_logits"), (uint32_t)((E + 3) / 4), 1, 1, 64, 1, 1, x, y.gate_w, d_score, S, H, E);
        rt_->ts_last_bf16(S, y.layer_id, "router.bf16", E, H);
    }
    rt_->launch(K("dsv41_router_mt_topk"), (uint32_t)((S + 7) / 8), 1, 1, 128, 1, 1, d_score, y.gate_b,
                d_idx, d_w, S, E, k_fetch, use_cache_route ? 0 : (c.norm_topk ? 1 : 0),
                use_cache_route ? 1.0f : c.route_scale);
    // In-order CCS: the router kernels finish before the D2H (or direct Host-USM write), before signaling router_ev_.
    // The host waits for that event, not for the list, so the shared expert queued behind the barrier runs on the GPU
    // while the host wakes up, groups the pairs and makes the experts resident. Every command queued before the barrier
    // has finished when it signals, which also retires the pinned pair tables of the previous layer.
    if (!host_meta) {
        rt_->d2h(h_router_idx_, d_idx, n_fetch * 4);
        rt_->d2h(h_router_w_, d_w, n_fetch * 4);
    }
    const bool cpu_cold_eligible =
        cpu_cold_pool_ != nullptr && is_layer_exl3 && ep.vram_idx && ep.host_idx &&
        phase != DsExecPhase::Prefill && S <= kExl3CpuColdMaxTokens && S <= kGroupedMoeMaxRows &&
        y.layer_id >= 0 && y.layer_id < cfg_.n_layers;
    if (cpu_cold_eligible) {
        rt_->d2h(h_x_cpu_, x, (size_t)S * (size_t)H * 2u);
    }
    const bool router_async = router_ev_ != nullptr && !prof_;
    if (router_async) {
        if (router_ev_armed_) {   // a call that threw between signal and wait: drain, then the event may be reset
            rt_->sync();
            rt_->event_host_reset(router_ev_);
            router_ev_armed_ = false;
        }
        rt_->ccs_barrier_signal(router_ev_);
        router_ev_armed_ = true;
    } else {
        rt_->sync();
        if (prof_) prof_acc_.router += pms(tm0);
    }
    const auto ts0 = pclock::now();
    // Shared expert runs on CCS immediately -> overlaps with CPU grouping + BCS + NVMe inside ensure_resident()!
    // Tiled in strips of 512 rows when S > 512 (keeps moe_sg/su/sh <= 15 MiB even at 8K-32K prefill!).
    void* xq = nullptr;
    void* xs = nullptr;
    const bool shared_fp8 = (y.sw1.kind == DsLin::Kind::Fp8 && y.sw3.kind == DsLin::Kind::Fp8);
    if (shared_fp8 || (!is_layer_exl3 && !is_layer_x3)) {
        xq = buf("moe_xq", (size_t)S * H);
        xs = buf("moe_xs", (size_t)S * H / 32);
        act_quant(const_cast<void*>(x), xq, xs, S, H);
    }
    void* ys = buf("moe_ys", (size_t)S * H * 2);
    {
        constexpr int kSharedTile = 512;
        const int stile = std::min(S, kSharedTile);
        void* g = buf("moe_sg", (size_t)stile * I * 2);
        void* u = buf("moe_su", (size_t)stile * I * 2);
        void* hsh = buf("moe_sh", (size_t)stile * I * 2);
        void* none = nullptr;
        for (int s0 = 0; s0 < S; s0 += stile) {
            const int ss = std::min(stile, S - s0);
            const void* x_s = (const uint8_t*)x + (size_t)s0 * (size_t)H * 2;
            void* ys_s = (uint8_t*)ys + (size_t)s0 * (size_t)H * 2;
            if (shared_fp8) {
                project("sw1", y.sw1, [&] {
                    fp8_linear((const uint8_t*)xq + (size_t)s0 * H, (const uint8_t*)xs + (size_t)s0 * H / 32, y.sw1.fp8, g, ss, H, 0, I);
                });
                project("sw3", y.sw3, [&] {
                    fp8_linear((const uint8_t*)xq + (size_t)s0 * H, (const uint8_t*)xs + (size_t)s0 * H / 32, y.sw3.fp8, u, ss, H, 0, I);
                });
            } else {
                project("sw1", y.sw1, [&] {
                    ds_linear_bf16in(x_s, y.sw1, g, ss);
                });
                project("sw3", y.sw3, [&] {
                    ds_linear_bf16in(x_s, y.sw3, u, ss, false, /*after_pair=*/true);
                });
            }
            rt_->launch(K("dsv41_swiglu"), (uint32_t)((I + 15) / 16), (uint32_t)ss, 1, 16, 1, 1, g, u, none, hsh, I, c.swiglu_limit, 0);
            project("sw2", y.sw2, [&] {
                ds_linear_bf16in(hsh, y.sw2, ys_s, ss);
            });
        }
    }
    if (prof_) {
        rt_->sync();
        prof_acc_.shared += pms(ts0);
    }
    if (router_async) {
        rt_->event_host_sync(router_ev_);
        rt_->event_host_reset(router_ev_);
        router_ev_armed_ = false;
    }
    // Trace only: layer l+1's router on this layer's FFN input (pre-gating predictor quality, offline analysis).
    constexpr int kPredK = 16;
    std::vector<int32_t> pred_ids;
    if (trace_fd_ >= 0 && l_dbg >= 0 && l_dbg + 1 < le_ && !use_cache_route) {
        const Layer& yn = L_[(size_t)l_dbg + 1];
        void* d_pi = buf("moe_pred_idx", (size_t)S * kPredK * 4);
        void* d_pw = buf("moe_pred_w", (size_t)S * kPredK * 4);
        rt_->launch(K("dsv41_router"), (uint32_t)S, 1, 1, 256, 1, 1, x, yn.gate_w, yn.gate_b, d_pi, d_pw, H, yn.n_experts, kPredK, 0, 1.0f);
        pred_ids.resize((size_t)S * kPredK);
        rt_->d2h(pred_ids.data(), d_pi, pred_ids.size() * 4);
        rt_->sync();
    }

    if (use_cache_route) {
        // Opt-in near-tie cache-conditional routing (only replaces NVMe-cold experts with a resident VRAM/RAM
        // candidate within `cache_bias` relative router score, then re-normalizes top-k weights identically).
        auto tier_of = [&](int e) -> int {
            const int key = ep_layer_key(y, e);
            if (ep.vram_idx->lookup(key) >= 0) return 2;
            if (ep.host_idx && ep.host_idx->lookup(key) >= 0) return 1;
            return 0;
        };
        for (int t = 0; t < S; ++t) {
            const int32_t* ri = h_router_idx_ + (size_t)t * k_fetch;
            const float* rw = h_router_w_ + (size_t)t * k_fetch;
            int32_t oi[16];
            float ow[16];
            for (int j = 0; j < k; ++j) { oi[j] = ri[j]; ow[j] = rw[j]; }
            for (int j = 0; j < k; ++j) {
                if (tier_of(oi[j]) > 0) continue;
                const float min_sc = ow[j] * (1.0f - cache_bias);
                int best_c = -1, best_tier = 0;
                for (int ci = k; ci < k_fetch; ++ci) {
                    if (rw[ci] < min_sc) continue;
                    const int ec = ri[ci];
                    bool dup = false;
                    for (int u = 0; u < k; ++u) if (oi[u] == ec) { dup = true; break; }
                    if (dup) continue;
                    const int tr = tier_of(ec);
                    if (tr > best_tier) { best_tier = tr; best_c = ci; if (tr == 2) break; }
                }
                if (best_c >= 0) { oi[j] = ri[best_c]; ow[j] = rw[best_c]; }
            }
            float wsum = 0.0f;
            for (int j = 0; j < k; ++j) wsum += ow[j];
            const float mul = c.norm_topk ? (c.route_scale / (wsum + 1e-20f)) : c.route_scale;
            int32_t* dst_i = h_router_idx_ + (size_t)t * k;
            float* dst_w = h_router_w_ + (size_t)t * k;
            for (int j = 0; j < k; ++j) { dst_i[j] = oi[j]; dst_w[j] = ow[j] * mul; }
        }
    }
    if (opt_.capture_taps && l_dbg >= 0 && l_dbg < 3 && pos_ == 0) {
        auto& o = dbg_["layer" + std::to_string(l_dbg) + ".gate.idx_last"];
        o.resize((size_t)k);
        for (int j = 0; j < k; ++j) o[(size_t)j] = (float)h_router_idx_[(size_t)(S - 1) * k + j];
    }

    const auto tg0 = pclock::now();

    // Zero-alloc flat counting-sort grouping by ascending expert ID (tokens ascending within each expert)
    moe_cnt_.assign((size_t)E, 0);
    for (int f = 0; f < P; ++f) {
        const int e = h_router_idx_[f];
        if (e < 0 || e >= E) throw std::runtime_error("deepseek_v41: router produced an invalid expert id");
        if (ep_layer && !dsv41_ep_owns(e, opt_.ep_rank, opt_.ep_size)) continue;
        ++moe_cnt_[(size_t)e];
    }
    int hot_layer = -1;
    if (l_dbg >= lb_ && l_dbg < le_) {
        hot_layer = l_dbg - lb_;
    } else if (y.layer_id >= 64 && y.layer_id - 64 < (int)dspark_.layers.size()) {
        hot_layer = hot_backbone_layers_ + (y.layer_id - 64);
    }
    if (hot_profile_ && phase != DsExecPhase::Prefill && hot_layer >= 0 && hot_layer < hot_layers_) {
        hot_profile_->record(hot_layer, h_router_idx_, P);
        hot_profile_dirty_ = true;
        if (++hot_profile_records_ >= 4096u) {
            hot_profile_records_ = 0;
            save_hot_profile();
        }
    }
    moe_off_.resize((size_t)E + 1);
    moe_cur_.resize((size_t)E);
    int run_off = 0;
    for (int e = 0; e < E; ++e) {
        moe_off_[(size_t)e] = run_off;
        moe_cur_[(size_t)e] = run_off;
        run_off += moe_cnt_[(size_t)e];
    }
    moe_off_[(size_t)E] = run_off;
    if ((int)moe_flat_.size() < P) moe_flat_.resize((size_t)P);
    for (int f = 0; f < P; ++f) {
        const int e = h_router_idx_[f];
        if (ep_layer && !dsv41_ep_owns(e, opt_.ep_rank, opt_.ep_size)) continue;
        moe_flat_[(size_t)(moe_cur_[(size_t)e]++)] = f;
    }

    std::vector<int>& experts = moe_experts_;
    std::vector<int>& first = moe_first_;
    experts.clear();
    first.clear();
    experts.reserve((size_t)std::min(E, P));
    first.reserve((size_t)std::min(E, P) + 1);
    moe_ord_pos_.assign((size_t)S, 0);
    int n_pairs = 0;
    int max_ne = 0;
    for (int e = 0; e < E; ++e) {
        const int ne = moe_cnt_[(size_t)e];
        if (ne == 0) continue;
        if (ep_layer && !ep_owns_expert(y, e)) continue;
        experts.push_back(e);
        first.push_back(n_pairs);
        max_ne = std::max(max_ne, ne);
        const int a = moe_off_[(size_t)e], b = a + ne;
        for (int p = a; p < b; ++p) {
            const int f = moe_flat_[(size_t)p];
            const int tok = f / k;
            h_moe_tok_[n_pairs] = tok;
            h_moe_pid_[n_pairs] = n_pairs;
            h_moe_pw_[n_pairs] = h_router_w_[f];
            // Ascending expert traversal automatically builds each token's combine order with zero sorting!
            h_moe_ord_[(size_t)tok * k + (moe_ord_pos_[(size_t)tok]++)] = n_pairs;
            ++n_pairs;
        }
    }
    const int P_local = n_pairs;   // local routed pairs (== P when every expert is owned)
    first.push_back(P_local);
    if (ep_layer) {
        // Unowned slots of each token point at the zero-row sentinel P_local.
        for (int t = 0; t < S; ++t)
            for (int j = moe_ord_pos_[(size_t)t]; j < k; ++j)
                h_moe_ord_[(size_t)t * k + (size_t)j] = P_local;
    }

    // War-Room Track B telemetry (host-only, zero sync): distinct routed experts per call and pre-lookup tier counts.
    if (phase != DsExecPhase::Prefill) {
        dec_.distinct_e += experts.size();
        if (!ep.vram_idx) {
            dec_.tier_vram += experts.size();
        } else {
            for (int e : experts) {
                const int key = ep_layer_key(y, e);
                if (ep.vram_idx->lookup(key) >= 0) ++dec_.tier_vram;
                else if (ep.host_idx && ep.host_idx->lookup(key) >= 0) ++dec_.tier_ram;
                else ++dec_.tier_nvme;
            }
        }
    }
    // Selective decode / verify lookahead outcome for this layer: claim needed predictions zero-copy, discard the rest.
    if (phase == DsExecPhase::Decode || phase == DsExecPhase::Verify)
        handle_decode_lookahead_outcome(y, experts);

    // Accepted-row-only LFU accounting: record (pool, key, routed query rows) for verify calls. The durable note_hit
    // increments are committed on rollback() for the accepted rows only (rejected draft rows never pollute LFU).
    if (phase == DsExecPhase::Verify && ep.vram_idx && route_journal_live_) {
        for (size_t i = 0; i < experts.size(); ++i) {
            uint32_t mask = 0;
            for (int p = first[i]; p < first[i + 1]; ++p) {
                const int tok = h_moe_tok_[(size_t)p];
                if (tok >= 0 && tok < 32) mask |= 1u << tok;
            }
            route_journal_.record_layer(y.layer_id, experts[i], y.pool_id, ep_layer_key(y, experts[i]), mask);
        }
    } else if (phase == DsExecPhase::Decode && y.layer_id >= 0 && y.layer_id < (int)prev_routed_.size()) {
        prev_routed_[(size_t)y.layer_id] = experts;
    }

    const bool prefill_stream_layer = phase == DsExecPhase::Prefill && prefill_stream_ && ep.vram_idx &&
                                      ep.fmt == Layer::ExpertFmt::Exl3 && ep.dec.prob.size() > 0 && !experts.empty();
    const bool ping_pong_prefill =
        prefill_stream_layer && use_bcs_ && ep.dec.prob.size() >= (int)(2 * kChunkExperts);
    int wave_max = ep.vram_idx
        ? ((ep.fmt == Layer::ExpertFmt::Exl3 || ep.host_slots == 0) ? ep.vram_slots : std::min(ep.vram_slots, ep.host_slots))
        : (int)experts.size();
    if (prefill_stream_layer) {
        wave_max = ping_pong_prefill ? std::min(wave_max, (int)kChunkExperts) : std::min(wave_max, ep.dec.prob.size());
    }

    if (ep_layer && experts.empty()) {
        // This rank owns no routed expert for any token of the call (e.g. every routed expert is on the peer's shard).
        // Its local routed partial is zero, but it still joins the peer's AllReduce and adds shared once.
        void* moe_acc = buf("moe_acc", (size_t)S * (size_t)H * 4);
        rt_->memset_zero(moe_acc, (size_t)S * (size_t)H * 4);
        ep_allreduce_routed(moe_acc, S);
        rt_->launch(K("dsv41_moe_finish_bf16"), (uint32_t)((H + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u,
                    moe_acc, ys, out, S, H);
        return;
    }

    auto permute32 = [&](int32_t* a, const std::vector<int32_t>& perm) {
        moe_perm32_.resize((size_t)P_local);
        for (int p = 0; p < P_local; ++p) moe_perm32_[(size_t)perm[(size_t)p]] = a[p];
        std::copy(moe_perm32_.begin(), moe_perm32_.end(), a);
    };
    auto permutef = [&](float* a, const std::vector<int32_t>& perm) {
        moe_permf_.resize((size_t)P_local);
        for (int p = 0; p < P_local; ++p) moe_permf_[(size_t)perm[(size_t)p]] = a[p];
        std::copy(moe_permf_.begin(), moe_permf_.end(), a);
    };

    // Zero-Belady prefill ordering: place VRAM-resident experts first (one giant 0-copy wave) and misses second
    // (ping-pong 2x12 probation waves with zero full-queue syncs, zero VRAM evictions, zero D2H demotions). Every
    // token's combine order is remapped through h_moe_ord_, preserving exact ascending-expert accumulation.
    size_t prefill_hit_prefix = 0;
    if (prefill_stream_layer) {
        std::vector<int>& hit_e = moe_hit_e_;
        std::vector<int>& miss_e = moe_miss_e_;
        std::vector<int>& hit_f = moe_hit_f_;
        std::vector<int>& miss_f = moe_miss_f_;
        hit_e.clear(); miss_e.clear(); hit_f.clear(); miss_f.clear();
        for (size_t i = 0; i < experts.size(); ++i) {
            const bool hit = ep.vram_idx->lookup(ep_layer_key(y, experts[i])) >= 0;
            (hit ? hit_e : miss_e).push_back(experts[i]);
            (hit ? hit_f : miss_f).push_back((int)i);
        }
        prefill_hit_prefix = hit_e.size();
        if (!hit_e.empty() && !miss_e.empty()) {
            std::vector<int32_t>& perm = moe_split_perm_;
            perm.resize((size_t)P_local);
            std::vector<int>& nfirst = moe_nfirst_;
            nfirst.clear();
            nfirst.reserve(experts.size() + 1);
            int np = 0;
            for (const auto* part : {&hit_f, &miss_f}) {
                for (const int i : *part) {
                    nfirst.push_back(np);
                    for (int p = first[(size_t)i]; p < first[(size_t)i + 1]; ++p) perm[(size_t)p] = np++;
                }
            }
            nfirst.push_back(P_local);
            permute32(h_moe_tok_, perm);
            permutef(h_moe_pw_, perm);
            for (int i = 0; i < P; ++i) {
                const int v = h_moe_ord_[i];
                if (v < P_local) h_moe_ord_[i] = perm[(size_t)v];
            }
            experts = hit_e;
            experts.insert(experts.end(), miss_e.begin(), miss_e.end());
            first = nfirst;
        }
    }

    // Grouped EXL3 paths: for S <= kMaxVerify (16), require all experts in the layer to share bitrates so
    // S=1 serial decode and S=2..16 DSpark verify never diverge on mixed-bitrate EXL3 layers (#174).
    bool same_bits = is_layer_exl3 && grouped_moe_ && !experts.empty();
    if (same_bits && S <= kMaxVerify) {
        for (size_t e = 1; same_bits && e < y.exl3_meta.size(); ++e)
            same_bits = y.exl3_meta[e].bits2 == y.exl3_meta[0].bits2;
    } else {
        for (size_t i = 1; same_bits && i < experts.size(); ++i)
            same_bits = y.exl3_meta[(size_t)experts[i]].bits2 == y.exl3_meta[(size_t)experts[0]].bits2;
    }
    const Dsv41MoePathKind moe_path = dsv41_pick_moe_path(S, same_bits, grouped_prefill_);
    const bool grouped = (moe_path == Dsv41MoePathKind::GroupedDecode);
    // S > 16: the per-expert path's tiles, grouped by kernel family into blocks of pairs (Dec pairs first in a block).
    Dsv41MoePlan& pplan = moe_plan_;
    bool grouped_pre = false;
    if (moe_path == Dsv41MoePathKind::GroupedPrefill) {
        const auto& b2 = y.exl3_meta[(size_t)experts[0]].bits2;
        const int bits[3] = {b2[0], b2[1], b2[2]};
        const int plan_hit_prefix = prefill_stream_layer ? (int)prefill_hit_prefix : 0;
        grouped_pre = dsv41_moe_plan(first, wave_max, H, I, bits, exl3_path_cfg(), kGroupedPrefillLimits, pplan,
                                     plan_hit_prefix) &&
                      (pplan.max_items == 0 || k_exl3_dp_gemm_i8_grp_ != nullptr);
    }
    if (grouped_pre) {
        // New pair numbering: pair tokens and weights move with their pair, the combine order follows the pair ids.
        permute32(h_moe_tok_, pplan.perm);
        permutef(h_moe_pw_, pplan.perm);
        for (int i = 0; i < P; ++i) {
            const int v = h_moe_ord_[i];
            if (v < P_local) h_moe_ord_[i] = pplan.perm[(size_t)v];
        }
    }

    // Optional portable CPU-in-RAM EXL3 offload (XE_DSV41_CPU_COLD=1..8): peel off an optimal subset of
    // RAM-resident experts onto host AVX2 workers overlapped with GPU VRAM-hit compute + remaining BCS transfers.
    cpu_cold_tasks_.clear();
    struct DsCpuColdGuard {
        Exl3CpuColdMoePool* p = nullptr;
        ~DsCpuColdGuard() { if (p) p->drain_noexcept(); }
    } cpu_cold_guard;
    int P_gpu = P_local;
    if (grouped && cpu_cold_eligible && !cold_save_live_ && experts.size() <= (size_t)wave_max) {
        int n_vram = 0, n_ram = 0, n_nvme = 0;
        for (int e : experts) {
            const int key = ep_layer_key(y, e);
            if (ep.vram_idx->lookup(key) >= 0) ++n_vram;
            else if (ep.host_idx->lookup(key) >= 0) ++n_ram;
            else ++n_nvme;
        }
        if (n_ram > 0) {
            const double bcs_ms_est = ((double)ep.slot_bytes / (1024.0 * 1024.0 * 1024.0)) / 12.0 * 1000.0;
            const double vram_ms_est = (double)n_vram * 0.035 + (double)n_nvme * 2.2;
            const int want_cpu = exl3_cpu_cold_pick_count(
                n_ram, cpu_cold_max_, cpu_cold_ms_est_, bcs_ms_est, vram_ms_est);
            if (want_cpu > 0) {
                std::vector<int> gpu_e;
                std::vector<int> gpu_f;
                gpu_e.reserve(experts.size());
                gpu_f.reserve(experts.size());
                const uint64_t pin_ep = epoch_ + 1;   // matches ensure_resident()'s upcoming epoch
                for (size_t i = 0; i < experts.size(); ++i) {
                    const int e = experts[i];
                    const int key = ep_layer_key(y, e);
                    const int hs = (ep.vram_idx->lookup(key) < 0) ? ep.host_idx->lookup(key) : -1;
                    const int a = first[i], b = first[i + 1], nr = b - a;
                    const auto& em_e = y.exl3_meta[(size_t)e];
                    const bool ok = hs >= 0 && (int)cpu_cold_tasks_.size() < want_cpu &&
                                    nr >= 1 && nr <= kExl3CpuColdMaxRowsPerExpert &&
                                    exl3_cpu_cold_bits2_supported(em_e.bits2[0]) &&
                                    exl3_cpu_cold_bits2_supported(em_e.bits2[1]) &&
                                    exl3_cpu_cold_bits2_supported(em_e.bits2[2]);
                    if (ok) {
                        Exl3CpuColdTask t{};
                        t.slot = ep.host_chunks[(size_t)hs / 256] + (size_t)(hs % 256) * ep.slot_bytes;
                        for (size_t q = 0; q < 9; ++q) t.off[q] = (uint64_t)em_e.off[q];
                        t.bits2 = {em_e.bits2[0], em_e.bits2[1], em_e.bits2[2]};
                        t.n_rows = nr;
                        for (int r = 0; r < nr; ++r) {
                            t.rows[(size_t)r] = h_moe_tok_[a + r];
                            t.weights[(size_t)r] = h_moe_pw_[a + r];
                        }
                        cpu_cold_tasks_.push_back(t);
                        ep.host_idx->pin(hs, pin_ep);
                        ep.host_idx->touch(hs);
                        if (phase == DsExecPhase::Decode) ep.vram_idx->note_hit(key, ep.dec.pol.decay);
                        ++tc_.host_hit;
                        ++tc_.host_stream;
                    } else {
                        gpu_e.push_back(e);
                        gpu_f.push_back((int)i);
                    }
                }
                if (!cpu_cold_tasks_.empty()) {
                    std::memset(h_cpu_acc_, 0, (size_t)S * (size_t)H * 4u);
                    cpu_cold_pool_->submit_async(h_x_cpu_, S, cpu_cold_tasks_.data(), (int)cpu_cold_tasks_.size(),
                                                 c.swiglu_limit, h_cpu_acc_);
                    cpu_cold_guard.p = cpu_cold_pool_.get();
                    // Compact GPU experts/pairs and redirect CPU-handled combine slots to sentinel row P_gpu.
                    std::vector<int32_t> old_to_new((size_t)P_local, -1);
                    std::vector<int> nfirst;
                    nfirst.reserve(gpu_e.size() + 1);
                    std::vector<int32_t> ntok;
                    std::vector<float> npw;
                    ntok.reserve((size_t)P_local);
                    npw.reserve((size_t)P_local);
                    int np = 0;
                    for (const int oi : gpu_f) {
                        nfirst.push_back(np);
                        for (int p = first[(size_t)oi]; p < first[(size_t)oi + 1]; ++p) {
                            old_to_new[(size_t)p] = np++;
                            ntok.push_back(h_moe_tok_[p]);
                            npw.push_back(h_moe_pw_[p]);
                        }
                    }
                    nfirst.push_back(np);
                    P_gpu = np;
                    for (int p = 0; p < P_gpu; ++p) {
                        h_moe_tok_[p] = ntok[(size_t)p];
                        h_moe_pw_[p] = npw[(size_t)p];
                    }
                    for (int p = P_gpu; p < P; ++p) {
                        h_moe_tok_[p] = 0;
                        h_moe_pw_[p] = 0.0f;
                    }
                    for (int i = 0; i < P; ++i) {
                        const int v = h_moe_ord_[i];
                        if (v < P_local && old_to_new[(size_t)v] >= 0) h_moe_ord_[i] = old_to_new[(size_t)v];
                        else h_moe_ord_[i] = P_gpu;
                    }
                    experts = std::move(gpu_e);
                    first = std::move(nfirst);
                }
            }
        }
    }
    const bool use_cpu_cold = !cpu_cold_tasks_.empty();

    // Grouped decode / verify / draft: partition into up to 3 disjoint ascending waves [VRAM hits | RAM hits | Cold NVMe].
    // Pairs are renumbered (each part in ascending expert order) and h_moe_ord_ remaps every pair back so dsv41_moe_combine
    // sums every token's top-k experts in exact ascending expert order (100% bit-exact ndiff = 0).
    // When XE_DSV41_PRE_COLD=1 (default) and cold_e is non-empty, submit cold O_DIRECT io_uring SQEs non-blocking BEFORE
    // Wave 0 (VRAM hits) and Wave 1 (RAM hits BCS H2D + compute) so NVMe DMA overlaps both waves completely!
    size_t wave_ends[3] = {0, 0, 0};
    int n_split_waves = 0;
    int cold_wave_idx = -1;
    pre_cold_.submitted = false;
#ifdef DSV41_HAVE_LINUX_IO_URING
    struct PreColdGuard {
        Dsv41IoUring* ring = nullptr;
        PreColdState* st = nullptr;
        ~PreColdGuard() {
            if (st && st->submitted && ring) {
                ring->drain_async_noexcept(st->batch);
                st->submitted = false;
            }
        }
    } pre_cold_guard;
#endif
    if (grouped && ep.vram_idx && experts.size() <= (size_t)wave_max) {
        std::vector<int>& hit_e = moe_hit_e_;
        std::vector<int>& ram_e = moe_ram_e_;
        std::vector<int>& cold_e = moe_cold_e_;
        std::vector<int>& hit_f = moe_hit_f_;
        std::vector<int>& ram_f = moe_ram_f_;
        std::vector<int>& cold_f = moe_cold_f_;
        hit_e.clear(); ram_e.clear(); cold_e.clear();
        hit_f.clear(); ram_f.clear(); cold_f.clear();
        for (size_t i = 0; i < experts.size(); ++i) {
            const int key = ep_layer_key(y, experts[i]);
            if (ep.vram_idx->lookup(key) >= 0) {
                hit_e.push_back(experts[i]);
                hit_f.push_back((int)i);
            } else if (pre_cold_io_ && ep.host_idx && ep.host_idx->lookup(key) >= 0) {
                ram_e.push_back(experts[i]);
                ram_f.push_back((int)i);
            } else {
                cold_e.push_back(experts[i]);
                cold_f.push_back((int)i);
            }
        }
        const int non_empty = (!hit_e.empty() ? 1 : 0) + (!ram_e.empty() ? 1 : 0) + (!cold_e.empty() ? 1 : 0);
        if (non_empty >= 2) {
            std::vector<int32_t>& perm = moe_split_perm_;
            perm.resize((size_t)P_gpu);
            std::vector<int>& nfirst = moe_nfirst_;
            nfirst.clear();
            nfirst.reserve(experts.size() + 1);
            int np = 0;
            for (const auto* part : {&hit_f, &ram_f, &cold_f}) {
                for (const int i : *part) {
                    nfirst.push_back(np);
                    for (int p = first[(size_t)i]; p < first[(size_t)i + 1]; ++p) perm[(size_t)p] = np++;
                }
            }
            nfirst.push_back(P_gpu);
            // Permute only the P_gpu active pairs (sentinel slots >= P_gpu stay at P_gpu).
            moe_perm32_.resize((size_t)P_gpu);
            for (int p = 0; p < P_gpu; ++p) moe_perm32_[(size_t)perm[(size_t)p]] = h_moe_tok_[p];
            std::copy(moe_perm32_.begin(), moe_perm32_.end(), h_moe_tok_);
            moe_permf_.resize((size_t)P_gpu);
            for (int p = 0; p < P_gpu; ++p) moe_permf_[(size_t)perm[(size_t)p]] = h_moe_pw_[p];
            std::copy(moe_permf_.begin(), moe_permf_.end(), h_moe_pw_);
            for (int i = 0; i < P; ++i) {
                const int v = h_moe_ord_[i];
                if (v < P_gpu) h_moe_ord_[i] = perm[(size_t)v];
            }
            experts.clear();
            if (!hit_e.empty()) {
                experts.insert(experts.end(), hit_e.begin(), hit_e.end());
                wave_ends[n_split_waves++] = experts.size();
            }
            if (!ram_e.empty()) {
                experts.insert(experts.end(), ram_e.begin(), ram_e.end());
                wave_ends[n_split_waves++] = experts.size();
            }
            if (!cold_e.empty()) {
                cold_wave_idx = n_split_waves;
                experts.insert(experts.end(), cold_e.begin(), cold_e.end());
                wave_ends[n_split_waves++] = experts.size();
            }
            first = nfirst;
        } else if (!cold_e.empty()) {
            cold_wave_idx = 0;
            wave_ends[n_split_waves++] = experts.size();
        }
#ifdef DSV41_HAVE_LINUX_IO_URING
        const bool can_pre_cold =
            pre_cold_io_ && cold_wave_idx >= 0 && !cold_e.empty() && cold_e.size() <= kChunkExperts &&
            use_bcs_ && !prof_ && !use_cpu_cold && ep.fmt == Layer::ExpertFmt::Exl3 &&
            phase != DsExecPhase::Prefill && (cold_uring_ && !cold_uring_failed_) &&
            !(dec_lookahead_ && prefetcher_ && lookahead_layer_active(y.layer_id));
        if (can_pre_cold) {
            bool all_contig = true;
            for (int e : cold_e) {
                if (!y.exl3_meta[(size_t)e].contiguous) { all_contig = false; break; }
            }
            if (all_contig) {
                ensure_cold_ring();
                if (cold_ring_ && cold_ring_->valid()) {
                    pre_cold_.entries.clear();
                    pre_cold_.task_entry.clear();
                    pre_cold_.batch.reset();
                    size_t host_pos = kMoeIoAlign;
                    size_t dev_pos = 0;
                    for (int e : cold_e) {
                        const auto& em = y.exl3_meta[(size_t)e];
                        PreColdEntry pe{};
                        pe.expert = e;
                        pe.raw_bytes = em.ext_bytes;
                        pe.part_off = em.raw_off;
                        const size_t skew = (shard_fd_dir_[em.ext_file_idx] >= 0)
                            ? (size_t)(em.ext_file_off & (uint64_t)(kMoeIoAlign - 1)) : 0;
                        pe.host_aligned_off = host_pos;
                        pe.host_off = host_pos + skew;
                        pe.dev_off = dev_pos;
                        host_pos = moe_align_up(host_pos + skew + pe.raw_bytes + kMoeIoAlign);
                        dev_pos = moe_align_up(dev_pos + pe.raw_bytes, 256);
                        pre_cold_.entries.push_back(pe);
                    }
                    pre_cold_.host_bytes = host_pos;
                    pre_cold_.dev_bytes = dev_pos;
                    const size_t need_host = std::max(host_pos, kMoeIoAlign + kChunkExperts * moe_align_up(ep.slot_bytes + 2 * kMoeIoAlign));
                    ensure_exl3_host_stage(0, need_host);
                    if (h_exl3_stage_imported_[0]) {
                        const size_t want = (dev_pos + 63) / 64;
                        const size_t s = std::clamp<size_t>((want + kMoeIoAlign - 1) / kMoeIoAlign * kMoeIoAlign,
                                                            kDsDecStripeMin, (size_t)(1ull << 20));
                        const size_t stripe = dec_stripe_fixed_ != 0 ? dec_stripe_fixed_ : s;
                        std::vector<MoePreadPool::Job> ejobs;
                        for (size_t ei = 0; ei < pre_cold_.entries.size(); ++ei) {
                            auto& pe = pre_cold_.entries[ei];
                            const auto& em = y.exl3_meta[(size_t)pe.expert];
                            ejobs.clear();
                            ds_stripe_extent_jobs(shard_fd_dir_[em.ext_file_idx], shard_fd_buf_[em.ext_file_idx],
                                                  em.ext_file_off, em.ext_bytes, stripe, /*zero_bounce=*/true,
                                                  h_exl3_stage_[0] + pe.host_aligned_off,
                                                  h_exl3_stage_[0] + pe.host_off, ejobs);
                            pe.rem_tasks = ejobs.size();
                            for (const auto& j : ejobs) {
                                Dsv41ReadTask t;
                                t.fd = j.fd;
                                t.fd_buf = (j.direct && j.skew != 0) ? -1 : j.fd_buf;
                                t.direct = j.direct;
                                t.align = kMoeIoAlign;
                                t.off = j.off;
                                t.len = j.len;
                                t.need = j.need;
                                t.dst = j.dst;
                                t.drop_cache = false;
                                pre_cold_.batch.tasks.push_back(t);
                                pre_cold_.task_entry.push_back(ei);
                            }
                        }
                        if (!pre_cold_.batch.tasks.empty() && cold_ring_->submit_async(pre_cold_.batch)) {
                            pre_cold_.submitted = true;
                            pre_cold_.t_submit = std::chrono::steady_clock::now();
                            pre_cold_guard.ring = cold_ring_.get();
                            pre_cold_guard.st = &pre_cold_;
                        }
                    }
                }
            }
        }
#endif
    }

    if (ep_layer) {
        // Pairs past P_local are never read, but keep the async H2D of the full table initialized.
        for (int i = P_local; i < P; ++i) {
            h_moe_tok_[i] = 0;
            h_moe_pid_[i] = 0;
            h_moe_pw_[i] = 0.0f;
        }
    }
    void* d_tok = (!is_layer_exl3 || S > 1 || grouped) ? (host_meta ? static_cast<void*>(h_moe_tok_) : buf("moe_tok", (size_t)P * 4)) : nullptr;
    void* d_pid = !is_layer_exl3 ? (host_meta ? static_cast<void*>(h_moe_pid_) : buf("moe_pid", (size_t)P * 4)) : nullptr;
    void* d_pw = host_meta ? static_cast<void*>(h_moe_pw_) : buf("moe_pw", (size_t)P * 4);
    void* d_ord = (!is_layer_exl3 || grouped || grouped_pre) ? (host_meta ? static_cast<void*>(h_moe_ord_) : buf("moe_ord", (size_t)P * 4)) : nullptr;
    // Persistent pinned host buffers -> safe async H2D (or direct Host-USM pointer when host_meta is active).
    if (!host_meta) {
        if (d_tok) rt_->h2d(d_tok, h_moe_tok_, (size_t)P * 4);
        if (d_pid) rt_->h2d(d_pid, h_moe_pid_, (size_t)P * 4);
        rt_->h2d(d_pw, h_moe_pw_, (size_t)P * 4);
        if (d_ord) rt_->h2d(d_ord, h_moe_ord_, (size_t)P * 4);
    }

    if (prof_) prof_acc_.group += pms(tg0);
    std::vector<int>& slots = moe_slots_;

    if (grouped) {
        // All experts of a wave in 4 launches, then one combine: rotate x for w1/w3, decode w1/w3, fused SwiGLU + rotation for w2,
        // decode w2. Pairs are contiguous per expert, so each expert is one group of 1..S rows. The decode kernels run the
        // dense decode body unchanged and dsv41_moe_combine sums each token in ascending expert order from 0, so every
        // output equals the per-expert path below bit for bit, independent of how many tokens share an expert.
        void* yp = buf("moe_yp", (size_t)(P + 1) * H * 2);
        if (!experts.empty()) {
            const auto& em = y.exl3_meta[(size_t)experts[0]];
            auto dec_kernel = [&](int bits2) {
                const int idx = exl3_bits2_index(bits2);
                const ze_kernel_handle_t kd = bits2 == 2 ? k_exl3_moe_dec_slab_b2_ : (bits2 == 3 ? k_exl3_moe_dec_slab_b3_ : (idx >= 0 ? k_exl3_moe_dec_slab_[(size_t)idx] : nullptr));
                if (kd == nullptr) throw std::runtime_error("Fail-closed: no grouped EXL3 MoE kernel for bits2=" + std::to_string(bits2));
                return kd;
            };
            const uint64_t sb = ep.slot_bytes;
            auto off = [&](int part) { return (uint64_t)em.off[(size_t)part]; };
            void* a_g = buf("moe_a_g", (size_t)P * H * 2);
            void* a_u = buf("moe_a_u", (size_t)P * H * 2);
            void* gp = buf("moe_gp", (size_t)P * I * 2);
            void* up = buf("moe_up", (size_t)P * I * 2);
            void* a_d = buf("moe_a_d", (size_t)P * I * 2);
            int32_t* h_slot = h_moe_grp_;
            int32_t* h_grp = h_moe_grp_ + P;
            void* d_slot = host_meta ? static_cast<void*>(h_slot) : buf("moe_pslot", (size_t)P * 4);
            void* d_grp = host_meta ? static_cast<void*>(h_grp) : buf("moe_grp", (size_t)P * 3 * 4);
            int split_wi = 0;
            for (size_t w0 = 0; w0 < experts.size();) {
                const size_t w1 = (n_split_waves > 0 && split_wi < n_split_waves)
                                      ? wave_ends[split_wi]
                                      : std::min(experts.size(), w0 + (size_t)wave_max);
                std::vector<int>& wave = moe_wave_;
                wave.assign(experts.begin() + (long)w0, experts.begin() + (long)w1);
                const auto tr0 = pclock::now();
                // Subsequent waves of a split keep wave 0's epoch pins, so no CCS drain is needed.
                const bool split_tail = n_split_waves > 0 && split_wi > 0;
                PreColdState* wave_pre = (split_wi == cold_wave_idx && pre_cold_.submitted) ? &pre_cold_ : nullptr;
                ensure_resident(y, wave, slots, phase, /*sync_wave=*/w0 > 0 && !split_tail, {}, /*new_epoch=*/!split_tail,
                                -1, wave_pre);
                ++split_wi;
                ++tc_.waves;
                if (prof_) {
                    if (use_bcs_) rt_->sync_bcs();
                    rt_->sync();
                    prof_acc_.resid += pms(tr0);
                }
                const auto tc0w = pclock::now();
                const int pa = first[w0], np = first[w1] - pa, ng = (int)wave.size();
                // Each wave owns disjoint pair and group ranges of the pinned tables: no host write races an earlier H2D.
                for (int i = 0; i < ng; ++i) {
                    const int a = first[w0 + (size_t)i], b = first[w0 + (size_t)i + 1];
                    int32_t* g = h_grp + 3 * (w0 + (size_t)i);
                    g[0] = slots[(size_t)i]; g[1] = a; g[2] = b - a;
                    for (int p = a; p < b; ++p) h_slot[p] = slots[(size_t)i];
                }
                void* d_slot_w = (uint8_t*)d_slot + (size_t)pa * 4;
                void* d_grp_w = (uint8_t*)d_grp + 3 * w0 * 4;
                if (!host_meta) {
                    rt_->h2d(d_slot_w, h_slot + pa, (size_t)np * 4);
                    rt_->h2d(d_grp_w, h_grp + 3 * w0, (size_t)ng * 3 * 4);
                }
                void* a_g_w = (uint8_t*)a_g + (size_t)pa * H * 2;
                void* a_u_w = (uint8_t*)a_u + (size_t)pa * H * 2;
                const size_t routed_begin = rt_->ts_cursor_;
                rt_->launch(k_exl3_moe_rot_slab_, (uint32_t)(H / 128), (uint32_t)np, 2u, 16u, 1u, 1u,
                            x, (uint8_t*)d_tok + (size_t)pa * 4, d_slot_w, ep.slab, a_g_w, a_u_w, sb, off(1), off(4), np, H);
                if (em.bits2[0] == em.bits2[1]) {
                    rt_->launch(dec_kernel(em.bits2[0]), (uint32_t)((I + 127) / 128), (uint32_t)ng, 2u, 512u, 1u, 1u,
                                a_g, a_u, ep.slab, d_grp_w, gp, up, sb, off(0), off(2), off(3), off(5), I, H, 1);
                } else {
                    rt_->launch(dec_kernel(em.bits2[0]), (uint32_t)((I + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                                a_g, a_g, ep.slab, d_grp_w, gp, gp, sb, off(0), off(2), off(0), off(2), I, H, 1);
                    rt_->launch(dec_kernel(em.bits2[1]), (uint32_t)((I + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                                a_u, a_u, ep.slab, d_grp_w, up, up, sb, off(3), off(5), off(3), off(5), I, H, 1);
                }
                void* a_d_w = (uint8_t*)a_d + (size_t)pa * I * 2;
                const size_t down_begin = rt_->ts_cursor_;
                rt_->launch(K("dsv41_moe_swiglu_rot_slab"), (uint32_t)(I / 128), (uint32_t)np, 1u, 16u, 1u, 1u,
                            (uint8_t*)gp + (size_t)pa * I * 2, (uint8_t*)up + (size_t)pa * I * 2, (uint8_t*)d_pw + (size_t)pa * 4,
                            d_slot_w, ep.slab, a_d_w, sb, off(7), np, I, c.swiglu_limit, 1);
                rt_->launch(dec_kernel(em.bits2[2]), (uint32_t)((H + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                            a_d, a_d, ep.slab, d_grp_w, yp, yp, sb, off(6), off(8), off(6), off(8), H, I, 1);
                if (S == 1 && rt_->ts_mbu_active()) {
                    const auto prefix = ts_projection_name(y.layer_id, "routed.exl3.");
                    rt_->ts_mbu_.push_back({routed_begin, down_begin, prefix + "gate_up",
                        ng * (exl3_weight_bytes(H, I, em.bits2[0]) + exl3_weight_bytes(H, I, em.bits2[1]))});
                    rt_->ts_mbu_.push_back({down_begin, rt_->ts_cursor_, prefix + "down",
                        ng * exl3_weight_bytes(I, H, em.bits2[2])});
                }
                if (prof_) {
                    rt_->sync();
                    prof_acc_.comp += pms(tc0w);
                }
                w0 = w1;
            }
        }
        if (use_cpu_cold) {
            cpu_cold_pool_->wait(&cpu_cold_stats_);
            cpu_cold_guard.p = nullptr;
            if (cpu_cold_stats_.last_cpu_ms > 0.0 && !cpu_cold_tasks_.empty()) {
                const double sample = cpu_cold_stats_.last_cpu_ms / (double)cpu_cold_tasks_.size();
                cpu_cold_ms_est_ = 0.8 * cpu_cold_ms_est_ + 0.2 * sample;
            }
            void* moe_acc = buf("moe_acc", (size_t)S * (size_t)H * 4);
            if (!experts.empty()) {
                rt_->memset_zero((uint8_t*)yp + (size_t)P_gpu * (size_t)H * 2, (size_t)H * 2);
                rt_->launch(K("dsv41_moe_combine_f32"), (uint32_t)(H / 256), (uint32_t)S, 1u, 256u, 1u, 1u,
                            yp, d_ord, moe_acc, H, k);
            } else {
                rt_->memset_zero(moe_acc, (size_t)S * (size_t)H * 4);
            }
            const int n_elems = S * H;
            rt_->h2d(d_cpu_acc_, h_cpu_acc_, (size_t)n_elems * 4u);
            const uint32_t gx = (uint32_t)(((size_t)(n_elems >> 2) + 255u) / 256u);
            rt_->launch(K("dsv41_ep2_reduce_f32"), gx, 1u, 1u, 256u, 1u, 1u, moe_acc, d_cpu_acc_, n_elems, 0);
            if (ep_layer) ep_allreduce_routed(moe_acc, S);
            rt_->launch(K("dsv41_moe_finish_bf16"), (uint32_t)((H + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u,
                        moe_acc, ys, out, S, H);
        } else if (ep_layer) {
            // Local routed partial in FP32, pair AllReduce (exact rank order), then shared expert added once.
            rt_->memset_zero((uint8_t*)yp + (size_t)P_gpu * (size_t)H * 2, (size_t)H * 2);
            void* moe_acc = buf("moe_acc", (size_t)S * (size_t)H * 4);
            rt_->launch(K("dsv41_moe_combine_f32"), (uint32_t)(H / 256), (uint32_t)S, 1u, 256u, 1u, 1u, yp, d_ord, moe_acc, H, k);
            ep_allreduce_routed(moe_acc, S);
            rt_->launch(K("dsv41_moe_finish_bf16"), (uint32_t)((H + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u,
                        moe_acc, ys, out, S, H);
        } else {
            rt_->launch(K("dsv41_moe_combine"), (uint32_t)(H / 16), (uint32_t)S, 1u, 16u, 1u, 1u, yp, d_ord, ys, out, H, k);
        }
        if (trace_fd_ >= 0) trace_moe(y, l_dbg >= 0 ? l_dbg : 64 + (int)(&y - dspark_.layers.data()), S, k, phase, tc0,
                                      pred_ids.empty() ? nullptr : pred_ids.data(), kPredK);
        return;
    }

    if (is_layer_exl3) {
        // Bounded per-expert scratch + in-order FP32 accumulator (cuts 4K MoE scratch from 810 MiB -> ~90 MiB,
        // 8K from 1.62 GiB -> ~175 MiB, while preserving bit-exact ascending-expert FP32 summation order!).
        constexpr int kExpertRowTile = kDsv41MoeRowTile;
        const int tile_cap = std::max(1, std::min(max_ne, kExpertRowTile));
        void* moe_acc = buf("moe_acc", (size_t)S * (size_t)H * 4);
        rt_->memset_zero(moe_acc, (size_t)S * (size_t)H * 4);
        if (grouped_pre) {
            moe_exl3_grouped_prefill(y, x, S, k, phase, experts, pplan, wave_max, d_tok, d_pw, d_ord, moe_acc,
                                     prefill_stream_layer ? prefill_hit_prefix : 0u, ping_pong_prefill);
            if (ep_layer) ep_allreduce_routed(moe_acc, S);
            rt_->launch(K("dsv41_moe_finish_bf16"), (uint32_t)((H + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u,
                        moe_acc, ys, out, S, H);
            if (trace_fd_ >= 0) trace_moe(y, l_dbg >= 0 ? l_dbg : 64 + (int)(&y - dspark_.layers.data()), S, k, phase, tc0,
                                          pred_ids.empty() ? nullptr : pred_ids.data(), kPredK);
            return;
        }
        void* d_x_gather = (S > 1 && max_ne > 1) ? buf("moe_exl3_x", (size_t)tile_cap * (size_t)H * 2) : nullptr;
        void* gp_e = buf("moe_gp_e", (size_t)tile_cap * (size_t)I * 2);
        void* up_e = buf("moe_up_e", (size_t)tile_cap * (size_t)I * 2);
        void* hp_e = buf("moe_hp_e", (size_t)tile_cap * (size_t)I * 2);
        void* yp_e = buf("moe_yp_e", (size_t)tile_cap * (size_t)H * 2);
        ze_kernel_handle_t k_swiglu = K("dsv41_swiglu");
        ze_kernel_handle_t k_accum = K("dsv41_moe_accum_bf16");
        ze_kernel_handle_t k_gather = K("dsv41_gather_rows_bf16");
        const int single_tok = (S == 1) ? 1 : 0;

        for (size_t w0 = 0; w0 < experts.size(); w0 += (size_t)wave_max) {
            const size_t w1 = std::min(experts.size(), w0 + (size_t)wave_max);
            std::vector<int>& wave = moe_wave_;
            wave.assign(experts.begin() + (long)w0, experts.begin() + (long)w1);
            const auto tr0 = pclock::now();
            ensure_resident(y, wave, slots, phase, /*sync_wave=*/w0 > 0);
            if (prof_) {
                if (use_bcs_) rt_->sync_bcs();
                rt_->sync();
                prof_acc_.resid += pms(tr0);
            }
            const auto tc0w = pclock::now();
            ++tc_.waves;
            for (size_t i = 0; i < wave.size(); ++i) {
                const int e = wave[i];
                const int a = first[w0 + i], b = first[w0 + i + 1], ne = b - a;
                const auto& em = y.exl3_meta[(size_t)e];
                uint8_t* base = (uint8_t*)ep.slab + (size_t)slots[i] * ep.slot_bytes;
                for (int t0 = 0; t0 < ne; t0 += tile_cap) {
                    const int nt = std::min(tile_cap, ne - t0);
                    const int pa_t = a + t0;
                    const void* x_in = x;
                    if (S > 1) {
                        if (nt == 1) {
                            x_in = (const uint8_t*)x + (size_t)h_moe_tok_[pa_t] * (size_t)H * 2;
                        } else {
                            rt_->launch(k_gather, (uint32_t)((H + 255) / 256), (uint32_t)nt, 1u, 256u, 1u, 1u,
                                        x, (uint8_t*)d_tok + (size_t)pa_t * 4, d_x_gather, nt, H);
                            x_in = d_x_gather;
                        }
                    }
                    exl3_linear_raw(x_in, base + em.off[0], base + em.off[1], base + em.off[2], gp_e, nt, I, H, em.bits2[0], false);
                    exl3_linear_raw(x_in, base + em.off[3], base + em.off[4], base + em.off[5], up_e, nt, I, H, em.bits2[1], false);
                    rt_->launch(k_swiglu, (uint32_t)((I + 15) / 16), (uint32_t)nt, 1u, 16u, 1u, 1u,
                                gp_e, up_e, (uint8_t*)d_pw + (size_t)pa_t * 4, hp_e, I, c.swiglu_limit, 1);
                    exl3_linear_raw(hp_e, base + em.off[6], base + em.off[7], base + em.off[8], yp_e, nt, H, I, em.bits2[2], false);
                    void* tok_ptr = single_tok ? d_pw : (void*)((uint8_t*)d_tok + (size_t)pa_t * 4);
                    rt_->launch(k_accum, (uint32_t)((H + 15) / 16), (uint32_t)nt, 1u, 16u, 1u, 1u,
                                yp_e, tok_ptr, moe_acc, nt, H, single_tok);
                }
            }
            if (prof_) {
                rt_->sync();
                prof_acc_.comp += pms(tc0w);
            }
        }
        if (ep_layer) ep_allreduce_routed(moe_acc, S);
        rt_->launch(K("dsv41_moe_finish_bf16"), (uint32_t)((H + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u,
                    moe_acc, ys, out, S, H);
        if (trace_fd_ >= 0) trace_moe(y, l_dbg >= 0 ? l_dbg : 64 + (int)(&y - dspark_.layers.data()), S, k, phase, tc0,
                                      pred_ids.empty() ? nullptr : pred_ids.data(), kPredK);
        return;
    }

    // Non-EXL3 (FP4 / XeBit3)
    void* gp = buf("moe_gp", (size_t)P * I * 2);
    void* up = buf("moe_up", (size_t)P * I * 2);
    void* hp = buf("moe_hp", (size_t)P * I * 2);
    void* hq = buf("moe_hq", (size_t)P * I);
    void* hsc = buf("moe_hs", (size_t)P * I / 32);
    void* yp = buf("moe_yp", (size_t)(P + (ep_layer ? 1 : 0)) * H * 2);
    void* xr = nullptr;
    void* hr = nullptr;
    if (is_layer_x3) {
        void* xd = buf("moe_xd", (size_t)S * H * 2);
        rt_->d2d(xd, x, (size_t)S * H * 2);
        act_qdq(xd, S, H);
        xr = buf("moe_xr", (size_t)S * H * 4);
        rt_->launch(K("dsv41_hadamard128"), (uint32_t)(H / 128), (uint32_t)S, 1, 16, 1, 1, xd, signs_H_, xr, H, H);
        hr = buf("moe_hr", (size_t)P * I * 4);
    }
    auto off = [&](int part) { return (uint64_t)ep.part_off[(size_t)part]; };
    const int has_bc = x3_bc_ ? 1 : 0;
    for (size_t w0 = 0; w0 < experts.size(); w0 += (size_t)wave_max) {
        const size_t w1 = std::min(experts.size(), w0 + (size_t)wave_max);
        std::vector<int>& wave = moe_wave_;
        wave.assign(experts.begin() + (long)w0, experts.begin() + (long)w1);
        ensure_resident(y, wave, slots, phase, /*sync_wave=*/w0 > 0);
        ++tc_.waves;
        const int pa = first[w0], pb = first[w1], np = pb - pa;
        const uint64_t sb = ep.slot_bytes;
        void* hpa = (uint8_t*)hp + (size_t)pa * I * 2;
        // Reuse the pinned group buffer as the tile table: the first layer of a call is drained by its router wait,
        // and a later wave of the same layer syncs once before rewriting it.
        int32_t* htiles = h_moe_grp_;
        int nt = 0;
        for (size_t i = 0; i < wave.size(); ++i) {
            const int a = first[w0 + i], b = first[w0 + i + 1];
            for (int p = a; p < b; p += 8) {
                htiles[3 * nt] = slots[i];
                htiles[3 * nt + 1] = p;
                htiles[3 * nt + 2] = std::min(8, b - p);
                ++nt;
            }
        }
        if (w0 > 0) rt_->sync();   // the previous wave may still be reading the pinned tile table
        void* d_tiles = buf("moe_tiles", (size_t)nt * 3 * 4);
        rt_->h2d(d_tiles, htiles, (size_t)nt * 3 * 4);
        if (!is_layer_x3) {
            rt_->launch(K("dsv41_moe_fp4_linear"), (uint32_t)I, (uint32_t)nt, 1, 16, 1, 1, xq, xs, ep.slab, d_tiles, d_tok, gp, I, H, sb, off(0), off(1));
            rt_->launch(K("dsv41_moe_fp4_linear"), (uint32_t)I, (uint32_t)nt, 1, 16, 1, 1, xq, xs, ep.slab, d_tiles, d_tok, up, I, H, sb, off(2), off(3));
        } else {
            const uint32_t gx = (uint32_t)((I + 15) / 16);
            rt_->launch(K("dsv41_moe_x3_linear"), gx, (uint32_t)nt, 1, 16, 1, 1, xr, ep.slab, d_tiles, d_tok, gp, I, H, sb, off(0), off(1), off(2), off(3), has_bc);
            rt_->launch(K("dsv41_moe_x3_linear"), gx, (uint32_t)nt, 1, 16, 1, 1, xr, ep.slab, d_tiles, d_tok, up, I, H, sb, off(4), off(5), off(6), off(7), has_bc);
        }
        rt_->launch(K("dsv41_swiglu"), (uint32_t)((I + 15) / 16), (uint32_t)np, 1, 16, 1, 1, (uint8_t*)gp + (size_t)pa * I * 2,
                   (uint8_t*)up + (size_t)pa * I * 2, (uint8_t*)d_pw + (size_t)pa * 4, hpa, I, c.swiglu_limit, 1);
        if (!is_layer_x3) {
            act_quant(hpa, (uint8_t*)hq + (size_t)pa * I, (uint8_t*)hsc + (size_t)pa * I / 32, np, I);
            rt_->launch(K("dsv41_moe_fp4_linear"), (uint32_t)H, (uint32_t)nt, 1, 16, 1, 1, hq, hsc, ep.slab, d_tiles, d_pid, yp, H, I, sb, off(4), off(5));
        } else {
            act_qdq(hpa, np, I);
            rt_->launch(K("dsv41_hadamard128"), (uint32_t)(I / 128), (uint32_t)np, 1, 16, 1, 1, hpa, signs_I_, (uint8_t*)hr + (size_t)pa * I * 4, I, I);
            rt_->launch(K("dsv41_moe_x3_linear"), (uint32_t)((H + 15) / 16), (uint32_t)nt, 1, 16, 1, 1, hr, ep.slab, d_tiles, d_pid, yp, H, I, sb,
                        off(8), off(9), off(10), off(11), has_bc);
        }
    }
    if (ep_layer) {
        rt_->memset_zero((uint8_t*)yp + (size_t)P_local * (size_t)H * 2, (size_t)H * 2);
        void* moe_acc = buf("moe_acc", (size_t)S * (size_t)H * 4);
        rt_->launch(K("dsv41_moe_combine_f32"), (uint32_t)(H / 256), (uint32_t)S, 1u, 256u, 1u, 1u, yp, d_ord, moe_acc, H, k);
        ep_allreduce_routed(moe_acc, S);
        rt_->launch(K("dsv41_moe_finish_bf16"), (uint32_t)((H + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u,
                    moe_acc, ys, out, S, H);
    } else {
        rt_->launch(K("dsv41_moe_combine"), (uint32_t)(H / 16), (uint32_t)S, 1u, 16u, 1u, 1u, yp, d_ord, ys, out, H, k);
    }
}

// Grouped routed-expert compute for S > 16 rows: residency waves, block tables and the per-block launches of
// src/dsv41_moe_prefill.hpp. moe_acc ends equal to the per-expert path's accumulator bit for bit. Scratch is bounded by
// kGroupedPrefillLimits, not by S (dsv41_moe_scratch_sizes: about 190 MiB at H = 5120, I = 2304).
void DeepseekV41Model::moe_exl3_grouped_prefill(Layer& y, const void* x, int S, int k, DsExecPhase phase,
                                                const std::vector<int>& experts, const Dsv41MoePlan& plan, int wave_max,
                                                void* d_tok, void* d_pw, void* d_ord, void* moe_acc,
                                                size_t hit_prefix, bool ping_pong) {
    using pclock = std::chrono::steady_clock;
    auto pms = [](pclock::time_point a) { return std::chrono::duration<double, std::milli>(pclock::now() - a).count(); };
    const int H = cfg_.H, I = cfg_.inter;
    const ExpertPool& ep = expert_pools_[(size_t)y.pool_id];
    const auto& em = y.exl3_meta[(size_t)experts[0]];
    Dsv41ExpertSlab es;
    es.slab = ep.slab;
    es.slot_bytes = ep.slot_bytes;
    for (size_t i = 0; i < es.off.size(); ++i) es.off[i] = (uint64_t)em.off[i];
    for (size_t i = 0; i < es.bits2.size(); ++i) es.bits2[i] = em.bits2[i];
    Dsv41MoePrefillKernels kp;
    kp.actq = k_exl3_moe_actq_slab_;
    kp.rot = k_exl3_moe_rot_slab_;
    kp.dec_b2 = k_exl3_moe_dec_slab_b2_;
    kp.dec_b3 = k_exl3_moe_dec_slab_b3_;
    kp.dec = k_exl3_moe_dec_slab_;
    kp.pre_i8 = k_exl3_moe_pre_i8_slab_;
    kp.strip = k_exl3_dp_strip_i8_slab_;
    kp.gemm = k_exl3_dp_gemm_i8_grp_;
    kp.swiglu = K("dsv41_swiglu");
    {
        static const bool fused_down = []() {
            const char* e = std::getenv("XE_DS_MOE_FUSED_DOWN");
            if (!e || !*e) return false;
            const std::string s(e);
            if (s == "0" || s == "off" || s == "false") return false;
            if (s == "1" || s == "on" || s == "true") return true;
            throw std::runtime_error("Fail-closed: XE_DS_MOE_FUSED_DOWN must be 0 or 1 (got '" + s + "')");
        }();
        if (fused_down) kp.swiglu_rot_actq = try_K("dsv41_moe_swiglu_rot_actq_slab");
    }
    kp.accum = K("dsv41_moe_accum_block_bf16");
    Dsv41MoePrefillBufs b;
    b.sz = dsv41_moe_scratch_sizes(plan, H, I);
    // Allocate at the fixed block maxima so a layer with more pairs per block never regrows (and drains the queue)
    // mid-sweep; ds_scratch_bound_bytes already reserves these maxima.
    Dsv41MoePlan bound;
    bound.max_np = bound.max_q = kGroupedPrefillLimits.max_pairs;
    bound.max_dec = kGroupedPrefillLimits.max_dec_rows;
    const int strip_fit = std::max(1, (int)(kDsv41MoeStripMaxBytes / std::max<size_t>(1u, (size_t)H * (size_t)I)));
    bound.max_items = std::min(kGroupedPrefillLimits.max_strip_items, strip_fit);
    const Dsv41MoeScratchSizes cap = dsv41_moe_scratch_sizes(bound, H, I);
    b.q8 = (uint8_t*)buf("moe_q8y", cap.q8);
    b.sx = (uint8_t*)buf("moe_q8sx", cap.sx);
    b.xh = (uint8_t*)buf("moe_q8xh", cap.xh);
    b.gp = buf("moe_gp", cap.gp);
    b.up = buf("moe_up", cap.up);
    b.a8d = buf("moe_a8d", cap.a8d);
    b.sxd = buf("moe_sxd", cap.sxd);
    b.xhd = buf("moe_xhd", cap.xhd);
    if (plan.max_dec > 0) {
        b.a_g = buf("moe_a_g", cap.a_g);
        b.a_u = buf("moe_a_u", cap.a_u);
        b.a_d = buf("moe_a_d", cap.a_d);
    }
    if (plan.max_items > 0) b.wq = buf("moe_wq", cap.wq);
    Dsv41MoeBlockIo io;
    io.x = x;
    io.d_tok = d_tok;
    io.d_pw = d_pw;
    io.d_ord = d_ord;
    io.acc = moe_acc;
    io.H = H;
    io.I = I;
    io.top_k = k;
    io.swiglu_limit = cfg_.swiglu_limit;
    for (const Dsv41MoeTile& t : plan.tiles) gp_rows_[(size_t)t.fam] += (uint64_t)t.rows;

    std::vector<int>& slots = moe_gp_slots_;
    std::vector<int>& slot_of = moe_gp_slot_of_;
    std::vector<int>& mark = moe_gp_mark_;
    std::vector<int32_t>& tab = moe_gp_tab_;
    std::vector<Dsv41MoeBlockTables>& tbs = moe_gp_tbs_;
    slots.clear();
    slot_of.assign(experts.size(), -1);
    mark.assign((size_t)S, -1);
    tab.clear();
    tbs.clear();
    size_t bi = 0;
    size_t wave_idx = 0;
    size_t miss_wave_idx = 0;
    for (size_t w0 = 0; w0 < experts.size(); ++wave_idx) {
        const bool is_hit_wave = (hit_prefix > 0 && w0 == 0);
        const size_t w1 = is_hit_wave ? std::min(experts.size(), hit_prefix)
                                      : std::min(experts.size(), w0 + (size_t)wave_max);
        std::vector<int>& wave = moe_wave_;
        wave.assign(experts.begin() + (long)w0, experts.begin() + (long)w1);
        const auto tr0 = pclock::now();
        const size_t b0 = bi;
        tbs.clear();
        auto submit = [&](size_t ready) {
            if (tbs.empty()) {
                // All slots have been reserved, even those whose weights are still on disk.
                for (size_t i = 0; i < wave.size(); ++i) slot_of[w0 + i] = slots[i];
                tab.clear();
                for (size_t j = b0; j < plan.blocks.size() && plan.blocks[j].wave == (int)wave_idx; ++j)
                    tbs.push_back(dsv41_moe_block_tables(plan, (int)j, slot_of, h_moe_tok_, mark, tab));
                // Two pinned host table lanes: a lane is reused only after the event its last H2D signalled, so a
                // later wave never drains the whole compute queue to rewrite a pinned table.
                const int lane = ptab_lane_;
                ptab_lane_ ^= 1;
                if (ptab_h2d_live_[lane]) {
                    if (use_bcs_) {
                        const ze_event_handle_t ev = rt_->copy_event((size_t)(5 + lane));
                        rt_->event_host_sync(ev);
                        rt_->event_host_reset(ev);
                    } else {
                        rt_->sync();
                    }
                    ptab_h2d_live_[lane] = false;
                }
                const size_t cap_ints = std::max<size_t>(tab.size() + tab.size() / 2, (size_t)1 << 16);
                if (h_moe_ptab_cap_[lane] < tab.size()) {
                    if (h_moe_ptab_[lane]) rt_->free_host(h_moe_ptab_[lane]);
                    h_moe_ptab_[lane] = static_cast<int32_t*>(rt_->alloc_host(cap_ints * sizeof(int32_t), 64));
                    h_moe_ptab_cap_[lane] = cap_ints;
                }
                std::memcpy(h_moe_ptab_[lane], tab.data(), tab.size() * 4);
                void* d_tab = buf(lane == 0 ? "moe_ptab0" : "moe_ptab1", h_moe_ptab_cap_[lane] * 4);
                rt_->h2d(d_tab, h_moe_ptab_[lane], tab.size() * 4);
                if (use_bcs_) rt_->ccs_barrier_signal(rt_->copy_event((size_t)(5 + lane)));
                ptab_h2d_live_[lane] = true;
                io.d_tab = d_tab;
            }
            while (bi < b0 + tbs.size()) {
                const auto& block = plan.blocks[bi];
                if ((size_t)plan.tiles[(size_t)block.t1 - 1].expert >= w0 + ready) break;
                dsv41_moe_prefill_block(*rt_, kp, es, b, block, tbs[bi - b0], io);
                ++bi;
            }
        };
        int bank = -1;
        bool sync_wave = w0 > 0;
        if (is_hit_wave) {
            sync_wave = false;
        } else if (ping_pong) {
            bank = (int)(miss_wave_idx++ & 1u);
            if (prob_bank_live_[bank]) {
                ze_event_handle_t ev = rt_->copy_event((size_t)(kEvProbBank0 + bank));
                rt_->event_host_sync(ev);
                rt_->event_host_reset(ev);
                pf_leases_.retire(prefetcher_.get(), bank);
                prob_bank_live_[bank] = false;
            }
            sync_wave = false;
        }
        ensure_resident(y, wave, slots, phase, sync_wave, submit, /*new_epoch=*/true, bank);
        ++tc_.waves;
        if (prof_) {
            if (use_bcs_) rt_->sync_bcs();
            rt_->sync();
            prof_acc_.resid += pms(tr0);   // includes compute hidden behind reads
        }
        const auto tc0w = pclock::now();
        submit(wave.size());
        if (bank >= 0) {
            rt_->ccs_barrier_signal(rt_->copy_event((size_t)(kEvProbBank0 + bank)));
            prob_bank_live_[bank] = true;
        }
        if (prof_) {
            rt_->sync();
            prof_acc_.comp += pms(tc0w);
        }
        w0 = w1;
    }
}

// ------------------------------------------------------------------------------------------------------------
// Engram (Engram.forward): rows from the host store -> dequant -> FP8 wkv -> gate + injection into the 4 copies
// ------------------------------------------------------------------------------------------------------------
// Token tile of the Engram pass: eg_in + eg_kv stay <= 31 MiB even on 8K-32K prefills. Also the row-list granularity
// at which the background prefetch publishes progress.
static constexpr int kEngramTile = 512;

// Launches the GPU decode of n_rows fetched table rows (codes + scales already on the device) to bf16 [n_rows, 256].
void DeepseekV41Model::engram_dequant_rows(int li, void* dc, void* ds, void* e_in, size_t n_rows) {
    const auto& tab = estore_->table(li);
    const int n = (int)(n_rows * 256);
    if (tab.fmt == DsEngramFormat::Lm4)
        rt_->launch(K("dsv41_engram_dequant_lm4"), (uint32_t)((n + 15) / 16), 1, 1, 16, 1, 1, dc, ds, e_cent_[(size_t)li], e_in, n);
    else
        rt_->launch(K("dsv41_engram_dequant"), (uint32_t)((n + 15) / 16), 1, 1, 16, 1, 1, dc, ds, e_in, n);
}

// Fetch Engram rows of engram layer li (FP8 or LM4) synchronously and decode them on the GPU to bf16 [rows.size(), 256].
// Direct path for the debug / parity harness; the forward pass reads the rows through the background prefetch.
void* DeepseekV41Model::engram_rows(int li, const std::vector<int64_t>& r) {
    const auto& tab = estore_->table(li);
    std::vector<uint8_t> codes(r.size() * (size_t)tab.payload), scales(r.size() * DsEngramStore::kScaleBytes);
    estore_->fetch(li, r.data(), r.size(), codes.data(), scales.data());
    void* dc = buf("eg_codes", codes.size());
    void* ds = buf("eg_scales", scales.size());
    rt_->h2d(dc, codes.data(), codes.size());
    rt_->h2d(ds, scales.data(), scales.size());
    rt_->sync();   // codes / scales are local vectors: the copies must finish before they are destroyed
    void* e_in = buf("eg_in", r.size() * 256 * 2);
    engram_dequant_rows(li, dc, ds, e_in, r.size());
    return e_in;
}

std::vector<float> DeepseekV41Model::debug_engram_rows(int li, const std::vector<int64_t>& rows) {
    void* e = engram_rows(li, rows);
    dbg_row("dbg.engram", e, 0, (int)rows.size() * 256);
    return dbg_.at("dbg.engram");
}

// Sizes the pinned host staging for a forward call of S tokens: per Engram layer, codes [S * cols * payload(li)] and
// scales [S * cols * 8]. Grows only when a longer call arrives.
void DeepseekV41Model::ensure_engram_stage(int S) {
    const size_t nL = cfg_.engram_layers.size();
    const size_t C = (size_t)ehash_.cols();
    if (e_stage_codes_.size() < nL) {
        e_stage_codes_.resize(nL, nullptr);
        e_stage_scales_.resize(nL, nullptr);
        e_stage_codes_cap_.resize(nL, 0);
        e_stage_scales_cap_.resize(nL, 0);
    }
    bool grow = false;
    for (size_t li = 0; li < nL; ++li) {
        const size_t pb = (size_t)estore_->table(li).payload;
        const size_t need_c = (size_t)S * C * pb, need_s = (size_t)S * C * DsEngramStore::kScaleBytes;
        grow = grow || e_stage_codes_cap_[li] < need_c || e_stage_scales_cap_[li] < need_s;
    }
    if (!grow) return;
    // A buffer may still be read by an unsynchronized H2D copy of an earlier call.
    if (e_stage_h2d_live_) {
        rt_->sync();
        e_stage_h2d_live_ = false;
    }
    for (size_t li = 0; li < nL; ++li) {
        const size_t pb = (size_t)estore_->table(li).payload;
        const size_t need_c = (size_t)S * C * pb, need_s = (size_t)S * C * DsEngramStore::kScaleBytes;
        if (e_stage_codes_cap_[li] >= need_c && e_stage_scales_cap_[li] >= need_s) continue;
        uint8_t* nc = static_cast<uint8_t*>(rt_->alloc_host(need_c, kMoeIoAlign));
        uint8_t* ns = nullptr;
        try {
            ns = static_cast<uint8_t*>(rt_->alloc_host(need_s, kMoeIoAlign));
        } catch (...) {
            rt_->free_host(nc);
            throw;
        }
        if (e_stage_codes_[li]) rt_->free_host(e_stage_codes_[li]);
        if (e_stage_scales_[li]) rt_->free_host(e_stage_scales_[li]);
        e_stage_codes_[li] = nc;
        e_stage_codes_cap_[li] = need_c;
        e_stage_scales_[li] = ns;
        e_stage_scales_cap_[li] = need_s;
    }
}

// Starts the background fetch of every Engram layer owned by this stage for one forward call. The row ids depend only
// on the token ids, so they are all known here, before layer 0 runs; the worker reads layer by layer (earliest first)
// in token-tile order while the GPU works on the layers before each Engram layer.
std::unique_ptr<DsEngramPrefetch> DeepseekV41Model::start_engram_prefetch(const std::vector<int64_t>& erows, int S) {
    if (!estore_) return nullptr;
    std::vector<DsEngramPrefetch::Layer> layers;
    for (int l = lb_; l < le_; ++l) {
        const int li = L_[(size_t)l].engram;
        if (li >= 0) layers.push_back({li, nullptr, nullptr});
    }
    if (layers.empty()) return nullptr;
    ensure_engram_stage(S);
    for (auto& L : layers) {
        L.codes = e_stage_codes_[(size_t)L.li];
        L.scales = e_stage_scales_[(size_t)L.li];
    }
    // Prefill (S >= 512): fetch every prompt token of a layer in ONE coalesced plan instead of kEngramTile batches;
    // collapsing ~59 512-token tiles into one 30K plan merges the random FP8 scale reads ~10x. Decode keeps the tile.
    const int tile_tokens = (S >= 512) ? S : kEngramTile;
    return std::make_unique<DsEngramPrefetch>(*estore_, std::move(layers), erows.data(), S,
                                             (int)cfg_.engram_layers.size(), ehash_.cols(), tile_tokens);
}

void DeepseekV41Model::engram(int li, void* h, int S, const std::vector<int64_t>& rows, DsEngramPrefetch* pref) {
    const auto& c = cfg_;
    const int l = c.engram_layers[(size_t)li];
    Layer& y = L_[(size_t)l];
    const int nL = (int)c.engram_layers.size(), C = ehash_.cols();
    const float inv_sqrt_dim = (float)std::pow((double)c.H, -0.5);
    void* none = nullptr;
    const auto& tab = estore_->table(li);
    const size_t pb = (size_t)tab.payload;
    constexpr size_t kSB = DsEngramStore::kScaleBytes;
    // Tile in strips of 512 tokens so eg_in + eg_kv stay <= 31 MiB even on 8K-32K prefills!
    const int etile = std::min(S, kEngramTile);
    std::vector<int64_t> r;
    if (pref == nullptr) r.reserve((size_t)etile * (size_t)C);
    for (int s0 = 0; s0 < S; s0 += etile) {
        const int ss = std::min(etile, S - s0);
        void* e_in = nullptr;
        if (pref != nullptr) {
            // Wait only for this tile (the worker started at the top of the call and fetches layer by layer).
            const size_t row0 = (size_t)s0 * (size_t)C, nrows = (size_t)ss * (size_t)C;
            pref->wait_rows(li, row0 + nrows);
            // In-order compute list: reuse of the eg_codes / eg_scales device scratch across tiles is stream-ordered,
            // and the pinned host staging is not rewritten until the next call's prefetch (after a device sync).
            void* dc = buf("eg_codes", nrows * pb);
            void* ds = buf("eg_scales", nrows * kSB);
            rt_->h2d(dc, e_stage_codes_[(size_t)li] + row0 * pb, nrows * pb);
            rt_->h2d(ds, e_stage_scales_[(size_t)li] + row0 * kSB, nrows * kSB);
            e_stage_h2d_live_ = true;
            e_in = buf("eg_in", nrows * 256 * 2);
            engram_dequant_rows(li, dc, ds, e_in, nrows);
        } else {
            r.resize((size_t)ss * (size_t)C);
            for (int t = 0; t < ss; ++t)
                for (int j = 0; j < C; ++j) r[(size_t)t * C + j] = rows[((size_t)(s0 + t) * nL + li) * C + j];
            e_in = engram_rows(li, r);
        }
        void* kv = buf("eg_kv", (size_t)ss * y.e_wkv.N * 2);
        // Match bf16_linear's cutoff (> kMaxVerify by default): keeps M=1..16 M-invariant scalar (ndiff = 0).
        if (dsv41_pick_engram_wkv(ss, y.e_wkv.K, y.e_wkv.kind == DsLin::Kind::Bf16, xmx_small_) == Dsv41EngramWkvKind::XmxBlk) {
            // Engram wkv is BF16 (F16 in the released EXL3 checkpoints). The blocked-tiling XMX kernel is
            // bit-identical to dsv41_bf16_linear_xmx and reads each 128-column weight panel once per tile instead of
            // re-reading both operands for every 32x32 work-group.
            const int mg = (ss + 31) / 32, ng = (y.e_wkv.N + 127) / 128;
            rt_->launch(K("dsv41_bf16_linear_xmx_blk"), (uint32_t)(mg * ng), 1, 1, 128, 1, 1,
                        e_in, y.e_wkv.bf16, kv, ss, y.e_wkv.N, y.e_wkv.K, y.e_wkv.K, 0);
        } else {
            ds_linear_bf16in(e_in, y.e_wkv, kv, ss);
        }
        void* h_s = (uint8_t*)h + (size_t)s0 * (size_t)(c.hc * c.H) * 2;
        rt_->launch(K("dsv41_engram_inject"), (uint32_t)c.hc, (uint32_t)ss, 1, 256, 1, 1, h_s, kv, y.e_wqk, c.H, c.norm_eps, inv_sqrt_dim, 0, none);
    }
}

// ------------------------------------------------------------------------------------------------------------
// forward + multi-token verify + lossless rollback + native DSpark (mtp.0..2)
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::reset() {
    pos_ = 0;
    last_verify_start_pos_ = -1;
    last_verify_len_ = 0;
    clear_decode_lookahead_state();
    route_journal_.clear();
    route_journal_live_ = false;
    last_row_argmax_.clear();
    dspark_.main_hidden_rows = 0;
    dspark_.main_hidden_pos0 = 0;
    ehash_.history.clear();
    sh_ = SharedAttn{};
    exported_.clear();
}

DeepseekV41Model::StagePrefixSnap DeepseekV41Model::capture_prefix_snapshot() {
    if (route_journal_live_) commit_route_journal(0xFFFFFFFFu);
    StagePrefixSnap snap;
    snap.pos = pos_;
    snap.lb = lb_;
    snap.le = le_;
    snap.has_dspark = dspark_.loaded;
    snap.ehash_history = ehash_.history;
    snap.exported = exported_;
    const size_t win_bytes = (size_t)cfg_.window * (size_t)cfg_.head_dim * 2u;
    const size_t n_layers = (size_t)(le_ - lb_);
    snap.win_kv.resize(n_layers * win_bytes);
    size_t n_comp = 0;
    for (int l = lb_; l < le_; ++l) {
        const Layer& y = L_[(size_t)l];
        if (y.kv_src && y.ratio > 1) ++n_comp;
    }
    snap.comp.resize(n_comp);
    size_t ci = 0;
    for (int l = lb_; l < le_; ++l) {
        const Layer& y = L_[(size_t)l];
        const size_t off = (size_t)(l - lb_) * win_bytes;
        rt_->d2h(snap.win_kv.data() + off, y.win_kv, win_bytes);
        if (y.kv_src && y.ratio > 1) {
            auto& cs = snap.comp[ci++];
            cs.layer = l;
            const size_t cb = (size_t)y.ratio * (size_t)cfg_.head_dim * 4u;
            cs.kv.resize(cb);
            cs.sc.resize(cb);
            rt_->d2h(cs.kv.data(), y.c_state_kv, cb);
            rt_->d2h(cs.sc.data(), y.c_state_sc, cb);
        }
    }
    if (dspark_.loaded && !dspark_.layers.empty()) {
        snap.dspark_win_kv.resize(dspark_.layers.size() * win_bytes);
        for (size_t m = 0; m < dspark_.layers.size(); ++m) {
            rt_->d2h(snap.dspark_win_kv.data() + m * win_bytes, dspark_.layers[m].win_kv, win_bytes);
        }
    }
    rt_->sync();
    return snap;
}

void DeepseekV41Model::restore_prefix_snapshot(const StagePrefixSnap& snap) {
    if (snap.lb != lb_ || snap.le != le_) {
        throw std::runtime_error("Fail-closed: deepseek_v41 prefix snapshot stage mismatch");
    }
    const size_t win_bytes = (size_t)cfg_.window * (size_t)cfg_.head_dim * 2u;
    const size_t n_layers = (size_t)(le_ - lb_);
    if (snap.win_kv.size() != n_layers * win_bytes) {
        throw std::runtime_error("Fail-closed: deepseek_v41 prefix snapshot win_kv size mismatch");
    }
    for (int l = lb_; l < le_; ++l) {
        Layer& y = L_[(size_t)l];
        const size_t off = (size_t)(l - lb_) * win_bytes;
        rt_->h2d(y.win_kv, snap.win_kv.data() + off, win_bytes);               // h2d-batch-synced
    }
    for (const auto& cs : snap.comp) {
        if (cs.layer < lb_ || cs.layer >= le_) {
            throw std::runtime_error("Fail-closed: deepseek_v41 prefix snapshot compressor layer out of range");
        }
        Layer& y = L_[(size_t)cs.layer];
        const size_t cb = (size_t)y.ratio * (size_t)cfg_.head_dim * 4u;
        if (!y.kv_src || y.ratio <= 1 || cs.kv.size() != cb || cs.sc.size() != cb) {
            throw std::runtime_error("Fail-closed: deepseek_v41 prefix snapshot compressor state mismatch");
        }
        rt_->h2d(y.c_state_kv, cs.kv.data(), cb);                              // h2d-batch-synced
        rt_->h2d(y.c_state_sc, cs.sc.data(), cb);                              // h2d-batch-synced
    }
    if (dspark_.loaded && snap.has_dspark && !snap.dspark_win_kv.empty()) {
        if (snap.dspark_win_kv.size() != dspark_.layers.size() * win_bytes) {
            throw std::runtime_error("Fail-closed: deepseek_v41 prefix snapshot DSpark size mismatch");
        }
        for (size_t m = 0; m < dspark_.layers.size(); ++m) {
            rt_->h2d(dspark_.layers[m].win_kv, snap.dspark_win_kv.data() + m * win_bytes, win_bytes); // h2d-batch-synced
        }
    }
    // Wait for all host-to-device uploads in one final sync before returning (caller owns snap memory).
    rt_->sync();
    pos_ = snap.pos;
    last_verify_start_pos_ = -1;
    last_verify_len_ = 0;
    clear_decode_lookahead_state();
    route_journal_.clear();
    route_journal_live_ = false;
    last_row_argmax_.clear();
    dspark_.main_hidden_rows = 0;
    dspark_.main_hidden_pos0 = 0;
    ehash_.history = snap.ehash_history;
    sh_ = SharedAttn{};
    exported_ = snap.exported;
}

void dsv41_validate_slot_steps(const std::vector<DsSlotStep>& active, int num_slots, int vocab) {
    if (active.empty()) throw std::runtime_error("Fail-closed: deepseek_v41 forward_slots requires at least 1 active slot");
    if (num_slots < 1 || num_slots > DeepseekV41Model::kMaxSlots) {
        throw std::runtime_error("Fail-closed: deepseek_v41 invalid num_slots=" + std::to_string(num_slots));
    }
    if ((int)active.size() > num_slots || (int)active.size() > DeepseekV41Model::kMaxVerify) {
        throw std::runtime_error("Fail-closed: deepseek_v41 forward_slots batch size " +
                                 std::to_string(active.size()) + " exceeds limit " + std::to_string(num_slots));
    }
    uint32_t seen = 0u;
    for (const auto& st : active) {
        if (st.slot < 0 || st.slot >= num_slots) {
            throw std::runtime_error("Fail-closed: deepseek_v41 forward_slots slot " + std::to_string(st.slot) +
                                     " out of range [0, " + std::to_string(num_slots) + ")");
        }
        const uint32_t bit = 1u << (uint32_t)st.slot;
        if (seen & bit) {
            throw std::runtime_error("Fail-closed: deepseek_v41 forward_slots duplicate slot " + std::to_string(st.slot));
        }
        seen |= bit;
        if (vocab > 0 && (st.token < 0 || st.token >= vocab)) {
            throw std::runtime_error("Fail-closed: deepseek_v41 forward_slots token id out of range");
        }
    }
}

void dsv41_slot_win_indices(int slot_pos, int win, int32_t* out) {
    if (slot_pos < 0 || win <= 0) throw std::runtime_error("Fail-closed: deepseek_v41 invalid window index args");
    std::fill(out, out + win, -1);
    const int p0 = std::max(0, slot_pos - win + 1);
    int col = 0;
    for (int p = p0; p <= slot_pos; ++p, ++col) out[col] = p % win;
}

uint64_t dsv41_slot_kv_bytes(const DeepseekV41Config& c, int max_seq_len, int lb, int le) {
    uint64_t total = 0;
    const int lo = std::max(0, lb), hi = std::min(c.n_layers, le);
    for (int l = lo; l < hi; ++l) {
        total += (uint64_t)c.window * (uint64_t)c.head_dim * 2u;
        const int r = (l < (int)c.compress_ratios.size()) ? c.compress_ratios[(size_t)l] : 0;
        if (r > 0 && c.is_kv_src(l)) {
            const uint64_t rows = (uint64_t)max_seq_len / (uint64_t)r;
            total += rows * (uint64_t)c.head_dim * 2u;
            if (r > 1) total += 2u * (uint64_t)r * (uint64_t)c.head_dim * 4u;
            if (c.is_idx_src(l)) total += rows * (uint64_t)c.idx_dim * 2u;
        }
    }
    return total;
}

int DeepseekV41Model::slot_pos(int slot) const {
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("Fail-closed: deepseek_v41 slot_pos index out of range");
    }
    return (slot == active_slot_) ? pos_ : slots_[(size_t)slot].pos;
}

void DeepseekV41Model::bind_slot(int slot) {
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("Fail-closed: deepseek_v41 bind_slot index out of range (" +
                                 std::to_string(slot) + "/" + std::to_string(num_slots_) + ")");
    }
    if (slot == active_slot_) return;
    if (route_journal_live_) commit_route_journal(0xFFFFFFFFu);
    SlotState& cur = slots_[(size_t)active_slot_];
    cur.pos = pos_;
    cur.last_verify_start_pos = last_verify_start_pos_;
    cur.last_verify_len = last_verify_len_;
    cur.ehash_history.swap(ehash_.history);
    cur.exported.swap(exported_);
    cur.sh = sh_;

    active_slot_ = slot;
    SlotState& nxt = slots_[(size_t)slot];
    pos_ = nxt.pos;
    last_verify_start_pos_ = nxt.last_verify_start_pos;
    last_verify_len_ = nxt.last_verify_len;
    ehash_.history.swap(nxt.ehash_history);
    exported_.swap(nxt.exported);
    sh_ = nxt.sh;

    const size_t s = (size_t)slot;
    for (int l = lb_; l < le_; ++l) {
        Layer& y = L_[(size_t)l];
        y.win_kv = (uint8_t*)y.win_kv_base + s * y.win_kv_stride;
        if (y.cmp_kv_base) y.cmp_kv = (uint8_t*)y.cmp_kv_base + s * y.cmp_kv_stride;
        if (y.idx_k_base) y.idx_k = (uint8_t*)y.idx_k_base + s * y.idx_k_stride;
        if (y.c_state_kv_base) y.c_state_kv = (uint8_t*)y.c_state_kv_base + s * y.c_state_kv_stride;
        if (y.c_state_sc_base) y.c_state_sc = (uint8_t*)y.c_state_sc_base + s * y.c_state_sc_stride;
    }
}

void DeepseekV41Model::reset_slot(int slot) {
    bind_slot(slot);
    reset();
}

DeepseekV41Model::StagePrefixSnap DeepseekV41Model::capture_slot_snapshot(int slot) {
    bind_slot(slot);
    return capture_prefix_snapshot();
}

void DeepseekV41Model::restore_slot_snapshot(int slot, const StagePrefixSnap& snap) {
    bind_slot(slot);
    restore_prefix_snapshot(snap);
}

void DeepseekV41Model::rollback_slot(int slot, int keep_pos) {
    bind_slot(slot);
    rollback(keep_pos);
}

std::vector<int32_t> DeepseekV41Model::forward_slots(const std::vector<DsSlotStep>& active, std::vector<float>* logits) {
    const auto& c = cfg_;
    if (lb_ != 0 || le_ != c.n_layers || ep_size_ != 1) {
        throw std::runtime_error("Fail-closed: deepseek_v41 forward_slots requires a single full-stack GPU");
    }
    dsv41_validate_slot_steps(active, num_slots_, c.vocab);
    if (route_journal_live_) commit_route_journal(0xFFFFFFFFu);

    const int C = (int)active.size();
    const int H = c.H, hcH = c.hc * H, win = c.window;
    call_phase_ = DsExecPhase::Decode;
    struct ArgCacheGuard {
        L0Runtime* r;
        bool saved;
        ~ArgCacheGuard() { if (r) r->arg_cache_enabled_ = saved; }
    } ds_arg_guard{rt_, rt_ ? rt_->arg_cache_enabled_ : false};
    if (rt_) rt_->arg_cache_enabled_ = false;
    last_row_argmax_.clear();

    using pclock = std::chrono::steady_clock;
    const auto tcall0 = pclock::now();
    prof_acc_ = ProfAcc{};
    struct CallTally {
        DsDecodeStageStats* d;
        pclock::time_point t0;
        int rows;
        ~CallTally() {
            if (!d) return;
            ++d->calls;
            d->rows += (uint64_t)rows;
            d->call_ms += std::chrono::duration<double, std::milli>(pclock::now() - t0).count();
        }
    } call_tally{&dec_, tcall0, C};

    std::array<int, kMaxSlots> slot_pos{};
    std::array<int32_t, kMaxSlots> toks{};
    for (int r = 0; r < C; ++r) {
        const auto& st = active[(size_t)r];
        bind_slot(st.slot);
        if (pos_ < 1 || pos_ >= opt_.max_seq_len) {
            throw std::runtime_error("Fail-closed: deepseek_v41 forward_slots slot " + std::to_string(st.slot) +
                                     " has invalid pos_=" + std::to_string(pos_));
        }
        if (st.start_pos >= 0 && st.start_pos != pos_) {
            throw std::runtime_error("Fail-closed: deepseek_v41 forward_slots slot " + std::to_string(st.slot) +
                                     " expected start_pos=" + std::to_string(pos_) +
                                     " got " + std::to_string(st.start_pos));
        }
        slot_pos[(size_t)r] = pos_;
        toks[(size_t)r] = st.token;
    }

    // Per-slot Engram hashing concatenated into [C * n_engram_layers * cols] so one prefetch covers all C users.
    std::unique_ptr<DsEngramPrefetch> epref;
    if (estore_) {
        const size_t per_tok = (size_t)ehash_.n_layers * (size_t)ehash_.cols();
        erows_.assign((size_t)C * per_tok, 0);
        for (int r = 0; r < C; ++r) {
            bind_slot(active[(size_t)r].slot);
            ehash_.hash(&toks[(size_t)r], 1, slot_pos[(size_t)r], erows_one_);
            std::memcpy(erows_.data() + (size_t)r * per_tok, erows_one_.data(), per_tok * sizeof(int64_t));
        }
        epref = start_engram_prefetch(erows_, C);
    }

    auto al = [](size_t x) { return (x + 63) & ~(size_t)63; };
    const size_t ids_b = (size_t)C * 4u;
    const size_t pm0_b = (size_t)C * (size_t)c.hc * 4u;
    const size_t iw_b = (size_t)C * (size_t)win * 4u;
    const size_t o_pm0 = al(ids_b), o_iw = o_pm0 + al(pm0_b);
    uint8_t* hs = call_stage(o_iw + iw_b);
    std::memcpy(hs, toks.data(), ids_b);
    float* pm0 = reinterpret_cast<float*>(hs + o_pm0);
    std::fill(pm0, pm0 + (size_t)C * (size_t)c.hc, 0.0f);
    for (int r = 0; r < C; ++r) pm0[(size_t)r * (size_t)c.hc] = 1.0f;
    int32_t* iw = reinterpret_cast<int32_t*>(hs + o_iw);
    for (int r = 0; r < C; ++r) dsv41_slot_win_indices(slot_pos[(size_t)r], win, iw + (size_t)r * (size_t)win);

    void* d_ids = buf("ids", ids_b);
    void* pm = buf("pm_a", pm0_b);
    void* pm_next = buf("pm_b", pm0_b);
    void* h = buf("h_a", (size_t)C * (size_t)hcH * 2u);
    void* d_iw = buf("idx_win", iw_b);
    rt_->h2d(d_ids, hs, ids_b);
    rt_->h2d(pm, hs + o_pm0, pm0_b);
    rt_->h2d(d_iw, iw, iw_b);

    if (embed_tv_ != nullptr && embed_ == nullptr) {
        const size_t row_b = (size_t)H * 2u;
        for (int r = 0; r < C; ++r) {
            const uint8_t* src = embed_tv_->data + (size_t)toks[(size_t)r] * row_b;
            uint16_t* dst = h_embed_stage_ + (size_t)r * (size_t)H;
            if (embed_tv_->dtype == "BF16") {
                std::memcpy(dst, src, row_b);
            } else {
                const auto* f16 = reinterpret_cast<const uint16_t*>(src);
                for (int j = 0; j < H; ++j) dst[j] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(f16[j]));
            }
        }
        rt_->h2d(d_embed_stage_, h_embed_stage_, (size_t)C * row_b);
        rt_->launch(K("dsv41_embed_expand"), (uint32_t)(H / 16), (uint32_t)C, 1u, 16u, 1u, 1u,
                    d_embed_seq_ids_, d_embed_stage_, h, H);
    } else {
        rt_->launch(K("dsv41_embed_expand"), (uint32_t)(H / 16), (uint32_t)C, 1u, 16u, 1u, 1u, d_ids, embed_, h, H);
    }

    const size_t n_in = (size_t)C;
    void* pre_a = buf("pre_a", n_in * 16u);
    void* post_a = buf("post_a", n_in * 16u);
    void* comb_a = buf("comb_a", n_in * 64u);
    void* post_f = buf("post_f", n_in * 16u);
    void* comb_f = buf("comb_f", n_in * 64u);
    void* xa = buf("x_a", n_in * (size_t)H * 2u);
    void* xn = buf("x_n", n_in * (size_t)H * 2u);
    void* sub = buf("x_sub", n_in * (size_t)H * 2u);
    void* hc_part = hc_split_ ? buf("hc_split", (size_t)kDsHcSplitMaxRows * kDsHcSplitG * kDsHcMixVals * 4u) : nullptr;

    const size_t topk_stride = al((size_t)std::max(1, c.idx_topk) * 4u);
    void* d_topk_all = (c.idx_topk > 0) ? buf("ms_ix_topk", n_in * topk_stride) : nullptr;
    const size_t keep_stride = (c.cand_bs > 0) ? al((size_t)((opt_.max_seq_len + c.cand_bs - 1) / c.cand_bs)) : 0u;
    void* d_keep_all = (keep_stride > 0) ? buf("ms_ix_keep", n_in * keep_stride) : nullptr;

    auto mix = [&](void* fn, void* scale, void* base, void* pre, void* post, void* comb) {
        const Dsv41HcMixKind mk = dsv41_pick_hc_mix(C, hc_split_);
        if (mk == Dsv41HcMixKind::Split) {
            rt_->launch(K("dsv41_hc_mix_split_p1"), kDsHcSplitG, (uint32_t)C, 1u, 256u, 1u, 1u,
                        h, fn, hc_part, hcH, (int)kDsHcSplitG);
            rt_->launch(K("dsv41_hc_mix_split_p2"), (uint32_t)C, 1u, 1u, 32u, 1u, 1u,
                        hc_part, scale, base, pre, post, comb, hcH, c.norm_eps, c.hc_eps, c.sinkhorn, (int)kDsHcSplitG);
        } else {
            rt_->launch(K("dsv41_hc_mix_sinkhorn"), (uint32_t)C, 1u, 1u, 256u, 1u, 1u,
                        h, fn, scale, base, pre, post, comb, hcH, c.norm_eps, c.hc_eps, c.sinkhorn);
        }
    };

    for (int l = 0; l < c.n_layers; ++l) {
        Layer& y = L_[(size_t)l];
        if (y.engram >= 0) engram(y.engram, h, C, erows_, epref.get());
        mix(y.hc_attn_fn, y.hc_attn_scale, y.hc_attn_base, pre_a, post_a, comb_a);
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)C, 1u, 16u, 1u, 1u, h, pm, xa, H);
        rmsnorm(xa, y.attn_norm, xn, C, H);
        for (int r = 0; r < C; ++r) {
            bind_slot(active[(size_t)r].slot);
            AttnQuery aq;
            aq.first = 0;
            aq.fresh = false;
            aq.idx_win = (uint8_t*)d_iw + (size_t)r * (size_t)win * 4u;
            aq.nw = win;
            aq.n_a = win;
            aq.topk_out = d_topk_all ? (uint8_t*)d_topk_all + (size_t)r * topk_stride : nullptr;
            aq.keep_out = d_keep_all ? (uint8_t*)d_keep_all + (size_t)r * keep_stride : nullptr;
            attention(l, (const uint8_t*)xn + (size_t)r * (size_t)H * 2u,
                      (uint8_t*)sub + (size_t)r * (size_t)H * 2u,
                      /*S=*/1, slot_pos[(size_t)r], aq, /*for_verify=*/false);
        }
        rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)C, 1u, 16u, 1u, 1u, sub, h, post_a, comb_a, h, H);
        mix(y.hc_ffn_fn, y.hc_ffn_scale, y.hc_ffn_base, pm_next, post_f, comb_f);
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)C, 1u, 16u, 1u, 1u, h, pre_a, xa, H);
        rmsnorm(xa, y.ffn_norm, xn, C, H);
        // Batched MoE across all C active users: router, shared expert, and every cold expert read ONCE per step.
        moe(y, l, xn, sub, C, DsExecPhase::Decode);
        rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)C, 1u, 16u, 1u, 1u, sub, h, post_f, comb_f, h, H);
        std::swap(pm, pm_next);
    }

    void* last = buf("last", n_in * (size_t)H * 2u);
    void* lastn = buf("lastn", n_in * (size_t)H * 2u);
    rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)C, 1u, 16u, 1u, 1u, h, pm, last, H);
    rmsnorm(last, final_norm_, lastn, C, H);
    void* lg = buf("logits", n_in * (size_t)c.vocab * 4u);
    if (head_exl3_.w_pack != nullptr) {
        exl3_linear_raw(lastn, head_exl3_.w_pack, head_exl3_.suh, head_exl3_.svh, lg, C, c.vocab, H, head_exl3_.bits2, true);
    } else {
        bf16_linear(lastn, head_, lg, C, c.vocab, H, true);
    }
    void* d_tok = buf("argmax", n_in * 4u);
    rt_->launch(K("dsv41_argmax_rows"), (uint32_t)C, 1u, 1u, 256u, 1u, 1u, lg, d_tok, c.vocab);
    last_row_argmax_.resize((size_t)C);
    rt_->d2h(last_row_argmax_.data(), d_tok, n_in * 4u);
    if (logits) {
        logits->resize(n_in * (size_t)c.vocab);
        rt_->d2h(logits->data(), lg, n_in * (size_t)c.vocab * 4u);
    }
    rt_->sync();
    for (int r = 0; r < C; ++r) {
        bind_slot(active[(size_t)r].slot);
        pos_ = slot_pos[(size_t)r] + 1;
        last_verify_start_pos_ = -1;
        last_verify_len_ = 0;
    }
    return last_row_argmax_;
}

int DeepseekV41Model::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits, bool all_logits) {
    if (lb_ != 0 || le_ != cfg_.n_layers) throw std::runtime_error("deepseek_v41: forward() needs every layer; use a pipeline for stages");
    return forward_stage(tokens, start_pos, nullptr, logits, all_logits);
}

// Shared attention state for the next stage. Persistent caches (compressed KV, index keys) go incrementally: only the
// rows not sent before for that owner layer. Per-call state (top-k indices, candidate mask) goes whole.
void DeepseekV41Model::export_shared(DsStageState& io, int S, const void* h, const void* pm, int row_in) {
    const int end = io.start_pos + S;
    const bool next_owns_cmp = ds_stage_starts_kv_src(cfg_, le_);
    const bool next_owns_idx = ds_stage_starts_owns_idx(cfg_, le_);
    int cmp_from = 0, cmp_to = 0, idx_from = 0, idx_to = 0;
    if (next_owns_cmp) {
        io.cmp_owner = -1;
        io.cmp_ratio = 0;
        io.cmp_from = io.cmp_to = 0;
    } else {
        io.cmp_owner = sh_.cmp_owner;
        io.cmp_ratio = sh_.cmp_ratio;
        if (sh_.cmp_owner >= 0) {
            cmp_to = end / sh_.cmp_ratio;
            auto it = exported_.find(sh_.cmp_owner * 2 + 0);
            cmp_from = it == exported_.end() ? 0 : std::min(it->second, cmp_to);
        }
        io.cmp_from = cmp_from;
        io.cmp_to = cmp_to;
    }
    if (next_owns_idx) {
        io.idx_owner = -1;
        io.idx_ratio = 0;
        io.idx_from = io.idx_to = 0;
    } else {
        io.idx_owner = sh_.idx_owner;
        io.idx_ratio = sh_.idx_ratio;
        if (sh_.idx_owner >= 0) {
            idx_to = end / sh_.idx_ratio;
            auto it = exported_.find(sh_.idx_owner * 2 + 1);
            idx_from = it == exported_.end() ? 0 : std::min(it->second, idx_to);
        }
        io.idx_from = idx_from;
        io.idx_to = idx_to;
    }
    // Per-call state of the rows the next stage runs. Its source layer may have run more rows than that. A stage that
    // starts at an index source recomputes its own top-k before any layer reads it, and one that starts at or before
    // the candidate source recomputes its own candidate mask, so neither needs those rows from the previous stage.
    const bool next_recomputes_topk = ds_stage_recomputes_topk(cfg_, le_);
    const bool next_recomputes_keep = ds_stage_recomputes_keep(cfg_, le_);
    const int n = S - io.row0, pos0 = io.start_pos + io.row0;
    io.nc = next_recomputes_topk ? 0 : sh_.nc;
    io.keep_tc = (!next_recomputes_keep && sh_.keep) ? sh_.keep_tc : 0;
    io.keep_nb = (!next_recomputes_keep && sh_.keep) ? sh_.keep_nb : 0;
    if ((n * io.nc > 0 && pos0 < sh_.topk_pos0) ||
        (io.keep_tc > 0 && io.keep_nb > 0 && n > 0 && pos0 < sh_.keep_pos0))
        throw std::runtime_error("Fail-closed: deepseek_v41 shared top-k / candidate mask starts after the rows handed on");
    if (io.row0 < row_in)
        throw std::runtime_error("Fail-closed: deepseek_v41 stage hand-off rows start before the stream buffer");
    const size_t H = (size_t)cfg_.H;
    const size_t h_elems = (size_t)n * (size_t)cfg_.hc * H;
    const size_t pm_elems = (size_t)n * (size_t)cfg_.hc;
    const size_t cmp_elems = (size_t)(cmp_to - cmp_from) * (size_t)cfg_.head_dim;
    const size_t idx_elems = (size_t)(idx_to - idx_from) * (size_t)cfg_.idx_dim;
    // Direct P2P cache-row transfer when the stages share an accessible peer mirror: the receiver's rows are
    // disjoint from the rows its current chunk reads, and the export sync below completes the copy before the next
    // stage runs. Otherwise the cache rows go through the pinned host hand-off like h / pm.
    bool p2p_cmp = false, p2p_idx = false;
    // Read the next stage's already-allocated mirror directly (const lookup): the next stage may be reading the same
    // map from its own thread on the previous chunk, and import_mirror() is a non-const accessor.
    if (link_p2p_ && next_ != nullptr && cmp_elems > 0 && !next_owns_cmp) {
        const auto& nm = next_->mirror_;
        auto it = nm.find(sh_.cmp_owner * 2 + 0);
        if (it != nm.end() && it->second != nullptr) {
            void* mir = it->second;
            make_peer_resident(mir, (size_t)(opt_.max_seq_len / sh_.cmp_ratio) * cfg_.head_dim * 2);
            rt_->d2d((uint8_t*)mir + (size_t)cmp_from * cfg_.head_dim * 2,
                     (const uint8_t*)sh_.cmp_kv + (size_t)cmp_from * cfg_.head_dim * 2, cmp_elems * 2);
            p2p_cmp = true;
        }
    }
    if (link_p2p_ && next_ != nullptr && idx_elems > 0 && !next_owns_idx) {
        const auto& nm = next_->mirror_;
        auto it = nm.find(sh_.idx_owner * 2 + 1);
        if (it != nm.end() && it->second != nullptr) {
            void* mir = it->second;
            make_peer_resident(mir, (size_t)(opt_.max_seq_len / sh_.idx_ratio) * cfg_.idx_dim * 2);
            rt_->d2d((uint8_t*)mir + (size_t)idx_from * cfg_.idx_dim * 2,
                     (const uint8_t*)sh_.idx_k + (size_t)idx_from * cfg_.idx_dim * 2, idx_elems * 2);
            p2p_idx = true;
        }
    }
    const size_t cmp_elems_pin = p2p_cmp ? 0 : cmp_elems;
    const size_t idx_elems_pin = p2p_idx ? 0 : idx_elems;
    const size_t topk_elems = (size_t)n * (size_t)io.nc;
    const size_t keep_elems = (size_t)n * (size_t)io.keep_nb;
    auto al = [](size_t x) { return (x + 63) & ~(size_t)63; };
    size_t off = 0;
    io.pin_h_off = off;    off += al(h_elems * 2);
    io.pin_pm_off = off;   off += al(pm_elems * 4);
    io.pin_cmp_off = off;  off += al(cmp_elems_pin * 2);
    io.pin_idx_off = off;  off += al(idx_elems_pin * 2);
    io.pin_topk_off = off; off += al(topk_elems * 4);
    io.pin_keep_off = off; off += al(keep_elems);
    const size_t total = off;
    // Double-buffered pinned hand-off arena: the next stage reads the lane of the previous chunk while this chunk
    // exports into the other lane (both calls end with a device sync, so a lane's consumer is done before reuse).
    const int lane = h_export_lane_ & 1;
    h_export_lane_ = lane ^ 1;
    if (total > h_export_cap_[lane] || h_export_pin_[lane] == nullptr) {
        if (h_export_pin_[lane]) rt_->free_host(h_export_pin_[lane]);
        h_export_pin_[lane] = rt_->alloc_host(std::max<size_t>(total, 64), 64);
        h_export_cap_[lane] = std::max<size_t>(total, 64);
    }
    uint8_t* pb = static_cast<uint8_t*>(h_export_pin_[lane]);
    io.pinned = true;
    io.pin_base = pb;
    io.h_elems = h_elems;
    io.pm_elems = pm_elems;
    io.cmp_elems = cmp_elems_pin;
    io.idx_elems = idx_elems_pin;
    io.topk_elems = topk_elems;
    io.keep_elems = keep_elems;
    const size_t hcH = (size_t)cfg_.hc * H;
    if (h_elems)
        rt_->d2h(pb + io.pin_h_off, (const uint8_t*)h + (size_t)(io.row0 - row_in) * hcH * 2, h_elems * 2);
    if (pm_elems)
        rt_->d2h(pb + io.pin_pm_off, (const uint8_t*)pm + (size_t)(io.row0 - row_in) * cfg_.hc * 4, pm_elems * 4);
    if (cmp_elems_pin)
        rt_->d2h(pb + io.pin_cmp_off, (const uint8_t*)sh_.cmp_kv + (size_t)cmp_from * cfg_.head_dim * 2, cmp_elems_pin * 2);
    if (idx_elems_pin)
        rt_->d2h(pb + io.pin_idx_off, (const uint8_t*)sh_.idx_k + (size_t)idx_from * cfg_.idx_dim * 2, idx_elems_pin * 2);
    if (topk_elems)
        rt_->d2h(pb + io.pin_topk_off, (const uint8_t*)sh_.topk + (size_t)(pos0 - sh_.topk_pos0) * sh_.nc * 4, topk_elems * 4);
    if (keep_elems)
        rt_->d2h(pb + io.pin_keep_off, (const uint8_t*)sh_.keep + (size_t)(pos0 - sh_.keep_pos0) * (size_t)io.keep_nb, keep_elems);
    if (!next_owns_cmp && sh_.cmp_owner >= 0) exported_[sh_.cmp_owner * 2 + 0] = cmp_to;
    if (!next_owns_idx && sh_.idx_owner >= 0) exported_[sh_.idx_owner * 2 + 1] = idx_to;
    rt_->sync();
}

void* DeepseekV41Model::import_mirror(int owner, int kind, int ratio, int width) {
    const int key = owner * 2 + kind;
    auto it = mirror_.find(key);
    if (it != mirror_.end() && it->second != nullptr) return it->second;
    // written by the previous stage's device over a link: a peer-written (uncompressed) buffer
    const size_t bytes = (size_t)(opt_.max_seq_len / ratio) * width * 2;
    void* m = rt_->alloc_device_peer(bytes, 256);
    dev_owned_.push_back({m, bytes});
    vram_hwm_ = std::max<uint64_t>(vram_hwm_, rt_->alloc_device_bytes_);
    mirror_[key] = m;
    return m;
}

// A stage after the first imports the compressed KV and the indexer keys of the last owner layer before it (the
// attention of a kv-source layer sets the owner; export_shared hands it on). Allocate those copies now, so the expert
// pool is sized around them instead of the scratch headroom paying for them at the first prefill.
void DeepseekV41Model::alloc_import_mirrors() {
    int kv_owner = -1, idx_owner = -1;
    for (int l = 0; l < lb_; ++l) {
        if (!cfg_.is_kv_src(l)) continue;
        kv_owner = l;
        if (cfg_.is_idx_src(l)) idx_owner = l;
    }
    // A stage that starts at a kv-source layer creates its own compressed-KV cache (and, when that layer owns the
    // index keys, its own index-key cache) in its first layer: no mirror is needed.
    if (kv_owner >= 0 && !ds_stage_starts_kv_src(cfg_, lb_))
        import_mirror(kv_owner, 0, cfg_.compress_ratios[(size_t)kv_owner], cfg_.head_dim);
    if (idx_owner >= 0 && !ds_stage_starts_owns_idx(cfg_, lb_))
        import_mirror(idx_owner, 1, cfg_.compress_ratios[(size_t)idx_owner], cfg_.idx_dim);
}

// Host hand-off of a stage: uploads the stream rows h / pm (none when Sin == 0: only cache rows arrive) and the shared
// attention caches, then syncs once. The stage-state vectors may be freed after the call.
void DeepseekV41Model::import_shared(const DsStageState& io, void* h, void* pm, int Sin) {
    const auto& c = cfg_;
    sh_ = SharedAttn{};
    void* cmp_m = nullptr;
    void* idx_m = nullptr;
    if (io.cmp_owner >= 0) {
        cmp_m = import_mirror(io.cmp_owner, 0, io.cmp_ratio, c.head_dim);
        sh_.cmp_kv = cmp_m;
        sh_.cmp_owner = io.cmp_owner;
        sh_.cmp_ratio = io.cmp_ratio;
    }
    if (io.idx_owner >= 0) {
        idx_m = import_mirror(io.idx_owner, 1, io.idx_ratio, c.idx_dim);
        sh_.idx_k = idx_m;
        sh_.idx_owner = io.idx_owner;
        sh_.idx_ratio = io.idx_ratio;
    }
    sh_.nc = io.nc;
    sh_.topk_pos0 = sh_.keep_pos0 = io.start_pos + io.row0;
    if (io.nc > 0) sh_.topk = buf("ix_topk", (size_t)(io.pinned ? io.topk_elems : io.topk.size()) * 4);
    if (io.keep_nb > 0) {
        sh_.keep = buf("ix_keep", io.pinned ? io.keep_elems : io.keep.size());
        sh_.keep_tc = io.keep_tc;
        sh_.keep_nb = io.keep_nb;
    }
    const size_t h_bytes = io.pinned ? io.h_elems * 2 : io.h.size() * 2;
    const size_t pm_bytes = io.pinned ? io.pm_elems * 4 : io.pm.size() * 4;
    const size_t cmp_bytes = io.pinned ? io.cmp_elems * 2 : io.cmp_kv.size() * 2;
    const size_t idx_bytes = io.pinned ? io.idx_elems * 2 : io.idx_k.size() * 2;
    const bool do_cmp = cmp_m && io.cmp_to > io.cmp_from && cmp_bytes > 0;
    const bool do_idx = idx_m && io.idx_to > io.idx_from && idx_bytes > 0;
    const bool do_topk = io.pinned ? (io.topk_elems > 0) : !io.topk.empty();
    const bool do_keep = io.pinned ? (io.keep_elems > 0) : !io.keep.empty();
    const size_t topk_bytes = io.pinned ? io.topk_elems * 4 : io.topk.size() * 4;
    const size_t keep_bytes = io.pinned ? io.keep_elems : io.keep.size();
    const uint8_t* pin = io.pinned ? io.pin_base : nullptr;
    if (Sin > 0 && h_bytes > 0) rt_->h2d(h, io.pinned ? pin + io.pin_h_off : (const void*)io.h.data(), h_bytes);
    if (Sin > 0 && pm_bytes > 0) rt_->h2d(pm, io.pinned ? pin + io.pin_pm_off : (const void*)io.pm.data(), pm_bytes);
    if (do_cmp)  rt_->h2d((uint8_t*)cmp_m + (size_t)io.cmp_from * c.head_dim * 2,
                          io.pinned ? pin + io.pin_cmp_off : (const void*)io.cmp_kv.data(), cmp_bytes);
    if (do_idx)  rt_->h2d((uint8_t*)idx_m + (size_t)io.idx_from * c.idx_dim * 2,
                          io.pinned ? pin + io.pin_idx_off : (const void*)io.idx_k.data(), idx_bytes);
    if (do_topk) rt_->h2d(sh_.topk, io.pinned ? pin + io.pin_topk_off : (const void*)io.topk.data(), topk_bytes);
    if (do_keep) rt_->h2d(sh_.keep, io.pinned ? pin + io.pin_keep_off : (const void*)io.keep.data(), keep_bytes);
    rt_->sync();
}

DeepseekV41Model::CallStage DeepseekV41Model::call_stage_layout(size_t ids_b, size_t pm0_b, size_t iw_b, size_t qpm_b) {
    auto al = [](size_t x) { return (x + 63) & ~(size_t)63; };
    CallStage l;
    l.o_pm0 = al(ids_b);
    l.o_iw = l.o_pm0 + al(pm0_b);
    l.o_qpm = l.o_iw + al(iw_b);
    l.bytes = l.o_qpm + qpm_b;
    return l;
}

uint8_t* DeepseekV41Model::call_stage(size_t bytes) {
    if (bytes > h_call_cap_) {   // a prefill call larger than any before (init() covers kMaxVerify rows)
        rt_->sync();   // no queued copy may still read the old buffer
        rt_->free_host(h_call_);
        h_call_ = nullptr;
        h_call_cap_ = 0;
        h_call_ = (uint8_t*)rt_->alloc_host(bytes, 64);
        h_call_cap_ = bytes;
    }
    return h_call_;
}

// Inbox layout: every region holds kMaxVerify rows (the largest linked call), at 256-byte aligned offsets.
void DeepseekV41Model::alloc_inbox() {
    const auto& c = cfg_;
    const size_t R = kMaxVerify;
    auto al = [](size_t x) { return (std::max<size_t>(x, 1) + 255) & ~(size_t)255; };
    Inbox& in = inbox_;
    size_t off = 0;
    in.h = off;    off += al(R * (size_t)c.hc * c.H * 2);
    in.pm = off;   off += al(R * (size_t)c.hc * 4);
    in.topk_cap = R * (size_t)std::max(c.idx_topk, 1) * 4;
    in.topk = off; off += al(in.topk_cap);
    in.keep_cap = c.cand_bs > 0 ? R * (size_t)((opt_.max_seq_len + c.cand_bs - 1) / c.cand_bs) : 0;
    in.keep = off; off += al(in.keep_cap);
    const size_t n_targets = c.has_dspark_config() ? c.dspark_target_layers.size() : 0;
    if (n_targets > 32) throw std::runtime_error("Fail-closed: more than 32 DSpark target layers");
    in.taps = off; off += al(n_targets * R * c.H * 2);
    // new cache rows of one call: ceil(S / ratio) plus the row a rollback may hand back, at most kMaxVerify + 1
    in.rows_cap = R + 1;
    in.cmp = off;  off += al(in.rows_cap * (size_t)c.head_dim * 2);
    in.idx = off;  off += al(in.rows_cap * (size_t)std::max(c.idx_dim, 1) * 2);
    in.bytes = off;
    in.dev = (uint8_t*)rt_->alloc_device_peer(off, 256);
    dev_owned_.push_back({in.dev, off});
}

void DeepseekV41Model::link_next(DeepseekV41Model* next, bool p2p) {
    if (!next || next->lb_ != le_ || !next->inbox_.dev)
        throw std::runtime_error("Fail-closed: deepseek_v41 stage link needs the stage that starts at layer " + std::to_string(le_));
    if (p2p && next->rt_->context_ != rt_->context_)
        throw std::runtime_error("Fail-closed: deepseek_v41 P2P stage link needs both stages in one Level Zero context");
    next_ = next;
    link_p2p_ = p2p;
    if (p2p) {
        make_peer_resident(next->inbox_.dev, next->inbox_.bytes);
        // The receiver's list waits for the hand-off on this event, on the device: this stage returns without a host
        // sync, and the next stage's host work overlaps the tail of this stage's GPU work (XE_DSV41_LINK_SYNC=1: sync).
        const char* ls = std::getenv("XE_DSV41_LINK_SYNC");
        if (!link_ev_ && !(ls && std::atoi(ls) != 0)) {
            ze_event_pool_desc_t pd{};
            pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
            pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
            pd.count = 1;
            ze_event_desc_t ed{};
            ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
            ed.index = 0;
            ed.signal = ed.wait = ZE_EVENT_SCOPE_FLAG_HOST | ZE_EVENT_SCOPE_FLAG_DEVICE;
            if (zeEventPoolCreate(rt_->context_, &pd, 0, nullptr, &link_pool_) == ZE_RESULT_SUCCESS &&
                zeEventCreate(link_pool_, &ed, &link_ev_) != ZE_RESULT_SUCCESS) {
                zeEventPoolDestroy(link_pool_);
                link_pool_ = nullptr;
                link_ev_ = nullptr;
            }
        }
        next->link_in_ev_ = link_ev_;
    } else if (!next->inbox_.host) {
        next->inbox_.host = (uint8_t*)next->rt_->alloc_host(next->inbox_.bytes, 64);
    }
    next->inbox_via_host_ = !p2p;
}

void DeepseekV41Model::make_peer_resident(const void* p, size_t bytes) {
    if (next_->rt_->device_ == rt_->device_) return;
    if (std::find(peer_resident_.begin(), peer_resident_.end(), p) != peer_resident_.end()) return;
    ze_check(zeContextMakeMemoryResident(rt_->context_, rt_->device_, const_cast<void*>(p), bytes),
             "zeContextMakeMemoryResident(dsv41 stage link)");
    peer_resident_.push_back(p);
}

// One hand-off region: over P2P straight to its place in the next stage's VRAM (dst_dev), else into the same offset of
// its pinned host inbox. Both are queued on this stage's in-order list behind the kernels that produced src.
void DeepseekV41Model::push(size_t off, void* dst_dev, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (link_p2p_) rt_->d2d(dst_dev, src, bytes);
    else rt_->d2h(next_->inbox_.host + off, src, bytes);
}

void DeepseekV41Model::push_taps(DsStageState& io, int ti, const void* src, int tail) {
    const Inbox& in = next_->inbox_;
    const size_t off = in.taps + (size_t)ti * kMaxVerify * cfg_.H * 2;
    push(off, in.dev + off, src, (size_t)tail * cfg_.H * 2);
    io.dspark_tail = tail;
    io.dspark_link_mask |= 1u << ti;
}

// export_shared() for a linked call: the same payload (incremental cache rows, per-call top-k and candidate mask, h,
// pm, DSpark taps that came from earlier stages) goes into the next stage's inbox, then one sync of this stage. The next
// stage runs after this returns, so its kernels read complete data (P2P), or its uploads read a complete host inbox.
void DeepseekV41Model::export_link(DsStageState& io, int S, const void* h, const void* pm) {
    const auto& c = cfg_;
    DeepseekV41Model& nx = *next_;
    const Inbox& in = nx.inbox_;
    const int end = io.start_pos + S;
    auto rows = [&](int owner, int kind, int ratio, const void* dev, int width, int& from, int& to, size_t stage_off) {
        from = to = 0;
        if (owner < 0) return;
        to = end / ratio;
        auto it = exported_.find(owner * 2 + kind);
        from = it == exported_.end() ? 0 : std::min(it->second, to);
        if (to > from) {
            if ((size_t)(to - from) > in.rows_cap)
                throw std::runtime_error("Fail-closed: deepseek_v41 stage link got " + std::to_string(to - from) +
                                         " new cache rows (inbox holds " + std::to_string(in.rows_cap) + ")");
            uint8_t* mir = (uint8_t*)nx.import_mirror(owner, kind, ratio, width);
            if (link_p2p_) make_peer_resident(mir, (size_t)(opt_.max_seq_len / ratio) * width * 2);
            const size_t off = (size_t)from * width * 2;
            push(stage_off, mir + off, (const uint8_t*)dev + off, (size_t)(to - from) * width * 2);
        }
        exported_[owner * 2 + kind] = to;
    };
    const bool next_owns_cmp = ds_stage_starts_kv_src(c, nx.lb_);
    const bool next_owns_idx = ds_stage_starts_owns_idx(c, nx.lb_);
    if (next_owns_cmp) {
        io.cmp_owner = -1;
        io.cmp_ratio = 0;
        io.cmp_from = io.cmp_to = 0;
    } else {
        io.cmp_owner = sh_.cmp_owner;
        io.cmp_ratio = sh_.cmp_ratio;
        rows(sh_.cmp_owner, 0, sh_.cmp_ratio, sh_.cmp_kv, c.head_dim, io.cmp_from, io.cmp_to, in.cmp);
    }
    if (next_owns_idx) {
        io.idx_owner = -1;
        io.idx_ratio = 0;
        io.idx_from = io.idx_to = 0;
    } else {
        io.idx_owner = sh_.idx_owner;
        io.idx_ratio = sh_.idx_ratio;
        rows(sh_.idx_owner, 1, sh_.idx_ratio, sh_.idx_k, c.idx_dim, io.idx_from, io.idx_to, in.idx);
    }
    const bool next_recomputes_topk = ds_stage_recomputes_topk(c, nx.lb_);
    const bool next_recomputes_keep = ds_stage_recomputes_keep(c, nx.lb_);
    io.nc = next_recomputes_topk ? 0 : sh_.nc;
    io.keep_tc = (!next_recomputes_keep && sh_.keep) ? sh_.keep_tc : 0;
    io.keep_nb = (!next_recomputes_keep && sh_.keep) ? sh_.keep_nb : 0;
    const size_t topk_b = (size_t)S * (size_t)io.nc * 4, keep_b = (size_t)S * io.keep_nb;
    if (topk_b > in.topk_cap || keep_b > in.keep_cap)
        throw std::runtime_error("Fail-closed: deepseek_v41 stage link top-k / candidate mask exceeds the inbox");
    if (io.nc > 0) push(in.topk, in.dev + in.topk, sh_.topk, topk_b);
    if (io.keep_nb > 0) push(in.keep, in.dev + in.keep, sh_.keep, keep_b);
    push(in.h, in.dev + in.h, h, (size_t)S * c.hc * c.H * 2);
    push(in.pm, in.dev + in.pm, pm, (size_t)S * c.hc * 4);
    // taps of targets on earlier stages arrived in this stage's inbox (on the device): hand them on
    for (int ti = 0; ti < (int)c.dspark_target_layers.size(); ++ti) {
        if (c.dspark_target_layers[(size_t)ti] >= lb_ || !((io.dspark_link_mask >> ti) & 1u)) continue;
        push_taps(io, ti, inbox_.dev + inbox_.taps + (size_t)ti * kMaxVerify * c.H * 2, io.dspark_tail);
    }
    io.on_device = true;
    if (link_ev_) {
        // Reset is safe: the receiver's wait on the previous signal ran before its first router wait returned, which
        // was in the previous pipeline step.
        rt_->event_host_reset(link_ev_);
        rt_->ccs_barrier_signal(link_ev_);
        if (prof_) rt_->sync();   // XE_DSV41_PROF: charge the copies to xfer
    } else {
        rt_->sync();
    }
}

// The receiving side of export_link(): over P2P the data is already in place; through the host inbox it is uploaded
// here with no sync (the inbox is rewritten only by the previous stage's next call, after this call has finished).
void DeepseekV41Model::import_link(const DsStageState& io, int S) {
    const auto& c = cfg_;
    const Inbox& in = inbox_;
    if (link_in_ev_) rt_->ccs_wait(link_in_ev_);   // first on this list: nothing below runs before the hand-off landed
    sh_ = SharedAttn{};
    auto mirror = [&](int owner, int kind, int ratio, int width, int from, int to, size_t stage_off) -> void* {
        void* m = import_mirror(owner, kind, ratio, width);
        if (inbox_via_host_ && to > from)
            rt_->h2d((uint8_t*)m + (size_t)from * width * 2, in.host + stage_off, (size_t)(to - from) * width * 2);
        return m;
    };
    if (io.cmp_owner >= 0) {
        sh_.cmp_kv = mirror(io.cmp_owner, 0, io.cmp_ratio, c.head_dim, io.cmp_from, io.cmp_to, in.cmp);
        sh_.cmp_owner = io.cmp_owner;
        sh_.cmp_ratio = io.cmp_ratio;
    }
    if (io.idx_owner >= 0) {
        sh_.idx_k = mirror(io.idx_owner, 1, io.idx_ratio, c.idx_dim, io.idx_from, io.idx_to, in.idx);
        sh_.idx_owner = io.idx_owner;
        sh_.idx_ratio = io.idx_ratio;
    }
    sh_.nc = io.nc;
    sh_.topk_pos0 = sh_.keep_pos0 = io.start_pos;   // a linked call hands on every row
    if (io.nc > 0) sh_.topk = in.dev + in.topk;
    if (io.keep_nb > 0) {
        sh_.keep = in.dev + in.keep;
        sh_.keep_tc = io.keep_tc;
        sh_.keep_nb = io.keep_nb;
    }
    if (inbox_via_host_) {
        auto up = [&](size_t off, size_t bytes) { if (bytes) rt_->h2d(in.dev + off, in.host + off, bytes); };
        up(in.h, (size_t)S * c.hc * c.H * 2);
        up(in.pm, (size_t)S * c.hc * 4);
        up(in.topk, (size_t)S * (size_t)io.nc * 4);
        up(in.keep, (size_t)S * (size_t)io.keep_nb);
        for (int ti = 0; ti < 32; ++ti)
            if ((io.dspark_link_mask >> ti) & 1u) up(in.taps + (size_t)ti * kMaxVerify * c.H * 2, (size_t)io.dspark_tail * c.H * 2);
    }
    if (prof_) rt_->sync();   // XE_DSV41_PROF: charge the uploads to xfer
}

int DeepseekV41Model::forward_stage(const std::vector<int32_t>& tokens, int start_pos, DsStageState* io,
                                    std::vector<float>* logits, bool all_logits) {
    const int S = (int)tokens.size();
    const DsExecPhase phase = (start_pos == 0)
        ? DsExecPhase::Prefill
        : ((S == 1) ? DsExecPhase::Decode : ((S <= kMaxVerify) ? DsExecPhase::Verify : DsExecPhase::Prefill));
    const DsOutputMode out_mode = (all_logits && logits != nullptr) ? DsOutputMode::All : DsOutputMode::Last;
    return forward_stage_ex(tokens, start_pos, io, logits, phase, out_mode);
}

int DeepseekV41Model::forward_stage_ex(const std::vector<int32_t>& tokens, int start_pos, DsStageState* io,
                                       std::vector<float>* logits, DsExecPhase phase, DsOutputMode out_mode,
                                       const std::vector<int>* layer_from,
                                       const std::function<bool()>* abort_fn) {
    const auto& c = cfg_;
    const int S = (int)tokens.size(), H = c.H, hcH = c.hc * H;
    const bool first = lb_ == 0, last_stage = le_ == c.n_layers;
    if ((!first || !last_stage) && !io) throw std::runtime_error("deepseek_v41: a pipeline stage needs a stage state");
    if (S < 1) throw std::runtime_error("deepseek_v41: empty forward");
    call_phase_ = phase;
    struct ArgCacheGuard {
        L0Runtime* r;
        bool saved;
        bool active;
        ~ArgCacheGuard() { if (active && r) r->arg_cache_enabled_ = saved; }
    };
    const uint32_t s_bit = (S == 1) ? 1u : ((S <= kMaxVerify) ? 2u : 0u);
    const bool force_rebind = (S > kMaxVerify) || ((arg_rebind_mask_ & s_bit) != 0u);
    if (s_bit != 0u && (arg_rebind_mask_ & s_bit) != 0u) arg_rebind_mask_ &= ~s_bit;
    ArgCacheGuard ds_arg_guard{rt_, rt_ ? rt_->arg_cache_enabled_ : false, force_rebind && rt_ != nullptr};
    if (force_rebind && rt_ != nullptr) rt_->arg_cache_enabled_ = false;
    if (layer_from && (phase != DsExecPhase::Prefill || (int)layer_from->size() != c.n_layers))
        throw std::runtime_error("Fail-closed: deepseek_v41 YOCO row plan needs a prefill call and one entry per layer");
    // The rows each layer runs (YOCO prefill truncation; every row without a plan). The stream buffers hold rows
    // [row_in, S), and every per-row buffer of the call is indexed by row - row_in.
    static const std::vector<int> kEveryRow;
    const DsYocoStageRows rows = ds_yoco_stage_rows(c, layer_from ? *layer_from : kEveryRow, lb_, le_, start_pos, S);
    const int row_in = rows.in, Sin = S - row_in;
    if (start_pos == 0) reset();
    else if (start_pos != pos_) throw std::runtime_error("deepseek_v41: after the prefill every call must start at pos_");
    const bool for_verify = (phase == DsExecPhase::Verify);
    if (for_verify && (S > kMaxVerify || S > c.window)) {
        throw std::runtime_error("deepseek_v41: verify length " + std::to_string(S) +
                                 " exceeds min(kMaxVerify, sliding_window)");
    }
    // A verify that was never rolled back settles as if every row were accepted; a new verify starts a fresh journal.
    if (route_journal_live_) commit_route_journal(0xFFFFFFFFu);
    last_row_argmax_.clear();
    if (for_verify) {
        route_journal_.begin();
        route_journal_live_ = true;
    }
    if (start_pos + S > opt_.max_seq_len) throw std::runtime_error("deepseek_v41: context exceeds max_seq_len");
    for (int t : tokens) if (t < 0 || t >= c.vocab) throw std::runtime_error("deepseek_v41: token id out of range");

    using pclock = std::chrono::steady_clock;
    auto pms = [](pclock::time_point a) { return std::chrono::duration<double, std::milli>(pclock::now() - a).count(); };
    const auto tcall0 = pclock::now();
    prof_acc_ = ProfAcc{};
    const TierCounters tcall_tc = tc_;
    struct CallTally {   // decode and verify calls: host time of the call, on every exit
        DsDecodeStageStats* d;
        pclock::time_point t0;
        int rows;
        ~CallTally() {
            if (!d) return;
            ++d->calls;
            d->rows += (uint64_t)rows;
            d->call_ms += std::chrono::duration<double, std::milli>(pclock::now() - t0).count();
        }
    } call_tally{(phase == DsExecPhase::Decode || phase == DsExecPhase::Verify) ? &dec_ : nullptr, tcall0, S};
    // Linked hand-off (DeepseekV41Pipeline::forward_ex runs the stages one after another): the previous stage left this
    // call's input in the inbox, and this stage writes its output into the next one's (DsStageState::use_link).
    const bool link_in = !first && io->on_device;
    const bool link_out = !last_stage && next_ != nullptr && io->use_link && S <= kMaxVerify;
    if (layer_from && (link_in || link_out))
        throw std::runtime_error("Fail-closed: deepseek_v41 YOCO row plan cannot use a linked stage hand-off");
    const bool call_ts = (ts_call_ || rt_->ts_mbu_decode(S)) && rt_->ts_enabled_ && !prof_;
    if (call_ts) rt_->ts_begin();
    const size_t n_in = (size_t)std::max(Sin, 1);   // a stage whose rows all lie after this chunk still passes caches on
    void* d_ids = first ? buf("ids", n_in * 4) : nullptr;
    void* pm = buf("pm_a", n_in * c.hc * 4);
    void* pm_next = buf("pm_b", n_in * c.hc * 4);
    // The mHC residual is updated in place: dsv41_hc_post reads all hc copies of (t, d) into registers before it
    // writes them, and no other work item touches (t, d), so out == res gives the same bits as a second buffer.
    // A linked stage runs on its inbox rows (h and pm of the previous stage) in place.
    void* h = link_in ? (void*)(inbox_.dev + inbox_.h) : buf("h_a", n_in * hcH * 2);
    if (link_in) pm = inbox_.dev + inbox_.pm;

    // DSpark target-layer hidden capture (only the last min(S, win) rows are needed during prefill / chunks). Under a
    // YOCO row plan no layer runs fewer rows than the last one, so every target layer holds the rows the last one runs.
    const int win = c.window;
    const int n_targets = (int)c.dspark_target_layers.size();
    const int tap_tail = (phase == DsExecPhase::Prefill) ? rows.tap_rows : S;
    const int tap_row0 = S - tap_tail;
    const bool want_taps = opt_.load_dspark && c.has_dspark_config() && n_targets > 0 && (dspark_.loaded || !last_stage) &&
                           tap_tail > 0;
    bool stage_has_target = false;
    if (want_taps) for (int tl : c.dspark_target_layers) if (tl >= lb_ && tl < le_) stage_has_target = true;

    // The small uploads of this call go through one pinned staging buffer, with no sync: token ids and the identity
    // pre-mix (first stage), the window indices, the DSpark mean pre-mix.
    // Canonical chronological window indices (oldest valid -> newest valid -> -1 padding) for ALL paths
    // (prefill, serial decode, multi-token verify -> guarantees identical online-softmax reduction grouping!).
    // A layer whose first prompt row lies in this call starts its sliding window there (fresh): every layer of a call at
    // position 0, and a decoder layer in the chunk where a YOCO row plan starts it. Any other layer continues its ring and
    // runs every row of the call. Each kind has one table; row t of the fresh table is the t-th row a layer runs.
    int cont_rows = 0, fresh_rows = 0;
    for (const DsYocoStageRows::Layer& lr : rows.layers) {
        if (!lr.fresh) cont_rows = S;
        else fresh_rows = std::max(fresh_rows, S - lr.q);
    }
    const int nw = start_pos == 0 ? std::min(S, win) : win;
    // Compressed-KV ids start at n_a in the index space of every layer of the call; window rows sit below it.
    const int n_a = start_pos == 0 ? S : (S == 1 ? win : win + S);
    auto al = [](size_t x) { return (x + 63) & ~(size_t)63; };
    const size_t ids_b = first ? (size_t)Sin * 4 : 0, pm0_b = first ? (size_t)Sin * c.hc * 4 : 0;
    const size_t iwc_b = (size_t)cont_rows * nw * 4, iwf_b = (size_t)fresh_rows * nw * 4;
    const size_t qpm_b = stage_has_target ? (size_t)tap_tail * c.hc * 4 : 0;
    const size_t o_pm0 = al(ids_b), o_iwc = o_pm0 + al(pm0_b), o_iwf = o_iwc + al(iwc_b), o_qpm = o_iwf + al(iwf_b);
    uint8_t* hs = call_stage(o_qpm + qpm_b);
    if (first) {
        if (Sin > 0) {
            std::memcpy(hs, tokens.data() + row_in, ids_b);
            float* pm0 = (float*)(hs + o_pm0);   // identity pre-mix (one-hot on copy 0)
            std::fill(pm0, pm0 + (size_t)Sin * c.hc, 0.0f);
            for (int t = 0; t < Sin; ++t) pm0[(size_t)t * c.hc] = 1.0f;
            rt_->h2d(d_ids, hs, ids_b);
            rt_->h2d(pm, hs + o_pm0, pm0_b);
        }
    } else if (link_in) {
        if (io->start_pos != start_pos || S > kMaxVerify)
            throw std::runtime_error("deepseek_v41: linked stage state does not match this call");
        const auto tx0 = pclock::now();
        import_link(*io, S);
        prof_acc_.xfer += pms(tx0);
    } else {
        const bool size_ok = io->pinned
            ? (io->h_elems == (size_t)Sin * (size_t)hcH && io->pm_elems == (size_t)Sin * (size_t)c.hc &&
               io->pin_base != nullptr)
            : ((int)io->h.size() == Sin * hcH && (int)io->pm.size() == Sin * c.hc);
        if (io->start_pos != start_pos || io->row0 != row_in || !size_ok)
            throw std::runtime_error("deepseek_v41: stage state does not match this call");
        const auto tx0 = pclock::now();
        import_shared(*io, h, pm, Sin);
        prof_acc_.xfer += pms(tx0);
    }
    // Start the Engram row fetch for the whole call as early as possible (the row ids depend only on the token ids):
    // layers 1 and 14 wait only for their own rows, so the reads overlap the GPU work of layer 0 and layers 0-13.
    std::vector<int64_t>& erows = erows_;   // reused: no heap allocation per step once it has held a call this size
    if (estore_) ehash_.hash(tokens.data(), S, start_pos, erows);
    std::unique_ptr<DsEngramPrefetch> epref = estore_ ? start_engram_prefetch(erows, S) : nullptr;
    if (first && Sin > 0) {
        if (embed_tv_ != nullptr && embed_ == nullptr) {
            const size_t row_b = (size_t)H * 2u;
            for (int r0 = 0; r0 < Sin; r0 += kEmbedHostStrip) {
                const int nr = std::min(kEmbedHostStrip, Sin - r0);
                for (int i = 0; i < nr; ++i) {
                    const int tok = tokens[(size_t)(row_in + r0 + i)];
                    if (tok < 0 || tok >= c.vocab) throw std::runtime_error("deepseek_v41: token id out of range");
                    const uint8_t* src = embed_tv_->data + (size_t)tok * row_b;
                    uint16_t* dst = h_embed_stage_ + (size_t)i * (size_t)H;
                    if (embed_tv_->dtype == "BF16") {
                        std::memcpy(dst, src, row_b);
                    } else {
                        const auto* f16 = reinterpret_cast<const uint16_t*>(src);
                        for (int j = 0; j < H; ++j) dst[j] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(f16[j]));
                    }
                }
                rt_->h2d(d_embed_stage_, h_embed_stage_, (size_t)nr * row_b);
                uint8_t* dst_hc = static_cast<uint8_t*>(h) + (size_t)r0 * (size_t)hcH * 2u;
                rt_->launch(K("dsv41_embed_expand"), (uint32_t)(H / 16), (uint32_t)nr, 1, 16, 1, 1,
                            d_embed_seq_ids_, d_embed_stage_, dst_hc, H);
                if (r0 + nr < Sin) rt_->sync();
            }
        } else {
            rt_->launch(K("dsv41_embed_expand"), (uint32_t)(H / 16), (uint32_t)Sin, 1, 16, 1, 1, d_ids, embed_, h, H);
        }
    }

    void* d_iw = nullptr;   // [continuing table | fresh table]
    const size_t iw_bytes = o_iwf - o_iwc + iwf_b;
    if (iwc_b + iwf_b > 0) {
        int32_t* iw = (int32_t*)(hs + o_iwc);
        if (cont_rows > 0 && S == 1) {
            dsv41_slot_win_indices(start_pos, win, iw);
        } else if (cont_rows > 0) {
            std::fill(iw, iw + (size_t)S * nw, -1);
            for (int t = 0; t < S; ++t) {
                const int pos_t = start_pos + t;
                const int p0 = std::max(0, pos_t - win + 1);
                int col = 0;
                for (int p = p0; p <= pos_t; ++p, ++col) {
                    iw[(size_t)t * nw + col] = (p < start_pos) ? (p % win) : (win + (p - start_pos));
                }
            }
        }
        int32_t* iwf = (int32_t*)(hs + o_iwf);
        for (int t = 0; t < fresh_rows; ++t)
            for (int j = 0; j < nw; ++j) {
                const int v = std::max(t - win + 1, 0) + j;
                iwf[(size_t)t * nw + j] = v > t ? -1 : v;
            }
        d_iw = buf("idx_win", iw_bytes);
        rt_->h2d(d_iw, iw, iw_bytes);
    }
    void* const d_iw_fresh = d_iw ? (void*)((uint8_t*)d_iw + (o_iwf - o_iwc)) : nullptr;
    void* pre_a = buf("pre_a", n_in * 16), *post_a = buf("post_a", n_in * 16), *comb_a = buf("comb_a", n_in * 64);
    void* post_f = buf("post_f", n_in * 16), *comb_f = buf("comb_f", n_in * 64);
    void* xa = buf("x_a", n_in * H * 2);
    void* xn = buf("x_n", n_in * H * 2);
    void* sub = buf("x_sub", n_in * H * 2);
    // Split-D mHC partials [rows, 32, 25] FP32 for the <= 16-row decode / verify split path (51.2 KiB).
    void* hc_part = hc_split_ ? buf("hc_split", (size_t)kDsHcSplitMaxRows * kDsHcSplitMaxG * kDsHcMixVals * 4) : nullptr;

    void* d_mean_pm = nullptr;
    void* d_mean_tmp = nullptr;
    if (want_taps) {
        if (stage_has_target) {
            float* qpm = (float*)(hs + o_qpm);
            std::fill(qpm, qpm + (size_t)tap_tail * c.hc, 1.0f / (float)c.hc);
            d_mean_pm = buf("ds_mean_pm", qpm_b);
            rt_->h2d(d_mean_pm, qpm, qpm_b);
            d_mean_tmp = buf("ds_mean_tmp", (size_t)tap_tail * H * 2);
        }
        if (last_stage && dspark_.loaded) {
            const size_t mh_bytes = (size_t)tap_tail * (size_t)(n_targets * H) * 2;
            dspark_.d_main_hidden = buf("ds_main_hidden", mh_bytes, /*lendable=*/false);   // read by dspark_propose()
            dspark_.main_hidden_cap = mh_bytes;
            dspark_.main_hidden_rows = tap_tail;
            dspark_.main_hidden_pos0 = start_pos + tap_row0;
            // Fail-closed import of every DSpark target layer residing on earlier pipeline stages
            bool need_prior_tap = false;
            for (int tl : c.dspark_target_layers) if (tl < lb_) need_prior_tap = true;
            if (need_prior_tap && link_in) {
                if (io->dspark_tail != tap_tail) throw std::runtime_error("Fail-closed: mismatched DSpark stage taps from earlier stage");
                for (int ti = 0; ti < n_targets; ++ti) {
                    if (c.dspark_target_layers[(size_t)ti] >= lb_) continue;
                    if (!((io->dspark_link_mask >> ti) & 1u))
                        throw std::runtime_error("Fail-closed: DSpark target tap " + std::to_string(ti) + " missing from the stage link");
                    rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((H + 255) / 256), (uint32_t)tap_tail, 1u, 256u, 1u, 1u,
                                inbox_.dev + inbox_.taps + (size_t)ti * kMaxVerify * H * 2, dspark_.d_main_hidden,
                                tap_tail, H, 0, n_targets * H, ti * H, H);
                }
            } else if (need_prior_tap) {
                if (first || !io || io->dspark_tail != tap_tail || (int)io->dspark_taps.size() != n_targets) {
                    throw std::runtime_error("Fail-closed: missing or mismatched DSpark stage taps from earlier stage");
                }
                for (int ti = 0; ti < n_targets; ++ti) {
                    if (c.dspark_target_layers[(size_t)ti] >= lb_) continue;
                    const size_t exp_elems = (size_t)tap_tail * (size_t)H;
                    if (io->dspark_taps[(size_t)ti].size() != exp_elems) {
                        throw std::runtime_error("Fail-closed: DSpark target tap " + std::to_string(ti) + " missing or truncated");
                    }
                    void* imp = buf("ds_tap_imp", exp_elems * 2);
                    rt_->h2d(imp, io->dspark_taps[(size_t)ti].data(), exp_elems * 2);
                    rt_->sync();
                    rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((H + 255) / 256), (uint32_t)tap_tail, 1u, 256u, 1u, 1u,
                                imp, dspark_.d_main_hidden, tap_tail, H, 0, n_targets * H, ti * H, H);
                }
            }
        } else if (!last_stage && io && first) {
            io->dspark_tail = tap_tail;
            io->dspark_taps.assign((size_t)n_targets, {});
        }
    }

    // XE_DSV41_PROF=1 with XE_SERVE_TS_PROFILE=1: per-kernel GPU times of the attention blocks of this call.
    const bool attn_ts = prof_ && rt_->ts_enabled_;
    if (attn_ts) { rt_->sync(); rt_->ts_begin(); rt_->ts_recording_ = false; }
    const double prologue_ms = pms(tcall0);   // host time before the first layer (reported by XE_DSV41_TS_CALL)
    if (phase == DsExecPhase::Prefill && tap_tail == 0) dspark_.main_hidden_rows = 0;   // the last layer ran no row yet
    std::vector<uint16_t> tap(opt_.capture_taps ? (size_t)hcH : 0);
    int cur = row_in;        // first row of the call the stream buffers still hold
    bool ran_all = true;     // every layer of this stage ran at least the last row of the call
    struct PrefetchScope {
        DeepseekV41Model* m = nullptr;
        bool active = false;
        ~PrefetchScope() {
            if (!active) return;
            try {
                if (std::uncaught_exceptions() > 0) m->abort_prefetches();
                else m->release_all_prefetches();
            } catch (...) {}
        }
    } pf_scope;
    if (phase == DsExecPhase::Prefill && S >= 512 && async_prefetch_ && exl3_ && !dry_) {
        ensure_prefetcher();
        if (prefetcher_) {
            pf_scope.m = this;
            pf_scope.active = true;
        }
    }
    for (int l = lb_; l < le_; ++l) {
        if (abort_fn && *abort_fn && opt_.ep_size <= 1 && phase == DsExecPhase::Prefill && S > 64 && (*abort_fn)()) {
            rt_->sync();
            return -2;
        }
        Layer& y = L_[(size_t)l];
        // Queries are rows [rq, S). A kv-source layer also projects the rows [rx, rq) before them into its compressed KV
        // and index keys; they leave the stream after it. With no row left, no later layer has one either.
        const DsYocoStageRows::Layer& lr = rows.layers[(size_t)(l - lb_)];
        const int rq = lr.q, rx = lr.x;
        if (rx >= S) { ran_all = false; break; }
        if (pf_scope.active && l + 1 < le_ && (S - rows.layers[(size_t)(l + 1 - lb_)].q) >= 512) {
            prefetch_layer_for_prefill(l + 1);
        }
        // Selective decode/verify lookahead for layer l+1 runs while layer l computes: no GPU sync, no extra matmul,
        // only previously accepted routed experts that are cold in both tiers, capped to the tiny staging slice.
        if ((phase == DsExecPhase::Decode || phase == DsExecPhase::Verify) && dec_lookahead_ && l + 1 < le_)
            issue_decode_lookahead(l + 1);
        const int Sx = S - rx, Sq = S - rq;
        const size_t ox = (size_t)(rx - row_in), oq = (size_t)(rq - row_in);
        void* const h_q = (uint8_t*)h + oq * hcH * 2;
        void* const xa_x = (uint8_t*)xa + ox * H * 2, *const xn_x = (uint8_t*)xn + ox * H * 2;
        void* const xa_q = (uint8_t*)xa + oq * H * 2, *const xn_q = (uint8_t*)xn + oq * H * 2;
        void* const sub_q = (uint8_t*)sub + oq * H * 2;
        void* const pre_q = (uint8_t*)pre_a + oq * 16;
        void* const post_aq = (uint8_t*)post_a + oq * 16, *const comb_aq = (uint8_t*)comb_a + oq * 64;
        void* const post_fq = (uint8_t*)post_f + oq * 16, *const comb_fq = (uint8_t*)comb_f + oq * 64;
        const bool dbg_full = opt_.capture_taps && start_pos == 0 && l == 1;
        if (y.engram >= 0) {
            if (rx != 0 || rq != 0)
                throw std::runtime_error("Fail-closed: deepseek_v41 Engram layer " + std::to_string(l) + " cannot skip prompt rows");
            if (dbg_full) dbg_row("layer1.engram.in_full", h, 0, S * hcH);
            const auto te0 = pclock::now();
            engram(y.engram, h, S, erows, epref.get());
            if (prof_) { rt_->sync(); prof_acc_.engram += pms(te0); }
            if (dbg_full) dbg_row("layer1.engram.out_full", h, 0, S * hcH);
        }
        if (want_taps) {
            for (int ti = 0; ti < n_targets; ++ti) {
                if (c.dspark_target_layers[(size_t)ti] != l) continue;
                rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)tap_tail, 1, 16, 1, 1,
                            (uint8_t*)h + (size_t)(tap_row0 - row_in) * hcH * 2, d_mean_pm, d_mean_tmp, H);
                if (last_stage && dspark_.loaded) {
                    rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((H + 255) / 256), (uint32_t)tap_tail, 1u, 256u, 1u, 1u,
                                d_mean_tmp, dspark_.d_main_hidden, tap_tail, H, 0, n_targets * H, ti * H, H);
                } else if (!last_stage && io && link_out) {
                    push_taps(*io, ti, d_mean_tmp, tap_tail);
                } else if (!last_stage && io) {
                    // in-order list: this copy finishes before the next target's hc_pre rewrites d_mean_tmp, and the
                    // sync of export_shared() completes it before the next stage reads the vector
                    io->dspark_tail = tap_tail;
                    if ((int)io->dspark_taps.size() != n_targets) io->dspark_taps.resize((size_t)n_targets);
                    io->dspark_taps[(size_t)ti].resize((size_t)tap_tail * H);
                    rt_->d2h(io->dspark_taps[(size_t)ti].data(), d_mean_tmp, (size_t)tap_tail * H * 2);
                }
            }
        }
        // attention sub-block
        auto th0 = pclock::now();
        auto mix = [&](void* fn, void* scale, void* base, void* pre, void* post, void* comb) {
            const Dsv41HcMixKind mk = dsv41_pick_hc_mix(Sq, hc_split_);
            if (mk == Dsv41HcMixKind::Split) {
                // All decode, verify and DSpark row counts (1..16): split across all 32 Xe2 cores, bit-exact.
                static const bool use_hc_b8 = ds_parse_switch("XE_HC_BATCH", std::getenv("XE_HC_BATCH"), true);
                bool launched_b8 = false;
                if (use_hc_b8 && (hcH % 4 == 0)) {
                    if (auto kb8 = rt_->try_get_kernel(mod_, "dsv41_hc_mix_split_p1_b8")) {
                        constexpr int hg = (int)kDsHcSplitG;
                        for (int t0 = 0; t0 < Sq; t0 += 8) {
                            const int tr = std::min(8, Sq - t0);
                            const void* h_qr = static_cast<const uint8_t*>(h_q) + (size_t)t0 * (size_t)hcH * 2u;
                            void* part_r = static_cast<uint8_t*>(hc_part) + (size_t)t0 * (size_t)hg * (size_t)kDsHcMixVals * 4u;
                            rt_->launch(kb8, (uint32_t)hg, 1u, 1u, 256u, 1u, 1u,
                                        h_qr, fn, part_r, hcH, hg, tr);
                        }
                        launched_b8 = true;
                    }
                }
                if (!launched_b8) {
                    rt_->launch(K("dsv41_hc_mix_split_p1"), kDsHcSplitG, (uint32_t)Sq, 1, 256, 1, 1,
                                h_q, fn, hc_part, hcH, (int)kDsHcSplitG);
                }
                rt_->launch(K("dsv41_hc_mix_split_p2"), (uint32_t)Sq, 1, 1, 32, 1, 1,
                            hc_part, scale, base, pre, post, comb, hcH, c.norm_eps, c.hc_eps, c.sinkhorn, (int)kDsHcSplitG);
            } else if (mk == Dsv41HcMixKind::SinkhornX4) {
                rt_->launch(K("dsv41_hc_mix_sinkhorn_x4"), (uint32_t)((Sq + 3) / 4), 1, 1, 256, 1, 1,
                            h_q, fn, scale, base, pre, post, comb, hcH, c.norm_eps, c.hc_eps, c.sinkhorn, Sq);
            } else {
                rt_->launch(K("dsv41_hc_mix_sinkhorn"), (uint32_t)Sq, 1, 1, 256, 1, 1,
                            h_q, fn, scale, base, pre, post, comb, hcH, c.norm_eps, c.hc_eps, c.sinkhorn);
            }
        };
        if (Sq > 0) mix(y.hc_attn_fn, y.hc_attn_scale, y.hc_attn_base, pre_q, post_aq, comb_aq);
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)Sx, 1, 16, 1, 1,
                    (uint8_t*)h + ox * hcH * 2, (uint8_t*)pm + ox * c.hc * 4, xa_x, H);
        rmsnorm(xa_x, y.attn_norm, xn_x, Sx, H);
        if (prof_) { rt_->sync(); prof_acc_.hc += pms(th0); }
        const auto ta0 = pclock::now();
        const bool dbg = opt_.capture_taps && start_pos == 0 && l < 3 && Sq > 0;
        const std::string lk = dbg ? "layer" + std::to_string(l) : std::string();
        if (dbg) { dbg_row(lk + ".attn.in_last", xn_q, Sq - 1, H); dbg_row(lk + ".attn.in_full", xn_q, 0, Sq * H); }
        if (attn_ts) rt_->ts_recording_ = true;
        attention(l, xn_x, sub_q, Sx, start_pos + rx, AttnQuery{rq - rx, lr.fresh, lr.fresh ? d_iw_fresh : d_iw, nw, n_a},
                  for_verify);
        if (attn_ts) rt_->ts_recording_ = false;
        if (prof_) { rt_->sync(); prof_acc_.attn += pms(ta0); }
        cur = rq;
        if (Sq == 0) { ran_all = false; break; }   // this chunk only fed the layer's compressed KV
        th0 = pclock::now();
        if (dbg) dbg_row(lk + ".attn.out_last", sub_q, Sq - 1, H);
        if (dbg && l == 1) dbg_row(lk + ".attn.out_full", sub_q, 0, Sq * H);
        rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)Sq, 1, 16, 1, 1, sub_q, h_q, post_aq, comb_aq, h_q, H);
        // FFN sub-block
        mix(y.hc_ffn_fn, y.hc_ffn_scale, y.hc_ffn_base, (uint8_t*)pm_next + oq * c.hc * 4, post_fq, comb_fq);
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)Sq, 1, 16, 1, 1, h_q, pre_q, xa_q, H);
        rmsnorm(xa_q, y.ffn_norm, xn_q, Sq, H);
        if (prof_) { rt_->sync(); prof_acc_.hc += pms(th0); }
        if (dbg) dbg_row(lk + ".ffn.in_last", xn_q, Sq - 1, H);
        if (dbg && l == 1) dbg_row(lk + ".ffn.in_full", xn_q, 0, Sq * H);
        moe(y, l, xn_q, sub_q, Sq, phase);
        if (pf_scope.active) release_prefetch_layer(l);
        th0 = pclock::now();
        if (dbg) dbg_row(lk + ".ffn.out_last", sub_q, Sq - 1, H);
        if (dbg && l == 1) dbg_row(lk + ".ffn.out_full", sub_q, 0, Sq * H);
        rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)Sq, 1, 16, 1, 1, sub_q, h_q, post_fq, comb_fq, h_q, H);
        if (prof_) { rt_->sync(); prof_acc_.hc += pms(th0); }
        std::swap(pm, pm_next);
        if (opt_.capture_taps && start_pos == 0 && l <= 1) dbg_row("layer" + std::to_string(l) + ".out_full", h_q, 0, Sq * hcH);
        if (opt_.capture_taps) {
            rt_->d2h(tap.data(), (uint8_t*)h + (size_t)(S - 1 - row_in) * hcH * 2, (size_t)hcH * 2);
            rt_->sync();
            auto& o = taps_[(size_t)l];
            o.resize((size_t)hcH);
            for (int i = 0; i < hcH; ++i) {
                const uint32_t u = (uint32_t)tap[(size_t)i] << 16;
                std::memcpy(&o[(size_t)i], &u, 4);
            }
        }
    }
    if (attn_ts) {
        rt_->sync();
        rt_->ts_recording_ = true;
        char tag[64];
        std::snprintf(tag, sizeof(tag), "dsv41-attn st=%d ph=%c S=%d pos=%d", lb_ == 0 ? 0 : 1, "PDVX"[(int)phase], S, start_pos);
        rt_->ts_dump(tag, prof_acc_.attn);
    }
    auto prof_print = [&]() {
        if (!prof_) return;
        const auto& a = prof_acc_;
        const double moe = a.router + a.shared + a.group + a.resid + a.comp;
        std::fprintf(stderr, "[dsv41-prof] st=%d ph=%c S=%d pos=%d total=%.2f | engram=%.2f hc=%.2f attn=%.2f moe=%.2f "
                     "(router=%.2f shared=%.2f group=%.2f resid=%.2f comp=%.2f) xfer=%.3f head=%.2f | l1=%llu l2=%llu nvme=%llu\n",
                     lb_ == 0 ? 0 : 1, "PDVX"[(int)phase], S, start_pos, pms(tcall0), a.engram, a.hc, a.attn, moe,
                     a.router, a.shared, a.group, a.resid, a.comp, a.xfer, a.head,
                     (unsigned long long)(tc_.vram_hit - tcall_tc.vram_hit), (unsigned long long)(tc_.host_hit - tcall_tc.host_hit),
                     (unsigned long long)(tc_.ckpt_read - tcall_tc.ckpt_read));
        std::fprintf(stderr, "[dsv41-prof-resid] st=%d ph=%c S=%d pos=%d resid=%.2f | dem=%.2f + d2h=%.2f (%llu) prom=%.2f (%llu, %llu streamed) "
                     "cold=%.2f (%llu, %llu streamed) save=%.2f (%llu)\n",
                     lb_ == 0 ? 0 : 1, "PDVX"[(int)phase], S, start_pos, a.resid, a.r_dem, a.r_dem2, (unsigned long long)a.n_dem,
                     a.r_prom, (unsigned long long)a.n_prom, (unsigned long long)a.n_stream, a.r_cold, (unsigned long long)a.n_cold,
                     (unsigned long long)a.n_cold_stream, a.r_save, (unsigned long long)a.n_save);
        std::fprintf(stderr, "[dsv41-prof-attn] st=%d ph=%c S=%d pos=%d attn=%.2f | kv=%.2f cmp=%.2f qp=%.2f ixq=%.2f "
                     "ixs=%.2f ixt=%.2f sa=%.2f wo=%.2f\n",
                     lb_ == 0 ? 0 : 1, "PDVX"[(int)phase], S, start_pos, a.attn, a.a_kv, a.a_cmp, a.a_qp, a.a_ixq,
                     a.a_ixs, a.a_ixt, a.a_sa, a.a_wo);
    };
    auto ts_finish = [&]() {
        if (!call_ts) return;
        rt_->sync();
        char tag[96];
        std::snprintf(tag, sizeof(tag), "dsv41-call st=%d ph=%c S=%d pos=%d prologue=%.3fms", lb_, "PDVX"[(int)phase], S,
                      start_pos, prologue_ms);
        rt_->ts_dump(tag, pms(tcall0));
    };
    if (!last_stage) {
        const auto tx0 = pclock::now();
        io->start_pos = start_pos;
        io->row0 = 0;
        if (link_out) {
            export_link(*io, S, h, pm);
        } else {
            io->on_device = false;
            // The next stage reads the rows its first layer runs, or every row when that layer still has to project
            // them into its compressed KV.
            const int row_out = rows.out;
            if (row_out < cur || (row_out < S && !ran_all))
                throw std::runtime_error("Fail-closed: deepseek_v41 stage ending at layer " + std::to_string(le_) +
                                         " does not hold the rows the next stage reads");
            io->row0 = row_out;
            export_shared(*io, S, h, pm, row_in);
        }
        prof_acc_.xfer += pms(tx0);
        ts_finish();
        if (for_verify) {
            last_verify_start_pos_ = start_pos;
            last_verify_len_ = S;
        } else {
            last_verify_start_pos_ = -1;
            last_verify_len_ = 0;
        }
        pos_ = start_pos + S;
        prof_print();
        return -1;
    }
    if (out_mode == DsOutputMode::None) {
        // Intermediate prefill chunk or the EP peer rank (no head): skip final collapse, RMSNorm, LM head and argmax.
        // A verify call still records its span so rollback() can restore this rank's caches identically.
        if (for_verify) {
            last_verify_start_pos_ = start_pos;
            last_verify_len_ = S;
        } else {
            last_verify_start_pos_ = -1;
            last_verify_len_ = 0;
        }
        pos_ = start_pos + S;
        // A linked call returns drained: this list waited for every earlier stage's hand-off event, so syncing it
        // retires their lists too (their staging buffers and link events are reused by the next call).
        if (prof_ || link_in) rt_->sync();
        ts_finish();
        prof_print();
        return -1;
    }
    const auto thd0 = pclock::now();
    // collapse either all S positions (verify) or the last position, final norm, fp32 head
    const int n_out = (out_mode == DsOutputMode::All && logits != nullptr) ? S : 1;
    const int out_row0 = S - n_out;
    if (!ran_all || out_row0 < cur)
        throw std::runtime_error("Fail-closed: deepseek_v41 output rows were not run by every layer of the last stage");
    void* last = buf("last", (size_t)n_out * H * 2);
    void* lastn = buf("lastn", (size_t)n_out * H * 2);
    rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)n_out, 1, 16, 1, 1,
                (uint8_t*)h + (size_t)(out_row0 - row_in) * hcH * 2,
                (uint8_t*)pm + (size_t)(out_row0 - row_in) * c.hc * 4, last, H);
    rmsnorm(last, final_norm_, lastn, n_out, H);
    void* lg = buf("logits", (size_t)n_out * c.vocab * 4);
    const size_t head_begin = rt_->ts_cursor_;
    if (head_exl3_.w_pack != nullptr) {
        exl3_linear_raw(lastn, head_exl3_.w_pack, head_exl3_.suh, head_exl3_.svh, lg, n_out, c.vocab, H, head_exl3_.bits2, true);
    } else {
        bf16_linear(lastn, head_, lg, n_out, c.vocab, H, true);
    }
    if (S == 1 && rt_->ts_mbu_active()) {
        const size_t bytes = head_exl3_.w_pack ? exl3_weight_bytes(H, c.vocab, head_exl3_.bits2) : size_t(c.vocab) * H * 2;
        rt_->ts_mbu_.push_back({head_begin, rt_->ts_cursor_, "lm_head", bytes});
    }
    // Per-row GPU argmax for every output row (24 B..64 B D2H instead of scanning S * vocab floats on the CPU).
    void* d_tok = buf("argmax", (size_t)n_out * 4);
    rt_->launch(K("dsv41_argmax_rows"), (uint32_t)n_out, 1, 1, 256, 1, 1, lg, d_tok, c.vocab);
    int32_t tok = 0;
    rt_->d2h(&tok, (uint8_t*)d_tok + (size_t)(n_out - 1) * 4, 4);
    if (out_mode == DsOutputMode::All) {
        last_row_argmax_.resize((size_t)n_out);
        rt_->d2h(last_row_argmax_.data(), d_tok, (size_t)n_out * 4);
    }
    if (logits) {
        logits->resize((size_t)n_out * c.vocab);
        rt_->d2h(logits->data(), lg, (size_t)n_out * c.vocab * 4);
    }
    rt_->sync();
    prof_acc_.head += pms(thd0);
    ts_finish();
    if (for_verify) {
        last_verify_start_pos_ = start_pos;
        last_verify_len_ = S;
    } else {
        last_verify_start_pos_ = -1;
        last_verify_len_ = 0;
    }
    pos_ = start_pos + S;
    prof_print();
    return tok;
}

void DeepseekV41Model::commit_route_journal(uint32_t accepted_rows) {
    // Update selective lookahead history from the accepted rows only (rejected draft rows never enter it).
    std::vector<int> touched;
    for (const auto& h : route_journal_.hits()) {
        if (h.layer < 0 || h.layer >= (int)prev_routed_.size()) continue;
        if (std::find(touched.begin(), touched.end(), h.layer) == touched.end()) touched.push_back(h.layer);
    }
    for (int l : touched) prev_routed_[(size_t)l].clear();
    for (const auto& h : route_journal_.hits()) {
        if (h.layer < 0 || h.layer >= (int)prev_routed_.size() || h.expert < 0) continue;
        if ((h.rows & accepted_rows) == 0) continue;
        auto& v = prev_routed_[(size_t)h.layer];
        if (std::find(v.begin(), v.end(), h.expert) == v.end()) v.push_back(h.expert);
    }
    for (int l : touched) std::sort(prev_routed_[(size_t)l].begin(), prev_routed_[(size_t)l].end());
    route_journal_.commit(accepted_rows, [&](int pool, int key) {
        if (pool < 0 || pool >= (int)expert_pools_.size()) return;
        ExpertPool& ep = expert_pools_[(size_t)pool];
        if (ep.vram_idx) ep.vram_idx->note_hit(key, ep.dec.pol.decay);
    });
    route_journal_live_ = false;
}

void DeepseekV41Model::rollback(int keep_pos) {
    // Commit accepted-row-only durable LFU hits (rows [0, kept) of the verify call) before any early return.
    if (route_journal_live_ && last_verify_start_pos_ >= 0) {
        const int kept = std::clamp(keep_pos - last_verify_start_pos_, 0, last_verify_len_);
        commit_route_journal(kept >= 32 ? 0xFFFFFFFFu : ((1u << kept) - 1u));
    }
    if (keep_pos == pos_) return;
    if (last_verify_start_pos_ < 0 || keep_pos < last_verify_start_pos_ || keep_pos > last_verify_start_pos_ + last_verify_len_) {
        throw std::runtime_error("deepseek_v41: invalid rollback keep_pos=" + std::to_string(keep_pos));
    }
    const auto& c = cfg_;
    const int win = c.window, hd = c.head_dim;
    const int sp = last_verify_start_pos_, S = last_verify_len_;
    for (int l = lb_; l < le_; ++l) {
        Layer& y = L_[(size_t)l];
        for (int p = keep_pos; p < sp + S; ++p) {
            const int slot = p % win;
            const int run = std::min(sp + S - p, win - slot);
            const int off_b = p - sp;
            rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2,
                     (uint8_t*)y.win_kv_bak + (size_t)off_b * hd * 2, (size_t)run * hd * 2);
            p += run - 1;
        }
        if (y.kv_src && y.ratio > 1) {
            const int r = y.ratio;
            const int rem_keep = keep_pos % r;
            const int base_p = keep_pos - rem_keep;
            for (int j = 0; j < rem_keep; ++j) {
                const int p = base_p + j;
                if (p < sp) {
                    const int bslot = p % r;
                    rt_->d2d((uint8_t*)y.c_state_kv + (size_t)j * hd * 4,
                             (uint8_t*)y.c_state_kv_bak + (size_t)bslot * hd * 4, (size_t)hd * 4);
                    rt_->d2d((uint8_t*)y.c_state_sc + (size_t)j * hd * 4,
                             (uint8_t*)y.c_state_sc_bak + (size_t)bslot * hd * 4, (size_t)hd * 4);
                } else {
                    const int vrow = p - sp;
                    rt_->d2d((uint8_t*)y.c_state_kv + (size_t)j * hd * 4,
                             (uint8_t*)y.c_verify_kv + (size_t)vrow * hd * 4, (size_t)hd * 4);
                    rt_->d2d((uint8_t*)y.c_state_sc + (size_t)j * hd * 4,
                             (uint8_t*)y.c_verify_sc + (size_t)vrow * hd * 4, (size_t)hd * 4);
                }
            }
        }
    }
    for (auto& kv : exported_) {
        const int owner = kv.first / 2;
        const int r = (owner >= 0 && owner < c.n_layers && c.compress_ratios[(size_t)owner] > 0)
            ? c.compress_ratios[(size_t)owner] : 1;
        kv.second = std::min(kv.second, keep_pos / r);
    }
    if ((int)ehash_.history.size() > keep_pos) ehash_.history.resize((size_t)keep_pos);
    pos_ = keep_pos;
    last_verify_start_pos_ = -1;
    last_verify_len_ = 0;
}

static void read_tensor_row_bf16(const TensorView* tv, int row, int cols, uint16_t* dst) {
    const uint8_t* src = tv->data + (size_t)row * (size_t)cols * 2;
    if (tv->dtype == "BF16") {
        std::memcpy(dst, src, (size_t)cols * 2);
    } else {
        const auto* f16 = reinterpret_cast<const uint16_t*>(src);
        for (int i = 0; i < cols; ++i) dst[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(f16[i]));
    }
}

void DeepseekV41Model::dspark_seed_prefill(int prompt_len) {
    if (!dspark_.loaded) return;
    if (num_slots_ > 1 || active_slot_ != 0) throw std::runtime_error("Fail-closed: DSpark requires single-slot mode");
    const auto& c = cfg_;
    const int H = c.H, hd = c.head_dim, win = c.window;
    const int n_rows = dspark_.main_hidden_rows;
    const int pos0 = dspark_.main_hidden_pos0;
    if (n_rows <= 0 || pos0 + n_rows != prompt_len) {
        throw std::runtime_error("deepseek_v41: dspark_seed_prefill called without matching prefill main_hidden");
    }
    void* mx_raw = buf("ds_mx_raw", (size_t)n_rows * H * 2);
    void* mx = buf("ds_mx", (size_t)n_rows * H * 2);
    ds_linear_bf16in(dspark_.d_main_hidden, dspark_.main_proj, mx_raw, n_rows);
    rmsnorm(mx_raw, dspark_.main_norm, mx, n_rows, H);
    void* kvr = buf("at_kvr", (size_t)n_rows * hd * 2);
    void* kv = buf("at_kv", (size_t)n_rows * hd * 2);
    for (int m = 0; m < c.dspark_n_layers; ++m) {
        Layer& y = dspark_.layers[(size_t)m];
        ds_linear_bf16in(mx, y.wkv, kvr, n_rows);
        rmsnorm(kvr, y.kv_norm, kv, n_rows, hd);
        rope(kv, rope_main_, n_rows, hd, 1, pos0, 1, false);
        act_qdq(kv, n_rows, hd);
        for (int j = 0; j < n_rows; ++j) {
            const int p = pos0 + j;
            const int slot = p % win;
            const int run = std::min(n_rows - j, win - slot);
            rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2,
                     (uint8_t*)kv + (size_t)j * hd * 2, (size_t)run * hd * 2);
            j += run - 1;
        }
    }
    rt_->sync();
}

void DeepseekV41Model::dspark_ingest_hidden(int n_acc, int acc_start_pos) {
    if (!dspark_.loaded || n_acc <= 0) return;
    if (num_slots_ > 1 || active_slot_ != 0) throw std::runtime_error("Fail-closed: DSpark requires single-slot mode");
    const auto& c = cfg_;
    const int H = c.H, hd = c.head_dim, win = c.window;
    if (n_acc > dspark_.main_hidden_rows || acc_start_pos != dspark_.main_hidden_pos0) {
        throw std::runtime_error("deepseek_v41: dspark_ingest_hidden main_hidden mismatch");
    }
    void* mx_raw = buf("ds_mx_raw", (size_t)n_acc * H * 2);
    void* mx = buf("ds_mx", (size_t)n_acc * H * 2);
    ds_linear_bf16in(dspark_.d_main_hidden, dspark_.main_proj, mx_raw, n_acc);
    rmsnorm(mx_raw, dspark_.main_norm, mx, n_acc, H);
    void* kvr = buf("at_kvr", (size_t)n_acc * hd * 2);
    void* kv = buf("at_kv", (size_t)n_acc * hd * 2);
    for (int m = 0; m < c.dspark_n_layers; ++m) {
        Layer& y = dspark_.layers[(size_t)m];
        ds_linear_bf16in(mx, y.wkv, kvr, n_acc);
        rmsnorm(kvr, y.kv_norm, kv, n_acc, hd);
        rope(kv, rope_main_, n_acc, hd, 1, acc_start_pos, 1, false);
        act_qdq(kv, n_acc, hd);
        for (int j = 0; j < n_acc; ++j) {
            const int p = acc_start_pos + j;
            const int slot = p % win;
            const int run = std::min(n_acc - j, win - slot);
            rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2,
                     (uint8_t*)kv + (size_t)j * hd * 2, (size_t)run * hd * 2);
            j += run - 1;
        }
    }
}

void DeepseekV41Model::dspark_propose(int next_tok, int n_acc, int acc_start_pos, int draft_k,
                                      const SamplingParams& sp, Sampler& sampler, bool greedy,
                                      std::vector<int>& out_drafts,
                                      std::vector<std::vector<int>>& out_q_ids,
                                      std::vector<std::vector<float>>& out_q_probs) {
    if (!dspark_.loaded) throw std::runtime_error("deepseek_v41: dspark_propose called without loaded DSpark weights");
    if (num_slots_ > 1 || active_slot_ != 0) throw std::runtime_error("Fail-closed: DSpark requires single-slot mode");
    const auto& c = cfg_;
    const int B = c.dspark_block_size;
    const int K_out = std::max(1, std::min(draft_k, B));   // block 0; chained blocks add up to kDsDsparkMaxK in all
    const int H = c.H, hcH = c.hc * H, win = c.window, V = c.vocab, mr = c.dspark_markov_rank, hd = c.head_dim;
    const int pos_next = acc_start_pos + n_acc;
    dspark_info_ = DsDsparkProposeInfo{};
    // Read per call like the gate below. Parsed (and failing closed) even when the request fits one block.
    const DsDsparkChain chain = ds_dspark_chain_resolve(std::getenv("XE_DSPARK_CHAIN"), std::getenv("XE_DSPARK_CHAIN_CUM"),
                                                        draft_k, B);
    if (pos_next + B > opt_.max_seq_len) {
        out_drafts.clear();
        out_q_ids.clear();
        out_q_probs.clear();
        return;
    }

    using pclock = std::chrono::steady_clock;
    auto pms = [](pclock::time_point a) { return std::chrono::duration<double, std::milli>(pclock::now() - a).count(); };
    const auto tp0 = pclock::now();
    double t_kv = 0, t_blocks = 0, t_head = 0, t_markov = 0;
    // 1. Update each MTP layer's win_kv with all n_acc newly accepted backbone hidden states. Right after prefill
    // n_acc == 0: there is nothing to ingest, and a profiling sync here would only wait on any still-pending
    // prefill/verify queue work, reporting it as a 350+ ms "kv" spike on the first draft.
    if (n_acc > 0) {
        dspark_ingest_hidden(n_acc, acc_start_pos);
        if (prof_) { rt_->sync(); t_kv = pms(tp0); }
    }

    const bool markov_gpu = !(std::getenv("XE_DSV41_MARKOV_CPU") && std::string(std::getenv("XE_DSV41_MARKOV_CPU")) == "1");
    std::vector<float> base_logits;
    bool offloading = false;
    for (const auto& ep : expert_pools_) if (ep.vram_idx) offloading = true;
    // Read per call: a test or a tuning run changes the variables between prompts.
    DsConfGate gate = ds_conf_gate(offloading, std::getenv("XE_DSPARK_CONF"), std::getenv("XE_DSPARK_CONF_CUM"),
                                   std::getenv("XE_DSPARK_CONF_TEMP"));
    const bool has_conf = (int)dspark_.conf_w.size() == H + mr;
    const bool use_conf = gate.active() && has_conf;
    // A chained proposal reads the confidence of every draft so gate.cum is the acceptance product of all of them.
    const bool chain_conf = chain.on && has_conf;
    const bool read_conf = use_conf || chain_conf;

    // Chained blocks: per MTP layer, the draft KV of every block (ds_chain_kv) and the ring rows they replace while a
    // later block runs (ds_chain_bak), both [chain_rows, head_dim] bf16 per layer.
    const int chain_rows = chain.on ? ds_dspark_chain_rows(B) : 0;
    void* d_chain_kv = chain.on ? buf("ds_chain_kv", (size_t)c.dspark_n_layers * chain_rows * hd * 2) : nullptr;
    void* d_chain_bak = chain.on ? buf("ds_chain_bak", (size_t)c.dspark_n_layers * chain_rows * hd * 2) : nullptr;
    auto ring_rows = [&](void* ring, int p0, int n, uint8_t* lin, bool to_ring) {
        for (int j = 0; j < n;) {
            const int p = p0 + j, slot = p % win, run = std::min(n - j, win - slot);
            uint8_t* r = (uint8_t*)ring + (size_t)slot * hd * 2;
            uint8_t* l = lin + (size_t)j * hd * 2;
            if (to_ring) rt_->d2d(r, l, (size_t)run * hd * 2);
            else rt_->d2d(l, r, (size_t)run * hd * 2);
            j += run;
        }
    };
    auto chain_lin = [&](void* base, int m, int row) {
        return (uint8_t*)base + ((size_t)m * chain_rows + (size_t)row) * hd * 2;
    };

    // 2-4. One draft block: h = [anchor, noise, .., noise] x hc copies at positions pos_blk .. pos_blk + B - 1, the
    //      3 DSpark MTP transformer blocks, then collapse + out_norm + the shared LM head for all B rows. The window
    //      index list is [0 .. min(win, pos_blk) - 1, win .. win + B - 1] (non-causal). No host staging, no sync: the
    //      anchor's row comes from the device embedding (first stage) or one H-row copy from the mmap.
    void* h = buf("ds_h_a", (size_t)B * hcH * 2);
    void* h2 = buf("ds_h_b", (size_t)B * hcH * 2);
    void* pm = buf("ds_pm_a", (size_t)B * c.hc * 4);
    void* pm_next = buf("ds_pm_b", (size_t)B * c.hc * 4);
    void* d_iw = buf("ds_idx_win", (size_t)B * (win + B) * 4);   // sized for the largest nw: never regrows
    void* pre_a = buf("pre_a", (size_t)B * 16), *post_a = buf("post_a", (size_t)B * 16), *comb_a = buf("comb_a", (size_t)B * 64);
    void* post_f = buf("post_f", (size_t)B * 16), *comb_f = buf("comb_f", (size_t)B * 64);
    void* xa = buf("x_a", (size_t)B * H * 2);
    void* xn = buf("x_n", (size_t)B * H * 2);
    void* sub = buf("x_sub", (size_t)B * H * 2);
    void* x_col = buf("ds_xcol", (size_t)B * H * 2);
    void* x_nrm = buf("ds_xnrm", (size_t)B * H * 2);
    void* lg = buf("ds_logits", (size_t)B * V * 4);
    // Split-D mHC partials for the draft block rows (all 32 Xe2 cores, bit-exact).
    void* hc_part = (hc_split_ && B > 0 && B <= kDsHcSplitMaxRows)
        ? buf("ds_hc_split", (size_t)B * kDsHcSplitMaxG * kDsHcMixVals * 4) : nullptr;
    void* d_conf_out = read_conf ? buf("ds_xcol_dot", (size_t)B * 4) : nullptr;
    auto mix = [&](void* hcur, void* fn_, void* scale_, void* base_, void* pre_, void* post_, void* comb_) {
        if (hc_split_ && B > 0 && B <= kDsHcSplitMaxRows) {
            static const bool use_hc_b8 = ds_parse_switch("XE_HC_BATCH", std::getenv("XE_HC_BATCH"), true);
            int hc_g = (int)kDsHcSplitG;
            if (use_hc_b8 && (hcH % 4 == 0)) {
                if (auto kb8 = rt_->try_get_kernel(mod_, "dsv41_hc_mix_split_p1_b8")) {
                    hc_g = (int)kDsHcSplitG;
                    for (int t0 = 0; t0 < B; t0 += 8) {
                        const int tr = std::min(8, B - t0);
                        const void* h_qr = static_cast<const uint8_t*>(hcur) + (size_t)t0 * (size_t)hcH * 2u;
                        void* part_r = static_cast<uint8_t*>(hc_part) + (size_t)t0 * (size_t)hc_g * (size_t)kDsHcMixVals * 4u;
                        rt_->launch(kb8, (uint32_t)hc_g, 1u, 1u, 256u, 1u, 1u,
                                    h_qr, fn_, part_r, hcH, hc_g, tr);
                    }
                } else {
                    rt_->launch(K("dsv41_hc_mix_split_p1"), kDsHcSplitG, (uint32_t)B, 1, 256, 1, 1,
                                hcur, fn_, hc_part, hcH, (int)kDsHcSplitG);
                }
            } else {
                rt_->launch(K("dsv41_hc_mix_split_p1"), kDsHcSplitG, (uint32_t)B, 1, 256, 1, 1,
                            hcur, fn_, hc_part, hcH, (int)kDsHcSplitG);
            }
            rt_->launch(K("dsv41_hc_mix_split_p2"), (uint32_t)B, 1, 1, 32, 1, 1,
                        hc_part, scale_, base_, pre_, post_, comb_, hcH, c.norm_eps, c.hc_eps, c.sinkhorn, hc_g);
        } else {
            rt_->launch(K("dsv41_hc_mix_sinkhorn"), (uint32_t)B, 1, 1, 256, 1, 1,
                        hcur, fn_, scale_, base_, pre_, post_, comb_, hcH, c.norm_eps, c.hc_eps, c.sinkhorn);
        }
    };
    auto run_block = [&](int anchor_tok, int blk) {
        const int pos_blk = pos_next + blk * B;
        const int n_win = std::min(win, pos_blk);
        const int nw = n_win + B;
        const auto tb0 = pclock::now();
        const void* tok_row = nullptr;
        if (embed_) {
            tok_row = (const uint8_t*)embed_ + (size_t)anchor_tok * H * 2;
        } else {
            void* d_tok_row = buf("ds_tok_row", (size_t)H * 2);
            read_tensor_row_bf16(dspark_.embed_tv, anchor_tok, H, dspark_.h_stage);
            rt_->h2d(d_tok_row, dspark_.h_stage, (size_t)H * 2);   // h_stage is model-owned USM; the MoE router sync follows
            tok_row = d_tok_row;
        }
        rt_->launch(K("dsv41_dspark_block_init"), (uint32_t)((std::max(H, nw) + 255) / 256), (uint32_t)B, 1u, 256u, 1u, 1u,
                    tok_row, dspark_.d_noise_row, h, pm, d_iw, H, n_win, win, nw);
        for (int m = 0; m < c.dspark_n_layers; ++m) {
            Layer& y = dspark_.layers[(size_t)m];
            mix(h, y.hc_attn_fn, y.hc_attn_scale, y.hc_attn_base, pre_a, post_a, comb_a);
            rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)B, 1, 16, 1, 1, h, pm, xa, H);
            rmsnorm(xa, y.attn_norm, xn, B, H);
            dspark_attention(y, xn, sub, B, pos_blk, d_iw, nw, chain.on ? chain_lin(d_chain_kv, m, blk * B) : nullptr);
            rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)B, 1, 16, 1, 1, sub, h, post_a, comb_a, h2, H);
            std::swap(h, h2);

            mix(h, y.hc_ffn_fn, y.hc_ffn_scale, y.hc_ffn_base, pm_next, post_f, comb_f);
            rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)B, 1, 16, 1, 1, h, pre_a, xa, H);
            rmsnorm(xa, y.ffn_norm, xn, B, H);
            moe(y, -1, xn, sub, B, DsExecPhase::Draft);
            rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)B, 1, 16, 1, 1, sub, h, post_f, comb_f, h2, H);
            std::swap(h, h2);
            std::swap(pm, pm_next);
        }
        if (prof_) { rt_->sync(); t_blocks += pms(tb0); }
        const auto th0 = pclock::now();
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)B, 1, 16, 1, 1, h, pm, x_col, H);
        rmsnorm(x_col, dspark_.out_norm, x_nrm, B, H);
        if (read_conf) {
            // Confidence head H slice: one float per draft row on the GPU (no 50 KiB x_col D2H, no sync here).
            dspark_.x_part_h.resize((size_t)B);
            rt_->launch(K("dsv41_conf_dot_rows"), (uint32_t)B, 1u, 1u, 1u, 1u, 1u,
                        x_col, dspark_.d_conf_w, d_conf_out, B, H);
            rt_->d2h(dspark_.x_part_h.data(), d_conf_out, (size_t)B * 4);
        }
        if (head_exl3_.w_pack != nullptr) {
            exl3_linear_raw(x_nrm, head_exl3_.w_pack, head_exl3_.suh, head_exl3_.svh, lg, B, V, H, head_exl3_.bits2, true);
        } else {
            bf16_linear(x_nrm, head_, lg, B, V, H, true);
        }
        if (!markov_gpu) {
            base_logits.resize((size_t)B * V);
            rt_->d2h(base_logits.data(), lg, base_logits.size() * 4);
            rt_->sync();   // the CPU Markov reference path needs base_logits (and x_part_h) on the host
        }
        t_head += pms(th0);
    };

    // 5. Sequential Markov head bias + confidence-gated adaptive draft length + lossless sampling.
    //    One fused launch computes the markov_w2 GEMV, adds the lm_head logits and reduces each 2048-row chunk to its
    //    exact top-64 (the bias never goes to memory); a second merges the chunk lists. 512 B D2H per step.
    constexpr int kTop = 64;
    uint16_t* mk_emb_h = dspark_.h_stage + H;   // model-owned USM host row: read by the h2d before the step's sync
    void* d_mk_emb = buf("ds_mk_emb", (size_t)mr * 2);
    const int n_chunks = (V + 2047) / 2048;
    void* d_mk_bias = markov_gpu ? nullptr : buf("ds_mk_bias", (size_t)V * 4);
    void* d_tk_pv = markov_gpu ? buf("ds_tk_pv", (size_t)n_chunks * kTop * 4) : nullptr;
    void* d_tk_pi = markov_gpu ? buf("ds_tk_pi", (size_t)n_chunks * kTop * 4) : nullptr;
    void* d_tk_ov = markov_gpu ? buf("ds_tk_ov", (size_t)kTop * 4) : nullptr;
    void* d_tk_oi = markov_gpu ? buf("ds_tk_oi", (size_t)kTop * 4) : nullptr;
    std::vector<float> mk_bias_h(markov_gpu ? 0u : (size_t)V);
    out_drafts.clear();
    out_drafts.reserve((size_t)std::max(K_out, std::min(draft_k, kDsDsparkMaxK)));
    out_q_ids.clear();
    out_q_probs.clear();
    int prev_tok = next_tok;
    // Drafts rows [0, n_rows) of the block just run; gi0 is the proposal index of row 0 (gate position). Returns false
    // when the gate refused a row.
    auto draft_rows = [&](int gi0, int n_rows) {
        const auto tk0 = pclock::now();
        bool ok = true;
        auto conf_logit = [&](int row) {
            // Exact DSparkConfidenceHead: dot(conf_w, [x_col[row], markov_embed[row]]). The H slice comes from the
            // GPU kernel queued in run_block; the small Markov slice is added here on the host.
            double dot = (double)dspark_.x_part_h[(size_t)row];
            for (int j = 0; j < mr; ++j) {
                const uint32_t u = (uint32_t)mk_emb_h[(size_t)j] << 16;
                float fv;
                std::memcpy(&fv, &u, 4);
                dot += (double)fv * (double)dspark_.conf_w[(size_t)(H + j)];
            }
            return dot;
        };
        for (int i = 0; i < n_rows; ++i) {
            const int gi = gi0 + i;
            read_tensor_row_bf16(dspark_.markov_w1_tv, prev_tok, mr, mk_emb_h);
            const bool need_gate = read_conf && (gate.reads(gi) || chain_conf);
            int dtok = 0;
            rt_->h2d(d_mk_emb, mk_emb_h, (size_t)mr * 2);
            if (markov_gpu) {
                const float* base_row = (const float*)lg + (size_t)i * V;
                float vals[kTop];
                int idxs[kTop];
                rt_->launch(K("dsv41_markov_bias_topk64_s1"), (uint32_t)n_chunks, 1u, 1u, 256u, 1u, 1u,
                            base_row, d_mk_emb, dspark_.markov_w2, d_tk_pv, d_tk_pi, V, mr);
                rt_->launch(K("dsv41_markov_topk64_s2"), 1u, 1u, 1u, 512u, 1u, 1u,
                            d_tk_pv, d_tk_pi, d_tk_ov, d_tk_oi, n_chunks, kTop);
                rt_->d2h(vals, d_tk_ov, sizeof(vals));
                rt_->d2h(idxs, d_tk_oi, sizeof(idxs));
                rt_->sync();   // also completes the confidence dot D2H queued by run_block
                if (need_gate && !gate.admit(gi, conf_logit(i))) { ok = false; break; }
                if (greedy) {
                    dtok = std::isfinite(vals[0]) ? idxs[0] : 0;
                } else {
                    int hsz = 0;
                    while (hsz < kTop && std::isfinite(vals[hsz])) ++hsz;
                    std::vector<int> qi;
                    std::vector<float> qp;
                    dtok = sampler.sample_topk_with_probs(vals, idxs, hsz, sp, qi, qp);
                    out_q_ids.push_back(std::move(qi));
                    out_q_probs.push_back(std::move(qp));
                }
            } else {
                // Reference path (XE_DSV41_MARKOV_CPU=1): full-vocab bias to the host, exact top-64 on the CPU.
                if (need_gate && !gate.admit(gi, conf_logit(i))) { ok = false; break; }
                bf16_linear(d_mk_emb, dspark_.markov_w2, d_mk_bias, 1, V, mr, true);
                rt_->d2h(mk_bias_h.data(), d_mk_bias, (size_t)V * 4);
                rt_->sync();
                float* row = base_logits.data() + (size_t)i * V;
                for (int v = 0; v < V; ++v) row[v] += mk_bias_h[(size_t)v];

                if (greedy) {
                    float best_v = -std::numeric_limits<float>::infinity();
                    for (int v = 0; v < V; ++v) {
                        if (std::isfinite(row[v]) && row[v] > best_v) { best_v = row[v]; dtok = v; }
                    }
                } else {
                    // Extract exact top-64 logits for lossless Leviathan/Chen proposal distribution
                    struct Pair { float v; int id; };
                    Pair heap[kTop];
                    int hsz = 0;
                    bool heapified = false;
                    auto worse = [](const Pair& a, const Pair& b) { return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id); };
                    for (int v = 0; v < V; ++v) {
                        const float val = row[v];
                        if (!std::isfinite(val)) continue;
                        if (hsz < kTop) {
                            heap[hsz++] = {val, v};
                        } else {
                            if (!heapified) { std::make_heap(heap, heap + hsz, worse); heapified = true; }
                            if (val > heap[0].v) {
                                std::pop_heap(heap, heap + hsz, worse);
                                heap[hsz - 1] = {val, v};
                                std::push_heap(heap, heap + hsz, worse);
                            }
                        }
                    }
                    std::sort(heap, heap + hsz, [](const Pair& a, const Pair& b) {
                        return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
                    });
                    float vals[kTop];
                    int idxs[kTop];
                    for (int j = 0; j < hsz; ++j) { vals[j] = heap[j].v; idxs[j] = heap[j].id; }
                    std::vector<int> qi;
                    std::vector<float> qp;
                    dtok = sampler.sample_topk_with_probs(vals, idxs, hsz, sp, qi, qp);
                    out_q_ids.push_back(std::move(qi));
                    out_q_probs.push_back(std::move(qp));
                }
            }
            out_drafts.push_back(dtok);
            prev_tok = dtok;
        }
        t_markov += pms(tk0);
        return ok;
    };

    run_block(next_tok, 0);
    bool ok = draft_rows(0, K_out);
    int blocks = 1;
    // Chained blocks (XE_DSPARK_CHAIN): while the previous block was drafted whole and the running acceptance product
    // holds, draft another block anchored on the last draft. The ring of each MTP layer holds the previous blocks'
    // draft KV at their positions meanwhile; the rows it replaces are restored below.
    int patched = 0;
    while (ok) {
        const int n_next = ds_dspark_chain_next(chain, draft_k, B, blocks, (int)out_drafts.size(), chain_conf, gate.cum,
                                                pos_next, opt_.max_seq_len, win);
        if (n_next <= 0) break;
        const int p0 = pos_next + patched;   // positions of the previous block: [p0, p0 + B)
        for (int m = 0; m < c.dspark_n_layers; ++m) {
            Layer& y = dspark_.layers[(size_t)m];
            ring_rows(y.win_kv, p0, B, chain_lin(d_chain_bak, m, patched), /*to_ring=*/false);
            ring_rows(y.win_kv, p0, B, chain_lin(d_chain_kv, m, patched), /*to_ring=*/true);
        }
        patched += B;
        run_block(out_drafts.back(), blocks);
        ok = draft_rows(blocks * B, n_next);
        ++blocks;
    }
    if (patched > 0) {
        for (int m = 0; m < c.dspark_n_layers; ++m)
            ring_rows(dspark_.layers[(size_t)m].win_kv, pos_next, patched, chain_lin(d_chain_bak, m, 0), /*to_ring=*/true);
    }
    dspark_info_.blocks = blocks;
    dspark_info_.drafted = (int)out_drafts.size();
    dspark_info_.gate_stopped = !ok;
    dspark_info_.conf_known = read_conf;
    dspark_info_.cum = gate.cum;
    if (prof_) {
        std::fprintf(stderr, "[dsv41-prof] draft pos=%d n_acc=%d k=%d got=%zu blocks=%d total=%.2f | kv=%.2f blocks=%.2f head=%.2f markov=%.2f\n",
                     pos_next, n_acc, draft_k, out_drafts.size(), blocks, pms(tp0), t_kv, t_blocks, t_head, t_markov);
    }
}

void DeepseekV41Model::dbg_row(const std::string& key, const void* x, int row, int n) {
    std::vector<uint16_t> b((size_t)n);
    rt_->sync();
    rt_->d2h(b.data(), (const uint8_t*)x + (size_t)row * n * 2, (size_t)n * 2);
    rt_->sync();
    auto& o = dbg_[key];
    o.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t)b[(size_t)i] << 16;
        std::memcpy(&o[(size_t)i], &u, 4);
    }
}

std::vector<float> DeepseekV41Model::debug_moe(int l, const std::vector<uint16_t>& rows) {
    const int H = cfg_.H, n = (int)(rows.size() / (size_t)H);
    void* in = buf("dbg_in", rows.size() * 2);
    void* out = buf("dbg_out", rows.size() * 2);
    rt_->h2d(in, rows.data(), rows.size() * 2);
    rt_->sync();
    const int saved = pos_;
    pos_ = -1;   // keep the prefill gate tap untouched
    moe(L_[(size_t)l], l, in, out, n, DsExecPhase::Decode);
    pos_ = saved;
    dbg_row("dbg.moe", out, 0, n * H);
    return dbg_.at("dbg.moe");
}

std::vector<float> DeepseekV41Model::debug_attention(int l, const std::vector<uint16_t>& rows) {
    const auto& c = cfg_;
    const int H = c.H, S = (int)(rows.size() / (size_t)H);
    reset();
    void* in = buf("dbg_in", rows.size() * 2);
    void* out = buf("dbg_out", rows.size() * 2);
    rt_->h2d(in, rows.data(), rows.size() * 2);
    rt_->sync();
    const int nw = std::min(S, c.window);
    std::vector<int32_t> iw((size_t)S * nw);
    for (int t = 0; t < S; ++t)
        for (int j = 0; j < nw; ++j) {
            const int v = std::max(t - c.window + 1, 0) + j;
            iw[(size_t)t * nw + j] = v > t ? -1 : v;
        }
    void* d_iw = buf("dbg_iw", iw.size() * 4);
    rt_->h2d(d_iw, iw.data(), iw.size() * 4);
    rt_->sync();
    dbg_attn_ = true;
    attention(l, in, out, S, 0, AttnQuery{0, true, d_iw, nw, S});
    dbg_attn_ = false;
    dbg_row("dbg.attn", out, S - 1, H);
    return dbg_.at("dbg.attn");
}

std::string DeepseekV41Model::describe() const {
    const auto& c = cfg_;
    int tot_vram = 0, tot_host = 0, tot_prob = 0;
    bool any_off = false;
    std::string pdesc;
    for (size_t pi = 0; pi < expert_pools_.size(); ++pi) {
        const auto& ep = expert_pools_[pi];
        tot_vram += ep.vram_slots;
        tot_host += ep.host_slots;
        tot_prob += ep.prob_slots;
        if (ep.vram_idx) any_off = true;
        char pb[96];
        std::snprintf(pb, sizeof(pb), "%s%d@%.2fMiB", pi ? "+" : "", ep.vram_slots, ep.slot_bytes / 1048576.0);
        pdesc += pb;
    }
    char b[832];
    const std::string prob = tot_prob > 0 ? " + " + std::to_string(tot_prob) + " decode probation (promote>=" +
                                                std::to_string(dec_promote_) + ", cold>=" + std::to_string(dec_cold_promote_) +
                                                ")" : std::string();
    const std::string slot_desc = num_slots_ > 1
        ? (" | slots=" + std::to_string(num_slots_) + " (KV " +
           std::to_string((dsv41_slot_kv_bytes(c, opt_.max_seq_len, lb_, le_) * (uint64_t)num_slots_) >> 20) + " MiB)")
        : std::string();
    std::snprintf(b, sizeof(b), "DeepSeek-V4.1 H=%d L=%d [%d,%d) heads=%dx%d E=%d top%d I=%d%s | experts: %d VRAM slots%s (%s, %s), host tier %d slots%s%s | %s",
                  c.H, c.n_layers, lb_, le_, c.n_heads, c.head_dim, c.E, c.top_k, c.inter,
                  (xefitq_ && xefitq_->active) ? " [xefitq-v4.1]" : "",
                  tot_vram, prob.c_str(), pdesc.c_str(),
                  any_off ? "LRU offload" : "all resident", tot_host, slot_desc.c_str(),
                  dspark_.loaded ? " | DSpark mtp" : "",
                  estore_ ? estore_->describe().c_str() : "no engram");
    return b;
}

std::string DeepseekV41Model::tier_stats() const {
    char b[1024];
    const uint64_t total = rt_ ? (uint64_t)rt_->total_vram_bytes_ : 0;
    std::snprintf(b, sizeof(b), "vram_hit=%llu host_hit=%llu ckpt_read=%llu (%.1f MiB, nvme=%.1fms repack=%.1fms h2d=%.1fms) demotes=%llu prefill_bypass=%llu waves=%llu "
                  "prefill_loans=%llu (max %llu slots, scratch peak %.0f / est %.0f MiB) vram after setup +%.0f MiB peak (min free %.0f MiB) "
                  "prefetch=%llu layers/%llu experts/%llu hits "
                  "engram_rows hit=%llu (l3_hit=%llu) miss=%llu prep_reuse=%llu loan_rehydrated=%llu%s",
                  (unsigned long long)tc_.vram_hit, (unsigned long long)tc_.host_hit, (unsigned long long)tc_.ckpt_read,
                  tc_.ckpt_bytes / 1048576.0, tc_.nvme_ms, tc_.repack_ms, tc_.h2d_ms,
                  (unsigned long long)tc_.host_demotes, (unsigned long long)tc_.prefill_bypass,
                  (unsigned long long)tc_.waves, (unsigned long long)tc_.loans, (unsigned long long)tc_.loan_slots_max,
                  tc_.loan_peak_bytes / 1048576.0, tc_.loan_est_bytes / 1048576.0,
                  vram_growth_peak_bytes() / 1048576.0, (total > vram_hwm_ ? total - vram_hwm_ : 0) / 1048576.0,
                  (unsigned long long)tc_.prefetch_layers, (unsigned long long)tc_.prefetch_experts,
                  (unsigned long long)tc_.prefetch_hits,
                  (unsigned long long)(estore_ ? estore_->hits() : 0),
                  (unsigned long long)(estore_ ? estore_->l3_hits() : 0),
                  (unsigned long long)(estore_ ? estore_->misses() : 0), (unsigned long long)tc_.prep_reuse,
                  (unsigned long long)tc_.rehydrated, dspark_pinned_ ? " dspark_pinned=1" : "");
    return std::string(b) + " | decode: calls=" + std::to_string(dec_.calls) + " " + dsv41_format_stage_stats(dec_);
}

// ------------------------------------------------------------------------------------------------------------
// pipeline
// ------------------------------------------------------------------------------------------------------------
uint64_t ds_host_mem_available_bytes() {
    const uint64_t avail = xe2::mem_available_bytes();
    if (avail > 0) return avail;
    throw std::runtime_error("deepseek_v41: cannot read host available memory");
}

void ds_yoco_check_stages(const DeepseekV41Config& c, const DsYocoOptions& o, const std::vector<int>& begin,
                          const std::vector<int>& end, int max_seq) {
    if (begin.size() != end.size() || begin.empty()) throw std::runtime_error("deepseek_v41: bad stage layout");
    const std::vector<int> from = ds_yoco_layer_from(c, max_seq, o);
    if (from.empty()) return;
    for (const int chunk : {max_seq, (max_seq + 1) / 2}) {
        for (int pos = 0; pos < max_seq; pos += chunk) {
            const int S = std::min(chunk, max_seq - pos);
            int prev_out = 0;
            for (size_t k = 0; k < begin.size(); ++k) {
                const DsYocoStageRows r = ds_yoco_stage_rows(c, from, begin[k], end[k], pos, S);
                if (k > 0 && r.in != prev_out)
                    throw std::runtime_error("Fail-closed: deepseek_v41 stage starting at layer " + std::to_string(begin[k]) +
                                             " reads from row " + std::to_string(r.in) + " but the stage before it hands over from row " +
                                             std::to_string(prev_out) + " under the YOCO row plan");
                prev_out = r.out;
            }
        }
    }
}

DsPipelinePlan ds_plan_pipeline(const DsPipelinePlanInput& in, int pp, int split) {
    const int L = (int)in.layer_bytes.size(), D = (int)in.device_cap.size();
    if (L < 1 || (int)in.layer_dense.size() != L) throw std::runtime_error("deepseek_v41 pipeline: bad layer sizes");
    if (D < 1) throw std::runtime_error("deepseek_v41 pipeline: no device");
    if (pp < 0 || pp > D) throw std::runtime_error("deepseek_v41 pipeline: --pp " + std::to_string(pp) + " but " + std::to_string(D) + " device(s)");
    if (pp > L) throw std::runtime_error("deepseek_v41 pipeline: more stages than layers");
    if (split != 0) {
        if (split < 1 || split > L - 1)
            throw std::runtime_error("Fail-closed: XE_DSV41_PP_SPLIT must be a layer in [1, " + std::to_string(L - 1) + "] (got " +
                                     std::to_string(split) + ")");
        if (pp != 0 && pp != 2)
            throw std::runtime_error("Fail-closed: XE_DSV41_PP_SPLIT cuts a two-stage pipeline, but --pp is " + std::to_string(pp));
        if (D < 2) throw std::runtime_error("Fail-closed: XE_DSV41_PP_SPLIT needs two devices, but " + std::to_string(D) + " is visible");
    }
    auto build = [&](int N) {
        DsPipelinePlan p;
        p.stages = N;
        std::vector<double> eff((size_t)N);
        double eff_sum = 0;
        for (int k = 0; k < N; ++k) {
            double e = (double)in.device_cap[(size_t)k];
            if (k == 0) e -= (double)in.first_extra;
            if (k == N - 1) e -= (double)in.last_extra;
            eff[(size_t)k] = std::max(e, 1.0);
            eff_sum += eff[(size_t)k];
        }
        double total = 0;
        for (auto b : in.layer_bytes) total += (double)b;
        bool heterogeneous = false;
        for (int k = 1; k < N; ++k) heterogeneous = heterogeneous || in.device_cap[(size_t)k] != in.device_cap[0];
        std::vector<int> bounds;
        if (split == 0 && N >= 2 && heterogeneous) {
            bounds = pp_capacity_bounds(in.layer_bytes, in.first_extra, in.last_extra,
                                        std::vector<uint64_t>(in.device_cap.begin(), in.device_cap.begin() + N));
        }
        if (!bounds.empty()) {
            for (int k = 0; k < N; ++k) {
                p.begin.push_back(bounds[(size_t)k]);
                p.end.push_back(bounds[(size_t)k + 1]);
            }
        } else {
            // cut where the cumulative layer bytes cross each stage's cumulative capacity share; >= 1 layer per stage
            int l = 0;
            double acc = 0, share = 0;
            for (int k = 0; k < N; ++k) {
                share += eff[(size_t)k] / eff_sum;
                const int b = l;
                const int max_end = L - (N - 1 - k);
                if (k == N - 1) l = L;
                else if (split != 0) l = split;   // a forced cut always builds two stages
                else {
                    do { acc += (double)in.layer_bytes[(size_t)l]; ++l; }
                    while (l < max_end && acc + 0.5 * (double)in.layer_bytes[(size_t)l] <= share * total);
                }
                p.begin.push_back(b);
                p.end.push_back(l);
            }
        }
        for (int k = 0; k < N; ++k) {
            uint64_t need = 0, dense = 0;
            for (int j = p.begin[(size_t)k]; j < p.end[(size_t)k]; ++j) { need += in.layer_bytes[(size_t)j]; dense += in.layer_dense[(size_t)j]; }
            uint64_t extra = (k == 0 ? in.first_extra : 0) + (k == N - 1 ? in.last_extra : 0);
            // Imported compressed-KV / index-key mirrors a stage after the first allocates before its expert pool.
            const size_t bk = (size_t)p.begin[(size_t)k];
            if (bk < in.boundary_extra.size()) { extra += in.boundary_extra[bk]; }
            p.need.push_back(need + extra);
            p.cap.push_back(in.device_cap[(size_t)k]);
            p.resident.push_back(need + extra <= in.device_cap[(size_t)k]);
            if (dense + extra >= in.device_cap[(size_t)k])
                throw std::runtime_error("deepseek_v41 pipeline: stage " + std::to_string(k) + " (layers " + std::to_string(p.begin[(size_t)k]) +
                                         "-" + std::to_string(p.end[(size_t)k] - 1) + ") needs " + std::to_string((dense + extra) >> 20) +
                                         " MiB of dense weights and caches but its device has " +
                                         std::to_string(in.device_cap[(size_t)k] >> 20) + " MiB usable; add stages (--pp) or devices");
        }
        return p;
    };
    if (split != 0) return build(2);
    if (pp > 0) return build(pp);
    for (int N = 1; N <= std::min(D, L); ++N) {
        uint64_t cap = 0, all = in.first_extra + in.last_extra;
        for (int k = 0; k < N; ++k) cap += in.device_cap[(size_t)k];
        for (auto b : in.layer_bytes) all += b;
        if (all > cap) continue;
        try {
            DsPipelinePlan p = build(N);
            if (std::all_of(p.resident.begin(), p.resident.end(), [](bool r) { return r; })) return p;
        } catch (const std::exception&) {}
    }
    return build(std::min(D, L));
}

bool DsConfGate::admit(int i, double logit) {
    const double t = temp.empty() ? 1.0 : (double)temp[std::min((size_t)i, temp.size() - 1)];
    const float p = (float)(1.0 / (1.0 + std::exp(-logit / t)));
    cum *= (double)p;
    if (i >= 1 && p < step_min) return false;
    return !(cum_min > 0.0f && cum < (double)cum_min);
}

DsConfGate ds_conf_gate(bool offloading, const char* step_env, const char* cum_env, const char* temp_env) {
    DsConfGate g;
    g.step_min = offloading ? 0.15f : 0.0f;
    // Offloaded experts: every drafted token the verifier rejects still pulls its routed experts through RAM / NVMe, so
    // the cumulative cutoff defaults on (2x B70, 1214, --dspark 5, real sampling: cutoffs 0.25-0.40 cut checkpoint
    // reads by 28-32% and raised decode 11.4 -> 14.1-15.7 tok/s). XE_DSPARK_CONF_CUM=0 turns it off.
    g.cum_min = offloading ? kDsConfCumOffloadDefault : 0.0f;
    if (step_env) g.step_min = std::strtof(step_env, nullptr);
    auto number = [](const char* name, const std::string& text, float lo, bool lo_open, float hi) {
        char* end = nullptr;
        const float v = std::strtof(text.c_str(), &end);
        if (text.empty() || *end != '\0' || !std::isfinite(v) || v < lo || (lo_open && v == lo) || v > hi)
            throw std::runtime_error(std::string("Fail-closed: ") + name + " has an invalid value '" + text + "'");
        return v;
    };
    if (cum_env && *cum_env) g.cum_min = number("XE_DSPARK_CONF_CUM (0..1)", cum_env, 0.0f, false, 1.0f);
    if (temp_env && *temp_env) {
        const std::string all = temp_env;
        for (size_t a = 0; a <= all.size();) {
            const size_t b = std::min(all.find(',', a), all.size());
            g.temp.push_back(number("XE_DSPARK_CONF_TEMP (> 0, comma list)", all.substr(a, b - a), 0.0f, true, 1e6f));
            a = b + 1;
        }
    }
    return g;
}

DsYocoOptions ds_yoco_resolve(const std::string& keep_flag, const char* keep_env, const std::string& mode_flag,
                              const char* mode_env) {
    DsYocoOptions o;
    o.keep = kDsYocoKeepDefault;
    const bool from_flag = !keep_flag.empty();
    const std::string keep = from_flag ? keep_flag : std::string(keep_env ? keep_env : "");
    if (keep == "auto") {
        o.auto_keep = true;
    } else if (!keep.empty()) {
        char* end = nullptr;
        const long v = std::strtol(keep.c_str(), &end, 10);
        if (keep[0] < '0' || keep[0] > '9' || *end != '\0' || v > INT32_MAX)   // digits only
            throw std::runtime_error(std::string("Fail-closed: ") + (from_flag ? "--yoco-prefill-keep" : "XE_DSV41_YOCO_KEEP") +
                                     " must be a whole number >= 0 or auto, got '" + keep + "'");
        o.keep = (int)v;
    }
    const std::string mode = !mode_flag.empty() ? mode_flag : std::string(mode_env ? mode_env : "");
    if (mode == "compact") o.mode = DsYocoMode::Compact;
    else if (!mode.empty() && mode != "exact")
        throw std::runtime_error("Fail-closed: --yoco-prefill-mode / XE_DSV41_YOCO_MODE must be exact or compact, got '" + mode + "'");
    return o;
}

DsYocoOptions ds_yoco_bind(const DeepseekV41Config& c, DsYocoOptions o) {
    if (o.auto_keep) {
        o.keep = c.window;
        o.auto_keep = false;
    }
    ds_yoco_check(c, o);
    return o;
}

int ds_yoco_boundary(const DeepseekV41Config& c) {
    int b = 0;
    for (int l = 0; l < c.n_layers; ++l) if (c.is_kv_src(l)) b = l;
    // An Engram layer mixes table rows into every token before its attention: it cannot skip prompt rows.
    for (int l : c.engram_layers) if (l >= b) return c.n_layers;
    return b;
}

void ds_yoco_check(const DeepseekV41Config& c, const DsYocoOptions& o) {
    if (o.auto_keep) throw std::runtime_error("Fail-closed: --yoco-prefill-keep auto was not bound to a model (ds_yoco_bind)");
    if (o.keep < 0 || (o.keep > 0 && o.keep < c.window))
        throw std::runtime_error("Fail-closed: --yoco-prefill-keep must be 0 (every layer runs every prompt token) or >= "
                                 "sliding_window (" + std::to_string(c.window) + "), got " + std::to_string(o.keep));
}

std::vector<int> ds_yoco_layer_from(const DeepseekV41Config& c, int n_prompt, const DsYocoOptions& o) {
    ds_yoco_check(c, o);
    const int b = ds_yoco_boundary(c), D = c.n_layers - b;
    if (o.keep == 0 || D <= 0) return {};
    std::vector<int> from((size_t)c.n_layers, 0);
    bool cut = false;
    for (int d = 0; d < D; ++d) {
        // Exact: a row of layer d is right only when the window_size - 1 rows before it ran too, so each layer runs
        // that many more rows than the layer after it.
        const int64_t rows = o.mode == DsYocoMode::Exact ? (int64_t)o.keep + (int64_t)(D - 1 - d) * (c.window - 1) : o.keep;
        from[(size_t)(b + d)] = (int)std::max<int64_t>(0, (int64_t)n_prompt - rows);
        cut = cut || from[(size_t)(b + d)] > 0;
    }
    if (!cut) return {};
    return from;
}

int ds_yoco_stage_from(const DeepseekV41Config& c, const std::vector<int>& layer_from, int layer) {
    if (layer_from.empty() || layer >= c.n_layers || c.is_kv_src(layer)) return 0;
    return layer_from[(size_t)layer];
}

DsYocoStageRows ds_yoco_stage_rows(const DeepseekV41Config& c, const std::vector<int>& layer_from, int lb, int le,
                                   int pos, int S) {
    if (!layer_from.empty() && (int)layer_from.size() != c.n_layers)
        throw std::runtime_error("Fail-closed: deepseek_v41 YOCO row plan needs one entry per layer");
    auto from_of = [&](int l) { return layer_from.empty() ? 0 : layer_from[(size_t)l]; };
    auto row = [&](int from) { return std::clamp(from - pos, 0, S); };
    DsYocoStageRows r;
    r.in = row(ds_yoco_stage_from(c, layer_from, lb));
    r.out = le < c.n_layers ? row(ds_yoco_stage_from(c, layer_from, le)) : S;
    r.tap_rows = std::min(S - row(from_of(c.n_layers - 1)), c.window);
    r.layers.resize((size_t)(le - lb));
    int cur = r.in;   // first row the stream still holds
    for (int l = lb; l < le; ++l) {
        DsYocoStageRows::Layer& y = r.layers[(size_t)(l - lb)];
        y.q = row(from_of(l));
        if (y.q < cur) throw std::runtime_error("Fail-closed: deepseek_v41 YOCO row plan decreases at layer " + std::to_string(l));
        // A kv-source layer projects every row the stream still holds; the rows before its first query leave after it.
        y.x = c.is_kv_src(l) ? cur : y.q;
        y.fresh = pos == 0 || from_of(l) >= pos;
        cur = y.q;
    }
    if (r.out < cur) throw std::runtime_error("Fail-closed: deepseek_v41 stage ending at layer " + std::to_string(le) +
                                              " dropped rows the next stage reads");
    return r;
}

// Persistent two-rank worker pool for --ep 2: one reusable std::thread per rank, so a decode/verify step or prefill
// chunk never spawns a thread. Each submission runs rank 0 and rank 1 jobs concurrently; both are joined before an
// exception is rethrown so the peer never runs while the caller unwinds.
class Dsv41EpWorkers {
public:
    explicit Dsv41EpWorkers(Dsv41EpPeer* peer) : peer_(peer) {
        for (int i = 0; i < 2; ++i) {
            w_[i].th = std::thread([this, i] { run_worker(i); });
        }
    }
    ~Dsv41EpWorkers() { stop(); }
    Dsv41EpWorkers(const Dsv41EpWorkers&) = delete;
    Dsv41EpWorkers& operator=(const Dsv41EpWorkers&) = delete;

    void run(std::function<void()> rank0_job, std::function<void()> rank1_job) {
        submit(0, std::move(rank0_job));
        submit(1, std::move(rank1_job));
        std::exception_ptr e0 = wait(0);
        std::exception_ptr e1 = wait(1);
        if (e0 || e1) {
            if (peer_) peer_->notify_failure();
            if (e0) std::rethrow_exception(e0);
            std::rethrow_exception(e1);
        }
    }

private:
    struct Worker {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::function<void()> job;
        uint64_t req = 0, done = 0;
        std::exception_ptr err;
        bool stop = false;
    };
    Dsv41EpPeer* peer_ = nullptr;
    Worker w_[2];

    void submit(int i, std::function<void()> fn) {
        Worker& w = w_[i];
        {
            std::lock_guard<std::mutex> lk(w.mu);
            if (w.stop) throw std::runtime_error("deepseek_v41: EP worker stopped");
            w.job = std::move(fn);
            w.err = nullptr;
            ++w.req;
        }
        w.cv.notify_one();
    }
    std::exception_ptr wait(int i) {
        Worker& w = w_[i];
        std::unique_lock<std::mutex> lk(w.mu);
        w.cv.wait(lk, [&] { return w.done >= w.req || w.stop; });
        return w.err;
    }
    void run_worker(int i) {
        Worker& w = w_[i];
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(w.mu);
                w.cv.wait(lk, [&] { return w.stop || w.req > w.done; });
                if (w.stop && w.req <= w.done) return;
                job = std::move(w.job);
            }
            std::exception_ptr err;
            try {
                if (job) job();
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(w.mu);
                w.job = nullptr;
                w.err = err;
                ++w.done;
            }
            if (err && peer_) peer_->notify_failure();
            w.cv.notify_all();
        }
    }
    void stop() noexcept {
        for (int i = 0; i < 2; ++i) {
            {
                std::lock_guard<std::mutex> lk(w_[i].mu);
                w_[i].stop = true;
            }
            w_[i].cv.notify_all();
        }
        for (int i = 0; i < 2; ++i) {
            if (w_[i].th.joinable()) {
                try { w_[i].th.join(); } catch (...) {}
            }
        }
    }
};

void DeepseekV41Pipeline::ep_parallel(std::function<void()> rank0_job, std::function<void()> rank1_job) {
    if (!ep_workers_) throw std::runtime_error("deepseek_v41: EP worker pool is not initialized");
    ep_workers_->run(std::move(rank0_job), std::move(rank1_job));
}

DeepseekV41Pipeline::~DeepseekV41Pipeline() {
    try { dec_stats_flush(false); } catch (...) {}
    release();
}

void DeepseekV41Pipeline::release() noexcept {
    // Stop the persistent rank workers before their models go away, then drain every list: a linked stage may return
    // with work queued that the next stage's list waits for.
    if (ep_workers_) {
        try { ep_workers_.reset(); } catch (...) {}
    }
    for (auto& r : rts_) {
        try { r->sync(); } catch (...) {}
    }
    stages_.clear();
    while (!rts_.empty()) rts_.pop_back();   // rts_[0] owns the shared context: it goes last
}

DeepseekV41Pipeline::DeepseekV41Pipeline(const std::string& model_dir, const DeepseekV41PipelineOptions& opt) {
    try {
    const DeepseekV41Config cfg = DeepseekV41Config::from_file(model_dir + "/config.json");
    if (opt.ep != 1 && opt.ep != 2) {
        throw std::runtime_error("Fail-closed: deepseek_v41 --ep must be 1 or 2 (got " + std::to_string(opt.ep) + ")");
    }
    const bool ep_mode = opt.ep == 2;
    if (ep_mode && opt.pp > 1) {
        throw std::runtime_error("Fail-closed: --ep 2 cannot combine with --pp " + std::to_string(opt.pp));
    }
    yoco_ = ds_yoco_bind(cfg, opt.yoco);
    dec_stats_ = dsv41_parse_env_int("XE_DSV41_DEC_STATS", std::getenv("XE_DSV41_DEC_STATS"), 0, 0, 2);
    std::vector<int> devs = opt.devices;
    if (devs.empty()) {
        const int nd = (int)L0Runtime::probe_devices().size();
        for (int d = 0; d < nd; ++d) devs.push_back(d);
    }
    if (devs.empty()) throw std::runtime_error("deepseek_v41 pipeline: no Level Zero GPU visible");
    if (ep_mode) {
        if (devs.size() < 2) {
            throw std::runtime_error("Fail-closed: --ep 2 requires 2 devices (found " + std::to_string(devs.size()) + ")");
        }
        if (devs.size() > 2) devs.resize(2);
    }
    for (int d : devs) {
        rts_.push_back(std::make_unique<L0Runtime>(d, rts_.empty() ? nullptr : rts_.front()->context_));
        rts_.back()->force_spirv_ = opt.force_spirv;
    }
    // per-layer bytes from the checkpoint headers (routed experts separately), plus the KV caches each layer allocates
    SafetensorsStore st;
    st.open_dir(model_dir);
    const int L = cfg.n_layers;
    const bool dspark_has = opt.model.load_dspark && cfg.has_dspark_config() && st.has("mtp.0.attn_norm.weight");
    // Largest EXL3 expert slot from the checkpoint headers (planning headroom needs the cold staging term).
    uint64_t expert_max_slot = 0;
    if (cfg.is_exl3) {
        static const std::regex exre(R"(^((?:layers|mtp)\.\d+\.ffn\.experts\.\d+)\.(w1|w3|w2)\.(trellis|suh|svh)$)");
        std::map<std::string, std::array<uint64_t, 9>> parts;
        std::smatch em;
        for (const auto& kv : st.tensors()) {
            if (!std::regex_match(kv.first, em, exre)) continue;
            const int pj = em[2].str() == "w1" ? 0 : (em[2].str() == "w3" ? 1 : 2);
            const int q = em[3].str() == "trellis" ? 0 : (em[3].str() == "suh" ? 1 : 2);
            parts[em[1].str()][(size_t)(pj * 3 + q)] = kv.second.nbytes;
        }
        for (const auto& kv : parts) {
            uint64_t off = 0;
            for (uint64_t nb : kv.second) off = (off + nb + 255) / 256 * 256;
            expert_max_slot = std::max(expert_max_slot, (off + 4095) / 4096 * 4096);
        }
    }
    DsPipelinePlanInput in;
    in.layer_bytes.assign((size_t)L, 0);
    in.layer_dense.assign((size_t)L, 0);
    bool is_kroq_ckpt = false;
    for (const auto& kv : st.tensors()) {
        if (pp_census_is_kroq_header(kv.first) || pp_census_is_kroq_zipf_header(kv.first)) {
            is_kroq_ckpt = true;
            break;
        }
    }
    auto kroq_tensor_bytes = [&](const std::string& name, uint64_t nbytes) -> uint64_t {
        if (!is_kroq_ckpt) return nbytes;
        if (pp_census_is_kroq_meta_only(name)) return 0;
        const bool is_zipf = (name.find("zipf") != std::string::npos ||
                              name.find(".krz1.") != std::string::npos ||
                              name.find(".xez4.") != std::string::npos);
        if (!is_zipf && pp_census_ends_with(name, ".suh_bit1")) return nbytes * 16ULL;
        return nbytes;
    };
    static const std::regex lay(R"(^layers\.(\d+)\.(.*)$)");
    std::smatch m;
    uint64_t engram_rows_bytes = 0;
    for (const auto& kv : st.tensors()) {
        if (!std::regex_match(kv.first, m, lay)) continue;
        const int l = std::stoi(m[1].str());
        if (l >= L) continue;   // MTP layers are not loaded
        const std::string rest = m[2].str();
        if (rest.rfind("engram.embed.", 0) == 0) { engram_rows_bytes += kv.second.nbytes; continue; }   // stays on disk
        const uint64_t nb = kroq_tensor_bytes(kv.first, kv.second.nbytes);
        in.layer_bytes[(size_t)l] += nb;
        if (rest.rfind("ffn.experts.", 0) != 0) in.layer_dense[(size_t)l] += nb;
    }
    (void)engram_rows_bytes;
    const uint64_t T = (uint64_t)opt.model.max_seq_len;
    for (int l = 0; l < L; ++l) {
        const int r = cfg.compress_ratios[(size_t)l];
        uint64_t cache = (uint64_t)cfg.window * cfg.head_dim * 2;
        if (r > 0 && cfg.is_kv_src(l)) {
            cache += T / (uint64_t)r * (uint64_t)cfg.head_dim * 2;
            if (r > 1) cache += (uint64_t)(2 * r + 2 * DeepseekV41Model::kMaxVerify) * cfg.head_dim * 4;
            if (cfg.is_idx_src(l)) cache += T / (uint64_t)r * (uint64_t)cfg.idx_dim * 2;
        }
        in.layer_bytes[(size_t)l] += cache;
        in.layer_dense[(size_t)l] += cache;
    }
    auto bytes_of = [&](const char* n) { return st.has(n) ? (uint64_t)st.get(n).nbytes : 0; };
    // Scratch is not part of the plan need: device_cap already subtracts its computed headroom below.
    in.first_extra = bytes_of("embed.weight");
    in.last_extra = bytes_of("head.weight") + bytes_of("head.trellis") + bytes_of("head.suh") + bytes_of("head.svh")
                  + bytes_of("norm.weight") + (uint64_t)cfg.vocab * 4;
    if (dspark_has) {
        uint64_t mtp_dense = 0, mtp_experts = 0;
        for (const auto& kv : st.tensors()) {
            if (kv.first.rfind("mtp.", 0) != 0) continue;
            if (kv.first.find("markov_w1") != std::string::npos || kv.first.find("markov_head.embed") != std::string::npos) continue;
            if (kv.first.find(".ffn.experts.") != std::string::npos) mtp_experts += kv.second.nbytes;
            else mtp_dense += kv.second.nbytes;
        }
        in.last_extra += mtp_dense + (uint64_t)cfg.dspark_n_layers * cfg.window * cfg.head_dim * 2;
        in.layer_bytes[(size_t)(L - 1)] += mtp_experts;
    }
    // Imported mirrors per stage start layer (matches alloc_import_mirrors()).
    in.boundary_extra.assign((size_t)L + 1, 0);
    for (int b = 1; b <= L; ++b) {
        int kv_owner = -1, idx_owner = -1;
        for (int l = 0; l < b; ++l) {
            if (!cfg.is_kv_src(l)) continue;
            kv_owner = l;
            if (cfg.is_idx_src(l)) idx_owner = l;
        }
        uint64_t mb = 0;
        if (kv_owner >= 0 && !ds_stage_starts_kv_src(cfg, b)) {
            const uint64_t r = (uint64_t)cfg.compress_ratios[(size_t)kv_owner];
            mb += (T / r) * (uint64_t)cfg.head_dim * 2;
        }
        if (idx_owner >= 0 && !ds_stage_starts_owns_idx(cfg, b)) {
            const uint64_t r = (uint64_t)cfg.compress_ratios[(size_t)idx_owner];
            mb += (T / r) * (uint64_t)cfg.idx_dim * 2;
        }
        in.boundary_extra[(size_t)b] = mb;
    }
    DsScratchParams hp;
    hp.cfg = &cfg;
    hp.max_top_k = std::max(cfg.top_k, dspark_has ? cfg.dspark_top_k : 0);
    hp.max_experts = std::max(cfg.E, dspark_has ? cfg.dspark_E : 0);
    hp.exl3_moe = cfg.is_exl3;
    hp.other_moe = !cfg.is_exl3;
    hp.largest_exl3_slot = expert_max_slot;
    hp.has_engram = !cfg.engram_layers.empty();
    hp.dspark_layers = dspark_has;
    hp.dspark_taps = opt.model.load_dspark && cfg.has_dspark_config() && !cfg.dspark_target_layers.empty();
    hp.use_bcs = true;
    hp.rows = DeepseekV41Model::kMaxVerify;
    hp.chunked = true;
    hp.ctx_end = (int)std::max<uint64_t>(T, (uint64_t)DeepseekV41Model::kMaxVerify);
    const uint64_t planning_headroom = ds_scratch_headroom_bytes(hp, DeepseekV41Model::kMaxVerify);
    const uint64_t planning_margin = std::max(vram_reserve_bytes(), opt.model.vram_reserve_bytes);
    const uint64_t planning_reserve = planning_margin + planning_headroom;
    for (auto& rt : rts_) {
        const uint64_t tot = rt->total_vram_bytes_;
        in.device_cap.push_back(tot > planning_reserve ? tot - planning_reserve : 0);
    }
    pp_split_ = dsv41_parse_env_int("XE_DSV41_PP_SPLIT", std::getenv("XE_DSV41_PP_SPLIT"), 0, 1, L - 1);
    if (ep_mode) {
        if (pp_split_ > 0) throw std::runtime_error("Fail-closed: XE_DSV41_PP_SPLIT cannot combine with --ep 2");
        // Pure Expert Parallelism: both ranks run the full layer stack with interleaved routed-expert shards. The host
        // expert-tier budget splits 50/50 across the two ranks (each owns half of the backbone routed experts, no
        // duplication). Rank 0 additionally runs DSpark MTP with its full MTP expert set when present.
        uint64_t total_dense = 0, total_expert = 0;
        for (int l = 0; l < L; ++l) {
            total_dense += in.layer_dense[(size_t)l];
            total_expert += in.layer_bytes[(size_t)l] - in.layer_dense[(size_t)l];
        }
        if (rts_.size() != 2) throw std::runtime_error("Fail-closed: --ep 2 needs two Level Zero runtimes");
        uint64_t need_rank[2] = {total_dense + total_expert / 2 + in.first_extra + in.last_extra,
                                 total_dense + total_expert / 2 + in.first_extra + in.last_extra};
        if (dspark_has) {
            uint64_t mtp_dense = 0, mtp_experts = 0;
            for (const auto& kv : st.tensors()) {
                if (kv.first.rfind("mtp.", 0) != 0) continue;
                if (kv.first.find("markov_w1") != std::string::npos || kv.first.find("markov_head.embed") != std::string::npos) continue;
                if (kv.first.find(".ffn.experts.") != std::string::npos) mtp_experts += kv.second.nbytes;
                else mtp_dense += kv.second.nbytes;
            }
            need_rank[0] += mtp_dense + mtp_experts + (uint64_t)cfg.dspark_n_layers * cfg.window * cfg.head_dim * 2;
        }
        uint64_t missing_ep_sum = 0;
        for (int r = 0; r < 2; ++r) {
            const uint64_t cap_r = in.device_cap[(size_t)r];
            if (need_rank[r] > cap_r) missing_ep_sum += need_rank[r] - cap_r;
        }
        if (missing_ep_sum == 0 && opt.model.expert_vram_slots >= 0) missing_ep_sum = total_expert;
        uint64_t host = opt.host_budget_bytes;
        if (host == 0 && !opt.host_tier_disabled) {
            const uint64_t avail = ds_host_mem_available_bytes();
            const uint64_t reserve = std::max<uint64_t>(6ull << 30, avail / 8);
            const uint64_t auto_cap = avail > reserve ? ((avail - reserve) * 3) / 4 : 0;
            host = (missing_ep_sum > 0) ? std::min(auto_cap, missing_ep_sum) : auto_cap;
        }
        uint64_t host_r0 = host / 2;
        uint64_t host_r1 = host - host_r0;
        if (opt.model.load_dspark && host > 0 && missing_ep_sum > host) {
            // Rank 0 hosts DSpark MTP (~700 MiB VRAM + small MTP host slice), leaving ~70-90 fewer backbone
            // VRAM slots than rank 1. Shift half that deficit into rank 0's host tier (capped at 54% share)
            // so rank 0 and rank 1 carry equal total VRAM+RAM backbone capacity and minimal EP2 NVMe skew.
            const uint64_t shift = std::min<uint64_t>(480ull << 20, (uint64_t)((double)host * 0.04));
            host_r0 = host / 2 + shift;
            host_r1 = host > host_r0 ? (host - host_r0) : 0;
        }
        ep_peer_.size = 2;
        ep_peer_.p2p = L0Runtime::can_access_peer(*rts_[0], *rts_[1]);
        if (const char* e = std::getenv("XE_PP_NO_P2P"); e && *e && std::string(e) != "0") ep_peer_.p2p = false;
        for (int r = 0; r < 2; ++r) {
            DeepseekV41Options o = opt.model;
            o.layer_begin = 0;
            o.layer_end = L;
            o.device = devs[(size_t)r];
            o.ep_size = 2;
            o.ep_rank = r;
            o.ep_peer = &ep_peer_;
            o.load_dspark = (r == 0) && opt.model.load_dspark;   // DSpark MTP runs on rank 0 only
            o.host_tier_disabled = opt.host_tier_disabled || opt.model.host_tier_disabled;
            if (!o.host_tier_disabled && o.expert_host_slots < 0 && missing_ep_sum > 0) {
                o.expert_host_bytes = (r == 0) ? host_r0 : host_r1;
                o.host_tier_disabled = o.expert_host_bytes == 0;
            }
            if (!o.moe_hot_profile.empty()) o.moe_hot_profile += ".ep" + std::to_string(r);
            stages_.push_back(std::make_unique<DeepseekV41Model>(*rts_[(size_t)r], model_dir, o));
            stage_dev_.push_back(devs[(size_t)r]);
        }
        ep_mode_ = true;
        for (auto& s : stages_) s->link_ep_peers();
        ep_workers_ = std::make_unique<Dsv41EpWorkers>(&ep_peer_);
        std::fprintf(stderr, "[dsv41-ep] 2 ranks, full %d-layer stack on 2 GPUs, routed experts split e%%2, AllReduce: %s\n",
                     L, ep_peer_.p2p ? "P2P peer-store/tiled d2d" : "host-USM staging (no peer access or XE_PP_NO_P2P=1)");
        return;
    }
    plan_ = ds_plan_pipeline(in, opt.pp, pp_split_);
    if (pp_split_ > 0) {
        ds_yoco_check_stages(cfg, yoco_, plan_.begin, plan_.end, opt.model.max_seq_len);
        std::fprintf(stderr, "[dsv41-pp] XE_DSV41_PP_SPLIT=%d: stage 0 runs layers 0-%d, stage 1 layers %d-%d\n", pp_split_,
                     pp_split_ - 1, pp_split_, L - 1);
    }
    rts_.resize((size_t)plan_.stages);   // devices beyond the plan are released

    // host budget for the expert host tiers, shared by the stages that offload, by their missing bytes
    std::vector<uint64_t> missing((size_t)plan_.stages, 0);
    uint64_t missing_sum = 0;
    for (int k = 0; k < plan_.stages; ++k) {
        missing[(size_t)k] = plan_.need[(size_t)k] > plan_.cap[(size_t)k] ? plan_.need[(size_t)k] - plan_.cap[(size_t)k] : 0;
        missing_sum += missing[(size_t)k];
    }
    if (missing_sum == 0 && opt.model.expert_vram_slots >= 0) {   // a forced VRAM pool offloads stages that would fit
        for (int k = 0; k < plan_.stages; ++k) { missing[(size_t)k] = plan_.need[(size_t)k]; missing_sum += missing[(size_t)k]; }
    }
    uint64_t host = opt.host_budget_bytes;
    if (host == 0 && !opt.host_tier_disabled) {
        const uint64_t avail = ds_host_mem_available_bytes();
        const uint64_t reserve = std::max<uint64_t>(6ull << 30, avail / 8);
        const uint64_t auto_cap = avail > reserve ? ((avail - reserve) * 3) / 4 : 0;
        // Clamp to exact missing bytes so large-RAM rigs allocate 100% of remaining experts with zero waste.
        host = (missing_sum > 0) ? std::min(auto_cap, missing_sum) : auto_cap;
    }
    // Early MoE layers (Stage 0) exhibit ~60% higher routing entropy than deep layers (Stage 1);
    // combined with Stage 0 mmap host-gather embed (+118 VRAM slots), biasing Stage 0's host RAM
    // share to 54% (override: XE_DSV41_HOST_S0_SHARE in [0.1, 0.9]) balances NVMe misses across stages.
    double host_s0_share = 0.54;
    if (const char* hs = std::getenv("XE_DSV41_HOST_S0_SHARE"); hs && *hs) {
        char* end = nullptr;
        const double v = std::strtod(hs, &end);
        if (!end || *end != '\0' || !std::isfinite(v) || v < 0.1 || v > 0.9) {
            throw std::runtime_error(std::string("Fail-closed: XE_DSV41_HOST_S0_SHARE must be in [0.1, 0.9] (got '") + hs + "')");
        }
        host_s0_share = v;
    }
    const bool use_entropy_split = (plan_.stages == 2 && missing[0] > 0 && missing[1] > 0 && host < missing_sum);
    uint64_t stage_host_bytes[2] = {0, 0};
    if (use_entropy_split) {
        uint64_t b0 = (uint64_t)((double)host * host_s0_share);
        if (b0 > missing[0]) b0 = missing[0];
        uint64_t b1 = host > b0 ? (host - b0) : 0;
        if (b1 > missing[1]) {
            b1 = missing[1];
            b0 = std::min(missing[0], host > b1 ? (host - b1) : 0);
        }
        stage_host_bytes[0] = b0;
        stage_host_bytes[1] = b1;
    }
    for (int k = 0; k < plan_.stages; ++k) {
        DeepseekV41Options o = opt.model;
        o.layer_begin = plan_.begin[(size_t)k];
        o.layer_end = plan_.end[(size_t)k];
        o.device = devs[(size_t)k];
        o.host_tier_disabled = opt.host_tier_disabled || opt.model.host_tier_disabled;
        if (!o.host_tier_disabled && o.expert_host_slots < 0 && missing_sum > 0) {
            o.expert_host_bytes = use_entropy_split
                ? stage_host_bytes[k]
#if defined(_MSC_VER) && !defined(__clang__)
                : (uint64_t)((double)host * ((double)missing[(size_t)k] / (double)missing_sum));
#else
                : (uint64_t)(((unsigned __int128)host * missing[(size_t)k]) / missing_sum);
#endif
            // Zero is an actual stage budget here, not the standalone model's auto-size sentinel.
            o.host_tier_disabled = o.expert_host_bytes == 0;
        }
        if (!o.moe_hot_profile.empty() && plan_.stages > 1)
            o.moe_hot_profile += ".s" + std::to_string(k);
        stages_.push_back(std::make_unique<DeepseekV41Model>(*rts_[(size_t)k], model_dir, o));
        stage_dev_.push_back(devs[(size_t)k]);
    }
    // Decode / verify hand-offs go device to device when every stage can reach the next one's memory (XE_PP_NO_P2P=1:
    // through one pinned host buffer per stage instead).
    peer_p2p_ = true;
    for (int k = 0; k + 1 < plan_.stages; ++k)
        if (!L0Runtime::can_access_peer(*rts_[(size_t)k], *rts_[(size_t)k + 1])) peer_p2p_ = false;
    if (const char* e = std::getenv("XE_PP_NO_P2P"); e && *e && std::string(e) != "0") peer_p2p_ = false;
    for (int k = 0; k + 1 < plan_.stages; ++k) stages_[(size_t)k]->link_next(stages_[(size_t)k + 1].get(), peer_p2p_);
    if (plan_.stages == 2) ep_workers_ = std::make_unique<Dsv41EpWorkers>(nullptr);
    if (plan_.stages > 1)
        std::fprintf(stderr, "[dsv41-pp] %d stages, decode/verify hand-off: %s\n", plan_.stages,
                     peer_p2p_ ? "P2P device-to-device copy" : "pinned host staging (no peer access or XE_PP_NO_P2P=1)");
    } catch (...) {
        release();
        throw;
    }
}

std::vector<DsDecodeStageStats> DeepseekV41Pipeline::dec_stage_stats() const {
    std::vector<DsDecodeStageStats> v;
    v.reserve(stages_.size());
    for (const auto& s : stages_) v.push_back(s->decode_stats());
    return v;
}

std::string DeepseekV41Pipeline::decode_stats() const {
    std::vector<DsDecodeStageStats> now = dec_stage_stats();
    for (size_t k = 0; k < now.size() && k < dec_base_.size(); ++k) now[k] = now[k].since(dec_base_[k]);
    Dsv41DecodeSteps steps = dec_steps_;
    steps.settle();   // a step still waiting for its rollback counts as kept whole
    return dsv41_format_dec_stats(steps, dec_step_ms_, now, ep_mode_);
}

void DeepseekV41Pipeline::dec_stats_flush(bool reset) {
    if (dec_stats_ >= 1 && dec_steps_.steps() > 0) std::fprintf(stderr, "[dsv41-dec-stats] %s\n", decode_stats().c_str());
    if (!reset) return;
    dec_steps_.reset();
    dec_step_ms_ = 0;
    dec_base_ = dec_stage_stats();
}

void DeepseekV41Pipeline::dec_step_end(int start_pos, int rows, double ms, const std::vector<DsDecodeStageStats>& before) {
    dec_step_ms_ += ms;
    if (dec_stats_ >= 2) {
        std::string s;
        for (size_t k = 0; k < stages_.size(); ++k)
            s += " | st" + std::to_string(k) + ": " +
                 dsv41_format_stage_stats(stages_[k]->decode_stats().since(before[k]), ep_mode_);
        std::fprintf(stderr, "[dsv41-dec-step] pos=%d rows=%d ms=%.2f%s\n", start_pos, rows, ms, s.c_str());
    }
    if (dec_stats_ >= 1 && dec_steps_.steps() % 64 == 0) std::fprintf(stderr, "[dsv41-dec-stats] %s\n", decode_stats().c_str());
}

int DeepseekV41Pipeline::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits, bool all_logits) {
    const int S = (int)tokens.size();
    const DsExecPhase phase = (start_pos == 0)
        ? DsExecPhase::Prefill
        : ((S == 1) ? DsExecPhase::Decode : ((S <= DeepseekV41Model::kMaxVerify) ? DsExecPhase::Verify : DsExecPhase::Prefill));
    const DsOutputMode out_mode = (all_logits && logits != nullptr) ? DsOutputMode::All : DsOutputMode::Last;
    return forward_ex(tokens, start_pos, logits, phase, out_mode);
}

int DeepseekV41Pipeline::forward_ex(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                                    DsExecPhase phase, DsOutputMode out_mode) {
    io_.use_link = true;   // the stages run one after another: a hand-off of up to kMaxVerify rows may use the links
    io_.on_device = false;
    io_.dspark_link_mask = 0;
    // Decode and verify calls are the steps of the decode loop (XE_DSV41_DEC_STATS): host counters and one clock read
    // per call, with no device sync.
    const bool step = phase == DsExecPhase::Decode || phase == DsExecPhase::Verify;
    const int S = (int)tokens.size();
    std::vector<DsDecodeStageStats> before;
    if (step) {
        dec_steps_.begin_step(start_pos, S);
        if (dec_stats_ >= 2) before = dec_stage_stats();
    }
    const auto t0 = std::chrono::steady_clock::now();
    int tok = -1;
    if (ep_mode_) {
        // Both ranks run the same full layer stack concurrently on persistent workers; rank 0 owns the output head
        // and DSpark, rank 1 skips the head (but still records verify spans for rollback).
        ep_parallel([&] {
            tok = stages_[0]->forward_stage_ex(tokens, start_pos, nullptr, logits, phase, out_mode);
        }, [&] {
            (void)stages_[1]->forward_stage_ex(tokens, start_pos, nullptr, nullptr, phase, DsOutputMode::None);
        });
    } else {
        for (size_t k = 0; k < stages_.size(); ++k)
            tok = stages_[k]->forward_stage_ex(tokens, start_pos, stages_.size() > 1 ? &io_ : nullptr,
                                               k + 1 == stages_.size() ? logits : nullptr,
                                               phase, k + 1 == stages_.size() ? out_mode : DsOutputMode::None);
    }
    if (step) dec_step_end(start_pos, S, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), before);
    return tok;
}

int ds_prefill_chunk(int n_prompt, int forced, const std::function<bool(int rows, bool chunked)>& fits) {
    if (n_prompt < 1) throw std::runtime_error("deepseek_v41: empty prompt");
    if (forced > 0) return std::min({forced, n_prompt, kDsPrefillMaxChunk});
    const int first = std::min(n_prompt, kDsPrefillMaxChunk);
    if (fits(first, first < n_prompt)) return first;
    // Fall back from the half maximum (24576 at 49152) through powers of two down to the verify reserve.
    const int half = kDsPrefillMaxChunk / 2;
    int pow2 = 1;
    while (pow2 * 2 <= half) pow2 *= 2;
    if (half != pow2 && half < first && fits(half, true)) return half;
    for (int c = pow2; c >= DeepseekV41Model::kMaxVerify; c /= 2)
        if (c < first && fits(c, true)) return c;
    if (fits(DeepseekV41Model::kMaxVerify, true)) return DeepseekV41Model::kMaxVerify;
    throw std::runtime_error("deepseek_v41: no prefill chunk fits the available scratch and expert loan");
}

int DeepseekV41Pipeline::prefill(const std::vector<int32_t>& prompt, int chunk_size, std::vector<float>* logits,
                                 bool seed_dspark, std::function<bool()> should_abort) {
    return prefill_from(prompt, 0, chunk_size, logits, seed_dspark, std::move(should_abort), /*skip_output=*/false);
}

int DeepseekV41Pipeline::prefill_from(const std::vector<int32_t>& prompt, int start_pos, int chunk_size,
                                      std::vector<float>* logits, bool seed_dspark, std::function<bool()> should_abort,
                                      bool skip_output, const std::function<bool(int)>& on_progress) {
    const int n_prompt = (int)prompt.size();
    if (n_prompt < 1) throw std::runtime_error("deepseek_v41: empty prompt");
    if (start_pos < 0 || start_pos >= n_prompt) {
        throw std::runtime_error("deepseek_v41: invalid prefill start_pos=" + std::to_string(start_pos) +
                                 " for prompt len=" + std::to_string(n_prompt));
    }
    const int n_new = n_prompt - start_pos;
    if (start_pos == 0) dec_stats_flush(true);   // a fresh prefill starts a new generation
    const int win = config().window;
    // Continuing from start_pos > 0 always uses the chunked window-concatenation path (at_kv_cat / cp_vkv).
    auto fits = [&](int rows, bool chunked) {
        const bool eff_chunked = chunked || (start_pos > 0);
        for (auto& s : stages_)
            if (s->prefill_loan_need_bytes(rows, eff_chunked, n_prompt) > s->prefill_loan_cap_bytes()) return false;
        return true;
    };
    int cs = ds_prefill_chunk(n_new, chunk_size, fits);
    if (!ep_mode_ && num_stages() > 1 && chunk_size <= 0 && n_new >= 2 * win) {
        bool pp_overlap = true;
        if (const char* e = std::getenv("XE_DSV41_PP_PREFILL_OVERLAP"); e && e[0] != '\0') {
            const std::string es(e);
            if (es != "0" && es != "1")
                throw std::runtime_error("Fail-closed: XE_DSV41_PP_PREFILL_OVERLAP must be 0 or 1 (got '" + es + "')");
            pp_overlap = (es == "1");
        }
        const int forced_mc = dsv41_parse_env_int("XE_DSV41_PP_MICRO_CHUNKS",
                                                  std::getenv("XE_DSV41_PP_MICRO_CHUNKS"), 0, 0, 16);
        if (pp_overlap && forced_mc != 1) {
            bool any_nvme = false;
            for (const auto& s : stages_) if (s->nvme_expert_offloading()) any_nvme = true;
            int target_mc = forced_mc;
            if (target_mc <= 0) {
                if (!any_nvme) {
                    target_mc = (n_new >= 16384) ? 8 : ((n_new >= 2048) ? 4 : 2);
                } else {
                    // When cold experts stream from O_DIRECT NVMe, each extra chunk pays another cold expert pass
                    // while shrinking VRAM expert loan and overlapping Stage 0 with Stage 1.
                    target_mc = (n_new >= 45056) ? 2 : 1;
                }
            }
            if (target_mc >= 2) {
                const int raw = (n_new + target_mc - 1) / target_mc;
                const int aligned = std::max(win, ((raw + win - 1) / win) * win);
                if (aligned < cs && fits(aligned, true)) cs = aligned;
            }
        }
    }
    const bool eff_chunked = (cs < n_new) || (start_pos > 0);
    if (chunk_size > 0 && !fits(cs, cs < n_new))
        throw std::runtime_error("deepseek_v41: forced prefill chunk exceeds available scratch and expert loan");
    struct LoanGuard {
        std::vector<std::unique_ptr<DeepseekV41Model>>& st;
        ~LoanGuard() {
            for (auto& s : st) {
                try { s->end_prefill_loan(); } catch (...) {}
            }
        }
    } guard{stages_};
    for (auto& s : stages_) s->begin_prefill_loan(cs, eff_chunked, n_prompt);
    // YOCO prefill truncation applies only to fresh prefills from 0; suffix continuation advances every layer's ring.
    const std::vector<int> yoco_from = (start_pos == 0) ? ds_yoco_layer_from(config(), n_prompt, yoco_) : std::vector<int>{};
    const std::vector<int>* layer_from = yoco_from.empty() ? nullptr : &yoco_from;
    const std::function<bool()>* abort_ptr = should_abort ? &should_abort : nullptr;
    int tok = -1;
    if (ep_mode_) {
        const int chunks = 1 + (n_new - 1) / cs;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            if (should_abort && should_abort()) return -1;
            const int pos = start_pos + chunk * cs;
            const int n = std::min(cs, n_prompt - pos);
            const std::vector<int32_t> toks(prompt.begin() + pos, prompt.begin() + pos + n);
            const bool output = !skip_output && (chunk == chunks - 1);
            ep_parallel([&] {
                tok = stages_[0]->forward_stage_ex(toks, pos, nullptr, output ? logits : nullptr, DsExecPhase::Prefill,
                                                   output ? DsOutputMode::Last : DsOutputMode::None, layer_from);
            }, [&] {
                (void)stages_[1]->forward_stage_ex(toks, pos, nullptr, nullptr, DsExecPhase::Prefill, DsOutputMode::None, layer_from);
            });
            if (seed_dspark && has_dspark()) {
                const int end = pos + n;
                if (end > n_prompt - win) dspark_seed_prefill(end);
            }
            if (on_progress && !on_progress(pos + n)) return -1;
        }
        for (auto& s : stages_) s->end_prefill_loan(/*rehydrate=*/true);
        return tok;
    }
    const int depth = num_stages(), chunks = 1 + (n_new - 1) / cs;
    const int ring_size = std::min(depth, chunks);
    if ((int)prefill_ring_.size() < ring_size) prefill_ring_.resize((size_t)ring_size);
    std::vector<PrefillChunk>& ring = prefill_ring_;
    for (int tick = 0; tick < chunks + depth - 1; ++tick) {
        if (should_abort && should_abort()) return -1;
        const int first = std::max(0, tick - chunks + 1), last = std::min(tick, depth - 1);
        auto run = [&, tick](int stage) {
            const int chunk = tick - stage, pos = start_pos + chunk * cs;
            PrefillChunk& slot = ring[(size_t)chunk % (size_t)ring_size];
            if (stage == 0)
                slot.tokens.assign(prompt.begin() + pos, prompt.begin() + pos + std::min(cs, n_prompt - pos));
            const bool output = !skip_output && (stage == depth - 1 && chunk == chunks - 1);
            return stages_[(size_t)stage]->forward_stage_ex(slot.tokens, pos, depth > 1 ? &slot.io : nullptr,
                output ? logits : nullptr, DsExecPhase::Prefill, output ? DsOutputMode::Last : DsOutputMode::None,
                layer_from, abort_ptr);
        };
        bool aborted = false;
        if (ep_workers_ && first == 0 && last == 1) {
            int tok0 = 0, tok1 = -1;
            ep_workers_->run([&] { tok0 = run(0); }, [&] { tok1 = run(1); });
            tok = tok1;
            aborted = (tok0 == -2) || (tok1 == -2);
        } else {
            std::vector<std::future<int>> pending;
            for (int stage = first; stage < last; ++stage)
                pending.push_back(std::async(std::launch::async, run, stage));
            tok = run(last);
            aborted = (tok == -2);
            for (auto& job : pending) {
                if (job.get() == -2) aborted = true;
            }
        }
        if (aborted || (should_abort && should_abort())) return -1;
        if (last == depth - 1) {
            const int chunk = tick - last;
            const int end = (chunk == chunks - 1) ? n_prompt : (start_pos + (chunk + 1) * cs);
            if (seed_dspark && has_dspark() && end > n_prompt - win) dspark_seed_prefill(end);
            if (on_progress && !on_progress(end)) return -1;
        }
    }
    for (auto& s : stages_) s->end_prefill_loan(/*rehydrate=*/true);
    return tok;
}

void DeepseekV41Pipeline::bind_slot(int slot) {
    if (ep_mode_ || stages_.size() != 1) throw std::runtime_error("Fail-closed: deepseek_v41 multi-slot requires single GPU (--pp 1, no --ep)");
    stages_.front()->bind_slot(slot);
}

void DeepseekV41Pipeline::reset_slot(int slot) {
    if (ep_mode_ || stages_.size() != 1) throw std::runtime_error("Fail-closed: deepseek_v41 multi-slot requires single GPU (--pp 1, no --ep)");
    stages_.front()->reset_slot(slot);
}

int DeepseekV41Pipeline::prefill_slot_from(int slot, const std::vector<int32_t>& prompt, int start_pos, int chunk_size,
                                           std::vector<float>* logits, bool seed_dspark,
                                           std::function<bool()> should_abort, bool skip_output,
                                           const std::function<bool(int)>& on_progress) {
    bind_slot(slot);
    return prefill_from(prompt, start_pos, chunk_size, logits, seed_dspark, std::move(should_abort), skip_output, on_progress);
}

std::vector<int32_t> DeepseekV41Pipeline::forward_slots(const std::vector<DsSlotStep>& active, std::vector<float>* logits) {
    if (ep_mode_ || stages_.size() != 1) throw std::runtime_error("Fail-closed: deepseek_v41 forward_slots requires single GPU (--pp 1, no --ep)");
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<DsDecodeStageStats> before = dec_stats_ >= 2 ? dec_stage_stats() : std::vector<DsDecodeStageStats>{};
    std::vector<int32_t> out = stages_.front()->forward_slots(active, logits);
    if (dec_stats_ >= 1) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        dec_step_end(0, (int)active.size(), ms, before);
    }
    return out;
}

DeepseekV41Pipeline::PrefixSnap DeepseekV41Pipeline::capture_slot_snapshot(int slot) {
    bind_slot(slot);
    return capture_prefix_snapshot();
}

void DeepseekV41Pipeline::restore_slot_snapshot(int slot, const PrefixSnap& snap) {
    bind_slot(slot);
    restore_prefix_snapshot(snap);
}

void DeepseekV41Pipeline::rollback_slot(int slot, int keep_pos) {
    bind_slot(slot);
    rollback(keep_pos);
}

DeepseekV41Pipeline::PrefixSnap DeepseekV41Pipeline::capture_prefix_snapshot() {
    PrefixSnap snap;
    snap.stages.resize(stages_.size());
    if (ep_mode_) {
        ep_parallel([&] { snap.stages[0] = stages_[0]->capture_prefix_snapshot(); },
                    [&] { snap.stages[1] = stages_[1]->capture_prefix_snapshot(); });
    } else {
        for (size_t k = 0; k < stages_.size(); ++k) snap.stages[k] = stages_[k]->capture_prefix_snapshot();
    }
    if (!snap.stages.empty()) {
        snap.pos = snap.stages.front().pos;
        snap.has_dspark = has_dspark();
    }
    return snap;
}

void DeepseekV41Pipeline::restore_prefix_snapshot(const PrefixSnap& snap) {
    if (snap.stages.size() != stages_.size()) {
        throw std::runtime_error("Fail-closed: deepseek_v41 prefix snapshot stage count mismatch");
    }
    if (ep_mode_) {
        ep_parallel([&] { stages_[0]->restore_prefix_snapshot(snap.stages[0]); },
                    [&] { stages_[1]->restore_prefix_snapshot(snap.stages[1]); });
    } else {
        for (size_t k = 0; k < stages_.size(); ++k) stages_[k]->restore_prefix_snapshot(snap.stages[k]);
    }
}

void DeepseekV41Pipeline::rollback(int keep_pos) {
    dec_steps_.commit(keep_pos);
    if (ep_mode_) {
        ep_parallel([&] { stages_[0]->rollback(keep_pos); }, [&] { stages_[1]->rollback(keep_pos); });
        return;
    }
    for (auto& s : stages_) s->rollback(keep_pos);
}

void DeepseekV41Pipeline::reset() {
    if (ep_mode_) {
        ep_parallel([&] { stages_[0]->reset(); }, [&] { stages_[1]->reset(); });
        return;
    }
    for (auto& s : stages_) s->reset();
}

std::string DeepseekV41Pipeline::describe() const {
    std::string s;
    if (ep_mode_) {
        s = "pipeline " + std::to_string(stages_.size()) + " EP ranks (--ep 2, full layer stack each) | cpu: " +
            cpu_cache_info().summary();
        for (size_t k = 0; k < stages_.size(); ++k) {
            char b[160];
            std::snprintf(b, sizeof(b), "\n  rank %zu: device %d, layers 0-%d, expert shard e%%2==%zu, DSpark %s: ", k,
                          stage_dev_[k], config().n_layers - 1, k, k == 0 ? "on rank 0" : "off");
            s += b + stages_[k]->describe();
        }
        s += std::string("\n  routed AllReduce: ") + (ep_peer_.p2p ? "P2P peer-store/tiled d2d" : "host-USM staging");
    } else {
        s = "pipeline " + std::to_string(stages_.size()) + " stage(s) | cpu: " + cpu_cache_info().summary();
        for (size_t k = 0; k < stages_.size(); ++k) {
            char b[160];
            std::snprintf(b, sizeof(b), "\n  stage %zu: device %d, layers %d-%d, %.1f / %.1f GiB (%s): ", k, stage_dev_[k],
                          plan_.begin[k], plan_.end[k] - 1, plan_.need[k] / 1073741824.0, plan_.cap[k] / 1073741824.0,
                          plan_.resident[k] ? "resident" : "offload");
            s += b + stages_[k]->describe();
        }
        if (stages_.size() > 1) s += std::string("\n  stage hand-off: ") + (peer_p2p_ ? "P2P" : "pinned host");
    }
    const DeepseekV41Config& c = config();
    const int yb = ds_yoco_boundary(c);
    if (yoco_.keep > 0 && yb < c.n_layers) {
        const int first_rows = yoco_.mode == DsYocoMode::Exact ? yoco_.keep + (c.n_layers - 1 - yb) * (c.window - 1) : yoco_.keep;
        s += "\n  yoco prefill: " + std::string(yoco_.mode == DsYocoMode::Exact ? "exact" : "compact") + ", layers " +
             std::to_string(yb) + "-" + std::to_string(c.n_layers - 1) + " run the last " +
             (first_rows != yoco_.keep ? std::to_string(first_rows) + ".." : std::string()) + std::to_string(yoco_.keep) +
             " prompt tokens";
    }
    return s;
}

std::string DeepseekV41Pipeline::tier_stats() const {
    std::string s;
    for (size_t k = 0; k < stages_.size(); ++k) s += (k ? " | " : "") + std::string("stage ") + std::to_string(k) + ": " + stages_[k]->tier_stats();
    if (dec_steps_.steps() > 0) s += " | decode loop: " + decode_stats();
    return s;
}

} // namespace xe2
