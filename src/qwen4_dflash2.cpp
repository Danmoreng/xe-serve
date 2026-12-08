#include "qwen4_dflash2.hpp"
#include "json_mini.hpp"
#include "qwen4_dflash_w4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>

namespace xe2 {

namespace {

[[noreturn]] void df_fail(const std::string& why) {
    throw std::runtime_error("DFlash2 (Qwen4): " + why + " (fail-closed)");
}

// A/B switch: unset or "0" -> false, "1" -> true, anything else stops startup.
bool env_switch(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr) return false;
    const std::string s(v);
    if (s != "0" && s != "1") df_fail(std::string(name) + " must be 0 or 1 (got '" + s + "')");
    return s == "1";
}

// A/B switch with explicit default when unset; non-{0,1} stops startup.
bool env_switch_default(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr) return dflt;
    const std::string s(v);
    if (s != "0" && s != "1") df_fail(std::string(name) + " must be 0 or 1 (got '" + s + "')");
    return s == "1";
}

// Integer setting: unset -> dflt; anything but plain digits within [lo, hi] stops startup.
int env_int(const char* name, int dflt, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr) return dflt;
    const std::string s(v);
    const bool digits = !s.empty() && s.size() <= 9 &&
                        std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
    const int x = digits ? std::stoi(s) : -1;
    if (x < lo || x > hi) {
        df_fail(std::string(name) + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) +
                "] (got '" + s + "')");
    }
    return x;
}

// --dflash-vocab-map: raw little-endian int32 token ids, most useful first. Range and duplicates are
// checked by the caller against the vocabulary.
std::vector<int> read_vocab_map(const std::string& path, int V) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) df_fail("cannot open --dflash-vocab-map " + path);
    const std::streamoff bytes = f.tellg();
    if (bytes <= 0 || bytes % 4 != 0 || bytes > (std::streamoff)V * 4) {
        df_fail("--dflash-vocab-map must hold 1 .. " + std::to_string(V) + " raw int32 ids (" + path + " has " +
                std::to_string((long long)bytes) + " bytes)");
    }
    std::vector<int> ids((size_t)bytes / 4);
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(ids.data()), bytes)) df_fail("cannot read --dflash-vocab-map " + path);
    return ids;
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

Q4DFW4 w4_rows(L0Runtime& l0, const std::vector<const TensorView*>& parts, int k) {
    size_t elems = 0;
    for (auto* p : parts) elems += p->nbytes / 2;
    Q4DFW4 w{l0.alloc_device(elems / 2, 64), l0.alloc_device(elems / 128 * sizeof(float), 64)};
    size_t offset = 0;
    for (auto* p : parts) {
        auto packed = dflash::pack_w4(reinterpret_cast<const uint16_t*>(p->data), int(p->shape[0]), k);
        l0.h2d(static_cast<uint32_t*>(w.words) + offset / 8, packed.words.data(), packed.words.size()*sizeof(uint32_t));
        l0.h2d(static_cast<float*>(w.scales) + offset / 128, packed.scales.data(), packed.scales.size()*sizeof(float));
        l0.sync();
        offset += p->nbytes / 2;
    }
    return w;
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

// XE_SERVE_TS_PROFILE=1: per-kernel GPU times of one eager drafter pass (a no-op without the profiler).
void ts_report(L0Runtime& l0, const char* what, int a, std::chrono::steady_clock::time_point t0) {
    if (!l0.ts_enabled_) return;
    char tag[64];
    std::snprintf(tag, sizeof(tag), "DFlash %s=%d", what, a);
    l0.ts_dump(tag, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

} // namespace

Qwen4DFlash2Drafter::Qwen4DFlash2Drafter(Qwen4Engine& target, const std::string& kernel_dir,
                                         const std::string& draft_dir, const std::string& target_dir,
                                         const std::string& vocab_map, const Qwen4DFlash2Drafter* shared_weights,
                                         bool enable_chain)
    : target_(target), l0_(target.l0_) {
    auto t0 = std::chrono::steady_clock::now();
    if (target_.tp_rank_ != 0) df_fail("the drafter runs on TP rank 0 only");
    if (target_.h_embed_tokens_.size() != (size_t)target_.cfg_.vocab_size * target_.cfg_.hidden_size) {
        df_fail("target token embeddings are not resident on the host");
    }
    chain_enabled_ = env_switch_default("XE_DFLASH_CHAIN", enable_chain);
    if (shared_weights) {
        if (&shared_weights->target_ != &target_) df_fail("shared weights require the same target engine");
        cfg_ = shared_weights->cfg_;
        ring_cap_ = shared_weights->ring_cap_;
        n_taps_ = shared_weights->n_taps_;
        chain_enabled_ = shared_weights->chain_enabled_;
    } else {
        load_config(draft_dir);
        if (chain_enabled_) {
            // Double the ring capacity (2048 -> 4096, power-of-2 preserved) so speculative Block-1 KV
            // writes at [pos .. pos + K1 - 1] never collide with live sliding-window positions [pos - W + 1 .. pos - 1].
            ring_cap_ = std::max(ring_cap_, 2 * cfg_.sliding_window);
        }
    }
    use_w4_ = env_switch("XE_DFLASH_W4");
    head_w4_ = env_switch("XE_DFLASH_HEAD_W4");
    fused_head_ = env_switch_default("XE_DFLASH_FUSED_HEAD", head_w4_);
    small_xmx_ = env_switch("XE_DFLASH_SMALL_XMX");
    const bool bf16 = env_switch("XE_DFLASH_BF16");
    if (use_w4_ && (bf16 || env_switch("XE_DFLASH_INGEST_BF16") || !env_switch_default("XE_DFLASH_FAST_PROJ", true)))
        df_fail("XE_DFLASH_W4 is incompatible with BF16 projection/ingest or FAST_PROJ=0");
    if (cfg_.block_size > 8) df_fail("propose scratch and replay require block_size <= 8");
    if (small_xmx_ && (4 * (cfg_.hidden_size / cfg_.conv_group_size)) % 16) df_fail("small XMX requires N%16=0");
    if (shared_weights && shared_weights->use_w4_ != use_w4_) df_fail("shared drafter projection precision differs");
    use_i8_        = !bf16 && !use_w4_;
    use_ingest_i8_ = use_i8_ && !env_switch("XE_DFLASH_INGEST_BF16");
    use_fast_proj_ = use_i8_ && env_switch_default("XE_DFLASH_FAST_PROJ", true);
    use_xmx_attn_  = !env_switch("XE_DFLASH_NO_XMX_ATTN") && cfg_.block_size <= 8;
    use_graph_     = !env_switch("XE_DFLASH_NO_GRAPH");
    use_topk16_    = !env_switch("XE_DFLASH_TOPK64") && cfg_.selector_top_k <= 16;
    if ((head_w4_ && !fused_head_) || (fused_head_ && !use_topk16_))
        df_fail("W4 compact head requires fused head; fused head requires top-k <= 16 and TOPK64=0");
    load_kernels(kernel_dir);
    adaptive_k_    = env_switch_default("XE_DFLASH_ADAPTIVE_K", true);
    async_commit_  = env_switch_default("XE_ASYNC_COMMIT", true);
    defer_ctx_     = env_switch_default("XE_DFLASH_DEFER_CTX", true);
    if (adaptive_k_ && max_draft() > Qwen4AdaptiveK::kMaxK) df_fail("XE_DFLASH_ADAPTIVE_K=1 covers block_size <= 8");
    verify_cost_ = shared_weights ? shared_weights->verify_cost_ : std::make_shared<Qwen4VerifyCost>(target_.tp_size_);

    // Draft head: the compact INT8 head when asked for, the XeBit4 shadow head when the target ships one
    // (no TP exchange), else rank 0's target head.
    const char* sh_env = std::getenv("XE_DFLASH_SHADOW_HEAD");
    const bool want_shadow = target_.has_shadow_lm_head_ && sh_env && std::string(sh_env) == "1";
    const int default_compact_v = (!want_shadow && target_.use_int8_lmh_ && vocab_map.empty() && cfg_.vocab_size > 65536) ? 65536 : 0;
    const int n_fixed = env_int("XE_DFLASH_COMPACT_V", default_compact_v, 0, cfg_.vocab_size);
    if (fused_head_ && n_fixed == 0 && vocab_map.empty()) df_fail("fused head requires the compact draft head");
    if (n_fixed > 0 || !vocab_map.empty()) {
        if (want_shadow) df_fail("XE_DFLASH_COMPACT_V / --dflash-vocab-map and XE_DFLASH_SHADOW_HEAD=1 exclude each other");
        head_ = Head::CompactInt8;
        init_compact_head(n_fixed, target_dir, vocab_map);
        lm_wg_ = (head_v_ + 127) / 128;
    } else if (want_shadow) {
        head_ = Head::Shadow;
        head_v_ = target_.lm_head_draft_.N;
    } else {
        head_ = target_.use_int8_lmh_ ? Head::TargetInt8 : Head::TargetBf16;
        head_v_ = target_.vocab_local_;
        lm_wg_ = (head_ == Head::TargetInt8) ? (head_v_ + 127) / 128 : (head_v_ + 7) / 8;
    }
    topk_chunks_ = (head_v_ + 2047) / 2048;
    topk16_chunks_ = fused_head_ ? lm_wg_ : (head_v_ + 1023) / 1024;

    if (shared_weights) {
        // The second slot has independent mutable K/V, compact vocab rows, scratch, and graphs.
        // Immutable tensors belong to the same target runtime, so their device handles can be reused.
        fc_w_ = shared_weights->fc_w_;
        fc_i8_ = shared_weights->fc_i8_;
        fc_w4_ = shared_weights->fc_w4_;
        hidden_norm_w_ = shared_weights->hidden_norm_w_;
        final_norm_w_ = shared_weights->final_norm_w_;
        sel_hidden_proj_ = shared_weights->sel_hidden_proj_;
        sel_pred_cb_ = shared_weights->sel_pred_cb_;
        sel_succ_cb_ = shared_weights->sel_succ_cb_;
        d_inv_freq_ = shared_weights->d_inv_freq_;
        layers_ = shared_weights->layers_;
        const size_t bytes = (size_t)ring_cap_ * cfg_.num_kv_heads * 128 * sizeof(uint16_t);
        const size_t blk_bytes = chain_enabled_ ? (size_t)8 * cfg_.num_kv_heads * 128 * sizeof(uint16_t) : 0;
        l0_.check_vram_budget(2 * (bytes + blk_bytes) * layers_.size(), "DFlash2 slot KV");
        for (auto& layer : layers_) {
            layer.k_cache = l0_.alloc_device(bytes, 64);
            layer.v_cache = l0_.alloc_device(bytes, 64);
            layer.blk_k_save = chain_enabled_ ? l0_.alloc_device(blk_bytes, 64) : nullptr;
            layer.blk_v_save = chain_enabled_ ? l0_.alloc_device(blk_bytes, 64) : nullptr;
        }
    } else {
        load_weights(draft_dir);
    }
    alloc_scratch();
    reset_state();
    if (!shared_weights) target_.enable_dflash_taps(cfg_.target_layer_ids);

    std::string taps;
    for (int L : cfg_.target_layer_ids) taps += (taps.empty() ? "" : ",") + std::to_string(L);
    const char* head_name = (head_ == Head::Shadow)     ? "shadow-xebit4"
                          : (head_ == Head::TargetInt8) ? "target-int8"
                          : (head_ == Head::TargetBf16) ? "target-bf16" : (head_w4_ ? "compact-w4" : "compact-int8");
    std::string head_cover;
    if (head_ == Head::CompactInt8) {
        head_cover = " (" + std::to_string(static_n_) + (vocab_map.empty() ? " first ids" : " map ids") + " + " +
                     std::to_string(ring_n_) + " ring" + (far_.q_pack ? ", far rows from the target checkpoint" : "") + ")";
    } else if (head_ != Head::Shadow && target_.tp_size_ > 1) {
        // Under TP the target head on rank 0 holds ids [0, V/2) only: drafts never propose ids above it.
        head_cover = " (TP rank-0 shard: draft ids < V only)";
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const char* proj_name = use_w4_ ? "w4a16" : !use_i8_ ? "bf16" : (use_fast_proj_ ? "int8-fast" : "int8-dpas");
    const char* ingest_name = use_w4_ ? "w4a16" : use_ingest_i8_ ? (use_graph_ ? "int8-graph" : "int8-eager")
                                             : (use_graph_ ? "bf16-graph" : "bf16-eager");
    std::printf("[dflash2-q4] %d layers (H=%d I=%d Hq=%d Hkv=%d block=%d window=%d causal=%d) taps=[%s] (+1 = HC-mixed "
                "input of layer L+1) head=%s V=%d%s proj=%s attn=%s ingest=%s topk=%s propose=%s in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.num_layers, cfg_.hidden_size, cfg_.intermediate_size, cfg_.num_heads, cfg_.num_kv_heads,
                cfg_.block_size, cfg_.sliding_window, cfg_.is_causal ? 1 : 0, taps.c_str(), head_name, head_v_,
                head_cover.c_str(), proj_name, use_xmx_attn_ ? "xmx" : "scalar", ingest_name,
                fused_head_ ? "fused-top16" : use_topk16_ ? "q4df_topk16" : "qwen4_topk64",
                use_graph_ ? "graph" : "eager", ms, l0_.alloc_device_bytes_ / 1073741824.0);
    if (small_xmx_) std::printf("[dflash2-q4] small BF16 XMX conv and selector projections enabled\n");
    if (adaptive_k_ || async_commit_ || defer_ctx_ || chain_enabled_) {
        std::printf("[dflash2-q4-flags] adaptive_k=%d async_commit=%d defer_ctx=%d chain=%d ring_cap=%d\n",
                    adaptive_k_ ? 1 : 0, async_commit_ ? 1 : 0, defer_ctx_ ? 1 : 0,
                    chain_enabled_ ? 1 : 0, ring_cap_);
    }
}

void Qwen4DFlash2Drafter::load_kernels(const std::string& kernel_dir) {
    const std::string flags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    const std::string flags128 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
    mod_df2_      = l0_.load_module(kernel_dir, "qwen3_dflash2", flags);
    mod_q4df_     = l0_.load_module(kernel_dir, "qwen4_dflash2", flags);
    mod_q4df_128_ = l0_.load_module(kernel_dir, "qwen4_dflash2_decode128", flags128);
    k_rmsnorm_            = l0_.get_kernel(mod_df2_, "dflash2_rmsnorm_plain_bf16");
    k_add_rmsnorm_        = l0_.get_kernel(mod_df2_, "dflash2_add_rmsnorm_plain_bf16");
    k_gconv_              = l0_.get_kernel(mod_df2_, "dflash2_grouped_conv_bf16");
    k_ctx_kv_             = l0_.get_kernel(mod_df2_, "dflash2_ctx_kv_norm_rope_store_bf16");
    k_bf16_to_f32_        = l0_.get_kernel(mod_df2_, "dflash2_bf16_to_f32");
    k_taps_gather_        = l0_.get_kernel(mod_q4df_, "q4df_taps_gather_bf16");
    k_taps_gather_dev_    = l0_.get_kernel(mod_q4df_128_, "q4df_taps_gather_dev_bf16");
    k_ctx_kv_dev_         = l0_.get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_dev_bf16");
    k_taps_actq8_dev_     = l0_.get_kernel(mod_q4df_128_, "q4df_taps_gather_actq8_dev");
    k_rmsnorm_actq8_      = l0_.get_kernel(mod_q4df_128_, "q4df_rmsnorm_actq8");
    k_gconv_pre_actq8_    = l0_.get_kernel(mod_q4df_128_, "q4df_gconv_pre_actq8");
    k_silu_mul_actq8_     = l0_.get_kernel(mod_q4df_128_, "q4df_silu_mul_actq8");
    k_attn_merge_actq8_   = l0_.get_kernel(mod_q4df_128_, "q4df_attn_merge_actq8");
    k_gconv_post_add_rms_ = l0_.get_kernel(mod_q4df_128_, "q4df_gconv_post_add_rmsnorm_bf16");
    k_i8_dpas_nosplit_    = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_nosplit");
    k_i8_dpas_ks8_        = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks8");
    k_i8_dpas_ks16_       = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks16");
    // 256-GRF build: IGC 2.41 and 2.43 spill this kernel at 128 GRF. The drafter launches at most 32 of its
    // 16-thread work-groups, so the smaller thread count per Xe-core costs no occupancy.
    k_block_attn_xmx_     = l0_.get_kernel(mod_q4df_, "q4df_block_attn_xmx_bf16");
    k_attn_split_         = l0_.get_kernel(mod_q4df_, "q4df_block_attn_split_bf16");
    k_attn_merge_         = l0_.get_kernel(mod_q4df_, "q4df_attn_merge_bf16");
    k_qkv_rope_           = l0_.get_kernel(mod_q4df_, "q4df_qkv_norm_rope_bf16");
    k_score_edges_        = l0_.get_kernel(mod_q4df_, "q4df_score_all_edges_f32");
    k_topk16_s1_          = l0_.get_kernel(mod_q4df_, "q4df_topk16_s1");
    k_topk16_s2_          = l0_.get_kernel(mod_q4df_, "q4df_topk16_s2");
    k_head_gather_        = l0_.get_kernel(mod_q4df_, "q4df_head_gather_rows");
    k_remap_ids_          = l0_.get_kernel(mod_df2_, "dflash2_remap_ids");
    k_silu_mul_           = l0_.get_kernel(target_.mod_ops_, "silu_mul_bf16");
    k_topk64_s1_          = l0_.get_kernel(target_.mod_q4_128_, "qwen4_topk64_s1");
    k_topk64_s2_          = l0_.get_kernel(target_.mod_q4_128_, "qwen4_topk64_s2");
    k_actq8_              = l0_.get_kernel(target_.mod_q4_128_, "qwen4_actq8_rows");
    k_i8_dpas_            = l0_.get_kernel(target_.mod_q4_128_, "qwen4_i8_vnni_dpas_m8");
    k_lmh_actq8_          = l0_.get_kernel(target_.mod_q4_128_, "qwen4_lm_head_actq8");
    k_lmh_i8_             = l0_.get_kernel(target_.mod_q4_128_, "qwen4_lm_head_i8_vnni_dpas");
    k_lmh_bf16_           = l0_.get_kernel(target_.mod_ops_, "lm_head_bf16_gemv_softcap");
    if (!(use_w4_ || small_xmx_ || fused_head_)) return;
    const auto xmx = l0_.load_module(kernel_dir, "dflash_xmx", flags128);
    if (use_w4_) {
        k_w4_m8_ = l0_.get_kernel(xmx, "q4df_w4_m8");
        k_w4_m16_ = l0_.get_kernel(xmx, "q4df_w4_m16");
        k_w4_swiglu_ = l0_.get_kernel(xmx, "q4df_w4_swiglu_m8");
    }
    if (small_xmx_) k_small_xmx_ = l0_.get_kernel(xmx, "q4df_small_bf16_m8");
    if (head_w4_) {
        k_head_w4_ = l0_.get_kernel(xmx, "q4df_head_w4_top16");
        k_gather_w4_ = l0_.get_kernel(xmx, "q4df_head_gather_w4");
    } else if (fused_head_) {
        k_head_i8_top16_ = l0_.get_kernel(xmx, "q4df_head_i8_top16");
    }
}

void Qwen4DFlash2Drafter::init_compact_head(int n_fixed, const std::string& target_dir, const std::string& vocab_map) {
    const int V = cfg_.vocab_size;
    const int H = cfg_.hidden_size;
    if (!target_.use_int8_lmh_) df_fail("the compact draft head copies INT8 target head rows: unset XE_BF16_LMH");
    if (target_.vocab_start_ != 0) df_fail("the compact draft head needs the head shard that starts at id 0");

    std::vector<int> fixed;
    if (!vocab_map.empty()) {
        fixed = read_vocab_map(vocab_map, V);
        if (n_fixed > (int)fixed.size()) {
            df_fail("XE_DFLASH_COMPACT_V=" + std::to_string(n_fixed) + " exceeds the " + std::to_string(fixed.size()) +
                    " ids in --dflash-vocab-map");
        }
        if (n_fixed > 0) fixed.resize(n_fixed);
    } else {
        fixed.resize(n_fixed);
        std::iota(fixed.begin(), fixed.end(), 0);
    }
    static_n_ = (int)fixed.size();
    if (static_n_ < 16) df_fail("the compact draft head needs at least 16 fixed ids");
    ring_n_ = env_int("XE_DFLASH_COMPACT_RING", 4096, 0, 4096);
    if (static_n_ + ring_n_ > V) df_fail("XE_DFLASH_COMPACT_V + XE_DFLASH_COMPACT_RING exceed the vocabulary");
    head_v_ = static_n_ + ring_n_;

    // Unknown ids fail closed (DNR-014): every fixed id inside [0, V) and listed once.
    id_slot_.assign(V, -1);
    slot_id_.assign(head_v_, 0);
    for (int s = 0; s < static_n_; ++s) {
        const int id = fixed[s];
        if (id < 0 || id >= V) df_fail("vocab map id " + std::to_string(id) + " at index " + std::to_string(s) + " is outside [0, V)");
        if (id_slot_[id] != -1) {
            df_fail("vocab map id " + std::to_string(id) + " repeats at indices " + std::to_string(id_slot_[id]) + " and " + std::to_string(s));
        }
        id_slot_[id] = s;
        slot_id_[s] = id;
    }
    // The ring starts as the smallest ids outside the fixed rows, so every row always holds a real token.
    ring_init_.clear();
    for (int id = 0; id < V && (int)ring_init_.size() < ring_n_; ++id) {
        if (id_slot_[id] == -1) ring_init_.push_back(id);
    }
    for (int r = 0; r < ring_n_; ++r) {
        slot_id_[static_n_ + r] = ring_init_[r];
        id_slot_[ring_init_[r]] = static_n_ + r;
    }
    ring_dirty_.assign(ring_n_, 0);
    lru_reset();

    // Under TP this rank's target head holds ids [0, vocab_local_) only. Higher ids the head can hold (a fixed id,
    // or any ring id) come from INT8 rows of lm_head.weight [vocab_local_, V), quantized by the same row-wise
    // routine as the owning rank's head, so their bits match it.
    far_split_ = target_.vocab_local_;
    const int max_fixed = *std::max_element(fixed.begin(), fixed.end());
    const bool need_far = far_split_ < V && (ring_n_ > 0 || max_fixed >= far_split_);
    const size_t head_v_pad = ((size_t)head_v_ + 15) / 16 * 16;
    const size_t far_bytes = need_far ? (size_t)(V - far_split_) * (H + 4) : 0;
    const size_t weight_bytes = head_v_pad * (head_w4_ ? H/2 : H);
    const size_t scale_bytes = head_v_pad * (head_w4_ ? H/128 : 1) * sizeof(float);
    l0_.check_vram_budget(weight_bytes + scale_bytes + head_v_pad * 4 + (size_t)head_v_ * 8 + far_bytes,
                          "DFlash2 (Qwen4) compact draft head");
    if (need_far) {
        if (target_dir.empty()) df_fail("the compact draft head under TP needs the target checkpoint dir");
        SafetensorsStore st;
        st.open_dir(target_dir);
        const TensorView* lm = &expect_bf16(st, "lm_head.weight", {V, H});
        far_ = upload_bf16_rows_as_int8_vnni(l0_, reinterpret_cast<const uint16_t*>(lm->data) + (size_t)far_split_ * H,
                                             V - far_split_, H);
    }

    d_head_w_     = l0_.alloc_device(weight_bytes, 64);
    d_head_sc_    = l0_.alloc_device(scale_bytes, 64);
    d_head_ids_   = l0_.alloc_device(head_v_pad * sizeof(int), 64);
    d_head_pairs_ = l0_.alloc_device((size_t)head_v_ * 2 * sizeof(int), 64);
    h_head_pairs_ = static_cast<int*>(l0_.alloc_host((size_t)head_v_ * 2 * sizeof(int), 64));
    // The lm-head kernel reads whole 16-row blocks and masks rows >= head_v_: keep the padding rows zero.
    l0_.memset_zero(d_head_w_, weight_bytes);
    l0_.memset_zero(d_head_sc_, scale_bytes);
    l0_.memset_zero(d_head_ids_, head_v_pad * sizeof(int));
    for (int s = 0; s < head_v_; ++s) {
        h_head_pairs_[2 * s] = s;
        h_head_pairs_[2 * s + 1] = slot_id_[s];
    }
    put_head_rows(head_v_);
}

void Qwen4DFlash2Drafter::put_head_rows(int n) {
    void* w1  = far_.q_pack ? far_.q_pack : target_.lm_head_i8_w_;
    void* sc1 = far_.q_pack ? far_.d_row : target_.lm_head_i8_sc_;
    l0_.h2d(d_head_pairs_, h_head_pairs_, (size_t)n * 2 * sizeof(int));
    if (head_w4_)
        l0_.launch(k_gather_w4_, (uint32_t)n, (uint32_t)(cfg_.hidden_size/128), 1, 16, 1, 1,
                   target_.lm_head_i8_w_, target_.lm_head_i8_sc_, w1, sc1, d_head_pairs_,
                   d_head_w_, d_head_sc_, d_head_ids_, far_split_, cfg_.hidden_size);
    else l0_.launch(k_head_gather_, (uint32_t)n, 1, 1, 64, 1, 1,
               target_.lm_head_i8_w_, target_.lm_head_i8_sc_, w1, sc1, d_head_pairs_,
               d_head_w_, d_head_sc_, d_head_ids_, far_split_, cfg_.hidden_size / 32);
    // Sync before h_head_pairs_ is refilled and before a recorded propose() reads the head.
    l0_.sync();
    target_.imm_dirty_ = false;
}

// Recency order after init and reset: ring index 0 (the smallest starting id) newest, the last index oldest.
void Qwen4DFlash2Drafter::lru_reset() {
    lru_older_.resize(ring_n_);
    lru_newer_.resize(ring_n_);
    for (int r = 0; r < ring_n_; ++r) {
        lru_older_[r] = (r + 1 < ring_n_) ? r + 1 : -1;
        lru_newer_[r] = r - 1;
    }
    lru_old_ = ring_n_ - 1;
    lru_new_ = (ring_n_ > 0) ? 0 : -1;
}

void Qwen4DFlash2Drafter::lru_touch(int r) {
    if (r == lru_new_) return;
    const int older = lru_older_[r], newer = lru_newer_[r]; // newer != -1: r is not the newest
    if (older != -1) lru_newer_[older] = newer; else lru_old_ = newer;
    lru_older_[newer] = older;
    lru_older_[r] = lru_new_;
    lru_newer_[r] = -1;
    lru_newer_[lru_new_] = r;
    lru_new_ = r;
}

void Qwen4DFlash2Drafter::observe_tokens(const int* ids, int n) {
    if (head_ != Head::CompactInt8 || ring_n_ == 0 || n <= 0) return;
    const int V = cfg_.vocab_size;
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= V) df_fail("observed token id " + std::to_string(ids[i]) + " out of vocab range");
    }
    // In order: a ring id becomes the newest; a missing id replaces the ring id seen longest ago.
    std::vector<int> dirty; // ring rows rewritten by this call, each listed once
    for (int i = 0; i < n; ++i) {
        const int id = ids[i];
        int slot = id_slot_[id];
        if (slot >= 0 && slot < static_n_) continue; // fixed row
        if (slot < 0) {
            slot = static_n_ + lru_old_;
            id_slot_[slot_id_[slot]] = -1;
            slot_id_[slot] = id;
            id_slot_[id] = slot;
            if (!ring_dirty_[slot - static_n_]) {
                ring_dirty_[slot - static_n_] = 1;
                dirty.push_back(slot);
            }
        }
        lru_touch(slot - static_n_);
    }
    if (dirty.empty()) return;
    for (size_t m = 0; m < dirty.size(); ++m) {
        h_head_pairs_[2 * m] = dirty[m];
        h_head_pairs_[2 * m + 1] = slot_id_[dirty[m]];
        ring_dirty_[dirty[m] - static_n_] = 0;
    }
    put_head_rows((int)dirty.size());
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
    const auto w4_bytes = [](int64_t n) { return n / 2 + n / 128 * 4; };
    const int64_t per_layer_bytes = use_w4_ ? 2 * (bf16_e - qkv_e) + w4_bytes(proj_e + qkv_e) :
                                    2 * bf16_e + (use_i8_ ? proj_e + qkv_e + i8_sc : 2 * proj_e);
    const int64_t fc_e = H * n_taps_ * H;
    const int64_t global_bytes = (use_w4_ ? w4_bytes(fc_e) : 2 * fc_e) + 2 * (2 * H + R * H + 2 * V * R) +
                                 (use_ingest_i8_ ? (H * n_taps_ * H + 4 * H) : 0);
    l0_.check_vram_budget((size_t)(global_bytes + cfg_.num_layers * per_layer_bytes), "DFlash2 (Qwen4) drafter weights");

    const TensorView* tfc = &expect_bf16(st, "fc.weight", {H, H * n_taps_});
    if (use_w4_) fc_w4_ = w4_rows(l0_, {tfc}, H * n_taps_);
    else fc_w_ = upload_rows(l0_, {tfc});
    if (use_ingest_i8_) fc_i8_ = int8_rows(l0_, {tfc}, H * n_taps_);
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
        if (!use_w4_) lw.qkv_proj = upload_rows(l0_, {tq, tk, tv});
        if (use_w4_) {
            lw.qkv_w4 = w4_rows(l0_, {tq, tk, tv}, H);
            // Both arrays are N-tile-major. q_dim starts a fresh tile.
            lw.kv_w4 = {static_cast<uint32_t*>(lw.qkv_w4.words) + q_dim*H/8,
                        static_cast<float*>(lw.qkv_w4.scales) + q_dim*H/128};
            lw.o_w4 = w4_rows(l0_, {to}, q_dim);
            lw.gate_up_w4 = w4_rows(l0_, {tg, tu}, H);
            lw.down_w4 = w4_rows(l0_, {td}, I);
        } else if (use_i8_) {
            lw.qkv_i8     = int8_rows(l0_, {tq, tk, tv}, H);
            // Zero-copy view of K|V rows [q_dim, q_dim + 2*kv_dim) inside VNNI-packed qkv_i8 (q_dim % 16 == 0).
            lw.kv_i8.bits   = 8;
            lw.kv_i8.K      = (int)H;
            lw.kv_i8.N      = (int)(2 * kv_dim);
            lw.kv_i8.q_pack = static_cast<uint8_t*>(lw.qkv_i8.q_pack) + (size_t)q_dim * (size_t)H;
            lw.kv_i8.d_row  = static_cast<float*>(lw.qkv_i8.d_row) + q_dim;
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
        if (chain_enabled_) {
            const size_t blk_bytes = (size_t)8 * kv_dim * 2;
            lw.blk_k_save = l0_.alloc_device(blk_bytes, 64);
            lw.blk_v_save = l0_.alloc_device(blk_bytes, 64);
        }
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
    d_attn_part_o_  = l0_.alloc_device(B * Hq * (size_t)kMaxSplits * 128 * sizeof(float), 64);
    d_attn_part_ml_ = l0_.alloc_device(B * Hq * (size_t)kMaxSplits * 2 * sizeof(float), 64);
    d_attn_out_     = l0_.alloc_device(B * q_dim * 2, 64);
    d_o_out_        = l0_.alloc_device(B * H * 2, 64);
    if (!use_w4_) d_mlp_gu_ = l0_.alloc_device(B * 2 * I * 2, 64);
    d_mlp_act_      = l0_.alloc_device(B * I * 2, 64);
    d_mlp_out_      = l0_.alloc_device(B * H * 2, 64);

    if (head_ == Head::Shadow) d_logits_bf16_ = l0_.alloc_device(B * (size_t)head_v_ * 2, 64);
    if (!fused_head_) d_logits_ = l0_.alloc_device(B * (size_t)head_v_ * sizeof(float), 64);
    if (head_ != Head::Shadow) {
        if (!head_w4_) {
            d_lm_xi8_ = l0_.alloc_device(B * H, 64);
            d_lm_sx_ = l0_.alloc_device(B * sizeof(float), 64);
        }
        if (!fused_head_) {
            d_lm_wg_val_ = l0_.alloc_device(B * (size_t)lm_wg_ * sizeof(float), 64);
            d_lm_wg_idx_ = l0_.alloc_device(B * (size_t)lm_wg_ * sizeof(int), 64);
        }
    }
    const size_t part_n = std::max((size_t)topk_chunks_ * 64, (size_t)topk16_chunks_ * 16);
    d_topk_part_val_ = l0_.alloc_device(B * part_n * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device(B * part_n * sizeof(int), 64);
    if (use_i8_) {
        d_xi8_ = l0_.alloc_device(B * std::max({H, I, q_dim, (size_t)n_taps_ * H}), 64);
        d_xsx_ = l0_.alloc_device(B * sizeof(float), 64);
    }
    d_cand_val_      = l0_.alloc_device(B * tk * sizeof(float), 64);
    d_cand_idx_      = l0_.alloc_device(B * tk * sizeof(int), 64);
    d_sel_hproj_     = l0_.alloc_device(B * (size_t)cfg_.selector_rank * 2, 64);
    d_edge_scores_   = l0_.alloc_device(B * tk * tk * sizeof(float), 64);
    d_anchor_        = l0_.alloc_device(2 * sizeof(int), 64);
    d_ingest_args_   = l0_.alloc_device(2 * sizeof(int), 64);
    d_ingest_args2_  = l0_.alloc_device(2 * sizeof(int), 64);

    h_blk_emb_      = static_cast<uint16_t*>(l0_.alloc_host(B * H * 2, 64));
    h_anchor_       = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    h_ingest_args_  = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    h_ingest_args2_ = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    h_cand_idx_     = static_cast<int*>(l0_.alloc_host(B * tk * sizeof(int), 64));
    h_edge_scores_ = static_cast<float*>(l0_.alloc_host(B * tk * tk * sizeof(float), 64));
    const uint16_t* mask_row = target_.h_embed_tokens_.data() + (size_t)cfg_.mask_token_id * H;
    for (size_t r = 1; r < B; ++r) std::memcpy(h_blk_emb_ + r * H, mask_row, H * 2);
}

size_t Qwen4DFlash2Drafter::kv_ring_bytes(int valid_tokens) const {
    const int n_pos = (valid_tokens >= 0) ? std::min(valid_tokens, ring_cap_) : ring_cap_;
    return (size_t)n_pos * (size_t)cfg_.num_kv_heads * (size_t)cfg_.head_dim * 2ULL;
}

size_t Qwen4DFlash2Drafter::kv_snapshot_bytes(int valid_tokens) const {
    return 2ULL * layers_.size() * kv_ring_bytes(valid_tokens);
}

void Qwen4DFlash2Drafter::capture_kv_snapshot(std::vector<std::vector<uint8_t>>& k_out,
                                              std::vector<std::vector<uint8_t>>& v_out,
                                              int valid_tokens) {
    l0_.drain_deferred();
    l0_.sync();
    const size_t kv_bytes = kv_ring_bytes(valid_tokens);
    k_out.resize(layers_.size());
    v_out.resize(layers_.size());
    for (size_t l = 0; l < layers_.size(); ++l) {
        k_out[l].resize(kv_bytes);
        v_out[l].resize(kv_bytes);
        l0_.d2h(k_out[l].data(), layers_[l].k_cache, kv_bytes);
        l0_.d2h(v_out[l].data(), layers_[l].v_cache, kv_bytes);
    }
    l0_.sync();
}

void Qwen4DFlash2Drafter::restore_kv_snapshot(const std::vector<std::vector<uint8_t>>& k_in,
                                              const std::vector<std::vector<uint8_t>>& v_in) {
    if (k_in.size() != layers_.size() || v_in.size() != layers_.size()) {
        throw std::runtime_error("Qwen4DFlash2Drafter::restore_kv_snapshot: layer count mismatch");
    }
    l0_.drain_deferred();
    for (size_t l = 0; l < layers_.size(); ++l) {
        const void* kp = k_in[l].data();
        const void* vp = v_in[l].data();
        l0_.h2d(layers_[l].k_cache, kp, k_in[l].size());
        l0_.h2d(layers_[l].v_cache, vp, v_in[l].size());
    }
    l0_.sync();
}

void Qwen4DFlash2Drafter::reset_state() {
    l0_.drain_deferred();
    const size_t kv_bytes = (size_t)ring_cap_ * cfg_.num_kv_heads * 128 * 2;
    for (auto& lw : layers_) {
        l0_.memset_zero(lw.k_cache, kv_bytes);
        l0_.memset_zero(lw.v_cache, kv_bytes);
    }
    l0_.sync();
    target_.imm_dirty_ = false;

    // Compact head: every request starts from the same ring, whatever earlier requests saw. Two passes,
    // because an id may sit in another ring row than its starting one.
    if (head_ != Head::CompactInt8) return;
    for (int r = 0; r < ring_n_; ++r) {
        const int slot = static_n_ + r;
        if (slot_id_[slot] != ring_init_[r]) id_slot_[slot_id_[slot]] = -1;
    }
    int m = 0;
    for (int r = 0; r < ring_n_; ++r) {
        const int slot = static_n_ + r;
        if (slot_id_[slot] == ring_init_[r]) continue;
        slot_id_[slot] = ring_init_[r];
        id_slot_[ring_init_[r]] = slot;
        h_head_pairs_[2 * m] = slot;
        h_head_pairs_[2 * m + 1] = ring_init_[r];
        ++m;
    }
    lru_reset();
    if (m > 0) put_head_rows(m);
}

void Qwen4DFlash2Drafter::enqueue_ingest_slice(int n, void* d_args, const int* h_args) {
    const int H = cfg_.hidden_size;
    const int Hkv = cfg_.num_kv_heads;
    const int fc_k = n_taps_ * H;
    const int kv_n = 2 * Hkv * 128;

    // Pinned {pos0, r0}: a recorded list reads it on replay, so ingest_context() refills h_ingest_args_ first.
    l0_.h2d(d_args, h_args, 2 * sizeof(int));

    if (use_ingest_i8_) {
        l0_.launch(k_taps_actq8_dev_, (uint32_t)n, 1, 1, 256, 1, 1,
                   target_.dflash_taps_, d_xi8_, d_xsx_, d_args, H, n_taps_, target_.max_batch_);
        launch_i8_dpas(fc_i8_, d_fc_out_, n, H, fc_k);
        // Quantize hidden_norm output once for all 5 layers' kv_i8 projections.
        l0_.launch(k_rmsnorm_actq8_, (uint32_t)n, 1, 1, 256, 1, 1,
                   d_fc_out_, hidden_norm_w_, d_xi8_, d_xsx_, H, cfg_.rms_norm_eps);
        for (auto& lw : layers_) {
            launch_i8_dpas(lw.kv_i8, d_ctx_kv_, n, kv_n, H);
            l0_.launch(k_ctx_kv_dev_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
                       d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                       d_args, Hkv, ring_cap_, cfg_.rms_norm_eps);
        }
    } else {
        l0_.launch(k_taps_gather_dev_, (uint32_t)((fc_k / 8 + 63) / 64), (uint32_t)n, 1, 64, 1, 1,
                   target_.dflash_taps_, d_ctx_in_, d_args, H, n_taps_, target_.max_batch_);
        if (use_w4_) launch_w4(d_ctx_in_, fc_w4_, d_fc_out_, n, H, fc_k);
        else target_.launch_bf16_linear(d_ctx_in_, fc_w_, d_fc_out_, n, H, fc_k);
        l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1,
                   d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, cfg_.rms_norm_eps);
        const size_t kv_row0 = (size_t)cfg_.num_heads * 128 * (size_t)H;
        for (auto& lw : layers_) {
            if (use_w4_) launch_w4(d_ctx_norm_, lw.kv_w4, d_ctx_kv_, n, kv_n, H);
            else target_.launch_bf16_linear(d_ctx_norm_, static_cast<uint16_t*>(lw.qkv_proj) + kv_row0, d_ctx_kv_,
                                            n, kv_n, H);
            l0_.launch(k_ctx_kv_dev_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
                       d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                       d_args, Hkv, ring_cap_, cfg_.rms_norm_eps);
        }
    }
}

void Qwen4DFlash2Drafter::enqueue_ingest(int n) {
    // XE_ASYNC_COMMIT: this list may follow a deferred commit on the replay queue. A barrier without wait events
    // waits for all earlier work on the queue (Level Zero spec), so the order does not rest on driver behaviour.
    if (async_commit_) l0_.barrier();
    if (n <= 8) {
        enqueue_ingest_slice(n, d_ingest_args_, h_ingest_args_);
    } else {
        // n in 9..16: two <=8-row slices inside ONE recorded command list (zero eager fallback, full async defer!).
        enqueue_ingest_slice(8, d_ingest_args_, h_ingest_args_);
        enqueue_ingest_slice(n - 8, d_ingest_args2_, h_ingest_args2_);
    }
}

void Qwen4DFlash2Drafter::ingest_context(int pos0, int n, int r0, bool defer) {
    if (n <= 0) return;
    if (r0 < 0 || pos0 < 0 || r0 + n > target_.max_batch_) df_fail("ingest_context rows out of range");
    target_slot_ = target_.active_slot_; // callers ingest with their own slot selected
    if (n > ring_cap_) { // only the last ring_cap positions can ever be attended to
        r0 += n - ring_cap_;
        pos0 += n - ring_cap_;
        n = ring_cap_;
    }
    if (n <= 16) {
        l0_.wait_submission(ingest_seq_); // a deferred ingest list still reads h_ingest_args_ / h_ingest_args2_
        h_ingest_args_[0] = pos0;
        h_ingest_args_[1] = r0;
        if (n > 8) {
            h_ingest_args2_[0] = pos0 + 8;
            h_ingest_args2_[1] = r0 + 8;
        }
        if (use_graph_ && target_.use_graph_replay_ && !l0_.ts_enabled_) {
            ze_command_list_handle_t& g = graph_ingest_[n];
            if (g == nullptr) {
                g = l0_.begin_record();
                enqueue_ingest(n);
                l0_.end_record(g);
            }
            if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
            if (defer && async_commit_) { // the list starts with the ordering barrier only then
                l0_.submit_recorded(g);
                ingest_seq_ = l0_.defer_last_submission();
            } else {
                l0_.execute_recorded(g);
            }
        } else {
            const auto t0 = std::chrono::steady_clock::now();
            l0_.ts_begin();
            enqueue_ingest(n);
            l0_.sync();
            target_.imm_dirty_ = false;
            ts_report(l0_, "ingest n", n, t0);
        }
        return;
    }

    // Prefill ingest (n > 8): eager; use the same W4 weights as decode.
    const int H = cfg_.hidden_size;
    const int Hkv = cfg_.num_kv_heads;
    const int fc_k = n_taps_ * H;
    l0_.launch(k_taps_gather_, (uint32_t)((fc_k / 8 + 63) / 64), (uint32_t)n, 1, 64, 1, 1,
               target_.dflash_taps_, d_ctx_in_, H, n_taps_, target_.max_batch_, r0);
    if (use_w4_) launch_w4(d_ctx_in_, fc_w4_, d_fc_out_, n, H, fc_k);
    else target_.launch_bf16_linear(d_ctx_in_, fc_w_, d_fc_out_, n, H, fc_k);
    l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1,
               d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, cfg_.rms_norm_eps);
    // Context K|V reuse the k_proj|v_proj rows of the fused q|k|v weight.
    const size_t kv_row0 = (size_t)cfg_.num_heads * 128 * (size_t)H;
    for (auto& lw : layers_) {
        if (use_w4_) launch_w4(d_ctx_norm_, lw.kv_w4, d_ctx_kv_, n, 2 * Hkv * 128, H);
        else target_.launch_bf16_linear(d_ctx_norm_, static_cast<uint16_t*>(lw.qkv_proj) + kv_row0, d_ctx_kv_,
                                        n, 2 * Hkv * 128, H);
        l0_.launch(k_ctx_kv_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
                   d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                   pos0, Hkv, ring_cap_, cfg_.rms_norm_eps);
    }
    target_.imm_dirty_ = true;
}

void Qwen4DFlash2Drafter::enqueue_draft_logits(void* h_rows, int K) {
    const int H = cfg_.hidden_size;
    if (head_w4_) {
        l0_.launch(k_head_w4_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1, h_rows, d_head_w_, d_head_sc_,
                   d_topk_part_val_, d_topk_part_idx_, K, head_v_, H);
    } else if (head_ == Head::Shadow) {
        target_.launch_linear(target_.lm_head_draft_, h_rows, d_logits_bf16_, K);
        const int tot = K * head_v_;
        l0_.launch(k_bf16_to_f32_, (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1,
                   d_logits_bf16_, d_logits_, tot);
    } else if (head_ == Head::TargetInt8 || head_ == Head::CompactInt8) {
        const bool compact = (head_ == Head::CompactInt8);
        l0_.launch(k_lmh_actq8_, (uint32_t)K, 1, 1, 256, 1, 1, h_rows, d_lm_xi8_, d_lm_sx_, H);
        if (fused_head_) l0_.launch(k_head_i8_top16_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                   d_lm_xi8_, d_lm_sx_, d_head_w_, d_head_sc_, d_topk_part_val_, d_topk_part_idx_, K, head_v_, H);
        else l0_.launch(k_lmh_i8_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                   d_lm_xi8_, d_lm_sx_, compact ? d_head_w_ : target_.lm_head_i8_w_,
                   compact ? d_head_sc_ : target_.lm_head_i8_sc_, d_logits_,
                   d_lm_wg_val_, d_lm_wg_idx_, K, head_v_, H);
    } else {
        const float softcap = 0.0f;
        l0_.launch(k_lmh_bf16_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                   h_rows, target_.lm_head_bf16_, d_logits_, d_lm_wg_val_, d_lm_wg_idx_,
                   K, head_v_, H, softcap);
    }
}

// INT8 VNNI DPAS matmul using already-quantized d_xi8_ / d_xsx_ (M <= 8).
void Qwen4DFlash2Drafter::launch_i8_dpas(const Q4Linear& w_i8, void* y, int B, int N, int K) {
    if ((N & 15) != 0 || (K & 63) != 0) df_fail("fast INT8 DPAS needs N%16==0 and K%64==0");
    if (use_fast_proj_) {
        if (N >= 4096) {
            l0_.launch(k_i8_dpas_nosplit_, (uint32_t)((N + 127) / 128), 1, 1, 128, 1, 1,
                       d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
        } else if (N >= 1024) {
            l0_.launch(k_i8_dpas_ks8_, (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1,
                       d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
        } else {
            l0_.launch(k_i8_dpas_ks16_, (uint32_t)(N / 16), 1, 1, 256, 1, 1,
                       d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
        }
        return;
    }
    l0_.launch(k_i8_dpas_, (uint32_t)(N / 16), 1, 1, (K >= 4096) ? 256u : 128u, 1, 1,
               d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
}

// y[B, N] = x[B, K] W^T. INT8 path: per-row INT8 activations, then XMX i8 DPAS with exact int32 sums.
void Qwen4DFlash2Drafter::launch_proj(void* x, void* w_bf16, const Q4Linear& w_i8, void* y, int B, int N, int K) {
    if (!use_i8_) {
        target_.launch_bf16_linear(x, w_bf16, y, B, N, K);
        return;
    }
    l0_.launch(k_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, x, d_xi8_, d_xsx_, K);
    launch_i8_dpas(w_i8, y, B, N, K);
}

void Qwen4DFlash2Drafter::launch_w4(void* x, const Q4DFW4& w, void* y, int M, int N, int K) {
    const int tile = M <= 8 ? 8 : 16;
    l0_.launch(tile == 8 ? k_w4_m8_ : k_w4_m16_, (uint32_t)(N/16), (uint32_t)((M+tile-1)/tile), 1, 128, 1, 1,
               x, w.words, w.scales, y, M, N, K);
}

void Qwen4DFlash2Drafter::launch_small(void* x, void* w, void* y, int M, int N, int K) {
    if (small_xmx_) l0_.launch(k_small_xmx_, (uint32_t)(N/16), 1, 1, 128, 1, 1, x, w, y, M, N, K);
    else target_.launch_bf16_linear(x, w, y, M, N, K);
}

void Qwen4DFlash2Drafter::enqueue_propose(int K, int splits) {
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

    // Always order behind earlier replay-queue work (deferred commit/ingest or another slot's propose_submit).
    l0_.barrier();
    // Pinned sources: a recorded list reads them when it runs, so propose() refills them before each replay.
    l0_.h2d(d_h_, h_blk_emb_, (size_t)B * H * 2);
    l0_.h2d(d_anchor_, h_anchor_, 2 * sizeof(int));

    if (use_fast_proj_ || use_w4_) {
        auto pre_conv = [&](void* base) {
            if (use_w4_) {
                l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                           d_norm_, d_conv_coeff_, base, d_conv_out_, B, H, cfg_.conv_group_size, pre_side);
            } else {
                l0_.launch(k_gconv_pre_actq8_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_norm_, d_conv_coeff_, base, d_xi8_, d_xsx_, H, cfg_.conv_group_size);
            }
        };
        l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_h_, layers_[0].input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& lw = layers_[l];
            launch_small(d_norm_, lw.attn_conv_proj, d_conv_coeff_, B, conv_n, H);
            pre_conv(lw.attn_base_kernel);
            if (use_w4_) launch_w4(d_conv_out_, lw.qkv_w4, d_qkv_, B, qkv_n, H);
            else launch_i8_dpas(lw.qkv_i8, d_qkv_, B, qkv_n, H);

            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                       d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                       d_anchor_, Hq, Hkv, cfg_.rms_norm_eps);
            if (chain_enabled_ && lw.blk_k_save && lw.blk_v_save) {
                const size_t save_bytes = (size_t)K * (size_t)Hkv * 128 * 2;
                l0_.d2d(lw.blk_k_save, d_kb_, save_bytes);
                l0_.d2d(lw.blk_v_save, d_vb_, save_bytes);
            }
            if (use_xmx_attn_) {
                const int n_hg = (G + 7) / 8;
                l0_.launch(k_block_attn_xmx_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                           d_anchor_, B, Hq, Hkv, cfg_.sliding_window, ring_cap_, causal, attn_scale);
            } else {
                l0_.launch(k_attn_split_, (uint32_t)Hkv, (uint32_t)B, (uint32_t)splits, (uint32_t)(16 * G), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                           d_anchor_, B, Hq, Hkv, cfg_.sliding_window, ring_cap_, causal, attn_scale);
            }
            if (Hq <= 16 && !use_w4_) {
                l0_.launch(k_attn_merge_actq8_, (uint32_t)B, 1, 1, (uint32_t)(16 * Hq), 1, 1,
                           d_attn_part_o_, d_attn_part_ml_, d_xi8_, d_xsx_, Hq, splits);
                launch_i8_dpas(lw.o_i8, d_o_out_, B, H, Hq * 128);
            } else {
                l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                           d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits);
                if (use_w4_) launch_w4(d_attn_out_, lw.o_w4, d_o_out_, B, H, Hq * 128);
                else launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, B, H, Hq * 128);
            }

            l0_.launch(k_gconv_post_add_rms_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_o_out_, d_conv_coeff_, lw.attn_base_kernel, d_h_, lw.post_attention_layernorm,
                       d_norm_, H, cfg_.conv_group_size, cfg_.rms_norm_eps);

            launch_small(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, B, conv_n, H);
            pre_conv(lw.mlp_base_kernel);
            if (use_w4_) {
                l0_.launch(k_w4_swiglu_, (uint32_t)(I/16), 1, 1, 256, 1, 1,
                           d_conv_out_, lw.gate_up_w4.words, lw.gate_up_w4.scales, d_mlp_act_, B, I, H);
                launch_w4(d_mlp_act_, lw.down_w4, d_o_out_, B, H, I);
            } else {
                launch_i8_dpas(lw.gate_up_i8, d_mlp_gu_, B, 2 * I, H);
                l0_.launch(k_silu_mul_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, d_mlp_gu_, d_xi8_, d_xsx_, I);
                launch_i8_dpas(lw.down_i8, d_o_out_, B, H, I);
            }

            void* next_norm_w = (l + 1 < cfg_.num_layers) ? layers_[l + 1].input_layernorm : final_norm_w_;
            l0_.launch(k_gconv_post_add_rms_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, d_h_, next_norm_w,
                       d_norm_, H, cfg_.conv_group_size, cfg_.rms_norm_eps);
        }
    } else {
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& lw = layers_[l];
            if (l == 0) {
                l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_h_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
            } else {
                l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_h_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
            }

            launch_small(d_norm_, lw.attn_conv_proj, d_conv_coeff_, B, conv_n, H);
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                       B, H, cfg_.conv_group_size, pre_side);

            launch_proj(d_conv_out_, lw.qkv_proj, lw.qkv_i8, d_qkv_, B, qkv_n, H);
            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                       d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                       d_anchor_, Hq, Hkv, cfg_.rms_norm_eps);
            if (chain_enabled_ && lw.blk_k_save && lw.blk_v_save) {
                const size_t save_bytes = (size_t)K * (size_t)Hkv * 128 * 2;
                l0_.d2d(lw.blk_k_save, d_kb_, save_bytes);
                l0_.d2d(lw.blk_v_save, d_vb_, save_bytes);
            }
            if (use_xmx_attn_) {
                const int n_hg = (G + 7) / 8;
                l0_.launch(k_block_attn_xmx_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                           d_anchor_, B, Hq, Hkv, cfg_.sliding_window, ring_cap_, causal, attn_scale);
            } else {
                l0_.launch(k_attn_split_, (uint32_t)Hkv, (uint32_t)B, (uint32_t)splits, (uint32_t)(16 * G), 1, 1,
                           d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                           d_anchor_, B, Hq, Hkv, cfg_.sliding_window, ring_cap_, causal, attn_scale);
            }
            l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                       d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits);
            launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, B, H, Hq * 128);

            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_o_out_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                       B, H, cfg_.conv_group_size, post_side);
            l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, d_conv_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);

            launch_small(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, B, conv_n, H);
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.mlp_base_kernel, d_conv_out_,
                       B, H, cfg_.conv_group_size, pre_side);
            launch_proj(d_conv_out_, lw.gate_up, lw.gate_up_i8, d_mlp_gu_, B, 2 * I, H);
            l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)B, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, I);
            launch_proj(d_mlp_act_, lw.down, lw.down_i8, d_o_out_, B, H, I);
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, d_mlp_out_,
                       B, H, cfg_.conv_group_size, post_side);
        }

        l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_h_, d_mlp_out_, final_norm_w_, d_norm_, H, cfg_.rms_norm_eps);
    }
    void* h_mask = static_cast<uint16_t*>(d_norm_) + H; // rows 1..K predict positions anchor_pos+1 .. anchor_pos+K

    const int top_k = cfg_.selector_top_k;
    enqueue_draft_logits(h_mask, K);
    if (use_topk16_) {
        if (!fused_head_) l0_.launch(k_topk16_s1_, (uint32_t)((topk16_chunks_ + 3) / 4), (uint32_t)K, 1, 64, 1, 1,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, head_v_, topk16_chunks_);
        l0_.launch(k_topk16_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk16_chunks_, top_k);
    } else {
        l0_.launch(k_topk64_s1_, (uint32_t)((topk_chunks_ + 3) / 4), (uint32_t)K, 1, 64, 1, 1,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, head_v_, topk_chunks_);
        l0_.launch(k_topk64_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk_chunks_, top_k);
    }
    // Compact head: top-k indices are head rows; the selector and the host need token ids.
    if (head_ == Head::CompactInt8) {
        l0_.launch(k_remap_ids_, (uint32_t)((K * top_k + 255) / 256), 1, 1, 256, 1, 1,
                   d_cand_idx_, d_head_ids_, K * top_k);
    }

    launch_small(h_mask, sel_hidden_proj_, d_sel_hproj_, K, cfg_.selector_rank, H);
    l0_.launch(k_score_edges_, (uint32_t)K, (uint32_t)top_k, 1, 16, 1, 1,
               sel_pred_cb_, sel_succ_cb_, d_sel_hproj_, d_cand_idx_, d_cand_val_,
               d_edge_scores_, d_anchor_, top_k);

    l0_.d2h(h_cand_idx_,    d_cand_idx_,    (size_t)K * top_k * sizeof(int));
    l0_.d2h(h_edge_scores_, d_edge_scores_, (size_t)K * top_k * top_k * sizeof(float));
}

bool Qwen4DFlash2Drafter::propose_submit(int anchor_tok, int anchor_pos, int K) {
    if (K < 1 || K > cfg_.block_size - 1) df_fail("propose K out of range [1 .. block_size-1]");
    if (anchor_tok < 0 || anchor_tok >= cfg_.vocab_size) df_fail("anchor token out of vocab range");
    if (anchor_pos < 0) df_fail("negative anchor position");
    const int H = cfg_.hidden_size;
    // The key split count follows the deepest block row and fixes the attention grid, so it keys the graph.
    const int max_keys = std::min(anchor_pos, cfg_.sliding_window - 1) + 1 + K;
    const int splits = std::clamp((max_keys + 127) / 128, 1, kMaxSplits);

    std::memcpy(h_blk_emb_, target_.h_embed_tokens_.data() + (size_t)anchor_tok * H, (size_t)H * 2);
    h_anchor_[0] = anchor_pos;
    h_anchor_[1] = anchor_tok;
    observe_tokens(&anchor_tok, 1); // compact head: the anchor joins the ring before drafting
    verify_cost_->note_submit();
    if (use_graph_ && target_.use_graph_replay_ && !l0_.ts_enabled_) {
        ze_command_list_handle_t& g = graph_propose_[K][splits];
        if (g == nullptr) {
            g = l0_.begin_record();
            enqueue_propose(K, splits);
            l0_.end_record(g);
        }
        // ingest_context leaves work on the immediate list; the replay queue does not order behind it.
        if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
        l0_.submit_recorded(g);
        return true;
    }
    l0_.drain_deferred();
    const auto t0 = std::chrono::steady_clock::now();
    l0_.ts_begin();
    enqueue_propose(K, splits);
    l0_.sync();
    target_.imm_dirty_ = false;
    ts_report(l0_, "propose K", K, t0);
    return false;
}

unsigned Qwen4DFlash2Drafter::recorded_verify_mask(int K, bool topk) const {
    if (!target_.use_graph_replay_ || l0_.ts_enabled_ || target_.mrope_step_active_ ||
        target_slot_ < 0 || target_slot_ >= 8) {
        return ~0u;
    }
    unsigned mask = 0;
    for (int k = 1; k <= K; ++k) {
        const int bucket = target_.depth_bucket(h_anchor_[0] + k); // the deepest verify row picks the list
        if (target_.graph_verify_[target_slot_][1 + k][bucket][topk ? 1 : 0]) mask |= 1u << k;
    }
    return mask;
}

void Qwen4DFlash2Drafter::propose_finish(int K, const SamplingParams& sp, Sampler& sampler,
                                         int* draft_out, int* q_ids_out, float* q_probs_out,
                                         float* conf_out) {
    // TP ranks always take the top-k list; one GPU takes it only for GPU top-k sampling.
    verify_cost_->note_finish(recorded_verify_mask(K, target_.tp_size_ > 1 || sp.uses_gpu_topk()));
    // Greedy (T=0) or sampled chain over the selector's edge scores; q = the distribution each draft was drawn from.
    const int top_k = cfg_.selector_top_k;
    int prev_idx = 0;
    float local_probs[64];
    for (int step = 0; step < K; ++step) {
        const float* row = h_edge_scores_ + ((size_t)step * top_k + prev_idx) * top_k;
        // Taken before this step's draw: an adaptive-K rule may use it to decide whether this draft is verified
        // (the drawn candidate's own q may not; see qwen4_adaptive_k.hpp).
        if (conf_out) conf_out[step] = top_prob_t1(row, top_k);
        float* p_dst = q_probs_out ? (q_probs_out + (size_t)step * top_k) : local_probs;
        const int chosen = sampler.sample_small_logits(row, top_k, sp.temperature, p_dst);
        draft_out[step] = h_cand_idx_[step * top_k + chosen];
        if (q_ids_out) {
            std::memcpy(q_ids_out + (size_t)step * top_k, h_cand_idx_ + (size_t)step * top_k, (size_t)top_k * sizeof(int));
        }
        prev_idx = chosen;
    }
}

void Qwen4DFlash2Drafter::stage_chain_kv(int blk1_pos, int blk1_k) {
    if (!chain_enabled_) df_fail("stage_chain_kv called without chain_enabled");
    if (blk1_pos < 0 || blk1_k < 1 || blk1_k > max_draft()) df_fail("stage_chain_kv args out of range");
    if (ring_cap_ < cfg_.sliding_window + blk1_k) df_fail("ring_cap too small for non-destructive 2-block chaining");
    const size_t row_bytes = (size_t)cfg_.num_kv_heads * 128 * 2;
    const int slot0 = blk1_pos % ring_cap_;
    const int n1 = std::min(blk1_k, ring_cap_ - slot0);
    const int n2 = blk1_k - n1;
    for (auto& lw : layers_) {
        l0_.d2d(static_cast<uint8_t*>(lw.k_cache) + (size_t)slot0 * row_bytes, lw.blk_k_save, (size_t)n1 * row_bytes);
        l0_.d2d(static_cast<uint8_t*>(lw.v_cache) + (size_t)slot0 * row_bytes, lw.blk_v_save, (size_t)n1 * row_bytes);
        if (n2 > 0) {
            l0_.d2d(lw.k_cache, static_cast<const uint8_t*>(lw.blk_k_save) + (size_t)n1 * row_bytes, (size_t)n2 * row_bytes);
            l0_.d2d(lw.v_cache, static_cast<const uint8_t*>(lw.blk_v_save) + (size_t)n1 * row_bytes, (size_t)n2 * row_bytes);
        }
    }
    l0_.sync();
    target_.imm_dirty_ = false;
}

void Qwen4DFlash2Drafter::propose(int anchor_tok, int anchor_pos, int K, const SamplingParams& sp,
                                  Sampler& sampler, int* draft_out, int* q_ids_out, float* q_probs_out,
                                  float* conf_out) {
    if (propose_submit(anchor_tok, anchor_pos, K)) {
        l0_.sync_queue();
    }
    propose_finish(K, sp, sampler, draft_out, q_ids_out, q_probs_out, conf_out);
}

void Qwen4DFlash2Drafter::propose_chained(int blk1_pos, int blk1_k, int anchor_tok, int K2,
                                          const SamplingParams& sp, Sampler& sampler,
                                          int* draft_out, int* q_ids_out, float* q_probs_out,
                                          float* conf_out) {
    if (!chain_enabled_) df_fail("propose_chained requires chain_enabled");
    stage_chain_kv(blk1_pos, blk1_k);
    propose(anchor_tok, blk1_pos + blk1_k, K2, sp, sampler, draft_out, q_ids_out, q_probs_out, conf_out);
}

} // namespace xe2
