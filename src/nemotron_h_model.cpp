// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "nemotron_h_model.hpp"

#include "env_flag.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "nemotron_h_exl3.hpp"
#include "nemotron_h_layout.hpp"
#include "qwen4_i8_tiers.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <thread>

namespace xe2 {
namespace {

[[noreturn]] void nh_fail(const std::string& why) { throw std::runtime_error("NemotronH engine: " + why + " (fail-closed)"); }

constexpr const int* kSplits = kNhSplits;
int split_bucket(int pos) { return nh_split_bucket(pos); }

} // namespace

NemotronHEngine::NemotronHEngine(L0Runtime& l0, const std::string& kernel_dir, const std::string& model_dir, int max_seq,
                                 int num_slots)
    : l0_(l0), max_seq_(max_seq) {
    if (num_slots < 1 || num_slots > kMaxSlots) {
        nh_fail("num_slots " + std::to_string(num_slots) + " must be in [1, " + std::to_string(kMaxSlots) + "]");
    }
    num_slots_ = num_slots;
    slot_pos_.assign((size_t)num_slots_, 0);
    const auto t0 = std::chrono::steady_clock::now();
    load(kernel_dir, model_dir);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[nemotron_h] %d layers (%d mamba, %d attention, %d moe), H=%d, E=%d top-%d, quant=%s, max_seq=%d%s, "
                "loaded in %.1f s | GPU alloc %.2f GiB\n",
                cfg_.num_layers, cfg_.count(NemotronHLayer::Mamba), cfg_.count(NemotronHLayer::Attention),
                cfg_.count(NemotronHLayer::Moe), cfg_.hidden_size, cfg_.n_routed_experts, cfg_.top_k, quant_name(cfg_.quant),
                max_seq_, num_slots_ > 1 ? (", slots=" + std::to_string(num_slots_)).c_str() : "",
                ms / 1000.0, l0_.alloc_device_bytes_ / 1073741824.0);
}

void NemotronHEngine::load(const std::string& kernel_dir, const std::string& model_dir) {
    prefill_w8a8_ = !env_flag_on("XE_NO_NH_W8A8_PREFILL");
    prefill_moe_w4a8_ = prefill_w8a8_ && !env_flag_on("XE_NO_NH_MOE_W4A8");
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) nh_fail("cannot open " + model_dir + "/config.json");
    const JsonVal root = JsonParser::parse(std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()));
    cfg_ = parse_nemotron_h_config(root);
    SafetensorsStore st;
    st.open_dir(model_dir);
    const XeFitqDetectResult xf_det = detect_xefitq_format_or_throw(st);
    xefitq_v4_ = (xf_det.tag == QuantFormatTag::XeFitqV4 || xf_det.tag == QuantFormatTag::XeFitqV4p1);
    exl3_ = !xefitq_v4_ && (cfg_.quant == NemotronHQuant::Exl3Mul1);
    if (cfg_.quant != NemotronHQuant::XeBit4Mixed && !exl3_ && !xefitq_v4_) {
        nh_fail(std::string("checkpoint format '") + quant_name(cfg_.quant) +
                "' has no GPU path; xebit4_mixed (tools/quantize_nemotron_h_xebit4.py), exl3 mul1, and xefitq_v4 load");
    }
    if (xefitq_v4_) {
        xefitq_prefill_policy_ = parse_exl3_prefill_dtype(env_str("XE_EXL3_PREFILL_DTYPE"));
        xefitq_state_ = std::make_unique<XeFitqV4EngineState>();
        xefitq_state_->info.detect = xf_det;
        xefitq_state_->info.num_layers = cfg_.num_layers;
        xefitq_state_->info.layer_end = cfg_.num_layers;
        xefitq_state_->env = read_xefitq_v4_env_flags();
    }
    if (exl3_) nemotron_h_attach_exl3(cfg_, Exl3Config::load_dir(model_dir));  // per-tensor bitrates, fail-closed
    // NemotronH runs the EXL3 dense spine only as int8_had128 (no native dense trellis path), so XE_EXL3_DENSE_I8=0
    // has nothing to select: refuse it rather than silently ignore it.
    if (exl3_ && !exl3_parse_dense_i8_env(std::getenv("XE_EXL3_DENSE_I8"))) {
        nh_fail("XE_EXL3_DENSE_I8=0: NemotronH EXL3 runs the dense spine as int8_had128 only");
    }
    const NemotronHConfig& c = cfg_;
    if (!root.has("max_position_embeddings") || root.at("max_position_embeddings").type != JsonVal::Number) {
        nh_fail("config needs max_position_embeddings");
    }
    const int64_t max_pos = root.at("max_position_embeddings").as_int();
    if (max_seq_ <= 0 || max_seq_ > max_pos) {
        nh_fail("max_seq " + std::to_string(max_seq_) + " must be in [1, max_position_embeddings " + std::to_string(max_pos) + "]");
    }
    const int H = c.hidden_size, E = c.n_routed_experts, D = c.head_dim, Hq = c.num_heads, Hkv = c.num_kv_heads;
    const int GS = c.mamba_inner() / c.mamba_n_groups;
    // EXL3 / XeFITQ pads in_proj's output to a multiple of 128; the Mamba kernels read its rows with this stride.
    zx_n_ = (exl3_ || xefitq_v4_) ? nh_exl3_pad128(c.mamba_in_proj_n()) : c.mamba_in_proj_n();
    // Kernel geometry limits (each check names the kernel that needs it).
    if (D != 128) nh_fail("attn_gqa_bf16_d128 and attn_prefill_gqa_xmx_d128 need head_dim 128");
    if (Hq % Hkv != 0 || Hq / Hkv > 16) nh_fail("attn_gqa_bf16_d128 and attn_prefill_gqa_xmx_d128 need Hq % Hkv == 0 and Hq / Hkv <= 16");
    if (c.mamba_head_dim % 8 != 0 || c.ssm_state_size % 16 != 0) nh_fail("nh_mamba_ssm_step_bf16 needs head_dim % 8 and state % 16");
    if (GS % 256 != 0 || GS / 256 > 8) nh_fail("nh_gated_rmsnorm_bf16 needs a group of 256..2048 in steps of 256");
    if (c.conv_kernel < 2 || c.conv_kernel > 8) nh_fail("nh_mamba_conv_silu_chunk_bf16 needs conv_kernel in [2, 8]");
    if (E > 256 || c.top_k > 16) nh_fail("nh_router_sigmoid_topk needs E <= 256 and top_k <= 16");
    if (!exl3_ && !xefitq_v4_ && (H % 64 != 0 || c.routed_down_k_pad % 64 != 0 || c.moe_intermediate_size % 16 != 0)) {
        nh_fail("nh_pf_moe_x4_*_xmx_t64 need K % 64 == 0 and the expert width % 16 == 0");
    }
    if (c.ssm_state_size > 128) nh_fail("nh_mamba_ssm_chunk_bf16 keeps at most 128 state values per channel in registers");
    for (int k : {H, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size}) {
        if (k % 128 != 0) nh_fail("qwen4_i8_row_prefill needs every int8 input width to be a multiple of 128");
    }
    if (H % 128 != 0 || c.routed_down_k_pad % 128 != 0 || (!exl3_ && !xefitq_v4_ && c.moe_intermediate_size % 16 != 0)) {
        nh_fail("the routed expert kernels need H and the padded down width to be multiples of 128");
    }
    for (int n : {zx_n_, H, c.q_dim() + 2 * c.kv_dim(), c.shared_intermediate_size}) {
        if (n % 16 != 0) nh_fail("qwen4_i8_row_decode_pf needs every int8 output width to be a multiple of 16");
    }
    // The EXL3 lm_head kernel writes every (padded) vocabulary column; a padded column would join the argmax.
    if (exl3_ && c.vocab_size % 128 != 0) nh_fail("exl3_mul1_lmhead_dec needs vocab_size to be a multiple of 128");

    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops",
                               "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_moe_ = l0_.load_module(kernel_dir, "qwen4_moe_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_moe_pre_ = l0_.load_module(kernel_dir, "qwen4_moe_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_i8_ = l0_.load_module(kernel_dir, "qwen4_i8_tiers_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    mod_i8_pre_ = l0_.load_module(kernel_dir, "qwen4_i8_tiers",
                                  "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread "
                                  "-ze-opt-large-register-file");
    k_embed_ = l0_.get_kernel(mod_xe2_, "embed_lookup_scale_bf16");
    k_rmsnorm_ = l0_.get_kernel(mod_xe2_, "rmsnorm_bf16");
    k_add_rmsnorm_ = l0_.get_kernel(mod_xe2_, "add_rmsnorm_bf16");
    k_conv_ = l0_.get_kernel(mod_xe2_, "nh_mamba_conv_silu_step_bf16");
    k_ssm_ = l0_.get_kernel(mod_xe2_, "nh_mamba_ssm_step_bf16");
    k_gnorm_ = l0_.get_kernel(mod_xe2_, "nh_gated_rmsnorm_bf16");
    k_relu2_ = l0_.get_kernel(mod_xe2_, "nh_relu2_bf16");
    k_router_ = l0_.get_kernel(mod_xe2_, "nh_router_sigmoid_topk");
    k_qkv_store_ = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_bf16");
    k_attn_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d128");
    k_attn_s2_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_stage2");
    k_gemv_f32_ = l0_.get_kernel(mod_xe2_, "lm_head_bf16_xmx_f32");
    k_argmax_s1_ = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_ = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_ = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_ = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");
    k_mass_s1_ = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage1");
    k_mass_s2_ = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage2");
    k_fwht_ = l0_.get_kernel(mod_moe_, "qwen4_fwht128_bf16");
    k_up_ = l0_.get_kernel(mod_moe_, "nh_moe_x4_up_relu2_prerot");
    k_down_ = l0_.get_kernel(mod_moe_, "qwen4_moe_x4_down_red_prerot");
    k_i8_ = l0_.get_kernel(mod_i8_, "qwen4_i8_row_decode_pf");
    k_i8_pre_ = l0_.get_kernel(mod_i8_pre_, "qwen4_i8_row_prefill");
    if (prefill_w8a8_) {
        k_i8_w8a8_pre_ = l0_.get_kernel(mod_i8_pre_, "qwen4_i8_row_w8a8_g128_prefill");
        k_actq_g128_ = l0_.get_kernel(mod_xe2_, "nh_fwht128_actq8_g128");
        k_relu2_actq_g128_ = l0_.get_kernel(mod_xe2_, "nh_relu2_had128_actq8_g128");
        if (GS <= 1024 && c.mamba_n_groups <= 16) {
            k_gnorm_actq_g128_ = l0_.get_kernel(mod_xe2_, "nh_gated_rmsnorm_had128_actq8_g128");
        }
    }
    k_bucket_hist_ = l0_.get_kernel(mod_moe_, "qwen4_moe_bucket_slm_hist");
    k_bucket_scatter_ = l0_.get_kernel(mod_moe_, "qwen4_moe_bucket_slm_scatter");
    k_up_tile_ = l0_.get_kernel(mod_moe_pre_, "nh_pf_moe_x4_up_relu2_xmx_t64");
    k_down_tile_ = l0_.get_kernel(mod_moe_pre_, "nh_pf_moe_x4_down_xmx_t64");
    prefill_moe_w4a8_ = prefill_moe_w4a8_ && !exl3_ && !xefitq_v4_ && c.routed_down_k_pad <= 10240;
    if (prefill_moe_w4a8_) {
        mod_hf128_ = l0_.load_module(kernel_dir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
        k_fwht128_actq_ = l0_.get_kernel(mod_hf128_, "fused_fwht128_actq");
        k_relu2_actq_ = l0_.get_kernel(mod_moe_, "nh_moe_relu2_had128_actq8");
        k_gather_i8_ = l0_.get_kernel(mod_moe_, "qwen4_moe_gather_i8");
        k_x4_tile_i8_ = l0_.get_kernel(mod_moe_pre_, "qwen4_moe_w4a8_dpas_tile256_bf16");
    }
    k_moe_reduce_ = l0_.get_kernel(mod_moe_, "nh_moe_reduce_rows128_bf16");
    k_conv_chunk_ = l0_.get_kernel(mod_xe2_, "nh_mamba_conv_silu_chunk_bf16");
    k_conv_state_ = l0_.get_kernel(mod_xe2_, "nh_mamba_conv_state_chunk_bf16");
    k_ssm_chunk_ = l0_.get_kernel(mod_xe2_, "nh_mamba_ssm_chunk_bf16");
    if (c.ssm_state_size == 128 && c.mamba_head_dim % 16 == 0) {
        k_ssm_rows128_ = l0_.try_get_kernel(mod_xe2_, "nh_mamba_ssm_rows128_bf16");
    }
    k_attn_pre_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_xmx_d128");
    if (num_slots_ > 1) {  // multi-slot decode kernels of the same module; a pack without them fails closed here
        k_conv_slots_ = l0_.get_kernel(mod_xe2_, "nh_mamba_conv_silu_step_slots_bf16");
        k_ssm_slots_ = l0_.get_kernel(mod_xe2_, "nh_mamba_ssm_step_slots_bf16");
        k_qkv_store_slots_ = l0_.get_kernel(mod_xe2_, "nh_qkv_rope_store_slots_bf16");
        k_attn_slots_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d128_slots");
    }
    if (exl3_) load_exl3_kernels(kernel_dir);
    if (xefitq_v4_) {
        xefitq_kernels_.try_load(l0_, kernel_dir);
        xefitq_kernels_.require_loaded("NemotronHEngine");
    }

    if (!xefitq_v4_) {
        std::map<std::string, NemotronHTensorInfo> inv;
        for (const auto& kv : st.tensors()) inv[kv.first] = {kv.second.dtype, kv.second.shape};
        (void)validate_nemotron_h_tensors(c, inv);  // every name, dtype and shape; throws naming the first mismatch
    }

    // VRAM: every tensor is resident (int8 linears keep their byte size after VNNI packing; an EXL3 dense linear
    // becomes K * Np int8 + Np FP32 scales instead of its trellis), plus KV and state.
    uint64_t weight_bytes = 0;
    for (const auto& kv : st.tensors()) weight_bytes += kv.second.nbytes;
    if (exl3_) {
        for (const NhExl3Linear& lin : nemotron_h_exl3_linears(c)) {
            if (lin.role != NhExl3Role::Dense) continue;
            const uint64_t Np = (uint64_t)nh_exl3_pad128(lin.N);
            weight_bytes += (uint64_t)lin.K * Np + Np * 4;
            weight_bytes -= st.get(lin.name + ".trellis").nbytes;
        }
    }
    // KV and Mamba state are per slot ([num_slots, ...] arrays).
    const uint64_t kv_bytes = (uint64_t)c.count(NemotronHLayer::Attention) * 2 * (uint64_t)max_seq_ * Hkv * D * 2 * (uint64_t)num_slots_;
    const uint64_t state_bytes = (uint64_t)c.count(NemotronHLayer::Mamba) *
                                 ((uint64_t)c.mamba_inner() * c.ssm_state_size * 4 + (uint64_t)(c.conv_kernel - 1) * c.mamba_conv_dim() * 2) *
                                 (uint64_t)num_slots_;
    // Prompt-chunk scratch (kMaxChunk rows, allocated below): every per-row buffer, rounded up by 64 MiB of slack.
    const uint64_t act_wide = (uint64_t)std::max({H, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size,
                                                  c.routed_down_k_pad});
    const uint64_t row_bytes = 2ull * (4 * H + 3 * std::max({H, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size,
                                                              c.routed_down_k_pad}) +
                                       zx_n_ + c.mamba_conv_dim() + c.mamba_inner() + c.q_dim() + 2 * c.kv_dim() +
                                       2 * c.q_dim() + 3 * c.shared_intermediate_size + 2 * c.top_k * c.routed_down_k_pad +
                                       c.top_k * H + (exl3_ ? c.top_k * std::max(H, c.routed_down_k_pad) : 0)) +
                               4ull * (E + 4 * c.top_k + 3) +
                               (prefill_w8a8_ ? act_wide + act_wide / 32 : 0ull) + (prefill_moe_w4a8_ ? 4ull * c.top_k : 0ull);
    const uint64_t scratch_bytes = (uint64_t)kMaxChunk * row_bytes + (64ull << 20);
    l0_.check_vram_budget(weight_bytes + kv_bytes + state_bytes + scratch_bytes + (256ull << 20),
                          "NemotronH weights + KV + state + prompt-chunk scratch");
    if (num_slots_ > 1) {  // the per-slot KV and Mamba state of a multi-slot engine
        std::printf("[nemotron_h] VRAM: weights %.2f GiB, K/V %.2f GiB, Mamba state %.2f GiB (%d slots), prompt-chunk scratch %.2f GiB\n",
                    weight_bytes / 1073741824.0, kv_bytes / 1073741824.0, state_bytes / 1073741824.0, num_slots_,
                    scratch_bytes / 1073741824.0);
    }

    // Hadamard-128 sign vectors of the int8_had128 input widths: the checkpoint's (xebit4_mixed, SHA-256 pinned) or,
    // for EXL3, the engine's own seed-101 vectors that the load-time unpack folds into the weights.
    std::map<int, std::vector<int8_t>> signs_host;
    if (exl3_) {
        for (int k : {H, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size}) {
            if (!signs_host.count(k)) signs_host[k] = make_hadamard_signs(k, 101, "", false);
        }
    } else {
        for (const auto& kv : c.hadamard_sign_sha256) signs_host[kv.first] = make_hadamard_signs(kv.first, 101, kv.second, true);
    }
    for (const auto& kv : signs_host) {
        void* d = l0_.alloc_device(kv.second.size(), 64);
        l0_.h2d(d, kv.second.data(), kv.second.size());
        l0_.sync();
        signs_[kv.first] = d;
    }
    for (int k : {H, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size}) {
        if (!signs_.count(k)) nh_fail("no Hadamard sign vector for K = " + std::to_string(k));
    }
    if (!exl3_ && !signs_.count(c.routed_down_k_pad)) nh_fail("no Hadamard sign vector for the routed down width");

    SafetensorsStore::H2DStream stream(l0_);
    auto raw = [&](const std::string& name) {
        const TensorView& tv = st.get(name);
        void* d = l0_.alloc_device(tv.nbytes, 64);
        stream.upload(st, tv, d);
        return d;
    };
    auto upload_i8 = [&](I8Linear& lin, const std::vector<int8_t>& w, const std::vector<float>& sc) {
        const std::vector<uint32_t> vn = i8tiers::i8_pack_vnni(w.data(), lin.N, lin.K);
        lin.w = l0_.alloc_device(vn.size() * 4, 64);
        lin.sc = l0_.alloc_device(sc.size() * 4, 64);
        l0_.h2d(lin.w, vn.data(), vn.size() * 4);
        l0_.h2d(lin.sc, sc.data(), sc.size() * 4);
        l0_.sync();
        lin.ks = i8tiers::i8_dec_pf_ks(lin.N, lin.K, 8, true);
    };
    // int8_had128 linears (row-concatenated when several share one input): VNNI pack on the host, then upload.
    auto i8lin = [&](const std::vector<std::string>& names) {
        I8Linear lin;
        std::vector<int8_t> w;
        std::vector<float> sc;
        for (const auto& n : names) {
            const TensorView& tw = st.get(n + ".i8_weight");
            const TensorView& ts = st.get(n + ".i8_scale");
            const int N = (int)tw.shape[0], K = (int)tw.shape[1];
            if (lin.K != 0 && lin.K != K) nh_fail("fused int8 linears disagree on K at " + n);
            lin.K = K;
            lin.N += N;
            w.insert(w.end(), (const int8_t*)tw.data, (const int8_t*)tw.data + tw.nbytes);
            sc.insert(sc.end(), (const float*)ts.data, (const float*)ts.data + N);
        }
        upload_i8(lin, w, sc);
        return lin;
    };
    const int x3_threads = std::max(1, std::min(32, (int)std::thread::hardware_concurrency()));
    // EXL3 dense linears -> int8_had128 rows (exl3_unpack_part_to_i8_had128 folds the engine's signs for K), rows of
    // several parts concatenated in order. Output widths keep the checkpoint's 128 padding (only in_proj pads; the
    // Mamba kernels read its rows with stride zx_n_ and never read the padded columns).
    auto i8x3 = [&](const std::vector<std::string>& names) {
        I8Linear lin;
        std::vector<int8_t> w;
        std::vector<float> sc;
        for (const auto& n : names) {
            const TensorView& tr = st.get(n + ".trellis");
            const TensorView& mk = st.get(n + ".mul1");
            nemotron_h_exl3_check_mul1(n, mk.data, mk.nbytes);
            const int K = (int)tr.shape[0] * 16, Np = (int)tr.shape[1] * 16, bits2 = c.exl3_bits2.at(n);
            if (lin.K != 0 && lin.K != K) nh_fail("fused EXL3 linears disagree on K at " + n);
            const std::vector<int8_t>& sg = signs_host.at(K);
            const size_t r0 = w.size();
            w.resize(r0 + (size_t)Np * K);
            sc.resize((size_t)lin.N + Np);
            exl3_unpack_part_to_i8_had128(reinterpret_cast<const uint16_t*>(tr.data),
                                          reinterpret_cast<const uint16_t*>(st.get(n + ".suh").data),
                                          reinterpret_cast<const uint16_t*>(st.get(n + ".svh").data), sg.data(), K, Np,
                                          bits2, w.data() + r0, sc.data() + lin.N, x3_threads);
            lin.K = K;
            lin.N += Np;
        }
        upload_i8(lin, w, sc);
        return lin;
    };
    // EXL3 routed experts of one projection, stacked: per expert the canonical super-tile repack, suh and svh (the
    // padded output columns get svh 0, so they come out exactly 0 like the sliced exllamav3 output).
    auto x3stack = [&](const std::string& m, const char* proj, int N_real) {
        X3Stack s;
        const TensorView& tr0 = st.get(m + "experts.0." + proj + ".trellis");
        s.K = (int)tr0.shape[0] * 16;
        s.N = (int)tr0.shape[1] * 16;
        s.bits2 = c.exl3_bits2.at(m + "experts.0." + proj);
        const size_t words = exl3_supertile_words(s.K, s.N, s.bits2);
        std::vector<uint32_t> wp((size_t)E * words);
        std::vector<uint16_t> su((size_t)E * s.K), sv((size_t)E * s.N);
        for (int e = 0; e < E; ++e) {
            const std::string n = m + "experts." + std::to_string(e) + "." + proj;
            const TensorView& mk = st.get(n + ".mul1");
            nemotron_h_exl3_check_mul1(n, mk.data, mk.nbytes);
            std::memcpy(su.data() + (size_t)e * s.K, st.get(n + ".suh").data, (size_t)s.K * 2);
            std::memcpy(sv.data() + (size_t)e * s.N, st.get(n + ".svh").data, (size_t)s.N * 2);
            nh_exl3_zero_pad_svh(sv.data() + (size_t)e * s.N, N_real, s.N);
        }
        std::vector<std::thread> th;
        for (int t = 0; t < x3_threads; ++t) {
            th.emplace_back([&, t] {
                for (int e = t; e < E; e += x3_threads) {
                    const std::string n = m + "experts." + std::to_string(e) + "." + proj;
                    exl3_pack_supertile_into(reinterpret_cast<const uint16_t*>(st.get(n + ".trellis").data), s.K, s.N, s.bits2,
                                             wp.data() + (size_t)e * words, 1);
                }
            });
        }
        for (auto& x : th) x.join();
        s.w = l0_.alloc_device(wp.size() * 4, 64);
        s.suh = l0_.alloc_device(su.size() * 2, 64);
        s.svh = l0_.alloc_device(sv.size() * 2, 64);
        l0_.h2d(s.w, wp.data(), wp.size() * 4);
        l0_.h2d(s.suh, su.data(), su.size() * 2);
        l0_.h2d(s.svh, sv.data(), sv.size() * 2);
        l0_.sync();  // the staging vectors die at return
        return s;
    };
    auto lin = [&](const std::vector<std::string>& names) { return exl3_ ? i8x3(names) : i8lin(names); };
    size_t router_changed = 0;

    embed_ = raw("backbone.embeddings.weight");
    norm_f_ = raw("backbone.norm_f.weight");
    if (exl3_) {
        const TensorView& tr = st.get("lm_head.trellis");
        const TensorView& mk = st.get("lm_head.mul1");
        nemotron_h_exl3_check_mul1("lm_head", mk.data, mk.nbytes);
        lm_x3_.bits2 = c.exl3_bits2.at("lm_head");
        lm_x3_.K = (int)tr.shape[0] * 16;
        lm_x3_.N = (int)tr.shape[1] * 16;
        std::vector<uint32_t> wp;
        exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tr.data), lm_x3_.K, lm_x3_.N, lm_x3_.bits2, wp, x3_threads);
        lm_x3_.w_pack = l0_.alloc_device(wp.size() * 4, 64);
        l0_.h2d(lm_x3_.w_pack, wp.data(), wp.size() * 4);
        l0_.sync();
        lm_x3_.suh = raw("lm_head.suh");
        lm_x3_.svh = raw("lm_head.svh");
    } else {
        lm_head_ = raw("lm_head.weight");
    }
    layers_.resize((size_t)c.num_layers);
    for (int l = 0; l < c.num_layers; ++l) {
        Layer& L = layers_[(size_t)l];
        const std::string p = "backbone.layers." + std::to_string(l) + ".", m = p + "mixer.";
        L.type = c.layers[(size_t)l];
        L.norm = raw(p + "norm.weight");
        switch (L.type) {
        case NemotronHLayer::Mamba: {
            if (xefitq_v4_ && XeFitqV4Linear::has_layer(st, m + "in_proj")) {
                L.xf_in_proj.load(l0_, st, &stream, m + "in_proj");
                L.xf_out_proj.load(l0_, st, &stream, m + "out_proj");
                if (xefitq_state_) {
                    xefitq_state_->info.total_vram_bytes +=
                        L.xf_in_proj.total_vram_bytes() + L.xf_out_proj.total_vram_bytes();
                }
            } else {
                L.in_proj = lin({m + "in_proj"});
                L.out_proj = lin({m + "out_proj"});
                if (L.in_proj.N != zx_n_) nh_fail("in_proj output width " + std::to_string(L.in_proj.N) + " != " + std::to_string(zx_n_));
            }
            L.conv_w = raw(m + "conv1d.weight");  // [CD, 1, K] == [CD, K]
            L.conv_b = raw(m + "conv1d.bias");
            L.A_log = raw(m + "A_log");
            L.Dskip = raw(m + "D");
            L.dt_bias = raw(m + "dt_bias");
            L.gnorm = raw(m + "norm.weight");
            const size_t cs = (size_t)(c.conv_kernel - 1) * c.mamba_conv_dim() * 2, ss = (size_t)c.mamba_inner() * c.ssm_state_size * 4;
            L.conv_state = l0_.alloc_device(cs * (size_t)num_slots_, 64);
            L.ssm_state = l0_.alloc_device(ss * (size_t)num_slots_, 64);
            break;
        }
        case NemotronHLayer::Attention: {
            if (xefitq_v4_ && XeFitqV4Linear::has_layer(st, m + "q_proj")) {
                L.xf_q.load(l0_, st, &stream, m + "q_proj");
                L.xf_k.load(l0_, st, &stream, m + "k_proj");
                L.xf_v.load(l0_, st, &stream, m + "v_proj");
                L.xf_o.load(l0_, st, &stream, m + "o_proj");
                if (xefitq_state_) {
                    xefitq_state_->info.total_vram_bytes +=
                        L.xf_q.total_vram_bytes() + L.xf_k.total_vram_bytes() +
                        L.xf_v.total_vram_bytes() + L.xf_o.total_vram_bytes();
                }
            } else {
                L.qkv = lin({m + "q_proj", m + "k_proj", m + "v_proj"});
                L.o = lin({m + "o_proj"});
            }
            const size_t kvb = (size_t)max_seq_ * Hkv * D * 2 * (size_t)num_slots_;
            L.k_cache = l0_.alloc_device(kvb, 64);
            L.v_cache = l0_.alloc_device(kvb, 64);
            break;
        }
        case NemotronHLayer::Moe: {
            if (xefitq_v4_ && XeFitqV4Linear::has_layer(st, m + "shared_experts.up_proj")) {
                L.xf_sh_up.load(l0_, st, &stream, m + "shared_experts.up_proj");
                L.xf_sh_down.load(l0_, st, &stream, m + "shared_experts.down_proj");
                if (xefitq_state_) {
                    xefitq_state_->info.total_vram_bytes +=
                        L.xf_sh_up.total_vram_bytes() + L.xf_sh_down.total_vram_bytes();
                }
            } else {
                L.sh_up = lin({m + "shared_experts.up_proj"});
                L.sh_down = lin({m + "shared_experts.down_proj"});
            }
            if (exl3_) {
                // F16 router weight -> BF16 (the router GEMV's input format); bias F16 -> F32 (exact), or F32 as stored.
                const TensorView& gw = st.get(m + "gate.weight");
                const TensorView& gb = st.get(m + "gate.e_score_correction_bias");
                std::vector<uint16_t> wb((size_t)E * H);
                router_changed += nh_exl3_f16_to_bf16(reinterpret_cast<const uint16_t*>(gw.data), wb.size(), wb.data());
                std::vector<float> bf((size_t)E);
                nh_exl3_router_bias(gb.dtype, gb.data, bf.size(), bf.data());
                L.router = l0_.alloc_device(wb.size() * 2, 64);
                L.router_bias = l0_.alloc_device(bf.size() * 4, 64);
                l0_.h2d(L.router, wb.data(), wb.size() * 2);
                l0_.h2d(L.router_bias, bf.data(), bf.size() * 4);
                l0_.sync();
                L.x3_up = x3stack(m, "up_proj", c.moe_intermediate_size);
                L.x3_down = x3stack(m, "down_proj", H);
                if (L.x3_up.K != H || L.x3_up.N != c.routed_down_k_pad || L.x3_down.K != c.routed_down_k_pad || L.x3_down.N != H) {
                    nh_fail("routed expert EXL3 geometry differs from the config at layer " + std::to_string(l));
                }
            } else {
                L.router = raw(m + "gate.weight");
                L.router_bias = raw(m + "gate.e_score_correction_bias");
                L.up = {raw(m + "experts.up_proj.q_pack"), raw(m + "experts.up_proj.u_pack"), raw(m + "experts.up_proj.d_row")};
                L.down = {raw(m + "experts.down_proj.q_pack"), raw(m + "experts.down_proj.u_pack"), raw(m + "experts.down_proj.d_row")};
            }
            break;
        }
        }
    }
    l0_.sync();
    if (exl3_) {
        std::printf("[nemotron_h] exl3 mul1: dense spine unpacked to int8_had128, routed experts b%.1f/b%.1f and lm_head "
                    "b%.1f native; router F16->BF16 changed %zu values\n",
                    layers_[1].x3_up.bits2 / 2.0, layers_[1].x3_down.bits2 / 2.0, lm_x3_.bits2 / 2.0, router_changed);
    }

    // Scratch: kMaxChunk rows of every per-token buffer (a decode step uses row 0).
    const int I = c.mamba_inner(), CD = c.mamba_conv_dim(), V = c.vocab_size;
    const int S = c.shared_intermediate_size, Kp = c.routed_down_k_pad, QKV = c.q_dim() + 2 * c.kv_dim();
    const int TK = c.top_k;
    const int wide = std::max({H, I, c.q_dim(), S, Kp});
    const size_t R = (size_t)kMaxChunk;
    auto dev = [&](size_t bytes) {
        void* p = l0_.alloc_device(std::max<size_t>(bytes, 64), 64);
        l0_.memset_zero(p, std::max<size_t>(bytes, 64));
        return p;
    };
    d_tok_ = dev(R * 4); d_pos_ = dev(R * 4);
    d_hidden_ = dev(R * H * 2); d_norm_ = dev(R * H * 2);
    // Overlay layer-local scratch buffers whose live ranges never overlap (all same command list, in order):
    //   d_gr_ <- d_xr_   : fwht writes the rotated output only after the last read of the previous d_xr_ (Mamba/Attention).
    //   d_g_  <- d_conv_ : the SSM scan consumes d_conv_ before gnorm writes d_g_ (Mamba only).
    //   d_y_  <- d_qkv_  : d_y_ is Mamba-only, d_qkv_ Attention-only; layers are strictly sequential.
    //   shared expert scratch (d_su_/d_sa_/d_sar_) <- routed act arena: shared expert finishes into d_sh_ before
    //   the routed experts run; d_sar_ is also the fwht destination of d_sa_ after d_su_ is dead (ping-pong).
    d_xr_ = dev(R * wide * 2);
    if (prefill_w8a8_) { d_xi8_ = dev(R * wide); d_sx_ = dev(R * (wide / 128) * 4); }
    d_gr_ = d_xr_;
    const size_t conv_ctx_bytes = std::max<size_t>(R * CD * 2, R * wide * 2);
    d_conv_ = dev(conv_ctx_bytes);
    d_g_ = d_conv_;
    const size_t qkv_y_bytes = std::max<size_t>(R * QKV * 2, R * I * 2);
    d_qkv_ = dev(qkv_y_bytes);
    d_y_ = d_qkv_;
    d_zx_ = dev(R * zx_n_ * 2); d_delta_ = dev(R * H * 2);
    d_q_ = dev(R * c.q_dim() * 2); d_attn_ = dev(R * c.q_dim() * 2);
    d_mid_o_ = dev((size_t)Hq * 128 * D * 4); d_mid_ml_ = dev((size_t)Hq * 128 * 2 * 4);
    d_rlogits_ = dev(R * E * 4); d_ids_ = dev(R * TK * 4); d_wts_ = dev(R * TK * 4);
    d_sh_ = dev(R * H * 2);
    const size_t shared_tile_bytes = R * (size_t)S * 2;
    const size_t routed_tile_bytes = R * (size_t)TK * (size_t)Kp * 2;
    void* d_moe_arena = dev(std::max<size_t>(2 * routed_tile_bytes, 2 * shared_tile_bytes));
    d_act_ = d_moe_arena;
    d_actr_ = static_cast<uint8_t*>(d_moe_arena) + routed_tile_bytes;
    d_su_ = d_moe_arena;
    d_sa_ = static_cast<uint8_t*>(d_moe_arena) + shared_tile_bytes;
    d_sar_ = d_su_;
    {
        const size_t P = R * TK, nb = (P + kBucketChunk - 1) / kBucketChunk, max_tiles = P / kMoeTile + E + 1;
        d_bk_counts_ = dev(nb * (E + 1) * 4); d_bk_tiles_ = dev(max_tiles * 3 * 4); d_bk_ntiles_ = dev(4);
        d_bk_perm_ = dev(P * 4); d_bk_inv_ = dev(P * 4); d_moe_y_ = dev(P * H * 2);
        if (prefill_moe_w4a8_) d_moe_sx_ = dev(P * 4);
    }
    if (exl3_) {
        d_x3_a_ = dev(R * TK * (size_t)std::max(H, Kp) * 2);
        x3_grp_stride_ = kMaxSlots * TK <= 64 ? 64 : 128;  // qwen4_moe_group_m8: P <= gs <= 128, 4-bit slots
        if (kMaxSlots * TK > 128 || TK > 16) nh_fail("the grouped EXL3 decode/verify MoE needs kMaxSlots * top_k <= 128");
        d_x3_grp_ = dev((size_t)3 * x3_grp_stride_ * 4);
    }
    if (xefitq_v4_) {
        const size_t max_k = (size_t)std::max({wide, QKV, zx_n_});
        const int vram_row_cap = (l0_.total_vram_bytes_ > 0 && l0_.total_vram_bytes_ <= (16ULL << 30)) ? 1024
                               : (l0_.total_vram_bytes_ > 0 && l0_.total_vram_bytes_ < (24ULL << 30))  ? 2048
                               : kMaxChunk;
        xf_max_rows_ = std::max(1, std::min(static_cast<int>(R), vram_row_cap));
        const size_t xf_r = static_cast<size_t>(xf_max_rows_);
        d_xf_h16_ = dev(xf_r * max_k * sizeof(uint16_t));
        d_xf_a8_ = dev(xf_r * max_k);
        xf_sx_bytes_ = xf_r * std::max<size_t>(1u, (max_k + 127u) / 128u) * sizeof(float);
        d_xf_sx_ = dev(xf_sx_bytes_);
        xf_strip_bytes_ = 1024ULL * max_k * sizeof(uint16_t);
        d_xf_strip_ = dev(xf_strip_bytes_);
        d_xf_part_ = dev(std::min<size_t>(xf_r, 32u) * max_k * sizeof(uint16_t));
    }
    d_logits_ = dev((size_t)V * 4);
    num_lm_wg_ = (V + 1023) / 1024;
    d_wg_val_ = dev((size_t)num_lm_wg_ * 4); d_wg_idx_ = dev((size_t)num_lm_wg_ * 4); d_out_tok_ = dev(4);
    d_topk_part_val_ = dev((size_t)128 * 64 * 4); d_topk_part_idx_ = dev((size_t)128 * 64 * 4);
    d_topk_val_ = dev((size_t)kMaxSlots * 64 * 4); d_topk_idx_ = dev((size_t)kMaxSlots * 64 * 4);
    d_mass_part_ = dev(2 * GpuTop64Mass::kMassWorkGroups * 4); d_mass_ = dev(2 * 4);
    zero_inv_freq_ = dev((size_t)D / 2 * 4);
    dummy_ = dev(256);
    ones_ = dev(R * 4);
    const std::vector<float> ones(R, 1.0f);
    l0_.h2d(ones_, ones.data(), R * 4);
    l0_.sync();
    if (!env_flag_on("XE_NO_NH_XMX_ATTN")) load_xmx_attn(kernel_dir);
    h_tok_ = static_cast<int*>(l0_.alloc_host(256 * sizeof(int), 64));
    h_pos_ = static_cast<int*>(l0_.alloc_host(256 * sizeof(int), 64));
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_out_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_chunk_tok_ = static_cast<int*>(l0_.alloc_host((size_t)kChunkStaging * R * sizeof(int), 64));
    h_chunk_pos_ = static_cast<int*>(l0_.alloc_host((size_t)kChunkStaging * R * sizeof(int), 64));
    if (num_slots_ > 1) {  // multi-slot decode staging; its row buffers are the verify buffers (alloc_verify)
        d_slot_ = dev((size_t)kMaxSlots * 4);
        h_slot_tok_ = static_cast<int*>(l0_.alloc_host((size_t)kMaxSlots * sizeof(int), 64));
        h_slot_pos_ = static_cast<int*>(l0_.alloc_host((size_t)kMaxSlots * sizeof(int), 64));
        h_slot_ids_ = static_cast<int*>(l0_.alloc_host((size_t)kMaxSlots * sizeof(int), 64));
        h_slot_out_ = static_cast<int*>(l0_.alloc_host((size_t)kMaxSlots * sizeof(int), 64));
        h_slot_tkv_ = static_cast<float*>(l0_.alloc_host((size_t)kMaxSlots * 64 * sizeof(float), 64));
        h_slot_tki_ = static_cast<int*>(l0_.alloc_host((size_t)kMaxSlots * 64 * sizeof(int), 64));
        row_rank_.assign((size_t)kMaxSlots, 0);
        alloc_verify();
    }
    reset_state();
}

void NemotronHEngine::reset_state() {
    for (int slot = 0; slot < num_slots_; ++slot) reset_slot(slot);
}

void NemotronHEngine::reset_slot(int slot) {
    for (Layer& L : layers_) {
        if (L.type != NemotronHLayer::Mamba) continue;
        l0_.memset_zero(conv_state_at(L, slot), (size_t)(cfg_.conv_kernel - 1) * cfg_.mamba_conv_dim() * 2);
        l0_.memset_zero(ssm_state_at(L, slot), (size_t)cfg_.mamba_inner() * cfg_.ssm_state_size * 4);
    }
    l0_.sync();
    imm_dirty_ = false;
    set_pos(slot, 0);
}

void* NemotronHEngine::conv_state_at(const Layer& L, int slot) const {
    return static_cast<uint8_t*>(L.conv_state) + (size_t)slot * ((size_t)(cfg_.conv_kernel - 1) * cfg_.mamba_conv_dim() * 2);
}

void* NemotronHEngine::ssm_state_at(const Layer& L, int slot) const {
    return static_cast<uint8_t*>(L.ssm_state) + (size_t)slot * ((size_t)cfg_.mamba_inner() * cfg_.ssm_state_size * 4);
}

void* NemotronHEngine::k_cache_at(const Layer& L, int slot) const {
    return static_cast<uint8_t*>(L.k_cache) + (size_t)slot * ((size_t)max_seq_ * cfg_.num_kv_heads * cfg_.head_dim * 2);
}

void* NemotronHEngine::v_cache_at(const Layer& L, int slot) const {
    return static_cast<uint8_t*>(L.v_cache) + (size_t)slot * ((size_t)max_seq_ * cfg_.num_kv_heads * cfg_.head_dim * 2);
}

void NemotronHEngine::i8(const I8Linear& lin, void* x, void* y) {
    const uint32_t gx = (uint32_t)((lin.N + 16 * (8 / lin.ks) - 1) / (16 * (8 / lin.ks)));
    l0_.launch(k_i8_, gx, 1u, 1u, 128u, 1u, 1u, x, lin.w, lin.sc, y, 1, lin.N, lin.K, lin.ks, 4);
}

bool NemotronHEngine::use_w8a8_pre(const I8Linear& lin, int M) const {
    return prefill_w8a8_ && M > 16 && (lin.K & 127) == 0 && (lin.N & 15) == 0;
}

// M-row W8A16 XMX GEMM (64 x 128 output tile per work-group) on FWHT128-rotated BF16 rows, same VNNI weights as i8().
void NemotronHEngine::i8_rows(const I8Linear& lin, void* x, void* y, int M) {
    l0_.launch(k_i8_pre_, (uint32_t)((lin.N + 127) / 128), (uint32_t)((M + 63) / 64), 1u, 128u, 1u, 1u, x, lin.w, lin.sc, y,
               M, lin.N, lin.K);
}

// M-row native W8A8 INT8 DPAS GEMM on the quantized rows d_xi8_ / d_sx_ (one scale per rotated 128-block).
void NemotronHEngine::w8a8_rows(const I8Linear& lin, void* y, int M) {
    const int m_tile = M > 64 ? 128 : 64;
    l0_.launch(k_i8_w8a8_pre_, (uint32_t)((lin.N + 255) / 256), (uint32_t)((M + m_tile - 1) / m_tile), 1u,
               (uint32_t)(4 * m_tile), 1u, 1u, d_xi8_, d_sx_, lin.w, lin.sc, y, M, lin.N, lin.K);
}

// M-row dense projection from unrotated BF16 rows. Prompt tiles use fused FWHT128 activation quantization plus native
// W8A8 INT8 DPAS; XE_NO_NH_W8A8_PREFILL=1 keeps the exact W8A16 BF16-DPAS prefill path.
void NemotronHEngine::i8_rows_unrotated(const I8Linear& lin, void* x, void* signs, void* rot, void* y, int M) {
    if (use_w8a8_pre(lin, M)) {
        l0_.launch(k_actq_g128_, (uint32_t)M, 1u, 1u, 256u, 1u, 1u, x, signs, d_xi8_, d_sx_, lin.K, M);
        w8a8_rows(lin, y, M);
        return;
    }
    fwht(x, signs, rot, lin.K, M);
    i8_rows(lin, rot, y, M);
}

void NemotronHEngine::fwht(void* x, void* signs, void* y, int K, int rows) {
    l0_.launch(k_fwht_, (uint32_t)(K / 128), (uint32_t)rows, 1u, 16u, 1u, 1u, x, signs, y, K);
}

void NemotronHEngine::xefitq_linear_rows(const XeFitqV4Linear& lin, const void* x_bf16, void* y_bf16, int M,
                                         int out_stride, int col_off) {
    if (M <= 0 || !lin.valid()) return;
    const XeFitqV4EnvFlags env = xefitq_state_ ? xefitq_state_->env : XeFitqV4EnvFlags{};
    const int n_pad = static_cast<int>(lin.hdr.n_pad);
    const int k_pad = static_cast<int>(lin.hdr.k_pad);
    const int stride = (out_stride > 0) ? out_stride : n_pad;
    int use_suh = 0;
    const void* d_suh = xefitq_v4_suh_ptr(lin, use_suh);
    const XeFitqV4Route route = select_xefitq_v4_route(M, lin.hdr, xefitq_prefill_policy_,
                                                       /*is_gemma4_12b=*/false, env);
    if (route == XeFitqV4Route::DecodeM1) {
        void* dst = (col_off > 0) ? static_cast<void*>(static_cast<uint16_t*>(y_bf16) + col_off) : y_bf16;
        xefitq_v4_launch_decode_m1_fused(l0_, xefitq_kernels_, lin, x_bf16, d_suh, use_suh,
                                         dst, d_xf_strip_, xf_strip_bytes_);
        return;
    }
    if (route == XeFitqV4Route::VerifyXmxM2_16 && ((stride != n_pad) || (col_off != 0))) {
        const bool use_h128 = (lin.h_in == XeFitqV4HMode::H128);
        xefitq_v4_launch_prefill_actq(l0_, xefitq_kernels_, x_bf16, d_suh, d_xf_a8_, d_xf_sx_,
                                      M, k_pad, use_h128, use_suh);
        xefitq_v4_launch_verify_m2_16(l0_, xefitq_kernels_, lin, d_xf_a8_, d_xf_sx_, d_xf_part_, M);
        l0_.d2d_2d(y_bf16, (size_t)stride * 2, (size_t)col_off * 2,
                   d_xf_part_, (size_t)n_pad * 2, (size_t)n_pad * 2, (size_t)M);
        return;
    }
    const XeFitqV4RowScratch row_sc{d_xf_h16_, d_xf_a8_, d_xf_sx_, d_xf_strip_, xf_strip_bytes_, xf_max_rows_, 0, xf_sx_bytes_};
    xefitq_v4_launch_linear_rows_ext(l0_, xefitq_kernels_, lin, x_bf16, d_suh, use_suh,
                                     y_bf16, M, stride, col_off, row_sc, xefitq_prefill_policy_,
                                     /*is_gemma4_12b=*/false, env);
}

void NemotronHEngine::load_xmx_attn(const std::string& kernel_dir) {
    const NemotronHConfig& c = cfg_;
    if (c.head_dim != 128 || c.num_heads / c.num_kv_heads > 16) return;  // other shapes keep attn_gqa_bf16_d128
    auto mod = l0_.load_module(kernel_dir, "qwen4_dflash2",
                               "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    // The optimized path requires a matching kernel pack; XE_NO_NH_XMX_ATTN=1 selects the legacy path.
    k_attn_x_ = l0_.get_kernel(mod, "q4df_cache_attn_xmx_rows_bf16");
    k_attn_xm_ = l0_.get_kernel(mod, "q4df_attn_merge_bf16");
    d_slot0_ = l0_.alloc_device(64, 64);
    l0_.memset_zero(d_slot0_, 64);
    l0_.sync();
    std::printf("[nemotron_h] XMX attention: one K/V pass for up to 8 rows of a sequence (XE_NO_NH_XMX_ATTN=1 turns it off)\n");
}

// d_attn_ rows [r0, r0 + n * B) <- attention over the K/V cache, which already holds the rows' own K/V: n groups of B
// consecutive rows of one sequence, all in one split bucket. slots: the device slot ids of the groups, or null for
// slot 0. A row gives the same bits for every n and B (the kernel's split of the keys depends on their positions and
// the split count only), which keeps serial, speculative and multi-slot decode token-identical.
void NemotronHEngine::attn_xmx_rows(const Layer& L, int splits, int r0, int n, int B, void* slots, void* part_o, void* part_ml) {
    const int Hq = cfg_.num_heads, Hkv = cfg_.num_kv_heads, D = cfg_.head_dim, S = kNhXmxSplits[nh_split_index(splits)];
    void* q = static_cast<uint16_t*>(d_q_) + (size_t)r0 * Hq * D;
    void* pos = static_cast<int*>(d_pos_) + r0;
    void* out = static_cast<uint16_t*>(d_attn_) + (size_t)r0 * Hq * D;
    l0_.launch(k_attn_x_, (uint32_t)(Hkv * ((Hq / Hkv + 7) / 8)), (uint32_t)S, (uint32_t)n, 256u, 1u, 1u, q, L.k_cache, L.v_cache,
               part_o, part_ml, pos, slots ? slots : d_slot0_, B, Hq, Hkv, (long)max_seq_ * Hkv * D, 1.0f / std::sqrt((float)D));
    l0_.launch(k_attn_xm_, (uint32_t)Hq, (uint32_t)(n * B), 1u, 16u, 1u, 1u, part_o, part_ml, out, Hq, S);
}

// One token through every layer. Hidden stream BF16; each mixer writes d_delta_, which the next norm adds.
void NemotronHEngine::step_body(int num_splits, bool head) {
    const NemotronHConfig& c = cfg_;
    const int H = c.hidden_size, I = c.mamba_inner(), NP = zx_n_, CD = c.mamba_conv_dim();
    const int Hq = c.num_heads, Hkv = c.num_kv_heads, D = c.head_dim, E = c.n_routed_experts, TK = c.top_k;
    const int Ie = c.moe_intermediate_size, Kp = c.routed_down_k_pad, S = c.shared_intermediate_size;
    const float eps = c.norm_eps;
    void* sH = signs_.at(H);

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), 1u, 1u, 256u, 1u, 1u, embed_, d_tok_, d_hidden_, H, 1.0f);
    for (int l = 0; l < c.num_layers; ++l) {
        const Layer& L = layers_[(size_t)l];
        auto project = [&](const char* name, const auto& weight, auto launch) {
            l0_.ts_project(1, l, name, [&] { return size_t(weight.N) * (weight.K + 4); }, launch);
        };
        if (l == 0) {
            l0_.launch(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, d_hidden_, L.norm, d_norm_, H, eps);
        } else {
            l0_.launch(k_add_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, d_hidden_, d_delta_, L.norm, d_norm_, H, eps);
        }
        switch (L.type) {
        case NemotronHLayer::Mamba: {
            if (L.xf_in_proj.valid()) {
                xefitq_linear_rows(L.xf_in_proj, d_norm_, d_zx_, 1);
            } else {
                fwht(d_norm_, sH, d_xr_, H, 1);
                project("in_proj", L.in_proj, [&] { i8(L.in_proj, d_xr_, d_zx_); });  // [z | xBC | dt]
            }
            void* xbc = static_cast<uint16_t*>(d_zx_) + I;
            void* dt = static_cast<uint16_t*>(d_zx_) + I + CD;
            l0_.launch(k_conv_, (uint32_t)((CD + 255) / 256), 1u, 1u, 256u, 1u, 1u, xbc, L.conv_state, L.conv_w, L.conv_b,
                       d_conv_, CD, c.conv_kernel);
            l0_.launch(k_ssm_, (uint32_t)c.mamba_num_heads, (uint32_t)(c.mamba_head_dim / 8), 1u, 128u, 1u, 1u, d_conv_, dt,
                       L.dt_bias, L.A_log, L.Dskip, L.ssm_state, d_y_, c.mamba_num_heads, c.mamba_head_dim, c.mamba_n_groups,
                       c.ssm_state_size, c.time_step_limit_min, c.time_step_limit_max);
            l0_.launch(k_gnorm_, (uint32_t)c.mamba_n_groups, 1u, 1u, 256u, 1u, 1u, d_y_, d_zx_, L.gnorm, d_g_, I, NP,
                       I / c.mamba_n_groups, eps);
            if (L.xf_out_proj.valid()) {
                xefitq_linear_rows(L.xf_out_proj, d_g_, d_delta_, 1);
            } else {
                fwht(d_g_, signs_.at(I), d_gr_, I, 1);
                project("out_proj", L.out_proj, [&] { i8(L.out_proj, d_gr_, d_delta_); });
            }
            break;
        }
        case NemotronHLayer::Attention: {
            if (L.xf_q.valid()) {
                const int qkv_stride = c.q_dim() + 2 * c.kv_dim();
                xefitq_linear_rows(L.xf_q, d_norm_, d_qkv_, 1, qkv_stride, 0);
                xefitq_linear_rows(L.xf_k, d_norm_, d_qkv_, 1, qkv_stride, c.q_dim());
                xefitq_linear_rows(L.xf_v, d_norm_, d_qkv_, 1, qkv_stride, c.q_dim() + c.kv_dim());
            } else {
                fwht(d_norm_, sH, d_xr_, H, 1);
                project("qkv", L.qkv, [&] { i8(L.qkv, d_xr_, d_qkv_); });
            }
            l0_.launch(k_qkv_store_, (uint32_t)(Hq + Hkv), 1u, 1u, (uint32_t)(D / 2), 1u, 1u, d_qkv_, d_pos_, zero_inv_freq_,
                       dummy_, dummy_, d_q_, L.k_cache, L.v_cache, Hq, Hkv, D, 0, eps);
            if (k_attn_x_ != nullptr) {
                attn_xmx_rows(L, num_splits, 0, 1, 1, nullptr, d_mid_o_, d_mid_ml_);
            } else {
                l0_.launch(k_attn_, (uint32_t)num_splits, (uint32_t)Hkv, 1u, (uint32_t)(Hq / Hkv * 16), 1u, 1u, d_q_, L.k_cache,
                           L.v_cache, d_pos_, d_mid_o_, d_mid_ml_, d_attn_, Hq, Hkv, D, num_splits, 0, 0,
                           1.0f / std::sqrt((float)D));
            }
            if (k_attn_x_ == nullptr && num_splits > 1) {
                l0_.launch(k_attn_s2_, (uint32_t)Hq, 1u, 1u, (uint32_t)D, 1u, 1u, d_mid_o_, d_mid_ml_, d_attn_, Hq, D, num_splits);
            }
            if (L.xf_o.valid()) {
                xefitq_linear_rows(L.xf_o, d_attn_, d_delta_, 1);
            } else {
                fwht(d_attn_, signs_.at(c.q_dim()), d_gr_, c.q_dim(), 1);
                project("o", L.o, [&] { i8(L.o, d_gr_, d_delta_); });
            }
            break;
        }
        case NemotronHLayer::Moe: {
            l0_.launch(k_gemv_f32_, (uint32_t)((E + 127) / 128), 1u, 1u, 64u, 1u, 1u, d_norm_, L.router, d_rlogits_, 1, E, H, 0.0f);
            l0_.ts_last_bf16(1, l, "router.bf16", E, H);
            l0_.launch(k_router_, 1u, 1u, 1u, 256u, 1u, 1u, d_rlogits_, L.router_bias, d_ids_, d_wts_, E, TK,
                       c.norm_topk_prob ? 1 : 0, c.routed_scaling_factor);
            if (L.xf_sh_up.valid()) {
                xefitq_linear_rows(L.xf_sh_up, d_norm_, d_su_, 1);
                l0_.launch(k_relu2_, (uint32_t)((S + 255) / 256), 1u, 1u, 256u, 1u, 1u, d_su_, d_sa_, S);
                xefitq_linear_rows(L.xf_sh_down, d_sa_, d_sh_, 1);
                if (!exl3_) fwht(d_norm_, sH, d_xr_, H, 1);
            } else {
                fwht(d_norm_, sH, d_xr_, H, 1);
                project("sh_up", L.sh_up, [&] { i8(L.sh_up, d_xr_, d_su_); });
                l0_.launch(k_relu2_, (uint32_t)((S + 255) / 256), 1u, 1u, 256u, 1u, 1u, d_su_, d_sa_, S);
                fwht(d_sa_, signs_.at(S), d_sar_, S, 1);
                project("sh_down", L.sh_down, [&] { i8(L.sh_down, d_sar_, d_sh_); });
            }
            if (exl3_) {
                l0_.ts_project(1, l, "routed.exl3", [&] {
                    auto bytes = [](const X3Stack& e) { return exl3_weight_bytes(e.K, e.N, e.bits2); };
                    return TK * (bytes(L.x3_up) + bytes(L.x3_down));
                }, [&] { moe_x3_rows(L, 1); });
                break;
            }
            l0_.launch(k_up_, (uint32_t)(Kp / 16), (uint32_t)TK, 1u, 64u, 1u, 1u, d_xr_, L.up.q, L.up.u, L.up.d, d_ids_, d_act_,
                       Ie, Kp, H, E, TK);
            fwht(d_act_, signs_.at(Kp), d_actr_, Kp, TK);
            l0_.launch(k_down_, (uint32_t)(H / 16), 1u, 1u, (uint32_t)(16 * TK), 1u, 1u, d_actr_, L.down.q, L.down.u, L.down.d,
                       (void*)nullptr, d_ids_, d_wts_, d_sh_, ones_, d_delta_, H, Kp, E, TK);
            break;
        }
        }
        if (!tap_slot_.empty() && tap_slot_[(size_t)l] >= 0) capture_tap(l, 1);
    }
    if (!head) return;  // the residual stream is per token; only the Mamba state and the KV cache persist
    const int V = c.vocab_size;
    l0_.launch(k_add_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, d_hidden_, d_delta_, norm_f_, d_norm_, H, eps);
    l0_.ts_project(1, -1, "lm_head", [&] {
        return exl3_ ? exl3_weight_bytes(lm_x3_.K, lm_x3_.N, lm_x3_.bits2) : size_t(V) * H * 2;
    }, [&] { lm_head_rows(d_norm_, d_logits_, 1); });
    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, 1u, 1u, 256u, 1u, 1u, d_logits_, d_wg_val_, d_wg_idx_, V, num_lm_wg_);
    l0_.launch(k_argmax_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_wg_val_, d_wg_idx_, d_out_tok_, num_lm_wg_);
}

// Mamba-2 chunk kernels: rows are [M, zx_n_] in_proj outputs (xbc and dt point into them), conv rows [M, CD].
// conv_state / ssm_state name the state the rows continue (one slot's slice of the [num_slots, ...] arrays, or a copy).
void NemotronHEngine::mamba_conv_rows(const Layer& L, void* conv_state, void* xbc, void* conv_out, int M) {
    const NemotronHConfig& c = cfg_;
    const int CD = c.mamba_conv_dim();
    l0_.launch(k_conv_chunk_, (uint32_t)((CD + 255) / 256), (uint32_t)((M + 31) / 32), 1u, 256u, 1u, 1u, xbc,
               conv_state, L.conv_w, L.conv_b, conv_out, CD, c.conv_kernel, zx_n_, M);
}

void NemotronHEngine::mamba_conv_state_rows(void* conv_state, void* xbc, int M) {
    const NemotronHConfig& c = cfg_;
    const int CD = c.mamba_conv_dim();
    l0_.launch(k_conv_state_, (uint32_t)((CD + 255) / 256), 1u, 1u, 256u, 1u, 1u, xbc, conv_state, CD, c.conv_kernel,
               zx_n_, M);
}

void NemotronHEngine::mamba_ssm_rows(const Layer& L, void* conv, void* dt, void* ssm_state, int M) {
    const NemotronHConfig& c = cfg_;
    l0_.launch(k_ssm_chunk_, (uint32_t)c.mamba_num_heads, (uint32_t)((c.mamba_head_dim + 63) / 64), 1u, 256u, 1u, 1u,
               conv, dt, L.dt_bias, L.A_log, L.Dskip, ssm_state, d_y_, c.mamba_num_heads, c.mamba_head_dim, c.mamba_n_groups,
               c.ssm_state_size, c.time_step_limit_min, c.time_step_limit_max, c.mamba_conv_dim(), zx_n_, M);
}

void NemotronHEngine::ssm_rows128(const Layer& L, void* conv, void* dt, void* src, void* dst, void* y, int M, int stride) {
    const NemotronHConfig& c = cfg_;
    l0_.launch(k_ssm_rows128_, (uint32_t)c.mamba_num_heads, (uint32_t)(c.mamba_head_dim / 16), 1u, 128u, 1u, 1u,
               conv, dt, L.dt_bias, L.A_log, L.Dskip, src, dst, y, c.mamba_num_heads, c.mamba_head_dim, c.mamba_n_groups,
               c.time_step_limit_min, c.time_step_limit_max, c.mamba_conv_dim(), zx_n_, M, stride);
}

// M prompt tokens (2 <= M <= kMaxChunk, positions in d_pos_) of one slot's sequence through every layer in one pass,
// continuing that slot's Mamba state and K/V cache. Mixer outputs go to d_delta_ [M, H]; with head, the last row
// continues to the lm_head and argmax.
void NemotronHEngine::chunk_body(int M, bool head, int slot) {
    const NemotronHConfig& c = cfg_;
    const int H = c.hidden_size, I = c.mamba_inner(), NP = zx_n_, CD = c.mamba_conv_dim();
    const int Hq = c.num_heads, Hkv = c.num_kv_heads, D = c.head_dim, E = c.n_routed_experts, TK = c.top_k;
    const int Ie = c.moe_intermediate_size, Kp = c.routed_down_k_pad, S = c.shared_intermediate_size;
    const float eps = c.norm_eps;
    const uint32_t m = (uint32_t)M;
    void* sH = signs_.at(H);

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), m, 1u, 256u, 1u, 1u, embed_, d_tok_, d_hidden_, H, 1.0f);
    for (int l = 0; l < c.num_layers; ++l) {
        const Layer& L = layers_[(size_t)l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_, m, 1u, 1u, 256u, 1u, 1u, d_hidden_, L.norm, d_norm_, H, eps);
        } else {
            l0_.launch(k_add_rmsnorm_, m, 1u, 1u, 256u, 1u, 1u, d_hidden_, d_delta_, L.norm, d_norm_, H, eps);
        }
        switch (L.type) {
        case NemotronHLayer::Mamba: {
            if (L.xf_in_proj.valid()) {
                xefitq_linear_rows(L.xf_in_proj, d_norm_, d_zx_, M);
            } else {
                i8_rows_unrotated(L.in_proj, d_norm_, sH, d_xr_, d_zx_, M);  // [M, z | xBC | dt]
            }
            void* xbc = static_cast<uint16_t*>(d_zx_) + I;
            void* dt = static_cast<uint16_t*>(d_zx_) + I + CD;
            void* conv_state = conv_state_at(L, slot);
            mamba_conv_rows(L, conv_state, xbc, d_conv_, M);
            mamba_conv_state_rows(conv_state, xbc, M);
            mamba_ssm_rows(L, d_conv_, dt, ssm_state_at(L, slot), M);
            const int GS = I / c.mamba_n_groups;
            if (L.xf_out_proj.valid()) {
                l0_.launch(k_gnorm_, (uint32_t)c.mamba_n_groups, m, 1u, 256u, 1u, 1u, d_y_, d_zx_, L.gnorm, d_g_, I, NP, GS, eps);
                xefitq_linear_rows(L.xf_out_proj, d_g_, d_delta_, M);
                break;
            }
            if (k_gnorm_actq_g128_ && use_w8a8_pre(L.out_proj, M)) {
                l0_.launch(k_gnorm_actq_g128_, m, 1u, 1u, (uint32_t)(32 * c.mamba_n_groups), 1u, 1u, d_y_, d_zx_, L.gnorm,
                           signs_.at(I), d_xi8_, d_sx_, I, NP, GS, M, eps);
                w8a8_rows(L.out_proj, d_delta_, M);
                break;
            }
            l0_.launch(k_gnorm_, (uint32_t)c.mamba_n_groups, m, 1u, 256u, 1u, 1u, d_y_, d_zx_, L.gnorm, d_g_, I, NP, GS, eps);
            i8_rows_unrotated(L.out_proj, d_g_, signs_.at(I), d_gr_, d_delta_, M);
            break;
        }
        case NemotronHLayer::Attention: {
            if (L.xf_q.valid()) {
                const int qkv_stride = c.q_dim() + 2 * c.kv_dim();
                xefitq_linear_rows(L.xf_q, d_norm_, d_qkv_, M, qkv_stride, 0);
                xefitq_linear_rows(L.xf_k, d_norm_, d_qkv_, M, qkv_stride, c.q_dim());
                xefitq_linear_rows(L.xf_v, d_norm_, d_qkv_, M, qkv_stride, c.q_dim() + c.kv_dim());
            } else {
                i8_rows_unrotated(L.qkv, d_norm_, sH, d_xr_, d_qkv_, M);
            }
            void* k_cache = k_cache_at(L, slot);
            void* v_cache = v_cache_at(L, slot);
            l0_.launch(k_qkv_store_, (uint32_t)(Hq + Hkv), m, 1u, (uint32_t)(D / 2), 1u, 1u, d_qkv_, d_pos_, zero_inv_freq_,
                       dummy_, dummy_, d_q_, k_cache, v_cache, Hq, Hkv, D, 0, eps);
            l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1u, 256u, 1u, 1u, d_q_, k_cache, v_cache,
                       d_pos_, d_attn_, M, Hq, Hkv, 1.0f / std::sqrt((float)D));
            if (L.xf_o.valid()) {
                xefitq_linear_rows(L.xf_o, d_attn_, d_delta_, M);
            } else {
                i8_rows_unrotated(L.o, d_attn_, signs_.at(c.q_dim()), d_gr_, d_delta_, M);
            }
            break;
        }
        case NemotronHLayer::Moe: {
            l0_.launch(k_gemv_f32_, (uint32_t)((E + 127) / 128), (uint32_t)((M + 15) / 16), 1u, 64u, 1u, 1u, d_norm_,
                       L.router, d_rlogits_, M, E, H, 0.0f);
            l0_.launch(k_router_, m, 1u, 1u, 256u, 1u, 1u, d_rlogits_, L.router_bias, d_ids_, d_wts_, E, TK,
                       c.norm_topk_prob ? 1 : 0, c.routed_scaling_factor);
            const int P = M * TK;
            const bool moe_i8 = prefill_moe_w4a8_ && use_w8a8_pre(L.sh_up, M);
            const int tile = moe_i8 ? kMoeTileI8 : kMoeTile;
            // Pairs sorted by expert into tiles of <= `tile`; each tile reads its expert's weights once.
            const uint32_t nb = (uint32_t)((P + kBucketChunk - 1) / kBucketChunk);
            const uint32_t max_tiles = (uint32_t)(P / tile + E + 1);
            auto bucket = [&] {
                l0_.launch(k_bucket_hist_, nb, 1u, 1u, 256u, 1u, 1u, d_ids_, d_bk_counts_, E, P);
                l0_.launch(k_bucket_scatter_, nb, 1u, 1u, 256u, 1u, 1u, d_ids_, d_bk_counts_, d_bk_tiles_, d_bk_ntiles_,
                           d_bk_perm_, d_bk_inv_, E, P, tile);
            };
            if (moe_i8) {  // one quantized row per token, copied to its top_k sorted slots
                bucket();
                l0_.launch(k_fwht128_actq_, m, 1u, 1u, 256u, 1u, 1u, d_norm_, sH, d_xi8_, d_sx_, H);
                l0_.launch(k_gather_i8_, (uint32_t)P, 1u, 1u, 16u, 1u, 1u, d_xi8_, d_sx_, d_bk_perm_, d_moe_y_, d_moe_sx_, H, TK);
            }
            if (L.xf_sh_up.valid()) {
                xefitq_linear_rows(L.xf_sh_up, d_norm_, d_su_, M);
                if (!exl3_ && !moe_i8) fwht(d_norm_, sH, d_xr_, H, M);
                l0_.launch(k_relu2_, (uint32_t)((S + 255) / 256), m, 1u, 256u, 1u, 1u, d_su_, d_sa_, S);
                xefitq_linear_rows(L.xf_sh_down, d_sa_, d_sh_, M);
            } else {
                i8_rows_unrotated(L.sh_up, d_norm_, sH, d_xr_, d_su_, M);
                if (!exl3_ && !moe_i8 && use_w8a8_pre(L.sh_up, M)) fwht(d_norm_, sH, d_xr_, H, M);  // BF16 tiles read BF16 rows
                if (use_w8a8_pre(L.sh_down, M)) {
                    l0_.launch(k_relu2_actq_g128_, m, 1u, 1u, 256u, 1u, 1u, d_su_, signs_.at(S), d_xi8_, d_sx_, S, M);
                    w8a8_rows(L.sh_down, d_sh_, M);
                } else {
                    l0_.launch(k_relu2_, (uint32_t)((S + 255) / 256), m, 1u, 256u, 1u, 1u, d_su_, d_sa_, S);
                    i8_rows_unrotated(L.sh_down, d_sa_, signs_.at(S), d_sar_, d_sh_, M);
                }
            }
            if (exl3_) {
                moe_x3_chunk(L, M);
                break;
            }
            if (moe_i8) {
                void* none = nullptr;
                l0_.launch(k_x4_tile_i8_, max_tiles * (uint32_t)((Ie + 255) / 256), 1u, 1u, 256u, 1u, 1u, d_moe_y_, d_moe_sx_,
                           L.up.q, L.up.u, L.up.d, none, none, d_bk_tiles_, d_bk_ntiles_, d_act_, P, Ie, H, E);
                l0_.launch(k_relu2_actq_, (uint32_t)P, 1u, 1u, 256u, 1u, 1u, d_act_, signs_.at(Kp), d_actr_, d_moe_sx_, Ie, Kp);
                l0_.launch(k_x4_tile_i8_, max_tiles * (uint32_t)((H + 255) / 256), 1u, 1u, 256u, 1u, 1u, d_actr_, d_moe_sx_,
                           L.down.q, L.down.u, L.down.d, none, none, d_bk_tiles_, d_bk_ntiles_, d_moe_y_, P, H, Kp, E);
            } else {
                bucket();
                l0_.launch(k_up_tile_, (uint32_t)((Kp + 255) / 256), max_tiles, 1u, 64u, 1u, 1u, d_xr_, L.up.q, L.up.u,
                           L.up.d, d_bk_tiles_, d_bk_ntiles_, d_bk_perm_, d_act_, Ie, Kp, H, TK, E);
                fwht(d_act_, signs_.at(Kp), d_actr_, Kp, P);
                l0_.launch(k_down_tile_, (uint32_t)((H + 255) / 256), max_tiles, 1u, 64u, 1u, 1u, d_actr_, L.down.q,
                           L.down.u, L.down.d, d_bk_tiles_, d_bk_ntiles_, d_moe_y_, H, Kp, E);
            }
            l0_.launch(k_moe_reduce_, (uint32_t)((H + 1023) / 1024), m, 1u, 128u, 1u, 1u, d_moe_y_, d_bk_inv_, d_ids_,
                       d_wts_, d_sh_, ones_, d_delta_, H, TK, E);
            break;
        }
        }
        if (!tap_slot_.empty() && tap_slot_[(size_t)l] >= 0) capture_tap(l, M);
    }
    if (!head) return;
    const int V = c.vocab_size;
    void* hid = static_cast<uint16_t*>(d_hidden_) + (size_t)(M - 1) * H;
    void* dlt = static_cast<uint16_t*>(d_delta_) + (size_t)(M - 1) * H;
    l0_.launch(k_add_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, hid, dlt, norm_f_, d_norm_, H, eps);
    lm_head_rows(d_norm_, d_logits_, 1);
    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, 1u, 1u, 256u, 1u, 1u, d_logits_, d_wg_val_, d_wg_idx_, V, num_lm_wg_);
    l0_.launch(k_argmax_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_wg_val_, d_wg_idx_, d_out_tok_, num_lm_wg_);
}

// Exl3Mul1 kernels: 128-GRF prep / decode (qwen4_exl3_decode128) and 256-GRF prefill (qwen4_exl3) modules, as
// Qwen4 loads them. L0Runtime fails closed at creation when a required kernel reports spillMemSize != 0.
void NemotronHEngine::load_exl3_kernels(const std::string& kernel_dir) {
    mod_x3_ = l0_.load_module(kernel_dir, "qwen4_exl3", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_x3_128_ = l0_.load_module(kernel_dir, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    k_x3_in_ = l0_.get_kernel(mod_x3_128_, "exl3_input_had128_bf16");
    k_x3_moe_in_ = l0_.get_kernel(mod_x3_128_, "exl3_moe_input_had128_bf16");
    k_x3_red_ = l0_.get_kernel(mod_x3_128_, "exl3_moe_weighted_reduce");
    k_x3_grp_ = l0_.get_kernel(mod_moe_, "qwen4_moe_group_m8");
    // Only the bitrates this checkpoint uses: every routed layer's up / down rate and the lm_head rate.
    std::set<int> moe_bits;
    for (const auto& kv : cfg_.exl3_bits2) {
        if (kv.first.find(".experts.") != std::string::npos) moe_bits.insert(kv.second);
    }
    for (int b : moe_bits) {
        const size_t i = (size_t)exl3_bits2_index(b);
        const std::string t = "b" + std::to_string(b);
        k_x3_moe_dec_[i] = l0_.get_kernel(mod_x3_128_, ("exl3_mul1_moe_dec_" + t).c_str());
        k_x3_moe_pre32_[i] = l0_.get_kernel(mod_x3_128_, ("exl3_mul1_moe_pre32_f16_" + t).c_str());
        k_x3_moe_pre_[i] = l0_.get_kernel(mod_x3_, ("exl3_mul1_moe_pre_f16_" + t).c_str());
    }
    const int lb = cfg_.exl3_bits2.at("lm_head");
    k_x3_lm_[(size_t)exl3_bits2_index(lb)] = l0_.get_kernel(mod_x3_128_, ("exl3_mul1_lmhead_dec_b" + std::to_string(lb)).c_str());
}

// FP32 logits of M rows of BF16 lm_head inputs. The EXL3 mul1 kernel is the decode kernel (M <= 16), whose per-row
// arithmetic does not depend on M, so verify rows get the bits of serial steps.
void NemotronHEngine::lm_head_rows(void* x, void* logits, int M) {
    if (M < 1 || M > 16) nh_fail("lm_head_rows needs 1 <= M <= 16");
    const int H = cfg_.hidden_size, V = cfg_.vocab_size;
    if (!exl3_) {
        l0_.launch(k_gemv_f32_, (uint32_t)((V + 127) / 128), (uint32_t)((M + 15) / 16), 1u, 64u, 1u, 1u, x, lm_head_, logits, M,
                   V, H, 0.0f);
        return;
    }
    const Q4Exl3Part& p = lm_x3_;
    l0_.launch(k_x3_in_, (uint32_t)(p.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u, x, p.suh, d_x3_a_, M, p.K);
    l0_.launch(k_x3_lm_[(size_t)exl3_bits2_index(p.bits2)], (uint32_t)((p.N + 127) / 128), 1u, 1u, 512u, 1u, 1u, d_x3_a_,
               p.w_pack, p.svh, logits, M, p.N, p.K, 1);
}

// Routed relu2 experts of M decode / verify rows (P = M * top_k pairs, pair p = row p / top_k): each pair rotates its
// row with its expert's suh, up_proj (padded columns come out 0), relu2, the down_proj rotation, down_proj, then the
// routing-weighted sum plus the shared expert into d_delta_. M = 1 runs one pair per work-group z; verify rows
// (M >= 2) group the pairs by expert (qwen4_moe_group_m8), so each work-group reads its expert's weights once for all
// rows routed to it. exl3_mul1_moe_dec keeps every pair's FP32 chain identical on both paths (M-invariant).
void NemotronHEngine::moe_x3_rows(const Layer& L, int M) {
    const NemotronHConfig& c = cfg_;
    const int H = c.hidden_size, E = c.n_routed_experts, TK = c.top_k, P = M * TK;
    const X3Stack& u = L.x3_up;
    const X3Stack& d = L.x3_down;
    ze_kernel_handle_t ku = k_x3_moe_dec_[(size_t)exl3_bits2_index(u.bits2)];
    ze_kernel_handle_t kd = k_x3_moe_dec_[(size_t)exl3_bits2_index(d.bits2)];
    void* none = nullptr;
    void* grp = none;
    int gs = 0;
    uint32_t gz = (uint32_t)P;
    if (M >= 2) {
        if (M > kMaxSlots) nh_fail("moe_x3_rows: grouped rows exceed kMaxSlots");
        gs = x3_grp_stride_;
        l0_.launch(k_x3_grp_, 1u, 1u, 1u, (uint32_t)gs, 1u, 1u, d_ids_, d_x3_grp_, P, E, TK);
        grp = d_x3_grp_;
        gz = (uint32_t)std::min(P, gs);  // at most P unique experts
    }
    l0_.launch(k_x3_moe_in_, (uint32_t)(u.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u, d_norm_, u.suh, d_ids_, none, d_x3_a_, P, u.K,
               E, TK);
    l0_.launch(ku, (uint32_t)((u.N + 127) / 128), 1u, gz, 512u, 1u, 1u, d_x3_a_, u.w, u.svh, d_act_, d_x3_a_, u.w, u.svh, d_act_,
               d_ids_, grp, P, u.N, u.K, E, TK, gs, 0, 1);
    l0_.launch(k_relu2_, (uint32_t)((u.N + 255) / 256), (uint32_t)P, 1u, 256u, 1u, 1u, d_act_, d_actr_, u.N);
    l0_.launch(k_x3_moe_in_, (uint32_t)(d.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u, d_actr_, d.suh, d_ids_, none, d_x3_a_, P, d.K,
               E, 1);
    l0_.launch(kd, (uint32_t)((d.N + 127) / 128), 1u, gz, 512u, 1u, 1u, d_x3_a_, d.w, d.svh, d_moe_y_, d_x3_a_, d.w, d.svh,
               d_moe_y_, d_ids_, grp, P, d.N, d.K, E, TK, gs, 0, 1);
    l0_.launch(k_x3_red_, (uint32_t)((H + 15) / 16), (uint32_t)M, 1u, 16u, 1u, 1u, d_moe_y_, d_wts_, d_sh_, none, d_delta_, M, H,
               TK);
}

// Routed relu2 experts of a prompt chunk: pairs sorted by expert (qwen4 bucket sort) into tiles of up to 32 rows
// (128-GRF kernel; at most 8 pairs per expert on average) or 128 rows, each tile reading its expert's weights once.
// The rotated inputs are in sorted order; up_proj and down_proj scatter their rows back to pair order (Perm).
void NemotronHEngine::moe_x3_chunk(const Layer& L, int M) {
    const NemotronHConfig& c = cfg_;
    const int H = c.hidden_size, E = c.n_routed_experts, TK = c.top_k, P = M * TK;
    const X3Stack& u = L.x3_up;
    const X3Stack& d = L.x3_down;
    const bool t32 = P <= 8 * E;
    const int tile = t32 ? 32 : 128;
    auto& tbl = t32 ? k_x3_moe_pre32_ : k_x3_moe_pre_;
    ze_kernel_handle_t ku = tbl[(size_t)exl3_bits2_index(u.bits2)];
    ze_kernel_handle_t kd = tbl[(size_t)exl3_bits2_index(d.bits2)];
    const uint32_t nb = (uint32_t)((P + kBucketChunk - 1) / kBucketChunk);
    const uint32_t max_tiles = (uint32_t)(P / tile + E + 1);
    void* none = nullptr;
    l0_.launch(k_bucket_hist_, nb, 1u, 1u, 256u, 1u, 1u, d_ids_, d_bk_counts_, E, P);
    l0_.launch(k_bucket_scatter_, nb, 1u, 1u, 256u, 1u, 1u, d_ids_, d_bk_counts_, d_bk_tiles_, d_bk_ntiles_, d_bk_perm_,
               none, E, P, tile);
    l0_.launch(k_x3_moe_in_, (uint32_t)(u.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u, d_norm_, u.suh, d_ids_, d_bk_perm_, d_x3_a_, P,
               u.K, E, TK);
    l0_.launch(ku, max_tiles * (uint32_t)((u.N + 127) / 128), 1u, 1u, 128u, 1u, 1u, d_x3_a_, u.w, u.svh, d_bk_perm_, d_bk_tiles_,
               d_bk_ntiles_, d_act_, P, u.N, u.K, E, 1);
    l0_.launch(k_relu2_, (uint32_t)((u.N + 255) / 256), (uint32_t)P, 1u, 256u, 1u, 1u, d_act_, d_actr_, u.N);
    l0_.launch(k_x3_moe_in_, (uint32_t)(d.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u, d_actr_, d.suh, d_ids_, d_bk_perm_, d_x3_a_, P,
               d.K, E, 1);
    l0_.launch(kd, max_tiles * (uint32_t)((d.N + 127) / 128), 1u, 1u, 128u, 1u, 1u, d_x3_a_, d.w, d.svh, d_bk_perm_, d_bk_tiles_,
               d_bk_ntiles_, d_moe_y_, P, d.N, d.K, E, 1);
    l0_.launch(k_x3_red_, (uint32_t)((H + 15) / 16), (uint32_t)M, 1u, 16u, 1u, 1u, d_moe_y_, d_wts_, d_sh_, none, d_delta_, M, H,
               TK);
}

void NemotronHEngine::forward_batch(const int* tok_ids, const int* positions, int M, int* out_next_tokens,
                                    bool compute_lm_head, float* dump_last_logits) {
    prefill_slot(0, tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits);
}

// Rows of one slot's sequence: slot 0 is the serial sequence. M >= 2 runs prompt chunks on the immediate in-order
// list (the host token/position staging is a 4-slot ring: chunks run back-to-back with no host wait between them; a
// sync is issued only when a slot is reused, and once at the end for the head D2H / return contract). M == 1 is one
// decode step: the recorded serial graph of a single-slot engine, else the one-row slot step that every slot shares
// (step_rows). With compute_lm_head, the greedy next token of the last row goes to out_next_tokens[M - 1] and its
// logits to dump_last_logits when given.
void NemotronHEngine::prefill_slot(int slot, const int* tok_ids, const int* positions, int M, int* out_next_tokens,
                                   bool compute_lm_head, float* dump_last_logits) {
    if (slot < 0 || slot >= num_slots_) nh_fail("prefill slot " + std::to_string(slot) + " outside [0, num_slots)");
    if (M < 1) nh_fail("prefill needs M >= 1");
    if (verify_m_ > 0) nh_fail("prefill while a verify is pending (call commit_verify first)");
    const int next = slot_pos(slot);
    if (positions[0] != 0 && positions[0] != next) {
        nh_fail("position " + std::to_string(positions[0]) + " does not continue the sequence (next " +
                std::to_string(next) + "); the Mamba state cannot rewind");
    }
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) nh_fail("token id out of range");
        if (positions[i] != positions[0] + i) nh_fail("positions must be contiguous");
        if (positions[i] >= max_seq_) nh_fail("position beyond max_seq");
    }
    if (positions[0] == 0) reset_slot(slot);  // a new sequence on this slot: its recurrent state starts empty
    last_rows_ = 0;  // the serial row buffers hold the last row again (read_topk_logits / read_all_logits)
    const bool serial = slot == 0 && num_slots_ == 1;
    // One decode step of this slot through the serial kernels (single-slot engine, slot 0).
    auto serial_step = [&](int tok, int pos, bool head) {
        const int b = split_bucket(pos);
        if (use_graph_replay_ && !l0_.ts_mbu_decode(1)) {
            ze_command_list_handle_t& g = graphs_[b][head ? 1 : 0];
            if (g == nullptr) {
                l0_.sync();
                imm_dirty_ = false;
                g = l0_.begin_record();
                l0_.h2d(d_tok_, h_graph_tok_, 4);
                l0_.h2d(d_pos_, h_graph_pos_, 4);
                step_body(kSplits[b], head);
                if (head) l0_.d2h(h_graph_out_, d_out_tok_, 4);
                l0_.end_record(g);
            }
            h_graph_tok_[0] = tok;
            h_graph_pos_[0] = pos;
            l0_.execute_recorded(g);
            if (head) h_out_[0] = h_graph_out_[0];
        } else {
            const int rs = ring_++ & 255;
            if (rs == 255) l0_.sync();  // the ring's host words are reused after 256 steps
            h_tok_[rs] = tok;
            h_pos_[rs] = pos;
            l0_.h2d(d_tok_, &h_tok_[rs], 4);
            l0_.h2d(d_pos_, &h_pos_[rs], 4);
            const auto t0 = std::chrono::steady_clock::now();
            if (l0_.ts_enabled_) { l0_.sync(); l0_.ts_begin(); }  // XE_SERVE_TS_PROFILE=1 with --no-graph: one step
            imm_dirty_ = true;
            step_body(kSplits[b], head);
            if (head) {
                l0_.d2h(h_out_, d_out_tok_, 4);
                l0_.sync();
                imm_dirty_ = false;
            }
            if (l0_.ts_enabled_) {
                l0_.sync();
                imm_dirty_ = false;
                const std::string tag = "nemotron_h step pos=" + std::to_string(pos);
                l0_.ts_dump(tag.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        }
    };
    // One decode step of this slot through the slot kernels (multi-slot engine): one row of step_rows.
    auto slot_step = [&](int tok, int pos, bool head) -> bool {
        alloc_verify();
        h_slot_tok_[0] = tok;
        h_slot_pos_[0] = pos;
        h_slot_ids_[0] = slot;
        const SlotRun run{1, kSplits[split_bucket(pos)]};
        return run_slot_rows(1, &run, 1, head);
    };

    if (M >= 2) {
        int chunk_idx = 0;
        bool head_is_slot = false;  // the head row ran through the slot kernels: token in h_slot_out_, logits in d_vlogits_
        for (int i0 = 0; i0 < M; i0 += kMaxChunk, ++chunk_idx) {
            const int n = std::min(kMaxChunk, M - i0);
            const bool head = compute_lm_head && i0 + n == M;
            const int sslot = chunk_stage_++ % kChunkStaging;
            // One sync drains all kChunkStaging ring slots, so only sync when the ring actually wraps.
            if (chunk_idx >= kChunkStaging && (chunk_idx % kChunkStaging) == 0) l0_.sync();
            int* htok = h_chunk_tok_ + (size_t)sslot * kMaxChunk;
            int* hpos = h_chunk_pos_ + (size_t)sslot * kMaxChunk;
            std::memcpy(htok, tok_ids + i0, (size_t)n * sizeof(int));
            std::memcpy(hpos, positions + i0, (size_t)n * sizeof(int));
            l0_.h2d(d_tok_, htok, (size_t)n * sizeof(int));
            l0_.h2d(d_pos_, hpos, (size_t)n * sizeof(int));
            const auto t0 = std::chrono::steady_clock::now();
            if (n >= 2) {
                if (l0_.ts_enabled_) { l0_.sync(); imm_dirty_ = false; l0_.ts_begin(); }  // XE_SERVE_TS_PROFILE=1: per-kernel GPU times
                imm_dirty_ = true;
                chunk_body(n, head, slot);
                if (head) l0_.d2h(h_out_, d_out_tok_, 4);
                if (l0_.ts_enabled_) {
                    l0_.sync();
                    imm_dirty_ = false;
                    const std::string tag = "nemotron_h chunk M=" + std::to_string(n) + " pos0=" + std::to_string(positions[i0]);
                    l0_.ts_dump(tag.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
            } else if (serial) {
                serial_step(tok_ids[i0], positions[i0], head);
            } else {
                (void)slot_step(tok_ids[i0], positions[i0], head);
                head_is_slot = head;
                if (head) { row_rank_[0] = 0; last_rows_ = 1; }  // the one slot row: read_topk_logits(1, K) reads it
            }
            set_pos(slot, positions[i0 + n - 1] + 1);
        }
        // DMA rule: the pinned token is read only after the sync of this call (the slot step's D2H is asynchronous).
        if (dump_last_logits) l0_.d2h(dump_last_logits, head_is_slot ? d_vlogits_ : d_logits_, (size_t)cfg_.vocab_size * 4);
        l0_.sync();  // also leaves the recurrent state / KV writes complete for the next call
        imm_dirty_ = false;
        if (compute_lm_head && out_next_tokens) out_next_tokens[M - 1] = head_is_slot ? h_slot_out_[0] : h_out_[0];
        return;
    }

    if (serial) {
        serial_step(tok_ids[0], positions[0], compute_lm_head);
        set_pos(0, positions[0] + 1);
        if (!compute_lm_head) return;
        if (out_next_tokens) out_next_tokens[M - 1] = h_out_[0];
        if (dump_last_logits) {
            l0_.d2h(dump_last_logits, d_logits_, (size_t)cfg_.vocab_size * 4);
            l0_.sync();
        }
        return;
    }
    const bool synced = slot_step(tok_ids[0], positions[0], compute_lm_head);
    if (compute_lm_head) { row_rank_[0] = 0; last_rows_ = 1; }  // read_topk_logits(1, K) reads this row
    set_pos(slot, positions[0] + 1);
    if (dump_last_logits) l0_.d2h(dump_last_logits, d_vlogits_, (size_t)cfg_.vocab_size * 4);
    if (!synced || dump_last_logits != nullptr) {
        l0_.sync();  // the step's D2H, and its pinned staging before the next call rewrites it
    }
    imm_dirty_ = false;
    if (compute_lm_head && out_next_tokens) out_next_tokens[M - 1] = h_slot_out_[0];
}

// The n rows staged in h_slot_tok_ / h_slot_pos_ / h_slot_ids_ through step_rows. One row with the lm_head replays the
// recorded step of its attention split bucket (the slot list is an input of the graph); otherwise the rows run on the
// immediate list. With head, the greedy tokens are in h_slot_out_ once the caller has synced (the graph path syncs).
bool NemotronHEngine::run_slot_rows(int n, const SlotRun* runs, int n_runs, bool head) {
    if (n == 1 && head && use_graph_replay_ && !l0_.ts_mbu_decode(1)) {
        ze_command_list_handle_t& g = slot_graphs_[nh_split_bucket(h_slot_pos_[0])];
        if (g == nullptr) {
            l0_.sync();
            g = l0_.begin_record();
            l0_.h2d(d_tok_, h_slot_tok_, 4);
            l0_.h2d(d_pos_, h_slot_pos_, 4);
            l0_.h2d(d_slot_, h_slot_ids_, 4);
            step_rows(1, true, runs, n_runs);
            l0_.d2h(h_slot_out_, d_vout_, 4);
            l0_.end_record(g);
        }
        l0_.execute_recorded(g);
        imm_dirty_ = false;
        return true;
    }
    if (n > 1 && head && use_graph_replay_ && !l0_.ts_enabled_) {
        std::vector<int> key;
        key.reserve(2 + 2 * (size_t)n_runs);
        key.push_back(n);
        key.push_back(n_runs);
        for (int i = 0; i < n_runs; ++i) { key.push_back(runs[i].r1); key.push_back(runs[i].splits); }
        auto it = slot_multi_graphs_.find(key);
        ze_command_list_handle_t g = (it == slot_multi_graphs_.end()) ? nullptr : it->second;
        if (g == nullptr) {
            if (slot_multi_graphs_.size() >= 256) {
                for (auto& [k, cl] : slot_multi_graphs_) if (cl) l0_.destroy_recorded(cl);
                slot_multi_graphs_.clear();
            }
            l0_.sync();
            g = l0_.begin_record();
            try {
                l0_.h2d(d_tok_, h_slot_tok_, (size_t)n * sizeof(int));
                l0_.h2d(d_pos_, h_slot_pos_, (size_t)n * sizeof(int));
                l0_.h2d(d_slot_, h_slot_ids_, (size_t)n * sizeof(int));
                step_rows(n, true, runs, n_runs);
                l0_.d2h(h_slot_out_, d_vout_, (size_t)n * sizeof(int));
                l0_.end_record(g);
            } catch (...) {
                l0_.abort_record();
                try { l0_.destroy_recorded(g); } catch (...) {}
                throw;
            }
            slot_multi_graphs_.emplace(std::move(key), g);
        }
        l0_.execute_recorded(g);
        imm_dirty_ = false;
        return true;
    }
    l0_.h2d(d_tok_, h_slot_tok_, (size_t)n * sizeof(int));
    l0_.h2d(d_pos_, h_slot_pos_, (size_t)n * sizeof(int));
    l0_.h2d(d_slot_, h_slot_ids_, (size_t)n * sizeof(int));
    const auto t0 = std::chrono::steady_clock::now();
    if (l0_.ts_enabled_) { l0_.sync(); l0_.ts_begin(); }  // XE_SERVE_TS_PROFILE=1: per-kernel GPU times
    imm_dirty_ = true;
    step_rows(n, head, runs, n_runs);
    if (head) l0_.d2h(h_slot_out_, d_vout_, (size_t)n * sizeof(int));
    if (l0_.ts_enabled_) {
        l0_.sync();
        imm_dirty_ = false;
        const std::string tag = "nemotron_h slots M=" + std::to_string(n) + " pos0=" + std::to_string(h_slot_pos_[0]);
        l0_.ts_dump(tag.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return true;
    }
    return false;
}

// One decode step of M rows through every layer: the kernel sequence of step_body with an M dimension (the one
// verify_body runs), except that the Mamba conv and SSM steps update each row's own slot state and the K/V store and
// attention use the row's slot cache.
void NemotronHEngine::step_rows(int M, bool head, const SlotRun* runs, int n_runs) {
    const NemotronHConfig& c = cfg_;
    const int H = c.hidden_size, I = c.mamba_inner(), NP = zx_n_, CD = c.mamba_conv_dim();
    const int Hq = c.num_heads, Hkv = c.num_kv_heads, D = c.head_dim, E = c.n_routed_experts, TK = c.top_k;
    const int Ie = c.moe_intermediate_size, Kp = c.routed_down_k_pad, S = c.shared_intermediate_size;
    const float eps = c.norm_eps;
    const uint32_t m = (uint32_t)M;
    const int kv_stride = max_seq_ * Hkv * D;  // elements: one slot's K or V cache
    void* sH = signs_.at(H);

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), m, 1u, 256u, 1u, 1u, embed_, d_tok_, d_hidden_, H, 1.0f);
    for (int l = 0; l < c.num_layers; ++l) {
        const Layer& L = layers_[(size_t)l];
        auto project = [&](const char* name, const auto& weight, auto launch) {
            l0_.ts_project(M, l, name, [&] { return size_t(weight.N) * (weight.K + 4); }, launch);
        };
        if (l == 0) {
            l0_.launch(k_rmsnorm_, m, 1u, 1u, 256u, 1u, 1u, d_hidden_, L.norm, d_norm_, H, eps);
        } else {
            l0_.launch(k_add_rmsnorm_, m, 1u, 1u, 256u, 1u, 1u, d_hidden_, d_delta_, L.norm, d_norm_, H, eps);
        }
        switch (L.type) {
        case NemotronHLayer::Mamba: {
            if (L.xf_in_proj.valid()) {
                xefitq_linear_rows(L.xf_in_proj, d_norm_, d_zx_, M);
            } else {
                fwht(d_norm_, sH, d_xr_, H, M);
                project("in_proj", L.in_proj, [&] { i8_dec_rows(L.in_proj, d_xr_, d_zx_, M); });  // [M, z | xBC | dt]
            }
            void* xbc = static_cast<uint16_t*>(d_zx_) + I;
            void* dt = static_cast<uint16_t*>(d_zx_) + I + CD;
            l0_.launch(k_conv_slots_, (uint32_t)((CD + 255) / 256), m, 1u, 256u, 1u, 1u, xbc, L.conv_state, L.conv_w,
                       L.conv_b, d_conv_, d_slot_, CD, c.conv_kernel, NP);
            l0_.launch(k_ssm_slots_, (uint32_t)c.mamba_num_heads, (uint32_t)(c.mamba_head_dim / 8), m, 128u, 1u, 1u, d_conv_,
                       dt, L.dt_bias, L.A_log, L.Dskip, L.ssm_state, d_y_, d_slot_, c.mamba_num_heads, c.mamba_head_dim,
                       c.mamba_n_groups, c.ssm_state_size, c.time_step_limit_min, c.time_step_limit_max, CD, NP);
            l0_.launch(k_gnorm_, (uint32_t)c.mamba_n_groups, m, 1u, 256u, 1u, 1u, d_y_, d_zx_, L.gnorm, d_g_, I, NP,
                       I / c.mamba_n_groups, eps);
            if (L.xf_out_proj.valid()) {
                xefitq_linear_rows(L.xf_out_proj, d_g_, d_delta_, M);
            } else {
                fwht(d_g_, signs_.at(I), d_gr_, I, M);
                project("out_proj", L.out_proj, [&] { i8_dec_rows(L.out_proj, d_gr_, d_delta_, M); });
            }
            break;
        }
        case NemotronHLayer::Attention: {
            if (L.xf_q.valid()) {
                const int qkv_stride = c.q_dim() + 2 * c.kv_dim();
                xefitq_linear_rows(L.xf_q, d_norm_, d_qkv_, M, qkv_stride, 0);
                xefitq_linear_rows(L.xf_k, d_norm_, d_qkv_, M, qkv_stride, c.q_dim());
                xefitq_linear_rows(L.xf_v, d_norm_, d_qkv_, M, qkv_stride, c.q_dim() + c.kv_dim());
            } else {
                fwht(d_norm_, sH, d_xr_, H, M);
                project("qkv", L.qkv, [&] { i8_dec_rows(L.qkv, d_xr_, d_qkv_, M); });
            }
            l0_.launch(k_qkv_store_slots_, (uint32_t)(Hq + Hkv), m, 1u, (uint32_t)(D / 2), 1u, 1u, d_qkv_, d_pos_, d_slot_,
                       zero_inv_freq_, d_q_, L.k_cache, L.v_cache, Hq, Hkv, D, kv_stride);
            // One launch per run of rows in the same split bucket: every row gets the split count serial decode uses
            // at its position, so its attention is the serial step's bit for bit.
            for (int i = 0, r0 = 0; i < n_runs; ++i) {
                const int r1 = runs[i].r1, ns = runs[i].splits, n = r1 - r0;
                if (k_attn_x_ != nullptr) {
                    attn_xmx_rows(L, ns, r0, n, 1, static_cast<int*>(d_slot_) + r0, d_vmid_o_, d_vmid_ml_);
                    r0 = r1;
                    continue;
                }
                void* q = static_cast<uint16_t*>(d_q_) + (size_t)r0 * Hq * D;
                void* out = static_cast<uint16_t*>(d_attn_) + (size_t)r0 * Hq * D;
                l0_.launch(k_attn_slots_, (uint32_t)ns, (uint32_t)Hkv, (uint32_t)n, (uint32_t)(Hq / Hkv * 16), 1u, 1u, q,
                           L.k_cache, L.v_cache, static_cast<int*>(d_pos_) + r0, d_vmid_o_, d_vmid_ml_, out, Hq, Hkv, D, ns,
                           0, 0, 1.0f / std::sqrt((float)D), static_cast<int*>(d_slot_) + r0, (long)kv_stride);
                if (ns > 1) {
                    l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)n, 1u, (uint32_t)D, 1u, 1u, d_vmid_o_, d_vmid_ml_, out, Hq,
                               D, ns);
                }
                r0 = r1;
            }
            if (L.xf_o.valid()) {
                xefitq_linear_rows(L.xf_o, d_attn_, d_delta_, M);
            } else {
                fwht(d_attn_, signs_.at(c.q_dim()), d_gr_, c.q_dim(), M);
                project("o", L.o, [&] { i8_dec_rows(L.o, d_gr_, d_delta_, M); });
            }
            break;
        }
        case NemotronHLayer::Moe: {
            l0_.launch(k_gemv_f32_, (uint32_t)((E + 127) / 128), (uint32_t)((M + 15) / 16), 1u, 64u, 1u, 1u, d_norm_,
                       L.router, d_rlogits_, M, E, H, 0.0f);
            l0_.ts_last_bf16(M, l, "router.bf16", E, H);
            l0_.launch(k_router_, m, 1u, 1u, 256u, 1u, 1u, d_rlogits_, L.router_bias, d_ids_, d_wts_, E, TK,
                       c.norm_topk_prob ? 1 : 0, c.routed_scaling_factor);
            if (L.xf_sh_up.valid()) {
                xefitq_linear_rows(L.xf_sh_up, d_norm_, d_su_, M);
                l0_.launch(k_relu2_, (uint32_t)((S + 255) / 256), m, 1u, 256u, 1u, 1u, d_su_, d_sa_, S);
                xefitq_linear_rows(L.xf_sh_down, d_sa_, d_sh_, M);
                if (!exl3_) fwht(d_norm_, sH, d_xr_, H, M);
            } else {
                fwht(d_norm_, sH, d_xr_, H, M);
                project("sh_up", L.sh_up, [&] { i8_dec_rows(L.sh_up, d_xr_, d_su_, M); });
                l0_.launch(k_relu2_, (uint32_t)((S + 255) / 256), m, 1u, 256u, 1u, 1u, d_su_, d_sa_, S);
                fwht(d_sa_, signs_.at(S), d_sar_, S, M);
                project("sh_down", L.sh_down, [&] { i8_dec_rows(L.sh_down, d_sar_, d_sh_, M); });
            }
            if (exl3_) {
                l0_.ts_project(M, l, "routed.exl3", [&] {
                    auto bytes = [](const X3Stack& e) { return exl3_weight_bytes(e.K, e.N, e.bits2); };
                    return (size_t)TK * (bytes(L.x3_up) + bytes(L.x3_down));
                }, [&] { moe_x3_rows(L, M); });
                break;
            }
            // One (row, expert) pair per y-group; the input row of pair p is p / TK.
            l0_.launch(k_up_, (uint32_t)(Kp / 16), (uint32_t)(M * TK), 1u, 64u, 1u, 1u, d_xr_, L.up.q, L.up.u, L.up.d, d_ids_,
                       d_act_, Ie, Kp, H, E, TK);
            fwht(d_act_, signs_.at(Kp), d_actr_, Kp, M * TK);
            l0_.launch(k_down_, (uint32_t)(H / 16), m, 1u, (uint32_t)(16 * TK), 1u, 1u, d_actr_, L.down.q, L.down.u, L.down.d,
                       (void*)nullptr, d_ids_, d_wts_, d_sh_, ones_, d_delta_, H, Kp, E, TK);
            break;
        }
        }
        if (!tap_slot_.empty() && tap_slot_[(size_t)l] >= 0) capture_tap(l, M);
    }
    if (!head) return;
    const int V = c.vocab_size;
    l0_.launch(k_add_rmsnorm_, m, 1u, 1u, 256u, 1u, 1u, d_hidden_, d_delta_, norm_f_, d_norm_, H, eps);
    l0_.ts_project(M, -1, "lm_head", [&] {
        return exl3_ ? exl3_weight_bytes(lm_x3_.K, lm_x3_.N, lm_x3_.bits2) : size_t(V) * H * 2;
    }, [&] { lm_head_rows(d_norm_, d_vlogits_, M); });
    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, m, 1u, 256u, 1u, 1u, d_vlogits_, d_vwg_val_, d_vwg_idx_, V, num_lm_wg_);
    l0_.launch(k_argmax_s2_, m, 1u, 1u, 256u, 1u, 1u, d_vwg_val_, d_vwg_idx_, d_vout_, num_lm_wg_);
}

void NemotronHEngine::decode_slots(int n, const int* slot_ids, const int* tok_ids, const int* positions, int* out_next_tokens,
                                   float* out_logits) {
    if (num_slots_ < 2) nh_fail("decode_slots needs a multi-slot engine (num_slots > 1)");
    if (n < 1 || n > kMaxSlots || n > num_slots_) nh_fail("decode_slots needs 1 <= n <= min(kMaxSlots, num_slots)");
    if (verify_m_ > 0) nh_fail("decode_slots while a verify is pending (call commit_verify first)");
    bool used[kMaxSlots] = {};
    for (int i = 0; i < n; ++i) {
        const int s = slot_ids[i];
        if (s < 0 || s >= num_slots_ || used[s]) nh_fail("decode_slots slot ids must be distinct and below num_slots");
        used[s] = true;
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) nh_fail("token id out of range");
        if (positions[i] >= max_seq_) nh_fail("position beyond max_seq");
        if (positions[i] != slot_pos(s)) {
            nh_fail("slot " + std::to_string(s) + " position " + std::to_string(positions[i]) +
                    " does not continue its sequence (next " + std::to_string(slot_pos(s)) + "); the Mamba state cannot rewind");
        }
    }
    alloc_verify();
    // Step rows follow the attention split buckets (stable: input order inside a bucket), so every bucket is one
    // contiguous run of rows with the split count serial decode uses at those positions.
    int order[kMaxSlots];
    for (int i = 0; i < n; ++i) order[i] = i;
    for (int i = 1; i < n; ++i) {
        for (int j = i; j > 0 && split_bucket(positions[order[j - 1]]) > split_bucket(positions[order[j]]); --j) {
            std::swap(order[j - 1], order[j]);
        }
    }
    SlotRun runs[kMaxSlots];
    int n_runs = 0;
    for (int r = 0; r < n;) {
        const int b = split_bucket(positions[order[r]]);
        int r1 = r + 1;
        while (r1 < n && split_bucket(positions[order[r1]]) == b) ++r1;
        runs[n_runs++] = SlotRun{r1, kSplits[b]};
        r = r1;
    }
    for (int r = 0; r < n; ++r) {
        const int i = order[r];
        row_rank_[(size_t)i] = r;
        h_slot_tok_[r] = tok_ids[i];
        h_slot_pos_[r] = positions[i];
        h_slot_ids_[r] = slot_ids[i];
    }
    const bool synced = run_slot_rows(n, runs, n_runs, true);
    if (out_logits) {  // FP32 logit rows in the caller's order
        for (int i = 0; i < n; ++i) {
            l0_.d2h(out_logits + (size_t)i * cfg_.vocab_size, static_cast<float*>(d_vlogits_) + (size_t)row_rank_[(size_t)i] * cfg_.vocab_size,
                    (size_t)cfg_.vocab_size * 4);
        }
    }
    if (!synced || out_logits != nullptr) {
        l0_.sync();  // the tokens (and the staged inputs of the immediate path) are complete
    }
    imm_dirty_ = false;
    for (int i = 0; i < n; ++i) {
        out_next_tokens[i] = h_slot_out_[row_rank_[(size_t)i]];
        set_pos(slot_ids[i], positions[i] + 1);
    }
    last_rows_ = n;
}

void NemotronHEngine::read_all_logits(float* dst, int rows) {
    if (rows != 1) nh_fail("only the last row's logits exist (serial engine)");
    l0_.d2h(dst, last_rows_ == 1 ? d_vlogits_ : d_logits_, (size_t)cfg_.vocab_size * 4);
    l0_.sync();
}

// Serial decode: the GPU top-k of the last row (d_logits_). After decode_slots(n, ...): rows == n, the GPU top-k of
// those n logit rows in the caller's order (one batched top-k over d_vlogits_, one D2H, one sync).
void NemotronHEngine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (K < 1 || K > 64) nh_fail("read_topk_logits needs K in [1, 64]");
    if (last_rows_ == 0) {
        if (rows != 1) nh_fail("read_topk_logits needs rows == 1");
        topk_of_row(d_logits_, K, out_val, out_idx);
        return;
    }
    if (rows != last_rows_) nh_fail("read_topk_logits rows must match the last decode_slots call");
    const NhTopkBatchLayout lay = nh_topk_batch_layout(rows, K, 128, verify_vmid_bytes_);
    void* part_val = d_vmid_o_;
    void* part_idx = static_cast<uint8_t*>(d_vmid_o_) + lay.part_idx_off;
    l0_.launch(k_topk_s1_, (uint32_t)lay.num_wg, (uint32_t)rows, 1u, 256u, 1u, 1u, d_vlogits_, part_val, part_idx,
               cfg_.vocab_size, K, lay.num_wg);
    l0_.launch(k_topk_s2_, 1u, (uint32_t)rows, 1u, 256u, 1u, 1u, part_val, part_idx, d_topk_val_, d_topk_idx_,
               lay.n_cand, K, cfg_.vocab_size);
    l0_.d2h(h_slot_tkv_, d_topk_val_, (size_t)rows * (size_t)K * sizeof(float));
    l0_.d2h(h_slot_tki_, d_topk_idx_, (size_t)rows * (size_t)K * sizeof(int));
    l0_.sync();
    for (int i = 0; i < rows; ++i) {
        const size_t src = (size_t)row_rank_[(size_t)i] * (size_t)K;
        std::memcpy(out_val + (size_t)i * K, h_slot_tkv_ + src, (size_t)K * sizeof(float));
        std::memcpy(out_idx + (size_t)i * K, h_slot_tki_ + src, (size_t)K * sizeof(int));
    }
}

void NemotronHEngine::read_top64_and_mass_rows(int n, const float* temperatures, GpuTop64Mass* out) {
    if (n < 1 || n > kMaxSlots || last_rows_ != n) {
        nh_fail("read_top64_and_mass_rows needs n to be the row count of the last decode_slots call");
    }
    constexpr int K = GpuTop64Mass::K, num_wg = GpuTop64Mass::kMassWorkGroups;
    const int V = cfg_.vocab_size;
    // One batched top-k over the step rows (the partials reuse the idle attention scratch, as the verify batch does),
    // then the softmax mass of each row at the temperature of the request it belongs to.
    const NhTopkBatchLayout lay = nh_topk_batch_layout(n, K, num_wg, verify_vmid_bytes_);
    void* part_val = d_vmid_o_;
    void* part_idx = static_cast<uint8_t*>(d_vmid_o_) + lay.part_idx_off;
    l0_.launch(k_topk_s1_, (uint32_t)lay.num_wg, (uint32_t)n, 1u, 256u, 1u, 1u, d_vlogits_, part_val, part_idx, V, K, lay.num_wg);
    l0_.launch(k_topk_s2_, 1u, (uint32_t)n, 1u, 256u, 1u, 1u, part_val, part_idx, d_topk_val_, d_topk_idx_, lay.n_cand, K, V);
    int input_of_row[kMaxSlots];  // step row -> decode_slots input row
    for (int i = 0; i < n; ++i) input_of_row[row_rank_[(size_t)i]] = i;
    for (int r = 0; r < n; ++r) {
        const int i = input_of_row[r];
        l0_.d2h(out[i].val, static_cast<float*>(d_topk_val_) + (size_t)r * K, (size_t)K * 4);
        l0_.d2h(out[i].idx, static_cast<int*>(d_topk_idx_) + (size_t)r * K, (size_t)K * 4);
        // Skip softmax mass for non-nucleus / greedy rows (temperature <= 0 would divide by zero and produce NaN).
        if (temperatures[i] > 0.0f) {
            l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u, static_cast<float*>(d_vlogits_) + (size_t)r * V,
                       static_cast<float*>(d_topk_val_) + (size_t)r * K, d_mass_part_, V, temperatures[i]);
            l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_mass_part_, d_mass_, num_wg);
            l0_.d2h(h_vmass_ + (size_t)r * 2u, d_mass_, 8);
        }
    }
    l0_.sync();
    for (int r = 0; r < n; ++r) {
        const int i = input_of_row[r];
        GpuTop64Mass& g = out[i];
        if (temperatures[i] > 0.0f) {
            g.mass = h_vmass_[(size_t)r * 2u];
            g.row_has_nan = h_vmass_[(size_t)r * 2u + 1u] != 0.0f;
        } else {
            g.mass = 0.0f;
            g.row_has_nan = false;
        }
    }
}

void NemotronHEngine::read_last_logits_row(int row, float* dst) {
    if (row < 0 || row >= last_rows_) nh_fail("read_last_logits_row needs a row of the last decode_slots call");
    l0_.d2h(dst, static_cast<float*>(d_vlogits_) + (size_t)row_rank_[(size_t)row] * cfg_.vocab_size, (size_t)cfg_.vocab_size * 4);
    l0_.sync();
}

void NemotronHEngine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    top64_and_mass_of_row(last_rows_ == 1 ? d_vlogits_ : d_logits_, temperature, out);
}

// The one launch site of the top-k kernels; serial decode reads d_logits_, verify reads its own rows.
void NemotronHEngine::topk_of_row(void* logits, int K, float* out_val, int* out_idx) {
    const int num_wg = 128;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u, logits, d_topk_part_val_, d_topk_part_idx_,
               cfg_.vocab_size, K, num_wg);
    l0_.launch(k_topk_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               num_wg * K, K, cfg_.vocab_size);
    l0_.d2h(out_val, d_topk_val_, (size_t)K * 4);
    l0_.d2h(out_idx, d_topk_idx_, (size_t)K * 4);
    l0_.sync();
}

// The one launch site of the top-64 + softmax-mass kernels (serial decode and verify rows).
void NemotronHEngine::top64_and_mass_of_row(void* logits, float temperature, GpuTop64Mass& out) {
    constexpr int K = GpuTop64Mass::K, num_wg = GpuTop64Mass::kMassWorkGroups;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u, logits, d_topk_part_val_, d_topk_part_idx_,
               cfg_.vocab_size, K, num_wg);
    l0_.launch(k_topk_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               num_wg * K, K, cfg_.vocab_size);
    l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u, logits, d_topk_val_, d_mass_part_, cfg_.vocab_size,
               temperature);
    l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_mass_part_, d_mass_, num_wg);
    float mass_out[2];
    l0_.d2h(out.val, d_topk_val_, (size_t)K * 4);
    l0_.d2h(out.idx, d_topk_idx_, (size_t)K * 4);
    l0_.d2h(mass_out, d_mass_, 8);
    l0_.sync();
    out.mass = mass_out[0];
    out.row_has_nan = mass_out[1] != 0.0f;
}

} // namespace xe2
