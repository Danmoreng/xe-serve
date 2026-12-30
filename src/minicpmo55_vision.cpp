// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "minicpmo55_vision.hpp"
#include "host_util.hpp"
#include "qwen4_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace xe2 {

namespace {

inline float mcpo_vis_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

const TensorView& resolve_canonical_tv(const SafetensorsStore& st,
                                       const MiniCPMO55Manifest& manifest,
                                       const std::string& canonical_name) {
    auto it = manifest.canonical_to_raw.find(canonical_name);
    if (it != manifest.canonical_to_raw.end()) {
        return st.get(it->second);
    }
    return st.get(canonical_name);
}

void resize_rgb_bilinear(const uint8_t* src, int sw, int sh,
                         int dw, int dh, std::vector<float>& dst_rgb_f32) {
    dst_rgb_f32.resize(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3u);
    const float sx_scale = static_cast<float>(sw) / static_cast<float>(dw);
    const float sy_scale = static_cast<float>(sh) / static_cast<float>(dh);
    for (int y = 0; y < dh; ++y) {
        const float fy = (static_cast<float>(y) + 0.5f) * sy_scale - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, sh - 1);
        const int y1 = std::min(y0 + 1, sh - 1);
        const float wy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
        for (int x = 0; x < dw; ++x) {
            const float fx = (static_cast<float>(x) + 0.5f) * sx_scale - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, sw - 1);
            const int x1 = std::min(x0 + 1, sw - 1);
            const float wx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
            const size_t i00 = (static_cast<size_t>(y0) * static_cast<size_t>(sw) + static_cast<size_t>(x0)) * 3u;
            const size_t i01 = (static_cast<size_t>(y0) * static_cast<size_t>(sw) + static_cast<size_t>(x1)) * 3u;
            const size_t i10 = (static_cast<size_t>(y1) * static_cast<size_t>(sw) + static_cast<size_t>(x0)) * 3u;
            const size_t i11 = (static_cast<size_t>(y1) * static_cast<size_t>(sw) + static_cast<size_t>(x1)) * 3u;
            const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(dw) + static_cast<size_t>(x)) * 3u;
            for (int c = 0; c < 3; ++c) {
                const float v0 = static_cast<float>(src[i00 + c]) * (1.0f - wx) +
                                 static_cast<float>(src[i01 + c]) * wx;
                const float v1 = static_cast<float>(src[i10 + c]) * (1.0f - wx) +
                                 static_cast<float>(src[i11 + c]) * wx;
                const float px = (v0 * (1.0f - wy) + v1 * wy) / 255.0f;
                // preprocessor_config.json: norm_mean=[0.5, 0.5, 0.5], norm_std=[0.5, 0.5, 0.5]
                dst_rgb_f32[o + c] = (px - 0.5f) * 2.0f;
            }
        }
    }
}

void lookup_pos_2d_nearest_bf16(const std::vector<float>& table_f32, int side, int D,
                                int hp, int wp, std::vector<uint16_t>& out_bf16) {
    out_bf16.resize(static_cast<size_t>(hp) * static_cast<size_t>(wp) * static_cast<size_t>(D));
    std::vector<float> boundaries;
    boundaries.reserve(static_cast<size_t>(std::max(0, side - 1)));
    const float step = 1.0f / static_cast<float>(side);
    for (int k = 1; k < side; ++k) {
        boundaries.push_back(static_cast<float>(k) * step);
    }
    auto bucket = [&](int idx, int len) -> int {
        const float coord = static_cast<float>(idx) / static_cast<float>(len);
        // torch.bucketize(..., right=True): first index where boundary > coord
        auto it = std::upper_bound(boundaries.begin(), boundaries.end(), coord);
        return std::clamp(static_cast<int>(it - boundaries.begin()), 0, side - 1);
    };
    for (int y = 0; y < hp; ++y) {
        const int by = bucket(y, hp);
        for (int x = 0; x < wp; ++x) {
            const int bx = bucket(x, wp);
            const float* src = table_f32.data() +
                               (static_cast<size_t>(by) * static_cast<size_t>(side) + static_cast<size_t>(bx)) *
                               static_cast<size_t>(D);
            uint16_t* dst = out_bf16.data() +
                            (static_cast<size_t>(y) * static_cast<size_t>(wp) + static_cast<size_t>(x)) *
                            static_cast<size_t>(D);
            for (int d = 0; d < D; ++d) {
                dst[d] = f32_to_bf16_rn(src[d]);
            }
        }
    }
}

} // namespace

void* MiniCPMO55VisionEncoder::alloc_dev(size_t bytes) {
    void* ptr = l0_.alloc_device(bytes);
    dev_allocs_.push_back({ptr, bytes});
    vram_bytes_ += bytes;
    return ptr;
}

void* MiniCPMO55VisionEncoder::upload_bf16_canonical(const SafetensorsStore& st,
                                                     const MiniCPMO55Manifest& manifest,
                                                     const std::string& canonical_name) {
    const TensorView& tv = resolve_canonical_tv(st, manifest, canonical_name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("MiniCPMO55VisionEncoder: expected BF16 tensor for " + canonical_name);
    }
    void* d = alloc_dev(tv.nbytes);
    st.h2d_from_tensor(l0_, tv, d);
    return d;
}

void* MiniCPMO55VisionEncoder::upload_qkv_stacked(const SafetensorsStore& st,
                                                  const MiniCPMO55Manifest& manifest,
                                                  const std::string& q_name,
                                                  const std::string& k_name,
                                                  const std::string& v_name) {
    const TensorView& qv = resolve_canonical_tv(st, manifest, q_name);
    const TensorView& kv = resolve_canonical_tv(st, manifest, k_name);
    const TensorView& vv = resolve_canonical_tv(st, manifest, v_name);
    const size_t total = qv.nbytes + kv.nbytes + vv.nbytes;
    void* d = alloc_dev(total);
    auto* base = static_cast<uint8_t*>(d);
    st.h2d_from_tensor(l0_, qv, base);
    st.h2d_from_tensor(l0_, kv, base + qv.nbytes);
    st.h2d_from_tensor(l0_, vv, base + qv.nbytes + kv.nbytes);
    return d;
}

MiniCPMO55VisionEncoder::MiniCPMO55VisionEncoder(L0Runtime& l0,
                                                 const MiniCPMO55Config& cfg,
                                                 const SafetensorsStore& st,
                                                 const MiniCPMO55Manifest& manifest,
                                                 ze_module_handle_t mod_vis,
                                                 ze_module_handle_t mod_mcpo,
                                                 ze_module_handle_t mod_ops)
    : l0_(l0), cfg_(cfg) {
    k_gemm_        = l0_.get_kernel(mod_vis,  "vis_gemm_bf16_bias");
    k_gemm_2d_     = l0_.get_kernel(mod_vis,  "vis_gemm_bf16_bias_2d");
    k_sdpa_        = l0_.get_kernel(mod_vis,  "vis_sdpa_xmx_bf16");
    k_layernorm_   = l0_.get_kernel(mod_mcpo, "mcpo_layernorm_bf16");
    k_concat_2x2_  = l0_.get_kernel(mod_mcpo, "mcpo_vit_concat_2x2_bf16");
    k_qkv_pack_    = l0_.get_kernel(mod_mcpo, "mcpo_qkv_pack_d72_pad96_bf16");
    k_win2x2_attn_ = l0_.get_kernel(mod_mcpo, "mcpo_vit_window2x2_attn_bf16");
    k_res_add_     = l0_.get_kernel(mod_ops,  "residual_add_bf16");

    const int D = cfg_.vision.hidden_size; // 1152
    // Patch embedding [1152, 3, 14, 14] -> padded [1152, 592] BF16 for XMX GEMM
    {
        const TensorView pw = resolve_canonical_tv(st, manifest, "vpm.embeddings.patch_embedding.weight");
        std::vector<uint16_t> raw(static_cast<size_t>(D) * static_cast<size_t>(kPatchInRaw));
        if (pw.nbytes != raw.size() * sizeof(uint16_t)) {
            throw std::runtime_error("MiniCPMO55VisionEncoder: patch_embedding.weight size mismatch");
        }
        st.read_tensor(pw, raw.data());
        std::vector<uint16_t> padded(static_cast<size_t>(D) * static_cast<size_t>(kPatchInPad), 0);
        for (int r = 0; r < D; ++r) {
            std::memcpy(padded.data() + static_cast<size_t>(r) * kPatchInPad,
                        raw.data() + static_cast<size_t>(r) * kPatchInRaw,
                        static_cast<size_t>(kPatchInRaw) * sizeof(uint16_t));
        }
        d_patch_w_ = alloc_dev(padded.size() * sizeof(uint16_t));
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(d_patch_w_, padded.data(), padded.size() * sizeof(uint16_t));
        l0_.sync();
    }
    d_patch_b_ = upload_bf16_canonical(st, manifest, "vpm.embeddings.patch_embedding.bias");

    // 2D learned position embeddings [4900, 1152] cached on host as FP32 for exact bilinear interp
    {
        const TensorView pe = resolve_canonical_tv(st, manifest, "vpm.embeddings.position_embedding.weight");
        if (pe.shape.size() != 2 || pe.shape[1] != D) {
            throw std::runtime_error("MiniCPMO55VisionEncoder: unexpected position_embedding shape");
        }
        const int n_pos = static_cast<int>(pe.shape[0]);
        pos_side_ = static_cast<int>(std::lround(std::sqrt(static_cast<double>(n_pos))));
        if (pos_side_ * pos_side_ != n_pos) {
            throw std::runtime_error("MiniCPMO55VisionEncoder: position_embedding rows must be a square grid");
        }
        std::vector<uint16_t> tmp(static_cast<size_t>(n_pos) * static_cast<size_t>(D));
        st.read_tensor(pe, tmp.data());
        pos_table_f32_.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) pos_table_f32_[i] = mcpo_vis_bf16_to_f32(tmp[i]);
    }

    layers_.resize(static_cast<size_t>(cfg_.vision.num_hidden_layers));
    for (int i = 0; i < cfg_.vision.num_hidden_layers; ++i) {
        const std::string p = "vpm.encoder.layers." + std::to_string(i) + ".";
        auto& lw = layers_[static_cast<size_t>(i)];
        lw.ln1_w = upload_bf16_canonical(st, manifest, p + "layer_norm1.weight");
        lw.ln1_b = upload_bf16_canonical(st, manifest, p + "layer_norm1.bias");
        lw.qkv_w = upload_qkv_stacked(st, manifest,
                                      p + "self_attn.q_proj.weight",
                                      p + "self_attn.k_proj.weight",
                                      p + "self_attn.v_proj.weight");
        lw.qkv_b = upload_qkv_stacked(st, manifest,
                                      p + "self_attn.q_proj.bias",
                                      p + "self_attn.k_proj.bias",
                                      p + "self_attn.v_proj.bias");
        lw.out_w = upload_bf16_canonical(st, manifest, p + "self_attn.out_proj.weight");
        lw.out_b = upload_bf16_canonical(st, manifest, p + "self_attn.out_proj.bias");
        lw.ln2_w = upload_bf16_canonical(st, manifest, p + "layer_norm2.weight");
        lw.ln2_b = upload_bf16_canonical(st, manifest, p + "layer_norm2.bias");
        lw.fc1_w = upload_bf16_canonical(st, manifest, p + "mlp.fc1.weight");
        lw.fc1_b = upload_bf16_canonical(st, manifest, p + "mlp.fc1.bias");
        lw.fc2_w = upload_bf16_canonical(st, manifest, p + "mlp.fc2.weight");
        lw.fc2_b = upload_bf16_canonical(st, manifest, p + "mlp.fc2.bias");
    }

    // Layer-6 vit_merger (canonical vpm.vit_merger.* remapped transparently from W4 vit_merger.*)
    merger_.ln1_w = upload_bf16_canonical(st, manifest, "vpm.vit_merger.layer_norm1.weight");
    merger_.ln1_b = upload_bf16_canonical(st, manifest, "vpm.vit_merger.layer_norm1.bias");
    merger_.qkv_w = upload_qkv_stacked(st, manifest,
                                       "vpm.vit_merger.self_attn.q_proj.weight",
                                       "vpm.vit_merger.self_attn.k_proj.weight",
                                       "vpm.vit_merger.self_attn.v_proj.weight");
    merger_.qkv_b = upload_qkv_stacked(st, manifest,
                                       "vpm.vit_merger.self_attn.q_proj.bias",
                                       "vpm.vit_merger.self_attn.k_proj.bias",
                                       "vpm.vit_merger.self_attn.v_proj.bias");
    merger_.out_w      = upload_bf16_canonical(st, manifest, "vpm.vit_merger.self_attn.out_proj.weight");
    merger_.out_b      = upload_bf16_canonical(st, manifest, "vpm.vit_merger.self_attn.out_proj.bias");
    merger_.pre_norm_w = upload_bf16_canonical(st, manifest, "vpm.vit_merger.pre_norm.weight");
    merger_.pre_norm_b = upload_bf16_canonical(st, manifest, "vpm.vit_merger.pre_norm.bias");
    merger_.linear1_w  = upload_bf16_canonical(st, manifest, "vpm.vit_merger.linear_1.weight");
    merger_.linear1_b  = upload_bf16_canonical(st, manifest, "vpm.vit_merger.linear_1.bias");
    merger_.linear2_w  = upload_bf16_canonical(st, manifest, "vpm.vit_merger.linear_2.weight");
    merger_.linear2_b  = upload_bf16_canonical(st, manifest, "vpm.vit_merger.linear_2.bias");

    d_post_ln_w_ = upload_bf16_canonical(st, manifest, "vpm.post_layernorm.weight");
    d_post_ln_b_ = upload_bf16_canonical(st, manifest, "vpm.post_layernorm.bias");

    // Final 2x2 Resampler MLP (canonical resampler.mlp.0.{pre_norm,linear_1,linear_2}.*)
    resampler_.pre_norm_w = upload_bf16_canonical(st, manifest, "resampler.mlp.0.pre_norm.weight");
    resampler_.pre_norm_b = upload_bf16_canonical(st, manifest, "resampler.mlp.0.pre_norm.bias");
    resampler_.linear1_w  = upload_bf16_canonical(st, manifest, "resampler.mlp.0.linear_1.weight");
    resampler_.linear1_b  = upload_bf16_canonical(st, manifest, "resampler.mlp.0.linear_1.bias");
    resampler_.linear2_w  = upload_bf16_canonical(st, manifest, "resampler.mlp.0.linear_2.weight");
    resampler_.linear2_b  = upload_bf16_canonical(st, manifest, "resampler.mlp.0.linear_2.bias");
}

MiniCPMO55VisionEncoder::~MiniCPMO55VisionEncoder() {
    for (auto it = scratch_allocs_.rbegin(); it != scratch_allocs_.rend(); ++it) {
        l0_.free_device(it->first, it->second);
    }
    for (auto it = dev_allocs_.rbegin(); it != dev_allocs_.rend(); ++it) {
        l0_.free_device(it->first, it->second);
    }
}

void MiniCPMO55VisionEncoder::ensure_scratch(int max_n0) {
    if (max_n0 <= scratch_cap_n0_) return;
    l0_.sync();
    for (auto it = scratch_allocs_.rbegin(); it != scratch_allocs_.rend(); ++it) {
        l0_.free_device(it->first, it->second);
        vram_bytes_ -= it->second;
    }
    scratch_allocs_.clear();

    const int n0 = max_n0;
    const int padded_n0 = ((n0 + 63) / 64) * 64;
    const int n1 = std::max(1, n0 / 4);
    const int n_tok = std::max(1, n0 / 16);
    const int D = cfg_.vision.hidden_size;      // 1152
    const int I = cfg_.vision.intermediate_size; // 4304
    const int H_llm = cfg_.hidden_size;          // 2048

    auto mk = [&](size_t elems) -> void* {
        const size_t bytes = std::max<size_t>(elems * sizeof(uint16_t), 256u);
        void* p = l0_.alloc_device(bytes);
        scratch_allocs_.push_back({p, bytes});
        vram_bytes_ += bytes;
        return p;
    };
    d_patches_      = mk(static_cast<size_t>(n0) * kPatchInPad);
    d_pos_          = mk(static_cast<size_t>(n0) * D);
    d_hidden_       = mk(static_cast<size_t>(n0) * D);
    d_norm_         = mk(static_cast<size_t>(n0) * D);
    d_qkv_          = mk(static_cast<size_t>(n0) * 3u * D);
    d_q_            = mk(static_cast<size_t>(cfg_.vision.num_attention_heads) * padded_n0 * 96u);
    d_k_            = mk(static_cast<size_t>(cfg_.vision.num_attention_heads) * padded_n0 * 96u);
    d_v_            = mk(static_cast<size_t>(cfg_.vision.num_attention_heads) * padded_n0 * 96u);
    d_attn_out_     = mk(static_cast<size_t>(n0) * D);
    d_mlp_          = mk(static_cast<size_t>(n0) * I);
    d_merged4_      = mk(static_cast<size_t>(n1) * 4u * D);
    d_merged4_norm_ = mk(static_cast<size_t>(n1) * 4u * D);
    d_vm_mid_       = mk(static_cast<size_t>(n1) * 17216u);
    d_res_mid_      = mk(static_cast<size_t>(n_tok) * 4u * D);
    d_out_embeds_   = mk(static_cast<size_t>(n_tok) * H_llm);
    scratch_cap_n0_ = n0;
}

void MiniCPMO55VisionEncoder::launch_gemm(void* A, void* W, void* bias, void* Y,
                                          int M, int N, int K, int epilogue) {
    if (M >= 32 && (K & 15) == 0) {
        l0_.launch(k_gemm_2d_,
                   static_cast<uint32_t>((N + 127) / 128),
                   static_cast<uint32_t>((M + 127) / 128), 1u,
                   128u, 1u, 1u,
                   A, W, bias, Y, M, N, K, epilogue);
    } else {
        l0_.launch(k_gemm_,
                   static_cast<uint32_t>((N + 63) / 64),
                   static_cast<uint32_t>((M + 63) / 64), 1u,
                   128u, 1u, 1u,
                   A, W, bias, Y, M, N, K, epilogue);
    }
}

void MiniCPMO55VisionEncoder::run_siglip_layer(const SigLipLayer& lw, int N, int padded_n) {
    const int D = cfg_.vision.hidden_size;       // 1152
    const int I = cfg_.vision.intermediate_size; // 4304
    const int heads = cfg_.vision.num_attention_heads; // 16
    const float eps = cfg_.vision.layer_norm_eps;

    l0_.launch(k_layernorm_, static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u,
               d_hidden_, lw.ln1_w, lw.ln1_b, d_norm_, N, D, eps);
    launch_gemm(d_norm_, lw.qkv_w, lw.qkv_b, d_qkv_, N, 3 * D, D, 0);
    l0_.launch(k_qkv_pack_, static_cast<uint32_t>(heads), static_cast<uint32_t>(padded_n), 1u,
               96u, 1u, 1u,
               d_qkv_, d_q_, d_k_, d_v_, N, padded_n, heads);
    l0_.launch(k_sdpa_, static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>(heads), 1u,
               128u, 1u, 1u,
               d_q_, d_k_, d_v_, d_attn_out_, N, padded_n, heads);
    launch_gemm(d_attn_out_, lw.out_w, lw.out_b, d_hidden_, N, D, D, 3);

    l0_.launch(k_layernorm_, static_cast<uint32_t>(N), 1u, 1u, 256u, 1u, 1u,
               d_hidden_, lw.ln2_w, lw.ln2_b, d_norm_, N, D, eps);
    launch_gemm(d_norm_, lw.fc1_w, lw.fc1_b, d_mlp_, N, I, D, 1);
    launch_gemm(d_mlp_, lw.fc2_w, lw.fc2_b, d_hidden_, N, D, I, 3);
}

MiniCPMO55EncodedImage MiniCPMO55VisionEncoder::encode_rgb(const uint8_t* rgb,
                                                           int width, int height,
                                                           int max_pixels) {
    if (!rgb || width <= 0 || height <= 0) {
        throw std::runtime_error("MiniCPMO55VisionEncoder::encode_rgb: invalid image dimensions");
    }
    const int scale_res = (max_pixels > 0)
                              ? static_cast<int>(std::llround(std::sqrt(static_cast<double>(max_pixels))))
                              : cfg_.vision.scale_resolution;
    const auto grid = compute_minicpmo55_vision_grid(width, height, scale_res,
                                                     cfg_.vision.patch_size, cfg_.vision.downsample_16x);
    const int hp = grid.patch_h;
    const int wp = grid.patch_w;
    const int n0 = hp * wp;
    const int n1 = (hp / 2) * (wp / 2);
    const int n_tok = grid.num_vision_rows();
    const int dw = grid.resized_w;
    const int dh = grid.resized_h;
    const int D = cfg_.vision.hidden_size; // 1152

    ensure_scratch(n0);

    std::vector<float> resized;
    resize_rgb_bilinear(rgb, width, height, dw, dh, resized);

    // Pack [hp, wp, 3, 14, 14] into [n0, 592] BF16 (channel-first per patch matches Conv2d[1152,3,14,14])
    std::vector<uint16_t> patches_bf16(static_cast<size_t>(n0) * kPatchInPad, 0);
    const int ps = cfg_.vision.patch_size;
    for (int py = 0; py < hp; ++py) {
        for (int px = 0; px < wp; ++px) {
            uint16_t* dst = patches_bf16.data() +
                            (static_cast<size_t>(py) * static_cast<size_t>(wp) + static_cast<size_t>(px)) * kPatchInPad;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < ps; ++dy) {
                    const int iy = py * ps + dy;
                    for (int dx = 0; dx < ps; ++dx) {
                        const int ix = px * ps + dx;
                        const float v = resized[(static_cast<size_t>(iy) * static_cast<size_t>(dw) + static_cast<size_t>(ix)) * 3u + static_cast<size_t>(c)];
                        dst[(c * ps + dy) * ps + dx] = f32_to_bf16_rn(v);
                    }
                }
            }
        }
    }

    std::vector<uint16_t> pos_bf16;
    lookup_pos_2d_nearest_bf16(pos_table_f32_, pos_side_, D, hp, wp, pos_bf16);

    MiniCPMO55EncodedImage result;
    result.grid_h = grid.out_h;
    result.grid_w = grid.out_w;
    result.num_tokens = n_tok;
    result.embeds_bf16.resize(static_cast<size_t>(n_tok) * static_cast<size_t>(cfg_.hidden_size));

    {
        L0Runtime::DmaUnwindGuard guard(l0_);
        l0_.h2d(d_patches_, patches_bf16.data(), patches_bf16.size() * sizeof(uint16_t));
        l0_.h2d(d_pos_, pos_bf16.data(), pos_bf16.size() * sizeof(uint16_t));
        l0_.sync();

        // 1. Patch embedding + 2D learned position embedding
        launch_gemm(d_patches_, d_patch_w_, d_patch_b_, d_hidden_, n0, D, kPatchInPad, 0);
        l0_.launch(k_res_add_, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(n0), 1u,
                   256u, 1u, 1u, d_hidden_, d_pos_, D);

        const int padded_n0 = ((n0 + 63) / 64) * 64;
        // MiniCPM-o 5.5 insert_layer_id=6 is 0-based (runs layers 0..6, then vit_merger, then 7..26).
        const int insert_idx = std::clamp(cfg_.vision.merge_after_layer + 1, 1, cfg_.vision.num_hidden_layers);
        for (int i = 0; i < insert_idx; ++i) {
            run_siglip_layer(layers_[static_cast<size_t>(i)], n0, padded_n0);
        }

        // 2. Layer-6 vit_merger: 2x2 window self-attention + 2x2 concat & mean residual + MLP downsample
        l0_.launch(k_layernorm_, static_cast<uint32_t>(n0), 1u, 1u, 256u, 1u, 1u,
                   d_hidden_, merger_.ln1_w, merger_.ln1_b, d_norm_, n0, D, cfg_.vision.layer_norm_eps);
        launch_gemm(d_norm_, merger_.qkv_w, merger_.qkv_b, d_qkv_, n0, 3 * D, D, 0);
        l0_.launch(k_win2x2_attn_, static_cast<uint32_t>(n1),
                   static_cast<uint32_t>(cfg_.vision.num_attention_heads), 1u,
                   16u, 1u, 1u,
                   d_qkv_, d_attn_out_, hp, wp, cfg_.vision.num_attention_heads);
        launch_gemm(d_attn_out_, merger_.out_w, merger_.out_b, d_hidden_, n0, D, D, 3);
        l0_.launch(k_concat_2x2_, static_cast<uint32_t>((4 * D + 255) / 256), static_cast<uint32_t>(n1), 1u,
                   256u, 1u, 1u,
                   d_hidden_, d_merged4_, d_attn_out_, hp, wp, D, 1);
        l0_.launch(k_layernorm_, static_cast<uint32_t>(n1), 1u, 1u, 256u, 1u, 1u,
                   d_merged4_, merger_.pre_norm_w, merger_.pre_norm_b, d_merged4_norm_,
                   n1, 4 * D, cfg_.vision.layer_norm_eps);
        launch_gemm(d_merged4_norm_, merger_.linear1_w, merger_.linear1_b, d_vm_mid_, n1, 17216, 4 * D, 1);
        launch_gemm(d_vm_mid_, merger_.linear2_w, merger_.linear2_b, d_hidden_, n1, D, 17216, 0);
        l0_.launch(k_res_add_, static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(n1), 1u,
                   256u, 1u, 1u, d_hidden_, d_attn_out_, D);

        // 3. Remaining SigLIP2 layers (7..26) at 4x reduced token count
        const int padded_n1 = ((n1 + 63) / 64) * 64;
        for (int i = insert_idx; i < cfg_.vision.num_hidden_layers; ++i) {
            run_siglip_layer(layers_[static_cast<size_t>(i)], n1, padded_n1);
        }

        // 4. post_layernorm + final 2x2 Resampler MLP -> [n_tok, 2048]
        l0_.launch(k_layernorm_, static_cast<uint32_t>(n1), 1u, 1u, 256u, 1u, 1u,
                   d_hidden_, d_post_ln_w_, d_post_ln_b_, d_norm_, n1, D, cfg_.vision.layer_norm_eps);
        l0_.launch(k_concat_2x2_, static_cast<uint32_t>((4 * D + 255) / 256), static_cast<uint32_t>(n_tok), 1u,
                   256u, 1u, 1u,
                   d_norm_, d_merged4_, d_attn_out_, hp / 2, wp / 2, D, 0);
        l0_.launch(k_layernorm_, static_cast<uint32_t>(n_tok), 1u, 1u, 256u, 1u, 1u,
                   d_merged4_, resampler_.pre_norm_w, resampler_.pre_norm_b, d_merged4_norm_,
                   n_tok, 4 * D, cfg_.vision.layer_norm_eps);
        launch_gemm(d_merged4_norm_, resampler_.linear1_w, resampler_.linear1_b, d_res_mid_,
                    n_tok, 4 * D, 4 * D, 2);
        launch_gemm(d_res_mid_, resampler_.linear2_w, resampler_.linear2_b, d_out_embeds_,
                    n_tok, cfg_.hidden_size, 4 * D, 0);

        l0_.d2h(result.embeds_bf16.data(), d_out_embeds_,
                result.embeds_bf16.size() * sizeof(uint16_t));
        l0_.sync();
    }
    return result;
}

MiniCPMO55EncodedImage MiniCPMO55VisionEncoder::encode_image_bytes(const uint8_t* bytes,
                                                                   size_t len,
                                                                   int max_pixels) {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    std::string err;
    if (!xe2::vision::decode_image_rgb(bytes, len, w, h, rgb, err)) {
        throw std::runtime_error("MiniCPMO55VisionEncoder: image decode failed: " + err);
    }
    return encode_rgb(rgb.data(), w, h, max_pixels);
}

} // namespace xe2
