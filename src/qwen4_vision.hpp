// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Native Qwen4 Vision Encoder (qwen4_moe_vision: 27L ViT + 2x2 Spatial Merger)
// and Interleaved 3D M-RoPE Position Planner for xe-serve.
//
// Qwen4VisionConfig and the weight-residency planner (--vision-residency) live in qwen4_vision_residency.hpp,
// which needs no Level Zero headers.

#include "l0_runtime.hpp"
#include "qwen4_image_cache.hpp"
#include "qwen4_vision_residency.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xe2 {

struct Qwen4MRoPEPlan {
    std::vector<int32_t> pos_t;
    std::vector<int32_t> pos_h;
    std::vector<int32_t> pos_w;
    int32_t mrope_delta = 0;
};

// Pixel layout for zero-decode raw frame ingestion (RGB24 / RGBX32 / BGRX32).
enum class RawPixelFormat : int {
    Rgb24  = 0, // 3 bytes/pixel: R, G, B
    Rgbx32 = 1, // 4 bytes/pixel: R, G, B, X/A
    Bgrx32 = 2, // 4 bytes/pixel: B, G, R, X/A (Wayland/X11/DRM capture native)
};

inline int raw_pixel_bytes(RawPixelFormat fmt) noexcept {
    return fmt == RawPixelFormat::Rgb24 ? 3 : 4;
}

// Per-stage timing breakdown for one Qwen4 visual encode (milliseconds).
struct Qwen4VisionTiming {
    double decode_img_ms = 0.0;
    double resize_ms = 0.0;
    double patchify_ms = 0.0;
    double diff_ms = 0.0;
    double vit_ms = 0.0;
    double total_ms = 0.0;
    int grid_h = 0;
    int grid_w = 0;
    int num_tokens = 0;
    int dirty_tokens = 0;
    bool cache_hit = false;
    bool gpu_patchify = false;
    bool sparse_vit = false;

    void accumulate(const Qwen4VisionTiming& o) noexcept {
        decode_img_ms += o.decode_img_ms;
        resize_ms += o.resize_ms;
        patchify_ms += o.patchify_ms;
        diff_ms += o.diff_ms;
        vit_ms += o.vit_ms;
        total_ms += o.total_ms;
        num_tokens += o.num_tokens;
        dirty_tokens += o.dirty_tokens;
        grid_h = o.grid_h;
        grid_w = o.grid_w;
        cache_hit = cache_hit && o.cache_hit;
        gpu_patchify = gpu_patchify || o.gpu_patchify;
        sparse_vit = sparse_vit || o.sparse_vit;
    }
};

// One encoded image ready to scatter into a Qwen4 prompt.
struct Qwen4ImageInput {
    int grid_h = 0;
    int grid_w = 0;
    int num_tokens = 0; // (grid_h / 2) * (grid_w / 2)
    uint64_t content_hash = 0;
    std::vector<uint16_t> embeds_bf16; // [num_tokens * 2048] BF16
};

// Prompt-level multimodal attachment passed into Qwen4Engine / Qwen4TPGroup.
struct Qwen4VisionContext {
    struct RotaryTail {
        int pos = -1;
        std::array<int, 3> coords{};

        std::array<int, 3> position(int logical, int delta) const {
            const int shifted = logical + delta;
            return logical == pos ? coords : std::array<int, 3>{shifted, shifted, shifted};
        }
    };

    // One entry per image occurrence in prompt_ids:
    // prompt_pos is the starting token index of the <|image_pad|> run,
    // num_tokens == embeds_bf16.size() / 2048.
    struct Span {
        int prompt_pos = 0;
        int num_tokens = 0;
        const uint16_t* embeds_bf16 = nullptr;
    };
    std::vector<Span> spans;
    std::vector<int32_t> pos_t; // [prompt_len]
    std::vector<int32_t> pos_h; // [prompt_len]
    std::vector<int32_t> pos_w; // [prompt_len]
    int32_t mrope_delta = 0;
    RotaryTail rotary_tail;

    bool active() const { return !spans.empty() || !pos_t.empty() || mrope_delta != 0 || rotary_tail.pos >= 0; }

    std::array<int, 3> rotary_position(int pos) const {
        if (pos >= 0 && pos < static_cast<int>(pos_t.size()))
            return {pos_t[pos], pos_h[pos], pos_w[pos]};
        return rotary_tail.position(pos, mrope_delta);
    }

    RotaryTail decode_tail() const {
        const int end = static_cast<int>(pos_t.size());
        if ((end & 3) == 0) return rotary_tail;
        const int start = end & ~3;
        return {start, rotary_position(start)};
    }
};

namespace vision {

// Utility BF16 <-> FP32 round-to-nearest-even (matches OpenCL kernels & PyTorch).
uint16_t f32_to_bf16_host(float f);
float bf16_to_f32_host(uint16_t b);

inline uint64_t hash_bytes_fnv1a64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool decode_base64(std::string_view b64, std::vector<uint8_t>& out, std::string& err) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((b64.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    int pad = 0;
    for (size_t i = 0; i < b64.size(); ++i) {
        unsigned char c = (unsigned char)b64[i];
        int8_t v = kDec[c];
        if (v == -2) continue; // whitespace
        if (v == -3) {         // = padding
            ++pad;
            if (pad > 2) {
                err = "Invalid base64 padding";
                return false;
            }
            continue;
        }
        if (v < 0 || pad > 0) {
            err = "Invalid base64 character";
            return false;
        }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)((acc >> bits) & 0xFFu));
        }
    }
    if (out.empty()) {
        err = "Empty base64 image payload";
        return false;
    }
    return true;
}

inline bool parse_image_data_uri(std::string_view url, std::vector<uint8_t>& out_bytes, std::string& err) {
    // Expect: data:image/<subtype>;base64,<payload> (case-insensitive prefix)
    if (url.size() < 18) {
        err = "Invalid image_url: expected a data:image/...;base64,... URI";
        return false;
    }
    auto lower_prefix = [&](size_t n) {
        std::string s(url.substr(0, n));
        for (char& ch : s) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
        return s;
    };
    if (lower_prefix(11) != "data:image/") {
        err = "Unsupported image_url scheme (only inline data:image/...;base64,... URIs are accepted)";
        return false;
    }
    size_t comma = url.find(',');
    if (comma == std::string::npos) {
        err = "Malformed image data URI (missing comma separator)";
        return false;
    }
    std::string meta = lower_prefix(comma);
    if (meta.find(";base64") == std::string::npos) {
        err = "Unsupported image data URI encoding (only ;base64 is supported)";
        return false;
    }
    return decode_base64(url.substr(comma + 1), out_bytes, err);
}

// Decodes PNG / JPEG / BMP / GIF / TGA / PNM bytes into tightly packed RGB uint8 [H * W * 3].
bool decode_image_rgb(const uint8_t* bytes, size_t len, int& out_w, int& out_h,
                      std::vector<uint8_t>& out_rgb, std::string& err);

// Exact Qwen2VLImageProcessorFast smart_resize (dimensions divisible by factor = patch_size * merge_size).
bool smart_resize(int height, int width, int factor, int min_pixels, int max_pixels,
                  int& out_h, int& out_w, std::string& err);

// Keys bicubic (a=-0.75) RGB resize with antialiasing on downsample (matches torchvision BICUBIC).
void resize_rgb_bicubic(const uint8_t* src, int src_w, int src_h,
                        int dst_w, int dst_h, std::vector<uint8_t>& dst);

// Normalizes RGB ((px/255 - 0.5)/0.5) and packs [grid_h*grid_w, 1536] BF16 patches
// in exact 2x2 spatial-merge block-major order (bh, bw, mh, mw) and (C=3, T=2, py=16, px=16).
void build_vision_patches_bf16(const uint8_t* rgb, int h, int w, const Qwen4VisionConfig& cfg,
                               int& out_grid_h, int& out_grid_w,
                               std::vector<uint16_t>& out_patches_bf16,
                               std::vector<float>* out_patches_f32 = nullptr);

// Computes exact interleaved 3D M-RoPE (T, H, W) positions and mrope_delta matching
// Qwen3_5Model.get_rope_index. Fails closed if image_grids_hw does not match <|image_pad|> runs.
bool compute_mrope_positions(const std::vector<int32_t>& prompt_ids,
                             const std::vector<std::pair<int, int>>& image_grids_hw,
                             Qwen4MRoPEPlan& out_plan,
                             std::string& err,
                             int32_t image_token_id = 248056,
                             int spatial_merge_size = 2);

// Sparse-capable M-RoPE planner: when sparse_tile_ids[img_idx] is non-empty, the corresponding
// <|image_pad|> span has length sparse_tile_ids[img_idx].size() and each token receives its exact
// original 2D (bh, bw) super-patch coordinate while advancing current_pos by max(llm_h, llm_w).
bool compute_mrope_positions_sparse(const std::vector<int32_t>& prompt_ids,
                                    const std::vector<std::pair<int, int>>& image_grids_hw,
                                    const std::vector<std::vector<int32_t>>& sparse_tile_ids,
                                    Qwen4MRoPEPlan& out_plan,
                                    std::string& err,
                                    int32_t image_token_id = 248056,
                                    int spatial_merge_size = 2);

// Resolves vision weights path: returns explicit_vision_path if provided (failing closed if missing),
// else auto-discovers model.visual.* inside model_dir or model_dir/qwen4_vision.safetensors.
std::string discover_vision_weights_path(const std::string& model_dir,
                                         const std::string& explicit_vision_path);

// Opens a vision weights file or directory into a SafetensorsStore.
void open_vision_safetensors(SafetensorsStore& st, const std::string& vision_path);

// Fail-closed validation of all 333 logical model.visual.* tensors and shapes.
// Accepts native BF16, F16/F32 dense weights, and EXL3 mul1 trellis linear projections
// (including 128-padded MLP intermediate dims and split attn.{q,k,v}_proj fallback).
bool validate_vision_safetensors(const SafetensorsStore& st, const Qwen4VisionConfig& cfg, std::string& err);

// Returns the logical BF16 byte size of a named model.visual.* tensor for `cfg` (0 if unknown).
size_t vision_tensor_bf16_bytes(const Qwen4VisionConfig& cfg, const std::string& name);

// Materializes a validated model.visual.* tensor into `dst[0..expected_elems-1]` as BF16
// (copying native BF16, converting F16/F32 RTNE, or unpacking EXL3 mul1 trellis + cropping
// 128-aligned padding). Sets `*out_converted = true` when any conversion/unpack ran.
void materialize_vision_tensor_bf16(const SafetensorsStore& st,
                                    const Qwen4VisionConfig& cfg,
                                    const std::string& name,
                                    uint16_t* dst,
                                    size_t expected_elems,
                                    bool* out_converted = nullptr);

} // namespace vision

class Qwen4VisionEncoder {
public:
    Qwen4VisionConfig cfg_;

    // residency vram: every weight is uploaded once and stays in VRAM for the lifetime of the encoder.
    // residency ram (Issue #81): the weights live in one pinned host-RAM buffer and an encode copies one group at a
    // time (stem, block, merger) into a VRAM arena that is freed when the encode ends.
    Qwen4VisionEncoder(L0Runtime& l0,
                       const std::string& kernel_dir,
                       const std::string& vision_path,
                       const std::string& model_dir = "",
                       VisionWeightResidency residency = VisionWeightResidency::Device,
                       size_t image_cache_bytes = Qwen4ImageCache::default_capacity_bytes);
    ~Qwen4VisionEncoder();

    Qwen4VisionEncoder(const Qwen4VisionEncoder&) = delete;
    Qwen4VisionEncoder& operator=(const Qwen4VisionEncoder&) = delete;

    Qwen4ImageCache::Stats image_cache_stats() const { return image_cache_.stats(); }
    const Qwen4VisionTiming& last_timing() const noexcept { return last_timing_; }
    VisionWeightResidency residency() const { return residency_; }
    // Bytes of ViT weights held in host RAM (0 under `vram`).
    uint64_t host_weight_bytes() const { return host_weights_ ? (uint64_t)host_layout_.total_bytes : 0; }
    // VRAM that is not weight: scratch under `vram` (kept between encodes); under `ram` also the arena and the RoPE
    // table, all released after an encode. The peak is the high-water mark since construction.
    uint64_t transient_vram_bytes() const { return transient_vram_bytes_; }
    uint64_t transient_vram_peak_bytes() const { return transient_vram_peak_; }

    // Decodes raw image bytes (PNG/JPEG/etc.), smart-resizes, patchifies, runs 27L ViT + merger on GPU.
    bool encode_image(const uint8_t* bytes, size_t len,
                      int& out_grid_h, int& out_grid_w,
                      std::vector<uint16_t>& out_embeds_bf16,
                      std::string& err,
                      Qwen4VisionTiming* out_timing = nullptr);

    // Zero-decode raw pixel frame encode (RGB24 / RGBX32 / BGRX32).
    // When width & height are multiples of patch_size*merge_size (32) and fit [min_pixels, max_pixels],
    // bypasses CPU decode, resize, and patchify completely via GPU vis_rgb_to_patches_bf16.
    bool encode_raw_frame(const uint8_t* pixels, int width, int height, int stride_bytes,
                          RawPixelFormat fmt,
                          int& out_grid_h, int& out_grid_w,
                          std::vector<uint16_t>& out_embeds_bf16,
                          std::string& err,
                          Qwen4VisionTiming* out_timing = nullptr);

    // GPU 32x32 dirty-tile diff between cur_pixels and prev_pixels (both same 32-aligned dims & format).
    // Outputs a byte mask [blocks_h * blocks_w] (1 = dirty, 0 = static) and returns true when GPU path ran.
    bool diff_raw_frames_32x32(const uint8_t* cur_pixels, const uint8_t* prev_pixels,
                               int width, int height, int stride_bytes, RawPixelFormat fmt,
                               int thresh_l1_sum, std::vector<uint8_t>& out_tile_dirty);

    // Sparse ViT encode on a subset of 32x32 super-patch tile IDs (bh * blocks_w + bw) from a 32-aligned raw frame.
    // Runs GPU sparse patchify + 27L ViT + merger on only tile_ids.size()*4 patches while preserving full-frame
    // bilinear pos_embed and 2D axial RoPE coordinates. Returns [tile_ids.size() * out_hidden_size] BF16.
    bool encode_raw_frame_sparse_tiles(const uint8_t* pixels, int width, int height, int stride_bytes,
                                       RawPixelFormat fmt, const std::vector<int32_t>& tile_ids,
                                       std::vector<uint16_t>& out_embeds_bf16,
                                       std::string& err,
                                       Qwen4VisionTiming* out_timing = nullptr);

    bool has_sparse_kernels() const noexcept {
        return k_diff_tiles_ != nullptr && k_rgb_to_sparse_patches_ != nullptr &&
               k_pos_add_sparse_ != nullptr && k_rope_2d_sparse_ != nullptr;
    }

    Qwen4ImageCache::Embeddings prompt_embeddings(
        const Sha256Digest& digest, const uint8_t* bytes, size_t len,
        int grid_h, int grid_w, int tokens, std::string& err,
        Qwen4VisionTiming* out_timing = nullptr);

    // Runs 27L ViT + merger directly on pre-built [grid_h*grid_w, 1536] BF16 patches.
    // Optional debug outputs receive post-pos_embed and post-block0 FP32 activations when non-null.
    void encode_patches(const uint16_t* patches_bf16, int grid_h, int grid_w,
                        std::vector<uint16_t>& out_embeds_bf16,
                        std::vector<float>* dbg_after_pe = nullptr,
                        std::vector<float>* dbg_after_b0 = nullptr);

    // Computes pre-encode smart-resize dimensions & merged token count without running GPU.
    bool probe_image_tokens(const uint8_t* bytes, size_t len,
                            int& out_grid_h, int& out_grid_w, int& out_num_tokens,
                            std::string& err) const;

private:
    Qwen4ImageCache image_cache_;

    struct BlockWeights {
        void* norm1_w = nullptr;
        void* norm1_b = nullptr;
        void* qkv_w   = nullptr;
        void* qkv_b   = nullptr;
        void* proj_w  = nullptr;
        void* proj_b  = nullptr;
        void* norm2_w = nullptr;
        void* norm2_b = nullptr;
        void* fc1_w   = nullptr;
        void* fc1_b   = nullptr;
        void* fc2_w   = nullptr;
        void* fc2_b   = nullptr;
    };

    L0Runtime& l0_;
    ze_module_handle_t mod_vis_ = nullptr;
    ze_kernel_handle_t k_pos_add_ = nullptr;
    ze_kernel_handle_t k_ln_ = nullptr;
    ze_kernel_handle_t k_gemm_ = nullptr;
    ze_kernel_handle_t k_gemm_2d_ = nullptr; // Zero-SLM 128x128 2D-block-read XMX BF16 GEMM
    ze_kernel_handle_t k_rope_2d_ = nullptr;
    ze_kernel_handle_t k_qk_ = nullptr;
    ze_kernel_handle_t k_softmax_ = nullptr;
    ze_kernel_handle_t k_pv_ = nullptr;
    ze_kernel_handle_t k_sdpa_ = nullptr;      // Single-launch fused XMX FlashAttention (64 queries/WG)
    ze_kernel_handle_t k_sdpa_q128_ = nullptr; // Single-launch fused XMX FlashAttention (128 queries/WG, 2x K/V reuse)
    ze_kernel_handle_t k_rgb_to_patches_ = nullptr;
    ze_kernel_handle_t k_diff_tiles_ = nullptr;
    ze_kernel_handle_t k_rgb_to_sparse_patches_ = nullptr;
    ze_kernel_handle_t k_pos_add_sparse_ = nullptr;
    ze_kernel_handle_t k_rope_2d_sparse_ = nullptr;

    // Device weights (~852 MiB total BF16). Under `ram` they point into d_arena_[0/1] for the staged group.
    void* d_patch_w_ = nullptr;
    void* d_patch_b_ = nullptr;
    void* d_pos_emb_ = nullptr;
    std::vector<BlockWeights> blocks_;
    void* d_merger_norm_w_ = nullptr;
    void* d_merger_norm_b_ = nullptr;
    void* d_merger_fc1_w_  = nullptr;
    void* d_merger_fc1_b_  = nullptr;
    void* d_merger_fc2_w_  = nullptr;
    void* d_merger_fc2_b_  = nullptr;
    void* d_inv_freq_      = nullptr; // [18] FP32: persistent under `vram`, per encode under `ram`

    // `ram` residency: one host buffer laid out by vision::plan_host_weights(), streamed via BCS1 double-buffer.
    VisionWeightResidency residency_ = VisionWeightResidency::Device;
    vision::HostWeightLayout host_layout_;
    uint8_t* host_weights_ = nullptr;
    bool host_weights_imported_ = false; // alloc_imported_host() memory, released through free_imported_host()
    bool host_weights_malloc_ = false;   // std::aligned_alloc() buffer for CPU-only vision (0 Level-Zero allocations)
    bool converted_weights_ = false;     // true when any F16/F32/EXL3 vision tensor was converted to BF16 at load
    std::vector<float> inv_freq_;
    void* d_arena_ = nullptr;
    void* d_arena_alt_ = nullptr;        // optional 2nd arena for BCS1/CCS double-buffered overlap under `ram`
    size_t arena_bytes_ = 0;
    size_t arena_alt_bytes_ = 0;
    ze_event_pool_handle_t bcs_ev_pool_ = nullptr;
    ze_event_handle_t ev_copy_done_[2] = {};
    ze_event_handle_t ev_ccs_done_[2] = {};
    size_t scratch_bytes_ = 0;
    uint64_t transient_vram_bytes_ = 0;
    uint64_t transient_vram_peak_ = 0;
    Qwen4VisionTiming last_timing_{};

    // Lazily grown scratch buffers
    int scratch_cap_patches_ = 0;
    void* d_hidden_     = nullptr;
    void* d_norm_       = nullptr;
    void* d_qkv_        = nullptr;
    void* d_q_          = nullptr;
    void* d_k_          = nullptr;
    void* d_v_          = nullptr;
    void* d_mlp_mid_    = nullptr;
    void* d_scores_     = nullptr;
    void* d_probs_      = nullptr;
    void* d_reciprocals_ = nullptr;
    // Reusable GPU staging buffers for raw-frame patchify / 32x32 diff / sparse tile encode
    void*  d_frame_cur_ = nullptr;
    size_t d_frame_cur_bytes_ = 0;
    void*  d_frame_prev_ = nullptr;
    size_t d_frame_prev_bytes_ = 0;
    void*  d_tile_dirty_ = nullptr;
    size_t d_tile_dirty_bytes_ = 0;
    void*  d_tile_ids_ = nullptr;
    size_t d_tile_ids_bytes_ = 0;
    void*  d_patch_coords_ = nullptr;
    size_t d_patch_coords_bytes_ = 0;
    std::vector<void*> weight_allocs_;
    std::vector<void*> scratch_allocs_;

    void* upload_bf16_tensor(const SafetensorsStore& st, const std::string& name,
                             std::vector<uint16_t>& stage_buf, size_t& stage_used);
    void upload_device_weights(const SafetensorsStore& st);
    void load_host_weights(const SafetensorsStore& st);
    void free_host_weights() noexcept;
    bool init_bcs_events();
    void destroy_bcs_events() noexcept;
    void account_transient();
    void ensure_scratch(int n_patches);
    void free_scratch();
    void ensure_frame_buf(void*& ptr, size_t& cap_bytes, size_t need_bytes);
    void free_frame_buffers();
    // `ram` path: the arena(s) and RoPE table of one encode, and the group staging that fills them.
    // upload_inv_freq() serves both residencies.
    void upload_inv_freq();
    void ensure_transient();
    void stage_group(size_t group_offset, size_t group_bytes);
    void release_transient();
    void encode_patches_impl(const uint16_t* patches_bf16, int grid_h, int grid_w,
                             std::vector<uint16_t>& out_embeds_bf16,
                             std::vector<float>* dbg_after_pe, std::vector<float>* dbg_after_b0);
    void encode_d_qkv_impl(int N, int grid_h, int grid_w, void* d_patch_coords,
                           std::vector<uint16_t>& out_embeds_bf16,
                           std::vector<float>* dbg_after_pe, std::vector<float>* dbg_after_b0);
    void encode_patches_cpu(const uint16_t* patches_bf16, int grid_h, int grid_w,
                            std::vector<uint16_t>& out_embeds_bf16,
                            std::vector<float>* dbg_after_pe, std::vector<float>* dbg_after_b0);
    enum class Epilogue { Projection = 0, GeluTanh = 1, GeluErf = 2, Residual = 3 };
    void launch_gemm(void* A, void* W, void* bias, void* Y, int M, int N, int K,
                     Epilogue epilogue = Epilogue::Projection);
};

} // namespace xe2
