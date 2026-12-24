// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

#include "qwen4_image_cache.hpp"
#include "qwen4_vision_residency.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

class L0Runtime;

struct MuseGlimmerImageInput {
    int grid_h = 0;
    int grid_w = 0;
    int num_tokens = 0; // (grid_h / 2) * (grid_w / 2)
    uint64_t content_hash = 0;
    std::vector<uint16_t> embeds_bf16; // [num_tokens * out_hidden_size] BF16 (6656)
};

struct MuseGlimmerVisionContext {
    struct Span {
        int prompt_pos = 0;            // starting token index of <|patch|> run in prompt_ids
        int num_tokens = 0;            // == embeds_bf16.size() / hidden_size
        const uint16_t* embeds_bf16 = nullptr;
    };
    std::vector<Span> spans;
    bool active() const { return !spans.empty(); }
};

namespace muse_vision {
// Pure CPU reference & preprocessing helpers (tested in test_muse_glimmer_vision_cpu.cpp without L0)
inline std::pair<int, int> smart_resize(int height, int width, int factor = 28, int max_tokens = 4096);
inline void resize_rgb_lanczos3(const uint8_t* src, int src_w, int src_h, int dst_w, int dst_h,
                                std::vector<float>& dst_rgb_01);
inline void patchify_rgb_bf16(const float* rgb_01, int target_h, int target_w, int patch_size, int temporal_patch_size,
                              int pad_k_to, std::vector<uint16_t>& out_patches_bf16);
inline void build_bilinear_pos_weights(int grid_h, int grid_w, int side,
                                       std::vector<int32_t>& idx4, std::vector<float>& w4);
inline void build_window_index(int grid_h, int grid_w, int window_patches,
                               std::vector<int32_t>& window_index, std::vector<int32_t>& reverse_index,
                               std::vector<int32_t>& cu_window_seqlens);
inline void build_vision_rope_cos_sin(int grid_h, int grid_w, const std::vector<int32_t>& window_index,
                                      int head_dim, float rope_theta,
                                      std::vector<float>& cos_out, std::vector<float>& sin_out);
} // namespace muse_vision

struct MusePreparedImage {
    int grid_h = 0, grid_w = 0, num_tokens = 0;
    Sha256Digest digest{};
    Qwen4ImageCache::Embeddings cached;
    std::vector<uint16_t> patches;
};

class MuseGlimmerVisionEncoder {
public:
    static bool has_vision_weights(const std::string& model_dir);

    MuseGlimmerVisionEncoder(L0Runtime& rt, const std::string& kernel_dir, const std::string& model_dir,
                              size_t cache_bytes = Qwen4ImageCache::default_capacity_bytes,
                              VisionWeightResidency residency = VisionWeightResidency::Auto);
    ~MuseGlimmerVisionEncoder();
    MuseGlimmerVisionEncoder(const MuseGlimmerVisionEncoder&) = delete;
    MuseGlimmerVisionEncoder& operator=(const MuseGlimmerVisionEncoder&) = delete;

    bool probe_image(const uint8_t* bytes, size_t len, int& grid_h, int& grid_w, int& num_tokens,
                     std::string& err) const;
    // CPU-only, safe before queue admission. Only the GPU owner calls encode_prepared.
    MusePreparedImage prepare_image(const uint8_t* bytes, size_t len) const;
    Qwen4ImageCache::Embeddings encode_prepared(const MusePreparedImage& image);
    Qwen4ImageCache::Stats image_cache_stats() const;
    MuseGlimmerImageInput encode_image(const uint8_t* bytes, size_t len);
    MuseGlimmerImageInput encode_image_file(const std::string& path);

    size_t weight_vram_bytes() const;
    size_t weight_host_bytes() const; // pinned host RAM (residency ram)
    int out_hidden_size() const;
    int image_token_id() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace xe2

#include "muse_glimmer_vision_cpu.hpp"
