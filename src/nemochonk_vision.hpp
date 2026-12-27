// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Mistral 5 / NemoChonk Pixtral vision encoder (Nano 95B-A7B: 30-layer ViT, D=2048, 2x2 patch merger,
// GELU-tanh adapter to the 3072-wide text embedding). Embeddings replace the prompt's [IMG] positions via
// NemoChonkPipeline::set_embed_overrides; [IMG_BREAK]/[IMG_END] keep their token embeddings.
//
// Weight residency (--vision-residency):
//   ram (default): stage one layer at a time from pinned memory. Nano EXL3
//       towers with 6-bit projections keep those projections packed and
//       prefetch the next layer on the copy engine when available.
//   vram: keep layers resident, expanded to BF16 by default.
// XE_NC_VISION_EXL3=0/1 selects expanded/packed storage for eligible towers.
// Both use the same BF16 GEMM. XE_NC_VISION_SYNC=1 disables prefetch.

#include "nemochonk_vision_cpu.hpp"
#include "qwen4_image_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xe2 {

class L0Runtime;

struct NcImageEmbeds {
    int cols = 0, rows = 0;
    Qwen4ImageCache::Embeddings embeds_bf16; // [rows * cols, text_dim]
};

class NemoChonkVisionEncoder {
public:
    // Consolidated or HF EXL3 configuration with a matching patch convolution.
    static bool has_vision_weights(const std::string& model_dir);
    // Validate the embedded tower before reserving VRAM. No weight conversion or GPU allocation.
    // Throws for invalid weights. Returns whether to reserve a packed tower.
    static bool validate_exl3(const std::string& model_dir, const NcVisionConfig& cfg, bool resident);
    // The optional nemochonk_vision kernel module (AOT .bin or portable .spv) is in kernel_dir.
    static bool kernels_present(const std::string& kernel_dir);
    // VRAM this encoder needs at peak (resident weights + arena + the largest image's scratch), for the
    // engine's expert-slot auto-sizing reserve.
    static uint64_t planned_vram_bytes(const NcVisionConfig& cfg, bool resident_weights, bool packed);

    NemoChonkVisionEncoder(L0Runtime& rt, const std::string& kernel_dir, const std::string& model_dir,
                           bool resident_weights, size_t cache_bytes = Qwen4ImageCache::default_capacity_bytes);
    ~NemoChonkVisionEncoder();
    NemoChonkVisionEncoder(const NemoChonkVisionEncoder&) = delete;
    NemoChonkVisionEncoder& operator=(const NemoChonkVisionEncoder&) = delete;

    // Header-only probe. grid_h / grid_w are patch rows / cols (2x the token grid); num_tokens = [IMG] count.
    bool probe_image(const uint8_t* bytes, size_t len, int& grid_h, int& grid_w, int& num_tokens,
                     std::string& err) const;
    NcImageEmbeds encode_image(const uint8_t* bytes, size_t len);

    Qwen4ImageCache::Stats image_cache_stats() const;
    const NcVisionConfig& config() const;
    bool resident_weights() const;
    bool packed_weights() const;
    bool async_prefetch() const;
    uint64_t host_weight_bytes() const;
    uint64_t device_weight_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace xe2
