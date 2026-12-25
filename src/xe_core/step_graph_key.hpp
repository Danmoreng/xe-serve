// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Canonical step-graph cache key and cache-line-aligned device sampler parameter/output packets.
//
// Designed for recorded Level-Zero command-list replay: engines upload a 64-byte XeSamplerParamsDev
// packet into a fixed staging slot and read back a 64-byte XeSamplerOutDev packet per row instead of
// rebuilding command lists or stalling on full-vocabulary logits D2H transfers.

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace xe2::core {

enum class XeSampleMode : uint8_t {
    RawLogits     = 0,  // Legacy fallback: engine reads full vocab or top-K buffer directly
    GreedyArgmax  = 1,  // In-graph argmax -> 64 B XeSamplerOutDev
    TopKTopP      = 2,  // In-graph top-K + softmax mass + GPU top-64 draw -> 64 B XeSamplerOutDev
    CoupledGumbel = 3,  // In-graph deterministic Coupled Gumbel-Max argmax -> 64 B XeSamplerOutDev
    VerifyTopK    = 4,  // Multi-row (M >= 2) in-graph top-K + per-row softmax mass
};

struct XeStepGraphKey {
    uint64_t kv_epoch = 0;
    uint32_t rows = 1;
    uint32_t decode_len_bucket = 0;
    uint32_t kv_block_count = 0;
    uint32_t mask_bucket = 0;
    uint32_t reserved = 0;
    uint8_t sample_mode = static_cast<uint8_t>(XeSampleMode::GreedyArgmax);
    uint8_t top_k_bucket = 0;
    uint8_t staging_slot = 0;
    uint8_t flags = 0;

    bool operator==(const XeStepGraphKey&) const noexcept = default;

    uint64_t hash() const noexcept {
        auto mix = [](uint64_t x) noexcept -> uint64_t {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        uint64_t h = mix((static_cast<uint64_t>(rows) << 32) | decode_len_bucket);
        h = mix(h ^ ((static_cast<uint64_t>(kv_block_count) << 32) | mask_bucket));
        const uint64_t packed = static_cast<uint64_t>(sample_mode) |
                                (static_cast<uint64_t>(top_k_bucket) << 8) |
                                (static_cast<uint64_t>(staging_slot) << 16) |
                                (static_cast<uint64_t>(flags) << 24) |
                                (static_cast<uint64_t>(reserved) << 32);
        h = mix(h ^ packed);
        return mix(h ^ kv_epoch);
    }
};
static_assert(sizeof(XeStepGraphKey) == 32, "XeStepGraphKey must remain 32 bytes with zero padding");
static_assert(std::has_unique_object_representations_v<XeStepGraphKey>,
              "XeStepGraphKey must satisfy StepGraphCache unique object representation contract");

struct XeStepGraphKeyHash {
    size_t operator()(const XeStepGraphKey& k) const noexcept {
        return static_cast<size_t>(k.hash());
    }
};

// Fixed 64-byte device-side sampler parameter packet (matches OpenCL kernel arguments).
struct alignas(64) XeSamplerParamsDev {
    uint64_t gumbel_key = 0;
    uint64_t step_pos = 0;
    float inv_temperature = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int32_t top_k = 64;
    int32_t vocab = 0;
    int32_t rows = 1;
    uint32_t sample_mode = static_cast<uint32_t>(XeSampleMode::GreedyArgmax);
    uint32_t draw_seed_lo = 0;
    uint32_t draw_seed_hi = 0;
    uint32_t reserved[3]{};
};
static_assert(sizeof(XeSamplerParamsDev) == 64, "XeSamplerParamsDev must remain 64 bytes");

// Fixed 64-byte per-row device->host sampler output packet.
struct alignas(64) XeSamplerOutDev {
    int32_t token_id = 0;
    float token_logit = 0.0f;
    float row_max = 0.0f;
    float total_mass = 0.0f;
    float accepted_prob = 0.0f;
    uint32_t flags = 0;
    uint32_t reserved[10]{};
};
static_assert(sizeof(XeSamplerOutDev) == 64, "XeSamplerOutDev must remain 64 bytes");

inline constexpr uint32_t kXeSampleOutFlagFallbackCpu = 1u << 0;
inline constexpr uint32_t kXeSampleOutFlagNonFinite   = 1u << 1;

}  // namespace xe2::core
