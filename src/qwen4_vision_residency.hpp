// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GPU-free residency planner for the Qwen4 vision encoder (qwen4_moe_vision: ViT + 2x2 spatial merger).
//
// --vision-residency auto (default) defers loading small-GPU auto-discovered weights until the first image, then uses
// host-RAM residency; vram uploads the BF16 tensors once and keeps them in VRAM for the process lifetime.
// --vision-residency ram keeps them in one pinned host-RAM buffer and copies one group at a time (stem, one
// transformer block, merger) into a small VRAM arena while an image encodes. No vision weight stays in VRAM between
// images, so the decoder gets those bytes (Issue #81).
//
// Every byte count the runtime depends on is planned here without Level Zero: the host layout, the arena size, the
// scratch one encode allocates, and the VRAM that auto-sizers leave for vision. Qwen4VisionEncoder applies the plan;
// tests/test_qwen4_vision_residency_cpu.cpp checks it against hand-computed values.

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct Qwen4VisionConfig {
    int depth = 27;
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int num_heads = 16;
    int head_dim = 72;
    int in_channels = 3;
    int patch_size = 16;
    int spatial_merge_size = 2;
    int temporal_patch_size = 2;
    int out_hidden_size = 2048;
    int num_position_embeddings = 2304; // 48 x 48
    int pos_grid_side = 48;
    float layernorm_eps = 1e-6f;
    double rope_theta = 10000.0;

    // Preprocessor defaults matching Qwen2VLImageProcessorFast / preprocessor_config.json
    // Default max_pixels safely caps single-image VRAM at ~2048x2048 (4096 merged tokens);
    // override up to 16777216 via XE_VISION_MAX_PIXELS.
    int min_pixels = 65536;          // 256 * 256
    int max_pixels = 2048 * 2048;    // 4194304

    // Qwen4 multimodal special token IDs
    int32_t vision_start_token_id = 248053;
    int32_t vision_end_token_id   = 248054;
    int32_t image_token_id        = 248056;
    int32_t video_token_id        = 248057;
};

// Where the ViT weights live between two images.
enum class VisionWeightResidency { Device, HostRam, Cpu, Auto };

inline const char* vision_residency_name(VisionWeightResidency r) {
    switch (r) {
    case VisionWeightResidency::Device: return "vram";
    case VisionWeightResidency::HostRam: return "ram";
    case VisionWeightResidency::Cpu: return "cpu";
    case VisionWeightResidency::Auto: return "auto";
    }
    return "?";
}

// Accepts exactly "auto", "vram", "ram" or "cpu". Empty, padded, other-case and unknown values fail closed.
inline VisionWeightResidency parse_vision_residency(const std::string& text, const std::string& source) {
    if (text == "auto") return VisionWeightResidency::Auto;
    if (text == "vram") return VisionWeightResidency::Device;
    if (text == "ram") return VisionWeightResidency::HostRam;
    if (text == "cpu") return VisionWeightResidency::Cpu;
    throw std::runtime_error(source + " must be auto, vram, ram or cpu (got '" + text + "')");
}

// What resolve_vision_residency() needs to know about the command line and the checkpoint.
struct VisionResidencyInput {
    bool flag_given = false;            // --vision-residency appeared on the command line or in a --config file
    std::string flag_value;             // its value
    const char* env = nullptr;          // XE_VISION_RESIDENCY; consulted only when the flag is absent
    bool no_vision = false;             // --no-vision
    bool weights_found = false;         // discover_vision_weights_path() returned a path
    bool model_supports_vision = false; // the detected model runs on the Qwen4 engine
    std::string model_type;             // named in the error when the model cannot host vision
};

// Combines the flag, its environment default, --no-vision and the checkpoint. The flag wins over the environment.
// Fails closed on an unknown value, on an explicit flag next to --no-vision, and on an explicit flag the checkpoint
// cannot honour. The environment alone is a default: it is ignored when vision is off or has no weights to load.

// Whether unresolved `auto` uses lazy host-RAM-on-first-image behavior. Auto-discovery on an unknown or larger
// GPU resolves to device residency; an explicit --vision path or --image request keeps the eager device path.
inline bool vision_lazy(VisionWeightResidency r, bool explicit_vision, uint64_t vram) {
    return r == VisionWeightResidency::Auto && !explicit_vision && vram > 0 && vram <= (16ULL << 30);
}

// Invoke `factory` only when work needing an optional object first appears. `ready` wins after the first
// construction, so a text-only session never calls the factory and repeated image sessions construct once.
template <class T, class Factory>
T* lazy_on_demand(T* ready, bool needed, Factory&& factory) {
    if (ready) return ready;
    if (!needed) return nullptr;
    return factory();
}

inline VisionWeightResidency resolve_vision_residency(const VisionResidencyInput& in) {
    // No encoder will be built, so the environment default has nothing to configure.
    if (!in.flag_given && (in.no_vision || !in.model_supports_vision || !in.weights_found)) {
        return VisionWeightResidency::Device;
    }
    std::string value = "auto";
    if (in.flag_given) value = in.flag_value;
    else if (in.env && in.env[0] != '\0') value = in.env;
    const VisionWeightResidency residency =
        parse_vision_residency(value, in.flag_given ? "--vision-residency" : "XE_VISION_RESIDENCY");
    if (in.flag_given && in.no_vision) {
        throw std::runtime_error("--vision-residency cannot combine with --no-vision: it configures the vision encoder");
    }
    if (in.flag_given && !in.model_supports_vision) {
        throw std::runtime_error("--vision-residency needs a Qwen4, NemoChonk or Muse Glimmer vision checkpoint (got model_type=" +
                                 in.model_type + ")");
    }
    if (in.flag_given && !in.weights_found) {
        throw std::runtime_error("--vision-residency needs vision weights: pass --vision <file_or_dir> or keep "
                                 "qwen4_vision.safetensors inside --model");
    }
    return residency;
}

namespace vision {

// Defined in qwen4_vision.cpp: applies the vision_config fields of <dir>/config.json and the XE_VISION_MAX_PIXELS
// clamp to cfg. Declared here so GPU-free planners size an encoder from the same numbers the encoder will use.
void load_vision_config_from_dir(const std::string& dir, Qwen4VisionConfig& cfg);

// The only geometry the vision kernels and this planner implement.
inline void check_supported_geometry(const Qwen4VisionConfig& cfg) {
    if (cfg.hidden_size != 1152 || cfg.num_heads != 16 || cfg.head_dim != 72 ||
        cfg.patch_size != 16 || cfg.spatial_merge_size != 2 || cfg.temporal_patch_size != 2 ||
        (cfg.out_hidden_size != 2048 && cfg.out_hidden_size != 2560) ||
        cfg.pos_grid_side * cfg.pos_grid_side != cfg.num_position_embeddings) {
        throw std::runtime_error("Fail-closed: unsupported Qwen4 vision_config geometry");
    }
}

inline constexpr int kVisionHeadWidth = 96;  // scratch rows pad the 72-dim heads to this width
inline constexpr int kVisionQueryBatch = 64; // attention queries per QK / softmax / PV pass

// Tensors are 64-byte aligned in the host buffer and in the arena, the alignment the VRAM-resident path asks
// alloc_device() for, so a kernel sees its weight bytes at the same alignment under either residency.
inline constexpr size_t kWeightAlign = 64;

inline size_t align_up(size_t bytes, size_t alignment) {
    return (bytes + alignment - 1) / alignment * alignment;
}

// One upload unit of the `ram` path: ordered tensors, each padded to kWeightAlign.
struct GroupLayout {
    std::vector<size_t> offset; // byte offset of tensor i from the start of the group
    size_t bytes = 0;           // size of the group including the padding of its last tensor
    size_t count() const { return offset.size(); }
};

// Layout of the pinned host buffer: [stem | block 0 .. block depth-1 | merger]. Every block has the same layout.
struct HostWeightLayout {
    GroupLayout stem;    // patch_embed.proj.weight, patch_embed.proj.bias, pos_embed.weight
    GroupLayout block;   // norm1.{weight,bias}, attn.qkv.{weight,bias}, attn.proj.{weight,bias},
                         // norm2.{weight,bias}, mlp.linear_fc1.{weight,bias}, mlp.linear_fc2.{weight,bias}
    GroupLayout merger;  // merger.norm.{weight,bias}, merger.linear_fc1.{weight,bias}, merger.linear_fc2.{weight,bias}
    size_t stem_offset = 0;    // absolute byte offsets inside the host buffer
    size_t blocks_offset = 0;
    size_t merger_offset = 0;
    size_t total_bytes = 0;
    size_t arena_bytes = 0;    // VRAM arena: the largest of the three groups
};

// Tensor names and byte sizes of each group, in one shared order (name i has size i).
inline std::vector<std::string> stem_tensor_names() {
    return {"model.visual.patch_embed.proj.weight", "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight"};
}
inline std::vector<std::string> block_tensor_names(int block) {
    const std::string p = "model.visual.blocks." + std::to_string(block) + ".";
    return {p + "norm1.weight", p + "norm1.bias", p + "attn.qkv.weight", p + "attn.qkv.bias",
            p + "attn.proj.weight", p + "attn.proj.bias", p + "norm2.weight", p + "norm2.bias",
            p + "mlp.linear_fc1.weight", p + "mlp.linear_fc1.bias", p + "mlp.linear_fc2.weight",
            p + "mlp.linear_fc2.bias"};
}
inline std::vector<std::string> merger_tensor_names() {
    return {"model.visual.merger.norm.weight", "model.visual.merger.norm.bias",
            "model.visual.merger.linear_fc1.weight", "model.visual.merger.linear_fc1.bias",
            "model.visual.merger.linear_fc2.weight", "model.visual.merger.linear_fc2.bias"};
}
// BF16 byte sizes of the tensors above, same order. Hidden size D is pinned to 1152 by the geometry check.
inline std::vector<size_t> stem_tensor_bytes(const Qwen4VisionConfig& cfg) {
    const size_t D = (size_t)cfg.hidden_size;
    const size_t P = (size_t)cfg.in_channels * (size_t)cfg.temporal_patch_size *
                     (size_t)cfg.patch_size * (size_t)cfg.patch_size;
    return {D * P * 2, D * 2, (size_t)cfg.num_position_embeddings * D * 2};
}
inline std::vector<size_t> block_tensor_bytes(const Qwen4VisionConfig& cfg) {
    const size_t D = (size_t)cfg.hidden_size;
    const size_t I = (size_t)cfg.intermediate_size;
    return {D * 2, D * 2, 3 * D * D * 2, 3 * D * 2, D * D * 2, D * 2,
            D * 2, D * 2, I * D * 2, I * 2, D * I * 2, D * 2};
}
inline std::vector<size_t> merger_tensor_bytes(const Qwen4VisionConfig& cfg) {
    const size_t D = (size_t)cfg.hidden_size;
    const size_t M_in = D * (size_t)cfg.spatial_merge_size * (size_t)cfg.spatial_merge_size;
    const size_t O = (size_t)cfg.out_hidden_size;
    return {D * 2, D * 2, M_in * M_in * 2, M_in * 2, O * M_in * 2, O * 2};
}

inline GroupLayout make_group(const std::vector<size_t>& sizes) {
    GroupLayout g;
    size_t off = 0;
    g.offset.reserve(sizes.size());
    for (size_t s : sizes) {
        g.offset.push_back(off);
        off += align_up(s, kWeightAlign);
    }
    g.bytes = off;
    return g;
}

inline HostWeightLayout plan_host_weights(const Qwen4VisionConfig& cfg) {
    check_supported_geometry(cfg);
    HostWeightLayout l;
    l.stem = make_group(stem_tensor_bytes(cfg));
    l.block = make_group(block_tensor_bytes(cfg));
    l.merger = make_group(merger_tensor_bytes(cfg));
    l.blocks_offset = l.stem.bytes;
    l.merger_offset = l.blocks_offset + l.block.bytes * (size_t)cfg.depth;
    l.total_bytes = l.merger_offset + l.merger.bytes;
    l.arena_bytes = std::max({l.stem.bytes, l.block.bytes, l.merger.bytes});
    return l;
}

// Host RAM the `ram` path leaves free after it pins the weights. The expert cache sizes its own host mirror from
// MemAvailable and keeps 4 GiB free, so 1 GiB on top of the weights only guards the pinning itself.
inline constexpr uint64_t kHostRamHeadroomBytes = 1ULL << 30;

// Fails closed when the host cannot hold the weights. Linux overcommits, so without this check an allocation that
// does not fit succeeds and the page-touch that follows ends in the OOM killer. mem_available_bytes == 0 means the
// host did not report MemAvailable; the check is skipped then.
inline void check_host_ram_available(const HostWeightLayout& layout, uint64_t mem_available_bytes) {
    if (mem_available_bytes == 0) return;
    const uint64_t need = (uint64_t)layout.total_bytes + kHostRamHeadroomBytes;
    if (mem_available_bytes < need) {
        const auto mib = [](uint64_t b) { return std::to_string(b >> 20); };
        throw std::runtime_error("Fail-closed: --vision-residency ram needs " + mib(layout.total_bytes) +
                                 " MiB of host RAM plus " + mib(kHostRamHeadroomBytes) + " MiB headroom, but MemAvailable is " +
                                 mib(mem_available_bytes) + " MiB. Free host RAM or use --vision-residency vram");
    }
}

// Applies the plan. size_of(name) returns a tensor's byte size and throws when the tensor is missing;
// copy(name, dst, bytes) writes exactly `bytes` bytes and returns how many it wrote. Every tensor is measured against
// the plan before anything is written, and the copy length is the planned size, never a size read from the
// checkpoint: a checkpoint that disagrees with the plan cannot write past dst (plan_host_weights(cfg).total_bytes).
// Returns the number of tensors copied.
template <class SizeOf, class Copy>
size_t copy_host_weights(const Qwen4VisionConfig& cfg, uint8_t* dst, SizeOf&& size_of, Copy&& copy) {
    const HostWeightLayout l = plan_host_weights(cfg);
    size_t copied = 0;
    const auto put = [&](size_t offset, size_t bytes, const std::string& name) {
        const size_t have = size_of(name);
        if (have != bytes) {
            throw std::runtime_error("Fail-closed: vision tensor " + name + " holds " + std::to_string(have) +
                                     " B but the residency plan reserved " + std::to_string(bytes) + " B");
        }
        const size_t wrote = copy(name, dst + offset, bytes);
        if (wrote != bytes) {
            throw std::runtime_error("Fail-closed: vision tensor " + name + " copied " + std::to_string(wrote) +
                                     " B of " + std::to_string(bytes) + " B");
        }
        ++copied;
    };
    const auto group = [&](const GroupLayout& g, size_t base, const std::vector<std::string>& names,
                           const std::vector<size_t>& sizes) {
        if (names.size() != sizes.size() || names.size() != g.count()) {
            throw std::logic_error("vision residency plan: tensor names, sizes and offsets disagree");
        }
        for (size_t i = 0; i < names.size(); ++i) put(base + g.offset[i], sizes[i], names[i]);
    };
    group(l.stem, l.stem_offset, stem_tensor_names(), stem_tensor_bytes(cfg));
    for (int b = 0; b < cfg.depth; ++b) {
        group(l.block, l.blocks_offset + l.block.bytes * (size_t)b, block_tensor_names(b), block_tensor_bytes(cfg));
    }
    group(l.merger, l.merger_offset, merger_tensor_names(), merger_tensor_bytes(cfg));
    return copied;
}

// Scratch buffers one encode allocates for n_patches rows. Qwen4VisionEncoder::ensure_scratch applies this plan.
struct ScratchPlan {
    int cap = 0; // rows the row-sized buffers hold
    size_t hidden = 0, norm = 0, qkv = 0, q = 0, k = 0, v = 0, mlp_mid = 0, scores = 0, probs = 0, reciprocals = 0;
    size_t total_bytes() const {
        return hidden + norm + qkv + q + k + v + mlp_mid + scores + probs + reciprocals;
    }
};

inline ScratchPlan plan_scratch(const Qwen4VisionConfig& cfg, int n_patches) {
    if (n_patches < 1) throw std::invalid_argument("vision scratch plan needs a positive patch count");
    check_supported_geometry(cfg);
    ScratchPlan s;
    s.cap = std::max(n_patches, 1024);
    const size_t cap = (size_t)s.cap;
    const size_t padded_cap = (size_t)((s.cap + 31) & ~31);
    const size_t D = (size_t)cfg.hidden_size;
    const size_t heads = (size_t)cfg.num_heads;
    s.hidden = s.norm = cap * D * 2;
    s.qkv = cap * 3 * D * 2;
    s.q = s.k = cap * heads * kVisionHeadWidth * 2;
    s.v = padded_cap * heads * kVisionHeadWidth * 2;
    s.mlp_mid = cap * (size_t)cfg.intermediate_size * 2;
    const size_t score_elements = padded_cap * heads * kVisionQueryBatch; // score tiles cover the padded rows
    s.scores = score_elements * sizeof(float);
    s.probs = score_elements * 2;
    s.reciprocals = (size_t)kVisionQueryBatch * heads * sizeof(float);
    return s;
}

// smart_resize() keeps h * w <= cfg.max_pixels, so an image never has more than this many patches.
inline int max_image_patches(const Qwen4VisionConfig& cfg) {
    const int64_t patch_pixels = (int64_t)cfg.patch_size * (int64_t)cfg.patch_size;
    return (int)std::max<int64_t>(1, (int64_t)cfg.max_pixels / patch_pixels);
}

// VRAM one `ram` encode holds while it runs and releases right after: the weight arena, the RoPE table and the
// scratch of the largest allowed image. Each allocation is rounded up to 2 MiB because the driver maps device
// memory page-granular.
inline uint64_t vision_transient_vram_bytes(const Qwen4VisionConfig& cfg) {
    constexpr uint64_t kPage = 2ULL << 20;
    const auto pages = [](uint64_t bytes) { return (bytes + kPage - 1) / kPage * kPage; };
    const HostWeightLayout w = plan_host_weights(cfg);
    const ScratchPlan s = plan_scratch(cfg, max_image_patches(cfg));
    uint64_t bytes = pages((uint64_t)w.arena_bytes) + pages((uint64_t)(cfg.head_dim / 4) * sizeof(float));
    for (uint64_t b : {s.hidden, s.norm, s.qkv, s.q, s.k, s.v, s.mlp_mid, s.scores, s.probs, s.reciprocals}) {
        bytes += pages(b);
    }
    return bytes;
}

// VRAM auto-sizers leave free for the vision encoder. `vram` keeps the historical fixed 1 GiB (851.8 MiB of weights
// plus scratch); `ram` only needs the transient of one encode.
inline uint64_t vision_vram_reserve_bytes(const Qwen4VisionConfig& cfg, VisionWeightResidency residency) {
    if (residency == VisionWeightResidency::Auto || residency == VisionWeightResidency::Cpu) return 0;
    return residency == VisionWeightResidency::Device ? (1ULL << 30) : vision_transient_vram_bytes(cfg);
}

} // namespace vision
} // namespace xe2
