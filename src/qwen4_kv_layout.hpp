// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Qwen4 QSA KV cache layout, CPU side. No Level-Zero dependency.
//
//   1. Per-row storage formats (Q4KvQuant, q4_kv_row) and the per-side layout Q4KvLayout: K and V may use different
//      formats. Supported mixed pairs: K = INT8 / V = Manifold4b (qwen4_*_ki8_vmf4) and K = Manifold4b /
//      V = ManifoldS4d2b (qwen4_*_m4_s4d2 in kernels/qwen4_kv_manifold.cl); every other mixed pair is refused.
//   2. The exact VRAM byte model of one serving slot. Only full-attention (QSA) layers own a KV cache, so the model
//      takes the layer-type list and counts them; a caller cannot pass "all decoder layers" by mistake.
//   3. Q4RankSnapshotV2: a versioned, checksummed header that names both KV formats and the geometry a snapshot was
//      captured with. Restoring requires deep equality with the live engine.
//   4. The Quest min/max key envelope on rotated keys and its admissible score upper bound.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include "host_util.hpp"
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// Storage format of the QSA KV cache (--kv-quant).
enum class Q4KvQuant { Bf16, Int8, Int4, Manifold2b, ManifoldS4d2b, Manifold3b, Manifold4b, Manifold5b };

constexpr bool q4_kv_is_manifold(Q4KvQuant quant) {
    return quant == Q4KvQuant::Manifold2b || quant == Q4KvQuant::ManifoldS4d2b ||
           quant == Q4KvQuant::Manifold3b || quant == Q4KvQuant::Manifold4b ||
           quant == Q4KvQuant::Manifold5b;
}

constexpr int q4_kv_manifold_bits(Q4KvQuant quant) {
    switch (quant) {
        case Q4KvQuant::Manifold2b:
        case Q4KvQuant::ManifoldS4d2b: return 2;
        case Q4KvQuant::Manifold3b: return 3;
        case Q4KvQuant::Manifold4b: return 4;
        case Q4KvQuant::Manifold5b: return 5;
        default: return 0;
    }
}

constexpr const char* q4_kv_manifold_suffix(Q4KvQuant quant) {
    switch (quant) {
        case Q4KvQuant::Manifold2b:    return "2";
        case Q4KvQuant::ManifoldS4d2b: return "s4d2";
        case Q4KvQuant::Manifold3b:    return "3";
        case Q4KvQuant::Manifold4b:    return "4";
        case Q4KvQuant::Manifold5b:    return "5";
        default: return "";
    }
}

// Bytes of one (token, KV head) row of K or of V, and of that row's scales (0 = the format has none).
struct Q4KvRow {
    size_t data;
    size_t scale;
};

constexpr Q4KvRow q4_kv_row(Q4KvQuant quant, int head_dim) {
    switch (quant) {
        case Q4KvQuant::Int8:       return {(size_t)head_dim, sizeof(float)};                                // one FP32 per head
        case Q4KvQuant::Int4:       return {(size_t)head_dim / 2, (size_t)head_dim / 32 * sizeof(uint16_t)}; // one FP16 per 32 dims
        case Q4KvQuant::Manifold2b:
        case Q4KvQuant::ManifoldS4d2b: return {(size_t)head_dim / 4, sizeof(float)};                         // 64 B + 4 B FP32 scale
        case Q4KvQuant::Manifold3b: return {(size_t)head_dim * 3 / 8, sizeof(float)};                        // 96 B + 4 B FP32 scale
        case Q4KvQuant::Manifold4b: return {(size_t)head_dim / 2, sizeof(float)};                            // 128 B + 4 B FP32 scale
        case Q4KvQuant::Manifold5b: return {(size_t)head_dim * 5 / 8, sizeof(float)};                        // 160 B + 4 B FP32 scale
        case Q4KvQuant::Bf16: break;
    }
    return {(size_t)head_dim * sizeof(uint16_t), 0};
}

constexpr const char* q4_kv_quant_name(Q4KvQuant quant) {
    switch (quant) {
        case Q4KvQuant::Int8:          return "int8";
        case Q4KvQuant::Int4:          return "int4";
        case Q4KvQuant::Manifold2b:    return "manifold_2b";
        case Q4KvQuant::ManifoldS4d2b: return "manifold_s4d2b";
        case Q4KvQuant::Manifold3b:    return "manifold_3b";
        case Q4KvQuant::Manifold4b:    return "manifold_4b";
        case Q4KvQuant::Manifold5b:    return "manifold_5b";
        case Q4KvQuant::Bf16: break;
    }
    return "bf16";
}

// Serialized format codes. Explicit, so reordering the enum cannot silently change what a stored snapshot means.
constexpr uint8_t q4_kv_quant_wire(Q4KvQuant quant) {
    switch (quant) {
        case Q4KvQuant::Bf16:          return 0;
        case Q4KvQuant::Int8:          return 1;
        case Q4KvQuant::Int4:          return 2;
        case Q4KvQuant::Manifold2b:    return 3;
        case Q4KvQuant::Manifold3b:    return 4;
        case Q4KvQuant::Manifold4b:    return 5;
        case Q4KvQuant::Manifold5b:    return 6;
        case Q4KvQuant::ManifoldS4d2b: return 7;
    }
    return 0xFF;
}

constexpr std::optional<Q4KvQuant> q4_kv_quant_from_wire(uint8_t code) {
    switch (code) {
        case 0: return Q4KvQuant::Bf16;
        case 1: return Q4KvQuant::Int8;
        case 2: return Q4KvQuant::Int4;
        case 3: return Q4KvQuant::Manifold2b;
        case 4: return Q4KvQuant::Manifold3b;
        case 5: return Q4KvQuant::Manifold4b;
        case 6: return Q4KvQuant::Manifold5b;
        case 7: return Q4KvQuant::ManifoldS4d2b;
        default: return std::nullopt;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 1. Per-side layout
// ---------------------------------------------------------------------------------------------------------------

// Each side keeps its own rows and scales. A Manifold side also keeps 4 exact rotated BF16 sink rows per layer
// ([4, Hkv, 256], positions 0..3); a non-Manifold side has none.
struct Q4KvLayout {
    Q4KvQuant k_quant = Q4KvQuant::Bf16;
    Q4KvQuant v_quant = Q4KvQuant::Bf16;

    static constexpr Q4KvLayout symmetric(Q4KvQuant quant) { return {quant, quant}; }
    constexpr bool asymmetric() const { return k_quant != v_quant; }
    constexpr bool has_k_sink() const { return q4_kv_is_manifold(k_quant); }
    constexpr bool has_v_sink() const { return q4_kv_is_manifold(v_quant); }
    friend constexpr bool operator==(const Q4KvLayout&, const Q4KvLayout&) = default;
};

// 1M-context single-card layout: 260 B K row (256 INT8 + FP32 scale) + 132 B V row (128 B codes + FP32 scale).
inline constexpr Q4KvLayout kQ4KvLayoutKInt8VM4b{Q4KvQuant::Int8, Q4KvQuant::Manifold4b};
// ManifoldKV v4/v5 headline asymmetric layout: K = Manifold4b (132 B) + V = S4D-2b++ (68 B) = 200 B/tok/head (~5.12x vs BF16).
inline constexpr Q4KvLayout kQ4KvLayoutKM4bVS4d2b{Q4KvQuant::Manifold4b, Q4KvQuant::ManifoldS4d2b};

constexpr bool q4_kv_layout_is_manifold(Q4KvLayout layout) {
    return q4_kv_is_manifold(layout.k_quant) && q4_kv_is_manifold(layout.v_quant);
}

constexpr const char* q4_kv_manifold_layout_suffix(Q4KvLayout layout) {
    if (!layout.asymmetric()) return q4_kv_manifold_suffix(layout.k_quant);
    if (layout == kQ4KvLayoutKM4bVS4d2b) return "4_s4d2";
    return "";
}

constexpr bool q4_kv_layout_supported(Q4KvLayout layout) {
    return !layout.asymmetric() || layout == kQ4KvLayoutKInt8VM4b || layout == kQ4KvLayoutKM4bVS4d2b;
}

inline std::string q4_kv_layout_name(Q4KvLayout layout) {
    if (!layout.asymmetric()) return q4_kv_quant_name(layout.k_quant);
    return std::string("k_") + q4_kv_quant_name(layout.k_quant) + "_v_" + q4_kv_quant_name(layout.v_quant);
}

inline void q4_kv_layout_check(Q4KvLayout layout) {
    if (!q4_kv_layout_supported(layout)) {
        throw std::runtime_error("Fail-closed: KV layout " + q4_kv_layout_name(layout) +
                                 " has no kernels (supported mixed pairs: K=int8 / V=manifold_4b, "
                                 "K=manifold_4b / V=manifold_s4d2b)");
    }
}

// Every supported layout has the same scale row on both sides, so one K/V scale size serves both (the engine relies
// on it: Qwen4Engine::kv_scale_row()).
static_assert(q4_kv_row(kQ4KvLayoutKInt8VM4b.k_quant, 256).scale == q4_kv_row(kQ4KvLayoutKInt8VM4b.v_quant, 256).scale);
static_assert(q4_kv_row(kQ4KvLayoutKM4bVS4d2b.k_quant, 256).scale == q4_kv_row(kQ4KvLayoutKM4bVS4d2b.v_quant, 256).scale);

// --kv-quant value. "k8v4" (alias "asym") is K=INT8 / V=Manifold4b; "manifold_4b_s4d2b" is K=Manifold4b / V=S4D-2b++.
inline Q4KvLayout q4_kv_layout_from_cli(const std::string& s) {
    if (s == "k8v4" || s == "asym") return kQ4KvLayoutKInt8VM4b;
    if (s == "manifold_4b_s4d2b" || s == "k_manifold_4b_v_manifold_s4d2b") return kQ4KvLayoutKM4bVS4d2b;
    for (Q4KvQuant q : {Q4KvQuant::Bf16, Q4KvQuant::Int8, Q4KvQuant::Int4, Q4KvQuant::Manifold2b,
                        Q4KvQuant::ManifoldS4d2b, Q4KvQuant::Manifold3b, Q4KvQuant::Manifold4b, Q4KvQuant::Manifold5b}) {
        if (s == q4_kv_quant_name(q)) return Q4KvLayout::symmetric(q);
    }
    throw std::runtime_error("--kv-quant must be bf16, int8, int4, manifold_2b, manifold_s4d2b, manifold_3b, "
                             "manifold_4b, manifold_4b_s4d2b, manifold_5b or k8v4 (got " + s + ")");
}

// Serving options an asymmetric layout cannot run with yet. The K = INT8 / V = Manifold4b kernels cover plain-RoPE
// store, decode attention, sparse stage 1, and XMX prefill on one engine; TP/PP reuse the same per-head row format
// across their sharded/pipelined engines. There is no mRoPE store (image prompts) or multi-slot pointer-table kernel.
struct Q4KvServeOptions {
    bool qwen4_moe = true;
    int tp = 1;
    int pp = 1;
    int max_concurrent = 1;
    bool vision = false;
};

// Strict 0/1 switch for XE_K8V4_XMX_PREFILL (default true when unset; "0" falls back to chunked decode/sparse s1).
inline bool q4_k8v4_xmx_prefill_enabled(const char* env_val) {
    if (env_val == nullptr) return true;
    const std::string v(env_val);
    if (v == "1") return true;
    if (v == "0") return false;
    throw std::runtime_error("Fail-closed: XE_K8V4_XMX_PREFILL must be 0 or 1 (got '" + v + "')");
}

// Single dispatch gate for k8v4 XMX prefill: only prompt prefill batches (M > step_decode_rows) run the XMX kernel.
// Decode and speculative verify steps (M <= step_decode_rows) always stay on the exact decode / sparse stage-1 path.
inline constexpr bool q4_k8v4_use_xmx_prefill(bool xmx_enabled, int M, int step_decode_rows) {
    return xmx_enabled && M > step_decode_rows;
}

inline void q4_kv_layout_check_serve(Q4KvLayout layout, const Q4KvServeOptions& o) {
    q4_kv_layout_check(layout);
    if (!layout.asymmetric()) return;
    if (layout == kQ4KvLayoutKM4bVS4d2b) {
        if (!o.qwen4_moe) {
            throw std::runtime_error("Fail-closed: --kv-quant manifold_4b_s4d2b (" + q4_kv_layout_name(layout) +
                                     ") is supported on Qwen4 MoE models only");
        }
        return;
    }
    const std::string name = "Fail-closed: --kv-quant k8v4 (" + q4_kv_layout_name(layout) + ") ";
    if (!o.qwen4_moe) throw std::runtime_error(name + "is supported on Qwen4 MoE models only");
    if (o.max_concurrent != 1) {
        throw std::runtime_error(name + "supports --max-concurrent 1 only (got " + std::to_string(o.max_concurrent) + ")");
    }
    if (o.vision) throw std::runtime_error(name + "has no mRoPE KV store kernel for image prompts; pass --no-vision");
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Geometry and the exact VRAM byte model
// ---------------------------------------------------------------------------------------------------------------

// KV-owning shape of a Qwen4 hybrid checkpoint. Qwen4-35B-A3B: 40 decoder layers = 30 GDN + 10 QSA, Hkv = 2,
// head_dim = 256, indexer 128-wide at compress ratio 4. Build it with q4_kv_geometry() from config.json
// layer_types; the counts are never typed in by hand.
struct Q4KvGeometry {
    uint32_t n_total_layers = 0;     // decoder layers, GDN + QSA (the MTP layer is not one of them)
    uint32_t n_qsa_layers = 0;       // full-attention layers: the only decoder layers that own a KV cache
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t idx_head_dim = 0;
    uint32_t idx_compress_ratio = 0;
    bool with_mtp = false;           // the MTP layer owns one more KV cache of the same shape

    constexpr uint32_t n_gdn_layers() const { return n_total_layers - n_qsa_layers; }
    constexpr uint32_t n_kv_layers() const { return n_qsa_layers + (with_mtp ? 1u : 0u); }
    friend constexpr bool operator==(const Q4KvGeometry&, const Q4KvGeometry&) = default;
};

inline void q4_kv_geometry_check(const Q4KvGeometry& g) {
    auto fail = [](const std::string& what) { throw std::runtime_error("Fail-closed: Qwen4 KV geometry " + what); };
    if (g.n_qsa_layers == 0) fail("has no QSA (full-attention) layers");
    if (g.n_qsa_layers > g.n_total_layers) {
        fail("has n_qsa_layers " + std::to_string(g.n_qsa_layers) + " > n_total_layers " + std::to_string(g.n_total_layers));
    }
    if (g.n_qsa_layers == g.n_total_layers) {
        fail("has no GDN layers: n_qsa_layers counts full-attention layers only, never every decoder layer");
    }
    if (g.n_kv_heads == 0) fail("has no KV heads");
    if (g.head_dim != 256) fail("head_dim " + std::to_string(g.head_dim) + " is not 256 (every Qwen4 QSA KV kernel is d256)");
    if (g.idx_head_dim == 0 || g.idx_compress_ratio == 0) fail("has an empty QSA indexer");
}

// is_linear[l] is true for a GDN (linear_attention) layer and false for a QSA layer.
inline Q4KvGeometry q4_kv_geometry(const std::vector<bool>& is_linear, uint32_t n_kv_heads, uint32_t head_dim,
                                   uint32_t idx_head_dim, uint32_t idx_compress_ratio, bool with_mtp) {
    Q4KvGeometry g;
    g.n_total_layers = (uint32_t)is_linear.size();
    g.n_qsa_layers = (uint32_t)std::count(is_linear.begin(), is_linear.end(), false);
    g.n_kv_heads = n_kv_heads;
    g.head_dim = head_dim;
    g.idx_head_dim = idx_head_dim;
    g.idx_compress_ratio = idx_compress_ratio;
    g.with_mtp = with_mtp;
    q4_kv_geometry_check(g);
    return g;
}

// Physical VRAM one serving slot maps at full max_seq under unified paged KV, summed over every KV-owning layer.
// Each layer reserves separate K, V, [K scale,] [V scale,] and indexer-pool ranges (Qwen4Engine::alloc_scratch_and_kv),
// and each range maps whole 2 MiB chunks, so the bytes round up per range.
struct Q4KvSlotBytes {
    uint64_t k = 0, v = 0, k_scale = 0, v_scale = 0, idx = 0;
    uint64_t kv() const { return k + v + k_scale + v_scale; }
    uint64_t total() const { return kv() + idx; }
};

inline Q4KvSlotBytes q4_kv_slot_bytes(const Q4KvGeometry& g, Q4KvLayout layout, uint64_t max_seq) {
    q4_kv_geometry_check(g);
    q4_kv_layout_check(layout);
    constexpr uint64_t kChunk = 2ULL << 20;
    auto mapped = [](uint64_t b) { return (b + kChunk - 1) / kChunk * kChunk; };
    const uint64_t layers = g.n_kv_layers();
    const uint64_t rows = max_seq * g.n_kv_heads;
    const Q4KvRow kr = q4_kv_row(layout.k_quant, (int)g.head_dim);
    const Q4KvRow vr = q4_kv_row(layout.v_quant, (int)g.head_dim);
    Q4KvSlotBytes b;
    b.k = layers * mapped(rows * kr.data);
    b.v = layers * mapped(rows * vr.data);
    b.k_scale = kr.scale ? layers * mapped(rows * kr.scale) : 0;
    b.v_scale = vr.scale ? layers * mapped(rows * vr.scale) : 0;
    const uint64_t pool_rows = (max_seq + g.idx_compress_ratio - 1) / g.idx_compress_ratio;
    b.idx = layers * mapped(pool_rows * g.idx_head_dim * sizeof(uint16_t));
    return b;
}

// Sink rows are plain device allocations (not paged): 4 rotated BF16 rows per Manifold side per KV-owning layer.
inline uint64_t q4_kv_sink_bytes(const Q4KvGeometry& g, Q4KvLayout layout) {
    q4_kv_geometry_check(g);
    const uint64_t per_side = 4ULL * g.n_kv_heads * g.head_dim * sizeof(uint16_t);
    const uint64_t sides = (layout.has_k_sink() ? 1u : 0u) + (layout.has_v_sink() ? 1u : 0u);
    return (uint64_t)g.n_kv_layers() * sides * per_side;
}

// ---------------------------------------------------------------------------------------------------------------
// 4 (sizes). Quest envelope: per KV head, a [2, head_dim] BF16 (min, max) row per 64-token block (level 0) and per
// 8-block superblock (level 1). 18 B per (token, KV head, layer) at head_dim 256.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQ4QuestBlockTokens = 64;
inline constexpr uint32_t kQ4QuestSuperblockBlocks = 8;

inline uint64_t q4_quest_bound_bytes(const Q4KvGeometry& g, uint64_t max_seq) {
    q4_kv_geometry_check(g);
    const uint64_t blocks = (max_seq + kQ4QuestBlockTokens - 1) / kQ4QuestBlockTokens;
    const uint64_t supers = (blocks + kQ4QuestSuperblockBlocks - 1) / kQ4QuestSuperblockBlocks;
    const uint64_t row = 2ULL * g.head_dim * sizeof(uint16_t);
    return (uint64_t)g.n_kv_layers() * g.n_kv_heads * (blocks + supers) * row;
}

// Resident VRAM for one slot at max_seq: weights + KV rows/scales + indexer pool + sinks + Quest envelope + the
// driver reserve. Not modeled (measure them: gate KV-6): activation/prefill scratch, GDN recurrent state, vision,
// drafter, prefix-cache snapshots.
struct Q4VramBudget {
    uint64_t weights = 0, kv = 0, indexer = 0, sinks = 0, quest = 0, reserve = 0;
    uint64_t total() const { return weights + kv + indexer + sinks + quest + reserve; }
    bool fits(uint64_t usable_bytes) const { return total() <= usable_bytes; }
};

inline Q4VramBudget q4_kv_vram_budget(const Q4KvGeometry& g, Q4KvLayout layout, uint64_t max_seq,
                                      uint64_t weight_bytes, uint64_t reserve_bytes) {
    const Q4KvSlotBytes slot = q4_kv_slot_bytes(g, layout, max_seq);
    Q4VramBudget b;
    b.weights = weight_bytes;
    b.kv = slot.kv();
    b.indexer = slot.idx;
    b.sinks = q4_kv_sink_bytes(g, layout);
    b.quest = q4_quest_bound_bytes(g, max_seq);
    b.reserve = reserve_bytes;
    return b;
}

// Largest max_seq <= cap_tokens whose one-slot budget fits usable_bytes (0 when not even one token fits). The budget
// only grows with max_seq, so a binary search is exact.
inline uint64_t q4_kv_max_seq_fit(const Q4KvGeometry& g, Q4KvLayout layout, uint64_t weight_bytes,
                                  uint64_t reserve_bytes, uint64_t usable_bytes, uint64_t cap_tokens) {
    auto fits = [&](uint64_t seq) { return q4_kv_vram_budget(g, layout, seq, weight_bytes, reserve_bytes).fits(usable_bytes); };
    if (cap_tokens == 0 || !fits(1)) return 0;
    uint64_t lo = 1, hi = cap_tokens;  // fits(lo) holds
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo + 1) / 2;
        if (fits(mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// ---------------------------------------------------------------------------------------------------------------
// 3. Q4RankSnapshotV2 header
// ---------------------------------------------------------------------------------------------------------------
//
// Version 1 is the v0.12.0 in-RAM Q4RankSnapshot: no header, both sides in the engine's single --kv-quant
// (q4_snapshot_from_v1). Version 2 carries both formats and the geometry in a fixed 48-byte little-endian header:
//
//   off  0 u32 magic "XQ4S"        off 12 u16 n_qsa_layers     off 24 u32 len (tokens)
//   off  4 u16 version = 2         off 14 u16 n_gdn_layers     off 28 u32 reserved = 0
//   off  6 u16 header bytes = 48   off 16 u16 n_kv_heads       off 32 u64 payload bytes
//   off  8 u8  k_quant (wire)      off 18 u16 head_dim         off 40 u64 FNV-1a 64 of bytes [0, 40) + payload
//   off  9 u8  v_quant (wire)      off 20 u16 idx_head_dim
//   off 10 u8  with_mtp (0/1)      off 22 u16 idx_compress_ratio
//   off 11 u8  reserved = 0
//
// A reader that does not know version 2 rejects the header instead of misreading it.
inline constexpr uint32_t kQ4SnapshotMagic = 0x53345158u;  // bytes 'X' 'Q' '4' 'S'
inline constexpr uint16_t kQ4SnapshotVersion = 2;
inline constexpr size_t kQ4SnapshotHeaderBytes = 48;

struct Q4RankSnapshotV2 {
    Q4KvLayout layout{};
    Q4KvGeometry geometry{};
    uint32_t len = 0;
    friend bool operator==(const Q4RankSnapshotV2&, const Q4RankSnapshotV2&) = default;
};

inline Q4RankSnapshotV2 q4_snapshot_from_v1(Q4KvQuant engine_kv_quant, const Q4KvGeometry& g, uint32_t len) {
    q4_kv_geometry_check(g);
    return {Q4KvLayout::symmetric(engine_kv_quant), g, len};
}

// Restore precondition: the snapshot's layout and geometry equal the live engine's, field for field.
inline bool q4_snapshot_restorable(const Q4RankSnapshotV2& snap, Q4KvLayout live_layout, const Q4KvGeometry& live_geometry) {
    return snap.layout == live_layout && snap.geometry == live_geometry;
}

inline uint64_t q4_fnv1a64(uint64_t h, std::span<const uint8_t> bytes) noexcept { return fnv1a64(bytes.data(), bytes.size(), h); }
inline constexpr uint64_t kQ4Fnv1a64Basis = 0xCBF29CE484222325ULL;

inline std::vector<uint8_t> q4_snapshot_v2_encode(const Q4RankSnapshotV2& snap, std::span<const uint8_t> payload) {
    const Q4KvGeometry& g = snap.geometry;
    q4_kv_geometry_check(g);
    q4_kv_layout_check(snap.layout);
    const uint32_t u16_fields[] = {g.n_qsa_layers, g.n_gdn_layers(), g.n_kv_heads, g.head_dim, g.idx_head_dim,
                                   g.idx_compress_ratio};
    for (uint32_t v : u16_fields) {
        if (v > 0xFFFFu) throw std::runtime_error("Fail-closed: snapshot geometry field " + std::to_string(v) + " exceeds 16 bits");
    }
    std::vector<uint8_t> out(kQ4SnapshotHeaderBytes + payload.size(), 0);
    auto put = [&](size_t off, uint64_t v, int n) { for (int i = 0; i < n; ++i) out[off + i] = (uint8_t)(v >> (8 * i)); };
    put(0, kQ4SnapshotMagic, 4);
    put(4, kQ4SnapshotVersion, 2);
    put(6, kQ4SnapshotHeaderBytes, 2);
    put(8, q4_kv_quant_wire(snap.layout.k_quant), 1);
    put(9, q4_kv_quant_wire(snap.layout.v_quant), 1);
    put(10, g.with_mtp ? 1 : 0, 1);
    for (int i = 0; i < 6; ++i) put(12 + 2 * i, u16_fields[i], 2);
    put(24, snap.len, 4);
    put(32, payload.size(), 8);
    std::copy(payload.begin(), payload.end(), out.begin() + kQ4SnapshotHeaderBytes);
    uint64_t h = q4_fnv1a64(kQ4Fnv1a64Basis, std::span<const uint8_t>(out.data(), 40));
    h = q4_fnv1a64(h, payload);
    put(40, h, 8);
    return out;
}

// Parses and verifies a v2 snapshot. Any corruption, unknown version, unknown format code, unsupported layout, or
// invalid geometry throws. On success *payload_out (if given) views the payload inside `bytes`.
[[noreturn]] inline void q4_snapshot_fail(const std::string& what) {
    throw std::runtime_error("Fail-closed: rank snapshot " + what);
}

inline Q4RankSnapshotV2 q4_snapshot_v2_decode(std::span<const uint8_t> bytes, std::span<const uint8_t>* payload_out = nullptr) {
    auto fail = q4_snapshot_fail;
    if (bytes.size() < kQ4SnapshotHeaderBytes) fail("is shorter than its 48-byte header");
    auto get = [&](size_t off, int n) { uint64_t v = 0; for (int i = 0; i < n; ++i) v |= (uint64_t)bytes[off + i] << (8 * i); return v; };
    if (get(0, 4) != kQ4SnapshotMagic) fail("has a bad magic");
    const uint64_t version = get(4, 2);
    if (version != kQ4SnapshotVersion) fail("version " + std::to_string(version) + " is not supported (expected 2)");
    if (get(6, 2) != kQ4SnapshotHeaderBytes) fail("header size is not 48 bytes");
    if (bytes[11] != 0 || get(28, 4) != 0) fail("has non-zero reserved bytes");
    if (get(32, 8) != bytes.size() - kQ4SnapshotHeaderBytes) fail("payload length does not match its header");
    const std::span<const uint8_t> payload = bytes.subspan(kQ4SnapshotHeaderBytes);
    uint64_t h = q4_fnv1a64(kQ4Fnv1a64Basis, bytes.subspan(0, 40));
    h = q4_fnv1a64(h, payload);
    if (get(40, 8) != h) fail("checksum mismatch");
    const auto kq = q4_kv_quant_from_wire(bytes[8]);
    const auto vq = q4_kv_quant_from_wire(bytes[9]);
    if (!kq || !vq) fail("has an unknown KV format code");
    if (bytes[10] > 1) fail("has a with_mtp flag that is not 0 or 1");
    Q4RankSnapshotV2 snap;
    snap.layout = {*kq, *vq};
    q4_kv_layout_check(snap.layout);
    Q4KvGeometry& g = snap.geometry;
    g.n_qsa_layers = (uint32_t)get(12, 2);
    g.n_total_layers = g.n_qsa_layers + (uint32_t)get(14, 2);
    g.n_kv_heads = (uint32_t)get(16, 2);
    g.head_dim = (uint32_t)get(18, 2);
    g.idx_head_dim = (uint32_t)get(20, 2);
    g.idx_compress_ratio = (uint32_t)get(22, 2);
    g.with_mtp = bytes[10] == 1;
    q4_kv_geometry_check(g);
    snap.len = (uint32_t)get(24, 4);
    if (payload_out) *payload_out = payload;
    return snap;
}

// ---------------------------------------------------------------------------------------------------------------
// 4. Quest envelope on rotated keys
// ---------------------------------------------------------------------------------------------------------------
//
// For a block of keys k_t and a query q:  max_t q.k_t  <=  sum_d max(q_d * mn_d, q_d * mx_d)  whenever
// mn_d <= k_t,d <= mx_d. The bound is exact only in the domain the score kernel uses: Qwen4 QSA scores rotated keys
// (FWHT-256 after the Cauchy-Schwarz gain) against rotated queries, so the envelope must be taken on rotated keys.
// An envelope of pre-rotation keys is not a bound on rotated scores.
//
// Admissibility in floating point:
//   - mn rounds toward -inf and mx toward +inf when stored as BF16, so the stored envelope still contains every key.
//   - The FP32 score kernels (decode, sparse stage 1) round while they accumulate, in their own order. For any order,
//     |fl(q.k) - q.k| <= gamma_{n+2} * sum_d |q_d| |k_d| with gamma_m = m u / (1 - m u), u = 2^-24 (n products, one
//     more rounding for the K scale). The bound adds that slack, computes in double, and rounds up to FP32, so it is
//     never below a score any FP32 kernel can produce for a key inside the envelope.
//   - Not covered: the BF16 XMX prefill path (it rounds q to BF16). It must not prune with this bound.

inline float q4_bf16_to_f32(uint16_t b) { return std::bit_cast<float>((uint32_t)b << 16); }

// Largest BF16 <= x.
inline uint16_t q4_bf16_round_down(double x) {
    float f = (float)x;
    if ((double)f > x) f = std::nextafter(f, -std::numeric_limits<float>::infinity());
    const uint32_t u = std::bit_cast<uint32_t>(f);
    uint16_t hi = (uint16_t)(u >> 16);
    if ((u & 0xFFFFu) != 0 && (u >> 31) != 0) ++hi;  // negative: truncation moved toward zero, step one ulp down
    return hi;
}

// Smallest BF16 >= x.
inline uint16_t q4_bf16_round_up(double x) {
    float f = (float)x;
    if ((double)f < x) f = std::nextafter(f, std::numeric_limits<float>::infinity());
    const uint32_t u = std::bit_cast<uint32_t>(f);
    uint16_t hi = (uint16_t)(u >> 16);
    if ((u & 0xFFFFu) != 0 && (u >> 31) == 0) ++hi;  // positive: truncation moved toward zero, step one ulp up
    return hi;
}

// value(t, d) returns the exact key value the score kernel multiplies (dequantized, rotated) as a double.
template <class ValueFn>
inline void q4_quest_envelope(size_t n_tok, size_t dim, uint16_t* mn, uint16_t* mx, ValueFn value) {
    if (n_tok == 0 || dim == 0) throw std::runtime_error("Fail-closed: Quest envelope of an empty block");
    for (size_t d = 0; d < dim; ++d) {
        double lo = std::numeric_limits<double>::infinity();
        double hi = -lo;
        for (size_t t = 0; t < n_tok; ++t) {
            const double v = value(t, d);
            if (!std::isfinite(v)) throw std::runtime_error("Fail-closed: non-finite key in a Quest block");
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        mn[d] = q4_bf16_round_down(lo);
        mx[d] = q4_bf16_round_up(hi);
    }
}

// Envelope of FP32 rotated keys k_rot[n_tok][dim].
inline void compute_rotated_k_bounds(const float* k_rot, size_t n_tok, size_t dim, uint16_t* mn, uint16_t* mx) {
    q4_quest_envelope(n_tok, dim, mn, mx, [&](size_t t, size_t d) { return (double)k_rot[t * dim + d]; });
}

// Envelope of INT8 rotated keys (K = INT8 layout): value = k8[t][d] * k_scale[t], exact in double.
inline void compute_rotated_k_bounds_i8(const int8_t* k8, const float* k_scale, size_t n_tok, size_t dim,
                                        uint16_t* mn, uint16_t* mx) {
    q4_quest_envelope(n_tok, dim, mn, mx, [&](size_t t, size_t d) { return (double)k8[t * dim + d] * (double)k_scale[t]; });
}

// Level 1: the envelope of n_blocks level-0 envelopes ([n_blocks][dim] each). BF16 min/max is exact.
inline void merge_rotated_k_bounds(const uint16_t* mn_in, const uint16_t* mx_in, size_t n_blocks, size_t dim,
                                   uint16_t* mn_out, uint16_t* mx_out) {
    if (n_blocks == 0 || dim == 0) throw std::runtime_error("Fail-closed: Quest merge of zero blocks");
    for (size_t d = 0; d < dim; ++d) {
        uint16_t lo = mn_in[d], hi = mx_in[d];
        for (size_t b = 1; b < n_blocks; ++b) {
            if (q4_bf16_to_f32(mn_in[b * dim + d]) < q4_bf16_to_f32(lo)) lo = mn_in[b * dim + d];
            if (q4_bf16_to_f32(mx_in[b * dim + d]) > q4_bf16_to_f32(hi)) hi = mx_in[b * dim + d];
        }
        mn_out[d] = lo;
        mx_out[d] = hi;
    }
}

// Upper bound on the FP32 kernel score of q (rotated, already multiplied by the softmax scale) against every key in
// the block. A block may be skipped only when this bound is strictly below the smallest kept exact score.
inline float score_quest_block_upper_bound(const float* q, const uint16_t* mn, const uint16_t* mx, size_t dim) {
    double acc = 0.0;
    double mag = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        const double qd = q[d];
        const double lo = q4_bf16_to_f32(mn[d]);
        const double hi = q4_bf16_to_f32(mx[d]);
        acc += std::max(qd * lo, qd * hi);                       // FP32 x BF16 products are exact in double
        mag += std::fabs(qd) * std::max(std::fabs(lo), std::fabs(hi));
    }
    constexpr double u = 0x1p-24;
    const double m = (double)dim + 2.0;
    const double slack = (m * u / (1.0 - m * u)) * mag   // FP32 accumulation of the kernel, any order
                       + 2.0 * (double)dim * 0x1p-53 * mag;  // the two double sums above
    const double bound = acc + slack;
    float f = (float)bound;
    if ((double)f < bound) f = std::nextafter(f, std::numeric_limits<float>::infinity());
    return f;
}

// Auto-select INT8 KV on Qwen4 MoE when the user did not specify --kv-quant explicitly:
//   - integrated UMA GPUs share system RAM with the OS and host LRU prefix cache (saves ~1.34 GiB at 131K),
//   - discrete GPUs keep BF16 by default except under low-VRAM MoE offload at max_seq >= 32768.
constexpr bool q4_should_auto_int8_kv(bool kv_quant_explicit,
                                      Q4KvLayout current_layout,
                                      bool moe_cache_enabled,
                                      bool is_integrated_gpu,
                                      int max_seq,
                                      bool is_qwen4_moe) {
    return !kv_quant_explicit &&
           current_layout == Q4KvLayout::symmetric(Q4KvQuant::Bf16) &&
           is_qwen4_moe &&
           (is_integrated_gpu || (moe_cache_enabled && max_seq >= 32768));
}

// ---------------------------------------------------------------------------------------------------------------
// 5. ManifoldKV v4/v5 contracts: NoPE / high-gain Erasure-Zeroing guard, online Value-Coherence c_b*,
//    and APC-safe Causal Anchor-Page (P=16, M=4) geometry.
// ---------------------------------------------------------------------------------------------------------------

struct Q4NoPEHighGainPolicy {
    bool is_nope = false;
    bool is_high_gain = false;
    double gain_index = 1.0;
    bool skip_fast_band_phase_alu = false;
    bool enforce_erasure_zeroing = false;
    int min_key_bits = 2;
};

// ManifoldKV v5 NoPE / High-Gain sensitivity detector:
//   gain_index = qk_scale_factor^2 * (gqa_ratio / 8.0) * (128.0 / head_dim).
// On NoPE layers (rope_theta == 0) or high-gain layers (gain_index > 4.0), enforces exact
// erasure-zeroing scale guards and locks Keys to >= 4 bits (e.g. manifold_4b_s4d2b / manifold_4b).
inline Q4NoPEHighGainPolicy q4_detect_nope_high_gain_sensitivity(
    double rope_theta,
    double qk_scale_factor = 1.0,
    double gqa_ratio = 8.0,
    int head_dim = 256,
    double high_gain_threshold = 4.0) {
    const double hd = std::max(1.0, static_cast<double>(head_dim));
    const double gqa = std::max(1.0, gqa_ratio);
    const double gamma = std::isfinite(qk_scale_factor) ? qk_scale_factor : 1.0;
    const bool is_nope = (rope_theta == 0.0);
    const double gain_index = (gamma * gamma) * (gqa / 8.0) * (128.0 / hd);
    const bool is_high_gain = gain_index > high_gain_threshold;
    const bool protect = is_nope || is_high_gain;
    return Q4NoPEHighGainPolicy{
        is_nope,
        is_high_gain,
        gain_index,
        is_nope,
        protect,
        protect ? 4 : 2,
    };
}

// ManifoldKV v4/v5 online per-block Value-coherence scale c_b* (Prop. 1(3), 0 extra wire bytes):
//   c_b* = clip(1 / (1 - delta_b + delta_b * (rho_eta / max(rho_V, 1))), 1.0, 1 / (1 - delta_b)).
// Identical tokens (rho_eta == rho_V), empty/zero blocks, or non-finite inputs cleanly return 1.0.
inline float q4_compute_online_value_coherence_scale(
    const float* y_v,
    const float* y_hat_ols,
    size_t n_tok,
    size_t head_dim) {
    if (!y_v || !y_hat_ols || n_tok == 0 || head_dim == 0) return 1.0f;
    std::vector<double> sum_y(head_dim, 0.0);
    std::vector<double> sum_h(head_dim, 0.0);
    double sig_e = 0.0;
    double err_e = 0.0;
    double hh_e = 0.0;
    double hy_e = 0.0;
    for (size_t t = 0; t < n_tok; ++t) {
        for (size_t d = 0; d < head_dim; ++d) {
            const float yf = y_v[t * head_dim + d];
            const float hf = y_hat_ols[t * head_dim + d];
            const double y = std::isfinite(yf) ? static_cast<double>(yf) : 0.0;
            const double h = std::isfinite(hf) ? static_cast<double>(hf) : 0.0;
            sig_e += y * y;
            hh_e += h * h;
            hy_e += h * y;
            const double diff = y - h;
            err_e += diff * diff;
            sum_y[d] += y;
            sum_h[d] += h;
        }
    }
    if (!(sig_e > 1e-12)) return 1.0f;
    const double delta_b = std::clamp(err_e / sig_e, 0.0, 0.99);
    if (!(delta_b > 1e-9)) return 1.0f;
    const double omd = 1.0 - delta_b;
    const double eta_e = std::max(0.0, hh_e - 2.0 * omd * hy_e + omd * omd * sig_e);
    double sum_y_sq = 0.0;
    double sum_eta_sq = 0.0;
    for (size_t d = 0; d < head_dim; ++d) {
        sum_y_sq += sum_y[d] * sum_y[d];
        const double se = sum_h[d] - omd * sum_y[d];
        sum_eta_sq += se * se;
    }
    const double rho_v = sum_y_sq / sig_e;
    const double rho_eta = (eta_e > 1e-12) ? (sum_eta_sq / eta_e) : rho_v;
    const double denom = omd + delta_b * (rho_eta / std::max(rho_v, 1.0));
    const double max_gain = 1.0 / std::max(omd, 1e-2);
    const double c_star = std::clamp(1.0 / std::max(denom, 1e-6), 1.0, max_gain);
    return std::isfinite(c_star) ? static_cast<float>(c_star) : 1.0f;
}

// APC-safe Causal Anchor-Page (P=16, M=4) geometry:
// Anchor pages (page_idx % M == 0) own a rotated FP16 DC mean (4 * head_dim bytes per anchor per head);
// follower pages causally inherit their ancestor anchor DC mean, giving 100% prefix invariance at P-token
// granularity and exact alignment with Q4CowBuf::kBlockTokens (1024 = 16 macro-blocks of 64 tokens).
struct Q4CausalAnchorConfig {
    int head_dim = 256;
    int page_size = 16;
    int macro_period = 4;

    constexpr int macro_tokens() const { return page_size * macro_period; }
    constexpr int anchor_page_index(int logical_page_idx) const {
        return (logical_page_idx / macro_period) * macro_period;
    }
    constexpr bool is_anchor_page(int logical_page_idx) const {
        return logical_page_idx >= 0 && (logical_page_idx % macro_period) == 0;
    }
    constexpr size_t dc_slab_bytes_per_head() const { return static_cast<size_t>(head_dim) * 4u; }
    constexpr double dc_amortized_bytes_per_head_per_tok() const {
        return static_cast<double>(dc_slab_bytes_per_head()) / static_cast<double>(macro_tokens());
    }
    constexpr bool aligns_with_cow_block(int cow_block_tokens) const {
        return macro_tokens() > 0 && cow_block_tokens > 0 && (cow_block_tokens % macro_tokens()) == 0;
    }
};

} // namespace xe2
